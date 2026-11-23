# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVarN MLA-latent attention for Ascend sparse-MLA (SFA) models, e.g. GLM-5.x.

Port of the KVarN reference sparse-MLA path (github.com/huawei-csl/KVarN,
``vllm/v1/attention/backends/mla/flashmla_sparse_kvarn.py``) to
vllm-ascend, PyTorch-only:

- write (``exec_kv``): rmsnorm + rope decomposition (mirroring the
  TurboQuant SFA path), Hadamard-rotate the latent, masked full-size
  scatter into a per-layer fp16 tail pool (invalid rows routed to a
  scratch slot — branch-free and graph-capturable).
- flush (metadata builder, between steps/replays): Sinkhorn + per-channel
  RTN + int4 pack via the pure-torch KVarN core, records into the packed
  uint8 main cache (one 402 B/token tile record per block).
- attention (``_execute_sparse_flash_attention_process``): materialize the
  per-layer latent+rope into a dense fake-paged workspace (pool rows +
  dequantized records) through fixed-size padded gathers (capacity-padded
  persistent index buffers, padding routed to scratch rows), rotate the
  absorbed query, call the stock float sparse-attention op with a
  synthetic persistent block table, un-rotate the output.

Graph support: every tensor the captured region reads lives in a
persistent buffer updated in place between replays (the KVarN upstream
CUDA-graph design), so the backend declares UNIFORM_BATCH support.
The indexer cache is untouched (stays fp16/int8 per its own config).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch_npu
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import logger
from vllm.model_executor.utils import replace_parameter
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder

from vllm_ascend.attention.kvarn_v1 import _KVarNSharedState
from vllm_ascend.attention.sfa_v1 import (
    AscendSFABackend,
    AscendSFAImpl,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
    KVARN_MLA_PRESETS,
    kvarn_hadamard,
    kvarn_mla_config,
    kvarn_mla_dequant,
    kvarn_mla_flush,
    kvarn_mla_tile_layout,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, maybe_trans_nz


def _kvarn_token_expand(base: torch.Tensor, rem: torch.Tensor) -> torch.Tensor:
    """Expand per-block values to per-token plan entries.

    Returns ``base[i] + t`` for every block ``i`` (in order) and every
    ``t in range(rem[i])`` — the vectorized form of the per-token plan
    loops, whose Python cost (~8 us/token) idled the device every step.
    """
    starts = torch.cumsum(rem, 0) - rem
    t = torch.arange(int(rem.sum()), dtype=torch.int64) - starts.repeat_interleave(rem)
    return base.repeat_interleave(rem) + t


def is_kvarn_mla(vllm_config) -> bool:
    cache_dtype = getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None)
    return isinstance(cache_dtype, str) and cache_dtype in KVARN_MLA_PRESETS


@dataclass
class _KVarNSFAPlan:
    """Per-step view of the persistent plan buffers (see _KVarNSFAPersistent).

    The tensors are capacity-padded: entries beyond ``n_pool``/``n_quant``
    route garbage to scratch targets that no block table or topk index
    references. ``n_*`` counts are host-side information only (tests,
    debugging) — the captured code never branches on them.
    """

    pool_src_rows: torch.Tensor  # [POOL_CAP] flat rows into [SLOTS*G] pools
    pool_dst_rows: torch.Tensor  # [POOL_CAP] ws rows
    quant_block_ids: torch.Tensor  # [QBLK_CAP] packed-cache block ids
    quant_dst_rows: torch.Tensor  # [QBLK_CAP*G] ws rows per token
    ws_block_table: torch.Tensor  # [max_reqs, max_blocks] int32 synthetic table
    ws_blocks: int
    ws_rows: int
    # Write plan: flat [slot*G + pos] pool rows for this step's tokens,
    # computed once host-side (identical for every layer) so exec_kv
    # scatters without re-deriving the index chain per layer.
    write_flat: torch.Tensor | None = None
    write_len: int = 0
    n_pool: int = 0
    n_quant: int = 0
    num_reqs: int = 0
    min_seq_len: int = 0
    # True when produced for graph capture: the impl must take the
    # fixed-shape (capacity-padded) path so the captured region is
    # shape-stable. Eager/piecewise steps use exact-size short-circuits.
    captured: bool = False


def _kvarn_index_topk(vllm_config) -> int:
    """Indexer topk from the model config (``index_topk``).

    Every SFA model that reaches this path defines it (vLLM's HiSparse
    check reads the same attribute); a missing value is a config error and
    should fail loudly, not silently default.
    """
    mc = vllm_config.model_config
    hf = getattr(mc, "hf_text_config", None) or mc.hf_config
    return int(hf.index_topk)


class _KVarNSFAPersistent:
    """Persistent device buffers shared by the builder and every layer.

    Created once per builder; the builder writes fresh per-step values via
    ``copy_`` so that graph replays (which baked these buffers' addresses)
    observe updated plans without any Python running.
    """

    def __init__(
        self, device, pool_slots: int, qblk_cap: int, max_reqs: int, max_bt_blocks: int, group: int, max_tokens: int
    ):
        G = group
        self.pool_cap = pool_slots * G  # pool rows incl. scratch slot
        self.qblk_cap = qblk_cap
        # The last pool slot is the write-scratch; the last ws block is the
        # read/write scratch for padded plan entries.
        self.scratch_pool_row = (pool_slots - 1) * G
        self.scratch_ws_block = qblk_cap  # ws has qblk_cap + 1 blocks
        self.scratch_ws_rows = slice(qblk_cap * G, (qblk_cap + 1) * G)

        self.b2s_t = torch.zeros(1 << 16, dtype=torch.int64, device=device)
        self.pool_src = torch.zeros(self.pool_cap, dtype=torch.int64, device=device)
        self.pool_dst = torch.zeros(self.pool_cap, dtype=torch.int64, device=device)
        self.quant_blocks = torch.zeros(qblk_cap, dtype=torch.int64, device=device)
        self.quant_dst = torch.zeros(qblk_cap * G, dtype=torch.int64, device=device)
        self.ws_block_table = torch.zeros(max_reqs, max_bt_blocks, dtype=torch.int32, device=device)
        self.write_flat = torch.zeros(max_tokens, dtype=torch.int64, device=device)
        # Per-request valid selection counts for the remapped sparse call:
        # min(seq_len, topk). The lightning indexer emits -1 in the topk
        # slots beyond a request's sequence; the remap gather clamps those
        # to position 0 (harmless duplicates), and these lengths tell the
        # sparse op to attend only the valid prefix of the remapped rows.
        # Written by the builder every step so captured graphs read fresh
        # values at replay without any Python running.
        self.remap_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)

        # Host staging mirrors (pinned for cheap H2D copy_).
        self.h_pool_src = torch.zeros(self.pool_cap, dtype=torch.int64, pin_memory=True)
        self.h_pool_dst = torch.zeros(self.pool_cap, dtype=torch.int64, pin_memory=True)
        self.h_quant_blocks = torch.zeros(qblk_cap, dtype=torch.int64, pin_memory=True)
        self.h_quant_dst = torch.zeros(qblk_cap * G, dtype=torch.int64, pin_memory=True)
        self.h_ws_bt = torch.zeros(max_reqs, max_bt_blocks, dtype=torch.int32, pin_memory=True)
        self.h_write_flat = torch.zeros(max_tokens, dtype=torch.int64, pin_memory=True)
        self.h_remap_lens = torch.zeros(max_reqs, dtype=torch.int32, pin_memory=True)

    def fill_scratch(self, G: int) -> None:
        """Point every padded entry at the scratch targets."""
        self.h_pool_src.fill_(self.scratch_pool_row)
        self.h_pool_dst.fill_(self.scratch_ws_block * G)
        self.h_quant_blocks.fill_(0)  # read a real (valid) record
        for j in range(G):
            self.h_quant_dst[j::G] = self.scratch_ws_block * G + j

    def sync(self, write_len: int = 0) -> None:
        self.pool_src.copy_(self.h_pool_src, non_blocking=True)
        self.pool_dst.copy_(self.h_pool_dst, non_blocking=True)
        self.quant_blocks.copy_(self.h_quant_blocks, non_blocking=True)
        self.quant_dst.copy_(self.h_quant_dst, non_blocking=True)
        self.ws_block_table.copy_(self.h_ws_bt, non_blocking=True)
        if write_len:
            self.write_flat[:write_len].copy_(self.h_write_flat[:write_len], non_blocking=True)


class AscendKVarNSFABackend(AscendSFABackend):
    """SFA backend with KVarN-quantized MLA latent cache."""

    _impls: list[AscendKVarNSFAImpl] = []
    _ws: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def get_impl_cls() -> type[AscendKVarNSFAImpl]:
        return AscendKVarNSFAImpl

    @staticmethod
    def get_builder_cls() -> type[AscendKVarNSFAMetadataBuilder]:
        return AscendKVarNSFAMetadataBuilder

    @classmethod
    def workspace(cls, rows: int, R: int, rope: int, device):
        """Pre-sized flat [rows, dim] bf16 workspace pair (graph-stable)."""
        key = (R, rope, str(device))
        ws = cls._ws.get(key)
        if ws is None or ws[0].shape[0] < rows:
            cls._ws[key] = (
                torch.zeros(rows, R, dtype=torch.bfloat16, device=device),
                torch.zeros(rows, rope, dtype=torch.bfloat16, device=device),
            )
        return cls._ws[key]


class AscendKVarNSFAMetadataBuilder(AttentionMetadataBuilder):
    """Delegates to the stock SFA builder after running the pool lifecycle."""

    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kw):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, **kw)
        self.bits, self.group = kvarn_mla_config(vllm_config.cache_config.cache_dtype)
        self.topk = _kvarn_index_topk(vllm_config)
        self.shared: _KVarNSharedState | None = None
        sched = vllm_config.scheduler_config
        # One scratch slot + scratch ws block are reserved inside the caps.
        # The pool must hold TWO steps' worth of write blocks: blocks written
        # this step plus blocks completed last step, which are only flushed
        # at the next build (one-step flush lag). Add per-request partial
        # decode blocks and fp16 sink blocks, plus margin. Retired sinks
        # (complete sinks of dead requests, kept fp16 so prefix-cache hits
        # re-adopt them byte-identically) are bounded by evict-oldest on
        # exhaustion; the extra max_num_seqs term gives them headroom so
        # hits don't evict immediately.
        self.pool_slots_cap = max(
            2 * ((sched.max_num_batched_tokens + self.group - 1) // self.group) + 3 * sched.max_num_seqs + 8,
            64,
        )
        # KVARN_MLA_WS_BLOCKS caps the materialize capacity (max packed
        # records handled per layer per step) independently of max_model_len.
        from vllm_ascend import envs

        ws_blocks_cap = int(envs.KVARN_MLA_WS_BLOCKS or 0)
        blocks_per_req = (vllm_config.model_config.max_model_len + self.group - 1) // self.group
        if ws_blocks_cap > 0:
            blocks_per_req = min(blocks_per_req, max(ws_blocks_cap, 1))
        self.qblk_cap = max(sched.max_num_seqs * blocks_per_req, 1)
        self.max_reqs = sched.max_num_seqs
        self.max_bt_blocks = blocks_per_req
        self.persist: _KVarNSFAPersistent | None = None
        self._engine_impls: list[AscendKVarNSFAImpl] | None = None
        # Resolve the stock SFA builder CLASS eagerly: its resolution reads
        # the current-vllm-config context, which is alive at builder
        # construction (initialize_attn_backend) but NOT at step build time.
        # The builder instance itself is created lazily.
        from vllm.config import (
            get_current_vllm_config_or_none,
            set_current_vllm_config,
        )

        if get_current_vllm_config_or_none() is None:
            with set_current_vllm_config(vllm_config):
                self._inner_cls = self._resolve_inner_cls()
        else:
            self._inner_cls = self._resolve_inner_cls()
        self._inner_builder = None

    @staticmethod
    def _resolve_inner_cls():
        try:
            return AscendSFABackend.get_builder_cls()
        except Exception:
            # Outside a full engine context (unit tests), the stock
            # resolution needs ascend-config/CP state; the plain builder is
            # the correct default and is never exercised there.
            from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder

            return AscendSFAMetadataBuilder

    def engine_impls(self) -> list[AscendKVarNSFAImpl]:
        if self._engine_impls is None:
            cfg = self.vllm_config
            self._engine_impls = [i for i in AscendKVarNSFABackend._impls if getattr(i, "vllm_config", None) is cfg]
            for impl in self._engine_impls:
                impl.wanted_pool_slots = max(getattr(impl, "wanted_pool_slots", 0), self.pool_slots_cap)
        return self._engine_impls

    def _preallocate(self) -> None:
        """Create persistent buffers, pools and workspace before any forward."""
        if self.persist is not None:
            return
        sched = self.vllm_config.scheduler_config
        max_tokens = max(int(sched.max_num_batched_tokens), int(sched.max_num_seqs))
        self.persist = _KVarNSFAPersistent(
            self.device,
            self.pool_slots_cap,
            self.qblk_cap,
            self.max_reqs,
            self.max_bt_blocks,
            self.group,
            max_tokens,
        )
        G = self.group
        ws_rows = (self.qblk_cap + 1) * G  # + scratch block
        impls = self.engine_impls()
        # One shared fp16 pool tensor across all layers (same slot space),
        # each impl holding a contiguous per-layer view. The flush then
        # gathers every layer's tiles with a single index op and runs one
        # batched Sinkhorn+quant+pack per chunk — per-tile math is layer
        # independent, and the launch count per flush burst drops ~40x.
        self.shared_lat_pool = None
        self.shared_rope_pool = None
        if impls:
            R = impls[0].kv_lora_rank
            ROPE = impls[0].qk_rope_head_dim
            self.shared_lat_pool = torch.zeros(
                len(impls), self.pool_slots_cap, G, R, dtype=torch.float16, device=self.device
            )
            self.shared_rope_pool = torch.zeros(
                len(impls), self.pool_slots_cap, G, ROPE, dtype=torch.float16, device=self.device
            )
        for li, impl in enumerate(impls):
            impl._lat_pool = self.shared_lat_pool[li]
            impl._rope_pool = self.shared_rope_pool[li]
            impl._pool_slots = self.pool_slots_cap
            impl.bind_persistent(self.persist, ws_rows)

    def _inner(self):
        if self._inner_builder is None:
            self._inner_builder = self._inner_cls(self.kv_cache_spec, self.layer_names, self.vllm_config, self.device)
        return self._inner_builder

    def build(self, common_prefix_len: int = 0, common_attn_metadata=None, fast_build: bool = False, **kwargs):
        md = self._inner().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
        self._capturing = False
        md.kvarn_plan = self._kvarn_step(common_attn_metadata)
        return md

    def build_for_cudagraph_capture(self, common_attn_metadata):
        md = self._inner().build_for_cudagraph_capture(common_attn_metadata)
        self._capturing = True
        md.kvarn_plan = self._kvarn_step(common_attn_metadata)
        self._capturing = False
        return md

    def build_for_graph_capture(self, common_attn_metadata, attn_state=None):
        if attn_state is not None:
            md = self._inner().build_for_graph_capture(common_attn_metadata, attn_state=attn_state)
        else:
            md = self._inner().build_for_graph_capture(common_attn_metadata)
        self._capturing = True
        md.kvarn_plan = self._kvarn_step(common_attn_metadata)
        self._capturing = False
        return md

    def update_block_table(self, metadata, blk_table, slot_mapping) -> None:
        self._inner().update_block_table(metadata, blk_table, slot_mapping)

    # ── pool lifecycle + materialize plan ─────────────────────────────
    # Tile budget per flush chunk: bounds the fp32 Sinkhorn intermediates
    # (budget * R * G * 4B ≈ 128 MiB at 512 tiles for R=512, G=128).
    FLUSH_TILE_BUDGET = 512

    def _flush_tiles(self, slots: list[int], blocks: list[int]) -> None:
        """Flush completed tiles for every layer.

        The per-tile math (Sinkhorn + RTN int4 + pack) is layer independent,
        so all layers' tiles are gathered from the shared pool with one
        index op and quantized in chunked batched calls — the launch count
        per flush burst drops ~40x vs a per-layer loop, which dominated the
        host time of flush steps.
        """
        from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import kvarn_mla_flush

        impls = [i for i in self.engine_impls() if i._cache is not None]
        if len(impls) != len(self.engine_impls()):
            # A cache-less layer breaks the shared-pool row mapping; fall
            # back to the per-layer path (not expected in production).
            for impl in impls:
                impl.flush_tiles(slots, blocks)
            return
        if not impls:
            return
        device = self.device
        G = self.group
        R = impls[0].kv_lora_rank
        ROPE = impls[0].qk_rope_head_dim
        bits = impls[0]._kvarn_bits
        iters = impls[0]._sinkhorn_iters()
        slot_t = torch.tensor(slots, dtype=torch.int64, device=device)
        block_t = torch.tensor(blocks, dtype=torch.int64, device=device)
        num_layers = len(impls)
        num_tiles = len(slots)
        layers_per_chunk = max(1, self.FLUSH_TILE_BUDGET // num_tiles)
        for lo in range(0, num_layers, layers_per_chunk):
            hi = min(lo + layers_per_chunk, num_layers)
            latent = self.shared_lat_pool[lo:hi, slot_t]  # [K, N, G, R] fp16
            rope = self.shared_rope_pool[lo:hi, slot_t]  # [K, N, G, ROPE]
            rec = kvarn_mla_flush(
                latent.reshape(-1, G, R),
                rope.reshape(-1, G, ROPE),
                bits=bits,
                sinkhorn_iters=iters,
            )
            rec = rec.view(hi - lo, num_tiles, -1)
            for li, impl in enumerate(impls[lo:hi]):
                impl._cache.view(-1, impl._rec)[block_t] = rec[li]

    def _evict_oldest_retired_sink(self) -> None:
        """Flush the oldest retired sink to int4 and free its slot.

        Bounded retention: a later prefix-cache hit still finds a valid
        record (just no longer the fp16 original).
        """
        if not self.shared.retired_sinks:
            return
        blk, slot = next(iter(self.shared.retired_sinks.items()))
        del self.shared.retired_sinks[blk]
        self._flush_tiles([slot], [blk])
        self.shared.free_slot(slot)

    def _kvarn_step(self, cam) -> _KVarNSFAPlan | None:
        if cam is None or cam.num_reqs == 0:
            return None
        self._preallocate()
        G = self.group
        p = self.persist
        num_reqs = cam.num_reqs
        block_table = cam.block_table_tensor.cpu()
        # The pool lifecycle MUST agree with what the forward actually
        # writes. positions and slot_mapping are derived from the runner's
        # GPU num_computed; the CPU seq_lens chain mirrors the scheduler's
        # bookkeeping, which runs ahead of the runner's count under spec
        # decode. A block walk on the skewed count includes blocks whose
        # rows were never written (phantom partial blocks read as stale
        # records) and can flush a block before its last rows land. Derive
        # the lengths from the same positions tensor the slot_mapping was
        # computed from; the CPU chain remains only as a fallback for
        # callers that provide no positions (unit-test fakes).
        qsl_cpu = cam.query_start_loc_cpu
        if qsl_cpu is None:
            qsl_cpu = cam.query_start_loc[: num_reqs + 1].to("cpu")
        qsl = qsl_cpu[: num_reqs + 1]
        if cam.positions is not None:
            pos_cpu = cam.positions.cpu()[: int(qsl[-1])]
            seq_lens = [int(pos_cpu[int(qsl[b + 1]) - 1]) + 1 for b in range(num_reqs)]
        elif cam._seq_lens_cpu is not None:
            seq_lens = cam._seq_lens_cpu[:num_reqs].tolist()
        elif cam.seq_lens_cpu is not None:
            seq_lens = cam.seq_lens_cpu[:num_reqs].tolist()
        else:
            seq_lens = cam.seq_lens[:num_reqs].to("cpu").tolist()
        slot_mapping = (
            cam.slot_mapping.cpu()[: cam.num_input_tokens]
            if cam.slot_mapping is not None
            else torch.empty(0, dtype=torch.int64)
        )

        n_blocks_per_req = [(s + G - 1) // G for s in seq_lens]
        max_block_id = max((int(block_table[b, n - 1]) for b, n in enumerate(n_blocks_per_req) if n), default=0)
        if self.shared is None:
            self.shared = _KVarNSharedState(G, 2 * (max_block_id + 1))
        else:
            self.shared.ensure_blocks(max_block_id + 1)

        # 1) reclaim slots of blocks that left every request's block table
        # (finished or preempted owners). A COMPLETE block is flushed first —
        # vLLM's prefix cache may hand it to a future request, which must
        # find a valid int4 record (a plain discard would leave the previous
        # occupant's stale bytes for the cache hit to read). A COMPLETE sink
        # is RETIRED instead: it stays fp16-resident so a prefix-cache hit
        # re-adopts it byte-identically; eviction (flush to int4) happens on
        # pool exhaustion, oldest first. A PARTIAL block is safe to discard:
        # vLLM never prefix-caches partial blocks.
        active = set()
        for b, n in enumerate(n_blocks_per_req):
            if n:
                active.update(block_table[b, :n].tolist())
        reclaim_flush_slots: list[int] = []
        reclaim_flush_blocks: list[int] = []
        for slot in range(self.shared.num_slots):
            blk = self.shared.slot_block[slot]
            if blk < 0 or blk in active or blk in self.shared.retired_sinks:
                continue
            if self.shared.block_fill.get(blk, 0) >= G:
                if bool(self.shared.sinks[blk]):
                    self.shared.retired_sinks[blk] = slot
                else:
                    reclaim_flush_slots.append(slot)
                    reclaim_flush_blocks.append(blk)
            else:
                self.shared.free_slot(slot)
        if reclaim_flush_slots:
            self._flush_tiles(reclaim_flush_slots, reclaim_flush_blocks)
            for slot in reclaim_flush_slots:
                self.shared.free_slot(slot)

        # 2) assign slots to blocks receiving tokens this step
        valid_sm = slot_mapping[slot_mapping >= 0].tolist()
        for sm in {s // G for s in valid_sm}:
            self.shared.ensure_blocks(sm + 1)
            if sm in self.shared.retired_sinks:
                # The block id was recycled to a new writer (its hash was
                # evicted at reallocation): retirement ends here — the old
                # fp16 content is unreachable, and a stale retirement must
                # not let a later evict-oldest flush this slot's NEW partial
                # rows underneath the live owner. The slot itself transfers
                # cleanly (block_to_slot already points at it); only
                # written positions are ever read or flushed.
                del self.shared.retired_sinks[sm]
            if self.shared.block_to_slot[sm].item() < 0:
                if self.shared.live_slots() >= self.pool_slots_cap - 1:
                    # Pool exhausted: evict the oldest retired sink (flush to
                    # int4 so a later prefix hit still finds a valid record)
                    # before giving up.
                    self._evict_oldest_retired_sink()
                if self.shared.live_slots() >= self.pool_slots_cap - 1:
                    raise RuntimeError(
                        "KVarN pool slot overflow: live_slots="
                        f"{self.shared.live_slots()} >= pool_slots_cap-1="
                        f"{self.pool_slots_cap - 1} (scratch reserved). "
                        "Increase the pool sizing (pool_slots_cap)."
                    )
                slot = self.shared.alloc_slot()
                self.shared.slot_block[slot] = sm
                self.shared.block_to_slot[sm] = slot

        # 3) per-block columns in (request, block) order — the ground
        # truth both the flush below and the materialize plan consume.
        n_blocks_t = torch.tensor(n_blocks_per_req, dtype=torch.int64)
        seq_t = torch.tensor(seq_lens, dtype=torch.int64)
        ws_blk_of_req = torch.cumsum(n_blocks_t, 0) - n_blocks_t
        req_of_blk = torch.repeat_interleave(torch.arange(num_reqs, dtype=torch.int64), n_blocks_t)
        j_of_blk = torch.arange(int(n_blocks_t.sum()), dtype=torch.int64) - ws_blk_of_req[req_of_blk]
        ws_blk_of_blk = ws_blk_of_req[req_of_blk] + j_of_blk
        blk_of_blk = block_table[req_of_blk, j_of_blk].long()
        rem_of_blk = (seq_t[req_of_blk] - j_of_blk * G).clamp_(max=G)
        slot_of_blk = self.shared.block_to_slot[blk_of_blk]
        # Post-step fill watermark for every slot-holding block (seq_lens
        # include this step's scheduled window, so rem is the fill AFTER the
        # forward lands). The reclaim above — a later build, after the owner
        # left every block table — uses it to tell complete blocks (flush or
        # retire) from partial ones (discard).
        pool_now = slot_of_blk >= 0
        self.shared.block_fill.update(zip(blk_of_blk[pool_now].tolist(), rem_of_blk[pool_now].tolist()))
        h_bt = p.h_ws_bt
        h_bt.zero_()
        h_bt[req_of_blk, j_of_blk] = ws_blk_of_blk.to(torch.int32)

        # 3b) flush blocks fully written by PAST steps into packed records
        # (eager, between steps/replays — never inside the captured
        # region). Completeness is derived from the block table every
        # build: a block is complete iff its request wrote all G rows
        # before this step, (j+1)*G <= seq_len - scheduled_this_step. The
        # previous accumulated slot_fill counter could not tell owners of
        # a recycled block id apart: across an idle gap no build runs to
        # reclaim the dead owner's slot, the new owner adopted the stale
        # counter, and the summed count flushed the new owner's PARTIAL
        # block mid-fill (the "partial block has no pool slot" error).
        # Attention-sink blocks (each request's block 0, the system prompt
        # and template start) are pinned in the fp16 pool for the
        # request's lifetime — the same preserve strategy as the dense
        # path (kvarn_v1.py); sinks are known quality-sensitive and cost
        # one pool slot per request (accounted in pool_slots_cap's
        # per-request term). When the request dies, the reclaim retires a
        # COMPLETE sink (kept fp16 so a prefix-cache hit re-adopts it
        # byte-identically) and evicts it to int4 on pool exhaustion,
        # oldest first. Stale flags on recycled block ids are cleared
        # every build (clear-then-mark over the active blocks), so an id
        # adopted as an interior block never inherits its dead owner's
        # pin.
        self.shared.sinks[blk_of_blk] = False
        self.shared.sinks[blk_of_blk[ws_blk_of_req[n_blocks_t > 0]]] = True
        past_written = seq_t - (qsl[1:] - qsl[:-1])
        flush_mask = (
            (slot_of_blk >= 0) & (past_written[req_of_blk] >= (j_of_blk + 1) * G) & ~self.shared.sinks[blk_of_blk]
        )
        flush_blocks: list[int] = []
        if flush_mask.any():
            flush_slots = slot_of_blk[flush_mask].tolist()
            flush_blocks = blk_of_blk[flush_mask].tolist()
            self._flush_tiles(flush_slots, flush_blocks)
            for slot in flush_slots:
                self.shared.free_slot(slot)
            slot_of_blk[flush_mask] = -1

        # 4) mirror block->slot in the persistent device buffer
        p.b2s_t[: self.shared.capacity].copy_(self.shared.block_to_slot, non_blocking=True)
        # Per-request valid selection counts for the remapped sparse call:
        # min(seq_len, topk). Padded requests (graph padding beyond
        # num_reqs) get 0 so a replay never attends stale workspace rows.
        topk = self.topk
        h_lens = p.h_remap_lens
        h_lens.zero_()
        for b, s in enumerate(seq_lens):
            h_lens[b] = s if s < topk else topk
        p.remap_lens.copy_(h_lens, non_blocking=True)

        # 4b) write plan: flat pool rows for this step's tokens. The chain is
        # identical for every layer, so compute it once host-side (the CPU
        # slot_mapping is already in hand) and let exec_kv scatter directly.
        write_len = int(slot_mapping.numel())
        assert write_len <= p.write_flat.numel(), f"kvarn_sfa write plan overflow: {write_len}/{p.write_flat.numel()}"
        bad_w = slot_mapping < 0
        smc_w = torch.where(bad_w, torch.zeros_like(slot_mapping), slot_mapping)
        blk_w = smc_w // G
        slot_w = self.shared.block_to_slot[blk_w]  # CPU gather (host tensor)
        bad_w = bad_w | (slot_w < 0)
        slot_w = torch.where(bad_w, torch.full_like(slot_w, p.scratch_pool_row // G), slot_w)
        pos_w = torch.where(bad_w, torch.zeros_like(smc_w), smc_w % G)
        p.h_write_flat[:write_len] = slot_w * G + pos_w

        # 5) materialize plan into the persistent host staging buffers.
        # Workspace rows advance at BLOCK granularity (the paged view the
        # sparse op consumes requires full G-row blocks per request block).
        # One tensor row per (request, block) pair, expanded per token by
        # _kvarn_token_expand; plan entries beyond the real ones keep the
        # scratch targets fill_scratch wrote.
        p.fill_scratch(G)

        # Pool blocks copy rem rows pool -> workspace; quantized blocks
        # dequant rem rows into their G-stride of h_quant_dst.
        is_pool = slot_of_blk >= 0
        pool_rem = rem_of_blk[is_pool]
        n_pool = int(pool_rem.sum())
        if n_pool:
            p.h_pool_src[:n_pool] = _kvarn_token_expand(slot_of_blk[is_pool] * G, pool_rem)
            p.h_pool_dst[:n_pool] = _kvarn_token_expand(ws_blk_of_blk[is_pool] * G, pool_rem)
        q_rem = rem_of_blk[~is_pool]
        n_quant = int(q_rem.numel())
        if n_quant:
            p.h_quant_blocks[:n_quant] = blk_of_blk[~is_pool]
            pos = _kvarn_token_expand(torch.arange(n_quant, dtype=torch.int64) * G, q_rem)
            p.h_quant_dst[pos] = _kvarn_token_expand(ws_blk_of_blk[~is_pool] * G, q_rem)

        if valid_sm:
            for idx in ((~is_pool) & (rem_of_blk < G)).nonzero(as_tuple=False).flatten().tolist():
                blk = int(blk_of_blk[idx])
                req = int(req_of_blk[idx])
                logger.error(
                    "kvarn_sfa: partial block %d (rem=%d) has no pool slot; req=%d seq=%d j=%d "
                    "bt_row=%s qsl=%s fill=%s slot=%d | valid_sm=%s flushed=%s sm=%s pos=%s",
                    blk,
                    int(rem_of_blk[idx]),
                    req,
                    int(seq_t[req]),
                    int(j_of_blk[idx]),
                    block_table[req, : n_blocks_per_req[req]].tolist(),
                    qsl.tolist(),
                    self.shared.block_fill.get(blk, -1),
                    int(self.shared.block_to_slot[blk]),
                    sorted({s // G for s in valid_sm}),
                    flush_blocks,
                    slot_mapping.tolist(),
                    cam.positions[: cam.num_input_tokens].tolist() if cam.positions is not None else None,
                )
        total_rows = int(n_blocks_t.sum()) * G
        assert n_pool <= p.pool_cap and n_quant <= p.qblk_cap, (
            f"kvarn_sfa plan overflow: pool {n_pool}/{p.pool_cap}, quant {n_quant}/{p.qblk_cap}"
        )
        p.sync(write_len)

        return _KVarNSFAPlan(
            pool_src_rows=p.pool_src,
            pool_dst_rows=p.pool_dst,
            quant_block_ids=p.quant_blocks,
            quant_dst_rows=p.quant_dst,
            # npu_sparse_flash_attention requires block_table's first dim to
            # equal the batch size: expose a per-batch view of the persistent
            # buffer (same storage, so graph replays stay in sync).
            ws_block_table=p.ws_block_table[:num_reqs],
            ws_blocks=(total_rows + G - 1) // G,
            ws_rows=total_rows,
            write_flat=p.write_flat,
            write_len=write_len,
            n_pool=n_pool,
            n_quant=n_quant,
            num_reqs=num_reqs,
            min_seq_len=min(seq_lens) if seq_lens else 0,
            captured=getattr(self, "_capturing", False),
        )

    @property
    def b2s_t(self) -> torch.Tensor | None:
        return self.persist.b2s_t if self.persist is not None else None


class AscendKVarNSFAImpl(AscendSFAImpl):
    """SFA impl storing the MLA latent as KVarN tile records."""

    # Mirrors enable_sparse_sfa_c8/_turboquant on the stock impl: the runner's
    # KV-cache spec derivation reads the layer's own impl (not the engine-wide
    # cache dtype), so a spec-decode draft layer kept bf16 via
    # speculative_config.kv_cache_dtype is typed as a plain bf16 cache.
    enable_sparse_sfa_kvarn = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vllm_config = get_current_vllm_config_or_none()
        cfg = self.vllm_config
        cache_dtype = cfg.cache_config.cache_dtype if cfg else "auto"
        if cache_dtype not in KVARN_MLA_PRESETS:
            raise ValueError(f"AscendKVarNSFAImpl requires a kvarn_mla_* kv_cache_dtype, got {cache_dtype!r}")
        self._kvarn_bits, self._kvarn_group = kvarn_mla_config(cache_dtype)
        assert self._kvarn_group == 128, "SFA main-cache block size is 128"
        R, ROPE = self.kv_lora_rank, self.qk_rope_head_dim
        self._rec = kvarn_mla_tile_layout(R, ROPE, self._kvarn_group, self._kvarn_bits)[5]
        self.wanted_pool_slots = 0
        self._pool_slots = 0
        self._lat_pool: torch.Tensor | None = None
        self._rope_pool: torch.Tensor | None = None
        self._cache: torch.Tensor | None = None
        self._b2s_t: torch.Tensor | None = None
        self._scratch_slot = 0
        self._ws_rows = 0
        AscendKVarNSFABackend._impls.append(self)

    def bind_persistent(self, persist: _KVarNSFAPersistent, ws_rows: int) -> None:
        """Attach the builder's persistent state; allocate pools/workspace."""
        device = persist.pool_src.device
        self._ensure_pool(device)
        self._b2s_t = persist.b2s_t
        # Per-request valid selection counts (min(seq_len, topk)), written
        # by the builder every step — a persistent buffer so captured graphs
        # read fresh values at replay. The lightning indexer emits -1 in
        # topk slots beyond a request's sequence; the gather clamps those
        # to position 0 (harmless duplicates) and these lengths mask them.
        self._remap_lens = persist.remap_lens
        self._scratch_slot = persist.scratch_pool_row // self._kvarn_group
        R, ROPE = self.kv_lora_rank, self.qk_rope_head_dim
        AscendKVarNSFABackend.workspace(ws_rows, R, ROPE, device)
        self._ws_rows = ws_rows
        # MTP verify steps carry 1+K query rows per request through the same
        # remap path; pure decode keeps rows_per_req=1.
        spec = getattr(self.vllm_config, "speculative_config", None)
        rows_per_req = 1 + int(getattr(spec, "num_speculative_tokens", 0) or 0) if spec is not None else 1
        self._init_topk_remap_buffers(device, rows_per_req)

    def _init_topk_remap_buffers(self, device, rows_per_req: int = 1) -> None:
        """Constant tensors of the topk-remap path (built once).

        Selected tokens are compacted per query row into ``pad`` 16-aligned
        workspace rows (pad = ceil(topk/16)*16); the remapped sparse indices
        and the compact block table are then constant, so the whole remap
        materialize is fixed-shape and graph-stable. The request/dst/arange
        index tensors are constants too — built here once instead of per
        layer per step.

        ``rows_per_req`` = 1 for pure decode; 1+K for MTP verify steps, where
        each request carries K+1 query rows and every row gets its own
        ``pad``-row ws region (row g's selected token j lands at ws row
        g*pad + j; the op reads it via the identity block table, so the
        per-row indices are the constants g*pad + j).
        """
        topk = self._kvarn_topk()
        max_b = self._kvarn_max_reqs()
        bs = 16  # sparse-op minimum page alignment
        pad = ((topk + bs - 1) // bs) * bs
        self._remap_pad = pad
        self._remap_bs = bs
        self._remap_rows_per_req = rows_per_req
        max_rows = max_b * rows_per_req
        row_ids = torch.arange(max_rows, device=device)
        slot_ids = torch.arange(topk, device=device)
        # Per-row ws positions: row g, slot j -> ws row g*pad + j.
        self._remap_ti = (row_ids * pad).view(max_rows, 1, 1) + slot_ids.view(1, 1, topk)
        self._remap_ti = self._remap_ti.to(torch.int32).contiguous()
        # Identity block table over the FULL ws (every request's region):
        # ws block k holds ws rows [k*bs, k*bs+bs). Request b's rows sit at
        # global ws positions (b*R+g)*pad + j, so the table must span all
        # max_b*R*pad/bs blocks — one request's width would push request
        # b>=1's positions out of bounds.
        blocks_total = max_b * rows_per_req * pad // bs
        self._remap_bt = (
            torch.arange(blocks_total, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(max_b, blocks_total)
            .contiguous()
        )
        # [max_rows * topk] constants: request id per selected token (row //
        # rows_per_req), compact ws destination row, and the flat arange.
        self._remap_req = (row_ids // rows_per_req).repeat_interleave(topk)
        self._remap_dst = (row_ids * pad).unsqueeze(1) + slot_ids
        self._remap_dst = self._remap_dst.view(-1).to(torch.int64)
        self._remap_ar = torch.arange(max_rows * topk, device=device)
        # The sparse op masks topk positions by the key length (p < len[b]).
        # Decode ws positions are 0..topk-1, so the builder's per-request
        # min(seq, topk) masks exactly the valid slots. Verify row g of
        # request b sits at ws positions (b*R + g)*pad + j, so the bound must
        # ramp per request: len[b] = (b+1)*rows_per_req*pad covers exactly
        # request b's rows and nothing beyond. Slot validity is carried by
        # the -1s the op skips (its own padding contract, same as the stock
        # paged path).
        self._remap_full_lens = torch.arange(1, max_b + 1, dtype=torch.int32, device=device) * (rows_per_req * pad)

    def _kvarn_topk(self) -> int:
        return _kvarn_index_topk(self.vllm_config)

    def _kvarn_max_reqs(self) -> int:
        cfg = self.vllm_config
        return max(int(cfg.scheduler_config.max_num_seqs), 1)

    @property
    def uses_packed_sfa_main_cache(self) -> bool:  # type: ignore[override]
        """The KVarN main cache is one packed uint8 tensor (tile records)."""
        return True

    def _resolve_preprocess_type(self, act_dtype):  # type: ignore[override]
        """Force the native preprocess chain.

        PROLOG_V3/MLAPO write the paged KV cache inside the fused op and
        cannot express the KVarN pool+tile lifecycle; the native chain routes
        through exec_kv (our tail-pool write) instead. The stock
        process_weights_after_loading then also applies the NATIVE weight
        preparation (e.g. the W_UK_T NZ transpose).
        """
        from vllm_ascend.attention.utils import PreprocessType

        return PreprocessType.NATIVE

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        super().process_weights_after_loading(act_dtype)
        self._absorb_hadamard_weights(act_dtype)

    def _absorb_hadamard_weights(self, act_dtype: torch.dtype) -> None:
        """Fold the per-step Hadamard query rotation into W_UK_T / W_UV.

        The cache stores ROTATED latents. Instead of rotating the absorbed
        query every step (einsum with H) and un-rotating the attention
        output, bake H into the projections once at load time:

            ql_nope_rot = q_nope @ (W_UK_T @ H)   (was (q_nope @ W_UK_T) @ H)
            out         = out_rot @ (H @ W_UV)    (was (out_rot @ H) @ W_UV)

        Exact by matmul associativity; removes one cast + two einsums per
        layer per step. W_UK_T may be NZ-fractal from the NATIVE prep, so
        de-fractal -> absorb -> re-apply the NZ policy.
        """
        R = self.kv_lora_rank
        H = kvarn_hadamard(R, self.W_UV.device).to(act_dtype)  # [R, R]
        wuv = self.W_UV.data
        assert wuv.dtype == act_dtype, f"W_UV dtype {wuv.dtype} != {act_dtype}"
        wuv_abs = torch.einsum("rc,ncl->nrl", H, wuv).contiguous()
        replace_parameter(self, "W_UV", wuv_abs, prefer_copy=True)
        wuk = self.W_UK_T.data
        assert wuk.dtype == act_dtype, f"W_UK_T dtype {wuk.dtype} != {act_dtype}"
        wuk = torch_npu.npu_format_cast(wuk, ACL_FORMAT_FRACTAL_ND)  # no-op when already ND
        wuk_abs = maybe_trans_nz((wuk @ H).contiguous())
        replace_parameter(self, "W_UK_T", wuk_abs, prefer_copy=True)

    def _store_parallel_kv(
        self,
        k_pe,
        k_nope,
        knope_scale,
        fused_kv_no_split,
        kv_ag_handles,
        kv_cache,
        slot_mapping_sfa,
        attn_metadata,
        full_gather_o_proj_enabled,
    ):
        # The packed C8/TQ branch here re-scatters exec_kv's byte components;
        # KVarN's exec_kv writes the tail pools directly and returns Nones.
        return k_pe, k_nope

    def _ensure_pool(self, device):
        need = self.wanted_pool_slots or 64
        if self._lat_pool is not None and self._pool_slots >= need:
            return
        # Growth must preserve live rows (a fresh-zeros realloc would wipe
        # every unflushed block).
        grow = max(need, self._pool_slots)
        G = self._kvarn_group
        new_lat = torch.zeros(grow, G, self.kv_lora_rank, dtype=torch.float16, device=device)
        new_rope = torch.zeros(grow, G, self.qk_rope_head_dim, dtype=torch.float16, device=device)
        if self._lat_pool is not None:
            new_lat[: self._pool_slots] = self._lat_pool
            new_rope[: self._pool_slots] = self._rope_pool
        self._lat_pool = new_lat
        self._rope_pool = new_rope
        self._pool_slots = grow

    # ── write path (branch-free, graph-capturable) ────────────────────
    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        self._ensure_pool(kv_no_split.device)
        if kv_cache is not None and len(kv_cache) > 0:
            self._cache = kv_cache[0]
        R, ROPE, G = (self.kv_lora_rank, self.qk_rope_head_dim, self._kvarn_group)
        # Mirror the stock C8/TQ decomposition (custom_kv_rmsnorm_rope):
        # interleave-rope needs the [B, N, S, D] input convention.
        T = kv_no_split.shape[0]
        kv4 = kv_no_split.view(T, 1, 1, R + ROPE)
        rms_in, rope_in = kv4.split([R, ROPE], dim=-1)
        k_nope, _ = torch_npu.npu_rms_norm(
            rms_in, self.kv_a_layernorm.weight, epsilon=self.kv_a_layernorm.variance_epsilon
        )
        k_rope = torch_npu.npu_interleave_rope(rope_in, cos, sin).reshape(T, ROPE)
        k_nope = k_nope.reshape(T, R)
        H = kvarn_hadamard(R, kv_no_split.device)
        lat_rot = torch.einsum("tr,rc->tc", k_nope.to(torch.float16), H)  # [T, R] fp16
        # Flat pool rows for this step's tokens. The builder precomputes
        # them once (identical for every layer); the identity check keeps
        # CP-sharded slot mappings on the safe in-layer fallback.
        plan = getattr(attn_metadata, "kvarn_plan", None)
        write_flat = getattr(plan, "write_flat", None) if plan is not None else None
        if write_flat is not None and slots is attn_metadata.slot_mapping and plan.write_len >= T:
            flat = write_flat[:T]
        else:
            # Masked full-size scatter: invalid/unassigned rows land in the
            # scratch pool slot (never read back) instead of boolean indexing,
            # keeping the op shape-stable for graph capture.
            sm = slots.reshape(-1).to(torch.int64)
            bad = sm < 0
            smc = torch.where(bad, torch.zeros_like(sm), sm)
            slot = self._b2s_t[smc // G]
            pos = smc % G
            bad = bad | (slot < 0)
            slot = torch.where(bad, torch.full_like(slot, self._scratch_slot), slot)
            pos = torch.where(bad, torch.zeros_like(pos), pos)
            flat = slot * G + pos
        self._lat_pool.view(-1, R)[flat] = lat_rot
        self._rope_pool.view(-1, ROPE)[flat] = k_rope.to(torch.float16)
        return None, None

    def flush_tiles(self, slots: list[int], blocks: list[int]) -> None:
        device = self._lat_pool.device
        slot_t = torch.tensor(slots, dtype=torch.int64, device=device)
        block_t = torch.tensor(blocks, dtype=torch.int64, device=device)
        latent = self._lat_pool[slot_t]  # [N, G, R] fp16 (rotated)
        rope = self._rope_pool[slot_t]  # [N, G, ROPE] fp16
        rec = kvarn_mla_flush(latent, rope, bits=self._kvarn_bits, sinkhorn_iters=self._sinkhorn_iters())
        self._cache.view(-1, self._rec)[block_t] = rec

    @staticmethod
    def _sinkhorn_iters() -> int:
        from vllm_ascend import envs

        return envs.KVARN_SINKHORN_ITERS

    # ── attention path (fixed-shape, graph-capturable) ────────────────
    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
        **kw,
    ):
        plan = getattr(attn_metadata, "kvarn_plan", None)
        if plan is None or self._cache is None:
            return super()._execute_sparse_flash_attention_process(
                ql_nope,
                q_pe,
                kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table=block_table,
                **kw,
            )
        # Pure-decode steps (one query row per request) AND MTP verify steps
        # (decode_token_per_req = 1+K rows per request) use the topk-remap
        # path: materialize ONLY the indexer-selected tokens into a compact
        # 16-aligned workspace with constant remapped indices. Everything
        # is fixed-shape ([rows*topk] gathers), so the path is graph-stable.
        num_reqs = plan.num_reqs
        from vllm_ascend import envs as _envs

        # The remap path is THE decode path: fixed-shape and branch-free, so
        # capture bakes it into the decode graphs. It is correct for every
        # sequence length — the lightning indexer emits -1 in topk slots
        # beyond a request's sequence, the gather clamps those to position 0
        # (harmless duplicates), and the per-request remap_lens buffer
        # (min(seq_len, topk), written by the builder each step) masks them
        # in the sparse call. The remaining gates are shape-only (uniform
        # decode/verify), which is exactly the population the decode graphs
        # serve. Verify rows pass the -1s through to the sparse op (its own
        # padding contract, same as the stock paged path) because the
        # per-request length cannot express per-row counts.
        # The per-layer SFA metadata does not carry decode_token_per_req, so
        # the row count comes from the remap buffers' own constant (built
        # from the speculative config at bind time).
        rows_per_req = self._remap_rows_per_req
        if (
            not _envs.KVARN_DISABLE_REMAP
            and self._kvarn_topk() % self._remap_bs == 0
            and getattr(attn_metadata, "num_prefills", 0) == 0
            and ql_nope.shape[0] == num_reqs * rows_per_req
        ):
            return self._topk_remap_attention(
                ql_nope, q_pe, topk_indices, attn_metadata, actual_seq_lengths_query, num_reqs, rows_per_req, **kw
            )
        return self._block_materialize_attention(
            ql_nope, q_pe, topk_indices, attn_metadata, plan, actual_seq_lengths_query, actual_seq_lengths_key, **kw
        )

    def _topk_remap_gather(self, topk_indices, real_bt, num_reqs, rows_per_req: int = 1):
        """Gather the selected tokens' latent+rope rows (pool or record).

        Fixed-shape [num_reqs*rows_per_req*topk] gathers; branch-free (mask +
        where), so the remap materialize is graph-capturable. ``rows_per_req``
        is 1 for pure decode and 1+K for MTP verify (each query row carries
        its own topk selection into its own ws region). Returns bf16 rows.
        """
        R, ROPE, G = (self.kv_lora_rank, self.qk_rope_head_dim, self._kvarn_group)
        NB = R // 2
        topk = topk_indices.shape[-1]
        S = num_reqs * rows_per_req * topk
        max_t = real_bt.shape[1] * G - 1

        # [rows, 1, topk] -> flat [S]; clamp guards padded/dummy requests
        # whose selections may exceed the real block-table width.
        t = topk_indices.reshape(-1).to(torch.int64).clamp(0, max_t)  # [S]
        req = self._remap_req[:S]  # [S] constant: row // rows_per_req
        blk = real_bt[req, t // G]  # [S] physical block
        pos = t % G  # [S]
        slot = self._b2s_t[blk]  # [S]; <0 -> record
        from_pool = slot >= 0

        # pool source rows (rotated fp16)
        slot_s = torch.where(from_pool, slot, torch.full_like(slot, self._scratch_slot))
        pos_s = torch.where(from_pool, pos, torch.zeros_like(pos))
        lat_pool_g = self._lat_pool[slot_s, pos_s]  # [S, R] fp16
        rope_pool_g = self._rope_pool[slot_s, pos_s]  # [S, ROPE]

        # record source rows (per-token nibble gather)
        rec = self._cache.view(-1, self._rec)  # [num_blocks, REC]
        rec_rows = rec[blk]  # [S, REC] uint8
        ar_s = self._remap_ar[:S]  # [S] constant
        packed_g = rec_rows[:, : G * NB].view(S, G, NB)[ar_s, pos]  # [S, NB]
        # Contiguous nibble unpack + even/odd interleave (stack+reshape,
        # not strided 0::2/1::2 scatters — see kvarn_mla_dequant).
        lo = (packed_g & 0xF).to(torch.float16)
        hi = ((packed_g >> 4) & 0xF).to(torch.float16)
        # Signed-int4 nibbles (q - 8 encoding): >= 8 wraps negative.
        lo = lo - 16 * (lo > 7).to(torch.float16)
        hi = hi - 16 * (hi > 7).to(torch.float16)
        q16 = torch.stack((lo, hi), dim=-1).reshape(S, R)
        _, SCv, ZPv, SRv, RPv, _, _ = kvarn_mla_tile_layout(R, ROPE, G, self._kvarn_bits)
        scale_g = rec_rows[:, SCv : SCv + R * 2].view(torch.float16)  # [S, R]
        zp_g = rec_rows[:, ZPv : ZPv + R * 2].view(torch.float16)  # [S, R]
        srow_g = rec_rows[:, SRv : SRv + G * 2].view(torch.float16).view(S, G)[ar_s, pos]  # [S]
        lat_rec_g = ((q16 * scale_g + zp_g) * srow_g.unsqueeze(-1)).to(torch.bfloat16)
        rope_rec_g = (rec_rows[:, RPv : RPv + G * ROPE * 2].view(torch.float16).view(S, G, ROPE)[ar_s, pos]).to(
            torch.bfloat16
        )

        lat_sel = torch.where(from_pool.unsqueeze(-1), lat_pool_g.to(torch.bfloat16), lat_rec_g)
        rope_sel = torch.where(from_pool.unsqueeze(-1), rope_pool_g.to(torch.bfloat16), rope_rec_g)
        return lat_sel, rope_sel

    def _topk_remap_attention(
        self,
        ql_nope,
        q_pe,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        num_reqs,
        rows_per_req: int = 1,
        **kw,
    ):
        device = ql_nope.device
        topk = self._kvarn_topk()
        R, ROPE = (self.kv_lora_rank, self.qk_rope_head_dim)
        rows = num_reqs * rows_per_req

        lat_ws, rope_ws = AscendKVarNSFABackend.workspace(self._ws_rows, R, ROPE, device)
        dst = self._remap_dst[: rows * topk]
        kernel_ok = self._try_gather_dequant_kernel(
            topk_indices, attn_metadata.block_table, dst, lat_ws, rope_ws, num_reqs, rows_per_req
        )
        if kernel_ok:
            pass  # kernel wrote the compact rows in place
        else:
            lat_sel, rope_sel = self._topk_remap_gather(topk_indices, attn_metadata.block_table, num_reqs, rows_per_req)
            lat_ws[dst] = lat_sel
            rope_ws[dst] = rope_sel

        lat_paged = lat_ws.view(-1, self._remap_bs, 1, R)
        rope_paged = rope_ws.view(-1, self._remap_bs, 1, ROPE)

        # Remapped indices for the sparse call: row g's slot j is the ws
        # position g*pad + j (a constant). For multi-row verify the indexer
        # emits -1 in the slots beyond a row's sequence; pass those through
        # (the op's own padding contract, same as the stock paged path)
        # instead of relying on the per-request length, which cannot express
        # per-row counts. Pure decode keeps the raw constants and masks via
        # remap_lens exactly as before.
        if rows_per_req == 1:
            ti = self._remap_ti[:num_reqs]
        else:
            raw = topk_indices.reshape(rows, 1, topk)
            ti = torch.where(raw >= 0, self._remap_ti[:rows], -1)

        # ql_nope is already in the rotated frame (H is baked into W_UK_T).
        q_rot = ql_nope if ql_nope.is_contiguous() else ql_nope.contiguous()
        # Key lengths: decode masks via the builder's min(seq, topk); verify
        # rows span the whole per-request ws region, so the constant
        # full-region length applies and validity rides on the -1s.
        key_lens = self._remap_lens[:num_reqs] if rows_per_req == 1 else self._remap_full_lens[:num_reqs]
        out = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            q_rot,
            q_pe,
            (lat_paged, rope_paged),
            ti,
            attn_metadata,
            actual_seq_lengths_query,
            key_lens,
            block_table=self._remap_bt[:num_reqs],
            sparse_mode=3,
            **kw,
        )
        # W_UV carries the inverse rotation: return the rotated output as-is.
        return out

    def _try_gather_dequant_kernel(
        self, topk_indices, real_bt, dst, lat_ws, rope_ws, num_reqs, rows_per_req: int = 1
    ) -> bool:
        """One fused AscendC op for the whole remap gather+dequant+scatter.

        Returns False (caller falls back to the PyTorch path) when the
        custom-op package lacks the kernel or KVARN_ASCENDC=0.
        """
        from vllm_ascend import envs as _envs

        if not _envs.KVARN_ASCENDC:
            return False
        op = getattr(torch.ops._C_ascend, "kvarn_gather_dequant", None)
        if op is None:
            return False
        if topk_indices.dtype != torch.int32 or real_bt.dtype != torch.int32:
            return False
        # The kernel resolves each selection's block via realBt[s / topk],
        # i.e. one block-table row PER QUERY ROW: expand each request's row
        # rows_per_req times (tiny; contiguous for the kernel's GM access).
        if rows_per_req > 1:
            real_bt = (
                real_bt[:num_reqs]
                .unsqueeze(1)
                .expand(-1, rows_per_req, -1)
                .reshape(num_reqs * rows_per_req, real_bt.shape[1])
                .contiguous()
            )
        G = self._kvarn_group
        topk = self._kvarn_topk()
        max_t = real_bt.shape[1] * G - 1
        # The kernel handles both record (flushed) and pool (unflushed) rows,
        # including the scratch/padded entries — no host-side overlay needed.
        op(
            self._cache.view(-1, self._rec),
            topk_indices.reshape(-1),
            real_bt,
            self._b2s_t,
            self._lat_pool,
            self._rope_pool,
            dst,
            lat_ws,
            rope_ws,
            self._scratch_slot,
            topk,
            max_t,
        )
        return True

    def _block_materialize_attention(
        self,
        ql_nope,
        q_pe,
        topk_indices,
        attn_metadata,
        plan,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        **kw,
    ):
        device = ql_nope.device
        R, ROPE, G = (self.kv_lora_rank, self.qk_rope_head_dim, self._kvarn_group)

        # Full-capacity workspace (persistent; includes the scratch block).
        lat_ws, rope_ws = AscendKVarNSFABackend.workspace(self._ws_rows, R, ROPE, device)

        if plan.captured:
            # Graph-stable path: always-run, capacity-padded. Padded entries
            # copy the scratch pool row / a valid record into scratch ws rows
            # that no block table or topk index references.
            lat_ws[plan.pool_dst_rows] = self._lat_pool.reshape(-1, R)[plan.pool_src_rows].to(torch.bfloat16)
            rope_ws[plan.pool_dst_rows] = self._rope_pool.reshape(-1, ROPE)[plan.pool_src_rows].to(torch.bfloat16)
            rec = self._cache.view(-1, self._rec)[plan.quant_block_ids]
            latent, rope = kvarn_mla_dequant(rec, R, ROPE, self._kvarn_bits, G, out_dtype=torch.bfloat16)
            lat_ws[plan.quant_dst_rows] = latent.reshape(-1, R)
            rope_ws[plan.quant_dst_rows] = rope.reshape(-1, ROPE)
        else:
            # Eager/piecewise path: exact-size short-circuits (host-count
            # branches are free here and skip all padding work).
            if plan.n_pool:
                lat_ws[plan.pool_dst_rows[: plan.n_pool]] = self._lat_pool.reshape(-1, R)[
                    plan.pool_src_rows[: plan.n_pool]
                ].to(torch.bfloat16)
                rope_ws[plan.pool_dst_rows[: plan.n_pool]] = self._rope_pool.reshape(-1, ROPE)[
                    plan.pool_src_rows[: plan.n_pool]
                ].to(torch.bfloat16)
            if plan.n_quant:
                rec = self._cache.view(-1, self._rec)[plan.quant_block_ids[: plan.n_quant]]
                latent, rope = kvarn_mla_dequant(rec, R, ROPE, self._kvarn_bits, G, out_dtype=torch.bfloat16)
                n_dst = plan.n_quant * G
                lat_ws[plan.quant_dst_rows[:n_dst]] = latent.reshape(-1, R)
                rope_ws[plan.quant_dst_rows[:n_dst]] = rope.reshape(-1, ROPE)

        # PA_BSND layout for the sparse op: [blocks, G, 1(head), dim]
        lat_paged = lat_ws.view(-1, G, 1, R)
        rope_paged = rope_ws.view(-1, G, 1, ROPE)

        # ql_nope is already in the rotated frame (H is baked into W_UK_T).
        q_rot = ql_nope if ql_nope.is_contiguous() else ql_nope.contiguous()
        out = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            q_rot,
            q_pe,
            (lat_paged, rope_paged),
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=plan.ws_block_table,
            sparse_mode=3,
            **kw,
        )
        # W_UV carries the inverse rotation: return the rotated output as-is.
        return out
