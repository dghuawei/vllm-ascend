# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVarN metadata builder for Ascend sparse-MLA (SFA) models, e.g. GLM-5.x.

KVarN is a quantization mode of the stock SFA backend (the TurboQuant /
sparse-C8 pattern): the impl branches live in ``attention/sfa_v1.py``
behind ``AscendSFAImpl.enable_sparse_sfa_kvarn``, and the shared state in
``quantization/methods/kv_cache/kvarn/runtime.py``. The one deliberate
deviation from the TurboQuant integration shape is this file: TQ has no
per-step plan, while the KVarN pool/record/flush lifecycle genuinely needs
a metadata builder — it delegates the stock SFA build and layers the
per-step pool lifecycle on top:

- reclaim (between steps/replays): slots of blocks that left every
  request's block table are flushed (complete), retired (complete sinks,
  kept fp16 for byte-identical prefix-cache re-adoption) or discarded
  (partial).
- flush: completed tiles for every layer are Sinkhorn-balanced, RTN-packed
  and written into the packed uint8 main cache (one ~400 B/token tile
  record per block).
- plan: per-step write/materialize plans (flat pool rows, ws block table,
  remap lens) staged into persistent buffers so captured graphs observe
  fresh plans without any Python running.

Graph support: every tensor the captured region reads lives in a
persistent buffer updated in place between replays (the KVarN upstream
CUDA-graph design), so the builder declares UNIFORM_BATCH support.
The indexer cache is untouched (stays fp16/int8 per its own config).
"""

from __future__ import annotations

import torch
from vllm.config import get_current_vllm_config_or_none, set_current_vllm_config
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder

from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl
from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import kvarn_mla_config
from vllm_ascend.quantization.methods.kv_cache.kvarn.runtime import (
    KVARN_REMAP_BS,
    KVarNRuntime,
    _kvarn_index_topk,
    _kvarn_token_expand,
    _KVarNSFAPersistent,
    _KVarNSFAPlan,
    _KVarNSharedState,
)


class AscendKVarNSFABackend(AscendSFABackend):
    """Routing shim: selects the KVarN lifecycle builder for kvarn layers.

    The impl itself is dissolved into ``AscendSFAImpl`` (quantization-mode
    branches behind ``enable_sparse_sfa_kvarn``); this class exists ONLY as
    the builder-selection discriminator. ``get_builder_cls`` has no
    arguments and cannot see the layer, so the per-layer dtype must arrive
    through the backend CLASS the platform picks per layer group — never
    through the ambient config context: the spec-decode proposer creates the
    DRAFT groups' builders via the draft layer's backend while the MAIN
    (kvarn) config is current, and a context-based check would hand the
    draft a fully-powered KVarN builder that rebinds the main impls to its
    own pool/persist state and cross-wires the lifecycle with the draft's
    block tables (found the hard way on the Phase 0 reorg).
    """

    @staticmethod
    def get_builder_cls() -> type[AscendKVarNSFAMetadataBuilder]:
        return AscendKVarNSFAMetadataBuilder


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
        self._engine_impls: list[AscendSFAImpl] | None = None
        # Resolve the stock SFA builder CLASS eagerly: its resolution reads
        # the current-vllm-config context, which is alive at builder
        # construction (initialize_attn_backend) but NOT at step build time.
        # The builder instance itself is created lazily.
        if get_current_vllm_config_or_none() is None:
            with set_current_vllm_config(vllm_config):
                self._inner_cls = self._resolve_inner_cls()
        else:
            self._inner_cls = self._resolve_inner_cls()
        self._inner_builder = None

    @staticmethod
    def _resolve_inner_cls():
        try:
            # The STOCK builder (bypassing the KVarN branch in
            # AscendSFABackend.get_builder_cls, which would return this
            # class and recurse forever).
            return AscendSFABackend.get_stock_builder_cls()
        except Exception:
            # Outside a full engine context (unit tests), the stock
            # resolution needs ascend-config/CP state; the plain builder is
            # the correct default and is never exercised there.
            from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder

            return AscendSFAMetadataBuilder

    def engine_impls(self) -> list[AscendSFAImpl]:
        if self._engine_impls is None:
            cfg = self.vllm_config
            self._engine_impls = [i for i in KVarNRuntime.impls if getattr(i, "vllm_config", None) is cfg]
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
        # Per-request valid selection bounds for the remapped sparse call.
        # CONTRACT (pinned by test_sparse_op_contract.py): the op masks by
        # POSITION — selection j is attended iff ti[b, j] < len[b]. Decode
        # ti values are per-request OFFSET (b*pad + j), so the bound must be
        # the request's ws region base plus its valid selection count
        # min(seq_len, topk). (A plain min(seq, topk) bound masked every
        # request but the first at concurrency >= 2 — a latent non-MTP bug;
        # MTP serves only run the verify scheme and never noticed. Padded
        # requests beyond num_reqs keep 0 so a replay never attends stale
        # workspace rows.)
        topk = self.topk
        pad = ((topk + KVARN_REMAP_BS - 1) // KVARN_REMAP_BS) * KVARN_REMAP_BS
        h_lens = p.h_remap_lens
        h_plain = p.h_plain_lens
        h_lens.zero_()
        h_plain.zero_()
        for b, s in enumerate(seq_lens):
            h_lens[b] = b * pad + (s if s < topk else topk)
            h_plain[b] = s if s < topk else topk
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
