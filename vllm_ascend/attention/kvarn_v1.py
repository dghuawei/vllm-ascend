# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVarN attention backend for Ascend NPU (dense GQA models).

Port of the KVarN reference backend (github.com/huawei-csl/KVarN,
``vllm/v1/attention/backends/kvarn_attn.py``) to vllm-ascend, PyTorch-only:

- Quantize/dequantize via the pure-torch KVarN core
  (``vllm_ascend.quantization.methods.kv_cache.kvarn``).
- Attention via ``torch_npu.npu_fusion_attention`` (TND varlen, cumulative
  seq lengths) on a materialized fp16 buffer — the KVarN "materialize"
  design. The fused Triton decode kernel is intentionally not ported.

Lifecycle (enforce-eager MVP):
- write (in forward): rotate K/V by the Hadamard matrix and scatter rows
  into a per-layer fp16 tail pool.
- flush (in the metadata builder, between steps): tiles whose ``group``
  tokens are all present (and are not the request's attention-sink block)
  are Sinkhorn-balanced, RTN-packed, and written to the paged uint8 cache.
- read (in forward): materialize each request's sequence (sink + tail from
  the pool, full blocks from packed records) into a shared fp16 buffer and
  run varlen flash attention with rotated queries.

Block ids are shared across layers (vLLM semantics), so pool-slot
bookkeeping lives in one process-wide state and every layer's pool
advances in lockstep.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import accumulate

import torch
import torch_npu
from vllm.v1.attention.backend import (  # type: ignore
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
)

from vllm_ascend import envs
from vllm_ascend.quantization.methods.kv_cache.kvarn import KVARN_CACHE_DTYPES
from vllm_ascend.quantization.methods.kv_cache.kvarn.config import KVarNConfig
from vllm_ascend.quantization.methods.kv_cache.kvarn.sinkhorn import (
    variance_normalize_batched,
)
from vllm_ascend.quantization.methods.kv_cache.kvarn.store import (
    kvarn_store_tile_k_batch_from_sinkhorn,
    kvarn_store_tile_v_batch_from_sinkhorn,
)


def _hadamard(head_dim: int, device: torch.device) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix (self-inverse), fp16."""
    h = torch.ones(1, 1, dtype=torch.float32)
    while h.shape[0] < head_dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    assert h.shape == (head_dim, head_dim)
    return (h / math.sqrt(head_dim)).to(device=device, dtype=torch.float16)


def _mat_buf_rows() -> int:
    return int(envs.KVARN_MAT_ROWS or 32768)


class _KVarNSharedState:
    """Process-wide pool-slot bookkeeping shared by every KVarN layer."""

    def __init__(self, group: int, grow_hint: int = 4096):
        self.group = group
        self.capacity = max(grow_hint, 1)
        self.block_to_slot = torch.full((self.capacity,), -1, dtype=torch.int64)
        self.sinks = torch.zeros(self.capacity, dtype=torch.bool)
        self.slot_block: list[int] = []
        self.free_slots: list[int] = []
        self.num_slots = 0
        # Post-step row count per slot-holding block (how full the block is
        # once this step's scheduled writes land). The reclaim consults it
        # when the owner is gone from every block table (finished or
        # preempted): complete blocks are flushed/retired, partial ones
        # discarded. Keyed by block id and popped on every free, so a
        # recycled id never inherits its dead owner's watermark.
        self.block_fill: dict[int, int] = {}
        # Complete sink blocks of dead requests, kept fp16-resident so a
        # prefix-cache hit re-adopts them byte-identically. blk -> slot;
        # insertion order is age (evict-oldest on pool exhaustion).
        self.retired_sinks: dict[int, int] = {}

    def live_slots(self) -> int:
        """Slots currently held (allocated but not on the free list)."""
        return self.num_slots - len(self.free_slots)

    def ensure_blocks(self, num_blocks: int) -> None:
        if num_blocks <= self.capacity:
            return
        new_cap = self.capacity
        while new_cap < num_blocks:
            new_cap *= 2
        block_to_slot = torch.full((new_cap,), -1, dtype=torch.int64)
        block_to_slot[: self.capacity] = self.block_to_slot
        self.block_to_slot = block_to_slot
        sinks = torch.zeros(new_cap, dtype=torch.bool)
        sinks[: self.capacity] = self.sinks
        self.sinks = sinks
        self.capacity = new_cap

    def alloc_slot(self) -> int:
        if self.free_slots:
            return self.free_slots.pop()
        slot = self.num_slots
        self.num_slots += 1
        self.slot_block.append(-1)
        return slot

    def free_slot(self, slot: int) -> None:
        blk = self.slot_block[slot]
        if blk >= 0:
            self.block_to_slot[blk] = -1
            self.sinks[blk] = False
            self.block_fill.pop(blk, None)
            self.retired_sinks.pop(blk, None)
        self.slot_block[slot] = -1
        self.free_slots.append(slot)


@dataclass
class _FAGroup:
    """A set of requests served by one varlen attention call.

    ``q_row_start`` / ``kv_row_start`` are global offsets into this step's
    query rows and materialize-buffer rows; the group's rows are contiguous.
    """

    reqs: list[int]
    q_row_start: int
    kv_row_start: int
    total_q: int
    total_kv: int
    all_qlen_1: bool


@dataclass
class AscendKVarNMetadata:
    """Host-built plan consumed by every layer's impl in one step."""

    num_reqs: int
    num_input_tokens: int
    query_lens: list[int]
    seq_lens: list[int]
    # write plan (device int64 / bool): pool scatter of this step's tokens
    write_valid: torch.Tensor
    write_slots: torch.Tensor
    write_pos: torch.Tensor
    # read plan (device int64)
    pool_src_rows: torch.Tensor
    pool_dst_rows: torch.Tensor
    quant_block_ids: torch.Tensor
    quant_dst_rows: torch.Tensor
    total_rows: int
    # per-row request ownership (for causal-mask construction)
    q_owner: torch.Tensor  # [N] int32: request idx of each query row
    q_abs_pos: torch.Tensor  # [N] int32: absolute kv position of each q row
    kv_owner: torch.Tensor  # [total_rows] int32: request idx of each row
    kv_pos: torch.Tensor  # [total_rows] int32: position within request
    fa_groups: list[_FAGroup] = field(default_factory=list)


class AscendKVarNBackend(AttentionBackend):
    """Registration surface and process-wide registries for KVarN."""

    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = True
    supported_kv_cache_dtypes = ["auto", "float16", "bfloat16", *KVARN_CACHE_DTYPES]

    _impls: list[AscendKVarNImpl] = []
    _H_cache: dict[tuple[int, str], torch.Tensor] = {}
    _mat_bufs: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def get_name() -> str:
        # Must be a valid AttentionBackendEnum member; Ascend backends share
        # CUSTOM (the platform hook routes by selector config, not enum).
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[AscendKVarNImpl]:
        return AscendKVarNImpl

    @staticmethod
    def get_builder_cls() -> type[AscendKVarNMetadataBuilder]:
        return AscendKVarNMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "",
    ) -> tuple[int, ...]:
        cfg = KVarNConfig.from_cache_dtype(cache_dtype_str, head_size)
        assert cfg.group == block_size, f"KVarN tile size {cfg.group} must equal block size {block_size}"
        return (num_blocks, num_kv_heads, cfg.tile_bytes_aligned)

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [128, 64]

    @classmethod
    def hadamard(cls, head_dim: int, device: torch.device) -> torch.Tensor:
        key = (head_dim, str(device))
        if key not in cls._H_cache:
            cls._H_cache[key] = _hadamard(head_dim, device)
        return cls._H_cache[key]

    @classmethod
    def mat_buffer(
        cls, num_kv_heads: int, head_size: int, rows: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Separate contiguous K and V materialize buffers (see note)."""
        key = (num_kv_heads, head_size, str(device))
        rows = max(rows, _mat_buf_rows())
        bufs = cls._mat_bufs.get(key)
        if bufs is None or bufs[0].shape[0] < rows:
            # NOTE: K and V are deliberately separate allocations. Passing
            # V as a view of a shared [2, rows, ...] block put its base at a
            # ~16 MB storage offset, and npu_fusion_attention was observed
            # returning garbage for such inputs depending on allocation
            # history (execution-order-sensitive CANN behavior).
            cls._mat_bufs[key] = (
                torch.zeros(rows, num_kv_heads, head_size, dtype=torch.float16, device=device),
                torch.zeros(rows, num_kv_heads, head_size, dtype=torch.float16, device=device),
            )
        return cls._mat_bufs[key]


def _dequant_records_k(rec: torch.Tensor, cfg: KVarNConfig) -> torch.Tensor:
    """[B, Hk, T] uint8 records -> [B, group, Hk, D] fp16 K (rotated)."""
    B, Hk, _ = rec.shape
    G, D = cfg.group, cfg.head_dim
    pack_k = 8 // cfg.key_bits
    mask = (1 << cfg.key_bits) - 1
    packed = rec[..., cfg.k_packed_offset : cfg.k_packed_offset + cfg.k_packed_bytes]
    packed = packed.reshape(B, Hk, D, G // pack_k)
    q = torch.empty(B, Hk, D, G, dtype=torch.float32, device=rec.device)
    for j in range(pack_k):
        q[..., j::pack_k] = ((packed >> (j * cfg.key_bits)) & mask).float()
    s_col = rec[..., cfg.k_s_col_offset : cfg.k_s_col_offset + D * 2].view(torch.float16).float()
    zp = rec[..., cfg.k_zp_offset : cfg.k_zp_offset + D * 2].view(torch.float16).float()
    s_row = rec[..., cfg.k_s_row_offset : cfg.k_s_row_offset + G * 2].view(torch.float16).float()
    out = (q * s_col.unsqueeze(-1) + zp.unsqueeze(-1)) * s_row.unsqueeze(-2)
    return out.permute(0, 3, 1, 2).to(torch.float16)


def _dequant_records_v(rec: torch.Tensor, cfg: KVarNConfig) -> torch.Tensor:
    """[B, Hk, T] uint8 records -> [B, group, Hk, D] fp16 V (rotated)."""
    B, Hk, _ = rec.shape
    G, D = cfg.group, cfg.head_dim
    pack_v = 8 // cfg.value_bits
    mask = (1 << cfg.value_bits) - 1
    packed = rec[..., cfg.v_packed_offset : cfg.v_packed_offset + cfg.v_packed_bytes]
    packed = packed.reshape(B, Hk, G, D // pack_v)
    q = torch.empty(B, Hk, G, D, dtype=torch.float32, device=rec.device)
    for j in range(pack_v):
        q[..., j::pack_v] = ((packed >> (j * cfg.value_bits)) & mask).float()
    s_col = rec[..., cfg.v_s_col_offset : cfg.v_s_col_offset + D * 2].view(torch.float16).float()
    s_row = rec[..., cfg.v_s_row_offset : cfg.v_s_row_offset + G * 2].view(torch.float16).float()
    zp = rec[..., cfg.v_zp_offset : cfg.v_zp_offset + G * 2].view(torch.float16).float()
    out = (q * s_row.unsqueeze(-1) + zp.unsqueeze(-1)) * s_col.unsqueeze(-2)
    return out.permute(0, 2, 1, 3).to(torch.float16)


def _pack_record(
    record: torch.Tensor,
    rec_k: dict[str, torch.Tensor],
    rec_v: dict[str, torch.Tensor],
    cfg: KVarNConfig,
) -> None:
    """Scatter store() outputs into the packed tile record layout."""
    nB, Hk, _ = record.shape
    G, D = cfg.group, cfg.head_dim

    def put_fp16(t: torch.Tensor, off: int, n: int) -> None:
        record[:, :, off : off + n] = t.view(torch.uint8).reshape(nB, Hk, n)

    record[:, :, cfg.k_packed_offset : cfg.k_packed_offset + cfg.k_packed_bytes] = rec_k["q_packed_uint8"].reshape(
        nB, Hk, -1
    )
    put_fp16(rec_k["s_col_K"], cfg.k_s_col_offset, D * 2)
    put_fp16(rec_k["zp_K"], cfg.k_zp_offset, D * 2)
    put_fp16(rec_k["s_row_K"], cfg.k_s_row_offset, G * 2)
    record[:, :, cfg.v_packed_offset : cfg.v_packed_offset + cfg.v_packed_bytes] = rec_v["q_packed_uint8"].reshape(
        nB, Hk, -1
    )
    put_fp16(rec_v["s_col_V"], cfg.v_s_col_offset, D * 2)
    put_fp16(rec_v["s_row_V"], cfg.v_s_row_offset, G * 2)
    put_fp16(rec_v["zp_V"], cfg.v_zp_offset, G * 2)


class AscendKVarNMetadataBuilder(AttentionMetadataBuilder):
    """Per-group metadata builder owning the pool lifecycle.

    ``build`` runs eagerly every step (enforce-eager MVP) and performs, in
    order: reclaim dead blocks (flushing complete ones so a prefix-cache
    hit finds a valid record, retiring complete sinks, discarding
    partials), clear-then-mark sinks, pre-assign slots for incoming
    blocks, flush completed tiles across every layer (ground-truth
    completeness from the block table), then emit the read/write plans.
    """

    _cudagraph_support = AttentionCGSupport.NEVER

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.cfg = KVarNConfig.from_cache_dtype(vllm_config.cache_config.cache_dtype, kv_cache_spec.head_size)
        self.num_kv_heads = kv_cache_spec.num_kv_heads
        self.head_size = kv_cache_spec.head_size
        assert self.cfg.group == kv_cache_spec.block_size, (
            f"KVarN tile size {self.cfg.group} must equal block size {kv_cache_spec.block_size}"
        )
        self.shared: _KVarNSharedState | None = None
        self.pool_slots_cap = self.cfg.pool_slots(
            vllm_config.scheduler_config.max_num_seqs, vllm_config.scheduler_config.max_num_batched_tokens
        )
        self._engine_impls: list[AscendKVarNImpl] | None = None

    def engine_impls(self) -> list[AscendKVarNImpl]:
        """This engine's KVarN impls, resolved lazily at first build.

        Model layers (and their impls) are constructed before the attention
        backend is initialized, so by the first build() the registry holds
        every impl of this engine; stale impls from previous engines in the
        same process are filtered out by vllm_config identity.
        """
        if self._engine_impls is None:
            self._engine_impls = [
                impl for impl in AscendKVarNBackend._impls if getattr(impl, "vllm_config", None) is self.vllm_config
            ]
            for impl in self._engine_impls:
                impl.wanted_pool_slots = max(getattr(impl, "wanted_pool_slots", 0), self.pool_slots_cap)
        return self._engine_impls

    def build_for_cudagraph_capture(self, common_attn_metadata):
        raise NotImplementedError(
            "KVarN on Ascend requires --enforce-eager; graph capture is not supported by the materialize MVP path"
        )

    def update_block_table(self, metadata, blk_table, slot_mapping) -> None:
        pass  # plans are rebuilt from scratch every step

    def _shared_state(self, min_blocks: int) -> _KVarNSharedState:
        if self.shared is None:
            self.shared = _KVarNSharedState(self.cfg.group, 2 * min_blocks)
        else:
            self.shared.ensure_blocks(min_blocks)
        return self.shared

    def _flush_slots(self, slots: list[int], blocks: list[int]) -> None:
        """Flush completed tiles for every layer of this engine."""
        impls = [i for i in self.engine_impls() if i._cache is not None]
        if impls:
            impls[0].flush_slots(slots, blocks, impls)

    def _evict_oldest_retired_sink(self) -> None:
        """Flush the oldest retired sink to int4 and free its slot.

        Bounded retention: a later prefix-cache hit still finds a valid
        record (just no longer the fp16 original).
        """
        if not self.shared.retired_sinks:
            return
        blk, slot = next(iter(self.shared.retired_sinks.items()))
        del self.shared.retired_sinks[blk]
        self._flush_slots([slot], [blk])
        self.shared.free_slot(slot)

    def build(self, common_prefix_len: int = 0, common_attn_metadata=None, **_):
        cam = common_attn_metadata
        cfg = self.cfg
        group = cfg.group
        num_reqs = cam.num_reqs
        num_tokens = cam.num_input_tokens

        block_table = cam.block_table_tensor.cpu()
        # Prefer _seq_lens_cpu (always available) over seq_lens_cpu (None in
        # async scheduling mode) — the same fallback chain as the SFA path.
        if cam._seq_lens_cpu is not None:
            seq_lens_cpu = cam._seq_lens_cpu[:num_reqs]
        elif cam.seq_lens_cpu is not None:
            seq_lens_cpu = cam.seq_lens_cpu[:num_reqs]
        else:
            seq_lens_cpu = cam.seq_lens[:num_reqs].to("cpu")
        seq_lens = seq_lens_cpu.tolist()
        qsl_cpu = cam.query_start_loc_cpu
        if qsl_cpu is None:
            qsl_cpu = cam.query_start_loc[: num_reqs + 1].to("cpu")
        q_lens = (qsl_cpu[1:] - qsl_cpu[:-1]).tolist()[:num_reqs]
        slot_mapping = (
            cam.slot_mapping.cpu()[:num_tokens] if cam.slot_mapping is not None else torch.empty(0, dtype=torch.int64)
        )

        n_blocks_per_req = [(s + group - 1) // group for s in seq_lens]
        max_block_id = max((int(block_table[b, n - 1]) for b, n in enumerate(n_blocks_per_req) if n), default=0)
        shared = self._shared_state(max_block_id + 1)
        # Resolve engine impls on the first build so wanted_pool_slots is
        # set BEFORE the first forward allocates the pools (a later raise
        # would force a regrow; _ensure_pool preserves rows, but the pool
        # should simply never need to grow mid-flight).
        self.engine_impls()

        # 1) reclaim slots of blocks no longer referenced by any request
        # (finished or preempted owners). A COMPLETE block is flushed first —
        # vLLM's prefix cache may hand it to a future request, which must
        # find a valid record (a plain discard would leave the previous
        # occupant's stale bytes for the cache hit to read). A COMPLETE sink
        # is RETIRED instead: it stays fp16-resident so a prefix-cache hit
        # re-adopts it byte-identically; eviction (flush to int4) happens on
        # pool exhaustion, oldest first. A PARTIAL block is safe to discard:
        # vLLM never prefix-caches partial blocks.
        active_blocks = set()
        for b, n in enumerate(n_blocks_per_req):
            if n:
                active_blocks.update(block_table[b, :n].tolist())
        reclaim_flush_slots: list[int] = []
        reclaim_flush_blocks: list[int] = []
        for slot in range(shared.num_slots):
            blk = shared.slot_block[slot]
            if blk < 0 or blk in active_blocks or blk in shared.retired_sinks:
                continue
            if shared.block_fill.get(blk, 0) >= group:
                if bool(shared.sinks[blk]):
                    shared.retired_sinks[blk] = slot
                else:
                    reclaim_flush_slots.append(slot)
                    reclaim_flush_blocks.append(blk)
            else:
                shared.free_slot(slot)
        if reclaim_flush_slots:
            self._flush_slots(reclaim_flush_slots, reclaim_flush_blocks)
            for slot in reclaim_flush_slots:
                shared.free_slot(slot)

        # 2) mark the sink (first) block of every live request — clear-then-
        # mark over the active blocks, so an id recycled into an interior
        # position never inherits its dead owner's pin (a stale pin would
        # both exclude the block from flush and wrongly retire it at death).
        for b, n in enumerate(n_blocks_per_req):
            for j in range(n):
                shared.sinks[int(block_table[b, j])] = False
        for b, n in enumerate(n_blocks_per_req):
            if n:
                shared.sinks[int(block_table[b, 0])] = True

        # 3) pre-assign pool slots for blocks receiving tokens this step
        valid_slots = slot_mapping[slot_mapping >= 0].tolist()
        need_slots = {sm // group for sm in valid_slots}
        for blk in need_slots:
            shared.ensure_blocks(blk + 1)
            if blk in shared.retired_sinks:
                # The block id was recycled to a new writer (its hash was
                # evicted at reallocation): retirement ends here — a stale
                # retirement must not let a later evict-oldest flush this
                # slot's NEW partial rows underneath the live owner. The
                # slot transfers cleanly; only written positions are ever
                # read or flushed.
                del shared.retired_sinks[blk]
            if shared.block_to_slot[blk].item() < 0:
                if shared.live_slots() >= self.pool_slots_cap:
                    # Pool exhausted: evict the oldest retired sink (flush
                    # to int4 so a later prefix hit still finds a valid
                    # record) before giving up.
                    self._evict_oldest_retired_sink()
                if shared.live_slots() >= self.pool_slots_cap:
                    raise RuntimeError(
                        f"KVarN pool slot overflow: live_slots={shared.live_slots()} "
                        f">= pool_slots_cap={self.pool_slots_cap}. "
                        "Increase the fp16 tail-pool budget (KVARN pool sizing)."
                    )
                slot = shared.alloc_slot()
                shared.slot_block[slot] = blk
                shared.block_to_slot[blk] = slot

        # 4) flush tiles completed by PAST steps (skip sink blocks).
        # Completeness is ground truth from the block table — a block is
        # complete iff its request wrote all group rows before this step,
        # (j+1)*group <= seq_len - q_len — the same derivation as the SFA
        # path. The previous accumulated slot_fill counter could not tell
        # owners of a recycled block id apart: across an idle gap no build
        # runs to reclaim the dead owner's slot, the new owner adopted the
        # stale counter, and the summed count flushed the new owner's
        # PARTIAL block mid-fill.
        past_written = [s - q for s, q in zip(seq_lens, q_lens)]
        flush_slots: list[int] = []
        flush_blocks: list[int] = []
        flush_seen: set[int] = set()
        for b, n in enumerate(n_blocks_per_req):
            for j in range(n):
                blk = int(block_table[b, j])
                slot = int(shared.block_to_slot[blk])
                if (
                    slot >= 0
                    and blk not in flush_seen
                    and not bool(shared.sinks[blk])
                    and past_written[b] >= (j + 1) * group
                ):
                    flush_seen.add(blk)
                    flush_slots.append(slot)
                    flush_blocks.append(blk)
        if flush_slots:
            self._flush_slots(flush_slots, flush_blocks)
            for slot in flush_slots:
                shared.free_slot(slot)

        # 6) write plan for this step's new tokens
        dev = self.device
        if num_tokens:
            sm_all = slot_mapping.to(torch.int64)
            valid = sm_all >= 0
            smv = sm_all[valid]
            write_slots = shared.block_to_slot[smv // group].to(dev)
            write_pos = (smv % group).to(dev)
            write_valid = valid.to(dev)
        else:
            write_slots = write_pos = write_valid = torch.empty(0, dtype=torch.int64, device=dev)

        # 7) read (materialize) plan over each request's full sequence.
        # Also record the post-step fill watermark for every slot-holding
        # block (seq_lens include this step's scheduled window, so rem is
        # the fill AFTER the forward lands): the reclaim consults it when
        # the owner is gone from every block table — complete blocks are
        # flushed/retired, partial ones discarded.
        pool_src: list[int] = []
        pool_dst: list[int] = []
        quant_blocks: list[int] = []
        quant_dst: list[int] = []
        row = 0
        req_rows: list[tuple[int, int]] = []
        for b, n in enumerate(n_blocks_per_req):
            start = row
            for j in range(n):
                blk = int(block_table[b, j])
                slot = int(shared.block_to_slot[blk])
                rem = min(group, seq_lens[b] - j * group)
                if slot >= 0:
                    shared.block_fill[blk] = rem
                    base = slot * group
                    pool_src.extend(range(base, base + rem))
                    pool_dst.extend(range(row, row + rem))
                else:
                    quant_blocks.append(blk)
                    quant_dst.extend(range(row, row + rem))
                row += rem
            req_rows.append((start, row))
        total_rows = row

        # 8) group requests into FA calls bounded by the buffer row budget
        # and the causal-mask cell budget (explicit bool mask, True=blocked:
        # the CANN FA mask convention on this build; sparse_mode=3 was
        # measured incorrect for varlen causal). A single request longer
        # than the budget forms its own (oversized) group — the buffer
        # grows to cover it.
        mat_rows = max(_mat_buf_rows(), max(seq_lens, default=0))
        mask_cell_cap = 1 << 26  # 64M bool cells per attention call
        fa_groups: list[_FAGroup] = []
        cur: list[int] = []
        cur_q = cur_kv = 0
        q_cursor = kv_cursor = 0
        for b in range(num_reqs):
            ql, sl = q_lens[b], seq_lens[b]
            need_group = cur and (cur_kv + sl > mat_rows or (cur_q + ql) * (cur_kv + sl) > mask_cell_cap)
            if need_group:
                fa_groups.append(
                    _FAGroup(
                        reqs=cur,
                        q_row_start=q_cursor,
                        kv_row_start=kv_cursor,
                        total_q=cur_q,
                        total_kv=cur_kv,
                        all_qlen_1=all(q_lens[i] == 1 for i in cur),
                    )
                )
                q_cursor += cur_q
                kv_cursor += cur_kv
                cur, cur_q, cur_kv = [], 0, 0
            cur.append(b)
            cur_q += ql
            cur_kv += sl
        if cur:
            fa_groups.append(
                _FAGroup(
                    reqs=cur,
                    q_row_start=q_cursor,
                    kv_row_start=kv_cursor,
                    total_q=cur_q,
                    total_kv=cur_kv,
                    all_qlen_1=all(q_lens[i] == 1 for i in cur),
                )
            )

        # 9) per-row ownership / absolute positions for causal masks
        q_owner: list[int] = []
        q_abs: list[int] = []
        for b in range(num_reqs):
            hist = seq_lens[b] - q_lens[b]
            q_owner.extend([b] * q_lens[b])
            q_abs.extend(range(hist, seq_lens[b]))
        kv_owner: list[int] = []
        kv_pos: list[int] = []
        for b in range(num_reqs):
            kv_owner.extend([b] * seq_lens[b])
            kv_pos.extend(range(seq_lens[b]))

        return AscendKVarNMetadata(
            num_reqs=num_reqs,
            num_input_tokens=num_tokens,
            query_lens=q_lens,
            seq_lens=seq_lens,
            write_valid=write_valid,
            write_slots=write_slots,
            write_pos=write_pos,
            pool_src_rows=torch.tensor(pool_src, dtype=torch.int64, device=dev),
            pool_dst_rows=torch.tensor(pool_dst, dtype=torch.int64, device=dev),
            quant_block_ids=torch.tensor(quant_blocks, dtype=torch.int64, device=dev),
            quant_dst_rows=torch.tensor(quant_dst, dtype=torch.int64, device=dev),
            total_rows=total_rows,
            q_owner=torch.tensor(q_owner, dtype=torch.int32, device=dev),
            q_abs_pos=torch.tensor(q_abs, dtype=torch.int32, device=dev),
            kv_owner=torch.tensor(kv_owner, dtype=torch.int32, device=dev),
            kv_pos=torch.tensor(kv_pos, dtype=torch.int32, device=dev),
            fa_groups=fa_groups,
        )


class AscendKVarNImpl(AttentionImpl):
    """Per-layer KVarN attention: rotate, pool-write, materialize, FA."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        if sinks is not None:
            raise NotImplementedError("KVarN does not support attention sinks param")
        if kv_cache_dtype not in KVARN_CACHE_DTYPES:
            raise ValueError(f"AscendKVarNImpl requires a kvarn_* kv_cache_dtype, got {kv_cache_dtype!r}")
        if head_size != 128:
            raise NotImplementedError(f"KVarN on Ascend currently supports head_size=128, got {head_size}")
        if sliding_window is not None:
            raise NotImplementedError("KVarN on Ascend does not support sliding-window layers")
        if alibi_slopes is not None:
            raise NotImplementedError("KVarN does not support ALiBi slopes")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(f"KVarN supports DECODER attention only, got {attn_type}")
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads if num_kv_heads else num_heads
        assert self.num_heads % self.num_kv_heads == 0
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.scale = float(scale)
        self.kv_cache_dtype = kv_cache_dtype
        self.cfg = KVarNConfig.from_cache_dtype(kv_cache_dtype, head_size)
        self.sliding_window = None
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.wanted_pool_slots = 0
        self._pool_slots = 0
        self._K_pool: torch.Tensor | None = None
        self._V_pool: torch.Tensor | None = None
        self._cache: torch.Tensor | None = None
        from vllm.config import get_current_vllm_config_or_none

        self.vllm_config = get_current_vllm_config_or_none()
        AscendKVarNBackend._impls.append(self)

    def _ensure_pool(self, device: torch.device) -> None:
        need = self.wanted_pool_slots or 8
        if self._K_pool is not None and self._pool_slots >= need:
            return
        # Growth must preserve live rows: wanted_pool_slots can rise after
        # forwards have already written the pool (the builder resolves
        # engine impls lazily), and a fresh-zeros realloc would wipe every
        # unflushed block.
        grow = max(need, self._pool_slots)
        G, D, Hk = self.cfg.group, self.head_size, self.num_kv_heads
        new_k = torch.zeros(grow, G, Hk, D, dtype=torch.float16, device=device)
        new_v = torch.zeros(grow, G, Hk, D, dtype=torch.float16, device=device)
        if self._K_pool is not None:
            new_k[: self._pool_slots] = self._K_pool
            new_v[: self._pool_slots] = self._V_pool
        self._K_pool = new_k
        self._V_pool = new_v
        self._pool_slots = grow

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        pass

    # ── write path ────────────────────────────────────────────────────
    def _write_pool(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        md: AscendKVarNMetadata,
        H: torch.Tensor,
    ) -> None:
        N = key.shape[0]
        if N == 0 or md.write_slots.numel() == 0:
            return
        k = key.view(N, self.num_kv_heads, self.head_size).to(torch.float16)
        v = value.view(N, self.num_kv_heads, self.head_size).to(torch.float16)
        k_rot = torch.einsum("nhd,de->nhe", k, H)
        v_rot = torch.einsum("nhd,de->nhe", v, H)
        valid = md.write_valid
        self._K_pool[md.write_slots, md.write_pos] = k_rot[valid]
        self._V_pool[md.write_slots, md.write_pos] = v_rot[valid]

    # ── flush (driven by the builder between steps) ───────────────────
    def flush_slots(
        self,
        slots: list[int],
        blocks: list[int],
        all_impls: list[AscendKVarNImpl],
    ) -> None:
        cfg = self.cfg
        G, D, Hk = cfg.group, self.head_size, self.num_kv_heads
        device = self._K_pool.device
        slot_t = torch.tensor(slots, dtype=torch.int64, device=device)
        block_t = torch.tensor(blocks, dtype=torch.int64, device=device)
        nB = len(slots)

        for impl in all_impls:
            Kt = impl._K_pool[slot_t].permute(0, 2, 3, 1).reshape(nB * Hk, D, G).float()
            Vt = impl._V_pool[slot_t].permute(0, 2, 1, 3).reshape(nB * Hk, G, D).float()
            bal_k, sc_k, sr_k = variance_normalize_batched(Kt, iterations=cfg.sinkhorn_iters)
            bal_v, sc_v, sr_v = variance_normalize_batched(Vt, iterations=cfg.sinkhorn_iters)
            rec_k = kvarn_store_tile_k_batch_from_sinkhorn(bal_k, sc_k.squeeze(1), sr_k.squeeze(-1), bits=cfg.key_bits)
            rec_v = kvarn_store_tile_v_batch_from_sinkhorn(
                bal_v, sc_v.squeeze(1), sr_v.squeeze(-1), bits=cfg.value_bits
            )
            record = torch.empty(nB, Hk, cfg.tile_bytes_aligned, dtype=torch.uint8, device=device)
            _pack_record(record, rec_k, rec_v, cfg)
            impl._cache[block_t] = record

    # ── read path ─────────────────────────────────────────────────────
    def _materialize(
        self,
        md: AscendKVarNMetadata,
        buf: torch.Tensor,
        pool: torch.Tensor,
        dequant_fn,
    ) -> None:
        D, Hk = self.head_size, self.num_kv_heads
        if md.pool_src_rows.numel():
            pool_flat = pool.reshape(-1, Hk, D)
            buf[md.pool_dst_rows] = pool_flat[md.pool_src_rows]
        if md.quant_block_ids.numel():
            rec = self._cache[md.quant_block_ids]
            tiles = dequant_fn(rec, self.cfg)
            buf.index_copy_(0, md.quant_dst_rows, tiles.reshape(-1, Hk, D))

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: AscendKVarNMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        md = attn_metadata
        device = query.device
        if md is None:
            return output.fill_(0)
        H = AscendKVarNBackend.hadamard(self.head_size, device)
        self._ensure_pool(device)

        if kv_cache is not None and len(kv_cache) > 0 and kv_cache[0] is not None:
            self._cache = kv_cache[0]
            self._write_pool(key, value, md, H)

        # The buffers hold every request's rows contiguously (groups slice
        # them at kv_row_start offsets); the FA-group cap only limits how
        # many requests share one attention call.
        buf_k, buf_v = AscendKVarNBackend.mat_buffer(self.num_kv_heads, self.head_size, md.total_rows, device)
        self._materialize(md, buf_k, self._K_pool, _dequant_records_k)
        self._materialize(md, buf_v, self._V_pool, _dequant_records_v)

        N = query.shape[0]
        q = query.view(N, self.num_heads, self.head_size).to(torch.float16)
        q_rot = torch.einsum("nhd,de->nhe", q, H)
        out_all = torch.empty(N, self.num_heads, self.head_size, dtype=torch.float16, device=device)

        for grp in md.fa_groups:
            qlens = [md.query_lens[b] for b in grp.reqs]
            kvlens = [md.seq_lens[b] for b in grp.reqs]
            if grp.all_qlen_1:
                # Pure decode: one varlen call, mask-free (verified exact).
                q_seg = q_rot[grp.q_row_start : grp.q_row_start + grp.total_q]
                k_seg = buf_k[grp.kv_row_start : grp.kv_row_start + grp.total_kv]
                v_seg = buf_v[grp.kv_row_start : grp.kv_row_start + grp.total_kv]
                out_seg = torch_npu.npu_fusion_attention(
                    q_seg,
                    k_seg,
                    v_seg,
                    head_num=self.num_heads,
                    input_layout="TND",
                    scale=self.scale,
                    actual_seq_qlen=list(accumulate(qlens)),
                    actual_seq_kvlen=list(accumulate(kvlens)),
                    sparse_mode=0,
                )[0]
                out_all[grp.q_row_start : grp.q_row_start + grp.total_q] = out_seg
                continue
            # Masked (prefill/continuation) path: CANN FA's varlen mask is
            # incorrect for multi-request calls with equal lengths (measured
            # cos 0.88 on [256,256]x2), so run one call per request with an
            # explicit bool mask (True = BLOCKED, the CANN convention).
            qo = grp.q_row_start
            ko = grp.kv_row_start
            for b, ql, kl in zip(grp.reqs, qlens, kvlens):
                q_seg = q_rot[qo : qo + ql]
                k_seg = buf_k[ko : ko + kl]
                v_seg = buf_v[ko : ko + kl]
                idx = torch.arange(kl, dtype=torch.int32, device=device)
                qidx = (kl - ql) + torch.arange(ql, dtype=torch.int32, device=device)
                blocked = idx.unsqueeze(0) > qidx.unsqueeze(1)  # [ql, kl]
                out_seg = torch_npu.npu_fusion_attention(
                    q_seg,
                    k_seg,
                    v_seg,
                    head_num=self.num_heads,
                    input_layout="TND",
                    scale=self.scale,
                    actual_seq_qlen=[ql],
                    actual_seq_kvlen=[kl],
                    atten_mask=blocked,
                    sparse_mode=0,
                )[0]
                out_all[qo : qo + ql] = out_seg
                qo += ql
                ko += kl

        out_rot = torch.einsum("nhd,de->nhe", out_all, H)
        dst = output[:N]
        dst.copy_(out_rot.reshape(dst.shape).to(output.dtype))
        return output
