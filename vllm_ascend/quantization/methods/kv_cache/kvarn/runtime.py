# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVarN runtime state shared by the attention backends and the metadata builder.

This is the KVarN counterpart of the TurboQuant runtime home
(``turboquant/latent.py``): everything the quantization mode needs beyond
per-op math — the process-wide pool-slot bookkeeping, the persistent
per-step plan buffers (device + pinned host staging), the impl registry
the builder binds pools to, and the pre-sized materialize workspaces.

The heavy per-step logic itself is being migrated to C++ wrappers /
AscendC kernels (see ``KVARN_CXX_PLAN.md``); this module keeps only the
state those kernels and the (transitional) torch paths share.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import KVARN_MLA_PRESETS

# Sparse-op minimum page alignment of the topk-remap workspace: selected
# tokens are compacted per query row into 16-aligned ws rows.
KVARN_REMAP_BS = 16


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


def _kvarn_index_topk(vllm_config) -> int:
    """Indexer topk from the model config (``index_topk``).

    Every SFA model that reaches this path defines it (vLLM's HiSparse
    check reads the same attribute); a missing value is a config error and
    should fail loudly, not silently default.
    """
    mc = vllm_config.model_config
    hf = getattr(mc, "hf_text_config", None) or mc.hf_config
    return int(hf.index_topk)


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
        # Plain per-request bounds min(seq, topk) for the FUSED op (real
        # token positions; the offset bounds above serve the ws remap path).
        self.plain_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)

        # Host staging mirrors (pinned for cheap H2D copy_).
        self.h_pool_src = torch.zeros(self.pool_cap, dtype=torch.int64, pin_memory=True)
        self.h_pool_dst = torch.zeros(self.pool_cap, dtype=torch.int64, pin_memory=True)
        self.h_quant_blocks = torch.zeros(qblk_cap, dtype=torch.int64, pin_memory=True)
        self.h_quant_dst = torch.zeros(qblk_cap * G, dtype=torch.int64, pin_memory=True)
        self.h_ws_bt = torch.zeros(max_reqs, max_bt_blocks, dtype=torch.int32, pin_memory=True)
        self.h_write_flat = torch.zeros(max_tokens, dtype=torch.int64, pin_memory=True)
        self.h_remap_lens = torch.zeros(max_reqs, dtype=torch.int32, pin_memory=True)
        self.h_plain_lens = torch.zeros(max_reqs, dtype=torch.int32, pin_memory=True)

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
        self.plain_lens.copy_(self.h_plain_lens, non_blocking=True)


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


class KVarNRuntime:
    """Process-wide KVarN registries (impls, materialize workspaces).

    The SFA impls register themselves at construction (kvarn-typed layers
    only); the metadata builder binds pools to the identity-matched subset.
    The workspace cache is keyed by (R, rope, device) and grows lazily.
    """

    impls: list = []
    _ws: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
    # Bounded debug dump of the fused op's failing-signature inputs.
    fused_dump_count: int = 0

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

    @classmethod
    def reset(cls) -> None:
        """Drop all registrations (test isolation only)."""
        cls.impls.clear()
        cls._ws.clear()
