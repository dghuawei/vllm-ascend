# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVarN MLA-latent attention for Ascend sparse-MLA (SFA) models, e.g. GLM-5.x.

Port of the KVarN reference sparse-MLA path (github.com/huawei-csl/KVarN,
``vllm/v1/attention/backends/mla/flashmla_sparse_kvarn.py``) to
vllm-ascend, PyTorch-only:

- write (``exec_kv``): rmsnorm + rope decomposition (mirroring the
  TurboQuant SFA path), Hadamard-rotate the latent, scatter into a
  per-layer fp16 tail pool.
- flush (metadata builder, between steps): Sinkhorn + per-channel RTN +
  int4 pack via the pure-torch KVarN core, records into the packed uint8
  main cache (one 402 B/token tile record per block).
- attention (``_execute_sparse_flash_attention_process``): materialize the
  per-layer latent+rope into a dense fake-paged workspace (pool rows +
  dequantized records), rotate the absorbed query, call the stock float
  sparse-attention op with a synthetic block table, un-rotate the output.

The indexer cache is untouched (stays fp16/int8 per its own config).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch_npu
from vllm.config import get_current_vllm_config_or_none
from vllm.v1.attention.backend import AttentionMetadataBuilder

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


def is_kvarn_mla(vllm_config) -> bool:
    cache_dtype = getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None)
    return isinstance(cache_dtype, str) and cache_dtype in KVARN_MLA_PRESETS


@dataclass
class _KVarNSFAPlan:
    """Host-built per-step materialize plan (shared by every layer)."""

    pool_src_rows: torch.Tensor  # [P] flat rows into [SLOTS*G] pools
    pool_dst_rows: torch.Tensor  # [P] ws rows
    quant_block_ids: torch.Tensor  # [Q] packed-cache block ids
    quant_dst_rows: torch.Tensor  # [Q*G] ws rows per token
    ws_block_table: torch.Tensor  # [B, max_blocks] int32 synthetic table
    ws_blocks: int
    ws_rows: int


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
        key = (R, rope, str(device))
        ws = cls._ws.get(key)
        if ws is None or ws[0].shape[0] < rows:
            # Flat [rows, dim] (bf16); the attention path views it into the
            # PA_BSND [blocks, G, 1, dim] shape the sparse op expects.
            cls._ws[key] = (
                torch.zeros(rows, R, dtype=torch.bfloat16, device=device),
                torch.zeros(rows, rope, dtype=torch.bfloat16, device=device),
            )
        return cls._ws[key]


class AscendKVarNSFAMetadataBuilder(AttentionMetadataBuilder):
    """Delegates to the stock SFA builder after running the pool lifecycle."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kw):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, **kw)
        self.bits, self.group = kvarn_mla_config(vllm_config.cache_config.cache_dtype)
        self.shared: _KVarNSharedState | None = None
        sched = vllm_config.scheduler_config
        self.pool_slots_cap = max(
            2 * sched.max_num_seqs + (sched.max_num_batched_tokens + self.group - 1) // self.group,
            64,
        )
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

    def _inner(self):
        if self._inner_builder is None:
            self._inner_builder = self._inner_cls(self.kv_cache_spec, self.layer_names, self.vllm_config, self.device)
        return self._inner_builder

    def build(self, common_prefix_len: int = 0, common_attn_metadata=None, fast_build: bool = False, **kwargs):
        md = self._inner().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
        md.kvarn_plan = self._kvarn_step(common_attn_metadata)
        return md

    def build_for_cudagraph_capture(self, common_attn_metadata):
        raise NotImplementedError("KVarN MLA on Ascend requires --enforce-eager")

    def update_block_table(self, metadata, blk_table, slot_mapping) -> None:
        self._inner().update_block_table(metadata, blk_table, slot_mapping)

    # ── pool lifecycle + materialize plan ─────────────────────────────
    def _kvarn_step(self, cam) -> _KVarNSFAPlan | None:
        if cam is None or cam.num_reqs == 0:
            return None
        G = self.group
        num_reqs = cam.num_reqs
        block_table = cam.block_table_tensor.cpu()
        seq_lens = cam.seq_lens_cpu[:num_reqs].tolist()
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

        # 1) reclaim slots of dead blocks
        active = set()
        for b, n in enumerate(n_blocks_per_req):
            if n:
                active.update(block_table[b, :n].tolist())
        for slot in range(self.shared.num_slots):
            blk = self.shared.slot_block[slot]
            if blk >= 0 and blk not in active:
                self.shared.free_slot(slot)

        # 2) assign slots to blocks receiving tokens this step
        valid_sm = slot_mapping[slot_mapping >= 0].tolist()
        for sm in {s // G for s in valid_sm}:
            self.shared.ensure_blocks(sm + 1)
            if self.shared.block_to_slot[sm].item() < 0:
                slot = self.shared.alloc_slot()
                self.shared.slot_block[slot] = sm
                self.shared.slot_fill[slot] = 0
                self.shared.block_to_slot[sm] = slot

        # 3) flush completed tiles into packed records
        flush_slots, flush_blocks = [], []
        for slot in range(self.shared.num_slots):
            blk = self.shared.slot_block[slot]
            if blk >= 0 and self.shared.slot_fill[slot] >= G:
                flush_slots.append(slot)
                flush_blocks.append(blk)
        if flush_slots:
            impls = [i for i in self.engine_impls() if i._cache is not None]
            for impl in impls:
                impl.flush_tiles(flush_slots, flush_blocks)
            for slot in flush_slots:
                blk = self.shared.slot_block[slot]
                self.shared.block_to_slot[blk] = -1
                self.shared.slot_block[slot] = -1
                self.shared.slot_fill[slot] = 0
                self.shared.free_slots.append(slot)

        # 4) mirror block->slot to device for the write path, count pending
        b2s_t = self.shared.block_to_slot.to(self.device)
        for impl in self.engine_impls():
            impl._b2s_t = b2s_t
        for sm in valid_sm:
            self.shared.slot_fill[int(self.shared.block_to_slot[sm // G])] += 1

        # 5) materialize plan over each request's full sequence; workspace
        # rows advance at BLOCK granularity (the paged view the sparse op
        # consumes requires full G-row blocks per request block).
        dev = self.device
        pool_src: list[int] = []
        pool_dst: list[int] = []
        quant_blocks: list[int] = []
        quant_dst: list[int] = []
        row = 0
        ws_bt_rows: list[list[int]] = []
        import logging as _logging
        _kv_logger = _logging.getLogger(__name__)

        for b, n in enumerate(n_blocks_per_req):
            base_block = row // G
            ws_bt_rows.append(list(range(base_block, base_block + n)))
            for j in range(n):
                blk = int(block_table[b, j])
                slot = int(self.shared.block_to_slot[blk])
                rem = min(G, seq_lens[b] - j * G)
                dst0 = row + j * G
                if slot >= 0:
                    pool_src.extend(range(slot * G, slot * G + rem))
                    pool_dst.extend(range(dst0, dst0 + rem))
                else:
                    if rem < G:
                        _kv_logger.error(
                            "kvarn_sfa: partial block %d (rem=%d) has no pool "
                            "slot; req=%d seq=%d j=%d fill_state=%s",
                            blk, rem, b, seq_lens[b], j,
                            [(s, self.shared.slot_fill[s]) for s in range(min(self.shared.num_slots, 8))])
                    quant_blocks.append(blk)
                    quant_dst.extend(range(dst0, dst0 + rem))
            row += n * G
        total_rows = row
        max_ws_blocks = max((len(r) for r in ws_bt_rows), default=1)
        ws_bt = torch.zeros(num_reqs, max_ws_blocks, dtype=torch.int32, device=dev)
        for b, r in enumerate(ws_bt_rows):
            ws_bt[b, : len(r)] = torch.tensor(r, dtype=torch.int32)

        return _KVarNSFAPlan(
            pool_src_rows=torch.tensor(pool_src, dtype=torch.int64, device=dev),
            pool_dst_rows=torch.tensor(pool_dst, dtype=torch.int64, device=dev),
            quant_block_ids=torch.tensor(quant_blocks, dtype=torch.int64, device=dev),
            quant_dst_rows=torch.tensor(quant_dst, dtype=torch.int64, device=dev),
            ws_block_table=ws_bt,
            ws_blocks=(total_rows + G - 1) // G,
            ws_rows=total_rows,
        )

    @property
    def b2s_t(self) -> torch.Tensor | None:
        return getattr(self, "_b2s_t", None)


class AscendKVarNSFAImpl(AscendSFAImpl):
    """SFA impl storing the MLA latent as KVarN tile records."""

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
        AscendKVarNSFABackend._impls.append(self)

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

    def _store_parallel_kv(self, k_pe, k_nope, knope_scale, fused_kv_no_split,
                           kv_ag_handles, kv_cache, slot_mapping_sfa,
                           attn_metadata, full_gather_o_proj_enabled):
        # The packed C8/TQ branch here re-scatters exec_kv's byte components;
        # KVarN's exec_kv writes the tail pools directly and returns Nones.
        return k_pe, k_nope

    def _ensure_pool(self, device):
        need = self.wanted_pool_slots or 64
        if self._lat_pool is not None and self._pool_slots >= need:
            return
        grow = max(need, self._pool_slots)
        G = self._kvarn_group
        self._lat_pool = torch.zeros(grow, G, self.kv_lora_rank, dtype=torch.float16, device=device)
        self._rope_pool = torch.zeros(grow, G, self.qk_rope_head_dim, dtype=torch.float16, device=device)
        self._pool_slots = grow

    # ── write path ────────────────────────────────────────────────────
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
        sm = slots.reshape(-1).to(torch.int64)
        valid = sm >= 0
        smv = sm[valid]
        slot = self._b2s_t[smv // G]
        pos = smv % G
        self._lat_pool[slot, pos] = lat_rot[valid]
        self._rope_pool[slot, pos] = k_rope.to(torch.float16)[valid]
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

    # ── attention path ────────────────────────────────────────────────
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
        device = ql_nope.device
        R, ROPE, G = (self.kv_lora_rank, self.qk_rope_head_dim, self._kvarn_group)
        H = kvarn_hadamard(R, device)
        H_bf = H.to(torch.bfloat16)

        lat_ws, rope_ws = AscendKVarNSFABackend.workspace(plan.ws_rows, R, ROPE, device)
        lat_ws = lat_ws[: plan.ws_rows]
        rope_ws = rope_ws[: plan.ws_rows]

        # pool rows (rotated fp16) -> ws (bf16)
        if plan.pool_src_rows.numel():
            lat_src = self._lat_pool.reshape(-1, R)[plan.pool_src_rows]
            rope_src = self._rope_pool.reshape(-1, ROPE)[plan.pool_src_rows]
            lat_ws[plan.pool_dst_rows] = lat_src.to(torch.bfloat16)
            rope_ws[plan.pool_dst_rows] = rope_src.to(torch.bfloat16)
        # packed records -> ws (read only the planned rows; a record always
        # covers G rows but the plan may reference fewer)
        if plan.quant_block_ids.numel():
            rec = self._cache.view(-1, self._rec)[plan.quant_block_ids]
            latent, rope = kvarn_mla_dequant(rec, R, ROPE, self._kvarn_bits, G, out_dtype=torch.bfloat16)
            n_dst = plan.quant_dst_rows.numel()
            lat_ws[plan.quant_dst_rows] = latent.reshape(-1, R)[:n_dst]
            rope_ws[plan.quant_dst_rows] = rope.reshape(-1, ROPE)[:n_dst]

        # PA_BSND layout for the sparse op: [blocks, G, 1(head), dim]
        lat_paged = lat_ws.view(-1, G, 1, R)
        rope_paged = rope_ws.view(-1, G, 1, ROPE)

        q_rot = torch.einsum("thr,rc->thc", ql_nope, H_bf).contiguous()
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
        return torch.einsum("thr,rc->thc", out, H_bf)
