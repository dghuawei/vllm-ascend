# SPDX-License-Identifier: Apache-2.0
"""Pipeline tests for the KVarN MLA latent path (SFA models) on NPU.

Drives the real builder lifecycle (slot assignment, flush, reclaim, plan
build) and the per-layer materialize math (pool rows + dequantized records)
against a full-precision reference. The full SFA forward (torch_npu sparse
op, indexer) is exercised by the GLM-5.3 E2E.

Run: pytest -sv tests/ut/attention/kvarn/test_kvarn_mla_pipeline.py
"""

from dataclasses import dataclass, field

import pytest
import torch

import vllm_ascend  # noqa: F401
from vllm_ascend.attention.kvarn_sfa_v1 import (
    AscendKVarNSFABackend,
    AscendKVarNSFAImpl,
    AscendKVarNSFAMetadataBuilder,
)
from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
    kvarn_hadamard,
    kvarn_mla_dequant,
    kvarn_mla_tile_layout,
)

R, ROPE, G = 512, 64, 128


@dataclass
class _FakeSched:
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 4096


@dataclass
class _FakeCacheCfg:
    cache_dtype: str = "kvarn_mla_k4_g128"
    block_size: int = 128


@dataclass
class _FakeVllmConfig:
    cache_config: _FakeCacheCfg = field(default_factory=_FakeCacheCfg)
    scheduler_config: _FakeSched = field(default_factory=_FakeSched)


class _MiniLayer:
    """Just enough of the impl for flush/materialize testing (real methods)."""

    def __init__(self, device, vllm_config, slots=64):
        self.kv_lora_rank = R
        self.qk_rope_head_dim = ROPE
        self.vllm_config = vllm_config
        self.wanted_pool_slots = slots
        self._pool_slots = 0
        self._lat_pool = None
        self._rope_pool = None
        self._cache = None
        self._b2s_t = None
        self._device = device
        self._kvarn_bits = 4
        self._kvarn_group = G
        self._rec = kvarn_mla_tile_layout(R, ROPE, G, 4)[5]
        self._ensure_pool = AscendKVarNSFAImpl._ensure_pool.__get__(self)
        self.flush_tiles = AscendKVarNSFAImpl.flush_tiles.__get__(self)
        self._sinkhorn_iters = lambda: 8


class _CAM:
    def __init__(self, block_table, seq_lens, q_lens, slot_mapping):
        self.num_reqs = len(seq_lens)
        self.num_input_tokens = len(slot_mapping)
        self.block_table_tensor = torch.tensor(block_table, dtype=torch.int32)
        self.slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64)
        self.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        self.query_start_loc_cpu = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int64)


def _write_rows(layer, builder, sm, lat_rot, rope):
    """Mirror exec_kv's pool scatter for a slot mapping."""
    smv = sm[sm >= 0].to(torch.int64)
    slots = builder.shared.block_to_slot[smv // G].to(sm.device)
    pos = smv % G
    layer._lat_pool[slots, pos] = lat_rot[: smv.numel()].to(torch.float16)
    layer._rope_pool[slots, pos] = rope[: smv.numel()].to(torch.float16)


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="requires NPU")
class TestKVarNMLAPipeline:
    def test_flush_then_materialize_roundtrip(self):
        torch.manual_seed(0)
        device = torch.device("npu")
        AscendKVarNSFABackend._impls.clear()
        AscendKVarNSFABackend._ws.clear()

        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._ensure_pool(device)
        layer._cache = torch.zeros(8, G, 1, 402, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        AscendKVarNSFABackend._impls.append(layer)
        builder = _Builder()
        assert builder.engine_impls() == [layer]

        H = kvarn_hadamard(R, device)
        n_hist = 384
        lat = torch.randn(n_hist, R, device=device, dtype=torch.float16)
        rope = torch.randn(n_hist, ROPE, device=device, dtype=torch.float16)
        lat_rot = lat @ H

        # Step 1: prefill 300 tokens (blocks 0,1 full; block 2 has 44).
        sm1 = [b * G + p for b in (0, 1) for p in range(G)] + [2 * G + p for p in range(44)]
        builder._kvarn_step(_CAM([[0, 1, 2]], [300], [300], sm1))
        _write_rows(layer, builder, torch.tensor(sm1), lat_rot, rope)

        # Step 2: decode 84 tokens -> block 2 completes; blocks 0,1 flush.
        sm2 = [2 * G + 44 + i for i in range(84)]
        plan = builder._kvarn_step(_CAM([[0, 1, 2]], [384], [84], sm2))
        _write_rows(layer, builder, torch.tensor(sm2), lat_rot[300:], rope[300:])

        assert layer._cache[0].any().item(), "block 0 must hold a record"
        assert layer._cache[1].any().item(), "block 1 must hold a record"
        assert not layer._cache[2].any().item(), "block 2 flushed next build"

        # Materialize the 384-token history exactly as the attention path does.
        ws_lat = torch.zeros(plan.ws_rows, R, dtype=torch.bfloat16, device=device)
        ws_rope = torch.zeros(plan.ws_rows, ROPE, dtype=torch.bfloat16, device=device)
        if plan.pool_src_rows.numel():
            ws_lat[plan.pool_dst_rows] = layer._lat_pool.reshape(-1, R)[plan.pool_src_rows].to(torch.bfloat16)
            ws_rope[plan.pool_dst_rows] = layer._rope_pool.reshape(-1, ROPE)[plan.pool_src_rows].to(torch.bfloat16)
        if plan.quant_block_ids.numel():
            rec = layer._cache.view(-1, layer._rec)[plan.quant_block_ids]
            lat_q, rope_q = kvarn_mla_dequant(rec, R, ROPE, 4, G, torch.bfloat16)
            ws_lat[plan.quant_dst_rows] = lat_q.reshape(-1, R)
            ws_rope[plan.quant_dst_rows] = rope_q.reshape(-1, ROPE)

        got = ws_lat.double()
        ref = lat_rot.double()
        cos = ((got.flatten() @ ref.flatten()) / (got.norm() * ref.norm())).item()
        assert cos > 0.99, f"latent ws cos={cos}"
        # rope must be bit-exact through the whole path (fp16 storage)
        assert ws_rope[:n_hist].equal(rope.to(torch.bfloat16))

    def test_block_reuse(self):
        torch.manual_seed(1)
        device = torch.device("npu")
        AscendKVarNSFABackend._impls.clear()
        AscendKVarNSFABackend._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._ensure_pool(device)
        layer._cache = torch.zeros(8, G, 1, 402, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        AscendKVarNSFABackend._impls.append(layer)
        builder = _Builder()

        # request finishes; a new request reuses block ids 5,6
        builder._kvarn_step(_CAM([[0, 1]], [256], [256], [b * G + p for b in (0, 1) for p in range(G)]))
        builder._kvarn_step(_CAM([[0, 1, 2]], [257], [1], [2 * G]))
        builder._kvarn_step(_CAM([[5, 6]], [129], [129], [5 * G + p for p in range(G)] + [6 * G]))
        # no crash; the new request's plan reads only blocks 5,6
        plan = builder._kvarn_step(_CAM([[5, 6]], [130], [1], [6 * G + 1]))
        assert plan.quant_block_ids.tolist() == [5]
        assert plan.pool_src_rows.numel() == 2  # block 6 positions 0..1
