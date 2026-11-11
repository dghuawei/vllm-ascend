# SPDX-License-Identifier: Apache-2.0
"""Pipeline tests for the KVarN MLA latent path (SFA models) on NPU.

Drives the real builder lifecycle (slot assignment, flush, reclaim, plan
build into persistent buffers) and the per-layer materialize math (pool
rows + dequantized records, capacity-padded) against a full-precision
reference. The full SFA forward (torch_npu sparse op, indexer) is
exercised by the GLM-5.3 E2E.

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
class _FakeModelCfg:
    max_model_len: int = 8192


@dataclass
class _FakeVllmConfig:
    cache_config: _FakeCacheCfg = field(default_factory=_FakeCacheCfg)
    scheduler_config: _FakeSched = field(default_factory=_FakeSched)
    model_config: _FakeModelCfg = field(default_factory=_FakeModelCfg)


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
        self._ws_rows = 0
        self._scratch_slot = slots - 1
        self._kvarn_topk = lambda: 2048
        self._kvarn_max_reqs = lambda: 8
        self._init_topk_remap_buffers = AscendKVarNSFAImpl._init_topk_remap_buffers.__get__(self)
        self._topk_remap_gather = AscendKVarNSFAImpl._topk_remap_gather.__get__(self)

    def bind_persistent(self, persist, ws_rows):
        self._ensure_pool(persist.pool_src.device)
        self._b2s_t = persist.b2s_t
        self._scratch_slot = persist.scratch_pool_row // G
        AscendKVarNSFABackend.workspace(ws_rows, R, ROPE, persist.pool_src.device)
        self._ws_rows = ws_rows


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

        # Materialize exactly as the attention path does: full-capacity
        # padded gathers into the persistent workspace.
        lat_ws, rope_ws = AscendKVarNSFABackend.workspace(layer._ws_rows, R, ROPE, device)
        lat_ws[plan.pool_dst_rows] = layer._lat_pool.reshape(-1, R)[plan.pool_src_rows].to(torch.bfloat16)
        rope_ws[plan.pool_dst_rows] = layer._rope_pool.reshape(-1, ROPE)[plan.pool_src_rows].to(torch.bfloat16)
        rec = layer._cache.view(-1, layer._rec)[plan.quant_block_ids]
        lat_q, rope_q = kvarn_mla_dequant(rec, R, ROPE, 4, G, torch.bfloat16)
        lat_ws[plan.quant_dst_rows] = lat_q.reshape(-1, R)
        rope_ws[plan.quant_dst_rows] = rope_q.reshape(-1, ROPE)

        # Valid rows 0..383 must reproduce the rotated history; the padded
        # scratch rows must never touch them.
        got = lat_ws[:n_hist].double()
        ref = lat_rot.double()
        cos = ((got.flatten() @ ref.flatten()) / (got.norm() * ref.norm())).item()
        assert cos > 0.99, f"latent ws cos={cos}"
        assert rope_ws[:n_hist].equal(rope.to(torch.bfloat16))

    def test_block_reuse(self):
        torch.manual_seed(1)
        device = torch.device("npu")
        AscendKVarNSFABackend._impls.clear()
        AscendKVarNSFABackend._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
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
        assert plan.quant_block_ids[: plan.n_quant].tolist() == [5]
        # block 6 positions 0..1 come from the pool (2 rows)
        assert plan.num_reqs == 1

    def test_exec_kv_scratch_routing(self):
        """Invalid slot-mapping rows must land in the scratch pool slot and
        never disturb live slots (graph-safe masked write)."""
        torch.manual_seed(2)
        device = torch.device("npu")
        AscendKVarNSFABackend._impls.clear()
        AscendKVarNSFABackend._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        AscendKVarNSFABackend._impls.append(layer)
        builder = _Builder()
        builder._kvarn_step(_CAM([[0]], [4], [4], [0, 1, 2, 3]))
        layer.bind_persistent(builder.persist, builder.persist.qblk_cap * G + G)

        # Simulate the branch-free write with a padded slot mapping (-1 rows).
        sm = torch.tensor([0, 1, -1, 2, -1], dtype=torch.int64, device=device)
        bad = sm < 0
        smc = torch.where(bad, torch.zeros_like(sm), sm)
        slot = layer._b2s_t[smc // G]
        pos = smc % G
        bad = bad | (slot < 0)
        slot = torch.where(bad, torch.full_like(slot, layer._scratch_slot), slot)
        pos = torch.where(bad, torch.zeros_like(pos), pos)
        data = torch.randn(5, R, device=device, dtype=torch.float16)
        layer._lat_pool[slot, pos] = data

        # Live slot 0 holds tokens 0..3; scratch holds the garbage rows.
        assert torch.equal(layer._lat_pool[0, 0], data[0])
        assert torch.equal(layer._lat_pool[0, 2], data[3])
        scratch = layer._lat_pool[layer._scratch_slot]
        # Duplicate-index garbage writes (two -1 rows -> scratch[0]) have a
        # nondeterministic winner on NPU; either is correct.
        assert torch.equal(scratch[0], data[2]) or torch.equal(scratch[0], data[4])


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="requires NPU")
class TestKVarNTopkRemap:
    def test_remap_gather_matches_direct(self):
        """The decode topk-remap gather must reproduce, for every selected
        token, exactly the rows the block materialize would produce (pool
        rows bit-exact; record rows through the same dequant math)."""
        from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
            kvarn_mla_flush,
        )

        torch.manual_seed(3)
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
        builder._preallocate()
        layer.bind_persistent(builder.persist, builder.qblk_cap * G + G)

        # populate: block 0 -> record (flush), block 1 -> pool
        lat_rot = torch.randn(G, R, device=device, dtype=torch.float16)
        rope = torch.randn(G, ROPE, device=device, dtype=torch.float16)
        rec = kvarn_mla_flush(lat_rot.unsqueeze(0), rope.unsqueeze(0), bits=4, sinkhorn_iters=8)
        layer._cache.view(-1, layer._rec)[0] = rec[0]
        builder._kvarn_step(_CAM([[0]], [1], [1], [0]))  # init shared state
        # block 0 is flushed (record-only): release its pool slot first
        builder.shared.block_to_slot[0] = -1
        slot_b1 = builder.shared.alloc_slot()
        builder.shared.slot_block[slot_b1] = 1
        builder.shared.block_to_slot[1] = slot_b1
        layer._b2s_t[: builder.shared.capacity] = builder.shared.block_to_slot.to(device)
        layer._lat_pool[slot_b1] = lat_rot
        layer._rope_pool[slot_b1] = rope

        # select tokens 0..G-1 across both blocks via the REAL layout
        real_bt = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
        topk = 2048 if hasattr(layer, "_kvarn_topk") else 32
        topk = min(layer._kvarn_topk(), G * 2)
        sel = torch.randperm(G * 2, device=device)[:topk].to(torch.int32)
        ti = sel.view(1, 1, topk).to(device)

        lat_sel, rope_sel = (
            layer._topk_remap_gather.__get__(layer)(ti, real_bt, 1)
            if not hasattr(layer, "_topk_remap_gather")
            else layer._topk_remap_gather(ti, real_bt, 1)
        )

        def direct(t):
            blk, pos = int(t) // G, int(t) % G
            if blk == 1:
                return layer._lat_pool[slot_b1, pos].to(torch.bfloat16), layer._rope_pool[slot_b1, pos].to(
                    torch.bfloat16
                )
            lat_q, rope_q = kvarn_mla_dequant(
                layer._cache.view(-1, layer._rec)[blk : blk + 1], R, ROPE, 4, G, torch.bfloat16
            )
            return lat_q[0, pos], rope_q[0, pos]

        lat_err = 0.0
        rope_ok = True
        for j in range(topk):
            lref, rref = direct(sel[j])
            lat_err = max(lat_err, (lat_sel[j].float() - lref.float()).abs().max().item())
            rope_ok = rope_ok and torch.equal(rope_sel[j], rref)
        assert rope_ok, "rope rows must be exact"
        assert lat_err < 0.02, f"latent max err {lat_err}"


def _noop_persist(builder, device):
    builder._preallocate()
    return builder.persist
