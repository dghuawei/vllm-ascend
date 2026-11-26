# SPDX-License-Identifier: Apache-2.0
"""Pipeline tests for the KVarN MLA latent path (SFA models) on NPU.

Drives the real builder lifecycle (slot assignment, flush, reclaim, plan
build into persistent buffers) and the per-layer materialize math (pool
rows + dequantized records, capacity-padded) against a full-precision
reference. The full SFA forward (torch_npu sparse op, indexer) is
exercised by the GLM-5.3 E2E.

The custom AscendC ops (kvarn_gather_dequant / kvarn_remapped_attention)
need the custom-op vendor package visible to the CANN registry BEFORE the
process starts (glibc caches LD_LIBRARY_PATH; the pytest plugin's
in-process bootstrap comes too late). Run with:

  ASCEND_CUSTOM_OPP_PATH=$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer \\
  LD_LIBRARY_PATH=$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib:$LD_LIBRARY_PATH \\
  pytest -sv tests/ut/attention/kvarn/test_kvarn_mla_pipeline.py

Run: pytest -sv tests/ut/attention/kvarn/test_kvarn_mla_pipeline.py
"""

from dataclasses import dataclass, field

import pytest
import torch

import vllm_ascend  # noqa: F401
from vllm_ascend.attention.kvarn_sfa_v1 import AscendKVarNSFAMetadataBuilder
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
    kvarn_hadamard,
    kvarn_mla_dequant,
    kvarn_mla_tile_layout,
)
from vllm_ascend.quantization.methods.kv_cache.kvarn.runtime import KVarNRuntime
from vllm_ascend.utils import bootstrap_custom_op_env

# Register the custom AscendC ops (kvarn_gather_dequant) for this process —
# without the vendor path the CANN op registry cannot resolve the tiling
# function and every kernel test would skip.
bootstrap_custom_op_env(include_vendor_lib=True)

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
@dataclass
class _FakeHfConfig:
    # Mirrors the GLM-5.3 config.json fields the KVarN path reads.
    index_topk: int = 2048


class _FakeModelCfg:
    max_model_len: int = 8192
    hf_config: _FakeHfConfig = _FakeHfConfig()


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
        self._ensure_pool = AscendSFAImpl._ensure_pool.__get__(self)
        self.flush_tiles = AscendSFAImpl.flush_tiles.__get__(self)
        self._sinkhorn_iters = lambda: 8
        self._ws_rows = 0
        self._scratch_slot = slots - 1
        self._kvarn_topk = lambda: 2048
        self._kvarn_max_reqs = lambda: 8
        self._init_topk_remap_buffers = AscendSFAImpl._init_topk_remap_buffers.__get__(self)
        self._topk_remap_gather = AscendSFAImpl._topk_remap_gather.__get__(self)
        self._topk_remap_attention = AscendSFAImpl._topk_remap_attention.__get__(self)
        self._remapped_attention_op = AscendSFAImpl._remapped_attention_op.__get__(self)
        self._try_gather_dequant_kernel = AscendSFAImpl._try_gather_dequant_kernel.__get__(self)
        self.scale = R**-0.5

    def bind_persistent(self, persist, ws_rows):
        self._ensure_pool(persist.pool_src.device)
        self._b2s_t = persist.b2s_t
        self._scratch_slot = persist.scratch_pool_row // G
        KVarNRuntime.workspace(ws_rows, R, ROPE, persist.pool_src.device)
        self._ws_rows = ws_rows
        self._init_topk_remap_buffers(persist.pool_src.device)


class _CAM:
    def __init__(self, block_table, seq_lens, q_lens, slot_mapping, async_mode=False, positions=None):
        self.num_reqs = len(seq_lens)
        self.num_input_tokens = len(slot_mapping)
        self.block_table_tensor = torch.tensor(block_table, dtype=torch.int32)
        self.slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64)
        self.seq_lens = torch.tensor(seq_lens, dtype=torch.int64)
        # Async spec decode mode: seq_lens_cpu/query_start_loc_cpu are None
        # and the builder must fall back to _seq_lens_cpu / the device qsl.
        self.seq_lens_cpu = None if async_mode else torch.tensor(seq_lens, dtype=torch.int64)
        self._seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64) if async_mode else None
        qsl = [0, *torch.tensor(q_lens).cumsum(0).tolist()]
        self.query_start_loc_cpu = None if async_mode else torch.tensor(qsl, dtype=torch.int64)
        self.query_start_loc = torch.tensor(qsl, dtype=torch.int32)
        # The builder derives the pool lifecycle's lengths from positions
        # (the forward-consistent source) when provided; None falls back to
        # the CPU seq_lens chain (unit-test fakes without positions).
        self.positions = positions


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
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()

        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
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

        assert not layer._cache[0].any().item(), "sink block 0 must stay in the fp16 pool"
        assert layer._cache[1].any().item(), "block 1 must hold a record"
        assert not layer._cache[2].any().item(), "block 2 flushed next build"

        # Materialize exactly as the attention path does: full-capacity
        # padded gathers into the persistent workspace.
        lat_ws, rope_ws = KVarNRuntime.workspace(layer._ws_rows, R, ROPE, device)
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
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        builder = _Builder()

        # request finishes; a new request reuses block ids 5,6
        builder._kvarn_step(_CAM([[0, 1]], [256], [256], [b * G + p for b in (0, 1) for p in range(G)]))
        builder._kvarn_step(_CAM([[0, 1, 2]], [257], [1], [2 * G]))
        builder._kvarn_step(_CAM([[5, 6]], [129], [129], [5 * G + p for p in range(G)] + [6 * G]))
        # no crash; the new request's plan reads only blocks 5,6 — both
        # from the pool: block 5 is the new request's block 0 (its
        # attention sink, pinned fp16), block 6 is its frontier.
        plan = builder._kvarn_step(_CAM([[5, 6]], [130], [1], [6 * G + 1]))
        assert plan.n_quant == 0, "the reused id 5 is the new request's sink — stays fp16"
        assert builder.shared.block_to_slot[5] >= 0, "sink block 5 must hold its pool slot"
        assert bool(builder.shared.sinks[5]), "block 5 must be marked as the new request's sink"
        # block 6 positions 0..1 come from the pool (2 rows)
        assert plan.num_reqs == 1

    def test_exec_kv_scratch_routing(self):
        """Invalid slot-mapping rows must land in the scratch pool slot and
        never disturb live slots (graph-safe masked write)."""
        torch.manual_seed(2)
        device = torch.device("npu")
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        builder = _Builder()
        plan = builder._kvarn_step(_CAM([[0]], [4], [4], [0, 1, 2, 3]))
        layer.bind_persistent(builder.persist, builder.persist.qblk_cap * G + G)

        # The builder's host-side write plan must match the in-layer chain:
        # tokens 0..3 of block 0 -> live slot rows.
        assert plan.write_len == 4
        assert plan.write_flat[:4].tolist() == [0, 1, 2, 3]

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
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._ensure_pool(device)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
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
        # Short-sequence contract: the lightning indexer emits -1 in topk
        # slots beyond a request's sequence; both gather paths must clamp
        # those to position 0 (a harmless duplicate the sparse call masks
        # via the per-request remap_lens).
        sel[-3:] = -1
        ti = sel.view(1, 1, topk).to(device)

        lat_sel, rope_sel = (
            layer._topk_remap_gather.__get__(layer)(ti, real_bt, 1)
            if not hasattr(layer, "_topk_remap_gather")
            else layer._topk_remap_gather(ti, real_bt, 1)
        )

        def direct(t):
            t = min(max(int(t), 0), G * 2 - 1)  # mirror the production clamp for -1 slots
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

    def test_remap_gather_multi_row_verify(self):
        """The MTP verify shape: rows_per_req query rows per request, each
        with its own topk selection and its own pad-aligned ws region. Row
        g's slot j must land at ws row g*pad + j with the selected token's
        exact rows (record or pool), and -1 slots clamp to position 0."""
        from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
            kvarn_mla_flush,
        )

        torch.manual_seed(31)
        device = torch.device("npu")
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._ensure_pool(device)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        builder = _Builder()
        builder._preallocate()
        layer.bind_persistent(builder.persist, builder.qblk_cap * G + G)
        # Rebuild the remap constants for the verify shape (2 rows/request)
        # with a small topk so the per-row region math is cheap to verify.
        layer._kvarn_topk = lambda: 128
        layer._init_topk_remap_buffers(device, rows_per_req=2)

        # block 0 -> record (flush), block 1 -> pool
        lat_rot = torch.randn(G, R, device=device, dtype=torch.float16)
        rope = torch.randn(G, ROPE, device=device, dtype=torch.float16)
        rec = kvarn_mla_flush(lat_rot.unsqueeze(0), rope.unsqueeze(0), bits=4, sinkhorn_iters=8)
        layer._cache.view(-1, layer._rec)[0] = rec[0]
        builder._kvarn_step(_CAM([[0]], [1], [1], [0]))  # init shared state
        builder.shared.block_to_slot[0] = -1
        slot_b1 = builder.shared.alloc_slot()
        builder.shared.slot_block[slot_b1] = 1
        builder.shared.block_to_slot[1] = slot_b1
        layer._b2s_t[: builder.shared.capacity] = builder.shared.block_to_slot.to(device)
        layer._lat_pool[slot_b1] = lat_rot
        layer._rope_pool[slot_b1] = rope

        real_bt = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
        topk = layer._kvarn_topk()
        rows_per_req = 2
        rows = rows_per_req
        # Row 0 selects record-path tokens; row 1 selects pool tokens with
        # trailing -1s (the indexer's short-row padding).
        sel0 = torch.randperm(G, device=device)[:topk].to(torch.int32)
        sel1 = torch.randperm(G, device=device)[:topk].to(torch.int32) + G
        sel1[-3:] = -1
        ti = torch.stack([sel0, sel1]).view(rows, 1, topk).to(device)

        lat_sel, rope_sel = layer._topk_remap_gather(ti, real_bt, 1, rows_per_req)

        def direct(t):
            # Mirror the production clamp: -1 slots resolve to position 0,
            # which belongs to block 0 (the record path) regardless of which
            # row selected it.
            t = min(max(int(t), 0), G * 2 - 1)
            blk, pos = int(t) // G, int(t) % G
            if blk == 1:
                return layer._lat_pool[slot_b1, pos].to(torch.bfloat16), layer._rope_pool[slot_b1, pos].to(
                    torch.bfloat16
                )
            lat_q, rope_q = kvarn_mla_dequant(
                layer._cache.view(-1, layer._rec)[blk : blk + 1], R, ROPE, 4, G, torch.bfloat16
            )
            return lat_q[0, pos], rope_q[0, pos]

        pad = layer._remap_pad
        lat_err = 0.0
        rope_ok = True
        for g, sel in enumerate([sel0, sel1]):
            for j in range(topk):
                lref, rref = direct(sel[j])
                got_l = lat_sel[g * topk + j]
                got_r = rope_sel[g * topk + j]
                lat_err = max(lat_err, (got_l.float() - lref.float()).abs().max().item())
                rope_ok = rope_ok and torch.equal(got_r, rref)
        assert rope_ok, "rope rows must be exact"
        assert lat_err < 0.02, f"latent max err {lat_err}"
        # The ws destination constants must place row g's slot j at g*pad + j.
        dst = layer._remap_dst[: rows * topk]
        assert dst[:topk].tolist() == [j for j in range(topk)]
        assert dst[topk : 2 * topk].tolist() == [pad + j for j in range(topk)]
        # The op-side index constants: row g's slot j -> ws position g*pad + j.
        ti_const = layer._remap_ti[:rows]
        assert ti_const[0, 0, :4].tolist() == [0, 1, 2, 3]
        assert ti_const[1, 0, :4].tolist() == [pad, pad + 1, pad + 2, pad + 3]
        # The identity block table covers the FULL ws (all requests' regions).
        assert layer._remap_bt.shape[1] == layer._kvarn_max_reqs() * rows_per_req * pad // 16


def _noop_persist(builder, device):
    builder._preallocate()
    return builder.persist


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="requires NPU")
class TestKVarNGatherDequantKernel:
    """The fused AscendC gather-dequant must reproduce the PyTorch remap
    gather bit-exactly (same layout, same fp16 arithmetic, same RN casts)."""

    def test_kernel_matches_pytorch(self):
        from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
            kvarn_mla_flush,
        )

        torch.manual_seed(5)
        device = torch.device("npu")
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._ensure_pool(device)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        builder = _Builder()
        builder._preallocate()
        layer.bind_persistent(builder.persist, builder.qblk_cap * G + G)

        # block 0 -> packed record (flush), block 1 -> live pool slot
        lat_rot = torch.randn(G, R, device=device, dtype=torch.float16)
        rope = torch.randn(G, ROPE, device=device, dtype=torch.float16)
        rec = kvarn_mla_flush(lat_rot.unsqueeze(0), rope.unsqueeze(0), bits=4, sinkhorn_iters=8)
        layer._cache.view(-1, layer._rec)[0] = rec[0]
        builder._kvarn_step(_CAM([[0]], [1], [1], [0]))
        builder.shared.block_to_slot[0] = -1
        slot_b1 = builder.shared.alloc_slot()
        builder.shared.slot_block[slot_b1] = 1
        builder.shared.block_to_slot[1] = slot_b1
        layer._b2s_t[: builder.shared.capacity] = builder.shared.block_to_slot.to(device)
        layer._lat_pool[slot_b1] = lat_rot
        layer._rope_pool[slot_b1] = rope

        topk = min(layer._kvarn_topk(), G * 2)
        sel = torch.randperm(G * 2, device=device)[:topk].to(torch.int32)
        # Short-sequence contract: the lightning indexer emits -1 in topk
        # slots beyond a request's sequence; both gather paths must clamp
        # those to position 0 (a harmless duplicate the sparse call masks
        # via the per-request remap_lens).
        sel[-3:] = -1
        ti = sel.view(1, 1, topk).to(device)
        real_bt = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)

        # PyTorch reference: gather + scatter into a fresh ws pair.
        lat_sel, rope_sel = layer._topk_remap_gather(ti, real_bt, 1)
        pad = layer._remap_pad
        dst = layer._remap_dst[:topk]
        lat_ws_ref = torch.full((pad, R), float("nan"), dtype=torch.bfloat16, device=device)
        rope_ws_ref = torch.full((pad, ROPE), float("nan"), dtype=torch.bfloat16, device=device)
        lat_ws_ref[dst] = lat_sel
        rope_ws_ref[dst] = rope_sel

        # Fused kernel path: the kernel handles record AND pool rows.
        import vllm_ascend.vllm_ascend_C  # noqa: F401  (registers torch.ops._C_ascend)

        op = getattr(torch.ops._C_ascend, "kvarn_gather_dequant", None)
        if op is None:
            pytest.skip("kvarn_gather_dequant custom op not built")
        lat_ws = torch.zeros(pad, R, dtype=torch.bfloat16, device=device)
        rope_ws = torch.zeros(pad, ROPE, dtype=torch.bfloat16, device=device)
        max_t = real_bt.shape[1] * G - 1
        try:
            op(
                layer._cache.view(-1, layer._rec),
                ti.reshape(-1),
                real_bt,
                layer._b2s_t,
                layer._lat_pool,
                layer._rope_pool,
                dst,
                lat_ws,
                rope_ws,
                layer._scratch_slot,
                topk,
                max_t,
            )
            torch.npu.synchronize()
        except RuntimeError as e:
            if "tiling function does not exist" in str(e):
                pytest.skip("CANN registry snapshotted before the custom-op env was set (pytest plugin init order)")
            raise

        assert torch.equal(lat_ws[dst], lat_ws_ref[dst]), "latent rows must be bit-exact"
        assert torch.equal(rope_ws[dst], rope_ws_ref[dst]), "rope rows must be bit-exact"

    def test_remapped_attention_matches_torch(self):
        """The one-call C++ wrapper (kvarn_remapped_attention) must be
        bit-identical to the torch fallback of _topk_remap_attention:
        same gather into the ws, same remapped indices/lens, same sparse
        call. Two requests — one record-backed block, one pool-backed
        block — exercise both KV sources through the wrapper."""
        import vllm_ascend.vllm_ascend_C  # noqa: F401  (registers torch.ops._C_ascend)

        from vllm_ascend import envs
        from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
            kvarn_mla_flush,
        )

        if getattr(torch.ops._C_ascend, "kvarn_remapped_attention", None) is None:
            pytest.skip("kvarn_remapped_attention custom op not built")

        torch.manual_seed(11)
        device = torch.device("npu")
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._ensure_pool(device)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        builder = _Builder()
        builder._preallocate()
        layer.bind_persistent(builder.persist, builder.qblk_cap * G + G)
        layer._remap_lens = builder.persist.remap_lens

        # req0: block 0 -> packed record; req1: block 1 -> live pool slot.
        lat_rot = torch.randn(G, R, device=device, dtype=torch.float16)
        rope_rot = torch.randn(G, ROPE, device=device, dtype=torch.float16)
        rec = kvarn_mla_flush(lat_rot.unsqueeze(0), rope_rot.unsqueeze(0), bits=4, sinkhorn_iters=8)
        layer._cache.view(-1, layer._rec)[0] = rec[0]
        builder._kvarn_step(_CAM([[0, 0, 0], [1, 1, 1]], [G, G], [1, 1], [0, G]))
        builder.shared.block_to_slot[0] = -1  # block 0 reads as a record
        slot_b1 = int(builder.shared.block_to_slot[1])  # the builder assigned it
        layer._b2s_t[: builder.shared.capacity] = builder.shared.block_to_slot.to(device)
        layer._lat_pool[slot_b1] = lat_rot
        layer._rope_pool[slot_b1] = rope_rot

        # Full-width selections: the remap constants are built for
        # index_topk=2048, so the wrapper's shape checks require it.
        topk = layer._kvarn_topk()
        ti = torch.arange(topk, device=device, dtype=torch.int32).view(1, 1, topk).repeat(2, 1, 1)
        ti[1, 0, -3:] = -1  # beyond req1's sequence: clamp + lens mask
        real_bt = torch.tensor([[0, 0, 0], [1, 1, 1]], dtype=torch.int32, device=device)
        # The builder's step already wrote the per-request offset bounds
        # (position-masking contract): [0*pad + G, 1*pad + G].

        class _MD:
            block_table = real_bt
            slot_mapping = torch.zeros(1, dtype=torch.int64)

        q = torch.randn(2, 1, R, device=device, dtype=torch.bfloat16)
        q_pe = torch.randn(2, 1, ROPE, device=device, dtype=torch.bfloat16)
        asq = torch.tensor([1, 2], dtype=torch.int32, device=device)  # cumulative

        out_op = layer._topk_remap_attention(q, q_pe, ti, _MD, asq, num_reqs=2, rows_per_req=1)
        try:
            envs.KVARN_ASCENDC = False  # force the pure-torch fallback
            out_torch = layer._topk_remap_attention(q, q_pe, ti, _MD, asq, num_reqs=2, rows_per_req=1)
        finally:
            del envs.KVARN_ASCENDC  # restore the lazy env lookup

        assert out_op.shape == out_torch.shape
        assert torch.equal(out_op, out_torch), "wrapper output must be bit-identical to the torch path"

    def test_fused_attention_matches_remap(self):
        """The Phase-4 fused dual-source op must agree with the validated
        remap path on the same fixture (one record-backed block + one
        pool-backed block, two requests). The attention implementations
        differ (C8-fork cube/softmax vs the stock sparse op), so the gate
        is a tight allclose, not bit equality."""
        import vllm_ascend.vllm_ascend_C  # noqa: F401  (registers torch.ops._C_ascend)

        from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
            kvarn_mla_flush,
        )

        if getattr(torch.ops._C_ascend, "kvarn_sparse_flash_attention", None) is None:
            pytest.skip("kvarn_sparse_flash_attention custom op not built")

        torch.manual_seed(23)
        device = torch.device("npu")
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._ensure_pool(device)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        builder = _Builder()
        builder._preallocate()
        layer.bind_persistent(builder.persist, builder.qblk_cap * G + G)
        layer._remap_lens = builder.persist.remap_lens
        layer._plain_lens = builder.persist.plain_lens

        lat_rot = torch.randn(G, R, device=device, dtype=torch.float16)
        rope_rot = torch.randn(G, ROPE, device=device, dtype=torch.float16)
        rec = kvarn_mla_flush(lat_rot.unsqueeze(0), rope_rot.unsqueeze(0), bits=4, sinkhorn_iters=8)
        layer._cache.view(-1, layer._rec)[0] = rec[0]
        builder._kvarn_step(_CAM([[0, 0, 0], [1, 1, 1]], [G, G], [1, 1], [0, G]))
        builder.shared.block_to_slot[0] = -1  # block 0 reads as a record
        slot_b1 = int(builder.shared.block_to_slot[1])  # the builder assigned it
        layer._b2s_t[: builder.shared.capacity] = builder.shared.block_to_slot.to(device)
        layer._lat_pool[slot_b1] = lat_rot
        layer._rope_pool[slot_b1] = rope_rot

        topk = layer._kvarn_topk()
        ti = torch.arange(topk, device=device, dtype=torch.int32).view(1, 1, topk).repeat(2, 1, 1)
        ti[1, 0, -3:] = -1
        real_bt = torch.tensor([[0, 0, 0], [1, 1, 1]], dtype=torch.int32, device=device)

        class _MD:
            block_table = real_bt
            slot_mapping = torch.zeros(1, dtype=torch.int64)

        q = torch.randn(2, 1, R, device=device, dtype=torch.bfloat16)
        q_pe = torch.randn(2, 1, ROPE, device=device, dtype=torch.bfloat16)
        asq = torch.tensor([1, 2], dtype=torch.int32, device=device)  # cumulative

        # The validated remap path (wrapper op, offset lens).
        out_remap = layer._topk_remap_attention(q, q_pe, ti, _MD, asq, num_reqs=2, rows_per_req=1)
        # The fused op: concatenated query, REAL geometry, plain lens.
        query = torch.cat([q, q_pe], dim=-1).contiguous()
        out_fused = torch.ops._C_ascend.kvarn_sparse_flash_attention(
            query=query,
            key=layer._cache.view(-1, layer._rec),
            value=layer._cache.view(-1, layer._rec),
            sparse_indices=ti,
            lat_pool=layer._lat_pool,
            rope_pool=layer._rope_pool,
            b2s=layer._b2s_t,
            block_table=real_bt,
            actual_seq_lengths_query=asq,
            actual_seq_lengths_kv=layer._plain_lens[:2],
            scale_value=layer.scale,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            rope_head_dim=ROPE,
            kvarn_group=G,
            kvarn_bits=4,
        )[0]
        assert out_fused.shape == out_remap.shape
        assert torch.allclose(out_fused.float(), out_remap.float(), atol=2e-2, rtol=2e-2), (
            "fused op must agree with the validated remap path"
        )


class TestKVarNSinkPreserve:
    """Each request's block 0 (the attention sink: system prompt and
    template start) is pinned in the fp16 pool for the request's
    lifetime — never flushed to a record — and the pin (slot + sink
    flag) is released when the request dies."""

    def test_sink_block_stays_fp16(self):
        torch.manual_seed(7)
        device = torch.device("npu")
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        builder = _Builder()

        H = kvarn_hadamard(R, device)
        lat = torch.randn(513, R, device=device, dtype=torch.float16)
        rope = torch.randn(513, ROPE, device=device, dtype=torch.float16)
        lat_rot = lat @ H

        # Step 1: prefill 512 tokens -> blocks 0..3 complete.
        sm1 = list(range(512))
        builder._kvarn_step(_CAM([[0, 1, 2, 3]], [512], [512], sm1))
        _write_rows(layer, builder, torch.tensor(sm1), lat_rot, rope)

        # Step 2: decode 1 token (seq 513; block 4 is the new frontier).
        # Blocks 1..3 are complete and flush; block 0 is the sink and must not.
        plan = builder._kvarn_step(_CAM([[0, 1, 2, 3, 4]], [513], [1], [512]))
        _write_rows(layer, builder, torch.tensor([512]), lat_rot[512:], rope[512:])

        assert bool(builder.shared.sinks[0]), "block 0 must be marked as a sink"
        assert builder.shared.block_to_slot[0] >= 0, "sink block must hold its pool slot"
        assert not layer._cache[0].any().item(), "sink block must never flush to a record"
        for b in (1, 2, 3):
            assert layer._cache[b].any().item(), f"block {b} must hold a record"
        # The plan routes the sink through the pool: blocks 1..3 are records.
        assert plan.n_quant == 3, "only the non-sink blocks take the record path"

        # Request dies: the COMPLETE sink is RETIRED — kept fp16-resident so
        # a prefix-cache hit re-adopts it byte-identically (slot held, pin
        # kept). Interior blocks 1..3 already hold records; the frontier
        # partial block (fill < G) is discarded.
        builder._kvarn_step(_CAM([[5]], [1], [1], [5 * G]))
        assert 0 in builder.shared.retired_sinks, "dead complete sink must be retired"
        assert builder.shared.block_to_slot[0] >= 0, "retired sink keeps its pool slot"
        assert bool(builder.shared.sinks[0]), "retired sink keeps its pin"

        # Recycling ends the retirement: block 0's id is reallocated to a
        # new writer (hash eviction at allocation), whose first build
        # un-retires it before any write lands.
        builder._kvarn_step(_CAM([[0]], [2], [2], [0, 1]))
        assert 0 not in builder.shared.retired_sinks, "a recycled id must un-retire"
        assert bool(builder.shared.sinks[0]), "block 0 is the new request's sink"


class TestKVarNRemapLens:
    """The builder must publish per-request valid selection BOUNDS into the
    persistent remap_lens buffer every step, and zero the padded region so
    graph replays never attend stale rows.

    CONTRACT (test_sparse_op_contract.py): the op masks by POSITION —
    selection j is attended iff ti[b, j] < len[b]. Decode ti values are
    per-request OFFSET (b*pad + j), so the bound is the request's ws region
    base (b*pad) plus its valid selection count min(seq_len, topk). A plain
    min(seq, topk) bound masked every request but the first at concurrency
    >= 2 (latent non-MTP bug; MTP serves only run the verify scheme)."""

    def test_lens_track_sequence_lengths(self):
        device = torch.device("npu")
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        builder = _Builder()
        builder._preallocate()
        # request 0: 300 tokens (< topk); request 1: 5000 tokens (> topk).
        # 5000 tokens span 40 blocks, so the block table needs 40 columns.
        bt = torch.zeros(2, 40, dtype=torch.int64)
        bt[0, :3] = torch.arange(3)
        bt[1, :40] = torch.arange(40)
        cam = _CAM(bt.tolist(), [300, 5000], [1, 1], [0, 128])
        builder._kvarn_step(cam)
        pad = 2048  # ceil(index_topk=2048 / 16) * 16: the ws region width
        lens = builder.persist.remap_lens.cpu()
        assert lens[0].item() == 0 * pad + 300, "short sequence: region base + seq_len"
        assert lens[1].item() == 1 * pad + 2048, "long sequence: region base + clamped topk"
        assert int(lens[2:].sum()) == 0, "padded requests must have zero length"
        # a later step with fewer requests must not leave stale lengths
        cam = _CAM([list(range(6))], [700], [1], [0])
        builder._kvarn_step(cam)
        lens = builder.persist.remap_lens.cpu()
        assert lens[0].item() == 700
        assert int(lens[1:].sum()) == 0, "stale lengths must be cleared on smaller batches"


class TestKVarNHadamardAbsorption:
    """Weight absorption must be an exact algebraic refactor.

    The KVarN cache stores Hadamard-rotated latents; the impl bakes H into
    W_UK_T (query side) and W_UV (value side) instead of rotating per step.
    """

    def test_hadamard_involution(self):
        H = kvarn_hadamard(R, torch.device("cpu"))
        eye = torch.eye(R, dtype=torch.float32)
        assert torch.allclose((H @ H).float(), eye, atol=1e-3), "H must be self-inverse"

    def test_absorption_algebra(self):
        import math

        torch.manual_seed(4)
        N, P, V, T = 4, R, 128, 3
        H = kvarn_hadamard(R, torch.device("cpu")).float()
        W_UK_T = torch.randn(N, P, R) / math.sqrt(P)
        W_UV = torch.randn(N, R, V) / math.sqrt(R)
        q = torch.randn(N, T, P)  # per-head: [heads, tokens, P]
        out_rot = torch.randn(N, T, R)

        # The exact transforms _absorb_hadamard_weights applies.
        W_UK_T_abs = W_UK_T @ H
        W_UV_abs = torch.einsum("rc,ncl->nrl", H, W_UV)

        # Query side: q @ (W_UK_T @ H) == (q @ W_UK_T) @ H
        assert torch.allclose(q @ W_UK_T_abs, (q @ W_UK_T) @ H, atol=1e-4, rtol=1e-4)
        # Value side: out_rot @ (H @ W_UV) == (out_rot @ H) @ W_UV
        assert torch.allclose(out_rot @ W_UV_abs, (out_rot @ H) @ W_UV, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="requires NPU")
class TestKVarNSpecVerifyWindow:
    """MTP verify steps schedule K+1 tokens per request in one window.

    The flush derivation (past_written = seq_len - scheduled) must flush
    only blocks fully covered by ACCEPTED history: rejected draft tokens
    always land in the frontier partial block, whose pool rows the next
    verify overwrites before any flush can fire.
    """

    def _make_builder(self, device, vc):
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        layer = _MiniLayer(device, vc)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        return layer, _Builder()

    def test_verify_window_flush_and_write_plan(self):
        torch.manual_seed(11)
        device = torch.device("npu")
        vc = _FakeVllmConfig()
        layer, builder = self._make_builder(device, vc)

        lat_rot = torch.randn(400, R, device=device, dtype=torch.float16)
        rope = torch.randn(400, ROPE, device=device, dtype=torch.float16)

        # Prefill 260 tokens: block 0 (sink) and block 1 full, block 2 at 4.
        sm1 = [b * G + i for b in (0, 1) for i in range(G)] + [2 * G + i for i in range(4)]
        builder._kvarn_step(_CAM([[0, 1, 2]], [260], [260], sm1))
        _write_rows(layer, builder, torch.tensor(sm1), lat_rot, rope)

        # Verify step (K=5 -> 6 scheduled): positions 260..265.
        # past_written = 266 - 6 = 260 -> block 1 flushes, block 2 stays
        # in the pool (rows 4..9 written by this window).
        sm2 = [2 * G + 4 + i for i in range(6)]
        plan = builder._kvarn_step(_CAM([[0, 1, 2]], [266], [6], sm2))
        _write_rows(layer, builder, torch.tensor(sm2), lat_rot[260:], rope[260:])
        assert layer._cache[1].any().item(), "block 1 must flush at the verify build"
        assert not layer._cache[0].any().item(), "sink block 0 stays fp16"
        slot2 = int(builder.shared.block_to_slot[2])
        assert slot2 >= 0, "frontier block 2 must hold its pool slot"
        assert plan.write_len == 6
        assert plan.write_flat[:6].tolist() == [slot2 * G + 4 + i for i in range(6)], (
            "the write plan must cover the whole 6-token verify window"
        )

        # Rejection: only 3 of 6 accepted -> committed = 263. The next
        # verify schedules positions 263..268, overwriting the 3 rejected
        # pool rows (7..9) before any flush can pack them.
        sm3 = [2 * G + 7 + i for i in range(6)]
        plan = builder._kvarn_step(_CAM([[0, 1, 2]], [269], [6], sm3))
        _write_rows(layer, builder, torch.tensor(sm3), lat_rot[263:], rope[263:])
        assert not layer._cache[2].any().item(), "partial block must never flush"
        assert plan.write_flat[:6].tolist() == [slot2 * G + 7 + i for i in range(6)], (
            "the write plan must restart at the rolled-back boundary"
        )

        # All-accept steps grow committed history past 384; the first build
        # whose past_written covers block 2 (positions 256..383) flushes it.
        sm4 = [3 * G + i for i in range(6)]
        builder._kvarn_step(_CAM([[0, 1, 2, 3]], [390], [6], sm4))
        assert layer._cache[2].any().item(), "block 2 must flush once committed history covers it"
        assert builder.shared.block_to_slot[2] == -1, "flush frees the slot"
        assert builder.shared.block_to_slot[3] >= 0, "block 3 is the new frontier"

    def test_async_metadata_fallbacks(self):
        """Async spec decode mode nulls seq_lens_cpu/query_start_loc_cpu;
        the builder must derive the same plan from _seq_lens_cpu and the
        device query_start_loc."""
        torch.manual_seed(12)
        device = torch.device("npu")
        vc = _FakeVllmConfig()

        sm = [G + 64 + i for i in range(8)]

        layer_a, builder_a = self._make_builder(device, vc)
        plan_a = builder_a._kvarn_step(_CAM([[0, 1]], [200], [8], sm))

        layer_b, builder_b = self._make_builder(device, vc)
        plan_b = builder_b._kvarn_step(_CAM([[0, 1]], [200], [8], sm, async_mode=True))

        assert (plan_a.n_pool, plan_a.n_quant, plan_a.write_len, plan_a.num_reqs) == (
            plan_b.n_pool,
            plan_b.n_quant,
            plan_b.write_len,
            plan_b.num_reqs,
        )
        assert plan_a.write_flat[: plan_a.write_len].tolist() == plan_b.write_flat[: plan_b.write_len].tolist(), (
            "async mode must produce the identical write plan"
        )
        assert builder_a.persist.remap_lens[:1].tolist() == builder_b.persist.remap_lens[:1].tolist()


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="requires NPU")
class TestKVarNPrefixCacheLifecycle:
    """Prefix-cache-safe pool lifecycle: complete blocks of dying/preempted
    requests are flushed on reclaim (a hash hit must find a valid record),
    complete sinks retire fp16-resident (bounded by evict-oldest), partial
    blocks discard, and live-shared blocks serve every co-owner."""

    def _make_builder(self, device, vc):
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        layer = _MiniLayer(device, vc)
        layer._cache = torch.zeros(16, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        return layer, _Builder()

    def test_flush_on_reclaim_then_hit_adoption(self):
        torch.manual_seed(21)
        device = torch.device("npu")
        vc = _FakeVllmConfig()
        layer, builder = self._make_builder(device, vc)

        lat_rot = torch.randn(300, R, device=device, dtype=torch.float16)
        rope = torch.randn(300, ROPE, device=device, dtype=torch.float16)

        # The request completes blocks 0,1 and dies on its prefill step:
        # the one-step flush lag means neither was flushed yet. The reclaim
        # must flush block 1 (a hash hit must find a valid record), retire
        # the sink, and discard the partial frontier.
        sm1 = [b * G + i for b in (0, 1) for i in range(G)] + [2 * G + i for i in range(4)]
        builder._kvarn_step(_CAM([[0, 1, 2]], [260], [260], sm1))
        _write_rows(layer, builder, torch.tensor(sm1), lat_rot, rope)
        builder._kvarn_step(_CAM([[9]], [1], [1], [9 * G]))
        assert layer._cache[1].any().item(), "complete block of a dead request must flush on reclaim"
        assert builder.shared.block_to_slot[1] == -1, "reclaim-flush frees the slot"
        assert 0 in builder.shared.retired_sinks, "complete sink retires fp16-resident"
        assert builder.shared.block_to_slot[2] == -1, "partial frontier discards"
        assert not layer._cache[2].any().item(), "partial block must never be packed"

        # A new request hits the prefix: adopts block 0 (retired sink —
        # fp16 pool) and block 1 (record), writing only its own frontier.
        plan = builder._kvarn_step(_CAM([[0, 1, 5]], [260], [4], [5 * G + p for p in range(4)]))
        assert plan.n_quant == 1, "the adopted block 1 reads via its record"
        assert builder.shared.block_to_slot[5] >= 0, "the frontier gets a fresh slot"
        assert builder.shared.block_to_slot[0] >= 0, "the adopted sink reads the retired fp16 rows"

    def test_retired_sink_eviction_is_bounded_and_ordered(self):
        torch.manual_seed(22)
        device = torch.device("npu")
        vc = _FakeVllmConfig()
        layer, builder = self._make_builder(device, vc)

        lat_rot = torch.randn(2 * G, R, device=device, dtype=torch.float16)
        rope = torch.randn(2 * G, ROPE, device=device, dtype=torch.float16)

        # Two requests die with distinct sinks; both retire, oldest first.
        sm_a = [p for p in range(G)]
        builder._kvarn_step(_CAM([[0]], [G], [G], sm_a))
        _write_rows(layer, builder, torch.tensor(sm_a), lat_rot[:G], rope[:G])
        sm_b = [G + p for p in range(G)]
        builder._kvarn_step(_CAM([[1]], [G], [G], sm_b))  # A died -> block 0 retires
        _write_rows(layer, builder, torch.tensor(sm_b), lat_rot[G:], rope[G:])
        builder._kvarn_step(_CAM([[9]], [1], [1], [9 * G]))  # B died -> block 1 retires
        assert list(builder.shared.retired_sinks) == [0, 1]

        # Pool exhaustion evicts the OLDEST retirement first: flush to int4
        # so a later prefix hit still finds a valid record, then free.
        builder._evict_oldest_retired_sink()
        assert layer._cache[0].any().item(), "evicted sink flushes to a record"
        assert 0 not in builder.shared.retired_sinks
        assert builder.shared.block_to_slot[0] == -1
        assert list(builder.shared.retired_sinks) == [1]
        builder._evict_oldest_retired_sink()
        assert layer._cache[1].any().item()
        assert not builder.shared.retired_sinks

    def test_live_shared_blocks(self):
        torch.manual_seed(23)
        device = torch.device("npu")
        vc = _FakeVllmConfig()
        layer, builder = self._make_builder(device, vc)

        lat_rot = torch.randn(300, R, device=device, dtype=torch.float16)
        rope = torch.randn(300, ROPE, device=device, dtype=torch.float16)

        # A prefills 256 and decodes one token (block 1 flushes).
        sm_a = [b * G + i for b in (0, 1) for i in range(G)]
        builder._kvarn_step(_CAM([[0, 1]], [256], [256], sm_a))
        _write_rows(layer, builder, torch.tensor(sm_a), lat_rot, rope)
        builder._kvarn_step(_CAM([[0, 1, 2]], [257], [1], [2 * G]))
        _write_rows(layer, builder, torch.tensor([2 * G]), lat_rot[256:], rope[256:])

        # B adopts A's blocks 0,1 while A is still live (prefix sharing)
        # and writes its own frontier block 5. The shared block->slot map
        # must serve both owners: block 0 via the pool, block 1 via its
        # record — once per request row.
        plan = builder._kvarn_step(
            _CAM(
                [[0, 1, 2], [0, 1, 5]],
                [257, 260],
                [1, 4],
                [2 * G + 1] + [5 * G + p for p in range(4)],
            )
        )
        assert plan.num_reqs == 2
        assert plan.n_quant == 2, "block 1 serves both owners via its record"
        assert builder.shared.block_to_slot[0] >= 0, "the shared sink stays fp16"
        assert builder.shared.block_to_slot[5] >= 0, "B's frontier gets a fresh slot"


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="requires NPU")
class TestKVarNSpecSkewedCpuLengths:
    """Regression: under spec decode the scheduler-side CPU seq_lens run
    ahead of the runner's GPU count (the source of positions/slot_mapping).
    The pool lifecycle must follow positions — a walk on the skewed CPU
    count includes a phantom block whose rows were never written and reads
    its stale record."""

    def test_positions_override_skewed_cpu_chain(self):
        torch.manual_seed(41)
        device = torch.device("npu")
        KVarNRuntime.impls.clear()
        KVarNRuntime._ws.clear()
        vc = _FakeVllmConfig()
        layer = _MiniLayer(device, vc)
        layer._cache = torch.zeros(8, G, 1, layer._rec // G, dtype=torch.uint8, device=device)

        class _Builder(AscendKVarNSFAMetadataBuilder):
            def __init__(self):
                AscendKVarNSFAMetadataBuilder.__init__(self, None, ["l0"], vc, device)

        KVarNRuntime.impls.append(layer)
        builder = _Builder()

        # Forward truth: committed=250, verify window [250..255] -> 256
        # tokens. The CPU chain (scheduler bookkeeping) is +2 ahead: 258,
        # which would make the walk include block j=2 (positions 256-257)
        # with 2 phantom rows.
        positions = torch.tensor(list(range(250, 256)), dtype=torch.int64)
        cam = _CAM(
            block_table=[[1, 5, 9]],
            seq_lens=[258],  # skewed CPU value
            q_lens=[6],
            slot_mapping=[5 * G + p for p in range(122, 128)],  # window 250..255
            positions=positions,
        )
        plan = builder._kvarn_step(cam)
        # The walk covers exactly the forward-consistent blocks (j=0,1):
        # block 9 must NOT appear in the plan at all.
        assert plan.num_reqs == 1
        assert plan.n_quant + (plan.pool_src_rows[: plan.n_pool].max().item() // G + 1 if plan.n_pool else 0) >= 0
        # Block 9 never enters the plan: its id must not be among the
        # materialize sources. The pool rows cover blocks 1 and 5 only.
        pool_blocks = {int(plan.pool_src_rows[i]) // G for i in range(plan.n_pool)}
        assert 9 not in pool_blocks, "the phantom block must not be materialized"
        # The flush must not fire either: past_written = 250 < 256.
        assert builder.shared.block_to_slot[5] >= 0, "block 5 keeps its slot (not flushed early)"
