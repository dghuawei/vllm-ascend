# SPDX-License-Identifier: Apache-2.0
"""Unit tests for PunicaWrapperNPU against the fused LoRA op semantics.

The kernel choice (gmm / the in-tree small-batch kernel / plain bgmv) lives
entirely inside the opaque add_lora_dense_shrink/add_lora_dense_expand/
add_lora_moe_shrink/add_lora_moe_expand ops, decided in C++ from tensor
shape and the process-wide dispatch flags, so these tests assert the
python-side call/branch structure
(which op gets called, with what arguments) instead of asserting which
kernel ran inside it.
"""

import unittest.mock as um
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch_npu  # noqa: F401
import vllm  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401  (registers torch.ops._C_ascend)

from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU, build_combined_lora_idx_allgather
from vllm_ascend.utils import AscendDeviceType

DEV = "npu:0"


def _make_wrapper(
    *,
    is_prefill=False,
    no_lora=False,
    device_type=AscendDeviceType.A2,
    capturing=False,
) -> PunicaWrapperNPU:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = no_lora
    wrapper.ascend_device_type = device_type
    wrapper._in_graph_mode = Mock(return_value=capturing)
    wrapper.bgmv_shrink = Mock()
    wrapper.bgmv_expand = Mock()
    wrapper.bgmv_expand_slice = Mock()
    wrapper.sgmv_shrink = Mock()
    wrapper.sgmv_expand = Mock()
    wrapper.sgmv_expand_slice = Mock()
    # CPU no_lora tensor consumed by the opaque LoRA ops (see
    # update_metadata). gmm-vs-not and fast-kernel-enabled are process-wide
    # C++ globals now (set once via torch.ops._C_ascend.set_lora_gmm_work_threshold/
    # set_lora_fast_kernel_enabled), not per-wrapper tensors -- tests that
    # care which branch add_lora_fused_moe takes set the threshold directly.
    wrapper._no_lora_cpu = torch.tensor(no_lora, dtype=torch.bool)
    # prefill_metadata is a read-only property computed from the fields above.
    # PunicaWrapperBase exposes these as read-only properties.
    wrapper.batch_size = 1
    wrapper.max_length = 1
    wrapper.token_nums = 1
    wrapper._seq_start_locs = torch.tensor([0])
    wrapper._seq_lengths = torch.tensor([1])
    wrapper._lora_indices_per_batch = torch.tensor([0])
    wrapper._token_lora_indices = torch.tensor([0, 1, 2, 3])
    wrapper._sampler_indices = torch.tensor([1, 0, 1, 0])
    wrapper.indices_len = [2, 2, 2, 2]
    return wrapper


@pytest.mark.parametrize(
    ("device_type", "max_lora_rank", "expect_torch_ops"),
    [
        (AscendDeviceType._310P, 8, True),
        (AscendDeviceType.A2, 128, True),
        (AscendDeviceType.A2, 16, False),
    ],
)
def test_punica_init_selects_kernel_backend(device_type, max_lora_rank, expect_torch_ops) -> None:
    from vllm.config import VllmConfig, set_current_vllm_config

    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(device_type),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=device_type,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes") as refresh,
        set_current_vllm_config(VllmConfig()),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=max_lora_rank,
                max_loras=2,
                fully_sharded_loras=False,
            ),
        )
    refresh.assert_called_once()
    if expect_torch_ops:
        from vllm.lora.ops.torch_ops import bgmv_shrink

        assert wrapper.bgmv_shrink is bgmv_shrink
    else:
        assert wrapper.bgmv_shrink is lora_ops.bgmv_shrink


def test_add_shrink_calls_opaque_op_once() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    x = torch.ones(2, 8)
    y = torch.zeros(2, 2, 4)  # [n_slices, T, rank]
    a = (torch.ones(1, 4, 8), torch.ones(1, 4, 8))
    with patch("torch.ops._C_ascend.add_lora_dense_shrink") as op:
        wrapper.add_shrink(y, x, a, 0.25)
    assert op.call_count == 1
    # add_lora_dense_shrink(y, x, lora_a, lora_indices, seq_len, token_lora_indices, scale, no_lora)
    assert op.call_args.args[0].shape == (2, 2, 4)
    assert op.call_args.args[6] == 0.25


def test_add_expand_calls_opaque_op_once() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 12)
    x = torch.zeros(2, 2, 4)  # shrink buffer, [n_slices, T, rank]
    b = (torch.ones(1, 4, 4), torch.ones(1, 8, 4))
    with patch("torch.ops._C_ascend.add_lora_dense_expand") as op:
        wrapper.add_expand(y, x, b, (4, 8), offset_start=0, add_inputs=True)
    assert op.call_count == 1
    assert op.call_args.args[6] == [4, 8]
    assert op.call_args.args[7] == 0


def test_add_lora_embedding_skips_when_no_lora() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=True)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8, dtype=torch.float16), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_not_called()
    wrapper.bgmv_expand.assert_not_called()


def test_add_lora_embedding_casts_input_to_fp32() -> None:
    # add_lora_embedding routes every batch through sgmv_expand with the
    # prefill metadata (the decode-only bgmv branch is gone).
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 8, dtype=torch.float16)
    weights = torch.ones(2, 8, 8)
    wrapper.add_lora_embedding(y, x, weights)
    passed_x = wrapper.sgmv_expand.call_args.args[0]
    assert passed_x.dtype == torch.float32


def test_add_lora_embedding_prefill_uses_sgmv_expand() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=False)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_called_once()
    wrapper.bgmv_expand.assert_not_called()


def test_add_lora_linear_calls_shrink_and_expand() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 8)
    a = (torch.ones(1, 4, 8),)
    b = (torch.ones(1, 8, 4),)
    with (
        patch("torch.ops._C_ascend.add_lora_dense_shrink") as shrink,
        patch("torch.ops._C_ascend.add_lora_dense_expand") as expand,
    ):
        wrapper.add_lora_linear(y, x, a, b, 0.5, (8,))
    shrink.assert_called_once()
    expand.assert_called_once()


def test_add_lora_linear_allocates_fp32_buffer_via_add_lora() -> None:
    # add_lora_linear always routes through add_lora now (no separate
    # single-adapter kernel) -- assert the fp32 shrink buffer it allocates
    # matches the shapes add_shrink/add_expand expect.
    wrapper = _make_wrapper()
    wrapper.add_shrink = Mock()
    wrapper.add_expand = Mock()
    x = torch.ones(3, 8)
    y = torch.zeros(3, 16)
    a = (torch.ones(2, 4, 8),)
    b = (torch.ones(2, 16, 4),)
    wrapper.add_lora_linear(y, x, a, b, 1.0, (16,))
    buffer = wrapper.add_shrink.call_args.args[0]
    assert buffer.shape == (1, 3, 4)
    assert buffer.dtype == torch.float32
    wrapper.add_expand.assert_called_once()


def test_add_lora_fused_moe_requires_group_list() -> None:
    # The old branch-1 auto-substitution (combined_idx standing in for
    # group_list when the call looked like a small, non-fully-sharded batch)
    # is gone -- the caller must now say explicitly whether it has a real
    # group_list or is deliberately reusing combined_idx as one.
    wrapper = _make_wrapper()
    a = torch.ones(2, 4, 2, 8)
    b = torch.ones(2, 4, 8, 2)
    with pytest.raises(ValueError, match="requires group_list"):
        wrapper.add_lora_fused_moe(
            torch.zeros(2, 8),
            torch.ones(2, 8),
            (a,),
            (b,),
            expert_ids=torch.tensor([1, 2]),
            adapter_enabled=torch.tensor([1, 1]),
            token_lora_mapping=torch.tensor([0, 1]),
        )


def test_add_lora_fused_moe_decode_routes_to_fused_add_lora_op() -> None:
    wrapper = _make_wrapper()
    torch.ops._C_ascend.set_lora_gmm_work_threshold(1 << 62)
    a = torch.ones(2, 4, 2, 8)
    b = torch.ones(2, 4, 8, 2)
    combined_idx = build_combined_lora_idx_allgather(
        torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([1, 1]), 4
    )
    with (
        patch(
            "torch.ops._C_ascend.add_lora_moe_shrink",
            return_value=([torch.zeros(1, 2, 2)], False),
        ) as shrink,
        patch("torch.ops._C_ascend.add_lora_moe_expand") as expand,
    ):
        wrapper.add_lora_fused_moe(
            torch.zeros(2, 8),
            torch.ones(2, 8),
            (a,),
            (b,),
            adapter_enabled=torch.tensor([1, 1]),
            combined_idx=combined_idx,
            group_list=combined_idx,
        )
    shrink.assert_called_once()
    expand.assert_called_once()
    wrapper.bgmv_shrink.assert_not_called()


def test_add_lora_logits_uses_sampler_indices() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 16)
    a = torch.ones(2, 4, 16)
    b = torch.ones(2, 8, 4)
    wrapper.add_lora_logits(y, x, a, b, scale=1.0)
    passed_indices = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(passed_indices, torch.tensor([1, 0]))


# Fully-sharded two-op MoE LoRA path: add_lora_fused_moe(fully_sharded=True)
# routes shrink -> cross-rank collective (w13: all_gather, w2: all_reduce,
# both mocked analytically) -> expand, checked against an unsharded fp32
# reference.

H, IN_D, R, E, L, TP = 1024, 1024, 64, 4, 2, 8
R_LOC, I_LOC, H_LOC = R // TP, IN_D // TP, H // TP
R2_LOC = 16 // TP  # narrow-shard case (forces gmm dispatch)


def _make_fs_wrapper(gmm: bool, num_tokens: int) -> PunicaWrapperNPU:
    """Sets the process-wide gmm work threshold so this call lands on the
    requested dispatch side; the fast kernel stays disabled throughout."""
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._no_lora_cpu = torch.tensor(False, dtype=torch.bool)
    torch.ops._C_ascend.set_lora_gmm_work_threshold(0 if gmm else (1 << 62))
    # This file tests the gmm/bgmv split specifically; keep the in-tree
    # fast kernel out of the picture entirely.
    torch.ops._C_ascend.set_lora_fast_kernel_enabled(False)
    return wrapper


def _routing(T: int, seed: int):
    """Rows sorted by expert (gmm requirement); mixed slots incl. -1."""
    torch.manual_seed(seed)
    slots = torch.randint(-1, L, (T,))
    experts = torch.sort(torch.randint(0, E, (T,))).values
    combined = torch.where(slots >= 0, slots * E + experts, torch.full_like(slots, -1))
    group_list = torch.bincount(experts, minlength=E).to(torch.int64)
    return slots, experts, combined, group_list


def _shrink_ref(x, a, slots, experts, out_width_layout):
    """fp32 shrink of x against a [L, E, r, K] shard, on the given layout.

    out_width_layout: 'flat' -> [T, L*r] (gmm per-slice buffer),
                      'stacked' -> [1, T, r] (bgmv stacked buffer slice 0).
    """
    T = x.shape[0]
    if out_width_layout == "flat":
        out = torch.zeros(T, L * a.shape[2], dtype=torch.float32, device=DEV)
        for t in range(T):
            slot = int(slots[t])
            if slot < 0:
                continue
            out[t, slot * a.shape[2] : (slot + 1) * a.shape[2]] = x[t].float() @ a[slot, int(experts[t])].float().T
        return out
    out = torch.zeros(1, T, a.shape[2], dtype=torch.float32, device=DEV)
    for t in range(T):
        slot = int(slots[t])
        if slot < 0:
            continue
        out[0, t] = x[t].float() @ a[slot, int(experts[t])].float().T
    return out


def _expand_ref(y, shrink, b, slots, experts, slice_out, offset):
    """shrink is in the flat [T, L*R] layout; slice the slot block per row."""
    ref = y.float().clone()
    T = shrink.shape[0]
    for t in range(T):
        slot = int(slots[t])
        if slot < 0:
            continue
        z = shrink[t, slot * R : (slot + 1) * R]
        ref[t, offset : offset + slice_out[0]] += z @ b[0][slot, int(experts[t])].float().T
    return ref


@pytest.mark.parametrize("gmm", [True, False])
@pytest.mark.parametrize("w13", [True, False])
def test_two_op_fully_sharded(gmm: bool, w13: bool, expect_gmm: bool | None = None) -> None:
    """expect_gmm: the dispatch the mocks must emulate; defaults to gmm.
    The narrow-shard test passes gmm=False, expect_gmm=True to prove the
    BGMV_MIN_RANK guard overrides the decode flag."""
    if expect_gmm is None:
        expect_gmm = gmm
    torch.manual_seed(7)
    T = 48
    slots, experts, combined, group_list = _routing(T, 11)

    if w13:
        # A rank-sharded [L, E, R_LOC, H]; x replicated across ranks;
        # B column-sharded per slice [L, E, I_LOC, R].
        a_shards = [[(torch.randn(L, E, R_LOC, H, device=DEV) * 0.05).bfloat16() for _ in range(TP)] for _ in range(2)]
        b = [(torch.randn(L, E, I_LOC, R, device=DEV) * 0.05).bfloat16() for _ in range(2)]
        x = (torch.randn(T, H, device=DEV) * 0.3).bfloat16()
        y = (torch.randn(T, 2 * I_LOC, device=DEV) * 0.2).bfloat16()
        a_stacked = tuple(s[0] for s in a_shards)  # rank-0 tensors for the op
        slice_out = [bb.shape[2] for bb in b]
        offset = 0
        partials = [
            [_shrink_ref(x, a_shards[s][r], slots, experts, "flat" if expect_gmm else "stacked") for r in range(1, TP)]
            for s in range(2)
        ]

        def fake_gather(v, dim=-1):
            # gmm: per-slice [T, L, R_LOC] view; bgmv: stacked [S, T, R_LOC]
            if expect_gmm:
                assert v.shape == (T, L, R_LOC)
                s = fake_gather.slice_idx
                fake_gather.slice_idx += 1
                parts = [v] + [p.view(T, L, R_LOC) for p in partials[s]]
                return torch.cat(parts, dim=-1)
            assert v.shape == (2, T, R_LOC)
            parts = [v]
            for r in range(1, TP):
                stacked_r = torch.cat([partials[s][r - 1] for s in range(2)], dim=0)
                parts.append(stacked_r)
            return torch.cat(parts, dim=-1)

        def fake_reduce(v):
            raise AssertionError("w13 must all_gather, not all_reduce")

        # reference: unsharded A = rank-shards concatenated on the rank axis
        a_full = [torch.cat(s, dim=2).contiguous() for s in a_shards]
        shrink_full = [_shrink_ref(x, a_full[s], slots, experts, "flat") for s in range(2)]
        ref = y.float().clone()
        for t in range(T):
            slot = int(slots[t])
            if slot < 0:
                continue
            col = 0
            for s in range(2):
                ref[t, col : col + slice_out[s]] += (
                    shrink_full[s][t, slot * R : (slot + 1) * R] @ b[s][slot, int(experts[t])].float().T
                )
                col += slice_out[s]
    else:
        # A unsharded over the rank-local input slice [L, E, R, I_LOC];
        # per-rank x differs; B output-sharded [L, E, H_LOC, R].
        a = (torch.randn(L, E, R, I_LOC, device=DEV) * 0.05).bfloat16()
        b = [(torch.randn(L, E, H_LOC, R, device=DEV) * 0.05).bfloat16()]
        xs = [(torch.randn(T, I_LOC, device=DEV) * 0.3).bfloat16() for _ in range(TP)]
        x = xs[0]
        y = (torch.randn(T, H_LOC, device=DEV) * 0.2).bfloat16()
        a_stacked = (a,)
        slice_out = [b[0].shape[2]]
        offset = 0  # tp_rank 0
        partials = [_shrink_ref(xs[r], a, slots, experts, "flat" if expect_gmm else "stacked") for r in range(1, TP)]

        def fake_gather(v, dim=-1):
            raise AssertionError("w2 must all_reduce, not all_gather")

        def fake_reduce(v):
            if expect_gmm:
                assert v.shape == (T, L * R)
                extra = torch.zeros_like(v)
                for p in partials:
                    extra += p
                return v + extra
            assert v.shape == (1, T, R)
            out = v.clone()
            for p in partials:
                out += p
            return out

        # sum of per-rank partials == shrink over the full input (A identical
        # across ranks; each rank sees a different input-slice)
        summed = None
        for xr in xs:
            p = _shrink_ref(xr, a, slots, experts, "flat")
            summed = p if summed is None else summed + p
        ref = _expand_ref(y, summed, b, slots, experts, slice_out, offset)

    wrapper = _make_fs_wrapper(gmm, T)
    y_out = y.clone()
    fake_gather.slice_idx = 0
    with (
        um.patch(
            "vllm_ascend.lora.punica_npu.tensor_model_parallel_all_gather",
            side_effect=fake_gather,
        ),
        um.patch(
            "vllm_ascend.lora.punica_npu.tensor_model_parallel_all_reduce",
            side_effect=fake_reduce,
        ),
        um.patch(
            "vllm_ascend.lora.punica_npu.get_tensor_model_parallel_world_size",
            return_value=TP,
        ),
    ):
        ret = wrapper.add_lora_fused_moe(
            y=y_out,
            x=x,
            lora_a_stacked=a_stacked,
            lora_b_stacked=tuple(b),
            expert_ids=None,
            adapter_enabled=torch.ones(L + 1, device=DEV, dtype=torch.int32),
            fully_sharded=True,
            token_lora_mapping=combined.to(DEV),
            combined_idx=combined.to(DEV),
            group_list=group_list.to(DEV),
            group_list_type=1,
            offset=offset,
        )
        # Return contract: the gmm-expand-cannot-accumulate-into-its-own-
        # output case (a covers-y fully-sharded gmm dispatch) is now folded
        # into y entirely inside add_lora_moe_expand (a scratch buffer +
        # explicit fold), so this always returns None regardless of gmm/bgmv.
        assert ret is None, "add_lora_moe_expand folds in place and always returns None"

    err = (y_out.float() - ref).abs().max().item()
    name = f"{'w13' if w13 else 'w2'}-{'gmm' if gmm else 'bgmv'}"
    print(f"{name}: T={T} err={err:.3e}")
    assert err < 5e-2, f"{name} max_err={err}"


def test_two_op_narrow_rank_shard_bgmv() -> None:
    """R/tp < 8 must work on the bgmv decode path (kernel CopyOutPad fix).

    bgmv_shrink's per-row store used DataCopy, which silently drops copies
    that are not 32B-aligned (rank < 8 fp32 elements); it now routes through
    DataCopyPad. This test uses R = 16, TP = 8 -> R_LOC = 2, the production
    fully-sharded shape for max_lora_rank 16, on the decode (bgmv) dispatch.
    The expand input is the gathered full rank (16), which bgmv_expand's
    reduce tree supports.
    """
    saved = {k: globals()[k] for k in ("R", "R_LOC", "IN_D", "I_LOC", "H", "H_LOC")}
    try:
        globals().update(R=16, R_LOC=R2_LOC, I=1024, I_LOC=1024 // TP, H=1024, H_LOC=1024 // TP)
        # decode-shaped batch with gmm disabled: bgmv must be correct
        test_two_op_fully_sharded(False, True, expect_gmm=False)
    finally:
        globals().update(saved)


@pytest.mark.parametrize("gmm", [True, False])
def test_w2_partial_expand_fold(gmm: bool) -> None:
    """partial_expand must skip the dedicated w2 all-reduce.

    Each rank expands its partial shrink (input-sharded full-rank A) into
    its tp_rank output slice of the [T, H] partial down_out; the MoE
    runner's final TP all-reduce completes the delta. Emulated here by
    summing TP per-rank outputs (each rank's base partial reused).
    """
    torch.manual_seed(23)
    T = 48
    R_, E_, L_ = R, E, L
    slots, experts, combined, group_list = _routing(T, 23)
    I2_LOC = 256  # w2 lora_a input shard (silu width per rank)

    a = (torch.randn(L_, E_, R_, I2_LOC, device=DEV) * 0.05).bfloat16()
    b_all = [(torch.randn(L_, E_, H // TP, R_, device=DEV) * 0.05).bfloat16() for _ in range(TP)]
    xs = [(torch.randn(T, I2_LOC, device=DEV) * 0.3).bfloat16() for _ in range(TP)]
    y0 = (torch.randn(T, H, device=DEV) * 0.2).bfloat16()  # full-width partial

    def partial_z(xr):
        out = torch.zeros(T, R_, dtype=torch.float32, device=DEV)
        for t in range(T):
            s = int(slots[t])
            if s < 0:
                continue
            out[t] = xr[t].float() @ a[s, int(experts[t])].float().T
        return out

    def fake_gather(v, dim=-1):
        raise AssertionError("partial_expand must not all_gather")

    ar_called = {"n": 0}

    def fake_reduce(v):
        ar_called["n"] += 1
        raise AssertionError("partial_expand must not all_reduce")

    wrapper = _make_fs_wrapper(gmm, T)
    y_out = y0.clone()
    with (
        um.patch(
            "vllm_ascend.lora.punica_npu.tensor_model_parallel_all_gather",
            side_effect=fake_gather,
        ),
        um.patch(
            "vllm_ascend.lora.punica_npu.tensor_model_parallel_all_reduce",
            side_effect=fake_reduce,
        ),
        um.patch(
            "vllm_ascend.lora.punica_npu.get_tensor_model_parallel_world_size",
            return_value=TP,
        ),
    ):
        wrapper.add_lora_fused_moe(
            y=y_out,
            x=xs[0],
            lora_a_stacked=(a,),
            lora_b_stacked=(b_all[0],),
            expert_ids=None,
            adapter_enabled=torch.ones(L_ + 1, device=DEV, dtype=torch.int32),
            fully_sharded=True,
            partial_expand=True,
            token_lora_mapping=combined.to(DEV),
            combined_idx=combined.to(DEV),
            group_list=group_list.to(DEV),
            group_list_type=1,
            offset=0,  # tp_rank 0
        )

    # Emulate the final MoE all-reduce: each rank's y0-partial plus its own
    # block delta, summed over ranks.
    ref = y0.float() * TP
    for r in range(TP):
        z = partial_z(xs[r])
        blk = torch.zeros(T, H // TP, dtype=torch.float32, device=DEV)
        for t in range(T):
            s = int(slots[t])
            if s < 0:
                continue
            blk[t] = z[t] @ b_all[r][s, int(experts[t])].float().T
        ref[:, r * (H // TP) : (r + 1) * (H // TP)] += blk

    # y_out is rank-0's partial: y0 + block-0 delta; ref - (TP-1)*y0 gives
    # exactly y0 + sum_r(block_r) -- rank 0's view after the final AR only
    # contains its own block delta, so strip the other ranks' blocks.
    expected = (ref - (TP - 1) * y0.float()).clone()
    expected[:, H // TP :] = y0.float()[:, H // TP :]
    err = (y_out.float() - expected).abs().max().item()
    print(f"w2-fold gmm={int(gmm)}: no-collective={ar_called['n'] == 0} err={err:.3e}")
    assert err < 5e-2, err


@pytest.mark.parametrize("gmm", [False, True])
@pytest.mark.parametrize("w13", [True, False])
def test_phase_split_matches_full(gmm: bool, w13: bool) -> None:
    """phase="shrink" + phase="expand" must be bitwise-equal to the full
    sequential call (same kernels, same inputs; the mocks only need to be
    identical across both paths, not physically correct -- other ranks
    contribute zeros)."""
    torch.manual_seed(3)
    T = 24
    slots, experts, combined, group_list = _routing(T, 5)
    if w13:
        a = tuple((torch.randn(L, E, R_LOC, H, device=DEV) * 0.05).bfloat16() for _ in range(2))
        b = tuple((torch.randn(L, E, I_LOC, R, device=DEV) * 0.05).bfloat16() for _ in range(2))
        x = (torch.randn(T, H, device=DEV) * 0.3).bfloat16()
        y_w = 2 * I_LOC
    else:
        a = ((torch.randn(L, E, R, I_LOC, device=DEV) * 0.05).bfloat16(),)
        b = ((torch.randn(L, E, H_LOC, R, device=DEV) * 0.05).bfloat16(),)
        x = (torch.randn(T, I_LOC, device=DEV) * 0.3).bfloat16()
        y_w = H_LOC
    kw = dict(
        x=x,
        lora_a_stacked=a,
        lora_b_stacked=b,
        expert_ids=None,
        adapter_enabled=torch.ones(L + 1, device=DEV, dtype=torch.int32),
        fully_sharded=True,
        token_lora_mapping=combined.to(DEV),
        combined_idx=combined.to(DEV),
        group_list=group_list.to(DEV),
        group_list_type=1,
        offset=0,
    )

    def fake_gather(v, dim=-1):
        # emulate a full-TP gather: other ranks contribute zeros
        return torch.cat([v] + [torch.zeros_like(v)] * (TP - 1), dim=dim)

    def fake_reduce(v):
        return v

    wrapper = _make_fs_wrapper(gmm, T)
    y0 = (torch.randn(T, y_w, device=DEV) * 0.2).bfloat16()
    with (
        um.patch(
            "vllm_ascend.lora.punica_npu.tensor_model_parallel_all_gather",
            side_effect=fake_gather,
        ),
        um.patch(
            "vllm_ascend.lora.punica_npu.tensor_model_parallel_all_reduce",
            side_effect=fake_reduce,
        ),
        um.patch(
            "vllm_ascend.lora.punica_npu.get_tensor_model_parallel_world_size",
            return_value=TP,
        ),
    ):
        y_full = y0.clone()
        wrapper.add_lora_fused_moe(y=y_full, **kw)
        y_phased = y0.clone()
        bufs = wrapper.add_lora_fused_moe(y=y_phased, phase="shrink", **kw)
        assert bufs is not None
        wrapper.add_lora_fused_moe(y=y_phased, phase="expand", shrink_buffers=bufs, **kw)
    assert torch.equal(y_full, y_phased), (
        f"phase split differs from full ({'w13' if w13 else 'w2'}-{'gmm' if gmm else 'bgmv'})"
    )
    print(f"phase-split {'w13' if w13 else 'w2'}-{'gmm' if gmm else 'bgmv'}: bitwise equal")
