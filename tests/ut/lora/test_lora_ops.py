# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch_npu  # noqa: F401
import vllm  # noqa: F401

import vllm_ascend.lora.punica_npu as punica_mod
from vllm_ascend.lora import lora_ops
from vllm_ascend.lora.fused_moe import (
    moe_lora_apply_w2,
    moe_lora_apply_w13,
    reset_lora_indices,
)
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU

_HAS_NPU = (
    hasattr(torch, "npu")
    and torch.npu.is_available() is True
    and hasattr(torch.ops._C_ascend, "set_lora_gmm_work_threshold")
)
npu_only = pytest.mark.skipif(not _HAS_NPU, reason="add_lora requires an NPU")
DEV = "npu:0"


def _patch_c_ascend(**ops):
    fake = SimpleNamespace(**ops)
    return patch.object(torch.ops, "_C_ascend", fake, create=True)


def test_bgmv_shrink_forwards_scale_in_kernel_order() -> None:
    shrink = Mock(return_value="shrink")
    inputs = torch.ones(2, 4)
    weights = torch.ones(3, 8, 4)
    output = torch.zeros(2, 8)
    indices = torch.tensor([0, -1])
    with _patch_c_ascend(bgmv_shrink=shrink):
        assert lora_ops.bgmv_shrink(inputs, weights, output, indices, scaling=0.5) == "shrink"
    shrink.assert_called_once_with(inputs, weights, indices, output, 0.5)


def test_bgmv_expand_uses_full_output_width_and_drops_add_inputs() -> None:
    expand = Mock(return_value=None)
    inputs = torch.ones(2, 8)
    weights = torch.ones(3, 16, 8)
    output = torch.zeros(2, 16)
    indices = torch.tensor([1, 0])
    with _patch_c_ascend(bgmv_expand=expand):
        assert lora_ops.bgmv_expand(inputs, weights, output, indices, add_inputs=False) is output
    expand.assert_called_once_with(inputs, weights, indices, output, 0, 16)


def test_bgmv_expand_slice_forwards_offset_and_size() -> None:
    expand = Mock(return_value=None)
    inputs = torch.ones(2, 8)
    weights = torch.ones(3, 4, 8)
    output = torch.zeros(2, 12)
    indices = torch.tensor([0, 1])
    with _patch_c_ascend(bgmv_expand=expand):
        assert (
            lora_ops.bgmv_expand_slice(inputs, weights, output, indices, slice_offset=4, slice_size=4, add_inputs=False)
            is output
        )
    expand.assert_called_once_with(inputs, weights, indices, output, 4, 4)


def test_sgmv_wrappers_drop_unused_batch_metadata() -> None:
    shrink = Mock(return_value="sgmv_shrink")
    expand = Mock(return_value=None)
    inputs = torch.ones(4, 8)
    a_weights = torch.ones(2, 16, 8)
    b_weights = torch.ones(2, 32, 16)
    output = torch.zeros(4, 16)
    expand_out = torch.zeros(4, 32)
    seq_len = torch.tensor([2, 2])
    indices = torch.tensor([0, 1])
    unused = torch.tensor([0, 2])
    with _patch_c_ascend(sgmv_shrink=shrink, sgmv_expand=expand):
        assert lora_ops.sgmv_shrink(inputs, a_weights, output, unused, seq_len, indices, 2, 2, 4, 0.25) == "sgmv_shrink"
        assert (
            lora_ops.sgmv_expand(
                inputs,
                b_weights,
                expand_out,
                unused,
                seq_len,
                indices,
                2,
                2,
                4,
                add_inputs=True,
            )
            is expand_out
        )
        assert (
            lora_ops.sgmv_expand_slice(
                inputs,
                b_weights,
                expand_out,
                unused,
                seq_len,
                indices,
                2,
                2,
                4,
                slice_offset=8,
                slice_size=16,
                add_inputs=True,
            )
            is expand_out
        )
    shrink.assert_called_once_with(inputs, a_weights, indices, seq_len, output, 0.25)
    assert expand.call_args_list[0].args == (inputs, b_weights, indices, seq_len, expand_out, 0, 32)
    assert expand.call_args_list[1].args == (inputs, b_weights, indices, seq_len, expand_out, 8, 16)


def test_lora_is_capturing_v1_forward_context() -> None:
    fake_npu = SimpleNamespace(is_current_stream_capturing=lambda: False)
    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=SimpleNamespace(capturing=True)),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=None)),
        patch.object(torch, "npu", fake_npu, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=SimpleNamespace(capturing=False)),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=False)),
        patch.object(torch, "npu", fake_npu, create=True),
    ):
        assert lora_ops._lora_is_capturing() is False


def test_lora_is_capturing_v2_forward_context_without_capturing_attr() -> None:
    # V2 ForwardContext does not define a `.capturing` attribute; `_lora_is_capturing()`
    # must not short-circuit on AttributeError before checking `_EXTRA_CTX` or stream capture.
    v2_fc = SimpleNamespace(additional_kwargs={})
    fake_npu_idle = SimpleNamespace(is_current_stream_capturing=lambda: False)
    fake_npu_capturing = SimpleNamespace(is_current_stream_capturing=lambda: True)

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=True)),
        patch.object(torch, "npu", fake_npu_idle, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=False)),
        patch.object(torch, "npu", fake_npu_capturing, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=None)),
        patch.object(torch, "npu", fake_npu_idle, create=True),
    ):
        assert lora_ops._lora_is_capturing() is False


@pytest.mark.parametrize("single_lora_slot", [True, False])
def test_lora_linear_skips_when_wrapper_no_lora(single_lora_slot: bool) -> None:
    class _DummyWrapper:
        def __init__(self) -> None:
            self.no_lora = True
            self._single_lora_slot = single_lora_slot
            self._lora_linear_kernel = Mock()
            self._lora_linear_matmul = Mock()

    wrapper = _DummyWrapper()
    wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wrapper_id] = wrapper
    y = torch.full((4, 8), 3.0, dtype=torch.bfloat16)
    expected = y.clone()
    x = torch.ones((4, 8), dtype=torch.bfloat16)
    a = [torch.ones((1, 1, 2, 8), dtype=torch.bfloat16)]
    b = [torch.ones((1, 1, 8, 2), dtype=torch.bfloat16)]

    try:
        with patch.object(lora_ops, "_try_lora_linear_triton", return_value=True) as mock_triton:
            lora_ops.lora_linear(wrapper_id, y, x, a, b, 1.0, [8], None, None, True)
        mock_triton.assert_not_called()
        wrapper._lora_linear_matmul.assert_not_called()
        wrapper._lora_linear_kernel.assert_not_called()
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    finally:
        lora_ops._LORA_WRAPPERS.pop(wrapper_id, None)


# add_lora kernel numeric tests (csrc/kernels/add_lora.cpp),
# reached through add_shrink/add_expand -> torch.ops._C_ascend.
# add_lora_dense_shrink/add_lora_dense_expand. Contract: R in {8, 16, 32, 64};
# H1/h2/yWidth multiples of 16; <= 4 slices; offset_start == 0; -1 = no
# adapter (untouched under accumulate, zeroed slice range under overwrite);
# fp16/bf16 in/out with fp32 accumulate; bitwise deterministic.

# TILE_H / W_IN_TILE mirror the kernel's tile constants; REF_TOL covers
# fp32-reference vs bf16/fp16 rounding.
TILE_H_REF = 4096
W_IN_TILE_REF = 8192
REF_TOL = 3e-2

# batch sizes straddling the kernel's grid-plan transitions
BATCH_SWEEP = [1, 8, 33, 128]


class _BareWrapper(PunicaWrapperNPU):
    """Shadows the read-only prefill_metadata / token_lora_indices base
    properties with per-test values (decode dispatch never reads the gmm
    branch's seq_len/lora_indices entries)."""

    _empty_idx = torch.empty(0, dtype=torch.long)
    prefill_metadata = (None, _empty_idx, _empty_idx, None, None, None)
    del _empty_idx

    @property
    def token_lora_indices(self):
        return self._test_token_lora_indices

    @token_lora_indices.setter
    def token_lora_indices(self, value):
        self._test_token_lora_indices = value


def _make_wrapper() -> PunicaWrapperNPU:
    """Bare wrapper: decode dispatch, fused kernel enabled, flags only."""
    wrapper = object.__new__(_BareWrapper)
    wrapper._no_lora_cpu = torch.tensor(False, dtype=torch.bool)
    torch.ops._C_ascend.set_lora_fast_kernel_enabled(True)
    return wrapper


def _make_case(
    batch: int,
    h1: int,
    rank: int,
    h2s: tuple,
    slots: list,
    dtype: torch.dtype,
    seed: int,
    y_width_extra: int = 0,
    num_slots: int = 8,
):
    """x, y0, per-slice stacks (a: [S,1,R,H1], b: [S,1,h2,R]) and slot mapping."""
    torch.manual_seed(seed)
    x = (torch.randn(batch, h1, device=DEV) * 0.3).to(dtype)
    a = [(torch.randn(num_slots, 1, rank, h1, device=DEV) * 0.05).to(dtype) for _ in h2s]
    b = [(torch.randn(num_slots, 1, h2, rank, device=DEV) * 0.05).to(dtype) for h2 in h2s]
    total_h2 = sum(h2s)
    y0 = (torch.randn(batch, total_h2 + y_width_extra, device=DEV) * 0.2).to(dtype)
    mapping = torch.tensor(slots, device=DEV, dtype=torch.long)
    return x, y0, a, b, mapping


def _reference(y0, x, a, b, mapping, h2s, scale, add_inputs, offset=0):
    """fp32 oracle with the shrink's scale ordering and -1/padding semantics."""
    ref = y0.float().clone()
    active = mapping >= 0
    idx = mapping.clamp(min=0)
    col = offset
    for s, h2 in enumerate(h2s):
        z = torch.einsum("th,trh->tr", x.float(), a[s][idx, 0].float()) * scale
        delta = torch.einsum("tr,tjr->tj", z, b[s][idx, 0].float())
        if add_inputs:
            ref[active, col : col + h2] += delta[active]
        else:
            ref[active, col : col + h2] = delta[active]
        col += h2
    if not add_inputs:
        ref[~active, offset : offset + sum(h2s)] = 0.0
    return ref


def _apply(y, x, a, b, mapping, h2s, *, scale=1.0, add_inputs=True, offset_start=0):
    wrapper = _make_wrapper()
    wrapper.token_lora_indices = mapping
    wrapper.add_lora_dense(
        y,
        x,
        tuple(a),
        tuple(b),
        scale,
        tuple(h2s),
        offset_start=offset_start,
        add_inputs=add_inputs,
    )
    return y


def _check(x, y0, a, b, mapping, h2s, *, scale=1.0, add_inputs=True, offset=0, y_width_extra=0, tag=""):
    y = y0.clone()
    _apply(y, x, a, b, mapping, h2s, scale=scale, add_inputs=add_inputs, offset_start=offset)
    ref = _reference(y0, x, a, b, mapping, h2s, scale, add_inputs, offset)
    err = (y.float() - ref).abs().max().item()
    assert err < REF_TOL, f"{tag}: max_err={err}"
    if y_width_extra:
        # padding beyond the slices stays bit-untouched even in overwrite mode
        pad = sum(h2s) + offset
        assert torch.equal(y[:, pad:], y0[:, pad:]), f"{tag}: padding columns modified"
    return y


# TILE_H branch boundary across the rank domain
@pytest.mark.parametrize("rank", [8, 16, 32, 64])
@pytest.mark.parametrize("h1", [4096, TILE_H_REF + 16])
@npu_only
def test_h1_rank_sweep(h1, rank):
    # fixed mixed mapping: same-slot runs, -1 interruptions, all slices live
    slots = [0, 0, 1, 1, -1, 2, 2, 3, 3, 3, -1, 0, 1, 2, 2, 3]
    x, y0, a, b, mapping = _make_case(16, h1, rank, (512, 256), slots, torch.bfloat16, seed=h1 + rank)
    _check(x, y0, a, b, mapping, (512, 256), tag=f"h1={h1} R={rank}")


# h2 sizes around the expand tile quantum (W_IN_TILE / R), incl. remainders
# and slices that straddle tile boundaries
@pytest.mark.parametrize(
    "rank,h2s",
    [
        (16, (W_IN_TILE_REF // 16,)),  # exactly 1 tile
        (16, (512 + 16,)),  # tile + tiny tail
        (16, (64, 96)),  # sub-quantum pair
        (32, (256, 256 + 16, 3 * 256 - 16, 32)),  # 4 uneven slices
        (16, (2048, 2048, 2048, 2048)),  # chunked straddle
    ],
)
@npu_only
def test_h2_quantum_paths(rank, h2s):
    slots = [1, 1, 2, -1, 3, 3, 0, 0]
    x, y0, a, b, mapping = _make_case(8, 4096, rank, h2s, slots, torch.bfloat16, seed=sum(h2s) + rank)
    _check(x, y0, a, b, mapping, h2s, tag=f"R={rank} h2={h2s}")


@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("y_width_extra", [0, 16])
@npu_only
def test_y_width_padding(add_inputs, y_width_extra):
    # nonzero extras must stay untouched; zero extras are the exact-fit case
    slots = [2, 2, -1, 1, 1, 1, -1, 2]
    h2s = (512, 256)
    x, y0, a, b, mapping = _make_case(
        8, 2048, 16, h2s, slots, torch.bfloat16, seed=y_width_extra + int(add_inputs), y_width_extra=y_width_extra
    )
    _check(
        x,
        y0,
        a,
        b,
        mapping,
        h2s,
        add_inputs=add_inputs,
        y_width_extra=y_width_extra,
        tag=f"pad+{y_width_extra} add={add_inputs}",
    )


# straddles the plausible AIV core counts so every grid mapping is hit
@pytest.mark.parametrize("batch", BATCH_SWEEP)
@npu_only
def test_batch_sweep(batch):
    h2s = (2048, 1024)
    slots = [-1 if t % 7 == 6 else (t // 2) % 4 for t in range(batch)]
    x, y0, a, b, mapping = _make_case(batch, 4096, 16, h2s, slots, torch.bfloat16, seed=batch)
    _check(x, y0, a, b, mapping, h2s, tag=f"B={batch}")


INDEX_PATTERNS = {
    "all_same": lambda b: [3] * b,
    "pairs": lambda b: [(t // 2) % 4 for t in range(b)],
    "one_long_run": lambda b: [1] * 10 + [2] * (b - 10),
    "round_robin": lambda b: [t % 8 for t in range(b)],  # adjacent never equal
    "minus_breaks_runs": lambda b: [2, 2, -1, 2, 2, 2, -1, -1, 3, 3, 3, 3, -1, 2, 2, 2][:b],
    "all_minus": lambda b: [-1] * b,
    # same slot on both sides of a -1: the run must not jump across it
    "run_around_minus": lambda b: [0] * 8 + [-1] + [0] * 7,
}


@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("pattern", sorted(INDEX_PATTERNS))
@npu_only
def test_index_patterns(pattern, add_inputs):
    batch = 16
    h2s = (512,)
    slots = INDEX_PATTERNS[pattern](batch)
    # stable seed (Python's hash() is salted per process)
    x, y0, a, b, mapping = _make_case(batch, 1024, 32, h2s, slots, torch.bfloat16, seed=sum(map(ord, pattern)) % 1000)
    y = _check(x, y0, a, b, mapping, h2s, add_inputs=add_inputs, tag=f"{pattern} add={add_inputs}")
    # explicit no-adapter row semantics (beyond the shared oracle tolerance)
    inactive = mapping < 0
    if inactive.any():
        if add_inputs:
            assert torch.equal(y[inactive], y0[inactive]), f"{pattern}: -1 rows changed"
        else:
            # overwrite zeroes exactly the slice range of -1 rows
            assert torch.equal(y[inactive, : sum(h2s)], torch.zeros_like(y[inactive, : sum(h2s)])), (
                f"{pattern}: -1 rows not zeroed in overwrite"
            )


@pytest.mark.parametrize("scale", [1.0, 0.7313])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@npu_only
def test_dtypes_and_scales(dtype, scale):
    slots = [0, 0, 1, -1, 2, 2, 2, 1, 1, 0, 3, 3, -1, 3, 2, 0]
    h2s = (512,)
    x, y0, a, b, mapping = _make_case(16, 4096, 32, h2s, slots, dtype, seed=77)
    _check(x, y0, a, b, mapping, h2s, scale=scale, tag=f"{dtype} scale={scale}")


# one batched launch must be bitwise-equal to per-token launches
@pytest.mark.parametrize("rank,h1,h2", [(8, 2048, 256), (16, 2048, 256), (64, 1024, 128)])
@npu_only
def test_same_slot_batching_bitwise(rank, h1, h2):
    batch = 8
    h2s = (h2,)
    x, y0, a, b, mapping = _make_case(batch, h1, rank, h2s, [1] * batch, torch.bfloat16, seed=rank)
    # overwrite mode keeps single-token launches independent of y history
    y_batch = _apply(y0.clone(), x, a, b, mapping, h2s, add_inputs=False)
    singles = [
        _apply(y0[t : t + 1].clone(), x[t : t + 1], a, b, mapping[t : t + 1], h2s, add_inputs=False)
        for t in range(batch)
    ]
    y_singles = torch.cat(singles, dim=0)
    assert torch.equal(y_batch, y_singles), f"batched-vs-per-token bitwise mismatch, R={rank} h1={h1}"


@npu_only
def test_determinism_two_launches():
    for h1, rank, h2s, seed in ((4096, 16, (512, 256), 3), (8192, 64, (256,), 4)):
        slots = [0, 0, 1, -1, 2, 2, 3, 3, 3, -1, 1, 1, 2, -1, 0, 0]
        x, y0, a, b, mapping = _make_case(16, h1, rank, h2s, slots, torch.bfloat16, seed=seed)
        y1 = _apply(y0.clone(), x, a, b, mapping, h2s)
        y2 = _apply(y0.clone(), x, a, b, mapping, h2s)
        assert torch.equal(y1, y2), f"non-deterministic output, R={rank} h1={h1}"


# shapes the fused kernel rejects; the bgmv fallback must stay correct
FALLBACK_CASES = {
    # more than 4 slices (only the fused kernel supports 4)
    "five_slices": dict(h1=1024, rank=16, h2s=(64, 64, 64, 64, 64), offset=0),
    # non-zero offset_start: fused kernel addresses y from column 0
    "offset_start": dict(h1=1024, rank=16, h2s=(256,), offset=32, y_width_extra=16),
}

# non-16-aligned dims: the bgmv fallback is also broken here (NaN / ragged
# tail) -- strict xfail, promote into FALLBACK_CASES if bgmv ever handles them.
LIMITATION_CASES = {
    "odd_h1": dict(h1=4104, rank=16, h2s=(512,), offset=0),
    "odd_slice": dict(h1=2048, rank=16, h2s=(100,), offset=0, y_width_extra=28),
}


def _run_fallback_case(cfg):
    case = cfg["name"]
    slots = [0, 0, 1, -1, 2, 2, -1, 3]
    h2s = cfg["h2s"]
    offset = cfg["offset"]
    y_width_extra = cfg.get("y_width_extra", 0)
    batch, h1, rank = 8, cfg["h1"], cfg["rank"]
    torch.manual_seed(sum(map(ord, case)) % 997)  # hash() is salted per process
    x = (torch.randn(batch, h1, device=DEV) * 0.3).bfloat16()
    a = [(torch.randn(8, 1, rank, h1, device=DEV) * 0.05).bfloat16() for _ in h2s]
    b = [(torch.randn(8, 1, h2, rank, device=DEV) * 0.05).bfloat16() for h2 in h2s]
    y0 = (torch.randn(batch, offset + sum(h2s) + y_width_extra, device=DEV) * 0.2).bfloat16()
    mapping = torch.tensor(slots, device=DEV, dtype=torch.long)

    y = _apply(y0.clone(), x, a, b, mapping, h2s, offset_start=offset)
    ref = _reference(y0, x, a, b, mapping, h2s, 1.0, True, offset=offset)
    err = (y.float() - ref).abs().max().item()
    assert err < REF_TOL, f"{case}: max_err={err}"
    untouched = slice(None, offset) if offset else slice(sum(h2s) + offset, None)
    assert torch.equal(y[:, untouched], y0[:, untouched]), f"{case}: out-of-slice region modified"


@pytest.mark.parametrize("case", sorted(FALLBACK_CASES))
@npu_only
def test_ineligible_falls_back_correctly(case):
    cfg = dict(FALLBACK_CASES[case])
    cfg["name"] = case
    _run_fallback_case(cfg)


@pytest.mark.xfail(
    strict=True,
    reason="bgmv fallback is numerically wrong for non-16-aligned "
    "dims (NaN / ragged tail); the fused kernel's refusal is "
    "the actual contract under test -- see LIMITATION_CASES",
)
@pytest.mark.parametrize("case", sorted(LIMITATION_CASES))
@npu_only
def test_ineligible_bgmv_limitation(case):
    cfg = dict(LIMITATION_CASES[case])
    cfg["name"] = case
    _run_fallback_case(cfg)


# Per-layer combined_idx dedup: built once per layer, shared by w13/w2,
# cleared after w2; a stale stash falls back to a correct rebuild.

W, E, R, H, INTER = 2, 4, 8, 32, 16  # loras, local experts, rank, hidden, intermediate


def _make_context(rows, seed=0, stale_idx=None):
    torch.manual_seed(seed)
    stacks_w13 = (torch.zeros(W, E, R, H), torch.zeros(W, E, 2 * INTER, R))
    stacks_w2 = (torch.zeros(W, E, R, INTER), torch.zeros(W, E, H, R))
    ctx = SimpleNamespace(
        punica_wrapper=Mock(_lora_custom_ops=True),
        adapter_enabled=torch.ones(W + 1, dtype=torch.int32),
        w13_lora_a_stacked=stacks_w13,
        w13_lora_b_stacked=(stacks_w13[1],),
        w2_lora_a_stacked=stacks_w2,
        w2_lora_b_stacked=(stacks_w2[1],),
        fully_sharded=False,
        top_k=2,
    )
    if stale_idx is not None:
        ctx.combined_lora_idx_allgather = stale_idx
    return ctx


def _routing(rows):
    mapping = torch.randint(-1, W, (rows,), dtype=torch.long)
    experts = torch.randint(0, E, (rows,), dtype=torch.long)
    return experts, mapping


def test_w13_and_w2_share_one_combined_idx():
    rows = 12
    ctx = _make_context(rows)
    routing = _routing(rows)
    captured = []

    def record(y, x, **kw):
        captured.append(kw.get("combined_idx"))

    ctx.punica_wrapper.add_lora_fused_moe.side_effect = record
    with patch.object(
        punica_mod, "build_combined_lora_idx_allgather", wraps=punica_mod.build_combined_lora_idx_allgather
    ) as b:
        moe_lora_apply_w13(
            ctx, gate_up_out=torch.empty(rows, 2 * INTER), hidden_states=torch.empty(rows, H), lora_routing=routing
        )
        moe_lora_apply_w2(ctx, down_out=torch.empty(rows, H), silu_out=torch.empty(rows, INTER), lora_routing=routing)
        assert b.call_count == 1, "combined_idx must be built exactly once per layer"

    assert captured[0] is not None and captured[1] is not None
    assert captured[0] is captured[1], "w13 and w2 must receive the same tensor object"
    # expected content matches the historical formula
    experts, mapping = routing
    safe = mapping.clamp(min=0)
    enabled = (mapping >= 0) & ctx.adapter_enabled[safe].bool()
    ref = torch.where(enabled, safe * E + experts, torch.full_like(mapping, -1))
    assert torch.equal(captured[0], ref)
    # cleared after w2
    assert not hasattr(ctx, "combined_lora_idx_allgather")


def test_stale_stash_falls_back_to_rebuild():
    rows = 10
    ctx = _make_context(rows, stale_idx=torch.full((rows + 7,), -1, dtype=torch.long))
    routing = _routing(rows)
    captured = []

    def record(y, x, **kw):
        captured.append(kw.get("combined_idx"))

    ctx.punica_wrapper.add_lora_fused_moe.side_effect = record
    # w13 not called: stale stash must not be consumed
    moe_lora_apply_w2(ctx, down_out=torch.empty(rows, H), silu_out=torch.empty(rows, INTER), lora_routing=routing)
    assert captured[0] is None, "shape-mismatched stash must not reach w2 (None -> punica rebuilds)"
    ctx.punica_wrapper.add_lora_fused_moe.assert_called_once()


def test_empty_rank_guards_consistent():
    ctx = _make_context(0)
    routing = (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    moe_lora_apply_w13(
        ctx, gate_up_out=torch.empty(0, 2 * INTER), hidden_states=torch.empty(0, H), lora_routing=routing
    )
    assert not hasattr(ctx, "combined_lora_idx_allgather"), "early-return must not set the stash"
    moe_lora_apply_w2(ctx, down_out=torch.empty(0, H), silu_out=torch.empty(0, INTER), lora_routing=routing)
    ctx.punica_wrapper.add_lora_fused_moe.assert_not_called()


def test_reset_clears_combined_field():
    ctx = SimpleNamespace(combined_lora_idx_allgather=torch.zeros(3), split_lora_indices=torch.zeros(3))
    reset_lora_indices(ctx)
    assert not hasattr(ctx, "combined_lora_idx_allgather")
    assert not hasattr(ctx, "split_lora_indices")


@pytest.mark.parametrize(
    "tokens,pad_lora,disable_slot,all_inactive",
    [
        (8, False, -1, False),
        (48, False, 1, False),  # one adapter disabled
        (5, True, -1, False),  # lora_indices shorter than tokens -> -1 pad
        (12, False, -1, True),  # no active pairs at all
    ],
)
@npu_only
def test_combined_idx_kernel_matches_torch_chain(tokens, pad_lora, disable_slot, all_inactive):
    """The kernel path must be bitwise-identical to the torch reference chain."""
    from vllm_ascend.lora.fused_moe import (
        _build_combined_lora_idx_allgather,
        _build_combined_lora_idx_allgather_torch,
    )

    torch.manual_seed(tokens * 7 + disable_slot)
    top_k, num_local, max_loras = 6, 32, 3
    num_pairs = tokens * top_k
    topk = torch.randint(0, num_local, (tokens, top_k), device=DEV, dtype=torch.int32)
    if all_inactive:
        dest = torch.full((tokens, top_k), -1, dtype=torch.int32, device=DEV)
        n_active = 0
    else:
        active = torch.rand(tokens, top_k, device=DEV) < 0.125
        n_active = int(active.sum())
        dest = torch.full((tokens, top_k), -1, dtype=torch.int32, device=DEV)
        dest.view(-1)[active.view(-1)] = torch.arange(n_active, dtype=torch.int32, device=DEV)

    lora_len = tokens - 3 if pad_lora else tokens + 128
    lora = torch.randint(-1, max_loras, (lora_len,), device=DEV, dtype=torch.long)
    adapter_enabled = torch.ones(max_loras + 1, device=DEV, dtype=torch.int32)
    if disable_slot >= 0:
        adapter_enabled[disable_slot] = 0

    def make_ctx():
        return SimpleNamespace(
            top_k=top_k,
            punica_wrapper=SimpleNamespace(token_lora_indices=lora, _lora_custom_ops=True),
            split_lora_indices=None,
            use_ep=False,
            local_num_experts=num_local,
            adapter_enabled=adapter_enabled,
            w13_lora_a_stacked=[torch.empty(max_loras, num_local)],
        )

    ref = _build_combined_lora_idx_allgather_torch(make_ctx(), dest, topk)
    got = _build_combined_lora_idx_allgather(make_ctx(), dest, topk)
    assert got.dtype == torch.long and got.shape == (num_pairs,)
    assert torch.equal(ref, got), (
        f"mismatch at tokens={tokens} active={n_active}: {(ref != got).sum().item()} rows differ"
    )


@pytest.mark.parametrize("rows", [8, 64])
@npu_only
def test_numeric_pair_matches_reference(rows):
    """End-to-end w13+w2 through the shared index on NPU vs einsum."""
    from vllm_ascend.lora.punica_npu import PunicaWrapperNPU

    torch.manual_seed(rows)
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._no_lora_cpu = torch.tensor(False, dtype=torch.bool)
    wrapper._lora_custom_ops = True
    from vllm_ascend.lora.lora_ops import bgmv_expand_slice, bgmv_shrink

    wrapper.bgmv_shrink = bgmv_shrink
    wrapper.bgmv_expand_slice = bgmv_expand_slice

    x = (torch.randn(rows, H, device=DEV) * 0.3).bfloat16()
    silu = (torch.randn(rows, INTER, device=DEV) * 0.3).bfloat16()
    # per-slice stacks, mirroring the production packed layout
    a13 = [(torch.randn(W, E, R, H, device=DEV) * 0.05).bfloat16() for _ in range(2)]
    b13 = [(torch.randn(W, E, INTER, R, device=DEV) * 0.05).bfloat16() for _ in range(2)]
    a2 = [(torch.randn(W, E, R, INTER, device=DEV) * 0.05).bfloat16()]
    b2 = [(torch.randn(W, E, H, R, device=DEV) * 0.05).bfloat16()]
    mapping = torch.randint(-1, W, (rows,), device=DEV, dtype=torch.long)
    experts = torch.randint(0, E, (rows,), device=DEV, dtype=torch.long)

    ctx = SimpleNamespace(
        punica_wrapper=wrapper,
        adapter_enabled=torch.ones(W + 1, device=DEV, dtype=torch.int32),
        w13_lora_a_stacked=tuple(a13),
        w13_lora_b_stacked=tuple(b13),
        w2_lora_a_stacked=tuple(a2),
        w2_lora_b_stacked=tuple(b2),
        fully_sharded=False,
        top_k=2,
    )
    y13 = torch.zeros(rows, 2 * INTER, device=DEV, dtype=torch.bfloat16)
    y2 = torch.zeros(rows, H, device=DEV, dtype=torch.bfloat16)
    routing = (experts, mapping)
    combined = punica_mod.build_combined_lora_idx_allgather(mapping, experts, ctx.adapter_enabled, E)

    moe_lora_apply_w13(ctx, gate_up_out=y13, hidden_states=x, lora_routing=routing, group_list=combined)
    moe_lora_apply_w2(ctx, down_out=y2, silu_out=silu, lora_routing=routing, group_list=combined)
    assert not hasattr(ctx, "combined_lora_idx_allgather")

    active = mapping >= 0
    idx, eids = mapping.clamp(min=0), experts
    ref13 = torch.zeros(rows, 2 * INTER, device=DEV, dtype=torch.float32)
    ref2 = torch.zeros(rows, H, device=DEV, dtype=torch.float32)
    for s, out in ((0, slice(0, INTER)), (1, slice(INTER, None))):
        z = torch.einsum("th,trh->tr", x.float(), a13[s][idx, eids].float())
        d = torch.einsum("tr,tjr->tj", z, b13[s][idx, eids].float())
        ref13[active, out] += d[active]
    z2 = torch.einsum("th,trh->tr", silu.float(), a2[0][idx, eids].float())
    d2 = torch.einsum("tr,tjr->tj", z2, b2[0][idx, eids].float())
    ref2[active] += d2[active]

    assert (y13.float() - ref13).abs().max().item() < 3e-2
    assert (y2.float() - ref2).abs().max().item() < 3e-2
