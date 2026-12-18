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

import gc
import unittest.mock as um
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.lora.ops import torch_ops

from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora import lora_ops, triton_ops
from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU, build_combined_lora_idx_allgather
from vllm_ascend.utils import AscendDeviceType

DEV = "npu:0"
npu_only = pytest.mark.skipif(
    not hasattr(torch, "npu")
    or torch.npu.is_available() is not True
    or not hasattr(torch.ops._C_ascend, "set_lora_gmm_work_threshold"),
    reason="requires the A2 native LoRA operators and an NPU",
)


def _make_wrapper(
    *,
    is_prefill=False,
    no_lora=False,
    use_torch_ops=False,
    capturing=False,
    custom_ops=True,
    device_type=AscendDeviceType.A2,
) -> PunicaWrapperNPU:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = no_lora
    wrapper._use_torch_ops = use_torch_ops or device_type == AscendDeviceType._310P
    wrapper._single_lora_slot = False
    wrapper._single_lora_mask = None
    wrapper._in_graph_mode = Mock(return_value=capturing)
    wrapper.bgmv_shrink = Mock()
    wrapper.bgmv_expand = Mock()
    wrapper.bgmv_expand_slice = Mock()
    wrapper.sgmv_shrink = Mock()
    wrapper.sgmv_expand = Mock()
    wrapper.sgmv_expand_slice = Mock()
    wrapper._lora_custom_ops = custom_ops
    wrapper._wrapper_id = next(_LORA_WRAPPER_IDS)
    _LORA_WRAPPERS[wrapper._wrapper_id] = wrapper
    # CPU no_lora flag consumed by the opaque LoRA ops. The gmm work
    # threshold and fast-kernel flag are process-wide C++ globals; tests
    # that care which dispatch branch runs set them directly.
    wrapper._no_lora_cpu = torch.tensor(no_lora, dtype=torch.bool)
    # The fields below feed the read-only prefill_metadata property.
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
    ("device_type", "max_lora_rank", "backend"),
    [
        (AscendDeviceType._310P, 8, lora_ops),
        (AscendDeviceType.A2, 128, torch_ops),
        (AscendDeviceType.A2, 256, torch_ops),
        (AscendDeviceType.A2, 16, lora_ops),
        (AscendDeviceType.A3, 8, triton_ops),
        (AscendDeviceType.A3, 128, triton_ops),
        (AscendDeviceType.A3, 256, triton_ops),
        (AscendDeviceType.A5, 8, triton_ops),
    ],
)
@pytest.mark.parametrize(
    ("is_prefill", "capturing", "capture_safe_route", "native_route"),
    [
        (False, False, "decode", "decode"),
        (False, True, "decode", "decode"),
        (True, False, "prefill", "prefill"),
        (True, True, "decode", "prefill"),
    ],
)
def test_punica_init_selects_backend_and_capture_dispatch(
    device_type, max_lora_rank, backend, is_prefill, capturing, capture_safe_route, native_route
) -> None:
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
    assert wrapper.bgmv_shrink is backend.bgmv_shrink
    assert wrapper.bgmv_expand_slice is backend.bgmv_expand_slice
    assert wrapper.sgmv_shrink is backend.sgmv_shrink
    assert wrapper.sgmv_expand_slice is backend.sgmv_expand_slice
    wrapper.is_prefill = is_prefill
    expected_route = native_route if backend is lora_ops else capture_safe_route
    with (
        patch.object(wrapper, "_in_graph_mode", return_value=capturing),
        patch("vllm_ascend.lora.punica_npu._lora_is_capturing", return_value=capturing),
        patch.object(wrapper, "_shrink_prefill") as prefill,
        patch.object(wrapper, "_shrink_decode") as decode,
    ):
        wrapper._apply_shrink(torch.zeros(2, 8), torch.ones(2, 4), torch.ones(2, 8, 4), 1.0)
    routes = {"prefill": prefill, "decode": decode}
    routes[expected_route].assert_called_once()
    routes["decode" if expected_route == "prefill" else "prefill"].assert_not_called()


@pytest.mark.parametrize("device_type", [AscendDeviceType.A3, AscendDeviceType.A5])
def test_lora_without_native_schemas(device_type):
    with (
        patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=device_type),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
        patch.object(triton_ops, "HAS_TRITON", False),
    ):
        wrapper = PunicaWrapperNPU(4, 4, torch.device("cpu"))
        assert not wrapper._lora_custom_ops
        assert wrapper._use_triton_lora
        wrapper._sampler_indices[:3].copy_(torch.tensor([1, -1, 0]))
        x = torch.ones(3, 16, dtype=torch.bfloat16)
        a = torch.ones(2, 1, 8, 16, dtype=torch.bfloat16)
        b = torch.ones(2, 1, 2, 8, dtype=torch.bfloat16)
        b[1].mul_(2)
        # Keep the base logits in FP32, even for a padded vocabulary.
        logits = torch.full((3, 9), 0.0001)
        expected = logits.clone()
        expected[0, :2] += 128
        expected[2, :2] += 64
        wrapper.add_lora_logits(logits, x, a, b, 0.5)
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)

        # Keep the captured routing view while segments merge and rows retire.
        def host_copy(values, dtype, device, **kwargs):
            return torch.tensor(values, dtype=dtype, device=device)

        with patch("vllm.lora.punica_wrapper.utils.async_tensor_h2d", side_effect=host_copy):
            for route in ([0, 1, 0, 1], [1, 1, 1, 1], [0, -1], [0, 1, 1]):
                mapping = SimpleNamespace(
                    is_prefill=True, index_mapping=[s + 1 for s in route], prompt_mapping=[s + 1 for s in route]
                )
                wrapper.update_metadata(mapping, [1, 2], 2, 10)
                for compiling, capturing in ((False, False), (True, False), (False, True)):
                    with (
                        patch.object(torch.compiler, "is_compiling", return_value=compiling),
                        patch("vllm_ascend.lora.punica_npu._lora_is_capturing", return_value=capturing),
                    ):
                        assert wrapper._use_sgmv() == (not compiling and not capturing)
                        buf = torch.zeros(4, 8)
                        out = torch.full((4, 5), -7.0)
                        wrapper._apply_shrink(buf, torch.ones(4, 16), a, 0.5)
                        wrapper._apply_expand(out, buf, b, 1, 2, False)
                    expected = torch.full_like(out, -7.0)
                    for row, slot in enumerate(route):
                        if slot >= 0:
                            expected[row, 1:3] = 64 * (slot + 1)
                    torch.testing.assert_close(out, expected)
                    # Exercise the complete linear path, including the second
                    # slice and overwrite semantics when Triton is unavailable.
                    linear = torch.full((4, 4), -7.0)
                    wrapper.add_lora_linear(linear, torch.ones(4, 16), (a, a), (b, b), 0.5, (2, 2), add_inputs=False)
                    torch.testing.assert_close(linear, expected[:, 1:3].repeat(1, 2))
                    assert wrapper._sampler_indices[len(route) :].eq(-1).all()


@pytest.mark.parametrize("input_dtype,padding", [(torch.bfloat16, 0), (torch.float16, 3)])
def test_single_slot_linear_mixed_input_or_padding(input_dtype, padding):
    config = SimpleNamespace(max_lora_rank=8, max_loras=1, fully_sharded_loras=False, lora_dtype=torch.float16)
    with (
        patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch.object(lora_ops, "HAS_TRITON", True),
    ):
        wrapper = PunicaWrapperNPU(2, 2, torch.device("cpu"), lora_config=config)
        # A shorter decode reuses a padded graph with one retired slot.
        with patch("vllm.lora.punica_wrapper.utils.async_tensor_h2d", side_effect=torch.tensor):
            for route in ([1, 1], [1]):
                mapping = SimpleNamespace(is_prefill=False, index_mapping=route, prompt_mapping=route)
                wrapper.update_metadata(mapping, [1], 1, 10)
        assert wrapper._token_lora_indices.tolist() == [0, -1]
        assert wrapper._sampler_indices.tolist() == [0, -1]
        assert wrapper._single_lora_mask.flatten().tolist() == [1.0, 0.0]
        a = torch.ones(1, 1, 8, 16, dtype=torch.float16)
        b = torch.ones(1, 1, 8, 8, dtype=torch.float16)
        y = torch.full((2, 8 + padding), -1.0, dtype=torch.float16)
        expected = y.clone()
        expected[0, :8] += 64
        wrapper.add_lora_linear(y, torch.ones(2, 16, dtype=input_dtype), (a,), (b,), 0.5, (8,))
        torch.testing.assert_close(y, expected, atol=0, rtol=0)


def test_linear_warmup_skips_repeated_layer_shapes():
    seen: set[tuple] = set()
    x = torch.empty(16, 128, dtype=torch.bfloat16)
    y = x.new_empty(16, 256)
    expand, shrink = Mock(), Mock()
    expand.try_bgmv_linear.return_value = True

    def warm_layer():
        a = x.new_empty(2, 1, 8, 128)
        b = x.new_empty(2, 1, 256, 8)
        triton_ops.warmup_linear(seen, x, y, (a,), (b,), (256,), 1.0, True, 16)

    with (
        patch.object(triton_ops, "lora_expand", expand, create=True),
        patch.object(triton_ops, "lora_shrink", shrink, create=True),
    ):
        warm_layer()
        launches = (expand.try_bgmv_linear, shrink.try_lora_shrink, expand.try_lora_expand)
        counts = [op.call_count for op in launches]
        assert all(counts)
        warm_layer()
        assert [op.call_count for op in launches] == counts


def test_punica_init_allocates_single_lora_mask_on_310p() -> None:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType._310P),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType._310P,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=32,
                max_loras=1,
                fully_sharded_loras=False,
                lora_dtype=torch.float16,
            ),
        )
    # The Triton/matmul fast path stays A2/A3-only, but the mask must exist so
    # the shape fallback works when a direct kernel rejects rank > slice size.
    assert wrapper._single_lora_slot is False
    assert wrapper._single_lora_mask is not None


def test_lora_linear_falls_back_to_matmul_when_rank_exceeds_slice() -> None:
    wrapper = _make_wrapper()
    wrapper._single_lora_slot = False
    wrapper._single_lora_mask = torch.ones(4, 1, dtype=torch.float16)
    wrapper._lora_linear_kernel = Mock()
    wrapper._lora_linear_matmul = Mock()
    wrapper._wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wrapper._wrapper_id] = wrapper

    y = torch.zeros(2, 32, dtype=torch.float16)
    x = torch.ones(2, 8, dtype=torch.float16)
    a = [torch.zeros(1, 1, 32, 8, dtype=torch.float16) for _ in range(2)]
    b = [torch.zeros(1, 1, 16, 32, dtype=torch.float16) for _ in range(2)]
    packed_a = torch.zeros(1, 1, 32, 8, dtype=torch.float16)
    packed_b = torch.zeros(1, 1, 32, 32, dtype=torch.float16)

    lora_ops.lora_linear(wrapper._wrapper_id, y, x, a, b, 1.0, [16, 16], packed_a, packed_b, True)

    wrapper._lora_linear_kernel.assert_not_called()
    wrapper._lora_linear_matmul.assert_called_once()


def test_prefill_calls_sgmv_when_lora_active() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_called_once()
    wrapper.sgmv_expand_slice.assert_called_once()


def test_delta_scratch_reuses_capacity_and_clears_previous_adapter_values() -> None:
    wrapper = _make_wrapper()
    wrapper._max_num_batched_tokens = 8
    wrapper._lora_delta_buffers = {}
    device = torch.device("cpu")
    first = wrapper.get_lora_delta_buffer(3, 4, torch.bfloat16, device)
    first.fill_(7)
    for tokens in (1, 8, 0, 3):
        delta = wrapper.get_lora_delta_buffer(tokens, 4, torch.bfloat16, device)
        assert delta.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
        assert delta.shape == (tokens, 4)
        assert torch.count_nonzero(delta) == 0
        delta.fill_(9)


def test_delta_scratch_keeps_widths_and_dtypes_independent() -> None:
    wrapper = _make_wrapper()
    wrapper._max_num_batched_tokens = 8
    wrapper._lora_delta_buffers = {}
    device = torch.device("cpu")
    first = wrapper.get_lora_delta_buffer(3, 4, torch.bfloat16, device)
    first.fill_(7)
    for width, dtype in ((8, torch.bfloat16), (4, torch.float16)):
        delta = wrapper.get_lora_delta_buffer(3, width, dtype, device)
        assert delta.dtype == dtype and delta.shape == (3, width)
        assert torch.count_nonzero(delta) == 0
        delta.fill_(9)
        torch.testing.assert_close(first, torch.full_like(first, 7))


def test_delta_scratch_grows_for_larger_padded_batches() -> None:
    wrapper = _make_wrapper()
    wrapper._max_num_batched_tokens = 8
    wrapper._lora_delta_buffers = {}
    device = torch.device("cpu")
    first = wrapper.get_lora_delta_buffer(8, 4, torch.bfloat16, device)
    first.fill_(7)
    grown = wrapper.get_lora_delta_buffer(16, 4, torch.bfloat16, device)
    assert grown.shape == (16, 4)
    assert torch.count_nonzero(grown) == 0
    torch.testing.assert_close(first, torch.full_like(first, 7))
    grown.fill_(9)
    reused = wrapper.get_lora_delta_buffer(8, 4, torch.bfloat16, device)
    assert reused.data_ptr() == grown.data_ptr()
    assert torch.count_nonzero(reused) == 0


def test_prefill_shrink_and_expand_skip_when_no_lora() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=True)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()


def test_decode_always_invokes_bgmv() -> None:
    wrapper = _make_wrapper(is_prefill=False, no_lora=True)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 0.5)
    wrapper._apply_expand(y, x, weights, 2, 4, False)
    wrapper.bgmv_shrink.assert_called_once()
    wrapper.bgmv_expand_slice.assert_called_once()
    assert torch.equal(wrapper.bgmv_shrink.call_args.args[3], torch.tensor([0, 1]))


def test_torch_prefill_falls_back_to_bgmv_during_graph_capture() -> None:
    wrapper = _make_wrapper(is_prefill=True, use_torch_ops=True, capturing=True)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()
    wrapper.bgmv_shrink.assert_called_once()
    wrapper.bgmv_expand_slice.assert_called_once()
    assert torch.equal(wrapper.bgmv_shrink.call_args.args[3], torch.tensor([0, 1]))


def test_torch_prefill_keeps_sgmv_when_eager() -> None:
    wrapper = _make_wrapper(is_prefill=True, use_torch_ops=True, capturing=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_called_once()
    wrapper.sgmv_expand_slice.assert_called_once()
    wrapper.bgmv_shrink.assert_not_called()
    wrapper.bgmv_expand_slice.assert_not_called()


def test_torch_lora_embedding_falls_back_to_bgmv_during_graph_capture() -> None:
    wrapper = _make_wrapper(is_prefill=True, use_torch_ops=True, capturing=True)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_not_called()
    wrapper.bgmv_expand.assert_called_once()


def test_in_graph_mode_reflects_stream_capture_state() -> None:
    wrapper = _make_wrapper()
    with patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), create=True):
        assert PunicaWrapperNPU._in_graph_mode(wrapper) is True
    with patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True):
        assert PunicaWrapperNPU._in_graph_mode(wrapper) is False


def test_in_graph_mode_returns_false_when_stream_query_unavailable() -> None:
    wrapper = _make_wrapper()
    broken_query = Mock(side_effect=RuntimeError("stream query unsupported"))
    with patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=broken_query), create=True):
        assert PunicaWrapperNPU._in_graph_mode(wrapper) is False


def test_add_shrink_and_expand_walk_slices_with_offsets() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    wrapper._apply_shrink = Mock()
    wrapper._apply_expand = Mock()
    x = torch.ones(2, 8)
    y = torch.zeros(2, 12)
    a = (torch.ones(1, 4, 8), torch.ones(1, 4, 8))
    b = (torch.ones(1, 4, 4), torch.ones(1, 8, 4))
    wrapper.add_shrink((torch.zeros(2, 4), torch.zeros(2, 4)), x, a, 0.25)
    wrapper.add_expand(y, (torch.ones(2, 4), torch.ones(2, 4)), b, (4, 8), offset_start=0)
    assert wrapper._apply_shrink.call_count == 2
    assert wrapper._apply_expand.call_args_list[0].args[3] == 0
    assert wrapper._apply_expand.call_args_list[1].args[3] == 4
    assert wrapper._apply_expand.call_args_list[1].args[4] == 8


def test_add_lora_embedding_casts_input_to_fp32() -> None:
    wrapper = _make_wrapper(is_prefill=True)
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


def test_lora_linear_kernel_allocates_fp32_buffer_when_missing() -> None:
    wrapper = _make_wrapper(custom_ops=False)
    wrapper._lora_shrink_buffers = {}
    wrapper._max_num_batched_tokens = 8
    wrapper.add_shrink = Mock()
    wrapper.add_expand = Mock()
    x = torch.ones(3, 8, dtype=torch.bfloat16)
    y = torch.zeros(3, 16, dtype=torch.bfloat16)
    a = (torch.ones(2, 1, 4, 8, dtype=torch.bfloat16),)
    b = (torch.ones(2, 1, 16, 4, dtype=torch.bfloat16),)
    wrapper._lora_linear_kernel(y, x, a, b, 1.0, (16,))
    buffer = wrapper.add_shrink.call_args.args[0]
    assert len(buffer) == 1
    assert buffer[0].shape == (3, 4)
    assert buffer[0].dtype == torch.float32
    wrapper.add_expand.assert_called_once()


def test_add_lora_fused_moe_builds_graph_safe_combined_index() -> None:
    wrapper = _make_wrapper(custom_ops=False)
    max_loras, num_experts, rank, in_f, out_f = 2, 4, 8, 16, 32
    a = torch.ones(max_loras, num_experts, rank, in_f)
    b = torch.ones(max_loras, num_experts, out_f, rank)
    x = torch.ones(3, in_f)
    y = torch.zeros(3, out_f)
    mapping = torch.tensor([0, -1, 1])
    expert_ids = torch.tensor([1, 2, 3])
    adapter_enabled = torch.tensor([1, 1])
    wrapper.add_lora_fused_moe(
        y,
        x,
        (a,),
        (b,),
        expert_ids=expert_ids,
        adapter_enabled=adapter_enabled,
        token_lora_mapping=mapping,
        offset=5,
    )
    combined = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(combined, torch.tensor([1, -1, 7]))
    assert wrapper.bgmv_expand_slice.call_args.args[4:6] == (5, 32)
    assert wrapper.bgmv_expand_slice.call_args.kwargs["add_inputs"] is True


@pytest.mark.parametrize("experts_a,experts_b", [(1, 2), (2, 1)])
def test_moe_lora_shared_factor_uses_adapter_slot(experts_a, experts_b):
    wrapper = _make_wrapper()
    wrapper.bgmv_shrink = triton_ops.bgmv_shrink
    wrapper.bgmv_expand_slice = triton_ops.bgmv_expand_slice
    # Distinct values for each flattened slot expose cross-adapter reads.
    a = torch.arange(1, 2 * experts_a + 1).float().view(2, experts_a, 1, 1).expand(-1, -1, 8, 16).contiguous()
    b = torch.arange(1, 2 * experts_b + 1).float().view(2, experts_b, 1, 1).expand(-1, -1, 2, 8).contiguous()
    y = torch.ones(5, 2)
    wrapper.add_lora_fused_moe(
        y,
        torch.ones(5, 16),
        (a,),
        (b,),
        expert_ids=torch.tensor([0, 1, 0, 1, 1]),
        adapter_enabled=torch.tensor([1, 1]),
        token_lora_mapping=torch.tensor([0, 0, 1, 1, -1]),
    )
    expected = 1 + 128 * torch.tensor([1.0, 2.0, 6.0, 8.0, 0.0])
    torch.testing.assert_close(y, expected[:, None].expand_as(y))


def test_add_lora_fused_moe_masks_disabled_adapter_rows() -> None:
    wrapper = _make_wrapper(custom_ops=False)
    a = torch.ones(2, 4, 2, 8)
    b = torch.ones(2, 4, 8, 2)
    wrapper.add_lora_fused_moe(
        torch.zeros(2, 8),
        torch.ones(2, 8),
        (a,),
        (b,),
        expert_ids=torch.tensor([1, 2]),
        adapter_enabled=torch.tensor([0, 1]),
        token_lora_mapping=torch.tensor([0, 1]),
    )
    combined = wrapper.bgmv_shrink.call_args.args[3]
    assert torch.equal(combined, torch.tensor([-1, 6]))


def test_add_lora_logits_uses_sampler_indices() -> None:
    wrapper = _make_wrapper()
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    a = torch.ones(3, 4, 4)
    b = torch.ones(3, 8, 4)
    wrapper.add_lora_logits(y, x, a, b, 0.5)
    assert torch.equal(wrapper.bgmv_shrink.call_args.args[3], torch.tensor([1, 0]))
    wrapper.bgmv_expand.assert_called_once()


def test_punica_wrapper_is_collected_from_global_registry() -> None:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType.A2,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=16,
                max_loras=1,
                fully_sharded_loras=False,
                lora_dtype=torch.bfloat16,
            ),
        )

    wrapper_id = wrapper._wrapper_id
    wrapper_ref = weakref.ref(wrapper)
    assert lora_ops._LORA_WRAPPERS.get(wrapper_id) is wrapper

    del wrapper
    gc.collect()

    assert wrapper_ref() is None
    assert wrapper_id not in lora_ops._LORA_WRAPPERS


def test_lora_linear_raises_runtime_error_for_collected_wrapper() -> None:
    y = torch.zeros(2, 4, dtype=torch.bfloat16)
    x = torch.zeros(2, 4, dtype=torch.bfloat16)
    a = [torch.zeros(1, 1, 2, 4, dtype=torch.bfloat16)]
    b = [torch.zeros(1, 1, 4, 2, dtype=torch.bfloat16)]
    with pytest.raises(RuntimeError, match="no longer registered"):
        lora_ops.lora_linear(-1, y, x, a, b, 1.0, [4], None, None, True)


def test_lora_linear_raises_runtime_error_for_stale_wrapper_id() -> None:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType.A2,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(
                max_lora_rank=16,
                max_loras=1,
                fully_sharded_loras=False,
                lora_dtype=torch.bfloat16,
            ),
        )

    wrapper_id = wrapper._wrapper_id
    wrapper_ref = weakref.ref(wrapper)
    assert lora_ops._LORA_WRAPPERS.get(wrapper_id) is wrapper

    del wrapper
    gc.collect()

    assert wrapper_ref() is None
    assert wrapper_id not in lora_ops._LORA_WRAPPERS

    y = torch.zeros(2, 4, dtype=torch.bfloat16)
    x = torch.zeros(2, 4, dtype=torch.bfloat16)
    a = [torch.zeros(1, 1, 2, 4, dtype=torch.bfloat16)]
    b = [torch.zeros(1, 1, 4, 2, dtype=torch.bfloat16)]
    with pytest.raises(RuntimeError, match=rf"wrapper id {wrapper_id} is no longer registered"):
        lora_ops.lora_linear(wrapper_id, y, x, a, b, 1.0, [4], None, None, True)


def test_add_lora_embedding_skips_when_no_lora() -> None:
    wrapper = _make_wrapper(is_prefill=True, no_lora=True)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8, dtype=torch.float16), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_not_called()
    wrapper.bgmv_expand.assert_not_called()


def test_add_lora_dense_calls_dense_ops_once() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 12)
    x = torch.ones(2, 8)
    a = (torch.ones(1, 4, 8), torch.ones(1, 4, 8))
    b = (torch.ones(1, 4, 4), torch.ones(1, 8, 4))
    with (
        patch("torch.ops._C_ascend.add_lora_dense_shrink", create=True) as shrink,
        patch("torch.ops._C_ascend.add_lora_dense_expand", create=True) as expand,
    ):
        wrapper.add_lora_dense(y, x, a, b, 0.25, (4, 8))
    shrink.assert_called_once()
    expand.assert_called_once()
    # add_lora_dense_shrink(buf, x, lora_a, lora_indices, seq_len, token_lora_indices, scale, no_lora)
    assert shrink.call_args.args[0].shape == (2, 2, 4)
    assert shrink.call_args.args[0].dtype == torch.float32
    assert shrink.call_args.args[6] == 0.25
    # add_lora_dense_expand(y, buf, lora_b, lora_indices, seq_len,
    # token_lora_indices, slices, offset, add_inputs, no_lora)
    assert expand.call_args.args[6] == [4, 8]
    assert expand.call_args.args[7] == 0


def test_add_lora_linear_calls_shrink_and_expand() -> None:
    wrapper = _make_wrapper(is_prefill=False)
    y = torch.zeros(2, 8, dtype=torch.bfloat16)
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    a = (torch.ones(1, 1, 4, 8, dtype=torch.bfloat16),)
    b = (torch.ones(1, 1, 8, 4, dtype=torch.bfloat16),)
    with (
        patch("torch.ops._C_ascend.add_lora_dense_shrink", create=True) as shrink,
        patch("torch.ops._C_ascend.add_lora_dense_expand", create=True) as expand,
    ):
        wrapper.add_lora_linear(y, x, a, b, 0.5, (8,))
    shrink.assert_called_once()
    expand.assert_called_once()


def test_add_lora_linear_allocates_fp32_buffer_via_add_lora_dense() -> None:
    """add_lora_dense hands add_lora_dense_shrink an fp32 buffer of
    [n_slices, T, rank]."""
    wrapper = _make_wrapper()
    x = torch.ones(3, 8, dtype=torch.bfloat16)
    y = torch.zeros(3, 16, dtype=torch.bfloat16)
    a = (torch.ones(2, 1, 4, 8, dtype=torch.bfloat16),)
    b = (torch.ones(2, 1, 16, 4, dtype=torch.bfloat16),)
    with (
        patch("torch.ops._C_ascend.add_lora_dense_shrink", create=True) as shrink,
        patch("torch.ops._C_ascend.add_lora_dense_expand", create=True),
    ):
        wrapper.add_lora_linear(y, x, a, b, 1.0, (16,))
    buffer = shrink.call_args.args[0]
    assert buffer.shape == (1, 3, 4)
    assert buffer.dtype == torch.float32


def test_add_lora_fused_moe_requires_group_list() -> None:
    """group_list is mandatory: pass the real per-expert grouping, or
    combined_idx again once the gmm cutoff is confirmed unreachable."""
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
    a = torch.ones(2, 4, 2, 8)
    b = torch.ones(2, 4, 8, 2)
    combined_idx = build_combined_lora_idx_allgather(
        torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([1, 1]), 4
    )
    with (
        patch(
            "torch.ops._C_ascend.add_lora_moe_shrink",
            return_value=([torch.zeros(1, 2, 2)], False),
            create=True,
        ) as shrink,
        patch("torch.ops._C_ascend.add_lora_moe_expand", create=True) as expand,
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
    wrapper._lora_custom_ops = True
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
    r = a.shape[2]
    z = torch.einsum("th,trh->tr", x.float(), a[slots.clamp(min=0), experts].float())
    if out_width_layout == "flat":
        out = torch.zeros(T, L * r, dtype=torch.float32, device=DEV)
        for slot_id in range(L):
            m = slots == slot_id
            out[m, slot_id * r : (slot_id + 1) * r] = z[m]
        return out
    out = torch.zeros(1, T, r, dtype=torch.float32, device=DEV)
    out[0, slots >= 0] = z[slots >= 0]
    return out


def _expand_ref(y, shrink, b, slots, experts, slice_out, offset):
    """shrink is in the flat [T, L*R] layout; slice the slot block per row."""
    ref = y.float().clone()
    active = slots >= 0
    idx, eids = slots.clamp(min=0), experts
    zs = torch.zeros(shrink.shape[0], R, dtype=torch.float32, device=DEV)
    for slot_id in range(L):
        m = slots == slot_id
        zs[m] = shrink[m, slot_id * R : (slot_id + 1) * R]
    d = torch.einsum("tr,tjr->tj", zs, b[0][idx, eids].float())
    ref[active, offset : offset + slice_out[0]] += d[active]
    return ref


@pytest.mark.parametrize("gmm", [True, False])
@pytest.mark.parametrize("narrow", [False, True])
@npu_only
def test_w13_two_op(gmm: bool, narrow: bool) -> None:
    """w13-style fully-sharded apply: rank-sharded lora_a -> all_gather.

    The narrow case (R=16, TP=8 -> R_LOC=2) is the production shape for
    max_lora_rank 16 on the decode dispatch.
    """
    r_full, r_loc = (16, R2_LOC) if narrow else (R, R_LOC)
    torch.manual_seed(7)
    T = 48
    slots, experts, combined, group_list = _routing(T, 11)

    a_shards = [[(torch.randn(L, E, r_loc, H, device=DEV) * 0.05).bfloat16() for _ in range(TP)] for _ in range(2)]
    b = [(torch.randn(L, E, I_LOC, r_full, device=DEV) * 0.05).bfloat16() for _ in range(2)]
    x = (torch.randn(T, H, device=DEV) * 0.3).bfloat16()
    y = (torch.randn(T, 2 * I_LOC, device=DEV) * 0.2).bfloat16()
    a_stacked = tuple(s[0] for s in a_shards)  # rank-0 tensors for the op
    slice_out = [bb.shape[2] for bb in b]
    partials = [
        [_shrink_ref(x, a_shards[s][r], slots, experts, "flat" if gmm else "stacked") for r in range(1, TP)]
        for s in range(2)
    ]

    def fake_gather(v, dim=-1):
        # gmm: per-slice [T, L, r_loc] view; bgmv: stacked [S, T, r_loc]
        if gmm:
            assert v.shape == (T, L, r_loc)
            s = fake_gather.slice_idx
            fake_gather.slice_idx += 1
            parts = [v] + [p.view(T, L, r_loc) for p in partials[s]]
            return torch.cat(parts, dim=-1)
        assert v.shape == (2, T, r_loc)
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
    active = slots >= 0
    idx, eids = slots.clamp(min=0), experts
    ref = y.float().clone()
    col = 0
    for s in range(2):
        zs = torch.zeros(T, r_full, dtype=torch.float32, device=DEV)
        for slot_id in range(L):
            m = slots == slot_id
            zs[m] = shrink_full[s][m, slot_id * r_full : (slot_id + 1) * r_full]
        d = torch.einsum("tr,tjr->tj", zs, b[s][idx, eids].float())
        ref[active, col : col + slice_out[s]] += d[active]
        col += slice_out[s]

    wrapper = _make_fs_wrapper(gmm, T)
    y_out = y.clone()
    fake_gather.slice_idx = 0
    with _fs_collective_patches(fake_gather, fake_reduce):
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
            offset=0,
        )
        assert ret is None, "add_lora_moe_expand folds in place and always returns None"

    err = (y_out.float() - ref).abs().max().item()
    assert err < 5e-2, f"w13-{'gmm' if gmm else 'bgmv'} narrow={narrow} max_err={err}"


@pytest.mark.parametrize("gmm", [True, False])
@npu_only
def test_w2_two_op(gmm: bool) -> None:
    """w2-style fully-sharded apply: unsharded lora_a over the rank-local
    input slice -> all_reduce of partial sums."""
    torch.manual_seed(7)
    T = 48
    slots, experts, combined, group_list = _routing(T, 11)

    a = (torch.randn(L, E, R, I_LOC, device=DEV) * 0.05).bfloat16()
    b = [(torch.randn(L, E, H_LOC, R, device=DEV) * 0.05).bfloat16()]
    xs = [(torch.randn(T, I_LOC, device=DEV) * 0.3).bfloat16() for _ in range(TP)]
    x = xs[0]
    y = (torch.randn(T, H_LOC, device=DEV) * 0.2).bfloat16()
    partials = [_shrink_ref(xr, a, slots, experts, "flat" if gmm else "stacked") for xr in xs[1:]]

    def fake_gather(v, dim=-1):
        raise AssertionError("w2 must all_reduce, not all_gather")

    def fake_reduce(v):
        if gmm:
            assert v.shape == (T, L * R)
            return v + sum(partials)
        assert v.shape == (1, T, R)
        return v + sum(partials)

    # sum of per-rank partials == shrink over the full input (A identical
    # across ranks; each rank sees a different input-slice)
    summed = sum(_shrink_ref(xr, a, slots, experts, "flat") for xr in xs)
    ref = _expand_ref(y, summed, b, slots, experts, [b[0].shape[2]], 0)

    wrapper = _make_fs_wrapper(gmm, T)
    y_out = y.clone()
    with _fs_collective_patches(fake_gather, fake_reduce):
        ret = wrapper.add_lora_fused_moe(
            y=y_out,
            x=x,
            lora_a_stacked=(a,),
            lora_b_stacked=tuple(b),
            expert_ids=None,
            adapter_enabled=torch.ones(L + 1, device=DEV, dtype=torch.int32),
            fully_sharded=True,
            token_lora_mapping=combined.to(DEV),
            combined_idx=combined.to(DEV),
            group_list=group_list.to(DEV),
            group_list_type=1,
            offset=0,  # tp_rank 0
        )
        assert ret is None, "add_lora_moe_expand folds in place and always returns None"

    err = (y_out.float() - ref).abs().max().item()
    assert err < 5e-2, f"w2-{'gmm' if gmm else 'bgmv'} max_err={err}"


@contextmanager
def _fs_collective_patches(fake_gather, fake_reduce):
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
        yield


@pytest.mark.parametrize("gmm", [True, False])
@npu_only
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

    active = slots >= 0
    idx, eids = slots.clamp(min=0), experts

    def partial_z(xr):
        z = torch.einsum("th,trh->tr", xr.float(), a[idx, eids].float())
        out = torch.zeros(T, R_, dtype=torch.float32, device=DEV)
        out[active] = z[active]
        return out

    def fake_gather(v, dim=-1):
        raise AssertionError("partial_expand must not all_gather")

    ar_called = {"n": 0}

    def fake_reduce(v):
        ar_called["n"] += 1
        raise AssertionError("partial_expand must not all_reduce")

    wrapper = _make_fs_wrapper(gmm, T)
    y_out = y0.clone()
    with _fs_collective_patches(fake_gather, fake_reduce):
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
        d = torch.einsum("tr,tjr->tj", z, b_all[r][idx, eids].float())
        blk = torch.zeros(T, H // TP, dtype=torch.float32, device=DEV)
        blk[active] = d[active]
        ref[:, r * (H // TP) : (r + 1) * (H // TP)] += blk

    # y_out is rank-0's partial: y0 + block-0 delta; ref - (TP-1)*y0 gives
    # exactly y0 + sum_r(block_r) -- rank 0's view after the final AR only
    # contains its own block delta, so strip the other ranks' blocks.
    expected = (ref - (TP - 1) * y0.float()).clone()
    expected[:, H // TP :] = y0.float()[:, H // TP :]
    err = (y_out.float() - expected).abs().max().item()
    assert err < 5e-2, err
    assert ar_called["n"] == 0


@pytest.mark.parametrize("gmm", [False, True])
@pytest.mark.parametrize("w13", [True, False])
@npu_only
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
    with _fs_collective_patches(fake_gather, fake_reduce):
        y_full = y0.clone()
        wrapper.add_lora_fused_moe(y=y_full, **kw)
        y_phased = y0.clone()
        bufs = wrapper.add_lora_fused_moe(y=y_phased, phase="shrink", **kw)
        assert bufs is not None
        wrapper.add_lora_fused_moe(y=y_phased, phase="expand", shrink_buffers=bufs, **kw)
    assert torch.equal(y_full, y_phased), (
        f"phase split differs from full ({'w13' if w13 else 'w2'}-{'gmm' if gmm else 'bgmv'})"
    )


# Ascend-kernel vs torch-native fallback parity: the fallback routes
# (_lora_custom_ops=False, the 310P binding) must produce the same LoRA
# delta as the Ascend add_lora kernels on the same inputs.


def _make_parity_wrapper(
    custom_ops: bool, token_lora_indices: torch.Tensor, seq_lengths: list[int]
) -> PunicaWrapperNPU:
    """Wrapper with consistent metadata and real op bindings for numeric
    fused-vs-fallback comparison."""
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._lora_custom_ops = custom_ops
    wrapper._use_torch_ops = not custom_ops
    wrapper._single_lora_slot = False
    wrapper._single_lora_mask = None
    wrapper._wrapper_id = next(_LORA_WRAPPER_IDS)
    _LORA_WRAPPERS[wrapper._wrapper_id] = wrapper
    wrapper._no_lora_cpu = torch.tensor(False, dtype=torch.bool)
    wrapper.no_lora = False
    wrapper.is_prefill = True
    wrapper._in_graph_mode = Mock(return_value=False)
    wrapper._lora_shrink_buffers = {}
    wrapper._max_num_batched_tokens = max(1, sum(seq_lengths))
    wrapper._token_lora_indices = token_lora_indices
    seq_starts = torch.tensor([0, *torch.tensor(seq_lengths).cumsum(0)[:-1].tolist()], device=DEV)
    wrapper._seq_start_locs = seq_starts
    wrapper._seq_lengths = torch.tensor(seq_lengths, device=DEV)
    wrapper._lora_indices_per_batch = torch.tensor(
        [token_lora_indices[s].item() for s in seq_starts.tolist()], device=DEV
    )
    wrapper.batch_size = len(seq_lengths)
    wrapper.max_length = max(seq_lengths)
    wrapper.token_nums = int(sum(seq_lengths))
    wrapper.indices_len = [wrapper.token_nums, wrapper.token_nums]
    if not custom_ops:
        from vllm.lora.ops.torch_ops import (
            bgmv_expand,
            bgmv_expand_slice,
            bgmv_shrink,
            sgmv_expand,
            sgmv_expand_slice,
            sgmv_shrink,
        )

        wrapper.bgmv_expand = bgmv_expand
        wrapper.bgmv_expand_slice = bgmv_expand_slice
        wrapper.bgmv_shrink = bgmv_shrink
        wrapper.sgmv_expand = sgmv_expand
        wrapper.sgmv_expand_slice = sgmv_expand_slice
        wrapper.sgmv_shrink = sgmv_shrink
    return wrapper


def _run_fused_and_fallback(apply, token_lora_indices, seq_lengths, y0):
    """Apply the same LoRA delta through the fused kernels and the
    torch-native fallback, returning both outputs."""
    torch.ops._C_ascend.set_lora_gmm_work_threshold(1 << 62)
    torch.ops._C_ascend.set_lora_fast_kernel_enabled(False)
    outputs = []
    for custom_ops in (True, False):
        wrapper = _make_parity_wrapper(custom_ops, token_lora_indices, seq_lengths)
        y = y0.clone()
        apply(wrapper, y)
        outputs.append(y)
    return outputs


def _assert_close_to(actual, ref, tol=3e-2):
    err = (actual.float() - ref).abs().max().item()
    assert err < tol, err


@npu_only
def test_add_lora_linear_fallback_matches_fused() -> None:
    """The torch-native sgmv route must match the fused dense kernels."""
    torch.manual_seed(41)
    T, IN, R = 8, 128, 8
    SLICES = (16, 32)
    seq_lengths = [4, 4]
    slots = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=DEV)
    x = (torch.randn(T, IN, device=DEV) * 0.3).bfloat16()
    a = tuple((torch.randn(2, 1, R, IN, device=DEV) * 0.05).bfloat16() for _ in SLICES)
    b = tuple((torch.randn(2, 1, s, R, device=DEV) * 0.05).bfloat16() for s in SLICES)
    y0 = (torch.randn(T, sum(SLICES), device=DEV) * 0.2).bfloat16()

    y_fused, y_fb = _run_fused_and_fallback(
        lambda w, y: w.add_lora_linear(y, x, a, b, 0.5, SLICES),
        slots,
        seq_lengths,
        y0,
    )

    # fp32 einsum reference: y += (x @ A_s[slot]) @ B_s[slot]^T * scale
    ref = y0.float().clone()
    col = 0
    for s, out_w in enumerate(SLICES):
        z = torch.einsum("ti,tri->tr", x.float(), a[s][slots, 0].float()) * 0.5
        d = torch.einsum("tr,tor->to", z, b[s][slots, 0].float())
        ref[:, col : col + out_w] += d
        col += out_w

    _assert_close_to(y_fused, ref)
    _assert_close_to(y_fb, ref)
    _assert_close_to(y_fused, y_fb.float())


@npu_only
def test_add_lora_fused_moe_fallback_matches_fused() -> None:
    """The per-row bgmv fallback must match the fused MoE kernels."""
    torch.manual_seed(43)
    T, E, L, R, IN, OUT = 32, 4, 2, 8, 128, 64
    x = (torch.randn(T, IN, device=DEV) * 0.3).bfloat16()
    a = ((torch.randn(L, E, R, IN, device=DEV) * 0.05).bfloat16(),)
    b = ((torch.randn(L, E, OUT, R, device=DEV) * 0.05).bfloat16(),)
    mapping = torch.randint(-1, L, (T,), device=DEV, dtype=torch.long)
    enabled = torch.ones(L + 1, device=DEV, dtype=torch.int32)
    eids = torch.randint(0, E, (T,), device=DEV, dtype=torch.long)
    combined = build_combined_lora_idx_allgather(mapping, eids, enabled, E)
    y0 = (torch.randn(T, OUT, device=DEV) * 0.2).bfloat16()

    def apply(w, y):
        w.add_lora_fused_moe(y, x, a, b, adapter_enabled=enabled, combined_idx=combined, group_list=combined)

    y_fused, y_fb = _run_fused_and_fallback(apply, mapping.clamp(min=0), [T], y0)

    active = mapping >= 0
    idx = mapping.clamp(min=0)
    z = torch.einsum("th,trh->tr", x.float(), a[0][idx, eids].float())
    d = torch.einsum("tr,tjr->tj", z, b[0][idx, eids].float())
    ref = y0.float().clone()
    ref[active] += d[active]

    _assert_close_to(y_fused, ref)
    _assert_close_to(y_fb, ref)
    _assert_close_to(y_fused, y_fb.float())


def test_add_lora_fused_moe_rejects_unexpanded_rows() -> None:
    wrapper = _make_wrapper()
    with pytest.raises(AssertionError, match="top_k_num=1"):
        wrapper.add_lora_fused_moe(
            torch.zeros(1, 4),
            torch.ones(1, 4),
            (torch.ones(1, 1, 2, 4),),
            (torch.ones(1, 1, 4, 2),),
            expert_ids=torch.tensor([0]),
            adapter_enabled=torch.tensor([1]),
            top_k_num=2,
        )


def test_add_lora_fused_moe_scales_shrink_buffer_by_routed_weight() -> None:
    wrapper = _make_wrapper()

    def _shrink(x, a, shrink_out, idx, scale):
        shrink_out.fill_(2.0)

    wrapper.bgmv_shrink.side_effect = _shrink
    a = torch.ones(1, 1, 2, 4)
    b = torch.ones(1, 1, 4, 2)
    wrapper.add_lora_fused_moe(
        torch.zeros(2, 4),
        torch.ones(2, 4),
        (a,),
        (b,),
        expert_ids=torch.tensor([0, 0]),
        adapter_enabled=torch.tensor([1]),
        token_lora_mapping=torch.tensor([0, 0]),
        mul_routed_weight=True,
        topk_weights=torch.tensor([0.5, 1.5]),
    )
    delta = wrapper.bgmv_expand_slice.call_args.args[0]
    torch.testing.assert_close(delta, torch.tensor([[1.0, 1.0], [3.0, 3.0]]))


@pytest.mark.parametrize(
    ("is_prefill", "capturing", "device_type", "expected"),
    [
        (False, True, AscendDeviceType._310P, False),
        (False, False, AscendDeviceType._310P, False),
        (True, True, AscendDeviceType._310P, False),
        (True, False, AscendDeviceType._310P, True),
        (True, True, AscendDeviceType.A2, True),
        (True, False, AscendDeviceType.A2, True),
    ],
)
def test_use_sgmv_selects_kernel_by_phase_device_and_capture(is_prefill, capturing, device_type, expected) -> None:
    wrapper = _make_wrapper(is_prefill=is_prefill, device_type=device_type, capturing=capturing)
    assert wrapper._use_sgmv() is expected


def test_prefill_falls_back_to_bgmv_during_graph_capture_on_310p() -> None:
    wrapper = _make_wrapper(is_prefill=True, device_type=AscendDeviceType._310P, capturing=True)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_not_called()
    wrapper.sgmv_expand_slice.assert_not_called()
    wrapper.bgmv_shrink.assert_called_once()
    wrapper.bgmv_expand_slice.assert_called_once()
    assert torch.equal(wrapper.bgmv_shrink.call_args.args[3], torch.tensor([0, 1]))


def test_prefill_keeps_sgmv_when_eager_on_310p() -> None:
    wrapper = _make_wrapper(is_prefill=True, device_type=AscendDeviceType._310P, capturing=False)
    y = torch.zeros(2, 8)
    x = torch.ones(2, 4)
    weights = torch.ones(2, 8, 4)
    wrapper._apply_shrink(y, x, weights, 1.0)
    wrapper._apply_expand(y, x, weights, 0, 8, True)
    wrapper.sgmv_shrink.assert_called_once()
    wrapper.sgmv_expand_slice.assert_called_once()
    wrapper.bgmv_shrink.assert_not_called()
    wrapper.bgmv_expand_slice.assert_not_called()


def test_add_lora_embedding_falls_back_to_bgmv_during_graph_capture_on_310p() -> None:
    wrapper = _make_wrapper(is_prefill=True, device_type=AscendDeviceType._310P, capturing=True)
    wrapper.add_lora_embedding(torch.zeros(2, 8), torch.ones(2, 8), torch.ones(2, 8, 8))
    wrapper.sgmv_expand.assert_not_called()
    wrapper.bgmv_expand.assert_called_once()
