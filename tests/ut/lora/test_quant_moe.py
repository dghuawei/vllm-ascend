from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch_npu  # noqa: F401 -- registers torch.npu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.lora import quant_moe
from vllm_ascend.lora.punica_npu import (
    PunicaWrapperNPU,
    build_combined_lora_idx_allgather,
)
from vllm_ascend.lora.quant_moe import (
    QuantMoELoRAImpl,
    _apply_moe_activation,
    _fused_w13_epilogue_eligible,
    _lora_overlap_eligible,
    quant_apply_mlp_with_moe_lora,
    register_quant_moe_lora_impl,
    validate_quant_moe_lora_activation_input,
)
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
from vllm_ascend.quantization.quant_type import QuantType

_HAS_NPU = (
    hasattr(torch, "npu")
    and torch.npu.is_available() is True
    and hasattr(torch.ops._C_ascend, "set_lora_gmm_work_threshold")
)
npu_only = pytest.mark.skipif(not _HAS_NPU, reason="lora_add_swiglu_quant_fused requires an NPU")
DEV = "npu:0"

QUANT_MOE = "vllm_ascend.lora.quant_moe"


def _make_input(**overrides) -> MoEMlpComputeInput:
    values = dict(
        hidden_states=torch.randn(2, 4, dtype=torch.bfloat16),
        group_list=torch.tensor([1, 1], dtype=torch.int64),
        group_list_type=1,
        dynamic_scale=None,
        topk_scales=None,
        weights=MoEWeights(
            w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
            w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
            w1_scale=[torch.ones(1, 6)],
            w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
        ),
        quant=MoEQuantParams(quant_type=QuantType.W8A8),
        fusion=True,
        activation="silu",
        expanded_row_idx=torch.tensor([0, 1], dtype=torch.int32),
        topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
        lora_context=SimpleNamespace(
            use_ep=False,
            top_k=2,
            punica_wrapper=Mock(_lora_custom_ops=False, token_lora_indices=torch.zeros(64, dtype=torch.long)),
            adapter_enabled=torch.ones(3, dtype=torch.int32),
            w13_lora_a_stacked=(torch.empty(2, 8, 4, 32),),
            w2_lora_a_stacked=(torch.empty(2, 8, 4, 16),),
            w2_lora_b_stacked=(torch.empty(2, 8, 32, 4),),
        ),
    )
    values.update(overrides)
    return MoEMlpComputeInput(**values)


@pytest.mark.parametrize(
    ("comm_type", "mlp_input"),
    [
        (MoECommType.ALLGATHER, _make_input()),
        (
            MoECommType.ALLTOALL,
            _make_input(
                expanded_row_idx=None,
                topk_ids=None,
                lora_context=SimpleNamespace(
                    use_ep=True,
                    top_k=2,
                    local_num_experts=8,
                    punica_wrapper=Mock(_lora_custom_ops=False, token_lora_indices=torch.zeros(64, dtype=torch.long)),
                    adapter_enabled=torch.ones(3, dtype=torch.int32),
                    w13_lora_a_stacked=(torch.empty(2, 8, 4, 32),),
                    w2_lora_a_stacked=(torch.empty(2, 8, 4, 16),),
                    w2_lora_b_stacked=(torch.empty(2, 8, 32, 4),),
                ),
            ),
        ),
    ],
)
def test_dynamic_int8_lora_injects_at_float_boundaries(comm_type, mlp_input, monkeypatch) -> None:
    # Pins the sequential injection flow; the aux-stream overlap is disabled
    # (its delta-buffer apply mode is covered by test_overwrite_delta_matches_inplace).
    monkeypatch.setenv("VLLM_ASCEND_LORA_MOE_OVERLAP", "0")
    quantized_input = torch.ones(2, 4, dtype=torch.int8)
    input_scale = torch.ones(2)
    gate_up_out = torch.randn(2, 6, dtype=torch.bfloat16)
    activated = torch.randn(2, 3, dtype=torch.bfloat16)
    quantized_activated = torch.ones(2, 3, dtype=torch.int8)
    activated_scale = torch.ones(2)
    down_out = torch.randn(2, 4, dtype=torch.bfloat16)
    routing = (torch.tensor([0, 1]), torch.tensor([0, 1]))
    event = object()
    stream = Mock(record_event=Mock(return_value=event))

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch(
            "vllm_ascend.device.device_op.DeviceOperator.npu_dynamic_quant",
            side_effect=[(quantized_input, input_scale), (quantized_activated, activated_scale)],
        ) as dynamic_quant,
        patch(
            f"{QUANT_MOE}.torch_npu.npu_grouped_matmul",
            return_value=[gate_up_out],
            create=True,
        ) as gmm1,
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=activated),
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down_out) as gmm2,
        patch(
            "vllm_ascend.lora.fused_moe._build_combined_lora_idx_allgather",
            return_value=routing[0],
        ) as build_combined,
        patch(f"{QUANT_MOE}._recover_moe_lora_routing_all2all", return_value=routing) as recover_all2all,
        patch(f"{QUANT_MOE}.moe_lora_apply_w13", return_value=None) as apply_w13,
        patch(f"{QUANT_MOE}.moe_lora_apply_w2", wraps=quant_moe.moe_lora_apply_w2) as apply_w2,
        patch("torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = comm_type
        output, output_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)

    assert output is down_out
    assert output_event is event
    assert dynamic_quant.call_count == 2
    assert dynamic_quant.call_args_list[0].kwargs["hidden_states"] is mlp_input.hidden_states
    assert dynamic_quant.call_args_list[1].kwargs["hidden_states"] is activated
    assert gmm1.call_args.kwargs["x"][0] is quantized_input
    assert gmm2.call_args.kwargs["hidden_states"] is quantized_activated
    if comm_type == MoECommType.ALLGATHER:
        # single-pass merged builder; the recovery chain must not run
        build_combined.assert_called_once_with(
            mlp_input.lora_context,
            mlp_input.expanded_row_idx,
            mlp_input.topk_ids,
        )
        recover_all2all.assert_not_called()
        # w13 built the index and w2 consumed it; the stash is cleaned up
        # after the layer instead of lingering for the staleness guard.
        assert not hasattr(mlp_input.lora_context, "combined_lora_idx_allgather")
    else:
        recover_all2all.assert_called_once_with(
            mlp_input.lora_context,
            group_list=mlp_input.group_list,
        )
        build_combined.assert_not_called()
    apply_w13.assert_called_once_with(
        mlp_input.lora_context,
        gate_up_out=gate_up_out,
        hidden_states=mlp_input.hidden_states,
        lora_routing=None if comm_type == MoECommType.ALLGATHER else routing,
        group_list=mlp_input.group_list,
        group_list_type=mlp_input.group_list_type,
    )
    apply_w2.assert_called_once_with(
        mlp_input.lora_context,
        down_out=down_out,
        silu_out=activated,
        lora_routing=None if comm_type == MoECommType.ALLGATHER else routing,
        group_list=mlp_input.group_list,
        group_list_type=mlp_input.group_list_type,
    )


def test_dynamic_int8_lora_reads_weights_from_layer_via_quant_method(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_LORA_MOE_OVERLAP", "0")
    mlp_input = _make_input(layer=SimpleNamespace())
    quant_method = Mock()
    quant_method.get_mlp_weights.return_value = MoEWeights(
        w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
        w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
        w1_scale=[torch.ones(1, 6)],
        w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
    )
    quantized_input = torch.ones(2, 4, dtype=torch.int8)
    input_scale = torch.ones(2)
    gate_up_out = torch.randn(2, 6, dtype=torch.bfloat16)
    activated = torch.randn(2, 3, dtype=torch.bfloat16)
    quantized_activated = torch.ones(2, 3, dtype=torch.int8)
    activated_scale = torch.ones(2)
    down_out = torch.randn(2, 4, dtype=torch.bfloat16)
    event = object()
    stream = Mock(record_event=Mock(return_value=event))

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch.object(
            DeviceOperator,
            "npu_dynamic_quant",
            side_effect=[(quantized_input, input_scale), (quantized_activated, activated_scale)],
        ),
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", return_value=[gate_up_out], create=True),
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=activated),
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down_out),
        patch("vllm_ascend.lora.fused_moe._build_combined_lora_idx_allgather", return_value=torch.tensor([0, 1])),
        patch(f"{QUANT_MOE}.moe_lora_apply_w13", return_value=None) as apply_w13,
        patch(f"{QUANT_MOE}.moe_lora_apply_w2") as apply_w2,
        patch(f"{QUANT_MOE}.torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        output, output_event = quant_apply_mlp_with_moe_lora(
            mlp_compute_input=mlp_input,
            quant_method=quant_method,
        )

    assert output is down_out
    assert output_event is event
    quant_method.get_mlp_weights.assert_called_once_with(mlp_input.layer)
    apply_w13.assert_called_once()
    apply_w2.assert_called_once()
    assert apply_w13.call_args.kwargs["lora_routing"] is None
    assert apply_w2.call_args.kwargs["lora_routing"] is None


@pytest.mark.parametrize(
    ("comm_type", "enable_eplb", "message"),
    [
        (MoECommType.FUSED_MC2, False, "AllGather TP"),
        (MoECommType.ALLGATHER, True, "EPLB"),
    ],
)
def test_dynamic_int8_lora_rejects_unsupported_modes(comm_type, enable_eplb, message) -> None:
    vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=enable_eplb))
    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch(f"{QUANT_MOE}.get_current_vllm_config_or_none", return_value=vllm_config),
    ):
        extra_ctx.moe_comm_type = comm_type
        with pytest.raises(NotImplementedError, match=message):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=_make_input())


def test_dynamic_int8_all2all_lora_handles_empty_ep_rank() -> None:
    stream = Mock()
    mlp_input = _make_input(
        hidden_states=torch.empty(0, 4, dtype=torch.bfloat16),
        group_list=torch.zeros(2, dtype=torch.int64),
        expanded_row_idx=None,
        topk_ids=None,
        lora_context=SimpleNamespace(use_ep=True),
    )

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch.object(DeviceOperator, "npu_dynamic_quant") as dynamic_quant,
        patch(f"{QUANT_MOE}.torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = MoECommType.ALLTOALL
        output, output_event = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)

    assert output is mlp_input.hidden_states
    assert output_event is stream.record_event.return_value
    stream.record_event.assert_called_once_with()
    dynamic_quant.assert_not_called()


def test_registered_backend_requires_float_input() -> None:
    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    validate_quant_moe_lora_activation_input(
        quant_type=QuantType.W8A8,
        hidden_states=hidden_states,
        dynamic_scale=None,
    )
    with pytest.raises(NotImplementedError, match="unquantized activations"):
        validate_quant_moe_lora_activation_input(
            quant_type=QuantType.W8A8,
            hidden_states=hidden_states.to(torch.int8),
            dynamic_scale=torch.ones(2),
        )


def test_unregistered_quantized_moe_lora_fails_fast() -> None:
    with pytest.raises(NotImplementedError, match="no implementation registered"):
        validate_quant_moe_lora_activation_input(
            quant_type=QuantType.W4A8,
            hidden_states=torch.randn(2, 4),
            dynamic_scale=None,
        )


def test_duplicate_quant_moe_lora_registration_is_rejected() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @register_quant_moe_lora_impl(QuantType.W8A8)
        def _duplicate(_mlp_compute_input):
            raise AssertionError("duplicate registration must fail before apply is stored")


def test_validate_skips_when_backend_has_no_activation_check() -> None:
    impl = QuantMoELoRAImpl(apply=lambda *_args, **_kwargs: None, validate_activation_input=None)
    with patch(f"{QUANT_MOE}._get_quant_moe_lora_impl", return_value=impl):
        validate_quant_moe_lora_activation_input(
            quant_type=QuantType.W8A8,
            hidden_states=torch.ones(1, 2, dtype=torch.int8),
            dynamic_scale=torch.ones(1),
        )


def test_dynamic_int8_lora_requires_allgather_routing_metadata() -> None:
    mlp_input = _make_input(expanded_row_idx=None, topk_ids=None)
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        with pytest.raises(AssertionError, match="expanded_row_idx"):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)


def test_dynamic_int8_lora_rejects_quantized_routed_activations() -> None:
    mlp_input = _make_input(
        hidden_states=torch.ones(2, 4, dtype=torch.int8),
        dynamic_scale=torch.ones(2),
    )
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        with pytest.raises(AssertionError, match="BF16/FP16"):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)


@pytest.mark.parametrize(
    ("weight_overrides", "message"),
    [
        ({"w1_scale_bias": torch.ones(1)}, "fused scale-bias"),
        ({"w1_offset": torch.ones(1)}, "antiquant offsets"),
        ({"w1_scale": None}, "weight scales"),
        (
            {
                "w1": [
                    torch.ones(1, 4, 6, dtype=torch.int8),
                    torch.ones(1, 4, 6, dtype=torch.int8),
                ]
            },
            "per-expert tensor lists",
        ),
    ],
)
def test_dynamic_int8_lora_rejects_unsupported_weight_layout(weight_overrides, message) -> None:
    weights_kwargs = dict(
        w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
        w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
        w1_scale=[torch.ones(1, 6)],
        w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
    )
    weights_kwargs.update(weight_overrides)
    mlp_input = _make_input(weights=MoEWeights(**weights_kwargs))
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        with pytest.raises((NotImplementedError, AssertionError), match=message):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)


def test_dynamic_int8_lora_applies_topk_scales_before_down_proj(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_LORA_MOE_OVERLAP", "0")
    activated = torch.ones(2, 3, dtype=torch.bfloat16)
    topk_scales = torch.tensor([[2.0], [3.0]], dtype=torch.bfloat16)
    mlp_input = _make_input(topk_scales=topk_scales)
    stream = Mock(record_event=Mock(return_value=object()))

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch.object(
            DeviceOperator,
            "npu_dynamic_quant",
            side_effect=[
                (torch.ones(2, 4, dtype=torch.int8), torch.ones(2)),
                (torch.ones(2, 3, dtype=torch.int8), torch.ones(2)),
            ],
        ),
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", return_value=[torch.randn(2, 6)], create=True),
        patch(f"{QUANT_MOE}._apply_moe_activation", return_value=activated),
        patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=torch.randn(2, 4)),
        patch("vllm_ascend.lora.fused_moe._build_combined_lora_idx_allgather", return_value=torch.tensor([0, 1])),
        patch(f"{QUANT_MOE}.moe_lora_apply_w13", return_value=None),
        patch(f"{QUANT_MOE}.moe_lora_apply_w2"),
        patch(f"{QUANT_MOE}.torch.npu.current_stream", return_value=stream),
    ):
        extra_ctx.moe_comm_type = MoECommType.ALLGATHER
        quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)

    torch.testing.assert_close(activated, torch.tensor([[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], dtype=torch.bfloat16))


def test_apply_moe_activation_dispatches_known_kernels() -> None:
    gate_up = torch.randn(2, 6)
    with patch("vllm_ascend.ops.activation.AscendSwigluOAIAndMul.swiglu_oai_forward", return_value="oai") as oai:
        assert _apply_moe_activation(gate_up, MoEActivation.SWIGLUOAI, 0.0, 1.0, 0.0) == "oai"
        oai.assert_called_once_with(gate_up)
    with patch(
        f"{QUANT_MOE}.torch_npu.npu_clipped_swiglu",
        return_value="uninterleave",
        create=True,
    ) as clipped:
        assert _apply_moe_activation(gate_up, "swigluoai_uninterleave", 4.0, 1.5, 0.2) == "uninterleave"
        clipped.assert_called_once()
    with patch("vllm_ascend.ops.activation.AscendSwigluStepAndMul.swiglustep_forward", return_value="step") as step:
        assert _apply_moe_activation(gate_up, MoEActivation.SWIGLUSTEP, 0.0, 1.0, 0.0) == "step"
        assert step.call_args.kwargs["limit"] == 7.0

    gelu_out = _apply_moe_activation(torch.ones(2, 4), MoEActivation.GELU, 0.0, 1.0, 0.0)
    assert gelu_out.shape == (2, 2)
    tanh_out = _apply_moe_activation(torch.ones(2, 4), MoEActivation.GELU_TANH, 0.0, 1.0, 0.0)
    assert tanh_out.shape == (2, 2)

    clamped = torch.tensor([[10.0, 10.0, -10.0, 10.0]])
    with patch(f"{QUANT_MOE}.torch_npu.npu_swiglu", side_effect=lambda x: x, create=True) as swiglu:
        out = _apply_moe_activation(clamped, "silu", 2.0, 1.0, 0.0)
    swiglu.assert_called_once()
    torch.testing.assert_close(out, torch.tensor([[2.0, 2.0, -2.0, 2.0]]))


def test_mc2_comm_type_is_unsupported() -> None:
    with patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx:
        extra_ctx.moe_comm_type = MoECommType.MC2
        with pytest.raises(NotImplementedError, match="AllGather TP"):
            quant_apply_mlp_with_moe_lora(mlp_compute_input=_make_input())


@pytest.mark.parametrize(
    ("custom_ops", "expected"),
    [
        (True, True),
        (False, False),
        ("absent", False),
    ],
)
def test_fused_w13_epilogue_eligibility_follows_custom_ops(custom_ops, expected) -> None:
    """The swiglu-quant fusion must track the wrapper's fused-op support.

    Wrappers without the capability flag use the ordinary activation path.
    """
    if custom_ops == "absent":
        wrapper = SimpleNamespace()
    else:
        wrapper = SimpleNamespace(_lora_custom_ops=custom_ops)
    lora_context = SimpleNamespace(punica_wrapper=wrapper)
    mlp_input = SimpleNamespace(topk_scales=None, activation="silu")
    gate_up = torch.zeros(2, 128, dtype=torch.bfloat16)
    assert _fused_w13_epilogue_eligible(mlp_input, lora_context, gate_up) is expected


# Fused add_lora MoE path numeric tests: the fused op vs the legacy per-row
# bgmv loop and the einsum reference, on DS-V4-Flash-shaped w13/w2 stacks with
# expert-dispatched rows, mixed adapters and -1 rows; rank 16 and rank 8.

H, INTER, R, W, E_LOCAL = 7168, 2048, 16, 2, 8
W13_SLICES = (INTER, INTER)
W2_SLICES = (H,)


def _make_wrapper():
    """Bare wrapper with just the state add_lora_fused_moe touches."""
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._no_lora_cpu = torch.tensor(False, dtype=torch.bool)
    wrapper._lora_custom_ops = True
    torch.ops._C_ascend.set_lora_gmm_work_threshold(1 << 62)
    torch.ops._C_ascend.set_lora_fast_kernel_enabled(True)
    from vllm_ascend.lora.lora_ops import (
        bgmv_expand_slice,
        bgmv_shrink,
    )

    wrapper.bgmv_shrink = bgmv_shrink
    wrapper.bgmv_expand_slice = bgmv_expand_slice
    return wrapper


def _make_case(rows, seed, with_offset=0, rank=R):
    torch.manual_seed(seed)
    x = (torch.randn(rows, H, device=DEV) * 0.3).bfloat16()
    a13 = [(torch.randn(W, E_LOCAL, rank, H, device=DEV) * 0.05).bfloat16() for _ in W13_SLICES]
    b13 = [(torch.randn(W, E_LOCAL, s, rank, device=DEV) * 0.05).bfloat16() for s in W13_SLICES]
    a2 = [(torch.randn(W, E_LOCAL, rank, INTER, device=DEV) * 0.05).bfloat16() for _ in W2_SLICES]
    b2 = [(torch.randn(W, E_LOCAL, s, rank, device=DEV) * 0.05).bfloat16() for s in W2_SLICES]
    # mixed adapters, ~1/4 rows without adapter (-1)
    token_lora_mapping = torch.randint(-1, W, (rows,), device=DEV, dtype=torch.long)
    adapter_enabled = torch.ones(W + 1, device=DEV, dtype=torch.int32)
    expert_ids = torch.randint(0, E_LOCAL, (rows,), device=DEV, dtype=torch.long)
    return x, a13, b13, a2, b2, token_lora_mapping, adapter_enabled, expert_ids


def _reference(x, a_stack, b_stack, mapping, expert_ids, y_width, offset, seed_y):
    torch.manual_seed(seed_y)
    y = (torch.randn(x.shape[0], y_width, device=DEV) * 0.2).bfloat16()
    ref = y.float().clone()
    active = mapping >= 0
    idx, eids = mapping.clamp(min=0), expert_ids
    col = offset
    for s in range(len(a_stack)):
        out_s = b_stack[s].shape[-2]
        z = torch.einsum("th,trh->tr", x.float(), a_stack[s][idx, eids].float())
        d = torch.einsum("tr,tjr->tj", z, b_stack[s][idx, eids].float())
        ref[active, col : col + out_s] += d[active]
        col += out_s
    return y, ref


def _run(wrapper, x, a_stack, b_stack, mapping, enabled, eids, y):
    # combined_idx doubles as group_list: these rows stay under the gmm
    # threshold set in _make_wrapper, so the per-row index is a safe stand-in.
    combined_idx = build_combined_lora_idx_allgather(mapping, eids, enabled, a_stack[0].shape[1])
    wrapper.add_lora_fused_moe(
        y=y,
        x=x,
        lora_a_stacked=tuple(a_stack),
        lora_b_stacked=tuple(b_stack),
        adapter_enabled=enabled,
        combined_idx=combined_idx,
        group_list=combined_idx,
    )
    return y


@pytest.mark.parametrize("rows", [8, 256])
@pytest.mark.parametrize("rank", [16, 8])
@npu_only
def test_fused_matches_reference(rows, rank):
    """The fused op vs the fp32 einsum reference on w13 and w2 stacks
    (rank 16 natively, rank 8 through the narrow reduce branch)."""
    wrapper = _make_wrapper()
    x, a13, b13, a2, b2, mapping, enabled, eids = _make_case(rows, seed=rows, rank=rank)

    y13, ref13 = _reference(x, a13, b13, mapping, eids, 2 * INTER, 0, seed_y=100)
    _run(wrapper, x, a13, b13, mapping, enabled, eids, y13)
    assert (y13.float() - ref13).abs().max().item() < 3e-2

    # w2 (1 slice; its lora A consumes the silu output of dim I)
    x2 = (torch.randn(rows, INTER, device=DEV) * 0.3).bfloat16()
    y2, ref2 = _reference(x2, a2, b2, mapping, eids, H, 0, seed_y=200)
    _run(wrapper, x2, a2, b2, mapping, enabled, eids, y2)
    assert (y2.float() - ref2).abs().max().item() < 3e-2


def _pad_stacks_to_r16(a_stack, b_stack):
    """Zero-pad rank-8 stacks to rank 16 (A rows / B cols 8..15 = 0), the
    layout vLLM core's set_lora produces for a rank-8 adapter served with
    --max-lora-rank 16."""
    a16, b16 = [], []
    for a8 in a_stack:
        a = torch.zeros(*a8.shape[:-2], 16, a8.shape[-1], device=DEV, dtype=a8.dtype)
        a[..., :8, :] = a8
        a16.append(a)
    for b8 in b_stack:
        # b8 is [W, E, out, 8]; build the [W, E, out, 16] pad directly
        b = torch.zeros(*b8.shape[:-1], 16, device=DEV, dtype=b8.dtype)
        b[..., :8] = b8
        b16.append(b)
    return a16, b16


@npu_only
def test_r8_native_matches_padded_r16():
    """Native R=8 run vs the same weights zero-padded to R=16 (what serving
    with --max-lora-rank 16 does today): identical math — the padded lanes
    contribute exact zeros — so only reduce-tree ordering differs."""
    wrapper = _make_wrapper()
    rows = 64
    x, a13, b13, a2, b2, mapping, enabled, eids = _make_case(rows, seed=17, rank=8)
    a13p, b13p = _pad_stacks_to_r16(a13, b13)

    y8, _ = _reference(x, a13, b13, mapping, eids, 2 * INTER, 0, seed_y=42)
    y16 = y8.clone()
    _run(wrapper, x, a13, b13, mapping, enabled, eids, y8)
    _run(wrapper, x, a13p, b13p, mapping, enabled, eids, y16)
    assert (y8.float() - y16.float()).abs().max().item() < 1e-2


@npu_only
def test_r8_remainder_edges():
    """Slice widths that are not multiples of the R=8 W-tile quantum (1024
    outputs): exercises expand's remainder tile and chunk/slice-boundary
    straddling (the 1040-width slice leaves a 16-output tail intersection)."""
    wrapper = _make_wrapper()
    rows, e_out = 32, 8
    widths = (1040, 1552)  # both multiples of 16, neither of 1024
    torch.manual_seed(23)
    x = (torch.randn(rows, INTER, device=DEV) * 0.3).bfloat16()
    a = [(torch.randn(W, e_out, 8, INTER, device=DEV) * 0.05).bfloat16() for _ in widths]
    b = [(torch.randn(W, e_out, w, 8, device=DEV) * 0.05).bfloat16() for w in widths]
    mapping = torch.randint(-1, W, (rows,), device=DEV, dtype=torch.long)
    enabled = torch.ones(W + 1, device=DEV, dtype=torch.int32)
    eids = torch.randint(0, e_out, (rows,), device=DEV, dtype=torch.long)

    y, ref = _reference(x, a, b, mapping, eids, sum(widths), 0, seed_y=29)
    _run(wrapper, x, a, b, mapping, enabled, eids, y)
    assert (y.float() - ref).abs().max().item() < 3e-2


@npu_only
def test_no_adapter_rows_untouched():
    wrapper = _make_wrapper()
    rows = 32
    x, a13, b13, _, _, mapping, enabled, eids = _make_case(rows, seed=5)
    mapping = torch.full((rows,), -1, device=DEV, dtype=torch.long)  # all base
    y, ref = _reference(x, a13, b13, mapping, eids, 2 * INTER, 0, seed_y=7)
    _run(wrapper, x, a13, b13, mapping, enabled, eids, y)
    assert torch.equal(y, ref.bfloat16()) or (y.float() - ref).abs().max().item() < 1e-6


@npu_only
def test_large_rows_falls_back_inside_op():
    """rows > decode cap: the op's internal bgmv-pair fallback must still be
    correct (same math as the legacy loop)."""
    wrapper = _make_wrapper()
    rows = 512
    x, a13, b13, _, _, mapping, enabled, eids = _make_case(rows, seed=9)
    y, ref = _reference(x, a13, b13, mapping, eids, 2 * INTER, 0, seed_y=11)
    _run(wrapper, x, a13, b13, mapping, enabled, eids, y)
    assert (y.float() - ref).abs().max().item() < 3e-2


@pytest.mark.parametrize("rows,rank", [(8, 16), (288, 8)])
@npu_only
def test_overwrite_delta_matches_inplace(rows, rank):
    """overwrite=True (aux-stream delta-buffer mode) must produce a delta
    that, once added to the base output, equals the in-place apply."""
    wrapper = _make_wrapper()
    x, a13, b13, a2, b2, mapping, enabled, eids = _make_case(rows, seed=rows, rank=rank)
    torch.manual_seed(31)
    base13 = (torch.randn(rows, 2 * INTER, device=DEV) * 0.2).bfloat16()
    x2 = (torch.randn(rows, INTER, device=DEV) * 0.3).bfloat16()
    base2 = (torch.randn(rows, H, device=DEV) * 0.2).bfloat16()

    combined_idx = build_combined_lora_idx_allgather(mapping, eids, enabled, a13[0].shape[1])

    def run_inplace(y, xx, a, b):
        wrapper.add_lora_fused_moe(
            y=y,
            x=xx,
            lora_a_stacked=tuple(a),
            lora_b_stacked=tuple(b),
            adapter_enabled=enabled,
            combined_idx=combined_idx,
            group_list=combined_idx,
        )

    def run_delta(delta, xx, a, b):
        delta.zero_()
        wrapper.add_lora_fused_moe(
            y=delta,
            x=xx,
            lora_a_stacked=tuple(a),
            lora_b_stacked=tuple(b),
            adapter_enabled=enabled,
            combined_idx=combined_idx,
            group_list=combined_idx,
            add_inputs=False,
        )

    for base, xx, a, b, tag in (
        (base13, x, a13, b13, "w13"),
        (base2, x2, a2, b2, "w2"),
    ):
        y_ip = base.clone()
        run_inplace(y_ip, xx, a, b)
        delta = torch.zeros_like(base)
        run_delta(delta, xx, a, b)
        y_delta = base + delta
        err = (y_ip.float() - y_delta.float()).abs().max().item()
        print(f"{tag} rows={rows} r{rank}: inplace-vs-delta {err:.2e}")
        assert err < 1e-2, err


# Fused w13 epilogue kernel (csrc/kernels/lora_add_swiglu_quant_fused.cpp),
# called directly via torch.ops._C_ascend.lora_add_swiglu_quant_fused -- the
# same op the sequential/overlap w13 epilogues in quant_moe.py use.
# Semantics (fp32 math): g/u = gate/up + delta (clamped to +-limit when
# limit > 0); act = u * g * sigmoid(g) cast to bf16/fp16; scale = rowmax/127;
# y = int8 via fp32->fp16->int8 double rounding. Zero-max rows dequantize to
# exactly 0 via scale == 0. Binding contract: 2-D contiguous bf16/fp16
# [T, 2W] with W a multiple of 64 in [64, 4096]; other widths must raise.

# ACT_TOL: one bf16/fp16 ulp of sigmoid drift; payload: +-1 at rounding
# boundaries; dequant bound: one quant step plus absolute slack.
ACT_TOL = 4e-2
PAYLOAD_MAX_DIFF = 1
PAYLOAD_MAX_MISMATCH_FRAC = 0.02
DEQUANT_STEP_FRAC = 0.6
DEQUANT_ABS_SLACK = 1e-3

# legal widths (W % 64 == 0) across the kernel's tile transitions
WIDTH_SWEEP = [64, 512, 2048, 4096]

# tile boundaries and both sides of the per-core token split
BATCH_SWEEP = [1, 16, 17, 64]


def _make_inputs(batch: int, width: int, dtype, seed: int, with_delta: bool = True):
    torch.manual_seed(seed)
    gate_up = (torch.randn(batch, 2 * width, device=DEV) * 0.35).to(dtype)
    delta = None
    if with_delta:
        delta = (torch.randn(batch, 2 * width, device=DEV) * 0.35).to(dtype)
    return gate_up, delta


def _oracle(gate_up, delta, limit):
    """fp32 replication of the kernel math, same operation order.

    Returns (act_f32, scale, y_ref); y_ref is garbage (nan) on zero-max rows
    because Div(127, 0) = inf -- the kernel writes garbage there too and the
    y*scale product is what stays correct.
    """
    gu = gate_up.float()
    if delta is not None:
        gu = gu + delta.float()
    w = gu.shape[1] // 2
    g, u = gu[:, :w], gu[:, w:]
    if limit > 0.0:
        g = g.clamp(max=limit)
        u = u.clamp(-limit, limit)
    act = u * (g * torch.sigmoid(g))
    rowmax = act.abs().amax(dim=1)
    scale = rowmax * (1.0 / 127.0)  # kernel: Muls(rowMax, 1/127)
    recip = 127.0 / rowmax  # kernel: Div(127, rowMax)
    y_ref = (act * recip.unsqueeze(1)).half().float().round()
    return act, scale, y_ref


def _check(gate_up, delta, limit, tag=""):
    act, y, scale = torch.ops._C_ascend.lora_add_swiglu_quant_fused(gate_up, delta, limit)
    batch, w = gate_up.shape[0], gate_up.shape[1] // 2
    assert act.shape == (batch, w) and act.dtype == gate_up.dtype
    assert y.shape == (batch, w) and y.dtype == torch.int8
    assert scale.shape == (batch,) and scale.dtype == torch.float32

    ref_act, ref_scale, ref_y = _oracle(gate_up, delta, limit)

    # act: bf16/fp16 of the fp32 oracle, +-1 dtype ulp of slack for sigmoid drift
    err = (act.float() - ref_act.to(gate_up.dtype).float()).abs().max().item()
    assert err < ACT_TOL, f"{tag}: act max_err={err:.3e}"

    # scale: order-free max reduce, only the division form may differ
    assert torch.allclose(scale, ref_scale, rtol=1e-3, atol=1e-7), (
        f"{tag}: scale mismatch, max={(scale - ref_scale).abs().max()}"
    )

    # y payload: exact double-rounded oracle except +-1 at rounding boundaries;
    # zero-max rows hold device garbage by contract (scale is 0, see the header)
    valid = ref_scale > 0
    if bool(valid.any()):
        d = (y.float() - ref_y)[valid].abs()
        assert d.max().item() <= PAYLOAD_MAX_DIFF, f"{tag}: y off by >1"
        frac = (d > 0).float().mean().item()
        assert frac < PAYLOAD_MAX_MISMATCH_FRAC, f"{tag}: y mismatch frac={frac:.4f}"
        assert y[valid].min().item() >= -127, f"{tag}: y overflowed the int8 range"

    # the real contract: dequantized output tracks the fp32 activations within
    # one quant step on every row, including zero-max rows (garbage * 0 == 0)
    deq = y.float() * scale.unsqueeze(1)
    bound = DEQUANT_STEP_FRAC * ref_scale.unsqueeze(1) + DEQUANT_ABS_SLACK
    assert (deq - ref_act).abs().le(bound).all(), f"{tag}: dequant out of bound"
    return act, y, scale


@pytest.mark.parametrize("width", WIDTH_SWEEP)
@npu_only
def test_width_sweep(width):
    gate_up, delta = _make_inputs(32, width, torch.bfloat16, seed=width)
    _check(gate_up, delta, 0.0, tag=f"W={width}")


@pytest.mark.parametrize("limit", [0.0, 2.0])
@pytest.mark.parametrize("with_delta", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@npu_only
def test_dtypes_delta_limit(dtype, with_delta, limit):
    # limit 0.75 saturates most of the N(0, 0.495) mass, 2.0 clips the tails;
    # without delta the kernel runs its hasDelta=0 branch (no inQueueDelta_)
    gate_up, delta = _make_inputs(16, 1024, dtype, seed=77, with_delta=with_delta)
    _check(gate_up, delta, limit, tag=f"{dtype} delta={with_delta} limit={limit}")


@pytest.mark.parametrize("batch", BATCH_SWEEP)
@npu_only
def test_batch_sweep(batch):
    # W=512 -> rowsPerTile 16; numTokensPerCore = ceil(batch / aiv_num) splits
    # the batch across blocks, block tails exercise partial tiles
    gate_up, delta = _make_inputs(batch, 512, torch.bfloat16, seed=batch)
    _check(gate_up, delta, 0.0, tag=f"B={batch}")


@pytest.mark.parametrize("batch", [769, 1024])
@npu_only
def test_multi_tile_blocks(batch):
    # 1024 > 16 * 64 guarantees numTokensPerCore > rowsPerTile(512) = 16 on
    # any part with <= 64 AIV cores, so blocks run their tile loop more than
    # once; 769 does the same on 48-core parts
    gate_up, delta = _make_inputs(batch, 512, torch.bfloat16, seed=batch)
    _check(gate_up, delta, 0.0, tag=f"B={batch} multi-tile")


@npu_only
def test_delta_zeros_bitwise_equal_none():
    # adding 0.0 in fp32 must not perturb a single bit vs the hasDelta=0 branch
    gate_up, _ = _make_inputs(16, 512, torch.bfloat16, seed=5)
    zeros = torch.zeros_like(gate_up)
    a1, y1, s1 = torch.ops._C_ascend.lora_add_swiglu_quant_fused(gate_up, None, 0.0)
    a2, y2, s2 = torch.ops._C_ascend.lora_add_swiglu_quant_fused(gate_up, zeros, 0.0)
    assert torch.equal(a1, a2) and torch.equal(y1, y2) and torch.equal(s1, s2)


@npu_only
def test_determinism_two_launches():
    gate_up, delta = _make_inputs(64, 1024, torch.bfloat16, seed=3)
    for limit in (0.0, 2.0):
        r1 = torch.ops._C_ascend.lora_add_swiglu_quant_fused(gate_up, delta, limit)
        r2 = torch.ops._C_ascend.lora_add_swiglu_quant_fused(gate_up, delta, limit)
        assert all(torch.equal(x, z) for x, z in zip(r1, r2)), f"non-deterministic output, limit={limit}"


@npu_only
def test_zero_activation_rows():
    # a token with an all-zero gate half has silu(0) = 0 -> whole act row 0:
    # scale must be exactly 0 and the row must dequantize to exactly 0 no
    # matter what int8 bytes the div-by-zero recip left in y
    gate_up, delta = _make_inputs(8, 512, torch.bfloat16, seed=11)
    gate_up[:3, : gate_up.shape[1] // 2] = 0.0
    delta[:3, : gate_up.shape[1] // 2] = 0.0
    act, y, scale = _check(gate_up, delta, 0.0, tag="zero rows")
    assert torch.equal(scale[:3], torch.zeros(3, device=DEV, dtype=torch.float32))
    assert torch.equal(act[:3], torch.zeros_like(act[:3]))
    assert torch.equal(y[:3].float() * scale[:3, None], torch.zeros(3, 512, device=DEV))


@npu_only
def test_parity_unfused_production_path():
    # the fused epilogue must reproduce what quant_moe.py does without it:
    # bf16 clamp -> npu_swiglu -> per-row absmax/127 dynamic quant.
    # Also the orientation guard: a wrong silu half shows up here as O(1) error.
    gate_up, delta = _make_inputs(16, 512, torch.bfloat16, seed=23)
    limit = 2.0
    act, _, scale = _check(gate_up, delta, limit, tag="parity")

    gu = (gate_up.float() + delta.float()).bfloat16()
    g, u = gu.chunk(2, dim=-1)
    g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    act_ref = torch_npu.npu_swiglu(torch.cat((g, u), dim=-1))
    assert torch.allclose(act.float(), act_ref.float(), rtol=2e-2, atol=2e-2)

    scale_ref = act_ref.float().abs().amax(dim=1) / 127.0
    assert torch.allclose(scale, scale_ref, rtol=2e-2, atol=1e-6)


@npu_only
def test_empty_batch():
    # binding returns the shaped outputs without launching the kernel
    gate_up = torch.empty(0, 1024, device=DEV, dtype=torch.bfloat16)
    act, y, scale = torch.ops._C_ascend.lora_add_swiglu_quant_fused(gate_up, None, 0.0)
    assert act.shape == (0, 512) and act.dtype == torch.bfloat16
    assert y.shape == (0, 512) and y.dtype == torch.int8
    assert scale.shape == (0,) and scale.dtype == torch.float32


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda gu: gu.float(), "bf16 or fp16"),
        (lambda gu: gu.unsqueeze(0), "2-D"),
        (lambda gu: gu.t(), "contiguous"),
        (lambda gu: gu.new_empty(gu.shape[0], 129), "must be even"),
        (lambda gu: torch.empty(gu.shape[0], 8208, device=DEV, dtype=gu.dtype), "W must be in"),
    ],
)
@npu_only
def test_gate_up_rejections(mutate, match):
    gate_up, _ = _make_inputs(4, 512, torch.bfloat16, seed=1)
    with pytest.raises(RuntimeError, match=match):
        torch.ops._C_ascend.lora_add_swiglu_quant_fused(mutate(gate_up), None, 0.0)


@pytest.mark.parametrize(
    "delta_fn, match",
    [
        (lambda gu: torch.zeros_like(gu[:, : gu.shape[1] // 2]), "delta shape"),
        (lambda gu: torch.zeros_like(gu).float(), "delta dtype"),
        # right shape and dtype but strided rows: the binding checks shape and
        # dtype before contiguity, so this must be a same-shape non-contiguous view
        (
            lambda gu: torch.zeros(gu.shape[0], gu.shape[1] + 16, device=DEV, dtype=gu.dtype)[:, : gu.shape[1]],
            "delta must be contiguous",
        ),
    ],
)
@npu_only
def test_delta_rejections(delta_fn, match):
    gate_up, _ = _make_inputs(4, 512, torch.bfloat16, seed=1)
    with pytest.raises(RuntimeError, match=match):
        torch.ops._C_ascend.lora_add_swiglu_quant_fused(gate_up, delta_fn(gate_up), 0.0)


# widths not a multiple of 64 must raise at the binding, never reach the kernel.


@pytest.mark.parametrize("width", [8, 63, 80, 2000])
@npu_only
def test_illegal_width_rejected(width):
    gate_up, delta = _make_inputs(8, width, torch.bfloat16, seed=width)
    with pytest.raises(RuntimeError, match="multiple of 64"):
        torch.ops._C_ascend.lora_add_swiglu_quant_fused(gate_up, delta, 0.0)


# End-to-end consistency of the W8A8 MoE LoRA paths: the aux-stream overlap
# variants (shrink_and_expand for the non-sharded path, shrink_only for fully-sharded TP) must
# produce the same down_out as the sequential path on the same batch. The
# grouped matmuls are einsum fakes; the quant, the LoRA kernels and the fused
# swiglu-quant epilogue are real.

OV_ROWS, OV_E, OV_L, OV_R, OV_K, OV_I, OV_H = 8, 2, 2, 16, 128, 64, 96
# gate_up width = 2 * OV_I = 128 -> (128 // 2) % 64 == 0: fused epilogue eligible


def _fake_grouped_matmul(*, x, weight, scale, per_token_scale, group_list, output_dtype, **kwargs):
    """Deterministic per-group dequant matmul standing in for the aclnn gmm."""
    q = x[0].float()
    ps = per_token_scale[0].float().reshape(q.shape[0], 1)
    w = weight[0].float()
    s = scale[0].float()
    out = torch.zeros(q.shape[0], w.shape[-2], dtype=torch.float32, device=q.device)
    start = 0
    for e, cnt in enumerate(group_list.tolist()):
        cnt = int(cnt)
        if cnt:
            rows = slice(start, start + cnt)
            out[rows] = (q[rows] * ps[rows]) @ (w[e] * s[e].unsqueeze(1)).transpose(0, 1)
        start += cnt
    return [out.to(output_dtype)]


def _fake_grouped_matmul_gmm2(
    *, hidden_states, weight, weight_scale, per_token_scale, group_list, input_dtype, **kwargs
):
    q = hidden_states.float()
    ps = per_token_scale.float().reshape(q.shape[0], 1)
    w = weight[0].float()
    s = weight_scale[0].float()
    out = torch.zeros(q.shape[0], w.shape[-2], dtype=torch.float32, device=q.device)
    start = 0
    for e, cnt in enumerate(group_list.tolist()):
        cnt = int(cnt)
        if cnt:
            rows = slice(start, start + cnt)
            out[rows] = (q[rows] * ps[rows]) @ (w[e] * s[e].unsqueeze(1)).transpose(0, 1)
        start += cnt
    return out.to(input_dtype)


def _make_overlap_weights():
    w1 = torch.randint(-4, 5, (OV_E, 2 * OV_I, OV_K), device=DEV, dtype=torch.int8)
    w2 = torch.randint(-4, 5, (OV_E, OV_H, OV_I), device=DEV, dtype=torch.int8)
    return MoEWeights(
        w1=[w1],
        w2=[w2],
        w1_scale=[torch.rand(OV_E, 2 * OV_I, device=DEV) * 0.02],
        w2_scale=[torch.rand(OV_E, OV_H, device=DEV) * 0.02],
    )


def _make_overlap_context(fully_sharded: bool) -> SimpleNamespace:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._no_lora_cpu = torch.tensor(False, dtype=torch.bool)
    wrapper._lora_custom_ops = True
    wrapper._token_lora_indices = torch.tensor([0, 0, 1, 1, -1, 0, 1, -1], dtype=torch.long, device=DEV)
    wrapper.indices_len = [OV_ROWS, OV_ROWS]
    scale = 0.05
    return SimpleNamespace(
        punica_wrapper=wrapper,
        adapter_enabled=torch.ones(OV_L + 1, dtype=torch.int32, device=DEV),
        w13_lora_a_stacked=tuple(
            (torch.randn(OV_L, OV_E, OV_R, OV_K, device=DEV) * scale).bfloat16() for _ in range(2)
        ),
        w13_lora_b_stacked=tuple(
            (torch.randn(OV_L, OV_E, OV_I, OV_R, device=DEV) * scale).bfloat16() for _ in range(2)
        ),
        w2_lora_a_stacked=((torch.randn(OV_L, OV_E, OV_R, OV_I, device=DEV) * scale).bfloat16(),),
        w2_lora_b_stacked=((torch.randn(OV_L, OV_E, OV_H, OV_R, device=DEV) * scale).bfloat16(),),
        fully_sharded=fully_sharded,
        use_ep=False,
        top_k=1,
        tp_size=1,
        tp_rank=0,
    )


def _make_overlap_input(lora_context, weights, topk_scales) -> MoEMlpComputeInput:
    return MoEMlpComputeInput(
        hidden_states=(torch.randn(OV_ROWS, OV_K, device=DEV) * 0.3).bfloat16(),
        group_list=torch.tensor([4, 4], dtype=torch.int64, device=DEV),
        group_list_type=1,
        dynamic_scale=None,
        topk_scales=topk_scales,
        weights=weights,
        quant=MoEQuantParams(quant_type=QuantType.W8A8),
        fusion=True,
        activation="silu",
        expanded_row_idx=torch.arange(OV_ROWS, dtype=torch.int32, device=DEV),
        topk_ids=torch.tensor([[0], [0], [0], [0], [1], [1], [1], [1]], dtype=torch.int32, device=DEV),
        lora_context=lora_context,
    )


def _run_w8a8_lora_path(mlp_input, comm_type=MoECommType.ALLGATHER) -> tuple[torch.Tensor, str | None]:
    chosen: dict = {}

    def _eligible_spy(*args, **kwargs):
        chosen["variant"] = _lora_overlap_eligible(*args, **kwargs)
        return chosen["variant"]

    with (
        patch(f"{QUANT_MOE}._EXTRA_CTX") as extra_ctx,
        patch(f"{QUANT_MOE}.get_current_vllm_config_or_none", return_value=None),
        patch(f"{QUANT_MOE}.torch_npu.npu_grouped_matmul", _fake_grouped_matmul),
        patch("vllm_ascend.device.device_op.DeviceOperator.npu_grouped_matmul_gmm2", _fake_grouped_matmul_gmm2),
        patch(f"{QUANT_MOE}._lora_overlap_eligible", _eligible_spy),
        patch("vllm_ascend.lora.punica_npu.get_tensor_model_parallel_world_size", return_value=1),
    ):
        extra_ctx.moe_comm_type = comm_type
        out, _ = quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)
    torch.npu.synchronize()
    return out, chosen["variant"]


@pytest.fixture
def native_lora_overlap_dispatch():
    torch.ops._C_ascend.set_lora_gmm_work_threshold(128 * 1024 * 1024)
    torch.ops._C_ascend.set_lora_fast_kernel_enabled(True)


@pytest.mark.parametrize("with_topk_scales", [False, True])
@npu_only
def test_overlap_variants_match_sequential_path(monkeypatch, with_topk_scales, native_lora_overlap_dispatch) -> None:
    """The shrink_and_expand and shrink_only overlap modes must match the
    sequential path.

    with_topk_scales=False keeps the fused swiglu-quant epilogue eligible
    (all three paths fuse); True disables it (all three take the unfused
    activation + quant route).
    """
    from vllm_ascend import envs

    torch.manual_seed(61)
    topk_scales = torch.rand(OV_ROWS, 1, device=DEV, dtype=torch.float32) if with_topk_scales else None
    weights = _make_overlap_weights()

    for fully_sharded, variant in ((False, "shrink_and_expand"), (True, "shrink_only")):
        ctx = _make_overlap_context(fully_sharded)
        mlp_input = _make_overlap_input(ctx, weights, topk_scales)
        outs = {}
        for overlap in (0, 1):
            monkeypatch.setattr(envs, "VLLM_ASCEND_LORA_MOE_OVERLAP", overlap)
            outs[overlap], chosen = _run_w8a8_lora_path(mlp_input)
            assert chosen == (variant if overlap else None), chosen
        err = (outs[0].float() - outs[1].float()).abs().max().item()
        assert err < 2e-2, f"{variant} overlap vs sequential: max_err={err}"


@npu_only
def test_w8a8_ep_alltoall_matches_allgather_on_a2(monkeypatch, native_lora_overlap_dispatch) -> None:
    """Run native LoRA on the same rank-local rows from both EP layouts."""
    from vllm_ascend import envs

    ctx = _make_overlap_context(fully_sharded=False)
    ctx.use_ep = True
    ctx.ep_rank = 1
    ctx.dp_size = 1
    ctx.local_num_experts = OV_E
    slots = ctx.punica_wrapper.token_lora_indices.clone()
    mlp_input = _make_overlap_input(ctx, _make_overlap_weights(), None)
    mlp_input = replace(mlp_input, topk_ids=mlp_input.topk_ids + OV_E)
    monkeypatch.setattr(envs, "VLLM_ASCEND_LORA_MOE_OVERLAP", 0)
    gathered, overlap = _run_w8a8_lora_path(mlp_input)
    assert overlap is None

    ctx.exchanged_lora_indices = slots
    exchanged, overlap = _run_w8a8_lora_path(
        replace(mlp_input, expanded_row_idx=None, topk_ids=None), MoECommType.ALLTOALL
    )
    assert overlap is None
    torch.testing.assert_close(exchanged, gathered, rtol=0, atol=0)
