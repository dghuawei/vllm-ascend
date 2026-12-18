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
"""Extensible quantized MoE LoRA execution for Ascend.

Each quantization scheme registers the dispatch policy and MLP implementation
needed to preserve floating-point LoRA boundaries around quantized base expert
matmuls. The token dispatcher and the common MoE MLP entry therefore do not
need scheme-specific dtype checks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import torch
import torch_npu
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend import envs
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.lora.fused_moe import (
    _recover_moe_lora_routing_all2all,
    moe_lora_apply_w2,
    moe_lora_apply_w13,
)
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

QuantMoELoRAApply: TypeAlias = Callable[["MoEMlpComputeInput", Any], tuple[torch.Tensor, "torch.npu.Event | None"]]
QuantMoELoRAActivationValidator: TypeAlias = Callable[[torch.Tensor, torch.Tensor | None], None]

_AUX_STREAM: torch.npu.Stream | None = None
_DELTA_BUFS: dict[tuple, torch.Tensor] = {}
_SWIGLU_HALF_WIDTH_ALIGNMENT = 64
_SWIGLU_MAX_HALF_WIDTH = 4096


def _lora_aux_stream() -> torch.npu.Stream:
    global _AUX_STREAM
    if _AUX_STREAM is None:
        _AUX_STREAM = torch.npu.Stream()
    return _AUX_STREAM


def _lora_delta_buffer(rows, width, dtype, device) -> torch.Tensor:
    """Cache a full-width destination for shrink-and-expand overlap."""
    key = (rows, width, dtype, device)
    buf = _DELTA_BUFS.get(key)
    if buf is None:
        buf = torch.empty((rows, width), dtype=dtype, device=device)
        _DELTA_BUFS[key] = buf
    return buf


def _lora_overlap_eligible(lora_context, comm_type, num_tokens: int) -> str | None:
    """Choose which LoRA operations to put on the auxiliary stream."""
    if not envs.VLLM_ASCEND_LORA_MOE_OVERLAP or comm_type != MoECommType.ALLGATHER:
        return None
    if not getattr(lora_context.punica_wrapper, "_lora_custom_ops", False):
        return None
    # Overlap vector LoRA work with the base matmuls. Keep LoRA grouped
    # matmul on the main stream, where it shares the cube cores.
    if getattr(lora_context.punica_wrapper, "_use_torch_ops", False):
        return None
    for a, b in (
        (lora_context.w13_lora_a_stacked, lora_context.w13_lora_b_stacked),
        (lora_context.w2_lora_a_stacked, lora_context.w2_lora_b_stacked),
    ):
        if a[0].shape[1] != b[0].shape[1]:
            return None
        rank, width = a[0].shape[-2:]
        if torch.ops._C_ascend.lora_prefers_gmm(num_tokens, width, rank):
            return None
    if getattr(lora_context, "fully_sharded", False):
        return "shrink_only"
    return "shrink_and_expand"


@dataclass(frozen=True)
class QuantMoELoRAImpl:
    apply: QuantMoELoRAApply
    validate_activation_input: QuantMoELoRAActivationValidator | None


_QUANT_MOE_LORA_IMPLS: dict[QuantType, QuantMoELoRAImpl] = {}


def register_quant_moe_lora_impl(
    quant_type: QuantType,
    *,
    validate_activation_input: QuantMoELoRAActivationValidator | None = None,
):
    """Register one quantized MoE LoRA implementation."""

    def decorator(apply: QuantMoELoRAApply) -> QuantMoELoRAApply:
        if quant_type in _QUANT_MOE_LORA_IMPLS:
            raise ValueError(f"Quantized MoE LoRA implementation already registered for {quant_type}.")
        _QUANT_MOE_LORA_IMPLS[quant_type] = QuantMoELoRAImpl(
            apply=apply,
            validate_activation_input=validate_activation_input,
        )
        return apply

    return decorator


def _get_quant_moe_lora_impl(quant_type: QuantType) -> QuantMoELoRAImpl:
    impl = _QUANT_MOE_LORA_IMPLS.get(quant_type)
    if impl is None:
        supported = ", ".join(item.name for item in _QUANT_MOE_LORA_IMPLS)
        raise NotImplementedError(
            "Ascend quantized MoE LoRA has no implementation registered for "
            f"{quant_type.name}. Registered quant types: {supported or 'none'}."
        )
    return impl


def quant_apply_mlp_with_moe_lora(
    *,
    mlp_compute_input: MoEMlpComputeInput,
    quant_method=None,
) -> tuple[torch.Tensor, torch.npu.Event | None]:
    """Dispatch an active quantized MoE LoRA batch to its backend."""
    return _get_quant_moe_lora_impl(mlp_compute_input.quant.quant_type).apply(mlp_compute_input, quant_method)


def validate_quant_moe_lora_activation_input(
    *,
    quant_type: QuantType,
    hidden_states: torch.Tensor,
    dynamic_scale: torch.Tensor | None,
) -> None:
    """Validate activations before quantized MoE LoRA prepare/dispatch."""
    impl = _get_quant_moe_lora_impl(quant_type)
    if impl.validate_activation_input is not None:
        impl.validate_activation_input(hidden_states, dynamic_scale)


def _apply_moe_activation(
    gate_up_out: torch.Tensor,
    activation: str | None,
    swiglu_limit: float,
    swiglu_alpha: float,
    swiglu_beta: float,
) -> torch.Tensor:
    """Match the activation semantics of the common unquantized MoE path."""
    act_name = getattr(activation, "value", activation)
    if activation == MoEActivation.SWIGLUOAI:
        from vllm_ascend.ops.activation import AscendSwigluOAIAndMul

        return AscendSwigluOAIAndMul.swiglu_oai_forward(gate_up_out)
    if act_name == "swigluoai_uninterleave":
        return torch_npu.npu_clipped_swiglu(
            gate_up_out,
            interleaved=False,
            alpha=swiglu_alpha,
            limit=swiglu_limit,
            bias=swiglu_beta,
        )
    if activation == MoEActivation.SWIGLUSTEP:
        from vllm_ascend.ops.activation import AscendSwigluStepAndMul

        return AscendSwigluStepAndMul.swiglustep_forward(gate_up_out, limit=swiglu_limit or 7.0)
    if activation in (MoEActivation.GELU, MoEActivation.GELU_TANH):
        gate, up = gate_up_out.chunk(2, dim=-1)
        approximate = "tanh" if activation == MoEActivation.GELU_TANH else "none"
        return torch.nn.functional.gelu(gate, approximate=approximate) * up
    if swiglu_limit > 0:
        gate, up = gate_up_out.chunk(2, dim=-1)
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        gate_up_out = torch.cat((gate, up), dim=-1)
    return torch_npu.npu_swiglu(gate_up_out)


def _fused_w13_epilogue_eligible(mlp_compute_input, lora_context, gate_up_out: torch.Tensor) -> bool:
    if not getattr(lora_context.punica_wrapper, "_lora_custom_ops", False):
        return False
    if mlp_compute_input.topk_scales is not None:
        return False
    if (
        gate_up_out.ndim != 2
        or not gate_up_out.is_contiguous()
        or gate_up_out.dtype not in (torch.float16, torch.bfloat16)
    ):
        return False
    width = gate_up_out.shape[-1]
    if not (0 < width <= 2 * _SWIGLU_MAX_HALF_WIDTH and width % (2 * _SWIGLU_HALF_WIDTH_ALIGNMENT) == 0):
        return False
    activation = mlp_compute_input.activation
    act_name = getattr(activation, "value", activation)
    if activation in (
        MoEActivation.SWIGLUOAI,
        MoEActivation.SWIGLUSTEP,
        MoEActivation.GELU,
        MoEActivation.GELU_TANH,
    ):
        return False
    return act_name != "swigluoai_uninterleave"


def _quantize_int8(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm_ascend.device.device_op import DeviceOperator

    return DeviceOperator.npu_dynamic_quant(
        hidden_states=hidden_states,
        dynamic_scale=None,
        act_quant_type=torch.int8,
        use_mxfp_quant=False,
    )


def _activate_w13(mlp_compute_input, gate_up_out, delta):
    """Return the floating-point activation and any fused quantization result."""
    if _fused_w13_epilogue_eligible(mlp_compute_input, mlp_compute_input.lora_context, gate_up_out):
        activated, quantized, scale = torch.ops._C_ascend.lora_add_swiglu_quant_fused(
            gate_up_out, delta, mlp_compute_input.swiglu_limit
        )
        return activated, (quantized, scale)

    if delta is not None:
        gate_up_out += delta
    activated = _apply_moe_activation(
        gate_up_out,
        mlp_compute_input.activation,
        mlp_compute_input.swiglu_limit,
        mlp_compute_input.swiglu_alpha,
        mlp_compute_input.swiglu_beta,
    )
    if mlp_compute_input.topk_scales is not None:
        activated *= mlp_compute_input.topk_scales
    return activated, None


@dataclass(frozen=True, slots=True)
class _LaunchedLoRA:
    ready: torch.npu.Event
    delta: torch.Tensor | None = None
    shrink_buffers: tuple[list[torch.Tensor], bool] | None = None


class _OverlappedMoELoRA:
    """Schedule both projections with one AllGather row index."""

    def __init__(self, mlp_compute_input: MoEMlpComputeInput, overlap_mode: str, main: torch.npu.Stream):
        self.mlp = mlp_compute_input
        self.context = mlp_compute_input.lora_context
        self.main = main
        self.aux = _lora_aux_stream()
        self.shrink_only = overlap_mode == "shrink_only"
        self.combined_idx = None

    def _apply(self, y, x, lora_a, lora_b, **kwargs):
        return self.context.punica_wrapper.add_lora_fused_moe(
            y=y,
            x=x,
            lora_a_stacked=lora_a,
            lora_b_stacked=lora_b,
            adapter_enabled=self.context.adapter_enabled,
            fully_sharded=self.shrink_only,
            group_list=self.mlp.group_list,
            group_list_type=self.mlp.group_list_type,
            combined_idx=self.combined_idx,
            **kwargs,
        )

    def start(self, x, lora_a, lora_b) -> _LaunchedLoRA:
        from vllm_ascend.lora.fused_moe import _build_combined_lora_idx_allgather

        input_ready = self.main.record_event()
        with torch.npu.stream(self.aux):
            self.aux.wait_event(input_ready)
            if self.combined_idx is None:
                self.combined_idx = _build_combined_lora_idx_allgather(
                    self.context, self.mlp.expanded_row_idx, self.mlp.topk_ids
                )
            if self.shrink_only:
                buffers = self._apply(x, x, lora_a, lora_b, phase="shrink")
                return _LaunchedLoRA(self.aux.record_event(), shrink_buffers=buffers)

            width = sum(b.shape[-2] for b in lora_b)
            delta = _lora_delta_buffer(x.shape[0], width, self.mlp.hidden_states.dtype, x.device)
            # The fast expand writes inactive rows as zero. BGMV clears its
            # target slices before accumulating. The slices cover this buffer.
            self._apply(delta, x, lora_a, lora_b, add_inputs=False)
            return _LaunchedLoRA(self.aux.record_event(), delta=delta)

    def finish(
        self, launched: _LaunchedLoRA, output, x, lora_a, lora_b, *, down_projection=False
    ) -> torch.Tensor | None:
        self.main.wait_event(launched.ready)
        if launched.delta is not None:
            return launched.delta

        # The final TP reduction can complete the down projection's partial
        # LoRA sum. Gate/up still gathers rank shards before expanding.
        offset = lora_b[0].shape[-2] * self.context.tp_rank if down_projection else 0
        partial_expand = down_projection and getattr(self.context, "tp_size", 1) > 1
        self._apply(
            output,
            x,
            lora_a,
            lora_b,
            phase="expand",
            shrink_buffers=launched.shrink_buffers,
            partial_expand=partial_expand,
            offset=offset,
        )
        return None


def _validate_dynamic_int8_activations(
    hidden_states: torch.Tensor,
    dynamic_scale: torch.Tensor | None,
) -> None:
    if dynamic_scale is not None or hidden_states.dtype == torch.int8:
        raise NotImplementedError("Dynamic INT8 MoE LoRA requires unquantized activations before expert routing.")


@register_quant_moe_lora_impl(
    QuantType.W8A8,
    validate_activation_input=_validate_dynamic_int8_activations,
)
def _apply_dynamic_int8_moe_lora(
    mlp_compute_input: MoEMlpComputeInput,
    quant_method=None,
) -> tuple[torch.Tensor, torch.npu.Event | None]:
    """Run INT8 base experts and inject LoRA at BF16/FP16 boundaries."""
    comm_type = _EXTRA_CTX.moe_comm_type
    if comm_type not in {MoECommType.ALLGATHER, MoECommType.ALLTOALL}:
        raise NotImplementedError(
            "Ascend quantized MoE LoRA currently supports the AllGather TP and AlltoAll EP paths; "
            "MC2 and FusedMC2 are unsupported."
        )
    lora_context = mlp_compute_input.lora_context
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is not None and vllm_config.parallel_config.enable_eplb:
        raise NotImplementedError("Ascend quantized MoE LoRA does not support EPLB.")
    if getattr(lora_context, "fully_sharded", False) and getattr(lora_context, "use_ep", False):
        raise NotImplementedError("Fully-sharded MoE LoRA requires tensor parallelism without expert parallelism.")

    hidden_states = mlp_compute_input.hidden_states
    if mlp_compute_input.dynamic_scale is not None or hidden_states.dtype == torch.int8:
        raise AssertionError(
            "Quantized MoE LoRA requires BF16/FP16 routed activations. "
            "Dispatch-side quantization must be disabled for LoRA batches."
        )
    if comm_type == MoECommType.ALLGATHER and (
        mlp_compute_input.expanded_row_idx is None or mlp_compute_input.topk_ids is None
    ):
        raise AssertionError("Quantized MoE LoRA requires AllGather routing metadata (expanded_row_idx and topk_ids).")
    if hidden_states.shape[0] == 0:
        # An EP rank may receive no routed tokens. Keep participating in the
        # surrounding AlltoAll collectives, but avoid empty-tensor NPU kernels.
        return hidden_states, torch.npu.current_stream().record_event()

    from vllm_ascend.device.device_op import DeviceOperator

    # Weights are carried by the routed-expert layer since the MoE MLP refactor;
    # fall back to the payload for direct callers/tests that still build it.
    if quant_method is not None and mlp_compute_input.layer is not None:
        weights = quant_method.get_mlp_weights(mlp_compute_input.layer)
    else:
        weights = mlp_compute_input.weights
    if weights.w1_scale_bias is not None or weights.w2_scale_bias is not None:
        raise NotImplementedError("Quantized MoE LoRA does not support fused scale-bias.")
    if weights.w1_offset is not None or weights.w2_offset is not None:
        raise NotImplementedError("Quantized MoE LoRA does not support antiquant offsets.")
    if weights.w1_scale is None or weights.w2_scale is None:
        raise AssertionError("Quantized MoE LoRA requires w1 and w2 weight scales.")

    w1 = weights.w1 if isinstance(weights.w1, list) else [weights.w1]
    w2 = weights.w2 if isinstance(weights.w2, list) else [weights.w2]
    w1_scale = weights.w1_scale if isinstance(weights.w1_scale, list) else [weights.w1_scale]
    w2_scale = weights.w2_scale if isinstance(weights.w2_scale, list) else [weights.w2_scale]
    if not all(len(values) == 1 for values in (w1, w2, w1_scale, w2_scale)):
        raise NotImplementedError("Quantized MoE LoRA does not support per-expert tensor lists.")

    group_list = mlp_compute_input.group_list
    group_list_type = mlp_compute_input.group_list_type
    input_dtype = hidden_states.dtype
    main = torch.npu.current_stream()

    overlap_mode = (
        _lora_overlap_eligible(lora_context, comm_type, hidden_states.shape[0]) if group_list_type == 1 else None
    )
    overlap = None
    if overlap_mode is not None:
        overlap = _OverlappedMoELoRA(mlp_compute_input, overlap_mode, main)
        w13_lora = lora_context.w13_lora_a_stacked, lora_context.w13_lora_b_stacked
        w13 = overlap.start(hidden_states, *w13_lora)

    quantized_input, input_scale = _quantize_int8(hidden_states)
    gate_up_out = torch_npu.npu_grouped_matmul(
        x=[quantized_input],
        weight=w1,
        scale=[w1_scale[0].to(w2_scale[0].dtype)],
        per_token_scale=[input_scale],
        split_item=2,
        group_type=0,
        group_list=group_list,
        group_list_type=group_list_type,
        output_dtype=input_dtype,
    )[0]

    if overlap is not None:
        delta13 = overlap.finish(w13, gate_up_out, hidden_states, *w13_lora)
    else:
        lora_group_list = group_list
        if comm_type == MoECommType.ALLGATHER:
            from vllm_ascend.lora.fused_moe import _build_combined_lora_idx_allgather

            lora_context.combined_lora_idx_allgather = _build_combined_lora_idx_allgather(
                lora_context, mlp_compute_input.expanded_row_idx, mlp_compute_input.topk_ids
            )
            lora_routing = None
            if getattr(lora_context, "use_ep", False) and group_list_type == 1:
                from vllm_ascend.lora.fused_moe import _pad_allgather_lora_groups

                lora_group_list = _pad_allgather_lora_groups(group_list, hidden_states.shape[0])
        else:
            lora_routing = _recover_moe_lora_routing_all2all(lora_context, group_list=group_list)
        delta13 = moe_lora_apply_w13(
            lora_context,
            gate_up_out=gate_up_out,
            hidden_states=hidden_states,
            lora_routing=lora_routing,
            group_list=lora_group_list,
            group_list_type=group_list_type,
        )

    activated, activation_quant = _activate_w13(mlp_compute_input, gate_up_out, delta13)
    if overlap is not None:
        w2_lora = lora_context.w2_lora_a_stacked, lora_context.w2_lora_b_stacked
        w2_update = overlap.start(activated, *w2_lora)
    # When activation and quantization are separate, w2 LoRA can start before
    # quantization. It consumes the floating-point activation.
    if activation_quant is None:
        activation_quant = _quantize_int8(activated)
    quantized_activated, activated_scale = activation_quant

    before_gmm2_evt = main.record_event()
    down_out = DeviceOperator.npu_grouped_matmul_gmm2(
        hidden_states=quantized_activated,
        weight=w2,
        weight_scale=w2_scale,
        per_token_scale=activated_scale,
        group_list=group_list,
        group_list_type=group_list_type,
        input_dtype=input_dtype,
        act_quant_type=torch.int8,
        weight_quant_type=None,
        scale_type=None,
        per_token_scale_type=None,
        use_bf16=input_dtype == torch.bfloat16,
        use_mxfp_quant=False,
        bias=None,
        fallback_output_dtype=w2_scale[0].dtype,
        mxfp_quant_dtype=None,
    )

    if overlap is not None:
        delta2 = overlap.finish(w2_update, down_out, activated, *w2_lora, down_projection=True)
        if delta2 is not None:
            down_out += delta2
    else:
        moe_lora_apply_w2(
            lora_context,
            down_out=down_out,
            silu_out=activated,
            lora_routing=lora_routing,
            group_list=lora_group_list,
            group_list_type=group_list_type,
        )
    return down_out, before_gmm2_evt


__all__ = [
    "quant_apply_mlp_with_moe_lora",
    "register_quant_moe_lora_impl",
    "validate_quant_moe_lora_activation_input",
]
