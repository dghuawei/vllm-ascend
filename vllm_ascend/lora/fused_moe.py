#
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
#
"""Ascend MoE LoRA wrapper and routed-token mapping helpers.

The wrapper reuses upstream weight allocation, loading, and TP/EP slicing but
publishes the resulting LoRA context through Ascend's MoERunner pipeline rather
than the GPU modular kernel. Unquantized LoRA keeps the existing AllGather and
AlltoAll implementations. Quantized backends inject deltas at their floating
point GMM boundaries; the first implementation supports W8A8_DYNAMIC with
AllGather execution in both TP-only and expert-parallel deployments (local
expert mapping), plus AlltoAll EP execution.

Shared experts remain ordinary dense LoRA layers. This module preserves their
module hierarchy and selects a compatible NPU dense expand implementation when
the MoE wrapper is mapped.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import nn
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _get_lora_device
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.utils import vllm_version_is

_MOE_LORA_INDEX_FIELDS = (
    "split_lora_indices",
    "permuted_lora_indices",
    "exchanged_lora_indices",
    "combined_lora_idx_allgather",
)


def has_lora(lora_context) -> bool:
    """Return whether the current batch contains at least one LoRA token."""
    return lora_context is not None and not lora_context.punica_wrapper.no_lora


def reset_lora_indices(lora_context) -> None:
    for field in _MOE_LORA_INDEX_FIELDS:
        if hasattr(lora_context, field):
            delattr(lora_context, field)


def prepare_lora_indices(
    lora_context,
    *,
    num_tokens: int,
    pad_size: int,
    tp_size: int,
    tp_rank: int,
) -> None:
    """Truncate, pad, and TP-split the per-token LoRA index tensor,
    storing the result in ``lora_context.split_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None``.
    """
    token_indices = lora_context.punica_wrapper.token_lora_indices
    token_indices = token_indices[:num_tokens]
    if pad_size > 0:
        token_indices = torch.nn.functional.pad(token_indices, (0, pad_size), value=-1)
    if tp_size > 1:
        lora_context.split_lora_indices = torch.tensor_split(token_indices, tp_size, dim=0)[tp_rank]
    else:
        # use ep for dp without tp.
        lora_context.split_lora_indices = token_indices


def _gather_by_row_permutation(values: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    """
    Sorting int32/int64 keys falls back to AiCpu on Ascend,
    so we cast it in fp32. Result is identical.
    """
    return values[torch.argsort(mapping.reshape(-1).to(torch.float32))]


def preprocess_lora_indices(
    lora_context,
    *,
    topk_ids: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
) -> None:
    """Expand and permute LoRA token indices for the AlltoAll dispatch path.

    Reads ``lora_context.split_lora_indices``, repeats each entry by
    ``topk``, applies the token permutation to align with the dispatched
    hidden states, and stores the result in
    ``lora_context.permuted_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``split_lora_indices`` has been populated.
    """
    split_indices = getattr(lora_context, "split_lora_indices", None)
    if split_indices is None:
        return
    expanded = split_indices.repeat_interleave(topk_ids.shape[1])
    lora_context.permuted_lora_indices = _gather_by_row_permutation(expanded, reversed_permutation_mapping)


def postprocess_lora_indices(
    lora_context,
    *,
    reversed_permutation_mapping: torch.Tensor,
) -> None:
    """Re-permute exchanged LoRA indices to align with the global token
    ordering after ``npu_moe_token_permute`` in the AlltoAll dispatch
    postprocess.

    Reads ``lora_context.exchanged_lora_indices``, applies the
    global permutation, and writes the result back.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``exchanged_lora_indices`` has been populated.
    """
    exchanged = getattr(lora_context, "exchanged_lora_indices", None)
    if exchanged is None:
        return
    lora_context.exchanged_lora_indices = _gather_by_row_permutation(exchanged, reversed_permutation_mapping)


def all2all_lora_indices(
    lora_context,
    *,
    output_splits,
    input_splits,
    ep_group,
) -> None:
    """Exchange permuted LoRA indices across EP ranks via all_to_all.

    Reads ``lora_context.permuted_lora_indices``, performs the all_to_all
    exchange with the given splits and group, and stores the result in
    ``lora_context.exchanged_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``permuted_lora_indices`` has been populated.
    """
    permuted = getattr(lora_context, "permuted_lora_indices", None)
    if permuted is None:
        return
    # Imported lazily: pulling moe_utils at module level drags the ops
    # package __init__ (fused_moe -> prepare_finalize), which re-enters
    # this partially initialised module for prepare_lora_indices.
    from vllm_ascend.ops.fused_moe.moe_utils import async_all_to_all

    lora_dtype = permuted.dtype
    _, exchanged, handle = async_all_to_all(permuted, output_splits, input_splits, ep_group)
    handle.wait()
    lora_context.exchanged_lora_indices = exchanged.to(lora_dtype)


def sync_lora_context(quant_method, lora_context):
    """Push ``lora_context`` onto MoE communication singletons, or clear
    them when ``lora_context`` is ``None``.

    Encapsulates the ``hasattr``/``set_lora_context`` pattern shared by
    setup and teardown so callers just pass the target value.
    """
    if hasattr(_EXTRA_CTX.moe_comm_method, "set_lora_context"):
        _EXTRA_CTX.moe_comm_method.set_lora_context(lora_context)
    if hasattr(quant_method, "set_lora_context"):
        quant_method.set_lora_context(lora_context)


def _assert_ascend_moe_lora_supported(base_layer: nn.Module) -> None:
    vllm_config = get_current_vllm_config_or_none()
    enable_eplb = bool(
        (vllm_config is not None and vllm_config.parallel_config.enable_eplb)
        or getattr(getattr(base_layer, "moe_config", None), "enable_eplb", False)
    )
    if enable_eplb:
        raise AssertionError(
            "Ascend MoE LoRA is incompatible with EPLB "
            "(expert placement and migration do not rearrange per-expert LoRA weights). "
            "Disable --enable-eplb when using MoE LoRA."
        )
    if get_ascend_config().enable_fused_mc2 != 0:
        raise AssertionError(
            "Ascend MoE LoRA cannot patch FusedMC2 path "
            "(dispatch_ffn_combine/mega_moe is a single fused C++ op). "
            "Set additional_config.enable_fused_mc2 to 0."
        )
    if getattr(base_layer, "_shared_experts", None) is not None:
        logger.warning_once(
            "Ascend MoE LoRA: shared_experts detected. Routed-expert LoRA "
            "uses the MoE path; shared-expert LoRA uses dense wrappers with "
            "the compatible NPU expand-slice implementation."
        )


def _ep_allgather_slots(lora_context, num_tokens):
    slots = getattr(lora_context, "gathered_lora_indices", None)
    if getattr(lora_context, "dp_size", 1) > 1 and (
        slots is None or getattr(lora_context.punica_wrapper, "moe_lora_slot_ids", None) is None
    ):
        raise ValueError("AllGather EP LoRA with DP > 1 requires cross-DP adapter coordination and gathered slots.")
    if slots is None:
        slots = getattr(lora_context, "split_lora_indices", None)
        if slots is None:
            slots = lora_context.punica_wrapper.token_lora_indices
        slots = slots[:num_tokens]
        if slots.numel() < num_tokens:
            slots = torch.nn.functional.pad(slots, (0, num_tokens - slots.numel()), value=-1)
    elif slots.numel() != num_tokens:
        raise ValueError("AllGather EP LoRA requires one adapter slot per gathered token.")

    # A shorter replay only overwrites the live prefix of the captured slot
    # buffer. The runner's mask is local; cross-DP slots are padded before gather.
    if getattr(lora_context, "dp_size", 1) == 1 and is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None and padding.shape == slots.shape:
            slots = slots.masked_fill(padding, -1)

    return slots


def _recover_ep_allgather_rows(lora_context, expanded_row_idx, topk_ids):
    """Align rank-local expert IDs and adapter slots with the fixed-size dispatch buffer."""
    slots = _ep_allgather_slots(lora_context, topk_ids.shape[0])
    # Match the contiguous active_expert_range used by AllGather dispatch.
    count = lora_context.local_num_experts
    experts = topk_ids.reshape(-1) - lora_context.ep_rank * count
    expanded = expanded_row_idx.reshape(-1)
    # Sort remote and dropped routes last without changing the graph shape.
    local = (expanded >= 0) & (experts >= 0) & (experts < count)
    order = torch.where(local, expanded, expanded.numel())
    perm = torch.argsort(order.to(torch.float32))
    active = local[perm]
    expert_ids = torch.where(active, experts[perm].long(), 0)
    adapter_slots = torch.where(active, slots[perm // lora_context.top_k], -1)
    return expert_ids, adapter_slots


def _recover_moe_lora_routing_allgather(lora_context, expanded_row_idx, topk_ids):
    """Recover per-permuted-row (expert_id, lora_slot) for the dispatched rows.

    npu_moe_init_routing semantics (verified empirically): ``expanded_row_idx``
    is indexed by the ORIGINAL flat (token, k) position and gives where that
    pair landed in the expert-sorted array -- not the reverse. So recovering
    "which (token, k) pair does sorted row i hold" needs the inverse permutation
    of ``expanded``, not a direct gather by it. ``argsort`` output shape ==
    input shape (value-independent), so this stays graph-capturable -- no
    ``.item()``/data-dependent host sync.

    Under expert parallelism the dispatcher restricts routing to the local
    expert range (``active_expert_range``). Per the npu_moe_init_routing_v2
    contract (row_idx_type=0): active pairs keep their compacted destination
    row in ``[0, available)`` while inactive pairs are filled with -1, and
    the tail rows of the static (num_tokens * top_k)-row tensors are
    undefined. Recovery therefore (a) pushes inactive pairs past the valid
    destination range before ``argsort`` so the first entries of the inverse
    still map dispatched row -> original pair, and (b) converts global expert
    ids to this rank's local ids, disabling LoRA on rows whose pair routed
    to another rank (including the undefined tail) via the -1 slot sentinel.
    """
    if getattr(lora_context, "use_ep", False):
        return _recover_ep_allgather_rows(lora_context, expanded_row_idx, topk_ids)

    top_k = lora_context.top_k
    dest = expanded_row_idx.reshape(-1).to(torch.long)
    num_pairs = dest.numel()
    active = dest >= 0
    # Keys keep active destinations in [0, available) and push inactive
    # pairs beyond num_pairs (distinct keys -> deterministic argsort), so
    # inv maps dispatched rows to their original pairs and every undefined
    # tail row lands on an inactive pair that is masked out below.
    keys = torch.where(active, dest, num_pairs + torch.arange(num_pairs, device=dest.device))
    # again sorting issue with fallback to AiCPU
    inv = torch.argsort(keys.to(torch.float32))
    expert_per_row = topk_ids.reshape(-1)[inv].to(torch.long)

    # token_lora_indices is a 1D LongTensor sized to max_num_batched_tokens
    # (host-known constant). When prepare split the batch across TP ranks
    # (flash-comm off), the dispatched rows come from this rank's shard and
    # split_lora_indices carries the matching (padded) shard slots; with
    # flash-comm on (the SP/EP AllGather deployment) prepare keeps the full
    # batch and the global indices apply. Prefer the split when present.
    lora_indices = getattr(lora_context, "split_lora_indices", None)
    if lora_indices is None:
        lora_indices = lora_context.punica_wrapper.token_lora_indices
    num_tokens = topk_ids.numel() // top_k
    if lora_indices.numel() < num_tokens:
        lora_indices = torch.nn.functional.pad(lora_indices, (0, num_tokens - lora_indices.numel()), value=-1)
    lora_per_row = lora_indices[inv // top_k]

    return expert_per_row, torch.where(active[inv], lora_per_row, -1)


def _build_combined_lora_idx_allgather(lora_context, expanded_row_idx, topk_ids):
    """Build one per-row gather index for the gate/up and down projections."""
    if (
        getattr(lora_context.punica_wrapper, "_lora_custom_ops", False) is not True
        or expanded_row_idx.dtype not in (torch.int32, torch.int64)
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or expanded_row_idx.numel() == 0
    ):
        return _build_combined_lora_idx_allgather_torch(lora_context, expanded_row_idx, topk_ids)

    num_experts = _lora_expert_count(lora_context)
    first_expert_idx = 0
    if getattr(lora_context, "use_ep", False):
        slots = _ep_allgather_slots(lora_context, topk_ids.shape[0])
        first_expert_idx = lora_context.ep_rank * lora_context.local_num_experts
    else:
        slots = getattr(lora_context, "split_lora_indices", None)
        if slots is None:
            slots = lora_context.punica_wrapper.token_lora_indices
    if slots.dtype != torch.long or not expanded_row_idx.is_contiguous() or not topk_ids.is_contiguous():
        return _build_combined_lora_idx_allgather_torch(lora_context, expanded_row_idx, topk_ids)
    return torch.ops._C_ascend.build_combined_lora_idx_allgather(
        expanded_row_idx,
        topk_ids,
        slots,
        lora_context.adapter_enabled,
        first_expert_idx,
        num_experts,
        lora_context.top_k,
    )


def _pad_allgather_lora_groups(group_list: torch.Tensor, rows: int) -> torch.Tensor:
    # AllGather EP leaves inactive rows in a fixed-size buffer. The grouped
    # LoRA matmul needs counts covering the buffer; its -1 indices mask the tail.
    tail = rows - group_list[:-1].sum()
    return torch.cat((group_list[:-1], tail.to(group_list.dtype).view(1)))


def _lora_expert_count(lora_context):
    a = lora_context.w13_lora_a_stacked[0]
    b_stacked = getattr(lora_context, "w13_lora_b_stacked", ())
    return max(a.shape[1], b_stacked[0].shape[1]) if b_stacked else a.shape[1]


def _build_combined_lora_idx_allgather_torch(lora_context, expanded_row_idx, topk_ids):
    from vllm_ascend.lora.punica_npu import build_combined_lora_idx_allgather

    experts, slots = _recover_moe_lora_routing_allgather(lora_context, expanded_row_idx, topk_ids)
    return build_combined_lora_idx_allgather(
        slots, experts, lora_context.adapter_enabled, _lora_expert_count(lora_context)
    )


def _recover_moe_lora_routing_all2all(
    lora_context,
    group_list: torch.Tensor,
):
    """Recover per-row (expert_id, lora_id) for the AlltoAll dispatched tokens.

    In the AlltoAll + EP path, tokens have already been exchanged via
    all_to_all and sorted by local expert.  ``group_list`` tells us how
    many tokens belong to each local expert. The LoRA indices for those
    dispatched rows are stored on ``lora_context.exchanged_lora_indices``.

    Returns:
        expert_per_row: [num_dispatched_tokens] local expert id (0..E-1)
        lora_per_row:   [num_dispatched_tokens] lora adapter id (-1 = none)
    """
    exchanged_lora_indices = getattr(lora_context, "exchanged_lora_indices", None)
    if exchanged_lora_indices is None:
        raise AssertionError("AlltoAll MoE LoRA requires exchanged_lora_indices in lora_context.")

    # Build per-token expert IDs via cumsum+searchsorted: equivalent to the
    # previous repeat_interleave(arange(E), group_list) but the search runs
    # on the vector cores (repeat_interleave with tensor repeats takes a slower
    # path). Output length stays sum(group_list)-dependent as before
    group_ends = torch.cumsum(group_list.to(torch.int64), dim=0)
    lora_per_row = exchanged_lora_indices.reshape(-1).to(torch.long)
    num_rows = int(group_ends[-1]) if group_ends.numel() else 0
    expert_per_row = torch.searchsorted(group_ends, torch.arange(num_rows, device=group_list.device), right=True)

    if expert_per_row.numel() != lora_per_row.numel():
        raise AssertionError(
            "AlltoAll MoE LoRA routing metadata is misaligned: "
            f"group_list describes {expert_per_row.numel()} rows, but "
            f"received {lora_per_row.numel()} LoRA indices."
        )

    return expert_per_row, lora_per_row


def moe_lora_apply_w13(
    lora_context,
    *,
    gate_up_out,
    hidden_states,
    lora_routing,
    group_list=None,
    group_list_type=1,
):
    """Apply the w13 LoRA delta, before activation.

    Called from ``unquant_apply_mlp`` right after the base gate_up GMM.

    Args:
        lora_routing: (expert_per_row, lora_per_row) pre-computed by the
            caller via _recover_moe_lora_routing (AllGather) or
            _recover_moe_lora_routing_all2all (AlltoAll).
        group_list: base per-expert row counts, reused by the gmm path.

    Returns:
        The delta when it was not folded into ``gate_up_out``, else None.
    """
    expert_ids, slots = lora_routing if lora_routing is not None else (None, None)
    if expert_ids is not None and expert_ids.numel() == 0:
        return None
    combined_idx = getattr(lora_context, "combined_lora_idx_allgather", None)
    if lora_routing is not None:
        combined_idx = None
        if getattr(lora_context.punica_wrapper, "_lora_custom_ops", False) is True:
            from vllm_ascend.lora.punica_npu import build_combined_lora_idx_allgather

            combined_idx = build_combined_lora_idx_allgather(
                slots, expert_ids, lora_context.adapter_enabled, _lora_expert_count(lora_context)
            )
        lora_context.combined_lora_idx_allgather = combined_idx
    if combined_idx is not None and combined_idx.numel() == 0:
        return None
    return lora_context.punica_wrapper.add_lora_fused_moe(
        y=gate_up_out,
        x=hidden_states,
        lora_a_stacked=lora_context.w13_lora_a_stacked,
        lora_b_stacked=lora_context.w13_lora_b_stacked,
        expert_ids=expert_ids,
        adapter_enabled=lora_context.adapter_enabled,
        fully_sharded=getattr(lora_context, "fully_sharded", False),
        token_lora_mapping=slots,
        group_list=group_list,
        group_list_type=group_list_type,
        combined_idx=combined_idx,
    )


def moe_lora_apply_w2(lora_context, *, down_out, silu_out, lora_routing, group_list=None, group_list_type=1):
    """Add the down projection's LoRA delta and clear per-forward indices."""
    expert_ids, slots = lora_routing if lora_routing is not None else (None, None)
    if expert_ids is not None and expert_ids.numel() == 0:
        reset_lora_indices(lora_context)
        return
    combined_idx = getattr(lora_context, "combined_lora_idx_allgather", None)
    if combined_idx is not None and combined_idx.numel() != down_out.shape[0]:
        combined_idx = None
    fully_sharded = getattr(lora_context, "fully_sharded", False)
    offset = lora_context.w2_lora_b_stacked[0].shape[-2] * lora_context.tp_rank if fully_sharded else 0
    partial_expand = (
        fully_sharded and getattr(lora_context, "tp_size", 1) > 1 and not getattr(lora_context, "use_ep", False)
    )
    if combined_idx is None or combined_idx.numel() != 0:
        lora_context.punica_wrapper.add_lora_fused_moe(
            y=down_out,
            x=silu_out,
            lora_a_stacked=lora_context.w2_lora_a_stacked,
            lora_b_stacked=lora_context.w2_lora_b_stacked,
            expert_ids=expert_ids,
            adapter_enabled=lora_context.adapter_enabled,
            fully_sharded=fully_sharded,
            partial_expand=partial_expand,
            offset=offset,
            token_lora_mapping=slots,
            group_list=group_list,
            group_list_type=group_list_type,
            combined_idx=combined_idx,
        )
    reset_lora_indices(lora_context)


@dataclass(slots=True)
class AscendMoELoRAContext(MoELoRAContext):
    use_ep: bool = False
    split_lora_indices: torch.Tensor | None = None
    permuted_lora_indices: torch.Tensor | None = None
    exchanged_lora_indices: torch.Tensor | None = None
    combined_lora_idx_allgather: torch.Tensor | None = None
    ep_rank: int = 0
    dp_size: int = 1


class AscendFusedMoEWithLoRA(FusedMoEWithLoRA):
    """Ascend-native MoE-LoRA wrapper.

    Reuses upstream weight allocation, set_lora, reset_lora, and slicing.
    Instead of the GPU modular-kernel injection, it publishes a per-layer
    ``MoELoRAContext`` onto the base layer (``_ascend_moe_lora_context``).
    The Ascend unquant MoE path threads that context through
    ``MoEFusedExpertsInput`` -> ``MoEMlpComputeInput`` and applies the LoRA
    delta natively inside ``unquant_apply_mlp`` (see
    ``moe_lora_apply_w13`` / ``moe_lora_apply_w2`` below) -- no runtime
    monkey-patch of ``comm._apply_mlp``.
    """

    def __init__(self, base_layer: nn.Module) -> None:
        # Skip FusedMoEWithLoRA.__init__: it immediately asserts Triton
        # internals and calls _inject_lora_into_fused_moe which is GPU-only.
        BaseLayerWithLoRA.__init__(self)
        self.base_layer = base_layer
        _assert_ascend_moe_lora_supported(base_layer)
        self.moe_config = base_layer.moe_config
        self._validate_expert_placement()
        # Match upstream FusedMoEWithLoRA: EP collapses the MoE TP dimension
        # to one and shards experts across the original TP group.  Using the
        # global TP rank/size here would incorrectly TP-slice every local
        # expert's LoRA weights a second time.
        moe_parallel_config = self.moe_config.moe_parallel_config
        self.tp_size = moe_parallel_config.tp_size
        self.tp_rank = moe_parallel_config.tp_rank
        self.device = _get_lora_device(base_layer)
        if vllm_version_is("0.35.0"):
            self._enable_aux_cuda_stream = envs.VLLM_LORA_ENABLE_DUAL_STREAM
        # _build_lora_context is inherited from vLLM, whose GPU constructor
        # normally initializes these fields. Ascend deliberately skips it.
        self._lora_stream = None
        self._events = None
        self.enable_moe_shared_loras = False
        self._w13_slices = 2 if base_layer.moe_config.is_act_and_mul else 1
        # Mirrors per-(lora_id) layout of `self.lora_a_stacked` (built in
        # `create_lora_weights`) so `create_dummy_lora`'s n_slices fallback
        # matches `lora_a_stacked` length under EP.
        self.n_slices = self.local_num_experts * (self._w13_slices + 1)
        # Preserve the model-manager-visible module path used to discover and
        # wrap shared_experts.{gate_up,down}_proj as ordinary dense LoRA.
        shared_experts = getattr(base_layer, "_shared_experts", None)
        if shared_experts is not None:
            self._shared_experts = shared_experts

    def _validate_expert_placement(self) -> None:
        # Match upstream FusedMoEWithLoRA._ep_check for expert placement while
        # skipping its GPU-only all2all_backend assertion: Ascend uses its own
        # MoECommType.ALLTOALL path and defaults all2all_backend to
        # "flashinfer_all2allv" when FlashComm1 is disabled.
        if self.use_ep:
            placement = self.base_layer.expert_placement_strategy
            # Current MoE LoRA weight loading assumes each EP rank owns a
            # contiguous range of global experts, which only holds under linear
            # placement.
            if placement != "linear":
                raise ValueError(
                    "Fused MoE LoRA with EP requires linear expert placement: "
                    "adapter loading assumes a contiguous range of experts "
                    f"on each rank, got '{placement}'. "
                    "Set expert_placement_strategy='linear' "
                    "(--expert-placement-strategy linear) to use MoE LoRA "
                    "with expert parallelism."
                )

    def _build_lora_context(self):
        lora_context = super()._build_lora_context()
        # Keep the LoRA weight tensors and Punica wrapper shared with the upstream
        # context. dataclasses.asdict() would deep-copy them.
        upstream_fields = {field.name: getattr(lora_context, field.name) for field in fields(MoELoRAContext)}
        parallel = self.moe_config.moe_parallel_config
        return AscendMoELoRAContext(
            **upstream_fields, use_ep=parallel.use_ep, ep_rank=parallel.ep_rank, dp_size=parallel.dp_size
        )

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------
    def set_mapping(self, punica_wrapper):
        # Upstream FusedMoEWithLoRA.set_mapping (vllm v0.22.0+) chains into
        # ``self._moe_kernel.fused_experts.set_lora_context(...)``, but
        # ``_moe_kernel`` is only set by the GPU modular-kernel path that we
        # deliberately skip in __init__. We instead build the per-layer
        # MoELoRAContext (now that punica_wrapper is available) and publish it
        # on the module that ``AscendUnquantizedFusedMoEMethod.apply`` reads via
        # ``getattr(layer, "_ascend_moe_lora_context", None)``
        # Build the per-layer MoELoRAContext once punica_wrapper is available and
        # publish it through the Ascend MoE runner. The runner stores it on
        # routed_experts; batch-local LoRA indices are refreshed before each forward.
        BaseLayerWithLoRA.set_mapping(self, punica_wrapper)
        self.base_layer.set_lora_context(self._build_lora_context())


class AscendFusedMoE3DWithLoRA(AscendFusedMoEWithLoRA, FusedMoE3DWithLoRA):
    """For checkpoints that already fuse w1+w3 into a 3D weight (single slice)."""

    def __init__(self, base_layer: nn.Module) -> None:
        AscendFusedMoEWithLoRA.__init__(self, base_layer)
        # Override: 3D MoE LoRA uses a single w13 slice.
        self._w13_slices = 1


# ----------------------------------------------------------------------
# Upstream compatibility shim: vllm/lora/model_manager.py:create_dummy_lora
# branches on `module.__class__.__name__ == "FusedMoEWithLoRA"` (and the
# 3D variant). Without this override, our subclasses would skip the
# pack_moe path and hit the generic pack() fallback, which produces a
# flat list of N_experts * 3 sub-LoRAs -- `set_lora` then fails with
# "too many values to unpack (expected 3)".
#
# Overriding only __name__ keeps the actual class object distinct (so
# isinstance / type identity / debugging are unaffected) but lets the
# upstream string compare hit our objects.
# ----------------------------------------------------------------------
AscendFusedMoEWithLoRA.__name__ = "FusedMoEWithLoRA"
AscendFusedMoE3DWithLoRA.__name__ = "FusedMoE3DWithLoRA"
