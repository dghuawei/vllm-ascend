import functools
import os
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    AscendMoELoRAContext,
    _assert_ascend_moe_lora_supported,
    _recover_moe_lora_routing_all2all,
    _recover_moe_lora_routing_allgather,
    all2all_lora_indices,
    has_lora,
    moe_lora_apply_w2,
    moe_lora_apply_w13,
    postprocess_lora_indices,
    prepare_lora_indices,
    preprocess_lora_indices,
    reset_lora_indices,
    sync_lora_context,
)
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU


def _make_base_layer(*, num_local_experts=256, is_act_and_mul=True, shared_experts=None, use_ep=False):
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=4096,
            num_local_experts=num_local_experts,
            num_experts=num_local_experts,
            intermediate_size_per_partition=256,
            experts_per_token=8,
            moe_parallel_config=SimpleNamespace(
                tp_size=8, tp_rank=3, ep_rank=0, dp_size=1, use_ep=use_ep, all2all_backend="flashinfer_all2allv"
            ),
            is_act_and_mul=is_act_and_mul,
        ),
        _shared_experts=shared_experts,
        expert_placement_strategy="linear",
    )


def test_ascend_fused_moe_lora_initializes_skipped_upstream_fields() -> None:
    shared_experts = torch.nn.Module()
    base_layer = _make_base_layer(shared_experts=shared_experts)

    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(base_layer)

    assert wrapper._lora_stream is None
    assert wrapper._events is None
    assert wrapper.enable_moe_shared_loras is False
    assert wrapper._shared_experts is shared_experts
    assert wrapper.n_slices == 256 * 3

    wrapper.fully_sharded = False
    wrapper.max_loras = 1
    wrapper.w13_lora_a_stacked = wrapper.w13_lora_b_stacked = ()
    wrapper.w2_lora_a_stacked = wrapper.w2_lora_b_stacked = ()
    wrapper.adapter_enabled = torch.zeros(2, dtype=torch.int)
    wrapper.punica_wrapper = Mock(spec=PunicaWrapperBase)
    context = wrapper._build_lora_context()
    assert context.aux_stream is None
    assert context.events is None


def test_ascend_fused_moe_lora_omits_shared_experts_attr_when_absent() -> None:
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(_make_base_layer(is_act_and_mul=False))

    assert not hasattr(wrapper, "_shared_experts")
    assert wrapper._w13_slices == 1
    assert wrapper.n_slices == 256 * 2


def test_set_mapping_publishes_context_on_base_layer() -> None:
    base_layer = _make_base_layer()
    base_layer.set_lora_context = Mock()
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(base_layer)
    context = object()
    with (
        patch.object(BaseLayerWithLoRA, "set_mapping") as set_mapping,
        patch.object(wrapper, "_build_lora_context", return_value=context),
    ):
        wrapper.set_mapping("punica")

    set_mapping.assert_called_once_with(wrapper, "punica")
    base_layer.set_lora_context.assert_called_once_with(context)


def test_build_lora_context_propagates_ep_flag() -> None:
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        layer = _make_base_layer(use_ep=True)
        layer.moe_config.moe_parallel_config.ep_rank = 3
        layer.moe_config.moe_parallel_config.dp_size = 2
        wrapper = AscendFusedMoEWithLoRA(layer)
    context = MoELoRAContext(**{field.name: Mock() for field in fields(MoELoRAContext) if field.init})
    with patch.object(FusedMoEWithLoRA, "_build_lora_context", return_value=context):
        out = wrapper._build_lora_context()
    assert isinstance(out, MoELoRAContext)
    assert all(getattr(out, field.name) is getattr(context, field.name) for field in fields(MoELoRAContext))
    assert out.use_ep is True
    assert (out.ep_rank, out.dp_size) == (3, 2)


@pytest.mark.parametrize("wrapper_cls", [AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA])
@pytest.mark.parametrize(
    "use_ep",
    [False, True],
    ids=["without_ep", "with_ep"],
)
def test_moe_lora_rejects_round_robin_with_ep(wrapper_cls, use_ep) -> None:
    base_layer = _make_base_layer(use_ep=use_ep)
    base_layer.expert_placement_strategy = "round_robin"
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
        pytest.raises(ValueError, match=r"expert_placement_strategy='linear'.*--expert-placement-strategy linear")
        if use_ep
        else nullcontext(),
    ):
        wrapper_cls(base_layer)


@pytest.mark.parametrize("wrapper_cls", [AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA])
def test_moe_lora_allows_round_robin_resolved_to_linear(wrapper_cls) -> None:
    vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(expert_placement_strategy="round_robin"))
    base_layer = _make_base_layer()
    moe_config = base_layer.moe_config
    moe_config.moe_parallel_config = replace(
        FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=2, all2all_backend="flashinfer_all2allv"
    )
    expert_map = ExpertMapManager(
        max_num_batched_tokens=16,
        top_k=moe_config.experts_per_token,
        global_num_experts=moe_config.num_experts,
        num_redundant_experts=0,
        num_expert_group=1,
        moe_parallel_config=moe_config.moe_parallel_config,
        placement_strategy=vllm_config.parallel_config.expert_placement_strategy,
        enable_eplb=False,
    )
    assert expert_map.placement_strategy == "linear"

    moe_config.num_local_experts = expert_map.local_num_experts
    base_layer.expert_placement_strategy = expert_map.placement_strategy
    with (
        set_current_vllm_config(vllm_config),
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper_cls(base_layer)


def test_moe_lora_apply_uses_adapter_enabled() -> None:
    punica_wrapper = Mock()
    context = SimpleNamespace(
        punica_wrapper=punica_wrapper,
        w13_lora_a_stacked="w13_a",
        w13_lora_b_stacked="w13_b",
        w2_lora_a_stacked="w2_a",
        w2_lora_b_stacked="w2_b",
        adapter_enabled="all_enabled",
        split_lora_indices=torch.tensor([0]),
        permuted_lora_indices=torch.tensor([0]),
        exchanged_lora_indices=torch.tensor([0]),
    )
    routing = (torch.tensor([0]), torch.tensor([0]))

    moe_lora_apply_w13(
        context,
        gate_up_out="gate_up_out",
        hidden_states="hidden_states",
        lora_routing=routing,
    )
    moe_lora_apply_w2(
        context,
        down_out="down_out",
        silu_out="silu_out",
        lora_routing=routing,
    )

    calls = punica_wrapper.add_lora_fused_moe.call_args_list
    assert calls[0].kwargs["adapter_enabled"] == "all_enabled"
    assert calls[1].kwargs["adapter_enabled"] == "all_enabled"
    assert not hasattr(context, "split_lora_indices")
    assert not hasattr(context, "permuted_lora_indices")
    assert not hasattr(context, "exchanged_lora_indices")


def test_moe_lora_apply_skips_empty_ep_rank() -> None:
    punica_wrapper = Mock()
    context = SimpleNamespace(punica_wrapper=punica_wrapper)
    empty = (torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))

    moe_lora_apply_w13(context, gate_up_out="g", hidden_states="h", lora_routing=empty)
    moe_lora_apply_w2(context, down_out="d", silu_out="s", lora_routing=empty)

    punica_wrapper.add_lora_fused_moe.assert_not_called()


def test_allgather_routing_preserves_multi_adapter_and_base_mapping() -> None:
    context = SimpleNamespace(
        top_k=2,
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([0, -1, 1])),
    )
    topk_ids = torch.tensor([[1, 0], [0, 1], [1, 1]])
    # Original flat rows [0..5] land at these expert-sorted positions.
    expanded_row_idx = torch.tensor([2, 0, 1, 3, 4, 5])

    expert_ids, lora_slots = _recover_moe_lora_routing_allgather(context, expanded_row_idx, topk_ids)

    assert torch.equal(expert_ids, torch.tensor([0, 0, 1, 1, 1, 1]))
    assert torch.equal(lora_slots, torch.tensor([0, -1, 0, -1, 1, 1]))


def test_allgather_ep_replay_masks_stale_slots() -> None:
    wrapper = SimpleNamespace(token_lora_indices=torch.tensor([1, 0]))
    ctx = SimpleNamespace(use_ep=True, top_k=1, ep_rank=1, local_num_experts=2, dp_size=1, punica_wrapper=wrapper)
    padding = torch.tensor([False, False])
    rows = torch.tensor([1, 0])
    experts = torch.tensor([[3], [2]])
    with (
        patch("vllm_ascend.lora.fused_moe.is_forward_context_available", return_value=True),
        patch("vllm_ascend.lora.fused_moe.get_forward_context", return_value=SimpleNamespace(is_padding=padding)),
    ):
        local, slots = _recover_moe_lora_routing_allgather(ctx, rows, experts)
        assert local.tolist() == [0, 1]
        assert slots.tolist() == [0, 1]
        # The shorter batch reuses the captured buffer with slot 0 still in its tail.
        padding[1] = True
        _, slots = _recover_moe_lora_routing_allgather(ctx, rows, experts)
        assert slots.tolist() == [-1, 1]
        assert wrapper.token_lora_indices.tolist() == [1, 0]


def test_allgather_ep_lora_skips_all_remote_routes() -> None:
    context = SimpleNamespace(
        use_ep=True,
        top_k=2,
        ep_rank=1,
        local_num_experts=2,
        dp_size=1,
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([1, 0])),
    )
    experts, slots = _recover_moe_lora_routing_allgather(
        context, torch.tensor([-1, -1, 0, 1]), torch.tensor([[0, 1], [1, 4]])
    )
    assert experts.tolist() == [0] * 4
    assert slots.tolist() == [-1] * 4


@pytest.mark.parametrize("dp_size", [1, 2])
def test_allgather_ep_rank_local_routing(dp_size: int) -> None:
    ctx = AscendMoELoRAContext(
        **{field.name: Mock() for field in fields(MoELoRAContext) if field.init},
        use_ep=True,
        ep_rank=1,
        dp_size=dp_size,
    )
    ctx.top_k = 2
    ctx.local_num_experts = 2
    ctx.punica_wrapper = Mock(
        spec_set=PunicaWrapperNPU, token_lora_indices=torch.tensor([1, 0] if dp_size == 1 else [1])
    )
    rows = torch.tensor([1, -1, 0, -1])
    routes = torch.tensor([[3, 0], [2, 1]], dtype=torch.int32)
    if dp_size > 1:
        # Local slots alone cannot identify the adapter for a token from another DP rank.
        with pytest.raises(ValueError, match="cross-DP"):
            _recover_moe_lora_routing_allgather(ctx, rows, routes)
        return

    experts, slots = _recover_moe_lora_routing_allgather(ctx, rows, routes)
    assert experts.tolist() == [0, 1, 0, 0]
    assert slots.tolist() == [0, 1, -1, -1]
    assert routes.tolist() == [[3, 0], [2, 1]]


def test_all2all_routing_uses_local_experts_and_exchanged_adapters() -> None:
    context = SimpleNamespace(
        local_num_experts=3,
        exchanged_lora_indices=torch.tensor([1, -1, 0, 2]),
    )

    expert_ids, lora_slots = _recover_moe_lora_routing_all2all(
        context,
        group_list=torch.tensor([2, 0, 2]),
    )

    assert torch.equal(expert_ids, torch.tensor([0, 0, 2, 2]))
    assert torch.equal(lora_slots, torch.tensor([1, -1, 0, 2]))


def test_all2all_routing_requires_exchanged_indices() -> None:
    with pytest.raises(AssertionError, match="exchanged_lora_indices"):
        _recover_moe_lora_routing_all2all(SimpleNamespace(local_num_experts=1), group_list=torch.tensor([1]))


def test_all2all_routing_rejects_misaligned_metadata() -> None:
    context = SimpleNamespace(
        local_num_experts=2,
        exchanged_lora_indices=torch.tensor([0]),
    )
    with pytest.raises(AssertionError, match="misaligned"):
        _recover_moe_lora_routing_all2all(context, group_list=torch.tensor([1, 1]))


def test_has_lora_follows_batch_metadata() -> None:
    assert not has_lora(None)
    assert not has_lora(SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=True)))
    assert has_lora(SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=False)))


def test_reset_lora_indices_drops_only_present_fields() -> None:
    context = SimpleNamespace(split_lora_indices=1, extra=2)
    reset_lora_indices(context)
    assert not hasattr(context, "split_lora_indices")
    assert context.extra == 2


def test_prepare_lora_indices_pads_inactive_slots() -> None:
    context = SimpleNamespace(punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([3, 1, 0, 9, 9])))
    prepare_lora_indices(context, num_tokens=3, pad_size=2, tp_size=1, tp_rank=0)
    assert torch.equal(context.split_lora_indices, torch.tensor([3, 1, 0, -1, -1]))


def test_prepare_lora_indices_tp_splits_local_rank() -> None:
    context = SimpleNamespace(punica_wrapper=SimpleNamespace(token_lora_indices=torch.arange(8)))
    prepare_lora_indices(context, num_tokens=8, pad_size=0, tp_size=4, tp_rank=2)
    assert torch.equal(context.split_lora_indices, torch.tensor([4, 5]))


def test_preprocess_lora_indices_skips_missing_split() -> None:
    context = SimpleNamespace()
    preprocess_lora_indices(
        context,
        topk_ids=torch.zeros(2, 2, dtype=torch.long),
        reversed_permutation_mapping=torch.arange(4),
    )
    assert not hasattr(context, "permuted_lora_indices")


def test_preprocess_lora_indices_repeats_and_permutes() -> None:
    context = SimpleNamespace(split_lora_indices=torch.tensor([0, 1]))
    reversed_mapping = torch.tensor([2, 0, 3, 1])
    preprocess_lora_indices(context, topk_ids=torch.zeros(2, 2), reversed_permutation_mapping=reversed_mapping)
    assert torch.equal(context.permuted_lora_indices, torch.tensor([0, 1, 0, 1]))


def test_postprocess_lora_indices_skips_missing_exchange() -> None:
    context = SimpleNamespace()
    postprocess_lora_indices(context, reversed_permutation_mapping=torch.arange(2))
    assert not hasattr(context, "exchanged_lora_indices")


def test_postprocess_lora_indices_reorders_exchanged_slots() -> None:
    context = SimpleNamespace(exchanged_lora_indices=torch.tensor([10, 20, 30, 40]))
    postprocess_lora_indices(context, reversed_permutation_mapping=torch.tensor([2, 0, 3, 1]))
    assert torch.equal(context.exchanged_lora_indices, torch.tensor([20, 40, 10, 30]))


def test_all2all_lora_indices_skips_missing_permuted() -> None:
    context = SimpleNamespace()
    all2all_lora_indices(context, output_splits=None, input_splits=None, ep_group=None)
    assert not hasattr(context, "exchanged_lora_indices")


def test_all2all_lora_indices_restores_dtype_after_exchange() -> None:
    context = SimpleNamespace(permuted_lora_indices=torch.tensor([1, 2], dtype=torch.int32))
    exchanged = torch.tensor([7, 8], dtype=torch.int64)
    handle = Mock()
    with patch(
        "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
        return_value=(None, exchanged, handle),
    ) as all_to_all:
        all2all_lora_indices(context, output_splits="out", input_splits="in", ep_group="ep")

    all_to_all.assert_called_once_with(context.permuted_lora_indices, "out", "in", "ep")
    handle.wait.assert_called_once()
    assert torch.equal(context.exchanged_lora_indices, torch.tensor([7, 8], dtype=torch.int32))
    assert context.exchanged_lora_indices.dtype == torch.int32


def test_sync_lora_context_updates_available_setters() -> None:
    comm = SimpleNamespace()
    comm.set_lora_context = Mock()
    quant = SimpleNamespace()
    quant.set_lora_context = Mock()
    extra = SimpleNamespace(moe_comm_method=object())
    with patch("vllm_ascend.lora.fused_moe._EXTRA_CTX", extra):
        sync_lora_context(object(), "ctx")
    extra.moe_comm_method = comm
    with patch("vllm_ascend.lora.fused_moe._EXTRA_CTX", extra):
        sync_lora_context(quant, "ctx")
    comm.set_lora_context.assert_called_once_with("ctx")
    quant.set_lora_context.assert_called_once_with("ctx")


def test_assert_rejects_eplb_and_fused_mc2() -> None:
    with (
        patch(
            "vllm_ascend.lora.fused_moe.get_current_vllm_config_or_none",
            return_value=SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True)),
        ),
        pytest.raises(AssertionError, match="incompatible with EPLB"),
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=None))
    with (
        patch("vllm_ascend.lora.fused_moe.get_current_vllm_config_or_none", return_value=None),
        patch(
            "vllm_ascend.lora.fused_moe.get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=1),
        ),
        pytest.raises(AssertionError, match="FusedMC2"),
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=None))


def test_assert_warns_once_for_shared_experts() -> None:
    with (
        patch(
            "vllm_ascend.lora.fused_moe.get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=0),
        ),
        patch("vllm_ascend.lora.fused_moe.logger.warning_once") as warn,
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=object()))
    warn.assert_called_once()
    assert "shared_experts" in warn.call_args.args[0]


@pytest.mark.parametrize(
    ("index_mapping", "expected_no_lora"),
    [((0, 0), True), ((0, 1), False), ((2, 0), False)],
)
def test_decode_metadata_refreshes_no_lora(index_mapping, expected_no_lora) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.indices_len = [None] * 4
    mapping = SimpleNamespace(index_mapping=index_mapping)
    wrapper._single_lora_mask = None
    with patch.object(PunicaWrapperBase, "update_metadata"):
        wrapper.update_metadata(mapping, [], 2, 100)
    assert wrapper.no_lora is expected_no_lora


def test_single_lora_mask_follows_token_mapping() -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._token_lora_indices = torch.tensor([0, -1, 0, -1])
    wrapper._single_lora_mask = torch.empty(4, 1, dtype=torch.bfloat16)
    wrapper.indices_len = [4, 0, 0, 0]
    mapping = SimpleNamespace(is_prefill=False, index_mapping=[1, 0, 1, 0])
    with patch.object(PunicaWrapperBase, "_update_base_metadata"):
        wrapper.update_metadata(mapping, [], 1, 100)
    torch.testing.assert_close(
        wrapper._single_lora_mask,
        torch.tensor([[1], [0], [1], [0]], dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("use_buffer", [False, True])
def test_add_lora_linear_skips_no_lora_batch(use_buffer: bool) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.no_lora = True
    wrapper._wrapper_id = 0
    wrapper.add_shrink = Mock()
    wrapper.add_expand = Mock()
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    y = torch.randn(2, 5, dtype=torch.bfloat16)
    original = y.clone()
    lora_a = (torch.randn(1, 1, 2, 4, dtype=torch.bfloat16),)
    lora_b = (torch.randn(1, 1, 5, 2, dtype=torch.bfloat16),)
    buffer = (torch.empty(2, 2, dtype=torch.float32),) if use_buffer else None

    with patch("vllm_ascend.lora.punica_npu.lora_linear") as linear:
        wrapper.add_lora_linear(y, x, lora_a, lora_b, 1.0, (5,), buffer=buffer)

    linear.assert_not_called()
    wrapper.add_shrink.assert_not_called()
    wrapper.add_expand.assert_not_called()
    torch.testing.assert_close(y, original)


@pytest.mark.parametrize("add_inputs", [True, False])
def test_packed_single_lora_matmul(add_inputs: bool) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._single_lora_mask = torch.tensor([[1], [0], [1]], dtype=torch.bfloat16)
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    y = torch.randn(3, 5, dtype=torch.bfloat16)
    original = y.clone()
    lora_a = tuple(torch.randn(1, 1, 2, 4, dtype=torch.bfloat16) for _ in range(2))
    lora_b = (
        torch.randn(1, 1, 3, 2, dtype=torch.bfloat16),
        torch.randn(1, 1, 2, 2, dtype=torch.bfloat16),
    )
    packed_a = torch.cat(lora_a, dim=2)
    packed_b = torch.zeros(1, 1, 4, 5, dtype=torch.bfloat16)
    packed_b[0, 0, :2, :3] = lora_b[0][0, 0].T
    packed_b[0, 0, 2:, 3:] = lora_b[1][0, 0].T

    wrapper._lora_linear_matmul(y, x, lora_a, lora_b, 0.5, (3, 2), packed_a, packed_b, add_inputs)
    delta = (x @ packed_a[0, 0].T).mul(wrapper._single_lora_mask)
    expected = delta.mul(0.5) @ packed_b[0, 0]
    if add_inputs:
        expected.add_(original)
    torch.testing.assert_close(y, expected)


_LORA_MODULES = (
    "vllm_ascend.lora.lora_ops",
    "vllm_ascend.lora.fused_moe",
    "vllm_ascend.lora.utils",
    "vllm_ascend.lora.punica_npu",
    "vllm_ascend.lora.quant_moe",
)


def _run_fresh_python(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


@functools.lru_cache(maxsize=1)
def _has_importable_real_torch_npu() -> bool:
    result = _run_fresh_python("import torch_npu")
    return result.returncode == 0


@pytest.mark.parametrize("module_name", _LORA_MODULES)
def test_lora_modules_import_without_preloading_ops_cpu_stub(module_name: str) -> None:
    """CPU-stubbed fresh-process import must not cycle through vllm_ascend.ops."""
    code = """
        import importlib, importlib.util, sys, types

        stub = types.ModuleType("torch_npu")
        stub.__spec__ = importlib.util.spec_from_loader("torch_npu", loader=None)
        stub.__path__ = []
        sys.modules["torch_npu"] = stub

        assert "vllm_ascend.ops" not in sys.modules
        importlib.import_module(sys.argv[1])
        assert "vllm_ascend.ops" not in sys.modules
    """
    result = _run_fresh_python(code, module_name)
    assert result.returncode == 0, f"Failed importing {module_name} with CPU stub:\n{result.stderr}"


@pytest.mark.parametrize("module_name", _LORA_MODULES)
def test_lora_modules_import_without_preloading_ops_real_torch_npu(module_name: str) -> None:
    """Real-torch_npu fresh-process import must not cycle through vllm_ascend.ops."""
    if not _has_importable_real_torch_npu():
        pytest.skip("real torch_npu runtime is unavailable")
    code = """
        import importlib, sys

        assert "vllm_ascend.ops" not in sys.modules
        importlib.import_module(sys.argv[1])
        assert "vllm_ascend.ops" not in sys.modules
    """
    result = _run_fresh_python(code, module_name)
    assert result.returncode == 0, f"Failed importing {module_name} with real torch_npu:\n{result.stderr}"


def test_lora_deferred_imports_usable_after_standalone_import_and_ops_init() -> None:
    """Standalone LoRA import -> ops init -> deferred-import entry points stay usable."""
    code = """
        import importlib.util, sys, types
        from types import SimpleNamespace
        from unittest.mock import MagicMock, Mock, patch

        def _stub_mod(name, is_pkg=False):
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.util.spec_from_loader(name, loader=None)
            if is_pkg:
                mod.__path__ = []
            sys.modules[name] = mod
            return mod

        torch_npu = _stub_mod("torch_npu", is_pkg=True)
        torch_npu.npu = MagicMock()
        torch_npu._C = MagicMock()
        torch_npu.float4_e2m1fn_x2 = 296
        torch_npu.hifloat8 = 290
        torch_npu.float8_e8m0fnu = 293
        sys.modules["torch_npu._C"] = torch_npu._C
        sys.modules["torch_npu._C._distributed_c10d"] = torch_npu._C._distributed_c10d

        acl = _stub_mod("acl", is_pkg=True)
        acl.rt = _stub_mod("acl.rt")
        acl.rt.memcpy = MagicMock()

        for mod_name in ("fla_npu", "fla_npu.ops", "fla_npu.ops.ascendc"):
            _stub_mod(mod_name, is_pkg=True)

        triton_runtime = MagicMock()
        triton_runtime.driver.active.utils.get_device_properties.return_value = {
            "num_aic": 8,
            "num_vectorcore": 8,
        }
        sys.modules["triton.runtime"] = triton_runtime

        build_info = _stub_mod("vllm_ascend._build_info")
        build_info.__device_type__ = "A2"

        import torch

        torch.npu = MagicMock()
        torch.npu.is_available = MagicMock(return_value=False)
        torch.npu.current_device = MagicMock(return_value="cpu")
        torch.npu.current_stream = MagicMock(return_value=SimpleNamespace(record_event=Mock(return_value=object())))
        sys.modules["torch.npu"] = torch.npu
        torch.version.cann = None

        assert "vllm_ascend.ops" not in sys.modules

        # 1. Standalone LoRA imports must not pull in vllm_ascend.ops.
        import vllm_ascend.lora.fused_moe as lora_fused_moe
        import vllm_ascend.lora.punica_npu  # noqa: F401
        import vllm_ascend.lora.quant_moe as lora_quant_moe
        import vllm_ascend.lora.utils as lora_utils

        assert "vllm_ascend.ops" not in sys.modules

        # 2. Initialize vllm_ascend.ops after standalone LoRA imports.
        import vllm_ascend.ops  # noqa: F401

        assert "vllm_ascend.ops" in sys.modules

        # 3. Exercise deferred-import entry points with device kernels mocked.
        ctx = SimpleNamespace(permuted_lora_indices=torch.tensor([1, 2], dtype=torch.int32))
        exchanged = torch.tensor([7, 8], dtype=torch.int64)
        handle = Mock()
        with patch(
            "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
            return_value=(None, exchanged, handle),
        ) as mock_a2a:
            lora_fused_moe.all2all_lora_indices(ctx, output_splits="out", input_splits="in", ep_group="ep")
        mock_a2a.assert_called_once()
        handle.wait.assert_called_once()
        assert torch.equal(ctx.exchanged_lora_indices, torch.tensor([7, 8], dtype=torch.int32))

        from vllm_ascend.ops.linear import AscendQKVParallelLinear

        fake_qkv = object.__new__(AscendQKVParallelLinear)
        assert (
            lora_utils.AscendMergedQKVParallelLinearWithLoRA.can_replace_layer(
                source_layer=fake_qkv,
                lora_config=SimpleNamespace(max_loras=1, fully_sharded_loras=False),
                packed_modules_list=["q_proj", "k_proj", "v_proj"],
                model_config=None,
            )
            is True
        )

        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        gate_up = torch.randn(2, 6)
        with patch("vllm_ascend.ops.activation.AscendSwigluOAIAndMul.swiglu_oai_forward", return_value="oai") as oai:
            assert lora_quant_moe._apply_moe_activation(gate_up, MoEActivation.SWIGLUOAI, 0.0, 1.0, 0.0) == "oai"
            oai.assert_called_once_with(gate_up)
        with patch(
            "vllm_ascend.ops.activation.AscendSwigluStepAndMul.swiglustep_forward",
            return_value="step",
        ) as step:
            assert lora_quant_moe._apply_moe_activation(gate_up, MoEActivation.SWIGLUSTEP, 0.0, 1.0, 0.0) == "step"
            step.assert_called_once()

        from vllm_ascend.ascend_forward_context import MoECommType
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
        from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
        from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
        from vllm_ascend.quantization.quant_type import QuantType

        mlp_input = MoEMlpComputeInput(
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
            lora_context=SimpleNamespace(use_ep=False),
        )
        down_out = torch.randn(2, 4, dtype=torch.bfloat16)
        with (
            patch("vllm_ascend.lora.quant_moe._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
            patch.object(
                DeviceOperator,
                "npu_dynamic_quant",
                side_effect=[
                    (torch.ones(2, 4, dtype=torch.int8), torch.ones(2)),
                    (torch.ones(2, 3, dtype=torch.int8), torch.ones(2)),
                ],
            ) as mock_dq,
            patch(
                "vllm_ascend.lora.quant_moe.torch_npu.npu_grouped_matmul",
                return_value=[torch.randn(2, 6, dtype=torch.bfloat16)],
                create=True,
            ),
            patch(
                "vllm_ascend.lora.quant_moe._apply_moe_activation",
                return_value=torch.randn(2, 3, dtype=torch.bfloat16),
            ),
            patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down_out) as mock_gmm2,
            patch(
                "vllm_ascend.lora.quant_moe._recover_moe_lora_routing_allgather",
                return_value=(torch.tensor([0, 1]), torch.tensor([0, 1])),
            ),
            patch("vllm_ascend.lora.quant_moe.moe_lora_apply_w13"),
            patch("vllm_ascend.lora.quant_moe.moe_lora_apply_w2"),
        ):
            out, _ = lora_quant_moe.quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)
        assert out is down_out
        assert mock_dq.call_count == 2
        mock_gmm2.assert_called_once()
    """
    result = _run_fresh_python(code)
    assert result.returncode == 0, f"Deferred-import transition failed:\n{result.stderr}"


def test_moe_lora_apply_propagates_fully_sharded_metadata() -> None:
    punica_wrapper = Mock()
    # moe_lora_apply_w2 folds the return ("delta is not None" contract);
    # a fold-in-place dispatch returns None.
    punica_wrapper.add_lora_fused_moe.return_value = None
    context = SimpleNamespace(
        punica_wrapper=punica_wrapper,
        w13_lora_a_stacked=(torch.empty(2, 4, 8, 32),),
        w13_lora_b_stacked=(torch.empty(2, 4, 16, 8),),
        w2_lora_a_stacked=(torch.empty(2, 4, 8, 16),),
        w2_lora_b_stacked=(torch.empty(1, 1, 16, 8),),
        adapter_enabled=torch.ones(3, dtype=torch.int32),
        fully_sharded=True,
        tp_rank=3,
    )
    routing = (torch.tensor([0]), torch.tensor([0]))

    moe_lora_apply_w13(
        context,
        gate_up_out=torch.empty(2, 8),
        hidden_states=torch.empty(2, 32),
        lora_routing=routing,
    )
    moe_lora_apply_w2(
        context,
        down_out=torch.empty(2, 32),
        silu_out=torch.empty(2, 16),
        lora_routing=routing,
    )

    calls = punica_wrapper.add_lora_fused_moe.call_args_list
    assert calls[0].kwargs["fully_sharded"] is True
    assert calls[1].kwargs["fully_sharded"] is True
    assert calls[1].kwargs["offset"] == 48


@pytest.mark.parametrize(
    ("index_mapping", "lora_index_to_id", "expected_no_lora"),
    [
        ((0, 0), [101, 102], True),  # adapter id 0 = no lora
        ((101, 101), [101, 102], False),  # every token on adapter 101
        ((101, 0), [101, 102], False),  # mixed: one active token
        ((-1, -1), [], True),  # nothing registered, nothing active
    ],
)
def test_decode_metadata_refreshes_no_lora_with_real_mapping(index_mapping, lora_index_to_id, expected_no_lora) -> None:
    # no_lora flows through the base chain: index_mapping carries adapter
    # ids (0 and -1 both mean "no lora"); no_lora = all-sentinel batch.
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.lora.layers.utils import LoRAMapping

    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.utils import AscendDeviceType

    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ),
        patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=AscendDeviceType.A2),
        set_current_vllm_config(VllmConfig()),
    ):
        wrapper = PunicaWrapperNPU(
            8,
            2,
            torch.device("cpu"),
            lora_config=SimpleNamespace(max_lora_rank=16, max_loras=2, fully_sharded_loras=False),
        )
    wrapper.update_metadata(
        LoRAMapping(index_mapping=index_mapping, prompt_mapping=(0, 0)),
        lora_index_to_id,
        2,
        100,
    )
    assert wrapper.no_lora is expected_no_lora


def _make_context(*, top_k, use_ep, local_num_experts, token_lora_indices):
    return SimpleNamespace(
        top_k=top_k,
        use_ep=use_ep,
        local_num_experts=local_num_experts,
        punica_wrapper=SimpleNamespace(token_lora_indices=token_lora_indices),
    )


def _simulate_dispatch(topk_ids, first_expert, last_expert):
    """Simulate npu_moe_init_routing_v2 (row_idx_type=0, count mode).

    Active pairs are sorted by expert id (stable in pair order) into the
    compacted head of the output; inactive pairs become -1.
    Returns (dest, sorted_pair_order) where dest[p] is pair p's destination
    row (or -1) and sorted_pair_order lists the active pairs by destination.
    """
    flat_experts = topk_ids.reshape(-1).tolist()
    active_pairs = [p for p, e in enumerate(flat_experts) if first_expert <= e < last_expert]
    by_expert = sorted(active_pairs, key=lambda p: flat_experts[p])
    dest = [-1] * len(flat_experts)
    for row, p in enumerate(by_expert):
        dest[p] = row
    return torch.tensor(dest, dtype=torch.int32), by_expert


@pytest.fixture
def ep_rank_patch(monkeypatch):
    """Patch the lazy get_ep_group import target used by the recovery."""

    def _patch(rank_in_group):
        class _FakeGroup:
            pass

        fake = _FakeGroup()
        fake.rank_in_group = rank_in_group

        import vllm.distributed.parallel_state as ps

        monkeypatch.setattr(ps, "get_ep_group", lambda: fake)

    return _patch


@pytest.mark.parametrize("num_ranks,seed", [(2, 0), (4, 0), (2, 1)])
def test_ep_recovery_matches_bruteforce(num_ranks, seed, ep_rank_patch):
    torch.manual_seed(seed)
    num_tokens, top_k, experts_per_rank = 12, 2, 8
    num_experts = num_ranks * experts_per_rank
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int64)
    token_lora_indices = torch.randint(-1, 2, (64,), dtype=torch.long)

    for rank in range(num_ranks):
        first, last = rank * experts_per_rank, (rank + 1) * experts_per_rank
        ep_rank_patch(rank)
        ctx = _make_context(
            top_k=top_k,
            use_ep=True,
            local_num_experts=experts_per_rank,
            token_lora_indices=token_lora_indices,
        )
        dest, order = _simulate_dispatch(topk_ids, first, last)
        expert_per_row, lora_per_row = _recover_moe_lora_routing_allgather(ctx, dest, topk_ids)

        num_rows = num_tokens * top_k
        assert expert_per_row.shape == (num_rows,)
        assert lora_per_row.shape == (num_rows,)

        flat_experts = topk_ids.reshape(-1)
        n_active = len(order)
        pair = torch.tensor(order, dtype=torch.long)
        # active rows: local expert id and the token's lora slot
        assert torch.equal(expert_per_row[:n_active], flat_experts[pair] - first)
        assert torch.equal(lora_per_row[:n_active], token_lora_indices[pair // top_k])
        # other-rank rows and the undefined tail must be disabled
        assert torch.all(lora_per_row[n_active:] == -1)
        # clamped into the local expert range, never OOB
        assert ((expert_per_row[n_active:] >= 0) & (expert_per_row[n_active:] < experts_per_rank)).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_no_ep_recovery_is_legacy_equivalent(seed, ep_rank_patch):
    torch.manual_seed(seed)
    num_tokens, top_k, num_experts = 9, 2, 16
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int64)
    token_lora_indices = torch.randint(-1, 2, (32,), dtype=torch.long)

    ctx = _make_context(
        top_k=top_k,
        use_ep=False,
        local_num_experts=num_experts,
        token_lora_indices=token_lora_indices,
    )
    dest, order = _simulate_dispatch(topk_ids, 0, num_experts)
    expert_per_row, lora_per_row = _recover_moe_lora_routing_allgather(ctx, dest, topk_ids)

    # legacy algorithm: abs + argsort over a complete permutation
    inv_perm = torch.argsort(torch.abs(dest))
    legacy_expert = topk_ids.reshape(-1)[inv_perm].to(torch.long)
    legacy_lora = token_lora_indices[(inv_perm // top_k).clamp_(max=31)]

    assert torch.equal(expert_per_row, legacy_expert)
    assert torch.equal(lora_per_row, legacy_lora)
    # every row is active without EP
    assert len(order) == num_tokens * top_k


def test_ep_all_rows_other_rank_stays_disabled(ep_rank_patch):
    """Rank whose local range receives zero pairs must disable every row."""
    num_tokens, top_k = 6, 2
    topk_ids = torch.zeros((num_tokens, top_k), dtype=torch.int64)  # all expert 0
    token_lora_indices = torch.zeros((16,), dtype=torch.long)  # all lora slot 0
    ep_rank_patch(3)  # rank 3 owns experts [24, 32): none active
    ctx = _make_context(
        top_k=top_k,
        use_ep=True,
        local_num_experts=8,
        token_lora_indices=token_lora_indices,
    )
    dest, order = _simulate_dispatch(topk_ids, 24, 32)
    assert not order  # nothing dispatched to this rank
    expert_per_row, lora_per_row = _recover_moe_lora_routing_allgather(ctx, dest, topk_ids)
    assert torch.all(lora_per_row == -1)
    assert torch.all(expert_per_row >= 0) and torch.all(expert_per_row < 8)


def test_prefers_split_lora_indices_when_present(ep_rank_patch):
    """With flash-comm off, prepare splits the batch per TP rank and stores
    the matching shard slots in split_lora_indices (padded with -1); the
    recovery must index those, not the global token_lora_indices."""
    num_tokens, top_k = 8, 2
    topk_ids = torch.randint(0, 16, (num_tokens, top_k), dtype=torch.int64)
    global_indices = torch.randint(0, 2, (32,), dtype=torch.long)
    # rank 1 shard: tokens 4..8 of the global batch, distinct slots
    shard_indices = torch.randint(0, 2, (num_tokens,), dtype=torch.long)
    ep_rank_patch(0)
    ctx = _make_context(
        top_k=top_k,
        use_ep=False,
        local_num_experts=16,
        token_lora_indices=global_indices,
    )
    ctx.split_lora_indices = shard_indices
    dest, order = _simulate_dispatch(topk_ids, 0, 16)
    expert_per_row, lora_per_row = _recover_moe_lora_routing_allgather(ctx, dest, topk_ids)
    for row, p in enumerate(order):
        assert int(lora_per_row[row]) == int(shard_indices[p // top_k])


def test_ep_with_split_indices_uses_shard_slots(ep_rank_patch):
    """EP + token-split prepare: shard slots still resolve per dispatched row,
    non-local rows disabled via -1."""
    num_tokens, top_k, experts_per_rank = 8, 2, 8
    topk_ids = torch.randint(0, 16, (num_tokens, top_k), dtype=torch.int64)
    shard_indices = torch.randint(0, 2, (num_tokens,), dtype=torch.long)
    ep_rank_patch(1)
    ctx = _make_context(
        top_k=top_k,
        use_ep=True,
        local_num_experts=experts_per_rank,
        token_lora_indices=torch.zeros((32,), dtype=torch.long),
    )
    ctx.split_lora_indices = shard_indices
    first, last = experts_per_rank, 2 * experts_per_rank
    dest, order = _simulate_dispatch(topk_ids, first, last)
    expert_per_row, lora_per_row = _recover_moe_lora_routing_allgather(ctx, dest, topk_ids)
    flat_experts = topk_ids.reshape(-1).tolist()
    for row, p in enumerate(order):
        assert int(expert_per_row[row]) == flat_experts[p] - first
        assert int(lora_per_row[row]) == int(shard_indices[p // top_k])
    for row in range(len(order), num_tokens * top_k):
        assert int(lora_per_row[row]) == -1


def test_shapes_are_value_independent(ep_rank_patch):
    """Graph-capturability: outputs must depend only on input shapes."""
    ep_rank_patch(0)
    token_lora_indices = torch.zeros((16,), dtype=torch.long)
    ctx = _make_context(
        top_k=2,
        use_ep=True,
        local_num_experts=8,
        token_lora_indices=token_lora_indices,
    )
    shapes = set()
    for fill in (0, 5, 15):  # different routing patterns, same shape
        topk_ids = torch.full((8, 2), fill, dtype=torch.int64)
        dest, _ = _simulate_dispatch(topk_ids, 0, 16)
        expert_per_row, lora_per_row = _recover_moe_lora_routing_allgather(ctx, dest, topk_ids)
        shapes.add((tuple(expert_per_row.shape), tuple(lora_per_row.shape)))
    assert len(shapes) == 1


def _legacy_chain(ctx, dest, topk_ids):
    """Reference: the historical recovery + build composition."""
    from vllm_ascend.lora.fused_moe import (
        _recover_moe_lora_routing_allgather,
    )
    from vllm_ascend.lora.punica_npu import build_combined_lora_idx_allgather

    expert, slot = _recover_moe_lora_routing_allgather(ctx, dest, topk_ids)
    return build_combined_lora_idx_allgather(slot, expert, ctx.adapter_enabled, ctx.num_experts)


@pytest.mark.parametrize("num_ranks", [2, 4])
@pytest.mark.parametrize("use_ep", [True, False])
def test_merged_combined_idx_matches_legacy_chain(num_ranks, use_ep, ep_rank_patch):
    # CPU mock test: check the merged-vs-legacy formula on the torch
    # reference implementation (_build_combined_lora_idx_allgather_torch);
    # bit-equality of the in-tree op against the reference is covered by
    # tests/ut/lora/test_lora_ops.py on NPU.
    from vllm_ascend.lora.fused_moe import _build_combined_lora_idx_allgather_torch

    torch.manual_seed(0)
    experts_per_rank = 8
    num_experts = num_ranks * experts_per_rank
    rank = 1 if use_ep else 0
    ep_rank_patch(rank)
    num_tokens, top_k = 24, 2
    topk_ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int64)
    token_lora_indices = torch.randint(-1, 2, (64,), dtype=torch.long)
    # include a disabled adapter
    adapter_enabled = torch.ones(3, dtype=torch.int32)
    adapter_enabled[1] = 0

    first, last = rank * experts_per_rank, (rank + 1) * experts_per_rank
    ctx = _make_context(
        top_k=top_k,
        use_ep=use_ep,
        local_num_experts=experts_per_rank,
        token_lora_indices=token_lora_indices,
    )
    ctx.adapter_enabled = adapter_enabled
    ctx.num_experts = experts_per_rank if use_ep else num_experts
    # the merged builder reads the stacks for num_experts
    ctx.w13_lora_a_stacked = (torch.empty(2, ctx.num_experts, 4, 8),)

    flat = topk_ids.reshape(-1)
    act = (flat >= first) & (flat < last) if use_ep else torch.ones_like(flat, dtype=torch.bool)
    order = act.nonzero().squeeze(1)
    dest = torch.full((flat.numel(),), -1, dtype=torch.int32)
    dest[order] = torch.randperm(order.numel(), dtype=torch.int32)

    merged = _build_combined_lora_idx_allgather_torch(ctx, dest, topk_ids)
    legacy = _legacy_chain(ctx, dest, topk_ids)
    diff = (merged != legacy).nonzero()[:5] if hasattr((merged != legacy), "nonzero") else ""
    assert torch.equal(merged, legacy), f"mismatch (first diffs at {diff})"
