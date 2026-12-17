from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import vllm_ascend.vllm_ascend_C  # noqa: F401  (registers torch.ops._C_ascend)

from vllm_ascend.lora.fused_moe import (
    AscendFusedMoEWithLoRA,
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
            moe_parallel_config=SimpleNamespace(tp_size=8, tp_rank=3, ep_rank=0, use_ep=use_ep),
            is_act_and_mul=is_act_and_mul,
        ),
        _shared_experts=shared_experts,
    )


def test_ascend_fused_moe_lora_initializes_skipped_upstream_fields() -> None:
    parallel_config = SimpleNamespace(tp_size=8, tp_rank=3, ep_rank=0, use_ep=False)
    shared_experts = torch.nn.Module()
    base_layer = SimpleNamespace(
        moe_config=SimpleNamespace(
            hidden_dim=4096,
            num_local_experts=256,
            num_experts=256,
            intermediate_size_per_partition=256,
            experts_per_token=8,
            moe_parallel_config=parallel_config,
            is_act_and_mul=True,
        ),
        _shared_experts=shared_experts,
    )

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


def test_ascend_fused_moe_lora_omits_shared_experts_attr_when_absent() -> None:
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(_make_base_layer(is_act_and_mul=False))

    assert not hasattr(wrapper, "_shared_experts")
    assert wrapper._w13_slices == 1
    assert wrapper.n_slices == 256 * 2


def test_moe_lora_apply_uses_adapter_enabled() -> None:
    punica_wrapper = Mock()
    # moe_lora_apply_w2 folds the return ("delta is not None" contract);
    # a fold-in-place dispatch returns None.
    punica_wrapper.add_lora_fused_moe.return_value = None
    context = SimpleNamespace(
        punica_wrapper=punica_wrapper,
        w13_lora_a_stacked=(torch.empty(2, 4, 8, 32),),
        w13_lora_b_stacked=(torch.empty(2, 4, 16, 8),),
        w2_lora_a_stacked=(torch.empty(2, 4, 8, 16),),
        w2_lora_b_stacked=(torch.empty(2, 4, 32, 8),),
        adapter_enabled=torch.ones(3, dtype=torch.int32),
        fully_sharded=False,
        tp_rank=0,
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
    assert calls[0].kwargs["adapter_enabled"] is context.adapter_enabled
    assert calls[1].kwargs["adapter_enabled"] is context.adapter_enabled
    assert calls[0].kwargs["fully_sharded"] is False
    assert calls[1].kwargs["fully_sharded"] is False
    assert calls[1].kwargs["offset"] == 0


def test_moe_lora_apply_skips_empty_ep_rank() -> None:
    punica_wrapper = Mock()
    context = SimpleNamespace(punica_wrapper=punica_wrapper)
    empty = (torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))

    moe_lora_apply_w13(context, gate_up_out="g", hidden_states="h", lora_routing=empty)
    moe_lora_apply_w2(context, down_out="d", silu_out="s", lora_routing=empty)

    punica_wrapper.add_lora_fused_moe.assert_not_called()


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
    ("index_mapping", "lora_index_to_id", "expected_no_lora"),
    [
        ((0, 0), [101, 102], True),  # adapter id 0 = no lora
        ((101, 101), [101, 102], False),  # every token on adapter 101
        ((101, 0), [101, 102], False),  # mixed: one active token
        ((-1, -1), [], True),  # nothing registered, nothing active
    ],
)
def test_decode_metadata_refreshes_no_lora(index_mapping, lora_index_to_id, expected_no_lora) -> None:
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


# EP-aware AllGather MoE LoRA routing recovery: synthetic expanded_row_idx
# tensors following the npu_moe_init_routing_v2 contract (flat pair-indexed,
# -1 = inactive) must recover the local expert id and lora slot per row, with
# other-rank rows disabled via the -1 sentinel.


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
