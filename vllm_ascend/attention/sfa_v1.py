from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import torch
import torch_npu
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pcp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadataBuilder
from vllm.model_executor.utils import replace_parameter
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import (
    AttentionBackend,  # type: ignore
    AttentionCGSupport,
    MLAAttentionImpl,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.utils import select_common_block_size

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.common_cp import (
    get_pcp_num_replicated_tokens,
    is_pcp_decode_sharding_enabled,
)
from vllm_ascend.attention.sparse_flash_mla import sparse_flash_mla, sparse_flash_mla_metadata
from vllm_ascend.attention.utils import (
    MLAPO_MAX_SUPPORTED_TOKENS,
    SFA_QSFA_TILE_SIZE,
    AscendCommonAttentionMetadata,
    PreprocessType,
    ascend_chunked_prefill_workspace_size,
    get_sfa_qsfa_packed_head_dim,
    get_tq_fused_slot_bytes,
    get_tq_packed_bytes,
    maybe_save_kv_layer_to_connector,
    notify_kv_cache_written,
    split_decodes_and_prefills,
    trans_rope_weight,
    transdata,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    attention_transfer_window,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    OFFLOAD_K_CACHE_NPU_INDEX,
    OFFLOAD_KV_CACHE_TUPLE_LEN,
    OFFLOAD_V_CACHE_NPU_INDEX,
)
from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla
from vllm_ascend.quantization.methods import (
    AscendW8A8DynamicLinearMethod,
    AscendW8A8LinearMethod,
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import (
    kvarn_hadamard,
    kvarn_mla_config,
    kvarn_mla_dequant,
    kvarn_mla_flush,
    kvarn_mla_tile_layout,
)
from vllm_ascend.quantization.methods.kv_cache.kvarn.runtime import (
    KVARN_REMAP_BS,
    KVarNRuntime,
    _kvarn_index_topk,
    is_kvarn_mla,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant.latent import TurboQuantLatent
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    dispose_layer,
    enable_sp,
    is_mtp_layer,
    is_rl_weight_update_enabled,
    maybe_trans_nz,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_ascend.worker.npu_input_batch import NPUInputBatch


# NoPE sparse MLA operator helpers.
SMLA_METADATA_SIZE = 1024
# GLM5Next's SFA path carries no learnable attention sink, but SparseFlashMla
# still requires a per-head float32 sinks tensor. This is the placeholder value
# the path has always used; whether -inf is the correct "no sink" value is a
# separate question, tracked outside this change.
SMLA_DEFAULT_SINK_VALUE = 1.0
# TQ4 is a quantization type of the KV-quant sparse flash attention operator
# (key_quant_mode=value_quant_mode=3, 386-byte KV slot), not a separate operator.
TQ_QUANT_MODE = 3
TQ_TILE_SIZE = 128


def generate_smla_plan(metadata, num_heads, head_dim, topk, cu_seqlens_q, topk_length):
    """Derive the operator's core-split plan for one specific set of inputs.

    ``cu_seqlens_q`` and ``topk_length`` have to be the very tensors the
    operator call will receive: the plan tells the kernel how many query rows to
    walk and how far into each row's indices to go, so a plan built over
    different ones makes it index past what it was handed. The metadata
    interface enforces the second half of that itself - with ori_mask_mode 0 and
    a non-zero ori_topk it rejects an absent ori_topk_length.
    """
    return sparse_flash_mla_metadata(
        num_heads_q=num_heads,
        num_heads_kv=1,
        head_dim=head_dim,
        cu_seqlens_q=cu_seqlens_q,
        seqused_ori_kv=metadata.seq_lens,
        ori_topk_length=topk_length,
        batch_size=metadata.seq_lens.numel(),
        # These are scheduler CPU scalars. Passing device max() results here
        # would force a host synchronization for each metadata build.
        max_seqlen_q=metadata.max_query_len,
        max_seqlen_ori_kv=metadata.max_seq_len,
        max_seqlen_cmp_kv=0,
        ori_topk=topk,
        cmp_topk=0,
        cmp_ratio=1,
        # No Mask, which is what the sparse ori_kv scenario asks for: the
        # selected indices are themselves the mask, since the indexer only ever
        # offers causally valid tokens. Anything other than 0 also makes the
        # kernel skip its softmax initialisation whenever no sequence has a
        # query longer than its KV - which is every ordinary decode step - and
        # a sparse gather does not write every accumulator slot, so the skipped
        # rows keep whatever the previous step left in them.
        ori_mask_mode=0,
        # Required to be 0 while cmp_kv is absent.
        cmp_mask_mode=0,
        # Only ori_mask_mode 4 may carry a bounded window on this product line.
        ori_win_left=-1,
        ori_win_right=-1,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=False,
        device=str(metadata.seq_lens.device),
    )


def build_smla_metadata(metadata, buffer, num_heads, head_dim, topk, cu_seqlens_q, topk_length):
    generated = generate_smla_plan(metadata, num_heads, head_dim, topk, cu_seqlens_q, topk_length)
    if generated.numel() != buffer.numel():
        # The persistent buffer is sized by the operator's fixed [1024] contract.
        # A generated plan of any other size means this build does not match the
        # operator this buffer was allocated for; say so here rather than letting
        # copy_ decide.
        raise ValueError(f"Sparse MLA plan must contain {buffer.numel()} int32 values, got {generated.numel()}.")
    buffer.copy_(generated)
    metadata.smla_metadata = buffer


def _view_cache_as_operator_pages(cache: torch.Tensor, block_size: int) -> torch.Tensor:
    """Expose oversized contiguous storage pages at operator block granularity."""
    storage_block_size = cache.shape[1]
    if storage_block_size == block_size:
        return cache
    if storage_block_size % block_size:
        raise ValueError(
            f"Sparse MLA storage block size {storage_block_size} is not divisible by operator block size {block_size}."
        )
    try:
        return cache.view(-1, block_size, *cache.shape[2:])
    except RuntimeError as err:
        raise ValueError("Sparse MLA oversized storage pages must support a zero-copy operator-page view.") from err


def sparse_mla(query, cache, indices, metadata, scale):
    """Attend to original latent KV, using the platform's NoPE operator."""
    cache = _view_cache_as_operator_pages(cache, metadata.block_size)
    if metadata.smla_metadata is not None:
        # The A5 DMA merges adjacent columns. Preserve the selected set while
        # sorting token positions and moving invalid padding to the end.
        sentinel = torch.iinfo(torch.int32).max
        sorted_indices = torch.where(indices >= 0, indices, sentinel).sort(dim=-1).values
        sorted_indices = torch.where(sorted_indices == sentinel, -1, sorted_indices)
        if metadata.smla_sinks is None:
            raise RuntimeError("Sparse MLA requires persistent sinks owned by SparseMLAMetadataState.")
        # MTP and shared indexers can reuse selections while positions advance.
        # Count the actual left-aligned prefix on every call, including target
        # FULL graphs whose query shape still matches the metadata capacity.
        topk_length = metadata.smla_topk_length[: query.shape[0]]
        metadata.smla_topk_length.zero_()
        # The builder refreshes this persistent mask outside graph capture.
        # A Python token count used here would freeze at the captured batch size.
        valid = metadata.smla_valid_mask[: query.shape[0]]
        topk_length.copy_((sorted_indices >= 0).sum(dim=-1, dtype=torch.int32).masked_fill(~valid, 0))
        cu_seqlens_q = metadata.query_start_loc
        if query.shape[0] != metadata.smla_topk_length.shape[0]:
            # Eager and piecewise execution trim graph-padding query rows.
            cu_seqlens_q = cu_seqlens_q.clamp(max=query.shape[0])
        build_smla_metadata(
            metadata,
            metadata.smla_metadata,
            query.shape[1],
            query.shape[2],
            sorted_indices.shape[-1],
            cu_seqlens_q,
            topk_length,
        )
        result = sparse_flash_mla(
            query.contiguous(),
            ori_kv=cache,
            ori_sparse_indices=sorted_indices,
            ori_block_table=metadata.block_table,
            cu_seqlens_q=cu_seqlens_q,
            seqused_ori_kv=metadata.seq_lens,
            ori_topk_length=topk_length,
            sinks=metadata.smla_sinks,
            metadata=metadata.smla_metadata,
            softmax_scale=scale,
            cmp_ratio=1,
            # Must match the mode the plan above was generated with.
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="TND",
            layout_kv="PA_BBND",
            topk_value_mode=1,
            return_softmax_lse=False,
        )
    else:
        result = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=query.contiguous(),
            key=cache,
            value=cache,
            sparse_indices=indices,
            scale_value=scale,
            sparse_block_size=1,
            block_table=metadata.block_table,
            actual_seq_lengths_query=metadata.query_start_loc[1:].to(torch.int32),
            actual_seq_lengths_kv=metadata.seq_lens.to(torch.int32),
            query_rope=None,
            key_rope=None,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            return_softmax_lse=False,
        )
    return result[0]


class SparseMLAMetadataState:
    """Persistent operator buffers for NoPE within the shared SFA builder.

    Sparse MLA fills lengths and the plan after receiving selected indices.
    Pool construction and scoring remain outside operator dispatch.
    """

    def __init__(self, kv_cache_spec, vllm_config, device, kernel_block_size=128, num_heads=None):
        block_size = kv_cache_spec.block_size
        if block_size <= 0 or block_size % kernel_block_size:
            raise ValueError("Sparse MLA block size must be a positive multiple of the SFA kernel block size.")
        self.split = block_size // kernel_block_size
        self.use_smla = get_current_hardware_profile().device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
        self.block_size = kernel_block_size
        self.table_stride = 1
        cache_block_size = vllm_config.cache_config.block_size
        expand_factor = max(cache_block_size // kernel_block_size, 1)
        table_width = cdiv(vllm_config.model_config.max_model_len, cache_block_size) * expand_factor
        self.block_table_buffer = torch.empty(
            # Mixed FULL graphs can append one padding request.
            vllm_config.scheduler_config.max_num_seqs + 1,
            table_width,
            dtype=torch.int32,
            device=device,
        )
        if self.use_smla:
            config = vllm_config.model_config.hf_text_config
            self.num_heads = (
                config.num_attention_heads // vllm_config.parallel_config.tensor_parallel_size
                if num_heads is None
                else num_heads
            )
            self.metadata_buffer = torch.empty(SMLA_METADATA_SIZE, dtype=torch.int32, device=device)
            self.length_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                1,
                dtype=torch.int32,
                device=device,
            )
            self.valid_mask_buffer = torch.empty_like(self.length_buffer, dtype=torch.bool)
            # ACL Graph replay reads the addresses captured on the first run,
            # so every tensor the operator consumes has to outlive the capture.
            # Allocate the sinks once here, next to the other persistent
            # operator buffers, and keep it for this state's lifetime.
            self.sinks = torch.full(
                (self.num_heads,),
                SMLA_DEFAULT_SINK_VALUE,
                dtype=torch.float32,
                device=device,
            )

    def prepare(self, metadata):
        expanded = metadata.block_table
        if expanded.shape[1] % self.split:
            raise ValueError("Sparse MLA received a partially expanded SFA block table.")
        width = expanded.shape[1] // self.table_stride
        if width > self.block_table_buffer.shape[1]:
            raise ValueError("Sparse MLA block table exceeds its persistent buffer.")
        table = self.block_table_buffer[: expanded.shape[0], :width]
        torch.div(expanded[:, :: self.table_stride], self.table_stride, rounding_mode="floor", out=table)
        metadata.block_table = table
        metadata.block_size = self.block_size
        if self.use_smla:
            positions = metadata.positions
            if positions.numel() > self.length_buffer.shape[0]:
                raise ValueError("Sparse MLA token count exceeds its persistent top-k buffer.")
            valid = torch.arange(positions.numel(), device=positions.device) < metadata.num_actual_tokens
            mask = self.valid_mask_buffer[: positions.numel()]
            mask[:, 0].copy_(valid)
            metadata.smla_valid_mask = mask
            metadata.smla_topk_length = self.length_buffer[: positions.numel()]
            metadata.smla_metadata = self.metadata_buffer
            metadata.smla_sinks = self.sinks
        return metadata


# npu_transpose_batchmatmul rejects operand dimensions >= 65536
TRANSPOSE_BMM_MAX_SUPPORTED_DIM = 65536


def _get_indexer_types(configs: tuple[Any, ...]) -> Any | None:
    for config in configs:
        if config is None:
            continue
        indexer_types = getattr(config, "indexer_types", None)
        if indexer_types is not None:
            return indexer_types
    return None


def _has_shared_indexer_layers(configs: tuple[Any, ...]) -> bool:
    indexer_types = _get_indexer_types(configs)
    if indexer_types is None:
        return False
    return any(isinstance(indexer_type, str) and indexer_type.lower() == "shared" for indexer_type in indexer_types)


def _get_config_bool(configs: tuple[Any, ...], attr: str) -> bool:
    for config in configs:
        if config is not None and hasattr(config, attr):
            return bool(getattr(config, attr))
    return False


class AscendSFABackend(AttentionBackend):
    accept_output_buffer: bool = True

    @staticmethod
    def get_name() -> str:
        return "ASCEND_SFA"

    @staticmethod
    def get_builder_cls():
        return AscendSFABackend.get_stock_builder_cls()

    @staticmethod
    def get_stock_builder_cls():
        """Stock (non-KVarN) builder resolution; also the inner builder the
        KVarN lifecycle builder delegates to."""
        if get_ascend_config().sparse_kv_offload_config.enabled:
            from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadMetadataBuilder

            return AscendSFAKVOffloadMetadataBuilder
        from vllm_ascend.attention.context_parallel.sfa_cp import resolve_sfa_metadata_builder

        return resolve_sfa_metadata_builder(get_current_vllm_config())

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_impl_cls() -> type["AscendSFAImpl"]:
        if get_ascend_config().sparse_kv_offload_config.enabled:
            from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl

            return AscendSFAKVOffloadImpl
        from vllm_ascend.attention.context_parallel.sfa_cp import resolve_sfa_impl

        return resolve_sfa_impl(get_current_vllm_config())

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [128]


@dataclass
class AscendSFAMetadata:
    """Metadata for MLACommon.

    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|
    num_actual_tokens: int  # Number of tokens excluding padding.
    slot_mapping: torch.Tensor
    seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor | None
    cum_query_lens: torch.Tensor
    block_table: torch.Tensor
    sin: torch.Tensor | None
    cos: torch.Tensor | None

    # For logging.
    num_input_tokens: int = 0  # Number of tokens including padding.
    pcp_slot_mapping: torch.Tensor | None = None
    pcp_prolog_local_slots: torch.Tensor | None = None
    pcp_prolog_global_slots: torch.Tensor | None = None
    # All PCP ranks must join prefill KV gathers even when a rank has only padding.
    pcp_has_global_prefill: bool = False
    # The dimension of the attention heads
    head_dim: int | None = None
    attn_mask: torch.Tensor = None
    # chunked prefill by default if no attn_states passed
    attn_state: AscendAttentionState = AscendAttentionState.ChunkedPrefill
    reshape_cache_event: torch.npu.Event = None
    num_decodes: int = 0
    num_decode_tokens: int = 0
    num_prefills: int = 0
    block_size: int = 0
    group_len: torch.Tensor | None = None
    group_key_idx: torch.Tensor | None = None
    group_key_cache_idx: torch.Tensor | None = None
    # Request identity for the Sparse KV offload resident LRU; only populated
    # by AscendSFAKVOffloadMetadataBuilder.
    req_ids_tensor: torch.Tensor | None = None
    token_to_req: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    query_start_loc: torch.Tensor | None = None
    max_query_len: int = 0
    max_seq_len: int = 0
    smla_metadata: torch.Tensor | None = None
    smla_topk_length: torch.Tensor | None = None
    smla_valid_mask: torch.Tensor | None = None
    smla_sinks: torch.Tensor | None = None


M = TypeVar("M", bound=AscendSFAMetadata)


def needs_pcp_kv_gather(attn_metadata: AscendSFAMetadata, is_decode_sharded: bool) -> bool:
    """Whether PCP ranks must exchange this step's KV.

    Only replicated decode-only steps already hold identical KV on every
    rank, including graph padding. Ranks without local prefill still join the
    gather when another rank has one.
    """
    return is_decode_sharded or attn_metadata.num_prefills > 0 or attn_metadata.pcp_has_global_prefill


def _int64_kv_slots(slots: torch.Tensor, attn_metadata: M) -> torch.Tensor:
    """Convert the KV slot mapping to int64 once per scheduling step.

    ``npu_kv_rmsnorm_rope_cache`` requires int64 cache indices while the SFA
    metadata carries int32 slots. Every layer of a step shares the same slot
    tensor, so cache the converted copy on the metadata object instead of
    re-casting it inside each layer's ``exec_kv`` (one Cast kernel per step
    instead of one per layer).
    """
    if slots.dtype == torch.int64:
        return slots
    cached = getattr(attn_metadata, "kv_slots_i64", None)
    if cached is None or cached[0] is not slots:
        cached = (slots, slots.to(torch.int64))
        attn_metadata.kv_slots_i64 = cached  # type: ignore[attr-defined]
    return cached[1]


@dataclass
class SFAForwardContext:
    """Parallel-layout inputs consumed by the shared SFA forward template."""

    actual_seq_lengths_query: torch.Tensor
    actual_seq_lengths_key: torch.Tensor
    kv_slot_mapping: torch.Tensor
    topk_num_tokens: int
    gather_full_o_proj: bool = False


class AscendSFAMetadataBuilder(MLACommonMetadataBuilder[AscendSFAMetadata]):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    def __init__(
        self,
        kv_cache_spec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[AscendSFAMetadata] | None = None,
        supports_dcp_with_varlen: bool = False,
    ):
        super().__init__(
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
            metadata_cls if metadata_cls is not None else AscendSFAMetadata,
            supports_dcp_with_varlen,
        )

        # Match the logical block size selected for BlockTable.
        self.kernel_block_size = select_common_block_size(kv_cache_spec.block_size, [AscendSFABackend])

        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        self.nope = layer.qk_rope_head_dim == 0
        self.nope_states: dict[int | None, SparseMLAMetadataState] = {}

        self.use_pcp = vllm_config.parallel_config.prefill_context_parallel_size > 1
        self.is_pcp_decode_sharded = is_pcp_decode_sharding_enabled(vllm_config)
        self.speculative_config = vllm_config.speculative_config
        self.decode_threshold = 1
        if self.speculative_config:
            spec_token_num = self.speculative_config.num_speculative_tokens
            self.decode_threshold += spec_token_num
            assert self.decode_threshold <= 16, (
                f"decode_threshold exceeded \
                npu_fused_infer_attention_score TND layout's limit of 16, \
                got {self.decode_threshold}"
            )
        self.reorder_batch_threshold = self.decode_threshold
        self.attn_mask_builder = AttentionMaskBuilder(self.device)

    def _prepare_parallel_metadata(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        cum_query_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        draft_index: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Customize metadata tensors for a parallel SFA layout."""
        return cos, sin, slot_mapping, {}

    def _update_parallel_slot_mapping(
        self,
        metadata: AscendSFAMetadata,
        slot_mapping: torch.Tensor,
        num_input_tokens: int,
    ) -> None:
        """Update optional parallel metadata after an outer layout wrapper."""
        return

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        return ascend_chunked_prefill_workspace_size(vllm_config)

    @classmethod
    def get_cudagraph_support(
        cls: type["AscendSFAMetadataBuilder"],
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        # Explicit override in case the underlying builder specialized this getter.
        # @override omitted only because of mypy limitation due to type variable.
        speculative_config = vllm_config.speculative_config
        if (
            speculative_config is not None
            and speculative_config.method == "dspark"
            and getattr(speculative_config, "enable_adaptive_verification", False)
        ):
            return AttentionCGSupport.ALWAYS
        return AttentionCGSupport.UNIFORM_BATCH

    def reorder_batch(self, input_batch: "NPUInputBatch", scheduler_output: "SchedulerOutput") -> bool:
        # No need to reorder for Ascend SFA
        return False

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs,
    ) -> AscendSFAMetadata:
        # common_prefix_len / fast_build are unused; kept for API compatibility.
        metadata = self._build_with_metadata_view(
            common_attn_metadata,
            lambda: self._build(common_attn_metadata, draft_index=None, pcp_context=kwargs.get("pcp_context")),
        )
        if (
            self.use_pcp
            and kwargs.get("pcp_context") is not None
            and needs_pcp_kv_gather(metadata, self.is_pcp_decode_sharded)
        ):
            assert metadata.pcp_slot_mapping is not None
            group = get_pcp_group()
            num_tokens = metadata.num_input_tokens
            rank_slots = metadata.pcp_slot_mapping[: group.world_size * num_tokens].view(group.world_size, num_tokens)
            num_replicated_tokens = get_pcp_num_replicated_tokens(
                metadata.num_decode_tokens, self.is_pcp_decode_sharded
            )
            local_slots = rank_slots[group.rank_in_group].contiguous()
            if num_replicated_tokens and group.rank_in_group != 0:
                # Replicated decode slots are masked outside rank 0, but each
                # rank still writes its locally computed decode KV.
                local_slots = torch.cat((rank_slots[0, :num_replicated_tokens], local_slots[num_replicated_tokens:]))
            metadata.pcp_prolog_local_slots = local_slots
            metadata.pcp_prolog_global_slots = rank_slots[:, num_replicated_tokens:].reshape(-1)
        return metadata

    def build_for_drafting(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        draft_index: int,
        **kwargs,
    ) -> AscendSFAMetadata:
        return self._build_with_metadata_view(
            common_attn_metadata,
            lambda: self._build(
                common_attn_metadata,
                draft_index=draft_index,
            ),
        )

    def _build_with_metadata_view(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        build_metadata: Callable[[], AscendSFAMetadata],
    ) -> AscendSFAMetadata:
        """Build against the default KV-cache view.

        Distributed layouts can override this hook to expose a temporary view
        while reusing the complete SFA metadata construction flow.
        """
        return build_metadata()

    def _build(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        draft_index: int | None = None,
        pcp_context: Any | None = None,
    ) -> AscendSFAMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        num_input_tokens = common_attn_metadata.num_input_tokens
        block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        pcp_slot_mapping = common_attn_metadata.slot_mapping
        slot_mapping = pcp_slot_mapping[:num_input_tokens]
        input_positions = common_attn_metadata.positions[:num_input_tokens].long()

        block_size = self.kernel_block_size

        cum_query_lens = common_attn_metadata.query_start_loc[1 : num_reqs + 1]
        seq_lens = common_attn_metadata.seq_lens[:num_reqs]

        # Prefer _seq_lens_cpu (always available, updated during draft
        # iterations) over seq_lens_cpu (None in async spec decode mode).
        if common_attn_metadata._seq_lens_cpu is not None:
            seq_lens_cpu = common_attn_metadata._seq_lens_cpu[:num_reqs]
        elif common_attn_metadata.seq_lens_cpu is not None:
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu[:num_reqs]
        elif self.nope:
            # MTP accepted counts are device-resident. NoPE operators use
            # device lengths and scheduler upper bounds, so need no CPU copy.
            seq_lens_cpu = None
        else:
            seq_lens_cpu = common_attn_metadata.seq_lens[:num_reqs].to("cpu")

        if self.nope:
            cos, sin = None, None
        else:
            cos, sin = get_cos_and_sin_mla(input_positions, use_cache=(draft_index is None))

        cos, sin, slot_mapping, parallel_metadata = self._prepare_parallel_metadata(
            common_attn_metadata,
            cos,
            sin,
            slot_mapping,
            cum_query_lens,
            seq_lens,
            draft_index,
        )

        metadata = self.metadata_cls(  # type: ignore
            num_input_tokens=num_input_tokens,
            num_actual_tokens=num_actual_tokens,
            cum_query_lens=cum_query_lens,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            slot_mapping=slot_mapping,
            pcp_slot_mapping=pcp_slot_mapping,
            pcp_has_global_prefill=bool(pcp_context is not None and pcp_context.global_batch.is_prefilling_np.any()),
            head_dim=self.model_config.get_head_size(),
            attn_mask=self.attn_mask_builder.get_attention_mask(common_attn_metadata.causal, self.model_config),
            attn_state=common_attn_metadata.attn_state,
            block_table=block_table,
            sin=None if sin is None else sin[:num_input_tokens],
            cos=None if cos is None else cos[:num_input_tokens],
            positions=input_positions,
            query_start_loc=common_attn_metadata.query_start_loc[: num_reqs + 1],
            max_query_len=common_attn_metadata.max_query_len,
            max_seq_len=common_attn_metadata.max_seq_len,
            block_size=block_size,
            **parallel_metadata,
        )
        (
            metadata.num_decodes,
            metadata.num_prefills,
            metadata.num_decode_tokens,
            _,
        ) = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=self.decode_threshold,
            treat_short_extends_as_decodes=not self.use_pcp,
        )
        if self.nope:
            self._prepare_nope_metadata(metadata, draft_index)
        return metadata

    def _prepare_nope_metadata(self, metadata: AscendSFAMetadata, draft_index: int | None) -> None:
        if draft_index not in self.nope_states:
            self.nope_states[draft_index] = SparseMLAMetadataState(
                self.kv_cache_spec, self.vllm_config, self.device, self.kernel_block_size
            )
        self.nope_states[draft_index].prepare(metadata)

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        **kwargs: Any,
    ) -> AscendSFAMetadata:
        return self.build(
            common_prefix_len=0,
            common_attn_metadata=common_attn_metadata,
            **kwargs,
        )

    def build_for_graph_capture(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
    ):
        if attn_state in {AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding}:
            attn_metadata = self.build(
                common_prefix_len=0,
                common_attn_metadata=common_attn_metadata,
            )
        else:
            raise NotImplementedError("Currently we only support building dummy metadata for DecodeOnly state")

        attn_metadata.attn_state = attn_state
        return attn_metadata


class AscendSFAImpl(MLAAttentionImpl):
    """
    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    # ``W_UV``/``W_UK_T`` are injected during ``process_weights_after_loading``
    # through ``replace_parameter``, which is ``setattr``-based and therefore
    # invisible to static analysis. These declarations are what let mypy resolve
    # the attributes at every use site; without them ``pre-commit`` fails with
    # `Cannot determine type of "W_UK_T"  [has-type]`.
    W_UV: torch.Tensor
    W_UK_T: torch.Tensor

    # A replicated MTP draft may inherit a PCP target's non-trivial interleave
    # value. With DCP disabled it does not change the draft KV-cache layout.
    supports_mtp_with_cp_non_trivial_interleave_size: bool = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        **kwargs,
    ) -> None:
        self.num_heads = num_heads
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        # MLA Args
        self.q_lora_rank = kwargs["q_lora_rank"]
        self.kv_lora_rank = kwargs["kv_lora_rank"]
        self.qk_nope_head_dim = kwargs["qk_nope_head_dim"]
        self.qk_rope_head_dim = kwargs["qk_rope_head_dim"]
        self.qk_head_dim = kwargs["qk_head_dim"]
        self.v_head_dim = kwargs["v_head_dim"]
        self.q_proj = kwargs["q_proj"] if self.q_lora_rank is None else kwargs["q_b_proj"]
        self.fused_qkv_a_proj = kwargs.get("fused_qkv_a_proj")
        self.kv_b_proj = kwargs["kv_b_proj"]
        self.o_proj = kwargs["o_proj"]
        self.indexer = kwargs["indexer"]
        self.g_proj = kwargs.get("g_proj")
        # NoPE sparse layers use the same SFA template and native prefill;
        # they do not need an upstream dense-MHA prefill backend.
        if self.qk_rope_head_dim == 0:
            self.supports_dense_mha_prefill = False
        self.kv_a_proj_with_mqa = kwargs.get("kv_a_proj_with_mqa")
        self.kv_a_layernorm = kwargs.get("kv_a_layernorm")
        self.q_a_layernorm = kwargs.get("q_a_layernorm")
        self.tp_size = get_tensor_model_parallel_world_size()
        self._skip_topk = bool(kwargs.get("skip_topk", False))
        self.topk_indices_buffer = kwargs.get("topk_indices_buffer")
        # Optional platform service injected by the model runner. Attention
        # stays independent of KVPP scheduling and the concrete transport.
        self.layerwise_kv_cache_hook: Any = None

        ascend_config = get_ascend_config()
        self.vllm_config = get_current_vllm_config()
        self.is_pcp_decode_sharded = is_pcp_decode_sharding_enabled(self.vllm_config)
        # SFA absorbs kv_b_proj (and, for KV consumers on PROLOG_V3, the fused
        # qkv/q projections) and disposes the source parameters. A disposed
        # parameter is no longer a valid destination for the in-place weight
        # updates that RL pushes through vLLM's layerwise reload, so those
        # sources must survive whenever such updates are possible.
        self.rl_weight_update_enabled = is_rl_weight_update_enabled(self.vllm_config)
        kv_transfer_config = self.vllm_config.kv_transfer_config
        self.is_kv_producer = kv_transfer_config is not None and kv_transfer_config.is_kv_producer
        self.is_kv_consumer = kv_transfer_config is not None and kv_transfer_config.is_kv_consumer

        self.sfa_qsfa_tile_size = SFA_QSFA_TILE_SIZE
        self.sfa_qsfa_packed_kv_head_dim = 0
        self.sfa_qsfa_k_nope_clip_alpha: torch.Tensor | None = None
        self.sfa_qsfa_kr_cache_dummy: torch.Tensor | None = None

        self.local_num_heads = self.num_heads
        self.layer_name = kwargs.get("layer_name")
        hf_config = self.vllm_config.model_config.hf_config
        hf_text_config = getattr(self.vllm_config.model_config, "hf_text_config", None)
        config_candidates = (hf_config, hf_text_config)
        index_cache_enabled = _get_config_bool(
            config_candidates,
            "use_index_cache",
        ) or _has_shared_indexer_layers(config_candidates)
        self.use_index_cache = self.skip_topk or index_cache_enabled
        self._is_mtp_layer = is_mtp_layer(hf_config, self.layer_name)
        self.skip_indexer_pre_process = self.skip_topk and not self._is_mtp_layer
        self.has_indexer = self.indexer is not None
        if not self.has_indexer and not self.skip_topk:
            raise ValueError(
                "Indexer is required for DSA unless skip_topk is enabled. "
                f"Got indexer=None, skip_topk={self.skip_topk}, "
                f"layer_name={self.layer_name}."
            )
        if not self.has_indexer and self.topk_indices_buffer is None:
            raise ValueError(
                "topk_indices_buffer is required when indexer is None and "
                f"skip_topk is enabled. layer_name={self.layer_name}."
            )
        # The indexer module owns its compute rules; SFA only keeps the
        # indexer head_dim for cache-layout composition on CP paths.
        if self.has_indexer:
            self.head_dim: int = self.indexer.head_dim  # 128
        else:
            self.head_dim = getattr(hf_config, "index_head_dim", 0)

        # Sparse C8 has two independent meanings in SFA:
        # - SFA packed KV cache for npu_kv_quant_sparse_flash_attention_vllm.
        # - C8 indexer cache for lightning indexer.
        # The user-facing switches control these layouts independently. LI C8
        # applies only to layers that own an indexer cache.
        self.enable_sparse_sfa_turboquant = ascend_config.enable_sparse_sfa_turboquant
        self.enable_sparse_sfa_c8 = ascend_config.enable_sparse_sfa_c8
        if self.enable_sparse_sfa_c8:
            self.c8_cache_dtype = kv_cache_dtype_str_to_dtype(
                self.vllm_config.cache_config.cache_dtype, self.vllm_config.model_config
            )

        if self.enable_sparse_sfa_turboquant:
            self.sfa_qsfa_packed_kv_head_dim = get_tq_fused_slot_bytes(self.kv_lora_rank, self.qk_rope_head_dim)
        elif self.enable_sparse_sfa_c8:
            self.sfa_qsfa_packed_kv_head_dim = get_sfa_qsfa_packed_head_dim(
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                self.sfa_qsfa_tile_size,
            )
        # Shared signed-Hadamard transform plus the ops-nn quantizer.
        self.turboquant = TurboQuantLatent() if self.enable_sparse_sfa_turboquant else None
        self.preprocess_type = PreprocessType.NATIVE

        self.enable_mlapo = bool(get_ascend_config().enable_mlapo)

        self.enable_sp = enable_sp()

        # KVarN tile-record latent cache (fp16 tail pool + int4 records).
        # The flag derives from the layer's OWN config context — not the
        # engine-wide ascend_config switch — so a spec-decode draft layer
        # kept bf16 via speculative_config.kv_cache_dtype is typed as a
        # plain latent cache (mirrors enable_sparse_sfa_c8/_turboquant,
        # which live on this impl for the same reason).
        self.enable_sparse_sfa_kvarn = is_kvarn_mla(self.vllm_config)
        if self.enable_sparse_sfa_kvarn:
            self._kvarn_bits, self._kvarn_group = kvarn_mla_config(self.vllm_config.cache_config.cache_dtype)
            assert self._kvarn_group == 128, "SFA main-cache block size is 128"
            R, ROPE = self.kv_lora_rank, self.qk_rope_head_dim
            self._rec = kvarn_mla_tile_layout(R, ROPE, self._kvarn_group, self._kvarn_bits)[5]
            self.wanted_pool_slots = 0
            self._pool_slots = 0
            self._lat_pool: torch.Tensor | None = None
            self._rope_pool: torch.Tensor | None = None
            self._cache: torch.Tensor | None = None
            self._b2s_t: torch.Tensor | None = None
            self._scratch_slot = 0
            self._ws_rows = 0
            KVarNRuntime.impls.append(self)

    @property
    def uses_packed_sfa_main_cache(self) -> bool:
        return bool(self.enable_sparse_sfa_c8 or self.enable_sparse_sfa_turboquant or self.enable_sparse_sfa_kvarn)

    @property
    def skip_topk(self) -> bool:
        return self._skip_topk

    @skip_topk.setter
    def skip_topk(self, value: bool) -> None:
        self._skip_topk = bool(value)
        if hasattr(self, "_is_mtp_layer"):
            self.skip_indexer_pre_process = self._skip_topk and not self._is_mtp_layer

    @property
    def runtime_has_indexer(self) -> bool:
        return self.has_indexer and not getattr(self, "skip_indexer_pre_process", False)

    @staticmethod
    def update_graph_params(
        update_stream,
        forward_context,
        num_tokens,
        vllm_config=None,
        speculative_config=None,
        draft_attn_metadatas=None,
    ):
        # sfa does not need to update graph params
        pass

    def process_weights_after_loading(self, act_dtype: torch.dtype):
        # kv_b_proj is absorbed into W_UK/W_UV below and then disposed, so it never runs a
        # matmul. What matters is that whichever quant method owns it left a dense weight
        # behind; a quantized one would have replaced it with a layout we cannot split.
        assert self.kv_b_proj.weight.dtype == act_dtype, (
            f"SFA absorbs kv_b_proj and needs it dense in {act_dtype}, "
            f"got {self.kv_b_proj.weight.dtype} from {type(self.kv_b_proj.quant_method).__name__}"
        )
        # NOTE: Weight will be reshaped next, we need to revert and transpose it.
        kv_b_proj_weight = torch_npu.npu_format_cast(self.kv_b_proj.weight.data, ACL_FORMAT_FRACTAL_ND).T
        assert kv_b_proj_weight.shape == (
            self.kv_lora_rank,
            self.local_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        ), (
            f"{kv_b_proj_weight.shape=}, "
            f"{self.kv_lora_rank=}, "
            f"{self.local_num_heads=}, "
            f"{self.qk_nope_head_dim=}, "
            f"{self.v_head_dim=}"
        )
        kv_b_proj_weight = kv_b_proj_weight.view(
            self.kv_lora_rank,
            self.local_num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )

        W_UK, W_UV = kv_b_proj_weight.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # NOTE: `W_UK`/`W_UV` must live at a stable address: in graph + RL
        # scenario the graph is captured once, so every later weight update
        # reload has to refresh the stored tensors in place instead of
        # rebinding the attributes to freshly allocated tensors.
        # `replace_parameter(..., prefer_copy=True)` does exactly that: it
        # copies into the existing storage while the new value stays
        # compatible, and rebinds only when shape/dtype/device actually
        # changes. This mirrors how upstream vLLM refreshes
        # `MLAAttention.W_UV`/`W_UK_T`, and unlike a plain `copy_` it cannot
        # raise on a shape mismatch.
        replace_parameter(
            self,
            "W_UV",
            W_UV.transpose(0, 1).contiguous(),  # (L, N, V) -> (N, L, V)
            prefer_copy=True,
        )
        replace_parameter(
            self,
            "W_UK_T",
            W_UK.permute(1, 2, 0).contiguous(),  # (L, N, P) -> (N, P, L)
            prefer_copy=True,
        )

        # Dispose kv_b_proj since it is replaced by W_UV and W_UK_T to save memory.
        # RL keeps it: it is the only source of W_UV/W_UK_T, so every weight
        # update re-derives them from this parameter and the parameter must stay
        # loadable (#15463).
        if not self.rl_weight_update_enabled:
            dispose_layer(self.kv_b_proj)
        self.preprocess_type = self._resolve_preprocess_type(act_dtype)

        if self.preprocess_type == PreprocessType.NATIVE:
            self.W_UK_T = maybe_trans_nz(self.W_UK_T)

        if self.preprocess_type == PreprocessType.PROLOG_V3 and self.enable_sparse_sfa_c8:
            if self.sfa_qsfa_kr_cache_dummy is None:
                self.sfa_qsfa_kr_cache_dummy = torch.empty(
                    0,
                    dtype=torch.bfloat16,
                    device=self.weight_dq.device,
                )

        if self.has_indexer:
            self.indexer.process_weights_after_loading()

        if self.enable_sparse_sfa_kvarn:
            # Bake the per-step Hadamard query rotation into W_UK_T / W_UV
            # (the cache stores ROTATED latents). Runs after the NATIVE
            # W_UK_T NZ transpose above: the absorb de-fractals, absorbs,
            # and re-applies the NZ policy.
            self._absorb_hadamard_weights(act_dtype)

    @staticmethod
    def _get_layer_quant_method(layer: torch.nn.Module | None):
        return getattr(getattr(layer, "quant_method", None), "quant_method", None)

    def _resolve_preprocess_type(self, act_dtype: torch.dtype) -> PreprocessType:
        quant_method = self._get_layer_quant_method(self.fused_qkv_a_proj)
        self._quant_type = type(quant_method) if quant_method is not None else None

        pp_type = self._fused_preprocess_type()
        if pp_type is not None and self._try_enable_type(pp_type, act_dtype):
            return pp_type
        return PreprocessType.NATIVE

    def _fused_preprocess_type(self) -> PreprocessType | None:
        """Return the enabled fused preprocess type, or None if it cannot run."""
        quant_method = self._get_layer_quant_method(self.fused_qkv_a_proj)
        qt = type(quant_method) if quant_method is not None else None

        # PROLOG_V3 takes precedence over MLAPO and is the default fused
        # preprocessing for quantized SFA layers in every deployment (plain
        # serving, PD KV producers and KV consumers). ``enable_dsa_cp`` is the
        # prefill/P-node route selector: it routes to AscendSFADSACPImpl,
        # which unconditionally disables fused preprocessing, so the two are
        # mutually exclusive by construction. The C8 switches only select the
        # KV cache layout and are orthogonal to this choice. Unquantized
        # layers keep the NATIVE chain outside KV consumers because the
        # unquantized weight preparation transposes fused_qkv_a_proj.weight
        # in place, which the NATIVE fallback still consumes.
        if getattr(self, "dcp_group", None) is None:
            prolog_v3_eligible = qt is not None or self.is_kv_consumer
            if prolog_v3_eligible and (
                qt is AscendW8A8DynamicLinearMethod or qt is AscendW8A8MXFP8DynamicLinearMethod or qt is None
            ):
                if not self._get_fused_type_unsupported_reasons(PreprocessType.PROLOG_V3):
                    return PreprocessType.PROLOG_V3

        eligible = qt is AscendW8A8LinearMethod and self.enable_mlapo
        if eligible and not self._get_fused_type_unsupported_reasons(PreprocessType.MLAPO):
            return PreprocessType.MLAPO

        return None

    def _try_enable_type(self, pp_type: PreprocessType, act_dtype: torch.dtype) -> bool:
        reasons = self._get_fused_type_unsupported_reasons(pp_type)
        if reasons:
            for msg in reasons:
                logger.warning_once(msg)
            return False
        if pp_type is PreprocessType.PROLOG_V3:
            self._process_weights_for_fused_prolog_v3()
        else:
            self._process_weights_for_fused_mlapo(act_dtype)
        return True

    def _get_fused_type_unsupported_reasons(self, pp_type: PreprocessType) -> list[str]:
        reasons = []
        if self.qk_rope_head_dim == 0:
            reasons.append("NoPE SFA currently uses native preprocessing; fused NoPE contracts are not enabled.")
        if self.kv_a_layernorm is None or self.q_a_layernorm is None:
            reasons.append("Fused preprocessing requires q_a_layernorm and kv_a_layernorm.")
        if self.fused_qkv_a_proj is None:
            reasons.append("fused_qkv_a_proj is None, mlapo is disabled.")

        quant_method = self._get_layer_quant_method(self.fused_qkv_a_proj)
        qt = type(quant_method) if quant_method is not None else None
        if pp_type is PreprocessType.PROLOG_V3:
            # Prolog's indexer query can carry quantization scales independently
            # of the MLA weight type. Preserve the native query for an
            # unquantized indexer, including layers that later toggle skip_topk.
            if self.has_indexer:
                wq_b = getattr(self.indexer, "wq_b", None)
                if not hasattr(wq_b, "weight_scale"):
                    reasons.append("PROLOG_V3 requires a quantized indexer query projection.")
            if self.enable_sparse_sfa_turboquant:
                reasons.append("PROLOG_V3 does not support the TurboQuant 4-bit latent cache.")
            if self.enable_sparse_sfa_kvarn:
                reasons.append(
                    "PROLOG_V3 writes the paged KV cache in-op; the KVarN pool+tile lifecycle needs native prep."
                )
            if qt is None and self.enable_sparse_sfa_c8:
                reasons.append("PROLOG_V3: C8 sparse requires quantized MLAPO.")
            if getattr(self.q_proj, "_chunk_size", 0):
                reasons.append("PROLOG_V3 does not support chunked q_proj weights yet.")
        elif pp_type is PreprocessType.MLAPO:
            if self.enable_sparse_sfa_turboquant:
                reasons.append("MLAPO does not support the TurboQuant 4-bit latent cache.")
            elif self.enable_sparse_sfa_kvarn:
                reasons.append(
                    "MLAPO writes the paged KV cache in-op; the KVarN pool+tile lifecycle needs native preprocessing."
                )
            elif self.enable_sparse_sfa_c8:
                reasons.append("MLAPO does not support sparse C8; use PROLOG_V3 instead.")

        return reasons

    def _process_weights_for_fused_prolog_v3(self) -> None:
        assert self.fused_qkv_a_proj is not None
        assert self.q_proj is not None

        qt = self._quant_type

        if qt is None:
            self.fused_qkv_a_proj.weight.data = self.fused_qkv_a_proj.weight.data.T

        fused_weight = self.fused_qkv_a_proj.weight.data
        weight_dq = fused_weight[..., : self.q_lora_rank].contiguous()
        weight_dkv_kr = fused_weight[..., self.q_lora_rank :].contiguous()
        if qt is not None:
            weight_uq_qr = self.q_proj.weight.data.contiguous()
        else:
            weight_uq_qr = self.q_proj.weight.data.T.contiguous()

        self.weight_dq = torch_npu.npu_format_cast(weight_dq, ACL_FORMAT_FRACTAL_NZ)
        self.weight_dkv_kr = torch_npu.npu_format_cast(weight_dkv_kr, ACL_FORMAT_FRACTAL_NZ)
        self.weight_uq_qr = torch_npu.npu_format_cast(weight_uq_qr, ACL_FORMAT_FRACTAL_NZ)

        if qt is AscendW8A8DynamicLinearMethod:
            q_scl = self.fused_qkv_a_proj.weight_scale[: self.q_lora_rank].contiguous()
            kv_scl = self.fused_qkv_a_proj.weight_scale[self.q_lora_rank :].contiguous()
            self.dequant_scale_w_dq = q_scl.view(1, -1).to(torch.float)
            self.dequant_scale_w_dkv_kr = kv_scl.view(1, -1).to(torch.float)
            self.dequant_scale_w_uq_qr = self.q_proj.weight_scale.data.view(1, -1).to(torch.float)
            if self.enable_sparse_sfa_c8:
                self.sfa_qsfa_k_nope_clip_alpha = torch.ones(
                    1,
                    dtype=torch.float32,
                    device=self.weight_dq.device,
                )
        elif qt is AscendW8A8MXFP8DynamicLinearMethod:
            w_scale = self.fused_qkv_a_proj.weight_scale
            w_scale = w_scale.transpose(0, 1)
            w_scale = w_scale.reshape(-1, w_scale.shape[1] * w_scale.shape[2])
            self.weight_dq_scale = w_scale[: self.q_lora_rank, ...]
            self.weight_dkv_kr_scale = w_scale[self.q_lora_rank :, ...]

            uq_scale = self.q_proj.weight_scale.data.transpose(0, 1)
            self.weight_uq_qr_scale = uq_scale.reshape(-1, uq_scale.shape[1] * uq_scale.shape[2])

        # Same reasoning as kv_b_proj: once the fused projections are consumed by
        # PROLOG_V3 they are pure load sources, but discarding their storage
        # breaks the next layerwise reload, so RL keeps them.
        if self.is_kv_consumer and not self.rl_weight_update_enabled:
            dispose_layer(self.fused_qkv_a_proj)
            dispose_layer(self.q_proj)
            torch.npu.empty_cache()

    # Processing the input parameters for MLAPO by reordering and transposing
    # QKV(and part of Q) weight, applying RoPE-related dimension transformations,
    # and handling quantization parameters.
    def _process_weights_for_fused_mlapo(self, act_dtype: torch.dtype):
        assert self.kv_a_proj_with_mqa is None
        assert self.fused_qkv_a_proj is not None

        kv_a_proj_wt = self.fused_qkv_a_proj.weight.data[..., self.q_lora_rank :].contiguous()
        q_a_proj_wt = self.fused_qkv_a_proj.weight.data[..., : self.q_lora_rank].contiguous()

        kv_a_proj_wt = kv_a_proj_wt.t().contiguous()
        kv_a_proj_wt = trans_rope_weight(kv_a_proj_wt, self.qk_rope_head_dim)
        kv_a_proj_wt = kv_a_proj_wt.t().contiguous()
        wd_qkv = torch.cat((kv_a_proj_wt, q_a_proj_wt), dim=-1)
        wd_qkv = wd_qkv.t().contiguous()
        wd_qkv = transdata(wd_qkv, block_size=(16, 32)).unsqueeze(0).contiguous()
        self.wd_qkv = torch_npu.npu_format_cast(wd_qkv, ACL_FORMAT_FRACTAL_NZ)

        kv_a_proj_deq_scl = self.fused_qkv_a_proj.deq_scale[self.q_lora_rank :].contiguous()
        q_a_proj_deq_scl = self.fused_qkv_a_proj.deq_scale[: self.q_lora_rank].contiguous()
        kv_a_proj_deq_scl = kv_a_proj_deq_scl.reshape(self.kv_lora_rank + self.qk_rope_head_dim, -1).contiguous()
        kv_a_proj_deq_scl = trans_rope_weight(kv_a_proj_deq_scl, self.qk_rope_head_dim)
        kv_a_proj_deq_scl = kv_a_proj_deq_scl.view(self.kv_lora_rank + self.qk_rope_head_dim).contiguous()
        self.deq_scale_qkv = torch.cat((kv_a_proj_deq_scl, q_a_proj_deq_scl), dim=-1).contiguous()

        kv_a_proj_qt_bias = self.fused_qkv_a_proj.quant_bias[self.q_lora_rank :].contiguous()
        q_a_proj_qt_bias = self.fused_qkv_a_proj.quant_bias[: self.q_lora_rank].contiguous()

        kv_a_proj_qt_bias = kv_a_proj_qt_bias.reshape(self.kv_lora_rank + self.qk_rope_head_dim, -1).contiguous()
        kv_a_proj_qt_bias = trans_rope_weight(kv_a_proj_qt_bias, self.qk_rope_head_dim)
        kv_a_proj_qt_bias = kv_a_proj_qt_bias.view(self.kv_lora_rank + self.qk_rope_head_dim).contiguous()
        self.quant_bias_qkv = torch.cat((kv_a_proj_qt_bias, q_a_proj_qt_bias), dim=-1).contiguous()

        wu_q = self.q_proj.weight.data
        wu_q = wu_q.t().reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        wu_q = trans_rope_weight(wu_q, self.qk_rope_head_dim)
        wu_q = wu_q.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim), -1)
        wu_q = transdata(wu_q, block_size=(16, 32)).unsqueeze(0).contiguous()
        self.wu_q = torch_npu.npu_format_cast(wu_q, ACL_FORMAT_FRACTAL_NZ)

        qb_deq_scl = self.q_proj.deq_scale.data
        qb_deq_scl = qb_deq_scl.reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        qb_deq_scl = trans_rope_weight(qb_deq_scl, self.qk_rope_head_dim)
        self.qb_deq_scl = qb_deq_scl.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim))

        qb_qt_bias = self.q_proj.quant_bias.data
        qb_qt_bias = qb_qt_bias.reshape(self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1)
        qb_qt_bias = trans_rope_weight(qb_qt_bias, self.qk_rope_head_dim)
        self.qb_qt_bias = qb_qt_bias.reshape(self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim))

        device = self.q_proj.weight.device
        self.gamma1 = self.q_a_layernorm.weight.data  # type: ignore[union-attr]
        self.beta1 = self.q_a_layernorm.bias.data  # type: ignore[union-attr]
        self.gamma2 = self.kv_a_layernorm.weight.data  # type: ignore[union-attr]
        self.quant_scale0 = self.fused_qkv_a_proj.input_scale.data
        self.quant_offset0 = self.fused_qkv_a_proj.input_offset.data
        self.quant_scale1 = self.q_proj.input_scale.data
        self.quant_offset1 = self.q_proj.input_offset.data
        self.ctkv_scale = torch.tensor([1], dtype=act_dtype, device=device)
        self.q_nope_scale = torch.tensor([1], dtype=act_dtype, device=device)

        # On KV consumers (decode-only) MLAPO uses the transformed weights built above;
        # the original fused_qkv_a_proj/q_proj weights and quant params are no longer
        # referenced, so drop them to save memory.
        if (
            self.vllm_config.kv_transfer_config is not None
            and self.vllm_config.kv_transfer_config.is_kv_consumer
            and self.vllm_config.scheduler_config.max_num_batched_tokens <= MLAPO_MAX_SUPPORTED_TOKENS
        ):
            self.fused_qkv_a_proj.weight = None
            self.fused_qkv_a_proj.deq_scale = None
            self.fused_qkv_a_proj.quant_bias = None
            self.q_proj.weight = None
            self.q_proj.deq_scale = None
            self.q_proj.quant_bias = None
            torch.npu.empty_cache()

    def forward_mha(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: M,
        k_scale: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        raise NotImplementedError("forward_mha is not supported for SFA attention. Use forward() instead.")

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: M,
        layer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError("forward_mqa is not supported for SFA attention. Use forward() instead.")

    def rope_single(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, N, D = x.shape
        S = 1
        x = x.view(B, N, S, D)
        x = torch_npu.npu_interleave_rope(x, cos, sin)
        return x.view(B, N, D)

    def exec_kv(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple,
        slots: torch.Tensor,
        attn_metadata: M,
    ):
        if self.qk_rope_head_dim == 0 and not self.enable_sparse_sfa_c8:
            assert self.kv_a_layernorm is not None
            values = self.kv_a_layernorm(kv_no_split.reshape(-1, self.kv_lora_rank))
            cache = kv_cache[0]
            # The hybrid cache configuration keeps NoPE main KV pages packed.
            torch_npu.npu_scatter_nd_update_(
                cache.view(-1, self.kv_lora_rank),
                slots[: values.shape[0]].view(-1, 1),
                values.to(cache.dtype),
            )
            return None, None
        if self.enable_sparse_sfa_kvarn:
            return self._kvarn_exec_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
        B = kv_no_split.shape[0]
        N = self.num_kv_heads
        S = 1
        # npu_kv_rmsnorm_rope_cache needs [B, N, S, D]
        kv_no_split = kv_no_split.view(B, N, S, self.kv_lora_rank + self.qk_rope_head_dim)
        cache_mode = "PA"
        # TQ4 must be checked before C8 because both return packed byte components.
        if self.enable_sparse_sfa_turboquant:
            assert self.kv_a_layernorm is not None
            assert self.turboquant is not None
            return turboquant_kv_rmsnorm_rope(
                kv_no_split,
                self.kv_a_layernorm.weight,
                cos,
                sin,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                turboquant=self.turboquant,
                epsilon=self.kv_a_layernorm.variance_epsilon,
            )

        # npu_kv_rmsnorm_rope_cache doesn't support C8 fp8 block quant;
        # all sparse-C8-SFA layers use custom_kv_rmsnorm_rope instead.
        if self.enable_sparse_sfa_c8:
            assert self.kv_a_layernorm is not None
            return custom_kv_rmsnorm_rope(
                kv_no_split,
                self.kv_a_layernorm.weight,
                cos,
                sin,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                epsilon=self.kv_a_layernorm.variance_epsilon,
                dst_type=self.c8_cache_dtype,
                tile_size=self.sfa_qsfa_tile_size,
            )

        torch_npu.npu_kv_rmsnorm_rope_cache(
            kv_no_split,
            self.kv_a_layernorm.weight,  # type: ignore[union-attr]
            cos,
            sin,
            _int64_kv_slots(slots, attn_metadata),
            kv_cache[1],
            kv_cache[0],
            epsilon=self.kv_a_layernorm.variance_epsilon,  # type: ignore[union-attr]
            cache_mode=cache_mode,
        )
        return None, None

    # Return `ql_nope`, `q_pe`
    def _q_proj_and_k_up_proj(self, x):
        q_nope, q_pe = (
            self.q_proj(x)[0]
            .view(-1, self.local_num_heads, self.qk_head_dim)
            .split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        )

        if (
            q_nope.dtype in [torch.float16, torch.bfloat16]
            and hasattr(torch_npu, "npu_transpose_batchmatmul")
            and q_nope.shape[0] < TRANSPOSE_BMM_MAX_SUPPORTED_DIM
        ):
            # Convert from (B, N, P) to (N, B, P) and multiply
            # (N, B, P) x (N, P, L) -> (B, N, L)
            ql_nope = torch_npu.npu_transpose_batchmatmul(
                q_nope,
                self.W_UK_T,
                perm_x1=(1, 0, 2),
                perm_x2=(0, 1, 2),
                perm_y=(1, 0, 2),
            )
        else:
            # Fallback for torch_npu builds without the fused op, unsupported
            # dtypes, or a token dim beyond the operand limit.
            # Convert from (B, N, P) to (N, B, P)
            q_nope = q_nope.transpose(0, 1)
            # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
            ql_nope = torch.bmm(q_nope, self.W_UK_T)
            # Convert from (N, B, L) to (B, N, L)
            ql_nope = ql_nope.transpose(0, 1)
        return ql_nope, q_pe

    def _v_up_proj(self, x):
        if hasattr(torch_npu, "npu_transpose_batchmatmul"):
            # aclnn TransposeBatchMatMul with perm_x1=(1,0,2) (internal
            # transpose) requires N*L < 65536 on older CANN binaries.
            #   - If satisfied: keep x as (B, N, L) and let the operator
            #     transpose internally, saving a contiguous copy.
            #   - Otherwise: explicit transpose to (N, B, L) and use
            #     perm_x1=(0,1,2), which downgrades the check to L < 65536.
            # TODO: CANN 9.2 removes the N*L<65536 check; once it is the
            # deployment baseline, collapse this branch to perm_x1=(1,0,2).
            if self.local_num_heads * self.kv_lora_rank < 65536:
                # (B, N, L) -> operator transposes internally -> (B, N, V)
                x = x.view(-1, self.local_num_heads, self.kv_lora_rank)
                x = torch_npu.npu_transpose_batchmatmul(x, self.W_UV, perm_x1=(1, 0, 2), perm_y=(1, 0, 2))
            else:
                # (B, N, L) -> (N, B, L) -> (B, N, V); perm_x1=(0,1,2) skips inner transpose
                x = x.view(-1, self.local_num_heads, self.kv_lora_rank).transpose(0, 1).contiguous()
                x = torch_npu.npu_transpose_batchmatmul(x, self.W_UV, perm_x1=(0, 1, 2), perm_y=(1, 0, 2))
            # (B, N, V) -> (B, N * V)
            x = x.reshape(-1, self.local_num_heads * self.v_head_dim)
        else:
            # (B, N, L) -> (N, B, L)
            x = x.view(-1, self.local_num_heads, self.kv_lora_rank).transpose(0, 1)
            # (N, B, L) x (N, L, V) -> (N, B, V)
            x = torch.bmm(x, self.W_UV)
            # (N, B, V) -> (B, N * V)
            x = x.transpose(0, 1).reshape(-1, self.local_num_heads * self.v_head_dim)
        return x

    def _sfa_preprocess_prolog_v3(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        attn_metadata: M | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        assert slot_mapping.numel() == hidden_states.shape[0], (
            "SFA Prolog V3 requires one cache index per input token, "
            f"got token_x={hidden_states.shape[0]} and cache_index={slot_mapping.numel()}."
        )
        assert self.q_a_layernorm is not None, "q_a_layernorm must be initialized for PROLOG_V3"
        assert self.kv_a_layernorm is not None, "kv_a_layernorm must be initialized for PROLOG_V3"

        qt = self._quant_type
        use_c8 = self.enable_sparse_sfa_c8

        common: dict[str, Any] = dict(
            weight_dq=self.weight_dq,
            weight_uq_qr=self.weight_uq_qr,
            weight_uk=self.W_UK_T,
            weight_dkv_kr=self.weight_dkv_kr,
            rmsnorm_gamma_cq=self.q_a_layernorm.weight.data,
            rmsnorm_gamma_ckv=self.kv_a_layernorm.weight.data,
            rmsnorm_epsilon_cq=self.q_a_layernorm.variance_epsilon,
            rmsnorm_epsilon_ckv=self.kv_a_layernorm.variance_epsilon,
            query_norm_flag=self.has_indexer,
            qc_qr_scale=1.0,
            kc_scale=1.0,
            cache_mode="PA_BSND",
            query_quant_mode=0,
        )
        kv_cache_nope = kv_cache[0]
        extra_kwargs: dict[str, Any] = {}
        if use_c8:
            # NOTE: no dict.update() here — the vLLM dynamo bytecode hook
            # rejects any "update" name in traced code when cudagraphs are
            # enabled, which breaks VLLM_DISABLE_COMPILE_CACHE=1 (fresh
            # tracing). A plain dict(...) rebuild is hook-safe and identical.
            extra_kwargs = dict(
                ckvkr_repo_mode=1,
                quant_scale_repo_mode=1,
                tile_size=self.sfa_qsfa_tile_size,
                k_nope_clip_alpha=self.sfa_qsfa_k_nope_clip_alpha,
            )
            kr_cache = self.sfa_qsfa_kr_cache_dummy
        else:
            kr_cache = kv_cache[1]
        rope_cos_ = cos.view(cos.shape[0], cos.shape[-1])
        rope_sin_ = sin.view(sin.shape[0], sin.shape[-1])
        # The caller forwards the per-step cached int64 slots, so the .to()
        # below is a no-op in production; kept for direct-call safety.
        cache_index = slot_mapping.view(-1).to(torch.int64)

        if qt is not None:
            if qt is AscendW8A8MXFP8DynamicLinearMethod:
                token_x, ds = torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=torch.float8_e4m3fn)
                branch = dict(
                    dequant_scale_x=ds.reshape(token_x.shape[0], -1).view(torch.float8_e8m0fnu),
                    dequant_scale_w_dq=self.weight_dq_scale.view(torch.float8_e8m0fnu),
                    dequant_scale_w_uq_qr=self.weight_uq_qr_scale.view(torch.float8_e8m0fnu),
                    dequant_scale_w_dkv_kr=self.weight_dkv_kr_scale.view(torch.float8_e8m0fnu),
                    weight_quant_mode=3,
                )
            else:
                assert qt is AscendW8A8DynamicLinearMethod, (
                    f"PROLOG_V3 only supports W8A8Dynamic or W8A8MXFP8 quant, "
                    f"got {qt}. Did _resolve_preprocess_type allow a new quant type?"
                )
                token_x, dequant_x = torch_npu.npu_dynamic_quant(hidden_states.contiguous())
                branch = dict(
                    dequant_scale_x=dequant_x.view(-1, 1),
                    dequant_scale_w_dq=self.dequant_scale_w_dq,
                    dequant_scale_w_uq_qr=self.dequant_scale_w_uq_qr,
                    dequant_scale_w_dkv_kr=self.dequant_scale_w_dkv_kr,
                    weight_quant_mode=2,
                )
        else:
            token_x = hidden_states
            branch = dict(
                dequant_scale_x=None,
                dequant_scale_w_dq=None,
                dequant_scale_w_uq_qr=None,
                dequant_scale_w_dkv_kr=None,
                weight_quant_mode=0,
            )

        ql_nope, q_pe, _, q_c, q_c_scale = torch_npu.npu_mla_prolog_v3(
            token_x=token_x,
            rope_sin=rope_sin_,
            rope_cos=rope_cos_,
            kv_cache=kv_cache_nope,
            kr_cache=kr_cache,
            cache_index=cache_index,
            kv_cache_quant_mode=3 if use_c8 else 0,
            **common,
            **branch,
            **extra_kwargs,
        )
        num_h = self.local_num_heads
        ql_nope = ql_nope.view(-1, num_h, self.kv_lora_rank)
        q_pe = q_pe.view(-1, num_h, self.qk_rope_head_dim)

        if self.has_indexer:
            if q_c is None:
                raise RuntimeError("npu_mla_prolog_v3 did not return query_norm for SFA indexer.")
            q_c = q_c.view(-1, self.q_lora_rank)
            if q_c_scale is not None:
                if qt is AscendW8A8MXFP8DynamicLinearMethod:
                    q_c_scale = q_c_scale.view(-1, q_c_scale.shape[-1])
                    q_c = (q_c, q_c_scale)
                else:
                    q_c = (q_c, q_c_scale.view(-1))
        elif self._quant_type is None:
            q_c = None

        return hidden_states, ql_nope, q_pe, q_c

    def _sfa_preprocess_mlapo(
        self,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        cos: torch.Tensor,
        sin: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        num_input_tokens: int = 0,
        attn_metadata: M | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """A3 MLAPO via ``torch.ops._C_ascend.mla_preprocess`` (W8A8, ≤ 1024 tokens)."""
        k_nope, k_pe = kv_cache[0], kv_cache[1]
        ql_nope = torch.empty(
            (num_input_tokens, self.W_UK_T.shape[0], k_nope.shape[-1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        q_pe = torch.empty(
            (num_input_tokens, self.W_UK_T.shape[0], k_pe.shape[-1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        q_c = torch.empty(
            (num_input_tokens, self.q_lora_rank),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        torch.ops._C_ascend.mla_preprocess(
            hidden_states,
            self.wd_qkv,
            self.deq_scale_qkv,
            self.gamma1,
            self.beta1,
            self.wu_q,
            self.qb_deq_scl,
            self.gamma2,
            cos,
            sin,
            self.W_UK_T,
            k_nope,
            k_pe,
            slot_mapping,
            quant_scale0=self.quant_scale0,
            quant_offset0=self.quant_offset0,
            bias0=self.quant_bias_qkv,
            quant_scale1=self.quant_scale1,
            quant_offset1=self.quant_offset1,
            bias1=self.qb_qt_bias,
            ctkv_scale=self.ctkv_scale,
            q_nope_scale=self.q_nope_scale,
            cache_mode="krope_ctkv",
            quant_mode="per_tensor_quant_asymm",
            enable_inner_out=True,
            q_out0=ql_nope,
            kv_cache_out0=k_nope,
            q_out1=q_pe,
            kv_cache_out1=k_pe,
            inner_out=q_c,
        )
        return hidden_states, ql_nope, q_pe, q_c

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata) -> None:
        """Allow an attention backend to supply indexer selection metadata."""
        return

    def _get_indexcache_topk_indices(self, num_tokens: int) -> torch.Tensor:
        if self.topk_indices_buffer is None:
            raise RuntimeError("IndexCache requires topk_indices_buffer when skip_topk is enabled.")
        topk_indices = self.topk_indices_buffer[:num_tokens]
        if topk_indices.dim() == 2:
            topk_indices = topk_indices.unsqueeze(1)
        return topk_indices

    def _update_indexcache_topk_indices(self, topk_indices: torch.Tensor) -> None:
        if self.topk_indices_buffer is None:
            return
        num_tokens = topk_indices.shape[0]
        topk_tokens = topk_indices.shape[-1]
        topk_indices_to_cache = topk_indices
        topk_indices_buffer = self.topk_indices_buffer[:num_tokens, :topk_tokens]
        if topk_indices_to_cache.dim() == 3 and topk_indices_buffer.dim() == 2:
            assert topk_indices_to_cache.shape[1] == 1
            topk_indices_to_cache = topk_indices_to_cache.squeeze(1)
        topk_indices_buffer.copy_(topk_indices_to_cache)

    def _tq_rotate_query(self, ql_nope: torch.Tensor, q_pe: torch.Tensor) -> torch.Tensor:
        assert self.turboquant is not None
        rotated = self.turboquant.forward(ql_nope)
        return torch.cat([rotated, q_pe], dim=-1).contiguous()

    def _turboquant_sfa(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        topk_indices: torch.Tensor,
        block_table: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        sparse_mode: int,
        return_softmax_lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        # TQ4 is a quantization type of this operator rather than a separate one.
        # Call it through torch_npu, i.e. the operator that ships with CANN,
        # instead of this repo's csrc binding of the same name.
        kwargs = {
            "key_dequant_scale": None,
            "value_dequant_scale": None,
            "block_table": block_table,
            "actual_seq_lengths_query": actual_seq_lengths_query,
            "actual_seq_lengths_kv": actual_seq_lengths_kv,
            "scale_value": self.scale,
            "key_quant_mode": TQ_QUANT_MODE,
            "value_quant_mode": TQ_QUANT_MODE,
            "sparse_block_size": 1,
            "layout_query": "TND",
            "layout_kv": "PA_BSND",
            "sparse_mode": sparse_mode,
            "attention_mode": 2,
            "quant_scale_repo_mode": 1,
            "tile_size": TQ_TILE_SIZE,
            "rope_head_dim": self.qk_rope_head_dim,
        }
        if return_softmax_lse:
            kwargs["return_softmax_lse"] = True
        result = torch_npu.npu_kv_quant_sparse_flash_attention(query, kv, kv, topk_indices, **kwargs)
        return result if isinstance(result, tuple) else (result, None, None)

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        if self.enable_sparse_sfa_kvarn:
            plan = getattr(attn_metadata, "kvarn_plan", None)
            if plan is not None and self._cache is not None:
                return self._kvarn_sparse_flash_attention(
                    ql_nope,
                    q_pe,
                    topk_indices,
                    attn_metadata,
                    actual_seq_lengths_query,
                    actual_seq_lengths_key,
                    plan,
                )
            # No KVarN plan or unbound cache (e.g. a kvarn-typed layer
            # running outside the KVarN builder): fall through to the
            # stock paged path, as the dissolved subclass did.
        if self.enable_sparse_sfa_turboquant:
            attn_out, _, _ = self._turboquant_sfa(
                self._tq_rotate_query(ql_nope, q_pe),
                kv_cache[0],
                topk_indices,
                attn_metadata.block_table if block_table is None else block_table,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                sparse_mode=3,
            )
            assert self.turboquant is not None
            return self.turboquant.inverse(attn_out)
        if self.qk_rope_head_dim == 0 and not self.enable_sparse_sfa_c8:
            return sparse_mla(ql_nope, kv_cache[0], topk_indices, attn_metadata, self.scale)
        if self.qk_rope_head_dim == 0:
            # Present packed NoPE cache with the logical page size used by its metadata.
            cache = kv_cache[0]
            kv_cache = (cache.view(-1, attn_metadata.block_size, *cache.shape[2:]), *kv_cache[1:])
        output = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=block_table,
        )
        if self.qk_rope_head_dim == 0:
            # As in floating NoPE, graph-capacity rows may be unwritten by the kernel.
            assert isinstance(output, torch.Tensor)
            valid = torch.arange(ql_nope.shape[0], device=ql_nope.device) < actual_seq_lengths_query[-1]
            output = output.masked_fill(~valid[:, None, None], 0)
        return output

    def _record_query_gather_context(
        self,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        attn_metadata: M,
    ) -> None:
        return

    def _get_indexer_attn_q_gather_handle(self, attn_metadata: M) -> torch.distributed.Work | None:
        return None

    def _parallel_query_gather_dim(self) -> int:
        """Dimension restored by an outer DCP query gather."""
        return 1

    def _prepare_kv_for_parallel(
        self,
        k_pe: torch.Tensor | None,
        k_nope: torch.Tensor | None,
        knope_scale: torch.Tensor | None,
        full_gather_o_proj_enabled: bool,
    ) -> tuple[
        torch.Tensor | None,
        list[torch.distributed.Work],
    ]:
        """Prepare native KV tensors for an optional parallel layout."""
        return None, []

    def _store_parallel_kv(
        self,
        k_pe: torch.Tensor | None,
        k_nope: torch.Tensor | None,
        knope_scale: torch.Tensor | None,
        fused_kv_no_split: torch.Tensor | None,
        kv_ag_handles: list[torch.distributed.Work],
        kv_cache: tuple[torch.Tensor, ...] | None,
        slot_mapping_sfa: torch.Tensor,
        attn_metadata: M,
        full_gather_o_proj_enabled: bool,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Store KV produced by native preprocessing."""
        if self.enable_sparse_sfa_kvarn:
            # KVarN's exec_kv writes the tail pools directly and returns
            # Nones; the packed C8/TQ re-scatter branch below does not apply.
            return k_pe, k_nope
        if self.uses_packed_sfa_main_cache:
            assert k_pe is not None
            assert k_nope is not None
            assert knope_scale is not None
            packed_kv = torch.cat(
                [
                    k_nope.view(-1, k_nope.shape[-1]),
                    # Flatten leading dimensions even when the RoPE feature dimension is zero.
                    k_pe.flatten(0, -2),
                    knope_scale.view(-1, knope_scale.shape[-1]),
                ],
                dim=-1,
            )
            packed_head_dim = self.sfa_qsfa_packed_kv_head_dim
            assert packed_kv.shape[-1] == packed_head_dim
            assert kv_cache is not None
            packed_kv = packed_kv.view(-1, packed_head_dim)
            DeviceOperator.scatter_cache(
                kv_cache[0].view(-1, packed_head_dim),
                slot_mapping_sfa[: packed_kv.shape[0]].view(-1, 1),
                packed_kv,
            )

        return k_pe, k_nope

    def _get_parallel_forward_context(
        self,
        attn_metadata: M,
        num_input_tokens: int,
        hidden_states: torch.Tensor,
    ) -> SFAForwardContext:
        return SFAForwardContext(
            actual_seq_lengths_query=attn_metadata.cum_query_lens,
            actual_seq_lengths_key=attn_metadata.seq_lens,
            kv_slot_mapping=self._get_sfa_kv_slot_mapping(attn_metadata),
            topk_num_tokens=num_input_tokens or hidden_states.shape[0],
        )

    def _prepare_native_hidden_states(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: M,
    ) -> torch.Tensor:
        return hidden_states

    def _finalize_o_proj(
        self,
        attn_output: torch.Tensor,
        output: torch.Tensor,
        gather_full_o_proj: bool,
    ) -> torch.Tensor:
        output[...] = self.o_proj(attn_output)[0]
        return output

    def _get_sfa_kv_slot_mapping(
        self,
        attn_metadata: M,
    ) -> torch.Tensor:
        return attn_metadata.slot_mapping

    def _compose_sfa_kv_cache(self, kv_cache) -> tuple[torch.Tensor, ...] | None:
        """Compose split cache handles into the tuple expected by SFA kernels.

        ``kv_cache`` contains only the main MLA cache owned by the attention
        layer, while ``self.indexer.k_cache.kv_cache`` contains the cache owned
        by the indexer layer. Their possible layouts are:

        - neither cache uses C8:
          main ``(k_cache, v_cache)`` + indexer ``(indexer_k_cache,)``
          -> ``(k_cache, v_cache, indexer_k_cache)``
        - packed main cache only (C8 or TQ4):
          main ``(packed_kv_cache,)`` + indexer ``(indexer_k_cache,)``
          -> ``(packed_kv_cache, indexer_k_cache)``
        - LI C8 only:
          main ``(k_cache, v_cache)`` +
          indexer ``(indexer_k_cache, indexer_scale_cache)``
          -> ``(k_cache, v_cache, indexer_k_cache, indexer_scale_cache)``
        - packed main cache and LI C8:
          main ``(packed_kv_cache,)`` +
          indexer ``(indexer_k_cache, indexer_scale_cache)``
          -> ``(packed_kv_cache, indexer_k_cache, indexer_scale_cache)``

        Static shared-index layers have no runtime indexer cache;
        for those layers, the main cache tuple is returned unchanged.
        """
        # TODO: Remove this recomposition once SFA kernels accept split
        # main/indexer cache handles directly. The allocator now owns them as
        # separate cache specs, while the current kernel path still expects the
        # legacy combined tuple layout.
        main_cache = kv_cache
        if main_cache is None:
            return None
        if self.qk_rope_head_dim == 0:
            # The page-strided allocator may retain an empty RoPE view for
            # the common MLA layout. It owns no storage and is not an input
            # to the NoPE operator.
            if len(main_cache) == 2 and main_cache[1].numel() == 0:
                return (main_cache[0],)
            if len(main_cache) != 1:
                raise RuntimeError("NoPE SFA requires one latent KV cache tensor.")
            # The indexer owns and consumes its own cache. No LightningIndexer
            # cache layout is imposed on this attention operator.
            return main_cache
        if not self.runtime_has_indexer:
            return main_cache

        # Sparse KV offload registers the main MLA cache as a 6-tuple
        # (k_npu, v_npu, k_cpu, v_cpu, topk_buffer_k, topk_buffer_v); the
        # attention kernels only consume the leading NPU pair.
        if len(main_cache) == OFFLOAD_KV_CACHE_TUPLE_LEN:
            main_cache = (main_cache[OFFLOAD_K_CACHE_NPU_INDEX], main_cache[OFFLOAD_V_CACHE_NPU_INDEX])

        indexer_cache = self.indexer.k_cache.kv_cache
        if indexer_cache is None:
            raise RuntimeError(f"SFA indexer cache is not initialized or bound. layer_name={self.layer_name}.")

        expected_main_tensors = 1 if self.uses_packed_sfa_main_cache else 2
        if len(main_cache) != expected_main_tensors:
            raise RuntimeError(
                f"SFA main cache expects {expected_main_tensors} tensor(s), "
                f"got {len(main_cache)} for layer_name={self.layer_name}."
            )

        expected_indexer_tensors = self.indexer.num_cache_tensors
        if len(indexer_cache) != expected_indexer_tensors:
            raise RuntimeError(
                f"SFA indexer cache expects {expected_indexer_tensors} tensor(s), "
                f"got {len(indexer_cache)} for layer_name={self.layer_name}."
            )
        return (*main_cache, *indexer_cache)

    def _get_indexer_attn_metadata(self) -> Any | None:
        """Fetch the indexer cache layer's own metadata, built by the indexer
        backend's builder; ``None`` when this layer has no runtime indexer."""
        if not self.runtime_has_indexer:
            return None
        own_prefix = self.indexer.k_cache.prefix
        prefixes = [own_prefix]
        kv_sharing_target = getattr(self, "kv_sharing_target_layer_name", None)
        if kv_sharing_target is not None:
            # Prefer the sharing target's cache view, but keep the draft
            # indexer's own independently built metadata as a valid fallback.
            # Some proposers register the draft indexer as its own metadata
            # dependency even when the physical cache is shared.
            target_base = kv_sharing_target.removesuffix(".attn")
            prefixes = [f"{target_base}.indexer.k_cache", own_prefix]
        forward_metadata = get_forward_context().attn_metadata
        indexer_metadata = None
        if isinstance(forward_metadata, dict):
            for prefix in prefixes:
                indexer_metadata = forward_metadata.get(prefix)
                if indexer_metadata is not None:
                    break
        if indexer_metadata is None:
            raise RuntimeError(
                f"No metadata was built for the indexer cache layer prefixes={prefixes}. layer_name={self.layer_name}."
            )
        return indexer_metadata

    def forward(
        self,
        layer_name,
        hidden_states: torch.Tensor,  # query in unified attn
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: M,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if self.enable_sparse_sfa_turboquant:
            assert self.turboquant is not None
            # Build the transform tensors outside graph capture.
            self.turboquant._initialize(hidden_states.device)
        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        if self.qk_rope_head_dim == 0:
            num_tokens = min(hidden_states.shape[0], attn_metadata.slot_mapping.shape[0])
            if get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL:
                num_tokens = min(num_tokens, attn_metadata.num_actual_tokens)
            if num_tokens == 0:
                return output.zero_()
            hidden_states = hidden_states[:num_tokens]
        gate_hidden_states = hidden_states if self.g_proj is not None else None

        composed_kv_cache = self._compose_sfa_kv_cache(kv_cache)
        assert composed_kv_cache is not None
        kv_cache = composed_kv_cache

        cos = attn_metadata.cos
        sin = attn_metadata.sin
        slot_mapping_sfa = self._get_sfa_kv_slot_mapping(attn_metadata)
        indexer_attn_metadata = self._get_indexer_attn_metadata()

        # Inputs and outputs may be padded for CUDA graphs
        num_input_tokens = hidden_states.shape[0] if self.qk_rope_head_dim == 0 else attn_metadata.num_input_tokens
        parallel_context = self._get_parallel_forward_context(
            attn_metadata,
            num_input_tokens,
            hidden_states,
        )
        actual_seq_lengths_query = parallel_context.actual_seq_lengths_query
        actual_seq_lengths_key = parallel_context.actual_seq_lengths_key

        fused_type: PreprocessType = self.preprocess_type
        # PROLOG_V3 serves every attention state (decode, spec decoding and
        # prefill); only MLAPO carries a per-call token-count limit.
        if self.preprocess_type == PreprocessType.MLAPO and num_input_tokens > MLAPO_MAX_SUPPORTED_TOKENS:
            fused_type = PreprocessType.NATIVE

        # IMPORTANT!
        # NOTE: With PIECEWISE ACL graphs, this method is executed in
        # eager-mode PyTorch. Even view and slice operations can add CPU
        # overhead without launching NPU kernels. Minimize PyTorch operations
        # in this method and benchmark changes to avoid regressions.
        # Inputs and outputs may contain DP or graph padding. Keep the
        # preallocated output for the caller while running attention only on
        # the token rows described by metadata, matching upstream backends.
        hidden_states = hidden_states[:num_input_tokens]
        if gate_hidden_states is not None:
            gate_hidden_states = gate_hidden_states[:num_input_tokens]

        if fused_type == PreprocessType.NATIVE:
            # Trim in the input layout before CP adds padding and shards it.
            hidden_states = self._prepare_native_hidden_states(hidden_states, attn_metadata)
            if gate_hidden_states is not None:
                gate_hidden_states = hidden_states

        if fused_type != PreprocessType.NATIVE:
            # Keep the raw hidden states for the indexer's k path: the fused
            # preprocess below returns new tensors and does not modify this
            # one in place.
            k_hidden_states = hidden_states if self.runtime_has_indexer else None
            wait_for_kv_layer_from_connector(layer_name)
            if self.layerwise_kv_cache_hook is not None:
                # The fused preprocess is the first operation that may read or
                # update the paged SFA and LI caches.
                self.layerwise_kv_cache_hook.wait_for_layer(layer_name)

            if fused_type == PreprocessType.PROLOG_V3:
                hidden_states, ql_nope, q_pe, q_c = self._sfa_preprocess_prolog_v3(
                    hidden_states=hidden_states,
                    kv_cache=kv_cache,
                    cos=cos,
                    sin=sin,
                    # npu_mla_prolog_v3 requires int64 cache indices; reuse
                    # the per-step conversion so all layers of a step share
                    # one Cast kernel (the .to() inside is a no-op on int64).
                    slot_mapping=_int64_kv_slots(slot_mapping_sfa, attn_metadata),
                    attn_metadata=attn_metadata,
                )
            else:
                hidden_states, ql_nope, q_pe, q_c = self._sfa_preprocess_mlapo(
                    hidden_states=hidden_states,
                    kv_cache=kv_cache,
                    cos=cos,
                    sin=sin,
                    slot_mapping=slot_mapping_sfa,
                    num_input_tokens=num_input_tokens,
                    attn_metadata=attn_metadata,
                )
        # native
        else:
            assert self.fused_qkv_a_proj is not None, "q lora is required for DSA."
            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
            q_c, kv_no_split = qkv_lora.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            assert self.q_a_layernorm is not None, "q_a_layernorm must be initialized"
            q_c = self.q_a_layernorm(q_c)

            # The prepared hidden states feed the indexer's k path (same stage
            # as the weights path input).
            k_hidden_states = hidden_states if self.runtime_has_indexer else None

            wait_for_kv_layer_from_connector(layer_name)
            if self.layerwise_kv_cache_hook is not None:
                # Q/KV projections above overlap the full-layer broadcast.
                # Wait before the first main or indexer cache access.
                self.layerwise_kv_cache_hook.wait_for_layer(layer_name)

            kv_outputs = self.exec_kv(
                kv_no_split,
                cos,
                sin,
                kv_cache,
                parallel_context.kv_slot_mapping,
                attn_metadata,
            )
            k_pe, k_nope = kv_outputs[:2]
            knope_scale = kv_outputs[2] if len(kv_outputs) == 3 else None
            # k_li no longer exists at this point: it is computed by
            # indexer.forward_k below and gathered at cache-write time, so
            # the fused gather below only carries the main KV.
            fused_kv_no_split, kv_ag_handles = self._prepare_kv_for_parallel(
                k_pe,
                k_nope,
                knope_scale,
                parallel_context.gather_full_o_proj,
            )

            ql_nope, q_pe = self._q_proj_and_k_up_proj(q_c)
            if self.qk_rope_head_dim:
                q_pe = self.rope_single(q_pe, cos, sin)
            self._record_query_gather_context(
                ql_nope,
                q_pe,
                attn_metadata,
            )

            (
                k_pe,
                k_nope,
            ) = self._store_parallel_kv(
                k_pe,
                k_nope,
                knope_scale,
                fused_kv_no_split,
                kv_ag_handles,
                kv_cache,
                self._get_sfa_kv_slot_mapping(attn_metadata),
                attn_metadata,
                parallel_context.gather_full_o_proj,
            )

        # A sharded-decode PCP rank can own no request but must still write
        # and gather KV with the other ranks.
        has_local_query = attn_metadata.num_actual_tokens > 0
        if self.runtime_has_indexer:
            # One unified indexer call: k path -> cache write -> top-k
            # selection (the selection kernel reads the freshly written
            # cache). MTP skip_topk layers still run the k path and the write
            # (compute_topk=False) so their cache stays up to date, then
            # reuse the shared top-k indices. Cache layout, RoPE, parallel
            # sequence lengths, and decode count all come from the indexer's
            # independently built metadata.
            assert k_hidden_states is not None
            assert indexer_attn_metadata is not None
            self._prepare_indexer_metadata(indexer_attn_metadata, attn_metadata)
            topk_indices = self.indexer(
                hidden_states,
                q_c,
                k_hidden_states,
                indexer_attn_metadata,
                compute_topk=not self.skip_topk and has_local_query,
                attn_q_gather_handle=self._get_indexer_attn_q_gather_handle(attn_metadata),
            )
            if self.skip_topk:
                topk_indices = self._get_indexcache_topk_indices(parallel_context.topk_num_tokens)
            elif self.use_index_cache and has_local_query:
                self._update_indexcache_topk_indices(topk_indices)
        elif self.skip_topk:
            # Static shared-index layers keep no runtime indexer cache and
            # only reuse the shared top-k indices.
            topk_indices = self._get_indexcache_topk_indices(parallel_context.topk_num_tokens)
        else:
            raise RuntimeError(f"skip_topk is False but indexer is None. layer_name={self.layer_name}.")

        # Notify for every layer that wrote the cache, not just indexer layers:
        # by this point all of the layer's KV (main + indexer) has been
        # scattered - indexer layers persisted it inside indexer.forward
        # above - so the connector can dispatch the PD pull.
        notify_kv_cache_written(self.layer_name or "")

        # Open the prefetch gate for every SFA layer. Some GLM-5.2 layers
        # reuse cached top-k indices and have no indexer, so recording this
        # inside the indexer's forward would leave their gate closed.
        with attention_transfer_window():
            if has_local_query:
                attn_output = self._execute_sparse_flash_attention_process(
                    ql_nope,
                    q_pe,
                    kv_cache,
                    topk_indices,
                    attn_metadata,
                    actual_seq_lengths_query,
                    actual_seq_lengths_key,
                )

        if has_local_query:
            attn_output = self._v_up_proj(attn_output)
        else:
            # The O-proj below still joins its PCP/TP collectives.
            attn_output = hidden_states.new_zeros((ql_nope.shape[0], self.local_num_heads * self.v_head_dim))
        if gate_hidden_states is not None:
            assert self.g_proj is not None
            attn_output.mul_(torch.sigmoid(self.g_proj(gate_hidden_states.contiguous())[0]))
        self._finalize_o_proj(
            attn_output,
            output[:num_input_tokens],
            parallel_context.gather_full_o_proj,
        )

        maybe_save_kv_layer_to_connector(layer_name, list(kv_cache))

        return output

    # ── KVarN tile-record latent cache (fp16 tail pool + int4 records) ──
    # Quantization mode of the SFA impl, exactly like sparse C8 / TurboQuant:
    # the branches above gate the shared hooks (exec_kv, preprocess
    # resolution, packed-cache composition); the methods below are the
    # KVarN-specific machinery. The per-step plan comes from the KVarN
    # metadata builder (attention/kvarn_sfa_v1.py); shared state lives in
    # quantization/methods/kv_cache/kvarn/runtime.py.

    def bind_persistent(self, persist, ws_rows: int) -> None:
        """Attach the builder's persistent state; allocate pools/workspace."""
        device = persist.pool_src.device
        self._ensure_pool(device)
        self._b2s_t = persist.b2s_t
        # Per-request valid selection counts (min(seq_len, topk)), written
        # by the builder every step — a persistent buffer so captured graphs
        # read fresh values at replay. The lightning indexer emits -1 in
        # topk slots beyond a request's sequence; the gather clamps those
        # to position 0 (harmless duplicates) and these lengths mask them.
        self._remap_lens = persist.remap_lens
        self._plain_lens = persist.plain_lens
        self._scratch_slot = persist.scratch_pool_row // self._kvarn_group
        R, ROPE = self.kv_lora_rank, self.qk_rope_head_dim
        KVarNRuntime.workspace(ws_rows, R, ROPE, device)
        self._ws_rows = ws_rows
        # MTP verify steps carry 1+K query rows per request through the same
        # remap path; pure decode keeps rows_per_req=1.
        spec = getattr(self.vllm_config, "speculative_config", None)
        rows_per_req = 1 + int(getattr(spec, "num_speculative_tokens", 0) or 0) if spec is not None else 1
        self._init_topk_remap_buffers(device, rows_per_req)

    def _init_topk_remap_buffers(self, device, rows_per_req: int = 1) -> None:
        """Constant tensors of the topk-remap path (built once).

        Selected tokens are compacted per query row into ``pad`` 16-aligned
        workspace rows (pad = ceil(topk/16)*16); the remapped sparse indices
        and the compact block table are then constant, so the whole remap
        materialize is fixed-shape and graph-stable. The request/dst/arange
        index tensors are constants too — built here once instead of per
        layer per step.

        ``rows_per_req`` = 1 for pure decode; 1+K for MTP verify steps, where
        each request carries K+1 query rows and every row gets its own
        ``pad``-row ws region (row g's selected token j lands at ws row
        g*pad + j; the op reads it via the identity block table, so the
        per-row indices are the constants g*pad + j).
        """
        topk = self._kvarn_topk()
        max_b = self._kvarn_max_reqs()
        bs = KVARN_REMAP_BS
        pad = ((topk + bs - 1) // bs) * bs
        self._remap_pad = pad
        self._remap_bs = bs
        self._remap_rows_per_req = rows_per_req
        max_rows = max_b * rows_per_req
        row_ids = torch.arange(max_rows, device=device)
        slot_ids = torch.arange(topk, device=device)
        # Per-row ws positions: row g, slot j -> ws row g*pad + j.
        self._remap_ti = (row_ids * pad).view(max_rows, 1, 1) + slot_ids.view(1, 1, topk)
        self._remap_ti = self._remap_ti.to(torch.int32).contiguous()
        # Identity block table over the FULL ws (every request's region):
        # ws block k holds ws rows [k*bs, k*bs+bs). Request b's rows sit at
        # global ws positions (b*R+g)*pad + j, so the table must span all
        # max_b*R*pad/bs blocks — one request's width would push request
        # b>=1's positions out of bounds.
        blocks_total = max_b * rows_per_req * pad // bs
        self._remap_bt = (
            torch.arange(blocks_total, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(max_b, blocks_total)
            .contiguous()
        )
        # [max_rows * topk] constants: request id per selected token (row //
        # rows_per_req), compact ws destination row, and the flat arange.
        self._remap_req = (row_ids // rows_per_req).repeat_interleave(topk)
        self._remap_dst = (row_ids * pad).unsqueeze(1) + slot_ids
        self._remap_dst = self._remap_dst.view(-1).to(torch.int64)
        self._remap_ar = torch.arange(max_rows * topk, device=device)
        # The sparse op masks topk positions by the key length (p < len[b]).
        # Decode ws positions are 0..topk-1, so the builder's per-request
        # min(seq, topk) masks exactly the valid slots. Verify row g of
        # request b sits at ws positions (b*R + g)*pad + j, so the bound must
        # ramp per request: len[b] = (b+1)*rows_per_req*pad covers exactly
        # request b's rows and nothing beyond. Slot validity is carried by
        # the -1s the op skips (its own padding contract, same as the stock
        # paged path).
        self._remap_full_lens = torch.arange(1, max_b + 1, dtype=torch.int32, device=device) * (rows_per_req * pad)

    def _kvarn_topk(self) -> int:
        return _kvarn_index_topk(self.vllm_config)

    def _kvarn_max_reqs(self) -> int:
        cfg = self.vllm_config
        return max(int(cfg.scheduler_config.max_num_seqs), 1)

    def _absorb_hadamard_weights(self, act_dtype: torch.dtype) -> None:
        """Fold the per-step Hadamard query rotation into W_UK_T / W_UV.

        The cache stores ROTATED latents. Instead of rotating the absorbed
        query every step (einsum with H) and un-rotating the attention
        output, bake H into the projections once at load time:

            ql_nope_rot = q_nope @ (W_UK_T @ H)   (was (q_nope @ W_UK_T) @ H)
            out         = out_rot @ (H @ W_UV)    (was (out_rot @ H) @ W_UV)

        Exact by matmul associativity; removes one cast + two einsums per
        layer per step. W_UK_T may be NZ-fractal from the NATIVE prep, so
        de-fractal -> absorb -> re-apply the NZ policy.
        """
        R = self.kv_lora_rank
        H = kvarn_hadamard(R, self.W_UV.device).to(act_dtype)  # [R, R]
        wuv = self.W_UV.data
        assert wuv.dtype == act_dtype, f"W_UV dtype {wuv.dtype} != {act_dtype}"
        wuv_abs = torch.einsum("rc,ncl->nrl", H, wuv).contiguous()
        replace_parameter(self, "W_UV", wuv_abs, prefer_copy=True)
        wuk = self.W_UK_T.data
        assert wuk.dtype == act_dtype, f"W_UK_T dtype {wuk.dtype} != {act_dtype}"
        wuk = torch_npu.npu_format_cast(wuk, ACL_FORMAT_FRACTAL_ND)  # no-op when already ND
        wuk_abs = maybe_trans_nz((wuk @ H).contiguous())
        replace_parameter(self, "W_UK_T", wuk_abs, prefer_copy=True)

    def _ensure_pool(self, device):
        need = self.wanted_pool_slots or 64
        if self._lat_pool is not None and self._pool_slots >= need:
            return
        # Growth must preserve live rows (a fresh-zeros realloc would wipe
        # every unflushed block).
        grow = max(need, self._pool_slots)
        G = self._kvarn_group
        new_lat = torch.zeros(grow, G, self.kv_lora_rank, dtype=torch.float16, device=device)
        new_rope = torch.zeros(grow, G, self.qk_rope_head_dim, dtype=torch.float16, device=device)
        if self._lat_pool is not None:
            new_lat[: self._pool_slots] = self._lat_pool
            new_rope[: self._pool_slots] = self._rope_pool
        self._lat_pool = new_lat
        self._rope_pool = new_rope
        self._pool_slots = grow

    # ── write path (branch-free, graph-capturable) ────────────────────
    def _kvarn_exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        self._ensure_pool(kv_no_split.device)
        if kv_cache is not None and len(kv_cache) > 0:
            self._cache = kv_cache[0]
        R, ROPE, G = (self.kv_lora_rank, self.qk_rope_head_dim, self._kvarn_group)
        # Mirror the stock C8/TQ decomposition (custom_kv_rmsnorm_rope):
        # interleave-rope needs the [B, N, S, D] input convention.
        T = kv_no_split.shape[0]
        kv4 = kv_no_split.view(T, 1, 1, R + ROPE)
        rms_in, rope_in = kv4.split([R, ROPE], dim=-1)
        k_nope, _ = torch_npu.npu_rms_norm(
            rms_in, self.kv_a_layernorm.weight, epsilon=self.kv_a_layernorm.variance_epsilon
        )
        k_rope = torch_npu.npu_interleave_rope(rope_in, cos, sin).reshape(T, ROPE)
        k_nope = k_nope.reshape(T, R)
        H = kvarn_hadamard(R, kv_no_split.device)
        lat_rot = torch.einsum("tr,rc->tc", k_nope.to(torch.float16), H)  # [T, R] fp16
        # Flat pool rows for this step's tokens. The builder precomputes
        # them once (identical for every layer); the identity check keeps
        # CP-sharded slot mappings on the safe in-layer fallback.
        plan = getattr(attn_metadata, "kvarn_plan", None)
        write_flat = getattr(plan, "write_flat", None) if plan is not None else None
        if write_flat is not None and slots is attn_metadata.slot_mapping and plan.write_len >= T:
            flat = write_flat[:T]
        else:
            # Masked full-size scatter: invalid/unassigned rows land in the
            # scratch pool slot (never read back) instead of boolean indexing,
            # keeping the op shape-stable for graph capture.
            sm = slots.reshape(-1).to(torch.int64)
            bad = sm < 0
            smc = torch.where(bad, torch.zeros_like(sm), sm)
            slot = self._b2s_t[smc // G]
            pos = smc % G
            bad = bad | (slot < 0)
            slot = torch.where(bad, torch.full_like(slot, self._scratch_slot), slot)
            pos = torch.where(bad, torch.zeros_like(pos), pos)
            flat = slot * G + pos
        self._lat_pool.view(-1, R)[flat] = lat_rot
        self._rope_pool.view(-1, ROPE)[flat] = k_rope.to(torch.float16)
        return None, None

    def flush_tiles(self, slots: list[int], blocks: list[int]) -> None:
        device = self._lat_pool.device
        slot_t = torch.tensor(slots, dtype=torch.int64, device=device)
        block_t = torch.tensor(blocks, dtype=torch.int64, device=device)
        latent = self._lat_pool[slot_t]  # [N, G, R] fp16 (rotated)
        rope = self._rope_pool[slot_t]  # [N, G, ROPE] fp16
        rec = kvarn_mla_flush(latent, rope, bits=self._kvarn_bits, sinkhorn_iters=self._sinkhorn_iters())
        self._cache.view(-1, self._rec)[block_t] = rec

    @staticmethod
    def _sinkhorn_iters() -> int:
        from vllm_ascend import envs

        return envs.KVARN_SINKHORN_ITERS

    # ── attention path (fixed-shape, graph-capturable) ────────────────
    def _kvarn_sparse_flash_attention(
        self,
        ql_nope,
        q_pe,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        plan,
    ):
        # Pure-decode steps (one query row per request) AND MTP verify steps
        # (decode_token_per_req = 1+K rows per request) use the topk-remap
        # path: materialize ONLY the indexer-selected tokens into a compact
        # 16-aligned workspace with constant remapped indices. Everything
        # is fixed-shape ([rows*topk] gathers), so the path is graph-stable.
        num_reqs = plan.num_reqs
        from vllm_ascend import envs as _envs

        # The remap path is THE decode path: fixed-shape and branch-free, so
        # capture bakes it into the decode graphs. It is correct for every
        # sequence length — the lightning indexer emits -1 in topk slots
        # beyond a request's sequence, the gather clamps those to position 0
        # (harmless duplicates), and the per-request remap_lens buffer
        # (min(seq_len, topk), written by the builder each step) masks them
        # in the sparse call. The remaining gates are shape-only (uniform
        # decode/verify), which is exactly the population the decode graphs
        # serve. Verify rows pass the -1s through to the sparse op (its own
        # padding contract, same as the stock paged path) because the
        # per-request length cannot express per-row counts.
        # The per-layer SFA metadata does not carry decode_token_per_req, so
        # the row count comes from the remap buffers' own constant (built
        # from the speculative config at bind time).
        # The fused dual-source op (Phase 4): reads the record cache and the
        # fp16 pools directly with REAL geometry (real block table, real
        # token positions, plain min(seq, topk) bounds) — no workspace, no
        # remap constants. Off by default (KVARN_FUSED_ATTN); the remap path
        # below is the validated fallback.
        if (
            _envs.KVARN_FUSED_ATTN
            and getattr(torch.ops._C_ascend, "kvarn_sparse_flash_attention", None) is not None
            and topk_indices.dtype == torch.int32
            and attn_metadata.block_table.dtype == torch.int32
            # Decode/verify only: prefill keeps the validated materialize
            # path (the joint-prefill case through the fused op degraded —
            # under investigation; prefill is a small fraction of tokens).
            and getattr(attn_metadata, "num_prefills", 0) == 0
        ):
            return self._kvarn_fused_attention(
                ql_nope, q_pe, topk_indices, attn_metadata, actual_seq_lengths_query, plan
            )
        rows_per_req = self._remap_rows_per_req
        if (
            not _envs.KVARN_DISABLE_REMAP
            and self._kvarn_topk() % self._remap_bs == 0
            and getattr(attn_metadata, "num_prefills", 0) == 0
            and ql_nope.shape[0] == num_reqs * rows_per_req
        ):
            return self._topk_remap_attention(
                ql_nope, q_pe, topk_indices, attn_metadata, actual_seq_lengths_query, num_reqs, rows_per_req
            )
        return self._block_materialize_attention(
            ql_nope, q_pe, topk_indices, attn_metadata, plan, actual_seq_lengths_query, actual_seq_lengths_key
        )

    def _topk_remap_gather(self, topk_indices, real_bt, num_reqs, rows_per_req: int = 1):
        """Gather the selected tokens' latent+rope rows (pool or record).

        Fixed-shape [num_reqs*rows_per_req*topk] gathers; branch-free (mask +
        where), so the remap materialize is graph-capturable. ``rows_per_req``
        is 1 for pure decode and 1+K for MTP verify (each query row carries
        its own topk selection into its own ws region). Returns bf16 rows.
        """
        R, ROPE, G = (self.kv_lora_rank, self.qk_rope_head_dim, self._kvarn_group)
        NB = R // 2
        topk = topk_indices.shape[-1]
        S = num_reqs * rows_per_req * topk
        max_t = real_bt.shape[1] * G - 1

        # [rows, 1, topk] -> flat [S]; clamp guards padded/dummy requests
        # whose selections may exceed the real block-table width.
        t = topk_indices.reshape(-1).to(torch.int64).clamp(0, max_t)  # [S]
        req = self._remap_req[:S]  # [S] constant: row // rows_per_req
        blk = real_bt[req, t // G]  # [S] physical block
        pos = t % G  # [S]
        slot = self._b2s_t[blk]  # [S]; <0 -> record
        from_pool = slot >= 0

        # pool source rows (rotated fp16)
        slot_s = torch.where(from_pool, slot, torch.full_like(slot, self._scratch_slot))
        pos_s = torch.where(from_pool, pos, torch.zeros_like(pos))
        lat_pool_g = self._lat_pool[slot_s, pos_s]  # [S, R] fp16
        rope_pool_g = self._rope_pool[slot_s, pos_s]  # [S, ROPE]

        # record source rows (per-token nibble gather)
        rec = self._cache.view(-1, self._rec)  # [num_blocks, REC]
        rec_rows = rec[blk]  # [S, REC] uint8
        ar_s = self._remap_ar[:S]  # [S] constant
        packed_g = rec_rows[:, : G * NB].view(S, G, NB)[ar_s, pos]  # [S, NB]
        # Contiguous nibble unpack + even/odd interleave (stack+reshape,
        # not strided 0::2/1::2 scatters — see kvarn_mla_dequant).
        lo = (packed_g & 0xF).to(torch.float16)
        hi = ((packed_g >> 4) & 0xF).to(torch.float16)
        # Signed-int4 nibbles (q - 8 encoding): >= 8 wraps negative.
        lo = lo - 16 * (lo > 7).to(torch.float16)
        hi = hi - 16 * (hi > 7).to(torch.float16)
        q16 = torch.stack((lo, hi), dim=-1).reshape(S, R)
        _, SCv, ZPv, SRv, RPv, _, _ = kvarn_mla_tile_layout(R, ROPE, G, self._kvarn_bits)
        scale_g = rec_rows[:, SCv : SCv + R * 2].view(torch.float16)  # [S, R]
        zp_g = rec_rows[:, ZPv : ZPv + R * 2].view(torch.float16)  # [S, R]
        srow_g = rec_rows[:, SRv : SRv + G * 2].view(torch.float16).view(S, G)[ar_s, pos]  # [S]
        lat_rec_g = ((q16 * scale_g + zp_g) * srow_g.unsqueeze(-1)).to(torch.bfloat16)
        rope_rec_g = (rec_rows[:, RPv : RPv + G * ROPE * 2].view(torch.float16).view(S, G, ROPE)[ar_s, pos]).to(
            torch.bfloat16
        )

        lat_sel = torch.where(from_pool.unsqueeze(-1), lat_pool_g.to(torch.bfloat16), lat_rec_g)
        rope_sel = torch.where(from_pool.unsqueeze(-1), rope_pool_g.to(torch.bfloat16), rope_rec_g)
        return lat_sel, rope_sel

    def _kvarn_fused_attention(self, ql_nope, q_pe, topk_indices, attn_metadata, actual_seq_lengths_query, plan):
        """One fused op call: dual-source load + dequant + sparse attention.

        The C8-family op takes the concatenated nope||rope query row and
        returns the nope-width attention output.
        """
        query = torch.cat([ql_nope, q_pe], dim=-1)
        if not query.is_contiguous():
            query = query.contiguous()
        from vllm_ascend import envs as _fenvs

        # Never evaluate the lens max inside a captured region (D2H sync).
        _dump_sig = (
            _fenvs.KVARN_FUSED_DUMP
            and not plan.captured
            and plan.num_reqs >= 2
            and int(self._plain_lens[: plan.num_reqs].max()) > 1000
        )
        out = torch.ops._C_ascend.kvarn_sparse_flash_attention(
            query=query,
            key=self._cache.view(-1, self._rec),
            value=self._cache.view(-1, self._rec),
            sparse_indices=topk_indices,
            lat_pool=self._lat_pool,
            rope_pool=self._rope_pool,
            b2s=self._b2s_t,
            block_table=attn_metadata.block_table,
            actual_seq_lengths_query=actual_seq_lengths_query,
            actual_seq_lengths_kv=self._plain_lens[: plan.num_reqs],
            scale_value=self.scale,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
            rope_head_dim=self.qk_rope_head_dim,
            kvarn_group=self._kvarn_group,
            kvarn_bits=self._kvarn_bits,
        )[0]
        if _dump_sig and KVarNRuntime.fused_dump_count < 12:
            KVarNRuntime.fused_dump_count += 1
            import os

            dump_dir = os.environ.get("KVARN_FUSED_DUMP_DIR", "/tmp/opencode/glm/fused_dump")
            os.makedirs(dump_dir, exist_ok=True)
            bt = attn_metadata.block_table
            blocks = torch.unique(bt[bt >= 0].to(torch.int64))
            cache_rows = self._cache.view(-1, self._rec)[blocks].cpu()
            torch.save(
                {
                    "query": query.cpu(),
                    "serve_out": out.cpu(),
                    "ti": topk_indices.cpu(),
                    "bt": bt.cpu(),
                    "asq": actual_seq_lengths_query.cpu(),
                    "lens": self._plain_lens[: plan.num_reqs].cpu(),
                    "b2s": self._b2s_t[:4096].cpu(),
                    "lat_pool": self._lat_pool.cpu(),
                    "rope_pool": self._rope_pool.cpu(),
                    "cache_rows": cache_rows,
                    "cache_blocks": blocks.cpu(),
                    "num_reqs": plan.num_reqs,
                    "rows_per_req": query.shape[0] // plan.num_reqs,
                    "scale": self.scale,
                },
                os.path.join(dump_dir, f"inputs_{KVarNRuntime.fused_dump_count - 1:02d}.pt"),
            )
        # W_UV carries the inverse rotation: return the rotated output as-is.
        return out

    def _remapped_attention_op(self, topk_indices, real_bt):
        """The one-call C++ wrapper for the whole remap path, when available.

        Returns None when the extension lacks the op, KVARN_ASCENDC=0, or
        the indexer's dtypes fall back (the torch path below handles them).
        """
        from vllm_ascend import envs as _envs

        if not _envs.KVARN_ASCENDC:
            return None
        op = getattr(torch.ops._C_ascend, "kvarn_remapped_attention", None)
        if op is None:
            return None
        if topk_indices.dtype != torch.int32 or real_bt.dtype != torch.int32:
            return None
        return op

    def _topk_remap_attention(
        self,
        ql_nope,
        q_pe,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        num_reqs,
        rows_per_req: int = 1,
    ):
        device = ql_nope.device
        topk = self._kvarn_topk()
        R, ROPE = (self.kv_lora_rank, self.qk_rope_head_dim)
        rows = num_reqs * rows_per_req

        lat_ws, rope_ws = KVarNRuntime.workspace(self._ws_rows, R, ROPE, device)
        # ql_nope is already in the rotated frame (H is baked into W_UK_T).
        q_rot = ql_nope if ql_nope.is_contiguous() else ql_nope.contiguous()
        real_bt = attn_metadata.block_table
        op = self._remapped_attention_op(topk_indices, real_bt)
        if op is not None:
            # One fused call per layer per step: block-table expansion,
            # gather+dequant into the compact ws, remapped index/length
            # selection, and the stock sparse op — all the glue the torch
            # fallback below spells out (bit-parity is pinned by
            # test_remapped_attention_matches_torch).
            return op(
                q_rot,
                q_pe,
                self._cache.view(-1, self._rec),
                self._lat_pool,
                self._rope_pool,
                self._b2s_t,
                topk_indices,
                real_bt,
                lat_ws,
                rope_ws,
                self._remap_dst,
                self._remap_ti,
                self._remap_bt,
                self._remap_lens,
                self._remap_full_lens,
                actual_seq_lengths_query,
                self.scale,
                self._scratch_slot,
                topk,
                real_bt.shape[1] * self._kvarn_group - 1,
                rows_per_req,
                num_reqs,
                self._remap_bs,
            )

        dst = self._remap_dst[: rows * topk]
        kernel_ok = self._try_gather_dequant_kernel(topk_indices, real_bt, dst, lat_ws, rope_ws, num_reqs, rows_per_req)
        if kernel_ok:
            pass  # kernel wrote the compact rows in place
        else:
            lat_sel, rope_sel = self._topk_remap_gather(topk_indices, real_bt, num_reqs, rows_per_req)
            lat_ws[dst] = lat_sel
            rope_ws[dst] = rope_sel

        lat_paged = lat_ws.view(-1, self._remap_bs, 1, R)
        rope_paged = rope_ws.view(-1, self._remap_bs, 1, ROPE)

        # Remapped indices for the sparse call: row g's slot j is the ws
        # position g*pad + j (a constant). For multi-row verify the indexer
        # emits -1 in the slots beyond a row's sequence; pass those through
        # (the op's own padding contract, same as the stock paged path)
        # instead of relying on the per-request length, which cannot express
        # per-row counts. Pure decode keeps the raw constants and masks via
        # remap_lens exactly as before.
        if rows_per_req == 1:
            ti = self._remap_ti[:num_reqs]
        else:
            raw = topk_indices.reshape(rows, 1, topk)
            ti = torch.where(raw >= 0, self._remap_ti[:rows], -1)

        # Key lengths: decode masks via the builder's per-request offset
        # bounds; verify rows span the whole per-request ws region, so the
        # constant full-region length applies and validity rides on the -1s.
        key_lens = self._remap_lens[:num_reqs] if rows_per_req == 1 else self._remap_full_lens[:num_reqs]
        out = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            q_rot,
            q_pe,
            (lat_paged, rope_paged),
            ti,
            attn_metadata,
            actual_seq_lengths_query,
            key_lens,
            block_table=self._remap_bt[:num_reqs],
            sparse_mode=3,
        )
        # W_UV carries the inverse rotation: return the rotated output as-is.
        return out

    def _try_gather_dequant_kernel(
        self, topk_indices, real_bt, dst, lat_ws, rope_ws, num_reqs, rows_per_req: int = 1
    ) -> bool:
        """One fused AscendC op for the whole remap gather+dequant+scatter.

        Returns False (caller falls back to the PyTorch path) when the
        custom-op package lacks the kernel or KVARN_ASCENDC=0.
        """
        from vllm_ascend import envs as _envs

        if not _envs.KVARN_ASCENDC:
            return False
        op = getattr(torch.ops._C_ascend, "kvarn_gather_dequant", None)
        if op is None:
            return False
        if topk_indices.dtype != torch.int32 or real_bt.dtype != torch.int32:
            return False
        # The kernel resolves each selection's block via realBt[s / topk],
        # i.e. one block-table row PER QUERY ROW: expand each request's row
        # rows_per_req times (tiny; contiguous for the kernel's GM access).
        if rows_per_req > 1:
            real_bt = (
                real_bt[:num_reqs]
                .unsqueeze(1)
                .expand(-1, rows_per_req, -1)
                .reshape(num_reqs * rows_per_req, real_bt.shape[1])
                .contiguous()
            )
        G = self._kvarn_group
        topk = self._kvarn_topk()
        max_t = real_bt.shape[1] * G - 1
        # The kernel handles both record (flushed) and pool (unflushed) rows,
        # including the scratch/padded entries — no host-side overlay needed.
        op(
            self._cache.view(-1, self._rec),
            topk_indices.reshape(-1),
            real_bt,
            self._b2s_t,
            self._lat_pool,
            self._rope_pool,
            dst,
            lat_ws,
            rope_ws,
            self._scratch_slot,
            topk,
            max_t,
        )
        return True

    def _block_materialize_attention(
        self,
        ql_nope,
        q_pe,
        topk_indices,
        attn_metadata,
        plan,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
    ):
        device = ql_nope.device
        R, ROPE, G = (self.kv_lora_rank, self.qk_rope_head_dim, self._kvarn_group)

        # Full-capacity workspace (persistent; includes the scratch block).
        lat_ws, rope_ws = KVarNRuntime.workspace(self._ws_rows, R, ROPE, device)

        if plan.captured:
            # Graph-stable path: always-run, capacity-padded. Padded entries
            # copy the scratch pool row / a valid record into scratch ws rows
            # that no block table or topk index references.
            lat_ws[plan.pool_dst_rows] = self._lat_pool.reshape(-1, R)[plan.pool_src_rows].to(torch.bfloat16)
            rope_ws[plan.pool_dst_rows] = self._rope_pool.reshape(-1, ROPE)[plan.pool_src_rows].to(torch.bfloat16)
            rec = self._cache.view(-1, self._rec)[plan.quant_block_ids]
            latent, rope = kvarn_mla_dequant(rec, R, ROPE, self._kvarn_bits, G, out_dtype=torch.bfloat16)
            lat_ws[plan.quant_dst_rows] = latent.reshape(-1, R)
            rope_ws[plan.quant_dst_rows] = rope.reshape(-1, ROPE)
        else:
            # Eager/piecewise path: exact-size short-circuits (host-count
            # branches are free here and skip all padding work).
            if plan.n_pool:
                lat_ws[plan.pool_dst_rows[: plan.n_pool]] = self._lat_pool.reshape(-1, R)[
                    plan.pool_src_rows[: plan.n_pool]
                ].to(torch.bfloat16)
                rope_ws[plan.pool_dst_rows[: plan.n_pool]] = self._rope_pool.reshape(-1, ROPE)[
                    plan.pool_src_rows[: plan.n_pool]
                ].to(torch.bfloat16)
            if plan.n_quant:
                rec = self._cache.view(-1, self._rec)[plan.quant_block_ids[: plan.n_quant]]
                latent, rope = kvarn_mla_dequant(rec, R, ROPE, self._kvarn_bits, G, out_dtype=torch.bfloat16)
                n_dst = plan.n_quant * G
                lat_ws[plan.quant_dst_rows[:n_dst]] = latent.reshape(-1, R)
                rope_ws[plan.quant_dst_rows[:n_dst]] = rope.reshape(-1, ROPE)

        # PA_BSND layout for the sparse op: [blocks, G, 1(head), dim]
        lat_paged = lat_ws.view(-1, G, 1, R)
        rope_paged = rope_ws.view(-1, G, 1, ROPE)

        # ql_nope is already in the rotated frame (H is baked into W_UK_T).
        q_rot = ql_nope if ql_nope.is_contiguous() else ql_nope.contiguous()
        out = DeviceOperator.execute_sparse_flash_attention_process(
            self,
            q_rot,
            q_pe,
            (lat_paged, rope_paged),
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table=plan.ws_block_table,
            sparse_mode=3,
        )
        # W_UV carries the inverse rotation: return the rotated output as-is.
        return out


def turboquant_kv_rmsnorm_rope(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    *,
    turboquant: TurboQuantLatent,
    epsilon: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TurboQuant counterpart of custom_kv_rmsnorm_rope.

    Returns the same (k_rope, k_nope, scale) byte views, so the caller packs and
    stores a TQ4 slot exactly the way it packs and stores a C8 one.
    """
    rms_in, rope_in = kv.split([kv_lora_rank, qk_rope_head_dim], dim=-1)
    k_nope, _ = torch_npu.npu_rms_norm(rms_in.reshape(-1, kv_lora_rank), gamma, epsilon=epsilon)
    k_rope = torch_npu.npu_interleave_rope(rope_in, cos, sin).reshape(-1, qk_rope_head_dim)

    # compress() returns one row per token: the packed nibbles followed by the two
    # fp16 bytes of s_t = ||latent|| / ||dequantized unit vector||, the factor
    # attention applies to rescale the whole slot.
    packed_bytes = get_tq_packed_bytes(kv_lora_rank)
    row = turboquant.compress(k_nope).reshape(k_nope.shape[0], -1)
    nibbles = row[:, :packed_bytes].view(torch.int8)
    scale = row[:, packed_bytes:].contiguous().view(torch.float16).reshape(-1, 1)

    # Pre-divide the rope half by s_t so attention rescales the whole slot with one
    # per-column multiply instead of a separate rope pass.
    k_rope = (k_rope.float() / (scale.float() + 1e-20)).to(torch.bfloat16).contiguous()
    return (
        k_rope.view(torch.int8),
        nibbles,
        scale.contiguous().view(torch.int8),
    )


def custom_kv_rmsnorm_rope(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    *,
    epsilon: float = 1e-5,
    dst_type: torch.dtype | int = torch.float8_e4m3fn,
    tile_size: int = SFA_QSFA_TILE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rms_in, rope_in = kv.split([kv_lora_rank, qk_rope_head_dim], dim=-1)
    k_nope, _ = torch_npu.npu_rms_norm(rms_in, gamma, epsilon=epsilon)
    k_rope = torch_npu.npu_interleave_rope(rope_in, cos, sin) if qk_rope_head_dim else rope_in

    prefix_shape = k_nope.shape[:-1]
    # npu_rms_norm returns a contiguous tensor, so the explicit
    # .contiguous() copy before the view is redundant.
    k_nope, knope_scale = torch_npu.npu_dynamic_block_quant(
        k_nope.view(-1, 1, kv_lora_rank),
        dst_type=dst_type,
        row_block_size=1,
        col_block_size=tile_size,
    )
    if dst_type == torch.int8:
        # Return byte views so the caller can concatenate all three components.
        return (
            k_rope.contiguous().view(torch.int8) if qk_rope_head_dim else k_nope.new_empty((*prefix_shape, 0)),
            k_nope.view(*prefix_shape, kv_lora_rank),
            knope_scale.to(torch.float32).view(*prefix_shape, -1).contiguous().view(torch.int8),
        )

    # A5 transports the BF16 rope and scale bytes through FP8-typed tensors.
    return (
        k_rope.view(torch.float8_e4m3fn),
        k_nope,
        knope_scale.view(knope_scale.shape[0], -1).view(torch.float8_e4m3fn),
    )
