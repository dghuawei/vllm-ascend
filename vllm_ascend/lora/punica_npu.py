# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

from vllm_ascend import envs
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS, lora_linear
from vllm_ascend.lora.utils import refresh_all_lora_classes
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


def build_combined_lora_idx_allgather(
    token_lora_mapping: torch.Tensor,
    expert_ids: torch.Tensor,
    adapter_enabled: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Per-row gather index into the flattened [max_loras * num_experts, ...]
    LoRA weight stacks: ``combined_idx[row] = lora_id[row] * num_experts +
    expert_id[row]``, or -1 when the row has no active adapter. Identical to
    the block historically inlined in add_lora_fused_moe; extracted so the
    w13 and w2 applies of one MoE layer can share a single build.
    """
    expert_idx = expert_ids.view(-1).to(torch.long)
    lora_idx_safe = token_lora_mapping.clamp(min=0)
    enabled = (token_lora_mapping >= 0) & adapter_enabled[lora_idx_safe].bool()
    return torch.where(
        enabled,
        lora_idx_safe * num_experts + expert_idx,
        torch.full_like(token_lora_mapping, -1),
    ).contiguous()


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase):
    """
    PunicaWrapperNPU is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    def __init__(self, max_num_batched_tokens: int, max_batches: int, device: torch.device | str, **kwargs):
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches, device)
        refresh_all_lora_classes()
        self._max_num_batched_tokens = max_num_batched_tokens
        self._lora_shrink_buffers: dict[tuple[int, int], torch.Tensor] = {}
        self.lora_config = kwargs.get("lora_config")
        ascend_device_type = get_ascend_device_type()
        self.ascend_device_type = ascend_device_type
        self._lora_custom_ops = get_current_hardware_profile().supports(HardwareCapability.LORA_CUSTOM_OPS)
        if not self._lora_custom_ops or (self.lora_config is not None and self.lora_config.max_lora_rank >= 128):
            from vllm.lora.ops.torch_ops import (
                bgmv_expand,
                bgmv_expand_slice,
                bgmv_shrink,
                sgmv_expand,
                sgmv_expand_slice,
                sgmv_shrink,
            )
        else:
            from vllm_ascend.lora.lora_ops import (
                bgmv_expand,
                bgmv_expand_slice,
                bgmv_shrink,
                sgmv_expand,
                sgmv_expand_slice,
                sgmv_shrink,
            )
        self.bgmv_expand = bgmv_expand
        self.bgmv_expand_slice = bgmv_expand_slice
        self.bgmv_shrink = bgmv_shrink
        self.sgmv_expand = sgmv_expand
        self.sgmv_expand_slice = sgmv_expand_slice
        self.sgmv_shrink = sgmv_shrink

        self._wrapper_id = next(_LORA_WRAPPER_IDS)
        _LORA_WRAPPERS[self._wrapper_id] = self
        self._no_lora_cpu = torch.tensor(True, dtype=torch.bool)
        if self._lora_custom_ops:
            torch.ops._C_ascend.set_lora_fast_kernel_enabled(bool(envs.VLLM_ASCEND_ENABLE_ADD_LORA_KERNEL))

    def update_metadata(
        self,
        mapping,
        lora_index_to_id,
        max_loras,
        vocab_size,
        **kwargs,
    ) -> None:
        super().update_metadata(
            mapping,
            lora_index_to_id,
            max_loras,
            vocab_size,
            **kwargs,
        )
        # PunicaWrapperBase computes this only for prefill. Decode must also
        # choose between the active-LoRA and base-only quantized MoE paths.
        self.no_lora = not any(lora_id > 0 for lora_id in mapping.index_mapping)
        # The add_lora ops consume the prefill metadata on every batch,
        # so prepare it for decode batches too.
        self._update_prefill_metadata(self.token_lora_indices)
        self._no_lora_cpu.fill_(self.no_lora)

    def _shrink_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_shrink(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            scale,
        )

    def _shrink_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        scale: float,
    ):
        self.bgmv_shrink(x, w_t_all, y, self._get_token_lora_indices(x), scale)

    def _expand_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            add_inputs,
        )

    def _expand_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        add_inputs: bool,
    ):
        self.bgmv_expand(x, w_t_all, y, self._get_token_lora_indices(x), add_inputs)

    def _expand_slice_prefill(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        # No LoRA request, so return directly
        if self.no_lora:
            return
        self.sgmv_expand_slice(
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _expand_slice_decode(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool,
    ):
        self.bgmv_expand_slice(
            x,
            w_t_all,
            y,
            self._get_token_lora_indices(x),
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _get_token_lora_indices(self, x: torch.Tensor) -> torch.Tensor:
        return torch.narrow(self._token_lora_indices, 0, 0, x.size(0))

    def _in_graph_mode(self) -> bool:
        try:
            return torch.npu.is_current_stream_capturing()
        except Exception:
            return False

    def _use_sgmv(self) -> bool:
        if not self.is_prefill:
            return False
        return not (self.ascend_device_type == AscendDeviceType._310P and self._in_graph_mode())

    def _apply_expand(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        w_t_all: torch.Tensor,
        y_offset: int,
        y_slice_size: int,
        add_inputs: bool = True,
    ):
        """
        Perform the ` y[:,y_offset:y_offset+y_slice_size]+=x@w_t_all`
        computation, which is suitable for the
        GEMM of lora'b.
        """

        expand_slice_fun: Callable = self._expand_slice_prefill if self._use_sgmv() else self._expand_slice_decode
        expand_slice_fun(y, x, w_t_all, y_offset, y_slice_size, add_inputs)

    def _apply_shrink(self, y: torch.Tensor, x: torch.Tensor, w_t_all: torch.Tensor, scale: float):
        """
        Perform the ` y+=x@w_t_all` computation, which is suitable for the
        GEMM of lora'a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        shrink_fun: Callable = self._shrink_prefill if self._use_sgmv() else self._shrink_decode
        shrink_fun(y, x, w_t_all, scale)
        y = y.view_as(y_org)

    def add_shrink(
        self,
        y: tuple[torch.Tensor, ...] | torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        scale: float,
        **kwargs,
    ):
        """
        Performs GEMM  for multiple slices of lora_a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.

        Semantics:
        for i in range(len(lora_a_stacked)):
            y[i] += (x @ lora_a_stacked[i]) * scale

        Args:
            y (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Output tensors
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weights
            scale (float): Scaling factor for the operation
        """

        x = x.view(-1, x.shape[-1])
        # TODO fuse these kernels
        for slice_idx in range(len(lora_a_stacked)):
            self._apply_shrink(y[slice_idx], x, lora_a_stacked[slice_idx], scale)

    def add_expand(
        self,
        y: torch.Tensor,
        x: tuple[torch.Tensor, ...] | torch.Tensor,
        lora_b_stacked: tuple[torch.Tensor, ...],
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs=True,
        **kwargs,
    ) -> None:
        """
        Performs GEMM and bias addition for multiple slices of lora_b.

        Semantics:
            for i in range(len(lora_b_stacked)):
                slice = output_slices[i]
                y[:, offset:offset+slice] += x[i] @ lora_b_stacked[i]
                offset += slice

        Args:
            y (torch.Tensor): Output tensor.
            x (Union[Tuple[torch.Tensor, ...], torch.Tensor]): Input tensors
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight
            output_slices (Tuple[int, ...]): Every slice's size
            offset_start (int): The starting position of y, defaults to 0
            add_inputs (bool):  Defaults to True.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        offset_left = offset_start
        for slice_idx in range(len(lora_b_stacked)):
            self._apply_expand(
                y,
                x[slice_idx],
                lora_b_stacked[slice_idx],
                offset_left,
                output_slices[slice_idx],
                add_inputs=add_inputs,
            )
            offset_left += output_slices[slice_idx]
        y = y.view_as(y_org)

    def add_lora_embedding(
        self, y: torch.Tensor, x: torch.Tensor, lora_b_stacked: torch.Tensor, add_inputs: bool = True, **kwargs
    ) -> None:
        """
        Applies lora  specifically for VocabParallelEmbeddingWithLoRA.

        Semantics:
            y += x @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_b_stacked (torch.Tensor): lora_b's weights.
            add_inputs (bool): Default to True.
        """

        if self.no_lora:
            return
        x = x.to(torch.float32)
        if self.ascend_device_type == AscendDeviceType._310P and self._in_graph_mode():
            # sgmv is not graph-capturable on 310P; the always-prepared
            # prefill metadata lets the per-token bgmv serve every batch.
            self._expand_decode(y, x, lora_b_stacked, add_inputs)
        else:
            self.sgmv_expand(x, lora_b_stacked, y, *self.prefill_metadata, add_inputs)

    def add_lora_dense(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        offset_start: int = 0,
        add_inputs: bool = True,
    ) -> None:
        """
        Performs the full `y += (x @ lora_a) @ lora_b * scale` LoRA apply as
        a shrink followed by an expand. The kernel for each step (gmm / the
        in-tree small-batch kernel / plain bgmv) is chosen inside the
        opaque ops from tensor shape and the process-wide dispatch flags
        (gmm work threshold, fast-kernel enable) -- there is no separate
        "fused"/atomic op to pick between here.
        """
        y2d = y.view(-1, y.shape[-1])
        x2d = x.view(-1, x.shape[-1])
        rank = lora_b_stacked[0].size(-1) if lora_b_stacked else 0
        buf = torch.empty((len(lora_a_stacked), x2d.size(0), rank), dtype=torch.float32, device=x2d.device)
        _, seq_len, lora_indices, _, _, _ = self.prefill_metadata
        torch.ops._C_ascend.add_lora_dense_shrink(
            buf,
            x2d,
            list(lora_a_stacked),
            lora_indices,
            seq_len,
            self.token_lora_indices,
            scale,
            self._no_lora_cpu,
        )
        torch.ops._C_ascend.add_lora_dense_expand(
            y2d,
            buf,
            list(lora_b_stacked),
            lora_indices,
            seq_len,
            self.token_lora_indices,
            list(output_slices),
            offset_start,
            add_inputs,
            self._no_lora_cpu,
        )

    def add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: tuple[torch.Tensor, ...] | None = None,
        **kwargs,
    ) -> None:
        """
        Applicable to linear-related lora.

        Semantics:
            for i in range(len(lora_a_stacked)):
                y[i] += (
                    x[i].unsqueeze(0) @ lora_a_stacked[
                    indices[i], layer_idx, :, :] @ lora_b_stacked[
                    indices[i], layer_idx, :, :]
                    * scale
                    ).squeeze(0)+lora_bias_stacked[i]

        Args:
            y (torch.Tensor): Output tensor. Will be changed in-place.
            x (torch.Tensor): Input tensor
            lora_a_stacked (Tuple[torch.Tensor, ...]): lora_a's weight.
            lora_b_stacked (Tuple[torch.Tensor, ...]): lora_b's weight.
            lora_bias_stacked (Optional[Tuple[torch.Tensor, ...]]): lora's bias.
            scale (float): Scaling factor.
            output_slices (Tuple[int, ...]): Every slice's size.
            buffer (Optional[Tuple[torch.Tensor, ...]]): Defaults to None.
        """

        if self.no_lora:
            return

        assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)

        if buffer is not None:
            self.add_shrink(buffer, x, lora_a_stacked, scale, **kwargs)
            self.add_expand(y, buffer, lora_b_stacked, output_slices, add_inputs=True, **kwargs)
            return

        lora_linear(
            self._wrapper_id,
            y,
            x,
            list(lora_a_stacked),
            list(lora_b_stacked),
            scale,
            list(output_slices),
        )

    def _lora_linear_kernel(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        lora_b_stacked: tuple[torch.Tensor, ...] | list[torch.Tensor],
        scale: float,
        output_slices: tuple[int, ...] | list[int],
    ) -> None:
        lora_a = tuple(lora_a_stacked)
        lora_b = tuple(lora_b_stacked)
        slices = tuple(output_slices)

        rank = lora_b[0].size(-1)
        if self._lora_custom_ops and rank < 128:
            self.add_lora_dense(y, x, lora_a, lora_b, scale, slices)
            return
        buffer = self._get_shrink_buffer(len(slices), x.size(0), rank, x.device)
        self.add_shrink(buffer, x, lora_a, scale)
        self.add_expand(y, buffer, lora_b, slices, add_inputs=True)

    def _get_shrink_buffer(
        self,
        n_slices: int,
        num_tokens: int,
        rank: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        key = (n_slices, rank)
        buf = self._lora_shrink_buffers.get(key)
        if buf is None or buf.shape[1] < num_tokens:
            alloc_rows = max(num_tokens, self._max_num_batched_tokens)
            buf = torch.zeros(
                (n_slices, alloc_rows, rank),
                dtype=torch.float32,
                device=device,
            )
            self._lora_shrink_buffers[key] = buf
        return tuple(buf[i][:num_tokens] for i in range(n_slices))

    def add_lora_fused_moe(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        *,
        expert_ids: torch.Tensor | None = None,
        adapter_enabled: torch.Tensor,
        fully_sharded: bool = False,
        partial_expand: bool = False,
        offset: int = 0,
        token_lora_mapping: torch.Tensor | None = None,
        group_list: torch.Tensor | None = None,
        group_list_type: int = 1,
        combined_idx: torch.Tensor | None = None,
        add_inputs: bool = True,
        phase: str = "full",
        shrink_buffers: tuple[list[torch.Tensor], bool] | None = None,
    ) -> tuple[list[torch.Tensor], bool] | None:
        """
        Ascend-native fused MoE LoRA: static-shape per-row gather via
        add_lora_moe_shrink/add_lora_moe_expand (gmm / the in-tree small-batch
        kernel / plain bgmv, chosen inside the opaque ops from tensor shape
        and the process-wide dispatch flags -- the same dispatcher used by
        the dense Linear LoRA path),
        instead of grouping rows by a data-dependent ``torch.unique`` over
        active LoRA ids. The previous ``torch.unique``/``nonzero`` version
        produced output whose *shape* depended on tensor values, which ACL
        Graph capture cannot record (it failed with an `aclnnUnique2` error
        as soon as `enforce_eager` was turned off) -- every tensor below has
        a shape that depends only on input shapes, never on values, so this
        stays graph-capturable.

        Return contract: every path folds the delta into ``y`` in place and
        returns None -- the gmm-expand-cannot-accumulate-into-its-own-output
        case (fully-sharded, slices cover the full width of ``y``) is handled
        entirely inside add_lora_moe_expand now (a scratch buffer + explicit
        fold), so it never surfaces to Python. ``phase="shrink"`` returns
        ``(buffers, used_gmm)`` -- the intermediate shrink buffers plus which
        kernel layout they're in, needed to pass back into ``phase="expand"``.

        Rows are already one-token-per-row. Each row needs the LoRA slot for
        (lora_id, expert_id), so we fold both into a single gather index into
        a ``[max_loras * num_experts, ...]`` view of the existing
        per-(lora, expert) weight stacks:
            combined_idx[row] = lora_id[row] * num_experts + expert_id[row]
        or -1 when the row has no active adapter, mirroring the -1 sentinel
        ``PunicaWrapperBase.token_lora_indices`` already uses. Built from
        (expert_ids, token_lora_mapping) when not already supplied -- the
        w13 and w2 applies of one MoE layer share one routing, so callers may
        build it once and pass it to both.

        group_list must reflect the real per-expert grouping whenever the
        batch could be large enough to trigger the GMM kernel internally
        (checked via ``lora_prefers_gmm``); a caller that has already
        confirmed GMM can't fire for this call may pass ``combined_idx``
        again as ``group_list`` (fast-kernel/bgmv only need the per-row
        index, not a real sorted grouping).

        add_inputs=False writes the LoRA delta into ``y`` without
        accumulating (used by the aux-stream overlap path: ``y`` is then an
        isolated delta buffer the caller folds into the GEMM output
        afterwards; the expand fully writes it, inactive rows as zero).

        partial_expand: fully-sharded w2-style apply only (input-sharded A,
        full rank). Skips the dedicated shrink all-reduce and expands this
        rank's partial sum into its tp_rank output slice; the MoE runner's
        final TP all-reduce completes the delta
        (sum_r(z_r @ B_r^T) == z_full @ B_r^T after reduction). The caller
        must guarantee the final reduction covers the expanded tensor.

        phase: split execution so the aux stream can overlap the shrink with
        the base GEMM:
          "shrink"  -- run add_lora_moe_shrink only and return the buffers
                       (no collective); the caller later passes them back
                       with
          "expand"  -- run the cross-rank collective (unless folded) and
                       add_lora_moe_expand into y.
        """
        if not self._lora_custom_ops:
            if phase != "full":
                raise NotImplementedError("phase-split MoE LoRA apply requires the fused Ascend kernels")
            return self._add_lora_fused_moe_bgmv(
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                expert_ids=expert_ids,
                adapter_enabled=adapter_enabled,
                fully_sharded=fully_sharded,
                offset=offset,
                token_lora_mapping=token_lora_mapping,
                combined_idx=combined_idx,
                add_inputs=add_inputs,
            )
        if token_lora_mapping is None and combined_idx is None:
            # Only needed for the index build; the prebuilt-combined path
            # does not touch it (and bare test wrappers may not carry it).
            token_lora_mapping = self.token_lora_indices

        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])
        if combined_idx is None:
            if expert_ids is None or token_lora_mapping is None:
                raise AssertionError(
                    "add_lora_fused_moe requires either combined_idx or (expert_ids, token_lora_mapping)"
                )
            # moe_lora_apply_w13/w2 share one routing per layer
            combined_idx = build_combined_lora_idx_allgather(
                token_lora_mapping,
                expert_ids,
                adapter_enabled,
                lora_a_stacked[0].shape[1],
            )
        if group_list is None:
            raise ValueError(
                "add_lora_fused_moe requires group_list -- pass the real "
                "per-expert group list, or combined_idx again as group_list "
                "when the caller has already confirmed lora_prefers_gmm is "
                "false for this batch"
            )

        n_slices = len(lora_a_stacked)
        max_loras = lora_a_stacked[0].shape[0]
        local_rank = lora_a_stacked[0].shape[-2]
        full_rank = lora_b_stacked[0].shape[-1]
        rank_sharded = local_rank != full_rank
        if phase == "expand":
            if shrink_buffers is None:
                raise ValueError('phase="expand" requires shrink_buffers from phase="shrink"')
            buffers, used_gmm = shrink_buffers
        else:
            buffers, used_gmm = torch.ops._C_ascend.add_lora_moe_shrink(
                x2d,
                list(lora_a_stacked),
                combined_idx,
                group_list,
                1.0,
                self._no_lora_cpu,
                fully_sharded,
                group_list_type,
            )
            if phase == "shrink":
                return (buffers, used_gmm)
        output_slices = [b.shape[-2] for b in lora_b_stacked]
        fold_partial = partial_expand and not rank_sharded
        if fully_sharded and not fold_partial and get_tensor_model_parallel_world_size() > 1:
            if used_gmm:
                if rank_sharded:
                    # w13-style: A is rank-sharded; gather the rank axis.
                    T = x2d.shape[0]
                    for s in range(n_slices):
                        v = buffers[s].view(T, max_loras, local_rank)
                        buffers[s] = tensor_model_parallel_all_gather(v, dim=-1).reshape(T, max_loras * full_rank)
                else:
                    # w2-style: A is unsharded; shrink outputs are partial
                    # sums over this rank's input shard.
                    for s in range(n_slices):
                        buffers[s] = tensor_model_parallel_all_reduce(buffers[s])
            else:
                stacked = buffers[0]
                if rank_sharded:
                    buffers[0] = tensor_model_parallel_all_gather(stacked, dim=-1)
                else:
                    buffers[0] = tensor_model_parallel_all_reduce(stacked)
        torch.ops._C_ascend.add_lora_moe_expand(
            y2d,
            buffers,
            list(lora_b_stacked),
            combined_idx,
            group_list,
            output_slices,
            offset,
            add_inputs,
            used_gmm,
            self._no_lora_cpu,
            group_list_type,
        )
        return None

    def _add_lora_fused_moe_bgmv(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        *,
        expert_ids: torch.Tensor | None,
        adapter_enabled: torch.Tensor,
        fully_sharded: bool,
        offset: int,
        token_lora_mapping: torch.Tensor | None,
        combined_idx: torch.Tensor | None,
        add_inputs: bool,
    ) -> None:
        """Per-row bgmv fallback for SoCs without the fused LoRA kernels.

        Static-shape per-row gather: fold (lora_id, expert_id) into one
        index into a ``[max_loras * num_experts, ...]`` view of the weight
        stacks, then run bgmv_shrink / bgmv_expand_slice over it. Rows whose
        index is -1 (no active adapter) are skipped by the kernels, so they
        keep their zero delta for free. The port's callers pre-scale the w2
        shrink input by the routed weight, so no topk multiply happens
        here. Fully-sharded stacks need the fused path's cross-rank
        collectives and are rejected upfront.
        """
        if fully_sharded:
            raise NotImplementedError("Fully-sharded MoE LoRA requires the fused Ascend kernels")
        if combined_idx is None:
            if token_lora_mapping is None:
                token_lora_mapping = self.token_lora_indices
            if expert_ids is None:
                raise AssertionError(
                    "add_lora_fused_moe requires either combined_idx or (expert_ids, token_lora_mapping)"
                )
            combined_idx = build_combined_lora_idx_allgather(
                token_lora_mapping,
                expert_ids,
                adapter_enabled,
                lora_a_stacked[0].shape[1],
            )

        x2d = x.view(-1, x.shape[-1])
        y2d = y.view(-1, y.shape[-1])

        # bgmv_shrink writes fp32 (its Y_T); bgmv_expand reads fp32 (its X_T),
        # so the shrink buffer is fp32.
        rank = lora_a_stacked[0].shape[-2]
        shrink_out = torch.zeros((x2d.shape[0], rank), dtype=torch.float32, device=x2d.device)

        cur_offset = offset
        for slice_idx in range(len(lora_a_stacked)):
            # lora_a_stacked[s]/lora_b_stacked[s]: [max_loras, num_experts, rank, *].
            # Flattening the leading two dims turns "gather by (lora, expert)"
            # into "the plain per-row gather" to reuse bgmv_shrink/bgmv_expand.
            a = lora_a_stacked[slice_idx]
            b = lora_b_stacked[slice_idx]
            out_size = b.shape[-2]
            a_flat = a.view(-1, rank, a.shape[-1])
            b_flat = b.view(-1, out_size, rank)

            self.bgmv_shrink(x2d, a_flat, shrink_out, combined_idx, 1.0)
            self.bgmv_expand_slice(shrink_out, b_flat, y2d, combined_idx, cur_offset, out_size, add_inputs=add_inputs)
            cur_offset += out_size

    def add_lora_logits(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale,
        *,
        buffer: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        """
        Applies lora  specifically for LogitsProcessorWithLoRA.

        Semantics:
            buffer = (x @ lora_a_stacked) * scale
            y += buffer @ lora_b_stacked

        Args:
            y (torch.Tensor): Output tensor.
            x (torch.Tensor): Input tensor.
            lora_a_stacked (torch.Tensor): lora_a's weights.
            lora_b_stacked (torch.Tensor):lora_b's weights.
            scale (float): Scaling factor.
            buffer (Optional[torch.Tensor]):Default to None.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.size(-1)

        indices = torch.narrow(self._sampler_indices, 0, 0, x.size(0))

        if y.size(1) < r:
            # Ascend bgmv_expand requires hidden_out >= hidden_in (LoRA rank).
            # The sequence-classification LoRA head (#53555) can have
            # num_labels < rank, so use the matmul fallback.
            self._add_lora_logits_matmul(y, x, lora_a_stacked, lora_b_stacked, scale, indices)
            y = y.view_as(y_org)
            return

        if buffer is None:
            buffer = torch.zeros((x.size(0), r), dtype=torch.float32, device=x.device)

        self.bgmv_shrink(x, lora_a_stacked, buffer, indices, scale)
        if y.dtype in (torch.half, torch.bfloat16):
            self.bgmv_expand(buffer, lora_b_stacked, y, indices, add_inputs=True)
        else:
            # Ascend bgmv_expand only writes half/bf16 outputs. Compute
            # the LoRA delta into a workspace of the weight dtype (matching
            # the kernel's output dtype) and merge it back, so fp32
            # classification outputs (classifier LoRA, #53555) work on
            # vLLM main without quantizing the base logits.
            op_dtype = lora_b_stacked.dtype
            delta = torch.zeros(y.shape, dtype=op_dtype, device=y.device)
            self.bgmv_expand(buffer, lora_b_stacked, delta, indices, add_inputs=True)
            y.add_(delta.to(y.dtype))

        y = y.view_as(y_org)

    def _add_lora_logits_matmul(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: torch.Tensor,
        lora_b_stacked: torch.Tensor,
        scale: float,
        indices: torch.Tensor,
    ) -> None:
        """Per-adapter matmul fallback for add_lora_logits (see call site)."""
        active = indices >= 0
        idx = indices.clamp(min=0)
        lora_a = lora_a_stacked[idx]
        lora_b = lora_b_stacked[idx]
        if lora_a.ndim == 4:
            lora_a = lora_a[:, 0]
        if lora_b.ndim == 4:
            lora_b = lora_b[:, 0]

        delta = torch.bmm(x.to(torch.float32).unsqueeze(1), lora_a.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta = torch.bmm(delta.unsqueeze(1), lora_b.to(torch.float32).transpose(1, 2)).squeeze(1)
        delta.mul_(scale)
        delta.masked_fill_(~active.unsqueeze(1), 0)
        y.add_(delta.to(y.dtype))

    def apply_lora_full_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        weight_stacked: torch.Tensor,
        bias_stacked: torch.Tensor,
        module_enabled: torch.Tensor,
    ) -> None:
        """Apply request-routed full linear weights to selected rows.

        Mirrors vLLM's CPU implementation (the stacked weight carries the full
        linear weight, so rank == out_features). The Ascend BGMV shrink kernel
        is intentionally avoided here: it requires half/bf16 inputs and
        ``hidden_in > hidden_out``, neither of which holds for a classification
        head, and it writes in the input dtype rather than fp32.
        """
        indices = self.sampler_indices
        selected = weight_stacked[indices.clamp_min(0)]
        if selected.dim() == 4:
            selected = selected.squeeze(1)
        adapter_y = torch.einsum("bi,boi->bo", x.to(torch.float32), selected.to(torch.float32))
        result = self._select_full_linear_output(y, adapter_y, bias_stacked, module_enabled)
        y.copy_(result)
