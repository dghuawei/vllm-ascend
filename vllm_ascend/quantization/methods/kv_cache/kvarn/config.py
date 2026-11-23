# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVarN configuration.

Ported from github.com/huawei-csl/KVarN
(vllm/model_executor/layers/quantization/kvarn/config.py) with environment
variable reads routed through ``vllm_ascend.envs``.
"""

import math
from dataclasses import dataclass

from vllm_ascend import envs

# Named KVarN presets: each maps to a frozen set of config parameters.
# The trailing g<N> encodes the variance-normalization tile size, which must
# equal the vLLM block size. g128 is the current design point; g64 trades a
# little compression (more per-tile scale overhead per token) for finer
# quantization granularity (each tile's scales adapt to fewer tokens).
#
# Bit-width is fully parameterized in the quantizer and kernels (key_bits /
# value_bits), and the tile size flows through cfg.group everywhere (storage
# layout, flush / slot math), so additional presets are a one-line addition
# here. Keys carry more quantization sensitivity than values (key error
# propagates through the softmax exponentials, value error is averaged out by
# the softmax weights), so the shipped preset spends more bits on keys.
KVARN_PRESETS: dict[str, dict] = {
    "kvarn_k4v2_g128": {"key_bits": 4, "value_bits": 2, "group": 128},
    "kvarn_k4v4_g128": {"key_bits": 4, "value_bits": 4, "group": 128},
    "kvarn_k4v2_g64": {"key_bits": 4, "value_bits": 2, "group": 64},
    "kvarn_k4v4_g64": {"key_bits": 4, "value_bits": 4, "group": 64},
}


@dataclass
class KVarNConfig:
    """Configuration for KVarN KV-cache quantization.

    Pipeline per (block, head):
      1. Hadamard rotation along head_dim (orthonormal, applied via external GEMM).
      2. Iterative log-domain variance-normalization (Sinkhorn-like) over the
         [D, group] tile for K (per-channel orientation) and [group, D] tile for
         V (per-token orientation).
      3. Asymmetric per-row RTN at `key_bits` / `value_bits`.
      4. Absorb the per-row RTN scale and zero-point into the matching
         sinkhorn scale axis (K: into per-channel; V: into per-token-in-tile).
         Reconstruction: ``x = (q * absorbed_scale + absorbed_zp) * other_scale``.

    Cache layout (per (block, head)) is a single packed record — see the
    backend's `get_kv_cache_shape` override. There is no per-token slot
    because the scales are tile-shared; the block boundary IS the tile.

    Args:
        head_dim: Attention head dimension (power of 2; tested at 128).
        key_bits: Bits per key element (default 4).
        value_bits: Bits per value element (default 4).
        group: KVarN tile size in tokens. Must equal vLLM block_size so that
            one vLLM block = one KVarN tile per head.
        sinkhorn_iters: Iterations of the alternating column/row std-norm in
            the variance-normalization loop (default 8; lossless vs 16).
        boundary_skip_layers: Number of leading / trailing transformer layers
            to keep in fp16 (KVarN's sink/residual analogue). Default 2 mirrors
            TurboQuant's default.
    """

    head_dim: int = 128
    key_bits: int = 4
    value_bits: int = 4
    group: int = 128
    sinkhorn_iters: int = 8  # converges by ~4 iters; 8 lossless vs 16 (validated Qwen3-4B + Qwen3.6-27B AIME)
    sink_tokens: int = 128  # first N tokens per request stay fp16 (NEVER quantised)
    boundary_skip_layers: int = 0  # layer-level skipping off by default; sink_tokens replaces it

    # ── derived: storage layout ──────────────────────────────────────────────
    @property
    def k_packed_bytes(self) -> int:
        """Packed bytes for one K tile per head: D * group * key_bits / 8."""
        return math.ceil(self.head_dim * self.group * self.key_bits / 8)

    @property
    def v_packed_bytes(self) -> int:
        """Packed bytes for one V tile per head: group * D * value_bits / 8."""
        return math.ceil(self.group * self.head_dim * self.value_bits / 8)

    @property
    def k_scale_bytes(self) -> int:
        """fp16 bytes for K scales: s_col_K' [D] + zp_K' [D] + s_row_K [group].

        s_col_K' = rtn_scale ⊙ s_chan_sinkhorn  (per-channel absorbed scale)
        zp_K'    = rtn_zp    ⊙ s_chan_sinkhorn  (per-channel absorbed zero)
        s_row_K  = s_tok_sinkhorn               (per-token-in-tile)
        """
        return (2 * self.head_dim + self.group) * 2

    @property
    def v_scale_bytes(self) -> int:
        """fp16 bytes for V scales: s_col_V [D] + s_row_V' [group] + zp_V' [group].

        s_col_V  = s_chan_sinkhorn              (per-channel, untouched)
        s_row_V' = rtn_scale ⊙ s_tok_sinkhorn   (per-token-in-tile absorbed scale)
        zp_V'    = rtn_zp    ⊙ s_tok_sinkhorn   (per-token-in-tile absorbed zero)
        """
        return (self.head_dim + 2 * self.group) * 2

    @property
    def tile_bytes(self) -> int:
        """Total packed bytes per (block, head): K + V combined."""
        return self.k_packed_bytes + self.k_scale_bytes + self.v_packed_bytes + self.v_scale_bytes

    @property
    def tile_bytes_aligned(self) -> int:
        """tile_bytes rounded up for nicer aligned loads.

        For head_dim >= 256 we round the PER-TOKEN slot (tile_bytes / group) up to
        a power of 2. This is required for models with heterogeneous head_dim
        (e.g. Gemma-4: 256 sliding-window layers + 512 global layers): the raw
        slot has a fixed per-token-group scale term that doesn't scale with D, so
        slot(512)/slot(256) is not an integer and vLLM's KV-cache page-size
        unification (which scales block_size by that ratio) fails. Power-of-2 slots
        make the ratio an exact power of 2. head_dim<=128 keeps the tight 8-byte
        alignment (the common case; no padding). Trailing pad only — offsets are
        unchanged, so the layout is byte-compatible."""
        if self.head_dim >= 256:
            slot = math.ceil(self.tile_bytes / self.group)
            slot_pow2 = 1 << (slot - 1).bit_length()
            return slot_pow2 * self.group
        return ((self.tile_bytes + 7) // 8) * 8

    # ── slot byte offsets within one tile (used by the kernels) ──────────────
    @property
    def k_packed_offset(self) -> int:
        return 0

    @property
    def k_s_col_offset(self) -> int:
        return self.k_packed_offset + self.k_packed_bytes

    @property
    def k_zp_offset(self) -> int:
        return self.k_s_col_offset + self.head_dim * 2

    @property
    def k_s_row_offset(self) -> int:
        return self.k_zp_offset + self.head_dim * 2

    @property
    def v_packed_offset(self) -> int:
        return self.k_s_row_offset + self.group * 2

    @property
    def v_s_col_offset(self) -> int:
        return self.v_packed_offset + self.v_packed_bytes

    @property
    def v_s_row_offset(self) -> int:
        return self.v_s_col_offset + self.head_dim * 2

    @property
    def v_zp_offset(self) -> int:
        return self.v_s_row_offset + self.group * 2

    # ── fp16 tail-pool sizing ────────────────────────────────────────────────
    # KVarN keeps a fixed-size fp16 side buffer ("tail pool") because a tile
    # cannot be quantized until its `group` tokens all exist. Per active request,
    # per layer, it holds two fp16 blocks: the permanent attention-sink block and
    # the in-progress tail. The pool must be pre-allocated at a fixed size
    # (graph capture), so its size bounds how many requests can run concurrently.
    # Rather than size the pool to an arbitrary `max_num_seqs` (which can OOM at
    # large values or exhaust if under-sized), we pick a memory budget and cap
    # the scheduler's concurrency to what that budget supports — see
    # `max_supported_seqs` and the platform's check_and_update_config.
    # The pool and the paged KV cache draw from the SAME pot: the memory left
    # after model weights (i.e. `gpu_memory_utilization · total − weights`).
    # Sizing the pool as a fixed fraction of *total* device memory was the bug
    # behind KVarN issue #15: on a 4B/24GB card the pool got 0.08·24≈1.9 GB and
    # concurrency capped to ~30 while the KV cache sat at ~3% utilization —
    # ~10 GB of usable memory wasted. We instead give the pool a share of the
    # post-weight usable envelope (POOL_USABLE_SHARE), which auto-scales: a small
    # model on a big card gets a large pool (high concurrency), a model that
    # nearly fills the card gets a small one (degrades to cap≈1, never OOMs).
    # The legacy fraction-of-total path is kept as a fallback for when the weight
    # size can't be read. Both are tunable via KVARN_POOL_MEM_FRAC (interpreted
    # as share-of-usable when weights are known, else fraction-of-total).
    POOL_MEM_FRAC_DEFAULT = 0.08  # legacy: fraction of TOTAL (fallback)
    POOL_USABLE_SHARE_DEFAULT = 0.5  # share of (util·total − weights)

    def _slot_bytes_per_layer(self, num_kv_heads: int) -> int:
        """Bytes for one pool slot in one layer: group·heads·head_dim fp16,
        for K and V combined (2 bytes/elem × 2 tensors = 4)."""
        return self.group * num_kv_heads * self.head_dim * 4

    def pool_slots(self, max_num_seqs: int, max_num_batched_tokens: int) -> int:
        """Structural peak of fp16 pool slots needed in a single step:
        sink + in-progress tail per active request (2·max_num_seqs), plus the
        full blocks a chunked prefill can touch before flushing, plus headroom.
        With concurrency capped (see max_supported_seqs) this fits the budget."""
        prefill_blocks = (max_num_batched_tokens + self.group - 1) // self.group
        # Floor/headroom kept small: at large head_dim·heads·layers (e.g. Gemma-4
        # 512·16·60 => ~251 MB/slot/layer) a big floor like 64 reserves tens of GB
        # and leaves no room for the KV cache. The real peak is sink+tail per seq
        # (2·S) plus the blocks an in-flight prefill touches before it flushes.
        return max(2 * max_num_seqs + prefill_blocks + 8, 8)

    def pool_budget_bytes(
        self,
        total_device_bytes: int,
        device_memory_utilization: float | None = None,
        weight_bytes: int | None = None,
    ) -> int:
        """Device bytes the fp16 tail pool is allowed to occupy.

        Preferred (weight-aware): a share of the post-weight usable envelope,
        ``share · (device_memory_utilization · total − weight_bytes)``. This is
        the memory the pool and the paged KV cache actually compete for, so the
        budget tracks real headroom instead of an arbitrary slice of the whole
        card (KVarN issue #15). ``share`` comes from KVARN_POOL_MEM_FRAC or
        POOL_USABLE_SHARE_DEFAULT.

        Fallback (weights unknown): the legacy ``frac · total`` with
        POOL_MEM_FRAC_DEFAULT, so behaviour is unchanged when we cannot read the
        weight size."""
        env = envs.KVARN_POOL_MEM_FRAC
        if weight_bytes is not None and device_memory_utilization is not None:
            share = float(env) if env is not None else self.POOL_USABLE_SHARE_DEFAULT
            usable = device_memory_utilization * total_device_bytes - weight_bytes
            return max(0, int(share * usable))
        frac = float(env) if env is not None else self.POOL_MEM_FRAC_DEFAULT
        return int(total_device_bytes * frac)

    def max_supported_seqs(
        self,
        total_device_bytes: int,
        num_kv_heads: int,
        num_layers: int,
        max_num_batched_tokens: int,
        frac: float | None = None,
        device_memory_utilization: float | None = None,
        weight_bytes: int | None = None,
    ) -> int:
        """Largest max_num_seqs whose pool fits the pool budget.

        Inverts `pool_slots`: max_slots = budget / (slot_bytes · layers), then
        solve 2·S + prefill + 8 ≤ max_slots for S. Always ≥ 1. The budget is
        weight-aware when `weight_bytes`/`device_memory_utilization` are supplied
        (see `pool_budget_bytes`); `frac`, if given, forces the legacy
        fraction-of-total path."""
        if frac is not None:
            budget = int(total_device_bytes * frac)
        else:
            budget = self.pool_budget_bytes(total_device_bytes, device_memory_utilization, weight_bytes)
        slot_bytes = self._slot_bytes_per_layer(num_kv_heads) * max(num_layers, 1)
        max_slots = int(budget / slot_bytes)
        prefill_blocks = (max_num_batched_tokens + self.group - 1) // self.group
        return max(1, (max_slots - prefill_blocks - 8) // 2)

    def pool_bytes(
        self,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        num_kv_heads: int,
        num_layers: int,
    ) -> int:
        """Total device bytes the fp16 tail pool occupies (this rank): pool_slots
        summed over every layer. Reserved up front in the worker so the lazy
        pool allocation never pushes past the KV-memory limit."""
        slots = self.pool_slots(max_num_seqs, max_num_batched_tokens)
        return slots * self._slot_bytes_per_layer(num_kv_heads) * max(num_layers, 1)

    @staticmethod
    def num_kvarn_layers(model_config, parallel_config) -> int:
        """Number of layers the KVarN fp16 tail pool actually spans = the
        full-attention layers. On a hybrid model (Qwen3.5/3.6, Jamba, ...) the
        Mamba/linear-attention layers have no KVarN pool, so sizing the pool by
        ALL layers over-reserves it ~Nx and starves the Mamba/KV caches (OOM or
        cap collapse). For a dense transformer this equals total layers, so the
        dense path is unchanged. Falls back to total layers if the per-type
        count is unavailable."""
        try:
            n = model_config.get_num_layers_by_block_type(parallel_config, "attention")
            if n and n > 0:
                return n
        except Exception:
            pass
        return model_config.get_num_layers(parallel_config)

    @staticmethod
    def estimate_weight_bytes(model: str, tensor_parallel_size: int = 1) -> int | None:
        """Best-effort per-rank model weight size in bytes, read from the
        checkpoint files on disk (exact, and cheap, with no device context,
        which the early `check_and_update_config` hook must avoid). Returns None
        if the files can't be located, so the caller falls back to the legacy
        budget.

        Resolves a local directory directly, or the local HF cache snapshot for
        a repo id (never downloads). Prefers the shards named in a
        `*.safetensors.index.json` (or `*.bin.index.json`) manifest, which is
        exactly the set the loader reads. This avoids double-counting a repo that
        ships both a single consolidated checkpoint and the sharded HF set (e.g.
        Mistral-7B-Instruct-v0.3 carries `consolidated.safetensors` alongside
        `model-0000n-of-0000m.safetensors`, which a plain glob sums to ~2x the
        real weight size). Divides by the tensor-parallel degree (weights shard
        ~evenly across ranks)."""
        import glob as _glob
        import json as _json
        import os as _os

        try:
            d = model
            if not _os.path.isdir(d):
                # Repo id: resolve the already-cached snapshot, if any.
                try:
                    from huggingface_hub import snapshot_download

                    d = snapshot_download(model, local_files_only=True)
                except Exception:
                    return None

            # 1) Prefer the loader's own manifest: sum only the shards it lists,
            #    so a stray consolidated/single-file copy is not double-counted.
            for ext in ("safetensors", "bin"):
                indexes = _glob.glob(_os.path.join(d, "**", f"*.{ext}.index.json"), recursive=True)
                if not indexes:
                    continue
                try:
                    with open(indexes[0]) as fh:
                        weight_map = _json.load(fh).get("weight_map", {})
                    base = _os.path.dirname(indexes[0])
                    names = sorted(set(weight_map.values()))
                    shards = [_os.path.join(base, s) for s in names]
                    # Trust the manifest only when every listed shard is on
                    # disk: a partial set would under-estimate the weights and
                    # over-grow the pool budget, so fall through to the
                    # conservative glob instead.
                    if names and all(_os.path.exists(p) for p in shards):
                        total = sum(_os.path.getsize(p) for p in shards)
                        if total > 0:
                            return total // max(tensor_parallel_size, 1)
                except Exception:
                    pass  # fall through to the single-file / glob paths

            # 2) No usable manifest: prefer a canonical single-file checkpoint.
            for single in ("model.safetensors", "consolidated.safetensors"):
                p = _os.path.join(d, single)
                if _os.path.exists(p):
                    total = _os.path.getsize(p)
                    if total > 0:
                        return total // max(tensor_parallel_size, 1)

            # 3) Fallback: sum whatever weight shards are present.
            files = _glob.glob(_os.path.join(d, "**", "*.safetensors"), recursive=True)
            if not files:
                files = _glob.glob(_os.path.join(d, "**", "*.bin"), recursive=True)
            if not files:
                return None
            total = sum(_os.path.getsize(f) for f in files)
            if total <= 0:
                return None
            return total // max(tensor_parallel_size, 1)
        except Exception:
            return None

    @staticmethod
    def get_boundary_skip_layers(num_layers: int, n: int = 2) -> list[str]:
        """First-N + last-N transformer layer indices as strings, suitable
        for vLLM's ``kv_cache_dtype_skip_layers``. Mirrors TurboQuant
        (`TurboQuantConfig.get_boundary_skip_layers`)."""
        if n <= 0 or num_layers <= 0:
            return []
        n = min(n, num_layers // 2)
        first = list(range(n))
        last = list(range(num_layers - n, num_layers))
        return [str(i) for i in sorted(set(first + last))]

    @staticmethod
    def from_cache_dtype(cache_dtype: str, head_dim: int) -> "KVarNConfig":
        """Create a config from a preset string like ``"kvarn_k4v4_g128"``."""
        if cache_dtype not in KVARN_PRESETS:
            valid = ", ".join(KVARN_PRESETS.keys())
            raise ValueError(f"Unknown KVarN cache dtype: {cache_dtype!r}. Valid: {valid}")
        preset = KVARN_PRESETS[cache_dtype]
        # Optional env override for Sinkhorn iteration count (KVARN_SINKHORN_ITERS).
        # Default 8; 16 mirrors the paper. Useful for testing convergence at
        # large model scale (e.g. 48-layer 30B-A3B-Thinking-2507 may benefit).
        iters = envs.KVARN_SINKHORN_ITERS
        sink_tokens = envs.KVARN_SINK_TOKENS
        return KVarNConfig(
            head_dim=head_dim,
            key_bits=preset["key_bits"],
            value_bits=preset["value_bits"],
            group=preset["group"],
            sinkhorn_iters=iters,
            sink_tokens=sink_tokens,
        )


# Assumed per-device memory used to budget the fp16 tail pool when the real
# value is not yet queryable (check_and_update_config runs before NPU init).
_ASSUMED_DEVICE_BYTES = 64 << 30


def validate_kvarn(vllm_config) -> None:
    """Validate/normalize the engine config for KVarN KV-cache quantization.

    Called from ``NPUPlatform.check_and_update_config``. Applies the
    constraints of the materialize path: the dense-GQA path requires eager
    execution (the metadata builder mutates pool state between steps) and
    no speculative decoding; the MLA/SFA path supports full graph capture
    and MTP/ngram speculative decoding (draft kept bf16). Both paths
    support prefix caching (flush-on-reclaim + retired sinks in the
    builders) with block-granular hash boundaries only.
    """
    from vllm_ascend.quantization.methods.kv_cache.kvarn.mla import KVARN_MLA_PRESETS

    cache_config = vllm_config.cache_config
    cache_dtype = cache_config.cache_dtype
    if not isinstance(cache_dtype, str) or not cache_dtype.startswith("kvarn"):
        return
    is_mla_dtype = cache_dtype in KVARN_MLA_PRESETS

    if is_mla_dtype:
        if not vllm_config.model_config.use_mla:
            raise ValueError(f"KVarN dtype {cache_dtype!r} quantizes the MLA latent and requires an MLA model.")
        from vllm_ascend.utils import model_uses_sfa_sparse

        if not model_uses_sfa_sparse(vllm_config.model_config):
            raise ValueError(
                "KVarN MLA on Ascend currently supports sparse-MLA (SFA) "
                "models only (e.g. GLM-5.x); dense-MLA is not yet wired."
            )
        group = KVARN_MLA_PRESETS[cache_dtype]["group"]
        if cache_config.block_size != group:
            raise ValueError(
                f"KVarN dtype {cache_dtype!r} requires --block-size {group}, got {cache_config.block_size}."
            )
    else:
        if vllm_config.model_config.use_mla:
            raise ValueError("KVarN dense-GQA path does not support MLA models; use a kvarn_mla_* dtype instead.")
        group = KVARN_PRESETS[cache_dtype]["group"]
        if cache_config.block_size != group:
            raise ValueError(
                f"KVarN dtype {cache_dtype!r} requires --block-size {group}, got {cache_config.block_size}."
            )

    spec = vllm_config.speculative_config
    if spec is not None:
        if not is_mla_dtype:
            raise ValueError("KVarN dense-GQA path on Ascend does not support speculative decoding.")
        if spec.method not in ("mtp", "ngram"):
            raise ValueError(
                "KVarN MLA on Ascend supports speculative decoding methods "
                f"'mtp' (deepseek_mtp-style) and 'ngram'; got {spec.method!r}."
            )
        draft_hf = getattr(getattr(spec, "draft_model_config", None), "hf_config", None)
        if getattr(draft_hf, "model_type", None) == "glm5_next_mtp":
            raise ValueError(
                "KVarN MLA with the GLM5-Next multi-KV-cache-group MTP "
                "proposer is not yet validated; use a deepseek_mtp-style "
                "checkpoint."
            )
        if spec.method == "mtp":
            # The draft MTP layer must stay on the stock bf16 path: its impls
            # are built under the draft VllmConfig and never bind to the
            # KVarN builder's identity-matched registry.
            # speculative_config.kv_cache_dtype is the upstream switch
            # (_create_draft_vllm_config copies it into the draft
            # cache_config).
            if spec.kv_cache_dtype is None:
                spec.kv_cache_dtype = "auto"
                from vllm.logger import logger as _logger

                _logger.info(
                    "KVarN MLA + MTP: draft KV cache forced to 'auto' (bf16) "
                    "via speculative_config.kv_cache_dtype; the draft layer "
                    "is not KVarN-quantized."
                )
            elif spec.kv_cache_dtype != "auto":
                raise ValueError(
                    "KVarN MLA on Ascend requires the draft KV cache to stay "
                    "bf16; set speculative_config.kv_cache_dtype to 'auto' "
                    f"(got {spec.kv_cache_dtype!r})."
                )

    torchair_cfg = (vllm_config.additional_config or {}).get("torchair_graph_config", {})
    if isinstance(torchair_cfg, dict) and torchair_cfg.get("enabled"):
        raise ValueError(
            "KVarN on Ascend requires eager execution; disable additional_config.torchair_graph_config.enabled."
        )

    if not vllm_config.model_config.enforce_eager:
        if is_mla_dtype:
            # The SFA path declares AttentionCGSupport.UNIFORM_BATCH with
            # graph-stable persistent plan buffers, so full graph capture is
            # supported; piecewise compilation also stays available.
            from vllm.logger import logger as _logger

            _logger.info("KVarN MLA on Ascend: graph capture supported (UNIFORM_BATCH).")
        else:
            vllm_config.model_config.enforce_eager = True
            from vllm.logger import logger as _logger

            _logger.info(
                "KVarN dense-GQA path on Ascend currently requires eager "
                "execution; forcing model_config.enforce_eager=True."
            )

    if cache_config.enable_prefix_caching:
        # KVarN records are block-granular (one tile per group == block_size
        # tokens) and the fp16 tail pool is per-block: a prefix-cache hit
        # landing INSIDE a physical block would copy-on-write stale record
        # bytes with no pool rows to back them. Hash boundaries must
        # therefore coincide with whole blocks.
        pmu = cache_config.prefix_match_unit
        if pmu is not None and (pmu < group or pmu % group != 0):
            raise ValueError(
                f"KVarN dtype {cache_dtype!r} requires prefix_match_unit to be "
                f"a multiple of the block size {group} (got {pmu}); sub-block "
                "prefix hits would copy-on-write partial tile records."
            )

    if is_mla_dtype:
        # The MLA latent pool is tiny (one shared latent head); the
        # structural cap in the SFA builder suffices.
        return

    # Dense-GQA path: cap scheduler concurrency so the fp16 tail pool fits
    # its memory budget (mirrors the KVarN reference platform's
    # check_and_update_config). The MLA latent pool is one shared head and
    # needs no capping.
    hf = getattr(vllm_config.model_config, "hf_text_config", None)
    num_kv_heads = getattr(hf, "num_key_value_heads", None) or getattr(hf, "num_attention_heads", 8)
    hidden = getattr(hf, "hidden_size", None)
    num_heads = getattr(hf, "num_attention_heads", None)
    head_dim = (hidden // num_heads) if hidden and num_heads else 128
    try:
        num_layers = vllm_config.model_config.get_num_layers(vllm_config.parallel_config)
    except Exception:
        return
    cfg = KVarNConfig.from_cache_dtype(cache_dtype, head_dim)
    weight_bytes = KVarNConfig.estimate_weight_bytes(
        vllm_config.model_config.model,
        vllm_config.parallel_config.tensor_parallel_size,
    )
    budget = cfg.pool_budget_bytes(
        _ASSUMED_DEVICE_BYTES,
        vllm_config.cache_config.gpu_memory_utilization,
        weight_bytes,
    )
    max_seqs = cfg.max_supported_seqs(
        _ASSUMED_DEVICE_BYTES,
        num_kv_heads,
        num_layers,
        vllm_config.scheduler_config.max_num_batched_tokens,
        device_memory_utilization=vllm_config.cache_config.gpu_memory_utilization,
        weight_bytes=weight_bytes,
    )
    scheduler_config = vllm_config.scheduler_config
    if scheduler_config.max_num_seqs > max_seqs:
        from vllm.logger import logger as _logger

        _logger.info(
            "KVarN fp16 tail-pool budget caps max_num_seqs %d -> %d (pool budget %d MiB).",
            scheduler_config.max_num_seqs,
            max_seqs,
            budget >> 20,
        )
        scheduler_config.max_num_seqs = max_seqs
