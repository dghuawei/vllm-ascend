# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVarN: variance-normalized KV-cache quantization for Ascend NPU.

Ported from the KVarN reference implementation (github.com/huawei-csl/KVarN,
a vLLM fork) for vllm-ascend. KVarN quantizes the KV cache at runtime —
tile-by-tile (tile size = block size) via Hadamard rotation, log-domain
variance normalization (Sinkhorn) and asymmetric RTN with scale absorption.
It is calibration-free: no offline checkpoint processing is required.
"""

from vllm_ascend.quantization.methods.kv_cache.kvarn.config import (
    KVARN_PRESETS,
    KVarNConfig,
)

# All cache dtypes served by the KVarN path. The trailing g<N> encodes the
# variance-normalization tile size, which must equal the vLLM block size.
KVARN_CACHE_DTYPES = tuple(KVARN_PRESETS.keys())


def is_kvarn(vllm_config) -> bool:
    """Whether this vllm_config requests a KVarN KV-cache dtype."""
    return getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None) in KVARN_CACHE_DTYPES


__all__ = ["KVARN_CACHE_DTYPES", "KVARN_PRESETS", "KVarNConfig", "is_kvarn"]
