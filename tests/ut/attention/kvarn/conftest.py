# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pytest imports this conftest before any test module (and thus before
``import torch``), so setting ASCEND_CUSTOM_OPP_PATH here makes CANN
resolve the KVarN fused kernel's tiling. In-process env changes after the
first torch_npu import are ignored by the CANN custom-op registry."""

import os
from pathlib import Path

_VENDOR = Path(__file__).resolve().parents[4] / "vllm_ascend" / "_cann_ops_custom" / "vendors" / "custom_transformer"
os.environ["ASCEND_CUSTOM_OPP_PATH"] = str(_VENDOR) + (
    ":" + os.environ["ASCEND_CUSTOM_OPP_PATH"] if os.environ.get("ASCEND_CUSTOM_OPP_PATH") else ""
)
