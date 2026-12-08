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
# This file is a part of the vllm-ascend project.

import torch
import vllm.lora.utils as lora_utils

from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    _gather_by_row_permutation,
)
from vllm_ascend.lora.utils import (
    AscendColumnParallelLinearWithLoRA,
    AscendMergedColumnParallelLinearWithLoRA,
    AscendMergedQKVParallelLinearWithLoRA,
    AscendRowParallelLinearWithLoRA,
    refresh_all_lora_classes,
)


def test_refresh_all_lora_classes_prepends_ascend_wrappers() -> None:
    sentinel = object()
    original = lora_utils._all_lora_classes
    try:
        lora_utils._all_lora_classes = (sentinel,)
        refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected_prefix = [
            AscendRowParallelLinearWithLoRA,
            AscendColumnParallelLinearWithLoRA,
            AscendMergedColumnParallelLinearWithLoRA,
            AscendMergedQKVParallelLinearWithLoRA,
            AscendFusedMoEWithLoRA,
            AscendFusedMoE3DWithLoRA,
        ]
        assert classes[: len(expected_prefix)] == expected_prefix
        assert classes[-1] is sentinel
        # Upstream model_manager still matches the GPU class names.
        assert AscendFusedMoEWithLoRA.__name__ == "FusedMoEWithLoRA"
        assert AscendFusedMoE3DWithLoRA.__name__ == "FusedMoE3DWithLoRA"
    finally:
        lora_utils._all_lora_classes = original


# Scatter-based permutation gather on the AlltoAll MoE LoRA path
# (replaces the int64 argsort that falls back to AiCpu).


def test_gather_by_row_permutation_matches_argsort():
    """The scatter-based permutation gather must equal values[argsort(m)]."""
    for seed in range(6):
        g = torch.Generator().manual_seed(seed)
        n = torch.randint(8, 200, (1,), generator=g).item()
        values = torch.randint(-1, 3, (n,), generator=g)
        perm = torch.randperm(n, generator=g)
        # full permutation
        assert torch.equal(_gather_by_row_permutation(values, perm), values[torch.argsort(perm)])
        # -1 entries sort first, exactly like plain argsort (identical op
        # modulo the fp32 key cast).
        m = perm.clone()
        m[-3:] = -1
        out = _gather_by_row_permutation(values, m)
        ref = values[torch.argsort(m)]
        assert torch.equal(out, ref)


def test_gather_by_row_permutation_shapes_value_independent():
    for n in (8, 64, 257):
        values = torch.zeros(n, dtype=torch.long)
        m = torch.randperm(n)
        out = _gather_by_row_permutation(values, m)
        assert out.shape == (n,)
