/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file kvarn_gather_dequant.cpp
 * \brief Kernel entry for KvarnGatherDequant
 */

#include "kvarn_gather_dequant.h"

extern "C" __global__ __aicore__ void kvarn_gather_dequant(GM_ADDR cache, GM_ADDR topkIndices, GM_ADDR realBt,
                                                           GM_ADDR b2s, GM_ADDR latPool, GM_ADDR ropePool,
                                                           GM_ADDR dst, GM_ADDR latWs, GM_ADDR ropeWs,
                                                           GM_ADDR workspace, GM_ADDR tiling) {
    AscendC::TPipe pipe;
    REGISTER_TILING_DEFAULT(KvarnGatherDequantNs::KvarnGatherDequantTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(1)) {
        KvarnGatherDequantNs::KvarnGatherDequantKernel op;
        op.Init(&pipe, &tilingData);
        op.Process(cache, topkIndices, realBt, b2s, latPool, ropePool, dst, latWs, ropeWs);
    }
}
