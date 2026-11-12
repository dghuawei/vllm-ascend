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

#ifndef KVARN_GATHER_DEQUANT_TILING_H
#define KVARN_GATHER_DEQUANT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(KvarnGatherDequantTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numSel);
    TILING_DATA_FIELD_DEF(uint32_t, topk);
    TILING_DATA_FIELD_DEF(uint32_t, r);
    TILING_DATA_FIELD_DEF(uint32_t, ropeDim);
    TILING_DATA_FIELD_DEF(uint32_t, group);
    TILING_DATA_FIELD_DEF(uint32_t, nb);
    TILING_DATA_FIELD_DEF(uint32_t, scOff);
    TILING_DATA_FIELD_DEF(uint32_t, zpOff);
    TILING_DATA_FIELD_DEF(uint32_t, srOff);
    TILING_DATA_FIELD_DEF(uint32_t, rpOff);
    TILING_DATA_FIELD_DEF(uint32_t, recBytes);
    TILING_DATA_FIELD_DEF(uint32_t, maxT);
    TILING_DATA_FIELD_DEF(uint32_t, btWidth);
    TILING_DATA_FIELD_DEF(uint32_t, scratchSlot);
    TILING_DATA_FIELD_DEF(uint32_t, corePerNum);
    TILING_DATA_FIELD_DEF(uint32_t, coreTail);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(KvarnGatherDequant, KvarnGatherDequantTilingData)

struct KvarnGatherDequantCompileInfo {
    uint32_t coreNum;
    uint64_t ubSizePlatform;
    uint32_t sysWorkspaceSize;
};

}  // namespace optiling

#endif  // KVARN_GATHER_DEQUANT_TILING_H
