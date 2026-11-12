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
 * \file kvarn_gather_dequant_tiling.cpp
 * \brief Host tiling for KvarnGatherDequant
 */

#include "kvarn_gather_dequant_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/error_log.h"

namespace optiling {

constexpr uint32_t DIM_0 = 0;
constexpr uint32_t DIM_1 = 1;
constexpr uint32_t DIM_2 = 2;
constexpr uint32_t DIM_4 = 4;
constexpr uint32_t DIM_5 = 5;

static ge::graphStatus KvarnGatherDequantTilingFunc(gert::TilingContext* context) {
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = ascendcPlatform.GetCoreNum();
    }
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    // Shapes: latPool [slots, group, r], ropePool [slots, group, ropeDim],
    // realBt [batch, btWidth], topkIndices [numSel] (any shape, flat).
    auto latPoolShape = context->GetInputShape(DIM_4);
    OP_CHECK_NULL_WITH_CONTEXT(context, latPoolShape);
    OP_CHECK_IF(latPoolShape->GetStorageShape().GetDimNum() != 3,
                OP_LOGE(context, "latPool must be 3D [slots, group, r]"), return ge::GRAPH_FAILED);
    uint32_t group = static_cast<uint32_t>(latPoolShape->GetStorageShape().GetDim(DIM_1));
    uint32_t r = static_cast<uint32_t>(latPoolShape->GetStorageShape().GetDim(DIM_2));

    auto ropePoolShape = context->GetInputShape(DIM_5);
    OP_CHECK_NULL_WITH_CONTEXT(context, ropePoolShape);
    OP_CHECK_IF(ropePoolShape->GetStorageShape().GetDimNum() != 3 ||
                    static_cast<uint32_t>(ropePoolShape->GetStorageShape().GetDim(DIM_1)) != group,
                OP_LOGE(context, "ropePool must be [slots, group, ropeDim] with matching group"),
        return ge::GRAPH_FAILED);
    uint32_t ropeDim = static_cast<uint32_t>(ropePoolShape->GetStorageShape().GetDim(DIM_2));

    auto realBtShape = context->GetInputShape(DIM_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, realBtShape);
    OP_CHECK_IF(realBtShape->GetStorageShape().GetDimNum() != 2,
                OP_LOGE(context, "realBt must be 2D [batch, btWidth]"), return ge::GRAPH_FAILED);
    uint32_t btWidth = static_cast<uint32_t>(realBtShape->GetStorageShape().GetDim(DIM_1));

    auto tiShape = context->GetInputShape(DIM_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, tiShape);
    uint32_t numSel = static_cast<uint32_t>(tiShape->GetStorageShape().GetShapeSize());
    OP_CHECK_IF(numSel == 0, OP_LOGE(context, "topkIndices is empty"), return ge::GRAPH_FAILED);

    const int64_t* attrs[] = {context->GetAttrs()->GetInt(0), context->GetAttrs()->GetInt(1),
                              context->GetAttrs()->GetInt(2)};
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs[0]);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs[1]);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs[2]);
    uint32_t scratchSlot = static_cast<uint32_t>(*attrs[0]);
    uint32_t topk = static_cast<uint32_t>(*attrs[1]);
    uint32_t maxT = static_cast<uint32_t>(*attrs[2]);
    OP_CHECK_IF(topk == 0 || numSel % topk != 0,
                OP_LOGE(context, "numSel (%u) must be a multiple of topk (%u)", numSel, topk),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(r % 2 != 0, OP_LOGE(context, "r must be even"), return ge::GRAPH_FAILED);

    // Tile-record byte layout (must match kvarn_mla_tile_layout).
    uint32_t nb = r / 2;                       // packed nibble bytes per token
    uint32_t scOff = group * nb;               // scale[R] fp16
    uint32_t zpOff = scOff + r * 2;            // zp[R] fp16
    uint32_t srOff = zpOff + r * 2;            // s_row[G] fp16
    uint32_t rpOff = srOff + group * 2;         // rope [G, ROPE] fp16
    uint32_t recBytes = rpOff + group * ropeDim * 2;

    KvarnGatherDequantTilingData tilingData;
    tilingData.set_numSel(numSel);
    tilingData.set_topk(topk);
    tilingData.set_r(r);
    tilingData.set_ropeDim(ropeDim);
    tilingData.set_group(group);
    tilingData.set_nb(nb);
    tilingData.set_scOff(scOff);
    tilingData.set_zpOff(zpOff);
    tilingData.set_srOff(srOff);
    tilingData.set_rpOff(rpOff);
    tilingData.set_recBytes(recBytes);
    tilingData.set_maxT(maxT);
    tilingData.set_btWidth(btWidth);
    tilingData.set_scratchSlot(scratchSlot);
    tilingData.set_corePerNum(numSel / coreNum);
    tilingData.set_coreTail(numSel % coreNum);

    size_t* workspaceSize = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSize);
    *workspaceSize = sysWorkspaceSize;
    context->SetTilingKey(1);
    context->SetBlockDim(coreNum);

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForKvarnGatherDequant(gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(KvarnGatherDequant)
    .Tiling(KvarnGatherDequantTilingFunc)
    .TilingParse<KvarnGatherDequantCompileInfo>(TilingParseForKvarnGatherDequant);

}  // namespace optiling
