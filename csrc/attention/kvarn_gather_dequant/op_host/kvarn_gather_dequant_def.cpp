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
 * \file kvarn_gather_dequant_def.cpp
 * \brief Operator definition for KvarnGatherDequant
 *
 * Fused decode-path gather + dequant for the KVarN packed MLA latent
 * cache. For each indexer-selected token (topk per request), resolves the
 * token's pool slot (recent tokens) or packed tile record (flushed
 * blocks), dequantizes
 *   lat[c] = (q4[c] * scale[c] + zp[c]) * s_row
 * in fp16 and writes bf16 rows into the compact remap workspace at
 * precomputed destinations — replacing ~35 PyTorch kernels and the
 * full-record duplication gather per layer per decode step.
 */

#include "register/op_def_registry.h"

namespace ops {
class KvarnGatherDequant : public OpDef {
 public:
  explicit KvarnGatherDequant(const char* name) : OpDef(name) {
    this->Input("cache")
        .ParamType(REQUIRED)
        .DataType({ge::DT_UINT8})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("topkIndices")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("realBt")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("b2s")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT64})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("latPool")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("ropePool")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("dst")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT64})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("latWs")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("ropeWs")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Attr("scratchSlot").Int();
    this->Attr("topk").Int();
    this->Attr("maxT").Int();
    this->AICore().AddConfig("ascend910b");
  }
};

OP_ADD(KvarnGatherDequant);
}  // namespace ops
