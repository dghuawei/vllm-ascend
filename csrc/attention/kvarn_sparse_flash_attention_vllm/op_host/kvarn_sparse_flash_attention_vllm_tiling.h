/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kvarn_sparse_flash_attention_vllm_tiling.h
 * \brief
 */
#ifndef KV_QUANT_SPARSE_FLASH_ATTENTION_VLLM_TILING_H
#define KV_QUANT_SPARSE_FLASH_ATTENTION_VLLM_TILING_H

#include <sstream>
#include <graph/utils/type_utils.h>
#include <tiling/platform/platform_ascendc.h>
#include <exe_graph/runtime/tiling_context.h>
#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "platform/soc_spec.h"
namespace optiling {
// ------------------算子原型索引常量定义----------------
// Inputs Index (order follows the KvarnSparseFlashAttentionVllm def):
// query, key (record cache), value, sparse_indices, lat_pool, rope_pool,
// b2s, block_table, actual_seq_lengths_query, actual_seq_lengths_kv
constexpr uint32_t QUERY_INPUT_INDEX = 0;
constexpr uint32_t KEY_INPUT_INDEX = 1;
constexpr uint32_t VALUE_INPUT_INDEX = 2;
constexpr uint32_t SPARSE_INDICES_INPUT_INDEX = 3;
constexpr uint32_t LAT_POOL_INPUT_INDEX = 4;
constexpr uint32_t ROPE_POOL_INPUT_INDEX = 5;
constexpr uint32_t B2S_INPUT_INDEX = 6;
constexpr uint32_t BLOCK_TABLE_INPUT_INDEX = 7;
constexpr uint32_t ACT_SEQ_LEN_Q_INPUT_INDEX = 8;
constexpr uint32_t ACT_SEQ_LEN_KV_INPUT_INDEX = 9;
// Outputs Index
constexpr uint32_t OUTPUT_INDEX = 0;
constexpr uint32_t SOFTMAXMAX_INDEX = 1;
constexpr uint32_t SOFTMAXSUM_INDEX = 2;
// Attributes Index (order follows the def):
// scale_value, sparse_block_size, layout_query, layout_kv, sparse_mode,
// pre_tokens, next_tokens, attention_mode, rope_head_dim,
// return_softmax_lse, kvarn_group, kvarn_bits
constexpr uint32_t SCALE_VALUE_ATTR_INDEX = 0;
constexpr uint32_t SPARSE_BLOCK_SIZE_ATTR_INDEX = 1;
constexpr uint32_t LAYOUT_QUERY_ATTR_INDEX = 2;
constexpr uint32_t LAYOUT_KV_ATTR_INDEX = 3;
constexpr uint32_t SPARSE_MODE_ATTR_INDEX = 4;
constexpr uint32_t PRE_TOKENS_ATTR_INDEX = 5;
constexpr uint32_t NEXT_TOKENS_ATTR_INDEX = 6;
constexpr uint32_t ATTENTION_MODE_ATTR_INDEX = 7;
constexpr uint32_t ROPE_HEAD_DIM_ATTR_INDEX = 8;
constexpr uint32_t RETURN_SOFTMAX_LSE_ATTR_INDEX = 9;
constexpr uint32_t KVARN_GROUP_ATTR_INDEX = 10;
constexpr uint32_t KVARN_BITS_ATTR_INDEX = 11;
// Dim Num
constexpr size_t DIM_NUM_TWO = 2;
constexpr size_t DIM_NUM_THREE = 3;
constexpr size_t DIM_NUM_FOUR = 4;
// 常量
constexpr uint32_t MAX_BLOCK_SIZE = 1024;
constexpr uint32_t COPYND2NZ_SRC_STRIDE_LIMITATION = 65535;
constexpr uint32_t NUM_BYTES_FLOAT = 4;
constexpr uint32_t NUM_BYTES_FLOAT16 = 2;
constexpr uint32_t NUM_BYTES_BF16 = 2;
constexpr uint32_t BYTE_BLOCK = 32;
const uint32_t QSFA_MAX_AIC_CORE_NUM = 26; // 25 + 1 保证数组8字节对齐

// ------------------公共定义--------------------------
enum class KvarnSFALayout : uint32_t {
    BSND = 0,
    TND = 1,
    PA_BSND = 2,
};

struct KvarnSFATilingShapeCompareParam {
    int64_t B = 1;
    int64_t S = 1;
    int64_t N = 1;
    int64_t D = 1;
    int64_t T = 1;
    // PA
    int64_t Bs = 1;
    int64_t Bn = 1;
};

enum class KvarnKvStorageMode : uint32_t {
    BATCH_CONTINUOUS = 0,
    PAGE_ATTENTION = 1
};

enum class KvarnSFAPerfMode : uint32_t {
    C_TEMPLATE_MODE = 0,
    V_TEMPLATE_MODE
};

enum class KvarnSFAAxis : uint32_t {
    B = 0,
    S = 1,
    N = 2,
    D = 3,
    K = 3,  // sparse_indices的K和key的D枚举值相同，表达相同位置, 最后一维
    T = 5,
    Bn = 6, // block number
    Bs = 7, // block size
};

struct KvarnSFARequiredParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::StorageShape *shape;
};

struct KvarnSFAOptionalParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::Tensor *tensor;
};

// -----------算子Tiling入参结构体定义---------------
struct KvarnSFAParaInfo {
    KvarnSFARequiredParaInfo query = {nullptr, nullptr};
    KvarnSFARequiredParaInfo key = {nullptr, nullptr};
    KvarnSFARequiredParaInfo value = {nullptr, nullptr};
    KvarnSFARequiredParaInfo sparseIndices = {nullptr, nullptr};
    KvarnSFAOptionalParaInfo blockTable = {nullptr, nullptr};
    KvarnSFAOptionalParaInfo actualSeqLengthsQ = {nullptr, nullptr};
    KvarnSFAOptionalParaInfo actualSeqLengths = {nullptr, nullptr};
    KvarnSFAOptionalParaInfo queryRope = {nullptr, nullptr};
    KvarnSFAOptionalParaInfo keyRope = {nullptr, nullptr};
    KvarnSFAOptionalParaInfo keyDequantScale = {nullptr, nullptr};
    KvarnSFAOptionalParaInfo valueDequantScale = {nullptr, nullptr};
    KvarnSFARequiredParaInfo attenOut = {nullptr, nullptr};
    KvarnSFARequiredParaInfo softmaxMax = {nullptr, nullptr};
    KvarnSFARequiredParaInfo softmaxSum = {nullptr, nullptr};

    const char *layoutQuery = nullptr;
    const char *layoutKV = nullptr;
    const int64_t *sparseBlockSize = nullptr;
    const uint32_t *sparseBlockCount = nullptr;
    const uint32_t *blockSize = nullptr;
    const float *scaleValue = nullptr;
    const int64_t *sparseMode = nullptr;
    const int64_t *attentionMode = nullptr;
    const int64_t *keyQuantMode = nullptr;
    const int64_t *valueQuantMode = nullptr;
    const int64_t *quantScaleRepoMode = nullptr;
    const int64_t *tileSize = nullptr;
    const int64_t *ropeHeadDim = nullptr;
    const int64_t *preTokens = nullptr;
    const int64_t *nextTokens = nullptr;
    const bool *returnSoftmaxLse = nullptr;
};

struct KvarnInnerSplitParams {
    uint32_t s1GBaseSize = 1;
    uint32_t s2BaseSize = 1;
};

// -----------算子TilingData定义---------------
BEGIN_TILING_DATA_DEF(KvarnSparseFlashAttentionVllmBaseParamsMla)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, seqSize)
TILING_DATA_FIELD_DEF(uint32_t, qSeqSize)
TILING_DATA_FIELD_DEF(int64_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
TILING_DATA_FIELD_DEF(uint32_t, actualLenDimsQ)
TILING_DATA_FIELD_DEF(uint32_t, actualLenDimsKV)
TILING_DATA_FIELD_DEF(float, scaleValue)
TILING_DATA_FIELD_DEF(uint32_t, nNumOfQInOneGroup)
TILING_DATA_FIELD_DEF(uint32_t, outputLayout)
TILING_DATA_FIELD_DEF(uint32_t, sparseMode)
TILING_DATA_FIELD_DEF(int64_t, sparseBlockSize)
TILING_DATA_FIELD_DEF(uint32_t, sparseBlockCount)
TILING_DATA_FIELD_DEF(int64_t, dSizeVInput)
TILING_DATA_FIELD_DEF(uint32_t, isActualLenDimsNull)
TILING_DATA_FIELD_DEF(uint32_t, isActualLenDimsKVNull)
TILING_DATA_FIELD_DEF(uint32_t, returnSoftmaxLse)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(KvarnSparseFlashAttentionVllmBaseParamsMlaOp, KvarnSparseFlashAttentionVllmBaseParamsMla)

BEGIN_TILING_DATA_DEF(KvarnSparseFlashAttentionVllmSingleCoreParamsMla)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(KvarnSparseFlashAttentionVllmSingleCoreParamsMlaOp,
    KvarnSparseFlashAttentionVllmSingleCoreParamsMla)

BEGIN_TILING_DATA_DEF(KvarnSparseFlashAttentionVllmSingleCoreTensorSizeMla)
TILING_DATA_FIELD_DEF(uint32_t, mmResUbSize);
TILING_DATA_FIELD_DEF(uint32_t, bmm2ResUbSize);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(KvarnSparseFlashAttentionVllmSingleCoreTensorSizeMlaOp,
    KvarnSparseFlashAttentionVllmSingleCoreTensorSizeMla)

BEGIN_TILING_DATA_DEF(KvarnSparseFlashAttentionVllmSplitKVParamsMla)
TILING_DATA_FIELD_DEF(uint32_t, s2)             // S2切分份数
TILING_DATA_FIELD_DEF(uint32_t, accumOutSize)   // FD workspace
TILING_DATA_FIELD_DEF(uint32_t, logSumExpSize)  // FD workspace
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(KvarnSparseFlashAttentionVllmSplitKVParamsMlaOp,
    KvarnSparseFlashAttentionVllmSplitKVParamsMla)

// 内切基本块参数
BEGIN_TILING_DATA_DEF(KvarnSparseFlashAttentionVllmInnerSplitParams)
TILING_DATA_FIELD_DEF(uint32_t, mBaseSize)
TILING_DATA_FIELD_DEF(uint32_t, s2BaseSize)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(KvarnSparseFlashAttentionVllmInnerSplitParamsOp,
    KvarnSparseFlashAttentionVllmInnerSplitParams)

BEGIN_TILING_DATA_DEF(KvarnSparseFlashAttentionVllmTilingDataMla)
TILING_DATA_FIELD_DEF_STRUCT(KvarnSparseFlashAttentionVllmBaseParamsMla, baseParams);
TILING_DATA_FIELD_DEF_STRUCT(KvarnSparseFlashAttentionVllmSplitKVParamsMla, splitKVParams);
TILING_DATA_FIELD_DEF_STRUCT(KvarnSparseFlashAttentionVllmSingleCoreParamsMla, singleCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(KvarnSparseFlashAttentionVllmSingleCoreTensorSizeMla, singleCoreTensorSize);
TILING_DATA_FIELD_DEF_STRUCT(KvarnSparseFlashAttentionVllmInnerSplitParams, innerSplitParams);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(KvarnSparseFlashAttentionVllm, KvarnSparseFlashAttentionVllmTilingDataMla)

template <typename T> inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd) - 1) / (rnd) * (rnd)));
}

static std::string KvarnSFADataTypeToSerialString(ge::DataType type);
std::string KvarnSFATensorDesc2String(const gert::StorageShape *shape, const gert::CompileTimeTensorDesc *tensor);
std::string KvarnSFADebugTilingContext(const gert::TilingContext *context);
std::string KvarnSFALayoutToSerialString(KvarnSFALayout layout);

// -----------算子Tiling入参信息类---------------
struct KvarnSFATilingInfo {
    const char *opName = nullptr;
    fe::PlatFormInfos *platformInfo = nullptr;
    KvarnSFAParaInfo opParamInfo;

    // Base Param
    NpuArch npuArch = NpuArch::DAV_2201;
    bool isA5 = false;
    uint32_t bSize = 0;
    uint32_t n1Size = 0;
    uint32_t n2Size = 0;
    uint32_t s1Size = 0;
    int64_t s2Size = 0;
    uint32_t qHeadDim = 0;
    uint32_t kHeadDim = 0;
    uint32_t vHeadDim = 0;
    uint32_t gSize = 0;
    uint32_t ropeHeadDim = 0;
    uint32_t qTSize = 0; // 仅TND时生效
    uint32_t kvTSize = 0; // 仅TND时生效
    float scaleValue = 0;
    uint32_t innerPrecise = 0;
    uint32_t l2CacheOffFlag = 0;
    int64_t sparseBlockSize = 0;
    int64_t sparseBlockCount = 0;

    bool pageAttentionFlag = false;
    int64_t blockSize = 0;
    uint32_t blockTypeSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t totalBlockNum = 0;

    uint32_t actualLenDimsQ = 0;
    uint32_t maxActualseq = 0;

    bool actualQSeqLenFlag = false;
    bool actualSeqLenFlag = false;
    bool isSameSeqAllKVTensor = true;
    bool isSameActualseq = true;
    uint32_t actualLenDimsKV = 0;
    std::vector<int64_t> kvListSeqLens {};

    uint32_t sparseMode = 0;
    bool returnSoftmaxLse = false;

    int64_t attentionMode = 0;
    int64_t keyQuantMode = 0;
    int64_t valueQuantMode = 0;
    int64_t quantScaleRepoMode = 0;
    int64_t tileSize = 0;
    int64_t preTokens = 0;
    int64_t nextTokens = 0;

    ge::DataType inputQType = ge::DT_FLOAT16;
    ge::DataType inputKvType = ge::DT_FLOAT16;
    ge::DataType outputType = ge::DT_FLOAT16;

    KvarnKvStorageMode kvStorageMode = KvarnKvStorageMode::BATCH_CONTINUOUS;

    KvarnSFALayout qLayout = KvarnSFALayout::BSND;
    KvarnSFALayout topkLayout = KvarnSFALayout::BSND;
    KvarnSFALayout outLayout = KvarnSFALayout::BSND;
    KvarnSFALayout kvLayout = KvarnSFALayout::BSND;

    ge::DataType inputQRopeType = ge::DT_FLOAT16;
    ge::DataType inputKRopeType = ge::DT_FLOAT16;

    uint64_t l2CacheSize = 0;
    int64_t dSizeVInput = 0;
};

// ---------------算子Tiling类---------------
class KvarnSFAMlaTiling {
public:
    explicit KvarnSFAMlaTiling(gert::TilingContext *context) : context_(context) {}
    ge::graphStatus DoOpTiling(KvarnSFATilingInfo *qsfaInfo);

private:
    ge::graphStatus SetBlockDim(uint32_t blockDim) const;
    ge::graphStatus SetTilingKey(uint64_t tilingKey) const;
    ge::graphStatus SetWorkspaceSize(uint64_t workspaceSize) const;
    ge::graphStatus SetTilingData(TilingDef &tilingData) const;
    gert::TilingContext *context_ = nullptr;
    ge::graphStatus GetPlatformInfo();
    void GenTilingKey();
    bool DealSameSeqEachBatch();

    void ZeroTensorProcess() const;
    void InitParams();

    void Split();
    bool IsBalanceSplitCore();

    void SplitBalanced();
    void CalcInnerSize(uint32_t qsfaS2Size);

    bool IsFlashDecode(uint32_t coreNum);

    void FillTilingBaseParamsMla();
    void FillTilingSplitKVMla();

    void FillTilingSingleCoreParamsMla();
    void FillTilingSingleCoreTensorSizeMla();
    void FillTiling();

    void CalcUbBmm();
    void CheckUbSpace();
    void NormalCalcFDWorkSpace(const uint32_t actCoreNum);
    void CalcFDWorkSpace(const uint32_t actCoreNum);
    void GetWorkspaceSize();

    uint32_t CalcBalanceFDParamNums(const uint32_t actCoreNum) const;

    void CalcBlockDim();

    bool balanceModeFlag_ = false;
    bool splitKVFlag_ = false;

    uint32_t coreNum_ = 0;
    KvarnSFAPerfMode perfMode_ = KvarnSFAPerfMode::V_TEMPLATE_MODE;
    uint32_t kvSplitPart_ = 1;
    size_t mmResUbSize_ = 0;
    size_t bmm2ResUbSize_ = 0;
    size_t qPreSizeMla_ = 0;
    uint32_t sInnerLoopTimes_ = 0;
    uint32_t sInnerSize_ = 0;
    uint32_t sInnerSizeTail_ = 0;
    uint32_t sInnerSizeAlign_ = 0;
    uint32_t kvSplit_ = 0;
    uint32_t usedCoreNum_ = 0;
    uint32_t formerCoreNum_ = 0;
    uint32_t blockSplitBn2Range_ = 0;
    uint32_t tailSplitedBatchRange_ = 0;

    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    size_t libapiSize_ = 0;

    KvarnSparseFlashAttentionVllmTilingDataMla tilingData_;
    uint32_t blockDim_{0};
    uint64_t workspaceSize_{0};
    uint64_t tilingKey_{0};

    uint32_t headDimAlign_ = 0;
    uint32_t mBaseSize_ = 128;
    uint32_t mFdBaseSize_ = 8;

    KvarnSFATilingInfo *qsfaInfo_ = nullptr;
};

// -----------算子Tiling入参信息解析及Check类---------------
class KvarnSFATilingCheck {
public:
    explicit KvarnSFATilingCheck(const KvarnSFATilingInfo &qsfaInfo) : qsfaInfo_(qsfaInfo) {};
    ~KvarnSFATilingCheck() = default;
    ge::graphStatus Process();
private:
    void Init();
    void LogErrorDtypeSupport(const std::vector<ge::DataType> &expectDtypeList,
        const ge::DataType &actualDtype, const std::string &name) const;
    ge::graphStatus CheckDtypeSupport(const gert::CompileTimeTensorDesc *qsfaDesc,
        const std::string &name) const;
    template <typename T> void LogErrorNumberSupport(const std::vector<T> &expectNumberList,
        const T &actualValue, const std::string &name, const std::string subName) const;
    template <typename T> void LogErrorDimNumSupport(const std::vector<T> &expectNumberList,
        const T &actualValue, const std::string &name) const;
    ge::graphStatus CheckDimNumSupport(const gert::StorageShape *shape,
        const std::vector<size_t> &qsfaExpectDimNumList, const std::string &name) const;
    ge::graphStatus CheckDimNumInLayoutSupport(const KvarnSFALayout &layout,
        const gert::StorageShape *shape, const std::string &name) const;
    void LogErrorLayoutSupport(const std::vector<KvarnSFALayout> &expectLayoutList,
        const KvarnSFALayout &actualLayout, const std::string &name) const;
    ge::graphStatus GetExpectedShape(gert::Shape &shapeExpected,
    const KvarnSFATilingShapeCompareParam &param, const KvarnSFALayout &layout) const;
    ge::graphStatus CompareShape(KvarnSFATilingShapeCompareParam &param,
        const gert::Shape &shape, const KvarnSFALayout &layout, const std::string &name) const;
    ge::graphStatus CheckLayoutSupport(const KvarnSFALayout &actualLayout, const std::string &name) const;
    ge::graphStatus CheckSingleParaQuery() const;
    ge::graphStatus CheckSingleParaKey() const;
    ge::graphStatus CheckSingleParaValue() const;
    ge::graphStatus CheckSingleParaAttenOut() const;
    ge::graphStatus CheckSingleParaNumHeads() const;
    ge::graphStatus CheckSingleParaKvHeadNums() const;
    ge::graphStatus CheckSingleParaLayout() const;
    ge::graphStatus CheckSingleParaSparseMode() const;
    ge::graphStatus CheckSingleParaSparseBlockSize() const;
    ge::graphStatus CheckSingleParaSparseIndices() const;
    ge::graphStatus CheckSinglePara() const;
    ge::graphStatus CheckMultiParaConsistency() const;
    ge::graphStatus CheckDequantScaleNotExistence();
    template <typename T> ge::graphStatus CheckAttrValueByMap(
        std::map<std::string, std::pair<const T *, T>> &attrMap) const;
    ge::graphStatus CheckParaExistenceMlaAntiquant() const;
    ge::graphStatus CheckParaExistenceGqaAntiquant() const;
    ge::graphStatus CheckParaExistenceMla() const;
    ge::graphStatus CheckParaExistence();
    void SetQSFAShapeCompare();
    ge::graphStatus CheckKVDType();
    ge::graphStatus CheckKVShapeForBatchContinuous();
    ge::graphStatus CheckKVShapeForPageAttention();
    ge::graphStatus CheckKVShape();
    ge::graphStatus CheckKV();
    ge::graphStatus CheckTopK();
    ge::graphStatus CheckTopkShape();
    ge::graphStatus CheckBlockTable() const;
    ge::graphStatus CheckDTypeConsistency(const ge::DataType &actualDtype,
    const ge::DataType &expectDtype, const std::string &name) const;

    ge::graphStatus CheckAttenOut();
    ge::graphStatus CheckAttenOutShape();
    ge::graphStatus CheckActualSeqLensQ();
    ge::graphStatus CheckActualSeqLensQShape();
    ge::graphStatus CheckActualSeqLensQDType();
    ge::graphStatus CheckActualSeqLens();
    ge::graphStatus CheckActualSeqLensDType();
    ge::graphStatus CheckActualSeqLensShape();
    ge::graphStatus CheckMultiParaConsistency();

    ge::graphStatus CheckFeatureMlaAntiquantShape() const;
    ge::graphStatus CheckFeatureMlaAntiquantShapeSizes() const;
    ge::graphStatus CheckFeatureMlaAntiquantShapeSparseAndHeadDim() const;
    ge::graphStatus CheckFeatureMlaAntiquantLayout() const;
    ge::graphStatus CheckFeatureMlaAntiquantDtype() const;
    ge::graphStatus CheckFeatureMlaAntiquantAttr() const;
    ge::graphStatus CheckFeatureMlaAntiquantPa() const;
    ge::graphStatus CheckFeatureMlaAntiquant() const;
    ge::graphStatus CheckFeatureMla() const;
    ge::graphStatus CheckFeature() const;

private:
    const char *opName_;
    fe::PlatFormInfos *platformInfo_;
    KvarnSFAParaInfo opParamInfo_;
    const KvarnSFATilingInfo &qsfaInfo_;

    uint32_t bSize_ = 0;
    uint32_t n1Size_ = 0;
    uint32_t n2Size_ = 0;
    uint32_t gSize_ = 0;
    uint32_t s1Size_ = 0;
    int64_t s2Size_ = 0;
    uint32_t qHeadDim_ = 0;
    uint32_t kHeadDim_ = 0;
    uint32_t vHeadDim_ = 0;
    uint32_t qTSize_ = 0; // 仅TND时生效
    uint32_t kvTSize_ = 0; // 仅TND时生效
    KvarnKvStorageMode kvStorageMode_ = KvarnKvStorageMode::BATCH_CONTINUOUS;
    uint32_t sparseBlockCount_ = 0;
    int64_t sparseBlockSize_ = 0;
    int32_t attentionMode_ = 0;
    int32_t keyQuantMode_ = 0;
    int32_t valueQuantMode_ = 0;
    int32_t quantScaleRepoMode_ = 0;
    int64_t tileSize_ = 0;
    int64_t preTokens_ = 0;
    int64_t nextTokens_ = 0;
    int32_t ropeHeadDim_ = 0;

    KvarnSFALayout qLayout_ = KvarnSFALayout::BSND;
    KvarnSFALayout topkLayout_ = KvarnSFALayout::BSND;
    KvarnSFALayout outLayout_ = KvarnSFALayout::BSND;
    KvarnSFALayout kvLayout_ = KvarnSFALayout::BSND;

    uint32_t maxBlockNumPerBatch_ = 0;
    int64_t blockSize_ = 0;

    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    NpuArch npuArch_ = NpuArch::DAV_2201;
    bool isA5_ = false;
    uint64_t l2CacheSize_ = 0;

    ge::DataType inputQType_ = ge::DT_FLOAT16;
    ge::DataType inputKvType_ = ge::DT_FLOAT16;
    ge::DataType outputType_ = ge::DT_FLOAT16;

    gert::Shape queryShapeCmp_{};
    gert::Shape keyShapeCmp_{};
    gert::Shape valueShapeCmp_{};
    gert::Shape topkShapeCmp_{};
    gert::Shape attenOutShapeCmp_{};
};

class KvarnSFAInfoParser {
public:
    explicit KvarnSFAInfoParser(const gert::TilingContext *context) : context_(context) {}
    ~KvarnSFAInfoParser() = default;

    ge::graphStatus CheckRequiredInOutExistence() const;
    ge::graphStatus CheckRequiredAttrExistence() const;
    ge::graphStatus CheckRequiredParaExistence() const;

    ge::graphStatus GetActualSeqLenQSize(uint32_t &size);
    ge::graphStatus GetNpuInfo();
    ge::graphStatus GetOpName();
    void GetOptionalInputParaInfo();
    void GetInputParaInfo();
    void GetOutputParaInfo();
    ge::graphStatus GetAttrParaInfo();
    ge::graphStatus GetOpParaInfo();
    ge::graphStatus GetKvCache();

    ge::graphStatus GetInOutDataType();
    ge::graphStatus GetQTSize();
    ge::graphStatus GetBatchSize();
    ge::graphStatus GetKVTSize();
    ge::graphStatus GetQHeadDim();
    ge::graphStatus GetKHeadDim();
    ge::graphStatus GetS1Size();
    ge::graphStatus GetKvStorageMode();
    ge::graphStatus GetKvLayout();
    void SetQSFAShape();
    ge::graphStatus GetS2SizeForBatchContinuous();
    ge::graphStatus GetMaxBlockNumPerBatch();
    ge::graphStatus GetBlockSize();
    ge::graphStatus GetS2SizeForPageAttention();
    ge::graphStatus GetS2Size();
    ge::graphStatus GetValueHeadDim();
    ge::graphStatus GetDSizeKV();
    ge::graphStatus GetRopeHeadDim();
    ge::graphStatus GetQueryAndOutLayout();
    ge::graphStatus GetTopkLayout();
    ge::graphStatus GetN1Size();
    ge::graphStatus GetN2Size();
    ge::graphStatus GetGSize();
    ge::graphStatus GetSparseBlockCount();
    ge::graphStatus GetActualseqInfo();
    ge::graphStatus GetShapeAndSizeInfo();
    void GenerateInfo(KvarnSFATilingInfo &qsfaInfo);
    void FillTilingInfoAttrsAndLayouts(KvarnSFATilingInfo &qsfaInfo);
    ge::graphStatus Parse(KvarnSFATilingInfo &qsfaInfo);

    const gert::TilingContext *context_ = nullptr;

    const char *opName_;
    fe::PlatFormInfos *platformInfo_;
    KvarnSFAParaInfo opParamInfo_;

    uint32_t bSize_ = 0;
    uint32_t n1Size_ = 0;
    uint32_t n2Size_ = 0;
    uint32_t gSize_ = 0;
    uint32_t s1Size_ = 0;
    int64_t s2Size_ = 0;
    uint32_t qHeadDim_ = 0;
    uint32_t kHeadDim_ = 0;
    uint32_t vHeadDim_ = 0;
    int32_t ropeHeadDim_ = 0;
    int64_t dSizeKV_ = 0;
    uint32_t qTSize_ = 0; // 仅TND时生效
    uint32_t kvTSize_ = 0; // 仅TND时生效
    KvarnKvStorageMode kvStorageMode_ = KvarnKvStorageMode::BATCH_CONTINUOUS;
    uint32_t sparseBlockCount_ = 0;

    KvarnSFALayout qLayout_ = KvarnSFALayout::BSND;
    KvarnSFALayout topkLayout_ = KvarnSFALayout::BSND;
    KvarnSFALayout outLayout_ = KvarnSFALayout::BSND;
    KvarnSFALayout kvLayout_ = KvarnSFALayout::BSND;

    uint32_t maxBlockNumPerBatch_ = 0;
    uint32_t blockSize_ = 0;

    NpuArch npuArch_ = NpuArch::DAV_2201;
    bool isA5_ = false;

    ge::DataType inputQType_ = ge::DT_FLOAT16;
    ge::DataType inputKvType_ = ge::DT_FLOAT16;
    ge::DataType outputType_ = ge::DT_FLOAT16;

    uint64_t l2CacheSize_ = 0;

    bool isSameSeqAllKVTensor_ = true;
    bool isSameActualseq_ = true;
    uint32_t maxActualseq_ = 0;

    uint32_t actualLenDimsQ_ = 0;
    uint32_t actualLenDimsKV_ = 0;

    gert::Shape queryShape_{};
    gert::Shape keyShape_{};
    gert::Shape valueShape_{};
    gert::Shape sparseIndicesShape_{};

    // KVarN tile geometry (attrs): one record per kvarnGroup tokens,
    // kvarnBits-per-value signed int4. The record cache is 2D
    // [num_blocks, REC]; the tiling consumes a VIRTUAL paged key shape
    // [num_blocks, kvarnGroup, 1, poolRowBytes] whose row is the fp16
    // tail-pool row (the largest per-token source), so the C8-derived
    // geometry/UB math runs unchanged.
    int64_t kvarnGroup_ = 128;
    int64_t kvarnBits_ = 4;
};
} // namespace optiling
#endif // KV_QUANT_SPARSE_FLASH_ATTENTION_VLLM_TILING_H
