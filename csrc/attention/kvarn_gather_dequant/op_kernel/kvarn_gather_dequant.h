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
 * \file kvarn_gather_dequant.h
 * \brief KvarnGatherDequant kernel
 *
 * Per selected token s (S = batch * topk):
 *   t    = clamp(topkIndices[s], 0, maxT)
 *   req  = s / topk
 *   blk  = realBt[req, t / group]         (physical cache block)
 *   pos  = t % group
 *   slot = b2s[blk]                        (>=0: pool row, <0: packed record)
 *   pool:  latWs[dst[s]] = cast(latPool[slot, pos])            (fp16 -> bf16)
 *   record: latWs[dst[s]] = cast((q4 * scale + zp) * s_row)    (fp16 -> bf16)
 *           ropeWs[dst[s]] = cast(record rope / pool rope)
 * The nibble pairing is split-halves: byte i of token t packs channel i
 * (low nibble) and channel i + r/2 (high nibble), so the dequant is pure
 * elementwise — matching kvarn_mla_flush / kvarn_mla_dequant exactly.
 * Nibble extraction is bitwise (And with a constant 0xF0 mask) plus exact
 * fp16 arithmetic: hi = (x & 0xF0) * 2^-4, lo = x - (x & 0xF0).
 * All cross-engine dataflow uses TQue EnQue/DeQue (canonical sync).
 */

#ifndef KVARN_GATHER_DEQUANT_KERNEL_H
#define KVARN_GATHER_DEQUANT_KERNEL_H

#include "kernel_operator.h"

namespace KvarnGatherDequantNs {
using namespace AscendC;

// NOTE: BUFFER_NUM=1 (no double buffering). With BUFFER_NUM=2 the first
// recycle of a queue buffer races the MTE2 copy on this part: tokens at
// offsets 1-3 of a core's range intermittently read not-yet-landed data
// (all-zero rows). The kernel is launch-latency-bound, not
// bandwidth-bound, so the lost pipelining is irrelevant.
constexpr uint32_t BUFFER_NUM = 1;

struct KvarnGatherDequantTilingData {
    uint32_t numSel;
    uint32_t topk;
    uint32_t r;
    uint32_t ropeDim;
    uint32_t group;
    uint32_t nb;
    uint32_t scOff;
    uint32_t zpOff;
    uint32_t srOff;
    uint32_t rpOff;
    uint32_t recBytes;
    uint32_t maxT;
    uint32_t btWidth;
    uint32_t scratchSlot;
    uint32_t corePerNum;
    uint32_t coreTail;
};

class KvarnGatherDequantKernel {
 public:
    __aicore__ inline KvarnGatherDequantKernel() {}

    __aicore__ inline void Init(AscendC::TPipe* pipe, KvarnGatherDequantTilingData* tiling) {
        pipe_ = pipe;
        numSel = tiling->numSel;
        topk = tiling->topk;
        r = tiling->r;
        ropeDim = tiling->ropeDim;
        group = tiling->group;
        nb = tiling->nb;
        scOff = tiling->scOff;
        zpOff = tiling->zpOff;
        srOff = tiling->srOff;
        rpOff = tiling->rpOff;
        recBytes = tiling->recBytes;
        maxT = tiling->maxT;
        btWidth = tiling->btWidth;
        scratchSlot = tiling->scratchSlot;
        corePerNum = tiling->corePerNum;
        coreTail = tiling->coreTail;

        uint32_t coreId = GetBlockIdx();
        uint32_t myCount = corePerNum + (coreId < coreTail ? 1 : 0);
        start_ = coreId * corePerNum + (coreId < coreTail ? coreId : coreTail);
        end_ = start_ + myCount;
        if (end_ > numSel) {
            end_ = numSel;
        }

        // Input queues (MTE2 -> V sync handled by EnQue/DeQue).
        pipe_->InitBuffer(inPackedQue, BUFFER_NUM, nb);                       // uint8 [nb]
        pipe_->InitBuffer(inScaleQue, BUFFER_NUM, r * sizeof(half));          // half [r]
        pipe_->InitBuffer(inZpQue, BUFFER_NUM, r * sizeof(half));             // half [r]
        pipe_->InitBuffer(inSrowQue, BUFFER_NUM, group * sizeof(half));      // half [group]
        pipe_->InitBuffer(inRopeQue, BUFFER_NUM, ropeDim * sizeof(half));     // half [ropeDim]
        // Output queues (V -> MTE3 sync handled by EnQue/DeQue).
        pipe_->InitBuffer(outLatQue, BUFFER_NUM, r * sizeof(bfloat16_t));    // bf16 [r]
        pipe_->InitBuffer(outRopeQue, BUFFER_NUM, ropeDim * sizeof(bfloat16_t));  // bf16 [ropeDim]
        // Pure-compute scratch.
        pipe_->InitBuffer(qBuf_, (r + 2 * nb) * sizeof(half));               // half [r + 2nb]
        pipe_->InitBuffer(latFp32Buf_, r * sizeof(float));                   // float [r]
        pipe_->InitBuffer(ropeFp32Buf_, ropeDim * sizeof(float));            // float [ropeDim]
    }

    __aicore__ inline void Process(GM_ADDR cache, GM_ADDR topkIndices, GM_ADDR realBt, GM_ADDR b2s,
                                   GM_ADDR latPool, GM_ADDR ropePool, GM_ADDR dst, GM_ADDR latWs,
                                   GM_ADDR ropeWs) {
        cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(cache));
        cacheHalfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cache));
        tiGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topkIndices));
        btGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(realBt));
        b2sGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(b2s));
        latPoolGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(latPool));
        ropePoolGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ropePool));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(dst));
        latWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(latWs));
        ropeWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ropeWs));

        auto qLocal = qBuf_.Get<half>();
        auto latFp32Local = latFp32Buf_.Get<float>();
        auto ropeFp32Local = ropeFp32Buf_.Get<float>();

        // Both record and pool rows flow through the SAME queue objects
        // (the pool path reuses the half[r]/half[ropeDim] staging queues).
        // Every iteration keeps each queue's EnQue/DeQue balanced regardless
        // of which path it takes.
        for (uint32_t s = start_; s < end_; ++s) {
            int32_t t = tiGm.GetValue(s);
            if (t < 0) {
                t = 0;
            }
            if (static_cast<uint32_t>(t) > maxT) {
                t = static_cast<int32_t>(maxT);
            }
            uint32_t req = s / topk;
            uint32_t blkIdx = static_cast<uint32_t>(t) / group;
            uint32_t pos = static_cast<uint32_t>(t) % group;
            int64_t blk = btGm.GetValue(req * btWidth + blkIdx);
            int64_t slot = b2sGm.GetValue(blk);
            int64_t d = dstGm.GetValue(s);
            if (slot >= 0) {
                CopyInPool(static_cast<uint64_t>(slot), pos);
                ComputePool();
            } else {
                CopyInRecord(static_cast<uint64_t>(blk), pos);
                ComputeRecord(pos);
            }
            CopyOut(d);
        }
    }

 private:
    __aicore__ inline void CopyInRecord(uint64_t blk, uint32_t pos) {
        uint64_t baseByte = blk * recBytes;
        auto packed = inPackedQue.AllocTensor<uint8_t>();
        DataCopy(packed, cacheGm[baseByte + pos * nb], nb);
        inPackedQue.EnQue(packed);
        auto scale = inScaleQue.AllocTensor<half>();
        DataCopy(scale, cacheHalfGm[(baseByte + scOff) / 2], r);
        inScaleQue.EnQue(scale);
        auto zp = inZpQue.AllocTensor<half>();
        DataCopy(zp, cacheHalfGm[(baseByte + zpOff) / 2], r);
        inZpQue.EnQue(zp);
        auto srow = inSrowQue.AllocTensor<half>();
        DataCopy(srow, cacheHalfGm[(baseByte + srOff) / 2], group);
        inSrowQue.EnQue(srow);
        auto rope = inRopeQue.AllocTensor<half>();
        DataCopy(rope, cacheHalfGm[(baseByte + rpOff) / 2 + pos * ropeDim], ropeDim);
        inRopeQue.EnQue(rope);
    }

    __aicore__ inline void CopyInPool(uint64_t slot, uint32_t pos) {
        // Pool rows are fp16 [r] / [ropeDim] — the same staging shapes the
        // record path uses for scale (half[r]) and rope (half[ropeDim]).
        uint64_t row = slot * group + pos;
        auto lat = inScaleQue.AllocTensor<half>();
        DataCopy(lat, latPoolGm[row * r], r);
        inScaleQue.EnQue(lat);
        auto rope = inRopeQue.AllocTensor<half>();
        DataCopy(rope, ropePoolGm[row * ropeDim], ropeDim);
        inRopeQue.EnQue(rope);
    }

    __aicore__ inline void ComputePool() {
        auto lat = inScaleQue.DeQue<half>();
        auto ropeIn = inRopeQue.DeQue<half>();

        auto latFp32Local = latFp32Buf_.Get<float>();
        auto ropeFp32Local = ropeFp32Buf_.Get<float>();
        Cast(latFp32Local, lat, RoundMode::CAST_NONE, r);
        Cast(ropeFp32Local, ropeIn, RoundMode::CAST_NONE, ropeDim);
        PipeBarrier<PIPE_V>();
        auto latOut = outLatQue.AllocTensor<bfloat16_t>();
        Cast(latOut, latFp32Local, RoundMode::CAST_RINT, r);
        auto ropeOut = outRopeQue.AllocTensor<bfloat16_t>();
        Cast(ropeOut, ropeFp32Local, RoundMode::CAST_RINT, ropeDim);
        outLatQue.EnQue(latOut);
        outRopeQue.EnQue(ropeOut);

        inScaleQue.FreeTensor(lat);
        inRopeQue.FreeTensor(ropeIn);
    }

    __aicore__ inline void ComputeRecord(uint32_t pos) {
        auto packed = inPackedQue.DeQue<uint8_t>();
        auto scale = inScaleQue.DeQue<half>();
        auto zp = inZpQue.DeQue<half>();
        auto srow = inSrowQue.DeQue<half>();
        auto ropeIn = inRopeQue.DeQue<half>();

        auto qLocal = qBuf_.Get<half>();
        auto latFp32Local = latFp32Buf_.Get<float>();
        auto ropeFp32Local = ropeFp32Buf_.Get<float>();

        // Native int4 -> fp16 unpack (vconv_s42f16): one unary cast
        // replaces the whole nibble-extraction chain. The record stores
        // signed nibbles (q - 8) in interleaved channel order, so the
        // unpack yields channels 0..r-1 in memory order; the +8 offset
        // is absorbed into the record's zp.
        auto qBase = qLocal[nb];
        Cast(qBase, packed.ReinterpretCast<int4b_t>(), RoundMode::CAST_NONE, r);
        PipeBarrier<PIPE_V>();
        Mul(qBase, qBase, scale, r);
        PipeBarrier<PIPE_V>();
        Add(qBase, qBase, zp, r);
        PipeBarrier<PIPE_V>();
        // srow.GetValue is a SCALAR-pipe read of MTE2-copied data; the
        // TQue event only syncs MTE2 -> V. Fence MTE2 -> S explicitly
        // (canonical SetFlag/WaitFlag pattern, cf. sync_collectives.h)
        // or the read races the copy and zeroes whole rows.
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        Muls(qBase, qBase, srow.GetValue(pos), r);
        PipeBarrier<PIPE_V>();
        Cast(latFp32Local, qBase, RoundMode::CAST_NONE, r);
        Cast(ropeFp32Local, ropeIn, RoundMode::CAST_NONE, ropeDim);
        PipeBarrier<PIPE_V>();
        auto latOut = outLatQue.AllocTensor<bfloat16_t>();
        Cast(latOut, latFp32Local, RoundMode::CAST_RINT, r);
        auto ropeOut = outRopeQue.AllocTensor<bfloat16_t>();
        Cast(ropeOut, ropeFp32Local, RoundMode::CAST_RINT, ropeDim);
        outLatQue.EnQue(latOut);
        outRopeQue.EnQue(ropeOut);

        inPackedQue.FreeTensor(packed);
        inScaleQue.FreeTensor(scale);
        inZpQue.FreeTensor(zp);
        inSrowQue.FreeTensor(srow);
        inRopeQue.FreeTensor(ropeIn);
    }

    __aicore__ inline void CopyOut(int64_t d) {
        auto latOut = outLatQue.DeQue<bfloat16_t>();
        auto ropeOut = outRopeQue.DeQue<bfloat16_t>();
        DataCopy(latWsGm[d * r], latOut, r);
        DataCopy(ropeWsGm[d * ropeDim], ropeOut, ropeDim);
        outLatQue.FreeTensor(latOut);
        outRopeQue.FreeTensor(ropeOut);
    }

    AscendC::TPipe* pipe_ = nullptr;
    uint32_t start_ = 0;
    uint32_t end_ = 0;
    uint32_t numSel = 0;
    uint32_t topk = 0;
    uint32_t r = 0;
    uint32_t ropeDim = 0;
    uint32_t group = 0;
    uint32_t nb = 0;
    uint32_t scOff = 0;
    uint32_t zpOff = 0;
    uint32_t srOff = 0;
    uint32_t rpOff = 0;
    uint32_t recBytes = 0;
    uint32_t maxT = 0;
    uint32_t btWidth = 0;
    uint32_t scratchSlot = 0;
    uint32_t corePerNum = 0;
    uint32_t coreTail = 0;

    AscendC::TBuf<AscendC::TPosition::VECCALC> qBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> latFp32Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ropeFp32Buf_;

    TQue<QuePosition::VECIN, BUFFER_NUM> inPackedQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> inScaleQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> inZpQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> inSrowQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> inRopeQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outLatQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outRopeQue;

    GlobalTensor<uint8_t> cacheGm;
    GlobalTensor<half> cacheHalfGm;
    GlobalTensor<int32_t> tiGm;
    GlobalTensor<int32_t> btGm;
    GlobalTensor<int64_t> b2sGm;
    GlobalTensor<half> latPoolGm;
    GlobalTensor<half> ropePoolGm;
    GlobalTensor<int64_t> dstGm;
    GlobalTensor<bfloat16_t> latWsGm;
    GlobalTensor<bfloat16_t> ropeWsGm;
};

}  // namespace KvarnGatherDequantNs

#endif  // KVARN_GATHER_DEQUANT_KERNEL_H
