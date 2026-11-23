# SPDX-License-Identifier: Apache-2.0
"""End-to-end pipeline test of the KVarN Ascend attention backend.

Simulates multi-step serving (prefill spanning several tiles, decode steps,
tile flush, sink handling, block reuse, mixed batches, FA-group splits)
directly against the builder + impl, and compares attention outputs against
a full-precision SDPA reference. Requires an NPU.

Run: pytest -sv tests/ut/attention/kvarn/test_kvarn_backend_pipeline.py
"""

from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn.functional as F

import vllm_ascend  # noqa: F401
from vllm_ascend.attention.kvarn_v1 import (
    AscendKVarNBackend,
    AscendKVarNImpl,
    AscendKVarNMetadataBuilder,
)
from vllm_ascend.core.kv_cache_interface import AscendKVarNFullAttentionSpec

G = 128


@dataclass
class _FakeCAM:
    num_reqs: int
    num_input_tokens: int
    block_table_tensor: torch.Tensor
    slot_mapping: torch.Tensor
    seq_lens_cpu: torch.Tensor
    query_start_loc_cpu: torch.Tensor
    causal: bool = True
    attn_state: Any = None
    # The builder's fallback chain reads these before seq_lens_cpu /
    # query_start_loc_cpu (None in async scheduling mode); None selects the
    # primary fields here.
    _seq_lens_cpu: torch.Tensor | None = None
    query_start_loc: torch.Tensor | None = None


@dataclass
class _FakeVllmConfig:
    cache_config: Any
    scheduler_config: Any
    model_config: Any = None
    parallel_config: Any = None


@dataclass
class _FakeCacheConfig:
    cache_dtype: str
    block_size: int


@dataclass
class _FakeSchedConfig:
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 4096


def _make_backend(dtype: str, num_layers: int = 1, num_blocks: int = 64):
    device = torch.device("npu")
    AscendKVarNBackend._impls.clear()
    AscendKVarNBackend._H_cache.clear()
    AscendKVarNBackend._mat_bufs.clear()

    tile_bytes = 13824 if "v2" in dtype else 17920
    spec = AscendKVarNFullAttentionSpec(
        block_size=G,
        num_kv_heads=2,
        head_size=128,
        head_size_v=128,
        dtype=torch.uint8,
        state_content_bytes=tile_bytes,
        tokens_per_state=G,
        cache_dtype_str=dtype,
    )
    vllm_config = _FakeVllmConfig(
        cache_config=_FakeCacheConfig(dtype, G),
        scheduler_config=_FakeSchedConfig(),
    )
    builder = AscendKVarNMetadataBuilder(spec, ["l0"], vllm_config, device)

    impls = [
        AscendKVarNImpl(num_heads=4, head_size=128, scale=128**-0.5, num_kv_heads=2, kv_cache_dtype=dtype)
        for _ in range(num_layers)
    ]
    for impl in impls:
        impl.vllm_config = vllm_config  # engine identity for flush scoping
    caches = [
        torch.zeros(
            *AscendKVarNBackend.get_kv_cache_shape(num_blocks, G, 2, 128, cache_dtype_str=dtype),
            dtype=torch.uint8,
            device=device,
        )
        for _ in range(num_layers)
    ]
    return builder, impls, caches, device


def _ref_attention(k_all, v_all, q_all, q_lens, kv_lens, scale):
    """Full-precision per-request bottom-right causal SDPA reference (GQA)."""
    outs, qo, ko = [], 0, 0
    rep = q_all.shape[1] // k_all.shape[1]
    for ql, kl in zip(q_lens, kv_lens):
        q = q_all[qo : qo + ql].transpose(0, 1).float()
        k = k_all[ko : ko + kl].transpose(0, 1).float().repeat_interleave(rep, 0)
        v = v_all[ko : ko + kl].transpose(0, 1).float().repeat_interleave(rep, 0)
        hist = kl - ql
        if ql == kl:
            o = F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=True)
        else:
            # NPU SDPA does not accept attn_mask; manual bottom-right
            # causal softmax reference.
            dev = q.device
            idx = torch.arange(kl, device=dev).unsqueeze(0)  # [1, kl]
            qidx = hist + torch.arange(ql, device=dev).unsqueeze(1)  # [ql, 1]
            allowed = (idx <= qidx).unsqueeze(0)  # [1, ql, kl]
            scores = (q @ k.transpose(-1, -2)) * scale  # [H, ql, kl]
            scores = scores.masked_fill(~allowed, float("-inf"))
            w = torch.softmax(scores, dim=-1)
            o = w @ v  # [H, ql, D]
        outs.append(o.transpose(0, 1).reshape(ql, -1))
        qo += ql
        ko += kl
    return torch.cat(outs)


def _step_inputs(block_tables, seq_lens, q_lens, new_tokens_per_req):
    """Build slot_mapping from (block_table, seq_lens, q_lens).

    ``new_tokens_per_req`` lists the (block, pos) writes of this step.
    """
    slot_mapping = []
    for writes in new_tokens_per_req:
        slot_mapping.extend(b * G + p for b, p in writes)
    return slot_mapping


def _writes_for(block_table, seq_len, q_len):
    """The (block, pos) cells a request writes when growing to seq_len."""
    start = seq_len - q_len
    return [(block_table[(start + i) // G], (start + i) % G) for i in range(q_len)]


def _run(dtype: str, scenario, seed: int = 0) -> float:
    """scenario: list of (block_table, seq_lens, q_lens). Returns min cos.

    Per-request token streams persist across steps (a row whose seq_len
    drops is treated as a new request). Queries are fresh every step.
    """
    torch.manual_seed(seed)
    builder, impls, caches, device = _make_backend(dtype)
    scale = 128**-0.5
    cos_min = 1.0
    k_streams: dict[int, list[torch.Tensor]] = {}
    v_streams: dict[int, list[torch.Tensor]] = {}
    prev_seq: dict[int, int] = {}

    for block_table, seq_lens, q_lens in scenario:
        writes = [_writes_for(bt, s, q) for bt, s, q in zip(block_table, seq_lens, q_lens)]
        slot_mapping = [bb * G + pp for w in writes for bb, pp in w]
        cam = _FakeCAM(
            num_reqs=len(seq_lens),
            num_input_tokens=len(slot_mapping),
            block_table_tensor=torch.tensor(block_table, dtype=torch.int32, device=device),
            slot_mapping=torch.tensor(slot_mapping, dtype=torch.int64, device=device),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
            query_start_loc_cpu=torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int64),
        )
        md = builder.build(common_attn_metadata=cam)

        N = len(slot_mapping)
        q = torch.randn(N, 4, 128, device=device)
        k_new = torch.randn(N, 2, 128, device=device)
        v_new = torch.randn(N, 2, 128, device=device)

        # Append this step's tokens to each request's persistent stream.
        offset = 0
        for b, ql in enumerate(q_lens):
            if seq_lens[b] < prev_seq.get(b, 0):
                k_streams[b] = []
                v_streams[b] = []
            k_streams.setdefault(b, []).append(k_new[offset : offset + ql])
            v_streams.setdefault(b, []).append(v_new[offset : offset + ql])
            prev_seq[b] = seq_lens[b]
            offset += ql
        k_all = torch.cat([t for b in range(len(seq_lens)) for t in k_streams[b]])
        v_all = torch.cat([t for b in range(len(seq_lens)) for t in v_streams[b]])

        for impl, cache in zip(impls, caches):
            out = torch.empty(N, 4 * 128, device=device)
            impl.forward(None, q.reshape(N, -1), k_new.reshape(N, -1), v_new.reshape(N, -1), (cache,), md, out)

        ref = _ref_attention(k_all, v_all, q, q_lens, seq_lens, scale)
        got = out.reshape(N, 4, 128)
        cos = ((ref.flatten().double() @ got.flatten().double()) / (ref.norm() * got.norm())).item()
        cos_min = min(cos_min, cos)
    return cos_min


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="requires NPU")
class TestKVarNPipeline:
    def test_prefill_flush_and_decode_k4v2(self):
        # Block 2 completes during step 3 and is flushed at step 4's build.
        scenario = [
            ([[0, 1, 2]], [300], [300]),  # prefill: 2 full tiles + 44
            ([[0, 1, 2]], [301], [1]),  # decode
            ([[0, 1, 2]], [384], [83]),  # tail completes (128/128)
            ([[0, 1, 2, 3]], [385], [1]),  # block 2 now a record
        ]
        cos = _run("kvarn_k4v2_g128", scenario)
        # 2-bit V on iid gaussian has a ~0.90 quantization floor (Phase-0
        # measurement); pool-only steps inside the scenario are ~1.0.
        assert cos > 0.90, f"cos={cos}"

    def test_mixed_batch_records_and_sinks(self):
        # Req 0: sink block 0 (fp16) + blocks 1-2 flushed + tail block 3.
        # Req 1: second sink-only request; grows into block 5.
        scenario = [
            ([[0, 1, 2, 3], [4, 5, 0, 0]], [400, 128], [400, 128]),
            ([[0, 1, 2, 3], [4, 5, 0, 0]], [401, 129], [1, 1]),
            ([[0, 1, 2, 3], [4, 5, 0, 0]], [470, 198], [69, 69]),
        ]
        cos = _run("kvarn_k4v4_g128", scenario, seed=3)
        assert cos > 0.985, f"cos={cos}"

    def test_block_reuse_after_finish(self):
        # Request finishes; a new request reuses freed block ids. Stale
        # records/pool rows must never leak into the new request.
        scenario = [
            ([[0, 1, 2]], [256], [256]),
            ([[0, 1, 2]], [257], [1]),
            ([[5, 6]], [130], [130]),  # new request, fresh blocks
        ]
        cos = _run("kvarn_k4v2_g128", scenario, seed=5)
        assert cos > 0.90, f"cos={cos}"  # 2-bit V floor on iid gaussian

    def test_multi_fa_group_split(self):
        import os

        old = os.environ.get("KVARN_MAT_ROWS")
        os.environ["KVARN_MAT_ROWS"] = "200"  # < one request's 256 rows
        try:
            scenario = [
                ([[0, 1], [2, 3]], [256, 256], [256, 256]),
                ([[0, 1, 4], [2, 3, 5]], [257, 257], [1, 1]),
            ]
            cos = _run("kvarn_k4v2_g128", scenario, seed=7)
        finally:
            if old is None:
                os.environ.pop("KVARN_MAT_ROWS", None)
            else:
                os.environ["KVARN_MAT_ROWS"] = old
        assert cos > 0.90, f"cos={cos}"  # 2-bit V floor on iid gaussian

    def test_flush_writes_records(self):
        scenario = [
            ([[0, 1, 2]], [300], [300]),
            ([[0, 1, 2]], [383], [83]),
            ([[0, 1, 2]], [384], [1]),  # forward completes block 2
            ([[0, 1, 2, 3]], [385], [1]),  # this build flushes block 2
        ]
        builder, impls, caches, device = _make_backend("kvarn_k4v2_g128")
        for block_table, seq_lens, q_lens in scenario:
            writes = [_writes_for(bt, s, q) for bt, s, q in zip(block_table, seq_lens, q_lens)]
            slot_mapping = [bb * G + pp for w in writes for bb, pp in w]
            cam = _FakeCAM(
                num_reqs=1,
                num_input_tokens=len(slot_mapping),
                block_table_tensor=torch.tensor(block_table, dtype=torch.int32, device=device),
                slot_mapping=torch.tensor(slot_mapping, dtype=torch.int64, device=device),
                seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
                query_start_loc_cpu=torch.tensor([0, q_lens[0]], dtype=torch.int64),
            )
            md = builder.build(common_attn_metadata=cam)
            N = len(slot_mapping)
            q = torch.randn(N, 4 * 128, device=device)
            k = torch.randn(N, 2 * 128, device=device)
            v = torch.randn(N, 2 * 128, device=device)
            out = torch.empty(N, 4 * 128, device=device)
            impls[0].forward(None, q, k, v, (caches[0],), md, out)
        # Blocks 1 and 2 must hold packed records; sink block 0 must not.
        assert caches[0][1].any().item()
        assert caches[0][2].any().item()
        assert not caches[0][0].any().item()
