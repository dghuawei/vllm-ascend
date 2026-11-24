# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Masking-contract probe for aclnnSparseFlashAttention (sparse_mode=3).

The KVarN topk-remap path calls the stock sparse op with SYNTHETIC
arguments: per-request-offset workspace positions as ``topk_indices``, an
identity block table, and per-scheme key lengths. The C++ wrapper
(``kvarn_remapped_attention``) replicates this call verbatim, so the exact
masking semantics must be pinned empirically. This probe does that with
one-hot keys whose attention output directly reads out the attended
position set.

PINNED CONTRACT (2026-11-24, A2 / CANN 8.x):

- ``actual_seq_lengths_query`` is CUMULATIVE (query token boundaries,
  ``query_start_loc[1:]`` — a per-request form silently gives every
  request but the first an empty query range).
- Masking is by POSITION: selection j of request b is attended iff
  ``ti[b, j] >= 0 AND ti[b, j] < len[b]`` — NOT by selection index.
- ``-1`` selections are skipped natively (the verify scheme's per-row
  padding contract).
- ``len[b] == 0`` attends nothing and yields zeros (graph-padded requests).

Consequences, both encoded below:

- DECODE scheme: ti values are per-request OFFSET (``b*pad + j``), so the
  bound must be offset too: ``len[b] = b*pad + min(seq_b, topk)``. A plain
  ``min(seq, topk)`` bound masked every request but the first at
  concurrency >= 2 — a latent non-MTP bug (MTP serves only run the verify
  scheme and never noticed).
- VERIFY scheme: the constant ramp ``len[b] = (b+1)*rows*pad`` covers each
  request's whole region; per-row validity rides on the -1s.

Run: pytest -sv tests/ut/attention/kvarn/test_sparse_op_contract.py
"""

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401  (registers torch.ops._C_ascend)

import vllm_ascend  # noqa: F401

D_NOPE, D_ROPE, BS = 512, 64, 16  # head_dim must be 512 (MLA latent); BS = remap page


def _sparse_attn(query, q_rope, key, rope, ti, lens, bt, asq=None):
    """Call the op exactly as the remap path does.

    ``asq`` defaults to the cumulative query boundaries (1 token per
    request): [1], [1, 2], [1, 2, 3, 4] ... — matching the real path's
    ``query_start_loc[1:]`` convention.
    """
    if asq is None:
        asq = list(range(1, query.size(0) + 1))
    return torch.ops._C_ascend.npu_sparse_flash_attention(
        query=query,
        key=key,
        value=key,
        sparse_indices=ti,
        scale_value=1.0,
        block_table=bt,
        actual_seq_lengths_query=torch.tensor(asq, dtype=torch.int32, device=query.device),
        actual_seq_lengths_kv=torch.tensor(lens, dtype=torch.int32, device=query.device),
        query_rope=q_rope,
        key_rope=rope,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
    )[0].float()


def _onehot_key(positions, n_blocks, device, scale_fn=None):
    """Key at ws position p: nope = onehot(p % BS) * scale(p), zero rope.

    The output component at channel (p % BS) is nonzero iff p was attended,
    carrying scale(p) * softmax(p) — distinct scales keep aliasing
    positions (p and p + BS) distinguishable.
    """
    key = torch.zeros(n_blocks, BS, 1, D_NOPE, dtype=torch.bfloat16, device=device)
    for p in positions:
        key[p // BS, p % BS, 0, p % BS] = scale_fn(p) if scale_fn else (p + 1)
    rope = torch.zeros(n_blocks, BS, 1, D_ROPE, dtype=torch.bfloat16, device=device)
    return key, rope


def _attended(out_row):
    return {c for c in range(D_NOPE) if abs(out_row[c].item()) > 1e-4}


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="requires NPU")
class TestSparseOpMaskingContract:
    def test_len_masks_position_not_selection_index(self):
        """len=3 with selections at positions [5, 3, 9, 1]: only position 1
        (< 3) is attended — position masking, the core contract."""
        device = torch.device("npu")
        key, rope = _onehot_key([5, 3, 9, 1], 1, device)
        out = _sparse_attn(
            torch.ones(1, 1, D_NOPE, dtype=torch.bfloat16, device=device),
            torch.zeros(1, 1, D_ROPE, dtype=torch.bfloat16, device=device),
            key,
            rope,
            torch.tensor([[5, 3, 9, 1]], dtype=torch.int32, device=device).view(1, 1, -1),
            [3],
            torch.arange(1, dtype=torch.int32, device=device).view(1, -1),
        ).view(-1)
        assert _attended(out) == {1}, "len must bound the POSITION, not the selection index"

    def test_minus_one_selections_are_skipped(self):
        device = torch.device("npu")
        key, rope = _onehot_key([5, 7, 9, 1], 1, device)
        out = _sparse_attn(
            torch.ones(1, 1, D_NOPE, dtype=torch.bfloat16, device=device),
            torch.zeros(1, 1, D_ROPE, dtype=torch.bfloat16, device=device),
            key,
            rope,
            torch.tensor([[5, -1, 9, 1]], dtype=torch.int32, device=device).view(1, 1, -1),
            [16],
            torch.arange(1, dtype=torch.int32, device=device).view(1, -1),
        ).view(-1)
        assert _attended(out) == {5, 9, 1}, "-1 selections must be skipped natively"

    def test_zero_len_attends_nothing(self):
        device = torch.device("npu")
        key, rope = _onehot_key([5, 3], 1, device)
        out = _sparse_attn(
            torch.ones(1, 1, D_NOPE, dtype=torch.bfloat16, device=device),
            torch.zeros(1, 1, D_ROPE, dtype=torch.bfloat16, device=device),
            key,
            rope,
            torch.tensor([[5, 3]], dtype=torch.int32, device=device).view(1, 1, -1),
            [0],
            torch.arange(1, dtype=torch.int32, device=device).view(1, -1),
        ).view(-1)
        assert torch.all(out == 0), "len=0 (graph-padded requests) must yield zeros"

    def test_decode_scheme_offset_lens(self):
        """The FIXED decode scheme: 2 requests, ti offset by b*pad, lens
        offset by b*pad + min(seq, topk). Each request must attend exactly
        its own valid selections."""
        device = torch.device("npu")
        topk, pad = 4, 16
        # req0 selections at [0..3] (seq=3 -> first 3 valid), req1 at
        # [16..19] (seq=2 -> first 2 valid). Scales distinguish regions.
        key, rope = _onehot_key([0, 1, 2, 3, 16, 17, 18, 19], 2, device, scale_fn=lambda p: p + 1)
        ti = torch.tensor([[0, 1, 2, 3], [16, 17, 18, 19]], dtype=torch.int32, device=device).view(2, 1, topk)
        out = _sparse_attn(
            torch.ones(2, 1, D_NOPE, dtype=torch.bfloat16, device=device),
            torch.zeros(2, 1, D_ROPE, dtype=torch.bfloat16, device=device),
            key,
            rope,
            ti,
            [0 * pad + 3, 1 * pad + 2],
            torch.arange(2, dtype=torch.int32, device=device).view(1, -1).expand(2, -1).contiguous(),
        )
        # Channels alias mod BS; scales separate the regions: req0's valid
        # tokens carry values 1..3 at channels 0..2, req1's carry 17..18 at
        # channels 0..1.
        r0 = _attended(out[0, 0])
        r1 = _attended(out[1, 0])
        assert r0 == {0, 1, 2}, f"req0 must attend its 3 valid selections, got {r0}"
        assert r1 == {0, 1}, f"req1 must attend its 2 valid selections, got {r1}"
        assert out[1, 0, 0].item() > out[0, 0, 0].item(), "req1 must read its own (higher-scaled) region"

    def test_decode_scheme_plain_lens_break_concurrency(self):
        """Documents the latent bug the probe exposed: with a plain
        min(seq, topk) bound (no region offset), request 1's offset
        positions all exceed the bound and it attends NOTHING."""
        device = torch.device("npu")
        key, rope = _onehot_key([0, 1, 2, 3, 16, 17, 18, 19], 2, device, scale_fn=lambda p: p + 1)
        ti = torch.tensor([[0, 1, 2, 3], [16, 17, 18, 19]], dtype=torch.int32, device=device).view(2, 1, 4)
        out = _sparse_attn(
            torch.ones(2, 1, D_NOPE, dtype=torch.bfloat16, device=device),
            torch.zeros(2, 1, D_ROPE, dtype=torch.bfloat16, device=device),
            key,
            rope,
            ti,
            [3, 2],  # the old, unoffset bound
            torch.arange(2, dtype=torch.int32, device=device).view(1, -1).expand(2, -1).contiguous(),
        )
        assert _attended(out[1, 0]) == set(), "unoffset lens must mask request 1 entirely (the bug)"

    def test_verify_scheme_ramped_lens(self):
        """The MTP verify scheme: per-row regions ((b*R+g)*pad), constant
        ramp len[b] = (b+1)*rows*pad, per-row validity via -1s."""
        device = torch.device("npu")
        topk, pad, rows = 4, 16, 2  # 2 rows per request -> 2 requests in the probe
        # Request 0: row0 at [0..3] all valid, row1 at [16..19] with -1s
        # beyond its sequence (2 valid). Request 1: row0 at [32..35].
        positions = [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35]
        key, rope = _onehot_key(positions, 3, device, scale_fn=lambda p: p + 1)
        ti = torch.tensor(
            [
                [[0, 1, 2, 3], [16, 17, -1, -1]],  # request 0: rows 0,1
                [[32, 33, 34, 35], [-1, -1, -1, -1]],  # request 1: row 0
            ],
            dtype=torch.int32,
            device=device,
        ).view(2 * rows, 1, topk)
        lens = [(0 + 1) * rows * pad, (1 + 1) * rows * pad]
        out = _sparse_attn(
            torch.ones(2 * rows, 1, D_NOPE, dtype=torch.bfloat16, device=device),
            torch.zeros(2 * rows, 1, D_ROPE, dtype=torch.bfloat16, device=device),
            key,
            rope,
            ti,
            lens,
            torch.arange(3, dtype=torch.int32, device=device).view(1, -1).expand(2, -1).contiguous(),
            asq=[rows, 2 * rows],  # cumulative: 2 requests x `rows` query tokens
        )
        # Row (req0, g0): all 4 of [0..3]; row (req0, g1): only 16,17 (the
        # -1s skipped); row (req1, g0): all 4 of [32..35] (channels 0..3,
        # higher scales than req0's).
        assert _attended(out[0, 0]) == {0, 1, 2, 3}
        assert _attended(out[1, 0]) == {0, 1}, "verify -1s must mask the row's tail"
        assert _attended(out[2, 0]) == {0, 1, 2, 3}
        assert out[2, 0, 0].item() > out[0, 0, 0].item(), "req1 must read its own region"
