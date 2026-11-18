# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVarN MLA latent tile quantization (pure PyTorch).

Ported from github.com/huawei-csl/KVarN
(``vllm/v1/attention/backends/mla/triton_mla.py``: ``kvarn_mla_tile_layout``
and ``_kvarn_batched_flush``). One record per (block) covers ``group``
tokens of the shared MLA latent (``kv_lora_rank`` dims) plus the fp16 rope
part, which is never quantized:

| packed latent int4 (token-major) | scale[R] fp16 | zp[R] fp16 |
| s_row[G] fp16 | rope [G, ROPE] fp16 |

The latent is stored Hadamard-rotated; scale/zp are per-channel with the
per-channel Sinkhorn scale absorbed, s_row is the per-token Sinkhorn scale.
Nibbles are SIGNED int4 (q - 8) in interleaved channel order: byte i of
token t packs channel 2i (low nibble) and channel 2i+1 (high nibble), so a
native vconv_s42f16 unpack yields channels in memory order. The +8 offset
is absorbed into zp. Reconstruction:
``lat[t, c] = (qs4[t, c] * scale[c] + zp[c]) * s_row[t]`` (rotated frame).
"""

from __future__ import annotations

import math

import torch

from vllm_ascend.quantization.methods.kv_cache.kvarn.sinkhorn import (
    variance_normalize_batched,
)

# MLA presets: the tile must equal the KV-cache block size.
KVARN_MLA_PRESETS: dict[str, dict] = {
    "kvarn_mla_k4_g128": {"bits": 4, "group": 128},
    "kvarn_mla_k4_g64": {"bits": 4, "group": 64},
}
KVARN_MLA_CACHE_DTYPES = tuple(KVARN_MLA_PRESETS.keys())

_H_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def kvarn_hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix (self-inverse), fp16."""
    key = (n, str(device))
    if key not in _H_CACHE:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        assert h.shape == (n, n)
        _H_CACHE[key] = (h / math.sqrt(n)).to(device=device, dtype=torch.float16)
    return _H_CACHE[key]


def kvarn_mla_tile_layout(
    kv_lora_rank: int, rope_dim: int, group: int, bits: int
) -> tuple[int, int, int, int, int, int, int]:
    """Byte layout of one MLA tile record.

    Returns (NB, SC, ZP, SR, RP, REC, head_bytes):
      NB  packed latent bytes (G * R * bits / 8)
      SC  offset of scale[R] fp16
      ZP  offset of zp[R] fp16
      SR  offset of s_row[G] fp16
      RP  offset of the fp16 rope part
      REC total record bytes (= G * head_bytes)
    """
    nb = kv_lora_rank * group * bits // 8
    sc = nb
    zp = sc + kv_lora_rank * 2
    sr = zp + kv_lora_rank * 2
    rp = sr + group * 2
    rec = rp + group * rope_dim * 2
    assert bits == 4, (
        "MLA tile validates 4-bit only (2-bit fused key+value latents destroy "
        "attention; see KVARN_INT2_SUPPORT_DIFF.txt)"
    )
    assert rec % group == 0
    return nb, sc, zp, sr, rp, rec, rec // group


def kvarn_mla_config(cache_dtype: str) -> tuple[int, int]:
    """(bits, group) for an MLA preset string."""
    if cache_dtype not in KVARN_MLA_PRESETS:
        valid = ", ".join(KVARN_MLA_CACHE_DTYPES)
        raise ValueError(f"Unknown KVarN MLA cache dtype: {cache_dtype!r}. Valid: {valid}")
    p = KVARN_MLA_PRESETS[cache_dtype]
    return p["bits"], p["group"]


def kvarn_mla_flush(
    latent_tiles: torch.Tensor,
    rope_tiles: torch.Tensor,
    bits: int,
    sinkhorn_iters: int = 8,
) -> torch.Tensor:
    """Quantize rotated MLA tiles into packed records.

    Args:
        latent_tiles: ``[N, G, R]`` fp16 — ROTATED (Hadamard) latents.
        rope_tiles: ``[N, G, ROPE]`` — roped k_pe, stored verbatim as fp16.
        bits: latent bit-width (4).
        sinkhorn_iters: log-domain variance-normalization iterations.

    Returns:
        ``[N, REC]`` uint8 records (see ``kvarn_mla_tile_layout``).
    """
    N, G, R = latent_tiles.shape
    ROPE = rope_tiles.shape[-1]
    NB, SC, ZP, SR, RP, REC, _ = kvarn_mla_tile_layout(R, ROPE, G, bits)
    qmax = (1 << bits) - 1

    # [N, R, G] orientation: rows = channels, cols = tokens-in-tile.
    m = latent_tiles.transpose(1, 2).float().contiguous()
    balanced, s_col, s_row = variance_normalize_batched(m, iterations=sinkhorn_iters)
    # s_col [N,1,G] = per-token; s_row [N,R,1] = per-channel.

    lo = balanced.amin(2, keepdim=True)
    hi = balanced.amax(2, keepdim=True)
    scale = ((hi - lo) / qmax).clamp_min(1e-8)  # [N, R, 1]
    q = torch.clamp(torch.round((balanced - lo) / scale), 0, qmax).to(torch.uint8)

    scale_abs = (scale * s_row).squeeze(2).to(torch.float16)  # [N, R]
    # Signed-int4 storage (qs = q - 8): absorb the +8 into zp so the
    # dequant stays a single FMA per channel.
    zp_abs = ((lo + 8 * scale) * s_row).squeeze(2).to(torch.float16)  # [N, R]
    per_tok = s_col.squeeze(1).to(torch.float16)  # [N, G]

    # Token-major nibble pack, interleaved channel order: byte i of token
    # t holds channel 2i (low nibble) and channel 2i+1 (high nibble) —
    # the order a native int4->fp16 vconv unpack produces.
    # NOTE(NPU): the nibble pair is combined with contiguous arithmetic
    # (reshape to channel pairs + weighted sum), NOT strided 0::2/1::2
    # slices — the strided variant re-gathers per op and dominated the
    # flush cost (LeftShift alone measured 11 ms/call on [32,128,256]).
    # Identity: for x in [-8, 7], (x + 16) & 0xF == x & 0xF (two's
    # complement low nibble), so the +16/&0xF pair yields the stored
    # nibble without a data-dependent branch.
    qs = q.to(torch.int16) - 8  # [N, R, G] signed nibbles
    qt = ((qs.view(N, R // 2, 2, G) + 16) & 0xF).to(torch.int16)  # [N, R/2, 2, G]
    pair_w = torch.tensor((1, 16), dtype=torch.int16, device=latent_tiles.device).view(1, 1, 2, 1)
    packed = (qt * pair_w).sum(2)  # [N, R/2, G] int16, values in [0, 255]
    packed = packed.transpose(1, 2).contiguous().to(torch.uint8)  # [N, G, R/2]

    # Single contiguous cat (2.8x faster than strided column writes into a
    # preallocated record, bit-identical output).
    rec = torch.cat(
        [
            packed.reshape(N, NB),
            scale_abs.view(torch.uint8).reshape(N, R * 2),
            zp_abs.view(torch.uint8).reshape(N, R * 2),
            per_tok.view(torch.uint8).reshape(N, G * 2),
            rope_tiles.to(torch.float16).reshape(N, G * ROPE).view(torch.uint8),
        ],
        dim=1,
    )
    return rec


def kvarn_mla_dequant(
    records: torch.Tensor,
    kv_lora_rank: int,
    rope_dim: int,
    bits: int,
    group: int,
    out_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize packed MLA tile records.

    Args:
        records: ``[N, REC]`` uint8.
        kv_lora_rank: latent dimension R.
        rope_dim: qk_rope_head_dim.
        bits: latent bit-width (4).
        group: tile size.

    Returns:
        latent ``[N, G, R]`` (ROTATED frame) and rope ``[N, G, ROPE]``.
    """
    N, REC = records.shape
    NB, SC, ZP, SR, RP, REC_CHK, _ = kvarn_mla_tile_layout(kv_lora_rank, rope_dim, group, bits)
    assert REC_CHK == REC, f"record size {REC} != layout {REC_CHK}"
    G, R = group, kv_lora_rank

    packed = records[:, :NB].reshape(N, G, R // 2)
    lo = (packed & 0xF).to(torch.float16)
    hi = ((packed >> 4) & 0xF).to(torch.float16)
    # Signed-int4 nibbles: values >= 8 wrap to negative (q - 8 encoding).
    # fp16 intermediates: codes (-8..7) and the fp16 record scales are exact
    # in fp16, and this halves the dominant [N, G, R] memory traffic vs fp32
    # (this path is the per-layer materialize hot spot).
    # NOTE(NPU): the even/odd channel interleave is a contiguous
    # stack+reshape, NOT strided 0::2/1::2 scatters — the strided variant
    # re-gathers per op and dominated the materialize cost.
    lo = lo - 16 * (lo > 7).to(torch.float16)
    hi = hi - 16 * (hi > 7).to(torch.float16)
    q = torch.stack((lo, hi), dim=-1).reshape(N, G, R)

    scale = records[:, SC : SC + R * 2].view(torch.float16)  # [N, R]
    zp = records[:, ZP : ZP + R * 2].view(torch.float16)  # [N, R]
    s_row = records[:, SR : SR + G * 2].view(torch.float16)  # [N, G]

    latent = (q * scale.unsqueeze(1) + zp.unsqueeze(1)) * s_row.unsqueeze(-1)
    rope = records[:, RP : RP + G * rope_dim * 2].view(torch.float16).reshape(N, G, rope_dim)
    return latent.to(out_dtype), rope.to(out_dtype)
