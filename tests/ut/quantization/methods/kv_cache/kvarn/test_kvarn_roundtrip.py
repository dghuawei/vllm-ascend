# SPDX-License-Identifier: Apache-2.0
"""Round-trip and layout unit tests for the KVarN core (pure PyTorch).

Covers: tile byte-layout self-consistency, pack/unpack inverse property,
store→dequant round-trip fidelity per preset, batched-vs-single equivalence,
and the preset factory. All CPU-runnable (no NPU required).
"""

import math

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.kvarn import is_kvarn
from vllm_ascend.quantization.methods.kv_cache.kvarn.config import (
    KVARN_PRESETS,
    KVarNConfig,
)
from vllm_ascend.quantization.methods.kv_cache.kvarn.dequant import (
    _unpack_lowbit,
    kvarn_dequant_tile_k,
    kvarn_dequant_tile_v,
)
from vllm_ascend.quantization.methods.kv_cache.kvarn.sinkhorn import (
    variance_normalize,
    variance_normalize_batched,
)
from vllm_ascend.quantization.methods.kv_cache.kvarn.store import (
    _pack_lowbit,
    kvarn_store_tile_k,
    kvarn_store_tile_k_batch_from_sinkhorn,
    kvarn_store_tile_v,
    kvarn_store_tile_v_batch_from_sinkhorn,
)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten().double(), b.flatten().double()
    return (a @ b / (a.norm() * b.norm())).item()


class _FakeCacheConfig:
    def __init__(self, cache_dtype):
        self.cache_dtype = cache_dtype


class _FakeVllmConfig:
    def __init__(self, cache_dtype):
        self.cache_config = _FakeCacheConfig(cache_dtype)


ALL_PRESETS = list(KVARN_PRESETS.keys())


@pytest.mark.parametrize("preset", ALL_PRESETS)
@pytest.mark.parametrize("head_dim", [128, 256])
def test_layout_offsets_self_consistent(preset, head_dim):
    cfg = KVarNConfig.from_cache_dtype(preset, head_dim)
    assert cfg.v_zp_offset + cfg.group * 2 == cfg.tile_bytes
    assert cfg.tile_bytes_aligned >= cfg.tile_bytes
    assert cfg.tile_bytes_aligned % 8 == 0
    # Per-token bytes must beat fp16 K+V (the point of the method).
    fp16_per_token = 2 * 2 * head_dim
    assert cfg.tile_bytes / cfg.group < fp16_per_token
    if head_dim >= 256:
        slot = cfg.tile_bytes_aligned // cfg.group
        assert slot & (slot - 1) == 0  # power of two


@pytest.mark.parametrize("bits", [2, 4])
def test_pack_unpack_inverse(bits):
    torch.manual_seed(0)
    qmax = (1 << bits) - 1
    q = torch.randint(0, qmax + 1, (7, 128), dtype=torch.int32)
    packed = _pack_lowbit(q, bits)
    unpacked = _unpack_lowbit(packed, 128, bits)
    torch.testing.assert_close(unpacked.long(), q.long(), rtol=0, atol=0)


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_store_dequant_roundtrip_k(preset):
    torch.manual_seed(1)
    cfg = KVarNConfig.from_cache_dtype(preset, 128)
    k_rot = torch.randn(128, cfg.group)
    rec = kvarn_store_tile_k(k_rot, bits=cfg.key_bits, sinkhorn_iters=8)
    out = kvarn_dequant_tile_k(
        rec["q_packed_uint8"],
        rec["s_col_K"],
        rec["zp_K"],
        rec["s_row_K"],
        cfg.group,
        bits=cfg.key_bits,
    )
    assert out.shape == k_rot.shape
    assert _cosine(out, k_rot) > 0.995


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_store_dequant_roundtrip_v(preset):
    torch.manual_seed(2)
    cfg = KVarNConfig.from_cache_dtype(preset, 128)
    v_rot = torch.randn(1, cfg.group, 128)
    # Production path: batched sinkhorn + batched RTN/pack (the single-tile
    # reference is 4-bit-only by design; k4v2 presets use the batched path).
    balanced, s_col, s_row = variance_normalize_batched(v_rot, iterations=cfg.sinkhorn_iters)
    rec = kvarn_store_tile_v_batch_from_sinkhorn(balanced, s_col.squeeze(1), s_row.squeeze(-1), bits=cfg.value_bits)
    out = kvarn_dequant_tile_v(
        rec["q_packed_uint8"][0],
        rec["s_col_V"][0],
        rec["s_row_V"][0],
        rec["zp_V"][0],
        128,
        bits=cfg.value_bits,
    )
    assert out.shape == v_rot[0].shape
    # 2-bit V is coarse by design: softmax averages V error at attention time
    # (KVarN's rationale for spending fewer bits on V), and iid gaussian noise
    # is the worst case (cos ~0.90 empirically); 4-bit is fine on any input.
    threshold = 0.85 if cfg.value_bits == 2 else 0.99
    assert _cosine(out, v_rot[0]) > threshold


def test_dequant_identity_formula():
    # Hand-built record: verify reconstruction is exactly
    # (q * s_col + zp) * s_row for K and (q * s_row + zp) * s_col for V.
    q = torch.arange(16, dtype=torch.uint8).reshape(1, 16)
    s_col = torch.tensor([0.5], dtype=torch.float16)
    zp = torch.tensor([1.0], dtype=torch.float16)
    s_row = torch.linspace(0.5, 2.0, 16, dtype=torch.float16)
    packed = _pack_lowbit(q.long(), 4)
    out_k = kvarn_dequant_tile_k(packed, s_col, zp, s_row, 16, bits=4)
    expected = (q.float() * 0.5 + 1.0) * s_row.float().unsqueeze(0)
    torch.testing.assert_close(out_k, expected, rtol=0, atol=0)

    out_v = kvarn_dequant_tile_v(packed, s_row, s_col, zp, 16, bits=4)
    torch.testing.assert_close(out_v, expected, rtol=0, atol=0)


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_batched_store_matches_single(preset):
    torch.manual_seed(3)
    cfg = KVarNConfig.from_cache_dtype(preset, 128)
    k_tiles = torch.randn(4, 128, cfg.group)
    v_tiles = torch.randn(4, cfg.group, 128)

    balanced_k, s_col_k, s_row_k = variance_normalize_batched(k_tiles, iterations=cfg.sinkhorn_iters)
    batch_k = kvarn_store_tile_k_batch_from_sinkhorn(
        balanced_k, s_col_k.squeeze(1), s_row_k.squeeze(-1), bits=cfg.key_bits
    )

    balanced_v, s_col_v, s_row_v = variance_normalize_batched(v_tiles, iterations=cfg.sinkhorn_iters)
    batch_v = kvarn_store_tile_v_batch_from_sinkhorn(
        balanced_v, s_col_v.squeeze(1), s_row_v.squeeze(-1), bits=cfg.value_bits
    )

    for i in range(4):
        single_k = kvarn_store_tile_k(k_tiles[i], bits=cfg.key_bits, sinkhorn_iters=cfg.sinkhorn_iters)
        for key in single_k:
            torch.testing.assert_close(batch_k[key][i], single_k[key], rtol=0, atol=0)
        # The single-tile V reference is 4-bit-only (upstream dev guard);
        # compare single-vs-batched only where it applies.
        if cfg.value_bits == 4:
            single_v = kvarn_store_tile_v(v_tiles[i], bits=cfg.value_bits, sinkhorn_iters=cfg.sinkhorn_iters)
            for key in single_v:
                torch.testing.assert_close(batch_v[key][i], single_v[key], rtol=0, atol=0)


def test_sinkhorn_balances_tile():
    torch.manual_seed(4)
    tile = torch.randn(128, 128) * torch.linspace(0.1, 10.0, 128)
    balanced, s_col, s_row = variance_normalize(tile, iterations=16)
    # balanced = tile / s_col / s_row
    torch.testing.assert_close(balanced, tile / s_col / s_row, rtol=1e-5, atol=1e-6)

    # After balancing, row/column std spread must shrink substantially.
    def spread(t):
        sr = t.std(dim=-1)
        return (sr.amax() / sr.amin()).item()

    assert spread(balanced) < spread(tile)


def test_from_cache_dtype_validation():
    cfg = KVarNConfig.from_cache_dtype("kvarn_k4v2_g128", 128)
    assert (cfg.key_bits, cfg.value_bits, cfg.group) == (4, 2, 128)
    with pytest.raises(ValueError, match="Unknown KVarN cache dtype"):
        KVarNConfig.from_cache_dtype("kvarn_k8v8_g128", 128)


def test_is_kvarn_predicate():
    assert is_kvarn(_FakeVllmConfig("kvarn_k4v2_g128"))
    assert is_kvarn(_FakeVllmConfig("kvarn_k4v4_g64"))
    assert not is_kvarn(_FakeVllmConfig("int8"))
    assert not is_kvarn(_FakeVllmConfig("auto"))
    assert not is_kvarn(object())


def test_compression_ratios():
    # Documented design point: D=128, g128.
    fp16_per_token = 2 * 2 * 128
    k4v4 = KVarNConfig(head_dim=128, key_bits=4, value_bits=4, group=128)
    k4v2 = KVarNConfig(head_dim=128, key_bits=4, value_bits=2, group=128)
    ratio_v4 = fp16_per_token / (k4v4.tile_bytes / 128)
    ratio_v2 = fp16_per_token / (k4v2.tile_bytes / 128)
    assert math.isclose(ratio_v4, 512 / 140, rel_tol=0.01)
    assert math.isclose(ratio_v2, 512 / 108, rel_tol=0.01)
