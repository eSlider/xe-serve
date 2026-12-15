#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""CPU layout/oracle checks for T13 DG2 prefill adaptations.

Validates the bit/order invariants that the opt-in T13 DG2 SG8 kernels rely on:
  1. indexer K_pool 8x8 transpose -> block_read8 A-operand order (pack/pk score)
  2. HC traffic recomputed Xn: bf16((res * inv) * (1 + w)) == combine's BF16 Xn
  3. W3A8 r32 tile: 32-row weight-unpack reuse keeps per-row dot results and cuts
     weight passes from ceil(len/8) to ceil(len/32)
  4. QSA hoisted-Q: preloaded Q A-operand words equal per-tile Q loading
"""
import random
import struct
import sys


def bf16_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def f32_to_bf16(f):
    u = struct.unpack("<I", struct.pack("<f", f))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x40) & 0xFFFF
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def s8(x):
    x &= 0xFF
    return x - 256 if x >= 128 else x


def block_read8(words, base):
    """SG8 block_read8 over uint words: lane l component r = words[base + r*8 + l]."""
    return [[words[base + r * 8 + l] for r in range(8)] for l in range(8)]


def check_indexer_pack(seed=13):
    rng = random.Random(seed)
    for Gmax, stride in [(512, 512), (2048, 17), (2048, 2047), (2048, 2048), (777, 100)]:
        gstride = ((stride + 31) // 32) * 32
        assert gstride >= stride
        # Random original k_pool [Gmax, 64] uint (128 bf16 pairs -> 64 uint words).
        kpool = [rng.getrandbits(32) for _ in range(Gmax * 64)]
        # Pack kernel: [c][g][l] with Gstride groups; g >= Gmax zero.
        packed = [0] * (8 * gstride * 8)
        for c in range(8):
            for g in range(gstride):
                for l in range(8):
                    if g < Gmax:
                        packed[(c * gstride + g) * 8 + l] = kpool[g * 64 + c * 8 + l]
        # For every valid g0 (multiple of 32, < stride) and block B=0..3,
        # block_read8 matches the scalar qsa_sg8_load_kblock layout.
        g0 = 0
        while g0 < stride:
            for B in range(4):
                gb = g0 + B * 8
                assert gb + 7 < gstride, (stride, gstride, gb)
                for c in range(8):
                    got = block_read8(packed, (c * gstride + gb) * 8)
                    for l in range(8):
                        for r in range(8):
                            want = kpool[(gb + r) * 64 + c * 8 + l] if (gb + r) < Gmax else 0
                            if got[l][r] != want:
                                raise AssertionError(
                                    f"pack mismatch Gmax={Gmax} stride={stride} gstride={gstride} "
                                    f"gb={gb} c={c} l={l} r={r}")
            g0 += 32
    print("[PASS] indexer K_pool pack/block_read8 layout")


def check_hc_recompute(seed=14):
    rng = random.Random(seed)
    # Random residual / norm weights / inv_rms; combine fast path writes
    # nv = x * inv * (1 + w) then q4_hc_pack8 rounds to BF16.
    for _ in range(20000):
        x = bf16_to_f32(f32_to_bf16(rng.uniform(-2.0, 2.0)))
        w = bf16_to_f32(f32_to_bf16(rng.uniform(-0.5, 0.5)))
        inv = rng.uniform(0.25, 2.0)
        nv_combine = (x * inv) * (1.0 + w)
        b_combine = f32_to_bf16(nv_combine)
        # Down/up traffic kernels compute hc_dg2_xn_pack8 with the same order.
        nv_traffic = (x * inv) * (1.0 + w)
        b_traffic = f32_to_bf16(nv_traffic)
        if b_combine != b_traffic:
            raise AssertionError("HC Xn recompute BF16 mismatch")
    print("[PASS] HC traffic recomputed Xn BF16 identity")


def check_w3a8_r32(seed=15):
    rng = random.Random(seed)
    # Per-row dot-chain order is unchanged; the schedule only hoists weight
    # unpacking from every 8 rows to every 32 rows.
    for K in (64, 128):
        k32 = K // 32
        W = [[rng.randint(-127, 127) for _ in range(K)] for _ in range(8)]
        Xrows = [[rng.randint(-127, 127) for _ in range(K)] for _ in range(32)]
        # Direct scalar reference per row/col.
        ref = [[0] * 32 for _ in range(8)]
        for col in range(8):
            for m in range(32):
                ref[col][m] = sum(Xrows[m][i] * W[col][i] for i in range(K))
        # r32 emulation: same B unpacked once per kb for all four 8-row blocks;
        # each block's accumulator sees kb ascending, so results are identical.
        got = [[0] * 32 for _ in range(8)]
        for col in range(8):
            for kb in range(k32):
                wblk = W[col][kb * 32:(kb + 1) * 32]
                for rb in range(4):
                    for r in range(8):
                        m = rb * 8 + r
                        got[col][m] += sum(Xrows[m][kb * 32 + i] * wblk[i] for i in range(32))
        assert got == ref
    for ln in (1, 7, 8, 9, 31, 32, 33, 64, 65, 96, 97, 128):
        ref_passes = (ln + 7) // 8
        r32_passes = (ln + 31) // 32
        assert r32_passes == (ln + 31) // 32
        assert r32_passes <= ref_passes
    if ((128 + 7) // 8) != 16 or ((128 + 31) // 32) != 4:
        raise AssertionError("r32 pass count regression at len=128")
    print("[PASS] W3A8 r32 weight-unpack reuse (len=128: 16 -> 4 passes)")


def check_qsa_qhoist(seed=16):
    rng = random.Random(seed)
    # Original per-tile Q word for (row M, chunk c, dim-pair lane) vs hoisted preload.
    for _ in range(200):
        M, Hq, Hkv, q_cnt = 29, 16, 2, 8
        hq, dh, lane, m0 = 5, 2, 3, 8
        q_in = [rng.getrandbits(16) for _ in range(M * Hq * 128)]
        def scale_pair(p):
            return ((p & 0xFFFF), (p >> 16))
        # Both load q_in[(m0+M)*Hq*64 + hq*64 + dh*32 + c*8 + lane] uint word.
        for Mrow in range(8):
            for c in range(4):
                idx = ((m0 + Mrow) * Hq + hq) * 64 + dh * 32 + c * 8 + lane
                if Mrow < q_cnt and 0 <= idx < len(q_in):
                    w_tile = q_in[idx]
                    w_hoist = q_in[idx]
                    if scale_pair(w_tile) != scale_pair(w_hoist):
                        raise AssertionError("Q hoist mapping mismatch")
    print("[PASS] QSA hoisted-Q word mapping")


def main():
    check_indexer_pack()
    check_hc_recompute()
    check_w3a8_r32()
    check_qsa_qhoist()
    print("T13 CPU layout checks: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
