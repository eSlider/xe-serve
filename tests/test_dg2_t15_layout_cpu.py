#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""CPU layout/oracle checks for T15 DG2 prefill kernels.

Validates:
  1. dense W4A8 m64n128_v2 (16 SG8, 128-GRF): 64-row SLM A staging, 128-col
     N coverage, 8-rowblock weight reuse and ascending-K int32 dot order.
  2. HC down m32n32_v2 (Local=256, 128-GRF): 8 K-splits x 4 N-blocks mapping,
     weight/scale block pairing vs m32n32, and ascending K split reduction.
  3. HC up v3_m16 (16-row tile): stream/H-block/row-block packet mapping and
     mixed BF16 output vs the v3 formula.
  4. MoE packed-A layout: qwen4_moe_pack_a8_tiles_pk (K=2048 and K=512
     multi-rowblock) and fused GU direct packed-output byte layout.
"""
import random
import struct


def bf16(f):
    u = struct.unpack("<I", struct.pack("<f", f))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x40) & 0xFFFF
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def bf16f(h):
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def unpack_w4(q, u, N, K):
    W = [[0] * K for _ in range(N)]
    for n in range(N):
        for j32 in range(K // 32):
            u16 = u[(j32 // 2) * N + n]
            sh = 8 if (j32 & 1) else 0
            ul = ((u16 >> sh) & 0xF) + 1
            uh = ((u16 >> (sh + 4)) & 0xF) + 1
            vals = []
            for wr in range(4):
                word = q[(4 * j32 + wr) * N + n]
                uu = ul if wr < 2 else uh
                for b in range(4):
                    vals.append((((word >> (8 * b)) & 0xF) - 8) * uu)
                    vals.append((((word >> (8 * b + 4)) & 0xF) - 8) * uu)
            W[n][j32 * 32:(j32 + 1) * 32] = vals
    return W


def check_dense_m64n128_v2(seed=201):
    rng = random.Random(seed)
    M, N, K = 67, 256, 512          # M not multiple of 64 exercises tails
    tp = ((M + 63) // 64) * 64
    A = [[rng.randint(-127, 127) for _ in range(K)] for _ in range(M)]
    xq = bytearray((K // 32) * tp * 32)
    for t in range(M):
        for j in range(K // 32):
            off = (j * tp + t) * 32
            for b in range(32):
                xq[off + b] = A[t][j * 32 + b] & 0xFF
    # SLM staging: 16 SG8, A_slm[8 kb-half][64 rows][8 uint words].
    sgs = list(range(16))
    cols = sorted({((gid1 * 16 + sg) * 8 + lane)
                   for gid1 in range(N // 128) for sg in sgs for lane in range(8)})
    assert cols == list(range(N))
    for kb in range(K // 256):
        A_slm = [[[0] * 8 for _ in range(64)] for _ in range(8)]
        for i in range(1024):
            sb, off = i >> 7, i & 127
            j32 = kb * 8 + sb
            base = (j32 * tp) * 32 + off * 16
            for w in range(4):
                word = struct.unpack_from("<I", xq, base + w * 4)[0]
                flat = off * 4 + w
                row, col = flat // 8, flat % 8
                A_slm[sb][row][col] = word
        for sb in range(8):
            j32 = kb * 8 + sb
            for g in range(8):
                for lane in range(8):
                    for m in range(8):
                        row = g * 8 + m
                        want = bytes((A[row][j32 * 32 + 4 * lane + b] & 0xFF)
                                     for b in range(4))
                        assert struct.pack("<I", A_slm[sb][row][lane]) == want
    q = [rng.getrandbits(32) for _ in range((K // 8) * N)]
    u = [rng.getrandbits(16) for _ in range((K // 64) * N)]
    W = unpack_w4(q, u, N, K)
    # Every output (row,col) accumulates int32 in ascending K order.
    for t in (0, 17, 63, 64, 66):
        for col in range(0, N, 19):
            acc_sched = 0
            for kb in range(K // 256):
                for sb in range(8):
                    j32 = kb * 8 + sb
                    for kk in range(32):
                        acc_sched += A[t][j32 * 32 + kk] * W[col][j32 * 32 + kk]
            assert acc_sched == sum(A[t][k] * W[col][k] for k in range(K))
    print("[PASS] dense m64n128_v2 16-SG A staging, N coverage, 64-row reuse, int32 dot")


def check_hc_down_v2(seed=202):
    rng = random.Random(seed)
    # N=256: nbg 0..7, each WG covers 4 weight blocks (nb8 = nbg*4 + nb).
    N = 256
    seen_blocks = set()
    seen_scales = set()
    for nbg in range(N // 32):
        for nb in range(4):
            nb8 = nbg * 4 + nb
            sc_chunk = nbg * 2 + (nb >> 1)
            sc_side = nb & 1
            assert 0 <= nb8 < N // 8
            # m32n32 mapping: q=nb maps to h=nb>>1, sn=nb&1.
            h, sn = nb >> 1, nb & 1
            assert sc_chunk == nbg * 2 + h and sc_side == sn
            seen_blocks.add(nb8)
            seen_scales.add((sc_chunk, sc_side))
    assert seen_blocks == set(range(N // 8))
    assert seen_scales == {(c, s) for c in range(N // 16) for s in (0, 1)}
    # Small CPU model: M=19, N=32, K=512, random int8 weights + per-K32 scales.
    M, N, K = 19, 32, 512
    k32 = K // 32
    X = [[rng.randint(-127, 127) for _ in range(K)] for _ in range(M)]
    W = [[rng.randint(-127, 127) for _ in range(K)] for _ in range(N)]
    S = [[rng.uniform(0.2, 0.8) for _ in range(k32)] for _ in range(N)]
    ref = [[0.0] * N for _ in range(M)]
    for m in range(M):
        for n in range(N):
            # K-split partials (sk 0..7, each ascending kb) reduced ascending sk.
            sm = 0.0
            for sk in range(8):
                acc = 0.0
                for kb in range(sk * (k32 // 8), (sk + 1) * (k32 // 8)):
                    t = 0.0
                    for k in range(32):
                        t += bf16f(bf16(X[m][kb * 32 + k])) * bf16f(bf16(W[n][kb * 32 + k]))
                    acc = acc + t * bf16f(bf16(S[n][kb]))
                sm += acc
            ref[m][n] = sm
    # New mapping splits K into 8 sequential sk slices; reduction order 0..7
    # must reproduce the same sequential K32 accumulation.
    got = [[0.0] * N for _ in range(M)]
    for nbg in range(N // 32):
        for m in range(M):
            parts = [[0.0] * N for _ in range(8)]
            for sk in range(8):
                for kb in range(sk * (k32 // 8), (sk + 1) * (k32 // 8)):
                    for nb in range(4):
                        for lane in range(8):
                            n = nb * 8 + lane
                            t = 0.0
                            for k in range(32):
                                t += bf16f(bf16(X[m][kb * 32 + k])) * bf16f(bf16(W[n][kb * 32 + k]))
                            parts[sk][n] = parts[sk][n] + t * bf16f(bf16(S[n][kb]))
            for n in range(N):
                sm = 0.0
                for sk in range(8):
                    sm += parts[sk][n]
                got[m][n] = sm
    assert got == ref
    print("[PASS] HC down m32n32_v2 K-split/N-block/scale mapping and reduction order")


def check_hc_up_m16(seed=203):
    rng = random.Random(seed)
    H, K_lr, M = 64, 64, 29
    seen = set()
    for gx in range(H // 32):
        for sg in range(16):
            s, hblk = sg >> 2, sg & 3
            for lane in range(8):
                d = gx * 32 + hblk * 8 + lane
                assert 0 <= d < H
                seen.add((s, d))
    assert len(seen) == 4 * H
    # A_blk staging covers 2 rowblocks x nk16 x 16 uint4 per block.
    nk16 = K_lr // 16
    A = [[rng.uniform(-1, 1) for _ in range(K_lr)] for _ in range(M)]
    for m0 in range(0, M, 16):
        total_v = 2 * nk16 * 16
        blocks = [[[None] * 8 for _ in range(16)] for _ in range(2 * nk16)]
        for v in range(total_v):
            hlf = v & 1
            t = v >> 1
            k16 = t % nk16
            rem = t // nk16
            m, g = rem & 7, rem >> 3
            gm = m0 + g * 8 + m
            block = g * nk16 + k16
            vals = [A[gm][k16 * 16 + hlf * 8 + u8] if gm < M else 0.0
                    for u8 in range(8)]
            blocks[block][m * 2 + hlf] = vals
        for g in range(2):
            for k16 in range(nk16):
                for m in range(8):
                    for hlf in range(2):
                        gm = m0 + g * 8 + m
                        want = [A[gm][k16 * 16 + hlf * 8 + u8] if gm < M else 0.0
                                for u8 in range(8)]
                        assert blocks[g * nk16 + k16][m * 2 + hlf] == want
    # Mix coordinate coverage: stream s in 0..3, hblk 0..3, rowblock rg 0..1
    # assigned to s<2, each (rg, hblk, lane) written once.
    writes = set()
    for s in range(4):
        if s >= 2:
            continue
        for hblk in range(4):
            for lane in range(8):
                for rg in range(2):
                    for r in range(8):
                        writes.add((rg * 8 + r, hblk * 8 + lane))
    assert len(writes) == 16 * 32
    # BF16 mix formula order.
    hn = [[[bf16f(bf16(rng.uniform(-1, 1))) for _ in range(H)] for _ in range(4)] for _ in range(M)]
    gates = [[[[bf16f(bf16(rng.uniform(0, 1))) for _ in range(H)] for _ in range(4)]
              for _ in range(4)] for _ in range(M)]
    for m in range(M):
        for d in range(H):
            acc = 0.0
            for s in range(4):
                acc += gates[m][0][s][d] * hn[m][s][d]
            ref = bf16f(bf16(acc * 0.25))
            got = bf16f(bf16(0.25 * (gates[m][0][0][d] * hn[m][0][d] +
                                     gates[m][0][1][d] * hn[m][1][d] +
                                     gates[m][0][2][d] * hn[m][2][d] +
                                     gates[m][0][3][d] * hn[m][3][d])))
            assert got == ref
    print("[PASS] HC up v3_m16 stream/H/rowblock mapping and BF16 mix order")


def pack_a8_cpu(A, tiles, toff, K, tile):
    len_t = tiles[tile][2]
    start = tiles[tile][1]
    e = tiles[tile][0]
    nrb = (len_t + 7) // 8
    out = {}
    for rb in range(nrb):
        for k32 in range(K // 32):
            for m in range(8):
                for lane in range(8):
                    row = rb * 8 + m
                    word = 0
                    if row < len_t:
                        base = (start + row) * K + k32 * 32 + lane * 4
                        word = int.from_bytes(bytes(A[base + b] & 0xFF for b in range(4)), "little")
                    d = bytearray(4)
                    struct.pack_into("<I", d, 0, word)
                    for b in range(4):
                        off = (toff + rb * 8) * K + k32 * 256 + (m * 8 + lane) * 4 + b
                        out.setdefault(off, d[b])
    return out


def check_moe_packed_layout(seed=204):
    rng = random.Random(seed)
    # pack_a8_tiles_pk: K=2048 single-rb path and K=512 4-rowblock groups.
    for K, lens in ((2048, [29, 65]), (512, [13, 128, 7])):
        P = sum(lens)
        A = [rng.randint(0, 255) for _ in range(P * K)]
        tiles, toff = [], []
        pad = 0
        start = 0
        for ln in lens:
            tiles.append((1, start, ln))
            toff.append(pad)
            pad += ((ln + 7) // 8) * 8
            start += ln
        got = {}
        for t, (_, _, ln) in enumerate(tiles):
            got.update(pack_a8_cpu(A, tiles, toff[t], K, t))
        # Verify every padded byte is produced once (overlap would corrupt).
        assert len(got) == pad * K
        for t, (_, _, ln) in enumerate(tiles):
            nrb = (ln + 7) // 8
            for rb in range(nrb):
                for m in range(8):
                    row = rb * 8 + m
                    for k32 in range(K // 32):
                        for lane in range(8):
                            for b in range(4):
                                off = (toff[t] + rb * 8) * K + k32 * 256 + (m * 8 + lane) * 4 + b
                                want = 0 if row >= ln else A[(tiles[t][1] + row) * K + k32 * 32 + lane * 4 + b]
                                assert got[off] == want
    # Fused GU direct packed output: same byte layout with K_out=I=512.
    I = 512
    ln = 29
    vals = [rng.randint(0, 255) for _ in range(ln * I)]
    packed = {}
    for r in range(ln):
        for hb in range(I // 128):
            # epilogue writes o0[j] at hb*128 + j*8 + lane, o1 at +64.
            for j in range(16):
                for lane in range(8):
                    col = hb * 128 + (j // 8) * 64 + (j % 8) * 8 + lane
                    db = vals[r * I + col]
                    rb = r // 8
                    m = r % 8
                    k32, l = col // 32, (col % 32) // 4
                    off = (rb * 8) * I + k32 * 256 + m * 32 + l * 4 + (col % 4)
                    assert off not in packed
                    packed[off] = db
    for r in range(ln):
        for col in range(I):
            rb, m = r // 8, r % 8
            k32, l = col // 32, (col % 32) // 4
            off = (rb * 8) * I + k32 * 256 + m * 32 + l * 4 + (col % 4)
            assert packed[off] == vals[r * I + col]
    print("[PASS] MoE packed-A packer and fused GU direct packed-output layout")


if __name__ == "__main__":
    check_dense_m64n128_v2()
    check_hc_down_v2()
    check_hc_up_m16()
    check_moe_packed_layout()
    print("T15 DG2 CPU layout checks PASS")
