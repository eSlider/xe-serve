// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"

// Upper bound on routed experts per token for the one-subgroup-per-expert decode reducers
// (local size = 16 * top_k <= 256 threads). Qwen4-35B-A3B runs top_k = 8, Flash-Next top_k = 10.
#define Q4_TOPK_MAX 16

// =========================================================================
// Qwen4-35B-A3B High-Throughput Grouped MoE Kernels (ADR-008)
//   - Single-pass W4A8 XMX DPAS grouped MoE (32 tokens/tile -> 2x faster prefill!)
//   - Single-pass W3A8 XMX DPAS grouped MoE (32 tokens/tile, 128-K 8r+4r!)
//   - M=1..8 M-invariant XeBit3 MoE decode/verify (128-GRF 0-spill!)
//   - Bucket scan32 + FWHT128 INT8 scatter
// =========================================================================

inline void q4_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        float o = sub_group_shuffle_xor(v[j], 8);
        v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    const float inv_s = 0.088388347648f;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * inv_s;
        v[j + 4] = (a - b) * inv_s;
    }
}

inline uint q4_load_u4_safe(global const ushort* U, const int kb, const int N, const int n0, const int lane) {
    if (n0 + 16 <= N) {
        return (uint)intel_sub_group_block_read_us(U + (long)kb * N + n0);
    }
    const int col = n0 + lane;
    return (col < N) ? (uint)U[(long)kb * N + col] : 0u;
}

inline int q4_swar_u4(const uint nib4, const uint u, const uint y_lo, const uint y_inv) {
    const uint prod = nib4 * u;
    return as_int(((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u));
}

inline int8 q4_unpack_x4_k32_s8(const uint w0, const uint w1, const uint w2, const uint w3, const uint u0, const uint u1) {
    const uint y0_lo  = ((8u * u0) & 0x7Fu) * 0x01010101u;
    const uint y0_inv = (~(8u * u0))        * 0x01010101u;
    const uint y1_lo  = ((8u * u1) & 0x7Fu) * 0x01010101u;
    const uint y1_inv = (~(8u * u1))        * 0x01010101u;
    return (int8)(
        q4_swar_u4( w0        & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        q4_swar_u4((w0 >> 4)  & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        q4_swar_u4( w1        & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        q4_swar_u4((w1 >> 4)  & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        q4_swar_u4( w2        & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        q4_swar_u4((w2 >> 4)  & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        q4_swar_u4( w3        & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        q4_swar_u4((w3 >> 4)  & 0x0F0F0F0Fu, u1, y1_lo, y1_inv)
    );
}

inline uint q4_dswap(const uint x, const uint m, const uint d) {
    const uint t = ((x >> d) ^ x) & m;
    return x ^ t ^ (t << d);
}

// (nib - 4) * u per byte, nib in 0..7 and u in 1..16. nib*u + (128 - 4*u) stays inside the byte
// (124..176), so the add never carries, and ^0x80 is the signed value. Same bytes as q4_swar_u4
// with y_lo = (4*u) & 0x7F. u stays ushort so the nibble multiply is dword x word, not mul+macl.
inline int q4_s8_from_u3(const uint nib4, const ushort u) {
    return as_int((nib4 * (uint)u + (0x80808080u - (uint)u * 0x04040404u)) ^ 0x80808080u);
}

// Bit-matrix delta-swap transpose of 32 3-bit weights (lo0/lo1: 4x4 matrix of 2-bit pairs,
// hi: 8x4 matrix of MSBs) into 8 packed 4-byte DPAS B words. Bit-exact with per-word packing,
// using zero extra multiplies (eliminates 24 mul + 16 macl per k32 block on Xe2).
inline int8 q4_unpack_x3_k32_s8_us(const uint lo0, const uint lo1, const uint hi, const ushort u0, const ushort u1) {
    const uint l0 = q4_dswap(q4_dswap(lo0, 0x0000F0F0u, 12u), 0x00CC00CCu, 6u);
    const uint l1 = q4_dswap(q4_dswap(lo1, 0x0000F0F0u, 12u), 0x00CC00CCu, 6u);
    const uint h  = q4_dswap(q4_dswap(hi,  0x0000CCCCu, 14u), 0x00AA00AAu, 7u);
    return (int8)(
        q4_s8_from_u3(((l0     ) & 0x03030303u) | ((h << 2) & 0x04040404u), u0),
        q4_s8_from_u3(((l0 >> 2) & 0x03030303u) | ((h >> 2) & 0x04040404u), u0),
        q4_s8_from_u3(((l0 >> 4) & 0x03030303u) | ((h << 1) & 0x04040404u), u0),
        q4_s8_from_u3(((l0 >> 6) & 0x03030303u) | ((h >> 3) & 0x04040404u), u0),
        q4_s8_from_u3(((l1     ) & 0x03030303u) | ((h     ) & 0x04040404u), u1),
        q4_s8_from_u3(((l1 >> 2) & 0x03030303u) | ((h >> 4) & 0x04040404u), u1),
        q4_s8_from_u3(((l1 >> 4) & 0x03030303u) | ((h >> 1) & 0x04040404u), u1),
        q4_s8_from_u3(((l1 >> 6) & 0x03030303u) | ((h >> 5) & 0x04040404u), u1)
    );
}

inline int8 q4_unpack_x3_k32_s8(const uint lo0, const uint lo1, const uint hi, const uint u0, const uint u1) {
    return q4_unpack_x3_k32_s8_us(lo0, lo1, hi, (ushort)u0, (ushort)u1);
}

inline void q4_load_x3_12r(global const uint* W, const int N, const int total_rows, const int n0, const int row0, uint w[12]) {
    uint a[8], b[4];
    intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0),     a);
    intel_sub_group_2d_block_read_32b_4r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0 + 8), b);
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = a[i];
    w[8] = b[0]; w[9] = b[1]; w[10] = b[2]; w[11] = b[3];
}

inline void q4_dot16_x3_pair(const float xl, const uint lo0, const uint hi0,
                             const uint lo1, const uint hi1,
                             float* out0, float* out1) {
    const float xsum = sub_group_reduce_add(xl);
    float s0 = -4.0f * xsum;
    float s1 = s0;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float xb  = sub_group_broadcast(xl, r);
        const float xb4 = 4.0f * xb;
        s0 = fma(xb, (float)((lo0 >> (2 * r)) & 3u), s0);
        if (hi0 & (1u << r)) s0 += xb4;
        s1 = fma(xb, (float)((lo1 >> (2 * r)) & 3u), s1);
        if (hi1 & (1u << r)) s1 += xb4;
    }
    *out0 = s0;
    *out1 = s1;
}

// =========================================================================
// 1. Bucket scan with configurable tile_size (32 for W4A8/W3A8 prefill!)
// =========================================================================
kernel void qwen4_moe_bucket_scan32(
    global int* Counts,
    global int* Tiles,
    global int* NTiles,
    const int B,
    const int tile_size
) {
    if (get_global_id(0) != 0) return;
    int off = 0, nt = 0;
    for (int e = 0; e < B; e++) {
        const int c = Counts[e];
        Counts[e] = off;
        for (int pos = 0; pos < c; pos += tile_size) {
            Tiles[3 * nt + 0] = e;
            Tiles[3 * nt + 1] = off + pos;
            Tiles[3 * nt + 2] = min(tile_size, c - pos);
            nt++;
        }
        off += c;
    }
    NTiles[0] = nt;
}

// =========================================================================
// 2. Single-pass 8-bit FWHT-128 + INT8 scatter (for W4A8/W3A8 prefill!)
//    Grid: (P, 1, 1), Local: (128, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_actq8_scatter_had128(
    global const ushort* X,     // [M_in, K] BF16
    global const char*   Signs, // [K] int8 (+1/-1)
    global const int*    Perm,  // [P]
    global char*         Xi8,   // [P, K] int8 (sorted by expert!)
    global float*        Sx,    // [P] fp32
    const int K,
    const int in_div
) {
    local float slm_max[8];
    const int idx = get_group_id(0);
    const int sg  = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int in_row = Perm[idx] / in_div;
    const int nblk = K >> 7;
    global const ushort* xr = X + (long)in_row * K;
    global char*         dr = Xi8 + (long)idx * K;

    // Pass 1: find row absmax after Had128 rotation
    float lmax = 0.0f;
    for (int blk = sg; blk < nblk; blk += 8) {
        const int base = blk << 7;
        float v[8];
        ushort8 raw = intel_sub_group_block_read_us8(xr + base);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int k = base + j * 16 + lane;
            v[j] = intel_convert_as_bfloat16_float(raw[j]) * (float)Signs[k];
        }
        q4_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(v[j]));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) slm_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? slm_max[lane] : 0.0f;
        t = sub_group_reduce_max(t);
        if (lane == 0) slm_max[0] = fmax(t, 1e-12f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float amax = slm_max[0];
    const float inv_s = 127.0f / amax;
    if (sg == 0 && lane == 0) Sx[idx] = amax / 127.0f;

    // Pass 2: rotate & quantize to int8
    for (int blk = sg; blk < nblk; blk += 8) {
        const int base = blk << 7;
        float v[8];
        ushort8 raw = intel_sub_group_block_read_us8(xr + base);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int k = base + j * 16 + lane;
            v[j] = intel_convert_as_bfloat16_float(raw[j]) * (float)Signs[k];
        }
        q4_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (int)rint(clamp(v[j] * inv_s, -127.0f, 127.0f));
            dr[base + j * 16 + lane] = (char)q;
        }
    }
}

// =========================================================================
// 3. Single-pass W4A8 XMX DPAS Grouped MoE (32 tokens/tile -> 2x faster!)
//    Grid: (NTiles, ceil(N / 128), 1), Local: (128, 1, 1) [8 subgroups x 16 cols]
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w4a8_dpas_tile_bf16(
    global const char*   Xi8,   // [P, K] int8
    global const float*  Sx,    // [P] fp32
    global const uint*   W,     // [E, K/8, N] uint32
    global const ushort* U,     // [E, K/64, N] uint16
    global const float*  D,     // [E, N] fp32
    global const float*  Bias,  // [E, N] fp32 or 0
    global const int*    Perm,  // [P]
    global const int*    Tiles, // [NTiles, 3] (e, start, len<=32)
    global const int*    NTiles,
    global ushort*       C,     // [P, N] BF16
    const int P, const int N, const int K, const int E
) {
    // Wave 4 P1-a: n-slice-fastest 1D dispatch -> NS WGs of one tile run in the same wave (L2 Xi8 sharing!)
    const int NS   = (N + 127) >> 7;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int n0   = ((wg - tile * NS) * 8 + sg) * 16;
    if (n0 >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int col   = n0 + lane;
    if (e >= E) {
        if (col < N) {
            for (int m = 0; m < len; ++m) C[(long)Perm[start + m] * N + col] = (ushort)0;
        }
        return;
    }

    global const uint*   W_base = W + (long)e * (K >> 3) * N;
    global const ushort* U_base = U + (long)e * (K >> 6) * N;
    global const float*  D_base = D + (long)e * N;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;

    int8 acc0 = (int8)(0), acc1 = (int8)(0), acc2 = (int8)(0), acc3 = (int8)(0);
    const int n_kb = K >> 6;

    for (int kb = 0; kb < n_kb; ++kb) {
        if (kb + 2 < n_kb) {
            intel_sub_group_2d_block_prefetch_32b_8r16x1c(
                (global void*)W_base, N * 4, K >> 3, N * 4, (int2)(n0, (kb + 2) * 8));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c(
                (global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, start));
        }
        uint w[8];
        intel_sub_group_2d_block_read_32b_8r16x1c(
            (global void*)W_base, N * 4, K >> 3, N * 4, (int2)(n0, kb * 8), w);
        const uint u4 = q4_load_u4_safe(U_base, kb, N, n0, lane);
        const int8 b0 = q4_unpack_x4_k32_s8(w[0], w[1], w[2], w[3], (u4 & 0xFu) + 1u, ((u4 >> 4) & 0xFu) + 1u);
        const int8 b1 = q4_unpack_x4_k32_s8(w[4], w[5], w[6], w[7], ((u4 >> 8) & 0xFu) + 1u, ((u4 >> 12) & 0xFu) + 1u);
        ushort ab[64];
        intel_sub_group_2d_block_read_16b_32r16x2c(
            (global void*)Xi8, K, P, K, (int2)(kb * 32, start), ab);
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])),  b0, acc0);
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32])), b1, acc0);
        if (len > 8) {
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])),  b0, acc1);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[40])), b1, acc1);
        }
        if (len > 16) {
            acc2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b0, acc2);
            acc2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[48])), b1, acc2);
        }
        if (len > 24) {
            acc3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b0, acc3);
            acc3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[56])), b1, acc3);
        }
    }

    if (col < N) {
        const float dc = D_base[col];
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < len) {
                float fv = fma((float)acc0[r], Sx[start + r] * dc, bc);
                C[(long)Perm[start + r] * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
            if (8 + r < len) {
                float fv = fma((float)acc1[r], Sx[start + 8 + r] * dc, bc);
                C[(long)Perm[start + 8 + r] * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
            if (16 + r < len) {
                float fv = fma((float)acc2[r], Sx[start + 16 + r] * dc, bc);
                C[(long)Perm[start + 16 + r] * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
            if (24 + r < len) {
                float fv = fma((float)acc3[r], Sx[start + 24 + r] * dc, bc);
                C[(long)Perm[start + 24 + r] * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
        }
    }
}

// =========================================================================
// 4. Single-pass W3A8 XMX DPAS Grouped MoE (32 tokens/tile, 128-K 8r+4r!)
//    Grid: (NTiles, ceil(N / 128), 1), Local: (128, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w3a8_dpas_tile_bf16(
    global const char*   Xi8,   // [P, K] int8
    global const float*  Sx,    // [P] fp32
    global const uint*   W,     // [E, 3*(K/32), N] uint32
    global const ushort* U,     // [E, K/64, N] uint16
    global const float*  D,     // [E, N] fp32
    global const float*  Bias,  // [E, N] fp32 or 0
    global const int*    Perm,  // [P]
    global const int*    Tiles, // [NTiles, 3] (e, start, len<=32)
    global const int*    NTiles,
    global ushort*       C,     // [P, N] BF16
    const int P, const int N, const int K, const int E
) {
    // Wave 4 P1-a: n-slice-fastest 1D dispatch -> NS WGs of one tile run in the same wave (L2 Xi8 sharing!)
    const int NS   = (N + 127) >> 7;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int n0   = ((wg - tile * NS) * 8 + sg) * 16;
    if (n0 >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int col   = n0 + lane;
    if (e >= E) {
        if (col < N) {
            for (int m = 0; m < len; ++m) C[(long)Perm[start + m] * N + col] = (ushort)0;
        }
        return;
    }

    const int total_rows = (K >> 5) * 3;
    global const uint*   W_base = W + (long)e * total_rows * N;
    global const ushort* U_base = U + (long)e * (K >> 6) * N;
    global const float*  D_base = D + (long)e * N;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;

    int8 acc0 = (int8)(0), acc1 = (int8)(0), acc2 = (int8)(0), acc3 = (int8)(0);
    const int n_128 = K >> 7;

    for (int blk = 0; blk < n_128; ++blk) {
        uint w[12];
        q4_load_x3_12r(W_base, N, total_rows, n0, blk * 12, w);

        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            const int wi = half_i * 6;
            const uint u4 = q4_load_u4_safe(U_base, kb, N, n0, lane);
            const int8 b0 = q4_unpack_x3_k32_s8(w[wi + 0], w[wi + 1], w[wi + 2], (u4 & 0xFu) + 1u, ((u4 >> 4) & 0xFu) + 1u);
            const int8 b1 = q4_unpack_x3_k32_s8(w[wi + 3], w[wi + 4], w[wi + 5], ((u4 >> 8) & 0xFu) + 1u, ((u4 >> 12) & 0xFu) + 1u);
            ushort ab[64];
            intel_sub_group_2d_block_read_16b_32r16x2c(
                (global void*)Xi8, K, P, K, (int2)(kb * 32, start), ab);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])),  b0, acc0);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32])), b1, acc0);
            if (len > 8) {
                acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])),  b0, acc1);
                acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[40])), b1, acc1);
            }
            if (len > 16) {
                acc2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b0, acc2);
                acc2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[48])), b1, acc2);
            }
            if (len > 24) {
                acc3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b0, acc3);
                acc3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[56])), b1, acc3);
            }
        }
    }

    if (col < N) {
        const float dc = D_base[col];
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < len) {
                float fv = fma((float)acc0[r], Sx[start + r] * dc, bc);
                C[(long)Perm[start + r] * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
            if (8 + r < len) {
                float fv = fma((float)acc1[r], Sx[start + 8 + r] * dc, bc);
                C[(long)Perm[start + 8 + r] * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
            if (16 + r < len) {
                float fv = fma((float)acc2[r], Sx[start + 16 + r] * dc, bc);
                C[(long)Perm[start + 16 + r] * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
            if (24 + r < len) {
                float fv = fma((float)acc3[r], Sx[start + 24 + r] * dc, bc);
                C[(long)Perm[start + 24 + r] * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
        }
    }
}

// =========================================================================
// 5. M-invariant XeBit3 MoE Decode/Verify Kernel (Had128, 128-K 8r+4r, 0-spill!)
//    Grid: (ceil(N/32), P, 1), Local: (128, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_xebit3_pair_had128_bf16(
    global const ushort* X,      // [M_in, K] BF16
    global const char*   Signs,  // [K] int8
    global const uint*   W,      // [E, 3*(K/32), N] uint32
    global const ushort* U,      // [E, K/64, N] uint16
    global const float*  D,      // [E, N] fp32
    global const float*  Bias,   // [E, N] fp32 or 0
    global const int*    Ids,    // [P] expert id per pair
    global ushort*       C,      // [P, N] BF16
    const int N, const int K, const int E, const int in_div
) {
    local float slm_part[8][2][16];
    const int n0 = get_group_id(0) * 32;
    const int p  = get_group_id(1);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    if (n0 >= N) return;
    const int e = Ids[p];
    const bool has1 = (n0 + 16 < N);
    if (e < 0 || e >= E) {
        if (sg == 0) {
            if (n0 + lane < N) C[(long)p * N + n0 + lane] = (ushort)0;
            if (has1 && n0 + 16 + lane < N) C[(long)p * N + n0 + 16 + lane] = (ushort)0;
        }
        return;
    }

    const int in_row = p / in_div;
    const int total_rows = (K >> 5) * 3;
    const int nblocks = K >> 7;
    global const ushort* X_row  = X + (long)in_row * K;
    global const uint*   W_base = W + (long)e * total_rows * N;
    global const ushort* U_base = U + (long)e * (K >> 6) * N;
    global const float*  D_base = D + (long)e * N;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int blk = sg; blk < nblocks; blk += 8) {
        const int base = blk << 7;
        float xv[8];
        ushort8 xraw = intel_sub_group_block_read_us8(X_row + base);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int k = base + j * 16 + lane;
            xv[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)Signs[k];
        }
        q4_fwht128_sg16(xv, lane);

        uint w0[12], w1[12];
        q4_load_x3_12r(W_base, N, total_rows, n0, blk * 12, w0);
        if (has1) {
            q4_load_x3_12r(W_base, N, total_rows, n0 + 16, blk * 12, w1);
        } else {
            #pragma unroll
            for (int j = 0; j < 12; ++j) w1[j] = 0u;
        }

        const uint u0_a = q4_load_u4_safe(U_base, blk * 2 + 0, N, n0, lane);
        const uint u1_a = has1 ? q4_load_u4_safe(U_base, blk * 2 + 0, N, n0 + 16, lane) : 0u;
        const uint u0_b = q4_load_u4_safe(U_base, blk * 2 + 1, N, n0, lane);
        const uint u1_b = has1 ? q4_load_u4_safe(U_base, blk * 2 + 1, N, n0 + 16, lane) : 0u;

        float s0, s1;
        q4_dot16_x3_pair(xv[0], w0[0],  w0[2]        & 0xFFFFu, w1[0],  w1[2]        & 0xFFFFu, &s0, &s1);
        acc0 = fma(s0, (float)(( u0_a        & 0xFu) + 1u), acc0); acc1 = fma(s1, (float)(( u1_a        & 0xFu) + 1u), acc1);
        q4_dot16_x3_pair(xv[1], w0[1], (w0[2] >> 16) & 0xFFFFu, w1[1], (w1[2] >> 16) & 0xFFFFu, &s0, &s1);
        acc0 = fma(s0, (float)(((u0_a >>  4) & 0xFu) + 1u), acc0); acc1 = fma(s1, (float)(((u1_a >>  4) & 0xFu) + 1u), acc1);
        q4_dot16_x3_pair(xv[2], w0[3],  w0[5]        & 0xFFFFu, w1[3],  w1[5]        & 0xFFFFu, &s0, &s1);
        acc0 = fma(s0, (float)(((u0_a >>  8) & 0xFu) + 1u), acc0); acc1 = fma(s1, (float)(((u1_a >>  8) & 0xFu) + 1u), acc1);
        q4_dot16_x3_pair(xv[3], w0[4], (w0[5] >> 16) & 0xFFFFu, w1[4], (w1[5] >> 16) & 0xFFFFu, &s0, &s1);
        acc0 = fma(s0, (float)(((u0_a >> 12) & 0xFu) + 1u), acc0); acc1 = fma(s1, (float)(((u1_a >> 12) & 0xFu) + 1u), acc1);

        q4_dot16_x3_pair(xv[4], w0[6],  w0[8]        & 0xFFFFu, w1[6],  w1[8]        & 0xFFFFu, &s0, &s1);
        acc0 = fma(s0, (float)(( u0_b        & 0xFu) + 1u), acc0); acc1 = fma(s1, (float)(( u1_b        & 0xFu) + 1u), acc1);
        q4_dot16_x3_pair(xv[5], w0[7], (w0[8] >> 16) & 0xFFFFu, w1[7], (w1[8] >> 16) & 0xFFFFu, &s0, &s1);
        acc0 = fma(s0, (float)(((u0_b >>  4) & 0xFu) + 1u), acc0); acc1 = fma(s1, (float)(((u1_b >>  4) & 0xFu) + 1u), acc1);
        q4_dot16_x3_pair(xv[6], w0[9],  w0[11]       & 0xFFFFu, w1[9],  w1[11]       & 0xFFFFu, &s0, &s1);
        acc0 = fma(s0, (float)(((u0_b >>  8) & 0xFu) + 1u), acc0); acc1 = fma(s1, (float)(((u1_b >>  8) & 0xFu) + 1u), acc1);
        q4_dot16_x3_pair(xv[7], w0[10],(w0[11] >> 16)& 0xFFFFu, w1[10],(w1[11] >> 16)& 0xFFFFu, &s0, &s1);
        acc0 = fma(s0, (float)(((u0_b >> 12) & 0xFu) + 1u), acc0); acc1 = fma(s1, (float)(((u1_b >> 12) & 0xFu) + 1u), acc1);
    }

    slm_part[sg][0][lane] = acc0;
    slm_part[sg][1][lane] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const int c0 = n0 + lane, c1 = n0 + 16 + lane;
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) { t0 += slm_part[s][0][lane]; t1 += slm_part[s][1][lane]; }
        if (c0 < N) {
            float fv = fma(t0, D_base[c0], (B_base != 0) ? B_base[c0] : 0.0f);
            C[(long)p * N + c0] = intel_convert_bfloat16_as_ushort(fv);
        }
        if (has1 && c1 < N) {
            float fv = fma(t1, D_base[c1], (B_base != 0) ? B_base[c1] : 0.0f);
            C[(long)p * N + c1] = intel_convert_bfloat16_as_ushort(fv);
        }
    }
}

// =========================================================================
// 6. Wave C2: Fast uint4 Gather M->P INT8 (eliminates 8x redundant FWHT128 on gate_up!)
//    Grid: (P, 1, 1), Local: (16, 1, 1): one thread copies a whole row with 512-byte sub-group block messages,
//    all reads in flight before the first write. Any multiple of 16 threads is also valid.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_gather_i8(
    global const char*  restrict Xi8_in,  // [M, K] INT8
    global const float* restrict Sx_in,   // [M] FP32
    global const int*   restrict Perm,    // [P]
    global char*        restrict Xi8_out, // [P, K] INT8
    global float*       restrict Sx_out,  // [P] FP32
    const int K,                          // K % 16 == 0
    const int in_div
) {
    const int idx = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    const int in_row = Perm[idx] / in_div;
    if (lid == 0) Sx_out[idx] = Sx_in[in_row];
    global const uint* src = (global const uint*)(Xi8_in + (long)in_row * K);
    global uint*       dst = (global uint*)(Xi8_out + (long)idx * K);
    const int n_blk = K >> 9;             // full 512-byte blocks (4 for K = 2048, 5 for K = 2560)
    const int sg = (int)get_sub_group_id();
    const int nsg = (int)get_num_sub_groups();
    uint8 blk[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int b = sg + c * nsg;
        if (b < n_blk) blk[c] = intel_sub_group_block_read8(src + b * 128);
    }
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int b = sg + c * nsg;
        if (b < n_blk) intel_sub_group_block_write8(dst + b * 128, blk[c]);
    }
    for (int b = sg + 5 * nsg; b < n_blk; b += nsg) {
        intel_sub_group_block_write8(dst + b * 128, intel_sub_group_block_read8(src + b * 128));
    }
    for (int v = n_blk * 32 + lid; v < (K >> 4); v += lsz) {   // tail below 512 bytes
        vstore4(vload4(v, src), v, dst);
    }
}

// =========================================================================
// Track 2: Token-major uint8 Gather M->P INT8 (needs InvPerm from qwen4_moe_bucket_slm_inv).
//    Grid: (M, 1, 1), Local: (128, 1, 1) [8 sub-groups], K % 16 == 0.
//    Sub-group k of work-group m copies the whole source row m -- every 512-byte block and the tail below 512 bytes
//    -- into sorted row InvPerm[m * top_k + k] (k = sg, sg + 8, ...). The work-group's only source row is fetched
//    once from L2/DRAM and hit in L1 by its other sub-groups, where qwen4_moe_gather_i8 re-reads every token row
//    top_k times (8 scattered passes over the [M, K] source at top_k = 8) behind a write stream that keeps
//    evicting it. Row copies stay 512-byte sub-group block messages with all reads in flight before the first write.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_gather_i8_tok(
    global const char*  restrict Xi8_in,  // [M, K] INT8
    global const float* restrict Sx_in,   // [M] FP32
    global const int*   restrict InvPerm, // [M * top_k] -> sorted row in [0, M * top_k)
    global char*        restrict Xi8_out, // [M * top_k, K] INT8
    global float*       restrict Sx_out,  // [M * top_k] FP32
    const int K,                          // K % 16 == 0
    const int top_k
) {
    const int m    = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_id();
    const int nsg  = (int)get_num_sub_groups();
    global const uint* src = (global const uint*)(Xi8_in + (long)m * K);
    const int n_blk = K >> 9;             // full 512-byte blocks
    uint8 blk[5];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        if (c < n_blk) blk[c] = intel_sub_group_block_read8(src + c * 128);
    }
    for (int k = sg; k < top_k; k += nsg) {
        const int dst = InvPerm[(long)m * top_k + k];
        global uint* d = (global uint*)(Xi8_out + (long)dst * K);
        if (lane == 0) Sx_out[dst] = Sx_in[m];
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            if (c < n_blk) intel_sub_group_block_write8(d + c * 128, blk[c]);
        }
        for (int b = 5; b < n_blk; ++b) {
            intel_sub_group_block_write8(d + b * 128, intel_sub_group_block_read8(src + b * 128));
        }
        for (int v = n_blk * 32 + lane; v < (K >> 4); v += 16) {   // tail below 512 bytes
            vstore4(vload4(v, src), v, d);
        }
    }
}

// =========================================================================
// 7. Wave C2: Fused Single-Pass Register SiLU(gate)*up + FWHT128 + ActQ8 for MoE down
//    For I=512: 64 threads = 4 subgroups x 128 elems -> ENTIRE row stays in registers!
//    Any I % 128 == 0 up to 2048 (n_sg = I/128 <= 16 subgroups): Flash-Next I_moe=640 is 5 SGs / 80 threads.
//    Eliminates d_exp_act_ DRAM write+read, eliminates 2nd read pass, saves 40 launches!
//    Grid: (P, 1, 1), Local: (64, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_silu_actq8_had128(
    global const ushort* restrict ExpGU, // [P, 2*I] BF16 (gate=[0..I-1], up=[I..2I-1])
    global const char*   restrict Signs, // [I] int8
    global const int*    restrict Perm,  // [P]
    global char*         restrict Xi8,   // [P, I] INT8 (sorted by expert!)
    global float*        restrict Sx,    // [P] FP32
    const int I
) {
    local float slm_max[16];              // one slot per 128-block; n_sg = I/128 <= 16
    int idx  = (int)get_group_id(0);
    int sg   = (int)get_sub_group_id();   // 0..n_sg-1
    int lane = (int)get_sub_group_local_id();
    int in_row = (Perm != 0) ? Perm[idx] : idx;
    global const ushort* g_row = ExpGU + (long)in_row * (2 * I);
    global const ushort* u_row = g_row + I;
    global char*         d_row = Xi8 + (long)idx * I;

    // Single-pass for I % 128 == 0, I <= 2048 (1 block of 128 per SG, Local = (I/8) threads)!
    int n_sg = I >> 7;
    int base = sg << 7;
    // Signs and output move as one sub-group block message each: lane l, element j of a uchar block message is
    // byte j * 16 + l, the layout of the FWHT registers.
    ushort8 graw = intel_sub_group_block_read_us8(g_row + base);
    ushort8 uraw = intel_sub_group_block_read_us8(u_row + base);
    const uchar8 sraw = intel_sub_group_block_read_uc8((global const uchar*)Signs + base);
    float v[8];
    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = intel_convert_as_bfloat16_float(graw[j]);
        float u = intel_convert_as_bfloat16_float(uraw[j]);
        float act = (g / (1.0f + exp(-g))) * u;
        // Round through BF16 to match exact k_silu_mul_ numerics!
        uint bits = as_uint(act);
        uint lsb  = (bits >> 16) & 1u;
        ushort bf = (ushort)((bits + 0x7FFFu + lsb) >> 16);
        v[j] = intel_convert_as_bfloat16_float(bf) * (float)(char)sraw[j];
    }
    q4_fwht128_sg16(v, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(v[j]));
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) slm_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Every sub-group folds the (read-only from here) block maxima itself: no second barrier.
    const float amax = fmax(sub_group_reduce_max((lane < n_sg) ? slm_max[lane] : 0.0f), 1e-12f);
    if (sg == 0 && lane == 0) Sx[idx] = amax / 127.0f;
    const float inv_s = 127.0f / amax;
    uchar o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(v[j] * inv_s, -127.0f, 127.0f));
    intel_sub_group_block_write_uc8((global uchar*)d_row + base, vload8(0, o));
}

// =========================================================================
// 8. Wave C2: Fused XeBit4 Decode/Verify MoE gate_up + SiLU (128-GRF, 0-spill!)
//    Each WG computes 16 gate cols (n0..n0+15) AND 16 up cols (I+n0..I+n0+15)
//    reading & FWHT-rotating X ONCE! Eliminates d_exp_gu_ DRAM + 40 silu launches!
//    Grid: (ceil(I / 16), P, 1), Local: (128, 1, 1)
// =========================================================================
inline void q4_dot16_u4_pair_lane(const float xl, const uint wa0, const uint wb0,
                                  const uint wa1, const uint wb1, float* out0, float* out1) {
    const float xsum = sub_group_reduce_add(xl);
    float s0 = -8.0f * xsum, s1 = -8.0f * xsum;
    float xb;
    xb = sub_group_broadcast(xl,  0); s0 = fma(xb, (float)( wa0        & 0xFu), s0); s1 = fma(xb, (float)( wa1        & 0xFu), s1);
    xb = sub_group_broadcast(xl,  1); s0 = fma(xb, (float)((wa0 >>  8) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >>  8) & 0xFu), s1);
    xb = sub_group_broadcast(xl,  2); s0 = fma(xb, (float)((wa0 >> 16) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 16) & 0xFu), s1);
    xb = sub_group_broadcast(xl,  3); s0 = fma(xb, (float)((wa0 >> 24) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 24) & 0xFu), s1);
    xb = sub_group_broadcast(xl,  4); s0 = fma(xb, (float)((wa0 >>  4) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >>  4) & 0xFu), s1);
    xb = sub_group_broadcast(xl,  5); s0 = fma(xb, (float)((wa0 >> 12) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 12) & 0xFu), s1);
    xb = sub_group_broadcast(xl,  6); s0 = fma(xb, (float)((wa0 >> 20) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 20) & 0xFu), s1);
    xb = sub_group_broadcast(xl,  7); s0 = fma(xb, (float)((wa0 >> 28) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 28) & 0xFu), s1);
    xb = sub_group_broadcast(xl,  8); s0 = fma(xb, (float)( wb0        & 0xFu), s0); s1 = fma(xb, (float)( wb1        & 0xFu), s1);
    xb = sub_group_broadcast(xl,  9); s0 = fma(xb, (float)((wb0 >>  8) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >>  8) & 0xFu), s1);
    xb = sub_group_broadcast(xl, 10); s0 = fma(xb, (float)((wb0 >> 16) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 16) & 0xFu), s1);
    xb = sub_group_broadcast(xl, 11); s0 = fma(xb, (float)((wb0 >> 24) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 24) & 0xFu), s1);
    xb = sub_group_broadcast(xl, 12); s0 = fma(xb, (float)((wb0 >>  4) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >>  4) & 0xFu), s1);
    xb = sub_group_broadcast(xl, 13); s0 = fma(xb, (float)((wb0 >> 12) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 12) & 0xFu), s1);
    xb = sub_group_broadcast(xl, 14); s0 = fma(xb, (float)((wb0 >> 20) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 20) & 0xFu), s1);
    xb = sub_group_broadcast(xl, 15); s0 = fma(xb, (float)((wb0 >> 28) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 28) & 0xFu), s1);
    *out0 = s0; *out1 = s1;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gate_up_silu_pair_had128(
    global const ushort* X,      // [M, K] BF16
    global const char*   Signs,  // [K] int8
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const int*    Ids,    // [P] expert id per pair
    global ushort*       OutAct, // [P, I] BF16
    const int I, const int K, const int E, const int in_div
) {
    local float slm_part[8][2][16];
    const int n0 = (int)get_group_id(0) * 16;
    const int p  = (int)get_group_id(1);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2 = 2 * I;

    const int e = Ids[p];
    if (e < 0 || e >= E) {
        if (sg == 0 && col_g < I) OutAct[(long)p * I + col_g] = (ushort)0;
        return;
    }

    const int in_row = p / in_div;
    global const ushort* xr = X + (long)in_row * K;
    const int k8 = K >> 3;
    const int k64 = K >> 6;
    global const uint*   We = W + (long)e * k8 * N2;
    global const ushort* Ue = U + (long)e * k64 * N2;
    global const float*  De = D + (long)e * N2;
    global const float*  Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;

    float acc_g = 0.0f, acc_u = 0.0f;
    const int n_blk = K >> 7;
    for (int blk = sg; blk < n_blk; blk += 8) {
        const int base = blk << 7;
        float v[8];
        ushort8 xraw = intel_sub_group_block_read_us8(xr + base);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)Signs[base + j * 16 + lane];
        }
        q4_fwht128_sg16(v, lane);

        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint wg[8], wu[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(n0,     kb * 8), wg);
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(I + n0, kb * 8), wu);
            const uint ug = q4_load_u4_safe(Ue, kb, N2, n0, lane);
            const uint uu = q4_load_u4_safe(Ue, kb, N2, I + n0, lane);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sg_f = (float)(((ug >> (4 * g)) & 0xFu) + 1u);
                const float su_f = (float)(((uu >> (4 * g)) & 0xFu) + 1u);
                float dg, du;
                q4_dot16_u4_pair_lane(v[half_i * 4 + g], wg[2 * g], wg[2 * g + 1], wu[2 * g], wu[2 * g + 1], &dg, &du);
                acc_g = fma(sg_f, dg, acc_g);
                acc_u = fma(su_f, du, acc_u);
            }
        }
    }

    slm_part[sg][0][lane] = acc_g;
    slm_part[sg][1][lane] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            tg += slm_part[s][0][lane];
            tu += slm_part[s][1][lane];
        }
        float bg = (Be != 0) ? Be[col_g] : 0.0f;
        float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act = (g_val / (1.0f + exp(-g_val))) * u_val;
        OutAct[(long)p * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// =========================================================================
// 9. Wave C2: Fused XeBit3 Decode/Verify MoE gate_up + SiLU (128-GRF, branchless!)
//    Grid: (ceil(I / 16), P, 1), Local: (128, 1, 1)
// =========================================================================
inline float q4_dot16_x3_lane(const float xl, const uint lo, const uint hi) {
    const float xsum = sub_group_reduce_add(xl);
    float s = -4.0f * xsum;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float xb = sub_group_broadcast(xl, r);
        const uint q = ((lo >> (2 * r)) & 3u) | (((hi >> r) & 1u) << 2);
        s = fma(xb, (float)q, s);
    }
    return s;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x3_gate_up_silu_pair_had128(
    global const ushort* X,      // [M, K] BF16
    global const char*   Signs,  // [K] int8
    global const uint*   W,      // [E, 3*(K/32), 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const int*    Ids,    // [P] expert id per pair
    global ushort*       OutAct, // [P, I] BF16
    const int I, const int K, const int E, const int in_div
) {
    local float slm_part[8][2][16];
    const int n0 = (int)get_group_id(0) * 16;
    const int p  = (int)get_group_id(1);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2 = 2 * I;

    const int e = Ids[p];
    if (e < 0 || e >= E) {
        if (sg == 0 && col_g < I) OutAct[(long)p * I + col_g] = (ushort)0;
        return;
    }

    const int in_row = p / in_div;
    global const ushort* xr = X + (long)in_row * K;
    const int total_rows = (K >> 5) * 3;
    const int k64 = K >> 6;
    global const uint*   We = W + (long)e * total_rows * N2;
    global const ushort* Ue = U + (long)e * k64 * N2;
    global const float*  De = D + (long)e * N2;
    global const float*  Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;

    float acc_g = 0.0f, acc_u = 0.0f;
    const int n_blk = K >> 7;
    for (int blk = sg; blk < n_blk; blk += 8) {
        const int base = blk << 7;
        float v[8];
        ushort8 xraw = intel_sub_group_block_read_us8(xr + base);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)Signs[base + j * 16 + lane];
        }
        q4_fwht128_sg16(v, lane);

        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            const uint ug = (uint)Ue[(long)kb * N2 + col_g];
            const uint uu = (uint)Ue[(long)kb * N2 + col_u];
            const int rbase = kb * 6;
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const uint lg0 = We[(long)(rbase + pair * 3 + 0) * N2 + col_g];
                const uint lg1 = We[(long)(rbase + pair * 3 + 1) * N2 + col_g];
                const uint hg  = We[(long)(rbase + pair * 3 + 2) * N2 + col_g];
                const uint lu0 = We[(long)(rbase + pair * 3 + 0) * N2 + col_u];
                const uint lu1 = We[(long)(rbase + pair * 3 + 1) * N2 + col_u];
                const uint hu  = We[(long)(rbase + pair * 3 + 2) * N2 + col_u];
                const int g0 = pair * 2;
                const float sg0 = (float)(((ug >> (4 * g0))     & 0xFu) + 1u);
                const float sg1 = (float)(((ug >> (4 * (g0+1))) & 0xFu) + 1u);
                const float su0 = (float)(((uu >> (4 * g0))     & 0xFu) + 1u);
                const float su1 = (float)(((uu >> (4 * (g0+1))) & 0xFu) + 1u);
                const float xv0 = v[half_i * 4 + g0];
                const float xv1 = v[half_i * 4 + g0 + 1];
                acc_g = fma(sg0, q4_dot16_x3_lane(xv0, lg0, hg & 0xFFFFu), acc_g);
                acc_g = fma(sg1, q4_dot16_x3_lane(xv1, lg1, hg >> 16),     acc_g);
                acc_u = fma(su0, q4_dot16_x3_lane(xv0, lu0, hu & 0xFFFFu), acc_u);
                acc_u = fma(su1, q4_dot16_x3_lane(xv1, lu1, hu >> 16),     acc_u);
            }
        }
    }

    slm_part[sg][0][lane] = acc_g;
    slm_part[sg][1][lane] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            tg += slm_part[s][0][lane];
            tu += slm_part[s][1][lane];
        }
        float bg = (Be != 0) ? Be[col_g] : 0.0f;
        float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act = (g_val / (1.0f + exp(-g_val))) * u_val;
        OutAct[(long)p * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// =========================================================================
// 10. Wave 2A: Standalone FWHT128 BF16 Pre-Rotation (128-GRF, 0-spill!)
//     Runs ONCE per [M, K] input instead of 768x inside every MoE WG!
//     Grid: (K / 128, M, 1), Local: (16, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_fwht128_bf16(
    global const ushort* restrict X,     // [M, K] BF16
    global const char*   restrict Signs, // [K] int8
    global ushort*       restrict Y,     // [M, K] BF16 (rotated!)
    const int K
) {
    int blk  = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lane = (int)get_sub_group_local_id();
    int base = blk << 7;
    global const ushort* xr = X + (long)m * K + base;
    ushort8 xraw = intel_sub_group_block_read_us8(xr);
    const char8 sg8 = as_char8(intel_sub_group_block_read_uc8((global const uchar*)Signs + base));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)sg8[j];
    }
    q4_fwht128_sg16(v, lane);
    ushort8 out;
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = intel_convert_bfloat16_as_ushort(v[j]);
    intel_sub_group_block_write_us8(Y + (long)m * K + base, out);
}

// =========================================================================
// 11. Wave 2A: Pre-Rotated 4-SG XeBit4 Decode/Verify MoE Gate+Up+SiLU (128-GRF, 0-spill!)
//     ZERO redundant FWHT! 4 SGs -> 4 blocks/SG (2x bytes in flight, half barrier cost!)
//     Grid: (ceil(I / 16), P, 1), Local: (64, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_prerot(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const int*    Ids,    // [P] expert id per pair
    global ushort*       OutAct, // [P, I] BF16
    const int I, const int K, const int E, const int in_div
) {
    local float slm_part[4][2][16];
    const int n0 = (int)get_group_id(0) * 16;
    const int p  = (int)get_group_id(1);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2 = 2 * I;

    const int e = Ids[p];
    if (e < 0 || e >= E) {
        if (sg == 0 && col_g < I) OutAct[(long)p * I + col_g] = (ushort)0;
        return;
    }

    const int in_row = p / in_div;
    global const ushort* xr = X_rot + (long)in_row * K;
    const int k8 = K >> 3;
    const int k64 = K >> 6;
    global const uint*   We = W + (long)e * k8 * N2;
    global const ushort* Ue = U + (long)e * k64 * N2;
    global const float*  De = D + (long)e * N2;
    global const float*  Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;

    float acc_g = 0.0f, acc_u = 0.0f;
    const int n_blk = K >> 7;
    for (int blk = sg; blk < n_blk; blk += 4) {
        const int base = blk << 7;
        ushort8 xraw = intel_sub_group_block_read_us8(xr + base);
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint wg[8], wu[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(n0,     kb * 8), wg);
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(I + n0, kb * 8), wu);
            const uint ug = q4_load_u4_safe(Ue, kb, N2, n0, lane);
            const uint uu = q4_load_u4_safe(Ue, kb, N2, I + n0, lane);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float xl = intel_convert_as_bfloat16_float(xraw[half_i * 4 + g]);
                const float sg_f = (float)(((ug >> (4 * g)) & 0xFu) + 1u);
                const float su_f = (float)(((uu >> (4 * g)) & 0xFu) + 1u);
                float dg, du;
                q4_dot16_u4_pair_lane(xl, wg[2 * g], wg[2 * g + 1], wu[2 * g], wu[2 * g + 1], &dg, &du);
                acc_g = fma(sg_f, dg, acc_g);
                acc_u = fma(su_f, du, acc_u);
            }
        }
    }

    slm_part[sg][0][lane] = acc_g;
    slm_part[sg][1][lane] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        float tg = slm_part[0][0][lane] + slm_part[1][0][lane] + slm_part[2][0][lane] + slm_part[3][0][lane];
        float tu = slm_part[0][1][lane] + slm_part[1][1][lane] + slm_part[2][1][lane] + slm_part[3][1][lane];
        float bg = (Be != 0) ? Be[col_g] : 0.0f;
        float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        OutAct[(long)p * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// =========================================================================
// 12. Wave 2A: Fused 8-SG XeBit4 Decode/Verify MoE Down + Weighted Reduce + Shared Add (128-GRF!)
//     top_k SGs = top_k active experts of token m (8 for Qwen4-35B, 10 for Flash-Next)! Fixed 0..top_k-1 order!
//     Local = (16 * top_k, 1, 1).
//     ELIMINATES d_exp_out_ DRAM + 40 reduce launches + ALL 64x redundant FWHTs!
//     Grid: (ceil(N / 16), M, 1), Local: (128, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_red_prerot(
    global const ushort* Act_rot, // [M*top_k, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const int*    Ids,     // [M, top_k]
    global const float*  Weights, // [M, top_k]
    global const ushort* ShOut,   // [M, N] BF16
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E, const int top_k
) {
    local float slm_exp[Q4_TOPK_MAX][16];
    const int n0   = (int)get_group_id(0) * 16;
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();   // 0..7 = top-k expert k!
    const int lane = (int)get_sub_group_local_id();
    const int col  = n0 + lane;
    const int p    = m * top_k + sg;
    const int e    = Ids[p];

    float val = 0.0f;
    if (e >= 0 && e < E && col < N) {
        global const ushort* xr = Act_rot + (long)p * K;
        const int k8  = K >> 3;
        const int k64 = K >> 6;
        global const uint*   We = W + (long)e * k8 * N;
        global const ushort* Ue = U + (long)e * k64 * N;
        global const float*  De = D + (long)e * N;
        global const float*  Be = (Bias != 0) ? (Bias + (long)e * N) : Bias;

        float acc = 0.0f;
        const int n_blk = K >> 7; // 4 for I=512, 2 for TP=2 I=256!
        for (int blk = 0; blk < n_blk; ++blk) {
            ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                uint w[8];
                intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
                const uint u4 = q4_load_u4_safe(Ue, kb, N, n0, lane);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float xl = intel_convert_as_bfloat16_float(xraw[half_i * 4 + g]);
                    const float sc = (float)(((u4 >> (4 * g)) & 0xFu) + 1u);
                    const uint wa = w[2 * g], wb = w[2 * g + 1];
                    const float xsum = sub_group_reduce_add(xl);
                    float s = -8.0f * xsum;
                    s = fma(sub_group_broadcast(xl,  0), (float)( wa        & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  1), (float)((wa >>  8) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  2), (float)((wa >> 16) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  3), (float)((wa >> 24) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  4), (float)((wa >>  4) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  5), (float)((wa >> 12) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  6), (float)((wa >> 20) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  7), (float)((wa >> 28) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  8), (float)( wb        & 0xFu), s);
                    s = fma(sub_group_broadcast(xl,  9), (float)((wb >>  8) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl, 10), (float)((wb >> 16) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl, 11), (float)((wb >> 24) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl, 12), (float)((wb >>  4) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl, 13), (float)((wb >> 12) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl, 14), (float)((wb >> 20) & 0xFu), s);
                    s = fma(sub_group_broadcast(xl, 15), (float)((wb >> 28) & 0xFu), s);
                    acc = fma(sc, s, acc);
                }
            }
        }
        float b = (Be != 0) ? Be[col] : 0.0f;
        float out_e = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(fma(acc, De[col], b)));
        val = out_e * Weights[p];
    }
    slm_exp[sg][lane] = val;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && col < N) {
        // Fixed left-to-right expert order 0..top_k-1 (identical to the unrolled 8-term chain when top_k == 8).
        float sum = slm_exp[0][lane];
        for (int k = 1; k < top_k; ++k) sum += slm_exp[k][lane];
        float sh = intel_convert_as_bfloat16_float(ShOut[(long)m * N + col]) * ShGate[m];
        Out[(long)m * N + col] = intel_convert_bfloat16_as_ushort(sum + sh);
    }
}

// =========================================================================
// 13. Wave 2B: Expert-Stationary 64-Token W4A8 XMX DPAS Grouped MoE (256-GRF, 0-spill!)
//     Loads W & U ONCE for up to 64 tokens (2 x 32-row passes inside K-loop)!
//     At ch=2048 (mean 64 tok/expert), HALVES expert weight streaming vs tile32!
//     Grid: (NTiles, ceil(N / 128), 1), Local: (128, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w4a8_dpas_tile64_bf16(
    global const char*   Xi8,   // [P, K] int8
    global const float*  Sx,    // [P] fp32
    global const uint*   W,     // [E, K/8, N] uint32
    global const ushort* U,     // [E, K/64, N] uint16
    global const float*  D,     // [E, N] fp32
    global const float*  Bias,  // [E, N] fp32 or 0
    global const int*    Perm,  // [P]
    global const int*    Tiles, // [NTiles, 3] (e, start, len<=64)
    global const int*    NTiles,
    global ushort*       C,     // [P, N] BF16
    const int P, const int N, const int K, const int E
) {
    // Wave 4 P1-a: n-slice-fastest 1D dispatch -> NS WGs of one tile run in the same wave (L2 Xi8 sharing!)
    const int NS   = (N + 127) >> 7;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int n0   = ((wg - tile * NS) * 8 + sg) * 16;
    if (n0 >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int col   = n0 + lane;
    if (e >= E) {
        if (col < N) {
            for (int m = 0; m < len; ++m) C[(long)Perm[start + m] * N + col] = (ushort)0;
        }
        return;
    }

    global const uint*   W_base = W + (long)e * (K >> 3) * N;
    global const ushort* U_base = U + (long)e * (K >> 6) * N;
    global const float*  D_base = D + (long)e * N;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;

    int8 acc0 = (int8)(0), acc1 = (int8)(0), acc2 = (int8)(0), acc3 = (int8)(0);
    int8 acc4 = (int8)(0), acc5 = (int8)(0), acc6 = (int8)(0), acc7 = (int8)(0);
    const int n_kb = K >> 6;

    for (int kb = 0; kb < n_kb; ++kb) {
        if (kb + 2 < n_kb) {
            intel_sub_group_2d_block_prefetch_32b_8r16x1c(
                (global void*)W_base, N * 4, K >> 3, N * 4, (int2)(n0, (kb + 2) * 8));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c(
                (global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, start));
        }
        uint w[8];
        intel_sub_group_2d_block_read_32b_8r16x1c(
            (global void*)W_base, N * 4, K >> 3, N * 4, (int2)(n0, kb * 8), w);
        const uint u4 = q4_load_u4_safe(U_base, kb, N, n0, lane);
        const int8 b0 = q4_unpack_x4_k32_s8(w[0], w[1], w[2], w[3], (u4 & 0xFu) + 1u, ((u4 >> 4) & 0xFu) + 1u);
        const int8 b1 = q4_unpack_x4_k32_s8(w[4], w[5], w[6], w[7], ((u4 >> 8) & 0xFu) + 1u, ((u4 >> 12) & 0xFu) + 1u);
        ushort ab[64];
        intel_sub_group_2d_block_read_16b_32r16x2c(
            (global void*)Xi8, K, P, K, (int2)(kb * 32, start), ab);
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])),  b0, acc0);
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32])), b1, acc0);
        if (len > 8) {
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])),  b0, acc1);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[40])), b1, acc1);
        }
        if (len > 16) {
            acc2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b0, acc2);
            acc2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[48])), b1, acc2);
        }
        if (len > 24) {
            acc3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b0, acc3);
            acc3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[56])), b1, acc3);
        }
        if (len > 32) {
            intel_sub_group_2d_block_read_16b_32r16x2c(
                (global void*)Xi8, K, P, K, (int2)(kb * 32, start + 32), ab);
            acc4 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])),  b0, acc4);
            acc4 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32])), b1, acc4);
            if (len > 40) {
                acc5 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])),  b0, acc5);
                acc5 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[40])), b1, acc5);
            }
            if (len > 48) {
                acc6 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b0, acc6);
                acc6 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[48])), b1, acc6);
            }
            if (len > 56) {
                acc7 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b0, acc7);
                acc7 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[56])), b1, acc7);
            }
        }
    }

    if (col < N) {
        const float dc = D_base[col];
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;
        #define ST_T64(ACC, OFF) {             for (int r = 0; r < 8; ++r) {                 int m = (OFF) + r;                 if (m < len) {                     float fv = fma((float)(ACC)[r], Sx[start + m] * dc, bc);                     long dst_row = (Perm != 0) ? (long)Perm[start + m] : (long)(start + m); C[dst_row * N + col] = intel_convert_bfloat16_as_ushort(fv);                 }             }         }
        ST_T64(acc0,  0); ST_T64(acc1,  8); ST_T64(acc2, 16); ST_T64(acc3, 24);
        if (len > 32) { ST_T64(acc4, 32); ST_T64(acc5, 40); ST_T64(acc6, 48); ST_T64(acc7, 56); }
        #undef ST_T64
    }
}

// =========================================================================
// 14. Wave 3A-final: Load-Balanced 64-Token Tile W3A8 XMX DPAS MoE
//     Eliminates skewed-expert tail imbalance while halving weight reads for XeBit3 & XeBit3.6m!
//     Grid: (NTiles, ceil(N / 128), 1), Local: (128, 1, 1)
// =========================================================================
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w3a8_dpas_tile64_bf16(
    global const char*   Xi8,   // [P, K] int8
    global const float*  Sx,    // [P] fp32
    global const uint*   W,     // [E, 3*(K/32), N] uint32
    global const ushort* U,     // [E, K/64, N] uint16
    global const float*  D,     // [E, N] fp32
    global const float*  Bias,  // [E, N] fp32 or 0
    global const int*    Perm,  // [P]
    global const int*    Tiles, // [NTiles, 3] (e, start, len<=64)
    global const int*    NTiles,
    global ushort*       C,     // [P, N] BF16
    const int P, const int N, const int K, const int E
) {
    // Wave 4 P1-a: n-slice-fastest 1D dispatch -> NS WGs of one tile run in the same wave (L2 Xi8 sharing!)
    const int NS   = (N + 127) >> 7;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int n0   = ((wg - tile * NS) * 8 + sg) * 16;
    if (n0 >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int col   = n0 + lane;
    if (e >= E) {
        if (col < N) {
            for (int m = 0; m < len; ++m) C[(long)Perm[start + m] * N + col] = (ushort)0;
        }
        return;
    }

    const int total_rows = (K >> 5) * 3;
    global const uint*   W_base = W + (long)e * total_rows * N;
    global const ushort* U_base = U + (long)e * (K >> 6) * N;
    global const float*  D_base = D + (long)e * N;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;

    int8 acc0 = (int8)(0), acc1 = (int8)(0), acc2 = (int8)(0), acc3 = (int8)(0);
    int8 acc4 = (int8)(0), acc5 = (int8)(0), acc6 = (int8)(0), acc7 = (int8)(0);
    const int n_128 = K >> 7;

    for (int blk = 0; blk < n_128; ++blk) {
        uint w[12];
        q4_load_x3_12r(W_base, N, total_rows, n0, blk * 12, w);
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            const int wi = half_i * 6;
            const uint u4 = q4_load_u4_safe(U_base, kb, N, n0, lane);
            const int8 b0 = q4_unpack_x3_k32_s8(w[wi + 0], w[wi + 1], w[wi + 2], (u4 & 0xFu) + 1u, ((u4 >> 4) & 0xFu) + 1u);
            const int8 b1 = q4_unpack_x3_k32_s8(w[wi + 3], w[wi + 4], w[wi + 5], ((u4 >> 8) & 0xFu) + 1u, ((u4 >> 12) & 0xFu) + 1u);
            ushort ab[64];
            intel_sub_group_2d_block_read_16b_32r16x2c(
                (global void*)Xi8, K, P, K, (int2)(kb * 32, start), ab);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])),  b0, acc0);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32])), b1, acc0);
            if (len > 8) {
                acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])),  b0, acc1);
                acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[40])), b1, acc1);
            }
            if (len > 16) {
                acc2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b0, acc2);
                acc2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[48])), b1, acc2);
            }
            if (len > 24) {
                acc3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b0, acc3);
                acc3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[56])), b1, acc3);
            }
            if (len > 32) {
                intel_sub_group_2d_block_read_16b_32r16x2c(
                    (global void*)Xi8, K, P, K, (int2)(kb * 32, start + 32), ab);
                acc4 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])),  b0, acc4);
                acc4 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32])), b1, acc4);
                if (len > 40) {
                    acc5 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])),  b0, acc5);
                    acc5 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[40])), b1, acc5);
                }
                if (len > 48) {
                    acc6 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b0, acc6);
                    acc6 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[48])), b1, acc6);
                }
                if (len > 56) {
                    acc7 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b0, acc7);
                    acc7 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[56])), b1, acc7);
                }
            }
        }
    }

    if (col < N) {
        const float dc = D_base[col];
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;
        #define ST_T64_3(ACC, OFF) { \
            for (int r = 0; r < 8; ++r) { \
                int m = (OFF) + r; \
                if (m < len) { \
                    float fv = fma((float)(ACC)[r], Sx[start + m] * dc, bc); \
                    long dst_row = (Perm != 0) ? (long)Perm[start + m] : (long)(start + m); C[dst_row * N + col] = intel_convert_bfloat16_as_ushort(fv); \
                } \
            } \
        }
        ST_T64_3(acc0,  0); ST_T64_3(acc1,  8); ST_T64_3(acc2, 16); ST_T64_3(acc3, 24);
        if (len > 32) { ST_T64_3(acc4, 32); ST_T64_3(acc5, 40); ST_T64_3(acc6, 48); ST_T64_3(acc7, 56); }
        #undef ST_T64_3
    }
}
#endif // !XE_TARGET_DG2

// =========================================================================
// 17. Wave 3B: Pre-Rotated 4-SG XeBit3 Decode/Verify MoE Gate+Up+SiLU (128-GRF, 0-spill!)
//     Hardware 2D block reads (q4_load_x3_12r) + ZERO redundant FWHT!
//     Grid: (ceil(I / 16), P, 1), Local: (64, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x3_gu_silu_prerot(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,      // [E, 3*(K/32), 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const int*    Ids,    // [P] expert id per pair
    global ushort*       OutAct, // [P, I] BF16
    const int I, const int K, const int E, const int in_div
) {
    local float slm_part[4][2][16];
    const int n0   = (int)get_group_id(0) * 16;
    const int p    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2 = 2 * I;

    const int e = Ids[p];
    if (e < 0 || e >= E) {
        if (sg == 0 && col_g < I) OutAct[(long)p * I + col_g] = (ushort)0;
        return;
    }

    const int in_row = p / in_div;
    global const ushort* xr = X_rot + (long)in_row * K;
    const int total_rows = (K >> 5) * 3;
    const int k64 = K >> 6;
    global const uint*   We = W + (long)e * total_rows * N2;
    global const ushort* Ue = U + (long)e * k64 * N2;
    global const float*  De = D + (long)e * N2;
    global const float*  Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;

    float acc_g = 0.0f, acc_u = 0.0f;
    const int n_blk = K >> 7;
    for (int blk = sg; blk < n_blk; blk += 4) {
        const int base = blk << 7;
        ushort8 xraw = intel_sub_group_block_read_us8(xr + base);
        float xv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) xv[j] = intel_convert_as_bfloat16_float(xraw[j]);

        // Gate half (reuse single w[12] array to keep GRFs tiny -> 0 spills in 128-GRF!)
        {
            uint w[12];
            q4_load_x3_12r(We, N2, total_rows, n0, blk * 12, w);
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                const uint ug = q4_load_u4_safe(Ue, kb, N2, n0, lane);
                const int wi = half_i * 6;
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const uint lo0 = w[wi + pair * 3 + 0];
                    const uint lo1 = w[wi + pair * 3 + 1];
                    const uint hi  = w[wi + pair * 3 + 2];
                    const int g0 = pair * 2;
                    const float sg0 = (float)(((ug >> (4 * g0))       & 0xFu) + 1u);
                    const float sg1 = (float)(((ug >> (4 * (g0 + 1))) & 0xFu) + 1u);
                    acc_g = fma(sg0, q4_dot16_x3_lane(xv[half_i * 4 + g0],     lo0, hi & 0xFFFFu), acc_g);
                    acc_g = fma(sg1, q4_dot16_x3_lane(xv[half_i * 4 + g0 + 1], lo1, hi >> 16),     acc_g);
                }
            }
        }
        // Up half
        {
            uint w[12];
            q4_load_x3_12r(We, N2, total_rows, I + n0, blk * 12, w);
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                const uint uu = q4_load_u4_safe(Ue, kb, N2, I + n0, lane);
                const int wi = half_i * 6;
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const uint lo0 = w[wi + pair * 3 + 0];
                    const uint lo1 = w[wi + pair * 3 + 1];
                    const uint hi  = w[wi + pair * 3 + 2];
                    const int g0 = pair * 2;
                    const float su0 = (float)(((uu >> (4 * g0))       & 0xFu) + 1u);
                    const float su1 = (float)(((uu >> (4 * (g0 + 1))) & 0xFu) + 1u);
                    acc_u = fma(su0, q4_dot16_x3_lane(xv[half_i * 4 + g0],     lo0, hi & 0xFFFFu), acc_u);
                    acc_u = fma(su1, q4_dot16_x3_lane(xv[half_i * 4 + g0 + 1], lo1, hi >> 16),     acc_u);
                }
            }
        }
    }

    slm_part[sg][0][lane] = acc_g;
    slm_part[sg][1][lane] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        float tg = slm_part[0][0][lane] + slm_part[1][0][lane] + slm_part[2][0][lane] + slm_part[3][0][lane];
        float tu = slm_part[0][1][lane] + slm_part[1][1][lane] + slm_part[2][1][lane] + slm_part[3][1][lane];
        float bg = (Be != 0) ? Be[col_g] : 0.0f;
        float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        OutAct[(long)p * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// =========================================================================
// 18. Wave 3B: Fused 8-SG XeBit3 Down-Proj + Weighted Reduce + Shared Add (128-GRF, 0-spill!)
//     Eliminates d_exp_out_ DRAM roundtrip + 40 reduce kernel launches for XeBit3 & XeBit3.6m!
//     Grid: (ceil(N / 16), M, 1), Local: (128, 1, 1) [8 SGs = 8 routed experts]
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x3_down_red_prerot(
    global const ushort* Act_rot, // [M*top_k, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,       // [E, 3*(K/32), N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const int*    Ids,     // [M, top_k]
    global const float*  Weights, // [M, top_k]
    global const ushort* ShOut,   // [M, N] BF16
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E, const int top_k
) {
    local float slm_exp[Q4_TOPK_MAX][16];
    const int n0   = (int)get_group_id(0) * 16;
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col  = n0 + lane;
    const int p    = m * top_k + sg;
    const int e    = Ids[p];

    float val = 0.0f;
    if (e >= 0 && e < E && col < N) {
        global const ushort* xr = Act_rot + (long)p * K;
        const int total_rows = (K >> 5) * 3;
        const int k64 = K >> 6;
        global const uint*   We = W + (long)e * total_rows * N;
        global const ushort* Ue = U + (long)e * k64 * N;
        global const float*  De = D + (long)e * N;
        global const float*  Be = (Bias != 0) ? (Bias + (long)e * N) : Bias;

        float acc = 0.0f;
        const int n_blk = K >> 7;
        for (int blk = 0; blk < n_blk; ++blk) {
            ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
            uint w[12];
            q4_load_x3_12r(We, N, total_rows, n0, blk * 12, w);
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                const uint u4 = q4_load_u4_safe(Ue, kb, N, n0, lane);
                const int wi = half_i * 6;
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const uint lo0 = w[wi + pair * 3 + 0];
                    const uint lo1 = w[wi + pair * 3 + 1];
                    const uint hi  = w[wi + pair * 3 + 2];
                    const int g0 = pair * 2;
                    const float sc0 = (float)(((u4 >> (4 * g0))       & 0xFu) + 1u);
                    const float sc1 = (float)(((u4 >> (4 * (g0 + 1))) & 0xFu) + 1u);
                    const float xl0 = intel_convert_as_bfloat16_float(xraw[half_i * 4 + g0]);
                    const float xl1 = intel_convert_as_bfloat16_float(xraw[half_i * 4 + g0 + 1]);
                    acc = fma(sc0, q4_dot16_x3_lane(xl0, lo0, hi & 0xFFFFu), acc);
                    acc = fma(sc1, q4_dot16_x3_lane(xl1, lo1, hi >> 16),     acc);
                }
            }
        }
        float b = (Be != 0) ? Be[col] : 0.0f;
        float out_e = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(fma(acc, De[col], b)));
        val = out_e * Weights[p];
    }
    slm_exp[sg][lane] = val;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && col < N) {
        // Fixed left-to-right expert order 0..top_k-1 (identical to the unrolled 8-term chain when top_k == 8).
        float sum = slm_exp[0][lane];
        for (int k = 1; k < top_k; ++k) sum += slm_exp[k][lane];
        float sh = intel_convert_as_bfloat16_float(ShOut[(long)m * N + col]) * ShGate[m];
        Out[(long)m * N + col] = intel_convert_bfloat16_as_ushort(sum + sh);
    }
}

// =========================================================================
// 19. Wave 3B: Pre-Rotated 4-SG Dense XeBit4 Decode/Verify (128-GRF, 0-spill!)
//     Eliminates ~12,000 redundant FWHT128s + Signs loads across 160 dense projections!
//     4 SGs x 32 cols/WG -> 2x bytes in flight & half SLM barrier cost!
//     Grid: (ceil(N / 32), 1, 1), Local: (64, 1, 1)
// =========================================================================
#define DEFINE_Q4_X4_DEC_PREROT(NAME, M_VAL) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void NAME( \
    global const ushort* X_rot,  \
    global const uint*   W_base, \
    global const ushort* U_base, \
    global const float*  D_base, \
    global const float*  B_base, \
    global ushort*       C_base, \
    const int N, const int K     \
) { \
    local float slm_part[4][M_VAL][2][16]; \
    const int n0   = (int)get_group_id(0) * 32; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int k8   = K >> 3; \
    const int n_blk = K >> 7; \
    float acc0[M_VAL], acc1[M_VAL]; \
    _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; } \
    for (int blk = sg; blk < n_blk; blk += 4) { \
        const int base = blk << 7; \
        ushort8 xr[M_VAL]; \
        _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
            xr[m] = intel_sub_group_block_read_us8(X_rot + (long)m * K + base); \
        } \
        _Pragma("unroll") for (int half_i = 0; half_i < 2; ++half_i) { \
            const int kb = blk * 2 + half_i; \
            uint w0[8], w1[8]; \
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0,      kb * 8), w0); \
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0 + 16, kb * 8), w1); \
            const uint u0 = q4_load_u4_safe(U_base, kb, N, n0,      lane); \
            const uint u1 = q4_load_u4_safe(U_base, kb, N, n0 + 16, lane); \
            _Pragma("unroll") for (int g = 0; g < 4; ++g) { \
                const float sc0 = (float)(((u0 >> (4 * g)) & 0xFu) + 1u); \
                const float sc1 = (float)(((u1 >> (4 * g)) & 0xFu) + 1u); \
                const uint w0a = w0[2 * g], w0b = w0[2 * g + 1]; \
                const uint w1a = w1[2 * g], w1b = w1[2 * g + 1]; \
                _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
                    const float xl = intel_convert_as_bfloat16_float(xr[m][half_i * 4 + g]); \
                    float d0, d1; \
                    q4_dot16_u4_pair_lane(xl, w0a, w0b, w1a, w1b, &d0, &d1); \
                    acc0[m] = fma(sc0, d0, acc0[m]); \
                    acc1[m] = fma(sc1, d1, acc1[m]); \
                } \
            } \
        } \
    } \
    _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
        slm_part[sg][m][0][lane] = acc0[m]; \
        slm_part[sg][m][1][lane] = acc1[m]; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg == 0) { \
        const int c0 = n0 + lane, c1 = n0 + 16 + lane; \
        const float d0 = (c0 < N) ? D_base[c0] : 0.0f; \
        const float b0 = (B_base != 0 && c0 < N) ? B_base[c0] : 0.0f; \
        const float d1 = (c1 < N) ? D_base[c1] : 0.0f; \
        const float b1 = (B_base != 0 && c1 < N) ? B_base[c1] : 0.0f; \
        _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
            float t0 = slm_part[0][m][0][lane] + slm_part[1][m][0][lane] + slm_part[2][m][0][lane] + slm_part[3][m][0][lane]; \
            float t1 = slm_part[0][m][1][lane] + slm_part[1][m][1][lane] + slm_part[2][m][1][lane] + slm_part[3][m][1][lane]; \
            if (c0 < N) C_base[(long)m * N + c0] = intel_convert_bfloat16_as_ushort(fma(t0, d0, b0)); \
            if (c1 < N) C_base[(long)m * N + c1] = intel_convert_bfloat16_as_ushort(fma(t1, d1, b1)); \
        } \
    } \
}

DEFINE_Q4_X4_DEC_PREROT(qwen4_x4_dec_prerot_m1, 1)
DEFINE_Q4_X4_DEC_PREROT(qwen4_x4_dec_prerot_m2, 2)
DEFINE_Q4_X4_DEC_PREROT(qwen4_x4_dec_prerot_m3, 3)
DEFINE_Q4_X4_DEC_PREROT(qwen4_x4_dec_prerot_m4, 4)
// M=5..8 (M-invariant verify): identical per-row accumulation order to m1..m4.
DEFINE_Q4_X4_DEC_PREROT(qwen4_x4_dec_prerot_m5, 5)
DEFINE_Q4_X4_DEC_PREROT(qwen4_x4_dec_prerot_m6, 6)
DEFINE_Q4_X4_DEC_PREROT(qwen4_x4_dec_prerot_m7, 7)
DEFINE_Q4_X4_DEC_PREROT(qwen4_x4_dec_prerot_m8, 8)

inline float q4_dot16_u4_single_lane(const float xl, const uint wa, const uint wb) {
    const float xsum = sub_group_reduce_add(xl);
    float s = -8.0f * xsum;
    s = fma(sub_group_broadcast(xl,  0), (float)( wa        & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  1), (float)((wa >>  8) & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  2), (float)((wa >> 16) & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  3), (float)((wa >> 24) & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  4), (float)((wa >>  4) & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  5), (float)((wa >> 12) & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  6), (float)((wa >> 20) & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  7), (float)((wa >> 28) & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  8), (float)( wb        & 0xFu), s);
    s = fma(sub_group_broadcast(xl,  9), (float)((wb >>  8) & 0xFu), s);
    s = fma(sub_group_broadcast(xl, 10), (float)((wb >> 16) & 0xFu), s);
    s = fma(sub_group_broadcast(xl, 11), (float)((wb >> 24) & 0xFu), s);
    s = fma(sub_group_broadcast(xl, 12), (float)((wb >>  4) & 0xFu), s);
    s = fma(sub_group_broadcast(xl, 13), (float)((wb >> 12) & 0xFu), s);
    s = fma(sub_group_broadcast(xl, 14), (float)((wb >> 20) & 0xFu), s);
    s = fma(sub_group_broadcast(xl, 15), (float)((wb >> 28) & 0xFu), s);
    return s;
}

// Wave 4 D3-a: 16 cols/WG x 16 SGs/WG (Local=256) for N <= 4096, K >= 2048 (gdn_out_proj, attn_o_proj)
// Raises hardware thread occupancy from 256 SGs (12.5%) -> 2048 SGs (100% = 1 full wave on B70)!
#define DEFINE_Q4_X4_DEC_PREROT_S16(NAME, M_VAL) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void NAME( \
    global const ushort* X_rot,  \
    global const uint*   W_base, \
    global const ushort* U_base, \
    global const float*  D_base, \
    global const float*  B_base, \
    global ushort*       C_base, \
    const int N, const int K     \
) { \
    local float slm_part[16][M_VAL][16]; \
    const int n0   = (int)get_group_id(0) * 16; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int k8   = K >> 3; \
    const int n_blk = K >> 7; \
    float acc0[M_VAL]; \
    _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { acc0[m] = 0.0f; } \
    for (int blk = sg; blk < n_blk; blk += 16) { \
        const int base = blk << 7; \
        ushort8 xr[M_VAL]; \
        _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
            xr[m] = intel_sub_group_block_read_us8(X_rot + (long)m * K + base); \
        } \
        _Pragma("unroll") for (int half_i = 0; half_i < 2; ++half_i) { \
            const int kb = blk * 2 + half_i; \
            uint w0[8]; \
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0, kb * 8), w0); \
            const uint u0 = q4_load_u4_safe(U_base, kb, N, n0, lane); \
            _Pragma("unroll") for (int g = 0; g < 4; ++g) { \
                const float sc0 = (float)(((u0 >> (4 * g)) & 0xFu) + 1u); \
                const uint w0a = w0[2 * g], w0b = w0[2 * g + 1]; \
                _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
                    const float xl = intel_convert_as_bfloat16_float(xr[m][half_i * 4 + g]); \
                    acc0[m] = fma(sc0, q4_dot16_u4_single_lane(xl, w0a, w0b), acc0[m]); \
                } \
            } \
        } \
    } \
    _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
        slm_part[sg][m][lane] = acc0[m]; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg < M_VAL) { \
        const int c0 = n0 + lane; \
        if (c0 < N) { \
            const float d0 = D_base[c0]; \
            const float b0 = (B_base != 0) ? B_base[c0] : 0.0f; \
            float t0 = 0.0f; \
            _Pragma("unroll") for (int s = 0; s < 16; ++s) t0 += slm_part[s][sg][lane]; \
            C_base[(long)sg * N + c0] = intel_convert_bfloat16_as_ushort(fma(t0, d0, b0)); \
        } \
    } \
}

DEFINE_Q4_X4_DEC_PREROT_S16(qwen4_x4_dec_prerot_s16_m1, 1)
DEFINE_Q4_X4_DEC_PREROT_S16(qwen4_x4_dec_prerot_s16_m2, 2)
DEFINE_Q4_X4_DEC_PREROT_S16(qwen4_x4_dec_prerot_s16_m3, 3)
DEFINE_Q4_X4_DEC_PREROT_S16(qwen4_x4_dec_prerot_s16_m4, 4)
DEFINE_Q4_X4_DEC_PREROT_S16(qwen4_x4_dec_prerot_s16_m5, 5)
DEFINE_Q4_X4_DEC_PREROT_S16(qwen4_x4_dec_prerot_s16_m6, 6)
DEFINE_Q4_X4_DEC_PREROT_S16(qwen4_x4_dec_prerot_s16_m7, 7)
DEFINE_Q4_X4_DEC_PREROT_S16(qwen4_x4_dec_prerot_s16_m8, 8)

// Wave 4 D3-b: 32 cols/WG x 8 SGs/WG (Local=128) for N > 4096, K >= 1024 (gdn_in_proj, attn_qkvg_proj)
// Raises hardware thread occupancy from 56-63% -> 100% while keeping 2-col X reuse!
#define DEFINE_Q4_X4_DEC_PREROT_S8(NAME, M_VAL) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void NAME( \
    global const ushort* X_rot,  \
    global const uint*   W_base, \
    global const ushort* U_base, \
    global const float*  D_base, \
    global const float*  B_base, \
    global ushort*       C_base, \
    const int N, const int K     \
) { \
    local float slm_part[8][M_VAL][2][16]; \
    const int n0   = (int)get_group_id(0) * 32; \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int k8   = K >> 3; \
    const int n_blk = K >> 7; \
    float acc0[M_VAL], acc1[M_VAL]; \
    _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; } \
    for (int blk = sg; blk < n_blk; blk += 8) { \
        const int base = blk << 7; \
        ushort8 xr[M_VAL]; \
        _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
            xr[m] = intel_sub_group_block_read_us8(X_rot + (long)m * K + base); \
        } \
        _Pragma("unroll") for (int half_i = 0; half_i < 2; ++half_i) { \
            const int kb = blk * 2 + half_i; \
            uint w0[8], w1[8]; \
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0,      kb * 8), w0); \
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0 + 16, kb * 8), w1); \
            const uint u0 = q4_load_u4_safe(U_base, kb, N, n0,      lane); \
            const uint u1 = q4_load_u4_safe(U_base, kb, N, n0 + 16, lane); \
            _Pragma("unroll") for (int g = 0; g < 4; ++g) { \
                const float sc0 = (float)(((u0 >> (4 * g)) & 0xFu) + 1u); \
                const float sc1 = (float)(((u1 >> (4 * g)) & 0xFu) + 1u); \
                const uint w0a = w0[2 * g], w0b = w0[2 * g + 1]; \
                const uint w1a = w1[2 * g], w1b = w1[2 * g + 1]; \
                _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
                    const float xl = intel_convert_as_bfloat16_float(xr[m][half_i * 4 + g]); \
                    float d0, d1; \
                    q4_dot16_u4_pair_lane(xl, w0a, w0b, w1a, w1b, &d0, &d1); \
                    acc0[m] = fma(sc0, d0, acc0[m]); \
                    acc1[m] = fma(sc1, d1, acc1[m]); \
                } \
            } \
        } \
    } \
    _Pragma("unroll") for (int m = 0; m < M_VAL; ++m) { \
        slm_part[sg][m][0][lane] = acc0[m]; \
        slm_part[sg][m][1][lane] = acc1[m]; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg < M_VAL) { \
        const int c0 = n0 + lane, c1 = n0 + 16 + lane; \
        if (c0 < N) { \
            const float d0 = D_base[c0]; \
            const float b0 = (B_base != 0) ? B_base[c0] : 0.0f; \
            float t0 = slm_part[0][sg][0][lane] + slm_part[1][sg][0][lane] + slm_part[2][sg][0][lane] + slm_part[3][sg][0][lane] \
                     + slm_part[4][sg][0][lane] + slm_part[5][sg][0][lane] + slm_part[6][sg][0][lane] + slm_part[7][sg][0][lane]; \
            C_base[(long)sg * N + c0] = intel_convert_bfloat16_as_ushort(fma(t0, d0, b0)); \
        } \
        if (c1 < N) { \
            const float d1 = D_base[c1]; \
            const float b1 = (B_base != 0) ? B_base[c1] : 0.0f; \
            float t1 = slm_part[0][sg][1][lane] + slm_part[1][sg][1][lane] + slm_part[2][sg][1][lane] + slm_part[3][sg][1][lane] \
                     + slm_part[4][sg][1][lane] + slm_part[5][sg][1][lane] + slm_part[6][sg][1][lane] + slm_part[7][sg][1][lane]; \
            C_base[(long)sg * N + c1] = intel_convert_bfloat16_as_ushort(fma(t1, d1, b1)); \
        } \
    } \
}

DEFINE_Q4_X4_DEC_PREROT_S8(qwen4_x4_dec_prerot_s8_m1, 1)
DEFINE_Q4_X4_DEC_PREROT_S8(qwen4_x4_dec_prerot_s8_m2, 2)
DEFINE_Q4_X4_DEC_PREROT_S8(qwen4_x4_dec_prerot_s8_m3, 3)
DEFINE_Q4_X4_DEC_PREROT_S8(qwen4_x4_dec_prerot_s8_m4, 4)
// M_VAL <= 8: the S8 epilogue reduces one row per subgroup (8 subgroups).
DEFINE_Q4_X4_DEC_PREROT_S8(qwen4_x4_dec_prerot_s8_m5, 5)
DEFINE_Q4_X4_DEC_PREROT_S8(qwen4_x4_dec_prerot_s8_m6, 6)
DEFINE_Q4_X4_DEC_PREROT_S8(qwen4_x4_dec_prerot_s8_m7, 7)
DEFINE_Q4_X4_DEC_PREROT_S8(qwen4_x4_dec_prerot_s8_m8, 8)

// =========================================================================
// Wave 4 P1-b: one-WG parallel bucket scan. Writes the SAME Counts / Tiles / NTiles as
//   qwen4_moe_bucket_scan32 (one work-item, serial over B) for any B and tile_size.
//   Grid: (1, 1, 1), Local: (256, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_bucket_scan_par(
    global int* Counts,
    global int* Tiles,
    global int* NTiles,
    const int B,
    const int tile_size
) {
    local int sg_c[16];
    local int sg_t[16];
    local int carry_c;
    local int carry_t;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    if (lid == 0) { carry_c = 0; carry_t = 0; }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int base = 0; base < B; base += 256) {
        const int e = base + lid;
        const int c = (e < B) ? Counts[e] : 0;
        const int t = (c + tile_size - 1) / tile_size;
        const int c_in = sub_group_scan_inclusive_add(c);
        const int t_in = sub_group_scan_inclusive_add(t);
        if (lane == 15) { sg_c[sg] = c_in; sg_t[sg] = t_in; }
        barrier(CLK_LOCAL_MEM_FENCE);
        int c_pre = carry_c, t_pre = carry_t;
        for (int i = 0; i < sg; ++i) { c_pre += sg_c[i]; t_pre += sg_t[i]; }
        const int off   = c_pre + c_in - c;
        const int tbase = t_pre + t_in - t;
        if (e < B) {
            Counts[e] = off;
            for (int j = 0; j < t; ++j) {
                const int pos = j * tile_size;
                Tiles[3 * (tbase + j) + 0] = e;
                Tiles[3 * (tbase + j) + 1] = off + pos;
                Tiles[3 * (tbase + j) + 2] = min(tile_size, c - pos);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 255) { carry_c = off + c; carry_t = tbase + t; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) NTiles[0] = carry_t;
}

// =========================================================================
// Wave 4 D1-a: XeBit4 decode gate+up+SiLU over P routed pairs PLUS one shared-expert row per token.
//   Rows q <  P : routed pair q -> byte-for-byte the qwen4_moe_x4_gu_silu_prerot math.
//   Rows q >= P : shared expert of token m = q - P (sh_gate_up: same [K/8, 2I] gate|up layout).
//   Kills per layer: sh_gate_up linear + silu_mul + the separate FWHT of the shared act.
//   Grid: (ceil(I / 16), P + M, 1), Local: (64, 1, 1). OutAct: [P + M, I] BF16.
// =========================================================================
// Pure bitselect unpack: 16 x 4-bit weights -> 8 x (2 x BF16(16 + q)), q in [0..15]
// bf16(16 + q) = 0x4180 | (q << 3), offset = -24.0f (0xC1C0)
inline int8 q4m_unpack_k16_bf16_plus16(const uint wa, const uint wb) {
    const uint c   = 0x41804180u;
    const uint mlo = 0x00000078u;
    const uint mhi = 0x00780000u;
    return as_int8((uint8)(
        bitselect(bitselect(c, wa <<  3, mlo), wa << 11, mhi),
        bitselect(bitselect(c, wa >> 13, mlo), wa >>  5, mhi),
        bitselect(bitselect(c, wa >>  1, mlo), wa <<  7, mhi),
        bitselect(bitselect(c, wa >> 17, mlo), wa >>  9, mhi),
        bitselect(bitselect(c, wb <<  3, mlo), wb << 11, mhi),
        bitselect(bitselect(c, wb >> 13, mlo), wb >>  5, mhi),
        bitselect(bitselect(c, wb >>  1, mlo), wb <<  7, mhi),
        bitselect(bitselect(c, wb >> 17, mlo), wb >>  9, mhi)
    ));
}

// Wave 5 Shared-Folded 4-SG XeBit4 MoE Gate+Up+SiLU via BF16 XMX dpas.8x1 (128-GRF, 0-spill, 1-wave B70!)
//   4 SGs (ks = 0..3, blk = ks, ks+4, ...): 9 experts x 32 tiles x 4 SGs = 1152 SGs <= 2048 (ZERO tail wave!),
//   shares X_rot block reads and b_m24 DPAS across Gate & Up (2x fewer X reads, 1/3 fewer DPAS!).
//   Bit-for-bit M-invariant with qwen4_moe_x4_gu_silu_bf16_xmx_grp!
//   Grid: (ceil(I / 16), P + M, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_prerot_sh(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated)
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const uint*   Wsh,    // [K/8, 2*I] uint32   shared expert gate|up
    global const ushort* Ush,    // [K/64, 2*I] uint16
    global const float*  Dsh,    // [2*I] fp32
    global const float*  Bsh,    // [2*I] fp32 or 0
    global const int*    Ids,    // [P] expert id per routed pair
    global ushort*       OutAct, // [P + M, I] BF16
    const int I, const int K, const int E, const int in_div, const int P
) {
    local float slm_part[4][2][16];
    const int n0    = (int)get_group_id(0) * 16;
    const int q     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id(); // 0..3
    const int lane  = (int)get_sub_group_local_id();
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2    = 2 * I;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    global const uint*   We;
    global const ushort* Ue;
    global const float*  De;
    global const float*  Be;
    int in_row;
    if (q < P) {
        const int e = Ids[q];
        if (e < 0 || e >= E) {
            if (sg == 0 && col_g < I) OutAct[(long)q * I + col_g] = (ushort)0;
            return;
        }
        in_row = q / in_div;
        We = W + (long)e * k8 * N2;
        Ue = U + (long)e * k64 * N2;
        De = D + (long)e * N2;
        Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
    } else {
        in_row = q - P;
        We = Wsh; Ue = Ush; De = Dsh; Be = Bsh;
    }

    global const ushort* xr  = X_rot + (long)in_row * K;
    global const ushort* upg = Ue + (long)(sg * 2) * N2 + n0;
    global const ushort* upu = upg + I;
    const long u_stride      = (long)(8 * N2);
    const int8 b_m24         = (int8)(0xC1C0C1C0);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = sg; blk < n_blk; blk += 4) {
        const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint wg[8], wu[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(n0,     kb * 8), wg);
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(I + n0, kb * 8), wu);
            const uint ug = (n0 + 16 <= I)
                ? (uint)intel_sub_group_block_read_us(upg + half_i * N2)
                : ((col_g < I) ? (uint)upg[half_i * N2 + lane] : 0u);
            const uint uu = (n0 + 16 <= I)
                ? (uint)intel_sub_group_block_read_us(upu + half_i * N2)
                : ((col_g < I) ? (uint)upu[half_i * N2 + lane] : 0u);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const short a  = as_short(xraw[half_i * 4 + g]);
                const float x0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
                const float dg = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_k16_bf16_plus16(wg[2 * g], wg[2 * g + 1]), x0);
                acc_g = fma((float)(((ug >> (4 * g)) & 0xFu) + 1u), dg, acc_g);
                const float du = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_k16_bf16_plus16(wu[2 * g], wu[2 * g + 1]), x0);
                acc_u = fma((float)(((uu >> (4 * g)) & 0xFu) + 1u), du, acc_u);
            }
        }
        upg += u_stride;
        upu += u_stride;
    }

    slm_part[sg][0][lane] = acc_g;
    slm_part[sg][1][lane] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        const float tg = slm_part[0][0][lane] + slm_part[1][0][lane] + slm_part[2][0][lane] + slm_part[3][0][lane];
        const float tu = slm_part[0][1][lane] + slm_part[1][1][lane] + slm_part[2][1][lane] + slm_part[3][1][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act;
        if (q >= P) {
            g_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(g_val));
            u_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(u_val));
            act = (g_val / (1.0f + exp(-g_val))) * u_val;
        } else {
            act = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        }
        OutAct[(long)q * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// =========================================================================
// Wave 5 Shared-Folded (top_k+1)-SG XeBit4 MoE Down + Weighted Reduce + Shared Add via BF16 XMX dpas.8x1 (128-GRF, 0-spill!)
//   1 SG per expert (SG 0 = shared, SG 1..top_k = routed 0..top_k-1): 128 WGs x 9 SGs = 1152 SGs (1 wave, 0 idle SGs!).
//   Accumulates blk < n_half in acc0 and blk >= n_half in acc1, then tot = acc0 + acc1 ->
//   100% bit-for-bit M-invariant with qwen4_moe_x4_down_bf16_xmx_grp!
//   Grid: (ceil(N / 16), M, 1), Local: (16 * (top_k + 1), 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_red_prerot_sh(
    global const ushort* Act_rot, // [P + M, K] BF16 rotated (rows >= P: shared act per token)
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const uint*   Wsh,     // [K/8, N] uint32   shared expert down
    global const ushort* Ush,     // [K/64, N] uint16
    global const float*  Dsh,     // [N] fp32
    global const float*  Bsh,     // [N] fp32 or 0
    global const int*    Ids,     // [M, top_k]
    global const float*  Weights, // [M, top_k]
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E, const int P, const int top_k
) {
    local float slm_out[Q4_TOPK_MAX + 1][16]; // [0]=shared, [1..top_k]=routed (272 B!)
    const int n0    = (int)get_group_id(0) * 16;
    const int m     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id(); // 0 = shared, 1..top_k = routed k-1
    const int lane  = (int)get_sub_group_local_id();
    const int col   = n0 + lane;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;
    const int n_half = (n_blk >= 2) ? ((n_blk + 1) >> 1) : n_blk;

    float out_v = 0.0f;
    if (n0 < N && sg <= top_k) {
        const bool sh = (sg == 0);
        int e = -1;
        int p_row;
        bool valid = true;
        global const uint*   We;
        global const ushort* Ue;
        global const float*  De;
        global const float*  Be;
        if (sh) {
            p_row = P + m;
            We = Wsh; Ue = Ush; De = Dsh; Be = Bsh;
        } else {
            p_row = m * top_k + (sg - 1);
            e = Ids[p_row];
            valid = (e >= 0 && e < E);
            We = valid ? (W + (long)e * k8 * N) : Wsh;
            Ue = valid ? (U + (long)e * k64 * N) : Ush;
            De = valid ? (D + (long)e * N) : Dsh;
            Be = (valid && Bias != 0) ? (Bias + (long)e * N) : (global const float*)0;
        }
        if (valid) {
            global const ushort* xr = Act_rot + (long)p_row * K;
            global const ushort* up = Ue + n0;
            const long u_stride     = (long)(2 * N);
            const int8 b_m24        = (int8)(0xC1C0C1C0);
            float acc0 = 0.0f, acc1 = 0.0f;
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = 0; blk < n_blk; ++blk) {
                const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
                float a_blk = (blk >= n_half) ? acc1 : acc0;
                #pragma unroll
                for (int half_i = 0; half_i < 2; ++half_i) {
                    const int kb = blk * 2 + half_i;
                    uint w[8];
                    intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
                    const uint u4 = (n0 + 16 <= N)
                        ? (uint)intel_sub_group_block_read_us(up + half_i * N)
                        : ((col < N) ? (uint)up[half_i * N + lane] : 0u);
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const short a = as_short(xraw[half_i * 4 + g]);
                        float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
                        d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_k16_bf16_plus16(w[2 * g], w[2 * g + 1]), d);
                        a_blk = fma((float)(((u4 >> (4 * g)) & 0xFu) + 1u), d, a_blk);
                    }
                }
                if (blk >= n_half) acc1 = a_blk; else acc0 = a_blk;
                up += u_stride;
            }
            if (col < N) {
                const float tot = acc0 + acc1;
                const float b   = (Be != 0) ? Be[col] : 0.0f;
                out_v = intel_convert_as_bfloat16_float(
                    intel_convert_bfloat16_as_ushort(fma(tot, De[col], b)));
            }
        }
    }
    slm_out[sg][lane] = out_v;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int p_row = m * top_k + k;
            const int e     = Ids[p_row];
            if (e >= 0 && e < E) {
                sum = fma(slm_out[k + 1][lane], Weights[p_row], sum);
            }
        }
        Out[(long)m * N + col] = intel_convert_bfloat16_as_ushort(fma(slm_out[0][lane], ShGate[m], sum));
    }
}

// =========================================================================
// Grouped XeBit4 verify MoE (M = 2..8, any top_k <= 16): read each UNIQUE routed expert's weights once.
//   At M = 8 and top_k = 8 the 64 routed pairs hit ~22-28 unique experts, so the _sh kernels read ~2.5x
//   the weight bytes they need. Every token's FP32 chain below is the _sh chain: same blocks, same fma
//   order, same partial-sum order, same epilogue expressions. So a row's result does not depend
//   on which kernel or which M computed it (greedy K=0 == K=7 parity).
//
//   The group table is [3 * gs] int32 with stride gs >= P = M * top_k:
//     gs = 64 for the Qwen4-35B-A3B geometry (top_k = 8: P <= 64; the fused router writes this layout),
//     gs = 128 for any other geometry (M <= 8 and top_k <= 16: P <= 128; Flash-Next top_k = 10: P <= 80).
//   Every grouped kernel takes (top_k, gs) as runtime arguments: top_k = 8, gs = 64 reproduces the
//   original expressions.
// =========================================================================
#define Q4_GRP_PAIRS_MAX 128   // M(8) * top_k(16): largest P and largest group-table stride
#define Q4_GRP_TOPK_MAX  16    // slot id is 4 bits, so top_k <= 16

// Compacts the P = top_k*M routed pairs into unique experts, in first-occurrence order.
//   Grp[u]          expert id of group u, or -1 for u >= U (U = unique valid experts)
//   Grp[gs + u]     bitmask of the tokens routed to it
//   Grp[2*gs + u]   top-k slot of each token, 4 bits per token
// Ids outside [0, E) join no group. A token never routes to the same expert twice.
// Grid: (1, 1, 1), Local: (gs, 1, 1) with P <= gs <= Q4_GRP_PAIRS_MAX.
kernel void qwen4_moe_group_m8(
    global const int* Ids,  // [P]
    global int*       Grp,  // [3 * gs]
    const int P, const int E, const int top_k
) {
    local int s_e[Q4_GRP_PAIRS_MAX];
    local int s_lead[Q4_GRP_PAIRS_MAX];
    const int gs = (int)get_local_size(0);
    const int q = (int)get_local_id(0);
    int e = -1;
    if (q < P) {
        const int id = Ids[q];
        e = (id >= 0 && id < E) ? id : -1;
    }
    s_e[q] = e;
    barrier(CLK_LOCAL_MEM_FENCE);
    int lead = (e >= 0) ? 1 : 0;
    for (int j = 0; j < q; ++j) {
        if (s_e[j] == e) lead = 0;
    }
    s_lead[q] = lead;
    barrier(CLK_LOCAL_MEM_FENCE);
    int u = 0, n_groups = 0;
    for (int j = 0; j < gs; ++j) {
        n_groups += s_lead[j];
        if (j < q) u += s_lead[j];
    }
    if (lead) {
        uint mask = 0u, slot = 0u;
        for (int j = q; j < P; ++j) {
            if (s_e[j] == e) {
                const int t = j / top_k;
                mask |= 1u << t;
                slot |= (uint)(j - t * top_k) << (4 * t);
            }
        }
        Grp[u] = e;
        Grp[gs + u] = (int)mask;
        Grp[2 * gs + u] = (int)slot;
    }
    if (q >= n_groups) {
        Grp[q] = -1;
        Grp[gs + q] = 0;
        Grp[2 * gs + q] = 0;
    }
}

// Compacts P = top_k*M (M <= 16, top_k <= 16, P <= 256) routed pairs into unique experts.
//   Grp[u]          expert id of group u, or -1 for u >= U
//   Grp[gs + u]     bitmask of tokens 0..15 routed to it
//   Grp[2*gs + u]   top-k slot of tokens 0..7 (4 bits per token)
//   Grp[3*gs + u]   top-k slot of tokens 8..15 (4 bits per token)
// Grid: (1, 1, 1), Local: (gs, 1, 1) with P <= gs <= 256.
#define Q4_GRP16_PAIRS_MAX 256
kernel void qwen4_moe_group_m16(
    global const int* Ids,  // [P]
    global int*       Grp,  // [4 * gs]
    const int P, const int E, const int top_k
) {
    local int s_e[Q4_GRP16_PAIRS_MAX];
    local int s_lead[Q4_GRP16_PAIRS_MAX];
    const int gs = (int)get_local_size(0);
    const int q = (int)get_local_id(0);
    int e = -1;
    if (q < P) {
        const int id = Ids[q];
        e = (id >= 0 && id < E) ? id : -1;
    }
    s_e[q] = e;
    barrier(CLK_LOCAL_MEM_FENCE);
    int lead = (e >= 0) ? 1 : 0;
    for (int j = 0; j < q; ++j) {
        if (s_e[j] == e) lead = 0;
    }
    s_lead[q] = lead;
    barrier(CLK_LOCAL_MEM_FENCE);
    int u = 0, n_groups = 0;
    for (int j = 0; j < gs; ++j) {
        n_groups += s_lead[j];
        if (j < q) u += s_lead[j];
    }
    if (lead) {
        uint mask = 0u, slot_lo = 0u, slot_hi = 0u;
        for (int j = q; j < P; ++j) {
            if (s_e[j] == e) {
                const int t = j / top_k;
                const uint sl = (uint)(j - t * top_k);
                mask |= 1u << t;
                if (t < 8) slot_lo |= sl << (4 * t);
                else       slot_hi |= sl << (4 * (t - 8));
            }
        }
        Grp[u]          = e;
        Grp[gs + u]     = (int)mask;
        Grp[2 * gs + u] = (int)slot_lo;
        Grp[3 * gs + u] = (int)slot_hi;
    }
    if (q >= n_groups) {
        Grp[q]          = -1;
        Grp[gs + q]     = 0;
        Grp[2 * gs + q] = 0;
        Grp[3 * gs + q] = 0;
    }
}

// Global M = 17..32 grouped MoE table (top_k <= 8, P <= 256 pairs, 1 WG of 256 threads).
// Output layout [6 * gs]:
//   [0*gs + u] = expert id e (or -1)
//   [1*gs + u] = uint32 bitmask of tokens t in [0..31] routed to e
//   [2*gs + u] = 4-bit top-k slots for tokens  0.. 7
//   [3*gs + u] = 4-bit top-k slots for tokens  8..15
//   [4*gs + u] = 4-bit top-k slots for tokens 16..23
//   [5*gs + u] = 4-bit top-k slots for tokens 24..31
kernel void qwen4_moe_group_m32(
    global const int* Ids,  // [P]
    global int*       Grp,  // [6 * gs]
    const int P, const int E, const int top_k
) {
    local int s_e[256];
    local int s_lead[256];
    const int gs = (int)get_local_size(0);
    const int q  = (int)get_local_id(0);
    int e = -1;
    if (q < P) {
        const int id = Ids[q];
        e = (id >= 0 && id < E) ? id : -1;
    }
    s_e[q] = e;
    barrier(CLK_LOCAL_MEM_FENCE);
    int lead = (e >= 0) ? 1 : 0;
    for (int j = 0; j < q; ++j) {
        if (s_e[j] == e) lead = 0;
    }
    s_lead[q] = lead;
    barrier(CLK_LOCAL_MEM_FENCE);
    int u = 0, n_groups = 0;
    for (int j = 0; j < gs; ++j) {
        n_groups += s_lead[j];
        if (j < q) u += s_lead[j];
    }
    if (lead) {
        uint mask = 0u, slot0 = 0u, slot1 = 0u, slot2 = 0u, slot3 = 0u;
        for (int j = q; j < P; ++j) {
            if (s_e[j] == e) {
                const int t = j / top_k;
                const uint sl = (uint)(j - t * top_k);
                mask |= 1u << t;
                if (t < 8)       slot0 |= sl << (4 * t);
                else if (t < 16) slot1 |= sl << (4 * (t - 8));
                else if (t < 24) slot2 |= sl << (4 * (t - 16));
                else             slot3 |= sl << (4 * (t - 24));
            }
        }
        Grp[u]          = e;
        Grp[gs + u]     = (int)mask;
        Grp[2 * gs + u] = (int)slot0;
        Grp[3 * gs + u] = (int)slot1;
        Grp[4 * gs + u] = (int)slot2;
        Grp[5 * gs + u] = (int)slot3;
    }
    if (q >= n_groups) {
        Grp[q]          = -1;
        Grp[gs + q]     = 0;
        Grp[2 * gs + q] = 0;
        Grp[3 * gs + q] = 0;
        Grp[4 * gs + q] = 0;
        Grp[5 * gs + q] = 0;
    }
}

// The 16 nibbles of one (wa, wb) word pair as floats, in q4_dot16_u4_pair_lane's lane order.
inline void q4_unpack16_f(const uint wa, const uint wb, float wf[16]) {
    wf[0]  = (float)( wa        & 0xFu); wf[1]  = (float)((wa >>  8) & 0xFu);
    wf[2]  = (float)((wa >> 16) & 0xFu); wf[3]  = (float)((wa >> 24) & 0xFu);
    wf[4]  = (float)((wa >>  4) & 0xFu); wf[5]  = (float)((wa >> 12) & 0xFu);
    wf[6]  = (float)((wa >> 20) & 0xFu); wf[7]  = (float)((wa >> 28) & 0xFu);
    wf[8]  = (float)( wb        & 0xFu); wf[9]  = (float)((wb >>  8) & 0xFu);
    wf[10] = (float)((wb >> 16) & 0xFu); wf[11] = (float)((wb >> 24) & 0xFu);
    wf[12] = (float)((wb >>  4) & 0xFu); wf[13] = (float)((wb >> 12) & 0xFu);
    wf[14] = (float)((wb >> 20) & 0xFu); wf[15] = (float)((wb >> 28) & 0xFu);
}

// One token's 16-k dot against unpacked weights: the s chain of q4_dot16_u4_pair_lane.
inline float q4_dot16_f(const float xl, const float wf[16]) {
    const float xsum = sub_group_reduce_add(xl);
    float s = -8.0f * xsum;
    #pragma unroll
    for (int j = 0; j < 16; ++j) s = fma(sub_group_broadcast(xl, j), wf[j], s);
    return s;
}

// Grouped gate+up+SiLU. WG = 16 columns x one group u.
//   u <  P: routed group Grp[u] (the WG exits when it is -1); output row t*top_k + slot.
//   u == P: the shared expert for all M tokens; output row P + t.
//   SG s < 4 accumulates the gate over blk = s, s+4, ...; SG s+4 the up over the same blocks,
//   which is the per-row chain and partial order of qwen4_moe_x4_gu_silu_prerot_sh.
// Grid: (ceil(I / 16), P + 1, 1) with P = M * top_k, Local: (128, 1, 1). OutAct: [P + M, I] BF16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_prerot_grp(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated)
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const uint*   Wsh,    // [K/8, 2*I] uint32   shared expert gate|up
    global const ushort* Ush,    // [K/64, 2*I] uint16
    global const float*  Dsh,    // [2*I] fp32
    global const float*  Bsh,    // [2*I] fp32 or 0
    global const int*    Grp,    // [3 * gs] from qwen4_moe_group_m8
    global ushort*       OutAct, // [P + M, I] BF16
    const int I, const int K, const int M, const int top_k, const int gs
) {
    local float slm_part[4][2][8][16];
    const int P    = M * top_k;
    const int n0   = (int)get_group_id(0) * 16;
    const int u    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;
    const int N2  = 2 * I;
    const int k8  = K >> 3;
    const int k64 = K >> 6;

    global const uint*   We;
    global const ushort* Ue;
    global const float*  De;
    global const float*  Be;
    uint mask, slot;
    if (u < P) {
        const int e = Grp[u];
        if (e < 0) return;
        mask = (uint)Grp[gs + u];
        slot = (uint)Grp[2 * gs + u];
        We = W + (long)e * k8 * N2;
        Ue = U + (long)e * k64 * N2;
        De = D + (long)e * N2;
        Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
    } else {
        mask = (1u << M) - 1u;
        slot = 0u;
        We = Wsh; Ue = Ush; De = Dsh; Be = Bsh;
    }
    const int cw = is_up * I + n0;

    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    const int n_blk = K >> 7;
    for (int blk = ks; blk < n_blk; blk += 4) {
        #pragma unroll 1
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = q4_load_u4_safe(Ue, kb, N2, cw, lane);
            ushort4 xv[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if ((mask >> t) & 1u) xv[t] = intel_sub_group_block_read_us4(X_rot + (long)t * K + kb * 64);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sc = (float)(((u4 >> (4 * g)) & 0xFu) + 1u);
                float wf[16];
                q4_unpack16_f(w[2 * g], w[2 * g + 1], wf);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if ((mask >> t) & 1u) {
                        const float xl = intel_convert_as_bfloat16_float(xv[t][g]);
                        acc[t] = fma(sc, q4_dot16_f(xl, wf), acc[t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][t][lane] = acc[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int t = sg;
    const int col_g = n0 + lane;
    if (((mask >> t) & 1u) && col_g < I) {
        const int col_u = I + col_g;
        float tg = slm_part[0][0][t][lane] + slm_part[1][0][t][lane] + slm_part[2][0][t][lane] + slm_part[3][0][t][lane];
        float tu = slm_part[0][1][t][lane] + slm_part[1][1][t][lane] + slm_part[2][1][t][lane] + slm_part[3][1][t][lane];
        float bg = (Be != 0) ? Be[col_g] : 0.0f;
        float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act;
        int row;
        if (u >= P) {
            g_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(g_val));
            u_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(u_val));
            act = (g_val / (1.0f + exp(-g_val))) * u_val;
            row = P + t;
        } else {
            act = (g_val / (1.0f + native_exp(-g_val))) * u_val;
            row = t * top_k + (int)((slot >> (4 * t)) & 0xFu);
        }
        OutAct[(long)row * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// Grouped down + weighted top-k reduce + shared-expert down. WG = 16 columns, all groups.
//   SG 0..top_k-1 first run the shared expert split of qwen4_moe_x4_down_red_prerot_sh (kb = sg, sg+top_k, ...)
//   for every token, so the shared partial sums and their order match _sh for every top_k. Routed groups
//   then go to SGs in claim order: SG top_k..15 start on groups 0..15-top_k, the rest come from an SLM
//   counter (top_k = 8: SG 8..15 start on groups 0..7, as before). Each routed token keeps the _sh
//   full-K chain. Values meet in SLM and SG t sums token t in slot order 0..top_k-1, as the _sh kernel does.
// Grid: (ceil(N / 16), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_red_prerot_grp(
    global const ushort* Act_rot, // [P + M, K] BF16 rotated (rows >= P: shared act per token)
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const uint*   Wsh,     // [K/8, N] uint32   shared expert down
    global const ushort* Ush,     // [K/64, N] uint16
    global const float*  Dsh,     // [N] fp32
    global const float*  Bsh,     // [N] fp32 or 0
    global const int*    Grp,     // [3 * gs] from qwen4_moe_group_m8
    global const float*  Weights, // [M, top_k]
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int M, const int top_k, const int gs
) {
    local float slm_val[8][Q4_GRP_TOPK_MAX][16];  // [token][top-k slot][lane]; stays 0 for invalid pairs
    local float slm_sh[8][Q4_GRP_TOPK_MAX][16];   // [token][shared K-split SG][lane]
    local int   s_next;
    const int P    = M * top_k;
    const int n0   = (int)get_group_id(0) * 16;
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col  = n0 + lane;
    const int k8   = K >> 3;
    const int k64  = K >> 6;

    for (int i = lid; i < 8 * Q4_GRP_TOPK_MAX * 16; i += 256) ((local float*)slm_val)[i] = 0.0f;
    if (lid == 0) s_next = 16 - top_k;
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[8];
    ushort4 xv[8];
    int u;
    if (sg < top_k) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int kb = sg; kb < k64; kb += top_k) {
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)Wsh, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
            const uint u4 = q4_load_u4_safe(Ush, kb, N, n0, lane);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < M) xv[t] = intel_sub_group_block_read_us4(Act_rot + (long)(P + t) * K + kb * 64);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sc = (float)(((u4 >> (4 * g)) & 0xFu) + 1u);
                float wf[16];
                q4_unpack16_f(w[2 * g], w[2 * g + 1], wf);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < M) {
                        const float xl = intel_convert_as_bfloat16_float(xv[t][g]);
                        acc[t] = fma(sc, q4_dot16_f(xl, wf), acc[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) slm_sh[t][sg][lane] = acc[t];
        int nu = 0;
        if (lane == 0) nu = atomic_inc(&s_next);
        u = sub_group_broadcast(nu, 0);
    } else {
        u = sg - top_k;
    }

    while (u < P) {
        const int e = Grp[u];
        if (e < 0) break;
        const uint mask = (uint)Grp[gs + u];
        const uint slot = (uint)Grp[2 * gs + u];
        global const uint*   We = W + (long)e * k8 * N;
        global const ushort* Ue = U + (long)e * k64 * N;
        global const float*  De = D + (long)e * N;
        global const float*  Be = (Bias != 0) ? (Bias + (long)e * N) : Bias;

        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int kb = 0; kb < k64; ++kb) {
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
            const uint u4 = q4_load_u4_safe(Ue, kb, N, n0, lane);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if ((mask >> t) & 1u) {
                    const int p = t * top_k + (int)((slot >> (4 * t)) & 0xFu);
                    xv[t] = intel_sub_group_block_read_us4(Act_rot + (long)p * K + kb * 64);
                }
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sc = (float)(((u4 >> (4 * g)) & 0xFu) + 1u);
                float wf[16];
                q4_unpack16_f(w[2 * g], w[2 * g + 1], wf);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if ((mask >> t) & 1u) {
                        const float xl = intel_convert_as_bfloat16_float(xv[t][g]);
                        acc[t] = fma(sc, q4_dot16_f(xl, wf), acc[t]);
                    }
                }
            }
        }
        const float de = (col < N) ? De[col] : 0.0f;
        const float b  = (Be != 0 && col < N) ? Be[col] : 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if ((mask >> t) & 1u) {
                const int k = (int)((slot >> (4 * t)) & 0xFu);
                const float out_e = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(fma(acc[t], de, b)));
                slm_val[t][k][lane] = out_e * Weights[t * top_k + k];
            }
        }
        int nu = 0;
        if (lane == 0) nu = atomic_inc(&s_next);
        u = sub_group_broadcast(nu, 0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < M && col < N) {
        const int t = sg;
        float sum = slm_val[t][0][lane];
        for (int k = 1; k < top_k; ++k) sum += slm_val[t][k][lane];   // left-to-right: the _sh order
        float tsh = slm_sh[t][0][lane];
        for (int k = 1; k < top_k; ++k) tsh += slm_sh[t][k][lane];    // left-to-right: the _sh order
        float bsh = (Bsh != 0) ? Bsh[col] : 0.0f;
        float out_sh = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(fma(tsh, Dsh[col], bsh)));
        Out[(long)t * N + col] = intel_convert_bfloat16_as_ushort(sum + out_sh * ShGate[t]);
    }
}

// =========================================================================

// Wave 2A: Grouped routed-only XeBit4 down-projection + fused INT8 shared-expert add (128-GRF, 0-spill, M=2..8 M-invariant).
// All 16 subgroups process unique routed experts from Grp[] (2x subgroup parallelism vs _grp), then add ShOut * ShGate.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_red_prerot_grp_routed(
    global const ushort* Act_rot, // [P, K] BF16 rotated routed activations
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const ushort* ShOut,   // [M, N] BF16 precomputed shared expert output
    global const int*    Grp,     // [3 * gs] from qwen4_moe_group_m8
    global const float*  Weights, // [M, top_k]
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int M, const int top_k, const int gs
) {
    local float slm_val[8][Q4_GRP_TOPK_MAX][16];  // [token][top-k slot][lane]; stays 0 for invalid pairs
    local int   s_next;
    const int P    = M * top_k;
    const int n0   = (int)get_group_id(0) * 16;
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col  = n0 + lane;
    const int k8   = K >> 3;
    const int k64  = K >> 6;

    for (int i = lid; i < 8 * Q4_GRP_TOPK_MAX * 16; i += 256) ((local float*)slm_val)[i] = 0.0f;
    if (lid == 0) s_next = 16;
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[8];
    ushort4 xv[8];
    int u = sg;

    while (u < P) {
        const int e = Grp[u];
        if (e < 0) break;
        const uint mask = (uint)Grp[gs + u];
        const uint slot = (uint)Grp[2 * gs + u];
        global const uint*   We = W + (long)e * k8 * N;
        global const ushort* Ue = U + (long)e * k64 * N;
        global const float*  De = D + (long)e * N;
        global const float*  Be = (Bias != 0) ? (Bias + (long)e * N) : Bias;

        #pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for (int kb = 0; kb < k64; ++kb) {
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
            const uint u4 = q4_load_u4_safe(Ue, kb, N, n0, lane);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if ((mask >> t) & 1u) {
                    const int p = t * top_k + (int)((slot >> (4 * t)) & 0xFu);
                    xv[t] = intel_sub_group_block_read_us4(Act_rot + (long)p * K + kb * 64);
                }
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sc = (float)(((u4 >> (4 * g)) & 0xFu) + 1u);
                float wf[16];
                q4_unpack16_f(w[2 * g], w[2 * g + 1], wf);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if ((mask >> t) & 1u) {
                        const float xl = intel_convert_as_bfloat16_float(xv[t][g]);
                        acc[t] = fma(sc, q4_dot16_f(xl, wf), acc[t]);
                    }
                }
            }
        }
        const float de = (col < N) ? De[col] : 0.0f;
        const float b  = (Be != 0 && col < N) ? Be[col] : 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if ((mask >> t) & 1u) {
                const int k = (int)((slot >> (4 * t)) & 0xFu);
                const float out_e = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(fma(acc[t], de, b)));
                slm_val[t][k][lane] = out_e * Weights[t * top_k + k];
            }
        }
        int nu = 0;
        if (lane == 0) nu = atomic_inc(&s_next);
        u = sub_group_broadcast(nu, 0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < M && col < N) {
        const int t = sg;
        float sum = slm_val[t][0][lane];
        for (int k = 1; k < top_k; ++k) sum += slm_val[t][k][lane];   // left-to-right: the _sh order
        float out_sh = intel_convert_as_bfloat16_float(ShOut[(long)t * N + col]);
        Out[(long)t * N + col] = intel_convert_bfloat16_as_ushort(sum + out_sh * ShGate[t]);
    }
}

// Native Xe2 Xe2 Native BF16 XMX DPAS Grouped MoE (128-GRF, 0-spill, M=1..8 M-invariant!)
//   Consumes pre-rotated BF16 X_rot / Act_rot directly (ZERO activation quantization,
//   reuses k_fwht128_bf16_!). Each 4-bit nibble q in [0..15] maps branchlessly to
//   BF16(16 + q) = 0x4180 | (q << 3) and subtracts 24 * sum(x) via b_m24 = 0xC1C0C1C0:
//     acc += (u + 1) * (X @ (16 + q) + X @ (-24)) = (u + 1) * (X @ (q - 8)).
// =========================================================================
// Wave 5 Shared-Folded Grouped BF16 XMX Gate+Up+SiLU (128-GRF, 0-spill, ~510 GB/s!)
//   SG 0..3 = Gate (blk = ks, ks+4, ...), SG 4..7 = Up (same K-split), hoisted U pointer, 4 KiB SLM.
//   Bit-for-bit M-invariant with M=1 qwen4_moe_x4_gu_silu_prerot_sh!
// Grid: (ceil(I / 16), P + 1, 1) with P = M * top_k, Local: (128, 1, 1). OutAct: [P + M, I] BF16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_bf16_xmx_grp(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated)
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const uint*   Wsh,    // [K/8, 2*I] uint32   shared expert gate|up
    global const ushort* Ush,    // [K/64, 2*I] uint16
    global const float*  Dsh,    // [2*I] fp32
    global const float*  Bsh,    // [2*I] fp32 or 0
    global const int*    Grp,    // [3 * gs] from qwen4_moe_group_m8
    global ushort*       OutAct, // [P + M, I] BF16
    const int I, const int K, const int M, const int top_k, const int gs
) {
    local float slm_part[4][2][8][16]; // 4 KiB
    const int P     = M * top_k;
    const int n0    = (int)get_group_id(0) * 16;
    const int u     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;
    const int N2    = 2 * I;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    global const uint*   We;
    global const ushort* Ue;
    int e = -1;
    uint mask, slot;
    if (u == 0) {
        mask = (1u << M) - 1u;
        slot = 0u;
        We = Wsh;
        Ue = Ush;
    } else {
        const int gu = u - 1;
        e = Grp[gu];
        if (e < 0) return;
        mask = (uint)Grp[gs + gu];
        slot = (uint)Grp[2 * gs + gu];
        We = W + (long)e * k8 * N2;
        Ue = U + (long)e * k64 * N2;
    }

    const int cw = is_up * I + n0;
    global const ushort* up = Ue + (long)(ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m24        = (int8)(0xC1C0C1C0);

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = (cw + 16 <= N2)
                ? (uint)intel_sub_group_block_read_us(up + half_i * N2)
                : ((cw + lane < N2) ? (uint)up[half_i * N2 + lane] : 0u);
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c(
                    (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + h2 * 32, 0), ab);
                const short8 a0 = as_short8(vload8(0, &ab[0]));
                const short8 a1 = as_short8(vload8(0, &ab[8]));
                const int g0    = h2 * 2;
                const int g1    = g0 + 1;
                float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f));
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4m_unpack_k16_bf16_plus16(w[2 * g0], w[2 * g0 + 1]), d0);
                acc = fma((float8)((float)(((u4 >> (4 * g0)) & 0xFu) + 1u)), d0, acc);
                float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f));
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4m_unpack_k16_bf16_plus16(w[2 * g1], w[2 * g1 + 1]), d1);
                acc = fma((float8)((float)(((u4 >> (4 * g1)) & 0xFu) + 1u)), d1, acc);
            }
        }
        up += u_stride;
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][t][lane] = acc[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int t = sg;
    const int col_g = n0 + lane;
    if (((mask >> t) & 1u) && col_g < I) {
        global const float* De = (u == 0) ? Dsh : (D + (long)e * N2);
        global const float* Be = (u == 0) ? Bsh : ((Bias != 0) ? (Bias + (long)e * N2) : Bias);
        const int col_u = I + col_g;
        const float tg = slm_part[0][0][t][lane] + slm_part[1][0][t][lane] + slm_part[2][0][t][lane] + slm_part[3][0][t][lane];
        const float tu = slm_part[0][1][t][lane] + slm_part[1][1][t][lane] + slm_part[2][1][t][lane] + slm_part[3][1][t][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act;
        int row;
        if (u == 0) {
            g_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(g_val));
            u_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(u_val));
            act = (g_val / (1.0f + exp(-g_val))) * u_val;
            row = P + t;
        } else {
            act = (g_val / (1.0f + native_exp(-g_val))) * u_val;
            row = t * top_k + (int)((slot >> (4 * t)) & 0xFu);
        }
        OutAct[(long)row * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// Wave 5 Shared-Folded Grouped BF16 XMX Down + Weighted Reduce + Shared Add (128-GRF, 0-spill!)
//   Contiguous half K-split (blk_start = ks*n_half), hoisted U pointer, deferred D/Bias after slm[0]+slm[1].
//   Bit-for-bit M-invariant with M=1 qwen4_moe_x4_down_red_prerot_sh!
// Grid: (ceil(N / 16), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_bf16_xmx_grp(
    global const ushort* Act_rot, // [P + M, K] BF16 rotated (rows >= P: shared act per token)
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const uint*   Wsh,     // [K/8, N] uint32   shared expert down
    global const ushort* Ush,     // [K/64, N] uint16
    global const float*  Dsh,     // [N] fp32
    global const float*  Bsh,     // [N] fp32 or 0
    global const int*    Grp,     // [3 * gs] from qwen4_moe_group_m8
    global const float*  Weights, // [M, top_k]
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int M, const int top_k, const int gs
) {
    local float slm_val[2][8][Q4_GRP_TOPK_MAX][16]; // 16 KiB
    local float slm_sh[2][8][16];                   // 1 KiB
    local int   slm_e[8][Q4_GRP_TOPK_MAX];          // 512 B (expert id per token/slot for deferred D/Bias)
    const int P     = M * top_k;
    const int n0    = (int)get_group_id(0) * 16;
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int col   = n0 + lane;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    #pragma unroll
    for (int i = 0; i < 2 * 8 * Q4_GRP_TOPK_MAX * 16 / 256; ++i) ((local float*)slm_val)[i * 256 + lid] = 0.0f;
    ((local float*)slm_sh)[lid] = 0.0f;
    if (lid < 8 * Q4_GRP_TOPK_MAX) ((local int*)slm_e)[lid] = -1;
    barrier(CLK_LOCAL_MEM_FENCE);

    int n_grp = 0;
    for (int idx = lane; idx < P; idx += 16) n_grp += (Grp[idx] >= 0) ? 1 : 0;
    n_grp = sub_group_reduce_add(n_grp);

    const int  k_splits = (n_blk >= 2) ? 2 : 1;
    const int  n_half   = (n_blk + 1) >> 1;
    const int  n_tasks  = (n_grp + 1) * k_splits;
    const long u_stride = (long)(2 * N);
    const int8 b_m24    = (int8)(0xC1C0C1C0);

    if (n0 < N) {
        __attribute__((opencl_unroll_hint(1)))
        for (int task = sg; task < n_tasks; task += 16) {
            const int item      = (k_splits == 2) ? (task >> 1) : task;
            const int ks        = (k_splits == 2) ? (task & 1)  : 0;
            const int blk_start = ks * n_half;
            const int blk_end   = (k_splits == 2 && ks == 0) ? n_half : n_blk;
            const bool sh       = (item == 0);

            int e = -1;
            uint mask, slot;
            global const uint*   We;
            global const ushort* Ue;
            if (sh) {
                mask = (1u << M) - 1u;
                slot = 0u;
                We = Wsh;
                Ue = Ush;
            } else {
                const int gu = item - 1;
                e = Grp[gu];
                mask = (uint)Grp[gs + gu];
                slot = (uint)Grp[2 * gs + gu];
                We = W + (long)e * k8 * N;
                Ue = U + (long)e * k64 * N;
            }
            global const ushort* up = Ue + (long)(blk_start * 2) * N + n0;

            float8 acc = (float8)(0.0f);
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = blk_start; blk < blk_end; ++blk) {
                #pragma unroll
                for (int half_i = 0; half_i < 2; ++half_i) {
                    const int kb = blk * 2 + half_i;
                    uint w[8];
                    intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
                    const uint u4 = (n0 + 16 <= N)
                        ? (uint)intel_sub_group_block_read_us(up + half_i * N)
                        : ((col < N) ? (uint)up[half_i * N + lane] : 0u);

                    short8 a0 = (short8)(0), a1 = (short8)(0), a2 = (short8)(0), a3 = (short8)(0);
                    if (sh) {
                        ushort ab[16];
                        intel_sub_group_2d_block_read_16b_8r16x2c(
                            (global void*)Act_rot, K * 2, P + M, K * 2, (int2)(kb * 64,      P), ab);
                        a0 = as_short8(vload8(0, &ab[0]));
                        a1 = as_short8(vload8(0, &ab[8]));
                        intel_sub_group_2d_block_read_16b_8r16x2c(
                            (global void*)Act_rot, K * 2, P + M, K * 2, (int2)(kb * 64 + 32, P), ab);
                        a2 = as_short8(vload8(0, &ab[0]));
                        a3 = as_short8(vload8(0, &ab[8]));
                    } else {
                        #define Q4M_LOAD_ACT_T(T, COMP)                                                             \
                            if ((mask >> (T)) & 1u) {                                                               \
                                const int p = (T) * top_k + (int)((slot >> (4 * (T))) & 0xFu);                      \
                                const ushort4 xv = intel_sub_group_block_read_us4(Act_rot + (long)p * K + kb * 64); \
                                a0.COMP = as_short(xv.s0); a1.COMP = as_short(xv.s1);                               \
                                a2.COMP = as_short(xv.s2); a3.COMP = as_short(xv.s3);                               \
                            }
                        Q4M_LOAD_ACT_T(0, s0); Q4M_LOAD_ACT_T(1, s1); Q4M_LOAD_ACT_T(2, s2); Q4M_LOAD_ACT_T(3, s3);
                        Q4M_LOAD_ACT_T(4, s4); Q4M_LOAD_ACT_T(5, s5); Q4M_LOAD_ACT_T(6, s6); Q4M_LOAD_ACT_T(7, s7);
                        #undef Q4M_LOAD_ACT_T
                    }

                    #define Q4M_DPAS_G(AVEC, WA, WB, SHF)                                                       \
                        {                                                                                       \
                            float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16((AVEC), b_m24, (float8)(0.0f)); \
                            d = intel_sub_group_bf16_bf16_matrix_mad_k16((AVEC), q4m_unpack_k16_bf16_plus16((WA), (WB)), d); \
                            acc = fma((float8)((float)(((u4 >> (SHF)) & 0xFu) + 1u)), d, acc);                  \
                        }
                    Q4M_DPAS_G(a0, w[0], w[1],  0);
                    Q4M_DPAS_G(a1, w[2], w[3],  4);
                    Q4M_DPAS_G(a2, w[4], w[5],  8);
                    Q4M_DPAS_G(a3, w[6], w[7], 12);
                    #undef Q4M_DPAS_G
                }
                up += u_stride;
            }

            if (sh) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < M) slm_sh[ks][t][lane] = acc[t];
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if ((mask >> t) & 1u) {
                        const int k = (int)((slot >> (4 * t)) & 0xFu);
                        slm_val[ks][t][k][lane] = acc[t];
                        if (ks == 0 && lane == 0) slm_e[t][k] = e;
                    }
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < M && col < N) {
        const int t = sg;
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int e = slm_e[t][k];
            if (e >= 0) {
                const float tot   = slm_val[0][t][k][lane] + slm_val[1][t][k][lane];
                const float b     = (Bias != 0) ? Bias[(long)e * N + col] : 0.0f;
                const float out_e = intel_convert_as_bfloat16_float(
                    intel_convert_bfloat16_as_ushort(fma(tot, D[(long)e * N + col], b)));
                sum = fma(out_e, Weights[t * top_k + k], sum);
            }
        }
        const float tot_sh = slm_sh[0][t][lane] + slm_sh[1][t][lane];
        const float bsh    = (Bsh != 0) ? Bsh[col] : 0.0f;
        const float out_sh = intel_convert_as_bfloat16_float(
            intel_convert_bfloat16_as_ushort(fma(tot_sh, Dsh[col], bsh)));
        Out[(long)t * N + col] = intel_convert_bfloat16_as_ushort(fma(out_sh, ShGate[t], sum));
    }
}

// Wave 5b Single-Pass M=9..16 Shared-Folded Grouped BF16 XMX Gate+Up+SiLU (128-GRF, 0-spill!)
//   Reads each unique routed expert (and shared expert u==0) W4 tile ONCE across both 8-row halves,
//   skipping inactive halves via (mask & 0xFFu) / (mask >> 8). Bit-exact M-invariant with M=1 _sh!
// Grid: (ceil(I / 16), P + 1, 1) with P = M * top_k, Local: (128, 1, 1). OutAct: [P + M, I] BF16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_bf16_xmx_grp_m16(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated)
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const uint*   Wsh,    // [K/8, 2*I] uint32   shared expert gate|up
    global const ushort* Ush,    // [K/64, 2*I] uint16
    global const float*  Dsh,    // [2*I] fp32
    global const float*  Bsh,    // [2*I] fp32 or 0
    global const int*    Grp,    // [4 * gs] from qwen4_moe_group_m16
    global ushort*       OutAct, // [P + M, I] BF16
    const int I, const int K, const int M, const int top_k, const int gs
) {
    local float slm_part[4][2][16][16]; // 8 KiB
    const int P     = M * top_k;
    const int n0    = (int)get_group_id(0) * 16;
    const int u     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;
    const int N2    = 2 * I;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    global const uint*   We;
    global const ushort* Ue;
    int e = -1;
    uint mask, slot_lo, slot_hi;
    if (u == 0) {
        mask = (1u << M) - 1u;
        slot_lo = 0u;
        slot_hi = 0u;
        We = Wsh;
        Ue = Ush;
    } else {
        const int gu = u - 1;
        e = Grp[gu];
        if (e < 0) return;
        mask    = (uint)Grp[gs + gu];
        slot_lo = (uint)Grp[2 * gs + gu];
        slot_hi = (uint)Grp[3 * gs + gu];
        We = W + (long)e * k8 * N2;
        Ue = U + (long)e * k64 * N2;
    }
    const bool has_lo = (mask & 0xFFu) != 0u;
    const bool has_hi = (mask >> 8) != 0u;

    const int cw = is_up * I + n0;
    global const ushort* up = Ue + (long)(ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m24        = (int8)(0xC1C0C1C0);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = (cw + 16 <= N2)
                ? (uint)intel_sub_group_block_read_us(up + half_i * N2)
                : ((cw + lane < N2) ? (uint)up[half_i * N2 + lane] : 0u);
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                const int g0 = h2 * 2;
                const int g1 = g0 + 1;
                const float sc0 = (float)(((u4 >> (4 * g0)) & 0xFu) + 1u);
                const float sc1 = (float)(((u4 >> (4 * g1)) & 0xFu) + 1u);
                const int8 b0 = q4m_unpack_k16_bf16_plus16(w[2 * g0], w[2 * g0 + 1]);
                const int8 b1 = q4m_unpack_k16_bf16_plus16(w[2 * g1], w[2 * g1 + 1]);
                if (has_lo) {
                    ushort ab[16];
                    intel_sub_group_2d_block_read_16b_8r16x2c(
                        (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + h2 * 32, 0), ab);
                    const short8 a0 = as_short8(vload8(0, &ab[0]));
                    const short8 a1 = as_short8(vload8(0, &ab[8]));
                    float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f));
                    d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, d0);
                    acc0 = fma((float8)(sc0), d0, acc0);
                    float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f));
                    d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d1);
                    acc0 = fma((float8)(sc1), d1, acc0);
                }
                if (has_hi) {
                    ushort ab[16];
                    intel_sub_group_2d_block_read_16b_8r16x2c(
                        (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + h2 * 32, 8), ab);
                    const short8 a0 = as_short8(vload8(0, &ab[0]));
                    const short8 a1 = as_short8(vload8(0, &ab[8]));
                    float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f));
                    d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, d0);
                    acc1 = fma((float8)(sc0), d0, acc1);
                    float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f));
                    d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d1);
                    acc1 = fma((float8)(sc1), d1, acc1);
                }
            }
        }
        up += u_stride;
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][t][lane] = acc0[t];
    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][8 + t][lane] = acc1[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int col_g = n0 + lane;
    if (col_g < I) {
        global const float* De = (u == 0) ? Dsh : (D + (long)e * N2);
        global const float* Be = (u == 0) ? Bsh : ((Bias != 0) ? (Bias + (long)e * N2) : Bias);
        const int col_u = I + col_g;
        const float dg  = De[col_g];
        const float du  = De[col_u];
        const float bg  = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu  = (Be != 0) ? Be[col_u] : 0.0f;
        #pragma unroll
        for (int ht = 0; ht < 2; ++ht) {
            const int t = ht * 8 + sg;
            if ((mask >> t) & 1u) {
                const float tg = slm_part[0][0][t][lane] + slm_part[1][0][t][lane] + slm_part[2][0][t][lane] + slm_part[3][0][t][lane];
                const float tu = slm_part[0][1][t][lane] + slm_part[1][1][t][lane] + slm_part[2][1][t][lane] + slm_part[3][1][t][lane];
                float g_val = fma(tg, dg, bg);
                float u_val = fma(tu, du, bu);
                float act;
                int row;
                if (u == 0) {
                    g_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(g_val));
                    u_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(u_val));
                    act = (g_val / (1.0f + exp(-g_val))) * u_val;
                    row = P + t;
                } else {
                    act = (g_val / (1.0f + native_exp(-g_val))) * u_val;
                    const uint sl = (ht == 0) ? ((slot_lo >> (4 * sg)) & 0xFu) : ((slot_hi >> (4 * sg)) & 0xFu);
                    row = t * top_k + (int)sl;
                }
                OutAct[(long)row * I + col_g] = intel_convert_bfloat16_as_ushort(act);
            }
        }
    }
}

// Wave 5b Single-Pass M=9..16 Shared-Folded Grouped BF16 XMX Down + Weighted Reduce + Shared Add (128-GRF, 0-spill!)
//   Reads each unique routed expert (and shared expert item==0) W4 tile ONCE across both 8-row halves.
//   Bit-exact M-invariant with M=1 qwen4_moe_x4_down_red_prerot_sh and M=2..8 qwen4_moe_x4_down_bf16_xmx_grp!
// Grid: (ceil(N / 16), 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_bf16_xmx_grp_m16(
    global const ushort* Act_rot, // [P + M, K] BF16 rotated (rows >= P: shared act per token)
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const uint*   Wsh,     // [K/8, N] uint32   shared expert down
    global const ushort* Ush,     // [K/64, N] uint16
    global const float*  Dsh,     // [N] fp32
    global const float*  Bsh,     // [N] fp32 or 0
    global const int*    Grp,     // [4 * gs] from qwen4_moe_group_m16
    global const float*  Weights, // [M, top_k]
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int M, const int top_k, const int gs
) {
    local float slm_val[2][16][Q4_GRP_TOPK_MAX][16]; // 32 KiB
    local float slm_sh[2][16][16];                   // 2 KiB
    local int   slm_e[16][Q4_GRP_TOPK_MAX];          // 1 KiB
    const int P     = M * top_k;
    const int n0    = (int)get_group_id(0) * 16;
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int col   = n0 + lane;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    #pragma unroll
    for (int i = 0; i < 2 * 16 * Q4_GRP_TOPK_MAX * 16 / 256; ++i) ((local float*)slm_val)[i * 256 + lid] = 0.0f;
    ((local float*)slm_sh)[lid] = 0.0f;
    ((local float*)slm_sh)[256 + lid] = 0.0f;
    ((local int*)slm_e)[lid] = -1;
    barrier(CLK_LOCAL_MEM_FENCE);

    int n_grp = 0;
    for (int idx = lane; idx < P; idx += 16) n_grp += (Grp[idx] >= 0) ? 1 : 0;
    n_grp = sub_group_reduce_add(n_grp);

    const int  k_splits = (n_blk >= 2) ? 2 : 1;
    const int  n_half   = (n_blk + 1) >> 1;
    const int  n_tasks  = (n_grp + 1) * k_splits;
    const long u_stride = (long)(2 * N);
    const int8 b_m24    = (int8)(0xC1C0C1C0);

    #define Q4M16_DPAS_G(AVEC, WA, WB, SHF, ACCV)                                                           \
        {                                                                                                   \
            float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16((AVEC), b_m24, (float8)(0.0f));             \
            d = intel_sub_group_bf16_bf16_matrix_mad_k16((AVEC), q4m_unpack_k16_bf16_plus16((WA), (WB)), d); \
            (ACCV) = fma((float8)((float)(((u4 >> (SHF)) & 0xFu) + 1u)), d, (ACCV));                        \
        }
    #define Q4M16_LOAD_ACT_LO(T, COMP)                                                                      \
        if ((mask >> (T)) & 1u) {                                                                           \
            const int p = (T) * top_k + (int)((slot_lo >> (4 * (T))) & 0xFu);                               \
            const ushort4 xv = intel_sub_group_block_read_us4(Act_rot + (long)p * K + kb * 64);             \
            a0.COMP = as_short(xv.s0); a1.COMP = as_short(xv.s1);                                           \
            a2.COMP = as_short(xv.s2); a3.COMP = as_short(xv.s3);                                           \
        }
    #define Q4M16_LOAD_ACT_HI(T, COMP)                                                                      \
        if ((mask >> (8 + (T))) & 1u) {                                                                     \
            const int p = (8 + (T)) * top_k + (int)((slot_hi >> (4 * (T))) & 0xFu);                         \
            const ushort4 xv = intel_sub_group_block_read_us4(Act_rot + (long)p * K + kb * 64);             \
            a0.COMP = as_short(xv.s0); a1.COMP = as_short(xv.s1);                                           \
            a2.COMP = as_short(xv.s2); a3.COMP = as_short(xv.s3);                                           \
        }

    if (n0 < N) {
        __attribute__((opencl_unroll_hint(1)))
        for (int task = sg; task < n_tasks; task += 16) {
            const int item      = (k_splits == 2) ? (task >> 1) : task;
            const int ks        = (k_splits == 2) ? (task & 1)  : 0;
            const int blk_start = ks * n_half;
            const int blk_end   = (k_splits == 2 && ks == 0) ? n_half : n_blk;
            const bool sh       = (item == 0);

            int e = -1;
            uint mask, slot_lo, slot_hi;
            global const uint*   We;
            global const ushort* Ue;
            if (sh) {
                mask = (1u << M) - 1u;
                slot_lo = 0u;
                slot_hi = 0u;
                We = Wsh;
                Ue = Ush;
            } else {
                const int gu = item - 1;
                e       = Grp[gu];
                mask    = (uint)Grp[gs + gu];
                slot_lo = (uint)Grp[2 * gs + gu];
                slot_hi = (uint)Grp[3 * gs + gu];
                We = W + (long)e * k8 * N;
                Ue = U + (long)e * k64 * N;
            }
            const bool has_lo = (mask & 0xFFu) != 0u;
            const bool has_hi = (mask >> 8) != 0u;
            global const ushort* up = Ue + (long)(blk_start * 2) * N + n0;

            float8 acc0 = (float8)(0.0f);
            float8 acc1 = (float8)(0.0f);
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = blk_start; blk < blk_end; ++blk) {
                #pragma unroll
                for (int half_i = 0; half_i < 2; ++half_i) {
                    const int kb = blk * 2 + half_i;
                    uint w[8];
                    intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
                    const uint u4 = (n0 + 16 <= N)
                        ? (uint)intel_sub_group_block_read_us(up + half_i * N)
                        : ((col < N) ? (uint)up[half_i * N + lane] : 0u);

                    if (has_lo) {
                        short8 a0 = (short8)(0), a1 = (short8)(0), a2 = (short8)(0), a3 = (short8)(0);
                        if (sh) {
                            ushort ab[16];
                            intel_sub_group_2d_block_read_16b_8r16x2c(
                                (global void*)Act_rot, K * 2, P + M, K * 2, (int2)(kb * 64, P), ab);
                            a0 = as_short8(vload8(0, &ab[0]));
                            a1 = as_short8(vload8(0, &ab[8]));
                            intel_sub_group_2d_block_read_16b_8r16x2c(
                                (global void*)Act_rot, K * 2, P + M, K * 2, (int2)(kb * 64 + 32, P), ab);
                            a2 = as_short8(vload8(0, &ab[0]));
                            a3 = as_short8(vload8(0, &ab[8]));
                        } else {
                            Q4M16_LOAD_ACT_LO(0, s0); Q4M16_LOAD_ACT_LO(1, s1); Q4M16_LOAD_ACT_LO(2, s2); Q4M16_LOAD_ACT_LO(3, s3);
                            Q4M16_LOAD_ACT_LO(4, s4); Q4M16_LOAD_ACT_LO(5, s5); Q4M16_LOAD_ACT_LO(6, s6); Q4M16_LOAD_ACT_LO(7, s7);
                        }
                        Q4M16_DPAS_G(a0, w[0], w[1],  0, acc0);
                        Q4M16_DPAS_G(a1, w[2], w[3],  4, acc0);
                        Q4M16_DPAS_G(a2, w[4], w[5],  8, acc0);
                        Q4M16_DPAS_G(a3, w[6], w[7], 12, acc0);
                    }
                    if (has_hi) {
                        short8 a0 = (short8)(0), a1 = (short8)(0), a2 = (short8)(0), a3 = (short8)(0);
                        if (sh) {
                            ushort ab[16];
                            intel_sub_group_2d_block_read_16b_8r16x2c(
                                (global void*)Act_rot, K * 2, P + M, K * 2, (int2)(kb * 64, P + 8), ab);
                            a0 = as_short8(vload8(0, &ab[0]));
                            a1 = as_short8(vload8(0, &ab[8]));
                            intel_sub_group_2d_block_read_16b_8r16x2c(
                                (global void*)Act_rot, K * 2, P + M, K * 2, (int2)(kb * 64 + 32, P + 8), ab);
                            a2 = as_short8(vload8(0, &ab[0]));
                            a3 = as_short8(vload8(0, &ab[8]));
                        } else {
                            Q4M16_LOAD_ACT_HI(0, s0); Q4M16_LOAD_ACT_HI(1, s1); Q4M16_LOAD_ACT_HI(2, s2); Q4M16_LOAD_ACT_HI(3, s3);
                            Q4M16_LOAD_ACT_HI(4, s4); Q4M16_LOAD_ACT_HI(5, s5); Q4M16_LOAD_ACT_HI(6, s6); Q4M16_LOAD_ACT_HI(7, s7);
                        }
                        Q4M16_DPAS_G(a0, w[0], w[1],  0, acc1);
                        Q4M16_DPAS_G(a1, w[2], w[3],  4, acc1);
                        Q4M16_DPAS_G(a2, w[4], w[5],  8, acc1);
                        Q4M16_DPAS_G(a3, w[6], w[7], 12, acc1);
                    }
                }
                up += u_stride;
            }

            if (sh) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < M) slm_sh[ks][t][lane] = acc0[t];
                }
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (8 + t < M) slm_sh[ks][8 + t][lane] = acc1[t];
                }
            } else {
                if (has_lo) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if ((mask >> t) & 1u) {
                            const int k = (int)((slot_lo >> (4 * t)) & 0xFu);
                            slm_val[ks][t][k][lane] = acc0[t];
                            if (ks == 0 && lane == 0) slm_e[t][k] = e;
                        }
                    }
                }
                if (has_hi) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        if ((mask >> (8 + t)) & 1u) {
                            const int k = (int)((slot_hi >> (4 * t)) & 0xFu);
                            slm_val[ks][8 + t][k][lane] = acc1[t];
                            if (ks == 0 && lane == 0) slm_e[8 + t][k] = e;
                        }
                    }
                }
            }
        }
    }
    #undef Q4M16_DPAS_G
    #undef Q4M16_LOAD_ACT_LO
    #undef Q4M16_LOAD_ACT_HI
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < M && col < N) {
        const int t = sg;
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int e = slm_e[t][k];
            if (e >= 0) {
                const float tot   = slm_val[0][t][k][lane] + slm_val[1][t][k][lane];
                const float b     = (Bias != 0) ? Bias[(long)e * N + col] : 0.0f;
                const float out_e = intel_convert_as_bfloat16_float(
                    intel_convert_bfloat16_as_ushort(fma(tot, D[(long)e * N + col], b)));
                sum = fma(out_e, Weights[t * top_k + k], sum);
            }
        }
        const float tot_sh = slm_sh[0][t][lane] + slm_sh[1][t][lane];
        const float bsh    = (Bsh != 0) ? Bsh[col] : 0.0f;
        const float out_sh = intel_convert_as_bfloat16_float(
            intel_convert_bfloat16_as_ushort(fma(tot_sh, Dsh[col], bsh)));
        Out[(long)t * N + col] = intel_convert_bfloat16_as_ushort(fma(out_sh, ShGate[t], sum));
    }
}

// =========================================================================
// Wave 2B: Expert-Stationary 128-Token Tile W4A8 XMX DPAS MoE Prefill (256-GRF, 0-spill)
//   Grid: (NTiles * ceil(N / 128), 1, 1), Local: (128, 1, 1). WG = 128 tile rows x 128 cols.
//   8 SGs as 2 row halves x 4 col pairs; each SG owns up to 64 rows x 32 cols (16 int8 accumulators):
//   half the Xi8 L1 traffic per DPAS of a 128 x 16 SG tile, and one Xi8 prefetcher per row half instead of
//   every SG prefetching all 128 rows. Per k-block, each 32-row Xi8 chunk is one 32-row x 64-byte 2D load
//   (array length 2: k-half 0 in elements 0..31, k-half 1 in 32..63), so every row read covers a full
//   64-byte line. Xi8, W and U of a k-block are issued together before the unpack that hides their latency.
// =========================================================================

// IGC 2D block-read builtins that return the tile as a value: loop-carried register buffers stay in place
// (the private-array intel_sub_group_2d_block_read_* forms get copied into a staging GRF before every DPAS).
typedef ushort q4_ushort32 __attribute__((ext_vector_type(32)));
typedef ushort q4_ushort64 __attribute__((ext_vector_type(64)));
#if !defined(XE_TARGET_DG2)
q4_ushort32 __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif
#if !defined(XE_TARGET_DG2)
q4_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif
#if !defined(XE_TARGET_DG2)
uint8       __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif

// (nib - 8) * u per byte for u in [1, 16]: nib * u + (128 - 8u) lies in [0, 240], so the 32-bit add never
// carries across bytes, and ^0x80 turns the excess-128 byte into the signed value. Same bytes as q4_swar_u4.
inline int q4_s8_from_u4(const uint nib4, const ushort u) {
    return as_int((nib4 * (uint)u + (0x80808080u - (uint)u * 0x08080808u)) ^ 0x80808080u);
}

inline int8 q4_unpack_x4_k32_s8_add(const uint w0, const uint w1, const uint w2, const uint w3, const ushort u0, const ushort u1) {
    return (int8)(
        q4_s8_from_u4( w0       & 0x0F0F0F0Fu, u0), q4_s8_from_u4((w0 >> 4) & 0x0F0F0F0Fu, u0),
        q4_s8_from_u4( w1       & 0x0F0F0F0Fu, u0), q4_s8_from_u4((w1 >> 4) & 0x0F0F0F0Fu, u0),
        q4_s8_from_u4( w2       & 0x0F0F0F0Fu, u1), q4_s8_from_u4((w2 >> 4) & 0x0F0F0F0Fu, u1),
        q4_s8_from_u4( w3       & 0x0F0F0F0Fu, u1), q4_s8_from_u4((w3 >> 4) & 0x0F0F0F0Fu, u1)
    );
}

// U scales of columns n0 + lane (.x) and n0 + 16 + lane (.y) in one 64-K block row of U. Kept as ushort: with
// 16-bit sub-scales IGC multiplies nib4 * u as dword x word (one mul) instead of a 32 x 32 mul + macl pair.
inline ushort2 q4_load_u4x2_safe(global const ushort* row, const int N, const int n0, const int lane) {
    if (n0 + 32 <= N) return intel_sub_group_block_read_us2(row + n0);
    const int c0 = n0 + lane, c1 = c0 + 16;
    return (ushort2)((c0 < N) ? row[c0] : (ushort)0, (c1 < N) ? row[c1] : (ushort)0);
}

#if !defined(XE_TARGET_DG2) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w4a8_dpas_tile128_bf16(
    global const char*   Xi8,   // [P, K] int8
    global const float*  Sx,    // [P] fp32
    global const uint*   W,     // [E, K/8, N] uint32
    global const ushort* U,     // [E, K/64, N] uint16
    global const float*  D,     // [E, N] fp32
    global const float*  Bias,  // [E, N] fp32 or 0
    global const int*    Perm,  // [P] or 0
    global const int*    Tiles, // [NTiles, 3] (e, start, len<=128)
    global const int*    NTiles,
    global ushort*       C,     // [P, N] BF16
    const int P, const int N, const int K, const int E
) {
    const int NS   = (N + 127) >> 7;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int n0   = (wg - tile * NS) * 128 + (sg >> 1) * 32;
    if (n0 >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    // Row split: len > 64 -> halves of 64 rows; 32 < len <= 64 -> halves of 32 rows; len <= 32 -> one SG row.
    const int hrows = (len > 64) ? 64 : 32;
    const int r0   = (sg & 1) * hrows;
    const int vr   = min(len - r0, hrows);
    if (vr <= 0) return;
    const int col0 = n0 + lane;
    const int col1 = col0 + 16;
    const int row0 = start + r0;
    if (e >= E) {
        for (int m = 0; m < vr; ++m) {
            const long dr = (Perm != 0) ? (long)Perm[row0 + m] : (long)(row0 + m);
            if (col0 < N) C[dr * N + col0] = (ushort)0;
            if (col1 < N) C[dr * N + col1] = (ushort)0;
        }
        return;
    }

    global const uint*   W_base = W + (long)e * (K >> 3) * N;
    global const ushort* U_base = U + (long)e * (K >> 6) * N;
    const int  n_kb = K >> 6;
    const int  k8   = K >> 3;
    const bool two  = (vr > 32);
    const int  nr0  = min(vr, 32);

    int8 p0 = (int8)(0), p1 = (int8)(0), p2 = (int8)(0), p3 = (int8)(0);   // rows  0..31, col block 0
    int8 p4 = (int8)(0), p5 = (int8)(0), p6 = (int8)(0), p7 = (int8)(0);   // rows  0..31, col block 1
    // Rows 32..63 (col block 0: q0..q3, col block 1: q4..q7) exist only on the 64-row path, which zeroes,
    // accumulates and stores them itself: they never reach the shared rows 0..31 epilogue.
    int8 q0, q1, q2, q3, q4, q5, q6, q7;

    // All tiles are loaded inside the iteration that consumes them: a loop-carried 2D-load value feeding
    // DPAS makes IGC copy every 8-row operand into a staging GRF first.
    #define T128_LDW(KB)                                                                                \
        wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_base, N * 4 - 1, k8 - 1, N * 4 - 1, (int2)(n0,      (KB) * 8)); \
        wb = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_base, N * 4 - 1, k8 - 1, N * 4 - 1, (int2)(n0 + 16, (KB) * 8));
    #define T128_LDX(KB, ROW)                                                                           \
        __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Xi8, K - 1, P - 1, K - 1, (int2)((KB) * 32, (ROW)))
    #define T128_MM(XB, RB, B0, B1, A0, A1)                                                             \
        { const short8 _a = as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
                                      8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)); \
          A0 = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, A0);                                       \
          A1 = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, A1); }
    // KH: 0 / 4 selects the k-half 0 / 1 row blocks of a 64-element Xi8 tile.
    #define T128_GROUP(XB, KH, B0, B1, A0, A1, A2, A3, A4, A5, A6, A7, NR)                              \
        T128_MM(XB, (KH) + 0, B0, B1, A0, A4);                                                         \
        if ((NR) >  8) T128_MM(XB, (KH) + 1, B0, B1, A1, A5);                                          \
        if ((NR) > 16) T128_MM(XB, (KH) + 2, B0, B1, A2, A6);                                          \
        if ((NR) > 24) T128_MM(XB, (KH) + 3, B0, B1, A3, A7);
    // One k-block. TWO (literal 0/1) selects the 64-row body. Both 32-row chunks then run all four 8-row
    // blocks without branches: rows past vr are in-bounds rows of the next tile or zero-filled past P,
    // and the epilogue never stores them (extra DPAS only for SGs with 32 < vr < 64, i.e. len 97..127).
    #define T128_KSTEP(TWO)                                                                             \
        if (kb + 2 < n_kb) {                                                                           \
            if ((sg & 1) == 0) {                                                                       \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0,      (kb + 2) * 8)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0 + 16, (kb + 2) * 8)); \
            }                                                                                          \
            if ((sg >> 1) == 0) {                                                                      \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, row0)); \
                if (TWO) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, row0 + 32)); \
            }                                                                                          \
        }                                                                                              \
        /* Xi8, W and U of this k-block are all issued here (W/U hit L1 behind the kb + 2 prefetch); */ \
        /* the unpack hides their latency. W is not register-prefetched a k-block ahead: with both */  \
        /* 64-byte Xi8 chunks live (64 GRF), those 16 GRF would make IGC load x1 into x0's registers */ \
        /* only after the x0 DPAS. k-half major: one unpacked B half (16 GRF) is live at a time. */     \
        const q4_ushort64 x0 = T128_LDX(kb, row0);                                                     \
        const q4_ushort64 x1 = (TWO) ? T128_LDX(kb, row0 + 32) : x0;                                   \
        uint8 wa, wb;                                                                                  \
        T128_LDW(kb);                                                                                  \
        const ushort2 u4 = q4_load_u4x2_safe(u_row, N, n0, lane);                                      \
        u_row += N;                                                                                    \
        const ushort ua = u4.x, ub = u4.y;                                                             \
        {                                                                                              \
            const int8 b0 = q4_unpack_x4_k32_s8_add(wa.s0, wa.s1, wa.s2, wa.s3, T128_U(ua, 0), T128_U(ua, 4)); \
            const int8 b1 = q4_unpack_x4_k32_s8_add(wb.s0, wb.s1, wb.s2, wb.s3, T128_U(ub, 0), T128_U(ub, 4)); \
            T128_GROUP(x0, 0, b0, b1, p0, p1, p2, p3, p4, p5, p6, p7, (TWO) ? 32 : nr0);               \
            if (TWO) { T128_GROUP(x1, 0, b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, 32); }                \
        }                                                                                              \
        {                                                                                              \
            const int8 b0 = q4_unpack_x4_k32_s8_add(wa.s4, wa.s5, wa.s6, wa.s7, T128_U(ua, 8), T128_U(ua, 12)); \
            const int8 b1 = q4_unpack_x4_k32_s8_add(wb.s4, wb.s5, wb.s6, wb.s7, T128_U(ub, 8), T128_U(ub, 12)); \
            T128_GROUP(x0, 4, b0, b1, p0, p1, p2, p3, p4, p5, p6, p7, (TWO) ? 32 : nr0);               \
            if (TWO) { T128_GROUP(x1, 4, b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, 32); }                \
        }
    #define T128_U(V, S) (ushort)((((V) >> (S)) & (ushort)0xF) + (ushort)1)

    global const ushort* u_row = U_base;   // U row of k-block kb: no 64-bit multiply per k-block

    // Epilogue of one 32-row chunk: rows R0..R0+31 from row0, col block 0 in A0..A3, col block 1 in A4..A7.
    // ROFF: row offset of an 8-row accumulator from row0; CB: 0/1 column block.
    #define T128_ST(ACC, ROFF, CB, COL, OK, DC, BC) {                                                              \
        if ((ROFF) + 8 <= vr) {                                                                                    \
            ushort ob[8];                                                                                          \
            _Pragma("unroll")                                                                                      \
            for (int r = 0; r < 8; ++r) ob[r] = intel_convert_bfloat16_as_ushort(fma((float)(ACC)[r], Sx[row0 + (ROFF) + r] * (DC), (BC))); \
            if ((CB) == 0 || n0 + 16 < N)                                                                          \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, N * 2, P, N * 2, (int2)(n0 + 16 * (CB), row0 + (ROFF)), ob); \
        } else if (OK) {                                                                                           \
            for (int r = 0; r < 8; ++r) { const int m = (ROFF) + r; if (m < vr) C[(long)(row0 + m) * N + (COL)] = intel_convert_bfloat16_as_ushort(fma((float)(ACC)[r], Sx[row0 + m] * (DC), (BC))); } \
        }                                                                                                          \
    }
    #define T128_SC(ACC, ROFF, COL, OK, DC, BC) {                                                                  \
        if (OK) for (int r = 0; r < 8; ++r) {                                                                      \
            const int m = (ROFF) + r;                                                                              \
            if (m < vr) C[(long)Perm[row0 + m] * N + (COL)] = intel_convert_bfloat16_as_ushort(fma((float)(ACC)[r], Sx[row0 + m] * (DC), (BC))); \
        }                                                                                                          \
    }
    #define T128_ST2(A, B, ROFF) if ((ROFF) < vr) { T128_ST(A, ROFF, 0, col0, ok0, dc0, bc0); T128_ST(B, ROFF, 1, col1, ok1, dc1, bc1); }
    #define T128_SC2(A, B, ROFF) if ((ROFF) < vr) { T128_SC(A, ROFF, col0, ok0, dc0, bc0); T128_SC(B, ROFF, col1, ok1, dc1, bc1); }
    #define T128_EPI(A0, A1, A2, A3, A4, A5, A6, A7, R0) {                                                         \
        global const float* D_base = D + (long)e * N;                                                              \
        global const float* B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;                                    \
        const bool  ok0 = (col0 < N), ok1 = (col1 < N);                                                            \
        const float dc0 = ok0 ? D_base[col0] : 0.0f;                                                               \
        const float dc1 = ok1 ? D_base[col1] : 0.0f;                                                               \
        const float bc0 = (ok0 && B_base != 0) ? B_base[col0] : 0.0f;                                              \
        const float bc1 = (ok1 && B_base != 0) ? B_base[col1] : 0.0f;                                              \
        if (Perm == 0) {                                                                                           \
            T128_ST2(A0, A4, (R0) + 0); T128_ST2(A1, A5, (R0) + 8); T128_ST2(A2, A6, (R0) + 16); T128_ST2(A3, A7, (R0) + 24); \
        } else {                                                                                                   \
            T128_SC2(A0, A4, (R0) + 0); T128_SC2(A1, A5, (R0) + 8); T128_SC2(A2, A6, (R0) + 16); T128_SC2(A3, A7, (R0) + 24); \
        }                                                                                                          \
    }

    if (two) {
        q0 = (int8)(0); q1 = (int8)(0); q2 = (int8)(0); q3 = (int8)(0);
        q4 = (int8)(0); q5 = (int8)(0); q6 = (int8)(0); q7 = (int8)(0);
        for (int kb = 0; kb < n_kb; ++kb) { T128_KSTEP(1) }
        T128_EPI(q0, q1, q2, q3, q4, q5, q6, q7, 32);
    } else {
        for (int kb = 0; kb < n_kb; ++kb) { T128_KSTEP(0) }
    }
    T128_EPI(p0, p1, p2, p3, p4, p5, p6, p7, 0);
    #undef T128_EPI
    #undef T128_SC2
    #undef T128_ST2
    #undef T128_SC
    #undef T128_ST
    #undef T128_U
    #undef T128_KSTEP
    #undef T128_GROUP
    #undef T128_MM
    #undef T128_LDX
    #undef T128_LDW
}
#endif // !XE_TARGET_DG2

// =========================================================================
// Track A3 Win F v2 + Track 2: Fused W4A8 MoE gate_up + SiLU*up + FWHT-128 + INT8 actq8
//   One body (Q4_FGU_KERNEL) stamped for I = 512, 384, 256 and 128: Qwen4-35B-A3B at TP=1/2/4
//   (I = 512/256/128) and any other I % 128 == 0 up to 512. K % 64 == 0, contiguous sorted Xi8.
//   I / 16 sub-groups (Local = I threads: 32 SGs at I = 512, 16 at I = 256), 64 rows/WG:
//   - Each SG owns 16 gate cols + 16 up cols across 64 rows -> 32 DPAS per pair of W unpacks
//     (exact same W reuse as tile128_bf16!), 2x fewer WGs & L2 W reads than 32-row v1.
//   - Zero barriers in Phase 1 GEMM; overlaps W_g and W_u loads with x0/x1.
//   - Reuses 64 * I + 128 bytes of SLM across two 32-row halves (8 row-workers x I / 128 Hadamard
//     blocks = I / 16 sub-groups -> 4 rows/SG, 1 barrier per half).
//   - Bit-exact with tile128_bf16 + silu_actq8_had128 for every I: the INT8 DPAS chain of a column,
//     the fma(acc, Sx * D, B) epilogue, SiLU(gate) * up rounded to BF16, one FWHT128 per 128-column
//     block and the row absmax over all I / 128 blocks before rint(clamp(v * 127 / amax)).
//   Grid: (max_tiles * 2, 1, 1), Local: (I, 1, 1). Above I = 512 the WG would need more than the 512
//   threads a 256-GRF build allows, so the dispatch keeps the unfused path there.
// The Q4FGU_* step macros name kernel-scope values of the body below (W_base, wpt, k8, Xi8, K, P,
// n_g, n_u, nst, u_row, row0, hbn, ic, ...).
// =========================================================================
#define Q4FGU_U(V, S) (ushort)((((V) >> (S)) & (ushort)0xF) + (ushort)1)
// W tile of column block COL at k-block KB (16 output cols x 32 k: 8 rows x 16 uints of the flat 2D block).
#define Q4FGU_PFW(COL, KB) \
    intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, wpt, k8, wpt, (int2)((COL), (KB) * 8))
#define Q4FGU_LDW(COL, KB) \
    __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_base, wpt - 1, k8 - 1, wpt - 1, (int2)((COL), (KB) * 8))
// 32-row x 64-byte Xi8 tile: 64 ushorts per lane, k-half 0 in elements 0..31, k-half 1 in 32..63.
#define Q4FGU_LDX(KB, ROW) \
    __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Xi8, K - 1, P - 1, K - 1, (int2)((KB) * 32, (ROW)))
#define Q4FGU_MM(XB, RB, B0, A0)                                                                           \
    { const short8 _a = as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2,  \
                                      8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7));\
      A0 = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, A0); }
#define Q4FGU_GRP(XB, KH, B0, A0, A1, A2, A3, NR)                                                          \
    Q4FGU_MM(XB, (KH) + 0, B0, A0);                                                                        \
    if ((NR) >  8) Q4FGU_MM(XB, (KH) + 1, B0, A1);                                                         \
    if ((NR) > 16) Q4FGU_MM(XB, (KH) + 2, B0, A2);                                                         \
    if ((NR) > 24) Q4FGU_MM(XB, (KH) + 3, B0, A3);

#define Q4FGU_KSTEP(TWO)                                                                                   \
        if (kb + 2 < n_kb) {                                                                                 \
            Q4FGU_PFW(n_g, kb + 2);                                                                          \
            Q4FGU_PFW(n_u, kb + 2);                                                                          \
            if (sg == 0) {                                                                                   \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, row0)); \
                if (TWO) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, row0 + 32)); \
            }                                                                                                \
        }                                                                                                    \
        {                                                                                                    \
            const uint8 wg_v = Q4FGU_LDW(n_g, kb);                                                           \
            const uint8 wu_v = Q4FGU_LDW(n_u, kb);                                                           \
            const ushort ug = intel_sub_group_block_read_us(u_row + n_g);                                    \
            const ushort uu = intel_sub_group_block_read_us(u_row + n_u);                                    \
            u_row += nst;                                                                                    \
            {                                                                                                \
                const q4_ushort64 x0 = Q4FGU_LDX(kb, row0);                                                  \
                {                                                                                            \
                    const int8 b0 = q4_unpack_x4_k32_s8_add(wg_v.s0, wg_v.s1, wg_v.s2, wg_v.s3, Q4FGU_U(ug, 0), Q4FGU_U(ug, 4)); \
                    Q4FGU_GRP(x0, 0, b0, p0, p1, p2, p3, (TWO) ? 32 : nr0);                                  \
                }                                                                                            \
                {                                                                                            \
                    const int8 b0 = q4_unpack_x4_k32_s8_add(wg_v.s4, wg_v.s5, wg_v.s6, wg_v.s7, Q4FGU_U(ug, 8), Q4FGU_U(ug, 12)); \
                    Q4FGU_GRP(x0, 4, b0, p0, p1, p2, p3, (TWO) ? 32 : nr0);                                  \
                }                                                                                            \
                {                                                                                            \
                    const int8 b0 = q4_unpack_x4_k32_s8_add(wu_v.s0, wu_v.s1, wu_v.s2, wu_v.s3, Q4FGU_U(uu, 0), Q4FGU_U(uu, 4)); \
                    Q4FGU_GRP(x0, 0, b0, q0, q1, q2, q3, (TWO) ? 32 : nr0);                                  \
                }                                                                                            \
                {                                                                                            \
                    const int8 b0 = q4_unpack_x4_k32_s8_add(wu_v.s4, wu_v.s5, wu_v.s6, wu_v.s7, Q4FGU_U(uu, 8), Q4FGU_U(uu, 12)); \
                    Q4FGU_GRP(x0, 4, b0, q0, q1, q2, q3, (TWO) ? 32 : nr0);                                  \
                }                                                                                            \
            }                                                                                                \
            if (TWO) {                                                                                       \
                const q4_ushort64 x1 = Q4FGU_LDX(kb, row0 + 32);                                             \
                {                                                                                            \
                    const int8 b0 = q4_unpack_x4_k32_s8_add(wg_v.s0, wg_v.s1, wg_v.s2, wg_v.s3, Q4FGU_U(ug, 0), Q4FGU_U(ug, 4)); \
                    Q4FGU_GRP(x1, 0, b0, p4, p5, p6, p7, 32);                                                \
                }                                                                                            \
                {                                                                                            \
                    const int8 b0 = q4_unpack_x4_k32_s8_add(wg_v.s4, wg_v.s5, wg_v.s6, wg_v.s7, Q4FGU_U(ug, 8), Q4FGU_U(ug, 12)); \
                    Q4FGU_GRP(x1, 4, b0, p4, p5, p6, p7, 32);                                                \
                }                                                                                            \
                {                                                                                            \
                    const int8 b0 = q4_unpack_x4_k32_s8_add(wu_v.s0, wu_v.s1, wu_v.s2, wu_v.s3, Q4FGU_U(uu, 0), Q4FGU_U(uu, 4)); \
                    Q4FGU_GRP(x1, 0, b0, q4, q5, q6, q7, 32);                                                \
                }                                                                                            \
                {                                                                                            \
                    const int8 b0 = q4_unpack_x4_k32_s8_add(wu_v.s4, wu_v.s5, wu_v.s6, wu_v.s7, Q4FGU_U(uu, 8), Q4FGU_U(uu, 12)); \
                    Q4FGU_GRP(x1, 4, b0, q4, q5, q6, q7, 32);                                                \
                }                                                                                            \
            }                                                                                                \
        }

// Phase 2: SiLU(gate) * up of one 8-row accumulator pair into act_slm (rows m of the 32-row half).
#define Q4FGU_SILU_ROW8(PG, PU, LOFF, RBASE, CH_VR) {                                                      \
        if ((LOFF) < (CH_VR)) {                                                                              \
            _Pragma("unroll")                                                                                \
            for (int r = 0; r < 8; ++r) {                                                                    \
                const int m = (LOFF) + r;                                                                    \
                if (m < (CH_VR)) {                                                                           \
                    const float sx_r = Sx[row0 + (RBASE) + m];                                               \
                    const ushort g_bf = intel_convert_bfloat16_as_ushort(fma((float)(PG)[r], sx_r * dg, bg)); \
                    const ushort u_bf = intel_convert_bfloat16_as_ushort(fma((float)(PU)[r], sx_r * du, bu)); \
                    const float  gv   = intel_convert_as_bfloat16_float(g_bf);                               \
                    const float  uv   = intel_convert_as_bfloat16_float(u_bf);                               \
                    const float  av   = (gv / (1.0f + exp(-gv))) * uv;                                       \
                    const uint   bu_i = as_uint(av);                                                         \
                    act_slm[m][cg]    = (ushort)((bu_i + 0x7FFFu + ((bu_i >> 16) & 1u)) >> 16);              \
                }                                                                                            \
            }                                                                                                \
        }                                                                                                    \
    }

// Phase 3: one row (RI of the row-worker's 4) of one Hadamard-128 block: rotate, reduce the block max.
#define Q4FGU_FWHT_ROW(RI, V, CH_VR)                                                                        \
    if (r0_h + (RI) < (CH_VR)) {                                                                            \
        float lm = 0.0f;                                                                                     \
        _Pragma("unroll")                                                                                    \
        for (int j = 0; j < 8; ++j) (V)[j] = intel_convert_as_bfloat16_float(act_slm[r0_h + (RI)][hbase + j * 16 + lane]) * (float)(char)sraw[j]; \
        q4_fwht128_sg16((V), lane);                                                                          \
        _Pragma("unroll")                                                                                    \
        for (int j = 0; j < 8; ++j) lm = fmax(lm, fabs((V)[j]));                                             \
        lm = sub_group_reduce_max(lm);                                                                       \
        if (lane == 0) slm_max[r0_h + (RI)][hb] = lm;                                                        \
    }
// Scale (row absmax over the hbn block maxima) and store one rotated row block.
#define Q4FGU_QST(VR_ARR, RR, RBASE, CH_VR)                                                                  \
    if (r0_h + (RR) < (CH_VR)) {                                                                             \
        const int rm = r0_h + (RR);                                                                          \
        const float amax = (hbn == 4)                                                                         \
            ? fmax(fmax(fmax(slm_max[rm][0], slm_max[rm][1]), fmax(slm_max[rm][2], slm_max[rm][3])), 1e-12f)  \
            : fmax(q4fgu_row_max4(slm_max[rm], hbn), 1e-12f);                                                 \
        if (hb == 0 && lane == 0) OutSx[row0 + (RBASE) + rm] = amax / 127.0f;                                \
        const float inv_s = 127.0f / amax;                                                                   \
        uchar o[8];                                                                                          \
        _Pragma("unroll")                                                                                    \
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp((VR_ARR)[j] * inv_s, -127.0f, 127.0f)); \
        intel_sub_group_block_write_uc8((global uchar*)OutXi8 + (long)(row0 + (RBASE) + rm) * ic + hbase, vload8(0, o)); \
    }
#define Q4FGU_FWHT_HALF(RBASE, CH_VR) {                                                                      \
        float v0[8], v1[8], v2[8], v3[8];                                                                    \
        const int r0_h = rw * 4;                                                                             \
        Q4FGU_FWHT_ROW(0, v0, CH_VR)                                                                         \
        Q4FGU_FWHT_ROW(1, v1, CH_VR)                                                                         \
        Q4FGU_FWHT_ROW(2, v2, CH_VR)                                                                         \
        Q4FGU_FWHT_ROW(3, v3, CH_VR)                                                                         \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                        \
        Q4FGU_QST(v0, 0, RBASE, CH_VR);                                                                      \
        Q4FGU_QST(v1, 1, RBASE, CH_VR);                                                                      \
        Q4FGU_QST(v2, 2, RBASE, CH_VR);                                                                      \
        Q4FGU_QST(v3, 3, RBASE, CH_VR);                                                                      \
    }

#define Q4_FGU_KERNEL(KNAME, IV)                                                                            \
__attribute__((intel_reqd_sub_group_size(16)))                                                              \
kernel void KNAME(                                                                                          \
    global const char*   Xi8,    /* [P, K] int8 (sorted by expert) */                                       \
    global const float*  Sx,     /* [P] fp32 */                                                              \
    global const uint*   W,      /* [E, K/8, 2*I] uint32 (gate=[0..I-1], up=[I..2I-1]) */                    \
    global const ushort* U,      /* [E, K/64, 2*I] uint16 */                                                 \
    global const float*  D,      /* [E, 2*I] fp32 */                                                         \
    global const float*  Bias,   /* [E, 2*I] fp32 or 0 */                                                    \
    global const char*   Signs,  /* [I] int8 (ed.signs for down_proj FWHT-128) */                            \
    global const int*    Tiles,  /* [NTiles, 3] (e, start, len<=128) */                                      \
    global const int*    NTiles,                                                                            \
    global char*         OutXi8, /* [P, I] int8 (sorted by expert) */                                        \
    global float*        OutSx,  /* [P] fp32 */                                                              \
    const int P, const int K, const int E                                                                   \
)                                                                                                           \
{                                                                                                           \
    local ushort act_slm[32][IV] __attribute__((aligned(64)));                                              \
    local float  slm_max[32][(IV) >> 7] __attribute__((aligned(64)));                                       \
                                                                                                            \
    const int wg    = (int)get_group_id(0);                                                                 \
    const int tile  = wg >> 1;                                                                              \
    if (tile >= NTiles[0]) return;                                                                          \
    const int r_sub = wg & 1;                                                                               \
    const int e     = Tiles[3 * tile + 0];                                                                  \
    const int start = Tiles[3 * tile + 1];                                                                  \
    const int len   = Tiles[3 * tile + 2];                                                                  \
    const int r_off = r_sub * 64;                                                                           \
    const int vr    = min(len - r_off, 64);                                                                 \
    if (vr <= 0) return;                                                                                    \
                                                                                                            \
    const int sg   = (int)get_sub_group_id();       /* 0..I/16-1 */                                         \
    const int lane = (int)get_sub_group_local_id(); /* 0..15 */                                             \
    const int row0 = start + r_off;                                                                         \
    const int ic   = (IV);                           /* I: gate columns = OutXi8 row stride */              \
    const int nst  = 2 * (IV);                       /* W / U / D / Bias row stride */                      \
    const int hbn  = (IV) >> 7;                     /* Hadamard-128 blocks per row */                      \
                                                                                                            \
    if (e >= E) {                                                                                           \
        const int rw = sg / hbn; /* 0..7 */                                                                 \
        const int hb = sg - rw * hbn;                                                                       \
        const uchar8 z8 = (uchar8)(0);                                                                      \
        for (int rr = 0; rr < 8; ++rr) {                                                                    \
            const int r = rw * 8 + rr;                                                                      \
            if (r < vr) {                                                                                   \
                intel_sub_group_block_write_uc8((global uchar*)OutXi8 + (long)(row0 + r) * ic + (hb << 7), z8); \
                if (hb == 0 && lane == 0) OutSx[row0 + r] = 1e-12f / 127.0f;                                \
            }                                                                                               \
        }                                                                                                   \
        return;                                                                                             \
    }                                                                                                       \
                                                                                                            \
    const int n_g = sg * 16;                                                                                \
    const int n_u = (IV) + n_g;                                                                             \
    global const uint*   W_base = W + (long)e * (K >> 3) * nst;                                             \
    global const ushort* U_base = U + (long)e * (K >> 6) * nst;                                             \
    const int n_kb = K >> 6;                                                                                \
    const int k8   = K >> 3;                                                                                \
    const int wpt  = 4 * nst;                        /* bytes per W row */                                    \
    const bool two = (vr > 32);                                                                             \
    const int  nr0 = min(vr, 32);                                                                           \
                                                                                                            \
    int8 p0 = (int8)(0), p1 = (int8)(0), p2 = (int8)(0), p3 = (int8)(0); /* gate rows  0..31 */            \
    int8 p4 = (int8)(0), p5 = (int8)(0), p6 = (int8)(0), p7 = (int8)(0); /* gate rows 32..63 */            \
    int8 q0 = (int8)(0), q1 = (int8)(0), q2 = (int8)(0), q3 = (int8)(0); /* up   rows  0..31 */            \
    int8 q4 = (int8)(0), q5 = (int8)(0), q6 = (int8)(0), q7 = (int8)(0); /* up   rows 32..63 */            \
                                                                                                            \
    global const ushort* u_row = U_base;                                                                    \
    if (two) {                                                                                              \
        for (int kb = 0; kb < n_kb; ++kb) { Q4FGU_KSTEP(1); }                                               \
    } else {                                                                                                \
        for (int kb = 0; kb < n_kb; ++kb) { Q4FGU_KSTEP(0); }                                               \
    }                                                                                                       \
                                                                                                            \
    /* Phase 2 & 3: one 32-row chunk [RBASE .. RBASE + CH_VR) via the SLM buffers */                         \
    global const float* D_base = D + (long)e * nst;                                                         \
    global const float* B_base = (Bias != 0) ? (Bias + (long)e * nst) : Bias;                               \
    const int cg = n_g + lane;                                                                              \
    const int cu = n_u + lane;                                                                              \
    const float dg = D_base[cg];                                                                            \
    const float du = D_base[cu];                                                                            \
    const float bg = (B_base != 0) ? B_base[cg] : 0.0f;                                                     \
    const float bu = (B_base != 0) ? B_base[cu] : 0.0f;                                                     \
                                                                                                            \
    const int rw    = sg / hbn;       /* 0..7 (8 row-workers x 4 rows = 32 rows) */                          \
    const int hb    = sg - rw * hbn;  /* 0..hbn-1 (Hadamard-128 blocks) */                                   \
    const int hbase = hb << 7;                                                                              \
    const uchar8 sraw = intel_sub_group_block_read_uc8((global const uchar*)Signs + hbase);                 \
                                                                                                            \
    /* Half 0: rows 0..nr0-1 */                                                                             \
    Q4FGU_SILU_ROW8(p0, q0,  0, 0, nr0);                                                                    \
    Q4FGU_SILU_ROW8(p1, q1,  8, 0, nr0);                                                                    \
    Q4FGU_SILU_ROW8(p2, q2, 16, 0, nr0);                                                                    \
    Q4FGU_SILU_ROW8(p3, q3, 24, 0, nr0);                                                                    \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
    Q4FGU_FWHT_HALF(0, nr0);                                                                                \
                                                                                                            \
    /* Half 1: rows 32..vr-1 (uniform across WG) */                                                         \
    if (two) {                                                                                              \
        const int nr1 = vr - 32;                                                                            \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
        Q4FGU_SILU_ROW8(p4, q4,  0, 32, nr1);                                                               \
        Q4FGU_SILU_ROW8(p5, q5,  8, 32, nr1);                                                               \
        Q4FGU_SILU_ROW8(p6, q6, 16, 32, nr1);                                                               \
        Q4FGU_SILU_ROW8(p7, q7, 24, 32, nr1);                                                               \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
        Q4FGU_FWHT_HALF(32, nr1);                                                                           \
    }                                                                                                       \
}

// Row absmax over the first n block maxima for n != 4 (ascending fmax chain; fmax is associative and
// commutative on these non-negative, non-NaN inputs, so the chain equals the 4-block pairing above).
inline float q4fgu_row_max4(const local float* s, const int n) {
    float a = s[0];
    #pragma unroll
    for (int i = 1; i < 4; ++i) if (i < n) a = fmax(a, s[i]);
    return a;
}

Q4_FGU_KERNEL(qwen4_moe_w4a8_gu_silu_had128_actq8, 512)
Q4_FGU_KERNEL(qwen4_moe_w4a8_gu_silu_had128_actq8_i384, 384)
Q4_FGU_KERNEL(qwen4_moe_w4a8_gu_silu_had128_actq8_i256, 256)
Q4_FGU_KERNEL(qwen4_moe_w4a8_gu_silu_had128_actq8_i128, 128)

#undef Q4_FGU_KERNEL
#undef Q4FGU_FWHT_HALF
#undef Q4FGU_QST
#undef Q4FGU_FWHT_ROW
#undef Q4FGU_SILU_ROW8
#undef Q4FGU_KSTEP
#undef Q4FGU_GRP
#undef Q4FGU_MM
#undef Q4FGU_LDX
#undef Q4FGU_LDW
#undef Q4FGU_PFW
#undef Q4FGU_U

// =========================================================================
// Fused W4A8 MoE gate_up + SiLU*up + FWHT-128 + INT8 actq8 v3 (256-GRF, 0-spill)
//   Bit-exact with qwen4_moe_w4a8_gu_silu_had128_actq8 (same INT8 DPAS K-order, fma,
//   SiLU, BF16 round, FWHT-128 and quantization) with four throughput upgrades:
//   1. Initial kb=0,1 2D block prefetch of W_g/W_u/Xi8 before the K-loop.
//   2. K-half interleaved gate+up DPAS: extracts each 8-row Xi8 operand ONCE per k-half
//      and feeds both gate (p) and up (q) DPAS back-to-back, doubling accumulator distance
//      on vr<=32 tiles and halving shufflevector extractions.
//   3. Hoisted vload8 row-scale Sx loads per 32-row half (replaces 64 dependent scalar loads).
//   4. Removes the redundant 5th WG barrier between Half 0 QST (reads slm_max only) and
//      Half 1 SILU (writes act_slm only, already free after Half 0 FWHT barrier), overlapping
//      Half 0 global OutXi8 writes with Half 1 exp(-gv) SiLU math.
//   Grid: (max_tiles * 2, 1, 1), Local: (I, 1, 1) for I in {512, 384, 256, 128}.
// =========================================================================
#define Q4FGU3_U(V, S) (ushort)((((V) >> (S)) & (ushort)0xF) + (ushort)1)
#define Q4FGU3_PFW(COL, KB) \
    intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, wpt, k8, wpt, (int2)((COL), (KB) * 8))
#define Q4FGU3_LDW(COL, KB) \
    __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_base, wpt - 1, k8 - 1, wpt - 1, (int2)((COL), (KB) * 8))
#define Q4FGU3_LDX(KB, ROW) \
    __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Xi8, K - 1, P - 1, K - 1, (int2)((KB) * 32, (ROW)))
#define Q4FGU3_MM2(XB, RB, BG, BU, AG, AU)                                                                    \
    { const short8 _a = as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2,       \
                                      8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)); \
      AG = intel_sub_group_i8_i8_matrix_mad_k32(_a, BG, AG);                                                  \
      AU = intel_sub_group_i8_i8_matrix_mad_k32(_a, BU, AU); }
#define Q4FGU3_GRP2(XB, KH, BG, BU, G0, G1, G2, G3, U0, U1, U2, U3, NR)                                       \
    Q4FGU3_MM2(XB, (KH) + 0, BG, BU, G0, U0);                                                                 \
    if ((NR) >  8) Q4FGU3_MM2(XB, (KH) + 1, BG, BU, G1, U1);                                                  \
    if ((NR) > 16) Q4FGU3_MM2(XB, (KH) + 2, BG, BU, G2, U2);                                                  \
    if ((NR) > 24) Q4FGU3_MM2(XB, (KH) + 3, BG, BU, G3, U3);

#define Q4FGU3_KSTEP(TWO)                                                                                     \
    if (kb + 2 < n_kb) {                                                                                      \
        Q4FGU3_PFW(n_g, kb + 2);                                                                              \
        Q4FGU3_PFW(n_u, kb + 2);                                                                              \
        if (sg == 0) {                                                                                        \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, row0)); \
            if (TWO) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, row0 + 32)); \
        }                                                                                                     \
    }                                                                                                         \
    {                                                                                                         \
        const uint8 wg_v = Q4FGU3_LDW(n_g, kb);                                                               \
        const uint8 wu_v = Q4FGU3_LDW(n_u, kb);                                                               \
        const ushort ug = intel_sub_group_block_read_us(u_row + n_g);                                         \
        const ushort uu = intel_sub_group_block_read_us(u_row + n_u);                                         \
        u_row += nst;                                                                                         \
        {                                                                                                     \
            const q4_ushort64 x0 = Q4FGU3_LDX(kb, row0);                                                      \
            {                                                                                                 \
                const int8 bg0 = q4_unpack_x4_k32_s8_add(wg_v.s0, wg_v.s1, wg_v.s2, wg_v.s3, Q4FGU3_U(ug, 0), Q4FGU3_U(ug, 4)); \
                const int8 bu0 = q4_unpack_x4_k32_s8_add(wu_v.s0, wu_v.s1, wu_v.s2, wu_v.s3, Q4FGU3_U(uu, 0), Q4FGU3_U(uu, 4)); \
                Q4FGU3_GRP2(x0, 0, bg0, bu0, p0, p1, p2, p3, q0, q1, q2, q3, (TWO) ? 32 : nr0);               \
            }                                                                                                 \
            {                                                                                                 \
                const int8 bg1 = q4_unpack_x4_k32_s8_add(wg_v.s4, wg_v.s5, wg_v.s6, wg_v.s7, Q4FGU3_U(ug, 8), Q4FGU3_U(ug, 12)); \
                const int8 bu1 = q4_unpack_x4_k32_s8_add(wu_v.s4, wu_v.s5, wu_v.s6, wu_v.s7, Q4FGU3_U(uu, 8), Q4FGU3_U(uu, 12)); \
                Q4FGU3_GRP2(x0, 4, bg1, bu1, p0, p1, p2, p3, q0, q1, q2, q3, (TWO) ? 32 : nr0);               \
            }                                                                                                 \
        }                                                                                                     \
        if (TWO) {                                                                                            \
            const q4_ushort64 x1 = Q4FGU3_LDX(kb, row0 + 32);                                                 \
            {                                                                                                 \
                const int8 bg0 = q4_unpack_x4_k32_s8_add(wg_v.s0, wg_v.s1, wg_v.s2, wg_v.s3, Q4FGU3_U(ug, 0), Q4FGU3_U(ug, 4)); \
                const int8 bu0 = q4_unpack_x4_k32_s8_add(wu_v.s0, wu_v.s1, wu_v.s2, wu_v.s3, Q4FGU3_U(uu, 0), Q4FGU3_U(uu, 4)); \
                Q4FGU3_GRP2(x1, 0, bg0, bu0, p4, p5, p6, p7, q4, q5, q6, q7, 32);                             \
            }                                                                                                 \
            {                                                                                                 \
                const int8 bg1 = q4_unpack_x4_k32_s8_add(wg_v.s4, wg_v.s5, wg_v.s6, wg_v.s7, Q4FGU3_U(ug, 8), Q4FGU3_U(ug, 12)); \
                const int8 bu1 = q4_unpack_x4_k32_s8_add(wu_v.s4, wu_v.s5, wu_v.s6, wu_v.s7, Q4FGU3_U(uu, 8), Q4FGU3_U(uu, 12)); \
                Q4FGU3_GRP2(x1, 4, bg1, bu1, p4, p5, p6, p7, q4, q5, q6, q7, 32);                             \
            }                                                                                                 \
        }                                                                                                     \
    }

#define Q4FGU3_SILU_ROW8(PG, PU, SXV, LOFF, RBASE, CH_VR) {                                                   \
    if ((LOFF) + 8 <= (CH_VR)) {                                                                              \
        _Pragma("unroll")                                                                                     \
        for (int r = 0; r < 8; ++r) {                                                                         \
            const float sx_r = (SXV)[r];                                                                      \
            const ushort g_bf = intel_convert_bfloat16_as_ushort(fma((float)(PG)[r], sx_r * dg, bg));         \
            const ushort u_bf = intel_convert_bfloat16_as_ushort(fma((float)(PU)[r], sx_r * du, bu));         \
            const float  gv   = intel_convert_as_bfloat16_float(g_bf);                                        \
            const float  uv   = intel_convert_as_bfloat16_float(u_bf);                                        \
            const float  av   = (gv / (1.0f + exp(-gv))) * uv;                                                \
            const uint   bu_i = as_uint(av);                                                                  \
            act_slm[(LOFF) + r][cg] = (ushort)((bu_i + 0x7FFFu + ((bu_i >> 16) & 1u)) >> 16);                 \
        }                                                                                                     \
    } else if ((LOFF) < (CH_VR)) {                                                                            \
        _Pragma("unroll")                                                                                     \
        for (int r = 0; r < 8; ++r) {                                                                         \
            const int m = (LOFF) + r;                                                                         \
            if (m < (CH_VR)) {                                                                                \
                const float sx_r = Sx[row0 + (RBASE) + m];                                                    \
                const ushort g_bf = intel_convert_bfloat16_as_ushort(fma((float)(PG)[r], sx_r * dg, bg));     \
                const ushort u_bf = intel_convert_bfloat16_as_ushort(fma((float)(PU)[r], sx_r * du, bu));     \
                const float  gv   = intel_convert_as_bfloat16_float(g_bf);                                    \
                const float  uv   = intel_convert_as_bfloat16_float(u_bf);                                    \
                const float  av   = (gv / (1.0f + exp(-gv))) * uv;                                            \
                const uint   bu_i = as_uint(av);                                                              \
                act_slm[m][cg]    = (ushort)((bu_i + 0x7FFFu + ((bu_i >> 16) & 1u)) >> 16);                   \
            }                                                                                                 \
        }                                                                                                     \
    }                                                                                                         \
}

#define Q4FGU3_FWHT_ROW(RI, V, CH_VR)                                                                         \
    if (r0_h + (RI) < (CH_VR)) {                                                                              \
        float lm = 0.0f;                                                                                      \
        _Pragma("unroll")                                                                                     \
        for (int j = 0; j < 8; ++j) (V)[j] = intel_convert_as_bfloat16_float(act_slm[r0_h + (RI)][hbase + j * 16 + lane]) * (float)(char)sraw[j]; \
        q4_fwht128_sg16((V), lane);                                                                           \
        _Pragma("unroll")                                                                                     \
        for (int j = 0; j < 8; ++j) lm = fmax(lm, fabs((V)[j]));                                              \
        lm = sub_group_reduce_max(lm);                                                                        \
        if (lane == 0) slm_max[r0_h + (RI)][hb] = lm;                                                         \
    }
#define Q4FGU3_QST(VR_ARR, RR, RBASE, CH_VR)                                                                  \
    if (r0_h + (RR) < (CH_VR)) {                                                                              \
        const int rm = r0_h + (RR);                                                                           \
        const float amax = (hbn == 4)                                                                         \
            ? fmax(fmax(fmax(slm_max[rm][0], slm_max[rm][1]), fmax(slm_max[rm][2], slm_max[rm][3])), 1e-12f)  \
            : fmax(q4fgu_row_max4(slm_max[rm], hbn), 1e-12f);                                                 \
        if (hb == 0 && lane == 0) OutSx[row0 + (RBASE) + rm] = amax / 127.0f;                                 \
        const float inv_s = 127.0f / amax;                                                                    \
        uchar o[8];                                                                                           \
        _Pragma("unroll")                                                                                     \
        for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp((VR_ARR)[j] * inv_s, -127.0f, 127.0f)); \
        intel_sub_group_block_write_uc8((global uchar*)OutXi8 + (long)(row0 + (RBASE) + rm) * ic + hbase, vload8(0, o)); \
    }
#define Q4FGU3_FWHT_HALF(RBASE, CH_VR) {                                                                      \
    float v0[8], v1[8], v2[8], v3[8];                                                                         \
    const int r0_h = rw * 4;                                                                                  \
    Q4FGU3_FWHT_ROW(0, v0, CH_VR)                                                                             \
    Q4FGU3_FWHT_ROW(1, v1, CH_VR)                                                                             \
    Q4FGU3_FWHT_ROW(2, v2, CH_VR)                                                                             \
    Q4FGU3_FWHT_ROW(3, v3, CH_VR)                                                                             \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                             \
    Q4FGU3_QST(v0, 0, RBASE, CH_VR);                                                                          \
    Q4FGU3_QST(v1, 1, RBASE, CH_VR);                                                                          \
    Q4FGU3_QST(v2, 2, RBASE, CH_VR);                                                                          \
    Q4FGU3_QST(v3, 3, RBASE, CH_VR);                                                                          \
}

#define Q4_FGU_V3_KERNEL(KNAME, IV)                                                                           \
__attribute__((intel_reqd_sub_group_size(16)))                                                                \
kernel void KNAME(                                                                                            \
    global const char*   Xi8,    /* [P, K] int8 (sorted by expert) */                                         \
    global const float*  Sx,     /* [P] fp32 */                                                               \
    global const uint*   W,      /* [E, K/8, 2*I] uint32 (gate=[0..I-1], up=[I..2I-1]) */                      \
    global const ushort* U,      /* [E, K/64, 2*I] uint16 */                                                  \
    global const float*  D,      /* [E, 2*I] fp32 */                                                          \
    global const float*  Bias,   /* [E, 2*I] fp32 or 0 */                                                     \
    global const char*   Signs,  /* [I] int8 (ed.signs for down_proj FWHT-128) */                             \
    global const int*    Tiles,  /* [NTiles, 3] (e, start, len<=128) */                                       \
    global const int*    NTiles,                                                                              \
    global char*         OutXi8, /* [P, I] int8 (sorted by expert) */                                         \
    global float*        OutSx,  /* [P] fp32 */                                                               \
    const int P, const int K, const int E                                                                     \
)                                                                                                             \
{                                                                                                             \
    local ushort act_slm[32][IV] __attribute__((aligned(64)));                                                \
    local float  slm_max[32][(IV) >> 7] __attribute__((aligned(64)));                                         \
                                                                                                              \
    const int wg    = (int)get_group_id(0);                                                                   \
    const int tile  = wg >> 1;                                                                                \
    if (tile >= NTiles[0]) return;                                                                            \
    const int r_sub = wg & 1;                                                                                 \
    const int e     = Tiles[3 * tile + 0];                                                                    \
    const int start = Tiles[3 * tile + 1];                                                                    \
    const int len   = Tiles[3 * tile + 2];                                                                    \
    const int r_off = r_sub * 64;                                                                             \
    const int vr    = min(len - r_off, 64);                                                                   \
    if (vr <= 0) return;                                                                                      \
                                                                                                              \
    const int sg   = (int)get_sub_group_id();                                                                 \
    const int lane = (int)get_sub_group_local_id();                                                           \
    const int row0 = start + r_off;                                                                           \
    const int ic   = (IV);                                                                                    \
    const int nst  = 2 * (IV);                                                                                \
    const int hbn  = (IV) >> 7;                                                                               \
                                                                                                              \
    if (e >= E) {                                                                                             \
        const int rw = sg / hbn;                                                                              \
        const int hb = sg - rw * hbn;                                                                         \
        const uchar8 z8 = (uchar8)(0);                                                                        \
        for (int rr = 0; rr < 8; ++rr) {                                                                      \
            const int r = rw * 8 + rr;                                                                        \
            if (r < vr) {                                                                                     \
                intel_sub_group_block_write_uc8((global uchar*)OutXi8 + (long)(row0 + r) * ic + (hb << 7), z8); \
                if (hb == 0 && lane == 0) OutSx[row0 + r] = 1e-12f / 127.0f;                                  \
            }                                                                                                 \
        }                                                                                                     \
        return;                                                                                               \
    }                                                                                                         \
                                                                                                              \
    const int n_g = sg * 16;                                                                                  \
    const int n_u = (IV) + n_g;                                                                               \
    global const uint*   W_base = W + (long)e * (K >> 3) * nst;                                               \
    global const ushort* U_base = U + (long)e * (K >> 6) * nst;                                               \
    const int n_kb = K >> 6;                                                                                  \
    const int k8   = K >> 3;                                                                                  \
    const int wpt  = 4 * nst;                                                                                 \
    const bool two = (vr > 32);                                                                               \
    const int  nr0 = min(vr, 32);                                                                             \
                                                                                                              \
    /* Initial prefetch of kb=0,1 before K-loop (eliminates cold DRAM/L2 misses on first 2 k-blocks). */      \
    Q4FGU3_PFW(n_g, 0);                                                                                       \
    Q4FGU3_PFW(n_u, 0);                                                                                       \
    if (n_kb > 1) {                                                                                           \
        Q4FGU3_PFW(n_g, 1);                                                                                   \
        Q4FGU3_PFW(n_u, 1);                                                                                   \
    }                                                                                                         \
    if (sg == 0) {                                                                                            \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)(0, row0));          \
        if (two) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)(0, row0 + 32)); \
        if (n_kb > 1) {                                                                                       \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)(32, row0));     \
            if (two) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)(32, row0 + 32)); \
        }                                                                                                     \
    }                                                                                                         \
                                                                                                              \
    int8 p0 = (int8)(0), p1 = (int8)(0), p2 = (int8)(0), p3 = (int8)(0);                                      \
    int8 p4 = (int8)(0), p5 = (int8)(0), p6 = (int8)(0), p7 = (int8)(0);                                      \
    int8 q0 = (int8)(0), q1 = (int8)(0), q2 = (int8)(0), q3 = (int8)(0);                                      \
    int8 q4 = (int8)(0), q5 = (int8)(0), q6 = (int8)(0), q7 = (int8)(0);                                      \
                                                                                                              \
    global const ushort* u_row = U_base;                                                                      \
    if (two) {                                                                                                \
        for (int kb = 0; kb < n_kb; ++kb) { Q4FGU3_KSTEP(1); }                                                \
    } else {                                                                                                  \
        for (int kb = 0; kb < n_kb; ++kb) { Q4FGU3_KSTEP(0); }                                                \
    }                                                                                                         \
                                                                                                              \
    global const float* D_base = D + (long)e * nst;                                                           \
    global const float* B_base = (Bias != 0) ? (Bias + (long)e * nst) : Bias;                                 \
    const int cg = n_g + lane;                                                                                \
    const int cu = n_u + lane;                                                                                \
    const float dg = D_base[cg];                                                                              \
    const float du = D_base[cu];                                                                              \
    const float bg = (B_base != 0) ? B_base[cg] : 0.0f;                                                       \
    const float bu = (B_base != 0) ? B_base[cu] : 0.0f;                                                       \
                                                                                                              \
    const int rw    = sg / hbn;                                                                               \
    const int hb    = sg - rw * hbn;                                                                          \
    const int hbase = hb << 7;                                                                                \
    const uchar8 sraw = intel_sub_group_block_read_uc8((global const uchar*)Signs + hbase);                   \
                                                                                                              \
    /* Half 0: hoisted vload8 row scales -> SiLU -> act_slm -> FWHT -> QST */                                 \
    {                                                                                                         \
        const float8 sxb0 = (nr0 >=  8) ? vload8(0, Sx + row0) : (float8)(0.0f);                              \
        const float8 sxb1 = (nr0 >= 16) ? vload8(1, Sx + row0) : (float8)(0.0f);                              \
        const float8 sxb2 = (nr0 >= 24) ? vload8(2, Sx + row0) : (float8)(0.0f);                              \
        const float8 sxb3 = (nr0 >= 32) ? vload8(3, Sx + row0) : (float8)(0.0f);                              \
        Q4FGU3_SILU_ROW8(p0, q0, sxb0,  0, 0, nr0);                                                           \
        Q4FGU3_SILU_ROW8(p1, q1, sxb1,  8, 0, nr0);                                                           \
        Q4FGU3_SILU_ROW8(p2, q2, sxb2, 16, 0, nr0);                                                           \
        Q4FGU3_SILU_ROW8(p3, q3, sxb3, 24, 0, nr0);                                                           \
    }                                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                             \
    Q4FGU3_FWHT_HALF(0, nr0);                                                                                 \
                                                                                                              \
    /* Half 1: act_slm was already read-only before Half 0's FWHT barrier, so no extra barrier is needed */   \
    /* before writing act_slm here; Half 1's pre-FWHT barrier orders Half 0's slm_max reads before reuse. */  \
    if (two) {                                                                                                \
        const int nr1 = vr - 32;                                                                              \
        {                                                                                                     \
            const float8 sxb0 = (nr1 >=  8) ? vload8(0, Sx + row0 + 32) : (float8)(0.0f);                     \
            const float8 sxb1 = (nr1 >= 16) ? vload8(1, Sx + row0 + 32) : (float8)(0.0f);                     \
            const float8 sxb2 = (nr1 >= 24) ? vload8(2, Sx + row0 + 32) : (float8)(0.0f);                     \
            const float8 sxb3 = (nr1 >= 32) ? vload8(3, Sx + row0 + 32) : (float8)(0.0f);                     \
            Q4FGU3_SILU_ROW8(p4, q4, sxb0,  0, 32, nr1);                                                      \
            Q4FGU3_SILU_ROW8(p5, q5, sxb1,  8, 32, nr1);                                                      \
            Q4FGU3_SILU_ROW8(p6, q6, sxb2, 16, 32, nr1);                                                      \
            Q4FGU3_SILU_ROW8(p7, q7, sxb3, 24, 32, nr1);                                                      \
        }                                                                                                     \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                         \
        Q4FGU3_FWHT_HALF(32, nr1);                                                                            \
    }                                                                                                         \
}

Q4_FGU_V3_KERNEL(qwen4_moe_w4a8_gu_silu_had128_actq8_v3,      512)
Q4_FGU_V3_KERNEL(qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i384, 384)
Q4_FGU_V3_KERNEL(qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i256, 256)
Q4_FGU_V3_KERNEL(qwen4_moe_w4a8_gu_silu_had128_actq8_v3_i128, 128)

#undef Q4_FGU_V3_KERNEL
#undef Q4FGU3_FWHT_HALF
#undef Q4FGU3_QST
#undef Q4FGU3_FWHT_ROW
#undef Q4FGU3_SILU_ROW8
#undef Q4FGU3_KSTEP
#undef Q4FGU3_GRP2
#undef Q4FGU3_MM2
#undef Q4FGU3_LDX
#undef Q4FGU3_LDW
#undef Q4FGU3_PFW
#undef Q4FGU3_U

// =========================================================================
// Track A3 Win H1: 128M x 256N W4A8 XMX DPAS MoE Prefill (256-GRF, 0-spill)
//   Local=256 (16 SGs = 2 M-halves x 8 N-pairs = 2 WGs/Xe-core = 32/32 threads).
//   Halves WG count & Xi8 L2 reads on N=2048 down_proj (NS=8 vs 16), adds initial
//   kb=0,1 prefetch (eliminating 25% cold-start stall on K=512 n_kb=8), and hoists
//   D/B/Sx loads in epilogue. Bit-exact with qwen4_moe_w4a8_dpas_tile128_bf16.
//   Grid: (max_tiles * ceil(N/256), 1, 1), Local: (256, 1, 1)
// =========================================================================
#if !defined(XE_TARGET_DG2) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w4a8_dpas_tile256_bf16(
    global const char*   Xi8,   // [P, K] int8
    global const float*  Sx,    // [P] fp32
    global const uint*   W,     // [E, K/8, N] uint32
    global const ushort* U,     // [E, K/64, N] uint16
    global const float*  D,     // [E, N] fp32
    global const float*  Bias,  // [E, N] fp32 or 0
    global const int*    Perm,  // [P] or 0
    global const int*    Tiles, // [NTiles, 3] (e, start, len<=128)
    global const int*    NTiles,
    global ushort*       C,     // [P, N] BF16
    const int P, const int N, const int K, const int E
) {
    const int NS   = (N + 255) >> 8;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (wg - tile * NS) * 256 + (sg >> 1) * 32;
    if (n0 >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int hrows = (len > 64) ? 64 : 32;
    const int r0    = (sg & 1) * hrows;
    const int vr    = min(len - r0, hrows);
    if (vr <= 0) return;
    const int col0 = n0 + lane;
    const int col1 = col0 + 16;
    const int row0 = start + r0;
    if (e >= E) {
        for (int m = 0; m < vr; ++m) {
            const long dr = (Perm != 0) ? (long)Perm[row0 + m] : (long)(row0 + m);
            if (col0 < N) C[dr * N + col0] = (ushort)0;
            if (col1 < N) C[dr * N + col1] = (ushort)0;
        }
        return;
    }

    global const uint*   W_base = W + (long)e * (K >> 3) * N;
    global const ushort* U_base = U + (long)e * (K >> 6) * N;
    const int  n_kb = K >> 6;
    const int  k8   = K >> 3;
    const bool two  = (vr > 32);
    const int  nr0  = min(vr, 32);

    // Initial prefetch of kb=0,1 before K-loop (huge on short K=512 n_kb=8 down_proj)
    if ((sg & 1) == 0) {
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0,      0));
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0 + 16, 0));
        if (n_kb > 1) {
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0,      8));
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0 + 16, 8));
        }
    }
    if ((sg >> 1) == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)(0, row0));
        if (two) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)(0, row0 + 32));
        if (n_kb > 1) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)(32, row0));
            if (two) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)(32, row0 + 32));
        }
    }

    int8 p0 = (int8)(0), p1 = (int8)(0), p2 = (int8)(0), p3 = (int8)(0);
    int8 p4 = (int8)(0), p5 = (int8)(0), p6 = (int8)(0), p7 = (int8)(0);
    int8 q0, q1, q2, q3, q4, q5, q6, q7;

    #define T256_U(V, S) (ushort)((((V) >> (S)) & (ushort)0xF) + (ushort)1)
    #define T256_LDW(KB)                                                                                \
        wa = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_base, N * 4 - 1, k8 - 1, N * 4 - 1, (int2)(n0,      (KB) * 8)); \
        wb = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_base, N * 4 - 1, k8 - 1, N * 4 - 1, (int2)(n0 + 16, (KB) * 8));
    #define T256_LDX(KB, ROW)                                                                           \
        __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Xi8, K - 1, P - 1, K - 1, (int2)((KB) * 32, (ROW)))
    #define T256_MM(XB, RB, B0, B1, A0, A1)                                                             \
        { const short8 _a = as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
                                      8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)); \
          A0 = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, A0);                                       \
          A1 = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, A1); }
    #define T256_GROUP(XB, KH, B0, B1, A0, A1, A2, A3, A4, A5, A6, A7, NR)                              \
        T256_MM(XB, (KH) + 0, B0, B1, A0, A4);                                                         \
        if ((NR) >  8) T256_MM(XB, (KH) + 1, B0, B1, A1, A5);                                          \
        if ((NR) > 16) T256_MM(XB, (KH) + 2, B0, B1, A2, A6);                                          \
        if ((NR) > 24) T256_MM(XB, (KH) + 3, B0, B1, A3, A7);
    #define T256_KSTEP(TWO)                                                                             \
        if (kb + 2 < n_kb) {                                                                           \
            if ((sg & 1) == 0) {                                                                       \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0,      (kb + 2) * 8)); \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, k8, N * 4, (int2)(n0 + 16, (kb + 2) * 8)); \
            }                                                                                          \
            if ((sg >> 1) == 0) {                                                                      \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, row0)); \
                if (TWO) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((kb + 2) * 32, row0 + 32)); \
            }                                                                                          \
        }                                                                                              \
        const q4_ushort64 x0 = T256_LDX(kb, row0);                                                     \
        const q4_ushort64 x1 = (TWO) ? T256_LDX(kb, row0 + 32) : x0;                                   \
        uint8 wa, wb;                                                                                  \
        T256_LDW(kb);                                                                                  \
        const ushort2 u4 = q4_load_u4x2_safe(u_row, N, n0, lane);                                      \
        u_row += N;                                                                                    \
        const ushort ua = u4.x, ub = u4.y;                                                             \
        {                                                                                              \
            const int8 b0 = q4_unpack_x4_k32_s8_add(wa.s0, wa.s1, wa.s2, wa.s3, T256_U(ua, 0), T256_U(ua, 4)); \
            const int8 b1 = q4_unpack_x4_k32_s8_add(wb.s0, wb.s1, wb.s2, wb.s3, T256_U(ub, 0), T256_U(ub, 4)); \
            T256_GROUP(x0, 0, b0, b1, p0, p1, p2, p3, p4, p5, p6, p7, (TWO) ? 32 : nr0);               \
            if (TWO) { T256_GROUP(x1, 0, b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, 32); }                \
        }                                                                                              \
        {                                                                                              \
            const int8 b0 = q4_unpack_x4_k32_s8_add(wa.s4, wa.s5, wa.s6, wa.s7, T256_U(ua, 8), T256_U(ua, 12)); \
            const int8 b1 = q4_unpack_x4_k32_s8_add(wb.s4, wb.s5, wb.s6, wb.s7, T256_U(ub, 8), T256_U(ub, 12)); \
            T256_GROUP(x0, 4, b0, b1, p0, p1, p2, p3, p4, p5, p6, p7, (TWO) ? 32 : nr0);               \
            if (TWO) { T256_GROUP(x1, 4, b0, b1, q0, q1, q2, q3, q4, q5, q6, q7, 32); }                \
        }

    // Column scales, bias and the row scales of the full 8-row blocks, read after the K loop into registers (one
    // load per 8 rows, all issued together). Reading Sx[] inside each store block made IGC wait on 16 L2 loads per
    // sub-group, one per 2D store: every block is its own basic block, and the store may alias Sx. D and Bias were
    // read again by each half. Same values, same fma: bit-identical output.
    #define T256_SXB(ROFF) (((ROFF) ==  0) ? sxb0 : ((ROFF) ==  8) ? sxb1 : ((ROFF) == 16) ? sxb2 : ((ROFF) == 24) ? sxb3 : \
                            ((ROFF) == 32) ? sxb4 : ((ROFF) == 40) ? sxb5 : ((ROFF) == 48) ? sxb6 : sxb7)
    #define T256_SXLOAD {                                                                                          \
        dc0 = ok0 ? D_base[col0] : 0.0f;                                                                           \
        dc1 = ok1 ? D_base[col1] : 0.0f;                                                                           \
        bc0 = (ok0 && B_base != 0) ? B_base[col0] : 0.0f;                                                          \
        bc1 = (ok1 && B_base != 0) ? B_base[col1] : 0.0f;                                                          \
        if (vr >=  8) sxb0 = vload8(0, Sx + row0);                                                                 \
        if (vr >= 16) sxb1 = vload8(1, Sx + row0);                                                                 \
        if (vr >= 24) sxb2 = vload8(2, Sx + row0);                                                                 \
        if (vr >= 32) sxb3 = vload8(3, Sx + row0);                                                                 \
        if (vr >= 40) sxb4 = vload8(4, Sx + row0);                                                                 \
        if (vr >= 48) sxb5 = vload8(5, Sx + row0);                                                                 \
        if (vr >= 56) sxb6 = vload8(6, Sx + row0);                                                                 \
        if (vr >= 64) sxb7 = vload8(7, Sx + row0);                                                                 \
    }
    #define T256_ST(ACC, ROFF, CB, COL, OK, DC, BC) {                                                              \
        if ((ROFF) + 8 <= vr) {                                                                                    \
            ushort ob[8];                                                                                          \
            _Pragma("unroll")                                                                                      \
            for (int r = 0; r < 8; ++r) ob[r] = intel_convert_bfloat16_as_ushort(fma((float)(ACC)[r], T256_SXB(ROFF)[r] * (DC), (BC))); \
            if ((CB) == 0 || n0 + 16 < N)                                                                          \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, N * 2, P, N * 2, (int2)(n0 + 16 * (CB), row0 + (ROFF)), ob); \
        } else if (OK) {                                                                                           \
            for (int r = 0; r < 8; ++r) { const int m = (ROFF) + r; if (m < vr) C[(long)(row0 + m) * N + (COL)] = intel_convert_bfloat16_as_ushort(fma((float)(ACC)[r], Sx[row0 + m] * (DC), (BC))); } \
        }                                                                                                          \
    }
    #define T256_SC(ACC, ROFF, COL, OK, DC, BC) {                                                                  \
        if (OK) for (int r = 0; r < 8; ++r) {                                                                      \
            const int m = (ROFF) + r;                                                                              \
            if (m < vr) C[(long)Perm[row0 + m] * N + (COL)] = intel_convert_bfloat16_as_ushort(fma((float)(ACC)[r], Sx[row0 + m] * (DC), (BC))); \
        }                                                                                                          \
    }
    #define T256_ST2(A, B, ROFF) if ((ROFF) < vr) { T256_ST(A, ROFF, 0, col0, ok0, dc0, bc0); T256_ST(B, ROFF, 1, col1, ok1, dc1, bc1); }
    #define T256_SC2(A, B, ROFF) if ((ROFF) < vr) { T256_SC(A, ROFF, col0, ok0, dc0, bc0); T256_SC(B, ROFF, col1, ok1, dc1, bc1); }
    #define T256_EPI(A0, A1, A2, A3, A4, A5, A6, A7, R0) {                                                         \
        if (Perm == 0) {                                                                                           \
            T256_ST2(A0, A4, (R0) + 0); T256_ST2(A1, A5, (R0) + 8); T256_ST2(A2, A6, (R0) + 16); T256_ST2(A3, A7, (R0) + 24); \
        } else {                                                                                                   \
            T256_SC2(A0, A4, (R0) + 0); T256_SC2(A1, A5, (R0) + 8); T256_SC2(A2, A6, (R0) + 16); T256_SC2(A3, A7, (R0) + 24); \
        }                                                                                                          \
    }

    global const ushort* u_row = U_base;
    global const float* D_base = D + (long)e * N;
    global const float* B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;
    const bool ok0 = (col0 < N), ok1 = (col1 < N);
    float dc0, dc1, bc0, bc1;
    float8 sxb0 = (float8)(0.0f), sxb1 = (float8)(0.0f), sxb2 = (float8)(0.0f), sxb3 = (float8)(0.0f);
    float8 sxb4 = (float8)(0.0f), sxb5 = (float8)(0.0f), sxb6 = (float8)(0.0f), sxb7 = (float8)(0.0f);
    if (two) {
        q0 = (int8)(0); q1 = (int8)(0); q2 = (int8)(0); q3 = (int8)(0);
        q4 = (int8)(0); q5 = (int8)(0); q6 = (int8)(0); q7 = (int8)(0);
        for (int kb = 0; kb < n_kb; ++kb) { T256_KSTEP(1) }
        T256_SXLOAD
        T256_EPI(q0, q1, q2, q3, q4, q5, q6, q7, 32);
    } else {
        for (int kb = 0; kb < n_kb; ++kb) { T256_KSTEP(0) }
        T256_SXLOAD
    }
    T256_EPI(p0, p1, p2, p3, p4, p5, p6, p7, 0);
    #undef T256_EPI
    #undef T256_SXLOAD
    #undef T256_SXB
    #undef T256_SC2
    #undef T256_ST2
    #undef T256_SC
    #undef T256_ST
    #undef T256_KSTEP
    #undef T256_GROUP
    #undef T256_MM
    #undef T256_LDX
    #undef T256_LDW
    #undef T256_U
}
#endif // !XE_TARGET_DG2

// =========================================================================
// Wave 5A: Expert-Stationary 128-Token Tile W3A8 XMX DPAS MoE Prefill (256-GRF, 0-spill)
//   One 32-row x 64-byte Xi8 load per k64 chunk (2 loads for 64 rows), single-unpack reuse of
//   each 3-bit k32 block across both x0 (rows 0..31) and x1 (rows 32..63), zero-duplicate W
//   and Xi8 prefetch across all active subgroups (with initial kb=0,1 warm prefetch), and a
//   paired epilogue that shares Sx/Perm vload8 across both 16-column halves.
// =========================================================================
#if !defined(XE_TARGET_DG2)
#define W3_LDX(KB, ROW) \
    __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Xi8, K - 1, P - 1, K - 1, (int2)((KB) * 32, (ROW)))
#define W3_LDW(COL, KB) \
    __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_base, N * 4 - 1, w_rows - 1, N * 4 - 1, (int2)((COL), (KB) * 6))
#define W3_PFW(COL, KB) \
    intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, N * 4, w_rows, N * 4, (int2)((COL), (KB) * 6))
#define W3_PFX(KB, ROW) \
    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((KB) * 32, (ROW)))
#define W3_U(V, S) (ushort)((((V) >> (S)) & (ushort)0xF) + (ushort)1)
#define W3_A(XB, BASE) as_short8(__builtin_shufflevector((XB), (XB), \
    (BASE) + 0, (BASE) + 1, (BASE) + 2, (BASE) + 3, (BASE) + 4, (BASE) + 5, (BASE) + 6, (BASE) + 7))
/* RB is the 8-row block. k-half 0 is ushorts [8*RB, 8*RB+8); k-half 1 is [32+8*RB, ...). */
#define W3_ACC1(XB, OFF, B, ACC) { \
    const short8 _a = W3_A(XB, (OFF)); \
    ACC = intel_sub_group_i8_i8_matrix_mad_k32(_a, (B), ACC); \
}
#define W3_PUT_PAIR(AC, AD, OFF) { \
    if (Perm == 0) { \
        if ((OFF) + 8 <= rows) { \
            const float8 _sxb = vload8((OFF) >> 3, Sx + row0); \
            ushort _ob0[8]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) _ob0[_r] = intel_convert_bfloat16_as_ushort(fma((float)(AC)[_r], _sxb[_r] * dc0, bc0)); \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, cbw, P, cbw, (int2)(n0, row0 + (OFF)), _ob0); \
            if (live1) { \
                ushort _ob1[8]; \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) _ob1[_r] = intel_convert_bfloat16_as_ushort(fma((float)(AD)[_r], _sxb[_r] * dc1, bc1)); \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, cbw, P, cbw, (int2)(n0 + 16, row0 + (OFF)), _ob1); \
            } \
        } else { \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _m = (OFF) + _r; \
                if (_m < rows) { \
                    const float _sx_m = Sx[row0 + _m]; \
                    const long _dr = (long)(row0 + _m); \
                    if (col < N) C[_dr * N + col] = intel_convert_bfloat16_as_ushort(fma((float)(AC)[_r], _sx_m * dc0, bc0)); \
                    if (live1 && col1 < N) C[_dr * N + col1] = intel_convert_bfloat16_as_ushort(fma((float)(AD)[_r], _sx_m * dc1, bc1)); \
                } \
            } \
        } \
    } else { \
        if ((OFF) + 8 <= rows) { \
            const float8 _sxb = vload8((OFF) >> 3, Sx + row0); \
            const int8   _prb = vload8((OFF) >> 3, Perm + row0); \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const long _dr = (long)_prb[_r]; \
                const float _sx_m = _sxb[_r]; \
                if (col < N) C[_dr * N + col] = intel_convert_bfloat16_as_ushort(fma((float)(AC)[_r], _sx_m * dc0, bc0)); \
                if (live1 && col1 < N) C[_dr * N + col1] = intel_convert_bfloat16_as_ushort(fma((float)(AD)[_r], _sx_m * dc1, bc1)); \
            } \
        } else { \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _m = (OFF) + _r; \
                if (_m < rows) { \
                    const long _dr = (long)Perm[row0 + _m]; \
                    const float _sx_m = Sx[row0 + _m]; \
                    if (col < N) C[_dr * N + col] = intel_convert_bfloat16_as_ushort(fma((float)(AC)[_r], _sx_m * dc0, bc0)); \
                    if (live1 && col1 < N) C[_dr * N + col1] = intel_convert_bfloat16_as_ushort(fma((float)(AD)[_r], _sx_m * dc1, bc1)); \
                } \
            } \
        } \
    } \
}
/* Separate 64-row (TWO) and <=32-row (ONE) K-step macros so Half-1 accumulators (ac4..7, ad4..7)
   remain scoped strictly inside if(two). Each k32 block (b0c, b0d, b1c, b1d) is unpacked ONCE
   and reused across both x0 (rows 0..31) and x1 (rows 32..63). */
#define W3_KSTEP_TWO() \
    if (kb + 2 < n_kb) { \
        if (pf_w) { \
            W3_PFW(n0, kb + 2); \
            if (live1) W3_PFW(n0 + 16, kb + 2); \
        } \
        if (pf_x) { \
            W3_PFX(kb + 2, row0); \
            W3_PFX(kb + 2, row0 + 32); \
        } \
    } \
    { \
        const uint8 wc = W3_LDW(n0, kb); \
        const uint8 wd = W3_LDW(n0 + 16, kb); \
        const ushort2 u2 = q4_load_u4x2_safe(u_row, N, n0, lane); \
        u_row += N; \
        const q4_ushort64 x0 = W3_LDX(kb, row0); \
        const q4_ushort64 x1 = W3_LDX(kb, row0 + 32); \
        { \
            const int8 b0c = q4_unpack_x3_k32_s8_us(wc.s0, wc.s1, wc.s2, W3_U(u2.x, 0), W3_U(u2.x, 4)); \
            W3_ACC1(x0,  0, b0c, ac0); W3_ACC1(x0,  8, b0c, ac1); W3_ACC1(x0, 16, b0c, ac2); W3_ACC1(x0, 24, b0c, ac3); \
            W3_ACC1(x1,  0, b0c, ac4); W3_ACC1(x1,  8, b0c, ac5); W3_ACC1(x1, 16, b0c, ac6); W3_ACC1(x1, 24, b0c, ac7); \
        } \
        { \
            const int8 b0d = q4_unpack_x3_k32_s8_us(wd.s0, wd.s1, wd.s2, W3_U(u2.y, 0), W3_U(u2.y, 4)); \
            W3_ACC1(x0,  0, b0d, ad0); W3_ACC1(x0,  8, b0d, ad1); W3_ACC1(x0, 16, b0d, ad2); W3_ACC1(x0, 24, b0d, ad3); \
            W3_ACC1(x1,  0, b0d, ad4); W3_ACC1(x1,  8, b0d, ad5); W3_ACC1(x1, 16, b0d, ad6); W3_ACC1(x1, 24, b0d, ad7); \
        } \
        { \
            const int8 b1c = q4_unpack_x3_k32_s8_us(wc.s3, wc.s4, wc.s5, W3_U(u2.x, 8), W3_U(u2.x, 12)); \
            W3_ACC1(x0, 32, b1c, ac0); W3_ACC1(x0, 40, b1c, ac1); W3_ACC1(x0, 48, b1c, ac2); W3_ACC1(x0, 56, b1c, ac3); \
            W3_ACC1(x1, 32, b1c, ac4); W3_ACC1(x1, 40, b1c, ac5); W3_ACC1(x1, 48, b1c, ac6); W3_ACC1(x1, 56, b1c, ac7); \
        } \
        { \
            const int8 b1d = q4_unpack_x3_k32_s8_us(wd.s3, wd.s4, wd.s5, W3_U(u2.y, 8), W3_U(u2.y, 12)); \
            W3_ACC1(x0, 32, b1d, ad0); W3_ACC1(x0, 40, b1d, ad1); W3_ACC1(x0, 48, b1d, ad2); W3_ACC1(x0, 56, b1d, ad3); \
            W3_ACC1(x1, 32, b1d, ad4); W3_ACC1(x1, 40, b1d, ad5); W3_ACC1(x1, 48, b1d, ad6); W3_ACC1(x1, 56, b1d, ad7); \
        } \
    }
#define W3_KSTEP_ONE() \
    if (kb + 2 < n_kb) { \
        if (pf_w) { \
            W3_PFW(n0, kb + 2); \
            if (live1) W3_PFW(n0 + 16, kb + 2); \
        } \
        if (pf_x) { \
            W3_PFX(kb + 2, row0); \
        } \
    } \
    { \
        const uint8 wc = W3_LDW(n0, kb); \
        const uint8 wd = W3_LDW(n0 + 16, kb); \
        const ushort2 u2 = q4_load_u4x2_safe(u_row, N, n0, lane); \
        u_row += N; \
        const q4_ushort64 x0 = W3_LDX(kb, row0); \
        { \
            const int8 b0c = q4_unpack_x3_k32_s8_us(wc.s0, wc.s1, wc.s2, W3_U(u2.x, 0), W3_U(u2.x, 4)); \
            W3_ACC1(x0,  0, b0c, ac0); W3_ACC1(x0,  8, b0c, ac1); W3_ACC1(x0, 16, b0c, ac2); W3_ACC1(x0, 24, b0c, ac3); \
        } \
        { \
            const int8 b0d = q4_unpack_x3_k32_s8_us(wd.s0, wd.s1, wd.s2, W3_U(u2.y, 0), W3_U(u2.y, 4)); \
            W3_ACC1(x0,  0, b0d, ad0); W3_ACC1(x0,  8, b0d, ad1); W3_ACC1(x0, 16, b0d, ad2); W3_ACC1(x0, 24, b0d, ad3); \
        } \
        { \
            const int8 b1c = q4_unpack_x3_k32_s8_us(wc.s3, wc.s4, wc.s5, W3_U(u2.x, 8), W3_U(u2.x, 12)); \
            W3_ACC1(x0, 32, b1c, ac0); W3_ACC1(x0, 40, b1c, ac1); W3_ACC1(x0, 48, b1c, ac2); W3_ACC1(x0, 56, b1c, ac3); \
        } \
        { \
            const int8 b1d = q4_unpack_x3_k32_s8_us(wd.s3, wd.s4, wd.s5, W3_U(u2.y, 8), W3_U(u2.y, 12)); \
            W3_ACC1(x0, 32, b1d, ad0); W3_ACC1(x0, 40, b1d, ad1); W3_ACC1(x0, 48, b1d, ad2); W3_ACC1(x0, 56, b1d, ad3); \
        } \
    }
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w3a8_dpas_tile128_bf16(
    global const char*   Xi8,   // [P, K] int8
    global const float*  Sx,    // [P] fp32
    global const uint*   W,     // [E, 3*(K/32), N] uint32
    global const ushort* U,     // [E, K/64, N] uint16
    global const float*  D,     // [E, N] fp32
    global const float*  Bias,  // [E, N] fp32 or 0
    global const int*    Perm,  // [P] or 0
    global const int*    Tiles, // [NTiles, 3] (e, start, len<=128)
    global const int*    NTiles,
    global ushort*       C,     // [P, N] BF16
    const int P, const int N, const int K, const int E
) {
    const int NS   = (N + 127) >> 7;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    const int nt   = NTiles[0];
    if (tile >= nt) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int sg   = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int ws   = wg - tile * NS;
    int n0, row0, hlen;
    if (len <= 64) {
        n0   = ws * 256 + sg * 32;
        row0 = start;
        hlen = len;
    } else {
        n0   = ws * 128 + (sg & 3) * 32;
        row0 = start + (sg >> 2) * 64;
        hlen = len - (sg >> 2) * 64;
    }
    if (n0 >= N || hlen <= 0) return;
    const int col   = n0 + lane;
    const int col1  = n0 + 16 + lane;
    const int live1 = (n0 + 16 < N);
    /* Each SG owns at most 64 rows. len>64 puts the high half on sg 4..7. */
    const int rows  = (hlen > 64) ? 64 : hlen;
    const bool two  = (rows > 32);
    const bool pf_w = (len <= 64) || (sg < 4);
    const bool pf_x = (len <= 64) ? (sg == 0) : ((sg & 3) == 0);

    if (e >= E) {
        for (int m = 0; m < hlen; ++m) {
            const long dr = (Perm != 0) ? (long)Perm[row0 + m] : (long)(row0 + m);
            if (col  < N) C[dr * N + col]  = (ushort)0;
            if (col1 < N) C[dr * N + col1] = (ushort)0;
        }
        return;
    }

    const int w_rows = (K >> 5) * 3;
    global const uint*   W_base = W + (long)e * w_rows * N;
    global const ushort* U_base = U + (long)e * (K >> 6) * N;
    const int n_kb = K >> 6;

    /* Initial prefetch of kb=0,1 before the K-loop (zero duplicate W or Xi8 prefetches). */
    if (n_kb > 0) {
        if (pf_w) {
            W3_PFW(n0, 0);
            if (live1) W3_PFW(n0 + 16, 0);
            if (n_kb > 1) {
                W3_PFW(n0, 1);
                if (live1) W3_PFW(n0 + 16, 1);
            }
        }
        if (pf_x) {
            W3_PFX(0, row0);
            if (two) W3_PFX(0, row0 + 32);
            if (n_kb > 1) {
                W3_PFX(1, row0);
                if (two) W3_PFX(1, row0 + 32);
            }
        }
    }

    int8 ac0 = (int8)(0), ac1 = (int8)(0), ac2 = (int8)(0), ac3 = (int8)(0);
    int8 ad0 = (int8)(0), ad1 = (int8)(0), ad2 = (int8)(0), ad3 = (int8)(0);
    global const ushort* u_row = U_base;
    const int cbw = N * 2;
    global const float* D_base = D + (long)e * N;
    global const float* B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;
    float dc0 = 0.0f, bc0 = 0.0f, dc1 = 0.0f, bc1 = 0.0f;

    if (two) {
        int8 ac4 = (int8)(0), ac5 = (int8)(0), ac6 = (int8)(0), ac7 = (int8)(0);
        int8 ad4 = (int8)(0), ad5 = (int8)(0), ad6 = (int8)(0), ad7 = (int8)(0);
        for (int kb = 0; kb < n_kb; ++kb) { W3_KSTEP_TWO() }
        if (col < N) {
            dc0 = D_base[col];
            bc0 = (B_base != 0) ? B_base[col] : 0.0f;
        }
        if (live1 && col1 < N) {
            dc1 = D_base[col1];
            bc1 = (B_base != 0) ? B_base[col1] : 0.0f;
        }
        /* Emit Half 1 first inside if(two) so ac4..7 and ad4..7 die immediately (0 B spill). */
        W3_PUT_PAIR(ac4, ad4, 32);
        if (rows > 40) W3_PUT_PAIR(ac5, ad5, 40);
        if (rows > 48) W3_PUT_PAIR(ac6, ad6, 48);
        if (rows > 56) W3_PUT_PAIR(ac7, ad7, 56);
    } else {
        for (int kb = 0; kb < n_kb; ++kb) { W3_KSTEP_ONE() }
        if (col < N) {
            dc0 = D_base[col];
            bc0 = (B_base != 0) ? B_base[col] : 0.0f;
        }
        if (live1 && col1 < N) {
            dc1 = D_base[col1];
            bc1 = (B_base != 0) ? B_base[col1] : 0.0f;
        }
    }

    W3_PUT_PAIR(ac0, ad0,  0);
    if (rows >  8) W3_PUT_PAIR(ac1, ad1,  8);
    if (rows > 16) W3_PUT_PAIR(ac2, ad2, 16);
    if (rows > 24) W3_PUT_PAIR(ac3, ad3, 24);
}
#undef W3_KSTEP_ONE
#undef W3_KSTEP_TWO
#undef W3_PUT_PAIR
#undef W3_ACC1
#undef W3_A
#undef W3_U
#undef W3_PFX
#undef W3_PFW
#undef W3_LDW
#undef W3_LDX

// =========================================================================
// Wave 5B: Fused XeBit3 MoE gate_up + SiLU*up + FWHT-128 + INT8 actq8 (256-GRF, 0-spill)
//   Bit-exact with unfused qwen4_moe_w3a8_dpas_tile128_bf16 + qwen4_moe_silu_actq8_had128.
//   Eliminates writing & re-reading d_exp_gu_ ([P, 2*I] BF16) and k_moe_silu_actq8_.
//   Half-K Xi8 loads (m32k16v1, 32 GRFs for x0+x1) keep single-unpack 64-row reuse at 0 B spill.
//   - I = 512: Local = (512, 1, 1) (32 SGs), 1 pass, Grid = (max_tiles * 2, 1, 1), SLM = 33,280 B.
//   - I = 640: Local = (320, 1, 1) (20 SGs), 2 passes x 320 cols (Xe2 256-GRF max WG = 512),
//              Grid = (max_tiles * 2, 1, 1), SLM = 62,080 B (< 64 KiB).
// =========================================================================
#define W3FGU_U(V, S) (ushort)((((V) >> (S)) & (ushort)0xF) + (ushort)1)
#define W3FGU_PFW(COL, KB) \
    intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_base, wpt, w_rows, wpt, (int2)((COL), (KB) * 6))
#define W3FGU_PFX(KB, ROW) \
    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, P, K, (int2)((KB) * 32, (ROW)))
#define W3FGU_LDW(COL, KB) \
    __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_base, wpt - 1, w_rows - 1, wpt - 1, (int2)((COL), (KB) * 6))
#define W3FGU_LDX_H(KB, KH, ROW) \
    __builtin_IB_subgroup_block_read_flat_u16_m32k16v1((long)Xi8, K - 1, P - 1, K - 1, (int2)((KB) * 32 + (KH) * 16, (ROW)))
#define W3FGU_MM1(XB, RB, B, ACC) { \
    const short8 _a = as_short8(__builtin_shufflevector((XB), (XB), \
        8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, \
        8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)); \
    ACC = intel_sub_group_i8_i8_matrix_mad_k32(_a, (B), ACC); \
}
#define W3FGU_KSTEP_TWO(NG, NU) \
    if (kb + 2 < n_kb) { \
        W3FGU_PFW((NG), kb + 2); \
        W3FGU_PFW((NU), kb + 2); \
        if (sg == 0) { \
            W3FGU_PFX(kb + 2, row0); \
            W3FGU_PFX(kb + 2, row0 + 32); \
        } \
    } \
    { \
        const uint8 wg_v = W3FGU_LDW((NG), kb); \
        const uint8 wu_v = W3FGU_LDW((NU), kb); \
        const ushort ug = intel_sub_group_block_read_us(u_row + (NG)); \
        const ushort uu = intel_sub_group_block_read_us(u_row + (NU)); \
        u_row += nst; \
        { \
            const q4_ushort32 x0 = W3FGU_LDX_H(kb, 0, row0); \
            const q4_ushort32 x1 = W3FGU_LDX_H(kb, 0, row0 + 32); \
            { \
                const int8 bg0 = q4_unpack_x3_k32_s8_us(wg_v.s0, wg_v.s1, wg_v.s2, W3FGU_U(ug, 0), W3FGU_U(ug, 4)); \
                W3FGU_MM1(x0, 0, bg0, p0); W3FGU_MM1(x0, 1, bg0, p1); W3FGU_MM1(x0, 2, bg0, p2); W3FGU_MM1(x0, 3, bg0, p3); \
                W3FGU_MM1(x1, 0, bg0, p4); W3FGU_MM1(x1, 1, bg0, p5); W3FGU_MM1(x1, 2, bg0, p6); W3FGU_MM1(x1, 3, bg0, p7); \
            } \
            { \
                const int8 bu0 = q4_unpack_x3_k32_s8_us(wu_v.s0, wu_v.s1, wu_v.s2, W3FGU_U(uu, 0), W3FGU_U(uu, 4)); \
                W3FGU_MM1(x0, 0, bu0, q0); W3FGU_MM1(x0, 1, bu0, q1); W3FGU_MM1(x0, 2, bu0, q2); W3FGU_MM1(x0, 3, bu0, q3); \
                W3FGU_MM1(x1, 0, bu0, q4); W3FGU_MM1(x1, 1, bu0, q5); W3FGU_MM1(x1, 2, bu0, q6); W3FGU_MM1(x1, 3, bu0, q7); \
            } \
        } \
        { \
            const q4_ushort32 x0 = W3FGU_LDX_H(kb, 1, row0); \
            const q4_ushort32 x1 = W3FGU_LDX_H(kb, 1, row0 + 32); \
            { \
                const int8 bg1 = q4_unpack_x3_k32_s8_us(wg_v.s3, wg_v.s4, wg_v.s5, W3FGU_U(ug, 8), W3FGU_U(ug, 12)); \
                W3FGU_MM1(x0, 0, bg1, p0); W3FGU_MM1(x0, 1, bg1, p1); W3FGU_MM1(x0, 2, bg1, p2); W3FGU_MM1(x0, 3, bg1, p3); \
                W3FGU_MM1(x1, 0, bg1, p4); W3FGU_MM1(x1, 1, bg1, p5); W3FGU_MM1(x1, 2, bg1, p6); W3FGU_MM1(x1, 3, bg1, p7); \
            } \
            { \
                const int8 bu1 = q4_unpack_x3_k32_s8_us(wu_v.s3, wu_v.s4, wu_v.s5, W3FGU_U(uu, 8), W3FGU_U(uu, 12)); \
                W3FGU_MM1(x0, 0, bu1, q0); W3FGU_MM1(x0, 1, bu1, q1); W3FGU_MM1(x0, 2, bu1, q2); W3FGU_MM1(x0, 3, bu1, q3); \
                W3FGU_MM1(x1, 0, bu1, q4); W3FGU_MM1(x1, 1, bu1, q5); W3FGU_MM1(x1, 2, bu1, q6); W3FGU_MM1(x1, 3, bu1, q7); \
            } \
        } \
    }
#define W3FGU_KSTEP_ONE(NG, NU) \
    if (kb + 2 < n_kb) { \
        W3FGU_PFW((NG), kb + 2); \
        W3FGU_PFW((NU), kb + 2); \
        if (sg == 0) { \
            W3FGU_PFX(kb + 2, row0); \
        } \
    } \
    { \
        const uint8 wg_v = W3FGU_LDW((NG), kb); \
        const uint8 wu_v = W3FGU_LDW((NU), kb); \
        const ushort ug = intel_sub_group_block_read_us(u_row + (NG)); \
        const ushort uu = intel_sub_group_block_read_us(u_row + (NU)); \
        u_row += nst; \
        { \
            const q4_ushort32 x0 = W3FGU_LDX_H(kb, 0, row0); \
            { \
                const int8 bg0 = q4_unpack_x3_k32_s8_us(wg_v.s0, wg_v.s1, wg_v.s2, W3FGU_U(ug, 0), W3FGU_U(ug, 4)); \
                W3FGU_MM1(x0, 0, bg0, p0); \
                if (nr0 >  8) W3FGU_MM1(x0, 1, bg0, p1); \
                if (nr0 > 16) W3FGU_MM1(x0, 2, bg0, p2); \
                if (nr0 > 24) W3FGU_MM1(x0, 3, bg0, p3); \
            } \
            { \
                const int8 bu0 = q4_unpack_x3_k32_s8_us(wu_v.s0, wu_v.s1, wu_v.s2, W3FGU_U(uu, 0), W3FGU_U(uu, 4)); \
                W3FGU_MM1(x0, 0, bu0, q0); \
                if (nr0 >  8) W3FGU_MM1(x0, 1, bu0, q1); \
                if (nr0 > 16) W3FGU_MM1(x0, 2, bu0, q2); \
                if (nr0 > 24) W3FGU_MM1(x0, 3, bu0, q3); \
            } \
        } \
        { \
            const q4_ushort32 x0 = W3FGU_LDX_H(kb, 1, row0); \
            { \
                const int8 bg1 = q4_unpack_x3_k32_s8_us(wg_v.s3, wg_v.s4, wg_v.s5, W3FGU_U(ug, 8), W3FGU_U(ug, 12)); \
                W3FGU_MM1(x0, 0, bg1, p0); \
                if (nr0 >  8) W3FGU_MM1(x0, 1, bg1, p1); \
                if (nr0 > 16) W3FGU_MM1(x0, 2, bg1, p2); \
                if (nr0 > 24) W3FGU_MM1(x0, 3, bg1, p3); \
            } \
            { \
                const int8 bu1 = q4_unpack_x3_k32_s8_us(wu_v.s3, wu_v.s4, wu_v.s5, W3FGU_U(uu, 8), W3FGU_U(uu, 12)); \
                W3FGU_MM1(x0, 0, bu1, q0); \
                if (nr0 >  8) W3FGU_MM1(x0, 1, bu1, q1); \
                if (nr0 > 16) W3FGU_MM1(x0, 2, bu1, q2); \
                if (nr0 > 24) W3FGU_MM1(x0, 3, bu1, q3); \
            } \
        } \
    }
#define W3FGU_SILU_STORE8(DST_SLM, DST_ROW0, DST_COL, PG, PU, LOFF, RBASE, CH_VR, DG, BG, DU, BU) { \
    if ((LOFF) < (CH_VR)) { \
        _Pragma("unroll") \
        for (int _r = 0; _r < 8; ++_r) { \
            const int _m = (LOFF) + _r; \
            if (_m < (CH_VR)) { \
                const float _sx = Sx[row0 + (RBASE) + _m]; \
                const ushort _g_bf = intel_convert_bfloat16_as_ushort(fma((float)(PG)[_r], _sx * (DG), (BG))); \
                const ushort _u_bf = intel_convert_bfloat16_as_ushort(fma((float)(PU)[_r], _sx * (DU), (BU))); \
                const float  _gv   = intel_convert_as_bfloat16_float(_g_bf); \
                const float  _uv   = intel_convert_as_bfloat16_float(_u_bf); \
                const float  _av   = (_gv / (1.0f + exp(-_gv))) * _uv; \
                const uint   _bi   = as_uint(_av); \
                (DST_SLM)[(DST_ROW0) + _m][(DST_COL)] = (ushort)((_bi + 0x7FFFu + ((_bi >> 16) & 1u)) >> 16); \
            } \
        } \
    } \
}
#define W3FGU_I512_FWHT_ROW(RI, V, CH_VR) \
    if (r0_h + (RI) < (CH_VR)) { \
        const int _rm = r0_h + (RI); \
        float _lm = 0.0f; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) \
            (V)[_j] = intel_convert_as_bfloat16_float(act_slm[_rm][hbase + _j * 16 + lane]) * (float)(char)sraw[_j]; \
        q4_fwht128_sg16((V), lane); \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) _lm = fmax(_lm, fabs((V)[_j])); \
        _lm = sub_group_reduce_max(_lm); \
        if (lane == 0) slm_max[_rm][hb] = _lm; \
    }
#define W3FGU_I512_QST(V, RI, RBASE, CH_VR) \
    if (r0_h + (RI) < (CH_VR)) { \
        const int _rm = r0_h + (RI); \
        const float _amax = fmax(fmax(fmax(slm_max[_rm][0], slm_max[_rm][1]), fmax(slm_max[_rm][2], slm_max[_rm][3])), 1e-12f); \
        if (hb == 0 && lane == 0) OutSx[row0 + (RBASE) + _rm] = _amax / 127.0f; \
        const float _inv_s = 127.0f / _amax; \
        uchar _o[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) \
            _o[_j] = (uchar)(char)(int)rint(clamp((V)[_j] * _inv_s, -127.0f, 127.0f)); \
        intel_sub_group_block_write_uc8((global uchar*)OutXi8 + (long)(row0 + (RBASE) + _rm) * 512 + hbase, vload8(0, _o)); \
    }
#define W3FGU_I512_FWHT_HALF(RBASE, CH_VR) { \
    float _v0[8], _v1[8], _v2[8], _v3[8]; \
    const int r0_h = rw * 4; \
    W3FGU_I512_FWHT_ROW(0, _v0, CH_VR) \
    W3FGU_I512_FWHT_ROW(1, _v1, CH_VR) \
    W3FGU_I512_FWHT_ROW(2, _v2, CH_VR) \
    W3FGU_I512_FWHT_ROW(3, _v3, CH_VR) \
    barrier(CLK_LOCAL_MEM_FENCE); \
    W3FGU_I512_QST(_v0, 0, RBASE, CH_VR); \
    W3FGU_I512_QST(_v1, 1, RBASE, CH_VR); \
    W3FGU_I512_QST(_v2, 2, RBASE, CH_VR); \
    W3FGU_I512_QST(_v3, 3, RBASE, CH_VR); \
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w3a8_gu_silu_had128_actq8_i512(
    global const char*   Xi8,    // [P, K] int8 (sorted by expert)
    global const float*  Sx,     // [P] fp32
    global const uint*   W,      // [E, 3*(K/32), 1024] uint32 (gate=[0..511], up=[512..1023])
    global const ushort* U,      // [E, K/64, 1024] uint16
    global const float*  D,      // [E, 1024] fp32
    global const float*  Bias,   // [E, 1024] fp32 or 0
    global const char*   Signs,  // [512] int8 (ed.signs for down_proj FWHT-128)
    global const int*    Tiles,  // [NTiles, 3] (e, start, len<=128)
    global const int*    NTiles,
    global char*         OutXi8, // [P, 512] int8 (sorted by expert)
    global float*        OutSx,  // [P] fp32
    const int P, const int K, const int E
) {
    local ushort act_slm[32][512] __attribute__((aligned(64)));
    local float  slm_max[32][4]   __attribute__((aligned(64)));

    const int wg    = (int)get_group_id(0);
    const int tile  = wg >> 1;
    if (tile >= NTiles[0]) return;
    const int r_sub = wg & 1;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int r_off = r_sub * 64;
    const int vr    = min(len - r_off, 64);
    if (vr <= 0) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row0 = start + r_off;
    const int nst  = 1024;
    const int rw   = sg >> 2;
    const int hb   = sg & 3;
    const int hbase = hb << 7;

    if (e >= E) {
        const uchar8 z8 = (uchar8)(0);
        for (int rr = 0; rr < 8; ++rr) {
            const int r = rw * 8 + rr;
            if (r < vr) {
                intel_sub_group_block_write_uc8((global uchar*)OutXi8 + (long)(row0 + r) * 512 + hbase, z8);
                if (hb == 0 && lane == 0) OutSx[row0 + r] = 1e-12f / 127.0f;
            }
        }
        return;
    }

    const int n_g    = sg * 16;
    const int n_u    = 512 + n_g;
    const int w_rows = (K >> 5) * 3;
    const int n_kb   = K >> 6;
    const int wpt    = 4 * nst;
    global const uint*   W_base = W + (long)e * w_rows * nst;
    global const ushort* U_base = U + (long)e * n_kb * nst;
    const bool two = (vr > 32);
    const int  nr0 = min(vr, 32);

    if (n_kb > 0) {
        W3FGU_PFW(n_g, 0);
        W3FGU_PFW(n_u, 0);
        if (n_kb > 1) {
            W3FGU_PFW(n_g, 1);
            W3FGU_PFW(n_u, 1);
        }
        if (sg == 0) {
            W3FGU_PFX(0, row0);
            if (two) W3FGU_PFX(0, row0 + 32);
            if (n_kb > 1) {
                W3FGU_PFX(1, row0);
                if (two) W3FGU_PFX(1, row0 + 32);
            }
        }
    }

    int8 p0 = (int8)(0), p1 = (int8)(0), p2 = (int8)(0), p3 = (int8)(0);
    int8 q0 = (int8)(0), q1 = (int8)(0), q2 = (int8)(0), q3 = (int8)(0);
    global const ushort* u_row = U_base;
    global const float* D_base = D + (long)e * nst;
    global const float* B_base = (Bias != 0) ? (Bias + (long)e * nst) : Bias;
    const int cg = n_g + lane;
    const int cu = n_u + lane;
    const uchar8 sraw = intel_sub_group_block_read_uc8((global const uchar*)Signs + hbase);

    float dg, du, bg, bu;
    if (two) {
        int8 p4 = (int8)(0), p5 = (int8)(0), p6 = (int8)(0), p7 = (int8)(0);
        int8 q4 = (int8)(0), q5 = (int8)(0), q6 = (int8)(0), q7 = (int8)(0);
        for (int kb = 0; kb < n_kb; ++kb) { W3FGU_KSTEP_TWO(n_g, n_u); }
        dg = D_base[cg];
        du = D_base[cu];
        bg = (B_base != 0) ? B_base[cg] : 0.0f;
        bu = (B_base != 0) ? B_base[cu] : 0.0f;
        const int nr1 = vr - 32;
        W3FGU_SILU_STORE8(act_slm, 0, cg, p4, q4,  0, 32, nr1, dg, bg, du, bu);
        W3FGU_SILU_STORE8(act_slm, 0, cg, p5, q5,  8, 32, nr1, dg, bg, du, bu);
        W3FGU_SILU_STORE8(act_slm, 0, cg, p6, q6, 16, 32, nr1, dg, bg, du, bu);
        W3FGU_SILU_STORE8(act_slm, 0, cg, p7, q7, 24, 32, nr1, dg, bg, du, bu);
        barrier(CLK_LOCAL_MEM_FENCE);
        W3FGU_I512_FWHT_HALF(32, nr1);
    } else {
        for (int kb = 0; kb < n_kb; ++kb) { W3FGU_KSTEP_ONE(n_g, n_u); }
        dg = D_base[cg];
        du = D_base[cu];
        bg = (B_base != 0) ? B_base[cg] : 0.0f;
        bu = (B_base != 0) ? B_base[cu] : 0.0f;
    }

    /* act_slm was read-only before Half 1's FWHT barrier; Half 0's barrier below orders Half 1's slm_max reads. */
    W3FGU_SILU_STORE8(act_slm, 0, cg, p0, q0,  0, 0, nr0, dg, bg, du, bu);
    W3FGU_SILU_STORE8(act_slm, 0, cg, p1, q1,  8, 0, nr0, dg, bg, du, bu);
    W3FGU_SILU_STORE8(act_slm, 0, cg, p2, q2, 16, 0, nr0, dg, bg, du, bu);
    W3FGU_SILU_STORE8(act_slm, 0, cg, p3, q3, 24, 0, nr0, dg, bg, du, bu);
    barrier(CLK_LOCAL_MEM_FENCE);
    W3FGU_I512_FWHT_HALF(0, nr0);
}

#define W3FGU_I640_FWHT_ROW(RI, V, RBASE, CH_VR) \
    if (r0_h + (RI) < (CH_VR)) { \
        const int _rm = r0_h + (RI); \
        const int _p1r = (RBASE) + _rm; \
        float _lm = 0.0f; \
        if (hb < 2) { \
            _Pragma("unroll") \
            for (int _j = 0; _j < 8; ++_j) \
                (V)[_j] = intel_convert_as_bfloat16_float(slm_p1[_p1r][hbase + _j * 16 + lane]) * (float)(char)sraw[_j]; \
        } else if (hb == 2) { \
            _Pragma("unroll") \
            for (int _j = 0; _j < 4; ++_j) \
                (V)[_j] = intel_convert_as_bfloat16_float(slm_p1[_p1r][256 + _j * 16 + lane]) * (float)(char)sraw[_j]; \
            _Pragma("unroll") \
            for (int _j = 0; _j < 4; ++_j) \
                (V)[_j + 4] = intel_convert_as_bfloat16_float(slm_p2[_rm][_j * 16 + lane]) * (float)(char)sraw[_j + 4]; \
        } else { \
            const int _p2b = hbase - 320; \
            _Pragma("unroll") \
            for (int _j = 0; _j < 8; ++_j) \
                (V)[_j] = intel_convert_as_bfloat16_float(slm_p2[_rm][_p2b + _j * 16 + lane]) * (float)(char)sraw[_j]; \
        } \
        q4_fwht128_sg16((V), lane); \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) _lm = fmax(_lm, fabs((V)[_j])); \
        _lm = sub_group_reduce_max(_lm); \
        if (lane == 0) slm_max[_rm][hb] = _lm; \
    }
#define W3FGU_I640_QST(V, RI, RBASE, CH_VR) \
    if (r0_h + (RI) < (CH_VR)) { \
        const int _rm = r0_h + (RI); \
        const float _amax = fmax( \
            fmax(fmax(slm_max[_rm][0], slm_max[_rm][1]), fmax(slm_max[_rm][2], slm_max[_rm][3])), \
            fmax(slm_max[_rm][4], 1e-12f)); \
        if (hb == 0 && lane == 0) OutSx[row0 + (RBASE) + _rm] = _amax / 127.0f; \
        const float _inv_s = 127.0f / _amax; \
        uchar _o[8]; \
        _Pragma("unroll") \
        for (int _j = 0; _j < 8; ++_j) \
            _o[_j] = (uchar)(char)(int)rint(clamp((V)[_j] * _inv_s, -127.0f, 127.0f)); \
        intel_sub_group_block_write_uc8((global uchar*)OutXi8 + (long)(row0 + (RBASE) + _rm) * 640 + hbase, vload8(0, _o)); \
    }
#define W3FGU_I640_FWHT_SB(RBASE, CH_VR, SB_OFF) { \
    float _v0[8], _v1[8], _v2[8], _v3[8]; \
    const int r0_h = (SB_OFF) + rw * 4; \
    W3FGU_I640_FWHT_ROW(0, _v0, RBASE, CH_VR) \
    W3FGU_I640_FWHT_ROW(1, _v1, RBASE, CH_VR) \
    W3FGU_I640_FWHT_ROW(2, _v2, RBASE, CH_VR) \
    W3FGU_I640_FWHT_ROW(3, _v3, RBASE, CH_VR) \
    barrier(CLK_LOCAL_MEM_FENCE); \
    W3FGU_I640_QST(_v0, 0, RBASE, CH_VR); \
    W3FGU_I640_QST(_v1, 1, RBASE, CH_VR); \
    W3FGU_I640_QST(_v2, 2, RBASE, CH_VR); \
    W3FGU_I640_QST(_v3, 3, RBASE, CH_VR); \
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_w3a8_gu_silu_had128_actq8_i640(
    global const char*   Xi8,    // [P, K] int8 (sorted by expert)
    global const float*  Sx,     // [P] fp32
    global const uint*   W,      // [E, 3*(K/32), 1280] uint32 (gate=[0..639], up=[640..1279])
    global const ushort* U,      // [E, K/64, 1280] uint16
    global const float*  D,      // [E, 1280] fp32
    global const float*  Bias,   // [E, 1280] fp32 or 0
    global const char*   Signs,  // [640] int8 (ed.signs for down_proj FWHT-128)
    global const int*    Tiles,  // [NTiles, 3] (e, start, len<=128)
    global const int*    NTiles,
    global char*         OutXi8, // [P, 640] int8 (sorted by expert)
    global float*        OutSx,  // [P] fp32
    const int P, const int K, const int E
) {
    /* 40,960 + 20,480 + 640 = 62,080 B <= 64 KiB SLM. */
    local ushort slm_p1[64][320] __attribute__((aligned(64)));
    local ushort slm_p2[32][320] __attribute__((aligned(64)));
    local float  slm_max[32][5]  __attribute__((aligned(64)));

    const int wg    = (int)get_group_id(0);
    const int tile  = wg >> 1;
    if (tile >= NTiles[0]) return;
    const int r_sub = wg & 1;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int r_off = r_sub * 64;
    const int vr    = min(len - r_off, 64);
    if (vr <= 0) return;

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int row0 = start + r_off;
    const int nst  = 1280;
    const int rw   = sg / 5;
    const int hb   = sg - rw * 5;
    const int hbase = hb << 7;

    if (e >= E) {
        const uchar8 z8 = (uchar8)(0);
        for (int rr = 0; rr < 16; ++rr) {
            const int r = rw * 16 + rr;
            if (r < vr) {
                intel_sub_group_block_write_uc8((global uchar*)OutXi8 + (long)(row0 + r) * 640 + hbase, z8);
                if (hb == 0 && lane == 0) OutSx[row0 + r] = 1e-12f / 127.0f;
            }
        }
        return;
    }

    const int w_rows = (K >> 5) * 3;
    const int n_kb   = K >> 6;
    const int wpt    = 4 * nst;
    global const uint*   W_base = W + (long)e * w_rows * nst;
    global const ushort* U_base = U + (long)e * n_kb * nst;
    global const float*  D_base = D + (long)e * nst;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * nst) : Bias;
    const bool two = (vr > 32);
    const int  nr0 = min(vr, 32);
    const int  c_loc = sg * 16 + lane;

    /* Pass 1: gate cols 0..319, up cols 640..959 -> SiLU*up BF16 in slm_p1[0..vr-1][0..319]. */
    {
        const int n_g1 = sg * 16;
        const int n_u1 = 640 + n_g1;
        if (n_kb > 0) {
            W3FGU_PFW(n_g1, 0);
            W3FGU_PFW(n_u1, 0);
            if (n_kb > 1) {
                W3FGU_PFW(n_g1, 1);
                W3FGU_PFW(n_u1, 1);
            }
            if (sg == 0) {
                W3FGU_PFX(0, row0);
                if (two) W3FGU_PFX(0, row0 + 32);
                if (n_kb > 1) {
                    W3FGU_PFX(1, row0);
                    if (two) W3FGU_PFX(1, row0 + 32);
                }
            }
        }
        int8 p0 = (int8)(0), p1 = (int8)(0), p2 = (int8)(0), p3 = (int8)(0);
        int8 q0 = (int8)(0), q1 = (int8)(0), q2 = (int8)(0), q3 = (int8)(0);
        global const ushort* u_row = U_base;
        const int cg1 = n_g1 + lane;
        const int cu1 = n_u1 + lane;
        float dg1, du1, bg1, bu1;
        if (two) {
            int8 p4 = (int8)(0), p5 = (int8)(0), p6 = (int8)(0), p7 = (int8)(0);
            int8 q4 = (int8)(0), q5 = (int8)(0), q6 = (int8)(0), q7 = (int8)(0);
            for (int kb = 0; kb < n_kb; ++kb) { W3FGU_KSTEP_TWO(n_g1, n_u1); }
            dg1 = D_base[cg1];
            du1 = D_base[cu1];
            bg1 = (B_base != 0) ? B_base[cg1] : 0.0f;
            bu1 = (B_base != 0) ? B_base[cu1] : 0.0f;
            const int nr1 = vr - 32;
            W3FGU_SILU_STORE8(slm_p1, 32, c_loc, p4, q4,  0, 32, nr1, dg1, bg1, du1, bu1);
            W3FGU_SILU_STORE8(slm_p1, 32, c_loc, p5, q5,  8, 32, nr1, dg1, bg1, du1, bu1);
            W3FGU_SILU_STORE8(slm_p1, 32, c_loc, p6, q6, 16, 32, nr1, dg1, bg1, du1, bu1);
            W3FGU_SILU_STORE8(slm_p1, 32, c_loc, p7, q7, 24, 32, nr1, dg1, bg1, du1, bu1);
        } else {
            for (int kb = 0; kb < n_kb; ++kb) { W3FGU_KSTEP_ONE(n_g1, n_u1); }
            dg1 = D_base[cg1];
            du1 = D_base[cu1];
            bg1 = (B_base != 0) ? B_base[cg1] : 0.0f;
            bu1 = (B_base != 0) ? B_base[cu1] : 0.0f;
        }
        W3FGU_SILU_STORE8(slm_p1, 0, c_loc, p0, q0,  0, 0, nr0, dg1, bg1, du1, bu1);
        W3FGU_SILU_STORE8(slm_p1, 0, c_loc, p1, q1,  8, 0, nr0, dg1, bg1, du1, bu1);
        W3FGU_SILU_STORE8(slm_p1, 0, c_loc, p2, q2, 16, 0, nr0, dg1, bg1, du1, bu1);
        W3FGU_SILU_STORE8(slm_p1, 0, c_loc, p3, q3, 24, 0, nr0, dg1, bg1, du1, bu1);
    }

    /* Pass 2: gate cols 320..639, up cols 960..1279 -> slm_p2 -> FWHT-128 + INT8 actq8. */
    {
        const int n_g2 = 320 + sg * 16;
        const int n_u2 = 640 + n_g2;
        if (n_kb > 0) {
            W3FGU_PFW(n_g2, 0);
            W3FGU_PFW(n_u2, 0);
            if (n_kb > 1) {
                W3FGU_PFW(n_g2, 1);
                W3FGU_PFW(n_u2, 1);
            }
            if (sg == 0) {
                W3FGU_PFX(0, row0);
                if (two) W3FGU_PFX(0, row0 + 32);
                if (n_kb > 1) {
                    W3FGU_PFX(1, row0);
                    if (two) W3FGU_PFX(1, row0 + 32);
                }
            }
        }
        int8 p0 = (int8)(0), p1 = (int8)(0), p2 = (int8)(0), p3 = (int8)(0);
        int8 q0 = (int8)(0), q1 = (int8)(0), q2 = (int8)(0), q3 = (int8)(0);
        global const ushort* u_row = U_base;
        const int cg2 = n_g2 + lane;
        const int cu2 = n_u2 + lane;
        const uchar8 sraw = intel_sub_group_block_read_uc8((global const uchar*)Signs + hbase);
        float dg2, du2, bg2, bu2;
        if (two) {
            int8 p4 = (int8)(0), p5 = (int8)(0), p6 = (int8)(0), p7 = (int8)(0);
            int8 q4 = (int8)(0), q5 = (int8)(0), q6 = (int8)(0), q7 = (int8)(0);
            for (int kb = 0; kb < n_kb; ++kb) { W3FGU_KSTEP_TWO(n_g2, n_u2); }
            dg2 = D_base[cg2];
            du2 = D_base[cu2];
            bg2 = (B_base != 0) ? B_base[cg2] : 0.0f;
            bu2 = (B_base != 0) ? B_base[cu2] : 0.0f;
            const int nr1 = vr - 32;
            W3FGU_SILU_STORE8(slm_p2, 0, c_loc, p4, q4,  0, 32, nr1, dg2, bg2, du2, bu2);
            W3FGU_SILU_STORE8(slm_p2, 0, c_loc, p5, q5,  8, 32, nr1, dg2, bg2, du2, bu2);
            W3FGU_SILU_STORE8(slm_p2, 0, c_loc, p6, q6, 16, 32, nr1, dg2, bg2, du2, bu2);
            W3FGU_SILU_STORE8(slm_p2, 0, c_loc, p7, q7, 24, 32, nr1, dg2, bg2, du2, bu2);
            barrier(CLK_LOCAL_MEM_FENCE);
            W3FGU_I640_FWHT_SB(32, nr1, 0);
            if (nr1 > 16) {
                W3FGU_I640_FWHT_SB(32, nr1, 16);
            }
        } else {
            for (int kb = 0; kb < n_kb; ++kb) { W3FGU_KSTEP_ONE(n_g2, n_u2); }
            dg2 = D_base[cg2];
            du2 = D_base[cu2];
            bg2 = (B_base != 0) ? B_base[cg2] : 0.0f;
            bu2 = (B_base != 0) ? B_base[cu2] : 0.0f;
        }
        /* Half 1 finished all slm_p2 reads before its last FWHT barrier; barrier below orders slm_p2 & slm_max. */
        W3FGU_SILU_STORE8(slm_p2, 0, c_loc, p0, q0,  0, 0, nr0, dg2, bg2, du2, bu2);
        W3FGU_SILU_STORE8(slm_p2, 0, c_loc, p1, q1,  8, 0, nr0, dg2, bg2, du2, bu2);
        W3FGU_SILU_STORE8(slm_p2, 0, c_loc, p2, q2, 16, 0, nr0, dg2, bg2, du2, bu2);
        W3FGU_SILU_STORE8(slm_p2, 0, c_loc, p3, q3, 24, 0, nr0, dg2, bg2, du2, bu2);
        barrier(CLK_LOCAL_MEM_FENCE);
        W3FGU_I640_FWHT_SB(0, nr0, 0);
        if (nr0 > 16) {
            W3FGU_I640_FWHT_SB(0, nr0, 16);
        }
    }
}
#undef W3FGU_I640_FWHT_SB
#undef W3FGU_I640_QST
#undef W3FGU_I640_FWHT_ROW
#undef W3FGU_I512_FWHT_HALF
#undef W3FGU_I512_QST
#undef W3FGU_I512_FWHT_ROW
#undef W3FGU_SILU_STORE8
#undef W3FGU_KSTEP_ONE
#undef W3FGU_KSTEP_TWO
#undef W3FGU_MM1
#undef W3FGU_LDX_H
#undef W3FGU_LDW
#undef W3FGU_PFX
#undef W3FGU_PFW
#undef W3FGU_U
#endif // !XE_TARGET_DG2

// =========================================================================
// MoE bucketing on every Xe-core: a stable counting sort of the P = M * top_k (pair, expert) ids.
// The one-work-group kernel it replaces ran all P SLM atomics and both P loops on one Xe-core
// (157 us per layer at P = 65,536 on B70).
//   1. qwen4_moe_bucket_slm_hist:    work-group w counts pairs [w * 2048, w * 2048 + 2048) into Counts[w, 0..B).
//   2. qwen4_moe_bucket_slm_scatter: work-group w sums the Counts columns (all chunks, and the chunks before w),
//      scans the bucket totals, and writes its pairs. Inside the chunk, sub-group s owns pairs
//      [128 s, 128 s + 128); each pair's slot is its bucket's first slot for that sub-group plus the number of
//      earlier pairs of the same bucket in the sub-group. Work-group 0 also writes Tiles and NTiles.
//   Grid: (NB, 1, 1) for both, NB = ceil(P / Q4_BUCKET_CHUNK). Local: (256, 1, 1). Counts holds NB * B ints.
// Each bucket's slice of Perm lists its pairs in ascending pair index, so Perm and InvPerm no longer depend on
// atomic order. Tiles and NTiles are the values the one-work-group kernel wrote. B = E + 1 <= 513.
// =========================================================================
#define Q4_BUCKET_SLM_MAX 513
#define Q4_BUCKET_PPT     8                         // pairs per work-item
#define Q4_BUCKET_CHUNK   (256 * Q4_BUCKET_PPT)     // pairs per work-group (= Qwen4Engine::kMoeBucketChunk)

inline int q4_bucket_of(const int e, const int E) { return (e >= 0 && e < E) ? e : E; }

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_bucket_slm_hist(
    global const int* TopkIds, // [P]
    global int*       Counts,  // [NB, B]
    const int E,
    const int P
) {
    local int hist[Q4_BUCKET_SLM_MAX];
    const int lid = (int)get_local_id(0);
    const int w   = (int)get_group_id(0);
    const int B   = E + 1;
    const int p0  = w * Q4_BUCKET_CHUNK + lid;

    int bk[Q4_BUCKET_PPT];
    #pragma unroll
    for (int i = 0; i < Q4_BUCKET_PPT; ++i) {
        const int p = p0 + i * 256;
        bk[i] = (p < P) ? q4_bucket_of(TopkIds[p], E) : -1;
    }
    for (int i = lid; i < B; i += 256) hist[i] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int i = 0; i < Q4_BUCKET_PPT; ++i) {
        if (bk[i] >= 0) atomic_inc(&hist[bk[i]]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lid; i < B; i += 256) Counts[(long)w * B + i] = hist[i];
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_bucket_slm_scatter(
    global const int* TopkIds, // [P]
    global const int* Counts,  // [NB, B] from qwen4_moe_bucket_slm_hist
    global int*       Tiles,   // [max_tiles, 3]
    global int*       NTiles,  // [1]
    global int*       Perm,    // [P]
    global int*       InvPerm, // [P] or 0
    const int E,
    const int P,
    const int tile_size
) {
    local int tot[Q4_BUCKET_SLM_MAX];       // bucket totals, then this chunk's first slot per bucket
    local int pre[Q4_BUCKET_SLM_MAX];       // pairs of each bucket in the chunks before this one
    local int sgb[16 * Q4_BUCKET_SLM_MAX];  // [sg, b]: pairs of b in sub-group sg, then sub-group sg's first slot of b
    local int sg_c[16];
    local int sg_t[16];
    local int carry_c;
    local int carry_t;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int w    = (int)get_group_id(0);
    const int NB   = (int)get_num_groups(0);
    const int B    = E + 1;
    const int p0   = w * Q4_BUCKET_CHUNK + sg * (16 * Q4_BUCKET_PPT) + lane;

    // Pair i of this work-item is p0 + 16 * i: the sub-group reads 64 contiguous bytes per step.
    int bk[Q4_BUCKET_PPT];
    #pragma unroll
    for (int i = 0; i < Q4_BUCKET_PPT; ++i) {
        const int p = p0 + 16 * i;
        bk[i] = (p < P) ? q4_bucket_of(TopkIds[p], E) : -1;
    }
    for (int i = lid; i < 16 * B; i += 256) sgb[i] = 0;
    for (int b = lid; b < B; b += 256) {
        int q = 0;
        for (int c = 0; c < w; ++c) q += Counts[(long)c * B + b];
        int t = q;
        for (int c = w; c < NB; ++c) t += Counts[(long)c * B + b];
        pre[b] = q;
        tot[b] = t;
    }
    if (lid == 0) { carry_c = 0; carry_t = 0; }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int i = 0; i < Q4_BUCKET_PPT; ++i) {
        if (bk[i] >= 0) atomic_inc(&sgb[sg * B + bk[i]]);
    }

    // Exclusive scan of the bucket totals (same arithmetic and Tiles layout as the one-work-group kernel).
    for (int base = 0; base < B; base += 256) {
        const int e = base + lid;
        const int c = (e < B) ? tot[e] : 0;
        const int t = (c + tile_size - 1) / tile_size;
        const int c_in = sub_group_scan_inclusive_add(c);
        const int t_in = sub_group_scan_inclusive_add(t);
        if (lane == 15) { sg_c[sg] = c_in; sg_t[sg] = t_in; }
        barrier(CLK_LOCAL_MEM_FENCE);
        int c_pre = carry_c, t_pre = carry_t;
        for (int i = 0; i < sg; ++i) { c_pre += sg_c[i]; t_pre += sg_t[i]; }
        const int off   = c_pre + c_in - c;
        const int tbase = t_pre + t_in - t;
        if (e < B) {
            tot[e] = off + pre[e];
            if (w == 0) {
                for (int j = 0; j < t; ++j) {
                    const int pos = j * tile_size;
                    Tiles[3 * (tbase + j) + 0] = e;
                    Tiles[3 * (tbase + j) + 1] = off + pos;
                    Tiles[3 * (tbase + j) + 2] = min(tile_size, c - pos);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 255) { carry_c = off + c; carry_t = tbase + t; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (w == 0 && lid == 0) NTiles[0] = carry_t;

    // Sub-group sg's first slot of bucket b: the chunk's first slot plus the pairs of b in sub-groups < sg.
    for (int b = lid; b < B; b += 256) {
        int run = tot[b];
        for (int s = 0; s < 16; ++s) {
            const int c = sgb[s * B + b];
            sgb[s * B + b] = run;
            run += c;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Rank of pair i among the sub-group's earlier pairs of the same bucket: pairs of steps < i, and of step i
    // in lanes < lane. Invalid pairs carry bucket -1 and match nothing valid.
    int rk[Q4_BUCKET_PPT];
    #pragma unroll
    for (int i = 0; i < Q4_BUCKET_PPT; ++i) rk[i] = 0;
    #pragma unroll
    for (int s = 0; s < Q4_BUCKET_PPT; ++s) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int v = sub_group_broadcast(bk[s], j);
            #pragma unroll
            for (int i = s; i < Q4_BUCKET_PPT; ++i) {
                if (v == bk[i] && (i > s || j < lane)) rk[i] += 1;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < Q4_BUCKET_PPT; ++i) {
        if (bk[i] >= 0) {
            const int p   = p0 + 16 * i;
            const int dst = sgb[sg * B + bk[i]] + rk[i];
            Perm[dst] = p;
            if (InvPerm != 0) InvPerm[p] = dst;
        }
    }
}

// =========================================================================
// Track 2: Wide variant of qwen4_moe_reduce_add_shared_inv_bf16 (qwen4_ops.cl), 256-GRF build.
//   Same per-element chain in the same order -- acc = fma(w_0, r_0[d]); ... fma(w_7, r_7[d]);
//   acc = fma(sh_gate[m], shared[d]); out[d] = bf16(acc) -- but one sub-group owns a contiguous
//   1024-byte chunk (512 BF16: 64 B per lane, two uint8 block messages) of every row instead of
//   256 B shared by 16 sub-groups, so each 4 KiB routed row is requested by 4 threads rather than
//   16 and a thread keeps all 9 KiB of its loads in flight. Bit-identical outputs.
//   Grid: (ceil(M * (H / 512) / 16), 1, 1), Local: (256, 1, 1): flat chunk id = group(0) * 16 + sg,
//   token = id / (H / 512), chunk = id % (H / 512). H % 512 == 0. top_k = 8 runs the unrolled body
//   with all 9 row chunks in flight; any other top_k runs the per-row loop.
// =========================================================================
inline ushort q4rw_f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
// acc[OFF + 2j], acc[OFF + 2j + 1] += W * the BF16 pair in element j of X (low half first).
#define Q4RW_ADD(W, X, OFF) {                                                                              \
    const float _w = (W); const ushort16 _x = as_ushort16(X);                                              \
    acc[(OFF) +  0] = fma(_w, intel_convert_as_bfloat16_float(_x.s0), acc[(OFF) +  0]);                    \
    acc[(OFF) +  1] = fma(_w, intel_convert_as_bfloat16_float(_x.s1), acc[(OFF) +  1]);                    \
    acc[(OFF) +  2] = fma(_w, intel_convert_as_bfloat16_float(_x.s2), acc[(OFF) +  2]);                    \
    acc[(OFF) +  3] = fma(_w, intel_convert_as_bfloat16_float(_x.s3), acc[(OFF) +  3]);                    \
    acc[(OFF) +  4] = fma(_w, intel_convert_as_bfloat16_float(_x.s4), acc[(OFF) +  4]);                    \
    acc[(OFF) +  5] = fma(_w, intel_convert_as_bfloat16_float(_x.s5), acc[(OFF) +  5]);                    \
    acc[(OFF) +  6] = fma(_w, intel_convert_as_bfloat16_float(_x.s6), acc[(OFF) +  6]);                    \
    acc[(OFF) +  7] = fma(_w, intel_convert_as_bfloat16_float(_x.s7), acc[(OFF) +  7]);                    \
    acc[(OFF) +  8] = fma(_w, intel_convert_as_bfloat16_float(_x.s8), acc[(OFF) +  8]);                    \
    acc[(OFF) +  9] = fma(_w, intel_convert_as_bfloat16_float(_x.s9), acc[(OFF) +  9]);                    \
    acc[(OFF) + 10] = fma(_w, intel_convert_as_bfloat16_float(_x.sa), acc[(OFF) + 10]);                    \
    acc[(OFF) + 11] = fma(_w, intel_convert_as_bfloat16_float(_x.sb), acc[(OFF) + 11]);                    \
    acc[(OFF) + 12] = fma(_w, intel_convert_as_bfloat16_float(_x.sc), acc[(OFF) + 12]);                    \
    acc[(OFF) + 13] = fma(_w, intel_convert_as_bfloat16_float(_x.sd), acc[(OFF) + 13]);                    \
    acc[(OFF) + 14] = fma(_w, intel_convert_as_bfloat16_float(_x.se), acc[(OFF) + 14]);                    \
    acc[(OFF) + 15] = fma(_w, intel_convert_as_bfloat16_float(_x.sf), acc[(OFF) + 15]);                    \
}
#define Q4RW_PACK(O, OFF) {                                                                               \
    const ushort8 _lo = intel_convert_bfloat168_as_ushort8((float8)(                                       \
        acc[(OFF) + 0], acc[(OFF) + 1], acc[(OFF) + 2], acc[(OFF) + 3],                                    \
        acc[(OFF) + 4], acc[(OFF) + 5], acc[(OFF) + 6], acc[(OFF) + 7]));                                  \
    const ushort8 _hi = intel_convert_bfloat168_as_ushort8((float8)(                                       \
        acc[(OFF) +  8], acc[(OFF) +  9], acc[(OFF) + 10], acc[(OFF) + 11],                                \
        acc[(OFF) + 12], acc[(OFF) + 13], acc[(OFF) + 14], acc[(OFF) + 15]));                              \
    (O) = as_uint8((ushort16)(_lo, _hi));                                                                  \
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_reduce_add_shared_inv_w_bf16(
    global const ushort* restrict routed_out, // [P, H] sorted by expert
    global const int*    restrict inv_perm,   // [M, top_k] -> sorted row in [0, P)
    global const float*  restrict topk_w,     // [M, top_k]
    global const ushort* restrict shared_out, // [M, H]
    global const float*  restrict sh_gate,    // [M]
    global ushort*       restrict out,        // [M, H]
    const int H,
    const int top_k,
    const int M
) {
    const int sg   = (int)get_sub_group_id();
    const long g   = (long)get_group_id(0) * 16 + sg;
    const int cpt  = H >> 9;                     // 512-element chunks per row
    const int m    = (int)(g / cpt);
    if (m >= M) return;
    const int c    = (int)(g - (long)m * cpt);   // chunk within the row

    const int   hq    = H >> 1;                  // uints per row
    const long  tk    = (long)m * top_k;
    const int   coff  = c << 8;                  // chunk offset in uints
    global const uint* s_base = (global const uint*)shared_out + (long)m * hq + coff;
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    if (top_k == 8) {
        const int8   idx = vload8(0, inv_perm + tk);
        const float8 w   = vload8(0, topk_w + tk);
        const int   rr[8] = { idx.s0, idx.s1, idx.s2, idx.s3, idx.s4, idx.s5, idx.s6, idx.s7 };
        const float ww[8] = { w.s0, w.s1, w.s2, w.s3, w.s4, w.s5, w.s6, w.s7 };
        const float sgate = sh_gate[m];
        // Double-buffered 2-row streaming: keeps 2 KiB in flight per SG while fitting 128-GRF (2x occupancy!)
        global const uint* b0 = (global const uint*)routed_out + (long)rr[0] * hq + coff;
        uint8 cur0 = intel_sub_group_block_read8(b0);
        uint8 cur1 = intel_sub_group_block_read8(b0 + 128);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            global const uint* bn = (r < 7) ? ((global const uint*)routed_out + (long)rr[r + 1] * hq + coff) : s_base;
            const uint8 nxt0 = intel_sub_group_block_read8(bn);
            const uint8 nxt1 = intel_sub_group_block_read8(bn + 128);
            Q4RW_ADD(ww[r], cur0, 0)
            Q4RW_ADD(ww[r], cur1, 16)
            cur0 = nxt0;
            cur1 = nxt1;
        }
        Q4RW_ADD(sgate, cur0, 0)
        Q4RW_ADD(sgate, cur1, 16)
    } else {
        for (int r = 0; r < top_k; ++r) {
            global const uint* b = (global const uint*)routed_out + (long)inv_perm[tk + r] * hq + coff;
            const float wr = topk_w[tk + r];
            uint8 t0 = intel_sub_group_block_read8(b);
            uint8 t1 = intel_sub_group_block_read8(b + 128);
            Q4RW_ADD(wr, t0, 0)
            Q4RW_ADD(wr, t1, 16)
        }
        uint8 t0 = intel_sub_group_block_read8(s_base);
        uint8 t1 = intel_sub_group_block_read8(s_base + 128);
        const float sgate = sh_gate[m];
        Q4RW_ADD(sgate, t0, 0)
        Q4RW_ADD(sgate, t1, 16)
    }

    global uint* o = (global uint*)out + (long)m * hq + coff;
    uint8 o0, o1;
    Q4RW_PACK(o0, 0)
    Q4RW_PACK(o1, 16)
    intel_sub_group_block_write8(o, o0);
    intel_sub_group_block_write8(o + 128, o1);
}
#undef Q4RW_ADD
#undef Q4RW_PACK

// =========================================================================
// Wave 2B: Vectorized uint4 BF16 Gather for INT8 MoE Gate+Up (128-GRF, 0-spill)
//   Grid: (P, 1, 1), Local: (128, 1, 1). K % 8 == 0.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_gather_bf16(
    global const ushort* restrict X,      // [M, K] BF16
    global const int*    restrict Perm,   // [P]
    global ushort*       restrict X_out,  // [P, K] BF16
    const int K,
    const int top_k
) {
    const int dst_row = (int)get_group_id(0);
    const int lid     = (int)get_local_id(0);
    const int src_tok = Perm[dst_row] / top_k;
    const int n_vec   = K >> 3;
    global const uint4* s4 = (global const uint4*)(X + (long)src_tok * K);
    global uint4*       d4 = (global uint4*)(X_out + (long)dst_row * K);
    for (int v = lid; v < n_vec; v += 128) d4[v] = s4[v];
}

// =========================================================================
// Wave 2B: Vectorized uint4 SiLU-Mul BF16 (128-GRF, 0-spill, native_exp)
//   Grid: (P, 1, 1), Local: (64, 1, 1) for I=512 (8 elems/thread). Works for any I % 8 == 0.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_silu_mul_vec_bf16(
    global const ushort* restrict gu,  // [P, 2*I] BF16 (gate | up)
    global ushort*       restrict out, // [P, I] BF16
    const int I
) {
    const int row   = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int lsz   = (int)get_local_size(0);
    const int n_vec = I >> 3;
    global const uint4* g4 = (global const uint4*)(gu + (long)row * (2 * I));
    global const uint4* u4 = (global const uint4*)(gu + (long)row * (2 * I) + I);
    global uint4*       o4 = (global uint4*)(out + (long)row * I);
    for (int v = lid; v < n_vec; v += lsz) {
        const uint4 gv = g4[v];
        const uint4 uv = u4[v];
        #define Q4_SM1(X, U) ({ \
            float gf = as_float(X); \
            float uf = as_float(U); \
            intel_convert_bfloat16_as_ushort((gf / (1.0f + native_exp(-gf))) * uf); \
        })
        const ushort o0 = Q4_SM1((gv.x & 0xFFFFu) << 16, (uv.x & 0xFFFFu) << 16);
        const ushort o1 = Q4_SM1( gv.x & 0xFFFF0000u,     uv.x & 0xFFFF0000u);
        const ushort o2 = Q4_SM1((gv.y & 0xFFFFu) << 16, (uv.y & 0xFFFFu) << 16);
        const ushort o3 = Q4_SM1( gv.y & 0xFFFF0000u,     uv.y & 0xFFFF0000u);
        const ushort o4v = Q4_SM1((gv.z & 0xFFFFu) << 16, (uv.z & 0xFFFFu) << 16);
        const ushort o5 = Q4_SM1( gv.z & 0xFFFF0000u,     uv.z & 0xFFFF0000u);
        const ushort o6 = Q4_SM1((gv.w & 0xFFFFu) << 16, (uv.w & 0xFFFFu) << 16);
        const ushort o7 = Q4_SM1( gv.w & 0xFFFF0000u,     uv.w & 0xFFFF0000u);
        #undef Q4_SM1
        o4[v] = (uint4)(
            (uint)o0 | ((uint)o1 << 16), (uint)o2 | ((uint)o3 << 16),
            (uint)o4v | ((uint)o5 << 16), (uint)o6 | ((uint)o7 << 16));
    }
}

// =========================================================================
// Wave 5: High-Bandwidth 128-GRF Xe2 MoE Decode & Grouped Verify Kernels
//   - Eliminates XeBit3 scalar unpack ALU wall (~313 -> ~500 GB/s on B70!)
//   - Bitselect (bfn.0xCA) BF16 unpack + native 1-cycle dpas.8x1 (M=1) / dpas.8x8 (M=2..8)
//   - Full-wave B70 occupancy (8 SGs gate+up = 2048 SGs; 16 SGs down = 2048 SGs)
//   - Hoisted U pointer (eliminates inner-loop 64-bit address multiply & branch)
//   - Bit-exact M-invariance between M=1 decode and M=2..8 grouped verify (ndiff = 0!)
// =========================================================================

// Pure bitselect unpack: 16 x 3-bit weights -> 8 x (2 x BF16(8 + q)), q in [0..7]
// bf16(8 + q) = 0x4100 | (lo2 << 4) | (hi1 << 6), offset = -12.0f (0xC140)
inline int8 q4m_unpack_x3_p8_bsel_lo(const uint lo, const uint hi_both) {
    const uint c  = 0x41004100u;
    const uint ml = 0x00300030u;
    const uint mh = 0x00400040u;
    const uint l02 = ((lo & 0x00000333u) <<  4) | ((lo & 0x00000CCCu) << 18);
    const uint l35 = ((lo & 0x00333000u) >>  8) | ((lo & 0x00CCC000u) <<  6);
    const uint l67 = ((lo & 0x33000000u) >> 20) | ((lo & 0xCC000000u) >>  6);
    const uint h03 = ((hi_both & 0x00000055u) <<  6) | ((hi_both & 0x000000AAu) << 21);
    const uint h47 = ((hi_both & 0x00005500u) >>  2) | ((hi_both & 0x0000AA00u) << 13);
    return as_int8((uint8)(
        bitselect(bitselect(c, l02,       ml), h03,      mh),
        bitselect(bitselect(c, l02 >>  4, ml), h03 >> 2, mh),
        bitselect(bitselect(c, l02 >>  8, ml), h03 >> 4, mh),
        bitselect(bitselect(c, l35,       ml), h03 >> 6, mh),
        bitselect(bitselect(c, l35 >>  4, ml), h47,      mh),
        bitselect(bitselect(c, l35 >>  8, ml), h47 >> 2, mh),
        bitselect(bitselect(c, l67,       ml), h47 >> 4, mh),
        bitselect(bitselect(c, l67 >>  4, ml), h47 >> 6, mh)
    ));
}

inline int8 q4m_unpack_x3_p8_bsel_hi(const uint lo, const uint hi_both) {
    const uint c  = 0x41004100u;
    const uint ml = 0x00300030u;
    const uint mh = 0x00400040u;
    const uint l02 = ((lo & 0x00000333u) <<  4) | ((lo & 0x00000CCCu) << 18);
    const uint l35 = ((lo & 0x00333000u) >>  8) | ((lo & 0x00CCC000u) <<  6);
    const uint l67 = ((lo & 0x33000000u) >> 20) | ((lo & 0xCC000000u) >>  6);
    const uint h03 = ((hi_both & 0x00550000u) >> 10) | ((hi_both & 0x00AA0000u) <<  5);
    const uint h47 = ((hi_both & 0x55000000u) >> 18) | ((hi_both & 0xAA000000u) >>  3);
    return as_int8((uint8)(
        bitselect(bitselect(c, l02,       ml), h03,      mh),
        bitselect(bitselect(c, l02 >>  4, ml), h03 >> 2, mh),
        bitselect(bitselect(c, l02 >>  8, ml), h03 >> 4, mh),
        bitselect(bitselect(c, l35,       ml), h03 >> 6, mh),
        bitselect(bitselect(c, l35 >>  4, ml), h47,      mh),
        bitselect(bitselect(c, l35 >>  8, ml), h47 >> 2, mh),
        bitselect(bitselect(c, l67,       ml), h47 >> 4, mh),
        bitselect(bitselect(c, l67 >>  4, ml), h47 >> 6, mh)
    ));
}

// Pure bitselect unpack: 16 x 4-bit weights -> 8 x (2 x BF16(16 + q)), q in [0..15]
// bf16(16 + q) = 0x4180 | (q << 3), offset = -24.0f (0xC1C0)
inline int8 q4m_unpack_x4_p16_bsel(const uint wa, const uint wb) {
    const uint c   = 0x41804180u;
    const uint mlo = 0x00000078u;
    const uint mhi = 0x00780000u;
    return as_int8((uint8)(
        bitselect(bitselect(c, wa <<  3, mlo), wa << 11, mhi),
        bitselect(bitselect(c, wa >> 13, mlo), wa >>  5, mhi),
        bitselect(bitselect(c, wa >>  1, mlo), wa <<  7, mhi),
        bitselect(bitselect(c, wa >> 17, mlo), wa >>  9, mhi),
        bitselect(bitselect(c, wb <<  3, mlo), wb << 11, mhi),
        bitselect(bitselect(c, wb >> 13, mlo), wb >>  5, mhi),
        bitselect(bitselect(c, wb >>  1, mlo), wb <<  7, mhi),
        bitselect(bitselect(c, wb >> 17, mlo), wb >>  9, mhi)
    ));
}

// -------------------------------------------------------------------------
// 54. Fast 8-SG XeBit3 MoE Gate+Up+SiLU (128-GRF, 0-spill, ~500 GB/s on B70!)
//     SG 0..3 = Gate (blk = ks, ks+4, ...), SG 4..7 = Up (same K-split).
//     Grid: (ceil(I / 16), P, 1), Local: (128, 1, 1) -> 2048 SGs = 1 full wave!
// -------------------------------------------------------------------------
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x3_gu_silu_prerot_fast(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,      // [E, 3*(K/32), 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const int*    Ids,    // [P] expert id per pair
    global ushort*       OutAct, // [P, I] BF16
    const int I, const int K, const int E, const int in_div
) {
    local float slm_part[4][2][16];
    const int n0    = (int)get_group_id(0) * 16;
    const int p     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2    = 2 * I;

    const int e = Ids[p];
    if (e < 0 || e >= E) {
        if (sg == 0 && col_g < I) OutAct[(long)p * I + col_g] = (ushort)0;
        return;
    }

    const int in_row     = p / in_div;
    const int cw         = is_up * I + n0;
    const int total_rows = (K >> 5) * 3;
    const int k64        = K >> 6;
    const int n_blk      = K >> 7;
    global const ushort* xr = X_rot + (long)in_row * K;
    global const uint*   We = W + (long)e * total_rows * N2;
    global const ushort* up = U + ((long)e * k64 + ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m12        = (int8)(0xC140C140);

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
        uint w[12];
        intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, total_rows, N2 * 4, (int2)(cw, blk * 12), w);
        intel_sub_group_2d_block_read_32b_4r16x1c((global void*)We, N2 * 4, total_rows, N2 * 4, (int2)(cw, blk * 12 + 8), w + 8);
        const uint u0 = (uint)intel_sub_group_block_read_us(up);
        const uint u1 = (uint)intel_sub_group_block_read_us(up + N2);
        up += u_stride;
        #pragma unroll
        for (int b32 = 0; b32 < 4; ++b32) {
            const uint u4   = (b32 < 2) ? u0 : u1;
            const int  sh0  = (b32 & 1) * 8;
            const float sc0 = (float)(((u4 >>  sh0)      & 0xFu) + 1u);
            const float sc1 = (float)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
            const uint hi_b = w[b32 * 3 + 2];
            const int  g0   = b32 * 2;
            const short a0  = as_short(xraw[g0]);
            const short a1  = as_short(xraw[g0 + 1]);
            float d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m12, 0.0f);
            d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4m_unpack_x3_p8_bsel_lo(w[b32 * 3 + 0], hi_b), d0);
            acc = fma(sc0, d0, acc);
            float d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m12, 0.0f);
            d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4m_unpack_x3_p8_bsel_hi(w[b32 * 3 + 1], hi_b), d1);
            acc = fma(sc1, d1, acc);
        }
    }

    slm_part[ks][is_up][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        global const float* De = D + (long)e * N2;
        global const float* Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
        const float tg = slm_part[0][0][lane] + slm_part[1][0][lane] + slm_part[2][0][lane] + slm_part[3][0][lane];
        const float tu = slm_part[0][1][lane] + slm_part[1][1][lane] + slm_part[2][1][lane] + slm_part[3][1][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        const float g_val = fma(tg, De[col_g], bg);
        const float u_val = fma(tu, De[col_u], bu);
        const float act   = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        OutAct[(long)p * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}
#endif // !XE_TARGET_DG2

// -------------------------------------------------------------------------
// 55. Fast 8-SG XeBit4 MoE Gate+Up+SiLU (128-GRF, 0-spill, ~510 GB/s on B70!)
//     Grid: (ceil(I / 16), P, 1), Local: (128, 1, 1) -> 2048 SGs = 1 full wave!
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_prerot_fast(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const int*    Ids,    // [P] expert id per pair
    global ushort*       OutAct, // [P, I] BF16
    const int I, const int K, const int E, const int in_div
) {
    local float slm_part[4][2][16];
    const int n0    = (int)get_group_id(0) * 16;
    const int p     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2    = 2 * I;

    const int e = Ids[p];
    if (e < 0 || e >= E) {
        if (sg == 0 && col_g < I) OutAct[(long)p * I + col_g] = (ushort)0;
        return;
    }

    const int in_row    = p / in_div;
    const int cw        = is_up * I + n0;
    const int k8        = K >> 3;
    const int k64       = K >> 6;
    const int n_blk     = K >> 7;
    global const ushort* xr = X_rot + (long)in_row * K;
    global const uint*   We = W + (long)e * k8 * N2;
    global const ushort* up = U + ((long)e * k64 + ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m24        = (int8)(0xC1C0C1C0);

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N2);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const short a = as_short(xraw[half_i * 4 + g]);
                float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
                d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_x4_p16_bsel(w[2 * g], w[2 * g + 1]), d);
                acc = fma((float)(((u4 >> (4 * g)) & 0xFu) + 1u), d, acc);
            }
        }
        up += u_stride;
    }

    slm_part[ks][is_up][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        global const float* De = D + (long)e * N2;
        global const float* Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
        const float tg = slm_part[0][0][lane] + slm_part[1][0][lane] + slm_part[2][0][lane] + slm_part[3][0][lane];
        const float tu = slm_part[0][1][lane] + slm_part[1][1][lane] + slm_part[2][1][lane] + slm_part[3][1][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        const float g_val = fma(tg, De[col_g], bg);
        const float u_val = fma(tu, De[col_u], bu);
        const float act   = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        OutAct[(long)p * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// -------------------------------------------------------------------------
// 56. Fast 16-SG XeBit4 MoE Down + Weighted Reduce + Shared Add (128-GRF, 0-spill!)
//     2 SGs per expert (ks = 0..1, blk = ks, ks+2, ...) -> 128 x 16 = 2048 SGs = 1 full wave!
//     Grid: (ceil(N / 16), M, 1), Local: (256, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_red_prerot_fast(
    global const ushort* Act_rot, // [M*8, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const int*    Ids,     // [M, 8]
    global const float*  Weights, // [M, 8]
    global const ushort* ShOut,   // [M, N] BF16
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E
) {
    local float slm_part[2][8][16];
    const int n0   = (int)get_group_id(0) * 16;
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col  = n0 + lane;
    const int ek   = sg & 7;
    const int ks   = sg >> 3;
    const int p    = m * 8 + ek;
    const int e    = Ids[p];

    float acc = 0.0f;
    if (e >= 0 && e < E && n0 < N) {
        const int k8    = K >> 3;
        const int k64   = K >> 6;
        const int n_blk = K >> 7;
        global const ushort* xr = Act_rot + (long)p * K;
        global const uint*   We = W + (long)e * k8 * N;
        const int n_half        = (n_blk + 1) >> 1;
        const int blk_start     = ks * n_half;
        const int blk_end       = (ks == 0) ? n_half : n_blk;
        global const ushort* up = U + ((long)e * k64 + blk_start * 2) * N + n0;
        const long u_stride     = (long)(2 * N);
        const int8 b_m24        = (int8)(0xC1C0C1C0);

        __attribute__((opencl_unroll_hint(1)))
        for (int blk = blk_start; blk < blk_end; ++blk) {
            const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                uint w[8];
                intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
                const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const short a = as_short(xraw[half_i * 4 + g]);
                    float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
                    d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_x4_p16_bsel(w[2 * g], w[2 * g + 1]), d);
                    acc = fma((float)(((u4 >> (4 * g)) & 0xFu) + 1u), d, acc);
                }
            }
            up += u_stride;
        }
    }
    slm_part[ks][ek][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ks == 0 && col < N) {
        float val = 0.0f;
        if (e >= 0 && e < E) {
            const float tot   = slm_part[0][ek][lane] + slm_part[1][ek][lane];
            const float b     = (Bias != 0) ? Bias[(long)e * N + col] : 0.0f;
            const float out_e = intel_convert_as_bfloat16_float(
                intel_convert_bfloat16_as_ushort(fma(tot, D[(long)e * N + col], b)));
            val = out_e * Weights[p];
        }
        slm_part[0][ek][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && col < N) {
        const float sum = slm_part[0][0][lane] + slm_part[0][1][lane] + slm_part[0][2][lane] + slm_part[0][3][lane]
                        + slm_part[0][4][lane] + slm_part[0][5][lane] + slm_part[0][6][lane] + slm_part[0][7][lane];
        const float sh  = intel_convert_as_bfloat16_float(ShOut[(long)m * N + col]) * ShGate[m];
        Out[(long)m * N + col] = intel_convert_bfloat16_as_ushort(sum + sh);
    }
}

// -------------------------------------------------------------------------
// 57. Fast 16-SG XeBit3 MoE Down + Weighted Reduce + Shared Add (128-GRF, 0-spill!)
//     Grid: (ceil(N / 16), M, 1), Local: (256, 1, 1)
// -------------------------------------------------------------------------
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x3_down_red_prerot_fast(
    global const ushort* Act_rot, // [M*8, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,       // [E, 3*(K/32), N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const int*    Ids,     // [M, 8]
    global const float*  Weights, // [M, 8]
    global const ushort* ShOut,   // [M, N] BF16
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E
) {
    local float slm_part[2][8][16];
    const int n0   = (int)get_group_id(0) * 16;
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col  = n0 + lane;
    const int ek   = sg & 7;
    const int ks   = sg >> 3;
    const int p    = m * 8 + ek;
    const int e    = Ids[p];

    float acc = 0.0f;
    if (e >= 0 && e < E && n0 < N) {
        const int total_rows = (K >> 5) * 3;
        const int k64        = K >> 6;
        const int n_blk      = K >> 7;
        global const ushort* xr = Act_rot + (long)p * K;
        global const uint*   We = W + (long)e * total_rows * N;
        const int n_half        = (n_blk + 1) >> 1;
        const int blk_start     = ks * n_half;
        const int blk_end       = (ks == 0) ? n_half : n_blk;
        global const ushort* up = U + ((long)e * k64 + blk_start * 2) * N + n0;
        const long u_stride     = (long)(2 * N);
        const int8 b_m12        = (int8)(0xC140C140);

        __attribute__((opencl_unroll_hint(1)))
        for (int blk = blk_start; blk < blk_end; ++blk) {
            const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
            uint w[12];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, total_rows, N * 4, (int2)(n0, blk * 12), w);
            intel_sub_group_2d_block_read_32b_4r16x1c((global void*)We, N * 4, total_rows, N * 4, (int2)(n0, blk * 12 + 8), w + 8);
            const uint u0 = (uint)intel_sub_group_block_read_us(up);
            const uint u1 = (uint)intel_sub_group_block_read_us(up + N);
            up += u_stride;
            #pragma unroll
            for (int b32 = 0; b32 < 4; ++b32) {
                const uint u4   = (b32 < 2) ? u0 : u1;
                const int  sh0  = (b32 & 1) * 8;
                const float sc0 = (float)(((u4 >>  sh0)      & 0xFu) + 1u);
                const float sc1 = (float)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
                const uint hi_b = w[b32 * 3 + 2];
                const int  g0   = b32 * 2;
                const short a0  = as_short(xraw[g0]);
                const short a1  = as_short(xraw[g0 + 1]);
                float d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m12, 0.0f);
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4m_unpack_x3_p8_bsel_lo(w[b32 * 3 + 0], hi_b), d0);
                acc = fma(sc0, d0, acc);
                float d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m12, 0.0f);
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4m_unpack_x3_p8_bsel_hi(w[b32 * 3 + 1], hi_b), d1);
                acc = fma(sc1, d1, acc);
            }
        }
    }
    slm_part[ks][ek][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ks == 0 && col < N) {
        float val = 0.0f;
        if (e >= 0 && e < E) {
            const float tot   = slm_part[0][ek][lane] + slm_part[1][ek][lane];
            const float b     = (Bias != 0) ? Bias[(long)e * N + col] : 0.0f;
            const float out_e = intel_convert_as_bfloat16_float(
                intel_convert_bfloat16_as_ushort(fma(tot, D[(long)e * N + col], b)));
            val = out_e * Weights[p];
        }
        slm_part[0][ek][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && col < N) {
        const float sum = slm_part[0][0][lane] + slm_part[0][1][lane] + slm_part[0][2][lane] + slm_part[0][3][lane]
                        + slm_part[0][4][lane] + slm_part[0][5][lane] + slm_part[0][6][lane] + slm_part[0][7][lane];
        const float sh  = intel_convert_as_bfloat16_float(ShOut[(long)m * N + col]) * ShGate[m];
        Out[(long)m * N + col] = intel_convert_bfloat16_as_ushort(sum + sh);
    }
}
#endif // !XE_TARGET_DG2

// -------------------------------------------------------------------------
// 58. Fast 8-SG XeBit4 MoE Down + Weighted Reduce + Shared Add for M >= 2 (128-GRF, 0-spill!)
//     At M >= 2, 128*M WGs x 8 SGs >= 2048 SGs (100%+ wave occupancy!) with 1 barrier.
//     Accumulates even blks into acc0 and odd blks into acc1, then tot = acc0 + acc1 ->
//     100% bit-for-bit M-invariant with 16-SG M=1 qwen4_moe_x4_down_red_prerot_fast!
//     Grid: (ceil(N / 16), M, 1), Local: (128, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_red_prerot_fast_m2(
    global const ushort* Act_rot, // [M*8, K] BF16 (already FWHT128-rotated!)
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const int*    Ids,     // [M, 8]
    global const float*  Weights, // [M, 8]
    global const ushort* ShOut,   // [M, N] BF16
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E
) {
    local float slm_exp[8][16];
    const int n0   = (int)get_group_id(0) * 16;
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col  = n0 + lane;
    const int p    = m * 8 + sg;
    const int e    = Ids[p];

    float val = 0.0f;
    if (e >= 0 && e < E && n0 < N) {
        const int k8    = K >> 3;
        const int k64   = K >> 6;
        const int n_blk = K >> 7;
        global const ushort* xr = Act_rot + (long)p * K;
        global const uint*   We = W + (long)e * k8 * N;
        global const ushort* up = U + (long)e * k64 * N + n0;
        const long u_stride     = (long)(2 * N);
        const int8 b_m24        = (int8)(0xC1C0C1C0);

        const int n_half = (n_blk + 1) >> 1;
        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int blk = 0; blk < n_blk; ++blk) {
            const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
            float a_blk = (blk >= n_half) ? acc1 : acc0;
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                uint w[8];
                intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
                const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const short a = as_short(xraw[half_i * 4 + g]);
                    float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
                    d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_x4_p16_bsel(w[2 * g], w[2 * g + 1]), d);
                    a_blk = fma((float)(((u4 >> (4 * g)) & 0xFu) + 1u), d, a_blk);
                }
            }
            if (blk >= n_half) acc1 = a_blk; else acc0 = a_blk;
            up += u_stride;
        }
        if (col < N) {
            const float tot   = acc0 + acc1;
            const float b     = (Bias != 0) ? Bias[(long)e * N + col] : 0.0f;
            const float out_e = intel_convert_as_bfloat16_float(
                intel_convert_bfloat16_as_ushort(fma(tot, D[(long)e * N + col], b)));
            val = out_e * Weights[p];
        }
    }
    slm_exp[sg][lane] = val;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && col < N) {
        const float sum = slm_exp[0][lane] + slm_exp[1][lane] + slm_exp[2][lane] + slm_exp[3][lane]
                        + slm_exp[4][lane] + slm_exp[5][lane] + slm_exp[6][lane] + slm_exp[7][lane];
        const float sh  = intel_convert_as_bfloat16_float(ShOut[(long)m * N + col]) * ShGate[m];
        Out[(long)m * N + col] = intel_convert_bfloat16_as_ushort(sum + sh);
    }
}

// -------------------------------------------------------------------------
// 59. Grouped M=2..8 Routed XeBit4 Gate+Up+SiLU via BF16 XMX dpas.8x8 (128-GRF, 0-spill!)
//     Bit-for-bit M-invariant with qwen4_moe_x4_gu_silu_prerot_fast!
//     Grid: (ceil(I / 16), P, 1), Local: (128, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_bf16_xmx_grp_routed(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated)
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const int*    Grp,    // [3 * 64] from qwen4_moe_group_m8
    global ushort*       OutAct, // [P, I] BF16
    const int I, const int K, const int M
) {
    local float slm_part[4][2][8][16];
    const int n0    = (int)get_group_id(0) * 16;
    const int u     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;

    const int e = Grp[u];
    if (e < 0) return;
    const uint mask = (uint)Grp[64 + u];
    const uint slot = (uint)Grp[128 + u];

    const int N2    = 2 * I;
    const int cw    = is_up * I + n0;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;
    global const uint*   We = W + (long)e * k8 * N2;
    global const ushort* up = U + ((long)e * k64 + ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m24        = (int8)(0xC1C0C1C0);

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N2);
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c(
                    (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + h2 * 32, 0), ab);
                const short8 a0 = as_short8(vload8(0, &ab[0]));
                const short8 a1 = as_short8(vload8(0, &ab[8]));
                const int g0    = h2 * 2;
                const int g1    = g0 + 1;
                float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f));
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4m_unpack_x4_p16_bsel(w[2 * g0], w[2 * g0 + 1]), d0);
                acc = fma((float8)((float)(((u4 >> (4 * g0)) & 0xFu) + 1u)), d0, acc);
                float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f));
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4m_unpack_x4_p16_bsel(w[2 * g1], w[2 * g1 + 1]), d1);
                acc = fma((float8)((float)(((u4 >> (4 * g1)) & 0xFu) + 1u)), d1, acc);
            }
        }
        up += u_stride;
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][t][lane] = acc[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int t     = sg;
    const int col_g = n0 + lane;
    if (((mask >> t) & 1u) && col_g < I) {
        const int col_u        = I + col_g;
        global const float* De = D + (long)e * N2;
        global const float* Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
        const float tg = slm_part[0][0][t][lane] + slm_part[1][0][t][lane] + slm_part[2][0][t][lane] + slm_part[3][0][t][lane];
        const float tu = slm_part[0][1][t][lane] + slm_part[1][1][t][lane] + slm_part[2][1][t][lane] + slm_part[3][1][t][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        const float g_val = fma(tg, De[col_g], bg);
        const float u_val = fma(tu, De[col_u], bu);
        const float act   = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        const int   row   = t * 8 + (int)((slot >> (4 * t)) & 0xFu);
        OutAct[(long)row * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }
}

// -------------------------------------------------------------------------
// 60. Grouped M=2..8 Routed XeBit4 Down + Weighted Reduce + Shared Add via BF16 XMX (128-GRF, 0-spill!)
//     Exact same interleaved K-split (ks = 0..1, blk = ks; blk += 2) + b_m24 chain as M=1
//     -> bit-for-bit M-invariant with qwen4_moe_x4_down_red_prerot_fast!
//     Grid: (ceil(N / 16), 1, 1), Local: (256, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_bf16_xmx_grp_routed(
    global const ushort* Act_rot, // [P, K] BF16 rotated
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const ushort* ShOut,   // [M, N] BF16 (precomputed by shared expert)
    global const int*    Ids,     // [M, 8] expert/slot id per pair
    global const int*    Grp,     // [3 * 64] from qwen4_moe_group_m8
    global const float*  Weights, // [M, 8]
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E, const int M
) {
    local float slm_val[2][8][8][16]; // [ks][token][top-k slot][lane] = 8 KiB
    const int P     = M * 8;
    const int n0    = (int)get_group_id(0) * 16;
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int col   = n0 + lane;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    #pragma unroll
    for (int i = 0; i < 8; ++i) ((local float*)slm_val)[i * 256 + lid] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    // One block message for Grp[0..63] (unused entries are -1).
    const uint4 g4 = intel_sub_group_block_read4((global const uint*)Grp);
    int n_grp = ((lane      < P && (int)g4.s0 >= 0) ? 1 : 0) + ((16 + lane < P && (int)g4.s1 >= 0) ? 1 : 0)
              + ((32 + lane < P && (int)g4.s2 >= 0) ? 1 : 0) + ((48 + lane < P && (int)g4.s3 >= 0) ? 1 : 0);
    n_grp = sub_group_reduce_add(n_grp);

    const int  n_tasks  = n_grp * 2;
    const int  n_half   = (n_blk + 1) >> 1;
    const int8 b_m24    = (int8)(0xC1C0C1C0);

    // Per K-block, both weight tiles, both scale words and the 8 tokens' activation rows are issued together.
    // The row reads are unconditional: a token outside the group reads row 0, and its DPAS row is never stored.
    // (A load under an `if` makes IGC wait on its result before issuing the next one.)
    #define Q4M_ROW(T) \
        global const ushort* xr##T = Act_rot + (long)(((mask >> (T)) & 1u) ? (T) * 8 + (int)((slot >> (4 * (T))) & 0xFu) : 0) * K;
    #define Q4M_AVEC(J) as_short8((ushort8)(x0[J], x1[J], x2[J], x3[J], x4[J], x5[J], x6[J], x7[J]))
    #define Q4M_DP4_R(J, WT, G, U4) { \
        const short8 av = Q4M_AVEC(J); \
        float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(av, b_m24, (float8)(0.0f)); \
        d = intel_sub_group_bf16_bf16_matrix_mad_k16(av, q4m_unpack_x4_p16_bsel(WT[2 * (G)], WT[2 * (G) + 1]), d); \
        acc = fma((float8)((float)(((U4 >> (4 * (G))) & 0xFu) + 1u)), d, acc); \
    }

    __attribute__((opencl_unroll_hint(1)))
    for (int task = sg; task < n_tasks; task += 16) {
        const int gu        = task >> 1;
        const int ks        = task & 1;
        const int blk_start = ks * n_half;
        const int blk_end   = (ks == 0) ? n_half : n_blk;
        const int e         = Grp[gu];
        const uint mask     = (uint)Grp[64 + gu];
        const uint slot     = (uint)Grp[128 + gu];
        global const uint*   We = W + (long)e * k8 * N;
        global const ushort* Ue = U + (long)e * k64 * N;
        Q4M_ROW(0) Q4M_ROW(1) Q4M_ROW(2) Q4M_ROW(3) Q4M_ROW(4) Q4M_ROW(5) Q4M_ROW(6) Q4M_ROW(7)

        float8 acc = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int blk = blk_start; blk < blk_end; ++blk) {
            uint wa[8], wb[8];
            ushort ub[2];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, blk * 16), wa);
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, blk * 16 + 8), wb);
            intel_sub_group_2d_block_read_16b_2r16x1c((global void*)Ue, N * 2, k64, N * 2, (int2)(n0, blk * 2), ub);
            const ushort8 x0 = intel_sub_group_block_read_us8(xr0 + (blk << 7));
            const ushort8 x1 = intel_sub_group_block_read_us8(xr1 + (blk << 7));
            const ushort8 x2 = intel_sub_group_block_read_us8(xr2 + (blk << 7));
            const ushort8 x3 = intel_sub_group_block_read_us8(xr3 + (blk << 7));
            const ushort8 x4 = intel_sub_group_block_read_us8(xr4 + (blk << 7));
            const ushort8 x5 = intel_sub_group_block_read_us8(xr5 + (blk << 7));
            const ushort8 x6 = intel_sub_group_block_read_us8(xr6 + (blk << 7));
            const ushort8 x7 = intel_sub_group_block_read_us8(xr7 + (blk << 7));

            const uint u0 = (uint)ub[0];
            Q4M_DP4_R(0, wa, 0, u0); Q4M_DP4_R(1, wa, 1, u0); Q4M_DP4_R(2, wa, 2, u0); Q4M_DP4_R(3, wa, 3, u0);
            const uint u1 = (uint)ub[1];
            Q4M_DP4_R(4, wb, 0, u1); Q4M_DP4_R(5, wb, 1, u1); Q4M_DP4_R(6, wb, 2, u1); Q4M_DP4_R(7, wb, 3, u1);
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if ((mask >> t) & 1u) {
                const int k = (int)((slot >> (4 * t)) & 0xFu);
                slm_val[ks][t][k][lane] = acc[t];
            }
        }
    }
    #undef Q4M_ROW
    #undef Q4M_AVEC
    #undef Q4M_DP4_R
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < M && col < N) {
        const int t = sg;
        // Ids, weights, scales and biases of the 8 experts are all issued before the first is used.
        const int8   ids = vload8(0, Ids + t * 8);
        const float8 wts = vload8(0, Weights + t * 8);
        global const float* Bp = (Bias != 0) ? Bias : D;
        #define Q4M_RED_LD(K_) \
            const int  ok##K_ = ids.s##K_ >= 0 && ids.s##K_ < E; \
            const long at##K_ = (long)(ok##K_ ? ids.s##K_ : 0) * N + col; \
            const float dv##K_ = D[at##K_]; \
            const float bv##K_ = Bp[at##K_];
        #define Q4M_RED_ADD(K_) \
            if (ok##K_) { \
                const float tot   = slm_val[0][t][K_][lane] + slm_val[1][t][K_][lane]; \
                const float b     = (Bias != 0) ? bv##K_ : 0.0f; \
                const float out_e = intel_convert_as_bfloat16_float( \
                    intel_convert_bfloat16_as_ushort(fma(tot, dv##K_, b))); \
                sum += out_e * wts.s##K_; \
            }
        Q4M_RED_LD(0) Q4M_RED_LD(1) Q4M_RED_LD(2) Q4M_RED_LD(3) Q4M_RED_LD(4) Q4M_RED_LD(5) Q4M_RED_LD(6) Q4M_RED_LD(7)
        float sum = 0.0f;
        Q4M_RED_ADD(0) Q4M_RED_ADD(1) Q4M_RED_ADD(2) Q4M_RED_ADD(3) Q4M_RED_ADD(4) Q4M_RED_ADD(5) Q4M_RED_ADD(6) Q4M_RED_ADD(7)
        #undef Q4M_RED_LD
        #undef Q4M_RED_ADD
        const float out_sh = intel_convert_as_bfloat16_float(ShOut[(long)t * N + col]);
        Out[(long)t * N + col] = intel_convert_bfloat16_as_ushort(sum + out_sh * ShGate[t]);
    }
}

// -------------------------------------------------------------------------
// 60b. Single-Pass M=9..16 Grouped Routed XeBit4 Gate+Up+SiLU via BF16 XMX (128-GRF, 0-spill!)
//      Reads each unique routed expert's W4 weights ONCE across both 8-row halves, skipping
//      inactive halves. Bit-for-bit M-invariant with M=1 qwen4_moe_x4_gu_silu_prerot_fast!
//      Grid: (ceil(I / 16), P, 1) with P = M * 8, Local: (128, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_bf16_xmx_grp_routed_m16(
    global const ushort* X_rot,  // [M, K] BF16 (already FWHT128-rotated)
    global const uint*   W,      // [E, K/8, 2*I] uint32
    global const ushort* U,      // [E, K/64, 2*I] uint16
    global const float*  D,      // [E, 2*I] fp32
    global const float*  Bias,   // [E, 2*I] fp32 or 0
    global const int*    Grp,    // [4 * 128] from qwen4_moe_group_m16 / qwen4_router_*_group_m16
    global ushort*       OutAct, // [P, I] BF16
    const int I, const int K, const int M
) {
    local float slm_part[4][2][16][16]; // 8 KiB
    const int n0    = (int)get_group_id(0) * 16;
    const int u     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;

    const int e = Grp[u];
    if (e < 0) return;
    const uint mask    = (uint)Grp[128 + u];
    const uint slot_lo = (uint)Grp[256 + u];
    const uint slot_hi = (uint)Grp[384 + u];
    const bool has_lo  = (mask & 0xFFu) != 0u;
    const bool has_hi  = (mask >> 8) != 0u;

    const int N2    = 2 * I;
    const int cw    = is_up * I + n0;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;
    global const uint*   We = W + (long)e * k8 * N2;
    global const ushort* up = U + ((long)e * k64 + ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m24        = (int8)(0xC1C0C1C0);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N2);
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                const int g0    = h2 * 2;
                const int g1    = g0 + 1;
                const float sc0 = (float)(((u4 >> (4 * g0)) & 0xFu) + 1u);
                const float sc1 = (float)(((u4 >> (4 * g1)) & 0xFu) + 1u);
                const int8 b0   = q4m_unpack_x4_p16_bsel(w[2 * g0], w[2 * g0 + 1]);
                const int8 b1   = q4m_unpack_x4_p16_bsel(w[2 * g1], w[2 * g1 + 1]);
                if (has_lo) {
                    ushort ab[16];
                    intel_sub_group_2d_block_read_16b_8r16x2c(
                        (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + h2 * 32, 0), ab);
                    const short8 a0 = as_short8(vload8(0, &ab[0]));
                    const short8 a1 = as_short8(vload8(0, &ab[8]));
                    float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f));
                    d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, d0);
                    acc0 = fma((float8)(sc0), d0, acc0);
                    float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f));
                    d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d1);
                    acc0 = fma((float8)(sc1), d1, acc0);
                }
                if (has_hi) {
                    ushort ab[16];
                    intel_sub_group_2d_block_read_16b_8r16x2c(
                        (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + h2 * 32, 8), ab);
                    const short8 a0 = as_short8(vload8(0, &ab[0]));
                    const short8 a1 = as_short8(vload8(0, &ab[8]));
                    float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f));
                    d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, d0);
                    acc1 = fma((float8)(sc0), d0, acc1);
                    float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f));
                    d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, d1);
                    acc1 = fma((float8)(sc1), d1, acc1);
                }
            }
        }
        up += u_stride;
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][t][lane] = acc0[t];
    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][8 + t][lane] = acc1[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int col_g = n0 + lane;
    if (col_g < I) {
        const int col_u        = I + col_g;
        global const float* De = D + (long)e * N2;
        global const float* Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
        const float dg = De[col_g];
        const float du = De[col_u];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        #pragma unroll
        for (int ht = 0; ht < 2; ++ht) {
            const int t = ht * 8 + sg;
            if ((mask >> t) & 1u) {
                const float tg    = slm_part[0][0][t][lane] + slm_part[1][0][t][lane] + slm_part[2][0][t][lane] + slm_part[3][0][t][lane];
                const float tu    = slm_part[0][1][t][lane] + slm_part[1][1][t][lane] + slm_part[2][1][t][lane] + slm_part[3][1][t][lane];
                const float g_val = fma(tg, dg, bg);
                const float u_val = fma(tu, du, bu);
                const float act   = (g_val / (1.0f + native_exp(-g_val))) * u_val;
                const uint  sl    = (ht == 0) ? ((slot_lo >> (4 * sg)) & 0xFu) : ((slot_hi >> (4 * sg)) & 0xFu);
                const int   row   = t * 8 + (int)sl;
                OutAct[(long)row * I + col_g] = intel_convert_bfloat16_as_ushort(act);
            }
        }
    }
}

// -------------------------------------------------------------------------
// 60c. Single-Pass M=9..16 Grouped Routed XeBit4 Down + Weighted Reduce + Shared Add via BF16 XMX
//      (128-GRF, 0-spill!) Reads each unique routed expert's W4 weights ONCE across both 8-row halves,
//      reusing activation registers across halves to stay ~76 GRF. All 16 tokens reduce in parallel.
//      Bit-for-bit M-invariant with M=1 qwen4_moe_x4_down_red_prerot_fast and M=2..8 grp_routed!
//      Grid: (ceil(N / 16), 1, 1), Local: (256, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_down_bf16_xmx_grp_routed_m16(
    global const ushort* Act_rot, // [P, K] BF16 rotated
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const ushort* ShOut,   // [M, N] BF16 (precomputed by shared expert)
    global const int*    Ids,     // [M, 8] expert/slot id per pair
    global const int*    Grp,     // [4 * 128] from qwen4_moe_group_m16 / qwen4_router_*_group_m16
    global const float*  Weights, // [M, 8]
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E, const int M
) {
    local float slm_val[2][16][8][16]; // [ks][token][top-k slot][lane] = 16 KiB
    const int P     = M * 8;
    const int n0    = (int)get_group_id(0) * 16;
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int col   = n0 + lane;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    #pragma unroll
    for (int i = 0; i < 16; ++i) ((local float*)slm_val)[i * 256 + lid] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint4 g4a = intel_sub_group_block_read4((global const uint*)Grp);
    const uint4 g4b = intel_sub_group_block_read4((global const uint*)(Grp + 64));
    int n_grp = ((       lane < P && (int)g4a.s0 >= 0) ? 1 : 0) + (( 16 + lane < P && (int)g4a.s1 >= 0) ? 1 : 0)
              + (( 32 + lane < P && (int)g4a.s2 >= 0) ? 1 : 0) + (( 48 + lane < P && (int)g4a.s3 >= 0) ? 1 : 0)
              + (( 64 + lane < P && (int)g4b.s0 >= 0) ? 1 : 0) + (( 80 + lane < P && (int)g4b.s1 >= 0) ? 1 : 0)
              + (( 96 + lane < P && (int)g4b.s2 >= 0) ? 1 : 0) + ((112 + lane < P && (int)g4b.s3 >= 0) ? 1 : 0);
    n_grp = sub_group_reduce_add(n_grp);

    const int  n_tasks  = n_grp * 2;
    const int  n_half   = (n_blk + 1) >> 1;
    const long u_stride = (long)(2 * N);
    const int8 b_m24    = (int8)(0xC1C0C1C0);

    #define Q4M16R_LOAD_LO(T, COMP)                                                                         \
        if ((mask >> (T)) & 1u) {                                                                           \
            const int p = (T) * 8 + (int)((slot_lo >> (4 * (T))) & 0xFu);                                   \
            const ushort4 xv = intel_sub_group_block_read_us4(Act_rot + (long)p * K + kb * 64);             \
            a0.COMP = as_short(xv.s0); a1.COMP = as_short(xv.s1);                                           \
            a2.COMP = as_short(xv.s2); a3.COMP = as_short(xv.s3);                                           \
        }
    #define Q4M16R_LOAD_HI(T, COMP)                                                                         \
        if ((mask >> (8 + (T))) & 1u) {                                                                     \
            const int p = (8 + (T)) * 8 + (int)((slot_hi >> (4 * (T))) & 0xFu);                             \
            const ushort4 xv = intel_sub_group_block_read_us4(Act_rot + (long)p * K + kb * 64);             \
            a0.COMP = as_short(xv.s0); a1.COMP = as_short(xv.s1);                                           \
            a2.COMP = as_short(xv.s2); a3.COMP = as_short(xv.s3);                                           \
        }
    #define Q4M16R_DPAS(AVEC, WA, WB, SHF, ACCV)                                                            \
        {                                                                                                   \
            float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16((AVEC), b_m24, (float8)(0.0f));             \
            d = intel_sub_group_bf16_bf16_matrix_mad_k16((AVEC), q4m_unpack_x4_p16_bsel((WA), (WB)), d);    \
            (ACCV) = fma((float8)((float)(((u4 >> (SHF)) & 0xFu) + 1u)), d, (ACCV));                        \
        }

    __attribute__((opencl_unroll_hint(1)))
    for (int task = sg; task < n_tasks; task += 16) {
        const int gu        = task >> 1;
        const int ks        = task & 1;
        const int blk_start = ks * n_half;
        const int blk_end   = (ks == 0) ? n_half : n_blk;
        const int e         = Grp[gu];
        const uint mask     = (uint)Grp[128 + gu];
        const uint slot_lo  = (uint)Grp[256 + gu];
        const uint slot_hi  = (uint)Grp[384 + gu];
        const bool has_lo   = (mask & 0xFFu) != 0u;
        const bool has_hi   = (mask >> 8) != 0u;
        global const uint*   We = W + (long)e * k8 * N;
        global const ushort* up = U + ((long)e * k64 + blk_start * 2) * N + n0;

        float8 acc0 = (float8)(0.0f);
        float8 acc1 = (float8)(0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int blk = blk_start; blk < blk_end; ++blk) {
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int kb = blk * 2 + half_i;
                uint w[8];
                intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);
                const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N);
                if (has_lo) {
                    short8 a0 = (short8)(0), a1 = (short8)(0), a2 = (short8)(0), a3 = (short8)(0);
                    Q4M16R_LOAD_LO(0, s0); Q4M16R_LOAD_LO(1, s1); Q4M16R_LOAD_LO(2, s2); Q4M16R_LOAD_LO(3, s3);
                    Q4M16R_LOAD_LO(4, s4); Q4M16R_LOAD_LO(5, s5); Q4M16R_LOAD_LO(6, s6); Q4M16R_LOAD_LO(7, s7);
                    Q4M16R_DPAS(a0, w[0], w[1],  0, acc0);
                    Q4M16R_DPAS(a1, w[2], w[3],  4, acc0);
                    Q4M16R_DPAS(a2, w[4], w[5],  8, acc0);
                    Q4M16R_DPAS(a3, w[6], w[7], 12, acc0);
                }
                if (has_hi) {
                    short8 a0 = (short8)(0), a1 = (short8)(0), a2 = (short8)(0), a3 = (short8)(0);
                    Q4M16R_LOAD_HI(0, s0); Q4M16R_LOAD_HI(1, s1); Q4M16R_LOAD_HI(2, s2); Q4M16R_LOAD_HI(3, s3);
                    Q4M16R_LOAD_HI(4, s4); Q4M16R_LOAD_HI(5, s5); Q4M16R_LOAD_HI(6, s6); Q4M16R_LOAD_HI(7, s7);
                    Q4M16R_DPAS(a0, w[0], w[1],  0, acc1);
                    Q4M16R_DPAS(a1, w[2], w[3],  4, acc1);
                    Q4M16R_DPAS(a2, w[4], w[5],  8, acc1);
                    Q4M16R_DPAS(a3, w[6], w[7], 12, acc1);
                }
            }
            up += u_stride;
        }
        if (has_lo) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if ((mask >> t) & 1u) {
                    const int k = (int)((slot_lo >> (4 * t)) & 0xFu);
                    slm_val[ks][t][k][lane] = acc0[t];
                }
            }
        }
        if (has_hi) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if ((mask >> (8 + t)) & 1u) {
                    const int k = (int)((slot_hi >> (4 * t)) & 0xFu);
                    slm_val[ks][8 + t][k][lane] = acc1[t];
                }
            }
        }
    }
    #undef Q4M16R_LOAD_LO
    #undef Q4M16R_LOAD_HI
    #undef Q4M16R_DPAS
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < M && col < N) {
        const int t = sg;
        const int8   ids = vload8(0, Ids + t * 8);
        const float8 wts = vload8(0, Weights + t * 8);
        global const float* Bp = (Bias != 0) ? Bias : D;
        #define Q4M16R_RED_LD(K_) \
            const int  ok##K_ = ids.s##K_ >= 0 && ids.s##K_ < E; \
            const long at##K_ = (long)(ok##K_ ? ids.s##K_ : 0) * N + col; \
            const float dv##K_ = D[at##K_]; \
            const float bv##K_ = Bp[at##K_];
        #define Q4M16R_RED_ADD(K_) \
            if (ok##K_) { \
                const float tot   = slm_val[0][t][K_][lane] + slm_val[1][t][K_][lane]; \
                const float b     = (Bias != 0) ? bv##K_ : 0.0f; \
                const float out_e = intel_convert_as_bfloat16_float( \
                    intel_convert_bfloat16_as_ushort(fma(tot, dv##K_, b))); \
                sum += out_e * wts.s##K_; \
            }
        Q4M16R_RED_LD(0) Q4M16R_RED_LD(1) Q4M16R_RED_LD(2) Q4M16R_RED_LD(3)
        Q4M16R_RED_LD(4) Q4M16R_RED_LD(5) Q4M16R_RED_LD(6) Q4M16R_RED_LD(7)
        float sum = 0.0f;
        Q4M16R_RED_ADD(0) Q4M16R_RED_ADD(1) Q4M16R_RED_ADD(2) Q4M16R_RED_ADD(3)
        Q4M16R_RED_ADD(4) Q4M16R_RED_ADD(5) Q4M16R_RED_ADD(6) Q4M16R_RED_ADD(7)
        #undef Q4M16R_RED_LD
        #undef Q4M16R_RED_ADD
        const float out_sh = intel_convert_as_bfloat16_float(ShOut[(long)t * N + col]);
        Out[(long)t * N + col] = intel_convert_bfloat16_as_ushort(sum + out_sh * ShGate[t]);
    }
}

// -------------------------------------------------------------------------
// 61. Fused MoE Gate+Up+SiLU + Sign x FWHT-128 Epilogue (128-GRF, 0-spill!)
//     Eliminates 40 standalone qwen4_fwht128_bf16 launches per step at M=1 and M=2..8.
//     Requires I % 128 == 0 and I % 16 == 0 (8 WGs per 128-col FWHT block).
//     OutAct [rows, I] and OutRot [rows, I] are bit-identical to unfused gu_silu + fwht128.
// -------------------------------------------------------------------------
inline void q4m_fwht128_block_sg16(
    global const ushort* restrict OutAct,
    global const char*   restrict rot_signs,
    global ushort*       restrict OutRot,
    const long row,
    const int I,
    const int base,
    const int lane
) {
    const ushort8 xraw = intel_sub_group_block_read_us8(OutAct + row * I + base);
    const char8   sg8  = as_char8(intel_sub_group_block_read_uc8((global const uchar*)rot_signs + base));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)sg8[j];
    q4_fwht128_sg16(v, lane);
    ushort8 out;
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = intel_convert_bfloat16_as_ushort(v[j]);
    intel_sub_group_block_write_us8(OutRot + row * I + base, out);
}

// 61a. M=1..8 Routed-Only Fast Gate+Up+SiLU + FWHT-128
//      Grid: (I / 16, P, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_had128_prerot_fast(
    global const ushort* X_rot,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const int*    Ids,
    global ushort*       OutAct,
    global const char*   rot_signs,
    global ushort*       OutRot,
    global uint*         cnt,
    const int I, const int K, const int E, const int in_div
) {
    local float slm_part[4][2][16];
    local int   s_last;
    const int n0    = (int)get_group_id(0) * 16;
    const int p     = (int)get_group_id(1);
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2    = 2 * I;

    const int e = Ids[p];
    if (e < 0 || e >= E) {
        if (sg == 0 && col_g < I) OutAct[(long)p * I + col_g] = (ushort)0;
        return;
    }

    const int in_row    = p / in_div;
    const int cw        = is_up * I + n0;
    const int k8        = K >> 3;
    const int k64       = K >> 6;
    const int n_blk     = K >> 7;
    global const ushort* xr = X_rot + (long)in_row * K;
    global const uint*   We = W + (long)e * k8 * N2;
    global const ushort* up = U + ((long)e * k64 + ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m24        = (int8)(0xC1C0C1C0);

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N2);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const short a = as_short(xraw[half_i * 4 + g]);
                float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
                d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_x4_p16_bsel(w[2 * g], w[2 * g + 1]), d);
                acc = fma((float)(((u4 >> (4 * g)) & 0xFu) + 1u), d, acc);
            }
        }
        up += u_stride;
    }

    slm_part[ks][is_up][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        global const float* De = D + (long)e * N2;
        global const float* Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
        const float tg = slm_part[0][0][lane] + slm_part[1][0][lane] + slm_part[2][0][lane] + slm_part[3][0][lane];
        const float tu = slm_part[0][1][lane] + slm_part[1][1][lane] + slm_part[2][1][lane] + slm_part[3][1][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        const float g_val = fma(tg, De[col_g], bg);
        const float u_val = fma(tu, De[col_u], bu);
        const float act   = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        OutAct[(long)p * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (long)p * (I >> 7) + (get_group_id(0) >> 3)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 7u) == 7u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    if (sg == 0) {
        q4m_fwht128_block_sg16(OutAct, rot_signs, OutRot, (long)p, I, ((int)get_group_id(0) >> 3) << 7, lane);
    }
}

// 61b. Grouped M=2..8 Routed-Only BF16 XMX Gate+Up+SiLU + FWHT-128
//      Grid: (I / 16, P, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_had128_bf16_xmx_grp_routed(
    global const ushort* X_rot,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const int*    Grp,
    global ushort*       OutAct,
    global const char*   rot_signs,
    global ushort*       OutRot,
    global uint*         cnt,
    const int I, const int K, const int M
) {
    local float slm_part[4][2][8][16];
    local int   s_last;
    const int n0    = (int)get_group_id(0) * 16;
    const int u     = (int)get_group_id(1);
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;

    const int e = Grp[u];
    if (e < 0) return;
    const uint mask = (uint)Grp[64 + u];
    const uint slot = (uint)Grp[128 + u];

    const int N2    = 2 * I;
    const int cw    = is_up * I + n0;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;
    global const uint*   We = W + (long)e * k8 * N2;
    global const ushort* up = U + ((long)e * k64 + ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m24        = (int8)(0xC1C0C1C0);

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N2);
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c(
                    (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + h2 * 32, 0), ab);
                const short8 a0 = as_short8(vload8(0, &ab[0]));
                const short8 a1 = as_short8(vload8(0, &ab[8]));
                const int g0    = h2 * 2;
                const int g1    = g0 + 1;
                float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f));
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4m_unpack_x4_p16_bsel(w[2 * g0], w[2 * g0 + 1]), d0);
                acc = fma((float8)((float)(((u4 >> (4 * g0)) & 0xFu) + 1u)), d0, acc);
                float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f));
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4m_unpack_x4_p16_bsel(w[2 * g1], w[2 * g1 + 1]), d1);
                acc = fma((float8)((float)(((u4 >> (4 * g1)) & 0xFu) + 1u)), d1, acc);
            }
        }
        up += u_stride;
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][t][lane] = acc[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int t     = sg;
    const int col_g = n0 + lane;
    if (((mask >> t) & 1u) && col_g < I) {
        const int col_u        = I + col_g;
        global const float* De = D + (long)e * N2;
        global const float* Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
        const float tg = slm_part[0][0][t][lane] + slm_part[1][0][t][lane] + slm_part[2][0][t][lane] + slm_part[3][0][t][lane];
        const float tu = slm_part[0][1][t][lane] + slm_part[1][1][t][lane] + slm_part[2][1][t][lane] + slm_part[3][1][t][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        const float g_val = fma(tg, De[col_g], bg);
        const float u_val = fma(tu, De[col_u], bu);
        const float act   = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        const int   row   = t * 8 + (int)((slot >> (4 * t)) & 0xFu);
        OutAct[(long)row * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (long)u * (I >> 7) + (get_group_id(0) >> 3)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 7u) == 7u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    if ((mask >> t) & 1u) {
        const long row = (long)t * 8 + (long)((slot >> (4 * t)) & 0xFu);
        q4m_fwht128_block_sg16(OutAct, rot_signs, OutRot, row, I, ((int)get_group_id(0) >> 3) << 7, lane);
    }
}

// 61c. Shared-Folded M=1..8 Gate+Up+SiLU + FWHT-128
//      Grid: (I / 16, P + M, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_had128_prerot_sh(
    global const ushort* X_rot,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const uint*   Wsh,
    global const ushort* Ush,
    global const float*  Dsh,
    global const float*  Bsh,
    global const int*    Ids,
    global ushort*       OutAct,
    global const char*   rot_signs,
    global ushort*       OutRot,
    global uint*         cnt,
    const int I, const int K, const int E, const int in_div, const int P
) {
    local float slm_part[4][2][16];
    local int   s_last;
    const int n0    = (int)get_group_id(0) * 16;
    const int q     = (int)get_group_id(1);
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int col_g = n0 + lane;
    const int col_u = I + n0 + lane;
    const int N2    = 2 * I;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    global const uint*   We;
    global const ushort* Ue;
    global const float*  De;
    global const float*  Be;
    int in_row;
    if (q < P) {
        const int e = Ids[q];
        if (e < 0 || e >= E) {
            if (sg == 0 && col_g < I) OutAct[(long)q * I + col_g] = (ushort)0;
            return;
        }
        in_row = q / in_div;
        We = W + (long)e * k8 * N2;
        Ue = U + (long)e * k64 * N2;
        De = D + (long)e * N2;
        Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
    } else {
        in_row = q - P;
        We = Wsh; Ue = Ush; De = Dsh; Be = Bsh;
    }

    global const ushort* xr  = X_rot + (long)in_row * K;
    global const ushort* upg = Ue + (long)(sg * 2) * N2 + n0;
    global const ushort* upu = upg + I;
    const long u_stride      = (long)(8 * N2);
    const int8 b_m24         = (int8)(0xC1C0C1C0);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = sg; blk < n_blk; blk += 4) {
        const ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint wg[8], wu[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(n0,     kb * 8), wg);
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(I + n0, kb * 8), wu);
            const uint ug = (uint)intel_sub_group_block_read_us(upg + half_i * N2);
            const uint uu = (uint)intel_sub_group_block_read_us(upu + half_i * N2);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const short a  = as_short(xraw[half_i * 4 + g]);
                const float x0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
                const float dg = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_k16_bf16_plus16(wg[2 * g], wg[2 * g + 1]), x0);
                acc_g = fma((float)(((ug >> (4 * g)) & 0xFu) + 1u), dg, acc_g);
                const float du = intel_sub_group_bf16_bf16_matrix_mad_k16(a, q4m_unpack_k16_bf16_plus16(wu[2 * g], wu[2 * g + 1]), x0);
                acc_u = fma((float)(((uu >> (4 * g)) & 0xFu) + 1u), du, acc_u);
            }
        }
        upg += u_stride;
        upu += u_stride;
    }

    slm_part[sg][0][lane] = acc_g;
    slm_part[sg][1][lane] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col_g < I) {
        const float tg = slm_part[0][0][lane] + slm_part[1][0][lane] + slm_part[2][0][lane] + slm_part[3][0][lane];
        const float tu = slm_part[0][1][lane] + slm_part[1][1][lane] + slm_part[2][1][lane] + slm_part[3][1][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act;
        if (q >= P) {
            g_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(g_val));
            u_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(u_val));
            act = (g_val / (1.0f + exp(-g_val))) * u_val;
        } else {
            act = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        }
        OutAct[(long)q * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (long)q * (I >> 7) + (get_group_id(0) >> 3)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 7u) == 7u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    if (sg == 0) {
        q4m_fwht128_block_sg16(OutAct, rot_signs, OutRot, (long)q, I, ((int)get_group_id(0) >> 3) << 7, lane);
    }
}

// 61d. Shared-Folded Grouped M=2..8 BF16 XMX Gate+Up+SiLU + FWHT-128
//      Grid: (I / 16, P + 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_moe_x4_gu_silu_had128_bf16_xmx_grp(
    global const ushort* X_rot,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const uint*   Wsh,
    global const ushort* Ush,
    global const float*  Dsh,
    global const float*  Bsh,
    global const int*    Grp,
    global ushort*       OutAct,
    global const char*   rot_signs,
    global ushort*       OutRot,
    global uint*         cnt,
    const int I, const int K, const int M, const int top_k, const int gs
) {
    local float slm_part[4][2][8][16];
    local int   s_last;
    const int P     = M * top_k;
    const int n0    = (int)get_group_id(0) * 16;
    const int u     = (int)get_group_id(1);
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int is_up = sg >> 2;
    const int ks    = sg & 3;
    const int N2    = 2 * I;
    const int k8    = K >> 3;
    const int k64   = K >> 6;
    const int n_blk = K >> 7;

    global const uint*   We;
    global const ushort* Ue;
    int e = -1;
    uint mask, slot;
    if (u == 0) {
        mask = (1u << M) - 1u;
        slot = 0u;
        We = Wsh;
        Ue = Ush;
    } else {
        const int gu = u - 1;
        e = Grp[gu];
        if (e < 0) return;
        mask = (uint)Grp[gs + gu];
        slot = (uint)Grp[2 * gs + gu];
        We = W + (long)e * k8 * N2;
        Ue = U + (long)e * k64 * N2;
    }

    const int cw = is_up * I + n0;
    global const ushort* up = Ue + (long)(ks * 2) * N2 + cw;
    const long u_stride     = (long)(8 * N2);
    const int8 b_m24        = (int8)(0xC1C0C1C0);

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, N2 * 4, k8, N2 * 4, (int2)(cw, kb * 8), w);
            const uint u4 = (uint)intel_sub_group_block_read_us(up + half_i * N2);
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c(
                    (global void*)X_rot, K * 2, M, K * 2, (int2)(kb * 64 + h2 * 32, 0), ab);
                const short8 a0 = as_short8(vload8(0, &ab[0]));
                const short8 a1 = as_short8(vload8(0, &ab[8]));
                const int g0    = h2 * 2;
                const int g1    = g0 + 1;
                float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f));
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4m_unpack_k16_bf16_plus16(w[2 * g0], w[2 * g0 + 1]), d0);
                acc = fma((float8)((float)(((u4 >> (4 * g0)) & 0xFu) + 1u)), d0, acc);
                float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f));
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4m_unpack_k16_bf16_plus16(w[2 * g1], w[2 * g1 + 1]), d1);
                acc = fma((float8)((float)(((u4 >> (4 * g1)) & 0xFu) + 1u)), d1, acc);
            }
        }
        up += u_stride;
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][t][lane] = acc[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int t = sg;
    const int col_g = n0 + lane;
    if (((mask >> t) & 1u) && col_g < I) {
        global const float* De = (u == 0) ? Dsh : (D + (long)e * N2);
        global const float* Be = (u == 0) ? Bsh : ((Bias != 0) ? (Bias + (long)e * N2) : Bias);
        const int col_u = I + col_g;
        const float tg = slm_part[0][0][t][lane] + slm_part[1][0][t][lane] + slm_part[2][0][t][lane] + slm_part[3][0][t][lane];
        const float tu = slm_part[0][1][t][lane] + slm_part[1][1][t][lane] + slm_part[2][1][t][lane] + slm_part[3][1][t][lane];
        const float bg = (Be != 0) ? Be[col_g] : 0.0f;
        const float bu = (Be != 0) ? Be[col_u] : 0.0f;
        float g_val = fma(tg, De[col_g], bg);
        float u_val = fma(tu, De[col_u], bu);
        float act;
        int row;
        if (u == 0) {
            g_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(g_val));
            u_val = intel_convert_as_bfloat16_float(intel_convert_bfloat16_as_ushort(u_val));
            act = (g_val / (1.0f + exp(-g_val))) * u_val;
            row = P + t;
        } else {
            act = (g_val / (1.0f + native_exp(-g_val))) * u_val;
            row = t * top_k + (int)((slot >> (4 * t)) & 0xFu);
        }
        OutAct[(long)row * I + col_g] = intel_convert_bfloat16_as_ushort(act);
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (long)u * (I >> 7) + (get_group_id(0) >> 3)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 7u) == 7u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
    if ((mask >> t) & 1u) {
        const long rrow = (u == 0) ? (long)(P + t) : ((long)t * top_k + (long)((slot >> (4 * t)) & 0xFu));
        q4m_fwht128_block_sg16(OutAct, rot_signs, OutRot, rrow, I, ((int)get_group_id(0) >> 3) << 7, lane);
    }
}

// =========================================================================
// NemotronH routed experts (xebit4_mixed, docs/QUANTIZING-MODELS.md 1.7): non-gated relu^2 up projection.
//   OutAct[p, c] = bf16(max(D[e, c] * sum_k X_rot[p / in_div, k] * u * q, 0)^2)   for c < I
//   OutAct[p, c] = 0                                                              for I <= c < Ip (down_proj K pad)
// One weight stream (no gate half), otherwise the reduction order of qwen4_moe_x4_gu_silu_prerot: 4 SGs stride the
// 128-blocks of K, fixed-order SLM sum 0..3, so a row's bytes do not depend on M. An invalid expert id writes zeros.
// The padded activation then goes through qwen4_fwht128_bf16 (K = Ip) and qwen4_moe_x4_down_red_prerot (K = Ip).
//     Grid: (Ip / 16, P, 1), Local: (64, 1, 1)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_moe_x4_up_relu2_prerot(
    global const ushort* X_rot,  // [M, K] BF16 (FWHT128-rotated)
    global const uint*   W,      // [E, K/8, I] uint32
    global const ushort* U,      // [E, K/64, I] uint16
    global const float*  D,      // [E, I] fp32
    global const int*    Ids,    // [P] expert id per pair
    global ushort*       OutAct, // [P, Ip] BF16
    const int I, const int Ip, const int K, const int E, const int in_div
) {
    local float slm_part[4][16];
    const int n0 = (int)get_group_id(0) * 16;
    const int p  = (int)get_group_id(1);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col = n0 + lane;
    const int e = Ids[p];
    if (n0 >= I || e < 0 || e >= E) {
        if (sg == 0 && col < Ip) OutAct[(long)p * Ip + col] = (ushort)0;
        return;
    }
    global const ushort* xr = X_rot + (long)(p / in_div) * K;
    const int k8 = K >> 3, k64 = K >> 6;
    global const uint*   We = W + (long)e * k8 * I;
    global const ushort* Ue = U + (long)e * k64 * I;
    float acc = 0.0f;
    for (int blk = sg; blk < (K >> 7); blk += 4) {
        ushort8 xraw = intel_sub_group_block_read_us8(xr + (blk << 7));
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int kb = blk * 2 + half_i;
            uint w[8];
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, I * 4, k8, I * 4, (int2)(n0, kb * 8), w);
            const uint u4 = q4_load_u4_safe(Ue, kb, I, n0, lane);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float xl = intel_convert_as_bfloat16_float(xraw[half_i * 4 + g]);
                acc = fma((float)(((u4 >> (4 * g)) & 0xFu) + 1u), q4_dot16_u4_single_lane(xl, w[2 * g], w[2 * g + 1]), acc);
            }
        }
    }
    slm_part[sg][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && col < I) {
        const float t = slm_part[0][lane] + slm_part[1][lane] + slm_part[2][lane] + slm_part[3][lane];
        const float u = fmax(t * D[(long)e * I + col], 0.0f);
        OutAct[(long)p * Ip + col] = intel_convert_bfloat16_as_ushort(u * u);
    }
}

// =========================================================================
// NemotronH prompt-chunk routed experts, grouped by expert (XeBit4 weights, BF16 activations, XMX DPAS).
// The (token, expert) pairs are sorted by expert with qwen4_moe_bucket_slm_hist / _scatter (Tiles of <= 16 pairs of
// one expert, Perm[slot] = pair, InvPerm[pair] = slot), so each expert's weights are read once per 16 pairs instead
// of once per pair. Epilogues follow nh_moe_x4_up_relu2_prerot and qwen4_moe_x4_down_red_prerot (same scale,
// relu^2, BF16 rounding points and expert summation order); only the K-dot accumulation order differs (DPAS).
// Weight decode per 16-K group as qwen4_moe_x4_gu_silu_bf16_xmx_grp: (q + 16) - 24 = q - 8, times (u + 1).
// =========================================================================
#define NH_X4T_ROWS 16

// Shared body of the prompt-chunk expert tiles: one 16-pair tile x 64 columns per sub-group (4 blocks of 16).
// The 16 activation rows of a 64-wide K step are read once and feed all 4 column blocks, and the constant
// offset product A x (-24) runs once per K group and row half instead of once per column block. Per column
// block the DPAS and fma sequence is the one of the former 16-column kernels (offset product as the DPAS
// accumulator input, then the scale fma), so every output keeps its bits.
#define NH_PF_MOE_BODY(ROW_PTR, NOUT) \
    const int8 b_m24 = (int8)(0xC1C0C1C0); \
    float8 acc00 = (float8)(0.0f), acc01 = (float8)(0.0f), acc10 = (float8)(0.0f), acc11 = (float8)(0.0f); \
    float8 acc20 = (float8)(0.0f), acc21 = (float8)(0.0f), acc30 = (float8)(0.0f), acc31 = (float8)(0.0f); \
    const int v1 = nb + 16 < (NOUT), v2 = nb + 32 < (NOUT), v3 = nb + 48 < (NOUT); \
    for (int kb = 0; kb < k64; ++kb) { \
        uint w0[8], w1[8], w2[8], w3[8]; \
        uint u0, u1 = 0u, u2 = 0u, u3 = 0u; \
        intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, (NOUT) * 4, k8, (NOUT) * 4, (int2)(nb, kb * 8), w0); \
        u0 = q4_load_u4_safe(Ue, kb, (NOUT), nb, lane); \
        if (v1) { intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, (NOUT) * 4, k8, (NOUT) * 4, (int2)(nb + 16, kb * 8), w1); \
                  u1 = q4_load_u4_safe(Ue, kb, (NOUT), nb + 16, lane); } \
        if (v2) { intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, (NOUT) * 4, k8, (NOUT) * 4, (int2)(nb + 32, kb * 8), w2); \
                  u2 = q4_load_u4_safe(Ue, kb, (NOUT), nb + 32, lane); } \
        if (v3) { intel_sub_group_2d_block_read_32b_8r16x1c((global void*)We, (NOUT) * 4, k8, (NOUT) * 4, (int2)(nb + 48, kb * 8), w3); \
                  u3 = q4_load_u4_safe(Ue, kb, (NOUT), nb + 48, lane); } \
        ushort4 xa[NH_X4T_ROWS]; \
        _Pragma("unroll") \
        for (int r = 0; r < NH_X4T_ROWS; ++r) xa[r] = intel_sub_group_block_read_us4(ROW_PTR(r) + (kb << 6)); \
        _Pragma("unroll") \
        for (int g = 0; g < 4; ++g) { \
            short8 a0, a1; \
            a0.s0 = (short)xa[0][g];  a0.s1 = (short)xa[1][g];  a0.s2 = (short)xa[2][g];  a0.s3 = (short)xa[3][g]; \
            a0.s4 = (short)xa[4][g];  a0.s5 = (short)xa[5][g];  a0.s6 = (short)xa[6][g];  a0.s7 = (short)xa[7][g]; \
            a1.s0 = (short)xa[8][g];  a1.s1 = (short)xa[9][g];  a1.s2 = (short)xa[10][g]; a1.s3 = (short)xa[11][g]; \
            a1.s4 = (short)xa[12][g]; a1.s5 = (short)xa[13][g]; a1.s6 = (short)xa[14][g]; a1.s7 = (short)xa[15][g]; \
            const float8 m0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f)); \
            const float8 m1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f)); \
            NH_PF_MOE_BLK(w0, u0, acc00, acc01) \
            if (v1) { NH_PF_MOE_BLK(w1, u1, acc10, acc11) } \
            if (v2) { NH_PF_MOE_BLK(w2, u2, acc20, acc21) } \
            if (v3) { NH_PF_MOE_BLK(w3, u3, acc30, acc31) } \
        } \
    }
#define NH_PF_MOE_BLK(W_, U_, A0_, A1_) { \
    const int8 _b = q4m_unpack_k16_bf16_plus16(W_[2 * g], W_[2 * g + 1]); \
    const float8 _sc = (float8)((float)(((U_ >> (4 * g)) & 0xFu) + 1u)); \
    A0_ = fma(_sc, intel_sub_group_bf16_bf16_matrix_mad_k16(a0, _b, m0), A0_); \
    A1_ = fma(_sc, intel_sub_group_bf16_bf16_matrix_mad_k16(a1, _b, m1), A1_); \
}

// Up projection + relu^2 for one 16-pair tile x 64 columns per sub-group (4 sub-groups = 256 columns):
//   OutAct[slot][col] = bf16(max(dot(x_rot[token(slot)], W_e[:, col]) * D[e][col], 0)^2), col < I; columns
//   [I, Ip) are written as zero (the FWHT over Ip reads them).
// Grid: (ceil(Ip / 256), max_tiles, 1), Local: (64, 1, 1). K % 64 == 0, I % 16 == 0. 256-GRF build.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_pf_moe_x4_up_relu2_xmx_t64(
    global const ushort* X_rot,  // [M, K] BF16 (FWHT128-rotated)
    global const uint*   W,      // [E, K/8, I] uint32
    global const ushort* U,      // [E, K/64, I] uint16
    global const float*  D,      // [E, I] fp32
    global const int*    Tiles,  // [max_tiles, 3]: expert, first slot, pairs
    global const int*    NTiles, // [1]
    global const int*    Perm,   // [P] pair of each sorted slot
    global ushort*       OutAct, // [P, Ip] BF16, sorted slot order
    const int I, const int Ip, const int K, const int top_k, const int E
) {
    const int tile = (int)get_group_id(1);
    if (tile >= NTiles[0]) return;
    if (Tiles[3 * tile] < 0 || Tiles[3 * tile] >= E) return;  // invalid ids (bucket E): no row, the reduce adds 0
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nb   = (int)get_group_id(0) * 256 + sg * 64;
    const int e     = Tiles[3 * tile + 0];
    const int slot0 = Tiles[3 * tile + 1];
    const int cnt   = Tiles[3 * tile + 2];
    if (nb >= I) {  // pad columns [I, Ip) are zero so the FWHT over Ip sees no stale data
        for (int c = nb + lane; c < min(nb + 64, Ip); c += 16)
            for (int r = 0; r < cnt; ++r) OutAct[(long)(slot0 + r) * Ip + c] = 0;
        return;
    }
    const int k8 = K >> 3, k64 = K >> 6;
    global const uint*   We = W + (long)e * k8 * I;
    global const ushort* Ue = U + (long)e * k64 * I;
    // Row r of the tile: token Perm[slot0 + r] / top_k (rows past cnt repeat the last pair; never stored).
    global const ushort* xr[NH_X4T_ROWS];
    #pragma unroll
    for (int r = 0; r < NH_X4T_ROWS; ++r) xr[r] = X_rot + (long)(Perm[slot0 + min(r, cnt - 1)] / top_k) * K;
    #define NH_PF_UP_ROW(R) xr[R]
    NH_PF_MOE_BODY(NH_PF_UP_ROW, I)
    #undef NH_PF_UP_ROW
    #define NH_PF_UP_OUT(C, A0_, A1_) { \
        const int col = nb + 16 * (C) + lane; \
        if (col < I) { \
            const float dc = D[(long)e * I + col]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) { \
                if (r < cnt) { const float u = fmax(A0_[r] * dc, 0.0f); \
                    OutAct[(long)(slot0 + r) * Ip + col] = intel_convert_bfloat16_as_ushort(u * u); } \
                if (r + 8 < cnt) { const float u = fmax(A1_[r] * dc, 0.0f); \
                    OutAct[(long)(slot0 + r + 8) * Ip + col] = intel_convert_bfloat16_as_ushort(u * u); } \
            } \
        } else if (col < Ip) { \
            for (int r = 0; r < cnt; ++r) OutAct[(long)(slot0 + r) * Ip + col] = 0; \
        } \
    }
    NH_PF_UP_OUT(0, acc00, acc01) NH_PF_UP_OUT(1, acc10, acc11) NH_PF_UP_OUT(2, acc20, acc21) NH_PF_UP_OUT(3, acc30, acc31)
    #undef NH_PF_UP_OUT
}

// Down projection for one 16-pair tile x 64 columns per sub-group: Y[slot][col] = bf16(dot(act_rot[slot], W_e[:, col])
// * D[e][col]) (the per-expert value qwen4_moe_x4_down_red_prerot rounds before weighting).
// Grid: (ceil(N / 256), max_tiles, 1), Local: (64, 1, 1). K % 64 == 0, N % 16 == 0. 256-GRF build.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_pf_moe_x4_down_xmx_t64(
    global const ushort* Act_rot, // [P, K] BF16 rotated, sorted slot order
    global const uint*   W,       // [E, K/8, N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const int*    Tiles,   // [max_tiles, 3]
    global const int*    NTiles,  // [1]
    global ushort*       Y,       // [P, N] BF16, sorted slot order
    const int N, const int K, const int E
) {
    const int tile = (int)get_group_id(1);
    if (tile >= NTiles[0]) return;
    if (Tiles[3 * tile] < 0 || Tiles[3 * tile] >= E) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nb   = (int)get_group_id(0) * 256 + sg * 64;
    if (nb >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int slot0 = Tiles[3 * tile + 1];
    const int cnt   = Tiles[3 * tile + 2];
    const int k8 = K >> 3, k64 = K >> 6;
    global const uint*   We = W + (long)e * k8 * N;
    global const ushort* Ue = U + (long)e * k64 * N;
    #define NH_PF_DN_ROW(R) (Act_rot + (long)(slot0 + min((R), cnt - 1)) * K)
    NH_PF_MOE_BODY(NH_PF_DN_ROW, N)
    #undef NH_PF_DN_ROW
    #define NH_PF_DN_OUT(C, A0_, A1_) { \
        const int col = nb + 16 * (C) + lane; \
        if (col < N) { \
            const float dc = D[(long)e * N + col]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) { \
                if (r < cnt) Y[(long)(slot0 + r) * N + col] = intel_convert_bfloat16_as_ushort(fma(A0_[r], dc, 0.0f)); \
                if (r + 8 < cnt) Y[(long)(slot0 + r + 8) * N + col] = intel_convert_bfloat16_as_ushort(fma(A1_[r], dc, 0.0f)); \
            } \
        } \
    }
    NH_PF_DN_OUT(0, acc00, acc01) NH_PF_DN_OUT(1, acc10, acc11) NH_PF_DN_OUT(2, acc20, acc21) NH_PF_DN_OUT(3, acc30, acc31)
    #undef NH_PF_DN_OUT
}
#undef NH_PF_MOE_BLK
#undef NH_PF_MOE_BODY

// Weighted expert sum + shared expert, the epilogue of qwen4_moe_x4_down_red_prerot:
//   Out[m][col] = bf16((Y[inv(m,0)] * w0 + Y[inv(m,1)] * w1 + ...) + bf16(ShOut[m][col]) * ShGate[m]), experts in the
//   router's order k = 0..top_k-1, each product rounded to FP32 before the sum; an invalid expert id adds 0.
// Grid: (ceil(N / 256), M, 1), Local: (256, 1, 1)
kernel void nh_moe_reduce_sorted_bf16(
    global const ushort* Y,       // [P, N] BF16, sorted slot order
    global const int*    InvPerm, // [P] slot of each pair
    global const int*    Ids,     // [M, top_k] expert ids
    global const float*  Weights, // [M, top_k]
    global const ushort* ShOut,   // [M, N] BF16
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int top_k, const int E
) {
    #pragma OPENCL FP_CONTRACT OFF
    const int col = (int)get_global_id(0);
    const int m   = (int)get_group_id(1);
    if (col >= N) return;
    const int p0 = m * top_k;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int e = Ids[p0 + k];
        const float v = (e >= 0 && e < E)
            ? intel_convert_as_bfloat16_float(Y[(long)InvPerm[p0 + k] * N + col]) * Weights[p0 + k] : 0.0f;
        sum = (k == 0) ? v : sum + v;
    }
    const float sh = intel_convert_as_bfloat16_float(ShOut[(long)m * N + col]) * ShGate[m];
    Out[(long)m * N + col] = intel_convert_bfloat16_as_ushort(sum + sh);
}
#undef NH_X4T_ROWS

#if defined(XE_TARGET_DG2)
// =========================================================================
// DG2 / Xe-HPG SG8 NATIVE XeBit3 W3A8 MoE KERNELS
// =========================================================================
// IGC drops the Xe2 SG16 short8/float DPAS builtins on DG2 but emits real
// dpas.8x8 (8|M0) / dpas.8x1 (8|M0) for the Xe-HPG SG8 overloads:
//   int8 k32: A lane l, word m = A[row m, k=4l..4l+3]
//             B lane c, word w = B[k=4w..4w+3, column c]
//             C lane c, word m = sum_k A[row m, k] * B[k, column c]
//   bf16 k16: A lane l (int) = A[k=2l], A[k=2l+1]
//             B lane c (int8) = B[k=2w], B[k=2w+1]
//             C lane c (float) = sum_k A[k] * B[k, column c]
// The module still includes dg2_dpas.h for the other (Xe2-shaped) kernels;
// undefining the macro shims here lets these kernels call the native SG8
// overloads directly. Xe2 builds never see this section.

#undef intel_sub_group_bf16_bf16_matrix_mad_k16
#undef intel_sub_group_f16_f16_matrix_mad_k16
#undef intel_sub_group_i8_i8_matrix_mad_k32
#undef intel_sub_group_i8_u8_matrix_mad_k32

#define Q4_DG2_REQ_SG8 __attribute__((intel_reqd_sub_group_size(8)))

inline uint q4_dg2_ld_w(global const uint* W, const long base, const int row, const int N,
                        const int col, const int ok) {
    const int safe = ok ? col : (N - 1);
    const uint v = W[base + (long)row * N + safe];
    return ok ? v : 0u;
}

inline uint q4_dg2_ld_u(global const ushort* U, const long base, const int row, const int N,
                        const int col, const int ok) {
    const int safe = ok ? col : (N - 1);
    const uint v = (uint)U[base + (long)row * N + safe];
    return ok ? v : 0u;
}

inline int8 q4_dg2_load_a8(global const char* A, const int K, const int row0, const int nr,
                           const int kbyte) {
    int8 a;
    const int last = (nr > 0) ? (row0 + nr - 1) : row0;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r = row0 + m;
        const int safe = (r <= last) ? r : row0;
        a[m] = as_int(intel_sub_group_block_read(
            (global const uint*)(A + (long)safe * K + kbyte)));
    }
    return a;
}

// -------------------------------------------------------------------------
// W3A8 tile prefill kernels (gate_up / down): same kernel names as Xe2.
// Local = (128,1,1) = 16 SGs x 8 lanes; each SG owns NT=2 column groups of
// 8 = 16 columns, so one work-group covers 256 columns. The host launches
// max_tiles * ceil(N/256) work-groups on DG2 (ceil(N/128) on Xe2). Rows are
// processed in 8-row DPAS blocks; M=29-like tiles are usually <=8 rows.
// -------------------------------------------------------------------------
inline void q4_dg2_w3a8_tile_body(
    global const char*   Xi8,
    global const float*  Sx,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const int*    Perm,
    global const int*    Tiles,
    global const int*    NTiles,
    global ushort*       C,
    const int P, const int N, const int K, const int E
) {
    const int NS   = (N + 255) >> 8;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int colA_base = (wg - tile * NS) * 256 + sg * 16;
    if (colA_base >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int colA  = colA_base + lane;
    const int colB  = colA_base + 8 + lane;
    const int okA   = (colA < N);
    const int okB   = (colB < N);

    if (e >= E) {
        for (int m = 0; m < len; ++m) {
            const long dr = (Perm != 0) ? (long)Perm[start + m] : (long)(start + m);
            if (okA) C[dr * N + colA] = (ushort)0;
            if (okB) C[dr * N + colB] = (ushort)0;
        }
        return;
    }

    const int w_rows = (K >> 5) * 3;
    const int k64    = K >> 6;
    global const uint*   W_base = W + (long)e * w_rows * N;
    global const ushort* U_base = U + (long)e * k64 * N;
    global const float*  D_base = D + (long)e * N;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;
    const float dcA = (okA) ? D_base[colA] : 0.0f;
    const float dcB = (okB) ? D_base[colB] : 0.0f;
    const float bcA = (okA && B_base != 0) ? B_base[colA] : 0.0f;
    const float bcB = (okB && B_base != 0) ? B_base[colB] : 0.0f;

    const int n_rb = (len + 7) >> 3;
    for (int rb = 0; rb < n_rb; ++rb) {
        const int row0 = start + rb * 8;
        const int nr = min(8, len - rb * 8);
        int8 accA = (int8)(0);
        int8 accB = (int8)(0);
        for (int kb = 0; kb < k64; ++kb) {
            const int wb = kb * 6;
            const uint uA = q4_dg2_ld_u(U_base, 0, kb, N, colA, okA);
            const uint uB = q4_dg2_ld_u(U_base, 0, kb, N, colB, okB);
            const uint wA0 = q4_dg2_ld_w(W_base, 0, wb + 0, N, colA, okA);
            const uint wA1 = q4_dg2_ld_w(W_base, 0, wb + 1, N, colA, okA);
            const uint wA2 = q4_dg2_ld_w(W_base, 0, wb + 2, N, colA, okA);
            const uint wA3 = q4_dg2_ld_w(W_base, 0, wb + 3, N, colA, okA);
            const uint wA4 = q4_dg2_ld_w(W_base, 0, wb + 4, N, colA, okA);
            const uint wA5 = q4_dg2_ld_w(W_base, 0, wb + 5, N, colA, okA);
            const int8 bA0 = q4_unpack_x3_k32_s8_us(wA0, wA1, wA2,
                (ushort)((uA & 0xFu) + 1u), (ushort)(((uA >> 4) & 0xFu) + 1u));
            const int8 bA1 = q4_unpack_x3_k32_s8_us(wA3, wA4, wA5,
                (ushort)(((uA >> 8) & 0xFu) + 1u), (ushort)(((uA >> 12) & 0xFu) + 1u));
            const int8 a0 = q4_dg2_load_a8(Xi8, K, row0, nr, kb * 64);
            const int8 a1 = q4_dg2_load_a8(Xi8, K, row0, nr, kb * 64 + 32);
            accA = intel_sub_group_i8_i8_matrix_mad_k32(a0, bA0, accA);
            accA = intel_sub_group_i8_i8_matrix_mad_k32(a1, bA1, accA);
            if (okB) {
                const uint wB0 = q4_dg2_ld_w(W_base, 0, wb + 0, N, colB, 1);
                const uint wB1 = q4_dg2_ld_w(W_base, 0, wb + 1, N, colB, 1);
                const uint wB2 = q4_dg2_ld_w(W_base, 0, wb + 2, N, colB, 1);
                const uint wB3 = q4_dg2_ld_w(W_base, 0, wb + 3, N, colB, 1);
                const uint wB4 = q4_dg2_ld_w(W_base, 0, wb + 4, N, colB, 1);
                const uint wB5 = q4_dg2_ld_w(W_base, 0, wb + 5, N, colB, 1);
                const int8 bB0 = q4_unpack_x3_k32_s8_us(wB0, wB1, wB2,
                    (ushort)((uB & 0xFu) + 1u), (ushort)(((uB >> 4) & 0xFu) + 1u));
                const int8 bB1 = q4_unpack_x3_k32_s8_us(wB3, wB4, wB5,
                    (ushort)(((uB >> 8) & 0xFu) + 1u), (ushort)(((uB >> 12) & 0xFu) + 1u));
                accB = intel_sub_group_i8_i8_matrix_mad_k32(a0, bB0, accB);
                accB = intel_sub_group_i8_i8_matrix_mad_k32(a1, bB1, accB);
            }
        }
        int avA[8], avB[8];
        vstore8(accA, 0, avA);
        vstore8(accB, 0, avB);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nr) {
                const int m = row0 + r;
                const long dr = (Perm != 0) ? (long)Perm[m] : (long)m;
                const float sx = Sx[m];
                if (okA) C[dr * N + colA] = intel_convert_bfloat16_as_ushort(fma((float)avA[r], sx * dcA, bcA));
                if (okB) C[dr * N + colB] = intel_convert_bfloat16_as_ushort(fma((float)avB[r], sx * dcB, bcB));
            }
        }
    }
}

Q4_DG2_REQ_SG8
kernel void qwen4_moe_w3a8_dpas_tile64_bf16(
    global const char*   Xi8, global const float*  Sx,
    global const uint*   W,   global const ushort* U,
    global const float*  D,   global const float*  Bias,
    global const int*    Perm, global const int* Tiles, global const int* NTiles,
    global ushort*       C,
    const int P, const int N, const int K, const int E
) {
    q4_dg2_w3a8_tile_body(Xi8, Sx, W, U, D, Bias, Perm, Tiles, NTiles, C, P, N, K, E);
}

Q4_DG2_REQ_SG8
kernel void qwen4_moe_w3a8_dpas_tile128_bf16(
    global const char*   Xi8, global const float*  Sx,
    global const uint*   W,   global const ushort* U,
    global const float*  D,   global const float*  Bias,
    global const int*    Perm, global const int* Tiles, global const int* NTiles,
    global ushort*       C,
    const int P, const int N, const int K, const int E
) {
    q4_dg2_w3a8_tile_body(Xi8, Sx, W, U, D, Bias, Perm, Tiles, NTiles, C, P, N, K, E);
}

// -------------------------------------------------------------------------
// Opt-in r32 variant (T13 W3A8 tile weight reuse): same contract/output bits
// as qwen4_moe_w3a8_dpas_tile64/128_bf16, but each weight unpack is reused
// across up to four 8-row DPAS blocks (32 rows). The original kernel reloads
// and unpacks W/U for every 8-row block, so long-M tiles (len up to 128)
// unpack the same expert weights 16x; r32 does it 4x (<=4 row blocks/pass).
// Tiles with len <= 8 (small M) take the same single unpack pass.
// -------------------------------------------------------------------------
inline void q4_dg2_w3a8_tile_body_r32(
    global const char*   Xi8,
    global const float*  Sx,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const int*    Perm,
    global const int*    Tiles,
    global const int*    NTiles,
    global ushort*       C,
    const int P, const int N, const int K, const int E
) {
    const int NS   = (N + 255) >> 8;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int colA_base = (wg - tile * NS) * 256 + sg * 16;
    if (colA_base >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const int colA  = colA_base + lane;
    const int colB  = colA_base + 8 + lane;
    const int okA   = (colA < N);
    const int okB   = (colB < N);

    if (e >= E) {
        for (int m = 0; m < len; ++m) {
            const long dr = (Perm != 0) ? (long)Perm[start + m] : (long)(start + m);
            if (okA) C[dr * N + colA] = (ushort)0;
            if (okB) C[dr * N + colB] = (ushort)0;
        }
        return;
    }

    const int w_rows = (K >> 5) * 3;
    const int k64    = K >> 6;
    global const uint*   W_base = W + (long)e * w_rows * N;
    global const ushort* U_base = U + (long)e * k64 * N;
    global const float*  D_base = D + (long)e * N;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;
    const float dcA = (okA) ? D_base[colA] : 0.0f;
    const float dcB = (okB) ? D_base[colB] : 0.0f;
    const float bcA = (okA && B_base != 0) ? B_base[colA] : 0.0f;
    const float bcB = (okB && B_base != 0) ? B_base[colB] : 0.0f;

    for (int grp = 0; grp < len; grp += 32) {
        const int rows = min(32, len - grp);
        const int nrb  = (rows + 7) >> 3;
        int8 acA0 = (int8)(0), acA1 = (int8)(0), acA2 = (int8)(0), acA3 = (int8)(0);
        int8 acB0 = (int8)(0), acB1 = (int8)(0), acB2 = (int8)(0), acB3 = (int8)(0);
        for (int kb = 0; kb < k64; ++kb) {
            const int wb = kb * 6;
            const int row0 = start + grp;
            {
                const uint uA = q4_dg2_ld_u(U_base, 0, kb, N, colA, okA);
                const uint wA0 = q4_dg2_ld_w(W_base, 0, wb + 0, N, colA, okA);
                const uint wA1 = q4_dg2_ld_w(W_base, 0, wb + 1, N, colA, okA);
                const uint wA2 = q4_dg2_ld_w(W_base, 0, wb + 2, N, colA, okA);
                const uint wA3 = q4_dg2_ld_w(W_base, 0, wb + 3, N, colA, okA);
                const uint wA4 = q4_dg2_ld_w(W_base, 0, wb + 4, N, colA, okA);
                const uint wA5 = q4_dg2_ld_w(W_base, 0, wb + 5, N, colA, okA);
                const int8 bA0 = q4_unpack_x3_k32_s8_us(wA0, wA1, wA2,
                    (ushort)((uA & 0xFu) + 1u), (ushort)(((uA >> 4) & 0xFu) + 1u));
                const int8 bA1 = q4_unpack_x3_k32_s8_us(wA3, wA4, wA5,
                    (ushort)(((uA >> 8) & 0xFu) + 1u), (ushort)(((uA >> 12) & 0xFu) + 1u));
                #define Q4_DG2_R32_STEP_A(IDX, ROW0, NR) { \
                    const int8 _a0 = q4_dg2_load_a8(Xi8, K, (ROW0), (NR), kb * 64); \
                    const int8 _a1 = q4_dg2_load_a8(Xi8, K, (ROW0), (NR), kb * 64 + 32); \
                    acA##IDX = intel_sub_group_i8_i8_matrix_mad_k32(_a0, bA0, acA##IDX); \
                    acA##IDX = intel_sub_group_i8_i8_matrix_mad_k32(_a1, bA1, acA##IDX); \
                }
                Q4_DG2_R32_STEP_A(0, row0 + 0, min(8, rows))
                if (nrb > 1) Q4_DG2_R32_STEP_A(1, row0 + 8, min(8, rows - 8))
                if (nrb > 2) Q4_DG2_R32_STEP_A(2, row0 + 16, min(8, rows - 16))
                if (nrb > 3) Q4_DG2_R32_STEP_A(3, row0 + 24, min(8, rows - 24))
                #undef Q4_DG2_R32_STEP_A
            }
            if (okB) {
                const uint uB = q4_dg2_ld_u(U_base, 0, kb, N, colB, okB);
                const uint wB0 = q4_dg2_ld_w(W_base, 0, wb + 0, N, colB, 1);
                const uint wB1 = q4_dg2_ld_w(W_base, 0, wb + 1, N, colB, 1);
                const uint wB2 = q4_dg2_ld_w(W_base, 0, wb + 2, N, colB, 1);
                const uint wB3 = q4_dg2_ld_w(W_base, 0, wb + 3, N, colB, 1);
                const uint wB4 = q4_dg2_ld_w(W_base, 0, wb + 4, N, colB, 1);
                const uint wB5 = q4_dg2_ld_w(W_base, 0, wb + 5, N, colB, 1);
                const int8 bB0 = q4_unpack_x3_k32_s8_us(wB0, wB1, wB2,
                    (ushort)((uB & 0xFu) + 1u), (ushort)(((uB >> 4) & 0xFu) + 1u));
                const int8 bB1 = q4_unpack_x3_k32_s8_us(wB3, wB4, wB5,
                    (ushort)(((uB >> 8) & 0xFu) + 1u), (ushort)(((uB >> 12) & 0xFu) + 1u));
                #define Q4_DG2_R32_STEP_B(IDX, ROW0, NR) { \
                    const int8 _a0 = q4_dg2_load_a8(Xi8, K, (ROW0), (NR), kb * 64); \
                    const int8 _a1 = q4_dg2_load_a8(Xi8, K, (ROW0), (NR), kb * 64 + 32); \
                    acB##IDX = intel_sub_group_i8_i8_matrix_mad_k32(_a0, bB0, acB##IDX); \
                    acB##IDX = intel_sub_group_i8_i8_matrix_mad_k32(_a1, bB1, acB##IDX); \
                }
                Q4_DG2_R32_STEP_B(0, row0 + 0, min(8, rows))
                if (nrb > 1) Q4_DG2_R32_STEP_B(1, row0 + 8, min(8, rows - 8))
                if (nrb > 2) Q4_DG2_R32_STEP_B(2, row0 + 16, min(8, rows - 16))
                if (nrb > 3) Q4_DG2_R32_STEP_B(3, row0 + 24, min(8, rows - 24))
                #undef Q4_DG2_R32_STEP_B
            }
        }
        #define Q4_DG2_R32_STORE(IDX, ROW0, NR) { \
            int _avA[8], _avB[8]; \
            vstore8(acA##IDX, 0, _avA); \
            vstore8(acB##IDX, 0, _avB); \
            const int _row0 = (ROW0); \
            const int _nr = (NR); \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                if (_r < _nr) { \
                    const int _m = _row0 + _r; \
                    const long _dr = (Perm != 0) ? (long)Perm[_m] : (long)_m; \
                    const float _sx = Sx[_m]; \
                    if (okA) C[_dr * N + colA] = intel_convert_bfloat16_as_ushort(fma((float)_avA[_r], _sx * dcA, bcA)); \
                    if (okB) C[_dr * N + colB] = intel_convert_bfloat16_as_ushort(fma((float)_avB[_r], _sx * dcB, bcB)); \
                } \
            } \
        }
        const int row0s = start + grp;
        Q4_DG2_R32_STORE(0, row0s + 0, min(8, rows))
        if (nrb > 1) Q4_DG2_R32_STORE(1, row0s + 8, min(8, rows - 8))
        if (nrb > 2) Q4_DG2_R32_STORE(2, row0s + 16, min(8, rows - 16))
        if (nrb > 3) Q4_DG2_R32_STORE(3, row0s + 24, min(8, rows - 24))
        #undef Q4_DG2_R32_STORE
    }
}

Q4_DG2_REQ_SG8
kernel void qwen4_moe_w3a8_dpas_tile64_bf16_r32(
    global const char*   Xi8, global const float*  Sx,
    global const uint*   W,   global const ushort* U,
    global const float*  D,   global const float*  Bias,
    global const int*    Perm, global const int* Tiles, global const int* NTiles,
    global ushort*       C,
    const int P, const int N, const int K, const int E
) {
    q4_dg2_w3a8_tile_body_r32(Xi8, Sx, W, U, D, Bias, Perm, Tiles, NTiles, C, P, N, K, E);
}

Q4_DG2_REQ_SG8
kernel void qwen4_moe_w3a8_dpas_tile128_bf16_r32(
    global const char*   Xi8, global const float*  Sx,
    global const uint*   W,   global const ushort* U,
    global const float*  D,   global const float*  Bias,
    global const int*    Perm, global const int* Tiles, global const int* NTiles,
    global ushort*       C,
    const int P, const int N, const int K, const int E
) {
    q4_dg2_w3a8_tile_body_r32(Xi8, Sx, W, U, D, Bias, Perm, Tiles, NTiles, C, P, N, K, E);
}

inline void q4_dg2_w3a8_tile_body_r32_pk(
    global const char*   Xi8,
    global const float*  Sx,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const int*    Perm,
    global const int*    Tiles,
    global const int*    TileOff,
    global const int*    NTiles,
    global ushort*       C,
    const int P, const int N, const int K, const int E
) {
    const int NS   = (N + 255) >> 8;
    const int wg   = (int)get_group_id(0);
    const int tile = wg / NS;
    if (tile >= NTiles[0]) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int colA_base = (wg - tile * NS) * 256 + sg * 16;
    if (colA_base >= N) return;
    const int e     = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len   = Tiles[3 * tile + 2];
    const long tile_pk_base = (long)TileOff[tile] * (long)K;

    const int colA  = colA_base + lane;
    const int colB  = colA_base + 8 + lane;
    const int okA   = (colA < N);
    const int okB   = (colB < N);

    if (e >= E) {
        for (int m = 0; m < len; ++m) {
            const long dr = (Perm != 0) ? (long)Perm[start + m] : (long)(start + m);
            if (okA) C[dr * N + colA] = (ushort)0;
            if (okB) C[dr * N + colB] = (ushort)0;
        }
        return;
    }

    const int w_rows = (K >> 5) * 3;
    const int k64    = K >> 6;
    global const uint*   W_base = W + (long)e * w_rows * N;
    global const ushort* U_base = U + (long)e * k64 * N;
    global const float*  D_base = D + (long)e * N;
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * N) : Bias;
    const float dcA = (okA) ? D_base[colA] : 0.0f;
    const float dcB = (okB) ? D_base[colB] : 0.0f;
    const float bcA = (okA && B_base != 0) ? B_base[colA] : 0.0f;
    const float bcB = (okB && B_base != 0) ? B_base[colB] : 0.0f;

    for (int grp = 0; grp < len; grp += 32) {
        const int rows = min(32, len - grp);
        const int nrb  = (rows + 7) >> 3;
        int8 acA0 = (int8)(0), acA1 = (int8)(0), acA2 = (int8)(0), acA3 = (int8)(0);
        int8 acB0 = (int8)(0), acB1 = (int8)(0), acB2 = (int8)(0), acB3 = (int8)(0);
        for (int kb = 0; kb < k64; ++kb) {
            const int wb = kb * 6;
            const int row0 = start + grp;
            {
                const uint uA = q4_dg2_ld_u(U_base, 0, kb, N, colA, okA);
                const uint wA0 = q4_dg2_ld_w(W_base, 0, wb + 0, N, colA, okA);
                const uint wA1 = q4_dg2_ld_w(W_base, 0, wb + 1, N, colA, okA);
                const uint wA2 = q4_dg2_ld_w(W_base, 0, wb + 2, N, colA, okA);
                const uint wA3 = q4_dg2_ld_w(W_base, 0, wb + 3, N, colA, okA);
                const uint wA4 = q4_dg2_ld_w(W_base, 0, wb + 4, N, colA, okA);
                const uint wA5 = q4_dg2_ld_w(W_base, 0, wb + 5, N, colA, okA);
                const int8 bA0 = q4_unpack_x3_k32_s8_us(wA0, wA1, wA2,
                    (ushort)((uA & 0xFu) + 1u), (ushort)(((uA >> 4) & 0xFu) + 1u));
                const int8 bA1 = q4_unpack_x3_k32_s8_us(wA3, wA4, wA5,
                    (ushort)(((uA >> 8) & 0xFu) + 1u), (ushort)(((uA >> 12) & 0xFu) + 1u));
                #define Q4_DG2_R32_STEP_A(IDX, ROW0, NR) { \
                    const long _pk = tile_pk_base + (long)(grp / 8 + (IDX)) * 8 * K + (long)(kb * 2) * 256; \
                    const int8 _a0 = as_int8(intel_sub_group_block_read8((global const uint*)(Xi8 + _pk))); \
                    const int8 _a1 = as_int8(intel_sub_group_block_read8((global const uint*)(Xi8 + _pk + 256))); \
                    acA##IDX = intel_sub_group_i8_i8_matrix_mad_k32(_a0, bA0, acA##IDX); \
                    acA##IDX = intel_sub_group_i8_i8_matrix_mad_k32(_a1, bA1, acA##IDX); \
                }
                Q4_DG2_R32_STEP_A(0, row0 + 0, min(8, rows))
                if (nrb > 1) Q4_DG2_R32_STEP_A(1, row0 + 8, min(8, rows - 8))
                if (nrb > 2) Q4_DG2_R32_STEP_A(2, row0 + 16, min(8, rows - 16))
                if (nrb > 3) Q4_DG2_R32_STEP_A(3, row0 + 24, min(8, rows - 24))
                #undef Q4_DG2_R32_STEP_A
            }
            if (okB) {
                const uint uB = q4_dg2_ld_u(U_base, 0, kb, N, colB, okB);
                const uint wB0 = q4_dg2_ld_w(W_base, 0, wb + 0, N, colB, 1);
                const uint wB1 = q4_dg2_ld_w(W_base, 0, wb + 1, N, colB, 1);
                const uint wB2 = q4_dg2_ld_w(W_base, 0, wb + 2, N, colB, 1);
                const uint wB3 = q4_dg2_ld_w(W_base, 0, wb + 3, N, colB, 1);
                const uint wB4 = q4_dg2_ld_w(W_base, 0, wb + 4, N, colB, 1);
                const uint wB5 = q4_dg2_ld_w(W_base, 0, wb + 5, N, colB, 1);
                const int8 bB0 = q4_unpack_x3_k32_s8_us(wB0, wB1, wB2,
                    (ushort)((uB & 0xFu) + 1u), (ushort)(((uB >> 4) & 0xFu) + 1u));
                const int8 bB1 = q4_unpack_x3_k32_s8_us(wB3, wB4, wB5,
                    (ushort)(((uB >> 8) & 0xFu) + 1u), (ushort)(((uB >> 12) & 0xFu) + 1u));
                #define Q4_DG2_R32_STEP_B(IDX, ROW0, NR) { \
                    const long _pk = tile_pk_base + (long)(grp / 8 + (IDX)) * 8 * K + (long)(kb * 2) * 256; \
                    const int8 _a0 = as_int8(intel_sub_group_block_read8((global const uint*)(Xi8 + _pk))); \
                    const int8 _a1 = as_int8(intel_sub_group_block_read8((global const uint*)(Xi8 + _pk + 256))); \
                    acB##IDX = intel_sub_group_i8_i8_matrix_mad_k32(_a0, bB0, acB##IDX); \
                    acB##IDX = intel_sub_group_i8_i8_matrix_mad_k32(_a1, bB1, acB##IDX); \
                }
                Q4_DG2_R32_STEP_B(0, row0 + 0, min(8, rows))
                if (nrb > 1) Q4_DG2_R32_STEP_B(1, row0 + 8, min(8, rows - 8))
                if (nrb > 2) Q4_DG2_R32_STEP_B(2, row0 + 16, min(8, rows - 16))
                if (nrb > 3) Q4_DG2_R32_STEP_B(3, row0 + 24, min(8, rows - 24))
                #undef Q4_DG2_R32_STEP_B
            }
        }
        #define Q4_DG2_R32_STORE(IDX, ROW0, NR) { \
            int _avA[8], _avB[8]; \
            vstore8(acA##IDX, 0, _avA); \
            vstore8(acB##IDX, 0, _avB); \
            const int _row0 = (ROW0); \
            const int _nr = (NR); \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                if (_r < _nr) { \
                    const int _m = _row0 + _r; \
                    const long _dr = (Perm != 0) ? (long)Perm[_m] : (long)_m; \
                    const float _sx = Sx[_m]; \
                    if (okA) C[_dr * N + colA] = intel_convert_bfloat16_as_ushort(fma((float)_avA[_r], _sx * dcA, bcA)); \
                    if (okB) C[_dr * N + colB] = intel_convert_bfloat16_as_ushort(fma((float)_avB[_r], _sx * dcB, bcB)); \
                } \
            } \
        }
        const int row0s = start + grp;
        Q4_DG2_R32_STORE(0, row0s + 0, min(8, rows))
        if (nrb > 1) Q4_DG2_R32_STORE(1, row0s + 8, min(8, rows - 8))
        if (nrb > 2) Q4_DG2_R32_STORE(2, row0s + 16, min(8, rows - 16))
        if (nrb > 3) Q4_DG2_R32_STORE(3, row0s + 24, min(8, rows - 24))
        #undef Q4_DG2_R32_STORE
    }
}

Q4_DG2_REQ_SG8
kernel void qwen4_moe_w3a8_dpas_tile128_bf16_r32_pk(
    global const char*   Xi8, global const float*  Sx,
    global const uint*   W,   global const ushort* U,
    global const float*  D,   global const float*  Bias,
    global const int*    Perm, global const int* Tiles, global const int* TileOff,
    global const int*    NTiles,
    global ushort*       C,
    const int P, const int N, const int K, const int E
) {
    q4_dg2_w3a8_tile_body_r32_pk(Xi8, Sx, W, U, D, Bias, Perm, Tiles, TileOff, NTiles, C, P, N, K, E);
}

// -------------------------------------------------------------------------
// Fused XeBit3 gate_up + SiLU*up + FWHT-128 + INT8 actq8, SG8.
// Same kernel names/args/grid/local as Xe2. FWHT-128 runs in SG8 with
// 16 values/lane (offset = j*8 + lane), same bit-butterfly order 0..6 and
// 1/sqrt(128) scale as the SG16 kernel.
// -------------------------------------------------------------------------
inline void q4_dg2_fwht128_sg8(private float v[16], const int lane) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 4) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float a = v[j + q], b = v[j + q + 2];
            v[j + q] = a + b; v[j + q + 2] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 8) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float a = v[j + q], b = v[j + q + 4];
            v[j + q] = a + b; v[j + q + 4] = a - b;
        }
    }
    const float inv_s = 0.088388347648f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float a = v[q], b = v[q + 8];
        v[q]     = (a + b) * inv_s;
        v[q + 8] = (a - b) * inv_s;
    }
}

inline ushort q4_dg2_bf16_round(float x) {
    const uint bi = as_uint(x);
    return (ushort)((bi + 0x7FFFu + ((bi >> 16) & 1u)) >> 16);
}

#define Q4DG2_FGU_NIB(V, S) (ushort)((((V) >> (S)) & 0xFu) + 1u)

#define Q4DG2_FUSED_HALF_STORE(SLM, BASE, VRB) { \
    const int _base = (BASE); \
    _Pragma("unroll") \
    for (int _r = 0; _r < 4; ++_r) { \
        if (_r < nrb_half) { \
            int _gv[8], _uv[8]; \
            vstore8(pg[_r], 0, _gv); \
            vstore8(pu[_r], 0, _uv); \
            _Pragma("unroll") \
            for (int _q = 0; _q < 8; ++_q) { \
                const int _m = _r * 8 + _q; \
                if (_m < (VRB)) { \
                    const float _sx = Sx[row0 + _base + _m]; \
                    const ushort _gb = intel_convert_bfloat16_as_ushort(fma((float)_gv[_q], _sx * dg, bg)); \
                    const ushort _ub = intel_convert_bfloat16_as_ushort(fma((float)_uv[_q], _sx * du, bu)); \
                    const float _gvf = intel_convert_as_bfloat16_float(_gb); \
                    const float _uvf = intel_convert_as_bfloat16_float(_ub); \
                    const float _fv = (_gvf / (1.0f + exp(-_gvf))) * _uvf; \
                    (SLM)[_m][n_col] = q4_dg2_bf16_round(_fv); \
                } \
            } \
        } \
    } \
}

#define Q4DG2_FUSED_FWHT_LOAD(R, HB, V) \
    _Pragma("unroll") \
    for (int _j = 0; _j < 16; ++_j) { \
        const int _col = (HB) * 128 + _j * 8 + lane; \
        (V)[_j] = intel_convert_as_bfloat16_float(act_slm[(R)][_col]) * (float)(char)Signs[_col]; \
    }

#define DEFINE_Q4_DG2_FUSED(KNAME, IVAL) \
Q4_DG2_REQ_SG8 \
kernel void KNAME( \
    global const char*   Xi8, \
    global const float*  Sx, \
    global const uint*   W, \
    global const ushort* U, \
    global const float*  D, \
    global const float*  Bias, \
    global const char*   Signs, \
    global const int*    Tiles, \
    global const int*    NTiles, \
    global char*         OutXi8, \
    global float*        OutSx, \
    const int P, const int K, const int E \
) { \
    local ushort act_slm[32][(IVAL)] __attribute__((aligned(64))); \
    local float  slm_max[32][5]     __attribute__((aligned(64))); \
    const int wg    = (int)get_group_id(0); \
    const int tile  = wg >> 1; \
    if (tile >= NTiles[0]) return; \
    const int r_sub = wg & 1; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    const int r_off = r_sub * 64; \
    const int vr    = min(len - r_off, 64); \
    if (vr <= 0) return; \
    const int sg    = (int)get_sub_group_id();       /* 0..31 (Local=256) */ \
    const int lane  = (int)get_sub_group_local_id(); \
    const int lid   = sg * 8 + lane; \
    const int row0  = start + r_off; \
    const int NB    = (IVAL) / 128; \
    if (e >= E) { \
        for (int r = 0; r < vr; ++r) { \
            for (int k2 = lid; k2 < (IVAL); k2 += 256) \
                OutXi8[(long)(row0 + r) * (IVAL) + k2] = 0; \
            if (lid == 0) OutSx[row0 + r] = 1e-12f / 127.0f; \
        } \
        return; \
    } \
    const int nst    = 2 * (IVAL); \
    const int w_rows = (K >> 5) * 3; \
    const int k64    = K >> 6; \
    global const uint*   W_base = W + (long)e * w_rows * nst; \
    global const ushort* U_base = U + (long)e * k64 * nst; \
    global const float*  D_base = D + (long)e * nst; \
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * nst) : Bias; \
    const int npass = ((IVAL) + 255) / 256; \
    for (int hlf = ((vr > 32) ? 1 : 0); hlf >= 0; --hlf) { \
        const int base = hlf * 32; \
        const int vrb  = min(vr - base, 32); \
        const int nrb_half = (vrb + 7) >> 3; \
        for (int pass = 0; pass < npass; ++pass) { \
            const int n_g = pass * 256 + sg * 8; \
            const int n_col = n_g + lane; \
            const int active = (n_g + lane < (IVAL)); \
            int8 pg[4], pu[4]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 4; ++_r) { pg[_r] = (int8)(0); pu[_r] = (int8)(0); } \
            if (active) { \
                const int n_u = (IVAL) + n_g; \
                const int cg  = n_g + lane; \
                const int cu  = n_u + lane; \
                for (int kb = 0; kb < k64; ++kb) { \
                    const int wb = kb * 6; \
                    const uint ug = (uint)U_base[(long)kb * nst + cg]; \
                    const uint uu = (uint)U_base[(long)kb * nst + cu]; \
                    const uint wg0 = W_base[(long)(wb + 0) * nst + cg]; \
                    const uint wg1 = W_base[(long)(wb + 1) * nst + cg]; \
                    const uint wg2 = W_base[(long)(wb + 2) * nst + cg]; \
                    const uint wg3 = W_base[(long)(wb + 3) * nst + cg]; \
                    const uint wg4 = W_base[(long)(wb + 4) * nst + cg]; \
                    const uint wg5 = W_base[(long)(wb + 5) * nst + cg]; \
                    const uint wu0 = W_base[(long)(wb + 0) * nst + cu]; \
                    const uint wu1 = W_base[(long)(wb + 1) * nst + cu]; \
                    const uint wu2 = W_base[(long)(wb + 2) * nst + cu]; \
                    const uint wu3 = W_base[(long)(wb + 3) * nst + cu]; \
                    const uint wu4 = W_base[(long)(wb + 4) * nst + cu]; \
                    const uint wu5 = W_base[(long)(wb + 5) * nst + cu]; \
                    const int8 bg0 = q4_unpack_x3_k32_s8_us(wg0, wg1, wg2, Q4DG2_FGU_NIB(ug, 0), Q4DG2_FGU_NIB(ug, 4)); \
                    const int8 bg1 = q4_unpack_x3_k32_s8_us(wg3, wg4, wg5, Q4DG2_FGU_NIB(ug, 8), Q4DG2_FGU_NIB(ug, 12)); \
                    const int8 bu0 = q4_unpack_x3_k32_s8_us(wu0, wu1, wu2, Q4DG2_FGU_NIB(uu, 0), Q4DG2_FGU_NIB(uu, 4)); \
                    const int8 bu1 = q4_unpack_x3_k32_s8_us(wu3, wu4, wu5, Q4DG2_FGU_NIB(uu, 8), Q4DG2_FGU_NIB(uu, 12)); \
                    _Pragma("unroll") \
                    for (int r = 0; r < 4; ++r) { \
                        if (r < nrb_half) { \
                            const int r0 = row0 + base + r * 8; \
                            const int nr = min(8, vrb - r * 8); \
                            const int8 a0 = q4_dg2_load_a8(Xi8, K, r0, nr, kb * 64); \
                            const int8 a1 = q4_dg2_load_a8(Xi8, K, r0, nr, kb * 64 + 32); \
                            pg[r] = intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, pg[r]); \
                            pu[r] = intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, pu[r]); \
                            pg[r] = intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, pg[r]); \
                            pu[r] = intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, pu[r]); \
                        } \
                    } \
                } \
                const float dg = D_base[cg], du = D_base[cu]; \
                const float bg = (B_base != 0) ? B_base[cg] : 0.0f; \
                const float bu = (B_base != 0) ? B_base[cu] : 0.0f; \
                Q4DG2_FUSED_HALF_STORE(act_slm, base, vrb) \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int total = vrb * NB; \
        float v[16]; \
        for (int idx = sg; idx < total; idx += 32) { \
            const int r  = idx / NB; \
            const int hb = idx - r * NB; \
            Q4DG2_FUSED_FWHT_LOAD(r, hb, v) \
            q4_dg2_fwht128_sg8(v, lane); \
            float lm = 0.0f; \
            _Pragma("unroll") \
            for (int j = 0; j < 16; ++j) lm = fmax(lm, fabs(v[j])); \
            lm = sub_group_reduce_max(lm); \
            if (lane == 0) slm_max[r][hb] = lm; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        for (int idx = sg; idx < total; idx += 32) { \
            const int r  = idx / NB; \
            const int hb = idx - r * NB; \
            Q4DG2_FUSED_FWHT_LOAD(r, hb, v) \
            q4_dg2_fwht128_sg8(v, lane); \
            float amax = 1e-12f; \
            for (int b = 0; b < NB; ++b) amax = fmax(amax, slm_max[r][b]); \
            if (hb == 0 && lane == 0) OutSx[row0 + base + r] = amax / 127.0f; \
            const float inv = 127.0f / amax; \
            uchar o0[8], o1[8]; \
            _Pragma("unroll") \
            for (int j = 0; j < 8; ++j) { \
                o0[j] = (uchar)(char)(int)rint(clamp(v[j] * inv, -127.0f, 127.0f)); \
                o1[j] = (uchar)(char)(int)rint(clamp(v[j + 8] * inv, -127.0f, 127.0f)); \
            } \
            global uchar* dst = (global uchar*)OutXi8 + (long)(row0 + base + r) * (IVAL) + hb * 128; \
            intel_sub_group_block_write_uc8(dst, vload8(0, o0)); \
            intel_sub_group_block_write_uc8(dst + 64, vload8(0, o1)); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

DEFINE_Q4_DG2_FUSED(qwen4_moe_w3a8_gu_silu_had128_actq8_i512, 512)
DEFINE_Q4_DG2_FUSED(qwen4_moe_w3a8_gu_silu_had128_actq8_i640, 640)

#define DEFINE_Q4_DG2_FUSED_PK(KNAME, IVAL) \
Q4_DG2_REQ_SG8 \
kernel void KNAME( \
    global const char*   Xi8, \
    global const float*  Sx, \
    global const uint*   W, \
    global const ushort* U, \
    global const float*  D, \
    global const float*  Bias, \
    global const char*   Signs, \
    global const int*    Tiles, \
    global const int*    TileOff, \
    global const int*    NTiles, \
    global char*         OutXi8, \
    global float*        OutSx, \
    const int P, const int K, const int E \
) { \
    local ushort act_slm[32][(IVAL)] __attribute__((aligned(64))); \
    local uchar  out_slm[32][(IVAL)] __attribute__((aligned(64))); \
    local float  slm_max[32][5]     __attribute__((aligned(64))); \
    const int wg    = (int)get_group_id(0); \
    const int tile  = wg >> 1; \
    if (tile >= NTiles[0]) return; \
    const int r_sub = wg & 1; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    const int r_off = r_sub * 64; \
    const int vr    = min(len - r_off, 64); \
    if (vr <= 0) return; \
    const int sg    = (int)get_sub_group_id();       /* 0..31 (Local=256) */ \
    const int lane  = (int)get_sub_group_local_id(); \
    const int lid   = sg * 8 + lane; \
    const int row0  = start + r_off; \
    const int NB    = (IVAL) / 128; \
    const long tile_pk_base = (long)TileOff[tile] * (long)K; \
    if (e >= E) { \
        const int rb0e = r_sub * 8; \
        const int nrbe = (vr + 7) >> 3; \
        global uint* out_e = (global uint*)OutXi8; \
        for (int w = lid; w < nrbe * 1024; w += 256) { \
            const int rr = w >> 10; \
            out_e[(long)(TileOff[tile] + (rb0e + rr) * 8) * ((IVAL) / 4) + (w & 1023)] = 0u; \
        } \
        for (int r = lid; r < vr; r += 256) OutSx[row0 + r] = 1e-12f / 127.0f; \
        return; \
    } \
    const int nst    = 2 * (IVAL); \
    const int w_rows = (K >> 5) * 3; \
    const int k64    = K >> 6; \
    global const uint*   W_base = W + (long)e * w_rows * nst; \
    global const ushort* U_base = U + (long)e * k64 * nst; \
    global const float*  D_base = D + (long)e * nst; \
    global const float*  B_base = (Bias != 0) ? (Bias + (long)e * nst) : Bias; \
    const int npass = ((IVAL) + 255) / 256; \
    for (int hlf = ((vr > 32) ? 1 : 0); hlf >= 0; --hlf) { \
        const int base = hlf * 32; \
        const int vrb  = min(vr - base, 32); \
        const int nrb_half = (vrb + 7) >> 3; \
        for (int pass = 0; pass < npass; ++pass) { \
            const int n_g = pass * 256 + sg * 8; \
            const int n_col = n_g + lane; \
            const int active = (n_g + lane < (IVAL)); \
            int8 pg[4], pu[4]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 4; ++_r) { pg[_r] = (int8)(0); pu[_r] = (int8)(0); } \
            if (active) { \
                const int n_u = (IVAL) + n_g; \
                const int cg  = n_g + lane; \
                const int cu  = n_u + lane; \
                for (int kb = 0; kb < k64; ++kb) { \
                    const int wb = kb * 6; \
                    const uint ug = (uint)U_base[(long)kb * nst + cg]; \
                    const uint uu = (uint)U_base[(long)kb * nst + cu]; \
                    const uint wg0 = W_base[(long)(wb + 0) * nst + cg]; \
                    const uint wg1 = W_base[(long)(wb + 1) * nst + cg]; \
                    const uint wg2 = W_base[(long)(wb + 2) * nst + cg]; \
                    const uint wg3 = W_base[(long)(wb + 3) * nst + cg]; \
                    const uint wg4 = W_base[(long)(wb + 4) * nst + cg]; \
                    const uint wg5 = W_base[(long)(wb + 5) * nst + cg]; \
                    const uint wu0 = W_base[(long)(wb + 0) * nst + cu]; \
                    const uint wu1 = W_base[(long)(wb + 1) * nst + cu]; \
                    const uint wu2 = W_base[(long)(wb + 2) * nst + cu]; \
                    const uint wu3 = W_base[(long)(wb + 3) * nst + cu]; \
                    const uint wu4 = W_base[(long)(wb + 4) * nst + cu]; \
                    const uint wu5 = W_base[(long)(wb + 5) * nst + cu]; \
                    const int8 bg0 = q4_unpack_x3_k32_s8_us(wg0, wg1, wg2, Q4DG2_FGU_NIB(ug, 0), Q4DG2_FGU_NIB(ug, 4)); \
                    const int8 bg1 = q4_unpack_x3_k32_s8_us(wg3, wg4, wg5, Q4DG2_FGU_NIB(ug, 8), Q4DG2_FGU_NIB(ug, 12)); \
                    const int8 bu0 = q4_unpack_x3_k32_s8_us(wu0, wu1, wu2, Q4DG2_FGU_NIB(uu, 0), Q4DG2_FGU_NIB(uu, 4)); \
                    const int8 bu1 = q4_unpack_x3_k32_s8_us(wu3, wu4, wu5, Q4DG2_FGU_NIB(uu, 8), Q4DG2_FGU_NIB(uu, 12)); \
                    _Pragma("unroll") \
                    for (int r = 0; r < 4; ++r) { \
                        if (r < nrb_half) { \
                            const int rb_pk = r_sub * 8 + (base >> 3) + r; \
                            const long pk_o = tile_pk_base + (long)rb_pk * 8 * K + (long)(kb * 2) * 256; \
                            const int8 a0 = as_int8(intel_sub_group_block_read8( \
                                (global const uint*)(Xi8 + pk_o))); \
                            const int8 a1 = as_int8(intel_sub_group_block_read8( \
                                (global const uint*)(Xi8 + pk_o + 256))); \
                            pg[r] = intel_sub_group_i8_i8_matrix_mad_k32(a0, bg0, pg[r]); \
                            pu[r] = intel_sub_group_i8_i8_matrix_mad_k32(a0, bu0, pu[r]); \
                            pg[r] = intel_sub_group_i8_i8_matrix_mad_k32(a1, bg1, pg[r]); \
                            pu[r] = intel_sub_group_i8_i8_matrix_mad_k32(a1, bu1, pu[r]); \
                        } \
                    } \
                } \
                const float dg = D_base[cg], du = D_base[cu]; \
                const float bg = (B_base != 0) ? B_base[cg] : 0.0f; \
                const float bu = (B_base != 0) ? B_base[cu] : 0.0f; \
                Q4DG2_FUSED_HALF_STORE(act_slm, base, vrb) \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int total = vrb * NB; \
        float v[16]; \
        for (int idx = sg; idx < total; idx += 32) { \
            const int r  = idx / NB; \
            const int hb = idx - r * NB; \
            Q4DG2_FUSED_FWHT_LOAD(r, hb, v) \
            q4_dg2_fwht128_sg8(v, lane); \
            float lm = 0.0f; \
            _Pragma("unroll") \
            for (int j = 0; j < 16; ++j) lm = fmax(lm, fabs(v[j])); \
            lm = sub_group_reduce_max(lm); \
            if (lane == 0) slm_max[r][hb] = lm; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        for (int idx = sg; idx < total; idx += 32) { \
            const int r  = idx / NB; \
            const int hb = idx - r * NB; \
            Q4DG2_FUSED_FWHT_LOAD(r, hb, v) \
            q4_dg2_fwht128_sg8(v, lane); \
            float amax = 1e-12f; \
            for (int b = 0; b < NB; ++b) amax = fmax(amax, slm_max[r][b]); \
            if (hb == 0 && lane == 0) OutSx[row0 + base + r] = amax / 127.0f; \
            const float inv = 127.0f / amax; \
            uchar o0[8], o1[8]; \
            _Pragma("unroll") \
            for (int j = 0; j < 8; ++j) { \
                o0[j] = (uchar)(char)(int)rint(clamp(v[j] * inv, -127.0f, 127.0f)); \
                o1[j] = (uchar)(char)(int)rint(clamp(v[j + 8] * inv, -127.0f, 127.0f)); \
            } \
            uchar* dst = &out_slm[r][hb * 128]; \
            _Pragma("unroll") \
            for (int j = 0; j < 8; ++j) { \
                dst[j * 8 + lane] = o0[j]; \
                dst[64 + j * 8 + lane] = o1[j]; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int rb0g = r_sub * 8 + (base >> 3); \
        const int nrbn = (vrb + 7) >> 3; \
        global uint* out_pk = (global uint*)OutXi8 + \
            (long)(TileOff[tile] + rb0g * 8) * ((IVAL) / 4); \
        local const uint* out_u = (local const uint*)out_slm; \
        for (int w = lid; w < nrbn * 1024; w += 256) { \
            const int rr = w >> 10; \
            const int p = w & 1023; \
            const int k32 = p >> 6; \
            const int rem = p & 63; \
            const int m = rem >> 3; \
            const int l = rem & 7; \
            const int rl = rr * 8 + m; \
            uint v = 0u; \
            if (rl < vrb) v = out_u[(long)rl * ((IVAL) / 4) + k32 * 8 + l]; \
            out_pk[(long)rr * 8 * ((IVAL) / 4) + p] = v; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}


// Packed DPAS-A variant of the I=512 fused gate_up kernel for layer-major
// resident prefill.  Input A is packed per tile into block_read8 DPAS layout
// by qwen4_moe_pack_a8_tiles_pk; output actq8 bytes are written directly in
// the packed DPAS-A layout consumed by the down kernel (skipping packd).
// Same arithmetic/accumulation order and epilogue as the row-major kernel
// (bit-exact).
DEFINE_Q4_DG2_FUSED_PK(qwen4_moe_w3a8_gu_silu_had128_actq8_i512_pk, 512)
#undef DEFINE_Q4_DG2_FUSED_PK

// Pack row-major A rows referenced by Tiles into per-tile DPAS A blocks:
// Packed[(TileOff[t] + rb*8)*K + k32*256 + (m*8+l)*4] = A[(start+rb*8+m)*K + k32*32 + 4*l].
// Grid: (ntiles, 16, 1), Local: (256,1,1).  Rows past tile len are zero.
Q4_DG2_REQ_SG8
kernel void qwen4_moe_pack_a8_tiles_pk(
    global const char* restrict A,
    global const int*  restrict Tiles,
    global const int*  restrict TileOff,
    global char*       restrict Packed,
    const int K,
    const int ntiles,
    const int E
) {
    const int tile = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    if (tile >= ntiles) return;
    const int e = Tiles[3 * tile + 0];
    const int start = Tiles[3 * tile + 1];
    const int len = Tiles[3 * tile + 2];
    if (e < 0 || e >= E) return;
    const int nrb = (len + 7) >> 3;
    if ((K & 15) != 0 || K > 2048) return;
    const int nw = 2 * K;          // uint words in 8 rows x K bytes
    const int rpb = (K <= 512) ? 4 : 1;
    const int rb0 = (int)get_group_id(1) * rpb;
    if (rb0 >= nrb) return;
    const int nhere = min(rpb, nrb - rb0);
    const int kw = K >> 2;         // uint words per row
    const int qw = K >> 4;         // uint4 per row
    const int nq4 = nw >> 2;       // total uint4
    // Stage up to rpb rowblocks in SLM (<=16 KiB): rpb*nw == 4096 uint max.
    local uint sm[4096] __attribute__((aligned(64)));
    for (int rr = 0; rr < nhere; ++rr) {
        const int rb = rb0 + rr;
        global const char* abase = A + (long)(start + rb * 8) * K;
        local uint* slice = sm + rr * nw;
        for (int q = lid; q < nq4; q += 256) {
            const int m = q / qw;
            const int w4 = q - m * qw;
            uint4 v = (uint4)(0u, 0u, 0u, 0u);
            if (rb * 8 + m < len) v = *((global const uint4*)(abase + (long)m * K) + w4);
            *((local uint4*)(slice + m * kw) + w4) = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int rr = 0; rr < nhere; ++rr) {
        const int rb = rb0 + rr;
        local const uint* slice = sm + rr * nw;
        const long out_base = (long)TileOff[tile] * K + (long)rb * 8 * K;
        global uint* pout = (global uint*)(Packed + out_base);
        for (int q = lid; q < nq4; q += 256) {
            const int w0 = q * 4;
            const int k32 = w0 >> 6;
            const int rem = w0 & 63;
            const int m = rem >> 3;
            const int lane = rem & 7;
            const uint4 v = *((local const uint4*)(slice + m * kw + k32 * 8 + lane));
            *((global uint4*)(pout + w0)) = v;
        }
    }
}
#undef DEFINE_Q4_DG2_FUSED
#undef Q4DG2_FUSED_FWHT_LOAD
#undef Q4DG2_FUSED_HALF_STORE

// -------------------------------------------------------------------------
// Fast XeBit3 decode/verify kernels (bf16 SG8 native dpas.8x1).
// Same kernel names, args, grid and local sizes as Xe2:
//   gu:   Grid ceil(I/16) x P, Local 128 = 16 SGs (4 K-split x 2 up x 2 col half)
//   down: Grid ceil(N/16) x M, Local 256 = 32 SGs (2 K-split x 8 experts x 2 col half)
// -------------------------------------------------------------------------
inline float q4_dg2_mad_bf16_int(int a, int8 b, float c) {
    return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
}

Q4_DG2_REQ_SG8
kernel void qwen4_moe_x3_gu_silu_prerot_fast(
    global const ushort* X_rot,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const int*    Ids,
    global ushort*       OutAct,
    const int I, const int K, const int E, const int in_div
) {
    local float slm_part[4][2][16];
    const int n0   = (int)get_group_id(0) * 16;
    const int p    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..7
    const int ks    = sg & 3;
    const int is_up = (sg >> 2) & 1;
    const int ch    = (sg >> 3) & 1;
    const int col_g = n0 + ch * 8 + lane;
    const int col_u = I + col_g;
    const int N2    = 2 * I;
    const int e     = Ids[p];

    if (e < 0 || e >= E) {
        if (sg == 0) {
            if (n0 + lane < I) OutAct[(long)p * I + n0 + lane] = (ushort)0;
            if (n0 + 8 + lane < I) OutAct[(long)p * I + n0 + 8 + lane] = (ushort)0;
        }
        return;
    }

    const int in_row = p / in_div;
    const int cw     = (is_up ? I : 0) + n0 + ch * 8 + lane;
    const int total_rows = (K >> 5) * 3;
    const int k64        = K >> 6;
    const int n_blk      = K >> 7;
    global const ushort* xr = X_rot + (long)in_row * K;
    global const uint*   We = W + (long)e * total_rows * N2;
    global const ushort* Ue = U + (long)e * k64 * N2;
    const int8 b_m12        = (int8)(0xC140C140);

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        const int wk0 = blk * 12;
        const int uk0 = blk * 2;
        const uint u0 = (uint)Ue[(long)uk0 * N2 + cw];
        const uint u1 = (uint)Ue[(long)(uk0 + 1) * N2 + cw];
        uint w[12];
        #pragma unroll
        for (int r = 0; r < 12; ++r) w[r] = We[(long)(wk0 + r) * N2 + cw];
        const global uint* xp = (const global uint*)(xr + (blk << 7));
        #pragma unroll
        for (int b32 = 0; b32 < 4; ++b32) {
            const uint u4   = (b32 < 2) ? u0 : u1;
            const int  sh0  = (b32 & 1) * 8;
            const float sc0 = (float)(((u4 >>  sh0)      & 0xFu) + 1u);
            const float sc1 = (float)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
            const uint hi_b = w[b32 * 3 + 2];
            const int g0    = b32 * 2;
            const int a0    = as_int(xp[g0 * 8 + lane]);
            const int a1    = as_int(xp[(g0 + 1) * 8 + lane]);
            float d0 = q4_dg2_mad_bf16_int(a0, b_m12, 0.0f);
            d0 = q4_dg2_mad_bf16_int(a0, q4m_unpack_x3_p8_bsel_lo(w[b32 * 3 + 0], hi_b), d0);
            acc = fma(sc0, d0, acc);
            float d1 = q4_dg2_mad_bf16_int(a1, b_m12, 0.0f);
            d1 = q4_dg2_mad_bf16_int(a1, q4m_unpack_x3_p8_bsel_hi(w[b32 * 3 + 1], hi_b), d1);
            acc = fma(sc1, d1, acc);
        }
    }

    slm_part[ks][is_up][ch * 8 + lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (is_up == 0 && ks < 2) {
        const int li = ks * 8 + lane; // this reduction SG owns columns ks*8..ks*8+7 of the 16-col tile
        const int cg = n0 + li;
        if (cg < I) {
            const float tg = slm_part[0][0][li] + slm_part[1][0][li] + slm_part[2][0][li] + slm_part[3][0][li];
            const float tu = slm_part[0][1][li] + slm_part[1][1][li] + slm_part[2][1][li] + slm_part[3][1][li];
            global const float* De = D + (long)e * N2;
            global const float* Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
            const float bg = (Be != 0) ? Be[cg] : 0.0f;
            const float bu = (Be != 0) ? Be[I + cg] : 0.0f;
            const float g_val = fma(tg, De[cg], bg);
            const float u_val = fma(tu, De[I + cg], bu);
            const float act   = (g_val / (1.0f + native_exp(-g_val))) * u_val;
            OutAct[(long)p * I + cg] = intel_convert_bfloat16_as_ushort(act);
        }
    }
}

Q4_DG2_REQ_SG8
kernel void qwen4_moe_x3_down_red_prerot_fast(
    global const ushort* Act_rot,
    global const uint*   W,
    global const ushort* U,
    global const float*  D,
    global const float*  Bias,
    global const int*    Ids,
    global const float*  Weights,
    global const ushort* ShOut,
    global const float*  ShGate,
    global ushort*       Out,
    const int N, const int K, const int E
) {
    local float slm_part[2][8][16];
    const int n0   = (int)get_group_id(0) * 16;
    const int m    = (int)get_group_id(1);
    const int sg   = (int)get_sub_group_id();       // 0..31
    const int lane = (int)get_sub_group_local_id(); // 0..7
    const int ch   = sg & 1;
    const int ek   = (sg >> 1) & 7;
    const int ks   = (sg >> 4) & 1;
    const int col_local = ch * 8 + lane;
    const int col  = n0 + col_local;
    const int p    = m * 8 + ek;
    const int e    = Ids[p];

    float acc = 0.0f;
    if (e >= 0 && e < E && n0 < N) {
        const int total_rows = (K >> 5) * 3;
        const int k64        = K >> 6;
        const int n_blk      = K >> 7;
        global const ushort* xr = Act_rot + (long)p * K;
        global const uint*   We = W + (long)e * total_rows * N;
        global const ushort* Ue = U + (long)e * k64 * N;
        const int n_half    = (n_blk + 1) >> 1;
        const int blk_start = ks * n_half;
        const int blk_end   = (ks == 0) ? n_half : n_blk;
        const int8 b_m12    = (int8)(0xC140C140);
        __attribute__((opencl_unroll_hint(1)))
        for (int blk = blk_start; blk < blk_end; ++blk) {
            const int wk0 = blk * 12;
            const int uk0 = blk * 2;
            uint w[12];
            #pragma unroll
            for (int r = 0; r < 12; ++r) w[r] = We[(long)(wk0 + r) * N + col];
            const uint u0 = (uint)Ue[(long)uk0 * N + col];
            const uint u1 = (uint)Ue[(long)(uk0 + 1) * N + col];
            const global uint* xp = (const global uint*)(xr + (blk << 7));
            #pragma unroll
            for (int b32 = 0; b32 < 4; ++b32) {
                const uint u4   = (b32 < 2) ? u0 : u1;
                const int  sh0  = (b32 & 1) * 8;
                const float sc0 = (float)(((u4 >>  sh0)      & 0xFu) + 1u);
                const float sc1 = (float)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
                const uint hi_b = w[b32 * 3 + 2];
                const int g0    = b32 * 2;
                const int a0    = as_int(xp[g0 * 8 + lane]);
                const int a1    = as_int(xp[(g0 + 1) * 8 + lane]);
                float d0 = q4_dg2_mad_bf16_int(a0, b_m12, 0.0f);
                d0 = q4_dg2_mad_bf16_int(a0, q4m_unpack_x3_p8_bsel_lo(w[b32 * 3 + 0], hi_b), d0);
                acc = fma(sc0, d0, acc);
                float d1 = q4_dg2_mad_bf16_int(a1, b_m12, 0.0f);
                d1 = q4_dg2_mad_bf16_int(a1, q4m_unpack_x3_p8_bsel_hi(w[b32 * 3 + 1], hi_b), d1);
                acc = fma(sc1, d1, acc);
            }
        }
    }
    slm_part[ks][ek][col_local] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ks == 0) {
        float val = 0.0f;
        if (e >= 0 && e < E && col < N) {
            const float tot = slm_part[0][ek][col_local] + slm_part[1][ek][col_local];
            const float b = (Bias != 0) ? Bias[(long)e * N + col] : 0.0f;
            const float out_e = intel_convert_as_bfloat16_float(
                intel_convert_bfloat16_as_ushort(fma(tot, D[(long)e * N + col], b)));
            val = out_e * Weights[p];
        }
        slm_part[0][ek][col_local] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ek == 0 && ks == 0) {
        if (col < N) {
            const float sum = slm_part[0][0][col_local] + slm_part[0][1][col_local] + slm_part[0][2][col_local] + slm_part[0][3][col_local]
                            + slm_part[0][4][col_local] + slm_part[0][5][col_local] + slm_part[0][6][col_local] + slm_part[0][7][col_local];
            const float sh = intel_convert_as_bfloat16_float(ShOut[(long)m * N + col]) * ShGate[m];
            Out[(long)m * N + col] = intel_convert_bfloat16_as_ushort(sum + sh);
        }
    }
}

// -------------------------------------------------------------------------
// Grouped M=2..8 XeBit3 routed-MoE verify on DG2 (SG8 native dpas.8x8).
//
// Host grouping/group-table layout and kernel names follow
// SergiioB/xe-serve#145 (Apache-2.0); the bodies below are DG2-only SG8
// rewrites (no SG16 short/short8 DPAS, no 2D block I/O). The per-expert
// accumulation order and epilogue reduction match qwen4_moe_x3_*_prerot_fast
// so M=1 serial rows and M=2..8 grouped verify rows are bit-identical.
// T2c arcint row-set (int8 activation quantization + route tiles) was evaluated
// as an alternative and is not used for M<=8: it changes the arithmetic order
// and adds activation quant/pack/route buffers, which breaks bitwise
// M-invariance with the M=1 bf16 DPAS decode path.
// -------------------------------------------------------------------------
Q4_DG2_REQ_SG8
kernel void qwen4_moe_x3_gu_silu_bf16_xmx_grp_routed(
    global const ushort* X_rot,   // [M, K] BF16, FWHT128-rotated
    global const uint*   W,       // [E, 3*(K/32), 2*I] uint32
    global const ushort* U,       // [E, K/64, 2*I] uint16
    global const float*  D,       // [E, 2*I] fp32
    global const float*  Bias,    // [E, 2*I] fp32 or 0
    global const int*    Grp,     // [3 * 64] from qwen4_moe_group_m8
    global ushort*       OutAct,  // [P, I] BF16
    const int I, const int K, const int M
) {
    local float slm_part[4][2][16][8]; // [ks][is_up][col_local][token] = 4 KiB
    const int n0    = (int)get_group_id(0) * 16;
    const int u     = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();       // 0..15
    const int lane  = (int)get_sub_group_local_id(); // 0..7
    const int ks    = sg & 3;
    const int is_up = (sg >> 2) & 1;
    const int ch    = (sg >> 3) & 1;
    const int col_local = ch * 8 + lane;
    const int col_g = n0 + col_local;
    const int N2    = 2 * I;

    const int e = Grp[u];
    if (e < 0) return;
    const uint mask = (uint)Grp[64 + u];
    const uint slot = (uint)Grp[128 + u];

    const int cw         = (is_up ? I : 0) + n0 + col_local;
    const int total_rows = (K >> 5) * 3;
    const int k64        = K >> 6;
    const int n_blk      = K >> 7;
    global const uint*   We = W + (long)e * total_rows * N2;
    global const ushort* Ue = U + (long)e * k64 * N2;
    const int8 b_m12        = (int8)(0xC140C140);

    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int blk = ks; blk < n_blk; blk += 4) {
        const int wk0 = blk * 12;
        const int uk0 = blk * 2;
        const uint u0 = (uint)Ue[(long)uk0 * N2 + cw];
        const uint u1 = (uint)Ue[(long)(uk0 + 1) * N2 + cw];
        uint w[12];
        #pragma unroll
        for (int r = 0; r < 12; ++r) w[r] = We[(long)(wk0 + r) * N2 + cw];
        #pragma unroll
        for (int b32 = 0; b32 < 4; ++b32) {
            const uint u4   = (b32 < 2) ? u0 : u1;
            const int  sh0  = (b32 & 1) * 8;
            const float sc0 = (float)(((u4 >>  sh0)      & 0xFu) + 1u);
            const float sc1 = (float)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
            const uint hi_b = w[b32 * 3 + 2];
            const int g0    = b32 * 2;
            const int kbase = (blk << 7) + g0 * 16 + 2 * lane;
            int8 a0, a1;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int r = (t < M) ? t : 0;
                const global uint* xp = (const global uint*)(X_rot + (long)r * K + kbase);
                a0[t] = as_int(xp[0]);
                a1[t] = as_int(xp[8]); // +16 bf16 elements = +8 uint32
            }
            float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m12, (float8)(0.0f));
            d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4m_unpack_x3_p8_bsel_lo(w[b32 * 3 + 0], hi_b), d0);
            acc = fma((float8)sc0, d0, acc);
            float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m12, (float8)(0.0f));
            d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4m_unpack_x3_p8_bsel_hi(w[b32 * 3 + 1], hi_b), d1);
            acc = fma((float8)sc1, d1, acc);
        }
    }

    #pragma unroll
    for (int t = 0; t < 8; ++t) slm_part[ks][is_up][col_local][t] = acc[t];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int t     = sg >> 1;   // 0..7 token row in this group (M <= 8)
    const int ch_e  = sg & 1;    // 0..1 column half
    const int cl    = ch_e * 8 + lane;
    const int cg    = n0 + cl;
    if (t < M && ((mask >> t) & 1u) && cg < I) {
        const float tg = slm_part[0][0][cl][t] + slm_part[1][0][cl][t]
                       + slm_part[2][0][cl][t] + slm_part[3][0][cl][t];
        const float tu = slm_part[0][1][cl][t] + slm_part[1][1][cl][t]
                       + slm_part[2][1][cl][t] + slm_part[3][1][cl][t];
        global const float* De = D + (long)e * N2;
        global const float* Be = (Bias != 0) ? (Bias + (long)e * N2) : Bias;
        const float bg = (Be != 0) ? Be[cg] : 0.0f;
        const float bu = (Be != 0) ? Be[I + cg] : 0.0f;
        const float g_val = fma(tg, De[cg], bg);
        const float u_val = fma(tu, De[I + cg], bu);
        const float act   = (g_val / (1.0f + native_exp(-g_val))) * u_val;
        const int row = t * 8 + (int)((slot >> (4 * t)) & 0xFu);
        OutAct[(long)row * I + cg] = intel_convert_bfloat16_as_ushort(act);
    }
}

Q4_DG2_REQ_SG8
kernel void qwen4_moe_x3_down_bf16_xmx_grp_routed(
    global const ushort* Act_rot, // [P, K] BF16 rotated
    global const uint*   W,       // [E, 3*(K/32), N] uint32
    global const ushort* U,       // [E, K/64, N] uint16
    global const float*  D,       // [E, N] fp32
    global const float*  Bias,    // [E, N] fp32 or 0
    global const ushort* ShOut,   // [M, N] BF16 (precomputed by shared expert)
    global const int*    Ids,     // [M, 8] expert/slot id per pair
    global const int*    Grp,     // [3 * 64] from qwen4_moe_group_m8
    global const float*  Weights, // [M, 8]
    global const float*  ShGate,  // [M] FP32
    global ushort*       Out,     // [M, N] BF16
    const int N, const int K, const int E, const int M
) {
    local float slm_val[2][8][8][16]; // [ks][token][top-k slot][col_local] = 8 KiB
    const int P          = M * 8;
    const int n0         = (int)get_group_id(0) * 16;
    const int lid        = (int)get_local_id(0);
    const int sg         = (int)get_sub_group_id();       // 0..31
    const int lane       = (int)get_sub_group_local_id(); // 0..7
    const int ch         = sg & 1;
    const int task_sg    = sg >> 1; // 0..15 task slots (2 SGs cover 16 columns)
    const int col_local  = ch * 8 + lane;
    const int col        = n0 + col_local;
    const int total_rows = (K >> 5) * 3;
    const int k64        = K >> 6;
    const int n_blk      = K >> 7;

    #pragma unroll
    for (int i = 0; i < 8; ++i) ((local float*)slm_val)[i * 256 + lid] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    int n_grp = 0;
    #pragma unroll 1
    for (int ug = 0; ug < P; ++ug) n_grp += (Grp[ug] >= 0) ? 1 : 0;
    const int n_tasks = n_grp * 2;
    const int n_half  = (n_blk + 1) >> 1;
    const int8 b_m12  = (int8)(0xC140C140);

    #pragma unroll 1
    for (int task = task_sg; task < n_tasks; task += 16) {
        const int gu = task >> 1;
        const int ks = task & 1;
        const int e  = Grp[gu];
        if (e < 0 || e >= E) continue;
        const uint mask = (uint)Grp[64 + gu];
        const uint slot = (uint)Grp[128 + gu];
        const int blk_start = ks * n_half;
        const int blk_end   = (ks == 0) ? n_half : n_blk;
        global const uint*   We = W + (long)e * total_rows * N;
        global const ushort* Ue = U + (long)e * k64 * N;

        int roff[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            roff[t] = ((mask >> t) & 1u)
                ? (t * 8 + (int)((slot >> (4 * t)) & 0xFu)) : 0;
        }

        float8 acc = (float8)(0.0f);
        if (col < N) {
            __attribute__((opencl_unroll_hint(1)))
            for (int blk = blk_start; blk < blk_end; ++blk) {
                const int wk0 = blk * 12;
                const int uk0 = blk * 2;
                uint w[12];
                #pragma unroll
                for (int r = 0; r < 12; ++r) w[r] = We[(long)(wk0 + r) * N + col];
                const uint u0 = (uint)Ue[(long)uk0 * N + col];
                const uint u1 = (uint)Ue[(long)(uk0 + 1) * N + col];
                #pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    const uint u4   = (b32 < 2) ? u0 : u1;
                    const int  sh0  = (b32 & 1) * 8;
                    const float sc0 = (float)(((u4 >>  sh0)      & 0xFu) + 1u);
                    const float sc1 = (float)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
                    const uint hi_b = w[b32 * 3 + 2];
                    const int g0    = b32 * 2;
                    const int kbase = (blk << 7) + g0 * 16 + 2 * lane;
                    int8 a0, a1;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const global uint* xp = (const global uint*)(Act_rot + (long)roff[t] * K + kbase);
                        a0[t] = as_int(xp[0]);
                        a1[t] = as_int(xp[8]);
                    }
                    float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m12, (float8)(0.0f));
                    d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4m_unpack_x3_p8_bsel_lo(w[b32 * 3 + 0], hi_b), d0);
                    acc = fma((float8)sc0, d0, acc);
                    float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m12, (float8)(0.0f));
                    d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4m_unpack_x3_p8_bsel_hi(w[b32 * 3 + 1], hi_b), d1);
                    acc = fma((float8)sc1, d1, acc);
                }
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if ((mask >> t) & 1u) {
                    const int k = (int)((slot >> (4 * t)) & 0xFu);
                    slm_val[ks][t][k][col_local] = acc[t];
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < 2 * M && col < N) {
        const int t = sg >> 1;
        const int c = n0 + (sg & 1) * 8 + lane;
        if (c < N) {
            const int cl = (sg & 1) * 8 + lane;
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = 0.0f;
                const int e = Ids[t * 8 + k];
                if (e >= 0 && e < E) {
                    const float tot = slm_val[0][t][k][cl] + slm_val[1][t][k][cl];
                    const float b = (Bias != 0) ? Bias[(long)e * N + c] : 0.0f;
                    const float out_e = intel_convert_as_bfloat16_float(
                        intel_convert_bfloat16_as_ushort(fma(tot, D[(long)e * N + c], b)));
                    val = out_e * Weights[t * 8 + k];
                }
                if (k == 0) sum = val;
                else        sum += val;
            }
            const float sh = intel_convert_as_bfloat16_float(ShOut[(long)t * N + c]) * ShGate[t];
            Out[(long)t * N + c] = intel_convert_bfloat16_as_ushort(sum + sh);
        }
    }
}
#endif // XE_TARGET_DG2
