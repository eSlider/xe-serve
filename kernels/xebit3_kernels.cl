// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// DG2/Xe1: no LSC 2-D block reads. The header shims the builtins used below.
// On DG2 the dense kernels below use the native XeHP SG8 int8 DPAS overloads
// directly (no SG16 FMA shim), so opt this module out of dg2_dpas.h.
#define XE_DG2_NO_DPAS_SHIM
#include "dg2_block_io.h"
#include "dg2_dpas.h"

// =========================================================================
// Native XeBit3 (xebit3_g16_v1, 3.255 bpw) OpenCL Kernels for Intel Xe2
// Optimized 128-K 8r+4r 2D Block Read Architecture (ADR-007 §D3)
//   - Zero 2r16x1c tiny reads on the 128-K fast path (2x fewer DRAM messages!)
//   - Clean 64-K tail (4r+2r) for K % 128 == 64 (Had64 widths)
//   - Exhaustively verified bit-exact SWAR unpack (1024/1024 cases, y = 4*u)
// =========================================================================

inline void fwht128_sg16_x3(float v[8], const int lane) {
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

inline void fwht64_sg16_x3(float v[4], const int lane) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float o = sub_group_shuffle_xor(v[j], 8);
        v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    const float inv_s = 0.125f;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        float a = v[j], b = v[j + 2];
        v[j]     = (a + b) * inv_s;
        v[j + 2] = (a - b) * inv_s;
    }
}

inline uint load_u4_safe_x3(global const ushort* U_packed, const int kb, const int N, const int n0, const int lane) {
    if (n0 + 16 <= N) {
        return (uint)intel_sub_group_block_read_us(U_packed + (long)kb * N + n0);
    }
    const int col = n0 + lane;
    return (col < N) ? (uint)U_packed[(long)kb * N + col] : 0u;
}

inline int swar_unpack4_x3(const uint nib4, const uint u, const uint y_lo, const uint y_inv) {
    const uint prod = nib4 * u;
    return as_int(((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u));
}

inline uint pack4_3b(const uint lo8, const uint hi4) {
    return ((((lo8 & 0x33u) * 0x00001001u) & 0x00030003u) |
            (((lo8 & 0xCCu) * 0x00040040u) & 0x03000300u) |
            ((hi4 * 0x00810204u) & 0x04040404u));
}

inline int8 unpack_k32_xebit3_s8(
    const uint lo0, const uint lo1, const uint hi,
    const uint u0, const uint u1
) {
    const uint y0_lo  = ((4u * u0) & 0x7Fu) * 0x01010101u;
    const uint y0_inv = (~(4u * u0))        * 0x01010101u;
    const uint y1_lo  = ((4u * u1) & 0x7Fu) * 0x01010101u;
    const uint y1_inv = (~(4u * u1))        * 0x01010101u;
    return (int8)(
        swar_unpack4_x3(pack4_3b( lo0        & 0xFFu,  hi        & 0xFu), u0, y0_lo, y0_inv),
        swar_unpack4_x3(pack4_3b((lo0 >>  8) & 0xFFu, (hi >>  4) & 0xFu), u0, y0_lo, y0_inv),
        swar_unpack4_x3(pack4_3b((lo0 >> 16) & 0xFFu, (hi >>  8) & 0xFu), u0, y0_lo, y0_inv),
        swar_unpack4_x3(pack4_3b((lo0 >> 24) & 0xFFu, (hi >> 12) & 0xFu), u0, y0_lo, y0_inv),
        swar_unpack4_x3(pack4_3b( lo1        & 0xFFu, (hi >> 16) & 0xFu), u1, y1_lo, y1_inv),
        swar_unpack4_x3(pack4_3b((lo1 >>  8) & 0xFFu, (hi >> 20) & 0xFu), u1, y1_lo, y1_inv),
        swar_unpack4_x3(pack4_3b((lo1 >> 16) & 0xFFu, (hi >> 24) & 0xFu), u1, y1_lo, y1_inv),
        swar_unpack4_x3(pack4_3b((lo1 >> 24) & 0xFFu, (hi >> 28) & 0xFu), u1, y1_lo, y1_inv)
    );
}

// Fast 128-K load: 12 uint32 rows = ONE 8r16x1c + ONE 4r16x1c (ADR-007 §D3)
inline void load_xebit3_12r(global const uint* W, const int N, const int total_rows, const int n0, const int row0, uint w[12]) {
    uint a[8], b[4];
    intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0),     a);
    intel_sub_group_2d_block_read_32b_4r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0 + 8), b);
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = a[i];
    w[8] = b[0]; w[9] = b[1]; w[10] = b[2]; w[11] = b[3];
}

// Tail 64-K load: 6 uint32 rows = ONE 4r16x1c + ONE 2r16x1c (only for K % 128 == 64)
inline void load_xebit3_6r(global const uint* W, const int N, const int total_rows, const int n0, const int row0, uint w[6]) {
    uint a[4], b[2];
    intel_sub_group_2d_block_read_32b_4r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0),     a);
    intel_sub_group_2d_block_read_32b_2r16x1c((global void*)W, N * 4, total_rows, N * 4, (int2)(n0, row0 + 4), b);
    w[0] = a[0]; w[1] = a[1]; w[2] = a[2]; w[3] = a[3]; w[4] = b[0]; w[5] = b[1];
}

// Shared-broadcast paired 16-element dot for 2x16 output columns (1x reduce + 1x broadcast!)
inline void dot16_xebit3_pair(const float xl, const uint lo0, const uint hi0,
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
// 1A. FUSED W3A16 SIMT DECODE KERNEL (M=1, Had128, 128-K 8r+4r reads, 128-GRF!)
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xebit3_decode_fused_m1(
    global const ushort* X_base,
    global const char*   Signs,
    global const uint*   W_base,
    global const ushort* U_base,
    global const float*  D_base,
    global const float*  B_base,
    global ushort*       C_base,
    const int N, const int K
) {
    local float slm_part[8][2][16];
    const int n0 = get_group_id(0) * 32;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    if (n0 >= N) return;
    const bool has1 = (n0 + 16 < N);
    const int total_rows = (K >> 5) * 3;
    const int nblocks = K >> 7; // 128-K blocks
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int blk = sg; blk < nblocks; blk += 8) {
        const int base = blk << 7;
        float xv[8];
        ushort8 xraw = intel_sub_group_block_read_us8(X_base + base);
        #pragma unroll
        for (int j = 0; j < 8; j++)
            xv[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)Signs[base + j * 16 + lane];
        fwht128_sg16_x3(xv, lane);

        // Load ALL 12 rows (128 K-elements) in 2 hardware 2D block reads per 16 cols!
        uint w0[12], w1[12];
        load_xebit3_12r(W_base, N, total_rows, n0, blk * 12, w0);
        if (has1) {
            load_xebit3_12r(W_base, N, total_rows, n0 + 16, blk * 12, w1);
        } else {
            #pragma unroll
            for (int j = 0; j < 12; j++) w1[j] = 0u;
        }
        const int kb0 = blk * 2;
        const uint u4_0a = load_u4_safe_x3(U_base, kb0,     N, n0, lane);
        const uint u4_0b = load_u4_safe_x3(U_base, kb0 + 1, N, n0, lane);
        const uint u4_1a = has1 ? load_u4_safe_x3(U_base, kb0,     N, n0 + 16, lane) : 0u;
        const uint u4_1b = has1 ? load_u4_safe_x3(U_base, kb0 + 1, N, n0 + 16, lane) : 0u;

        // 8 groups of 16 weights = 128 weights
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            const uint ua = (g < 4) ? u4_0a : u4_0b;
            const uint ub = (g < 4) ? u4_1a : u4_1b;
            const int sh = (g & 3) * 4;
            const float ug0 = (float)(((ua >> sh) & 0xFu) + 1u);
            const float ug1 = (float)(((ub >> sh) & 0xFu) + 1u);
            const int b32 = g >> 1;
            const int hlf = g & 1;
            const uint lo0 = w0[b32 * 3 + hlf], hi0 = w0[b32 * 3 + 2] >> (hlf * 16);
            const uint lo1 = w1[b32 * 3 + hlf], hi1 = w1[b32 * 3 + 2] >> (hlf * 16);
            float s0, s1;
            dot16_xebit3_pair(xv[g], lo0, hi0, lo1, hi1, &s0, &s1);
            acc0 = fma(s0, ug0, acc0);
            acc1 = fma(s1, ug1, acc1);
        }
    }
    slm_part[sg][0][lane] = acc0;
    slm_part[sg][1][lane] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const int c0 = n0 + lane, c1 = n0 + 16 + lane;
        const float d0 = (c0 < N) ? D_base[c0] : 0.0f, b0 = (B_base != 0 && c0 < N) ? B_base[c0] : -0.0f;
        const float d1 = (c1 < N) ? D_base[c1] : 0.0f, b1 = (B_base != 0 && c1 < N) ? B_base[c1] : -0.0f;
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            t0 += slm_part[s][0][lane]; t1 += slm_part[s][1][lane];
        }
        if (c0 < N) C_base[c0] = intel_convert_bfloat16_as_ushort(fma(t0, d0, b0));
        if (c1 < N) C_base[c1] = intel_convert_bfloat16_as_ushort(fma(t1, d1, b1));
    }
}

// 1B. Had64 M=1 variant
__attribute__((intel_reqd_sub_group_size(16)))
kernel void xebit3_decode_fused_had64_m1(
    global const ushort* X_base,
    global const char*   Signs,
    global const uint*   W_base,
    global const ushort* U_base,
    global const float*  D_base,
    global const float*  B_base,
    global ushort*       C_base,
    const int N, const int K
) {
    local float slm_part[8][2][16];
    const int n0 = get_group_id(0) * 32;
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    if (n0 >= N) return;
    const bool has1 = (n0 + 16 < N);
    const int total_rows = (K >> 5) * 3;
    const int nblocks = K >> 6;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int blk = sg; blk < nblocks; blk += 8) {
        const int base = blk << 6;
        float xv[4];
        ushort4 xraw = intel_sub_group_block_read_us4(X_base + base);
        #pragma unroll
        for (int j = 0; j < 4; j++)
            xv[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)Signs[base + j * 16 + lane];
        fwht64_sg16_x3(xv, lane);

        uint w0[6], w1[6];
        load_xebit3_6r(W_base, N, total_rows, n0, blk * 6, w0);
        if (has1) load_xebit3_6r(W_base, N, total_rows, n0 + 16, blk * 6, w1);
        else {
            #pragma unroll
            for (int j = 0; j < 6; j++) w1[j] = 0u;
        }
        const uint u4_0 = load_u4_safe_x3(U_base, blk, N, n0, lane);
        const uint u4_1 = has1 ? load_u4_safe_x3(U_base, blk, N, n0 + 16, lane) : 0u;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const float ug0 = (float)(((u4_0 >> (4 * g)) & 0xFu) + 1u);
            const float ug1 = (float)(((u4_1 >> (4 * g)) & 0xFu) + 1u);
            const int b32 = g >> 1, hlf = g & 1;
            const uint lo0 = w0[b32 * 3 + hlf], hi0 = w0[b32 * 3 + 2] >> (hlf * 16);
            const uint lo1 = w1[b32 * 3 + hlf], hi1 = w1[b32 * 3 + 2] >> (hlf * 16);
            float s0, s1;
            dot16_xebit3_pair(xv[g], lo0, hi0, lo1, hi1, &s0, &s1);
            acc0 = fma(s0, ug0, acc0);
            acc1 = fma(s1, ug1, acc1);
        }
    }
    slm_part[sg][0][lane] = acc0;
    slm_part[sg][1][lane] = acc1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const int c0 = n0 + lane, c1 = n0 + 16 + lane;
        const float d0 = (c0 < N) ? D_base[c0] : 0.0f, b0 = (B_base != 0 && c0 < N) ? B_base[c0] : -0.0f;
        const float d1 = (c1 < N) ? D_base[c1] : 0.0f, b1 = (B_base != 0 && c1 < N) ? B_base[c1] : -0.0f;
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            t0 += slm_part[s][0][lane]; t1 += slm_part[s][1][lane];
        }
        if (c0 < N) C_base[c0] = intel_convert_bfloat16_as_ushort(fma(t0, d0, b0));
        if (c1 < N) C_base[c1] = intel_convert_bfloat16_as_ushort(fma(t1, d1, b1));
    }
}

#if defined(XE_TARGET_DG2)
// =========================================================================
// 2. DG2 / Xe-HPG SG8 NATIVE XeHP INT8 K32 DPAS DENSE KERNELS
// =========================================================================
// IGC drops the Xe2 SG16 float/short8 DPAS builtins on DG2, but emits real
// `dpas.8x8 (8|M0)` for the Xe-HPG SG8 int8-k32 overload:
//   A lane l (0..7), word m (0..7): bytes = A[row m, k=4l..4l+3]
//   B lane c (0..7), word w (0..7): bytes = B[k=4w..4w+3, column c]
//   C lane c, word m:                sum_k A[row m, k] * B[k, column c]
// Each subgroup therefore owns 8 output columns per DPAS tile; W3A8 XeBit3
// B operands keep the exact unpack_k32_xebit3_s8 layout per column lane.
//
// Work-group tiling keeps the SG16 kernels' column footprint:
//   SG_M rows per subgroup = 8 * R8 row blocks,
//   NTILES x 8 columns per subgroup (2 for the 16-column small/tall tiles,
//   1 for the 128-row tiles that are already at the 256-GRF limit),
//   WG_N N-subgroups per work-group, optional K_SPLIT partial-K subgroups
//   reduced through SLM (<= 32 KiB on DG2).
// A is read as 4-byte aligned K quads (one 32-byte block read per row per
// 32-K chunk); W_packed as one 32-byte coalesced word per row and N tile.
// =========================================================================

#define XEBIT3_DG2_REQ_SG8 __attribute__((intel_reqd_sub_group_size(8)))

inline uint x3_dg2_load_w32(global const uint* W, const long row_off, const int N,
                            const int col_base, const int lane) {
    const int col = col_base + lane;
    const int safe = (col < N) ? col : 0;
    const uint v = W[row_off + safe];
    return (col < N) ? v : 0u;
}

inline uint x3_dg2_load_u4(global const ushort* U, const long row_off, const int N,
                           const int col_base, const int lane) {
    const int col = col_base + lane;
    const int safe = (col < N) ? col : 0;
    const ushort v = U[row_off + safe];
    return (col < N) ? (uint)v : 0u;
}

inline int8 x3_dg2_load_a8(global const char* A, const int M, const int K,
                           const int row0, const int kbyte, const int lane) {
    int8 a;
    const int koff = kbyte + 4 * lane;
    _Pragma("unroll") for (int m = 0; m < 8; ++m) {
        const int row = row0 + m;
        const int safe = (row < M) ? row : (M - 1);
        const uint v = intel_sub_group_block_read(
            (global const uint*)(A + (long)safe * K + kbyte));
        a[m] = (row < M) ? as_int(v) : 0;
    }
    return a;
}

inline int8 x3_dg2_load_b(global const uint* W, const int N, const long wr_base,
                          const int col_base, const uint u0, const uint u1, const int lane) {
    const uint w0 = x3_dg2_load_w32(W, wr_base,              N, col_base, lane);
    const uint w1 = x3_dg2_load_w32(W, wr_base + (long)N,    N, col_base, lane);
    const uint w2 = x3_dg2_load_w32(W, wr_base + 2 * (long)N, N, col_base, lane);
    return unpack_k32_xebit3_s8(w0, w1, w2, u0, u1);
}

#define XEBIT3_DG2_K_LOOP(R8, NTILES, KB_BEGIN, KB_STEP)                                          \
    {                                                                                             \
        const int _n_k64 = K >> 6;                                                                \
        for (int _kb64 = (KB_BEGIN); _kb64 < _n_k64; _kb64 += (KB_STEP)) {                        \
            const long _w_base = (long)(_kb64 * 6) * N;                                           \
            const long _u_base = (long)_kb64 * N;                                                 \
            uint _u4[(NTILES)];                                                                   \
            _Pragma("unroll") for (int _t = 0; _t < (NTILES); ++_t) {                             \
                _u4[_t] = x3_dg2_load_u4(U_packed, _u_base, N, n0 + 8 * _t, lane);                \
            }                                                                                     \
            {                                                                                     \
                int8 _b[(NTILES)];                                                                \
                _Pragma("unroll") for (int _t = 0; _t < (NTILES); ++_t) {                         \
                    _b[_t] = x3_dg2_load_b(W_packed, N, _w_base, n0 + 8 * _t,                     \
                                           (_u4[_t] & 0xFu) + 1u,                                 \
                                           ((_u4[_t] >> 4) & 0xFu) + 1u, lane);                   \
                }                                                                                 \
                _Pragma("unroll") for (int _r = 0; _r < (R8); ++_r) {                             \
                    const int8 _a = x3_dg2_load_a8(A_i8, M, K, m0 + 8 * _r, _kb64 * 64, lane);    \
                    _Pragma("unroll") for (int _t = 0; _t < (NTILES); ++_t) {                     \
                        acc[_r * (NTILES) + _t] =                                                 \
                            intel_sub_group_i8_i8_matrix_mad_k32(_a, _b[_t],                      \
                                                                 acc[_r * (NTILES) + _t]);        \
                    }                                                                             \
                }                                                                                 \
            }                                                                                     \
            {                                                                                     \
                int8 _b[(NTILES)];                                                                \
                _Pragma("unroll") for (int _t = 0; _t < (NTILES); ++_t) {                         \
                    _b[_t] = x3_dg2_load_b(W_packed, N, _w_base + 3 * (long)N, n0 + 8 * _t,       \
                                           ((_u4[_t] >> 8) & 0xFu) + 1u,                          \
                                           ((_u4[_t] >> 12) & 0xFu) + 1u, lane);                  \
                }                                                                                 \
                _Pragma("unroll") for (int _r = 0; _r < (R8); ++_r) {                             \
                    const int8 _a = x3_dg2_load_a8(A_i8, M, K, m0 + 8 * _r,                       \
                                                   _kb64 * 64 + 32, lane);                        \
                    _Pragma("unroll") for (int _t = 0; _t < (NTILES); ++_t) {                     \
                        acc[_r * (NTILES) + _t] =                                                 \
                            intel_sub_group_i8_i8_matrix_mad_k32(_a, _b[_t],                      \
                                                                 acc[_r * (NTILES) + _t]);        \
                    }                                                                             \
                }                                                                                 \
            }                                                                                     \
        }                                                                                         \
    }

#define XEBIT3_DG2_EPILOGUE(R8, NTILES)                                                           \
    _Pragma("unroll") for (int _t = 0; _t < (NTILES); ++_t) {                                     \
        const int _col = n0 + 8 * _t + lane;                                                      \
        if (_col < N) {                                                                           \
            const float _dc = D_row[_col];                                                        \
            const float _bc = (Bias != 0) ? Bias[_col] : 0.0f;                                    \
            _Pragma("unroll") for (int _r = 0; _r < (R8); ++_r) {                                 \
                _Pragma("unroll") for (int _q = 0; _q < 8; ++_q) {                                \
                    const int _row = m0 + 8 * _r + _q;                                            \
                    if (_row < M) {                                                               \
                        const float _fv = fma((float)acc[_r * (NTILES) + _t][_q],                 \
                                              Sx[_row] * _dc, _bc);                               \
                        C_bf16[(long)_row * N + _col] =                                           \
                            intel_convert_bfloat16_as_ushort(_fv);                                \
                    }                                                                             \
                }                                                                                 \
            }                                                                                     \
        }                                                                                         \
    }

#define DEFINE_XEBIT3_DG2_SMALLM(NAME, SG_M, NTILES, K_SPLIT, WG_N)                               \
XEBIT3_DG2_REQ_SG8 kernel void NAME(                                                              \
    global const char*   A_i8,                                                                    \
    global const uint*   W_packed,                                                                \
    global const ushort* U_packed,                                                                \
    global const float*  Sx,                                                                      \
    global const float*  D_row,                                                                   \
    global const float*  Bias,                                                                    \
    global ushort*       C_bf16,                                                                  \
    global int*          C_i32,                                                                   \
    const int M, const int N, const int K, const int dump_i32                                     \
) {                                                                                               \
    enum { R8 = (SG_M) / 8, NT = (NTILES) };                                                      \
    local int slm_acc[(K_SPLIT)][(WG_N)][(SG_M)][(NTILES)][8];                                    \
    const int lane = get_sub_group_local_id();                                                    \
    const int sg = get_sub_group_id();                                                            \
    const int ks = sg % (K_SPLIT);                                                                \
    const int wn = sg / (K_SPLIT);                                                                \
    const int m0 = get_group_id(1) * (SG_M);                                                      \
    const int n0 = (get_group_id(0) * (WG_N) + wn) * 8 * (NTILES);                                \
    const bool active = (m0 < M && n0 < N);                                                       \
    int8 acc[R8 * NT];                                                                            \
    _Pragma("unroll") for (int i = 0; i < R8 * NT; ++i) acc[i] = (int8)(0);                       \
    if (active) {                                                                                 \
        XEBIT3_DG2_K_LOOP(R8, NTILES, ks, K_SPLIT)                                                \
    }                                                                                             \
    _Pragma("unroll") for (int i = 0; i < R8; ++i) {                                              \
        _Pragma("unroll") for (int t = 0; t < NT; ++t) {                                          \
            _Pragma("unroll") for (int q = 0; q < 8; ++q) {                                       \
                slm_acc[ks][wn][8 * i + q][t][lane] = acc[i * NT + t][q];                         \
            }                                                                                     \
        }                                                                                         \
    }                                                                                             \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
    if (ks == 0 && active) {                                                                      \
        if (dump_i32 == 2) {                                                                      \
            const int M_orig = M >> 1;                                                            \
            _Pragma("unroll") for (int t = 0; t < NT; ++t) {                                      \
                const int col = n0 + 8 * t + lane;                                                \
                if (col < N) {                                                                    \
                    const float dc = D_row[col];                                                  \
                    const float bc2 = (Bias != 0) ? Bias[col] : -0.0f;                            \
                    _Pragma("unroll") for (int i = 0; i < R8; ++i) {                              \
                        _Pragma("unroll") for (int q = 0; q < 4; ++q) {                           \
                            const int orow = (m0 >> 1) + 4 * i + q;                               \
                            if (orow < M_orig) {                                                  \
                                int s_hi = 0, s_lo = 0;                                           \
                                _Pragma("unroll") for (int k = 0; k < (K_SPLIT); ++k) {           \
                                    s_hi += slm_acc[k][wn][8 * i + 2 * q][t][lane];               \
                                    s_lo += slm_acc[k][wn][8 * i + 2 * q + 1][t][lane];           \
                                }                                                                 \
                                const long comb64 = ((long)s_hi << 8) + (long)s_lo;               \
                                const float fv = fma((float)comb64, Sx[orow] * dc, bc2);          \
                                C_bf16[(long)orow * N + col] =                                    \
                                    intel_convert_bfloat16_as_ushort(fv);                         \
                            }                                                                 \
                        }                                                                     \
                    }                                                                         \
                }                                                                             \
            }                                                                                 \
            return;                                                                           \
        }                                                                                     \
        _Pragma("unroll") for (int t = 0; t < NT; ++t) {                                      \
            const int col = n0 + 8 * t + lane;                                                \
            if (col < N) {                                                                    \
                const float dc = D_row[col];                                                  \
                const float bc = (Bias != 0) ? Bias[col] : 0.0f;                              \
                _Pragma("unroll") for (int i = 0; i < R8; ++i) {                              \
                    _Pragma("unroll") for (int q = 0; q < 8; ++q) {                           \
                        const int row = m0 + 8 * i + q;                                       \
                        if (row < M) {                                                        \
                            int s = 0;                                                        \
                            _Pragma("unroll") for (int k = 0; k < (K_SPLIT); ++k)             \
                                s += slm_acc[k][wn][8 * i + q][t][lane];                      \
                            const float fv = (float)s * (Sx[row] * dc) + bc;                  \
                            C_bf16[(long)row * N + col] =                                     \
                                intel_convert_bfloat16_as_ushort(fv);                         \
                        }                                                                     \
                    }                                                                         \
                }                                                                             \
            }                                                                                 \
        }                                                                                     \
    }                                                                                         \
}

DEFINE_XEBIT3_DG2_SMALLM(xebit3_dpas_m8_sk4,       8, 2, 4, 2)
DEFINE_XEBIT3_DG2_SMALLM(xebit3_dpas_m8_sk8_wgn1,  8, 2, 8, 1)
DEFINE_XEBIT3_DG2_SMALLM(xebit3_dpas_m16_sk4,     16, 2, 4, 2)
DEFINE_XEBIT3_DG2_SMALLM(xebit3_dpas_m16_sk8_wgn1,16, 2, 8, 1)
DEFINE_XEBIT3_DG2_SMALLM(xebit3_dpas_m32_sk4,     32, 2, 4, 2)
DEFINE_XEBIT3_DG2_SMALLM(xebit3_dpas_m32_sk8_wgn1,32, 2, 8, 1)

#define DEFINE_XEBIT3_DG2_TALL(NAME, SG_M, NTILES, K_SPLIT, WG_N, PANEL_N)                        \
XEBIT3_DG2_REQ_SG8 kernel void NAME(                                                              \
    global const char*   A_i8,                                                                    \
    global const uint*   W_packed,                                                                \
    global const ushort* U_packed,                                                                \
    global const float*  Sx,                                                                      \
    global const float*  D_row,                                                                   \
    global const float*  Bias,                                                                    \
    global ushort*       C_bf16,                                                                  \
    global int*          C_i32,                                                                   \
    const int M, const int N, const int K, const int dump_i32                                     \
) {                                                                                               \
    enum { R8 = (SG_M) / 8, NT = (NTILES) };                                                      \
    local int slm_acc[(K_SPLIT)][(WG_N)][(SG_M)][(NTILES)][8];                                    \
    const int lane = get_sub_group_local_id();                                                    \
    const int sg = get_sub_group_id();                                                            \
    const int ks = sg % (K_SPLIT);                                                                \
    const int wn = sg / (K_SPLIT);                                                                \
    int gx = get_group_id(0), gy = get_group_id(1);                                               \
    if ((PANEL_N) > 1) {                                                                          \
        const int nx = get_num_groups(0), ny = get_num_groups(1);                                 \
        const int flat = gy * nx + gx;                                                            \
        const int panel = flat / ((PANEL_N) * ny);                                                \
        const int rem = flat % ((PANEL_N) * ny);                                                  \
        const int x0 = panel * (PANEL_N);                                                         \
        const int pw = min((PANEL_N), nx - x0);                                                   \
        gy = rem / pw; gx = x0 + (rem % pw);                                                      \
    }                                                                                             \
    const int m0 = gy * (SG_M);                                                                   \
    const int n0 = (gx * (WG_N) + wn) * 8 * (NTILES);                                             \
    const bool active = (m0 < M && n0 < N);                                                       \
    int8 acc[R8 * NT];                                                                            \
    _Pragma("unroll") for (int i = 0; i < R8 * NT; ++i) acc[i] = (int8)(0);                       \
    if (active) {                                                                                 \
        XEBIT3_DG2_K_LOOP(R8, NTILES, ks, K_SPLIT)                                                \
    }                                                                                             \
    _Pragma("unroll") for (int i = 0; i < R8; ++i) {                                              \
        _Pragma("unroll") for (int t = 0; t < NT; ++t) {                                          \
            _Pragma("unroll") for (int q = 0; q < 8; ++q) {                                       \
                slm_acc[ks][wn][8 * i + q][t][lane] = acc[i * NT + t][q];                         \
            }                                                                                     \
        }                                                                                         \
    }                                                                                             \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
    if (ks == 0 && active) {                                                                      \
        _Pragma("unroll") for (int t = 0; t < NT; ++t) {                                          \
            const int col = n0 + 8 * t + lane;                                                    \
            if (col < N) {                                                                        \
                const float dc = D_row[col];                                                      \
                const float bc = (Bias != 0) ? Bias[col] : 0.0f;                                  \
                _Pragma("unroll") for (int i = 0; i < R8; ++i) {                                  \
                    _Pragma("unroll") for (int q = 0; q < 8; ++q) {                               \
                        const int row = m0 + 8 * i + q;                                           \
                        if (row < M) {                                                            \
                            int s = 0;                                                            \
                            _Pragma("unroll") for (int k = 0; k < (K_SPLIT); ++k)                 \
                                s += slm_acc[k][wn][8 * i + q][t][lane];                          \
                            const float fv = fma((float)s, Sx[row] * dc, bc);                     \
                            C_bf16[(long)row * N + col] =                                         \
                                intel_convert_bfloat16_as_ushort(fv);                             \
                        }                                                                         \
                    }                                                                             \
                }                                                                                 \
            }                                                                                     \
        }                                                                                         \
    }                                                                                         \
}

#define DEFINE_XEBIT3_DG2_TALL_PLAIN(NAME, SG_M, NTILES, WG_N, PANEL_N)                          \
XEBIT3_DG2_REQ_SG8 kernel void NAME(                                                              \
    global const char*   A_i8,                                                                    \
    global const uint*   W_packed,                                                                \
    global const ushort* U_packed,                                                                \
    global const float*  Sx,                                                                      \
    global const float*  D_row,                                                                   \
    global const float*  Bias,                                                                    \
    global ushort*       C_bf16,                                                                  \
    global int*          C_i32,                                                                   \
    const int M, const int N, const int K, const int dump_i32                                     \
) {                                                                                               \
    enum { R8 = (SG_M) / 8, NT = (NTILES) };                                                      \
    const int lane = get_sub_group_local_id();                                                    \
    const int sg = get_sub_group_id();                                                            \
    int gx = get_group_id(0), gy = get_group_id(1);                                               \
    if ((PANEL_N) > 1) {                                                                          \
        const int nx = get_num_groups(0), ny = get_num_groups(1);                                 \
        const int flat = gy * nx + gx;                                                            \
        const int panel = flat / ((PANEL_N) * ny);                                                \
        const int rem = flat % ((PANEL_N) * ny);                                                  \
        const int x0 = panel * (PANEL_N);                                                         \
        const int pw = min((PANEL_N), nx - x0);                                                   \
        gy = rem / pw; gx = x0 + (rem % pw);                                                      \
    }                                                                                             \
    const int m0 = gy * (SG_M);                                                                   \
    const int n0 = (gx * (WG_N) + sg) * 8 * (NTILES);                                             \
    if (m0 >= M || n0 >= N) return;                                                               \
    int8 acc[R8 * NT];                                                                            \
    _Pragma("unroll") for (int i = 0; i < R8 * NT; ++i) acc[i] = (int8)(0);                       \
    XEBIT3_DG2_K_LOOP(R8, NTILES, 0, 1)                                                           \
    XEBIT3_DG2_EPILOGUE(R8, NTILES)                                                               \
}

DEFINE_XEBIT3_DG2_TALL(xebit3_dpas_m64_n16_wg16,  64, 2, 4, 2, 1)
DEFINE_XEBIT3_DG2_TALL_PLAIN(xebit3_dpas_m128_n16_wg8, 128, 1, 4, 8)
DEFINE_XEBIT3_DG2_TALL_PLAIN(xebit3_dpas_m128_n16,     128, 1, 4, 8)

// 256M x 256N high-occupancy tile: one subgroup computes a 32-row x 32-column
// tile (R8=4, NTILES=4, 128 accumulator registers); a 256-thread work-group
// covers 128x256 (4x8 subgroups) and a 512-thread work-group 256x256
// (8x8 subgroups), matching the engine's lx=256/512 launch geometry.
XEBIT3_DG2_REQ_SG8 kernel void xebit3_dpas_m256_n256(
    global const char*   A_i8,
    global const uint*   W_packed,
    global const ushort* U_packed,
    global const float*  Sx,
    global const float*  D_row,
    global const float*  Bias,
    global ushort*       C_bf16,
    const int M, const int N, const int K
) {
    enum { R8 = 4, NT = 4 };
    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    const int lin_wg = (int)get_group_id(1) * gx_tot + (int)get_group_id(0);
    const int panel_n = 8;
    const int wg_per_panel = panel_n * gy_tot;
    const int panel_id = lin_wg / wg_per_panel;
    const int rem = lin_wg - panel_id * wg_per_panel;
    const int first_nx = panel_id * panel_n;
    const int pn_w = min(panel_n, gx_tot - first_nx);
    const int wg_y = rem / pn_w;
    const int wg_x = first_nx + (rem - wg_y * pn_w);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int m_tile = (int)(get_local_size(0) >> 1);
    const int m0 = wg_y * m_tile + (sg >> 3) * 32;
    const int n0 = wg_x * 256 + (sg & 7) * 32;
    if (m0 >= M || n0 >= N) return;
    int8 acc[R8 * NT];
    _Pragma("unroll") for (int i = 0; i < R8 * NT; ++i) acc[i] = (int8)(0);
    XEBIT3_DG2_K_LOOP(R8, NT, 0, 1)
    XEBIT3_DG2_EPILOGUE(R8, NT)
}
#else // !XE_TARGET_DG2

// =========================================================================
// 2. SMALL-M XMX DPAS KERNELS (128-K 8r+4r loop! W3A8 + W3A16 dump_i32==2!)
// =========================================================================
#define DEFINE_XEBIT3_DPAS_SMALLM_SLM(NAME, SG_M, K_SPLIT, WG_N)                                 \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const char*   A_i8,                                                                   \
    global const uint*   W_packed,                                                               \
    global const ushort* U_packed,                                                               \
    global const float*  Sx,                                                                     \
    global const float*  D_row,                                                                  \
    global const float*  Bias,                                                                   \
    global ushort*       C_bf16,                                                                 \
    global int*          C_i32,                                                                  \
    const int M, const int N, const int K, const int dump_i32                                    \
) {                                                                                              \
    local int slm_acc[K_SPLIT][WG_N][SG_M][16];                                                  \
    const int lane = get_sub_group_local_id();                                                   \
    const int sg = get_sub_group_id();                                                           \
    const int ks = sg % (K_SPLIT);                                                               \
    const int wn = sg / (K_SPLIT);                                                               \
    const int m0 = get_group_id(1) * (SG_M);                                                     \
    const int n0 = (get_group_id(0) * (WG_N) + wn) * 16;                                         \
    const bool active = (m0 < M && n0 < N);                                                      \
    const int total_rows = (K >> 5) * 3;                                                         \
    int8 acc[(SG_M) / 8];                                                                        \
    _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) acc[i] = (int8)(0);                   \
    if (active) {                                                                                \
        const int n_k128 = K >> 7;                                                               \
        for (int blk = ks; blk < n_k128; blk += (K_SPLIT)) {                                     \
            uint w[12];                                                                          \
            load_xebit3_12r(W_packed, N, total_rows, n0, blk * 12, w);                           \
            const int kb0 = blk * 2;                                                             \
            const uint u4a = load_u4_safe_x3(U_packed, kb0,     N, n0, lane);                    \
            const uint u4b = load_u4_safe_x3(U_packed, kb0 + 1, N, n0, lane);                    \
            {                                                                                    \
                const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                           \
                                                     ( u4a        & 0xFu) + 1u,                  \
                                                     ((u4a >>  4) & 0xFu) + 1u);                 \
                const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                           \
                                                     ((u4a >>  8) & 0xFu) + 1u,                  \
                                                     ((u4a >> 12) & 0xFu) + 1u);                 \
                _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                         \
                    ushort a_buf[16];                                                            \
                    intel_sub_group_2d_block_read_16b_8r16x2c(                                   \
                        (global void*)A_i8, K, M, K, (int2)(kb0 * 32, m0 + 8 * i), a_buf);       \
                    acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
                    acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
                }                                                                                \
            }                                                                                    \
            {                                                                                    \
                const int8 b2 = unpack_k32_xebit3_s8(w[6], w[7], w[8],                           \
                                                     ( u4b        & 0xFu) + 1u,                  \
                                                     ((u4b >>  4) & 0xFu) + 1u);                 \
                const int8 b3 = unpack_k32_xebit3_s8(w[9], w[10], w[11],                         \
                                                     ((u4b >>  8) & 0xFu) + 1u,                  \
                                                     ((u4b >> 12) & 0xFu) + 1u);                 \
                _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                         \
                    ushort a_buf[16];                                                            \
                    intel_sub_group_2d_block_read_16b_8r16x2c(                                   \
                        (global void*)A_i8, K, M, K, (int2)((kb0 + 1) * 32, m0 + 8 * i), a_buf); \
                    acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b2, acc[i]); \
                    acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b3, acc[i]); \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
        if (((K >> 6) & 1) != 0 && ks == 0) {                                                    \
            const int kb = (K >> 6) - 1;                                                         \
            uint w[6];                                                                           \
            load_xebit3_6r(W_packed, N, total_rows, n0, kb * 6, w);                              \
            const uint u4 = load_u4_safe_x3(U_packed, kb, N, n0, lane);                          \
            const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                               \
                                                 ( u4        & 0xFu) + 1u,                       \
                                                 ((u4 >>  4) & 0xFu) + 1u);                      \
            const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                               \
                                                 ((u4 >>  8) & 0xFu) + 1u,                       \
                                                 ((u4 >> 12) & 0xFu) + 1u);                      \
            _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                             \
                ushort a_buf[16];                                                                \
                intel_sub_group_2d_block_read_16b_8r16x2c(                                       \
                    (global void*)A_i8, K, M, K, (int2)(kb * 32, m0 + 8 * i), a_buf);            \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
    _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++)                                       \
        _Pragma("unroll") for (int r = 0; r < 8; r++) slm_acc[ks][wn][8 * i + r][lane] = acc[i][r]; \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                \
    if (ks == 0 && active) {                                                                     \
        const int col = n0 + lane;                                                               \
        const float dc = (col < N) ? D_row[col] : 0.0f;                                          \
        if (dump_i32 == 2) {                                                                     \
            const float bc2 = (Bias != 0 && col < N) ? Bias[col] : -0.0f;                        \
            if (col < N) {                                                                       \
                const int M_orig = M >> 1;                                                       \
                _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                         \
                    _Pragma("unroll") for (int r = 0; r < 4; r++) {                              \
                        const int orow = (m0 >> 1) + 4 * i + r;                                  \
                        if (orow < M_orig) {                                                     \
                            int s_hi = 0, s_lo = 0;                                              \
                            _Pragma("unroll") for (int k = 0; k < (K_SPLIT); k++) {              \
                                s_hi += slm_acc[k][wn][8 * i + 2 * r][lane];                     \
                                s_lo += slm_acc[k][wn][8 * i + 2 * r + 1][lane];                 \
                            }                                                                    \
                            const long comb64 = ((long)s_hi << 8) + (long)s_lo;                  \
                            const float fv = fma((float)comb64, Sx[orow] * dc, bc2);             \
                            C_bf16[(long)orow * N + col] = intel_convert_bfloat16_as_ushort(fv); \
                        }                                                                        \
                    }                                                                            \
                }                                                                                \
            }                                                                                    \
            return;                                                                              \
        }                                                                                        \
        const float bc = (Bias != 0 && col < N) ? Bias[col] : 0.0f;                              \
        _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                                 \
            int8 tot = (int8)(0);                                                                \
            _Pragma("unroll") for (int r = 0; r < 8; r++) {                                      \
                int s = 0;                                                                       \
                _Pragma("unroll") for (int k = 0; k < (K_SPLIT); k++) s += slm_acc[k][wn][8 * i + r][lane]; \
                tot[r] = s;                                                                      \
            }                                                                                    \
            float8 sx_v;                                                                         \
            _Pragma("unroll") for (int r = 0; r < 8; r++) sx_v[r] = (m0 + 8 * i + r < M) ? Sx[m0 + 8 * i + r] : 0.0f; \
            float8 fv = convert_float8(tot) * (sx_v * dc) + bc;                                  \
            if (col < N) {                                                                       \
                _Pragma("unroll") for (int r = 0; r < 8; r++)                                    \
                    if (m0 + 8 * i + r < M)                                                      \
                        C_bf16[(long)(m0 + 8 * i + r) * N + col] = intel_convert_bfloat16_as_ushort(fv[r]); \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m8_sk4,       8, 4, 2)
DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m8_sk8_wgn1,  8, 8, 1)
DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m16_sk4,     16, 4, 2)
DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m16_sk8_wgn1,16, 8, 1)
DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m32_sk4,     32, 4, 2)
DEFINE_XEBIT3_DPAS_SMALLM_SLM(xebit3_dpas_m32_sk8_wgn1,32, 8, 1)

// =========================================================================
// 3. TALL-M PREFILL XMX DPAS KERNELS (128-K 8r+4r loop! M=33..128, 256-GRF!)
// =========================================================================
#define DEFINE_XEBIT3_DPAS_TALL(NAME, SG_M, WG_N)                                                \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const char*   A_i8,                                                                   \
    global const uint*   W_packed,                                                               \
    global const ushort* U_packed,                                                               \
    global const float*  Sx,                                                                     \
    global const float*  D_row,                                                                  \
    global const float*  Bias,                                                                   \
    global ushort*       C_bf16,                                                                 \
    global int*          C_i32,                                                                  \
    const int M, const int N, const int K, const int dump_i32                                    \
) {                                                                                              \
    const int lane = get_sub_group_local_id();                                                   \
    const int sg = get_sub_group_id();                                                           \
    const int m0 = get_group_id(1) * (SG_M);                                                     \
    const int n0 = (get_group_id(0) * (WG_N) + sg) * 16;                                         \
    if (m0 >= M || n0 >= N) return;                                                              \
    const int total_rows = (K >> 5) * 3;                                                         \
    int8 acc[(SG_M) / 8];                                                                        \
    _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) acc[i] = (int8)(0);                   \
    const int n_k128 = K >> 7;                                                                   \
    for (int blk = 0; blk < n_k128; blk++) {                                                     \
        uint w[12];                                                                              \
        load_xebit3_12r(W_packed, N, total_rows, n0, blk * 12, w);                               \
        const int kb0 = blk * 2;                                                                 \
        const uint u4a = load_u4_safe_x3(U_packed, kb0,     N, n0, lane);                        \
        const uint u4b = load_u4_safe_x3(U_packed, kb0 + 1, N, n0, lane);                        \
        {                                                                                        \
            const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                               \
                                                 ( u4a        & 0xFu) + 1u,                      \
                                                 ((u4a >>  4) & 0xFu) + 1u);                     \
            const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                               \
                                                 ((u4a >>  8) & 0xFu) + 1u,                      \
                                                 ((u4a >> 12) & 0xFu) + 1u);                     \
            _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                             \
                ushort a_buf[16];                                                                \
                intel_sub_group_2d_block_read_16b_8r16x2c(                                       \
                    (global void*)A_i8, K, M, K, (int2)(kb0 * 32, m0 + 8 * i), a_buf);           \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
            }                                                                                    \
        }                                                                                        \
        {                                                                                        \
            const int8 b2 = unpack_k32_xebit3_s8(w[6], w[7], w[8],                               \
                                                 ( u4b        & 0xFu) + 1u,                      \
                                                 ((u4b >>  4) & 0xFu) + 1u);                     \
            const int8 b3 = unpack_k32_xebit3_s8(w[9], w[10], w[11],                             \
                                                 ((u4b >>  8) & 0xFu) + 1u,                      \
                                                 ((u4b >> 12) & 0xFu) + 1u);                     \
            _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                             \
                ushort a_buf[16];                                                                \
                intel_sub_group_2d_block_read_16b_8r16x2c(                                       \
                    (global void*)A_i8, K, M, K, (int2)((kb0 + 1) * 32, m0 + 8 * i), a_buf);     \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b2, acc[i]); \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b3, acc[i]); \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
    if (((K >> 6) & 1) != 0) {                                                                   \
        const int kb = (K >> 6) - 1;                                                             \
        uint w[6];                                                                               \
        load_xebit3_6r(W_packed, N, total_rows, n0, kb * 6, w);                                  \
        const uint u4 = load_u4_safe_x3(U_packed, kb, N, n0, lane);                              \
        const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                                   \
                                             ( u4        & 0xFu) + 1u,                           \
                                             ((u4 >>  4) & 0xFu) + 1u);                          \
        const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                                   \
                                             ((u4 >>  8) & 0xFu) + 1u,                           \
                                             ((u4 >> 12) & 0xFu) + 1u);                          \
        _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                                 \
            ushort a_buf[16];                                                                    \
            intel_sub_group_2d_block_read_16b_8r16x2c(                                           \
                (global void*)A_i8, K, M, K, (int2)(kb * 32, m0 + 8 * i), a_buf);                \
            acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
            acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
        }                                                                                        \
    }                                                                                            \
    const int col = n0 + lane;                                                                   \
    if (col < N) {                                                                               \
        const float dc = D_row[col];                                                             \
        const float bc = (Bias != 0) ? Bias[col] : 0.0f;                                         \
        _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) {                                 \
            _Pragma("unroll") for (int r = 0; r < 8; r++) {                                      \
                int row = m0 + 8 * i + r;                                                        \
                if (row < M) {                                                                   \
                    float fv = (float)acc[i][r] * (Sx[row] * dc) + bc;                           \
                    C_bf16[(long)row * N + col] = intel_convert_bfloat16_as_ushort(fv);          \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_XEBIT3_DPAS_TALL(xebit3_dpas_m64_n16_wg16,  64, 16)

#ifndef XEBIT3_DECODE128_ONLY
// M=65..128 per tile, 256-GRF only: the same integer DPAS and epilogue expression as above with the memory pattern of
// the INT4 prefill kernel: 32-row activation reads, one 128-K block of W and A prefetched ahead, 2D block writes, and
// tiles ordered in panels of PANEL_N columns so neighbouring threads share activation rows.
#define XEBIT3_MAD_HALF32(KB, B0, B1)                                                            \
    _Pragma("unroll") for (int r = 0; r < (XEBIT3_SG_M) / 32; r++) {                             \
        ushort ab[64];                                                                           \
        intel_sub_group_2d_block_read_16b_32r16x2c(                                              \
            (global void*)A_i8, K, M, K, (int2)((KB) * 32, m0 + 32 * r), ab);                    \
        _Pragma("unroll") for (int q = 0; q < 4; q++) {                                          \
            acc[r * 4 + q] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[q * 8])),      B0, acc[r * 4 + q]); \
            acc[r * 4 + q] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32 + q * 8])), B1, acc[r * 4 + q]); \
        }                                                                                        \
    }
#define XEBIT3_SG_M 128
#define DEFINE_XEBIT3_DPAS_TALL128(NAME, WG_N, PANEL_N)                                          \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const char*   A_i8,                                                                   \
    global const uint*   W_packed,                                                               \
    global const ushort* U_packed,                                                               \
    global const float*  Sx,                                                                     \
    global const float*  D_row,                                                                  \
    global const float*  Bias,                                                                   \
    global ushort*       C_bf16,                                                                 \
    global int*          C_i32,                                                                  \
    const int M, const int N, const int K, const int dump_i32                                    \
) {                                                                                              \
    const int lane = get_sub_group_local_id();                                                   \
    const int sg = get_sub_group_id();                                                           \
    const int nx = get_num_groups(0), ny = get_num_groups(1);                                    \
    const int flat = get_group_id(1) * nx + get_group_id(0);                                     \
    const int panel = flat / ((PANEL_N) * ny);                                                   \
    const int rem = flat % ((PANEL_N) * ny);                                                     \
    const int x0 = panel * (PANEL_N);                                                            \
    const int pw = min((PANEL_N), nx - x0);                                                      \
    const int gy = rem / pw, gx = x0 + (rem % pw);                                               \
    const int m0 = gy * (XEBIT3_SG_M);                                                           \
    const int n0 = (gx * (WG_N) + sg) * 16;                                                      \
    if (m0 >= M || n0 >= N) return;                                                              \
    const int total_rows = (K >> 5) * 3;                                                         \
    int8 acc[(XEBIT3_SG_M) / 8];                                                                 \
    _Pragma("unroll") for (int i = 0; i < (XEBIT3_SG_M) / 8; i++) acc[i] = (int8)(0);            \
    const int n_k128 = K >> 7;                                                                   \
    for (int blk = 0; blk < n_k128; blk++) {                                                     \
        if (blk + 1 < n_k128) {                                                                  \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                       \
                (global void*)W_packed, N * 4, total_rows, N * 4, (int2)(n0, (blk + 1) * 12));   \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                       \
                (global void*)W_packed, N * 4, total_rows, N * 4, (int2)(n0, (blk + 1) * 12 + 4)); \
            _Pragma("unroll") for (int r = 0; r < (XEBIT3_SG_M) / 32; r++) {                     \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c(                                  \
                    (global void*)A_i8, K, M, K, (int2)((2 * blk + 2) * 32, m0 + 32 * r));       \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c(                                  \
                    (global void*)A_i8, K, M, K, (int2)((2 * blk + 3) * 32, m0 + 32 * r));       \
            }                                                                                    \
        }                                                                                        \
        uint w[12];                                                                              \
        load_xebit3_12r(W_packed, N, total_rows, n0, blk * 12, w);                               \
        const int kb0 = blk * 2;                                                                 \
        {                                                                                        \
            const uint u4a = load_u4_safe_x3(U_packed, kb0, N, n0, lane);                        \
            const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                               \
                                                 ( u4a        & 0xFu) + 1u,                      \
                                                 ((u4a >>  4) & 0xFu) + 1u);                     \
            const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                               \
                                                 ((u4a >>  8) & 0xFu) + 1u,                      \
                                                 ((u4a >> 12) & 0xFu) + 1u);                     \
            XEBIT3_MAD_HALF32(kb0, b0, b1)                                                       \
        }                                                                                        \
        {                                                                                        \
            const uint u4b = load_u4_safe_x3(U_packed, kb0 + 1, N, n0, lane);                    \
            const int8 b2 = unpack_k32_xebit3_s8(w[6], w[7], w[8],                               \
                                                 ( u4b        & 0xFu) + 1u,                      \
                                                 ((u4b >>  4) & 0xFu) + 1u);                     \
            const int8 b3 = unpack_k32_xebit3_s8(w[9], w[10], w[11],                             \
                                                 ((u4b >>  8) & 0xFu) + 1u,                      \
                                                 ((u4b >> 12) & 0xFu) + 1u);                     \
            XEBIT3_MAD_HALF32(kb0 + 1, b2, b3)                                                   \
        }                                                                                        \
    }                                                                                            \
    if (((K >> 6) & 1) != 0) {                                                                   \
        const int kb = (K >> 6) - 1;                                                             \
        uint w[6];                                                                               \
        load_xebit3_6r(W_packed, N, total_rows, n0, kb * 6, w);                                  \
        const uint u4 = load_u4_safe_x3(U_packed, kb, N, n0, lane);                              \
        const int8 b0 = unpack_k32_xebit3_s8(w[0], w[1], w[2],                                   \
                                             ( u4        & 0xFu) + 1u,                           \
                                             ((u4 >>  4) & 0xFu) + 1u);                          \
        const int8 b1 = unpack_k32_xebit3_s8(w[3], w[4], w[5],                                   \
                                             ((u4 >>  8) & 0xFu) + 1u,                           \
                                             ((u4 >> 12) & 0xFu) + 1u);                          \
        XEBIT3_MAD_HALF32(kb, b0, b1)                                                            \
    }                                                                                            \
    const int col = n0 + lane;                                                                   \
    const float dc = (col < N) ? D_row[col] : 0.0f;                                              \
    const float bc = (Bias != 0 && col < N) ? Bias[col] : 0.0f;                                  \
    _Pragma("unroll") for (int i = 0; i < (XEBIT3_SG_M) / 8; i++) {                              \
        float8 sx_v;                                                                             \
        _Pragma("unroll") for (int r = 0; r < 8; r++)                                            \
            sx_v[r] = (m0 + 8 * i + r < M) ? Sx[m0 + 8 * i + r] : 0.0f;                          \
        const float8 fv = convert_float8(acc[i]) * (sx_v * dc) + bc;                             \
        ushort8 out_bf;                                                                          \
        _Pragma("unroll") for (int r = 0; r < 8; r++)                                            \
            out_bf[r] = intel_convert_bfloat16_as_ushort(fv[r]);                                 \
        if (n0 + 16 <= N && m0 + 8 * i + 8 <= M) {                                               \
            intel_sub_group_2d_block_write_16b_8r16x1c(                                          \
                (global void*)C_bf16, N * 2, M, N * 2, (int2)(n0, m0 + 8 * i), (private ushort*)&out_bf); \
        } else if (col < N) {                                                                    \
            _Pragma("unroll") for (int r = 0; r < 8; r++) {                                      \
                const int row = m0 + 8 * i + r;                                                  \
                if (row < M) C_bf16[(long)row * N + col] = out_bf[r];                            \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_XEBIT3_DPAS_TALL128(xebit3_dpas_m128_n16_wg8,  8, 8)
DEFINE_XEBIT3_DPAS_TALL128(xebit3_dpas_m128_n16,     16, 8)

// =========================================================================
// 4. HIGH-OCCUPANCY 256Mx256N (Local=512) / 128Mx256N (Local=256) W3A8 XMX
//    PREFILL KERNEL (64Mx32N/SG, 256-GRF, ~202 GRF peak, 0-spill!)
//    - Value-returning 2D block reads (zero staging GRF copies before DPAS)
//    - 3-op 16-bit-scale SWAR unpack (dword x word mul, bit-exact with swar_unpack4_x3)
//    - 4x L1 W sharing across M-SGs (Local=512) + 8x L1 A sharing + PANEL_N=8 L2 swizzle
//    - Deduplicated prefetches (only M-SG 0 prefetches W, only N-SG 0 prefetches A)
//    - Handles arbitrary M, any N % 16 == 0 (including odd N/16), any K % 64 == 0
// =========================================================================
// --- DG2/Xe1 -------------------------------------------------------------
// This 256M x 256N prefill kernel is written against the Xe2 LSC "flat"
// block-read builtins (__builtin_IB_subgroup_block_read_flat_*), which DG2
// does not have; compiling it for acm_g10 crashes IGC. The DG2 target keeps
// the DPAS m8..m128 kernels above, which cover prefill as well.
#if !defined(XE_TARGET_DG2)
typedef ushort x3_ushort64 __attribute__((ext_vector_type(64)));

x3_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
uint8       __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);

inline int x3_s8_from_u3(const uint nib4, const ushort u) {
    return as_int((nib4 * (uint)u + (0x80808080u - (uint)u * 0x04040404u)) ^ 0x80808080u);
}

inline int8 unpack_k32_xebit3_s8_us(const uint lo0, const uint lo1, const uint hi, const ushort u0, const ushort u1) {
    return (int8)(
        x3_s8_from_u3(pack4_3b( lo0        & 0xFFu,  hi        & 0xFu), u0),
        x3_s8_from_u3(pack4_3b((lo0 >>  8) & 0xFFu, (hi >>  4) & 0xFu), u0),
        x3_s8_from_u3(pack4_3b((lo0 >> 16) & 0xFFu, (hi >>  8) & 0xFu), u0),
        x3_s8_from_u3(pack4_3b((lo0 >> 24) & 0xFFu, (hi >> 12) & 0xFu), u0),
        x3_s8_from_u3(pack4_3b( lo1        & 0xFFu, (hi >> 16) & 0xFu), u1),
        x3_s8_from_u3(pack4_3b((lo1 >>  8) & 0xFFu, (hi >> 20) & 0xFu), u1),
        x3_s8_from_u3(pack4_3b((lo1 >> 16) & 0xFFu, (hi >> 24) & 0xFu), u1),
        x3_s8_from_u3(pack4_3b((lo1 >> 24) & 0xFFu, (hi >> 28) & 0xFu), u1)
    );
}

inline ushort2 x3_load_u4x2_safe(global const ushort* row, const int N, const int n0, const int lane) {
    if (n0 + 32 <= N) return intel_sub_group_block_read_us2(row + n0);
    const int c0 = n0 + lane, c1 = c0 + 16;
    return (ushort2)((c0 < N) ? row[c0] : (ushort)0, (c1 < N) ? row[c1] : (ushort)0);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void xebit3_dpas_m256_n256(
    global const char*   A_i8,
    global const uint*   W_packed,
    global const ushort* U_packed,
    global const float*  Sx,
    global const float*  D_row,
    global const float*  Bias,
    global ushort*       C_bf16,
    const int M, const int N, const int K
) {
    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    const int lin_wg = (int)get_group_id(1) * gx_tot + (int)get_group_id(0);
    const int panel_n = 8;
    const int wg_per_panel = panel_n * gy_tot;
    const int panel_id = lin_wg / wg_per_panel;
    const int rem      = lin_wg - panel_id * wg_per_panel;
    const int first_nx = panel_id * panel_n;
    const int pn_w     = min(panel_n, gx_tot - first_nx);
    const int wg_y     = rem / pn_w;
    const int wg_x     = first_nx + (rem - wg_y * pn_w);

    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int m_tile = (int)(get_local_size(0) >> 1); // 128 for Local=256 (2 M-SGs), 256 for Local=512 (4 M-SGs)
    const int rm0    = wg_y * m_tile + (sg >> 3) * 64;
    const int n0     = (wg_x * 8 + (sg & 7)) * 32;
    const int n1     = n0 + 16;
    if (n0 >= N || rm0 >= M) return;
    const bool live1  = (n1 < N);
    const int n1_safe = live1 ? n1 : n0;

    const int n_kb   = K >> 6;
    const int w_rows = (K >> 5) * 3;
    const int w_bw   = N * 4;

    if ((sg >> 3) == 0) {
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, w_rows, w_bw, (int2)(n0,      0));
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, w_rows, w_bw, (int2)(n1_safe, 0));
        if (n_kb > 1) {
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, w_rows, w_bw, (int2)(n0,      6));
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, w_rows, w_bw, (int2)(n1_safe, 6));
        }
    }
    if ((sg & 7) == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(0, rm0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(0, rm0 + 32));
        if (n_kb > 1) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(32, rm0));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(32, rm0 + 32));
        }
    }

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);
    int8 d4 = (int8)(0), d5 = (int8)(0), d6 = (int8)(0), d7 = (int8)(0);

    #define X3_256_U(V, S) (ushort)((((V) >> (S)) & (ushort)0xF) + (ushort)1)
    #define X3_256_LDX(KB, ROW) \
        __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)A_i8, K - 1, M - 1, K - 1, (int2)((KB) * 32, (ROW)))
    #define X3_256_LDW(COL, KB) \
        __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_packed, w_bw - 1, w_rows - 1, w_bw - 1, (int2)((COL), (KB) * 6))
    #define X3_256_A(XB, BASE) as_short8(__builtin_shufflevector((XB), (XB), \
        (BASE) + 0, (BASE) + 1, (BASE) + 2, (BASE) + 3, (BASE) + 4, (BASE) + 5, (BASE) + 6, (BASE) + 7))
    #define X3_256_ACC(XB, RB, B0, B1, ACC) { \
        const short8 _a0 = X3_256_A(XB, 8 * (RB)); \
        const short8 _a1 = X3_256_A(XB, 32 + 8 * (RB)); \
        ACC = intel_sub_group_i8_i8_matrix_mad_k32(_a0, (B0), ACC); \
        ACC = intel_sub_group_i8_i8_matrix_mad_k32(_a1, (B1), ACC); \
    }

    global const ushort* u_row = U_packed;
    for (int kb = 0; kb < n_kb; ++kb) {
        if (kb + 2 < n_kb) {
            if ((sg >> 3) == 0) {
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, w_rows, w_bw, (int2)(n0,      (kb + 2) * 6));
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, w_rows, w_bw, (int2)(n1_safe, (kb + 2) * 6));
            }
            if ((sg & 7) == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)((kb + 2) * 32, rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)((kb + 2) * 32, rm0 + 32));
            }
        }
        const x3_ushort64 x0 = X3_256_LDX(kb, rm0);
        const uint8 wc = X3_256_LDW(n0, kb);
        const uint8 wd = X3_256_LDW(n1_safe, kb);
        const ushort2 u2 = x3_load_u4x2_safe(u_row, N, n0, lane);
        u_row += N;
        const int8 b0c = unpack_k32_xebit3_s8_us(wc.s0, wc.s1, wc.s2, X3_256_U(u2.x, 0), X3_256_U(u2.x, 4));
        const int8 b1c = unpack_k32_xebit3_s8_us(wc.s3, wc.s4, wc.s5, X3_256_U(u2.x, 8), X3_256_U(u2.x, 12));
        const int8 b0d = unpack_k32_xebit3_s8_us(wd.s0, wd.s1, wd.s2, X3_256_U(u2.y, 0), X3_256_U(u2.y, 4));
        const int8 b1d = unpack_k32_xebit3_s8_us(wd.s3, wd.s4, wd.s5, X3_256_U(u2.y, 8), X3_256_U(u2.y, 12));
        X3_256_ACC(x0, 0, b0c, b1c, c0); X3_256_ACC(x0, 0, b0d, b1d, d0);
        X3_256_ACC(x0, 1, b0c, b1c, c1); X3_256_ACC(x0, 1, b0d, b1d, d1);
        X3_256_ACC(x0, 2, b0c, b1c, c2); X3_256_ACC(x0, 2, b0d, b1d, d2);
        X3_256_ACC(x0, 3, b0c, b1c, c3); X3_256_ACC(x0, 3, b0d, b1d, d3);
        const x3_ushort64 x1 = X3_256_LDX(kb, rm0 + 32);
        X3_256_ACC(x1, 0, b0c, b1c, c4); X3_256_ACC(x1, 0, b0d, b1d, d4);
        X3_256_ACC(x1, 1, b0c, b1c, c5); X3_256_ACC(x1, 1, b0d, b1d, d5);
        X3_256_ACC(x1, 2, b0c, b1c, c6); X3_256_ACC(x1, 2, b0d, b1d, d6);
        X3_256_ACC(x1, 3, b0c, b1c, c7); X3_256_ACC(x1, 3, b0d, b1d, d7);
    }
    #undef X3_256_ACC
    #undef X3_256_A
    #undef X3_256_LDW
    #undef X3_256_LDX
    #undef X3_256_U

    const int col0 = n0 + lane;
    const int col1 = n1 + lane;
    const float dc0 = (col0 < N) ? D_row[col0] : 0.0f;
    const float dc1 = (live1 && col1 < N) ? D_row[col1] : 0.0f;
    const float bc0 = (Bias != 0 && col0 < N) ? Bias[col0] : 0.0f;
    const float bc1 = (Bias != 0 && live1 && col1 < N) ? Bias[col1] : 0.0f;
    const int cbw = N * 2;

    #define X3_256_ST2(CA, DA, ROFF) if (rm0 + (ROFF) < M) { \
        if (rm0 + (ROFF) + 8 <= M) { \
            ushort _ob0[8], _ob1[8]; \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const float _sx = Sx[rm0 + (ROFF) + _r]; \
                _ob0[_r] = intel_convert_bfloat16_as_ushort(fma((float)(CA)[_r], _sx * dc0, bc0)); \
                _ob1[_r] = intel_convert_bfloat16_as_ushort(fma((float)(DA)[_r], _sx * dc1, bc1)); \
            } \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C_bf16, cbw, M, cbw, (int2)(n0, rm0 + (ROFF)), _ob0); \
            if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C_bf16, cbw, M, cbw, (int2)(n1, rm0 + (ROFF)), _ob1); \
        } else { \
            _Pragma("unroll") \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _gm = rm0 + (ROFF) + _r; \
                if (_gm < M) { \
                    const float _sx = Sx[_gm]; \
                    if (col0 < N) C_bf16[(long)_gm * N + col0] = intel_convert_bfloat16_as_ushort(fma((float)(CA)[_r], _sx * dc0, bc0)); \
                    if (live1 && col1 < N) C_bf16[(long)_gm * N + col1] = intel_convert_bfloat16_as_ushort(fma((float)(DA)[_r], _sx * dc1, bc1)); \
                } \
            } \
        } \
    }
    X3_256_ST2(c0, d0,  0); X3_256_ST2(c1, d1,  8); X3_256_ST2(c2, d2, 16); X3_256_ST2(c3, d3, 24);
    X3_256_ST2(c4, d4, 32); X3_256_ST2(c5, d5, 40); X3_256_ST2(c6, d6, 48); X3_256_ST2(c7, d7, 56);
    #undef X3_256_ST2
}
#endif // !XE_TARGET_DG2 (xebit3 256M prefill kernel)
#endif // XEBIT3_DECODE128_ONLY
#endif // XE_TARGET_DG2 dense kernels
