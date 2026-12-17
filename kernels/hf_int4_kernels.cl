// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"

// =========================================================================
// 1. IN-REGISTER 128-POINT FWHT ACROSS 16 SUBGROUP LANES (8 floats/lane)
// =========================================================================
inline void fwht128_sg16(float v[8], const int lane) {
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
    const float inv_s = 0.088388347648f; // 1 / sqrt(128)
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * inv_s;
        v[j + 4] = (a - b) * inv_s;
    }
}

// In-register 64-point FWHT across 16 subgroup lanes (4 floats/lane).  Lane
// bits are element-index bits 0..3 and j is bits 4..5, like the 128 variant.
inline void fwht64_sg16(float v[4], const int lane) {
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
    const float inv_s = 0.125f; // 1 / sqrt(64), exact in FP32
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        float a = v[j], b = v[j + 2];
        v[j]     = (a + b) * inv_s;
        v[j + 2] = (a - b) * inv_s;
    }
}

// =========================================================================
// 2. SINGLE-PASS FUSED BlockFWHT (128 or 64) + Per-Token INT8 ActQ
// =========================================================================
// Rotated blocks stay in registers across the max reduction (up to FWHT_ACTQ_CACHED per sub-group, so K <= 10240
// reads and rotates each block once). Signs and the INT8 output move as one sub-group block message per block:
// lane l, element j of a uchar block message is byte j * 16 + l, the layout of the FWHT registers.
#if defined(XE_TARGET_DG2)
// DG2 128-GRF: 2 cached blocks cover Qwen4 dense K <= 4096 with no recompute and no
// scratch spill; larger K recomputes the tail identically (same per-block FWHT/max).
#define FWHT_ACTQ_CACHED 2
#else
#define FWHT_ACTQ_CACHED 5
#endif
#define FWHT_VLOAD4 vload4
#define FWHT_VLOAD8 vload8
#define FWHT_ACTQ_BLOCK(NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, FWHT, BASE, V) {                    \
    const VEC_T raw_ = BLOCK_READ(row_in + (BASE));                                                 \
    const SVEC_T sgn_ = SIGN_READ((global const uchar*)Signs + (BASE));                             \
    _Pragma("unroll")                                                                               \
    for (int j = 0; j < (NJ); j++) {                                                                \
        (V)[j] = intel_convert_as_bfloat16_float(raw_[j]) * (float)(char)sgn_[j];                   \
    }                                                                                               \
    FWHT(V, lane);                                                                                  \
}
#define FWHT_ACTQ_STORE(NJ, BLOCK_WRITE, DST, V, INV) {                                             \
    uchar o_[NJ];                                                                                   \
    _Pragma("unroll")                                                                               \
    for (int j = 0; j < (NJ); j++) o_[j] = (uchar)(char)(int)clamp(rint((V)[j] * (INV)), -127.0f, 127.0f); \
    BLOCK_WRITE(DST, FWHT_VLOAD##NJ(0, o_));                                                             \
}

#define DEFINE_FWHT_ACTQ(NAME, NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, BLOCK_WRITE, FWHT, BLK_SHIFT)\
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* X_bf16,                                                                    \
    global const char*   Signs,                                                                     \
    global char*         X_i8,                                                                      \
    global float*        Sx,                                                                        \
    const int K                                                                                     \
) {                                                                                                 \
    local float sg_max[16];                                                                         \
                                                                                                    \
    const int m = get_group_id(0);                                                                  \
    const int lid = get_local_id(0);                                                                \
    const int sg = lid >> 4;                                                                        \
    const int lane = lid & 15;                                                                      \
    const int nblocks = K >> (BLK_SHIFT);                                                           \
                                                                                                    \
    global const ushort* row_in = X_bf16 + (long)m * K;                                             \
    float local_max = 1e-12f;                                                                       \
    float vc[FWHT_ACTQ_CACHED * (NJ)];                                                              \
                                                                                                    \
    _Pragma("unroll")                                                                               \
    for (int c = 0; c < FWHT_ACTQ_CACHED; c++) {                                                    \
        const int blk = sg + 16 * c;                                                                \
        if (blk < nblocks) {                                                                        \
            private float* v = vc + c * (NJ);                                                               \
            FWHT_ACTQ_BLOCK(NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, FWHT, blk << (BLK_SHIFT), v); \
            _Pragma("unroll")                                                                       \
            for (int j = 0; j < (NJ); j++) local_max = fmax(local_max, fabs(v[j]));                 \
        }                                                                                           \
    }                                                                                               \
    for (int blk = sg + 16 * FWHT_ACTQ_CACHED; blk < nblocks; blk += 16) {                          \
        float v[NJ];                                                                                \
        FWHT_ACTQ_BLOCK(NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, FWHT, blk << (BLK_SHIFT), v);     \
        _Pragma("unroll")                                                                           \
        for (int j = 0; j < (NJ); j++) local_max = fmax(local_max, fabs(v[j]));                     \
    }                                                                                               \
                                                                                                    \
    float sgm = sub_group_reduce_max(local_max);                                                    \
    if (lane == 0) sg_max[sg] = sgm;                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
                                                                                                    \
    float rmax = sub_group_reduce_max(sg_max[lane]);                                                \
    const float scale = rmax / 127.0f;                                                              \
    const float inv_scale = 127.0f / rmax;                                                          \
    if (lid == 0) Sx[m] = scale;                                                                    \
                                                                                                    \
    global uchar* row_out = (global uchar*)X_i8 + (long)m * K;                                      \
    _Pragma("unroll")                                                                               \
    for (int c = 0; c < FWHT_ACTQ_CACHED; c++) {                                                    \
        const int blk = sg + 16 * c;                                                                \
        if (blk < nblocks) {                                                                        \
            FWHT_ACTQ_STORE(NJ, BLOCK_WRITE, row_out + (blk << (BLK_SHIFT)), vc + c * (NJ), inv_scale);\
        }                                                                                           \
    }                                                                                               \
    for (int blk = sg + 16 * FWHT_ACTQ_CACHED; blk < nblocks; blk += 16) {                          \
        float v[NJ];                                                                                \
        FWHT_ACTQ_BLOCK(NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, FWHT, blk << (BLK_SHIFT), v);     \
        FWHT_ACTQ_STORE(NJ, BLOCK_WRITE, row_out + (blk << (BLK_SHIFT)), v, inv_scale);             \
    }                                                                                               \
}

DEFINE_FWHT_ACTQ(fused_fwht128_actq, 8, ushort8, intel_sub_group_block_read_us8, uchar8, intel_sub_group_block_read_uc8,
                 intel_sub_group_block_write_uc8, fwht128_sg16, 7)
DEFINE_FWHT_ACTQ(fused_fwht64_actq, 4, ushort4, intel_sub_group_block_read_us4, uchar4, intel_sub_group_block_read_uc4,
                 intel_sub_group_block_write_uc4, fwht64_sg16, 6)

// =========================================================================
// 2B. SINGLE-PASS FUSED BlockFWHT (128 or 64) + 16-BIT BALANCED DIGIT SPLIT
//     Writes 2*M int8 rows (row 2*m = hi, row 2*m+1 = lo in [-128, 127])
//     with xq = 256 * hi + lo in [-32639, 32639] and Sx[m] = rmax / 32639.0f.
//     Caches up to FWHT_ACTQ_CACHED rotated blocks in registers (K <= 10240
//     reads X_bf16 and rotates each block once) and uses block reads/writes
//     for Signs and X_i8 — bit-identical to the scalar 2-pass formulation.
// =========================================================================
#define FWHT_ACTQ16_STORE(NJ, BLOCK_WRITE, DST_HI, DST_LO, V, INV) {                                \
    uchar o_hi_[NJ], o_lo_[NJ];                                                                     \
    _Pragma("unroll")                                                                               \
    for (int j = 0; j < (NJ); j++) {                                                                \
        const int xq_ = (int)clamp(rint((V)[j] * (INV)), -32639.0f, 32639.0f);                      \
        const int hi_ = ((xq_ + 32896) >> 8) - 128;                                                 \
        const int lo_ = xq_ - hi_ * 256;                                                            \
        o_hi_[j] = (uchar)(char)hi_;                                                                \
        o_lo_[j] = (uchar)(char)lo_;                                                                \
    }                                                                                               \
    BLOCK_WRITE(DST_HI, FWHT_VLOAD##NJ(0, o_hi_));                                                  \
    BLOCK_WRITE(DST_LO, FWHT_VLOAD##NJ(0, o_lo_));                                                  \
}

#define DEFINE_FWHT_ACTQ16(NAME, NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, BLOCK_WRITE, FWHT, BLK_SHIFT) \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* X_bf16,                                                                    \
    global const char*   Signs,                                                                     \
    global char*         X_i8,                                                                      \
    global float*        Sx,                                                                        \
    const int K                                                                                     \
) {                                                                                                 \
    local float sg_max[16];                                                                         \
                                                                                                    \
    const int m = get_group_id(0);                                                                  \
    const int lid = get_local_id(0);                                                                \
    const int sg = lid >> 4;                                                                        \
    const int lane = lid & 15;                                                                      \
    const int nblocks = K >> (BLK_SHIFT);                                                           \
                                                                                                    \
    global const ushort* row_in = X_bf16 + (long)m * K;                                             \
    float local_max = 0.0f;                                                                         \
    float vc[FWHT_ACTQ_CACHED * (NJ)];                                                              \
                                                                                                    \
    _Pragma("unroll")                                                                               \
    for (int c = 0; c < FWHT_ACTQ_CACHED; c++) {                                                    \
        const int blk = sg + 16 * c;                                                                \
        if (blk < nblocks) {                                                                        \
            private float* v = vc + c * (NJ);                                                       \
            FWHT_ACTQ_BLOCK(NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, FWHT, blk << (BLK_SHIFT), v); \
            _Pragma("unroll")                                                                       \
            for (int j = 0; j < (NJ); j++) local_max = fmax(local_max, fabs(v[j]));                 \
        }                                                                                           \
    }                                                                                               \
    for (int blk = sg + 16 * FWHT_ACTQ_CACHED; blk < nblocks; blk += 16) {                          \
        float v[NJ];                                                                                \
        FWHT_ACTQ_BLOCK(NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, FWHT, blk << (BLK_SHIFT), v);     \
        _Pragma("unroll")                                                                           \
        for (int j = 0; j < (NJ); j++) local_max = fmax(local_max, fabs(v[j]));                     \
    }                                                                                               \
                                                                                                    \
    float sgm = sub_group_reduce_max(local_max);                                                    \
    if (lane == 0) sg_max[sg] = sgm;                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
                                                                                                    \
    float rmax = sub_group_reduce_max(sg_max[lane]);                                                \
    const float scale = (rmax > 1e-30f) ? (rmax / 32639.0f) : 0.0f;                                 \
    const float inv_scale = (rmax > 1e-30f) ? (32639.0f / rmax) : 0.0f;                             \
    if (lid == 0) Sx[m] = scale;                                                                    \
                                                                                                    \
    global uchar* row_hi = (global uchar*)X_i8 + (long)(2 * m) * K;                                 \
    global uchar* row_lo = (global uchar*)X_i8 + (long)(2 * m + 1) * K;                             \
    _Pragma("unroll")                                                                               \
    for (int c = 0; c < FWHT_ACTQ_CACHED; c++) {                                                    \
        const int blk = sg + 16 * c;                                                                \
        if (blk < nblocks) {                                                                        \
            const int base = blk << (BLK_SHIFT);                                                    \
            FWHT_ACTQ16_STORE(NJ, BLOCK_WRITE, row_hi + base, row_lo + base, vc + c * (NJ), inv_scale); \
        }                                                                                           \
    }                                                                                               \
    for (int blk = sg + 16 * FWHT_ACTQ_CACHED; blk < nblocks; blk += 16) {                          \
        const int base = blk << (BLK_SHIFT);                                                        \
        float vq[NJ];                                                                               \
        FWHT_ACTQ_BLOCK(NJ, VEC_T, BLOCK_READ, SVEC_T, SIGN_READ, FWHT, base, vq);                  \
        FWHT_ACTQ16_STORE(NJ, BLOCK_WRITE, row_hi + base, row_lo + base, vq, inv_scale);            \
    }                                                                                               \
}

DEFINE_FWHT_ACTQ16(fused_fwht128_actq16, 8, ushort8, intel_sub_group_block_read_us8, uchar8, intel_sub_group_block_read_uc8,
                   intel_sub_group_block_write_uc8, fwht128_sg16, 7)
DEFINE_FWHT_ACTQ16(fused_fwht64_actq16, 4, ushort4, intel_sub_group_block_read_us4, uchar4, intel_sub_group_block_read_uc4,
                   intel_sub_group_block_write_uc4, fwht64_sg16, 6)

// =========================================================================
// 3. BIT-EXACT SWAR 4-WEIGHT-AT-ONCE IN-REGISTER UNPACK + SAFE U LOAD
// =========================================================================
inline int swar_unpack_4(const uint nib4, const uint u, const uint y_lo, const uint y_inv) {
    const uint prod = nib4 * u;
    return as_int(((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u));
}

inline int8 unpack_k32_s8(
    const uint w0, const uint w1, const uint w2, const uint w3,
    const uint u0, const uint u1
) {
    const uint y0_lo  = ((8u * u0) & 0x7Fu) * 0x01010101u;
    const uint y0_inv = (~(8u * u0))        * 0x01010101u;
    const uint y1_lo  = ((8u * u1) & 0x7Fu) * 0x01010101u;
    const uint y1_inv = (~(8u * u1))        * 0x01010101u;
    return (int8)(
        swar_unpack_4( w0       & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        swar_unpack_4((w0 >> 4) & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        swar_unpack_4( w1       & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        swar_unpack_4((w1 >> 4) & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        swar_unpack_4( w2       & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        swar_unpack_4((w2 >> 4) & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        swar_unpack_4( w3       & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        swar_unpack_4((w3 >> 4) & 0x0F0F0F0Fu, u1, y1_lo, y1_inv)
    );
}

inline uint load_u4_safe(global const ushort* U_packed, const int kb, const int N, const int n0, const int lane) {
    if (n0 + 16 <= N) {
        return (uint)intel_sub_group_block_read_us(U_packed + (long)kb * N + n0);
    }
    const int col = n0 + lane;
    return (col < N) ? (uint)U_packed[(long)kb * N + col] : 0u;
}

// =========================================================================
// 4A. TALL-M STREAMING-A FUSED HF-INT4-G16 -> XMX DPAS KERNEL (SAFE OOB!)
// =========================================================================
#define DEFINE_HF_DPAS_TALL(NAME, SG_M, WG_M, WG_N, PF, PANEL_N)                                 \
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
    int gx = get_group_id(0), gy = get_group_id(1);                                              \
    if (PANEL_N > 1) {                                                                           \
        const int nx = get_num_groups(0), ny = get_num_groups(1);                                \
        const int flat = gy * nx + gx;                                                           \
        const int blk = flat / ((PANEL_N) * ny);                                                 \
        const int rem = flat % ((PANEL_N) * ny);                                                 \
        const int x0 = blk * (PANEL_N);                                                          \
        const int pw = min((PANEL_N), nx - x0);                                                  \
        gy = rem / pw; gx = x0 + (rem % pw);                                                     \
    }                                                                                            \
    const int m0 = (gy * (WG_M) + (sg % (WG_M))) * (SG_M);                                       \
    const int n0 = (gx * (WG_N) + (sg / (WG_M))) * 16;                                           \
    if (m0 >= M || n0 >= N) return;                                                              \
                                                                                                 \
    int8 acc[(SG_M) / 8];                                                                        \
    _Pragma("unroll")                                                                            \
    for (int i = 0; i < (SG_M) / 8; i++) acc[i] = (int8)(0);                                     \
                                                                                                 \
    const int n_kb = K >> 6;                                                                     \
    for (int kb = 0; kb < n_kb; kb++) {                                                          \
        if (PF > 0 && kb + PF < n_kb) {                                                          \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                       \
                (global void*)W_packed, N * 4, K >> 3, N * 4, (int2)(n0, (kb + PF) * 8));        \
            _Pragma("unroll")                                                                    \
            for (int r = 0; r < (SG_M) / 32; r++)                                                \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c(                                  \
                    (global void*)A_i8, K, M, K, (int2)((kb + PF) * 32, m0 + 32 * r));           \
        }                                                                                        \
        uint w[8];                                                                               \
        intel_sub_group_2d_block_read_32b_8r16x1c(                                               \
            (global void*)W_packed, N * 4, K >> 3, N * 4, (int2)(n0, kb * 8), w);                \
        const uint u4 = load_u4_safe(U_packed, kb, N, n0, lane);                                 \
        const int8 b0 = unpack_k32_s8(w[0], w[1], w[2], w[3], (u4 & 0xFu) + 1u, ((u4 >> 4) & 0xFu) + 1u); \
        const int8 b1 = unpack_k32_s8(w[4], w[5], w[6], w[7], ((u4 >> 8) & 0xFu) + 1u, ((u4 >> 12) & 0xFu) + 1u); \
        _Pragma("unroll")                                                                        \
        for (int r = 0; r < (SG_M) / 32; r++) {                                                  \
            ushort ab[64];                                                                       \
            intel_sub_group_2d_block_read_16b_32r16x2c(                                          \
                (global void*)A_i8, K, M, K, (int2)(kb * 32, m0 + 32 * r), ab);                  \
            _Pragma("unroll")                                                                    \
            for (int q = 0; q < 4; q++) {                                                        \
                acc[r * 4 + q] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[q * 8])),      b0, acc[r * 4 + q]); \
                acc[r * 4 + q] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32 + q * 8])), b1, acc[r * 4 + q]); \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
                                                                                                 \
    const int col = n0 + lane;                                                                   \
    const float dc = (col < N) ? D_row[col] : 0.0f;                                              \
    if (dump_i32 == 2) {                                                                         \
        const float bc2 = (Bias != 0 && col < N) ? Bias[col] : -0.0f;                            \
        if (col < N) {                                                                           \
            const int M_orig = M >> 1;                                                           \
            _Pragma("unroll")                                                                    \
            for (int i = 0; i < (SG_M) / 8; i++) {                                               \
                _Pragma("unroll")                                                                \
                for (int r = 0; r < 4; r++) {                                                    \
                    const int orow = (m0 >> 1) + 4 * i + r;                                      \
                    if (orow < M_orig) {                                                         \
                        const long comb64 = ((long)acc[i][2 * r] << 8)                           \
                            + (long)acc[i][2 * r + 1];                                           \
                        const float fv = fma((float)comb64, Sx[orow] * dc, bc2);                 \
                        C_bf16[(long)orow * N + col] = intel_convert_bfloat16_as_ushort(fv);     \
                    }                                                                            \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
        return;                                                                                  \
    }                                                                                            \
    const float bc = (Bias != 0 && col < N) ? Bias[col] : 0.0f;                                              \
    _Pragma("unroll")                                                                            \
    for (int i = 0; i < (SG_M) / 8; i++) {                                                       \
        float8 sx_v;                                                                             \
        _Pragma("unroll")                                                                        \
        for (int r = 0; r < 8; r++) {                                                            \
            const int row = m0 + 8 * i + r;                                                      \
            sx_v[r] = (row < M) ? Sx[row] : 0.0f;                                                \
        }                                                                                        \
        if (dump_i32 && col < N) {                                                               \
            _Pragma("unroll")                                                                    \
            for (int r = 0; r < 8; r++) {                                                        \
                const int row = m0 + 8 * i + r;                                                  \
                if (row < M) C_i32[(long)row * N + col] = acc[i][r];                             \
            }                                                                                    \
        }                                                                                        \
        float8 fv = convert_float8(acc[i]) * (sx_v * dc) + bc;                                   \
        ushort8 out_bf;                                                                          \
        _Pragma("unroll")                                                                        \
        for (int r = 0; r < 8; r++) out_bf[r] = intel_convert_bfloat16_as_ushort(fv[r]);         \
        if (n0 + 16 <= N && m0 + 8 * i + 8 <= M) {                                               \
            intel_sub_group_2d_block_write_16b_8r16x1c(                                          \
                (global void*)C_bf16, N * 2, M, N * 2, (int2)(n0, m0 + 8 * i), (private ushort*)&out_bf); \
        } else if (col < N) {                                                                    \
            _Pragma("unroll")                                                                    \
            for (int r = 0; r < 8; r++) {                                                        \
                const int row = m0 + 8 * i + r;                                                  \
                if (row < M) C_bf16[(long)row * N + col] = out_bf[r];                            \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

// =========================================================================
// 4C. HARDENED SMALL-M (M=8, 16, 32) WITH PREDICATED ACTIVE GUARD!
//     ZERO early return before barrier(CLK_LOCAL_MEM_FENCE) -> deadlock-free
//     for ALL arbitrary M, N, K shapes (even N % 32 != 0)!
// =========================================================================
#define DEFINE_HF_DPAS_SMALLM_SLM(NAME, SG_M, K_SPLIT, WG_N)                                     \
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
                                                                                                 \
    int8 acc[(SG_M) / 8];                                                                        \
    _Pragma("unroll") for (int i = 0; i < (SG_M) / 8; i++) acc[i] = (int8)(0);                   \
                                                                                                 \
    if (active) {                                                                                \
        const int n_kb = K >> 6;                                                                 \
        for (int kb = ks; kb < n_kb; kb += (K_SPLIT)) {                                          \
            if (kb + 2 * (K_SPLIT) < n_kb) {                                                     \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                   \
                    (global void*)W_packed, N * 4, K >> 3, N * 4, (int2)(n0, (kb + 2*(K_SPLIT)) * 8)); \
            }                                                                                    \
            uint w[8];                                                                           \
            intel_sub_group_2d_block_read_32b_8r16x1c(                                           \
                (global void*)W_packed, N * 4, K >> 3, N * 4, (int2)(n0, kb * 8), w);            \
            const uint u4 = load_u4_safe(U_packed, kb, N, n0, lane);                             \
            const int8 b0 = unpack_k32_s8(w[0], w[1], w[2], w[3], (u4 & 0xFu) + 1u, ((u4 >> 4) & 0xFu) + 1u); \
            const int8 b1 = unpack_k32_s8(w[4], w[5], w[6], w[7], ((u4 >> 8) & 0xFu) + 1u, ((u4 >> 12) & 0xFu) + 1u); \
            _Pragma("unroll")                                                                    \
            for (int i = 0; i < (SG_M) / 8; i++) {                                               \
                ushort a_buf[16];                                                                \
                intel_sub_group_2d_block_read_16b_8r16x2c(                                       \
                    (global void*)A_i8, K, M, K, (int2)(kb * 32, m0 + 8 * i), a_buf);            \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[0])), b0, acc[i]); \
                acc[i] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a_buf[8])), b1, acc[i]); \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
    _Pragma("unroll")                                                                            \
    for (int i = 0; i < (SG_M) / 8; i++)                                                         \
        _Pragma("unroll")                                                                        \
        for (int r = 0; r < 8; r++) slm_acc[ks][wn][8 * i + r][lane] = acc[i][r];                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                \
    if (ks == 0 && active) {                                                                     \
        const int col = n0 + lane;                                                               \
        const float dc = (col < N) ? D_row[col] : 0.0f;                                          \
        if (dump_i32 == 2) {                                                                     \
            const float bc2 = (Bias != 0 && col < N) ? Bias[col] : -0.0f;                        \
            if (col < N) {                                                                       \
                const int M_orig = M >> 1;                                                       \
                _Pragma("unroll")                                                                \
                for (int i = 0; i < (SG_M) / 8; i++) {                                           \
                    _Pragma("unroll")                                                            \
                    for (int r = 0; r < 4; r++) {                                                \
                        const int orow = (m0 >> 1) + 4 * i + r;                                  \
                        if (orow < M_orig) {                                                     \
                            int s_hi = 0, s_lo = 0;                                              \
                            _Pragma("unroll")                                                    \
                            for (int k = 0; k < (K_SPLIT); k++) {                                \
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
        const float bc = (Bias != 0 && col < N) ? Bias[col] : 0.0f;                                          \
        _Pragma("unroll")                                                                        \
        for (int i = 0; i < (SG_M) / 8; i++) {                                                   \
            int8 tot = (int8)(0);                                                                \
            _Pragma("unroll")                                                                    \
            for (int r = 0; r < 8; r++) {                                                        \
                int s = 0;                                                                       \
                _Pragma("unroll")                                                                \
                for (int k = 0; k < (K_SPLIT); k++) s += slm_acc[k][wn][8 * i + r][lane];        \
                tot[r] = s;                                                                      \
                if (dump_i32 && col < N && (m0 + 8 * i + r) < M)                                 \
                    C_i32[(long)(m0 + 8 * i + r) * N + col] = s;                                 \
            }                                                                                    \
            float8 sx_v;                                                                         \
            _Pragma("unroll")                                                                    \
            for (int r = 0; r < 8; r++) sx_v[r] = (m0 + 8 * i + r < M) ? Sx[m0 + 8 * i + r] : 0.0f; \
            float8 fv = convert_float8(tot) * (sx_v * dc) + bc;                                  \
            ushort8 out_bf;                                                                      \
            _Pragma("unroll")                                                                    \
            for (int r = 0; r < 8; r++) out_bf[r] = intel_convert_bfloat16_as_ushort(fv[r]);     \
            if (n0 + 16 <= N && m0 + 8 * i + 8 <= M) {                                           \
                intel_sub_group_2d_block_write_16b_8r16x1c(                                      \
                    (global void*)C_bf16, N * 2, M, N * 2, (int2)(n0, m0 + 8 * i), (private ushort*)&out_bf); \
            } else if (col < N) {                                                                \
                _Pragma("unroll")                                                                \
                for (int r = 0; r < 8; r++) {                                                    \
                    const int row = m0 + 8 * i + r;                                              \
                    if (row < M) C_bf16[(long)row * N + col] = out_bf[r];                        \
                }                                                                                \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_HF_DPAS_SMALLM_SLM(hf_dpas_m8_sk4,       8, 4, 2)
DEFINE_HF_DPAS_SMALLM_SLM(hf_dpas_m8_sk8_wgn1,  8, 8, 1)
DEFINE_HF_DPAS_SMALLM_SLM(hf_dpas_m16_sk4,     16, 4, 2)
DEFINE_HF_DPAS_SMALLM_SLM(hf_dpas_m16_sk8_wgn1,16, 8, 1)
DEFINE_HF_DPAS_SMALLM_SLM(hf_dpas_m32_sk4,     32, 4, 2)
DEFINE_HF_DPAS_SMALLM_SLM(hf_dpas_m32_sk8_wgn1,32, 8, 1)
DEFINE_HF_DPAS_TALL(hf_dpas_m64_n16,       64, 1,  8, 2, 8)
DEFINE_HF_DPAS_TALL(hf_dpas_m64_n16_wg16,  64, 1, 16, 2, 8)
#ifndef HF_INT4_DECODE128_ONLY
DEFINE_HF_DPAS_TALL(hf_dpas_m128_n16,     128, 1, 16, 2, 8)
DEFINE_HF_DPAS_TALL(hf_dpas_m128_n16_wg8, 128, 1,  8, 2, 8)

// =========================================================================
// 4C. HIGH-OCCUPANCY 256Mx256N (Local=512) / 128Mx256N (Local=256) W4A8 XMX
//     PREFILL KERNEL (64Mx32N/SG, 256-GRF, ~222 GRF peak, 0-spill!)
//     - Value-returning 2D block reads (zero staging GRF copies before DPAS)
//     - 3-op 16-bit-scale SWAR unpack (dword x word mul, bit-exact with swar_unpack_4)
//     - 4x L1 W sharing across M-SGs (Local=512) + 8x L1 A sharing + PANEL_N=8 L2 swizzle
//     - Deduplicated prefetches (only M-SG 0 prefetches W, only N-SG 0 prefetches A)
//     - Handles arbitrary M, any N % 16 == 0 (including odd N/16), any K % 64 == 0
// =========================================================================
typedef ushort hf_ushort64 __attribute__((ext_vector_type(64)));
#if !defined(XE_TARGET_DG2)
hf_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif
#if !defined(XE_TARGET_DG2)
uint8       __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif

inline int hf_s8_from_u4(const uint nib4, const ushort u) {
    return as_int((nib4 * (uint)u + (0x80808080u - (uint)u * 0x08080808u)) ^ 0x80808080u);
}

inline int8 hf_unpack_k32_s8_us(const uint w0, const uint w1, const uint w2, const uint w3, const ushort u0, const ushort u1) {
    return (int8)(
        hf_s8_from_u4( w0       & 0x0F0F0F0Fu, u0), hf_s8_from_u4((w0 >> 4) & 0x0F0F0F0Fu, u0),
        hf_s8_from_u4( w1       & 0x0F0F0F0Fu, u0), hf_s8_from_u4((w1 >> 4) & 0x0F0F0F0Fu, u0),
        hf_s8_from_u4( w2       & 0x0F0F0F0Fu, u1), hf_s8_from_u4((w2 >> 4) & 0x0F0F0F0Fu, u1),
        hf_s8_from_u4( w3       & 0x0F0F0F0Fu, u1), hf_s8_from_u4((w3 >> 4) & 0x0F0F0F0Fu, u1)
    );
}

inline ushort2 hf_load_u4x2_safe(global const ushort* row, const int N, const int n0, const int lane) {
    if (n0 + 32 <= N) return intel_sub_group_block_read_us2(row + n0);
    const int c0 = n0 + lane, c1 = c0 + 16;
    return (ushort2)((c0 < N) ? row[c0] : (ushort)0, (c1 < N) ? row[c1] : (ushort)0);
}

#if !defined(XE_TARGET_DG2) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void hf_dpas_m256_n256(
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

    const int n_kb = K >> 6;
    const int k8   = K >> 3;
    const int w_bw = N * 4;

    if ((sg >> 3) == 0) {
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, k8, w_bw, (int2)(n0,      0));
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, k8, w_bw, (int2)(n1_safe, 0));
        if (n_kb > 1) {
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, k8, w_bw, (int2)(n0,      8));
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, k8, w_bw, (int2)(n1_safe, 8));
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

    #define HF_256_U(V, S) (ushort)((((V) >> (S)) & (ushort)0xF) + (ushort)1)
    #define HF_256_LDX(KB, ROW) \
        __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)A_i8, K - 1, M - 1, K - 1, (int2)((KB) * 32, (ROW)))
    #define HF_256_LDW(COL, KB) \
        __builtin_IB_subgroup_block_read_flat_u32_m8k16v1((long)W_packed, w_bw - 1, k8 - 1, w_bw - 1, (int2)((COL), (KB) * 8))
    #define HF_256_MM(XB, RB, B0, B1, A0, A1) { \
        const short8 _a = as_short8(__builtin_shufflevector((XB), (XB), 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
                                    8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)); \
        A0 = intel_sub_group_i8_i8_matrix_mad_k32(_a, (B0), A0); \
        A1 = intel_sub_group_i8_i8_matrix_mad_k32(_a, (B1), A1); \
    }
    #define HF_256_GRP(XB, KH, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) \
        HF_256_MM(XB, (KH) + 0, B0, B1, A0, E0); \
        HF_256_MM(XB, (KH) + 1, B0, B1, A1, E1); \
        HF_256_MM(XB, (KH) + 2, B0, B1, A2, E2); \
        HF_256_MM(XB, (KH) + 3, B0, B1, A3, E3);

    global const ushort* u_row = U_packed;
    for (int kb = 0; kb < n_kb; ++kb) {
        if (kb + 2 < n_kb) {
            if ((sg >> 3) == 0) {
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, k8, w_bw, (int2)(n0,      (kb + 2) * 8));
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_packed, w_bw, k8, w_bw, (int2)(n1_safe, (kb + 2) * 8));
            }
            if ((sg & 7) == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)((kb + 2) * 32, rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)((kb + 2) * 32, rm0 + 32));
            }
        }
        const hf_ushort64 x0 = HF_256_LDX(kb, rm0);
        const hf_ushort64 x1 = HF_256_LDX(kb, rm0 + 32);
        const uint8 wa = HF_256_LDW(n0, kb);
        const uint8 wb = HF_256_LDW(n1_safe, kb);
        const ushort2 u2 = hf_load_u4x2_safe(u_row, N, n0, lane);
        u_row += N;
        const ushort ua = u2.x, ub = u2.y;
        {
            const int8 b0 = hf_unpack_k32_s8_us(wa.s0, wa.s1, wa.s2, wa.s3, HF_256_U(ua, 0), HF_256_U(ua, 4));
            const int8 b1 = hf_unpack_k32_s8_us(wb.s0, wb.s1, wb.s2, wb.s3, HF_256_U(ub, 0), HF_256_U(ub, 4));
            HF_256_GRP(x0, 0, b0, b1, c0, c1, c2, c3, d0, d1, d2, d3);
            HF_256_GRP(x1, 0, b0, b1, c4, c5, c6, c7, d4, d5, d6, d7);
        }
        {
            const int8 b0 = hf_unpack_k32_s8_us(wa.s4, wa.s5, wa.s6, wa.s7, HF_256_U(ua, 8), HF_256_U(ua, 12));
            const int8 b1 = hf_unpack_k32_s8_us(wb.s4, wb.s5, wb.s6, wb.s7, HF_256_U(ub, 8), HF_256_U(ub, 12));
            HF_256_GRP(x0, 4, b0, b1, c0, c1, c2, c3, d0, d1, d2, d3);
            HF_256_GRP(x1, 4, b0, b1, c4, c5, c6, c7, d4, d5, d6, d7);
        }
    }
    #undef HF_256_GRP
    #undef HF_256_MM
    #undef HF_256_LDW
    #undef HF_256_LDX
    #undef HF_256_U

    const int col0 = n0 + lane;
    const int col1 = n1 + lane;
    const float dc0 = (col0 < N) ? D_row[col0] : 0.0f;
    const float dc1 = (live1 && col1 < N) ? D_row[col1] : 0.0f;
    const float bc0 = (Bias != 0 && col0 < N) ? Bias[col0] : 0.0f;
    const float bc1 = (Bias != 0 && live1 && col1 < N) ? Bias[col1] : 0.0f;
    const int cbw = N * 2;

    #define HF_256_ST2(CA, DA, ROFF) if (rm0 + (ROFF) < M) { \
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
    HF_256_ST2(c0, d0,  0); HF_256_ST2(c1, d1,  8); HF_256_ST2(c2, d2, 16); HF_256_ST2(c3, d3, 24);
    HF_256_ST2(c4, d4, 32); HF_256_ST2(c5, d5, 40); HF_256_ST2(c6, d6, 48); HF_256_ST2(c7, d7, 56);
    #undef HF_256_ST2
}
#endif // !XE_TARGET_DG2
#endif // HF_INT4_DECODE128_ONLY

// =========================================================================
// 6. HARDENED M=1..4 FUSED IN-REGISTER FWHT-128 + HF-INT4-G16 DECODE
// =========================================================================
#define HF_DECODE_BODY(M_VAL, NJ, VEC_T, BLOCK_READ, FWHT, BLK_SHIFT, TO_OUT)                       \
    const int n0 = get_group_id(0) * 32;                                                            \
    const int sg = get_sub_group_id();                                                              \
    const int lane = get_sub_group_local_id();                                                      \
    if (n0 >= N) return;                                                                            \
    const bool has1 = (n0 + 16 < N);                                                                \
                                                                                                    \
    const int n_blk = K >> (BLK_SHIFT);                                                             \
    float acc0[M_VAL], acc1[M_VAL];                                                                 \
    _Pragma("unroll") for (int m = 0; m < M_VAL; m++) { acc0[m] = 0.0f; acc1[m] = 0.0f; }           \
                                                                                                    \
    for (int blk = sg; blk < n_blk; blk += 8) {                                                     \
        const int base = blk << (BLK_SHIFT);                                                        \
        float xv[M_VAL][NJ];                                                                        \
        float sgn[NJ];                                                                              \
        _Pragma("unroll") for (int j = 0; j < (NJ); j++) sgn[j] = (float)Signs[base + j * 16 + lane]; \
        _Pragma("unroll") for (int m = 0; m < M_VAL; m++) {                                         \
            VEC_T xraw = BLOCK_READ(X_base + (long)m * K + base);                                   \
            _Pragma("unroll") for (int j = 0; j < (NJ); j++)                                        \
                xv[m][j] = intel_convert_as_bfloat16_float(xraw[j]) * sgn[j];                       \
            FWHT(xv[m], lane);                                                                      \
        }                                                                                           \
        _Pragma("unroll") for (int h = 0; h < (NJ) / 4; h++) {                                      \
            const int kb = blk * ((NJ) / 4) + h;                                                    \
            uint w0[8], w1[8];                                                                      \
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W_base, N*4, K>>3, N*4, (int2)(n0,      kb*8), w0); \
            if (has1) {                                                                             \
                intel_sub_group_2d_block_read_32b_8r16x1c((global void*)W_base, N*4, K>>3, N*4, (int2)(n0 + 16, kb*8), w1); \
            } else {                                                                                \
                _Pragma("unroll") for (int j = 0; j < 8; j++) w1[j] = 0u;                           \
            }                                                                                       \
            const uint u4_0 = load_u4_safe(U_base, kb, N, n0, lane);                                \
            const uint u4_1 = has1 ? load_u4_safe(U_base, kb, N, n0 + 16, lane) : 0u;               \
            _Pragma("unroll") for (int g4 = 0; g4 < 4; g4++) {                                      \
                const float ug0 = (float)(((u4_0 >> (4 * g4)) & 0xFu) + 1u);                        \
                const float ug1 = (float)(((u4_1 >> (4 * g4)) & 0xFu) + 1u);                        \
                const uint wa0 = w0[2 * g4], wb0 = w0[2 * g4 + 1];                                  \
                const uint wa1 = w1[2 * g4], wb1 = w1[2 * g4 + 1];                                  \
                _Pragma("unroll") for (int m = 0; m < M_VAL; m++) {                                 \
                    const float xl = xv[m][h * 4 + g4];                                             \
                    const float xsum = sub_group_reduce_add(xl);                                    \
                    float s0 = -8.0f * xsum, s1 = -8.0f * xsum;                                     \
                    float xb;                                                                       \
                    xb = sub_group_broadcast(xl,  0); s0 = fma(xb, (float)( wa0        & 0xFu), s0); s1 = fma(xb, (float)( wa1        & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  1); s0 = fma(xb, (float)((wa0 >>  8) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >>  8) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  2); s0 = fma(xb, (float)((wa0 >> 16) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 16) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  3); s0 = fma(xb, (float)((wa0 >> 24) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 24) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  4); s0 = fma(xb, (float)((wa0 >>  4) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >>  4) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  5); s0 = fma(xb, (float)((wa0 >> 12) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 12) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  6); s0 = fma(xb, (float)((wa0 >> 20) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 20) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  7); s0 = fma(xb, (float)((wa0 >> 28) & 0xFu), s0); s1 = fma(xb, (float)((wa1 >> 28) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  8); s0 = fma(xb, (float)( wb0        & 0xFu), s0); s1 = fma(xb, (float)( wb1        & 0xFu), s1); \
                    xb = sub_group_broadcast(xl,  9); s0 = fma(xb, (float)((wb0 >>  8) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >>  8) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl, 10); s0 = fma(xb, (float)((wb0 >> 16) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 16) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl, 11); s0 = fma(xb, (float)((wb0 >> 24) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 24) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl, 12); s0 = fma(xb, (float)((wb0 >>  4) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >>  4) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl, 13); s0 = fma(xb, (float)((wb0 >> 12) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 12) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl, 14); s0 = fma(xb, (float)((wb0 >> 20) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 20) & 0xFu), s1); \
                    xb = sub_group_broadcast(xl, 15); s0 = fma(xb, (float)((wb0 >> 28) & 0xFu), s0); s1 = fma(xb, (float)((wb1 >> 28) & 0xFu), s1); \
                    acc0[m] = fma(s0, ug0, acc0[m]);                                                \
                    acc1[m] = fma(s1, ug1, acc1[m]);                                                \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
    _Pragma("unroll") for (int m = 0; m < M_VAL; m++) {                                             \
        slm_part[sg][m][0][lane] = acc0[m];                                                         \
        slm_part[sg][m][1][lane] = acc1[m];                                                         \
    }                                                                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
    if (sg == 0) {                                                                                  \
        const int c0 = n0 + lane, c1 = n0 + 16 + lane;                                              \
        const float d0 = (c0 < N) ? D_base[c0] : 0.0f, b0 = (B_base != 0 && c0 < N) ? B_base[c0] : -0.0f; \
        const float d1 = (c1 < N) ? D_base[c1] : 0.0f, b1 = (B_base != 0 && c1 < N) ? B_base[c1] : -0.0f; \
        _Pragma("unroll") for (int m = 0; m < M_VAL; m++) {                                         \
            float t0 = 0.0f, t1 = 0.0f;                                                             \
            _Pragma("unroll") for (int s = 0; s < 8; s++) {                                         \
                t0 += slm_part[s][m][0][lane]; t1 += slm_part[s][m][1][lane];                       \
            }                                                                                       \
            if (c0 < N) C_base[(long)m * N + c0] = TO_OUT(fma(t0, d0, b0));                         \
            if (c1 < N) C_base[(long)m * N + c1] = TO_OUT(fma(t1, d1, b1));                         \
        }                                                                                           \
    }

#define HF_BF16_OUT(v) intel_convert_bfloat16_as_ushort(v)
#define HF_F32_OUT(v) (v)

#define DEFINE_HF_DECODE_FUSED(NAME, M_VAL, NJ, VEC_T, BLOCK_READ, FWHT, BLK_SHIFT)                 \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* X_base,                                                                    \
    global const char*   Signs,                                                                     \
    global const uint*   W_base,                                                                    \
    global const ushort* U_base,                                                                    \
    global const float*  D_base,                                                                    \
    global const float*  B_base,                                                                    \
    global ushort*       C_base,                                                                    \
    const int N, const int K                                                                        \
) {                                                                                                 \
    local float slm_part[8][M_VAL][2][16];                                                          \
    HF_DECODE_BODY(M_VAL, NJ, VEC_T, BLOCK_READ, FWHT, BLK_SHIFT, HF_BF16_OUT)                      \
}

DEFINE_HF_DECODE_FUSED(hf_decode_fused_m1, 1, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_m2, 2, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_m3, 3, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_m4, 4, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_m5, 5, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_m6, 6, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_m7, 7, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_m8, 8, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_had64_m1, 1, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_had64_m2, 2, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_had64_m3, 3, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_had64_m4, 4, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_had64_m5, 5, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_had64_m6, 6, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_had64_m7, 7, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6)
DEFINE_HF_DECODE_FUSED(hf_decode_fused_had64_m8, 8, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6)

// =========================================================================
// 6B. GROUPED ROUTED-EXPERT (MoE) W4A16 PAIR KERNEL
//     One work-group row per (token, slot) pair p = get_group_id(1).  The pair
//     reads input row p / in_div and the packed weights of expert Ids[p] from
//     3D [E, K/8, N] storage.  Routing is read on the device, so the launch
//     shape is independent of which experts were picked (graph-replay safe).
//     An expert id outside [0, E) writes zeros.  That branch is uniform for the
//     whole work-group, so no barrier is skipped by only part of it.
// =========================================================================
#define DEFINE_HF_MOE_PAIR(NAME, NJ, VEC_T, BLOCK_READ, FWHT, BLK_SHIFT, OUT_T, TO_OUT)             \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* X,                                                                         \
    global const char*   Signs,                                                                     \
    global const uint*   W,                                                                         \
    global const ushort* U,                                                                         \
    global const float*  D,                                                                         \
    global const float*  Bias,                                                                      \
    global const int*    Ids,                                                                       \
    global OUT_T*        C,                                                                         \
    const int N, const int K, const int E, const int in_div                                         \
) {                                                                                                 \
    local float slm_part[8][1][2][16];                                                              \
    const int p = get_group_id(1);                                                                  \
    const int e = Ids[p];                                                                           \
    global OUT_T* C_base = C + (long)p * N;                                                         \
    if (e < 0 || e >= E) {                                                                          \
        const int col = get_group_id(0) * 32 + get_local_id(0);                                     \
        if (get_local_id(0) < 32 && col < N) C_base[col] = (OUT_T)0;                                \
        return;                                                                                     \
    }                                                                                               \
    global const ushort* X_base = X + (long)(p / in_div) * K;                                       \
    global const uint*   W_base = W + (long)e * (K >> 3) * N;                                       \
    global const ushort* U_base = U + (long)e * (K >> 6) * N;                                       \
    global const float*  D_base = D + (long)e * N;                                                  \
    global const float*  B_base = (Bias != 0) ? Bias + (long)e * N : Bias;                          \
    HF_DECODE_BODY(1, NJ, VEC_T, BLOCK_READ, FWHT, BLK_SHIFT, TO_OUT)                               \
}

DEFINE_HF_MOE_PAIR(hf_moe_pair_had128_bf16, 8, ushort8, intel_sub_group_block_read_us8, fwht128_sg16, 7, ushort, HF_BF16_OUT)
DEFINE_HF_MOE_PAIR(hf_moe_pair_had64_bf16, 4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16, 6, ushort, HF_BF16_OUT)

// =========================================================================
// 6C. GROUPED-BY-EXPERT W4A16 (MoE PREFILL)
//     The same math as the pair kernel, with the routed pairs bucketed by
//     expert on the device so one work-group reads and unpacks an expert's
//     weight panel once for up to HF_MOE_TILE_ROWS token rows.  Per output
//     row the operation sequence is the pair kernel's: the same FWHT, the same
//     16-wide FMA chain, the same eight per-subgroup partials in K order, the
//     same reduction and epilogue.  Results are bit-identical to it, wherever
//     a pair lands in a tile.  Every launch shape depends only on
//     (pairs, E, N, K).  Integer atomics order the buckets; no output is ever
//     accumulated atomically.
// =========================================================================
inline int hf_moe_bucket_of(const int e, const int E) {
    return (e >= 0 && e < E) ? e : E;  // bucket E: out-of-range ids
}

kernel void hf_moe_bucket_zero(global int* Counts, const int B) {
    const int b = get_global_id(0);
    if (b < B) Counts[b] = 0;
}

kernel void hf_moe_bucket_count(global const int* Ids, volatile global int* Counts, const int E, const int P) {
    const int p = get_global_id(0);
    if (p < P) atomic_inc(&Counts[hf_moe_bucket_of(Ids[p], E)]);
}

// Parallel 256-lane exclusive scan in place (Counts becomes each bucket's write cursor)
// and one (bucket, start, length) descriptor per tile. Bit-identical to the 1-thread scan.
// Grid: (1, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void hf_moe_bucket_scan(global int* Counts, global int* Tiles, global int* NTiles,
                               const int B, const int ROWS) {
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
        const int b = base + lid;
        const int c = (b < B) ? Counts[b] : 0;
        const int t = (c + ROWS - 1) / ROWS;
        const int c_in = sub_group_scan_inclusive_add(c);
        const int t_in = sub_group_scan_inclusive_add(t);
        if (lane == 15) { sg_c[sg] = c_in; sg_t[sg] = t_in; }
        barrier(CLK_LOCAL_MEM_FENCE);
        int c_pre = carry_c, t_pre = carry_t;
        for (int i = 0; i < sg; ++i) { c_pre += sg_c[i]; t_pre += sg_t[i]; }
        const int off   = c_pre + c_in - c;
        const int tbase = t_pre + t_in - t;
        if (b < B) {
            Counts[b] = off;
            for (int j = 0; j < t; ++j) {
                const int s = j * ROWS;
                Tiles[3 * (tbase + j) + 0] = b;
                Tiles[3 * (tbase + j) + 1] = off + s;
                Tiles[3 * (tbase + j) + 2] = min(ROWS, c - s);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 255) { carry_c = off + c; carry_t = tbase + t; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) NTiles[0] = carry_t;
}

kernel void hf_moe_bucket_scatter(global const int* Ids, volatile global int* Cursor, global int* Perm,
                                  const int E, const int P) {
    const int p = get_global_id(0);
    if (p < P) Perm[atomic_inc(&Cursor[hf_moe_bucket_of(Ids[p], E)])] = p;
}

// =========================================================================
// 6D. GROUPED-BY-EXPERT DIGIT-DPAS W4A16 (MoE PREFILL ON INT8 XMX)
//     1) hf_moe_actq16_scatter_had{128,64}: reads X[Perm[idx] / in_div], runs
//        blockwise FWHT and writes bucket-sorted balanced 16-bit digit rows
//        X_i8[2*idx] = hi, X_i8[2*idx + 1] = lo in [-128, 127] plus Sx[idx].
//     2) hf_moe_dpas_tile_{bf16,f32}: streams each bucket tile (e, start, len)
//        of up to 16 real tokens (32 digit rows) through exact INT8 XMX DPAS
//        (intel_sub_group_i8_i8_matrix_mad_k32), recombines 256*c_hi + c_lo in
//        exact 64-bit integer arithmetic before scaling by Sx*D + Bias, and
//        scatters back to C[Perm[start + m], col].
// =========================================================================
#define DEFINE_HF_MOE_ACTQ16_SCATTER(NAME, NJ, VEC_T, BLOCK_READ, FWHT, BLK_SHIFT)                  \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* X_bf16,                                                                    \
    global const char*   Signs,                                                                     \
    global const int*    Perm,                                                                      \
    global char*         X_i8,                                                                      \
    global float*        Sx,                                                                        \
    const int K, const int in_div                                                                   \
) {                                                                                                 \
    local float sg_max[16];                                                                         \
                                                                                                    \
    const int idx = get_group_id(0);                                                                \
    const int lid = get_local_id(0);                                                                \
    const int sg = lid >> 4;                                                                        \
    const int lane = lid & 15;                                                                      \
    const int nblocks = K >> (BLK_SHIFT);                                                           \
    const int in_row = Perm[idx] / in_div;                                                          \
                                                                                                    \
    global const ushort* row_in = X_bf16 + (long)in_row * K;                                        \
    float local_max = 0.0f;                                                                         \
                                                                                                    \
    for (int blk = sg; blk < nblocks; blk += 16) {                                                  \
        const int base = blk << (BLK_SHIFT);                                                        \
        VEC_T raw = BLOCK_READ(row_in + base);                                                      \
        float v[NJ];                                                                                \
        _Pragma("unroll")                                                                           \
        for (int j = 0; j < (NJ); j++) {                                                            \
            int pos = base + j * 16 + lane;                                                         \
            v[j] = intel_convert_as_bfloat16_float(raw[j]) * (float)Signs[pos];                     \
        }                                                                                           \
        FWHT(v, lane);                                                                              \
        _Pragma("unroll")                                                                           \
        for (int j = 0; j < (NJ); j++) {                                                            \
            local_max = fmax(local_max, fabs(v[j]));                                                \
        }                                                                                           \
    }                                                                                               \
                                                                                                    \
    float sgm = sub_group_reduce_max(local_max);                                                    \
    if (lane == 0) sg_max[sg] = sgm;                                                                \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                   \
                                                                                                    \
    float rmax = sub_group_reduce_max(sg_max[lane]);                                                \
    const float scale = (rmax > 1e-30f) ? (rmax / 32639.0f) : 0.0f;                                 \
    const float inv_scale = (rmax > 1e-30f) ? (32639.0f / rmax) : 0.0f;                             \
    if (lid == 0) Sx[idx] = scale;                                                                  \
                                                                                                    \
    global char* row_hi = X_i8 + (long)(2 * idx) * K;                                               \
    global char* row_lo = X_i8 + (long)(2 * idx + 1) * K;                                           \
    for (int blk = sg; blk < nblocks; blk += 16) {                                                  \
        const int base = blk << (BLK_SHIFT);                                                        \
        VEC_T rawq = BLOCK_READ(row_in + base);                                                     \
        float vq[NJ];                                                                               \
        _Pragma("unroll")                                                                           \
        for (int j = 0; j < (NJ); j++) {                                                            \
            int pos = base + j * 16 + lane;                                                         \
            vq[j] = intel_convert_as_bfloat16_float(rawq[j]) * (float)Signs[pos];                   \
        }                                                                                           \
        FWHT(vq, lane);                                                                             \
        _Pragma("unroll")                                                                           \
        for (int j = 0; j < (NJ); j++) {                                                            \
            int pos = base + j * 16 + lane;                                                         \
            int xq = (int)clamp(rint(vq[j] * inv_scale), -32639.0f, 32639.0f);                      \
            int hi = ((xq + 32896) >> 8) - 128;                                                     \
            int lo = xq - hi * 256;                                                                 \
            row_hi[pos] = (char)hi;                                                                 \
            row_lo[pos] = (char)lo;                                                                 \
        }                                                                                           \
    }                                                                                               \
}

DEFINE_HF_MOE_ACTQ16_SCATTER(hf_moe_actq16_scatter_had64,  4, ushort4, intel_sub_group_block_read_us4, fwht64_sg16,  6)

// Grid: (max_tiles, ceil(N / 128)), local: (128, 1, 1) = 8 subgroups x 16 cols.
// tile varies fastest in X so consecutive tiles of the same expert share L2 weights.
#define DEFINE_HF_MOE_DPAS_TILE(NAME, OUT_T, TO_OUT)                                                \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const char*   Xi8,                                                                       \
    global const float*  Sx,                                                                        \
    global const uint*   W,                                                                         \
    global const ushort* U,                                                                         \
    global const float*  D,                                                                         \
    global const float*  Bias,                                                                      \
    global const int*    Perm,                                                                      \
    global const int*    Tiles,                                                                     \
    global const int*    NTiles,                                                                    \
    global OUT_T*        C,                                                                         \
    const int P, const int N, const int K, const int E                                              \
) {                                                                                                 \
    const int tile = get_group_id(0);                                                               \
    if (tile >= NTiles[0]) return;                                                                  \
    const int sg = get_sub_group_id();                                                              \
    const int lane = get_sub_group_local_id();                                                      \
    const int n0 = (get_group_id(1) * 8 + sg) * 16;                                                 \
    if (n0 >= N) return;                                                                            \
    const int e = Tiles[3 * tile];                                                                  \
    const int start = Tiles[3 * tile + 1];                                                          \
    const int len = Tiles[3 * tile + 2];                                                            \
    const int col = n0 + lane;                                                                      \
    if (e >= E) {                                                                                   \
        if (col < N) {                                                                              \
            for (int m = 0; m < len; m++) {                                                         \
                C[(long)Perm[start + m] * N + col] = (OUT_T)0;                                      \
            }                                                                                       \
        }                                                                                           \
        return;                                                                                     \
    }                                                                                               \
                                                                                                    \
    global const uint*   W_base = W + (long)e * (K >> 3) * N;                                       \
    global const ushort* U_base = U + (long)e * (K >> 6) * N;                                       \
    global const float*  D_base = D + (long)e * N;                                                  \
    global const float*  B_base = (Bias != 0) ? Bias + (long)e * N : Bias;                          \
                                                                                                    \
    int8 acc[4];                                                                                    \
    acc[0] = (int8)(0); acc[1] = (int8)(0); acc[2] = (int8)(0); acc[3] = (int8)(0);                 \
    const int P2 = P * 2;                                                                           \
    const int y0 = start * 2;                                                                       \
    const int n_kb = K >> 6;                                                                        \
                                                                                                    \
    for (int kb = 0; kb < n_kb; kb++) {                                                             \
        if (kb + 2 < n_kb) {                                                                        \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                          \
                (global void*)W_base, N * 4, K >> 3, N * 4, (int2)(n0, (kb + 2) * 8));              \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c(                                         \
                (global void*)Xi8, K, P2, K, (int2)((kb + 2) * 32, y0));                            \
        }                                                                                           \
        uint w[8];                                                                                  \
        intel_sub_group_2d_block_read_32b_8r16x1c(                                                  \
            (global void*)W_base, N * 4, K >> 3, N * 4, (int2)(n0, kb * 8), w);                     \
        const uint u4 = load_u4_safe(U_base, kb, N, n0, lane);                                      \
        const int8 b0 = unpack_k32_s8(w[0], w[1], w[2], w[3], (u4 & 0xFu) + 1u, ((u4 >> 4) & 0xFu) + 1u); \
        const int8 b1 = unpack_k32_s8(w[4], w[5], w[6], w[7], ((u4 >> 8) & 0xFu) + 1u, ((u4 >> 12) & 0xFu) + 1u); \
        ushort ab[64];                                                                              \
        intel_sub_group_2d_block_read_16b_32r16x2c(                                                 \
            (global void*)Xi8, K, P2, K, (int2)(kb * 32, y0), ab);                                  \
        acc[0] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])),  b0, acc[0]);   \
        acc[0] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[32])), b1, acc[0]);   \
        if (len > 4) {                                                                              \
            acc[1] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])),  b0, acc[1]); \
            acc[1] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[40])), b1, acc[1]); \
        }                                                                                           \
        if (len > 8) {                                                                              \
            acc[2] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[16])), b0, acc[2]); \
            acc[2] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[48])), b1, acc[2]); \
        }                                                                                           \
        if (len > 12) {                                                                             \
            acc[3] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[24])), b0, acc[3]); \
            acc[3] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[56])), b1, acc[3]); \
        }                                                                                           \
    }                                                                                               \
                                                                                                    \
    if (col < N) {                                                                                  \
        const float dc = D_base[col];                                                               \
        const float bc = (B_base != 0) ? B_base[col] : -0.0f;                                       \
        _Pragma("unroll")                                                                           \
        for (int q = 0; q < 4; q++) {                                                               \
            _Pragma("unroll")                                                                       \
            for (int r = 0; r < 4; r++) {                                                           \
                const int m = q * 4 + r;                                                            \
                if (m < len) {                                                                      \
                    const float s = Sx[start + m] * dc;                                             \
                    const long comb64 = ((long)acc[q][2 * r] << 8)                                  \
                        + (long)acc[q][2 * r + 1];                                                  \
                    const float fv = fma((float)comb64, s, bc);                                     \
                    C[(long)Perm[start + m] * N + col] = TO_OUT(fv);                                \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
}

DEFINE_HF_MOE_DPAS_TILE(hf_moe_dpas_tile_bf16, ushort, HF_BF16_OUT)

// =========================================================================
// 8. MoE DIGIT-DPAS SCATTER & WEIGHTED-SUM HELPERS
// =========================================================================
// Scatter already-quantized 16-bit digit rows [2*M_in, K] -> [2*P, K] when in_div > 1
// (avoids computing FWHT top_k=8 times on the same token row).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void hf_moe_i8_scatter(
    global const char*  Src_i8,
    global const float* Src_sx,
    global const int*   Perm,
    global char*        Dst_i8,
    global float*       Dst_sx,
    const int K, const int in_div
) {
    const int idx = get_group_id(0);
    const int lid = get_local_id(0);
    const int in_row = Perm[idx] / in_div;
    if (lid == 0) Dst_sx[idx] = Src_sx[in_row];
    const int n_u4 = K >> 4;  // K % 64 == 0 -> multiple of 16 bytes
    global const uint4* s_hi = (global const uint4*)(Src_i8 + (long)(2 * in_row) * K);
    global const uint4* s_lo = (global const uint4*)(Src_i8 + (long)(2 * in_row + 1) * K);
    global uint4*       d_hi = (global uint4*)(Dst_i8 + (long)(2 * idx) * K);
    global uint4*       d_lo = (global uint4*)(Dst_i8 + (long)(2 * idx + 1) * K);
    for (int i = lid; i < n_u4; i += 128) {
        d_hi[i] = s_hi[i];
        d_lo[i] = s_lo[i];
    }
}
