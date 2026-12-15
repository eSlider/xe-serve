// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Native Intel Xe2 (Battlemage bmg_g21 & bmg_g31) EXL3 MUL1 OpenCL Kernel Suite
//   - Covers all 9 EXL3 MUL1 bitrates used across Qwen4-35B-A3B EXL3 checkpoints:
//       bits2 = 4 (2.0), 5 (2.5), 6 (3.0), 7 (3.5), 8 (4.0), 10 (5.0), 12 (6.0), 14 (7.0), 16 (8.0)
//   - Canonical lossless 128-K super-tile layout W_pack[(K/128) * (2*bits2), N] uint32:
//       For each 128-K block blk (8 tiles kt=0..7), N-tile c (16 cols), column-group c0 in 0..7:
//         Concatenate each tile's bits2 logical MSB-first uint16 halfwords H_kt[bits2*c0 .. bits2*c0+bits2-1]
//         across kt=0..7 -> 8*bits2 uint16 -> 4*bits2 uint32 words S[0 .. 4*bits2-1].
//         Store row r in 0..2*bits2-1:
//           W_pack[(blk*(2*bits2) + r)*N + c*16 + c0    ] = S[2*r + 0]
//           W_pack[(blk*(2*bits2) + r)*N + c*16 + c0 + 8] = S[2*r + 1]
//       Zero padding overhead (exact K * N * bits2 / 16 bytes), 0 indirect a0.0 shuffles
//       (only 1-cycle sub_group_shuffle_xor(..., 8) + intel_sub_group_shuffle_up(..., 1)).
//   - Decode / Verify (qwen4_exl3_decode128, 128-GRF, 0 B spill):
//       Exact FP16 DPAS with deferred affine epilogue (dp4a(..., 0x6400u) -> FP16(1024 + bsum))
//       and strictly M-invariant reduction across M=1..16 (ndiff = 0).
//   - Prefill (qwen4_exl3, 256-GRF, 0 B spill):
//       1. Zero-Bias INT8 DPAS bridge (K <= 5: b4, b5, b6, b7, b8, b10):
//            q_s8 = (bsum >> 2) ^ 0x80 (0-add dp4a), c_off = +0.807925f, per-128-group A8
//            (eliminates Hadamard-0 coherent DC spike; Sx[K/128, M] + Xhat_sum[M]).
//       2. Exact FP16 DPAS prefill (all 9 dense bitrates b4..b16 + 7 MoE bitrates b4..b12).

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"

typedef ushort exl3_ushort64 __attribute__((ext_vector_type(64)));

#if !defined(XE_TARGET_DG2)
exl3_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
uint8         __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
uint4         __builtin_IB_subgroup_block_read_flat_u32_m4k16v1(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif

#define EXL3_C_MUL1_F32       0.00676727294921875f
#define EXL3_D_MUL1_F32      -10.3828125f
#define EXL3_C_MUL1_4X_F32    0.027069091796875f
// Zero-bias floor W8 bridge offset: u8 = bsum >> 2, q_s8 = u8 - 128, exact 65536-state mul1 mean c_off = +0.8080705f
// w_hat = 4 * C_MUL1 * (q_s8 + 0.8080705f) = EXL3_C_MUL1_4X_F32 * q_s8 + EXL3_I8_ZERO_BIAS_F32 (0.000000 DC bias)
#define EXL3_I8_ZERO_BIAS_F32 (0.8080705f * EXL3_C_MUL1_4X_F32)
// Exact 65536-state OLS fit for unsigned u8 = bsum >> 2 (zero XOR, zero DC bias, 0.7563% rel RMSE):
// w_hat = EXL3_A_U8_F32 * u8 + EXL3_B_U8_F32
#define EXL3_A_U8_F32         0.0270676991f
#define EXL3_B_U8_F32        -3.4427963255f
#define EXL3_INV_SQRT128      0.08838834764831845f

// =========================================================================
// Core Xe2 ISA Primitives (1-cycle uw x ud mul + 1-cycle dp4a, 0 B SLM LUT)
// =========================================================================

// Exact EXL3 MUL1 pair -> 1 half2 (used in FP16 DPAS prefill, zero a_sum registers)
inline int exl3_mul1_pair_f16_exact(const ushort s0, const ushort s1) {
    const uint b0 = dot_acc_sat(as_uchar4((uint)s0 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b1 = dot_acc_sat(as_uchar4((uint)s1 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0x6400u);
    const half c_h = as_half((ushort)0x1EEEu);
    const half d_h = as_half((ushort)0xC931u);
    const half v0 = fma(as_half((ushort)b0), c_h, d_h);
    const half v1 = fma(as_half((ushort)b1), c_h, d_h);
    return as_int((ushort2)(as_ushort(v0), as_ushort(v1)));
}

// EXL3 MUL1 pair -> 1 half2 holding exact FP16 (1024 + bsum0, 1024 + bsum1).
// Deferred affine (C_MUL1, D_MUL1) is applied once in the decode epilogue.
inline int exl3_mul1_pair_raw1024(const ushort s0, const ushort s1) {
    const uint b0 = dot_acc_sat(as_uchar4((uint)s0 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b1 = dot_acc_sat(as_uchar4((uint)s1 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0x6400u);
    return as_int(b0 | (b1 << 16));
}

// Zero-bias INT8 DPAS bridge: 4 EXL3 MUL1 states -> 1 signed int8x4 (int32 DPAS B word).
// Uses floor (bsum >> 2) with zero +2u bias in dp4a; paired with c_off = +0.807925f in epilogue.
inline int exl3_mul1_quad_i8(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const uint u0 = dot_acc_sat(as_uchar4((uint)s0 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0u) >> 2;
    const uint u1 = dot_acc_sat(as_uchar4((uint)s1 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0u) >> 2;
    const uint u2 = dot_acc_sat(as_uchar4((uint)s2 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0u) >> 2;
    const uint u3 = dot_acc_sat(as_uchar4((uint)s3 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0u) >> 2;
    const uint pk = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
    return as_int(pk ^ 0x80808080u);
}

inline int8 exl3_tile_f16_raw_from_v4(const uint v0, const uint v1, const uint v2, const uint v3,
                                      const uint sh0, const uint sh1, const uint sh2, const uint sh3) {
    return (int8)(
        exl3_mul1_pair_raw1024((ushort)(v0 >> sh0), (ushort)(v0 >> sh1)),
        exl3_mul1_pair_raw1024((ushort)(v1 >> sh0), (ushort)(v1 >> sh1)),
        exl3_mul1_pair_raw1024((ushort)(v2 >> sh0), (ushort)(v2 >> sh1)),
        exl3_mul1_pair_raw1024((ushort)(v3 >> sh0), (ushort)(v3 >> sh1)),
        exl3_mul1_pair_raw1024((ushort)(v0 >> sh2), (ushort)(v0 >> sh3)),
        exl3_mul1_pair_raw1024((ushort)(v1 >> sh2), (ushort)(v1 >> sh3)),
        exl3_mul1_pair_raw1024((ushort)(v2 >> sh2), (ushort)(v2 >> sh3)),
        exl3_mul1_pair_raw1024((ushort)(v3 >> sh2), (ushort)(v3 >> sh3))
    );
}

inline int8 exl3_tile_f16_exact_from_v4(const uint v0, const uint v1, const uint v2, const uint v3,
                                        const uint sh0, const uint sh1, const uint sh2, const uint sh3) {
    return (int8)(
        exl3_mul1_pair_f16_exact((ushort)(v0 >> sh0), (ushort)(v0 >> sh1)),
        exl3_mul1_pair_f16_exact((ushort)(v1 >> sh0), (ushort)(v1 >> sh1)),
        exl3_mul1_pair_f16_exact((ushort)(v2 >> sh0), (ushort)(v2 >> sh1)),
        exl3_mul1_pair_f16_exact((ushort)(v3 >> sh0), (ushort)(v3 >> sh1)),
        exl3_mul1_pair_f16_exact((ushort)(v0 >> sh2), (ushort)(v0 >> sh3)),
        exl3_mul1_pair_f16_exact((ushort)(v1 >> sh2), (ushort)(v1 >> sh3)),
        exl3_mul1_pair_f16_exact((ushort)(v2 >> sh2), (ushort)(v2 >> sh3)),
        exl3_mul1_pair_f16_exact((ushort)(v3 >> sh2), (ushort)(v3 >> sh3))
    );
}

inline int4 exl3_tile_i8_from_v4(const uint v0, const uint v1, const uint v2, const uint v3,
                                 const uint sh0, const uint sh1, const uint sh2, const uint sh3) {
    return (int4)(
        exl3_mul1_quad_i8((ushort)(v0 >> sh0), (ushort)(v0 >> sh1), (ushort)(v1 >> sh0), (ushort)(v1 >> sh1)),
        exl3_mul1_quad_i8((ushort)(v2 >> sh0), (ushort)(v2 >> sh1), (ushort)(v3 >> sh0), (ushort)(v3 >> sh1)),
        exl3_mul1_quad_i8((ushort)(v0 >> sh2), (ushort)(v0 >> sh3), (ushort)(v1 >> sh2), (ushort)(v1 >> sh3)),
        exl3_mul1_quad_i8((ushort)(v2 >> sh2), (ushort)(v2 >> sh3), (ushort)(v3 >> sh2), (ushort)(v3 >> sh3))
    );
}

// Unsigned u8 = bsum >> 2 packed for intel_sub_group_i8_u8_matrix_mad_k32 (0 XOR ops, 367 TOPS)
inline uint exl3_mul1_quad_u8(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const uchar u0 = (uchar)(dot_acc_sat(as_uchar4((uint)s0 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0u) >> 2);
    const uchar u1 = (uchar)(dot_acc_sat(as_uchar4((uint)s1 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0u) >> 2);
    const uchar u2 = (uchar)(dot_acc_sat(as_uchar4((uint)s2 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0u) >> 2);
    const uchar u3 = (uchar)(dot_acc_sat(as_uchar4((uint)s3 * 0x83DCD12Du), (uchar4)(1, 1, 1, 1), 0u) >> 2);
    return as_uint((uchar4)(u0, u1, u2, u3));
}

inline uint4 exl3_tile_u8_from_v4(const uint v0, const uint v1, const uint v2, const uint v3,
                                  const uint sh0, const uint sh1, const uint sh2, const uint sh3) {
    return (uint4)(
        exl3_mul1_quad_u8((ushort)(v0 >> sh0), (ushort)(v0 >> sh1), (ushort)(v1 >> sh0), (ushort)(v1 >> sh1)),
        exl3_mul1_quad_u8((ushort)(v2 >> sh0), (ushort)(v2 >> sh1), (ushort)(v3 >> sh0), (ushort)(v3 >> sh1)),
        exl3_mul1_quad_u8((ushort)(v0 >> sh2), (ushort)(v0 >> sh3), (ushort)(v1 >> sh2), (ushort)(v1 >> sh3)),
        exl3_mul1_quad_u8((ushort)(v2 >> sh2), (ushort)(v2 >> sh3), (ushort)(v3 >> sh2), (ushort)(v3 >> sh3))
    );
}

// =========================================================================
// Direct Zero-a0.0 Register-Swizzle Bitstream Builders (All 9 Bitrates)
// =========================================================================

inline uint exl3_sel_lo(const uint r, const uint rx, const int ch) { return (ch == 0) ? r : rx; }
inline uint exl3_sel_hi(const uint r, const uint rx, const int ch) { return (ch == 0) ? rx : r; }

// --- b3 (K=1.5, fractional MASK=0xAAAA): 3 rows per 4 tiles (6 rows/blk), shifts (15, 13, 12, 10) ---
inline void exl3_b3_build_v4_from_w2(const uint w0, const uint w1, const int ch,
                                     uint* v0, uint* v1, uint* v2, uint* v3) {
    const uint wp_hi = intel_sub_group_shuffle_up(w1, w1, 1) >> 16;
    if (ch == 0) {
        *v0 = (wp_hi << 16) | (w0 >> 16);
        *v1 = (wp_hi << 28) | (w0 >>  4);
        *v2 = (w0 <<  8) | (w1 >> 24);
        *v3 = (w0 << 20) | (w1 >> 12);
    } else {
        *v0 = (wp_hi << 22) | (w0 >> 10);
        *v1 = (w0 <<  2) | (w1 >> 30);
        *v2 = (w0 << 14) | (w1 >> 18);
        *v3 = (w0 << 26) | (w1 >>  6);
    }
}

// --- b4 (K=2.0): 1 row/tile, shifts (14, 12, 10, 8) ---
inline void exl3_b4_build_v4(const uint r0, const int ch, uint* v0, uint* v1, uint* v2, uint* v3) {
    const uint r0x = sub_group_shuffle_xor(r0, 8);
    const uint w0  = exl3_sel_lo(r0, r0x, ch);
    const uint w1  = exl3_sel_hi(r0, r0x, ch);
    const uint wp  = intel_sub_group_shuffle_up(w1, w1, 1);
    if (ch == 0) {
        *v0 = (wp << 16) | (w0 >> 16);
        *v1 = w0;
        *v2 = (w0 << 16) | (w1 >> 16);
        *v3 = w1;
    } else {
        *v0 = (wp << 24) | (w0 >> 8);
        *v1 = (w0 << 8)  | (w1 >> 24);
        *v2 = (w0 << 24) | (w1 >> 8);
        *v3 = (w1 << 8);
    }
}

// --- b5 (K=2.5, fractional MASK=0xAAAA): 5 rows per 4 tiles, shifts (14, 11, 9, 6) ---
inline void exl3_b5_build_v4_from_w3(const uint w0, const uint w1, const uint w2, const int ch,
                                     uint* v0, uint* v1, uint* v2, uint* v3) {
    const uint wp_hi = intel_sub_group_shuffle_up(w2, w2, 1) >> 16;
    if (ch == 0) {
        *v0 = (wp_hi << 16) | (w0 >> 16);
        *v1 = (w0 <<  4) | (w1 >> 28);
        *v2 = (w0 << 24) | (w1 >>  8);
        *v3 = (w1 << 12) | (w2 >> 20);
    } else {
        *v0 = (wp_hi << 26) | (w0 >>  6);
        *v1 = (w0 << 14) | (w1 >> 18);
        *v2 = (w1 <<  2) | (w2 >> 30);
        *v3 = (w1 << 22) | (w2 >> 10);
    }
}

// --- b6 (K=3.0): 3 rows per 2 tiles, shifts (13, 10, 7, 4) ---
inline void exl3_b6_build_v4_from_w3(const uint w0, const uint w1, const uint w2, const int ch,
                                     uint* v0, uint* v1, uint* v2, uint* v3) {
    const uint wp = intel_sub_group_shuffle_up(w2, w2, 1);
    if (ch == 0) {
        *v0 = (wp << 16) | (w0 >> 16);
        *v1 = (w0 <<  8) | (w1 >> 24);
        *v2 = w1;
        *v3 = (w1 << 24) | (w2 >>  8);
    } else {
        *v0 = (wp << 28) | (w0 >>  4);
        *v1 = (w0 << 20) | (w1 >> 12);
        *v2 = (w1 << 12) | (w2 >> 20);
        *v3 = (w2 <<  4);
    }
}

// --- b7 (K=3.5, fractional MASK=0xAAAA): 7 rows per 4 tiles, shifts (13, 9, 6, 2) ---
inline void exl3_b7_build_v4_from_w4(const uint w0, const uint w1, const uint w2, const uint w3, const int ch,
                                     uint* v0, uint* v1, uint* v2, uint* v3) {
    const uint wp_hi = intel_sub_group_shuffle_up(w3, w3, 1) >> 16;
    if (ch == 0) {
        *v0 = (wp_hi << 16) | (w0 >> 16);
        *v1 = (w0 << 12) | (w1 >> 20);
        *v2 = (w1 <<  8) | (w2 >> 24);
        *v3 = (w2 <<  4) | (w3 >> 28);
    } else {
        *v0 = (wp_hi << 30) | (w0 >>  2);
        *v1 = (w0 << 26) | (w1 >>  6);
        *v2 = (w1 << 22) | (w2 >> 10);
        *v3 = (w2 << 18) | (w3 >> 14);
    }
}

// --- b8 (K=4.0): 2 rows/tile, shifts (12, 8, 4, 0); branchless select eliminates 50% SIMD divergence ---
inline void exl3_b8_build_v4(const uint r0, const uint r1, const int ch, uint* v0, uint* v1, uint* v2, uint* v3) {
    const uint r0x = sub_group_shuffle_xor(r0, 8);
    const uint r1x = sub_group_shuffle_xor(r1, 8);
    const uint w0  = exl3_sel_lo(r0, r0x, ch);
    const uint w1  = exl3_sel_hi(r0, r0x, ch);
    const uint w2  = exl3_sel_lo(r1, r1x, ch);
    const uint w3  = exl3_sel_hi(r1, r1x, ch);
    const uint wp  = intel_sub_group_shuffle_up(w3, w3, 1);
    const uint m0  = (uint)(-(ch == 0));
    *v0 = select(w0, (wp << 16) | (w0 >> 16), m0);
    *v1 = select(w1, (w0 << 16) | (w1 >> 16), m0);
    *v2 = select(w2, (w1 << 16) | (w2 >> 16), m0);
    *v3 = select(w3, (w2 << 16) | (w3 >> 16), m0);
}

// --- b10 (K=5.0): 5 rows per 2 tiles, shifts (15, 10, 5, 0) ---
inline void exl3_b10_build_v4_from_w5(const uint w0, const uint w1, const uint w2, const uint w3, const uint w4,
                                      const int ch, uint* v0, uint* v1, uint* v2, uint* v3) {
    const uint wp = intel_sub_group_shuffle_up(w4, w4, 1);
    if (ch == 0) {
        *v0 = (wp << 20) | (w0 >> 12);
        *v1 = (w0 << 28) | (w1 >>  4);
        *v2 = (w2 <<  4) | (w3 >> 28);
        *v3 = (w3 << 12) | (w4 >> 20);
    } else {
        *v0 = (w0 <<  8) | (w1 >> 24);
        *v1 = (w1 << 16) | (w2 >> 16);
        *v2 = (w2 << 24) | (w3 >>  8);
        *v3 = w4;
    }
}

// --- b12 (K=6.0): 3 rows/tile, direct scalar extraction (zero a0.0) ---
#define EXL3_DEF_B12_TILE(FN_NAME, PAIR_FN) \
inline int8 FN_NAME(const uint r0, const uint r1, const uint r2, const int ch) { \
    const uint r0x = sub_group_shuffle_xor(r0, 8); \
    const uint r1x = sub_group_shuffle_xor(r1, 8); \
    const uint r2x = sub_group_shuffle_xor(r2, 8); \
    const uint w0 = exl3_sel_lo(r0, r0x, ch); \
    const uint w1 = exl3_sel_hi(r0, r0x, ch); \
    const uint w2 = exl3_sel_lo(r1, r1x, ch); \
    const uint w3 = exl3_sel_hi(r1, r1x, ch); \
    const uint w4 = exl3_sel_lo(r2, r2x, ch); \
    const uint w5 = exl3_sel_hi(r2, r2x, ch); \
    const uint wp = intel_sub_group_shuffle_up(w5, w5, 1); \
    if (ch == 0) { \
        return (int8)( \
            PAIR_FN((ushort)((wp <<  6u) | (w0 >> 26u)), (ushort)((wp << 12u) | (w0 >> 20u))), \
            PAIR_FN((ushort)(w1 >> 10u),                 (ushort)(w1 >>  4u)), \
            PAIR_FN((ushort)((w2 <<  6u) | (w3 >> 26u)), (ushort)((w2 << 12u) | (w3 >> 20u))), \
            PAIR_FN((ushort)(w4 >> 10u),                 (ushort)(w4 >>  4u)), \
            PAIR_FN((ushort)(w0 >> 14u),                 (ushort)(w0 >>  8u)), \
            PAIR_FN((ushort)((w1 <<  2u) | (w2 >> 30u)), (ushort)((w1 <<  8u) | (w2 >> 24u))), \
            PAIR_FN((ushort)(w3 >> 14u),                 (ushort)(w3 >>  8u)), \
            PAIR_FN((ushort)((w4 <<  2u) | (w5 >> 30u)), (ushort)((w4 <<  8u) | (w5 >> 24u))) \
        ); \
    } else { \
        return (int8)( \
            PAIR_FN((ushort)(w0 >>  2u),                 (ushort)((w0 <<  4u) | (w1 >> 28u))), \
            PAIR_FN((ushort)((w1 << 14u) | (w2 >> 18u)), (ushort)(w2 >> 12u)), \
            PAIR_FN((ushort)(w3 >>  2u),                 (ushort)((w3 <<  4u) | (w4 >> 28u))), \
            PAIR_FN((ushort)((w4 << 14u) | (w5 >> 18u)), (ushort)(w5 >> 12u)), \
            PAIR_FN((ushort)((w0 << 10u) | (w1 >> 22u)), (ushort)(w1 >> 16u)), \
            PAIR_FN((ushort)(w2 >>  6u),                 (ushort)(w2)), \
            PAIR_FN((ushort)((w3 << 10u) | (w4 >> 22u)), (ushort)(w4 >> 16u)), \
            PAIR_FN((ushort)(w5 >>  6u),                 (ushort)(w5)) \
        ); \
    } \
}

EXL3_DEF_B12_TILE(exl3_b12_tile_f16_raw,   exl3_mul1_pair_raw1024)
EXL3_DEF_B12_TILE(exl3_b12_tile_f16_exact, exl3_mul1_pair_f16_exact)
#undef EXL3_DEF_B12_TILE

// --- b14 (K=7.0): 7 rows per 2 tiles, direct scalar extraction (zero a0.0) ---
#define EXL3_DEF_B14_TILE(FN_NAME, PAIR_FN) \
inline int8 FN_NAME(const uint w0, const uint w1, const uint w2, const uint w3, \
                    const uint w4, const uint w5, const uint w6, const int ch) { \
    const uint wp = intel_sub_group_shuffle_up(w6, w6, 1); \
    if (ch == 0) { \
        return (int8)( \
            PAIR_FN((ushort)((wp <<  7u) | (w0 >> 25u)), (ushort)((wp << 14u) | (w0 >> 18u))), \
            PAIR_FN((ushort)(w1 >>  1u),                 (ushort)((w1 <<  6u) | (w2 >> 26u))), \
            PAIR_FN((ushort)(w3 >>  9u),                 (ushort)(w3 >>  2u)), \
            PAIR_FN((ushort)((w4 << 15u) | (w5 >> 17u)), (ushort)(w5 >> 10u)), \
            PAIR_FN((ushort)(w0 >> 11u),                 (ushort)(w0 >>  4u)), \
            PAIR_FN((ushort)((w1 << 13u) | (w2 >> 19u)), (ushort)(w2 >> 12u)), \
            PAIR_FN((ushort)((w3 <<  5u) | (w4 >> 27u)), (ushort)((w3 << 12u) | (w4 >> 20u))), \
            PAIR_FN((ushort)(w5 >>  3u),                 (ushort)((w5 <<  4u) | (w6 >> 28u))) \
        ); \
    } else { \
        return (int8)( \
            PAIR_FN((ushort)((w0 <<  3u) | (w1 >> 29u)), (ushort)((w0 << 10u) | (w1 >> 22u))), \
            PAIR_FN((ushort)(w2 >>  5u),                 (ushort)((w2 <<  2u) | (w3 >> 30u))), \
            PAIR_FN((ushort)(w4 >> 13u),                 (ushort)(w4 >>  6u)), \
            PAIR_FN((ushort)((w5 << 11u) | (w6 >> 21u)), (ushort)(w6 >> 14u)), \
            PAIR_FN((ushort)(w1 >> 15u),                 (ushort)(w1 >>  8u)), \
            PAIR_FN((ushort)((w2 <<  9u) | (w3 >> 23u)), (ushort)(w3 >> 16u)), \
            PAIR_FN((ushort)((w4 <<  1u) | (w5 >> 31u)), (ushort)((w4 <<  8u) | (w5 >> 24u))), \
            PAIR_FN((ushort)(w6 >>  7u),                 (ushort)(w6)) \
        ); \
    } \
}

EXL3_DEF_B14_TILE(exl3_b14_tile_f16_raw,   exl3_mul1_pair_raw1024)
EXL3_DEF_B14_TILE(exl3_b14_tile_f16_exact, exl3_mul1_pair_f16_exact)
#undef EXL3_DEF_B14_TILE

// --- b16 (K=8.0): 4 rows/tile, direct scalar extraction (zero a0.0) ---
#define EXL3_DEF_B16_TILE(FN_NAME, PAIR_FN) \
inline int8 FN_NAME(const uint r0, const uint r1, const uint r2, const uint r3, const int ch) { \
    const uint r0x = sub_group_shuffle_xor(r0, 8); \
    const uint r1x = sub_group_shuffle_xor(r1, 8); \
    const uint r2x = sub_group_shuffle_xor(r2, 8); \
    const uint r3x = sub_group_shuffle_xor(r3, 8); \
    const uint w0 = exl3_sel_lo(r0, r0x, ch); \
    const uint w1 = exl3_sel_hi(r0, r0x, ch); \
    const uint w2 = exl3_sel_lo(r1, r1x, ch); \
    const uint w3 = exl3_sel_hi(r1, r1x, ch); \
    const uint w4 = exl3_sel_lo(r2, r2x, ch); \
    const uint w5 = exl3_sel_hi(r2, r2x, ch); \
    const uint w6 = exl3_sel_lo(r3, r3x, ch); \
    const uint w7 = exl3_sel_hi(r3, r3x, ch); \
    const uint wp = intel_sub_group_shuffle_up(w7, w7, 1); \
    if (ch == 0) { \
        return (int8)( \
            PAIR_FN((ushort)((wp << 8u) | (w0 >> 24u)), (ushort)(w0 >> 16u)), \
            PAIR_FN((ushort)((w1 << 8u) | (w2 >> 24u)), (ushort)(w2 >> 16u)), \
            PAIR_FN((ushort)((w3 << 8u) | (w4 >> 24u)), (ushort)(w4 >> 16u)), \
            PAIR_FN((ushort)((w5 << 8u) | (w6 >> 24u)), (ushort)(w6 >> 16u)), \
            PAIR_FN((ushort)(w0 >> 8u),                 (ushort)(w0)), \
            PAIR_FN((ushort)(w2 >> 8u),                 (ushort)(w2)), \
            PAIR_FN((ushort)(w4 >> 8u),                 (ushort)(w4)), \
            PAIR_FN((ushort)(w6 >> 8u),                 (ushort)(w6)) \
        ); \
    } else { \
        return (int8)( \
            PAIR_FN((ushort)((w0 << 8u) | (w1 >> 24u)), (ushort)(w1 >> 16u)), \
            PAIR_FN((ushort)((w2 << 8u) | (w3 >> 24u)), (ushort)(w3 >> 16u)), \
            PAIR_FN((ushort)((w4 << 8u) | (w5 >> 24u)), (ushort)(w5 >> 16u)), \
            PAIR_FN((ushort)((w6 << 8u) | (w7 >> 24u)), (ushort)(w7 >> 16u)), \
            PAIR_FN((ushort)(w1 >> 8u),                 (ushort)(w1)), \
            PAIR_FN((ushort)(w3 >> 8u),                 (ushort)(w3)), \
            PAIR_FN((ushort)(w5 >> 8u),                 (ushort)(w5)), \
            PAIR_FN((ushort)(w7 >> 8u),                 (ushort)(w7)) \
        ); \
    } \
}

EXL3_DEF_B16_TILE(exl3_b16_tile_f16_raw,   exl3_mul1_pair_raw1024)
EXL3_DEF_B16_TILE(exl3_b16_tile_f16_exact, exl3_mul1_pair_f16_exact)
#undef EXL3_DEF_B16_TILE

// =========================================================================
// Kronecker H128 = H8 (cross-SG) x H16 (in-SG) Butterfly Helpers
// =========================================================================

inline float exl3_fwht16_lane(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

inline void exl3_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = exl3_fwht16_lane(v[j], lane);
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * EXL3_INV_SQRT128;
        v[j + 4] = (a - b) * EXL3_INV_SQRT128;
    }
}

inline float exl3_h8_row(const float s0, const float s1, const float s2, const float s3,
                         const float s4, const float s5, const float s6, const float s7,
                         const int n_sg) {
    const float a0 = s0 + ((n_sg & 1) ? -s1 : s1);
    const float a1 = s2 + ((n_sg & 1) ? -s3 : s3);
    const float a2 = s4 + ((n_sg & 1) ? -s5 : s5);
    const float a3 = s6 + ((n_sg & 1) ? -s7 : s7);
    const float b0 = a0 + ((n_sg & 2) ? -a1 : a1);
    const float b1 = a2 + ((n_sg & 2) ? -a3 : a3);
    return (b0 + ((n_sg & 4) ? -b1 : b1)) * EXL3_INV_SQRT128;
}

inline float8 exl3_load_sx8(global const float* Sx_blk, const int r, const int M) {
    if (r + 8 <= M) return vload8(0, Sx_blk + r);
    return (float8)(
        (r + 0 < M) ? Sx_blk[r + 0] : 0.0f,
        (r + 1 < M) ? Sx_blk[r + 1] : 0.0f,
        (r + 2 < M) ? Sx_blk[r + 2] : 0.0f,
        (r + 3 < M) ? Sx_blk[r + 3] : 0.0f,
        (r + 4 < M) ? Sx_blk[r + 4] : 0.0f,
        (r + 5 < M) ? Sx_blk[r + 5] : 0.0f,
        (r + 6 < M) ? Sx_blk[r + 6] : 0.0f,
        (r + 7 < M) ? Sx_blk[r + 7] : 0.0f
    );
}

// =========================================================================
// PART 1: Input Hadamard Rotation, Per-128-Group INT8 Prep, & MoE Glue (7 kernels)
//   All 7 compile with 0 B spill at BOTH 128-GRF and 256-GRF.
// =========================================================================

// 1.1 Dense input rotation: Out_f16[M, K] = half(FWHT128(bf16(X_bf16) * half(Suh)))
//     Grid: (K / 128, M, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_input_had128_bf16(
    global const ushort* restrict X_bf16,
    global const half*   restrict Suh,
    global half*         restrict Out_f16,
    const int M, const int K
) {
    const int blk  = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (m >= M) return;
    const int k0 = blk * 128;

    const ushort8 xraw = intel_sub_group_block_read_us8(X_bf16 + (long)m * K + k0);
    const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + k0));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)as_half(sraw[j]);
    }
    exl3_fwht128_sg16(v, lane);
    ushort8 out_h;
    #pragma unroll
    for (int j = 0; j < 8; ++j) out_h[j] = as_ushort((half)v[j]);
    intel_sub_group_block_write_us8((global ushort*)(Out_f16 + (long)m * K + k0), out_h);
}

// 1.2 Dense input rotation + single-pass per-128-group symmetric INT8 quantization:
//     Out_i8[M, K] (char), Sx[K/128, M] (fp32), Xhat_sum[M] (fp32 = sum_k Sx[k/128, m] * Out_i8[m, k])
//     Grid: (M, 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_input_had128_actq_g128(
    global const ushort* restrict X_bf16,
    global const half*   restrict Suh,
    global char*         restrict Out_i8,
    global float*        restrict Sx,
    global float*        restrict Xhat_sum,
    const int M, const int K
) {
    local float slm_sum[8];
    const int m     = (int)get_group_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    if (m >= M) return;
    const int n_blk = K >> 7;

    global const ushort* xp = X_bf16 + (long)m * K;
    global char*         op = Out_i8 + (long)m * K;
    float sg_xhat_sum = 0.0f;

    for (int blk = sg; blk < n_blk; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xraw = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)as_half(sraw[j]);
        }
        exl3_fwht128_sg16(v, lane);

        float gmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) gmax = fmax(gmax, fabs(v[j]));
        gmax = sub_group_reduce_max(gmax);
        const float scale = fmax(gmax / 127.0f, 1e-12f);
        const float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;

        int gsum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = clamp((int)rint(v[j] * inv_s), -127, 127);
            op[k0 + j * 16 + lane] = (char)q;
            gsum += q;
        }
        gsum = sub_group_reduce_add(gsum);
        if (lane == 0) {
            Sx[(long)blk * M + m] = scale;
            sg_xhat_sum += scale * (float)gsum;
        }
    }
    if (lane == 0) slm_sum[sg] = sg_xhat_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) tot += slm_sum[s];
        Xhat_sum[m] = tot;
    }
}

// 1.3 Routed MoE input rotation -> FP16 (supports both decode Perm==0 and sorted prefill Perm!=0)
//     Grid: (K / 128, P, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_input_had128_bf16(
    global const ushort* restrict X_bf16,
    global const half*   restrict Suh,
    global const int*    restrict Ids,
    global const int*    restrict Perm,
    global half*         restrict Out_f16,
    const int P, const int K, const int E, const int in_div
) {
    const int blk  = (int)get_group_id(0);
    const int pos  = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int k0   = blk * 128;
    const int orig = (Perm != 0) ? Perm[pos] : pos;
    const int e    = Ids[orig];
    if (e < 0 || e >= E) {
        const ushort8 z = (ushort8)(0);
        intel_sub_group_block_write_us8((global ushort*)(Out_f16 + (long)pos * K + k0), z);
        return;
    }
    const int in_row = orig / in_div;
    const ushort8 xraw = intel_sub_group_block_read_us8(X_bf16 + (long)in_row * K + k0);
    const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + (long)e * K + k0));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)as_half(sraw[j]);
    }
    exl3_fwht128_sg16(v, lane);
    ushort8 out_h;
    #pragma unroll
    for (int j = 0; j < 8; ++j) out_h[j] = as_ushort((half)v[j]);
    intel_sub_group_block_write_us8((global ushort*)(Out_f16 + (long)pos * K + k0), out_h);
}

// 1.3b Fused Routed MoE Gate+Up input rotation -> two FP16 buffers (reads X_bf16 ONCE!)
//      Grid: (K / 128, P, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_input_had128_gu_bf16(
    global const ushort* restrict X_bf16,
    global const half*   restrict Suh_g,
    global const half*   restrict Suh_u,
    global const int*    restrict Ids,
    global const int*    restrict Perm,
    global half*         restrict Out_g_f16,
    global half*         restrict Out_u_f16,
    const int P, const int K, const int E, const int in_div
) {
    const int blk  = (int)get_group_id(0);
    const int pos  = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int k0   = blk * 128;
    const int orig = (Perm != 0) ? Perm[pos] : pos;
    const int e    = Ids[orig];
    if (e < 0 || e >= E) {
        const ushort8 z = (ushort8)(0);
        intel_sub_group_block_write_us8((global ushort*)(Out_g_f16 + (long)pos * K + k0), z);
        intel_sub_group_block_write_us8((global ushort*)(Out_u_f16 + (long)pos * K + k0), z);
        return;
    }
    const int in_row = orig / in_div;
    const ushort8 xraw = intel_sub_group_block_read_us8(X_bf16 + (long)in_row * K + k0);
    const ushort8 sg_r = intel_sub_group_block_read_us8((global const ushort*)(Suh_g + (long)e * K + k0));
    const ushort8 su_r = intel_sub_group_block_read_us8((global const ushort*)(Suh_u + (long)e * K + k0));
    float vg[8], vu[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float xf = intel_convert_as_bfloat16_float(xraw[j]);
        vg[j] = xf * (float)as_half(sg_r[j]);
        vu[j] = xf * (float)as_half(su_r[j]);
    }
    exl3_fwht128_sg16(vg, lane);
    exl3_fwht128_sg16(vu, lane);
    ushort8 og, ou;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        og[j] = as_ushort((half)vg[j]);
        ou[j] = as_ushort((half)vu[j]);
    }
    intel_sub_group_block_write_us8((global ushort*)(Out_g_f16 + (long)pos * K + k0), og);
    intel_sub_group_block_write_us8((global ushort*)(Out_u_f16 + (long)pos * K + k0), ou);
}

// 1.3e Routed MoE input rotation over an expert slab (one slot holds all parts of one expert, as in the DeepSeek-V4.1
//      VRAM expert pool). Pair pos reads X_bf16 row Rows[pos] (pos when Rows == 0) and the suh of projection z at
//      Slab + PairSlot[pos] * slot_bytes + suh_off_z. Same arithmetic as 1.1 (bit-exact, tests/test_dsv41_grouped_moe_gpu.cpp).
//      Grid: (K / 128, P, n_proj <= 2), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_input_had128_slab_bf16(
    global const ushort* restrict X_bf16,
    global const int*    restrict Rows,
    global const int*    restrict PairSlot,
    global const uchar*  restrict Slab,
    global half*                  Out0_f16,
    global half*                  Out1_f16,
    const ulong slot_bytes, const ulong suh_off0, const ulong suh_off1,
    const int P, const int K
) {
    const int blk  = (int)get_group_id(0);
    const int pos  = (int)get_group_id(1);
    const int proj = (int)get_group_id(2);
    const int lane = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int k0  = blk * 128;
    const int row = (Rows != 0) ? Rows[pos] : pos;
    global const half* Suh = (global const half*)(Slab + (ulong)PairSlot[pos] * slot_bytes + ((proj != 0) ? suh_off1 : suh_off0));
    global half* Out_f16 = (proj != 0) ? Out1_f16 : Out0_f16;

    const ushort8 xraw = intel_sub_group_block_read_us8(X_bf16 + (long)row * K + k0);
    const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + k0));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)as_half(sraw[j]);
    }
    exl3_fwht128_sg16(v, lane);
    ushort8 out_h;
    #pragma unroll
    for (int j = 0; j < 8; ++j) out_h[j] = as_ushort((half)v[j]);
    intel_sub_group_block_write_us8((global ushort*)(Out_f16 + (long)pos * K + k0), out_h);
}

// 1.3f Routed MoE input rotation + per-128-group INT8 quantization over an expert slab: the arithmetic of 1.2 for pair
//      pos, which reads X_bf16 row Rows[pos] (pos when Rows == 0) and the suh of projection z at
//      Slab + PairSlot[pos] * slot_bytes + suh_off_z. Out_z [P, K] (char), Sx_z [K/128, P], Xhat_z [P]
//      (bit-exact against 1.2, tests/test_dsv41_grouped_prefill_moe_gpu.cpp).
//      Grid: (P, n_proj <= 2, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_input_had128_actq_slab_g128(
    global const ushort* restrict X_bf16,
    global const int*    restrict Rows,
    global const int*    restrict PairSlot,
    global const uchar*  restrict Slab,
    global char*                  Out0_i8,
    global float*                 Sx0,
    global float*                 Xhat0,
    global char*                  Out1_i8,
    global float*                 Sx1,
    global float*                 Xhat1,
    const ulong slot_bytes, const ulong suh_off0, const ulong suh_off1,
    const int P, const int K
) {
    local float slm_sum[8];
    const int m     = (int)get_group_id(0);
    const int proj  = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    if (m >= P) return;
    const int n_blk = K >> 7;
    const int row   = (Rows != 0) ? Rows[m] : m;
    global const half* Suh = (global const half*)(Slab + (ulong)PairSlot[m] * slot_bytes + ((proj != 0) ? suh_off1 : suh_off0));
    global float* Sx       = (proj != 0) ? Sx1 : Sx0;
    global float* Xhat_sum = (proj != 0) ? Xhat1 : Xhat0;

    global const ushort* xp = X_bf16 + (long)row * K;
    global char*         op = ((proj != 0) ? Out1_i8 : Out0_i8) + (long)m * K;
    float sg_xhat_sum = 0.0f;

    for (int blk = sg; blk < n_blk; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xraw = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)as_half(sraw[j]);
        }
        exl3_fwht128_sg16(v, lane);

        float gmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) gmax = fmax(gmax, fabs(v[j]));
        gmax = sub_group_reduce_max(gmax);
        const float scale = fmax(gmax / 127.0f, 1e-12f);
        const float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;

        int gsum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = clamp((int)rint(v[j] * inv_s), -127, 127);
            op[k0 + j * 16 + lane] = (char)q;
            gsum += q;
        }
        gsum = sub_group_reduce_add(gsum);
        if (lane == 0) {
            Sx[(long)blk * P + m] = scale;
            sg_xhat_sum += scale * (float)gsum;
        }
    }
    if (lane == 0) slm_sum[sg] = sg_xhat_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) tot += slm_sum[s];
        Xhat_sum[m] = tot;
    }
}

inline float exl3_fwht16_fast(float x, const uint m1, const uint m2, const uint m4, const uint m8) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = o + as_float(as_uint(x) ^ m1);
    o = sub_group_shuffle_xor(x, 2); x = o + as_float(as_uint(x) ^ m2);
    o = sub_group_shuffle_xor(x, 4); x = o + as_float(as_uint(x) ^ m4);
    o = sub_group_shuffle_xor(x, 8); x = o + as_float(as_uint(x) ^ m8);
    return x;
}

inline void exl3_fwht128_sg16_fast(float v[8], const uint m1, const uint m2, const uint m4, const uint m8) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = exl3_fwht16_fast(v[j], m1, m2, m4, m8);
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * EXL3_INV_SQRT128;
        v[j + 4] = (a - b) * EXL3_INV_SQRT128;
    }
}

// 1.3b Sorted-row sequential dual Gate+Up MoE input rotation -> FP16 + exact FP16 row sums Asum_g/Asum_u.
//      Reads L2-resident X_bf16[Perm[pos]/top_k] and L1-hot expert Suh_g/Suh_u; writes 100% sequential 256B rows.
//      Grid: (P, 1, 1), Local: (256, 1, 1) (16 SGs = 128-GRF, 0 B spill)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_input_had128_gu_pos_f16(
    global const ushort* restrict X_bf16,    // [M, K] BF16
    global const half*   restrict Suh_g,     // [E, K] FP16
    global const half*   restrict Suh_u,     // [E, K] FP16
    global const int*    restrict Ids,       // [P]
    global const int*    restrict Perm,      // [P] sorted pos -> orig (m * top_k + ki)
    global half*         restrict Out_g_f16, // [P, K] FP16
    global half*         restrict Out_u_f16, // [P, K] FP16
    global float*        restrict Asum_g,    // [P] FP32
    global float*        restrict Asum_u,    // [P] FP32
    const int P, const int K, const int E, const int top_k
) {
    local float slm_g[16];
    local float slm_u[16];
    const int pos   = (int)get_group_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int orig  = Perm[pos];
    const int e     = Ids[orig];
    const int n_blk = K >> 7;
    float sg_g = 0.0f, sg_u = 0.0f;
    if (e < 0 || e >= E) {
        for (int blk = sg; blk < n_blk; blk += 16) {
            const int k0 = blk * 128;
            const ushort8 z = (ushort8)(0);
            intel_sub_group_block_write_us8((global ushort*)(Out_g_f16 + (long)pos * K + k0), z);
            intel_sub_group_block_write_us8((global ushort*)(Out_u_f16 + (long)pos * K + k0), z);
        }
        if (sg == 0 && lane == 0) { Asum_g[pos] = 0.0f; Asum_u[pos] = 0.0f; }
        return;
    }
    const int tok = orig / top_k;
    global const ushort* xp  = X_bf16 + (long)tok * K;
    global const half*   sgp = Suh_g  + (long)e * K;
    global const half*   sup = Suh_u  + (long)e * K;
    const uint m1 = (lane & 1) ? 0x80000000u : 0u;
    const uint m2 = (lane & 2) ? 0x80000000u : 0u;
    const uint m4 = (lane & 4) ? 0x80000000u : 0u;
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;
    for (int blk = sg; blk < n_blk; blk += 16) {
        const int k0 = blk * 128;
        const ushort8 xr  = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sgr = intel_sub_group_block_read_us8((global const ushort*)(sgp + k0));
        const ushort8 sur = intel_sub_group_block_read_us8((global const ushort*)(sup + k0));
        float vg[8], vu[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xf = intel_convert_as_bfloat16_float(xr[j]);
            vg[j] = xf * (float)as_half(sgr[j]);
            vu[j] = xf * (float)as_half(sur[j]);
        }
        exl3_fwht128_sg16_fast(vg, m1, m2, m4, m8);
        exl3_fwht128_sg16_fast(vu, m1, m2, m4, m8);
        ushort8 og, ou;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const half hg = (half)vg[j];
            const half hu = (half)vu[j];
            og[j] = as_ushort(hg);
            ou[j] = as_ushort(hu);
            sg_g += (float)hg;
            sg_u += (float)hu;
        }
        intel_sub_group_block_write_us8((global ushort*)(Out_g_f16 + (long)pos * K + k0), og);
        intel_sub_group_block_write_us8((global ushort*)(Out_u_f16 + (long)pos * K + k0), ou);
    }
    sg_g = sub_group_reduce_add(sg_g);
    sg_u = sub_group_reduce_add(sg_u);
    if (lane == 0) { slm_g[sg] = sg_g; slm_u[sg] = sg_u; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(slm_g[lane]);
        if (lane == 0) Asum_g[pos] = tot;
    } else if (sg == 1) {
        const float tot = sub_group_reduce_add(slm_u[lane]);
        if (lane == 0) Asum_u[pos] = tot;
    }
}

// 1.3c Sorted-row sequential dual Gate+Up MoE input rotation -> per-row symmetric INT8 + Sx + Xhat_sum.
//      Fast-path K == 2048 keeps vg[8]/vu[8] hot in registers across 1 barrier (zero re-reads, 128B coalesced uc8 stores).
//      Grid: (P, 1, 1), Local: (256, 1, 1) (16 SGs = 128-GRF, 0 B spill)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_input_had128_gu_pos_i8(
    global const ushort* restrict X_bf16,   // [M, K] BF16
    global const half*   restrict Suh_g,    // [E, K] FP16
    global const half*   restrict Suh_u,    // [E, K] FP16
    global const int*    restrict Ids,      // [P]
    global const int*    restrict Perm,     // [P] sorted pos -> orig (m * top_k + ki)
    global char*         restrict Out_g_i8, // [P, K] INT8
    global char*         restrict Out_u_i8, // [P, K] INT8
    global float*        restrict Sx_g,     // [P] FP32
    global float*        restrict Sx_u,     // [P] FP32
    global float*        restrict Asum_g,   // [P] FP32 (= Sx_g * sum(q_g))
    global float*        restrict Asum_u,   // [P] FP32 (= Sx_u * sum(q_u))
    const int P, const int K, const int E, const int top_k
) {
    local float slm_g[16];
    local float slm_u[16];
    const int pos   = (int)get_group_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int orig  = Perm[pos];
    const int e     = Ids[orig];
    const int n_blk = K >> 7;
    if (e < 0 || e >= E) {
        const uchar8 z = (uchar8)(0);
        for (int blk = sg; blk < n_blk; blk += 16) {
            const int k0 = blk * 128;
            intel_sub_group_block_write_uc8((global uchar*)(Out_g_i8 + (long)pos * K + k0), z);
            intel_sub_group_block_write_uc8((global uchar*)(Out_u_i8 + (long)pos * K + k0), z);
        }
        if (sg == 0 && lane == 0) {
            Sx_g[pos] = 1e-12f; Sx_u[pos] = 1e-12f;
            Asum_g[pos] = 0.0f; Asum_u[pos] = 0.0f;
        }
        return;
    }
    const int tok = orig / top_k;
    global const ushort* xp  = X_bf16 + (long)tok * K;
    global const half*   sgp = Suh_g  + (long)e * K;
    global const half*   sup = Suh_u  + (long)e * K;
    const uint m1 = (lane & 1) ? 0x80000000u : 0u;
    const uint m2 = (lane & 2) ? 0x80000000u : 0u;
    const uint m4 = (lane & 4) ? 0x80000000u : 0u;
    const uint m8 = (lane & 8) ? 0x80000000u : 0u;
    if (n_blk == 16) {
        const int k0 = sg * 128;
        const ushort8 xr  = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sgr = intel_sub_group_block_read_us8((global const ushort*)(sgp + k0));
        const ushort8 sur = intel_sub_group_block_read_us8((global const ushort*)(sup + k0));
        float vg[8], vu[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xf = intel_convert_as_bfloat16_float(xr[j]);
            vg[j] = xf * (float)as_half(sgr[j]);
            vu[j] = xf * (float)as_half(sur[j]);
        }
        exl3_fwht128_sg16_fast(vg, m1, m2, m4, m8);
        exl3_fwht128_sg16_fast(vu, m1, m2, m4, m8);
        float mg = 0.0f, mu = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { mg = fmax(mg, fabs(vg[j])); mu = fmax(mu, fabs(vu[j])); }
        mg = sub_group_reduce_max(mg);
        mu = sub_group_reduce_max(mu);
        if (lane == 0) { slm_g[sg] = mg; slm_u[sg] = mu; }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float rmg = sub_group_reduce_max(slm_g[lane]);
        const float rmu = sub_group_reduce_max(slm_u[lane]);
        const float sc_g = fmax(rmg / 127.0f, 1e-12f);
        const float sc_u = fmax(rmu / 127.0f, 1e-12f);
        const float ig = (rmg > 1e-12f) ? (127.0f / rmg) : 0.0f;
        const float iu = (rmu > 1e-12f) ? (127.0f / rmu) : 0.0f;
        uchar8 og, ou;
        int sum_g = 0, sum_u = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int qg = clamp((int)rint(vg[j] * ig), -127, 127);
            const int qu = clamp((int)rint(vu[j] * iu), -127, 127);
            og[j] = (uchar)(char)qg;
            ou[j] = (uchar)(char)qu;
            sum_g += qg;
            sum_u += qu;
        }
        intel_sub_group_block_write_uc8((global uchar*)(Out_g_i8 + (long)pos * K + k0), og);
        intel_sub_group_block_write_uc8((global uchar*)(Out_u_i8 + (long)pos * K + k0), ou);
        sum_g = sub_group_reduce_add(sum_g);
        sum_u = sub_group_reduce_add(sum_u);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane == 0) { slm_g[sg] = (float)sum_g; slm_u[sg] = (float)sum_u; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float tot = sub_group_reduce_add(slm_g[lane]);
            if (lane == 0) { Sx_g[pos] = sc_g; Asum_g[pos] = sc_g * tot; }
        } else if (sg == 1) {
            const float tot = sub_group_reduce_add(slm_u[lane]);
            if (lane == 0) { Sx_u[pos] = sc_u; Asum_u[pos] = sc_u * tot; }
        }
        return;
    }
    // General K % 128 == 0 fallback (2 passes)
    float mg = 0.0f, mu = 0.0f;
    for (int blk = sg; blk < n_blk; blk += 16) {
        const int k0 = blk * 128;
        const ushort8 xr  = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sgr = intel_sub_group_block_read_us8((global const ushort*)(sgp + k0));
        const ushort8 sur = intel_sub_group_block_read_us8((global const ushort*)(sup + k0));
        float vg[8], vu[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xf = intel_convert_as_bfloat16_float(xr[j]);
            vg[j] = xf * (float)as_half(sgr[j]);
            vu[j] = xf * (float)as_half(sur[j]);
        }
        exl3_fwht128_sg16_fast(vg, m1, m2, m4, m8);
        exl3_fwht128_sg16_fast(vu, m1, m2, m4, m8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) { mg = fmax(mg, fabs(vg[j])); mu = fmax(mu, fabs(vu[j])); }
    }
    mg = sub_group_reduce_max(mg);
    mu = sub_group_reduce_max(mu);
    if (lane == 0) { slm_g[sg] = mg; slm_u[sg] = mu; }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmg = sub_group_reduce_max(slm_g[lane]);
    const float rmu = sub_group_reduce_max(slm_u[lane]);
    const float sc_g = fmax(rmg / 127.0f, 1e-12f);
    const float sc_u = fmax(rmu / 127.0f, 1e-12f);
    const float ig = (rmg > 1e-12f) ? (127.0f / rmg) : 0.0f;
    const float iu = (rmu > 1e-12f) ? (127.0f / rmu) : 0.0f;
    int sum_g = 0, sum_u = 0;
    for (int blk = sg; blk < n_blk; blk += 16) {
        const int k0 = blk * 128;
        const ushort8 xr  = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sgr = intel_sub_group_block_read_us8((global const ushort*)(sgp + k0));
        const ushort8 sur = intel_sub_group_block_read_us8((global const ushort*)(sup + k0));
        float vg[8], vu[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xf = intel_convert_as_bfloat16_float(xr[j]);
            vg[j] = xf * (float)as_half(sgr[j]);
            vu[j] = xf * (float)as_half(sur[j]);
        }
        exl3_fwht128_sg16_fast(vg, m1, m2, m4, m8);
        exl3_fwht128_sg16_fast(vu, m1, m2, m4, m8);
        uchar8 og, ou;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int qg = clamp((int)rint(vg[j] * ig), -127, 127);
            const int qu = clamp((int)rint(vu[j] * iu), -127, 127);
            og[j] = (uchar)(char)qg;
            ou[j] = (uchar)(char)qu;
            sum_g += qg;
            sum_u += qu;
        }
        intel_sub_group_block_write_uc8((global uchar*)(Out_g_i8 + (long)pos * K + k0), og);
        intel_sub_group_block_write_uc8((global uchar*)(Out_u_i8 + (long)pos * K + k0), ou);
    }
    sum_g = sub_group_reduce_add(sum_g);
    sum_u = sub_group_reduce_add(sum_u);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) { slm_g[sg] = (float)sum_g; slm_u[sg] = (float)sum_u; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float tot = sub_group_reduce_add(slm_g[lane]);
        if (lane == 0) { Sx_g[pos] = sc_g; Asum_g[pos] = sc_g * tot; }
    } else if (sg == 1) {
        const float tot = sub_group_reduce_add(slm_u[lane]);
        if (lane == 0) { Sx_u[pos] = sc_u; Asum_u[pos] = sc_u * tot; }
    }
}

// XMX DPAS H_16 matrix (+/-1.0: 0x3F80 / 0xBF80, full FP32 10^38 range) for 8-cycle 16-point Sylvester FWHT
// via intel_sub_group_bf16_bf16_matrix_mad_k16 (overflow/denorm-proof for suh inputs, pre-svh & post-SiLU epilogues).
inline int8 exl3_build_h16_bf16_unit(const int lane) {
    int8 b;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const ushort h0 = (popcount((uint)((2 * i)     & lane)) & 1u) ? (ushort)0xBF80u : (ushort)0x3F80u;
        const ushort h1 = (popcount((uint)((2 * i + 1) & lane)) & 1u) ? (ushort)0xBF80u : (ushort)0x3F80u;
        b[i] = as_int((ushort2)(h0, h1));
    }
    return b;
}

inline short8 exl3_f32x8_to_bf16_s8(const float8 f) {
    return as_short8(intel_convert_bfloat168_as_ushort8(f));
}

// 1.3d Token-order dual Gate+Up MoE input rotation -> per-row symmetric INT8 + Sx + Asum (K == 2048, top_k <= 8 fast path).
//      1 WG per token: reads X_bf16[tok] ONCE into FP32 registers across all top_k experts, processes 2 experts per barrier
//      (halves barriers 8->4 & overlaps Suh loads!), multiplies by suh in FP32, runs 16-lane Hadamard in BF16 XMX DPAS,
//      folds 1/sqrt(128) into row scale sc, and scatters via InvPerm[orig]. 128-GRF, 0 B spill.
//      Grid: (M, 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_input_had128_gu_tok_i8(
    global const ushort* restrict X_bf16,   // [M, 2048] BF16
    global const half*   restrict Suh_g,    // [E, 2048] FP16
    global const half*   restrict Suh_u,    // [E, 2048] FP16
    global const int*    restrict Ids,      // [P]
    global const int*    restrict InvPerm,  // [P] orig -> sorted pos
    global char*         restrict Out_g_i8, // [P, 2048] INT8
    global char*         restrict Out_u_i8, // [P, 2048] INT8
    global float*        restrict Sx_g,     // [P] FP32
    global float*        restrict Sx_u,     // [P] FP32
    global float*        restrict Asum_g,   // [P] FP32
    global float*        restrict Asum_u,   // [P] FP32
    const int M, const int K, const int E, const int top_k
) {
    local float slm_mg[8][16], slm_mu[8][16], slm_sg[8][16], slm_su[8][16], slm_scg[8], slm_scu[8];
    local int   slm_pos[8];
    const int tok  = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (tok >= M || top_k > 8) return;
    const int k0 = sg * 128;
    const ushort8 xr = intel_sub_group_block_read_us8(X_bf16 + (long)tok * K + k0);
    float8 xf;
    #pragma unroll
    for (int j = 0; j < 8; ++j) xf[j] = intel_convert_as_bfloat16_float(xr[j]);
    const int8 h16_b = exl3_build_h16_bf16_unit(lane);
    const int base_orig = tok * top_k;
    for (int ki = 0; ki < top_k; ki += 2) {
        const int orig0 = base_orig + ki;
        const int e0    = Ids[orig0];
        const int pos0  = InvPerm[orig0];
        const bool ok0  = (e0 >= 0 && e0 < E);
        const bool has1 = (ki + 1 < top_k);
        const int orig1 = has1 ? (orig0 + 1) : orig0;
        const int e1    = has1 ? Ids[orig1] : -1;
        const int pos1  = has1 ? InvPerm[orig1] : 0;
        const bool ok1  = has1 && (e1 >= 0 && e1 < E);
        if (sg == 0 && lane == 0) {
            slm_pos[ki] = pos0;
            if (has1) slm_pos[ki + 1] = pos1;
        }
        ushort8 sgr0 = (ushort8)(0), sur0 = (ushort8)(0);
        ushort8 sgr1 = (ushort8)(0), sur1 = (ushort8)(0);
        if (ok0) {
            sgr0 = intel_sub_group_block_read_us8((global const ushort*)(Suh_g + (long)e0 * K + k0));
            sur0 = intel_sub_group_block_read_us8((global const ushort*)(Suh_u + (long)e0 * K + k0));
        }
        if (ok1) {
            sgr1 = intel_sub_group_block_read_us8((global const ushort*)(Suh_g + (long)e1 * K + k0));
            sur1 = intel_sub_group_block_read_us8((global const ushort*)(Suh_u + (long)e1 * K + k0));
        }
        float vg0[8], vu0[8], vg1[8], vu1[8];
        if (ok0) {
            float8 xg, xu;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { xg[j] = xf[j] * (float)as_half(sgr0[j]); xu[j] = xf[j] * (float)as_half(sur0[j]); }
            const float8 tg = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(xg), h16_b, (float8)(0.0f));
            const float8 tu = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(xu), h16_b, (float8)(0.0f));
            {
                const float a0 = tg.s0 + tg.s1, a1 = tg.s0 - tg.s1, a2 = tg.s2 + tg.s3, a3 = tg.s2 - tg.s3;
                const float a4 = tg.s4 + tg.s5, a5 = tg.s4 - tg.s5, a6 = tg.s6 + tg.s7, a7 = tg.s6 - tg.s7;
                const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
                const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
                vg0[0] = b0 + b4; vg0[1] = b1 + b5; vg0[2] = b2 + b6; vg0[3] = b3 + b7;
                vg0[4] = b0 - b4; vg0[5] = b1 - b5; vg0[6] = b2 - b6; vg0[7] = b3 - b7;
            }
            {
                const float a0 = tu.s0 + tu.s1, a1 = tu.s0 - tu.s1, a2 = tu.s2 + tu.s3, a3 = tu.s2 - tu.s3;
                const float a4 = tu.s4 + tu.s5, a5 = tu.s4 - tu.s5, a6 = tu.s6 + tu.s7, a7 = tu.s6 - tu.s7;
                const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
                const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
                vu0[0] = b0 + b4; vu0[1] = b1 + b5; vu0[2] = b2 + b6; vu0[3] = b3 + b7;
                vu0[4] = b0 - b4; vu0[5] = b1 - b5; vu0[6] = b2 - b6; vu0[7] = b3 - b7;
            }
            float mg = 0.0f, mu = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { mg = fmax(mg, fabs(vg0[j])); mu = fmax(mu, fabs(vu0[j])); }
            mg = sub_group_reduce_max(mg);
            mu = sub_group_reduce_max(mu);
            if (lane == 0) { slm_mg[ki][sg] = mg; slm_mu[ki][sg] = mu; }
        } else {
            const uchar8 z = (uchar8)(0);
            intel_sub_group_block_write_uc8((global uchar*)(Out_g_i8 + (long)pos0 * K + k0), z);
            intel_sub_group_block_write_uc8((global uchar*)(Out_u_i8 + (long)pos0 * K + k0), z);
            if (lane == 0) {
                slm_mg[ki][sg] = 0.0f; slm_mu[ki][sg] = 0.0f;
                slm_sg[ki][sg] = 0.0f; slm_su[ki][sg] = 0.0f;
                if (sg == 0) { slm_scg[ki] = 1e-12f; slm_scu[ki] = 1e-12f; }
            }
        }
        if (ok1) {
            float8 xg, xu;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { xg[j] = xf[j] * (float)as_half(sgr1[j]); xu[j] = xf[j] * (float)as_half(sur1[j]); }
            const float8 tg = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(xg), h16_b, (float8)(0.0f));
            const float8 tu = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(xu), h16_b, (float8)(0.0f));
            {
                const float a0 = tg.s0 + tg.s1, a1 = tg.s0 - tg.s1, a2 = tg.s2 + tg.s3, a3 = tg.s2 - tg.s3;
                const float a4 = tg.s4 + tg.s5, a5 = tg.s4 - tg.s5, a6 = tg.s6 + tg.s7, a7 = tg.s6 - tg.s7;
                const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
                const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
                vg1[0] = b0 + b4; vg1[1] = b1 + b5; vg1[2] = b2 + b6; vg1[3] = b3 + b7;
                vg1[4] = b0 - b4; vg1[5] = b1 - b5; vg1[6] = b2 - b6; vg1[7] = b3 - b7;
            }
            {
                const float a0 = tu.s0 + tu.s1, a1 = tu.s0 - tu.s1, a2 = tu.s2 + tu.s3, a3 = tu.s2 - tu.s3;
                const float a4 = tu.s4 + tu.s5, a5 = tu.s4 - tu.s5, a6 = tu.s6 + tu.s7, a7 = tu.s6 - tu.s7;
                const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
                const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
                vu1[0] = b0 + b4; vu1[1] = b1 + b5; vu1[2] = b2 + b6; vu1[3] = b3 + b7;
                vu1[4] = b0 - b4; vu1[5] = b1 - b5; vu1[6] = b2 - b6; vu1[7] = b3 - b7;
            }
            float mg = 0.0f, mu = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { mg = fmax(mg, fabs(vg1[j])); mu = fmax(mu, fabs(vu1[j])); }
            mg = sub_group_reduce_max(mg);
            mu = sub_group_reduce_max(mu);
            if (lane == 0) { slm_mg[ki + 1][sg] = mg; slm_mu[ki + 1][sg] = mu; }
        } else if (has1) {
            const uchar8 z = (uchar8)(0);
            intel_sub_group_block_write_uc8((global uchar*)(Out_g_i8 + (long)pos1 * K + k0), z);
            intel_sub_group_block_write_uc8((global uchar*)(Out_u_i8 + (long)pos1 * K + k0), z);
            if (lane == 0) {
                slm_mg[ki + 1][sg] = 0.0f; slm_mu[ki + 1][sg] = 0.0f;
                slm_sg[ki + 1][sg] = 0.0f; slm_su[ki + 1][sg] = 0.0f;
                if (sg == 0) { slm_scg[ki + 1] = 1e-12f; slm_scu[ki + 1] = 1e-12f; }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ok0) {
            const float rmg_raw = sub_group_reduce_max(slm_mg[ki][lane]);
            const float rmu_raw = sub_group_reduce_max(slm_mu[ki][lane]);
            const float sc_g = fmax(rmg_raw * (EXL3_INV_SQRT128 / 127.0f), 1e-12f);
            const float sc_u = fmax(rmu_raw * (EXL3_INV_SQRT128 / 127.0f), 1e-12f);
            const float ig = (rmg_raw * EXL3_INV_SQRT128 > 1e-12f) ? (127.0f * native_recip(rmg_raw)) : 0.0f;
            const float iu = (rmu_raw * EXL3_INV_SQRT128 > 1e-12f) ? (127.0f * native_recip(rmu_raw)) : 0.0f;
            uchar8 og, ou;
            int sum_g = 0, sum_u = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int qg = clamp((int)rint(vg0[j] * ig), -127, 127);
                const int qu = clamp((int)rint(vu0[j] * iu), -127, 127);
                og[j] = (uchar)(char)qg; ou[j] = (uchar)(char)qu;
                sum_g += qg; sum_u += qu;
            }
            intel_sub_group_block_write_uc8((global uchar*)(Out_g_i8 + (long)pos0 * K + k0), og);
            intel_sub_group_block_write_uc8((global uchar*)(Out_u_i8 + (long)pos0 * K + k0), ou);
            sum_g = sub_group_reduce_add(sum_g);
            sum_u = sub_group_reduce_add(sum_u);
            if (lane == 0) {
                slm_sg[ki][sg] = (float)sum_g; slm_su[ki][sg] = (float)sum_u;
                if (sg == 0) { slm_scg[ki] = sc_g; slm_scu[ki] = sc_u; }
            }
        }
        if (ok1) {
            const float rmg_raw = sub_group_reduce_max(slm_mg[ki + 1][lane]);
            const float rmu_raw = sub_group_reduce_max(slm_mu[ki + 1][lane]);
            const float sc_g = fmax(rmg_raw * (EXL3_INV_SQRT128 / 127.0f), 1e-12f);
            const float sc_u = fmax(rmu_raw * (EXL3_INV_SQRT128 / 127.0f), 1e-12f);
            const float ig = (rmg_raw * EXL3_INV_SQRT128 > 1e-12f) ? (127.0f * native_recip(rmg_raw)) : 0.0f;
            const float iu = (rmu_raw * EXL3_INV_SQRT128 > 1e-12f) ? (127.0f * native_recip(rmu_raw)) : 0.0f;
            uchar8 og, ou;
            int sum_g = 0, sum_u = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int qg = clamp((int)rint(vg1[j] * ig), -127, 127);
                const int qu = clamp((int)rint(vu1[j] * iu), -127, 127);
                og[j] = (uchar)(char)qg; ou[j] = (uchar)(char)qu;
                sum_g += qg; sum_u += qu;
            }
            intel_sub_group_block_write_uc8((global uchar*)(Out_g_i8 + (long)pos1 * K + k0), og);
            intel_sub_group_block_write_uc8((global uchar*)(Out_u_i8 + (long)pos1 * K + k0), ou);
            sum_g = sub_group_reduce_add(sum_g);
            sum_u = sub_group_reduce_add(sum_u);
            if (lane == 0) {
                slm_sg[ki + 1][sg] = (float)sum_g; slm_su[ki + 1][sg] = (float)sum_u;
                if (sg == 0) { slm_scg[ki + 1] = sc_g; slm_scu[ki + 1] = sc_u; }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < top_k) {
        const float tot_g = sub_group_reduce_add(slm_sg[sg][lane]);
        const float tot_u = sub_group_reduce_add(slm_su[sg][lane]);
        if (lane == 0) {
            const int pos = slm_pos[sg];
            Sx_g[pos] = slm_scg[sg];
            Asum_g[pos] = slm_scg[sg] * tot_g;
            Sx_u[pos] = slm_scu[sg];
            Asum_u[pos] = slm_scu[sg] * tot_u;
        }
    }
}

// 1.4 Routed MoE input rotation + per-128-group INT8 quantization (supports Perm==0 and Perm!=0)
//     Grid: (P, 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_input_had128_actq_g128(
    global const ushort* restrict X_bf16,
    global const half*   restrict Suh,
    global const int*    restrict Ids,
    global const int*    restrict Perm,
    global char*         restrict Out_i8,
    global float*        restrict Sx,
    global float*        restrict Xhat_sum,
    const int P, const int K, const int E, const int in_div
) {
    local float slm_sum[8];
    const int pos   = (int)get_group_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int n_blk = K >> 7;
    const int orig  = (Perm != 0) ? Perm[pos] : pos;
    const int e     = Ids[orig];
    global char* op = Out_i8 + (long)pos * K;

    if (e < 0 || e >= E) {
        for (int blk = sg; blk < n_blk; blk += 8) {
            const int k0 = blk * 128;
            #pragma unroll
            for (int j = 0; j < 8; ++j) op[k0 + j * 16 + lane] = (char)0;
            if (lane == 0) Sx[(long)blk * P + pos] = 1e-12f;
        }
        if (sg == 0 && lane == 0) Xhat_sum[pos] = 0.0f;
        return;
    }

    const int in_row = orig / in_div;
    global const ushort* xp = X_bf16 + (long)in_row * K;
    global const half*   sp = Suh    + (long)e * K;
    float sg_xhat_sum = 0.0f;

    for (int blk = sg; blk < n_blk; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xraw = intel_sub_group_block_read_us8(xp + k0);
        const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(sp + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = intel_convert_as_bfloat16_float(xraw[j]) * (float)as_half(sraw[j]);
        }
        exl3_fwht128_sg16(v, lane);

        float gmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) gmax = fmax(gmax, fabs(v[j]));
        gmax = sub_group_reduce_max(gmax);
        const float scale = fmax(gmax / 127.0f, 1e-12f);
        const float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;

        int gsum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = clamp((int)rint(v[j] * inv_s), -127, 127);
            op[k0 + j * 16 + lane] = (char)q;
            gsum += q;
        }
        gsum = sub_group_reduce_add(gsum);
        if (lane == 0) {
            Sx[(long)blk * P + pos] = scale;
            sg_xhat_sum += scale * (float)gsum;
        }
    }
    if (lane == 0) slm_sum[sg] = sg_xhat_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) tot += slm_sum[s];
        Xhat_sum[pos] = tot;
    }
}

// 1.5 Fused MoE SwiGLU + down_proj suh + H128 -> FP16 (for decode & FP16 prefill)
//     Grid: (I / 128, P, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_silu_mul_had128_f16(
    global const ushort* restrict Gate_bf16,
    global const ushort* restrict Up_bf16,
    global const half*   restrict Suh,
    global const int*    restrict Ids,
    global const int*    restrict Perm,
    global half*         restrict Out_f16,
    const int P, const int I, const int E
) {
    const int blk  = (int)get_group_id(0);
    const int pos  = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int k0   = blk * 128;
    const int orig = (Perm != 0) ? Perm[pos] : pos;
    const int e    = Ids[orig];
    if (e < 0 || e >= E) {
        const ushort8 z = (ushort8)(0);
        intel_sub_group_block_write_us8((global ushort*)(Out_f16 + (long)pos * I + k0), z);
        return;
    }
    const ushort8 graw = intel_sub_group_block_read_us8(Gate_bf16 + (long)pos * I + k0);
    const ushort8 uraw = intel_sub_group_block_read_us8(Up_bf16   + (long)pos * I + k0);
    const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(Suh + (long)e * I + k0));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = intel_convert_as_bfloat16_float(graw[j]);
        const float u = intel_convert_as_bfloat16_float(uraw[j]);
        v[j] = (g / (1.0f + exp(-g))) * u * (float)as_half(sraw[j]);
    }
    exl3_fwht128_sg16(v, lane);
    ushort8 out_h;
    #pragma unroll
    for (int j = 0; j < 8; ++j) out_h[j] = as_ushort((half)v[j]);
    intel_sub_group_block_write_us8((global ushort*)(Out_f16 + (long)pos * I + k0), out_h);
}

// 1.6 Fused MoE SwiGLU + down_proj suh + H128 + per-128-group INT8 (for INT8 prefill)
//     Grid: (P, 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_silu_mul_had128_actq_g128(
    global const ushort* restrict Gate_bf16,
    global const ushort* restrict Up_bf16,
    global const half*   restrict Suh,
    global const int*    restrict Ids,
    global const int*    restrict Perm,
    global char*         restrict Out_i8,
    global float*        restrict Sx,
    global float*        restrict Xhat_sum,
    const int P, const int I, const int E
) {
    local float slm_sum[8];
    const int pos   = (int)get_group_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const int n_blk = I >> 7;
    const int orig  = (Perm != 0) ? Perm[pos] : pos;
    const int e     = Ids[orig];
    global char* op = Out_i8 + (long)pos * I;

    if (e < 0 || e >= E) {
        for (int blk = sg; blk < n_blk; blk += 8) {
            const int k0 = blk * 128;
            #pragma unroll
            for (int j = 0; j < 8; ++j) op[k0 + j * 16 + lane] = (char)0;
            if (lane == 0) Sx[(long)blk * P + pos] = 1e-12f;
        }
        if (sg == 0 && lane == 0) Xhat_sum[pos] = 0.0f;
        return;
    }

    global const ushort* gp = Gate_bf16 + (long)pos * I;
    global const ushort* up = Up_bf16   + (long)pos * I;
    global const half*   sp = Suh       + (long)e * I;
    float sg_xhat_sum = 0.0f;

    for (int blk = sg; blk < n_blk; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 graw = intel_sub_group_block_read_us8(gp + k0);
        const ushort8 uraw = intel_sub_group_block_read_us8(up + k0);
        const ushort8 sraw = intel_sub_group_block_read_us8((global const ushort*)(sp + k0));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = intel_convert_as_bfloat16_float(graw[j]);
            const float u = intel_convert_as_bfloat16_float(uraw[j]);
            v[j] = (g / (1.0f + exp(-g))) * u * (float)as_half(sraw[j]);
        }
        exl3_fwht128_sg16(v, lane);

        float gmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) gmax = fmax(gmax, fabs(v[j]));
        gmax = sub_group_reduce_max(gmax);
        const float scale = fmax(gmax / 127.0f, 1e-12f);
        const float inv_s = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;

        int gsum = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = clamp((int)rint(v[j] * inv_s), -127, 127);
            op[k0 + j * 16 + lane] = (char)q;
            gsum += q;
        }
        gsum = sub_group_reduce_add(gsum);
        if (lane == 0) {
            Sx[(long)blk * P + pos] = scale;
            sg_xhat_sum += scale * (float)gsum;
        }
    }
    if (lane == 0) slm_sum[sg] = sg_xhat_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) tot += slm_sum[s];
        Xhat_sum[pos] = tot;
    }
}

// 1.7 MoE weighted reduce across top_k routed experts (+ optional gated shared expert)
//     Grid: (ceil(H / 16), M, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void exl3_moe_weighted_reduce(
    global const ushort* restrict DownOut, // [M * top_k, H] BF16
    global const float*  restrict TopkW,   // [M * top_k] FP32
    global const ushort* restrict ShOut,   // [M, H] BF16 or 0
    global const float*  restrict ShGate,  // [M] FP32 or 0
    global ushort*       restrict Out,     // [M, H] BF16
    const int M, const int H, const int top_k
) {
    const int col = (int)get_group_id(0) * 16 + (int)get_sub_group_local_id();
    const int m   = (int)get_group_id(1);
    if (m >= M || col >= H) return;
    float acc = 0.0f;
    const long base_slot = (long)m * top_k;
    for (int s = 0; s < top_k; ++s) {
        const float w = TopkW[base_slot + s];
        const float y = intel_convert_as_bfloat16_float(DownOut[(base_slot + s) * H + col]);
        acc = fma(w, y, acc);
    }
    if (ShOut != 0) {
        const float sg_w = (ShGate != 0) ? ShGate[m] : 1.0f;
        acc = fma(sg_w, intel_convert_as_bfloat16_float(ShOut[(long)m * H + col]), acc);
    }
    Out[(long)m * H + col] = intel_convert_bfloat16_as_ushort(acc);
}

// =========================================================================
// PART 2: Decode / Verify Kernels (128-GRF module qwen4_exl3_decode128)
//   - Dense:   exl3_mul1_dense_dec_b{4,5,6,7,8,10,12,14,16} (M = 1..16, BF16 out)
//   - lm_head: exl3_mul1_lmhead_dec_b{8,10,12,16}           (M = 1..16, FP32 out)
//   - MoE:     exl3_mul1_moe_dec_b{4,5,6,7,8,10,12}         (P = M*top_k, BF16 out)
//   All strictly M-invariant (0 bit diffs M=1 vs M=4, 8, 16) and 0 B spill at 128-GRF!
// =========================================================================

#define EXL3_DEC_STORE_BF16(PTR, IDX, VAL) (PTR)[(IDX)] = intel_convert_bfloat16_as_ushort(VAL)
#define EXL3_DEC_STORE_F32(PTR, IDX, VAL)  (PTR)[(IDX)] = (VAL)

#define EXL3_DEC_EPI_M1_TYPED(ACC_SCALAR, ASUM_SCALAR, OUT_PTR, SVH_PTR, STORE_FN) {                                \
    const float _dot_w = fma((ACC_SCALAR), EXL3_C_MUL1_F32, (ASUM_SCALAR) * EXL3_D_MUL1_F32);                       \
    const float _val   = (apply_out_h128 != 0) ? exl3_fwht16_lane(_dot_w, lane) : _dot_w;                           \
    slm_part[ks][0][n_sg][lane] = _val;                                                                             \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                   \
    if (ks == 0 && col < N) {                                                                                       \
        float _res;                                                                                                 \
        if (apply_out_h128 != 0) {                                                                                  \
            const float _s0 = (slm_part[0][0][0][lane] + slm_part[1][0][0][lane]) + (slm_part[2][0][0][lane] + slm_part[3][0][0][lane]); \
            const float _s1 = (slm_part[0][0][1][lane] + slm_part[1][0][1][lane]) + (slm_part[2][0][1][lane] + slm_part[3][0][1][lane]); \
            const float _s2 = (slm_part[0][0][2][lane] + slm_part[1][0][2][lane]) + (slm_part[2][0][2][lane] + slm_part[3][0][2][lane]); \
            const float _s3 = (slm_part[0][0][3][lane] + slm_part[1][0][3][lane]) + (slm_part[2][0][3][lane] + slm_part[3][0][3][lane]); \
            const float _s4 = (slm_part[0][0][4][lane] + slm_part[1][0][4][lane]) + (slm_part[2][0][4][lane] + slm_part[3][0][4][lane]); \
            const float _s5 = (slm_part[0][0][5][lane] + slm_part[1][0][5][lane]) + (slm_part[2][0][5][lane] + slm_part[3][0][5][lane]); \
            const float _s6 = (slm_part[0][0][6][lane] + slm_part[1][0][6][lane]) + (slm_part[2][0][6][lane] + slm_part[3][0][6][lane]); \
            const float _s7 = (slm_part[0][0][7][lane] + slm_part[1][0][7][lane]) + (slm_part[2][0][7][lane] + slm_part[3][0][7][lane]); \
            _res = exl3_h8_row(_s0, _s1, _s2, _s3, _s4, _s5, _s6, _s7, n_sg);                                       \
        } else {                                                                                                    \
            _res = (slm_part[0][0][n_sg][lane] + slm_part[1][0][n_sg][lane]) +                                      \
                   (slm_part[2][0][n_sg][lane] + slm_part[3][0][n_sg][lane]);                                       \
        }                                                                                                           \
        STORE_FN((OUT_PTR), col, _res * (float)(SVH_PTR)[col]);                                                     \
    }                                                                                                               \
}

#define EXL3_DEC_EPI_SLICE_TYPED(ACC_VEC, ASUM_VEC, ROW_BASE, N_ROWS_SLICE, OUT_PTR, SVH_PTR, STORE_FN) {           \
    for (int _r = 0; _r < (N_ROWS_SLICE); ++_r) {                                                                   \
        const float _dot_w = fma((ACC_VEC)[_r], EXL3_C_MUL1_F32, (ASUM_VEC)[_r] * EXL3_D_MUL1_F32);                 \
        const float _val   = (apply_out_h128 != 0) ? exl3_fwht16_lane(_dot_w, lane) : _dot_w;                       \
        slm_part[ks][_r][n_sg][lane] = _val;                                                                        \
    }                                                                                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                   \
    if (col < N) {                                                                                                  \
        for (int _r = ks; _r < (N_ROWS_SLICE); _r += 4) {                                                           \
            float _res;                                                                                             \
            if (apply_out_h128 != 0) {                                                                              \
                const float _s0 = (slm_part[0][_r][0][lane] + slm_part[1][_r][0][lane]) + (slm_part[2][_r][0][lane] + slm_part[3][_r][0][lane]); \
                const float _s1 = (slm_part[0][_r][1][lane] + slm_part[1][_r][1][lane]) + (slm_part[2][_r][1][lane] + slm_part[3][_r][1][lane]); \
                const float _s2 = (slm_part[0][_r][2][lane] + slm_part[1][_r][2][lane]) + (slm_part[2][_r][2][lane] + slm_part[3][_r][2][lane]); \
                const float _s3 = (slm_part[0][_r][3][lane] + slm_part[1][_r][3][lane]) + (slm_part[2][_r][3][lane] + slm_part[3][_r][3][lane]); \
                const float _s4 = (slm_part[0][_r][4][lane] + slm_part[1][_r][4][lane]) + (slm_part[2][_r][4][lane] + slm_part[3][_r][4][lane]); \
                const float _s5 = (slm_part[0][_r][5][lane] + slm_part[1][_r][5][lane]) + (slm_part[2][_r][5][lane] + slm_part[3][_r][5][lane]); \
                const float _s6 = (slm_part[0][_r][6][lane] + slm_part[1][_r][6][lane]) + (slm_part[2][_r][6][lane] + slm_part[3][_r][6][lane]); \
                const float _s7 = (slm_part[0][_r][7][lane] + slm_part[1][_r][7][lane]) + (slm_part[2][_r][7][lane] + slm_part[3][_r][7][lane]); \
                _res = exl3_h8_row(_s0, _s1, _s2, _s3, _s4, _s5, _s6, _s7, n_sg);                                   \
            } else {                                                                                                \
                _res = (slm_part[0][_r][n_sg][lane] + slm_part[1][_r][n_sg][lane]) +                                \
                       (slm_part[2][_r][n_sg][lane] + slm_part[3][_r][n_sg][lane]);                                 \
            }                                                                                                       \
            STORE_FN((OUT_PTR), (long)((ROW_BASE) + _r) * N + col, _res * (float)(SVH_PTR)[col]);                   \
        }                                                                                                           \
    }                                                                                                               \
}

// Per-pair DPAS update helpers for decode (M==1 scalar and M==2..16 batched).
// Row sum `asum` is accumulated in FP32 in identical (blk, pair, lane) order across M==1 and M==2..16
// and reduced once via sub_group_reduce_add after the K-loop -> 100% bit-exact M-invariant, -50% DPAS, -8 GRFs!
#define EXL3_DEC_M1_PAIR(A0_S, A1_S, B0_T, B1_T) { \
    acc = intel_sub_group_f16_f16_matrix_mad_k16((A0_S), (B0_T), acc); \
    acc = intel_sub_group_f16_f16_matrix_mad_k16((A1_S), (B1_T), acc); \
}

#define EXL3_DEC_MB_PAIR(K_OFF, B0_T, B1_T) { \
    ushort _ab0[16]; \
    intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_f16, K * 2, M, K * 2, (int2)((K_OFF), 0), _ab0); \
    const short8 _a0 = as_short8(vload8(0, &_ab0[0])); \
    const short8 _a1 = as_short8(vload8(0, &_ab0[8])); \
    acc0 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, (B0_T), acc0); \
    acc0 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B1_T), acc0); \
    _Pragma("unroll") \
    for (int _r = 0; _r < 8; ++_r) asum0[_r] += (float)as_half(_ab0[_r]) + (float)as_half(_ab0[8 + _r]); \
    if (M > 8) { \
        ushort _ab1[16]; \
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)A_f16, K * 2, M, K * 2, (int2)((K_OFF), 8), _ab1); \
        const short8 _c0 = as_short8(vload8(0, &_ab1[0])); \
        const short8 _c1 = as_short8(vload8(0, &_ab1[8])); \
        acc1 = intel_sub_group_f16_f16_matrix_mad_k16(_c0, (B0_T), acc1); \
        acc1 = intel_sub_group_f16_f16_matrix_mad_k16(_c1, (B1_T), acc1); \
        _Pragma("unroll") \
        for (int _r = 0; _r < 8; ++_r) asum1[_r] += (float)as_half(_ab1[_r]) + (float)as_half(_ab1[8 + _r]); \
    } \
}

// =========================================================================
// Per-Bitrate 128-K Block Unpack + Step Macros (Shared by Dense, lm_head, MoE Decode!)
//   STEP_PAIR(P_IDX, B0_T, B1_T) runs on each of the 4 pairs P_IDX in 0..3 inside blk.
// =========================================================================

// --- b3 (rows_per_blk = 6, 1 load of 6 rows -> 2 halves x 3 rows) ---
#define EXL3_BLK_STEP_b3(W_PTR, TOT_R, BLK, TILE_FN, STEP_PAIR) { \
    const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 6)); \
    const uint _wa[6] = {_w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5}; \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint _r0 = _wa[_hi * 3 + 0], _r1 = _wa[_hi * 3 + 1], _r2 = _wa[_hi * 3 + 2]; \
        const uint _r0x = sub_group_shuffle_xor(_r0, 8); \
        const uint _r1x = sub_group_shuffle_xor(_r1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_r2, 8); \
        { \
            const uint _s0 = exl3_sel_lo(_r0, _r0x, ch); \
            const uint _s1 = exl3_sel_hi(_r0, _r0x, ch); \
            const uint _s2 = exl3_sel_lo(_r1, _r1x, ch); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b3_build_v4_from_w2(_s0, _s1, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 15u, 13u, 12u, 10u); \
            exl3_b3_build_v4_from_w2((_s1 << 16) | (_s2 >> 16), _s2 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 15u, 13u, 12u, 10u); \
            STEP_PAIR(_hi * 2 + 0, _b0, _b1); \
        } \
        { \
            const uint _s3 = exl3_sel_hi(_r1, _r1x, ch); \
            const uint _s4 = exl3_sel_lo(_r2, _r2x, ch); \
            const uint _s5 = exl3_sel_hi(_r2, _r2x, ch); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b3_build_v4_from_w2(_s3, _s4, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 15u, 13u, 12u, 10u); \
            exl3_b3_build_v4_from_w2((_s4 << 16) | (_s5 >> 16), _s5 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 15u, 13u, 12u, 10u); \
            STEP_PAIR(_hi * 2 + 1, _b0, _b1); \
        } \
    } \
}

// --- b4 (rows_per_blk = 8) ---
#define EXL3_BLK_STEP_b4(W_PTR, TOT_R, BLK, TILE_FN, STEP_PAIR) { \
    const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 8)); \
    const uint _wa[8] = {_w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7}; \
    _Pragma("unroll") \
    for (int _p = 0; _p < 4; ++_p) { \
        uint _v0, _v1, _v2, _v3; \
        exl3_b4_build_v4(_wa[2 * _p + 0], ch, &_v0, &_v1, &_v2, &_v3); \
        const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_wa[2 * _p + 1], ch, &_v0, &_v1, &_v2, &_v3); \
        const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        STEP_PAIR(_p, _b0, _b1); \
    } \
}

// --- b5 (rows_per_blk = 10, 2 halves x 5 rows) ---
#define EXL3_BLK_STEP_b5(W_PTR, TOT_R, BLK, TILE_FN, STEP_PAIR) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 10 + _hi * 5)); \
        const uint _r0x = sub_group_shuffle_xor(_w.s0, 8); \
        const uint _r1x = sub_group_shuffle_xor(_w.s1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_w.s2, 8); \
        const uint _r3x = sub_group_shuffle_xor(_w.s3, 8); \
        const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
        { \
            const uint _s0 = exl3_sel_lo(_w.s0, _r0x, ch); \
            const uint _s1 = exl3_sel_hi(_w.s0, _r0x, ch); \
            const uint _s2 = exl3_sel_lo(_w.s1, _r1x, ch); \
            const uint _s3 = exl3_sel_hi(_w.s1, _r1x, ch); \
            const uint _s4 = exl3_sel_lo(_w.s2, _r2x, ch); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b5_build_v4_from_w3(_s0, _s1, _s2, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
            exl3_b5_build_v4_from_w3((_s2 << 16) | (_s3 >> 16), (_s3 << 16) | (_s4 >> 16), _s4 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
            STEP_PAIR(_hi * 2 + 0, _b0, _b1); \
        } \
        { \
            const uint _s5 = exl3_sel_hi(_w.s2, _r2x, ch); \
            const uint _s6 = exl3_sel_lo(_w.s3, _r3x, ch); \
            const uint _s7 = exl3_sel_hi(_w.s3, _r3x, ch); \
            const uint _s8 = exl3_sel_lo(_w.s4, _r4x, ch); \
            const uint _s9 = exl3_sel_hi(_w.s4, _r4x, ch); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b5_build_v4_from_w3(_s5, _s6, _s7, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
            exl3_b5_build_v4_from_w3((_s7 << 16) | (_s8 >> 16), (_s8 << 16) | (_s9 >> 16), _s9 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
            STEP_PAIR(_hi * 2 + 1, _b0, _b1); \
        } \
    } \
}

// --- b6 (rows_per_blk = 12, m8 + m4) ---
#define EXL3_BLK_STEP_b6(W_PTR, TOT_R, BLK, TILE_FN, STEP_PAIR) { \
    const uint8 _w0 = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 12)); \
    const uint4 _w1 = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 12 + 8)); \
    const uint _wr[12] = {_w0.s0, _w0.s1, _w0.s2, _w0.s3, _w0.s4, _w0.s5, _w0.s6, _w0.s7, _w1.s0, _w1.s1, _w1.s2, _w1.s3}; \
    _Pragma("unroll") \
    for (int _p = 0; _p < 4; ++_p) { \
        const uint _ra  = _wr[3 * _p + 0], _rb = _wr[3 * _p + 1], _rc = _wr[3 * _p + 2]; \
        const uint _rax = sub_group_shuffle_xor(_ra, 8); \
        const uint _rbx = sub_group_shuffle_xor(_rb, 8); \
        const uint _rcx = sub_group_shuffle_xor(_rc, 8); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b6_build_v4_from_w3(exl3_sel_lo(_ra, _rax, ch), exl3_sel_hi(_ra, _rax, ch), exl3_sel_lo(_rb, _rbx, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        exl3_b6_build_v4_from_w3(exl3_sel_hi(_rb, _rbx, ch), exl3_sel_lo(_rc, _rcx, ch), exl3_sel_hi(_rc, _rcx, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        STEP_PAIR(_p, _b0, _b1); \
    } \
}

// --- b7 (rows_per_blk = 14, 2 halves x 7 rows) ---
#define EXL3_BLK_STEP_b7(W_PTR, TOT_R, BLK, TILE_FN, STEP_PAIR) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 14 + _hi * 7)); \
        const uint _r0x = sub_group_shuffle_xor(_w.s0, 8); \
        const uint _r1x = sub_group_shuffle_xor(_w.s1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_w.s2, 8); \
        const uint _r3x = sub_group_shuffle_xor(_w.s3, 8); \
        const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
        const uint _r5x = sub_group_shuffle_xor(_w.s5, 8); \
        const uint _r6x = sub_group_shuffle_xor(_w.s6, 8); \
        { \
            const uint _s0 = exl3_sel_lo(_w.s0, _r0x, ch); \
            const uint _s1 = exl3_sel_hi(_w.s0, _r0x, ch); \
            const uint _s2 = exl3_sel_lo(_w.s1, _r1x, ch); \
            const uint _s3 = exl3_sel_hi(_w.s1, _r1x, ch); \
            const uint _s4 = exl3_sel_lo(_w.s2, _r2x, ch); \
            const uint _s5 = exl3_sel_hi(_w.s2, _r2x, ch); \
            const uint _s6 = exl3_sel_lo(_w.s3, _r3x, ch); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b7_build_v4_from_w4(_s0, _s1, _s2, _s3, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
            exl3_b7_build_v4_from_w4((_s3 << 16) | (_s4 >> 16), (_s4 << 16) | (_s5 >> 16), (_s5 << 16) | (_s6 >> 16), _s6 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
            STEP_PAIR(_hi * 2 + 0, _b0, _b1); \
        } \
        { \
            const uint _s7  = exl3_sel_hi(_w.s3, _r3x, ch); \
            const uint _s8  = exl3_sel_lo(_w.s4, _r4x, ch); \
            const uint _s9  = exl3_sel_hi(_w.s4, _r4x, ch); \
            const uint _s10 = exl3_sel_lo(_w.s5, _r5x, ch); \
            const uint _s11 = exl3_sel_hi(_w.s5, _r5x, ch); \
            const uint _s12 = exl3_sel_lo(_w.s6, _r6x, ch); \
            const uint _s13 = exl3_sel_hi(_w.s6, _r6x, ch); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b7_build_v4_from_w4(_s7, _s8, _s9, _s10, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
            exl3_b7_build_v4_from_w4((_s10 << 16) | (_s11 >> 16), (_s11 << 16) | (_s12 >> 16), (_s12 << 16) | (_s13 >> 16), _s13 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
            STEP_PAIR(_hi * 2 + 1, _b0, _b1); \
        } \
    } \
}

// --- b8 (rows_per_blk = 16, 2 halves x 8 rows) ---
#define EXL3_BLK_STEP_b8(W_PTR, TOT_R, BLK, TILE_FN, STEP_PAIR) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 16 + _hi * 8)); \
        const uint _wr[8] = {_w.s0, _w.s1, _w.s2, _w.s3, _w.s4, _w.s5, _w.s6, _w.s7}; \
        _Pragma("unroll") \
        for (int _hp = 0; _hp < 2; ++_hp) { \
            uint _v0, _v1, _v2, _v3; \
            exl3_b8_build_v4(_wr[4 * _hp + 0], _wr[4 * _hp + 1], ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
            exl3_b8_build_v4(_wr[4 * _hp + 2], _wr[4 * _hp + 3], ch, &_v0, &_v1, &_v2, &_v3); \
            const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
            STEP_PAIR(_hi * 2 + _hp, _b0, _b1); \
        } \
    } \
}

// --- b10 (rows_per_blk = 20, 4 pairs x 5 rows) ---
#define EXL3_BLK_STEP_b10(W_PTR, TOT_R, BLK, TILE_FN, STEP_PAIR) { \
    _Pragma("unroll") \
    for (int _p = 0; _p < 4; ++_p) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 20 + _p * 5)); \
        const uint _r0x = sub_group_shuffle_xor(_w.s0, 8); \
        const uint _r1x = sub_group_shuffle_xor(_w.s1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_w.s2, 8); \
        const uint _r3x = sub_group_shuffle_xor(_w.s3, 8); \
        const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b10_build_v4_from_w5(exl3_sel_lo(_w.s0, _r0x, ch), exl3_sel_hi(_w.s0, _r0x, ch), \
                                  exl3_sel_lo(_w.s1, _r1x, ch), exl3_sel_hi(_w.s1, _r1x, ch), \
                                  exl3_sel_lo(_w.s2, _r2x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const int8 _b0 = TILE_FN(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
        exl3_b10_build_v4_from_w5(exl3_sel_hi(_w.s2, _r2x, ch), exl3_sel_lo(_w.s3, _r3x, ch), \
                                  exl3_sel_hi(_w.s3, _r3x, ch), exl3_sel_lo(_w.s4, _r4x, ch), \
                                  exl3_sel_hi(_w.s4, _r4x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const int8 _b1 = TILE_FN(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
        STEP_PAIR(_p, _b0, _b1); \
    } \
}

// --- b12 (rows_per_blk = 24, 4 pairs x 6 rows) ---
#define EXL3_BLK_STEP_b12(W_PTR, TOT_R, BLK, DIRECT_FN, STEP_PAIR) { \
    _Pragma("unroll") \
    for (int _p = 0; _p < 4; ++_p) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 24 + _p * 6)); \
        const int8 _b0 = DIRECT_FN(_w.s0, _w.s1, _w.s2, ch); \
        const int8 _b1 = DIRECT_FN(_w.s3, _w.s4, _w.s5, ch); \
        STEP_PAIR(_p, _b0, _b1); \
    } \
}

// --- b14 (rows_per_blk = 28, 4 pairs x 7 rows) ---
#define EXL3_BLK_STEP_b14(W_PTR, TOT_R, BLK, DIRECT_FN, STEP_PAIR) { \
    _Pragma("unroll") \
    for (int _p = 0; _p < 4; ++_p) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 28 + _p * 7)); \
        const uint _r0x = sub_group_shuffle_xor(_w.s0, 8); \
        const uint _r1x = sub_group_shuffle_xor(_w.s1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_w.s2, 8); \
        const uint _r3x = sub_group_shuffle_xor(_w.s3, 8); \
        const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
        const uint _r5x = sub_group_shuffle_xor(_w.s5, 8); \
        const uint _r6x = sub_group_shuffle_xor(_w.s6, 8); \
        const int8 _b0 = DIRECT_FN(exl3_sel_lo(_w.s0, _r0x, ch), exl3_sel_hi(_w.s0, _r0x, ch), \
                                   exl3_sel_lo(_w.s1, _r1x, ch), exl3_sel_hi(_w.s1, _r1x, ch), \
                                   exl3_sel_lo(_w.s2, _r2x, ch), exl3_sel_hi(_w.s2, _r2x, ch), \
                                   exl3_sel_lo(_w.s3, _r3x, ch), ch); \
        const int8 _b1 = DIRECT_FN(exl3_sel_hi(_w.s3, _r3x, ch), exl3_sel_lo(_w.s4, _r4x, ch), \
                                   exl3_sel_hi(_w.s4, _r4x, ch), exl3_sel_lo(_w.s5, _r5x, ch), \
                                   exl3_sel_hi(_w.s5, _r5x, ch), exl3_sel_lo(_w.s6, _r6x, ch), \
                                   exl3_sel_hi(_w.s6, _r6x, ch), ch); \
        STEP_PAIR(_p, _b0, _b1); \
    } \
}

// --- b16 (rows_per_blk = 32, 4 pairs x 8 rows) ---
#define EXL3_BLK_STEP_b16(W_PTR, TOT_R, BLK, DIRECT_FN, STEP_PAIR) { \
    _Pragma("unroll") \
    for (int _p = 0; _p < 4; ++_p) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, (BLK) * 32 + _p * 8)); \
        const int8 _b0 = DIRECT_FN(_w.s0, _w.s1, _w.s2, _w.s3, ch); \
        const int8 _b1 = DIRECT_FN(_w.s4, _w.s5, _w.s6, _w.s7, ch); \
        STEP_PAIR(_p, _b0, _b1); \
    } \
}

// --- Dense & lm_head decode body: needs A_f16, W_pack, Svh, Out, M, N, K, apply_out_h128 in scope. Shared by the dense
//     kernels and the slab-addressed grouped MoE kernels, so a grouped expert row is the dense kernel's row bit for bit.
#define EXL3_DENSE_DEC_BODY(ROWS_PER_BLK, BLK_MACRO, TILE_FN, STORE_FN) \
    local float slm_part[4][8][8][16]; \
    const int wg_n0 = (int)get_group_id(0) * 128; \
    const int sg    = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int ks    = sg >> 3; \
    const int n_sg  = sg & 7; \
    const int n0    = wg_n0 + n_sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    if (ks < n_blk) { \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_pack, N * 4, total_rows, N * 4, (int2)(n0, ks * (ROWS_PER_BLK))); \
    } \
    if (M == 1) { \
        float acc = 0.0f, asum = 0.0f; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = ks; blk < n_blk; blk += 4) { \
            if (blk + 4 < n_blk) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_pack, N * 4, total_rows, N * 4, (int2)(n0, (blk + 4) * (ROWS_PER_BLK))); \
            } \
            const ushort8 xraw = intel_sub_group_block_read_us8((global const ushort*)(A_f16 + blk * 128)); \
            asum += (float)as_half(xraw.s0) + (float)as_half(xraw.s1); \
            asum += (float)as_half(xraw.s2) + (float)as_half(xraw.s3); \
            asum += (float)as_half(xraw.s4) + (float)as_half(xraw.s5); \
            asum += (float)as_half(xraw.s6) + (float)as_half(xraw.s7); \
            BLK_MACRO(W_pack, total_rows, blk, TILE_FN, EXL3_DEC_M1_STEP); \
        } \
        asum = sub_group_reduce_add(asum); \
        EXL3_DEC_EPI_M1_TYPED(acc, asum, Out, Svh, STORE_FN); \
        return; \
    } \
    float8 acc0 = (float8)(0.0f), asum0 = (float8)(0.0f); \
    float8 acc1 = (float8)(0.0f), asum1 = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = ks; blk < n_blk; blk += 4) { \
        if (blk + 4 < n_blk) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_pack, N * 4, total_rows, N * 4, (int2)(n0, (blk + 4) * (ROWS_PER_BLK))); \
        } \
        BLK_MACRO(W_pack, total_rows, blk, TILE_FN, EXL3_DEC_MB_STEP); \
    } \
    _Pragma("unroll") \
    for (int _r = 0; _r < 8; ++_r) asum0[_r] = sub_group_reduce_add(asum0[_r]); \
    if (M > 8) { \
        _Pragma("unroll") \
        for (int _r = 0; _r < 8; ++_r) asum1[_r] = sub_group_reduce_add(asum1[_r]); \
    } \
    const int n0_rows = min(M, 8); \
    EXL3_DEC_EPI_SLICE_TYPED(acc0, asum0, 0, n0_rows, Out, Svh, STORE_FN); \
    if (M > 8) { \
        barrier(CLK_LOCAL_MEM_FENCE); \
        EXL3_DEC_EPI_SLICE_TYPED(acc1, asum1, 8, M - 8, Out, Svh, STORE_FN); \
    }

// --- Dense & lm_head Decode Kernel Generator (Grid: (ceil(N/128), 1, 1), Local: (512, 1, 1)) ---
#define EXL3_DEFINE_DENSE_DEC(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN, OUT_T, STORE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const half* restrict A_f16, \
    global const uint* restrict W_pack, \
    global const half* restrict Svh, \
    global OUT_T*      restrict Out, \
    const int M, const int N, const int K, const int apply_out_h128 \
) { \
    EXL3_DENSE_DEC_BODY(ROWS_PER_BLK, BLK_MACRO, TILE_FN, STORE_FN) \
}

// --- Grouped routed-MoE decode over an expert slab (one slot holds all parts of one expert, as in the DeepSeek-V4.1
//     VRAM expert pool). Grid: (ceil(N/128), n_groups, n_proj <= 2), Local: (512, 1, 1).
//     Group u = (slot Grp[3u], first row Grp[3u+1], rows Grp[3u+2] in 1..16): rows are contiguous in A_z / Out_z,
//     weights of projection z sit at Slab + slot * slot_bytes + {w,svh}_off_z. Runs EXL3_DENSE_DEC_BODY unchanged.
#define EXL3_DEFINE_MOE_DEC_SLAB(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const half*  A0_f16, \
    global const half*  A1_f16, \
    global const uchar* restrict Slab, \
    global const int*   restrict Grp, \
    global ushort*      Out0, \
    global ushort*      Out1, \
    const ulong slot_bytes, const ulong w_off0, const ulong svh_off0, const ulong w_off1, const ulong svh_off1, \
    const int N, const int K, const int apply_out_h128 \
) { \
    const int _u    = (int)get_group_id(1); \
    const int _proj = (int)get_group_id(2); \
    const int _row0 = Grp[3 * _u + 1]; \
    const int M     = Grp[3 * _u + 2]; \
    global const uchar* _slot = Slab + (ulong)Grp[3 * _u] * slot_bytes; \
    global const half* restrict A_f16  = ((_proj != 0) ? A1_f16 : A0_f16) + (long)_row0 * K; \
    global const uint* restrict W_pack = (global const uint*)(_slot + ((_proj != 0) ? w_off1 : w_off0)); \
    global const half* restrict Svh    = (global const half*)(_slot + ((_proj != 0) ? svh_off1 : svh_off0)); \
    global ushort*     restrict Out    = ((_proj != 0) ? Out1 : Out0) + (long)_row0 * N; \
    EXL3_DENSE_DEC_BODY(ROWS_PER_BLK, BLK_MACRO, TILE_FN, EXL3_DEC_STORE_BF16) \
}

#define EXL3_DEC_M1_STEP(P_IDX, B0_T, B1_T) \
    EXL3_DEC_M1_PAIR(as_short(xraw[2 * (P_IDX) + 0]), as_short(xraw[2 * (P_IDX) + 1]), (B0_T), (B1_T))
#define EXL3_DEC_MB_STEP(P_IDX, B0_T, B1_T) \
    EXL3_DEC_MB_PAIR(blk * 128 + (P_IDX) * 32, (B0_T), (B1_T))

// 10 Dense Decode Kernels (b3..b16, BF16 output)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b3,   6, EXL3_BLK_STEP_b3,  exl3_tile_f16_raw_from_v4, ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b4,   8, EXL3_BLK_STEP_b4,  exl3_tile_f16_raw_from_v4, ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b5,  10, EXL3_BLK_STEP_b5,  exl3_tile_f16_raw_from_v4, ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b6,  12, EXL3_BLK_STEP_b6,  exl3_tile_f16_raw_from_v4, ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b7,  14, EXL3_BLK_STEP_b7,  exl3_tile_f16_raw_from_v4, ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_raw_from_v4, ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4, ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw,     ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b14, 28, EXL3_BLK_STEP_b14, exl3_b14_tile_f16_raw,     ushort, EXL3_DEC_STORE_BF16)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_dense_dec_b16, 32, EXL3_BLK_STEP_b16, exl3_b16_tile_f16_raw,     ushort, EXL3_DEC_STORE_BF16)

// --- Split-K Dense Decode Kernels (Grid: (ceil(N/128), SK, 1), Local: (512, 1, 1)) ---
// Saturates 20..32 Xe-cores on narrow-N projections (N=512..2304) while staying strictly M-invariant across M=1..16.
// Pass 1 applies local FWHT16 (when apply_out_h128 != 0) and writes FP32 partials [SK, M, N]; Pass 2 sums SK partials
// in deterministic 0..SK-1 order, finishes H8 + Svh, and stores BF16.
#define EXL3_DEC_SK_EPI_M1(ACC_SCALAR, ASUM_SCALAR, PART_PTR) { \
    const float __dot_w = fma((ACC_SCALAR), EXL3_C_MUL1_F32, (ASUM_SCALAR) * EXL3_D_MUL1_F32); \
    const float __val   = (apply_out_h128 != 0) ? exl3_fwht16_lane(__dot_w, lane) : __dot_w; \
    slm_part[ks][0][n_sg][lane] = __val; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (ks == 0 && col < N) { \
        const float __sum = (slm_part[0][0][n_sg][lane] + slm_part[1][0][n_sg][lane]) + \
                            (slm_part[2][0][n_sg][lane] + slm_part[3][0][n_sg][lane]); \
        (PART_PTR)[(long)sk_id * (long)M * N + col] = __sum; \
    } \
}

#define EXL3_DEC_SK_EPI_SLICE(ACC_VEC, ASUM_VEC, ROW_BASE, N_ROWS_SLICE, PART_PTR) { \
    for (int __r = 0; __r < (N_ROWS_SLICE); ++__r) { \
        const float __dot_w = fma((ACC_VEC)[__r], EXL3_C_MUL1_F32, (ASUM_VEC)[__r] * EXL3_D_MUL1_F32); \
        const float __val   = (apply_out_h128 != 0) ? exl3_fwht16_lane(__dot_w, lane) : __dot_w; \
        slm_part[ks][__r][n_sg][lane] = __val; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (col < N) { \
        for (int __r = ks; __r < (N_ROWS_SLICE); __r += 4) { \
            const float __sum = (slm_part[0][__r][n_sg][lane] + slm_part[1][__r][n_sg][lane]) + \
                                (slm_part[2][__r][n_sg][lane] + slm_part[3][__r][n_sg][lane]); \
            (PART_PTR)[((long)sk_id * M + ((ROW_BASE) + __r)) * N + col] = __sum; \
        } \
    } \
}

#define EXL3_DENSE_DEC_SK_BODY(ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
    local float slm_part[4][8][8][16]; \
    const int wg_n0   = (int)get_group_id(0) * 128; \
    const int sk_id   = (int)get_group_id(1); \
    const int sk_num  = (int)get_num_groups(1); \
    const int sg      = (int)get_sub_group_id(); \
    const int lane    = (int)get_sub_group_local_id(); \
    const int ks      = sg >> 3; \
    const int n_sg    = sg & 7; \
    const int n0      = wg_n0 + n_sg * 16; \
    const int col     = n0 + lane; \
    const int ch      = lane >> 3; \
    const int n_blk   = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    const int ks_glob = sk_id * 4 + ks; \
    const int sk_step = sk_num * 4; \
    if (ks_glob < n_blk) { \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_pack, N * 4, total_rows, N * 4, (int2)(n0, ks_glob * (ROWS_PER_BLK))); \
    } \
    if (M == 1) { \
        float acc = 0.0f, asum = 0.0f; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = ks_glob; blk < n_blk; blk += sk_step) { \
            if (blk + sk_step < n_blk) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_pack, N * 4, total_rows, N * 4, (int2)(n0, (blk + sk_step) * (ROWS_PER_BLK))); \
            } \
            const ushort8 xraw = intel_sub_group_block_read_us8((global const ushort*)(A_f16 + blk * 128)); \
            asum += (float)as_half(xraw.s0) + (float)as_half(xraw.s1); \
            asum += (float)as_half(xraw.s2) + (float)as_half(xraw.s3); \
            asum += (float)as_half(xraw.s4) + (float)as_half(xraw.s5); \
            asum += (float)as_half(xraw.s6) + (float)as_half(xraw.s7); \
            BLK_MACRO(W_pack, total_rows, blk, TILE_FN, EXL3_DEC_M1_STEP); \
        } \
        asum = sub_group_reduce_add(asum); \
        EXL3_DEC_SK_EPI_M1(acc, asum, Part); \
        return; \
    } \
    float8 acc0 = (float8)(0.0f), asum0 = (float8)(0.0f); \
    float8 acc1 = (float8)(0.0f), asum1 = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = ks_glob; blk < n_blk; blk += sk_step) { \
        if (blk + sk_step < n_blk) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_pack, N * 4, total_rows, N * 4, (int2)(n0, (blk + sk_step) * (ROWS_PER_BLK))); \
        } \
        BLK_MACRO(W_pack, total_rows, blk, TILE_FN, EXL3_DEC_MB_STEP); \
    } \
    _Pragma("unroll") \
    for (int __r = 0; __r < 8; ++__r) asum0[__r] = sub_group_reduce_add(asum0[__r]); \
    if (M > 8) { \
        _Pragma("unroll") \
        for (int __r = 0; __r < 8; ++__r) asum1[__r] = sub_group_reduce_add(asum1[__r]); \
    } \
    const int n0_rows = min(M, 8); \
    EXL3_DEC_SK_EPI_SLICE(acc0, asum0, 0, n0_rows, Part); \
    if (M > 8) { \
        barrier(CLK_LOCAL_MEM_FENCE); \
        EXL3_DEC_SK_EPI_SLICE(acc1, asum1, 8, M - 8, Part); \
    }

#define EXL3_DEFINE_DENSE_DEC_SK(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const half* restrict A_f16, \
    global const uint* restrict W_pack, \
    global float*      restrict Part, \
    const int M, const int N, const int K, const int apply_out_h128 \
) { \
    EXL3_DENSE_DEC_SK_BODY(ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
}

EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b3,   6, EXL3_BLK_STEP_b3,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b4,   8, EXL3_BLK_STEP_b4,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b5,  10, EXL3_BLK_STEP_b5,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b6,  12, EXL3_BLK_STEP_b6,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b7,  14, EXL3_BLK_STEP_b7,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b14, 28, EXL3_BLK_STEP_b14, exl3_b14_tile_f16_raw)
EXL3_DEFINE_DENSE_DEC_SK(exl3_mul1_dense_dec_sk_b16, 32, EXL3_BLK_STEP_b16, exl3_b16_tile_f16_raw)

// Pass 2: deterministic Split-K reduction + H8 + Svh -> BF16 or FP32 (Grid: (ceil(N/128), M, 1), Local: (128, 1, 1))
#define EXL3_DEFINE_DENSE_DEC_SK_REDUCE(KNAME, OUT_T, STORE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const float* restrict Part, \
    global const half*  restrict Svh, \
    global OUT_T*       restrict Out, \
    const int M, const int N, const int SK, const int apply_out_h128 \
) { \
    local float slm_r[8][16]; \
    const int wg_n0 = (int)get_group_id(0) * 128; \
    const int m     = (int)get_group_id(1); \
    const int n_sg  = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int col   = wg_n0 + n_sg * 16 + lane; \
    float acc = 0.0f; \
    if (col < N) { \
        const long row_off = (long)m * N + col; \
        const long sk_stride = (long)M * N; \
        for (int s = 0; s < SK; ++s) acc += Part[(long)s * sk_stride + row_off]; \
    } \
    slm_r[n_sg][lane] = acc; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (col < N) { \
        float res; \
        if (apply_out_h128 != 0) { \
            res = exl3_h8_row(slm_r[0][lane], slm_r[1][lane], slm_r[2][lane], slm_r[3][lane], \
                              slm_r[4][lane], slm_r[5][lane], slm_r[6][lane], slm_r[7][lane], n_sg); \
        } else { \
            res = acc; \
        } \
        STORE_FN(Out + (long)m * N, col, res * (float)Svh[col]); \
    } \
}

EXL3_DEFINE_DENSE_DEC_SK_REDUCE(exl3_mul1_dense_dec_sk_reduce_bf16, ushort, EXL3_DEC_STORE_BF16)
// FP32 out (the lm_head kernels' output type): DeepSeek-V4.1 compressor wkv / wgate.
EXL3_DEFINE_DENSE_DEC_SK_REDUCE(exl3_mul1_dense_dec_sk_reduce_f32, float, EXL3_DEC_STORE_F32)

// 4 lm_head FP32 Logits Decode Kernels (b8, b10, b12, b16 -> FP32 output)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_lmhead_dec_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_raw_from_v4, float, EXL3_DEC_STORE_F32)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_lmhead_dec_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4, float, EXL3_DEC_STORE_F32)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_lmhead_dec_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw,     float, EXL3_DEC_STORE_F32)
EXL3_DEFINE_DENSE_DEC(exl3_mul1_lmhead_dec_b16, 32, EXL3_BLK_STEP_b16, exl3_b16_tile_f16_raw,     float, EXL3_DEC_STORE_F32)

// 10 slab-addressed grouped routed-MoE Decode Kernels (b3..b16, BF16 output, 1..16 rows per expert + dual projection)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b3,   6, EXL3_BLK_STEP_b3,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b4,   8, EXL3_BLK_STEP_b4,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b5,  10, EXL3_BLK_STEP_b5,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b6,  12, EXL3_BLK_STEP_b6,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b7,  14, EXL3_BLK_STEP_b7,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b14, 28, EXL3_BLK_STEP_b14, exl3_b14_tile_f16_raw)
EXL3_DEFINE_MOE_DEC_SLAB(exl3_mul1_moe_dec_slab_b16, 32, EXL3_BLK_STEP_b16, exl3_b16_tile_f16_raw)

// --- Routed MoE Decode Kernel Generator ---
// Grid: (ceil(N/128), gy, num_groups), Local: (512, 1, 1)
//   - gy = 1: single projection (A0, W0, Svh0, Out0)
//   - gy = 2: fused gate+up in one launch (get_group_id(1)==0 -> gate, ==1 -> up)
//   - Grp == 0 (M == 1 fast path): u in [0..P), e = TopkIds[u], exact M=1 scalar DPAS.
//   - Grp != 0 (M = 2..16 grouped path): u in [0..gs), e = Grp[u], reads W_e ONCE per 8-row slice
//     (covers 99.9%+ of experts in 1 pass, 0 B spill at 128-GRF); strictly bit-exact M-invariant (ndiff = 0)!
inline void exl3_moe_grp_load8(global const half* restrict A_base,
                               local const int*   restrict slm_pairs,
                               const int row_base, const int K, const int k_off,
                               short8* out_a0, short8* out_a1) {
    const ushort2 u0 = intel_sub_group_block_read_us2((global const ushort*)(A_base + (long)slm_pairs[row_base + 0] * K + k_off));
    const ushort2 u1 = intel_sub_group_block_read_us2((global const ushort*)(A_base + (long)slm_pairs[row_base + 1] * K + k_off));
    const ushort2 u2 = intel_sub_group_block_read_us2((global const ushort*)(A_base + (long)slm_pairs[row_base + 2] * K + k_off));
    const ushort2 u3 = intel_sub_group_block_read_us2((global const ushort*)(A_base + (long)slm_pairs[row_base + 3] * K + k_off));
    const ushort2 u4 = intel_sub_group_block_read_us2((global const ushort*)(A_base + (long)slm_pairs[row_base + 4] * K + k_off));
    const ushort2 u5 = intel_sub_group_block_read_us2((global const ushort*)(A_base + (long)slm_pairs[row_base + 5] * K + k_off));
    const ushort2 u6 = intel_sub_group_block_read_us2((global const ushort*)(A_base + (long)slm_pairs[row_base + 6] * K + k_off));
    const ushort2 u7 = intel_sub_group_block_read_us2((global const ushort*)(A_base + (long)slm_pairs[row_base + 7] * K + k_off));
    *out_a0 = as_short8((ushort8)(u0.s0, u1.s0, u2.s0, u3.s0, u4.s0, u5.s0, u6.s0, u7.s0));
    *out_a1 = as_short8((ushort8)(u0.s1, u1.s1, u2.s1, u3.s1, u4.s1, u5.s1, u6.s1, u7.s1));
}

#define EXL3_MOE_GRP2_STEP(P_IDX, B0_T, B1_T) { \
    const short2 _a0 = as_short2((ushort2)(x0[2 * (P_IDX) + 0], x1[2 * (P_IDX) + 0])); \
    const short2 _a1 = as_short2((ushort2)(x0[2 * (P_IDX) + 1], x1[2 * (P_IDX) + 1])); \
    acc2 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, (B0_T), acc2); \
    acc2 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B1_T), acc2); \
}

#define EXL3_MOE_GRP4_STEP(P_IDX, B0_T, B1_T) { \
    const short4 _a0 = as_short4((ushort4)(x0[2 * (P_IDX) + 0], x1[2 * (P_IDX) + 0], x2[2 * (P_IDX) + 0], x3[2 * (P_IDX) + 0])); \
    const short4 _a1 = as_short4((ushort4)(x0[2 * (P_IDX) + 1], x1[2 * (P_IDX) + 1], x2[2 * (P_IDX) + 1], x3[2 * (P_IDX) + 1])); \
    acc4 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, (B0_T), acc4); \
    acc4 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B1_T), acc4); \
}

#define EXL3_MOE_GRP_STEP(P_IDX, B0_T, B1_T) { \
    short8 _a0, _a1; \
    exl3_moe_grp_load8(A_base, slm_pairs, row_base, K, blk * 128 + (P_IDX) * 32, &_a0, &_a1); \
    acc0 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, (B0_T), acc0); \
    acc0 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, (B1_T), acc0); \
    const ushort8 _u0 = as_ushort8(_a0), _u1 = as_ushort8(_a1); \
    _Pragma("unroll") \
    for (int _r = 0; _r < 8; ++_r) asum0[_r] += (float)as_half(_u0[_r]) + (float)as_half(_u1[_r]); \
}

#define EXL3_DEC_EPI_SLICE_MOE_GRP(ACC_VEC, ASUM_VEC, ROW_BASE, N_ROWS_SLICE, OUT_BASE, SVH_PTR) {                 \
    for (int _r = 0; _r < (N_ROWS_SLICE); ++_r) {                                                                   \
        const float _dot_w = fma((ACC_VEC)[_r], EXL3_C_MUL1_F32, (ASUM_VEC)[_r] * EXL3_D_MUL1_F32);                 \
        const float _val   = (apply_out_h128 != 0) ? exl3_fwht16_lane(_dot_w, lane) : _dot_w;                       \
        slm_part[ks][_r][n_sg][lane] = _val;                                                                        \
    }                                                                                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                   \
    if (col < N) {                                                                                                  \
        for (int _r = ks; _r < (N_ROWS_SLICE); _r += 4) {                                                           \
            float _res;                                                                                             \
            if (apply_out_h128 != 0) {                                                                              \
                const float _s0 = (slm_part[0][_r][0][lane] + slm_part[1][_r][0][lane]) + (slm_part[2][_r][0][lane] + slm_part[3][_r][0][lane]); \
                const float _s1 = (slm_part[0][_r][1][lane] + slm_part[1][_r][1][lane]) + (slm_part[2][_r][1][lane] + slm_part[3][_r][1][lane]); \
                const float _s2 = (slm_part[0][_r][2][lane] + slm_part[1][_r][2][lane]) + (slm_part[2][_r][2][lane] + slm_part[3][_r][2][lane]); \
                const float _s3 = (slm_part[0][_r][3][lane] + slm_part[1][_r][3][lane]) + (slm_part[2][_r][3][lane] + slm_part[3][_r][3][lane]); \
                const float _s4 = (slm_part[0][_r][4][lane] + slm_part[1][_r][4][lane]) + (slm_part[2][_r][4][lane] + slm_part[3][_r][4][lane]); \
                const float _s5 = (slm_part[0][_r][5][lane] + slm_part[1][_r][5][lane]) + (slm_part[2][_r][5][lane] + slm_part[3][_r][5][lane]); \
                const float _s6 = (slm_part[0][_r][6][lane] + slm_part[1][_r][6][lane]) + (slm_part[2][_r][6][lane] + slm_part[3][_r][6][lane]); \
                const float _s7 = (slm_part[0][_r][7][lane] + slm_part[1][_r][7][lane]) + (slm_part[2][_r][7][lane] + slm_part[3][_r][7][lane]); \
                _res = exl3_h8_row(_s0, _s1, _s2, _s3, _s4, _s5, _s6, _s7, n_sg);                                   \
            } else {                                                                                                \
                _res = (slm_part[0][_r][n_sg][lane] + slm_part[1][_r][n_sg][lane]) +                                \
                       (slm_part[2][_r][n_sg][lane] + slm_part[3][_r][n_sg][lane]);                                 \
            }                                                                                                       \
            (OUT_BASE)[(long)slm_pairs[(ROW_BASE) + _r] * N + col] =                                                \
                intel_convert_bfloat16_as_ushort(_res * (float)(SVH_PTR)[col]);                                     \
        }                                                                                                           \
    }                                                                                                               \
}

#define EXL3_DEFINE_MOE_DEC(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const half* restrict A0_f16, \
    global const uint* restrict W0_pack, \
    global const half* restrict Svh0, \
    global ushort*     restrict Out0, \
    global const half* restrict A1_f16, \
    global const uint* restrict W1_pack, \
    global const half* restrict Svh1, \
    global ushort*     restrict Out1, \
    global const int*  restrict TopkIds, \
    global const int*  restrict Grp, \
    const int P, const int N, const int K, const int E, \
    const int top_k, const int gs, const int is_m16, const int apply_out_h128 \
) { \
    local float slm_part[4][8][8][16]; \
    local int   slm_pairs[32]; \
    const int wg_n0 = (int)get_group_id(0) * 128; \
    const int is_up = (int)get_group_id(1); \
    const int u     = (int)get_group_id(2); \
    const int sg    = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int ks    = sg >> 3; \
    const int n_sg  = sg & 7; \
    const int n0    = wg_n0 + n_sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    global const half* A_base   = (is_up != 0) ? A1_f16  : A0_f16; \
    global const uint* W_base   = (is_up != 0) ? W1_pack : W0_pack; \
    global const half* Svh_base = (is_up != 0) ? Svh1    : Svh0; \
    global ushort*     Out_base = (is_up != 0) ? Out1    : Out0; \
    int e = -1; \
    int n_tok = 0; \
    int p0 = 0; \
    if (Grp == 0) { \
        if (u >= P) return; \
        e = TopkIds[u]; \
        if (e < 0 || e >= E) { \
            if (ks == 0 && col < N) Out_base[(long)u * N + col] = (ushort)0; \
            return; \
        } \
        n_tok = 1; \
        p0 = u; \
    } else { \
        if (u >= gs) return; \
        e = Grp[u]; \
        if (e < 0 || e >= E) return; \
        const uint mask    = (uint)Grp[gs + u]; \
        const uint slot_lo = (uint)Grp[2 * gs + u]; \
        const uint slot_hi = (is_m16 != 0) ? (uint)Grp[3 * gs + u] : 0u; \
        const uint slot_2  = (is_m16 >= 2) ? (uint)Grp[4 * gs + u] : 0u; \
        const uint slot_3  = (is_m16 >= 2) ? (uint)Grp[5 * gs + u] : 0u; \
        n_tok = popcount(mask); \
        if (n_tok <= 0) return; \
        if (n_tok == 1) { \
            const int t = ctz(mask); \
            const uint sl = (t < 16) \
                ? ((t < 8) ? ((slot_lo >> (4 * t)) & 0xFu) : ((slot_hi >> (4 * (t - 8))) & 0xFu)) \
                : ((t < 24) ? ((slot_2 >> (4 * (t - 16))) & 0xFu) : ((slot_3 >> (4 * (t - 24))) & 0xFu)); \
            p0 = t * top_k + (int)sl; \
        } else { \
            if (sg == 0 && lane == 0) { \
                uint mb = mask; \
                int idx = 0; \
                int first_p = 0; \
                while (mb != 0u && idx < 32) { \
                    const int t = ctz(mb); \
                    mb &= mb - 1u; \
                    const uint sl = (t < 16) \
                        ? ((t < 8) ? ((slot_lo >> (4 * t)) & 0xFu) : ((slot_hi >> (4 * (t - 8))) & 0xFu)) \
                        : ((t < 24) ? ((slot_2 >> (4 * (t - 16))) & 0xFu) : ((slot_3 >> (4 * (t - 24))) & 0xFu)); \
                    const int pv = t * top_k + (int)sl; \
                    if (idx == 0) first_p = pv; \
                    slm_pairs[idx++] = pv; \
                } \
                const int pad_lim = (idx + 7) & ~7; \
                for (; idx < pad_lim && idx < 32; ++idx) slm_pairs[idx] = first_p; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    global const uint* W_e   = W_base   + (long)e * total_rows * N; \
    global const half* Svh_e = Svh_base + (long)e * N; \
    if (ks < n_blk) { \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, ks * (ROWS_PER_BLK))); \
    } \
    if (n_tok == 1) { \
        global const half* A_row = A_base   + (long)p0 * K; \
        global ushort*     Out_r = Out_base + (long)p0 * N; \
        float acc = 0.0f, asum = 0.0f; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = ks; blk < n_blk; blk += 4) { \
            if (blk + 4 < n_blk) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, (blk + 4) * (ROWS_PER_BLK))); \
            } \
            const ushort8 xraw = intel_sub_group_block_read_us8((global const ushort*)(A_row + blk * 128)); \
            asum += (float)as_half(xraw.s0) + (float)as_half(xraw.s1); \
            asum += (float)as_half(xraw.s2) + (float)as_half(xraw.s3); \
            asum += (float)as_half(xraw.s4) + (float)as_half(xraw.s5); \
            asum += (float)as_half(xraw.s6) + (float)as_half(xraw.s7); \
            BLK_MACRO(W_e, total_rows, blk, TILE_FN, EXL3_DEC_M1_STEP); \
        } \
        asum = sub_group_reduce_add(asum); \
        EXL3_DEC_EPI_M1_TYPED(acc, asum, Out_r, Svh_e, EXL3_DEC_STORE_BF16); \
        return; \
    } \
    if (n_tok == 2) { \
        global const half* A_r0 = A_base + (long)slm_pairs[0] * K; \
        global const half* A_r1 = A_base + (long)slm_pairs[1] * K; \
        float2 acc2 = (float2)(0.0f), asum2 = (float2)(0.0f); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = ks; blk < n_blk; blk += 4) { \
            if (blk + 4 < n_blk) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, (blk + 4) * (ROWS_PER_BLK))); \
            } \
            const ushort8 x0 = intel_sub_group_block_read_us8((global const ushort*)(A_r0 + blk * 128)); \
            const ushort8 x1 = intel_sub_group_block_read_us8((global const ushort*)(A_r1 + blk * 128)); \
            asum2.s0 += (float)as_half(x0.s0) + (float)as_half(x0.s1); \
            asum2.s0 += (float)as_half(x0.s2) + (float)as_half(x0.s3); \
            asum2.s0 += (float)as_half(x0.s4) + (float)as_half(x0.s5); \
            asum2.s0 += (float)as_half(x0.s6) + (float)as_half(x0.s7); \
            asum2.s1 += (float)as_half(x1.s0) + (float)as_half(x1.s1); \
            asum2.s1 += (float)as_half(x1.s2) + (float)as_half(x1.s3); \
            asum2.s1 += (float)as_half(x1.s4) + (float)as_half(x1.s5); \
            asum2.s1 += (float)as_half(x1.s6) + (float)as_half(x1.s7); \
            BLK_MACRO(W_e, total_rows, blk, TILE_FN, EXL3_MOE_GRP2_STEP); \
        } \
        asum2.s0 = sub_group_reduce_add(asum2.s0); \
        asum2.s1 = sub_group_reduce_add(asum2.s1); \
        EXL3_DEC_EPI_SLICE_MOE_GRP(acc2, asum2, 0, 2, Out_base, Svh_e); \
        return; \
    } \
    if (n_tok <= 4) { \
        global const half* A_r0 = A_base + (long)slm_pairs[0] * K; \
        global const half* A_r1 = A_base + (long)slm_pairs[1] * K; \
        global const half* A_r2 = A_base + (long)slm_pairs[2] * K; \
        global const half* A_r3 = A_base + (long)slm_pairs[3] * K; \
        float4 acc4 = (float4)(0.0f), asum4 = (float4)(0.0f); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = ks; blk < n_blk; blk += 4) { \
            if (blk + 4 < n_blk) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, (blk + 4) * (ROWS_PER_BLK))); \
            } \
            const ushort8 x0 = intel_sub_group_block_read_us8((global const ushort*)(A_r0 + blk * 128)); \
            const ushort8 x1 = intel_sub_group_block_read_us8((global const ushort*)(A_r1 + blk * 128)); \
            const ushort8 x2 = intel_sub_group_block_read_us8((global const ushort*)(A_r2 + blk * 128)); \
            const ushort8 x3 = intel_sub_group_block_read_us8((global const ushort*)(A_r3 + blk * 128)); \
            asum4.s0 += (float)as_half(x0.s0) + (float)as_half(x0.s1); \
            asum4.s0 += (float)as_half(x0.s2) + (float)as_half(x0.s3); \
            asum4.s0 += (float)as_half(x0.s4) + (float)as_half(x0.s5); \
            asum4.s0 += (float)as_half(x0.s6) + (float)as_half(x0.s7); \
            asum4.s1 += (float)as_half(x1.s0) + (float)as_half(x1.s1); \
            asum4.s1 += (float)as_half(x1.s2) + (float)as_half(x1.s3); \
            asum4.s1 += (float)as_half(x1.s4) + (float)as_half(x1.s5); \
            asum4.s1 += (float)as_half(x1.s6) + (float)as_half(x1.s7); \
            asum4.s2 += (float)as_half(x2.s0) + (float)as_half(x2.s1); \
            asum4.s2 += (float)as_half(x2.s2) + (float)as_half(x2.s3); \
            asum4.s2 += (float)as_half(x2.s4) + (float)as_half(x2.s5); \
            asum4.s2 += (float)as_half(x2.s6) + (float)as_half(x2.s7); \
            asum4.s3 += (float)as_half(x3.s0) + (float)as_half(x3.s1); \
            asum4.s3 += (float)as_half(x3.s2) + (float)as_half(x3.s3); \
            asum4.s3 += (float)as_half(x3.s4) + (float)as_half(x3.s5); \
            asum4.s3 += (float)as_half(x3.s6) + (float)as_half(x3.s7); \
            BLK_MACRO(W_e, total_rows, blk, TILE_FN, EXL3_MOE_GRP4_STEP); \
        } \
        asum4.s0 = sub_group_reduce_add(asum4.s0); \
        asum4.s1 = sub_group_reduce_add(asum4.s1); \
        asum4.s2 = sub_group_reduce_add(asum4.s2); \
        asum4.s3 = sub_group_reduce_add(asum4.s3); \
        EXL3_DEC_EPI_SLICE_MOE_GRP(acc4, asum4, 0, n_tok, Out_base, Svh_e); \
        return; \
    } \
    for (int row_base = 0; row_base < n_tok; row_base += 8) { \
        if (row_base > 0) barrier(CLK_LOCAL_MEM_FENCE); \
        float8 acc0 = (float8)(0.0f), asum0 = (float8)(0.0f); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int blk = ks; blk < n_blk; blk += 4) { \
            if (blk + 4 < n_blk) { \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, (blk + 4) * (ROWS_PER_BLK))); \
            } \
            BLK_MACRO(W_e, total_rows, blk, TILE_FN, EXL3_MOE_GRP_STEP); \
        } \
        _Pragma("unroll") \
        for (int _r = 0; _r < 8; ++_r) asum0[_r] = sub_group_reduce_add(asum0[_r]); \
        const int n_rows_sl = min(8, n_tok - row_base); \
        EXL3_DEC_EPI_SLICE_MOE_GRP(acc0, asum0, row_base, n_rows_sl, Out_base, Svh_e); \
    } \
}

// 7 Routed MoE Decode Kernels (b4..b12, BF16 output, M=1..16 grouped + dual gate/up)
EXL3_DEFINE_MOE_DEC(exl3_mul1_moe_dec_b4,   8, EXL3_BLK_STEP_b4,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC(exl3_mul1_moe_dec_b5,  10, EXL3_BLK_STEP_b5,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC(exl3_mul1_moe_dec_b6,  12, EXL3_BLK_STEP_b6,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC(exl3_mul1_moe_dec_b7,  14, EXL3_BLK_STEP_b7,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC(exl3_mul1_moe_dec_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC(exl3_mul1_moe_dec_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_DEC(exl3_mul1_moe_dec_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw)

#undef EXL3_DEFINE_MOE_DEC
#undef EXL3_DEC_EPI_SLICE_MOE_GRP
#undef EXL3_MOE_GRP_STEP
#undef EXL3_MOE_GRP4_STEP
#undef EXL3_MOE_GRP2_STEP
#undef EXL3_DEFINE_MOE_DEC_SLAB
#undef EXL3_DEFINE_DENSE_DEC
#undef EXL3_DENSE_DEC_BODY
#undef EXL3_DEC_M1_STEP
#undef EXL3_DEC_MB_STEP
#undef EXL3_DEC_M1_PAIR
#undef EXL3_DEC_MB_PAIR
#undef EXL3_DEC_EPI_SLICE_TYPED
#undef EXL3_DEC_EPI_M1_TYPED
#undef EXL3_DEC_STORE_BF16
#undef EXL3_DEC_STORE_F32

// =========================================================================
// PART 3: Prefill Kernels (256-GRF module qwen4_exl3, 128M x 16N/SG, 0 B spill)
//   - Zero-Bias INT8 DPAS + per-128-group A8:
//       Dense: exl3_mul1_dense_pre_i8_b{4,5,6,7,8,10}
//       MoE:   exl3_mul1_moe_pre_i8_b{4,5,6,7,8,10}
//   - Exact FP16 DPAS:
//       Dense: exl3_mul1_dense_pre_f16_b{4,5,6,7,8,10,12,14,16}
//       MoE:   exl3_mul1_moe_pre_f16_b{4,5,6,7,8,10,12}
// =========================================================================

#define EXL3_SHUF8(XB, RB) as_short8(__builtin_shufflevector((XB), (XB), \
    8*(RB), 8*(RB)+1, 8*(RB)+2, 8*(RB)+3, 8*(RB)+4, 8*(RB)+5, 8*(RB)+6, 8*(RB)+7))

// Dense 8-row BF16 store (2D block write when full 8 rows in bounds, else coalesced scalar tail)
#define EXL3_PRE_STORE8_DENSE(R_BASE, OB_ARR) { \
    if ((R_BASE) + 8 <= M && n0 + 16 <= N) { \
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Out, N * 2, M, N * 2, (int2)(n0, (R_BASE)), (OB_ARR)); \
    } else if (col < N) { \
        for (int _rr = 0; _rr < 8; ++_rr) if ((R_BASE) + _rr < M) Out[(long)((R_BASE) + _rr) * N + col] = (OB_ARR)[_rr]; \
    } \
}

// Grouped MoE 8-row BF16 store (supports Perm==0 fast 2D block write and Perm!=0 coalesced scatter)
#define EXL3_PRE_STORE8_MOE(R_LOC, OB_ARR) { \
    if (Perm == 0) { \
        if ((R_LOC) + 8 <= len && n0 + 16 <= N) { \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Out, N * 2, P, N * 2, (int2)(n0, start + (R_LOC)), (OB_ARR)); \
        } else if (col < N) { \
            for (int _rr = 0; _rr < 8; ++_rr) if ((R_LOC) + _rr < len) Out[(long)(start + (R_LOC) + _rr) * N + col] = (OB_ARR)[_rr]; \
        } \
    } else if (col < N) { \
        for (int _rr = 0; _rr < 8; ++_rr) if ((R_LOC) + _rr < len) Out[(long)Perm[start + (R_LOC) + _rr] * N + col] = (OB_ARR)[_rr]; \
    } \
}

// 32-row batched Kronecker H128 epilogue for FP16 prefill (16 KiB SLM, 8 barriers total)
#define EXL3_PRE_F16_STORE32(A0, A1, A2, A3, ROFF, LIMIT, STORE8_FN) { \
    if ((ROFF) < (LIMIT)) { \
        if (apply_out_h128 != 0) { \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) slm_epi[ 0 + _r][n_sg][lane] = exl3_fwht16_lane((A0)[_r], lane); \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) slm_epi[ 8 + _r][n_sg][lane] = exl3_fwht16_lane((A1)[_r], lane); \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) slm_epi[16 + _r][n_sg][lane] = exl3_fwht16_lane((A2)[_r], lane); \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) slm_epi[24 + _r][n_sg][lane] = exl3_fwht16_lane((A3)[_r], lane); \
            barrier(CLK_LOCAL_MEM_FENCE); \
            for (int _b = 0; _b < 4; ++_b) { \
                ushort _ob[8]; \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    const int _rr = _b * 8 + _r; \
                    const float _h = exl3_h8_row(slm_epi[_rr][0][lane], slm_epi[_rr][1][lane], \
                                                 slm_epi[_rr][2][lane], slm_epi[_rr][3][lane], \
                                                 slm_epi[_rr][4][lane], slm_epi[_rr][5][lane], \
                                                 slm_epi[_rr][6][lane], slm_epi[_rr][7][lane], n_sg); \
                    _ob[_r] = intel_convert_bfloat16_as_ushort(_h * sv); \
                } \
                if ((ROFF) + _b * 8 < (LIMIT)) STORE8_FN((ROFF) + _b * 8, _ob); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } else { \
            ushort _ob0[8], _ob1[8], _ob2[8], _ob3[8]; \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) _ob0[_r] = intel_convert_bfloat16_as_ushort((A0)[_r] * sv); \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) _ob1[_r] = intel_convert_bfloat16_as_ushort((A1)[_r] * sv); \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) _ob2[_r] = intel_convert_bfloat16_as_ushort((A2)[_r] * sv); \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) _ob3[_r] = intel_convert_bfloat16_as_ushort((A3)[_r] * sv); \
            STORE8_FN((ROFF) +  0, _ob0); \
            if ((ROFF) +  8 < (LIMIT)) STORE8_FN((ROFF) +  8, _ob1); \
            if ((ROFF) + 16 < (LIMIT)) STORE8_FN((ROFF) + 16, _ob2); \
            if ((ROFF) + 24 < (LIMIT)) STORE8_FN((ROFF) + 24, _ob3); \
        } \
    } \
}

// 32-row batched Kronecker H128 epilogue for Zero-Bias per-128-group INT8 prefill
#define EXL3_PRE_I8_G128_STORE32(A0, A1, A2, A3, ROFF, BASE_ROW, LIMIT, MAX_H, STORE8_FN) { \
    if ((ROFF) < (LIMIT)) { \
        if (apply_out_h128 != 0) { \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) { const int _gr = min((BASE_ROW) + (ROFF) +  0 + _r, (MAX_H) - 1); slm_epi[ 0 + _r][n_sg][lane] = exl3_fwht16_lane(fma((A0)[_r], EXL3_C_MUL1_4X_F32, Xhat_sum[_gr] * EXL3_I8_ZERO_BIAS_F32), lane); } \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) { const int _gr = min((BASE_ROW) + (ROFF) +  8 + _r, (MAX_H) - 1); slm_epi[ 8 + _r][n_sg][lane] = exl3_fwht16_lane(fma((A1)[_r], EXL3_C_MUL1_4X_F32, Xhat_sum[_gr] * EXL3_I8_ZERO_BIAS_F32), lane); } \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) { const int _gr = min((BASE_ROW) + (ROFF) + 16 + _r, (MAX_H) - 1); slm_epi[16 + _r][n_sg][lane] = exl3_fwht16_lane(fma((A2)[_r], EXL3_C_MUL1_4X_F32, Xhat_sum[_gr] * EXL3_I8_ZERO_BIAS_F32), lane); } \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) { const int _gr = min((BASE_ROW) + (ROFF) + 24 + _r, (MAX_H) - 1); slm_epi[24 + _r][n_sg][lane] = exl3_fwht16_lane(fma((A3)[_r], EXL3_C_MUL1_4X_F32, Xhat_sum[_gr] * EXL3_I8_ZERO_BIAS_F32), lane); } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            for (int _b = 0; _b < 4; ++_b) { \
                ushort _ob[8]; \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    const int _rr = _b * 8 + _r; \
                    const float _h = exl3_h8_row(slm_epi[_rr][0][lane], slm_epi[_rr][1][lane], \
                                                 slm_epi[_rr][2][lane], slm_epi[_rr][3][lane], \
                                                 slm_epi[_rr][4][lane], slm_epi[_rr][5][lane], \
                                                 slm_epi[_rr][6][lane], slm_epi[_rr][7][lane], n_sg); \
                    _ob[_r] = intel_convert_bfloat16_as_ushort(_h * sv); \
                } \
                if ((ROFF) + _b * 8 < (LIMIT)) STORE8_FN((ROFF) + _b * 8, _ob); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } else { \
            ushort _ob0[8], _ob1[8], _ob2[8], _ob3[8]; \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) { const int _gr = min((BASE_ROW) + (ROFF) +  0 + _r, (MAX_H) - 1); _ob0[_r] = intel_convert_bfloat16_as_ushort(fma((A0)[_r], EXL3_C_MUL1_4X_F32, Xhat_sum[_gr] * EXL3_I8_ZERO_BIAS_F32) * sv); } \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) { const int _gr = min((BASE_ROW) + (ROFF) +  8 + _r, (MAX_H) - 1); _ob1[_r] = intel_convert_bfloat16_as_ushort(fma((A1)[_r], EXL3_C_MUL1_4X_F32, Xhat_sum[_gr] * EXL3_I8_ZERO_BIAS_F32) * sv); } \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) { const int _gr = min((BASE_ROW) + (ROFF) + 16 + _r, (MAX_H) - 1); _ob2[_r] = intel_convert_bfloat16_as_ushort(fma((A2)[_r], EXL3_C_MUL1_4X_F32, Xhat_sum[_gr] * EXL3_I8_ZERO_BIAS_F32) * sv); } \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) { const int _gr = min((BASE_ROW) + (ROFF) + 24 + _r, (MAX_H) - 1); _ob3[_r] = intel_convert_bfloat16_as_ushort(fma((A3)[_r], EXL3_C_MUL1_4X_F32, Xhat_sum[_gr] * EXL3_I8_ZERO_BIAS_F32) * sv); } \
            STORE8_FN((ROFF) +  0, _ob0); \
            if ((ROFF) +  8 < (LIMIT)) STORE8_FN((ROFF) +  8, _ob1); \
            if ((ROFF) + 16 < (LIMIT)) STORE8_FN((ROFF) + 16, _ob2); \
            if ((ROFF) + 24 < (LIMIT)) STORE8_FN((ROFF) + 24, _ob3); \
        } \
    } \
}

// =========================================================================
// PART 3A: Zero-Bias INT8 DPAS Bridge Prefill (K <= 5: b4, b5, b6, b7, b8, b10)
//   Accumulates each K=64 half in int32 DPAS, then rescales with per-128-group Sx[blk, row].
// =========================================================================
#ifndef EXL3_DECODE128_ONLY

#define EXL3_I8_DPAS_32R(A_PTR, MAX_H, K64_IDX, B0_I8, B1_I8, ROW_BASE, ROW_OFF, LIM, A0, A1, A2, A3) { \
    if ((ROW_OFF) < (LIM)) { \
        const int _gr0 = (ROW_BASE) + (ROW_OFF); \
        const exl3_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)(A_PTR), K - 1, (MAX_H) - 1, K - 1, (int2)((K64_IDX) * 32, _gr0)); \
        int8 _d0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_SHUF8(_x, 0), (B0_I8), (int8)(0)); \
        int8 _d1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_SHUF8(_x, 1), (B0_I8), (int8)(0)); \
        int8 _d2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_SHUF8(_x, 2), (B0_I8), (int8)(0)); \
        int8 _d3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_SHUF8(_x, 3), (B0_I8), (int8)(0)); \
        _d0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_SHUF8(_x, 4), (B1_I8), _d0); \
        _d1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_SHUF8(_x, 5), (B1_I8), _d1); \
        _d2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_SHUF8(_x, 6), (B1_I8), _d2); \
        _d3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_SHUF8(_x, 7), (B1_I8), _d3); \
        (A0) = fma(convert_float8(_d0), exl3_load_sx8(Sx_blk, _gr0 +  0, (MAX_H)), (A0)); \
        (A1) = fma(convert_float8(_d1), exl3_load_sx8(Sx_blk, _gr0 +  8, (MAX_H)), (A1)); \
        (A2) = fma(convert_float8(_d2), exl3_load_sx8(Sx_blk, _gr0 + 16, (MAX_H)), (A2)); \
        (A3) = fma(convert_float8(_d3), exl3_load_sx8(Sx_blk, _gr0 + 24, (MAX_H)), (A3)); \
    } \
}

#define EXL3_I8_STEP_K64(A_PTR, MAX_H, K64_IDX, B0_I8, B1_I8, ROW_BASE, LIM) { \
    EXL3_I8_DPAS_32R((A_PTR), (MAX_H), (K64_IDX), (B0_I8), (B1_I8), (ROW_BASE),  0, (LIM), c0_a,  c1_a,  c2_a,  c3_a); \
    EXL3_I8_DPAS_32R((A_PTR), (MAX_H), (K64_IDX), (B0_I8), (B1_I8), (ROW_BASE), 32, (LIM), c4_a,  c5_a,  c6_a,  c7_a); \
    EXL3_I8_DPAS_32R((A_PTR), (MAX_H), (K64_IDX), (B0_I8), (B1_I8), (ROW_BASE), 64, (LIM), c8_a,  c9_a,  c10_a, c11_a); \
    EXL3_I8_DPAS_32R((A_PTR), (MAX_H), (K64_IDX), (B0_I8), (B1_I8), (ROW_BASE), 96, (LIM), c12_a, c13_a, c14_a, c15_a); \
}

// Per-bitrate INT8 128-K block loops (two K=64 halves per blk)
#define EXL3_I8_BLK_b4(W_PTR, TOT_R, A_PTR, MAX_H, ROW_BASE, LIM) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint4 _w = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 8 + _hi * 4)); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b4_build_v4(_w.s0, ch, &_v0, &_v1, &_v2, &_v3); const int4 _t0 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s1, ch, &_v0, &_v1, &_v2, &_v3); const int4 _t1 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s2, ch, &_v0, &_v1, &_v2, &_v3); const int4 _t2 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s3, ch, &_v0, &_v1, &_v2, &_v3); const int4 _t3 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        EXL3_I8_STEP_K64((A_PTR), (MAX_H), blk * 2 + _hi, (int8)(_t0, _t1), (int8)(_t2, _t3), (ROW_BASE), (LIM)); \
    } \
}

#define EXL3_I8_BLK_b5(W_PTR, TOT_R, A_PTR, MAX_H, ROW_BASE, LIM) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 10 + _hi * 5)); \
        const uint _r0x = sub_group_shuffle_xor(_w.s0, 8); \
        const uint _r1x = sub_group_shuffle_xor(_w.s1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_w.s2, 8); \
        const uint _r3x = sub_group_shuffle_xor(_w.s3, 8); \
        const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
        const uint _s0 = exl3_sel_lo(_w.s0, _r0x, ch), _s1 = exl3_sel_hi(_w.s0, _r0x, ch); \
        const uint _s2 = exl3_sel_lo(_w.s1, _r1x, ch), _s3 = exl3_sel_hi(_w.s1, _r1x, ch); \
        const uint _s4 = exl3_sel_lo(_w.s2, _r2x, ch), _s5 = exl3_sel_hi(_w.s2, _r2x, ch); \
        const uint _s6 = exl3_sel_lo(_w.s3, _r3x, ch), _s7 = exl3_sel_hi(_w.s3, _r3x, ch); \
        const uint _s8 = exl3_sel_lo(_w.s4, _r4x, ch), _s9 = exl3_sel_hi(_w.s4, _r4x, ch); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b5_build_v4_from_w3(_s0, _s1, _s2, ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t0 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
        exl3_b5_build_v4_from_w3((_s2 << 16) | (_s3 >> 16), (_s3 << 16) | (_s4 >> 16), _s4 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t1 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
        exl3_b5_build_v4_from_w3(_s5, _s6, _s7, ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t2 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
        exl3_b5_build_v4_from_w3((_s7 << 16) | (_s8 >> 16), (_s8 << 16) | (_s9 >> 16), _s9 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t3 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
        EXL3_I8_STEP_K64((A_PTR), (MAX_H), blk * 2 + _hi, (int8)(_t0, _t1), (int8)(_t2, _t3), (ROW_BASE), (LIM)); \
    } \
}

#define EXL3_I8_BLK_b6(W_PTR, TOT_R, A_PTR, MAX_H, ROW_BASE, LIM) { \
    const uint8 _w0 = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 12)); \
    const uint4 _w1 = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 12 + 8)); \
    const uint _wr[12] = {_w0.s0, _w0.s1, _w0.s2, _w0.s3, _w0.s4, _w0.s5, _w0.s6, _w0.s7, _w1.s0, _w1.s1, _w1.s2, _w1.s3}; \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint _r0 = _wr[_hi * 6 + 0], _r1 = _wr[_hi * 6 + 1], _r2 = _wr[_hi * 6 + 2]; \
        const uint _r3 = _wr[_hi * 6 + 3], _r4 = _wr[_hi * 6 + 4], _r5 = _wr[_hi * 6 + 5]; \
        const uint _r0x = sub_group_shuffle_xor(_r0, 8), _r1x = sub_group_shuffle_xor(_r1, 8), _r2x = sub_group_shuffle_xor(_r2, 8); \
        const uint _r3x = sub_group_shuffle_xor(_r3, 8), _r4x = sub_group_shuffle_xor(_r4, 8), _r5x = sub_group_shuffle_xor(_r5, 8); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b6_build_v4_from_w3(exl3_sel_lo(_r0, _r0x, ch), exl3_sel_hi(_r0, _r0x, ch), exl3_sel_lo(_r1, _r1x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t0 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        exl3_b6_build_v4_from_w3(exl3_sel_hi(_r1, _r1x, ch), exl3_sel_lo(_r2, _r2x, ch), exl3_sel_hi(_r2, _r2x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t1 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        exl3_b6_build_v4_from_w3(exl3_sel_lo(_r3, _r3x, ch), exl3_sel_hi(_r3, _r3x, ch), exl3_sel_lo(_r4, _r4x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t2 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        exl3_b6_build_v4_from_w3(exl3_sel_hi(_r4, _r4x, ch), exl3_sel_lo(_r5, _r5x, ch), exl3_sel_hi(_r5, _r5x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t3 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        EXL3_I8_STEP_K64((A_PTR), (MAX_H), blk * 2 + _hi, (int8)(_t0, _t1), (int8)(_t2, _t3), (ROW_BASE), (LIM)); \
    } \
}

#define EXL3_I8_BLK_b7(W_PTR, TOT_R, A_PTR, MAX_H, ROW_BASE, LIM) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 14 + _hi * 7)); \
        const uint _r0x = sub_group_shuffle_xor(_w.s0, 8), _r1x = sub_group_shuffle_xor(_w.s1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_w.s2, 8), _r3x = sub_group_shuffle_xor(_w.s3, 8); \
        const uint _r4x = sub_group_shuffle_xor(_w.s4, 8), _r5x = sub_group_shuffle_xor(_w.s5, 8); \
        const uint _r6x = sub_group_shuffle_xor(_w.s6, 8); \
        const uint _s0  = exl3_sel_lo(_w.s0, _r0x, ch), _s1  = exl3_sel_hi(_w.s0, _r0x, ch); \
        const uint _s2  = exl3_sel_lo(_w.s1, _r1x, ch), _s3  = exl3_sel_hi(_w.s1, _r1x, ch); \
        const uint _s4  = exl3_sel_lo(_w.s2, _r2x, ch), _s5  = exl3_sel_hi(_w.s2, _r2x, ch); \
        const uint _s6  = exl3_sel_lo(_w.s3, _r3x, ch), _s7  = exl3_sel_hi(_w.s3, _r3x, ch); \
        const uint _s8  = exl3_sel_lo(_w.s4, _r4x, ch), _s9  = exl3_sel_hi(_w.s4, _r4x, ch); \
        const uint _s10 = exl3_sel_lo(_w.s5, _r5x, ch), _s11 = exl3_sel_hi(_w.s5, _r5x, ch); \
        const uint _s12 = exl3_sel_lo(_w.s6, _r6x, ch), _s13 = exl3_sel_hi(_w.s6, _r6x, ch); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b7_build_v4_from_w4(_s0, _s1, _s2, _s3, ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t0 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
        exl3_b7_build_v4_from_w4((_s3 << 16) | (_s4 >> 16), (_s4 << 16) | (_s5 >> 16), (_s5 << 16) | (_s6 >> 16), _s6 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t1 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
        exl3_b7_build_v4_from_w4(_s7, _s8, _s9, _s10, ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t2 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
        exl3_b7_build_v4_from_w4((_s10 << 16) | (_s11 >> 16), (_s11 << 16) | (_s12 >> 16), (_s12 << 16) | (_s13 >> 16), _s13 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
        const int4 _t3 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
        EXL3_I8_STEP_K64((A_PTR), (MAX_H), blk * 2 + _hi, (int8)(_t0, _t1), (int8)(_t2, _t3), (ROW_BASE), (LIM)); \
    } \
}

#define EXL3_I8_BLK_b8(W_PTR, TOT_R, A_PTR, MAX_H, ROW_BASE, LIM) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 16 + _hi * 8)); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b8_build_v4(_w.s0, _w.s1, ch, &_v0, &_v1, &_v2, &_v3); const int4 _t0 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
        exl3_b8_build_v4(_w.s2, _w.s3, ch, &_v0, &_v1, &_v2, &_v3); const int4 _t1 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
        exl3_b8_build_v4(_w.s4, _w.s5, ch, &_v0, &_v1, &_v2, &_v3); const int4 _t2 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
        exl3_b8_build_v4(_w.s6, _w.s7, ch, &_v0, &_v1, &_v2, &_v3); const int4 _t3 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
        EXL3_I8_STEP_K64((A_PTR), (MAX_H), blk * 2 + _hi, (int8)(_t0, _t1), (int8)(_t2, _t3), (ROW_BASE), (LIM)); \
    } \
}

#define EXL3_I8_BLK_b10(W_PTR, TOT_R, A_PTR, MAX_H, ROW_BASE, LIM) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        int8 _b0, _b1; \
        { \
            const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 20 + _hi * 10)); \
            const uint _r0x = sub_group_shuffle_xor(_w.s0, 8), _r1x = sub_group_shuffle_xor(_w.s1, 8); \
            const uint _r2x = sub_group_shuffle_xor(_w.s2, 8), _r3x = sub_group_shuffle_xor(_w.s3, 8); \
            const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b10_build_v4_from_w5(exl3_sel_lo(_w.s0, _r0x, ch), exl3_sel_hi(_w.s0, _r0x, ch), \
                                      exl3_sel_lo(_w.s1, _r1x, ch), exl3_sel_hi(_w.s1, _r1x, ch), \
                                      exl3_sel_lo(_w.s2, _r2x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
            const int4 _t0 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
            exl3_b10_build_v4_from_w5(exl3_sel_hi(_w.s2, _r2x, ch), exl3_sel_lo(_w.s3, _r3x, ch), \
                                      exl3_sel_hi(_w.s3, _r3x, ch), exl3_sel_lo(_w.s4, _r4x, ch), \
                                      exl3_sel_hi(_w.s4, _r4x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
            const int4 _t1 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
            _b0 = (int8)(_t0, _t1); \
        } \
        { \
            const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 20 + _hi * 10 + 5)); \
            const uint _r0x = sub_group_shuffle_xor(_w.s0, 8), _r1x = sub_group_shuffle_xor(_w.s1, 8); \
            const uint _r2x = sub_group_shuffle_xor(_w.s2, 8), _r3x = sub_group_shuffle_xor(_w.s3, 8); \
            const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b10_build_v4_from_w5(exl3_sel_lo(_w.s0, _r0x, ch), exl3_sel_hi(_w.s0, _r0x, ch), \
                                      exl3_sel_lo(_w.s1, _r1x, ch), exl3_sel_hi(_w.s1, _r1x, ch), \
                                      exl3_sel_lo(_w.s2, _r2x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
            const int4 _t2 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
            exl3_b10_build_v4_from_w5(exl3_sel_hi(_w.s2, _r2x, ch), exl3_sel_lo(_w.s3, _r3x, ch), \
                                      exl3_sel_hi(_w.s3, _r3x, ch), exl3_sel_lo(_w.s4, _r4x, ch), \
                                      exl3_sel_hi(_w.s4, _r4x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
            const int4 _t3 = exl3_tile_i8_from_v4(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
            _b1 = (int8)(_t2, _t3); \
        } \
        EXL3_I8_STEP_K64((A_PTR), (MAX_H), blk * 2 + _hi, _b0, _b1, (ROW_BASE), (LIM)); \
    } \
}

// --- Dense Zero-Bias INT8 Prefill Generator (Grid: (ceil(N/128), ceil(M/128), 1), Local: (128, 1, 1)) ---
#define EXL3_DEFINE_DENSE_PRE_I8(KNAME, ROWS_PER_BLK, I8_BLK_MACRO) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const char*  restrict A_i8, \
    global const float* restrict Sx, \
    global const float* restrict Xhat_sum, \
    global const uint*  restrict W_pack, \
    global const half*  restrict Svh, \
    global ushort*      restrict Out, \
    const int M, const int N, const int K, const int apply_out_h128 \
) { \
    local float slm_epi[32][8][16]; \
    const int wg_n0 = (int)get_group_id(0) * 128; \
    const int m0    = (int)get_group_id(1) * 128; \
    const int n_sg  = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int n0    = wg_n0 + n_sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int lim   = min(128, M - m0); \
    if (lim <= 0) return; \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    float8 c0_a = (float8)(0.0f), c1_a = (float8)(0.0f), c2_a = (float8)(0.0f), c3_a = (float8)(0.0f); \
    float8 c4_a = (float8)(0.0f), c5_a = (float8)(0.0f), c6_a = (float8)(0.0f), c7_a = (float8)(0.0f); \
    float8 c8_a = (float8)(0.0f), c9_a = (float8)(0.0f), c10_a = (float8)(0.0f), c11_a = (float8)(0.0f); \
    float8 c12_a = (float8)(0.0f), c13_a = (float8)(0.0f), c14_a = (float8)(0.0f), c15_a = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_pack, N * 4, total_rows, N * 4, (int2)(n0, (blk + 1) * (ROWS_PER_BLK))); \
            if (n_sg < 4 && n_sg * 32 < lim) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)((blk + 1) * 64,      m0 + n_sg * 32)); \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)((blk + 1) * 64 + 32, m0 + n_sg * 32)); \
            } \
        } \
        global const float* Sx_blk = Sx + (long)blk * M; \
        I8_BLK_MACRO(W_pack, total_rows, A_i8, M, m0, lim); \
    } \
    const float sv = (col < N) ? (float)Svh[col] : 0.0f; \
    EXL3_PRE_I8_G128_STORE32(c0_a,  c1_a,  c2_a,  c3_a,   0, m0, lim, M, EXL3_PRE_STORE8_DENSE_OFF); \
    EXL3_PRE_I8_G128_STORE32(c4_a,  c5_a,  c6_a,  c7_a,  32, m0, lim, M, EXL3_PRE_STORE8_DENSE_OFF); \
    EXL3_PRE_I8_G128_STORE32(c8_a,  c9_a,  c10_a, c11_a, 64, m0, lim, M, EXL3_PRE_STORE8_DENSE_OFF); \
    EXL3_PRE_I8_G128_STORE32(c12_a, c13_a, c14_a, c15_a, 96, m0, lim, M, EXL3_PRE_STORE8_DENSE_OFF); \
}

#define EXL3_PRE_STORE8_DENSE_OFF(R_OFF, OB_ARR) EXL3_PRE_STORE8_DENSE(m0 + (R_OFF), (OB_ARR))

// 6 Dense Zero-Bias INT8 Prefill Kernels (b4, b5, b6, b7, b8, b10)
EXL3_DEFINE_DENSE_PRE_I8(exl3_mul1_dense_pre_i8_b4,   8, EXL3_I8_BLK_b4)
EXL3_DEFINE_DENSE_PRE_I8(exl3_mul1_dense_pre_i8_b5,  10, EXL3_I8_BLK_b5)
EXL3_DEFINE_DENSE_PRE_I8(exl3_mul1_dense_pre_i8_b6,  12, EXL3_I8_BLK_b6)
EXL3_DEFINE_DENSE_PRE_I8(exl3_mul1_dense_pre_i8_b7,  14, EXL3_I8_BLK_b7)
EXL3_DEFINE_DENSE_PRE_I8(exl3_mul1_dense_pre_i8_b8,  16, EXL3_I8_BLK_b8)
EXL3_DEFINE_DENSE_PRE_I8(exl3_mul1_dense_pre_i8_b10, 20, EXL3_I8_BLK_b10)

// --- Grouped MoE Zero-Bias INT8 Prefill Generator ---
// Grid: (max_tiles * ceil(N/128), 1, 1), Local: (128, 1, 1)
#define EXL3_DEFINE_MOE_PRE_I8(KNAME, ROWS_PER_BLK, I8_BLK_MACRO) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const char*  restrict A_i8, \
    global const float* restrict Sx, \
    global const float* restrict Xhat_sum, \
    global const uint*  restrict W_pack, \
    global const half*  restrict Svh, \
    global const int*   restrict Perm, \
    global const int*   restrict Tiles, \
    global const int*   restrict NTiles, \
    global ushort*      restrict Out, \
    const int P, const int N, const int K, const int E, const int apply_out_h128 \
) { \
    local float slm_epi[32][8][16]; \
    const int NS   = (N + 127) >> 7; \
    const int wg   = (int)get_group_id(0); \
    const int tile = wg / NS; \
    if (tile >= NTiles[0]) return; \
    const int wg_n0 = (wg - tile * NS) * 128; \
    const int n_sg  = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int n0    = wg_n0 + n_sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    if (len <= 0) return; \
    if (e < 0 || e >= E) { \
        if (col < N) { \
            for (int _r = 0; _r < len; ++_r) { \
                const long _dr = (Perm != 0) ? (long)Perm[start + _r] : (long)(start + _r); \
                Out[_dr * N + col] = (ushort)0; \
            } \
        } \
        return; \
    } \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    global const uint* W_e   = W_pack + (long)e * total_rows * N; \
    global const half* Svh_e = Svh    + (long)e * N; \
    float8 c0_a = (float8)(0.0f), c1_a = (float8)(0.0f), c2_a = (float8)(0.0f), c3_a = (float8)(0.0f); \
    float8 c4_a = (float8)(0.0f), c5_a = (float8)(0.0f), c6_a = (float8)(0.0f), c7_a = (float8)(0.0f); \
    float8 c8_a = (float8)(0.0f), c9_a = (float8)(0.0f), c10_a = (float8)(0.0f), c11_a = (float8)(0.0f); \
    float8 c12_a = (float8)(0.0f), c13_a = (float8)(0.0f), c14_a = (float8)(0.0f), c15_a = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, (blk + 1) * (ROWS_PER_BLK))); \
            if (n_sg < 4 && n_sg * 32 < len) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((blk + 1) * 64,      start + n_sg * 32)); \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((blk + 1) * 64 + 32, start + n_sg * 32)); \
            } \
        } \
        global const float* Sx_blk = Sx + (long)blk * P; \
        I8_BLK_MACRO(W_e, total_rows, A_i8, P, start, len); \
    } \
    const float sv = (col < N) ? (float)Svh_e[col] : 0.0f; \
    EXL3_PRE_I8_G128_STORE32(c0_a,  c1_a,  c2_a,  c3_a,   0, start, len, P, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_I8_G128_STORE32(c4_a,  c5_a,  c6_a,  c7_a,  32, start, len, P, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_I8_G128_STORE32(c8_a,  c9_a,  c10_a, c11_a, 64, start, len, P, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_I8_G128_STORE32(c12_a, c13_a, c14_a, c15_a, 96, start, len, P, EXL3_PRE_STORE8_MOE); \
}

// 6 Grouped MoE Zero-Bias INT8 Prefill Kernels (b4, b5, b6, b7, b8, b10)
EXL3_DEFINE_MOE_PRE_I8(exl3_mul1_moe_pre_i8_b4,   8, EXL3_I8_BLK_b4)
EXL3_DEFINE_MOE_PRE_I8(exl3_mul1_moe_pre_i8_b5,  10, EXL3_I8_BLK_b5)
EXL3_DEFINE_MOE_PRE_I8(exl3_mul1_moe_pre_i8_b6,  12, EXL3_I8_BLK_b6)
EXL3_DEFINE_MOE_PRE_I8(exl3_mul1_moe_pre_i8_b7,  14, EXL3_I8_BLK_b7)
EXL3_DEFINE_MOE_PRE_I8(exl3_mul1_moe_pre_i8_b8,  16, EXL3_I8_BLK_b8)
EXL3_DEFINE_MOE_PRE_I8(exl3_mul1_moe_pre_i8_b10, 20, EXL3_I8_BLK_b10)

// --- Grouped routed-MoE Zero-Bias INT8 prefill over an expert slab (one slot holds all parts of one expert, as in the
//     DeepSeek-V4.1 VRAM expert pool). Grid: (ceil(N/128), n_tiles, n_proj <= 2), Local: (128, 1, 1).
//     Tile u = (slot Tiles[3u], first row Tiles[3u+1], rows Tiles[3u+2] in 1..128) of A_z [P, K] (INT8, Sx_z [K/128, P],
//     Xhat_z [P] from exl3_moe_input_had128_actq_slab_g128); projection z's weights and svh sit at
//     Slab + slot * slot_bytes + {w,svh}_off_z; rows are written to the same rows of Out_z [P, N]. Every row gets the
//     arithmetic of exl3_mul1_dense_pre_i8_b* (same block loop and epilogue macros, rows are independent).
#define EXL3_DEFINE_MOE_PRE_I8_SLAB(KNAME, ROWS_PER_BLK, I8_BLK_MACRO) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const char*  A0_i8, \
    global const float* Sx0, \
    global const float* Xhat0, \
    global const char*  A1_i8, \
    global const float* Sx1, \
    global const float* Xhat1, \
    global const uchar* restrict Slab, \
    global const int*   restrict Tiles, \
    global ushort*      Out0, \
    global ushort*      Out1, \
    const ulong slot_bytes, const ulong w_off0, const ulong svh_off0, const ulong w_off1, const ulong svh_off1, \
    const int P, const int N, const int K, const int apply_out_h128 \
) { \
    local float slm_epi[32][8][16]; \
    const int tile  = (int)get_group_id(1); \
    const int proj  = (int)get_group_id(2); \
    const int wg_n0 = (int)get_group_id(0) * 128; \
    const int n_sg  = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int n0    = wg_n0 + n_sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    if (len <= 0) return; \
    global const uchar* _slot = Slab + (ulong)Tiles[3 * tile] * slot_bytes; \
    global const char*  restrict A_i8     = (proj != 0) ? A1_i8 : A0_i8; \
    global const float* restrict Sx       = (proj != 0) ? Sx1 : Sx0; \
    global const float* restrict Xhat_sum = (proj != 0) ? Xhat1 : Xhat0; \
    global const uint*  restrict W_e      = (global const uint*)(_slot + ((proj != 0) ? w_off1 : w_off0)); \
    global const half*  restrict Svh_e    = (global const half*)(_slot + ((proj != 0) ? svh_off1 : svh_off0)); \
    global ushort*      restrict Out      = (proj != 0) ? Out1 : Out0; \
    global const int* Perm = 0; \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    float8 c0_a = (float8)(0.0f), c1_a = (float8)(0.0f), c2_a = (float8)(0.0f), c3_a = (float8)(0.0f); \
    float8 c4_a = (float8)(0.0f), c5_a = (float8)(0.0f), c6_a = (float8)(0.0f), c7_a = (float8)(0.0f); \
    float8 c8_a = (float8)(0.0f), c9_a = (float8)(0.0f), c10_a = (float8)(0.0f), c11_a = (float8)(0.0f); \
    float8 c12_a = (float8)(0.0f), c13_a = (float8)(0.0f), c14_a = (float8)(0.0f), c15_a = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, (blk + 1) * (ROWS_PER_BLK))); \
            if (n_sg < 4 && n_sg * 32 < len) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((blk + 1) * 64,      start + n_sg * 32)); \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((blk + 1) * 64 + 32, start + n_sg * 32)); \
            } \
        } \
        global const float* Sx_blk = Sx + (long)blk * P; \
        I8_BLK_MACRO(W_e, total_rows, A_i8, P, start, len); \
    } \
    const float sv = (col < N) ? (float)Svh_e[col] : 0.0f; \
    EXL3_PRE_I8_G128_STORE32(c0_a,  c1_a,  c2_a,  c3_a,   0, start, len, P, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_I8_G128_STORE32(c4_a,  c5_a,  c6_a,  c7_a,  32, start, len, P, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_I8_G128_STORE32(c8_a,  c9_a,  c10_a, c11_a, 64, start, len, P, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_I8_G128_STORE32(c12_a, c13_a, c14_a, c15_a, 96, start, len, P, EXL3_PRE_STORE8_MOE); \
}

// 6 slab-grouped MoE Zero-Bias INT8 Prefill Kernels (b4, b5, b6, b7, b8, b10)
EXL3_DEFINE_MOE_PRE_I8_SLAB(exl3_mul1_moe_pre_i8_slab_b4,   8, EXL3_I8_BLK_b4)
EXL3_DEFINE_MOE_PRE_I8_SLAB(exl3_mul1_moe_pre_i8_slab_b5,  10, EXL3_I8_BLK_b5)
EXL3_DEFINE_MOE_PRE_I8_SLAB(exl3_mul1_moe_pre_i8_slab_b6,  12, EXL3_I8_BLK_b6)
EXL3_DEFINE_MOE_PRE_I8_SLAB(exl3_mul1_moe_pre_i8_slab_b7,  14, EXL3_I8_BLK_b7)
EXL3_DEFINE_MOE_PRE_I8_SLAB(exl3_mul1_moe_pre_i8_slab_b8,  16, EXL3_I8_BLK_b8)
EXL3_DEFINE_MOE_PRE_I8_SLAB(exl3_mul1_moe_pre_i8_slab_b10, 20, EXL3_I8_BLK_b10)

#undef EXL3_DEFINE_MOE_PRE_I8_SLAB
#undef EXL3_DEFINE_MOE_PRE_I8
#undef EXL3_DEFINE_DENSE_PRE_I8
#undef EXL3_I8_BLK_b4
#undef EXL3_I8_BLK_b5
#undef EXL3_I8_BLK_b6
#undef EXL3_I8_BLK_b7
#undef EXL3_I8_BLK_b8
#undef EXL3_I8_BLK_b10
#undef EXL3_I8_STEP_K64
#undef EXL3_I8_DPAS_32R
#undef EXL3_PRE_I8_G128_STORE32

// =========================================================================
// PART 3B: Exact FP16 DPAS Prefill (Dense b4..b16 + Grouped MoE b4..b12)
// =========================================================================

#define EXL3_F16_DPAS_32R(A_PTR, MAX_H, K32_OFF, B0_T, B1_T, ROW_BASE, ROW_OFF, LIM, A0, A1, A2, A3) { \
    if ((ROW_OFF) < (LIM)) { \
        const exl3_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)(A_PTR), K * 2 - 1, (MAX_H) - 1, K * 2 - 1, (int2)((K32_OFF), (ROW_BASE) + (ROW_OFF))); \
        (A0) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 0), (B0_T), (A0)); \
        (A1) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 1), (B0_T), (A1)); \
        (A2) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 2), (B0_T), (A2)); \
        (A3) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 3), (B0_T), (A3)); \
        (A0) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 4), (B1_T), (A0)); \
        (A1) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 5), (B1_T), (A1)); \
        (A2) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 6), (B1_T), (A2)); \
        (A3) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 7), (B1_T), (A3)); \
    } \
}

#define EXL3_F16_STEP_PAIR_DENSE(P_IDX, B0_T, B1_T) { \
    const int _koff = blk * 128 + (P_IDX) * 32; \
    EXL3_F16_DPAS_32R(A_f16, M, _koff, (B0_T), (B1_T), m0,  0, lim, c0_a,  c1_a,  c2_a,  c3_a); \
    EXL3_F16_DPAS_32R(A_f16, M, _koff, (B0_T), (B1_T), m0, 32, lim, c4_a,  c5_a,  c6_a,  c7_a); \
    EXL3_F16_DPAS_32R(A_f16, M, _koff, (B0_T), (B1_T), m0, 64, lim, c8_a,  c9_a,  c10_a, c11_a); \
    EXL3_F16_DPAS_32R(A_f16, M, _koff, (B0_T), (B1_T), m0, 96, lim, c12_a, c13_a, c14_a, c15_a); \
}

#define EXL3_F16_STEP_PAIR_MOE(P_IDX, B0_T, B1_T) { \
    const int _koff = blk * 128 + (P_IDX) * 32; \
    EXL3_F16_DPAS_32R(A_f16, P, _koff, (B0_T), (B1_T), start,  0, len, c0_a,  c1_a,  c2_a,  c3_a); \
    EXL3_F16_DPAS_32R(A_f16, P, _koff, (B0_T), (B1_T), start, 32, len, c4_a,  c5_a,  c6_a,  c7_a); \
    EXL3_F16_DPAS_32R(A_f16, P, _koff, (B0_T), (B1_T), start, 64, len, c8_a,  c9_a,  c10_a, c11_a); \
    EXL3_F16_DPAS_32R(A_f16, P, _koff, (B0_T), (B1_T), start, 96, len, c12_a, c13_a, c14_a, c15_a); \
}

// --- Dense Exact FP16 Prefill Generator (Grid: (ceil(N/128), ceil(M/128), 1), Local: (128, 1, 1)) ---
#define EXL3_DEFINE_DENSE_PRE_F16(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const half* restrict A_f16, \
    global const uint* restrict W_pack, \
    global const half* restrict Svh, \
    global ushort*     restrict Out, \
    const int M, const int N, const int K, const int apply_out_h128 \
) { \
    local float slm_epi[32][8][16]; \
    const int wg_n0 = (int)get_group_id(0) * 128; \
    const int m0    = (int)get_group_id(1) * 128; \
    const int n_sg  = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int n0    = wg_n0 + n_sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int lim   = min(128, M - m0); \
    if (lim <= 0) return; \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    float8 c0_a = (float8)(0.0f), c1_a = (float8)(0.0f), c2_a = (float8)(0.0f), c3_a = (float8)(0.0f); \
    float8 c4_a = (float8)(0.0f), c5_a = (float8)(0.0f), c6_a = (float8)(0.0f), c7_a = (float8)(0.0f); \
    float8 c8_a = (float8)(0.0f), c9_a = (float8)(0.0f), c10_a = (float8)(0.0f), c11_a = (float8)(0.0f); \
    float8 c12_a = (float8)(0.0f), c13_a = (float8)(0.0f), c14_a = (float8)(0.0f), c15_a = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_pack, N * 4, total_rows, N * 4, (int2)(n0, (blk + 1) * (ROWS_PER_BLK))); \
            if (n_sg < 4 && n_sg * 32 < lim) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_f16, K * 2, M, K * 2, (int2)((blk + 1) * 128,      m0 + n_sg * 32)); \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_f16, K * 2, M, K * 2, (int2)((blk + 1) * 128 + 32, m0 + n_sg * 32)); \
            } \
        } \
        BLK_MACRO(W_pack, total_rows, blk, TILE_FN, EXL3_F16_STEP_PAIR_DENSE); \
    } \
    const float sv = (col < N) ? (float)Svh[col] : 0.0f; \
    EXL3_PRE_F16_STORE32(c0_a,  c1_a,  c2_a,  c3_a,   0, lim, EXL3_PRE_STORE8_DENSE_OFF); \
    EXL3_PRE_F16_STORE32(c4_a,  c5_a,  c6_a,  c7_a,  32, lim, EXL3_PRE_STORE8_DENSE_OFF); \
    EXL3_PRE_F16_STORE32(c8_a,  c9_a,  c10_a, c11_a, 64, lim, EXL3_PRE_STORE8_DENSE_OFF); \
    EXL3_PRE_F16_STORE32(c12_a, c13_a, c14_a, c15_a, 96, lim, EXL3_PRE_STORE8_DENSE_OFF); \
}

// 9 Dense Exact FP16 Prefill Kernels (b4..b16)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b3,   6, EXL3_BLK_STEP_b3,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b4,   8, EXL3_BLK_STEP_b4,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b5,  10, EXL3_BLK_STEP_b5,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b6,  12, EXL3_BLK_STEP_b6,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b7,  14, EXL3_BLK_STEP_b7,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_exact)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b14, 28, EXL3_BLK_STEP_b14, exl3_b14_tile_f16_exact)
EXL3_DEFINE_DENSE_PRE_F16(exl3_mul1_dense_pre_f16_b16, 32, EXL3_BLK_STEP_b16, exl3_b16_tile_f16_exact)

// --- Grouped MoE Exact FP16 Prefill Generator ---
// Grid: (max_tiles * ceil(N/128), 1, 1), Local: (128, 1, 1)
#define EXL3_DEFINE_MOE_PRE_F16(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const half* restrict A_f16, \
    global const uint* restrict W_pack, \
    global const half* restrict Svh, \
    global const int*  restrict Perm, \
    global const int*  restrict Tiles, \
    global const int*  restrict NTiles, \
    global ushort*     restrict Out, \
    const int P, const int N, const int K, const int E, const int apply_out_h128 \
) { \
    local float slm_epi[32][8][16]; \
    const int NS   = (N + 127) >> 7; \
    const int wg   = (int)get_group_id(0); \
    const int tile = wg / NS; \
    if (tile >= NTiles[0]) return; \
    const int wg_n0 = (wg - tile * NS) * 128; \
    const int n_sg  = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int n0    = wg_n0 + n_sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    if (len <= 0) return; \
    if (e < 0 || e >= E) { \
        if (col < N) { \
            for (int _r = 0; _r < len; ++_r) { \
                const long _dr = (Perm != 0) ? (long)Perm[start + _r] : (long)(start + _r); \
                Out[_dr * N + col] = (ushort)0; \
            } \
        } \
        return; \
    } \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    global const uint* W_e   = W_pack + (long)e * total_rows * N; \
    global const half* Svh_e = Svh    + (long)e * N; \
    float8 c0_a = (float8)(0.0f), c1_a = (float8)(0.0f), c2_a = (float8)(0.0f), c3_a = (float8)(0.0f); \
    float8 c4_a = (float8)(0.0f), c5_a = (float8)(0.0f), c6_a = (float8)(0.0f), c7_a = (float8)(0.0f); \
    float8 c8_a = (float8)(0.0f), c9_a = (float8)(0.0f), c10_a = (float8)(0.0f), c11_a = (float8)(0.0f); \
    float8 c12_a = (float8)(0.0f), c13_a = (float8)(0.0f), c14_a = (float8)(0.0f), c15_a = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, (blk + 1) * (ROWS_PER_BLK))); \
            if (n_sg < 4 && n_sg * 32 < len) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_f16, K * 2, P, K * 2, (int2)((blk + 1) * 128,      start + n_sg * 32)); \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_f16, K * 2, P, K * 2, (int2)((blk + 1) * 128 + 32, start + n_sg * 32)); \
            } \
        } \
        BLK_MACRO(W_e, total_rows, blk, TILE_FN, EXL3_F16_STEP_PAIR_MOE); \
    } \
    const float sv = (col < N) ? (float)Svh_e[col] : 0.0f; \
    EXL3_PRE_F16_STORE32(c0_a,  c1_a,  c2_a,  c3_a,   0, len, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_F16_STORE32(c4_a,  c5_a,  c6_a,  c7_a,  32, len, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_F16_STORE32(c8_a,  c9_a,  c10_a, c11_a, 64, len, EXL3_PRE_STORE8_MOE); \
    EXL3_PRE_F16_STORE32(c12_a, c13_a, c14_a, c15_a, 96, len, EXL3_PRE_STORE8_MOE); \
}

// 7 Grouped MoE Exact FP16 Prefill Kernels (128M tile, 256-GRF, b4..b12)
EXL3_DEFINE_MOE_PRE_F16(exl3_mul1_moe_pre_f16_b4,   8, EXL3_BLK_STEP_b4,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE_F16(exl3_mul1_moe_pre_f16_b5,  10, EXL3_BLK_STEP_b5,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE_F16(exl3_mul1_moe_pre_f16_b6,  12, EXL3_BLK_STEP_b6,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE_F16(exl3_mul1_moe_pre_f16_b7,  14, EXL3_BLK_STEP_b7,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE_F16(exl3_mul1_moe_pre_f16_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE_F16(exl3_mul1_moe_pre_f16_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE_F16(exl3_mul1_moe_pre_f16_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_exact)

// =========================================================================
// PART 3C: Ultra-Fast Exact-FP16 raw1024 MoE Prefill (128M x 128N / 256N)
//   - Branchless 4-DPAS {Atomic} chains, zero K-loop FMA (raw1024 weights)
//   - Transposed SLM H128 epilogue (24x fewer SLM sends, full in-register H8)
//   - Exact pre-H128 FP32 affine cancel (avoids 128x DC cancellation!)
//   - Compile-time split FUSED_SILU=0 (t128 down, t256 gate) vs FUSED_SILU=1
//     (t256_silu up + native_exp SiLU + Suh_d + FWHT128) -> ~2.5K lines,
//     fits L1 I-cache, 2-4 WGs/XeCore occupancy, 0 B spill across all 21 kernels!
// =========================================================================

#define EXL3_LDX_FAST(A_PTR, MAX_H, K32_OFF, ROW_START) \
    __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
        (long)(A_PTR), K * 2 - 1, (MAX_H) - 1, K * 2 - 1, (int2)((K32_OFF), (ROW_START)))

#define EXL3_DPAS8_ATOMIC(X_V, B0_T, B1_T, A0, A1, A2, A3) { \
    (A0) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8((X_V), 0), (B0_T), (A0)); \
    (A1) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8((X_V), 1), (B0_T), (A1)); \
    (A2) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8((X_V), 2), (B0_T), (A2)); \
    (A3) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8((X_V), 3), (B0_T), (A3)); \
    (A0) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8((X_V), 4), (B1_T), (A0)); \
    (A1) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8((X_V), 5), (B1_T), (A1)); \
    (A2) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8((X_V), 6), (B1_T), (A2)); \
    (A3) = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8((X_V), 7), (B1_T), (A3)); \
}

inline float8 exl3_load_asum8(global const float* A_asum, const int r, const int P, const int asum_parts) {
    float8 s = exl3_load_sx8(A_asum, r, P);
    if (asum_parts > 1) s += exl3_load_sx8(A_asum + P, r, P);
    return s;
}

#define EXL3_STEP_SBUF_FAST(P_IDX, B0_T, B1_T) { \
    const int _koff = blk * 128 + (P_IDX) * 32; \
    { const exl3_ushort64 _x = EXL3_LDX_FAST(A_f16, P, _koff, start +  0); EXL3_DPAS8_ATOMIC(_x, (B0_T), (B1_T), c0_a,  c1_a,  c2_a,  c3_a); } \
    if (len > 32) { const exl3_ushort64 _x = EXL3_LDX_FAST(A_f16, P, _koff, start + 32); EXL3_DPAS8_ATOMIC(_x, (B0_T), (B1_T), c4_a,  c5_a,  c6_a,  c7_a); } \
    if (len > 64) { const exl3_ushort64 _x = EXL3_LDX_FAST(A_f16, P, _koff, start + 64); EXL3_DPAS8_ATOMIC(_x, (B0_T), (B1_T), c8_a,  c9_a,  c10_a, c11_a); } \
    if (len > 96) { const exl3_ushort64 _x = EXL3_LDX_FAST(A_f16, P, _koff, start + 96); EXL3_DPAS8_ATOMIC(_x, (B0_T), (B1_T), c12_a, c13_a, c14_a, c15_a); } \
}

#define EXL3_FAST_H128_STORE32(A0, A1, A2, A3, ROFF, SLM_HB, NHB, FUSED_SILU) { \
    if ((ROFF) < len) { \
        { \
            const float8 _as0 = exl3_load_asum8(A_asum, start + (ROFF) + 0, P, asum_parts); \
            uint8 _w0; \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) _w0[_r] = as_uint(exl3_fwht16_fast(fma((A0)[_r], EXL3_C_MUL1_F32, _as0[_r] * EXL3_D_MUL1_F32), m1, m2, m4, m8)); \
            intel_sub_group_block_write8((local uint*)&(SLM_HB)[n_sg][ 0][0], _w0); \
        } \
        if ((ROFF) + 8 < len) { \
            const float8 _as1 = exl3_load_asum8(A_asum, start + (ROFF) + 8, P, asum_parts); \
            uint8 _w1; \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) _w1[_r] = as_uint(exl3_fwht16_fast(fma((A1)[_r], EXL3_C_MUL1_F32, _as1[_r] * EXL3_D_MUL1_F32), m1, m2, m4, m8)); \
            intel_sub_group_block_write8((local uint*)&(SLM_HB)[n_sg][ 8][0], _w1); \
        } \
        if ((ROFF) + 16 < len) { \
            const float8 _as2 = exl3_load_asum8(A_asum, start + (ROFF) + 16, P, asum_parts); \
            uint8 _w2; \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) _w2[_r] = as_uint(exl3_fwht16_fast(fma((A2)[_r], EXL3_C_MUL1_F32, _as2[_r] * EXL3_D_MUL1_F32), m1, m2, m4, m8)); \
            intel_sub_group_block_write8((local uint*)&(SLM_HB)[n_sg][16][0], _w2); \
        } \
        if ((ROFF) + 24 < len) { \
            const float8 _as3 = exl3_load_asum8(A_asum, start + (ROFF) + 24, P, asum_parts); \
            uint8 _w3; \
            _Pragma("unroll") for (int _r = 0; _r < 8; ++_r) _w3[_r] = as_uint(exl3_fwht16_fast(fma((A3)[_r], EXL3_C_MUL1_F32, _as3[_r] * EXL3_D_MUL1_F32), m1, m2, m4, m8)); \
            intel_sub_group_block_write8((local uint*)&(SLM_HB)[n_sg][24][0], _w3); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int _r0 = n_sg * 4; \
        float _rs[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        if ((ROFF) + _r0 < len) { \
            const float4 _s0 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[0][_r0][0])); \
            const float4 _s1 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[1][_r0][0])); \
            const float4 _s2 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[2][_r0][0])); \
            const float4 _s3 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[3][_r0][0])); \
            const float4 _s4 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[4][_r0][0])); \
            const float4 _s5 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[5][_r0][0])); \
            const float4 _s6 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[6][_r0][0])); \
            const float4 _s7 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[7][_r0][0])); \
            const float4 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
            const float4 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
            const float4 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
            const float4 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
            const float4 _y0 = (_b0 + _b4) * sv0, _y1 = (_b1 + _b5) * sv1, _y2 = (_b2 + _b6) * sv2, _y3 = (_b3 + _b7) * sv3; \
            const float4 _y4 = (_b0 - _b4) * sv4, _y5 = (_b1 - _b5) * sv5, _y6 = (_b2 - _b6) * sv6, _y7 = (_b3 - _b7) * sv7; \
            if (FUSED_SILU) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < len) { \
                        const ushort8 _gr = intel_sub_group_block_read_us8(Gate_bf16 + (long)(start + _rl) * N + hb_n0); \
                        float _v[8]; \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s0); _v[0] = (_g / (1.0f + native_exp(-_g))) * _y0[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s1); _v[1] = (_g / (1.0f + native_exp(-_g))) * _y1[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s2); _v[2] = (_g / (1.0f + native_exp(-_g))) * _y2[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s3); _v[3] = (_g / (1.0f + native_exp(-_g))) * _y3[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s4); _v[4] = (_g / (1.0f + native_exp(-_g))) * _y4[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s5); _v[5] = (_g / (1.0f + native_exp(-_g))) * _y5[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s6); _v[6] = (_g / (1.0f + native_exp(-_g))) * _y6[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s7); _v[7] = (_g / (1.0f + native_exp(-_g))) * _y7[_rr]; } \
                        exl3_fwht128_sg16_fast(_v, m1, m2, m4, m8); \
                        ushort8 _oh; \
                        float _bs = 0.0f; \
                        _Pragma("unroll") \
                        for (int _j = 0; _j < 8; ++_j) { \
                            const half _hv = (half)_v[_j]; \
                            _oh[_j] = as_ushort(_hv); \
                            _bs += (float)_hv; \
                        } \
                        intel_sub_group_block_write_us8(Out + (long)(start + _rl) * N + hb_n0, _oh); \
                        _bs = sub_group_reduce_add(_bs); \
                        _rs[_rr] = _bs; \
                        if ((NHB) == 1 && lane == 0) Out_asum[(long)part * P + start + _rl] = _bs; \
                    } \
                } \
            } else { \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < len) { \
                        const ushort8 _ob = (ushort8)( \
                            intel_convert_bfloat16_as_ushort(_y0[_rr]), intel_convert_bfloat16_as_ushort(_y1[_rr]), \
                            intel_convert_bfloat16_as_ushort(_y2[_rr]), intel_convert_bfloat16_as_ushort(_y3[_rr]), \
                            intel_convert_bfloat16_as_ushort(_y4[_rr]), intel_convert_bfloat16_as_ushort(_y5[_rr]), \
                            intel_convert_bfloat16_as_ushort(_y6[_rr]), intel_convert_bfloat16_as_ushort(_y7[_rr])); \
                        const long _dr = (Perm != 0) ? (long)Perm[start + _rl] : (long)(start + _rl); \
                        intel_sub_group_block_write_us8(Out + _dr * N + hb_n0, _ob); \
                    } \
                } \
            } \
        } \
        if (FUSED_SILU && (NHB) > 1) { \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (lane == 0 && (ROFF) + _r0 < len) { \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) slm_epi[0][0][_r0 + _rr][hb] = _rs[_rr]; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (hb == 0 && lane == 0 && (ROFF) + _r0 < len) { \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < len) { \
                        float _tot = 0.0f; \
                        _Pragma("unroll") \
                        for (int _b = 0; _b < (NHB); ++_b) _tot += slm_epi[0][0][_r0 + _rr][_b]; \
                        Out_asum[(long)part * P + start + _rl] = _tot; \
                    } \
                } \
            } \
        } \
        if ((ROFF) + 32 < len) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

#define EXL3_DEFINE_MOE_PRE_RAW_FAST(KNAME, NHB, TILE_N, PF_W2, FUSED_SILU, ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const half*   restrict A_f16, \
    global const float*  restrict A_asum, \
    global const uint*   restrict W_pack, \
    global const half*   restrict Svh, \
    global const int*    restrict Perm, \
    global const int*    restrict Tiles, \
    global const int*    restrict NTiles, \
    global const ushort* restrict Gate_bf16, \
    global const half*   restrict Suh_d, \
    global ushort*       restrict Out, \
    global float*        restrict Out_asum, \
    const int P, const int N, const int K, const int E, const int asum_parts \
) { \
    local float slm_epi[NHB][8][32][16] __attribute__((aligned(64))); \
    const int NS    = N / (TILE_N); \
    const int wg    = (int)get_group_id(0); \
    const int tile  = wg / NS; \
    if (tile >= NTiles[0]) return; \
    const int part  = wg - tile * NS; \
    const int wg_n0 = part * (TILE_N); \
    const int sg    = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int hb    = sg >> 3; \
    const int n_sg  = sg & 7; \
    const int hb_n0 = wg_n0 + (hb << 7); \
    const int n0    = wg_n0 + sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    if (len <= 0) return; \
    if (e < 0 || e >= E) { \
        for (int _r = 0; _r < len; ++_r) { \
            const long _dr = (!FUSED_SILU && Perm != 0) ? (long)Perm[start + _r] : (long)(start + _r); \
            Out[_dr * N + col] = (ushort)0; \
            if (FUSED_SILU && sg == 0 && lane == 0) Out_asum[(long)part * P + start + _r] = 0.0f; \
        } \
        return; \
    } \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    global const uint* W_e   = W_pack + (long)e * total_rows * N; \
    global const half* Svh_e = Svh    + (long)e * N; \
    intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 0)); \
    if ((PF_W2) && (ROWS_PER_BLK) > 8)  intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 8)); \
    if ((PF_W2) && (ROWS_PER_BLK) > 16) intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 16)); \
    if (sg < 8 && ((sg & 3) * 32) < len) \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_f16, K * 2, P, K * 2, (int2)((sg >> 2) * 32, start + (sg & 3) * 32)); \
    float8 c0_a = (float8)(0.0f), c1_a = (float8)(0.0f), c2_a = (float8)(0.0f), c3_a = (float8)(0.0f); \
    float8 c4_a = (float8)(0.0f), c5_a = (float8)(0.0f), c6_a = (float8)(0.0f), c7_a = (float8)(0.0f); \
    float8 c8_a = (float8)(0.0f), c9_a = (float8)(0.0f), c10_a = (float8)(0.0f), c11_a = (float8)(0.0f); \
    float8 c12_a = (float8)(0.0f), c13_a = (float8)(0.0f), c14_a = (float8)(0.0f), c15_a = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            const int _ny = (blk + 1) * (ROWS_PER_BLK); \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny)); \
            if ((PF_W2) && (ROWS_PER_BLK) > 8)  intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny + 8)); \
            if ((PF_W2) && (ROWS_PER_BLK) > 16) intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny + 16)); \
            if (sg < 8 && ((sg & 3) * 32) < len) \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_f16, K * 2, P, K * 2, (int2)((blk + 1) * 128 + (sg >> 2) * 32, start + (sg & 3) * 32)); \
        } \
        BLK_MACRO(W_e, total_rows, blk, TILE_FN, EXL3_STEP_SBUF_FAST); \
    } \
    const float sc = EXL3_INV_SQRT128; \
    const ushort8 svr = intel_sub_group_block_read_us8((global const ushort*)(Svh_e + hb_n0)); \
    float sv0 = (float)as_half(svr.s0) * sc; \
    float sv1 = (float)as_half(svr.s1) * sc; \
    float sv2 = (float)as_half(svr.s2) * sc; \
    float sv3 = (float)as_half(svr.s3) * sc; \
    float sv4 = (float)as_half(svr.s4) * sc; \
    float sv5 = (float)as_half(svr.s5) * sc; \
    float sv6 = (float)as_half(svr.s6) * sc; \
    float sv7 = (float)as_half(svr.s7) * sc; \
    if (FUSED_SILU) { \
        const ushort8 sdr = intel_sub_group_block_read_us8((global const ushort*)(Suh_d + (long)e * N + hb_n0)); \
        sv0 *= (float)as_half(sdr.s0); \
        sv1 *= (float)as_half(sdr.s1); \
        sv2 *= (float)as_half(sdr.s2); \
        sv3 *= (float)as_half(sdr.s3); \
        sv4 *= (float)as_half(sdr.s4); \
        sv5 *= (float)as_half(sdr.s5); \
        sv6 *= (float)as_half(sdr.s6); \
        sv7 *= (float)as_half(sdr.s7); \
    } \
    const uint m1 = (lane & 1) ? 0x80000000u : 0u; \
    const uint m2 = (lane & 2) ? 0x80000000u : 0u; \
    const uint m4 = (lane & 4) ? 0x80000000u : 0u; \
    const uint m8 = (lane & 8) ? 0x80000000u : 0u; \
    EXL3_FAST_H128_STORE32(c0_a,  c1_a,  c2_a,  c3_a,   0, slm_epi[hb], NHB, FUSED_SILU); \
    EXL3_FAST_H128_STORE32(c4_a,  c5_a,  c6_a,  c7_a,  32, slm_epi[hb], NHB, FUSED_SILU); \
    EXL3_FAST_H128_STORE32(c8_a,  c9_a,  c10_a, c11_a, 64, slm_epi[hb], NHB, FUSED_SILU); \
    EXL3_FAST_H128_STORE32(c12_a, c13_a, c14_a, c15_a, 96, slm_epi[hb], NHB, FUSED_SILU); \
}

// 7 x 128M x 128N Pure Fast raw1024 MoE Prefill Kernels (Down-proj: PF_W2=1, 4 WGs/XeCore)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t128_b4,  1, 128, 1, 0,  8, EXL3_BLK_STEP_b4,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t128_b5,  1, 128, 1, 0, 10, EXL3_BLK_STEP_b5,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t128_b6,  1, 128, 1, 0, 12, EXL3_BLK_STEP_b6,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t128_b7,  1, 128, 1, 0, 14, EXL3_BLK_STEP_b7,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t128_b8,  1, 128, 1, 0, 16, EXL3_BLK_STEP_b8,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t128_b10, 1, 128, 1, 0, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t128_b12, 1, 128, 1, 0, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw)

// 7 x 128M x 256N Pure Fast raw1024 MoE Prefill Kernels (Gate/Down-proj: PF_W2=1 for b8+ prefetch, 2 WGs/XeCore)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_b4,  2, 256, 1, 0,  8, EXL3_BLK_STEP_b4,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_b5,  2, 256, 1, 0, 10, EXL3_BLK_STEP_b5,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_b6,  2, 256, 1, 0, 12, EXL3_BLK_STEP_b6,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_b7,  2, 256, 1, 0, 14, EXL3_BLK_STEP_b7,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_b8,  2, 256, 1, 0, 16, EXL3_BLK_STEP_b8,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_b10, 2, 256, 1, 0, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_b12, 2, 256, 1, 0, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw)

// 7 x 128M x 256N Fused Up+SiLU+Suh_d+FWHT128 raw1024 MoE Prefill Kernels (I=512 NS=2 & I=256 NS=1)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_silu_b4,  2, 256, 1, 1,  8, EXL3_BLK_STEP_b4,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_silu_b5,  2, 256, 1, 1, 10, EXL3_BLK_STEP_b5,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_silu_b6,  2, 256, 1, 1, 12, EXL3_BLK_STEP_b6,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_silu_b7,  2, 256, 1, 1, 14, EXL3_BLK_STEP_b7,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_silu_b8,  2, 256, 1, 1, 16, EXL3_BLK_STEP_b8,  exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_silu_b10, 2, 256, 1, 1, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_raw_from_v4)
EXL3_DEFINE_MOE_PRE_RAW_FAST(exl3_mul1_moe_pre_raw_t256_silu_b12, 2, 256, 1, 1, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_raw)

#undef EXL3_DEFINE_MOE_PRE_RAW_FAST
#undef EXL3_FAST_H128_STORE32
#undef EXL3_STEP_SBUF_FAST
#undef EXL3_DPAS8_ATOMIC
#undef EXL3_LDX_FAST

// =========================================================================
// PART 3D: Ultra-Fast Zero-Bias i8 x u8 (367 TOPS INT8 DPAS) MoE Prefill
//   - Per-row Sx (zero Sx_blk loads or float conversions in K-loop!)
//   - Unsigned u8 = bsum >> 2 (zero XOR), exact 65536-state OLS (A_U8, B_U8)
//   - Pre-H128 FP32 affine cancel + transposed SLM H128 epilogue
//   - Compile-time split FUSED_SILU=0 (Gate) vs FUSED_SILU=1 (Up+SiLU+Suh_d+FWHT128 -> exact FP16 a_down!)
//   - 128M x 256N (2 WGs/XeCore, 32 KiB SLM, 0 B spill across b4..b10!)
// =========================================================================

#define EXL3_I8U8_DPAS_X(XV, B0_U8, B1_U8, A0, A1, A2, A3) { \
    (A0) = intel_sub_group_i8_u8_matrix_mad_k32(EXL3_SHUF8((XV), 0), (B0_U8), (A0)); \
    (A1) = intel_sub_group_i8_u8_matrix_mad_k32(EXL3_SHUF8((XV), 1), (B0_U8), (A1)); \
    (A2) = intel_sub_group_i8_u8_matrix_mad_k32(EXL3_SHUF8((XV), 2), (B0_U8), (A2)); \
    (A3) = intel_sub_group_i8_u8_matrix_mad_k32(EXL3_SHUF8((XV), 3), (B0_U8), (A3)); \
    (A0) = intel_sub_group_i8_u8_matrix_mad_k32(EXL3_SHUF8((XV), 4), (B1_U8), (A0)); \
    (A1) = intel_sub_group_i8_u8_matrix_mad_k32(EXL3_SHUF8((XV), 5), (B1_U8), (A1)); \
    (A2) = intel_sub_group_i8_u8_matrix_mad_k32(EXL3_SHUF8((XV), 6), (B1_U8), (A2)); \
    (A3) = intel_sub_group_i8_u8_matrix_mad_k32(EXL3_SHUF8((XV), 7), (B1_U8), (A3)); \
}

#define EXL3_I8U8_DPAS_32R(K64, B0_U8, B1_U8, ROFF, A0, A1, A2, A3) { \
    if ((ROFF) < len) { \
        const exl3_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)A_i8, K - 1, P - 1, K - 1, (int2)((K64) * 32, start + (ROFF))); \
        EXL3_I8U8_DPAS_X(_x, (B0_U8), (B1_U8), A0, A1, A2, A3); \
    } \
}

#define EXL3_I8U8_STEP_K64(K64, B0_U8, B1_U8) { \
    EXL3_I8U8_DPAS_32R((K64), (B0_U8), (B1_U8),  0, c0_a,  c1_a,  c2_a,  c3_a); \
    EXL3_I8U8_DPAS_32R((K64), (B0_U8), (B1_U8), 32, c4_a,  c5_a,  c6_a,  c7_a); \
    EXL3_I8U8_DPAS_32R((K64), (B0_U8), (B1_U8), 64, c8_a,  c9_a,  c10_a, c11_a); \
    EXL3_I8U8_DPAS_32R((K64), (B0_U8), (B1_U8), 96, c12_a, c13_a, c14_a, c15_a); \
}

#define EXL3_U8_BLK_b4(W_PTR, TOT_R, STEP_FN) { \
    const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 8)); \
    uint _v0, _v1, _v2, _v3; \
    { \
        exl3_b4_build_v4(_w.s0, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t0 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s1, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t1 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s2, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t2 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s3, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t3 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        STEP_FN(blk * 2 + 0, (uint8)(_t0, _t1), (uint8)(_t2, _t3)); \
    } \
    { \
        exl3_b4_build_v4(_w.s4, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t0 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s5, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t1 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s6, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t2 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        exl3_b4_build_v4(_w.s7, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t3 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 12u, 10u, 8u); \
        STEP_FN(blk * 2 + 1, (uint8)(_t0, _t1), (uint8)(_t2, _t3)); \
    } \
}

#define EXL3_U8_BLK_b5(W_PTR, TOT_R, STEP_FN) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 10 + _hi * 5)); \
        const uint _r0x = sub_group_shuffle_xor(_w.s0, 8), _r1x = sub_group_shuffle_xor(_w.s1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_w.s2, 8), _r3x = sub_group_shuffle_xor(_w.s3, 8); \
        const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
        const uint _s0 = exl3_sel_lo(_w.s0, _r0x, ch), _s1 = exl3_sel_hi(_w.s0, _r0x, ch); \
        const uint _s2 = exl3_sel_lo(_w.s1, _r1x, ch), _s3 = exl3_sel_hi(_w.s1, _r1x, ch); \
        const uint _s4 = exl3_sel_lo(_w.s2, _r2x, ch), _s5 = exl3_sel_hi(_w.s2, _r2x, ch); \
        const uint _s6 = exl3_sel_lo(_w.s3, _r3x, ch), _s7 = exl3_sel_hi(_w.s3, _r3x, ch); \
        const uint _s8 = exl3_sel_lo(_w.s4, _r4x, ch), _s9 = exl3_sel_hi(_w.s4, _r4x, ch); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b5_build_v4_from_w3(_s0, _s1, _s2, ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t0 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
        exl3_b5_build_v4_from_w3((_s2 << 16) | (_s3 >> 16), (_s3 << 16) | (_s4 >> 16), _s4 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t1 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
        exl3_b5_build_v4_from_w3(_s5, _s6, _s7, ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t2 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
        exl3_b5_build_v4_from_w3((_s7 << 16) | (_s8 >> 16), (_s8 << 16) | (_s9 >> 16), _s9 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t3 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 14u, 11u, 9u, 6u); \
        STEP_FN(blk * 2 + _hi, (uint8)(_t0, _t1), (uint8)(_t2, _t3)); \
    } \
}

#define EXL3_U8_BLK_b6(W_PTR, TOT_R, STEP_FN) { \
    const uint8 _w0 = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 12)); \
    const uint4 _w1 = __builtin_IB_subgroup_block_read_flat_u32_m4k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 12 + 8)); \
    const uint _wr[12] = {_w0.s0, _w0.s1, _w0.s2, _w0.s3, _w0.s4, _w0.s5, _w0.s6, _w0.s7, _w1.s0, _w1.s1, _w1.s2, _w1.s3}; \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint _r0 = _wr[_hi * 6 + 0], _r1 = _wr[_hi * 6 + 1], _r2 = _wr[_hi * 6 + 2]; \
        const uint _r3 = _wr[_hi * 6 + 3], _r4 = _wr[_hi * 6 + 4], _r5 = _wr[_hi * 6 + 5]; \
        const uint _r0x = sub_group_shuffle_xor(_r0, 8), _r1x = sub_group_shuffle_xor(_r1, 8), _r2x = sub_group_shuffle_xor(_r2, 8); \
        const uint _r3x = sub_group_shuffle_xor(_r3, 8), _r4x = sub_group_shuffle_xor(_r4, 8), _r5x = sub_group_shuffle_xor(_r5, 8); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b6_build_v4_from_w3(exl3_sel_lo(_r0, _r0x, ch), exl3_sel_hi(_r0, _r0x, ch), exl3_sel_lo(_r1, _r1x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t0 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        exl3_b6_build_v4_from_w3(exl3_sel_hi(_r1, _r1x, ch), exl3_sel_lo(_r2, _r2x, ch), exl3_sel_hi(_r2, _r2x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t1 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        exl3_b6_build_v4_from_w3(exl3_sel_lo(_r3, _r3x, ch), exl3_sel_hi(_r3, _r3x, ch), exl3_sel_lo(_r4, _r4x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t2 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        exl3_b6_build_v4_from_w3(exl3_sel_hi(_r4, _r4x, ch), exl3_sel_lo(_r5, _r5x, ch), exl3_sel_hi(_r5, _r5x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t3 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 13u, 10u, 7u, 4u); \
        STEP_FN(blk * 2 + _hi, (uint8)(_t0, _t1), (uint8)(_t2, _t3)); \
    } \
}

#define EXL3_U8_BLK_b7(W_PTR, TOT_R, STEP_FN) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 14 + _hi * 7)); \
        const uint _r0x = sub_group_shuffle_xor(_w.s0, 8), _r1x = sub_group_shuffle_xor(_w.s1, 8); \
        const uint _r2x = sub_group_shuffle_xor(_w.s2, 8), _r3x = sub_group_shuffle_xor(_w.s3, 8); \
        const uint _r4x = sub_group_shuffle_xor(_w.s4, 8), _r5x = sub_group_shuffle_xor(_w.s5, 8); \
        const uint _r6x = sub_group_shuffle_xor(_w.s6, 8); \
        const uint _s0  = exl3_sel_lo(_w.s0, _r0x, ch), _s1  = exl3_sel_hi(_w.s0, _r0x, ch); \
        const uint _s2  = exl3_sel_lo(_w.s1, _r1x, ch), _s3  = exl3_sel_hi(_w.s1, _r1x, ch); \
        const uint _s4  = exl3_sel_lo(_w.s2, _r2x, ch), _s5  = exl3_sel_hi(_w.s2, _r2x, ch); \
        const uint _s6  = exl3_sel_lo(_w.s3, _r3x, ch), _s7  = exl3_sel_hi(_w.s3, _r3x, ch); \
        const uint _s8  = exl3_sel_lo(_w.s4, _r4x, ch), _s9  = exl3_sel_hi(_w.s4, _r4x, ch); \
        const uint _s10 = exl3_sel_lo(_w.s5, _r5x, ch), _s11 = exl3_sel_hi(_w.s5, _r5x, ch); \
        const uint _s12 = exl3_sel_lo(_w.s6, _r6x, ch), _s13 = exl3_sel_hi(_w.s6, _r6x, ch); \
        uint _v0, _v1, _v2, _v3; \
        exl3_b7_build_v4_from_w4(_s0, _s1, _s2, _s3, ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t0 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
        exl3_b7_build_v4_from_w4((_s3 << 16) | (_s4 >> 16), (_s4 << 16) | (_s5 >> 16), (_s5 << 16) | (_s6 >> 16), _s6 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t1 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
        exl3_b7_build_v4_from_w4(_s7, _s8, _s9, _s10, ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t2 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
        exl3_b7_build_v4_from_w4((_s10 << 16) | (_s11 >> 16), (_s11 << 16) | (_s12 >> 16), (_s12 << 16) | (_s13 >> 16), _s13 << 16, ch, &_v0, &_v1, &_v2, &_v3); \
        const uint4 _t3 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 13u, 9u, 6u, 2u); \
        STEP_FN(blk * 2 + _hi, (uint8)(_t0, _t1), (uint8)(_t2, _t3)); \
    } \
}

#define EXL3_U8_BLK_b8(W_PTR, TOT_R, STEP_FN) { \
    uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
        (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 16)); \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        uint _v0, _v1, _v2, _v3; \
        exl3_b8_build_v4(_w.s0, _w.s1, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t0 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
        exl3_b8_build_v4(_w.s2, _w.s3, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t1 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
        const int _kx = (blk * 2 + _hi) * 32; \
        const exl3_ushort64 _x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
            (long)A_i8, K - 1, P - 1, K - 1, (int2)(_kx, start)); \
        exl3_b8_build_v4(_w.s4, _w.s5, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t2 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
        exl3_b8_build_v4(_w.s6, _w.s7, ch, &_v0, &_v1, &_v2, &_v3); const uint4 _t3 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 12u, 8u, 4u, 0u); \
        if (_hi == 0) _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
            (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 16 + 8)); \
        const uint8 _b0 = (uint8)(_t0, _t1), _b1 = (uint8)(_t2, _t3); \
        EXL3_I8U8_DPAS_X(_x0, _b0, _b1, c0_a, c1_a, c2_a, c3_a); \
        EXL3_I8U8_DPAS_32R(blk * 2 + _hi, _b0, _b1, 32, c4_a,  c5_a,  c6_a,  c7_a); \
        EXL3_I8U8_DPAS_32R(blk * 2 + _hi, _b0, _b1, 64, c8_a,  c9_a,  c10_a, c11_a); \
        EXL3_I8U8_DPAS_32R(blk * 2 + _hi, _b0, _b1, 96, c12_a, c13_a, c14_a, c15_a); \
    } \
}

#define EXL3_U8_BLK_b10(W_PTR, TOT_R, STEP_FN) { \
    _Pragma("unroll") \
    for (int _hi = 0; _hi < 2; ++_hi) { \
        uint8 _b0, _b1; \
        { \
            const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 20 + _hi * 10)); \
            const uint _r0x = sub_group_shuffle_xor(_w.s0, 8), _r1x = sub_group_shuffle_xor(_w.s1, 8); \
            const uint _r2x = sub_group_shuffle_xor(_w.s2, 8), _r3x = sub_group_shuffle_xor(_w.s3, 8); \
            const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b10_build_v4_from_w5(exl3_sel_lo(_w.s0, _r0x, ch), exl3_sel_hi(_w.s0, _r0x, ch), \
                                      exl3_sel_lo(_w.s1, _r1x, ch), exl3_sel_hi(_w.s1, _r1x, ch), \
                                      exl3_sel_lo(_w.s2, _r2x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
            const uint4 _t0 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
            exl3_b10_build_v4_from_w5(exl3_sel_hi(_w.s2, _r2x, ch), exl3_sel_lo(_w.s3, _r3x, ch), \
                                      exl3_sel_hi(_w.s3, _r3x, ch), exl3_sel_lo(_w.s4, _r4x, ch), \
                                      exl3_sel_hi(_w.s4, _r4x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
            const uint4 _t1 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
            _b0 = (uint8)(_t0, _t1); \
        } \
        { \
            const uint8 _w = __builtin_IB_subgroup_block_read_flat_u32_m8k16v1( \
                (long)(W_PTR), N * 4 - 1, (TOT_R) - 1, N * 4 - 1, (int2)(n0, blk * 20 + _hi * 10 + 5)); \
            const uint _r0x = sub_group_shuffle_xor(_w.s0, 8), _r1x = sub_group_shuffle_xor(_w.s1, 8); \
            const uint _r2x = sub_group_shuffle_xor(_w.s2, 8), _r3x = sub_group_shuffle_xor(_w.s3, 8); \
            const uint _r4x = sub_group_shuffle_xor(_w.s4, 8); \
            uint _v0, _v1, _v2, _v3; \
            exl3_b10_build_v4_from_w5(exl3_sel_lo(_w.s0, _r0x, ch), exl3_sel_hi(_w.s0, _r0x, ch), \
                                      exl3_sel_lo(_w.s1, _r1x, ch), exl3_sel_hi(_w.s1, _r1x, ch), \
                                      exl3_sel_lo(_w.s2, _r2x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
            const uint4 _t2 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
            exl3_b10_build_v4_from_w5(exl3_sel_hi(_w.s2, _r2x, ch), exl3_sel_lo(_w.s3, _r3x, ch), \
                                      exl3_sel_hi(_w.s3, _r3x, ch), exl3_sel_lo(_w.s4, _r4x, ch), \
                                      exl3_sel_hi(_w.s4, _r4x, ch), ch, &_v0, &_v1, &_v2, &_v3); \
            const uint4 _t3 = exl3_tile_u8_from_v4(_v0, _v1, _v2, _v3, 15u, 10u, 5u, 0u); \
            _b1 = (uint8)(_t2, _t3); \
        } \
        STEP_FN(blk * 2 + _hi, _b0, _b1); \
    } \
}

#define EXL3_I8U8_H128_STORE32(A0, A1, A2, A3, ROFF, SLM_HB, NHB, FUSED_SILU) { \
    if ((ROFF) < len) { \
        { \
            const float8 _f0 = fma(convert_float8(A0), vload8(0, slm_sx + (ROFF) + 0), vload8(0, slm_asum + (ROFF) + 0)); \
            const float8 _w0 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f0), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&(SLM_HB)[n_sg][ 0][0], as_uint8(_w0)); \
        } \
        if ((ROFF) + 8 < len) { \
            const float8 _f1 = fma(convert_float8(A1), vload8(0, slm_sx + (ROFF) + 8), vload8(0, slm_asum + (ROFF) + 8)); \
            const float8 _w1 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f1), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&(SLM_HB)[n_sg][ 8][0], as_uint8(_w1)); \
        } \
        if ((ROFF) + 16 < len) { \
            const float8 _f2 = fma(convert_float8(A2), vload8(0, slm_sx + (ROFF) + 16), vload8(0, slm_asum + (ROFF) + 16)); \
            const float8 _w2 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f2), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&(SLM_HB)[n_sg][16][0], as_uint8(_w2)); \
        } \
        if ((ROFF) + 24 < len) { \
            const float8 _f3 = fma(convert_float8(A3), vload8(0, slm_sx + (ROFF) + 24), vload8(0, slm_asum + (ROFF) + 24)); \
            const float8 _w3 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f3), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&(SLM_HB)[n_sg][24][0], as_uint8(_w3)); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int _r0 = n_sg * 4; \
        float _rs[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
        if ((ROFF) + _r0 < len) { \
            const float4 _s0 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[0][_r0][0])); \
            const float4 _s1 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[1][_r0][0])); \
            const float4 _s2 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[2][_r0][0])); \
            const float4 _s3 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[3][_r0][0])); \
            const float4 _s4 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[4][_r0][0])); \
            const float4 _s5 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[5][_r0][0])); \
            const float4 _s6 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[6][_r0][0])); \
            const float4 _s7 = as_float4(intel_sub_group_block_read4((local const uint*)&(SLM_HB)[7][_r0][0])); \
            const float4 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
            const float4 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
            const float4 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
            const float4 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
            const float4 _y0 = (_b0 + _b4) * sv0, _y1 = (_b1 + _b5) * sv1, _y2 = (_b2 + _b6) * sv2, _y3 = (_b3 + _b7) * sv3; \
            const float4 _y4 = (_b0 - _b4) * sv4, _y5 = (_b1 - _b5) * sv5, _y6 = (_b2 - _b6) * sv6, _y7 = (_b3 - _b7) * sv7; \
            if ((FUSED_SILU) == 1) { \
                __attribute__((opencl_unroll_hint(1))) \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < len) { \
                        const ushort8 _gr = intel_sub_group_block_read_us8(Gate_bf16 + (long)(start + _rl) * N + hb_n0); \
                        float8 _sv; \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s0); _sv.s0 = (_g * native_recip(1.0f + native_exp(-_g))) * _y0[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s1); _sv.s1 = (_g * native_recip(1.0f + native_exp(-_g))) * _y1[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s2); _sv.s2 = (_g * native_recip(1.0f + native_exp(-_g))) * _y2[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s3); _sv.s3 = (_g * native_recip(1.0f + native_exp(-_g))) * _y3[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s4); _sv.s4 = (_g * native_recip(1.0f + native_exp(-_g))) * _y4[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s5); _sv.s5 = (_g * native_recip(1.0f + native_exp(-_g))) * _y5[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s6); _sv.s6 = (_g * native_recip(1.0f + native_exp(-_g))) * _y6[_rr]; } \
                        { const float _g = intel_convert_as_bfloat16_float(_gr.s7); _sv.s7 = (_g * native_recip(1.0f + native_exp(-_g))) * _y7[_rr]; } \
                        const float8 _t = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_sv), h16_unit, (float8)(0.0f)) * EXL3_INV_SQRT128; \
                        const float a0 = _t.s0 + _t.s1, a1 = _t.s0 - _t.s1, a2 = _t.s2 + _t.s3, a3 = _t.s2 - _t.s3; \
                        const float a4 = _t.s4 + _t.s5, a5 = _t.s4 - _t.s5, a6 = _t.s6 + _t.s7, a7 = _t.s6 - _t.s7; \
                        const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3; \
                        const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7; \
                        const float _v[8] = { b0 + b4, b1 + b5, b2 + b6, b3 + b7, b0 - b4, b1 - b5, b2 - b6, b3 - b7 }; \
                        ushort8 _oh; \
                        float _bs = 0.0f; \
                        _Pragma("unroll") \
                        for (int _j = 0; _j < 8; ++_j) { \
                            const half _hv = (half)_v[_j]; \
                            _oh[_j] = as_ushort(_hv); \
                            _bs += (float)_hv; \
                        } \
                        intel_sub_group_block_write_us8(Out + (long)(start + _rl) * N + hb_n0, _oh); \
                        _bs = sub_group_reduce_add(_bs); \
                        _rs[_rr] = _bs; \
                        if ((NHB) == 1 && lane == 0) Out_asum[(long)part * P + start + _rl] = _bs; \
                    } \
                } \
            } else { \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < len) { \
                        const ushort8 _ob = (ushort8)( \
                            intel_convert_bfloat16_as_ushort(_y0[_rr]), intel_convert_bfloat16_as_ushort(_y1[_rr]), \
                            intel_convert_bfloat16_as_ushort(_y2[_rr]), intel_convert_bfloat16_as_ushort(_y3[_rr]), \
                            intel_convert_bfloat16_as_ushort(_y4[_rr]), intel_convert_bfloat16_as_ushort(_y5[_rr]), \
                            intel_convert_bfloat16_as_ushort(_y6[_rr]), intel_convert_bfloat16_as_ushort(_y7[_rr])); \
                        const long _dr = (Perm != 0) ? (long)Perm[start + _rl] : (long)(start + _rl); \
                        intel_sub_group_block_write_us8(Out + _dr * N + hb_n0, _ob); \
                    } \
                } \
            } \
        } \
        if ((FUSED_SILU) == 1 && (NHB) > 1) { \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (lane == 0 && (ROFF) + _r0 < len) { \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) slm_epi[0][0][_r0 + _rr][hb] = _rs[_rr]; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (hb == 0 && lane == 0 && (ROFF) + _r0 < len) { \
                _Pragma("unroll") \
                for (int _rr = 0; _rr < 4; ++_rr) { \
                    const int _rl = (ROFF) + _r0 + _rr; \
                    if (_rl < len) { \
                        float _tot = 0.0f; \
                        _Pragma("unroll") \
                        for (int _b = 0; _b < (NHB); ++_b) _tot += slm_epi[0][0][_r0 + _rr][_b]; \
                        Out_asum[(long)part * P + start + _rl] = _tot; \
                    } \
                } \
            } \
        } \
        if ((ROFF) + 32 < len) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

#define EXL3_DEFINE_MOE_PRE_I8U8_FAST(KNAME, NHB, TILE_N, FUSED_SILU, ROWS_PER_BLK, U8_BLK_MACRO) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const char*   restrict A_i8, \
    global const float*  restrict A_sx, \
    global const float*  restrict A_asum, \
    global const uint*   restrict W_pack, \
    global const half*   restrict Svh, \
    global const int*    restrict Perm, \
    global const int*    restrict Tiles, \
    global const int*    restrict NTiles, \
    global const ushort* restrict Gate_bf16, \
    global const half*   restrict Suh_d, \
    global ushort*       restrict Out, \
    global float*        restrict Out_asum, \
    const int P, const int N, const int K, const int E \
) { \
    local float slm_epi[NHB][8][32][16] __attribute__((aligned(64))); \
    local float slm_sx[128] __attribute__((aligned(64))); \
    local float slm_asum[128] __attribute__((aligned(64))); \
    const int NS    = N / (TILE_N); \
    const int wg    = (int)get_group_id(0); \
    const int tile  = wg / NS; \
    if (tile >= NTiles[0]) return; \
    const int part  = wg - tile * NS; \
    const int wg_n0 = part * (TILE_N); \
    const int sg    = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int hb    = sg >> 3; \
    const int n_sg  = sg & 7; \
    const int hb_n0 = wg_n0 + (hb << 7); \
    const int n0    = wg_n0 + sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    if (len <= 0) return; \
    if (e < 0 || e >= E) { \
        for (int _r = 0; _r < len; ++_r) { \
            const long _dr = (!(FUSED_SILU) && Perm != 0) ? (long)Perm[start + _r] : (long)(start + _r); \
            Out[_dr * N + col] = (ushort)0; \
            if ((FUSED_SILU) == 1 && sg == 0 && lane == 0) Out_asum[(long)part * P + start + _r] = 0.0f; \
        } \
        return; \
    } \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    global const uint* W_e   = W_pack + (long)e * total_rows * N; \
    global const half* Svh_e = Svh    + (long)e * N; \
    intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 0)); \
    if ((ROWS_PER_BLK) > 8)  intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 8)); \
    if ((ROWS_PER_BLK) > 16) intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 16)); \
    if (sg < 8 && ((sg & 3) * 32) < len) \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((sg >> 2) * 32, start + (sg & 3) * 32)); \
    int8 c0_a = (int8)(0), c1_a = (int8)(0), c2_a = (int8)(0), c3_a = (int8)(0); \
    int8 c4_a = (int8)(0), c5_a = (int8)(0), c6_a = (int8)(0), c7_a = (int8)(0); \
    int8 c8_a = (int8)(0), c9_a = (int8)(0), c10_a = (int8)(0), c11_a = (int8)(0); \
    int8 c12_a = (int8)(0), c13_a = (int8)(0), c14_a = (int8)(0), c15_a = (int8)(0); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            const int _ny = (blk + 1) * (ROWS_PER_BLK); \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny)); \
            if ((ROWS_PER_BLK) > 8)  intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny + 8)); \
            if ((ROWS_PER_BLK) > 16) intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny + 16)); \
            if (sg < 8 && ((sg & 3) * 32) < len) \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((blk + 1) * 64 + (sg >> 2) * 32, start + (sg & 3) * 32)); \
        } \
        U8_BLK_MACRO(W_e, total_rows, EXL3_I8U8_STEP_K64); \
    } \
    if (sg < 8) { \
        const int _r = sg * 16 + lane; \
        const bool _ok = (_r < len); \
        slm_sx[_r]   = _ok ? (A_sx[start + _r]   * (EXL3_A_U8_F32 * EXL3_INV_SQRT128)) : 0.0f; \
        slm_asum[_r] = _ok ? (A_asum[start + _r] * (EXL3_B_U8_F32 * EXL3_INV_SQRT128)) : 0.0f; \
    } \
    const int8 h16_unit = exl3_build_h16_bf16_unit(lane); \
    const ushort8 svr = intel_sub_group_block_read_us8((global const ushort*)(Svh_e + hb_n0)); \
    float sv0 = (float)as_half(svr.s0); \
    float sv1 = (float)as_half(svr.s1); \
    float sv2 = (float)as_half(svr.s2); \
    float sv3 = (float)as_half(svr.s3); \
    float sv4 = (float)as_half(svr.s4); \
    float sv5 = (float)as_half(svr.s5); \
    float sv6 = (float)as_half(svr.s6); \
    float sv7 = (float)as_half(svr.s7); \
    if (FUSED_SILU) { \
        const ushort8 sdr = intel_sub_group_block_read_us8((global const ushort*)(Suh_d + (long)e * N + hb_n0)); \
        sv0 *= (float)as_half(sdr.s0); \
        sv1 *= (float)as_half(sdr.s1); \
        sv2 *= (float)as_half(sdr.s2); \
        sv3 *= (float)as_half(sdr.s3); \
        sv4 *= (float)as_half(sdr.s4); \
        sv5 *= (float)as_half(sdr.s5); \
        sv6 *= (float)as_half(sdr.s6); \
        sv7 *= (float)as_half(sdr.s7); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    EXL3_I8U8_H128_STORE32(c0_a,  c1_a,  c2_a,  c3_a,   0, slm_epi[hb], NHB, FUSED_SILU); \
    EXL3_I8U8_H128_STORE32(c4_a,  c5_a,  c6_a,  c7_a,  32, slm_epi[hb], NHB, FUSED_SILU); \
    EXL3_I8U8_H128_STORE32(c8_a,  c9_a,  c10_a, c11_a, 64, slm_epi[hb], NHB, FUSED_SILU); \
    EXL3_I8U8_H128_STORE32(c12_a, c13_a, c14_a, c15_a, 96, slm_epi[hb], NHB, FUSED_SILU); \
}

// 6 x 128M x 256N Zero-Bias i8 x u8 Gate/Down-proj Kernels (b4..b10, 367 TOPS INT8 DPAS, 0 B spill)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_b4,  2, 256, 0,  8, EXL3_U8_BLK_b4)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_b5,  2, 256, 0, 10, EXL3_U8_BLK_b5)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_b6,  2, 256, 0, 12, EXL3_U8_BLK_b6)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_b7,  2, 256, 0, 14, EXL3_U8_BLK_b7)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_b8,  2, 256, 0, 16, EXL3_U8_BLK_b8)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_b10, 2, 256, 0, 20, EXL3_U8_BLK_b10)

// 6 x 128M x 256N Zero-Bias i8 x u8 Fused Up+SiLU+Suh_d+FWHT128 -> FP16 a_down Kernels (b4..b10, 0 B spill)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_silu_b4,  2, 256, 1,  8, EXL3_U8_BLK_b4)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_silu_b5,  2, 256, 1, 10, EXL3_U8_BLK_b5)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_silu_b6,  2, 256, 1, 12, EXL3_U8_BLK_b6)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_silu_b7,  2, 256, 1, 14, EXL3_U8_BLK_b7)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_silu_b8,  2, 256, 1, 16, EXL3_U8_BLK_b8)
EXL3_DEFINE_MOE_PRE_I8U8_FAST(exl3_mul1_moe_pre_i8u8_t256_silu_b10, 2, 256, 1, 20, EXL3_U8_BLK_b10)

// 128M x 512N Zero-Bias i8 x u8 Pure Gate/Down-proj (Local=512, 32 SGs, 65 KiB SLM, BF16 DPAS H_16 epilogue, 0 B spill!)
//   - Covers 512 cols & 128 rows in 1 WG: reads A_i8 2x less than t256!
//   - slm_sx/slm_asum loaded once (0 jmpi branches) + BF16 XMX DPAS H_16 keeps kernel tiny & L1 I-cache resident.
#define EXL3_I8U8_T512_STORE32(A0, A1, A2, A3, ROFF) { \
    if ((ROFF) < len) { \
        { \
            const float8 _f0 = fma(convert_float8(A0), vload8(0, slm_sx + (ROFF) + 0), vload8(0, slm_asum + (ROFF) + 0)); \
            const float8 _w0 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f0), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&slm_epi[hb][n_sg][ 0][0], as_uint8(_w0)); \
        } \
        if ((ROFF) + 8 < len) { \
            const float8 _f1 = fma(convert_float8(A1), vload8(0, slm_sx + (ROFF) + 8), vload8(0, slm_asum + (ROFF) + 8)); \
            const float8 _w1 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f1), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&slm_epi[hb][n_sg][ 8][0], as_uint8(_w1)); \
        } \
        if ((ROFF) + 16 < len) { \
            const float8 _f2 = fma(convert_float8(A2), vload8(0, slm_sx + (ROFF) + 16), vload8(0, slm_asum + (ROFF) + 16)); \
            const float8 _w2 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f2), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&slm_epi[hb][n_sg][16][0], as_uint8(_w2)); \
        } \
        if ((ROFF) + 24 < len) { \
            const float8 _f3 = fma(convert_float8(A3), vload8(0, slm_sx + (ROFF) + 24), vload8(0, slm_asum + (ROFF) + 24)); \
            const float8 _w3 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f3), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&slm_epi[hb][n_sg][24][0], as_uint8(_w3)); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int _r0 = n_sg * 4; \
        if ((ROFF) + _r0 < len) { \
            const float4 _s0 = as_float4(intel_sub_group_block_read4((local const uint*)&slm_epi[hb][0][_r0][0])); \
            const float4 _s1 = as_float4(intel_sub_group_block_read4((local const uint*)&slm_epi[hb][1][_r0][0])); \
            const float4 _s2 = as_float4(intel_sub_group_block_read4((local const uint*)&slm_epi[hb][2][_r0][0])); \
            const float4 _s3 = as_float4(intel_sub_group_block_read4((local const uint*)&slm_epi[hb][3][_r0][0])); \
            const float4 _s4 = as_float4(intel_sub_group_block_read4((local const uint*)&slm_epi[hb][4][_r0][0])); \
            const float4 _s5 = as_float4(intel_sub_group_block_read4((local const uint*)&slm_epi[hb][5][_r0][0])); \
            const float4 _s6 = as_float4(intel_sub_group_block_read4((local const uint*)&slm_epi[hb][6][_r0][0])); \
            const float4 _s7 = as_float4(intel_sub_group_block_read4((local const uint*)&slm_epi[hb][7][_r0][0])); \
            const float4 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
            const float4 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
            const float4 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
            const float4 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
            const float4 _y0 = (_b0 + _b4) * sv0, _y1 = (_b1 + _b5) * sv1, _y2 = (_b2 + _b6) * sv2, _y3 = (_b3 + _b7) * sv3; \
            const float4 _y4 = (_b0 - _b4) * sv4, _y5 = (_b1 - _b5) * sv5, _y6 = (_b2 - _b6) * sv6, _y7 = (_b3 - _b7) * sv7; \
            _Pragma("unroll") \
            for (int _rr = 0; _rr < 4; ++_rr) { \
                const int _rl = (ROFF) + _r0 + _rr; \
                if (_rl < len) { \
                    const ushort8 _ob = (ushort8)( \
                        intel_convert_bfloat16_as_ushort(_y0[_rr]), intel_convert_bfloat16_as_ushort(_y1[_rr]), \
                        intel_convert_bfloat16_as_ushort(_y2[_rr]), intel_convert_bfloat16_as_ushort(_y3[_rr]), \
                        intel_convert_bfloat16_as_ushort(_y4[_rr]), intel_convert_bfloat16_as_ushort(_y5[_rr]), \
                        intel_convert_bfloat16_as_ushort(_y6[_rr]), intel_convert_bfloat16_as_ushort(_y7[_rr])); \
                    const long _dr = (Perm != 0) ? (long)Perm[start + _rl] : (long)(start + _rl); \
                    intel_sub_group_block_write_us8(Out + _dr * N + hb_n0, _ob); \
                } \
            } \
        } \
        if ((ROFF) + 32 < len) barrier(CLK_LOCAL_MEM_FENCE); \
    } \
}

#define EXL3_DEFINE_MOE_PRE_I8U8_T512(KNAME, ROWS_PER_BLK, U8_BLK_MACRO) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const char*   restrict A_i8, \
    global const float*  restrict A_sx, \
    global const float*  restrict A_asum, \
    global const uint*   restrict W_pack, \
    global const half*   restrict Svh, \
    global const int*    restrict Perm, \
    global const int*    restrict Tiles, \
    global const int*    restrict NTiles, \
    global ushort*       restrict Out, \
    const int P, const int N, const int K, const int E \
) { \
    local float slm_epi[4][8][32][16] __attribute__((aligned(64))); \
    local float slm_sx[128] __attribute__((aligned(64))); \
    local float slm_asum[128] __attribute__((aligned(64))); \
    const int NS    = N / 512; \
    const int wg    = (int)get_group_id(0); \
    const int tile  = wg / NS; \
    if (tile >= NTiles[0]) return; \
    const int part  = wg - tile * NS; \
    const int wg_n0 = part * 512; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    if (len <= 0) return; \
    const int sg    = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int hb    = sg >> 3; \
    const int n_sg  = sg & 7; \
    const int hb_n0 = wg_n0 + (hb << 7); \
    const int n0    = wg_n0 + sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    if (e < 0 || e >= E) { \
        for (int _r = 0; _r < len; ++_r) { \
            const long _dr = (Perm != 0) ? (long)Perm[start + _r] : (long)(start + _r); \
            Out[_dr * N + col] = (ushort)0; \
        } \
        return; \
    } \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    global const uint* W_e   = W_pack + (long)e * total_rows * N; \
    global const half* Svh_e = Svh    + (long)e * N; \
    intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 0)); \
    if ((ROWS_PER_BLK) > 8)  intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 8)); \
    if ((ROWS_PER_BLK) > 16) intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 16)); \
    if (sg < 8 && ((sg & 3) * 32) < len) \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((sg >> 2) * 32, start + (sg & 3) * 32)); \
    int8 c0_a = (int8)(0), c1_a = (int8)(0), c2_a = (int8)(0), c3_a = (int8)(0); \
    int8 c4_a = (int8)(0), c5_a = (int8)(0), c6_a = (int8)(0), c7_a = (int8)(0); \
    int8 c8_a = (int8)(0), c9_a = (int8)(0), c10_a = (int8)(0), c11_a = (int8)(0); \
    int8 c12_a = (int8)(0), c13_a = (int8)(0), c14_a = (int8)(0), c15_a = (int8)(0); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            const int _ny = (blk + 1) * (ROWS_PER_BLK); \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny)); \
            if ((ROWS_PER_BLK) > 8)  intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny + 8)); \
            if ((ROWS_PER_BLK) > 16) intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny + 16)); \
            if (sg < 8 && ((sg & 3) * 32) < len) \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((blk + 1) * 64 + (sg >> 2) * 32, start + (sg & 3) * 32)); \
        } \
        U8_BLK_MACRO(W_e, total_rows, EXL3_I8U8_STEP_K64); \
    } \
    if (sg < 8) { \
        const int _r = sg * 16 + lane; \
        const bool _ok = (_r < len); \
        slm_sx[_r]   = _ok ? (A_sx[start + _r]   * (EXL3_A_U8_F32 * EXL3_INV_SQRT128)) : 0.0f; \
        slm_asum[_r] = _ok ? (A_asum[start + _r] * (EXL3_B_U8_F32 * EXL3_INV_SQRT128)) : 0.0f; \
    } \
    const int8 h16_unit = exl3_build_h16_bf16_unit(lane); \
    const ushort8 svr = intel_sub_group_block_read_us8((global const ushort*)(Svh_e + hb_n0)); \
    const float sv0 = (float)as_half(svr.s0), sv1 = (float)as_half(svr.s1); \
    const float sv2 = (float)as_half(svr.s2), sv3 = (float)as_half(svr.s3); \
    const float sv4 = (float)as_half(svr.s4), sv5 = (float)as_half(svr.s5); \
    const float sv6 = (float)as_half(svr.s6), sv7 = (float)as_half(svr.s7); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    EXL3_I8U8_T512_STORE32(c0_a,  c1_a,  c2_a,  c3_a,   0); \
    EXL3_I8U8_T512_STORE32(c4_a,  c5_a,  c6_a,  c7_a,  32); \
    EXL3_I8U8_T512_STORE32(c8_a,  c9_a,  c10_a, c11_a, 64); \
    EXL3_I8U8_T512_STORE32(c12_a, c13_a, c14_a, c15_a, 96); \
}

// DG2/Xe1: these six kernels request 66560 B of SLM (> 64 KiB per-workgroup
// limit on the A770 family), so they are excluded from the acm_g10 build.
#if !defined(XE_TARGET_DG2)
EXL3_DEFINE_MOE_PRE_I8U8_T512(exl3_mul1_moe_pre_i8u8_t512_b4,   8, EXL3_U8_BLK_b4)
EXL3_DEFINE_MOE_PRE_I8U8_T512(exl3_mul1_moe_pre_i8u8_t512_b5,  10, EXL3_U8_BLK_b5)
EXL3_DEFINE_MOE_PRE_I8U8_T512(exl3_mul1_moe_pre_i8u8_t512_b6,  12, EXL3_U8_BLK_b6)
EXL3_DEFINE_MOE_PRE_I8U8_T512(exl3_mul1_moe_pre_i8u8_t512_b7,  14, EXL3_U8_BLK_b7)
EXL3_DEFINE_MOE_PRE_I8U8_T512(exl3_mul1_moe_pre_i8u8_t512_b8,  16, EXL3_U8_BLK_b8)
EXL3_DEFINE_MOE_PRE_I8U8_T512(exl3_mul1_moe_pre_i8u8_t512_b10, 20, EXL3_U8_BLK_b10)
#endif // !XE_TARGET_DG2 (t512: 66560 B SLM)

// Unified 128M x (NHB*128)N Zero-Bias i8 x u8 Fused Up+SiLU+Suh_d+FWHT128 -> exact per-row INT8 a_down
//   - NHB=2 (I=256 TP=2, Local=256) and NHB=4 (I=512 TP=1, Local=512): 0 B spill!
//   - BF16 DPAS H_16 epilogue + slm_sx/slm_asum + native_recip SiLU + STORE32 (10 barriers vs 18, 2x smaller I-cache).
static inline float8 exl3_i8u8_silu_fwht_row(
    global const ushort* gate_row,
    const float8 y_row,
    const int8 h16_unit,
    float* out_mx
) {
    const ushort8 _gr = intel_sub_group_block_read_us8(gate_row);
    float8 _sv;
    { const float _g = intel_convert_as_bfloat16_float(_gr.s0); _sv.s0 = (_g * native_recip(1.0f + native_exp(-_g))) * y_row.s0; }
    { const float _g = intel_convert_as_bfloat16_float(_gr.s1); _sv.s1 = (_g * native_recip(1.0f + native_exp(-_g))) * y_row.s1; }
    { const float _g = intel_convert_as_bfloat16_float(_gr.s2); _sv.s2 = (_g * native_recip(1.0f + native_exp(-_g))) * y_row.s2; }
    { const float _g = intel_convert_as_bfloat16_float(_gr.s3); _sv.s3 = (_g * native_recip(1.0f + native_exp(-_g))) * y_row.s3; }
    { const float _g = intel_convert_as_bfloat16_float(_gr.s4); _sv.s4 = (_g * native_recip(1.0f + native_exp(-_g))) * y_row.s4; }
    { const float _g = intel_convert_as_bfloat16_float(_gr.s5); _sv.s5 = (_g * native_recip(1.0f + native_exp(-_g))) * y_row.s5; }
    { const float _g = intel_convert_as_bfloat16_float(_gr.s6); _sv.s6 = (_g * native_recip(1.0f + native_exp(-_g))) * y_row.s6; }
    { const float _g = intel_convert_as_bfloat16_float(_gr.s7); _sv.s7 = (_g * native_recip(1.0f + native_exp(-_g))) * y_row.s7; }
    const float8 _t = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_sv), h16_unit, (float8)(0.0f));
    const float a0 = _t.s0 + _t.s1, a1 = _t.s0 - _t.s1, a2 = _t.s2 + _t.s3, a3 = _t.s2 - _t.s3;
    const float a4 = _t.s4 + _t.s5, a5 = _t.s4 - _t.s5, a6 = _t.s6 + _t.s7, a7 = _t.s6 - _t.s7;
    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    const float8 _v = (float8)(b0 + b4, b1 + b5, b2 + b6, b3 + b7, b0 - b4, b1 - b5, b2 - b6, b3 - b7);
    const float _mx = fmax(fmax(fmax(fabs(_v.s0), fabs(_v.s1)), fmax(fabs(_v.s2), fabs(_v.s3))),
                           fmax(fmax(fabs(_v.s4), fabs(_v.s5)), fmax(fabs(_v.s6), fabs(_v.s7))));
    *out_mx = sub_group_reduce_max(_mx);
    return _v;
}

static inline void exl3_i8u8_quant_store_row(
    const float8 v,
    const float rmx_raw,
    global uchar* dst,
    const int lane,
    const int hb,
    local float* slm_sum_row,
    local float* slm_sc_slot
) {
    const float _sc = fmax(rmx_raw * (EXL3_INV_SQRT128 / 127.0f), 1e-12f);
    const float _is = (rmx_raw * EXL3_INV_SQRT128 > 1e-12f) ? (127.0f * native_recip(rmx_raw)) : 0.0f;
    const char8 _q8 = convert_char8_sat_rte(clamp(v * _is, -127.0f, 127.0f));
    intel_sub_group_block_write_uc8(dst, as_uchar8(_q8));
    int _qs = ((int)_q8.s0 + (int)_q8.s1) + ((int)_q8.s2 + (int)_q8.s3)
            + ((int)_q8.s4 + (int)_q8.s5) + ((int)_q8.s6 + (int)_q8.s7);
    _qs = sub_group_reduce_add(_qs);
    if (lane == 0) {
        slm_sum_row[hb] = (float)_qs;
        if (hb == 0) *slm_sc_slot = _sc;
    }
}

#define EXL3_I8U8_SILU_ROW_STORE16(A0, A1, ROFF, NHB) { \
    if ((ROFF) < len) { \
        { \
            const float8 _f0 = fma(convert_float8(A0), vload8(0, slm_sx + (ROFF) + 0), vload8(0, slm_asum + (ROFF) + 0)); \
            const float8 _w0 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f0), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&slm_epi[hb][n_sg][0][0], as_uint8(_w0)); \
        } \
        if ((ROFF) + 8 < len) { \
            const float8 _f1 = fma(convert_float8(A1), vload8(0, slm_sx + (ROFF) + 8), vload8(0, slm_asum + (ROFF) + 8)); \
            const float8 _w1 = intel_sub_group_bf16_bf16_matrix_mad_k16(exl3_f32x8_to_bf16_s8(_f1), h16_unit, (float8)(0.0f)); \
            intel_sub_group_block_write8((local uint*)&slm_epi[hb][n_sg][8][0], as_uint8(_w1)); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int _r0 = n_sg * 2; \
        const int _rl0 = (ROFF) + _r0; \
        const int _rl1 = _rl0 + 1; \
        const bool _ok0 = (_rl0 < len), _ok1 = (_rl1 < len); \
        float8 _v0 = (float8)(0.0f), _v1 = (float8)(0.0f); \
        if (_ok0) { \
            const float2 _s0 = as_float2(intel_sub_group_block_read2((local const uint*)&slm_epi[hb][0][_r0][0])); \
            const float2 _s1 = as_float2(intel_sub_group_block_read2((local const uint*)&slm_epi[hb][1][_r0][0])); \
            const float2 _s2 = as_float2(intel_sub_group_block_read2((local const uint*)&slm_epi[hb][2][_r0][0])); \
            const float2 _s3 = as_float2(intel_sub_group_block_read2((local const uint*)&slm_epi[hb][3][_r0][0])); \
            const float2 _s4 = as_float2(intel_sub_group_block_read2((local const uint*)&slm_epi[hb][4][_r0][0])); \
            const float2 _s5 = as_float2(intel_sub_group_block_read2((local const uint*)&slm_epi[hb][5][_r0][0])); \
            const float2 _s6 = as_float2(intel_sub_group_block_read2((local const uint*)&slm_epi[hb][6][_r0][0])); \
            const float2 _s7 = as_float2(intel_sub_group_block_read2((local const uint*)&slm_epi[hb][7][_r0][0])); \
            const float2 _a0 = _s0 + _s1, _a1 = _s0 - _s1, _a2 = _s2 + _s3, _a3 = _s2 - _s3; \
            const float2 _a4 = _s4 + _s5, _a5 = _s4 - _s5, _a6 = _s6 + _s7, _a7 = _s6 - _s7; \
            const float2 _b0 = _a0 + _a2, _b1 = _a1 + _a3, _b2 = _a0 - _a2, _b3 = _a1 - _a3; \
            const float2 _b4 = _a4 + _a6, _b5 = _a5 + _a7, _b6 = _a4 - _a6, _b7 = _a5 - _a7; \
            const float2 _y0 = (_b0 + _b4) * sv0, _y1 = (_b1 + _b5) * sv1, _y2 = (_b2 + _b6) * sv2, _y3 = (_b3 + _b7) * sv3; \
            const float2 _y4 = (_b0 - _b4) * sv4, _y5 = (_b1 - _b5) * sv5, _y6 = (_b2 - _b6) * sv6, _y7 = (_b3 - _b7) * sv7; \
            float _mx; \
            _v0 = exl3_i8u8_silu_fwht_row(Gate_bf16 + (long)(start + _rl0) * N + hb_n0, \
                    (float8)(_y0.s0, _y1.s0, _y2.s0, _y3.s0, _y4.s0, _y5.s0, _y6.s0, _y7.s0), h16_unit, &_mx); \
            if (lane == 0) slm_max[_rl0][hb] = _mx; \
            if (_ok1) { \
                _v1 = exl3_i8u8_silu_fwht_row(Gate_bf16 + (long)(start + _rl1) * N + hb_n0, \
                        (float8)(_y0.s1, _y1.s1, _y2.s1, _y3.s1, _y4.s1, _y5.s1, _y6.s1, _y7.s1), h16_unit, &_mx); \
                if (lane == 0) slm_max[_rl1][hb] = _mx; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (_ok0) { \
            const float _rmx0 = ((NHB) == 4) \
                ? fmax(fmax(slm_max[_rl0][0], slm_max[_rl0][1]), fmax(slm_max[_rl0][2], slm_max[_rl0][3])) \
                : fmax(slm_max[_rl0][0], slm_max[_rl0][1]); \
            exl3_i8u8_quant_store_row(_v0, _rmx0, ((global uchar*)Out_i8) + (long)(start + _rl0) * N + hb_n0, lane, hb, &slm_sum[_rl0][0], &slm_sc[_rl0]); \
        } \
        if (_ok1) { \
            const float _rmx1 = ((NHB) == 4) \
                ? fmax(fmax(slm_max[_rl1][0], slm_max[_rl1][1]), fmax(slm_max[_rl1][2], slm_max[_rl1][3])) \
                : fmax(slm_max[_rl1][0], slm_max[_rl1][1]); \
            exl3_i8u8_quant_store_row(_v1, _rmx1, ((global uchar*)Out_i8) + (long)(start + _rl1) * N + hb_n0, lane, hb, &slm_sum[_rl1][0], &slm_sc[_rl1]); \
        } \
    } \
}

#define EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(KNAME, NHB, ROWS_PER_BLK, U8_BLK_MACRO) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const char*   restrict A_i8, \
    global const float*  restrict A_sx, \
    global const float*  restrict A_asum, \
    global const uint*   restrict W_pack, \
    global const half*   restrict Svh, \
    global const int*    restrict Tiles, \
    global const int*    restrict NTiles, \
    global const ushort* restrict Gate_bf16, \
    global const half*   restrict Suh_d, \
    global char*         restrict Out_i8, \
    global float*        restrict Out_sx, \
    global float*        restrict Out_asum, \
    const int P, const int N, const int K, const int E \
) { \
    local float slm_epi[NHB][8][16][16] __attribute__((aligned(64))); \
    local float slm_max[128][NHB] __attribute__((aligned(64))); \
    local float slm_sum[128][NHB] __attribute__((aligned(64))); \
    local float slm_sc[128] __attribute__((aligned(64))); \
    local float slm_sx[128] __attribute__((aligned(64))); \
    local float slm_asum[128] __attribute__((aligned(64))); \
    const int tile  = (int)get_group_id(0); \
    if (tile >= NTiles[0]) return; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    if (len <= 0) return; \
    const int sg    = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int hb    = sg >> 3; \
    const int n_sg  = sg & 7; \
    const int hb_n0 = hb << 7; \
    const int n0    = sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    if (e < 0 || e >= E) { \
        for (int _r = 0; _r < len; ++_r) { \
            Out_i8[(long)(start + _r) * N + col] = (char)0; \
            if (sg == 0 && lane == 0) { \
                Out_sx[start + _r] = 1e-12f; \
                Out_asum[start + _r] = 0.0f; \
            } \
        } \
        return; \
    } \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    global const uint* W_e   = W_pack + (long)e * total_rows * N; \
    global const half* Svh_e = Svh    + (long)e * N; \
    intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 0)); \
    if ((ROWS_PER_BLK) > 8)  intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 8)); \
    if ((ROWS_PER_BLK) > 16) intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, 16)); \
    if (sg < 8 && ((sg & 3) * 32) < len) \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((sg >> 2) * 32, start + (sg & 3) * 32)); \
    int8 c0_a = (int8)(0), c1_a = (int8)(0), c2_a = (int8)(0), c3_a = (int8)(0); \
    int8 c4_a = (int8)(0), c5_a = (int8)(0), c6_a = (int8)(0), c7_a = (int8)(0); \
    int8 c8_a = (int8)(0), c9_a = (int8)(0), c10_a = (int8)(0), c11_a = (int8)(0); \
    int8 c12_a = (int8)(0), c13_a = (int8)(0), c14_a = (int8)(0), c15_a = (int8)(0); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            const int _ny = (blk + 1) * (ROWS_PER_BLK); \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny)); \
            if ((ROWS_PER_BLK) > 8)  intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny + 8)); \
            if ((ROWS_PER_BLK) > 16) intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, _ny + 16)); \
            if (sg < 8 && ((sg & 3) * 32) < len) \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((blk + 1) * 64 + (sg >> 2) * 32, start + (sg & 3) * 32)); \
        } \
        U8_BLK_MACRO(W_e, total_rows, EXL3_I8U8_STEP_K64); \
    } \
    if (sg < 8) { \
        const int _r = sg * 16 + lane; \
        const bool _ok = (_r < len); \
        slm_sx[_r]   = _ok ? (A_sx[start + _r]   * (EXL3_A_U8_F32 * EXL3_INV_SQRT128)) : 0.0f; \
        slm_asum[_r] = _ok ? (A_asum[start + _r] * (EXL3_B_U8_F32 * EXL3_INV_SQRT128)) : 0.0f; \
    } \
    const int8 h16_unit = exl3_build_h16_bf16_unit(lane); \
    const ushort8 svr = intel_sub_group_block_read_us8((global const ushort*)(Svh_e + hb_n0)); \
    const ushort8 sdr = intel_sub_group_block_read_us8((global const ushort*)(Suh_d + (long)e * N + hb_n0)); \
    const float sv0 = (float)as_half(svr.s0) * (float)as_half(sdr.s0); \
    const float sv1 = (float)as_half(svr.s1) * (float)as_half(sdr.s1); \
    const float sv2 = (float)as_half(svr.s2) * (float)as_half(sdr.s2); \
    const float sv3 = (float)as_half(svr.s3) * (float)as_half(sdr.s3); \
    const float sv4 = (float)as_half(svr.s4) * (float)as_half(sdr.s4); \
    const float sv5 = (float)as_half(svr.s5) * (float)as_half(sdr.s5); \
    const float sv6 = (float)as_half(svr.s6) * (float)as_half(sdr.s6); \
    const float sv7 = (float)as_half(svr.s7) * (float)as_half(sdr.s7); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    EXL3_I8U8_SILU_ROW_STORE16(c0_a,  c1_a,   0, NHB); \
    EXL3_I8U8_SILU_ROW_STORE16(c2_a,  c3_a,  16, NHB); \
    EXL3_I8U8_SILU_ROW_STORE16(c4_a,  c5_a,  32, NHB); \
    EXL3_I8U8_SILU_ROW_STORE16(c6_a,  c7_a,  48, NHB); \
    EXL3_I8U8_SILU_ROW_STORE16(c8_a,  c9_a,  64, NHB); \
    EXL3_I8U8_SILU_ROW_STORE16(c10_a, c11_a, 80, NHB); \
    EXL3_I8U8_SILU_ROW_STORE16(c12_a, c13_a, 96, NHB); \
    EXL3_I8U8_SILU_ROW_STORE16(c14_a, c15_a, 112, NHB); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (sg < 8) { \
        const int _r = sg * 16 + lane; \
        if (_r < len) { \
            const float _scv = slm_sc[_r]; \
            const float _tot = ((NHB) == 4) \
                ? ((slm_sum[_r][0] + slm_sum[_r][1]) + (slm_sum[_r][2] + slm_sum[_r][3])) \
                : (slm_sum[_r][0] + slm_sum[_r][1]); \
            Out_sx[start + _r] = _scv; \
            Out_asum[start + _r] = _scv * _tot; \
        } \
    } \
}

EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t256_silu_row_b4,  2,  8, EXL3_U8_BLK_b4)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t256_silu_row_b5,  2, 10, EXL3_U8_BLK_b5)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t256_silu_row_b6,  2, 12, EXL3_U8_BLK_b6)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t256_silu_row_b7,  2, 14, EXL3_U8_BLK_b7)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t256_silu_row_b8,  2, 16, EXL3_U8_BLK_b8)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t256_silu_row_b10, 2, 20, EXL3_U8_BLK_b10)

EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t512_silu_row_b4,  4,  8, EXL3_U8_BLK_b4)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t512_silu_row_b5,  4, 10, EXL3_U8_BLK_b5)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t512_silu_row_b6,  4, 12, EXL3_U8_BLK_b6)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t512_silu_row_b7,  4, 14, EXL3_U8_BLK_b7)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t512_silu_row_b8,  4, 16, EXL3_U8_BLK_b8)
EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW(exl3_mul1_moe_pre_i8u8_t512_silu_row_b10, 4, 20, EXL3_U8_BLK_b10)

#undef EXL3_DEFINE_MOE_PRE_I8U8_SILU_ROW
#undef EXL3_I8U8_SILU_ROW_STORE16
#undef EXL3_DEFINE_MOE_PRE_I8U8_T512
#undef EXL3_I8U8_T512_STORE32
#undef EXL3_DEFINE_MOE_PRE_I8U8_FAST
#undef EXL3_I8U8_H128_STORE32
#undef EXL3_U8_BLK_b4
#undef EXL3_U8_BLK_b5
#undef EXL3_U8_BLK_b6
#undef EXL3_U8_BLK_b7
#undef EXL3_U8_BLK_b8
#undef EXL3_U8_BLK_b10
#undef EXL3_I8U8_STEP_K64
#undef EXL3_I8U8_DPAS_32R
#undef EXL3_I8U8_DPAS_X
#endif // !EXL3_DECODE128_ONLY

// --- Small-M (32M tile, 128-GRF, 2x occupancy!) Grouped MoE Exact FP16 Prefill Generator ---
// Tuned for 256-expert MoE prefill (~16..32 rows/expert): 32 GRFs accumulators -> 0 B spill at 128-GRF!
// Grid: (max_tiles * ceil(N/128), 1, 1), Local: (128, 1, 1)
#define EXL3_F16_STEP_PAIR_MOE32(P_IDX, B0_T, B1_T) { \
    const int _koff = blk * 128 + (P_IDX) * 32; \
    const exl3_ushort64 _x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2( \
        (long)(A_f16), K * 2 - 1, P - 1, K * 2 - 1, (int2)(_koff, start)); \
    c0_a = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 0), (B0_T), c0_a); \
    c1_a = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 1), (B0_T), c1_a); \
    c2_a = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 2), (B0_T), c2_a); \
    c3_a = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 3), (B0_T), c3_a); \
    c0_a = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 4), (B1_T), c0_a); \
    c1_a = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 5), (B1_T), c1_a); \
    c2_a = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 6), (B1_T), c2_a); \
    c3_a = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_SHUF8(_x, 7), (B1_T), c3_a); \
}

#define EXL3_DEFINE_MOE_PRE32_F16(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const half* restrict A_f16, \
    global const uint* restrict W_pack, \
    global const half* restrict Svh, \
    global const int*  restrict Perm, \
    global const int*  restrict Tiles, \
    global const int*  restrict NTiles, \
    global ushort*     restrict Out, \
    const int P, const int N, const int K, const int E, const int apply_out_h128 \
) { \
    local float slm_epi[32][8][16]; \
    const int NS   = (N + 127) >> 7; \
    const int wg   = (int)get_group_id(0); \
    const int tile = wg / NS; \
    if (tile >= NTiles[0]) return; \
    const int wg_n0 = (wg - tile * NS) * 128; \
    const int n_sg  = (int)get_sub_group_id(); \
    const int lane  = (int)get_sub_group_local_id(); \
    const int n0    = wg_n0 + n_sg * 16; \
    const int col   = n0 + lane; \
    const int ch    = lane >> 3; \
    const int e     = Tiles[3 * tile + 0]; \
    const int start = Tiles[3 * tile + 1]; \
    const int len   = Tiles[3 * tile + 2]; \
    if (len <= 0) return; \
    if (e < 0 || e >= E) { \
        if (col < N) { \
            for (int _r = 0; _r < len; ++_r) { \
                const long _dr = (Perm != 0) ? (long)Perm[start + _r] : (long)(start + _r); \
                Out[_dr * N + col] = (ushort)0; \
            } \
        } \
        return; \
    } \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    global const uint* W_e   = W_pack + (long)e * total_rows * N; \
    global const half* Svh_e = Svh    + (long)e * N; \
    float8 c0_a = (float8)(0.0f), c1_a = (float8)(0.0f), c2_a = (float8)(0.0f), c3_a = (float8)(0.0f); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = 0; blk < n_blk; ++blk) { \
        if (blk + 1 < n_blk) { \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)W_e, N * 4, total_rows, N * 4, (int2)(n0, (blk + 1) * (ROWS_PER_BLK))); \
            if (n_sg < 4) { \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_f16, K * 2, P, K * 2, (int2)((blk + 1) * 128 + n_sg * 32, start)); \
            } \
        } \
        BLK_MACRO(W_e, total_rows, blk, TILE_FN, EXL3_F16_STEP_PAIR_MOE32); \
    } \
    const float sv = (col < N) ? (float)Svh_e[col] : 0.0f; \
    EXL3_PRE_F16_STORE32(c0_a, c1_a, c2_a, c3_a, 0, len, EXL3_PRE_STORE8_MOE); \
}

// 7 Small-M 32M Grouped MoE Exact FP16 Prefill Kernels (128-GRF, b4..b12)
EXL3_DEFINE_MOE_PRE32_F16(exl3_mul1_moe_pre32_f16_b4,   8, EXL3_BLK_STEP_b4,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE32_F16(exl3_mul1_moe_pre32_f16_b5,  10, EXL3_BLK_STEP_b5,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE32_F16(exl3_mul1_moe_pre32_f16_b6,  12, EXL3_BLK_STEP_b6,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE32_F16(exl3_mul1_moe_pre32_f16_b7,  14, EXL3_BLK_STEP_b7,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE32_F16(exl3_mul1_moe_pre32_f16_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE32_F16(exl3_mul1_moe_pre32_f16_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_exact_from_v4)
EXL3_DEFINE_MOE_PRE32_F16(exl3_mul1_moe_pre32_f16_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_exact)

#undef EXL3_DEFINE_MOE_PRE32_F16
#undef EXL3_F16_STEP_PAIR_MOE32
#undef EXL3_DEFINE_MOE_PRE_F16
#undef EXL3_DEFINE_DENSE_PRE_F16
#undef EXL3_F16_STEP_PAIR_MOE
#undef EXL3_F16_STEP_PAIR_DENSE
#undef EXL3_F16_DPAS_32R
#undef EXL3_PRE_F16_STORE32
#undef EXL3_PRE_STORE8_DENSE_OFF
#undef EXL3_PRE_STORE8_MOE
#undef EXL3_PRE_STORE8_DENSE
#undef EXL3_SHUF8
#undef EXL3_BLK_STEP_b4
#undef EXL3_BLK_STEP_b5
#undef EXL3_BLK_STEP_b6
#undef EXL3_BLK_STEP_b7
#undef EXL3_BLK_STEP_b8
#undef EXL3_BLK_STEP_b10
#undef EXL3_BLK_STEP_b12
#undef EXL3_BLK_STEP_b14
#undef EXL3_BLK_STEP_b16
