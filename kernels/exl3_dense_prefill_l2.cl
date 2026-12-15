// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Native Intel Xe2 (Battlemage bmg_g21 & bmg_g31) EXL3 MUL1 dense prefill, L2-strip dequant-once engine.
//
//   EXL3 algebra (never applied to the weights):  Y = ((X * suh) H128 * T) H128 * diag(svh)
//   The existing per-bitrate prefill kernels (qwen4_exl3.cl) decode the trellis weights again for every
//   128-row M tile (16x redundant decode at M = 2048). This module decodes each N-strip ONCE into an
//   L2-resident VNNI scratch (<= ~12 MiB so it fits the 24 MiB L2 of a B70) and then runs a pure XMX GEMM:
//     1. exl3_dp_strip_{i8,f16}_b{N}  dequant a strip of 128-multiple columns into the DPAS B-operand image.
//     2. exl3_dp_gemm_i8              INT8 W8A8 (per-128-group Sx, int32 -> fp32 rescale per K128) + fused epilogue.
//     3. exl3_dp_gemm_f16             exact FP16 weights, FP32 accumulate + fused epilogue.
//   The fused epilogue applies the Kronecker H128 (H16 lanes x H2 N-tiles x H4 sub-groups via SLM), svh, the
//   analytic INT8 zero-bias term, converts to BF16 and writes straight into the (possibly fused) output row
//   (ldc / col_off), so no staging copy is needed for multi-part linears.
//   All kernels compile with 0 B spill at 256-GRF on bmg_g21 and bmg_g31.
//   The decode helpers below are copied verbatim from qwen4_exl3.cl (each kernel module is compiled on its own).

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
#define EXL3_INV_SQRT128      0.08838834764831845f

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

inline uint exl3_sel_lo(const uint r, const uint rx, const int ch) { return (ch == 0) ? r : rx; }
inline uint exl3_sel_hi(const uint r, const uint rx, const int ch) { return (ch == 0) ? rx : r; }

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

// --- b8 (K=4.0): 2 rows/tile, shifts (12, 8, 4, 0) ---
inline void exl3_b8_build_v4(const uint r0, const uint r1, const int ch, uint* v0, uint* v1, uint* v2, uint* v3) {
    const uint r0x = sub_group_shuffle_xor(r0, 8);
    const uint r1x = sub_group_shuffle_xor(r1, 8);
    const uint w0  = exl3_sel_lo(r0, r0x, ch);
    const uint w1  = exl3_sel_hi(r0, r0x, ch);
    const uint w2  = exl3_sel_lo(r1, r1x, ch);
    const uint w3  = exl3_sel_hi(r1, r1x, ch);
    const uint wp  = intel_sub_group_shuffle_up(w3, w3, 1);
    if (ch == 0) {
        *v0 = (wp << 16) | (w0 >> 16);
        *v1 = (w0 << 16) | (w1 >> 16);
        *v2 = (w1 << 16) | (w2 >> 16);
        *v3 = (w2 << 16) | (w3 >> 16);
    } else {
        *v0 = w0;
        *v1 = w1;
        *v2 = w2;
        *v3 = w3;
    }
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
EXL3_DEF_B16_TILE(exl3_b16_tile_f16_exact, exl3_mul1_pair_f16_exact)
#undef EXL3_DEF_B16_TILE

inline float exl3_fwht16_lane(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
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

// =========================================================================
// PART A: Strip dequant (dequant ONCE per N-strip into an L2-resident VNNI scratch)
//   INT8 strip : Wq[nt][K/32][8][16] dwords  (nt = 16-col tile, lane = column, dword j = k 4j..4j+3, q_s8 = (bsum >> 2) ^ 0x80)
//   FP16 strip : Wq[nt][K/16][8][16] dwords  (lane = column, dword j = half pair k 2j, 2j+1, exact fma(1024 + bsum, C, D))
//   Both are exactly the DPAS B-operand register images of the existing exl3_mul1_dense_pre_* kernels, so
//   the GEMM reads them back with one intel_sub_group_block_read8 per DPAS step.
//   Grid: (ceil(n_cnt / 128), ceil(K / 128 / blk_per_item), 1), Local: (128, 1, 1)  (8 sub-groups = 8 N-tiles)
// =========================================================================

inline int8 exl3_dp_tile_i8_pad8(const uint v0, const uint v1, const uint v2, const uint v3,
                                 const uint sh0, const uint sh1, const uint sh2, const uint sh3) {
    return (int8)(exl3_tile_i8_from_v4(v0, v1, v2, v3, sh0, sh1, sh2, sh3), (int4)(0));
}

#define EXL3_DP_STEP_I8(P_IDX, B0_T, B1_T) \
    intel_sub_group_block_write8((global uint*)(wq + (long)(blk * 4 + (P_IDX)) * 128), \
                                 as_uint8((int8)((B0_T).s0123, (B1_T).s0123)))

#define EXL3_DP_STEP_F16(P_IDX, B0_T, B1_T) { \
    intel_sub_group_block_write8((global uint*)(wq + (long)(blk * 8 + 2 * (P_IDX)) * 128),     as_uint8(B0_T)); \
    intel_sub_group_block_write8((global uint*)(wq + (long)(blk * 8 + 2 * (P_IDX) + 1) * 128), as_uint8(B1_T)); }

// DW_PER_K: dwords per K element per 16-column tile (INT8 = 4, FP16 = 8).
#define EXL3_DP_DEFINE_STRIP(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN, STEP_FN, DW_PER_K) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const uint* restrict W_pack, \
    global uint*       restrict Wq, \
    const int N, const int n_begin, const int n_cnt, const int K, const int blk_per_item \
) { \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int nt   = (int)get_group_id(0) * 8 + sg; \
    if (nt * 16 >= n_cnt) return; \
    const int n0   = n_begin + nt * 16; \
    const int ch   = lane >> 3; \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    const int blk0 = (int)get_group_id(1) * blk_per_item; \
    const int blk1 = min(blk0 + blk_per_item, n_blk); \
    global uint* wq = Wq + (long)nt * K * (DW_PER_K); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = blk0; blk < blk1; ++blk) { \
        BLK_MACRO(W_pack, total_rows, blk, TILE_FN, STEP_FN); \
    } \
}

// INT8 strips (b4, b5, b6, b7, b8, b10)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_i8_b4,   8, EXL3_BLK_STEP_b4,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_i8_b5,  10, EXL3_BLK_STEP_b5,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_i8_b6,  12, EXL3_BLK_STEP_b6,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_i8_b7,  14, EXL3_BLK_STEP_b7,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_i8_b8,  16, EXL3_BLK_STEP_b8,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_i8_b10, 20, EXL3_BLK_STEP_b10, exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)

// Exact FP16 strips (b4..b16)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b4,   8, EXL3_BLK_STEP_b4,  exl3_tile_f16_exact_from_v4, EXL3_DP_STEP_F16, 8)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b5,  10, EXL3_BLK_STEP_b5,  exl3_tile_f16_exact_from_v4, EXL3_DP_STEP_F16, 8)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b6,  12, EXL3_BLK_STEP_b6,  exl3_tile_f16_exact_from_v4, EXL3_DP_STEP_F16, 8)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b7,  14, EXL3_BLK_STEP_b7,  exl3_tile_f16_exact_from_v4, EXL3_DP_STEP_F16, 8)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b8,  16, EXL3_BLK_STEP_b8,  exl3_tile_f16_exact_from_v4, EXL3_DP_STEP_F16, 8)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b10, 20, EXL3_BLK_STEP_b10, exl3_tile_f16_exact_from_v4, EXL3_DP_STEP_F16, 8)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b12, 24, EXL3_BLK_STEP_b12, exl3_b12_tile_f16_exact,      EXL3_DP_STEP_F16, 8)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b14, 28, EXL3_BLK_STEP_b14, exl3_b14_tile_f16_exact,      EXL3_DP_STEP_F16, 8)
EXL3_DP_DEFINE_STRIP(exl3_dp_strip_f16_b16, 32, EXL3_BLK_STEP_b16, exl3_b16_tile_f16_exact,      EXL3_DP_STEP_F16, 8)

// Grouped dequantization over an expert slab (DeepSeek-V4.1 routed experts, one slot holds all parts of one expert):
// item z decodes all N columns of the projection at Slab + Items[z] * slot_bytes + w_off into
// Wq + z * (N / 16) * K * DW_PER_K, the layout EXL3_DP_DEFINE_STRIP writes for one strip with n_begin = 0, n_cnt = N.
//   Grid: (ceil(N / 128), ceil(K / 128 / blk_per_item), n_items), Local: (128, 1, 1)
#define EXL3_DP_DEFINE_STRIP_SLAB(KNAME, ROWS_PER_BLK, BLK_MACRO, TILE_FN, STEP_FN, DW_PER_K) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void KNAME( \
    global const uchar* restrict Slab, \
    global const int*   restrict Items, \
    global uint*        restrict Wq, \
    const ulong slot_bytes, const ulong w_off, const int N, const int K, const int blk_per_item \
) { \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int nt   = (int)get_group_id(0) * 8 + sg; \
    if (nt * 16 >= N) return; \
    const int n0   = nt * 16; \
    const int ch   = lane >> 3; \
    const int n_blk      = K >> 7; \
    const int total_rows = n_blk * (ROWS_PER_BLK); \
    const int blk0 = (int)get_group_id(1) * blk_per_item; \
    const int blk1 = min(blk0 + blk_per_item, n_blk); \
    const int item = (int)get_group_id(2); \
    global const uint* W_pack = (global const uint*)(Slab + (ulong)Items[item] * slot_bytes + w_off); \
    global uint* wq = Wq + ((long)item * (N >> 4) + nt) * K * (DW_PER_K); \
    __attribute__((opencl_unroll_hint(1))) \
    for (int blk = blk0; blk < blk1; ++blk) { \
        BLK_MACRO(W_pack, total_rows, blk, TILE_FN, STEP_FN); \
    } \
}

// INT8 slab strips (b4, b5, b6, b7, b8, b10)
EXL3_DP_DEFINE_STRIP_SLAB(exl3_dp_strip_i8_slab_b4,   8, EXL3_BLK_STEP_b4,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP_SLAB(exl3_dp_strip_i8_slab_b5,  10, EXL3_BLK_STEP_b5,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP_SLAB(exl3_dp_strip_i8_slab_b6,  12, EXL3_BLK_STEP_b6,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP_SLAB(exl3_dp_strip_i8_slab_b7,  14, EXL3_BLK_STEP_b7,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP_SLAB(exl3_dp_strip_i8_slab_b8,  16, EXL3_BLK_STEP_b8,  exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)
EXL3_DP_DEFINE_STRIP_SLAB(exl3_dp_strip_i8_slab_b10, 20, EXL3_BLK_STEP_b10, exl3_dp_tile_i8_pad8, EXL3_DP_STEP_I8, 4)

#undef EXL3_DP_DEFINE_STRIP_SLAB
#undef EXL3_DP_DEFINE_STRIP

// =========================================================================
// PART B: Strip GEMMs with fused Kronecker H128 + svh + analytic zero-bias epilogue (BF16 out, ldc / col_off aware)
//   WG = EXL3_DP_SG_M x EXL3_DP_SG_N sub-groups, SG tile = 32 rows x 32 cols (2 N-tiles of 16).
//   Y[m, col_off + n_begin + n] = svh[n_begin + n] * H128( sum_k Ahat[m, k] * What[k, n] )   (H128 over each aligned 128 cols)
//   The INT8 path adds the n-independent c_off term analytically: after H128 only n_local == 0 receives sqrt(128) * bias * Xhat_sum[m].
// =========================================================================

// WG tile 256M x 128N (32 sub-groups = 512 threads): lowest L2 -> L1 traffic of the layouts measured on a B70 (see report 19).
#ifndef EXL3_DP_SG_M
#define EXL3_DP_SG_M 8
#endif
#ifndef EXL3_DP_SG_N
#define EXL3_DP_SG_N 4
#endif
#ifndef EXL3_DP_PANEL_N
#define EXL3_DP_PANEL_N 8
#endif
#ifndef EXL3_DP_PF_DIST
#define EXL3_DP_PF_DIST 1
#endif
#ifndef EXL3_DP_NO_PREFETCH
#define EXL3_DP_PREFETCH 1
#endif
#define EXL3_DP_NSG   (EXL3_DP_SG_M * EXL3_DP_SG_N)
#define EXL3_DP_WG_TM (32 * EXL3_DP_SG_M)
#define EXL3_DP_WG_TN (32 * EXL3_DP_SG_N)
#define EXL3_DP_SQRT128 11.313708498984761f

inline float exl3_dp_h4(const float v0, const float v1, const float v2, const float v3, const int s) {
    const float a0 = v0 + ((s & 1) ? -v1 : v1);
    const float a1 = v2 + ((s & 1) ? -v3 : v3);
    return a0 + ((s & 2) ? -a1 : a1);
}

// L2 panel swizzle: PANEL_N WG columns share the same M sweep so one panel of W stays L2-resident.
#define EXL3_DP_WG_SWIZZLE(WG_X, WG_Y) \
    const int _gx_tot = (int)get_num_groups(0); \
    const int _gy_tot = (int)get_num_groups(1); \
    const int _lin    = (int)get_group_id(1) * _gx_tot + (int)get_group_id(0); \
    const int _wpp    = EXL3_DP_PANEL_N * _gy_tot; \
    const int _pid    = _lin / _wpp; \
    const int _rem    = _lin - _pid * _wpp; \
    const int _fnx    = _pid * EXL3_DP_PANEL_N; \
    const int _pnw    = min(EXL3_DP_PANEL_N, _gx_tot - _fnx); \
    const int WG_Y    = _rem / _pnw; \
    const int WG_X    = _fnx + (_rem - WG_Y * _pnw);

#define EXL3_DP_AROW(XB, RB) as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
    8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))
#define EXL3_DP_LDB(WT, KB) as_int8(intel_sub_group_block_read8((WT) + (long)(KB) * 128))

// Row block store: one 2D block write (8 rows x 16 cols BF16) or a bounds-checked scalar tail.
#define EXL3_DP_STORE8(COLX, ROW0, OB) { \
    if ((ROW0) + 8 <= M) { \
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Out, ldc * 2, M, ldc * 2, (int2)((COLX), (ROW0)), (OB)); \
    } else { \
        _Pragma("unroll") \
        for (int _rr = 0; _rr < 8; ++_rr) if ((ROW0) + _rr < M) Out[(long)((ROW0) + _rr) * ldc + (COLX) + lane] = (OB)[_rr]; \
    } \
}

// Epilogue for one 8-row block: FA / FB are the float8 accumulators of this SG's N-tile 0 / 1.
//   H128 = H4 (across 4 sub-groups, via SLM) x H2 (the two N-tiles of this SG) x H16 (lanes).
//   KSH = scale applied after the H128 butterfly (includes 1/sqrt(128)), KSN = scale when apply_out_h128 == 0.
//   BIAS_ON adds the INT8 zero-bias term sqrt(128) * c_off * 4C * Xhat_sum[m] at n_local == 0 (or to every column when no H128).
#define EXL3_DP_EPI_RB(FA, FB, ROW0, BIAS_ON, KSH, KSN) { \
    const int _r0 = (ROW0); \
    if (apply_out_h128 != 0) { \
        const float8 _t0 = (FA) + (FB); \
        const float8 _t1 = (FA) - (FB); \
        _Pragma("unroll") \
        for (int _e = 0; _e < 8; ++_e) { \
            slm_epi[sg][0][_e][lane] = exl3_fwht16_lane(_t0[_e], lane); \
            slm_epi[sg][1][_e][lane] = exl3_fwht16_lane(_t1[_e], lane); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (live_n && _r0 < M) { \
            const int _g0 = sgm * EXL3_DP_SG_N + (sgn & ~3); \
            const int _sp = sgn & 3; \
            float8 _xh = (float8)(0.0f); \
            if (BIAS_ON) _xh = exl3_load_sx8(Xhat_sum, _r0, M); \
            ushort _ob0[8], _ob1[8]; \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) { \
                float _v0 = exl3_dp_h4(slm_epi[_g0][0][_e][lane], slm_epi[_g0 + 1][0][_e][lane], \
                                       slm_epi[_g0 + 2][0][_e][lane], slm_epi[_g0 + 3][0][_e][lane], _sp) * (KSH); \
                const float _v1 = exl3_dp_h4(slm_epi[_g0][1][_e][lane], slm_epi[_g0 + 1][1][_e][lane], \
                                             slm_epi[_g0 + 2][1][_e][lane], slm_epi[_g0 + 3][1][_e][lane], _sp) * (KSH); \
                if ((BIAS_ON) && _sp == 0 && lane == 0) _v0 += EXL3_DP_SQRT128 * EXL3_I8_ZERO_BIAS_F32 * _xh[_e]; \
                _ob0[_e] = intel_convert_bfloat16_as_ushort(_v0 * sv0); \
                _ob1[_e] = intel_convert_bfloat16_as_ushort(_v1 * sv1); \
            } \
            EXL3_DP_STORE8(colx0, _r0, _ob0); \
            EXL3_DP_STORE8(colx1, _r0, _ob1); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } else if (live_n && _r0 < M) { \
        float8 _xh = (float8)(0.0f); \
        if (BIAS_ON) _xh = exl3_load_sx8(Xhat_sum, _r0, M); \
        ushort _ob0[8], _ob1[8]; \
        _Pragma("unroll") \
        for (int _e = 0; _e < 8; ++_e) { \
            const float _b = (BIAS_ON) ? EXL3_I8_ZERO_BIAS_F32 * _xh[_e] : 0.0f; \
            _ob0[_e] = intel_convert_bfloat16_as_ushort(fma((FA)[_e], (KSN), _b) * sv0); \
            _ob1[_e] = intel_convert_bfloat16_as_ushort(fma((FB)[_e], (KSN), _b) * sv1); \
        } \
        EXL3_DP_STORE8(colx0, _r0, _ob0); \
        EXL3_DP_STORE8(colx1, _r0, _ob1); \
    } \
}

// ---- B.1 INT8 W8A8 g128 strip GEMM (per-128-group int32 -> fp32 rescale) ----
//   A_i8 [M, K] int8 (H128-rotated, per-128-group quantized), Sx [K/128, M], Xhat_sum [M]
//   Grid: (ceil(n_cnt / WG_TN), ceil(M / WG_TM), 1), Local: (16 * NSG, 1, 1). K % 128 == 0, n_cnt % 128 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * EXL3_DP_NSG, 1, 1)))
kernel void exl3_dp_gemm_i8(
    global const char*  restrict A_i8,
    global const float* restrict Sx,
    global const float* restrict Xhat_sum,
    global const uint*  restrict Wq,
    global const half*  restrict Svh,
    global ushort*      restrict Out,
    const int M, const int n_cnt, const int K,
    const int n_begin, const int ldc, const int col_off, const int apply_out_h128
) {
    local float slm_epi[EXL3_DP_NSG][2][8][16];
    EXL3_DP_WG_SWIZZLE(wg_x, wg_y)
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int sgm    = sg / EXL3_DP_SG_N;
    const int sgn    = sg - sgm * EXL3_DP_SG_N;
    const int rm0    = wg_y * EXL3_DP_WG_TM + sgm * 32;
    const int nt_tot = n_cnt >> 4;
    const int nt0    = wg_x * (EXL3_DP_WG_TN >> 4) + sgn * 2;
    const bool live_n = nt0 < nt_tot;
    const int ntc    = live_n ? nt0 : 0;
    const int kb_tot = K >> 5;
    global const uint* wt0 = Wq + (long)ntc * kb_tot * 128;
    global const uint* wt1 = wt0 + (long)kb_tot * 128;

    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;
    const int n_grp = K >> 7;
    const bool sx_full = (rm0 + 32 <= M);

    for (int g = 0; g < n_grp; ++g) {
        const int kb = g * 4;
        int8 c0 = (int8)(0), c1 = c0, c2 = c0, c3 = c0, d0 = c0, d1 = c0, d2 = c0, d3 = c0;
#ifdef EXL3_DP_PREFETCH
        if (g + EXL3_DP_PF_DIST < n_grp) {
            const int kp = kb + 4 * EXL3_DP_PF_DIST;
            if (sgn == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)(kp * 16,       rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, M, K, (int2)((kp + 2) * 16, rm0));
            }
            if (sgm == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, (kp + 2) * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, (kp + 2) * 8));
            }
        }
#endif
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const exl3_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, M - 1, K - 1, (int2)((kb + 2 * h) * 16, rm0));
            const int8 b00 = EXL3_DP_LDB(wt0, kb + 2 * h),     b01 = EXL3_DP_LDB(wt1, kb + 2 * h);
            const int8 b10 = EXL3_DP_LDB(wt0, kb + 2 * h + 1), b11 = EXL3_DP_LDB(wt1, kb + 2 * h + 1);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 0), b00, c0); d0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 0), b01, d0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 1), b00, c1); d1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 1), b01, d1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 2), b00, c2); d2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 2), b01, d2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 3), b00, c3); d3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 3), b01, d3);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 4), b10, c0); d0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 4), b11, d0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 5), b10, c1); d1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 5), b11, d1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 6), b10, c2); d2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 6), b11, d2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 7), b10, c3); d3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 7), b11, d3);
        }
        global const float* sxg = Sx + (long)g * M + rm0;
        float8 s0, s1, s2, s3;
        if (sx_full) {
            s0 = vload8(0, sxg);      s1 = vload8(0, sxg + 8);
            s2 = vload8(0, sxg + 16); s3 = vload8(0, sxg + 24);
        } else {
            s0 = exl3_load_sx8(sxg, 0,  M - rm0); s1 = exl3_load_sx8(sxg, 8,  M - rm0);
            s2 = exl3_load_sx8(sxg, 16, M - rm0); s3 = exl3_load_sx8(sxg, 24, M - rm0);
        }
        f0 = fma(convert_float8(c0), s0, f0); f1 = fma(convert_float8(c1), s1, f1);
        f2 = fma(convert_float8(c2), s2, f2); f3 = fma(convert_float8(c3), s3, f3);
        f4 = fma(convert_float8(d0), s0, f4); f5 = fma(convert_float8(d1), s1, f5);
        f6 = fma(convert_float8(d2), s2, f6); f7 = fma(convert_float8(d3), s3, f7);
    }

    const int colx0 = col_off + n_begin + nt0 * 16;
    const int colx1 = colx0 + 16;
    const float sv0 = live_n ? (float)Svh[n_begin + nt0 * 16 + lane]       : 0.0f;
    const float sv1 = live_n ? (float)Svh[n_begin + nt0 * 16 + 16 + lane]  : 0.0f;
    EXL3_DP_EPI_RB(f0, f4, rm0 +  0, 1, EXL3_C_MUL1_4X_F32 * EXL3_INV_SQRT128, EXL3_C_MUL1_4X_F32);
    EXL3_DP_EPI_RB(f1, f5, rm0 +  8, 1, EXL3_C_MUL1_4X_F32 * EXL3_INV_SQRT128, EXL3_C_MUL1_4X_F32);
    EXL3_DP_EPI_RB(f2, f6, rm0 + 16, 1, EXL3_C_MUL1_4X_F32 * EXL3_INV_SQRT128, EXL3_C_MUL1_4X_F32);
    EXL3_DP_EPI_RB(f3, f7, rm0 + 24, 1, EXL3_C_MUL1_4X_F32 * EXL3_INV_SQRT128, EXL3_C_MUL1_4X_F32);
}

// ---- B.1g Grouped INT8 strip GEMM over dequantized routed experts (DeepSeek-V4.1) ----
//   Row tile u = (item RT[4u], slot RT[4u+1], first row RT[4u+2], rows RT[4u+3] in 1..WG_TM) multiplies rows
//   [r0, r0 + rows) of A_i8 [P, K] (Sx [K/128, P], Xhat_sum [P]) by all N columns of item's weights at
//   Wq + item * (N / 16) * K * 4 (exl3_dp_strip_i8_slab_b*), with svh from Slab + slot * slot_bytes + svh_off, and writes
//   the same rows of Out [P, N]. Every row gets the arithmetic of exl3_dp_gemm_i8 (same K loop and epilogue; rows are
//   independent, so the rows of other tiles that the 32-row sub-group reads are computed but never stored).
//   Grid: (ceil(N / WG_TN), n_row_tiles, 1), Local: (16 * NSG, 1, 1). K % 128 == 0, N % 128 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * EXL3_DP_NSG, 1, 1)))
kernel void exl3_dp_gemm_i8_grp(
    global const char*  restrict A_i8,
    global const float* restrict Sx,
    global const float* restrict Xhat_sum,
    global const uint*  restrict Wq_all,
    global const uchar* restrict Slab,
    global const int*   restrict RT,
    global ushort*      restrict Out,
    const ulong slot_bytes, const ulong svh_off,
    const int P, const int N, const int K, const int apply_out_h128
) {
    local float slm_epi[EXL3_DP_NSG][2][8][16];
    const int wg_x   = (int)get_group_id(0);
    const int u      = (int)get_group_id(1);
    const int item   = RT[4 * u + 0];
    global const half* Svh = (global const half*)(Slab + (ulong)RT[4 * u + 1] * slot_bytes + svh_off);
    const int r0     = RT[4 * u + 2];
    const int M      = r0 + RT[4 * u + 3];   // store limit: rows of this tile only
    const int ldc    = N;
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int sgm    = sg / EXL3_DP_SG_N;
    const int sgn    = sg - sgm * EXL3_DP_SG_N;
    const int rm0    = r0 + sgm * 32;
    const int nt_tot = N >> 4;
    const int nt0    = wg_x * (EXL3_DP_WG_TN >> 4) + sgn * 2;
    const bool live_n = nt0 < nt_tot;
    const int ntc    = live_n ? nt0 : 0;
    const int kb_tot = K >> 5;
    global const uint* wt0 = Wq_all + ((long)item * nt_tot + ntc) * kb_tot * 128;
    global const uint* wt1 = wt0 + (long)kb_tot * 128;

    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;
    const int n_grp = K >> 7;
    const bool sx_full = (rm0 + 32 <= P);

    for (int g = 0; g < n_grp; ++g) {
        const int kb = g * 4;
        int8 c0 = (int8)(0), c1 = c0, c2 = c0, c3 = c0, d0 = c0, d1 = c0, d2 = c0, d3 = c0;
#ifdef EXL3_DP_PREFETCH
        if (g + EXL3_DP_PF_DIST < n_grp) {
            const int kp = kb + 4 * EXL3_DP_PF_DIST;
            if (sgn == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)(kp * 16,       rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_i8, K, P, K, (int2)((kp + 2) * 16, rm0));
            }
            if (sgm == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, (kp + 2) * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, kp * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, (kp + 2) * 8));
            }
        }
#endif
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const exl3_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)A_i8, K - 1, P - 1, K - 1, (int2)((kb + 2 * h) * 16, rm0));
            const int8 b00 = EXL3_DP_LDB(wt0, kb + 2 * h),     b01 = EXL3_DP_LDB(wt1, kb + 2 * h);
            const int8 b10 = EXL3_DP_LDB(wt0, kb + 2 * h + 1), b11 = EXL3_DP_LDB(wt1, kb + 2 * h + 1);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 0), b00, c0); d0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 0), b01, d0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 1), b00, c1); d1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 1), b01, d1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 2), b00, c2); d2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 2), b01, d2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 3), b00, c3); d3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 3), b01, d3);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 4), b10, c0); d0 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 4), b11, d0);
            c1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 5), b10, c1); d1 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 5), b11, d1);
            c2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 6), b10, c2); d2 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 6), b11, d2);
            c3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 7), b10, c3); d3 = intel_sub_group_i8_i8_matrix_mad_k32(EXL3_DP_AROW(x, 7), b11, d3);
        }
        global const float* sxg = Sx + (long)g * P + rm0;
        float8 s0, s1, s2, s3;
        if (sx_full) {
            s0 = vload8(0, sxg);      s1 = vload8(0, sxg + 8);
            s2 = vload8(0, sxg + 16); s3 = vload8(0, sxg + 24);
        } else {
            s0 = exl3_load_sx8(sxg, 0,  P - rm0); s1 = exl3_load_sx8(sxg, 8,  P - rm0);
            s2 = exl3_load_sx8(sxg, 16, P - rm0); s3 = exl3_load_sx8(sxg, 24, P - rm0);
        }
        f0 = fma(convert_float8(c0), s0, f0); f1 = fma(convert_float8(c1), s1, f1);
        f2 = fma(convert_float8(c2), s2, f2); f3 = fma(convert_float8(c3), s3, f3);
        f4 = fma(convert_float8(d0), s0, f4); f5 = fma(convert_float8(d1), s1, f5);
        f6 = fma(convert_float8(d2), s2, f6); f7 = fma(convert_float8(d3), s3, f7);
    }

    const int colx0 = nt0 * 16;
    const int colx1 = colx0 + 16;
    const float sv0 = live_n ? (float)Svh[nt0 * 16 + lane]       : 0.0f;
    const float sv1 = live_n ? (float)Svh[nt0 * 16 + 16 + lane]  : 0.0f;
    EXL3_DP_EPI_RB(f0, f4, rm0 +  0, 1, EXL3_C_MUL1_4X_F32 * EXL3_INV_SQRT128, EXL3_C_MUL1_4X_F32);
    EXL3_DP_EPI_RB(f1, f5, rm0 +  8, 1, EXL3_C_MUL1_4X_F32 * EXL3_INV_SQRT128, EXL3_C_MUL1_4X_F32);
    EXL3_DP_EPI_RB(f2, f6, rm0 + 16, 1, EXL3_C_MUL1_4X_F32 * EXL3_INV_SQRT128, EXL3_C_MUL1_4X_F32);
    EXL3_DP_EPI_RB(f3, f7, rm0 + 24, 1, EXL3_C_MUL1_4X_F32 * EXL3_INV_SQRT128, EXL3_C_MUL1_4X_F32);
}

// ---- B.2 Exact FP16 strip GEMM (no activation scales, FP32 accumulate in the DPAS) ----
//   A_f16 [M, K] half (H128-rotated), strip = exact FP16 VNNI. Same grid / launch contract as the INT8 GEMM.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * EXL3_DP_NSG, 1, 1)))
kernel void exl3_dp_gemm_f16(
    global const half*  restrict A_f16,
    global const uint*  restrict Wq,
    global const half*  restrict Svh,
    global ushort*      restrict Out,
    const int M, const int n_cnt, const int K,
    const int n_begin, const int ldc, const int col_off, const int apply_out_h128
) {
    local float slm_epi[EXL3_DP_NSG][2][8][16];
    EXL3_DP_WG_SWIZZLE(wg_x, wg_y)
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int sgm    = sg / EXL3_DP_SG_N;
    const int sgn    = sg - sgm * EXL3_DP_SG_N;
    const int rm0    = wg_y * EXL3_DP_WG_TM + sgm * 32;
    const int nt_tot = n_cnt >> 4;
    const int nt0    = wg_x * (EXL3_DP_WG_TN >> 4) + sgn * 2;
    const bool live_n = nt0 < nt_tot;
    const int ntc    = live_n ? nt0 : 0;
    const int k16_tot = K >> 4;
    global const uint* wt0 = Wq + (long)ntc * k16_tot * 128;
    global const uint* wt1 = wt0 + (long)k16_tot * 128;

    float8 f0 = (float8)(0.0f), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;
    const int k32_tot = K >> 5;
    for (int kk = 0; kk < k32_tot; ++kk) {
#ifdef EXL3_DP_PREFETCH
        if (kk + EXL3_DP_PF_DIST * 4 < k32_tot) {
            const int kp = kk + EXL3_DP_PF_DIST * 4;
            if (sgn == 0) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)A_f16, K * 2, M, K * 2, (int2)(kp * 32, rm0));
            if (sgm == 0) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, k16_tot * 8, 64, (int2)(0, kp * 16));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, k16_tot * 8, 64, (int2)(0, kp * 16));
            }
        }
#endif
        const exl3_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
            (long)A_f16, K * 2 - 1, M - 1, K * 2 - 1, (int2)(kk * 32, rm0));
        const int8 b00 = EXL3_DP_LDB(wt0, kk * 2),     b01 = EXL3_DP_LDB(wt1, kk * 2);
        const int8 b10 = EXL3_DP_LDB(wt0, kk * 2 + 1), b11 = EXL3_DP_LDB(wt1, kk * 2 + 1);
        f0 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 0), b00, f0); f4 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 0), b01, f4);
        f1 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 1), b00, f1); f5 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 1), b01, f5);
        f2 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 2), b00, f2); f6 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 2), b01, f6);
        f3 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 3), b00, f3); f7 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 3), b01, f7);
        f0 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 4), b10, f0); f4 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 4), b11, f4);
        f1 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 5), b10, f1); f5 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 5), b11, f5);
        f2 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 6), b10, f2); f6 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 6), b11, f6);
        f3 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 7), b10, f3); f7 = intel_sub_group_f16_f16_matrix_mad_k16(EXL3_DP_AROW(x, 7), b11, f7);
    }

    const int colx0 = col_off + n_begin + nt0 * 16;
    const int colx1 = colx0 + 16;
    const float sv0 = live_n ? (float)Svh[n_begin + nt0 * 16 + lane]       : 0.0f;
    const float sv1 = live_n ? (float)Svh[n_begin + nt0 * 16 + 16 + lane]  : 0.0f;
    const global float* Xhat_sum = 0;
    EXL3_DP_EPI_RB(f0, f4, rm0 +  0, 0, EXL3_INV_SQRT128, 1.0f);
    EXL3_DP_EPI_RB(f1, f5, rm0 +  8, 0, EXL3_INV_SQRT128, 1.0f);
    EXL3_DP_EPI_RB(f2, f6, rm0 + 16, 0, EXL3_INV_SQRT128, 1.0f);
    EXL3_DP_EPI_RB(f3, f7, rm0 + 24, 0, EXL3_INV_SQRT128, 1.0f);
}
