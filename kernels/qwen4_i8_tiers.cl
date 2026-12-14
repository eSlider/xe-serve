// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"

// Upper bound on routed experts per token for qwen4_i8_moe_decode mode 1 (one subgroup per expert,
// Local = 16 * top_k <= 256 threads). Qwen4-35B-A3B top_k = 8, Flash-Next top_k = 10.
#define Q4_TOPK_MAX 16
// =========================================================================
// Qwen4-35B-A3B W8A16 INT8 tier kernels (XeBit4.3 Compact / 4.9 Standard / 6.2 Ultra / 8.3 Max)
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V
// Gate: 0 register spills on both AOT targets (kernels/build_all.sh).
//
// Checkpoint storage on disk (src/qwen4_i8_tiers.hpp owns the contract; loader fails closed):
//   int8_g128   W_i8 [N, K] INT8 row-major + W_sc [N, K/128] F32   (routed experts: [E, N, K] + [E, N, K/128])
//   int8_had128 W_i8 [N, K] INT8 row-major + W_sc [N]       F32, input already FWHT-128 rotated
//
// Device layout (repacked at load time via pack_i8_to_vnni, zero extra VRAM):
//   W_vnni [N/16, K/32, 128] uint32 (routed experts: [E, N/16, K/32, 128] uint32).
//   Each 512-byte tile holds 16 output columns x 32 K elements so every subgroup fetches 16x32 INT8
//   weights in a single contiguous intel_sub_group_block_read8 burst (100% cache-line coalesced).
//
// Activations stay BF16 end to end: every INT8 value in [-128, 127] is bit-exact in BF16 (low 16
// bits of (float)c are always zero), so widening to BF16 DPAS B operands is lossless and rounding-free.
//
// M-invariance (greedy --mtp-k / --dflash verify == serial decode, ndiff = 0): each decode row is
// one DPAS accumulator chain whose inputs are that row's activations only, groups and split-K
// partials are combined in a fixed order 0..7, and rows >= M read as zeros.
// =========================================================================

inline ushort q4t_f32_to_bf16(float f) {
    return intel_convert_bfloat16_as_ushort(f);
}

inline float q4t_bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}

// 16 consecutive INT8 weights -> DPAS B operand (8 uints of 2 BF16 each).
// Every signed char c in [-128, 127] has <= 7 mantissa bits, so char -> float -> BF16 is bit-exact.
inline int8 q4t_i8x16_to_bf16(const uint4 w) {
    return as_int8(intel_convert_bfloat1616_as_ushort16(convert_float16(as_char16(w))));
}

// In-register 128-point Sylvester FWHT across 16 lanes x 8 floats/lane (identical to q4_fwht128_sg16).
inline void q4t_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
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
        v[j]     = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    const float inv = 0.08838834764831845f; // 1 / sqrt(128)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = v[j], b = v[j + 4];
        v[j]     = (a + b) * inv;
        v[j + 4] = (a - b) * inv;
    }
}

// -------------------------------------------------------------------------
// 0. Fused SiLU(gate)*up + FWHT128 rotation for shared_expert down_proj (128-GRF, 0-spill)
//    Grid: (I / 128, M, 1), Local: (16, 1, 1). Matches silu_mul_bf16 + qwen4_fwht128_bf16 bit-for-bit.
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_silu_mul_had128(
    global const ushort* restrict GU,     // [M, 2*I] BF16 (gate | up)
    global const char*   restrict Signs,  // [I] int8
    global ushort*       restrict OutRot, // [M, I] BF16 (rotated)
    const int I
) {
    const int blk  = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int base = blk << 7;
    global const ushort* gp = GU + (long)m * (2 * I) + base;
    global const ushort* up = gp + I;
    const ushort8 gv = intel_sub_group_block_read_us8(gp);
    const ushort8 uv = intel_sub_group_block_read_us8(up);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = q4t_bf16_to_f32(gv[j]);
        const float u = q4t_bf16_to_f32(uv[j]);
        const float act = q4t_bf16_to_f32(q4t_f32_to_bf16((g / (1.0f + exp(-g))) * u));
        v[j] = act * (float)Signs[base + j * 16 + lane];
    }
    q4t_fwht128_sg16(v, lane);
    global ushort* yr = OutRot + (long)m * I + base;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        yr[j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// Track A3: Fused SiLU(gate)*up + FWHT128 + per-row INT8 actq8 for shared_expert down_proj (128-GRF, 0-spill).
// Bit-identical to qwen4_i8_silu_mul_had128 -> qwen4_actq8_rows; eliminates d_sh_act_ DRAM write/read
// and 40 actq8_rows launches per prefill chunk.
// Grid: (M, 1, 1), Local: ((I / 128) * 16, 1, 1). Requires I % 128 == 0, I <= 2048.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_silu_mul_had128_actq8(
    global const ushort* restrict GU,    // [M, 2*I] BF16 (gate | up)
    global const char*   restrict Signs, // [I] int8
    global char*         restrict X_i8,  // [M, I] INT8
    global float*        restrict X_sx,  // [M] FP32
    const int I
) {
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int n_sg = I >> 7;
    const int base = sg << 7;
    global const ushort* gp = GU + (long)m * (2 * I) + base;
    global const ushort* up = gp + I;
    const ushort8 gv  = intel_sub_group_block_read_us8(gp);
    const ushort8 uv  = intel_sub_group_block_read_us8(up);
    const char8   sg8 = as_char8(intel_sub_group_block_read_uc8((global const uchar*)Signs + base));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = q4t_bf16_to_f32(gv[j]);
        const float u = q4t_bf16_to_f32(uv[j]);
        const float act = q4t_bf16_to_f32(q4t_f32_to_bf16((g / (1.0f + exp(-g))) * u));
        v[j] = act * (float)sg8[j];
    }
    q4t_fwht128_sg16(v, lane);
    ushort8 yb;
    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        yb[j] = q4t_f32_to_bf16(v[j]);
        lmax = fmax(lmax, fabs(q4t_bf16_to_f32(yb[j])));
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    for (int i = 1; i < n_sg; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[m] = amax / 127.0f;
    const float inv_s = 127.0f / amax;
    uchar o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(q4t_bf16_to_f32(yb[j]) * inv_s, -127.0f, 127.0f));
    intel_sub_group_block_write_uc8((global uchar*)X_i8 + (long)m * I + base, vload8(0, o));
}

// Fused SiLU(gate)*up + FWHT128 + per-row INT8 ActQ for XeBit4/XeBit3 shared_expert down_proj (128-GRF, 0-spill).
// Bit-identical to silu_mul_bf16 -> fused_fwht128_actq: keeps rotated activations in FP32 across the row-max
// reduction and matches hf_int4_kernels.cl's 2.5-ULP division ISA via native_divide (eliminates d_sh_act_
// DRAM write+read and 48 fused_fwht128_actq launches per chunk).
// Grid: (M, 1, 1), Local: ((I / 128) * 16, 1, 1). Requires I % 128 == 0, I <= 2048.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_silu_mul_fwht128_actq(
    global const ushort* restrict GU,    // [M, 2*I] BF16 (gate | up)
    global const char*   restrict Signs, // [I] int8
    global char*         restrict X_i8,  // [M, I] INT8
    global float*        restrict X_sx,  // [M] FP32
    const int I
) {
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int n_sg = I >> 7;
    const int base = sg << 7;
    global const ushort* gp = GU + (long)m * (2 * I) + base;
    global const ushort* up = gp + I;
    const ushort8 gv  = intel_sub_group_block_read_us8(gp);
    const ushort8 uv  = intel_sub_group_block_read_us8(up);
    const char8   sg8 = as_char8(intel_sub_group_block_read_uc8((global const uchar*)Signs + base));
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = q4t_bf16_to_f32(gv[j]);
        const float u = q4t_bf16_to_f32(uv[j]);
        const float act = q4t_bf16_to_f32(q4t_f32_to_bf16((g / (1.0f + exp(-g))) * u));
        v[j] = act * (float)sg8[j];
    }
    q4t_fwht128_sg16(v, lane);
    float lmax = 1e-12f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(v[j]));
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float rmax = s_max[0];
    for (int i = 1; i < n_sg; ++i) rmax = fmax(rmax, s_max[i]);
    const float scale = native_divide(rmax, 127.0f);
    const float inv_s = (rmax == 127.0f) ? 1.0f : native_divide(127.0f, rmax);
    if (lid == 0) X_sx[m] = scale;
    uchar o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)clamp(rint(v[j] * inv_s), -127.0f, 127.0f);
    intel_sub_group_block_write_uc8((global uchar*)X_i8 + (long)m * I + base, vload8(0, o));
}

// -------------------------------------------------------------------------
// 1 & 3. VNNI Coalesced DPAS Dense Decode GEMV, M = 1..16 (128-GRF, 0-spill)
//   Grid: (ceil(N / 16), ceil(M / 8), 1), Local: (128, 1, 1) -> 8 sub-groups split K in 64-elem
//   steps (2 VNNI tiles/step) and reduce in SLM in fixed order 0..7.
//   N % 16 == 0, K % 128 == 0.
// -------------------------------------------------------------------------
#define DEFINE_Q4T_I8_DECODE(NAME, GROUPED)                                                           \
__attribute__((intel_reqd_sub_group_size(16)))                                                        \
kernel void NAME(                                                                                     \
    global const ushort* restrict X,      /* [M, K] BF16 */                                           \
    global const uint*   restrict W_vnni, /* [N/16, K/32, 128] uint32 VNNI */                         \
    global const float*  restrict W_sc,   /* GROUPED: [N, K/128], else [N] FP32 */                    \
    global ushort*       restrict Y,      /* [M, N] BF16 */                                           \
    const int M,                                                                                       \
    const int N,                                                                                       \
    const int K) {                                                                                     \
    const int nb   = (int)get_group_id(0);                                                             \
    const int row0 = (int)get_group_id(1) * 8;                                                         \
    const int sg   = (int)get_sub_group_id();    /* 0..7 */                                            \
    const int lane = (int)get_sub_group_local_id();                                                    \
    const int col  = nb * 16 + lane;                                                                   \
    const int nact = min(8, M - row0);                                                                 \
    if (nb * 16 >= N || nact <= 0) return;                                                             \
    const int kb_tot = K >> 5;                                                                         \
    const int t_tot  = K >> 6;   /* 64-K steps (2 VNNI tiles each, half of a 128-group) */             \
    const int G      = K >> 7;                                                                         \
    global const uint*  wt = W_vnni + (long)nb * kb_tot * 128;                                         \
    global const float* sr = W_sc + (GROUPED ? (long)col * G : (long)col);                             \
    local float slm[8][8][16];                                                                         \
    float8 acc = (float8)(0.0f);                                                                       \
    if (nact == 1) {                                                                                   \
        /* One row: dpas.8x1 (same add chain as row 0 of the 8x8 form) and one X block read per 64-K step. */\
        global const ushort* xr0 = X + (long)row0 * K;                                                 \
        float a1 = 0.0f;                                                                               \
        for (int t = sg; t < t_tot; t += 8) {                                                          \
            float c = GROUPED ? 0.0f : a1;                                                             \
            const int kb0 = t << 1;                                                                    \
            const ushort4 x = intel_sub_group_block_read_us4(xr0 + (t << 6));   /* x.sj = X[k0 + 16*j + lane] */\
            /* Both tiles of the step are issued before either is consumed (2 in flight per thread). */\
            const uint8 w0 = intel_sub_group_block_read8(wt + (long)kb0 * 128);                        \
            const uint8 w1 = intel_sub_group_block_read8(wt + (long)(kb0 + 1) * 128);                  \
            c = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s0, q4t_i8x16_to_bf16(w0.lo), c);    \
            c = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s1, q4t_i8x16_to_bf16(w0.hi), c);    \
            c = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s2, q4t_i8x16_to_bf16(w1.lo), c);    \
            c = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s3, q4t_i8x16_to_bf16(w1.hi), c);    \
            if (GROUPED) {                                                                             \
                const float sc = sr[t >> 1];                                                           \
                a1 = fma(c, sc, a1);                                                                   \
            } else {                                                                                   \
                a1 = c;                                                                                \
            }                                                                                          \
        }                                                                                              \
        slm[sg][0][lane] = a1;                                                                         \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                  \
        if (sg == 0) {                                                                                 \
            float sum = slm[0][0][lane] + slm[1][0][lane] + slm[2][0][lane] + slm[3][0][lane]          \
                      + slm[4][0][lane] + slm[5][0][lane] + slm[6][0][lane] + slm[7][0][lane];         \
            if (!GROUPED) sum *= sr[0];                                                                \
            Y[(long)row0 * N + col] = q4t_f32_to_bf16(sum);                                            \
        }                                                                                              \
        return;                                                                                        \
    }                                                                                                  \
    const int xb = K * 2;                                                                              \
    for (int t = sg; t < t_tot; t += 8) {                                                              \
        float8 c = GROUPED ? (float8)(0.0f) : acc;                                                     \
        const int kb0 = t << 1;                                                                        \
        const int k0  = t << 6;                                                                        \
        const uint8 w0 = intel_sub_group_block_read8(wt + (long)kb0 * 128);                            \
        const uint8 w1 = intel_sub_group_block_read8(wt + (long)(kb0 + 1) * 128);                      \
        ushort ab0[16], ab1[16];                                                                       \
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X, xb, M, xb, (int2)(k0, row0), ab0);  \
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X, xb, M, xb, (int2)(k0 + 32, row0), ab1);\
        c = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[0])), q4t_i8x16_to_bf16(w0.lo), c);\
        c = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[8])), q4t_i8x16_to_bf16(w0.hi), c);\
        c = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab1[0])), q4t_i8x16_to_bf16(w1.lo), c);\
        c = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab1[8])), q4t_i8x16_to_bf16(w1.hi), c);\
        if (GROUPED) {                                                                                 \
            const float sc = sr[t >> 1];                                                               \
            acc = fma(c, (float8)(sc, sc, sc, sc, sc, sc, sc, sc), acc);                               \
        } else {                                                                                       \
            acc = c;                                                                                   \
        }                                                                                              \
    }                                                                                                  \
    slm[sg][0][lane] = acc.s0; slm[sg][1][lane] = acc.s1;                                              \
    slm[sg][2][lane] = acc.s2; slm[sg][3][lane] = acc.s3;                                              \
    slm[sg][4][lane] = acc.s4; slm[sg][5][lane] = acc.s5;                                              \
    slm[sg][6][lane] = acc.s6; slm[sg][7][lane] = acc.s7;                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                      \
    if (sg == 0) {                                                                                     \
        const float sc0 = GROUPED ? 1.0f : sr[0];                                                      \
        _Pragma("unroll")                                                                                 \
        for (int r = 0; r < 8; ++r) {                                                                  \
            if (r < nact) {                                                                            \
                float sum = slm[0][r][lane] + slm[1][r][lane] + slm[2][r][lane] + slm[3][r][lane]      \
                          + slm[4][r][lane] + slm[5][r][lane] + slm[6][r][lane] + slm[7][r][lane];     \
                if (!GROUPED) sum *= sc0;                                                              \
                Y[(long)(row0 + r) * N + col] = q4t_f32_to_bf16(sum);                                  \
            }                                                                                          \
        }                                                                                              \
    }                                                                                                  \
}

DEFINE_Q4T_I8_DECODE(qwen4_i8_g128_decode, 1)
DEFINE_Q4T_I8_DECODE(qwen4_i8_row_decode, 0)
#undef DEFINE_Q4T_I8_DECODE

// -------------------------------------------------------------------------
// 1b. Wave 7B Fast W8A16 Per-Row Decode (int8_had128, 128-GRF, 0-spill, M-invariant M = 1..8)
//   - qwen4_i8_row_decode_nosplit (N >= 4096): 8 N-blocks/WG (128 cols), 0 SLM, 0 barriers,
//     2-stage pipelined W_vnni block reads over kb = 0..K/32-1.
//     Grid: (ceil(N / 128), ceil(M / 8), 1), Local: (128, 1, 1).
//   - Default dispatch runs qwen4_i8_row_decode_pf (section 1c) for every N: KS = 1 there is this
//     kernel's arithmetic with a deeper load pipeline. This kernel is the XE_NO_I8_DEC_PF=1 control.
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_row_decode_nosplit(
    global const ushort* restrict X,      // [M, K] BF16
    global const uint*   restrict W_vnni, // [N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,   // [N] FP32
    global ushort*       restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    const int sg   = (int)get_sub_group_id();       // 0..7 (N-block within WG)
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int nb   = (int)get_group_id(0) * 8 + sg;
    const int row0 = (int)get_group_id(1) * 8;
    const int nact = min(8, M - row0);
    if (nb * 16 >= N || nact <= 0) return;

    const int col    = nb * 16 + lane;
    const int kb_tot = K >> 5;
    global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
    const float sc0 = W_sc[col];

    if (nact == 1) {
        global const ushort* xr0 = X + (long)row0 * K;
        float a1 = 0.0f;
        uint8 wv = intel_sub_group_block_read8(wt);
        for (int kb = 0; kb < kb_tot; ++kb) {
            const ushort2 x = intel_sub_group_block_read_us2(xr0 + (kb << 5));
            const uint8 wn = intel_sub_group_block_read8(wt + (long)min(kb + 1, kb_tot - 1) * 128);
            a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s0, q4t_i8x16_to_bf16(wv.lo), a1);
            a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s1, q4t_i8x16_to_bf16(wv.hi), a1);
            wv = wn;
        }
        Y[(long)row0 * N + col] = q4t_f32_to_bf16(a1 * sc0);
        return;
    }

    const int xb = K * 2;
    float8 acc = (float8)(0.0f);
    uint8 wv = intel_sub_group_block_read8(wt);
    for (int kb = 0; kb < kb_tot; ++kb) {
        ushort ab[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X, xb, M, xb, (int2)(kb << 5, row0), ab);
        const uint8 wn = intel_sub_group_block_read8(wt + (long)min(kb + 1, kb_tot - 1) * 128);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), q4t_i8x16_to_bf16(wv.lo), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), q4t_i8x16_to_bf16(wv.hi), acc);
        wv = wn;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < nact) {
            Y[(long)(row0 + r) * N + col] = q4t_f32_to_bf16(acc[r] * sc0);
        }
    }
}

// -------------------------------------------------------------------------
// 1c. Pipelined W8A16 Per-Row Decode, every N (int8_had128, 128-GRF, 0-spill, M-invariant M = 1..8)
//   qwen4_i8_row_decode_pf: Local = 128 = (8 / KS) N-blocks x KS strided K-splits, KS in {1, 2, 4, 8}.
//   The host picks KS from (N, K) only, never from M, so serial decode and M = 2..8 verify always run
//   the same DPAS chains and the same reduction tree:
//     KS = 1 (N >= 4096): one SG walks all of K. Same chain and epilogue as qwen4_i8_row_decode_nosplit.
//     KS = 8 (N < 4096, K >= 512): same per-SG chain and 0..7 SLM add order as qwen4_i8_row_decode.
//     KS = 4 / 2 (K / 64 < 8, e.g. TP-sharded sh_down): fixed 0..KS-1 SLM add order, no +0.0 seed.
//   Memory pipeline per SG (no effect on the arithmetic):
//     - registers: the next step's two W_vnni tiles (and, for M = 1, its X block) are loaded before
//       the DPAS chain of the current step;
//     - L1: a 2D-block prefetch keeps the PD steps after that in flight (1 KiB per step; the prologue
//       issues the first PD - 1, every iteration one more). PD = 0 turns the prefetch off.
//   Grid: (ceil(N / (16 * (8 / KS))), ceil(M / 8), 1), Local: (128, 1, 1). N % 16 == 0, K % 128 == 0.
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_row_decode_pf(
    global const ushort* restrict X,      // [M, K] BF16
    global const uint*   restrict W_vnni, // [N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,   // [N] FP32
    global ushort*       restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int KS,                         // 1, 2, 4 or 8 K-splits per N-block
    const int PD                          // L1 prefetch depth in 64-K steps (0 = off)
) {
    const int sg   = (int)get_sub_group_id();       // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int nbw  = 8 / KS;                        // N-blocks per WG
    const int nbi  = sg / KS;
    const int s    = sg - nbi * KS;
    const int nb   = (int)get_group_id(0) * nbw + nbi;
    const int row0 = (int)get_group_id(1) * 8;
    const int nact = min(8, M - row0);
    if (nact <= 0) return;
    const bool live  = (nb * 16 < N);
    const int kb_tot = K >> 5;
    const int t_tot  = K >> 6;
    const bool run   = live && (s < t_tot);
    const int col    = nb * 16 + lane;
    const int wrows  = K >> 2;          // 64-byte rows of this N-block's tile column (kb_tot * 8)
    const int lead   = (PD + 1) * KS;   // prefetch lead of the loop, in 64-K steps
    global const uint* wt = W_vnni + (long)(live ? nb : 0) * kb_tot * 128;
    local float slm[8][8][16];

    // Steps s and s + KS go through registers; steps s + 2*KS .. s + PD*KS are prefetched here.
    if (run) {
        for (int i = 2; i <= PD; ++i) {
            const int tp = s + i * KS;
            if (tp < t_tot) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt, 64, wrows, 64, (int2)(0, tp << 4));
            }
        }
    }

    if (nact == 1) {
        global const ushort* xr0 = X + (long)row0 * K;
        float a1 = 0.0f;
        if (run) {
            int t = s;
            ushort4 x = intel_sub_group_block_read_us4(xr0 + (t << 6));
            uint8 w0 = intel_sub_group_block_read8(wt + (long)(t << 1) * 128);
            uint8 w1 = intel_sub_group_block_read8(wt + (long)((t << 1) + 1) * 128);
            for (; t < t_tot; t += KS) {
                if (PD > 0 && t + lead < t_tot) {
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt, 64, wrows, 64, (int2)(0, (t + lead) << 4));
                }
                const int tn = min(t + KS, t_tot - 1);
                const ushort4 xn = intel_sub_group_block_read_us4(xr0 + (tn << 6));
                const uint8 w0n = intel_sub_group_block_read8(wt + (long)(tn << 1) * 128);
                const uint8 w1n = intel_sub_group_block_read8(wt + (long)((tn << 1) + 1) * 128);
                a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s0, q4t_i8x16_to_bf16(w0.lo), a1);
                a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s1, q4t_i8x16_to_bf16(w0.hi), a1);
                a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s2, q4t_i8x16_to_bf16(w1.lo), a1);
                a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s3, q4t_i8x16_to_bf16(w1.hi), a1);
                x = xn; w0 = w0n; w1 = w1n;
            }
        }
        if (KS == 1) {
            if (live) Y[(long)row0 * N + col] = q4t_f32_to_bf16(a1 * W_sc[col]);
            return;
        }
        slm[sg][0][lane] = a1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (live && s == 0) {
            const int b = nbi * KS;
            float sum = slm[b][0][lane];
            for (int i = 1; i < KS; ++i) sum += slm[b + i][0][lane];
            Y[(long)row0 * N + col] = q4t_f32_to_bf16(sum * W_sc[col]);
        }
        return;
    }

    const int xb = K * 2;
    float8 acc = (float8)(0.0f);
    if (run) {
        int t = s;
        uint8 w0 = intel_sub_group_block_read8(wt + (long)(t << 1) * 128);
        uint8 w1 = intel_sub_group_block_read8(wt + (long)((t << 1) + 1) * 128);
        for (; t < t_tot; t += KS) {
            if (PD > 0 && t + lead < t_tot) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt, 64, wrows, 64, (int2)(0, (t + lead) << 4));
            }
            const int tn = min(t + KS, t_tot - 1);
            ushort ab0[16], ab1[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X, xb, M, xb, (int2)(t << 6, row0), ab0);
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X, xb, M, xb, (int2)((t << 6) + 32, row0), ab1);
            const uint8 w0n = intel_sub_group_block_read8(wt + (long)(tn << 1) * 128);
            const uint8 w1n = intel_sub_group_block_read8(wt + (long)((tn << 1) + 1) * 128);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[0])), q4t_i8x16_to_bf16(w0.lo), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[8])), q4t_i8x16_to_bf16(w0.hi), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab1[0])), q4t_i8x16_to_bf16(w1.lo), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab1[8])), q4t_i8x16_to_bf16(w1.hi), acc);
            w0 = w0n; w1 = w1n;
        }
    }
    if (KS == 1) {
        if (live) {
            const float sc0 = W_sc[col];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < nact) Y[(long)(row0 + r) * N + col] = q4t_f32_to_bf16(acc[r] * sc0);
            }
        }
        return;
    }
    slm[sg][0][lane] = acc.s0; slm[sg][1][lane] = acc.s1;
    slm[sg][2][lane] = acc.s2; slm[sg][3][lane] = acc.s3;
    slm[sg][4][lane] = acc.s4; slm[sg][5][lane] = acc.s5;
    slm[sg][6][lane] = acc.s6; slm[sg][7][lane] = acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (live && s == 0) {
        const int b = nbi * KS;
        const float sc0 = W_sc[col];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < nact) {
                float sum = slm[b][r][lane];
                for (int i = 1; i < KS; ++i) sum += slm[b + i][r][lane];
                Y[(long)(row0 + r) * N + col] = q4t_f32_to_bf16(sum * sc0);
            }
        }
    }
}

// -------------------------------------------------------------------------
// 2 & 2b. VNNI Coalesced Dense Prefill GEMM, M > 16 (256-GRF, 0-spill, zero SLM, zero barriers)
//   64x64 tile: 8 sub-groups = 2 along M (32 rows each) x 4 along N (16 cols each).
//   A via intel_sub_group_2d_block_read_16b_32r16x2c, W via intel_sub_group_block_read8.
//   Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (128, 1, 1). N % 16 == 0, K % 128 == 0.
// -------------------------------------------------------------------------
#define Q4T_PRE_BW(Y_, YB_, M_, FV_, SC_, NCOL_, RM0_, ROFF_) { \
    ushort _ob[8]; \
    _Pragma("unroll") \
    for (int _r = 0; _r < 8; ++_r) _ob[_r] = q4t_f32_to_bf16((FV_)[_r] * (SC_)); \
    intel_sub_group_2d_block_write_16b_8r16x1c((global void*)(Y_), (YB_), (M_), (YB_), \
                                               (int2)((NCOL_), (RM0_) + (ROFF_)), _ob); \
}
#define Q4T_PRE_SC(Y_, M_, N_, FV_, SC_, RN_, RM0_, ROFF_) { \
    _Pragma("unroll") \
    for (int _r = 0; _r < 8; ++_r) { \
        const int _gm = (RM0_) + (ROFF_) + _r; \
        if (_gm < (M_)) (Y_)[(long)_gm * (N_) + (RN_)] = q4t_f32_to_bf16((FV_)[_r] * (SC_)); \
    } \
}

#define DEFINE_Q4T_I8_PREFILL(NAME, GROUPED)                                                          \
__attribute__((intel_reqd_sub_group_size(16)))                                                        \
kernel void NAME(                                                                                     \
    global const ushort* restrict X,      /* [M, K] BF16 */                                           \
    global const uint*   restrict W_vnni, /* [N/16, K/32, 128] uint32 VNNI */                         \
    global const float*  restrict W_sc,   /* GROUPED: [N, K/128], else [N] FP32 */                    \
    global ushort*       restrict Y,      /* [M, N] BF16 */                                           \
    const int M,                                                                                       \
    const int N,                                                                                       \
    const int K) {                                                                                     \
    /* Wave 2B: 64M x 128N tile (2M x 4N SGs, each SG = 32M x 32N) + PANEL_N=8 L2 swizzle + PF=2! */  \
    const int gx_tot = (int)get_num_groups(0);                                                         \
    const int gy_tot = (int)get_num_groups(1);                                                         \
    const int lin_wg = (int)get_group_id(1) * gx_tot + (int)get_group_id(0);                           \
    const int panel_n = 8;                                                                             \
    const int wg_per_panel = panel_n * gy_tot;                                                         \
    const int panel_id = lin_wg / wg_per_panel;                                                        \
    const int rem      = lin_wg - panel_id * wg_per_panel;                                             \
    const int first_nx = panel_id * panel_n;                                                           \
    const int pn_w     = min(panel_n, gx_tot - first_nx);                                              \
    const int wg_y     = rem / pn_w;                                                                   \
    const int wg_x     = first_nx + (rem - wg_y * pn_w);                                               \
    const int nb_wg    = wg_x * 8;                                                                     \
    const int m_wg     = wg_y * 64;                                                                    \
    const int sg       = (int)get_sub_group_id();                                                      \
    const int lane     = (int)get_sub_group_local_id();                                                \
    const int rm0      = m_wg + (sg >> 2) * 32;                                                        \
    const int nb0      = nb_wg + (sg & 3) * 2;                                                         \
    const int nb1      = nb0 + 1;                                                                      \
    const int rn0      = nb0 * 16 + lane;                                                              \
    const int rn1      = nb1 * 16 + lane;                                                              \
    const int G        = K >> 7;                                                                       \
    const int kb_tot   = K >> 5;                                                                       \
    const bool live0   = (nb0 * 16 < N);                                                               \
    const bool live1   = (nb1 * 16 < N);                                                               \
    if (!live0) return;                                                                                \
    const int xb       = K * 2;                                                                        \
    global const uint*  wt0 = W_vnni + (long)nb0 * kb_tot * 128;                                       \
    global const uint*  wt1 = live1 ? (W_vnni + (long)nb1 * kb_tot * 128) : wt0;                       \
    global const float* sr0 = W_sc + (GROUPED ? (long)rn0 * G : (long)rn0);                            \
    global const float* sr1 = live1 ? (W_sc + (GROUPED ? (long)rn1 * G : (long)rn1)) : sr0;            \
    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);         \
    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);         \
    for (int g = 0; g < G; ++g) {                                                                      \
        const int k0 = g << 7;                                                                         \
        float8 c0 = GROUPED ? (float8)(0.0f) : f0;                                                     \
        float8 c1 = GROUPED ? (float8)(0.0f) : f1;                                                     \
        float8 c2 = GROUPED ? (float8)(0.0f) : f2;                                                     \
        float8 c3 = GROUPED ? (float8)(0.0f) : f3;                                                     \
        float8 d0 = GROUPED ? (float8)(0.0f) : g0;                                                     \
        float8 d1 = GROUPED ? (float8)(0.0f) : g1;                                                     \
        float8 d2 = GROUPED ? (float8)(0.0f) : g2;                                                     \
        float8 d3 = GROUPED ? (float8)(0.0f) : g3;                                                     \
        _Pragma("unroll")                                                                              \
        for (int s = 0; s < 4; ++s) {                                                                  \
            const int kb = (g << 2) + s;                                                               \
            if (kb + 2 < kb_tot) {                                                                     \
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X, xb, M, xb,             \
                                                               (int2)((kb + 2) << 5, rm0));            \
            }                                                                                          \
            ushort ab[64];                                                                             \
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)X, xb, M, xb,                     \
                                                       (int2)(k0 + s * 32, rm0), ab);                  \
            const short8 a00 = as_short8(vload8(0, &ab[ 0]));                                          \
            const short8 a01 = as_short8(vload8(0, &ab[32]));                                          \
            const short8 a10 = as_short8(vload8(0, &ab[ 8]));                                          \
            const short8 a11 = as_short8(vload8(0, &ab[40]));                                          \
            const short8 a20 = as_short8(vload8(0, &ab[16]));                                          \
            const short8 a21 = as_short8(vload8(0, &ab[48]));                                          \
            const short8 a30 = as_short8(vload8(0, &ab[24]));                                          \
            const short8 a31 = as_short8(vload8(0, &ab[56]));                                          \
            {                                                                                          \
                const uint8 wv = intel_sub_group_block_read8(wt0 + (long)kb * 128);                    \
                const int8 b0 = q4t_i8x16_to_bf16(wv.lo);                                              \
                const int8 b1 = q4t_i8x16_to_bf16(wv.hi);                                              \
                c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, c0);                            \
                c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, c0);                            \
                c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, c1);                            \
                c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, c1);                            \
                c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a20, b0, c2);                            \
                c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a21, b1, c2);                            \
                c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a30, b0, c3);                            \
                c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a31, b1, c3);                            \
            }                                                                                          \
            if (live1) {                                                                               \
                const uint8 wv = intel_sub_group_block_read8(wt1 + (long)kb * 128);                    \
                const int8 b0 = q4t_i8x16_to_bf16(wv.lo);                                              \
                const int8 b1 = q4t_i8x16_to_bf16(wv.hi);                                              \
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, d0);                            \
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, d0);                            \
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, d1);                            \
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, d1);                            \
                d2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a20, b0, d2);                            \
                d2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a21, b1, d2);                            \
                d3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a30, b0, d3);                            \
                d3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a31, b1, d3);                            \
            }                                                                                          \
        }                                                                                              \
        if (GROUPED) {                                                                                 \
            const float sc0 = sr0[g];                                                                  \
            const float8 sc08 = (float8)(sc0, sc0, sc0, sc0, sc0, sc0, sc0, sc0);                      \
            f0 = fma(c0, sc08, f0); f1 = fma(c1, sc08, f1); f2 = fma(c2, sc08, f2); f3 = fma(c3, sc08, f3); \
            if (live1) {                                                                               \
                const float sc1 = sr1[g];                                                              \
                const float8 sc18 = (float8)(sc1, sc1, sc1, sc1, sc1, sc1, sc1, sc1);                  \
                g0 = fma(d0, sc18, g0); g1 = fma(d1, sc18, g1); g2 = fma(d2, sc18, g2); g3 = fma(d3, sc18, g3); \
            }                                                                                          \
        } else {                                                                                       \
            f0 = c0; f1 = c1; f2 = c2; f3 = c3;                                                        \
            g0 = d0; g1 = d1; g2 = d2; g3 = d3;                                                        \
        }                                                                                              \
    }                                                                                                  \
    const float sc0 = GROUPED ? 1.0f : sr0[0];                                                         \
    const float sc1 = (GROUPED || !live1) ? 1.0f : sr1[0];                                             \
    const int yb = N * 2;                                                                              \
    if (rm0 + 32 <= M) {                                                                               \
        Q4T_PRE_BW(Y, yb, M, f0, sc0, nb0 * 16, rm0,  0);                                              \
        Q4T_PRE_BW(Y, yb, M, f1, sc0, nb0 * 16, rm0,  8);                                              \
        Q4T_PRE_BW(Y, yb, M, f2, sc0, nb0 * 16, rm0, 16);                                              \
        Q4T_PRE_BW(Y, yb, M, f3, sc0, nb0 * 16, rm0, 24);                                              \
        if (live1) {                                                                                   \
            Q4T_PRE_BW(Y, yb, M, g0, sc1, nb1 * 16, rm0,  0);                                          \
            Q4T_PRE_BW(Y, yb, M, g1, sc1, nb1 * 16, rm0,  8);                                          \
            Q4T_PRE_BW(Y, yb, M, g2, sc1, nb1 * 16, rm0, 16);                                          \
            Q4T_PRE_BW(Y, yb, M, g3, sc1, nb1 * 16, rm0, 24);                                          \
        }                                                                                              \
    } else {                                                                                           \
        Q4T_PRE_SC(Y, M, N, f0, sc0, rn0, rm0,  0);                                                    \
        Q4T_PRE_SC(Y, M, N, f1, sc0, rn0, rm0,  8);                                                    \
        Q4T_PRE_SC(Y, M, N, f2, sc0, rn0, rm0, 16);                                                    \
        Q4T_PRE_SC(Y, M, N, f3, sc0, rn0, rm0, 24);                                                    \
        if (live1) {                                                                                   \
            Q4T_PRE_SC(Y, M, N, g0, sc1, rn1, rm0,  0);                                                \
            Q4T_PRE_SC(Y, M, N, g1, sc1, rn1, rm0,  8);                                                \
            Q4T_PRE_SC(Y, M, N, g2, sc1, rn1, rm0, 16);                                                \
            Q4T_PRE_SC(Y, M, N, g3, sc1, rn1, rm0, 24);                                                \
        }                                                                                              \
    }                                                                                                  \
}

#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
DEFINE_Q4T_I8_PREFILL(qwen4_i8_g128_prefill, 1)
#endif // QWEN4_I8_TIERS_DECODE128_ONLY
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
DEFINE_Q4T_I8_PREFILL(qwen4_i8_row_prefill, 0)
#endif // QWEN4_I8_TIERS_DECODE128_ONLY

// -------------------------------------------------------------------------
// 2c. Wave 2B-2: W8A8 Native INT8 DPAS Dense Prefill for int8_had128 (256-GRF, 0-spill)
//     Activations are ALREADY FWHT-128 rotated (Gaussian crest factor ~3.2x -> zero outliers) and
//     quantized via fused_fwht128_actq / qwen4_actq8_rows into [M, K] INT8 + [M] FP32 scale.
//     W_vnni ([N/16, K/32, 128] uint32) is ALREADY in exact i8_i8_matrix_mad_k32 B-operand layout!
//     Tile: 128M x 256N per WG (16 SGs = 2M x 8N, each SG = 64M x 32N, 16 int8 accumulators): half the
//     L2->L1 bytes per MAC of a 64M x 128N WG. W blocks are register-prefetched one k32 step ahead
//     (ping-pong, no loop-carried copies). Xi8 is loaded once per k64 step as two 32-row x 64-byte tiles
//     (2D block array length 2): every row read covers a full 64-byte line, where two 32-byte-wide k32
//     tiles each touched half of the same lines. The Xi8 tiles are loaded in the step that consumes them,
//     behind an L1 prefetch 4 k32 steps ahead. PANEL_N=4 WG columns (1024 N) per L2 swizzle panel.
//     Grid: (ceil(N / 256), ceil(M / 128), 1), Local: (256, 1, 1). K % 64 == 0, N % 16 == 0.
// -------------------------------------------------------------------------
typedef ushort q4t_ushort64 __attribute__((ext_vector_type(64)));
#if !defined(XE_TARGET_DG2)
q4t_ushort64 __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif

#if !defined(XE_TARGET_DG2) && !defined(QWEN4_I8_TIERS_DECODE128_ONLY) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_row_w8a8_prefill(
    global const char*   restrict Xi8,    // [M, K] INT8 (FWHT-128 rotated & actq8'd)
    global const float*  restrict Sx,     // [M] FP32 per-row activation scale
    global const uint*   restrict W_vnni, // [N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,   // [N] FP32 per-row weight scale
    global ushort*       restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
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
    const int nb0    = wg_x * 16 + (sg & 7) * 2;
    const int nb1    = nb0 + 1;
    const int rn0    = nb0 * 16 + lane;
    const int rn1    = nb1 * 16 + lane;
    const bool live1 = (nb1 * 16 < N);
    if (nb0 * 16 >= N || rm0 >= M) return;

    const int kb_tot = K >> 5;
    global const uint* wt0 = W_vnni + (long)nb0 * kb_tot * 128;
    global const uint* wt1 = live1 ? (W_vnni + (long)nb1 * kb_tot * 128) : wt0;

    // Initial prefetch of kb=0 and kb=2 before K-loop (eliminates cold-start stalls on short K=512 sh_down)
    if ((sg & 7) == 0) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(0, rm0));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(0, rm0 + 32));
        if (2 < kb_tot) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(32, rm0));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(32, rm0 + 32));
        }
    }
    if ((sg >> 3) == 0) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, 0));
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, 0));
        if (2 < kb_tot) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, 16));
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, 16));
        }
    }

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);   // col block 0, rows  0..31
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);   // col block 0, rows 32..63
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);   // col block 1, rows  0..31
    int8 d4 = (int8)(0), d5 = (int8)(0), d6 = (int8)(0), d7 = (int8)(0);   // col block 1, rows 32..63

    #define W8_LDB(WT, KB) as_int8(intel_sub_group_block_read8((WT) + (long)(KB) * 128))
    // 32 rows x k64: elements 0..31 are the k32 step KB, elements 32..63 the step KB + 1 (one row per element).
    #define W8_LDX(KB, ROW) \
        __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Xi8, K - 1, M - 1, K - 1, (int2)((KB) * 16, (ROW)))
    #define W8_MM(XB, RB, B0, B1, C, D) { \
        const short8 _a = as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, 8 * (RB) + 2, \
                                    8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)); \
        C = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, C); \
        D = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, D); }
    // One k32 step of one 32-row chunk: 8-row blocks RB0..RB0+3 of XB (RB0 = 0: step KB, RB0 = 4: step KB + 1).
    #define W8_GRP(XB, RB0, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) \
        W8_MM(XB, (RB0) + 0, B0, B1, A0, E0); W8_MM(XB, (RB0) + 1, B0, B1, A1, E1); \
        W8_MM(XB, (RB0) + 2, B0, B1, A2, E2); W8_MM(XB, (RB0) + 3, B0, B1, A3, E3);

    int8 ba0 = W8_LDB(wt0, 0), ba1 = W8_LDB(wt1, 0);
    for (int kb = 0; kb < kb_tot; kb += 2) {
        if (kb + 4 < kb_tot) {
            if ((sg & 7) == 0) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)((kb + 4) * 16, rm0));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)((kb + 4) * 16, rm0 + 32));
            }
            if ((sg >> 3) == 0) {
                // A column block's W is [K/32 x 512 B] contiguous: view it as 64-byte rows, 8 rows per k32 block.
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt0, 64, kb_tot * 8, 64, (int2)(0, (kb + 4) * 8));
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)wt1, 64, kb_tot * 8, 64, (int2)(0, (kb + 4) * 8));
            }
        }
        const q4t_ushort64 x0 = W8_LDX(kb, rm0);
        const q4t_ushort64 x1 = W8_LDX(kb, rm0 + 32);
        // Start x0 DPAS immediately while x1 finishes arriving; hide bb0/bb1 loads behind x1 DPAS.
        W8_GRP(x0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);
        const int8 bb0 = W8_LDB(wt0, kb + 1), bb1 = W8_LDB(wt1, kb + 1);
        W8_GRP(x1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);
        const int kn = min(kb + 2, kb_tot - 2);   // stay inside this column block's W on the last step
        ba0 = W8_LDB(wt0, kn); ba1 = W8_LDB(wt1, kn);
        W8_GRP(x0, 4, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        W8_GRP(x1, 4, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }
    #undef W8_GRP
    #undef W8_MM
    #undef W8_LDX
    #undef W8_LDB

    const float sc0 = W_sc[rn0];
    const float sc1 = live1 ? W_sc[rn1] : 0.0f;
    const int yb = N * 2;
    if (rm0 + 64 <= M) {
        #define Q4T_W8_ST2_FULL(C, D, ROFF) { \
            const float8 _sxv = vload8(0, Sx + rm0 + (ROFF)); \
            ushort _ob0[8], _ob1[8]; \
            vstore8(intel_convert_bfloat168_as_ushort8(convert_float8(C) * _sxv * sc0), 0, _ob0); \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, yb, M, yb, (int2)(nb0 * 16, rm0 + (ROFF)), _ob0); \
            if (live1) { \
                vstore8(intel_convert_bfloat168_as_ushort8(convert_float8(D) * _sxv * sc1), 0, _ob1); \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y, yb, M, yb, (int2)(nb1 * 16, rm0 + (ROFF)), _ob1); \
            } \
        }
        Q4T_W8_ST2_FULL(c0, d0,  0); Q4T_W8_ST2_FULL(c1, d1,  8); Q4T_W8_ST2_FULL(c2, d2, 16); Q4T_W8_ST2_FULL(c3, d3, 24);
        Q4T_W8_ST2_FULL(c4, d4, 32); Q4T_W8_ST2_FULL(c5, d5, 40); Q4T_W8_ST2_FULL(c6, d6, 48); Q4T_W8_ST2_FULL(c7, d7, 56);
        #undef Q4T_W8_ST2_FULL
    } else {
        #define Q4T_W8_ST2_TAIL(C, D, ROFF) if (rm0 + (ROFF) < M) { \
            for (int _r = 0; _r < 8; ++_r) { \
                const int _gm = rm0 + (ROFF) + _r; \
                if (_gm < M) { \
                    const float _sx = Sx[_gm]; \
                    Y[(long)_gm * N + rn0] = q4t_f32_to_bf16((float)(C)[_r] * _sx * sc0); \
                    if (live1) Y[(long)_gm * N + rn1] = q4t_f32_to_bf16((float)(D)[_r] * _sx * sc1); \
                } \
            } \
        }
        Q4T_W8_ST2_TAIL(c0, d0,  0); Q4T_W8_ST2_TAIL(c1, d1,  8); Q4T_W8_ST2_TAIL(c2, d2, 16); Q4T_W8_ST2_TAIL(c3, d3, 24);
        Q4T_W8_ST2_TAIL(c4, d4, 32); Q4T_W8_ST2_TAIL(c5, d5, 40); Q4T_W8_ST2_TAIL(c6, d6, 48); Q4T_W8_ST2_TAIL(c7, d7, 56);
        #undef Q4T_W8_ST2_TAIL
    }
}
#endif // !XE_TARGET_DG2 && !QWEN4_I8_TIERS_DECODE128_ONLY
#undef DEFINE_Q4T_I8_PREFILL

// -------------------------------------------------------------------------
// 4. VNNI Coalesced Routed MoE Decode, M = 1..8, top_k experts (<= 16; 8 or 10), int8_g128 (128-GRF, 0-spill)
//   mode 0 (gate_up + SiLU*up):  Grid: (ceil(I / 16), P), Local: (64, 1, 1), P = M * top_k.
//   mode 1 (down + weighted reduce + shared add): Grid: (ceil(N / 16), M), Local: (16 * top_k, 1, 1) = 128 for top_k = 8.
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_moe_decode(
    global const ushort* restrict X,        // mode 0: [M, K], mode 1: [P, K] BF16
    global const uint*   restrict W_vnni,   // [E, N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,     // [E, N, K/128] FP32
    global const int*    restrict Ids,      // mode 0: [P], mode 1: [M, top_k]
    global const float*  restrict Weights,  // [M, top_k] routing weights (mode 1)
    global const ushort* restrict ShOut,    // [M, N] shared-expert output (mode 1)
    global const float*  restrict ShGate,   // [M] shared-expert gate (mode 1)
    global ushort*       restrict Out,      // mode 0: [P, I] BF16, mode 1: [M, N] BF16
    const int M,
    const int N,
    const int K,
    const int E,
    const int top_k,
    const int mode
) {
    const int lane   = (int)get_sub_group_local_id();
    const int G      = K >> 7;
    const int nb_tot = N >> 4;
    const int kb_tot = K >> 5;
    const long exp_stride = (long)nb_tot * kb_tot * 128;
    local float slm[4][2][16];
    local float slm_exp[Q4_TOPK_MAX][16];

    if (mode == 0) {
        const int nb_g  = (int)get_group_id(0);
        const int p     = (int)get_group_id(1);
        const int sg    = (int)get_sub_group_id(); // 0..3
        const int I     = N >> 1;
        const int nb_u  = (I >> 4) + nb_g;
        const int col_g = nb_g * 16 + lane;
        const int col_u = I + col_g;
        const int e     = Ids[p];
        if (nb_g * 16 >= I) return;
        if (e < 0 || e >= E) {
            if (sg == 0) Out[(long)p * I + col_g] = (ushort)0;
            return;
        }
        global const ushort* xr  = X + (long)(p / top_k) * K;
        global const uint*   we  = W_vnni + (long)e * exp_stride;
        global const uint*   wgt = we + (long)nb_g * kb_tot * 128;
        global const uint*   wut = we + (long)nb_u * kb_tot * 128;
        global const float*  sgr = W_sc + ((long)e * N + col_g) * G;
        global const float*  sur = W_sc + ((long)e * N + col_u) * G;
        float yg = 0.0f, yu = 0.0f;
        for (int g = sg; g < G; g += 4) {
            float8 cg = (float8)(0.0f), cu = (float8)(0.0f);
            const int k0 = g << 7;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kb = (g << 2) + s;
                const int k  = k0 + s * 32;
                const uint8 vg = intel_sub_group_block_read8(wgt + (long)kb * 128);
                const uint8 vu = intel_sub_group_block_read8(wut + (long)kb * 128);
                const short8 a0 = (short8)((short)xr[k + lane], 0, 0, 0, 0, 0, 0, 0);
                const short8 a1 = (short8)((short)xr[k + 16 + lane], 0, 0, 0, 0, 0, 0, 0);
                cg = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(vg.lo), cg);
                cu = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(vu.lo), cu);
                cg = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(vg.hi), cg);
                cu = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(vu.hi), cu);
            }
            yg = fma(cg.s0, sgr[g], yg);
            yu = fma(cu.s0, sur[g], yu);
        }
        slm[sg][0][lane] = yg;
        slm[sg][1][lane] = yu;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float tg = slm[0][0][lane] + slm[1][0][lane] + slm[2][0][lane] + slm[3][0][lane];
            const float tu = slm[0][1][lane] + slm[1][1][lane] + slm[2][1][lane] + slm[3][1][lane];
            const float g  = q4t_bf16_to_f32(q4t_f32_to_bf16(tg));
            const float u  = q4t_bf16_to_f32(q4t_f32_to_bf16(tu));
            Out[(long)p * I + col_g] = q4t_f32_to_bf16((g / (1.0f + exp(-g))) * u);
        }
        return;
    }

    const int nb  = (int)get_group_id(0);
    const int m   = (int)get_group_id(1);
    const int j   = (int)get_sub_group_id(); // expert slot 0..top_k-1 (Local = 16 * top_k)
    const int col = nb * 16 + lane;
    if (nb * 16 >= N) return;
    const int p   = m * top_k + j;
    const int e   = (j < top_k && m < M) ? Ids[p] : -1;
    float val = 0.0f;
    if (e >= 0 && e < E) {
        global const ushort* xr  = X + (long)p * K;
        global const uint*   wdt = W_vnni + (long)e * exp_stride + (long)nb * kb_tot * 128;
        global const float*  sd  = W_sc + ((long)e * N + col) * G;
        float y = 0.0f;
        for (int g = 0; g < G; ++g) {
            float8 c = (float8)(0.0f);
            const int k0 = g << 7;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kb = (g << 2) + s;
                const int k  = k0 + s * 32;
                const uint8 vd = intel_sub_group_block_read8(wdt + (long)kb * 128);
                const short8 a0 = (short8)((short)xr[k + lane], 0, 0, 0, 0, 0, 0, 0);
                const short8 a1 = (short8)((short)xr[k + 16 + lane], 0, 0, 0, 0, 0, 0, 0);
                c = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(vd.lo), c);
                c = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(vd.hi), c);
            }
            y = fma(c.s0, sd[g], y);
        }
        val = q4t_bf16_to_f32(q4t_f32_to_bf16(y)) * Weights[p];
    }
    slm_exp[j][lane] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j == 0) {
        // Fixed left-to-right expert order (identical to the unrolled 8-term chain when top_k == 8).
        float sum = slm_exp[0][lane];
        for (int k = 1; k < top_k; ++k) sum += slm_exp[k][lane];
        const float sh = q4t_bf16_to_f32(ShOut[(long)m * N + col]) * ShGate[m];
        Out[(long)m * N + col] = q4t_f32_to_bf16(sum + sh);
    }
}

#define Q4T_PAIR(R) ((Perm != 0) ? Perm[start + (R)] : (start + (R)))

// -------------------------------------------------------------------------
// 5. VNNI Coalesced Routed MoE Prefill GEMM, M > 8, int8_g128 (256-GRF, 0-spill)
//   Grid: (NTiles * ceil(N / 128), 1), Local: (128, 1, 1): 8 sub-groups x 16 cols, 64 rows each.
// -------------------------------------------------------------------------
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_moe_prefill(
    global const ushort* restrict X,
    global const uint*   restrict W_vnni,  // [E, N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,    // [E, N, K/128] FP32
    global const int*    restrict Perm,
    global const int*    restrict Tiles,
    global const int*    restrict NTiles,
    global ushort*       restrict C,
    const int N,
    const int K,
    const int E,
    const int X_shift
) {
    const int NS    = (N + 127) >> 7;
    const int wg    = (int)get_group_id(0);
    const int tile  = wg / NS;
    if (tile >= NTiles[0]) return;
    const int wg_nb0 = (wg - tile * NS) * 8;
    const int lid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int nb     = wg_nb0 + sg;
    const bool live  = (nb * 16 < N);
    if (wg_nb0 * 16 >= N) return;
    const int col    = nb * 16 + lane;
    const int e      = Tiles[3 * tile + 0];
    const int start  = Tiles[3 * tile + 1];
    const int len    = Tiles[3 * tile + 2];
    if (e < 0 || e >= E) {
        if (live) {
            for (int r = 0; r < len; ++r) {
                C[(long)Q4T_PAIR(r) * N + col] = (ushort)0;
            }
        }
        return;
    }

    const int nb_tot = N >> 4;
    const int kb_tot = K >> 5;
    global const uint*  wt = W_vnni + ((long)e * nb_tot + nb) * kb_tot * 128;
    global const float* sb = W_sc + ((long)e * N + col) * (K >> 7);

    local ushort A_slm[64][128];

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f);
    for (int g = 0; g < (K >> 7); ++g) {
        for (int i = lid; i < 64 * 16; i += 128) {
            const int r  = i >> 4;
            const int c8 = i & 15;
            uint4 v = (uint4)(0u);
            if (r < len) {
                v = ((global const uint4*)(X + (long)(Q4T_PAIR(r) >> X_shift) * K + (g << 7)))[c8];
            }
            ((local uint4*)&A_slm[r][0])[c8] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
        float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);
        if (live) {
            #define Q4T_ROW(ROFF, KK) (short)A_slm[(ROFF)][(KK) + lane]
            #define Q4T_DPAS(C, ROFF, KK, B)                                                              \
                C = intel_sub_group_bf16_bf16_matrix_mad_k16(                                             \
                    (short8)(Q4T_ROW(ROFF, KK), Q4T_ROW((ROFF)+1, KK), Q4T_ROW((ROFF)+2, KK),             \
                             Q4T_ROW((ROFF)+3, KK), Q4T_ROW((ROFF)+4, KK), Q4T_ROW((ROFF)+5, KK),         \
                             Q4T_ROW((ROFF)+6, KK), Q4T_ROW((ROFF)+7, KK)), B, C)
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint8 wv = intel_sub_group_block_read8(wt + (long)((g << 2) + s) * 128);
                const int kk0 = s * 32;
                const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
                Q4T_DPAS(c0,  0, kk0, b0); Q4T_DPAS(c1,  8, kk0, b0);
                Q4T_DPAS(c2, 16, kk0, b0); Q4T_DPAS(c3, 24, kk0, b0);
                Q4T_DPAS(c4, 32, kk0, b0); Q4T_DPAS(c5, 40, kk0, b0);
                Q4T_DPAS(c6, 48, kk0, b0); Q4T_DPAS(c7, 56, kk0, b0);
                const int kk1 = kk0 + 16;
                const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
                Q4T_DPAS(c0,  0, kk1, b1); Q4T_DPAS(c1,  8, kk1, b1);
                Q4T_DPAS(c2, 16, kk1, b1); Q4T_DPAS(c3, 24, kk1, b1);
                Q4T_DPAS(c4, 32, kk1, b1); Q4T_DPAS(c5, 40, kk1, b1);
                Q4T_DPAS(c6, 48, kk1, b1); Q4T_DPAS(c7, 56, kk1, b1);
            }
            #undef Q4T_DPAS
            #undef Q4T_ROW
            const float sc = sb[g];
            const float8 sc8 = (float8)(sc, sc, sc, sc, sc, sc, sc, sc);
            f0 = fma(c0, sc8, f0); f1 = fma(c1, sc8, f1); f2 = fma(c2, sc8, f2); f3 = fma(c3, sc8, f3);
            f4 = fma(c4, sc8, f4); f5 = fma(c5, sc8, f5); f6 = fma(c6, sc8, f6); f7 = fma(c7, sc8, f7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (live) {
        #define Q4T_STORE(FV, ROFF) {                                                                     \
            _Pragma("unroll")                                                                             \
            for (int r = 0; r < 8; ++r) {                                                                 \
                if ((ROFF) + r < len) C[(long)Q4T_PAIR((ROFF) + r) * N + col] = q4t_f32_to_bf16((FV)[r]); \
            }                                                                                             \
        }
        Q4T_STORE(f0,  0) Q4T_STORE(f1,  8) Q4T_STORE(f2, 16) Q4T_STORE(f3, 24)
        Q4T_STORE(f4, 32) Q4T_STORE(f5, 40) Q4T_STORE(f6, 48) Q4T_STORE(f7, 56)
        #undef Q4T_STORE
    }
}
#endif // QWEN4_I8_TIERS_DECODE128_ONLY
#undef Q4T_PAIR

// -------------------------------------------------------------------------
// 5b. Wave 2B: Zero-SLM, Zero-Barrier, len-Guarded Tile128 VNNI INT8 MoE Prefill (256-GRF, 0-spill!)
//     Reads contiguous sorted BF16 X ([P, K]) directly via 32r16x2c (ZERO SLM, ZERO barriers!).
//     Processes up to 128 tokens in 64-row register blocks (W_vnni per WG is only 64-256 KiB -> 100% L1/L2 hit on 2nd half!).
//     Grid: (NTiles * ceil(N / 128), 1, 1), Local: (128, 1, 1) [8 SGs x 16N = 128N].
// -------------------------------------------------------------------------
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_moe_prefill_tile128(
    global const ushort* restrict X,      // [P, K] BF16 (contiguous sorted by Perm)
    global const uint*   restrict W_vnni, // [E, N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,   // [E, N, K/128] FP32
    global const int*    restrict Perm,   // [P] or 0 (contiguous write when 0)
    global const int*    restrict Tiles,  // [NTiles, 3] (e, start, len<=128)
    global const int*    restrict NTiles,
    global ushort*       restrict C,      // [P, N] BF16
    const int P,
    const int N,
    const int K,
    const int E
) {
    const int NS     = (N + 127) >> 7;
    const int wg     = (int)get_group_id(0);
    const int tile   = wg / NS;
    if (tile >= NTiles[0]) return;
    const int wg_nb0 = (wg - tile * NS) * 8;
    const int sg     = (int)get_sub_group_id();    // 0..7
    const int lane   = (int)get_sub_group_local_id();
    const int nb     = wg_nb0 + sg;
    if (nb * 16 >= N) return;
    const int col    = nb * 16 + lane;
    const int e      = Tiles[3 * tile + 0];
    const int start  = Tiles[3 * tile + 1];
    const int len    = Tiles[3 * tile + 2];
    if (e < 0 || e >= E) {
        for (int r = 0; r < len; ++r) {
            long dr = (Perm != 0) ? (long)Perm[start + r] : (long)(start + r);
            C[dr * N + col] = (ushort)0;
        }
        return;
    }

    const int nb_tot = N >> 4;
    const int kb_tot = K >> 5;
    const int G      = K >> 7;
    const int xb     = K * 2;
    const int cb     = N * 2;
    global const uint*  wt = W_vnni + ((long)e * nb_tot + nb) * kb_tot * 128;
    global const float* sb = W_sc + ((long)e * N + col) * G;

    __attribute__((opencl_unroll_hint(1)))
    for (int base = 0; base < len; base += 64) {
        const int hlen = min(64, len - base);
        const int r0   = start + base;
        float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
        float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f);

        for (int g = 0; g < G; ++g) {
            float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
            float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);
            __attribute__((opencl_unroll_hint(1)))
            for (int s = 0; s < 4; ++s) {
                const int kb = (g << 2) + s;
                const int k0 = kb << 5;
                if (kb + 2 < kb_tot) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X, xb, P, xb, (int2)((kb + 2) << 5, r0));
                }
                const uint8 wv = intel_sub_group_block_read8(wt + (long)kb * 128);
                const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
                const int8 b1 = q4t_i8x16_to_bf16(wv.hi);

                ushort ab[64];
                intel_sub_group_2d_block_read_16b_32r16x2c((global void*)X, xb, P, xb, (int2)(k0, r0), ab);
                c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 0])), b0, c0);
                c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[32])), b1, c0);
                if (hlen > 8) {
                    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 8])), b0, c1);
                    c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[40])), b1, c1);
                }
                if (hlen > 16) {
                    c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[16])), b0, c2);
                    c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[48])), b1, c2);
                }
                if (hlen > 24) {
                    c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[24])), b0, c3);
                    c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[56])), b1, c3);
                }
                if (hlen > 32) {
                    intel_sub_group_2d_block_read_16b_32r16x2c((global void*)X, xb, P, xb, (int2)(k0, r0 + 32), ab);
                    c4 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 0])), b0, c4);
                    c4 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[32])), b1, c4);
                    if (hlen > 40) {
                        c5 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 8])), b0, c5);
                        c5 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[40])), b1, c5);
                    }
                    if (hlen > 48) {
                        c6 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[16])), b0, c6);
                        c6 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[48])), b1, c6);
                    }
                    if (hlen > 56) {
                        c7 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[24])), b0, c7);
                        c7 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[56])), b1, c7);
                    }
                }
            }
            const float sc = sb[g];
            const float8 sc8 = (float8)(sc, sc, sc, sc, sc, sc, sc, sc);
            f0 = fma(c0, sc8, f0); f1 = fma(c1, sc8, f1); f2 = fma(c2, sc8, f2); f3 = fma(c3, sc8, f3);
            if (hlen > 32) {
                f4 = fma(c4, sc8, f4); f5 = fma(c5, sc8, f5); f6 = fma(c6, sc8, f6); f7 = fma(c7, sc8, f7);
            }
        }

        if (Perm == 0) {
            ushort ob[8];
            #define Q4T_I8M_BW(FV, ROFF) { \
                if ((ROFF) + 8 <= hlen) { \
                    _Pragma("unroll") \
                    for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16((FV)[r]); \
                    intel_sub_group_2d_block_write_16b_8r16x1c((global void*)C, cb, P, cb, (int2)(nb * 16, r0 + (ROFF)), ob); \
                } else { \
                    for (int r = 0; r < 8; ++r) { int rr = (ROFF) + r; if (rr < hlen) C[(long)(r0 + rr) * N + col] = q4t_f32_to_bf16((FV)[r]); } \
                } \
            }
            Q4T_I8M_BW(f0,  0); if (hlen >  8) Q4T_I8M_BW(f1,  8);
            if (hlen > 16) Q4T_I8M_BW(f2, 16); if (hlen > 24) Q4T_I8M_BW(f3, 24);
            if (hlen > 32) { Q4T_I8M_BW(f4, 32); if (hlen > 40) Q4T_I8M_BW(f5, 40); if (hlen > 48) Q4T_I8M_BW(f6, 48); if (hlen > 56) Q4T_I8M_BW(f7, 56); }
            #undef Q4T_I8M_BW
        } else {
            #define Q4T_I8M_SC(FV, ROFF) { \
                for (int r = 0; r < 8; ++r) { \
                    int rr = (ROFF) + r; \
                    if (rr < hlen) C[(long)Perm[r0 + rr] * N + col] = q4t_f32_to_bf16((FV)[r]); \
                } \
            }
            Q4T_I8M_SC(f0,  0); if (hlen >  8) Q4T_I8M_SC(f1,  8);
            if (hlen > 16) Q4T_I8M_SC(f2, 16); if (hlen > 24) Q4T_I8M_SC(f3, 24);
            if (hlen > 32) { Q4T_I8M_SC(f4, 32); if (hlen > 40) Q4T_I8M_SC(f5, 40); if (hlen > 48) Q4T_I8M_SC(f6, 48); if (hlen > 56) Q4T_I8M_SC(f7, 56); }
            #undef Q4T_I8M_SC
        }
    }
}
#endif // QWEN4_I8_TIERS_DECODE128_ONLY

// -------------------------------------------------------------------------
// 6. W8A16 Per-Row VNNI LM-Head + Fused Argmax, M = 1..8 (128-GRF, 0-spill)
// DG2 replaces this kernel with the native SG8 body in dg2_lmh_sg8.h.
//    Activations stay lossless BF16 (eliminates W8A8 actq8 outlier crushing -> -84% RMSE,
//    +2.4% WT2 Top-1, -19% KL) while weights stay standard per-row INT8 VNNI [V/16, H/32, 128]
//    + [V] FP32 scales: 0 extra VRAM, 0 extra scale DRAM reads, 100% DFlash-2 compatible!
//    Grid: (ceil(V / 128), 1, 1), Local: (128, 1, 1): 8 sub-groups x 16 vocab cols each.
//    M-invariant for M = 1..8: each row r is an independent DPAS chain over kb = 0..H/32-1.
// -------------------------------------------------------------------------
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_lm_head_row_w8a16(
    global const ushort* restrict X_bf16,     // [M, H] BF16 (lossless!)
    global const uint*   restrict W_vnni,     // [V/16, H/32, 128] uint32 VNNI
    global const float*  restrict W_sc,       // [V] FP32 per-row scales
    global float*        restrict logits_out, // [M, V] FP32
    global float*        restrict wg_max_val, // [M, num_wg] FP32
    global int*          restrict wg_max_idx, // [M, num_wg] I32
    const int M,
    const int V,
    const int H
) {
    const int wgid   = (int)get_group_id(0);
    const int num_wg = (int)get_num_groups(0);
    const int lid    = (int)get_local_id(0);
    const int sg     = lid >> 4;   // 0..7
    const int lane   = lid & 15;
    const int nb     = wgid * 8 + sg;
    const int v      = nb * 16 + lane;
    const int kb_tot = H >> 5;     // H / 32 (64 for H=2048)

    local float slm_val[8][8];
    local int   slm_idx[8][8];

    float8 acc = (float8)(0.0f);
    if (nb * 16 < V) {
        global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
        if (M == 1) {
            for (int kb = 0; kb < kb_tot; ++kb) {
                const uint8 wv = intel_sub_group_block_read8(wt + (long)kb * 128);
                const int k = kb << 5;
                const short8 a0 = (short8)((short)X_bf16[k + lane],      0, 0, 0, 0, 0, 0, 0);
                const short8 a1 = (short8)((short)X_bf16[k + 16 + lane], 0, 0, 0, 0, 0, 0, 0);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(wv.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(wv.hi), acc);
            }
            const float sc = (v < V) ? W_sc[v] : 0.0f;
            acc.s0 *= sc;
        } else {
            const int xb = H * 2;
            for (int kb = 0; kb < kb_tot; ++kb) {
                const uint8 wv = intel_sub_group_block_read8(wt + (long)kb * 128);
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb,
                                                          (int2)(kb << 5, 0), ab);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), q4t_i8x16_to_bf16(wv.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), q4t_i8x16_to_bf16(wv.hi), acc);
            }
            const float sc = (v < V) ? W_sc[v] : 0.0f;
            acc *= (float8)(sc, sc, sc, sc, sc, sc, sc, sc);
        }
    }

    for (int r = 0; r < M; ++r) {
        const float lg = (v < V) ? acc[r] : -1e30f;
        if (v < V) logits_out[(long)r * V + v] = lg;
        const float smax = sub_group_reduce_max(lg);
        const int cand = (lg == smax && v < V) ? v : V;
        const int best_v = sub_group_reduce_min(cand);
        if (lane == 0) {
            slm_val[r][sg] = smax;
            slm_idx[r][sg] = best_v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane < M) {
        const int r = lane;
        float bval = slm_val[r][0];
        int bidx = slm_idx[r][0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            const float vv = slm_val[r][i];
            const int   ii = slm_idx[r][i];
            if (vv > bval || (vv == bval && ii < bidx)) { bval = vv; bidx = ii; }
        }
        wg_max_val[(long)r * num_wg + wgid] = bval;
        wg_max_idx[(long)r * num_wg + wgid] = bidx;
    }
}

#endif // !XE_TARGET_DG2

// 8. W8A16 VNNI Hyper-Connection (HC) Kernels — lossless BF16 activations x per-row INT8 weights!
//    Eliminates the W8A8 actq8 quantization error (~80% of runtime-vs-sim KL gap) at 0 extra VRAM
//    and 2x lower HC weight bandwidth than BF16 HC, while keeping Split-K4 L2 handoff, fused
//    rot_out FWHT128, fused TP=2 all-reduce compatibility, and 0 register spills on bmg_g21 & bmg_g31.
// -------------------------------------------------------------------------

// 8a. Decode (M<=8) W8A16 VNNI HC Down Proj + SiLU + Inj Finalize (Split-K4, 128-GRF, 0-spill)
//     Grid: (4 * (N/16), 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a16_dec_sk(
    global const ushort* restrict X_bf16,      // [M, 8192] BF16 (d_hc_norm_)
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict W_sc,        // [N] FP32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj,
    global uint* restrict tp_epoch_bump,
    global float* part_buf,                    // [N/16, 16, 8, 16] FP32 scratch
    global uint*  cnt                          // [N/16] arrival counters
) {
    const int gid  = (int)get_group_id(0);
    const int nb   = gid >> 2;
    const int s    = gid & 3;   // stream 0..3
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;  // 0..15
    const int lane = lid & 15;
    const int sk   = sg >> 2;   // 0..3
    const int q    = sg & 3;    // 0..3
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            long b = (long)m * 16 + lane;
            float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    const int k32_tot = K >> 5;
    const int k32_str = K >> 7;        // 64 VNNI tiles per 2048-elem stream
    const int kb_s0   = s * k32_str;
    const int xb      = K * 2;
    global const uint* w_nb = W_vnni + (long)nb * k32_tot * 128;

    float8 acc = (float8)(0.0f);
    if (M == 1) {
        for (int t = sk + 4 * q; t < k32_str; t += 16) {
            const int kb = kb_s0 + t;
            const int k0 = kb << 5;
            const uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb * 128);
            const short8 a0 = (short8)((short)X_bf16[k0 + lane],      0, 0, 0, 0, 0, 0, 0);
            const short8 a1 = (short8)((short)X_bf16[k0 + 16 + lane], 0, 0, 0, 0, 0, 0, 0);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(wv.lo), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(wv.hi), acc);
        }
    } else {
        for (int t = sk + 4 * q; t < k32_str; t += 16) {
            const int kb = kb_s0 + t;
            const int k0 = kb << 5;
            const uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb * 128);
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(k0, 0), ab);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), q4t_i8x16_to_bf16(wv.lo), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), q4t_i8x16_to_bf16(wv.hi), acc);
        }
    }

    local float s_acc[4][4][8][16]; // [sk][q][r][lane], 8 KiB
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[sk][q][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    global float* pb = part_buf + (long)nb * 2048;
    if (q == 0) {
        for (int r = 0; r < M; ++r) {
            pb[((s * 4 + sk) * 8 + r) * 16 + lane] =
                s_acc[sk][0][r][lane] + s_acc[sk][1][r][lane] +
                s_acc[sk][2][r][lane] + s_acc[sk][3][r][lane];
        }
    }

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + nb), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    if (sg == 0) {
        const int col = nb * 16 + lane;
        if (col < N) {
            const float sc = W_sc[col] * 0.25f;
            for (int r = 0; r < M; ++r) {
                float sum = 0.0f;
                #pragma unroll
                for (int g = 0; g < 16; ++g) sum += pb[(g * 8 + r) * 16 + lane];
                const float x = sum * sc;
                Y_lr[(long)r * N + col] = q4t_f32_to_bf16(x / (1.0f + exp(-x)));
            }
        }
    }
}

// 8b. Decode (M<=8) W8A16 VNNI HC Up Proj + Fused Sigmoid-Gate 4-Stream Mix + Optional FWHT128 Rot (128-GRF, 0-spill)
//     Grid: (H/16, 1, 1), Local: (64, 1, 1) [4 SGs = 1 SG per stream s=0..3]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_dec_f(
    global const ushort* restrict Y_lr,      // [M, K_lr] BF16
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*                mixed_out, // [M, H] BF16
    const int M,
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [M, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int nb_h = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int s    = lid >> 4; // stream 0..3
    const int lane = lid & 15;
    const int d    = nb_h * 16 + lane;
    const int h16  = H >> 4;
    const int nb   = s * h16 + nb_h;

    local ushort A_slm[8][320];     // 5 KiB BF16 Y_lr cache (no actq8!); K_lr <= 320
    local float  mix_slm[4][8][16]; // 2 KiB

    // Each work-item caches 4 contiguous low-rank elements per 256-wide pass (K_lr = 256: one pass; 320: two).
    for (int base = lid * 4; base < K_lr; base += 256) {
        for (int r = 0; r < M; ++r) {
            global const ushort* yr = Y_lr + (long)r * K_lr;
            A_slm[r][base + 0] = yr[base + 0];
            A_slm[r][base + 1] = yr[base + 1];
            A_slm[r][base + 2] = yr[base + 2];
            A_slm[r][base + 3] = yr[base + 3];
        }
        for (int r = M; r < 8; ++r) {
            A_slm[r][base + 0] = 0;
            A_slm[r][base + 1] = 0;
            A_slm[r][base + 2] = 0;
            A_slm[r][base + 3] = 0;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int nkb = K_lr >> 5;      // 8 (256) or 10 (320) VNNI tiles
    global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;
    float8 acc = (float8)(0.0f);
    #define Q4T_UP_DEC_KB(KB) { \
        const uint8 wv = intel_sub_group_block_read8(w_nb + (long)(KB) * 128); \
        const int k0 = (KB) * 32 + lane; \
        const int k1 = k0 + 16; \
        const short8 a0 = (short8)( \
            (short)A_slm[0][k0], (short)A_slm[1][k0], (short)A_slm[2][k0], (short)A_slm[3][k0], \
            (short)A_slm[4][k0], (short)A_slm[5][k0], (short)A_slm[6][k0], (short)A_slm[7][k0]); \
        const short8 a1 = (short8)( \
            (short)A_slm[0][k1], (short)A_slm[1][k1], (short)A_slm[2][k1], (short)A_slm[3][k1], \
            (short)A_slm[4][k1], (short)A_slm[5][k1], (short)A_slm[6][k1], (short)A_slm[7][k1]); \
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(wv.lo), acc); \
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(wv.hi), acc); \
    }
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) Q4T_UP_DEC_KB(kb)
    for (int kb = 8; kb < nkb; ++kb) Q4T_UP_DEC_KB(kb)
    #undef Q4T_UP_DEC_KB

    const int col_s = s * H + d;
    const float wsc = (d < H) ? W_up_sc[col_s] : 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float val = 0.0f;
        if (r < M && d < H) {
            const float u = acc[r] * wsc;
            const float g = 1.0f / (1.0f + native_exp(-u));
            val = g * q4t_bf16_to_f32(hn[(long)r * (4 * H) + col_s]);
        }
        mix_slm[s][r][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (s == 0 && d < H) {
        for (int r = 0; r < M; ++r) {
            const float tot = mix_slm[0][r][lane] + mix_slm[1][r][lane] +
                              mix_slm[2][r][lane] + mix_slm[3][r][lane];
            mixed_out[(long)r * H + d] = q4t_f32_to_bf16(tot * 0.25f);
        }
    }
    if (rot_out == 0) return;

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (nb_h >> 3)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 7u) == 7u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (nb_h >> 3) << 7;
    for (int r = s; r < M; r += 4) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[(long)r * H + k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[(long)r * H + base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// 8c. Wave 2B: Prefill (M>8) W8A16 VNNI HC Down Proj + SiLU (32M x 64N, SLM Split-K=4, 256-GRF, 0-spill)
//     128 WGs at M=1024 (100% occupancy), 1x 32r16x2c X load shared across 2 N-blocks + PF=2!
//     Track 2: the two W tiles are prefetched to L1 two k-steps ahead as well. Each W tile used to be
//     consumed in the k-step that loaded it, so every one of the 64 k-steps of a split waited on an L2
//     round trip (the same kernel takes 54 us for 314 rows and 70 us for 1024: a latency chain, not
//     bandwidth). Prefetches only: every DPAS operand and the epilogue are the former kernel's.
//     Grid: (ceil(N/64), ceil(M/32), 1), Local: (128, 1, 1) [8 SGs = 4 K-splits x 2 N-halves of 32 cols]
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a16_pre(
    global const ushort* restrict X_bf16,      // [M, 8192] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict W_sc,        // [N] FP32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int n_wg = (int)get_group_id(0) * 64;
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..7
    const int lane = lid & 15;   // 0..15
    const int sk   = sg >> 1;    // 0..3 (K-split)
    const int sn   = sg & 1;     // 0..1 (32 N-cols = nb0, nb1)

    if (has_inj && get_group_id(0) == 0 && lid < 32) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                long b = (long)gm * 16 + r;
                float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int nb0 = (n_wg >> 4) + sn * 2;
    const int nb1 = nb0 + 1;
    const bool live0 = (nb0 * 16 < N);
    const bool live1 = (nb1 * 16 < N);
    const int k32_tot = K >> 5;
    const int kb0 = (sk * k32_tot) >> 2;
    const int kb1 = ((sk + 1) * k32_tot) >> 2;
    const int xb  = K * 2;
    global const uint* w_nb0 = live0 ? (W_vnni + (long)nb0 * k32_tot * 128) : W_vnni;
    global const uint* w_nb1 = live1 ? (W_vnni + (long)nb1 * k32_tot * 128) : W_vnni;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);
    // Each w_nb slice of W_vnni ([N/16, K/32, 8, 16] uint32) is a [k32_tot * 8, 16] uint matrix (64-byte pitch):
    // 8 rows x 16 columns = the 512-byte tile of one k-step.
    #define Q4T_DN_PFW(WP, KB) \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)(WP), 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))
    if (live0) {
        Q4T_DN_PFW(w_nb0, kb0);
        if (live1) Q4T_DN_PFW(w_nb1, kb0);
        if (kb0 + 1 < kb1) {
            Q4T_DN_PFW(w_nb0, kb0 + 1);
            if (live1) Q4T_DN_PFW(w_nb1, kb0 + 1);
        }
        for (int kb = kb0; kb < kb1; ++kb) {
            if (kb + 2 < kb1) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 2) << 5, m0));
                Q4T_DN_PFW(w_nb0, kb + 2);
                if (live1) Q4T_DN_PFW(w_nb1, kb + 2);
            }
            // X and both weight tiles of this step are in flight together.
            ushort ab[64];
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, m0), ab);
            const uint8 w0 = intel_sub_group_block_read8(w_nb0 + (long)kb * 128);
            const uint8 w1 = intel_sub_group_block_read8(w_nb1 + (long)kb * 128);
            const short8 a00 = as_short8(vload8(0, &ab[ 0]));
            const short8 a01 = as_short8(vload8(0, &ab[32]));
            const short8 a10 = as_short8(vload8(0, &ab[ 8]));
            const short8 a11 = as_short8(vload8(0, &ab[40]));
            const short8 a20 = as_short8(vload8(0, &ab[16]));
            const short8 a21 = as_short8(vload8(0, &ab[48]));
            const short8 a30 = as_short8(vload8(0, &ab[24]));
            const short8 a31 = as_short8(vload8(0, &ab[56]));
            {
                const int8 b0 = q4t_i8x16_to_bf16(w0.lo);
                const int8 b1 = q4t_i8x16_to_bf16(w0.hi);
                f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, f0);
                f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, f0);
                f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, f1);
                f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, f1);
                f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a20, b0, f2);
                f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a21, b1, f2);
                f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a30, b0, f3);
                f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a31, b1, f3);
            }
            if (live1) {
                const int8 b0 = q4t_i8x16_to_bf16(w1.lo);
                const int8 b1 = q4t_i8x16_to_bf16(w1.hi);
                g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, g0);
                g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, g0);
                g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, g1);
                g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, g1);
                g2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a20, b0, g2);
                g2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a21, b1, g2);
                g3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a30, b0, g3);
                g3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a31, b1, g3);
            }
        }
        #undef Q4T_DN_PFW
    }

    // 32 KiB SLM reduction over 4 K-splits, one barrier. Layout [K-split][16-col block][8-row group][8 rows x 16 cols]
    // so every partial moves with one sub-group block message per float8.
    local float red[4][4][4][128] __attribute__((aligned(64)));
    const int col0 = nb0 * 16 + lane;
    const int col1 = nb1 * 16 + lane;
    const float sc0 = live0 ? (W_sc[col0] * 0.25f) : 0.0f;
    const float sc1 = live1 ? (W_sc[col1] * 0.25f) : 0.0f;
    const int c0 = sn * 2, c1 = sn * 2 + 1;

    #define Q4T_DN_PUT(ACC, CB, MG) intel_sub_group_block_write8((local uint*)&red[sk][CB][MG][0], as_uint8(ACC))
    Q4T_DN_PUT(f0, c0, 0); Q4T_DN_PUT(f1, c0, 1); Q4T_DN_PUT(f2, c0, 2); Q4T_DN_PUT(f3, c0, 3);
    Q4T_DN_PUT(g0, c1, 0); Q4T_DN_PUT(g1, c1, 1); Q4T_DN_PUT(g2, c1, 2); Q4T_DN_PUT(g3, c1, 3);
    #undef Q4T_DN_PUT
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sub-group (sk, sn) finishes rows [sk * 8, sk * 8 + 8) of its 32 columns.
    const int r_base = sk * 8;
    const int yb = N * 2;
    #define Q4T_DN_GET(S, CB) as_float8(intel_sub_group_block_read8((const local uint*)&red[S][CB][sk][0]))
    #define Q4T_DN_OUT(LIVE, CB, SC, NB, COL) \
        if (LIVE) { \
            const float8 x = (Q4T_DN_GET(0, CB) + Q4T_DN_GET(1, CB) + Q4T_DN_GET(2, CB) + Q4T_DN_GET(3, CB)) * (SC); \
            float y[8]; \
            vstore8(x / (1.0f + native_exp(-x)), 0, y); \
            ushort ob[8]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16(y[r]); \
            if (m0 + r_base + 8 <= M) { \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)((NB) * 16, m0 + r_base), ob); \
            } else { \
                for (int r = 0; r < 8; ++r) { \
                    const int gm = m0 + r_base + r; \
                    if (gm < M) Y_lr[(long)gm * N + (COL)] = ob[r]; \
                } \
            } \
        }
    Q4T_DN_OUT(live0, c0, sc0, nb0, col0)
    Q4T_DN_OUT(live1, c1, sc1, nb1, col1)
    #undef Q4T_DN_OUT
    #undef Q4T_DN_GET
}
#endif // QWEN4_I8_TIERS_DECODE128_ONLY

// 8c1b. W8A16 VNNI HC Down Proj + SiLU v2 (32M x 128N, Local=256 = 16 SGs = 4 K-splits x 4 N-pairs, 256-GRF, 0-spill)
//       Bit-exact with qwen4_hc_down_w8a16_pre:
//       - Doubles N-tile 64 -> 128 (halves WG count and X_bf16 [M, 8192] L2->L1 reads across all 80 HC calls/chunk).
//       - Uses value-returning flat 2D block read (__builtin_IB_subgroup_block_read_flat_u16_m32k16v2) with zero
//         private-array staging copies before DPAS.
//       - Adds deduplicated initial X_bf16 prefetches (kb0, kb0+1, gated by sn == 0) alongside W prefetches.
//       - Fits 2 WGs/Xe-core (32/32 threads, 2 x 64 KiB = 128 KiB SLM).
//       Grid: (ceil(N/128), ceil(M/32), 1), Local: (256, 1, 1).
#if !defined(XE_TARGET_DG2) && !defined(QWEN4_I8_TIERS_DECODE128_ONLY) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a16_pre_v2(
    global const ushort* restrict X_bf16,      // [M, 8192] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict W_sc,        // [N] FP32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int n_wg = (int)get_group_id(0) * 128;
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..15
    const int lane = lid & 15;   // 0..15
    const int sk   = sg >> 2;    // 0..3 (K-split)
    const int sn   = sg & 3;     // 0..3 (32 N-cols = nb0, nb1)

    if (has_inj && get_group_id(0) == 0 && lid < 32) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                long b = (long)gm * 16 + r;
                float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int nb0 = (n_wg >> 4) + sn * 2;
    const int nb1 = nb0 + 1;
    const bool live0 = (nb0 * 16 < N);
    const bool live1 = (nb1 * 16 < N);
    const int k32_tot = K >> 5;
    const int kb0 = (sk * k32_tot) >> 2;
    const int kb1 = ((sk + 1) * k32_tot) >> 2;
    const int xb  = K * 2;
    global const uint* w_nb0 = live0 ? (W_vnni + (long)nb0 * k32_tot * 128) : W_vnni;
    global const uint* w_nb1 = live1 ? (W_vnni + (long)nb1 * k32_tot * 128) : W_vnni;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f), g2 = (float8)(0.0f), g3 = (float8)(0.0f);

    #define Q4T_DN2_PFW(WP, KB) \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)(WP), 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))
    #define Q4T_DN2_SLICE(XV, RB) as_short8(__builtin_shufflevector((XV), (XV), \
        8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

    if (live0) {
        if (sn == 0 && kb0 < kb1) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb0 << 5, m0));
            if (kb0 + 1 < kb1) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb0 + 1) << 5, m0));
            }
        }
        if (kb0 < kb1) {
            Q4T_DN2_PFW(w_nb0, kb0);
            if (live1) Q4T_DN2_PFW(w_nb1, kb0);
        }
        if (kb0 + 1 < kb1) {
            Q4T_DN2_PFW(w_nb0, kb0 + 1);
            if (live1) Q4T_DN2_PFW(w_nb1, kb0 + 1);
        }
        for (int kb = kb0; kb < kb1; ++kb) {
            if (kb + 2 < kb1) {
                if (sn == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 2) << 5, m0));
                }
                Q4T_DN2_PFW(w_nb0, kb + 2);
                if (live1) Q4T_DN2_PFW(w_nb1, kb + 2);
            }
            const q4t_ushort64 xv = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)X_bf16, xb - 1, M - 1, xb - 1, (int2)(kb << 5, m0));
            const uint8 w0 = intel_sub_group_block_read8(w_nb0 + (long)kb * 128);
            const uint8 w1 = intel_sub_group_block_read8(w_nb1 + (long)kb * 128);
            const short8 a00 = Q4T_DN2_SLICE(xv, 0);
            const short8 a01 = Q4T_DN2_SLICE(xv, 4);
            const short8 a10 = Q4T_DN2_SLICE(xv, 1);
            const short8 a11 = Q4T_DN2_SLICE(xv, 5);
            const short8 a20 = Q4T_DN2_SLICE(xv, 2);
            const short8 a21 = Q4T_DN2_SLICE(xv, 6);
            const short8 a30 = Q4T_DN2_SLICE(xv, 3);
            const short8 a31 = Q4T_DN2_SLICE(xv, 7);
            {
                const int8 b0 = q4t_i8x16_to_bf16(w0.lo);
                const int8 b1 = q4t_i8x16_to_bf16(w0.hi);
                f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, f0);
                f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, f0);
                f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, f1);
                f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, f1);
                f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a20, b0, f2);
                f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a21, b1, f2);
                f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a30, b0, f3);
                f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a31, b1, f3);
            }
            if (live1) {
                const int8 b0 = q4t_i8x16_to_bf16(w1.lo);
                const int8 b1 = q4t_i8x16_to_bf16(w1.hi);
                g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a00, b0, g0);
                g0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a01, b1, g0);
                g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a10, b0, g1);
                g1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a11, b1, g1);
                g2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a20, b0, g2);
                g2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a21, b1, g2);
                g3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a30, b0, g3);
                g3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a31, b1, g3);
            }
        }
    }
    #undef Q4T_DN2_SLICE
    #undef Q4T_DN2_PFW

    // 64 KiB SLM reduction over 4 K-splits, 8 column blocks of 16 cols (128 N-cols/WG), one barrier.
    local float red[4][8][4][128] __attribute__((aligned(64)));
    const int col0 = nb0 * 16 + lane;
    const int col1 = nb1 * 16 + lane;
    const float sc0 = live0 ? (W_sc[col0] * 0.25f) : 0.0f;
    const float sc1 = live1 ? (W_sc[col1] * 0.25f) : 0.0f;
    const int c0 = sn * 2, c1 = sn * 2 + 1;

    #define Q4T_DN2_PUT(ACC, CB, MG) intel_sub_group_block_write8((local uint*)&red[sk][CB][MG][0], as_uint8(ACC))
    Q4T_DN2_PUT(f0, c0, 0); Q4T_DN2_PUT(f1, c0, 1); Q4T_DN2_PUT(f2, c0, 2); Q4T_DN2_PUT(f3, c0, 3);
    Q4T_DN2_PUT(g0, c1, 0); Q4T_DN2_PUT(g1, c1, 1); Q4T_DN2_PUT(g2, c1, 2); Q4T_DN2_PUT(g3, c1, 3);
    #undef Q4T_DN2_PUT
    barrier(CLK_LOCAL_MEM_FENCE);

    const int r_base = sk * 8;
    const int yb = N * 2;
    #define Q4T_DN2_GET(S, CB) as_float8(intel_sub_group_block_read8((const local uint*)&red[S][CB][sk][0]))
    #define Q4T_DN2_OUT(LIVE, CB, SC, NB, COL) \
        if (LIVE) { \
            const float8 x = (Q4T_DN2_GET(0, CB) + Q4T_DN2_GET(1, CB) + Q4T_DN2_GET(2, CB) + Q4T_DN2_GET(3, CB)) * (SC); \
            float y[8]; \
            vstore8(x / (1.0f + native_exp(-x)), 0, y); \
            ushort ob[8]; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16(y[r]); \
            if (m0 + r_base + 8 <= M) { \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)((NB) * 16, m0 + r_base), ob); \
            } else { \
                for (int r = 0; r < 8; ++r) { \
                    const int gm = m0 + r_base + r; \
                    if (gm < M) Y_lr[(long)gm * N + (COL)] = ob[r]; \
                } \
            } \
        }
    Q4T_DN2_OUT(live0, c0, sc0, nb0, col0)
    Q4T_DN2_OUT(live1, c1, sc1, nb1, col1)
    #undef Q4T_DN2_OUT
    #undef Q4T_DN2_GET
}
#endif // !XE_TARGET_DG2 && !QWEN4_I8_TIERS_DECODE128_ONLY

// 8c1c. W8A16 VNNI HC Down Proj + SiLU N64 (32M x 64N, Local=256 = 16 SGs = 4 K-splits x 4 N-blocks, 128-GRF, 0-spill)
//       Bit-exact with qwen4_hc_down_w8a16_pre / _v2 (exact same 4 K-splits, ascending kb DPAS, (s0+s1+s2+s3)*W_sc*0.25f):
//       - Eliminates 50% tail waste of 128N v2 on Flash-Next N = 320 (5 full 64-col WGs vs 2.5 WGs of 128N).
//       - Fits in 128-GRF (1 N-block = 4 float8 accumulators/SG + sequential b0/b1 unpack) and 32 KiB SLM ->
//         4 concurrent WGs/Xe-core = 64/64 HW threads (2x thread occupancy vs 256-GRF v2) and 100% active epilogue SGs.
//       - Uses value-returning flat 2D block reads (__builtin_IB_subgroup_block_read_flat_u16_m32k16v2) + dedup X prefetch.
//       Grid: (ceil(N/64), ceil(M/32), 1), Local: (256, 1, 1).
#if !defined(XE_TARGET_DG2) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a16_pre_n64(
    global const ushort* restrict X_bf16,      // [M, 4*H] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict W_sc,        // [N] FP32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int n_wg = (int)get_group_id(0) * 64;
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..15
    const int lane = lid & 15;   // 0..15
    const int sk   = sg >> 2;    // 0..3 (K-split)
    const int sn   = sg & 3;     // 0..3 (16-col N-block)

    if (has_inj && get_group_id(0) == 0 && lid < 32) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                long b = (long)gm * 16 + r;
                float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int nb = (n_wg >> 4) + sn;
    const bool live = (nb * 16 < N);
    const int k32_tot = K >> 5;
    const int kb0 = (sk * k32_tot) >> 2;
    const int kb1 = ((sk + 1) * k32_tot) >> 2;
    const int xb  = K * 2;
    global const uint* w_nb = live ? (W_vnni + (long)nb * k32_tot * 128) : W_vnni;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);

    #define Q4T_DN64_PFW(WP, KB) \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)(WP), 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))
    #define Q4T_DN64_SLICE(XV, RB) as_short8(__builtin_shufflevector((XV), (XV), \
        8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

    if (live) {
        if (sn == 0 && kb0 < kb1) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb0 << 5, m0));
            if (kb0 + 1 < kb1) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb0 + 1) << 5, m0));
            }
        }
        if (kb0 < kb1)     Q4T_DN64_PFW(w_nb, kb0);
        if (kb0 + 1 < kb1) Q4T_DN64_PFW(w_nb, kb0 + 1);
        for (int kb = kb0; kb < kb1; ++kb) {
            if (kb + 2 < kb1) {
                if (sn == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 2) << 5, m0));
                }
                Q4T_DN64_PFW(w_nb, kb + 2);
            }
            const q4t_ushort64 xv = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)X_bf16, xb - 1, M - 1, xb - 1, (int2)(kb << 5, m0));
            const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)kb * 128);
            {
                const int8 b0 = q4t_i8x16_to_bf16(w0.lo);
                f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64_SLICE(xv, 0), b0, f0);
                f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64_SLICE(xv, 1), b0, f1);
                f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64_SLICE(xv, 2), b0, f2);
                f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64_SLICE(xv, 3), b0, f3);
            }
            {
                const int8 b1 = q4t_i8x16_to_bf16(w0.hi);
                f0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64_SLICE(xv, 4), b1, f0);
                f1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64_SLICE(xv, 5), b1, f1);
                f2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64_SLICE(xv, 6), b1, f2);
                f3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64_SLICE(xv, 7), b1, f3);
            }
        }
    }
    #undef Q4T_DN64_SLICE
    #undef Q4T_DN64_PFW

    // 32 KiB SLM reduction over 4 K-splits, 4 column blocks of 16 cols (64 N-cols/WG), one barrier.
    local float red[4][4][4][128] __attribute__((aligned(64)));
    #define Q4T_DN64_PUT(ACC, MG) intel_sub_group_block_write8((local uint*)&red[sk][sn][MG][0], as_uint8(ACC))
    Q4T_DN64_PUT(f0, 0); Q4T_DN64_PUT(f1, 1); Q4T_DN64_PUT(f2, 2); Q4T_DN64_PUT(f3, 3);
    #undef Q4T_DN64_PUT
    barrier(CLK_LOCAL_MEM_FENCE);

    if (live) {
        const int col = nb * 16 + lane;
        const float sc = W_sc[col] * 0.25f;
        const int r_base = sk * 8;
        const int yb = N * 2;
        #define Q4T_DN64_GET(S) as_float8(intel_sub_group_block_read8((const local uint*)&red[S][sn][sk][0]))
        const float8 x = (Q4T_DN64_GET(0) + Q4T_DN64_GET(1) + Q4T_DN64_GET(2) + Q4T_DN64_GET(3)) * sc;
        #undef Q4T_DN64_GET
        float y[8];
        vstore8(x / (1.0f + native_exp(-x)), 0, y);
        ushort ob[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16(y[r]);
        if (m0 + r_base + 8 <= M) {
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)(nb * 16, m0 + r_base), ob);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r_base + r;
                if (gm < M) Y_lr[(long)gm * N + col] = ob[r];
            }
        }
    }
}
#endif // !XE_TARGET_DG2

// 8c2. Wave 7E: Small-M (9..64) W8A16 VNNI HC Down Proj + SiLU (8M x 16N, SLM Split-K=4, 128-GRF, 0-spill)
//      Bit-exact with qwen4_hc_down_w8a16_pre (same 4 K-splits, same ascending kb loop, same native_exp SiLU & inj_out).
//      Grid: (ceil(N/16), ceil(M/8), 1), Local: (64, 1, 1) [4 SGs = 4 K-splits]
//      Gives 32 WGs at M=16 (C=2 DFlash-2) and 64 WGs at M=32 (C=32) vs only 4 WGs in qwen4_hc_down_w8a16_pre.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a16_pre_s16(
    global const ushort* restrict X_bf16,      // [M, 8192] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict W_sc,        // [N] FP32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int nb   = (int)get_group_id(0);
    const int m0   = (int)get_group_id(1) * 8;
    const int lid  = (int)get_local_id(0);
    const int sk   = lid >> 4;   // 0..3 (K-split)
    const int lane = lid & 15;   // 0..15

    if (has_inj && nb == 0 && lid < 8) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long b = (long)gm * 16 + r;
                const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    if (nb * 16 >= N) return;
    const int col     = nb * 16 + lane;
    const int k32_tot = K >> 5;
    const int kb0     = (sk * k32_tot) >> 2;
    const int kb1     = ((sk + 1) * k32_tot) >> 2;
    const int xb      = K * 2;
    global const uint* w_nb = W_vnni + (long)nb * k32_tot * 128;

    float8 acc = (float8)(0.0f);
    int kb = kb0;
    for (; kb + 3 < kb1; kb += 4) {
        ushort ab0[16], ab1[16], ab2[16], ab3[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 0) << 5, m0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 1) << 5, m0), ab1);
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 2) << 5, m0), ab2);
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 3) << 5, m0), ab3);
        const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)(kb + 0) * 128);
        const uint8 w1 = intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128);
        const uint8 w2 = intel_sub_group_block_read8(w_nb + (long)(kb + 2) * 128);
        const uint8 w3 = intel_sub_group_block_read8(w_nb + (long)(kb + 3) * 128);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[0])), q4t_i8x16_to_bf16(w0.lo), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[8])), q4t_i8x16_to_bf16(w0.hi), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab1[0])), q4t_i8x16_to_bf16(w1.lo), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab1[8])), q4t_i8x16_to_bf16(w1.hi), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab2[0])), q4t_i8x16_to_bf16(w2.lo), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab2[8])), q4t_i8x16_to_bf16(w2.hi), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab3[0])), q4t_i8x16_to_bf16(w3.lo), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab3[8])), q4t_i8x16_to_bf16(w3.hi), acc);
    }
    for (; kb < kb1; ++kb) {
        ushort ab0[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, m0), ab0);
        const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)kb * 128);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[0])), q4t_i8x16_to_bf16(w0.lo), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[8])), q4t_i8x16_to_bf16(w0.hi), acc);
    }

    local float red[4][128] __attribute__((aligned(64)));
    intel_sub_group_block_write8((local uint*)&red[sk][0], as_uint8(acc));
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sk == 0) {
        const float sc = W_sc[col] * 0.25f;
        const float8 s0 = as_float8(intel_sub_group_block_read8((const local uint*)&red[0][0]));
        const float8 s1 = as_float8(intel_sub_group_block_read8((const local uint*)&red[1][0]));
        const float8 s2 = as_float8(intel_sub_group_block_read8((const local uint*)&red[2][0]));
        const float8 s3 = as_float8(intel_sub_group_block_read8((const local uint*)&red[3][0]));
        const float8 x = (s0 + s1 + s2 + s3) * sc;
        float y[8];
        vstore8(x / (1.0f + native_exp(-x)), 0, y);
        ushort ob[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16(y[r]);
        if (m0 + 8 <= M) {
            const int yb = N * 2;
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)(nb * 16, m0), ob);
        } else {
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r;
                if (gm < M) Y_lr[(long)gm * N + col] = ob[r];
            }
        }
    }
}

// 8d. Wave 2B: Prefill (M>8) W8A16 VNNI HC Up Proj + Fused Sigmoid-Gate 4-Stream Mix (256-GRF, 0-SLM, 0-spill; K_lr 256 or 320)
//     Tile: 64M x 64N (1M x 4N SGs, SG_M=64, SG_N=16 -> 4x W-dequant amortization, 2x 32r16x2c, 2d_block_write!)
//     Track 2: the Y_lr tiles of the 64 rows reach L1 four k-steps ahead of the 2D block reads (all 4
//     sub-groups read the same tiles), so a k-step no longer waits on an L2 round trip for Y_lr.
//     Prefetches only: numerics are the former kernel's.
//     Grid: (ceil(H/64), ceil(M/64), 1), Local: (64, 1, 1)
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_pre(
    global const ushort* restrict Y_lr,      // [M, 256] BF16
    global const uint*   restrict W_up_vnni, // [4*H/16, 8, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H,
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int n_wg = (int)get_group_id(0) * 64;
    const int m0   = (int)get_group_id(1) * 64;
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15

    const int nb_h = (n_wg >> 4) + sg;
    const int d    = nb_h * 16 + lane;
    if (nb_h * 16 >= H) return;
    const int h16  = H >> 4;
    const int yb   = K_lr * 2;
    const int nkb  = K_lr >> 5;               // 8 (256) or 10 (320) VNNI tiles
    const int hnb  = 4 * H * 2;

    float8 mix0 = (float8)(0.0f), mix1 = (float8)(0.0f), mix2 = (float8)(0.0f), mix3 = (float8)(0.0f);
    float8 mix4 = (float8)(0.0f), mix5 = (float8)(0.0f), mix6 = (float8)(0.0f), mix7 = (float8)(0.0f);

    #define Q4T_UP_PFY(KB) { \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)((KB) << 5, m0)); \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)((KB) << 5, m0 + 32)); \
    }
    for (int s = 0; s < 4; ++s) {
        const int nb = s * h16 + nb_h;
        global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;
        _Pragma("unroll")
        for (int kb = 0; kb < 4; ++kb) { if (kb < nkb) Q4T_UP_PFY(kb); }
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 +  0));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 + 16));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 + 32));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 + 48));

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
        float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);
        // Both 32-row Y half-tiles of a step are in flight together, and the next weight tile is fetched one step
        // ahead, so the dequant of this step's weights never waits on its own load.
        uint8 wv = intel_sub_group_block_read8(w_nb);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb + 4 < nkb) Q4T_UP_PFY(kb + 4);
            const int k0 = kb << 5;
            ushort ab[64], ah[64];
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)(k0, m0 + 0), ab);
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)(k0, m0 + 32), ah);
            const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 0])), b0, c0);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[32])), b1, c0);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 8])), b0, c1);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[40])), b1, c1);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[16])), b0, c2);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[48])), b1, c2);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[24])), b0, c3);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[56])), b1, c3);
            c4 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ah[ 0])), b0, c4);
            c4 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ah[32])), b1, c4);
            c5 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ah[ 8])), b0, c5);
            c5 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ah[40])), b1, c5);
            c6 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ah[16])), b0, c6);
            c6 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ah[48])), b1, c6);
            c7 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ah[24])), b0, c7);
            c7 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ah[56])), b1, c7);
            wv = wn;
        }
        const float wsc = W_up_sc[s * H + d];
        ushort h_blk[16];
        #define Q4T_MIX16(CA, CB, MA, MB, ROFF) { \
            intel_sub_group_2d_block_read_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 + (ROFF)), h_blk); \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) { \
                const float u0 = (CA)[r] * wsc; \
                (MA)[r] = fma(1.0f / (1.0f + native_exp(-u0)), q4t_bf16_to_f32(h_blk[r]), (MA)[r]); \
                const float u1 = (CB)[r] * wsc; \
                (MB)[r] = fma(1.0f / (1.0f + native_exp(-u1)), q4t_bf16_to_f32(h_blk[8 + r]), (MB)[r]); \
            } \
        }
        Q4T_MIX16(c0, c1, mix0, mix1,  0);
        Q4T_MIX16(c2, c3, mix2, mix3, 16);
        Q4T_MIX16(c4, c5, mix4, mix5, 32);
        Q4T_MIX16(c6, c7, mix6, mix7, 48);
        #undef Q4T_MIX16
    }
    #undef Q4T_UP_PFY

    const int mb = H * 2;
    if (m0 + 64 <= M) {
        ushort ob[8];
        #define Q4T_UP_BW(MV, ROFF) { \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16((MV)[r] * 0.25f); \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)mixed_out, mb, M, mb, (int2)(nb_h * 16, m0 + (ROFF)), ob); \
        }
        Q4T_UP_BW(mix0,  0); Q4T_UP_BW(mix1,  8); Q4T_UP_BW(mix2, 16); Q4T_UP_BW(mix3, 24);
        Q4T_UP_BW(mix4, 32); Q4T_UP_BW(mix5, 40); Q4T_UP_BW(mix6, 48); Q4T_UP_BW(mix7, 56);
        #undef Q4T_UP_BW
    } else {
        #define Q4T_UP_SC(MV, ROFF) { \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) { \
                const int gm = m0 + (ROFF) + r; \
                if (gm < M) mixed_out[(long)gm * H + d] = q4t_f32_to_bf16((MV)[r] * 0.25f); \
            } \
        }
        Q4T_UP_SC(mix0,  0); Q4T_UP_SC(mix1,  8); Q4T_UP_SC(mix2, 16); Q4T_UP_SC(mix3, 24);
        Q4T_UP_SC(mix4, 32); Q4T_UP_SC(mix5, 40); Q4T_UP_SC(mix6, 48); Q4T_UP_SC(mix7, 56);
        #undef Q4T_UP_SC
    }
}
#endif // QWEN4_I8_TIERS_DECODE128_ONLY

// 8d2. Track A3 Win D: 16-SG Parallel-Stream 128-GRF W8A16 VNNI HC Up + Fused Sigmoid 4-Stream Mix (0-spill!)
//      Tile: 32M x 64N, Grid: (ceil(H/64), ceil(M/32), 1), Local: (256, 1, 1) = 16 SGs (4 streams x 4 N-blocks).
//      - Phase 1: all 4 streams run in parallel sharing Y_lr in L1 (4x less Y_lr traffic, 0 mix regs during GEMM ->
//        fits cleanly in 128-GRF for 2x thread occupancy = 4 concurrent WGs/Xe-core in 32 KiB SLM!).
//      - Phase 2: SGs remap to 4 row-groups of 8 rows x 4 N-blocks, issue all 4 stream hn 2D block reads in parallel,
//        and accumulate in exact s=0,1,2,3 FMA order (100% bit-exact with qwen4_hc_up_w8a16_pre).
//      - Track 2: the 8 Y_lr tiles of the 32 rows (the same for all 16 sub-groups) are prefetched to L1 four
//        k-steps ahead of the 2D block reads, and the W tile two k-steps ahead of the block_read8 that
//        still register-prefetches the next step. Each k-step used to wait on an L2 round trip for Y_lr.
//        Prefetches only: numerics are the former kernel's.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_pre_v2(
    global const ushort* restrict Y_lr,      // [M, K_lr] BF16
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H,
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int n_wg  = (int)get_group_id(0) * 64;
    const int m0    = (int)get_group_id(1) * 32;
    const int sg    = (int)get_sub_group_id();       // 0..15
    const int lane  = (int)get_sub_group_local_id(); // 0..15
    const int s     = sg >> 2;                       // 0..3 (Phase 1: stream, Phase 2: 8-row group)
    const int n_loc = sg & 3;                        // 0..3 (16-col N-block)

    const int nb_h  = (n_wg >> 4) + n_loc;
    const bool live = (nb_h * 16 < H);
    const int d     = nb_h * 16 + lane;
    const int h16   = H >> 4;
    const int yb    = K_lr * 2;
    const int nkb   = K_lr >> 5;                     // 8 (256) or 10 (320)
    const int hnb   = 4 * H * 2;
    const int r_base = s * 8;

    // 32 KiB SLM: [stream 0..3][n_loc 0..3][row_grp 0..3][8 rows x 16 cols]
    local float sig_slm[4][4][4][128] __attribute__((aligned(64)));

    if (live) {
        // Y_lr tiles for k-steps 0..3 now, k + 4 inside the loop; w_nb ([nkb * 8, 16] uint, 64-byte pitch)
        // prefetched two k-steps ahead of the register-prefetched block_read8.
        const int nb = s * h16 + nb_h;
        global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;
        #define Q4T_UP2_PFY(KB) \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)((KB) << 5, m0))
        #define Q4T_UP2_PFW(KB) \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (KB) * 8))
        _Pragma("unroll")
        for (int kb = 0; kb < 4; ++kb) { if (kb < nkb) Q4T_UP2_PFY(kb); }
        if (nkb > 1) Q4T_UP2_PFW(1);
        if (nkb > 2) Q4T_UP2_PFW(2);
        // Prefetch Phase 2 hn tiles for this SG's 8-row slice (all 4 streams) while Phase 1 GEMM runs.
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(0 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(1 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(2 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(3 * H + nb_h * 16, m0 + r_base));

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
        uint8 wv = intel_sub_group_block_read8(w_nb);
        for (int kb = 0; kb < nkb; ++kb) {
            if (kb + 4 < nkb) Q4T_UP2_PFY(kb + 4);
            if (kb + 3 < nkb) Q4T_UP2_PFW(kb + 3);
            const int k0 = kb << 5;
            ushort ab[64];
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)(k0, m0), ab);
            const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 0])), b0, c0);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[32])), b1, c0);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[ 8])), b0, c1);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[40])), b1, c1);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[16])), b0, c2);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[48])), b1, c2);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[24])), b0, c3);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[56])), b1, c3);
            wv = wn;
        }
        const float wsc = W_up_sc[s * H + d];
        #define Q4T_UP2_SIG(C, MG) { \
            const float8 _u = (C) * wsc; \
            const float8 _g = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-_u)); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][MG][0], as_uint8(_g)); \
        }
        Q4T_UP2_SIG(c0, 0);
        Q4T_UP2_SIG(c1, 1);
        Q4T_UP2_SIG(c2, 2);
        Q4T_UP2_SIG(c3, 3);
        #undef Q4T_UP2_SIG
        #undef Q4T_UP2_PFW
        #undef Q4T_UP2_PFY
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (live) {
        ushort h0[8], h1[8], h2[8], h3[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(0 * H + nb_h * 16, m0 + r_base), h0);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(1 * H + nb_h * 16, m0 + r_base), h1);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(2 * H + nb_h * 16, m0 + r_base), h2);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(3 * H + nb_h * 16, m0 + r_base), h3);

        const float8 g0 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[0][n_loc][s][0]));
        const float8 g1 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[1][n_loc][s][0]));
        const float8 g2 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[2][n_loc][s][0]));
        const float8 g3 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[3][n_loc][s][0]));

        ushort ob[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float acc = 0.0f;
            acc = fma(g0[r], q4t_bf16_to_f32(h0[r]), acc);
            acc = fma(g1[r], q4t_bf16_to_f32(h1[r]), acc);
            acc = fma(g2[r], q4t_bf16_to_f32(h2[r]), acc);
            acc = fma(g3[r], q4t_bf16_to_f32(h3[r]), acc);
            ob[r] = q4t_f32_to_bf16(acc * 0.25f);
        }
        const int mb = H * 2;
        if (m0 + r_base + 8 <= M) {
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)mixed_out, mb, M, mb, (int2)(nb_h * 16, m0 + r_base), ob);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r_base + r;
                if (gm < M) mixed_out[(long)gm * H + d] = ob[r];
            }
        }
    }
}

// 8d3. 16-SG Parallel-Stream 128-GRF W8A16 VNNI HC Up + Fused Sigmoid 4-Stream Mix v3 (0-spill!)
//      Bit-exact with qwen4_hc_up_w8a16_pre_v2:
//      - Replaces private-array Y_lr 2D block read with value-returning flat 2D block read
//        (__builtin_IB_subgroup_block_read_flat_u16_m32k16v2) -> zero staging copies before DPAS.
//      - Deduplicates Y_lr prefetches to sg == 0 (16x fewer redundant L1 prefetch messages per WG).
//      Grid: (ceil(H/64), ceil(M/32), 1), Local: (256, 1, 1).
#if !defined(XE_TARGET_DG2) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_pre_v3(
    global const ushort* restrict Y_lr,      // [M, K_lr] BF16
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H,
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int n_wg  = (int)get_group_id(0) * 64;
    const int m0    = (int)get_group_id(1) * 32;
    const int sg    = (int)get_sub_group_id();       // 0..15
    const int lane  = (int)get_sub_group_local_id(); // 0..15
    const int s     = sg >> 2;                       // 0..3 (Phase 1: stream, Phase 2: 8-row group)
    const int n_loc = sg & 3;                        // 0..3 (16-col N-block)

    const int nb_h   = (n_wg >> 4) + n_loc;
    const bool live  = (nb_h * 16 < H);
    const int d      = nb_h * 16 + lane;
    const int h16    = H >> 4;
    const int yb     = K_lr * 2;
    const int nkb    = K_lr >> 5;
    const int hnb    = 4 * H * 2;
    const int r_base = s * 8;

    local float sig_slm[4][4][4][128] __attribute__((aligned(64)));

    if (live) {
        const int nb = s * h16 + nb_h;
        global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;
        #define Q4T_UP3_PFY(KB) \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)((KB) << 5, m0))
        #define Q4T_UP3_PFW(KB) \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (KB) * 8))
        #define Q4T_UP3_SLICE(YV, RB) as_short8(__builtin_shufflevector((YV), (YV), \
            8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

        if (sg == 0) {
            _Pragma("unroll")
            for (int kb = 0; kb < 4; ++kb) { if (kb < nkb) Q4T_UP3_PFY(kb); }
        }
        if (nkb > 1) Q4T_UP3_PFW(1);
        if (nkb > 2) Q4T_UP3_PFW(2);

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
        uint8 wv = intel_sub_group_block_read8(w_nb);
        for (int kb = 0; kb < nkb; ++kb) {
            if (sg == 0 && kb + 4 < nkb) Q4T_UP3_PFY(kb + 4);
            if (kb + 3 < nkb) Q4T_UP3_PFW(kb + 3);
            const int k0 = kb << 5;
            const q4t_ushort64 yv = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)Y_lr, yb - 1, M - 1, yb - 1, (int2)(k0, m0));
            const uint8 wn = (kb + 1 < nkb) ? intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128) : wv;
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3_SLICE(yv, 0), b0, c0);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3_SLICE(yv, 4), b1, c0);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3_SLICE(yv, 1), b0, c1);
            c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3_SLICE(yv, 5), b1, c1);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3_SLICE(yv, 2), b0, c2);
            c2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3_SLICE(yv, 6), b1, c2);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3_SLICE(yv, 3), b0, c3);
            c3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3_SLICE(yv, 7), b1, c3);
            wv = wn;
        }
        // Issue Phase 2 hn prefetches AFTER the GEMM loop (hides behind 4x native_exp + SLM writes + barrier)
        // so the 320 KiB W_up/Y_lr stream does not evict hn from L1 before Phase 2 reads it.
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(0 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(1 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(2 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(3 * H + nb_h * 16, m0 + r_base));
        const float wsc = W_up_sc[s * H + d];
        #define Q4T_UP3_SIG(C, MG) { \
            const float8 _u = (C) * wsc; \
            const float8 _g = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-_u)); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][MG][0], as_uint8(_g)); \
        }
        Q4T_UP3_SIG(c0, 0);
        Q4T_UP3_SIG(c1, 1);
        Q4T_UP3_SIG(c2, 2);
        Q4T_UP3_SIG(c3, 3);
        #undef Q4T_UP3_SIG
        #undef Q4T_UP3_SLICE
        #undef Q4T_UP3_PFW
        #undef Q4T_UP3_PFY
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (live) {
        ushort h0[8], h1[8], h2[8], h3[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(0 * H + nb_h * 16, m0 + r_base), h0);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(1 * H + nb_h * 16, m0 + r_base), h1);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(2 * H + nb_h * 16, m0 + r_base), h2);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(3 * H + nb_h * 16, m0 + r_base), h3);

        const float8 g0 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[0][n_loc][s][0]));
        const float8 g1 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[1][n_loc][s][0]));
        const float8 g2 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[2][n_loc][s][0]));
        const float8 g3 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[3][n_loc][s][0]));

        ushort ob[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float acc = 0.0f;
            acc = fma(g0[r], q4t_bf16_to_f32(h0[r]), acc);
            acc = fma(g1[r], q4t_bf16_to_f32(h1[r]), acc);
            acc = fma(g2[r], q4t_bf16_to_f32(h2[r]), acc);
            acc = fma(g3[r], q4t_bf16_to_f32(h3[r]), acc);
            ob[r] = q4t_f32_to_bf16(acc * 0.25f);
        }
        const int mb = H * 2;
        if (m0 + r_base + 8 <= M) {
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)mixed_out, mb, M, mb, (int2)(nb_h * 16, m0 + r_base), ob);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r_base + r;
                if (gm < M) mixed_out[(long)gm * H + d] = ob[r];
            }
        }
    }
}
#endif // !XE_TARGET_DG2

// 8d2. Opt-in W8A8 prefill HC (XE_HC_W8A8=1): INT8 DPAS for both HC projections, no weight unpack.
//      hn is quantized per (row, stream): one FP32 scale per H-wide stream, the 1/4 of K that the down
//      projection's K-split sub-group owns, so each int32 DPAS chain is scaled once in the epilogue.
//      Y_lr is quantized per row by qwen4_hc_lr_actq8 (K_lr = 256 or 320). Rounding: rint(clamp(x * 127 / amax)).
//      Lossy against the W8A16 default (INT8 activations), hence opt-in and fail-closed in launch_hc.
//      X / Y_lr, W and hn tiles are prefetched to L1 ahead of their loads (same scheme as the W8A16
//      prefill kernels above).

// hn [M, 4H] BF16 -> hn_i8 [M, 4H] INT8 + hn_sx [M, 4] = amax(stream) / 127. Each SG owns 128 elements.
// Grid: (4, M, 1), Local: (H / 8, 1, 1). H % 128 == 0, H <= 4096.
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_norm_actq8_pre(
    global const ushort* restrict hn,     // [M, 4H] BF16
    global char*         restrict hn_i8,  // [M, 4H] INT8
    global float*        restrict hn_sx,  // [M, 4] FP32
    const int H
) {
    local float s_max[32];
    const int s    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int nsg  = H >> 7;
    const long base = (long)m * 4 * H + (long)s * H + (long)sg * 128;

    const ushort8 xv = intel_sub_group_block_read_us8(hn + base);
    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) lmax = fmax(lmax, fabs(q4t_bf16_to_f32(xv[j])));
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    for (int i = 1; i < nsg; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) hn_sx[(long)m * 4 + s] = amax / 127.0f;
    const float inv_s = 127.0f / amax;
    uchar o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = (uchar)(char)(int)rint(clamp(q4t_bf16_to_f32(xv[j]) * inv_s, -127.0f, 127.0f));
    intel_sub_group_block_write_uc8((global uchar*)hn_i8 + base, vload8(0, o));
}
#endif // QWEN4_I8_TIERS_DECODE128_ONLY

// Row-scale vector of 8 consecutive rows held as lanes OFF..OFF+7 of V.
#define Q4T_BCAST8(V, OFF) (float8)(sub_group_broadcast((V), (OFF) + 0), sub_group_broadcast((V), (OFF) + 1), \
                                    sub_group_broadcast((V), (OFF) + 2), sub_group_broadcast((V), (OFF) + 3), \
                                    sub_group_broadcast((V), (OFF) + 4), sub_group_broadcast((V), (OFF) + 5), \
                                    sub_group_broadcast((V), (OFF) + 6), sub_group_broadcast((V), (OFF) + 7))
// One i8 DPAS on the 8-row block RB (0..3: k32 step kb, 4..7: step kb + 1) of a 32-row x 64-byte Xi8 tile.
#define Q4T_HC_MM(XB, RB, B, C) \
    C = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(__builtin_shufflevector(XB, XB, 8 * (RB), 8 * (RB) + 1, \
        8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7)), B, C)

// W8A8 HC down + SiLU (32M x 64N, 16 SGs = 4 streams x 4 column blocks of 16, SLM stream reduction, 256-GRF).
// Sub-group (s, sn) runs the int32 chain of stream s (K range [s*H, (s+1)*H)) over 64-byte Xi8 rows, scales it
// by hn_sx[row, s] and the SLM sum over the 4 streams (order 0..3) is scaled by W_sc / 4 before SiLU.
// Grid: (ceil(N/64), ceil(M/32), 1), Local: (256, 1, 1). K = 4H, H % 64 == 0.
#if !defined(XE_TARGET_DG2) && !defined(QWEN4_I8_TIERS_DECODE128_ONLY) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a8_pre(
    global const char*   restrict Xi8,         // [M, K] INT8
    global const float*  restrict Sx,          // [M, 4] FP32
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict W_sc,        // [N] FP32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int n_wg = (int)get_group_id(0) * 64;
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..15
    const int lane = lid & 15;
    const int sk   = sg >> 2;    // 0..3 (stream)
    const int sn   = sg & 3;     // 0..3 (16-col block)

    if (has_inj && get_group_id(0) == 0 && lid < 32) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                long b = (long)gm * 16 + r;
                float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int nb = (n_wg >> 4) + sn;
    const bool live = (nb * 16 < N);
    const int k32_tot = K >> 5;
    const int kb0 = sk * (k32_tot >> 2);
    const int kb1 = kb0 + (k32_tot >> 2);
    global const uint* w_nb = live ? (W_vnni + (long)nb * k32_tot * 128) : W_vnni;
    // Each w_nb slice ([k32_tot * 8, 16] uint, 64-byte pitch): 16 rows x 16 uints = the two 512-byte tiles
    // of one kb += 2 iteration in a single L1 prefetch.
    #define Q4T_DN8_PFW(KB) \
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    if (live) {
        // Prefetch the first two kb += 2 iterations of W and X into L1 before entering the loop.
        if (kb0 < kb1) {
            if (sn == 0) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)(kb0 * 16, m0));
            Q4T_DN8_PFW(kb0);
        }
        if (kb0 + 2 < kb1) {
            if (sn == 0) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)((kb0 + 2) * 16, m0));
            Q4T_DN8_PFW(kb0 + 2);
        }
        for (int kb = kb0; kb < kb1; kb += 2) {
            if (kb + 4 < kb1) {
                if (sn == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Xi8, K, M, K, (int2)((kb + 4) * 16, m0));
                }
                Q4T_DN8_PFW(kb + 4);
            }
            const q4t_ushort64 x = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Xi8, K - 1, M - 1, K - 1, (int2)(kb * 16, m0));
            const int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
            const int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128));
            Q4T_HC_MM(x, 0, b0, c0); Q4T_HC_MM(x, 1, b0, c1); Q4T_HC_MM(x, 2, b0, c2); Q4T_HC_MM(x, 3, b0, c3);
            Q4T_HC_MM(x, 4, b1, c0); Q4T_HC_MM(x, 5, b1, c1); Q4T_HC_MM(x, 6, b1, c2); Q4T_HC_MM(x, 7, b1, c3);
        }
    }
    #undef Q4T_DN8_PFW

    // Stream scales of rows m0 + lane (sxa) and m0 + 16 + lane (sxb); rows >= M scale to 0.
    const float sxa = (m0 + lane < M)      ? Sx[(long)(m0 + lane) * 4 + sk]      : 0.0f;
    const float sxb = (m0 + 16 + lane < M) ? Sx[(long)(m0 + 16 + lane) * 4 + sk] : 0.0f;
    local float red[4][4][4][128] __attribute__((aligned(64)));
    #define Q4T_DN8_PUT(ACC, MG, SXV) intel_sub_group_block_write8((local uint*)&red[sk][sn][MG][0], as_uint8(convert_float8(ACC) * (SXV)))
    Q4T_DN8_PUT(c0, 0, Q4T_BCAST8(sxa, 0)); Q4T_DN8_PUT(c1, 1, Q4T_BCAST8(sxa, 8));
    Q4T_DN8_PUT(c2, 2, Q4T_BCAST8(sxb, 0)); Q4T_DN8_PUT(c3, 3, Q4T_BCAST8(sxb, 8));
    #undef Q4T_DN8_PUT
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!live) return;

    // Sub-group (sk, sn) finishes rows [sk * 8, sk * 8 + 8) of column block sn.
    const int r_base = sk * 8;
    const int col = nb * 16 + lane;
    const float sc = W_sc[col] * 0.25f;
    #define Q4T_DN8_GET(S) as_float8(intel_sub_group_block_read8((const local uint*)&red[S][sn][sk][0]))
    const float8 xs = (Q4T_DN8_GET(0) + Q4T_DN8_GET(1) + Q4T_DN8_GET(2) + Q4T_DN8_GET(3)) * sc;
    #undef Q4T_DN8_GET
    float y[8];
    vstore8(xs / (1.0f + native_exp(-xs)), 0, y);
    ushort ob[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16(y[r]);
    if (m0 + r_base + 8 <= M) {
        const int yb = N * 2;
        intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)(nb * 16, m0 + r_base), ob);
    } else {
        for (int r = 0; r < 8; ++r) {
            const int gm = m0 + r_base + r;
            if (gm < M) Y_lr[(long)gm * N + col] = ob[r];
        }
    }
}
#endif // !XE_TARGET_DG2 && !QWEN4_I8_TIERS_DECODE128_ONLY

// W8A8 HC up + fused sigmoid-gate 4-stream mix (64M x 64N, 4 SGs of 64M x 16N, 0-SLM, 256-GRF).
// Same tile, hn epilogue and store as qwen4_hc_up_w8a16_pre; the gate pre-activation is
// (float)acc * Y_sx[row] * W_up_sc[col].
// Grid: (ceil(H/64), ceil(M/64), 1), Local: (64, 1, 1). K_lr % 64 == 0.
#if !defined(XE_TARGET_DG2) && !defined(QWEN4_I8_TIERS_DECODE128_ONLY) // flat LSC block read: Xe2 only
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a8_pre(
    global const char*   restrict Y_i8,      // [M, K_lr] INT8
    global const float*  restrict Y_sx,      // [M] FP32
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H,
    const int K_lr
) {
    const int n_wg = (int)get_group_id(0) * 64;
    const int m0   = (int)get_group_id(1) * 64;
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15

    const int nb_h = (n_wg >> 4) + sg;
    const int d    = nb_h * 16 + lane;
    if (nb_h * 16 >= H) return;
    const int h16  = H >> 4;
    const int nkb  = K_lr >> 5;
    const int hnb  = 4 * H * 2;

    // Row scales: lane l of sx[j] holds row m0 + 16 j + l.
    float sx[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) sx[j] = (m0 + 16 * j + lane < M) ? Y_sx[m0 + 16 * j + lane] : 0.0f;

    float8 mix0 = (float8)(0.0f), mix1 = (float8)(0.0f), mix2 = (float8)(0.0f), mix3 = (float8)(0.0f);
    float8 mix4 = (float8)(0.0f), mix5 = (float8)(0.0f), mix6 = (float8)(0.0f), mix7 = (float8)(0.0f);

    // The 64-byte Y_i8 tiles (each covering two k32 steps) reach L1 two iterations ahead of the flat 2D reads.
    #define Q4T_UP8_PFY(KB) { \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_i8, K_lr, M, K_lr, (int2)((KB) * 16, m0)); \
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_i8, K_lr, M, K_lr, (int2)((KB) * 16, m0 + 32)); }
    if (nkb > 0) Q4T_UP8_PFY(0);
    if (nkb > 2) Q4T_UP8_PFY(2);

    for (int s = 0; s < 4; ++s) {
        const int nb = s * h16 + nb_h;
        global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;
        // Each w_nb slice ([nkb * 8, 16] uint, 64-byte pitch): 16 rows x 16 uints = the two 512-byte tiles
        // of one kb += 2 iteration in a single L1 prefetch.
        #define Q4T_UP8_PFW(KB) \
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (KB) * 8))
        if (nkb > 0) Q4T_UP8_PFW(0);
        if (nkb > 2) Q4T_UP8_PFW(2);
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 +  0));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 + 16));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 + 32));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 + 48));

        int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
        int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
        for (int kb = 0; kb < nkb; kb += 2) {
            if (kb + 4 < nkb) {
                Q4T_UP8_PFY(kb + 4);
                Q4T_UP8_PFW(kb + 4);
            }
            const q4t_ushort64 x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Y_i8, K_lr - 1, M - 1, K_lr - 1, (int2)(kb * 16, m0));
            const q4t_ushort64 x1 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2((long)Y_i8, K_lr - 1, M - 1, K_lr - 1, (int2)(kb * 16, m0 + 32));
            const int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)kb * 128));
            const int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128));
            // Consecutive groups alternate between the rows 0..31 and rows 32..63 accumulators.
            Q4T_HC_MM(x0, 0, b0, c0); Q4T_HC_MM(x0, 1, b0, c1); Q4T_HC_MM(x0, 2, b0, c2); Q4T_HC_MM(x0, 3, b0, c3);
            Q4T_HC_MM(x1, 0, b0, c4); Q4T_HC_MM(x1, 1, b0, c5); Q4T_HC_MM(x1, 2, b0, c6); Q4T_HC_MM(x1, 3, b0, c7);
            Q4T_HC_MM(x0, 4, b1, c0); Q4T_HC_MM(x0, 5, b1, c1); Q4T_HC_MM(x0, 6, b1, c2); Q4T_HC_MM(x0, 7, b1, c3);
            Q4T_HC_MM(x1, 4, b1, c4); Q4T_HC_MM(x1, 5, b1, c5); Q4T_HC_MM(x1, 6, b1, c6); Q4T_HC_MM(x1, 7, b1, c7);
        }
        #undef Q4T_UP8_PFW
        const float wsc = W_up_sc[s * H + d];
        ushort h_blk[16];
        #define Q4T_MIX16_I8(CA, CB, MA, MB, ROFF) { \
            intel_sub_group_2d_block_read_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, m0 + (ROFF)), h_blk); \
            const float8 ua = convert_float8(CA) * Q4T_BCAST8(sx[(ROFF) >> 4], 0) * wsc; \
            const float8 ub = convert_float8(CB) * Q4T_BCAST8(sx[(ROFF) >> 4], 8) * wsc; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) { \
                (MA)[r] = fma(1.0f / (1.0f + native_exp(-ua[r])), q4t_bf16_to_f32(h_blk[r]), (MA)[r]); \
                (MB)[r] = fma(1.0f / (1.0f + native_exp(-ub[r])), q4t_bf16_to_f32(h_blk[8 + r]), (MB)[r]); \
            } \
        }
        Q4T_MIX16_I8(c0, c1, mix0, mix1,  0);
        Q4T_MIX16_I8(c2, c3, mix2, mix3, 16);
        Q4T_MIX16_I8(c4, c5, mix4, mix5, 32);
        Q4T_MIX16_I8(c6, c7, mix6, mix7, 48);
        #undef Q4T_MIX16_I8
    }
    #undef Q4T_UP8_PFY

    const int mb = H * 2;
    if (m0 + 64 <= M) {
        ushort ob[8];
        #define Q4T_UP8_BW(MV, ROFF) { \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16((MV)[r] * 0.25f); \
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)mixed_out, mb, M, mb, (int2)(nb_h * 16, m0 + (ROFF)), ob); \
        }
        Q4T_UP8_BW(mix0,  0); Q4T_UP8_BW(mix1,  8); Q4T_UP8_BW(mix2, 16); Q4T_UP8_BW(mix3, 24);
        Q4T_UP8_BW(mix4, 32); Q4T_UP8_BW(mix5, 40); Q4T_UP8_BW(mix6, 48); Q4T_UP8_BW(mix7, 56);
        #undef Q4T_UP8_BW
    } else {
        #define Q4T_UP8_SC(MV, ROFF) { \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) { \
                const int gm = m0 + (ROFF) + r; \
                if (gm < M) mixed_out[(long)gm * H + d] = q4t_f32_to_bf16((MV)[r] * 0.25f); \
            } \
        }
        Q4T_UP8_SC(mix0,  0); Q4T_UP8_SC(mix1,  8); Q4T_UP8_SC(mix2, 16); Q4T_UP8_SC(mix3, 24);
        Q4T_UP8_SC(mix4, 32); Q4T_UP8_SC(mix5, 40); Q4T_UP8_SC(mix6, 48); Q4T_UP8_SC(mix7, 56);
        #undef Q4T_UP8_SC
    }
}
#endif // !XE_TARGET_DG2 && !QWEN4_I8_TIERS_DECODE128_ONLY
#undef Q4T_HC_MM
#undef Q4T_BCAST8

// 8e. Zero-Atomic Split-K8 W8A16 VNNI HC Down Proj (128-GRF, 0-spill, 2048 SGs = 100% B70 wave!)
//     Splits K into 8 WGs per 16-col N-block (128 WGs x 16 SGs = 2048 SGs for N=256), reduces 16 SGs in SLM,
//     and writes 8 FP32 partials [8, 8, N] straight to L2 (8..64 KiB) with ZERO device fences and ZERO atomics.
//     qwen4_hc_up_w8a16_dec_f_sk8_m1 fuses the 8-partial sum + SiLU directly into its A_slm load!
//     Grid: (8 * ceil(N/16), 1, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a16_dec_sk8(
    global const ushort* restrict X_bf16,      // [M, K] BF16 (d_hc_norm_)
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global float*        restrict part_buf,    // [8, 8, N] FP32 partials (L2-resident!)
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj,
    global uint* restrict tp_epoch_bump
) {
    const int gid  = (int)get_group_id(0);
    const int nb   = gid >> 3;
    const int s    = gid & 7;   // split 0..7
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;  // 0..15
    const int lane = lid & 15;
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            const long b = (long)m * 16 + lane;
            const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    const int k32_tot = K >> 5;
    const int kb_s0   = (s * k32_tot) >> 3;
    const int kb_s1   = ((s + 1) * k32_tot) >> 3;
    const int xb      = K * 2;
    global const uint* w_nb = W_vnni + (long)nb * k32_tot * 128;

    // Each SG owns tiles kb_s0+sg, +16, ... (2 per SG at K=8192). Both loads of a pair are issued before either is
    // consumed: one VRAM round trip instead of two. An odd tail re-reads its own tile (valid, unused).
    local float s_acc[8][16][16] __attribute__((aligned(64))); // [r][sg][lane] = 8 KiB
    if (M == 1) {
        float acc = 0.0f;
        for (int kb = kb_s0 + sg; kb < kb_s1; kb += 32) {
            const bool two = kb + 16 < kb_s1;
            const int kb1 = two ? kb + 16 : kb;
            const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)kb * 128);
            const uint8 w1 = intel_sub_group_block_read8(w_nb + (long)kb1 * 128);
            const ushort2 x0 = intel_sub_group_block_read_us2(X_bf16 + kb * 32);   // (X[k0+lane], X[k0+16+lane])
            const ushort2 x1 = intel_sub_group_block_read_us2(X_bf16 + kb1 * 32);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x0.s0, q4t_i8x16_to_bf16(w0.lo), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x0.s1, q4t_i8x16_to_bf16(w0.hi), acc);
            if (two) {
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x1.s0, q4t_i8x16_to_bf16(w1.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x1.s1, q4t_i8x16_to_bf16(w1.hi), acc);
            }
        }
        s_acc[0][sg][lane] = acc;
    } else {
        float8 acc = (float8)(0.0f);
        for (int kb = kb_s0 + sg; kb < kb_s1; kb += 32) {
            const bool two = kb + 16 < kb_s1;
            const int kb1 = two ? kb + 16 : kb;
            const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)kb * 128);
            const uint8 w1 = intel_sub_group_block_read8(w_nb + (long)kb1 * 128);
            ushort ab0[16], ab1[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, 0), ab0);
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb1 << 5, 0), ab1);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[0])), q4t_i8x16_to_bf16(w0.lo), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[8])), q4t_i8x16_to_bf16(w0.hi), acc);
            if (two) {
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab1[0])), q4t_i8x16_to_bf16(w1.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab1[8])), q4t_i8x16_to_bf16(w1.hi), acc);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) s_acc[r][sg][lane] = acc[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // SG r reduces row r: 16 partials x 16 columns are contiguous, so two SLM block reads replace 16 gathers.
    const int col = nb * 16 + lane;
    if (sg < M && col < N) {
        const float8 lo = as_float8(intel_sub_group_block_read8((const local uint*)&s_acc[sg][0][0]));
        const float8 hi = as_float8(intel_sub_group_block_read8((const local uint*)&s_acc[sg][8][0]));
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += lo[i];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += hi[i];
        part_buf[((long)s * 8 + sg) * N + col] = sum;
    }
}

// 8f. M=1 W8A16 VNNI HC Up Proj + Fused Split-K8 Reduction/SiLU + 4-Stream Mix + Optional FWHT128 (128-GRF, 0-spill)
//     Consumes part_buf [8, 8, K_lr] from qwen4_hc_down_w8a16_dec_sk8 directly out of L2 cache.
//     Grid: (H/16, 1, 1), Local: (64, 1, 1) [4 SGs = 1 SG per stream s=0..3]
//     Only 4*H/16 = 512 independent DPAS chains exist at M=1 (one per 16-column tile), so the grid cannot
//     grow without reordering FP32 adds. Throughput therefore comes from bytes in flight per thread: every
//     global load (all 8 weight tiles, hn, W_up_sc) is issued before the first value is consumed, so the
//     weight fetch overlaps the partial reduction and barrier instead of running one tile at a time.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_dec_f_sk8_m1(
    global const float*  restrict dn_part,   // [8, 8, K_lr] FP32 from hc_down_w8a16_dec_sk8 (row 0 used)
    global const float*  restrict W_dn_sc,   // [K_lr] FP32 down-proj row scales
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [1, 4*H] BF16
    global ushort*                mixed_out, // [1, H] BF16
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [1, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int nb_h = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int s    = lid >> 4; // stream 0..3
    const int lane = lid & 15;
    const int d    = nb_h * 16 + lane;
    const int col0 = s * H + nb_h * 16;
    const int nkb  = K_lr >> 5;
    global const uint* w_nb = W_up_vnni + (long)(s * (H >> 4) + nb_h) * nkb * 128;

    local ushort A_slm[320] __attribute__((aligned(64)));    // BF16 Y_lr
    local float  mix_slm[4][16];

    const uint8 w0 = intel_sub_group_block_read8(w_nb + 0 * 128);
    const uint8 w1 = intel_sub_group_block_read8(w_nb + 1 * 128);
    const uint8 w2 = intel_sub_group_block_read8(w_nb + 2 * 128);
    const uint8 w3 = intel_sub_group_block_read8(w_nb + 3 * 128);
    const uint8 w4 = intel_sub_group_block_read8(w_nb + 4 * 128);
    const uint8 w5 = intel_sub_group_block_read8(w_nb + 5 * 128);
    const uint8 w6 = intel_sub_group_block_read8(w_nb + 6 * 128);
    const uint8 w7 = intel_sub_group_block_read8(w_nb + 7 * 128);
    const ushort hv = intel_sub_group_block_read_us(hn + col0);
    const float wsc = as_float(intel_sub_group_block_read((global const uint*)W_up_sc + col0));

    // Reduce 8 L2-resident partials in exact ascending order 0..7 + SiLU + BF16 into A_slm.
    for (int base = lid * 4; base < K_lr; base += 256) {
        const float4 sc = vload4(0, W_dn_sc + base) * 0.25f;
        float4 sum = vload4(0, dn_part + (long)0 * K_lr + base);
        sum += vload4(0, dn_part + (long)8 * K_lr + base);
        sum += vload4(0, dn_part + (long)16 * K_lr + base);
        sum += vload4(0, dn_part + (long)24 * K_lr + base);
        sum += vload4(0, dn_part + (long)32 * K_lr + base);
        sum += vload4(0, dn_part + (long)40 * K_lr + base);
        sum += vload4(0, dn_part + (long)48 * K_lr + base);
        sum += vload4(0, dn_part + (long)56 * K_lr + base);
        const float4 x = sum * sc;
        A_slm[base + 0] = q4t_f32_to_bf16(x.s0 / (1.0f + native_exp(-x.s0)));
        A_slm[base + 1] = q4t_f32_to_bf16(x.s1 / (1.0f + native_exp(-x.s1)));
        A_slm[base + 2] = q4t_f32_to_bf16(x.s2 / (1.0f + native_exp(-x.s2)));
        A_slm[base + 3] = q4t_f32_to_bf16(x.s3 / (1.0f + native_exp(-x.s3)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Single-row DPAS (8x1), same k-ascending add chain as row 0 of the 8x8 form in qwen4_hc_up_w8a16_dec_f.
    // Block read lane i gets A_slm[j*16 + i], j = 0..7: j = 2*tile + half.
    const ushort8 a03 = intel_sub_group_block_read_us8((const local ushort*)A_slm);
    const ushort8 a47 = intel_sub_group_block_read_us8((const local ushort*)A_slm + 128);
    float acc = 0.0f;
    #define Q4T_UP1(A, W) acc = intel_sub_group_bf16_bf16_matrix_mad_k16((short)(A), q4t_i8x16_to_bf16(W), acc)
    Q4T_UP1(a03.s0, w0.lo); Q4T_UP1(a03.s1, w0.hi); Q4T_UP1(a03.s2, w1.lo); Q4T_UP1(a03.s3, w1.hi);
    Q4T_UP1(a03.s4, w2.lo); Q4T_UP1(a03.s5, w2.hi); Q4T_UP1(a03.s6, w3.lo); Q4T_UP1(a03.s7, w3.hi);
    Q4T_UP1(a47.s0, w4.lo); Q4T_UP1(a47.s1, w4.hi); Q4T_UP1(a47.s2, w5.lo); Q4T_UP1(a47.s3, w5.hi);
    Q4T_UP1(a47.s4, w6.lo); Q4T_UP1(a47.s5, w6.hi); Q4T_UP1(a47.s6, w7.lo); Q4T_UP1(a47.s7, w7.hi);
    for (int kb = 8; kb < nkb; ++kb) {
        const uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb * 128);
        Q4T_UP1(A_slm[kb * 32 + lane], wv.lo);
        Q4T_UP1(A_slm[kb * 32 + 16 + lane], wv.hi);
    }
    #undef Q4T_UP1

    const float g = 1.0f / (1.0f + native_exp(-(acc * wsc)));
    mix_slm[s][lane] = g * q4t_bf16_to_f32(hv);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (s == 0) {
        const float tot = mix_slm[0][lane] + mix_slm[1][lane] + mix_slm[2][lane] + mix_slm[3][lane];
        mixed_out[d] = q4t_f32_to_bf16(tot * 0.25f);
    }
    if (rot_out == 0) return;

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (nb_h >> 3)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 7u) == 7u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (nb_h >> 3) << 7;
    if (s == 0) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// 8g. Tiny Split-K8 Partial Reduction + SiLU -> Y_lr for M=2..8 (128-GRF, 0-spill, ~1.5 us/call!)
//     Avoids 128x redundant L2 reduction across hc_up WGs when M >= 2.
//     Exact same 0..7 ascending sum + native_exp SiLU as qwen4_hc_up_w8a16_dec_f_sk8_m1 (bit-exact M=1..8!).
//     Grid: (M, 1, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_sk8_reduce(
    global const float* restrict dn_part,  // [8, 8, K_lr] FP32 from hc_down_w8a16_dec_sk8
    global const float* restrict W_dn_sc,  // [K_lr] FP32 down-proj row scales
    global ushort*      restrict Y_lr,     // [M, K_lr] BF16
    const int K_lr
) {
    const int r   = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    global ushort* yr = Y_lr + (long)r * K_lr;
    for (int base = lid * 4; base < K_lr; base += 256) {
        const float4 sc = vload4(0, W_dn_sc + base) * 0.25f;
        float4 sum = vload4(0, dn_part + ((long)0 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)1 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)2 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)3 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)4 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)5 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)6 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)7 * 8 + r) * K_lr + base);
        const float4 x = sum * sc;
        yr[base + 0] = q4t_f32_to_bf16(x.s0 / (1.0f + native_exp(-x.s0)));
        yr[base + 1] = q4t_f32_to_bf16(x.s1 / (1.0f + native_exp(-x.s1)));
        yr[base + 2] = q4t_f32_to_bf16(x.s2 / (1.0f + native_exp(-x.s2)));
        yr[base + 3] = q4t_f32_to_bf16(x.s3 / (1.0f + native_exp(-x.s3)));
    }
}

// -------------------------------------------------------------------------
// 8h. Wave 7B Zero-Atomic Split-K4 W8A16 VNNI HC Down Proj (128-GRF, 0-spill, M-invariant M = 1..8)
//     64 WGs x 8 SGs (for N=256), 4 K-splits, 4 KiB SLM, 32 KiB L2 partials [4, 8, N].
//     Each SG streams a contiguous K-tile slice with 2-stage pipelined W loads, reduces across 8 SGs
//     in 1 SLM block_read8 per row, and writes FP32 partials with zero atomics and zero device fences.
//     Grid: (4 * ceil(N/16), 1, 1), Local: (128, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a16_dec_sk4(
    global const ushort* restrict X_bf16,      // [M, K] BF16 (d_hc_norm_)
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global float*        restrict part_buf,    // [4, 8, N] FP32 partials (32 KiB L2-resident!)
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj,
    global uint* restrict tp_epoch_bump
) {
    const int gid  = (int)get_group_id(0);
    const int nb   = gid >> 2;
    const int s    = gid & 3;   // split 0..3
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;  // 0..7
    const int lane = lid & 15;
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            const long b = (long)m * 16 + lane;
            const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    const int k32_tot = K >> 5;
    const int kb_s0   = (s * k32_tot) >> 2;
    const int kb_s1   = ((s + 1) * k32_tot) >> 2;
    const int k32_str = kb_s1 - kb_s0;
    const int kb_sg0  = kb_s0 + ((sg * k32_str) >> 3);
    const int kb_sg1  = kb_s0 + (((sg + 1) * k32_str) >> 3);
    const int xb      = K * 2;
    global const uint* w_nb = W_vnni + (long)nb * k32_tot * 128;

    local float s_acc[8][8][16] __attribute__((aligned(64))); // [r][sg][lane] = 4 KiB
    if (M == 1) {
        float acc = 0.0f;
        if (kb_sg0 < kb_sg1) {
            uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb_sg0 * 128);
            for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
                const ushort2 x0 = intel_sub_group_block_read_us2(X_bf16 + (kb << 5));
                const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, kb_sg1 - 1) * 128);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x0.s0, q4t_i8x16_to_bf16(wv.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x0.s1, q4t_i8x16_to_bf16(wv.hi), acc);
                wv = wn;
            }
        }
        s_acc[0][sg][lane] = acc;
    } else {
        float8 acc = (float8)(0.0f);
        if (kb_sg0 < kb_sg1) {
            uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb_sg0 * 128);
            for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, 0), ab);
                const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, kb_sg1 - 1) * 128);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), q4t_i8x16_to_bf16(wv.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), q4t_i8x16_to_bf16(wv.hi), acc);
                wv = wn;
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) s_acc[r][sg][lane] = acc[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int col = nb * 16 + lane;
    if (sg < M && col < N) {
        const float8 p = as_float8(intel_sub_group_block_read8((const local uint*)&s_acc[sg][0][0]));
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += p[i];
        part_buf[((long)s * 8 + sg) * N + col] = sum;
    }
}

// 8i. Wave 7B Split-K4 Partial Reduction + Exact FP32 SiLU -> Y_lr for all M = 1..8 (128-GRF, 0-spill)
//     Grid: (M, 1, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_sk4_reduce(
    global const float* restrict dn_part,  // [4, 8, K_lr] FP32 from hc_down_w8a16_dec_sk4
    global const float* restrict W_dn_sc,  // [K_lr] FP32 down-proj row scales
    global ushort*      restrict Y_lr,     // [M, K_lr] BF16
    const int K_lr
) {
    const int r   = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    global ushort* yr = Y_lr + (long)r * K_lr;
    for (int base = lid * 4; base < K_lr; base += 256) {
        const float4 sc = vload4(0, W_dn_sc + base) * 0.25f;
        float4 sum = vload4(0, dn_part + ((long)0 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)1 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)2 * 8 + r) * K_lr + base);
        sum += vload4(0, dn_part + ((long)3 * 8 + r) * K_lr + base);
        const float4 x = sum * sc;
        yr[base + 0] = q4t_f32_to_bf16(x.s0 / (1.0f + exp(-x.s0)));
        yr[base + 1] = q4t_f32_to_bf16(x.s1 / (1.0f + exp(-x.s1)));
        yr[base + 2] = q4t_f32_to_bf16(x.s2 / (1.0f + exp(-x.s2)));
        yr[base + 3] = q4t_f32_to_bf16(x.s3 / (1.0f + exp(-x.s3)));
    }
}

// 8j. Wave 7B Fast W8A16 VNNI HC Up Proj + Exact FP32 Sigmoid 4-Stream Mix + Optional FWHT128 (128-GRF, 0-spill)
//     2 N-blocks x 4 streams = 8 SGs/WG; direct L1 2d_block_read / block_read_us2 of Y_lr eliminates A_slm + barrier!
//     Prefetches hn via 2d_block_prefetch_16b_16r16x1c before kb loop and loads via 2d_block_read_16b_8r16x1c.
//     M-invariant across M = 1..8 (exact same k-ascending DPAS, FP32 1/(1+exp(-u)), and 0..3 stream add order).
//     Grid: (H/32, 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_dec_fast(
    global const ushort* restrict Y_lr,      // [M, K_lr] BF16
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*                mixed_out, // [M, H] BF16
    const int M,
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [M, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = lid >> 4;              // 0..7
    const int lane  = lid & 15;              // 0..15
    const int sn    = sg >> 2;               // 0..1 (N-block within WG)
    const int s     = sg & 3;                // 0..3 (stream)
    const int nb_h  = wg_id * 2 + sn;
    const int d     = nb_h * 16 + lane;
    const int h16   = H >> 4;
    const int nb    = s * h16 + nb_h;
    const int nkb   = K_lr >> 5;             // 8 (256) or 10 (320)
    const int yb    = K_lr * 2;
    const int hnb   = 4 * H * 2;
    const int col_s = s * H + d;
    global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;

    local float mix_slm[2][4][8][16] __attribute__((aligned(64))); // 4 KiB: [sn][s][r][lane]

    // Prefetch hn and first weight blocks into L1 before starting the kb loop.
    intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0));
    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 0));
    if (2 < nkb) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 16));
    }
    const float wsc = W_up_sc[col_s];

    if (M == 1) {
        float a1 = 0.0f;
        uint8 wv = intel_sub_group_block_read8(w_nb);
        for (int kb = 0; kb < nkb; ++kb) {
            if (((kb & 1) == 0) && (kb + 4 < nkb)) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (kb + 4) * 8));
            }
            const ushort2 x = intel_sub_group_block_read_us2(Y_lr + (kb << 5));
            const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
            a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s0, q4t_i8x16_to_bf16(wv.lo), a1);
            a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s1, q4t_i8x16_to_bf16(wv.hi), a1);
            wv = wn;
        }
        ushort h_blk[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0), h_blk);
        const float u = a1 * wsc;
        const float g = 1.0f / (1.0f + exp(-u));
        mix_slm[sn][s][0][lane] = g * q4t_bf16_to_f32(h_blk[0]);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (s == 0) {
            const float tot = ((mix_slm[sn][0][0][lane] + mix_slm[sn][1][0][lane]) +
                               mix_slm[sn][2][0][lane]) + mix_slm[sn][3][0][lane];
            mixed_out[d] = q4t_f32_to_bf16(tot * 0.25f);
        }
    } else {
        float8 acc = (float8)(0.0f);
        uint8 wv = intel_sub_group_block_read8(w_nb);
        for (int kb = 0; kb < nkb; ++kb) {
            if (((kb & 1) == 0) && (kb + 4 < nkb)) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (kb + 4) * 8));
            }
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)Y_lr, yb, M, yb, (int2)(kb << 5, 0), ab);
            const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), q4t_i8x16_to_bf16(wv.lo), acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), q4t_i8x16_to_bf16(wv.hi), acc);
            wv = wn;
        }
        ushort h_blk[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0), h_blk);
        float8 mv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float val = 0.0f;
            if (r < M) {
                const float u = acc[r] * wsc;
                const float g = 1.0f / (1.0f + exp(-u));
                val = g * q4t_bf16_to_f32(h_blk[r]);
            }
            mv[r] = val;
        }
        intel_sub_group_block_write8((local uint*)&mix_slm[sn][s][0][0], as_uint8(mv));
        barrier(CLK_LOCAL_MEM_FENCE);
        if (s == 0) {
            float8 tot = as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][0][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][1][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][2][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][3][0][0]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) mixed_out[(long)r * H + d] = q4t_f32_to_bf16(tot[r] * 0.25f);
            }
        }
    }
    if (rot_out == 0) return;

    // 4 WGs (32 cols each) cover one 128-col FWHT block; the 4th WG rotates all M <= 8 rows across 8 SGs.
    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (wg_id >> 2)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (wg_id >> 2) << 7;
    if (sg < M) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[(long)sg * H + k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[(long)sg * H + base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// 8k. Wave 7B Fused Split-K4 Reduce + Fast W8A16 HC Up + 4-Stream Mix + Optional FWHT128 for M = 1 (128-GRF, 0-spill)
//     Eliminates 81 qwen4_hc_down_sk4_reduce launches at M=1 while matching sk4_reduce + hc_up_w8a16_dec_fast
//     bit-for-bit (0-ULP M=1..8 invariance: identical 0..3 split add order, exact FP32 exp() SiLU/sigmoid,
//     identical k-ascending DPAS and 0..3 stream mix order).
//     Grid: (H/32, 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_dec_fast_sk4_m1(
    global const float*  restrict dn_part,   // [4, 8, K_lr] FP32 from hc_down_w8a16_dec_sk4
    global const float*  restrict W_dn_sc,   // [K_lr] FP32 down-proj row scales
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [1, 4*H] BF16
    global ushort*                mixed_out, // [1, H] BF16
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [1, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = lid >> 4;              // 0..7
    const int lane  = lid & 15;              // 0..15
    const int sn    = sg >> 2;               // 0..1 (N-block within WG)
    const int s     = sg & 3;                // 0..3 (stream)
    const int nb_h  = wg_id * 2 + sn;
    const int d     = nb_h * 16 + lane;
    const int h16   = H >> 4;
    const int nb    = s * h16 + nb_h;
    const int nkb   = K_lr >> 5;             // 8 (256) or 10 (320)
    const int col_s = s * H + d;
    global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;

    local ushort A_slm[320] __attribute__((aligned(64)));       // 640 B
    local float  mix_slm[2][4][16] __attribute__((aligned(64))); // 512 B

    // Issue hn, W_up_sc, and first W_up block loads/prefetches in parallel with L2 dn_part reduction.
    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 0));
    if (2 < nkb) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 16));
    }
    const ushort hv = hn[col_s];
    const float wsc = W_up_sc[col_s];
    uint8 wv = intel_sub_group_block_read8(w_nb);

    // Cooperative 128-thread Split-K4 reduction + exact FP32 SiLU (bit-exact with qwen4_hc_down_sk4_reduce).
    for (int base = lid * 2; base < K_lr; base += 256) {
        const float2 sc = vload2(0, W_dn_sc + base) * 0.25f;
        float2 sum = vload2(0, dn_part + (long)0 * 8 * K_lr + base);
        sum += vload2(0, dn_part + (long)1 * 8 * K_lr + base);
        sum += vload2(0, dn_part + (long)2 * 8 * K_lr + base);
        sum += vload2(0, dn_part + (long)3 * 8 * K_lr + base);
        const float2 x = sum * sc;
        A_slm[base + 0] = q4t_f32_to_bf16(x.s0 / (1.0f + exp(-x.s0)));
        A_slm[base + 1] = q4t_f32_to_bf16(x.s1 / (1.0f + exp(-x.s1)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2-stage pipelined single-row DPAS (8x1), exact same k-ascending order as qwen4_hc_up_w8a16_dec_fast.
    float a1 = 0.0f;
    for (int kb = 0; kb < nkb; ++kb) {
        if (((kb & 1) == 0) && (kb + 4 < nkb)) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (kb + 4) * 8));
        }
        const ushort2 x = intel_sub_group_block_read_us2((const local ushort*)A_slm + (kb << 5));
        const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
        a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s0, q4t_i8x16_to_bf16(wv.lo), a1);
        a1 = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s1, q4t_i8x16_to_bf16(wv.hi), a1);
        wv = wn;
    }

    const float u = a1 * wsc;
    const float g = 1.0f / (1.0f + exp(-u));
    mix_slm[sn][s][lane] = g * q4t_bf16_to_f32(hv);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (s == 0) {
        const float tot = ((mix_slm[sn][0][lane] + mix_slm[sn][1][lane]) +
                           mix_slm[sn][2][lane]) + mix_slm[sn][3][lane];
        mixed_out[d] = q4t_f32_to_bf16(tot * 0.25f);
    }
    if (rot_out == 0) return;

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (wg_id >> 2)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (wg_id >> 2) << 7;
    if (sg == 0) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// 8l. Fused Split-K4 Reduce + Fast W8A16 HC Up + 4-Stream Mix + Optional FWHT128 for M = 2..8 (128-GRF, 0-spill)
//     Removes the qwen4_hc_down_sk4_reduce launch from every M = 2..8 verify HC (81 per DFlash-2 step).
//     Every WG rebuilds Y_lr [M, K_lr] in SLM from the L2-resident split-K partials with the exact
//     arithmetic of qwen4_hc_down_sk4_reduce (sum = p0 + p1 + p2 + p3, x = sum * (sc * 0.25), FP32
//     x / (1 + exp(-x)), RNE to BF16), then runs the M > 1 body of qwen4_hc_up_w8a16_dec_fast with the
//     A operand read from SLM instead of global memory. Row r of the dpas.8x8 chain sees the same
//     A values, the same W tiles and the same k-ascending order as the M = 1 dpas.8x1 chain of
//     qwen4_hc_up_w8a16_dec_fast_sk4_m1, so the M = 1..8 outputs stay bit-identical.
//     SLM layout A_blk[k / 16][r][k % 16]: one block_read_us8 returns a whole DPAS A operand
//     (lane l, component r = Y_lr[r][k0 + l]), 2 SLM messages per 32-K step instead of 16 gathers.
//     Grid: (H/32, 1, 1), Local: (128, 1, 1). K_lr <= 320, K_lr % 32 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_dec_fast_sk4_m8(
    global const float*  restrict dn_part,   // [4, 8, K_lr] FP32 from hc_down_w8a16_dec_sk4
    global const float*  restrict W_dn_sc,   // [K_lr] FP32 down-proj row scales
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*                mixed_out, // [M, H] BF16
    const int M,
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [M, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = lid >> 4;              // 0..7
    const int lane  = lid & 15;              // 0..15
    const int sn    = sg >> 2;               // 0..1 (N-block within WG)
    const int s     = sg & 3;                // 0..3 (stream)
    const int nb_h  = wg_id * 2 + sn;
    const int d     = nb_h * 16 + lane;
    const int h16   = H >> 4;
    const int nb    = s * h16 + nb_h;
    const int nkb   = K_lr >> 5;             // 8 (256) or 10 (320)
    const int hnb   = 4 * H * 2;
    const int col_s = s * H + d;
    global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;

    local ushort A_blk[20 * 128] __attribute__((aligned(64)));      // 5 KiB: [k / 16][r][k % 16]
    local float  mix_slm[2][4][8][16] __attribute__((aligned(64))); // 4 KiB: [sn][s][r][lane]

    intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0));
    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 0));
    if (2 < nkb) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 16));
    }
    const float wsc = W_up_sc[col_s];
    uint8 wv = intel_sub_group_block_read8(w_nb);

    // Cooperative Split-K4 reduction + exact FP32 SiLU for rows 0..7 (rows >= M are zero-filled).
    for (int i = lid * 2; i < 8 * K_lr; i += 256) {
        const int r = i / K_lr;
        const int k = i - r * K_lr;
        ushort y0 = 0, y1 = 0;
        if (r < M) {
            const float2 sc = vload2(0, W_dn_sc + k) * 0.25f;
            float2 sum = vload2(0, dn_part + ((long)0 * 8 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)1 * 8 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)2 * 8 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)3 * 8 + r) * K_lr + k);
            const float2 x = sum * sc;
            y0 = q4t_f32_to_bf16(x.s0 / (1.0f + exp(-x.s0)));
            y1 = q4t_f32_to_bf16(x.s1 / (1.0f + exp(-x.s1)));
        }
        vstore2((ushort2)(y0, y1), 0, A_blk + (k >> 4) * 128 + r * 16 + (k & 15));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 acc = (float8)(0.0f);
    for (int kb = 0; kb < nkb; ++kb) {
        if (((kb & 1) == 0) && (kb + 4 < nkb)) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (kb + 4) * 8));
        }
        const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
        const short8 a0 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk + (kb << 8)));
        const short8 a1 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk + (kb << 8) + 128));
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(wv.lo), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(wv.hi), acc);
        wv = wn;
    }
    ushort h_blk[8];
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0), h_blk);
    float8 mv;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float val = 0.0f;
        if (r < M) {
            const float u = acc[r] * wsc;
            const float g = 1.0f / (1.0f + exp(-u));
            val = g * q4t_bf16_to_f32(h_blk[r]);
        }
        mv[r] = val;
    }
    intel_sub_group_block_write8((local uint*)&mix_slm[sn][s][0][0], as_uint8(mv));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s == 0) {
        float8 tot = as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][0][0][0]));
        tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][1][0][0]));
        tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][2][0][0]));
        tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][3][0][0]));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) mixed_out[(long)r * H + d] = q4t_f32_to_bf16(tot[r] * 0.25f);
        }
    }
    if (rot_out == 0) return;

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (wg_id >> 2)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (wg_id >> 2) << 7;
    if (sg < M) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[(long)sg * H + k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[(long)sg * H + base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// 8n. Single-Pass Split-K4 W8A16 VNNI HC Down Proj for M = 9..16 (128-GRF, 0-spill, 0-ULP M=1 parity)
//     Reads each INT8 VNNI weight block ONCE and unpacks once across both 8-row halves (rows 0..7, 8..M-1).
//     Exact same Split-K4 / 8-SG K-partition and reduction order as qwen4_hc_down_w8a16_dec_sk4.
//     part_buf layout: [4, 16, N] FP32 (64 KiB at N=256, L2-resident).
//     Grid: (4 * ceil(N/16), 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8a16_dec_sk4_m16(
    global const ushort* restrict X_bf16,      // [M, K] BF16 (d_hc_norm_)
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global float*        restrict part_buf,    // [4, 16, N] FP32 partials
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj,
    global uint* restrict tp_epoch_bump
) {
    const int gid  = (int)get_group_id(0);
    const int nb   = gid >> 2;
    const int s    = gid & 3;   // split 0..3
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;  // 0..7
    const int lane = lid & 15;
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            const long b = (long)m * 16 + lane;
            const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    const int k32_tot = K >> 5;
    const int kb_s0   = (s * k32_tot) >> 2;
    const int kb_s1   = ((s + 1) * k32_tot) >> 2;
    const int k32_str = kb_s1 - kb_s0;
    const int kb_sg0  = kb_s0 + ((sg * k32_str) >> 3);
    const int kb_sg1  = kb_s0 + (((sg + 1) * k32_str) >> 3);
    const int xb      = K * 2;
    global const uint* w_nb = W_vnni + (long)nb * k32_tot * 128;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    if (kb_sg0 < kb_sg1) {
        uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb_sg0 * 128);
        for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
            const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, kb_sg1 - 1) * 128);
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, 0), ab);
                acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), b0, acc0);
                acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), b1, acc0);
            }
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, 8), ab);
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), b0, acc1);
                acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), b1, acc1);
            }
            wv = wn;
        }
    }

    local float s_acc[8][8][16] __attribute__((aligned(64))); // [r%8][sg][lane] = 4 KiB
    const int col = nb * 16 + lane;
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[r][sg][lane] = acc0[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < M && col < N) {
        const float8 p = as_float8(intel_sub_group_block_read8((const local uint*)&s_acc[sg][0][0]));
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += p[i];
        part_buf[((long)s * 16 + sg) * N + col] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[r][sg][lane] = acc1[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (8 + sg < M && col < N) {
        const float8 p = as_float8(intel_sub_group_block_read8((const local uint*)&s_acc[sg][0][0]));
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += p[i];
        part_buf[((long)s * 16 + 8 + sg) * N + col] = sum;
    }
}

// 8o. Single-Pass Fused Split-K4 Reduce + Fast W8A16 HC Up + 4-Stream Mix + Optional FWHT128 for M = 9..16
//     (128-GRF, 0-spill, 0-ULP bit-exact with qwen4_hc_up_w8a16_dec_fast_sk4_m1 / _m8!)
//     Reads W_up_vnni ONCE per K-block across both 8-row halves, reuses 4 KiB mix_slm across halves,
//     and fuses optional FWHT-128 across all M <= 16 rows.
//     Grid: (H/32, 1, 1), Local: (128, 1, 1). K_lr <= 320, K_lr % 32 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8a16_dec_fast_sk4_m16(
    global const float*  restrict dn_part,   // [4, 16, K_lr] FP32 from hc_down_w8a16_dec_sk4_m16
    global const float*  restrict W_dn_sc,   // [K_lr] FP32 down-proj row scales
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const float*  restrict W_up_sc,   // [4*H] FP32
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*                mixed_out, // [M, H] BF16
    const int M,
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [M, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = lid >> 4;              // 0..7
    const int lane  = lid & 15;              // 0..15
    const int sn    = sg >> 2;               // 0..1 (N-block within WG)
    const int s     = sg & 3;                // 0..3 (stream)
    const int nb_h  = wg_id * 2 + sn;
    const int d     = nb_h * 16 + lane;
    const int h16   = H >> 4;
    const int nb    = s * h16 + nb_h;
    const int nkb   = K_lr >> 5;             // 8 (256) or 10 (320)
    const int hnb   = 4 * H * 2;
    const int col_s = s * H + d;
    global const uint* w_nb = W_up_vnni + (long)nb * nkb * 128;

    local ushort A_blk[2][20 * 128] __attribute__((aligned(64)));   // 10 KiB: [half][k/16][r%8][k%16]
    local float  mix_slm[2][4][8][16] __attribute__((aligned(64))); // 4 KiB: [sn][s][r%8][lane]

    intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0));
    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 0));
    if (2 < nkb) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 16));
    }
    const float wsc = W_up_sc[col_s];
    uint8 wv = intel_sub_group_block_read8(w_nb);

    // Cooperative Split-K4 reduction + exact FP32 SiLU for rows 0..15 (rows >= M are zero-filled).
    for (int i = lid * 2; i < 16 * K_lr; i += 256) {
        const int r = i / K_lr;
        const int k = i - r * K_lr;
        ushort y0 = 0, y1 = 0;
        if (r < M) {
            const float2 sc = vload2(0, W_dn_sc + k) * 0.25f;
            float2 sum = vload2(0, dn_part + ((long)0 * 16 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)1 * 16 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)2 * 16 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)3 * 16 + r) * K_lr + k);
            const float2 x = sum * sc;
            y0 = q4t_f32_to_bf16(x.s0 / (1.0f + exp(-x.s0)));
            y1 = q4t_f32_to_bf16(x.s1 / (1.0f + exp(-x.s1)));
        }
        vstore2((ushort2)(y0, y1), 0, A_blk[r >> 3] + (k >> 4) * 128 + (r & 7) * 16 + (k & 15));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    for (int kb = 0; kb < nkb; ++kb) {
        if (((kb & 1) == 0) && (kb + 4 < nkb)) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (kb + 4) * 8));
        }
        const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
        {
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const short8 a0_0 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk[0] + (kb << 8)));
            acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0_0, b0, acc0);
            const short8 a0_1 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk[1] + (kb << 8)));
            acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0_1, b0, acc1);
        }
        {
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            const short8 a1_0 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk[0] + (kb << 8) + 128));
            acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1_0, b1, acc0);
            const short8 a1_1 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk[1] + (kb << 8) + 128));
            acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1_1, b1, acc1);
        }
        wv = wn;
    }

    // Pass 0: rows 0..7
    {
        ushort h_blk[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0), h_blk);
        float8 mv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float val = 0.0f;
            if (r < M) {
                const float u = acc0[r] * wsc;
                const float g = 1.0f / (1.0f + exp(-u));
                val = g * q4t_bf16_to_f32(h_blk[r]);
            }
            mv[r] = val;
        }
        intel_sub_group_block_write8((local uint*)&mix_slm[sn][s][0][0], as_uint8(mv));
        barrier(CLK_LOCAL_MEM_FENCE);
        if (s == 0) {
            float8 tot = as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][0][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][1][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][2][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][3][0][0]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) mixed_out[(long)r * H + d] = q4t_f32_to_bf16(tot[r] * 0.25f);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 1: rows 8..M-1
    {
        ushort h_blk[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 8), h_blk);
        float8 mv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float val = 0.0f;
            if (8 + r < M) {
                const float u = acc1[r] * wsc;
                const float g = 1.0f / (1.0f + exp(-u));
                val = g * q4t_bf16_to_f32(h_blk[r]);
            }
            mv[r] = val;
        }
        intel_sub_group_block_write8((local uint*)&mix_slm[sn][s][0][0], as_uint8(mv));
        barrier(CLK_LOCAL_MEM_FENCE);
        if (s == 0) {
            float8 tot = as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][0][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][1][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][2][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][3][0][0]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (8 + r < M) mixed_out[(long)(8 + r) * H + d] = q4t_f32_to_bf16(tot[r] * 0.25f);
            }
        }
    }
    if (rot_out == 0) return;

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (wg_id >> 2)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (wg_id >> 2) << 7;
    for (int r = sg; r < M; r += 8) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[(long)r * H + k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[(long)r * H + base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// 8m. Fused SiLU(gate)*up + Sign x FWHT-128 + W8A16 Per-Row Decode (int8_had128, 128-GRF, 0-spill!)
//     Eliminates 40 qwen4_i8_silu_mul_had128 launches + d_sh_act_ DRAM roundtrips per step (M <= 8, K <= 1024).
//     Bit-identical to qwen4_i8_silu_mul_had128 -> qwen4_i8_row_decode across M = 1..8!
//     Grid: (ceil(N / 16), 1, 1), Local: (128, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_i8_silu_had128_row_decode(
    global const ushort* restrict GU,     // [M, 2*K] BF16 (gate | up)
    global const char*   restrict Signs,  // [K] int8
    global const uint*   restrict W_vnni, // [N/16, K/32, 128] uint32 VNNI
    global const float*  restrict W_sc,   // [N] FP32
    global ushort*       restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    const int nb   = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (nb * 16 >= N || M <= 0) return;

    local ushort A_blk[64][8][16] __attribute__((aligned(64))); // up to K=1024 (64 * 16), M <= 8
    local float  slm[8][8][16]    __attribute__((aligned(64)));

    const int n_blk128   = K >> 7;
    const int total_blks = M * n_blk128;
    for (int idx = sg; idx < total_blks; idx += 8) {
        const int r    = idx / n_blk128;
        const int blk  = idx - r * n_blk128;
        const int base = blk << 7;
        global const ushort* gp = GU + (long)r * (2 * K) + base;
        global const ushort* up = gp + K;
        const ushort8 gv = intel_sub_group_block_read_us8(gp);
        const ushort8 uv = intel_sub_group_block_read_us8(up);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = q4t_bf16_to_f32(gv[j]);
            const float u = q4t_bf16_to_f32(uv[j]);
            const float act = q4t_bf16_to_f32(q4t_f32_to_bf16((g / (1.0f + exp(-g))) * u));
            v[j] = act * (float)Signs[base + j * 16 + lane];
        }
        q4t_fwht128_sg16(v, lane);
        const int k16_base = blk << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            A_blk[k16_base + j][r][lane] = q4t_f32_to_bf16(v[j]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int col    = nb * 16 + lane;
    const int kb_tot = K >> 5;
    const int t_tot  = K >> 6;
    global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
    const float sc0 = W_sc[col];

    if (M == 1) {
        float a1 = 0.0f;
        for (int t = sg; t < t_tot; t += 8) {
            const int kb0 = t << 1;
            const int k16 = t << 2;
            const uint8 w0 = intel_sub_group_block_read8(wt + (long)kb0 * 128);
            const uint8 w1 = intel_sub_group_block_read8(wt + (long)(kb0 + 1) * 128);
            const ushort x0 = A_blk[k16 + 0][0][lane];
            const ushort x1 = A_blk[k16 + 1][0][lane];
            const ushort x2 = A_blk[k16 + 2][0][lane];
            const ushort x3 = A_blk[k16 + 3][0][lane];
            float c = a1;
            c = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x0, q4t_i8x16_to_bf16(w0.lo), c);
            c = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x1, q4t_i8x16_to_bf16(w0.hi), c);
            c = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x2, q4t_i8x16_to_bf16(w1.lo), c);
            c = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x3, q4t_i8x16_to_bf16(w1.hi), c);
            a1 = c;
        }
        slm[sg][0][lane] = a1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float sum = slm[0][0][lane] + slm[1][0][lane] + slm[2][0][lane] + slm[3][0][lane]
                      + slm[4][0][lane] + slm[5][0][lane] + slm[6][0][lane] + slm[7][0][lane];
            Y[col] = q4t_f32_to_bf16(sum * sc0);
        }
        return;
    }

    float8 acc = (float8)(0.0f);
    for (int t = sg; t < t_tot; t += 8) {
        const int kb0 = t << 1;
        const int k16 = t << 2;
        const uint8 w0 = intel_sub_group_block_read8(wt + (long)kb0 * 128);
        const uint8 w1 = intel_sub_group_block_read8(wt + (long)(kb0 + 1) * 128);
        const short8 a0 = as_short8(intel_sub_group_block_read_us8((const local ushort*)&A_blk[k16 + 0][0][0]));
        const short8 a1 = as_short8(intel_sub_group_block_read_us8((const local ushort*)&A_blk[k16 + 1][0][0]));
        const short8 a2 = as_short8(intel_sub_group_block_read_us8((const local ushort*)&A_blk[k16 + 2][0][0]));
        const short8 a3 = as_short8(intel_sub_group_block_read_us8((const local ushort*)&A_blk[k16 + 3][0][0]));
        float8 c = acc;
        c = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(w0.lo), c);
        c = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(w0.hi), c);
        c = intel_sub_group_bf16_bf16_matrix_mad_k16(a2, q4t_i8x16_to_bf16(w1.lo), c);
        c = intel_sub_group_bf16_bf16_matrix_mad_k16(a3, q4t_i8x16_to_bf16(w1.hi), c);
        acc = c;
    }
    slm[sg][0][lane] = acc.s0; slm[sg][1][lane] = acc.s1;
    slm[sg][2][lane] = acc.s2; slm[sg][3][lane] = acc.s3;
    slm[sg][4][lane] = acc.s4; slm[sg][5][lane] = acc.s5;
    slm[sg][6][lane] = acc.s6; slm[sg][7][lane] = acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                float sum = slm[0][r][lane] + slm[1][r][lane] + slm[2][r][lane] + slm[3][r][lane]
                          + slm[4][r][lane] + slm[5][r][lane] + slm[6][r][lane] + slm[7][r][lane];
                Y[(long)r * N + col] = q4t_f32_to_bf16(sum * sc0);
            }
        }
    }
}

// =========================================================================
// 9. W8G32 Hyper-Connection Kernels (BF16 per-32 group scales, 0-spill!)
//    Eliminates per-row INT8 cross-stream scale collapse across 4*H = 8192/10240
//    directly ahead of all MoE routers (+20.25 MiB total on Qwen4-35B-A3B).
//    Scale layout: S_g32[N/16, K/32, 16] ushort (BF16), 32 B coalesced per (nb, kb).
// =========================================================================

// 9a. W8G32 Split-K4 HC Down Proj for M = 1..8 (128-GRF, 0-spill, M-invariant M=1..16)
//     Grid: (4 * ceil(N/16), 1, 1), Local: (128, 1, 1)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8g32_dec_sk4(
    global const ushort* restrict X_bf16,      // [M, K] BF16 (d_hc_norm_)
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const ushort* restrict S_g32,       // [N/16, K/32, 16] BF16 group-32 scales
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global float*        restrict part_buf,    // [4, 8, N] FP32 partials
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj,
    global uint* restrict tp_epoch_bump
) {
    const int gid  = (int)get_group_id(0);
    const int nb   = gid >> 2;
    const int s    = gid & 3;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            const long b = (long)m * 16 + lane;
            const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    const int k32_tot = K >> 5;
    const int kb_s0   = (s * k32_tot) >> 2;
    const int kb_s1   = ((s + 1) * k32_tot) >> 2;
    const int k32_str = kb_s1 - kb_s0;
    const int kb_sg0  = kb_s0 + ((sg * k32_str) >> 3);
    const int kb_sg1  = kb_s0 + (((sg + 1) * k32_str) >> 3);
    const int xb      = K * 2;
    global const uint*   w_nb = W_vnni + (long)nb * k32_tot * 128;
    global const ushort* s_nb = S_g32  + (long)nb * k32_tot * 16;

    local float s_acc[8][8][16] __attribute__((aligned(64)));
    if (M == 1) {
        float acc = 0.0f;
        if (kb_sg0 < kb_sg1) {
            uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb_sg0 * 128);
            for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
                const ushort2 x0 = intel_sub_group_block_read_us2(X_bf16 + (kb << 5));
                const float sc   = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
                const uint8 wn   = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, kb_sg1 - 1) * 128);
                float g = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x0.s0, q4t_i8x16_to_bf16(wv.lo), 0.0f);
                g       = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x0.s1, q4t_i8x16_to_bf16(wv.hi), g);
                acc     = fma(g, sc, acc);
                wv      = wn;
            }
        }
        s_acc[0][sg][lane] = acc;
    } else {
        float8 acc = (float8)(0.0f);
        if (kb_sg0 < kb_sg1) {
            uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb_sg0 * 128);
            for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, 0), ab);
                const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
                const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, kb_sg1 - 1) * 128);
                float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), q4t_i8x16_to_bf16(wv.lo), (float8)(0.0f));
                g        = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), q4t_i8x16_to_bf16(wv.hi), g);
                acc      = fma(g, (float8)(sc), acc);
                wv       = wn;
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) s_acc[r][sg][lane] = acc[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int col = nb * 16 + lane;
    if (sg < M && col < N) {
        const float8 p = as_float8(intel_sub_group_block_read8((const local uint*)&s_acc[sg][0][0]));
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += p[i];
        part_buf[((long)s * 8 + sg) * N + col] = sum;
    }
}
#endif // !XE_TARGET_DG2

// 9b. W8G32 Split-K4 HC Down Proj for M = 9..16 (128-GRF, 0-spill, 0-ULP M=1 parity)
//     Grid: (4 * ceil(N/16), 1, 1), Local: (128, 1, 1)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8g32_dec_sk4_m16(
    global const ushort* restrict X_bf16,      // [M, K] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const ushort* restrict S_g32,       // [N/16, K/32, 16] BF16 group-32 scales
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global float*        restrict part_buf,    // [4, 16, N] FP32 partials
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj,
    global uint* restrict tp_epoch_bump
) {
    const int gid  = (int)get_group_id(0);
    const int nb   = gid >> 2;
    const int s    = gid & 3;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            const long b = (long)m * 16 + lane;
            const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    const int k32_tot = K >> 5;
    const int kb_s0   = (s * k32_tot) >> 2;
    const int kb_s1   = ((s + 1) * k32_tot) >> 2;
    const int k32_str = kb_s1 - kb_s0;
    const int kb_sg0  = kb_s0 + ((sg * k32_str) >> 3);
    const int kb_sg1  = kb_s0 + (((sg + 1) * k32_str) >> 3);
    const int xb      = K * 2;
    global const uint*   w_nb = W_vnni + (long)nb * k32_tot * 128;
    global const ushort* s_nb = S_g32  + (long)nb * k32_tot * 16;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    if (kb_sg0 < kb_sg1) {
        uint8 wv = intel_sub_group_block_read8(w_nb + (long)kb_sg0 * 128);
        for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
            const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, kb_sg1 - 1) * 128);
            const int8 b0  = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1  = q4t_i8x16_to_bf16(wv.hi);
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, 0), ab);
                float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), b0, (float8)(0.0f));
                g        = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), b1, g);
                acc0     = fma(g, (float8)(sc), acc0);
            }
            {
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, 8), ab);
                float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), b0, (float8)(0.0f));
                g        = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), b1, g);
                acc1     = fma(g, (float8)(sc), acc1);
            }
            wv = wn;
        }
    }

    local float s_acc[8][8][16] __attribute__((aligned(64)));
    const int col = nb * 16 + lane;
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[r][sg][lane] = acc0[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < M && col < N) {
        const float8 p = as_float8(intel_sub_group_block_read8((const local uint*)&s_acc[sg][0][0]));
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += p[i];
        part_buf[((long)s * 16 + sg) * N + col] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[r][sg][lane] = acc1[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (8 + sg < M && col < N) {
        const float8 p = as_float8(intel_sub_group_block_read8((const local uint*)&s_acc[sg][0][0]));
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += p[i];
        part_buf[((long)s * 16 + 8 + sg) * N + col] = sum;
    }
}
#endif // !XE_TARGET_DG2

// 9c. W8G32 Fused Split-K4 Reduce + Fast HC Up + 4-Stream Mix + Optional FWHT128 for M = 1 (128-GRF, 0-spill)
//     Grid: (H/32, 1, 1), Local: (128, 1, 1)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8g32_dec_fast_sk4_m1(
    global const float*  restrict dn_part,   // [4, 8, K_lr] FP32 from hc_down_w8g32_dec_sk4
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const ushort* restrict S_up_g32,  // [4*H/16, K_lr/32, 16] BF16 group-32 scales
    global const ushort* restrict hn,        // [1, 4*H] BF16
    global ushort*                mixed_out, // [1, H] BF16
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [1, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = lid >> 4;
    const int lane  = lid & 15;
    const int sn    = sg >> 2;
    const int s     = sg & 3;
    const int nb_h  = wg_id * 2 + sn;
    const int d     = nb_h * 16 + lane;
    const int h16   = H >> 4;
    const int nb    = s * h16 + nb_h;
    const int nkb   = K_lr >> 5;
    const int col_s = s * H + d;
    global const uint*   w_nb = W_up_vnni + (long)nb * nkb * 128;
    global const ushort* s_nb = S_up_g32  + (long)nb * nkb * 16;

    local ushort A_slm[320] __attribute__((aligned(64)));
    local float  mix_slm[2][4][16] __attribute__((aligned(64)));

    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 0));
    if (2 < nkb) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 16));
    }
    const ushort hv = hn[col_s];
    uint8 wv = intel_sub_group_block_read8(w_nb);

    for (int base = lid * 2; base < K_lr; base += 256) {
        float2 sum = vload2(0, dn_part + (long)0 * 8 * K_lr + base);
        sum += vload2(0, dn_part + (long)1 * 8 * K_lr + base);
        sum += vload2(0, dn_part + (long)2 * 8 * K_lr + base);
        sum += vload2(0, dn_part + (long)3 * 8 * K_lr + base);
        const float2 x = sum * 0.25f;
        A_slm[base + 0] = q4t_f32_to_bf16(x.s0 / (1.0f + exp(-x.s0)));
        A_slm[base + 1] = q4t_f32_to_bf16(x.s1 / (1.0f + exp(-x.s1)));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float a1 = 0.0f;
    for (int kb = 0; kb < nkb; ++kb) {
        if (((kb & 1) == 0) && (kb + 4 < nkb)) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (kb + 4) * 8));
        }
        const ushort2 x = intel_sub_group_block_read_us2((const local ushort*)A_slm + (kb << 5));
        const float sc  = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
        const uint8 wn  = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
        float g = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s0, q4t_i8x16_to_bf16(wv.lo), 0.0f);
        g       = intel_sub_group_bf16_bf16_matrix_mad_k16((short)x.s1, q4t_i8x16_to_bf16(wv.hi), g);
        a1      = fma(g, sc, a1);
        wv      = wn;
    }

    const float g = 1.0f / (1.0f + exp(-a1));
    mix_slm[sn][s][lane] = g * q4t_bf16_to_f32(hv);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (s == 0) {
        const float tot = ((mix_slm[sn][0][lane] + mix_slm[sn][1][lane]) +
                           mix_slm[sn][2][lane]) + mix_slm[sn][3][lane];
        mixed_out[d] = q4t_f32_to_bf16(tot * 0.25f);
    }
    if (rot_out == 0) return;

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (wg_id >> 2)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (wg_id >> 2) << 7;
    if (sg == 0) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}
#endif // !XE_TARGET_DG2

// 9d. W8G32 Fused Split-K4 Reduce + Fast HC Up + 4-Stream Mix + Optional FWHT128 for M = 2..8 (128-GRF, 0-spill)
//     0-ULP bit-identical with qwen4_hc_up_w8g32_dec_fast_sk4_m1.
//     Grid: (H/32, 1, 1), Local: (128, 1, 1)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8g32_dec_fast_sk4_m8(
    global const float*  restrict dn_part,   // [4, 8, K_lr] FP32 from hc_down_w8g32_dec_sk4
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const ushort* restrict S_up_g32,  // [4*H/16, K_lr/32, 16] BF16 group-32 scales
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*                mixed_out, // [M, H] BF16
    const int M,
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [M, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = lid >> 4;
    const int lane  = lid & 15;
    const int sn    = sg >> 2;
    const int s     = sg & 3;
    const int nb_h  = wg_id * 2 + sn;
    const int d     = nb_h * 16 + lane;
    const int h16   = H >> 4;
    const int nb    = s * h16 + nb_h;
    const int nkb   = K_lr >> 5;
    const int hnb   = 4 * H * 2;
    global const uint*   w_nb = W_up_vnni + (long)nb * nkb * 128;
    global const ushort* s_nb = S_up_g32  + (long)nb * nkb * 16;

    local ushort A_blk[20 * 128] __attribute__((aligned(64)));
    local float  mix_slm[2][4][8][16] __attribute__((aligned(64)));

    intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0));
    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 0));
    if (2 < nkb) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 16));
    }
    uint8 wv = intel_sub_group_block_read8(w_nb);

    for (int i = lid * 2; i < 8 * K_lr; i += 256) {
        const int r = i / K_lr;
        const int k = i - r * K_lr;
        ushort y0 = 0, y1 = 0;
        if (r < M) {
            float2 sum = vload2(0, dn_part + ((long)0 * 8 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)1 * 8 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)2 * 8 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)3 * 8 + r) * K_lr + k);
            const float2 x = sum * 0.25f;
            y0 = q4t_f32_to_bf16(x.s0 / (1.0f + exp(-x.s0)));
            y1 = q4t_f32_to_bf16(x.s1 / (1.0f + exp(-x.s1)));
        }
        vstore2((ushort2)(y0, y1), 0, A_blk + (k >> 4) * 128 + r * 16 + (k & 15));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 acc = (float8)(0.0f);
    for (int kb = 0; kb < nkb; ++kb) {
        if (((kb & 1) == 0) && (kb + 4 < nkb)) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (kb + 4) * 8));
        }
        const float sc  = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
        const uint8 wn  = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
        const short8 a0 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk + (kb << 8)));
        const short8 a1 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk + (kb << 8) + 128));
        float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, q4t_i8x16_to_bf16(wv.lo), (float8)(0.0f));
        g        = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, q4t_i8x16_to_bf16(wv.hi), g);
        acc      = fma(g, (float8)(sc), acc);
        wv       = wn;
    }
    ushort h_blk[8];
    intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0), h_blk);
    float8 mv;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float val = 0.0f;
        if (r < M) {
            const float g = 1.0f / (1.0f + exp(-acc[r]));
            val = g * q4t_bf16_to_f32(h_blk[r]);
        }
        mv[r] = val;
    }
    intel_sub_group_block_write8((local uint*)&mix_slm[sn][s][0][0], as_uint8(mv));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s == 0) {
        float8 tot = as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][0][0][0]));
        tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][1][0][0]));
        tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][2][0][0]));
        tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][3][0][0]));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) mixed_out[(long)r * H + d] = q4t_f32_to_bf16(tot[r] * 0.25f);
        }
    }
    if (rot_out == 0) return;

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (wg_id >> 2)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (wg_id >> 2) << 7;
    if (sg < M) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[(long)sg * H + k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[(long)sg * H + base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}
#endif // !XE_TARGET_DG2

// 9e. W8G32 Fused Split-K4 Reduce + Fast HC Up + 4-Stream Mix + Optional FWHT128 for M = 9..16 (128-GRF, 0-spill)
//     0-ULP bit-identical with qwen4_hc_up_w8g32_dec_fast_sk4_m1 / _m8.
//     Grid: (H/32, 1, 1), Local: (128, 1, 1)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8g32_dec_fast_sk4_m16(
    global const float*  restrict dn_part,   // [4, 16, K_lr] FP32 from hc_down_w8g32_dec_sk4_m16
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const ushort* restrict S_up_g32,  // [4*H/16, K_lr/32, 16] BF16 group-32 scales
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*                mixed_out, // [M, H] BF16
    const int M,
    const int H,
    global const char*   restrict rot_signs, // [H] int8, or 0
    global ushort*                rot_out,   // [M, H] BF16 rotated, or 0
    global uint*                  cnt,       // [H/128] arrival counters
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = lid >> 4;
    const int lane  = lid & 15;
    const int sn    = sg >> 2;
    const int s     = sg & 3;
    const int nb_h  = wg_id * 2 + sn;
    const int d     = nb_h * 16 + lane;
    const int h16   = H >> 4;
    const int nb    = s * h16 + nb_h;
    const int nkb   = K_lr >> 5;
    const int hnb   = 4 * H * 2;
    global const uint*   w_nb = W_up_vnni + (long)nb * nkb * 128;
    global const ushort* s_nb = S_up_g32  + (long)nb * nkb * 16;

    local ushort A_blk[2][20 * 128] __attribute__((aligned(64)));
    local float  mix_slm[2][4][8][16] __attribute__((aligned(64)));

    intel_sub_group_2d_block_prefetch_16b_16r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0));
    intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 0));
    if (2 < nkb) {
        intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, 16));
    }
    uint8 wv = intel_sub_group_block_read8(w_nb);

    for (int i = lid * 2; i < 16 * K_lr; i += 256) {
        const int r = i / K_lr;
        const int k = i - r * K_lr;
        ushort y0 = 0, y1 = 0;
        if (r < M) {
            float2 sum = vload2(0, dn_part + ((long)0 * 16 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)1 * 16 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)2 * 16 + r) * K_lr + k);
            sum += vload2(0, dn_part + ((long)3 * 16 + r) * K_lr + k);
            const float2 x = sum * 0.25f;
            y0 = q4t_f32_to_bf16(x.s0 / (1.0f + exp(-x.s0)));
            y1 = q4t_f32_to_bf16(x.s1 / (1.0f + exp(-x.s1)));
        }
        vstore2((ushort2)(y0, y1), 0, A_blk[r >> 3] + (k >> 4) * 128 + (r & 7) * 16 + (k & 15));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    for (int kb = 0; kb < nkb; ++kb) {
        if (((kb & 1) == 0) && (kb + 4 < nkb)) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (kb + 4) * 8));
        }
        const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
        const uint8 wn = intel_sub_group_block_read8(w_nb + (long)min(kb + 1, nkb - 1) * 128);
        const int8 b0  = q4t_i8x16_to_bf16(wv.lo);
        const int8 b1  = q4t_i8x16_to_bf16(wv.hi);
        {
            const short8 a0 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk[0] + (kb << 8)));
            const short8 a1 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk[0] + (kb << 8) + 128));
            float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
            g        = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc0     = fma(g, (float8)(sc), acc0);
        }
        {
            const short8 a0 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk[1] + (kb << 8)));
            const short8 a1 = as_short8(intel_sub_group_block_read_us8((const local ushort*)A_blk[1] + (kb << 8) + 128));
            float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
            g        = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc1     = fma(g, (float8)(sc), acc1);
        }
        wv = wn;
    }

    {
        ushort h_blk[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 0), h_blk);
        float8 mv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float val = 0.0f;
            if (r < M) {
                const float g = 1.0f / (1.0f + exp(-acc0[r]));
                val = g * q4t_bf16_to_f32(h_blk[r]);
            }
            mv[r] = val;
        }
        intel_sub_group_block_write8((local uint*)&mix_slm[sn][s][0][0], as_uint8(mv));
        barrier(CLK_LOCAL_MEM_FENCE);
        if (s == 0) {
            float8 tot = as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][0][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][1][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][2][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][3][0][0]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < M) mixed_out[(long)r * H + d] = q4t_f32_to_bf16(tot[r] * 0.25f);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        ushort h_blk[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(s * H + nb_h * 16, 8), h_blk);
        float8 mv;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float val = 0.0f;
            if (8 + r < M) {
                const float g = 1.0f / (1.0f + exp(-acc1[r]));
                val = g * q4t_bf16_to_f32(h_blk[r]);
            }
            mv[r] = val;
        }
        intel_sub_group_block_write8((local uint*)&mix_slm[sn][s][0][0], as_uint8(mv));
        barrier(CLK_LOCAL_MEM_FENCE);
        if (s == 0) {
            float8 tot = as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][0][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][1][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][2][0][0]));
            tot += as_float8(intel_sub_group_block_read8((const local uint*)&mix_slm[sn][3][0][0]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (8 + r < M) mixed_out[(long)(8 + r) * H + d] = q4t_f32_to_bf16(tot[r] * 0.25f);
            }
        }
    }
    if (rot_out == 0) return;

    local int s_last;
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
    if (lid == 0) {
        uint old = atomic_fetch_add_explicit((volatile global atomic_uint*)(cnt + (wg_id >> 2)), 1u,
                                             memory_order_acq_rel, memory_scope_device);
        s_last = ((old & 3u) == 3u) ? 1 : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s_last == 0) return;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);

    const int base = (wg_id >> 2) << 7;
    for (int r = sg; r < M; r += 8) {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = base + j * 16 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[(long)r * H + k]) * (float)rot_signs[k];
        }
        q4t_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) rot_out[(long)r * H + base + j * 16 + lane] = q4t_f32_to_bf16(v[j]);
    }
}
#endif // !XE_TARGET_DG2

// 9f. W8G32 Prefill HC Down Proj + SiLU (Small-M 8M x 16N, SLM Split-K=4, 256-GRF, 0-spill)
//     Grid: (ceil(N/16), ceil(M/8), 1), Local: (64, 1, 1)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8g32_pre_s16(
    global const ushort* restrict X_bf16,      // [M, 4*H] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const ushort* restrict S_g32,       // [N/16, K/32, 16] BF16 group-32 scales
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int nb   = (int)get_group_id(0);
    const int m0   = (int)get_group_id(1) * 8;
    const int lid  = (int)get_local_id(0);
    const int sk   = lid >> 4;
    const int lane = lid & 15;

    if (has_inj && nb == 0 && lid < 8) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long b = (long)gm * 16 + r;
                const float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    if (nb * 16 >= N) return;
    const int col     = nb * 16 + lane;
    const int k32_tot = K >> 5;
    const int kb0     = (sk * k32_tot) >> 2;
    const int kb1     = ((sk + 1) * k32_tot) >> 2;
    const int xb      = K * 2;
    global const uint*   w_nb = W_vnni + (long)nb * k32_tot * 128;
    global const ushort* s_nb = S_g32  + (long)nb * k32_tot * 16;

    float8 acc = (float8)(0.0f);
    for (int kb = kb0; kb < kb1; ++kb) {
        ushort ab0[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb << 5, m0), ab0);
        const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)kb * 128);
        const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
        float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[0])), q4t_i8x16_to_bf16(w0.lo), (float8)(0.0f));
        g        = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab0[8])), q4t_i8x16_to_bf16(w0.hi), g);
        acc      = fma(g, (float8)(sc), acc);
    }

    local float red[4][128] __attribute__((aligned(64)));
    intel_sub_group_block_write8((local uint*)&red[sk][0], as_uint8(acc));
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sk == 0) {
        const float8 s0 = as_float8(intel_sub_group_block_read8((const local uint*)&red[0][0]));
        const float8 s1 = as_float8(intel_sub_group_block_read8((const local uint*)&red[1][0]));
        const float8 s2 = as_float8(intel_sub_group_block_read8((const local uint*)&red[2][0]));
        const float8 s3 = as_float8(intel_sub_group_block_read8((const local uint*)&red[3][0]));
        const float8 x  = (s0 + s1 + s2 + s3) * 0.25f;
        float y[8];
        vstore8(x / (1.0f + native_exp(-x)), 0, y);
        ushort ob[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16(y[r]);
        if (m0 + 8 <= M) {
            const int yb = N * 2;
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)(nb * 16, m0), ob);
        } else {
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r;
                if (gm < M) Y_lr[(long)gm * N + col] = ob[r];
            }
        }
    }
}
#endif // !XE_TARGET_DG2

// 9g. W8G32 Prefill HC Down Proj + SiLU N64 (32M x 64N, SLM Split-K=4, 256-GRF, 0-spill)
//     Grid: (ceil(N/64), ceil(M/32), 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8g32_pre_n64(
    global const ushort* restrict X_bf16,      // [M, 4*H] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const ushort* restrict S_g32,       // [N/16, K/32, 16] BF16 group-32 scales
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int n_wg = (int)get_group_id(0) * 64;
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int sk   = sg >> 2;
    const int sn   = sg & 3;

    if (has_inj && get_group_id(0) == 0 && lid < 32) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                long b = (long)gm * 16 + r;
                float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int nb      = (n_wg >> 4) + sn;
    const bool live   = (nb * 16 < N);
    const int k32_tot = K >> 5;
    const int kb0     = (sk * k32_tot) >> 2;
    const int kb1     = ((sk + 1) * k32_tot) >> 2;
    const int xb      = K * 2;
    global const uint*   w_nb = live ? (W_vnni + (long)nb * k32_tot * 128) : W_vnni;
    global const ushort* s_nb = live ? (S_g32  + (long)nb * k32_tot * 16)  : S_g32;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);

    #define Q4T_DN64G_PFW(WP, KB) \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)(WP), 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))
    #define Q4T_DN64G_SLICE(XV, RB) as_short8(__builtin_shufflevector((XV), (XV), \
        8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

    if (live) {
        if (sn == 0 && kb0 < kb1) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb0 << 5, m0));
            if (kb0 + 1 < kb1) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb0 + 1) << 5, m0));
            }
        }
        if (kb0 < kb1)     Q4T_DN64G_PFW(w_nb, kb0);
        if (kb0 + 1 < kb1) Q4T_DN64G_PFW(w_nb, kb0 + 1);
        for (int kb = kb0; kb < kb1; ++kb) {
            if (kb + 2 < kb1) {
                if (sn == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 2) << 5, m0));
                }
                Q4T_DN64G_PFW(w_nb, kb + 2);
            }
            const q4t_ushort64 xv = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)X_bf16, xb - 1, M - 1, xb - 1, (int2)(kb << 5, m0));
            const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)kb * 128);
            const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const int8 b0  = q4t_i8x16_to_bf16(w0.lo);
            const int8 b1  = q4t_i8x16_to_bf16(w0.hi);
            float8 t;
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64G_SLICE(xv, 0), b0, (float8)(0.0f));
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64G_SLICE(xv, 4), b1, t);
            f0 = fma(t, (float8)(sc), f0);
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64G_SLICE(xv, 1), b0, (float8)(0.0f));
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64G_SLICE(xv, 5), b1, t);
            f1 = fma(t, (float8)(sc), f1);
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64G_SLICE(xv, 2), b0, (float8)(0.0f));
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64G_SLICE(xv, 6), b1, t);
            f2 = fma(t, (float8)(sc), f2);
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64G_SLICE(xv, 3), b0, (float8)(0.0f));
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64G_SLICE(xv, 7), b1, t);
            f3 = fma(t, (float8)(sc), f3);
        }
    }
    #undef Q4T_DN64G_SLICE
    #undef Q4T_DN64G_PFW

    local float red[4][4][4][128] __attribute__((aligned(64)));
    #define Q4T_DN64G_PUT(ACC, MG) intel_sub_group_block_write8((local uint*)&red[sk][sn][MG][0], as_uint8(ACC))
    Q4T_DN64G_PUT(f0, 0); Q4T_DN64G_PUT(f1, 1); Q4T_DN64G_PUT(f2, 2); Q4T_DN64G_PUT(f3, 3);
    #undef Q4T_DN64G_PUT
    barrier(CLK_LOCAL_MEM_FENCE);

    if (live) {
        const int col    = nb * 16 + lane;
        const int r_base = sk * 8;
        const int yb     = N * 2;
        #define Q4T_DN64G_GET(S) as_float8(intel_sub_group_block_read8((const local uint*)&red[S][sn][sk][0]))
        const float8 x = (Q4T_DN64G_GET(0) + Q4T_DN64G_GET(1) + Q4T_DN64G_GET(2) + Q4T_DN64G_GET(3)) * 0.25f;
        #undef Q4T_DN64G_GET
        float y[8];
        vstore8(x / (1.0f + native_exp(-x)), 0, y);
        ushort ob[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) ob[r] = q4t_f32_to_bf16(y[r]);
        if (m0 + r_base + 8 <= M) {
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)(nb * 16, m0 + r_base), ob);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r_base + r;
                if (gm < M) Y_lr[(long)gm * N + col] = ob[r];
            }
        }
    }
}

// 9h. W8G32 Prefill HC Up Proj + Sigmoid 4-Stream Mix (32M x 64H, 256-GRF, 0-spill; K_lr 256 or 320)
//     Grid: (ceil(H/64), ceil(M/32), 1), Local: (256, 1, 1)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8g32_pre_v3(
    global const ushort* restrict Y_lr,      // [M, K_lr] BF16
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const ushort* restrict S_up_g32,  // [4*H/16, K_lr/32, 16] BF16 group-32 scales
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H,
    const int K_lr                           // 256 (Qwen4-35B-A3B) or 320 (Flash-Next)
) {
    const int n_wg   = (int)get_group_id(0) * 64;
    const int m0     = (int)get_group_id(1) * 32;
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int s      = sg >> 2;
    const int n_loc  = sg & 3;

    const int nb_h   = (n_wg >> 4) + n_loc;
    const bool live  = (nb_h * 16 < H);
    const int d      = nb_h * 16 + lane;
    const int h16    = H >> 4;
    const int yb     = K_lr * 2;
    const int nkb    = K_lr >> 5;
    const int hnb    = 4 * H * 2;
    const int r_base = s * 8;

    local float sig_slm[4][4][4][128] __attribute__((aligned(64)));

    if (live) {
        const int nb = s * h16 + nb_h;
        global const uint*   w_nb = W_up_vnni + (long)nb * nkb * 128;
        global const ushort* s_nb = S_up_g32  + (long)nb * nkb * 16;
        #define Q4T_UP3G_PFY(KB) \
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)((KB) << 5, m0))
        #define Q4T_UP3G_PFW(KB) \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (KB) * 8))
        #define Q4T_UP3G_SLICE(YV, RB) as_short8(__builtin_shufflevector((YV), (YV), \
            8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

        if (sg == 0) {
            _Pragma("unroll")
            for (int kb = 0; kb < 4; ++kb) { if (kb < nkb) Q4T_UP3G_PFY(kb); }
        }
        if (nkb > 1) Q4T_UP3G_PFW(1);
        if (nkb > 2) Q4T_UP3G_PFW(2);

        float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
        uint8 wv = intel_sub_group_block_read8(w_nb);
        for (int kb = 0; kb < nkb; ++kb) {
            if (sg == 0 && kb + 4 < nkb) Q4T_UP3G_PFY(kb + 4);
            if (kb + 3 < nkb) Q4T_UP3G_PFW(kb + 3);
            const int k0 = kb << 5;
            const q4t_ushort64 yv = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)Y_lr, yb - 1, M - 1, yb - 1, (int2)(k0, m0));
            const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const uint8 wn = (kb + 1 < nkb) ? intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128) : wv;
            const int8 b0  = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1  = q4t_i8x16_to_bf16(wv.hi);
            float8 t;
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3G_SLICE(yv, 0), b0, (float8)(0.0f));
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3G_SLICE(yv, 4), b1, t);
            c0 = fma(t, (float8)(sc), c0);
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3G_SLICE(yv, 1), b0, (float8)(0.0f));
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3G_SLICE(yv, 5), b1, t);
            c1 = fma(t, (float8)(sc), c1);
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3G_SLICE(yv, 2), b0, (float8)(0.0f));
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3G_SLICE(yv, 6), b1, t);
            c2 = fma(t, (float8)(sc), c2);
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3G_SLICE(yv, 3), b0, (float8)(0.0f));
            t  = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP3G_SLICE(yv, 7), b1, t);
            c3 = fma(t, (float8)(sc), c3);
            wv = wn;
        }
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(0 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(1 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(2 * H + nb_h * 16, m0 + r_base));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(3 * H + nb_h * 16, m0 + r_base));
        #define Q4T_UP3G_SIG(C, MG) { \
            const float8 _g = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-(C))); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][MG][0], as_uint8(_g)); \
        }
        Q4T_UP3G_SIG(c0, 0);
        Q4T_UP3G_SIG(c1, 1);
        Q4T_UP3G_SIG(c2, 2);
        Q4T_UP3G_SIG(c3, 3);
        #undef Q4T_UP3G_SIG
        #undef Q4T_UP3G_SLICE
        #undef Q4T_UP3G_PFW
        #undef Q4T_UP3G_PFY
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (live) {
        ushort h0[8], h1[8], h2[8], h3[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(0 * H + nb_h * 16, m0 + r_base), h0);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(1 * H + nb_h * 16, m0 + r_base), h1);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(2 * H + nb_h * 16, m0 + r_base), h2);
        intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(3 * H + nb_h * 16, m0 + r_base), h3);

        const float8 g0 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[0][n_loc][s][0]));
        const float8 g1 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[1][n_loc][s][0]));
        const float8 g2 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[2][n_loc][s][0]));
        const float8 g3 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[3][n_loc][s][0]));

        ushort ob[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float acc = 0.0f;
            acc = fma(g0[r], q4t_bf16_to_f32(h0[r]), acc);
            acc = fma(g1[r], q4t_bf16_to_f32(h1[r]), acc);
            acc = fma(g2[r], q4t_bf16_to_f32(h2[r]), acc);
            acc = fma(g3[r], q4t_bf16_to_f32(h3[r]), acc);
            ob[r] = q4t_f32_to_bf16(acc * 0.25f);
        }
        const int mb = H * 2;
        if (m0 + r_base + 8 <= M) {
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)mixed_out, mb, M, mb, (int2)(nb_h * 16, m0 + r_base), ob);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r_base + r;
                if (gm < M) mixed_out[(long)gm * H + d] = ob[r];
            }
        }
    }
}
#endif // !XE_TARGET_DG2

// 9i. Exact-BF16 W8G32 Prefill HC Down 64M x 64N (SK=4, Local=256, 256-GRF, 0 B spill, 2x less unpack ALU!)
//     Grid: (ceil(N/64), ceil(M/64), 1), Local: (256, 1, 1) (N % 16 == 0, K % 128 == 0)
//     Bit-exact with qwen4_hc_down_w8g32_pre_n64 (0.000000 diff), 1.41x faster at M_sub=512 (-10.3 ms on 40L 4K).
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8g32_pre_m64_n64(
    global const ushort* restrict X_bf16,      // [M, K] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const ushort* restrict S_g32,       // [N/16, K/32, 16] BF16 group-32 scales
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int n_wg = (int)get_group_id(0) * 64;
    const int m0   = (int)get_group_id(1) * 64;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int sk   = sg >> 2;
    const int sn   = sg & 3;

    if (has_inj && get_group_id(0) == 0 && lid < 64) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                long b = (long)gm * 16 + r;
                float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f * native_recip(1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int nb      = (n_wg >> 4) + sn;
    const bool live   = (nb * 16 < N);
    const bool has_hi = (m0 + 32 < M);
    const int k32_tot = K >> 5;
    const int kb0     = (sk * k32_tot) >> 2;
    const int kb1     = ((sk + 1) * k32_tot) >> 2;
    const int xb      = K * 2;
    global const uint*   w_nb = live ? (W_vnni + (long)nb * k32_tot * 128) : W_vnni;
    global const ushort* s_nb = live ? (S_g32  + (long)nb * k32_tot * 16)  : S_g32;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);
    float8 f4 = (float8)(0.0f), f5 = (float8)(0.0f), f6 = (float8)(0.0f), f7 = (float8)(0.0f);

    #define Q4T_DN64M_PFW(WP, KB) \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)(WP), 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))
    #define Q4T_DN64M_SLICE(XV, RB) as_short8(__builtin_shufflevector((XV), (XV), \
        8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

    if (live) {
        if (sn == 0 && kb0 < kb1) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb0 << 5, m0));
            if (has_hi) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb0 << 5, m0 + 32));
        }
        if (kb0 < kb1)     Q4T_DN64M_PFW(w_nb, kb0);
        if (kb0 + 1 < kb1) Q4T_DN64M_PFW(w_nb, kb0 + 1);
        for (int kb = kb0; kb < kb1; ++kb) {
            if (kb + 2 < kb1) {
                if (sn == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 2) << 5, m0));
                    if (has_hi) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 2) << 5, m0 + 32));
                }
                Q4T_DN64M_PFW(w_nb, kb + 2);
            }
            const q4t_ushort64 x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)X_bf16, xb - 1, M - 1, xb - 1, (int2)(kb << 5, m0));
            const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)kb * 128);
            const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const int8 b0  = q4t_i8x16_to_bf16(w0.lo);
            const int8 b1  = q4t_i8x16_to_bf16(w0.hi);
            float8 t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x0, 0), b0, (float8)(0.0f));
            float8 t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x0, 1), b0, (float8)(0.0f));
            float8 t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x0, 2), b0, (float8)(0.0f));
            float8 t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x0, 3), b0, (float8)(0.0f));
            t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x0, 4), b1, t0);
            t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x0, 5), b1, t1);
            t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x0, 6), b1, t2);
            t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x0, 7), b1, t3);
            f0 = fma(t0, (float8)(sc), f0);
            f1 = fma(t1, (float8)(sc), f1);
            f2 = fma(t2, (float8)(sc), f2);
            f3 = fma(t3, (float8)(sc), f3);
            if (has_hi) {
                const q4t_ushort64 x1 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                    (long)X_bf16, xb - 1, M - 1, xb - 1, (int2)(kb << 5, m0 + 32));
                t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x1, 0), b0, (float8)(0.0f));
                t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x1, 1), b0, (float8)(0.0f));
                t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x1, 2), b0, (float8)(0.0f));
                t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x1, 3), b0, (float8)(0.0f));
                t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x1, 4), b1, t0);
                t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x1, 5), b1, t1);
                t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x1, 6), b1, t2);
                t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN64M_SLICE(x1, 7), b1, t3);
                f4 = fma(t0, (float8)(sc), f4);
                f5 = fma(t1, (float8)(sc), f5);
                f6 = fma(t2, (float8)(sc), f6);
                f7 = fma(t3, (float8)(sc), f7);
            }
        }
    }
    #undef Q4T_DN64M_SLICE
    #undef Q4T_DN64M_PFW

    local float red[4][4][4][128] __attribute__((aligned(64)));
    const int col = nb * 16 + lane;
    const int yb  = N * 2;
    #define Q4T_DN64M_HALF(A0, A1, A2, A3, MOFF) { \
        intel_sub_group_block_write8((local uint*)&red[sk][sn][0][0], as_uint8(A0)); \
        intel_sub_group_block_write8((local uint*)&red[sk][sn][1][0], as_uint8(A1)); \
        intel_sub_group_block_write8((local uint*)&red[sk][sn][2][0], as_uint8(A2)); \
        intel_sub_group_block_write8((local uint*)&red[sk][sn][3][0], as_uint8(A3)); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (live) { \
            const int _rb = (MOFF) + sk * 8; \
            const float8 _x = (as_float8(intel_sub_group_block_read8((const local uint*)&red[0][sn][sk][0])) \
                             + as_float8(intel_sub_group_block_read8((const local uint*)&red[1][sn][sk][0])) \
                             + as_float8(intel_sub_group_block_read8((const local uint*)&red[2][sn][sk][0])) \
                             + as_float8(intel_sub_group_block_read8((const local uint*)&red[3][sn][sk][0]))) * 0.25f; \
            const float8 _y = _x * native_recip((float8)(1.0f) + native_exp(-_x)); \
            ushort _ob[8]; \
            vstore8(intel_convert_bfloat168_as_ushort8(_y), 0, _ob); \
            if (m0 + _rb + 8 <= M) { \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)(nb * 16, m0 + _rb), _ob); \
            } else { \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    const int _gm = m0 + _rb + _r; \
                    if (_gm < M) Y_lr[(long)_gm * N + col] = _ob[_r]; \
                } \
            } \
        } \
    }
    Q4T_DN64M_HALF(f0, f1, f2, f3, 0);
    if (has_hi) {
        barrier(CLK_LOCAL_MEM_FENCE);
        Q4T_DN64M_HALF(f4, f5, f6, f7, 32);
    }
    #undef Q4T_DN64M_HALF
}
#endif // QWEN4_I8_TIERS_DECODE128_ONLY

// =========================================================================
// 9j. Exact-BF16 W8G32 Prefill HC Up + 4-Stream Mix 64M x 64H (256-GRF, 0 B spill; K_lr 256 or 320)
//     Grid: (ceil(H/64), ceil(M/64), 1), Local: (256, 1, 1)
//     Uses 4 independent DPAS accumulators (zero WAW stalls) and 1-insn native_recip sigmoid.
// =========================================================================
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_up_w8g32_pre_m64(
    global const ushort* restrict Y_lr,      // [M, K_lr] BF16
    global const uint*   restrict W_up_vnni, // [4*H/16, K_lr/32, 8, 16] uint32
    global const ushort* restrict S_up_g32,  // [4*H/16, K_lr/32, 16] BF16 group-32 scales
    global const ushort* restrict hn,        // [M, 4*H] BF16
    global ushort*       restrict mixed_out, // [M, H] BF16
    const int M,
    const int H,
    const int K_lr
) {
    const int n_wg   = (int)get_group_id(0) * 64;
    const int m0     = (int)get_group_id(1) * 64;
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int s      = sg >> 2;
    const int n_loc  = sg & 3;
    const int nb_h   = (n_wg >> 4) + n_loc;
    const bool live  = (nb_h * 16 < H);
    const bool has_hi = (m0 + 32 < M);
    const int d      = nb_h * 16 + lane;
    const int h16    = H >> 4;
    const int yb     = K_lr * 2;
    const int nkb    = K_lr >> 5;
    const int hnb    = 4 * H * 2;

    local float sig_slm[4][4][4][128] __attribute__((aligned(64)));

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
    float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);

    if (live) {
        const int nb = s * h16 + nb_h;
        global const uint*   w_nb = W_up_vnni + (long)nb * nkb * 128;
        global const ushort* s_nb = S_up_g32  + (long)nb * nkb * 16;
        #define Q4T_UP64B_PFW(KB) \
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)w_nb, 64, nkb * 8, 64, (int2)(0, (KB) * 8))
        #define Q4T_UP64B_SLICE(YV, RB) as_short8(__builtin_shufflevector((YV), (YV), \
            8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

        if (sg == 0) {
            _Pragma("unroll")
            for (int kb = 0; kb < 2; ++kb) {
                if (kb < nkb) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)(kb << 5, m0));
                    if (has_hi) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)(kb << 5, m0 + 32));
                }
            }
        }
        if (nkb > 1) Q4T_UP64B_PFW(1);
        if (nkb > 2) Q4T_UP64B_PFW(2);

        uint8 wv = intel_sub_group_block_read8(w_nb);
        for (int kb = 0; kb < nkb; ++kb) {
            if (sg == 0 && kb + 2 < nkb) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)((kb + 2) << 5, m0));
                if (has_hi) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)Y_lr, yb, M, yb, (int2)((kb + 2) << 5, m0 + 32));
            }
            if (kb + 3 < nkb) Q4T_UP64B_PFW(kb + 3);
            const q4t_ushort64 y0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)Y_lr, yb - 1, M - 1, yb - 1, (int2)(kb << 5, m0));
            const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const uint8 wn = (kb + 1 < nkb) ? intel_sub_group_block_read8(w_nb + (long)(kb + 1) * 128) : wv;
            const int8 b0  = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1  = q4t_i8x16_to_bf16(wv.hi);
            float8 t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y0, 0), b0, (float8)(0.0f));
            float8 t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y0, 1), b0, (float8)(0.0f));
            float8 t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y0, 2), b0, (float8)(0.0f));
            float8 t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y0, 3), b0, (float8)(0.0f));
            t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y0, 4), b1, t0);
            t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y0, 5), b1, t1);
            t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y0, 6), b1, t2);
            t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y0, 7), b1, t3);
            c0 = fma(t0, (float8)(sc), c0);
            c1 = fma(t1, (float8)(sc), c1);
            c2 = fma(t2, (float8)(sc), c2);
            c3 = fma(t3, (float8)(sc), c3);
            if (has_hi) {
                const q4t_ushort64 y1 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                    (long)Y_lr, yb - 1, M - 1, yb - 1, (int2)(kb << 5, m0 + 32));
                t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y1, 0), b0, (float8)(0.0f));
                t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y1, 1), b0, (float8)(0.0f));
                t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y1, 2), b0, (float8)(0.0f));
                t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y1, 3), b0, (float8)(0.0f));
                t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y1, 4), b1, t0);
                t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y1, 5), b1, t1);
                t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y1, 6), b1, t2);
                t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_UP64B_SLICE(y1, 7), b1, t3);
                c4 = fma(t0, (float8)(sc), c4);
                c5 = fma(t1, (float8)(sc), c5);
                c6 = fma(t2, (float8)(sc), c6);
                c7 = fma(t3, (float8)(sc), c7);
            }
            wv = wn;
        }
        #undef Q4T_UP64B_SLICE
        #undef Q4T_UP64B_PFW
    }

    const int mb = H * 2;
    #define Q4T_UP64B_HALF(A0, A1, A2, A3, MOFF) { \
        const int _rb = (MOFF) + s * 8; \
        if (live) { \
            intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(0 * H + nb_h * 16, m0 + _rb)); \
            intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(1 * H + nb_h * 16, m0 + _rb)); \
            intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(2 * H + nb_h * 16, m0 + _rb)); \
            intel_sub_group_2d_block_prefetch_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(3 * H + nb_h * 16, m0 + _rb)); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][0][0], as_uint8(native_recip((float8)(1.0f) + native_exp(-(A0))))); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][1][0], as_uint8(native_recip((float8)(1.0f) + native_exp(-(A1))))); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][2][0], as_uint8(native_recip((float8)(1.0f) + native_exp(-(A2))))); \
            intel_sub_group_block_write8((local uint*)&sig_slm[s][n_loc][3][0], as_uint8(native_recip((float8)(1.0f) + native_exp(-(A3))))); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (live) { \
            ushort h0[8], h1[8], h2[8], h3[8]; \
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(0 * H + nb_h * 16, m0 + _rb), h0); \
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(1 * H + nb_h * 16, m0 + _rb), h1); \
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(2 * H + nb_h * 16, m0 + _rb), h2); \
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)hn, hnb, M, hnb, (int2)(3 * H + nb_h * 16, m0 + _rb), h3); \
            const float8 g0 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[0][n_loc][s][0])); \
            const float8 g1 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[1][n_loc][s][0])); \
            const float8 g2 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[2][n_loc][s][0])); \
            const float8 g3 = as_float8(intel_sub_group_block_read8((const local uint*)&sig_slm[3][n_loc][s][0])); \
            float8 acc; \
            _Pragma("unroll") \
            for (int r = 0; r < 8; ++r) { \
                float a = g0[r] * q4t_bf16_to_f32(h0[r]); \
                a = fma(g1[r], q4t_bf16_to_f32(h1[r]), a); \
                a = fma(g2[r], q4t_bf16_to_f32(h2[r]), a); \
                a = fma(g3[r], q4t_bf16_to_f32(h3[r]), a); \
                acc[r] = a * 0.25f; \
            } \
            ushort ob[8]; \
            vstore8(intel_convert_bfloat168_as_ushort8(acc), 0, ob); \
            if (m0 + _rb + 8 <= M) { \
                intel_sub_group_2d_block_write_16b_8r16x1c((global void*)mixed_out, mb, M, mb, (int2)(nb_h * 16, m0 + _rb), ob); \
            } else { \
                _Pragma("unroll") \
                for (int r = 0; r < 8; ++r) { \
                    const int gm = m0 + _rb + r; \
                    if (gm < M) mixed_out[(long)gm * H + d] = ob[r]; \
                } \
            } \
        } \
    }
    Q4T_UP64B_HALF(c0, c1, c2, c3, 0);
    if (has_hi) {
        barrier(CLK_LOCAL_MEM_FENCE);
        Q4T_UP64B_HALF(c4, c5, c6, c7, 32);
    }
    #undef Q4T_UP64B_HALF
}
#endif // QWEN4_I8_TIERS_DECODE128_ONLY

// =========================================================================
// 9k. Exact-BF16 W8G32 Prefill HC Down 32M x 256N (SK=2, Local=512, 32 KiB SLM, 1 barrier, 256-GRF, 0 B spill)
//     Covers all N=256 cols in 1 WG -> reads hc_normed 1x from L2 instead of 4x across 4 N-WGs!
//     Grid: (ceil(N/256), ceil(M/32), 1), Local: (512, 1, 1) (N % 16 == 0, K % 64 == 0).
// =========================================================================
#ifndef QWEN4_I8_TIERS_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_down_w8g32_pre_m32_n256(
    global const ushort* restrict X_bf16,      // [M, K] BF16
    global const uint*   restrict W_vnni,      // [N/16, K/32, 8, 16] uint32
    global const ushort* restrict S_g32,       // [N/16, K/32, 16] BF16 group-32 scales
    global const float*  restrict partial_inj, // [M, 4, 4] FP32
    global ushort*       restrict Y_lr,        // [M, N] BF16
    global float*        restrict inj_out,     // [M, 4] FP32
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int n_wg = (int)get_group_id(0) * 256;
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;
    const int sk   = sg >> 4;    // 0..1 (split-K 2)
    const int sn   = sg & 15;    // 0..15 (16 x 16 = 256 cols)

    if (has_inj && get_group_id(0) == 0 && lid < 32) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                long b = (long)gm * 16 + r;
                float t = partial_inj[b + 0] + partial_inj[b + 4] + partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f * native_recip(1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int nb      = (n_wg >> 4) + sn;
    const bool live   = (nb * 16 < N);
    const int k32_tot = K >> 5;
    const int kb0     = (sk * k32_tot) >> 1;
    const int kb1     = ((sk + 1) * k32_tot) >> 1;
    const int xb      = K * 2;
    global const uint*   w_nb = live ? (W_vnni + (long)nb * k32_tot * 128) : W_vnni;
    global const ushort* s_nb = live ? (S_g32  + (long)nb * k32_tot * 16)  : S_g32;

    float8 f0 = (float8)(0.0f), f1 = (float8)(0.0f), f2 = (float8)(0.0f), f3 = (float8)(0.0f);

    #define Q4T_DN256_PFW(WP, KB) \
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((global void*)(WP), 64, k32_tot * 8, 64, (int2)(0, (KB) * 8))
    #define Q4T_DN256_SLICE(XV, RB) as_short8(__builtin_shufflevector((XV), (XV), \
        8 * (RB) + 0, 8 * (RB) + 1, 8 * (RB) + 2, 8 * (RB) + 3, 8 * (RB) + 4, 8 * (RB) + 5, 8 * (RB) + 6, 8 * (RB) + 7))

    if (live) {
        if (sn == 0 && kb0 < kb1) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)(kb0 << 5, m0));
            if (kb0 + 1 < kb1) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb0 + 1) << 5, m0));
        }
        if (kb0 < kb1)     Q4T_DN256_PFW(w_nb, kb0);
        if (kb0 + 1 < kb1) Q4T_DN256_PFW(w_nb, kb0 + 1);
        for (int kb = kb0; kb < kb1; ++kb) {
            if (kb + 2 < kb1) {
                if (sn == 0) intel_sub_group_2d_block_prefetch_16b_32r16x2c((global void*)X_bf16, xb, M, xb, (int2)((kb + 2) << 5, m0));
                Q4T_DN256_PFW(w_nb, kb + 2);
            }
            const q4t_ushort64 x0 = __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
                (long)X_bf16, xb - 1, M - 1, xb - 1, (int2)(kb << 5, m0));
            const uint8 w0 = intel_sub_group_block_read8(w_nb + (long)kb * 128);
            const float sc = q4t_bf16_to_f32(intel_sub_group_block_read_us(s_nb + (long)kb * 16));
            const int8 b0  = q4t_i8x16_to_bf16(w0.lo);
            const int8 b1  = q4t_i8x16_to_bf16(w0.hi);
            float8 t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN256_SLICE(x0, 0), b0, (float8)(0.0f));
            float8 t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN256_SLICE(x0, 1), b0, (float8)(0.0f));
            float8 t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN256_SLICE(x0, 2), b0, (float8)(0.0f));
            float8 t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN256_SLICE(x0, 3), b0, (float8)(0.0f));
            t0 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN256_SLICE(x0, 4), b1, t0);
            t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN256_SLICE(x0, 5), b1, t1);
            t2 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN256_SLICE(x0, 6), b1, t2);
            t3 = intel_sub_group_bf16_bf16_matrix_mad_k16(Q4T_DN256_SLICE(x0, 7), b1, t3);
            f0 = fma(t0, (float8)(sc), f0);
            f1 = fma(t1, (float8)(sc), f1);
            f2 = fma(t2, (float8)(sc), f2);
            f3 = fma(t3, (float8)(sc), f3);
        }
    }
    #undef Q4T_DN256_SLICE
    #undef Q4T_DN256_PFW

    // Cross-half SK=2 SLM exchange (32 KiB, 1 barrier): sk==0 owns rows 0..15, sk==1 owns rows 16..31.
    local float red[2][16][2][128] __attribute__((aligned(64)));
    if (sk == 0) {
        intel_sub_group_block_write8((local uint*)&red[0][sn][0][0], as_uint8(f2));
        intel_sub_group_block_write8((local uint*)&red[0][sn][1][0], as_uint8(f3));
    } else {
        intel_sub_group_block_write8((local uint*)&red[1][sn][0][0], as_uint8(f0));
        intel_sub_group_block_write8((local uint*)&red[1][sn][1][0], as_uint8(f1));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (live) {
        const float8 p0 = as_float8(intel_sub_group_block_read8((const local uint*)&red[1 - sk][sn][0][0]));
        const float8 p1 = as_float8(intel_sub_group_block_read8((const local uint*)&red[1 - sk][sn][1][0]));
        const float8 x_lo = (((sk == 0) ? f0 : f2) + p0) * 0.25f;
        const float8 x_hi = (((sk == 0) ? f1 : f3) + p1) * 0.25f;
        const float8 y_lo = x_lo * native_recip((float8)(1.0f) + native_exp(-x_lo));
        const float8 y_hi = x_hi * native_recip((float8)(1.0f) + native_exp(-x_hi));
        ushort ob0[8], ob1[8];
        vstore8(intel_convert_bfloat168_as_ushort8(y_lo), 0, ob0);
        vstore8(intel_convert_bfloat168_as_ushort8(y_hi), 0, ob1);
        const int col = nb * 16 + lane;
        const int yb  = N * 2;
        const int r0  = sk * 16;
        if (m0 + r0 + 8 <= M) {
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)(nb * 16, m0 + r0), ob0);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r0 + r;
                if (gm < M) Y_lr[(long)gm * N + col] = ob0[r];
            }
        }
        if (m0 + r0 + 16 <= M) {
            intel_sub_group_2d_block_write_16b_8r16x1c((global void*)Y_lr, yb, M, yb, (int2)(nb * 16, m0 + r0 + 8), ob1);
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r0 + 8 + r;
                if (gm < M) Y_lr[(long)gm * N + col] = ob1[r];
            }
        }
    }
}
#endif // QWEN4_I8_TIERS_DECODE128_ONLY

#if defined(XE_TARGET_DG2)
#include "dg2_hc_sg8.h"
#define DG2_LMH_SG8_I8
#include "dg2_lmh_sg8.h"
#endif
