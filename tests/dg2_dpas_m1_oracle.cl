// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Minimal DPAS k16 probes for DG2 (pci 0x5690), plus two copies of the XeBit4
// M=1 GEMV with the B operand of the "-24 trick" taken from an immediate (the
// form the engine compiles) and from memory.
//
// Every kernel is dispatched with an explicit 16-lane subgroup. The A operand is
// always bf16 1.0, so the expected value of `mad(a, B, 0)` does not depend on
// the operand lane layout: a k16 dot of ones against a B matrix of -24 is
//   -24 * 16 = -384.0  (0xC3C00000)
// in every one of the outputs. `-384.0` finite vs NaN/Inf is the whole question.
//
// The GEMV copies take X_rot all-ones as well, so the CPU reference is
// layout-free: out[col] = D[col] * sum_k (q[col,k] - 8) * (u[col,k/16] + 1) + B.
//
// Host: tests/dg2_dpas_m1_oracle_host.cpp, runner: tests/dg2_dpas_m1_oracle.sh.

#ifndef XE_TARGET_DG2
#error "this oracle only builds for the DG2 target (-DXE_TARGET_DG2)"
#endif

#include "dg2_block_io.h"

#define BF16_ONE   0x3F80u
#define B_M24_PAIR 0xC1C0C1C0u

// ---- runtime facts about the dispatch -------------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_echo(global const uint* A, global uint* O, global float* F) {
    const int lane = (int)get_sub_group_local_id();
    const uint v = A[lane];
    O[lane] = v;
    F[lane] = as_float(v);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_info(global int* out) {
    const int gid = (int)get_global_id(0);
    out[5 * gid + 0] = (int)get_sub_group_size();
    out[5 * gid + 1] = (int)get_num_sub_groups();
    out[5 * gid + 2] = (int)get_enqueued_local_size(0);
    out[5 * gid + 3] = (int)get_sub_group_id();
    out[5 * gid + 4] = (int)get_sub_group_local_id();
}

// ---- plain DPAS k16, M=1 (scalar `short` A) --------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_m1_const(global const ushort* A, global float* C) {
    const int lane = (int)get_sub_group_local_id();
    const int8 b_m24 = (int8)(B_M24_PAIR);
    const short a = as_short((ushort)A[lane]);
    C[lane] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_m1_mem(global const ushort* A, global const uint* B, global float* C) {
    const int lane = (int)get_sub_group_local_id();
    const int8 b = as_int8(vload8(0, B + 8 * lane));
    const short a = as_short((ushort)A[lane]);
    C[lane] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, 0.0f);
}

// Same bits, but splatted at run time from a kernel argument instead of an
// implicit constant.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_m1_splat(global const ushort* A, global float* C, const uint pattern) {
    const int lane = (int)get_sub_group_local_id();
    const int8 b_m24 = as_int8((uint8)(pattern));
    const short a = as_short((ushort)A[lane]);
    C[lane] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);
}

// ---- plain DPAS k16, M=1, N=8 (short4 A, int8 B, float4 result) ------------
//
// The B operand is `int8` (16 bf16) for every M/N shape; only A and the
// accumulator change width (short = N16, short4 = N8, short8 = M8/N8).

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_m1n8_const(global const ushort* A, global float* C) {
    const int lane = (int)get_sub_group_local_id();
    const int8 b_m24 = (int8)(B_M24_PAIR);
    const short4 a = as_short4(vload4(0, A + 4 * lane));
    float4 r = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, (float4)(0.0f));
    vstore4(r, 0, C + 4 * lane);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_m1n8_mem(global const ushort* A, global const uint* B, global float* C) {
    const int lane = (int)get_sub_group_local_id();
    const int8 b = as_int8(vload8(0, B + 8 * lane));
    const short4 a = as_short4(vload4(0, A + 4 * lane));
    float4 r = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, (float4)(0.0f));
    vstore4(r, 0, C + 4 * lane);
}

// ---- plain DPAS k16, M=8 (short8 A, int8 B, float8 result) -----------------

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_m8_const(global const ushort* A, global float* C) {
    const int lane = (int)get_sub_group_local_id();
    const short8 a = as_short8(vload8(0, A + 8 * lane));
    const int8 b_m24 = (int8)(B_M24_PAIR);
    float8 r = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, (float8)(0.0f));
    vstore8(r, 0, C + 8 * lane);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_m8_mem(global const ushort* A, global const uint* B, global float* C) {
    const int lane = (int)get_sub_group_local_id();
    const short8 a = as_short8(vload8(0, A + 8 * lane));
    const int8 b = as_int8(vload8(0, B + 8 * lane));
    float8 r = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, (float8)(0.0f));
    vstore8(r, 0, C + 8 * lane);
}

// ---- int8 DPAS k32 (the XeBit3 linear path) -------------------------------
//
// IGC *does* emit a dpas for this builtin on DG2, but only with exec size 8 in
// a SIMD16 kernel, so check it numerically too: A = B = int8 1, k32 -> 32.

__attribute__((intel_reqd_sub_group_size(16)))
kernel void t_i8_m8(global const uint* A, global const uint* B, global int* C) {
    const int lane = (int)get_sub_group_local_id();
    const int8 a = as_int8(vload8(0, A + 8 * lane));
    const int8 b = as_int8(vload8(0, B + 8 * lane));
    const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int8)(0));
    vstore8(r, 0, C + 8 * lane);
}

// Same int8 mad in a sub-group-8 kernel: is the defect tied to SIMD16?
__attribute__((intel_reqd_sub_group_size(8)))
kernel void t_i8_m8_sg8(global const uint* A, global const uint* B, global int* C) {
    const int lane = (int)get_sub_group_local_id();
    const int8 a = as_int8(vload8(0, A + 8 * lane));
    const int8 b = as_int8(vload8(0, B + 8 * lane));
    const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(a, b, (int8)(0));
    vstore8(r, 0, C + 8 * lane);
}

// ---- the engine's M=1 XeBit4 GEMV, B operand selectable --------------------
//
// Body copied verbatim from DEFINE_Q4_X4_BF16_DPAS_M1 in kernels/qwen4_ops.cl so
// the numbers are comparable; the only change is how b_m24 is materialised
// (B24_DECL) and the kernel name.

inline uint t_load_u4(global const ushort* U, const int kb, const int N, const int n0, const int lane) {
    if (n0 + 16 <= N) {
        return (uint)intel_sub_group_block_read_us(U + (long)kb * N + n0);
    }
    const int col = n0 + lane;
    return (col < N) ? (uint)U[(long)kb * N + col] : 0u;
}

inline int8 t_unpack_plus16(const uint wa, const uint wb) {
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

#define DEFINE_T_Q4_M1(NAME, K_SPLIT, WG_N, PF_STEP, B24_DECL)                                   \
__attribute__((intel_reqd_sub_group_size(16)))                                                   \
kernel void NAME(                                                                                \
    global const ushort* X_rot,                                                                  \
    global const uint*   W_base,                                                                 \
    global const ushort* U_base,                                                                 \
    global const float*  D_base,                                                                 \
    global const float*  B_base,                                                                 \
    global ushort*       C_base,                                                                 \
    global const uint*   B24,                                                                    \
    const int M,                                                                                 \
    const int N,                                                                                 \
    const int K                                                                                  \
) {                                                                                              \
    (void)M;                                                                                     \
    local float slm[K_SPLIT][WG_N][16];                                                          \
    const int lane = (int)get_sub_group_local_id();                                              \
    const int sg   = (int)get_sub_group_id();                                                    \
    const int ks   = sg % (K_SPLIT);                                                             \
    const int wn   = sg / (K_SPLIT);                                                             \
    const int n0   = ((int)get_group_id(0) * (WG_N) + wn) * 16;                                  \
    const bool active = (n0 < N);                                                                \
    const int k8   = K >> 3;                                                                     \
    const int n_kb = K >> 6;                                                                     \
    B24_DECL                                                                                     \
                                                                                                 \
    float acc = 0.0f;                                                                            \
    if (active) {                                                                                \
        __attribute__((opencl_unroll_hint(1)))                                                   \
        for (int kb = ks; kb < n_kb; kb += (K_SPLIT)) {                                          \
            if (kb + (PF_STEP) * (K_SPLIT) < n_kb) {                                             \
                intel_sub_group_2d_block_prefetch_32b_8r16x1c(                                   \
                    (global void*)W_base, N * 4, k8, N * 4,                                      \
                    (int2)(n0, (kb + (PF_STEP) * (K_SPLIT)) * 8));                               \
            }                                                                                    \
            uint w[8];                                                                           \
            intel_sub_group_2d_block_read_32b_8r16x1c(                                           \
                (global void*)W_base, N * 4, k8, N * 4, (int2)(n0, kb * 8), w);                  \
            const uint u4 = t_load_u4(U_base, kb, N, n0, lane);                                  \
            _Pragma("unroll")                                                                    \
            for (int half_i = 0; half_i < 2; ++half_i) {                                         \
                const int g0 = half_i * 2;                                                       \
                const int g1 = g0 + 1;                                                           \
                const float sc0 = (float)(((u4 >> (4 * g0)) & 0xFu) + 1u);                       \
                const float sc1 = (float)(((u4 >> (4 * g1)) & 0xFu) + 1u);                       \
                const int8 b0 = t_unpack_plus16(w[2 * g0], w[2 * g0 + 1]);                       \
                const int8 b1 = t_unpack_plus16(w[2 * g1], w[2 * g1 + 1]);                       \
                const ushort2 ab = intel_sub_group_block_read_us2(X_rot + kb * 64 + half_i * 32);\
                const short a0 = as_short(ab.x);                                                 \
                const short a1 = as_short(ab.y);                                                 \
                float x0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, 0.0f);            \
                float d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, x0);                 \
                acc = fma(sc0, d0, acc);                                                         \
                float x1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, 0.0f);            \
                float d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, x1);                 \
                acc = fma(sc1, d1, acc);                                                         \
            }                                                                                    \
        }                                                                                        \
    }                                                                                            \
                                                                                                 \
    slm[ks][wn][lane] = acc;                                                                     \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                \
                                                                                                 \
    const int col = n0 + lane;                                                                   \
    if (ks == 0 && active && col < N) {                                                          \
        const float dc = D_base[col];                                                            \
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;                                     \
        float sum = 0.0f;                                                                        \
        _Pragma("unroll")                                                                        \
        for (int k = 0; k < (K_SPLIT); ++k) sum += slm[k][wn][lane];                             \
        C_base[col] = intel_convert_bfloat16_as_ushort(fma(sum, dc, bc));                        \
    }                                                                                            \
}

DEFINE_T_Q4_M1(t_q4x4_m1_sk4_const,  4,  2,  2, const int8 b_m24 = (int8)(B_M24_PAIR);)
DEFINE_T_Q4_M1(t_q4x4_m1_sk4_mem,    4,  2,  2, const int8 b_m24 = as_int8(vload8(0, B24 + 8 * lane));)
DEFINE_T_Q4_M1(t_q4x4_m1_sk16_const, 16, 1, 16, const int8 b_m24 = (int8)(B_M24_PAIR);)
DEFINE_T_Q4_M1(t_q4x4_m1_sk16_mem,   16, 1, 16, const int8 b_m24 = as_int8(vload8(0, B24 + 8 * lane));)
