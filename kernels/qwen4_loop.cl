// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// DG2/Xe1: Xe2 SG16 DPAS builtins are FMA-emulated on DG2.
#include "dg2_block_io.h"
#include "dg2_dpas.h"

// Looped-Qwen4-35B-A3B workspace entry & cross-pass mixer kernels (Intel Xe2).
// Strictly row-independent (M-invariant): every row computes identical FP32 math
// with a single round-to-nearest-even BF16 conversion at the end.

inline float bf16_to_f32(ushort u) {
    return as_float(((uint)u) << 16);
}

inline ushort f32_to_bf16_rne(float f) {
    uint u = as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16) | 0x0040u); // NaN
    uint lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (ushort)(u >> 16);
}

// 1. Entry prep: grouped (1+w) RMSNorm on A and S_prev per stream h in 0..3.
// Grid: (4, M, 1), Local: (256, 1, 1).
// Writes out_cat[m, 0..8191] = ns, out_cat[m, 8192..16383] = na (ns FIRST, then na).
kernel void qwen4_loop_entry_prep(
    global const ushort* restrict A,         // [M, 8192] BF16
    global const ushort* restrict S_prev,    // [M, 8192] BF16
    global const float*  restrict norm_a,    // [8192] F32
    global const float*  restrict norm_s,    // [8192] F32
    global float*        restrict out_cat,   // [M, 16384] F32
    global float*        restrict out_rms_a, // [M, 4] F32
    global float*        restrict out_rms_ns,// [M, 4] F32
    const int M,
    const float eps
) {
    int h   = (int)get_group_id(0); // 0..3
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0); // 0..255
    if (m >= M) return;

    const int base_h = h * 2048;
    const size_t row8 = (size_t)m * 8192 + (size_t)base_h;
    const size_t row16 = (size_t)m * 16384 + (size_t)base_h;

    float sa = 0.0f, ss = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float af = bf16_to_f32(A[row8 + d]);
        float sf = bf16_to_f32(S_prev[row8 + d]);
        sa += af * af;
        ss += sf * sf;
    }
    local float shm_a[256];
    local float shm_s[256];
    shm_a[lid] = sa;
    shm_s[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) {
            shm_a[lid] += shm_a[lid + st];
            shm_s[lid] += shm_s[lid + st];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rms_a = sqrt(shm_a[0] * (1.0f / 2048.0f) + eps);
    float rms_s = sqrt(shm_s[0] * (1.0f / 2048.0f) + eps);
    float inv_a = 1.0f / rms_a;
    float inv_s = 1.0f / rms_s;

    float sns = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float af = bf16_to_f32(A[row8 + d]);
        float sf = bf16_to_f32(S_prev[row8 + d]);
        float na = (af * inv_a) * (1.0f + norm_a[base_h + d]);
        float ns = (sf * inv_s) * (1.0f + norm_s[base_h + d]);
        out_cat[row16 + d]        = ns;
        out_cat[row16 + 8192 + d] = na;
        sns += ns * ns;
    }
    shm_s[lid] = sns;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) shm_s[lid] += shm_s[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out_rms_a[(size_t)m * 4 + h]  = rms_a;
        out_rms_ns[(size_t)m * 4 + h] = sqrt(shm_s[0] * (1.0f / 2048.0f) + eps);
    }
}

// 2. Mixer prep: grouped (1+w) RMSNorm on S_prev into FP32 [M, 8192].
// Grid: (4, M, 1), Local: (256, 1, 1).
kernel void qwen4_loop_mixer_prep(
    global const ushort* restrict S_prev, // [M, 8192] BF16
    global const float*  restrict norm_m, // [8192] F32
    global float*        restrict out_u,  // [M, 8192] F32
    const int M,
    const float eps
) {
    int h   = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    if (m >= M) return;

    const int base_h = h * 2048;
    const size_t row8 = (size_t)m * 8192 + (size_t)base_h;
    float ss = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float sf = bf16_to_f32(S_prev[row8 + d]);
        ss += sf * sf;
    }
    local float shm[256];
    shm[lid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) shm[lid] += shm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_s = 1.0f / sqrt(shm[0] * (1.0f / 2048.0f) + eps);
    for (int d = lid; d < 2048; d += 256) {
        float sf = bf16_to_f32(S_prev[row8 + d]);
        out_u[row8 + d] = (sf * inv_s) * (1.0f + norm_m[base_h + d]);
    }
}

// 3. Low-rank down projection: U128[m, r] = sum_k X[m, k] * W_t[k, r].
// X: FP32 [M, K], W_t: BF16 [K, 128], U128: FP32 [M, 128].
// Grid: (8, M, 1), Local: (256, 1, 1) -> 16 output cols x 16 K-workers per WG.
// 100% coalesced BF16 reads, deterministic K-reduction, strictly M-invariant.
kernel void qwen4_loop_lr_down(
    global const float*  restrict X,     // [M, K] F32
    global const ushort* restrict W_t,   // [K, 128] BF16
    global float*        restrict U128,  // [M, 128] F32
    const int M,
    const int K
) {
    int col_blk = (int)get_group_id(0); // 0..7 -> 16 cols each
    int m       = (int)get_group_id(1);
    int lid     = (int)get_local_id(0); // 0..255
    if (m >= M) return;

    int c_local = lid & 15;             // 0..15
    int kw      = lid >> 4;             // 0..15
    int col     = col_blk * 16 + c_local;
    global const float* xr = X + (size_t)m * K;

    float acc = 0.0f;
    for (int k = kw; k < K; k += 16) {
        acc += xr[k] * bf16_to_f32(W_t[(size_t)k * 128 + col]);
    }
    local float shm[16][16];
    shm[kw][c_local] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 8; st > 0; st >>= 1) {
        if (kw < st) shm[kw][c_local] += shm[kw + st][c_local];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (kw == 0) {
        U128[(size_t)m * 128 + col] = shm[0][c_local];
    }
}

// 4. Low-rank up projection: delta[m, d] = sum_r U128[m, r] * W_t[r, d].
// U128: FP32 [M, 128], W_t: BF16 [128, 8192], delta: FP32 [M, 8192].
// Grid: (32, M, 1), Local: (256, 1, 1).
kernel void qwen4_loop_lr_up(
    global const float*  restrict U128,   // [M, 128] F32
    global const ushort* restrict W_t,    // [128, 8192] BF16
    global float*        restrict delta,  // [M, 8192] F32
    const int M
) {
    int wg  = (int)get_group_id(0); // 0..31 -> 256 cols each
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    if (m >= M) return;

    local float u_shm[128];
    if (lid < 128) u_shm[lid] = U128[(size_t)m * 128 + lid];
    barrier(CLK_LOCAL_MEM_FENCE);

    int col = wg * 256 + lid;
    float acc = 0.0f;
    for (int r = 0; r < 128; ++r) {
        acc += u_shm[r] * bf16_to_f32(W_t[(size_t)r * 8192 + col]);
    }
    delta[(size_t)m * 8192 + col] = acc;
}

// 3b. XMX-tiled low-rank down projection for prefill (M >= 16): U128[M, 128] = X[M, K] @ W_t[K, 128].
// Grid: (2, ceil(M / 32), 1), Local: (128, 1, 1) -> 8 subgroups (4 M-tiles x 2 N-tiles = 32 x 64 per WG).
// Reads W_t ONCE per 32 rows (32x less memory traffic) and computes in Xe2 BF16 XMX DPAS (FP32 accum).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_loop_lr_down_xmx(
    global const float*  restrict X,     // [M, K] F32 (K % 32 == 0)
    global const ushort* restrict W_t,   // [K, 128] BF16
    global float*        restrict U128,  // [M, 128] F32
    const int M,
    const int K
) {
    local ushort x_slm[32 * 32] __attribute__((aligned(64))); // 2 KiB
    local ushort w_slm[32 * 64] __attribute__((aligned(64))); // 4 KiB

    const int n_blk = (int)get_group_id(0);        // 0..1 -> 64 cols each
    const int m0    = (int)get_group_id(1) * 32;
    const int lid   = (int)get_local_id(0);        // 0..127
    const int sg    = (int)get_sub_group_id();     // 0..7
    const int lane  = (int)get_sub_group_local_id(); // 0..15

    const int sg_m = sg >> 1;  // 0..3 -> 8 rows each
    const int sg_n = sg & 1;   // 0..1 -> 32 cols each (2 x 16)
    const int r0   = sg_m * 8;
    const int c0   = sg_n * 32;
    const int n0   = n_blk * 64;

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int idx = lid; idx < 32 * 32; idx += 128) {
            const int r = idx >> 5;
            const int k = idx & 31;
            const int gm = m0 + r;
            x_slm[idx] = (gm < M) ? f32_to_bf16_rne(X[(size_t)gm * K + k0 + k]) : (ushort)0;
        }
        for (int idx = lid; idx < 32 * 64; idx += 128) {
            const int k = idx >> 6;
            const int c = idx & 63;
            w_slm[idx] = W_t[(size_t)(k0 + k) * 128 + n0 + c];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            short8 a;
            a.s0 = (short)x_slm[(r0 + 0) * 32 + kk + lane];
            a.s1 = (short)x_slm[(r0 + 1) * 32 + kk + lane];
            a.s2 = (short)x_slm[(r0 + 2) * 32 + kk + lane];
            a.s3 = (short)x_slm[(r0 + 3) * 32 + kk + lane];
            a.s4 = (short)x_slm[(r0 + 4) * 32 + kk + lane];
            a.s5 = (short)x_slm[(r0 + 5) * 32 + kk + lane];
            a.s6 = (short)x_slm[(r0 + 6) * 32 + kk + lane];
            a.s7 = (short)x_slm[(r0 + 7) * 32 + kk + lane];

            int8 b0, b1;
            const int col0 = c0 + lane;
            const int col1 = c0 + 16 + lane;
            b0.s0 = as_int((ushort2)(w_slm[(kk +  0) * 64 + col0], w_slm[(kk +  1) * 64 + col0]));
            b0.s1 = as_int((ushort2)(w_slm[(kk +  2) * 64 + col0], w_slm[(kk +  3) * 64 + col0]));
            b0.s2 = as_int((ushort2)(w_slm[(kk +  4) * 64 + col0], w_slm[(kk +  5) * 64 + col0]));
            b0.s3 = as_int((ushort2)(w_slm[(kk +  6) * 64 + col0], w_slm[(kk +  7) * 64 + col0]));
            b0.s4 = as_int((ushort2)(w_slm[(kk +  8) * 64 + col0], w_slm[(kk +  9) * 64 + col0]));
            b0.s5 = as_int((ushort2)(w_slm[(kk + 10) * 64 + col0], w_slm[(kk + 11) * 64 + col0]));
            b0.s6 = as_int((ushort2)(w_slm[(kk + 12) * 64 + col0], w_slm[(kk + 13) * 64 + col0]));
            b0.s7 = as_int((ushort2)(w_slm[(kk + 14) * 64 + col0], w_slm[(kk + 15) * 64 + col0]));

            b1.s0 = as_int((ushort2)(w_slm[(kk +  0) * 64 + col1], w_slm[(kk +  1) * 64 + col1]));
            b1.s1 = as_int((ushort2)(w_slm[(kk +  2) * 64 + col1], w_slm[(kk +  3) * 64 + col1]));
            b1.s2 = as_int((ushort2)(w_slm[(kk +  4) * 64 + col1], w_slm[(kk +  5) * 64 + col1]));
            b1.s3 = as_int((ushort2)(w_slm[(kk +  6) * 64 + col1], w_slm[(kk +  7) * 64 + col1]));
            b1.s4 = as_int((ushort2)(w_slm[(kk +  8) * 64 + col1], w_slm[(kk +  9) * 64 + col1]));
            b1.s5 = as_int((ushort2)(w_slm[(kk + 10) * 64 + col1], w_slm[(kk + 11) * 64 + col1]));
            b1.s6 = as_int((ushort2)(w_slm[(kk + 12) * 64 + col1], w_slm[(kk + 13) * 64 + col1]));
            b1.s7 = as_int((ushort2)(w_slm[(kk + 14) * 64 + col1], w_slm[(kk + 15) * 64 + col1]));

            acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, acc0);
            acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, acc1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #define Q4L_STORE_DN(R) if (m0 + r0 + (R) < M) { \
        const size_t _off = (size_t)(m0 + r0 + (R)) * 128 + n0 + c0; \
        U128[_off + lane]      = acc0.s##R; \
        U128[_off + 16 + lane] = acc1.s##R; \
    }
    Q4L_STORE_DN(0) Q4L_STORE_DN(1) Q4L_STORE_DN(2) Q4L_STORE_DN(3)
    Q4L_STORE_DN(4) Q4L_STORE_DN(5) Q4L_STORE_DN(6) Q4L_STORE_DN(7)
    #undef Q4L_STORE_DN
}

// 4b. XMX-tiled low-rank up projection for prefill (M >= 16): delta[M, 8192] = U128[M, 128] @ W_t[128, 8192].
// Grid: (128, ceil(M / 32), 1), Local: (128, 1, 1) -> 32 rows x 64 cols per WG, 32x weight reuse.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_loop_lr_up_xmx(
    global const float*  restrict U128,   // [M, 128] F32
    global const ushort* restrict W_t,    // [128, 8192] BF16
    global float*        restrict delta,  // [M, 8192] F32
    const int M
) {
    local ushort u_slm[32 * 128] __attribute__((aligned(64))); // 8 KiB
    local ushort w_slm[32 * 64]  __attribute__((aligned(64))); // 4 KiB

    const int n0   = (int)get_group_id(0) * 64;    // 0..8128
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);         // 0..127
    const int sg   = (int)get_sub_group_id();      // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15

    const int sg_m = sg >> 1;  // 0..3 -> 8 rows each
    const int sg_n = sg & 1;   // 0..1 -> 32 cols each
    const int r0   = sg_m * 8;
    const int c0   = sg_n * 32;

    for (int idx = lid; idx < 32 * 128; idx += 128) {
        const int r = idx >> 7;
        const int k = idx & 127;
        const int gm = m0 + r;
        u_slm[idx] = (gm < M) ? f32_to_bf16_rne(U128[(size_t)gm * 128 + k]) : (ushort)0;
    }

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);

    for (int k0 = 0; k0 < 128; k0 += 32) {
        for (int idx = lid; idx < 32 * 64; idx += 128) {
            const int k = idx >> 6;
            const int c = idx & 63;
            w_slm[idx] = W_t[(size_t)(k0 + k) * 8192 + n0 + c];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            short8 a;
            a.s0 = (short)u_slm[(r0 + 0) * 128 + k0 + kk + lane];
            a.s1 = (short)u_slm[(r0 + 1) * 128 + k0 + kk + lane];
            a.s2 = (short)u_slm[(r0 + 2) * 128 + k0 + kk + lane];
            a.s3 = (short)u_slm[(r0 + 3) * 128 + k0 + kk + lane];
            a.s4 = (short)u_slm[(r0 + 4) * 128 + k0 + kk + lane];
            a.s5 = (short)u_slm[(r0 + 5) * 128 + k0 + kk + lane];
            a.s6 = (short)u_slm[(r0 + 6) * 128 + k0 + kk + lane];
            a.s7 = (short)u_slm[(r0 + 7) * 128 + k0 + kk + lane];

            int8 b0, b1;
            const int col0 = c0 + lane;
            const int col1 = c0 + 16 + lane;
            b0.s0 = as_int((ushort2)(w_slm[(kk +  0) * 64 + col0], w_slm[(kk +  1) * 64 + col0]));
            b0.s1 = as_int((ushort2)(w_slm[(kk +  2) * 64 + col0], w_slm[(kk +  3) * 64 + col0]));
            b0.s2 = as_int((ushort2)(w_slm[(kk +  4) * 64 + col0], w_slm[(kk +  5) * 64 + col0]));
            b0.s3 = as_int((ushort2)(w_slm[(kk +  6) * 64 + col0], w_slm[(kk +  7) * 64 + col0]));
            b0.s4 = as_int((ushort2)(w_slm[(kk +  8) * 64 + col0], w_slm[(kk +  9) * 64 + col0]));
            b0.s5 = as_int((ushort2)(w_slm[(kk + 10) * 64 + col0], w_slm[(kk + 11) * 64 + col0]));
            b0.s6 = as_int((ushort2)(w_slm[(kk + 12) * 64 + col0], w_slm[(kk + 13) * 64 + col0]));
            b0.s7 = as_int((ushort2)(w_slm[(kk + 14) * 64 + col0], w_slm[(kk + 15) * 64 + col0]));

            b1.s0 = as_int((ushort2)(w_slm[(kk +  0) * 64 + col1], w_slm[(kk +  1) * 64 + col1]));
            b1.s1 = as_int((ushort2)(w_slm[(kk +  2) * 64 + col1], w_slm[(kk +  3) * 64 + col1]));
            b1.s2 = as_int((ushort2)(w_slm[(kk +  4) * 64 + col1], w_slm[(kk +  5) * 64 + col1]));
            b1.s3 = as_int((ushort2)(w_slm[(kk +  6) * 64 + col1], w_slm[(kk +  7) * 64 + col1]));
            b1.s4 = as_int((ushort2)(w_slm[(kk +  8) * 64 + col1], w_slm[(kk +  9) * 64 + col1]));
            b1.s5 = as_int((ushort2)(w_slm[(kk + 10) * 64 + col1], w_slm[(kk + 11) * 64 + col1]));
            b1.s6 = as_int((ushort2)(w_slm[(kk + 12) * 64 + col1], w_slm[(kk + 13) * 64 + col1]));
            b1.s7 = as_int((ushort2)(w_slm[(kk + 14) * 64 + col1], w_slm[(kk + 15) * 64 + col1]));

            acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, acc0);
            acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, acc1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #define Q4L_STORE_UP(R) if (m0 + r0 + (R) < M) { \
        const size_t _off = (size_t)(m0 + r0 + (R)) * 8192 + n0 + c0; \
        delta[_off + lane]      = acc0.s##R; \
        delta[_off + 16 + lane] = acc1.s##R; \
    }
    Q4L_STORE_UP(0) Q4L_STORE_UP(1) Q4L_STORE_UP(2) Q4L_STORE_UP(3)
    Q4L_STORE_UP(4) Q4L_STORE_UP(5) Q4L_STORE_UP(6) Q4L_STORE_UP(7)
    #undef Q4L_STORE_UP
}

// 5. Entry finalize: out = bf16(A + gs_tanh*(s_hat - A) + gm_tanh*delta_hat).
// Grid: (4, M, 1), Local: (256, 1, 1).
kernel void qwen4_loop_entry_finalize(
    global const ushort* restrict A,         // [M, 8192] BF16
    global const float*  restrict cat_ns,    // [M, 16384] F32 (first 8192 = ns)
    global const float*  restrict delta,     // [M, 8192] F32
    global const float*  restrict rms_a_buf, // [M, 4] F32
    global const float*  restrict rms_ns_buf,// [M, 4] F32
    global const float*  restrict gs_tanh,   // [8192] F32
    global const float*  restrict gm_tanh,   // [8192] F32
    global ushort*       restrict out_bf16,  // [M, 8192] BF16
    const int M,
    const float eps
) {
    int h   = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    if (m >= M) return;

    const int base_h = h * 2048;
    const size_t row8  = (size_t)m * 8192  + (size_t)base_h;
    const size_t row16 = (size_t)m * 16384 + (size_t)base_h;

    float sd = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float df = delta[row8 + d];
        sd += df * df;
    }
    local float shm[256];
    shm[lid] = sd;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) shm[lid] += shm[lid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rms_a  = rms_a_buf[(size_t)m * 4 + h];
    float rms_ns = rms_ns_buf[(size_t)m * 4 + h];
    float rms_d  = sqrt(shm[0] * (1.0f / 2048.0f) + eps);
    float s_scale = rms_a / rms_ns;
    float d_scale = rms_a / rms_d;

    for (int d = lid; d < 2048; d += 256) {
        float af    = bf16_to_f32(A[row8 + d]);
        float s_hat = cat_ns[row16 + d] * s_scale;
        float d_hat = delta[row8 + d]   * d_scale;
        float y = af + gs_tanh[base_h + d] * (s_hat - af) + gm_tanh[base_h + d] * d_hat;
        out_bf16[row8 + d] = f32_to_bf16_rne(y);
    }
}

// 6. Mixer finalize: out = bf16(one_plus_dkappa * X + gamma_tanh * delta_hat).
// Grid: (4, M, 1), Local: (256, 1, 1). Can operate in-place (out_bf16 == X).
kernel void qwen4_loop_mixer_finalize(
    global const ushort* restrict X,               // [M, 8192] BF16
    global const float*  restrict delta,           // [M, 8192] F32
    global const float*  restrict one_plus_dkappa, // [8192] F32
    global const float*  restrict gamma_tanh,      // [8192] F32
    global ushort*       restrict out_bf16,        // [M, 8192] BF16
    const int M,
    const float eps
) {
    int h   = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    if (m >= M) return;

    const int base_h = h * 2048;
    const size_t row8 = (size_t)m * 8192 + (size_t)base_h;

    float sx = 0.0f, sd = 0.0f;
    for (int d = lid; d < 2048; d += 256) {
        float xf = bf16_to_f32(X[row8 + d]);
        float df = delta[row8 + d];
        sx += xf * xf;
        sd += df * df;
    }
    local float shm_x[256];
    local float shm_d[256];
    shm_x[lid] = sx;
    shm_d[lid] = sd;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) {
            shm_x[lid] += shm_x[lid + st];
            shm_d[lid] += shm_d[lid + st];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rms_x = sqrt(shm_x[0] * (1.0f / 2048.0f) + eps);
    float rms_d = sqrt(shm_d[0] * (1.0f / 2048.0f) + eps);
    float d_scale = rms_x / rms_d;

    for (int d = lid; d < 2048; d += 256) {
        float xf    = bf16_to_f32(X[row8 + d]);
        float d_hat = delta[row8 + d] * d_scale;
        float y = one_plus_dkappa[base_h + d] * xf + gamma_tanh[base_h + d] * d_hat;
        out_bf16[row8 + d] = f32_to_bf16_rne(y);
    }
}
