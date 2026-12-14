// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe-HPG SG8 native DPAS kernels for T6 (#69): LM head prefill paths,
// PLE BF16 prefill, XeBit4 dense prefill, and XeBit4 dense decode overrides.
// Included only by kernels/qwen4_ops.cl when XE_TARGET_DG2 is defined.

#if defined(XE_TARGET_DG2)

#undef intel_sub_group_bf16_bf16_matrix_mad_k16
#undef intel_sub_group_f16_f16_matrix_mad_k16
#undef intel_sub_group_i8_i8_matrix_mad_k32
#undef intel_sub_group_i8_u8_matrix_mad_k32

#define T6O_SG8 __attribute__((intel_reqd_sub_group_size(8)))

static inline int8 t6o_i8x16_to_bf16(const uint4 w) {
    return as_int8(intel_convert_bfloat1616_as_ushort16(convert_float16(as_char16(w))));
}
static inline ushort t6o_f32_to_bf16(const float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
static inline int t6o_as_int_u(const uint v) {
    return as_int(v);
}

// ---------------------------------------------------------------------------
// BF16 X[M,H] -> SG8 DPAS A layout [ceil(M/8)][H/16][8 rows][8 lanes] u32.
// Grid: (ceil(ceil(M/8)*(H/16) / 8), 1, 1), Local: (64,1,1) = 8 SG8.
// ---------------------------------------------------------------------------
T6O_SG8 kernel void qwen4_bf16_pack_sg8(
    global const ushort* restrict X,
    global uint*         restrict Apack,
    const int M,
    const int H
) {
    const int h16 = H >> 4;
    // Pad to a 64-row boundary so both 32-row (LMH m32) and 64-row (BF16 t64) DPAS tiles
    // read only zeroed, in-bounds A row blocks for arbitrary M.
    const int total = (((M + 63) >> 6) << 3) * h16;
    const int tile = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    if (tile >= total) return;
    const int lane = (int)get_sub_group_local_id();
    const int mb = tile / h16;
    const int k16 = tile - mb * h16;
    const int row0 = mb << 3;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int row = row0 + m;
        uint v = 0u;
        if (row < M) {
            const long off = (long)row * H + (k16 << 4) + 2 * lane;
            v = *((global const uint*)(X + off));
        }
        Apack[(long)tile * 64 + m * 8 + lane] = v;
    }
}

// ---------------------------------------------------------------------------
// BF16 prefill GEMM: Y = A[M,K] @ W[N,K]^T, SG8 bf16 dpas.8x8.
// Grid: (ceil(N/128), ceil(M/(8*MB)), 1), Local: (128,1,1).
// ---------------------------------------------------------------------------
#define DEFINE_T6O_BF16_GEMM(NAME, MB)                                                    \
T6O_SG8 kernel void NAME(                                                                 \
    global const ushort* restrict Apack,                                                  \
    global const ushort* restrict W,                                                      \
    global ushort*       restrict Y,                                                      \
    const int M, const int N, const int K                                                 \
) {                                                                                       \
    const int wgid = (int)get_group_id(0);                                                \
    const int rowbase = (int)get_group_id(1) * (8 * (MB));                                \
    const int sg = (int)get_sub_group_id();                                               \
    const int lane = (int)get_sub_group_local_id();                                       \
    const int col = wgid * 128 + sg * 8 + lane;                                           \
    const int kb_tot = K >> 5;                                                            \
    const int h16 = K >> 4;                                                               \
    const bool col_ok = (col < N);                                                        \
    global const uint* wp = (global const uint*)(W + (long)(col_ok ? col : 0) * K);       \
    float8 acc[MB];                                                                       \
    _Pragma("unroll") for (int rb = 0; rb < (MB); ++rb) acc[rb] = (float8)(0.0f);         \
    __attribute__((opencl_unroll_hint(1)))                                                \
    for (int kb = 0; kb < kb_tot; ++kb) {                                                 \
        const long wo = (long)kb * 16;                                                    \
        int8 b_lo = (int8)(0);                                                            \
        int8 b_hi = (int8)(0);                                                            \
        if (col_ok) {                                                                     \
            b_lo = as_int8(vload8(0, wp + wo));                                           \
            b_hi = as_int8(vload8(0, wp + wo + 8));                                       \
        }                                                                                 \
        _Pragma("unroll")                                                                 \
        for (int rb = 0; rb < (MB); ++rb) {                                               \
            const int rbg = (rowbase >> 3) + rb;                                          \
            const long tlo = (long)rbg * h16 + 2 * kb;                                    \
            const int8 a_lo = as_int8(intel_sub_group_block_read8(                        \
                (global const uint*)Apack + tlo * 64));                                   \
            const int8 a_hi = as_int8(intel_sub_group_block_read8(                        \
                (global const uint*)Apack + (tlo + 1) * 64));                             \
            acc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a_lo, b_lo, acc[rb]);      \
            acc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a_hi, b_hi, acc[rb]);      \
        }                                                                                 \
    }                                                                                     \
    _Pragma("unroll")                                                                     \
    for (int rb = 0; rb < (MB); ++rb) {                                                   \
        _Pragma("unroll")                                                                 \
        for (int r = 0; r < 8; ++r) {                                                     \
            const int row = rowbase + rb * 8 + r;                                         \
            if (col_ok && row < M) Y[(long)row * N + col] = t6o_f32_to_bf16(acc[rb][r]); \
        }                                                                                 \
    }                                                                                     \
}
DEFINE_T6O_BF16_GEMM(qwen4_bf16_gemm_sg8_t32, 4)
DEFINE_T6O_BF16_GEMM(qwen4_bf16_gemm_sg8_t64, 8)

// ---------------------------------------------------------------------------
// BF16 lm_head prefill (replaces lm_head_bf16_xmx_f32 for M>8 on DG2).
// FP32 output + optional tanh softcap. Grid: (ceil(V/128),ceil(M/32),1), Local128.
// ---------------------------------------------------------------------------
T6O_SG8 kernel void lm_head_bf16_xmx_f32_sg8(
    global const ushort* restrict Apack,
    global const ushort* restrict W,
    global float*        restrict C,
    const int M, const int V, const int K, const float softcap
) {
    const int wgid = (int)get_group_id(0);
    const int rowbase = (int)get_group_id(1) * 32;
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col = wgid * 128 + sg * 8 + lane;
    const int kb_tot = K >> 5;
    const int h16 = K >> 4;
    const bool col_ok = (col < V);
    global const uint* wp = (global const uint*)(W + (long)(col_ok ? col : 0) * K);
    float8 acc[4];
    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) acc[rb] = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int kb = 0; kb < kb_tot; ++kb) {
        const long wo = (long)kb * 16;
        int8 b_lo = (int8)(0);
        int8 b_hi = (int8)(0);
        if (col_ok) {
            b_lo = as_int8(vload8(0, wp + wo));
            b_hi = as_int8(vload8(0, wp + wo + 8));
        }
        #pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            const int rbg = (rowbase >> 3) + rb;
            const long tlo = (long)rbg * h16 + 2 * kb;
            const int8 a_lo = as_int8(intel_sub_group_block_read8(
                (global const uint*)Apack + tlo * 64));
            const int8 a_hi = as_int8(intel_sub_group_block_read8(
                (global const uint*)Apack + (tlo + 1) * 64));
            acc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a_lo, b_lo, acc[rb]);
            acc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a_hi, b_hi, acc[rb]);
        }
    }
    if (col_ok) {
        __attribute__((opencl_unroll_hint(1)))
        for (int rb = 0; rb < 4; ++rb) {
            __attribute__((opencl_unroll_hint(1)))
            for (int r = 0; r < 8; ++r) {
                const int row = rowbase + rb * 8 + r;
                if (row < M) {
                    float v = acc[rb][r];
                    if (softcap > 0.0f) v = softcap * tanh(v / softcap);
                    C[(long)row * V + col] = v;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Legacy W8A8 VNNI INT8 lm_head SG8 (replaces qwen4_lm_head_i8_vnni_dpas on DG2).
// X_i8 row-major [M,H] + X_sx[M]; handles M<=32 in one launch (MB=4 row groups).
// Grid: (ceil(V/128), ceil(M/32), 1), Local: (128,1,1).
// ---------------------------------------------------------------------------
T6O_SG8 kernel void qwen4_lm_head_i8_vnni_dpas_sg8(
    global const char*  restrict X_i8,
    global const float* restrict X_sx,
    global const uint*  restrict W_vnni,
    global const float* restrict W_sc,
    global float*       restrict logits_out,
    global float*       restrict wg_max_val,
    global int*         restrict wg_max_idx,
    const int M, const int V, const int H
) {
    const int wgid = (int)get_group_id(0);
    const int num_wg = (int)get_num_groups(0);
    const int rowbase = (int)get_group_id(1) * 32;
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nb = wgid * 8 + (sg >> 1);
    const int hlf = sg & 1;
    const int col = wgid * 128 + sg * 8 + lane;
    const int kb_tot = H >> 5;

    local float slm_val[32][16];
    local int   slm_idx[32][16];
    int8 acc[4];
    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) acc[rb] = (int8)(0);

    if (nb * 16 < V) {
        global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
        __attribute__((opencl_unroll_hint(1)))
        for (int kb = 0; kb < kb_tot; ++kb) {
            const long base = (long)kb * 128 + hlf * 8 + lane;
            const int8 bq = (int8)(
                t6o_as_int_u(wt[base + 0 * 16]), t6o_as_int_u(wt[base + 1 * 16]),
                t6o_as_int_u(wt[base + 2 * 16]), t6o_as_int_u(wt[base + 3 * 16]),
                t6o_as_int_u(wt[base + 4 * 16]), t6o_as_int_u(wt[base + 5 * 16]),
                t6o_as_int_u(wt[base + 6 * 16]), t6o_as_int_u(wt[base + 7 * 16]));
            #pragma unroll
            for (int rb = 0; rb < 4; ++rb) {
                const int row0 = rowbase + rb * 8;
                int8 a;
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int row = row0 + m;
                    uint v = 0u;
                    if (row < M)
                        v = *((global const uint*)(X_i8 + (long)row * H + kb * 32 + 4 * lane));
                    a[m] = t6o_as_int_u(v);
                }
                acc[rb] = intel_sub_group_i8_i8_matrix_mad_k32(a, bq, acc[rb]);
            }
        }
    }
    const float wsc = (col < V) ? W_sc[col] : 0.0f;
    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lr = rb * 8 + r;
            const int row = rowbase + lr;
            const bool ok = (row < M && col < V);
            const float lg = ok ? ((float)acc[rb][r] * X_sx[row]) * wsc : -1e30f;
            if (ok) logits_out[(long)row * V + col] = lg;
            const float smax = sub_group_reduce_max(lg);
            const int cand = (lg == smax && ok) ? col : V;
            const int best = sub_group_reduce_min(cand);
            if (lane == 0) { slm_val[lr][sg] = smax; slm_idx[lr][sg] = best; }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 32) {
        const int row = rowbase + lid;
        if (row < M) {
            float bv = slm_val[lid][0];
            int bi = slm_idx[lid][0];
            #pragma unroll
            for (int s = 1; s < 16; ++s) {
                const float v = slm_val[lid][s];
                const int i = slm_idx[lid][s];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            wg_max_val[(long)row * num_wg + wgid] = bv;
            wg_max_idx[(long)row * num_wg + wgid] = bi;
        }
    }
}

// ---------------------------------------------------------------------------
// XeBit4 dense prefill: pack row-major A_i8 [M,K] -> xq [K/32][tp][32B].
// ---------------------------------------------------------------------------
kernel void qwen4_actq_i8_pack_sg8(
    global const char* restrict A_i8,
    global char*       restrict xq,
    const int M,
    const int K,
    const int tp
) {
    const long total = (long)tp * (K >> 4);
    const long idx = (long)get_global_id(0);
    if (idx >= total) return;
    const int h16 = K >> 4;
    const int m = (int)(idx / h16);
    const int k16 = (int)(idx - (long)m * h16);
    uint4 v = (uint4)(0u, 0u, 0u, 0u);
    if (m < M) v = *((global const uint4*)(A_i8 + (long)m * K + k16 * 16));
    const int k32 = k16 >> 1;
    const int hlf = k16 & 1;
    const long doff = (((long)k32 * tp + m) * 32) + hlf * 16;
    *((global uint4*)(xq + doff)) = v;
}

// XeBit4 dense q_pack nibble order (same as hf_dg2_unpack_k32_s8 /
// q4o_unpack_k16_bf16_plus16): in each uint32 word byte b holds K=8r+b in
// its low nibble and K=8r+4+b in its high nibble. Each 32-K block uses four
// q_pack rows w0..w3; low/high nibbles give the eight DPAS K-quads.
static inline int t6o_xb4_s8_nib4(const uint nib4, const int u) {
    const uint prod = nib4 * (uint)u;
    return as_int((prod + (0x80808080u - (uint)u * 0x08080808u)) ^ 0x80808080u);
}
static inline int8 t6o_xb4_dec4_32(uint w0, uint w1, uint w2, uint w3, int ul, int uh) {
    const uint l0 = w0 & 0x0F0F0F0Fu, h0 = (w0 >> 4) & 0x0F0F0F0Fu;
    const uint l1 = w1 & 0x0F0F0F0Fu, h1 = (w1 >> 4) & 0x0F0F0F0Fu;
    const uint l2 = w2 & 0x0F0F0F0Fu, h2 = (w2 >> 4) & 0x0F0F0F0Fu;
    const uint l3 = w3 & 0x0F0F0F0Fu, h3 = (w3 >> 4) & 0x0F0F0F0Fu;
    return (int8)(
        t6o_xb4_s8_nib4(l0, ul), t6o_xb4_s8_nib4(h0, ul),
        t6o_xb4_s8_nib4(l1, ul), t6o_xb4_s8_nib4(h1, ul),
        t6o_xb4_s8_nib4(l2, uh), t6o_xb4_s8_nib4(h2, uh),
        t6o_xb4_s8_nib4(l3, uh), t6o_xb4_s8_nib4(h3, uh)
    );
}

// W4A8 dense prefill SG8 int8 dpas.8x8; int32 accumulation across all K,
// epilogue fma(acc, Sx*d_row, bias) -> BF16 (bit-identical formula to hf_dpas).
// Grid: (ceil(M/TMM), ceil(N/64), 1), Local: (64,1,1) = 8 SG8.
#define DEFINE_T6O_DENSE_X4_I8(NAME, TMMV)                                                \
T6O_SG8 kernel void NAME(                                                                 \
    global const uint*   restrict wq,                                                     \
    global const ushort* restrict wu,                                                     \
    global const float*  restrict wd,                                                     \
    global const float*  restrict bias,                                                   \
    global const char*   restrict xq,                                                     \
    global const float*  restrict Sx,                                                     \
    global ushort*       restrict dst,                                                    \
    const int M, const int N, const int K, const int tp                                   \
) {                                                                                       \
    const int lane = (int)get_sub_group_local_id();                                       \
    const int sg = (int)get_sub_group_id();                                               \
    const int r0 = ((int)get_group_id(1) * 8 + sg) * 8;                                   \
    const int t0 = (int)get_group_id(0) * (TMMV);                                         \
    const int nb = K >> 8;                                                                \
    const int n = min(r0 + lane, N - 1);                                                  \
    const bool col_ok = (r0 + lane < N);                                                  \
    int8 acc[(TMMV) / 8];                                                                 \
    _Pragma("unroll") for (int g = 0; g < (TMMV) / 8; ++g) acc[g] = (int8)(0);            \
    for (int kb = 0; kb < nb; ++kb) {                                                     \
        _Pragma("unroll")                                                                 \
        for (int sb = 0; sb < 8; ++sb) {                                                  \
            const int j32 = kb * 8 + sb;                                                  \
            const ushort u16 = wu[(long)(j32 >> 1) * N + n];                              \
            const int sh = (j32 & 1) ? 8 : 0;                                             \
            const int ul = (int)((u16 >> sh) & 0xFu) + 1;                                 \
            const int uh = (int)((u16 >> (sh + 4)) & 0xFu) + 1;                           \
            const uint w0 = wq[(long)(4 * j32 + 0) * N + n];                              \
            const uint w1 = wq[(long)(4 * j32 + 1) * N + n];                              \
            const uint w2 = wq[(long)(4 * j32 + 2) * N + n];                              \
            const uint w3 = wq[(long)(4 * j32 + 3) * N + n];                              \
            const int8 bq = t6o_xb4_dec4_32(w0, w1, w2, w3, ul, uh);                      \
            _Pragma("unroll")                                                             \
            for (int g = 0; g < (TMMV) / 8; ++g) {                                        \
                if (t0 + 8 * g < tp) {                                                    \
                    const int8 a = as_int8(intel_sub_group_block_read8(                   \
                        (global const uint*)(xq + (long)j32 * tp * 32 +                   \
                                             (long)(t0 + 8 * g) * 32)));                  \
                    acc[g] = intel_sub_group_i8_i8_matrix_mad_k32(a, bq, acc[g]);         \
                }                                                                         \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
    if (col_ok) {                                                                         \
        const float dr = wd[n];                                                           \
        const float bc = (bias != 0) ? bias[n] : 0.0f;                                    \
        _Pragma("unroll")                                                                 \
        for (int g = 0; g < (TMMV) / 8; ++g) {                                            \
            float8 sx_v = (float8)(0.0f);                                                 \
            _Pragma("unroll")                                                             \
            for (int m = 0; m < 8; ++m) {                                                 \
                const int t = t0 + 8 * g + m;                                             \
                sx_v[m] = (t < M) ? Sx[t] : 0.0f;                                         \
            }                                                                             \
            const float8 fv = fma(convert_float8(acc[g]), sx_v * dr, bc);                 \
            const float v[8] = { fv.s0, fv.s1, fv.s2, fv.s3, fv.s4, fv.s5, fv.s6, fv.s7 };\
            _Pragma("unroll")                                                             \
            for (int m = 0; m < 8; ++m) {                                                 \
                const int t = t0 + 8 * g + m;                                             \
                if (t < M) dst[(long)t * N + (r0 + lane)] = t6o_f32_to_bf16(v[m]);        \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
}
DEFINE_T6O_DENSE_X4_I8(qwen4_dense_x4_i8_sg8_t8, 8)
DEFINE_T6O_DENSE_X4_I8(qwen4_dense_x4_i8_sg8_t16, 16)
DEFINE_T6O_DENSE_X4_I8(qwen4_dense_x4_i8_sg8_t32, 32)

// ---------------------------------------------------------------------------
// XeBit4 dense decode/verify overrides (native SG8, replaces SG16 FMA shim
// kernels under the same names; Xe2 definitions are guarded out on DG2).
// ---------------------------------------------------------------------------
static inline void t6o_load_w8(global const uint* W_base, const long row0, const int N,
                               const int col_base, const int lane, uint w[8]) {
    const int col = col_base + lane;
    const int c = (col < N) ? col : 0;
    const bool ok = (col < N);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint v = W_base[(row0 + r) * (long)N + c];
        w[r] = ok ? v : 0u;
    }
}
static inline uint t6o_load_u4(global const ushort* U_base, const int kb, const int N,
                               const int col_base, const int lane) {
    const int col = col_base + lane;
    if (col < N) return (uint)U_base[(long)kb * N + col];
    return 0u;
}
static inline int t6o_a_pair(global const ushort* X, const int kbase, const int lane) {
    const global uint* p = (const global uint*)(X + kbase + 2 * lane);
    return as_int(*p);
}
static inline int8 t6o_a8(global const ushort* X, const int M, const int K,
                          const int kbase, const int lane) {
    int8 a;
    const int kb = kbase + 2 * lane;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int row = (t < M) ? t : 0;
        const global uint* p = (const global uint*)(X + (long)row * K + kb);
        a[t] = as_int(*p);
    }
    return a;
}

#define DEFINE_T6O_X4_M1(NAME, KSPLIT, WGN)                                               \
T6O_SG8 kernel void NAME(                                                                 \
    global const ushort* X_rot,                                                           \
    global const uint*   W_base,                                                          \
    global const ushort* U_base,                                                          \
    global const float*  D_base,                                                          \
    global const float*  B_base,                                                          \
    global ushort*       C_base,                                                          \
    const int M, const int N, const int K                                                 \
) {                                                                                       \
    (void)M;                                                                              \
    local float slm[(KSPLIT)][(WGN)][8];                                                  \
    const int lane = (int)get_sub_group_local_id();                                       \
    const int sg = (int)get_sub_group_id();                                               \
    const int ks = sg % (KSPLIT);                                                         \
    const int wn = sg / (KSPLIT);                                                         \
    const int col_base = ((int)get_group_id(0) * (WGN) + wn) * 8;                         \
    const int col = col_base + lane;                                                      \
    const int n_kb = K >> 6;                                                              \
    const int8 b_m24 = (int8)(0xC1C0C1C0);                                                \
    float acc = 0.0f;                                                                     \
    if (col < N) {                                                                        \
        __attribute__((opencl_unroll_hint(1)))                                            \
        for (int kb = ks; kb < n_kb; kb += (KSPLIT)) {                                    \
            uint w[8];                                                                    \
            t6o_load_w8(W_base, (long)kb * 8, N, col_base, lane, w);                      \
            const uint u4 = t6o_load_u4(U_base, kb, N, col_base, lane);                   \
            const int kbase = kb << 6;                                                    \
            _Pragma("unroll")                                                             \
            for (int g = 0; g < 4; ++g) {                                                 \
                const float sc = (float)(((u4 >> (4 * g)) & 0xFu) + 1u);                  \
                const int8 b = q4o_unpack_k16_bf16_plus16(w[2 * g], w[2 * g + 1]);        \
                const int a = t6o_a_pair(X_rot, kbase + g * 16, lane);                    \
                float d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);       \
                d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, d);                    \
                acc = fma(sc, d, acc);                                                    \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
    slm[ks][wn][lane] = acc;                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                         \
    if (ks == 0 && col < N) {                                                             \
        float sum = 0.0f;                                                                 \
        _Pragma("unroll")                                                                 \
        for (int k = 0; k < (KSPLIT); ++k) sum += slm[k][wn][lane];                       \
        const float dc = D_base[col];                                                     \
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;                              \
        C_base[col] = intel_convert_bfloat16_as_ushort(fma(sum, dc, bc));                 \
    }                                                                                     \
}

#define DEFINE_T6O_X4_M8(NAME, KSPLIT, WGN)                                               \
T6O_SG8 kernel void NAME(                                                                 \
    global const ushort* X_rot,                                                           \
    global const uint*   W_base,                                                          \
    global const ushort* U_base,                                                          \
    global const float*  D_base,                                                          \
    global const float*  B_base,                                                          \
    global ushort*       C_base,                                                          \
    const int M, const int N, const int K                                                 \
) {                                                                                       \
    local float slm[(KSPLIT)][(WGN)][8][8];                                               \
    const int lane = (int)get_sub_group_local_id();                                       \
    const int sg = (int)get_sub_group_id();                                               \
    const int ks = sg % (KSPLIT);                                                         \
    const int wn = sg / (KSPLIT);                                                         \
    const int col_base = ((int)get_group_id(0) * (WGN) + wn) * 8;                         \
    const int col = col_base + lane;                                                      \
    const int n_kb = K >> 6;                                                              \
    const int8 b_m24 = (int8)(0xC1C0C1C0);                                                \
    float8 acc = (float8)(0.0f);                                                          \
    if (col < N) {                                                                        \
        __attribute__((opencl_unroll_hint(1)))                                            \
        for (int kb = ks; kb < n_kb; kb += (KSPLIT)) {                                    \
            uint w[8];                                                                    \
            t6o_load_w8(W_base, (long)kb * 8, N, col_base, lane, w);                      \
            const uint u4 = t6o_load_u4(U_base, kb, N, col_base, lane);                   \
            const int kbase = kb << 6;                                                    \
            _Pragma("unroll")                                                             \
            for (int g = 0; g < 4; ++g) {                                                 \
                const float sc = (float)(((u4 >> (4 * g)) & 0xFu) + 1u);                  \
                const int8 b = q4o_unpack_k16_bf16_plus16(w[2 * g], w[2 * g + 1]);        \
                const int8 a = t6o_a8(X_rot, M, K, kbase + g * 16, lane);                 \
                float8 d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, (float8)(0.0f)); \
                d = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, d);                    \
                acc = fma((float8)sc, d, acc);                                            \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
    _Pragma("unroll")                                                                     \
    for (int t = 0; t < 8; ++t) slm[ks][wn][t][lane] = acc[t];                            \
    barrier(CLK_LOCAL_MEM_FENCE);                                                         \
    if (ks == 0 && col < N) {                                                             \
        const float dc = D_base[col];                                                     \
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;                              \
        _Pragma("unroll")                                                                 \
        for (int t = 0; t < 8; ++t) {                                                     \
            if (t < M) {                                                                  \
                float sum = 0.0f;                                                         \
                _Pragma("unroll")                                                         \
                for (int k = 0; k < (KSPLIT); ++k) sum += slm[k][wn][t][lane];            \
                C_base[(long)t * N + col] = intel_convert_bfloat16_as_ushort(fma(sum, dc, bc)); \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
}

#define DEFINE_T6O_X4_M16(NAME, KSPLIT, WGN)                                              \
T6O_SG8 kernel void NAME(                                                                 \
    global const ushort* X_rot,                                                           \
    global const uint*   W_base,                                                          \
    global const ushort* U_base,                                                          \
    global const float*  D_base,                                                          \
    global const float*  B_base,                                                          \
    global ushort*       C_base,                                                          \
    const int M, const int N, const int K                                                 \
) {                                                                                       \
    local float slm[(KSPLIT)][(WGN)][2][8][8];                                            \
    const int lane = (int)get_sub_group_local_id();                                       \
    const int sg = (int)get_sub_group_id();                                               \
    const int ks = sg % (KSPLIT);                                                         \
    const int wn = sg / (KSPLIT);                                                         \
    const int col_base = ((int)get_group_id(0) * (WGN) + wn) * 8;                         \
    const int col = col_base + lane;                                                      \
    const int n_kb = K >> 6;                                                              \
    const int8 b_m24 = (int8)(0xC1C0C1C0);                                                \
    float8 acc0 = (float8)(0.0f);                                                         \
    float8 acc1 = (float8)(0.0f);                                                         \
    if (col < N) {                                                                        \
        __attribute__((opencl_unroll_hint(1)))                                            \
        for (int kb = ks; kb < n_kb; kb += (KSPLIT)) {                                    \
            uint w[8];                                                                    \
            t6o_load_w8(W_base, (long)kb * 8, N, col_base, lane, w);                      \
            const uint u4 = t6o_load_u4(U_base, kb, N, col_base, lane);                   \
            const int kbase = kb << 6;                                                    \
            _Pragma("unroll")                                                             \
            for (int g = 0; g < 4; ++g) {                                                 \
                const float sc = (float)(((u4 >> (4 * g)) & 0xFu) + 1u);                  \
                const int8 b = q4o_unpack_k16_bf16_plus16(w[2 * g], w[2 * g + 1]);        \
                int8 a0 = (int8)(0);                                                      \
                int8 a1 = (int8)(0);                                                      \
                const int kb2 = kbase + g * 16 + 2 * lane;                                \
                _Pragma("unroll")                                                         \
                for (int t = 0; t < 8; ++t) {                                             \
                    const int r0 = (t < M) ? t : 0;                                       \
                    const int r1 = ((8 + t) < M) ? (8 + t) : 0;                           \
                    a0[t] = as_int(*((const global uint*)(X_rot + (long)r0 * K + kb2)));  \
                    a1[t] = as_int(*((const global uint*)(X_rot + (long)r1 * K + kb2)));  \
                }                                                                         \
                float8 d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b_m24, (float8)(0.0f)); \
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b, d0);                 \
                acc0 = fma((float8)sc, d0, acc0);                                         \
                float8 d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b_m24, (float8)(0.0f)); \
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b, d1);                 \
                acc1 = fma((float8)sc, d1, acc1);                                         \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
    _Pragma("unroll")                                                                     \
    for (int t = 0; t < 8; ++t) {                                                         \
        slm[ks][wn][0][t][lane] = acc0[t];                                                \
        slm[ks][wn][1][t][lane] = acc1[t];                                                \
    }                                                                                     \
    barrier(CLK_LOCAL_MEM_FENCE);                                                         \
    if (ks == 0 && col < N) {                                                             \
        const float dc = D_base[col];                                                     \
        const float bc = (B_base != 0) ? B_base[col] : 0.0f;                              \
        _Pragma("unroll")                                                                 \
        for (int rb = 0; rb < 2; ++rb) {                                                  \
            _Pragma("unroll")                                                             \
            for (int t = 0; t < 8; ++t) {                                                 \
                const int row = rb * 8 + t;                                               \
                if (row < M) {                                                            \
                    float sum = 0.0f;                                                     \
                    _Pragma("unroll")                                                     \
                    for (int k = 0; k < (KSPLIT); ++k) sum += slm[k][wn][rb][t][lane];    \
                    C_base[(long)row * N + col] =                                         \
                        intel_convert_bfloat16_as_ushort(fma(sum, dc, bc));               \
                }                                                                         \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
}

DEFINE_T6O_X4_M1(qwen4_x4_bf16_dpas_m1_sk16_n1, 16, 1)
DEFINE_T6O_X4_M1(qwen4_x4_bf16_dpas_m1_sk4_n2,   4, 4)
DEFINE_T6O_X4_M8(qwen4_x4_bf16_dpas_m4_sk16_n1, 16, 1)
DEFINE_T6O_X4_M8(qwen4_x4_bf16_dpas_m4_sk4_n2,   4, 4)
DEFINE_T6O_X4_M8(qwen4_x4_bf16_dpas_m8_sk16_n1, 16, 1)
DEFINE_T6O_X4_M8(qwen4_x4_bf16_dpas_m8_sk4_n2,   4, 4)
DEFINE_T6O_X4_M16(qwen4_x4_bf16_dpas_m16_sk16_n1, 16, 1)
DEFINE_T6O_X4_M16(qwen4_x4_bf16_dpas_m16_sk4_n2,   4, 4)

#endif // XE_TARGET_DG2
