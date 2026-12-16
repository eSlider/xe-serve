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
    if (!col_ok) return;                                                                  \
    global const uint* wp = (global const uint*)(W + (long)col * K);                      \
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
DEFINE_T6O_BF16_GEMM(qwen4_bf16_gemm_sg8_t8, 1)
// BF16 prefill GEMM with M/N reuse: 64 rows x 64 cols per SG8 work-groups
// (8 SG, each 8 N cols x 8 M=8 blocks) and a shared SLM A tile (8 rowblocks x
// 8 k16 blocks = 16 KiB, streamed over K in 128-element chunks).  Grid:
// (ceil(N/64), ceil(M/64), 1), Local: (64,1,1).  Same K-ascending BF16 DPAS
// accumulation and FP32->BF16 epilogue as t64 (bit-exact), loads A once per
// work-group instead of per SG, and runs from the 128-GRF module.
T6O_SG8 kernel void qwen4_bf16_gemm_sg8_m64n64(
    global const ushort* restrict Apack,
    global const ushort* restrict W,
    global ushort*       restrict Y,
    const int M, const int N, const int K
) {
    const int lane = (int)get_sub_group_local_id();
    const int sg = (int)get_sub_group_id();
    const int lid = (int)get_local_id(0);
    const int col = (int)get_group_id(0) * 64 + sg * 8 + lane;
    const int rowbase = (int)get_group_id(1) * 64;
    const bool active = (col < N);
    const int h16 = K >> 4;
    const int rb_base = (int)get_group_id(1) * 8;
    global const uint* wp = (global const uint*)(W + (long)(active ? col : 0) * K);
    local uint A_slm[8 * 8 * 64] __attribute__((aligned(64)));
    float8 acc[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) acc[g] = (float8)(0.0f);
    const int nchunk = K >> 7;
    for (int kc = 0; kc < nchunk; ++kc) {
        const int k16base = kc * 8;
        // Apack tiles are immutable; no barrier is needed between chunks for
        // global reads, only before overwriting the SLM tile.
        if (kc > 0) barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = lid; i < 1024; i += 64) {
            const int rb = i >> 7;
            const int off = i & 127;
            const long src_u = ((long)(rb_base + rb) * h16 + k16base) * 64;
            const uint4 v = *((global const uint4*)((global const uint*)Apack + src_u) + off);
            ((local uint4*)A_slm)[i] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            #pragma unroll 1
            for (int k = 0; k < 8; ++k) {
                const int kb16 = k16base + k;
                const int8 b = as_int8(vload8(0, wp + (long)kb16 * 8));
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int8 a = as_int8(intel_sub_group_block_read8(
                        (local const uint*)&A_slm[(g * 8 + k) * 64]));
                    acc[g] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc[g]);
                }
            }
        }
    }
    if (active) {
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = rowbase + g * 8 + r;
                if (row < M) Y[(long)row * N + col] = t6o_f32_to_bf16(acc[g][r]);
            }
        }
    }
}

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

// W4A8 dense prefill SG8 int8 dpas.8x8 with M-block reuse (G=4 -> 32 rows)
// and N-block reuse (H=HN -> 8*HN columns per SG) plus a work-group SLM A tile
// shared by all 8 SG along N.  Grid: (ceil(M/32), ceil(N/(64*HN)), 1),
// Local: (64,1,1) = 8 SG8.  Per K=256 block the work-group stages 32 rows x
// 256 int8 activations (8 KiB) once from xq via coalesced uint4 loads; every
// SG then reuses each unpacked W4 weight block (8 N columns) across 4 M=8
// DPAS blocks and each A block across HN N blocks.  Accumulation is still
// int32 in ascending K order with the exact baseline epilogue (bit-exact).
#define DEFINE_T6O_DENSE_X4_I8_M32(NAME, HN)                                             \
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
    const int lid = (int)get_local_id(0);                                                 \
    const int t0 = (int)get_group_id(0) * 32;                                             \
    const int sg_col0 = ((int)get_group_id(1) * 8 + sg) * (8 * (HN));                     \
    const int kblk = K >> 8;                                                              \
    int8 acc[4][(HN)];                                                                    \
    _Pragma("unroll") for (int g = 0; g < 4; ++g)                                         \
        _Pragma("unroll") for (int h = 0; h < (HN); ++h) acc[g][h] = (int8)(0);           \
    local uint A_slm[8][32][8] __attribute__((aligned(64)));                              \
    for (int kb = 0; kb < kblk; ++kb) {                                                   \
        const int jbase = kb * 8;                                                         \
        for (int i = lid; i < 512; i += 64) {                                             \
            const int sb = i >> 6;                                                        \
            const int off = i & 63;                                                       \
            const long src = ((long)(jbase + sb) * tp + t0) * 32;                         \
            ((local uint4*)A_slm)[i] = *((global const uint4*)(xq + src) + off);          \
        }                                                                                 \
        barrier(CLK_LOCAL_MEM_FENCE);                                                     \
        _Pragma("unroll")                                                                 \
        for (int sb = 0; sb < 8; ++sb) {                                                  \
            const int j32 = jbase + sb;                                                   \
            int8 av[4];                                                                   \
            _Pragma("unroll")                                                             \
            for (int g = 0; g < 4; ++g) {                                                 \
                av[g] = as_int8(intel_sub_group_block_read8(                              \
                    (local const uint*)&A_slm[sb][g * 8][0]));                            \
            }                                                                             \
            const int sh = (j32 & 1) ? 8 : 0;                                             \
            _Pragma("unroll")                                                             \
            for (int h = 0; h < (HN); ++h) {                                              \
                const int col = sg_col0 + h * 8 + lane;                                   \
                const int n = min(col, N - 1);                                            \
                const ushort u16 = wu[(long)(j32 >> 1) * N + n];                          \
                const int ul = (int)((u16 >> sh) & 0xFu) + 1;                             \
                const int uh = (int)((u16 >> (sh + 4)) & 0xFu) + 1;                       \
                const uint w0 = wq[(long)(4 * j32 + 0) * N + n];                          \
                const uint w1 = wq[(long)(4 * j32 + 1) * N + n];                          \
                const uint w2 = wq[(long)(4 * j32 + 2) * N + n];                          \
                const uint w3 = wq[(long)(4 * j32 + 3) * N + n];                          \
                const int8 bq = t6o_xb4_dec4_32(w0, w1, w2, w3, ul, uh);                  \
                _Pragma("unroll")                                                         \
                for (int g = 0; g < 4; ++g) {                                             \
                    acc[g][h] = intel_sub_group_i8_i8_matrix_mad_k32(av[g], bq, acc[g][h]); \
                }                                                                         \
            }                                                                             \
        }                                                                                 \
        barrier(CLK_LOCAL_MEM_FENCE);                                                     \
    }                                                                                     \
    _Pragma("unroll")                                                                     \
    for (int g = 0; g < 4; ++g) {                                                         \
        float8 sx_v = (float8)(0.0f);                                                     \
        _Pragma("unroll")                                                                 \
        for (int m = 0; m < 8; ++m) {                                                     \
            const int t = t0 + 8 * g + m;                                                 \
            sx_v[m] = (t < M) ? Sx[t] : 0.0f;                                             \
        }                                                                                 \
        _Pragma("unroll")                                                                 \
        for (int h = 0; h < (HN); ++h) {                                                  \
            const int col = sg_col0 + h * 8 + lane;                                       \
            if (col < N) {                                                                \
                const float dr = wd[col];                                                 \
                const float bc = (bias != 0) ? bias[col] : 0.0f;                          \
                const float8 fv = fma(convert_float8(acc[g][h]), sx_v * dr, bc);          \
                const float v[8] = { fv.s0, fv.s1, fv.s2, fv.s3,                          \
                                     fv.s4, fv.s5, fv.s6, fv.s7 };                        \
                _Pragma("unroll")                                                         \
                for (int m = 0; m < 8; ++m) {                                             \
                    const int t = t0 + 8 * g + m;                                         \
                    if (t < M) dst[(long)t * N + col] = t6o_f32_to_bf16(v[m]);            \
                }                                                                         \
            }                                                                             \
        }                                                                                 \
    }                                                                                     \
}
// Low-register (128-GRF) variant of the M/N-reuse dense kernel: HN=2 (32x128
// work-group tile) with the N-block loop outside and A operands reloaded from
// the shared SLM tile per N block, keeping the accumulators + one B operand in
// 128 GRFs (0 spill) so the kernel runs from the 128-GRF module for higher
// occupancy.  Same math, int32 accumulation order and epilogue as m32n256.
T6O_SG8 kernel void qwen4_dense_x4_i8_sg8_m32n128(
    global const uint*   restrict wq,
    global const ushort* restrict wu,
    global const float*  restrict wd,
    global const float*  restrict bias,
    global const char*   restrict xq,
    global const float*  restrict Sx,
    global ushort*       restrict dst,
    const int M, const int N, const int K, const int tp
) {
    const int lane = (int)get_sub_group_local_id();
    const int sg = (int)get_sub_group_id();
    const int lid = (int)get_local_id(0);
    const int t0 = (int)get_group_id(0) * 32;
    const int sg_col0 = ((int)get_group_id(1) * 8 + sg) * 16;
    const int kblk = K >> 8;
    int8 acc[4][2];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        acc[g][0] = (int8)(0);
        acc[g][1] = (int8)(0);
    }
    local uint A_slm[8][32][8] __attribute__((aligned(64)));
    for (int kb = 0; kb < kblk; ++kb) {
        const int jbase = kb * 8;
        for (int i = lid; i < 512; i += 64) {
            const int sb = i >> 6;
            const int off = i & 63;
            const long src = ((long)(jbase + sb) * tp + t0) * 32;
            ((local uint4*)A_slm)[i] = *((global const uint4*)(xq + src) + off);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            const int j32 = jbase + sb;
            const int sh = (j32 & 1) ? 8 : 0;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = sg_col0 + h * 8 + lane;
                const int n = min(col, N - 1);
                const ushort u16 = wu[(long)(j32 >> 1) * N + n];
                const int ul = (int)((u16 >> sh) & 0xFu) + 1;
                const int uh = (int)((u16 >> (sh + 4)) & 0xFu) + 1;
                const uint w0 = wq[(long)(4 * j32 + 0) * N + n];
                const uint w1 = wq[(long)(4 * j32 + 1) * N + n];
                const uint w2 = wq[(long)(4 * j32 + 2) * N + n];
                const uint w3 = wq[(long)(4 * j32 + 3) * N + n];
                const int8 bq = t6o_xb4_dec4_32(w0, w1, w2, w3, ul, uh);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int8 av = as_int8(intel_sub_group_block_read8(
                        (local const uint*)&A_slm[sb][g * 8][0]));
                    acc[g][h] = intel_sub_group_i8_i8_matrix_mad_k32(av, bq, acc[g][h]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float8 sx_v = (float8)(0.0f);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int t = t0 + 8 * g + m;
            sx_v[m] = (t < M) ? Sx[t] : 0.0f;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = sg_col0 + h * 8 + lane;
            if (col < N) {
                const float dr = wd[col];
                const float bc = (bias != 0) ? bias[col] : 0.0f;
                const float8 fv = fma(convert_float8(acc[g][h]), sx_v * dr, bc);
                const float v[8] = { fv.s0, fv.s1, fv.s2, fv.s3,
                                     fv.s4, fv.s5, fv.s6, fv.s7 };
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int t = t0 + 8 * g + m;
                    if (t < M) dst[(long)t * N + col] = t6o_f32_to_bf16(v[m]);
                }
            }
        }
    }
}
DEFINE_T6O_DENSE_X4_I8_M32(qwen4_dense_x4_i8_sg8_m32n256, 4)
// M=64 x N=128 (G=8 row blocks, HN=2 N blocks per SG) dense variant: halves
// packed-W traffic vs M=32 (W passes at M=512: 16 -> 8) while keeping the
// work-group A tile (64 rows x 256 int8 = 16 KiB) shared across all 8 SG.
// Grid: (ceil(M/64), ceil(N/128), 1), Local: (64,1,1). 256-GRF module.
T6O_SG8 kernel void qwen4_dense_x4_i8_sg8_m64n128(
    global const uint*   restrict wq,
    global const ushort* restrict wu,
    global const float*  restrict wd,
    global const float*  restrict bias,
    global const char*   restrict xq,
    global const float*  restrict Sx,
    global ushort*       restrict dst,
    const int M, const int N, const int K, const int tp
) {
    const int lane = (int)get_sub_group_local_id();
    const int sg = (int)get_sub_group_id();
    const int lid = (int)get_local_id(0);
    const int t0 = (int)get_group_id(0) * 64;
    const int sg_col0 = ((int)get_group_id(1) * 8 + sg) * 16;
    const int kblk = K >> 8;
    int8 acc[8][2];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        acc[g][0] = (int8)(0);
        acc[g][1] = (int8)(0);
    }
    local uint A_slm[8][64][8] __attribute__((aligned(64)));
    for (int kb = 0; kb < kblk; ++kb) {
        const int jbase = kb * 8;
        for (int i = lid; i < 1024; i += 64) {
            const int sb = i >> 7;
            const int off = i & 127;
            const long src = ((long)(jbase + sb) * tp + t0) * 32;
            ((local uint4*)A_slm)[i] = *((global const uint4*)(xq + src) + off);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            const int j32 = jbase + sb;
            const int sh = (j32 & 1) ? 8 : 0;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = sg_col0 + h * 8 + lane;
                const int n = min(col, N - 1);
                const ushort u16 = wu[(long)(j32 >> 1) * N + n];
                const int ul = (int)((u16 >> sh) & 0xFu) + 1;
                const int uh = (int)((u16 >> (sh + 4)) & 0xFu) + 1;
                const uint w0 = wq[(long)(4 * j32 + 0) * N + n];
                const uint w1 = wq[(long)(4 * j32 + 1) * N + n];
                const uint w2 = wq[(long)(4 * j32 + 2) * N + n];
                const uint w3 = wq[(long)(4 * j32 + 3) * N + n];
                const int8 bq = t6o_xb4_dec4_32(w0, w1, w2, w3, ul, uh);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int8 av = as_int8(intel_sub_group_block_read8(
                        (local const uint*)&A_slm[sb][g * 8][0]));
                    acc[g][h] = intel_sub_group_i8_i8_matrix_mad_k32(av, bq, acc[g][h]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        float8 sx_v = (float8)(0.0f);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int t = t0 + 8 * g + m;
            sx_v[m] = (t < M) ? Sx[t] : 0.0f;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = sg_col0 + h * 8 + lane;
            if (col < N) {
                const float dr = wd[col];
                const float bc = (bias != 0) ? bias[col] : 0.0f;
                const float8 fv = fma(convert_float8(acc[g][h]), sx_v * dr, bc);
                const float v[8] = { fv.s0, fv.s1, fv.s2, fv.s3,
                                     fv.s4, fv.s5, fv.s6, fv.s7 };
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int t = t0 + 8 * g + m;
                    if (t < M) dst[(long)t * N + col] = t6o_f32_to_bf16(v[m]);
                }
            }
        }
    }
}

// M=64 x N=128 dense W4A8 with 16 SG8 work-items (Local=128, 128-GRF):
// each SG owns 8 N columns and 8 M=8 blocks (64 rows), so one unpacked W
// block feeds 8 DPAS (2x M reuse vs m32n128) while keeping acc[8] at 64 GRF.
// Grid: (ceil(M/64), N/128, 1), Local: (128,1,1).  Same K order and epilogue.
T6O_SG8 kernel void qwen4_dense_x4_i8_sg8_m64n128_v2(
    global const uint*   restrict wq,
    global const ushort* restrict wu,
    global const float*  restrict wd,
    global const float*  restrict bias,
    global const char*   restrict xq,
    global const float*  restrict Sx,
    global ushort*       restrict dst,
    const int M, const int N, const int K, const int tp
) {
    const int lane = (int)get_sub_group_local_id();
    const int sg = (int)get_sub_group_id();
    const int lid = (int)get_local_id(0);
    const int t0 = (int)get_group_id(0) * 64;
    const int sg_col0 = ((int)get_group_id(1) * 16 + sg) * 8;
    const int kblk = K >> 8;
    int8 acc[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) acc[g] = (int8)(0);
    local uint A_slm[8][64][8] __attribute__((aligned(64)));
    for (int kb = 0; kb < kblk; ++kb) {
        const int jbase = kb * 8;
        for (int i = lid; i < 1024; i += 128) {
            const int sb = i >> 7;
            const int off = i & 127;
            const long src = ((long)(jbase + sb) * tp + t0) * 32;
            ((local uint4*)A_slm)[i] = *((global const uint4*)(xq + src) + off);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            const int j32 = jbase + sb;
            const int sh = (j32 & 1) ? 8 : 0;
            const int col = sg_col0 + lane;
            const int n = min(col, N - 1);
            const ushort u16 = wu[(long)(j32 >> 1) * N + n];
            const int ul = (int)((u16 >> sh) & 0xFu) + 1;
            const int uh = (int)((u16 >> (sh + 4)) & 0xFu) + 1;
            const uint w0 = wq[(long)(4 * j32 + 0) * N + n];
            const uint w1 = wq[(long)(4 * j32 + 1) * N + n];
            const uint w2 = wq[(long)(4 * j32 + 2) * N + n];
            const uint w3 = wq[(long)(4 * j32 + 3) * N + n];
            const int8 bq = t6o_xb4_dec4_32(w0, w1, w2, w3, ul, uh);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int8 av = as_int8(intel_sub_group_block_read8(
                    (local const uint*)&A_slm[sb][g * 8][0]));
                acc[g] = intel_sub_group_i8_i8_matrix_mad_k32(av, bq, acc[g]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        float8 sx_v = (float8)(0.0f);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int t = t0 + 8 * g + m;
            sx_v[m] = (t < M) ? Sx[t] : 0.0f;
        }
        const int col = sg_col0 + lane;
        if (col < N) {
            const float dr = wd[col];
            const float bc = (bias != 0) ? bias[col] : 0.0f;
            const float8 fv = fma(convert_float8(acc[g]), sx_v * dr, bc);
            const float v[8] = { fv.s0, fv.s1, fv.s2, fv.s3,
                                 fv.s4, fv.s5, fv.s6, fv.s7 };
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int t = t0 + 8 * g + m;
                if (t < M) dst[(long)t * N + col] = t6o_f32_to_bf16(v[m]);
            }
        }
    }
}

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

// M=1, C adjacent columns per lane (C=2 / C=4). Bit-exact with
// DEFINE_T6O_X4_M1: each lane loads C adjacent q_pack words per row with one
// 64-bit/128-bit global load (8 lanes = 64 B / 128 B contiguous per send),
// C u_pack nibbles with one 32-bit/64-bit load, and reuses each X_rot pair
// across all C DPAS chains (the common b_m24 DPAS is identical for every
// column and may be CSE'd). Row/U/X offsets are hoisted and incremented in
// 32-bit elements per K block. All lanes of a partially active subgroup run
// the loop (inactive lanes safely load column 0) because DPAS M=1 A is
// distributed across all 8 lanes; only col < N outputs are written. Host
// dispatch requires N % 4 == 0 and bounded shapes so 32-bit element offsets
// cannot overflow and every active lane's C-column group is in bounds.
#define DEFINE_T6O_X4_M1C2(NAME, KSPLIT, WGN)                                             \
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
    local float slm[(KSPLIT)][(WGN)][2][8];                                               \
    const int lane = (int)get_sub_group_local_id();                                       \
    const int sg = (int)get_sub_group_id();                                               \
    const int ks = sg % (KSPLIT);                                                         \
    const int wn = sg / (KSPLIT);                                                         \
    const int col_base = ((int)get_group_id(0) * (WGN) + wn) * 16;                        \
    const int col = col_base + lane * 2;                                                  \
    const int n_kb = K >> 6;                                                              \
    const int8 b_m24 = (int8)(0xC1C0C1C0);                                                \
    float acc0 = 0.0f;                                                                    \
    float acc1 = 0.0f;                                                                    \
    const bool lane_ok = (col < N);                                                       \
    const int col_safe = lane_ok ? col : 0;                                               \
    if (col_base < N) {                                                                   \
        const int w_row = N;                                                              \
        int w_off = (ks * 8) * N + col_safe;                                              \
        const int w_kb_step = 8 * (KSPLIT) * N;                                           \
        int u_off = ks * N + col_safe;                                                    \
        const int u_kb_step = (KSPLIT) * N;                                               \
        global const uint* X32 = (global const uint*)X_rot;                               \
        int x_off = ks * 32 + lane;                                                       \
        const int x_kb_step = (KSPLIT) * 32;                                              \
        __attribute__((opencl_unroll_hint(1)))                                            \
        for (int kb = ks; kb < n_kb; kb += (KSPLIT)) {                                    \
            uint w0[8], w1[8];                                                            \
            int off = w_off;                                                              \
            _Pragma("unroll")                                                             \
            for (int r = 0; r < 8; ++r) {                                                 \
                const uint2 v = *((global const uint2*)(W_base + off));                   \
                w0[r] = v.x;                                                              \
                w1[r] = v.y;                                                              \
                off += w_row;                                                             \
            }                                                                             \
            const uint u2w = *((global const uint*)(U_base + u_off));                     \
            const uint u0 = u2w & 0xFFFFu;                                                \
            const uint u1 = u2w >> 16;                                                    \
            _Pragma("unroll")                                                             \
            for (int g = 0; g < 4; ++g) {                                                 \
                const int a = as_int(X32[x_off + g * 8]);                                 \
                const float sc0 = (float)(((u0 >> (4 * g)) & 0xFu) + 1u);                 \
                const int8 b0 = q4o_unpack_k16_bf16_plus16(w0[2 * g], w0[2 * g + 1]);     \
                float d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);      \
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, d0);                 \
                acc0 = fma(sc0, d0, acc0);                                                \
                const float sc1 = (float)(((u1 >> (4 * g)) & 0xFu) + 1u);                 \
                const int8 b1 = q4o_unpack_k16_bf16_plus16(w1[2 * g], w1[2 * g + 1]);     \
                float d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);      \
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, d1);                 \
                acc1 = fma(sc1, d1, acc1);                                                \
            }                                                                             \
            w_off += w_kb_step;                                                           \
            u_off += u_kb_step;                                                           \
            x_off += x_kb_step;                                                           \
        }                                                                                 \
    }                                                                                     \
    slm[ks][wn][0][lane] = acc0;                                                          \
    slm[ks][wn][1][lane] = acc1;                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                                         \
    if (ks == 0 && col < N) {                                                             \
        _Pragma("unroll")                                                                 \
        for (int j = 0; j < 2; ++j) {                                                     \
            float sum = 0.0f;                                                             \
            _Pragma("unroll")                                                             \
            for (int k = 0; k < (KSPLIT); ++k) sum += slm[k][wn][j][lane];                \
            const int c = col + j;                                                        \
            const float dc = D_base[c];                                                   \
            const float bc = (B_base != 0) ? B_base[c] : 0.0f;                            \
            C_base[c] = intel_convert_bfloat16_as_ushort(fma(sum, dc, bc));              \
        }                                                                                 \
    }                                                                                     \
}

#define DEFINE_T6O_X4_M1C4(NAME, KSPLIT, WGN)                                             \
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
    local float slm[(KSPLIT)][(WGN)][4][8];                                               \
    const int lane = (int)get_sub_group_local_id();                                       \
    const int sg = (int)get_sub_group_id();                                               \
    const int ks = sg % (KSPLIT);                                                         \
    const int wn = sg / (KSPLIT);                                                         \
    const int col_base = ((int)get_group_id(0) * (WGN) + wn) * 32;                        \
    const int col = col_base + lane * 4;                                                  \
    const int n_kb = K >> 6;                                                              \
    const int8 b_m24 = (int8)(0xC1C0C1C0);                                                \
    float acc0 = 0.0f;                                                                    \
    float acc1 = 0.0f;                                                                    \
    float acc2 = 0.0f;                                                                    \
    float acc3 = 0.0f;                                                                    \
    const bool lane_ok = (col < N);                                                       \
    const int col_safe = lane_ok ? col : 0;                                               \
    if (col_base < N) {                                                                   \
        const int w_row = N;                                                              \
        int w_off = (ks * 8) * N + col_safe;                                              \
        const int w_kb_step = 8 * (KSPLIT) * N;                                           \
        int u_off = ks * N + col_safe;                                                    \
        const int u_kb_step = (KSPLIT) * N;                                               \
        global const uint* X32 = (global const uint*)X_rot;                               \
        int x_off = ks * 32 + lane;                                                       \
        const int x_kb_step = (KSPLIT) * 32;                                              \
        __attribute__((opencl_unroll_hint(1)))                                            \
        for (int kb = ks; kb < n_kb; kb += (KSPLIT)) {                                    \
            uint w0[8], w1[8], w2[8], w3[8];                                              \
            int off = w_off;                                                              \
            _Pragma("unroll")                                                             \
            for (int r = 0; r < 8; ++r) {                                                 \
                const uint4 v = *((global const uint4*)(W_base + off));                   \
                w0[r] = v.x;                                                              \
                w1[r] = v.y;                                                              \
                w2[r] = v.z;                                                              \
                w3[r] = v.w;                                                              \
                off += w_row;                                                             \
            }                                                                             \
            const uint2 u2w = *((global const uint2*)(U_base + u_off));                   \
            const uint u0 = u2w.x & 0xFFFFu;                                              \
            const uint u1 = u2w.x >> 16;                                                  \
            const uint u2 = u2w.y & 0xFFFFu;                                              \
            const uint u3 = u2w.y >> 16;                                                  \
            _Pragma("unroll")                                                             \
            for (int g = 0; g < 4; ++g) {                                                 \
                const int a = as_int(X32[x_off + g * 8]);                                 \
                const float sc0 = (float)(((u0 >> (4 * g)) & 0xFu) + 1u);                 \
                const int8 b0 = q4o_unpack_k16_bf16_plus16(w0[2 * g], w0[2 * g + 1]);     \
                float d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);      \
                d0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, d0);                 \
                acc0 = fma(sc0, d0, acc0);                                                \
                const float sc1 = (float)(((u1 >> (4 * g)) & 0xFu) + 1u);                 \
                const int8 b1 = q4o_unpack_k16_bf16_plus16(w1[2 * g], w1[2 * g + 1]);     \
                float d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);      \
                d1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, d1);                 \
                acc1 = fma(sc1, d1, acc1);                                                \
                const float sc2 = (float)(((u2 >> (4 * g)) & 0xFu) + 1u);                 \
                const int8 b2 = q4o_unpack_k16_bf16_plus16(w2[2 * g], w2[2 * g + 1]);     \
                float d2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);      \
                d2 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b2, d2);                 \
                acc2 = fma(sc2, d2, acc2);                                                \
                const float sc3 = (float)(((u3 >> (4 * g)) & 0xFu) + 1u);                 \
                const int8 b3 = q4o_unpack_k16_bf16_plus16(w3[2 * g], w3[2 * g + 1]);     \
                float d3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b_m24, 0.0f);      \
                d3 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b3, d3);                 \
                acc3 = fma(sc3, d3, acc3);                                                \
            }                                                                             \
            w_off += w_kb_step;                                                           \
            u_off += u_kb_step;                                                           \
            x_off += x_kb_step;                                                           \
        }                                                                                 \
    }                                                                                     \
    slm[ks][wn][0][lane] = acc0;                                                          \
    slm[ks][wn][1][lane] = acc1;                                                          \
    slm[ks][wn][2][lane] = acc2;                                                          \
    slm[ks][wn][3][lane] = acc3;                                                          \
    barrier(CLK_LOCAL_MEM_FENCE);                                                         \
    if (ks == 0 && col < N) {                                                             \
        _Pragma("unroll")                                                                 \
        for (int j = 0; j < 4; ++j) {                                                     \
            float sum = 0.0f;                                                             \
            _Pragma("unroll")                                                             \
            for (int k = 0; k < (KSPLIT); ++k) sum += slm[k][wn][j][lane];                \
            const int c = col + j;                                                        \
            const float dc = D_base[c];                                                   \
            const float bc = (B_base != 0) ? B_base[c] : 0.0f;                            \
            C_base[c] = intel_convert_bfloat16_as_ushort(fma(sum, dc, bc));              \
        }                                                                                 \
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
DEFINE_T6O_X4_M1C2(qwen4_x4_bf16_dpas_m1c2_sk16_n1, 16, 1)
DEFINE_T6O_X4_M1C2(qwen4_x4_bf16_dpas_m1c2_sk4_n2,   4, 4)
DEFINE_T6O_X4_M1C4(qwen4_x4_bf16_dpas_m1c4_sk16_n1, 16, 1)
DEFINE_T6O_X4_M8(qwen4_x4_bf16_dpas_m4_sk16_n1, 16, 1)
DEFINE_T6O_X4_M8(qwen4_x4_bf16_dpas_m4_sk4_n2,   4, 4)
DEFINE_T6O_X4_M8(qwen4_x4_bf16_dpas_m8_sk16_n1, 16, 1)
DEFINE_T6O_X4_M8(qwen4_x4_bf16_dpas_m8_sk4_n2,   4, 4)
DEFINE_T6O_X4_M16(qwen4_x4_bf16_dpas_m16_sk16_n1, 16, 1)
DEFINE_T6O_X4_M16(qwen4_x4_bf16_dpas_m16_sk4_n2,   4, 4)

#endif // XE_TARGET_DG2
