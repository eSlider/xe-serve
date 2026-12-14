// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe-HPG SG8 native DPAS LM-head W8A16 kernels.
// Included only for XE_TARGET_DG2 by:
//   qwen4_i8_tiers.cl    (DG2_LMH_SG8_I8  -> qwen4_i8_lm_head_row_w8a16, M=1..8)
//   qwen4_multislot.cl   (DG2_LMH_SG8_MS  -> qwen4_ms_lm_head_row_w8a16, M=9..32)
// Replaces the SG16 FMA-shim kernels under the same names/ABI. Weight layout is
// unchanged: VNNI [V/16][H/32][8][16] u32, so no weight reload or extra VRAM,
// and the DFlash compact lm_head copy stays compatible. M=1 uses dpas.8x1;
// M>1 uses dpas.8x8 with all rows sharing the same k16 chain (M-invariant).
// On DG2 the ms kernel takes its first argument as the packed BT8/DPAS A buffer
// from qwen4_bf16_pack_sg8 (see dg2_sg8_ops.h); the host packs before launch.

#if defined(XE_TARGET_DG2)

#undef intel_sub_group_bf16_bf16_matrix_mad_k16
#undef intel_sub_group_f16_f16_matrix_mad_k16
#undef intel_sub_group_i8_i8_matrix_mad_k32
#undef intel_sub_group_i8_u8_matrix_mad_k32

#define T6_LMH_SG8 __attribute__((intel_reqd_sub_group_size(8)))

static inline int8 t6_lmh_i8x16_to_bf16(const uint4 w) {
    return as_int8(intel_convert_bfloat1616_as_ushort16(convert_float16(as_char16(w))));
}

#if defined(DG2_LMH_SG8_I8)
// ---------------------------------------------------------------------------
// W8A16 per-row INT8 lm_head, M=1..8, SG8 native DPAS (same ABI as Xe2).
// Grid: (ceil(V/128), 1, 1), Local: (128, 1, 1) = 16 SG8 = 128 cols.
// M=1: scalar dpas.8x1. M=2..8: dpas.8x8, rows past M load zero A.
// Fused per-WG max/argmax: wg_max_val/idx[(row)*num_wg + wgid].
// ---------------------------------------------------------------------------
T6_LMH_SG8 kernel void qwen4_i8_lm_head_row_w8a16(
    global const ushort* restrict X_bf16,
    global const uint*   restrict W_vnni,
    global const float*  restrict W_sc,
    global float*        restrict logits_out,
    global float*        restrict wg_max_val,
    global int*          restrict wg_max_idx,
    const int M,
    const int V,
    const int H
) {
    const int wgid = (int)get_group_id(0);
    const int num_wg = (int)get_num_groups(0);
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nb = wgid * 8 + (sg >> 1);       // 16-column VNNI tile
    const int hlf = sg & 1;                    // 8-column half
    const int col = wgid * 128 + sg * 8 + lane;
    const int kb_tot = H >> 5;
    const bool tile_ok = (nb * 16 < V);
    const float sc = (col < V) ? W_sc[col] : 0.0f;

    local float slm_val[8][16];
    local int   slm_idx[8][16];

    if (M == 1) {
        float acc = 0.0f;
        if (tile_ok) {
            global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
            __attribute__((opencl_unroll_hint(1)))
            for (int kb = 0; kb < kb_tot; ++kb) {
                const long base = (long)kb * 128 + hlf * 8 + lane;
                const uint w0 = wt[base + 0 * 16];
                const uint w1 = wt[base + 1 * 16];
                const uint w2 = wt[base + 2 * 16];
                const uint w3 = wt[base + 3 * 16];
                const uint w4 = wt[base + 4 * 16];
                const uint w5 = wt[base + 5 * 16];
                const uint w6 = wt[base + 6 * 16];
                const uint w7 = wt[base + 7 * 16];
                const int8 b_lo = t6_lmh_i8x16_to_bf16((uint4)(w0, w1, w2, w3));
                const int8 b_hi = t6_lmh_i8x16_to_bf16((uint4)(w4, w5, w6, w7));
                const int k = kb << 5;
                const int a_lo = as_int(*((global const uint*)(X_bf16 + k + 2 * lane)));
                const int a_hi = as_int(*((global const uint*)(X_bf16 + k + 16 + 2 * lane)));
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a_lo, b_lo, acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a_hi, b_hi, acc);
            }
        }
        const float lg = (col < V) ? acc * sc : -1e30f;
        if (col < V) logits_out[col] = lg;
        const float smax = sub_group_reduce_max(lg);
        const int cand = (lg == smax && col < V) ? col : V;
        const int best = sub_group_reduce_min(cand);
        if (lane == 0) { slm_val[0][sg] = smax; slm_idx[0][sg] = best; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0 && lane == 0) {
            float bv = slm_val[0][0];
            int bi = slm_idx[0][0];
            #pragma unroll
            for (int s = 1; s < 16; ++s) {
                const float v = slm_val[0][s];
                const int i = slm_idx[0][s];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            wg_max_val[wgid] = bv;
            wg_max_idx[wgid] = bi;
        }
        return;
    }

    float8 acc = (float8)(0.0f);
    if (tile_ok) {
        global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
        __attribute__((opencl_unroll_hint(1)))
        for (int kb = 0; kb < kb_tot; ++kb) {
            const long base = (long)kb * 128 + hlf * 8 + lane;
            const uint w0 = wt[base + 0 * 16];
            const uint w1 = wt[base + 1 * 16];
            const uint w2 = wt[base + 2 * 16];
            const uint w3 = wt[base + 3 * 16];
            const uint w4 = wt[base + 4 * 16];
            const uint w5 = wt[base + 5 * 16];
            const uint w6 = wt[base + 6 * 16];
            const uint w7 = wt[base + 7 * 16];
            const int8 b_lo = t6_lmh_i8x16_to_bf16((uint4)(w0, w1, w2, w3));
            const int8 b_hi = t6_lmh_i8x16_to_bf16((uint4)(w4, w5, w6, w7));
            int8 a_lo = (int8)(0);
            int8 a_hi = (int8)(0);
            const int k = kb << 5;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < M) {
                    a_lo[m] = as_int(*((global const uint*)(X_bf16 + (long)m * H + k + 2 * lane)));
                    a_hi[m] = as_int(*((global const uint*)(X_bf16 + (long)m * H + k + 16 + 2 * lane)));
                }
            }
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a_lo, b_lo, acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a_hi, b_hi, acc);
        }
    }
    for (int r = 0; r < M; ++r) {
        const float lg = (col < V) ? acc[r] * sc : -1e30f;
        if (col < V) logits_out[(long)r * V + col] = lg;
        const float smax = sub_group_reduce_max(lg);
        const int cand = (lg == smax && col < V) ? col : V;
        const int best = sub_group_reduce_min(cand);
        if (lane == 0) { slm_val[r][sg] = smax; slm_idx[r][sg] = best; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < M) {
        const int r = lid;
        float bv = slm_val[r][0];
        int bi = slm_idx[r][0];
        #pragma unroll
        for (int s = 1; s < 16; ++s) {
            const float v = slm_val[r][s];
            const int i = slm_idx[r][s];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        wg_max_val[(long)r * num_wg + wgid] = bv;
        wg_max_idx[(long)r * num_wg + wgid] = bi;
    }
}
#endif // DG2_LMH_SG8_I8

#if defined(DG2_LMH_SG8_MS)
// ---------------------------------------------------------------------------
// W8A16 per-row INT8 lm_head, M=9..32, SG8 native DPAS (same ABI as Xe2).
// First arg is packed A from qwen4_bf16_pack_sg8 on DG2.
// Grid: (ceil(V/128), ceil(M/32), 1), Local: (128, 1, 1) = 16 SG8.
// MB=4 row groups (32 rows) per y block: weights loaded once per 32 rows.
// ---------------------------------------------------------------------------
T6_LMH_SG8 kernel void qwen4_ms_lm_head_row_w8a16(
    global const ushort* restrict Apack,
    global const uint*   restrict W_vnni,
    global const float*  restrict W_sc,
    global float*        restrict logits_out,
    global float*        restrict wg_max_val,
    global int*          restrict wg_max_idx,
    const int M,
    const int V,
    const int H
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
    const int h16 = H >> 4;
    const bool tile_ok = (nb * 16 < V);
    const float sc = (col < V) ? W_sc[col] : 0.0f;

    local float slm_val[32][16];
    local int   slm_idx[32][16];
    float8 acc[4];
    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) acc[rb] = (float8)(0.0f);

    if (tile_ok) {
        global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
        global const uint* ap = (global const uint*)Apack;
        __attribute__((opencl_unroll_hint(1)))
        for (int kb = 0; kb < kb_tot; ++kb) {
            const long base = (long)kb * 128 + hlf * 8 + lane;
            const uint w0 = wt[base + 0 * 16];
            const uint w1 = wt[base + 1 * 16];
            const uint w2 = wt[base + 2 * 16];
            const uint w3 = wt[base + 3 * 16];
            const uint w4 = wt[base + 4 * 16];
            const uint w5 = wt[base + 5 * 16];
            const uint w6 = wt[base + 6 * 16];
            const uint w7 = wt[base + 7 * 16];
            const int8 b_lo = t6_lmh_i8x16_to_bf16((uint4)(w0, w1, w2, w3));
            const int8 b_hi = t6_lmh_i8x16_to_bf16((uint4)(w4, w5, w6, w7));
            #pragma unroll
            for (int rb = 0; rb < 4; ++rb) {
                const int rbg = (rowbase >> 3) + rb;
                const long tlo = (long)rbg * h16 + 2 * kb;
                const int8 a_lo = as_int8(intel_sub_group_block_read8(ap + tlo * 64));
                const int8 a_hi = as_int8(intel_sub_group_block_read8(ap + (tlo + 1) * 64));
                acc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a_lo, b_lo, acc[rb]);
                acc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a_hi, b_hi, acc[rb]);
            }
        }
    }

    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lr = rb * 8 + r;
            const int row = rowbase + lr;
            const bool ok = (row < M && col < V);
            const float lg = ok ? acc[rb][r] * sc : -1e30f;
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
#endif // DG2_LMH_SG8_MS

#endif // XE_TARGET_DG2
