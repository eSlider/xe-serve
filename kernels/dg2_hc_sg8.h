// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe-HPG SG8 native DPAS Hyper-Connection kernels (W8G32 HC path).
// Included by kernels/qwen4_i8_tiers.cl only when XE_TARGET_DG2 is defined.
//
// The active Qwen4-35B-A3B HC path has H=2048, hc_count=4 (K_down=8192),
// hc_lowrank=256 (K_lr), N_down=256, W_up=[4*H, K_lr] with per-32 INT8
// group scales in BF16. The Xe2 kernels use SG16 short/short8 DPAS overloads,
// which IGC replaces with a broadcast+FMA shim on DG2. These kernels use the
// Xe-HPG SG8 overloads directly:
//   intel_sub_group_bf16_bf16_matrix_mad_k16(int8 A, int8 B, float8 C)
//   -> dpas.8x8 (8|M0), N=8 columns / K=16:
//      A lane l word m = {bf16 A[row m, k=2l], A[row m, k=2l+1]}
//      B lane c word w = {bf16 B[k=2w, col c], B[k=2w+1, col c]}
//      C lane c comp m = row m, col c.
// Same kernel names, arguments and (except up prefill) grid/local as Xe2 so
// host dispatch changes are minimal.
//
// Numeric contract: int8 weights are exact in BF16; group-32 scale is applied
// after the two k16 DPAS steps per K=32 block; M=1 decode uses scalar
// dpas.8x1 (one row, no zero-padded rows 1..7) with the same per-lane K16
// accumulation chain as row 0 of dpas.8x8, so verify rows stay bit-identical
// to M=1. Both M=1 decode kernels double-buffer the next W8 weight block.

#if defined(XE_TARGET_DG2)

#undef intel_sub_group_bf16_bf16_matrix_mad_k16
#undef intel_sub_group_f16_f16_matrix_mad_k16
#undef intel_sub_group_i8_i8_matrix_mad_k32
#undef intel_sub_group_i8_u8_matrix_mad_k32

#define HC_DG2_SG8 __attribute__((intel_reqd_sub_group_size(8)))

inline int8 hc_dg2_load_a_m8_global(global const ushort* restrict X, int M, int K,
                                    int row0, int k0) {
    int8 a = (int8)(0);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int row = row0 + m;
        if (row < M) {
            const uint v = intel_sub_group_block_read(
                (global const uint*)(X + (long)row * K + k0));
            a[m] = as_int(v);
        }
    }
    return a;
}

inline int8 hc_dg2_load_a_m8_local(local const ushort* restrict A, int K_lr,
                                   int row0, int k0, int lane) {
    int8 a;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const local uint* p = (const local uint*)(A + (row0 + m) * K_lr + k0);
        a[m] = (int)p[lane];
    }
    return a;
}

// DG2 SG8 VNNI layout: [N/8, K/32, 8 k-quads, 8 columns] uint32, packed at
// load time on DG2 (i8_pack_vnni_sg8). One SG8 block_read8 reads all 8
// k-quads (32 INT8) of an 8-column tile: lane c, component r = out[r*8+c].
inline uint8 hc_dg2_load_w8_sg8(global const uint* restrict w_nb8, int kb) {
    return intel_sub_group_block_read8(w_nb8 + (long)kb * 64);
}

inline ushort hc_dg2_load_s_g32(global const ushort* restrict s_nb, int kb, int sn) {
    return intel_sub_group_block_read_us(s_nb + kb * 16 + sn * 8);
}

// 128-point FWHT in SG8: 8 lanes x 16 values (index = j*8 + lane), same
// bit-butterfly order 0..6 and 1/sqrt(128) scale as q4t_fwht128_sg16.
inline void hc_dg2_fwht128_sg8(private float v[16], const int lane) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b; v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 4) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float a = v[j + q], b = v[j + q + 2];
            v[j + q] = a + b; v[j + q + 2] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; j += 8) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float a = v[j + q], b = v[j + q + 4];
            v[j + q] = a + b; v[j + q + 4] = a - b;
        }
    }
    const float inv = 0.08838834764831845f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float a = v[q], b = v[q + 8];
        v[q]     = (a + b) * inv;
        v[q + 8] = (a - b) * inv;
    }
}

// =========================================================================
// 9a-SG8. W8G32 Split-K4 HC Down Proj for M = 1..8
//     Grid: (4 * ceil(N/16), 1, 1), Local: (128, 1, 1) = 16 SG8
//     (8 K-splits x 2 N-halves of 8 columns).
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_down_w8g32_dec_sk4(
    global const ushort* restrict X_bf16,
    global const uint*   restrict W_vnni,
    global const ushort* restrict S_g32,
    global const float*  restrict partial_inj,
    global float*        restrict part_buf,
    global float*        restrict inj_out,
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
    const int sg   = (int)get_sub_group_id();        // 0..15
    const int lane = (int)get_sub_group_local_id();  // 0..7
    const int sn   = sg & 1;
    const int sgk  = sg >> 1;                        // 0..7
    local float s_acc_m1[2][8][8] __attribute__((aligned(64)));
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            const long b = (long)m * 16 + lane;
            const float t = partial_inj[b + 0] + partial_inj[b + 4] +
                            partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    const int k32_tot = K >> 5;
    const int kb_s0   = (s * k32_tot) >> 2;
    const int kb_s1   = ((s + 1) * k32_tot) >> 2;
    const int k32_str = kb_s1 - kb_s0;
    const int kb_sg0  = kb_s0 + ((sgk * k32_str) >> 3);
    const int kb_sg1  = kb_s0 + (((sgk + 1) * k32_str) >> 3);
    global const uint*   w_nb8 = W_vnni + (long)(nb * 2 + sn) * k32_tot * 64;
    global const ushort* s_nb  = S_g32  + (long)nb * k32_tot * 16;

    if (M == 1) {
        // Scalar dpas.8x1 M=1 path: lane l holds the BF16 pair {X[2l], X[2l+1]}
        // of row 0 (same K-chain as row 0 of dpas.8x8); lane c holds output col c.
        // Next W8 tile is issued before consuming the current one (2-deep).
        float acc = 0.0f;
        if (kb_sg0 < kb_sg1) {
            uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb_sg0);
            for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
                const int k0 = kb << 5;
                const uint8 wn = hc_dg2_load_w8_sg8(w_nb8, min(kb + 1, kb_sg1 - 1));
                const int a0 = as_int(intel_sub_group_block_read(
                    (global const uint*)(X_bf16 + k0)));
                const int a1 = as_int(intel_sub_group_block_read(
                    (global const uint*)(X_bf16 + k0 + 16)));
                const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
                const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
                const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
                float g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, 0.0f);
                g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
                acc = fma(g, sc, acc);
                wv = wn;
            }
        }
        s_acc_m1[sn][sgk][lane] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & 7) == 0) {
            const int wr_sn = sg >> 3;
            const int col = nb * 16 + wr_sn * 8 + lane;
            if (col < N) {
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) sum += s_acc_m1[wr_sn][i][lane];
                part_buf[(long)s * 8 * N + col] = sum;
            }
        }
        return;
    }

    float8 acc = (float8)(0.0f);
    for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
        const int k0 = kb << 5;
        const int8 a0 = hc_dg2_load_a_m8_global(X_bf16, M, K, 0, k0);
        const int8 a1 = hc_dg2_load_a_m8_global(X_bf16, M, K, 0, k0 + 16);
        const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
        const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
        const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
        const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
        float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
        g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
        acc = fma(g, (float8)(sc), acc);
    }

    local float s_acc[8][2][8][8] __attribute__((aligned(64)));
    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[r][sn][sgk][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int wr_row = sg & 7;
    const int wr_sn  = sg >> 3; // 0..1
    const int col    = nb * 16 + wr_sn * 8 + lane;
    if (wr_row < M && col < N) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += s_acc[wr_row][wr_sn][i][lane];
        part_buf[((long)s * 8 + wr_row) * N + col] = sum;
    }
}

// =========================================================================
// 9b-SG8. W8G32 Split-K4 HC Down Proj for M = 9..16
//     Grid: (4 * ceil(N/16), 1, 1), Local: (128, 1, 1) = 16 SG8.
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_down_w8g32_dec_sk4_m16(
    global const ushort* restrict X_bf16,
    global const uint*   restrict W_vnni,
    global const ushort* restrict S_g32,
    global const float*  restrict partial_inj,
    global float*        restrict part_buf,
    global float*        restrict inj_out,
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
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sn   = sg & 1;
    const int sgk  = sg >> 1;
    if (tp_epoch_bump != 0 && gid == 0 && lid == 0) tp_epoch_bump[0] += 1u;

    if (has_inj && gid == 0 && sg == 0 && lane < 4) {
        for (int m = 0; m < M; ++m) {
            const long b = (long)m * 16 + lane;
            const float t = partial_inj[b + 0] + partial_inj[b + 4] +
                            partial_inj[b + 8] + partial_inj[b + 12];
            inj_out[(long)m * 4 + lane] = 2.0f / (1.0f + exp(-(t * 0.25f)));
        }
    }

    const int k32_tot = K >> 5;
    const int kb_s0   = (s * k32_tot) >> 2;
    const int kb_s1   = ((s + 1) * k32_tot) >> 2;
    const int k32_str = kb_s1 - kb_s0;
    const int kb_sg0  = kb_s0 + ((sgk * k32_str) >> 3);
    const int kb_sg1  = kb_s0 + (((sgk + 1) * k32_str) >> 3);
    global const uint*   w_nb8 = W_vnni + (long)(nb * 2 + sn) * k32_tot * 64;
    global const ushort* s_nb  = S_g32  + (long)nb * k32_tot * 16;

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    for (int kb = kb_sg0; kb < kb_sg1; ++kb) {
        const int k0 = kb << 5;
        const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
        const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
        const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
        const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
        {
            const int8 a0 = hc_dg2_load_a_m8_global(X_bf16, M, K, 0, k0);
            float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
            const int8 a1 = hc_dg2_load_a_m8_global(X_bf16, M, K, 0, k0 + 16);
            g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc0 = fma(g, (float8)(sc), acc0);
        }
        {
            const int8 a0 = hc_dg2_load_a_m8_global(X_bf16, M, K, 8, k0);
            float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
            const int8 a1 = hc_dg2_load_a_m8_global(X_bf16, M, K, 8, k0 + 16);
            g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc1 = fma(g, (float8)(sc), acc1);
        }
    }

    local float s_acc[8][2][8][8] __attribute__((aligned(64)));
    const int wr_row = sg & 7;
    const int wr_sn  = sg >> 3;
    const int col    = nb * 16 + wr_sn * 8 + lane;

    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[r][sn][sgk][lane] = acc0[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (wr_row < M && col < N) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += s_acc[wr_row][wr_sn][i][lane];
        part_buf[((long)s * 16 + wr_row) * N + col] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int r = 0; r < 8; ++r) s_acc[r][sn][sgk][lane] = acc1[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (8 + wr_row < M && col < N) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum += s_acc[wr_row][wr_sn][i][lane];
        part_buf[((long)s * 16 + 8 + wr_row) * N + col] = sum;
    }
}

// =========================================================================
// 9c-SG8. W8G32 Fused Split-K4 Reduce + Fast HC Up + 4-Stream Mix + optional
//     FWHT128 for M = 1.
//     Grid: (H/32, 1, 1), Local: (128, 1, 1) = 16 SG8
//     (4 streams x 4 H-blocks of 8 columns).
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_up_w8g32_dec_fast_sk4_m1(
    global const float*  restrict dn_part,
    global const uint*   restrict W_up_vnni,
    global const ushort* restrict S_up_g32,
    global const ushort* restrict hn,
    global ushort*                mixed_out,
    const int H,
    global const char*   restrict rot_signs,
    global ushort*                rot_out,
    global uint*                  cnt,
    const int K_lr
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int hblk  = sg & 3;      // 0..3, 8 H-columns each
    const int s     = sg >> 2;     // stream 0..3
    const int n_wg  = wg_id * 32;
    const int d     = n_wg + hblk * 8 + lane;
    const int h8    = H >> 3;
    const int h16   = H >> 4;
    const int nb16  = (n_wg >> 4) + (hblk >> 1);
    const int sn    = hblk & 1;
    const int nb16g = s * h16 + nb16;
    const int nb8   = s * h8 + (n_wg >> 3) + hblk;
    const int nkb   = K_lr >> 5;
    const int col_s = s * H + d;
    global const uint*   w_nb8 = W_up_vnni + (long)nb8 * nkb * 64;
    global const ushort* s_nb  = S_up_g32  + (long)nb16g * nkb * 16;

    local ushort A_slm[320] __attribute__((aligned(64)));
    local float  mix_slm[4][4][8] __attribute__((aligned(64))); // [hblk][stream][lane]

    const ushort hv = hn[col_s];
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

    // M=1 scalar dpas.8x1: one row (lane l supplies the K pair, lane c the column),
    // no zero-padded rows 1..7 and no float8 accumulator. The next W8 weight tile is
    // issued before the current tile is converted/consumed (2-deep software pipeline).
    float acc = 0.0f;
    if (nkb > 0) {
        uint8 wv = hc_dg2_load_w8_sg8(w_nb8, 0);
        for (int kb = 0; kb < nkb; ++kb) {
            const uint8 wn = hc_dg2_load_w8_sg8(w_nb8, min(kb + 1, nkb - 1));
            const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            const local uint* ap = (const local uint*)A_slm + kb * 16;
            const int a0 = as_int(ap[lane]);
            const int a1 = as_int(ap[8 + lane]);
            float g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, 0.0f);
            g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc = fma(g, sc, acc);
            wv = wn;
        }
    }

    const float g = 1.0f / (1.0f + exp(-acc));
    mix_slm[hblk][s][lane] = g * q4t_bf16_to_f32(hv);
    barrier(CLK_LOCAL_MEM_FENCE);

    if (s == 0) {
        const float tot = ((mix_slm[hblk][0][lane] + mix_slm[hblk][1][lane]) +
                           mix_slm[hblk][2][lane]) + mix_slm[hblk][3][lane];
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
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int k = base + j * 8 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[k]) * (float)rot_signs[k];
        }
        hc_dg2_fwht128_sg8(v, lane);
        #pragma unroll
        for (int j = 0; j < 16; ++j) rot_out[base + j * 8 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// =========================================================================
// 9d-SG8. W8G32 Fused Split-K4 Reduce + Fast HC Up + 4-Stream Mix + optional
//     FWHT128 for M = 2..8.
//     Grid: (H/32, 1, 1), Local: (128, 1, 1) = 16 SG8.
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_up_w8g32_dec_fast_sk4_m8(
    global const float*  restrict dn_part,
    global const uint*   restrict W_up_vnni,
    global const ushort* restrict S_up_g32,
    global const ushort* restrict hn,
    global ushort*                mixed_out,
    const int M,
    const int H,
    global const char*   restrict rot_signs,
    global ushort*                rot_out,
    global uint*                  cnt,
    const int K_lr
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int hblk  = sg & 3;
    const int s     = sg >> 2;
    const int n_wg  = wg_id * 32;
    const int d     = n_wg + hblk * 8 + lane;
    const int h8    = H >> 3;
    const int h16   = H >> 4;
    const int nb16  = (n_wg >> 4) + (hblk >> 1);
    const int sn    = hblk & 1;
    const int nb16g = s * h16 + nb16;
    const int nb8   = s * h8 + (n_wg >> 3) + hblk;
    const int nkb   = K_lr >> 5;
    global const uint*   w_nb8 = W_up_vnni + (long)nb8 * nkb * 64;
    global const ushort* s_nb  = S_up_g32  + (long)nb16g * nkb * 16;

    local uint  A_pack[20 * 64] __attribute__((aligned(64))); // [h=k/16][lane 0..7][row 0..7]
    local float mix_slm[4][4][8][8] __attribute__((aligned(64))); // [hblk][stream][row][lane]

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
        const int h = k >> 4;
        const int q = (k & 15) >> 1;
        A_pack[h * 64 + q * 8 + r] = (uint)y0 | ((uint)y1 << 16);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 acc = (float8)(0.0f);
    for (int kb = 0; kb < nkb; ++kb) {
        const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
        const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
        const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
        const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
        const int8 a0 = as_int8(vload8(0, (const local uint*)(A_pack + (kb * 2) * 64 + lane * 8)));
        const int8 a1 = as_int8(vload8(0, (const local uint*)(A_pack + (kb * 2 + 1) * 64 + lane * 8)));
        float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
        g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
        acc = fma(g, (float8)(sc), acc);
    }

    float8 mv = (float8)(0.0f);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            const float g = 1.0f / (1.0f + exp(-acc[r]));
            mv[r] = g * q4t_bf16_to_f32(hn[(long)r * (4 * H) + s * H + d]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) mix_slm[hblk][s][r][lane] = mv[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                const float tot = ((mix_slm[hblk][0][r][lane] + mix_slm[hblk][1][r][lane]) +
                                   mix_slm[hblk][2][r][lane]) + mix_slm[hblk][3][r][lane];
                mixed_out[(long)r * H + d] = q4t_f32_to_bf16(tot * 0.25f);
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
    if (sg < M) {
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int k = base + j * 8 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[(long)sg * H + k]) * (float)rot_signs[k];
        }
        hc_dg2_fwht128_sg8(v, lane);
        #pragma unroll
        for (int j = 0; j < 16; ++j) rot_out[(long)sg * H + base + j * 8 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// =========================================================================
// 9e-SG8. W8G32 Fused Split-K4 Reduce + Fast HC Up + 4-Stream Mix + optional
//     FWHT128 for M = 9..16.
//     Grid: (H/32, 1, 1), Local: (128, 1, 1) = 16 SG8.
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_up_w8g32_dec_fast_sk4_m16(
    global const float*  restrict dn_part,
    global const uint*   restrict W_up_vnni,
    global const ushort* restrict S_up_g32,
    global const ushort* restrict hn,
    global ushort*                mixed_out,
    const int M,
    const int H,
    global const char*   restrict rot_signs,
    global ushort*                rot_out,
    global uint*                  cnt,
    const int K_lr
) {
    const int wg_id = (int)get_group_id(0);
    const int lid   = (int)get_local_id(0);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int hblk  = sg & 3;
    const int s     = sg >> 2;
    const int n_wg  = wg_id * 32;
    const int d     = n_wg + hblk * 8 + lane;
    const int h8    = H >> 3;
    const int h16   = H >> 4;
    const int nb16  = (n_wg >> 4) + (hblk >> 1);
    const int sn    = hblk & 1;
    const int nb16g = s * h16 + nb16;
    const int nb8   = s * h8 + (n_wg >> 3) + hblk;
    const int nkb   = K_lr >> 5;
    global const uint*   w_nb8 = W_up_vnni + (long)nb8 * nkb * 64;
    global const ushort* s_nb  = S_up_g32  + (long)nb16g * nkb * 16;

    local uint  A_pack[2][20 * 64] __attribute__((aligned(64)));
    local float mix_slm[4][4][8][8] __attribute__((aligned(64)));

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
        const int rhalf = r >> 3;
        const int rr   = r & 7;
        const int h    = k >> 4;
        const int q    = (k & 15) >> 1;
        A_pack[rhalf][h * 64 + q * 8 + rr] = (uint)y0 | ((uint)y1 << 16);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);
    for (int kb = 0; kb < nkb; ++kb) {
        const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
        const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
        const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
        const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
        {
            const int8 a0 = as_int8(vload8(0, (const local uint*)(A_pack[0] + (kb * 2) * 64 + lane * 8)));
            const int8 a1 = as_int8(vload8(0, (const local uint*)(A_pack[0] + (kb * 2 + 1) * 64 + lane * 8)));
            float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
            g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc0 = fma(g, (float8)(sc), acc0);
        }
        {
            const int8 a0 = as_int8(vload8(0, (const local uint*)(A_pack[1] + (kb * 2) * 64 + lane * 8)));
            const int8 a1 = as_int8(vload8(0, (const local uint*)(A_pack[1] + (kb * 2 + 1) * 64 + lane * 8)));
            float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
            g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc1 = fma(g, (float8)(sc), acc1);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float val = 0.0f;
        if (r < M) {
            const float g = 1.0f / (1.0f + exp(-acc0[r]));
            val = g * q4t_bf16_to_f32(hn[(long)r * (4 * H) + s * H + d]);
        }
        mix_slm[hblk][s][r][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < M) {
                const float tot = ((mix_slm[hblk][0][r][lane] + mix_slm[hblk][1][r][lane]) +
                                   mix_slm[hblk][2][r][lane]) + mix_slm[hblk][3][r][lane];
                mixed_out[(long)r * H + d] = q4t_f32_to_bf16(tot * 0.25f);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float val = 0.0f;
        if (8 + r < M) {
            const float g = 1.0f / (1.0f + exp(-acc1[r]));
            val = g * q4t_bf16_to_f32(hn[(long)(8 + r) * (4 * H) + s * H + d]);
        }
        mix_slm[hblk][s][r][lane] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (s == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (8 + r < M) {
                const float tot = ((mix_slm[hblk][0][r][lane] + mix_slm[hblk][1][r][lane]) +
                                   mix_slm[hblk][2][r][lane]) + mix_slm[hblk][3][r][lane];
                mixed_out[(long)(8 + r) * H + d] = q4t_f32_to_bf16(tot * 0.25f);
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
    if (sg < M) {
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int k = base + j * 8 + lane;
            v[j] = q4t_bf16_to_f32(mixed_out[(long)sg * H + k]) * (float)rot_signs[k];
        }
        hc_dg2_fwht128_sg8(v, lane);
        #pragma unroll
        for (int j = 0; j < 16; ++j) rot_out[(long)sg * H + base + j * 8 + lane] = q4t_f32_to_bf16(v[j]);
    }
}

// =========================================================================
// 9f-SG8. W8G32 Prefill HC Down Proj + SiLU (8M x 16N, split-K=8)
//     Grid: (ceil(N/16), ceil(M/8), 1), Local: (128, 1, 1) = 16 SG8
//     (8 K-splits x 2 N-halves), SLM 36 KiB (32 KiB A tile + 4 KiB reduce).
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_down_w8g32_pre_s16(
    global const ushort* restrict X_bf16,
    global const uint*   restrict W_vnni,
    global const ushort* restrict S_g32,
    global const float*  restrict partial_inj,
    global ushort*       restrict Y_lr,
    global float*        restrict inj_out,
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int nb   = (int)get_group_id(0);
    const int m0   = (int)get_group_id(1) * 8;
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();        // 0..15
    const int lane = (int)get_sub_group_local_id();  // 0..7
    const int sk   = sg >> 1;                        // 0..7
    const int sn   = sg & 1;                         // 0..1

    if (has_inj && nb == 0 && lid < 8) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long b = (long)gm * 16 + r;
                const float t = partial_inj[b + 0] + partial_inj[b + 4] +
                                partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }
    if (nb * 16 >= N) return;

    const int k32_tot = K >> 5;
    const int col     = nb * 16 + sn * 8 + lane;
    global const uint*   w_nb8 = W_vnni + (long)(nb * 2 + sn) * k32_tot * 64;
    global const ushort* s_nb  = S_g32  + (long)nb * k32_tot * 16;

    // Stage the 8-row A tile in SLM, 256 BF16 elements per each of 8 K streams
    // and chunk (8 streams x 8 rows x 256 BF16 = 32 KiB). All 128 threads
    // cooperatively load uint4 vectors once per chunk.
    const int H = K >> 2;                        // HC down K = 4 * H
    const int stream_elems = H >> 1;             // K/8
    local ushort A_slm[8][8][256] __attribute__((aligned(64)));
    local uint4* A_v = (local uint4*)&A_slm[0][0][0];
    const int kb_sk = k32_tot >> 3;
    const int kb_sk_off = sk * kb_sk;
    float8 acc = (float8)(0.0f);
    for (int cbase = 0; cbase < stream_elems; cbase += 256) {
        const int chunk_vecs = min(32, (stream_elems - cbase) >> 3);
        const int total_vec = 8 * 8 * chunk_vecs;
        for (int idx = lid; idx < total_vec; idx += 128) {
            const int vec = idx % chunk_vecs;
            const int t   = idx / chunk_vecs;
            const int row = t & 7;
            const int ksk = t >> 3;
            const int gm  = m0 + row;
            uint4 v = (uint4)(0u);
            if (gm < M) {
                v = ((const global uint4*)(X_bf16 + (long)gm * K + ksk * stream_elems + cbase))[vec];
            }
            A_v[(ksk * 8 + row) * 32 + vec] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int jmax = min(8, (stream_elems - cbase) >> 5);
        for (int j = 0; j < jmax; ++j) {
            const int kb = kb_sk_off + (cbase >> 5) + j;
            const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
            const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            int8 a0 = (int8)(0);
            int8 a1 = (int8)(0);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const local uint* prow = (const local uint*)&A_slm[sk][m][0];
                a0[m] = (int)prow[j * 16 + lane];
                a1[m] = (int)prow[j * 16 + 8 + lane];
            }
            float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
            g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc = fma(g, (float8)(sc), acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    local float red[8][2][8][8] __attribute__((aligned(64)));
    #pragma unroll
    for (int r = 0; r < 8; ++r) red[sk][sn][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sk == 0) {
        float8 x;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sm = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) sm += red[k][sn][r][lane];
            x[r] = sm * 0.25f;
        }
        float y[8];
        vstore8(x / (1.0f + native_exp(-x)), 0, y);
        if (col < N) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r;
                if (gm < M) Y_lr[(long)gm * N + col] = q4t_f32_to_bf16(y[r]);
            }
        }
    }
}

// =========================================================================
// 9g-SG8M. W8G32 Prefill HC Down Proj + SiLU with M/N reuse (T14).
//     WG: 32 rows x 32 N columns, 16 SG8 = 8 K-splits x 2 N-halves.
//     Each SG holds G=4 row blocks (32 rows) x HN=2 N blocks (16 cols) =
//     8 float8 accumulators; each W8 packed load is reused across 4 row
//     blocks and the SLM A tile is shared across both N-halves and both N
//     blocks.  Grid: (ceil(N/32), ceil(M/32), 1), Local: (128,1,1).
//     Requires N % 32 == 0, K % 512 == 0.  K-split ranges and the final
//     ascending sk=0..7 reduction order match qwen4_hc_down_w8g32_pre_s16,
//     so the result is bit-identical (and M-invariant row-wise).
//     SLM: 32 KiB (A tile [8 sk][32 rows][64 bf16] reused as reduce buffer).
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_down_w8g32_pre_m32n32(
    global const ushort* restrict X_bf16,
    global const uint*   restrict W_vnni,
    global const ushort* restrict S_g32,
    global const float*  restrict partial_inj,
    global ushort*       restrict Y_lr,
    global float*        restrict inj_out,
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int nbg  = (int)get_group_id(0);
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sk   = sg >> 1;
    const int sn   = sg & 1;

    if (has_inj && nbg == 0 && lid < 32) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long b = (long)gm * 16 + r;
                const float t = partial_inj[b + 0] + partial_inj[b + 4] +
                                partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int k32_tot = K >> 5;
    const int kb_sk   = k32_tot >> 3;
    const int kb_off  = sk * kb_sk;
    const int stream_elems = K >> 3;   // K/8 = H/2
    const int nb0     = nbg * 2;

    global const uint* w_nb8_0 = W_vnni + (long)(nb0 * 2 + sn) * k32_tot * 64;
    global const uint* w_nb8_1 = W_vnni + (long)((nb0 + 1) * 2 + sn) * k32_tot * 64;
    global const ushort* s_nb_0 = S_g32 + (long)nb0 * k32_tot * 16;
    global const ushort* s_nb_1 = S_g32 + (long)(nb0 + 1) * k32_tot * 16;

    // Packed DPAS A layout [sk 8][rowblock 4][k16-in-chunk 4][m 8][pair-lane 8]
    // = 8192 uint = 32 KiB, reused as the reduction buffer after compute.
    local uint slm_buf[8192] __attribute__((aligned(64)));
    local uint4* A_v = (local uint4*)slm_buf;

    float8 acc[4][2];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        acc[g][0] = (float8)(0.0f);
        acc[g][1] = (float8)(0.0f);
    }

    for (int cbase = 0; cbase < stream_elems; cbase += 64) {
        // Stage 8 K-split streams x 32 rows x 64 bf16 (32 KiB) directly in
        // DPAS A-operand blocks so block_read8 loads each 8x16 operand at once.
        for (int v = lid; v < 2048; v += 128) {
            const int hlf = v & 1;
            const int k16  = (v >> 1) & 3;
            const int m    = (v >> 3) & 7;
            const int g    = (v >> 6) & 3;
            const int ksk  = v >> 8;
            const int gm   = m0 + g * 8 + m;
            uint4 val = (uint4)(0u);
            if (gm < M) {
                val = *((const global uint4*)(X_bf16 + (long)gm * K +
                        ksk * stream_elems + cbase + k16 * 16 + hlf * 8));
            }
            const int block = ((ksk * 4 + g) * 4 + k16);
            A_v[block * 16 + m * 2 + hlf] = val;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int jmax = min(2, (stream_elems - cbase) >> 5);
        for (int j = 0; j < jmax; ++j) {
            const int kb = kb_off + (cbase >> 5) + j;
            const int k16a = j * 2;
            const int k16b = k16a + 1;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                global const uint*   w_nb8 = (h == 0) ? w_nb8_0 : w_nb8_1;
                global const ushort* s_nb  = (h == 0) ? s_nb_0 : s_nb_1;
                const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
                const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
                const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
                const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int ba = ((sk * 4 + g) * 4 + k16a) * 64;
                    const int bb = ((sk * 4 + g) * 4 + k16b) * 64;
                    const int8 a0 = as_int8(intel_sub_group_block_read8(
                        (local const uint*)(slm_buf + ba)));
                    const int8 a1 = as_int8(intel_sub_group_block_read8(
                        (local const uint*)(slm_buf + bb)));
                    float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(
                        a0, b0, (float8)(0.0f));
                    t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                    acc[g][h] = fma(t, (float8)(sc), acc[g][h]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store partials into the same 32 KiB buffer: [sk 8][n8_in_wg 4][row 32][lane 8].
    local float* red = (local float*)slm_buf;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int q = 2 * h + sn;
            const long base = (((long)(sk * 4 + q) * 32 + g * 8) * 8) + lane;
            #pragma unroll
            for (int r = 0; r < 8; ++r) red[base + r * 8] = acc[g][h][r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int g_out = sg >> 2;
    const int q_out = sg & 3;
    const int col   = nbg * 32 + q_out * 8 + lane;
    if (col < N) {
        const long row_base = (long)m0 + g_out * 8;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gm = (int)row_base + r;
            if (gm < M) {
                float sm = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sm += red[(((long)(k * 4 + q_out) * 32 + g_out * 8 + r) * 8) + lane];
                }
                const float x = sm * 0.25f;
                const float y = x / (1.0f + native_exp(-x));
                Y_lr[(long)gm * N + col] = q4t_f32_to_bf16(y);
            }
        }
    }
}

// =========================================================================
// 9h-SG8D2. W8G32 Prefill HC Down Proj, Local=256 / 128-GRF variant of
// m32n32: 32 SG8 = 8 K-splits x 4 N-blocks (8 cols each, acc[4] float8).
// Same WG tile (32x32), same A staging and K order/reduction; 2x active
// threads at equal registers/WG, compiled in the 128-GRF module.
// Grid: (ceil(N/32), ceil(M/32), 1), Local: (256,1,1).
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_down_w8g32_pre_m32n32_v2(
    global const ushort* restrict X_bf16,
    global const uint*   restrict W_vnni,
    global const ushort* restrict S_g32,
    global const float*  restrict partial_inj,
    global ushort*       restrict Y_lr,
    global float*        restrict inj_out,
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int nbg  = (int)get_group_id(0);
    const int m0   = (int)get_group_id(1) * 32;
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sk   = sg >> 2;
    const int nb   = sg & 3;

    if (has_inj && nbg == 0 && lid < 32) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long b = (long)gm * 16 + r;
                const float t = partial_inj[b + 0] + partial_inj[b + 4] +
                                partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }

    const int k32_tot = K >> 5;
    const int kb_sk   = k32_tot >> 3;
    const int kb_off  = sk * kb_sk;
    const int stream_elems = K >> 3;
    const int nb8 = nbg * 4 + nb;
    const int sc_chunk = nbg * 2 + (nb >> 1);
    const int sc_side  = nb & 1;

    global const uint* w_nb8 = W_vnni + (long)nb8 * k32_tot * 64;
    global const ushort* s_nb = S_g32 + (long)sc_chunk * k32_tot * 16;

    local uint slm_buf[8192] __attribute__((aligned(64)));
    local uint4* A_v = (local uint4*)slm_buf;

    float8 acc[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = (float8)(0.0f);

    for (int cbase = 0; cbase < stream_elems; cbase += 64) {
        for (int v = lid; v < 2048; v += 256) {
            const int hlf = v & 1;
            const int k16  = (v >> 1) & 3;
            const int m    = (v >> 3) & 7;
            const int g    = (v >> 6) & 3;
            const int ksk  = v >> 8;
            const int gm   = m0 + g * 8 + m;
            uint4 val = (uint4)(0u);
            if (gm < M) {
                val = *((const global uint4*)(X_bf16 + (long)gm * K +
                        ksk * stream_elems + cbase + k16 * 16 + hlf * 8));
            }
            const int block = ((ksk * 4 + g) * 4 + k16);
            A_v[block * 16 + m * 2 + hlf] = val;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int jmax = min(2, (stream_elems - cbase) >> 5);
        for (int j = 0; j < jmax; ++j) {
            const int kb = kb_off + (cbase >> 5) + j;
            const int k16a = j * 2;
            const int k16b = k16a + 1;
            const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
            const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sc_side));
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int ba = ((sk * 4 + g) * 4 + k16a) * 64;
                const int bb = ((sk * 4 + g) * 4 + k16b) * 64;
                const int8 a0 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(slm_buf + ba)));
                const int8 a1 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(slm_buf + bb)));
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    a0, b0, (float8)(0.0f));
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                acc[g] = fma(t, (float8)(sc), acc[g]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    local float* red = (local float*)slm_buf;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const long base = (((long)(sk * 4 + nb) * 32 + g * 8) * 8) + lane;
        #pragma unroll
        for (int r = 0; r < 8; ++r) red[base + r * 8] = acc[g][r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int idx = lid; idx < 1024; idx += 256) {
        const int colb = idx & 7;
        const int row  = (idx >> 3) & 31;
        const int nbo  = idx >> 8;
        const int gm   = m0 + row;
        const int col  = nbg * 32 + nbo * 8 + colb;
        if (gm < M && col < N) {
            float sm = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                sm += red[(((long)(k * 4 + nbo) * 32 + row) * 8) + colb];
            const float x = sm * 0.25f;
            const float y = x / (1.0f + native_exp(-x));
            Y_lr[(long)gm * N + col] = q4t_f32_to_bf16(y);
        }
    }
}

// =========================================================================
// 9h-SG8. W8G32 Prefill HC Up Proj + Sigmoid 4-Stream Mix
//     WG tile: 32 rows x 32 H columns x 4 streams.
//     Grid: (ceil(H/32), ceil(M/32), 1), Local: (128, 1, 1) = 16 SG8
//     (4 streams x 4 H-blocks of 8 columns), SLM 36 KiB (32*320 BF16 A
//     + 16 KiB sigmoid exchange), K_lr <= 320.
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_up_w8g32_pre_v3(
    global const ushort* restrict Y_lr,
    global const uint*   restrict W_up_vnni,
    global const ushort* restrict S_up_g32,
    global const ushort* restrict hn,
    global ushort*       restrict mixed_out,
    const int M,
    const int H,
    const int K_lr
) {
    const int n_wg   = (int)get_group_id(0) * 32;
    const int m0     = (int)get_group_id(1) * 32;
    const int lid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int s      = sg >> 2;
    const int hblk   = sg & 3;
    const int d      = n_wg + hblk * 8 + lane;
    const int h8     = H >> 3;
    const int h16    = H >> 4;
    const int nb16   = (n_wg >> 4) + (hblk >> 1);
    const int sn     = hblk & 1;
    const int nb16g  = s * h16 + nb16;
    const int nb8    = s * h8 + (n_wg >> 3) + hblk;

    local uint  A_blk[4 * 20 * 64] __attribute__((aligned(64))); // <=20 KiB packed DPAS A
    local float sig_slm[4][4][4][64] __attribute__((aligned(64)));

    const int nk16 = K_lr >> 4;
    const int total_v = 4 * nk16 * 16; // rowblocks 4 * k16 blocks * m8 * half2
    for (int v = lid; v < total_v; v += 128) {
        const int hlf  = v & 1;
        const int t    = v >> 1;
        const int k16  = t % nk16;
        const int rem  = t / nk16;
        const int m    = rem & 7;
        const int g    = rem >> 3;
        const int gm   = m0 + g * 8 + m;
        uint4 val = (uint4)(0u);
        if (gm < M) {
            val = *((const global uint4*)(Y_lr + (long)gm * K_lr +
                                          k16 * 16 + hlf * 8));
        }
        const int block = g * nk16 + k16;
        ((local uint4*)A_blk)[block * 16 + m * 2 + hlf] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const bool live = (s * h16 + nb16 < 4 * h16) && (d < H);
    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);
    float8 c2 = (float8)(0.0f);
    float8 c3 = (float8)(0.0f);
    if (live) {
        const int nkb = K_lr >> 5;
        global const uint*   w_nb8 = W_up_vnni + (long)nb8 * nkb * 64;
        global const ushort* s_nb  = S_up_g32  + (long)nb16g * nkb * 16;
        for (int kb = 0; kb < nkb; ++kb) {
            const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
            const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            const int k0 = kb << 5;
            const int k16b = kb * 2;
            const int bbase = k16b * 64;
            {
                const int8 a0 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + (0 * nk16) * 64 + bbase)));
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + (0 * nk16) * 64 + bbase + 64)));
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c0 = fma(t, (float8)(sc), c0);
            }
            {
                const int8 a0 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + (1 * nk16) * 64 + bbase)));
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + (1 * nk16) * 64 + bbase + 64)));
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c1 = fma(t, (float8)(sc), c1);
            }
            {
                const int8 a0 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + (2 * nk16) * 64 + bbase)));
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + (2 * nk16) * 64 + bbase + 64)));
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c2 = fma(t, (float8)(sc), c2);
            }
            {
                const int8 a0 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + (3 * nk16) * 64 + bbase)));
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + (3 * nk16) * 64 + bbase + 64)));
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c3 = fma(t, (float8)(sc), c3);
            }
        }
        const float8 g0 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c0));
        const float8 g1 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c1));
        const float8 g2 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c2));
        const float8 g3 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c3));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            sig_slm[s][hblk][0][r * 8 + lane] = g0[r];
            sig_slm[s][hblk][1][r * 8 + lane] = g1[r];
            sig_slm[s][hblk][2][r * 8 + lane] = g2[r];
            sig_slm[s][hblk][3][r * 8 + lane] = g3[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (d < H) {
        const int rg = s;
        const int row_base = m0 + rg * 8;
        if (row_base < M) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = row_base + r;
                if (gm < M) {
                    const int idx = r * 8 + lane;
                    const float g0 = sig_slm[0][hblk][rg][idx];
                    const float g1 = sig_slm[1][hblk][rg][idx];
                    const float g2 = sig_slm[2][hblk][rg][idx];
                    const float g3 = sig_slm[3][hblk][rg][idx];
                    const ushort h0 = hn[(long)gm * (4 * H) + 0 * H + d];
                    const ushort h1 = hn[(long)gm * (4 * H) + 1 * H + d];
                    const ushort h2 = hn[(long)gm * (4 * H) + 2 * H + d];
                    const ushort h3 = hn[(long)gm * (4 * H) + 3 * H + d];
                    float a = 0.0f;
                    a = fma(g0, q4t_bf16_to_f32(h0), a);
                    a = fma(g1, q4t_bf16_to_f32(h1), a);
                    a = fma(g2, q4t_bf16_to_f32(h2), a);
                    a = fma(g3, q4t_bf16_to_f32(h3), a);
                    mixed_out[(long)gm * H + d] = q4t_f32_to_bf16(a * 0.25f);
                }
            }
        }
    }
}


// =========================================================================
// 9h-SG8M16. W8G32 Prefill HC Up Proj + Sigmoid 4-Stream Mix, 16-row tile.
// Same 16 SG8 (4 streams x 4 H-blocks of 8 cols) and K order as v3, but each
// SG owns 2 M=8 blocks (16 rows) and SLM is 18 KiB vs 36 KiB, doubling grid
// and raising residency on DG2.  Same bit-exact output as v3.
// Grid: (ceil(H/32), ceil(M/16), 1), Local: (128,1,1).
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_up_w8g32_pre_v3_m16(
    global const ushort* restrict Y_lr,
    global const uint*   restrict W_up_vnni,
    global const ushort* restrict S_up_g32,
    global const ushort* restrict hn,
    global ushort*       restrict mixed_out,
    const int M,
    const int H,
    const int K_lr
) {
    const int n_wg   = (int)get_group_id(0) * 32;
    const int m0     = (int)get_group_id(1) * 16;
    const int lid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int s      = sg >> 2;
    const int hblk   = sg & 3;
    const int d      = n_wg + hblk * 8 + lane;
    const int h8     = H >> 3;
    const int h16    = H >> 4;
    const int nb16   = (n_wg >> 4) + (hblk >> 1);
    const int sn     = hblk & 1;
    const int nb16g  = s * h16 + nb16;
    const int nb8    = s * h8 + (n_wg >> 3) + hblk;

    local uint  A_blk[2 * 20 * 64] __attribute__((aligned(64))); // <=10 KiB
    local float sig_slm[4][4][2][64] __attribute__((aligned(64)));

    const int nk16 = K_lr >> 4;
    const int total_v = 2 * nk16 * 16;
    for (int v = lid; v < total_v; v += 128) {
        const int hlf  = v & 1;
        const int t    = v >> 1;
        const int k16  = t % nk16;
        const int rem  = t / nk16;
        const int m    = rem & 7;
        const int g    = rem >> 3;
        const int gm   = m0 + g * 8 + m;
        uint4 val = (uint4)(0u);
        if (gm < M) {
            val = *((const global uint4*)(Y_lr + (long)gm * K_lr +
                                          k16 * 16 + hlf * 8));
        }
        const int block = g * nk16 + k16;
        ((local uint4*)A_blk)[block * 16 + m * 2 + hlf] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const bool live = (s * h16 + nb16 < 4 * h16) && (d < H);
    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);
    if (live) {
        const int nkb = K_lr >> 5;
        global const uint*   w_nb8 = W_up_vnni + (long)nb8 * nkb * 64;
        global const ushort* s_nb  = S_up_g32  + (long)nb16g * nkb * 16;
        for (int kb = 0; kb < nkb; ++kb) {
            const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
            const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            const int bbase = (kb * 2) * 64;
            {
                const int8 a0 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + bbase)));
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + bbase + 64)));
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c0 = fma(t, (float8)(sc), c0);
            }
            {
                const int8 a0 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + 1 * nk16 * 64 + bbase)));
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = as_int8(intel_sub_group_block_read8(
                    (local const uint*)(A_blk + 1 * nk16 * 64 + bbase + 64)));
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c1 = fma(t, (float8)(sc), c1);
            }
        }
        const float8 g0 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c0));
        const float8 g1 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c1));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            sig_slm[s][hblk][0][r * 8 + lane] = g0[r];
            sig_slm[s][hblk][1][r * 8 + lane] = g1[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (d < H && s < 2) {
        const int rg = s;
        const int row_base = m0 + rg * 8;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gm = row_base + r;
            if (gm < M) {
                const int idx = r * 8 + lane;
                const float g0 = sig_slm[0][hblk][rg][idx];
                const float g1 = sig_slm[1][hblk][rg][idx];
                const float g2 = sig_slm[2][hblk][rg][idx];
                const float g3 = sig_slm[3][hblk][rg][idx];
                const ushort h0 = hn[(long)gm * (4 * H) + 0 * H + d];
                const ushort h1 = hn[(long)gm * (4 * H) + 1 * H + d];
                const ushort h2 = hn[(long)gm * (4 * H) + 2 * H + d];
                const ushort h3 = hn[(long)gm * (4 * H) + 3 * H + d];
                float a = 0.0f;
                a = fma(g0, q4t_bf16_to_f32(h0), a);
                a = fma(g1, q4t_bf16_to_f32(h1), a);
                a = fma(g2, q4t_bf16_to_f32(h2), a);
                a = fma(g3, q4t_bf16_to_f32(h3), a);
                mixed_out[(long)gm * H + d] = q4t_f32_to_bf16(a * 0.25f);
            }
        }
    }
}

// =========================================================================
// 9h-SG8M. W8G32 Prefill HC Up Proj + Sigmoid 4-Stream Mix with M=64 reuse
//     (T14).  Same 4 streams x 4 H-blocks (32 H cols) per 128-thread WG as
//     qwen4_hc_up_w8g32_pre_v3, but 8 M=8 blocks (64 rows) per weight load.
//     Grid: (ceil(H/32), ceil(M/64), 1), Local: (128,1,1).  SLM 40 KiB
//     (A tile [64][<=320] BF16 overlaid with sigmoid exchange after compute).
//     Bit-identical per output: same K ascending DPAS/FMA order and epilogue.
// =========================================================================
HC_DG2_SG8 kernel void qwen4_hc_up_w8g32_pre_v3_m64(
    global const ushort* restrict Y_lr,
    global const uint*   restrict W_up_vnni,
    global const ushort* restrict S_up_g32,
    global const ushort* restrict hn,
    global ushort*       restrict mixed_out,
    const int M,
    const int H,
    const int K_lr
) {
    const int n_wg   = (int)get_group_id(0) * 32;
    const int m0     = (int)get_group_id(1) * 64;
    const int lid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int s      = sg >> 2;
    const int hblk   = sg & 3;
    const int d      = n_wg + hblk * 8 + lane;
    const int h8     = H >> 3;
    const int h16    = H >> 4;
    const int nb16   = (n_wg >> 4) + (hblk >> 1);
    const int sn     = hblk & 1;
    const int nb16g  = s * h16 + nb16;
    const int nb8    = s * h8 + (n_wg >> 3) + hblk;

    local uint slm_buf[10240] __attribute__((aligned(64))); // 40 KiB
    local ushort* A_slm = (local ushort*)slm_buf;
    local float*  sig_slm = (local float*)slm_buf; // [4][4][8][64]

    const int n_vec = K_lr >> 3;
    const int total_vec = 64 * n_vec;
    for (int idx = lid; idx < total_vec; idx += 128) {
        const int r = idx / n_vec;
        const int v = idx - r * n_vec;
        const int gm = m0 + r;
        uint4 val = (uint4)(0u);
        if (gm < M) val = ((global const uint4*)(Y_lr + (long)gm * K_lr))[v];
        ((local uint4*)A_slm)[idx] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const bool live = (s * h16 + nb16 < 4 * h16) && (d < H);
    float8 c[8];
    if (live) {
        #pragma unroll
        for (int b = 0; b < 8; ++b) c[b] = (float8)(0.0f);
        const int nkb = K_lr >> 5;
        global const uint*   w_nb8 = W_up_vnni + (long)nb8 * nkb * 64;
        global const ushort* s_nb  = S_up_g32  + (long)nb16g * nkb * 16;
        for (int kb = 0; kb < nkb; ++kb) {
            const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
            const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            const int k0 = kb << 5;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int8 a0 = hc_dg2_load_a_m8_local(A_slm, K_lr, b * 8, k0, lane);
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = hc_dg2_load_a_m8_local(A_slm, K_lr, b * 8, k0 + 16, lane);
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c[b] = fma(t, (float8)(sc), c[b]);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (live) {
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float8 g = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c[b]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                sig_slm[((s * 4 + hblk) * 8 + b) * 64 + r * 8 + lane] = g[r];
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (d < H) {
        #pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            const int rg = s + rb * 4;
            const int row_base = m0 + rg * 8;
            if (row_base < M) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gm = row_base + r;
                    if (gm < M) {
                        const int idx = r * 8 + lane;
                        const long sb0 = ((0 * 4 + hblk) * 8 + rg) * 64 + idx;
                        const long sb1 = ((1 * 4 + hblk) * 8 + rg) * 64 + idx;
                        const long sb2 = ((2 * 4 + hblk) * 8 + rg) * 64 + idx;
                        const long sb3 = ((3 * 4 + hblk) * 8 + rg) * 64 + idx;
                        const float g0 = sig_slm[sb0];
                        const float g1 = sig_slm[sb1];
                        const float g2 = sig_slm[sb2];
                        const float g3 = sig_slm[sb3];
                        const ushort h0 = hn[(long)gm * (4 * H) + 0 * H + d];
                        const ushort h1 = hn[(long)gm * (4 * H) + 1 * H + d];
                        const ushort h2 = hn[(long)gm * (4 * H) + 2 * H + d];
                        const ushort h3 = hn[(long)gm * (4 * H) + 3 * H + d];
                        float a = 0.0f;
                        a = fma(g0, q4t_bf16_to_f32(h0), a);
                        a = fma(g1, q4t_bf16_to_f32(h1), a);
                        a = fma(g2, q4t_bf16_to_f32(h2), a);
                        a = fma(g3, q4t_bf16_to_f32(h3), a);
                        mixed_out[(long)gm * H + d] = q4t_f32_to_bf16(a * 0.25f);
                    }
                }
            }
        }
    }
}

// =========================================================================
// T13 B70_HC_TRAFFIC analogue: prefill HC without writing the BF16 normed Xn
// plane.  qwen4_hc_comb_norm_inj_inv_bf16 performs the same combine/norm/inject
// math as qwen4_hc_comb_norm_inj_bf16 but stores only inv_rms[M,4] (FP32) in
// place of hc_normed[M,4H] BF16.  The down and up prefill kernels recompute
// Xn = bf16((residual * inv) * (1 + norm_w)) from the untouched combined
// residual (hc_state) with the exact combine operand order, so every bit of
// the down/up math matches the baseline (no FP16-plane rounding trade).
// Opt-in on host via XE_HC_TRAFFIC=1 (g32 HC prefill, H=2048, M>8).
// =========================================================================
inline void hc_dg2_unpack8(const uint4 u, float* v) {
    v[0] = as_float((u.x & 0xFFFFu) << 16); v[1] = as_float(u.x & 0xFFFF0000u);
    v[2] = as_float((u.y & 0xFFFFu) << 16); v[3] = as_float(u.y & 0xFFFF0000u);
    v[4] = as_float((u.z & 0xFFFFu) << 16); v[5] = as_float(u.z & 0xFFFF0000u);
    v[6] = as_float((u.w & 0xFFFFu) << 16); v[7] = as_float(u.w & 0xFFFF0000u);
}

inline uint4 hc_dg2_xn_pack8(const uint4 rv, const uint4 nwv, const float inv) {
    float x[8], w[8], y[8];
    hc_dg2_unpack8(rv, x);
    hc_dg2_unpack8(nwv, w);
    #pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = (x[j] * inv) * (1.0f + w[j]);
    return (uint4)(
        (uint)q4t_f32_to_bf16(y[0]) | ((uint)q4t_f32_to_bf16(y[1]) << 16),
        (uint)q4t_f32_to_bf16(y[2]) | ((uint)q4t_f32_to_bf16(y[3]) << 16),
        (uint)q4t_f32_to_bf16(y[4]) | ((uint)q4t_f32_to_bf16(y[5]) << 16),
        (uint)q4t_f32_to_bf16(y[6]) | ((uint)q4t_f32_to_bf16(y[7]) << 16));
}

__attribute__((always_inline))
inline void hc_dg2_comb_inj_slots_inv(
    global ushort* hr, global const ushort* pb, global const ushort* wr, global const ushort* wj,
    global float* inv, global float* part, global const float* pinj,
    local float* sg_sq, local float* sg_inj,
    const int NT, const int H, const int has_prev, const int has_inj, const float eps
) {
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int nblk = (int)get_local_size(0) >> 4;
    const int hs_stride = H >> 1;
    const int pb_stride = H >> 3;

    uint4 hv[4], pv[4], iv[4];
    float inj_s[4];
    const uint4 wv = ((global const uint4*)wr)[lid];
    if (has_inj) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) iv[k] = ((global const uint4*)(wj + (long)k * (4L * H)))[lid];
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        hv[t] = ((global const uint4*)hr)[(long)t * hs_stride + lid];
        if (has_prev) {
            pv[t] = ((global const uint4*)pb)[(long)t * pb_stride + lid];
            inj_s[t] = pinj[t * 4];
        }
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float x[8];
        hc_dg2_unpack8(hv[t], x);
        if (has_prev) {
            float p[8];
            hc_dg2_unpack8(pv[t], p);
            #pragma unroll
            for (int j = 0; j < 8; ++j) x[j] = fma(p[j], inj_s[t], x[j]);
            hv[t] = (uint4)(
                (uint)q4t_f32_to_bf16(x[0]) | ((uint)q4t_f32_to_bf16(x[1]) << 16),
                (uint)q4t_f32_to_bf16(x[2]) | ((uint)q4t_f32_to_bf16(x[3]) << 16),
                (uint)q4t_f32_to_bf16(x[4]) | ((uint)q4t_f32_to_bf16(x[5]) << 16),
                (uint)q4t_f32_to_bf16(x[6]) | ((uint)q4t_f32_to_bf16(x[7]) << 16));
            ((global uint4*)hr)[(long)t * hs_stride + lid] = hv[t];
            hc_dg2_unpack8(hv[t], x);
        }
        float sum_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum_sq = fma(x[j], x[j], sum_sq);
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sq[t * 32 + sg] = sum_sq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (sg == t) {
            float s = sub_group_reduce_add((lane < nblk) ? sg_sq[t * 32 + lane] : 0.0f);
            if (nblk > 16) s += sub_group_reduce_add((16 + lane < nblk) ? sg_sq[t * 32 + 16 + lane] : 0.0f);
            if (lane == 0) sg_sq[t * 32] = rsqrt(s / (float)H + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float w[8];
    hc_dg2_unpack8(wv, w);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float inv_r = sg_sq[t * 32];
        if (lid == 0) inv[(long)t * 4] = inv_r;
        float x[8], nv[8];
        hc_dg2_unpack8(hv[t], x);
        #pragma unroll
        for (int j = 0; j < 8; ++j) nv[j] = x[j] * inv_r * (1.0f + w[j]);
        if (has_inj) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float q[8];
                hc_dg2_unpack8(iv[k], q);
                float a = fma(nv[0], q[0], 0.0f);
                #pragma unroll
                for (int j = 1; j < 8; ++j) a = fma(nv[j], q[j], a);
                a = sub_group_reduce_add(a);
                if (lane == 0) sg_inj[(t * 4 + k) * 32 + sg] = a;
            }
        }
    }
    if (has_inj) {
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (sg < 4) {
                float s = sub_group_reduce_add((lane < nblk) ? sg_inj[(t * 4 + sg) * 32 + lane] : 0.0f);
                if (nblk > 16) s += sub_group_reduce_add((16 + lane < nblk) ? sg_inj[(t * 4 + sg) * 32 + 16 + lane] : 0.0f);
                if (lane == 0) part[t * 16 + sg] = s;
            }
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_hc_comb_norm_inj_inv_bf16(
    global ushort*       restrict hc_state,
    global const ushort* restrict prev_blk,
    global const float*  restrict prev_inj,
    global const ushort* restrict norm_w,
    global const ushort* restrict w_inj,
    global float*        restrict inv_out,       // [M, 4] FP32 rsqrt(mean-square + eps)
    global float*        restrict partial_inj,   // [M, 4, 4] FP32
    const int H,
    const int has_prev,
    const int has_inj,
    const float eps,
    const int n_tok
) {
    const int s    = (int)get_group_id(0);
    const int tpw  = (n_tok > (int)get_num_groups(1)) ? 4 : 1;
    const int m    = (int)get_group_id(1) * tpw;
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int nthr = (int)get_local_size(0);
    local float sg_sq[4][32];
    local float sg_inj[4][4][32];

    const long off = (long)m * (4 * H) + (long)s * H;
    global ushort* hr = hc_state + off;
    global const ushort* wr = norm_w + (long)s * H;

    if (nthr * 8 == H) {
        global const ushort* wj = w_inj + (long)s * H;
        global const ushort* pb = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;
        global const float* pinj = has_prev ? (prev_inj + (long)m * 4 + s) : (global const float*)0;
        global float* part = partial_inj + ((long)m * 4 + s) * 4;
        global float* inv = inv_out + (long)m * 4 + s;
        if (tpw == 4 && m + 4 <= n_tok) {
            hc_dg2_comb_inj_slots_inv(hr, pb, wr, wj, inv, part, pinj, &sg_sq[0][0], &sg_inj[0][0][0],
                                      4, H, has_prev, has_inj, eps);
        } else {
            for (int t = 0; t < min(tpw, n_tok - m); ++t) {
                if (t > 0) barrier(CLK_LOCAL_MEM_FENCE);
                hc_dg2_comb_inj_slots_inv(hr + (long)t * (4 * H), pb + (long)t * H, wr, wj,
                                          inv + (long)t * 4, part + t * 16, pinj + t * 4,
                                          &sg_sq[0][0], &sg_inj[0][0][0], 1, H, has_prev, has_inj, eps);
            }
        }
        return;
    }

    const float inj_s = has_prev ? prev_inj[(long)m * 4 + s] : 0.0f;
    global const ushort* pb = has_prev ? (prev_blk + (long)m * H) : (global const ushort*)0;
    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = q4t_bf16_to_f32(hr[i]);
        if (has_prev) {
            v = fma(q4t_bf16_to_f32(pb[i]), inj_s, v);
            ushort hb = q4t_f32_to_bf16(v);
            hr[i] = hb;
            v = q4t_bf16_to_f32(hb);
        }
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sq[0][sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sq[0][lane]);
        if (lane == 0) sg_sq[0][0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0][0];
    if (lid == 0) inv_out[(long)m * 4 + s] = inv_r;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int hc_dim = 4 * H;
    long woff = (long)s * H;
    for (int i = lid; i < H; i += 256) {
        float v = q4t_bf16_to_f32(hr[i]);
        float sc = 1.0f + q4t_bf16_to_f32(wr[i]);
        ushort nb = q4t_f32_to_bf16(v * inv_r * sc);
        if (has_inj) {
            float nf = q4t_bf16_to_f32(nb);
            a0 = fma(nf, q4t_bf16_to_f32(w_inj[0L * hc_dim + woff + i]), a0);
            a1 = fma(nf, q4t_bf16_to_f32(w_inj[1L * hc_dim + woff + i]), a1);
            a2 = fma(nf, q4t_bf16_to_f32(w_inj[2L * hc_dim + woff + i]), a2);
            a3 = fma(nf, q4t_bf16_to_f32(w_inj[3L * hc_dim + woff + i]), a3);
        }
    }
    if (has_inj) {
        a0 = sub_group_reduce_add(a0); a1 = sub_group_reduce_add(a1);
        a2 = sub_group_reduce_add(a2); a3 = sub_group_reduce_add(a3);
        if (lane == 0) {
            sg_inj[0][0][sg] = a0; sg_inj[0][1][sg] = a1;
            sg_inj[0][2][sg] = a2; sg_inj[0][3][sg] = a3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 4) {
            float t = sub_group_reduce_add(sg_inj[0][sg][lane]);
            if (lane == 0) partial_inj[((long)m * 4 + s) * 4 + sg] = t;
        }
    }
}

// Down proj + SiLU recomputing Xn from residual + inv + norm_w (bit-identical to
// reading the BF16 Xn plane that qwen4_hc_comb_norm_inj_inv_bf16 skips writing).
HC_DG2_SG8 kernel void qwen4_hc_down_w8g32_pre_s16_xn(
    global const ushort* restrict Res_bf16,
    global const uint*   restrict W_vnni,
    global const ushort* restrict S_g32,
    global const ushort* restrict Norm_w,
    global const float*  restrict Inv,
    global const float*  restrict partial_inj,
    global ushort*       restrict Y_lr,
    global float*        restrict inj_out,
    const int M,
    const int N,
    const int K,
    const int has_inj
) {
    const int nb   = (int)get_group_id(0);
    const int m0   = (int)get_group_id(1) * 8;
    const int lid  = (int)get_local_id(0);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sk   = sg >> 1;
    const int sn   = sg & 1;

    if (has_inj && nb == 0 && lid < 8) {
        const int gm = m0 + lid;
        if (gm < M) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long b = (long)gm * 16 + r;
                const float t = partial_inj[b + 0] + partial_inj[b + 4] +
                                partial_inj[b + 8] + partial_inj[b + 12];
                inj_out[(long)gm * 4 + r] = 2.0f / (1.0f + native_exp(-(t * 0.25f)));
            }
        }
    }
    if (nb * 16 >= N) return;

    const int k32_tot = K >> 5;
    const int col     = nb * 16 + sn * 8 + lane;
    global const uint*   w_nb8 = W_vnni + (long)(nb * 2 + sn) * k32_tot * 64;
    global const ushort* s_nb  = S_g32  + (long)nb * k32_tot * 16;

    const int H = K >> 2;
    const int stream_elems = H >> 1;
    local ushort A_slm[8][8][256] __attribute__((aligned(64)));
    local uint4* A_v = (local uint4*)&A_slm[0][0][0];
    const int kb_sk = k32_tot >> 3;
    const int kb_sk_off = sk * kb_sk;
    float8 acc = (float8)(0.0f);
    for (int cbase = 0; cbase < stream_elems; cbase += 256) {
        const int chunk_vecs = min(32, (stream_elems - cbase) >> 3);
        const int total_vec = 8 * 8 * chunk_vecs;
        for (int idx = lid; idx < total_vec; idx += 128) {
            const int vec = idx % chunk_vecs;
            const int t   = idx / chunk_vecs;
            const int row = t & 7;
            const int ksk = t >> 3;
            const int gm  = m0 + row;
            uint4 v = (uint4)(0u);
            if (gm < M) {
                const int stream = ksk >> 1;
                const int col_in = (ksk & 1) * stream_elems + cbase;
                const uint4 rv = ((const global uint4*)(Res_bf16 + (long)gm * K + ksk * stream_elems + cbase))[vec];
                const uint4 nw = ((const global uint4*)(Norm_w + (long)stream * H + col_in))[vec];
                const float inv = Inv[(long)gm * 4 + stream];
                v = hc_dg2_xn_pack8(rv, nw, inv);
            }
            A_v[(ksk * 8 + row) * 32 + vec] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int jmax = min(8, (stream_elems - cbase) >> 5);
        for (int j = 0; j < jmax; ++j) {
            const int kb = kb_sk_off + (cbase >> 5) + j;
            const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
            const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            int8 a0 = (int8)(0);
            int8 a1 = (int8)(0);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const local uint* prow = (const local uint*)&A_slm[sk][m][0];
                a0[m] = (int)prow[j * 16 + lane];
                a1[m] = (int)prow[j * 16 + 8 + lane];
            }
            float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
            g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
            acc = fma(g, (float8)(sc), acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    local float red[8][2][8][8] __attribute__((aligned(64)));
    #pragma unroll
    for (int r = 0; r < 8; ++r) red[sk][sn][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sk == 0) {
        float8 x;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sm = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) sm += red[k][sn][r][lane];
            x[r] = sm * 0.25f;
        }
        float y[8];
        vstore8(x / (1.0f + native_exp(-x)), 0, y);
        if (col < N) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = m0 + r;
                if (gm < M) Y_lr[(long)gm * N + col] = q4t_f32_to_bf16(y[r]);
            }
        }
    }
}

// Up proj + sigmoid 4-stream mix recomputing Xn from residual + inv + norm_w.
HC_DG2_SG8 kernel void qwen4_hc_up_w8g32_pre_v3_xn(
    global const ushort* restrict Y_lr,
    global const uint*   restrict W_up_vnni,
    global const ushort* restrict S_up_g32,
    global const ushort* restrict Res_bf16,
    global const ushort* restrict Norm_w,
    global const float*  restrict Inv,
    global ushort*       restrict mixed_out,
    const int M,
    const int H,
    const int K_lr
) {
    const int n_wg   = (int)get_group_id(0) * 32;
    const int m0     = (int)get_group_id(1) * 32;
    const int lid    = (int)get_local_id(0);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int s      = sg >> 2;
    const int hblk   = sg & 3;
    const int d      = n_wg + hblk * 8 + lane;
    const int h8     = H >> 3;
    const int h16    = H >> 4;
    const int nb16   = (n_wg >> 4) + (hblk >> 1);
    const int sn     = hblk & 1;
    const int nb16g  = s * h16 + nb16;
    const int nb8    = s * h8 + (n_wg >> 3) + hblk;

    local ushort A_slm[32 * 320] __attribute__((aligned(64)));
    local float  sig_slm[4][4][4][64] __attribute__((aligned(64)));

    const int n_vec = K_lr >> 3;
    const int total_vec = 32 * n_vec;
    for (int idx = lid; idx < total_vec; idx += 128) {
        const int r = idx / n_vec;
        const int v = idx - r * n_vec;
        const int gm = m0 + r;
        uint4 val = (uint4)(0u);
        if (gm < M) val = ((global const uint4*)(Y_lr + (long)gm * K_lr))[v];
        ((local uint4*)A_slm)[idx] = val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const bool live = (s * h16 + nb16 < 4 * h16) && (d < H);
    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);
    float8 c2 = (float8)(0.0f);
    float8 c3 = (float8)(0.0f);
    if (live) {
        const int nkb = K_lr >> 5;
        global const uint*   w_nb8 = W_up_vnni + (long)nb8 * nkb * 64;
        global const ushort* s_nb  = S_up_g32  + (long)nb16g * nkb * 16;
        for (int kb = 0; kb < nkb; ++kb) {
            const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
            const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
            const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
            const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
            const int k0 = kb << 5;
            {
                const int8 a0 = hc_dg2_load_a_m8_local(A_slm, K_lr, 0, k0, lane);
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = hc_dg2_load_a_m8_local(A_slm, K_lr, 0, k0 + 16, lane);
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c0 = fma(t, (float8)(sc), c0);
            }
            {
                const int8 a0 = hc_dg2_load_a_m8_local(A_slm, K_lr, 8, k0, lane);
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = hc_dg2_load_a_m8_local(A_slm, K_lr, 8, k0 + 16, lane);
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c1 = fma(t, (float8)(sc), c1);
            }
            {
                const int8 a0 = hc_dg2_load_a_m8_local(A_slm, K_lr, 16, k0, lane);
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = hc_dg2_load_a_m8_local(A_slm, K_lr, 16, k0 + 16, lane);
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c2 = fma(t, (float8)(sc), c2);
            }
            {
                const int8 a0 = hc_dg2_load_a_m8_local(A_slm, K_lr, 24, k0, lane);
                float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
                const int8 a1 = hc_dg2_load_a_m8_local(A_slm, K_lr, 24, k0 + 16, lane);
                t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, t);
                c3 = fma(t, (float8)(sc), c3);
            }
        }
        const float8 g0 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c0));
        const float8 g1 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c1));
        const float8 g2 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c2));
        const float8 g3 = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-c3));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            sig_slm[s][hblk][0][r * 8 + lane] = g0[r];
            sig_slm[s][hblk][1][r * 8 + lane] = g1[r];
            sig_slm[s][hblk][2][r * 8 + lane] = g2[r];
            sig_slm[s][hblk][3][r * 8 + lane] = g3[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (d < H) {
        const int rg = s;
        const int row_base = m0 + rg * 8;
        if (row_base < M) {
            const float nw0 = 1.0f + q4t_bf16_to_f32(Norm_w[0 * H + d]);
            const float nw1 = 1.0f + q4t_bf16_to_f32(Norm_w[1 * H + d]);
            const float nw2 = 1.0f + q4t_bf16_to_f32(Norm_w[2 * H + d]);
            const float nw3 = 1.0f + q4t_bf16_to_f32(Norm_w[3 * H + d]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int gm = row_base + r;
                if (gm < M) {
                    const int idx = r * 8 + lane;
                    const float g0 = sig_slm[0][hblk][rg][idx];
                    const float g1 = sig_slm[1][hblk][rg][idx];
                    const float g2 = sig_slm[2][hblk][rg][idx];
                    const float g3 = sig_slm[3][hblk][rg][idx];
                    const long hbase = (long)gm * (4 * H) + d;
                    const float x0 = q4t_bf16_to_f32(Res_bf16[hbase + 0 * H]);
                    const float x1 = q4t_bf16_to_f32(Res_bf16[hbase + 1 * H]);
                    const float x2 = q4t_bf16_to_f32(Res_bf16[hbase + 2 * H]);
                    const float x3 = q4t_bf16_to_f32(Res_bf16[hbase + 3 * H]);
                    const float iv0 = Inv[(long)gm * 4 + 0];
                    const float iv1 = Inv[(long)gm * 4 + 1];
                    const float iv2 = Inv[(long)gm * 4 + 2];
                    const float iv3 = Inv[(long)gm * 4 + 3];
                    const float h0 = q4t_bf16_to_f32(q4t_f32_to_bf16((x0 * iv0) * nw0));
                    const float h1 = q4t_bf16_to_f32(q4t_f32_to_bf16((x1 * iv1) * nw1));
                    const float h2 = q4t_bf16_to_f32(q4t_f32_to_bf16((x2 * iv2) * nw2));
                    const float h3 = q4t_bf16_to_f32(q4t_f32_to_bf16((x3 * iv3) * nw3));
                    float a = 0.0f;
                    a = fma(g0, h0, a);
                    a = fma(g1, h1, a);
                    a = fma(g2, h2, a);
                    a = fma(g3, h3, a);
                    mixed_out[(long)gm * H + d] = q4t_f32_to_bf16(a * 0.25f);
                }
            }
        }
    }
}

#endif // XE_TARGET_DG2
