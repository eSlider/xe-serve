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
// after the two k16 DPAS steps per K=32 block; M=1 decode uses the same M=8
// DPAS chain with rows 1..7 zeroed, so verify rows stay bit-identical to M=1.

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

    float8 acc = (float8)(0.0f);
    for (int kb = 0; kb < nkb; ++kb) {
        const uint8 wv = hc_dg2_load_w8_sg8(w_nb8, kb);
        const float sc = q4t_bf16_to_f32(hc_dg2_load_s_g32(s_nb, kb, sn));
        const int8 b0 = q4t_i8x16_to_bf16(wv.lo);
        const int8 b1 = q4t_i8x16_to_bf16(wv.hi);
        int8 a0 = (int8)(0);
        int8 a1 = (int8)(0);
        a0[0] = (int)((const local uint*)A_slm)[kb * 16 + lane];
        a1[0] = (int)((const local uint*)A_slm)[kb * 16 + 8 + lane];
        float8 g = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, (float8)(0.0f));
        g = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1, g);
        acc = fma(g, (float8)(sc), acc);
    }

    const float g = 1.0f / (1.0f + exp(-acc[0]));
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

#endif // XE_TARGET_DG2
