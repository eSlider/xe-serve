// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe-HPG SG8 native-DPAS replacement for hf_dpas_m32_sk4
// (XeBit4 / HF-INT4 W4A8 prompt GEMM, 32M x 32N tile, K_SPLIT=4).
// Included by kernels/qwen4_dg2_sg8.cl (DG2-only module, XE_TARGET_DG2).
//
// Same signature, grid and local size as the SG16 kernel:
//   grid (ceil(N/32), ceil(M/32)), local 128 = 16 SG8 = 4 K-splits x 4 N-groups.
//   A_i8 [M,K] row-major int8 (fused_fwht128_actq), Sx [M] per-row scale,
//   W_packed [K/8,N] uint32, U_packed [K/64,N] uint16, D_row [N], Bias [N].
// XeHP SG8 int8 DPAS k32 layout (dpas.8x8 (8|M0)):
//   A lane l word m = 4 bytes A[row m, k=4l..4l+3]
//   B lane c word w = 4 bytes B[k=4w..4w+3, column c]
//   C lane c word m = sum_k A[m,k]*B[k,c]
// Each SG owns 8 columns (lane c) x 32 rows (4 x int8 accumulators) and
// one K_SPLIT residue; partial int32 sums reduce through 16 KiB SLM.
// No 2D block-IO or FMA DPAS shim calls.

#if defined(XE_TARGET_DG2)

#undef intel_sub_group_i8_i8_matrix_mad_k32
#undef intel_sub_group_i8_u8_matrix_mad_k32

inline int hf_dg2_swar_unpack_4(const uint nib4, const uint u, const uint y_lo, const uint y_inv) {
    const uint prod = nib4 * u;
    return as_int(((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u));
}

inline int8 hf_dg2_unpack_k32_s8(
    const uint w0, const uint w1, const uint w2, const uint w3,
    const uint u0, const uint u1
) {
    const uint y0_lo  = ((8u * u0) & 0x7Fu) * 0x01010101u;
    const uint y0_inv = (~(8u * u0))        * 0x01010101u;
    const uint y1_lo  = ((8u * u1) & 0x7Fu) * 0x01010101u;
    const uint y1_inv = (~(8u * u1))        * 0x01010101u;
    return (int8)(
        hf_dg2_swar_unpack_4( w0       & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        hf_dg2_swar_unpack_4((w0 >> 4) & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        hf_dg2_swar_unpack_4( w1       & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        hf_dg2_swar_unpack_4((w1 >> 4) & 0x0F0F0F0Fu, u0, y0_lo, y0_inv),
        hf_dg2_swar_unpack_4( w2       & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        hf_dg2_swar_unpack_4((w2 >> 4) & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        hf_dg2_swar_unpack_4( w3       & 0x0F0F0F0Fu, u1, y1_lo, y1_inv),
        hf_dg2_swar_unpack_4((w3 >> 4) & 0x0F0F0F0Fu, u1, y1_lo, y1_inv)
    );
}

inline int8 hf_dg2_load_a_k32(global const char* restrict A, int M, int K,
                              int row0, int kbase, int lane) {
    int8 a = (int8)(0);
    const int kb = kbase + 4 * lane;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int row = row0 + m;
        if (row < M) {
            const global uint* p = (const global uint*)(A + (long)row * K + kb);
            a[m] = as_int(*p);
        }
    }
    return a;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(128, 1, 1)))
kernel void hf_dpas_m32_sk4(
    global const char*   restrict A_i8,
    global const uint*   restrict W_packed,
    global const ushort* restrict U_packed,
    global const float*  restrict Sx,
    global const float*  restrict D_row,
    global const float*  restrict Bias,
    global ushort*       restrict C_bf16,
    global int*          restrict C_i32,
    const int M,
    const int N,
    const int K,
    const int dump_i32
) {
    local int slm_acc[4][4][32][8] __attribute__((aligned(64))); // 16 KiB
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 3;      // 0..15
    const int lane = lid & 7;       // 0..7
    const int ks   = sg & 3;        // K split 0..3
    const int wn   = sg >> 2;       // N group 0..3
    const int m0   = (int)get_group_id(1) * 32;
    const int n0   = (int)get_group_id(0) * 32 + wn * 8;
    const bool active = (m0 < M && n0 < N);

    int8 acc[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = (int8)(0);

    if (active) {
        const int ncol = n0 + lane;
        const bool col_ok = (ncol < N);
        const int n_kb = K >> 6;
        for (int kb = ks; kb < n_kb; kb += 4) {
            uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            uint w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
            if (col_ok) {
                const global uint* wp = W_packed + (long)kb * 8 * N + ncol;
                w0 = wp[0 * N]; w1 = wp[1 * N]; w2 = wp[2 * N]; w3 = wp[3 * N];
                w4 = wp[4 * N]; w5 = wp[5 * N]; w6 = wp[6 * N]; w7 = wp[7 * N];
            }
            const uint u4 = col_ok ? (uint)U_packed[(long)kb * N + ncol] : 0u;
            const int8 b0 = hf_dg2_unpack_k32_s8(w0, w1, w2, w3,
                                          (u4 & 0xFu) + 1u, ((u4 >> 4) & 0xFu) + 1u);
            const int8 b1 = hf_dg2_unpack_k32_s8(w4, w5, w6, w7,
                                          ((u4 >> 8) & 0xFu) + 1u, ((u4 >> 12) & 0xFu) + 1u);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row0 = m0 + 8 * r;
                const int8 a0 = hf_dg2_load_a_k32(A_i8, M, K, row0, kb * 64, lane);
                const int8 a1 = hf_dg2_load_a_k32(A_i8, M, K, row0, kb * 64 + 32, lane);
                acc[r] = intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, acc[r]);
                acc[r] = intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, acc[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m = 0; m < 8; ++m)
            slm_acc[ks][wn][8 * r + m][lane] = acc[r][m];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ks == 0 && active) {
        const int col = n0 + lane;
        const float dc = (col < N) ? D_row[col] : 0.0f;
        if (dump_i32 == 2) {
            const float bc2 = (Bias != 0 && col < N) ? Bias[col] : -0.0f;
            if (col < N) {
                const int M_orig = M >> 1;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int orow = (m0 >> 1) + 4 * i + r;
                        if (orow < M_orig) {
                            int s_hi = 0, s_lo = 0;
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                s_hi += slm_acc[k][wn][8 * i + 2 * r][lane];
                                s_lo += slm_acc[k][wn][8 * i + 2 * r + 1][lane];
                            }
                            const long comb64 = ((long)s_hi << 8) + (long)s_lo;
                            const float fv = fma((float)comb64, Sx[orow] * dc, bc2);
                            C_bf16[(long)orow * N + col] = intel_convert_bfloat16_as_ushort(fv);
                        }
                    }
                }
            }
            return;
        }
        const float bc = (Bias != 0 && col < N) ? Bias[col] : 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; ++row) {
            int s = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) s += slm_acc[k][wn][row][lane];
            const int orow = m0 + row;
            if (col < N && orow < M) {
                if (dump_i32) C_i32[(long)orow * N + col] = s;
                const float fv = fma((float)s, Sx[orow] * dc, bc);
                C_bf16[(long)orow * N + col] = intel_convert_bfloat16_as_ushort(fv);
            }
        }
    }
}

#endif // XE_TARGET_DG2
