// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe-HPG SG8 XeBit3 row-set long-M MoE kernels.
// Included by kernels/qwen4_dg2_sg8.cl (DG2-only module, XE_TARGET_DG2).
//
// ADAPTED CODE (Apache-2.0; see LICENSE and NOTICE): the route-pair tile
// sort, route-major activation layout (xq/xd/oo), route pack and row-set
// (WG/TMM/NR) GEMM structure come from marfrit/arcint @
// 5648aabf6ef3a4914e0b13dbc71f080103ae0944, files
// `ggml/src/ggml-opencl/kernels/mul_mm_id_i8_sg8.cl` (patches 0103/0104),
// `mul_mm_q40_i8_sg8.cl` (patches 0099/0102) and `mul_mm_kq_f16.cl`
// (kernel_moe_route_tiles), through the T2c adapted prototypes
// (`adapted/mul_mm_id_xebit3_i8_sg8.cl`, `adapted/moe_route_tiles.cl`).
// Changed by this derivative:
//   - XeBit3 3-bit group-16 decoder (dg2_moe_xebit3_decode.h), no Q4_K
//     constant term / xs sum.
//   - route kernel uses the xe-serve contiguous ids[P] and 3-int tiles
//     (expert, first, count) like the existing MoE tile path; invalid ids go
//     to a sentinel expert bucket E whose output rows the GEMM zeroes.
//   - route pack writes element offsets oo = pair * out_row_stride for the
//     pair-major BF16 output and supports token or pair activation columns.
//   - GEMM stores BF16 (with optional bias) after applying per-row d_row once
//     in the epilogue; activation scale xd is per-256 block.
//   - fused SiLU*up + BF16 round + signed FWHT-128 + per-256 actq8 kernel and
//     fused FWHT-128 + per-256 quant kernel produce the arcint xq/xd layout.
// Hardware: DG2 SG8 int8 DPAS k32 (dpas.8x8), 256-GRF build, no SLM in the
// GEMM, WG=8, TMM=32, NR=2.

#if defined(XE_TARGET_DG2)

#undef intel_sub_group_bf16_bf16_matrix_mad_k16
#undef intel_sub_group_f16_f16_matrix_mad_k16
#undef intel_sub_group_i8_i8_matrix_mad_k32
#undef intel_sub_group_i8_u8_matrix_mad_k32

#include "dg2_moe_xebit3_decode.h"

#define QRS_MAX_EXPERT 512
#define QRS_WG 8
#define QRS_TMM 32
#define QRS_NR 2
#define QRS_NGM (QRS_TMM / 8)

// Signed FWHT-128 in SG8 (8 lanes x 16 values, index = j*8 + lane), same
// butterfly order 0..6 and 1/sqrt(128) scale as q4_dg2_fwht128_sg8 and the
// Xe2 SG16 q4_fwht128_sg16 used by the T3 MoE path.
static inline void rs_fwht128_sg8(private float v[16], const int lane) {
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
    const float inv_s = 0.088388347648f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float a = v[q], b = v[q + 8];
        v[q]     = (a + b) * inv_s;
        v[q + 8] = (a - b) * inv_s;
    }
}

// Store one rotated 128-block (SG8, k = j*8 + lane) quantized per 256-block
// into xq[k/32][tpc][32B] and xd[k/256][tpc]. Both SGs of a 256-block must
// be present; local float slm_max[16] holds one 128-block max per SG.
static inline void rs_quant_store_sg8(private float v[16], local float* slm_max,
                                      const int sg, const int lane,
                                      const int tok, const int tpc,
                                      global float* xd, global char* xq,
                                      const int n128) {
    (void)n128;
    float lm = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) lm = fmax(lm, fabs(v[j]));
    lm = sub_group_reduce_max(lm);
    if (lane == 0) slm_max[sg] = lm;
    barrier(CLK_LOCAL_MEM_FENCE);
    const int pair = sg >> 1;                 // 256-element block index
    const float bm = fmax(slm_max[pair * 2], slm_max[pair * 2 + 1]);
    const float qs = bm / 127.0f;
    const float iq = (bm > 1e-30f) ? (127.0f / bm) : 0.0f;
    if ((sg & 1) == 0 && lane == 0) xd[(ulong)pair * (ulong)tpc + (ulong)tok] = qs;
    const int j32_base = (sg << 7) >> 5;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int q = (int)rint(clamp(v[j] * iq, -127.0f, 127.0f));
        const int j32 = j32_base + (j >> 2);
        const int off = (j & 3) * 8;
        global uchar* dst = (global uchar*)xq +
            ((((ulong)j32 * (ulong)tpc + (ulong)tok) * 32u) + (ulong)off);
        intel_sub_group_block_write_uc(dst, (uchar)(char)q);
    }
}

// Route P = n_used * n_tok pairs into per-expert tiles of `tile` pairs.
// Output pairs[first + m] = pair index p = token * n_used + slot, sorted by
// expert (invalid ids go to sentinel bucket n_expert); tiles[3*nt] is
// (expert, first, count). One work-group, local 256, SLM 4104 B.
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_moe_route_tiles_sg8(
    global const int* restrict ids,     // [P] pair-major (token * top_k + slot)
    global int* restrict pairs,         // [P]
    global int* restrict tiles,         // [max_tiles * 3] (expert, first, count)
    global int* restrict n_tiles,       // [1]
    const int n_used, const int n_tok, const int n_expert, const int tile)
{
    local int cnt[QRS_MAX_EXPERT + 1];
    local int base[QRS_MAX_EXPERT + 1];
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    const int n_pairs = n_used * n_tok;
    const int B = n_expert + 1;
    for (int e = lid; e < B; e += lsz) cnt[e] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = lid; p < n_pairs; p += lsz) {
        const int r = ids[p];
        const int e = (r >= 0 && r < n_expert) ? r : n_expert;
        atomic_inc(&cnt[e]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int acc = 0, nt = 0;
        for (int e = 0; e < B; ++e) {
            base[e] = acc;
            for (int s0 = 0; s0 < cnt[e]; s0 += tile) {
                tiles[3 * nt + 0] = e;
                tiles[3 * nt + 1] = acc + s0;
                tiles[3 * nt + 2] = min(tile, cnt[e] - s0);
                ++nt;
            }
            acc += cnt[e];
            cnt[e] = 0;
        }
        *n_tiles = nt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = lid; p < n_pairs; p += lsz) {
        const int r = ids[p];
        const int e = (r >= 0 && r < n_expert) ? r : n_expert;
        pairs[base[e] + atomic_inc(&cnt[e])] = p;
    }
}

// BF16 [n_tok, K] -> signed FWHT-128 -> per-256 int8 quant into the arcint
// layout xq [K/32][tpc][32B], xd [K/256][tpc]. Grid x = n_tok; local size =
// (K/128)*8 (one SG8 per 128-block; K % 256 == 0). Column written is
// tok0 + group_id(0).
__attribute__((intel_reqd_sub_group_size(8)))
kernel void qwen4_moe_rowset_quant_had128_sg8(
    global const ushort* restrict X,
    global const char* restrict Signs,
    global char* restrict xq,
    global float* restrict xd,
    const int K, const int tpc, const int tok0)
{
    local float slm_max[16];
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tok = tok0 + (int)get_group_id(0);
    if (tok >= tpc) return;
    const int base = sg << 7;
    const int n128 = K >> 7;
    if (sg < n128) {
        global const ushort* xr = X + (ulong)tok * (ulong)K + (ulong)base;
        const ushort8 xlo = intel_sub_group_block_read_us8(xr);
        const ushort8 xhi = intel_sub_group_block_read_us8(xr + 64);
        const uchar8 slo = intel_sub_group_block_read_uc8((global const uchar*)Signs + base);
        const uchar8 shi = intel_sub_group_block_read_uc8((global const uchar*)Signs + base + 64);
        float v[16];
        v[0] = intel_convert_as_bfloat16_float(xlo.s0) * (float)(char)slo.s0;
        v[1] = intel_convert_as_bfloat16_float(xlo.s1) * (float)(char)slo.s1;
        v[2] = intel_convert_as_bfloat16_float(xlo.s2) * (float)(char)slo.s2;
        v[3] = intel_convert_as_bfloat16_float(xlo.s3) * (float)(char)slo.s3;
        v[4] = intel_convert_as_bfloat16_float(xlo.s4) * (float)(char)slo.s4;
        v[5] = intel_convert_as_bfloat16_float(xlo.s5) * (float)(char)slo.s5;
        v[6] = intel_convert_as_bfloat16_float(xlo.s6) * (float)(char)slo.s6;
        v[7] = intel_convert_as_bfloat16_float(xlo.s7) * (float)(char)slo.s7;
        v[8] = intel_convert_as_bfloat16_float(xhi.s0) * (float)(char)shi.s0;
        v[9] = intel_convert_as_bfloat16_float(xhi.s1) * (float)(char)shi.s1;
        v[10] = intel_convert_as_bfloat16_float(xhi.s2) * (float)(char)shi.s2;
        v[11] = intel_convert_as_bfloat16_float(xhi.s3) * (float)(char)shi.s3;
        v[12] = intel_convert_as_bfloat16_float(xhi.s4) * (float)(char)shi.s4;
        v[13] = intel_convert_as_bfloat16_float(xhi.s5) * (float)(char)shi.s5;
        v[14] = intel_convert_as_bfloat16_float(xhi.s6) * (float)(char)shi.s6;
        v[15] = intel_convert_as_bfloat16_float(xhi.s7) * (float)(char)shi.s7;
        rs_fwht128_sg8(v, lane);
        rs_quant_store_sg8(v, slm_max, sg, lane, tok, tpc, xd, xq, n128);
    }
}

// Pair-major BF16 gate_up [n_pairs, 2I] -> BF16-rounded SiLU(gate)*up ->
// signed FWHT-128 -> per-256 int8 quant into xq/xd column p. If pair_map is
// non-null, group i processes pair p = pair_map[i] (sorted-row -> pair map);
// otherwise p = group_id(0). Grid x = groups; local = (I/128)*8.
__attribute__((intel_reqd_sub_group_size(8)))
kernel void qwen4_moe_rowset_silu_quant_had128_sg8(
    global const ushort* restrict GU,
    global const char* restrict Signs,
    global char* restrict xq,
    global float* restrict xd,
    global const int* restrict pair_map,
    const int I, const int tpc)
{
    local float slm_max[16];
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int idx = (int)get_group_id(0);
    const int p = (pair_map != 0) ? pair_map[idx] : idx;
    if (p < 0 || p >= tpc) return;
    const int base = sg << 7;
    const int n128 = I >> 7;
    if (sg < n128) {
        const int N2 = 2 * I;
        global const ushort* gr = GU + (ulong)p * (ulong)N2 + (ulong)base;
        global const ushort* ur = gr + I;
        const ushort8 glo = intel_sub_group_block_read_us8(gr);
        const ushort8 ghi = intel_sub_group_block_read_us8(gr + 64);
        const ushort8 ulo = intel_sub_group_block_read_us8(ur);
        const ushort8 uhi = intel_sub_group_block_read_us8(ur + 64);
        const uchar8 slo = intel_sub_group_block_read_uc8((global const uchar*)Signs + base);
        const uchar8 shi = intel_sub_group_block_read_uc8((global const uchar*)Signs + base + 64);
        const ushort g[16] = { glo.s0, glo.s1, glo.s2, glo.s3, glo.s4, glo.s5, glo.s6, glo.s7,
                               ghi.s0, ghi.s1, ghi.s2, ghi.s3, ghi.s4, ghi.s5, ghi.s6, ghi.s7 };
        const ushort u[16] = { ulo.s0, ulo.s1, ulo.s2, ulo.s3, ulo.s4, ulo.s5, ulo.s6, ulo.s7,
                               uhi.s0, uhi.s1, uhi.s2, uhi.s3, uhi.s4, uhi.s5, uhi.s6, uhi.s7 };
        const uchar s[16] = { slo.s0, slo.s1, slo.s2, slo.s3, slo.s4, slo.s5, slo.s6, slo.s7,
                              shi.s0, shi.s1, shi.s2, shi.s3, shi.s4, shi.s5, shi.s6, shi.s7 };
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float gf = intel_convert_as_bfloat16_float(g[j]);
            const float uf = intel_convert_as_bfloat16_float(u[j]);
            const float act = (gf / (1.0f + exp(-gf))) * uf;
            // Round through BF16 to match qwen4_moe_silu_actq8_had128 / T3.
            const uint bits = as_uint(act);
            const uint lsb = (bits >> 16) & 1u;
            const ushort bf = (ushort)((bits + 0x7FFFu + lsb) >> 16);
            v[j] = intel_convert_as_bfloat16_float(bf) * (float)(char)s[j];
        }
        rs_fwht128_sg8(v, lane);
        rs_quant_store_sg8(v, slm_max, sg, lane, p, tpc, xd, xq, n128);
    }
}

// Pack quantized activation columns into route tile order.
// xq [K/32][tpc][32B] -> oq [ti][K/32][TMM][32B]; xd -> od [ti][K/256][TMM];
// oo[ti*TMM+m] = pair * out_row_stride (element offset into BF16 dst).
// pairs[te.first + m] is pair index p; col = token when ne11=1 (gate_up) or
// p when ne11=top_k (down). Grid x = TMM work-groups (local 8), y = tile bound.
__attribute__((intel_reqd_sub_group_size(8)))
kernel void qwen4_moe_rowset_pack_sg8(
    global const char* restrict xq,
    global const float* restrict xd,
    global const int* restrict pairs,
    global const int* restrict tiles,
    global const int* restrict n_tiles,
    global char* restrict oq,
    global float* restrict od,
    global ulong* restrict oo,
    const int tpc, const int n_used, const int ne11, const int n_cols,
    const int out_row_stride, const int K)
{
    const int m = (int)get_group_id(0);
    const int ti = (int)get_group_id(1);
    if (ti >= *n_tiles) return;
    const int first = tiles[3 * ti + 1];
    const int count = tiles[3 * ti + 2];
    if (m >= count) return;
    const int p = pairs[first + m];
    const int t = p / n_used;
    const int i = p % n_used;
    const int col = clamp((i % ne11) + t * ne11, 0, n_cols - 1);
    const int nb = K >> 8;
    const int lane = (int)get_sub_group_local_id();
    if (lane == 0) {
        oo[(ulong)ti * QRS_TMM + m] = (ulong)p * (ulong)out_row_stride;
    }
    for (int kb = 0; kb < nb; ++kb) {
        const ulong b256 = ((ulong)ti * (ulong)nb + (ulong)kb) * QRS_TMM + m;
        if (lane == 0) od[b256] = xd[(ulong)kb * (ulong)tpc + (ulong)col];
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const int j32 = kb * 8 + sb;
            const uint v = intel_sub_group_block_read(
                (global const uint*)(xq + (((ulong)j32 * (ulong)tpc + (ulong)col) * 32u)));
            intel_sub_group_block_write(
                (global uint*)(oq + ((((ulong)ti * (ulong)nb + (ulong)kb) * 8u + (ulong)sb) *
                                     (ulong)QRS_TMM * 32u + (ulong)m * 32u)), v);
        }
    }
}

// Row-set W3A8 GEMM: WG=8 SGs x 8 lanes, NR=2 sets of 8 output columns per
// SG (128 columns per work-group), one route tile (up to TMM=32 pairs of one
// expert) per work-group x index. A reads once per 32-k block and serves NR
// weight row sets. Grid: x = max_tiles, y = ceil(N / (WG*8*NR)), local 64.
// Output BF16 [P, N] pair-major at dst + oo[...] (element offset); sentinel
// expert E zeroes its rows.
__attribute__((intel_reqd_sub_group_size(8)))
kernel void qwen4_moe_w3a8_rowset_sg8(
    global const uint* restrict wq,
    global const ushort* restrict wu,
    global const float* restrict wd,
    global const float* restrict bias,
    global const char* restrict xq,
    global const float* restrict xd,
    global const int* restrict tiles,
    global const int* restrict n_tiles,
    global const ulong* restrict oo,
    global ushort* restrict dst,
    const int K, const int N, const int E)
{
    const int ti = (int)get_group_id(0);
    if (ti >= *n_tiles) return;
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int r0 = ((int)get_group_id(1) * QRS_WG + sg) * 8 * QRS_NR;
    if (r0 >= N) return;
    const int e = tiles[3 * ti + 0];
    const int nz = tiles[3 * ti + 2];
    const int ng = (nz + 7) >> 3;
    const int nb = K >> 8;
    const int nrv = min(QRS_NR, (N - r0) >> 3);
    const int row0 = r0 + lane;

    if (e >= E) {
        for (int g = 0; g < ng; ++g) {
            const ulong8 ov = vload8(0, oo + (ulong)ti * QRS_TMM + 8 * g);
            const ulong oa[8] = { ov.s0, ov.s1, ov.s2, ov.s3, ov.s4, ov.s5, ov.s6, ov.s7 };
            #pragma unroll
            for (int nr = 0; nr < QRS_NR; ++nr) {
                if (nr < nrv) {
                    const ulong col = (ulong)(row0 + nr * 8);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (8 * g + m < nz) dst[oa[m] + col] = (ushort)0;
                    }
                }
            }
        }
        return;
    }

    const int w_rows = (K >> 5) * 3;
    const int k64 = K >> 6;
    global const uint* Wq = wq + (ulong)e * (ulong)w_rows * (ulong)N;
    global const ushort* Wu = wu + (ulong)e * (ulong)k64 * (ulong)N;
    global const float* Wd = wd + (ulong)e * (ulong)N;
    global const float* Bc = (bias != 0) ? (bias + (ulong)e * (ulong)N) : bias;
    float dr[QRS_NR];
    float bc[QRS_NR];
    #pragma unroll
    for (int nr = 0; nr < QRS_NR; ++nr) {
        if (nr < nrv) {
            const int col = row0 + nr * 8;
            dr[nr] = Wd[col];
            bc[nr] = (Bc != 0) ? Bc[col] : 0.0f;
        } else {
            dr[nr] = 0.0f;
            bc[nr] = 0.0f;
        }
    }
    float8 acc[QRS_NR * QRS_NGM];
    #pragma unroll
    for (int i = 0; i < QRS_NR * QRS_NGM; ++i) acc[i] = (float8)(0.0f);

    const ulong tb = (ulong)ti * (ulong)nb;
    global const char* xt = xq + (ulong)ti * (ulong)nb * 8u * QRS_TMM * 32u;

    for (int kb = 0; kb < nb; ++kb) {
        float8 xv[QRS_NGM];
        #pragma unroll
        for (int g = 0; g < QRS_NGM; ++g) {
            xv[g] = (float8)(0.0f);
            if (g < ng) xv[g] = vload8(0, xd + (tb + (ulong)kb) * QRS_TMM + 8 * g);
        }
        __attribute__((opencl_unroll_hint(1)))
        for (int sb = 0; sb < 8; ++sb) {
            const int j32 = kb * 8 + sb;
            int8 at[QRS_NGM];
            #pragma unroll
            for (int g = 0; g < QRS_NGM; ++g) {
                at[g] = (int8)(0);
                if (g < ng) {
                    at[g] = as_int8(intel_sub_group_block_read8(
                        (global const uint*)(xt + (ulong)j32 * QRS_TMM * 32u + (ulong)g * 256u)));
                }
            }
            #pragma unroll
            for (int nr = 0; nr < QRS_NR; ++nr) {
                if (nr < nrv) {
                    const int col = row0 + nr * 8;
                    const ushort u16 = (ushort)Wu[(ulong)(j32 >> 1) * (ulong)N + col];
                    const int sh = (j32 & 1) ? 8 : 0;
                    const int ul = (int)((u16 >> sh) & 0xFu) + 1;
                    const int uh = (int)((u16 >> (sh + 4)) & 0xFu) + 1;
                    const uint w0 = Wq[(ulong)(3 * j32 + 0) * (ulong)N + col];
                    const uint w1 = Wq[(ulong)(3 * j32 + 1) * (ulong)N + col];
                    const uint w2 = Wq[(ulong)(3 * j32 + 2) * (ulong)N + col];
                    const int8 bq = rs_xb_dec3_32(w0, w1, w2, ul, uh);
                    #pragma unroll
                    for (int g = 0; g < QRS_NGM; ++g) {
                        if (g < ng) {
                            const int8 ir = intel_sub_group_i8_i8_matrix_mad_k32(at[g], bq, (int8)(0));
                            acc[nr * QRS_NGM + g] =
                                fma(convert_float8(ir), xv[g], acc[nr * QRS_NGM + g]);
                        }
                    }
                }
            }
        }
    }

    for (int g = 0; g < ng; ++g) {
        const ulong8 ov = vload8(0, oo + (ulong)ti * QRS_TMM + 8 * g);
        const ulong oa[8] = { ov.s0, ov.s1, ov.s2, ov.s3, ov.s4, ov.s5, ov.s6, ov.s7 };
        #pragma unroll
        for (int nr = 0; nr < QRS_NR; ++nr) {
            if (nr < nrv) {
                const float8 av = fma(acc[nr * QRS_NGM + g], (float8)(dr[nr]), (float8)(bc[nr]));
                const float v[8] = { av.s0, av.s1, av.s2, av.s3, av.s4, av.s5, av.s6, av.s7 };
                const ulong col = (ulong)(row0 + nr * 8);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (8 * g + m < nz) {
                        dst[oa[m] + col] = intel_convert_bfloat16_as_ushort(v[m]);
                    }
                }
            }
        }
    }
}

#endif  // XE_TARGET_DG2
