// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// Qwen4-35B-A3B DFlash-2 drafter kernels (RadixArk/Qwen4-35B-A3B-Dflash2, DFlash2DraftModel, BF16).
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V.
// Only the Qwen4-specific pieces live here: target-feature tap gather, causal GQA block attention
// (split-KV + merge), the anchor-reading copies of the block QKV RoPE and candidate edge scorer, the
// top-16 candidate pick and the compact draft head row gather. Norms, grouped conv and the context K/V
// store reuse qwen3_dflash2.cl (same DFlash2DraftModel math, head_dim 128, plain-w RMSNorm).
//
// propose() is replayed as a recorded command list, so per-step values cannot be by-value kernel
// arguments. anchor = {anchor_pos, anchor_tok} is a device int[2] that the step's first H2D copy writes.

inline ushort q4df_f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
inline float q4df_bf16(ushort b) {
    return as_float(((uint)b) << 16);
}
inline float8 q4df_unpack8(uint4 p) {
    return (float8)(
        as_float((p.x & 0xFFFFu) << 16), as_float(p.x & 0xFFFF0000u),
        as_float((p.y & 0xFFFFu) << 16), as_float(p.y & 0xFFFF0000u),
        as_float((p.z & 0xFFFFu) << 16), as_float(p.z & 0xFFFF0000u),
        as_float((p.w & 0xFFFFu) << 16), as_float(p.w & 0xFFFF0000u));
}
inline float q4df_dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}
// acc + a.s0*b.s0 + ... + a.s7*b.s7 as 8 sequential fma, s0 first.
inline float q4df_fma8(float8 a, float8 b, float acc) {
    acc = fma(a.s0, b.s0, acc); acc = fma(a.s1, b.s1, acc); acc = fma(a.s2, b.s2, acc); acc = fma(a.s3, b.s3, acc);
    acc = fma(a.s4, b.s4, acc); acc = fma(a.s5, b.s5, acc); acc = fma(a.s6, b.s6, acc); acc = fma(a.s7, b.s7, acc);
    return acc;
}

// 1. Target-feature tap gather: taps [n_taps][tap_rows][H] -> out [n_rows][n_taps * H] (row r = tap row r0 + r).
//    The engine copies d_mixed_ (HC-mixed attention input of layer L+1) into tap slot j for target layer L.
//    Grid: (ceil(n_taps * H / 8 / 64), n_rows, 1), Local: (64, 1, 1); each work-item moves 8 BF16 (16 B).
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
kernel void q4df_taps_gather_bf16(
    global const ushort* restrict taps,
    global ushort*       restrict out,
    const int H,
    const int n_taps,
    const int tap_rows,
    const int r0
) {
    const int r = (int)get_group_id(1);
    const int i8 = (int)get_global_id(0);
    const int row_chunks = (n_taps * H) >> 3;
    if (i8 >= row_chunks) return;
    const int col = i8 << 3;
    const int t = col / H;
    const int c = col - t * H;
    global const uint4* src = (global const uint4*)(taps + ((long)t * tap_rows + (r0 + r)) * H + c);
    global uint4* dst = (global uint4*)(out + (long)r * n_taps * H + col);
    *dst = *src;
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// 2. Sliding-window block attention, split over keys (flash-decode style partials).
//    Block row b sits at position p = anchor_pos + b. Keys: context positions [max(0, p - window + 1), anchor_pos)
//    from the ring (slot = pos % ring_cap), then block rows j < (causal ? b + 1 : B).
//    q: [B, Hq, 128]; k_ctx/v_ctx: [ring_cap, Hkv, 128]; k_blk/v_blk: [B, Hkv, 128] (all BF16).
//    part_o: [B, Hq, S, 128] FP32 (unnormalized); part_ml: [B, Hq, S, 2] FP32 (running max, sum).
//    Grid: (Hkv, B, S), Local: (16 * G, 1, 1) with G = Hq / Hkv <= 16: one subgroup per query head of the group.
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_block_attn_split_bf16(
    global const ushort* restrict q,
    global const ushort* restrict k_ctx,
    global const ushort* restrict v_ctx,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,  // [2] {anchor_pos, anchor_tok}
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const int causal,
    const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int b    = (int)get_group_id(1);
    const int s    = (int)get_group_id(2);
    const int S    = (int)get_num_groups(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;

    const int anchor_pos = anchor[0];
    const int p     = anchor_pos + b;
    const int c_lo  = max(0, p - (window - 1));
    const int n_ctx = anchor_pos - c_lo;
    const int n_blk = causal ? (b + 1) : B;
    const int n_tot = n_ctx + n_blk;
    const int chunk = (n_tot + S - 1) / S;
    const int t0    = s * chunk;
    const int t1    = min(n_tot, t0 + chunk);

    const float8 qv = q4df_unpack8(((global const uint4*)(q + ((long)b * Hq + hq) * 128))[lane]);
    float m = -FLT_MAX;
    float l = 0.0f;
    float8 o = (float8)(0.0f);
    for (int t = t0; t < t1; ++t) {
        global const ushort* kr;
        global const ushort* vr;
        if (t < n_ctx) {
            const long slot = (long)((c_lo + t) % ring_cap);
            kr = k_ctx + (slot * Hkv + hkv) * 128;
            vr = v_ctx + (slot * Hkv + hkv) * 128;
        } else {
            const long j = (long)(t - n_ctx);
            kr = k_blk + (j * Hkv + hkv) * 128;
            vr = v_blk + (j * Hkv + hkv) * 128;
        }
        const float8 kv = q4df_unpack8(((global const uint4*)kr)[lane]);
        const float sc = sub_group_reduce_add(q4df_dot8(qv, kv)) * scale;
        const float m_new = fmax(m, sc);
        const float corr = exp(m - m_new);
        const float pw = exp(sc - m_new);
        const float8 vv = q4df_unpack8(((global const uint4*)vr)[lane]);
        l = l * corr + pw;
        o = o * corr + vv * pw;
        m = m_new;
    }
    const long base = (long)(b * Hq + hq) * S + s;
    ((global float8*)(part_o + base * 128))[lane] = o;
    if (lane == 0) {
        part_ml[base * 2]     = m;
        part_ml[base * 2 + 1] = l;
    }
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// 2a'. XeDraft open-key scalar block attention fallback (XE_DFLASH_NO_XMX_ATTN=1).
//      Context keys [max(0, anchor_pos - window), anchor_pos) are visible to all block rows; block key j is
//      visible to row b iff ((open_key_mask[0] >> j) & 1u) || (j <= b). Grid: (Hkv, B, S), Local: (16 * G, 1, 1).
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_block_attn_split_open_bf16(
    global const ushort* restrict q,
    global const ushort* restrict k_ctx,
    global const ushort* restrict v_ctx,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,        // [2] {anchor_pos, anchor_tok}
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    global const uint*   restrict open_key_mask, // [1] bit j = 1 iff block key j is known or hinted
    const float scale
) {
    const int hkv  = (int)get_group_id(0);
    const int b    = (int)get_group_id(1);
    const int s    = (int)get_group_id(2);
    const int S    = (int)get_num_groups(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;

    const int anchor_pos = anchor[0];
    const uint open_mask = open_key_mask[0];
    const int c_lo  = max(0, anchor_pos - window);
    const int n_ctx = max(0, anchor_pos - c_lo);
    const int n_tot = n_ctx + B;
    const int chunk = (n_tot + S - 1) / S;
    const int t0    = s * chunk;
    const int t1    = min(n_tot, t0 + chunk);

    const float8 qv = q4df_unpack8(((global const uint4*)(q + ((long)b * Hq + hq) * 128))[lane]);
    float m = -FLT_MAX;
    float l = 0.0f;
    float8 o = (float8)(0.0f);
    for (int t = t0; t < t1; ++t) {
        global const ushort* kr;
        global const ushort* vr;
        if (t < n_ctx) {
            const long slot = (long)((c_lo + t) % ring_cap);
            kr = k_ctx + (slot * Hkv + hkv) * 128;
            vr = v_ctx + (slot * Hkv + hkv) * 128;
        } else {
            const int j = t - n_ctx;
            if (j > b && !((open_mask >> j) & 1u)) continue;
            kr = k_blk + ((long)j * Hkv + hkv) * 128;
            vr = v_blk + ((long)j * Hkv + hkv) * 128;
        }
        const float8 kv = q4df_unpack8(((global const uint4*)kr)[lane]);
        const float sc = sub_group_reduce_add(q4df_dot8(qv, kv)) * scale;
        const float m_new = fmax(m, sc);
        const float corr = exp(m - m_new);
        const float pw = exp(sc - m_new);
        const float8 vv = q4df_unpack8(((global const uint4*)vr)[lane]);
        l = l * corr + pw;
        o = o * corr + vv * pw;
        m = m_new;
    }
    const long base = (long)(b * Hq + hq) * S + s;
    ((global float8*)(part_o + base * 128))[lane] = o;
    if (lane == 0) {
        part_ml[base * 2]     = m;
        part_ml[base * 2 + 1] = l;
    }
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// 2b. XMX BF16 DPAS sliding-window block attention (split-KV stage 1). Dispatched from the 256-GRF build.
//     Drop-in replacement for q4df_block_attn_split_bf16 (same 15-arg ABI; feeds q4df_attn_merge_actq8 /
//     q4df_attn_merge_bf16). Processes all B <= 8 query rows in one 16-SG WG per (8-head GQA group, split):
//       - Compute: 2 SGs per query head (gqa_h = sg >> 1 in 0..7, dh = sg & 1 owns 64 of the 128 dims).
//         q0..q3 (16 GRFs) and o0..o3 (32 GRFs) stay in registers; QK half-D scores swap via x_slm.
//       - Staging: SGs 0..7 stage K (16 dims x 16 keys), SGs 8..15 stage V (2 keys x 128 dims) in a
//         1-barrier double-buffered SLM pipeline (k_slm 8 KiB + v_slm 8 KiB + x_slm 16 KiB = 32 KiB).
//     Grid: (Hkv * ((G + 7) / 8), S, 1), Local: (256, 1, 1) with G = Hq / Hkv <= 16.
#define Q4DF_XMX_KT 1024
#define Q4DF_XMX_VT 1024
#define Q4DF_XMX_XT 2048

inline global const ushort* q4df_kv_row_ptr(
    const int u, const int c_lo_min, const int n_ctx_union,
    const int ring_cap, const int ring_mask, const int Hkv, const int hkv,
    global const ushort* ctx_buf, global const ushort* blk_buf
) {
    if (u < n_ctx_union) {
        const int pos = c_lo_min + u;
        const long slot = (long)(ring_mask ? (pos & ring_mask) : (pos % ring_cap));
        return ctx_buf + (slot * Hkv + hkv) * 128;
    }
    const long j = (long)(u - n_ctx_union);
    return blk_buf + (j * Hkv + hkv) * 128;
}

inline uint q4df_xmx_key_mask(
    const int u, const int c_lo_min, const int n_ctx_union, const int n_tot_union,
    const int anchor_pos, const int B, const int window, const int causal
) {
    if (u >= n_tot_union) return 0u;
    const int k_pos = (u < n_ctx_union) ? (c_lo_min + u) : (anchor_pos + (u - n_ctx_union));
    const int mb = min(B - 1, k_pos - anchor_pos + (window - 1));
    uint m = (mb >= 0) ? ((2u << mb) - 1u) : 0u;
    if (causal && u >= n_ctx_union) {
        const int j = u - n_ctx_union;
        m &= ~((1u << j) - 1u);
    }
    return m;
}

// XeDraft open-key block attention mask: context keys [anchor_pos - window, anchor_pos) and open (known/hint)
// block keys are visible to all B query rows; mask block keys remain causal (r >= j).
inline uint q4df_xmx_open_key_mask(
    const int u, const int n_ctx_union, const int n_tot_union,
    const int B, const uint open_mask
) {
    if (u >= n_tot_union) return 0u;
    const uint all_rows = (B >= 16) ? 0xFFFFu : ((1u << B) - 1u);
    if (u < n_ctx_union) return all_rows;
    const int j = u - n_ctx_union;
    if ((open_mask >> j) & 1u) return all_rows;
    return all_rows & ~((1u << j) - 1u);
}

#ifndef QWEN4_DFLASH2_DECODE128_ONLY
#if defined(XE_TARGET_DG2)
// DG2/Xe1: native Xe-HPG SG8 BF16 DPAS replacement (all 32 SG8 groups compute; no 2-D block IO).
// Each query head is split into 4 SG8 groups, each owning 32 dims: partial QK scores meet in x_slm,
// softmax is exact over the 16-key tile, and PV writes 32 dims per SG. Staging K/V uses all 256 threads.
// SLM layout: k_slm[dim_block 0..7][key 0..15][word 0..7] (4 KiB),
//             v_slm[key_pair 0..7][dim 0..127] (4 KiB), x_slm[SG 0..31][row 0..7][key 0..15] (16 KiB).
#undef intel_sub_group_bf16_bf16_matrix_mad_k16
__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_block_attn_xmx_bf16(
    global const ushort* restrict q,
    global const ushort* restrict k_ctx,
    global const ushort* restrict v_ctx,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const int causal,
    const float scale
) {
    local uint  k_slm[1024] __attribute__((aligned(64)));
    local uint  v_slm[1024] __attribute__((aligned(64)));
    local float x_slm[32 * 128] __attribute__((aligned(64)));

    const int wg0  = (int)get_group_id(0);
    const int s    = (int)get_group_id(1);
    const int S    = (int)get_num_groups(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tid  = (int)get_local_id(0);

    const int G         = Hq / Hkv;
    const int n_hg      = (G + 7) >> 3;
    const int hkv       = wg0 / n_hg;
    const int head_base = (wg0 - hkv * n_hg) * 8;
    const int gqa_h     = sg >> 2;
    const int dq        = sg & 3;
    const int hvalid    = (head_base + gqa_h) < G;
    const int hq        = hkv * G + head_base + gqa_h;

    const int anchor_pos  = anchor[0];
    const int c_lo_min    = max(0, anchor_pos - (window - 1));
    const int n_ctx_union = max(0, anchor_pos - c_lo_min);
    const int n_tot_union = n_ctx_union + B;
    const int n_tiles_tot = (n_tot_union + 15) >> 4;
    const int tile0       = (int)(((long)s * n_tiles_tot) / S);
    const int tile1       = (int)(((long)(s + 1) * n_tiles_tot) / S);
    const int n_tiles     = tile1 - tile0;

    if (n_tiles <= 0) {
        if (hvalid) {
            for (int r = 0; r < B; ++r) {
                const long base = (long)(r * Hq + hq) * S + s;
                part_o[base * 128 + dq * 32 +  0 + lane] = 0.0f;
                part_o[base * 128 + dq * 32 +  8 + lane] = 0.0f;
                part_o[base * 128 + dq * 32 + 16 + lane] = 0.0f;
                part_o[base * 128 + dq * 32 + 24 + lane] = 0.0f;
                if (dq == 0 && lane == 0) {
                    part_ml[base * 2]     = -FLT_MAX;
                    part_ml[base * 2 + 1] = 0.0f;
                }
            }
        }
        return;
    }

    int8 q0 = (int8)(0), q1 = (int8)(0);
    if (hvalid) {
        #define Q4DF_DG2_LOAD_Q(R, QA, QB, C) if ((R) < B) { \
            global const uint* _qr = (global const uint*)(q + ((long)(R) * Hq + hq) * 128 + dq * 32); \
            QA.s##C = (int)_qr[lane]; \
            QB.s##C = (int)_qr[8 + lane]; \
        }
        Q4DF_DG2_LOAD_Q(0, q0, q1, 0) Q4DF_DG2_LOAD_Q(1, q0, q1, 1)
        Q4DF_DG2_LOAD_Q(2, q0, q1, 2) Q4DF_DG2_LOAD_Q(3, q0, q1, 3)
        Q4DF_DG2_LOAD_Q(4, q0, q1, 4) Q4DF_DG2_LOAD_Q(5, q0, q1, 5)
        Q4DF_DG2_LOAD_Q(6, q0, q1, 6) Q4DF_DG2_LOAD_Q(7, q0, q1, 7)
        #undef Q4DF_DG2_LOAD_Q
    }

    const int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
    const float LOG2E = 1.4426950408889634f;
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    #pragma unroll 1
    for (int i = 0; i < n_tiles; ++i) {
        const int ti = tile0 + i;
        if (i > 0) barrier(CLK_LOCAL_MEM_FENCE);

        // K stage: 16 threads per key, 8 bf16 dims (16 B) each.
        {
            const int key = tid >> 4;
            const int chunk = tid & 15;
            const int u = (ti << 4) + key;
            uint4 kv = (uint4)(0u);
            if (u < n_tot_union) {
                global const ushort* kp = q4df_kv_row_ptr(u, c_lo_min, n_ctx_union, ring_cap, ring_mask,
                                                          Hkv, hkv, k_ctx, k_blk);
                kv = *((global const uint4*)(kp + chunk * 8));
            }
            const int db = chunk >> 1;
            const int hf = chunk & 1;
            local uint* kd = k_slm + db * 128 + key * 8 + hf * 4;
            kd[0] = kv.x; kd[1] = kv.y; kd[2] = kv.z; kd[3] = kv.w;
        }
        // V stage: 32 threads per key pair, 4 dims each, packed [key_pair][dim].
        {
            const int w = tid >> 5;
            const int chunk = tid & 31;
            const int u0 = (ti << 4) + 2 * w;
            const int u1 = u0 + 1;
            uint2 va = (uint2)(0u), vb = (uint2)(0u);
            if (u0 < n_tot_union) {
                global const ushort* vp = q4df_kv_row_ptr(u0, c_lo_min, n_ctx_union, ring_cap, ring_mask,
                                                           Hkv, hkv, v_ctx, v_blk);
                va = *((global const uint2*)(vp + chunk * 4));
            }
            if (u1 < n_tot_union) {
                global const ushort* vp = q4df_kv_row_ptr(u1, c_lo_min, n_ctx_union, ring_cap, ring_mask,
                                                           Hkv, hkv, v_ctx, v_blk);
                vb = *((global const uint2*)(vp + chunk * 4));
            }
            uint4 out;
            out.x = (va.x & 0xFFFFu) | ((vb.x & 0xFFFFu) << 16);
            out.y = (va.x >> 16)     | (vb.x & 0xFFFF0000u);
            out.z = (va.y & 0xFFFFu) | ((vb.y & 0xFFFFu) << 16);
            out.w = (va.y >> 16)     | (vb.y & 0xFFFF0000u);
            local uint* vd = v_slm + w * 128 + chunk * 4;
            vd[0] = out.x; vd[1] = out.y; vd[2] = out.z; vd[3] = out.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 sc0 = (float8)(0.0f), sc1 = (float8)(0.0f);
        if (hvalid) {
            #define Q4DF_DG2_QK(DB, QA) { \
                const int _db = dq * 2 + (DB); \
                const int8 _b0 = as_int8(vload8(0, k_slm + _db * 128 + lane * 8)); \
                const int8 _b1 = as_int8(vload8(0, k_slm + _db * 128 + (8 + lane) * 8)); \
                sc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(QA, _b0, sc0); \
                sc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(QA, _b1, sc1); \
            }
            Q4DF_DG2_QK(0, q0) Q4DF_DG2_QK(1, q1)
            #undef Q4DF_DG2_QK
            local float* xs = x_slm + sg * 128;
            #define Q4DF_DG2_STORE_PARTIAL(R) { \
                xs[(R) * 16 + lane] = sc0.s##R; \
                xs[(R) * 16 + 8 + lane] = sc1.s##R; \
            }
            Q4DF_DG2_STORE_PARTIAL(0) Q4DF_DG2_STORE_PARTIAL(1)
            Q4DF_DG2_STORE_PARTIAL(2) Q4DF_DG2_STORE_PARTIAL(3)
            Q4DF_DG2_STORE_PARTIAL(4) Q4DF_DG2_STORE_PARTIAL(5)
            Q4DF_DG2_STORE_PARTIAL(6) Q4DF_DG2_STORE_PARTIAL(7)
            #undef Q4DF_DG2_STORE_PARTIAL
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (hvalid) {
            const int head_slot = gqa_h * 4;
            const local float* xs0 = x_slm + (head_slot + 0) * 128;
            const local float* xs1 = x_slm + (head_slot + 1) * 128;
            const local float* xs2 = x_slm + (head_slot + 2) * 128;
            const local float* xs3 = x_slm + (head_slot + 3) * 128;
            const uint am0 = q4df_xmx_key_mask((ti << 4) + lane, c_lo_min, n_ctx_union, n_tot_union,
                                               anchor_pos, B, window, causal);
            const uint am1 = q4df_xmx_key_mask((ti << 4) + 8 + lane, c_lo_min, n_ctx_union, n_tot_union,
                                               anchor_pos, B, window, causal);
            const int src0 = (2 * lane) & 7;
            const int src1 = (2 * lane + 1) & 7;
            const int high_half = lane >> 2;
            int8 ap = (int8)(0);
            #define Q4DF_DG2_SOFTMAX_ROW(R) { \
                const int _o = (R) * 16 + lane; \
                float _a0 = xs0[_o] + xs1[_o] + xs2[_o] + xs3[_o]; \
                float _a1 = xs0[_o + 8] + xs1[_o + 8] + xs2[_o + 8] + xs3[_o + 8]; \
                _a0 = ((am0 >> (R)) & 1u) ? (_a0 * scale) : -1e30f; \
                _a1 = ((am1 >> (R)) & 1u) ? (_a1 * scale) : -1e30f; \
                const float _mx = sub_group_reduce_max(fmax(_a0, _a1)); \
                const float _old = m_max.s##R; \
                const float _nm = fmax(_old, _mx); \
                const float _al = (_nm > _old) ? native_exp2((_old - _nm) * LOG2E) : 1.0f; \
                m_max.s##R = _nm; \
                const float _p0 = native_exp2((_a0 - _nm) * LOG2E); \
                const float _p1 = native_exp2((_a1 - _nm) * LOG2E); \
                const float _sum = sub_group_reduce_add(_p0 + _p1); \
                lp.s##R = lp.s##R * _al + _sum; \
                o0.s##R *= _al; o1.s##R *= _al; o2.s##R *= _al; o3.s##R *= _al; \
                const float _c00 = sub_group_shuffle(_p0, (uint)src0); \
                const float _c01 = sub_group_shuffle(_p1, (uint)src0); \
                const float _c10 = sub_group_shuffle(_p0, (uint)src1); \
                const float _c11 = sub_group_shuffle(_p1, (uint)src1); \
                const float _k0 = high_half ? _c01 : _c00; \
                const float _k1 = high_half ? _c11 : _c10; \
                ap.s##R = (int)((uint)q4df_f32_to_bf16(_k0) | ((uint)q4df_f32_to_bf16(_k1) << 16)); \
            }
            Q4DF_DG2_SOFTMAX_ROW(0) Q4DF_DG2_SOFTMAX_ROW(1)
            Q4DF_DG2_SOFTMAX_ROW(2) Q4DF_DG2_SOFTMAX_ROW(3)
            Q4DF_DG2_SOFTMAX_ROW(4) Q4DF_DG2_SOFTMAX_ROW(5)
            Q4DF_DG2_SOFTMAX_ROW(6) Q4DF_DG2_SOFTMAX_ROW(7)
            #undef Q4DF_DG2_SOFTMAX_ROW
            #define Q4DF_DG2_LOAD_VB(DIM, BV) { \
                BV.s0 = (int)v_slm[0 * 128 + (DIM)]; BV.s1 = (int)v_slm[1 * 128 + (DIM)]; \
                BV.s2 = (int)v_slm[2 * 128 + (DIM)]; BV.s3 = (int)v_slm[3 * 128 + (DIM)]; \
                BV.s4 = (int)v_slm[4 * 128 + (DIM)]; BV.s5 = (int)v_slm[5 * 128 + (DIM)]; \
                BV.s6 = (int)v_slm[6 * 128 + (DIM)]; BV.s7 = (int)v_slm[7 * 128 + (DIM)]; \
            }
            #define Q4DF_DG2_PV(G, OG) { \
                const int _dim = dq * 32 + (G) * 8 + lane; \
                int8 _bv; \
                Q4DF_DG2_LOAD_VB(_dim, _bv) \
                OG = intel_sub_group_bf16_bf16_matrix_mad_k16(ap, _bv, OG); \
            }
            Q4DF_DG2_PV(0, o0) Q4DF_DG2_PV(1, o1) Q4DF_DG2_PV(2, o2) Q4DF_DG2_PV(3, o3)
            #undef Q4DF_DG2_PV
            #undef Q4DF_DG2_LOAD_VB
        }
    }

    if (hvalid) {
        #define Q4DF_DG2_STORE_OUT(R) if ((R) < B) { \
            const long _base = (long)((R) * Hq + hq) * S + s; \
            const int _d0 = dq * 32 + lane; \
            part_o[_base * 128 + _d0 +  0] = o0.s##R; \
            part_o[_base * 128 + _d0 +  8] = o1.s##R; \
            part_o[_base * 128 + _d0 + 16] = o2.s##R; \
            part_o[_base * 128 + _d0 + 24] = o3.s##R; \
            if (dq == 0 && lane == 0) { \
                part_ml[_base * 2]     = (lp.s##R > 0.0f) ? m_max.s##R : -FLT_MAX; \
                part_ml[_base * 2 + 1] = lp.s##R; \
            } \
        }
        Q4DF_DG2_STORE_OUT(0) Q4DF_DG2_STORE_OUT(1)
        Q4DF_DG2_STORE_OUT(2) Q4DF_DG2_STORE_OUT(3)
        Q4DF_DG2_STORE_OUT(4) Q4DF_DG2_STORE_OUT(5)
        Q4DF_DG2_STORE_OUT(6) Q4DF_DG2_STORE_OUT(7)
        #undef Q4DF_DG2_STORE_OUT
    }
}
#else
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_block_attn_xmx_bf16(
    global const ushort* restrict q,
    global const ushort* restrict k_ctx,
    global const ushort* restrict v_ctx,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,  // [2] {anchor_pos, anchor_tok}
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const int causal,
    const float scale
) {
    local uint  k_slm[2 * Q4DF_XMX_KT] __attribute__((aligned(64))); // 8 KiB
    local uint  v_slm[2 * Q4DF_XMX_VT] __attribute__((aligned(64))); // 8 KiB
    local float x_slm[2 * Q4DF_XMX_XT] __attribute__((aligned(64))); // 16 KiB

    const int wg0  = (int)get_group_id(0);
    const int s    = (int)get_group_id(1);
    const int S    = (int)get_num_groups(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int G         = Hq / Hkv;
    const int n_hg      = (G + 7) >> 3;
    const int hkv       = wg0 / n_hg;
    const int head_base = (wg0 - hkv * n_hg) * 8;
    const int gqa_h     = sg >> 1;
    const int dh        = sg & 1;
    const int hvalid    = (head_base + gqa_h) < G;
    const int hq        = hkv * G + head_base + gqa_h;

    const int anchor_pos  = anchor[0];
    const int c_lo_min    = max(0, anchor_pos - (window - 1));
    const int n_ctx_union = max(0, anchor_pos - c_lo_min);
    const int n_tot_union = n_ctx_union + B;
    const int n_tiles_tot = (n_tot_union + 15) >> 4;
    const int tile0       = (int)(((long)s * n_tiles_tot) / S);
    const int tile1       = (int)(((long)(s + 1) * n_tiles_tot) / S);
    const int n_tiles     = tile1 - tile0;

    if (n_tiles <= 0) {
        if (hvalid) {
            for (int r = 0; r < B; ++r) {
                const long base = (long)(r * Hq + hq) * S + s;
                intel_sub_group_block_write4((global uint*)(part_o + base * 128 + dh * 64), (uint4)(0u));
                if (dh == 0 && lane == 0) {
                    part_ml[base * 2]     = -FLT_MAX;
                    part_ml[base * 2 + 1] = 0.0f;
                }
            }
        }
        return;
    }

    // Load Q (B <= 8 rows x this SG's 64 dims) into DPAS A operands q0..q3 (raw BF16; scale applied in FP32).
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    if (hvalid) {
        #define Q4DF_LOAD_Q(R) if ((R) < B) { \
            const ushort4 _qv = intel_sub_group_block_read_us4(q + ((long)(R) * Hq + hq) * 128 + dh * 64); \
            q0.s##R = (short)_qv.s0; q1.s##R = (short)_qv.s1; \
            q2.s##R = (short)_qv.s2; q3.s##R = (short)_qv.s3; \
        }
        Q4DF_LOAD_Q(0) Q4DF_LOAD_Q(1) Q4DF_LOAD_Q(2) Q4DF_LOAD_Q(3)
        Q4DF_LOAD_Q(4) Q4DF_LOAD_Q(5) Q4DF_LOAD_Q(6) Q4DF_LOAD_Q(7)
        #undef Q4DF_LOAD_Q
    }

    // Shared 8-GRF staging registers: SGs 0..7 stage K (uint8); SGs 8..15 stage V (ushort8 pair).
    const int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
    uint4 st0 = (uint4)(0u), st1 = (uint4)(0u);
    const int vp = sg - 8;

    #define Q4DF_LOAD_K(TI) { \
        const int _u = ((TI) << 4) + lane; \
        if (_u < n_tot_union) { \
            global const ushort* _kp = q4df_kv_row_ptr(_u, c_lo_min, n_ctx_union, ring_cap, ring_mask, Hkv, hkv, k_ctx, k_blk); \
            const uint8 _kr = vload8(0, (global const uint*)(_kp + sg * 16)); \
            st0 = _kr.lo; st1 = _kr.hi; \
        } else { \
            st0 = (uint4)(0u); st1 = (uint4)(0u); \
        } \
    }
    #define Q4DF_STORE_K(BUF) { \
        intel_sub_group_block_write8(k_slm + (BUF) * Q4DF_XMX_KT + sg * 128, (uint8)(st0, st1)); \
    }
    #define Q4DF_LOAD_V(TI) { \
        const int _ua = ((TI) << 4) + (vp << 1); \
        const int _ub = _ua + 1; \
        const ushort8 _va = (_ua < n_tot_union) \
            ? intel_sub_group_block_read_us8(q4df_kv_row_ptr(_ua, c_lo_min, n_ctx_union, ring_cap, ring_mask, Hkv, hkv, v_ctx, v_blk)) \
            : (ushort8)(0); \
        const ushort8 _vb = (_ub < n_tot_union) \
            ? intel_sub_group_block_read_us8(q4df_kv_row_ptr(_ub, c_lo_min, n_ctx_union, ring_cap, ring_mask, Hkv, hkv, v_ctx, v_blk)) \
            : (ushort8)(0); \
        st0 = as_uint4(_va); st1 = as_uint4(_vb); \
    }
    #define Q4DF_STORE_V(BUF) { \
        local uint* _vs = v_slm + (BUF) * Q4DF_XMX_VT + vp * 16; \
        const ushort8 _va = as_ushort8(st0); \
        const ushort8 _vb = as_ushort8(st1); \
        intel_sub_group_block_write(_vs +   0, as_uint((ushort2)(_va.s0, _vb.s0))); \
        intel_sub_group_block_write(_vs + 128, as_uint((ushort2)(_va.s1, _vb.s1))); \
        intel_sub_group_block_write(_vs + 256, as_uint((ushort2)(_va.s2, _vb.s2))); \
        intel_sub_group_block_write(_vs + 384, as_uint((ushort2)(_va.s3, _vb.s3))); \
        intel_sub_group_block_write(_vs + 512, as_uint((ushort2)(_va.s4, _vb.s4))); \
        intel_sub_group_block_write(_vs + 640, as_uint((ushort2)(_va.s5, _vb.s5))); \
        intel_sub_group_block_write(_vs + 768, as_uint((ushort2)(_va.s6, _vb.s6))); \
        intel_sub_group_block_write(_vs + 896, as_uint((ushort2)(_va.s7, _vb.s7))); \
    }

    // Prologue: K(tile0), K(tile0+1), V(tile0) into SLM; K(tile0+2) and V(tile0+1) in flight.
    if (sg < 8) {
        Q4DF_LOAD_K(tile0);
        Q4DF_STORE_K(0);
        if (tile0 + 1 < tile1) {
            Q4DF_LOAD_K(tile0 + 1);
            Q4DF_STORE_K(1);
        }
        if (tile0 + 2 < tile1) {
            Q4DF_LOAD_K(tile0 + 2);
        }
    } else {
        Q4DF_LOAD_V(tile0);
        Q4DF_STORE_V(0);
        if (tile0 + 1 < tile1) {
            Q4DF_LOAD_V(tile0 + 1);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float LOG2E = 1.4426950408889634f;
    const uint inv_rows = (0xFFu << B) & 0xFFu;
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    local const uint* kqp = k_slm + dh * 512;
    local const uint* vqp = v_slm + dh * 512;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);

    #pragma unroll 1
    for (int i = 0; i < n_tiles; ++i) {
        const int ti  = tile0 + i;
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * Q4DF_XMX_KT;
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb +   0)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 256)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 384)), sc);
            intel_sub_group_block_write8(xwp + cur * Q4DF_XMX_XT, as_uint8(sc));
        }
        // Tile i: partial QK scores visible and k_slm[cur] reads complete.
        // Tile i-1: v_slm[cur^1] reads and x_slm[cur^1] reads complete.
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < 8) {
            if (ti + 2 < tile1) Q4DF_STORE_K(cur);
            if (ti + 3 < tile1) Q4DF_LOAD_K(ti + 3);
        } else {
            if (ti + 1 < tile1) Q4DF_STORE_V(cur ^ 1);
            if (ti + 2 < tile1) Q4DF_LOAD_V(ti + 2);
        }

        if (hvalid) {
            sc = (sc + as_float8(intel_sub_group_block_read8(xrp + cur * Q4DF_XMX_XT))) * scale;
            const uint am = q4df_xmx_key_mask((ti << 4) + lane, c_lo_min, n_ctx_union, n_tot_union,
                                              anchor_pos, B, window, causal);
            if (sub_group_ballot((am | inv_rows) != 0xFFu).x != 0u) {
                #define Q4DF_MASK_ROW(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
                Q4DF_MASK_ROW(0) Q4DF_MASK_ROW(1) Q4DF_MASK_ROW(2) Q4DF_MASK_ROW(3)
                Q4DF_MASK_ROW(4) Q4DF_MASK_ROW(5) Q4DF_MASK_ROW(6) Q4DF_MASK_ROW(7)
                #undef Q4DF_MASK_ROW
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                lp *= al;
            }
            const float8 p = native_exp2((sc - m_max) * LOG2E);
            lp += p;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p));
            local const uint* vb = vqp + cur * Q4DF_XMX_VT;
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb +   0)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 128)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 256)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 384)), o3);
        }
    }
    #undef Q4DF_STORE_V
    #undef Q4DF_LOAD_V
    #undef Q4DF_STORE_K
    #undef Q4DF_LOAD_K

    if (hvalid) {
        #define Q4DF_STORE_PART(R) if ((R) < B) { \
            const float _lr = sub_group_reduce_add(lp.s##R); \
            const long _base = (long)((R) * Hq + hq) * S + s; \
            intel_sub_group_block_write4((global uint*)(part_o + _base * 128 + dh * 64), \
                                         as_uint4((float4)(o0.s##R, o1.s##R, o2.s##R, o3.s##R))); \
            if (dh == 0 && lane == 0) { \
                part_ml[_base * 2]     = (_lr > 0.0f) ? m_max.s##R : -FLT_MAX; \
                part_ml[_base * 2 + 1] = _lr; \
            } \
        }
        Q4DF_STORE_PART(0) Q4DF_STORE_PART(1) Q4DF_STORE_PART(2) Q4DF_STORE_PART(3)
        Q4DF_STORE_PART(4) Q4DF_STORE_PART(5) Q4DF_STORE_PART(6) Q4DF_STORE_PART(7)
        #undef Q4DF_STORE_PART
    }
}
#endif
#endif // QWEN4_DFLASH2_DECODE128_ONLY
#if defined(XE_TARGET_DG2)
#define intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c) dg2_dpas_bf16_k16((a), (b), (c))
#endif

// 2c. 16-row sibling of q4df_block_attn_xmx_bf16 (DSpine / DFlash block rows B in 1..16). Same grid, same split-KV
//     partial layout, same 32 KiB SLM; the 8-row kernel stays the default for B <= 8.
//       - QK: as in the 8-row kernel, SG pair (dh = 0, 1) splits the 128 dims. Each SG runs the DPAS of rows 0..7
//         (q0..q3) and, when B > 8, rows 8..15 (q4..q7) on the same K tile: one K pass for 16 rows.
//       - Softmax and PV: SG dh finishes rows 8*dh .. 8*dh+7 over all 128 dims (o0..o7). It sends its partner the
//         partial scores of the partner's rows through x_slm (128 floats per SG, as before) and keeps its own.
//       - For B <= 8, SG dh = 0 issues exactly the 8-row kernel's operations for rows 0..7 (same bits), and
//         SG dh = 1 only supplies the upper-dim partial scores. XE_DF_B16=1 uses this as an exact A/B control.
//     inv_rows is the 16-bit mask of rows >= B. The 8-row form (0xFFu << B) & 0xFFu is 0 at B = 16, so with the
//     16-bit key mask every tile would fail the fast-path ballot and take the masked path (same bits, ~2x cost).
//     kv_i8 = 1 (q4df_block_attn_xmx_m16_i8kv): context rows are INT8 with one FP32 scale per (slot, kv head),
//     dequantized to BF16 while staging into SLM. Block rows stay BF16.
inline uint q4df_inv_rows16(const int B) {
    return (0xFFFFu << B) & 0xFFFFu;
}

inline long q4df_kv_ring_slot(const int pos, const int ring_cap, const int ring_mask) {
    return (long)(ring_mask ? (pos & ring_mask) : (pos % ring_cap));
}

inline ushort q4df_i8_bf16(const char c, const float s) {
    return q4df_f32_to_bf16((float)c * s);
}

inline uint q4df_i8x2_bf16(const char a, const char b, const float s) {
    return (uint)q4df_i8_bf16(a, s) | ((uint)q4df_i8_bf16(b, s) << 16);
}

__attribute__((always_inline))
inline void q4df_block_attn_m16_body(
    global const ushort* restrict q,
    global const ushort* k_ctx,          // BF16 ring (kv_i8 == 0)
    global const ushort* v_ctx,
    global const char*   k_ctx8,         // INT8 ring (kv_i8 == 1)
    global const char*   v_ctx8,
    global const float*  k_sc,           // FP32 [ring_cap, Hkv] (kv_i8 == 1)
    global const float*  v_sc,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const int causal,
    global const uint*   open_key_mask,  // [1] when use_open_mask == 1
    const int use_open_mask,
    const float scale,
    const int kv_i8,
    local uint*  k_slm,
    local uint*  v_slm,
    local float* x_slm
) {
    const int wg0  = (int)get_group_id(0);
    const int s    = (int)get_group_id(1);
    const int S    = (int)get_num_groups(1);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int G         = Hq / Hkv;
    const int n_hg      = (G + 7) >> 3;
    const int hkv       = wg0 / n_hg;
    const int head_base = (wg0 - hkv * n_hg) * 8;
    const int gqa_h     = sg >> 1;
    const int dh        = sg & 1;
    const int hvalid    = (head_base + gqa_h) < G;
    const int hq        = hkv * G + head_base + gqa_h;
    const int has_hi    = B > 8;
    const int rb        = dh << 3;            // first block row this SG finishes
    const int owns      = hvalid && rb < B;   // SG dh = 1 owns rows 8..15 only when B > 8

    const int anchor_pos  = anchor[0];
    const uint open_mask  = use_open_mask ? open_key_mask[0] : 0u;
    const int c_lo_min    = max(0, anchor_pos - (use_open_mask ? window : (window - 1)));
    const int n_ctx_union = max(0, anchor_pos - c_lo_min);
    const int n_tot_union = n_ctx_union + B;
    const int n_tiles_tot = (n_tot_union + 15) >> 4;
    const int tile0       = (int)(((long)s * n_tiles_tot) / S);
    const int tile1       = (int)(((long)(s + 1) * n_tiles_tot) / S);
    const int n_tiles     = tile1 - tile0;

    if (n_tiles <= 0) {
        if (owns) {
            for (int r = rb; r < min(B, rb + 8); ++r) {
                const long base = (long)(r * Hq + hq) * S + s;
                intel_sub_group_block_write8((global uint*)(part_o + base * 128), (uint8)(0u));
                if (lane == 0) {
                    part_ml[base * 2]     = -FLT_MAX;
                    part_ml[base * 2 + 1] = 0.0f;
                }
            }
        }
        return;
    }

    // Q rows 0..7 -> q0..q3, rows 8..15 -> q4..q7 (this SG's 64 dims; raw BF16, scale applied in FP32).
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define Q4DF_M16_LOAD_Q(R, QA, QB, QC, QD, C) if ((R) < B) { \
            const ushort4 _qv = intel_sub_group_block_read_us4(q + ((long)(R) * Hq + hq) * 128 + dh * 64); \
            QA.s##C = (short)_qv.s0; QB.s##C = (short)_qv.s1; \
            QC.s##C = (short)_qv.s2; QD.s##C = (short)_qv.s3; \
        }
        Q4DF_M16_LOAD_Q(0, q0, q1, q2, q3, 0) Q4DF_M16_LOAD_Q(1, q0, q1, q2, q3, 1)
        Q4DF_M16_LOAD_Q(2, q0, q1, q2, q3, 2) Q4DF_M16_LOAD_Q(3, q0, q1, q2, q3, 3)
        Q4DF_M16_LOAD_Q(4, q0, q1, q2, q3, 4) Q4DF_M16_LOAD_Q(5, q0, q1, q2, q3, 5)
        Q4DF_M16_LOAD_Q(6, q0, q1, q2, q3, 6) Q4DF_M16_LOAD_Q(7, q0, q1, q2, q3, 7)
        Q4DF_M16_LOAD_Q(8, q4, q5, q6, q7, 0) Q4DF_M16_LOAD_Q(9, q4, q5, q6, q7, 1)
        Q4DF_M16_LOAD_Q(10, q4, q5, q6, q7, 2) Q4DF_M16_LOAD_Q(11, q4, q5, q6, q7, 3)
        Q4DF_M16_LOAD_Q(12, q4, q5, q6, q7, 4) Q4DF_M16_LOAD_Q(13, q4, q5, q6, q7, 5)
        Q4DF_M16_LOAD_Q(14, q4, q5, q6, q7, 6) Q4DF_M16_LOAD_Q(15, q4, q5, q6, q7, 7)
        #undef Q4DF_M16_LOAD_Q
    }

    const int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
    uint4 st0 = (uint4)(0u), st1 = (uint4)(0u);
    const int vp = sg - 8;

    #define Q4DF_M16_LOAD_K(TI) { \
        const int _u = ((TI) << 4) + lane; \
        if (_u < n_tot_union) { \
            if (kv_i8 && _u < n_ctx_union) { \
                const long _sl = q4df_kv_ring_slot(c_lo_min + _u, ring_cap, ring_mask) * Hkv + hkv; \
                const char16 _c = vload16(0, k_ctx8 + _sl * 128 + sg * 16); \
                const float _s = k_sc[_sl]; \
                st0 = (uint4)(q4df_i8x2_bf16(_c.s0, _c.s1, _s), q4df_i8x2_bf16(_c.s2, _c.s3, _s), \
                              q4df_i8x2_bf16(_c.s4, _c.s5, _s), q4df_i8x2_bf16(_c.s6, _c.s7, _s)); \
                st1 = (uint4)(q4df_i8x2_bf16(_c.s8, _c.s9, _s), q4df_i8x2_bf16(_c.sa, _c.sb, _s), \
                              q4df_i8x2_bf16(_c.sc, _c.sd, _s), q4df_i8x2_bf16(_c.se, _c.sf, _s)); \
            } else { \
                global const ushort* _kp = q4df_kv_row_ptr(_u, c_lo_min, n_ctx_union, ring_cap, ring_mask, Hkv, hkv, k_ctx, k_blk); \
                const uint8 _kr = vload8(0, (global const uint*)(_kp + sg * 16)); \
                st0 = _kr.lo; st1 = _kr.hi; \
            } \
        } else { \
            st0 = (uint4)(0u); st1 = (uint4)(0u); \
        } \
    }
    #define Q4DF_M16_STORE_K(BUF) { \
        intel_sub_group_block_write8(k_slm + (BUF) * Q4DF_XMX_KT + sg * 128, (uint8)(st0, st1)); \
    }
    #define Q4DF_M16_V_ROW(U, DST) { \
        if ((U) >= n_tot_union) { \
            DST = (ushort8)(0); \
        } else if (kv_i8 && (U) < n_ctx_union) { \
            const long _sl = q4df_kv_ring_slot(c_lo_min + (U), ring_cap, ring_mask) * Hkv + hkv; \
            const char8 _c = as_char8(intel_sub_group_block_read_uc8((global const uchar*)(v_ctx8 + _sl * 128))); \
            const float _s = v_sc[_sl]; \
            DST = (ushort8)(q4df_i8_bf16(_c.s0, _s), q4df_i8_bf16(_c.s1, _s), q4df_i8_bf16(_c.s2, _s), \
                            q4df_i8_bf16(_c.s3, _s), q4df_i8_bf16(_c.s4, _s), q4df_i8_bf16(_c.s5, _s), \
                            q4df_i8_bf16(_c.s6, _s), q4df_i8_bf16(_c.s7, _s)); \
        } else { \
            DST = intel_sub_group_block_read_us8(q4df_kv_row_ptr((U), c_lo_min, n_ctx_union, ring_cap, ring_mask, Hkv, hkv, v_ctx, v_blk)); \
        } \
    }
    #define Q4DF_M16_LOAD_V(TI) { \
        const int _ua = ((TI) << 4) + (vp << 1); \
        ushort8 _va, _vb; \
        Q4DF_M16_V_ROW(_ua, _va) \
        Q4DF_M16_V_ROW(_ua + 1, _vb) \
        st0 = as_uint4(_va); st1 = as_uint4(_vb); \
    }
    #define Q4DF_M16_STORE_V(BUF) { \
        local uint* _vs = v_slm + (BUF) * Q4DF_XMX_VT + vp * 16; \
        const ushort8 _va = as_ushort8(st0); \
        const ushort8 _vb = as_ushort8(st1); \
        intel_sub_group_block_write(_vs +   0, as_uint((ushort2)(_va.s0, _vb.s0))); \
        intel_sub_group_block_write(_vs + 128, as_uint((ushort2)(_va.s1, _vb.s1))); \
        intel_sub_group_block_write(_vs + 256, as_uint((ushort2)(_va.s2, _vb.s2))); \
        intel_sub_group_block_write(_vs + 384, as_uint((ushort2)(_va.s3, _vb.s3))); \
        intel_sub_group_block_write(_vs + 512, as_uint((ushort2)(_va.s4, _vb.s4))); \
        intel_sub_group_block_write(_vs + 640, as_uint((ushort2)(_va.s5, _vb.s5))); \
        intel_sub_group_block_write(_vs + 768, as_uint((ushort2)(_va.s6, _vb.s6))); \
        intel_sub_group_block_write(_vs + 896, as_uint((ushort2)(_va.s7, _vb.s7))); \
    }

    if (sg < 8) {
        Q4DF_M16_LOAD_K(tile0);
        Q4DF_M16_STORE_K(0);
        if (tile0 + 1 < tile1) {
            Q4DF_M16_LOAD_K(tile0 + 1);
            Q4DF_M16_STORE_K(1);
        }
        if (tile0 + 2 < tile1) {
            Q4DF_M16_LOAD_K(tile0 + 2);
        }
    } else {
        Q4DF_M16_LOAD_V(tile0);
        Q4DF_M16_STORE_V(0);
        if (tile0 + 1 < tile1) {
            Q4DF_M16_LOAD_V(tile0 + 1);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float LOG2E = 1.4426950408889634f;
    const uint my_inv = (q4df_inv_rows16(B) >> rb) & 0xFFu;
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    local const uint* kqp = k_slm + dh * 512;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);

    #pragma unroll 1
    for (int i = 0; i < n_tiles; ++i) {
        const int ti  = tile0 + i;
        const int cur = i & 1;
        float8 sc_lo = (float8)(0.0f);
        float8 sc_hi = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * Q4DF_XMX_KT;
            #define Q4DF_M16_QK(J, QL, QH) { \
                const int8 _b = as_int8(intel_sub_group_block_read8(kb + (J) * 128)); \
                sc_lo = intel_sub_group_bf16_bf16_matrix_mad_k16(QL, _b, sc_lo); \
                if (has_hi) sc_hi = intel_sub_group_bf16_bf16_matrix_mad_k16(QH, _b, sc_hi); \
            }
            Q4DF_M16_QK(0, q0, q4) Q4DF_M16_QK(1, q1, q5) Q4DF_M16_QK(2, q2, q6) Q4DF_M16_QK(3, q3, q7)
            #undef Q4DF_M16_QK
            // The partner finishes the other 8 rows: hand it this SG's half-dim partial of those rows.
            if (dh == 0) {
                if (has_hi) intel_sub_group_block_write8(xwp + cur * Q4DF_XMX_XT, as_uint8(sc_hi));
            } else {
                intel_sub_group_block_write8(xwp + cur * Q4DF_XMX_XT, as_uint8(sc_lo));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < 8) {
            if (ti + 2 < tile1) Q4DF_M16_STORE_K(cur);
            if (ti + 3 < tile1) Q4DF_M16_LOAD_K(ti + 3);
        } else {
            if (ti + 1 < tile1) Q4DF_M16_STORE_V(cur ^ 1);
            if (ti + 2 < tile1) Q4DF_M16_LOAD_V(ti + 2);
        }

        if (owns) {
            float8 sc = dh ? sc_hi : sc_lo;
            sc = (sc + as_float8(intel_sub_group_block_read8(xrp + cur * Q4DF_XMX_XT))) * scale;
            const uint km_full = use_open_mask
                ? q4df_xmx_open_key_mask((ti << 4) + lane, n_ctx_union, n_tot_union, B, open_mask)
                : q4df_xmx_key_mask((ti << 4) + lane, c_lo_min, n_ctx_union, n_tot_union,
                                    anchor_pos, B, window, causal);
            const uint am = (km_full >> rb) & 0xFFu;
            if (sub_group_ballot((am | my_inv) != 0xFFu).x != 0u) {
                #define Q4DF_M16_MASK_ROW(R) sc.s##R = ((am >> (R)) & 1u) ? sc.s##R : -1e30f;
                Q4DF_M16_MASK_ROW(0) Q4DF_M16_MASK_ROW(1) Q4DF_M16_MASK_ROW(2) Q4DF_M16_MASK_ROW(3)
                Q4DF_M16_MASK_ROW(4) Q4DF_M16_MASK_ROW(5) Q4DF_M16_MASK_ROW(6) Q4DF_M16_MASK_ROW(7)
                #undef Q4DF_M16_MASK_ROW
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2((sc - m_max) * LOG2E);
            lp += p;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p));
            local const uint* vb = v_slm + cur * Q4DF_XMX_VT;
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb +   0)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 128)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 256)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 384)), o3);
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 512)), o4);
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 640)), o5);
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 768)), o6);
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb + 896)), o7);
        }
    }
    #undef Q4DF_M16_STORE_V
    #undef Q4DF_M16_LOAD_V
    #undef Q4DF_M16_V_ROW
    #undef Q4DF_M16_STORE_K
    #undef Q4DF_M16_LOAD_K

    if (owns) {
        #define Q4DF_M16_STORE_PART(R) if (rb + (R) < B) { \
            const float _lr = sub_group_reduce_add(lp.s##R); \
            const long _base = (long)((rb + (R)) * Hq + hq) * S + s; \
            intel_sub_group_block_write8((global uint*)(part_o + _base * 128), \
                as_uint8((float8)(o0.s##R, o1.s##R, o2.s##R, o3.s##R, o4.s##R, o5.s##R, o6.s##R, o7.s##R))); \
            if (lane == 0) { \
                part_ml[_base * 2]     = (_lr > 0.0f) ? m_max.s##R : -FLT_MAX; \
                part_ml[_base * 2 + 1] = _lr; \
            } \
        }
        Q4DF_M16_STORE_PART(0) Q4DF_M16_STORE_PART(1) Q4DF_M16_STORE_PART(2) Q4DF_M16_STORE_PART(3)
        Q4DF_M16_STORE_PART(4) Q4DF_M16_STORE_PART(5) Q4DF_M16_STORE_PART(6) Q4DF_M16_STORE_PART(7)
        #undef Q4DF_M16_STORE_PART
    }
}

#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_block_attn_xmx_m16_bf16(
    global const ushort* restrict q,
    global const ushort* restrict k_ctx,
    global const ushort* restrict v_ctx,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,  // [2] {anchor_pos, anchor_tok}
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const int causal,
    const float scale
) {
    local uint  k_slm[2 * Q4DF_XMX_KT] __attribute__((aligned(64))); // 8 KiB
    local uint  v_slm[2 * Q4DF_XMX_VT] __attribute__((aligned(64))); // 8 KiB
    local float x_slm[2 * Q4DF_XMX_XT] __attribute__((aligned(64))); // 16 KiB
    q4df_block_attn_m16_body(q, k_ctx, v_ctx, (global const char*)0, (global const char*)0,
                             (global const float*)0, (global const float*)0, k_blk, v_blk, part_o, part_ml, anchor,
                             B, Hq, Hkv, window, ring_cap, causal, (global const uint*)0, 0, scale, 0,
                             k_slm, v_slm, x_slm);
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// k_ctx8 / v_ctx8: INT8 [ring_cap, Hkv, 128]; k_sc / v_sc: FP32 [ring_cap, Hkv] (q4df_ctx_kv_norm_rope_store_dev_i8).
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_block_attn_xmx_m16_i8kv(
    global const ushort* restrict q,
    global const char*   restrict k_ctx8,
    global const char*   restrict v_ctx8,
    global const float*  restrict k_sc,
    global const float*  restrict v_sc,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,  // [2] {anchor_pos, anchor_tok}
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const int causal,
    const float scale
) {
    local uint  k_slm[2 * Q4DF_XMX_KT] __attribute__((aligned(64))); // 8 KiB
    local uint  v_slm[2 * Q4DF_XMX_VT] __attribute__((aligned(64))); // 8 KiB
    local float x_slm[2 * Q4DF_XMX_XT] __attribute__((aligned(64))); // 16 KiB
    q4df_block_attn_m16_body(q, (global const ushort*)0, (global const ushort*)0, k_ctx8, v_ctx8, k_sc, v_sc,
                             k_blk, v_blk, part_o, part_ml, anchor,
                             B, Hq, Hkv, window, ring_cap, causal, (global const uint*)0, 0, scale, 1,
                             k_slm, v_slm, x_slm);
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// XeDraft open-key XMX m16 block attention (BF16 context KV ring). Reads device open_key_mask[0].
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_block_attn_xmx_m16_open_bf16(
    global const ushort* restrict q,
    global const ushort* restrict k_ctx,
    global const ushort* restrict v_ctx,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,        // [2] {anchor_pos, anchor_tok}
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    global const uint*   restrict open_key_mask, // [1] bit j = 1 iff block key j is known or hinted
    const float scale
) {
    local uint  k_slm[2 * Q4DF_XMX_KT] __attribute__((aligned(64))); // 8 KiB
    local uint  v_slm[2 * Q4DF_XMX_VT] __attribute__((aligned(64))); // 8 KiB
    local float x_slm[2 * Q4DF_XMX_XT] __attribute__((aligned(64))); // 16 KiB
    q4df_block_attn_m16_body(q, k_ctx, v_ctx, (global const char*)0, (global const char*)0,
                             (global const float*)0, (global const float*)0, k_blk, v_blk, part_o, part_ml, anchor,
                             B, Hq, Hkv, window, ring_cap, 1, open_key_mask, 1, scale, 0,
                             k_slm, v_slm, x_slm);
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// XeDraft open-key XMX m16 block attention (INT8 context KV ring). Reads device open_key_mask[0].
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_block_attn_xmx_m16_open_i8kv(
    global const ushort* restrict q,
    global const char*   restrict k_ctx8,
    global const char*   restrict v_ctx8,
    global const float*  restrict k_sc,
    global const float*  restrict v_sc,
    global const ushort* restrict k_blk,
    global const ushort* restrict v_blk,
    global float*        restrict part_o,
    global float*        restrict part_ml,
    global const int*    restrict anchor,        // [2] {anchor_pos, anchor_tok}
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    global const uint*   restrict open_key_mask, // [1] bit j = 1 iff block key j is known or hinted
    const float scale
) {
    local uint  k_slm[2 * Q4DF_XMX_KT] __attribute__((aligned(64))); // 8 KiB
    local uint  v_slm[2 * Q4DF_XMX_VT] __attribute__((aligned(64))); // 8 KiB
    local float x_slm[2 * Q4DF_XMX_XT] __attribute__((aligned(64))); // 16 KiB
    q4df_block_attn_m16_body(q, (global const ushort*)0, (global const ushort*)0, k_ctx8, v_ctx8, k_sc, v_sc,
                             k_blk, v_blk, part_o, part_ml, anchor,
                             B, Hq, Hkv, window, ring_cap, 1, open_key_mask, 1, scale, 1,
                             k_slm, v_slm, x_slm);
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// 3. Merge S key-split partials -> attn_out [B, Hq * 128] BF16 (o_proj input layout).
//    Grid: (Hq, B, 1), Local: (16, 1, 1)
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_attn_merge_bf16(
    global const float* restrict part_o,
    global const float* restrict part_ml,
    global ushort*      restrict out,
    const int Hq,
    const int S
) {
    const int hq   = (int)get_group_id(0);
    const int b    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const long base = (long)(b * Hq + hq) * S;
    float mx = -FLT_MAX;
    for (int s = 0; s < S; ++s) {
        if (part_ml[(base + s) * 2 + 1] > 0.0f) mx = fmax(mx, part_ml[(base + s) * 2]);
    }
    float sum = 0.0f;
    float8 acc = (float8)(0.0f);
    for (int s = 0; s < S; ++s) {
        const float ls = part_ml[(base + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = exp(part_ml[(base + s) * 2] - mx);
            sum += ls * w;
            acc += ((global const float8*)(part_o + (base + s) * 128))[lane] * w;
        }
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    acc *= inv;
    uint4 pk;
    pk.x = (uint)q4df_f32_to_bf16(acc.s0) | ((uint)q4df_f32_to_bf16(acc.s1) << 16);
    pk.y = (uint)q4df_f32_to_bf16(acc.s2) | ((uint)q4df_f32_to_bf16(acc.s3) << 16);
    pk.z = (uint)q4df_f32_to_bf16(acc.s4) | ((uint)q4df_f32_to_bf16(acc.s5) << 16);
    pk.w = (uint)q4df_f32_to_bf16(acc.s6) | ((uint)q4df_f32_to_bf16(acc.s7) << 16);
    ((global uint4*)(out + ((long)b * Hq + hq) * 128))[lane] = pk;
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// 4. Block QKV split + plain Q/K RMSNorm + full 128-dim NeoX RoPE (scratch K/V only).
//    qwen3_dflash2.cl dflash2_qkv_norm_rope_bf16 with anchor_pos read from anchor[0]; same expressions in the
//    same order. qkv_in layout: [B, (Hq + 2*Hkv) * 128]. Grid: (Hq + Hkv, B, 1), Local: (64, 1, 1)
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_qkv_norm_rope_bf16(
    global const ushort* restrict qkv_in,   // [B, (Hq + 2*Hkv)*128]
    global const ushort* restrict q_norm_w, // [128] (plain w)
    global const ushort* restrict k_norm_w, // [128] (plain w)
    global const float*  restrict inv_freq, // [64]
    global ushort*       restrict q_out,    // [B, Hq, 128]
    global ushort*       restrict kb_out,   // [B, Hkv, 128]
    global ushort*       restrict vb_out,   // [B, Hkv, 128]
    global const int*    restrict anchor,   // [2] {anchor_pos, anchor_tok}
    const int Hq,
    const int Hkv,
    const float eps
) {
    int h    = (int)get_group_id(0);
    int b    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int pos = anchor[0] + b;
    long row_stride = (long)(Hq + 2 * Hkv) * 128;
    global const ushort* row = qkv_in + (long)b * row_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 128) : (row + (long)(Hq + hk) * 128);
    global const ushort* nw  = is_q ? q_norm_w : k_norm_w;

    float x0 = q4df_bf16(src[lid]);
    float x1 = q4df_bf16(src[lid + 64]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    x0 = q4df_bf16(q4df_f32_to_bf16(x0 * inv_r * q4df_bf16(nw[lid])));
    x1 = q4df_bf16(q4df_f32_to_bf16(x1 * inv_r * q4df_bf16(nw[lid + 64])));

    float angle = (float)pos * inv_freq[lid];
    float cs = cos(angle);
    float sn = sin(angle);
    float y0 = fma(x0, cs, -x1 * sn);
    float y1 = fma(x1, cs,  x0 * sn);

    if (is_q) {
        long qo = ((long)b * Hq + h) * 128;
        q_out[qo + lid]      = q4df_f32_to_bf16(y0);
        q_out[qo + lid + 64] = q4df_f32_to_bf16(y1);
    } else {
        long ko = ((long)b * Hkv + hk) * 128;
        kb_out[ko + lid]      = q4df_f32_to_bf16(y0);
        kb_out[ko + lid + 64] = q4df_f32_to_bf16(y1);
        global const ushort* vs = row + (long)(Hq + Hkv + hk) * 128;
        vb_out[ko + lid]      = vs[lid];
        vb_out[ko + lid + 64] = vs[lid + 64];
    }
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// 5. CandidateSelector edge scorer, all K steps x top_k predecessors x top_k successors in one launch.
//    qwen3_dflash2.cl dflash2_score_all_edges_f32 with anchor_tok read from anchor[1]; same products and the
//    same fma order. Grid: (K, top_k, 1), Local: (16, 1, 1) [1 subgroup = 16 lanes x 16 dims = rank 256]
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_score_all_edges_f32(
    global const ushort* restrict pred_cb,      // [V, 256] BF16
    global const ushort* restrict succ_cb,      // [V, 256] BF16
    global const ushort* restrict hidden_proj,  // [K, 256] BF16
    global const int*    restrict cand_ids,     // [K, top_k]
    global const float*  restrict unary_logits, // [K, top_k]
    global float*        restrict scores_out,   // [K, top_k, top_k]
    global const int*    restrict anchor,       // [2] {anchor_pos, anchor_tok}
    const int top_k
) {
    const int step = (int)get_group_id(0);
    const int p    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (step == 0 && p > 0) return;

    const int prev_tok = (step == 0) ? anchor[1] : cand_ids[(step - 1) * top_k + p];
    global const uint4* pp = (global const uint4*)(pred_cb + (long)prev_tok * 256);
    global const uint4* hp = (global const uint4*)(hidden_proj + (long)step * 256);
    const float8 q0 = q4df_unpack8(pp[lane]) * q4df_unpack8(hp[lane]);
    const float8 q1 = q4df_unpack8(pp[16 + lane]) * q4df_unpack8(hp[16 + lane]);

    const long out_base = ((long)step * top_k + p) * top_k;
    for (int c = 0; c < top_k; ++c) {
        const int cid = cand_ids[step * top_k + c];
        global const uint4* sp = (global const uint4*)(succ_cb + (long)cid * 256);
        const float dot = q4df_fma8(q1, q4df_unpack8(sp[16 + lane]), q4df_fma8(q0, q4df_unpack8(sp[lane]), 0.0f));
        const float edge = sub_group_reduce_add(dot);
        if (lane == 0) {
            scores_out[out_base + c] = unary_logits[step * top_k + c] + edge;
        }
    }
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// =========================================================================
// 6. Exact top-16 in two passes for the candidate selector (selector_top_k <= 16).
//    Same contract as qwen4_topk64_s1/s2: value descending, then index ascending; non-finite logits count
//    as -INF; output slots holding -INF are written as (-INF, 0). Both kernels rank by the same total
//    order, so the first k_out <= 16 entries match qwen4_topk64_s2 bit for bit.
//    A sub-group holds a sorted 16-entry list, entry p in lane p (qwen4_topk64 keeps 4 entries per lane).
//    Comparisons are branch-free (| and &): short-circuit || / && compiles to divergent goto/join.
// =========================================================================
#define Q4DF_TK16_CHUNK 1024  // logits per sub-group in pass 1

inline int q4df_better(const float av, const int ai, const float bv, const int bi) {
    return (av > bv) | ((av == bv) & (ai < bi));
}

// Sorted insertion of the uniform candidate (cv, ci): lane p keeps its entry, takes the candidate, or
// takes entry p - 1. Entry 15 drops out.
inline void q4df_tk16_insert(float* lv, int* li, const float cv, const int ci, const int lane) {
    const float pv = intel_sub_group_shuffle_up(*lv, *lv, 1u);
    const int   pi = intel_sub_group_shuffle_up(*li, *li, 1u);
    const int keep = q4df_better(*lv, *li, cv, ci);
    const int here = (lane == 0) | q4df_better(pv, pi, cv, ci);
    const float nv = here ? cv : pv;
    const int   ni = here ? ci : pi;
    *lv = keep ? *lv : nv;
    *li = keep ? *li : ni;
}

// Offers one unsorted candidate per lane. Each candidate that still beats entry 15 is inserted, in lane
// order; a lane-order walk over the ballot keeps the common case (no candidate qualifies) at one test.
inline void q4df_tk16_offer(float* lv, int* li, float v, const int i, const int lane) {
    v = isfinite(v) ? v : -INFINITY;
    float tv = sub_group_broadcast(*lv, 15);
    int   ti = sub_group_broadcast(*li, 15);
    uint m = sub_group_ballot(q4df_better(v, i, tv, ti)).x;
    while (m != 0u) {
        const uint src = ctz(m);
        m &= m - 1u;
        const float cv = sub_group_shuffle(v, src);
        const int   ci = sub_group_shuffle(i, src);
        if (q4df_better(cv, ci, tv, ti)) {
            q4df_tk16_insert(lv, li, cv, ci, lane);
            tv = sub_group_broadcast(*lv, 15);
            ti = sub_group_broadcast(*li, 15);
        }
    }
}

// One half-cleaner stage of the descending bitonic merge over lanes: partner lane ^ d. The lower lane of
// each pair keeps the better entry, the upper lane the other. Equal pairs are identical (-INF, INT_MAX)
// fillers, so swapping them changes nothing.
inline void q4df_tk16_half_clean(float* v, int* ix, const int d, const int lane) {
    const float ov = sub_group_shuffle_xor(*v, (uint)d);
    const int   oi = sub_group_shuffle_xor(*ix, (uint)d);
    const int take = ((lane & d) == 0) == q4df_better(ov, oi, *v, *ix);
    *v  = take ? ov : *v;
    *ix = take ? oi : *ix;
}

// Top 16 of the sorted list (av, ai) and a sorted list B given reversed (lane p holds B[15 - p]):
// A[p] vs B[15 - p] leaves the top 16 as a bitonic sequence, then 4 half-cleaner stages sort it.
inline void q4df_tk16_merge_rev(float* av, int* ai, const float rv, const int ri, const int lane) {
    const int take = q4df_better(rv, ri, *av, *ai);
    *av = take ? rv : *av;
    *ai = take ? ri : *ai;
    q4df_tk16_half_clean(av, ai, 8, lane);
    q4df_tk16_half_clean(av, ai, 4, lane);
    q4df_tk16_half_clean(av, ai, 2, lane);
    q4df_tk16_half_clean(av, ai, 1, lane);
}

inline float4 q4df_load4(global const float* row, const int i0, const int V) {
    if (i0 + 3 < V) return vload4(0, row + i0);
    float4 r = (float4)(-INFINITY);
    if (i0 + 0 < V) r.s0 = row[i0 + 0];
    if (i0 + 1 < V) r.s1 = row[i0 + 1];
    if (i0 + 2 < V) r.s2 = row[i0 + 2];
    return r;
}

// Pass 1: top-16 of each Q4DF_TK16_CHUNK-logit chunk, one sub-group per chunk. In 64-logit group g lane l
// reads logits g + 4 l .. g + 4 l + 3; three groups are in flight. Grid: (ceil(n_chunks / 4), M, 1),
// Local: (64, 1, 1). part: [M, n_chunks, 16], each list sorted.
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_topk16_s1(
    global const float* restrict logits,   // [M, V]
    global float*       restrict part_val, // [M, n_chunks * 16]
    global int*         restrict part_idx, // [M, n_chunks * 16]
    const int V,
    const int n_chunks
) {
    const int lane  = (int)get_sub_group_local_id();
    const int chunk = (int)get_group_id(0) * 4 + (int)get_sub_group_id();
    const int m     = (int)get_group_id(1);
    if (chunk >= n_chunks) return;
    global const float* row = logits + (long)m * V;
    const int i_base = chunk * Q4DF_TK16_CHUNK + 4 * lane;

    float lv = -INFINITY;
    int   li = INT_MAX;
    float4 n0 = q4df_load4(row, i_base,       V);
    float4 n1 = q4df_load4(row, i_base + 64,  V);
    float4 n2 = q4df_load4(row, i_base + 128, V);
    #pragma unroll 1
    for (int g = 0; g < Q4DF_TK16_CHUNK / 64; ++g) {
        const int i0 = i_base + 64 * g;
        const float4 x = n0;
        n0 = n1;
        n1 = n2;
        if (g + 3 < Q4DF_TK16_CHUNK / 64) n2 = q4df_load4(row, i0 + 192, V);
        q4df_tk16_offer(&lv, &li, x.s0, i0 + 0, lane);
        q4df_tk16_offer(&lv, &li, x.s1, i0 + 1, lane);
        q4df_tk16_offer(&lv, &li, x.s2, i0 + 2, lane);
        q4df_tk16_offer(&lv, &li, x.s3, i0 + 3, lane);
    }
    const long o = ((long)m * n_chunks + chunk) * 16 + lane;
    part_val[o] = lv;
    part_idx[o] = li;
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// Pass 2: merges one row's chunk lists (SG s takes chunks s, s+16, ... with 8 loads in flight, then a
// 4-level SLM tree) and writes the first k_out <= 16 entries. Lists are read reversed for the merge; a
// list whose best entry cannot beat entry 15 is skipped. Grid: (1, M, 1), Local: (256, 1, 1). out: [M, k_out].
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_topk16_s2(
    global const float* restrict part_val, // [M, n_chunks * 16]
    global const int*   restrict part_idx, // [M, n_chunks * 16]
    global float*       restrict out_val,  // [M, k_out]
    global int*         restrict out_idx,  // [M, k_out]
    const int n_chunks,
    const int k_out
) {
    local float s_v[8][16];
    local int   s_i[8][16];
    const int lane = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_id();
    const int m    = (int)get_group_id(1);
    global const float* pv = part_val + (long)m * n_chunks * 16 + (15 - lane);
    global const int*   pi = part_idx + (long)m * n_chunks * 16 + (15 - lane);

    float lv = -INFINITY;
    int   li = INT_MAX;
    for (int c0 = sg; c0 < n_chunks; c0 += 16 * 8) {
        float bv[8];
        int   bi[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int c = c0 + 16 * r;
            bv[r] = (c < n_chunks) ? pv[(long)c * 16] : -INFINITY;
            bi[r] = (c < n_chunks) ? pi[(long)c * 16] : INT_MAX;
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (q4df_better(sub_group_broadcast(bv[r], 15), sub_group_broadcast(bi[r], 15),
                            sub_group_broadcast(lv, 15), sub_group_broadcast(li, 15))) {
                q4df_tk16_merge_rev(&lv, &li, bv[r], bi[r], lane);
            }
        }
    }
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            s_v[sg >> 1][lane] = lv;
            s_i[sg >> 1][lane] = li;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            q4df_tk16_merge_rev(&lv, &li, s_v[src][15 - lane], s_i[src][15 - lane], lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sg == 0 && lane < k_out) {
        out_val[(long)m * k_out + lane] = lv;
        out_idx[(long)m * k_out + lane] = (lv > -INFINITY) ? li : 0;
    }
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// 7. Compact draft head row gather (XE_DFLASH_COMPACT_V / --dflash-vocab-map): copy n INT8 lm-head rows into
//    compact head slots. pairs [n][2] = {slot, id}. Row id < split comes from w0/sc0 (the target head on this
//    rank), else row id - split of w1/sc1 (the far rows under TP). VNNI [N/16][H/32][8][16] uint32: dword r of
//    k-block kb of row v sits at ((v >> 4) * kb_tot + kb) * 128 + r * 16 + (v & 15), so t = kb * 8 + r walks
//    one row with a stride of 16 dwords. The host passes distinct slots: no two work-groups write one row.
//    Grid: (n, 1, 1), Local: (64, 1, 1)
#ifndef QWEN4_DFLASH2_DECODE128_ONLY
kernel void q4df_head_gather_rows(
    global const uint*  restrict w0,       // [split/16, H/32, 8, 16]
    global const float* restrict sc0,      // [split]
    global const uint*  restrict w1,       // [(V - split)/16, H/32, 8, 16] (TP far rows; = w0 when unused)
    global const float* restrict sc1,      // [V - split]
    global const int*   restrict pairs,    // [n, 2] {slot, id}
    global uint*        restrict head_w,   // [head_v/16, H/32, 8, 16]
    global float*       restrict head_sc,  // [head_v]
    global int*         restrict head_ids, // [head_v] slot -> token id
    const int split,
    const int kb_tot
) {
    const int i    = (int)get_group_id(0);
    const int slot = pairs[2 * i];
    const int id   = pairs[2 * i + 1];
    const int far  = id >= split;
    const int row  = far ? id - split : id;
    global const uint* src = (far ? w1 : w0) + (long)(row >> 4) * kb_tot * 128 + (row & 15);
    global uint* dst = head_w + (long)(slot >> 4) * kb_tot * 128 + (slot & 15);
    for (int t = (int)get_local_id(0); t < kb_tot * 8; t += (int)get_local_size(0)) {
        dst[(long)t * 16] = src[(long)t * 16];
    }
    if (get_local_id(0) == 0) {
        head_sc[slot]  = far ? sc1[row] : sc0[row];
        head_ids[slot] = id;
    }
}
#endif // QWEN4_DFLASH2_DECODE128_ONLY

// =========================================================================
// 8. ingest_context() device-arg & fused INT8 kernels (L0 graph replay for n <= 8).
//    ingest_args = {pos0, r0} is a device int[2] written by the step's H2D copy.
// =========================================================================

// 8a. Target-feature tap gather reading r0 from ingest_args[1] (BF16 fallback graph).
//     Grid: (ceil(n_taps * H / 8 / 64), n_rows, 1), Local: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_taps_gather_dev_bf16(
    global const ushort* restrict taps,
    global ushort*       restrict out,
    global const int*    restrict ingest_args, // [2] {pos0, r0}
    const int H,
    const int n_taps,
    const int tap_rows
) {
    const int r = (int)get_group_id(1);
    const int i8 = (int)get_global_id(0);
    const int row_chunks = (n_taps * H) >> 3;
    if (i8 >= row_chunks) return;
    const int r0 = ingest_args[1];
    const int col = i8 << 3;
    const int t = col / H;
    const int c = col - t * H;
    global const uint4* src = (global const uint4*)(taps + ((long)t * tap_rows + (r0 + r)) * H + c);
    global uint4* dst = (global uint4*)(out + (long)r * n_taps * H + col);
    *dst = *src;
}

// 8b. Context KV K-RMSNorm + Full 128-dim NeoX RoPE + Ring Store reading pos0 from ingest_args[0].
//     Bit-exact with dflash2_ctx_kv_norm_rope_store_bf16.
//     Grid: (Hkv, n_ctx, 1), Local: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_ctx_kv_norm_rope_store_dev_bf16(
    global const ushort* restrict kv_in,       // [n_ctx, 2*Hkv*128]
    global const ushort* restrict k_norm_w,    // [128] (plain w)
    global const float*  restrict inv_freq,    // [64]
    global ushort*       restrict k_cache,     // [ring_cap, Hkv, 128]
    global ushort*       restrict v_cache,     // [ring_cap, Hkv, 128]
    global const int*    restrict ingest_args, // [2] {pos0, r0}
    const int Hkv,
    const int ring_cap,
    const float eps
) {
    const int hk   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int pos = ingest_args[0] + m;
    const int slot = pos % ring_cap;
    const long row_stride = (long)2 * Hkv * 128;
    global const ushort* row = kv_in + (long)m * row_stride;
    global const ushort* ks = row + (long)hk * 128;
    global const ushort* vs = row + (long)(Hkv + hk) * 128;

    float x0 = q4df_bf16(ks[lid]);
    float x1 = q4df_bf16(ks[lid + 64]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = q4df_bf16(q4df_f32_to_bf16(x0 * inv_r * q4df_bf16(k_norm_w[lid])));
    x1 = q4df_bf16(q4df_f32_to_bf16(x1 * inv_r * q4df_bf16(k_norm_w[lid + 64])));

    const float angle = (float)pos * inv_freq[lid];
    const float cs = cos(angle);
    const float sn = sin(angle);
    const float y0 = fma(x0, cs, -x1 * sn);
    const float y1 = fma(x1, cs,  x0 * sn);

    const long dst_off = ((long)slot * Hkv + hk) * 128;
    k_cache[dst_off + lid]      = q4df_f32_to_bf16(y0);
    k_cache[dst_off + lid + 64] = q4df_f32_to_bf16(y1);
    v_cache[dst_off + lid]      = vs[lid];
    v_cache[dst_off + lid + 64] = vs[lid + 64];
}

// INT8 drafter KV (XE_DF_KV_INT8=1): one symmetric scale per (slot, kv head) for K and for V.
// s = amax / 127, q = rint(clamp(x / s, -127, 127)), and q = 0 when amax == 0. Read back as bf16(q * s).
inline char q4df_kv_q8(const float x, const float s) {
    return (s > 0.0f) ? (char)(int)rint(clamp(x / s, -127.0f, 127.0f)) : (char)0;
}

// 8b'. q4df_ctx_kv_norm_rope_store_dev_bf16 with INT8 rings. K and V are the BF16 values the BF16 store would
//      write, quantized over their 128 dims. k_scale / v_scale: FP32 [ring_cap, Hkv].
//      Grid: (Hkv, n_ctx, 1), Local: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_ctx_kv_norm_rope_store_dev_i8(
    global const ushort* restrict kv_in,       // [n_ctx, 2*Hkv*128]
    global const ushort* restrict k_norm_w,    // [128] (plain w)
    global const float*  restrict inv_freq,    // [64]
    global char*         restrict k_cache,     // [ring_cap, Hkv, 128]
    global char*         restrict v_cache,     // [ring_cap, Hkv, 128]
    global float*        restrict k_scale,     // [ring_cap, Hkv]
    global float*        restrict v_scale,     // [ring_cap, Hkv]
    global const int*    restrict ingest_args, // [2] {pos0, r0}
    const int Hkv,
    const int ring_cap,
    const float eps
) {
    const int hk   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];
    local float sg_mx[8];

    const int pos = ingest_args[0] + m;
    const int slot = pos % ring_cap;
    const long row_stride = (long)2 * Hkv * 128;
    global const ushort* row = kv_in + (long)m * row_stride;
    global const ushort* ks = row + (long)hk * 128;
    global const ushort* vs = row + (long)(Hkv + hk) * 128;

    float x0 = q4df_bf16(ks[lid]);
    float x1 = q4df_bf16(ks[lid + 64]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = q4df_bf16(q4df_f32_to_bf16(x0 * inv_r * q4df_bf16(k_norm_w[lid])));
    x1 = q4df_bf16(q4df_f32_to_bf16(x1 * inv_r * q4df_bf16(k_norm_w[lid + 64])));

    const float angle = (float)pos * inv_freq[lid];
    const float cs = cos(angle);
    const float sn = sin(angle);
    const float k0 = q4df_bf16(q4df_f32_to_bf16(fma(x0, cs, -x1 * sn)));
    const float k1 = q4df_bf16(q4df_f32_to_bf16(fma(x1, cs,  x0 * sn)));
    const float v0 = q4df_bf16(vs[lid]);
    const float v1 = q4df_bf16(vs[lid + 64]);

    const float mk = sub_group_reduce_max(fmax(fabs(k0), fabs(k1)));
    const float mv = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
    if (lane == 0) {
        sg_mx[sg]     = mk;
        sg_mx[4 + sg] = mv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sk = fmax(fmax(sg_mx[0], sg_mx[1]), fmax(sg_mx[2], sg_mx[3])) / 127.0f;
    const float sv = fmax(fmax(sg_mx[4], sg_mx[5]), fmax(sg_mx[6], sg_mx[7])) / 127.0f;

    const long srow = (long)slot * Hkv + hk;
    const long dst_off = srow * 128;
    k_cache[dst_off + lid]      = q4df_kv_q8(k0, sk);
    k_cache[dst_off + lid + 64] = q4df_kv_q8(k1, sk);
    v_cache[dst_off + lid]      = q4df_kv_q8(v0, sv);
    v_cache[dst_off + lid + 64] = q4df_kv_q8(v1, sv);
    if (lid == 0) {
        k_scale[srow] = sk;
        v_scale[srow] = sv;
    }
}

inline void q4df_store_q8_us8(global char* dr, const int b, const ushort8 y, const float inv_s) {
    const uchar8 q = (uchar8)(
        (uchar)(char)(int)rint(clamp(q4df_bf16(y.s0) * inv_s, -127.0f, 127.0f)),
        (uchar)(char)(int)rint(clamp(q4df_bf16(y.s1) * inv_s, -127.0f, 127.0f)),
        (uchar)(char)(int)rint(clamp(q4df_bf16(y.s2) * inv_s, -127.0f, 127.0f)),
        (uchar)(char)(int)rint(clamp(q4df_bf16(y.s3) * inv_s, -127.0f, 127.0f)),
        (uchar)(char)(int)rint(clamp(q4df_bf16(y.s4) * inv_s, -127.0f, 127.0f)),
        (uchar)(char)(int)rint(clamp(q4df_bf16(y.s5) * inv_s, -127.0f, 127.0f)),
        (uchar)(char)(int)rint(clamp(q4df_bf16(y.s6) * inv_s, -127.0f, 127.0f)),
        (uchar)(char)(int)rint(clamp(q4df_bf16(y.s7) * inv_s, -127.0f, 127.0f)));
    intel_sub_group_block_write_uc8((global uchar*)(dr + b), q);
}

inline ushort8 q4df_gconv_step_us8(
    const ushort8 xpv, const ushort8 xmv,
    const ushort8 b0v, const ushort8 b1v,
    const ushort8 d0v, const ushort8 d1v,
    const int p
) {
    ushort8 out;
    #define Q4DF_GC_LANE(K) { \
        float _acc = (q4df_bf16(b0v.s##K) + q4df_bf16(d0v.s##K)) * q4df_bf16(xpv.s##K); \
        if (p >= 1) { \
            _acc = fma(q4df_bf16(b1v.s##K) + q4df_bf16(d1v.s##K), q4df_bf16(xmv.s##K), _acc); \
        } \
        out.s##K = q4df_f32_to_bf16(_acc); \
    }
    Q4DF_GC_LANE(0) Q4DF_GC_LANE(1) Q4DF_GC_LANE(2) Q4DF_GC_LANE(3)
    Q4DF_GC_LANE(4) Q4DF_GC_LANE(5) Q4DF_GC_LANE(6) Q4DF_GC_LANE(7)
    #undef Q4DF_GC_LANE
    return out;
}

inline ushort8 q4df_load_group_delta_g16(global const ushort* d_row, const int b) {
    // H % 128 == 0 => G = H / 16 is a multiple of 8 and (b >> 4) is a multiple of 8 => 16-byte aligned uniform load.
    return as_ushort8(((global const uint4*)(d_row + (b >> 4)))[0]);
}

inline ushort8 q4df_load_group_delta_us8(
    global const ushort* d_row, const int b, const int lane, const int group_size
) {
    if (group_size == 16) {
        return q4df_load_group_delta_g16(d_row, b);
    }
    ushort tmp[8];
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        tmp[k] = d_row[(b + k * 16 + lane) / group_size];
    }
    return vload8(0, tmp);
}

inline float q4df_amax_us8(const ushort8 v, float lmax) {
    lmax = fmax(lmax, fabs(q4df_bf16(v.s0)));
    lmax = fmax(lmax, fabs(q4df_bf16(v.s1)));
    lmax = fmax(lmax, fabs(q4df_bf16(v.s2)));
    lmax = fmax(lmax, fabs(q4df_bf16(v.s3)));
    lmax = fmax(lmax, fabs(q4df_bf16(v.s4)));
    lmax = fmax(lmax, fabs(q4df_bf16(v.s5)));
    lmax = fmax(lmax, fabs(q4df_bf16(v.s6)));
    lmax = fmax(lmax, fabs(q4df_bf16(v.s7)));
    return lmax;
}

// 8c. Fused target-feature tap gather + row-wise INT8 activation quant (reads r0 from ingest_args[1]).
//     Bit-exact with q4df_taps_gather_bf16 + qwen4_actq8_rows; skips d_ctx_in_ global round-trip.
//     H % 128 == 0. Grid: (n_rows, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_taps_gather_actq8_dev(
    global const ushort* restrict taps,        // [n_taps, tap_rows, H] BF16
    global char*         restrict X_i8,        // [n_rows, n_taps * H] INT8
    global float*        restrict X_sx,        // [n_rows] FP32
    global const int*    restrict ingest_args, // [2] {pos0, r0}
    const int H,
    const int n_taps,
    const int tap_rows
) {
    local float s_max[16];
    const int r       = (int)get_group_id(0);
    const int lid     = (int)get_local_id(0);
    const int sg      = lid >> 4;
    const int lane    = lid & 15;
    const int tap_row = ingest_args[1] + r;

    float lmax = 0.0f;
    for (int t = 0; t < n_taps; ++t) {
        global const ushort* src = taps + ((long)t * tap_rows + tap_row) * H;
        for (int b = sg * 128; b < H; b += 16 * 128) {
            const ushort8 xv = intel_sub_group_block_read_us8(src + b);
            lmax = q4df_amax_us8(xv, lmax);
        }
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[r] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    global char* dst = X_i8 + (long)r * n_taps * H;
    for (int t = 0; t < n_taps; ++t) {
        global const ushort* src = taps + ((long)t * tap_rows + tap_row) * H;
        global char* dr = dst + (long)t * H;
        for (int b = sg * 128; b < H; b += 16 * 128) {
            const ushort8 xv = intel_sub_group_block_read_us8(src + b);
            q4df_store_q8_us8(dr, b, xv, inv_s);
        }
    }
}

// 8d. Fused plain RMSNorm + row-wise INT8 activation quant (quantizes d_ctx_norm_ once for all 5 kv_i8 layers).
//     Vectorized us8 BF16 reads + uc8 INT8 writes (H % 128 == 0).
//     Grid: (M, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_rmsnorm_actq8(
    global const ushort* restrict x,    // [M, H] BF16
    global const ushort* restrict w,    // [H] BF16 (plain w)
    global char*         restrict X_i8, // [M, H] INT8
    global float*        restrict X_sx, // [M] FP32
    const int H,
    const float eps
) {
    local float s_sum[16];
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    global const ushort* xr = x + (long)m * H;
    global char* dr = X_i8 + (long)m * H;

    if (H == 2048) {
        const int b = sg * 128;
        const ushort8 xv = intel_sub_group_block_read_us8(xr + b);
        float sum_sq = 0.0f;
        #define Q4DF_RM_SQ(K) { const float _v = q4df_bf16(xv.s##K); sum_sq = fma(_v, _v, sum_sq); }
        Q4DF_RM_SQ(0) Q4DF_RM_SQ(1) Q4DF_RM_SQ(2) Q4DF_RM_SQ(3)
        Q4DF_RM_SQ(4) Q4DF_RM_SQ(5) Q4DF_RM_SQ(6) Q4DF_RM_SQ(7)
        #undef Q4DF_RM_SQ
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) s_sum[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float t = sub_group_reduce_add(s_sum[lane]);
            if (lane == 0) s_sum[0] = rsqrt(t / 2048.0f + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_rms = s_sum[0];

        const ushort8 wv = intel_sub_group_block_read_us8(w + b);
        ushort8 yv;
        #define Q4DF_RM_NORM(K) yv.s##K = q4df_f32_to_bf16(q4df_bf16(xv.s##K) * inv_rms * q4df_bf16(wv.s##K));
        Q4DF_RM_NORM(0) Q4DF_RM_NORM(1) Q4DF_RM_NORM(2) Q4DF_RM_NORM(3)
        Q4DF_RM_NORM(4) Q4DF_RM_NORM(5) Q4DF_RM_NORM(6) Q4DF_RM_NORM(7)
        #undef Q4DF_RM_NORM
        float lmax = q4df_amax_us8(yv, 0.0f);
        lmax = sub_group_reduce_max(lmax);
        if (lane == 0) s_max[sg] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        float amax = s_max[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
        amax = fmax(amax, 1e-12f);
        if (lid == 0) X_sx[m] = amax / 127.0f;
        const float inv_s = 127.0f / amax;

        q4df_store_q8_us8(dr, b, yv, inv_s);
        return;
    }

    float sum_sq = 0.0f;
    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 xv = intel_sub_group_block_read_us8(xr + b);
        #define Q4DF_RM_SQ2(K) { const float _v = q4df_bf16(xv.s##K); sum_sq = fma(_v, _v, sum_sq); }
        Q4DF_RM_SQ2(0) Q4DF_RM_SQ2(1) Q4DF_RM_SQ2(2) Q4DF_RM_SQ2(3)
        Q4DF_RM_SQ2(4) Q4DF_RM_SQ2(5) Q4DF_RM_SQ2(6) Q4DF_RM_SQ2(7)
        #undef Q4DF_RM_SQ2
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) s_sum[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = s_sum[0];

    float lmax = 0.0f;
    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 xv = intel_sub_group_block_read_us8(xr + b);
        const ushort8 wv = intel_sub_group_block_read_us8(w + b);
        ushort8 yv;
        #define Q4DF_RM_NORM2(K) yv.s##K = q4df_f32_to_bf16(q4df_bf16(xv.s##K) * inv_rms * q4df_bf16(wv.s##K));
        Q4DF_RM_NORM2(0) Q4DF_RM_NORM2(1) Q4DF_RM_NORM2(2) Q4DF_RM_NORM2(3)
        Q4DF_RM_NORM2(4) Q4DF_RM_NORM2(5) Q4DF_RM_NORM2(6) Q4DF_RM_NORM2(7)
        #undef Q4DF_RM_NORM2
        lmax = q4df_amax_us8(yv, lmax);
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[m] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 xv = intel_sub_group_block_read_us8(xr + b);
        const ushort8 wv = intel_sub_group_block_read_us8(w + b);
        ushort8 yv;
        #define Q4DF_RM_NORM3(K) yv.s##K = q4df_f32_to_bf16(q4df_bf16(xv.s##K) * inv_rms * q4df_bf16(wv.s##K));
        Q4DF_RM_NORM3(0) Q4DF_RM_NORM3(1) Q4DF_RM_NORM3(2) Q4DF_RM_NORM3(3)
        Q4DF_RM_NORM3(4) Q4DF_RM_NORM3(5) Q4DF_RM_NORM3(6) Q4DF_RM_NORM3(7)
        #undef Q4DF_RM_NORM3
        q4df_store_q8_us8(dr, b, yv, inv_s);
    }
}

// =========================================================================
// 9. Fused propose() layer-body kernels (eliminates 30 launches + all 20 k_actq8_).
//    Every kernel rounds its intermediate to BF16 before quantizing/adding, so outputs
//    are bit-for-bit identical to the unfused sequence.
// =========================================================================

// 9a. Fused grouped causal conv (side=0, pre) + row-wise INT8 activation quant.
//     Wave 7A: vectorized us8 BF16 block reads + uniform group-delta vload8 + uc8 INT8 block writes (H % 128 == 0).
//     Bit-exact with dflash2_grouped_conv_bf16(side=0) + qwen4_actq8_rows.
//     Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_gconv_pre_actq8(
    global const ushort* restrict x,     // [B, H] BF16
    global const ushort* restrict coeff, // [B, 2, 2, G] BF16
    global const ushort* restrict base,  // [2, 2, H] BF16
    global char*         restrict X_i8,  // [B, H] INT8
    global float*        restrict X_sx,  // [B] FP32
    const int H,
    const int group_size
) {
    local float s_max[16];
    const int p    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int G    = H / group_size;
    global const ushort* xp = x + (long)p * H;
    global const ushort* xm = (p >= 1) ? (x + (long)(p - 1) * H) : xp;
    global const ushort* d0_row = coeff + ((long)p * 4 + 0) * G;
    global const ushort* d1_row = coeff + ((long)p * 4 + 1) * G;
    global char* dr = X_i8 + (long)p * H;

    if (H == 2048 && group_size == 16) {
        const int b = sg * 128;
        const ushort8 xpv = intel_sub_group_block_read_us8(xp + b);
        const ushort8 b0v = intel_sub_group_block_read_us8(base + b);
        const ushort8 d0v = q4df_load_group_delta_g16(d0_row, b);
        ushort8 xmv = (ushort8)(0), b1v = (ushort8)(0), d1v = (ushort8)(0);
        if (p >= 1) {
            xmv = intel_sub_group_block_read_us8(xm + b);
            b1v = intel_sub_group_block_read_us8(base + 2048 + b);
            d1v = q4df_load_group_delta_g16(d1_row, b);
        }
        const ushort8 yv = q4df_gconv_step_us8(xpv, xmv, b0v, b1v, d0v, d1v, p);
        float lmax = q4df_amax_us8(yv, 0.0f);
        lmax = sub_group_reduce_max(lmax);
        if (lane == 0) s_max[sg] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        float amax = s_max[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
        amax = fmax(amax, 1e-12f);
        if (lid == 0) X_sx[p] = amax / 127.0f;
        const float inv_s = 127.0f / amax;

        q4df_store_q8_us8(dr, b, yv, inv_s);
        return;
    }

    float lmax = 0.0f;
    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 xpv = intel_sub_group_block_read_us8(xp + b);
        const ushort8 b0v = intel_sub_group_block_read_us8(base + b);
        const ushort8 d0v = q4df_load_group_delta_us8(d0_row, b, lane, group_size);
        ushort8 xmv = (ushort8)(0), b1v = (ushort8)(0), d1v = (ushort8)(0);
        if (p >= 1) {
            xmv = intel_sub_group_block_read_us8(xm + b);
            b1v = intel_sub_group_block_read_us8(base + H + b);
            d1v = q4df_load_group_delta_us8(d1_row, b, lane, group_size);
        }
        const ushort8 yv = q4df_gconv_step_us8(xpv, xmv, b0v, b1v, d0v, d1v, p);
        lmax = q4df_amax_us8(yv, lmax);
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[p] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 xpv = intel_sub_group_block_read_us8(xp + b);
        const ushort8 b0v = intel_sub_group_block_read_us8(base + b);
        const ushort8 d0v = q4df_load_group_delta_us8(d0_row, b, lane, group_size);
        ushort8 xmv = (ushort8)(0), b1v = (ushort8)(0), d1v = (ushort8)(0);
        if (p >= 1) {
            xmv = intel_sub_group_block_read_us8(xm + b);
            b1v = intel_sub_group_block_read_us8(base + H + b);
            d1v = q4df_load_group_delta_us8(d1_row, b, lane, group_size);
        }
        const ushort8 yv = q4df_gconv_step_us8(xpv, xmv, b0v, b1v, d0v, d1v, p);
        q4df_store_q8_us8(dr, b, yv, inv_s);
    }
}

inline ushort q4df_silu_mul_elem(const ushort gb, const ushort ub, float* lmax) {
    const float g = q4df_bf16(gb);
    const float u = q4df_bf16(ub);
    const float s = g / (1.0f + exp(-g));
    const ushort yb = q4df_f32_to_bf16(s * u);
    *lmax = fmax(*lmax, fabs(q4df_bf16(yb)));
    return yb;
}

inline ushort8 q4df_silu_mul_us8(const ushort8 gv, const ushort8 uv, float* lmax) {
    ushort8 y;
    y.s0 = q4df_silu_mul_elem(gv.s0, uv.s0, lmax);
    y.s1 = q4df_silu_mul_elem(gv.s1, uv.s1, lmax);
    y.s2 = q4df_silu_mul_elem(gv.s2, uv.s2, lmax);
    y.s3 = q4df_silu_mul_elem(gv.s3, uv.s3, lmax);
    y.s4 = q4df_silu_mul_elem(gv.s4, uv.s4, lmax);
    y.s5 = q4df_silu_mul_elem(gv.s5, uv.s5, lmax);
    y.s6 = q4df_silu_mul_elem(gv.s6, uv.s6, lmax);
    y.s7 = q4df_silu_mul_elem(gv.s7, uv.s7, lmax);
    return y;
}

// 9b. Fused SwiGLU (silu(gate) * up) + row-wise INT8 activation quant.
//     Eliminates 5 launches and all d_mlp_act_ global reads/writes per propose().
//     I % 128 == 0. Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_silu_mul_actq8(
    global const ushort* restrict in_gu, // [B, 2*I] BF16
    global char*         restrict X_i8,  // [B, I] INT8
    global float*        restrict X_sx,  // [B] FP32
    const int I
) {
    local float s_max[16];
    const int m    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    global const ushort* row = in_gu + (long)m * (2 * I);
    global char* dr = X_i8 + (long)m * I;

    if (I == 6144) {
        float lmax = 0.0f;
        const int b0 = 0    + sg * 128;
        const int b1 = 2048 + sg * 128;
        const int b2 = 4096 + sg * 128;
        const ushort8 y0 = q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b0),
                                             intel_sub_group_block_read_us8(row + 6144 + b0), &lmax);
        const ushort8 y1 = q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b1),
                                             intel_sub_group_block_read_us8(row + 6144 + b1), &lmax);
        const ushort8 y2 = q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b2),
                                             intel_sub_group_block_read_us8(row + 6144 + b2), &lmax);
        lmax = sub_group_reduce_max(lmax);
        if (lane == 0) s_max[sg] = lmax;
        barrier(CLK_LOCAL_MEM_FENCE);
        float amax = s_max[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
        amax = fmax(amax, 1e-12f);
        if (lid == 0) X_sx[m] = amax / 127.0f;
        const float inv_s = 127.0f / amax;

        q4df_store_q8_us8(dr, b0, y0, inv_s);
        q4df_store_q8_us8(dr, b1, y1, inv_s);
        q4df_store_q8_us8(dr, b2, y2, inv_s);
        return;
    }

    float lmax = 0.0f;
    for (int b = sg * 128; b < I; b += 16 * 128) {
        q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b),
                          intel_sub_group_block_read_us8(row + I + b), &lmax);
    }
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[sg] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    float amax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (lid == 0) X_sx[m] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    for (int b = sg * 128; b < I; b += 16 * 128) {
        float dummy = 0.0f;
        const ushort8 y = q4df_silu_mul_us8(intel_sub_group_block_read_us8(row + b),
                                            intel_sub_group_block_read_us8(row + I + b), &dummy);
        q4df_store_q8_us8(dr, b, y, inv_s);
    }
}

// 9c. Fused attention split merge + row-wise INT8 activation quant (Hq <= 16: one SG per head, 1 WG per row).
//     Eliminates 5 launches and all d_attn_out_ global reads/writes per propose().
//     Bit-exact with q4df_attn_merge_bf16 + qwen4_actq8_rows.
//     Grid: (B, 1, 1), Local: (16 * Hq, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_attn_merge_actq8(
    global const float* restrict part_o,  // [B, Hq, S, 128] FP32
    global const float* restrict part_ml, // [B, Hq, S, 2] FP32
    global char*        restrict X_i8,    // [B, Hq * 128] INT8
    global float*       restrict X_sx,    // [B] FP32
    const int Hq,
    const int S
) {
    local float s_max[16];
    const int b    = (int)get_group_id(0);
    const int hq   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const long base = (long)(b * Hq + hq) * S;

    float mx = -FLT_MAX;
    for (int s = 0; s < S; ++s) {
        if (part_ml[(base + s) * 2 + 1] > 0.0f) mx = fmax(mx, part_ml[(base + s) * 2]);
    }
    float sum = 0.0f;
    float8 acc = (float8)(0.0f);
    for (int s = 0; s < S; ++s) {
        const float ls = part_ml[(base + s) * 2 + 1];
        if (ls > 0.0f) {
            const float w = exp(part_ml[(base + s) * 2] - mx);
            sum += ls * w;
            acc += ((global const float8*)(part_o + (base + s) * 128))[lane] * w;
        }
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    acc *= inv;

    const float8 fv = (float8)(
        q4df_bf16(q4df_f32_to_bf16(acc.s0)), q4df_bf16(q4df_f32_to_bf16(acc.s1)),
        q4df_bf16(q4df_f32_to_bf16(acc.s2)), q4df_bf16(q4df_f32_to_bf16(acc.s3)),
        q4df_bf16(q4df_f32_to_bf16(acc.s4)), q4df_bf16(q4df_f32_to_bf16(acc.s5)),
        q4df_bf16(q4df_f32_to_bf16(acc.s6)), q4df_bf16(q4df_f32_to_bf16(acc.s7)));
    float lmax = fmax(fmax(fmax(fabs(fv.s0), fabs(fv.s1)), fmax(fabs(fv.s2), fabs(fv.s3))),
                      fmax(fmax(fabs(fv.s4), fabs(fv.s5)), fmax(fabs(fv.s6), fabs(fv.s7))));
    lmax = sub_group_reduce_max(lmax);
    if (lane == 0) s_max[hq] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);

    float amax = s_max[0];
    for (int i = 1; i < Hq; ++i) amax = fmax(amax, s_max[i]);
    amax = fmax(amax, 1e-12f);
    if (hq == 0 && lane == 0) X_sx[b] = amax / 127.0f;
    const float inv_s = 127.0f / amax;

    const char8 qv = (char8)(
        (char)(int)rint(clamp(fv.s0 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s1 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s2 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s3 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s4 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s5 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s6 * inv_s, -127.0f, 127.0f)),
        (char)(int)rint(clamp(fv.s7 * inv_s, -127.0f, 127.0f)));
    vstore8(qv, 0, X_i8 + ((long)b * Hq + hq) * 128 + lane * 8);
}

// 9d. Fused grouped causal conv (side=1, post) + residual add + plain RMSNorm.
//     Wave 7A: vectorized us8 BF16 block reads/writes + uniform group-delta vload8 (H % 128 == 0).
//     Eliminates 10 launches (5 post-attn + 5 post-mlp incl. final norm) per propose().
//     Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_gconv_post_add_rmsnorm_bf16(
    global const ushort* restrict x,        // [B, H] BF16 (d_o_out_)
    global const ushort* restrict coeff,    // [B, 2, 2, G] BF16
    global const ushort* restrict base,     // [2, 2, H] BF16
    global ushort*       restrict hidden,   // [B, H] BF16 (d_h_, updated in place)
    global const ushort* restrict w,        // [H] BF16 (plain w)
    global ushort*       restrict norm_out, // [B, H] BF16 (d_norm_)
    const int H,
    const int group_size,
    const float eps
) {
    local float sg_sums[16];
    const int p    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int G    = H / group_size;
    global const ushort* xp = x + (long)p * H;
    global const ushort* xm = (p >= 1) ? (x + (long)(p - 1) * H) : xp;
    global const ushort* d0_row = coeff + ((long)p * 4 + 2) * G;
    global const ushort* d1_row = coeff + ((long)p * 4 + 3) * G;
    global ushort* hr   = hidden + (long)p * H;
    global ushort* orow = norm_out + (long)p * H;

    if (H == 2048 && group_size == 16) {
        const int b = sg * 128;
        const ushort8 xpv = intel_sub_group_block_read_us8(xp + b);
        const ushort8 b0v = intel_sub_group_block_read_us8(base + 2 * 2048 + b);
        const ushort8 d0v = q4df_load_group_delta_g16(d0_row, b);
        ushort8 xmv = (ushort8)(0), b1v = (ushort8)(0), d1v = (ushort8)(0);
        if (p >= 1) {
            xmv = intel_sub_group_block_read_us8(xm + b);
            b1v = intel_sub_group_block_read_us8(base + 3 * 2048 + b);
            d1v = q4df_load_group_delta_g16(d1_row, b);
        }
        const ushort8 dbv = q4df_gconv_step_us8(xpv, xmv, b0v, b1v, d0v, d1v, p);
        const ushort8 hrv = intel_sub_group_block_read_us8(hr + b);
        ushort8 hbv;
        float sum_sq = 0.0f;
        #define Q4DF_POST_ADD(K) { \
            const ushort _hb = q4df_f32_to_bf16(q4df_bf16(hrv.s##K) + q4df_bf16(dbv.s##K)); \
            hbv.s##K = _hb; \
            const float _hv = q4df_bf16(_hb); \
            sum_sq = fma(_hv, _hv, sum_sq); \
        }
        Q4DF_POST_ADD(0) Q4DF_POST_ADD(1) Q4DF_POST_ADD(2) Q4DF_POST_ADD(3)
        Q4DF_POST_ADD(4) Q4DF_POST_ADD(5) Q4DF_POST_ADD(6) Q4DF_POST_ADD(7)
        #undef Q4DF_POST_ADD
        intel_sub_group_block_write_us8(hr + b, hbv);

        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / 2048.0f + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_rms = sg_sums[0];

        const ushort8 wv = intel_sub_group_block_read_us8(w + b);
        ushort8 ov;
        #define Q4DF_POST_NORM(K) ov.s##K = q4df_f32_to_bf16(q4df_bf16(hbv.s##K) * inv_rms * q4df_bf16(wv.s##K));
        Q4DF_POST_NORM(0) Q4DF_POST_NORM(1) Q4DF_POST_NORM(2) Q4DF_POST_NORM(3)
        Q4DF_POST_NORM(4) Q4DF_POST_NORM(5) Q4DF_POST_NORM(6) Q4DF_POST_NORM(7)
        #undef Q4DF_POST_NORM
        intel_sub_group_block_write_us8(orow + b, ov);
        return;
    }

    float sum_sq = 0.0f;
    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 xpv = intel_sub_group_block_read_us8(xp + b);
        const ushort8 b0v = intel_sub_group_block_read_us8(base + (long)2 * H + b);
        const ushort8 d0v = q4df_load_group_delta_us8(d0_row, b, lane, group_size);
        ushort8 xmv = (ushort8)(0), b1v = (ushort8)(0), d1v = (ushort8)(0);
        if (p >= 1) {
            xmv = intel_sub_group_block_read_us8(xm + b);
            b1v = intel_sub_group_block_read_us8(base + (long)3 * H + b);
            d1v = q4df_load_group_delta_us8(d1_row, b, lane, group_size);
        }
        const ushort8 dbv = q4df_gconv_step_us8(xpv, xmv, b0v, b1v, d0v, d1v, p);
        const ushort8 hrv = intel_sub_group_block_read_us8(hr + b);
        ushort8 hbv;
        #define Q4DF_POST_ADD2(K) { \
            const ushort _hb = q4df_f32_to_bf16(q4df_bf16(hrv.s##K) + q4df_bf16(dbv.s##K)); \
            hbv.s##K = _hb; \
            const float _hv = q4df_bf16(_hb); \
            sum_sq = fma(_hv, _hv, sum_sq); \
        }
        Q4DF_POST_ADD2(0) Q4DF_POST_ADD2(1) Q4DF_POST_ADD2(2) Q4DF_POST_ADD2(3)
        Q4DF_POST_ADD2(4) Q4DF_POST_ADD2(5) Q4DF_POST_ADD2(6) Q4DF_POST_ADD2(7)
        #undef Q4DF_POST_ADD2
        intel_sub_group_block_write_us8(hr + b, hbv);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = sg_sums[0];

    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 hbv = intel_sub_group_block_read_us8(hr + b);
        const ushort8 wv  = intel_sub_group_block_read_us8(w + b);
        ushort8 ov;
        #define Q4DF_POST_NORM2(K) ov.s##K = q4df_f32_to_bf16(q4df_bf16(hbv.s##K) * inv_rms * q4df_bf16(wv.s##K));
        Q4DF_POST_NORM2(0) Q4DF_POST_NORM2(1) Q4DF_POST_NORM2(2) Q4DF_POST_NORM2(3)
        Q4DF_POST_NORM2(4) Q4DF_POST_NORM2(5) Q4DF_POST_NORM2(6) Q4DF_POST_NORM2(7)
        #undef Q4DF_POST_NORM2
        intel_sub_group_block_write_us8(orow + b, ov);
    }
}

// 9e. DSpine adjacent-position injection (elementwise gate) fused into 9d, with an out-of-place residual:
//       h_out[p] = bf16(h_in[p] + conv_post(x)[p] + g[:] * inj_src[p - 1])   (injection term only when inj != 0, p >= 1)
//     then plain RMSNorm of h_out[p] into norm_out[p]. With inj == 0 it is 9d with h_in != h_out allowed.
//     The host ping-pongs the residual (dspine_layer_bufs): inj_src is the layer's input buffer, which no launch
//     of the layer writes, so a work-group never reads a row that another work-group is updating.
//     h_in may equal h_out (a work-item reads, then writes, only its own elements); inj_src never equals h_out.
//     Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_gconv_post_add_rmsnorm_inj_bf16(
    global const ushort* restrict x,        // [B, H] BF16 (d_o_out_)
    global const ushort* restrict coeff,    // [B, 2, 2, G] BF16
    global const ushort* restrict base,     // [2, 2, H] BF16
    global const ushort*          h_in,     // [B, H] BF16 residual read
    global ushort*                h_out,    // [B, H] BF16 residual written (may be h_in)
    global const ushort*          inj_src,  // [B, H] BF16 layer input (never h_out)
    global const ushort* restrict inj_gate, // [H] BF16
    global const ushort* restrict w,        // [H] BF16 (plain w)
    global ushort*       restrict norm_out, // [B, H] BF16 (d_norm_)
    const int H,
    const int group_size,
    const float eps,
    const int inj
) {
    local float sg_sums[16];
    const int p    = (int)get_group_id(0);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int G    = H / group_size;
    const int use_inj = inj && p >= 1;
    global const ushort* xp = x + (long)p * H;
    global const ushort* xm = (p >= 1) ? (x + (long)(p - 1) * H) : xp;
    global const ushort* d0_row = coeff + ((long)p * 4 + 2) * G;
    global const ushort* d1_row = coeff + ((long)p * 4 + 3) * G;
    global const ushort* hi = h_in + (long)p * H;
    global ushort* ho = h_out + (long)p * H;
    global const ushort* sp = use_inj ? (inj_src + (long)(p - 1) * H) : hi;
    global ushort* orow = norm_out + (long)p * H;

    float sum_sq = 0.0f;
    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 xpv = intel_sub_group_block_read_us8(xp + b);
        const ushort8 b0v = intel_sub_group_block_read_us8(base + (long)2 * H + b);
        const ushort8 d0v = q4df_load_group_delta_us8(d0_row, b, lane, group_size);
        ushort8 xmv = (ushort8)(0), b1v = (ushort8)(0), d1v = (ushort8)(0);
        if (p >= 1) {
            xmv = intel_sub_group_block_read_us8(xm + b);
            b1v = intel_sub_group_block_read_us8(base + (long)3 * H + b);
            d1v = q4df_load_group_delta_us8(d1_row, b, lane, group_size);
        }
        const ushort8 dbv = q4df_gconv_step_us8(xpv, xmv, b0v, b1v, d0v, d1v, p);
        const ushort8 hrv = intel_sub_group_block_read_us8(hi + b);
        ushort8 gv = (ushort8)(0), sv = (ushort8)(0);
        if (use_inj) {
            gv = intel_sub_group_block_read_us8(inj_gate + b);
            sv = intel_sub_group_block_read_us8(sp + b);
        }
        ushort8 hbv;
        #define Q4DF_INJ_ADD(K) { \
            float _t = q4df_bf16(hrv.s##K) + q4df_bf16(dbv.s##K); \
            if (use_inj) _t = _t + q4df_bf16(gv.s##K) * q4df_bf16(sv.s##K); \
            const ushort _hb = q4df_f32_to_bf16(_t); \
            hbv.s##K = _hb; \
            const float _hv = q4df_bf16(_hb); \
            sum_sq = fma(_hv, _hv, sum_sq); \
        }
        Q4DF_INJ_ADD(0) Q4DF_INJ_ADD(1) Q4DF_INJ_ADD(2) Q4DF_INJ_ADD(3)
        Q4DF_INJ_ADD(4) Q4DF_INJ_ADD(5) Q4DF_INJ_ADD(6) Q4DF_INJ_ADD(7)
        #undef Q4DF_INJ_ADD
        intel_sub_group_block_write_us8(ho + b, hbv);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = sg_sums[0];

    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 hbv = intel_sub_group_block_read_us8(ho + b);
        const ushort8 wv  = intel_sub_group_block_read_us8(w + b);
        ushort8 ov;
        #define Q4DF_INJ_NORM(K) ov.s##K = q4df_f32_to_bf16(q4df_bf16(hbv.s##K) * inv_rms * q4df_bf16(wv.s##K));
        Q4DF_INJ_NORM(0) Q4DF_INJ_NORM(1) Q4DF_INJ_NORM(2) Q4DF_INJ_NORM(3)
        Q4DF_INJ_NORM(4) Q4DF_INJ_NORM(5) Q4DF_INJ_NORM(6) Q4DF_INJ_NORM(7)
        #undef Q4DF_INJ_NORM
        intel_sub_group_block_write_us8(orow + b, ov);
    }
}

// =========================================================================
// 10. High-BW 128-GRF Software-Pipelined INT8 VNNI DPAS Projections (M <= 8).
//     Bit-exact with qwen4_i8_vnni_dpas_m8 (exact int32 sums, same FP32 scale order).
//     Replaces strided K-split + unpipelined reads with:
//       - contiguous K-slices per SG (L2 spatial prefetcher lock-on)
//       - 2-stage register-pipelined weight loads (peak ~50 GRFs -> 128-GRF 0-spill)
//       - lockstep X_i8 L1 broadcast across multiple N-blocks per WG
//       - full 64B..256B coalesced output writes (eliminates 32B cache-line ping-pong)
// =========================================================================

#if defined(XE_TARGET_DG2)
// DG2/Xe1: native Xe-HPG SG8 int8 k32 DPAS projection and draft-head kernels.
// Each SG8 group owns 8 output columns (one DPAS N=8 tile); the launch geometry is unchanged
// (same grid/local sizes), so the 16-col Xe2 tiles are covered by pairs/quads of SG8 groups.
// A is loaded as 4-byte aligned K quads per lane/row (no 2-D block IO); B reads the 8 dword
// words of its column directly from the VNNI tile [8 words][16 cols].
#undef intel_sub_group_i8_i8_matrix_mad_k32

inline int8 q4df_dg2_load_a8(global const char* restrict X, int M, int K,
                             int row0, int kbyte, int lane) {
    int8 a = (int8)(0);
    const int koff = kbyte + 4 * lane;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int row = row0 + m;
        if (row < M) {
            a[m] = *(global const int*)(X + (long)row * K + koff);
        }
    }
    return a;
}

inline int8 q4df_dg2_load_b8(global const uint* tile, int col0, int lane) {
    int8 b;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        b[w] = as_int(tile[w * 16 + col0 + lane]);
    }
    return b;
}

__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_i8_dpas_m8_nosplit(
    global const char*  restrict X_i8,
    global const float* restrict X_sx,
    global const uint*  restrict W_vnni,
    global const float* restrict W_sc,
    global ushort*      restrict Y,
    const int M, const int N, const int K
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col8 = (int)get_group_id(0) * 16 + sg;
    if (col8 * 8 >= N) return;
    const int nb16 = col8 >> 1;
    const int col_in16 = (col8 & 1) * 8;
    const int col = col8 * 8 + lane;
    global const uint* w_nb = W_vnni + (long)nb16 * (K >> 5) * 128;

    int8 acc = (int8)(0);
    const int n_k32 = K >> 5;
    #pragma unroll 1
    for (int kb = 0; kb < n_k32; ++kb) {
        const int8 a = q4df_dg2_load_a8(X_i8, M, K, 0, kb * 32, lane);
        const int8 b = q4df_dg2_load_b8(w_nb + (long)kb * 128, col_in16, lane);
        acc = intel_sub_group_i8_i8_matrix_mad_k32(a, b, acc);
    }

    if (col >= N) return;
    const float wsc = W_sc[col];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            Y[(long)r * N + col] = q4df_f32_to_bf16((float)acc[r] * X_sx[r] * wsc);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_i8_dpas_m8_ks8(
    global const char*  restrict X_i8,
    global const float* restrict X_sx,
    global const uint*  restrict W_vnni,
    global const float* restrict W_sc,
    global ushort*      restrict Y,
    const int M, const int N, const int K
) {
    local int slm[4][8][8][8];
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int col_idx  = sg >> 3;
    const int sk       = sg & 7;
    const int col8     = (int)get_group_id(0) * 4 + col_idx;
    const int nb16     = col8 >> 1;
    const int col_in16 = (col8 & 1) * 8;
    const int col      = col8 * 8 + lane;
    const bool valid   = (col8 * 8 < N);

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 7) >> 3;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc = (int8)(0);
    if (valid && j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb16 * (K >> 5) * 128;
        #pragma unroll 1
        for (int j = j0; j < j1; ++j) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int kb = j * 2 + h;
                const int8 a = q4df_dg2_load_a8(X_i8, M, K, 0, kb * 32, lane);
                const int8 b = q4df_dg2_load_b8(w_nb + (long)kb * 128, col_in16, lane);
                acc = intel_sub_group_i8_i8_matrix_mad_k32(a, b, acc);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) slm[col_idx][sk][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid && sk < M) {
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += slm[col_idx][i][sk][lane];
        Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s * X_sx[sk] * W_sc[col]);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_i8_dpas_m8_ks16(
    global const char*  restrict X_i8,
    global const float* restrict X_sx,
    global const uint*  restrict W_vnni,
    global const float* restrict W_sc,
    global ushort*      restrict Y,
    const int M, const int N, const int K
) {
    local int slm[2][16][8][8];
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int col_idx  = sg >> 4;
    const int sk       = sg & 15;
    const int col8     = (int)get_group_id(0) * 2 + col_idx;
    const int nb16     = col8 >> 1;
    const int col_in16 = (col8 & 1) * 8;
    const int col      = col8 * 8 + lane;
    const bool valid   = (col8 * 8 < N);

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 15) >> 4;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc = (int8)(0);
    if (valid && j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb16 * (K >> 5) * 128;
        #pragma unroll 1
        for (int j = j0; j < j1; ++j) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int kb = j * 2 + h;
                const int8 a = q4df_dg2_load_a8(X_i8, M, K, 0, kb * 32, lane);
                const int8 b = q4df_dg2_load_b8(w_nb + (long)kb * 128, col_in16, lane);
                acc = intel_sub_group_i8_i8_matrix_mad_k32(a, b, acc);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) slm[col_idx][sk][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid && sk < M) {
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s += slm[col_idx][i][sk][lane];
        Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s * X_sx[sk] * W_sc[col]);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_i8_dpas_m16_nosplit(
    global const char*  restrict X_i8,
    global const float* restrict X_sx,
    global const uint*  restrict W_vnni,
    global const float* restrict W_sc,
    global ushort*      restrict Y,
    const int M, const int N, const int K
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int col8 = (int)get_group_id(0) * 16 + sg;
    if (col8 * 8 >= N) return;
    const int nb16 = col8 >> 1;
    const int col_in16 = (col8 & 1) * 8;
    const int col = col8 * 8 + lane;
    global const uint* w_nb = W_vnni + (long)nb16 * (K >> 5) * 128;

    int8 acc0 = (int8)(0);
    int8 acc1 = (int8)(0);
    const int n_k32 = K >> 5;
    #pragma unroll 1
    for (int kb = 0; kb < n_k32; ++kb) {
        const int8 a0 = q4df_dg2_load_a8(X_i8, M, K, 0, kb * 32, lane);
        const int8 a1 = q4df_dg2_load_a8(X_i8, M, K, 8, kb * 32, lane);
        const int8 b  = q4df_dg2_load_b8(w_nb + (long)kb * 128, col_in16, lane);
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, acc0);
        acc1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, acc1);
    }

    if (col >= N) return;
    const float wsc = W_sc[col];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) Y[(long)r * N + col] = q4df_f32_to_bf16((float)acc0[r] * X_sx[r] * wsc);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = r + 8;
        if (row < M) Y[(long)row * N + col] = q4df_f32_to_bf16((float)acc1[r] * X_sx[row] * wsc);
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_i8_dpas_m16_ks8(
    global const char*  restrict X_i8,
    global const float* restrict X_sx,
    global const uint*  restrict W_vnni,
    global const float* restrict W_sc,
    global ushort*      restrict Y,
    const int M, const int N, const int K
) {
    local int slm[4][8][16][8];
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int col_idx  = sg >> 3;
    const int sk       = sg & 7;
    const int col8     = (int)get_group_id(0) * 4 + col_idx;
    const int nb16     = col8 >> 1;
    const int col_in16 = (col8 & 1) * 8;
    const int col      = col8 * 8 + lane;
    const bool valid   = (col8 * 8 < N);

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 7) >> 3;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc0 = (int8)(0);
    int8 acc1 = (int8)(0);
    if (valid && j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb16 * (K >> 5) * 128;
        #pragma unroll 1
        for (int j = j0; j < j1; ++j) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int kb = j * 2 + h;
                const int8 a0 = q4df_dg2_load_a8(X_i8, M, K, 0, kb * 32, lane);
                const int8 a1 = q4df_dg2_load_a8(X_i8, M, K, 8, kb * 32, lane);
                const int8 b  = q4df_dg2_load_b8(w_nb + (long)kb * 128, col_in16, lane);
                acc0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, acc0);
                acc1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, acc1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        slm[col_idx][sk][r][lane]     = acc0[r];
        slm[col_idx][sk][r + 8][lane] = acc1[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid) {
        const float wsc = W_sc[col];
        if (sk < M) {
            int s0 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s0 += slm[col_idx][i][sk][lane];
            Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s0 * X_sx[sk] * wsc);
        }
        const int r1 = sk + 8;
        if (r1 < M) {
            int s1 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s1 += slm[col_idx][i][r1][lane];
            Y[(long)r1 * N + col] = q4df_f32_to_bf16((float)s1 * X_sx[r1] * wsc);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_i8_dpas_m16_ks16(
    global const char*  restrict X_i8,
    global const float* restrict X_sx,
    global const uint*  restrict W_vnni,
    global const float* restrict W_sc,
    global ushort*      restrict Y,
    const int M, const int N, const int K
) {
    local int slm[2][16][16][8];
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int col_idx  = sg >> 4;
    const int sk       = sg & 15;
    const int col8     = (int)get_group_id(0) * 2 + col_idx;
    const int nb16     = col8 >> 1;
    const int col_in16 = (col8 & 1) * 8;
    const int col      = col8 * 8 + lane;
    const bool valid   = (col8 * 8 < N);

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 15) >> 4;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc0 = (int8)(0);
    int8 acc1 = (int8)(0);
    if (valid && j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb16 * (K >> 5) * 128;
        #pragma unroll 1
        for (int j = j0; j < j1; ++j) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int kb = j * 2 + h;
                const int8 a0 = q4df_dg2_load_a8(X_i8, M, K, 0, kb * 32, lane);
                const int8 a1 = q4df_dg2_load_a8(X_i8, M, K, 8, kb * 32, lane);
                const int8 b  = q4df_dg2_load_b8(w_nb + (long)kb * 128, col_in16, lane);
                acc0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, acc0);
                acc1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, acc1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        slm[col_idx][sk][r][lane]     = acc0[r];
        slm[col_idx][sk][r + 8][lane] = acc1[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid && sk < M) {
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s += slm[col_idx][i][sk][lane];
        Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s * X_sx[sk] * W_sc[col]);
    }
}

inline void q4df_dg2_lmh_blk(
    global const char*  restrict X_i8,
    global const float* restrict X_sx,
    global const uint*  restrict W_tgt,
    global const float* restrict sc_tgt,
    global const uint*  restrict W_cp,
    global const float* restrict sc_cp,
    global const int*   restrict blk,
    global float*       restrict logits,
    const int M, const int V, const int H, const int two
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int b    = (int)get_group_id(0) * 8 + (sg >> 1);
    const int ch   = sg & 1;
    if (b * 16 >= V) return;
    const int e    = blk[b];
    const int cp   = e < 0;
    const int rb   = cp ? -1 - e : e;
    global const uint* w_nb = (cp ? W_cp : W_tgt) + (long)rb * (H >> 5) * 128;

    int8 acc0 = (int8)(0);
    int8 acc1 = (int8)(0);
    const int n_k32 = H >> 5;
    #pragma unroll 1
    for (int kb = 0; kb < n_k32; ++kb) {
        const int8 bv = q4df_dg2_load_b8(w_nb + (long)kb * 128, ch * 8, lane);
        const int8 a0 = q4df_dg2_load_a8(X_i8, M, H, 0, kb * 32, lane);
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, bv, acc0);
        if (two) {
            const int8 a1 = q4df_dg2_load_a8(X_i8, M, H, 8, kb * 32, lane);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, bv, acc1);
        }
    }

    const int s = b * 16 + ch * 8 + lane;
    if (s >= V) return;
    const float wsc = cp ? sc_cp[rb * 16 + ch * 8 + lane] : sc_tgt[rb * 16 + ch * 8 + lane];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) logits[(long)r * V + s] = (float)acc0[r] * X_sx[r] * wsc;
    }
    if (two) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = r + 8;
            if (row < M) logits[(long)row * V + s] = (float)acc1[r] * X_sx[row] * wsc;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_i8_lm_head_inplace_m8(
    global const char* restrict X_i8, global const float* restrict X_sx,
    global const uint* restrict W_tgt, global const float* restrict sc_tgt,
    global const uint* restrict W_cp, global const float* restrict sc_cp,
    global const int* restrict blk, global float* restrict logits,
    const int M, const int V, const int H
) {
    q4df_dg2_lmh_blk(X_i8, X_sx, W_tgt, sc_tgt, W_cp, sc_cp, blk, logits, M, V, H, 0);
}

__attribute__((intel_reqd_sub_group_size(8)))
kernel void q4df_i8_lm_head_inplace_m16(
    global const char* restrict X_i8, global const float* restrict X_sx,
    global const uint* restrict W_tgt, global const float* restrict sc_tgt,
    global const uint* restrict W_cp, global const float* restrict sc_cp,
    global const int* restrict blk, global float* restrict logits,
    const int M, const int V, const int H
) {
    q4df_dg2_lmh_blk(X_i8, X_sx, W_tgt, sc_tgt, W_cp, sc_cp, blk, logits, M, V, H, 1);
}
#else
// 10a. No-split DPAS for wide N >= 4096 (gate_up: N=12288, K=2048 -> 96 WGs x 8 SGs = 768 SGs).
//      0 SLM, 0 barriers, 8x X_i8 L1 broadcast, 32 contiguous K-iters/SG, 256B writes.
//      Grid: (ceil(N / 128), 1, 1), Local: (128, 1, 1). N % 16 == 0, K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m8_nosplit(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nb   = (int)get_group_id(0) * 8 + sg;
    if (nb * 16 >= N) return;

    const int n_k64 = K >> 6;
    global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;

    int8 acc = (int8)(0);
    if (n_k64 > 0) {
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + 128));
        #pragma unroll 1
        for (int j = 0; j < n_k64 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((n_k64 - 1) * 32, 0), ab);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
        }
    }

    const int col = nb * 16 + lane;
    const float wsc = W_sc[col];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            Y[(long)r * N + col] = q4df_f32_to_bf16((float)acc[r] * X_sx[r] * wsc);
        }
    }
}

// 10b. Contiguous split-K8 DPAS with 2 N-blocks per WG (qkv, o_proj, down, fc_w_).
//      2x X_i8 L1 broadcast, 64B full-cache-line writes, 8-way unrolled SLM reduce (8 KiB).
//      Grid: (ceil(N / 32), 1, 1), Local: (256, 1, 1) [16 SGs = 2 nb x 8 ks]. N % 16 == 0, K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m8_ks8(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    local int slm[2][8][8][16];
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int sg_n     = sg >> 3; // 0 or 1
    const int sk       = sg & 7;  // 0..7
    const int nb       = (int)get_group_id(0) * 2 + sg_n;
    const int valid_nb = (nb * 16 < N);

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 7) >> 3;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc = (int8)(0);
    if (valid_nb && j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 0) * 128));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 1) * 128));
        #pragma unroll 1
        for (int j = j0; j < j1 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((j1 - 1) * 32, 0), ab);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) slm[sg_n][sk][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_nb && sk < M) {
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += slm[sg_n][i][sk][lane];
        const int col = nb * 16 + lane;
        Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s * X_sx[sk] * W_sc[col]);
    }
}

// 10c. Contiguous split-K16 DPAS with 1 N-block per WG (narrow N < 1024, e.g. kv_proj N=512 -> 32 WGs).
//      Fills all 32 Xe-cores on B70; 16-way unrolled SLM reduce (8 KiB).
//      Grid: (N / 16, 1, 1), Local: (256, 1, 1) [16 SGs = 1 nb x 16 ks]. N % 16 == 0, K % 64 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m8_ks16(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    local int slm[16][8][16];
    const int nb   = (int)get_group_id(0);
    const int sk   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 15) >> 4;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc = (int8)(0);
    if (j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 0) * 128));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 1) * 128));
        #pragma unroll 1
        for (int j = j0; j < j1 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((j1 - 1) * 32, 0), ab);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) slm[sk][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sk < M && sk < 8) {
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s += slm[i][sk][lane];
        const int col = nb * 16 + lane;
        Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s * X_sx[sk] * W_sc[col]);
    }
}

// =========================================================================
// 11. Single-pass M = 9..16 INT8 XMX DPAS projection kernels (DSpine-M16).
//     Reads each W_vnni tile ONCE and computes two 8-row DPAS tiles (rows 0..7 via y=0,
//     rows 8..15 via y=8, relying on hardware 2D block read zero-padding for rows >= M).
//     Bit-identical to two 8-row m8 slices: exact int32 sums + same FP32 scale order + RNE BF16.
// =========================================================================

// 11a. No-split M=9..16 DPAS for wide N >= 4096 (eliminates 2x weight read vs 2x m8_nosplit).
//      Grid: (ceil(N / 128), 1, 1), Local: (128, 1, 1). N % 16 == 0, K % 64 == 0, 1 <= M <= 16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m16_nosplit(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nb   = (int)get_group_id(0) * 8 + sg;
    if (nb * 16 >= N) return;

    const int n_k64 = K >> 6;
    global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;

    int8 acc0 = (int8)(0);
    int8 acc1 = (int8)(0);
    if (n_k64 > 0) {
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + 128));
        #pragma unroll 1
        for (int j = 0; j < n_k64 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc0);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc0);
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 8), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc1);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc1);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((n_k64 - 1) * 32, 0), ab);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc0);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc0);
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((n_k64 - 1) * 32, 8), ab);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc1);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc1);
        }
    }

    const int col = nb * 16 + lane;
    const float wsc = W_sc[col];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            Y[(long)r * N + col] = q4df_f32_to_bf16((float)acc0[r] * X_sx[r] * wsc);
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = r + 8;
        if (row < M) {
            Y[(long)row * N + col] = q4df_f32_to_bf16((float)acc1[r] * X_sx[row] * wsc);
        }
    }
}

// 11b. Contiguous split-K8 M=9..16 DPAS with 2 N-blocks per WG (qkv, o_proj, down, fc_i8_).
//      16 KiB SLM (local int slm[2][8][16][16]); each sk reduces row sk and row sk + 8.
//      Grid: (ceil(N / 32), 1, 1), Local: (256, 1, 1) [16 SGs = 2 nb x 8 ks]. N % 16 == 0, K % 64 == 0, 1 <= M <= 16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m16_ks8(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    local int slm[2][8][16][16];
    const int sg       = (int)get_sub_group_id();
    const int lane     = (int)get_sub_group_local_id();
    const int sg_n     = sg >> 3; // 0 or 1
    const int sk       = sg & 7;  // 0..7
    const int nb       = (int)get_group_id(0) * 2 + sg_n;
    const int valid_nb = (nb * 16 < N);

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 7) >> 3;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc0 = (int8)(0);
    int8 acc1 = (int8)(0);
    if (valid_nb && j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 0) * 128));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 1) * 128));
        #pragma unroll 1
        for (int j = j0; j < j1 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc0);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc0);
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 8), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc1);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc1);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((j1 - 1) * 32, 0), ab);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc0);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc0);
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((j1 - 1) * 32, 8), ab);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc1);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc1);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        slm[sg_n][sk][r][lane]     = acc0[r];
        slm[sg_n][sk][r + 8][lane] = acc1[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (valid_nb) {
        const int col = nb * 16 + lane;
        const float wsc = W_sc[col];
        if (sk < M) {
            int s0 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s0 += slm[sg_n][i][sk][lane];
            Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s0 * X_sx[sk] * wsc);
        }
        const int r1 = sk + 8;
        if (r1 < M) {
            int s1 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s1 += slm[sg_n][i][r1][lane];
            Y[(long)r1 * N + col] = q4df_f32_to_bf16((float)s1 * X_sx[r1] * wsc);
        }
    }
}

// 11c. Contiguous split-K16 M=9..16 DPAS with 1 N-block per WG (narrow N < 1024, e.g. kv_proj N=512).
//      16 KiB SLM (local int slm[16][16][16]); each sk (0..15) reduces row sk.
//      Grid: (N / 16, 1, 1), Local: (256, 1, 1) [16 SGs = 1 nb x 16 ks]. N % 16 == 0, K % 64 == 0, 1 <= M <= 16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_dpas_m16_ks16(
    global const char*  restrict X_i8,   // [M, K] INT8
    global const float* restrict X_sx,   // [M] FP32
    global const uint*  restrict W_vnni, // [N/16, K/32, 8, 16] uint32
    global const float* restrict W_sc,   // [N] FP32
    global ushort*      restrict Y,      // [M, N] BF16
    const int M,
    const int N,
    const int K
) {
    local int slm[16][16][16];
    const int nb   = (int)get_group_id(0);
    const int sk   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int n_k64 = K >> 6;
    const int j_per = (n_k64 + 15) >> 4;
    const int j0    = sk * j_per;
    const int j1    = min(j0 + j_per, n_k64);

    int8 acc0 = (int8)(0);
    int8 acc1 = (int8)(0);
    if (j0 < j1) {
        global const uint* w_nb = W_vnni + (long)nb * (K >> 5) * 128;
        int8 b0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 0) * 128));
        int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(j0 * 2 + 1) * 128));
        #pragma unroll 1
        for (int j = j0; j < j1 - 1; ++j) {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 0), ab);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc0);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc0);
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)(j * 32, 8), ab);
            const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 0) * 128));
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc1);
            const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)((j + 1) * 2 + 1) * 128));
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc1);
            b0 = nb0;
            b1 = nb1;
        }
        {
            ushort ab[16];
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((j1 - 1) * 32, 0), ab);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc0);
            acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc0);
            intel_sub_group_2d_block_read_16b_8r16x2c(
                (global void*)X_i8, K, M, K, (int2)((j1 - 1) * 32, 8), ab);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc1);
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc1);
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        slm[sk][r][lane]     = acc0[r];
        slm[sk][r + 8][lane] = acc1[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sk < M) {
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s += slm[i][sk][lane];
        const int col = nb * 16 + lane;
        Y[(long)sk * N + col] = q4df_f32_to_bf16((float)s * X_sx[sk] * W_sc[col]);
    }
}

// =========================================================================
// 12. Block-indexed INT8 VNNI draft lm_head (single weight read for M = 1..16).
//     The head is a table of 16-row blocks. Entry b >= 0 reads block b of the target's own INT8 VNNI
//     lm_head in place (no copy, 0 extra weight bytes); entry b < 0 reads block (-1 - b) of a copied
//     head (the compact ring, or a whole copied compact head). Compact slot s = 16 * i + lane of table
//     entry i gets logits[r, s] = (float)acc[r] * X_sx[r] * scale[row]: exact int32 sums and the FP32
//     order of qwen4_lm_head_i8_vnni_dpas, so a table of copied blocks reproduces that kernel bit for bit.
//     _m8 covers M <= 8 (one DPAS tile). _m16 covers M <= 16 and reads every weight tile once for both
//     8-row tiles (rows >= M read as zero via the 2D block read height). Slots s >= V are not written.
//     Grid: (ceil(n_blk / 8), 1, 1), Local: (128, 1, 1) [8 SGs x 16 slots]. H % 64 == 0.
// =========================================================================
inline void q4df_lmh_blk(
    global const char*  restrict X_i8,    // [M, H] INT8
    global const float* restrict X_sx,    // [M] FP32
    global const uint*  restrict W_tgt,   // [V_tgt/16, H/32, 8, 16] target lm_head (read in place)
    global const float* restrict sc_tgt,  // [V_tgt]
    global const uint*  restrict W_cp,    // [n_cp/16, H/32, 8, 16] copied rows
    global const float* restrict sc_cp,   // [n_cp]
    global const int*   restrict blk,     // [ceil(V/16)] table entries
    global float*       restrict logits,  // [M, V] FP32
    const int M, const int V, const int H, const int two
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int b    = (int)get_group_id(0) * 8 + sg;
    if (b * 16 >= V) return;
    const int e    = blk[b];
    const int cp   = e < 0;
    const int rb   = cp ? -1 - e : e;
    const int n_k64 = H >> 6;
    global const uint* w_nb = (cp ? W_cp : W_tgt) + (long)rb * (H >> 5) * 128;

    int8 acc0 = (int8)(0);
    int8 acc1 = (int8)(0);
    int8 b0 = as_int8(intel_sub_group_block_read8(w_nb));
    int8 b1 = as_int8(intel_sub_group_block_read8(w_nb + 128));
    #pragma unroll 1
    for (int j = 0; j < n_k64; ++j) {
        const int nxt = (j + 1 < n_k64) ? (j + 1) : j; // last iteration re-reads its own tile (L1 hit)
        ushort ab[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_i8, H, M, H, (int2)(j * 32, 0), ab);
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc0);
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc0);
        if (two) {
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)X_i8, H, M, H, (int2)(j * 32, 8), ab);
        }
        const int8 nb0 = as_int8(intel_sub_group_block_read8(w_nb + (long)(nxt * 2 + 0) * 128));
        if (two) acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[0])), b0, acc1);
        const int8 nb1 = as_int8(intel_sub_group_block_read8(w_nb + (long)(nxt * 2 + 1) * 128));
        if (two) acc1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab[8])), b1, acc1);
        b0 = nb0;
        b1 = nb1;
    }

    const int s = b * 16 + lane;
    if (s >= V) return;
    const float wsc = cp ? sc_cp[rb * 16 + lane] : sc_tgt[rb * 16 + lane];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) logits[(long)r * V + s] = (float)acc0[r] * X_sx[r] * wsc;
    }
    if (two) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = r + 8;
            if (row < M) logits[(long)row * V + s] = (float)acc1[r] * X_sx[row] * wsc;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_lm_head_inplace_m8(
    global const char* restrict X_i8, global const float* restrict X_sx,
    global const uint* restrict W_tgt, global const float* restrict sc_tgt,
    global const uint* restrict W_cp, global const float* restrict sc_cp,
    global const int* restrict blk, global float* restrict logits,
    const int M, const int V, const int H
) {
    q4df_lmh_blk(X_i8, X_sx, W_tgt, sc_tgt, W_cp, sc_cp, blk, logits, M, V, H, 0);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_i8_lm_head_inplace_m16(
    global const char* restrict X_i8, global const float* restrict X_sx,
    global const uint* restrict W_tgt, global const float* restrict sc_tgt,
    global const uint* restrict W_cp, global const float* restrict sc_cp,
    global const int* restrict blk, global float* restrict logits,
    const int M, const int V, const int H
) {
    q4df_lmh_blk(X_i8, X_sx, W_tgt, sc_tgt, W_cp, sc_cp, blk, logits, M, V, H, 1);
}
#endif
#if defined(XE_TARGET_DG2)
#define intel_sub_group_i8_i8_matrix_mad_k32(a, b, c) dg2_dpas_i8_k32((a), (b), (c))
#endif

// -------------------------------------------------------------------------
// 19. Metadata-driven batched multi-slot tap gather & context KV store.
//     row_meta[m] = {tap_row, pos, slot_idx, 0} for packed rows m = 0..n_tot-1.
//     Allows ONE recorded ingest_context_batch graph per n_tot (2..32), zero
//     graph misses across arbitrary slot sets and per-slot accepted lengths.
// -------------------------------------------------------------------------
kernel void q4df_taps_gather_rows_bf16(
    global const ushort* restrict taps,
    global ushort*       restrict out,
    global const int4*   restrict row_meta, // [n_tot] {tap_row, pos, slot_idx, 0}
    const int H,
    const int n_taps,
    const int tap_rows
) {
    const int r = (int)get_group_id(1);
    const int i8 = (int)get_global_id(0);
    const int row_chunks = (n_taps * H) >> 3;
    if (i8 >= row_chunks) return;
    const int tap_r = row_meta[r].x;
    const int col = i8 << 3;
    const int t = col / H;
    const int c = col - t * H;
    global const uint4* src = (global const uint4*)(taps + ((long)t * tap_rows + tap_r) * H + c);
    global uint4* dst = (global uint4*)(out + (long)r * n_taps * H + col);
    *dst = *src;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_ctx_kv_norm_rope_store_rows_bf16(
    global const ushort* restrict kv_in,     // [n_tot, 2*Hkv*128]
    global const ushort* restrict k_norm_w,  // [128]
    global const float*  restrict inv_freq,  // [64]
    global const ulong*  restrict k_ptrs,    // [16] -> k_cache [ring_cap, Hkv, 128]
    global const ulong*  restrict v_ptrs,    // [16] -> v_cache [ring_cap, Hkv, 128]
    global const int4*   restrict row_meta,  // [n_tot] {tap_row, pos, slot_idx, 0}
    const int Hkv,
    const int ring_cap,
    const float eps
) {
    const int hk   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int4 mt  = row_meta[m];
    const int pos  = mt.y;
    const int sidx = mt.z;
    const int slot = pos % ring_cap;
    global ushort* k_cache = (global ushort*)(ulong)k_ptrs[sidx];
    global ushort* v_cache = (global ushort*)(ulong)v_ptrs[sidx];

    const long row_stride = (long)2 * Hkv * 128;
    global const ushort* row = kv_in + (long)m * row_stride;
    global const ushort* ks = row + (long)hk * 128;
    global const ushort* vs = row + (long)(Hkv + hk) * 128;

    float x0 = q4df_bf16(ks[lid]);
    float x1 = q4df_bf16(ks[lid + 64]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = q4df_bf16(q4df_f32_to_bf16(x0 * inv_r * q4df_bf16(k_norm_w[lid])));
    x1 = q4df_bf16(q4df_f32_to_bf16(x1 * inv_r * q4df_bf16(k_norm_w[lid + 64])));

    const float angle = (float)pos * inv_freq[lid];
    const float cs = cos(angle);
    const float sn = sin(angle);
    const float y0 = fma(x0, cs, -x1 * sn);
    const float y1 = fma(x1, cs,  x0 * sn);

    const long dst_off = ((long)slot * Hkv + hk) * 128;
    k_cache[dst_off + lid]      = q4df_f32_to_bf16(y0);
    k_cache[dst_off + lid + 64] = q4df_f32_to_bf16(y1);
    v_cache[dst_off + lid]      = vs[lid];
    v_cache[dst_off + lid + 64] = vs[lid + 64];
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_ctx_kv_norm_rope_store_rows_i8(
    global const ushort* restrict kv_in,     // [n_tot, 2*Hkv*128]
    global const ushort* restrict k_norm_w,  // [128]
    global const float*  restrict inv_freq,  // [64]
    global const ulong*  restrict k_ptrs,    // [16] -> k_cache [ring_cap, Hkv, 128] INT8
    global const ulong*  restrict v_ptrs,    // [16] -> v_cache [ring_cap, Hkv, 128] INT8
    global const ulong*  restrict ks_ptrs,   // [16] -> k_scale [ring_cap, Hkv] FP32
    global const ulong*  restrict vs_ptrs,   // [16] -> v_scale [ring_cap, Hkv] FP32
    global const int4*   restrict row_meta,  // [n_tot] {tap_row, pos, slot_idx, 0}
    const int Hkv,
    const int ring_cap,
    const float eps
) {
    const int hk   = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];
    local float sg_mx[8];

    const int4 mt  = row_meta[m];
    const int pos  = mt.y;
    const int sidx = mt.z;
    const int slot = pos % ring_cap;
    global char*  k_cache = (global char*)(ulong)k_ptrs[sidx];
    global char*  v_cache = (global char*)(ulong)v_ptrs[sidx];
    global float* k_scale = (global float*)(ulong)ks_ptrs[sidx];
    global float* v_scale = (global float*)(ulong)vs_ptrs[sidx];

    const long row_stride = (long)2 * Hkv * 128;
    global const ushort* row = kv_in + (long)m * row_stride;
    global const ushort* ks = row + (long)hk * 128;
    global const ushort* vs = row + (long)(Hkv + hk) * 128;

    float x0 = q4df_bf16(ks[lid]);
    float x1 = q4df_bf16(ks[lid + 64]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = q4df_bf16(q4df_f32_to_bf16(x0 * inv_r * q4df_bf16(k_norm_w[lid])));
    x1 = q4df_bf16(q4df_f32_to_bf16(x1 * inv_r * q4df_bf16(k_norm_w[lid + 64])));

    const float angle = (float)pos * inv_freq[lid];
    const float cs = cos(angle);
    const float sn = sin(angle);
    const float k0 = q4df_bf16(q4df_f32_to_bf16(fma(x0, cs, -x1 * sn)));
    const float k1 = q4df_bf16(q4df_f32_to_bf16(fma(x1, cs,  x0 * sn)));
    const float v0 = q4df_bf16(vs[lid]);
    const float v1 = q4df_bf16(vs[lid + 64]);

    const float mk = sub_group_reduce_max(fmax(fabs(k0), fabs(k1)));
    const float mv = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
    if (lane == 0) {
        sg_mx[sg]     = mk;
        sg_mx[4 + sg] = mv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float sk = fmax(fmax(sg_mx[0], sg_mx[1]), fmax(sg_mx[2], sg_mx[3])) / 127.0f;
    const float sv = fmax(fmax(sg_mx[4], sg_mx[5]), fmax(sg_mx[6], sg_mx[7])) / 127.0f;

    const long srow = (long)slot * Hkv + hk;
    const long dst_off = srow * 128;
    k_cache[dst_off + lid]      = q4df_kv_q8(k0, sk);
    k_cache[dst_off + lid + 64] = q4df_kv_q8(k1, sk);
    v_cache[dst_off + lid]      = q4df_kv_q8(v0, sv);
    v_cache[dst_off + lid + 64] = q4df_kv_q8(v1, sv);
    if (lid == 0) {
        k_scale[srow] = sk;
        v_scale[srow] = sv;
    }
}

// -------------------------------------------------------------------------
// 20. Masked/Row-Position Multi-Slot Propose Kernels: collapse C per-slot
//     launches per layer for grouped conv, post-conv residual+inj+norm, and
//     QKV norm+RoPE into ONE launch across all M_tot packed rows (eliminates
//     ~210 tiny launches/round at C=8, ~90 at C=4; bit-exact with per-slot).
// -------------------------------------------------------------------------
kernel void q4df_gconv_masked_bf16(
    global const ushort* restrict x,     // [M_tot, C]
    global const ushort* restrict coeff, // [M_tot, 2, 2, G]
    global const ushort* restrict base,  // [2, 2, C]
    global ushort*       restrict out,   // [M_tot, C]
    const int B,
    const int C,
    const int group_size,
    const int side,
    const uint anchor_mask               // bit p == 1 iff row p is a slot anchor (no p-1 tap)
) {
    const int c = (int)get_global_id(0);
    const int p = (int)get_group_id(1);
    if (c >= C || p >= B) return;

    const int G = C / group_size;
    const int g = c / group_size;

    const long b0_off = ((long)side * 2 + 0) * C + c;
    const long d0_off = (((long)p * 2 + side) * 2 + 0) * G + g;
    const float c0 = q4df_bf16(base[b0_off]) + q4df_bf16(coeff[d0_off]);
    float acc = c0 * q4df_bf16(x[(long)p * C + c]);

    if (((anchor_mask >> p) & 1u) == 0u) {
        const long b1_off = ((long)side * 2 + 1) * C + c;
        const long d1_off = (((long)p * 2 + side) * 2 + 1) * G + g;
        const float c1 = q4df_bf16(base[b1_off]) + q4df_bf16(coeff[d1_off]);
        acc = fma(c1, q4df_bf16(x[(long)(p - 1) * C + c]), acc);
    }
    out[(long)p * C + c] = q4df_f32_to_bf16(acc);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_gconv_post_add_rmsnorm_inj_masked_bf16(
    global const ushort* restrict x,        // [M_tot, H]
    global const ushort* restrict coeff,    // [M_tot, 2, 2, G]
    global const ushort* restrict base,     // [2, 2, H]
    global const ushort*          h_in,     // [M_tot, H]
    global ushort*                h_out,    // [M_tot, H]
    global const ushort*          inj_src,  // [M_tot, H]
    global const ushort* restrict inj_gate, // [H]
    global const ushort* restrict w,        // [H]
    global ushort*       restrict norm_out, // [M_tot, H]
    const int H,
    const int group_size,
    const float eps,
    const int inj,
    const uint anchor_mask
) {
    local float sg_sums[16];
    const int p        = (int)get_group_id(0);
    const int lid      = (int)get_local_id(0);
    const int sg       = lid >> 4;
    const int lane     = lid & 15;
    const int G        = H / group_size;
    const int has_prev = (((anchor_mask >> p) & 1u) == 0u) ? 1 : 0;
    const int use_inj  = inj && has_prev;
    global const ushort* xp = x + (long)p * H;
    global const ushort* xm = has_prev ? (x + (long)(p - 1) * H) : xp;
    global const ushort* d0_row = coeff + ((long)p * 4 + 2) * G;
    global const ushort* d1_row = coeff + ((long)p * 4 + 3) * G;
    global const ushort* hi = h_in + (long)p * H;
    global ushort* ho = h_out + (long)p * H;
    global const ushort* sp = use_inj ? (inj_src + (long)(p - 1) * H) : hi;
    global ushort* orow = norm_out + (long)p * H;

    float sum_sq = 0.0f;
    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 xpv = intel_sub_group_block_read_us8(xp + b);
        const ushort8 b0v = intel_sub_group_block_read_us8(base + (long)2 * H + b);
        const ushort8 d0v = q4df_load_group_delta_us8(d0_row, b, lane, group_size);
        ushort8 xmv = (ushort8)(0), b1v = (ushort8)(0), d1v = (ushort8)(0);
        if (has_prev) {
            xmv = intel_sub_group_block_read_us8(xm + b);
            b1v = intel_sub_group_block_read_us8(base + (long)3 * H + b);
            d1v = q4df_load_group_delta_us8(d1_row, b, lane, group_size);
        }
        const ushort8 dbv = q4df_gconv_step_us8(xpv, xmv, b0v, b1v, d0v, d1v, has_prev);
        const ushort8 hrv = intel_sub_group_block_read_us8(hi + b);
        ushort8 gv = (ushort8)(0), sv = (ushort8)(0);
        if (use_inj) {
            gv = intel_sub_group_block_read_us8(inj_gate + b);
            sv = intel_sub_group_block_read_us8(sp + b);
        }
        ushort8 hbv;
        #define Q4DF_INJM_ADD(K) { \
            float _t = q4df_bf16(hrv.s##K) + q4df_bf16(dbv.s##K); \
            if (use_inj) _t = _t + q4df_bf16(gv.s##K) * q4df_bf16(sv.s##K); \
            const ushort _hb = q4df_f32_to_bf16(_t); \
            hbv.s##K = _hb; \
            const float _hv = q4df_bf16(_hb); \
            sum_sq = fma(_hv, _hv, sum_sq); \
        }
        Q4DF_INJM_ADD(0) Q4DF_INJM_ADD(1) Q4DF_INJM_ADD(2) Q4DF_INJM_ADD(3)
        Q4DF_INJM_ADD(4) Q4DF_INJM_ADD(5) Q4DF_INJM_ADD(6) Q4DF_INJM_ADD(7)
        #undef Q4DF_INJM_ADD
        intel_sub_group_block_write_us8(ho + b, hbv);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_rms = sg_sums[0];

    for (int b = sg * 128; b < H; b += 16 * 128) {
        const ushort8 hbv = intel_sub_group_block_read_us8(ho + b);
        const ushort8 wv  = intel_sub_group_block_read_us8(w + b);
        ushort8 ov;
        #define Q4DF_INJM_NORM(K) ov.s##K = q4df_f32_to_bf16(q4df_bf16(hbv.s##K) * inv_rms * q4df_bf16(wv.s##K));
        Q4DF_INJM_NORM(0) Q4DF_INJM_NORM(1) Q4DF_INJM_NORM(2) Q4DF_INJM_NORM(3)
        Q4DF_INJM_NORM(4) Q4DF_INJM_NORM(5) Q4DF_INJM_NORM(6) Q4DF_INJM_NORM(7)
        #undef Q4DF_INJM_NORM
        intel_sub_group_block_write_us8(orow + b, ov);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_qkv_norm_rope_pos_bf16(
    global const ushort* restrict qkv_in,   // [M_tot, (Hq + 2*Hkv)*128]
    global const ushort* restrict q_norm_w, // [128]
    global const ushort* restrict k_norm_w, // [128]
    global const float*  restrict inv_freq, // [64]
    global ushort*       restrict q_out,    // [M_tot, Hq, 128]
    global ushort*       restrict kb_out,   // [M_tot, Hkv, 128]
    global ushort*       restrict vb_out,   // [M_tot, Hkv, 128]
    global const int*    restrict row_pos,  // [M_tot] absolute RoPE position per row
    const int Hq,
    const int Hkv,
    const float eps
) {
    const int h    = (int)get_group_id(0);
    const int b    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int pos = row_pos[b];
    const long row_stride = (long)(Hq + 2 * Hkv) * 128;
    global const ushort* row = qkv_in + (long)b * row_stride;

    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 128) : (row + (long)(Hq + hk) * 128);
    global const ushort* nw  = is_q ? q_norm_w : k_norm_w;

    float x0 = q4df_bf16(src[lid]);
    float x1 = q4df_bf16(src[lid + 64]);

    const float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 4) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 128.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    x0 = q4df_bf16(q4df_f32_to_bf16(x0 * inv_r * q4df_bf16(nw[lid])));
    x1 = q4df_bf16(q4df_f32_to_bf16(x1 * inv_r * q4df_bf16(nw[lid + 64])));

    const float angle = (float)pos * inv_freq[lid];
    const float cs = cos(angle);
    const float sn = sin(angle);
    const float y0 = fma(x0, cs, -x1 * sn);
    const float y1 = fma(x1, cs,  x0 * sn);

    if (is_q) {
        const long qo = ((long)b * Hq + h) * 128;
        q_out[qo + lid]      = q4df_f32_to_bf16(y0);
        q_out[qo + lid + 64] = q4df_f32_to_bf16(y1);
    } else {
        const long ko = ((long)b * Hkv + hk) * 128;
        kb_out[ko + lid]      = q4df_f32_to_bf16(y0);
        kb_out[ko + lid + 64] = q4df_f32_to_bf16(y1);
        global const ushort* vs = row + (long)(Hq + Hkv + hk) * 128;
        vb_out[ko + lid]      = vs[lid];
        vb_out[ko + lid + 64] = vs[lid + 64];
    }
}
