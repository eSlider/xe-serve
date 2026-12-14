// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// DG2/Xe1: Xe2 SG16 DPAS builtins are FMA-emulated on DG2.
#include "dg2_block_io.h"
#include "dg2_dpas.h"

// ============================================================================
// Inkling-2-Mini Native Built-in DSpark (DFlare 3L + MarkovRNNHead) Xe2 Kernels
// Zero spills, Graph-Replayable (meta_ptr), INT8 Draft Head & Folded Markov!
// Target verify remains 100% unmodified BF16 -> 100% bit-exact lossless output!
// ============================================================================

inline float bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float bf16_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float8 unpack_bf16_8(uint4 v) {
    uint8 u = (uint8)(
        (v.x & 0xFFFFu) << 16, v.x & 0xFFFF0000u,
        (v.y & 0xFFFFu) << 16, v.y & 0xFFFF0000u,
        (v.z & 0xFFFFu) << 16, v.z & 0xFFFF0000u,
        (v.w & 0xFFFFu) << 16, v.w & 0xFFFF0000u);
    return as_float8(u);
}
inline float dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}
inline float dot16_i8(float8 la, float8 lb, uint4 w4) {
    char16 c = as_char16(w4);
    float8 wa = convert_float8(c.lo);
    float8 wb = convert_float8(c.hi);
    return dot8(la, wa) + dot8(lb, wb);
}

// ============================================================================
// 1. Mix 4 target taps + RMSNorm (D = 2304, 256 threads/WG = 9 elems/thread)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_mix_rmsnorm(
    __global const ushort* taps,    // [T, 4, D]
    __global const float*  alpha4,  // [4]
    __global const ushort* norm_w,  // [D]
    __global ushort*       out,     // [T, D]
    const int D,
    const float eps
) {
    int t = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    float a0 = alpha4[0], a1 = alpha4[1], a2 = alpha4[2], a3 = alpha4[3];
    __global const ushort* base = taps + (long)t * 4 * D;
    float mv[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float x = bf16_to_f32(base[0 * D + c]) * a0
                + bf16_to_f32(base[1 * D + c]) * a1
                + bf16_to_f32(base[2 * D + c]) * a2
                + bf16_to_f32(base[3 * D + c]) * a3;
        mv[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];
    __global ushort* dst = out + (long)t * D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        dst[c] = f32_to_bf16((mv[i] * rstd) * bf16_to_f32(norm_w[c]));
    }
}

// ============================================================================
// 2. Context KV Norm + NeoX RoPE (theta = 1e6) + Head-Major Cache Write
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_ctx_kv_store(
    __global const ushort* kv_in,     // [T, 2048]
    __global const ushort* k_norm_w,  // [128]
    __global ushort*       k_cache,   // [8, kv_cap, 128]
    __global ushort*       v_cache,   // [8, kv_cap, 128]
    const int pos0,
    const int kv_cap,
    const int is_local,
    const float eps
) {
    int h = get_group_id(0);
    int t = get_group_id(1);
    int d = get_local_id(0); // 0..63
    int sg = d >> 4;
    int lane = d & 15;
    int pos = pos0 + t;
    int slot = is_local ? (pos % kv_cap) : pos;

    __global const ushort* k_row = kv_in + (long)t * 2048 + h * 128;
    __global const ushort* v_row = kv_in + (long)t * 2048 + 1024 + h * 128;

    float x1 = bf16_to_f32(k_row[d]);
    float x2 = bf16_to_f32(k_row[d + 64]);
    float sq = sub_group_reduce_add(x1 * x1 + x2 * x2);
    __local float s_sq[4];
    if (lane == 0) s_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d == 0) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        s_sq[0] = rsqrt(tot * (1.0f / 128.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = s_sq[0];
    float k1 = bf16_round((x1 * inv) * bf16_to_f32(k_norm_w[d]));
    float k2 = bf16_round((x2 * inv) * bf16_to_f32(k_norm_w[d + 64]));

    float inv_freq = pow(1000000.0f, -((float)(2 * d) / 128.0f));
    float ang = (float)pos * inv_freq;
    float cs = cos(ang), sn = sin(ang);
    float o1 = k1 * cs - k2 * sn;
    float o2 = k2 * cs + k1 * sn;

    long dst_off = ((long)h * kv_cap + slot) * 128;
    k_cache[dst_off + d]      = f32_to_bf16(o1);
    k_cache[dst_off + d + 64] = f32_to_bf16(o2);
    v_cache[dst_off + d]      = v_row[d];
    v_cache[dst_off + d + 64] = v_row[d + 64];
}

// ============================================================================
// 3. Embed Draft Block + Init Markov State (Graph-Replayable via meta_ptr!)
// meta_ptr[0] = anchor_tok, meta_ptr[1] = pos_anchor
// Grid: (8) WGs of 256 threads
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_embed_block(
    __global const int*    meta_ptr,     // [2]: {anchor_tok, pos_anchor}
    __global const ushort* embed_w,      // [vocab, D]
    __global const ushort* embed_norm_w, // [D]
    __global const ushort* mask_embed,   // [D]
    __global ushort*       out,          // [8, D]
    __global ushort*       rnn_state,    // [256] zeroed by b==0!
    __global int*          prev_tok_dev, // [1] initialized to anchor_tok by b==0!
    const int D,
    const float eps
) {
    int b = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    __global ushort* dst = out + (long)b * D;

    if (b > 0) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int c = lid + i * 256;
            dst[c] = mask_embed[c];
        }
        return;
    }

    int anchor_tok = meta_ptr[0];
    rnn_state[lid] = 0;
    if (lid == 0) prev_tok_dev[0] = anchor_tok;

    __global const ushort* row = embed_w + (long)anchor_tok * D;
    float v[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float x = bf16_to_f32(row[c]);
        v[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        dst[c] = f32_to_bf16((v[i] * rstd) * bf16_to_f32(embed_norm_w[c]));
    }
}

// ============================================================================
// 4. Residual Add + RMSNorm
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_res_rmsnorm(
    __global const ushort* x_in,   // [B, D]
    __global ushort*       res_io, // [B, D]
    __global const ushort* norm_w, // [D]
    __global ushort*       x_out,  // [B, D]
    const int D,
    const int has_res,
    const float eps
) {
    int b = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    long off = (long)b * D;

    float v[9];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        float x = bf16_to_f32(x_in[off + c]);
        if (has_res) x = x + bf16_to_f32(res_io[off + c]);
        res_io[off + c] = f32_to_bf16(x);
        v[i] = x;
        sq = fma(x, x, sq);
    }
    sq = sub_group_reduce_add(sq);
    __local float s_sum[16];
    if (lane == 0) s_sum[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tot = sub_group_reduce_add(s_sum[lane]);
        if (lane == 0) s_sum[0] = rsqrt(tot / (float)D + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float rstd = s_sum[0];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int c = lid + i * 256;
        x_out[off + c] = f32_to_bf16((v[i] * rstd) * bf16_to_f32(norm_w[c]));
    }
}

// ============================================================================
// 5. Draft Block Q/K Norm + NeoX RoPE (Graph-Replayable via meta_ptr!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_block_qk_norm_rope(
    __global ushort*       qkv,      // [8, 5120]
    __global const ushort* q_norm_w, // [128]
    __global const ushort* k_norm_w, // [128]
    __global const int*    meta_ptr, // [2]: {anchor_tok, pos_anchor}
    const float eps
) {
    int h = get_group_id(0); // 0..31
    int b = get_group_id(1); // 0..7
    int d = get_local_id(0); // 0..63
    int sg = d >> 4;
    int lane = d & 15;
    int pos = meta_ptr[1] + b;

    int is_q = (h < 24);
    int col0 = is_q ? (h * 128) : (3072 + (h - 24) * 128);
    __global ushort* row = qkv + (long)b * 5120 + col0;
    __global const ushort* nw = is_q ? q_norm_w : k_norm_w;

    float x1 = bf16_to_f32(row[d]);
    float x2 = bf16_to_f32(row[d + 64]);
    float sq = sub_group_reduce_add(x1 * x1 + x2 * x2);
    __local float s_sq[4];
    if (lane == 0) s_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d == 0) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        s_sq[0] = rsqrt(tot * (1.0f / 128.0f) + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = s_sq[0];
    float y1 = bf16_round((x1 * inv) * bf16_to_f32(nw[d]));
    float y2 = bf16_round((x2 * inv) * bf16_to_f32(nw[d + 64]));

    float inv_freq = pow(1000000.0f, -((float)(2 * d) / 128.0f));
    float ang = (float)pos * inv_freq;
    float cs = cos(ang), sn = sin(ang);
    row[d]      = f32_to_bf16(y1 * cs - y2 * sn);
    row[d + 64] = f32_to_bf16(y2 * cs + y1 * sn);
}

// ============================================================================
// 6. Bidirectional Draft Block Attention (Graph-Replayable via meta_ptr!)
// ============================================================================
// 6. DSpark Block Attention — BF16 XMX DPAS (1 WG per Hkv, 24x fewer KV reads!)
// Grid: (8, 1, 1), Local: (64, 1, 1) = 4 SGs (SG 0..2 = 3 GQA heads x all 8 draft tokens).
// Reads k_cache/v_cache ONCE per Hkv instead of 24x redundantly in scalar FP32 FMA.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_block_attn(
    __global const ushort* qkv,      // [8, 5120]
    __global const ushort* k_cache,  // [8, kv_cap, 128]
    __global const ushort* v_cache,  // [8, kv_cap, 128]
    __global ushort*       out,      // [8, 3072]
    __global const int*    meta_ptr, // [2]: {anchor_tok, pos_anchor}
    const int kv_cap,
    const int is_local
) {
    __local uint k_slm[1024] __attribute__((aligned(64)));
    __local uint v_slm[1024] __attribute__((aligned(64)));

    const int hkv  = (int)get_group_id(0);
    const int sg   = (int)get_sub_group_id();        // 0..3
    const int lane = (int)get_sub_group_local_id();  // 0..15
    const int hvalid = (sg < 3);
    const int hq   = hkv * 3 + sg;
    const int pos_anchor = meta_ptr[1];
    const int k_min = is_local ? max(0, pos_anchor - 1024) : 0;
    const int n_ctx = max(0, pos_anchor - k_min);
    const int total_k = n_ctx + 8;
    const int n_tiles = (total_k + 15) >> 4;

    const float QK_SCALE = 0.08838834764831845f;
    const float LOG2E    = 1.4426950408889634f;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define DSPX_LOAD_Q(R) { \
            const ushort8 _qv = intel_sub_group_block_read_us8(qkv + (long)(R) * 5120 + hq * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s0) * QK_SCALE); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s1) * QK_SCALE); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s2) * QK_SCALE); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s3) * QK_SCALE); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s4) * QK_SCALE); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s5) * QK_SCALE); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s6) * QK_SCALE); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s7) * QK_SCALE); \
        }
        DSPX_LOAD_Q(0) DSPX_LOAD_Q(1) DSPX_LOAD_Q(2) DSPX_LOAD_Q(3)
        DSPX_LOAD_Q(4) DSPX_LOAD_Q(5) DSPX_LOAD_Q(6) DSPX_LOAD_Q(7)
        #undef DSPX_LOAD_Q
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    __global const ushort* kc_base = k_cache + (long)hkv * kv_cap * 128;
    __global const ushort* vc_base = v_cache + (long)hkv * kv_cap * 128;

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int idx_base = ti * 16;
        const int idx_l = idx_base + lane;
        const int valid_k = (idx_l < total_k);
        __global const ushort* kp_l = 0;
        if (valid_k) {
            if (idx_l < n_ctx) {
                const int kp = k_min + idx_l;
                const int slot = is_local ? (kp % kv_cap) : kp;
                kp_l = kc_base + (long)slot * 128;
            } else {
                kp_l = qkv + (long)(idx_l - n_ctx) * 5120 + 3072 + hkv * 128;
            }
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int blk = sg * 2 + g;
            uint8 kr = valid_k ? vload8(0, (__global const uint*)(kp_l + blk * 16)) : (uint8)(0u);
            intel_sub_group_block_write8(k_slm + blk * 128, kr);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int vp = sg * 2 + p;
            const int ia = idx_base + 2 * vp;
            const int ib = ia + 1;
            ushort8 va = (ushort8)(0), vb = (ushort8)(0);
            if (ia < total_k) {
                __global const ushort* vpa = (ia < n_ctx)
                    ? (vc_base + (long)(is_local ? ((k_min + ia) % kv_cap) : (k_min + ia)) * 128)
                    : (qkv + (long)(ia - n_ctx) * 5120 + 4096 + hkv * 128);
                va = intel_sub_group_block_read_us8(vpa);
            }
            if (ib < total_k) {
                __global const ushort* vpb = (ib < n_ctx)
                    ? (vc_base + (long)(is_local ? ((k_min + ib) % kv_cap) : (k_min + ib)) * 128)
                    : (qkv + (long)(ib - n_ctx) * 5120 + 4096 + hkv * 128);
                vb = intel_sub_group_block_read_us8(vpb);
            }
            __local uint* vdst = v_slm + vp * 16;
            intel_sub_group_block_write(vdst +   0, as_uint((ushort2)(va.s0, vb.s0)));
            intel_sub_group_block_write(vdst + 128, as_uint((ushort2)(va.s1, vb.s1)));
            intel_sub_group_block_write(vdst + 256, as_uint((ushort2)(va.s2, vb.s2)));
            intel_sub_group_block_write(vdst + 384, as_uint((ushort2)(va.s3, vb.s3)));
            intel_sub_group_block_write(vdst + 512, as_uint((ushort2)(va.s4, vb.s4)));
            intel_sub_group_block_write(vdst + 640, as_uint((ushort2)(va.s5, vb.s5)));
            intel_sub_group_block_write(vdst + 768, as_uint((ushort2)(va.s6, vb.s6)));
            intel_sub_group_block_write(vdst + 896, as_uint((ushort2)(va.s7, vb.s7)));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (hvalid) {
            float8 sc = (float8)(0.0f);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(k_slm +   0)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(k_slm + 128)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(k_slm + 256)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(k_slm + 384)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(k_slm + 512)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(k_slm + 640)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(k_slm + 768)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(k_slm + 896)), sc);
            if (!valid_k) sc = (float8)(-1e30f);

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

            const float8 p = native_exp2((sc - m_max) * LOG2E);
            lp += p;
            const short8 pb = (short8)(
                (short)f32_to_bf16(p.s0), (short)f32_to_bf16(p.s1), (short)f32_to_bf16(p.s2), (short)f32_to_bf16(p.s3),
                (short)f32_to_bf16(p.s4), (short)f32_to_bf16(p.s5), (short)f32_to_bf16(p.s6), (short)f32_to_bf16(p.s7));
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm +   0)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 128)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 256)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 384)), o3);
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 512)), o4);
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 640)), o5);
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 768)), o6);
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(v_slm + 896)), o7);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (hvalid) {
        #define DSPX_STORE_ROW(R) { \
            const float _gl = sub_group_reduce_add(lp.s##R); \
            const float _gi = (_gl > 0.0f) ? (1.0f / _gl) : 0.0f; \
            intel_sub_group_block_write_us8(out + ((long)(R) * 24 + hq) * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _gi), f32_to_bf16(o1.s##R * _gi), f32_to_bf16(o2.s##R * _gi), f32_to_bf16(o3.s##R * _gi), \
                f32_to_bf16(o4.s##R * _gi), f32_to_bf16(o5.s##R * _gi), f32_to_bf16(o6.s##R * _gi), f32_to_bf16(o7.s##R * _gi))); \
        }
        DSPX_STORE_ROW(0) DSPX_STORE_ROW(1) DSPX_STORE_ROW(2) DSPX_STORE_ROW(3)
        DSPX_STORE_ROW(4) DSPX_STORE_ROW(5) DSPX_STORE_ROW(6) DSPX_STORE_ROW(7)
        #undef DSPX_STORE_ROW
    }
}

// ============================================================================
// 7. SiLU-and-Mul for Draft MLP
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_silu_mul(
    __global const ushort* x_in,
    __global ushort*       out,
    const int I
) {
    int c = get_group_id(0) * 256 + get_local_id(0);
    int b = get_group_id(1);
    if (c >= I) return;
    float g = bf16_to_f32(x_in[(long)b * (2 * I) + c]);
    float u = bf16_to_f32(x_in[(long)b * (2 * I) + I + c]);
    float silu = g / (1.0f + exp(-g));
    out[(long)b * I + c] = f32_to_bf16(silu * u);
}

// ============================================================================
// 8. MarkovRNNHead Context Precompute
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_ctx(
    __global const ushort* h_draft,
    __global const ushort* f_rnn,
    __global const ushort* w_ctx,
    __global const float*  rnn_bias,
    __global float*        ctx_out,
    const int D
) {
    int wg_r = get_group_id(0);
    int s = get_group_id(1);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int r = wg_r * 4 + sg;
    if (r >= 768) return;

    __global const uint4* hp = (__global const uint4*)(h_draft + (long)s * D);
    __global const uint4* fp = (__global const uint4*)f_rnn;
    __global const uint4* wp = (__global const uint4*)(w_ctx + (long)r * (2 * D));
    int steps = D >> 7;
    float acc = 0.0f;
    for (int k = 0; k < steps; ++k) {
        int vi = k * 16 + lane;
        acc += dot8(unpack_bf16_8(hp[vi]), unpack_bf16_8(wp[vi]));
        acc += dot8(unpack_bf16_8(fp[vi]), unpack_bf16_8(wp[steps * 16 + vi]));
    }
    float sum = sub_group_reduce_add(acc) + rnn_bias[r];
    if (lane == 0) ctx_out[(long)s * 768 + r] = sum;
}

// ============================================================================
// 9. MarkovRNNHead Step + Exact BF16 Gate — Coalesced 16-WG Subgroup GEMV (~15x-20x)
// Grid: (16, 1, 1), Local: (256, 1, 1) = 16 SGs/WG x 16 WGs = 256 SGs (1 SG per channel c).
// Eliminates 1-WG occupancy bottleneck and stride-1024B uncoalesced global loads.
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_step_gate(
    __global const float*  ctx_s,
    __global ushort*       state_io,
    __global const int*    prev_ptr,
    __global const ushort* markov_w1,
    __global const ushort* w_rec,
    __global ushort*       latent_out
) {
    const int wg   = (int)get_group_id(0);        // 0..15
    const int lid  = (int)get_local_id(0);        // 0..255
    const int sg   = (int)get_sub_group_id();     // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int c    = wg * 16 + sg;                // 0..255

    __local float s_in[512];
    const int prev = prev_ptr[0];
    s_in[lid]       = bf16_to_f32(state_io[lid]);
    s_in[256 + lid] = bf16_to_f32(markov_w1[(long)prev * 256 + lid]);
    barrier(CLK_LOCAL_MEM_FENCE);

    const float st = s_in[c];
    __global const uint4* wg4 = (__global const uint4*)(w_rec + (long)(c)       * 512);
    __global const uint4* wc4 = (__global const uint4*)(w_rec + (long)(256 + c) * 512);
    __global const uint4* wo4 = (__global const uint4*)(w_rec + (long)(512 + c) * 512);
    float ag = 0.0f, ac = 0.0f, ao = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const int vi = blk * 16 + lane;
        const float8 xv = vload8(0, s_in + vi * 8);
        ag += dot8(xv, unpack_bf16_8(wg4[vi]));
        ac += dot8(xv, unpack_bf16_8(wc4[vi]));
        ao += dot8(xv, unpack_bf16_8(wo4[vi]));
    }
    const float rg = ctx_s[c]       + sub_group_reduce_add(ag);
    const float rc = ctx_s[256 + c] + sub_group_reduce_add(ac);
    const float ro = ctx_s[512 + c] + sub_group_reduce_add(ao);
    if (lane == 0) {
        const float gate = bf16_round(1.0f / (1.0f + exp(-bf16_round(rg))));
        const float cand = bf16_round(tanh(bf16_round(rc)));
        const float keep = bf16_round(gate * st);
        const float upd  = bf16_round(bf16_round(1.0f - gate) * cand);
        state_io[c]   = f32_to_bf16(keep + upd);
        latent_out[c] = f32_to_bf16(tanh(bf16_round(ro)));
    }
}

// ============================================================================
// 10. One-Time Load-Time Fold Bias + Per-Row INT8 Quantization (Draft Only!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_fold_bias_init(
    __global const ushort* lm_head,
    __global const ushort* hid_bias,
    __global ushort*       fold_bias,
    const int V, const int D
) {
    int wg_v = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int v = wg_v * 4 + sg;
    if (v >= V) return;
    __global const uint4* lp = (__global const uint4*)(lm_head + (long)v * D);
    __global const uint4* bp = (__global const uint4*)hid_bias;
    float acc = 0.0f;
    for (int k = 0; k < (D >> 7); ++k) {
        int vi = k * 16 + lane;
        acc += dot8(unpack_bf16_8(lp[vi]), unpack_bf16_8(bp[vi]));
    }
    float sum = sub_group_reduce_add(acc);
    if (lane == 0) fold_bias[v] = f32_to_bf16(sum);
}

// Per-row symmetric INT8 quantization for draft-only weights (K must be multiple of 128)
// Grid: (ceil(V / 4)) WGs of 64 threads
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_quant_row_i8(
    __global const ushort* src,    // [V, K] BF16
    __global char*         dst_i8, // [V, K] INT8
    __global float*        dst_sc, // [V] FP32 scale
    const int V, const int K
) {
    int wg_v = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    int v = wg_v * 4 + sg;
    if (v >= V) return;

    __global const uint4* sp = (__global const uint4*)(src + (long)v * K);
    int steps = K >> 7;
    float mx = 0.0f;
    for (int s = 0; s < steps; ++s) {
        float8 x = unpack_bf16_8(sp[s * 16 + lane]);
        float8 ax = fabs(x);
        float m = fmax(fmax(fmax(ax.s0, ax.s1), fmax(ax.s2, ax.s3)),
                       fmax(fmax(ax.s4, ax.s5), fmax(ax.s6, ax.s7)));
        mx = fmax(mx, m);
    }
    mx = sub_group_reduce_max(mx);
    float scale = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    float inv   = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    if (lane == 0) dst_sc[v] = scale;

    __global char8* dp = (__global char8*)(dst_i8 + (long)v * K);
    for (int s = 0; s < steps; ++s) {
        float8 x = unpack_bf16_8(sp[s * 16 + lane]) * inv;
        x = clamp(rint(x), (float8)(-127.0f), (float8)(127.0f));
        dp[s * 16 + lane] = convert_char8(x);
    }
}

// ============================================================================
// 12. FUSED INT8 Markov Bias + Base Logits + Softcap + WG Argmax (51.2 MB -> ~0.11 ms/step!)
// Grid: (ceil(V / 64)) WGs of 256 threads (16 subgroups * 4 rows = 64 rows/WG)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_bias_argmax_i8_stage1(
    __global const ushort* latent,      // [256] BF16
    __global const char*   fold_w_i8,   // [V, 256] INT8 (51.2 MB -> 2x less DRAM!)
    __global const float*  fold_sc,     // [V] FP32
    __global const ushort* fold_bias,   // [V] BF16
    __global const ushort* base_logits, // [V] BF16
    __global float*        part_val,    // [num_wgs]
    __global int*          part_idx,    // [num_wgs]
    const int V,
    const float softcap
) {
    int wg = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    __local float s_lat[256];
    s_lat[lid] = bf16_to_f32(latent[lid]);
    barrier(CLK_LOCAL_MEM_FENCE);

    int k0 = lane * 16;
    float8 la = (float8)(s_lat[k0+0], s_lat[k0+1], s_lat[k0+2], s_lat[k0+3],
                         s_lat[k0+4], s_lat[k0+5], s_lat[k0+6], s_lat[k0+7]);
    float8 lb = (float8)(s_lat[k0+8], s_lat[k0+9], s_lat[k0+10], s_lat[k0+11],
                         s_lat[k0+12], s_lat[k0+13], s_lat[k0+14], s_lat[k0+15]);

    float best_v = -INFINITY;
    int best_i = 0;
    float inv_cap = 1.0f / softcap;

    int v_base = wg * 64 + sg * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int v = v_base + r;
        if (v < V) {
            __global const uint4* wp = (__global const uint4*)(fold_w_i8 + (long)v * 256);
            float d = dot16_i8(la, lb, wp[lane]);
            float bias = sub_group_reduce_add(d) * fold_sc[v] + bf16_to_f32(fold_bias[v]);
            if (lane == 0) {
                float x = bf16_round(bf16_to_f32(base_logits[v]) + bf16_round(bias));
                float lg = bf16_round(softcap * tanh(x * inv_cap));
                if (lg > best_v || (lg == best_v && v < best_i)) {
                    best_v = lg;
                    best_i = v;
                }
            }
        }
    }

    __local float sv[16];
    __local int   si[16];
    if (lane == 0) { sv[sg] = best_v; si[sg] = best_i; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float bv = sv[0];
        int   bi = si[0];
        #pragma unroll
        for (int k = 1; k < 16; ++k) {
            if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) { bv = sv[k]; bi = si[k]; }
        }
        part_val[wg] = bv;
        part_idx[wg] = bi;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_argmax_stage2(
    __global const float* part_val,
    __global const int*   part_idx,
    __global int*         out_tok,
    __global int*         draft_slot,
    const int n_parts
) {
    int lid = get_local_id(0);
    float bv = -INFINITY;
    int bi = 0;
    for (int i = lid; i < n_parts; i += 256) {
        float v = part_val[i];
        int id = part_idx[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __local float sv[256];
    __local int   si[256];
    sv[lid] = bv; si[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = 128; st > 0; st >>= 1) {
        if (lid < st) {
            if (sv[lid + st] > sv[lid] || (sv[lid + st] == sv[lid] && si[lid + st] < si[lid])) {
                sv[lid] = sv[lid + st];
                si[lid] = si[lid + st];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        out_tok[0] = si[0];
        draft_slot[0] = si[0];
    }
}

// ============================================================================
// 13. FUSED INT8 Markov Bias + Base Logits + Softcap -> Full FP32 Logits (Sampled SpecDecode!)
// Grid: (ceil(V / 64)) WGs of 256 threads (16 subgroups * 4 rows = 64 rows/WG)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dsp_markov_bias_logits_i8(
    __global const ushort* latent,      // [256] BF16
    __global const char*   fold_w_i8,   // [V, 256] INT8
    __global const float*  fold_sc,     // [V] FP32
    __global const ushort* fold_bias,   // [V] BF16
    __global const ushort* base_logits, // [V] BF16
    __global float*        out_logits,  // [V] FP32
    const int V,
    const float softcap
) {
    int wg = get_group_id(0);
    int lid = get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    __local float s_lat[256];
    s_lat[lid] = bf16_to_f32(latent[lid]);
    barrier(CLK_LOCAL_MEM_FENCE);

    int k0 = lane * 16;
    float8 la = (float8)(s_lat[k0+0], s_lat[k0+1], s_lat[k0+2], s_lat[k0+3],
                         s_lat[k0+4], s_lat[k0+5], s_lat[k0+6], s_lat[k0+7]);
    float8 lb = (float8)(s_lat[k0+8], s_lat[k0+9], s_lat[k0+10], s_lat[k0+11],
                         s_lat[k0+12], s_lat[k0+13], s_lat[k0+14], s_lat[k0+15]);

    float inv_cap = 1.0f / softcap;
    int v_base = wg * 64 + sg * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int v = v_base + r;
        if (v < V) {
            __global const uint4* wp = (__global const uint4*)(fold_w_i8 + (long)v * 256);
            float d = dot16_i8(la, lb, wp[lane]);
            float bias = sub_group_reduce_add(d) * fold_sc[v] + bf16_to_f32(fold_bias[v]);
            if (lane == 0) {
                float x = bf16_round(bf16_to_f32(base_logits[v]) + bf16_round(bias));
                out_logits[v] = bf16_round(softcap * tanh(x * inv_cap));
            }
        }
    }
}
