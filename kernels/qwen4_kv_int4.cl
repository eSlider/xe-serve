// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#include "dg2_dpas.h"
// Qwen4 QSA KV cache in packed symmetric INT4 (--kv-quant int4), head_dim 256.
//
// Storage per (token, kv head), for K and for V:
//   cache  128 bytes: byte j holds dim 2j (low nibble) and dim 2j+1 (high nibble), each as q + 8, q in [-7, +7]
//   scale  8 x FP16:  one per 32-dim group, amax / 7 rounded up
//   value  = (nibble - 8) * scale[dim / 32]
//
// The same source is built twice: 256 GRF for the XMX prefill kernel, 128 GRF for the four decode kernels.
// Gate: 0 register spills on bmg_g21 and bmg_g31 (kernels/build_all.sh).

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}

// 8 consecutive dims of a packed row (one dword) as unscaled values.
inline float8 q4i4_unpack8(uint u) {
    const uint8 n = ((uint8)(u) >> (uint8)(0u, 4u, 8u, 12u, 16u, 20u, 24u, 28u)) & 0xFu;
    return convert_float8(as_int8(n) - 8);
}

// Scale of a group with absolute maximum amax, as raw FP16 bits. Rounded up so |x| / scale never exceeds 7.
inline ushort q4i4_scale_bits(float amax) {
    ushort bits;
    vstore_half_rtp(fmin(amax / 7.0f, 65504.0f), 0, (half*)&bits);
    return bits;
}

inline uchar q4i4_pack_pair(float a, float b, float inv_scale) {
    const int qa = convert_int(clamp(rint(a * inv_scale), -7.0f, 7.0f));
    const int qb = convert_int(clamp(rint(b * inv_scale), -7.0f, 7.0f));
    return (uchar)((qa + 8) | ((qb + 8) << 4));
}

// Quantize one 32-dim group held by a sub-group (lane = byte: dims 2*lane, 2*lane + 1) and store
// its 16 bytes and its scale.
__attribute__((always_inline))
inline void q4i4_store_group(float a, float b, global uchar* restrict bytes, global ushort* restrict scale) {
    const ushort bits = q4i4_scale_bits(sub_group_reduce_max(fmax(fabs(a), fabs(b))));
    const float s = vload_half(0, (const half*)&bits);
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    const int lane = (int)get_sub_group_local_id();
    bytes[lane] = q4i4_pack_pair(a, b, inv);
    if (lane == 0) *scale = bits;
}

// =========================================================================
// 1. QKV+Gate split, (1+w) QK-norm, partial RoPE, INT4 KV store. Same Q / gate / RoPE math as
//    qwen4_qkv_gate_norm_rope_store_i8. Grid: (Hq + Hkv, M, 1), Local: (128, 1, 1).
//    SG s of a KV head quantizes dims 32s .. 32s+31: K comes from SLM (RoPE pairs dim i with i+32,
//    which belong to different groups), V straight from the projection output.
//    is_mrope is a literal at both call sites.
// =========================================================================
__attribute__((always_inline))
inline void q4i4_qkv_gate_store(
    const int is_mrope,
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict kv_positions,// [M] KV cache slot index
    global const int*    restrict mrope_pos,   // [M * 3] (T, H, W), MRoPE only
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global uchar*        restrict k_cache,     // [max_seq, Hkv, 128] packed INT4
    global uchar*        restrict v_cache,     // [max_seq, Hkv, 128] packed INT4
    global half*         restrict k_scale,     // [max_seq, Hkv, 8] FP16
    global half*         restrict v_scale,     // [max_seq, Hkv, 8] FP16
    const int Hq,
    const int Hkv,
    const float eps,
    local float* restrict sg_sq,               // [8]
    local float* restrict k_slm                // [256] normed and rotated K
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0); // 0..127
    const int sg   = lid >> 4;
    const int lane = lid & 15;

    const int kv_pos = kv_positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512)
                                    : (row + (long)Hq * 512 + (long)hk * 256);

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float x0 = bf16_to_f32(src[idx0]);
    float x1 = bf16_to_f32(src[idx1]);

    const float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_r = sg_sq[0];

    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * (1.0f + bf16_to_f32(nw[idx0]))));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * (1.0f + bf16_to_f32(nw[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        const int rope_pos = is_mrope ? mrope_pos[m * 3 + lid % 3] : kv_pos;
        const float angle = (float)rope_pos * inv_freq[lid];
        const float cs = cos(angle);
        const float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }

    if (is_q) {
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        qd[idx0] = f32_to_bf16(y0);
        qd[idx1] = f32_to_bf16(y1);
        global const ushort* gs = row + (long)h * 512 + 256;
        global ushort* gd = gate_out + ((long)m * Hq + h) * 256;
        gd[idx0] = gs[idx0];
        gd[idx1] = gs[idx1];
    } else {
        k_slm[idx0] = y0;
        k_slm[idx1] = y1;
        barrier(CLK_LOCAL_MEM_FENCE);

        const long kv_row = (long)kv_pos * Hkv + hk;
        q4i4_store_group(k_slm[32 * sg + 2 * lane], k_slm[32 * sg + 2 * lane + 1],
                         k_cache + kv_row * 128 + sg * 16, (global ushort*)k_scale + kv_row * 8 + sg);

        const uint v = intel_sub_group_block_read(
            (global const uint*)(row + (long)Hq * 512 + (long)(Hkv + hk) * 256) + sg * 16);
        q4i4_store_group(bf16_to_f32((ushort)v), bf16_to_f32((ushort)(v >> 16)),
                         v_cache + kv_row * 128 + sg * 16, (global ushort*)v_scale + kv_row * 8 + sg);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_norm_rope_store_i4(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global uchar*        restrict k_cache,     // [max_seq, Hkv, 128] packed INT4
    global uchar*        restrict v_cache,     // [max_seq, Hkv, 128] packed INT4
    global half*         restrict k_scale,     // [max_seq, Hkv, 8] FP16
    global half*         restrict v_scale,     // [max_seq, Hkv, 8] FP16
    const int Hq,
    const int Hkv,
    const float eps
) {
    local float sg_sq[8];
    local float k_slm[256];
    q4i4_qkv_gate_store(0, qkv_gate_in, positions, (global const int*)0, inv_freq, q_norm_w, k_norm_w,
                        q_out, gate_out, k_cache, v_cache, k_scale, v_scale, Hq, Hkv, eps, sg_sq, k_slm);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_norm_mrope_store_i4(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict kv_positions,// [M] KV cache slot index
    global const int*    restrict mrope_pos,   // [M * 3] (T, H, W) positions
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    global uchar*        restrict k_cache,     // [max_seq, Hkv, 128] packed INT4
    global uchar*        restrict v_cache,     // [max_seq, Hkv, 128] packed INT4
    global half*         restrict k_scale,     // [max_seq, Hkv, 8] FP16
    global half*         restrict v_scale,     // [max_seq, Hkv, 8] FP16
    const int Hq,
    const int Hkv,
    const float eps
) {
    local float sg_sq[8];
    local float k_slm[256];
    q4i4_qkv_gate_store(1, qkv_gate_in, kv_positions, mrope_pos, inv_freq, q_norm_w, k_norm_w,
                        q_out, gate_out, k_cache, v_cache, k_scale, v_scale, Hq, Hkv, eps, sg_sq, k_slm);
}

// =========================================================================
// 2. Dense decode attention, INT4 KV. Same grid, splits and outputs as qwen4_attn_gqa_i8_d256.
//    A lane holds dims 8*lane .. 8*lane+7 and 128 + 8*lane ..: each run is one packed dword
//    inside one scale group (lane / 4 and 4 + lane / 4).
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_attn_gqa_i4_d256(
    global const ushort* restrict q_in,
    global const uchar*  restrict k_cache,
    global const uchar*  restrict v_cache,
    global const half*   restrict k_scale,
    global const half*   restrict v_scale,
    global const int*    restrict positions,
    global float*        restrict mid_o,
    global float*        restrict mid_ml,
    global ushort*       restrict out_direct,
    const int Hq,
    const int Hkv,
    const int D,
    const int num_splits,
    const int sliding_window,
    const int ring_cap,
    const float scale
) {
    int sp   = (int)get_group_id(0);
    int hkv  = (int)get_group_id(1);
    int m    = (int)get_group_id(2);
    int sg   = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int G    = Hq / Hkv;
    int hq   = hkv * G + sg;

    int pos = positions[m];
    int row_splits;
    if (sliding_window > 0) {
        row_splits = (pos < 128) ? 1 : 16;
    } else {
        row_splits = (pos < 16) ? 1 : ((pos < 128) ? 4 : ((pos < 2048) ? 16 :
                     ((pos < 8192) ? 16 : ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128)))));
    }
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    int t_end = pos + 1;
    int total_len = t_end - t_start;
    int chunk = (total_len + row_splits - 1) / row_splits;
    int s0 = t_start + sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;

    float8 qv[2];
    float8 ov[2];
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        uint4 pk = qptr[v * 16 + lane];
        qv[v] = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
        ) * scale;
        ov[v] = (float8)(0.0f);
    }

    const float LOG2E = 1.4426950408889634f;
    const int grp = lane >> 2;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int t = s0; t < s1; ++t) {
        int slot = (ring_cap > 0) ? (t % ring_cap) : t;
        const long kv_row = (long)slot * Hkv + hkv;
        global const uint* kptr = (global const uint*)(k_cache + kv_row * (D >> 1));
        global const uint* vptr = (global const uint*)(v_cache + kv_row * (D >> 1));
        // Issue K, V, and scales together so the V fetch overlaps dot/reduce/exp2.
        const uint k0_p = kptr[lane];
        const uint k1_p = kptr[16 + lane];
        const uint v0_p = vptr[lane];
        const uint v1_p = vptr[16 + lane];
        const float ks0 = vload_half(kv_row * 8 + grp, k_scale);
        const float ks1 = vload_half(kv_row * 8 + 4 + grp, k_scale);
        const float vs0 = vload_half(kv_row * 8 + grp, v_scale);
        const float vs1 = vload_half(kv_row * 8 + 4 + grp, v_scale);
        const float8 kf0 = q4i4_unpack8(k0_p);
        const float8 kf1 = q4i4_unpack8(k1_p);
        float d0 = 0.0f, d1 = 0.0f;
        d0 = fma(qv[0].s0, kf0.s0, d0); d0 = fma(qv[0].s1, kf0.s1, d0);
        d0 = fma(qv[0].s2, kf0.s2, d0); d0 = fma(qv[0].s3, kf0.s3, d0);
        d0 = fma(qv[0].s4, kf0.s4, d0); d0 = fma(qv[0].s5, kf0.s5, d0);
        d0 = fma(qv[0].s6, kf0.s6, d0); d0 = fma(qv[0].s7, kf0.s7, d0);
        d1 = fma(qv[1].s0, kf1.s0, d1); d1 = fma(qv[1].s1, kf1.s1, d1);
        d1 = fma(qv[1].s2, kf1.s2, d1); d1 = fma(qv[1].s3, kf1.s3, d1);
        d1 = fma(qv[1].s4, kf1.s4, d1); d1 = fma(qv[1].s5, kf1.s5, d1);
        d1 = fma(qv[1].s6, kf1.s6, d1); d1 = fma(qv[1].s7, kf1.s7, d1);
        float sc = sub_group_reduce_add(fma(d1, ks1, d0 * ks0));
        float new_m = fmax(m_max, sc);
        float alpha = native_exp2((m_max - new_m) * LOG2E);
        float beta  = native_exp2((sc - new_m) * LOG2E);

        ov[0] = fma(q4i4_unpack8(v0_p), (float8)(beta * vs0), ov[0] * alpha);
        ov[1] = fma(q4i4_unpack8(v1_p), (float8)(beta * vs1), ov[1] * alpha);
        l_sum = fma(l_sum, alpha, beta);
        m_max = new_m;
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 pk;
            pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            dst[v * 16 + lane] = pk;
        }
    } else {
        long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            long off = base_o + (v * 16 + lane) * 8;
            vstore8(ov[v], 0, mid_o + off);
        }
        if (lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}

// =========================================================================
// 3. Sparse decode attention over the top-512 groups + tail, INT4 KV. Same grid, splits and
//    staging schedule as qwen4_qsa_sparse_attn_stage1_i8; a token is 128 bytes and 8 scales.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_attn_stage1_i4(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const uchar*  restrict K_cache,    // [max_seq, Hkv, 128] packed INT4
    global const uchar*  restrict V_cache,    // [max_seq, Hkv, 128] packed INT4
    global const half*   restrict K_scale,    // [max_seq, Hkv, 8] FP16
    global const half*   restrict V_scale,    // [max_seq, Hkv, 8] FP16
    global const int*    restrict sel_groups, // [M, 512]
    global const int*    restrict positions,  // [M]
    global float*        restrict Mid_o,      // [M, Hq, num_splits, 256]
    global float*        restrict Mid_ml,     // [M, Hq, num_splits, 2]
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale,
    const int head_base   // first GQA head of this pass (8 subgroups per pass): 0, then 8 when Hq/Hkv > 8
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1);   // lanes past the group repeat the last head (same value, same address)

    local uint  k_slm[2][8][32] __attribute__((aligned(64)));  // 2 KiB
    local uint  v_slm[2][8][32] __attribute__((aligned(64)));  // 2 KiB
    local float ks_slm[2][8][8];
    local float vs_slm[2][8][8];
    local int   g_slm[64];

    const int pos = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;

    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int nb = max(0, b1 - b0);

    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }

    float8 qv[2];
    float8 ov[2];
    global const uint4* qptr = (global const uint4*)(Q + ((long)m * Hq + hq) * 256);
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        const uint4 pk = qptr[v * 16 + lane];
        qv[v] = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
        ) * scale;
        ov[v] = (float8)(0.0f);
    }
    const float LOG2E = 1.4426950408889634f;
    const int grp = lane >> 2;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Next batch = up to 2 valid groups (<= 8 tokens); SG sg stages token sg's K, V and scales. FIND, then ISSUE
    // as straight-line unconditional loads (an SG without a token reads token 0 and drops it), and STAGE to SLM
    // only after the attention of the current batch, so the loads overlap it.
    #define Q4_SP_FIND(OUT_NTOK, MY_TP) { \
        int _nt = 0; \
        int _grps = 0; \
        while (bi < nb && _grps < 2) { \
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            ++bi; \
            if (_g == -1) continue; \
            const int _bp = (_g == -2) ? tail_start : (_g << 2); \
            const int _gl = (_g == -2) ? tail_len : 4; \
            if (sg >= _nt && sg < _nt + _gl) MY_TP = _bp + (sg - _nt); \
            _nt += _gl; \
            ++_grps; \
        } \
        (OUT_NTOK) = _nt; \
    }
    #define Q4_SP_ISSUE(MY_TP) \
        const long so_ = (long)max(MY_TP, 0) * Hkv + hkv; \
        const uint2 k_in = intel_sub_group_block_read2((global const uint*)(K_cache + so_ * 128)); \
        const uint2 v_in = intel_sub_group_block_read2((global const uint*)(V_cache + so_ * 128)); \
        const float ks_in = vload_half(so_ * 8 + (lane & 7), K_scale); \
        const float vs_in = vload_half(so_ * 8 + (lane & 7), V_scale);
    #define Q4_SP_STAGE(BUF, MY_TP) \
        if (MY_TP >= 0) { \
            k_slm[(BUF)][sg][ 0 + lane] = k_in.s0; \
            k_slm[(BUF)][sg][16 + lane] = k_in.s1; \
            v_slm[(BUF)][sg][ 0 + lane] = v_in.s0; \
            v_slm[(BUF)][sg][16 + lane] = v_in.s1; \
            if (lane < 8) { \
                ks_slm[(BUF)][sg][lane] = ks_in; \
                vs_slm[(BUF)][sg][lane] = vs_in; \
            } \
        }

    int bi = 0;
    int cur_ntok = 0;
    {
        int tp = -1;
        Q4_SP_FIND(cur_ntok, tp)
        Q4_SP_ISSUE(tp)
        Q4_SP_STAGE(0, tp)
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp = -1;
        Q4_SP_FIND(nxt_ntok, nxt_tp)
        Q4_SP_ISSUE(nxt_tp)

        for (int t = 0; t < cur_ntok; ++t) {
            const uint2 kp = intel_sub_group_block_read2((const local uint*)k_slm[cur_buf][t]);
            const uint2 vp = intel_sub_group_block_read2((const local uint*)v_slm[cur_buf][t]);
            const float8 k0 = q4i4_unpack8(kp.s0);
            const float8 k1 = q4i4_unpack8(kp.s1);
            float d0 = 0.0f, d1 = 0.0f;
            d0 = fma(qv[0].s0, k0.s0, d0); d0 = fma(qv[0].s1, k0.s1, d0);
            d0 = fma(qv[0].s2, k0.s2, d0); d0 = fma(qv[0].s3, k0.s3, d0);
            d0 = fma(qv[0].s4, k0.s4, d0); d0 = fma(qv[0].s5, k0.s5, d0);
            d0 = fma(qv[0].s6, k0.s6, d0); d0 = fma(qv[0].s7, k0.s7, d0);
            d1 = fma(qv[1].s0, k1.s0, d1); d1 = fma(qv[1].s1, k1.s1, d1);
            d1 = fma(qv[1].s2, k1.s2, d1); d1 = fma(qv[1].s3, k1.s3, d1);
            d1 = fma(qv[1].s4, k1.s4, d1); d1 = fma(qv[1].s5, k1.s5, d1);
            d1 = fma(qv[1].s6, k1.s6, d1); d1 = fma(qv[1].s7, k1.s7, d1);
            const float ks0   = ks_slm[cur_buf][t][grp];
            const float ks1   = ks_slm[cur_buf][t][4 + grp];
            const float sc    = sub_group_reduce_add(fma(d1, ks1, d0 * ks0));
            const float new_m = fmax(m_max, sc);
            const float alpha = native_exp2((m_max - new_m) * LOG2E);
            const float p_val = native_exp2((sc - new_m) * LOG2E);
            const float pv0   = p_val * vs_slm[cur_buf][t][grp];
            const float pv1   = p_val * vs_slm[cur_buf][t][4 + grp];
            ov[0] = fma(q4i4_unpack8(vp.s0), (float8)(pv0), ov[0] * alpha);
            ov[1] = fma(q4i4_unpack8(vp.s1), (float8)(pv1), ov[1] * alpha);
            l_sum = fma(l_sum, alpha, p_val);
            m_max = new_m;
        }
        Q4_SP_STAGE(nxt_buf, nxt_tp)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef Q4_SP_FIND
    #undef Q4_SP_ISSUE
    #undef Q4_SP_STAGE

    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    vstore8(ov[0], 0, Mid_o + mo + lane * 8);
    vstore8(ov[1], 0, Mid_o + mo + 128 + lane * 8);
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// =========================================================================
// 4. QSA XMX FlashAttention prefill, INT4 KV: the tile schedule, SLM operand layout and DPAS loop
//    of qwen4_qsa_xmx_prefill_v2 (qwen4_ops.cl). Only the staging differs: K and V are dequantized
//    to scaled BF16 on their way into SLM, so the QK / PV loop is the BF16 one.
//      - K: SG sg stages dims 16sg .. 16sg+15 of all 16 keys, inside scale group sg / 2.
//      - V: SG (vh, vp) stages half row vh of keys 2vp, 2vp+1. A lane holds dims 8*lane .. 8*lane+7
//        (one packed dword per key, scale group 4vh + lane / 4) and writes them as 8 contiguous
//        dwords of v_slm[16-dim block][key pair][dim in block].
// =========================================================================
#define QSA3_KT 2048  // k_slm dwords per tile: 128 dim pairs x 16 keys
#define QSA3_VT 2048  // v_slm dwords per tile: 16 dim blocks x 8 key pairs x 16 dims
#define QSA3_XT 2048  // x_slm floats per tile: 16 SGs x 8 rows x 16 keys

// Token held by `lane` (= key slot) in a dense tile J or in the sparse tail tile, or -1.
inline int qsa3_tile_token(const int J, const int lane, const int is_sparse, const int k_end,
                           const int n_main, const int tail_min, const int tail_span) {
    if (!is_sparse) {
        const int t = J * 16 + lane;
        return (t < k_end) ? t : -1;
    }
    return (J == n_main && lane < tail_span) ? (tail_min + lane) : -1;
}

// Row mask of that tile for the key in `lane` (token tl): bit r set = query row r may attend it.
inline uint qsa3_tile_mask(const int J, const int tl, const int is_sparse, const int8 pr, const int pos_min) {
    if (!is_sparse) {
        if (J * 16 + 15 <= pos_min) return 0xFFu;   // every valid row sees the whole tile
        if (tl < 0) return 0u;
        return (uint)(tl <= pr.s0)        | ((uint)(tl <= pr.s1) << 1) | ((uint)(tl <= pr.s2) << 2) |
               ((uint)(tl <= pr.s3) << 3) | ((uint)(tl <= pr.s4) << 4) | ((uint)(tl <= pr.s5) << 5) |
               ((uint)(tl <= pr.s6) << 6) | ((uint)(tl <= pr.s7) << 7);
    }
    if (tl < 0) return 0u;
    // Tail tile: row r sees the tokens of its own unfinished group, ((p_r + 1) >> 2) * 4 .. p_r.
    uint am = 0u;
    #define QSA3_TAIL_BIT(R) { \
        const int _q3ts = ((pr.s##R + 1) >> 2) * 4; \
        if (pr.s##R >= 0 && tl >= _q3ts && tl <= pr.s##R) am |= (1u << (R)); \
    }
    QSA3_TAIL_BIT(0) QSA3_TAIL_BIT(1) QSA3_TAIL_BIT(2) QSA3_TAIL_BIT(3)
    QSA3_TAIL_BIT(4) QSA3_TAIL_BIT(5) QSA3_TAIL_BIT(6) QSA3_TAIL_BIT(7)
    #undef QSA3_TAIL_BIT
    return am;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_xmx_prefill_v2_i4(
    global const ushort* restrict q_in,       // [M, Hq, 256]
    global const uchar*  restrict k_cache,    // [max_seq, Hkv, 128] packed INT4
    global const uchar*  restrict v_cache,    // [max_seq, Hkv, 128] packed INT4
    global const half*   restrict k_scale,    // [max_seq, Hkv, 8] FP16
    global const half*   restrict v_scale,    // [max_seq, Hkv, 8] FP16
    global const int*    restrict union_g,    // [num_tiles, 4096]
    global const uchar*  restrict union_mask, // [num_tiles, 4096]
    global const int*    restrict union_cnt,  // [num_tiles]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int is_sparse,
    const int head_base   // first GQA head of this pass: 0 for Hq/Hkv <= 8, 8 for the second pass of Hq/Hkv in 9..16
) {
    local uint  k_slm[2 * QSA3_KT] __attribute__((aligned(64)));   // 16 KiB
    local uint  v_slm[2 * QSA3_VT] __attribute__((aligned(64)));   // 16 KiB
    local float x_slm[2 * QSA3_XT] __attribute__((aligned(64)));   // 16 KiB

    const int wg_q   = (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int sg     = (int)get_sub_group_id();         // 0..15 (uniform: lets every per-SG branch stay uniform)
    const int lane   = (int)get_sub_group_local_id();   // 0..15
    const int gqa_h  = sg >> 1;               // 0..7
    const int dh     = sg & 1;                // D-half
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;   // heads past the group run on zeros and are never stored
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 8;
    const int q_cnt  = min(8, M - m0);
    const int kv_tok = Hkv * 128;             // packed bytes per token
    const int sc_tok = Hkv * 8;               // scales per token
    const int vp     = sg & 7;                // V staging: key pair (keys 2vp, 2vp+1)
    const int vh     = sg >> 3;               // V staging: D-half
    const float LOG2E = 1.4426950408889634f;

    // Row positions: lane r < q_cnt holds row r, the others -1 (a -1 row never matches a key).
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last  = sub_group_broadcast(pos_l, q_cnt - 1);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;   // rows past M: never stored, so never masked

    // Q (8 rows x this SG's D-half) as 8 DPAS A operands: qKK.sR = bf16(Q[R][128*dh + 16*KK + lane] * scale).
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define QSA3_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _q3v = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s3) * scale); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s4) * scale); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s5) * scale); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s6) * scale); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_q3v.s7) * scale); \
        }
        QSA3_LOAD_Q_ROW(0) QSA3_LOAD_Q_ROW(1) QSA3_LOAD_Q_ROW(2) QSA3_LOAD_Q_ROW(3)
        QSA3_LOAD_Q_ROW(4) QSA3_LOAD_Q_ROW(5) QSA3_LOAD_Q_ROW(6) QSA3_LOAD_Q_ROW(7)
        #undef QSA3_LOAD_Q_ROW
    }

    // Tile list: dense = keys 0..pos_last; sparse = union groups (4 per tile) + the unfinished tail group(s).
    global const int*   ug = union_g + (long)wg_q * 4096;
    global const uchar* um = union_mask + (long)wg_q * 4096;
    int k_end = 0, n_union = 0, n_main = 0, tail_min = 0, tail_span = 0, n_tiles;
    if (!is_sparse) {
        k_end   = pos_last + 1;
        n_tiles = (k_end + 15) >> 4;
    } else {
        n_union   = union_cnt[wg_q];
        n_main    = (n_union + 3) >> 2;
        tail_min  = ((pr.s0 + 1) >> 2) * 4;
        tail_span = min(pos_last - tail_min + 1, 16);
        n_tiles   = n_main + ((tail_span > 0) ? 1 : 0);
    }

    // Raw K/V and scales of one tile in flight.
    uint2 kr  = (uint2)(0u);   float kr_s = 0.0f;                  // 16 dims of the lane's key
    uint  va  = 0u, vb = 0u;   float va_s = 0.0f, vb_s = 0.0f;     // 8 dims of keys 2vp, 2vp+1
    global const uchar* kc = k_cache + hk * 128 + sg * 8;          // this kv head's 16 dims of token 0
    global const uchar* vc = v_cache + hk * 128 + vh * 64;         // ... V half row
    const int ks_off = hk * 8 + (sg >> 1);                         // scale of those K dims
    const int vs_off = hk * 8 + vh * 4 + (lane >> 2);              // scale of the lane's V dims
    // An empty slot keeps the previous contents: its row mask is 0, so its score is never used.
    #define QSA3_LOAD_K(TL) { \
        if ((TL) >= 0) { \
            kr   = vload2(0, (global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok)); \
            kr_s = vload_half((ulong)(uint)(TL) * (ulong)(uint)sc_tok + ks_off, k_scale); \
        } \
    }
    #define QSA3_LOAD_V_KEY(TK, RAW, SCL) { \
        if ((TK) >= 0) { \
            RAW = intel_sub_group_block_read((global const uint*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok)); \
            SCL = vload_half((ulong)(uint)(TK) * (ulong)(uint)sc_tok + vs_off, v_scale); \
        } else { \
            RAW = 0u; \
            SCL = 0.0f; \
        } \
    }
    #define QSA3_LOAD_V(TL) { \
        const int _q3ta = sub_group_broadcast((TL), 2 * vp); \
        const int _q3tb = sub_group_broadcast((TL), 2 * vp + 1); \
        QSA3_LOAD_V_KEY(_q3ta, va, va_s) \
        QSA3_LOAD_V_KEY(_q3tb, vb, vb_s) \
    }
    // K into tile buffer B: one block write of [8 dim pairs][16 keys].
    #define QSA3_STORE_K(B) { \
        const float16 _q3f = (float16)(q4i4_unpack8(kr.s0), q4i4_unpack8(kr.s1)) * kr_s; \
        intel_sub_group_block_write8(k_slm + (B) * QSA3_KT + sg * 128, \
                                     as_uint8(intel_convert_bfloat1616_as_ushort16(_q3f))); \
    }
    // V into tile buffer B: dim 128*vh + 8*lane + i is dim (lane & 1) * 8 + i of 16-dim block lane / 2.
    #define QSA3_STORE_V(B) { \
        const ushort8 _q3a = intel_convert_bfloat168_as_ushort8(q4i4_unpack8(va) * va_s); \
        const ushort8 _q3b = intel_convert_bfloat168_as_ushort8(q4i4_unpack8(vb) * vb_s); \
        vstore8(upsample(_q3b, _q3a), 0, \
                v_slm + (B) * QSA3_VT + vh * 1024 + (lane >> 1) * 128 + vp * 16 + (lane & 1) * 8); \
    }
    // Sparse main tiles: lanes 4g..4g+3 hold the 4 tokens of union entry 4*J + g. One block read
    // covers 16 entries (4 tiles); the next window is read when the current one is first used.
    uint  gw = 0u, gw_nxt = 0u;
    uchar mw = 0,  mw_nxt = 0;
    if (is_sparse && n_union > 0) {
        gw_nxt = intel_sub_group_block_read((global const uint*)ug);
        mw_nxt = intel_sub_group_block_read_uc(um);
    }
    // Token and row mask of tile J. Call with J = 0, 1, 2, ... (the window advances with J).
    #define QSA3_TILE(J, TOK, AM) { \
        const int _q3j = (J); \
        if (is_sparse && _q3j < n_main) { \
            if ((_q3j & 3) == 0) { \
                gw = gw_nxt; mw = mw_nxt; \
                const int _q3n = _q3j * 4 + 16; \
                if (_q3n < n_union) { \
                    gw_nxt = intel_sub_group_block_read((global const uint*)ug + _q3n); \
                    mw_nxt = intel_sub_group_block_read_uc(um + _q3n); \
                } \
            } \
            const uint _q3ix = (uint)(((_q3j & 3) << 2) + (lane >> 2)); \
            const uint _q3g  = intel_sub_group_shuffle(gw, _q3ix); \
            const uint _q3m  = (uint)intel_sub_group_shuffle(mw, _q3ix); \
            const int  _q3ok = (_q3j * 4 + (lane >> 2)) < n_union; \
            TOK = _q3ok ? (int)(_q3g << 2) + (lane & 3) : -1; \
            AM  = _q3ok ? _q3m : 0u; \
        } else { \
            TOK = qsa3_tile_token(_q3j, lane, is_sparse, k_end, n_main, tail_min, tail_span); \
            AM  = qsa3_tile_mask(_q3j, TOK, is_sparse, pr, pos_min); \
        } \
    }

    // Prologue: K of tiles 0, 1 and V of tile 0 into SLM; K of tile 2 and V of tile 1 in flight.
    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    QSA3_TILE(0, t0, am0);
    QSA3_TILE(1, t1, am1);
    QSA3_TILE(2, t2, am2);
    QSA3_TILE(3, t3, am3);
    QSA3_LOAD_K(t0); QSA3_STORE_K(0);
    QSA3_LOAD_K(t1); QSA3_STORE_K(1);
    QSA3_LOAD_V(t0); QSA3_STORE_V(0);
    QSA3_LOAD_K(t2);
    QSA3_LOAD_V(t1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);     // per-lane partial row sums of p
    float8 m_max = (float8)(-1e29f);   // above the -1e30 mask fill, so masked keys never raise it
    // Loop-invariant bases; the tile buffer (cur) and the operand index are added per use.
    local const uint*  kqp = k_slm + 1024 * dh;                     // QK B operands: dim pairs of D-half dh
    local const uint*  vqp = v_slm + 1024 * dh;                     // PV B operands: dim blocks of D-half dh
    local uint*        xwp = (local uint*)(x_slm + sg * 128);       // own partial scores
    local const uint*  xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);   // the other D-half's

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * QSA3_KT;
            #define QSA3_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            QSA3_QK(0) QSA3_QK(1) QSA3_QK(2) QSA3_QK(3) QSA3_QK(4) QSA3_QK(5) QSA3_QK(6) QSA3_QK(7)
            #undef QSA3_QK
            intel_sub_group_block_write8(xwp + cur * QSA3_XT, as_uint8(sc));
        }
        // Tile i: partial scores are visible and every QK read of its K buffer is done.
        // Tile i-1: every PV read of the other V buffer and every swap read of the other x buffer is done.
        barrier(CLK_LOCAL_MEM_FENCE);
        QSA3_STORE_K(cur);           // tile i+2
        QSA3_LOAD_K(t3);             // tile i+3
        QSA3_STORE_V(cur ^ 1);       // tile i+1
        QSA3_LOAD_V(t2);             // tile i+2
        if (hvalid) {
            // a + b == b + a in IEEE, so both D-half SGs hold bit-identical full-D scores.
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * QSA3_XT));
            if (is_sparse || sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define QSA3_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                QSA3_MASK_ROW(0) QSA3_MASK_ROW(1) QSA3_MASK_ROW(2) QSA3_MASK_ROW(3)
                QSA3_MASK_ROW(4) QSA3_MASK_ROW(5) QSA3_MASK_ROW(6) QSA3_MASK_ROW(7)
                #undef QSA3_MASK_ROW
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                // Rows whose max did not move keep alpha = 1 exactly.
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2((sc - m_max) * LOG2E);   // masked keys: exp2(<= -1.3e30) = 0
            lp += p;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p));
            local const uint* vb_ = vqp + cur * QSA3_VT;
            #define QSA3_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * N)), o##N);
            QSA3_PV(0) QSA3_PV(1) QSA3_PV(2) QSA3_PV(3) QSA3_PV(4) QSA3_PV(5) QSA3_PV(6) QSA3_PV(7)
            #undef QSA3_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        QSA3_TILE(i + 4, t3, am3);
    }
    #undef QSA3_TILE
    #undef QSA3_STORE_V
    #undef QSA3_STORE_K
    #undef QSA3_LOAD_V
    #undef QSA3_LOAD_V_KEY
    #undef QSA3_LOAD_K

    if (hvalid) {
        #define QSA3_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _q3l = sub_group_reduce_add(lp.s##R); \
            const float _q3i = (_q3l > 0.0f) ? (1.0f / _q3l) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _q3i), f32_to_bf16(o1.s##R * _q3i), f32_to_bf16(o2.s##R * _q3i), f32_to_bf16(o3.s##R * _q3i), \
                f32_to_bf16(o4.s##R * _q3i), f32_to_bf16(o5.s##R * _q3i), f32_to_bf16(o6.s##R * _q3i), f32_to_bf16(o7.s##R * _q3i))); \
        }
        QSA3_STORE_ROW(0) QSA3_STORE_ROW(1) QSA3_STORE_ROW(2) QSA3_STORE_ROW(3)
        QSA3_STORE_ROW(4) QSA3_STORE_ROW(5) QSA3_STORE_ROW(6) QSA3_STORE_ROW(7)
        #undef QSA3_STORE_ROW
    }
}
#undef QSA3_XT
#undef QSA3_VT
#undef QSA3_KT
