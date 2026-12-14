
// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
// Optimized Xe2 Battlemage OpenCL C kernels for xe2-serve (0-spill verified).

inline float bf16_to_f32(ushort h) {
    return as_float(((uint)h) << 16);
}

inline ushort f32_to_bf16(float x) {
    uint u = as_uint(x);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

inline float gelu_tanh_f32(float x) {
    const float k = 0.7978845608028654f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanh(k * (x + 0.044715f * x3)));
}

// 1. Embedding lookup + scale
kernel void embed_lookup_scale_bf16(
    global const ushort* restrict embed,
    global const int* restrict tok_ids,
    global ushort* restrict out,
    const int H,
    const float scale
) {
    int m = (int)get_group_id(1);
    int h = (int)get_global_id(0);
    if (h >= H) return;
    int tid = tok_ids[m];
    float v = bf16_to_f32(embed[(long)tid * H + h]) * scale;
    out[(long)m * H + h] = f32_to_bf16(v);
}

// 2. RMSNorm BF16 -> BF16
__attribute__((intel_reqd_sub_group_size(16)))
kernel void rmsnorm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global ushort* restrict out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global const ushort* xr = x + (long)m * H;
    global ushort* orow = out + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        orow[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * bf16_to_f32(w[i]));
    }
}

// 2b. Fused Triple Pre-FFN Norm: reads residual x ONCE, computes:
//     out1 = rmsnorm(x, w1) [MLP input]
//     out2 = rmsnorm(x, w2) [MoE input]
//     out_r = rmsnorm_noweight(x) * (1/sqrt(H)) * router_scale [Router input]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_pre_ffn_triple_norm_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w1,
    global const ushort* restrict w2,
    global const ushort* restrict r_scale,
    global ushort* restrict out1,
    global ushort* restrict out2,
    global ushort* restrict out_r,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global const ushort* xr = x + (long)m * H;
    global ushort* o1 = out1 + (long)m * H;
    global ushort* o2 = out2 + (long)m * H;
    global ushort* or_ = out_r + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];
    float root_size = rsqrt((float)H);

    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        float vn = v * inv_rms;
        o1[i] = f32_to_bf16(vn * bf16_to_f32(w1[i]));
        o2[i] = f32_to_bf16(vn * bf16_to_f32(w2[i]));
        ushort x1 = f32_to_bf16(vn);
        ushort x2 = f32_to_bf16(bf16_to_f32(x1) * root_size);
        or_[i] = f32_to_bf16(bf16_to_f32(x2) * bf16_to_f32(r_scale[i]));
    }
}

// 3. Fused RMSNorm + Residual Add
__attribute__((intel_reqd_sub_group_size(16)))
kernel void rmsnorm_add_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global const ushort* res,
    global ushort* out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global const ushort* xr = x + (long)m * H;
    global const ushort* rr = res + (long)m * H;
    global ushort* orow = out + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        ushort normed = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * bf16_to_f32(w[i]));
        orow[i] = f32_to_bf16(bf16_to_f32(normed) + bf16_to_f32(rr[i]));
    }
}

// 4. Fused Gemma-4 Q/K/V Norm + NeoX RoPE + KV Cache Store (BF16)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_qkv_norm_rope_store_bf16(
    global const ushort* restrict qkv,
    global const ushort* restrict q_norm_w,
    global const ushort* restrict k_norm_w,
    global const int* restrict positions,
    global ushort* restrict q_out,
    global ushort* restrict k_cache,
    global ushort* restrict v_cache,
    const int Hq,
    const int Hkv,
    const int D,
    const int k_eq_v,
    const int rope_angles,
    const float rope_theta,
    const float eps,
    const int ring_cap
) {
    int wid = (int)get_group_id(0);
    int m = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];
    local float buf[512];

    int pos = positions[m];
    int q_dim = Hq * D;
    int kv_dim = Hkv * D;
    int row_stride = q_dim + (k_eq_v ? kv_dim : (2 * kv_dim));
    global const ushort* row = qkv + (long)m * row_stride;
    int half_d = D >> 1;

    if (wid < Hq) {
        global const ushort* src = row + (long)wid * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_rms = sg_sums[0];
        for (int i = lid; i < D; i += 256) {
            buf[i] = buf[i] * inv_rms * bf16_to_f32(q_norm_w[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        global ushort* dst = q_out + ((long)m * Hq + wid) * D;
        for (int i = lid; i < half_d; i += 256) {
            float x0 = buf[i];
            float x1 = buf[i + half_d];
            if (i < rope_angles) {
                float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                float ang = (float)pos * inv_freq;
                float c = cos(ang);
                float s = sin(ang);
                dst[i]          = f32_to_bf16(x0 * c - x1 * s);
                dst[i + half_d] = f32_to_bf16(x1 * c + x0 * s);
            } else {
                dst[i]          = f32_to_bf16(x0);
                dst[i + half_d] = f32_to_bf16(x1);
            }
        }
    } else {
        int hk = wid - Hq;
        int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
        global const ushort* k_src = row + q_dim + (long)hk * D;
        global const ushort* v_src = k_eq_v ? k_src : (row + q_dim + kv_dim + (long)hk * D);

        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(k_src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_inv_rms = sg_sums[0];

        global ushort* v_dst = v_cache + ((long)slot * Hkv + hk) * D;
        if (k_eq_v) {
            for (int i = lid; i < D; i += 256) {
                v_dst[i] = f32_to_bf16(buf[i] * k_inv_rms);
            }
        }

        for (int i = lid; i < D; i += 256) {
            buf[i] = buf[i] * k_inv_rms * bf16_to_f32(k_norm_w[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        global ushort* k_dst = k_cache + ((long)slot * Hkv + hk) * D;
        for (int i = lid; i < half_d; i += 256) {
            float x0 = buf[i];
            float x1 = buf[i + half_d];
            if (i < rope_angles) {
                float inv_freq = pow(rope_theta, -(float)(2 * i) / (float)D);
                float ang = (float)pos * inv_freq;
                float c = cos(ang);
                float s = sin(ang);
                k_dst[i]          = f32_to_bf16(x0 * c - x1 * s);
                k_dst[i + half_d] = f32_to_bf16(x1 * c + x0 * s);
            } else {
                k_dst[i]          = f32_to_bf16(x0);
                k_dst[i + half_d] = f32_to_bf16(x1);
            }
        }

        if (!k_eq_v) {
            barrier(CLK_LOCAL_MEM_FENCE);
            float vsq = 0.0f;
            for (int i = lid; i < D; i += 256) {
                float v = bf16_to_f32(v_src[i]);
                buf[i] = v;
                vsq = fma(v, v, vsq);
            }
            vsq = sub_group_reduce_add(vsq);
            if (lane == 0) sg_sums[sg] = vsq;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sg == 0) {
                float t = sub_group_reduce_add(sg_sums[lane]);
                if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float v_inv_rms = sg_sums[0];
            for (int i = lid; i < D; i += 256) {
                v_dst[i] = f32_to_bf16(buf[i] * v_inv_rms);
            }
        }
    }
}

// 5. FAST ZERO-BARRIER Compile-Time-Unrolled GQA BF16 Attention Stage 1 (D=256 and D=512)!
//    Compile-time N_VEC keeps qv/ov 100% in GRFs (zero private-memory dynamic indexing!).
//    Uses native_exp2 (1-cycle Xe2 HW instruction) and skips stage2 when num_splits == 1.
#define DEFINE_ATTN_GQA_BF16(NAME, N_VEC)                                                           \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* restrict q_in,                                                             \
    global const ushort* restrict k_cache,                                                          \
    global const ushort* restrict v_cache,                                                          \
    global const int* restrict positions,                                                           \
    global float* restrict mid_o,                                                                   \
    global float* restrict mid_ml,                                                                  \
    global ushort* restrict out_direct,                                                             \
    const int Hq,                                                                                   \
    const int Hkv,                                                                                  \
    const int D,                                                                                    \
    const int num_splits,                                                                           \
    const int sliding_window,                                                                       \
    const int ring_cap,                                                                             \
    const float scale                                                                               \
) {                                                                                                 \
    int sp   = (int)get_group_id(0);                                                                \
    int hkv  = (int)get_group_id(1);                                                                \
    int m    = (int)get_group_id(2);                                                                \
    int sg   = (int)get_sub_group_id();                                                             \
    int lane = (int)get_sub_group_local_id();                                                       \
    int G    = Hq / Hkv;                                                                            \
    int hq   = hkv * G + sg;                                                                        \
                                                                                                    \
    int pos = positions[m];                                                                         \
    int row_splits;                                                                                 \
    if (sliding_window > 0) {                                                                       \
        row_splits = (pos < 128) ? 1 : 16;                                                          \
    } else {                                                                                        \
        row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :                     \
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));                           \
    }                                                                                               \
    if (row_splits > num_splits) row_splits = num_splits;                                           \
    if (sp >= row_splits) {                                                                         \
        if (num_splits > 1 && lane == 0) {                                                          \
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;                             \
            mid_ml[base_ml]     = -1e30f;                                                           \
            mid_ml[base_ml + 1] = 0.0f;                                                             \
        }                                                                                           \
        return;                                                                                     \
    }                                                                                               \
    int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;\
    int t_end = pos + 1;                                                                            \
    int total_len = t_end - t_start;                                                                \
    int chunk = (total_len + row_splits - 1) / row_splits;                                          \
    int s0 = t_start + sp * chunk;                                                                  \
    int s1 = s0 + chunk;                                                                            \
    if (s1 > t_end) s1 = t_end;                                                                     \
                                                                                                    \
    float8 qv[N_VEC];                                                                               \
    float8 ov[N_VEC];                                                                               \
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);               \
    _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                             \
        uint4 pk = qptr[v * 16 + lane];                                                             \
        qv[v] = (float8)(                                                                           \
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),                         \
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),                         \
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),                         \
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)                          \
        ) * scale;                                                                                  \
        ov[v] = (float8)(0.0f);                                                                     \
    }                                                                                               \
                                                                                                    \
    const float LOG2E = 1.4426950408889634f;                                                        \
    float m_max = -1e30f;                                                                           \
    float l_sum = 0.0f;                                                                             \
                                                                                                    \
    for (int t = s0; t < s1; ++t) {                                                                 \
        int slot = (ring_cap > 0) ? (t % ring_cap) : t;                                             \
        long kv_off = ((long)slot * Hkv + hkv) * D;                                                 \
        global const uint4* kptr = (global const uint4*)(k_cache + kv_off);                         \
        float dot = 0.0f;                                                                           \
        _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                         \
            uint4 kp = kptr[v * 16 + lane];                                                         \
            dot = fma(qv[v].s0, as_float((kp.x & 0xFFFFu) << 16), dot);                             \
            dot = fma(qv[v].s1, as_float(kp.x & 0xFFFF0000u),      dot);                            \
            dot = fma(qv[v].s2, as_float((kp.y & 0xFFFFu) << 16), dot);                             \
            dot = fma(qv[v].s3, as_float(kp.y & 0xFFFF0000u),      dot);                            \
            dot = fma(qv[v].s4, as_float((kp.z & 0xFFFFu) << 16), dot);                             \
            dot = fma(qv[v].s5, as_float(kp.z & 0xFFFF0000u),      dot);                            \
            dot = fma(qv[v].s6, as_float((kp.w & 0xFFFFu) << 16), dot);                             \
            dot = fma(qv[v].s7, as_float(kp.w & 0xFFFF0000u),      dot);                            \
        }                                                                                           \
        float sc = sub_group_reduce_add(dot);                                                       \
        float new_m = fmax(m_max, sc);                                                              \
        float alpha = native_exp2((m_max - new_m) * LOG2E);                                         \
        float beta  = native_exp2((sc - new_m) * LOG2E);                                            \
                                                                                                    \
        global const uint4* vptr = (global const uint4*)(v_cache + kv_off);                         \
        _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                         \
            uint4 vp = vptr[v * 16 + lane];                                                         \
            float8 vf = (float8)(                                                                   \
                as_float((vp.x & 0xFFFFu) << 16), as_float(vp.x & 0xFFFF0000u),                     \
                as_float((vp.y & 0xFFFFu) << 16), as_float(vp.y & 0xFFFF0000u),                     \
                as_float((vp.z & 0xFFFFu) << 16), as_float(vp.z & 0xFFFF0000u),                     \
                as_float((vp.w & 0xFFFFu) << 16), as_float(vp.w & 0xFFFF0000u)                      \
            );                                                                                      \
            ov[v] = fma(ov[v], (float8)(alpha), vf * beta);                                         \
        }                                                                                           \
        l_sum = fma(l_sum, alpha, beta);                                                            \
        m_max = new_m;                                                                              \
    }                                                                                               \
                                                                                                    \
    if (num_splits == 1) {                                                                          \
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;                                       \
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);                  \
        _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                         \
            float8 r = ov[v] * inv_l;                                                               \
            uint4 pk;                                                                               \
            pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);                       \
            pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);                       \
            pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);                       \
            pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);                       \
            dst[v * 16 + lane] = pk;                                                                \
        }                                                                                           \
    } else {                                                                                        \
        long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;                                  \
        _Pragma("unroll") for (int v = 0; v < N_VEC; ++v) {                                         \
            long off = base_o + (v * 16 + lane) * 8;                                                \
            vstore8(ov[v], 0, mid_o + off);                                                         \
        }                                                                                           \
        if (lane == 0) {                                                                            \
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;                             \
            mid_ml[base_ml]     = m_max;                                                            \
            mid_ml[base_ml + 1] = l_sum;                                                            \
        }                                                                                           \
    }                                                                                               \
}

DEFINE_ATTN_GQA_BF16(attn_gqa_bf16_d256, 2)
DEFINE_ATTN_GQA_BF16(attn_gqa_bf16_d512, 4)

// 5-pf. attn_gqa_bf16_d256 with the K and V rows of the next ATTN_PF_DEPTH tokens loaded ahead
//       into a register ring. The plain loop waits one memory round trip per token, so a short
//       split (pos < 128 runs 1 WG per kv head) is latency-bound. Same per-token arithmetic in
//       the same token order, so the output is bit-identical to attn_gqa_bf16_d256.
#define ATTN_PF_DEPTH 8
#define ATTN_PF_NVEC  2
#define ATTN_PF_LOAD(KB, VB, TT) {                                                                  \
    int slot_ = (ring_cap > 0) ? ((TT) % ring_cap) : (TT);                                          \
    long off_ = ((long)slot_ * Hkv + hkv) * D;                                                      \
    global const uint4* kp_ = (global const uint4*)(k_cache + off_);                                \
    global const uint4* vp_ = (global const uint4*)(v_cache + off_);                                \
    _Pragma("unroll") for (int v = 0; v < ATTN_PF_NVEC; ++v) {                                      \
        KB[v] = kp_[v * 16 + lane];                                                                 \
        VB[v] = vp_[v * 16 + lane];                                                                 \
    }                                                                                               \
}
#define ATTN_PF_STEP(KB, VB) {                                                                      \
    float dot = 0.0f;                                                                               \
    _Pragma("unroll") for (int v = 0; v < ATTN_PF_NVEC; ++v) {                                      \
        uint4 kp = KB[v];                                                                           \
        dot = fma(qv[v].s0, as_float((kp.x & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s1, as_float(kp.x & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s2, as_float((kp.y & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s3, as_float(kp.y & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s4, as_float((kp.z & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s5, as_float(kp.z & 0xFFFF0000u),      dot);                                \
        dot = fma(qv[v].s6, as_float((kp.w & 0xFFFFu) << 16), dot);                                 \
        dot = fma(qv[v].s7, as_float(kp.w & 0xFFFF0000u),      dot);                                \
    }                                                                                               \
    float sc = sub_group_reduce_add(dot);                                                           \
    float new_m = fmax(m_max, sc);                                                                  \
    float alpha = native_exp2((m_max - new_m) * LOG2E);                                             \
    float beta  = native_exp2((sc - new_m) * LOG2E);                                                \
    _Pragma("unroll") for (int v = 0; v < ATTN_PF_NVEC; ++v) {                                      \
        uint4 vp = VB[v];                                                                           \
        float8 vf = (float8)(                                                                       \
            as_float((vp.x & 0xFFFFu) << 16), as_float(vp.x & 0xFFFF0000u),                         \
            as_float((vp.y & 0xFFFFu) << 16), as_float(vp.y & 0xFFFF0000u),                         \
            as_float((vp.z & 0xFFFFu) << 16), as_float(vp.z & 0xFFFF0000u),                         \
            as_float((vp.w & 0xFFFFu) << 16), as_float(vp.w & 0xFFFF0000u)                          \
        );                                                                                          \
        ov[v] = fma(ov[v], (float8)(alpha), vf * beta);                                             \
    }                                                                                               \
    l_sum = fma(l_sum, alpha, beta);                                                                \
    m_max = new_m;                                                                                  \
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_bf16_d256_pf(
    global const ushort* restrict q_in,
    global const ushort* restrict k_cache,
    global const ushort* restrict v_cache,
    global const int* restrict positions,
    global float* restrict mid_o,
    global float* restrict mid_ml,
    global ushort* restrict out_direct,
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
        row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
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

    float8 qv[ATTN_PF_NVEC];
    float8 ov[ATTN_PF_NVEC];
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);
    #pragma unroll
    for (int v = 0; v < ATTN_PF_NVEC; ++v) {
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
    float m_max = -1e30f;
    float l_sum = 0.0f;

    // Ring slot r holds token t + r. A slot is loaded only when its token is in [s0, s1),
    // and stepped under the same condition, so no load leaves the split.
    uint4 kb[ATTN_PF_DEPTH][ATTN_PF_NVEC];
    uint4 vb[ATTN_PF_DEPTH][ATTN_PF_NVEC];
    #pragma unroll
    for (int r = 0; r < ATTN_PF_DEPTH; ++r) {
        if (s0 + r < s1) ATTN_PF_LOAD(kb[r], vb[r], s0 + r);
    }
    for (int t = s0; t < s1; t += ATTN_PF_DEPTH) {
        #pragma unroll
        for (int r = 0; r < ATTN_PF_DEPTH; ++r) {
            if (t + r < s1) ATTN_PF_STEP(kb[r], vb[r]);
            if (t + r + ATTN_PF_DEPTH < s1) ATTN_PF_LOAD(kb[r], vb[r], t + r + ATTN_PF_DEPTH);
        }
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        #pragma unroll
        for (int v = 0; v < ATTN_PF_NVEC; ++v) {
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
        for (int v = 0; v < ATTN_PF_NVEC; ++v) {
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
#undef ATTN_PF_STEP
#undef ATTN_PF_LOAD
#undef ATTN_PF_NVEC
#undef ATTN_PF_DEPTH

// 5b. TILED CAUSAL PREFILL GQA BF16 ATTENTION (D=256 and D=512, 0-spill bmg_g31!)
//     1 WG = 8 subgroups (128 threads) = 8 consecutive query rows sharing 1 kv_head.
//     Collaboratively stages BK=8 K and V rows into SLM (8 KB for D=256, 16 KB for D=512)
//     as uint4 vectors -> 8x lower GDDR6 KV bandwidth and 0 register spills!
#define DEFINE_ATTN_PREFILL_GQA_BF16(NAME, N_VEC)                                                   \
__attribute__((intel_reqd_sub_group_size(16)))                                                      \
kernel void NAME(                                                                                   \
    global const ushort* restrict q_in,                                                             \
    global const ushort* restrict k_cache,                                                          \
    global const ushort* restrict v_cache,                                                          \
    global const int* restrict positions,                                                           \
    global ushort* restrict out_direct,                                                             \
    const int M,                                                                                    \
    const int Hq,                                                                                   \
    const int Hkv,                                                                                  \
    const int D,                                                                                    \
    const int sliding_window,                                                                       \
    const int ring_cap,                                                                             \
    const float scale                                                                               \
) {                                                                                                 \
    const int wg_q = (int)get_group_id(0);                                                          \
    const int hq   = (int)get_group_id(1);                                                          \
    const int lid  = (int)get_local_id(0);                                                          \
    const int sg   = lid >> 4;                                                                      \
    const int lane = lid & 15;                                                                      \
    const int m    = wg_q * 8 + sg;                                                                 \
    const int gqa  = Hq / Hkv;                                                                      \
    const int hk   = hq / gqa;                                                                      \
                                                                                                    \
    const int m_first = wg_q * 8;                                                                   \
    const int m_last  = (m_first + 7 < M) ? (m_first + 7) : (M - 1);                                \
    const int pos_min = positions[m_first];                                                         \
    const int pos_max = positions[m_last];                                                          \
    const int pos_m   = (m < M) ? positions[m] : -1;                                                \
                                                                                                    \
    const int k_start = (sliding_window > 0 && pos_min + 1 > sliding_window)                        \
                        ? (pos_min + 1 - sliding_window) : 0;                                       \
    const int k_end   = pos_max + 1;                                                                \
    const int win_min_m = (sliding_window > 0 && pos_m + 1 > sliding_window)                        \
                          ? (pos_m + 1 - sliding_window) : 0;                                       \
                                                                                                    \
    local uint4 k_tile[8][N_VEC * 16];                                                              \
    local uint4 v_tile[8][N_VEC * 16];                                                              \
                                                                                                    \
    float8 qv[N_VEC];                                                                               \
    float8 ov[N_VEC];                                                                               \
    if (m < M) {                                                                                    \
        global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);             \
        _Pragma("unroll")                                                                           \
        for (int v = 0; v < N_VEC; ++v) {                                                           \
            uint4 pk = q4[v * 16 + lane];                                                           \
            qv[v] = (float8)(                                                                       \
                as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),                     \
                as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),                     \
                as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),                     \
                as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)                      \
            ) * scale;                                                                              \
            ov[v] = (float8)(0.0f);                                                                 \
        }                                                                                           \
    } else {                                                                                        \
        _Pragma("unroll")                                                                           \
        for (int v = 0; v < N_VEC; ++v) {                                                           \
            qv[v] = (float8)(0.0f);                                                                 \
            ov[v] = (float8)(0.0f);                                                                 \
        }                                                                                           \
    }                                                                                               \
                                                                                                    \
    const float LOG2E = 1.4426950408889634f;                                                        \
    float m_max = -1e30f;                                                                           \
    float l_sum = 0.0f;                                                                             \
                                                                                                    \
    for (int t_base = k_start; t_base < k_end; t_base += 8) {                                       \
        int t_load = t_base + sg;                                                                   \
        if (t_load < k_end) {                                                                       \
            int slot = (ring_cap > 0) ? (t_load % ring_cap) : t_load;                               \
            long kv_off = ((long)slot * Hkv + hk) * D;                                              \
            global const uint4* k4 = (global const uint4*)(k_cache + kv_off);                       \
            global const uint4* v4 = (global const uint4*)(v_cache + kv_off);                       \
            _Pragma("unroll")                                                                       \
            for (int v = 0; v < N_VEC; ++v) {                                                       \
                int idx = v * 16 + lane;                                                            \
                k_tile[sg][idx] = k4[idx];                                                          \
                v_tile[sg][idx] = v4[idx];                                                          \
            }                                                                                       \
        }                                                                                           \
        barrier(CLK_LOCAL_MEM_FENCE);                                                               \
                                                                                                    \
        if (m < M) {                                                                                \
            int j_lim = (k_end - t_base < 8) ? (k_end - t_base) : 8;                                \
            for (int j = 0; j < j_lim; ++j) {                                                       \
                int t = t_base + j;                                                                 \
                if (t < win_min_m) continue;                                                        \
                if (t > pos_m) break;                                                               \
                                                                                                    \
                float8 dacc = (float8)(0.0f);                                                       \
                _Pragma("unroll")                                                                   \
                for (int v = 0; v < N_VEC; ++v) {                                                   \
                    uint4 pk = k_tile[j][v * 16 + lane];                                            \
                    float8 kv = (float8)(                                                           \
                        as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),             \
                        as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),             \
                        as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),             \
                        as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)              \
                    );                                                                              \
                    dacc = fma(qv[v], kv, dacc);                                                    \
                }                                                                                   \
                float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3)                              \
                           + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);                             \
                float score = sub_group_reduce_add(psum);                                           \
                                                                                                    \
                float m_new = (score > m_max) ? score : m_max;                                      \
                float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;       \
                float p     = native_exp2((score - m_new) * LOG2E);                                 \
                l_sum = l_sum * alpha + p;                                                          \
                m_max = m_new;                                                                      \
                                                                                                    \
                _Pragma("unroll")                                                                   \
                for (int v = 0; v < N_VEC; ++v) {                                                   \
                    uint4 pv = v_tile[j][v * 16 + lane];                                            \
                    float8 vv = (float8)(                                                           \
                        as_float((pv.x & 0xFFFFu) << 16), as_float(pv.x & 0xFFFF0000u),             \
                        as_float((pv.y & 0xFFFFu) << 16), as_float(pv.y & 0xFFFF0000u),             \
                        as_float((pv.z & 0xFFFFu) << 16), as_float(pv.z & 0xFFFF0000u),             \
                        as_float((pv.w & 0xFFFFu) << 16), as_float(pv.w & 0xFFFF0000u)              \
                    );                                                                              \
                    ov[v] = fma((float8)(p), vv, ov[v] * alpha);                                    \
                }                                                                                   \
            }                                                                                       \
        }                                                                                           \
        barrier(CLK_LOCAL_MEM_FENCE);                                                               \
    }                                                                                               \
                                                                                                    \
    if (m < M) {                                                                                    \
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;                                       \
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);                   \
        _Pragma("unroll")                                                                           \
        for (int v = 0; v < N_VEC; ++v) {                                                           \
            float8 r = ov[v] * inv_l;                                                               \
            uint4 opk;                                                                              \
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);                      \
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);                      \
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);                      \
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);                      \
            o4[v * 16 + lane] = opk;                                                                \
        }                                                                                           \
    }                                                                                               \
}

DEFINE_ATTN_PREFILL_GQA_BF16(attn_prefill_gqa_bf16_d256, 2)
DEFINE_ATTN_PREFILL_GQA_BF16(attn_prefill_gqa_bf16_d512, 4)



// 5-xmx. Row-packed decode attention for BF16 KV. The eight GQA rows of one token share one
//        K/V stream and exactly fill one 8-row DPAS tile, so each 16-key K/V tile is read once
//        per (split, kv head, token) instead of once per query head. Only SG0/SG1 accumulate
//        the two D halves; all 16 SGs stage the double-buffered SLM tiles. Intended for G=8,
//        D=256 decode rows with num_splits > 1 (short direct rows stay on the scalar kernel).
#define XMXA_KT 2048
#define XMXA_VT 2048
#define XMXA_XT 2048

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_xmx_d256(
    global const ushort* restrict q_in,
    global const ushort* restrict k_cache,
    global const ushort* restrict v_cache,
    global const int* restrict positions,
    global float* restrict mid_o,
    global float* restrict mid_ml,
    global ushort* restrict out_direct,
    const int Hq,
    const int Hkv,
    const int D,
    const int num_splits,
    const int sliding_window,
    const int ring_cap,
    const float scale
) {
    const int sp   = (int)get_group_id(0);
    const int g1   = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    if (D != 256 || G < 1 || G > 16 || Hq != G * Hkv) return;
    const int n_hg      = (G + 7) >> 3;
    const int hkv       = g1 / n_hg;
    const int head_base = (g1 - hkv * n_hg) * 8;

    const int pos = positions[m];
    int row_splits;
    if (sliding_window > 0) {
        row_splits = (pos < 128) ? 1 : 16;
    } else {
        row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    }
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && sg == 0 && lane == 0) {
            for (int r = 0; r < 8; ++r) {
                if (head_base + r >= G) break;
                const int hq = hkv * G + head_base + r;
                const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
                mid_ml[base_ml]     = -1e30f;
                mid_ml[base_ml + 1] = 0.0f;
            }
        }
        return;
    }
    const int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    const int t_end = pos + 1;
    const int total_len = t_end - t_start;
    const int chunk = (total_len + row_splits - 1) / row_splits;
    const int s0 = t_start + sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;

    local uint  k_slm[2 * XMXA_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * XMXA_VT] __attribute__((aligned(64)));
    local float x_slm[2 * XMXA_XT] __attribute__((aligned(64)));

    const float LOG2E = 1.4426950408889634f;
    const int dh = sg;                 // valid only on compute SGs 0/1
    const int vp = sg & 7;             // V staging key pair
    const int vh = sg >> 3;            // V staging D half
    const int kv_row = 512;            // BF16 bytes per (token, kv head)
    const int kv_tok = Hkv * kv_row;
    global const uchar* kc = (global const uchar*)k_cache + hkv * kv_row + sg * (kv_row >> 4);
    global const uchar* vc = (global const uchar*)v_cache + hkv * kv_row + vh * (kv_row >> 1);

    #define XMXA_TOKEN(TI) (s0 + (TI) * 16 + lane)
    #define XMXA_VALID(TI) ((TI) < n_tiles && XMXA_TOKEN(TI) < s1)
    #define XMXA_LOAD_K(TI) { \
        const int _xt = XMXA_TOKEN(TI); \
        if (XMXA_VALID(TI)) { \
            const int _xs = (ring_cap > 0) ? (_xt % ring_cap) : _xt; \
            kr = vload8(0, (global const uint*)(kc + (ulong)(uint)_xs * (ulong)(uint)kv_tok)); \
        } else { \
            kr = (uint8)(0u); \
        } \
    }
    #define XMXA_LOAD_V(TI) { \
        int _xta = s0 + (TI) * 16 + 2 * vp; \
        int _xtb = _xta + 1; \
        const bool _xva = ((TI) < n_tiles && _xta < s1); \
        const bool _xvb = ((TI) < n_tiles && _xtb < s1); \
        _xta = (ring_cap > 0) ? (_xta % ring_cap) : _xta; \
        _xtb = (ring_cap > 0) ? (_xtb % ring_cap) : _xtb; \
        va = _xva ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_xta * (ulong)(uint)kv_tok)) : (ushort8)(0); \
        vb = _xvb ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_xtb * (ulong)(uint)kv_tok)) : (ushort8)(0); \
    }
    #define XMXA_STORE_K(B) \
        intel_sub_group_block_write8(k_slm + (B) * XMXA_KT + sg * 128, kr)
    #define XMXA_STORE_V(B) { \
        local uint* _xvs = v_slm + (B) * XMXA_VT + vh * 1024 + vp * 16; \
        intel_sub_group_block_write(_xvs +   0, as_uint((ushort2)(va.s0, vb.s0))); \
        intel_sub_group_block_write(_xvs + 128, as_uint((ushort2)(va.s1, vb.s1))); \
        intel_sub_group_block_write(_xvs + 256, as_uint((ushort2)(va.s2, vb.s2))); \
        intel_sub_group_block_write(_xvs + 384, as_uint((ushort2)(va.s3, vb.s3))); \
        intel_sub_group_block_write(_xvs + 512, as_uint((ushort2)(va.s4, vb.s4))); \
        intel_sub_group_block_write(_xvs + 640, as_uint((ushort2)(va.s5, vb.s5))); \
        intel_sub_group_block_write(_xvs + 768, as_uint((ushort2)(va.s6, vb.s6))); \
        intel_sub_group_block_write(_xvs + 896, as_uint((ushort2)(va.s7, vb.s7))); \
    }

    const int span = max(0, s1 - s0);
    const int n_tiles = (span + 15) >> 4;
    uint8 kr = (uint8)(0u);
    ushort8 va = (ushort8)(0), vb = (ushort8)(0);

    // Up to 8 GQA query heads starting at head_base (1 pass for G <= 8, 2 passes for G = 9..16 e.g. Flash-Next G = 12).
    // SG0/SG1 hold one 128-dim half each.
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (sg < 2) {
        #define XMXA_QN(N,R) q##N.s##R = (head_base + (R) < G) ? (short)q_in[((long)m * Hq + hkv * G + head_base + (R)) * 256 + dh * 128 + 16 * (N) + lane] : (short)0;
        #define XMXA_QR(R) { XMXA_QN(0,R) XMXA_QN(1,R) XMXA_QN(2,R) XMXA_QN(3,R) XMXA_QN(4,R) XMXA_QN(5,R) XMXA_QN(6,R) XMXA_QN(7,R) }
        XMXA_QR(0) XMXA_QR(1) XMXA_QR(2) XMXA_QR(3)
        XMXA_QR(4) XMXA_QR(5) XMXA_QR(6) XMXA_QR(7)
        #undef XMXA_QR
        #undef XMXA_QN
    }

    XMXA_LOAD_K(0); XMXA_STORE_K(0);
    XMXA_LOAD_K(1); XMXA_STORE_K(1);
    XMXA_LOAD_V(0); XMXA_STORE_V(0);
    XMXA_LOAD_K(2);
    XMXA_LOAD_V(1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e30f);
    local const uint* kqp = k_slm + 1024 * dh;
    local const uint* vqp = v_slm + 1024 * dh;
    local uint* xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (sg < 2) {
            local const uint* kb = kqp + cur * XMXA_KT;
            #define XMXA_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + ((N) << 7))), sc);
            XMXA_QK(0) XMXA_QK(1) XMXA_QK(2) XMXA_QK(3) XMXA_QK(4) XMXA_QK(5) XMXA_QK(6) XMXA_QK(7)
            #undef XMXA_QK
            intel_sub_group_block_write8(xwp + cur * XMXA_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        XMXA_STORE_K(cur);       // tile i+2, already in registers
        XMXA_LOAD_K(i + 3);
        XMXA_STORE_V(cur ^ 1);   // tile i+1, already in registers
        XMXA_LOAD_V(i + 2);
        if (sg < 2) {
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * XMXA_XT));
            sc *= scale;
            if (!XMXA_VALID(i)) sc = (float8)(-1e30f);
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
            const float8 pp = native_exp2((sc - m_max) * LOG2E);
            lp += pp;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(pp));
            local const uint* vb_ = vqp + cur * XMXA_VT;
            #define XMXA_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + ((N) << 7))), o##N);
            XMXA_PV(0) XMXA_PV(1) XMXA_PV(2) XMXA_PV(3) XMXA_PV(4) XMXA_PV(5) XMXA_PV(6) XMXA_PV(7)
            #undef XMXA_PV
        }
    }

    if (sg < 2) {
        #define XMXA_ROW_OUT(R) if (head_base + (R) < G) { \
            const int hq = hkv * G + head_base + (R); \
            const float lr = sub_group_reduce_add(lp.s##R); \
            if (num_splits == 1) { \
                const float inv_l = (lr > 0.0f) ? (1.0f / lr) : 0.0f; \
                intel_sub_group_block_write_us8(out_direct + ((long)m * Hq + hq) * 256 + dh * 128, (ushort8)( \
                    f32_to_bf16(o0.s##R * inv_l), f32_to_bf16(o1.s##R * inv_l), f32_to_bf16(o2.s##R * inv_l), f32_to_bf16(o3.s##R * inv_l), \
                    f32_to_bf16(o4.s##R * inv_l), f32_to_bf16(o5.s##R * inv_l), f32_to_bf16(o6.s##R * inv_l), f32_to_bf16(o7.s##R * inv_l))); \
            } else { \
                const long base_o = (((long)m * Hq + hq) * num_splits + sp) * 256; \
                float8 rv = (float8)(o0.s##R, o1.s##R, o2.s##R, o3.s##R, o4.s##R, o5.s##R, o6.s##R, o7.s##R); \
                intel_sub_group_block_write8((global uint*)(mid_o + base_o + dh * 128), as_uint8(rv)); \
                if (dh == 0 && lane == 0) { \
                    const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2; \
                    mid_ml[base_ml] = m_max.s##R; \
                    mid_ml[base_ml + 1] = lr; \
                } \
            } \
        }
        XMXA_ROW_OUT(0) XMXA_ROW_OUT(1) XMXA_ROW_OUT(2) XMXA_ROW_OUT(3)
        XMXA_ROW_OUT(4) XMXA_ROW_OUT(5) XMXA_ROW_OUT(6) XMXA_ROW_OUT(7)
        #undef XMXA_ROW_OUT
    }

    #undef XMXA_STORE_V
    #undef XMXA_STORE_K
    #undef XMXA_LOAD_V
    #undef XMXA_LOAD_K
    #undef XMXA_VALID
    #undef XMXA_TOKEN
}

// 5-xmx-ms. Multi-slot pointer-table twin of attn_gqa_xmx_d256 (256-GRF, 0 spills on bmg_g21 + bmg_g31).
//           Each row m = get_group_id(2) fetches its own K/V cache pointers from k_ptrs[m] / v_ptrs[m]
//           (WG-uniform scalar loads) and runs the exact same XMX BF16 DPAS math, SLM layout,
//           ((N) << 7) shifts, softmax rescaling, and reduction order as attn_gqa_xmx_d256, so
//           batched multi-slot decode matches single-slot greedy bit for bit (ndiff = 0) across
//           bucket 0 (pos < 128), bucket 1 (128 <= pos < 2051), and mixed bucket 0+1 steps.
#define MS_XMXA_KT 2048
#define MS_XMXA_VT 2048
#define MS_XMXA_XT 2048

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_attn_gqa_xmx_d256_s1(
    global const ushort* restrict q_in,      // [M, Hq, D] BF16
    global const ulong*  restrict k_ptrs,    // [M] -> K cache [max_seq, Hkv, D] BF16
    global const ulong*  restrict v_ptrs,    // [M] -> V cache [max_seq, Hkv, D] BF16
    global const int*    restrict positions, // [M]
    global float*        restrict mid_o,     // [M, Hq, num_splits, D] FP32
    global float*        restrict mid_ml,    // [M, Hq, num_splits, 2] FP32
    global ushort*       restrict out_direct,// [M, Hq, D] BF16 (num_splits == 1)
    const int Hq,
    const int Hkv,
    const int D,
    const int num_splits,
    const float scale
) {
    const int sp   = (int)get_group_id(0);
    const int g1   = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    if (D != 256 || G < 1 || G > 16 || Hq != G * Hkv) return;
    const int n_hg      = (G + 7) >> 3;
    const int hkv       = g1 / n_hg;
    const int head_base = (g1 - hkv * n_hg) * 8;

    const int pos = positions[m];
    int row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && sg == 0 && lane == 0) {
            for (int r = 0; r < 8; ++r) {
                if (head_base + r >= G) break;
                const int hq = hkv * G + head_base + r;
                const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
                mid_ml[base_ml]     = -1e30f;
                mid_ml[base_ml + 1] = 0.0f;
            }
        }
        return;
    }
    const int t_end = pos + 1;
    const int chunk = (t_end + row_splits - 1) / row_splits;
    const int s0 = sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;

    local uint  k_slm[2 * MS_XMXA_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * MS_XMXA_VT] __attribute__((aligned(64)));
    local float x_slm[2 * MS_XMXA_XT] __attribute__((aligned(64)));

    const float LOG2E = 1.4426950408889634f;
    const int dh = sg;                 // valid only on compute SGs 0/1
    const int vp = sg & 7;             // V staging key pair
    const int vh = sg >> 3;            // V staging D half
    const int kv_row = 512;            // BF16 bytes per (token, kv head)
    const int kv_tok = Hkv * kv_row;
    global const ushort* k_cache = (global const ushort*)(ulong)k_ptrs[m];
    global const ushort* v_cache = (global const ushort*)(ulong)v_ptrs[m];
    global const uchar* kc = (global const uchar*)k_cache + hkv * kv_row + sg * (kv_row >> 4);
    global const uchar* vc = (global const uchar*)v_cache + hkv * kv_row + vh * (kv_row >> 1);

    #define MS_XMXA_TOKEN(TI) (s0 + (TI) * 16 + lane)
    #define MS_XMXA_VALID(TI) ((TI) < n_tiles && MS_XMXA_TOKEN(TI) < s1)
    #define MS_XMXA_LOAD_K(TI) { \
        const int _xt = MS_XMXA_TOKEN(TI); \
        if (MS_XMXA_VALID(TI)) { \
            kr = vload8(0, (global const uint*)(kc + (ulong)(uint)_xt * (ulong)(uint)kv_tok)); \
        } else { \
            kr = (uint8)(0u); \
        } \
    }
    #define MS_XMXA_LOAD_V(TI) { \
        const int _xta = s0 + (TI) * 16 + 2 * vp; \
        const int _xtb = _xta + 1; \
        const bool _xva = ((TI) < n_tiles && _xta < s1); \
        const bool _xvb = ((TI) < n_tiles && _xtb < s1); \
        va = _xva ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_xta * (ulong)(uint)kv_tok)) : (ushort8)(0); \
        vb = _xvb ? intel_sub_group_block_read_us8((global const ushort*)(vc + (ulong)(uint)_xtb * (ulong)(uint)kv_tok)) : (ushort8)(0); \
    }
    #define MS_XMXA_STORE_K(B) \
        intel_sub_group_block_write8(k_slm + (B) * MS_XMXA_KT + sg * 128, kr)
    #define MS_XMXA_STORE_V(B) { \
        local uint* _xvs = v_slm + (B) * MS_XMXA_VT + vh * 1024 + vp * 16; \
        intel_sub_group_block_write(_xvs +   0, as_uint((ushort2)(va.s0, vb.s0))); \
        intel_sub_group_block_write(_xvs + 128, as_uint((ushort2)(va.s1, vb.s1))); \
        intel_sub_group_block_write(_xvs + 256, as_uint((ushort2)(va.s2, vb.s2))); \
        intel_sub_group_block_write(_xvs + 384, as_uint((ushort2)(va.s3, vb.s3))); \
        intel_sub_group_block_write(_xvs + 512, as_uint((ushort2)(va.s4, vb.s4))); \
        intel_sub_group_block_write(_xvs + 640, as_uint((ushort2)(va.s5, vb.s5))); \
        intel_sub_group_block_write(_xvs + 768, as_uint((ushort2)(va.s6, vb.s6))); \
        intel_sub_group_block_write(_xvs + 896, as_uint((ushort2)(va.s7, vb.s7))); \
    }

    const int span = max(0, s1 - s0);
    const int n_tiles = (span + 15) >> 4;
    uint8 kr = (uint8)(0u);
    ushort8 va = (ushort8)(0), vb = (ushort8)(0);

    // Up to 8 GQA query heads starting at head_base (1 pass for G <= 8, 2 passes for G = 9..16 e.g. Flash-Next G = 12).
    // SG0/SG1 hold one 128-dim half each.
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (sg < 2) {
        #define MS_XMXA_QN(N,R) q##N.s##R = (head_base + (R) < G) ? (short)q_in[((long)m * Hq + hkv * G + head_base + (R)) * 256 + dh * 128 + 16 * (N) + lane] : (short)0;
        #define MS_XMXA_QR(R) { MS_XMXA_QN(0,R) MS_XMXA_QN(1,R) MS_XMXA_QN(2,R) MS_XMXA_QN(3,R) MS_XMXA_QN(4,R) MS_XMXA_QN(5,R) MS_XMXA_QN(6,R) MS_XMXA_QN(7,R) }
        MS_XMXA_QR(0) MS_XMXA_QR(1) MS_XMXA_QR(2) MS_XMXA_QR(3)
        MS_XMXA_QR(4) MS_XMXA_QR(5) MS_XMXA_QR(6) MS_XMXA_QR(7)
        #undef MS_XMXA_QR
        #undef MS_XMXA_QN
    }

    MS_XMXA_LOAD_K(0); MS_XMXA_STORE_K(0);
    MS_XMXA_LOAD_K(1); MS_XMXA_STORE_K(1);
    MS_XMXA_LOAD_V(0); MS_XMXA_STORE_V(0);
    MS_XMXA_LOAD_K(2);
    MS_XMXA_LOAD_V(1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e30f);
    local const uint* kqp = k_slm + 1024 * dh;
    local const uint* vqp = v_slm + 1024 * dh;
    local uint* xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (sg < 2) {
            local const uint* kb = kqp + cur * MS_XMXA_KT;
            #define MS_XMXA_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + ((N) << 7))), sc);
            MS_XMXA_QK(0) MS_XMXA_QK(1) MS_XMXA_QK(2) MS_XMXA_QK(3) MS_XMXA_QK(4) MS_XMXA_QK(5) MS_XMXA_QK(6) MS_XMXA_QK(7)
            #undef MS_XMXA_QK
            intel_sub_group_block_write8(xwp + cur * MS_XMXA_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        MS_XMXA_STORE_K(cur);       // tile i+2, already in registers
        MS_XMXA_LOAD_K(i + 3);
        MS_XMXA_STORE_V(cur ^ 1);   // tile i+1, already in registers
        MS_XMXA_LOAD_V(i + 2);
        if (sg < 2) {
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * MS_XMXA_XT));
            sc *= scale;
            if (!MS_XMXA_VALID(i)) sc = (float8)(-1e30f);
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
            const float8 pp = native_exp2((sc - m_max) * LOG2E);
            lp += pp;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(pp));
            local const uint* vb_ = vqp + cur * MS_XMXA_VT;
            #define MS_XMXA_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + ((N) << 7))), o##N);
            MS_XMXA_PV(0) MS_XMXA_PV(1) MS_XMXA_PV(2) MS_XMXA_PV(3) MS_XMXA_PV(4) MS_XMXA_PV(5) MS_XMXA_PV(6) MS_XMXA_PV(7)
            #undef MS_XMXA_PV
        }
    }

    if (sg < 2) {
        #define MS_XMXA_ROW_OUT(R) if (head_base + (R) < G) { \
            const int hq = hkv * G + head_base + (R); \
            const float lr = sub_group_reduce_add(lp.s##R); \
            if (num_splits == 1) { \
                const float inv_l = (lr > 0.0f) ? (1.0f / lr) : 0.0f; \
                intel_sub_group_block_write_us8(out_direct + ((long)m * Hq + hq) * 256 + dh * 128, (ushort8)( \
                    f32_to_bf16(o0.s##R * inv_l), f32_to_bf16(o1.s##R * inv_l), f32_to_bf16(o2.s##R * inv_l), f32_to_bf16(o3.s##R * inv_l), \
                    f32_to_bf16(o4.s##R * inv_l), f32_to_bf16(o5.s##R * inv_l), f32_to_bf16(o6.s##R * inv_l), f32_to_bf16(o7.s##R * inv_l))); \
            } else { \
                const long base_o = (((long)m * Hq + hq) * num_splits + sp) * 256; \
                float8 rv = (float8)(o0.s##R, o1.s##R, o2.s##R, o3.s##R, o4.s##R, o5.s##R, o6.s##R, o7.s##R); \
                intel_sub_group_block_write8((global uint*)(mid_o + base_o + dh * 128), as_uint8(rv)); \
                if (dh == 0 && lane == 0) { \
                    const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2; \
                    mid_ml[base_ml] = m_max.s##R; \
                    mid_ml[base_ml + 1] = lr; \
                } \
            } \
        }
        MS_XMXA_ROW_OUT(0) MS_XMXA_ROW_OUT(1) MS_XMXA_ROW_OUT(2) MS_XMXA_ROW_OUT(3)
        MS_XMXA_ROW_OUT(4) MS_XMXA_ROW_OUT(5) MS_XMXA_ROW_OUT(6) MS_XMXA_ROW_OUT(7)
        #undef MS_XMXA_ROW_OUT
    }

    #undef MS_XMXA_STORE_V
    #undef MS_XMXA_STORE_K
    #undef MS_XMXA_LOAD_V
    #undef MS_XMXA_LOAD_K
    #undef MS_XMXA_VALID
    #undef MS_XMXA_TOKEN
}
#undef MS_XMXA_XT
#undef MS_XMXA_VT
#undef MS_XMXA_KT

// 6. Attention Split-KV Stage 2 Reduce (only launched when num_splits > 1)
kernel void attn_gqa_bf16_stage2(
    global const float* restrict mid_o,
    global const float* restrict mid_ml,
    global ushort* restrict out,
    const int Hq,
    const int D,
    const int num_splits
) {
    int hq = (int)get_group_id(0);
    int m  = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int d_iters = D >> 8;

    long ml_base = ((long)m * Hq + hq) * num_splits * 2;
    float global_m = -1e30f;
    int s0 = 0;
    for (; s0 + 16 <= num_splits; s0 += 16) {
        long mb = ml_base + (long)s0 * 2;
        float m0 = mid_ml[mb + 0]; float l0 = mid_ml[mb + 1];
        float m1 = mid_ml[mb + 2]; float l1 = mid_ml[mb + 3];
        float m2 = mid_ml[mb + 4]; float l2 = mid_ml[mb + 5];
        float m3 = mid_ml[mb + 6]; float l3 = mid_ml[mb + 7];
        float m4 = mid_ml[mb + 8]; float l4 = mid_ml[mb + 9];
        float m5 = mid_ml[mb + 10]; float l5 = mid_ml[mb + 11];
        float m6 = mid_ml[mb + 12]; float l6 = mid_ml[mb + 13];
        float m7 = mid_ml[mb + 14]; float l7 = mid_ml[mb + 15];
        float m8 = mid_ml[mb + 16]; float l8 = mid_ml[mb + 17];
        float m9 = mid_ml[mb + 18]; float l9 = mid_ml[mb + 19];
        float m10 = mid_ml[mb + 20]; float l10 = mid_ml[mb + 21];
        float m11 = mid_ml[mb + 22]; float l11 = mid_ml[mb + 23];
        float m12 = mid_ml[mb + 24]; float l12 = mid_ml[mb + 25];
        float m13 = mid_ml[mb + 26]; float l13 = mid_ml[mb + 27];
        float m14 = mid_ml[mb + 28]; float l14 = mid_ml[mb + 29];
        float m15 = mid_ml[mb + 30]; float l15 = mid_ml[mb + 31];
        if (l0 > 0.0f) global_m = fmax(global_m, m0);
        if (l1 > 0.0f) global_m = fmax(global_m, m1);
        if (l2 > 0.0f) global_m = fmax(global_m, m2);
        if (l3 > 0.0f) global_m = fmax(global_m, m3);
        if (l4 > 0.0f) global_m = fmax(global_m, m4);
        if (l5 > 0.0f) global_m = fmax(global_m, m5);
        if (l6 > 0.0f) global_m = fmax(global_m, m6);
        if (l7 > 0.0f) global_m = fmax(global_m, m7);
        if (l8 > 0.0f) global_m = fmax(global_m, m8);
        if (l9 > 0.0f) global_m = fmax(global_m, m9);
        if (l10 > 0.0f) global_m = fmax(global_m, m10);
        if (l11 > 0.0f) global_m = fmax(global_m, m11);
        if (l12 > 0.0f) global_m = fmax(global_m, m12);
        if (l13 > 0.0f) global_m = fmax(global_m, m13);
        if (l14 > 0.0f) global_m = fmax(global_m, m14);
        if (l15 > 0.0f) global_m = fmax(global_m, m15);
    }
    for (; s0 < num_splits; ++s0) {
        float l = mid_ml[ml_base + s0 * 2 + 1];
        if (l > 0.0f) global_m = fmax(global_m, mid_ml[ml_base + s0 * 2]);
    }
    float total_l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    long o_base = ((long)m * Hq + hq) * num_splits * D;

    int s = 0;
    for (; s + 16 <= num_splits; s += 16) {
        long mb = ml_base + (long)s * 2;
        long ob = o_base + (long)s * D;
        float m0 = mid_ml[mb + 0]; float l0 = mid_ml[mb + 1];
        float m1 = mid_ml[mb + 2]; float l1 = mid_ml[mb + 3];
        float m2 = mid_ml[mb + 4]; float l2 = mid_ml[mb + 5];
        float m3 = mid_ml[mb + 6]; float l3 = mid_ml[mb + 7];
        float m4 = mid_ml[mb + 8]; float l4 = mid_ml[mb + 9];
        float m5 = mid_ml[mb + 10]; float l5 = mid_ml[mb + 11];
        float m6 = mid_ml[mb + 12]; float l6 = mid_ml[mb + 13];
        float m7 = mid_ml[mb + 14]; float l7 = mid_ml[mb + 15];
        float m8 = mid_ml[mb + 16]; float l8 = mid_ml[mb + 17];
        float m9 = mid_ml[mb + 18]; float l9 = mid_ml[mb + 19];
        float m10 = mid_ml[mb + 20]; float l10 = mid_ml[mb + 21];
        float m11 = mid_ml[mb + 22]; float l11 = mid_ml[mb + 23];
        float m12 = mid_ml[mb + 24]; float l12 = mid_ml[mb + 25];
        float m13 = mid_ml[mb + 26]; float l13 = mid_ml[mb + 27];
        float m14 = mid_ml[mb + 28]; float l14 = mid_ml[mb + 29];
        float m15 = mid_ml[mb + 30]; float l15 = mid_ml[mb + 31];
        float o0 = mid_o[ob + 0 * D + lid];
        float o1 = mid_o[ob + 1 * D + lid];
        float o2 = mid_o[ob + 2 * D + lid];
        float o3 = mid_o[ob + 3 * D + lid];
        float o4 = mid_o[ob + 4 * D + lid];
        float o5 = mid_o[ob + 5 * D + lid];
        float o6 = mid_o[ob + 6 * D + lid];
        float o7 = mid_o[ob + 7 * D + lid];
        float o8 = mid_o[ob + 8 * D + lid];
        float o9 = mid_o[ob + 9 * D + lid];
        float o10 = mid_o[ob + 10 * D + lid];
        float o11 = mid_o[ob + 11 * D + lid];
        float o12 = mid_o[ob + 12 * D + lid];
        float o13 = mid_o[ob + 13 * D + lid];
        float o14 = mid_o[ob + 14 * D + lid];
        float o15 = mid_o[ob + 15 * D + lid];
        float q[16];
        if (d_iters > 1) {
            q[0] = mid_o[ob + 0 * D + lid + 256];
            q[1] = mid_o[ob + 1 * D + lid + 256];
            q[2] = mid_o[ob + 2 * D + lid + 256];
            q[3] = mid_o[ob + 3 * D + lid + 256];
            q[4] = mid_o[ob + 4 * D + lid + 256];
            q[5] = mid_o[ob + 5 * D + lid + 256];
            q[6] = mid_o[ob + 6 * D + lid + 256];
            q[7] = mid_o[ob + 7 * D + lid + 256];
            q[8] = mid_o[ob + 8 * D + lid + 256];
            q[9] = mid_o[ob + 9 * D + lid + 256];
            q[10] = mid_o[ob + 10 * D + lid + 256];
            q[11] = mid_o[ob + 11 * D + lid + 256];
            q[12] = mid_o[ob + 12 * D + lid + 256];
            q[13] = mid_o[ob + 13 * D + lid + 256];
            q[14] = mid_o[ob + 14 * D + lid + 256];
            q[15] = mid_o[ob + 15 * D + lid + 256];
        }
        if (l0 > 0.0f) {
            float w = exp(m0 - global_m);
            total_l = fma(l0, w, total_l);
            acc0 = fma(o0, w, acc0);
            if (d_iters > 1) acc1 = fma(q[0], w, acc1);
        }
        if (l1 > 0.0f) {
            float w = exp(m1 - global_m);
            total_l = fma(l1, w, total_l);
            acc0 = fma(o1, w, acc0);
            if (d_iters > 1) acc1 = fma(q[1], w, acc1);
        }
        if (l2 > 0.0f) {
            float w = exp(m2 - global_m);
            total_l = fma(l2, w, total_l);
            acc0 = fma(o2, w, acc0);
            if (d_iters > 1) acc1 = fma(q[2], w, acc1);
        }
        if (l3 > 0.0f) {
            float w = exp(m3 - global_m);
            total_l = fma(l3, w, total_l);
            acc0 = fma(o3, w, acc0);
            if (d_iters > 1) acc1 = fma(q[3], w, acc1);
        }
        if (l4 > 0.0f) {
            float w = exp(m4 - global_m);
            total_l = fma(l4, w, total_l);
            acc0 = fma(o4, w, acc0);
            if (d_iters > 1) acc1 = fma(q[4], w, acc1);
        }
        if (l5 > 0.0f) {
            float w = exp(m5 - global_m);
            total_l = fma(l5, w, total_l);
            acc0 = fma(o5, w, acc0);
            if (d_iters > 1) acc1 = fma(q[5], w, acc1);
        }
        if (l6 > 0.0f) {
            float w = exp(m6 - global_m);
            total_l = fma(l6, w, total_l);
            acc0 = fma(o6, w, acc0);
            if (d_iters > 1) acc1 = fma(q[6], w, acc1);
        }
        if (l7 > 0.0f) {
            float w = exp(m7 - global_m);
            total_l = fma(l7, w, total_l);
            acc0 = fma(o7, w, acc0);
            if (d_iters > 1) acc1 = fma(q[7], w, acc1);
        }
        if (l8 > 0.0f) {
            float w = exp(m8 - global_m);
            total_l = fma(l8, w, total_l);
            acc0 = fma(o8, w, acc0);
            if (d_iters > 1) acc1 = fma(q[8], w, acc1);
        }
        if (l9 > 0.0f) {
            float w = exp(m9 - global_m);
            total_l = fma(l9, w, total_l);
            acc0 = fma(o9, w, acc0);
            if (d_iters > 1) acc1 = fma(q[9], w, acc1);
        }
        if (l10 > 0.0f) {
            float w = exp(m10 - global_m);
            total_l = fma(l10, w, total_l);
            acc0 = fma(o10, w, acc0);
            if (d_iters > 1) acc1 = fma(q[10], w, acc1);
        }
        if (l11 > 0.0f) {
            float w = exp(m11 - global_m);
            total_l = fma(l11, w, total_l);
            acc0 = fma(o11, w, acc0);
            if (d_iters > 1) acc1 = fma(q[11], w, acc1);
        }
        if (l12 > 0.0f) {
            float w = exp(m12 - global_m);
            total_l = fma(l12, w, total_l);
            acc0 = fma(o12, w, acc0);
            if (d_iters > 1) acc1 = fma(q[12], w, acc1);
        }
        if (l13 > 0.0f) {
            float w = exp(m13 - global_m);
            total_l = fma(l13, w, total_l);
            acc0 = fma(o13, w, acc0);
            if (d_iters > 1) acc1 = fma(q[13], w, acc1);
        }
        if (l14 > 0.0f) {
            float w = exp(m14 - global_m);
            total_l = fma(l14, w, total_l);
            acc0 = fma(o14, w, acc0);
            if (d_iters > 1) acc1 = fma(q[14], w, acc1);
        }
        if (l15 > 0.0f) {
            float w = exp(m15 - global_m);
            total_l = fma(l15, w, total_l);
            acc0 = fma(o15, w, acc0);
            if (d_iters > 1) acc1 = fma(q[15], w, acc1);
        }
    }
    for (; s < num_splits; ++s) {
        float l = mid_ml[ml_base + s * 2 + 1];
        if (l > 0.0f) {
            float w = exp(mid_ml[ml_base + s * 2] - global_m);
            total_l = fma(l, w, total_l);
            long off = o_base + (long)s * D;
            acc0 = fma(mid_o[off + lid], w, acc0);
            if (d_iters > 1) acc1 = fma(mid_o[off + lid + 256], w, acc1);
        }
    }
    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    global ushort* dst = out + ((long)m * Hq + hq) * D;
    dst[lid] = f32_to_bf16(acc0 * inv_l);
    if (d_iters > 1) dst[lid + 256] = f32_to_bf16(acc1 * inv_l);
}

// 7. GeLU-tanh gated multiply
kernel void gelu_tanh_mul_bf16(
    global const ushort* restrict in_gu,
    global ushort* restrict out,
    const int I
) {
    int row = (int)get_group_id(1);
    int i   = (int)get_global_id(0);
    if (i >= I) return;
    long base = (long)row * (2 * I);
    float g = bf16_to_f32(in_gu[base + i]);
    float u = bf16_to_f32(in_gu[base + I + i]);
    out[(long)row * I + i] = f32_to_bf16(gelu_tanh_f32(g) * u);
}

inline float gemma4_bf16_dot(global const ushort* x, global const ushort* w, int H, int lane) {
    global const uint4* wp = (global const uint4*)w;
    global const uint4* xp = (global const uint4*)x;
    int chunks = H >> 3;
    float acc = 0.0f;
    for (int c = lane; c < chunks; c += 16) {
        uint4 wpk = wp[c];
        uint4 xpk = xp[c];
        acc = fma(as_float((xpk.x & 0xFFFFu) << 16), as_float((wpk.x & 0xFFFFu) << 16), acc);
        acc = fma(as_float(xpk.x & 0xFFFF0000u),      as_float(wpk.x & 0xFFFF0000u),      acc);
        acc = fma(as_float((xpk.y & 0xFFFFu) << 16), as_float((wpk.y & 0xFFFFu) << 16), acc);
        acc = fma(as_float(xpk.y & 0xFFFF0000u),      as_float(wpk.y & 0xFFFF0000u),      acc);
        acc = fma(as_float((xpk.z & 0xFFFFu) << 16), as_float((wpk.z & 0xFFFFu) << 16), acc);
        acc = fma(as_float(xpk.z & 0xFFFF0000u),      as_float(wpk.z & 0xFFFF0000u),      acc);
        acc = fma(as_float((xpk.w & 0xFFFFu) << 16), as_float((wpk.w & 0xFFFFu) << 16), acc);
        acc = fma(as_float(xpk.w & 0xFFFF0000u),      as_float(wpk.w & 0xFFFF0000u),      acc);
    }
    return sub_group_reduce_add(acc);
}

// 8a. One expert output per subgroup, eight outputs per workgroup.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_router_gemv_bf16(
    global const ushort* restrict r_in, global const ushort* restrict router_proj,
    global float* restrict router_logits, const int H, const int E
) {
    int e = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    int m = (int)get_group_id(1);
    int lane = (int)get_sub_group_local_id();
    if (e >= E) return;
    float tot = gemma4_bf16_dot(r_in + (long)m * H, router_proj + (long)e * H, H, lane);
    if (lane == 0) router_logits[(long)m * E + e] = tot;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_ple_project_bf16(
    global const ushort* restrict input, global const ushort* restrict weights,
    global ushort* restrict output, const int K, const int N, const float scale
) {
    int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    int row = (int)get_group_id(1);
    int lane = (int)get_sub_group_local_id();
    if (col >= N) return;
    float tot = gemma4_bf16_dot(input + (long)row * K, weights + (long)col * K, K, lane);
    if (lane == 0) output[(long)row * N + col] = f32_to_bf16(bf16_to_f32(f32_to_bf16(tot)) * scale);
}

// One 256-element PLE slice per (layer, token), including the BF16 rounding before scaling.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_ple_inputs_bf16(
    global const ushort* restrict projection, global const ushort* restrict norm,
    global const ushort* restrict table_low, global const ushort* restrict table_high,
    global const int* restrict tokens, global ushort* restrict output,
    const int layers, const int split_token, const float eps
) {
    int layer = (int)get_group_id(0);
    int row = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int lane = (int)get_sub_group_local_id();
    local float norm_sums[16];
    long index = ((long)row * layers + layer) * 256 + lid;
    float value = bf16_to_f32(projection[index]);
    float sum = sub_group_reduce_add(value * value);
    if (lane == 0) norm_sums[get_sub_group_id()] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_id() == 0) {
        float total = sub_group_reduce_add(norm_sums[lane]);
        if (lane == 0) norm_sums[0] = rsqrt(total / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int token = tokens[row];
    global const ushort* table = token < split_token ? table_low : table_high;
    int local_token = token < split_token ? token : token - split_token;
    long offset = ((long)local_token * layers + layer) * 256 + lid;
    float context = bf16_to_f32(f32_to_bf16(value * norm_sums[0] * bf16_to_f32(norm[lid])));
    float identity = bf16_to_f32(f32_to_bf16(bf16_to_f32(table[offset]) * 16.0f));
    float combined = bf16_to_f32(f32_to_bf16(context + identity));
    output[index] = f32_to_bf16(combined * 0.7071067811865475f);
}

kernel void gemma4_ple_gate_bf16(
    global ushort* restrict gate, global const ushort* restrict inputs, const int layer, const int layers
) {
    int lid = (int)get_local_id(0);
    int row = (int)get_group_id(1);
    long index = (long)row * 256 + lid;
    float g = bf16_to_f32(f32_to_bf16(gelu_tanh_f32(bf16_to_f32(gate[index]))));
    float value = bf16_to_f32(inputs[((long)row * layers + layer) * 256 + lid]);
    gate[index] = f32_to_bf16(g * value);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_mtp_centroids(
    global const ushort* restrict hidden, global const ushort* restrict centroids,
    global float* restrict scores, const int H
) {
    int col = (int)get_group_id(0) * 8 + (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    float score = gemma4_bf16_dot(hidden, centroids + (long)col * H, H, lane);
    if (lane == 0) scores[col] = bf16_to_f32(f32_to_bf16(score));
}

// Use the top centroid clusters to score only their canonical vocabulary rows.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_mtp_ordered_argmax(
    global const ushort* restrict hidden, global const ushort* restrict embedding,
    global const int* restrict ordering, global const int* restrict selected,
    global float* restrict wg_val, global int* restrict wg_ids,
    const int H, const int cluster_size
) {
    int wg = (int)get_group_id(0);
    int sg = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int candidate = wg * 8 + sg;
    int token = ordering[selected[candidate / cluster_size] * cluster_size + candidate % cluster_size];
    float score = gemma4_bf16_dot(hidden, embedding + (long)token * H, H, lane);
    local float values[8];
    local int ids[8];
    if (lane == 0) {
        values[sg] = bf16_to_f32(f32_to_bf16(score));
        ids[sg] = token;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_local_id(0) == 0) {
        float best = values[0];
        int best_id = ids[0];
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best || (values[i] == best && ids[i] < best_id)) {
                best = values[i];
                best_id = ids[i];
            }
        }
        wg_val[wg] = best;
        wg_ids[wg] = best_id;
    }
}

// 8b. 100% PARALLEL 128-Thread Subgroup-Reduced Softmax-128 + TopK(8) + Renorm (<3 us!)
//     Zero serial loops! All 128 threads compute exp2 in parallel, then 8 rounds of 2-level subgroup argmax!
//     Grid: (M, 1), Local: (128, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_router_topk_only(
    global const float* restrict router_logits,
    global const ushort* restrict per_expert_scale,
    global int* restrict topk_ids,
    global float* restrict topk_weights,
    const int E,
    const int top_k
) {
    int m    = (int)get_group_id(0);
    int e    = (int)get_local_id(0);
    int sg   = e >> 4;   // 0..7
    int lane = e & 15;   // 0..15

    local float sg_max[8];
    local int   sg_idx[8];
    local float sg_sum[8];
    local float top_probs[8];
    local int   top_ids_l[8];

    float val = (e < E) ? router_logits[(long)m * E + e] : -1e30f;

    // 1. Parallel max over 128 elements
    float smax = sub_group_reduce_max(val);
    if (lane == 0) sg_max[sg] = smax;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_max[lane] : -1e30f;
        t = sub_group_reduce_max(t);
        if (lane == 0) sg_max[0] = t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float max_l = sg_max[0];

    // 2. Parallel exp2 + sum over 128 elements
    const float LOG2E = 1.4426950408889634f;
    float ev = (e < E) ? native_exp2((val - max_l) * LOG2E) : 0.0f;
    float ssum = sub_group_reduce_add(ev);
    if (lane == 0) sg_sum[sg] = ssum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sum[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sum[0] = 1.0f / t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float prob = ev * sg_sum[0];

    // 3. 8 rounds of parallel subgroup max (zero scalar 128-loops!)
    float cur = val;
    for (int k = 0; k < top_k; ++k) {
        float gm = sub_group_reduce_max(cur);
        // Tie-break: lowest lane index with cur == gm wins
        int win_lane = sub_group_reduce_min((cur == gm) ? lane : 32);
        if (lane == 0) {
            sg_max[sg] = gm;
            sg_idx[sg] = sg * 16 + win_lane;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float v8 = (lane < 8) ? sg_max[lane] : -1e30f;
            float best = sub_group_reduce_max(v8);
            int best_sg = sub_group_reduce_min((lane < 8 && v8 == best) ? lane : 32);
            if (lane == 0) {
                top_ids_l[k] = sg_idx[best_sg];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int chosen = top_ids_l[k];
        if (e == chosen) {
            top_probs[k] = prob;
            cur = -1e30f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 4. Renormalize top-K & multiply by per_expert_scale in parallel (8 lanes of sg 0)
    if (sg == 0 && lane < top_k) {
        float p = top_probs[lane];
        float renorm = 0.0f;
        for (int k = 0; k < top_k; ++k) renorm += top_probs[k];
        float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
        int id = top_ids_l[lane];
        topk_ids[m * top_k + lane] = id;
        topk_weights[m * top_k + lane] = p * inv_r * bf16_to_f32(per_expert_scale[id]);
    }
}

// 9. MoE Weighted Reduce
kernel void moe_weighted_reduce_bf16(
    global const ushort* restrict expert_out,
    global const float* restrict topk_weights,
    global ushort* restrict out,
    const int H,
    const int top_k
) {
    int m = (int)get_group_id(1);
    int h = (int)get_global_id(0);
    if (h >= H) return;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float w = topk_weights[m * top_k + k];
        float v = bf16_to_f32(expert_out[((long)m * top_k + k) * H + h]);
        acc = fma(w, v, acc);
    }
    out[(long)m * H + h] = f32_to_bf16(acc);
}

// 10. Fused Gemma-4 Post-FFN Combine
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_post_ffn_combine_bf16(
    global const ushort* restrict h1,
    global const ushort* restrict h2,
    global const ushort* restrict residual,
    global const ushort* restrict w_post1,
    global const ushort* restrict w_post2,
    global const ushort* restrict w_post,
    global const ushort* restrict layer_scalar_ptr,
    global ushort* restrict out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    local float sg_s1[16];
    local float sg_s2[16];
    local float sg_sc[16];
    local float comb[2816];

    global const ushort* r1 = h1 + (long)m * H;
    global const ushort* r2 = h2 + (long)m * H;
    global const ushort* res = residual + (long)m * H;
    global ushort* dst = out + (long)m * H;

    float s1 = 0.0f, s2 = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v1 = bf16_to_f32(r1[i]);
        float v2 = bf16_to_f32(r2[i]);
        s1 = fma(v1, v1, s1);
        s2 = fma(v2, v2, s2);
    }
    s1 = sub_group_reduce_add(s1);
    s2 = sub_group_reduce_add(s2);
    if (lane == 0) { sg_s1[sg] = s1; sg_s2[sg] = s2; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t1 = sub_group_reduce_add(sg_s1[lane]);
        float t2 = sub_group_reduce_add(sg_s2[lane]);
        if (lane == 0) {
            sg_s1[0] = rsqrt(t1 / (float)H + eps);
            sg_s2[0] = rsqrt(t2 / (float)H + eps);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv1 = sg_s1[0];
    float inv2 = sg_s2[0];

    float sc = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float a = bf16_to_f32(f32_to_bf16(bf16_to_f32(r1[i]) * inv1 * bf16_to_f32(w_post1[i])));
        float b = bf16_to_f32(f32_to_bf16(bf16_to_f32(r2[i]) * inv2 * bf16_to_f32(w_post2[i])));
        float c = bf16_to_f32(f32_to_bf16(a + b));
        comb[i] = c;
        sc = fma(c, c, sc);
    }
    sc = sub_group_reduce_add(sc);
    if (lane == 0) sg_sc[sg] = sc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float tc = sub_group_reduce_add(sg_sc[lane]);
        if (lane == 0) sg_sc[0] = rsqrt(tc / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float invc = sg_sc[0];
    float lscale = bf16_to_f32(layer_scalar_ptr[0]);

    for (int i = lid; i < H; i += 256) {
        float pn = bf16_to_f32(f32_to_bf16(comb[i] * invc * bf16_to_f32(w_post[i])));
        float added = bf16_to_f32(f32_to_bf16(pn + bf16_to_f32(res[i])));
        dst[i] = f32_to_bf16(added * lscale);
    }
}


// 10b. Fused Dense Gemma-4 Post-FFN (RMSNorm + Residual Add + Layer Scalar, arbitrary H)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_dense_post_ffn_bf16(
    global const ushort* restrict mlp_out,
    global const ushort* restrict w_post,
    global const ushort* restrict residual,
    global const ushort* restrict layer_scalar_ptr,
    global ushort* restrict out,
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;

    local float sg_sums[16];
    global const ushort* x = mlp_out + (long)m * H;
    global const ushort* res = residual + (long)m * H;
    global ushort* dst = out + (long)m * H;

    float s = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float v = bf16_to_f32(x[i]);
        s = fma(v, v, s);
    }
    s = sub_group_reduce_add(s);
    if (lane == 0) sg_sums[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = sg_sums[0];
    float lscale = bf16_to_f32(layer_scalar_ptr[0]);

    for (int i = lid; i < H; i += 256) {
        float pn = bf16_to_f32(f32_to_bf16(bf16_to_f32(x[i]) * inv * bf16_to_f32(w_post[i])));
        float added = bf16_to_f32(f32_to_bf16(pn + bf16_to_f32(res[i])));
        dst[i] = f32_to_bf16(added * lscale);
    }
}

// 11. High-bandwidth BF16 Tied LM-Head GEMV + Softcap (already hitting 525 GB/s = 100% silicon!)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lm_head_bf16_gemv_softcap(
    global const ushort* restrict x,
    global const ushort* restrict W,
    global float* restrict logits_out,
    global float* restrict wg_max_val,
    global int* restrict wg_max_idx,
    const int M,
    const int V,
    const int H,
    const float softcap
) {
    int wgid = (int)get_group_id(0);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    int v    = wgid * 8 + sg;
    int num_wg = (int)get_num_groups(0);

    float acc[8];
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    if (v < V) {
        global const uint4* wv = (global const uint4*)(W + (long)v * H);
        int chunks = H >> 3;
        for (int c = lane; c < chunks; c += 16) {
            uint4 wpack = wv[c];
            float wf[8];
            wf[0] = as_float((wpack.x & 0xFFFFu) << 16);
            wf[1] = as_float(wpack.x & 0xFFFF0000u);
            wf[2] = as_float((wpack.y & 0xFFFFu) << 16);
            wf[3] = as_float(wpack.y & 0xFFFF0000u);
            wf[4] = as_float((wpack.z & 0xFFFFu) << 16);
            wf[5] = as_float(wpack.z & 0xFFFF0000u);
            wf[6] = as_float((wpack.w & 0xFFFFu) << 16);
            wf[7] = as_float(wpack.w & 0xFFFF0000u);

            int base_h = c << 3;
            for (int m = 0; m < M; ++m) {
                global const uint4* xm = (global const uint4*)(x + (long)m * H + base_h);
                uint4 xpack = xm[0];
                float s = acc[m];
                s = fma(as_float((xpack.x & 0xFFFFu) << 16), wf[0], s);
                s = fma(as_float(xpack.x & 0xFFFF0000u),      wf[1], s);
                s = fma(as_float((xpack.y & 0xFFFFu) << 16), wf[2], s);
                s = fma(as_float(xpack.y & 0xFFFF0000u),      wf[3], s);
                s = fma(as_float((xpack.z & 0xFFFFu) << 16), wf[4], s);
                s = fma(as_float(xpack.z & 0xFFFF0000u),      wf[5], s);
                s = fma(as_float((xpack.w & 0xFFFFu) << 16), wf[6], s);
                s = fma(as_float(xpack.w & 0xFFFF0000u),      wf[7], s);
                acc[m] = s;
            }
        }
    }

    local float sg_val[8][8];
    for (int m = 0; m < M; ++m) {
        float val = sub_group_reduce_add(acc[m]);
        if (lane == 0) {
            if (v < V) {
                if (softcap > 0.0f) val = softcap * tanh(val / softcap);
                if (logits_out != 0) logits_out[(long)m * V + v] = val;
                sg_val[m][sg] = val;
            } else {
                sg_val[m][sg] = -1e30f;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0 && lane < M) {
        int m = lane;
        float best_v = sg_val[m][0];
        int   best_i = wgid * 8;
        for (int k = 1; k < 8; ++k) {
            float cv = sg_val[m][k];
            int   ci = wgid * 8 + k;
            if (cv > best_v || (cv == best_v && ci < best_i)) {
                best_v = cv;
                best_i = ci;
            }
        }
        wg_max_val[(long)m * num_wg + wgid] = best_v;
        wg_max_idx[(long)m * num_wg + wgid] = best_i;
    }
}

// 12. Argmax Stage 2
__attribute__((intel_reqd_sub_group_size(16)))
kernel void argmax_reduce_stage2(
    global const float* restrict wg_max_val,
    global const int* restrict wg_max_idx,
    global int* restrict out_tok,
    const int num_wg
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    local float s_val[256];
    local int   s_idx[256];

    global const float* vp = wg_max_val + (long)m * num_wg;
    global const int*   ip = wg_max_idx + (long)m * num_wg;

    float bv = -1e30f;
    int   bi = 0;
    for (int i = lid; i < num_wg; i += 256) {
        float v = vp[i];
        int idx = ip[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    s_val[lid] = bv;
    s_idx[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            if (s_val[lid + stride] > s_val[lid] || (s_val[lid + stride] == s_val[lid] && s_idx[lid + stride] < s_idx[lid])) {
                s_val[lid] = s_val[lid + stride];
                s_idx[lid] = s_idx[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) out_tok[m] = s_idx[0];
}


// ============================================================================
// Phase-1B (ADR-003): Single-Tensor Shared-u KV Kernels for Gemma-4 Full Layers
//   Store u = raw_k * inv_rms ONCE (V == u; K = rope_t(u * k_norm_w) on-the-fly!).
//   - bf16-shared: 2.00x less KV VRAM & BW (rounding-only, no sub-BF16 quant!).
//   - int8-shared: 3.97x less KV VRAM & BW (1.26 GiB at 262K for all 5 full layers!).
// ============================================================================

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_qkv_norm_rope_store_shared_u_bf16(
    global const ushort* restrict qkv,
    global const ushort* restrict q_norm_w,
    global const int* restrict positions,
    global ushort* restrict q_out,
    global ushort* restrict u_cache,
    const int Hq,
    const int Hkv,
    const int D,
    const int rope_angles,
    global const float* restrict inv_freq,
    const float eps
) {
    int blk = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int sg  = lid >> 4;
    int lane = lid & 15;
    int pos = positions[m];
    int half_d = D >> 1;
    long qkv_stride = (long)(Hq + Hkv) * D;

    local float buf[512];
    local float sg_sums[16];

    if (blk < Hq) {
        int hq = blk;
        global const ushort* src = qkv + (long)m * qkv_stride + (long)hq * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_rms = sg_sums[0];
        for (int i = lid; i < D; i += 256) {
            buf[i] = buf[i] * inv_rms * bf16_to_f32(q_norm_w[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        global ushort* dst = q_out + ((long)m * Hq + hq) * D;
        for (int i = lid; i < half_d; i += 256) {
            float x0 = buf[i];
            float x1 = buf[i + half_d];
            if (i < rope_angles) {
                float ang = (float)pos * inv_freq[i];
                float c = cos(ang);
                float s = sin(ang);
                dst[i]          = f32_to_bf16(x0 * c - x1 * s);
                dst[i + half_d] = f32_to_bf16(x1 * c + x0 * s);
            } else {
                dst[i]          = f32_to_bf16(x0);
                dst[i + half_d] = f32_to_bf16(x1);
            }
        }
    } else {
        int hk = blk - Hq;
        global const ushort* k_src = qkv + (long)m * qkv_stride + (long)(Hq + hk) * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(k_src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_inv_rms = sg_sums[0];
        global ushort* u_dst = u_cache + ((long)pos * Hkv + hk) * D;
        for (int i = lid; i < D; i += 256) {
            u_dst[i] = f32_to_bf16(buf[i] * k_inv_rms);
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_qkv_norm_rope_store_shared_u_int8(
    global const ushort* restrict qkv,
    global const ushort* restrict q_norm_w,
    global const int* restrict positions,
    global ushort* restrict q_out,
    global char* restrict u_cache_i8,
    global float* restrict u_scales,
    const int Hq,
    const int Hkv,
    const int D,
    const int rope_angles,
    global const float* restrict inv_freq,
    const float eps
) {
    int blk = (int)get_group_id(0);
    int m   = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int sg  = lid >> 4;
    int lane = lid & 15;
    int pos = positions[m];
    int half_d = D >> 1;
    long qkv_stride = (long)(Hq + Hkv) * D;

    local float buf[512];
    local float sg_sums[16];

    if (blk < Hq) {
        int hq = blk;
        global const ushort* src = qkv + (long)m * qkv_stride + (long)hq * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_rms = sg_sums[0];
        for (int i = lid; i < D; i += 256) {
            buf[i] = buf[i] * inv_rms * bf16_to_f32(q_norm_w[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        global ushort* dst = q_out + ((long)m * Hq + hq) * D;
        for (int i = lid; i < half_d; i += 256) {
            float x0 = buf[i];
            float x1 = buf[i + half_d];
            if (i < rope_angles) {
                float ang = (float)pos * inv_freq[i];
                float c = cos(ang);
                float s = sin(ang);
                dst[i]          = f32_to_bf16(x0 * c - x1 * s);
                dst[i + half_d] = f32_to_bf16(x1 * c + x0 * s);
            } else {
                dst[i]          = f32_to_bf16(x0);
                dst[i + half_d] = f32_to_bf16(x1);
            }
        }
    } else {
        int hk = blk - Hq;
        global const ushort* k_src = qkv + (long)m * qkv_stride + (long)(Hq + hk) * D;
        float sum_sq = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float v = bf16_to_f32(k_src[i]);
            buf[i] = v;
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_inv_rms = sg_sums[0];
        float amax = 0.0f;
        for (int i = lid; i < D; i += 256) {
            float u = buf[i] * k_inv_rms;
            buf[i] = u;
            amax = fmax(amax, fabs(u));
        }
        amax = sub_group_reduce_max(amax);
        if (lane == 0) sg_sums[sg] = amax;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float mx = sub_group_reduce_max(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = (mx > 1e-8f) ? mx : 1e-8f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float max_v = sg_sums[0];
        float scale = max_v / 127.0f;
        float inv_s = 127.0f / max_v;
        if (lid == 0) u_scales[(long)pos * Hkv + hk] = scale;
        global char* u_dst = u_cache_i8 + ((long)pos * Hkv + hk) * D;
        for (int i = lid; i < D; i += 256) {
            int qv_i = (int)rint(buf[i] * inv_s);
            if (qv_i > 127) qv_i = 127;
            if (qv_i < -127) qv_i = -127;
            u_dst[i] = (char)qv_i;
        }
    }
}

inline float8 unpack_bf16_8(uint4 pk) {
    return (float8)(
        as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
        as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
        as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
        as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
    );
}
inline float8 unpack_int8_8(uint2 pk) {
    char8 c = as_char8(pk);
    return convert_float8(c);
}
#define UNPACK_BF16_8(pk) unpack_bf16_8(pk)
#define UNPACK_INT8_8(pk) unpack_int8_8(pk)

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_bf16_shared_u_d512(
    global const ushort* restrict q_in,
    global const ushort* restrict u_cache,
    global const ushort* restrict k_norm_w,
    global const float* restrict inv_freq,
    global const int* restrict positions,
    global float* restrict mid_o,
    global float* restrict mid_ml,
    global ushort* restrict out_direct,
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale
) {
    const int split_id = (int)get_group_id(0);
    const int hk       = (int)get_group_id(1);
    const int m        = (int)get_group_id(2);
    const int lid      = (int)get_local_id(0);
    const int sg       = lid >> 4;
    const int lane     = lid & 15;
    const int gqa      = Hq / Hkv;
    const int hq       = hk * gqa + sg;
    const int pos      = positions[m];
    int row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (split_id >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long ml_off = (((long)m * Hq + hq) * num_splits + split_id) * 2;
            mid_ml[ml_off]     = -1e30f;
            mid_ml[ml_off + 1] = 0.0f;
        }
        return;
    }
    const int seq_len  = pos + 1;
    const int chunk    = (seq_len + row_splits - 1) / row_splits;
    const int t0       = split_id * chunk;
    const int t1       = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;

    float8 qv[4];
    float8 ov[4];
    float8 w0 = (float8)(1.0f);
    float8 w2 = (float8)(1.0f);
    float8 inv_f = (float8)(0.0f);

    global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * 512);
    global const uint4* w4 = (global const uint4*)(k_norm_w);
    _Pragma("unroll")
    for (int v = 0; v < 4; ++v) {
        qv[v] = UNPACK_BF16_8(q4[v * 16 + lane]) * scale;
        ov[v] = (float8)(0.0f);
    }
    qv[1] *= UNPACK_BF16_8(w4[1 * 16 + lane]);
    qv[3] *= UNPACK_BF16_8(w4[3 * 16 + lane]);
    if (lane >= 8) {
        qv[0] *= UNPACK_BF16_8(w4[0 * 16 + lane]);
        qv[2] *= UNPACK_BF16_8(w4[2 * 16 + lane]);
    } else {
        w0 = UNPACK_BF16_8(w4[0 * 16 + lane]);
        w2 = UNPACK_BF16_8(w4[2 * 16 + lane]);
        global const float8* if8 = (global const float8*)inv_freq;
        inv_f = if8[lane];
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    float8 dc = (float8)(1.0f), ds = (float8)(0.0f);
    float8 rc = (float8)(1.0f), rs = (float8)(0.0f);
    if (lane < 8) {
        dc = cos(inv_f);
        ds = sin(inv_f);
        float8 ang0 = (float)t0 * inv_f;
        rc = cos(ang0);
        rs = sin(ang0);
    }

    for (int t = t0; t < t1; ++t) {
        if (lane < 8 && ((t - t0) & 255) == 0 && t > t0) {
            float8 ang = (float)t * inv_f;
            rc = cos(ang);
            rs = sin(ang);
        }
        global const uint4* u4 = (global const uint4*)(u_cache + ((long)t * Hkv + hk) * 512);
        float8 uv0 = UNPACK_BF16_8(u4[0 * 16 + lane]);
        float8 uv1 = UNPACK_BF16_8(u4[1 * 16 + lane]);
        float8 uv2 = UNPACK_BF16_8(u4[2 * 16 + lane]);
        float8 uv3 = UNPACK_BF16_8(u4[3 * 16 + lane]);

        float8 dacc = fma(qv[1], uv1, qv[3] * uv3);
        if (lane < 8) {
            float8 x0 = uv0 * w0;
            float8 x1 = uv2 * w2;
            float8 k0 = fma(-x1, rs, x0 * rc);
            float8 k1 = fma( x0, rs, x1 * rc);
            dacc = fma(qv[0], k0, fma(qv[2], k1, dacc));
            float8 rc_n = fma(-rs, ds, rc * dc);
            float8 rs_n = fma( rc, ds, rs * dc);
            rc = rc_n; rs = rs_n;
        } else {
            dacc = fma(qv[0], uv0, fma(qv[2], uv2, dacc));
        }

        float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3) + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);
        float score = sub_group_reduce_add(psum);

        float m_new = (score > m_max) ? score : m_max;
        float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;
        float p     = native_exp2((score - m_new) * LOG2E);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        float8 pv = (float8)(p);
        ov[0] = fma(pv, uv0, ov[0] * alpha);
        ov[1] = fma(pv, uv1, ov[1] * alpha);
        ov[2] = fma(pv, uv2, ov[2] * alpha);
        ov[3] = fma(pv, uv3, ov[3] * alpha);
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 opk;
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            o4[v * 16 + lane] = opk;
        }
    } else {
        long mo_off = (((long)m * Hq + hq) * num_splits + split_id) * 512;
        global float8* mo8 = (global float8*)(mid_o + mo_off);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) mo8[v * 16 + lane] = ov[v];
        if (lane == 0) {
            long ml_off = (((long)m * Hq + hq) * num_splits + split_id) * 2;
            mid_ml[ml_off]     = m_max;
            mid_ml[ml_off + 1] = l_sum;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_int8_shared_u_d512(
    global const ushort* restrict q_in,
    global const char* restrict u_cache_i8,
    global const float* restrict u_scales,
    global const ushort* restrict k_norm_w,
    global const float* restrict inv_freq,
    global const int* restrict positions,
    global float* restrict mid_o,
    global float* restrict mid_ml,
    global ushort* restrict out_direct,
    const int Hq,
    const int Hkv,
    const int num_splits,
    const float scale
) {
    const int split_id = (int)get_group_id(0);
    const int hk       = (int)get_group_id(1);
    const int m        = (int)get_group_id(2);
    const int lid      = (int)get_local_id(0);
    const int sg       = lid >> 4;
    const int lane     = lid & 15;
    const int gqa      = Hq / Hkv;
    const int hq       = hk * gqa + sg;
    const int pos      = positions[m];
    int row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (split_id >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long ml_off = (((long)m * Hq + hq) * num_splits + split_id) * 2;
            mid_ml[ml_off]     = -1e30f;
            mid_ml[ml_off + 1] = 0.0f;
        }
        return;
    }
    const int seq_len  = pos + 1;
    const int chunk    = (seq_len + row_splits - 1) / row_splits;
    const int t0       = split_id * chunk;
    const int t1       = (t0 + chunk < seq_len) ? (t0 + chunk) : seq_len;

    float8 qv[4];
    float8 ov[4];
    float8 w0 = (float8)(1.0f);
    float8 w2 = (float8)(1.0f);
    float8 inv_f = (float8)(0.0f);

    global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * 512);
    global const uint4* w4 = (global const uint4*)(k_norm_w);
    _Pragma("unroll")
    for (int v = 0; v < 4; ++v) {
        qv[v] = UNPACK_BF16_8(q4[v * 16 + lane]) * scale;
        ov[v] = (float8)(0.0f);
    }
    qv[1] *= UNPACK_BF16_8(w4[1 * 16 + lane]);
    qv[3] *= UNPACK_BF16_8(w4[3 * 16 + lane]);
    if (lane >= 8) {
        qv[0] *= UNPACK_BF16_8(w4[0 * 16 + lane]);
        qv[2] *= UNPACK_BF16_8(w4[2 * 16 + lane]);
    } else {
        w0 = UNPACK_BF16_8(w4[0 * 16 + lane]);
        w2 = UNPACK_BF16_8(w4[2 * 16 + lane]);
        global const float8* if8 = (global const float8*)inv_freq;
        inv_f = if8[lane];
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    float8 dc = (float8)(1.0f), ds = (float8)(0.0f);
    float8 rc = (float8)(1.0f), rs = (float8)(0.0f);
    if (lane < 8) {
        dc = cos(inv_f);
        ds = sin(inv_f);
        float8 ang0 = (float)t0 * inv_f;
        rc = cos(ang0);
        rs = sin(ang0);
    }

    for (int t = t0; t < t1; ++t) {
        if (lane < 8 && ((t - t0) & 255) == 0 && t > t0) {
            float8 ang = (float)t * inv_f;
            rc = cos(ang);
            rs = sin(ang);
        }
        float us = u_scales[(long)t * Hkv + hk];
        global const uint2* u2 = (global const uint2*)(u_cache_i8 + ((long)t * Hkv + hk) * 512);
        float8 uv0 = UNPACK_INT8_8(u2[0 * 16 + lane]);
        float8 uv1 = UNPACK_INT8_8(u2[1 * 16 + lane]);
        float8 uv2 = UNPACK_INT8_8(u2[2 * 16 + lane]);
        float8 uv3 = UNPACK_INT8_8(u2[3 * 16 + lane]);

        float8 dacc = fma(qv[1], uv1, qv[3] * uv3);
        if (lane < 8) {
            float8 x0 = uv0 * w0;
            float8 x1 = uv2 * w2;
            float8 k0 = fma(-x1, rs, x0 * rc);
            float8 k1 = fma( x0, rs, x1 * rc);
            dacc = fma(qv[0], k0, fma(qv[2], k1, dacc));
            float8 rc_n = fma(-rs, ds, rc * dc);
            float8 rs_n = fma( rc, ds, rs * dc);
            rc = rc_n; rs = rs_n;
        } else {
            dacc = fma(qv[0], uv0, fma(qv[2], uv2, dacc));
        }

        float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3) + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);
        float score = sub_group_reduce_add(psum) * us;

        float m_new = (score > m_max) ? score : m_max;
        float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;
        float p     = native_exp2((score - m_new) * LOG2E);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        float8 pv = (float8)(p * us);
        ov[0] = fma(pv, uv0, ov[0] * alpha);
        ov[1] = fma(pv, uv1, ov[1] * alpha);
        ov[2] = fma(pv, uv2, ov[2] * alpha);
        ov[3] = fma(pv, uv3, ov[3] * alpha);
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 opk;
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            o4[v * 16 + lane] = opk;
        }
    } else {
        long mo_off = (((long)m * Hq + hq) * num_splits + split_id) * 512;
        global float8* mo8 = (global float8*)(mid_o + mo_off);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) mo8[v * 16 + lane] = ov[v];
        if (lane == 0) {
            long ml_off = (((long)m * Hq + hq) * num_splits + split_id) * 2;
            mid_ml[ml_off]     = m_max;
            mid_ml[ml_off + 1] = l_sum;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_prefill_gqa_bf16_shared_u_d512(
    global const ushort* restrict q_in,
    global const ushort* restrict u_cache,
    global const ushort* restrict k_norm_w,
    global const float* restrict inv_freq,
    global const int* restrict positions,
    global ushort* restrict out_direct,
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    const int wg_q = (int)get_group_id(0);
    const int hq   = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int m    = wg_q * 8 + sg;
    const int hk   = hq / (Hq / Hkv);

    const int m_first = wg_q * 8;
    const int m_last  = (m_first + 7 < M) ? (m_first + 7) : (M - 1);
    const int k_end   = positions[m_last] + 1;
    const int pos_m   = (m < M) ? positions[m] : -1;

    local uint4 u_tile[8][64];

    float8 qv[4];
    float8 ov[4];
    float8 w0 = (float8)(1.0f);
    float8 w2 = (float8)(1.0f);
    float8 inv_f = (float8)(0.0f);

    global const uint4* w4 = (global const uint4*)(k_norm_w);
    if (m < M) {
        global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            qv[v] = UNPACK_BF16_8(q4[v * 16 + lane]) * scale;
            ov[v] = (float8)(0.0f);
        }
        qv[1] *= UNPACK_BF16_8(w4[1 * 16 + lane]);
        qv[3] *= UNPACK_BF16_8(w4[3 * 16 + lane]);
        if (lane >= 8) {
            qv[0] *= UNPACK_BF16_8(w4[0 * 16 + lane]);
            qv[2] *= UNPACK_BF16_8(w4[2 * 16 + lane]);
        } else {
            w0 = UNPACK_BF16_8(w4[0 * 16 + lane]);
            w2 = UNPACK_BF16_8(w4[2 * 16 + lane]);
            global const float8* if8 = (global const float8*)inv_freq;
            inv_f = if8[lane];
        }
    } else {
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) { qv[v] = (float8)(0.0f); ov[v] = (float8)(0.0f); }
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    float8 dc = (float8)(1.0f), ds = (float8)(0.0f);
    float8 rc = (float8)(1.0f), rs = (float8)(0.0f);
    if (lane < 8) { dc = cos(inv_f); ds = sin(inv_f); }
    for (int t_base = 0; t_base < k_end; t_base += 8) {
        if (lane < 8 && (t_base & 255) == 0 && t_base > 0) {
            float8 ang = (float)t_base * inv_f;
            rc = cos(ang); rs = sin(ang);
        }
        int t_load = t_base + sg;
        if (t_load < k_end) {
            global const uint4* u4 = (global const uint4*)(u_cache + ((long)t_load * Hkv + hk) * 512);
            _Pragma("unroll")
            for (int v = 0; v < 4; ++v) u_tile[sg][v * 16 + lane] = u4[v * 16 + lane];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m < M) {
            int j_lim = (k_end - t_base < 8) ? (k_end - t_base) : 8;
            for (int j = 0; j < j_lim; ++j) {
                int t = t_base + j;
                if (t > pos_m) break;

                float8 uv0 = UNPACK_BF16_8(u_tile[j][0 * 16 + lane]);
                float8 uv1 = UNPACK_BF16_8(u_tile[j][1 * 16 + lane]);
                float8 uv2 = UNPACK_BF16_8(u_tile[j][2 * 16 + lane]);
                float8 uv3 = UNPACK_BF16_8(u_tile[j][3 * 16 + lane]);

                float8 dacc = fma(qv[1], uv1, qv[3] * uv3);
                if (lane < 8) {
                    float8 x0 = uv0 * w0;
                    float8 x1 = uv2 * w2;
                    float8 k0 = fma(-x1, rs, x0 * rc);
                    float8 k1 = fma( x0, rs, x1 * rc);
                    dacc = fma(qv[0], k0, fma(qv[2], k1, dacc));
                    float8 rc_n = fma(-rs, ds, rc * dc);
                    float8 rs_n = fma( rc, ds, rs * dc);
                    rc = rc_n; rs = rs_n;
                } else {
                    dacc = fma(qv[0], uv0, fma(qv[2], uv2, dacc));
                }

                float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3) + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);
                float score = sub_group_reduce_add(psum);

                float m_new = (score > m_max) ? score : m_max;
                float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;
                float p     = native_exp2((score - m_new) * LOG2E);
                l_sum = l_sum * alpha + p;
                m_max = m_new;

                float8 pv = (float8)(p);
                ov[0] = fma(pv, uv0, ov[0] * alpha);
                ov[1] = fma(pv, uv1, ov[1] * alpha);
                ov[2] = fma(pv, uv2, ov[2] * alpha);
                ov[3] = fma(pv, uv3, ov[3] * alpha);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (m < M) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 opk;
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            o4[v * 16 + lane] = opk;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_prefill_gqa_int8_shared_u_d512(
    global const ushort* restrict q_in,
    global const char* restrict u_cache_i8,
    global const float* restrict u_scales,
    global const ushort* restrict k_norm_w,
    global const float* restrict inv_freq,
    global const int* restrict positions,
    global ushort* restrict out_direct,
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    const int wg_q = (int)get_group_id(0);
    const int hq   = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int m    = wg_q * 8 + sg;
    const int hk   = hq / (Hq / Hkv);

    const int m_first = wg_q * 8;
    const int m_last  = (m_first + 7 < M) ? (m_first + 7) : (M - 1);
    const int k_end   = positions[m_last] + 1;
    const int pos_m   = (m < M) ? positions[m] : -1;

    local uint2 u_tile[8][64];
    local float s_tile[8];

    float8 qv[4];
    float8 ov[4];
    float8 w0 = (float8)(1.0f);
    float8 w2 = (float8)(1.0f);
    float8 inv_f = (float8)(0.0f);

    global const uint4* w4 = (global const uint4*)(k_norm_w);
    if (m < M) {
        global const uint4* q4 = (global const uint4*)(q_in + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            qv[v] = UNPACK_BF16_8(q4[v * 16 + lane]) * scale;
            ov[v] = (float8)(0.0f);
        }
        qv[1] *= UNPACK_BF16_8(w4[1 * 16 + lane]);
        qv[3] *= UNPACK_BF16_8(w4[3 * 16 + lane]);
        if (lane >= 8) {
            qv[0] *= UNPACK_BF16_8(w4[0 * 16 + lane]);
            qv[2] *= UNPACK_BF16_8(w4[2 * 16 + lane]);
        } else {
            w0 = UNPACK_BF16_8(w4[0 * 16 + lane]);
            w2 = UNPACK_BF16_8(w4[2 * 16 + lane]);
            global const float8* if8 = (global const float8*)inv_freq;
            inv_f = if8[lane];
        }
    } else {
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) { qv[v] = (float8)(0.0f); ov[v] = (float8)(0.0f); }
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    float8 dc = (float8)(1.0f), ds = (float8)(0.0f);
    float8 rc = (float8)(1.0f), rs = (float8)(0.0f);
    if (lane < 8) { dc = cos(inv_f); ds = sin(inv_f); }
    for (int t_base = 0; t_base < k_end; t_base += 8) {
        if (lane < 8 && (t_base & 255) == 0 && t_base > 0) {
            float8 ang = (float)t_base * inv_f;
            rc = cos(ang); rs = sin(ang);
        }
        int t_load = t_base + sg;
        if (t_load < k_end) {
            if (lane == 0) s_tile[sg] = u_scales[(long)t_load * Hkv + hk];
            global const uint2* u2 = (global const uint2*)(u_cache_i8 + ((long)t_load * Hkv + hk) * 512);
            _Pragma("unroll")
            for (int v = 0; v < 4; ++v) u_tile[sg][v * 16 + lane] = u2[v * 16 + lane];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m < M) {
            int j_lim = (k_end - t_base < 8) ? (k_end - t_base) : 8;
            for (int j = 0; j < j_lim; ++j) {
                int t = t_base + j;
                if (t > pos_m) break;

                float us = s_tile[j];
                float8 uv0 = UNPACK_INT8_8(u_tile[j][0 * 16 + lane]);
                float8 uv1 = UNPACK_INT8_8(u_tile[j][1 * 16 + lane]);
                float8 uv2 = UNPACK_INT8_8(u_tile[j][2 * 16 + lane]);
                float8 uv3 = UNPACK_INT8_8(u_tile[j][3 * 16 + lane]);

                float8 dacc = fma(qv[1], uv1, qv[3] * uv3);
                if (lane < 8) {
                    float8 x0 = uv0 * w0;
                    float8 x1 = uv2 * w2;
                    float8 k0 = fma(-x1, rs, x0 * rc);
                    float8 k1 = fma( x0, rs, x1 * rc);
                    dacc = fma(qv[0], k0, fma(qv[2], k1, dacc));
                    float8 rc_n = fma(-rs, ds, rc * dc);
                    float8 rs_n = fma( rc, ds, rs * dc);
                    rc = rc_n; rs = rs_n;
                } else {
                    dacc = fma(qv[0], uv0, fma(qv[2], uv2, dacc));
                }

                float psum = (dacc.s0 + dacc.s1) + (dacc.s2 + dacc.s3) + (dacc.s4 + dacc.s5) + (dacc.s6 + dacc.s7);
                float score = sub_group_reduce_add(psum) * us;

                float m_new = (score > m_max) ? score : m_max;
                float alpha = (m_max > -1e29f) ? native_exp2((m_max - m_new) * LOG2E) : 0.0f;
                float p     = native_exp2((score - m_new) * LOG2E);
                l_sum = l_sum * alpha + p;
                m_max = m_new;

                float8 pv = (float8)(p * us);
                ov[0] = fma(pv, uv0, ov[0] * alpha);
                ov[1] = fma(pv, uv1, ov[1] * alpha);
                ov[2] = fma(pv, uv2, ov[2] * alpha);
                ov[3] = fma(pv, uv3, ov[3] * alpha);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (m < M) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* o4 = (global uint4*)(out_direct + ((long)m * Hq + hq) * 512);
        _Pragma("unroll")
        for (int v = 0; v < 4; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 opk;
            opk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
            opk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
            opk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
            opk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
            o4[v * 16 + lane] = opk;
        }
    }
}


// ============================================================================
// 13. Generic Llama / Qwen2 / Qwen3 / Nanbeige Dense Kernels (D=128 & D=256)
// ============================================================================
DEFINE_ATTN_GQA_BF16(attn_gqa_bf16_d128, 1)
DEFINE_ATTN_PREFILL_GQA_BF16(attn_prefill_gqa_bf16_d128, 1)

// Fused QKV split + optional Q/K RMSNorm (Qwen3) + NeoX half-rotation RoPE + KV Store (BF16)
// Grid: (Hq + Hkv, M, 1), Local: (D/2, 1, 1) [64 for D=128, 128 for D=256]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void llama_qkv_rope_store_bf16(
    global const ushort* restrict qkv_in,   // [M, (Hq + 2*Hkv)*D]
    global const int*    restrict positions,// [M]
    global const float*  restrict inv_freq, // [D/2] (precomputed in FP64 on host)
    global const ushort* restrict q_norm_w, // [D] or dummy when has_qk_norm==0
    global const ushort* restrict k_norm_w, // [D] or dummy when has_qk_norm==0
    global ushort*       restrict q_out,    // [M, Hq, D]
    global ushort*       restrict k_cache,  // [max_seq, Hkv, D]
    global ushort*       restrict v_cache,  // [max_seq, Hkv, D]
    const int Hq,
    const int Hkv,
    const int D,
    const int has_qk_norm,
    const float eps
) {
    int h    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0 .. half-1
    local float sg_sq[8];
    int half_d = D >> 1;
    int pos  = positions[m];
    long qkv_stride = (long)(Hq + 2 * Hkv) * D;
    global const ushort* row = qkv_in + (long)m * qkv_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * D)
                                    : (row + (long)(Hq + hk) * D);

    float x0 = bf16_to_f32(src[lid]);
    float x1 = bf16_to_f32(src[lid + half_d]);

    if (has_qk_norm) {
        int sg = lid >> 4;
        int lane = lid & 15;
        int n_sg = half_d >> 4;
        float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
        if (lane == 0) sg_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = (lane < n_sg) ? sg_sq[lane] : 0.0f;
            t = sub_group_reduce_add(t);
            if (lane == 0) sg_sq[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_r = sg_sq[0];
        global const ushort* nw = is_q ? q_norm_w : k_norm_w;
        x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * bf16_to_f32(nw[lid])));
        x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * bf16_to_f32(nw[lid + half_d])));
    }

    float angle = (float)pos * inv_freq[lid];
    float cs = cos(angle);
    float sn = sin(angle);
    float y0 = fma(x0, cs, -x1 * sn);
    float y1 = fma(x1, cs,  x0 * sn);

    if (is_q) {
        global ushort* dst = q_out + ((long)m * Hq + h) * D;
        dst[lid]        = f32_to_bf16(y0);
        dst[lid + half_d] = f32_to_bf16(y1);
    } else {
        long kv_off = ((long)pos * Hkv + hk) * D;
        k_cache[kv_off + lid]        = f32_to_bf16(y0);
        k_cache[kv_off + lid + half_d] = f32_to_bf16(y1);
        global const ushort* vsrc = row + (long)(Hq + Hkv + hk) * D;
        v_cache[kv_off + lid]        = vsrc[lid];
        v_cache[kv_off + lid + half_d] = vsrc[lid + half_d];
    }
}


// Fused QKV split + optional Q/K RMSNorm + NeoX half-rotation RoPE + KV Store (per-token/per-head INT8).
// INT8 rows carry one FP32 scale per (token, KV head); a zero row stores scale 0 and all-zero codes.
// Grid: (Hq + Hkv, M, 1), Local: (D/2, 1, 1) [64 for D=128]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void llama_qkv_rope_store_i8(
    global const ushort* restrict qkv_in,   // [M, (Hq + 2*Hkv)*D]
    global const int*    restrict positions,// [M]
    global const float*  restrict inv_freq, // [D/2] (precomputed in FP64 on host)
    global const ushort* restrict q_norm_w, // [D] or dummy when has_qk_norm==0
    global const ushort* restrict k_norm_w, // [D] or dummy when has_qk_norm==0
    global ushort*       restrict q_out,    // [M, Hq, D]
    global char*         restrict k_cache,  // [max_seq, Hkv, D] INT8
    global char*         restrict v_cache,  // [max_seq, Hkv, D] INT8
    global float*        restrict k_scale,  // [max_seq, Hkv] FP32
    global float*        restrict v_scale,  // [max_seq, Hkv] FP32
    const int Hq,
    const int Hkv,
    const int D,
    const int has_qk_norm,
    const float eps
) {
    int h    = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0 .. half-1
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[8];
    local float sg_kmax[8];
    local float sg_vmax[8];
    int half_d = D >> 1;
    int pos  = positions[m];
    long qkv_stride = (long)(Hq + 2 * Hkv) * D;
    global const ushort* row = qkv_in + (long)m * qkv_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * D)
                                    : (row + (long)(Hq + hk) * D);

    float x0 = bf16_to_f32(src[lid]);
    float x1 = bf16_to_f32(src[lid + half_d]);

    if (has_qk_norm) {
        int n_sg = half_d >> 4;
        float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
        if (lane == 0) sg_sq[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = (lane < n_sg) ? sg_sq[lane] : 0.0f;
            t = sub_group_reduce_add(t);
            if (lane == 0) sg_sq[0] = rsqrt(t / (float)D + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_r = sg_sq[0];
        global const ushort* nw = is_q ? q_norm_w : k_norm_w;
        x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * bf16_to_f32(nw[lid])));
        x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * bf16_to_f32(nw[lid + half_d])));
    }

    float angle = (float)pos * inv_freq[lid];
    float cs = cos(angle);
    float sn = sin(angle);
    float y0 = fma(x0, cs, -x1 * sn);
    float y1 = fma(x1, cs,  x0 * sn);

    if (is_q) {
        global ushort* dst = q_out + ((long)m * Hq + h) * D;
        dst[lid]          = f32_to_bf16(y0);
        dst[lid + half_d] = f32_to_bf16(y1);
    } else {
        long kv_off = ((long)pos * Hkv + hk) * D;
        global const ushort* vsrc = row + (long)(Hq + Hkv + hk) * D;
        float v0 = bf16_to_f32(vsrc[lid]);
        float v1 = bf16_to_f32(vsrc[lid + half_d]);

        float kmax = sub_group_reduce_max(fmax(fabs(y0), fabs(y1)));
        float vmax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        if (lane == 0) {
            sg_kmax[sg] = kmax;
            sg_vmax[sg] = vmax;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            int n_sg = half_d >> 4;
            float kt = (lane < n_sg) ? sg_kmax[lane] : 0.0f;
            float vt = (lane < n_sg) ? sg_vmax[lane] : 0.0f;
            kt = sub_group_reduce_max(kt);
            vt = sub_group_reduce_max(vt);
            if (lane == 0) {
                sg_kmax[0] = kt;
                sg_vmax[0] = vt;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float k_amax = sg_kmax[0];
        float v_amax = sg_vmax[0];
        float ks = k_amax / 127.0f;
        float ki = (k_amax > 0.0f) ? (127.0f / k_amax) : 0.0f;
        float vs = v_amax / 127.0f;
        float vi = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (lid == 0) {
            k_scale[(long)pos * Hkv + hk] = ks;
            v_scale[(long)pos * Hkv + hk] = vs;
        }
        k_cache[kv_off + lid]          = (char)clamp(rint(y0 * ki), -127.0f, 127.0f);
        k_cache[kv_off + lid + half_d] = (char)clamp(rint(y1 * ki), -127.0f, 127.0f);
        v_cache[kv_off + lid]          = (char)clamp(rint(v0 * vi), -127.0f, 127.0f);
        v_cache[kv_off + lid + half_d] = (char)clamp(rint(v1 * vi), -127.0f, 127.0f);
    }
}

// Decode GQA attention over INT8 K/V rows (D=128), with the same row-split ladder, sentinel writes,
// online-softmax partial layout, and attn_gqa_bf16_stage2 contract as attn_gqa_bf16_d128.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_gqa_i8_d128(
    global const ushort* restrict q_in,
    global const char*   restrict k_cache,
    global const char*   restrict v_cache,
    global const float*  restrict k_scale,
    global const float*  restrict v_scale,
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
        row_splits = (pos < 128) ? 1 : ((pos < 1024) ? 16 : ((pos < 4096) ? 32 :
                     ((pos < 16384) ? 64 : 128)));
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

    float8 qv;
    float8 ov = (float8)(0.0f);
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);
    {
        uint4 pk = qptr[lane];
        qv = (float8)(
            as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
            as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
            as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
            as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
        ) * scale;
    }

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    int t = s0;
    for (; t + 1 < s1; t += 2) {
        int slot0 = (ring_cap > 0) ? (t % ring_cap) : t;
        int slot1 = (ring_cap > 0) ? ((t + 1) % ring_cap) : (t + 1);
        long kv_off0 = ((long)slot0 * Hkv + hkv) * D;
        long kv_off1 = ((long)slot1 * Hkv + hkv) * D;
        const uint2 ku0 = vload2((size_t)lane, (global const uint*)(k_cache + kv_off0));
        const uint2 vu0 = vload2((size_t)lane, (global const uint*)(v_cache + kv_off0));
        const uint2 ku1 = vload2((size_t)lane, (global const uint*)(k_cache + kv_off1));
        const uint2 vu1 = vload2((size_t)lane, (global const uint*)(v_cache + kv_off1));
        const float ks0 = k_scale[(long)slot0 * Hkv + hkv];
        const float vs0 = v_scale[(long)slot0 * Hkv + hkv];
        const float ks1 = k_scale[(long)slot1 * Hkv + hkv];
        const float vs1 = v_scale[(long)slot1 * Hkv + hkv];
        {
            const float8 kf = convert_float8(as_char8(ku0));
            const float8 dp = qv * kf;
            float sc = sub_group_reduce_add((dp.s0 + dp.s1) + (dp.s2 + dp.s3) + (dp.s4 + dp.s5) + (dp.s6 + dp.s7)) * ks0;
            float new_m = fmax(m_max, sc);
            float alpha = native_exp2((m_max - new_m) * LOG2E);
            float beta  = native_exp2((sc - new_m) * LOG2E);
            ov = fma(convert_float8(as_char8(vu0)), (float8)(beta * vs0), ov * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_m;
        }
        {
            const float8 kf = convert_float8(as_char8(ku1));
            const float8 dp = qv * kf;
            float sc = sub_group_reduce_add((dp.s0 + dp.s1) + (dp.s2 + dp.s3) + (dp.s4 + dp.s5) + (dp.s6 + dp.s7)) * ks1;
            float new_m = fmax(m_max, sc);
            float alpha = native_exp2((m_max - new_m) * LOG2E);
            float beta  = native_exp2((sc - new_m) * LOG2E);
            ov = fma(convert_float8(as_char8(vu1)), (float8)(beta * vs1), ov * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_m;
        }
    }
    for (; t < s1; ++t) {
        int slot = (ring_cap > 0) ? (t % ring_cap) : t;
        long kv_off = ((long)slot * Hkv + hkv) * D;
        const uint2 ku = vload2((size_t)lane, (global const uint*)(k_cache + kv_off));
        const uint2 vu = vload2((size_t)lane, (global const uint*)(v_cache + kv_off));
        const char8 kc = as_char8(ku);
        const char8 vc = as_char8(vu);
        const float ks = k_scale[(long)slot * Hkv + hkv];
        const float vs = v_scale[(long)slot * Hkv + hkv];
        const float8 kf = convert_float8(kc);
        const float8 dp = qv * kf;
        float sc = sub_group_reduce_add((dp.s0 + dp.s1) + (dp.s2 + dp.s3) + (dp.s4 + dp.s5) + (dp.s6 + dp.s7)) * ks;
        float new_m = fmax(m_max, sc);
        float alpha = native_exp2((m_max - new_m) * LOG2E);
        float beta  = native_exp2((sc - new_m) * LOG2E);
        ov = fma(convert_float8(vc), (float8)(beta * vs), ov * alpha);
        l_sum = fma(l_sum, alpha, beta);
        m_max = new_m;
    }

    if (num_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        float8 r = ov * inv_l;
        uint4 pk;
        pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
        pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
        pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
        pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
        dst[lane] = pk;
    } else {
        long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        vstore8(ov, 0, mid_o + base_o + lane * 8);
        if (lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}

// (attn_prefill_gqa_i8_d128 upgraded to Xe2 XMX DPAS below attn_prefill_gqa_xmx_d128)

// SwiGLU activation: out[m, i] = silu(gu[m, i]) * gu[m, I + i]
// Vectorized uint4 (8 BF16 elements/thread, 16B coalesced) when I % 8 == 0; exact scalar tail otherwise.
// Grid: (ceil(I / 2048), M, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void silu_mul_bf16(
    global const ushort* restrict in_gu, // [M, 2*I]
    global ushort*       restrict out,   // [M, I]
    const int I
) {
    const int tid  = (int)get_global_id(0);
    const int row  = (int)get_group_id(1);
    const int base = tid << 3;
    if (base >= I) return;
    global const ushort* r = in_gu + (long)row * (2 * I);
    global ushort*       o = out   + (long)row * I;
    if ((I & 7) == 0) {
        const uint4 gv = ((global const uint4*)r)[tid];
        const uint4 uv = ((global const uint4*)(r + I))[tid];
        ushort ov[8];
        #define SM_PAIR(GW, UW, D0, D1) { \
            const float _g0 = as_float(((GW) & 0xFFFFu) << 16); \
            const float _u0 = as_float(((UW) & 0xFFFFu) << 16); \
            D0 = f32_to_bf16((_g0 / (1.0f + exp(-_g0))) * _u0); \
            const float _g1 = as_float((GW) & 0xFFFF0000u); \
            const float _u1 = as_float((UW) & 0xFFFF0000u); \
            D1 = f32_to_bf16((_g1 / (1.0f + exp(-_g1))) * _u1); \
        }
        SM_PAIR(gv.x, uv.x, ov[0], ov[1]);
        SM_PAIR(gv.y, uv.y, ov[2], ov[3]);
        SM_PAIR(gv.z, uv.z, ov[4], ov[5]);
        SM_PAIR(gv.w, uv.w, ov[6], ov[7]);
        #undef SM_PAIR
        ((global uint4*)o)[tid] = (uint4)(
            (uint)ov[0] | ((uint)ov[1] << 16),
            (uint)ov[2] | ((uint)ov[3] << 16),
            (uint)ov[4] | ((uint)ov[5] << 16),
            (uint)ov[6] | ((uint)ov[7] << 16));
    } else {
        for (int k = 0; k < 8; ++k) {
            const int i = base + k;
            if (i < I) {
                const float g = bf16_to_f32(r[i]);
                const float u = bf16_to_f32(r[I + i]);
                o[i] = f32_to_bf16((g / (1.0f + exp(-g))) * u);
            }
        }
    }
}

// Fused residual add + RMSNorm: hidden[m] += delta[m]; norm_out[m] = rmsnorm(hidden[m], w, eps)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void add_rmsnorm_bf16(
    global ushort*       restrict hidden,   // [M, H] (updated in place)
    global const ushort* restrict delta,    // [M, H]
    global const ushort* restrict w,        // [H]
    global ushort*       restrict norm_out, // [M, H]
    const int H,
    const float eps
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];

    global ushort* hr = hidden + (long)m * H;
    global const ushort* dr = delta + (long)m * H;
    global ushort* orow = norm_out + (long)m * H;

    if ((H & 7) == 0 && H <= 8192) {
        const int n_vec = H >> 3;
        global uint4* hr4 = (global uint4*)hr;
        global const uint4* dr4 = (global const uint4*)dr;
        global const uint4* wr4 = (global const uint4*)w;
        global uint4* or4 = (global uint4*)orow;
        float8 vals[4];
        float sum_sq = 0.0f;
        int it = 0;
        for (int vi = lid; vi < n_vec; vi += 256, ++it) {
            const uint4 hp = hr4[vi];
            const uint4 dp = dr4[vi];
            float8 hv = (float8)(
                as_float((hp.x & 0xFFFFu) << 16), as_float(hp.x & 0xFFFF0000u),
                as_float((hp.y & 0xFFFFu) << 16), as_float(hp.y & 0xFFFF0000u),
                as_float((hp.z & 0xFFFFu) << 16), as_float(hp.z & 0xFFFF0000u),
                as_float((hp.w & 0xFFFFu) << 16), as_float(hp.w & 0xFFFF0000u)
            ) + (float8)(
                as_float((dp.x & 0xFFFFu) << 16), as_float(dp.x & 0xFFFF0000u),
                as_float((dp.y & 0xFFFFu) << 16), as_float(dp.y & 0xFFFF0000u),
                as_float((dp.z & 0xFFFFu) << 16), as_float(dp.z & 0xFFFF0000u),
                as_float((dp.w & 0xFFFFu) << 16), as_float(dp.w & 0xFFFF0000u)
            );
            const ushort8 hq = intel_convert_bfloat168_as_ushort8(hv);
            hr4[vi] = as_uint4(hq);
            const float8 hf = (float8)(
                as_float((uint)hq.s0 << 16), as_float((uint)hq.s1 << 16),
                as_float((uint)hq.s2 << 16), as_float((uint)hq.s3 << 16),
                as_float((uint)hq.s4 << 16), as_float((uint)hq.s5 << 16),
                as_float((uint)hq.s6 << 16), as_float((uint)hq.s7 << 16)
            );
            vals[it] = hf;
            const float8 sq = hf * hf;
            sum_sq += (sq.s0 + sq.s1) + (sq.s2 + sq.s3) + (sq.s4 + sq.s5) + (sq.s6 + sq.s7);
        }
        sum_sq = sub_group_reduce_add(sum_sq);
        if (lane == 0) sg_sums[sg] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float t = sub_group_reduce_add(sg_sums[lane]);
            if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_rms = sg_sums[0];
        it = 0;
        for (int vi = lid; vi < n_vec; vi += 256, ++it) {
            const uint4 wp = wr4[vi];
            const float8 wv = (float8)(
                as_float((wp.x & 0xFFFFu) << 16), as_float(wp.x & 0xFFFF0000u),
                as_float((wp.y & 0xFFFFu) << 16), as_float(wp.y & 0xFFFF0000u),
                as_float((wp.z & 0xFFFFu) << 16), as_float(wp.z & 0xFFFF0000u),
                as_float((wp.w & 0xFFFFu) << 16), as_float(wp.w & 0xFFFF0000u)
            );
            or4[vi] = as_uint4(intel_convert_bfloat168_as_ushort8(vals[it] * inv_rms * wv));
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        ushort hb = f32_to_bf16(bf16_to_f32(hr[i]) + bf16_to_f32(dr[i]));
        hr[i] = hb;
        float v = bf16_to_f32(hb);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_rms = sg_sums[0];

    for (int i = lid; i < H; i += 256) {
        orow[i] = f32_to_bf16(bf16_to_f32(hr[i]) * inv_rms * bf16_to_f32(w[i]));
    }
}

// Residual add in place: hidden[m, i] += delta[m, i]
kernel void residual_add_bf16(
    global ushort*       restrict hidden, // [M, H]
    global const ushort* restrict delta,  // [M, H]
    const int H
) {
    int i = (int)get_global_id(0);
    int m = (int)get_group_id(1);
    if (i >= H) return;
    long off = (long)m * H + i;
    hidden[off] = f32_to_bf16(bf16_to_f32(hidden[off]) + bf16_to_f32(delta[off]));
}

// ============================================================================
// ADR-007: XMX BF16 DPAS lm_head + Fast F32 Argmax Stage1 + Exact GPU Top-K
// ============================================================================

// XMX BF16 lm_head: C[M, V] = A[M, K] @ W[V, K]^T (FP32 output, optional tanh softcap)
// Identical tiling for M=1 and M=2..16 -> row-invariant between serial and verify!
// Requires: K % 32 == 0, W 64-byte aligned, A row pitch (K*2) 16-byte aligned.
// Grid: (ceil(V / 128), ceil(M / 16), 1), Local: (64, 1, 1) [4 subgroups x 32 cols = 128 cols/WG]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void lm_head_bf16_xmx_f32(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [V, K] BF16
    global float*        restrict C, // [M, V] FP32
    const int M, const int V, const int K, const float softcap
) {
    int sg = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int n0 = ((int)get_group_id(0) * 4 + sg) * 32;
    int m0 = (int)get_group_id(1) * 16;
    if (n0 >= V) return;

    int m = m0 + lane;
    bool m_valid = (m < M);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort wb[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)W, K * 2, V, K * 2, (int2)(k0, n0), wb);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m_valid) {
            global const uint4* ap = (global const uint4*)(A + (long)m * K + k0);
            a0 = as_int8((uint8)(ap[0], ap[1]));
            a1 = as_int8((uint8)(ap[2], ap[3]));
        }
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[0])),  a0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[32])), a1, acc0);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[8])),  a0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[40])), a1, acc1);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[16])), a0, acc2);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[48])), a1, acc2);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[24])), a0, acc3);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[56])), a1, acc3);
    }
    if (m_valid) {
        global float* crow = C + (long)m * V + n0;
        if (softcap > 0.0f) {
            float inv_sc = 1.0f / softcap;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (n0 + r      < V) crow[r]      = softcap * tanh(acc0[r] * inv_sc);
                if (n0 + 8  + r < V) crow[8  + r] = softcap * tanh(acc1[r] * inv_sc);
                if (n0 + 16 + r < V) crow[16 + r] = softcap * tanh(acc2[r] * inv_sc);
                if (n0 + 24 + r < V) crow[24 + r] = softcap * tanh(acc3[r] * inv_sc);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (n0 + r      < V) crow[r]      = acc0[r];
                if (n0 + 8  + r < V) crow[8  + r] = acc1[r];
                if (n0 + 16 + r < V) crow[16 + r] = acc2[r];
                if (n0 + 24 + r < V) crow[24 + r] = acc3[r];
            }
        }
    }
}

// Fast F32 Argmax Stage 1 (strictly finite, tie-break lowest index)
// Grid: (num_wg, M, 1), Local: (256, 1, 1); num_wg = ceil(V / 1024)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void argmax_f32_stage1(
    global const float* restrict logits, // [M, V]
    global float*       restrict wg_val, // [M, num_wg]
    global int*         restrict wg_idx, // [M, num_wg]
    const int V,
    const int num_wg
) {
    int wgid = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float s_val[16];
    local int   s_idx[16];

    global const float* row = logits + (long)m * V;
    int base = wgid * 1024 + lid;
    float best_v = -INFINITY;
    int   best_i = V;
    for (int k = 0; k < 4; ++k) {
        int idx = base + k * 256;
        if (idx < V) {
            float v = row[idx];
            if (isfinite(v) && (v > best_v || (v == best_v && idx < best_i))) {
                best_v = v;
                best_i = idx;
            }
        }
    }
    float sg_max = sub_group_reduce_max(best_v);
    int   cand_i = (best_v == sg_max && isfinite(best_v)) ? best_i : V;
    int   sg_win = sub_group_reduce_min(cand_i);
    if (lane == 0) {
        s_val[sg] = sg_max;
        s_idx[sg] = sg_win;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float v = s_val[lane];
        int   i = s_idx[lane];
        float gmax = sub_group_reduce_max(v);
        int   gi   = sub_group_reduce_min((v == gmax && isfinite(v)) ? i : V);
        if (lane == 0) {
            wg_val[(long)m * num_wg + wgid] = gmax;
            wg_idx[(long)m * num_wg + wgid] = (gi < V) ? gi : 0;
        }
    }
}

// Exact GPU Top-K Stage 1 (supports any K <= 64, V up to 327,680 with num_wg = 128!)
// Grid: (num_wg, M, 1), Local: (256, 1, 1); num_wg = 128 -> <= 10 elements/thread in registers!
__attribute__((intel_reqd_sub_group_size(16)))
kernel void topk_f32_stage1(
    global const float* restrict logits,   // [M, V]
    global float*       restrict part_val, // [M, num_wg * K]
    global int*         restrict part_idx, // [M, num_wg * K]
    const int V,
    const int K,
    const int num_wg
) {
    int wgid = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float s_val[16];
    local int   s_idx[16];
    local int   win_idx_l;

    int stride = num_wg * 256;
    int start  = wgid * 256 + lid;
    global const float* row = logits + (long)m * V;

    float vals[12];
    int   idxs[12];
    int n_loc = 0;
    for (int idx = start; idx < V && n_loc < 12; idx += stride) {
        float v = row[idx];
        vals[n_loc] = isfinite(v) ? v : -INFINITY;
        idxs[n_loc] = idx;
        n_loc++;
    }

    long out_base = ((long)m * num_wg + wgid) * K;
    for (int r = 0; r < K; ++r) {
        float best_v = -INFINITY;
        int   best_i = V;
        int   best_slot = -1;
        for (int j = 0; j < n_loc; ++j) {
            float v = vals[j];
            int   i = idxs[j];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
                best_slot = j;
            }
        }
        float sg_max = sub_group_reduce_max(best_v);
        int   sg_win = sub_group_reduce_min((best_v == sg_max && best_v > -INFINITY) ? best_i : V);
        if (lane == 0) {
            s_val[sg] = sg_max;
            s_idx[sg] = sg_win;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float v = s_val[lane];
            int   i = s_idx[lane];
            float gmax = sub_group_reduce_max(v);
            int   gi   = sub_group_reduce_min((v == gmax && gmax > -INFINITY) ? i : V);
            if (lane == 0) {
                part_val[out_base + r] = gmax;
                part_idx[out_base + r] = (gi < V) ? gi : 0;
                win_idx_l = gi;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (best_slot >= 0 && best_i == win_idx_l) {
            vals[best_slot] = -INFINITY;
        }
    }
}

// Exact GPU Top-K Stage 2: reduces [M, N_cand] -> [M, K] (N_cand = num_wg * K <= 8192)
// Grid: (1, M, 1), Local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void topk_f32_stage2(
    global float* restrict part_val, // [M, N_cand] (mutated in-place as scratch)
    global int*   restrict part_idx, // [M, N_cand]
    global float* restrict out_val,  // [M, K]
    global int*   restrict out_idx,  // [M, K]
    const int N_cand,
    const int K,
    const int V
) {
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0);
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float s_val[16];
    local int   s_idx[16];
    local int   s_pos[16];
    local int   win_pos_l;

    global float* pv = part_val + (long)m * N_cand;
    global const int* pi = part_idx + (long)m * N_cand;
    long ob = (long)m * K;

    for (int r = 0; r < K; ++r) {
        float best_v = -INFINITY;
        int   best_i = V;
        int   best_p = -1;
        for (int p = lid; p < N_cand; p += 256) {
            float v = pv[p];
            int   i = pi[p];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
                best_p = p;
            }
        }
        float sg_max = sub_group_reduce_max(best_v);
        int   sg_win = sub_group_reduce_min((best_v == sg_max && best_v > -INFINITY) ? best_i : V);
        int   sg_pos = sub_group_reduce_min((best_v == sg_max && best_i == sg_win) ? best_p : N_cand);
        if (lane == 0) {
            s_val[sg] = sg_max;
            s_idx[sg] = sg_win;
            s_pos[sg] = sg_pos;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float v = s_val[lane];
            int   i = s_idx[lane];
            int   p = s_pos[lane];
            float gmax = sub_group_reduce_max(v);
            int   gi   = sub_group_reduce_min((v == gmax && gmax > -INFINITY) ? i : V);
            int   gp   = sub_group_reduce_min((v == gmax && i == gi) ? p : N_cand);
            if (lane == 0) {
                out_val[ob + r] = gmax;
                out_idx[ob + r] = (gi < V) ? gi : 0;
                win_pos_l = gp;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0 && win_pos_l < N_cand) {
            pv[win_pos_l] = -INFINITY;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
}

// =========================================================================
// Gemma-4 full-attention XMX FlashAttention prefill, D = 512, BF16 KV [max_seq, Hkv, 512], dense causal.
// Derived from qsa3_prefill (qwen4_ops.cl): same operand layouts, pipeline and online softmax.
// Grid: (ceil(M / 16), Hkv, ceil(gqa / 4)), Local: (512, 1, 1) = 32 SGs = 2 row groups x 4 GQA heads x 4 D-quarters.
// Each SG keeps 8 query rows x 128 dims of Q as DPAS A operands and 8 rows x 128 dims of O, runs
// 8 QK DPAS over its quarter, and the 4 quarter SGs of a head add the 4 partial scores in one fixed
// order, so all four hold bit-identical full-D scores. Both row groups share each staged K/V tile
// (16 query rows per tile load). SLM 96 KiB (K, V and scores double-buffered).
// =========================================================================
#define G4X_KT 4096  // k_slm dwords per tile: 256 dim pairs x 16 keys
#define G4X_VT 4096  // v_slm dwords per tile: 32 dim blocks x 8 key pairs x 16 dims
#define G4X_XT 4096  // x_slm floats per tile: 32 SGs x 8 rows x 16 keys


// Dense causal tile helpers: key token held by `lane` in tile J (or -1), and its 8-row mask.
inline int g4x_tile_token_dense(const int J, const int lane, const int k_end) {
    const int t = J * 16 + lane;
    return (t < k_end) ? t : -1;
}
inline uint g4x_tile_mask_dense(const int J, const int tl, const int8 pr, const int pos_min) {
    if (J * 16 + 15 <= pos_min) return 0xFFu;
    if (tl < 0) return 0u;
    return (uint)(tl <= pr.s0)        | ((uint)(tl <= pr.s1) << 1) | ((uint)(tl <= pr.s2) << 2) |
           ((uint)(tl <= pr.s3) << 3) | ((uint)(tl <= pr.s4) << 4) | ((uint)(tl <= pr.s5) << 5) |
           ((uint)(tl <= pr.s6) << 6) | ((uint)(tl <= pr.s7) << 7);
}

// DG2/Xe1: SLM 96 KiB > the 64 KiB per-workgroup limit (ze_device_compute_properties_t
// maxSharedLocalMemory = 65536 on the A770 family), so the module is rejected at
// zeModuleCreate on DG2. Gemma-4 D=512 only; excluded for acm_g10.
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_attn_prefill_xmx_d512(
    global const ushort* restrict q_in,       // [M, Hq, 512] BF16
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 512] BF16
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 512] BF16
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 512]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    local uint  k_slm[2 * G4X_KT] __attribute__((aligned(64)));   // 32 KiB
    local uint  v_slm[2 * G4X_VT] __attribute__((aligned(64)));   // 32 KiB
    local float x_slm[2 * G4X_XT] __attribute__((aligned(64)));   // 32 KiB

    const int wg_q   = (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int head_base = (int)get_group_id(2) * 4;
    const int sg     = (int)get_sub_group_id();         // 0..31
    const int lane   = (int)get_sub_group_local_id();   // 0..15
    const int rg     = sg >> 4;               // row group
    const int gqa_h  = (sg >> 2) & 3;         // 0..3
    const int dq     = sg & 3;                // D-quarter
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 16 + rg * 8;
    const int q_cnt  = clamp(M - m0, 0, 8);   // 0 for an empty second row group at the end of M
    const ulong kv_tok = (ulong)Hkv * 512;    // ushorts per token
    const int vp     = sg & 7;                // V staging: key pair (keys 2vp, 2vp+1)
    const int vh     = sg >> 3;               // V staging: quarter 0..3
    const float LOG2E = 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last  = positions[min(M, wg_q * 16 + 16) - 1];   // last row of the work group (positions ascend)
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    // Q (8 rows x this SG's quarter) as 8 DPAS A operands: qKK.sR = bf16(Q[R][128*dq + 16*KK + lane] * scale).
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define G4X_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _gv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 512 + dq * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s3) * scale); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s4) * scale); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s5) * scale); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s6) * scale); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s7) * scale); \
        }
        G4X_LOAD_Q_ROW(0) G4X_LOAD_Q_ROW(1) G4X_LOAD_Q_ROW(2) G4X_LOAD_Q_ROW(3)
        G4X_LOAD_Q_ROW(4) G4X_LOAD_Q_ROW(5) G4X_LOAD_Q_ROW(6) G4X_LOAD_Q_ROW(7)
        #undef G4X_LOAD_Q_ROW
    }

    const int k_end   = pos_last + 1;
    const int n_tiles = (k_end + 15) >> 4;

    // SG sg stages dim pairs 8*sg..8*sg+7 of all 16 keys of K (lane = key), and key pair vp of
    // quarter vh of V.
    uint8   kra = (uint8)(0u);
    ushort8 va0 = (ushort8)(0), vb0 = (ushort8)(0);
    global const ushort* kc = k_cache + hk * 512 + sg * 16;
    global const ushort* vc = v_cache + hk * 512;
    #define G4X_LOAD_K(TL) { \
        if ((TL) >= 0) { \
            global const uint* _gkp = (global const uint*)(kc + (ulong)(uint)(TL) * kv_tok); \
            kra = vload8(0, _gkp); \
        } \
    }
    #define G4X_LOAD_V(TL) { \
        const int _gta = sub_group_broadcast((TL), 2 * vp); \
        const int _gtb = sub_group_broadcast((TL), 2 * vp + 1); \
        va0 = (_gta >= 0) ? intel_sub_group_block_read_us8(vc + (ulong)(uint)_gta * kv_tok + vh * 128) : (ushort8)(0); \
        vb0 = (_gtb >= 0) ? intel_sub_group_block_read_us8(vc + (ulong)(uint)_gtb * kv_tok + vh * 128) : (ushort8)(0); \
    }
    #define G4X_STORE_K(B) { \
        local uint* _gks = k_slm + (B) * G4X_KT + sg * 128; \
        intel_sub_group_block_write8(_gks, kra); \
    }
    #define G4X_STORE_V1(B, QD, A_, B_) { \
        local uint* _gvs = v_slm + (B) * G4X_VT + (QD) * 1024 + vp * 16; \
        intel_sub_group_block_write(_gvs +   0, as_uint((ushort2)(A_.s0, B_.s0))); \
        intel_sub_group_block_write(_gvs + 128, as_uint((ushort2)(A_.s1, B_.s1))); \
        intel_sub_group_block_write(_gvs + 256, as_uint((ushort2)(A_.s2, B_.s2))); \
        intel_sub_group_block_write(_gvs + 384, as_uint((ushort2)(A_.s3, B_.s3))); \
        intel_sub_group_block_write(_gvs + 512, as_uint((ushort2)(A_.s4, B_.s4))); \
        intel_sub_group_block_write(_gvs + 640, as_uint((ushort2)(A_.s5, B_.s5))); \
        intel_sub_group_block_write(_gvs + 768, as_uint((ushort2)(A_.s6, B_.s6))); \
        intel_sub_group_block_write(_gvs + 896, as_uint((ushort2)(A_.s7, B_.s7))); \
    }
    #define G4X_STORE_V(B) { G4X_STORE_V1(B, vh, va0, vb0) }
    #define G4X_TILE(J, TOK, AM) { \
        TOK = g4x_tile_token_dense((J), lane, k_end); \
        AM  = g4x_tile_mask_dense((J), TOK, pr, pos_min); \
    }

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    G4X_TILE(0, t0, am0);
    G4X_TILE(1, t1, am1);
    G4X_TILE(2, t2, am2);
    G4X_TILE(3, t3, am3);
    G4X_LOAD_K(t0); G4X_STORE_K(0);
    G4X_LOAD_K(t1); G4X_STORE_K(1);
    G4X_LOAD_V(t0); G4X_STORE_V(0);
    G4X_LOAD_K(t2);
    G4X_LOAD_V(t1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint* kqp = k_slm + 1024 * dq;
    local const uint* vqp = v_slm + 1024 * dq;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg & ~3) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * G4X_KT;
            #define G4X_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            G4X_QK(0) G4X_QK(1) G4X_QK(2) G4X_QK(3) G4X_QK(4) G4X_QK(5) G4X_QK(6) G4X_QK(7)
            #undef G4X_QK
            intel_sub_group_block_write8(xwp + cur * G4X_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        G4X_STORE_K(cur);            // tile i+2
        G4X_LOAD_K(t3);              // tile i+3
        G4X_STORE_V(cur ^ 1);        // tile i+1
        G4X_LOAD_V(t2);              // tile i+2
        if (hvalid) {
            local const uint* xr = xrp + cur * G4X_XT;
            const float8 p0 = as_float8(intel_sub_group_block_read8(xr));
            const float8 p1 = as_float8(intel_sub_group_block_read8(xr + 128));
            const float8 p2 = as_float8(intel_sub_group_block_read8(xr + 256));
            const float8 p3 = as_float8(intel_sub_group_block_read8(xr + 384));
            sc = (p0 + p1) + (p2 + p3);
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define G4X_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                G4X_MASK_ROW(0) G4X_MASK_ROW(1) G4X_MASK_ROW(2) G4X_MASK_ROW(3)
                G4X_MASK_ROW(4) G4X_MASK_ROW(5) G4X_MASK_ROW(6) G4X_MASK_ROW(7)
                #undef G4X_MASK_ROW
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
            local const uint* vb_ = vqp + cur * G4X_VT;
            #define G4X_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * N)), o##N);
            G4X_PV(0) G4X_PV(1) G4X_PV(2) G4X_PV(3) G4X_PV(4) G4X_PV(5) G4X_PV(6) G4X_PV(7)
            #undef G4X_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        G4X_TILE(i + 4, t3, am3);
    }
    #undef G4X_TILE
    #undef G4X_STORE_V
    #undef G4X_STORE_V1
    #undef G4X_STORE_K
    #undef G4X_LOAD_V
    #undef G4X_LOAD_K

    if (hvalid) {
        #define G4X_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _gl = sub_group_reduce_add(lp.s##R); \
            const float _gi = (_gl > 0.0f) ? (1.0f / _gl) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 512 + dq * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _gi), f32_to_bf16(o1.s##R * _gi), f32_to_bf16(o2.s##R * _gi), f32_to_bf16(o3.s##R * _gi), \
                f32_to_bf16(o4.s##R * _gi), f32_to_bf16(o5.s##R * _gi), f32_to_bf16(o6.s##R * _gi), f32_to_bf16(o7.s##R * _gi))); \
        }
        G4X_STORE_ROW(0) G4X_STORE_ROW(1) G4X_STORE_ROW(2) G4X_STORE_ROW(3)
        G4X_STORE_ROW(4) G4X_STORE_ROW(5) G4X_STORE_ROW(6) G4X_STORE_ROW(7)
        #undef G4X_STORE_ROW
    }
}
#endif // !XE_TARGET_DG2 (gemma4_attn_prefill_xmx_d512: 96 KiB SLM)

// =========================================================================
// Gemma-4 Shared-U D=512 BF16 & INT8 XMX FlashAttention Prefill
// Replaces scalar FP32 FMA attn_prefill_gqa_{bf16,int8}_shared_u_d512 (~10x-15x).
// Grid: (ceil(M/16), Hkv, ceil(gqa/4)), Local: (512, 1, 1) = 32 SGs.
// Unrotated dims (64..255, 320..511) fold k_norm_w into Q once; only the 8 SGs
// covering rotated dims (0..63 and 256..319) apply k_norm_w + RoPE once per key
// during SLM staging. V = u directly (no k_norm_w, no RoPE).
// =========================================================================
inline uint g4su_pack_bf16_pair(float a, float b) {
    return (uint)f32_to_bf16(a) | ((uint)f32_to_bf16(b) << 16);
}

inline uint8 g4su_load_k_bf16(global const ushort* uc_tok, global const ushort* k_norm_w,
                              global const float* inv_freq, int tl, int sg) {
    if (tl < 0) return (uint8)(0u);
    const int is_rot = (sg < 4) || (sg >= 16 && sg < 20);
    if (!is_rot) {
        return vload8(0, (global const uint*)(uc_tok + sg * 16));
    }
    const int d0 = (sg & 3) * 16;
    const int d1 = 256 + d0;
    const int is_hi = (sg >= 16);
    const uint8 u0p = vload8(0, (global const uint*)(uc_tok + d0));
    const uint8 u1p = vload8(0, (global const uint*)(uc_tok + d1));
    const uint8 w0p = vload8(0, (global const uint*)(k_norm_w + d0));
    const uint8 w1p = vload8(0, (global const uint*)(k_norm_w + d1));
    const float t_f = (float)tl;
    uint out_arr[8];
    const uint u0a[8] = {u0p.s0, u0p.s1, u0p.s2, u0p.s3, u0p.s4, u0p.s5, u0p.s6, u0p.s7};
    const uint u1a[8] = {u1p.s0, u1p.s1, u1p.s2, u1p.s3, u1p.s4, u1p.s5, u1p.s6, u1p.s7};
    const uint w0a[8] = {w0p.s0, w0p.s1, w0p.s2, w0p.s3, w0p.s4, w0p.s5, w0p.s6, w0p.s7};
    const uint w1a[8] = {w1p.s0, w1p.s1, w1p.s2, w1p.s3, w1p.s4, w1p.s5, w1p.s6, w1p.s7};
    _Pragma("unroll")
    for (int j = 0; j < 8; ++j) {
        const float x0a = bf16_to_f32((ushort)(u0a[j] & 0xFFFFu)) * bf16_to_f32((ushort)(w0a[j] & 0xFFFFu));
        const float x0b = bf16_to_f32((ushort)(u0a[j] >> 16))     * bf16_to_f32((ushort)(w0a[j] >> 16));
        const float x1a = bf16_to_f32((ushort)(u1a[j] & 0xFFFFu)) * bf16_to_f32((ushort)(w1a[j] & 0xFFFFu));
        const float x1b = bf16_to_f32((ushort)(u1a[j] >> 16))     * bf16_to_f32((ushort)(w1a[j] >> 16));
        const float ang_a = t_f * inv_freq[d0 + 2 * j];
        const float ang_b = t_f * inv_freq[d0 + 2 * j + 1];
        const float ca = cos(ang_a), sa = sin(ang_a);
        const float cb = cos(ang_b), sb = sin(ang_b);
        const float ka = is_hi ? fma(x0a, sa, x1a * ca) : fma(-x1a, sa, x0a * ca);
        const float kb = is_hi ? fma(x0b, sb, x1b * cb) : fma(-x1b, sb, x0b * cb);
        out_arr[j] = g4su_pack_bf16_pair(ka, kb);
    }
    return (uint8)(out_arr[0], out_arr[1], out_arr[2], out_arr[3],
                   out_arr[4], out_arr[5], out_arr[6], out_arr[7]);
}

inline uint8 g4su_load_k_int8(global const char* uc_tok, float us, global const ushort* k_norm_w,
                              global const float* inv_freq, int tl, int sg) {
    if (tl < 0) return (uint8)(0u);
    const int is_rot = (sg < 4) || (sg >= 16 && sg < 20);
    if (!is_rot) {
        const char16 c16 = vload16(0, uc_tok + sg * 16);
        return (uint8)(
            g4su_pack_bf16_pair((float)c16.s0 * us, (float)c16.s1 * us),
            g4su_pack_bf16_pair((float)c16.s2 * us, (float)c16.s3 * us),
            g4su_pack_bf16_pair((float)c16.s4 * us, (float)c16.s5 * us),
            g4su_pack_bf16_pair((float)c16.s6 * us, (float)c16.s7 * us),
            g4su_pack_bf16_pair((float)c16.s8 * us, (float)c16.s9 * us),
            g4su_pack_bf16_pair((float)c16.sa * us, (float)c16.sb * us),
            g4su_pack_bf16_pair((float)c16.sc * us, (float)c16.sd * us),
            g4su_pack_bf16_pair((float)c16.se * us, (float)c16.sf * us));
    }
    const int d0 = (sg & 3) * 16;
    const int d1 = 256 + d0;
    const int is_hi = (sg >= 16);
    const char16 c0 = vload16(0, uc_tok + d0);
    const char16 c1 = vload16(0, uc_tok + d1);
    const uint8 w0p = vload8(0, (global const uint*)(k_norm_w + d0));
    const uint8 w1p = vload8(0, (global const uint*)(k_norm_w + d1));
    const float t_f = (float)tl;
    const char c0a[16] = {c0.s0, c0.s1, c0.s2, c0.s3, c0.s4, c0.s5, c0.s6, c0.s7,
                          c0.s8, c0.s9, c0.sa, c0.sb, c0.sc, c0.sd, c0.se, c0.sf};
    const char c1a[16] = {c1.s0, c1.s1, c1.s2, c1.s3, c1.s4, c1.s5, c1.s6, c1.s7,
                          c1.s8, c1.s9, c1.sa, c1.sb, c1.sc, c1.sd, c1.se, c1.sf};
    const uint w0a[8] = {w0p.s0, w0p.s1, w0p.s2, w0p.s3, w0p.s4, w0p.s5, w0p.s6, w0p.s7};
    const uint w1a[8] = {w1p.s0, w1p.s1, w1p.s2, w1p.s3, w1p.s4, w1p.s5, w1p.s6, w1p.s7};
    uint out_arr[8];
    _Pragma("unroll")
    for (int j = 0; j < 8; ++j) {
        const float x0a = (float)c0a[2 * j]     * us * bf16_to_f32((ushort)(w0a[j] & 0xFFFFu));
        const float x0b = (float)c0a[2 * j + 1] * us * bf16_to_f32((ushort)(w0a[j] >> 16));
        const float x1a = (float)c1a[2 * j]     * us * bf16_to_f32((ushort)(w1a[j] & 0xFFFFu));
        const float x1b = (float)c1a[2 * j + 1] * us * bf16_to_f32((ushort)(w1a[j] >> 16));
        const float ang_a = t_f * inv_freq[d0 + 2 * j];
        const float ang_b = t_f * inv_freq[d0 + 2 * j + 1];
        const float ca = cos(ang_a), sa = sin(ang_a);
        const float cb = cos(ang_b), sb = sin(ang_b);
        const float ka = is_hi ? fma(x0a, sa, x1a * ca) : fma(-x1a, sa, x0a * ca);
        const float kb = is_hi ? fma(x0b, sb, x1b * cb) : fma(-x1b, sb, x0b * cb);
        out_arr[j] = g4su_pack_bf16_pair(ka, kb);
    }
    return (uint8)(out_arr[0], out_arr[1], out_arr[2], out_arr[3],
                   out_arr[4], out_arr[5], out_arr[6], out_arr[7]);
}

// DG2/Xe1: SLM 96 KiB > the 64 KiB per-workgroup limit; excluded for acm_g10
// (Gemma-4 D=512 only, same reason as gemma4_attn_prefill_xmx_d512 above).
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_attn_prefill_xmx_su_bf16_d512(
    global const ushort* restrict q_in,       // [M, Hq, 512] BF16
    global const ushort* restrict u_cache,    // [max_seq, Hkv, 512] BF16
    global const ushort* restrict k_norm_w,   // [512] BF16
    global const float*  restrict inv_freq,   // [64] FP32
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 512]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    local uint  k_slm[2 * G4X_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * G4X_VT] __attribute__((aligned(64)));
    local float x_slm[2 * G4X_XT] __attribute__((aligned(64)));

    const int wg_q      = (int)get_group_id(0);
    const int hk        = (int)get_group_id(1);
    const int head_base = (int)get_group_id(2) * 4;
    const int sg        = (int)get_sub_group_id();
    const int lane      = (int)get_sub_group_local_id();
    const int rg        = sg >> 4;
    const int gqa_h     = (sg >> 2) & 3;
    const int dq        = sg & 3;
    const int gqa_n     = Hq / Hkv;
    const int hvalid    = (head_base + gqa_h) < gqa_n;
    const int hq        = hk * gqa_n + head_base + gqa_h;
    const int m0        = wg_q * 16 + rg * 8;
    const int q_cnt     = clamp(M - m0, 0, 8);
    const ulong kv_tok  = (ulong)Hkv * 512;
    const int vp        = sg & 7;
    const int vh        = sg >> 3;
    const float LOG2E   = 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last  = positions[min(M, wg_q * 16 + 16) - 1];
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    // Fold k_norm_w into Q for unrotated dims (dq==1, dq==3, or KK>=4 for dq==0/2).
    const ushort8 kw_raw = intel_sub_group_block_read_us8(k_norm_w + dq * 128);
    const int rot_q = (dq == 0 || dq == 2);
    const float kw0 = rot_q ? scale : (bf16_to_f32(kw_raw.s0) * scale);
    const float kw1 = rot_q ? scale : (bf16_to_f32(kw_raw.s1) * scale);
    const float kw2 = rot_q ? scale : (bf16_to_f32(kw_raw.s2) * scale);
    const float kw3 = rot_q ? scale : (bf16_to_f32(kw_raw.s3) * scale);
    const float kw4 = bf16_to_f32(kw_raw.s4) * scale;
    const float kw5 = bf16_to_f32(kw_raw.s5) * scale;
    const float kw6 = bf16_to_f32(kw_raw.s6) * scale;
    const float kw7 = bf16_to_f32(kw_raw.s7) * scale;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define G4SU_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _gv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 512 + dq * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s0) * kw0); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s1) * kw1); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s2) * kw2); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s3) * kw3); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s4) * kw4); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s5) * kw5); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s6) * kw6); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s7) * kw7); \
        }
        G4SU_LOAD_Q_ROW(0) G4SU_LOAD_Q_ROW(1) G4SU_LOAD_Q_ROW(2) G4SU_LOAD_Q_ROW(3)
        G4SU_LOAD_Q_ROW(4) G4SU_LOAD_Q_ROW(5) G4SU_LOAD_Q_ROW(6) G4SU_LOAD_Q_ROW(7)
        #undef G4SU_LOAD_Q_ROW
    }

    const int k_end   = pos_last + 1;
    const int n_tiles = (k_end + 15) >> 4;
    global const ushort* uc = u_cache + hk * 512;

    uint8 kra = (uint8)(0u);
    ushort8 va0 = (ushort8)(0), vb0 = (ushort8)(0);
    #define G4SU_LOAD_K(TL) { kra = g4su_load_k_bf16(uc + (ulong)(uint)max((TL), 0) * kv_tok, k_norm_w, inv_freq, (TL), sg); }
    #define G4SU_LOAD_V(TL) { \
        const int _gta = sub_group_broadcast((TL), 2 * vp); \
        const int _gtb = sub_group_broadcast((TL), 2 * vp + 1); \
        va0 = (_gta >= 0) ? intel_sub_group_block_read_us8(uc + (ulong)(uint)_gta * kv_tok + vh * 128) : (ushort8)(0); \
        vb0 = (_gtb >= 0) ? intel_sub_group_block_read_us8(uc + (ulong)(uint)_gtb * kv_tok + vh * 128) : (ushort8)(0); \
    }
    #define G4SU_STORE_K(B) { intel_sub_group_block_write8(k_slm + (B) * G4X_KT + sg * 128, kra); }
    #define G4SU_STORE_V(B) { \
        local uint* _gvs = v_slm + (B) * G4X_VT + vh * 1024 + vp * 16; \
        intel_sub_group_block_write(_gvs +   0, as_uint((ushort2)(va0.s0, vb0.s0))); \
        intel_sub_group_block_write(_gvs + 128, as_uint((ushort2)(va0.s1, vb0.s1))); \
        intel_sub_group_block_write(_gvs + 256, as_uint((ushort2)(va0.s2, vb0.s2))); \
        intel_sub_group_block_write(_gvs + 384, as_uint((ushort2)(va0.s3, vb0.s3))); \
        intel_sub_group_block_write(_gvs + 512, as_uint((ushort2)(va0.s4, vb0.s4))); \
        intel_sub_group_block_write(_gvs + 640, as_uint((ushort2)(va0.s5, vb0.s5))); \
        intel_sub_group_block_write(_gvs + 768, as_uint((ushort2)(va0.s6, vb0.s6))); \
        intel_sub_group_block_write(_gvs + 896, as_uint((ushort2)(va0.s7, vb0.s7))); \
    }
    #define G4SU_TILE(J, TOK, AM) { \
        TOK = g4x_tile_token_dense((J), lane, k_end); \
        AM  = g4x_tile_mask_dense((J), TOK, pr, pos_min); \
    }

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    G4SU_TILE(0, t0, am0); G4SU_TILE(1, t1, am1); G4SU_TILE(2, t2, am2); G4SU_TILE(3, t3, am3);
    G4SU_LOAD_K(t0); G4SU_STORE_K(0);
    G4SU_LOAD_K(t1); G4SU_STORE_K(1);
    G4SU_LOAD_V(t0); G4SU_STORE_V(0);
    G4SU_LOAD_K(t2);
    G4SU_LOAD_V(t1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint* kqp = k_slm + 1024 * dq;
    local const uint* vqp = v_slm + 1024 * dq;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg & ~3) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * G4X_KT;
            #define G4SU_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            G4SU_QK(0) G4SU_QK(1) G4SU_QK(2) G4SU_QK(3) G4SU_QK(4) G4SU_QK(5) G4SU_QK(6) G4SU_QK(7)
            #undef G4SU_QK
            intel_sub_group_block_write8(xwp + cur * G4X_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        G4SU_STORE_K(cur);
        G4SU_LOAD_K(t3);
        G4SU_STORE_V(cur ^ 1);
        G4SU_LOAD_V(t2);
        if (hvalid) {
            local const uint* xr = xrp + cur * G4X_XT;
            const float8 p0 = as_float8(intel_sub_group_block_read8(xr));
            const float8 p1 = as_float8(intel_sub_group_block_read8(xr + 128));
            const float8 p2 = as_float8(intel_sub_group_block_read8(xr + 256));
            const float8 p3 = as_float8(intel_sub_group_block_read8(xr + 384));
            sc = (p0 + p1) + (p2 + p3);
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define G4SU_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                G4SU_MASK_ROW(0) G4SU_MASK_ROW(1) G4SU_MASK_ROW(2) G4SU_MASK_ROW(3)
                G4SU_MASK_ROW(4) G4SU_MASK_ROW(5) G4SU_MASK_ROW(6) G4SU_MASK_ROW(7)
                #undef G4SU_MASK_ROW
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
            local const uint* vb_ = vqp + cur * G4X_VT;
            #define G4SU_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * N)), o##N);
            G4SU_PV(0) G4SU_PV(1) G4SU_PV(2) G4SU_PV(3) G4SU_PV(4) G4SU_PV(5) G4SU_PV(6) G4SU_PV(7)
            #undef G4SU_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        G4SU_TILE(i + 4, t3, am3);
    }
    #undef G4SU_TILE
    #undef G4SU_STORE_V
    #undef G4SU_STORE_K
    #undef G4SU_LOAD_V
    #undef G4SU_LOAD_K

    if (hvalid) {
        #define G4SU_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _gl = sub_group_reduce_add(lp.s##R); \
            const float _gi = (_gl > 0.0f) ? (1.0f / _gl) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 512 + dq * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _gi), f32_to_bf16(o1.s##R * _gi), f32_to_bf16(o2.s##R * _gi), f32_to_bf16(o3.s##R * _gi), \
                f32_to_bf16(o4.s##R * _gi), f32_to_bf16(o5.s##R * _gi), f32_to_bf16(o6.s##R * _gi), f32_to_bf16(o7.s##R * _gi))); \
        }
        G4SU_STORE_ROW(0) G4SU_STORE_ROW(1) G4SU_STORE_ROW(2) G4SU_STORE_ROW(3)
        G4SU_STORE_ROW(4) G4SU_STORE_ROW(5) G4SU_STORE_ROW(6) G4SU_STORE_ROW(7)
        #undef G4SU_STORE_ROW
    }
}
#endif // !XE_TARGET_DG2 (gemma4_attn_prefill_xmx_su_bf16_d512: 96 KiB SLM)

#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_attn_prefill_xmx_su_int8_d512(
    global const ushort* restrict q_in,       // [M, Hq, 512] BF16
    global const char*   restrict u_cache_i8, // [max_seq, Hkv, 512] INT8
    global const float*  restrict u_scales,   // [max_seq, Hkv] FP32
    global const ushort* restrict k_norm_w,   // [512] BF16
    global const float*  restrict inv_freq,   // [64] FP32
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 512]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    local uint  k_slm[2 * G4X_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * G4X_VT] __attribute__((aligned(64)));
    local float x_slm[2 * G4X_XT] __attribute__((aligned(64)));

    const int wg_q      = (int)get_group_id(0);
    const int hk        = (int)get_group_id(1);
    const int head_base = (int)get_group_id(2) * 4;
    const int sg        = (int)get_sub_group_id();
    const int lane      = (int)get_sub_group_local_id();
    const int rg        = sg >> 4;
    const int gqa_h     = (sg >> 2) & 3;
    const int dq        = sg & 3;
    const int gqa_n     = Hq / Hkv;
    const int hvalid    = (head_base + gqa_h) < gqa_n;
    const int hq        = hk * gqa_n + head_base + gqa_h;
    const int m0        = wg_q * 16 + rg * 8;
    const int q_cnt     = clamp(M - m0, 0, 8);
    const ulong kv_tok  = (ulong)Hkv * 512;
    const int vp        = sg & 7;
    const int vh        = sg >> 3;
    const float LOG2E   = 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last  = positions[min(M, wg_q * 16 + 16) - 1];
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    const ushort8 kw_raw = intel_sub_group_block_read_us8(k_norm_w + dq * 128);
    const int rot_q = (dq == 0 || dq == 2);
    const float kw0 = rot_q ? scale : (bf16_to_f32(kw_raw.s0) * scale);
    const float kw1 = rot_q ? scale : (bf16_to_f32(kw_raw.s1) * scale);
    const float kw2 = rot_q ? scale : (bf16_to_f32(kw_raw.s2) * scale);
    const float kw3 = rot_q ? scale : (bf16_to_f32(kw_raw.s3) * scale);
    const float kw4 = bf16_to_f32(kw_raw.s4) * scale;
    const float kw5 = bf16_to_f32(kw_raw.s5) * scale;
    const float kw6 = bf16_to_f32(kw_raw.s6) * scale;
    const float kw7 = bf16_to_f32(kw_raw.s7) * scale;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define G4SUI_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _gv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 512 + dq * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s0) * kw0); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s1) * kw1); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s2) * kw2); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s3) * kw3); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s4) * kw4); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s5) * kw5); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s6) * kw6); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s7) * kw7); \
        }
        G4SUI_LOAD_Q_ROW(0) G4SUI_LOAD_Q_ROW(1) G4SUI_LOAD_Q_ROW(2) G4SUI_LOAD_Q_ROW(3)
        G4SUI_LOAD_Q_ROW(4) G4SUI_LOAD_Q_ROW(5) G4SUI_LOAD_Q_ROW(6) G4SUI_LOAD_Q_ROW(7)
        #undef G4SUI_LOAD_Q_ROW
    }

    const int k_end   = pos_last + 1;
    const int n_tiles = (k_end + 15) >> 4;
    global const char* uc = u_cache_i8 + hk * 512;

    #define G4SUI_STAGE_KV(TL, BUF) { \
        const float _us = ((TL) >= 0) ? u_scales[(long)(TL) * Hkv + hk] : 0.0f; \
        const uint8 _kr = g4su_load_k_int8(uc + (ulong)(uint)max((TL), 0) * kv_tok, _us, k_norm_w, inv_freq, (TL), sg); \
        intel_sub_group_block_write8(k_slm + (BUF) * G4X_KT + sg * 128, _kr); \
        const int _gta = sub_group_broadcast((TL), 2 * vp); \
        const int _gtb = sub_group_broadcast((TL), 2 * vp + 1); \
        ushort8 _va = (ushort8)(0), _vb = (ushort8)(0); \
        if (_gta >= 0) { \
            const float _sa = u_scales[(long)_gta * Hkv + hk]; \
            const uchar8 _ra = intel_sub_group_block_read_uc8((global const uchar*)(uc + (ulong)(uint)_gta * kv_tok + vh * 128)); \
            _va = (ushort8)( \
                f32_to_bf16((float)(char)_ra.s0 * _sa), f32_to_bf16((float)(char)_ra.s1 * _sa), \
                f32_to_bf16((float)(char)_ra.s2 * _sa), f32_to_bf16((float)(char)_ra.s3 * _sa), \
                f32_to_bf16((float)(char)_ra.s4 * _sa), f32_to_bf16((float)(char)_ra.s5 * _sa), \
                f32_to_bf16((float)(char)_ra.s6 * _sa), f32_to_bf16((float)(char)_ra.s7 * _sa)); \
        } \
        if (_gtb >= 0) { \
            const float _sb = u_scales[(long)_gtb * Hkv + hk]; \
            const uchar8 _rb = intel_sub_group_block_read_uc8((global const uchar*)(uc + (ulong)(uint)_gtb * kv_tok + vh * 128)); \
            _vb = (ushort8)( \
                f32_to_bf16((float)(char)_rb.s0 * _sb), f32_to_bf16((float)(char)_rb.s1 * _sb), \
                f32_to_bf16((float)(char)_rb.s2 * _sb), f32_to_bf16((float)(char)_rb.s3 * _sb), \
                f32_to_bf16((float)(char)_rb.s4 * _sb), f32_to_bf16((float)(char)_rb.s5 * _sb), \
                f32_to_bf16((float)(char)_rb.s6 * _sb), f32_to_bf16((float)(char)_rb.s7 * _sb)); \
        } \
        local uint* _gvs = v_slm + (BUF) * G4X_VT + vh * 1024 + vp * 16; \
        intel_sub_group_block_write(_gvs +   0, as_uint((ushort2)(_va.s0, _vb.s0))); \
        intel_sub_group_block_write(_gvs + 128, as_uint((ushort2)(_va.s1, _vb.s1))); \
        intel_sub_group_block_write(_gvs + 256, as_uint((ushort2)(_va.s2, _vb.s2))); \
        intel_sub_group_block_write(_gvs + 384, as_uint((ushort2)(_va.s3, _vb.s3))); \
        intel_sub_group_block_write(_gvs + 512, as_uint((ushort2)(_va.s4, _vb.s4))); \
        intel_sub_group_block_write(_gvs + 640, as_uint((ushort2)(_va.s5, _vb.s5))); \
        intel_sub_group_block_write(_gvs + 768, as_uint((ushort2)(_va.s6, _vb.s6))); \
        intel_sub_group_block_write(_gvs + 896, as_uint((ushort2)(_va.s7, _vb.s7))); \
    }

    if (n_tiles > 0) {
        const int t0_init = g4x_tile_token_dense(0, lane, k_end);
        G4SUI_STAGE_KV(t0_init, 0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint* kqp = k_slm + 1024 * dq;
    local const uint* vqp = v_slm + 1024 * dq;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg & ~3) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * G4X_KT;
            #define G4SUI_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            G4SUI_QK(0) G4SUI_QK(1) G4SUI_QK(2) G4SUI_QK(3) G4SUI_QK(4) G4SUI_QK(5) G4SUI_QK(6) G4SUI_QK(7)
            #undef G4SUI_QK
            intel_sub_group_block_write8(xwp + cur * G4X_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (hvalid) {
            const int ti = g4x_tile_token_dense(i, lane, k_end);
            const uint am0 = g4x_tile_mask_dense(i, ti, pr, pos_min);
            local const uint* xr = xrp + cur * G4X_XT;
            const float8 p0 = as_float8(intel_sub_group_block_read8(xr));
            const float8 p1 = as_float8(intel_sub_group_block_read8(xr + 128));
            const float8 p2 = as_float8(intel_sub_group_block_read8(xr + 256));
            const float8 p3 = as_float8(intel_sub_group_block_read8(xr + 384));
            sc = (p0 + p1) + (p2 + p3);
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define G4SUI_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                G4SUI_MASK_ROW(0) G4SUI_MASK_ROW(1) G4SUI_MASK_ROW(2) G4SUI_MASK_ROW(3)
                G4SUI_MASK_ROW(4) G4SUI_MASK_ROW(5) G4SUI_MASK_ROW(6) G4SUI_MASK_ROW(7)
                #undef G4SUI_MASK_ROW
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
            local const uint* vb_ = vqp + cur * G4X_VT;
            #define G4SUI_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * N)), o##N);
            G4SUI_PV(0) G4SUI_PV(1) G4SUI_PV(2) G4SUI_PV(3) G4SUI_PV(4) G4SUI_PV(5) G4SUI_PV(6) G4SUI_PV(7)
            #undef G4SUI_PV
        }
        if (i + 1 < n_tiles) {
            const int tn = g4x_tile_token_dense(i + 1, lane, k_end);
            G4SUI_STAGE_KV(tn, cur ^ 1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef G4SUI_STAGE_KV

    if (hvalid) {
        #define G4SUI_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _gl = sub_group_reduce_add(lp.s##R); \
            const float _gi = (_gl > 0.0f) ? (1.0f / _gl) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 512 + dq * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _gi), f32_to_bf16(o1.s##R * _gi), f32_to_bf16(o2.s##R * _gi), f32_to_bf16(o3.s##R * _gi), \
                f32_to_bf16(o4.s##R * _gi), f32_to_bf16(o5.s##R * _gi), f32_to_bf16(o6.s##R * _gi), f32_to_bf16(o7.s##R * _gi))); \
        }
        G4SUI_STORE_ROW(0) G4SUI_STORE_ROW(1) G4SUI_STORE_ROW(2) G4SUI_STORE_ROW(3)
        G4SUI_STORE_ROW(4) G4SUI_STORE_ROW(5) G4SUI_STORE_ROW(6) G4SUI_STORE_ROW(7)
        #undef G4SUI_STORE_ROW
    }
}
#endif // !XE_TARGET_DG2 (gemma4_attn_prefill_xmx_su_int8_d512: 96 KiB SLM)

// =========================================================================
// GQA XMX FlashAttention prefill, D = 128, BF16 KV [max_seq, Hkv, 128], dense causal (NemotronH).
// Derived from qsa3_prefill (qwen4_ops.cl): same K/V SLM operand layouts, pipeline and online softmax.
// Grid: (ceil(M / 8), Hkv, 1), Local: (256, 1, 1) = 16 SGs = 16 GQA heads (Hq / Hkv <= 16; SGs past the
// group run on zeros and store nothing). Each SG holds 8 query rows x all 128 dims of Q as 8 DPAS A
// operands (unscaled BF16, exact) and 8 rows x 128 dims of O, so no partial-score exchange is needed.
// Per 16-key tile: 8 QK DPAS, scores x (scale * log2 e) in FP32, online softmax in the exp2 domain,
// P split into BF16 hi + lo, 16 PV DPAS. K and V are double-buffered in SLM (16 KiB), one barrier per tile:
// after barrier i a SG stages K of tile i+2 and V of tile i+1. Work-groups run last rows first
// (causal load balance).
// =========================================================================
#define NHX_KT 1024  // k_slm dwords per tile: 64 dim pairs x 16 keys
#define NHX_VT 1024  // v_slm dwords per tile: 8 dim blocks x 8 key pairs x 16 dims

__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_prefill_gqa_xmx_d128(
    global const ushort* restrict q_in,       // [M, Hq, 128] BF16
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 128] BF16
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 128] BF16
    global const int*    restrict positions,  // [M], contiguous ascending
    global ushort*       restrict out_direct, // [M, Hq, 128]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    local uint k_slm[2 * NHX_KT] __attribute__((aligned(64)));   // 8 KiB
    local uint v_slm[2 * NHX_VT] __attribute__((aligned(64)));   // 8 KiB

    const int wg_q  = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();         // 0..15 = GQA head
    const int lane  = (int)get_sub_group_local_id();   // 0..15
    const int gqa_n = Hq / Hkv;
    const int hvalid = sg < gqa_n;
    const int hq    = hk * gqa_n + sg;
    const int m0    = wg_q * 8;
    const int q_cnt = min(8, M - m0);
    const ulong kv_tok = (ulong)Hkv * 128;    // ushorts per token
    const int vp    = sg & 7;                 // V staging: key pair (keys 2vp, 2vp+1)
    const int vh    = sg >> 3;                // V staging: D-half (4 dim blocks)
    const float qk_scale = scale * 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last = sub_group_broadcast(pos_l, q_cnt - 1);
    const int pos_min  = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;   // rows past M: never stored, so never masked

    // Q (8 rows x 128 dims) as 8 DPAS A operands: qKK.sR = Q[R][16*KK + lane].
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define NHX_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 128); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        NHX_LOAD_Q_ROW(0) NHX_LOAD_Q_ROW(1) NHX_LOAD_Q_ROW(2) NHX_LOAD_Q_ROW(3)
        NHX_LOAD_Q_ROW(4) NHX_LOAD_Q_ROW(5) NHX_LOAD_Q_ROW(6) NHX_LOAD_Q_ROW(7)
        #undef NHX_LOAD_Q_ROW
    }

    const int k_end   = pos_last + 1;
    const int n_tiles = (k_end + 15) >> 4;

    // SG sg stages dim pairs 4*sg..4*sg+3 of all 16 keys of K (lane = key), and key pair vp of
    // D-half vh of V. An empty slot keeps the previous contents: its row mask is 0.
    uint4   kr = (uint4)(0u);
    ushort4 va = (ushort4)(0), vb = (ushort4)(0);
    global const ushort* kc = k_cache + hk * 128 + sg * 8;
    global const ushort* vc = v_cache + hk * 128 + vh * 64;
    #define NHX_LOAD_K(TL) { \
        if ((TL) >= 0) kr = vload4(0, (global const uint*)(kc + (ulong)(uint)(TL) * kv_tok)); \
    }
    #define NHX_LOAD_V(TL) { \
        const int _nta = sub_group_broadcast((TL), 2 * vp); \
        const int _ntb = sub_group_broadcast((TL), 2 * vp + 1); \
        va = (_nta >= 0) ? intel_sub_group_block_read_us4(vc + (ulong)(uint)_nta * kv_tok) : (ushort4)(0); \
        vb = (_ntb >= 0) ? intel_sub_group_block_read_us4(vc + (ulong)(uint)_ntb * kv_tok) : (ushort4)(0); \
    }
    #define NHX_STORE_K(B) intel_sub_group_block_write4(k_slm + (B) * NHX_KT + sg * 64, kr);
    #define NHX_STORE_V(B) { \
        local uint* _nvs = v_slm + (B) * NHX_VT + vh * 512 + vp * 16; \
        intel_sub_group_block_write(_nvs +   0, as_uint((ushort2)(va.s0, vb.s0))); \
        intel_sub_group_block_write(_nvs + 128, as_uint((ushort2)(va.s1, vb.s1))); \
        intel_sub_group_block_write(_nvs + 256, as_uint((ushort2)(va.s2, vb.s2))); \
        intel_sub_group_block_write(_nvs + 384, as_uint((ushort2)(va.s3, vb.s3))); \
    }
    #define NHX_TILE(J, TOK, AM) { \
        TOK = g4x_tile_token_dense((J), lane, k_end); \
        AM  = g4x_tile_mask_dense((J), TOK, pr, pos_min); \
    }

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    NHX_TILE(0, t0, am0);
    NHX_TILE(1, t1, am1);
    NHX_TILE(2, t2, am2);
    NHX_TILE(3, t3, am3);
    NHX_LOAD_K(t0); NHX_STORE_K(0);
    NHX_LOAD_K(t1); NHX_STORE_K(1);
    NHX_LOAD_V(t0); NHX_STORE_V(0);
    NHX_LOAD_K(t2);
    NHX_LOAD_V(t1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = k_slm + cur * NHX_KT;
            #define NHX_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            NHX_QK(0) NHX_QK(1) NHX_QK(2) NHX_QK(3) NHX_QK(4) NHX_QK(5) NHX_QK(6) NHX_QK(7)
            #undef NHX_QK
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        NHX_STORE_K(cur);            // tile i+2
        NHX_LOAD_K(t3);              // tile i+3
        NHX_STORE_V(cur ^ 1);        // tile i+1
        NHX_LOAD_V(t2);              // tile i+2
        if (hvalid) {
            sc *= qk_scale;
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define NHX_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                NHX_MASK_ROW(0) NHX_MASK_ROW(1) NHX_MASK_ROW(2) NHX_MASK_ROW(3)
                NHX_MASK_ROW(4) NHX_MASK_ROW(5) NHX_MASK_ROW(6) NHX_MASK_ROW(7)
                #undef NHX_MASK_ROW
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2(sc - m_max);   // masked keys: exp2(<= -9e29) = 0
            lp += p;
            // P = hi + lo as two BF16 operands (16 mantissa bits): PV matches FP32 P to ~2^-17 relative.
            const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
            const short8 pb = as_short8(ph);
            const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
            local const uint* vb_ = v_slm + cur * NHX_VT;
            #define NHX_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
                o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
            NHX_PV(0) NHX_PV(1) NHX_PV(2) NHX_PV(3) NHX_PV(4) NHX_PV(5) NHX_PV(6) NHX_PV(7)
            #undef NHX_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        NHX_TILE(i + 4, t3, am3);
    }
    #undef NHX_TILE
    #undef NHX_STORE_V
    #undef NHX_STORE_K
    #undef NHX_LOAD_V
    #undef NHX_LOAD_K

    if (hvalid) {
        #define NHX_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _ni), f32_to_bf16(o1.s##R * _ni), f32_to_bf16(o2.s##R * _ni), f32_to_bf16(o3.s##R * _ni), \
                f32_to_bf16(o4.s##R * _ni), f32_to_bf16(o5.s##R * _ni), f32_to_bf16(o6.s##R * _ni), f32_to_bf16(o7.s##R * _ni))); \
        }
        NHX_STORE_ROW(0) NHX_STORE_ROW(1) NHX_STORE_ROW(2) NHX_STORE_ROW(3)
        NHX_STORE_ROW(4) NHX_STORE_ROW(5) NHX_STORE_ROW(6) NHX_STORE_ROW(7)
        #undef NHX_STORE_ROW
    }
}

// =========================================================================
// GQA XMX FlashAttention prefill, D = 128, INT8 KV [max_seq, Hkv, 128] + FP32 per-head scales.
// Grid: (ceil(M / 8), Hkv, 1), Local: (256, 1, 1) = 16 SGs = 16 GQA heads (Hq / Hkv <= 16).
// Stages dequantized BF16 K and V tiles into double-buffered SLM and runs full Xe2 XMX DPAS!
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_prefill_gqa_i8_d128(
    global const ushort* restrict q_in,
    global const char*   restrict k_cache,
    global const char*   restrict v_cache,
    global const float*  restrict k_scale,
    global const float*  restrict v_scale,
    global const int*    restrict positions,
    global ushort*       restrict out_direct,
    const int M,
    const int Hq,
    const int Hkv,
    const int D,
    const int sliding_window,
    const int ring_cap,
    const float scale
) {
    (void)D;
    local uint k_slm[2 * NHX_KT] __attribute__((aligned(64)));
    local uint v_slm[2 * NHX_VT] __attribute__((aligned(64)));

    const int wg_q  = (int)get_num_groups(0) - 1 - (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();
    const int lane  = (int)get_sub_group_local_id();
    const int gqa_n = Hq / Hkv;
    const int hvalid = sg < gqa_n;
    const int hq    = hk * gqa_n + sg;
    const int m0    = wg_q * 8;
    const int q_cnt = min(8, M - m0);
    const ulong kv_tok = (ulong)Hkv * 128;
    const int vp    = sg & 7;
    const int vh    = sg >> 3;
    const float qk_scale = scale * 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last = sub_group_broadcast(pos_l, q_cnt - 1);
    const int pos_min  = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define NHXI_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _nv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 128); \
            q0.s##R = (short)_nv.s0; q1.s##R = (short)_nv.s1; q2.s##R = (short)_nv.s2; q3.s##R = (short)_nv.s3; \
            q4.s##R = (short)_nv.s4; q5.s##R = (short)_nv.s5; q6.s##R = (short)_nv.s6; q7.s##R = (short)_nv.s7; \
        }
        NHXI_LOAD_Q_ROW(0) NHXI_LOAD_Q_ROW(1) NHXI_LOAD_Q_ROW(2) NHXI_LOAD_Q_ROW(3)
        NHXI_LOAD_Q_ROW(4) NHXI_LOAD_Q_ROW(5) NHXI_LOAD_Q_ROW(6) NHXI_LOAD_Q_ROW(7)
        #undef NHXI_LOAD_Q_ROW
    }

    const int k_start = (sliding_window > 0 && pos_min + 1 > sliding_window)
                        ? ((pos_min + 1 - sliding_window) & ~15) : 0;
    const int k_end   = pos_last + 1;
    const int n_tiles = (k_end - k_start + 15) >> 4;

    uint4   kr = (uint4)(0u);
    ushort4 va = (ushort4)(0), vb = (ushort4)(0);
    global const char* kc = k_cache + hk * 128 + sg * 8;
    global const char* vc = v_cache + hk * 128 + vh * 64;

    #define NHXI_LOAD_K(TL) { \
        if ((TL) >= 0) { \
            const int _sl = (ring_cap > 0) ? ((TL) % ring_cap) : (TL); \
            const uint2 _k2 = vload2(0, (global const uint*)(kc + (ulong)(uint)_sl * kv_tok)); \
            const float _ks = k_scale[(ulong)(uint)_sl * (ulong)Hkv + (ulong)hk]; \
            kr = as_uint4(intel_convert_bfloat168_as_ushort8(convert_float8(as_char8(_k2)) * _ks)); \
        } else { kr = (uint4)(0u); } \
    }
    #define NHXI_LOAD_V(TL) { \
        const int _nta = sub_group_broadcast((TL), 2 * vp); \
        const int _ntb = sub_group_broadcast((TL), 2 * vp + 1); \
        if (_nta >= 0) { \
            const int _sa = (ring_cap > 0) ? (_nta % ring_cap) : _nta; \
            global const char* _pa = vc + (ulong)(uint)_sa * kv_tok; \
            const float _vsa = v_scale[(ulong)(uint)_sa * (ulong)Hkv + (ulong)hk]; \
            va = (ushort4)( \
                f32_to_bf16((float)_pa[0  + lane] * _vsa), \
                f32_to_bf16((float)_pa[16 + lane] * _vsa), \
                f32_to_bf16((float)_pa[32 + lane] * _vsa), \
                f32_to_bf16((float)_pa[48 + lane] * _vsa)); \
        } else { va = (ushort4)(0); } \
        if (_ntb >= 0) { \
            const int _sb = (ring_cap > 0) ? (_ntb % ring_cap) : _ntb; \
            global const char* _pb = vc + (ulong)(uint)_sb * kv_tok; \
            const float _vsb = v_scale[(ulong)(uint)_sb * (ulong)Hkv + (ulong)hk]; \
            vb = (ushort4)( \
                f32_to_bf16((float)_pb[0  + lane] * _vsb), \
                f32_to_bf16((float)_pb[16 + lane] * _vsb), \
                f32_to_bf16((float)_pb[32 + lane] * _vsb), \
                f32_to_bf16((float)_pb[48 + lane] * _vsb)); \
        } else { vb = (ushort4)(0); } \
    }
    #define NHXI_STORE_K(B) intel_sub_group_block_write4(k_slm + (B) * NHX_KT + sg * 64, kr);
    #define NHXI_STORE_V(B) { \
        local uint* _nvs = v_slm + (B) * NHX_VT + vh * 512 + vp * 16; \
        intel_sub_group_block_write(_nvs +   0, as_uint((ushort2)(va.s0, vb.s0))); \
        intel_sub_group_block_write(_nvs + 128, as_uint((ushort2)(va.s1, vb.s1))); \
        intel_sub_group_block_write(_nvs + 256, as_uint((ushort2)(va.s2, vb.s2))); \
        intel_sub_group_block_write(_nvs + 384, as_uint((ushort2)(va.s3, vb.s3))); \
    }
    #define NHXI_TILE(J, TOK, AM) { \
        const int _tk = k_start + ((J) << 4) + lane; \
        TOK = (_tk < k_end) ? _tk : -1; \
        if (sliding_window <= 0) { \
            AM = g4x_tile_mask_dense((k_start >> 4) + (J), TOK, pr, pos_min); \
        } else { \
            uint _m = 0u; \
            if (TOK >= 0) { \
                if (TOK <= pr.s0 && TOK + sliding_window > pr.s0) _m |= 1u; \
                if (TOK <= pr.s1 && TOK + sliding_window > pr.s1) _m |= 2u; \
                if (TOK <= pr.s2 && TOK + sliding_window > pr.s2) _m |= 4u; \
                if (TOK <= pr.s3 && TOK + sliding_window > pr.s3) _m |= 8u; \
                if (TOK <= pr.s4 && TOK + sliding_window > pr.s4) _m |= 16u; \
                if (TOK <= pr.s5 && TOK + sliding_window > pr.s5) _m |= 32u; \
                if (TOK <= pr.s6 && TOK + sliding_window > pr.s6) _m |= 64u; \
                if (TOK <= pr.s7 && TOK + sliding_window > pr.s7) _m |= 128u; \
            } \
            AM = _m; \
        } \
    }

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    NHXI_TILE(0, t0, am0);
    NHXI_TILE(1, t1, am1);
    NHXI_TILE(2, t2, am2);
    NHXI_TILE(3, t3, am3);
    NHXI_LOAD_K(t0); NHXI_STORE_K(0);
    NHXI_LOAD_K(t1); NHXI_STORE_K(1);
    NHXI_LOAD_V(t0); NHXI_STORE_V(0);
    NHXI_LOAD_K(t2);
    NHXI_LOAD_V(t1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = k_slm + cur * NHX_KT;
            #define NHXI_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            NHXI_QK(0) NHXI_QK(1) NHXI_QK(2) NHXI_QK(3) NHXI_QK(4) NHXI_QK(5) NHXI_QK(6) NHXI_QK(7)
            #undef NHXI_QK
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        NHXI_STORE_K(cur);
        NHXI_LOAD_K(t3);
        NHXI_STORE_V(cur ^ 1);
        NHXI_LOAD_V(t2);
        if (hvalid) {
            sc *= qk_scale;
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define NHXI_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                NHXI_MASK_ROW(0) NHXI_MASK_ROW(1) NHXI_MASK_ROW(2) NHXI_MASK_ROW(3)
                NHXI_MASK_ROW(4) NHXI_MASK_ROW(5) NHXI_MASK_ROW(6) NHXI_MASK_ROW(7)
                #undef NHXI_MASK_ROW
            }
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) |
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1));
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3));
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5));
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7));
                const float8 al = select((float8)(1.0f), native_exp2(m_max - nm), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2(sc - m_max);
            lp += p;
            const ushort8 ph = intel_convert_bfloat168_as_ushort8(p);
            const short8 pb = as_short8(ph);
            const short8 pl = as_short8(intel_convert_bfloat168_as_ushort8(p - as_float8(convert_uint8(ph) << 16)));
            local const uint* vb_ = v_slm + cur * NHX_VT;
            #define NHXI_PV(N) { const int8 _nvb = as_int8(intel_sub_group_block_read8(vb_ + 128 * N)); \
                o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, _nvb, o##N); \
                o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, _nvb, o##N); }
            NHXI_PV(0) NHXI_PV(1) NHXI_PV(2) NHXI_PV(3) NHXI_PV(4) NHXI_PV(5) NHXI_PV(6) NHXI_PV(7)
            #undef NHXI_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        NHXI_TILE(i + 4, t3, am3);
    }
    #undef NHXI_TILE
    #undef NHXI_STORE_V
    #undef NHXI_STORE_K
    #undef NHXI_LOAD_V
    #undef NHXI_LOAD_K

    if (hvalid) {
        #define NHXI_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _nl = sub_group_reduce_add(lp.s##R); \
            const float _ni = (_nl > 0.0f) ? (1.0f / _nl) : 0.0f; \
            intel_sub_group_block_write_us8(out_direct + ((long)(m0 + (R)) * Hq + hq) * 128, (ushort8)( \
                f32_to_bf16(o0.s##R * _ni), f32_to_bf16(o1.s##R * _ni), f32_to_bf16(o2.s##R * _ni), f32_to_bf16(o3.s##R * _ni), \
                f32_to_bf16(o4.s##R * _ni), f32_to_bf16(o5.s##R * _ni), f32_to_bf16(o6.s##R * _ni), f32_to_bf16(o7.s##R * _ni))); \
        }
        NHXI_STORE_ROW(0) NHXI_STORE_ROW(1) NHXI_STORE_ROW(2) NHXI_STORE_ROW(3)
        NHXI_STORE_ROW(4) NHXI_STORE_ROW(5) NHXI_STORE_ROW(6) NHXI_STORE_ROW(7)
        #undef NHXI_STORE_ROW
    }
}

// Gemma-4 E4B PLE projection on XMX for prefill (M > 8): out[m][n] = bf16(bf16(sum_k in[m][k] * W[n][k]) * scale),
// the rounding of gemma4_ple_project_bf16 with FP32 DPAS accumulation. Same tiling as lm_head_bf16_xmx_f32.
// Grid: (ceil(N / 128), ceil(M / 16), 1), Local: (64, 1, 1); K % 32 == 0, N % 32 == 0.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_ple_project_xmx_bf16(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global ushort*       restrict C, // [M, N] BF16
    const int M, const int N, const int K, const float scale
) {
    int sg = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int n0 = ((int)get_group_id(0) * 4 + sg) * 32;
    int m0 = (int)get_group_id(1) * 16;
    if (n0 >= N) return;

    int m = m0 + lane;
    bool m_valid = (m < M);

    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort wb[64];
        intel_sub_group_2d_block_read_16b_32r16x2c((global void*)W, K * 2, N, K * 2, (int2)(k0, n0), wb);
        int8 a0 = (int8)(0), a1 = (int8)(0);
        if (m_valid) {
            global const uint4* ap = (global const uint4*)(A + (long)m * K + k0);
            a0 = as_int8((uint8)(ap[0], ap[1]));
            a1 = as_int8((uint8)(ap[2], ap[3]));
        }
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[0])),  a0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[32])), a1, acc0);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[8])),  a0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[40])), a1, acc1);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[16])), a0, acc2);
        acc2 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[48])), a1, acc2);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[24])), a0, acc3);
        acc3 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &wb[56])), a1, acc3);
    }
    if (m_valid) {
        global ushort* crow = C + (long)m * N + n0;
        #define G4P_OUT(V) f32_to_bf16(bf16_to_f32(f32_to_bf16(V)) * scale)
        vstore8((ushort8)(G4P_OUT(acc0.s0), G4P_OUT(acc0.s1), G4P_OUT(acc0.s2), G4P_OUT(acc0.s3),
                          G4P_OUT(acc0.s4), G4P_OUT(acc0.s5), G4P_OUT(acc0.s6), G4P_OUT(acc0.s7)), 0, crow);
        vstore8((ushort8)(G4P_OUT(acc1.s0), G4P_OUT(acc1.s1), G4P_OUT(acc1.s2), G4P_OUT(acc1.s3),
                          G4P_OUT(acc1.s4), G4P_OUT(acc1.s5), G4P_OUT(acc1.s6), G4P_OUT(acc1.s7)), 1, crow);
        vstore8((ushort8)(G4P_OUT(acc2.s0), G4P_OUT(acc2.s1), G4P_OUT(acc2.s2), G4P_OUT(acc2.s3),
                          G4P_OUT(acc2.s4), G4P_OUT(acc2.s5), G4P_OUT(acc2.s6), G4P_OUT(acc2.s7)), 2, crow);
        vstore8((ushort8)(G4P_OUT(acc3.s0), G4P_OUT(acc3.s1), G4P_OUT(acc3.s2), G4P_OUT(acc3.s3),
                          G4P_OUT(acc3.s4), G4P_OUT(acc3.s5), G4P_OUT(acc3.s6), G4P_OUT(acc3.s7)), 3, crow);
        #undef G4P_OUT
    }
}

// =========================================================================
// Gemma-4 sliding-window XMX FlashAttention prefill, D = 256, BF16 ring KV [ring_cap, Hkv, 256].
// Same structure as gemma4_attn_prefill_xmx_d512: 32 SGs = 2 row groups x 4 GQA heads x 4 D-quarters
// of 64 dims; key t lives in ring slot t % ring_cap; row r sees keys pos_r - window + 1 .. pos_r.
// Grid: (ceil(M / 16), Hkv, ceil(gqa / 4)), Local: (512, 1, 1). SLM 64 KiB.
// =========================================================================
#define G4S_KT 2048  // k_slm dwords per tile: 128 dim pairs x 16 keys
#define G4S_VT 2048  // v_slm dwords per tile: 16 dim blocks x 8 key pairs x 16 dims
#define G4S_XT 4096  // x_slm floats per tile: 32 SGs x 8 rows x 16 keys

__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_attn_prefill_swa_xmx_d256(
    global const ushort* restrict q_in,       // [M, Hq, 256] BF16
    global const ushort* restrict k_cache,    // [ring_cap, Hkv, 256] BF16
    global const ushort* restrict v_cache,    // [ring_cap, Hkv, 256] BF16
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const float scale
) {
    local uint  k_slm[2 * G4S_KT] __attribute__((aligned(64)));   // 16 KiB
    local uint  v_slm[2 * G4S_VT] __attribute__((aligned(64)));   // 16 KiB
    local float x_slm[2 * G4S_XT] __attribute__((aligned(64)));   // 32 KiB

    const int wg_q   = (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int head_base = (int)get_group_id(2) * 4;
    const int sg     = (int)get_sub_group_id();         // 0..31
    const int lane   = (int)get_sub_group_local_id();   // 0..15
    const int rg     = sg >> 4;
    const int gqa_h  = (sg >> 2) & 3;
    const int dq     = sg & 3;                // D-quarter (64 dims)
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 16 + rg * 8;
    const int q_cnt  = clamp(M - m0, 0, 8);
    const ulong kv_tok = (ulong)Hkv * 256;
    const int vp     = sg & 7;                // V staging: key pair
    const int vh     = sg >> 3;               // V staging: quarter 0..3 (64 dims)
    const float LOG2E = 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int8 lo = pr - (int8)(window - 1);   // first visible key of each row
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;
    const int wg_first = positions[wg_q * 16];
    const int wg_last  = positions[min(M, wg_q * 16 + 16) - 1];
    const int k_begin  = max(0, wg_first - window + 1) & ~15;
    const int k_end    = wg_last + 1;
    const int n_tiles  = (k_end - k_begin + 15) >> 4;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    if (hvalid) {
        #define G4S_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort4 _gv = intel_sub_group_block_read_us4(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dq * 64); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s3) * scale); \
        }
        G4S_LOAD_Q_ROW(0) G4S_LOAD_Q_ROW(1) G4S_LOAD_Q_ROW(2) G4S_LOAD_Q_ROW(3)
        G4S_LOAD_Q_ROW(4) G4S_LOAD_Q_ROW(5) G4S_LOAD_Q_ROW(6) G4S_LOAD_Q_ROW(7)
        #undef G4S_LOAD_Q_ROW
    }

    // SG sg stages dim pairs 4*sg..4*sg+3 of the 16 keys of K, and key pair vp of quarter vh of V.
    uint4   kra = (uint4)(0u);
    ushort4 va0 = (ushort4)(0), vb0 = (ushort4)(0);
    global const ushort* kc = k_cache + hk * 256 + sg * 8;
    global const ushort* vc = v_cache + hk * 256 + vh * 64;
    #define G4S_SLOT(T) ((ulong)(uint)((T) % ring_cap) * kv_tok)
    #define G4S_LOAD_K(TL) { if ((TL) >= 0) kra = vload4(0, (global const uint*)(kc + G4S_SLOT(TL))); }
    #define G4S_LOAD_V(TL) { \
        const int _gta = sub_group_broadcast((TL), 2 * vp); \
        const int _gtb = sub_group_broadcast((TL), 2 * vp + 1); \
        va0 = (_gta >= 0) ? intel_sub_group_block_read_us4(vc + G4S_SLOT(_gta)) : (ushort4)(0); \
        vb0 = (_gtb >= 0) ? intel_sub_group_block_read_us4(vc + G4S_SLOT(_gtb)) : (ushort4)(0); \
    }
    #define G4S_STORE_K(B) { intel_sub_group_block_write4(k_slm + (B) * G4S_KT + sg * 64, kra); }
    #define G4S_STORE_V(B) { \
        local uint* _gvs = v_slm + (B) * G4S_VT + vh * 512 + vp * 16; \
        intel_sub_group_block_write(_gvs +   0, as_uint((ushort2)(va0.s0, vb0.s0))); \
        intel_sub_group_block_write(_gvs + 128, as_uint((ushort2)(va0.s1, vb0.s1))); \
        intel_sub_group_block_write(_gvs + 256, as_uint((ushort2)(va0.s2, vb0.s2))); \
        intel_sub_group_block_write(_gvs + 384, as_uint((ushort2)(va0.s3, vb0.s3))); \
    }
    // Tile J holds keys k_begin + 16 J + lane; bit r of the mask = row r sees that key.
    #define G4S_TILE(J, TOK, AM) { \
        const int _gt = k_begin + (J) * 16 + lane; \
        TOK = (_gt < k_end) ? _gt : -1; \
        AM = (TOK < 0) ? 0u : \
             ((uint)(TOK <= pr.s0 && TOK >= lo.s0)        | ((uint)(TOK <= pr.s1 && TOK >= lo.s1) << 1) | \
              ((uint)(TOK <= pr.s2 && TOK >= lo.s2) << 2) | ((uint)(TOK <= pr.s3 && TOK >= lo.s3) << 3) | \
              ((uint)(TOK <= pr.s4 && TOK >= lo.s4) << 4) | ((uint)(TOK <= pr.s5 && TOK >= lo.s5) << 5) | \
              ((uint)(TOK <= pr.s6 && TOK >= lo.s6) << 6) | ((uint)(TOK <= pr.s7 && TOK >= lo.s7) << 7)); \
    }

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    G4S_TILE(0, t0, am0);
    G4S_TILE(1, t1, am1);
    G4S_TILE(2, t2, am2);
    G4S_TILE(3, t3, am3);
    G4S_LOAD_K(t0); G4S_STORE_K(0);
    G4S_LOAD_K(t1); G4S_STORE_K(1);
    G4S_LOAD_V(t0); G4S_STORE_V(0);
    G4S_LOAD_K(t2);
    G4S_LOAD_V(t1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint* kqp = k_slm + 512 * dq;
    local const uint* vqp = v_slm + 512 * dq;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg & ~3) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * G4S_KT;
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 256)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 384)), sc);
            intel_sub_group_block_write8(xwp + cur * G4S_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        G4S_STORE_K(cur);            // tile i+2
        G4S_LOAD_K(t3);              // tile i+3
        G4S_STORE_V(cur ^ 1);        // tile i+1
        G4S_LOAD_V(t2);              // tile i+2
        if (hvalid) {
            local const uint* xr = xrp + cur * G4S_XT;
            const float8 p0 = as_float8(intel_sub_group_block_read8(xr));
            const float8 p1 = as_float8(intel_sub_group_block_read8(xr + 128));
            const float8 p2 = as_float8(intel_sub_group_block_read8(xr + 256));
            const float8 p3 = as_float8(intel_sub_group_block_read8(xr + 384));
            sc = (p0 + p1) + (p2 + p3);
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define G4S_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                G4S_MASK_ROW(0) G4S_MASK_ROW(1) G4S_MASK_ROW(2) G4S_MASK_ROW(3)
                G4S_MASK_ROW(4) G4S_MASK_ROW(5) G4S_MASK_ROW(6) G4S_MASK_ROW(7)
                #undef G4S_MASK_ROW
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
            local const uint* vb_ = vqp + cur * G4S_VT;
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 256)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 384)), o3);
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        G4S_TILE(i + 4, t3, am3);
    }
    #undef G4S_TILE
    #undef G4S_STORE_V
    #undef G4S_STORE_K
    #undef G4S_LOAD_V
    #undef G4S_LOAD_K
    #undef G4S_SLOT

    if (hvalid) {
        #define G4S_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _gl = sub_group_reduce_add(lp.s##R); \
            const float _gi = (_gl > 0.0f) ? (1.0f / _gl) : 0.0f; \
            intel_sub_group_block_write_us4(out_direct + ((long)(m0 + (R)) * Hq + hq) * 256 + dq * 64, (ushort4)( \
                f32_to_bf16(o0.s##R * _gi), f32_to_bf16(o1.s##R * _gi), f32_to_bf16(o2.s##R * _gi), f32_to_bf16(o3.s##R * _gi))); \
        }
        G4S_STORE_ROW(0) G4S_STORE_ROW(1) G4S_STORE_ROW(2) G4S_STORE_ROW(3)
        G4S_STORE_ROW(4) G4S_STORE_ROW(5) G4S_STORE_ROW(6) G4S_STORE_ROW(7)
        #undef G4S_STORE_ROW
    }
}

// =========================================================================
// Dense causal GQA XMX FlashAttention prefill, D = 256, BF16 KV [max_seq, Hkv, 256].
// Used by LlamaDenseEngine when head_dim == 256 (replaces scalar attn_prefill_gqa_bf16_d256, ~8x-12x).
// Grid: (ceil(M / 16), Hkv, ceil(gqa / 4)), Local: (512, 1, 1) = 32 SGs. SLM 64 KiB.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void attn_prefill_gqa_xmx_d256(
    global const ushort* restrict q_in,       // [M, Hq, 256] BF16
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 256] BF16
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 256] BF16
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256]
    const int M,
    const int Hq,
    const int Hkv,
    const float scale
) {
    local uint  k_slm[2 * G4S_KT] __attribute__((aligned(64)));
    local uint  v_slm[2 * G4S_VT] __attribute__((aligned(64)));
    local float x_slm[2 * G4S_XT] __attribute__((aligned(64)));

    const int wg_q      = (int)get_group_id(0);
    const int hk        = (int)get_group_id(1);
    const int head_base = (int)get_group_id(2) * 4;
    const int sg        = (int)get_sub_group_id();
    const int lane      = (int)get_sub_group_local_id();
    const int rg        = sg >> 4;
    const int gqa_h     = (sg >> 2) & 3;
    const int dq        = sg & 3;
    const int gqa_n     = Hq / Hkv;
    const int hvalid    = (head_base + gqa_h) < gqa_n;
    const int hq        = hk * gqa_n + head_base + gqa_h;
    const int m0        = wg_q * 16 + rg * 8;
    const int q_cnt     = clamp(M - m0, 0, 8);
    const ulong kv_tok  = (ulong)Hkv * 256;
    const int vp        = sg & 7;
    const int vh        = sg >> 3;
    const float LOG2E   = 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;
    const int wg_last  = positions[min(M, wg_q * 16 + 16) - 1];
    const int pos_min  = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const int k_end    = wg_last + 1;
    const int n_tiles  = (k_end + 15) >> 4;

    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    if (hvalid) {
        #define LD256_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort4 _gv = intel_sub_group_block_read_us4(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dq * 64); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s3) * scale); \
        }
        LD256_LOAD_Q_ROW(0) LD256_LOAD_Q_ROW(1) LD256_LOAD_Q_ROW(2) LD256_LOAD_Q_ROW(3)
        LD256_LOAD_Q_ROW(4) LD256_LOAD_Q_ROW(5) LD256_LOAD_Q_ROW(6) LD256_LOAD_Q_ROW(7)
        #undef LD256_LOAD_Q_ROW
    }

    uint4   kra = (uint4)(0u);
    ushort4 va0 = (ushort4)(0), vb0 = (ushort4)(0);
    global const ushort* kc = k_cache + hk * 256 + sg * 8;
    global const ushort* vc = v_cache + hk * 256 + vh * 64;
    #define LD256_LOAD_K(TL) { if ((TL) >= 0) kra = vload4(0, (global const uint*)(kc + (ulong)(uint)(TL) * kv_tok)); }
    #define LD256_LOAD_V(TL) { \
        const int _gta = sub_group_broadcast((TL), 2 * vp); \
        const int _gtb = sub_group_broadcast((TL), 2 * vp + 1); \
        va0 = (_gta >= 0) ? intel_sub_group_block_read_us4(vc + (ulong)(uint)_gta * kv_tok) : (ushort4)(0); \
        vb0 = (_gtb >= 0) ? intel_sub_group_block_read_us4(vc + (ulong)(uint)_gtb * kv_tok) : (ushort4)(0); \
    }
    #define LD256_STORE_K(B) { intel_sub_group_block_write4(k_slm + (B) * G4S_KT + sg * 64, kra); }
    #define LD256_STORE_V(B) { \
        local uint* _gvs = v_slm + (B) * G4S_VT + vh * 512 + vp * 16; \
        intel_sub_group_block_write(_gvs +   0, as_uint((ushort2)(va0.s0, vb0.s0))); \
        intel_sub_group_block_write(_gvs + 128, as_uint((ushort2)(va0.s1, vb0.s1))); \
        intel_sub_group_block_write(_gvs + 256, as_uint((ushort2)(va0.s2, vb0.s2))); \
        intel_sub_group_block_write(_gvs + 384, as_uint((ushort2)(va0.s3, vb0.s3))); \
    }
    #define LD256_TILE(J, TOK, AM) { \
        TOK = g4x_tile_token_dense((J), lane, k_end); \
        AM  = g4x_tile_mask_dense((J), TOK, pr, pos_min); \
    }

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    LD256_TILE(0, t0, am0); LD256_TILE(1, t1, am1); LD256_TILE(2, t2, am2); LD256_TILE(3, t3, am3);
    LD256_LOAD_K(t0); LD256_STORE_K(0);
    LD256_LOAD_K(t1); LD256_STORE_K(1);
    LD256_LOAD_V(t0); LD256_STORE_V(0);
    LD256_LOAD_K(t2);
    LD256_LOAD_V(t1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint* kqp = k_slm + 512 * dq;
    local const uint* vqp = v_slm + 512 * dq;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg & ~3) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * G4S_KT;
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 256)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 384)), sc);
            intel_sub_group_block_write8(xwp + cur * G4S_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        LD256_STORE_K(cur);
        LD256_LOAD_K(t3);
        LD256_STORE_V(cur ^ 1);
        LD256_LOAD_V(t2);
        if (hvalid) {
            local const uint* xr = xrp + cur * G4S_XT;
            const float8 p0 = as_float8(intel_sub_group_block_read8(xr));
            const float8 p1 = as_float8(intel_sub_group_block_read8(xr + 128));
            const float8 p2 = as_float8(intel_sub_group_block_read8(xr + 256));
            const float8 p3 = as_float8(intel_sub_group_block_read8(xr + 384));
            sc = (p0 + p1) + (p2 + p3);
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define LD256_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                LD256_MASK_ROW(0) LD256_MASK_ROW(1) LD256_MASK_ROW(2) LD256_MASK_ROW(3)
                LD256_MASK_ROW(4) LD256_MASK_ROW(5) LD256_MASK_ROW(6) LD256_MASK_ROW(7)
                #undef LD256_MASK_ROW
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
            local const uint* vb_ = vqp + cur * G4S_VT;
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 256)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 384)), o3);
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        LD256_TILE(i + 4, t3, am3);
    }
    #undef LD256_TILE
    #undef LD256_STORE_V
    #undef LD256_STORE_K
    #undef LD256_LOAD_V
    #undef LD256_LOAD_K

    if (hvalid) {
        #define LD256_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _gl = sub_group_reduce_add(lp.s##R); \
            const float _gi = (_gl > 0.0f) ? (1.0f / _gl) : 0.0f; \
            intel_sub_group_block_write_us4(out_direct + ((long)(m0 + (R)) * Hq + hq) * 256 + dq * 64, (ushort4)( \
                f32_to_bf16(o0.s##R * _gi), f32_to_bf16(o1.s##R * _gi), f32_to_bf16(o2.s##R * _gi), f32_to_bf16(o3.s##R * _gi))); \
        }
        LD256_STORE_ROW(0) LD256_STORE_ROW(1) LD256_STORE_ROW(2) LD256_STORE_ROW(3)
        LD256_STORE_ROW(4) LD256_STORE_ROW(5) LD256_STORE_ROW(6) LD256_STORE_ROW(7)
        #undef LD256_STORE_ROW
    }
}

// =========================================================================
// Gemma-4 full-attention XMX decode / verify, D = 512, BF16 KV [max_seq, Hkv, 512], split-K.
// Work group sp covers the fixed key block [sp * split_len, (sp + 1) * split_len) for all M <= 8 rows
// (one K/V read for every verify row). Block bounds depend only on key positions and every row's
// arithmetic is independent of the other rows, so a row gives the same result alone (M = 1) or in a
// verify batch. Body: gemma4_attn_prefill_xmx_d512 with one row group (16 SGs = 4 GQA heads x 4
// D-quarters); attn_gqa_bf16_stage2 combines the blocks.
// Grid: (num_splits, Hkv, ceil(gqa / 4)), Local: (256, 1, 1). SLM 80 KiB.
// =========================================================================
#define G4D_KT 4096
#define G4D_VT 4096
#define G4D_XT 2048

// DG2/Xe1: SLM 80 KiB > the 64 KiB per-workgroup limit; excluded for acm_g10 (Gemma-4 D=512 only).
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_attn_decode_xmx_d512(
    global const ushort* restrict q_in,       // [M, Hq, 512] BF16
    global const ushort* restrict k_cache,    // [max_seq, Hkv, 512] BF16
    global const ushort* restrict v_cache,    // [max_seq, Hkv, 512] BF16
    global const int*    restrict positions,  // [M]
    global float*        restrict mid_o,      // [M, Hq, num_splits, 512] unnormalized partial O
    global float*        restrict mid_ml,     // [M, Hq, num_splits, 2] (running max, sum)
    const int M,
    const int Hq,
    const int Hkv,
    const int num_splits,
    const int split_len,
    const float scale
) {
    local uint  k_slm[2 * G4D_KT] __attribute__((aligned(64)));   // 32 KiB
    local uint  v_slm[2 * G4D_VT] __attribute__((aligned(64)));   // 32 KiB
    local float x_slm[2 * G4D_XT] __attribute__((aligned(64)));   // 16 KiB

    const int sp     = (int)get_group_id(0);    // key block [sp * split_len, (sp + 1) * split_len)
    const int hk     = (int)get_group_id(1);
    const int head_base = (int)get_group_id(2) * 4;
    const int sg     = (int)get_sub_group_id();         // 0..15
    const int lane   = (int)get_sub_group_local_id();   // 0..15
    const int gqa_h  = sg >> 2;               // 0..3
    const int dq     = sg & 3;                // D-quarter
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = 0;
    const int q_cnt  = min(8, M);
    const ulong kv_tok = (ulong)Hkv * 512;    // ushorts per token
    const int vp     = sg & 7;                // V staging: key pair (keys 2vp, 2vp+1)
    const int vh     = sg >> 3;               // V staging: quarters vh and vh + 2
    const float LOG2E = 1.4426950408889634f;

    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last  = sub_group_broadcast(pos_l, q_cnt - 1);
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu;

    // Q (8 rows x this SG's quarter) as 8 DPAS A operands: qKK.sR = bf16(Q[R][128*dq + 16*KK + lane] * scale).
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define G4D_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _gv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 512 + dq * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s3) * scale); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s4) * scale); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s5) * scale); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s6) * scale); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_gv.s7) * scale); \
        }
        G4D_LOAD_Q_ROW(0) G4D_LOAD_Q_ROW(1) G4D_LOAD_Q_ROW(2) G4D_LOAD_Q_ROW(3)
        G4D_LOAD_Q_ROW(4) G4D_LOAD_Q_ROW(5) G4D_LOAD_Q_ROW(6) G4D_LOAD_Q_ROW(7)
        #undef G4D_LOAD_Q_ROW
    }

    const int k_lo    = sp * split_len;
    const int k_end   = min(k_lo + split_len, pos_last + 1);
    if (k_lo > pos_last) {
        // No row reaches this block: an empty partial (l = 0) that stage 2 skips.
        if (hvalid && dq == 0 && lane < q_cnt) {
            const long ml = (((long)lane * Hq + hq) * num_splits + sp) * 2;
            mid_ml[ml] = -1e30f; mid_ml[ml + 1] = 0.0f;
        }
        return;
    }
    const int n_tiles = (k_end - k_lo + 15) >> 4;

    // SG sg stages dim pairs 16*sg..16*sg+15 of all 16 keys of K (lane = key), and key pair vp of
    // quarters vh and vh + 2 of V.
    uint8   kra = (uint8)(0u), krb = (uint8)(0u);
    ushort8 va0 = (ushort8)(0), vb0 = (ushort8)(0), va1 = (ushort8)(0), vb1 = (ushort8)(0);
    global const ushort* kc = k_cache + hk * 512 + sg * 32;
    global const ushort* vc = v_cache + hk * 512;
    #define G4D_LOAD_K(TL) { \
        if ((TL) >= 0) { \
            global const uint* _gkp = (global const uint*)(kc + (ulong)(uint)(TL) * kv_tok); \
            kra = vload8(0, _gkp); krb = vload8(1, _gkp); \
        } \
    }
    #define G4D_LOAD_V(TL) { \
        const int _gta = sub_group_broadcast((TL), 2 * vp); \
        const int _gtb = sub_group_broadcast((TL), 2 * vp + 1); \
        va0 = (_gta >= 0) ? intel_sub_group_block_read_us8(vc + (ulong)(uint)_gta * kv_tok + vh * 128) : (ushort8)(0); \
        vb0 = (_gtb >= 0) ? intel_sub_group_block_read_us8(vc + (ulong)(uint)_gtb * kv_tok + vh * 128) : (ushort8)(0); \
        va1 = (_gta >= 0) ? intel_sub_group_block_read_us8(vc + (ulong)(uint)_gta * kv_tok + (vh + 2) * 128) : (ushort8)(0); \
        vb1 = (_gtb >= 0) ? intel_sub_group_block_read_us8(vc + (ulong)(uint)_gtb * kv_tok + (vh + 2) * 128) : (ushort8)(0); \
    }
    #define G4D_STORE_K(B) { \
        local uint* _dks = k_slm + (B) * G4D_KT + sg * 256; \
        intel_sub_group_block_write8(_dks, kra); \
        intel_sub_group_block_write8(_dks + 128, krb); \
    }
    #define G4D_STORE_V1(B, QD, A_, B_) { \
        local uint* _dvs = v_slm + (B) * G4D_VT + (QD) * 1024 + vp * 16; \
        intel_sub_group_block_write(_dvs +   0, as_uint((ushort2)(A_.s0, B_.s0))); \
        intel_sub_group_block_write(_dvs + 128, as_uint((ushort2)(A_.s1, B_.s1))); \
        intel_sub_group_block_write(_dvs + 256, as_uint((ushort2)(A_.s2, B_.s2))); \
        intel_sub_group_block_write(_dvs + 384, as_uint((ushort2)(A_.s3, B_.s3))); \
        intel_sub_group_block_write(_dvs + 512, as_uint((ushort2)(A_.s4, B_.s4))); \
        intel_sub_group_block_write(_dvs + 640, as_uint((ushort2)(A_.s5, B_.s5))); \
        intel_sub_group_block_write(_dvs + 768, as_uint((ushort2)(A_.s6, B_.s6))); \
        intel_sub_group_block_write(_dvs + 896, as_uint((ushort2)(A_.s7, B_.s7))); \
    }
    #define G4D_STORE_V(B) { G4D_STORE_V1(B, vh, va0, vb0) G4D_STORE_V1(B, vh + 2, va1, vb1) }
    #define G4D_TILE(J, TOK, AM) { \
        const int _gt = k_lo + (J) * 16 + lane; \
        TOK = (_gt < k_end) ? _gt : -1; \
        AM  = (TOK < 0) ? 0u : ((k_lo + (J) * 16 + 15 <= pos_min) ? 0xFFu : \
              ((uint)(TOK <= pr.s0)        | ((uint)(TOK <= pr.s1) << 1) | ((uint)(TOK <= pr.s2) << 2) | \
               ((uint)(TOK <= pr.s3) << 3) | ((uint)(TOK <= pr.s4) << 4) | ((uint)(TOK <= pr.s5) << 5) | \
               ((uint)(TOK <= pr.s6) << 6) | ((uint)(TOK <= pr.s7) << 7))); \
    }

    int t0, t1, t2, t3;
    uint am0, am1, am2, am3;
    G4D_TILE(0, t0, am0);
    G4D_TILE(1, t1, am1);
    G4D_TILE(2, t2, am2);
    G4D_TILE(3, t3, am3);
    G4D_LOAD_K(t0); G4D_STORE_K(0);
    G4D_LOAD_K(t1); G4D_STORE_K(1);
    G4D_LOAD_V(t0); G4D_STORE_V(0);
    G4D_LOAD_K(t2);
    G4D_LOAD_V(t1);
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint* kqp = k_slm + 1024 * dq;
    local const uint* vqp = v_slm + 1024 * dq;
    local uint*       xwp = (local uint*)(x_slm + sg * 128);
    local const uint* xrp = (local const uint*)(x_slm + (sg & ~3) * 128);

    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * G4D_KT;
            #define G4D_QK(N) sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q##N, as_int8(intel_sub_group_block_read8(kb + 128 * N)), sc);
            G4D_QK(0) G4D_QK(1) G4D_QK(2) G4D_QK(3) G4D_QK(4) G4D_QK(5) G4D_QK(6) G4D_QK(7)
            #undef G4D_QK
            intel_sub_group_block_write8(xwp + cur * G4D_XT, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        G4D_STORE_K(cur);            // tile i+2
        G4D_LOAD_K(t3);              // tile i+3
        G4D_STORE_V(cur ^ 1);        // tile i+1
        G4D_LOAD_V(t2);              // tile i+2
        if (hvalid) {
            local const uint* xr = xrp + cur * G4D_XT;
            const float8 p0 = as_float8(intel_sub_group_block_read8(xr));
            const float8 p1 = as_float8(intel_sub_group_block_read8(xr + 128));
            const float8 p2 = as_float8(intel_sub_group_block_read8(xr + 256));
            const float8 p3 = as_float8(intel_sub_group_block_read8(xr + 384));
            sc = (p0 + p1) + (p2 + p3);
            if (sub_group_ballot((am0 | inv_rows) != 0xFFu).x != 0u) {
                #define G4D_MASK_ROW(R) sc.s##R = ((am0 >> (R)) & 1u) ? sc.s##R : -1e30f;
                G4D_MASK_ROW(0) G4D_MASK_ROW(1) G4D_MASK_ROW(2) G4D_MASK_ROW(3)
                G4D_MASK_ROW(4) G4D_MASK_ROW(5) G4D_MASK_ROW(6) G4D_MASK_ROW(7)
                #undef G4D_MASK_ROW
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
            local const uint* vb_ = vqp + cur * G4D_VT;
            #define G4D_PV(N) o##N = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * N)), o##N);
            G4D_PV(0) G4D_PV(1) G4D_PV(2) G4D_PV(3) G4D_PV(4) G4D_PV(5) G4D_PV(6) G4D_PV(7)
            #undef G4D_PV
        }
        am0 = am1; am1 = am2; am2 = am3;
        t2 = t3;
        G4D_TILE(i + 4, t3, am3);
    }
    #undef G4D_TILE
    #undef G4D_STORE_V
    #undef G4D_STORE_V1
    #undef G4D_STORE_K
    #undef G4D_LOAD_V
    #undef G4D_LOAD_K

    if (hvalid) {
        // Partial results of this key block, per row: O unnormalized, max and sum (combined by attn_gqa_bf16_stage2).
        #define G4D_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _gl = sub_group_reduce_add(lp.s##R); \
            global float* _go = mid_o + (((long)(R) * Hq + hq) * num_splits + sp) * 512 + dq * 128 + lane; \
            _go[0]  = o0.s##R; _go[16] = o1.s##R; _go[32] = o2.s##R; _go[48]  = o3.s##R; \
            _go[64] = o4.s##R; _go[80] = o5.s##R; _go[96] = o6.s##R; _go[112] = o7.s##R; \
            if (dq == 0 && lane == 0) { \
                const long _gm = (((long)(R) * Hq + hq) * num_splits + sp) * 2; \
                mid_ml[_gm] = (_gl > 0.0f) ? m_max.s##R : -1e30f; mid_ml[_gm + 1] = _gl; \
            } \
        }
        G4D_STORE_ROW(0) G4D_STORE_ROW(1) G4D_STORE_ROW(2) G4D_STORE_ROW(3)
        G4D_STORE_ROW(4) G4D_STORE_ROW(5) G4D_STORE_ROW(6) G4D_STORE_ROW(7)
        #undef G4D_STORE_ROW
    }
}
#endif // !XE_TARGET_DG2 (gemma4_attn_decode_xmx_d512: 80 KiB SLM)

// =========================================================================
// Gemma-4 E4B decode / verify fusions (W4A8 linear path, one work group per row, Local: (256, 1, 1)).
// Each kernel writes the BF16-rounded row a separate kernel would have written to local memory and quantizes it
// like fused_fwht128_actq16: two INT8 digit rows per input row (hi at 2m, lo at 2m+1) and Sx[m].
// =========================================================================
inline void g4_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; j++) { float o = sub_group_shuffle_xor(v[j], 1); v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j++) { float o = sub_group_shuffle_xor(v[j], 2); v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j++) { float o = sub_group_shuffle_xor(v[j], 4); v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j++) { float o = sub_group_shuffle_xor(v[j], 8); v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o); }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) { float a = v[j], b = v[j + 1]; v[j] = a + b; v[j + 1] = a - b; }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    const float inv_s = 0.088388347648f; // 1 / sqrt(128)
    #pragma unroll
    for (int j = 0; j < 4; j++) { float a = v[j], b = v[j + 4]; v[j] = (a + b) * inv_s; v[j + 4] = (a - b) * inv_s; }
}

// Quantize row buf[0..K) (K % 128 == 0) as fused_fwht128_actq16. Ends with all work items past a barrier.
inline void g4_actq16_from_local(local const float* buf, global const char* signs, global char* X_i8,
                                 global float* Sx, local float* sg_max, const int m, const int K) {
    const int lid = (int)get_local_id(0), sg = lid >> 4, lane = lid & 15;
    const int nblocks = K >> 7;
    float local_max = 0.0f;
    for (int blk = sg; blk < nblocks; blk += 16) {
        const int base = blk << 7;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) { const int idx = base + j * 16 + lane; v[j] = buf[idx] * (float)signs[idx]; }
        g4_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; j++) local_max = fmax(local_max, fabs(v[j]));
    }
    const float sgm = sub_group_reduce_max(local_max);
    if (lane == 0) sg_max[sg] = sgm;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rmax = sub_group_reduce_max(sg_max[lane]);
    const float scale = (rmax > 1e-30f) ? (rmax / 32639.0f) : 0.0f;
    const float inv_scale = (rmax > 1e-30f) ? (32639.0f / rmax) : 0.0f;
    if (lid == 0) Sx[m] = scale;
    global char* row_hi = X_i8 + (long)(2 * m) * K;
    global char* row_lo = X_i8 + (long)(2 * m + 1) * K;
    for (int blk = sg; blk < nblocks; blk += 16) {
        const int base = blk << 7;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) { const int idx = base + j * 16 + lane; v[j] = buf[idx] * (float)signs[idx]; }
        g4_fwht128_sg16(v, lane);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int idx = base + j * 16 + lane;
            const int xq = (int)clamp(rint(v[j] * inv_scale), -32639.0f, 32639.0f);
            const int hi = ((xq + 32896) >> 8) - 128;
            row_hi[idx] = (char)hi;
            row_lo[idx] = (char)(xq - hi * 256);
        }
    }
}

#define G4_FUSE_NPT 16   // row elements per work item (H <= 4096)

// Sum of squares reduced like rmsnorm_bf16 (per-item FMA chain in i order, sub-group, then work group) -> inv_rms.
inline float g4_inv_rms(const float v[G4_FUSE_NPT], local float* sg_sums, const int H, const float eps) {
    const int lid = (int)get_local_id(0), sg = lid >> 4, lane = lid & 15;
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < G4_FUSE_NPT; ++k) if (lid + k * 256 < H) sum_sq = fma(v[k], v[k], sum_sq);
    sum_sq = sub_group_reduce_add(sum_sq);
    if (lane == 0) sg_sums[sg] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)H + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float r = sg_sums[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}

#define G4_FUSE_MAX_H 4096

// rmsnorm_bf16(x, w) -> actq16. Grid: (M, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_rmsnorm_actq16(
    global const ushort* restrict x, global const ushort* restrict w,
    global const char* restrict signs, global char* restrict X_i8, global float* restrict Sx,
    const int H, const float eps
) {
    local float buf[G4_FUSE_MAX_H];
    local float sg_sums[16];
    const int m = (int)get_group_id(0), lid = (int)get_local_id(0);
    global const ushort* xr = x + (long)m * H;
    float xv[G4_FUSE_NPT], wv[G4_FUSE_NPT];
    #pragma unroll
    for (int k = 0; k < G4_FUSE_NPT; ++k) {
        const int i = lid + k * 256;
        xv[k] = (i < H) ? bf16_to_f32(xr[i]) : 0.0f;
        wv[k] = (i < H) ? bf16_to_f32(w[i]) : 0.0f;
    }
    const float inv_rms = g4_inv_rms(xv, sg_sums, H, eps);
    #pragma unroll
    for (int k = 0; k < G4_FUSE_NPT; ++k) {
        const int i = lid + k * 256;
        if (i < H) buf[i] = bf16_to_f32(f32_to_bf16(xv[k] * inv_rms * wv[k]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    g4_actq16_from_local(buf, signs, X_i8, Sx, sg_sums, m, H);
}

// hidden = residual step (rmsnorm_add_bf16, or gemma4_dense_post_ffn_bf16 when use_scalar), written to `hidden`;
// then rmsnorm_bf16(hidden, w_next) -> actq16. Grid: (M, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void gemma4_add_rmsnorm_actq16(
    global const ushort* restrict x, global const ushort* restrict w_res, global ushort* hidden,
    global const ushort* restrict layer_scalar, const int use_scalar, global const ushort* restrict w_next,
    global const char* restrict signs, global char* restrict X_i8, global float* restrict Sx,
    const int H, const float eps
) {
    local float buf[G4_FUSE_MAX_H];
    local float sg_sums[16];
    const int m = (int)get_group_id(0), lid = (int)get_local_id(0);
    global const ushort* xr = x + (long)m * H;
    global ushort* hr = hidden + (long)m * H;
    float xv[G4_FUSE_NPT], wv[G4_FUSE_NPT], rv[G4_FUSE_NPT], nv[G4_FUSE_NPT];
    #pragma unroll
    for (int k = 0; k < G4_FUSE_NPT; ++k) {
        const int i = lid + k * 256;
        const bool ok = i < H;
        xv[k] = ok ? bf16_to_f32(xr[i]) : 0.0f;
        wv[k] = ok ? bf16_to_f32(w_res[i]) : 0.0f;
        rv[k] = ok ? bf16_to_f32(hr[i]) : 0.0f;
        nv[k] = ok ? bf16_to_f32(w_next[i]) : 0.0f;
    }
    const float lscale = use_scalar ? bf16_to_f32(layer_scalar[0]) : 1.0f;
    const float inv = g4_inv_rms(xv, sg_sums, H, eps);
    #pragma unroll
    for (int k = 0; k < G4_FUSE_NPT; ++k) {
        const int i = lid + k * 256;
        ushort h;
        if (use_scalar) {
            const float pn = bf16_to_f32(f32_to_bf16(xv[k] * inv * wv[k]));
            const float added = bf16_to_f32(f32_to_bf16(pn + rv[k]));
            h = f32_to_bf16(added * lscale);
        } else {
            const ushort normed = f32_to_bf16(xv[k] * inv * wv[k]);
            h = f32_to_bf16(bf16_to_f32(normed) + rv[k]);
        }
        if (i < H) hr[i] = h;
        rv[k] = bf16_to_f32(h);
    }
    const float inv2 = g4_inv_rms(rv, sg_sums, H, eps);
    #pragma unroll
    for (int k = 0; k < G4_FUSE_NPT; ++k) {
        const int i = lid + k * 256;
        if (i < H) buf[i] = bf16_to_f32(f32_to_bf16(rv[k] * inv2 * nv[k]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    g4_actq16_from_local(buf, signs, X_i8, Sx, sg_sums, m, H);
}

// Gemma-4 E4B split-KV stage 2: attn_gqa_bf16_stage2 with the loads issued 8 splits ahead of the arithmetic
// (latency-bound otherwise); the FMA order is unchanged, so results are identical.
kernel void gemma4_attn_stage2(
    global const float* restrict mid_o,
    global const float* restrict mid_ml,
    global ushort* restrict out,
    const int Hq,
    const int D,
    const int num_splits
) {
    int hq = (int)get_group_id(0);
    int m  = (int)get_group_id(1);
    int lid = (int)get_local_id(0);
    int d_iters = D >> 8;

    long ml_base = ((long)m * Hq + hq) * num_splits * 2;
    global const float2* ml2 = (global const float2*)(mid_ml + ml_base);
    float global_m = -1e30f;
    for (int s0 = 0; s0 < num_splits; s0 += 8) {
        float2 v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = (s0 + j < num_splits) ? ml2[s0 + j] : (float2)(-1e30f, 0.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (v[j].y > 0.0f) global_m = fmax(global_m, v[j].x);
    }
    float total_l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    long o_base = ((long)m * Hq + hq) * num_splits * D;
    for (int s0 = 0; s0 < num_splits; s0 += 8) {
        float2 v[8];
        float a[8], b[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int s = s0 + j;
            const bool ok = s < num_splits;
            v[j] = ok ? ml2[s] : (float2)(-1e30f, 0.0f);
            const long off = o_base + (long)(ok ? s : 0) * D;
            a[j] = mid_o[off + lid];
            b[j] = (d_iters > 1) ? mid_o[off + lid + 256] : 0.0f;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (v[j].y > 0.0f) {
                float w = exp(v[j].x - global_m);
                total_l = fma(v[j].y, w, total_l);
                acc0 = fma(a[j], w, acc0);
                if (d_iters > 1) acc1 = fma(b[j], w, acc1);
            }
        }
    }
    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    global ushort* dst = out + ((long)m * Hq + hq) * D;
    dst[lid] = f32_to_bf16(acc0 * inv_l);
    if (d_iters > 1) dst[lid + 256] = f32_to_bf16(acc1 * inv_l);
}

// ============================================================================
// NemotronH (nemotron_h) decode kernels: Mamba-2 mixer step, gated group RMSNorm, relu^2, sigmoid top-k router.
// Math: src/nemotron_h_ref.hpp. One token per launch for the recurrent kernels (state advances once per call).
// ============================================================================

// Causal depthwise conv (kernel K, left history K-1 rows in `state`, oldest first) + bias + SiLU, one token:
//   out[c] = bf16(silu(b[c] + sum_{j<K-1} w[c][j] * state[j][c] + w[c][K-1] * x[c])); then state shifts by one row.
// Grid: (ceil(C / 256), 1, 1), Local: (256, 1, 1)
kernel void nh_mamba_conv_silu_step_bf16(
    global const ushort* restrict x,      // [C] BF16 (the xBC slice of in_proj's output)
    global ushort*       restrict state,  // [K-1, C] BF16
    global const ushort* restrict w,      // [C, K] BF16
    global const ushort* restrict bias,   // [C] BF16
    global ushort*       restrict out,    // [C] BF16
    const int C,
    const int K
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    const float xv = bf16_to_f32(x[c]);
    float acc = bf16_to_f32(bias[c]);
    for (int j = 0; j < K - 1; ++j) acc = fma(bf16_to_f32(w[(long)c * K + j]), bf16_to_f32(state[(long)j * C + c]), acc);
    acc = fma(bf16_to_f32(w[(long)c * K + K - 1]), xv, acc);
    out[c] = f32_to_bf16(acc / (1.0f + exp(-acc)));
    for (int j = 0; j < K - 2; ++j) state[(long)j * C + c] = state[(long)(j + 1) * C + c];
    state[(long)(K - 2) * C + c] = x[c];
}

// Mamba-2 selective-state step, one token. Head h, channel p, state n (G groups, head h reads group h / (H / G)):
//   dt = clamp(softplus(dt_raw[h] + dt_bias[h]), dt_min, dt_max),  dA = exp(dt * -exp(A_log[h]))
//   s[h][p][n] = s * dA + (dt * B[g][n]) * x[h][p],   y[h][p] = bf16(sum_n s * C[g][n] + D[h] * x[h][p])
// xbc = [x (H*P) | B (G*N) | C (G*N)] after the conv. State is FP32 [H, P, N].
// Grid: (H, P / 8, 1), Local: (128, 1, 1) (subgroup s owns channel p = 8 * group_id(1) + s; lane owns n = lane + 16 j)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_mamba_ssm_step_bf16(
    global const ushort* restrict xbc,     // [H*P + 2*G*N] BF16
    global const ushort* restrict dt_raw,  // [H] BF16 (dt slice of in_proj's output)
    global const ushort* restrict dt_bias, // [H] BF16
    global const ushort* restrict A_log,   // [H] BF16
    global const ushort* restrict Dskip,   // [H] BF16
    global float*        restrict ssm,     // [H, P, N] FP32
    global ushort*       restrict y,       // [H*P] BF16
    const int H, const int P, const int G, const int N,
    const float dt_min, const float dt_max
) {
    const int h = (int)get_group_id(0);
    const int p = (int)get_group_id(1) * 8 + (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (p >= P) return;
    const float v = bf16_to_f32(dt_raw[h]) + bf16_to_f32(dt_bias[h]);
    float dt = (v > 20.0f) ? v : log1p(exp(v));
    dt = fmin(fmax(dt, dt_min), dt_max);
    const float dA = exp(dt * -exp(bf16_to_f32(A_log[h])));
    const int g = h / (H / G);
    const float xv = bf16_to_f32(xbc[(long)h * P + p]);
    global const ushort* Bg = xbc + (long)H * P + (long)g * N;
    global const ushort* Cg = xbc + (long)H * P + (long)G * N + (long)g * N;
    global float* s = ssm + ((long)h * P + p) * N;
    const float dtx = dt * xv;
    float acc = 0.0f;
    for (int n = lane; n < N; n += 16) {
        const float sn = fma(s[n], dA, dtx * bf16_to_f32(Bg[n]));
        s[n] = sn;
        acc = fma(sn, bf16_to_f32(Cg[n]), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) y[(long)h * P + p] = f32_to_bf16(fma(bf16_to_f32(Dskip[h]), xv, acc));
}

// Gated group RMSNorm (norm_before_gate = false): g = y * silu(z); out = bf16(g * rsqrt(mean_group(g^2) + eps) * w).
// Grid: (I / GS, M, 1), Local: (256, 1, 1). GS % 256 == 0, GS / 256 <= 8.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_gated_rmsnorm_bf16(
    global const ushort* restrict y,    // [M, I] BF16
    global const ushort* restrict z,    // [M, z_stride] BF16 (first I columns used)
    global const ushort* restrict w,    // [I] BF16
    global ushort*       restrict out,  // [M, I] BF16
    const int I, const int z_stride, const int GS, const float eps
) {
    local float sg_sums[16];
    const int grp = (int)get_group_id(0);
    const int m = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    const long base = (long)grp * GS;
    float gv[8];
    float ss = 0.0f;
    const int per = GS >> 8;
    for (int j = 0; j < per; ++j) {
        const long i = base + lid + (j << 8);
        const float zv = bf16_to_f32(z[(long)m * z_stride + i]);
        const float g = bf16_to_f32(y[(long)m * I + i]) * (zv / (1.0f + exp(-zv)));
        gv[j] = g;
        ss = fma(g, g, ss);
    }
    ss = sub_group_reduce_add(ss);
    if (lane == 0) sg_sums[sg] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float t = sub_group_reduce_add(sg_sums[lane]);
        if (lane == 0) sg_sums[0] = rsqrt(t / (float)GS + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float r = sg_sums[0];
    for (int j = 0; j < per; ++j) {
        const long i = base + lid + (j << 8);
        out[(long)m * I + i] = f32_to_bf16(gv[j] * r * bf16_to_f32(w[i]));
    }
}

// relu^2: out = bf16(max(x, 0)^2). Grid: (ceil(N / 256), M, 1), Local: (256, 1, 1)
kernel void nh_relu2_bf16(
    global const ushort* restrict x, global ushort* restrict out, const int N
) {
    const int i = (int)get_global_id(0);
    const int m = (int)get_group_id(1);
    if (i >= N) return;
    const float v = fmax(bf16_to_f32(x[(long)m * N + i]), 0.0f);
    out[(long)m * N + i] = f32_to_bf16(v * v);
}

// Sigmoid top-k router with selection bias (n_group = 1): score = sigmoid(logit), choice = score + bias,
// top_k largest choices (ties: lower expert index), ids written in ascending expert order, weights =
// score / (sum of selected scores in ascending order + 1e-20) * scale (norm != 0), else score * scale.
// Grid: (M, 1, 1), Local: (256, 1, 1). E <= 256, top_k <= 16.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_router_sigmoid_topk(
    global const float* restrict logits, // [M, E] FP32
    global const float* restrict bias,   // [E] FP32
    global int*         restrict ids,    // [M, top_k]
    global float*       restrict wts,    // [M, top_k]
    const int E, const int top_k, const int norm, const float scale
) {
    local float s_val[16];
    local int   s_idx[16];
    local int   s_sel[16];
    local float s_score[256];
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = lid >> 4, lane = lid & 15;
    float score = 0.0f, choice = -INFINITY;
    if (lid < E) {
        score = 1.0f / (1.0f + exp(-logits[(long)m * E + lid]));
        choice = score + bias[lid];
    }
    s_score[lid] = score;
    for (int k = 0; k < top_k; ++k) {
        const float mx = sub_group_reduce_max(choice);
        const int cand = sub_group_reduce_min((choice == mx && lid < E) ? lid : 1 << 20);
        if (lane == 0) { s_val[sg] = mx; s_idx[sg] = cand; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float v = s_val[lane];
            const float gm = sub_group_reduce_max(v);
            const int gi = sub_group_reduce_min(v == gm ? s_idx[lane] : 1 << 20);
            if (lane == 0) s_sel[k] = gi;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == s_sel[k]) choice = -INFINITY;
    }
    if (lid == 0) {
        int sel[16];
        for (int k = 0; k < top_k; ++k) {
            int v = s_sel[k], j = k;
            while (j > 0 && sel[j - 1] > v) { sel[j] = sel[j - 1]; --j; }
            sel[j] = v;
        }
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_score[sel[k]];
        for (int k = 0; k < top_k; ++k) {
            float wv = s_score[sel[k]];
            if (norm) wv = wv / (sum + 1e-20f);
            ids[(long)m * top_k + k] = sel[k];
            wts[(long)m * top_k + k] = wv * scale;
        }
    }
}

// ============================================================================
// NemotronH prompt-chunk kernels: M tokens per launch with the per-token arithmetic of the step kernels above
// (same operand order, same FP32 operations), so a chunk gives the bits of M serial steps.
// ============================================================================

// Causal depthwise conv + bias + SiLU over M tokens. Row m reads its K-1 left neighbours from x (rows m-K+1..m-1)
// or, before the chunk start, from `state` (row K-1+src). `state` is not written; run
// nh_mamba_conv_state_chunk_bf16 after this kernel. Each work-item walks NHC_T consecutive tokens of one channel
// with the last K-1 inputs in registers (one x read per token; weights and bias read once); the per-token
// arithmetic is that of nh_mamba_conv_silu_step_bf16. K <= 8.
// Grid: (ceil(C / 256), ceil(M / NHC_T), 1), Local: (256, 1, 1)
#define NHC_T 32
kernel void nh_mamba_conv_silu_chunk_bf16(
    global const ushort* restrict x,      // [M, x_stride] BF16 (first C columns: the xBC slice)
    global const ushort* restrict state,  // [K-1, C] BF16 (history before row 0, oldest first)
    global const ushort* restrict w,      // [C, K] BF16
    global const ushort* restrict bias,   // [C] BF16
    global ushort*       restrict out,    // [M, C] BF16
    const int C,
    const int K,
    const int x_stride,
    const int M
) {
    const int c = (int)get_global_id(0);
    const int m0 = (int)get_group_id(1) * NHC_T;
    if (c >= C) return;
    float wv[8], hv[8];                            // hv[j]: input of row m - (K-1) + j, j < K-1
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        wv[j] = (j < K) ? bf16_to_f32(w[(long)c * K + j]) : 0.0f;
        const int src = m0 - (K - 1) + j;
        hv[j] = (j < K - 1) ? bf16_to_f32((src >= 0) ? x[(long)src * x_stride + c] : state[(long)(K - 1 + src) * C + c]) : 0.0f;
    }
    const float b = bf16_to_f32(bias[c]);
    const int m_end = min(m0 + NHC_T, M);
    for (int m = m0; m < m_end; ++m) {
        const float xv = bf16_to_f32(x[(long)m * x_stride + c]);
        float acc = b;
        #pragma unroll
        for (int j = 0; j < 7; ++j) if (j < K - 1) acc = fma(wv[j], hv[j], acc);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (j == K - 1) acc = fma(wv[j], xv, acc);
        out[(long)m * C + c] = f32_to_bf16(acc / (1.0f + exp(-acc)));
        #pragma unroll
        for (int j = 0; j < 6; ++j) if (j < K - 2) hv[j] = hv[j + 1];
        #pragma unroll
        for (int j = 0; j < 7; ++j) if (j == K - 2) hv[j] = xv;
    }
}

// Conv history after M tokens: state row j <- token M-(K-1)+j (from x, or the old state row M+j before the chunk).
// Rows ascend, so old row M+j is read before any write reaches it.
// Grid: (ceil(C / 256), 1, 1), Local: (256, 1, 1)
kernel void nh_mamba_conv_state_chunk_bf16(
    global const ushort* restrict x,      // [M, x_stride] BF16
    global ushort*       restrict state,  // [K-1, C] BF16
    const int C,
    const int K,
    const int x_stride,
    const int M
) {
    const int c = (int)get_global_id(0);
    if (c >= C) return;
    for (int j = 0; j < K - 1; ++j) {
        const int src = M - (K - 1) + j;
        state[(long)j * C + c] = (src >= 0) ? x[(long)src * x_stride + c] : state[(long)(M + j) * C + c];
    }
}

// Mamba-2 selective-state scan over M tokens, in token order, with the math of nh_mamba_ssm_step_bf16 per token
// (same fma order per state element, same sub-group reduction), so y and the final state equal M step launches bit
// for bit. Tokens are staged in blocks of 32: B, C, x and dt/dA of block b+1 are read into registers while block b
// runs from SLM (double-buffered, one barrier per block); softplus/exp run once per token, not once per channel.
// Sub-group sg owns channels p = 64 * group_id(1) + 4 * sg + i (i < 4) and keeps their state slices
// s[p][lane + 16 j] in registers; lane l collects y of block tokens l and 16 + l and stores them at block end.
// Grid: (H, ceil(P / 64), 1), Local: (256, 1, 1). N % 16 == 0, N <= 128, P % 4 == 0. SLM 40 KiB.
#define NHS_T 32                // tokens per staged block
__attribute__((intel_reqd_sub_group_size(16)))
kernel void nh_mamba_ssm_chunk_bf16(
    global const ushort* restrict xbc,     // [M, xbc_stride] BF16 (conv output: x | B | C)
    global const ushort* restrict dt_raw,  // [M, dt_stride] BF16 (dt slice of in_proj's output)
    global const ushort* restrict dt_bias, // [H] BF16
    global const ushort* restrict A_log,   // [H] BF16
    global const ushort* restrict Dskip,   // [H] BF16
    global float*        restrict ssm,     // [H, P, N] FP32
    global ushort*       restrict y,       // [M, H*P] BF16
    const int H, const int P, const int G, const int N,
    const float dt_min, const float dt_max,
    const int xbc_stride, const int dt_stride, const int M
) {
    local ushort b_s[2][NHS_T * 128] __attribute__((aligned(64)));
    local ushort c_s[2][NHS_T * 128] __attribute__((aligned(64)));
    local ushort x_s[2][NHS_T * 64] __attribute__((aligned(64)));
    local float  dt_s[2][NHS_T];
    local float  da_s[2][NHS_T];
    const int h = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int pbase = (int)get_group_id(1) * 64;
    const int nj = N >> 4;
    const int n8 = N >> 3;                       // ushort8 segments per B / C row
    const float dtb = bf16_to_f32(dt_bias[h]);
    const float negA = -exp(bf16_to_f32(A_log[h]));
    const float dsk = bf16_to_f32(Dskip[h]);
    const int g = h / (H / G);
    const long boff = (long)H * P + (long)g * N, coff = (long)H * P + (long)G * N + (long)g * N;

    float sr[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = pbase + 4 * sg + i;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sr[i][j] = (p < P && j < nj) ? ssm[((long)h * P + p) * N + lane + 16 * j] : 0.0f;
    }

    // Staging map, two slots q per work-item: B / C segment e = lid + 256 q -> token e / n8, dims 8 * (e % n8) .. +7;
    // x: token e >> 4, channels pbase + 4 * (e & 15) .. +3; dt: sub-groups 0 and 1, token 16 * sg + lane.
    ushort8 rb0 = (ushort8)(0), rc0 = (ushort8)(0), rb1 = (ushort8)(0), rc1 = (ushort8)(0);
    ushort4 rx0 = (ushort4)(0), rx1 = (ushort4)(0);
    ushort  rdt = 0;
    #define NHS_LOAD1(T0, Q, RB, RC, RX) { \
        const int _e = lid + 256 * (Q), _bt = _e / n8, _bs = _e - _bt * n8; \
        if (_bt < NHS_T && (T0) + _bt < M) { \
            global const ushort* _row = xbc + (long)((T0) + _bt) * xbc_stride; \
            RB = vload8(0, _row + boff + 8 * _bs); \
            RC = vload8(0, _row + coff + 8 * _bs); \
        } \
        const int _xt = _e >> 4, _xc = pbase + 4 * (_e & 15); \
        if (_xc < P && (T0) + _xt < M) RX = vload4(0, xbc + (long)((T0) + _xt) * xbc_stride + (long)h * P + _xc); \
    }
    #define NHS_LOAD(T0) { \
        NHS_LOAD1(T0, 0, rb0, rc0, rx0) \
        NHS_LOAD1(T0, 1, rb1, rc1, rx1) \
        if (sg < NHS_T / 16 && (T0) + 16 * sg + lane < M) rdt = dt_raw[(long)((T0) + 16 * sg + lane) * dt_stride + h]; \
    }
    #define NHS_STORE1(BUF, Q, RB, RC, RX) { \
        const int _e = lid + 256 * (Q), _bt = _e / n8, _bs = _e - _bt * n8; \
        if (_bt < NHS_T) { vstore8(RB, 0, &b_s[BUF][_bt * N + 8 * _bs]); vstore8(RC, 0, &c_s[BUF][_bt * N + 8 * _bs]); } \
        vstore4(RX, 0, &x_s[BUF][(_e >> 4) * 64 + 4 * (_e & 15)]); \
    }
    #define NHS_STORE(BUF) { \
        NHS_STORE1(BUF, 0, rb0, rc0, rx0) \
        NHS_STORE1(BUF, 1, rb1, rc1, rx1) \
        if (sg < NHS_T / 16) { \
            const float _v = bf16_to_f32(rdt) + dtb; \
            float _dt = (_v > 20.0f) ? _v : log1p(exp(_v)); \
            _dt = fmin(fmax(_dt, dt_min), dt_max); \
            dt_s[BUF][16 * sg + lane] = _dt; \
            da_s[BUF][16 * sg + lane] = exp(_dt * negA); \
        } \
    }
    // One token t of buffer BUF; its y lands in lane t - T16 of YV. NJ is 8 (N = 128: straight-line code, so the
    // compiler can interleave the 4 channels) or nj (guarded per state block).
    #define NHS_TOKEN(BUF, T, T16, YV, NJ) { \
        const float dt = dt_s[BUF][T], dA = da_s[BUF][T]; \
        ushort8 _bb = (ushort8)(0), _cc = (ushort8)(0); \
        if ((NJ) == 8) { \
            _bb = intel_sub_group_block_read_us8(&b_s[BUF][(T) * N]); \
            _cc = intel_sub_group_block_read_us8(&c_s[BUF][(T) * N]); \
        } else { \
            _Pragma("unroll") \
            for (int j = 0; j < 8; ++j) if (j < (NJ)) { \
                _bb[j] = b_s[BUF][(T) * N + lane + 16 * j]; _cc[j] = c_s[BUF][(T) * N + lane + 16 * j]; } \
        } \
        const ushort4 _xq = vload4(0, &x_s[BUF][(T) * 64 + 4 * sg]); \
        float bv[8], cv[8]; \
        _Pragma("unroll") \
        for (int j = 0; j < 8; ++j) { bv[j] = bf16_to_f32(_bb[j]); cv[j] = bf16_to_f32(_cc[j]); } \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            const float xv = bf16_to_f32(_xq[i]); \
            const float dtx = dt * xv; \
            float acc = 0.0f; \
            _Pragma("unroll") \
            for (int j = 0; j < 8; ++j) { \
                if (j < (NJ)) { \
                    const float sn = fma(sr[i][j], dA, dtx * bv[j]); \
                    sr[i][j] = sn; \
                    acc = fma(sn, cv[j], acc); \
                } \
            } \
            acc = sub_group_reduce_add(acc); \
            YV[i] = (lane == (T) - (T16)) ? fma(dsk, xv, acc) : YV[i]; \
        } \
    }

    NHS_LOAD(0);
    for (int t0 = 0, buf = 0; t0 < M; t0 += NHS_T, buf ^= 1) {
        NHS_STORE(buf);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t0 + NHS_T < M) NHS_LOAD(t0 + NHS_T);
        const int nt = min(NHS_T, M - t0);
        float ya[4] = {0.0f, 0.0f, 0.0f, 0.0f}, yb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (nj == 8) {
            for (int t = 0; t < min(nt, 16); ++t) NHS_TOKEN(buf, t, 0, ya, 8)
            for (int t = 16; t < nt; ++t) NHS_TOKEN(buf, t, 16, yb, 8)
        } else {
            for (int t = 0; t < min(nt, 16); ++t) NHS_TOKEN(buf, t, 0, ya, nj)
            for (int t = 16; t < nt; ++t) NHS_TOKEN(buf, t, 16, yb, nj)
        }
        const int p0 = pbase + 4 * sg;
        if (p0 < P) {
            if (lane < nt)
                vstore4((ushort4)(f32_to_bf16(ya[0]), f32_to_bf16(ya[1]), f32_to_bf16(ya[2]), f32_to_bf16(ya[3])), 0,
                        y + (long)(t0 + lane) * H * P + (long)h * P + p0);
            if (16 + lane < nt)
                vstore4((ushort4)(f32_to_bf16(yb[0]), f32_to_bf16(yb[1]), f32_to_bf16(yb[2]), f32_to_bf16(yb[3])), 0,
                        y + (long)(t0 + 16 + lane) * H * P + (long)h * P + p0);
        }
    }
    #undef NHS_TOKEN
    #undef NHS_STORE
    #undef NHS_STORE1
    #undef NHS_LOAD
    #undef NHS_LOAD1
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = pbase + 4 * sg + i;
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (p < P && j < nj) ssm[((long)h * P + p) * N + lane + 16 * j] = sr[i][j];
    }
}

// =========================================================================
// Softmax mass of the logits the CPU top-p sampler keeps (src/sampler.hpp build_dist with top_k = 0, no min-p):
// sum of exp((v - mx) * (1 / T)) over every finite logit v > mx - 30 T, where mx = top_val[0] is the largest logit
// (top-k output), plus a flag for a NaN anywhere in the row (the host then distrusts the top-k and uses the full
// row). The host bounds the float rounding of this sum (src/sampler.hpp logit_mass_rel_bound): each lane adds
// ceil(V / (num_wg * 256)) terms in order, then two 16-wide sub-group reductions per stage, two stages.
// Stage 1: Grid (num_wg, 1, 1), Local (256, 1, 1); part[g] = mass partial, part[num_wg + g] = 1 if NaN seen, else 0.
// Stage 2: Grid (1, 1, 1), Local (256, 1, 1); out[0] = mass, out[1] = 1 if the row holds a NaN, else 0.
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void logit_mass_f32_stage1(
    global const float* restrict logits,  // [V]
    global const float* restrict top_val, // [K >= 1], top_val[0] = max finite logit
    global float*       restrict part,    // [2 * num_wg]
    const int V,
    const float temperature
) {
    local float s_sum[16];
    local int   s_nan[16];
    const int lid = (int)get_local_id(0);
    const int nwg = (int)get_num_groups(0);
    const float mx = top_val[0];
    const float inv_t = 1.0f / temperature;
    const float cutoff = mx - 30.0f * temperature;
    float s = 0.0f;
    int has_nan = 0;
    for (int i = (int)get_group_id(0) * 256 + lid; i < V; i += nwg * 256) {
        const float v = logits[i];
        if (isfinite(v) && v > cutoff) s += exp((v - mx) * inv_t);
        has_nan |= isnan(v) ? 1 : 0;
    }
    s = sub_group_reduce_add(s);
    has_nan = sub_group_reduce_max(has_nan);
    if (get_sub_group_local_id() == 0) {
        s_sum[get_sub_group_id()] = s;
        s_nan[get_sub_group_id()] = has_nan;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float t = sub_group_reduce_add(s_sum[lid]);
        const int n = sub_group_reduce_max(s_nan[lid]);
        if (lid == 0) {
            part[get_group_id(0)] = t;
            part[nwg + get_group_id(0)] = n ? 1.0f : 0.0f;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void logit_mass_f32_stage2(
    global const float* restrict part, // [2 * n] from stage 1
    global float*       restrict out,  // [2]: mass, NaN flag
    const int n
) {
    local float s_sum[16];
    local float s_nan[16];
    const int lid = (int)get_local_id(0);
    float s = 0.0f;
    float f = 0.0f;
    for (int i = lid; i < n; i += 256) {
        s += part[i];
        f = fmax(f, part[n + i]);
    }
    s = sub_group_reduce_add(s);
    f = sub_group_reduce_max(f);
    if (get_sub_group_local_id() == 0) {
        s_sum[get_sub_group_id()] = s;
        s_nan[get_sub_group_id()] = f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
        const float t = sub_group_reduce_add(s_sum[lid]);
        const float g = sub_group_reduce_max(s_nan[lid]);
        if (lid == 0) {
            out[0] = t;
            out[1] = g;
        }
    }
}
