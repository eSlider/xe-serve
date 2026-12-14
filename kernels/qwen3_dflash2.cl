
// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
// Native Qwen3 DFlash-2 Block-Diffusion Drafter OpenCL Kernels (ADR-007)
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V
// Matches vLLM DFlash2Qwen3ForCausalLM + DFlash2Speculator exactly.

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}

// 1. Plain RMSNorm (w, NOT 1+w): used for hidden_norm, layer0 input_layernorm, final norm
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_rmsnorm_plain_bf16(
    global const ushort* restrict x,
    global const ushort* restrict w,
    global ushort*       restrict out,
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

// 2. Fused residual add + plain RMSNorm
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_add_rmsnorm_plain_bf16(
    global ushort*       restrict hidden,
    global const ushort* restrict delta,
    global const ushort* restrict w,
    global ushort*       restrict norm_out,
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

// 2b. DSpine adjacent-position injection (dspine_config transfer "elementwise_gate") fused into 2, out of place:
//       h_out[m] = bf16(h_in[m] + delta[m] + gate[:] * inj_src[m - 1])   (injection term only when inj != 0, m >= 1)
//     then plain RMSNorm of h_out[m] into norm_out[m]. With inj == 0 and h_in == h_out it gives the bits of
//     dflash2_add_rmsnorm_plain_bf16 (same rounding points, FP_CONTRACT OFF).
//     The host ping-pongs the residual (dspine_layer_bufs in src/dspine_b16.hpp): inj_src is the layer's input
//     buffer, which no launch of the layer writes, so no work-group reads a row another work-group updates.
//     h_in may equal h_out (a work-item reads, then writes, only its own elements); inj_src never equals h_out.
//     Used by the Qwen3.5/3.8 hybrid and the dense Gemma-4 drafters. Grid: (B, 1, 1), Local: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_add_rmsnorm_inj_bf16(
    global const ushort*          h_in,     // [B, H] residual read
    global const ushort* restrict delta,    // [B, H]
    global ushort*                h_out,    // [B, H] residual written (may be h_in)
    global const ushort*          inj_src,  // [B, H] layer input (never h_out)
    global const ushort* restrict inj_gate, // [H]
    global const ushort* restrict w,        // [H] (plain w)
    global ushort*       restrict norm_out, // [B, H]
    const int H,
    const float eps,
    const int inj
) {
    int m = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int sg = lid >> 4;
    int lane = lid & 15;
    local float sg_sums[16];
    const int use_inj = inj && m >= 1;

    global const ushort* hi = h_in + (long)m * H;
    global const ushort* dr = delta + (long)m * H;
    global ushort* ho = h_out + (long)m * H;
    global const ushort* sp = use_inj ? (inj_src + (long)(m - 1) * H) : hi;
    global ushort* orow = norm_out + (long)m * H;

    float sum_sq = 0.0f;
    for (int i = lid; i < H; i += 256) {
        float t = bf16_to_f32(hi[i]) + bf16_to_f32(dr[i]);
        if (use_inj) t = t + bf16_to_f32(inj_gate[i]) * bf16_to_f32(sp[i]);
        ushort hb = f32_to_bf16(t);
        ho[i] = hb;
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
        orow[i] = f32_to_bf16(bf16_to_f32(ho[i]) * inv_rms * bf16_to_f32(w[i]));
    }
}

// 3. Embed block [anchor_tok, mask_tok_id x K] from shared target embed_tokens
//    Grid: (ceil(H / 256), B, 1), Local: (256, 1, 1)
kernel void dflash2_embed_block_bf16(
    global const ushort* restrict embed_tokens, // [V, H]
    global ushort*       restrict out,          // [B, H]
    const int anchor_tok,
    const int mask_tok_id,
    const int H,
    const float emb_scale
) {
    int i = (int)get_global_id(0);
    int b = (int)get_group_id(1);
    if (i >= H) return;
    int tid = (b == 0) ? anchor_tok : mask_tok_id;
    ushort v = embed_tokens[(long)tid * H + i];
    if (emb_scale != 1.0f) {
        v = f32_to_bf16(bf16_to_f32(v) * emb_scale);
    }
    out[(long)b * H + i] = v;
}

// 4. DFlash-2 Grouped Causal Block Conv (taps=2, group_size=16, block_size=B=1+K)
//    Exact match to vLLM qwen3_dflash2.py:_dflash2_grouped_conv_kernel!
//    coeff layout: [B, 2 (side), 2 (taps), G (num_groups)] BF16
//    base  layout: [2 (side), 2 (taps), C] BF16
//    Grid: (ceil(C / 256), B, 1), Local: (256, 1, 1)
kernel void dflash2_grouped_conv_bf16(
    global const ushort* restrict x,     // [B, C]
    global const ushort* restrict coeff, // [B, 2, 2, G]
    global const ushort* restrict base,  // [2, 2, C]
    global ushort*       restrict out,   // [B, C]
    const int B,
    const int C,
    const int group_size,
    const int side // 0 = prepare (pre), 1 = finish (post)
) {
    int c = (int)get_global_id(0);
    int p = (int)get_group_id(1);
    if (c >= C || p >= B) return;

    int G = C / group_size;
    int g = c / group_size;

    long b0_off = ((long)side * 2 + 0) * C + c;
    long d0_off = (((long)p * 2 + side) * 2 + 0) * G + g;
    float c0 = bf16_to_f32(base[b0_off]) + bf16_to_f32(coeff[d0_off]);
    float acc = c0 * bf16_to_f32(x[(long)p * C + c]);

    if (p >= 1) {
        long b1_off = ((long)side * 2 + 1) * C + c;
        long d1_off = (((long)p * 2 + side) * 2 + 1) * G + g;
        float c1 = bf16_to_f32(base[b1_off]) + bf16_to_f32(coeff[d1_off]);
        acc = fma(c1, bf16_to_f32(x[(long)(p - 1) * C + c]), acc);
    }
    out[(long)p * C + c] = f32_to_bf16(acc);
}

// 5. Context KV K-RMSNorm + Full 128-dim NeoX RoPE + Ring Store
//    kv_in layout: [n_ctx, 2 * Hkv * 128] (k[0..Hkv*128-1], v[Hkv*128..2*Hkv*128-1])
//    Grid: (Hkv, n_ctx, 1), Local: (64, 1, 1) [4 subgroups x 16 lanes = 64 pairs]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_ctx_kv_norm_rope_store_bf16(
    global const ushort* restrict kv_in,    // [n_ctx, 2*Hkv*128]
    global const ushort* restrict k_norm_w, // [128] (plain w)
    global const float*  restrict inv_freq, // [64]
    global ushort*       restrict k_cache,  // [ring_cap, Hkv, 128]
    global ushort*       restrict v_cache,  // [ring_cap, Hkv, 128]
    const int pos0,
    const int Hkv,
    const int ring_cap,
    const float eps
) {
    int hk   = (int)get_group_id(0);
    int m    = (int)get_group_id(1);
    int lid  = (int)get_local_id(0); // 0..63
    int sg   = lid >> 4;
    int lane = lid & 15;
    local float sg_sq[4];

    int pos = pos0 + m;
    int slot = pos % ring_cap;
    long row_stride = (long)2 * Hkv * 128;
    global const ushort* row = kv_in + (long)m * row_stride;
    global const ushort* ks = row + (long)hk * 128;
    global const ushort* vs = row + (long)(Hkv + hk) * 128;

    float x0 = bf16_to_f32(ks[lid]);
    float x1 = bf16_to_f32(ks[lid + 64]);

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

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * bf16_to_f32(k_norm_w[lid])));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * bf16_to_f32(k_norm_w[lid + 64])));

    float angle = (float)pos * inv_freq[lid];
    float cs = cos(angle);
    float sn = sin(angle);
    float y0 = fma(x0, cs, -x1 * sn);
    float y1 = fma(x1, cs,  x0 * sn);

    long dst_off = ((long)slot * Hkv + hk) * 128;
    k_cache[dst_off + lid]      = f32_to_bf16(y0);
    k_cache[dst_off + lid + 64] = f32_to_bf16(y1);
    v_cache[dst_off + lid]      = vs[lid];
    v_cache[dst_off + lid + 64] = vs[lid + 64];
}

// 6. Block QKV split + plain Q/K RMSNorm + Full 128-dim NeoX RoPE (scratch K/V only)
//    qkv_in layout: [B, (Hq + 2*Hkv) * 128]
//    Grid: (Hq + Hkv, B, 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_qkv_norm_rope_bf16(
    global const ushort* restrict qkv_in,   // [B, (Hq + 2*Hkv)*128]
    global const ushort* restrict q_norm_w, // [128] (plain w)
    global const ushort* restrict k_norm_w, // [128] (plain w)
    global const float*  restrict inv_freq, // [64]
    global ushort*       restrict q_out,    // [B, Hq, 128]
    global ushort*       restrict kb_out,   // [B, Hkv, 128]
    global ushort*       restrict vb_out,   // [B, Hkv, 128]
    const int anchor_pos,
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

    int pos = anchor_pos + b;
    long row_stride = (long)(Hq + 2 * Hkv) * 128;
    global const ushort* row = qkv_in + (long)b * row_stride;

    int is_q = (h < Hq);
    int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 128) : (row + (long)(Hq + hk) * 128);
    global const ushort* nw  = is_q ? q_norm_w : k_norm_w;

    float x0 = bf16_to_f32(src[lid]);
    float x1 = bf16_to_f32(src[lid + 64]);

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

    x0 = bf16_to_f32(f32_to_bf16(x0 * inv_r * bf16_to_f32(nw[lid])));
    x1 = bf16_to_f32(f32_to_bf16(x1 * inv_r * bf16_to_f32(nw[lid + 64])));

    float angle = (float)pos * inv_freq[lid];
    float cs = cos(angle);
    float sn = sin(angle);
    float y0 = fma(x0, cs, -x1 * sn);
    float y1 = fma(x1, cs,  x0 * sn);

    if (is_q) {
        long qo = ((long)b * Hq + h) * 128;
        q_out[qo + lid]      = f32_to_bf16(y0);
        q_out[qo + lid + 64] = f32_to_bf16(y1);
    } else {
        long ko = ((long)b * Hkv + hk) * 128;
        kb_out[ko + lid]      = f32_to_bf16(y0);
        kb_out[ko + lid + 64] = f32_to_bf16(y1);
        global const ushort* vs = row + (long)(Hq + Hkv + hk) * 128;
        vb_out[ko + lid]      = vs[lid];
        vb_out[ko + lid + 64] = vs[lid + 64];
    }
}

// 7. Non-Causal Sliding-Window Block Attention (D=128, Hq=32, Hkv=8, GQA=4)
//    Query (hq, b) attends to:
//      1) Context KV in [max(0, anchor_pos + b - (window - 1)) .. anchor_pos - 1]
//      2) ALL B block KV tokens [0 .. B-1] (non-causal within block!)
//    Grid: (Hkv, B, 1), Local: (64, 1, 1) [4 subgroups = 4 Q heads per KV head]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_block_attn_bf16(
    global const ushort* restrict q_in,    // [B, Hq, 128]
    global const ushort* restrict k_ctx,   // [ring_cap, Hkv, 128]
    global const ushort* restrict v_ctx,   // [ring_cap, Hkv, 128]
    global const ushort* restrict k_blk,   // [B, Hkv, 128]
    global const ushort* restrict v_blk,   // [B, Hkv, 128]
    global ushort*       restrict out,     // [B, Hq, 128]
    const int anchor_pos,
    const int B,
    const int Hq,
    const int Hkv,
    const int window,
    const int ring_cap,
    const float scale
) {
    int hkv  = (int)get_group_id(0);
    int b    = (int)get_group_id(1);
    int sg   = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int G    = Hq / Hkv;
    int hq   = hkv * G + sg;

    global const uint4* qptr = (global const uint4*)(q_in + ((long)b * Hq + hq) * 128);
    uint4 qpk = qptr[lane];
    float8 qv = (float8)(
        as_float((qpk.x & 0xFFFFu) << 16), as_float(qpk.x & 0xFFFF0000u),
        as_float((qpk.y & 0xFFFFu) << 16), as_float(qpk.y & 0xFFFF0000u),
        as_float((qpk.z & 0xFFFFu) << 16), as_float(qpk.z & 0xFFFF0000u),
        as_float((qpk.w & 0xFFFFu) << 16), as_float(qpk.w & 0xFFFF0000u)
    ) * scale;
    float8 ov = (float8)(0.0f);

    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    int q_pos = anchor_pos + b;
    int ctx_start = q_pos - (window - 1);
    if (ctx_start < 0) ctx_start = 0;

    // 1. Context KV loop (sliding window)
    for (int t = ctx_start; t < anchor_pos; ++t) {
        int slot = t % ring_cap;
        long kv_off = ((long)slot * Hkv + hkv) * 128;
        uint4 kp = ((global const uint4*)(k_ctx + kv_off))[lane];
        float dot = 0.0f;
        dot = fma(qv.s0, as_float((kp.x & 0xFFFFu) << 16), dot);
        dot = fma(qv.s1, as_float(kp.x & 0xFFFF0000u),      dot);
        dot = fma(qv.s2, as_float((kp.y & 0xFFFFu) << 16), dot);
        dot = fma(qv.s3, as_float(kp.y & 0xFFFF0000u),      dot);
        dot = fma(qv.s4, as_float((kp.z & 0xFFFFu) << 16), dot);
        dot = fma(qv.s5, as_float(kp.z & 0xFFFF0000u),      dot);
        dot = fma(qv.s6, as_float((kp.w & 0xFFFFu) << 16), dot);
        dot = fma(qv.s7, as_float(kp.w & 0xFFFF0000u),      dot);
        float sc = sub_group_reduce_add(dot);
        float new_m = fmax(m_max, sc);
        float alpha = native_exp2((m_max - new_m) * LOG2E);
        float beta  = native_exp2((sc - new_m) * LOG2E);
        uint4 vp = ((global const uint4*)(v_ctx + kv_off))[lane];
        float8 vf = (float8)(
            as_float((vp.x & 0xFFFFu) << 16), as_float(vp.x & 0xFFFF0000u),
            as_float((vp.y & 0xFFFFu) << 16), as_float(vp.y & 0xFFFF0000u),
            as_float((vp.z & 0xFFFFu) << 16), as_float(vp.z & 0xFFFF0000u),
            as_float((vp.w & 0xFFFFu) << 16), as_float(vp.w & 0xFFFF0000u)
        );
        ov = fma(ov, (float8)(alpha), vf * beta);
        l_sum = fma(l_sum, alpha, beta);
        m_max = new_m;
    }

    // 2. Block KV loop (ALL B positions, non-causal!)
    for (int j = 0; j < B; ++j) {
        long kv_off = ((long)j * Hkv + hkv) * 128;
        uint4 kp = ((global const uint4*)(k_blk + kv_off))[lane];
        float dot = 0.0f;
        dot = fma(qv.s0, as_float((kp.x & 0xFFFFu) << 16), dot);
        dot = fma(qv.s1, as_float(kp.x & 0xFFFF0000u),      dot);
        dot = fma(qv.s2, as_float((kp.y & 0xFFFFu) << 16), dot);
        dot = fma(qv.s3, as_float(kp.y & 0xFFFF0000u),      dot);
        dot = fma(qv.s4, as_float((kp.z & 0xFFFFu) << 16), dot);
        dot = fma(qv.s5, as_float(kp.z & 0xFFFF0000u),      dot);
        dot = fma(qv.s6, as_float((kp.w & 0xFFFFu) << 16), dot);
        dot = fma(qv.s7, as_float(kp.w & 0xFFFF0000u),      dot);
        float sc = sub_group_reduce_add(dot);
        float new_m = fmax(m_max, sc);
        float alpha = native_exp2((m_max - new_m) * LOG2E);
        float beta  = native_exp2((sc - new_m) * LOG2E);
        uint4 vp = ((global const uint4*)(v_blk + kv_off))[lane];
        float8 vf = (float8)(
            as_float((vp.x & 0xFFFFu) << 16), as_float(vp.x & 0xFFFF0000u),
            as_float((vp.y & 0xFFFFu) << 16), as_float(vp.y & 0xFFFF0000u),
            as_float((vp.z & 0xFFFFu) << 16), as_float(vp.z & 0xFFFF0000u),
            as_float((vp.w & 0xFFFFu) << 16), as_float(vp.w & 0xFFFF0000u)
        );
        ov = fma(ov, (float8)(alpha), vf * beta);
        l_sum = fma(l_sum, alpha, beta);
        m_max = new_m;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float8 r = ov * inv_l;
    uint4 pk;
    pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
    pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
    pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
    pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
    ((global uint4*)(out + ((long)b * Hq + hq) * 128))[lane] = pk;
}

// 8. Tall XMX BF16 GEMM (M up to 128 in 64-row tiles) for fc [n_ctx, 25600] -> [n_ctx, 5120]
//    Each subgroup owns 16 N-cols x 64 M-rows (4 M-tiles of 16 lanes -> 4x weight reuse vs m16!)
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Local: (64, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_bf16_xmx_m64_bf16(
    global const ushort* restrict A, // [M, K] BF16
    global const ushort* restrict W, // [N, K] BF16
    global ushort*       restrict C, // [M, N] BF16
    const int M, const int N, const int K
) {
    int sg   = (int)get_sub_group_id();
    int lane = (int)get_sub_group_local_id();
    int n0   = ((int)get_group_id(0) * 4 + sg) * 16;
    int m0   = (int)get_group_id(1) * 64;
    if (n0 >= N) return;

    float8 a00 = (float8)(0.0f), a01 = (float8)(0.0f);
    float8 a10 = (float8)(0.0f), a11 = (float8)(0.0f);
    float8 a20 = (float8)(0.0f), a21 = (float8)(0.0f);
    float8 a30 = (float8)(0.0f), a31 = (float8)(0.0f);

    int rm0 = m0 + lane;
    int rm1 = m0 + 16 + lane;
    int rm2 = m0 + 32 + lane;
    int rm3 = m0 + 48 + lane;

    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort wb[32];
        intel_sub_group_2d_block_read_16b_16r16x2c((global void*)W, K * 2, N, K * 2, (int2)(k0, n0), wb);
        short8 w0 = as_short8(vload8(0, &wb[0]));
        short8 w1 = as_short8(vload8(0, &wb[8]));
        short8 w2 = as_short8(vload8(0, &wb[16]));
        short8 w3 = as_short8(vload8(0, &wb[24]));

        if (rm0 < M) {
            global const uint4* ap = (global const uint4*)(A + (long)rm0 * K + k0);
            int8 x0 = as_int8((uint8)(ap[0], ap[1]));
            int8 x1 = as_int8((uint8)(ap[2], ap[3]));
            a00 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, x0, a00);
            a00 = intel_sub_group_bf16_bf16_matrix_mad_k16(w2, x1, a00);
            a01 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, x0, a01);
            a01 = intel_sub_group_bf16_bf16_matrix_mad_k16(w3, x1, a01);
        }
        if (rm1 < M) {
            global const uint4* ap = (global const uint4*)(A + (long)rm1 * K + k0);
            int8 x0 = as_int8((uint8)(ap[0], ap[1]));
            int8 x1 = as_int8((uint8)(ap[2], ap[3]));
            a10 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, x0, a10);
            a10 = intel_sub_group_bf16_bf16_matrix_mad_k16(w2, x1, a10);
            a11 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, x0, a11);
            a11 = intel_sub_group_bf16_bf16_matrix_mad_k16(w3, x1, a11);
        }
        if (rm2 < M) {
            global const uint4* ap = (global const uint4*)(A + (long)rm2 * K + k0);
            int8 x0 = as_int8((uint8)(ap[0], ap[1]));
            int8 x1 = as_int8((uint8)(ap[2], ap[3]));
            a20 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, x0, a20);
            a20 = intel_sub_group_bf16_bf16_matrix_mad_k16(w2, x1, a20);
            a21 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, x0, a21);
            a21 = intel_sub_group_bf16_bf16_matrix_mad_k16(w3, x1, a21);
        }
        if (rm3 < M) {
            global const uint4* ap = (global const uint4*)(A + (long)rm3 * K + k0);
            int8 x0 = as_int8((uint8)(ap[0], ap[1]));
            int8 x1 = as_int8((uint8)(ap[2], ap[3]));
            a30 = intel_sub_group_bf16_bf16_matrix_mad_k16(w0, x0, a30);
            a30 = intel_sub_group_bf16_bf16_matrix_mad_k16(w2, x1, a30);
            a31 = intel_sub_group_bf16_bf16_matrix_mad_k16(w1, x0, a31);
            a31 = intel_sub_group_bf16_bf16_matrix_mad_k16(w3, x1, a31);
        }
    }

    if (rm0 < M) {
        global ushort* crow = C + (long)rm0 * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r     < N) crow[r]     = intel_convert_bfloat16_as_ushort(a00[r]);
            if (n0 + 8 + r < N) crow[8 + r] = intel_convert_bfloat16_as_ushort(a01[r]);
        }
    }
    if (rm1 < M) {
        global ushort* crow = C + (long)rm1 * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r     < N) crow[r]     = intel_convert_bfloat16_as_ushort(a10[r]);
            if (n0 + 8 + r < N) crow[8 + r] = intel_convert_bfloat16_as_ushort(a11[r]);
        }
    }
    if (rm2 < M) {
        global ushort* crow = C + (long)rm2 * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r     < N) crow[r]     = intel_convert_bfloat16_as_ushort(a20[r]);
            if (n0 + 8 + r < N) crow[8 + r] = intel_convert_bfloat16_as_ushort(a21[r]);
        }
    }
    if (rm3 < M) {
        global ushort* crow = C + (long)rm3 * N + n0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (n0 + r     < N) crow[r]     = intel_convert_bfloat16_as_ushort(a30[r]);
            if (n0 + 8 + r < N) crow[8 + r] = intel_convert_bfloat16_as_ushort(a31[r]);
        }
    }
}

// 9. CandidateSelector Edge Scorer (ALL K steps x top_k predecessors x top_k successors in 1 launch!)
//    Grid: (K, top_k, 1), Local: (16, 1, 1) [1 subgroup = 16 lanes x 16 dims = rank 256!]
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dflash2_score_all_edges_f32(
    global const ushort* restrict pred_cb,     // [V, 256] BF16
    global const ushort* restrict succ_cb,     // [V, 256] BF16
    global const ushort* restrict hidden_proj, // [K, 256] BF16
    global const int*    restrict cand_ids,    // [K, top_k]
    global const float*  restrict unary_logits,// [K, top_k]
    global float*        restrict scores_out,  // [K, top_k, top_k]
    const int anchor_tok,
    const int top_k
) {
    int step = (int)get_group_id(0);
    int p    = (int)get_group_id(1);
    int lane = (int)get_sub_group_local_id();

    if (step == 0 && p > 0) return;

    int prev_tok = (step == 0) ? anchor_tok : cand_ids[(step - 1) * top_k + p];

    global const uint4* pp = (global const uint4*)(pred_cb + (long)prev_tok * 256);
    global const uint4* hp = (global const uint4*)(hidden_proj + (long)step * 256);

    uint4 p0 = pp[lane];
    uint4 p1 = pp[16 + lane];
    uint4 h0 = hp[lane];
    uint4 h1 = hp[16 + lane];

    float8 q0 = (float8)(
        as_float((p0.x & 0xFFFFu) << 16) * as_float((h0.x & 0xFFFFu) << 16),
        as_float(p0.x & 0xFFFF0000u)      * as_float(h0.x & 0xFFFF0000u),
        as_float((p0.y & 0xFFFFu) << 16) * as_float((h0.y & 0xFFFFu) << 16),
        as_float(p0.y & 0xFFFF0000u)      * as_float(h0.y & 0xFFFF0000u),
        as_float((p0.z & 0xFFFFu) << 16) * as_float((h0.z & 0xFFFFu) << 16),
        as_float(p0.z & 0xFFFF0000u)      * as_float(h0.z & 0xFFFF0000u),
        as_float((p0.w & 0xFFFFu) << 16) * as_float((h0.w & 0xFFFFu) << 16),
        as_float(p0.w & 0xFFFF0000u)      * as_float(h0.w & 0xFFFF0000u)
    );
    float8 q1 = (float8)(
        as_float((p1.x & 0xFFFFu) << 16) * as_float((h1.x & 0xFFFFu) << 16),
        as_float(p1.x & 0xFFFF0000u)      * as_float(h1.x & 0xFFFF0000u),
        as_float((p1.y & 0xFFFFu) << 16) * as_float((h1.y & 0xFFFFu) << 16),
        as_float(p1.y & 0xFFFF0000u)      * as_float(h1.y & 0xFFFF0000u),
        as_float((p1.z & 0xFFFFu) << 16) * as_float((h1.z & 0xFFFFu) << 16),
        as_float(p1.z & 0xFFFF0000u)      * as_float(h1.z & 0xFFFF0000u),
        as_float((p1.w & 0xFFFFu) << 16) * as_float((h1.w & 0xFFFFu) << 16),
        as_float(p1.w & 0xFFFF0000u)      * as_float(h1.w & 0xFFFF0000u)
    );

    long out_base = ((long)step * top_k + p) * top_k;
    for (int c = 0; c < top_k; ++c) {
        int cid = cand_ids[step * top_k + c];
        global const uint4* sp = (global const uint4*)(succ_cb + (long)cid * 256);
        uint4 s0 = sp[lane];
        uint4 s1 = sp[16 + lane];
        float dot = 0.0f;
        dot = fma(q0.s0, as_float((s0.x & 0xFFFFu) << 16), dot);
        dot = fma(q0.s1, as_float(s0.x & 0xFFFF0000u),      dot);
        dot = fma(q0.s2, as_float((s0.y & 0xFFFFu) << 16), dot);
        dot = fma(q0.s3, as_float(s0.y & 0xFFFF0000u),      dot);
        dot = fma(q0.s4, as_float((s0.z & 0xFFFFu) << 16), dot);
        dot = fma(q0.s5, as_float(s0.z & 0xFFFF0000u),      dot);
        dot = fma(q0.s6, as_float((s0.w & 0xFFFFu) << 16), dot);
        dot = fma(q0.s7, as_float(s0.w & 0xFFFF0000u),      dot);
        dot = fma(q1.s0, as_float((s1.x & 0xFFFFu) << 16), dot);
        dot = fma(q1.s1, as_float(s1.x & 0xFFFF0000u),      dot);
        dot = fma(q1.s2, as_float((s1.y & 0xFFFFu) << 16), dot);
        dot = fma(q1.s3, as_float(s1.y & 0xFFFF0000u),      dot);
        dot = fma(q1.s4, as_float((s1.z & 0xFFFFu) << 16), dot);
        dot = fma(q1.s5, as_float(s1.z & 0xFFFF0000u),      dot);
        dot = fma(q1.s6, as_float((s1.w & 0xFFFFu) << 16), dot);
        dot = fma(q1.s7, as_float(s1.w & 0xFFFF0000u),      dot);
        float edge = sub_group_reduce_add(dot);
        if (lane == 0) {
            scores_out[out_base + c] = unary_logits[step * top_k + c] + edge;
        }
    }
}

// 10. Convert BF16 buffer [N] -> FP32 [N] (for compact C-INT4 draft lm_head -> topk_f32)
kernel void dflash2_bf16_to_f32(
    global const ushort* restrict src,
    global float*        restrict dst,
    const int N
) {
    int i = (int)get_global_id(0);
    if (i >= N) return;
    dst[i] = bf16_to_f32(src[i]);
}

// 11. Remap compact C-INT4 candidate IDs [N] through id_map[V_compact] -> full vocab IDs
kernel void dflash2_remap_ids(
    global int*        restrict ids,
    global const int*  restrict id_map,
    const int N
) {
    int i = (int)get_global_id(0);
    if (i >= N) return;
    ids[i] = id_map[ids[i]];
}
