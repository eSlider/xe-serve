// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#include "dg2_dpas.h"
// Qwen4 QSA ManifoldKV cache (--kv-quant manifold_2b|manifold_3b|manifold_4b|manifold_5b), head_dim 256.
//
// Features (all zero-overhead in rotated domain):
//   - 0-byte Cauchy-Schwarz preconditioning from (q_norm_w, k_norm_w), pair-shared on RoPE dims 0..63
//   - Orthonormal in-register FWHT-256 (scale 1/16, self-inverse, zero SLM)
//   - Exact symmetric N(0, 1) Lloyd-Max codebooks for 2, 3, 4, and 5 bits (64/96/128/160 B + 4 B FP32 scale)
//   - Asymmetric optimal scaling: Key exact projection s_k* = ||y||^2 / <c, y>, Value OLS s_v = <c, y> / ||c||^2
//   - Exact 4-token rotated BF16 attention sinks (pos 0..3) in k_sink / v_sink ([4, Hkv, 256] BF16)

inline float bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}
inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}

constant float kMfCb2[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

constant float kMfCb3[8] = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};

constant float kMfCb4[16] = {
    -2.7325926f, -2.0690169f, -1.6180494f, -1.2561598f,
    -0.9423438f, -0.6567580f, -0.3880492f, -0.1283978f,
     0.1283978f,  0.3880492f,  0.6567580f,  0.9423438f,
     1.2561598f,  1.6180494f,  2.0690169f,  2.7325926f
};

constant float kMfCb5[32] = {
    -3.2607325f, -2.6911196f, -2.3177394f, -2.0287284f,
    -1.7872332f, -1.5762281f, -1.3863403f, -1.2118044f,
    -1.0487833f, -0.8945651f, -0.7471357f, -0.6049336f,
    -0.4666995f, -0.3313783f, -0.1980518f, -0.0658897f,
     0.0658897f,  0.1980518f,  0.3313783f,  0.4666995f,
     0.6049336f,  0.7471357f,  0.8945651f,  1.0487833f,
     1.2118044f,  1.3863403f,  1.5762281f,  1.7872332f,
     2.0287284f,  2.3177394f,  2.6911196f,  3.2607325f
};

inline uint q4mf_quant_2b(float z) {
    float a = fabs(z);
    uint hi = (a > 0.9815988f) ? 1u : 0u;
    return (z < 0.0f) ? (1u - hi) : (2u + hi);
}

inline uint q4mf_quant_3b(float z) {
    float a = fabs(z);
    uint p = (a < 1.0499573f) ? ((a < 0.5005497f) ? 0u : 1u)
                              : ((a < 1.7479275f) ? 2u : 3u);
    return (z < 0.0f) ? (3u - p) : (4u + p);
}

inline uint q4mf_quant_4b(float z) {
    float a = fabs(z);
    uint p;
    if (a < 1.0992518f) {
        if (a < 0.5224036f) p = (a < 0.2582235f) ? 0u : 1u;
        else                p = (a < 0.7995509f) ? 2u : 3u;
    } else {
        if (a < 1.84353315f) p = (a < 1.4371046f) ? 4u : 5u;
        else                 p = (a < 2.40080475f) ? 6u : 7u;
    }
    return (z < 0.0f) ? (7u - p) : (8u + p);
}

inline uint q4mf_quant_5b(float z) {
    float a = fabs(z);
    uint p;
    #define MF5_TH(I) (0.5f * (kMfCb5[(I)] + kMfCb5[(I) + 1]))
    if (a > MF5_TH(23)) {
        if (a > MF5_TH(27)) {
            p = (a > MF5_TH(29)) ? ((a > MF5_TH(30)) ? 15u : 14u)
                                 : ((a > MF5_TH(28)) ? 13u : 12u);
        } else {
            p = (a > MF5_TH(25)) ? ((a > MF5_TH(26)) ? 11u : 10u)
                                 : ((a > MF5_TH(24)) ?  9u :  8u);
        }
    } else {
        if (a > MF5_TH(19)) {
            p = (a > MF5_TH(21)) ? ((a > MF5_TH(22)) ?  7u :  6u)
                                 : ((a > MF5_TH(20)) ?  5u :  4u);
        } else {
            p = (a > MF5_TH(17)) ? ((a > MF5_TH(18)) ?  3u :  2u)
                                 : ((a > MF5_TH(16)) ?  1u :  0u);
        }
    }
    #undef MF5_TH
    return (z < 0.0f) ? (15u - p) : (16u + p);
}

// Orthonormal FWHT-256 across 16 sub-group lanes: v0 = [8*lane..8*lane+7], v1 = [128+8*lane..128+8*lane+7].
#define MF_BFLY(A, B) { float _x = (A); float _y = (B); (A) = _x + _y; (B) = _x - _y; }
#define MF_BFLY8(V) { \
    MF_BFLY((V).s0, (V).s1); MF_BFLY((V).s2, (V).s3); MF_BFLY((V).s4, (V).s5); MF_BFLY((V).s6, (V).s7); \
    MF_BFLY((V).s0, (V).s2); MF_BFLY((V).s1, (V).s3); MF_BFLY((V).s4, (V).s6); MF_BFLY((V).s5, (V).s7); \
    MF_BFLY((V).s0, (V).s4); MF_BFLY((V).s1, (V).s5); MF_BFLY((V).s2, (V).s6); MF_BFLY((V).s3, (V).s7); \
}
#define MF_SHUF_STAGE(V, MASK, HI) { \
    float _p0 = intel_sub_group_shuffle_xor((V).s0, (MASK)); (V).s0 = (HI) ? (_p0 - (V).s0) : ((V).s0 + _p0); \
    float _p1 = intel_sub_group_shuffle_xor((V).s1, (MASK)); (V).s1 = (HI) ? (_p1 - (V).s1) : ((V).s1 + _p1); \
    float _p2 = intel_sub_group_shuffle_xor((V).s2, (MASK)); (V).s2 = (HI) ? (_p2 - (V).s2) : ((V).s2 + _p2); \
    float _p3 = intel_sub_group_shuffle_xor((V).s3, (MASK)); (V).s3 = (HI) ? (_p3 - (V).s3) : ((V).s3 + _p3); \
    float _p4 = intel_sub_group_shuffle_xor((V).s4, (MASK)); (V).s4 = (HI) ? (_p4 - (V).s4) : ((V).s4 + _p4); \
    float _p5 = intel_sub_group_shuffle_xor((V).s5, (MASK)); (V).s5 = (HI) ? (_p5 - (V).s5) : ((V).s5 + _p5); \
    float _p6 = intel_sub_group_shuffle_xor((V).s6, (MASK)); (V).s6 = (HI) ? (_p6 - (V).s6) : ((V).s6 + _p6); \
    float _p7 = intel_sub_group_shuffle_xor((V).s7, (MASK)); (V).s7 = (HI) ? (_p7 - (V).s7) : ((V).s7 + _p7); \
}

__attribute__((always_inline))
inline void q4mf_fwht256_sg16(float8* v0, float8* v1, int lane) {
    float8 a = *v0;
    float8 b = *v1;
    MF_BFLY8(a);
    MF_BFLY8(b);
    const int h1 = (lane & 1) != 0;
    const int h2 = (lane & 2) != 0;
    const int h4 = (lane & 4) != 0;
    const int h8 = (lane & 8) != 0;
    MF_SHUF_STAGE(a, 1u, h1); MF_SHUF_STAGE(b, 1u, h1);
    MF_SHUF_STAGE(a, 2u, h2); MF_SHUF_STAGE(b, 2u, h2);
    MF_SHUF_STAGE(a, 4u, h4); MF_SHUF_STAGE(b, 4u, h4);
    MF_SHUF_STAGE(a, 8u, h8); MF_SHUF_STAGE(b, 8u, h8);
    *v0 = (a + b) * 0.0625f;
    *v1 = (a - b) * 0.0625f;
}

inline float8 q4mf_load_bf16_8(global const ushort* p) {
    uint4 pk = *((global const uint4*)p);
    return (float8)(
        as_float((pk.x & 0xFFFFu) << 16), as_float(pk.x & 0xFFFF0000u),
        as_float((pk.y & 0xFFFFu) << 16), as_float(pk.y & 0xFFFF0000u),
        as_float((pk.z & 0xFFFFu) << 16), as_float(pk.z & 0xFFFF0000u),
        as_float((pk.w & 0xFFFFu) << 16), as_float(pk.w & 0xFFFF0000u)
    );
}

inline void q4mf_store_bf16_8(global ushort* p, float8 r) {
    uint4 pk;
    pk.x = (uint)f32_to_bf16(r.s0) | ((uint)f32_to_bf16(r.s1) << 16);
    pk.y = (uint)f32_to_bf16(r.s2) | ((uint)f32_to_bf16(r.s3) << 16);
    pk.z = (uint)f32_to_bf16(r.s4) | ((uint)f32_to_bf16(r.s5) << 16);
    pk.w = (uint)f32_to_bf16(r.s6) | ((uint)f32_to_bf16(r.s7) << 16);
    *((global uint4*)p) = pk;
}

inline float q4mf_dot8(float8 a, float8 b) {
    float s = a.s0 * b.s0;
    s = fma(a.s1, b.s1, s); s = fma(a.s2, b.s2, s); s = fma(a.s3, b.s3, s);
    s = fma(a.s4, b.s4, s); s = fma(a.s5, b.s5, s); s = fma(a.s6, b.s6, s);
    s = fma(a.s7, b.s7, s);
    return s;
}

// Fast register-resident codebook decoders (zero global/SLM codebook loads in hot loops!).
// Each lane holds 1 centroid in `cb_reg`; 2-bit is pure 2-op ALU, 3/4/5-bit use 1-cycle sub-group shuffle.
inline float q4mf_cb_reg_2b(int lane) { (void)lane; return 0.0f; }
inline float q4mf_cb_reg_3b(int lane) { return kMfCb3[lane & 7]; }
inline float q4mf_cb_reg_4b(int lane) { return kMfCb4[lane]; }
inline float q4mf_cb_reg_5b(int lane) { return kMfCb5[16 + lane]; }

inline float q4mf_dec_2b(uint q, float cb_reg) {
    (void)cb_reg;
    const uint m = (q ^ (q >> 1)) & 1u;
    const float mag = m ? 0.4527800f : 1.5104176f;
    return (q & 2u) ? mag : -mag;
}
inline float q4mf_dec_3b(uint q, float cb_reg) {
    return intel_sub_group_shuffle(cb_reg, q);
}
inline float q4mf_dec_4b(uint q, float cb_reg) {
    return intel_sub_group_shuffle(cb_reg, q);
}

inline float8 q4mf_dec8_2b(uint u16, float cb_reg) {
    return (float8)(
        q4mf_dec_2b((u16 >>  0) & 3u, cb_reg), q4mf_dec_2b((u16 >>  2) & 3u, cb_reg),
        q4mf_dec_2b((u16 >>  4) & 3u, cb_reg), q4mf_dec_2b((u16 >>  6) & 3u, cb_reg),
        q4mf_dec_2b((u16 >>  8) & 3u, cb_reg), q4mf_dec_2b((u16 >> 10) & 3u, cb_reg),
        q4mf_dec_2b((u16 >> 12) & 3u, cb_reg), q4mf_dec_2b((u16 >> 14) & 3u, cb_reg)
    );
}
inline float8 q4mf_dec8_4b(uint u32, float cb_reg) {
    return (float8)(
        q4mf_dec_4b((u32 >>  0) & 15u, cb_reg), q4mf_dec_4b((u32 >>  4) & 15u, cb_reg),
        q4mf_dec_4b((u32 >>  8) & 15u, cb_reg), q4mf_dec_4b((u32 >> 12) & 15u, cb_reg),
        q4mf_dec_4b((u32 >> 16) & 15u, cb_reg), q4mf_dec_4b((u32 >> 20) & 15u, cb_reg),
        q4mf_dec_4b((u32 >> 24) & 15u, cb_reg), q4mf_dec_4b((u32 >> 28) & 15u, cb_reg)
    );
}
inline float q4mf_dec_5b_ms(uint m, uint s, float cb_reg) {
    const float v = intel_sub_group_shuffle(cb_reg, m);
    return as_float(as_uint(v) | (s << 31));
}
inline float8 q4mf_dec8_5b_ms(uint m32, uint s8, float cb_reg) {
    return (float8)(
        q4mf_dec_5b_ms((m32 >>  0) & 15u, (s8 >> 0) & 1u, cb_reg),
        q4mf_dec_5b_ms((m32 >>  4) & 15u, (s8 >> 1) & 1u, cb_reg),
        q4mf_dec_5b_ms((m32 >>  8) & 15u, (s8 >> 2) & 1u, cb_reg),
        q4mf_dec_5b_ms((m32 >> 12) & 15u, (s8 >> 3) & 1u, cb_reg),
        q4mf_dec_5b_ms((m32 >> 16) & 15u, (s8 >> 4) & 1u, cb_reg),
        q4mf_dec_5b_ms((m32 >> 20) & 15u, (s8 >> 5) & 1u, cb_reg),
        q4mf_dec_5b_ms((m32 >> 24) & 15u, (s8 >> 6) & 1u, cb_reg),
        q4mf_dec_5b_ms((m32 >> 28) & 15u, (s8 >> 7) & 1u, cb_reg)
    );
}
inline float8 q4mf_dec8_3b_lh(uint lo16, uint hi8, float cb_reg) {
    return (float8)(
        q4mf_dec_3b(((lo16 >>  0) & 3u) | ((hi8 << 2) & 4u), cb_reg),
        q4mf_dec_3b(((lo16 >>  2) & 3u) | ((hi8 << 1) & 4u), cb_reg),
        q4mf_dec_3b(((lo16 >>  4) & 3u) | ((hi8 >> 0) & 4u), cb_reg),
        q4mf_dec_3b(((lo16 >>  6) & 3u) | ((hi8 >> 1) & 4u), cb_reg),
        q4mf_dec_3b(((lo16 >>  8) & 3u) | ((hi8 >> 2) & 4u), cb_reg),
        q4mf_dec_3b(((lo16 >> 10) & 3u) | ((hi8 >> 3) & 4u), cb_reg),
        q4mf_dec_3b(((lo16 >> 12) & 3u) | ((hi8 >> 4) & 4u), cb_reg),
        q4mf_dec_3b(((lo16 >> 14) & 3u) | ((hi8 >> 5) & 4u), cb_reg)
    );
}

inline void q4mf_store_v_pairs_from_u4(local uint* dst, uint4 pa, uint4 pb) {
    vstore8((uint8)(
        (pa.s0 & 0xFFFFu) | (pb.s0 << 16), (pa.s0 >> 16) | (pb.s0 & 0xFFFF0000u),
        (pa.s1 & 0xFFFFu) | (pb.s1 << 16), (pa.s1 >> 16) | (pb.s1 & 0xFFFF0000u),
        (pa.s2 & 0xFFFFu) | (pb.s2 << 16), (pa.s2 >> 16) | (pb.s2 & 0xFFFF0000u),
        (pa.s3 & 0xFFFFu) | (pb.s3 << 16), (pa.s3 >> 16) | (pb.s3 & 0xFFFF0000u)
    ), 0, dst);
}

inline uint q4mf_dec_k_5b_s(uint m_byte, uint s_bits, int j, const local uint* lut, int lane) {
    return lut[(m_byte << 4) + lane] | ((s_bits << (15 - 2 * j)) & 0x8000u) | ((s_bits << (30 - 2 * j)) & 0x80000000u);
}

// Extract lane's two 8-element blocks from a staged SLM row (planar 2+1 for 3b, 4+1 sign-mag for 5b).
inline void q4mf_slm_unpack_k_2b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    (void)lane;
    const ushort2 p = intel_sub_group_block_read_us2((const local ushort*)row);
    *out0 = q4mf_dec8_2b((uint)p.s0, cb_reg);
    *out1 = q4mf_dec8_2b((uint)p.s1, cb_reg);
}
inline void q4mf_slm_unpack_v_2b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    q4mf_slm_unpack_k_2b(row, lane, cb_reg, out0, out1);
}
inline void q4mf_slm_unpack_k_3b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    (void)lane;
    const local uchar* rb = (const local uchar*)row;
    const ushort2 lo = intel_sub_group_block_read_us2((const local ushort*)rb);
    const uchar2  hi = intel_sub_group_block_read_uc2(rb + 64);
    *out0 = q4mf_dec8_3b_lh((uint)lo.s0, (uint)hi.s0, cb_reg);
    *out1 = q4mf_dec8_3b_lh((uint)lo.s1, (uint)hi.s1, cb_reg);
}
inline void q4mf_slm_unpack_v_3b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    (void)lane;
    const local uchar* rb = (const local uchar*)row;
    const ushort lo0 = intel_sub_group_block_read_us((const local ushort*)rb);
    const uchar  hi0 = intel_sub_group_block_read_uc(rb + 32);
    const ushort lo1 = intel_sub_group_block_read_us((const local ushort*)(rb + 48));
    const uchar  hi1 = intel_sub_group_block_read_uc(rb + 80);
    *out0 = q4mf_dec8_3b_lh((uint)lo0, (uint)hi0, cb_reg);
    *out1 = q4mf_dec8_3b_lh((uint)lo1, (uint)hi1, cb_reg);
}
inline void q4mf_slm_unpack_k_4b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    (void)lane;
    const uint2 p = intel_sub_group_block_read2(row);
    *out0 = q4mf_dec8_4b(p.s0, cb_reg);
    *out1 = q4mf_dec8_4b(p.s1, cb_reg);
}
inline void q4mf_slm_unpack_v_4b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    q4mf_slm_unpack_k_4b(row, lane, cb_reg, out0, out1);
}
inline void q4mf_slm_unpack_k_5b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    (void)lane;
    const local uchar* rb = (const local uchar*)row;
    const uint2  m = intel_sub_group_block_read2((const local uint*)rb);
    const uchar2 s = intel_sub_group_block_read_uc2(rb + 128);
    *out0 = q4mf_dec8_5b_ms(m.s0, (uint)s.s0, cb_reg);
    *out1 = q4mf_dec8_5b_ms(m.s1, (uint)s.s1, cb_reg);
}
inline void q4mf_slm_unpack_v_5b(const local uint* row, int lane, float cb_reg, float8* out0, float8* out1) {
    (void)lane;
    const local uchar* rb = (const local uchar*)row;
    const uint  m0 = intel_sub_group_block_read((const local uint*)rb);
    const uchar s0 = intel_sub_group_block_read_uc(rb + 64);
    const uint  m1 = intel_sub_group_block_read((const local uint*)(rb + 80));
    const uchar s1 = intel_sub_group_block_read_uc(rb + 144);
    *out0 = q4mf_dec8_5b_ms(m0, (uint)s0, cb_reg);
    *out1 = q4mf_dec8_5b_ms(m1, (uint)s1, cb_reg);
}

inline void q4mf_unpack_kv_2b(global const uchar* kp, global const uchar* vp, int lane, float cb_reg,
                              float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    (void)lane;
    const ushort2 pk = intel_sub_group_block_read_us2((global const ushort*)kp);
    const ushort2 pv = intel_sub_group_block_read_us2((global const ushort*)vp);
    *kf0 = q4mf_dec8_2b((uint)pk.s0, cb_reg);
    *kf1 = q4mf_dec8_2b((uint)pk.s1, cb_reg);
    *vf0 = q4mf_dec8_2b((uint)pv.s0, cb_reg);
    *vf1 = q4mf_dec8_2b((uint)pv.s1, cb_reg);
}
inline void q4mf_unpack_kv_3b(global const uchar* kp, global const uchar* vp, int lane, float cb_reg,
                              float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    (void)lane;
    const ushort2 klo = intel_sub_group_block_read_us2((global const ushort*)kp);
    const uchar2  khi = intel_sub_group_block_read_uc2(kp + 64);
    const ushort  vlo0 = intel_sub_group_block_read_us((global const ushort*)vp);
    const uchar   vhi0 = intel_sub_group_block_read_uc(vp + 32);
    const ushort  vlo1 = intel_sub_group_block_read_us((global const ushort*)(vp + 48));
    const uchar   vhi1 = intel_sub_group_block_read_uc(vp + 80);
    *kf0 = q4mf_dec8_3b_lh((uint)klo.s0, (uint)khi.s0, cb_reg);
    *kf1 = q4mf_dec8_3b_lh((uint)klo.s1, (uint)khi.s1, cb_reg);
    *vf0 = q4mf_dec8_3b_lh((uint)vlo0, (uint)vhi0, cb_reg);
    *vf1 = q4mf_dec8_3b_lh((uint)vlo1, (uint)vhi1, cb_reg);
}
inline void q4mf_unpack_kv_4b(global const uchar* kp, global const uchar* vp, int lane, float cb_reg,
                              float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    (void)lane;
    const uint2 pk = intel_sub_group_block_read2((global const uint*)kp);
    const uint2 pv = intel_sub_group_block_read2((global const uint*)vp);
    *kf0 = q4mf_dec8_4b(pk.s0, cb_reg);
    *kf1 = q4mf_dec8_4b(pk.s1, cb_reg);
    *vf0 = q4mf_dec8_4b(pv.s0, cb_reg);
    *vf1 = q4mf_dec8_4b(pv.s1, cb_reg);
}
inline void q4mf_unpack_kv_5b(global const uchar* kp, global const uchar* vp, int lane, float cb_reg,
                              float8* kf0, float8* kf1, float8* vf0, float8* vf1) {
    (void)lane;
    const uint2  km = intel_sub_group_block_read2((global const uint*)kp);
    const uchar2 ks = intel_sub_group_block_read_uc2(kp + 128);
    const uint   vm0 = intel_sub_group_block_read((global const uint*)vp);
    const uchar  vs0 = intel_sub_group_block_read_uc(vp + 64);
    const uint   vm1 = intel_sub_group_block_read((global const uint*)(vp + 80));
    const uchar  vs1 = intel_sub_group_block_read_uc(vp + 144);
    *kf0 = q4mf_dec8_5b_ms(km.s0, (uint)ks.s0, cb_reg);
    *kf1 = q4mf_dec8_5b_ms(km.s1, (uint)ks.s1, cb_reg);
    *vf0 = q4mf_dec8_5b_ms(vm0, (uint)vs0, cb_reg);
    *vf1 = q4mf_dec8_5b_ms(vm1, (uint)vs1, cb_reg);
}

inline void q4mf_store_kv_2b(global uchar* dst, int is_value, int lane, uint8 q0, uint8 q1) {
    (void)is_value; (void)lane;
    const ushort lo0 = (ushort)(q0.s0 | (q0.s1 << 2) | (q0.s2 << 4) | (q0.s3 << 6) |
                                (q0.s4 << 8) | (q0.s5 << 10) | (q0.s6 << 12) | (q0.s7 << 14));
    const ushort lo1 = (ushort)(q1.s0 | (q1.s1 << 2) | (q1.s2 << 4) | (q1.s3 << 6) |
                                (q1.s4 << 8) | (q1.s5 << 10) | (q1.s6 << 12) | (q1.s7 << 14));
    intel_sub_group_block_write_us2((global ushort*)dst, (ushort2)(lo0, lo1));
}
inline void q4mf_store_kv_3b(global uchar* dst, int is_value, int lane, uint8 q0, uint8 q1) {
    (void)lane;
    const ushort lo0 = (ushort)((q0.s0 & 3u) | ((q0.s1 & 3u) << 2) | ((q0.s2 & 3u) << 4) | ((q0.s3 & 3u) << 6) |
                                ((q0.s4 & 3u) << 8) | ((q0.s5 & 3u) << 10) | ((q0.s6 & 3u) << 12) | ((q0.s7 & 3u) << 14));
    const ushort lo1 = (ushort)((q1.s0 & 3u) | ((q1.s1 & 3u) << 2) | ((q1.s2 & 3u) << 4) | ((q1.s3 & 3u) << 6) |
                                ((q1.s4 & 3u) << 8) | ((q1.s5 & 3u) << 10) | ((q1.s6 & 3u) << 12) | ((q1.s7 & 3u) << 14));
    const uchar hi0 = (uchar)(((q0.s0 >> 2) & 1u) | (((q0.s1 >> 2) & 1u) << 1) | (((q0.s2 >> 2) & 1u) << 2) | (((q0.s3 >> 2) & 1u) << 3) |
                              (((q0.s4 >> 2) & 1u) << 4) | (((q0.s5 >> 2) & 1u) << 5) | (((q0.s6 >> 2) & 1u) << 6) | (((q0.s7 >> 2) & 1u) << 7));
    const uchar hi1 = (uchar)(((q1.s0 >> 2) & 1u) | (((q1.s1 >> 2) & 1u) << 1) | (((q1.s2 >> 2) & 1u) << 2) | (((q1.s3 >> 2) & 1u) << 3) |
                              (((q1.s4 >> 2) & 1u) << 4) | (((q1.s5 >> 2) & 1u) << 5) | (((q1.s6 >> 2) & 1u) << 6) | (((q1.s7 >> 2) & 1u) << 7));
    if (is_value) {
        intel_sub_group_block_write_us((global ushort*)dst, lo0);
        intel_sub_group_block_write_uc(dst + 32, hi0);
        intel_sub_group_block_write_us((global ushort*)(dst + 48), lo1);
        intel_sub_group_block_write_uc(dst + 80, hi1);
    } else {
        intel_sub_group_block_write_us2((global ushort*)dst, (ushort2)(lo0, lo1));
        intel_sub_group_block_write_uc2(dst + 64, (uchar2)(hi0, hi1));
    }
}
inline void q4mf_store_kv_4b(global uchar* dst, int is_value, int lane, uint8 q0, uint8 q1) {
    (void)is_value; (void)lane;
    const uint w0 = q0.s0 | (q0.s1 << 4) | (q0.s2 << 8) | (q0.s3 << 12) |
                    (q0.s4 << 16) | (q0.s5 << 20) | (q0.s6 << 24) | (q0.s7 << 28);
    const uint w1 = q1.s0 | (q1.s1 << 4) | (q1.s2 << 8) | (q1.s3 << 12) |
                    (q1.s4 << 16) | (q1.s5 << 20) | (q1.s6 << 24) | (q1.s7 << 28);
    intel_sub_group_block_write2((global uint*)dst, (uint2)(w0, w1));
}
inline uint q4mf_mag4_8_5b(uint8 q) {
    #define Q4MF_M5(X) (((X) & 16u) ? ((X) & 15u) : ((~(X)) & 15u))
    return Q4MF_M5(q.s0) | (Q4MF_M5(q.s1) << 4) | (Q4MF_M5(q.s2) << 8) | (Q4MF_M5(q.s3) << 12) |
           (Q4MF_M5(q.s4) << 16) | (Q4MF_M5(q.s5) << 20) | (Q4MF_M5(q.s6) << 24) | (Q4MF_M5(q.s7) << 28);
    #undef Q4MF_M5
}
inline uchar q4mf_s1_8_5b(uint8 q) {
    #define Q4MF_S5(X) (((X) >> 4) ^ 1u)
    return (uchar)(Q4MF_S5(q.s0) | (Q4MF_S5(q.s1) << 1) | (Q4MF_S5(q.s2) << 2) | (Q4MF_S5(q.s3) << 3) |
                   (Q4MF_S5(q.s4) << 4) | (Q4MF_S5(q.s5) << 5) | (Q4MF_S5(q.s6) << 6) | (Q4MF_S5(q.s7) << 7));
    #undef Q4MF_S5
}
inline void q4mf_store_kv_5b(global uchar* dst, int is_value, int lane, uint8 q0, uint8 q1) {
    (void)lane;
    const uint m0 = q4mf_mag4_8_5b(q0), m1 = q4mf_mag4_8_5b(q1);
    const uchar s0 = q4mf_s1_8_5b(q0), s1 = q4mf_s1_8_5b(q1);
    if (is_value) {
        intel_sub_group_block_write((global uint*)dst, m0);
        intel_sub_group_block_write_uc(dst + 64, s0);
        intel_sub_group_block_write((global uint*)(dst + 80), m1);
        intel_sub_group_block_write_uc(dst + 144, s1);
    } else {
        intel_sub_group_block_write2((global uint*)dst, (uint2)(m0, m1));
        intel_sub_group_block_write_uc2(dst + 128, (uchar2)(s0, s1));
    }
}

// =========================================================================
// 0. In-place FWHT-256 on BF16 rows [N, 256] (unrotates XMX prefill output).
//    Grid: (N, 1, 1), Local: (16, 1, 1).
// =========================================================================
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_fwht256_bf16_inplace(
    global ushort* restrict x,
    const int N
) {
    const int row  = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    if (row >= N) return;
    global ushort* p = x + (long)row * 256;
    float8 v0 = q4mf_load_bf16_8(p + lane * 8);
    float8 v1 = q4mf_load_bf16_8(p + 128 + lane * 8);
    q4mf_fwht256_sg16(&v0, &v1, lane);
    q4mf_store_bf16_8(p + lane * 8, v0);
    q4mf_store_bf16_8(p + 128 + lane * 8, v1);
}

// Compute 0-byte Cauchy-Schwarz gain d_c* = clip(sqrt(g_k / max(g_q, 1e-4)), 0.25, 4.0)
// Pair-shared on RoPE dims 0..63 (lane 0..7 in v0, paired across lane^4), per-dim on NoPE dims 64..255.
__attribute__((always_inline))
inline void q4mf_cs_gains(
    global const ushort* restrict q_norm_w,
    global const ushort* restrict k_norm_w,
    int lane,
    float8* d0_out,
    float8* d1_out
) {
    float8 wq0 = (float8)(1.0f) + q4mf_load_bf16_8(q_norm_w + lane * 8);
    float8 wk0 = (float8)(1.0f) + q4mf_load_bf16_8(k_norm_w + lane * 8);
    float8 wq1 = (float8)(1.0f) + q4mf_load_bf16_8(q_norm_w + 128 + lane * 8);
    float8 wk1 = (float8)(1.0f) + q4mf_load_bf16_8(k_norm_w + 128 + lane * 8);

    float8 d0;
    #define CS_PAIR_COMP(C) { \
        float _qk = wq0.s##C * wq0.s##C; \
        float _kk = wk0.s##C * wk0.s##C; \
        float _qkp = intel_sub_group_shuffle_xor(_qk, 4u); \
        float _kkp = intel_sub_group_shuffle_xor(_kk, 4u); \
        float _gq = (lane < 8) ? sqrt(0.5f * (_qk + _qkp)) : fabs(wq0.s##C); \
        float _gk = (lane < 8) ? sqrt(0.5f * (_kk + _kkp)) : fabs(wk0.s##C); \
        d0.s##C = clamp(sqrt(_gk / fmax(_gq, 1e-4f)), 0.25f, 4.0f); \
    }
    CS_PAIR_COMP(0) CS_PAIR_COMP(1) CS_PAIR_COMP(2) CS_PAIR_COMP(3)
    CS_PAIR_COMP(4) CS_PAIR_COMP(5) CS_PAIR_COMP(6) CS_PAIR_COMP(7)
    #undef CS_PAIR_COMP

    float8 d1 = clamp(sqrt(fabs(wk1) / fmax(fabs(wq1), (float8)(1e-4f))), (float8)(0.25f), (float8)(4.0f));
    *d0_out = d0;
    *d1_out = d1;
}

// Apply partial RoPE (dims 0..63, pairs (i, i+32)) in-register across lane 0..3 <-> lane 4..7.
__attribute__((always_inline))
inline void q4mf_partial_rope(
    float8* v0,
    int lane,
    int is_mrope,
    int kv_pos,
    global const int* restrict mrope_pos,
    int m,
    global const float* restrict inv_freq
) {
    float8 x = *v0;
    float8 p;
    p.s0 = intel_sub_group_shuffle_xor(x.s0, 4u);
    p.s1 = intel_sub_group_shuffle_xor(x.s1, 4u);
    p.s2 = intel_sub_group_shuffle_xor(x.s2, 4u);
    p.s3 = intel_sub_group_shuffle_xor(x.s3, 4u);
    p.s4 = intel_sub_group_shuffle_xor(x.s4, 4u);
    p.s5 = intel_sub_group_shuffle_xor(x.s5, 4u);
    p.s6 = intel_sub_group_shuffle_xor(x.s6, 4u);
    p.s7 = intel_sub_group_shuffle_xor(x.s7, 4u);

    if (lane < 8) {
        const int pair_base = (lane & 3) * 8;
        const int is_hi = (lane >= 4);
        #define MF_ROPE_LANE(J) { \
            const int _fi = pair_base + (J); \
            const int _rp = is_mrope ? mrope_pos[m * 3 + (_fi % 3)] : kv_pos; \
            const float _ang = (float)_rp * inv_freq[_fi]; \
            const float _cs = cos(_ang); \
            const float _sn = sin(_ang); \
            const float _lo = is_hi ? p.s##J : x.s##J; \
            const float _hi = is_hi ? x.s##J : p.s##J; \
            x.s##J = is_hi ? fma(_hi, _cs, _lo * _sn) : fma(_lo, _cs, -_hi * _sn); \
        }
        MF_ROPE_LANE(0) MF_ROPE_LANE(1) MF_ROPE_LANE(2) MF_ROPE_LANE(3)
        MF_ROPE_LANE(4) MF_ROPE_LANE(5) MF_ROPE_LANE(6) MF_ROPE_LANE(7)
        #undef MF_ROPE_LANE
    }
    *v0 = x;
}

// SLM stride in uints (padded by +2 for unaligned 3b/5b word shifts) & cooperative global load/stage macros.
#define Q4MF_SLM_UINTS_2 16
#define Q4MF_SLM_UINTS_3 24
#define Q4MF_SLM_UINTS_4 32
#define Q4MF_SLM_UINTS_5 40

#define Q4MF_ISSUE_2(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint K_IN0 = intel_sub_group_block_read((global const uint*)(K_cache + (SO) * 64)); \
    const uint K_IN1 = 0u, K_IN2 = 0u; \
    const uint V_IN0 = intel_sub_group_block_read((global const uint*)(V_cache + (SO) * 64)); \
    const uint V_IN1 = 0u, V_IN2 = 0u;
#define Q4MF_STAGE_2(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_2(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_2(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][lane] = K_IN0; \
    (VSLM)[(BUF)][sg][lane] = V_IN0;

#define Q4MF_ISSUE_3(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint K_IN0 = intel_sub_group_block_read((global const uint*)(K_cache + (SO) * 96)); \
    const uint K_IN1 = (uint)intel_sub_group_block_read_us((global const ushort*)(K_cache + (SO) * 96 + 64)); \
    const uint K_IN2 = 0u; \
    const uint V_IN0 = intel_sub_group_block_read((global const uint*)(V_cache + (SO) * 96)); \
    const uint V_IN1 = (uint)intel_sub_group_block_read_us((global const ushort*)(V_cache + (SO) * 96 + 64)); \
    const uint V_IN2 = 0u;
#define Q4MF_STAGE_3(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_3(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_3(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][lane] = K_IN0; \
    ((local ushort*)((KSLM)[(BUF)][sg] + 16))[lane] = (ushort)K_IN1; \
    (VSLM)[(BUF)][sg][lane] = V_IN0; \
    ((local ushort*)((VSLM)[(BUF)][sg] + 16))[lane] = (ushort)V_IN1;

#define Q4MF_ISSUE_4(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint2 _kp = intel_sub_group_block_read2((global const uint*)(K_cache + (SO) * 128)); \
    const uint2 _vp = intel_sub_group_block_read2((global const uint*)(V_cache + (SO) * 128)); \
    const uint K_IN0 = _kp.s0, K_IN1 = _kp.s1, K_IN2 = 0u; \
    const uint V_IN0 = _vp.s0, V_IN1 = _vp.s1, V_IN2 = 0u;
#define Q4MF_STAGE_4(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_4(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_4(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][     lane] = K_IN0; \
    (KSLM)[(BUF)][sg][16 + lane] = K_IN1; \
    (VSLM)[(BUF)][sg][     lane] = V_IN0; \
    (VSLM)[(BUF)][sg][16 + lane] = V_IN1;

#define Q4MF_ISSUE_5(SO, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    const uint2 _kp = intel_sub_group_block_read2((global const uint*)(K_cache + (SO) * 160)); \
    const uint  K_IN2 = (uint)intel_sub_group_block_read_us((global const ushort*)(K_cache + (SO) * 160 + 128)); \
    const uint2 _vp = intel_sub_group_block_read2((global const uint*)(V_cache + (SO) * 160)); \
    const uint  V_IN2 = (uint)intel_sub_group_block_read_us((global const ushort*)(V_cache + (SO) * 160 + 128)); \
    const uint K_IN0 = _kp.s0, K_IN1 = _kp.s1; \
    const uint V_IN0 = _vp.s0, V_IN1 = _vp.s1;
#define Q4MF_STAGE_5(BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    Q4MF_STAGE_TO_5(k_slm, v_slm, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2)
#define Q4MF_STAGE_TO_5(KSLM, VSLM, BUF, K_IN0, K_IN1, K_IN2, V_IN0, V_IN1, V_IN2) \
    (KSLM)[(BUF)][sg][     lane] = K_IN0; \
    (KSLM)[(BUF)][sg][16 + lane] = K_IN1; \
    ((local ushort*)((KSLM)[(BUF)][sg] + 32))[lane] = (ushort)K_IN2; \
    (VSLM)[(BUF)][sg][     lane] = V_IN0; \
    (VSLM)[(BUF)][sg][16 + lane] = V_IN1; \
    ((local ushort*)((VSLM)[(BUF)][sg] + 32))[lane] = (ushort)V_IN2;

#define Q4MF_PRE_KT 2048
#define Q4MF_PRE_VT 2048
#define Q4MF_PRE_XT 2048

inline int q4mf_pre_tile_token(const int J, const int lane, const int is_sparse, const int k_end,
                               const int n_main, const int tail_min, const int tail_span) {
    if (!is_sparse) {
        const int t = J * 16 + lane;
        return (t < k_end) ? t : -1;
    }
    return (J == n_main && lane < tail_span) ? (tail_min + lane) : -1;
}

inline uint q4mf_pre_tile_mask(const int J, const int tl, const int is_sparse, const int8 pr, const int pos_min) {
    if (!is_sparse) {
        if (J * 16 + 15 <= pos_min) return 0xFFu;
        if (tl < 0) return 0u;
        return (uint)(tl <= pr.s0)        | ((uint)(tl <= pr.s1) << 1) | ((uint)(tl <= pr.s2) << 2) |
               ((uint)(tl <= pr.s3) << 3) | ((uint)(tl <= pr.s4) << 4) | ((uint)(tl <= pr.s5) << 5) |
               ((uint)(tl <= pr.s6) << 6) | ((uint)(tl <= pr.s7) << 7);
    }
    if (tl < 0) return 0u;
    uint am = 0u;
    #define Q4MF_TAIL_BIT(R) { \
        const int _q4ts = ((pr.s##R + 1) >> 2) * 4; \
        if (pr.s##R >= 0 && tl >= _q4ts && tl <= pr.s##R) am |= (1u << (R)); \
    }
    Q4MF_TAIL_BIT(0) Q4MF_TAIL_BIT(1) Q4MF_TAIL_BIT(2) Q4MF_TAIL_BIT(3)
    Q4MF_TAIL_BIT(4) Q4MF_TAIL_BIT(5) Q4MF_TAIL_BIT(6) Q4MF_TAIL_BIT(7)
    #undef Q4MF_TAIL_BIT
    return am;
}

// Per-bit-width aligned/coalesced global load, bank-conflict-free SLM LUT & unpack macros for XMX prefill.
#define Q4MF_LUT_DECL_2(LUT, LID) \
    local uint LUT[256] __attribute__((aligned(64))); \
    { \
        const uint _v = (uint)f32_to_bf16(kMfCb2[sg & 3]) | ((uint)f32_to_bf16(kMfCb2[(sg >> 2) & 3]) << 16); \
        intel_sub_group_block_write((LUT) + sg * 16, _v); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE);
#define Q4MF_LUT_DECL_3(LUT, LID) \
    local uint LUT[1024] __attribute__((aligned(64))); \
    { \
        const ushort _cb = f32_to_bf16(kMfCb3[lane & 7]); \
        const int _b0 = sg * 4; \
        const uint4 _w = (uint4)( \
            (uint)sub_group_broadcast(_cb, ((_b0+0) & 3) | (((_b0+0) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+0) >> 2) & 3) | (((_b0+0) >> 3) & 4)) << 16), \
            (uint)sub_group_broadcast(_cb, ((_b0+1) & 3) | (((_b0+1) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+1) >> 2) & 3) | (((_b0+1) >> 3) & 4)) << 16), \
            (uint)sub_group_broadcast(_cb, ((_b0+2) & 3) | (((_b0+2) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+2) >> 2) & 3) | (((_b0+2) >> 3) & 4)) << 16), \
            (uint)sub_group_broadcast(_cb, ((_b0+3) & 3) | (((_b0+3) >> 2) & 4)) | ((uint)sub_group_broadcast(_cb, (((_b0+3) >> 2) & 3) | (((_b0+3) >> 3) & 4)) << 16)); \
        intel_sub_group_block_write4((LUT) + sg * 64, _w); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE);
#define Q4MF_LUT_DECL_4(LUT, LID) \
    local uint LUT[4096] __attribute__((aligned(64))); \
    Q4MF_LUT_FILL_4(LUT) \
    barrier(CLK_LOCAL_MEM_FENCE);
// Fills the 4096-word BF16 pair LUT; subgroups 0..15 each write 256 words.
#define Q4MF_LUT_FILL_4(LUT) \
    { \
        const ushort _cb = f32_to_bf16(kMfCb4[lane]); \
        const uint _hi = (uint)sub_group_broadcast(_cb, sg) << 16; \
        intel_sub_group_block_write8((LUT) + sg * 256, (uint8)( \
            (uint)sub_group_broadcast(_cb, 0) | _hi, (uint)sub_group_broadcast(_cb, 1) | _hi, \
            (uint)sub_group_broadcast(_cb, 2) | _hi, (uint)sub_group_broadcast(_cb, 3) | _hi, \
            (uint)sub_group_broadcast(_cb, 4) | _hi, (uint)sub_group_broadcast(_cb, 5) | _hi, \
            (uint)sub_group_broadcast(_cb, 6) | _hi, (uint)sub_group_broadcast(_cb, 7) | _hi)); \
        intel_sub_group_block_write8((LUT) + sg * 256 + 128, (uint8)( \
            (uint)sub_group_broadcast(_cb, 8) | _hi, (uint)sub_group_broadcast(_cb, 9) | _hi, \
            (uint)sub_group_broadcast(_cb, 10) | _hi, (uint)sub_group_broadcast(_cb, 11) | _hi, \
            (uint)sub_group_broadcast(_cb, 12) | _hi, (uint)sub_group_broadcast(_cb, 13) | _hi, \
            (uint)sub_group_broadcast(_cb, 14) | _hi, (uint)sub_group_broadcast(_cb, 15) | _hi)); \
    }
#define Q4MF_LUT_DECL_5(LUT, LID) \
    local uint LUT[4096] __attribute__((aligned(64))); \
    { \
        const ushort _cb = f32_to_bf16(kMfCb5[16 + lane]); \
        const uint _hi = (uint)sub_group_broadcast(_cb, sg) << 16; \
        intel_sub_group_block_write8((LUT) + sg * 256, (uint8)( \
            (uint)sub_group_broadcast(_cb, 0) | _hi, (uint)sub_group_broadcast(_cb, 1) | _hi, \
            (uint)sub_group_broadcast(_cb, 2) | _hi, (uint)sub_group_broadcast(_cb, 3) | _hi, \
            (uint)sub_group_broadcast(_cb, 4) | _hi, (uint)sub_group_broadcast(_cb, 5) | _hi, \
            (uint)sub_group_broadcast(_cb, 6) | _hi, (uint)sub_group_broadcast(_cb, 7) | _hi)); \
        intel_sub_group_block_write8((LUT) + sg * 256 + 128, (uint8)( \
            (uint)sub_group_broadcast(_cb, 8) | _hi, (uint)sub_group_broadcast(_cb, 9) | _hi, \
            (uint)sub_group_broadcast(_cb, 10) | _hi, (uint)sub_group_broadcast(_cb, 11) | _hi, \
            (uint)sub_group_broadcast(_cb, 12) | _hi, (uint)sub_group_broadcast(_cb, 13) | _hi, \
            (uint)sub_group_broadcast(_cb, 14) | _hi, (uint)sub_group_broadcast(_cb, 15) | _hi)); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE);

#define Q4MF_PRE_K_DECL_2(SG) \
    uint kr = 0u; \
    global const uchar* kc = k_cache + (long)hk * 64 + (SG) * 4;
#define Q4MF_PRE_K_LOAD_2(TL) \
    if ((TL) >= 4) kr = *((global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok));
#define Q4MF_PRE_K_STORE_2(KDST, TL_K, LUT) { \
    uint8 _kraw = (uint8)(0u); \
    if ((TL_K) >= 4) { \
        _kraw = (uint8)( \
            (LUT)[(((kr >>  0) & 15u) << 4) + lane], (LUT)[(((kr >>  4) & 15u) << 4) + lane], \
            (LUT)[(((kr >>  8) & 15u) << 4) + lane], (LUT)[(((kr >> 12) & 15u) << 4) + lane], \
            (LUT)[(((kr >> 16) & 15u) << 4) + lane], (LUT)[(((kr >> 20) & 15u) << 4) + lane], \
            (LUT)[(((kr >> 24) & 15u) << 4) + lane], (LUT)[(((kr >> 28) & 15u) << 4) + lane]  \
        ); \
    } else if ((TL_K) >= 0) { \
        _kraw = vload8(0, (global const uint*)(k_sink + ((long)(TL_K) * Hkv + hk) * 256 + sg * 16)); \
    } \
    intel_sub_group_block_write8((KDST), _kraw); \
}
#define Q4MF_PRE_V_DECL_2(VH) \
    ushort va = 0, vb = 0; \
    global const uchar* vc = v_cache + (long)hk * 64 + (VH) * 32;
#define Q4MF_PRE_V_LOAD_A_2(TK) \
    if ((TK) >= 4) va = intel_sub_group_block_read_us((global const ushort*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok));
#define Q4MF_PRE_V_LOAD_B_2(TK) \
    if ((TK) >= 4) vb = intel_sub_group_block_read_us((global const ushort*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok));
#define Q4MF_PRE_V_STORE_2(DST, TA, TB, LUT) { \
    const uint _va = (uint)va, _vb = (uint)vb; \
    const uint4 _pa = ((TA) >= 0 && (TA) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TA) * Hkv + hk) * 256 + vh * 128 + lane * 8)) \
                                               : (((TA) >= 4) ? (uint4)((LUT)[(((_va >>  0) & 15u) << 4) + lane], (LUT)[(((_va >>  4) & 15u) << 4) + lane], (LUT)[(((_va >>  8) & 15u) << 4) + lane], (LUT)[(((_va >> 12) & 15u) << 4) + lane]) : (uint4)(0u)); \
    const uint4 _pb = ((TB) >= 0 && (TB) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TB) * Hkv + hk) * 256 + vh * 128 + lane * 8)) \
                                               : (((TB) >= 4) ? (uint4)((LUT)[(((_vb >>  0) & 15u) << 4) + lane], (LUT)[(((_vb >>  4) & 15u) << 4) + lane], (LUT)[(((_vb >>  8) & 15u) << 4) + lane], (LUT)[(((_vb >> 12) & 15u) << 4) + lane]) : (uint4)(0u)); \
    q4mf_store_v_pairs_from_u4((DST), _pa, _pb); \
}

#define Q4MF_P3_IDX(LO, HI, J) (((((LO) >> ((J) * 4)) & 15u) | ((((HI) >> ((J) * 2)) & 3u) << 4)) << 4)
#define Q4MF_PRE_K_DECL_3(SG) \
    uint kr_lo = 0u, kr_hi = 0u; \
    global const uchar* kc = k_cache + (long)hk * 96;
#define Q4MF_PRE_K_LOAD_3(TL) \
    if ((TL) >= 4) { \
        global const uchar* _kp = kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok; \
        kr_lo = *((global const uint*)(_kp + sg * 4)); \
        kr_hi = (uint)(*((global const ushort*)(_kp + 64 + sg * 2))); \
    }
#define Q4MF_PRE_K_STORE_3(KDST, TL_K, LUT) { \
    uint8 _kraw = (uint8)(0u); \
    if ((TL_K) >= 4) { \
        _kraw = (uint8)( \
            (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 0) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 1) + lane], \
            (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 2) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 3) + lane], \
            (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 4) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 5) + lane], \
            (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 6) + lane], (LUT)[Q4MF_P3_IDX(kr_lo, kr_hi, 7) + lane]  \
        ); \
    } else if ((TL_K) >= 0) { \
        _kraw = vload8(0, (global const uint*)(k_sink + ((long)(TL_K) * Hkv + hk) * 256 + sg * 16)); \
    } \
    intel_sub_group_block_write8((KDST), _kraw); \
}
#define Q4MF_PRE_V_DECL_3(VH) \
    uint vab_lo = 0u, vab_hi = 0u; \
    global const uchar* vc = v_cache + (long)hk * 96 + (VH) * 48;
#define Q4MF_PRE_V_LOAD_A_3(TK) \
    if ((TK) >= 4) { \
        global const uchar* _vp = vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok; \
        vab_lo = (uint)intel_sub_group_block_read_us((global const ushort*)_vp); \
        vab_hi = (uint)intel_sub_group_block_read_uc(_vp + 32); \
    }
#define Q4MF_PRE_V_LOAD_B_3(TK) \
    if ((TK) >= 4) { \
        global const uchar* _vp = vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok; \
        vab_lo = (vab_lo & 0xFFFFu) | ((uint)intel_sub_group_block_read_us((global const ushort*)_vp) << 16); \
        vab_hi = (vab_hi & 0xFFu) | ((uint)intel_sub_group_block_read_uc(_vp + 32) << 8); \
    }
#define Q4MF_PRE_V_STORE_3(DST, TA, TB, LUT) { \
    const uint _al = vab_lo & 0xFFFFu, _ah = vab_hi & 0xFFu, _bl = vab_lo >> 16, _bh = (vab_hi >> 8) & 0xFFu; \
    const uint4 _pa = ((TA) >= 0 && (TA) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TA) * Hkv + hk) * 256 + vh * 128 + lane * 8)) \
                                               : (((TA) >= 4) ? (uint4)((LUT)[Q4MF_P3_IDX(_al, _ah, 0) + lane], (LUT)[Q4MF_P3_IDX(_al, _ah, 1) + lane], (LUT)[Q4MF_P3_IDX(_al, _ah, 2) + lane], (LUT)[Q4MF_P3_IDX(_al, _ah, 3) + lane]) : (uint4)(0u)); \
    const uint4 _pb = ((TB) >= 0 && (TB) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TB) * Hkv + hk) * 256 + vh * 128 + lane * 8)) \
                                               : (((TB) >= 4) ? (uint4)((LUT)[Q4MF_P3_IDX(_bl, _bh, 0) + lane], (LUT)[Q4MF_P3_IDX(_bl, _bh, 1) + lane], (LUT)[Q4MF_P3_IDX(_bl, _bh, 2) + lane], (LUT)[Q4MF_P3_IDX(_bl, _bh, 3) + lane]) : (uint4)(0u)); \
    q4mf_store_v_pairs_from_u4((DST), _pa, _pb); \
}

#define Q4MF_PRE_K_DECL_4(SG) \
    uint2 kr = (uint2)(0u); \
    global const uchar* kc = k_cache + (long)hk * 128 + (SG) * 8;
#define Q4MF_PRE_K_LOAD_4(TL) \
    if ((TL) >= 4) kr = vload2(0, (global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok));
#define Q4MF_PRE_K_STORE_4(KDST, TL_K, LUT) { \
    uint8 _kraw = (uint8)(0u); \
    if ((TL_K) >= 4) { \
        _kraw = (uint8)( \
            (LUT)[(((kr.s0 >>  0) & 255u) << 4) + lane], (LUT)[(((kr.s0 >>  8) & 255u) << 4) + lane], \
            (LUT)[(((kr.s0 >> 16) & 255u) << 4) + lane], (LUT)[(((kr.s0 >> 24) & 255u) << 4) + lane], \
            (LUT)[(((kr.s1 >>  0) & 255u) << 4) + lane], (LUT)[(((kr.s1 >>  8) & 255u) << 4) + lane], \
            (LUT)[(((kr.s1 >> 16) & 255u) << 4) + lane], (LUT)[(((kr.s1 >> 24) & 255u) << 4) + lane]  \
        ); \
    } else if ((TL_K) >= 0) { \
        _kraw = vload8(0, (global const uint*)(k_sink + ((long)(TL_K) * Hkv + hk) * 256 + sg * 16)); \
    } \
    intel_sub_group_block_write8((KDST), _kraw); \
}
#define Q4MF_PRE_V_DECL_4(VH) \
    uint va = 0u, vb = 0u; \
    global const uchar* vc = v_cache + (long)hk * 128 + (VH) * 64;
#define Q4MF_PRE_V_LOAD_A_4(TK) \
    if ((TK) >= 4) va = intel_sub_group_block_read((global const uint*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok));
#define Q4MF_PRE_V_LOAD_B_4(TK) \
    if ((TK) >= 4) vb = intel_sub_group_block_read((global const uint*)(vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok));
#define Q4MF_PRE_V_STORE_4(DST, TA, TB, LUT) { \
    const uint4 _pa = ((TA) >= 0 && (TA) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TA) * Hkv + hk) * 256 + vh * 128 + lane * 8)) \
                                               : (((TA) >= 4) ? (uint4)((LUT)[(((va >>  0) & 255u) << 4) + lane], (LUT)[(((va >>  8) & 255u) << 4) + lane], (LUT)[(((va >> 16) & 255u) << 4) + lane], (LUT)[(((va >> 24) & 255u) << 4) + lane]) : (uint4)(0u)); \
    const uint4 _pb = ((TB) >= 0 && (TB) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TB) * Hkv + hk) * 256 + vh * 128 + lane * 8)) \
                                               : (((TB) >= 4) ? (uint4)((LUT)[(((vb >>  0) & 255u) << 4) + lane], (LUT)[(((vb >>  8) & 255u) << 4) + lane], (LUT)[(((vb >> 16) & 255u) << 4) + lane], (LUT)[(((vb >> 24) & 255u) << 4) + lane]) : (uint4)(0u)); \
    q4mf_store_v_pairs_from_u4((DST), _pa, _pb); \
}

#define Q4MF_PRE_K_DECL_5(SG) \
    uint2 kr_m = (uint2)(0u); uint kr_s = 0u; \
    global const uchar* kc = k_cache + (long)hk * 160;
#define Q4MF_PRE_K_LOAD_5(TL) \
    if ((TL) >= 4) { \
        global const uchar* _kp = kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok; \
        kr_m = vload2(0, (global const uint*)(_kp + sg * 8)); \
        kr_s = (uint)(*((global const ushort*)(_kp + 128 + sg * 2))); \
    }
#define Q4MF_PRE_K_STORE_5(KDST, TL_K, LUT) { \
    uint8 _kraw = (uint8)(0u); \
    if ((TL_K) >= 4) { \
        _kraw = (uint8)( \
            q4mf_dec_k_5b_s((kr_m.s0 >>  0) & 255u, kr_s, 0, (LUT), lane), q4mf_dec_k_5b_s((kr_m.s0 >>  8) & 255u, kr_s, 1, (LUT), lane), \
            q4mf_dec_k_5b_s((kr_m.s0 >> 16) & 255u, kr_s, 2, (LUT), lane), q4mf_dec_k_5b_s((kr_m.s0 >> 24) & 255u, kr_s, 3, (LUT), lane), \
            q4mf_dec_k_5b_s((kr_m.s1 >>  0) & 255u, kr_s, 4, (LUT), lane), q4mf_dec_k_5b_s((kr_m.s1 >>  8) & 255u, kr_s, 5, (LUT), lane), \
            q4mf_dec_k_5b_s((kr_m.s1 >> 16) & 255u, kr_s, 6, (LUT), lane), q4mf_dec_k_5b_s((kr_m.s1 >> 24) & 255u, kr_s, 7, (LUT), lane)  \
        ); \
    } else if ((TL_K) >= 0) { \
        _kraw = vload8(0, (global const uint*)(k_sink + ((long)(TL_K) * Hkv + hk) * 256 + sg * 16)); \
    } \
    intel_sub_group_block_write8((KDST), _kraw); \
}
#define Q4MF_PRE_V_DECL_5(VH) \
    uint va_m = 0u, vb_m = 0u, vab_s = 0u; \
    global const uchar* vc = v_cache + (long)hk * 160 + (VH) * 80;
#define Q4MF_PRE_V_LOAD_A_5(TK) \
    if ((TK) >= 4) { \
        global const uchar* _vp = vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok; \
        va_m = intel_sub_group_block_read((global const uint*)_vp); \
        vab_s = (uint)intel_sub_group_block_read_uc(_vp + 64); \
    }
#define Q4MF_PRE_V_LOAD_B_5(TK) \
    if ((TK) >= 4) { \
        global const uchar* _vp = vc + (ulong)(uint)(TK) * (ulong)(uint)kv_tok; \
        vb_m = intel_sub_group_block_read((global const uint*)_vp); \
        vab_s = (vab_s & 0xFFu) | ((uint)intel_sub_group_block_read_uc(_vp + 64) << 8); \
    }
#define Q4MF_PRE_V_STORE_5(DST, TA, TB, LUT) { \
    const uint _as = vab_s & 0xFFu, _bs = (vab_s >> 8) & 0xFFu; \
    const uint4 _pa = ((TA) >= 0 && (TA) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TA) * Hkv + hk) * 256 + vh * 128 + lane * 8)) \
                                               : (((TA) >= 4) ? (uint4)(q4mf_dec_k_5b_s((va_m >>  0) & 255u, _as, 0, (LUT), lane), q4mf_dec_k_5b_s((va_m >>  8) & 255u, _as, 1, (LUT), lane), q4mf_dec_k_5b_s((va_m >> 16) & 255u, _as, 2, (LUT), lane), q4mf_dec_k_5b_s((va_m >> 24) & 255u, _as, 3, (LUT), lane)) : (uint4)(0u)); \
    const uint4 _pb = ((TB) >= 0 && (TB) < 4) ? vload4(0, (global const uint*)(v_sink + ((long)(TB) * Hkv + hk) * 256 + vh * 128 + lane * 8)) \
                                               : (((TB) >= 4) ? (uint4)(q4mf_dec_k_5b_s((vb_m >>  0) & 255u, _bs, 0, (LUT), lane), q4mf_dec_k_5b_s((vb_m >>  8) & 255u, _bs, 1, (LUT), lane), q4mf_dec_k_5b_s((vb_m >> 16) & 255u, _bs, 2, (LUT), lane), q4mf_dec_k_5b_s((vb_m >> 24) & 255u, _bs, 3, (LUT), lane)) : (uint4)(0u)); \
    q4mf_store_v_pairs_from_u4((DST), _pa, _pb); \
}

#define Q4MF_TILE(J, TOK, AM) { \
    const int _q4j = (J); \
    if (is_sparse && _q4j < n_main) { \
        if ((_q4j & 3) == 0) { \
            gw = gw_nxt; mw = mw_nxt; \
            const int _q4n = _q4j * 4 + 16; \
            if (_q4n < n_union) { \
                gw_nxt = intel_sub_group_block_read((global const uint*)ug + _q4n); \
                mw_nxt = intel_sub_group_block_read_uc(um + _q4n); \
            } \
        } \
        const uint _q4ix = (uint)(((_q4j & 3) << 2) + (lane >> 2)); \
        const uint _q4g  = intel_sub_group_shuffle(gw, _q4ix); \
        const uint _q4m  = (uint)intel_sub_group_shuffle(mw, _q4ix); \
        const int  _q4ok = (_q4j * 4 + (lane >> 2)) < n_union; \
        TOK = _q4ok ? (int)(_q4g << 2) + (lane & 3) : -1; \
        AM  = _q4ok ? _q4m : 0u; \
    } else { \
        TOK = q4mf_pre_tile_token(_q4j, lane, is_sparse, k_end, n_main, tail_min, tail_span); \
        AM  = q4mf_pre_tile_mask(_q4j, TOK, is_sparse, pr, pos_min); \
    } \
}
#define Q4MF_SCALE(S, TL) (((TL) >= 4) ? (S)[(ulong)(uint)(TL) * (ulong)(uint)Hkv + hk] : (((TL) >= 0) ? 1.0f : 0.0f))
#define Q4MF_STORE_K(BITS, B, TL_K) \
    Q4MF_PRE_K_STORE_##BITS(k_slm + (B) * Q4MF_PRE_KT + sg * 128, (TL_K), lut_slm)
#define Q4MF_LOAD_V(BITS, TL) { \
    ta_cur = sub_group_broadcast((TL), 2 * vp); \
    tb_cur = sub_group_broadcast((TL), 2 * vp + 1); \
    Q4MF_PRE_V_LOAD_A_##BITS(ta_cur) \
    Q4MF_PRE_V_LOAD_B_##BITS(tb_cur) \
}
#define Q4MF_STORE_V(BITS, B, TA, TB) { \
    local uint* _vdst = v_slm + (B) * Q4MF_PRE_VT + vh * 1024 + (lane >> 1) * 128 + vp * 16 + (lane & 1) * 8; \
    Q4MF_PRE_V_STORE_##BITS(_vdst, (TA), (TB), lut_slm) \
}
#define Q4MF_EPI_STAGE_BF16(R) if ((R) < q_cnt) { \
    const float _l = sub_group_reduce_add(lp.s##R); \
    const float _i = (_l > 0.0f) ? (1.0f / _l) : 0.0f; \
    local ushort* _wp = ((local ushort*)fwht_u_slm) + (gqa_h * 8 + (R)) * 256 + dh * 128; \
    intel_sub_group_block_write_us8(_wp, (ushort8)( \
        f32_to_bf16(o0.s##R * _i), f32_to_bf16(o1.s##R * _i), f32_to_bf16(o2.s##R * _i), f32_to_bf16(o3.s##R * _i), \
        f32_to_bf16(o4.s##R * _i), f32_to_bf16(o5.s##R * _i), f32_to_bf16(o6.s##R * _i), f32_to_bf16(o7.s##R * _i))); \
}
#define Q4MF_EPI_STORE_BF16(R) if ((R) < q_cnt) { \
    local const ushort* _rp = ((local const ushort*)fwht_u_slm) + (gqa_h * 8 + (R)) * 256; \
    const uint4 _pk0 = vload4(0, (local const uint*)(_rp + lane * 8)); \
    const uint4 _pk1 = vload4(0, (local const uint*)(_rp + 128 + lane * 8)); \
    float8 _v0 = (float8)( \
        as_float((_pk0.x & 0xFFFFu) << 16), as_float(_pk0.x & 0xFFFF0000u), \
        as_float((_pk0.y & 0xFFFFu) << 16), as_float(_pk0.y & 0xFFFF0000u), \
        as_float((_pk0.z & 0xFFFFu) << 16), as_float(_pk0.z & 0xFFFF0000u), \
        as_float((_pk0.w & 0xFFFFu) << 16), as_float(_pk0.w & 0xFFFF0000u)  \
    ); \
    float8 _v1 = (float8)( \
        as_float((_pk1.x & 0xFFFFu) << 16), as_float(_pk1.x & 0xFFFF0000u), \
        as_float((_pk1.y & 0xFFFFu) << 16), as_float(_pk1.y & 0xFFFF0000u), \
        as_float((_pk1.z & 0xFFFFu) << 16), as_float(_pk1.z & 0xFFFF0000u), \
        as_float((_pk1.w & 0xFFFFu) << 16), as_float(_pk1.w & 0xFFFF0000u)  \
    ); \
    q4mf_fwht256_sg16(&_v0, &_v1, lane); \
    global ushort* _dst = out_direct + ((long)(m0 + (R)) * Hq + hq) * 256; \
    q4mf_store_bf16_8(_dst + lane * 8, _v0); \
    q4mf_store_bf16_8(_dst + 128 + lane * 8, _v1); \
}

// =========================================================================
// Templated generator for 2b, 3b, 4b, 5b ManifoldKV kernels (zero runtime branches!)
// =========================================================================
#define DEFINE_MANIFOLD_KERNELS(BITS, BPER8, ROWBYTES, QUANT_FN, CB_ARR) \
__attribute__((always_inline)) \
inline void q4mf_quant_store_##BITS##b( \
    float8 y0, float8 y1, int lane, int is_value, \
    global uchar* restrict dst_row, global float* restrict dst_scale, \
    int kv_pos, global ushort* restrict sink_row \
) { \
    if (kv_pos >= 0 && kv_pos < 4) { \
        q4mf_store_bf16_8(sink_row + lane * 8, y0); \
        q4mf_store_bf16_8(sink_row + 128 + lane * 8, y1); \
    } \
    const float yy = sub_group_reduce_add(q4mf_dot8(y0, y0) + q4mf_dot8(y1, y1)); \
    const float sigma = sqrt(yy * (1.0f / 256.0f)); \
    const float inv_sigma = (sigma > 1e-12f) ? (1.0f / sigma) : 0.0f; \
    const float8 z0 = y0 * inv_sigma; \
    const float8 z1 = y1 * inv_sigma; \
    uint8 q0 = (uint8)( \
        QUANT_FN(z0.s0), QUANT_FN(z0.s1), QUANT_FN(z0.s2), QUANT_FN(z0.s3), \
        QUANT_FN(z0.s4), QUANT_FN(z0.s5), QUANT_FN(z0.s6), QUANT_FN(z0.s7)); \
    uint8 q1 = (uint8)( \
        QUANT_FN(z1.s0), QUANT_FN(z1.s1), QUANT_FN(z1.s2), QUANT_FN(z1.s3), \
        QUANT_FN(z1.s4), QUANT_FN(z1.s5), QUANT_FN(z1.s6), QUANT_FN(z1.s7)); \
    float8 c0 = (float8)( \
        CB_ARR[q0.s0], CB_ARR[q0.s1], CB_ARR[q0.s2], CB_ARR[q0.s3], \
        CB_ARR[q0.s4], CB_ARR[q0.s5], CB_ARR[q0.s6], CB_ARR[q0.s7]); \
    float8 c1 = (float8)( \
        CB_ARR[q1.s0], CB_ARR[q1.s1], CB_ARR[q1.s2], CB_ARR[q1.s3], \
        CB_ARR[q1.s4], CB_ARR[q1.s5], CB_ARR[q1.s6], CB_ARR[q1.s7]); \
    const float cy = sub_group_reduce_add(q4mf_dot8(c0, y0) + q4mf_dot8(c1, y1)); \
    const float cc = sub_group_reduce_add(q4mf_dot8(c0, c0) + q4mf_dot8(c1, c1)); \
    float sc = 0.0f; \
    if (is_value) { \
        sc = (cc > 1e-12f) ? (cy / cc) : sigma; \
    } else { \
        sc = (cy > 1e-12f) ? (yy / cy) : sigma; \
    } \
    q4mf_store_kv_##BITS##b(dst_row, is_value, lane, q0, q1); \
    if (lane == 0) *dst_scale = sc; \
} \
\
__attribute__((always_inline)) \
inline void q4mf_store_body_##BITS##b( \
    const int is_mrope, \
    global const ushort* restrict qkv_gate_in, \
    global const int*    restrict kv_positions, \
    global const int*    restrict mrope_pos, \
    global const float*  restrict inv_freq, \
    global const ushort* restrict q_norm_w, \
    global const ushort* restrict k_norm_w, \
    global ushort*       restrict q_out, \
    global ushort*       restrict gate_out, \
    global uchar*        restrict k_cache, \
    global uchar*        restrict v_cache, \
    global float*        restrict k_scale, \
    global float*        restrict v_scale, \
    global ushort*       restrict k_sink, \
    global ushort*       restrict v_sink, \
    const int Hq, const int Hkv, const float eps \
) { \
    const int h    = (int)get_group_id(0); \
    const int m    = (int)get_group_id(1); \
    const int lane = (int)get_sub_group_local_id(); \
    const int kv_pos = kv_positions[m]; \
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256; \
    global const ushort* row = qkv_gate_in + (long)m * row_stride; \
    const int is_q = (h < Hq); \
    const int hk   = h - Hq; \
    global const ushort* src = is_q ? (row + (long)h * 512) \
                                    : (row + (long)Hq * 512 + (long)hk * 256); \
    float8 v0 = q4mf_load_bf16_8(src + lane * 8); \
    float8 v1 = q4mf_load_bf16_8(src + 128 + lane * 8); \
    const float sq = sub_group_reduce_add(q4mf_dot8(v0, v0) + q4mf_dot8(v1, v1)); \
    const float inv_r = rsqrt(sq * (1.0f / 256.0f) + eps); \
    global const ushort* nw = is_q ? q_norm_w : k_norm_w; \
    float8 w0 = (float8)(1.0f) + q4mf_load_bf16_8(nw + lane * 8); \
    float8 w1 = (float8)(1.0f) + q4mf_load_bf16_8(nw + 128 + lane * 8); \
    v0 = v0 * inv_r * w0; \
    v1 = v1 * inv_r * w1; \
    q4mf_partial_rope(&v0, lane, is_mrope, kv_pos, mrope_pos, m, inv_freq); \
    float8 cs0, cs1; \
    q4mf_cs_gains(q_norm_w, k_norm_w, lane, &cs0, &cs1); \
    if (is_q) { \
        v0 *= cs0; \
        v1 *= cs1; \
        q4mf_fwht256_sg16(&v0, &v1, lane); \
        global ushort* qd = q_out + ((long)m * Hq + h) * 256; \
        q4mf_store_bf16_8(qd + lane * 8, v0); \
        q4mf_store_bf16_8(qd + 128 + lane * 8, v1); \
        global const uint4* gs = (global const uint4*)(row + (long)h * 512 + 256); \
        global uint4* gd = (global uint4*)(gate_out + ((long)m * Hq + h) * 256); \
        gd[lane]      = gs[lane]; \
        gd[16 + lane] = gs[16 + lane]; \
    } else { \
        v0 /= cs0; \
        v1 /= cs1; \
        q4mf_fwht256_sg16(&v0, &v1, lane); \
        const long kv_row = (long)kv_pos * Hkv + hk; \
        const long sink_off = ((long)clamp(kv_pos, 0, 3) * Hkv + hk) * 256; \
        q4mf_quant_store_##BITS##b(v0, v1, lane, 0, k_cache + kv_row * (ROWBYTES), k_scale + kv_row, kv_pos, k_sink + sink_off); \
        global const ushort* vsrc = row + (long)Hq * 512 + (long)(Hkv + hk) * 256; \
        float8 u0 = q4mf_load_bf16_8(vsrc + lane * 8); \
        float8 u1 = q4mf_load_bf16_8(vsrc + 128 + lane * 8); \
        q4mf_fwht256_sg16(&u0, &u1, lane); \
        q4mf_quant_store_##BITS##b(u0, u1, lane, 1, v_cache + kv_row * (ROWBYTES), v_scale + kv_row, kv_pos, v_sink + sink_off); \
    } \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qkv_gate_norm_rope_store_m##BITS( \
    global const ushort* restrict qkv_gate_in, \
    global const int*    restrict positions, \
    global const float*  restrict inv_freq, \
    global const ushort* restrict q_norm_w, \
    global const ushort* restrict k_norm_w, \
    global ushort*       restrict q_out, \
    global ushort*       restrict gate_out, \
    global uchar*        restrict k_cache, \
    global uchar*        restrict v_cache, \
    global float*        restrict k_scale, \
    global float*        restrict v_scale, \
    global ushort*       restrict k_sink, \
    global ushort*       restrict v_sink, \
    const int Hq, const int Hkv, const float eps \
) { \
    q4mf_store_body_##BITS##b(0, qkv_gate_in, positions, (global const int*)0, inv_freq, q_norm_w, k_norm_w, \
                              q_out, gate_out, k_cache, v_cache, k_scale, v_scale, k_sink, v_sink, Hq, Hkv, eps); \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qkv_gate_norm_mrope_store_m##BITS( \
    global const ushort* restrict qkv_gate_in, \
    global const int*    restrict kv_positions, \
    global const int*    restrict mrope_pos, \
    global const float*  restrict inv_freq, \
    global const ushort* restrict q_norm_w, \
    global const ushort* restrict k_norm_w, \
    global ushort*       restrict q_out, \
    global ushort*       restrict gate_out, \
    global uchar*        restrict k_cache, \
    global uchar*        restrict v_cache, \
    global float*        restrict k_scale, \
    global float*        restrict v_scale, \
    global ushort*       restrict k_sink, \
    global ushort*       restrict v_sink, \
    const int Hq, const int Hkv, const float eps \
) { \
    q4mf_store_body_##BITS##b(1, qkv_gate_in, kv_positions, mrope_pos, inv_freq, q_norm_w, k_norm_w, \
                              q_out, gate_out, k_cache, v_cache, k_scale, v_scale, k_sink, v_sink, Hq, Hkv, eps); \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_attn_gqa_m##BITS##_d256( \
    global const ushort* restrict q_in, \
    global const uchar*  restrict k_cache, \
    global const uchar*  restrict v_cache, \
    global const float*  restrict k_scale, \
    global const float*  restrict v_scale, \
    global const ushort* restrict k_sink, \
    global const ushort* restrict v_sink, \
    global const int*    restrict positions, \
    global float*        restrict mid_o, \
    global float*        restrict mid_ml, \
    global ushort*       restrict out_direct, \
    const int Hq, const int Hkv, const int D, const int num_splits, \
    const int sliding_window, const int ring_cap, const float scale \
) { \
    const int sp   = (int)get_group_id(0); \
    const int hkv  = (int)get_group_id(1); \
    const int m    = (int)get_group_id(2); \
    const int sg   = (int)get_sub_group_id(); \
    const int lane = (int)get_sub_group_local_id(); \
    const int G    = Hq / Hkv; \
    const int hq   = hkv * G + sg; \
    const int pos  = positions[m]; \
    int row_splits = (sliding_window > 0) ? ((pos < 128) ? 1 : 16) \
        : ((pos < 16) ? 1 : ((pos < 128) ? 4 : ((pos < 2048) ? 16 : \
          ((pos < 8192) ? 16 : ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128)))))); \
    if (row_splits > num_splits) row_splits = num_splits; \
    if (sp >= row_splits) { \
        if (num_splits > 1 && lane == 0) { \
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2; \
            mid_ml[base_ml]     = -1e30f; \
            mid_ml[base_ml + 1] = 0.0f; \
        } \
        return; \
    } \
    const int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0; \
    const int t_end   = pos + 1; \
    const int total_len = t_end - t_start; \
    const int chunk = (total_len + row_splits - 1) / row_splits; \
    const int s0 = t_start + sp * chunk; \
    int s1 = s0 + chunk; \
    if (s1 > t_end) s1 = t_end; \
    const float cb_reg = q4mf_cb_reg_##BITS##b(lane); \
    global const ushort* qptr = q_in + ((long)m * Hq + hq) * D; \
    float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale; \
    float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale; \
    float8 ov0 = (float8)(0.0f); \
    float8 ov1 = (float8)(0.0f); \
    const float LOG2E = 1.4426950408889634f; \
    float m_max = -1e30f; \
    float l_sum = 0.0f; \
    /* Cooperative 8-SG SLM staging when G >= 8 (Qwen4 G=8 and Flash-Next G=12) for Gx less global bandwidth! */ \
    local uint  dk_slm[1][8][Q4MF_SLM_UINTS_##BITS] __attribute__((aligned(64))); \
    local uint  dv_slm[1][8][Q4MF_SLM_UINTS_##BITS] __attribute__((aligned(64))); \
    local float dks_slm[8]; \
    local float dvs_slm[8]; \
    if (G >= 8) { \
        for (int tb = s0; tb < s1; tb += 8) { \
            const int ntok = min(8, s1 - tb); \
            if (sg < ntok) { \
                const int my_t = tb + sg; \
                const int my_slot = (ring_cap > 0) ? (my_t % ring_cap) : my_t; \
                const long so_ = (long)my_slot * Hkv + hkv; \
                global const uchar* K_cache = k_cache; \
                global const uchar* V_cache = v_cache; \
                Q4MF_ISSUE_##BITS(so_, ki0, ki1, ki2, vi0, vi1, vi2) \
                const float ksi = k_scale[so_]; \
                const float vsi = v_scale[so_]; \
                Q4MF_STAGE_TO_##BITS(dk_slm, dv_slm, 0, ki0, ki1, ki2, vi0, vi1, vi2) \
                if (lane == 0) { dks_slm[sg] = ksi; dvs_slm[sg] = vsi; } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            for (int j = 0; j < ntok; ++j) { \
                const int slot = (ring_cap > 0) ? ((tb + j) % ring_cap) : (tb + j); \
                float8 kf0, kf1, vf0, vf1; \
                float ks, vs; \
                if (slot < 4) { \
                    const long so = ((long)slot * Hkv + hkv) * 256; \
                    kf0 = q4mf_load_bf16_8(k_sink + so + lane * 8); \
                    kf1 = q4mf_load_bf16_8(k_sink + so + 128 + lane * 8); \
                    vf0 = q4mf_load_bf16_8(v_sink + so + lane * 8); \
                    vf1 = q4mf_load_bf16_8(v_sink + so + 128 + lane * 8); \
                    ks = 1.0f; vs = 1.0f; \
                } else { \
                    q4mf_slm_unpack_k_##BITS##b(dk_slm[0][j], lane, cb_reg, &kf0, &kf1); \
                    q4mf_slm_unpack_v_##BITS##b(dv_slm[0][j], lane, cb_reg, &vf0, &vf1); \
                    ks = dks_slm[j]; \
                    vs = dvs_slm[j]; \
                } \
                const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks; \
                const float new_m = fmax(m_max, sc); \
                const float alpha = native_exp2((m_max - new_m) * LOG2E); \
                const float beta  = native_exp2((sc - new_m) * LOG2E); \
                ov0 = fma(vf0, (float8)(beta * vs), ov0 * alpha); \
                ov1 = fma(vf1, (float8)(beta * vs), ov1 * alpha); \
                l_sum = fma(l_sum, alpha, beta); \
                m_max = new_m; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } else { \
        for (int t = s0; t < s1; ++t) { \
            const int slot = (ring_cap > 0) ? (t % ring_cap) : t; \
            float8 kf0, kf1, vf0, vf1; \
            float ks, vs; \
            if (slot < 4) { \
                const long so = ((long)slot * Hkv + hkv) * 256; \
                kf0 = q4mf_load_bf16_8(k_sink + so + lane * 8); \
                kf1 = q4mf_load_bf16_8(k_sink + so + 128 + lane * 8); \
                vf0 = q4mf_load_bf16_8(v_sink + so + lane * 8); \
                vf1 = q4mf_load_bf16_8(v_sink + so + 128 + lane * 8); \
                ks = 1.0f; vs = 1.0f; \
            } else { \
                const long kv_row = (long)slot * Hkv + hkv; \
                global const uchar* kp = k_cache + kv_row * (ROWBYTES); \
                global const uchar* vp = v_cache + kv_row * (ROWBYTES); \
                q4mf_unpack_kv_##BITS##b(kp, vp, lane, cb_reg, &kf0, &kf1, &vf0, &vf1); \
                ks = k_scale[kv_row]; \
                vs = v_scale[kv_row]; \
            } \
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks; \
            const float new_m = fmax(m_max, sc); \
            const float alpha = native_exp2((m_max - new_m) * LOG2E); \
            const float beta  = native_exp2((sc - new_m) * LOG2E); \
            ov0 = fma(vf0, (float8)(beta * vs), ov0 * alpha); \
            ov1 = fma(vf1, (float8)(beta * vs), ov1 * alpha); \
            l_sum = fma(l_sum, alpha, beta); \
            m_max = new_m; \
        } \
    } \
    q4mf_fwht256_sg16(&ov0, &ov1, lane); \
    if (num_splits == 1) { \
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f; \
        global ushort* dst = out_direct + ((long)m * Hq + hq) * D; \
        q4mf_store_bf16_8(dst + lane * 8, ov0 * inv_l); \
        q4mf_store_bf16_8(dst + 128 + lane * 8, ov1 * inv_l); \
    } else { \
        const long base_o = (((long)m * Hq + hq) * num_splits + sp) * D; \
        vstore8(ov0, 0, mid_o + base_o + lane * 8); \
        vstore8(ov1, 0, mid_o + base_o + 128 + lane * 8); \
        if (lane == 0) { \
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2; \
            mid_ml[base_ml]     = m_max; \
            mid_ml[base_ml + 1] = l_sum; \
        } \
    } \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qsa_sparse_attn_stage1_m##BITS( \
    global const ushort* restrict Q, \
    global const uchar*  restrict K_cache, \
    global const uchar*  restrict V_cache, \
    global const float*  restrict K_scale, \
    global const float*  restrict V_scale, \
    global const ushort* restrict K_sink, \
    global const ushort* restrict V_sink, \
    global const int*    restrict sel_groups, \
    global const int*    restrict positions, \
    global float*        restrict Mid_o, \
    global float*        restrict Mid_ml, \
    const int Hq, const int Hkv, const int num_splits, const float scale, const int head_base \
) { \
    const int hkv  = (int)get_group_id(0); \
    const int sid  = (int)get_group_id(1); \
    const int m    = (int)get_group_id(2); \
    const int lid  = (int)get_local_id(0); \
    const int sg   = lid >> 4; \
    const int lane = lid & 15; \
    const int gqa  = Hq / Hkv; \
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1); \
    local uint  k_slm[2][8][Q4MF_SLM_UINTS_##BITS] __attribute__((aligned(64))); \
    local uint  v_slm[2][8][Q4MF_SLM_UINTS_##BITS] __attribute__((aligned(64))); \
    local float ks_slm[2][8]; \
    local float vs_slm[2][8]; \
    local int   tp_slm[2][8]; \
    local int   g_slm[64]; \
    const int pos  = positions[m]; \
    const int comp_g = (pos + 1) >> 2; \
    const int tail_start = comp_g * 4; \
    const int tail_len = (pos + 1) - tail_start; \
    const int total_blks = 512 + (tail_len > 0 ? 1 : 0); \
    const int b0 = (sid * total_blks) / num_splits; \
    const int b1 = ((sid + 1) * total_blks) / num_splits; \
    const int nb = max(0, b1 - b0); \
    global const int* sgrp = sel_groups + (long)m * 512; \
    if (lid < nb && lid < 64) { \
        const int blk = b0 + lid; \
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2; \
    } \
    const float cb_reg = q4mf_cb_reg_##BITS##b(lane); \
    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256; \
    float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale; \
    float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale; \
    float8 ov0 = (float8)(0.0f); \
    float8 ov1 = (float8)(0.0f); \
    const float LOG2E = 1.4426950408889634f; \
    float m_max = -1e30f; \
    float l_sum = 0.0f; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int bi = 0; \
    int cur_ntok = 0; \
    { \
        int tp = -1; \
        int _nt = 0, _grps = 0; \
        while (bi < nb && _grps < 2) { \
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            ++bi; \
            if (_g == -1) continue; \
            const int _bp = (_g == -2) ? tail_start : (_g << 2); \
            const int _gl = (_g == -2) ? tail_len : 4; \
            if (sg >= _nt && sg < _nt + _gl) tp = _bp + (sg - _nt); \
            _nt += _gl; \
            ++_grps; \
        } \
        cur_ntok = _nt; \
        const long so_ = (long)max(tp, 0) * Hkv + hkv; \
        Q4MF_ISSUE_##BITS(so_, ki0, ki1, ki2, vi0, vi1, vi2) \
        const float ksi = K_scale[so_]; \
        const float vsi = V_scale[so_]; \
        if (tp >= 0) { \
            Q4MF_STAGE_##BITS(0, ki0, ki1, ki2, vi0, vi1, vi2) \
            if (lane == 0) { ks_slm[0][sg] = ksi; vs_slm[0][sg] = vsi; tp_slm[0][sg] = tp; } \
        } \
    } \
    int cur_buf = 0; \
    while (cur_ntok > 0) { \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const int nxt_buf = cur_buf ^ 1; \
        int nxt_ntok = 0; \
        int nxt_tp = -1; \
        { \
            int _nt = 0, _grps = 0; \
            while (bi < nb && _grps < 2) { \
                const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
                ++bi; \
                if (_g == -1) continue; \
                const int _bp = (_g == -2) ? tail_start : (_g << 2); \
                const int _gl = (_g == -2) ? tail_len : 4; \
                if (sg >= _nt && sg < _nt + _gl) nxt_tp = _bp + (sg - _nt); \
                _nt += _gl; \
                ++_grps; \
            } \
            nxt_ntok = _nt; \
        } \
        const long nso_ = (long)max(nxt_tp, 0) * Hkv + hkv; \
        Q4MF_ISSUE_##BITS(nso_, nki0, nki1, nki2, nvi0, nvi1, nvi2) \
        const float nksi = K_scale[nso_]; \
        const float nvsi = V_scale[nso_]; \
        for (int t = 0; t < cur_ntok; ++t) { \
            const int tp = tp_slm[cur_buf][t]; \
            float8 kf0, kf1, vf0, vf1; \
            float ks, vs; \
            if (tp < 4) { \
                const long so = ((long)tp * Hkv + hkv) * 256; \
                kf0 = q4mf_load_bf16_8(K_sink + so + lane * 8); \
                kf1 = q4mf_load_bf16_8(K_sink + so + 128 + lane * 8); \
                vf0 = q4mf_load_bf16_8(V_sink + so + lane * 8); \
                vf1 = q4mf_load_bf16_8(V_sink + so + 128 + lane * 8); \
                ks = 1.0f; vs = 1.0f; \
            } else { \
                q4mf_slm_unpack_k_##BITS##b(k_slm[cur_buf][t], lane, cb_reg, &kf0, &kf1); \
                q4mf_slm_unpack_v_##BITS##b(v_slm[cur_buf][t], lane, cb_reg, &vf0, &vf1); \
                ks = ks_slm[cur_buf][t]; \
                vs = vs_slm[cur_buf][t]; \
            } \
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks; \
            const float new_m = fmax(m_max, sc); \
            const float alpha = native_exp2((m_max - new_m) * LOG2E); \
            const float p_val = native_exp2((sc - new_m) * LOG2E); \
            ov0 = fma(vf0, (float8)(p_val * vs), ov0 * alpha); \
            ov1 = fma(vf1, (float8)(p_val * vs), ov1 * alpha); \
            l_sum = fma(l_sum, alpha, p_val); \
            m_max = new_m; \
        } \
        if (nxt_tp >= 0) { \
            Q4MF_STAGE_##BITS(nxt_buf, nki0, nki1, nki2, nvi0, nvi1, nvi2) \
            if (lane == 0) { ks_slm[nxt_buf][sg] = nksi; vs_slm[nxt_buf][sg] = nvsi; tp_slm[nxt_buf][sg] = nxt_tp; } \
        } \
        cur_buf = nxt_buf; \
        cur_ntok = nxt_ntok; \
    } \
    if (head_base + sg < gqa) { \
        q4mf_fwht256_sg16(&ov0, &ov1, lane); \
        const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256; \
        vstore8(ov0, 0, Mid_o + mo + lane * 8); \
        vstore8(ov1, 0, Mid_o + mo + 128 + lane * 8); \
        if (lane == 0) { \
            const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2; \
            Mid_ml[ml + 0] = m_max; \
            Mid_ml[ml + 1] = l_sum; \
        } \
    } \
} \
\
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void qwen4_qsa_xmx_prefill_v2_m##BITS( \
    global const ushort* restrict q_in, \
    global const uchar*  restrict k_cache, \
    global const uchar*  restrict v_cache, \
    global const float*  restrict k_scale, \
    global const float*  restrict v_scale, \
    global const ushort* restrict k_sink, \
    global const ushort* restrict v_sink, \
    global const int*    restrict union_g, \
    global const uchar*  restrict union_mask, \
    global const int*    restrict union_cnt, \
    global const int*    restrict positions, \
    global ushort*       restrict out_direct, \
    const int M, const int Hq, const int Hkv, const float scale, const int is_sparse, const int head_base \
) { \
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4MF_PRE_XT] __attribute__((aligned(64))); \
    local uint*  k_slm      = slm_raw; \
    local uint*  v_slm      = slm_raw + 2 * Q4MF_PRE_KT; \
    local float* x_slm      = (local float*)(slm_raw + 2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT); \
    local uint*  fwht_u_slm = slm_raw; \
    const int wg_q   = (int)get_group_id(0); \
    const int hk     = (int)get_group_id(1); \
    const int sg     = (int)get_sub_group_id(); \
    const int lane   = (int)get_sub_group_local_id(); \
    Q4MF_LUT_DECL_##BITS(lut_slm, 0) \
    const int gqa_h  = sg >> 1; \
    const int dh     = sg & 1; \
    const int gqa_n  = Hq / Hkv; \
    const int hvalid = (head_base + gqa_h) < gqa_n; \
    const int hq     = hk * gqa_n + head_base + gqa_h; \
    const int m0     = wg_q * 8; \
    const int q_cnt  = min(8, M - m0); \
    const int kv_tok = Hkv * (ROWBYTES); \
    const int vp     = sg & 7; \
    const int vh     = sg >> 3; \
    const float LOG2E = 1.4426950408889634f; \
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1; \
    int8 pr; \
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1); \
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3); \
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5); \
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7); \
    const int pos_last  = sub_group_broadcast(pos_l, q_cnt - 1); \
    const int pos_min   = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX); \
    const uint inv_rows = (0xFFu << q_cnt) & 0xFFu; \
    global const int*   ug = union_g + (long)wg_q * 4096; \
    global const uchar* um = union_mask + (long)wg_q * 4096; \
    int k_end = 0, n_union = 0, n_main = 0, tail_min = 0, tail_span = 0, n_tiles; \
    if (!is_sparse) { \
        k_end = pos_last + 1; \
        n_tiles = (k_end + 15) >> 4; \
    } else { \
        n_union = union_cnt[wg_q]; \
        n_main = (n_union + 3) >> 2; \
        tail_min = ((pr.s0 + 1) >> 2) * 4; \
        tail_span = min(pos_last - tail_min + 1, 16); \
        n_tiles = n_main + ((tail_span > 0) ? 1 : 0); \
    } \
    Q4MF_PRE_K_DECL_##BITS(sg) \
    Q4MF_PRE_V_DECL_##BITS(vh) \
    int ta_cur = -1, tb_cur = -1; \
    uint  gw = 0u, gw_nxt = 0u; \
    uchar mw = 0,  mw_nxt = 0; \
    if (is_sparse && n_union > 0) { \
        gw_nxt = intel_sub_group_block_read((global const uint*)ug); \
        mw_nxt = intel_sub_group_block_read_uc(um); \
    } \
    int t0, t1, t2, t3; \
    uint _am0, _am1, _am2, _am3; \
    Q4MF_TILE(0, t0, _am0); \
    Q4MF_TILE(1, t1, _am1); \
    Q4MF_TILE(2, t2, _am2); \
    Q4MF_TILE(3, t3, _am3); \
    uint am_q = (_am0 & 0xFFu) | ((_am1 & 0xFFu) << 8) | ((_am2 & 0xFFu) << 16) | ((_am3 & 0xFFu) << 24); \
    Q4MF_PRE_K_LOAD_##BITS(t0); Q4MF_STORE_K(BITS, 0, t0); \
    Q4MF_PRE_K_LOAD_##BITS(t1); Q4MF_STORE_K(BITS, 1, t1); \
    Q4MF_LOAD_V(BITS, t0); Q4MF_STORE_V(BITS, 0, ta_cur, tb_cur); \
    Q4MF_PRE_K_LOAD_##BITS(t2); \
    Q4MF_LOAD_V(BITS, t1); \
    float ks0 = Q4MF_SCALE(k_scale, t0), ks1 = Q4MF_SCALE(k_scale, t1), ks2 = Q4MF_SCALE(k_scale, t2); \
    float vs0 = Q4MF_SCALE(v_scale, t0), vs1 = Q4MF_SCALE(v_scale, t1), vs2 = Q4MF_SCALE(v_scale, t2); \
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0); \
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0); \
    if (hvalid) { \
        if (0 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 0) * Hq + hq) * 256 + dh * 128); q0.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s0=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (1 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 1) * Hq + hq) * 256 + dh * 128); q0.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s1=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (2 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 2) * Hq + hq) * 256 + dh * 128); q0.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s2=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (3 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 3) * Hq + hq) * 256 + dh * 128); q0.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s3=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (4 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 4) * Hq + hq) * 256 + dh * 128); q0.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s4=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (5 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 5) * Hq + hq) * 256 + dh * 128); q0.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s5=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (6 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 6) * Hq + hq) * 256 + dh * 128); q0.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s6=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
        if (7 < q_cnt) { const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + 7) * Hq + hq) * 256 + dh * 128); q0.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s0)*scale); q1.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s1)*scale); q2.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s2)*scale); q3.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s3)*scale); q4.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s4)*scale); q5.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s5)*scale); q6.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s6)*scale); q7.s7=(short)f32_to_bf16(bf16_to_f32(_qv.s7)*scale); } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f); \
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f); \
    float8 lp = (float8)(0.0f); \
    float8 m_max = (float8)(-1e29f); \
    local const uint*  kqp = k_slm + 1024 * dh; \
    local const uint*  vqp = v_slm + 1024 * dh; \
    local uint*        xwp = (local uint*)(x_slm + sg * 128); \
    local const uint*  xrp = (local const uint*)(x_slm + (sg ^ 1) * 128); \
    for (int i = 0; i < n_tiles; ++i) { \
        const int cur = i & 1; \
        float8 sc = (float8)(0.0f); \
        if (hvalid) { \
            local const uint* kb = kqp + cur * Q4MF_PRE_KT; \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb + 128 * 0)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128 * 1)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 128 * 2)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 128 * 3)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(kb + 128 * 4)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(kb + 128 * 5)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(kb + 128 * 6)), sc); \
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(kb + 128 * 7)), sc); \
            intel_sub_group_block_write8(xwp + cur * Q4MF_PRE_XT, as_uint8(sc)); \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        Q4MF_STORE_K(BITS, cur, t2); \
        Q4MF_PRE_K_LOAD_##BITS(t3); \
        Q4MF_STORE_V(BITS, cur ^ 1, ta_cur, tb_cur); \
        Q4MF_LOAD_V(BITS, t2); \
        if (hvalid) { \
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * Q4MF_PRE_XT)); \
            sc *= ks0; \
            const uint _amc = am_q & 0xFFu; \
            if (is_sparse || sub_group_ballot((_amc | inv_rows) != 0xFFu).x != 0u) { \
                sc.s0 = ((_amc >> 0) & 1u) ? sc.s0 : -1e30f; sc.s1 = ((_amc >> 1) & 1u) ? sc.s1 : -1e30f; \
                sc.s2 = ((_amc >> 2) & 1u) ? sc.s2 : -1e30f; sc.s3 = ((_amc >> 3) & 1u) ? sc.s3 : -1e30f; \
                sc.s4 = ((_amc >> 4) & 1u) ? sc.s4 : -1e30f; sc.s5 = ((_amc >> 5) & 1u) ? sc.s5 : -1e30f; \
                sc.s6 = ((_amc >> 6) & 1u) ? sc.s6 : -1e30f; sc.s7 = ((_amc >> 7) & 1u) ? sc.s7 : -1e30f; \
            } \
            const int inc = (sc.s0 > m_max.s0) | (sc.s1 > m_max.s1) | (sc.s2 > m_max.s2) | (sc.s3 > m_max.s3) | \
                            (sc.s4 > m_max.s4) | (sc.s5 > m_max.s5) | (sc.s6 > m_max.s6) | (sc.s7 > m_max.s7); \
            if (sub_group_ballot(inc != 0).x != 0u) { \
                float8 nm; \
                nm.s0 = fmax(m_max.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(m_max.s1, sub_group_reduce_max(sc.s1)); \
                nm.s2 = fmax(m_max.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(m_max.s3, sub_group_reduce_max(sc.s3)); \
                nm.s4 = fmax(m_max.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(m_max.s5, sub_group_reduce_max(sc.s5)); \
                nm.s6 = fmax(m_max.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(m_max.s7, sub_group_reduce_max(sc.s7)); \
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max)); \
                m_max = nm; \
                o0 *= al; o1 *= al; o2 *= al; o3 *= al; o4 *= al; o5 *= al; o6 *= al; o7 *= al; \
                lp *= al; \
            } \
            const float8 p = native_exp2((sc - m_max) * LOG2E); \
            lp += p; \
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p * vs0)); \
            local const uint* vb_ = vqp + cur * Q4MF_PRE_VT; \
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 0)), o0); \
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 1)), o1); \
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 2)), o2); \
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 3)), o3); \
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 4)), o4); \
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 5)), o5); \
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 6)), o6); \
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 7)), o7); \
        } \
        t2 = t3; \
        uint _am_n; \
        Q4MF_TILE(i + 4, t3, _am_n); \
        am_q = (am_q >> 8) | ((_am_n & 0xFFu) << 24); \
        ks0 = ks1; ks1 = ks2; ks2 = Q4MF_SCALE(k_scale, t2); \
        vs0 = vs1; vs1 = vs2; vs2 = Q4MF_SCALE(v_scale, t2); \
    } \
    /* Fused in-epilogue FWHT-256 via SLM reuse (stages all 8 rows as BF16 in 32 KiB, 1 barrier). */ \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (hvalid) { \
        Q4MF_EPI_STAGE_BF16(0) Q4MF_EPI_STAGE_BF16(1) Q4MF_EPI_STAGE_BF16(2) Q4MF_EPI_STAGE_BF16(3) \
        Q4MF_EPI_STAGE_BF16(4) Q4MF_EPI_STAGE_BF16(5) Q4MF_EPI_STAGE_BF16(6) Q4MF_EPI_STAGE_BF16(7) \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (hvalid) { \
        Q4MF_EPI_STORE_BF16(dh) Q4MF_EPI_STORE_BF16(dh + 2) Q4MF_EPI_STORE_BF16(dh + 4) Q4MF_EPI_STORE_BF16(dh + 6) \
    } \
}

DEFINE_MANIFOLD_KERNELS(2, 2,  64, q4mf_quant_2b, kMfCb2)
DEFINE_MANIFOLD_KERNELS(3, 3,  96, q4mf_quant_3b, kMfCb3)
DEFINE_MANIFOLD_KERNELS(4, 4, 128, q4mf_quant_4b, kMfCb4)
DEFINE_MANIFOLD_KERNELS(5, 5, 160, q4mf_quant_5b, kMfCb5)

// =========================================================================
// Asymmetric KV: K = INT8, V = Manifold4b (1M-context single-card layout).
//   K row: 256 B INT8 + FP32 scale (260 B), V row: 128 B 4-bit codes + FP32 scale (132 B), per (token, KV head).
//   Both sides live in the rotated domain (Cauchy-Schwarz gain + FWHT-256 on K, FWHT-256 on V), exactly like the
//   symmetric ManifoldKV kernels; only the K row format differs. K has no sink rows: positions 0..3 are INT8 like
//   every other token. V keeps the 4 exact rotated BF16 sink rows ([4, Hkv, 256]).
//   Attention output keeps the stage-2 FP32 layout: mid_o [M, Hq, num_splits, 256], mid_ml [M, Hq, num_splits, 2].
// =========================================================================

// INT8 rotated K: per-(token, head) scale amax / 127, round half to even, clamp +-127 (the rule of
// qwen4_qkv_gate_norm_rope_store_i8, applied after the FWHT). Lane owns dims 8*lane.. and 128 + 8*lane..
__attribute__((always_inline))
inline void q4ki8_store(float8 y0, float8 y1, int lane, global char* restrict dst_row, global float* restrict dst_scale) {
    const float8 a = fmax(fabs(y0), fabs(y1));
    const float m = fmax(fmax(fmax(a.s0, a.s1), fmax(a.s2, a.s3)), fmax(fmax(a.s4, a.s5), fmax(a.s6, a.s7)));
    const float amax = sub_group_reduce_max(m);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    vstore8(convert_char8(clamp(rint(y0 * inv), -127.0f, 127.0f)), 0, dst_row + lane * 8);
    vstore8(convert_char8(clamp(rint(y1 * inv), -127.0f, 127.0f)), 0, dst_row + 128 + lane * 8);
    if (lane == 0) *dst_scale = amax / 127.0f;
}

inline float8 q4ki8_dec8(uint2 w) {
    return convert_float8(as_char8(w));
}

// Grid: (Hq + Hkv, M, 1), Local: (16, 1, 1). Same Q / gate outputs as qwen4_qkv_gate_norm_rope_store_m4.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qkv_gate_rope_ki8_vmf4(
    global const ushort* restrict qkv_gate_in,  // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,    // [M]
    global const float*  restrict inv_freq,     // [32]
    global const ushort* restrict q_norm_w,     // [256] (1+w)
    global const ushort* restrict k_norm_w,     // [256] (1+w)
    global ushort*       restrict q_out,        // [M, Hq, 256] rotated BF16
    global ushort*       restrict gate_out,     // [M, Hq, 256]
    global char*         restrict k_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global uchar*        restrict v_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global float*        restrict k_scale,      // [max_seq, Hkv] FP32
    global float*        restrict v_scale,      // [max_seq, Hkv] FP32
    global ushort*       restrict v_sink,       // [4, Hkv, 256] BF16 rotated
    const int Hq, const int Hkv, const float eps
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int kv_pos = positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;
    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512) : (row + (long)Hq * 512 + (long)hk * 256);
    float8 v0 = q4mf_load_bf16_8(src + lane * 8);
    float8 v1 = q4mf_load_bf16_8(src + 128 + lane * 8);
    const float sq = sub_group_reduce_add(q4mf_dot8(v0, v0) + q4mf_dot8(v1, v1));
    const float inv_r = rsqrt(sq * (1.0f / 256.0f) + eps);
    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    v0 = v0 * inv_r * ((float8)(1.0f) + q4mf_load_bf16_8(nw + lane * 8));
    v1 = v1 * inv_r * ((float8)(1.0f) + q4mf_load_bf16_8(nw + 128 + lane * 8));
    q4mf_partial_rope(&v0, lane, 0, kv_pos, (global const int*)0, m, inv_freq);
    float8 cs0, cs1;
    q4mf_cs_gains(q_norm_w, k_norm_w, lane, &cs0, &cs1);
    if (is_q) {
        v0 *= cs0;
        v1 *= cs1;
        q4mf_fwht256_sg16(&v0, &v1, lane);
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        q4mf_store_bf16_8(qd + lane * 8, v0);
        q4mf_store_bf16_8(qd + 128 + lane * 8, v1);
        global const uint4* gs = (global const uint4*)(row + (long)h * 512 + 256);
        global uint4* gd = (global uint4*)(gate_out + ((long)m * Hq + h) * 256);
        gd[lane]      = gs[lane];
        gd[16 + lane] = gs[16 + lane];
    } else {
        v0 /= cs0;
        v1 /= cs1;
        q4mf_fwht256_sg16(&v0, &v1, lane);
        const long kv_row = (long)kv_pos * Hkv + hk;
        q4ki8_store(v0, v1, lane, k_cache + kv_row * 256, k_scale + kv_row);
        global const ushort* vsrc = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        float8 u0 = q4mf_load_bf16_8(vsrc + lane * 8);
        float8 u1 = q4mf_load_bf16_8(vsrc + 128 + lane * 8);
        q4mf_fwht256_sg16(&u0, &u1, lane);
        const long sink_off = ((long)clamp(kv_pos, 0, 3) * Hkv + hk) * 256;
        q4mf_quant_store_4b(u0, u1, lane, 1, v_cache + kv_row * 128, v_scale + kv_row, kv_pos, v_sink + sink_off);
    }
}

// Decode attention. Grid: (num_splits, Hkv, M), Local: (16 * Hq / Hkv, 1, 1). Same split schedule and outputs as
// qwen4_attn_gqa_m4_d256.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_attn_gqa_ki8_vmf4_d256(
    global const ushort* restrict q_in,         // [M, Hq, 256] rotated BF16
    global const char*   restrict k_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict v_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict k_scale,
    global const float*  restrict v_scale,
    global const ushort* restrict v_sink,       // [4, Hkv, 256] BF16 rotated
    global const int*    restrict positions,
    global float*        restrict mid_o,
    global float*        restrict mid_ml,
    global ushort*       restrict out_direct,
    const int Hq, const int Hkv, const int D, const int num_splits,
    const int sliding_window, const int ring_cap, const float scale
) {
    const int sp   = (int)get_group_id(0);
    const int hkv  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;
    const int pos  = positions[m];
    int row_splits = (sliding_window > 0) ? ((pos < 128) ? 1 : 16)
        : ((pos < 16) ? 1 : ((pos < 128) ? 4 : ((pos < 2048) ? 16 :
          ((pos < 8192) ? 16 : ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    const int t_start = (sliding_window > 0 && pos + 1 > sliding_window) ? (pos + 1 - sliding_window) : 0;
    const int t_end   = pos + 1;
    const int total_len = t_end - t_start;
    const int chunk = (total_len + row_splits - 1) / row_splits;
    const int s0 = t_start + sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;
    const float cb_reg = q4mf_cb_reg_4b(lane);
    global const ushort* qptr = q_in + ((long)m * Hq + hq) * D;
    const float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale;
    const float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale;
    float8 ov0 = (float8)(0.0f);
    float8 ov1 = (float8)(0.0f);
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    // G >= 8 (Qwen4 G=8 and Flash-Next G=12): 8 sub-groups stage 8 tokens' K/V rows into SLM once instead of G times.
    local uint  dk_slm[8][64] __attribute__((aligned(64)));
    local uint  dv_slm[8][32] __attribute__((aligned(64)));
    local float dks_slm[8];
    local float dvs_slm[8];
    if (G >= 8) {
        for (int tb = s0; tb < s1; tb += 8) {
            const int ntok = min(8, s1 - tb);
            if (sg < ntok) {
                const int my_t = tb + sg;
                const int my_slot = (ring_cap > 0) ? (my_t % ring_cap) : my_t;
                const long so_ = (long)my_slot * Hkv + hkv;
                const uint4 kp = intel_sub_group_block_read4((global const uint*)(k_cache + so_ * 256));
                const uint2 vp = intel_sub_group_block_read2((global const uint*)(v_cache + so_ * 128));
                const float ksi = k_scale[so_];
                const float vsi = v_scale[so_];
                dk_slm[sg][lane] = kp.s0; dk_slm[sg][16 + lane] = kp.s1;
                dk_slm[sg][32 + lane] = kp.s2; dk_slm[sg][48 + lane] = kp.s3;
                dv_slm[sg][lane] = vp.s0; dv_slm[sg][16 + lane] = vp.s1;
                if (lane == 0) { dks_slm[sg] = ksi; dvs_slm[sg] = vsi; }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int j = 0; j < ntok; ++j) {
                const int slot = (ring_cap > 0) ? ((tb + j) % ring_cap) : (tb + j);
                const float8 kf0 = q4ki8_dec8(vload2(lane, dk_slm[j]));
                const float8 kf1 = q4ki8_dec8(vload2(16 + lane, dk_slm[j]));
                float8 vf0, vf1;
                float vs;
                if (slot < 4) {
                    const long so = ((long)slot * Hkv + hkv) * 256;
                    vf0 = q4mf_load_bf16_8(v_sink + so + lane * 8);
                    vf1 = q4mf_load_bf16_8(v_sink + so + 128 + lane * 8);
                    vs = 1.0f;
                } else {
                    q4mf_slm_unpack_v_4b(dv_slm[j], lane, cb_reg, &vf0, &vf1);
                    vs = dvs_slm[j];
                }
                const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * dks_slm[j];
                const float new_m = fmax(m_max, sc);
                const float alpha = native_exp2((m_max - new_m) * LOG2E);
                const float beta  = native_exp2((sc - new_m) * LOG2E);
                ov0 = fma(vf0, (float8)(beta * vs), ov0 * alpha);
                ov1 = fma(vf1, (float8)(beta * vs), ov1 * alpha);
                l_sum = fma(l_sum, alpha, beta);
                m_max = new_m;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    } else {
        for (int t = s0; t < s1; ++t) {
            const int slot = (ring_cap > 0) ? (t % ring_cap) : t;
            const long kv_row = (long)slot * Hkv + hkv;
            global const char* kp = k_cache + kv_row * 256;
            const float8 kf0 = convert_float8(vload8(0, kp + lane * 8));
            const float8 kf1 = convert_float8(vload8(0, kp + 128 + lane * 8));
            float8 vf0, vf1;
            float vs;
            if (slot < 4) {
                const long so = ((long)slot * Hkv + hkv) * 256;
                vf0 = q4mf_load_bf16_8(v_sink + so + lane * 8);
                vf1 = q4mf_load_bf16_8(v_sink + so + 128 + lane * 8);
                vs = 1.0f;
            } else {
                const uint2 pv = intel_sub_group_block_read2((global const uint*)(v_cache + kv_row * 128));
                vf0 = q4mf_dec8_4b(pv.s0, cb_reg);
                vf1 = q4mf_dec8_4b(pv.s1, cb_reg);
                vs = v_scale[kv_row];
            }
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * k_scale[kv_row];
            const float new_m = fmax(m_max, sc);
            const float alpha = native_exp2((m_max - new_m) * LOG2E);
            const float beta  = native_exp2((sc - new_m) * LOG2E);
            ov0 = fma(vf0, (float8)(beta * vs), ov0 * alpha);
            ov1 = fma(vf1, (float8)(beta * vs), ov1 * alpha);
            l_sum = fma(l_sum, alpha, beta);
            m_max = new_m;
        }
    }
    q4mf_fwht256_sg16(&ov0, &ov1, lane);
    if (num_splits == 1) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global ushort* dst = out_direct + ((long)m * Hq + hq) * D;
        q4mf_store_bf16_8(dst + lane * 8, ov0 * inv_l);
        q4mf_store_bf16_8(dst + 128 + lane * 8, ov1 * inv_l);
    } else {
        const long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        vstore8(ov0, 0, mid_o + base_o + lane * 8);
        vstore8(ov1, 0, mid_o + base_o + 128 + lane * 8);
        if (lane == 0) {
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}

// Sparse QSA stage 1 over the indexer's selected 4-token groups (+ the causal tail). Grid: (Hkv, num_splits, M),
// Local: (128, 1, 1). Same group schedule, double-buffered SLM staging, and Mid_o / Mid_ml outputs as
// qwen4_qsa_sparse_attn_stage1_m4.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_sparse_s1_ki8_vmf4(
    global const ushort* restrict Q,            // [M, Hq, 256] rotated BF16
    global const char*   restrict K_cache,      // [max_seq, Hkv, 256] INT8 rotated
    global const uchar*  restrict V_cache,      // [max_seq, Hkv, 128] Manifold4b codes
    global const float*  restrict K_scale,
    global const float*  restrict V_scale,
    global const ushort* restrict V_sink,       // [4, Hkv, 256] BF16 rotated
    global const int*    restrict sel_groups,   // [M, 512] group ids, -1 = empty
    global const int*    restrict positions,
    global float*        restrict Mid_o,
    global float*        restrict Mid_ml,
    const int Hq, const int Hkv, const int num_splits, const float scale, const int head_base
) {
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1);
    local uint  k_slm[2][8][64] __attribute__((aligned(64)));
    local uint  v_slm[2][8][32] __attribute__((aligned(64)));
    local float ks_slm[2][8];
    local float vs_slm[2][8];
    local int   tp_slm[2][8];
    local int   g_slm[64];
    const int pos  = positions[m];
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
    const float cb_reg = q4mf_cb_reg_4b(lane);
    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256;
    const float8 qv0 = q4mf_load_bf16_8(qptr + lane * 8) * scale;
    const float8 qv1 = q4mf_load_bf16_8(qptr + 128 + lane * 8) * scale;
    float8 ov0 = (float8)(0.0f);
    float8 ov1 = (float8)(0.0f);
    const float LOG2E = 1.4426950408889634f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    int bi = 0;
    int cur_ntok = 0;
    {
        int tp = -1;
        int _nt = 0, _grps = 0;
        while (bi < nb && _grps < 2) {
            const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
            ++bi;
            if (_g == -1) continue;
            const int _bp = (_g == -2) ? tail_start : (_g << 2);
            const int _gl = (_g == -2) ? tail_len : 4;
            if (sg >= _nt && sg < _nt + _gl) tp = _bp + (sg - _nt);
            _nt += _gl;
            ++_grps;
        }
        cur_ntok = _nt;
        const long so_ = (long)max(tp, 0) * Hkv + hkv;
        const uint4 kp = intel_sub_group_block_read4((global const uint*)(K_cache + so_ * 256));
        const uint2 vp = intel_sub_group_block_read2((global const uint*)(V_cache + so_ * 128));
        const float ksi = K_scale[so_];
        const float vsi = V_scale[so_];
        if (tp >= 0) {
            k_slm[0][sg][lane] = kp.s0; k_slm[0][sg][16 + lane] = kp.s1;
            k_slm[0][sg][32 + lane] = kp.s2; k_slm[0][sg][48 + lane] = kp.s3;
            v_slm[0][sg][lane] = vp.s0; v_slm[0][sg][16 + lane] = vp.s1;
            if (lane == 0) { ks_slm[0][sg] = ksi; vs_slm[0][sg] = vsi; tp_slm[0][sg] = tp; }
        }
    }
    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp = -1;
        {
            int _nt = 0, _grps = 0;
            while (bi < nb && _grps < 2) {
                const int _g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2);
                ++bi;
                if (_g == -1) continue;
                const int _bp = (_g == -2) ? tail_start : (_g << 2);
                const int _gl = (_g == -2) ? tail_len : 4;
                if (sg >= _nt && sg < _nt + _gl) nxt_tp = _bp + (sg - _nt);
                _nt += _gl;
                ++_grps;
            }
            nxt_ntok = _nt;
        }
        const long nso_ = (long)max(nxt_tp, 0) * Hkv + hkv;
        const uint4 nkp = intel_sub_group_block_read4((global const uint*)(K_cache + nso_ * 256));
        const uint2 nvp = intel_sub_group_block_read2((global const uint*)(V_cache + nso_ * 128));
        const float nksi = K_scale[nso_];
        const float nvsi = V_scale[nso_];
        for (int t = 0; t < cur_ntok; ++t) {
            const int tp = tp_slm[cur_buf][t];
            const float8 kf0 = q4ki8_dec8(vload2(lane, k_slm[cur_buf][t]));
            const float8 kf1 = q4ki8_dec8(vload2(16 + lane, k_slm[cur_buf][t]));
            float8 vf0, vf1;
            float vs;
            if (tp < 4) {
                const long so = ((long)tp * Hkv + hkv) * 256;
                vf0 = q4mf_load_bf16_8(V_sink + so + lane * 8);
                vf1 = q4mf_load_bf16_8(V_sink + so + 128 + lane * 8);
                vs = 1.0f;
            } else {
                q4mf_slm_unpack_v_4b(v_slm[cur_buf][t], lane, cb_reg, &vf0, &vf1);
                vs = vs_slm[cur_buf][t];
            }
            const float sc = sub_group_reduce_add(q4mf_dot8(qv0, kf0) + q4mf_dot8(qv1, kf1)) * ks_slm[cur_buf][t];
            const float new_m = fmax(m_max, sc);
            const float alpha = native_exp2((m_max - new_m) * LOG2E);
            const float p_val = native_exp2((sc - new_m) * LOG2E);
            ov0 = fma(vf0, (float8)(p_val * vs), ov0 * alpha);
            ov1 = fma(vf1, (float8)(p_val * vs), ov1 * alpha);
            l_sum = fma(l_sum, alpha, p_val);
            m_max = new_m;
        }
        if (nxt_tp >= 0) {
            k_slm[nxt_buf][sg][lane] = nkp.s0; k_slm[nxt_buf][sg][16 + lane] = nkp.s1;
            k_slm[nxt_buf][sg][32 + lane] = nkp.s2; k_slm[nxt_buf][sg][48 + lane] = nkp.s3;
            v_slm[nxt_buf][sg][lane] = nvp.s0; v_slm[nxt_buf][sg][16 + lane] = nvp.s1;
            if (lane == 0) { ks_slm[nxt_buf][sg] = nksi; vs_slm[nxt_buf][sg] = nvsi; tp_slm[nxt_buf][sg] = nxt_tp; }
        }
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    if (head_base + sg < gqa) {
        q4mf_fwht256_sg16(&ov0, &ov1, lane);
        const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
        vstore8(ov0, 0, Mid_o + mo + lane * 8);
        vstore8(ov1, 0, Mid_o + mo + 128 + lane * 8);
        if (lane == 0) {
            const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
            Mid_ml[ml + 0] = m_max;
            Mid_ml[ml + 1] = l_sum;
        }
    }
}

// =========================================================================
// Asymmetric K = INT8 / V = Manifold4b XMX FlashAttention prefill v2.
//   Grid: ((M + 7) / 8, Hkv, 1), Local: (256, 1, 1) [16 SGs = 8 GQA heads x 2 D-halves].
//   qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12: same grid, Local (384, 1, 1) [24 SGs = 12 GQA heads x 2 D-halves], so a
//   gqa = 12 model stages each K/V tile once instead of once per 8-head pass. Both kernels run one body: subgroup
//   (head, D-half) does the same arithmetic on the same SLM tile, so the output bits match the two-pass launch.
//   Covers both dense (is_sparse = 0) and sparse QSA (is_sparse = 1, union_g / union_mask / union_cnt).
//   K is rotated INT8 with no sink rows (positions 0..3 use k_cache + k_scale like every other token;
//   INT8 -> BF16 conversion is exact). V is rotated Manifold4b with 4 exact rotated BF16 sink rows in
//   v_sink (positions 0..3 use v_sink with vs = 1.0f; positions >= 4 decode via the 16 KiB BF16 LUT with
//   v_scale). Fused in-epilogue FWHT-256 unrotates output back to model space in BF16.
// =========================================================================
#define Q4KI8_SCALE(S, TL) (((TL) >= 0) ? (S)[(ulong)(uint)(TL) * (ulong)(uint)Hkv + hk] : 0.0f)
#define Q4KI8_PRE_K_LOAD(TL) \
    if ((TL) >= 0) kr8 = vload4(0, (global const uint*)(kc + (ulong)(uint)(TL) * (ulong)(uint)kv_tok_k));
#define Q4KI8_PRE_K_STORE(B) \
    intel_sub_group_block_write8( \
        k_slm + (B) * Q4MF_PRE_KT + sg * 128, \
        as_uint8(intel_convert_bfloat1616_as_ushort16(convert_float16(as_char16(kr8)))) \
    );

#define Q4KI8_PRE_PARAMS \
    global const ushort* restrict q_in,       /* [M, Hq, 256] rotated BF16 */ \
    global const char*   restrict k_cache,    /* [max_seq, Hkv, 256] INT8 rotated */ \
    global const uchar*  restrict v_cache,    /* [max_seq, Hkv, 128] Manifold4b codes */ \
    global const float*  restrict k_scale,    /* [max_seq, Hkv] FP32 */ \
    global const float*  restrict v_scale,    /* [max_seq, Hkv] FP32 */ \
    global const ushort* restrict v_sink,     /* [4, Hkv, 256] BF16 rotated */ \
    global const int*    restrict union_g,    /* [num_tiles, 4096] */ \
    global const uchar*  restrict union_mask, /* [num_tiles, 4096] */ \
    global const int*    restrict union_cnt,  /* [num_tiles] */ \
    global const int*    restrict positions,  /* [M] */ \
    global ushort*       restrict out_direct, /* [M, Hq, 256] unrotated BF16 */ \
    const int M, const int Hq, const int Hkv, const float scale, const int is_sparse
#define Q4KI8_PRE_ARGS \
    q_in, k_cache, v_cache, k_scale, v_scale, v_sink, union_g, union_mask, union_cnt, positions, out_direct, \
    M, Hq, Hkv, scale, is_sparse

// N_SG subgroups compute N_SG / 2 heads from head_base; subgroups 0..15 stage K/V (16 tokens x 256 dims per tile).
// x_tile is the per-buffer size of the score exchange (N_SG * 128 floats). The caller fills lut_slm and syncs.
__attribute__((always_inline))
inline void q4ki8_xmx_prefill_v2_body(
    Q4KI8_PRE_PARAMS, const int head_base,
    local uint* slm_raw, local const uint* lut_slm, const int N_SG, const int x_tile
) {
    local uint*  k_slm      = slm_raw;
    local uint*  v_slm      = slm_raw + 2 * Q4MF_PRE_KT;
    local float* x_slm      = (local float*)(slm_raw + 2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT);
    local uint*  fwht_u_slm = slm_raw;
    const int wg_q   = (int)get_group_id(0);
    const int hk     = (int)get_group_id(1);
    const int sg     = (int)get_sub_group_id();
    const int lane   = (int)get_sub_group_local_id();
    const int stage  = (N_SG == 16) || (sg < 16);
    const int gqa_h  = sg >> 1;
    const int dh     = sg & 1;
    const int gqa_n  = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq     = hk * gqa_n + head_base + gqa_h;
    const int m0     = wg_q * 8;
    const int q_cnt  = min(8, M - m0);
    const int kv_tok_k = Hkv * 256;
    const int kv_tok   = Hkv * 128; // used by Q4MF_PRE_V_LOAD_{A,B}_4
    const int vp     = sg & 7;
    const int vh     = sg >> 3;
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
    global const int*   ug = union_g + (long)wg_q * 4096;
    global const uchar* um = union_mask + (long)wg_q * 4096;
    int k_end = 0, n_union = 0, n_main = 0, tail_min = 0, tail_span = 0, n_tiles;
    if (!is_sparse) {
        k_end = pos_last + 1;
        n_tiles = (k_end + 15) >> 4;
    } else {
        n_union = union_cnt[wg_q];
        n_main = (n_union + 3) >> 2;
        tail_min = ((pr.s0 + 1) >> 2) * 4;
        tail_span = min(pos_last - tail_min + 1, 16);
        n_tiles = n_main + ((tail_span > 0) ? 1 : 0);
    }
    uint4 kr8 = (uint4)(0u);
    global const uchar* kc = (global const uchar*)k_cache + (long)hk * 256 + sg * 16;
    Q4MF_PRE_V_DECL_4(vh)
    int ta_cur = -1, tb_cur = -1;
    uint  gw = 0u, gw_nxt = 0u;
    uchar mw = 0,  mw_nxt = 0;
    if (is_sparse && n_union > 0) {
        gw_nxt = intel_sub_group_block_read((global const uint*)ug);
        mw_nxt = intel_sub_group_block_read_uc(um);
    }
    int t0, t1, t2, t3;
    uint _am0, _am1, _am2, _am3;
    Q4MF_TILE(0, t0, _am0);
    Q4MF_TILE(1, t1, _am1);
    Q4MF_TILE(2, t2, _am2);
    Q4MF_TILE(3, t3, _am3);
    uint am_q = (_am0 & 0xFFu) | ((_am1 & 0xFFu) << 8) | ((_am2 & 0xFFu) << 16) | ((_am3 & 0xFFu) << 24);
    if (stage) {
        Q4KI8_PRE_K_LOAD(t0); Q4KI8_PRE_K_STORE(0);
        Q4KI8_PRE_K_LOAD(t1); Q4KI8_PRE_K_STORE(1);
        Q4MF_LOAD_V(4, t0); Q4MF_STORE_V(4, 0, ta_cur, tb_cur);
        Q4KI8_PRE_K_LOAD(t2);
        Q4MF_LOAD_V(4, t1);
    }
    float ks0 = Q4KI8_SCALE(k_scale, t0), ks1 = Q4KI8_SCALE(k_scale, t1), ks2 = Q4KI8_SCALE(k_scale, t2);
    float vs0 = Q4MF_SCALE(v_scale, t0),  vs1 = Q4MF_SCALE(v_scale, t1),  vs2 = Q4MF_SCALE(v_scale, t2);
    short8 q0 = (short8)(0), q1 = (short8)(0), q2 = (short8)(0), q3 = (short8)(0);
    short8 q4 = (short8)(0), q5 = (short8)(0), q6 = (short8)(0), q7 = (short8)(0);
    if (hvalid) {
        #define Q4KI8_LOAD_Q_ROW(R) if ((R) < q_cnt) { \
            const ushort8 _qv = intel_sub_group_block_read_us8(q_in + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 128); \
            q0.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s0) * scale); \
            q1.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s1) * scale); \
            q2.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s2) * scale); \
            q3.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s3) * scale); \
            q4.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s4) * scale); \
            q5.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s5) * scale); \
            q6.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s6) * scale); \
            q7.s##R = (short)f32_to_bf16(bf16_to_f32(_qv.s7) * scale); \
        }
        Q4KI8_LOAD_Q_ROW(0) Q4KI8_LOAD_Q_ROW(1) Q4KI8_LOAD_Q_ROW(2) Q4KI8_LOAD_Q_ROW(3)
        Q4KI8_LOAD_Q_ROW(4) Q4KI8_LOAD_Q_ROW(5) Q4KI8_LOAD_Q_ROW(6) Q4KI8_LOAD_Q_ROW(7)
        #undef Q4KI8_LOAD_Q_ROW
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);
    local const uint*  kqp = k_slm + 1024 * dh;
    local const uint*  vqp = v_slm + 1024 * dh;
    local uint*        xwp = (local uint*)(x_slm + sg * 128);
    local const uint*  xrp = (local const uint*)(x_slm + (sg ^ 1) * 128);
    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc = (float8)(0.0f);
        if (hvalid) {
            local const uint* kb = kqp + cur * Q4MF_PRE_KT;
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q0, as_int8(intel_sub_group_block_read8(kb + 128 * 0)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q1, as_int8(intel_sub_group_block_read8(kb + 128 * 1)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q2, as_int8(intel_sub_group_block_read8(kb + 128 * 2)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q3, as_int8(intel_sub_group_block_read8(kb + 128 * 3)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q4, as_int8(intel_sub_group_block_read8(kb + 128 * 4)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q5, as_int8(intel_sub_group_block_read8(kb + 128 * 5)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q6, as_int8(intel_sub_group_block_read8(kb + 128 * 6)), sc);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(q7, as_int8(intel_sub_group_block_read8(kb + 128 * 7)), sc);
            intel_sub_group_block_write8(xwp + cur * x_tile, as_uint8(sc));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (stage) {
            Q4KI8_PRE_K_STORE(cur);
            Q4KI8_PRE_K_LOAD(t3);
            Q4MF_STORE_V(4, cur ^ 1, ta_cur, tb_cur);
            Q4MF_LOAD_V(4, t2);
        }
        if (hvalid) {
            sc += as_float8(intel_sub_group_block_read8(xrp + cur * x_tile));
            sc *= ks0;
            const uint _amc = am_q & 0xFFu;
            if (is_sparse || sub_group_ballot((_amc | inv_rows) != 0xFFu).x != 0u) {
                sc.s0 = ((_amc >> 0) & 1u) ? sc.s0 : -1e30f; sc.s1 = ((_amc >> 1) & 1u) ? sc.s1 : -1e30f;
                sc.s2 = ((_amc >> 2) & 1u) ? sc.s2 : -1e30f; sc.s3 = ((_amc >> 3) & 1u) ? sc.s3 : -1e30f;
                sc.s4 = ((_amc >> 4) & 1u) ? sc.s4 : -1e30f; sc.s5 = ((_amc >> 5) & 1u) ? sc.s5 : -1e30f;
                sc.s6 = ((_amc >> 6) & 1u) ? sc.s6 : -1e30f; sc.s7 = ((_amc >> 7) & 1u) ? sc.s7 : -1e30f;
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
                o0 *= al; o1 *= al; o2 *= al; o3 *= al; o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p = native_exp2((sc - m_max) * LOG2E);
            lp += p;
            const short8 pb = as_short8(intel_convert_bfloat168_as_ushort8(p * vs0));
            local const uint* vb_ = vqp + cur * Q4MF_PRE_VT;
            o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 0)), o0);
            o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 1)), o1);
            o2 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 2)), o2);
            o3 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 3)), o3);
            o4 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 4)), o4);
            o5 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 5)), o5);
            o6 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 6)), o6);
            o7 = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, as_int8(intel_sub_group_block_read8(vb_ + 128 * 7)), o7);
        }
        t2 = t3;
        uint _am_n;
        Q4MF_TILE(i + 4, t3, _am_n);
        am_q = (am_q >> 8) | ((_am_n & 0xFFu) << 24);
        ks0 = ks1; ks1 = ks2; ks2 = Q4KI8_SCALE(k_scale, t2);
        vs0 = vs1; vs1 = vs2; vs2 = Q4MF_SCALE(v_scale, t2);
    }
    // Fused in-epilogue FWHT-256 via SLM reuse (stages all 8 rows as BF16 in 32 KiB, 1 barrier).
    barrier(CLK_LOCAL_MEM_FENCE);
    if (hvalid) {
        Q4MF_EPI_STAGE_BF16(0) Q4MF_EPI_STAGE_BF16(1) Q4MF_EPI_STAGE_BF16(2) Q4MF_EPI_STAGE_BF16(3)
        Q4MF_EPI_STAGE_BF16(4) Q4MF_EPI_STAGE_BF16(5) Q4MF_EPI_STAGE_BF16(6) Q4MF_EPI_STAGE_BF16(7)
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (hvalid) {
        Q4MF_EPI_STORE_BF16(dh) Q4MF_EPI_STORE_BF16(dh + 2) Q4MF_EPI_STORE_BF16(dh + 4) Q4MF_EPI_STORE_BF16(dh + 6)
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_qsa_xmx_prefill_v2_ki8_vmf4(Q4KI8_PRE_PARAMS, const int head_base) {
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4MF_PRE_XT] __attribute__((aligned(64)));
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    Q4MF_LUT_DECL_4(lut_slm, 0)
    q4ki8_xmx_prefill_v2_body(Q4KI8_PRE_ARGS, head_base, slm_raw, lut_slm, 16, Q4MF_PRE_XT);
}

// gqa = 12 in one pass: 24 subgroups, heads 0..11. The 48 KiB FWHT epilogue (12 heads x 8 rows x 256 BF16) fits the
// 56 KiB of K/V/score buffers it reuses.
// DG2/Xe1: SLM 72 KiB > the 64 KiB per-workgroup limit, so the module would be rejected at zeModuleCreate on DG2.
// acm_g10 keeps the two-pass 8-head kernel above (qwen4_qsa_xmx_prefill_v2_ki8_vmf4), which stages the same
// operands through the same body and produces bit-identical output.
#define Q4KI8_G12_XT (24 * 128)
#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(384, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12(Q4KI8_PRE_PARAMS) {
    local uint slm_raw[2 * Q4MF_PRE_KT + 2 * Q4MF_PRE_VT + 2 * Q4KI8_G12_XT] __attribute__((aligned(64)));
    local uint lut_slm[4096] __attribute__((aligned(64)));
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    if (sg < 16) Q4MF_LUT_FILL_4(lut_slm)
    barrier(CLK_LOCAL_MEM_FENCE);
    q4ki8_xmx_prefill_v2_body(Q4KI8_PRE_ARGS, 0, slm_raw, lut_slm, 24, Q4KI8_G12_XT);
}
#endif // !XE_TARGET_DG2 (g12: 72 KiB SLM)
#undef Q4KI8_G12_XT
#undef Q4KI8_PRE_ARGS
#undef Q4KI8_PRE_PARAMS
#undef Q4KI8_PRE_K_STORE
#undef Q4KI8_PRE_K_LOAD
#undef Q4KI8_SCALE
