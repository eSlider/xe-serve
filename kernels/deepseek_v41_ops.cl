// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// ============================================================================================================
// DeepSeek-V4.1-Flash Xe2 kernels (bmg_g21 / bmg_g31). Every kernel ports one operation of the official
// inference/model.py + inference/kernel.py and keeps its rounding points:
//   * FP8 e4m3 activations with one ue8m0 (power-of-two) scale per 32 values (act_quant, round_scale)
//   * FP8 e4m3 weights with one ue8m0 scale per 32x32 block; MXFP4 (e2m1, low nibble first) weights with one ue8m0
//     scale per 32 along K. Xe2 has no FP8 / FP4 DPAS: codes are decoded to fp32 in registers. Every product of two
//     decoded codes is exact in fp32 and every scale is a power of two, so only the fp32 summation order differs
//     from the reference.
//   * mHC (hc_mult 4, Sinkhorn 20), sparse MQA attention (head_dim 512, sinks, bf16-rounded probabilities in
//     64-wide blocks), compressor pooling, the indexer score, block-candidate pre-selection, sorted top-k,
//     sqrtsoftplus / noaux_tc router, SwiGLU with swiglu_limit, Engram gate and injection.
// Sub-group size 16 everywhere.
// ============================================================================================================

#define SG 16

inline float bf2f(ushort b) { return as_float(((uint)b) << 16); }
inline ushort f2bf(float f) {           // round to nearest even, no NaN special-casing (matches the other packs)
    uint u = as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float bfr(float f) { return bf2f(f2bf(f)); }

// e4m3fn code -> fp32 (exact). Half has the same mantissa width headroom: rebias by 2^8.
inline float e4m3_to_f(uint c) {
    ushort h = (ushort)(((c & 0x7Fu) << 7) | ((c & 0x80u) << 8));
    return convert_float(as_half(h)) * 256.0f;
}
// e2m1 code (4 bits) -> fp32 (exact): rebias by 2^14.
inline float e2m1_to_f(uint c) {
    ushort h = (ushort)(((c & 7u) << 9) | ((c & 8u) << 12));
    return convert_float(as_half(h)) * 16384.0f;
}
// ue8m0 code -> 2^(c - 127)
inline float e8m0_to_f(uint c) { return c == 0u ? 0x1p-127f : as_float((c & 0xFFu) << 23); }
inline uint f_to_e8m0(float pow2) { return (as_uint(pow2) >> 23) & 0xFFu; }

// fast_round_scale: 2^ceil(log2(v)) from the IEEE bits
inline float pow2_ceil(float v) {
    uint b = as_uint(v);
    int e = (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    return as_float((uint)(e + 127) << 23);
}

// fp32 (|x| <= 448) -> e4m3fn code, round to nearest even
inline uint f_to_e4m3(float x) {
    uint sign = (as_uint(x) >> 24) & 0x80u;
    float a = fabs(x);
    if (a < 0x1p-6f) {
        uint m = (uint)rint(a * 512.0f);   // subnormal quantum 2^-9; m == 8 is the smallest normal, same code
        return sign | m;
    }
    uint b = as_uint(a);
    uint r = (b + 0x7FFFFu + ((b >> 20) & 1u)) & 0xFFF00000u;
    uint e = (r >> 23) - 120u;             // - 127 + 7
    return sign | (e << 3) | ((r >> 20) & 7u);
}
// fp32 (|x| <= 6) -> nearest e2m1 value (RNE ties), as fp32
inline float f_to_e2m1_val(float v) {
    float a = fabs(v), o = 0.0f;
    o = a > 0.25f ? 0.5f : o;
    o = a >= 0.75f ? 1.0f : o;
    o = a > 1.25f ? 1.5f : o;
    o = a >= 1.75f ? 2.0f : o;
    o = a > 2.5f ? 3.0f : o;
    o = a >= 3.5f ? 4.0f : o;
    o = a > 5.0f ? 6.0f : o;
    return copysign(o, v);
}

inline float silu_f(float g) { return g / (1.0f + exp(-g)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// ------------------------------------------------------------------------------------------------------------
// RMSNorm (model.RMSNorm): bf16 in, fp32 statistics, weight * (x * rsqrt(mean(x^2) + eps)), bf16 out.
// One work-group (128 threads) per row.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_rmsnorm_bf16(const global ushort* x, const global ushort* w, global ushort* y,
                               const int N, const int x_stride, const int y_stride, const float eps) {
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    local float part[8];
    const global ushort* xr = x + (size_t)row * x_stride;
    float s = 0.0f;
    for (int i = lid; i < N; i += 128) { float v = bf2f(xr[i]); s += v * v; }
    s = sub_group_reduce_add(s);
    if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = 1.0f / sqrt(tot / (float)N + eps);
    global ushort* yr = y + (size_t)row * y_stride;
    for (int i = lid; i < N; i += 128) yr[i] = f2bf(bf2f(w[i]) * (bf2f(xr[i]) * r));
}

// ------------------------------------------------------------------------------------------------------------
// act_quant(block 32, ue8m0): one sub-group per 32-value block, 2 values per lane.
// mode 0: codes + scales (linear input). mode 1: in-place quant + dequant back to bf16 (x is overwritten).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_act_quant_fp8(global ushort* x, global uchar* q, global uchar* s,
                                const int K, const int n_blocks, const int mode) {
    const int blk = get_global_id(0) / SG;
    if (blk >= n_blocks) return;
    const int lane = get_sub_group_local_id();
    const int row = blk / (K / 32), kb = blk % (K / 32);
    const size_t base = (size_t)row * K + (size_t)kb * 32 + 2 * lane;
    const float v0 = bf2f(x[base]), v1 = bf2f(x[base + 1]);
    float amax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
    amax = fmax(amax, 1e-4f);
    const float sc = pow2_ceil(amax * (1.0f / 448.0f));
    const uint c0 = f_to_e4m3(clamp(v0 / sc, -448.0f, 448.0f));
    const uint c1 = f_to_e4m3(clamp(v1 / sc, -448.0f, 448.0f));
    if (mode == 0) {
        q[base] = (uchar)c0;
        q[base + 1] = (uchar)c1;
        if (lane == 0) s[blk] = (uchar)f_to_e8m0(sc);
    } else {
        x[base] = f2bf(e4m3_to_f(c0) * sc);
        x[base + 1] = f2bf(e4m3_to_f(c1) * sc);
    }
}

// ------------------------------------------------------------------------------------------------------------
// fp4_act_quant in place. mode 0: ue8m0 scale per 32 (indexer q / k). mode 1: e4m3 scale per 16 (compressed KV).
// One sub-group per block of 32 values (mode 1 handles two 16-value groups, one per half sub-group).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_fp4_qdq(global ushort* x, const int n_blocks32, const int mode) {
    const int blk = get_global_id(0) / SG;
    if (blk >= n_blocks32) return;
    const int lane = get_sub_group_local_id();
    const size_t base = (size_t)blk * 32 + 2 * lane;
    const float v0 = bf2f(x[base]), v1 = bf2f(x[base + 1]);
    const float m = fmax(fabs(v0), fabs(v1));
    float sc;
    if (mode == 0) {
        const float amax = fmax(sub_group_reduce_max(m), 6.0f * 0x1p-126f);
        sc = pow2_ceil(amax * (1.0f / 6.0f));
    } else {
        // lanes 0..7 own values 0..15, lanes 8..15 own values 16..31
        float h = m;
        h = fmax(h, sub_group_shuffle_xor(h, 1));
        h = fmax(h, sub_group_shuffle_xor(h, 2));
        h = fmax(h, sub_group_shuffle_xor(h, 4));
        const float amax = fmax(h, 6.0f * 0x1p-9f);
        sc = e4m3_to_f(f_to_e4m3(amax / 6.0f));
    }
    x[base] = f2bf(f_to_e2m1_val(clamp(v0 / sc, -6.0f, 6.0f)) * sc);
    x[base + 1] = f2bf(f_to_e2m1_val(clamp(v1 / sc, -6.0f, 6.0f)) * sc);
}

// ------------------------------------------------------------------------------------------------------------
// FP8 x FP8 block-scaled linear: y[m, n] = sum_kb (xq[m, kb] . w[n, kb]) * xs[m, kb] * ws[n / 32, kb], bf16 out.
// One sub-group per output row n and per tile of up to 8 rows m. Each lane reads 16 contiguous codes (half a block).
// Grouped form (wo_a): with group_n > 0, output row n reads activation columns [(n / group_n) * K, +K).
// ------------------------------------------------------------------------------------------------------------
#define LIN_MT 8
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_fp8_linear(const global uchar* xq, const global uchar* xs, const global uchar* w,
                             const global uchar* ws, global ushort* y,
                             const int M, const int N, const int K, const int x_stride, const int group_n,
                             const int y_stride) {
    const int n = get_global_id(0) / SG;
    if (n >= N) return;
    const int lane = get_sub_group_local_id();
    const int m0 = get_global_id(1) * LIN_MT;
    const int KB = K / 32;
    const int kcol0 = group_n > 0 ? (n / group_n) * K : 0;
    const global uchar* wr = w + (size_t)n * K;
    const global uchar* wsr = ws + (size_t)(n / 32) * KB;
    float acc[LIN_MT];
    for (int i = 0; i < LIN_MT; ++i) acc[i] = 0.0f;
    // lane -> (block offset 0..7 within an 8-block step, half 0/1)
    const int bsub = lane >> 1, hh = lane & 1;
    for (int kb0 = 0; kb0 < KB; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < KB) {
            const uint4 wv = *(const global uint4*)(wr + kb * 32 + hh * 16);
            const float wsc = e8m0_to_f(wsr[kb]);
            float wf[16];
            const uint wwv[4] = {wv.x, wv.y, wv.z, wv.w};
            for (int j = 0; j < 4; ++j)
                for (int b = 0; b < 4; ++b) wf[j * 4 + b] = e4m3_to_f((wwv[j] >> (8 * b)) & 0xFFu);
            for (int i = 0; i < LIN_MT; ++i) {
                const int m = m0 + i;
                if (m < M) {
                    const global uchar* xr = xq + (size_t)m * x_stride + kcol0;
                    const uint4 xv = *(const global uint4*)(xr + kb * 32 + hh * 16);
                    const uint xxv[4] = {xv.x, xv.y, xv.z, xv.w};
                    float p = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int b = 0; b < 4; ++b) p += e4m3_to_f((xxv[j] >> (8 * b)) & 0xFFu) * wf[j * 4 + b];
                    const float xsc = e8m0_to_f(xs[(size_t)m * (x_stride / 32) + kcol0 / 32 + kb]);
                    acc[i] += p * (xsc * wsc);
                }
            }
        }
    }
    for (int i = 0; i < LIN_MT; ++i) {
        const float t = sub_group_reduce_add(acc[i]);
        const int m = m0 + i;
        if (lane == 0 && m < M) y[(size_t)m * y_stride + n] = f2bf(t);
    }
}

// ------------------------------------------------------------------------------------------------------------
// MXFP4 x FP8 linear (fp4_gemm): w packed [N, K/2] (low nibble = even k), ws ue8m0 [N, K/32].
// Dense form: rows m of xq. MoE form (dsv41_moe_fp4_linear): tiles of pairs sharing one expert slot in a slab.
// ------------------------------------------------------------------------------------------------------------
inline void fp4_dot_tile(const global uchar* xq, const global uchar* xs, const int x_stride,
                         const global uchar* wr, const global uchar* wsr, const int KB,
                         const global int* rows, const int r0, const int nr, float* acc) {
    const int lane = get_sub_group_local_id();
    const int bsub = lane >> 1, hh = lane & 1;
    for (int kb0 = 0; kb0 < KB; kb0 += 8) {
        const int kb = kb0 + bsub;
        if (kb < KB) {
            const uint2 wv = *(const global uint2*)(wr + kb * 16 + hh * 8);
            const float wsc = e8m0_to_f(wsr[kb]);
            float wf[16];
            const uint wwv[2] = {wv.x, wv.y};
            for (int j = 0; j < 2; ++j)
                for (int b = 0; b < 8; ++b) wf[j * 8 + b] = e2m1_to_f((wwv[j] >> (4 * b)) & 0xFu);
            for (int i = 0; i < LIN_MT; ++i) {
                if (i < nr) {
                    const int m = rows ? rows[r0 + i] : r0 + i;
                    const global uchar* xr = xq + (size_t)m * x_stride;
                    const uint4 xv = *(const global uint4*)(xr + kb * 32 + hh * 16);
                    const uint xxv[4] = {xv.x, xv.y, xv.z, xv.w};
                    float p = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int b = 0; b < 4; ++b) p += e4m3_to_f((xxv[j] >> (8 * b)) & 0xFFu) * wf[j * 4 + b];
                    const float xsc = e8m0_to_f(xs[(size_t)m * (x_stride / 32) + kb]);
                    acc[i] += p * (xsc * wsc);
                }
            }
        }
    }
}

__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_fp4_linear(const global uchar* xq, const global uchar* xs, const global uchar* w,
                             const global uchar* ws, global ushort* y, const int M, const int N, const int K) {
    const int n = get_global_id(0) / SG;
    if (n >= N) return;
    const int m0 = get_global_id(1) * LIN_MT;
    const int KB = K / 32;
    float acc[LIN_MT];
    for (int i = 0; i < LIN_MT; ++i) acc[i] = 0.0f;
    fp4_dot_tile(xq, xs, K, w + (size_t)n * (K / 2), ws + (size_t)n * KB, KB, 0, m0, min(LIN_MT, M - m0), acc);
    for (int i = 0; i < LIN_MT; ++i) {
        const float t = sub_group_reduce_add(acc[i]);
        if (get_sub_group_local_id() == 0 && m0 + i < M) y[(size_t)(m0 + i) * N + n] = f2bf(t);
    }
}

// tiles[t] = (slot, first pair, pair count <= 8). rows[p] = activation row of pair p (token for w1/w3, pair for w2).
// A slot holds one expert: [w_off: N x K/2 codes][s_off: N x K/32 scales] at slab + slot * slot_bytes.
// Output y[p, n] (bf16, row stride N).
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_moe_fp4_linear(const global uchar* xq, const global uchar* xs, const global uchar* slab,
                                 const global int* tiles, const global int* rows, global ushort* y,
                                 const int N, const int K, const ulong slot_bytes, const ulong w_off,
                                 const ulong s_off) {
    const int n = get_global_id(0) / SG;
    if (n >= N) return;
    const int t = get_global_id(1);
    const int slot = tiles[3 * t], p0 = tiles[3 * t + 1], np = tiles[3 * t + 2];
    const int KB = K / 32;
    const global uchar* base = slab + (ulong)slot * slot_bytes;
    float acc[LIN_MT];
    for (int i = 0; i < LIN_MT; ++i) acc[i] = 0.0f;
    fp4_dot_tile(xq, xs, K, base + w_off + (size_t)n * (K / 2), base + s_off + (size_t)n * KB, KB, rows, p0, np, acc);
    for (int i = 0; i < LIN_MT; ++i) {
        const float r = sub_group_reduce_add(acc[i]);
        if (get_sub_group_local_id() == 0 && i < np) y[(size_t)(p0 + i) * N + n] = f2bf(r);
    }
}

// ------------------------------------------------------------------------------------------------------------
// XeBit3 (xebit3_g16_v1) routed experts, the opt-in compressed alternative to MXFP4 (schema doc, "XeBit3 experts").
// Activations: the reference FP8 quant-dequant (dsv41_act_quant_fp8 mode 1), then the per-128 rotation
//   xr[k] = (H128 . (sign (.) x))[k] / sqrt(128), H128 the Sylvester Hadamard matrix, element index j * 16 + lane.
// Weights per projection: q_pack [3K/32, N] int32 (per 32 weights: word 0 = 2 low bits of weights 0-15, word 1 = of
// 16-31, word 2 = high bits, 0-15 in bits 0-15 and 16-31 in bits 16-31), u_pack [K/64, N] u16 (4-bit G16 micro-scales,
// group g of a 64-run in bits 4g..4g+3), d_row [N] f32, optional bias_corr [N] f32.
//   y[n] = d[n] * sum_g (u_g + 1) * sum_{k in g} xr[k] * (q_k - 4) + bias_corr[n]
// ------------------------------------------------------------------------------------------------------------
inline void fwht128_sg16(float v[8], const int lane) {
    for (int b = 1; b < 16; b <<= 1)
        for (int j = 0; j < 8; j++) {
            const float o = sub_group_shuffle_xor(v[j], b);
            v[j] = (lane & b) ? (o - v[j]) : (v[j] + o);
        }
    for (int j = 0; j < 8; j += 2) { const float a = v[j], c = v[j + 1]; v[j] = a + c; v[j + 1] = a - c; }
    for (int j = 0; j < 8; j += 4)
        for (int i = 0; i < 2; ++i) { const float a = v[j + i], c = v[j + i + 2]; v[j + i] = a + c; v[j + i + 2] = a - c; }
    for (int j = 0; j < 4; j++) {
        const float a = v[j], c = v[j + 4];
        v[j] = (a + c) * 0.088388347648f;
        v[j + 4] = (a - c) * 0.088388347648f;
    }
}

// grid (K / 128, M): one sub-group per 128-wide block of one row
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_hadamard128(const global ushort* x, const global char* signs, global float* out, const int K,
                              const int x_stride) {
    const int base = get_group_id(0) * 128;
    const int m = get_group_id(1);
    const int lane = get_sub_group_local_id();
    if (base >= K) return;
    float v[8];
    for (int j = 0; j < 8; ++j) {
        const int k = base + j * 16 + lane;
        v[j] = bf2f(x[(size_t)m * x_stride + k]) * (float)signs[k];
    }
    fwht128_sg16(v, lane);
    for (int j = 0; j < 8; ++j) out[(size_t)m * K + base + j * 16 + lane] = v[j];
}

// grid (ceil(N / 16), tiles): lane = output column; tiles[t] = (slot, first pair, pair count <= 8) as for MXFP4.
// xr: rotated fp32 rows [*, K]; rows[p] = row of xr for pair p.
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_moe_x3_linear(const global float* xr, const global uchar* slab, const global int* tiles,
                                const global int* rows, global ushort* y, const int N, const int K,
                                const ulong slot_bytes, const ulong q_off, const ulong u_off, const ulong d_off,
                                const ulong bc_off, const int has_bc) {
    const int lane = get_sub_group_local_id();
    const int n = get_group_id(0) * SG + lane;
    const int t = get_group_id(1);
    const int slot = tiles[3 * t], p0 = tiles[3 * t + 1], np = tiles[3 * t + 2];
    const global uchar* base = slab + (ulong)slot * slot_bytes;
    const global uint* q = (const global uint*)(base + q_off);
    const global ushort* u = (const global ushort*)(base + u_off);
    const bool ok = n < N;
    float acc[LIN_MT];
    for (int i = 0; i < LIN_MT; ++i) acc[i] = 0.0f;
    const int G = K / 16;
    for (int g = 0; g < G; ++g) {
        uint lo = 0u, hi = 0u, uu = 0u;
        if (ok) {
            const int b32 = g >> 1, hlf = g & 1;
            lo = q[(size_t)(b32 * 3 + hlf) * N + n];
            hi = q[(size_t)(b32 * 3 + 2) * N + n] >> (hlf * 16);
            uu = u[(size_t)(g >> 2) * N + n];
        }
        const float ug = (float)(((uu >> ((g & 3) * 4)) & 0xFu) + 1u);
        for (int i = 0; i < LIN_MT; ++i) {
            if (i < np) {
                const global float* xrow = xr + (size_t)rows[p0 + i] * K + g * 16;
                float s = 0.0f;
                for (int r = 0; r < 16; ++r) {
                    const float qv = (float)(((lo >> (2 * r)) & 3u) | (((hi >> r) & 1u) << 2)) - 4.0f;
                    s = fma(xrow[r], qv, s);
                }
                acc[i] = fma(s, ug, acc[i]);
            }
        }
    }
    if (ok) {
        const float d = ((const global float*)(base + d_off))[n];
        const float bc = has_bc ? ((const global float*)(base + bc_off))[n] : 0.0f;
        for (int i = 0; i < LIN_MT; ++i)
            if (i < np) y[(size_t)(p0 + i) * N + n] = f2bf(fma(acc[i], d, bc));
    }
}

// ------------------------------------------------------------------------------------------------------------
// BF16-weight linear with fp32 accumulation: F.linear(x.float(), w.float()) (out_f32 = 1, fp32 out) or bf16
// F.linear (out_f32 = 0, rounded once). Same tiling as the FP8 linear: 16 contiguous values per lane.
// ------------------------------------------------------------------------------------------------------------
inline void bf16x8_to_f(uint4 v, float* o) {
    o[0] = as_float(v.x << 16); o[1] = as_float(v.x & 0xFFFF0000u);
    o[2] = as_float(v.y << 16); o[3] = as_float(v.y & 0xFFFF0000u);
    o[4] = as_float(v.z << 16); o[5] = as_float(v.z & 0xFFFF0000u);
    o[6] = as_float(v.w << 16); o[7] = as_float(v.w & 0xFFFF0000u);
}
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_bf16_linear(const global ushort* x, const global ushort* w, global void* y,
                              const int M, const int N, const int K, const int x_stride, const int out_f32) {
    const int n = get_global_id(0) / SG;
    if (n >= N) return;
    const int lane = get_sub_group_local_id();
    const int m0 = get_global_id(1) * LIN_MT;
    const global ushort* wr = w + (size_t)n * K;
    float acc[LIN_MT];
    for (int i = 0; i < LIN_MT; ++i) acc[i] = 0.0f;
    for (int k = lane * 8; k < K; k += SG * 8) {
        float wf[8], xf[8];
        bf16x8_to_f(*(const global uint4*)(wr + k), wf);
        for (int i = 0; i < LIN_MT; ++i) {
            if (m0 + i < M) {
                bf16x8_to_f(*(const global uint4*)(x + (size_t)(m0 + i) * x_stride + k), xf);
                float p = 0.0f;
                for (int j = 0; j < 8; ++j) p += xf[j] * wf[j];
                acc[i] += p;
            }
        }
    }
    for (int i = 0; i < LIN_MT; ++i) {
        const float t = sub_group_reduce_add(acc[i]);
        if (lane == 0 && m0 + i < M) {
            if (out_f32) ((global float*)y)[(size_t)(m0 + i) * N + n] = t;
            else ((global ushort*)y)[(size_t)(m0 + i) * N + n] = f2bf(t);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// mHC mixes + split + Sinkhorn (Block.hc_mixes + hc_split_sinkhorn): one work-group (256) per token.
// x bf16 [T, hc * H]; fn fp32 [24, hc * H]; out pre [T, 4], post [T, 4], comb [T, 16] (fp32).
// ------------------------------------------------------------------------------------------------------------
#define HC 4
#define MIX 24
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_hc_mix_sinkhorn(const global ushort* x, const global float* fn, const global float* hc_scale,
                                  const global float* hc_base, global float* pre, global float* post,
                                  global float* comb, const int D, const float norm_eps, const float hc_eps,
                                  const int iters) {
    const int t = get_group_id(0);
    const int lid = get_local_id(0);
    local float red[16][MIX + 1];
    local float mixes[MIX + 1];
    const global ushort* xr = x + (size_t)t * D;
    float acc[MIX + 1];
    for (int j = 0; j <= MIX; ++j) acc[j] = 0.0f;
    for (int i = lid; i < D; i += 256) {
        const float v = bf2f(xr[i]);
        acc[MIX] += v * v;
        for (int j = 0; j < MIX; ++j) acc[j] += v * fn[(size_t)j * D + i];
    }
    for (int j = 0; j <= MIX; ++j) {
        const float r = sub_group_reduce_add(acc[j]);
        if (get_sub_group_local_id() == 0) red[get_sub_group_id()][j] = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid <= MIX) {
        float s = 0.0f;
        for (int g = 0; g < 16; ++g) s += red[g][lid];
        mixes[lid] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        const float rs = 1.0f / sqrt(mixes[MIX] / (float)D + norm_eps);
        float m[MIX];
        for (int j = 0; j < MIX; ++j) m[j] = mixes[j] * rs;
        for (int j = 0; j < HC; ++j) {
            pre[t * HC + j] = sigmoid_f(m[j] * hc_scale[0] + hc_base[j]) + hc_eps;
            post[t * HC + j] = 2.0f * sigmoid_f(m[j + HC] * hc_scale[1] + hc_base[j + HC]);
        }
        float c[HC][HC];
        for (int j = 0; j < HC; ++j) {
            float mx = -INFINITY;
            for (int k = 0; k < HC; ++k) {
                c[j][k] = m[2 * HC + j * HC + k] * hc_scale[2] + hc_base[2 * HC + j * HC + k];
                mx = fmax(mx, c[j][k]);
            }
            float s = 0.0f;
            for (int k = 0; k < HC; ++k) { c[j][k] = exp(c[j][k] - mx); s += c[j][k]; }
            for (int k = 0; k < HC; ++k) c[j][k] = c[j][k] / s + hc_eps;
        }
        for (int k = 0; k < HC; ++k) {
            float s = 0.0f;
            for (int j = 0; j < HC; ++j) s += c[j][k];
            for (int j = 0; j < HC; ++j) c[j][k] = c[j][k] / (s + hc_eps);
        }
        for (int it = 1; it < iters; ++it) {
            for (int j = 0; j < HC; ++j) {
                float s = 0.0f;
                for (int k = 0; k < HC; ++k) s += c[j][k];
                for (int k = 0; k < HC; ++k) c[j][k] = c[j][k] / (s + hc_eps);
            }
            for (int k = 0; k < HC; ++k) {
                float s = 0.0f;
                for (int j = 0; j < HC; ++j) s += c[j][k];
                for (int j = 0; j < HC; ++j) c[j][k] = c[j][k] / (s + hc_eps);
            }
        }
        for (int j = 0; j < HC; ++j)
            for (int k = 0; k < HC; ++k) comb[t * HC * HC + j * HC + k] = c[j][k];
    }
}

// hc_pre: y[t, d] = bf16(sum_j pre[t, j] * x[t, j, d]) (sequential fp32 sum over the 4 copies)
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_hc_pre(const global ushort* x, const global float* pre, global ushort* y, const int H) {
    const int t = get_global_id(1);
    const int d = get_global_id(0);
    if (d >= H) return;
    const global ushort* xr = x + (size_t)t * HC * H;
    float s = pre[t * HC] * bf2f(xr[d]);
    for (int j = 1; j < HC; ++j) s += pre[t * HC + j] * bf2f(xr[(size_t)j * H + d]);
    y[(size_t)t * H + d] = f2bf(s);
}

// hc_post: out[t, i, d] = bf16(post[t, i] * y[t, d] + sum_j comb[t, j, i] * res[t, j, d]); out may alias res? no.
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_hc_post(const global ushort* y, const global ushort* res, const global float* post,
                          const global float* comb, global ushort* out, const int H) {
    const int t = get_global_id(1);
    const int d = get_global_id(0);
    if (d >= H) return;
    const float yv = bf2f(y[(size_t)t * H + d]);
    float r[HC];
    for (int j = 0; j < HC; ++j) r[j] = bf2f(res[((size_t)t * HC + j) * H + d]);
    for (int i = 0; i < HC; ++i) {
        float s = comb[t * 16 + i] * r[0];
        for (int j = 1; j < HC; ++j) s += comb[t * 16 + j * HC + i] * r[j];
        out[((size_t)t * HC + i) * H + d] = f2bf(post[t * HC + i] * yv + s);
    }
}

// embedding gather + expand to hc copies: out[t, j, :] = embed[ids[t], :]
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_embed_expand(const global int* ids, const global ushort* emb, global ushort* out, const int H) {
    const int t = get_global_id(1);
    const int d = get_global_id(0);
    if (d >= H) return;
    const ushort v = emb[(size_t)ids[t] * H + d];
    for (int j = 0; j < HC; ++j) out[((size_t)t * HC + j) * H + d] = v;
}

// ------------------------------------------------------------------------------------------------------------
// Router (Gate.forward, sqrtsoftplus + noaux_tc): scores = sqrt(softplus(x . w)) in fp32, experts picked by
// score + bias, weights from the raw scores, normalised (+1e-20) and scaled. One work-group (256) per token.
// Ties pick the lower expert id. E <= 512, top_k <= 16.
// ------------------------------------------------------------------------------------------------------------
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_router(const global ushort* x, const global ushort* w, const global float* bias,
                         global int* out_idx, global float* out_w, const int H, const int E, const int top_k,
                         const int norm_topk, const float route_scale) {
    const int t = get_group_id(0);
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    local float score[512];
    local float sel[512];
    const global ushort* xr = x + (size_t)t * H;
    for (int e = sg; e < E; e += 16) {
        const global ushort* wr = w + (size_t)e * H;
        float acc = 0.0f;
        for (int k = lane * 8; k < H; k += SG * 8) {
            float wf[8], xf[8];
            bf16x8_to_f(*(const global uint4*)(wr + k), wf);
            bf16x8_to_f(*(const global uint4*)(xr + k), xf);
            float p = 0.0f;
            for (int j = 0; j < 8; ++j) p += xf[j] * wf[j];
            acc += p;
        }
        acc = sub_group_reduce_add(acc);
        if (lane == 0) {
            const float sp = acc > 20.0f ? acc : log1p(exp(acc));   // F.softplus(beta=1, threshold=20)
            const float sc = sqrt(sp);
            score[e] = sc;
            sel[e] = sc + bias[e];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float wsel[16];
        int isel[16];
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best = -INFINITY;
            int bi = 0x7FFFFFFF;
            for (int e = lane; e < E; e += SG) {
                const float v = sel[e];
                if (v > best || (v == best && e < bi)) { best = v; bi = e; }
            }
            for (int off = 1; off < SG; off <<= 1) {
                const float ov = sub_group_shuffle_xor(best, off);
                const int oi = sub_group_shuffle_xor(bi, off);
                if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
            }
            if (bi < 0 || bi >= E) bi = 0;
            isel[k] = bi;
            wsel[k] = score[bi];
            if (lane == 0) sel[bi] = -INFINITY;
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int k = 0; k < top_k; ++k) wsum += wsel[k];
        if (lane == 0) {
            for (int k = 0; k < top_k; ++k) {
                float v = wsel[k];
                if (norm_topk && top_k > 1) v = v / (wsum + 1e-20f);
                out_idx[t * top_k + k] = isel[k];
                out_w[t * top_k + k] = v * route_scale;
            }
        }
    }
}

// SwiGLU with swiglu_limit (Expert.forward): up clamped both sides, gate from above, optional per-row weight, bf16 out
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_swiglu(const global ushort* g, const global ushort* u, const global float* rw, global ushort* out,
                         const int I, const float limit, const int has_w) {
    const int r = get_global_id(1);
    const int i = get_global_id(0);
    if (i >= I) return;
    float gv = bf2f(g[(size_t)r * I + i]), uv = bf2f(u[(size_t)r * I + i]);
    if (limit > 0.0f) { uv = clamp(uv, -limit, limit); gv = fmin(gv, limit); }
    float v = silu_f(gv) * uv;
    if (has_w) v = rw[r] * v;
    out[(size_t)r * I + i] = f2bf(v);
}

// MoE combine: out[t] = bf16(((0 + y[p_a]) + y[p_b] + ...) + shared[t]) with pairs in ascending expert order
// (MoE.forward accumulates fp32 expert by expert, then adds the shared expert). order[t * top_k + k] = pair index.
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_moe_combine(const global ushort* yp, const global int* order, const global ushort* shared,
                              global ushort* out, const int H, const int top_k) {
    const int t = get_global_id(1);
    const int d = get_global_id(0);
    if (d >= H) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += bf2f(yp[(size_t)order[t * top_k + k] * H + d]);
    s += bf2f(shared[(size_t)t * H + d]);
    out[(size_t)t * H + d] = f2bf(s);
}

// ------------------------------------------------------------------------------------------------------------
// RoPE on adjacent pairs of the last `rd` values of each row (apply_rotary_emb; inverse = conjugate).
// Row r belongs to token r / rows_per_tok at position pos0 + (r / rows_per_tok) * pos_step.
// cs: fp32 [max_pos, rd / 2, 2] (cos, sin).
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_rope(global ushort* x, const global float* cs, const int n_rows, const int row_stride,
                       const int col0, const int rd, const int rows_per_tok, const int pos0, const int pos_step,
                       const int inverse) {
    const int r = get_global_id(1);
    const int p = get_global_id(0);
    if (r >= n_rows || p >= rd / 2) return;
    const int pos = pos0 + (r / rows_per_tok) * pos_step;
    const float c = cs[((size_t)pos * (rd / 2) + p) * 2];
    float s = cs[((size_t)pos * (rd / 2) + p) * 2 + 1];
    if (inverse) s = -s;
    global ushort* e = x + (size_t)r * row_stride + col0 + 2 * p;
    const float a = bf2f(e[0]), b = bf2f(e[1]);
    e[0] = f2bf(a * c - b * s);
    e[1] = f2bf(a * s + b * c);
}

// Compressor pooling (ratio > 1): out[g, d] = bf16(sum_r kv[g*ratio + r, d] * softmax_r(score[., d]))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_compress_pool(const global float* kv, const global float* score, global ushort* out,
                                const int D, const int ratio) {
    const int g = get_global_id(1);
    const int d = get_global_id(0);
    if (d >= D) return;
    float mx = -INFINITY;
    for (int r = 0; r < ratio; ++r) mx = fmax(mx, score[((size_t)g * ratio + r) * D + d]);
    float e[8], s = 0.0f;
    for (int r = 0; r < ratio; ++r) { e[r] = exp(score[((size_t)g * ratio + r) * D + d] - mx); s += e[r]; }
    float acc = 0.0f;
    for (int r = 0; r < ratio; ++r) acc += kv[((size_t)g * ratio + r) * D + d] * (e[r] / s);
    out[(size_t)g * D + d] = f2bf(acc);
}

// ------------------------------------------------------------------------------------------------------------
// Indexer score (Indexer.forward): score[s, t] = bf16(sum_h bf16(relu(bf16(q[s,h] . k[t])) * w[s,h])),
// -inf where t >= visible(s). visible(s) = (s + 1) / ratio in prefill (causal), n_vis in decode (causal = 0).
// One sub-group per (s, 16 consecutive t); q[s] staged in SLM. H_I = 32 heads, D_I = 128.
// ------------------------------------------------------------------------------------------------------------
#define IH 32
#define ID 128
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_indexer_score(const global ushort* q, const global ushort* k, const global ushort* w,
                                global float* score, const int Tc, const int score_stride, const int causal,
                                const int ratio, const int n_vis, const float wscale) {
    const int s = get_group_id(1);
    const int lane = get_local_id(0);
    const int t = get_group_id(0) * SG + lane;
    local float qs[IH * ID];
    for (int i = lane; i < IH * ID; i += SG) qs[i] = bf2f(q[(size_t)s * IH * ID + i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t >= Tc) return;
    // causal == 0: non-causal (n_vis); causal > 0: causal starting at pos0 = causal - 1
    const int vis = causal ? (causal + s) / ratio : n_vis;
    if (t >= vis) { score[(size_t)s * score_stride + t] = -INFINITY; return; }
    float dot[IH];
    for (int h = 0; h < IH; ++h) dot[h] = 0.0f;
    const global ushort* kr = k + (size_t)t * ID;
    for (int c = 0; c < ID; c += 8) {
        float kf[8];
        bf16x8_to_f(*(const global uint4*)(kr + c), kf);
        for (int h = 0; h < IH; ++h) {
            float p = 0.0f;
            for (int j = 0; j < 8; ++j) p += qs[h * ID + c + j] * kf[j];
            dot[h] += p;
        }
    }
    float acc = 0.0f;
    for (int h = 0; h < IH; ++h) {
        const float d = fmax(bfr(dot[h]), 0.0f);
        acc += bfr(d * bfr(bf2f(w[s * IH + h]) * wscale));
    }
    score[(size_t)s * score_stride + t] = bfr(acc);
}

// Candidate blocks (select_candidate_blocks): block score = max over block_size positions; the block holding the
// newest visible position is pinned (+inf); keep the top `topk_blocks` blocks whose score is > -inf.
// Writes keep[s, t] (uchar) over the first Tc positions. One work-group (256) per query row; ties -> lower block.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_candidate_blocks(const global float* score, global uchar* keep, global float* bscore,
                                   const int Tc, const int score_stride, const int block, const int topk_blocks,
                                   const int causal, const int ratio, const int n_vis) {
    const int s = get_group_id(0);
    const int lid = get_local_id(0);
    const int nb = (Tc + block - 1) / block;
    // causal == 0: non-causal (n_vis); causal > 0: causal starting at pos0 = causal - 1
    const int vis = causal ? (causal + s) / ratio : n_vis;
    const int last = (vis - 1) / block;    // floor division as in torch for vis >= 1; vis == 0 -> -1 / block == 0 in C
    const int last_blk = vis >= 1 ? last : -1;
    global float* bs = bscore + (size_t)s * nb;
    for (int b = lid; b < nb; b += 256) {
        float m = -INFINITY;
        for (int i = 0; i < block; ++i) {
            const int t = b * block + i;
            if (t < Tc) m = fmax(m, score[(size_t)s * score_stride + t]);
        }
        bs[b] = (b == last_blk) ? INFINITY : m;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    // threshold = topk_blocks-th largest block score, by bisection on the order-preserving key
    local uint lo_k, hi_k;
    local int cnt;
    const int k = min(topk_blocks, nb);
    if (lid == 0) { lo_k = 0u; hi_k = 0xFFFFFFFFu; }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = 0; it < 33; ++it) {
        const uint lo = lo_k, hi = hi_k;
        if (lo >= hi) break;
        const uint mid = lo + (hi - lo) / 2u + 1u;
        if (lid == 0) cnt = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        int c = 0;
        for (int b = lid; b < nb; b += 256) {
            const uint u = as_uint(bs[b]);
            const uint key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            c += key >= mid;
        }
        atomic_add(&cnt, c);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) { if (cnt >= k) lo_k = mid; else hi_k = mid - 1u; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint thr = lo_k;     // key of the k-th largest score
    // count strictly greater, then admit ties in block order
    if (lid == 0) cnt = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    int gt = 0;
    for (int b = lid; b < nb; b += 256) {
        const uint u = as_uint(bs[b]);
        const uint key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        gt += key > thr;
    }
    atomic_add(&cnt, gt);
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n_gt = cnt;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int ties_left = k - n_gt;
        for (int b = 0; b < nb; ++b) {
            const float v = bs[b];
            const uint u = as_uint(v);
            const uint key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            int kp = key > thr;
            if (!kp && key == thr && ties_left > 0) { kp = 1; --ties_left; }
            kp = kp && (v > -INFINITY);
            keep[(size_t)s * (size_t)nb + (size_t)b] = (uchar)kp;
        }
    }
}

// Sorted top-k (Indexer.forward tail): pick the k largest finite scores (masked by block-level keep[] when use_keep),
// ties -> lower position, write them in ascending position order + offset, then -1 up to out_k. One work-group per row.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_topk_sorted(const global float* score, const global uchar* keep, global int* out,
                              const int Tc, const int score_stride, const int k_req, const int out_k,
                              const int use_keep, const int offset, const int keep_stride, const int keep_block) {
    const int s = get_group_id(0);
    const int lid = get_local_id(0);
    local uint lo_k, hi_k;
    local int cnt;
    const global float* sr = score + (size_t)s * score_stride;
    const global uchar* kr = keep + (size_t)s * keep_stride;
    const int kb = keep_block > 0 ? keep_block : 1;
    // finite candidate count
    if (lid == 0) { cnt = 0; lo_k = 0u; hi_k = 0xFFFFFFFFu; }
    barrier(CLK_LOCAL_MEM_FENCE);
    int c0 = 0;
    for (int t = lid; t < Tc; t += 256) {
        const float v = sr[t];
        c0 += (v > -INFINITY) && (!use_keep || kr[t / kb]);
    }
    atomic_add(&cnt, c0);
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n_fin = cnt;
    const int k = min(k_req, n_fin);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = 0; it < 33 && k > 0; ++it) {
        const uint lo = lo_k, hi = hi_k;
        if (lo >= hi) break;
        const uint mid = lo + (hi - lo) / 2u + 1u;
        if (lid == 0) cnt = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        int c = 0;
        for (int t = lid; t < Tc; t += 256) {
            const float v = sr[t];
            if ((v > -INFINITY) && (!use_keep || kr[t / kb])) {
                const uint u = as_uint(v);
                c += ((u & 0x80000000u) ? ~u : (u | 0x80000000u)) >= mid;
            }
        }
        atomic_add(&cnt, c);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) { if (cnt >= k) lo_k = mid; else hi_k = mid - 1u; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint thr = lo_k;
    if (lid == 0) cnt = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    int gt = 0;
    for (int t = lid; t < Tc && k > 0; t += 256) {
        const float v = sr[t];
        if ((v > -INFINITY) && (!use_keep || kr[t / kb])) {
            const uint u = as_uint(v);
            gt += ((u & 0x80000000u) ? ~u : (u | 0x80000000u)) > thr;
        }
    }
    atomic_add(&cnt, gt);
    barrier(CLK_LOCAL_MEM_FENCE);
    const int n_gt = cnt;
    barrier(CLK_LOCAL_MEM_FENCE);
    // ordered compaction in tiles of 256 positions (work-group scans keep position order)
    int written = 0, ties_used = 0;
    for (int base = 0; base < Tc && k > 0; base += 256) {
        const int t = base + lid;
        int is_gt = 0, is_tie = 0;
        if (t < Tc) {
            const float v = sr[t];
            if ((v > -INFINITY) && (!use_keep || kr[t / kb])) {
                const uint u = as_uint(v);
                const uint key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                is_gt = key > thr;
                is_tie = key == thr;
            }
        }
        const int tie_rank = ties_used + work_group_scan_exclusive_add(is_tie);
        const int take = is_gt || (is_tie && tie_rank < k - n_gt);
        const int slot = work_group_scan_exclusive_add(take);
        if (take) out[(size_t)s * out_k + written + slot] = t + offset;
        written += work_group_reduce_add(take);
        ties_used += work_group_reduce_add(is_tie);
    }
    for (int i = (k > 0 ? k : 0) + lid; i < out_k; i += 256) out[(size_t)s * out_k + i] = -1;
}

// ------------------------------------------------------------------------------------------------------------
// Sparse MQA attention (sparse_attn): q [S, 64, 512] bf16, one shared KV row per index (window rows from kv_a,
// index >= n_a reads kv_b[index - n_a]), attn_sink per head, online softmax over 64-wide index blocks with the
// probabilities rounded to bf16 before P.V, running max seeded at -1e30. One sub-group per (s, head); lane owns
// 32 of the 512 dims.
// ------------------------------------------------------------------------------------------------------------
#define AD 512
#define ADL (AD / SG)
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_sparse_attn(const global ushort* q, const global ushort* kv_a, const global ushort* kv_b,
                              const global float* sink, const global int* idx_w, const global int* idx_c,
                              global ushort* o, const int n_heads, const int n_a, const int nw, const int nc,
                              const float scale) {
    const int s = get_group_id(1);
    const int h = get_group_id(0) * 4 + get_sub_group_id();
    if (h >= n_heads) return;
    const int lane = get_sub_group_local_id();
    const global ushort* qr = q + ((size_t)s * n_heads + h) * AD + lane * ADL;
    float qf[ADL], acc[ADL];
    for (int i = 0; i < ADL; i += 8) bf16x8_to_f(*(const global uint4*)(qr + i), qf + i);
    for (int i = 0; i < ADL; ++i) acc[i] = 0.0f;
    float smax = -1e30f, sum_exp = 0.0f;
    const int topk = nw + nc;
    const global int* iw = idx_w + (size_t)s * nw;
    const global int* ic = idx_c + (size_t)s * nc;
    const int nblk = (topk + 63) / 64;
    for (int b = 0; b < nblk; ++b) {
        float sc[4];
        int id4[4];
        for (int j = 0; j < 4; ++j) {
            // each lane holds scores for indices b*64 + j*16 + lane
            const int pos = b * 64 + j * SG + lane;
            id4[j] = pos < nw ? iw[pos] : (pos < topk ? ic[pos - nw] : -1);
            sc[j] = -INFINITY;
        }
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < SG; ++l) {
                const int id = sub_group_broadcast(id4[j], l);
                if (id == -1) continue;
                const global ushort* kr = (id < n_a ? kv_a + (size_t)id * AD : kv_b + (size_t)(id - n_a) * AD) + lane * ADL;
                float p = 0.0f;
                for (int i = 0; i < ADL; i += 8) {
                    float kf[8];
                    bf16x8_to_f(*(const global uint4*)(kr + i), kf);
                    for (int e = 0; e < 8; ++e) p += qf[i + e] * kf[e];
                }
                p = sub_group_reduce_add(p);
                if (lane == l) sc[j] = p;
            }
        }
        float bmax = -INFINITY;
        for (int j = 0; j < 4; ++j) { sc[j] = sc[j] * scale; bmax = fmax(bmax, sc[j]); }
        bmax = sub_group_reduce_max(bmax);
        const float prev = smax;
        smax = fmax(prev, bmax);
        const float rescale = exp(prev - smax);
        float psum = 0.0f;
        for (int j = 0; j < 4; ++j) { sc[j] = exp(sc[j] - smax); psum += sc[j]; }
        psum = sub_group_reduce_add(psum);
        sum_exp = sum_exp * rescale + psum;
        for (int i = 0; i < ADL; ++i) acc[i] *= rescale;
        for (int j = 0; j < 4; ++j) {
            const float pb = bfr(sc[j]);
            for (int l = 0; l < SG; ++l) {
                const int id = sub_group_broadcast(id4[j], l);
                if (id == -1) continue;
                const float pl = sub_group_broadcast(pb, l);
                const global ushort* kr = (id < n_a ? kv_a + (size_t)id * AD : kv_b + (size_t)(id - n_a) * AD) + lane * ADL;
                for (int i = 0; i < ADL; i += 8) {
                    float kf[8];
                    bf16x8_to_f(*(const global uint4*)(kr + i), kf);
                    for (int e = 0; e < 8; ++e) acc[i + e] += pl * kf[e];
                }
            }
        }
    }
    sum_exp += exp(sink[h] - smax);
    global ushort* orow = o + ((size_t)s * n_heads + h) * AD + lane * ADL;
    for (int i = 0; i < ADL; ++i) orow[i] = f2bf(acc[i] / sum_exp);
}

// ------------------------------------------------------------------------------------------------------------
// Engram. Rows arrive from the host row store as fp8 codes [T, ncol, 256] + ue8m0 scales [T, ncol, 8];
// dequantised to bf16 (exact), then the FP8 linear wkv runs, then gate + injection (Engram.forward):
//   key_i = kv[:, i*H:(i+1)*H], value = kv[:, 4H:5H]; w = q_weight * k_weight (fp32)
//   dot_i = sum_d(h_i * w_i * key_i) * rsqrt(mean h_i^2 + eps) * rsqrt(mean key_i^2 + eps) * H^-0.5
//   gate_i = sigmoid(signed sqrt(max(|dot_i|, 1e-6))); out_i = bf16(h_i + gate_i * value)
// ------------------------------------------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_engram_dequant(const global uchar* codes, const global uchar* scales, global ushort* out,
                                 const int n_vals) {
    const int i = get_global_id(0);
    if (i >= n_vals) return;
    out[i] = f2bf(e4m3_to_f(codes[i]) * e8m0_to_f(scales[i / 32]));
}

// LM4 Engram rows (schema doc, "LM4 Engram tables"): 4-bit code c of value i (low nibble = even i), decoded as
// centroids[c] * 2^(scale - 127), rounded to bf16 like the FP8 rows.
kernel void dsv41_engram_dequant_lm4(const global uchar* codes, const global uchar* scales, const global float* cent,
                                     global ushort* out, const int n_vals) {
    const int i = get_global_id(0);
    if (i >= n_vals) return;
    const uint b = codes[i >> 1];
    const uint c = (i & 1) ? (b >> 4) : (b & 15u);
    out[i] = f2bf(cent[c] * e8m0_to_f(scales[i / 32]));
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_engram_inject(global ushort* x, const global ushort* kv, const global float* wqk,
                                const int H, const float eps, const float inv_sqrt_dim, const int has_mask,
                                const global uchar* mask) {
    const int t = get_group_id(1);
    const int c = get_group_id(0);     // hc copy
    const int lid = get_local_id(0);
    local float red[3][16];
    global ushort* xr = x + ((size_t)t * HC + c) * H;
    const global ushort* key = kv + (size_t)t * (HC + 1) * H + (size_t)c * H;
    const global ushort* val = kv + (size_t)t * (HC + 1) * H + (size_t)HC * H;
    const global float* wr = wqk + (size_t)c * H;
    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int d = lid; d < H; d += 256) {
        const float hv = bf2f(xr[d]), kvv = bf2f(key[d]);
        sh += hv * hv;
        sk += kvv * kvv;
        sd += (hv * wr[d]) * kvv;
    }
    sh = sub_group_reduce_add(sh);
    sk = sub_group_reduce_add(sk);
    sd = sub_group_reduce_add(sd);
    if (get_sub_group_local_id() == 0) { red[0][get_sub_group_id()] = sh; red[1][get_sub_group_id()] = sk; red[2][get_sub_group_id()] = sd; }
    barrier(CLK_LOCAL_MEM_FENCE);
    float th = 0.0f, tk = 0.0f, td = 0.0f;
    for (int i = 0; i < 16; ++i) { th += red[0][i]; tk += red[1][i]; td += red[2][i]; }
    const float rstd = (1.0f / sqrt(th / (float)H + eps)) * (1.0f / sqrt(tk / (float)H + eps));
    const float dot = td * rstd * inv_sqrt_dim;
    float gate = sigmoid_f(copysign(sqrt(fmax(fabs(dot), 1e-6f)), dot));
    if (has_mask && mask[t] == 0) gate = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = lid; d < H; d += 256) xr[d] = f2bf(bf2f(xr[d]) + gate * bf2f(val[d]));
}

// argmax over fp32 logits (one work-group of 256), ties -> lower id
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_argmax(const global float* logits, global int* out, const int V) {
    const int lid = get_local_id(0);
    local float bv[16];
    local int bi[16];
    float best = -INFINITY;
    int besti = 0x7FFFFFFF;
    for (int i = lid; i < V; i += 256) {
        const float v = logits[i];
        if (v > best) { best = v; besti = i; }
    }
    for (int off = 1; off < SG; off <<= 1) {
        const float ov = sub_group_shuffle_xor(best, off);
        const int oi = sub_group_shuffle_xor(besti, off);
        if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
    }
    if (get_sub_group_local_id() == 0) { bv[get_sub_group_id()] = best; bi[get_sub_group_id()] = besti; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        for (int g = 1; g < 16; ++g) if (bv[g] > best || (bv[g] == best && bi[g] < besti)) { best = bv[g]; besti = bi[g]; }
        out[0] = besti;
    }
}

// Convert n BF16 elements to FP32 (used for EXL3 compressor FP32 accumulation inputs).
kernel void dsv41_bf16_to_f32(const global ushort* x, global float* y, const int n) {
    const int i = get_global_id(0);
    if (i < n) y[i] = bf2f(x[i]);
}

// Gather n_rows BF16 rows indexed by idx[0..n_rows-1] from src[*, width] into contiguous dst[n_rows, width].
kernel void dsv41_gather_rows_bf16(const global ushort* src, const global int* idx, global ushort* dst,
                                   const int n_rows, const int width) {
    const int col = get_global_id(0);
    const int r = get_group_id(1);
    if (r >= n_rows || col >= width) return;
    const int srow = idx[r];
    dst[(size_t)r * (size_t)width + (size_t)col] = src[(size_t)srow * (size_t)width + (size_t)col];
}

// 2D strided BF16 slice copy for grouped EXL3 wo_a slices (rows x width elements).
kernel void dsv41_slice_copy_bf16(const global ushort* src, global ushort* dst,
                                  const int rows, const int src_stride, const int src_col0,
                                  const int dst_stride, const int dst_col0, const int width) {
    const int col = get_global_id(0);
    const int r = get_group_id(1);
    if (r >= rows || col >= width) return;
    dst[(size_t)r * (size_t)dst_stride + (size_t)(dst_col0 + col)] =
        src[(size_t)r * (size_t)src_stride + (size_t)(src_col0 + col)];
}

// GPU-side EXL3 128-K super-tile repacker (byte-for-byte identical to exl3_pack_supertile_slice_block),
// with optional fused suh/svh metadata copy (cuts cold expert submission from 9 commands -> 3 commands).
// Input:  raw_u16 [K/16, N/16, 8*bits2] ushort
// Output: w_pack  [(K/128) * (2*bits2), N] uint
// Zero private arrays -> guaranteed 0 B register spill on both bmg_g21 and bmg_g31 across all bitrates.
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void dsv41_exl3_repack(const global ushort* raw_u16, global uint* w_pack,
                              const int K, const int N, const int bits2,
                              const global ushort* suh_src, global ushort* suh_dst, const int suh_n,
                              const global ushort* svh_src, global ushort* svh_dst, const int svh_n) {
    const ulong n_blk = (ulong)(K >> 7);
    const ulong tn = (ulong)(N >> 4);
    const ulong total = n_blk * tn * 8ul;
    const ulong tid = (ulong)get_global_id(0);
    if (tid >= total) return;
    if (suh_n > 0) {
        for (ulong i = tid; i < (ulong)suh_n; i += total) suh_dst[i] = suh_src[i];
    }
    if (svh_n > 0) {
        for (ulong i = tid; i < (ulong)svh_n; i += total) svh_dst[i] = svh_src[i];
    }
    const int c0 = (int)(tid & 7ul);
    const ulong tmp = tid >> 3;
    const ulong c = tmp % tn;
    const ulong blk = tmp / tn;
    const int nw16 = 8 * bits2;
    const int rpb = 2 * bits2;
    const int h_off = bits2 * c0;
    const size_t blk_row0 = (size_t)blk * (size_t)rpb;
    const size_t col_base = (size_t)c * 16u;
    for (int r = 0; r < rpb; ++r) {
        const int p0 = 4 * r;
        const int p1 = p0 + 1;
        const int p2 = p0 + 2;
        const int p3 = p0 + 3;
        const int kt0 = p0 / bits2, j0 = p0 - kt0 * bits2;
        const int kt1 = p1 / bits2, j1 = p1 - kt1 * bits2;
        const int kt2 = p2 / bits2, j2 = p2 - kt2 * bits2;
        const int kt3 = p3 / bits2, j3 = p3 - kt3 * bits2;
        const ushort h0 = raw_u16[(((size_t)(blk * 8ul + (ulong)kt0) * (size_t)tn + (size_t)c) * (size_t)nw16) + (size_t)((h_off + j0) ^ 1)];
        const ushort h1 = raw_u16[(((size_t)(blk * 8ul + (ulong)kt1) * (size_t)tn + (size_t)c) * (size_t)nw16) + (size_t)((h_off + j1) ^ 1)];
        const ushort h2 = raw_u16[(((size_t)(blk * 8ul + (ulong)kt2) * (size_t)tn + (size_t)c) * (size_t)nw16) + (size_t)((h_off + j2) ^ 1)];
        const ushort h3 = raw_u16[(((size_t)(blk * 8ul + (ulong)kt3) * (size_t)tn + (size_t)c) * (size_t)nw16) + (size_t)((h_off + j3) ^ 1)];
        const uint s0 = ((uint)h0 << 16) | (uint)h1;
        const uint s1 = ((uint)h2 << 16) | (uint)h3;
        global uint* dst = w_pack + (blk_row0 + (size_t)r) * (size_t)N + col_base;
        dst[c0]     = s0;
        dst[c0 + 8] = s1;
    }
}

// In-order FP32 MoE accumulator (called per expert in ascending expert ID order; distinct tokens per expert -> zero races).
// Bit-for-bit identical summation order to dsv41_moe_combine while cutting EXL3 MoE scratch by ~8x on long prefills.
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_moe_accum_bf16(const global ushort* y_e, const global int* tok_idx, global float* acc,
                                 const int n_rows, const int H, const int single_tok) {
    const int r = get_global_id(1);
    const int d = get_global_id(0);
    if (r >= n_rows || d >= H) return;
    const int t = single_tok ? 0 : tok_idx[r];
    acc[(size_t)t * (size_t)H + (size_t)d] += bf2f(y_e[(size_t)r * (size_t)H + (size_t)d]);
}

// Finalize in-order FP32 MoE accumulator: out = bf16(acc + bf2f(shared)).
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_moe_finish_bf16(const global float* acc, const global ushort* shared, global ushort* out,
                                  const int S, const int H) {
    const int t = get_global_id(1);
    const int d = get_global_id(0);
    if (t >= S || d >= H) return;
    out[(size_t)t * (size_t)H + (size_t)d] = f2bf(acc[(size_t)t * (size_t)H + (size_t)d] + bf2f(shared[(size_t)t * (size_t)H + (size_t)d]));
}

// ============================================================================================================
// Xe2 XMX (DPAS) prefill acceleration kernels — 0-spill in both 256-GRF and 128-GRF builds on bmg_g21/bmg_g31.
// ============================================================================================================

// XMX BF16-weight linear: y[M, N] = x[M, K] @ w[N, K]^T (out_f32=1 -> fp32, out_f32=0 -> bf16).
// 8 subgroups (128 threads) compute a 32x32 output tile (4 M-blocks x 2 N-blocks of 8x16 DPAS).
// Accelerates Engram e_wkv [25600, 6144] and indexer i_wproj/i_wk by ~15-25x during prefill.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_bf16_linear_xmx(const global ushort* x, const global ushort* w, global void* y,
                                  const int M, const int N, const int K, const int x_stride, const int out_f32) {
    const int n_base = get_group_id(0) * 32;
    const int m_base = get_group_id(1) * 32;
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int sg_m = sg >> 1;   // 0..3
    const int sg_n = sg & 1;    // 0..1

    local ushort a_slm[32][18];
    local uint b_slm[2][8][17];

    float8 acc = (float8)(0.0f);
    const int a_r = lid >> 2;         // 0..31
    const int a_c0 = (lid & 3) * 4;   // 0,4,8,12
    const int b_n = lid >> 2;         // 0..31
    const int b_p0 = (lid & 3) * 2;   // 0,2,4,6
    const int m_load = m_base + a_r;
    const int n_load = n_base + b_n;

    for (int k0 = 0; k0 < K; k0 += 16) {
        ushort4 av4 = (m_load < M) ? vload4(0, x + (size_t)m_load * (size_t)x_stride + (size_t)(k0 + a_c0)) : (ushort4)(0);
        a_slm[a_r][a_c0 + 0] = av4.s0;
        a_slm[a_r][a_c0 + 1] = av4.s1;
        a_slm[a_r][a_c0 + 2] = av4.s2;
        a_slm[a_r][a_c0 + 3] = av4.s3;

        ushort4 wv4 = (n_load < N) ? vload4(0, w + (size_t)n_load * (size_t)K + (size_t)(k0 + b_p0 * 2)) : (ushort4)(0);
        b_slm[b_n >> 4][b_p0 + 0][b_n & 15] = as_uint((ushort2)(wv4.s0, wv4.s1));
        b_slm[b_n >> 4][b_p0 + 1][b_n & 15] = as_uint((ushort2)(wv4.s2, wv4.s3));
        barrier(CLK_LOCAL_MEM_FENCE);

        const int rm = sg_m * 8;
        const short8 a_mat = (short8)(
            (short)a_slm[rm + 0][lane], (short)a_slm[rm + 1][lane],
            (short)a_slm[rm + 2][lane], (short)a_slm[rm + 3][lane],
            (short)a_slm[rm + 4][lane], (short)a_slm[rm + 5][lane],
            (short)a_slm[rm + 6][lane], (short)a_slm[rm + 7][lane]);
        const int8 b_mat = (int8)(
            (int)b_slm[sg_n][0][lane], (int)b_slm[sg_n][1][lane],
            (int)b_slm[sg_n][2][lane], (int)b_slm[sg_n][3][lane],
            (int)b_slm[sg_n][4][lane], (int)b_slm[sg_n][5][lane],
            (int)b_slm[sg_n][6][lane], (int)b_slm[sg_n][7][lane]);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a_mat, b_mat, acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const int col = n_base + sg_n * 16 + lane;
    if (col < N) {
        const int rm = m_base + sg_m * 8;
        const float vals[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = rm + r;
            if (row < M) {
                if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col] = vals[r];
                else ((global ushort*)y)[(size_t)row * (size_t)N + (size_t)col] = f2bf(vals[r]);
            }
        }
    }
}

// XMX Indexer Score: zero-transpose vload8 B-operand (k[t, c0..c0+15] is natively VNNI-packed for lane t!).
// Grid: ((Tc + 15) / 16, S, 1), local: (16, 1, 1). 10x faster than scalar dsv41_indexer_score on 4K-32K prefills.
__attribute__((reqd_work_group_size(SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_indexer_score_xmx(const global ushort* q, const global ushort* k, const global ushort* w,
                                    global float* score, const int Tc, const int score_stride, const int causal,
                                    const int ratio, const int n_vis, const float wscale) {
    const int s = get_group_id(1);
    const int lane = get_local_id(0);
    const int t = get_group_id(0) * SG + lane;
    const int vis = causal ? (causal + s) / ratio : n_vis;
    const int t0 = get_group_id(0) * SG;
    if (t0 >= vis) {
        if (t < Tc) score[(size_t)s * (size_t)score_stride + (size_t)t] = -INFINITY;
        return;
    }

    local ushort q_slm[IH][ID];
    const global ushort* qs_base = q + (size_t)s * (size_t)(IH * ID);
    for (int i = lane; i < IH * ID; i += SG) q_slm[i >> 7][i & 127] = qs_base[i];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    const bool valid = (t < Tc) && (t < vis);
    const global uint* kr_u32 = (const global uint*)(k + (size_t)(valid ? t : 0) * (size_t)ID);

    float acc = 0.0f;
    for (int h0 = 0; h0 < IH; h0 += 8) {
        float8 d = (float8)(0.0f);
        for (int c0 = 0; c0 < ID; c0 += 16) {
            const short8 qv = (short8)(
                (short)q_slm[h0 + 0][c0 + lane], (short)q_slm[h0 + 1][c0 + lane],
                (short)q_slm[h0 + 2][c0 + lane], (short)q_slm[h0 + 3][c0 + lane],
                (short)q_slm[h0 + 4][c0 + lane], (short)q_slm[h0 + 5][c0 + lane],
                (short)q_slm[h0 + 6][c0 + lane], (short)q_slm[h0 + 7][c0 + lane]);
            const int8 kv = valid ? as_int8(vload8(0, kr_u32 + (c0 >> 1))) : (int8)(0);
            d = intel_sub_group_bf16_bf16_matrix_mad_k16(qv, kv, d);
        }
        const float dv[8] = {d.s0, d.s1, d.s2, d.s3, d.s4, d.s5, d.s6, d.s7};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float dr = fmax(bfr(dv[r]), 0.0f);
            acc += bfr(dr * bfr(bf2f(w[(size_t)s * IH + (size_t)(h0 + r)]) * wscale));
        }
    }
    if (t < Tc) {
        score[(size_t)s * (size_t)score_stride + (size_t)t] = valid ? bfr(acc) : -INFINITY;
    }
}

// XMX MQA Sparse Attention (head_dim=512, n_heads multiple of 16):
// 2 subgroups (32 threads) share ONE cooperative load of each 16-key KV tile across 16 Q heads (16x less KV bandwidth!)
// and run both QK^T and P*V on Xe2 XMX DPAS, skipping empty -1 key tiles completely.
// Grid: (n_heads / 16, S, 1), local: (32, 1, 1). SLM: 32.6 KiB (< 64 KiB cap; 3 WGs/Xe-core; 0 B spill).
__attribute__((reqd_work_group_size(32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_sparse_attn_xmx(const global ushort* q, const global ushort* kv_a, const global ushort* kv_b,
                                  const global float* sink, const global int* idx_w, const global int* idx_c,
                                  global ushort* o, const int n_heads, const int n_a, const int nw, const int nc,
                                  const float scale) {
    const int s = get_group_id(1);
    const int wg_h0 = get_group_id(0) * 16;
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();      // 0..1 -> 8 heads each
    const int lane = get_sub_group_local_id();
    const int h0 = wg_h0 + sg * 8;

    local float o_slm[16][AD + 4];
    local uint kv_slm[8][17];
    local int id_slm[16];
    local int any_valid_slm;

    for (int i = lid; i < 16 * AD; i += 32) o_slm[i >> 9][i & 511] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 smax = (float8)(-1e30f);
    float8 sum_exp = (float8)(0.0f);
    const int topk = nw + nc;
    const global int* iw = idx_w + (size_t)s * (size_t)nw;
    const global int* ic = idx_c + (size_t)s * (size_t)nc;
    const global ushort* q_sg = q + ((size_t)s * (size_t)n_heads + (size_t)h0) * (size_t)AD;

    const int k_row = lid >> 1;         // 0..15 (for QK^T: 2 threads per row x ushort8)
    const int k_p0 = (lid & 1) * 4;     // 0 or 4
    const int v_p = lid >> 2;           // 0..7 (for P*V: 4 threads per key-pair x ushort4)
    const int v_c0 = (lid & 3) * 4;     // 0, 4, 8, 12

    for (int base = 0; base < topk; base += 16) {
        if (lid < 16) {
            const int pos = base + lid;
            id_slm[lid] = (pos < nw) ? iw[pos] : ((pos < topk) ? ic[pos - nw] : -1);
        }
        if (lid == 0) any_valid_slm = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16 && id_slm[lid] >= 0) any_valid_slm = 1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (!any_valid_slm) continue;

        // 1. QK^T via XMX DPAS (32 iterations of 16 dims across AD=512)
        const int kid_q = id_slm[k_row];
        const global ushort* kr_q = (kid_q >= 0) ? (kid_q < n_a ? kv_a + (size_t)kid_q * AD : kv_b + (size_t)(kid_q - n_a) * AD) : kv_a;
        float8 sc = (float8)(0.0f);
        for (int d0 = 0; d0 < AD; d0 += 16) {
            const ushort8 kv8 = (kid_q >= 0) ? vload8(0, kr_q + d0 + k_p0 * 2) : (ushort8)(0);
            kv_slm[k_p0 + 0][k_row] = as_uint((ushort2)(kv8.s0, kv8.s1));
            kv_slm[k_p0 + 1][k_row] = as_uint((ushort2)(kv8.s2, kv8.s3));
            kv_slm[k_p0 + 2][k_row] = as_uint((ushort2)(kv8.s4, kv8.s5));
            kv_slm[k_p0 + 3][k_row] = as_uint((ushort2)(kv8.s6, kv8.s7));
            barrier(CLK_LOCAL_MEM_FENCE);

            const int col = d0 + lane;
            const short8 qv = (short8)(
                (short)q_sg[0 * AD + col], (short)q_sg[1 * AD + col],
                (short)q_sg[2 * AD + col], (short)q_sg[3 * AD + col],
                (short)q_sg[4 * AD + col], (short)q_sg[5 * AD + col],
                (short)q_sg[6 * AD + col], (short)q_sg[7 * AD + col]);
            const int8 kv = (int8)(
                (int)kv_slm[0][lane], (int)kv_slm[1][lane],
                (int)kv_slm[2][lane], (int)kv_slm[3][lane],
                (int)kv_slm[4][lane], (int)kv_slm[5][lane],
                (int)kv_slm[6][lane], (int)kv_slm[7][lane]);
            sc = intel_sub_group_bf16_bf16_matrix_mad_k16(qv, kv, sc);
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        // 2. Online softmax with exact BF16 probability rounding
        const bool valid_k = (id_slm[lane] >= 0);
        sc = valid_k ? (sc * scale) : (float8)(-INFINITY);

        float8 nm;
        nm.s0 = fmax(smax.s0, sub_group_reduce_max(sc.s0)); nm.s1 = fmax(smax.s1, sub_group_reduce_max(sc.s1));
        nm.s2 = fmax(smax.s2, sub_group_reduce_max(sc.s2)); nm.s3 = fmax(smax.s3, sub_group_reduce_max(sc.s3));
        nm.s4 = fmax(smax.s4, sub_group_reduce_max(sc.s4)); nm.s5 = fmax(smax.s5, sub_group_reduce_max(sc.s5));
        nm.s6 = fmax(smax.s6, sub_group_reduce_max(sc.s6)); nm.s7 = fmax(smax.s7, sub_group_reduce_max(sc.s7));
        const float8 rescale = exp(smax - nm);
        smax = nm;

        const float8 p = valid_k ? exp(sc - nm) : (float8)(0.0f);
        float8 psum;
        psum.s0 = sub_group_reduce_add(p.s0); psum.s1 = sub_group_reduce_add(p.s1);
        psum.s2 = sub_group_reduce_add(p.s2); psum.s3 = sub_group_reduce_add(p.s3);
        psum.s4 = sub_group_reduce_add(p.s4); psum.s5 = sub_group_reduce_add(p.s5);
        psum.s6 = sub_group_reduce_add(p.s6); psum.s7 = sub_group_reduce_add(p.s7);
        sum_exp = sum_exp * rescale + psum;

        const short8 pb = (short8)(
            (short)f2bf(p.s0), (short)f2bf(p.s1), (short)f2bf(p.s2), (short)f2bf(p.s3),
            (short)f2bf(p.s4), (short)f2bf(p.s5), (short)f2bf(p.s6), (short)f2bf(p.s7));

        // 3. P * V via XMX DPAS into o_slm[16][512]
        const int kid_a = id_slm[2 * v_p];
        const int kid_b = id_slm[2 * v_p + 1];
        const global ushort* kr_a = (kid_a >= 0) ? (kid_a < n_a ? kv_a + (size_t)kid_a * AD : kv_b + (size_t)(kid_a - n_a) * AD) : kv_a;
        const global ushort* kr_b = (kid_b >= 0) ? (kid_b < n_a ? kv_a + (size_t)kid_b * AD : kv_b + (size_t)(kid_b - n_a) * AD) : kv_a;
        const int sg_r = sg * 8;
        for (int d0 = 0; d0 < AD; d0 += 16) {
            const ushort4 va = (kid_a >= 0) ? vload4(0, kr_a + d0 + v_c0) : (ushort4)(0);
            const ushort4 vb = (kid_b >= 0) ? vload4(0, kr_b + d0 + v_c0) : (ushort4)(0);
            kv_slm[v_p][v_c0 + 0] = as_uint((ushort2)(va.s0, vb.s0));
            kv_slm[v_p][v_c0 + 1] = as_uint((ushort2)(va.s1, vb.s1));
            kv_slm[v_p][v_c0 + 2] = as_uint((ushort2)(va.s2, vb.s2));
            kv_slm[v_p][v_c0 + 3] = as_uint((ushort2)(va.s3, vb.s3));
            barrier(CLK_LOCAL_MEM_FENCE);

            const int col = d0 + lane;
            float8 oc = (float8)(
                o_slm[sg_r + 0][col], o_slm[sg_r + 1][col],
                o_slm[sg_r + 2][col], o_slm[sg_r + 3][col],
                o_slm[sg_r + 4][col], o_slm[sg_r + 5][col],
                o_slm[sg_r + 6][col], o_slm[sg_r + 7][col]);
            oc *= rescale;
            const int8 vv = (int8)(
                (int)kv_slm[0][lane], (int)kv_slm[1][lane],
                (int)kv_slm[2][lane], (int)kv_slm[3][lane],
                (int)kv_slm[4][lane], (int)kv_slm[5][lane],
                (int)kv_slm[6][lane], (int)kv_slm[7][lane]);
            oc = intel_sub_group_bf16_bf16_matrix_mad_k16(pb, vv, oc);
            o_slm[sg_r + 0][col] = oc.s0; o_slm[sg_r + 1][col] = oc.s1;
            o_slm[sg_r + 2][col] = oc.s2; o_slm[sg_r + 3][col] = oc.s3;
            o_slm[sg_r + 4][col] = oc.s4; o_slm[sg_r + 5][col] = oc.s5;
            o_slm[sg_r + 6][col] = oc.s6; o_slm[sg_r + 7][col] = oc.s7;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // 4. Add attention sink and store BF16 output
    sum_exp.s0 += exp(sink[h0 + 0] - smax.s0); sum_exp.s1 += exp(sink[h0 + 1] - smax.s1);
    sum_exp.s2 += exp(sink[h0 + 2] - smax.s2); sum_exp.s3 += exp(sink[h0 + 3] - smax.s3);
    sum_exp.s4 += exp(sink[h0 + 4] - smax.s4); sum_exp.s5 += exp(sink[h0 + 5] - smax.s5);
    sum_exp.s6 += exp(sink[h0 + 6] - smax.s6); sum_exp.s7 += exp(sink[h0 + 7] - smax.s7);
    const float inv_s[8] = {
        1.0f / sum_exp.s0, 1.0f / sum_exp.s1, 1.0f / sum_exp.s2, 1.0f / sum_exp.s3,
        1.0f / sum_exp.s4, 1.0f / sum_exp.s5, 1.0f / sum_exp.s6, 1.0f / sum_exp.s7
    };
    const int sg_r = sg * 8;
    global ushort* o_sg = o + ((size_t)s * (size_t)n_heads + (size_t)h0) * (size_t)AD;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float iv = inv_s[r];
        global ushort* orow = o_sg + (size_t)r * (size_t)AD;
        for (int d = lane; d < AD; d += SG) {
            orow[d] = f2bf(o_slm[sg_r + r][d] * iv);
        }
    }
}
