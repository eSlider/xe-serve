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
    // Unrolled: the loads of 8 iterations are in flight together; each lane still sums its values in index order.
    #pragma unroll 8
    for (int i = lid; i < N; i += 128) { float v = bf2f(xr[i]); s += v * v; }
    s = sub_group_reduce_add(s);
    if (get_sub_group_local_id() == 0) part[get_sub_group_id()] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float r = 1.0f / sqrt(tot / (float)N + eps);
    global ushort* yr = y + (size_t)row * y_stride;
    #pragma unroll 8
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

// ------------------------------------------------------------------------------------------------------------
// mHC mixes + split + Sinkhorn (Block.hc_mixes + hc_split_sinkhorn): one work-group (256) per token.
// x bf16 [T, hc * H]; fn fp32 [24, hc * H]; out pre [T, 4], post [T, 4], comb [T, 16] (fp32).
// ------------------------------------------------------------------------------------------------------------
#define HC 4
#define MIX 24
// hc_split_sinkhorn of one token on one sub-group: lane l = 4 * j + k holds c[j][k] and lanes 0..3 write pre / post.
// Each element sees the same operation sequence as the former one-work-item loop (row and column sums gathered by
// shuffles in that loop's order), so pre, post and comb are unchanged bit for bit, while each of the 20 iterations
// is 2 divides deep instead of 32.
inline void dsv41_sinkhorn_sg(const local float* mixes, const global float* hc_scale, const global float* hc_base,
                              global float* pre, global float* post, global float* comb, int t, int D,
                              float norm_eps, float hc_eps, int iters) {
    const int l = get_sub_group_local_id();
    const int rj = l >> 2, ck = l & 3;
    const float rs = 1.0f / sqrt(mixes[MIX] / (float)D + norm_eps);
    if (l < HC) {
        pre[t * HC + l] = sigmoid_f((mixes[l] * rs) * hc_scale[0] + hc_base[l]) + hc_eps;
        post[t * HC + l] = 2.0f * sigmoid_f((mixes[l + HC] * rs) * hc_scale[1] + hc_base[l + HC]);
    }
    float c = (mixes[2 * HC + l] * rs) * hc_scale[2] + hc_base[2 * HC + l];
    float mx = -INFINITY;
    for (int k = 0; k < HC; ++k) mx = fmax(mx, sub_group_shuffle(c, rj * HC + k));
    c = exp(c - mx);
    float s = 0.0f;
    for (int k = 0; k < HC; ++k) s += sub_group_shuffle(c, rj * HC + k);
    c = c / s + hc_eps;
    s = 0.0f;
    for (int j = 0; j < HC; ++j) s += sub_group_shuffle(c, j * HC + ck);
    c = c / (s + hc_eps);
    for (int it = 1; it < iters; ++it) {
        s = 0.0f;
        for (int k = 0; k < HC; ++k) s += sub_group_shuffle(c, rj * HC + k);
        c = c / (s + hc_eps);
        s = 0.0f;
        for (int j = 0; j < HC; ++j) s += sub_group_shuffle(c, j * HC + ck);
        c = c / (s + hc_eps);
    }
    comb[t * HC * HC + l] = c;
}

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
    // Unrolled: 4 iterations of the 24 fn loads are in flight together (one token per work-group leaves few
    // sub-groups to hide DRAM latency); each lane still accumulates its elements in index order.
    #pragma unroll 4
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
    if (get_sub_group_id() == 0) dsv41_sinkhorn_sg(mixes, hc_scale, hc_base, pre, post, comb, t, D, norm_eps, hc_eps, iters);
}

// Share each FP32 matrix load across four tokens, preserving the one-token
// accumulation and subgroup reduction order.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_hc_mix_sinkhorn_x4(const global ushort* x, const global float* fn, const global float* hc_scale,
                                       const global float* hc_base, global float* pre, global float* post,
                                       global float* comb, const int D, const float norm_eps, const float hc_eps,
                                       const int iters, const int rows) {
    const int t = 4 * get_group_id(0), lid = get_local_id(0);
    const global ushort* xr = x + (size_t)t * D;
    local float4 red[16][MIX + 1];
    local float mixes[4][MIX + 1];
    float4 acc[MIX + 1] = {0};
    for (int i = lid; i < D; i += 256) {
        const float4 v = (float4)(bf2f(xr[i]), t + 1 < rows ? bf2f(xr[D + i]) : 0.0f,
                                  t + 2 < rows ? bf2f(xr[2 * D + i]) : 0.0f,
                                  t + 3 < rows ? bf2f(xr[3 * D + i]) : 0.0f);
        acc[MIX] += v * v;
        #pragma unroll
        for (int j = 0; j < MIX; ++j) acc[j] += v * fn[(size_t)j * D + i];
    }
    #pragma unroll
    for (int j = 0; j <= MIX; ++j) {
        const float4 r = (float4)(sub_group_reduce_add(acc[j].x), sub_group_reduce_add(acc[j].y),
                                  sub_group_reduce_add(acc[j].z), sub_group_reduce_add(acc[j].w));
        if (get_sub_group_local_id() == 0) red[get_sub_group_id()][j] = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid <= MIX) {
        float4 s = 0.0f;
        for (int g = 0; g < 16; ++g) s += red[g][lid];
        mixes[0][lid] = s.x;
        mixes[1][lid] = s.y;
        mixes[2][lid] = s.z;
        mixes[3][lid] = s.w;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int sgi = get_sub_group_id();
    if (sgi < 4 && t + sgi < rows)
        dsv41_sinkhorn_sg(mixes[sgi], hc_scale, hc_base, pre, post, comb, t + sgi, D, norm_eps, hc_eps, iters);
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

// ------------------------------------------------------------------------------------------------------------
// Multi-token router for prefill (S > 16): two kernels replace one dsv41_router work-group per token.
//
// dsv41_router_mt_logits: one work-group (256 = 16 sub-groups of 16) handles RTR_M = 8 tokens and
// 16 * RTR_E = 64 experts (RTR_E = 4 experts per sub-group). The token block's x chunk is unpacked once into
// local memory (RTR_KC = 256 wide, 8 KiB) and reused by all 16 sub-groups; each sub-group loads each x value
// once per k step and reuses it across its RTR_E experts, and each gate row is read once per token block
// instead of once per token. Every per-(token, expert) step keeps the dsv41_router arithmetic and order:
// lane k = lane * 8 step 128, bf16x8_to_f, p = sum_j xf[j] * wf[j] in j order, acc += p,
// sub_group_reduce_add, softplus(threshold 20), sqrt; the raw scores go to score_out [S, E] fp32.
//
// dsv41_router_mt_topk: same selection as dsv41_router (sel = score + bias, top-k by value with the lower id
// on ties, optional normalisation, route_scale), RTR_TK = 8 tokens per work-group (128 = 8 sub-groups of 16).
// Both kernels together are bit-identical to dsv41_router.
// ------------------------------------------------------------------------------------------------------------
#define RTR_M 8
#define RTR_E 4
#define RTR_KC 256
#define RTR_TK 8
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_router_mt_logits(const global ushort* x, const global ushort* w, global float* score_out,
                                   const int S, const int H, const int E) {
    const int sg = get_sub_group_id();
    const int e0 = get_group_id(0) * (SG * RTR_E) + sg * RTR_E;
    const int t0 = get_group_id(1) * RTR_M;
    const int lid = get_local_id(0);
    const int lane = get_sub_group_local_id();
    local float4 xs[RTR_M][RTR_KC / 4];   // x chunk unpacked to fp32 once for all 64 experts
    float acc[RTR_M][RTR_E];
    #pragma unroll
    for (int i = 0; i < RTR_M; ++i)
        #pragma unroll
        for (int b = 0; b < RTR_E; ++b) acc[i][b] = 0.0f;
    const bool full_t = (t0 + RTR_M <= S);
    const bool full_e = (e0 + RTR_E <= E);
    for (int kc0 = 0; kc0 < H; kc0 += RTR_KC) {
        const int len = min(RTR_KC, H - kc0);
        if (len == RTR_KC) {
            const int row = lid / (RTR_KC / 8), col = lid % (RTR_KC / 8);
            const int t = t0 + row;
            uint4 v = (uint4)(0u, 0u, 0u, 0u);
            if (t < S) v = *(const global uint4*)(x + (size_t)t * H + kc0 + col * 8);
            float f[8];
            bf16x8_to_f(v, f);
            xs[row][col * 2] = (float4)(f[0], f[1], f[2], f[3]);
            xs[row][col * 2 + 1] = (float4)(f[4], f[5], f[6], f[7]);
        } else {
            for (int idx = lid; idx < RTR_M * len; idx += 256) {
                const int row = idx / len, col = idx % len;
                const int t = t0 + row;
                const float v = t < S ? bf2f(x[(size_t)t * H + kc0 + col]) : 0.0f;
                ((local float*)xs)[row * RTR_KC + col] = v;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (len == RTR_KC && full_t && full_e) {
            #pragma unroll
            for (int s = 0; s < RTR_KC / 128; ++s) {
                const int k = lane * 8 + s * (SG * 8);
                float wf[RTR_E][8];
                #pragma unroll
                for (int b = 0; b < RTR_E; ++b)
                    bf16x8_to_f(*(const global uint4*)(w + (size_t)(e0 + b) * H + kc0 + k), wf[b]);
                #pragma unroll
                for (int i = 0; i < RTR_M; ++i) {
                    const float4 a = xs[i][k >> 2];
                    const float4 b4 = xs[i][(k >> 2) + 1];
                    const float xf[8] = {a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w};
                    #pragma unroll
                    for (int b = 0; b < RTR_E; ++b) {
                        float p = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) p += xf[j] * wf[b][j];
                        acc[i][b] += p;
                    }
                }
            }
        } else {
            for (int k = lane * 8; k < len; k += SG * 8) {
                float wf[RTR_E][8];
                #pragma unroll
                for (int b = 0; b < RTR_E; ++b) {
                    uint4 v = (uint4)(0u, 0u, 0u, 0u);
                    if (e0 + b < E) v = *(const global uint4*)(w + (size_t)(e0 + b) * H + kc0 + k);
                    bf16x8_to_f(v, wf[b]);
                }
                #pragma unroll
                for (int i = 0; i < RTR_M; ++i) {
                    if (t0 + i < S) {
                        const float4 a = xs[i][k >> 2];
                        const float4 b4 = xs[i][(k >> 2) + 1];
                        const float xf[8] = {a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w};
                        #pragma unroll
                        for (int b = 0; b < RTR_E; ++b) {
                            float p = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) p += xf[j] * wf[b][j];
                            acc[i][b] += p;
                        }
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #pragma unroll
    for (int i = 0; i < RTR_M; ++i) {
        if (t0 + i < S) {
            #pragma unroll
            for (int b = 0; b < RTR_E; ++b) {
                if (e0 + b < E) {
                    const float r = sub_group_reduce_add(acc[i][b]);
                    if (lane == 0) {
                        const float sp = r > 20.0f ? r : log1p(exp(r));
                        score_out[(size_t)(t0 + i) * E + (e0 + b)] = sqrt(sp);
                    }
                }
            }
        }
    }
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_router_mt_topk(const global float* score_in, const global float* bias,
                                 global int* out_idx, global float* out_w, const int S, const int E,
                                 const int top_k, const int norm_topk, const float route_scale) {
    const int si = get_sub_group_id();
    const int t = get_group_id(0) * RTR_TK + si;
    if (t >= S) return;
    const int lane = get_sub_group_local_id();
    local float sel[RTR_TK][512];
    const global float* sc = score_in + (size_t)t * E;
    for (int e = lane; e < E; e += SG) sel[si][e] = sc[e] + bias[e];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    float wsel[16];
    int isel[16];
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        for (int e = lane; e < E; e += SG) {
            const float v = sel[si][e];
            if (v > best || (v == best && e < bi)) { best = v; bi = e; }
        }
        for (int off = 1; off < SG; off <<= 1) {
            const float ov = sub_group_shuffle_xor(best, off);
            const int oi = sub_group_shuffle_xor(bi, off);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (bi < 0 || bi >= E) bi = 0;
        isel[k] = bi;
        wsel[k] = sc[bi];
        if (lane == 0) sel[si][bi] = -INFINITY;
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

// ------------------------------------------------------------------------------------------------------------
// Small-S router logits for decode, verify and DSpark drafts (S <= RTR_SM_MAXS): one sub-group per expert,
// RTR_SM_EPG = 4 experts per 64-wide work-group, so E = 384 runs as 96 work-groups instead of S work-groups of
// dsv41_router that each stream the whole gate. Each gate row is read once for all S tokens. Per (token, expert)
// the arithmetic and order match dsv41_router exactly (lane k = lane * 8 step 128, bf16x8_to_f,
// p = sum_j xf[j] * wf[j] in j order, acc += p, sub_group_reduce_add, softplus(threshold 20), sqrt).
// Followed by dsv41_router_mt_topk; together bit-identical to dsv41_router.
// ------------------------------------------------------------------------------------------------------------
#define RTR_SM_MAXS 16
#define RTR_SM_EPG 4
__attribute__((reqd_work_group_size(SG * RTR_SM_EPG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_router_sm_logits(const global ushort* x, const global ushort* w, global float* score_out,
                                   const int S, const int H, const int E) {
    const int e = get_group_id(0) * RTR_SM_EPG + get_sub_group_id();
    if (e >= E) return;
    const int lane = get_sub_group_local_id();
    const global ushort* wr = w + (size_t)e * H;
    float acc[RTR_SM_MAXS];
    #pragma unroll
    for (int t = 0; t < RTR_SM_MAXS; ++t) acc[t] = 0.0f;
    for (int k = lane * 8; k < H; k += SG * 8) {
        float wf[8];
        bf16x8_to_f(*(const global uint4*)(wr + k), wf);
        #pragma unroll
        for (int t = 0; t < RTR_SM_MAXS; ++t) {
            if (t < S) {
                float xf[8];
                bf16x8_to_f(*(const global uint4*)(x + (size_t)t * H + k), xf);
                float p = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) p += xf[j] * wf[j];
                acc[t] += p;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < RTR_SM_MAXS; ++t) {
        if (t < S) {
            const float r = sub_group_reduce_add(acc[t]);
            if (lane == 0) {
                const float sp = r > 20.0f ? r : log1p(exp(r));
                score_out[(size_t)t * E + e] = sqrt(sp);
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

// Fused dsv41_swiglu + exl3_moe_input_had128_slab_bf16 for the grouped routed-expert path (S <= 16): pair pos reads its
// gate/up rows (bf16), forms bf16(rw[pos] * silu(g) * u) exactly as dsv41_swiglu, multiplies by the w2 suh of its expert
// slot (Slab + PairSlot[pos] * slot_bytes + suh_off), runs the sub-group H128 and writes the FP16 rotated activation the
// w2 decode kernel reads. The bf16 round trip is kept, so the output is bit-identical to the two kernels it replaces
// (tests/test_dsv41_grouped_moe_gpu.cpp) while the [P, I] bf16 intermediate never touches DRAM.
// Grid: (I / 128, P, 1), Local: (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_moe_swiglu_rot_slab(const global ushort* g, const global ushort* u, const global float* rw,
                                      const global int* pair_slot, const global uchar* slab, global half* out,
                                      const ulong slot_bytes, const ulong suh_off, const int P, const int I,
                                      const float limit, const int has_w) {
    const int blk = (int)get_group_id(0);
    const int pos = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    if (pos >= P) return;
    const size_t k0 = (size_t)blk * 128;
    const size_t row = (size_t)pos * (size_t)I + k0;
    const ushort8 graw = intel_sub_group_block_read_us8(g + row);
    const ushort8 uraw = intel_sub_group_block_read_us8(u + row);
    const global ushort* suh = (const global ushort*)(slab + (ulong)pair_slot[pos] * slot_bytes + suh_off) + k0;
    const ushort8 sraw = intel_sub_group_block_read_us8(suh);
    const float w = has_w ? rw[pos] : 1.0f;
    float v[8];
    for (int j = 0; j < 8; ++j) {
        float gv = bf2f(graw[j]), uv = bf2f(uraw[j]);
        if (limit > 0.0f) { uv = clamp(uv, -limit, limit); gv = fmin(gv, limit); }
        float h = silu_f(gv) * uv;
        if (has_w) h = w * h;
        v[j] = bf2f(f2bf(h)) * (float)as_half(sraw[j]);
    }
    fwht128_sg16(v, lane);
    ushort8 o;
    for (int j = 0; j < 8; ++j) o[j] = as_ushort((half)v[j]);
    intel_sub_group_block_write_us8((global ushort*)(out + row), o);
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
// One work-group per (s, 16 consecutive t): work-item h (one per head) keeps q[s, h] in registers and reads the 16
// keys with uniform loads; the head sum runs in head order from SLM. Every q . k keeps the fp32 order of the
// reference loop (8-wide partial sums, added in dim order). H_I = 32 heads, D_I = 128.
// ------------------------------------------------------------------------------------------------------------
#define IH 32
#define ID 128
__attribute__((reqd_work_group_size(IH, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_indexer_score(const global ushort* q, const global ushort* k, const global ushort* w,
                                global float* score, const int Tc, const int score_stride, const int causal,
                                const int ratio, const int n_vis, const float wscale) {
    const int s = get_group_id(1);
    const int h = get_local_id(0);
    const int t0 = get_group_id(0) * SG;
    // causal == 0: non-causal (n_vis); causal > 0: causal starting at pos0 = causal - 1
    const int vis = causal ? (causal + s) / ratio : n_vis;
    const int nt = min(SG, min(Tc, vis) - t0);   // keys of this tile with a real score (uniform)
    local float term[SG][IH];
    if (nt > 0) {
        const global ushort* qh = q + ((size_t)s * IH + h) * ID;
        float dot[SG];
        for (int i = 0; i < SG; ++i) dot[i] = 0.0f;
        for (int c = 0; c < ID; c += 8) {
            float qf[8];
            bf16x8_to_f(*(const global uint4*)(qh + c), qf);
            for (int i = 0; i < SG; ++i) {
                float kf[8];
                bf16x8_to_f(*(const global uint4*)(k + (size_t)(t0 + min(i, nt - 1)) * ID + c), kf);
                float p = 0.0f;
                for (int j = 0; j < 8; ++j) p += qf[j] * kf[j];
                dot[i] += p;
            }
        }
        const float wh = bfr(bf2f(w[s * IH + h]) * wscale);
        for (int i = 0; i < SG; ++i) term[i][h] = bfr(fmax(bfr(dot[i]), 0.0f) * wh);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int t = t0 + h;
    if (h >= SG || t >= Tc) return;
    if (t >= vis) { score[(size_t)s * score_stride + t] = -INFINITY; return; }
    float acc = 0.0f;
    for (int hh = 0; hh < IH; ++hh) acc += term[h][hh];
    score[(size_t)s * score_stride + t] = bfr(acc);
}

// Order-preserving key of a float score: a larger float has a larger key.
inline uint dsv41_ord_key(const float v) {
    const uint u = as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One radix-select level (256 work-items): hist[] counts the candidates whose key matches the current prefix, binned
// by the next 8 key bits. Finds the bin that holds the need-th largest candidate: pick[0] = that bin,
// pick[1] = candidates in higher bins. Exact, so the selected set equals that of a full sort.
inline void dsv41_rs_pick(local uint* hist, local uint* pick, const uint need) {
    const int lid = get_local_id(0);
    const uint c = hist[255 - lid];
    const uint cum = work_group_scan_inclusive_add(c);
    if (cum >= need && cum - c < need) { pick[0] = (uint)(255 - lid); pick[1] = cum - c; }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Candidate blocks (select_candidate_blocks): block score = max over block_size positions; the block holding the
// newest visible position is pinned (+inf); keep the top `topk_blocks` blocks whose score is > -inf.
// Writes keep[s, b] (uchar) for all ceil(Tc / block) blocks. One work-group (256) per query row; ties -> lower block.
// Blocks past the newest visible one hold only masked (-inf) positions: they are counted, never read.
// The threshold is the topk_blocks-th largest block key over all blocks (-inf included), found by a 4-level radix
// select; blocks above it are kept, ties fill the remaining slots in block order.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_candidate_blocks(const global float* score, global uchar* keep, global float* bscore,
                                   const int Tc, const int score_stride, const int block, const int topk_blocks,
                                   const int causal, const int ratio, const int n_vis) {
    const int s = get_group_id(0);
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    local uint hist[256];
    local uint pick[2];
    local int seg_cnt[2][16];
    const int nb = (Tc + block - 1) / block;
    // causal == 0: non-causal (n_vis); causal > 0: causal starting at pos0 = causal - 1
    const int vis = causal ? (causal + s) / ratio : n_vis;
    const int last_blk = vis >= 1 ? (vis - 1) / block : -1;
    const int nbv = clamp(last_blk + 1, 0, nb);     // blocks with a visible position; the rest are -inf
    const int n_tail = nb - nbv;
    const uint key_ninf = dsv41_ord_key(-INFINITY);
    global float* bs = bscore + (size_t)s * nb;
    global uchar* kp_row = keep + (size_t)s * (size_t)nb;
    for (int b = lid; b < nbv; b += 256) {
        float m = -INFINITY;
        for (int i = 0; i < block; ++i) {
            const int t = b * block + i;
            if (t < Tc) m = fmax(m, score[(size_t)s * score_stride + t]);
        }
        bs[b] = (b == last_blk) ? INFINITY : m;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    const int k = min(topk_blocks, nb);
    const int all = k == nb;
    uint prefix = 0u, pmask = 0u, need = (uint)k;
    for (int level = 0; level < 4 && !all && k > 0; ++level) {
        const int shift = 24 - 8 * level;
        hist[lid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int b = lid; b < nbv; b += 256) {
            const uint key = dsv41_ord_key(bs[b]);
            if ((key & pmask) == prefix) atomic_inc(&hist[(key >> shift) & 255u]);
        }
        if (lid == 0 && n_tail > 0 && (key_ninf & pmask) == prefix) atomic_add(&hist[(key_ninf >> shift) & 255u], (uint)n_tail);
        barrier(CLK_LOCAL_MEM_FENCE);
        dsv41_rs_pick(hist, pick, need);
        prefix |= pick[0] << shift;
        pmask |= 0xFFu << shift;
        need -= pick[1];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint thr = k > 0 ? prefix : 0xFFFFFFFFu;   // k == 0 keeps nothing
    const int tie_take = all ? 0 : (int)need;
    // Ordered tie admission: sub-group sg owns a contiguous run of blocks; count its ties, then scan in order.
    const int seg = (((nbv + 15) >> 4) + 15) & ~15;
    const int b_beg = min(nbv, sg * seg), b_end = min(nbv, b_beg + seg);
    int n_tie = 0;
    for (int b = b_beg + lane; b < b_end && !all; b += SG) n_tie += dsv41_ord_key(bs[b]) == thr;
    n_tie = sub_group_reduce_add(n_tie);
    if (lane == 0) seg_cnt[1][sg] = n_tie;
    barrier(CLK_LOCAL_MEM_FENCE);
    int tie_base = 0;
    for (int i = 0; i < sg; ++i) tie_base += seg_cnt[1][i];
    for (int b0 = b_beg; b0 < b_end; b0 += SG) {
        const int b = b0 + lane;
        int is_tie = 0, kp = 0;
        float v = -INFINITY;
        if (b < b_end) {
            v = bs[b];
            const uint key = dsv41_ord_key(v);
            is_tie = !all && key == thr;
            kp = all || key > thr;
        }
        const int tie_rank = tie_base + sub_group_scan_exclusive_add(is_tie);
        if (b < b_end) kp_row[b] = (uchar)((kp || (is_tie && tie_rank < tie_take)) && (v > -INFINITY));
        tie_base += sub_group_reduce_add(is_tie);
    }
    for (int b = nbv + lid; b < nb; b += 256) kp_row[b] = (uchar)0;
}

// Sorted top-k (Indexer.forward tail): pick the k largest finite scores (masked by block-level keep[] when use_keep),
// ties -> lower position, write them in ascending position order + offset, then -1 up to out_k. One work-group per row.
// Only positions below the row's visible count are read (the rest are -inf by construction of the score kernels).
// The k-th largest key comes from an 8-bit-digit radix select: up to 4 histogram passes, 2 for bf16 scores (see the
// AND / OR check); a row with at most k candidates takes them all after one pass. The ordered write is one counting pass and one scan pass per sub-group run.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_topk_sorted(const global float* score, const global uchar* keep, global int* out,
                              const int Tc, const int score_stride, const int k_req, const int out_k,
                              const int use_keep, const int offset, const int keep_stride, const int keep_block,
                              const int causal, const int ratio) {
    const int s = get_group_id(0);
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    local uint hist[256];
    local uint pick[2];
    local int seg_cnt[2][16];
    const global float* sr = score + (size_t)s * score_stride;
    const global uchar* kr = keep + (size_t)s * keep_stride;
    const int kb = keep_block > 0 ? keep_block : 1;
    // causal == 0: every position may be finite; causal > 0: positions >= (causal + s) / ratio are -inf
    const int lim = causal ? min(Tc, (causal + s) / ratio) : Tc;
    if (k_req <= 0 || out_k <= 0) {
        for (int i = lid; i < out_k; i += 256) out[(size_t)s * out_k + i] = -1;
        return;
    }
#define DSV41_TK_VALID(t, v) ((v) > -INFINITY && (!use_keep || kr[(t) / kb]))
    // The AND / OR of the candidate keys of a level tell when every candidate shares the bits below its digit
    // (scores are bf16, so this holds after the top 16 bits): the threshold is then complete without more passes.
    local uint key_and, key_or;
    uint prefix = 0u, pmask = 0u, need = 0u;
    int k = 0, all = 0;
    for (int level = 0; level < 4; ++level) {
        const int shift = 24 - 8 * level;
        hist[lid] = 0u;
        if (lid == 0) { key_and = 0xFFFFFFFFu; key_or = 0u; }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint my_and = 0xFFFFFFFFu, my_or = 0u;
        for (int t = lid; t < lim; t += 256) {
            const float v = sr[t];
            if (DSV41_TK_VALID(t, v)) {
                const uint key = dsv41_ord_key(v);
                if ((key & pmask) == prefix) {
                    atomic_inc(&hist[(key >> shift) & 255u]);
                    my_and &= key;
                    my_or |= key;
                }
            }
        }
        atomic_and(&key_and, my_and);
        atomic_or(&key_or, my_or);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (level == 0) {
            const int n_fin = work_group_reduce_add((int)hist[lid]);
            k = min(min(k_req, out_k), n_fin);
            all = k == n_fin;
            if (all) break;
            need = (uint)k;
        }
        dsv41_rs_pick(hist, pick, need);
        prefix |= pick[0] << shift;
        pmask |= 0xFFu << shift;
        need -= pick[1];
        const uint low = shift ? (1u << shift) - 1u : 0u;
        const int done = ((key_and ^ key_or) & low) == 0u;
        if (done) prefix |= key_and & low;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (done) break;
    }
    const uint thr = prefix;
    const int tie_take = all ? 0 : (int)need;
    const int seg = (((lim + 15) >> 4) + 15) & ~15;
    const int t_beg = min(lim, sg * seg), t_end = min(lim, t_beg + seg);
    int n_gt = 0, n_tie = 0;
    for (int t = t_beg + lane; t < t_end; t += SG) {
        const float v = sr[t];
        if (DSV41_TK_VALID(t, v)) {
            const uint key = dsv41_ord_key(v);
            n_gt += all || key > thr;
            n_tie += !all && key == thr;
        }
    }
    n_gt = sub_group_reduce_add(n_gt);
    n_tie = sub_group_reduce_add(n_tie);
    if (lane == 0) { seg_cnt[0][sg] = n_gt; seg_cnt[1][sg] = n_tie; }
    barrier(CLK_LOCAL_MEM_FENCE);
    int gt_base = 0, tie_base = 0;
    for (int i = 0; i < sg; ++i) { gt_base += seg_cnt[0][i]; tie_base += seg_cnt[1][i]; }
    int written = gt_base + min(tie_base, tie_take);
    global int* orow = out + (size_t)s * out_k;
    for (int t0 = t_beg; t0 < t_end; t0 += SG) {
        const int t = t0 + lane;
        int is_gt = 0, is_tie = 0;
        if (t < t_end) {
            const float v = sr[t];
            if (DSV41_TK_VALID(t, v)) {
                const uint key = dsv41_ord_key(v);
                is_gt = all || key > thr;
                is_tie = !all && key == thr;
            }
        }
        const int tie_rank = tie_base + sub_group_scan_exclusive_add(is_tie);
        const int take = is_gt || (is_tie && tie_rank < tie_take);
        const int slot = written + sub_group_scan_exclusive_add(take);
        if (take) orow[slot] = t + offset;
        written += sub_group_reduce_add(take);
        tie_base += sub_group_reduce_add(is_tie);
    }
#undef DSV41_TK_VALID
    for (int i = k + lid; i < out_k; i += 256) orow[i] = -1;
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

// Index tables of a grouped projection (src/dsv41_exl3_group.hpp) over rows x G pairs, pair p = r * G + g:
// ids[p] = g; perm[g * rows + r] = p (group-major order of the prefill GEMM); tiles[t] = (group, first group-major pair,
// count) of at most 128 pairs; n_tiles[0] = G * ceil(rows / 128). Grid: ceil(rows * G / 256) x 256.
kernel void dsv41_group_pairs(global int* ids, global int* perm, global int* tiles, global int* n_tiles,
                              const int rows, const int G) {
    const int i = get_global_id(0);
    if (i < rows * G) {
        const int g = i / rows;
        ids[i] = i % G;
        perm[i] = (i - g * rows) * G + g;
    }
    const int tpg = (rows + 127) / 128;
    if (i < G * tpg) {
        const int g = i / tpg, t = i - g * tpg;
        tiles[3 * i] = g;
        tiles[3 * i + 1] = g * rows + t * 128;
        tiles[3 * i + 2] = min(128, rows - t * 128);
    }
    if (i == 0) n_tiles[0] = G * tpg;
}

// GPU-side EXL3 128-K super-tile repacker for one whole expert (w1, w3, w2 in a single launch), byte-for-byte identical
// to exl3_pack_supertile_slice_block, with the suh/svh copy fused in. Input per projection: raw_u16 [K/16, N/16, 8*bits2]
// ushort; output w_pack [(K/128) * (2*bits2), N] uint. Work-group (256 work-items) = one K-block x up to 8 column tiles:
// the 8 raw tile rows of the block are read as coalesced runs into local memory, then every output word (row r of the
// block, column word rem) is gathered from local memory and stored in a contiguous row run. Zero private arrays, so
// 0 B spill on both bmg_g21 and bmg_g31 for every bitrate.
// Output word (r, c0, half), p0 = 4 * r + 2 * half: (h(p0) << 16) | h(p0 + 1), h(p) = tile (p / bits2) ushort
// ((bits2 * c0 + p % bits2) ^ 1) of the column tile.
// Grid: sum over projections of (K/128) * ceil(N/128) work-groups, Local: (256, 1, 1). raw_off / dst_off index
// (projection * 3 + {w, suh, svh}); the struct layout is Dsv41Repack3 in src/dsv41_repack.hpp.
#define RP_T 8
typedef struct {
    ulong raw_off[9];
    ulong dst_off[9];
    int k[3];
    int n[3];
    int bits2[3];
} dsv41_rp3;

__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void dsv41_exl3_repack_expert(const global uchar* raw, global uchar* dst, const dsv41_rp3 d) {
    local ushort slm[8 * (RP_T * 8 * 16 + 8)] __attribute__((aligned(16)));   // kt x (shift, tile, word) for bits2 <= 16
    const int lid = (int)get_local_id(0);
    int g = (int)get_group_id(0);
    const int nct0 = ((d.n[0] >> 4) + RP_T - 1) / RP_T, nwg0 = (d.k[0] >> 7) * nct0;
    const int nct1 = ((d.n[1] >> 4) + RP_T - 1) / RP_T, nwg1 = (d.k[1] >> 7) * nct1;
    int pj = 2;
    if (g < nwg0) pj = 0;
    else if (g < nwg0 + nwg1) { pj = 1; g -= nwg0; }
    else g -= nwg0 + nwg1;
    const int K = pj == 0 ? d.k[0] : pj == 1 ? d.k[1] : d.k[2];
    const int N = pj == 0 ? d.n[0] : pj == 1 ? d.n[1] : d.n[2];
    const int bits2 = pj == 0 ? d.bits2[0] : pj == 1 ? d.bits2[1] : d.bits2[2];
    const ulong raw_w = pj == 0 ? d.raw_off[0] : pj == 1 ? d.raw_off[3] : d.raw_off[6];
    const ulong raw_suh = pj == 0 ? d.raw_off[1] : pj == 1 ? d.raw_off[4] : d.raw_off[7];
    const ulong raw_svh = pj == 0 ? d.raw_off[2] : pj == 1 ? d.raw_off[5] : d.raw_off[8];
    const ulong dst_w = pj == 0 ? d.dst_off[0] : pj == 1 ? d.dst_off[3] : d.dst_off[6];
    const ulong dst_suh = pj == 0 ? d.dst_off[1] : pj == 1 ? d.dst_off[4] : d.dst_off[7];
    const ulong dst_svh = pj == 0 ? d.dst_off[2] : pj == 1 ? d.dst_off[5] : d.dst_off[8];
    const int tn = N >> 4;
    const int nct = (tn + RP_T - 1) / RP_T;
    const int nwg = (K >> 7) * nct;
    const int blk = g / nct;
    const int c_base = (g - blk * nct) * RP_T;
    const int nt = min(RP_T, tn - c_base);
    const int nw16 = 8 * bits2;
    const int run = nt * nw16;

    const global ushort* suh_s = (const global ushort*)(raw + raw_suh);
    global ushort* suh_d = (global ushort*)(dst + dst_suh);
    for (int i = g * 256 + lid; i < K; i += nwg * 256) suh_d[i] = suh_s[i];
    const global ushort* svh_s = (const global ushort*)(raw + raw_svh);
    global ushort* svh_d = (global ushort*)(dst + dst_svh);
    for (int i = g * 256 + lid; i < N; i += nwg * 256) svh_d[i] = svh_s[i];

    // The raw part is only 2-byte aligned (safetensors offsets): read 16-byte aligned vectors that start up to 14 bytes
    // before it and shift the gather by a2 ushorts. Every tile row starts a multiple of 8 ushorts after the first.
    const int a2 = (int)(((ulong)(raw + raw_w) & 15ul) >> 1);
    const global ushort* src0 = (const global ushort*)(raw + raw_w) - a2;
    const int rs = (run + a2 + 7) & ~7;
    const int nv = rs >> 3;
    {
        // 32 work-items per tile row, so the 8 rows load concurrently
        const int kt = lid >> 5;
        const global uint4* sv = (const global uint4*)(src0 + ((size_t)(blk * 8 + kt) * (size_t)tn + (size_t)c_base) * (size_t)nw16);
        for (int v = lid & 31; v < nv; v += 32) *(local uint4*)(slm + kt * rs + 8 * v) = sv[v];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int rpb = 2 * bits2;
    const int inv = (65535 + bits2) / bits2;   // ceil(2^16 / bits2): p * inv >> 16 == p / bits2 for p < 4096
    const int lane_w = lid & 127;
    if (lane_w < nt * 16) {
        const int t = lane_w >> 4;
        const int c0 = lane_w & 7;
        const int half_i = (lane_w >> 3) & 1;
        global uint* out = (global uint*)(dst + dst_w) + (size_t)blk * (size_t)rpb * (size_t)N + (size_t)c_base * 16 + lane_w;
        for (int r = lid >> 7; r < rpb; r += 2) {
            const int p0 = 4 * r + 2 * half_i;
            const int kt0 = (p0 * inv) >> 16;
            const int j0 = p0 - kt0 * bits2;
            const int kt1 = ((p0 + 1) * inv) >> 16;
            const int j1 = p0 + 1 - kt1 * bits2;
            const ushort h0 = slm[kt0 * rs + a2 + t * nw16 + ((bits2 * c0 + j0) ^ 1)];
            const ushort h1 = slm[kt1 * rs + a2 + t * nw16 + ((bits2 * c0 + j1) ^ 1)];
            out[(size_t)r * (size_t)N] = ((uint)h0 << 16) | (uint)h1;
        }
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

// Block form of dsv41_moe_accum_bf16 for the grouped prefill MoE: adds the outputs of pairs [p0, p0 + np) to the FP32
// accumulator. Token toks[y] walks its top_k pairs in combine order (order[t * top_k + j], ascending expert id) and adds
// those inside the block, so each token still sums its experts one by one in ascending expert order.
// yp row = pair - p0. Grid: (ceil(H / 256), n_toks, 1), Local: (256, 1, 1).
kernel void dsv41_moe_accum_block_bf16(const global ushort* yp, const global int* order, const global int* toks,
                                       global float* acc, const int H, const int top_k, const int p0, const int np) {
    const int d = get_global_id(0);
    if (d >= H) return;
    const int t = toks[get_group_id(1)];
    const size_t i = (size_t)t * (size_t)H + (size_t)d;
    float a = acc[i];
    for (int j = 0; j < top_k; ++j) {
        const int r = order[t * top_k + j] - p0;
        if (r >= 0 && r < np) a += bf2f(yp[(size_t)r * (size_t)H + (size_t)d]);
    }
    acc[i] = a;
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

// Blocked-tiling BF16-weight linear: y[M, N] = x[M, K] @ w[N, K]^T, bit-identical to dsv41_bf16_linear_xmx
// (the same ascending 16-wide DPAS K steps accumulated in FP32, the same f2bf output rounding).
// The 32x32 tile of dsv41_bf16_linear_xmx re-reads both operands for every work-group, so a tall-N projection
// such as the Engram wkv [25600, 6144] streams ~10 GB per 512-row chunk and stays DRAM-bound. This layout gives
// every sub-group a 16-row x 32-column tile (2 M blocks of 8, 2 N panels of 16) with hardware 2D block reads for
// the activations and one 32-byte weight row load per lane:
//   work-group = 2 M x 4 N sub-groups = 32 rows x 128 columns, 128 threads;
//   1-D grid of ceil(M / 32) * ceil(N / 128) work-groups, the M block varying fastest, so a wave of work-groups
//   sweeps one 128-column weight panel and that panel stays L2-resident (weights read from DRAM once per call).
// A sub-group whose 16-row block is past M returns before any load (the decode rows keep the weight traffic of
// one 128-column panel per work-group); the second 8-row block is skipped when M does not reach it.
// Requires K % 32 == 0.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_bf16_linear_xmx_blk(const global ushort* x, const global ushort* w, global void* y,
                                      const int M, const int N, const int K, const int x_stride, const int out_f32) {
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int m_groups = (M + 31) / 32;
    const int lin = (int)get_group_id(0);
    const int mb = lin % m_groups;
    const int nb = lin / m_groups;
    const int m0 = mb * 32 + (sg >> 2) * 16;   // 16 rows per sub-group: 2 M blocks of 8
    const int n0 = nb * 128 + (sg & 3) * 32;   // 32 columns per sub-group: 2 N panels of 16
    if (m0 >= M || n0 >= N) return;
    const int col0 = n0 + lane, col1 = n0 + 16 + lane;
    const int wcol0 = min(col0, N - 1), wcol1 = min(col1, N - 1);
    const global ushort* wrow0 = w + (size_t)wcol0 * (size_t)K;
    const global ushort* wrow1 = w + (size_t)wcol1 * (size_t)K;
    const bool has_m1 = m0 + 8 < M;
    const int x_pitch = x_stride * 2;
    float8 c00 = (float8)(0.0f), c10 = c00, c01 = c00, c11 = c00;   // [M block 0 / 1][N panel 0 / 1]
    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0, m0), ab0);
        if (has_m1)
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, x_pitch, M, x_pitch, (int2)(k0, m0 + 8), ab1);
        const short8 x00 = as_short8(vload8(0, &ab0[0]));   // rows m0..m0+7, k block 0
        const short8 x01 = as_short8(vload8(0, &ab0[8]));   // rows m0..m0+7, k block 1
        short8 x10 = x00, x11 = x01;
        if (has_m1) {
            x10 = as_short8(vload8(0, &ab1[0]));
            x11 = as_short8(vload8(0, &ab1[8]));
        }
        {
            const global uint4* wp = (const global uint4*)(wrow0 + k0);
            const int8 w0 = as_int8((uint8)(wp[0], wp[1]));
            const int8 w1 = as_int8((uint8)(wp[2], wp[3]));
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c00);
            c00 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c00);
            if (has_m1) {
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c10);
                c10 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c10);
            }
        }
        {
            const global uint4* wp = (const global uint4*)(wrow1 + k0);
            const int8 w0 = as_int8((uint8)(wp[0], wp[1]));
            const int8 w1 = as_int8((uint8)(wp[2], wp[3]));
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x00, w0, c01);
            c01 = intel_sub_group_bf16_bf16_matrix_mad_k16(x01, w1, c01);
            if (has_m1) {
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x10, w0, c11);
                c11 = intel_sub_group_bf16_bf16_matrix_mad_k16(x11, w1, c11);
            }
        }
    }
    // Output: acc[r] is row (m block + r) of this lane's column; 16 lanes write 16 consecutive columns per row.
    if (col0 < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) {
                if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col0] = c00[r];
                else ((global ushort*)y)[(size_t)row * (size_t)N + (size_t)col0] = f2bf(c00[r]);
            }
            const int row1 = row + 8;
            if (has_m1 && row1 < M) {
                if (out_f32) ((global float*)y)[(size_t)row1 * (size_t)N + (size_t)col0] = c10[r];
                else ((global ushort*)y)[(size_t)row1 * (size_t)N + (size_t)col0] = f2bf(c10[r]);
            }
        }
    }
    if (col1 < N) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + r;
            if (row < M) {
                if (out_f32) ((global float*)y)[(size_t)row * (size_t)N + (size_t)col1] = c01[r];
                else ((global ushort*)y)[(size_t)row * (size_t)N + (size_t)col1] = f2bf(c01[r]);
            }
            const int row1 = row + 8;
            if (has_m1 && row1 < M) {
                if (out_f32) ((global float*)y)[(size_t)row1 * (size_t)N + (size_t)col1] = c11[r];
                else ((global ushort*)y)[(size_t)row1 * (size_t)N + (size_t)col1] = f2bf(c11[r]);
            }
        }
    }
}

// Indexer queries in DPAS A-tile order for dsv41_indexer_score_xmx: qt[s / 8][h][c][r][k] = q[s / 8 * 8 + r][h][c * 16 + k]
// (r < 8, k < 16); rows at or past n_rows are 0. One work-item per element of the padded tile set.
kernel void dsv41_ix_q_tiles(const global ushort* q, global ushort* qt, const int n_rows) {
    const int i = get_global_id(0);
    const int n_tiles = (n_rows + 7) / 8;
    if (i >= n_tiles * 8 * IH * ID) return;
    const int kk = i & 15, r = (i >> 4) & 7, c = (i >> 7) & 7, h = (i >> 10) & (IH - 1), tile = i >> 15;
    const int s = tile * 8 + r;
    qt[i] = s < n_rows ? q[((size_t)s * IH + h) * ID + c * 16 + kk] : (ushort)0;
}

// Indexer score on XMX for prefill (same result as dsv41_indexer_score_xmx64 bit for bit: every score is the same
// DPAS chain over the 8 16-dim slices per head, and the heads are folded in order 0..31).
// One sub-group per (8 query rows, 16 keys): the 16 keys' 128 dims stay in registers (one B operand per 16-dim slice)
// and serve all 32 heads of all 8 rows; each A operand (8 rows x 16 dims of one head) is one 256-byte block read from
// the dsv41_ix_q_tiles layout. Tiles past the last row's visible count only write -inf.
// Grid: ((Tc + 15) / 16, (n_rows + 7) / 8), local 16.
__attribute__((reqd_work_group_size(SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_indexer_score_xmx(const global ushort* qt, const global ushort* k, const global ushort* w,
                                    global float* score, const int Tc, const int score_stride, const int causal,
                                    const int ratio, const int n_vis, const float wscale, const int n_rows) {
    const int tile = get_group_id(1);
    const int s0 = tile * 8;
    const int lane = get_sub_group_local_id();
    const int t_blk = get_group_id(0) * SG;
    const int t = t_blk + lane;
    const int s_hi = min(s0 + 8, n_rows) - 1;
    // causal == 0: non-causal (n_vis); causal > 0: causal starting at pos0 = causal - 1; visible counts grow with s
    const int vis_hi = min(Tc, causal ? (causal + s_hi) / ratio : n_vis);
    if (t_blk >= vis_hi) {
        if (t < Tc)
            for (int s = s0; s <= s_hi; ++s) score[(size_t)s * score_stride + t] = -INFINITY;
        return;
    }
    const global ushort* kr = k + (size_t)(t < vis_hi ? t : 0) * ID;
    int8 b[ID / 16];
    #pragma unroll
    for (int c = 0; c < ID / 16; ++c) b[c] = as_int8(vload16(0, kr + c * 16));
    const global ushort* qa = qt + (size_t)tile * 8 * IH * ID;
    float8 acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (int h = 0; h < IH; ++h) {
        float8 d = (float8)(0.0f);
        #pragma unroll
        for (int c = 0; c < ID / 16; ++c)
            d = intel_sub_group_bf16_bf16_matrix_mad_k16(
                as_short8(intel_sub_group_block_read_us8(qa + ((size_t)h * (ID / 16) + c) * 128)), b[c], d);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float wr = bfr(bf2f(w[(size_t)min(s0 + r, n_rows - 1) * IH + h]) * wscale);
            acc[r] += bfr(fmax(bfr(d[r]), 0.0f) * wr);
        }
    }
    if (t < Tc) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int s = s0 + r;
            if (s >= n_rows) break;
            const int vis = causal ? (causal + s) / ratio : n_vis;
            score[(size_t)s * score_stride + t] = t < vis ? bfr(acc[r]) : -INFINITY;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// Sparse MQA attention on XMX for every row count (prefill, decode, verify, DSpark). Same contract as the
// reference: one shared KV row per index (window rows from kv_a, index >= n_a reads kv_b[index - n_a], -1 = empty),
// scores * scale, online softmax over 64-wide index blocks with the running max seeded at -1e30, probabilities
// rounded to bf16 before P.V, attn_sink per head added at the end.
// One work-group per (query row, 16 * SA_NG heads): it reads only its own row, so a row's output does not depend on how
// many rows the call holds (serial decode and multi-token verify give identical rows). Heads >= n_heads are masked.
// Grid: ((n_heads + 16 * SA_NG - 1) / (16 * SA_NG), S, 1), local: (256, 1, 1) = 16 sub-groups, two barriers per 128 keys.
// The work-group's heads form 2 * SA_NG groups of 8 (one DPAS M tile each). Sub-group sg owns SA_NG groups starting at
// g0 = SA_NG * (sg & 1), so every K/V operand it loads feeds SA_NG DPAS, and per 128-key tile:
//   1. Q.K^T of its heads x keys [kc*16, kc*16 + 16) (kc = sg >> 1) over all 512 dims, and the chunk max;
//   2. the running max after each 64-key block (from the chunk maxima), the probabilities of its own chunk
//      (bf16 for P.V) and their fp32 sum;
//   3. P.V of its heads x dims [dp*64, dp*64 + 64) (dp = sg >> 1) over both blocks, in order.
// The 256-GRF build compiles SA_NG = 2 (32 heads per work-group). The engine loads the 128-GRF build, SA_NG = 1
// (16 heads): on B70 it is 1.1-1.4x faster up to 16 rows and within 3% above (tests/test_dsv41_attn_kernels_gpu.cpp).
// Each score, probability and output is computed by the same operation sequence as with one 8-head group per
// sub-group, so the result is the same bit for bit. A block with no index left is a no-op (its max is -inf:
// rescale 1, sum 0), so empty blocks skip P.V.
// ------------------------------------------------------------------------------------------------------------
#define AD 512   // head dim
#define SA_TK 128
#ifdef DSV41_GRF128
#define SA_NG 1  // 8-head groups per sub-group
#else
#define SA_NG 2
#endif
#define SA_HG (2 * SA_NG)  // 8-head groups per work-group
inline int sa_index(const global int* iw, const global int* ic, const int nw, const int topk, const int pos) {
    return pos < nw ? iw[pos] : (pos < topk ? ic[pos - nw] : -1);
}
inline const global ushort* sa_row(const global ushort* kv_a, const global ushort* kv_b, const int n_a, const int id) {
    return id < n_a ? kv_a + (size_t)id * AD : kv_b + (size_t)(id - n_a) * AD;
}
inline float8 sa_bcast8(const float v) {
    return (float8)(sub_group_broadcast(v, 0), sub_group_broadcast(v, 1), sub_group_broadcast(v, 2),
                    sub_group_broadcast(v, 3), sub_group_broadcast(v, 4), sub_group_broadcast(v, 5),
                    sub_group_broadcast(v, 6), sub_group_broadcast(v, 7));
}
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_sparse_attn(const global ushort* q, const global ushort* kv_a, const global ushort* kv_b,
                              const global float* sink, const global int* idx_w, const global int* idx_c,
                              global ushort* o, const int n_heads, const int n_a, const int nw, const int nc,
                              const float scale) {
    const int s = get_group_id(1);
    const int lid = get_local_id(0);
    const int sg = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    const int r8 = lane & 7;
    const int g0 = SA_NG * (sg & 1);
    const int part = sg >> 1;   // key chunk in 1-2, dim slice in 3
    const int wg_h0 = get_group_id(0) * (8 * SA_HG);

    local ushort q_slm[SA_HG][AD / SG][SG][8];   // [head group][16-dim tile][dim][head]: one 16-byte read per A operand
    local ushort p_slm[2][SA_HG][8][SG][8];      // [buffer][head group][chunk][key][head]: bf16 probabilities
    local float m_slm[2][SA_HG][8][8];           // [buffer][head group][chunk][head]: chunk max of the scores
    local float ps_slm[2][SA_HG][8][8];          // [buffer][head group][chunk][head]: chunk sum of the fp32 probabilities

    for (int i = lid; i < 8 * SA_HG * AD; i += 256) {
        const int hh = i >> 9, d = i & (AD - 1);
        const int h = wg_h0 + hh;
        q_slm[hh >> 3][d >> 4][d & 15][hh & 7] = h < n_heads ? q[((size_t)s * n_heads + h) * AD + d] : (ushort)0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int topk = nw + nc;
    const global int* iw = idx_w + (size_t)s * nw;
    const global int* ic = idx_c + (size_t)s * nc;
    float8 acc[SA_NG][4];
    #pragma unroll
    for (int g = 0; g < SA_NG; ++g) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[g][t] = (float8)(0.0f);
    }
    // Softmax state of head (8 * (g0 + g) + r) in lane r of smax[g] / sum_exp[g] (lanes 8..15 mirror lanes 0..7).
    float smax[SA_NG], sum_exp[SA_NG];
    #pragma unroll
    for (int g = 0; g < SA_NG; ++g) { smax[g] = -1e30f; sum_exp[g] = 0.0f; }
    int buf = 0;
    for (int base = 0; base < topk; base += SA_TK) {
        int any0 = 0, any1 = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            any0 |= sa_index(iw, ic, nw, topk, base + c * SG + lane) >= 0;
            any1 |= sa_index(iw, ic, nw, topk, base + 64 + c * SG + lane) >= 0;
        }
        any0 = sub_group_any(any0);
        any1 = sub_group_any(any1);
        if (!any0 && !any1) continue;   // same ids in every sub-group: uniform over the work-group

        // 1. Q.K^T: lane l holds key base + part*16 + l (its 16 dims per tile are one VNNI B column)
        const int idq = sa_index(iw, ic, nw, topk, base + part * SG + lane);
        const global uint* kr = (const global uint*)(idq >= 0 ? sa_row(kv_a, kv_b, n_a, idq) : kv_a);
        float8 sc[SA_NG];
        #pragma unroll
        for (int g = 0; g < SA_NG; ++g) sc[g] = (float8)(0.0f);
        for (int dt = 0; dt < AD / SG; dt += 2) {
            const uint16 kk = idq >= 0 ? vload16(0, kr + dt * 8) : (uint16)(0u);
            #pragma unroll
            for (int g = 0; g < SA_NG; ++g)
                sc[g] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &q_slm[g0 + g][dt][lane][0])), as_int8(kk.lo), sc[g]);
            #pragma unroll
            for (int g = 0; g < SA_NG; ++g)
                sc[g] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &q_slm[g0 + g][dt + 1][lane][0])), as_int8(kk.hi), sc[g]);
        }
        #pragma unroll
        for (int g = 0; g < SA_NG; ++g) {
            sc[g] = idq >= 0 ? sc[g] * scale : (float8)(-INFINITY);
            float mc = -INFINITY;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float m = sub_group_reduce_max(sc[g][r]);
                mc = lane == r ? m : mc;
            }
            if (lane < 8) m_slm[buf][g0 + g][part][lane] = mc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. running max after block 0 and block 1; probabilities of this sub-group's chunk against its block's max
        float nm0[SA_NG], nm1[SA_NG];
        #pragma unroll
        for (int g = 0; g < SA_NG; ++g) {
            const int hg = g0 + g;
            const float bmax0 = fmax(fmax(m_slm[buf][hg][0][r8], m_slm[buf][hg][1][r8]), fmax(m_slm[buf][hg][2][r8], m_slm[buf][hg][3][r8]));
            const float bmax1 = fmax(fmax(m_slm[buf][hg][4][r8], m_slm[buf][hg][5][r8]), fmax(m_slm[buf][hg][6][r8], m_slm[buf][hg][7][r8]));
            nm0[g] = fmax(smax[g], bmax0);
            nm1[g] = fmax(nm0[g], bmax1);
            const float nmb = part < 4 ? nm0[g] : nm1[g];
            float8 p;
            #pragma unroll
            for (int r = 0; r < 8; ++r) p[r] = exp(sc[g][r] - sub_group_broadcast(nmb, r));
            float pc = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float t = sub_group_reduce_add(p[r]);
                pc = lane == r ? t : pc;
            }
            if (lane < 8) ps_slm[buf][hg][part][lane] = pc;
            vstore8((ushort8)(f2bf(p.s0), f2bf(p.s1), f2bf(p.s2), f2bf(p.s3), f2bf(p.s4), f2bf(p.s5), f2bf(p.s6), f2bf(p.s7)),
                    0, &p_slm[buf][hg][part][lane][0]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. P.V over the two 64-key blocks of the tile, in order
        float resc0[SA_NG], resc1[SA_NG];
        #pragma unroll
        for (int g = 0; g < SA_NG; ++g) { resc0[g] = exp(smax[g] - nm0[g]); resc1[g] = exp(nm0[g] - nm1[g]); }
        __attribute__((opencl_unroll_hint(1)))
        for (int blk = 0; blk < 2; ++blk) {
            if (!(blk ? any1 : any0)) continue;
            #pragma unroll
            for (int g = 0; g < SA_NG; ++g) {
                const float8 rv = sa_bcast8(blk ? resc1[g] : resc0[g]);
                #pragma unroll
                for (int t = 0; t < 4; ++t) acc[g][t] *= rv;
            }
            __attribute__((opencl_unroll_hint(1)))
            for (int c = 0; c < 4; ++c) {
                short8 pa[SA_NG];
                #pragma unroll
                for (int g = 0; g < SA_NG; ++g) pa[g] = as_short8(vload8(0, &p_slm[buf][g0 + g][blk * 4 + c][lane][0]));
                const int idc = sa_index(iw, ic, nw, topk, base + blk * 64 + c * SG + lane);
                // An empty index (-1) reads row 0 of kv_a, which always holds a finite cached row; its probability is
                // exactly 0, so it adds nothing, and the loads stay branch-free.
                ushort4 v[SG];   // v[j]: dims part*64 + t*16 + lane (t = 0..3) of key c*16 + j
                #pragma unroll
                for (int j = 0; j < SG; ++j) {
                    const int idj = sub_group_broadcast(idc, j);
                    v[j] = intel_sub_group_block_read_us4(sa_row(kv_a, kv_b, n_a, max(idj, 0)) + part * 64);
                }
                #define SA_PV_B(T) (int8)(                                                                        \
                    as_int((ushort2)(v[0][T], v[1][T])), as_int((ushort2)(v[2][T], v[3][T])),                    \
                    as_int((ushort2)(v[4][T], v[5][T])), as_int((ushort2)(v[6][T], v[7][T])),                    \
                    as_int((ushort2)(v[8][T], v[9][T])), as_int((ushort2)(v[10][T], v[11][T])),                  \
                    as_int((ushort2)(v[12][T], v[13][T])), as_int((ushort2)(v[14][T], v[15][T])))
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int8 bt = SA_PV_B(t);
                    #pragma unroll
                    for (int g = 0; g < SA_NG; ++g) acc[g][t] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[g], bt, acc[g][t]);
                }
                #undef SA_PV_B
            }
        }
        #pragma unroll
        for (int g = 0; g < SA_NG; ++g) {
            const int hg = g0 + g;
            const float ps0 = ((ps_slm[buf][hg][0][r8] + ps_slm[buf][hg][1][r8]) + ps_slm[buf][hg][2][r8]) + ps_slm[buf][hg][3][r8];
            const float ps1 = ((ps_slm[buf][hg][4][r8] + ps_slm[buf][hg][5][r8]) + ps_slm[buf][hg][6][r8]) + ps_slm[buf][hg][7][r8];
            sum_exp[g] = (sum_exp[g] * resc0[g] + ps0) * resc1[g] + ps1;
            smax[g] = nm1[g];
        }
        buf ^= 1;
    }

    // lane r: head h0 + r of each group
    #pragma unroll
    for (int g = 0; g < SA_NG; ++g) {
        const int h0 = wg_h0 + 8 * (g0 + g);
        const float se = lane < 8 && h0 + lane < n_heads ? sum_exp[g] + exp(sink[h0 + lane] - smax[g]) : 1.0f;
        global ushort* ob = o + ((size_t)s * n_heads + h0) * AD + part * 64;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (h0 + r >= n_heads) break;
            const float d = sub_group_broadcast(se, r);
            const ushort4 w = (ushort4)(f2bf(acc[g][0][r] / d), f2bf(acc[g][1][r] / d), f2bf(acc[g][2][r] / d), f2bf(acc[g][3][r] / d));
            intel_sub_group_block_write_us4(ob + (size_t)r * AD, w);
        }
    }
}

// =========================================================================
// DSpark Markov-bias + exact top-64 on GPU (two passes, register bitonic).
// Eliminates full-vocab base_logits + mk_bias D2H (5.2 MB -> 512 B/step).
// Order: value descending, then index ascending; non-finite values -> -INF.
// =========================================================================
inline bool dsv41_tk_better(const float av, const int ai, const float bv, const int bi) {
    return av > bv || (av == bv && ai < bi);
}

inline void dsv41_tk_stage(float v[4], int ix[4], const int k, const int d, const int lane) {
    if (d >= 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float ov = sub_group_shuffle_xor(v[j], d >> 2);
            const int   oi = sub_group_shuffle_xor(ix[j], d >> 2);
            const int p = 4 * lane + j;
            const bool keep_better = ((p & d) == 0) == ((p & k) == 0);
            const bool take = keep_better ? dsv41_tk_better(ov, oi, v[j], ix[j]) : dsv41_tk_better(v[j], ix[j], ov, oi);
            if (take) { v[j] = ov; ix[j] = oi; }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((j & d) == 0) {
                const int q = j | d;
                const bool desc = ((4 * lane + j) & k) == 0;
                const bool swap = desc ? dsv41_tk_better(v[q], ix[q], v[j], ix[j]) : dsv41_tk_better(v[j], ix[j], v[q], ix[q]);
                if (swap) {
                    const float tv = v[j]; v[j] = v[q]; v[q] = tv;
                    const int   ti = ix[j]; ix[j] = ix[q]; ix[q] = ti;
                }
            }
        }
    }
}

inline void dsv41_tk_clean64(float v[4], int ix[4], const int lane) {
    dsv41_tk_stage(v, ix, 64, 32, lane); dsv41_tk_stage(v, ix, 64, 16, lane); dsv41_tk_stage(v, ix, 64, 8, lane);
    dsv41_tk_stage(v, ix, 64, 4, lane);  dsv41_tk_stage(v, ix, 64, 2, lane);  dsv41_tk_stage(v, ix, 64, 1, lane);
}

inline void dsv41_tk_sort64(float v[4], int ix[4], const int lane) {
    dsv41_tk_stage(v, ix, 2, 1, lane);
    dsv41_tk_stage(v, ix, 4, 2, lane);   dsv41_tk_stage(v, ix, 4, 1, lane);
    dsv41_tk_stage(v, ix, 8, 4, lane);   dsv41_tk_stage(v, ix, 8, 2, lane);   dsv41_tk_stage(v, ix, 8, 1, lane);
    dsv41_tk_stage(v, ix, 16, 8, lane);  dsv41_tk_stage(v, ix, 16, 4, lane);  dsv41_tk_stage(v, ix, 16, 2, lane);
    dsv41_tk_stage(v, ix, 16, 1, lane);
    dsv41_tk_stage(v, ix, 32, 16, lane); dsv41_tk_stage(v, ix, 32, 8, lane);  dsv41_tk_stage(v, ix, 32, 4, lane);
    dsv41_tk_stage(v, ix, 32, 2, lane);  dsv41_tk_stage(v, ix, 32, 1, lane);
    dsv41_tk_clean64(v, ix, lane);
}

inline void dsv41_tk_merge64(float av[4], int ai[4], const float bv[4], const int bi[4], const int lane) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float rv = sub_group_shuffle_xor(bv[3 - j], 15);
        const int   ri = sub_group_shuffle_xor(bi[3 - j], 15);
        if (dsv41_tk_better(rv, ri, av[j], ai[j])) { av[j] = rv; ai[j] = ri; }
    }
    dsv41_tk_clean64(av, ai, lane);
}

// Pass 1, fused with the Markov bias GEMV: mk_bias = markov_w2 . mk_emb is computed in registers instead of a
// separate dsv41_bf16_linear (N = V one-sub-group work-groups) plus a [V] fp32 round trip through memory.
// Every bias keeps the dsv41_bf16_linear_r4 summation order (lane l sums 8 products of k = l * 8 + 128 * it in order,
// adds them to acc in it order, then sub_group_reduce_add), so base + bias and the final top-64 are bit-identical to
// dsv41_bf16_linear_r4 followed by an exact top-64 (value descending, then index ascending).
// Each sub-group reduces 128 rows (two 64-row blocks, 4 rows in flight); the 16 sub-group lists of a work-group
// merge in local memory into one list per 2048-row chunk, the layout dsv41_markov_topk64_s2 reads.
// Grid: (ceil(V / 2048), 1, 1), Local: (256, 1, 1). K = markov rank, a multiple of 8.
#define MK_ROWS_SG 128
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dsv41_markov_bias_topk64_s1(
    global const float*  restrict base_row, // [V] fp32 lm_head logits of this draft position
    global const ushort* restrict mk_emb,   // [K] bf16 markov_w1 row of the previous token
    global const ushort* restrict w2,       // [V, K] bf16 markov_w2
    global float*        restrict part_val, // [ceil(V / 2048) * 64]
    global int*          restrict part_idx, // [ceil(V / 2048) * 64]
    const int V,
    const int K
) {
    local float s_v[8][64];
    local int   s_i[8][64];
    const int lane = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_id();
    const int chunk = (int)get_group_id(0);

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    const int r_sg = chunk * 2048 + sg * MK_ROWS_SG;
    for (int b0 = r_sg; b0 < r_sg + MK_ROWS_SG && b0 < V; b0 += 64) {
        float bv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) bv[j] = 0.0f;
        for (int q = 0; q < 16; ++q) {
            const int r0 = b0 + 4 * q;
            float acc[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = 0.0f;
            for (int k = lane * 8; k < K; k += SG * 8) {
                float xf[8];
                bf16x8_to_f(*(const global uint4*)(mk_emb + k), xf);
                uint4 wv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    wv[j] = (r0 + j < V) ? *(const global uint4*)(w2 + (size_t)(r0 + j) * K + k) : (uint4)(0u);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float wf[8];
                    bf16x8_to_f(wv[j], wf);
                    float p = 0.0f;
                    for (int t = 0; t < 8; ++t) p += xf[t] * wf[t];
                    acc[j] += p;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float t = sub_group_reduce_add(acc[j]);
                if (lane == q) bv[j] = t;
            }
        }
        const int i0 = b0 + 4 * lane;
        int bi[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bi[j] = i0 + j;
            bv[j] = (i0 + j < V) ? (base_row[i0 + j] + bv[j]) : -INFINITY;
            if (!isfinite(bv[j])) bv[j] = -INFINITY;
        }
        const float tv = sub_group_broadcast(lv[3], 15);
        const int   ti = sub_group_broadcast(li[3], 15);
        const bool enters = dsv41_tk_better(bv[0], bi[0], tv, ti) || dsv41_tk_better(bv[1], bi[1], tv, ti) ||
                            dsv41_tk_better(bv[2], bi[2], tv, ti) || dsv41_tk_better(bv[3], bi[3], tv, ti);
        if (sub_group_any(enters)) {
            dsv41_tk_sort64(bv, bi, lane);
            dsv41_tk_merge64(lv, li, bv, bi, lane);
        }
    }
    for (int step = 1; step < 16; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { s_v[sg >> 1][4 * lane + j] = lv[j]; s_i[sg >> 1][4 * lane + j] = li[j]; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { bv[j] = s_v[src][4 * lane + j]; bi[j] = s_i[src][4 * lane + j]; }
            dsv41_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sg == 0) {
        const long o = (long)chunk * 64 + 4 * lane;
        vstore4((float4)(lv[0], lv[1], lv[2], lv[3]), 0, part_val + o);
        vstore4((int4)(li[0], li[1], li[2], li[3]), 0, part_idx + o);
    }
}

// Pass 2: merges the chunk top-64 lists into the final sorted top-64. Sub-group sg loads list sg and merges lists
// sg + 32, sg + 64, .. (two lists per sub-group at V = 129280), then a 5-level tree merges the 32 lists in local memory.
// Grid: (1, 1, 1), Local: (512, 1, 1).
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
kernel void dsv41_markov_topk64_s2(global const float* restrict part_val, global const int* restrict part_idx,
                                    global float* restrict out_val, global int* restrict out_idx,
                                    const int n_chunks, const int k_out) {
    local float s_v[16][64];
    local int   s_i[16][64];
    const int lane = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_id();
    float lv[4];
    int   li[4];
    if (sg < n_chunks) {
        const long o = (long)sg * 64 + 4 * lane;
        const float4 x = vload4(0, part_val + o);
        const int4   y = vload4(0, part_idx + o);
        lv[0] = x.s0; lv[1] = x.s1; lv[2] = x.s2; lv[3] = x.s3;
        li[0] = y.s0; li[1] = y.s1; li[2] = y.s2; li[3] = y.s3;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { lv[j] = -INFINITY; li[j] = INT_MAX; }
    }
    for (int c = sg + 32; c < n_chunks; c += 32) {
        const long o = (long)c * 64 + 4 * lane;
        const float4 x = vload4(0, part_val + o);
        const int4   y = vload4(0, part_idx + o);
        const float bv[4] = { x.s0, x.s1, x.s2, x.s3 };
        const int   bi[4] = { y.s0, y.s1, y.s2, y.s3 };
        dsv41_tk_merge64(lv, li, bv, bi, lane);
    }
    for (int step = 1; step < 32; step <<= 1) {
        if ((sg & (2 * step - 1)) == step) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) { s_v[sg >> 1][4 * lane + j] = lv[j]; s_i[sg >> 1][4 * lane + j] = li[j]; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if ((sg & (2 * step - 1)) == 0) {
            const int src = (sg + step) >> 1;
            float bv[4];
            int   bi[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { bv[j] = s_v[src][4 * lane + j]; bi[j] = s_i[src][4 * lane + j]; }
            dsv41_tk_merge64(lv, li, bv, bi, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sg == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = 4 * lane + j;
            if (p < k_out) { out_val[p] = lv[j]; out_idx[p] = (lv[j] > -INFINITY) ? li[j] : 0; }
        }
    }
}

// DSpark draft-block setup on the device (no host staging, no sync): h[t, r, :] = embedding row of the block token
// t (t = 0: the accepted next token, t >= 1: the noise token) for every hc copy r; pm[t, :] = (1, 0, .., 0); and the
// non-causal window index list iw[t, :] = [0 .. n_win - 1, win .. win + B - 1] (nw = n_win + B).
// Grid: (ceil(max(H, nw) / 256), B, 1), Local: (256, 1, 1).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_dspark_block_init(const global ushort* tok_row, const global ushort* noise_row, global ushort* h,
                                    global float* pm, global int* iw, const int H, const int n_win, const int win,
                                    const int nw) {
    const int t = get_global_id(1);
    const int d = get_global_id(0);
    if (d < H) {
        const ushort v = (t == 0) ? tok_row[d] : noise_row[d];
        for (int j = 0; j < HC; ++j) h[((size_t)t * HC + j) * H + d] = v;
    }
    if (d < HC) pm[t * HC + d] = (d == 0) ? 1.0f : 0.0f;
    if (d < nw) iw[(size_t)t * nw + d] = (d < n_win) ? d : win + (d - n_win);
}

// ------------------------------------------------------------------------------------------------------------
// dsv41_bf16_linear with 4 output rows per sub-group (M <= 8 rows per y-group): the activation loads of a K step
// serve 4 weight rows instead of 1. Every output keeps the per-lane order and sub-group reduction of the one-row-per-sub-group
// kernel it replaced (lane l sums 8 products of k = l * 8 + 128 * it in order, adds them in it order), bit for bit. Grid: (ceil(N / 16), ceil(M / 8), 1), Local: (64, 1, 1).
// ------------------------------------------------------------------------------------------------------------
#define LIN_R 4
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
kernel void dsv41_bf16_linear_r4(const global ushort* x, const global ushort* w, global void* y,
                                 const int M, const int N, const int K, const int x_stride, const int out_f32) {
    const int n0 = (get_global_id(0) / SG) * LIN_R;
    if (n0 >= N) return;
    const int lane = get_sub_group_local_id();
    const int m0 = get_global_id(1) * LIN_MT;
    float acc[LIN_R][LIN_MT];
    #pragma unroll
    for (int r = 0; r < LIN_R; ++r)
        #pragma unroll
        for (int i = 0; i < LIN_MT; ++i) acc[r][i] = 0.0f;
    for (int k = lane * 8; k < K; k += SG * 8) {
        uint4 wv[LIN_R];
        #pragma unroll
        for (int r = 0; r < LIN_R; ++r) wv[r] = (n0 + r < N) ? *(const global uint4*)(w + (size_t)(n0 + r) * K + k) : (uint4)(0u);
        #pragma unroll
        for (int i = 0; i < LIN_MT; ++i) {
            if (m0 + i < M) {
                float xf[8];
                bf16x8_to_f(*(const global uint4*)(x + (size_t)(m0 + i) * x_stride + k), xf);
                #pragma unroll
                for (int r = 0; r < LIN_R; ++r) {
                    float wf[8];
                    bf16x8_to_f(wv[r], wf);
                    float p = 0.0f;
                    for (int j = 0; j < 8; ++j) p += xf[j] * wf[j];
                    acc[r][i] += p;
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < LIN_MT; ++i) {
        if (m0 + i >= M) break;
        #pragma unroll
        for (int r = 0; r < LIN_R; ++r) {
            const float t = sub_group_reduce_add(acc[r][i]);
            if (lane == 0 && n0 + r < N) {
                if (out_f32) ((global float*)y)[(size_t)(m0 + i) * N + n0 + r] = t;
                else ((global ushort*)y)[(size_t)(m0 + i) * N + n0 + r] = f2bf(t);
            }
        }
    }
}
