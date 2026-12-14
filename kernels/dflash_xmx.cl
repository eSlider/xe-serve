// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// Opt-in Qwen4 DFlash-2 block projections and compact candidate head (SIMD16, 128 GRF).

inline ushort q4df_f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}
inline float q4df_bf16(ushort b) {
    return as_float(((uint)b) << 16);
}

inline int q4df_better(const float av, const int ai, const float bv, const int bi) {
    return (av > bv) | ((av == bv) & (ai < bi));
}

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

// A 16-channel B operand contains sixteen signed nibbles per lane. Integers
// in [-7,7] are exactly representable in BF16. Apply the FP32 group scale
// AFTER the 128-term dot, not once per nibble.
inline int8 q4df_w4_b(uint lo, uint hi) {
    ushort16 b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint q = (i < 8 ? lo : hi) >> (4 * (i & 7));
        b[i] = (ushort)(as_uint(convert_float((int)((q & 15) ^ 8) - 8)) >> 16);
    }
    return as_int8(b);
}

// 8x16 or 16x16. The second 8-row operand reuses the first tile's B registers.
// Each caller selects either all K groups (head) or one of eight K splits.
inline void q4df_w4_dot(global const ushort* x, global const uint* words, global const float* scales,
                        int M, int K, int nb, int row, int split, int stride, int two,
                        float8* y0, float8* y1) {
    const int ng = K / 128, pitch = K * 2;
    const long base = (long)nb * ng;
    for (int g = split; g < ng; g += stride) {
        const float scale = scales[(base + g)*16 + get_sub_group_local_id()];
        float8 c0 = 0, c1 = 0;
        for (int t = 0; t < 4; ++t) {
            const uint4 w = intel_sub_group_block_read4(words + (base + g)*256 + t*64);
            const int8 b0 = q4df_w4_b(w.s0, w.s1), b1 = q4df_w4_b(w.s2, w.s3);
            const int k0 = 128*g + 32*t;
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, pitch, M, pitch, (int2)(k0,row), a);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0,a)), b0, c0);
            c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(1,a)), b1, c0);
            if (two) {
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, pitch, M, pitch, (int2)(k0,row+8), a);
                c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0,a)), b0, c1);
                c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(1,a)), b1, c1);
            }
        }
        *y0 = fma(c0, (float8)(scale), *y0);
        if (two) *y1 = fma(c1, (float8)(scale), *y1);
    }
}

// Eight subgroups share an output tile and split K. One subgroup per output
// row drains the partials, with contiguous stores across output channels.
#define Q4DF_W4_PROJ(NAME, ROWS) \
__attribute__((intel_reqd_sub_group_size(16))) \
kernel void NAME(global const ushort* x, global const uint* words, global const float* sc, \
                 global ushort* out, int M, int N, int K) { \
    const int nb = get_group_id(0), row = get_group_id(1)*ROWS; \
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(); \
    local float partial[8][ROWS][16]; \
    float8 a = 0, b = 0; \
    q4df_w4_dot(x, words, sc, M, K, nb, row, sg, 8, ROWS == 16, &a, &b); \
    for (int i = 0; i < 8; ++i) { \
        partial[sg][i][lane] = a[i]; \
        if (ROWS == 16) partial[sg][i+8][lane] = b[i]; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int r = sg; r < ROWS && row+r < M; r += 8) { \
        float sum = partial[0][r][lane]; \
        for (int s = 1; s < 8; ++s) sum += partial[s][r][lane]; \
        out[(long)(row+r)*N + nb*16 + lane] = q4df_f32_to_bf16(sum); \
    } \
}
Q4DF_W4_PROJ(q4df_w4_m8, 8)
Q4DF_W4_PROJ(q4df_w4_m16, 16)
#undef Q4DF_W4_PROJ

// Two sets of eight subgroups compute paired gate and up tiles. Keep both
// BF16 rounding points of a materialized gate_up before applying SwiGLU.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_w4_swiglu_m8(global const ushort* x, global const uint* words, global const float* sc,
                              global ushort* out, int M, int I, int K) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int nb = get_group_id(0);
    local float partial[16][8][16];
    float8 a = 0, unused = 0;
    q4df_w4_dot(x, words, sc, M, K, nb + (sg/8)*(I/16), 0, sg%8, 8, 0, &a, &unused);
    for (int r = 0; r < 8; ++r) partial[sg][r][lane] = a[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < M) {
        float gate = partial[0][sg][lane], up = partial[8][sg][lane];
        for (int s = 1; s < 8; ++s) {
            gate += partial[s][sg][lane];
            up += partial[s+8][sg][lane];
        }
        gate = q4df_bf16(q4df_f32_to_bf16(gate));
        up = q4df_bf16(q4df_f32_to_bf16(up));
        out[(long)sg*I+nb*16+lane] = q4df_f32_to_bf16((gate / (1.0f + exp(-gate))) * up);
    }
}

// 16-row fused W4 gate_up + SwiGLU: reuses unpacked W4 nibbles across rows [0..7] and [8..15],
// preserving both exact BF16 rounding points before SiLU*up (bit-identical to two _m8 slices).
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_w4_swiglu_m16(global const ushort* x, global const uint* words, global const float* sc,
                               global ushort* out, int M, int I, int K) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int nb = get_group_id(0), row = get_group_id(1) * 16;
    local float partial[16][16][16];
    float8 a = 0, b = 0;
    q4df_w4_dot(x, words, sc, M, K, nb + (sg/8)*(I/16), row, sg%8, 8, 1, &a, &b);
    for (int r = 0; r < 8; ++r) {
        partial[sg][r][lane] = a[r];
        partial[sg][r + 8][lane] = b[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row + sg < M) {
        float gate = partial[0][sg][lane], up = partial[8][sg][lane];
        for (int s = 1; s < 8; ++s) {
            gate += partial[s][sg][lane];
            up += partial[s + 8][sg][lane];
        }
        gate = q4df_bf16(q4df_f32_to_bf16(gate));
        up = q4df_bf16(q4df_f32_to_bf16(up));
        out[(long)(row + sg)*I + nb*16 + lane] = q4df_f32_to_bf16((gate / (1.0f + exp(-gate))) * up);
    }
}

// Small BF16 conv/selector projections: no layout conversion, each lane loads
// a contiguous 16-element weight segment. Eight subgroups split K to expose
// parallelism even at N=256. Not bit-identical to the old SIMD reduction.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_small_bf16_m8(global const ushort* x, global const ushort* w, global ushort* out,
                               int M, int N, int K) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int col = get_group_id(0)*16 + lane;
    local float partial[8][8][16];
    float8 acc = 0;
    for (int k = sg*32; k < K; k += 8*32) {
        ushort a[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, K*2, M, K*2, (int2)(k,0), a);
        const global ushort* p = w + (long)col*K + k;
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0,a)), as_int8(vload16(0,p)), acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(1,a)), as_int8(vload16(1,p)), acc);
    }
    for (int i = 0; i < 8; ++i) partial[sg][i][lane] = acc[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < M) {
        float sum = partial[0][sg][lane];
        for (int s = 1; s < 8; ++s) sum += partial[s][sg][lane];
        out[(long)sg*N + col] = q4df_f32_to_bf16(sum);
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_small_bf16_m16(global const ushort* x, global const ushort* w, global ushort* out,
                                int M, int N, int K) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int col = get_group_id(0)*16 + lane, row = get_group_id(1) * 16;
    local float partial[8][16][16];
    float8 acc0 = 0, acc1 = 0;
    for (int k = sg*32; k < K; k += 8*32) {
        const global ushort* p = w + (long)col*K + k;
        const int8 w0 = as_int8(vload16(0, p)), w1 = as_int8(vload16(1, p));
        ushort a[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, K*2, M, K*2, (int2)(k, row), a);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, a)), w0, acc0);
        acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(1, a)), w1, acc0);
        intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, K*2, M, K*2, (int2)(k, row + 8), a);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, a)), w0, acc1);
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(1, a)), w1, acc1);
    }
    for (int i = 0; i < 8; ++i) {
        partial[sg][i][lane] = acc0[i];
        partial[sg][i + 8][lane] = acc1[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = sg; r < 16 && row + r < M; r += 8) {
        float sum = partial[0][r][lane];
        for (int s = 1; s < 8; ++s) sum += partial[s][r][lane];
        out[(long)(row + r)*N + col] = q4df_f32_to_bf16(sum);
    }
}

// Replace the compact head's global logits and unused WG argmax with sorted
// lists of 16 candidates per 128 channels. The selector needs all 16, even
// for greedy decoding. Tie-break on compact row BEFORE remapping token ids.
inline void q4df_head_part(float8 logits, local float* tile, int M, int V,
                           global float* vals, global int* ids) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int chunk = get_group_id(0), col = chunk*128 + sg*16 + lane;
    for (int r = 0; r < M; ++r)
        tile[r*128+sg*16+lane] = col < V && isfinite(logits[r]) ? logits[r] : -INFINITY;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg >= M) return;
    float best = -INFINITY;
    int idx = INT_MAX;
    for (int s = 0; s < 8; ++s) {
        float v = tile[sg*128+s*16+lane];
        int id = chunk*128+s*16+lane;
        // Bitonic sort of 16 lanes in descending (value, -row) order.
        #pragma unroll
        for (int size = 2; size <= 16; size *= 2) {
            #pragma unroll
            for (int d = size/2; d; d /= 2) {
                float ov = sub_group_shuffle_xor(v, (uint)d);
                int oi = sub_group_shuffle_xor(id, (uint)d);
                int want_best = ((lane & d) == 0) ^ ((lane & size) != 0);
                if (want_best == q4df_better(ov,oi,v,id)) { v = ov; id = oi; }
            }
        }
        q4df_tk16_merge_rev(&best, &idx, sub_group_shuffle(v,15-lane), sub_group_shuffle(id,15-lane), lane);
    }
    long off = ((long)sg*get_num_groups(0)+chunk)*16 + lane;
    vals[off] = best; ids[off] = idx;
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_head_w4_top16(global const ushort* x, global const uint* w, global const float* sc,
                               global float* vals, global int* ids, int M, int V, int K) {
    int nb = get_group_id(0)*8 + get_sub_group_id();
    float8 a = 0, unused = 0;
    if (nb*16 < V) q4df_w4_dot(x,w,sc,M,K,nb,0,0,1,0,&a,&unused);
    local float tile[8*128];
    q4df_head_part(a,tile,M,V,vals,ids);
}

__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_head_i8_top16(global const char* x, global const float* sx, global const uint* w,
                               global const float* sc, global float* vals, global int* ids,
                               int M, int V, int K) {
    int nb = get_group_id(0)*8 + get_sub_group_id(), col = nb*16 + get_sub_group_local_id();
    int8 acc = 0;
    if (nb*16 < V) {
        for (int k = 0; k < K; k += 64) {
            global const uint* p = w + (long)nb*K*4 + k*4;
            ushort a[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x,K,M,K,(int2)(k/2,0),a);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0,a)),as_int8(intel_sub_group_block_read8(p)),acc);
            acc = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(1,a)),as_int8(intel_sub_group_block_read8(p+128)),acc);
        }
    }
    float8 a = 0;
    if (col < V) for (int r = 0; r < M; ++r) a[r] = (float)acc[r]*sx[r]*sc[col];
    local float tile[8*128];
    q4df_head_part(a,tile,M,V,vals,ids);
}

// Fixed map and LRU replacements take the identical path. Each subgroup
// requantizes one 128-element group from the owning target shard's INT8 row.
__attribute__((intel_reqd_sub_group_size(16)))
kernel void q4df_head_gather_w4(global const uint* w0, global const float* sc0,
                                global const uint* w1, global const float* sc1,
                                global const int* pairs, global uint* dst, global float* ds,
                                global int* ids, int split, int K) {
    int i = get_group_id(0), slot = pairs[2*i], id = pairs[2*i+1];
    int g = get_group_id(1), lane = get_sub_group_local_id();
    int far = id >= split, row = far ? id-split : id;
    global const uint* p = (far ? w1 : w0) + (long)(row/16)*K*4 + (g*32+2*lane)*16 + row%16;
    char8 q = as_char8((uint2)(p[0],p[16]));
    int peak = 0;
    for (int t = 0; t < 8; ++t) peak = max(peak, (int)abs((int)q[t]));
    peak = sub_group_reduce_max(peak);
    uint packed = 0;
    for (int t = 0; t < 8; ++t) {
        int mag = peak ? (14*abs((int)q[t]) + peak)/(2*peak) : 0;
        packed |= ((uint)(q[t] < 0 ? -mag : mag) & 15) << (4*t);
    }
    long group = (long)(slot/16)*(K/128) + g;
    dst[group*256+lane*16+slot%16] = packed;
    if (lane == 0) {
        ds[group*16+slot%16] = (peak/7.0f)*(far ? sc1[row] : sc0[row]);
        if (!g) ids[slot] = id;
    }
}
