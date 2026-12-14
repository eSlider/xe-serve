// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

// DG2/Xe1: no LSC 2-D block reads; the header shims the builtins.
#include "dg2_block_io.h"
#include "dg2_dpas.h"
// =========================================================================
// Qwen4 Batched Multi-Slot Pointer-Table Decode Kernels
// Target: Intel Arc Pro B50/B60 (bmg_g21), B65/B70 (bmg_g31), portable SPIR-V
// Gate: 128 GRF and 0 register spills on both AOT targets (kernels/build_all.sh).
//
// One launch covers every concurrent slot of a decode step (M = 1..32 rows on
// get_group_id(2)). The per-slot state a row touches lives behind compact device
// pointer tables, one 64-bit device pointer per row:
//   k_ptrs / v_ptrs / ks_ptrs / vs_ptrs   KV cache rows  [M] (and INT8 scales)
//   ring_ptrs / pool_ptrs                 indexer raw-K ring / compressed K pool [M]
//   gdn ring_ptrs / state_ptrs            conv1d ring [16, C] / S_state [Hv, 128, 128] [M]
// A lookup is one scalar load at a WG-uniform address, so a table pointer is as
// uniform inside a sub-group as a kernel argument and every sub-group block
// read/write below keeps its sub-group-uniform base. No software prefetch.
//
// Each kernel is the math of the per-slot kernel it replaces, with the row index
// m taken from group id 2 instead of group id 1 (or z) and the per-slot pointer
// fetched from the table: a row computes exactly what it computed alone, so
// greedy decode is unchanged (M-invariant, ndiff = 0).
// =========================================================================

inline float ms_bf16_to_f32(ushort b) {
    return as_float(((uint)b) << 16);
}

inline ushort ms_f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16);
}

inline float ms_dot8(float8 a, float8 b) {
    float8 p = a * b;
    return ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
}

inline float8 ms_bf16_to_f32_8(ushort8 b) {
    return (float8)(
        ms_bf16_to_f32(b.s0), ms_bf16_to_f32(b.s1), ms_bf16_to_f32(b.s2), ms_bf16_to_f32(b.s3),
        ms_bf16_to_f32(b.s4), ms_bf16_to_f32(b.s5), ms_bf16_to_f32(b.s6), ms_bf16_to_f32(b.s7)
    );
}

// Slot of table row m. The host packs this step's ordered slot list, 8 bits per row,
// into four scalar arguments, so a recorded graph carries its own slot list.
inline int ms_slot_of_row(int m, ulong sid0, ulong sid1, ulong sid2, ulong sid3) {
    const int bank = m >> 3;
    const ulong v = (bank == 0) ? sid0 : ((bank == 1) ? sid1 : ((bank == 2) ? sid2 : sid3));
    return (int)((v >> ((m & 7) << 3)) & 0xFFu);
}

// Maximum rows (slots) of one decode step a table holds, and columns per slot registry.
#define MS_ROWS 32
#define MS_COLS 10

// -------------------------------------------------------------------------
// 0. Per-step pointer tables. The slot registry reg [10][L][S] holds, per state
//    layer and slot id, the device pointers {k_cache, v_cache, k_scale, v_scale,
//    idx_raw_k_ring, idx_k_pool, conv_ring, S_state, raw_qkv_save, ab_save};
//    the host writes it once per slot-pool generation. This launch gathers this
//    step's M rows into tbl [10][L][MS_ROWS]; rows >= M stay zero and are never read.
//    Grid: (ceil(10 * L * MS_ROWS / 256), 1, 1), Local: (256, 1, 1)
// -------------------------------------------------------------------------
kernel void qwen4_ms_build_tables(
    global const ulong* restrict reg,   // [10][L][S]
    global ulong*       restrict tbl,   // [10][L][MS_ROWS]
    const int M,
    const int L,
    const int S,
    const ulong sid0,
    const ulong sid1,
    const ulong sid2,
    const ulong sid3
) {
    const int i = (int)get_global_id(0);
    if (i >= MS_COLS * L * MS_ROWS) return;
    const int m   = i & (MS_ROWS - 1);
    const int lay = (i >> 5) % L;
    const int col = (i >> 5) / L;
    const int sid = ms_slot_of_row(m, sid0, sid1, sid2, sid3);
    tbl[i] = (m < M && sid < S) ? reg[((size_t)col * (size_t)L + (size_t)lay) * (size_t)S + (size_t)sid] : 0UL;
}

// -------------------------------------------------------------------------
// 0b. Per-step pointer tables built from device int4 commit metadata
//     (meta[m].x = slot_id), so a single recorded commit_verify_batch graph
//     per n_slots replays with zero graph misses across arbitrary slot sets.
//     Grid: (ceil(10 * L * MS_ROWS / 256), 1, 1), Local: (256, 1, 1)
// -------------------------------------------------------------------------
kernel void qwen4_ms_build_tables_meta(
    global const ulong* restrict reg,   // [10][L][S]
    global ulong*       restrict tbl,   // [10][L][MS_ROWS]
    global const int4*  restrict meta,  // [M] {slot_id, pos0, n_commit, verify_row}
    const int M,
    const int L,
    const int S
) {
    const int i = (int)get_global_id(0);
    if (i >= MS_COLS * L * MS_ROWS) return;
    const int m   = i & (MS_ROWS - 1);
    const int lay = (i >> 5) % L;
    const int col = (i >> 5) / L;
    const int sid = (m < M) ? meta[m].x : S;
    tbl[i] = (m < M && sid >= 0 && sid < S) ? reg[((size_t)col * (size_t)L + (size_t)lay) * (size_t)S + (size_t)sid] : 0UL;
}

// -------------------------------------------------------------------------
// 1. Batched GDN Decode Core (M = 1..32 slots): conv1d + SiLU + ring commit +
//    L2-norm(q,k) + decay/beta + FP32 delta recurrence + S commit.
//    Replaces qwen3_gdn_conv_silu_bf16 + qwen3_gdn_step_f32 run once per slot.
//    Same phases, sums and token order as qwen4_gdn_decode_core_m1 (1b, 2+3),
//    which is bit-exact with that pair; a and b come from the batched in_proj_ab
//    row, and o is written BF16 exactly as qwen3_gdn_step_f32 writes it.
//    Grid: (Hv, 1, M), Local: (512, 1, 1) [32 subgroups x 16 lanes; 4 S-rows/SG]
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_gdn_decode_core_m1(
    global const ushort* restrict qkvz,       // [M, in_stride] BF16 in_proj_qkvz rows (q | k | v | z)
    global const ushort* restrict ab_in,      // [M, ab_stride] BF16 (a[0..Hv-1], b[Hv..2*Hv-1])
    global const float*  restrict A_log,      // [Hv] FP32
    global const float*  restrict dt_bias,    // [Hv] FP32
    global const ushort* restrict conv_w,     // [C, 4] BF16 (oldest..newest)
    global const ulong*  restrict ring_ptrs,  // [M] -> conv_ring [16, C] BF16
    global const ulong*  restrict state_ptrs, // [M] -> S_state [Hv, 128, 128] FP32
    global const int*    restrict positions,  // [M]
    global ushort*       restrict o_out,      // [M, Hv*128] BF16
    const int Hk,
    const int Hv,
    const int in_stride,
    const int ab_stride,
    const int commit_state
) {
    const int hv   = (int)get_group_id(0);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;   // 0..15

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float q_slm[128];
    local float k_slm[128];
    local float v_slm[128];

    global const ushort* raw_qkvz = qkvz + (long)m * in_stride;
    global const ushort* ab_row   = ab_in + (long)m * ab_stride;
    global ushort* conv_ring = (global ushort*)(ulong)ring_ptrs[m];
    global float* S_state   = (global float*)(ulong)state_ptrs[m];

    // Four 512B S rows in flight before any ALU.
    global uint* sp0 = (global uint*)(S_state + ((long)hv * 128 + v0 + 0) * 128);
    global uint* sp1 = (global uint*)(S_state + ((long)hv * 128 + v0 + 1) * 128);
    global uint* sp2 = (global uint*)(S_state + ((long)hv * 128 + v0 + 2) * 128);
    global uint* sp3 = (global uint*)(S_state + ((long)hv * 128 + v0 + 3) * 128);
    float8 s0 = as_float8(intel_sub_group_block_read8(sp0));
    float8 s1 = as_float8(intel_sub_group_block_read8(sp1));
    float8 s2 = as_float8(intel_sub_group_block_read8(sp2));
    float8 s3 = as_float8(intel_sub_group_block_read8(sp3));
    const float a_log_v = A_log[hv];
    const float dt_b    = dt_bias[hv];
    const float a_val   = ms_bf16_to_f32(ab_row[hv]);
    const float b_val   = ms_bf16_to_f32(ab_row[Hv + hv]);

    // Phase 1b: conv1d + SiLU. Each SG owns 16 contiguous channels, so one block_read_us
    // is the whole message. Ring / raw reads are issued before the SiLU.
    if (lid < 384) {
        const int pos0 = positions[m];
        const int grp  = lid >> 7;   // 0=q, 1=k, 2=v
        const int d    = lid & 127;
        const int c    = (grp == 0) ? (hk * 128 + d)
                       : (grp == 1) ? (q_dim + hk * 128 + d)
                                    : (2 * q_dim + hv * 128 + d);
        const int cbase = c - lane;
        ushort4 w4 = ((global const ushort4*)conv_w)[c];
        ushort r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        ushort r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        ushort r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
        ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + cbase);
        float w0 = ms_bf16_to_f32(w4.x);
        float w1 = ms_bf16_to_f32(w4.y);
        float w2 = ms_bf16_to_f32(w4.z);
        float w3 = ms_bf16_to_f32(w4.w);
        float p3 = (pos0 >= 3) ? ms_bf16_to_f32(r3) : 0.0f;
        float p2 = (pos0 >= 2) ? ms_bf16_to_f32(r2) : 0.0f;
        float p1 = (pos0 >= 1) ? ms_bf16_to_f32(r1) : 0.0f;
        float cur = ms_bf16_to_f32(cur_b);

        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = acc / (1.0f + exp(-acc));
        float yb_f = ms_bf16_to_f32(ms_f32_to_bf16(y));
        if (grp == 0)      q_slm[d] = yb_f;
        else if (grp == 1) k_slm[d] = yb_f;
        else               v_slm[d] = yb_f;

        if (commit_state && (grp == 2 || (hv % gqa) == 0)) {
            intel_sub_group_block_write_us(conv_ring + (long)(pos0 & 15) * c_qkv + cbase, cur_b);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2+3: every SG repeats the q/k L2 and the decay/beta (same add order as
    // qwen3_gdn_step_f32) and keeps them in registers. Four row-dots are issued
    // before the four reductions.
    {
        const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
        float8 qv = (float8)(
            q_slm[0 * 16 + lane], q_slm[1 * 16 + lane], q_slm[2 * 16 + lane], q_slm[3 * 16 + lane],
            q_slm[4 * 16 + lane], q_slm[5 * 16 + lane], q_slm[6 * 16 + lane], q_slm[7 * 16 + lane]
        );
        float q_sq = sub_group_reduce_add(ms_dot8(qv, qv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        float k_sq = sub_group_reduce_add(ms_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float a_exp = exp(a_log_v);
        float x_a   = a_val + dt_b;
        float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec = exp(-a_exp * sp);
        float bet = 1.0f / (1.0f + exp(-b_val));

        float vv0 = v_slm[v0 + 0];
        float vv1 = v_slm[v0 + 1];
        float vv2 = v_slm[v0 + 2];
        float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float d0 = ms_dot8(s0, kv);
        float d1 = ms_dot8(s1, kv);
        float d2 = ms_dot8(s2, kv);
        float d3 = ms_dot8(s3, kv);
        float m0 = sub_group_reduce_add(d0);
        float m1 = sub_group_reduce_add(d1);
        float m2 = sub_group_reduce_add(d2);
        float m3 = sub_group_reduce_add(d3);
        float del0 = (vv0 - m0) * bet;
        float del1 = (vv1 - m1) * bet;
        float del2 = (vv2 - m2) * bet;
        float del3 = (vv3 - m3) * bet;
        s0 = fma((float8)(del0), kv, s0);
        s1 = fma((float8)(del1), kv, s1);
        s2 = fma((float8)(del2), kv, s2);
        s3 = fma((float8)(del3), kv, s3);

        float e0 = ms_dot8(s0, qv);
        float e1 = ms_dot8(s1, qv);
        float e2 = ms_dot8(s2, qv);
        float e3 = ms_dot8(s3, qv);
        float o0 = sub_group_reduce_add(e0);
        float o1 = sub_group_reduce_add(e1);
        float o2 = sub_group_reduce_add(e2);
        float o3 = sub_group_reduce_add(e3);

        if (lane == 0) {
            global ushort* orow = o_out + (long)m * (Hv * 128) + hv * 128 + v0;
            orow[0] = ms_f32_to_bf16(o0);
            orow[1] = ms_f32_to_bf16(o1);
            orow[2] = ms_f32_to_bf16(o2);
            orow[3] = ms_f32_to_bf16(o3);
        }
        if (commit_state) {
            intel_sub_group_block_write8(sp0, as_uint8(s0));
            intel_sub_group_block_write8(sp1, as_uint8(s1));
            intel_sub_group_block_write8(sp2, as_uint8(s2));
            intel_sub_group_block_write8(sp3, as_uint8(s3));
        }
    }
}

// -------------------------------------------------------------------------
// 1b. Batched GDN Decode Core with BF16-stored / FP32-accumulated S_state
//     (XE_GDN_SSTATE=bf16, VER-014; 2.0x less state traffic: 4.03 -> 2.01 GB/step at C=32).
//     Grid: (Hv, 1, M), Local: (512, 1, 1) [32 subgroups x 16 lanes; 4 S-rows/SG]
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_gdn_decode_core_m1_bf16s(
    global const ushort* restrict qkvz,       // [M, in_stride] BF16 in_proj_qkvz rows (q | k | v | z)
    global const ushort* restrict ab_in,      // [M, ab_stride] BF16 (a[0..Hv-1], b[Hv..2*Hv-1])
    global const float*  restrict A_log,      // [Hv] FP32
    global const float*  restrict dt_bias,    // [Hv] FP32
    global const ushort* restrict conv_w,     // [C, 4] BF16 (oldest..newest)
    global const ulong*  restrict ring_ptrs,  // [M] -> conv_ring [16, C] BF16
    global const ulong*  restrict state_ptrs, // [M] -> S_state [Hv, 128, 128] BF16
    global const int*    restrict positions,  // [M]
    global ushort*       restrict o_out,      // [M, Hv*128] BF16
    const int Hk,
    const int Hv,
    const int in_stride,
    const int ab_stride,
    const int commit_state
) {
    const int hv   = (int)get_group_id(0);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..31
    const int lane = lid & 15;   // 0..15

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float q_slm[128];
    local float k_slm[128];
    local float v_slm[128];

    global const ushort* raw_qkvz = qkvz + (long)m * in_stride;
    global const ushort* ab_row   = ab_in + (long)m * ab_stride;
    global ushort* conv_ring = (global ushort*)(ulong)ring_ptrs[m];
    global ushort* S_state   = (global ushort*)(ulong)state_ptrs[m];

    // Four 256B BF16 S rows in flight before any ALU (half the traffic & live GRFs across conv1d!).
    global ushort* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
    global ushort* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
    global ushort* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
    global ushort* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
    ushort8 su0 = intel_sub_group_block_read_us8(sp0);
    ushort8 su1 = intel_sub_group_block_read_us8(sp1);
    ushort8 su2 = intel_sub_group_block_read_us8(sp2);
    ushort8 su3 = intel_sub_group_block_read_us8(sp3);
    const float a_log_v = A_log[hv];
    const float dt_b    = dt_bias[hv];
    const float a_val   = ms_bf16_to_f32(ab_row[hv]);
    const float b_val   = ms_bf16_to_f32(ab_row[Hv + hv]);

    // Phase 1b: conv1d + SiLU.
    if (lid < 384) {
        const int pos0 = positions[m];
        const int grp  = lid >> 7;   // 0=q, 1=k, 2=v
        const int d    = lid & 127;
        const int c    = (grp == 0) ? (hk * 128 + d)
                       : (grp == 1) ? (q_dim + hk * 128 + d)
                                    : (2 * q_dim + hv * 128 + d);
        const int cbase = c - lane;
        ushort4 w4 = ((global const ushort4*)conv_w)[c];
        ushort r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        ushort r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        ushort r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
        ushort cur_b = intel_sub_group_block_read_us(raw_qkvz + cbase);
        float w0 = ms_bf16_to_f32(w4.x);
        float w1 = ms_bf16_to_f32(w4.y);
        float w2 = ms_bf16_to_f32(w4.z);
        float w3 = ms_bf16_to_f32(w4.w);
        float p3 = (pos0 >= 3) ? ms_bf16_to_f32(r3) : 0.0f;
        float p2 = (pos0 >= 2) ? ms_bf16_to_f32(r2) : 0.0f;
        float p1 = (pos0 >= 1) ? ms_bf16_to_f32(r1) : 0.0f;
        float cur = ms_bf16_to_f32(cur_b);

        float acc = w0 * p3;
        acc = fma(w1, p2, acc);
        acc = fma(w2, p1, acc);
        acc = fma(w3, cur, acc);
        float y = acc / (1.0f + exp(-acc));
        float yb_f = ms_bf16_to_f32(ms_f32_to_bf16(y));
        if (grp == 0)      q_slm[d] = yb_f;
        else if (grp == 1) k_slm[d] = yb_f;
        else               v_slm[d] = yb_f;

        if (commit_state && (grp == 2 || (hv % gqa) == 0)) {
            intel_sub_group_block_write_us(conv_ring + (long)(pos0 & 15) * c_qkv + cbase, cur_b);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2+3: FP32 recurrence with BF16 load/store boundaries.
    {
        float8 s0 = ms_bf16_to_f32_8(su0);
        float8 s1 = ms_bf16_to_f32_8(su1);
        float8 s2 = ms_bf16_to_f32_8(su2);
        float8 s3 = ms_bf16_to_f32_8(su3);

        const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
        float8 qv = (float8)(
            q_slm[0 * 16 + lane], q_slm[1 * 16 + lane], q_slm[2 * 16 + lane], q_slm[3 * 16 + lane],
            q_slm[4 * 16 + lane], q_slm[5 * 16 + lane], q_slm[6 * 16 + lane], q_slm[7 * 16 + lane]
        );
        float q_sq = sub_group_reduce_add(ms_dot8(qv, qv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        float k_sq = sub_group_reduce_add(ms_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float a_exp = exp(a_log_v);
        float x_a   = a_val + dt_b;
        float sp    = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec = exp(-a_exp * sp);
        float bet = 1.0f / (1.0f + exp(-b_val));

        float vv0 = v_slm[v0 + 0];
        float vv1 = v_slm[v0 + 1];
        float vv2 = v_slm[v0 + 2];
        float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float d0 = ms_dot8(s0, kv);
        float d1 = ms_dot8(s1, kv);
        float d2 = ms_dot8(s2, kv);
        float d3 = ms_dot8(s3, kv);
        float m0 = sub_group_reduce_add(d0);
        float m1 = sub_group_reduce_add(d1);
        float m2 = sub_group_reduce_add(d2);
        float m3 = sub_group_reduce_add(d3);
        float del0 = (vv0 - m0) * bet;
        float del1 = (vv1 - m1) * bet;
        float del2 = (vv2 - m2) * bet;
        float del3 = (vv3 - m3) * bet;
        s0 = fma((float8)(del0), kv, s0);
        s1 = fma((float8)(del1), kv, s1);
        s2 = fma((float8)(del2), kv, s2);
        s3 = fma((float8)(del3), kv, s3);

        float e0 = ms_dot8(s0, qv);
        float e1 = ms_dot8(s1, qv);
        float e2 = ms_dot8(s2, qv);
        float e3 = ms_dot8(s3, qv);
        float o0 = sub_group_reduce_add(e0);
        float o1 = sub_group_reduce_add(e1);
        float o2 = sub_group_reduce_add(e2);
        float o3 = sub_group_reduce_add(e3);

        if (lane == 0) {
            global ushort* orow = o_out + (long)m * (Hv * 128) + hv * 128 + v0;
            orow[0] = ms_f32_to_bf16(o0);
            orow[1] = ms_f32_to_bf16(o1);
            orow[2] = ms_f32_to_bf16(o2);
            orow[3] = ms_f32_to_bf16(o3);
        }
        if (commit_state) {
            intel_sub_group_block_write_us8(sp0, intel_convert_bfloat168_as_ushort8(s0));
            intel_sub_group_block_write_us8(sp1, intel_convert_bfloat168_as_ushort8(s1));
            intel_sub_group_block_write_us8(sp2, intel_convert_bfloat168_as_ushort8(s2));
            intel_sub_group_block_write_us8(sp3, intel_convert_bfloat168_as_ushort8(s3));
        }
    }
}

// -------------------------------------------------------------------------
// 2. Batched GQA BF16 Attention Stage 1, D=256 (no sliding window, no ring cap).
//    attn_gqa_bf16_d256_pf with m on group id 2 and K/V behind the row tables.
//    Compile-time N_VEC keeps qv/ov in GRFs; a register ring holds the K and V
//    rows of the next MS_ATTN_DEPTH tokens. Same per-token arithmetic in the
//    same token order as attn_gqa_bf16_d256, so each row is bit-identical to the
//    per-slot launch. Rows shorter than 128 tokens run 1 split, longer ones
//    min(row_splits, num_splits) equal chunks; idle splits publish an empty
//    (max, l) pair for stage 2.
//    Grid: (num_splits, Hkv, M), Local: (gqa * 16, 1, 1) [one query head per SG]
// -------------------------------------------------------------------------
#define MS_ATTN_DEPTH 4
#define MS_ATTN_NVEC  2
#define MS_ATTN_LOAD(KB, VB, TT) {                                                                      \
    const long off_ = ((long)(TT) * Hkv + hkv) * D;                                                     \
    global const uint4* kp_ = (global const uint4*)(k_cache + off_);                                    \
    global const uint4* vp_ = (global const uint4*)(v_cache + off_);                                    \
    _Pragma("unroll") for (int v = 0; v < MS_ATTN_NVEC; ++v) {                                          \
        KB[v] = kp_[v * 16 + lane];                                                                     \
        VB[v] = vp_[v * 16 + lane];                                                                     \
    }                                                                                                   \
}
#define MS_ATTN_STEP(KB, VB) {                                                                          \
    float dot = 0.0f;                                                                                   \
    _Pragma("unroll") for (int v = 0; v < MS_ATTN_NVEC; ++v) {                                          \
        uint4 kp = KB[v];                                                                               \
        dot = fma(qv[v].s0, as_float((kp.x & 0xFFFFu) << 16), dot);                                     \
        dot = fma(qv[v].s1, as_float(kp.x & 0xFFFF0000u),      dot);                                    \
        dot = fma(qv[v].s2, as_float((kp.y & 0xFFFFu) << 16), dot);                                     \
        dot = fma(qv[v].s3, as_float(kp.y & 0xFFFF0000u),      dot);                                    \
        dot = fma(qv[v].s4, as_float((kp.z & 0xFFFFu) << 16), dot);                                     \
        dot = fma(qv[v].s5, as_float(kp.z & 0xFFFF0000u),      dot);                                    \
        dot = fma(qv[v].s6, as_float((kp.w & 0xFFFFu) << 16), dot);                                     \
        dot = fma(qv[v].s7, as_float(kp.w & 0xFFFF0000u),      dot);                                    \
    }                                                                                                   \
    float sc = sub_group_reduce_add(dot);                                                               \
    float new_m = fmax(m_max, sc);                                                                      \
    float alpha = native_exp2((m_max - new_m) * LOG2E);                                                 \
    float beta  = native_exp2((sc - new_m) * LOG2E);                                                    \
    _Pragma("unroll") for (int v = 0; v < MS_ATTN_NVEC; ++v) {                                          \
        uint4 vp = VB[v];                                                                               \
        float8 vf = (float8)(                                                                           \
            as_float((vp.x & 0xFFFFu) << 16), as_float(vp.x & 0xFFFF0000u),                             \
            as_float((vp.y & 0xFFFFu) << 16), as_float(vp.y & 0xFFFF0000u),                             \
            as_float((vp.z & 0xFFFFu) << 16), as_float(vp.z & 0xFFFF0000u),                             \
            as_float((vp.w & 0xFFFFu) << 16), as_float(vp.w & 0xFFFF0000u)                              \
        );                                                                                              \
        ov[v] = fma(ov[v], (float8)(alpha), vf * beta);                                                 \
    }                                                                                                   \
    l_sum = fma(l_sum, alpha, beta);                                                                    \
    m_max = new_m;                                                                                      \
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_attn_gqa_bf16_d256_s1(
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
    const int hkv  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;

    global const ushort* k_cache = (global const ushort*)(ulong)k_ptrs[m];
    global const ushort* v_cache = (global const ushort*)(ulong)v_ptrs[m];

    const int pos = positions[m];
    int row_splits = (pos < 128) ? 1 : ((pos < 2048) ? 8 : ((pos < 8192) ? 16 :
                     ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    const int t_end = pos + 1;
    const int chunk = (t_end + row_splits - 1) / row_splits;
    const int s0 = sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > t_end) s1 = t_end;

    float8 qv[MS_ATTN_NVEC];
    float8 ov[MS_ATTN_NVEC];
    global const uint4* qptr = (global const uint4*)(q_in + ((long)m * Hq + hq) * D);
    #pragma unroll
    for (int v = 0; v < MS_ATTN_NVEC; ++v) {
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
    uint4 kb[MS_ATTN_DEPTH][MS_ATTN_NVEC];
    uint4 vb[MS_ATTN_DEPTH][MS_ATTN_NVEC];
    #pragma unroll
    for (int r = 0; r < MS_ATTN_DEPTH; ++r) {
        if (s0 + r < s1) MS_ATTN_LOAD(kb[r], vb[r], s0 + r);
    }
    for (int t = s0; t < s1; t += MS_ATTN_DEPTH) {
        #pragma unroll
        for (int r = 0; r < MS_ATTN_DEPTH; ++r) {
            if (t + r < s1) MS_ATTN_STEP(kb[r], vb[r]);
            if (t + r + MS_ATTN_DEPTH < s1) MS_ATTN_LOAD(kb[r], vb[r], t + r + MS_ATTN_DEPTH);
        }
    }

    if (num_splits == 1) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        #pragma unroll
        for (int v = 0; v < MS_ATTN_NVEC; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 pk;
            pk.x = (uint)ms_f32_to_bf16(r.s0) | ((uint)ms_f32_to_bf16(r.s1) << 16);
            pk.y = (uint)ms_f32_to_bf16(r.s2) | ((uint)ms_f32_to_bf16(r.s3) << 16);
            pk.z = (uint)ms_f32_to_bf16(r.s4) | ((uint)ms_f32_to_bf16(r.s5) << 16);
            pk.w = (uint)ms_f32_to_bf16(r.s6) | ((uint)ms_f32_to_bf16(r.s7) << 16);
            dst[v * 16 + lane] = pk;
        }
    } else {
        const long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        #pragma unroll
        for (int v = 0; v < MS_ATTN_NVEC; ++v) {
            const long off = base_o + (v * 16 + lane) * 8;
            vstore8(ov[v], 0, mid_o + off);
        }
        if (lane == 0) {
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}
#undef MS_ATTN_STEP
#undef MS_ATTN_LOAD
#undef MS_ATTN_NVEC
#undef MS_ATTN_DEPTH

// -------------------------------------------------------------------------
// 3. Batched GQA INT8-KV Attention Stage 1, D=256 (no sliding window, no ring cap).
//    qwen4_attn_gqa_i8_d256 with m on group id 2 and K/V/scales behind the row tables.
//    K, V and both scales are issued together so the V fetch overlaps dot/reduce/exp2.
//    Grid: (num_splits, Hkv, M), Local: (gqa * 16, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_attn_gqa_i8_d256_s1(
    global const ushort* restrict q_in,      // [M, Hq, D] BF16
    global const ulong*  restrict k_ptrs,    // [M] -> K cache [max_seq, Hkv, D] INT8
    global const ulong*  restrict v_ptrs,    // [M] -> V cache [max_seq, Hkv, D] INT8
    global const ulong*  restrict ks_ptrs,   // [M] -> K scale [max_seq, Hkv] FP32
    global const ulong*  restrict vs_ptrs,   // [M] -> V scale [max_seq, Hkv] FP32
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
    const int hkv  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int G    = Hq / Hkv;
    const int hq   = hkv * G + sg;

    global const char*  k_cache = (global const char*)(ulong)k_ptrs[m];
    global const char*  v_cache = (global const char*)(ulong)v_ptrs[m];
    global const float* k_scale = (global const float*)(ulong)ks_ptrs[m];
    global const float* v_scale = (global const float*)(ulong)vs_ptrs[m];

    const int pos = positions[m];
    int row_splits = (pos < 16) ? 1 : ((pos < 128) ? 4 : ((pos < 2048) ? 16 :
                     ((pos < 8192) ? 16 : ((pos < 32768) ? 32 : ((pos < 65536) ? 64 : 128)))));
    if (row_splits > num_splits) row_splits = num_splits;
    if (sp >= row_splits) {
        if (num_splits > 1 && lane == 0) {
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = -1e30f;
            mid_ml[base_ml + 1] = 0.0f;
        }
        return;
    }
    const int t_end = pos + 1;
    const int chunk = (t_end + row_splits - 1) / row_splits;
    const int s0 = sp * chunk;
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
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int t = s0; t < s1; ++t) {
        const long kv_off = ((long)t * Hkv + hkv) * D;
        global const char8* kptr = (global const char8*)(k_cache + kv_off);
        global const char8* vptr = (global const char8*)(v_cache + kv_off);
        const char8 k0_c = kptr[lane];
        const char8 k1_c = kptr[16 + lane];
        const char8 v0_c = vptr[lane];
        const char8 v1_c = vptr[16 + lane];
        float ks = k_scale[(long)t * Hkv + hkv];
        float vs = v_scale[(long)t * Hkv + hkv];
        const float8 kf0 = convert_float8(k0_c);
        const float8 kf1 = convert_float8(k1_c);
        float dot = 0.0f;
        dot = fma(qv[0].s0, kf0.s0, dot); dot = fma(qv[0].s1, kf0.s1, dot);
        dot = fma(qv[0].s2, kf0.s2, dot); dot = fma(qv[0].s3, kf0.s3, dot);
        dot = fma(qv[0].s4, kf0.s4, dot); dot = fma(qv[0].s5, kf0.s5, dot);
        dot = fma(qv[0].s6, kf0.s6, dot); dot = fma(qv[0].s7, kf0.s7, dot);
        dot = fma(qv[1].s0, kf1.s0, dot); dot = fma(qv[1].s1, kf1.s1, dot);
        dot = fma(qv[1].s2, kf1.s2, dot); dot = fma(qv[1].s3, kf1.s3, dot);
        dot = fma(qv[1].s4, kf1.s4, dot); dot = fma(qv[1].s5, kf1.s5, dot);
        dot = fma(qv[1].s6, kf1.s6, dot); dot = fma(qv[1].s7, kf1.s7, dot);
        float sc = sub_group_reduce_add(dot) * ks;
        float new_m = fmax(m_max, sc);
        float alpha = native_exp2((m_max - new_m) * LOG2E);
        float beta  = native_exp2((sc - new_m) * LOG2E);

        float pv = beta * vs;
        ov[0] = fma(convert_float8(v0_c), (float8)(pv), ov[0] * alpha);
        ov[1] = fma(convert_float8(v1_c), (float8)(pv), ov[1] * alpha);
        l_sum = fma(l_sum, alpha, beta);
        m_max = new_m;
    }

    if (num_splits == 1) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        global uint4* dst = (global uint4*)(out_direct + ((long)m * Hq + hq) * D);
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            float8 r = ov[v] * inv_l;
            uint4 pk;
            pk.x = (uint)ms_f32_to_bf16(r.s0) | ((uint)ms_f32_to_bf16(r.s1) << 16);
            pk.y = (uint)ms_f32_to_bf16(r.s2) | ((uint)ms_f32_to_bf16(r.s3) << 16);
            pk.z = (uint)ms_f32_to_bf16(r.s4) | ((uint)ms_f32_to_bf16(r.s5) << 16);
            pk.w = (uint)ms_f32_to_bf16(r.s6) | ((uint)ms_f32_to_bf16(r.s7) << 16);
            dst[v * 16 + lane] = pk;
        }
    } else {
        const long base_o = (((long)m * Hq + hq) * num_splits + sp) * D;
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const long off = base_o + (v * 16 + lane) * 8;
            vstore8(ov[v], 0, mid_o + off);
        }
        if (lane == 0) {
            const long base_ml = (((long)m * Hq + hq) * num_splits + sp) * 2;
            mid_ml[base_ml]     = m_max;
            mid_ml[base_ml + 1] = l_sum;
        }
    }
}

// -------------------------------------------------------------------------
// 4. Batched Attention Split-KV Stage 2 Reduce (only launched when num_splits > 1).
//    attn_gqa_bf16_stage2 is already row-indexed: one WG per (query head, row).
//    Grid: (Hq, M, 1), Local: (256, 1, 1)
// -------------------------------------------------------------------------
kernel void qwen4_ms_attn_stage2(
    global const float* restrict mid_o,
    global const float* restrict mid_ml,
    global ushort* restrict out,
    const int Hq,
    const int D,
    const int num_splits
) {
    const int hq = (int)get_group_id(0);
    const int m  = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int d_iters = D >> 8;

    const long ml_base = ((long)m * Hq + hq) * num_splits * 2;
    float global_m = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float l = mid_ml[ml_base + s * 2 + 1];
        if (l > 0.0f) global_m = fmax(global_m, mid_ml[ml_base + s * 2]);
    }
    float total_l = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    const long o_base = ((long)m * Hq + hq) * num_splits * D;
    for (int s = 0; s < num_splits; ++s) {
        float l = mid_ml[ml_base + s * 2 + 1];
        if (l > 0.0f) {
            float w = exp(mid_ml[ml_base + s * 2] - global_m);
            total_l = fma(l, w, total_l);
            const long off = o_base + (long)s * D;
            acc0 = fma(mid_o[off + lid], w, acc0);
            if (d_iters > 1) acc1 = fma(mid_o[off + lid + 256], w, acc1);
        }
    }
    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    global ushort* dst = out + ((long)m * Hq + hq) * D;
    dst[lid] = ms_f32_to_bf16(acc0 * inv_l);
    if (d_iters > 1) dst[lid + 256] = ms_f32_to_bf16(acc1 * inv_l);
}

// -------------------------------------------------------------------------
// 5. Batched FullAttn QKV+Gate split + (1+w) QK-RMSNorm + Partial NeoX RoPE
//    (rotary_dim=64, D=256) + BF16 KV Store.
//    qwen3_qkv_gate_norm_rope_store_bf16 with m on group id 2 and the KV caches
//    behind the row tables. Grid: (Hq + Hkv, 1, M), Local: (16, 1, 1)
//    [x[j] of lane l = dim j*16 + l]
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_qkv_gate_rope_store_bf16(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const float*  restrict inv_freq,    // [32] (rotary_dim/2 = 32)
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global const ulong*  restrict k_ptrs,      // [M] -> K cache [max_seq, Hkv, 256] BF16
    global const ulong*  restrict v_ptrs,      // [M] -> V cache [max_seq, Hkv, 256] BF16
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    const int Hq,
    const int Hkv,
    const float eps
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(2);
    const int lane = (int)get_sub_group_local_id();

    const int pos = positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src  = is_q ? (row + (long)h * 512) : (row + (long)Hq * 512 + (long)hk * 256);
    global const ushort* copy = is_q ? (src + 256) : (row + (long)Hq * 512 + (long)(Hkv + hk) * 256);  // gate or V
    global const ushort* nw   = is_q ? q_norm_w : k_norm_w;

    const ushort8 s0 = intel_sub_group_block_read_us8(src);
    const ushort8 s1 = intel_sub_group_block_read_us8(src + 128);
    const ushort8 w0 = intel_sub_group_block_read_us8(nw);
    const ushort8 w1 = intel_sub_group_block_read_us8(nw + 128);
    const ushort8 c0 = intel_sub_group_block_read_us8(copy);
    const ushort8 c1 = intel_sub_group_block_read_us8(copy + 128);
    const uint2 ifq = intel_sub_group_block_read2((global const uint*)inv_freq);   // dims lane, 16 + lane

    float x[16], w[16];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = ms_bf16_to_f32(s0[j]); x[8 + j] = ms_bf16_to_f32(s1[j]);
        w[j] = ms_bf16_to_f32(w0[j]); w[8 + j] = ms_bf16_to_f32(w1[j]);
    }

    // (1+w) GemmaRMSNorm over all 256 dims. The FP32 reduction tree is fixed: eight 32-dim partials, each a
    // 16-lane reduction of fma(a, a, b*b) over the pairs (i, i+32) for dims 0..63 and (i, i+1) above, then one
    // reduction over the eight partials.
    float sq[8];
    sq[0] = sub_group_reduce_add(fma(x[0], x[0], x[2] * x[2]));
    sq[1] = sub_group_reduce_add(fma(x[1], x[1], x[3] * x[3]));
    #pragma unroll
    for (int g = 2; g < 8; ++g) {
        // dims 64 + 32*(g-2) + {2*lane, 2*lane+1}: lanes 0..7 take them from register 2g, lanes 8..15 from 2g+1.
        const uint ie = (uint)((2 * lane) & 15), io = ie + 1u;
        const float e_lo = intel_sub_group_shuffle(x[2 * g], ie), e_hi = intel_sub_group_shuffle(x[2 * g + 1], ie);
        const float o_lo = intel_sub_group_shuffle(x[2 * g], io), o_hi = intel_sub_group_shuffle(x[2 * g + 1], io);
        const float e = (lane < 8) ? e_lo : e_hi;
        const float o = (lane < 8) ? o_lo : o_hi;
        sq[g] = sub_group_reduce_add(fma(e, e, o * o));
    }
    float part = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) part = (lane == g) ? sq[g] : part;
    const float inv_r = rsqrt(sub_group_reduce_add(part) / 256.0f + eps);

    #pragma unroll
    for (int j = 0; j < 16; ++j) x[j] = ms_bf16_to_f32(ms_f32_to_bf16(x[j] * inv_r * (1.0f + w[j])));

    // NeoX RoPE on the pairs (i, i+32), i < 32: registers 0/2 hold i = lane, registers 1/3 hold i = 16 + lane.
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float angle = (float)pos * as_float(ifq[j]);
        const float cs = cos(angle);
        const float sn = sin(angle);
        const float a0 = x[j], a1 = x[j + 2];
        x[j]     = fma(a0, cs, -a1 * sn);
        x[j + 2] = fma(a1, cs,  a0 * sn);
    }

    ushort y[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) y[j] = ms_f32_to_bf16(x[j]);

    global ushort* dst;
    global ushort* copy_dst;
    if (is_q) {
        const long off = ((long)m * Hq + h) * 256;
        dst = q_out + off;
        copy_dst = gate_out + off;
    } else {
        const long off = ((long)pos * Hkv + hk) * 256;
        dst = (global ushort*)(ulong)k_ptrs[m] + off;
        copy_dst = (global ushort*)(ulong)v_ptrs[m] + off;
    }
    intel_sub_group_block_write_us8(dst,       vload8(0, y));
    intel_sub_group_block_write_us8(dst + 128, vload8(1, y));
    intel_sub_group_block_write_us8(copy_dst,       c0);
    intel_sub_group_block_write_us8(copy_dst + 128, c1);
}

// -------------------------------------------------------------------------
// 6. Batched FullAttn QKV+Gate split + (1+w) QK-RMSNorm + Partial NeoX RoPE
//    (rotary_dim=64, D=256) + per-token-per-head INT8 KV Store.
//    qwen4_qkv_gate_norm_rope_store_i8 with m on group id 2 and the INT8 KV
//    caches and scale rows behind the row tables.
//    Grid: (Hq + Hkv, 1, M), Local: (128, 1, 1) [8 SGs]
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_qkv_gate_rope_store_i8(
    global const ushort* restrict qkv_gate_in, // [M, Hq*512 + 2*Hkv*256]
    global const int*    restrict positions,   // [M]
    global const float*  restrict inv_freq,    // [32]
    global const ushort* restrict q_norm_w,    // [256] (1+w)
    global const ushort* restrict k_norm_w,    // [256] (1+w)
    global const ulong*  restrict k_ptrs,      // [M] -> K cache [max_seq, Hkv, 256] INT8
    global const ulong*  restrict v_ptrs,      // [M] -> V cache [max_seq, Hkv, 256] INT8
    global const ulong*  restrict ks_ptrs,     // [M] -> K scale [max_seq, Hkv] FP32
    global const ulong*  restrict vs_ptrs,     // [M] -> V scale [max_seq, Hkv] FP32
    global ushort*       restrict q_out,       // [M, Hq, 256]
    global ushort*       restrict gate_out,    // [M, Hq, 256]
    const int Hq,
    const int Hkv,
    const float eps
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0); // 0..127
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[8];
    local float sg_kmax[8];
    local float sg_vmax[8];

    global char*   k_cache = (global char*)(ulong)k_ptrs[m];
    global char*   v_cache = (global char*)(ulong)v_ptrs[m];
    global float*  k_scale = (global float*)(ulong)ks_ptrs[m];
    global float*  v_scale = (global float*)(ulong)vs_ptrs[m];

    const int pos = positions[m];
    const long row_stride = (long)Hq * 512 + (long)2 * Hkv * 256;
    global const ushort* row = qkv_gate_in + (long)m * row_stride;

    const int is_q = (h < Hq);
    const int hk   = h - Hq;
    global const ushort* src = is_q ? (row + (long)h * 512)
                                    : (row + (long)Hq * 512 + (long)hk * 256);

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    float x0 = ms_bf16_to_f32(src[idx0]);
    float x1 = ms_bf16_to_f32(src[idx1]);

    float sq = sub_group_reduce_add(fma(x0, x0, x1 * x1));
    if (lane == 0) sg_sq[sg] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        float t = (lane < 8) ? sg_sq[lane] : 0.0f;
        t = sub_group_reduce_add(t);
        if (lane == 0) sg_sq[0] = rsqrt(t / 256.0f + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_r = sg_sq[0];

    global const ushort* nw = is_q ? q_norm_w : k_norm_w;
    x0 = ms_bf16_to_f32(ms_f32_to_bf16(x0 * inv_r * (1.0f + ms_bf16_to_f32(nw[idx0]))));
    x1 = ms_bf16_to_f32(ms_f32_to_bf16(x1 * inv_r * (1.0f + ms_bf16_to_f32(nw[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        float angle = (float)pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }

    if (is_q) {
        global ushort* qd = q_out + ((long)m * Hq + h) * 256;
        qd[idx0] = ms_f32_to_bf16(y0);
        qd[idx1] = ms_f32_to_bf16(y1);
        global const ushort* gs = row + (long)h * 512 + 256;
        global ushort* gd = gate_out + ((long)m * Hq + h) * 256;
        gd[idx0] = gs[idx0];
        gd[idx1] = gs[idx1];
    } else {
        const long kv_off = ((long)pos * Hkv + hk) * 256;
        global const ushort* vs = row + (long)Hq * 512 + (long)(Hkv + hk) * 256;
        float v0 = ms_bf16_to_f32(vs[idx0]);
        float v1 = ms_bf16_to_f32(vs[idx1]);

        float kmax = sub_group_reduce_max(fmax(fabs(y0), fabs(y1)));
        float vmax = sub_group_reduce_max(fmax(fabs(v0), fabs(v1)));
        if (lane == 0) {
            sg_kmax[sg] = kmax;
            sg_vmax[sg] = vmax;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            float kt = (lane < 8) ? sg_kmax[lane] : 0.0f;
            float vt = (lane < 8) ? sg_vmax[lane] : 0.0f;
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
        float vs_sc = v_amax / 127.0f;
        float vi = (v_amax > 0.0f) ? (127.0f / v_amax) : 0.0f;
        if (lid == 0) {
            k_scale[(long)pos * Hkv + hk] = ks;
            v_scale[(long)pos * Hkv + hk] = vs_sc;
        }
        k_cache[kv_off + idx0] = (char)clamp(rint(y0 * ki), -127.0f, 127.0f);
        k_cache[kv_off + idx1] = (char)clamp(rint(y1 * ki), -127.0f, 127.0f);
        v_cache[kv_off + idx0] = (char)clamp(rint(v0 * vi), -127.0f, 127.0f);
        v_cache[kv_off + idx1] = (char)clamp(rint(v1 * vi), -127.0f, 127.0f);
    }
}

// -------------------------------------------------------------------------
// 7. Batched QSA Indexer Q norm + partial RoPE (64 dims) + raw K 64-slot ring
//    write. qwen4_qsa_indexer_qk_prep_bf16 per row; every row writes its own
//    slot's ring, so the M-token tail guard of the per-slot kernel is gone.
//    Grid: (5, 1, M), Local: (64, 1, 1)  [h = 0..3: iq heads, h = 4: ring write]
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_idx_qk_prep(
    global const ushort* restrict iqk_in,    // [M, 640] (4*128 Q + 128 K)
    global const int*    restrict positions, // [M]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict q_ln_w,    // [128] (1+w)
    global const ulong*  restrict ring_ptrs, // [M] -> raw K ring [64, 128]
    global ushort*       restrict iq_out,    // [M, 4, 128]
    const float eps
) {
    const int h    = (int)get_group_id(0); // 0..3 = iq, 4 = raw ik ring store
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0); // 0..63
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int pos = positions[m];
    global const ushort* src = iqk_in + (long)m * 640 + (long)h * 128;

    if (h == 4) {
        global ushort* dst = (global ushort*)(ulong)ring_ptrs[m] + (long)(pos & 63) * 128;
        dst[2 * lid + 0] = src[2 * lid + 0];
        dst[2 * lid + 1] = src[2 * lid + 1];
        return;
    }

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);
    float x0 = ms_bf16_to_f32(src[idx0]);
    float x1 = ms_bf16_to_f32(src[idx1]);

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

    x0 = ms_bf16_to_f32(ms_f32_to_bf16(x0 * inv_r * (1.0f + ms_bf16_to_f32(q_ln_w[idx0]))));
    x1 = ms_bf16_to_f32(ms_f32_to_bf16(x1 * inv_r * (1.0f + ms_bf16_to_f32(q_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        float angle = (float)pos * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = iq_out + ((long)m * 4 + h) * 128;
    dst[idx0] = ms_f32_to_bf16(y0);
    dst[idx1] = ms_f32_to_bf16(y1);
}

// -------------------------------------------------------------------------
// 8. Batched QSA Indexer Pool: the one group of 4 a single new token completes.
//    qwen4_qsa_indexer_pool_groups_bf16 for M = 1 per row: FP32 mean -> BF16 ->
//    k_ln (1+w) -> partial RoPE at 4*g, written to the row's own K pool.
//    Grid: (1, 1, M), Local: (64, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_idx_pool(
    global const ushort* restrict iqk_in,    // [M, 640]
    global const ulong*  restrict ring_ptrs, // [M] -> raw K ring [64, 128]
    global const float*  restrict inv_freq,  // [32]
    global const ushort* restrict k_ln_w,    // [128] (1+w)
    global const ulong*  restrict pool_ptrs, // [M] -> compressed K pool [max_groups, 128]
    global const int*    restrict positions, // [M]
    const float eps
) {
    const int m    = (int)get_group_id(2);
    const int pos0 = positions[m];
    const int g    = pos0 >> 2;
    if (((pos0 + 1) >> 2) == g) return; // only pos0 % 4 == 3 completes a 4-token group

    const int lid  = (int)get_local_id(0); // 0..63
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    global const ushort* ring = (global const ushort*)(ulong)ring_ptrs[m];
    float m0 = 0.0f, m1 = 0.0f;
    const int base_p = g * 4;
    for (int k = 0; k < 4; ++k) {
        const int p = base_p + k;
        global const ushort* src = (p >= pos0)
            ? (iqk_in + (long)m * 640 + 512)
            : (ring + (long)(p & 63) * 128);
        m0 += ms_bf16_to_f32(src[idx0]);
        m1 += ms_bf16_to_f32(src[idx1]);
    }
    float x0 = ms_bf16_to_f32(ms_f32_to_bf16(m0 * 0.25f));
    float x1 = ms_bf16_to_f32(ms_f32_to_bf16(m1 * 0.25f));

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

    x0 = ms_bf16_to_f32(ms_f32_to_bf16(x0 * inv_r * (1.0f + ms_bf16_to_f32(k_ln_w[idx0]))));
    x1 = ms_bf16_to_f32(ms_f32_to_bf16(x1 * inv_r * (1.0f + ms_bf16_to_f32(k_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        float angle = (float)base_p * inv_freq[lid];
        float cs = cos(angle);
        float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* dst = (global ushort*)(ulong)pool_ptrs[m] + (long)g * 128;
    dst[idx0] = ms_f32_to_bf16(y0);
    dst[idx1] = ms_f32_to_bf16(y1);
}

// -------------------------------------------------------------------------
// 9. Batched QSA Indexer Score: all causal groups of each row against the
//    row's own compressed K pool. qwen4_qsa_indexer_score_f32 with m on group
//    id 2; every row of the launch shares score_stride (the largest of the step)
//    and only groups below its own comp_g are written or ever read.
//    Grid: (ceil(score_stride / 16), 1, M), Local: (256, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_idx_score_f32(
    global const ushort* restrict iq_in,      // [M, 4, 128]
    global const ulong*  restrict pool_ptrs,  // [M] -> compressed K pool [max_groups, 128]
    global const int*    restrict positions,  // [M]
    global float*        restrict scores_out, // [M, score_stride]
    const int score_stride
) {
    const int g    = (int)get_group_id(0) * 16 + (int)(get_local_id(0) >> 4);
    const int m    = (int)get_group_id(2);
    const int lane = (int)(get_local_id(0) & 15);
    if (g >= score_stride) return;

    const int comp_g = (positions[m] + 1) >> 2;
    if (g >= comp_g) return;

    global const ushort* k_pool = (global const ushort*)(ulong)pool_ptrs[m];
    uint4 kp = ((global const uint4*)(k_pool + (long)g * 128))[lane];
    float k0 = as_float((kp.x & 0xFFFFu) << 16), k1 = as_float(kp.x & 0xFFFF0000u);
    float k2 = as_float((kp.y & 0xFFFFu) << 16), k3 = as_float(kp.y & 0xFFFF0000u);
    float k4 = as_float((kp.z & 0xFFFFu) << 16), k5 = as_float(kp.z & 0xFFFF0000u);
    float k6 = as_float((kp.w & 0xFFFFu) << 16), k7 = as_float(kp.w & 0xFFFF0000u);
    global const uint4* qv = (global const uint4*)(iq_in + (long)m * 512);
    #define MS_IDX_DOT8(QROW, OUT) {                                                                     \
        uint4 qp = qv[(QROW) * 16 + lane];                                                                \
        float a = 0.0f;                                                                                   \
        a = fma(as_float((qp.x & 0xFFFFu) << 16), k0, a);                                                 \
        a = fma(as_float(qp.x & 0xFFFF0000u),      k1, a);                                                \
        a = fma(as_float((qp.y & 0xFFFFu) << 16), k2, a);                                                 \
        a = fma(as_float(qp.y & 0xFFFF0000u),      k3, a);                                                \
        a = fma(as_float((qp.z & 0xFFFFu) << 16), k4, a);                                                 \
        a = fma(as_float(qp.z & 0xFFFF0000u),      k5, a);                                                \
        a = fma(as_float((qp.w & 0xFFFFu) << 16), k6, a);                                                 \
        a = fma(as_float(qp.w & 0xFFFF0000u),      k7, a);                                                \
        OUT = a;                                                                                          \
    }
    float d0, d1, d2, d3;
    MS_IDX_DOT8(0, d0); MS_IDX_DOT8(1, d1); MS_IDX_DOT8(2, d2); MS_IDX_DOT8(3, d3);
    #undef MS_IDX_DOT8
    d0 = fmax(0.0f, sub_group_reduce_add(d0));
    d1 = fmax(0.0f, sub_group_reduce_add(d1));
    d2 = fmax(0.0f, sub_group_reduce_add(d2));
    d3 = fmax(0.0f, sub_group_reduce_add(d3));
    if (lane == 0) {
        scores_out[(long)m * score_stride + g] = (d0 + d1 + d2 + d3) * 0.08838834764831845f;
    }
}

// -------------------------------------------------------------------------
// 10. Batched QSA Sparse FlashAttention over the selected 512 groups (2048
//     tokens) + tail (<= 3 tokens), D=256. qwen4_qsa_sparse_attn_stage1 with m
//     on group id 2 and K/V behind the row tables; sel_groups row m holds the
//     top-512 of that row. Hq/Hkv > 8 needs ceil(Hq/Hkv / 8) launches (head_base).
//     Grid: (Hkv, num_splits, M), Local: (128, 1, 1) = 8 heads per launch
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_qsa_sparse_s1(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const ulong*  restrict k_ptrs,     // [M] -> K cache [max_seq, Hkv, 256] BF16
    global const ulong*  restrict v_ptrs,     // [M] -> V cache [max_seq, Hkv, 256] BF16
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
    // GQA-8 sparse QSA FlashAttention (double-buffered SLM, uint2 coalesced K/V):
    const int hkv  = (int)get_group_id(0);
    const int sid  = (int)get_group_id(1);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;   // 0..7
    const int lane = lid & 15;   // 0..15 (16 dims per lane -> 256 dims total)
    const int gqa  = Hq / Hkv;
    const int hq   = hkv * gqa + min(head_base + sg, gqa - 1);   // lanes past the group repeat the last head (same value, same address)

    // Double-buffered SLM: 2 x (4 x 256 x 2B) x 2 = 8 KiB -> 1 barrier per block instead of 2!
    local uint2 k_slm[2][4][64] __attribute__((aligned(64)));
    local uint2 v_slm[2][4][64] __attribute__((aligned(64)));
    local int   g_slm[64];

    const int pos = positions[m];
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start; // 0..3

    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int per = (total_blks + num_splits - 1) / num_splits;
    const int b0 = sid * per;
    const int b1 = min(total_blks, b0 + per);
    const int nb = max(0, b1 - b0);

    // Preload split selected group IDs into SLM in one coalesced pass
    global const int* sgrp = sel_groups + (long)m * 512;
    if (lid < nb && lid < 64) {
        const int blk = b0 + lid;
        g_slm[lid] = (blk < 512) ? sgrp[blk] : -2;
    }

    global const ushort* qptr = Q + ((long)m * Hq + hq) * 256;
    float qv[16];
    float ov[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        qv[d] = ms_bf16_to_f32(qptr[d * 16 + lane]) * scale;
        ov[d] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int load_v   = lid >> 6; // 0 = K, 1 = V
    const int v_lane64 = lid & 63; // 0..63 (4 BF16 per thread -> 256 elems)

    // SGs 0..3 stage K, SGs 4..7 stage V. The 4 tokens of a group are loaded unconditionally into registers
    // (a short tail group repeats its last token, whose slots are never read), so all 4 loads are in flight
    // together and overlap the attention of the current block; they reach SLM after it.
    global const uint2* kv_src = load_v ? (global const uint2*)(ulong)v_ptrs[m] : (global const uint2*)(ulong)k_ptrs[m];
    local uint2* kv_dst = load_v ? &v_slm[0][0][0] : &k_slm[0][0][0];   // [2 buffers][4 tokens][64]
    const long tok_stride = (long)Hkv * 64;
    int bi = 0;
    // Advance to the next selected group: token count (0 = none left) and its uint2 offset for this lane.
    // No group left leaves OFF at a valid dummy address, so the loads stay unconditional straight-line code
    // (assigning them inside the search loop makes IGC copy, and therefore wait on, each result at once).
    #define MS_QSA_FIND(NTOK, OFF) \
        while (bi < nb) { \
            const int g = (bi < 64) ? g_slm[bi] : ((b0 + bi < 512) ? sgrp[b0 + bi] : -2); \
            if (g == -1) { ++bi; continue; } \
            const int base_pos = (g == -2) ? tail_start : (g << 2); \
            NTOK = (g == -2) ? tail_len : 4; \
            OFF = ((long)base_pos * Hkv + hkv) * 64 + v_lane64; \
            ++bi; \
            break; \
        }
    #define MS_QSA_LOAD(NTOK, OFF) \
        const int last = max(NTOK - 1, 0); \
        const uint2 r0 = kv_src[OFF]; \
        const uint2 r1 = kv_src[OFF + min(1, last) * tok_stride]; \
        const uint2 r2 = kv_src[OFF + min(2, last) * tok_stride]; \
        const uint2 r3 = kv_src[OFF + min(3, last) * tok_stride];
    #define MS_QSA_STAGE(BUF) { \
        local uint2* d_ = kv_dst + (BUF) * 256 + v_lane64; \
        d_[0] = r0; d_[64] = r1; d_[128] = r2; d_[192] = r3; \
    }

    int cur_ntok = 0;
    {
        long off = v_lane64;
        MS_QSA_FIND(cur_ntok, off)
        if (cur_ntok > 0) {
            MS_QSA_LOAD(cur_ntok, off)
            MS_QSA_STAGE(0)
        }
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        long nxt_off = v_lane64;
        MS_QSA_FIND(nxt_ntok, nxt_off)
        MS_QSA_LOAD(nxt_ntok, nxt_off)

        local const ushort* ks = (local const ushort*)&k_slm[cur_buf][0][0];
        local const ushort* vs = (local const ushort*)&v_slm[cur_buf][0][0];
        for (int t = 0; t < cur_ntok; ++t) {
            // Block read lane i gets elements d*16 + i, d = 0..7 (then 8..15): 2 messages per vector, not 16.
            const ushort8 k_lo = intel_sub_group_block_read_us8(ks + t * 256);
            const ushort8 k_hi = intel_sub_group_block_read_us8(ks + t * 256 + 128);
            const ushort8 v_lo = intel_sub_group_block_read_us8(vs + t * 256);
            const ushort8 v_hi = intel_sub_group_block_read_us8(vs + t * 256 + 128);
            float dp = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) dp = fma(qv[d], ms_bf16_to_f32(k_lo[d]), dp);
            #pragma unroll
            for (int d = 0; d < 8; ++d) dp = fma(qv[8 + d], ms_bf16_to_f32(k_hi[d]), dp);
            const float sc = sub_group_reduce_add(dp);
            if (sc > m_max) {
                const float alpha = native_exp(m_max - sc);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    ov[d]     = ov[d] * alpha + ms_bf16_to_f32(v_lo[d]);
                    ov[8 + d] = ov[8 + d] * alpha + ms_bf16_to_f32(v_hi[d]);
                }
                l_sum = fma(l_sum, alpha, 1.0f);
                m_max = sc;
            } else {
                const float p_val = native_exp(sc - m_max);
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    ov[d]     = fma(p_val, ms_bf16_to_f32(v_lo[d]), ov[d]);
                    ov[8 + d] = fma(p_val, ms_bf16_to_f32(v_hi[d]), ov[8 + d]);
                }
                l_sum += p_val;
            }
        }
        if (nxt_ntok > 0) MS_QSA_STAGE(nxt_buf)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef MS_QSA_FIND
    #undef MS_QSA_LOAD
    #undef MS_QSA_STAGE

    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        Mid_o[mo + d * 16 + lane] = ov[d];
    }
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// -------------------------------------------------------------------------
// 11. Batched QSA Sparse FlashAttention, INT8 KV. qwen4_qsa_sparse_attn_stage1_i8
//     with m on group id 2 and K/V/scales behind the row tables.
//     Grid: (Hkv, num_splits, M), Local: (128, 1, 1) = 8 heads per launch
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_qsa_sparse_s1_i8(
    global const ushort* restrict Q,          // [M, Hq, 256]
    global const ulong*  restrict k_ptrs,     // [M] -> K cache [max_seq, Hkv, 256] INT8
    global const ulong*  restrict v_ptrs,     // [M] -> V cache [max_seq, Hkv, 256] INT8
    global const ulong*  restrict ks_ptrs,    // [M] -> K scale [max_seq, Hkv] FP32
    global const ulong*  restrict vs_ptrs,    // [M] -> V scale [max_seq, Hkv] FP32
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

    global const char*  K_cache = (global const char*)(ulong)k_ptrs[m];
    global const char*  V_cache = (global const char*)(ulong)v_ptrs[m];
    global const float* K_scale = (global const float*)(ulong)ks_ptrs[m];
    global const float* V_scale = (global const float*)(ulong)vs_ptrs[m];

    // Double-buffered 8-token (2-group) SLM staging:
    //   8 SGs collaboratively load 8 tokens of K & V via 2x intel_sub_group_block_read4 each
    //   (2x fewer barriers, full 256B coalesced bursts), then read char8 from SLM (8x fewer SLM loads, 0 conflicts!).
    local uint  k_slm[2][8][64];  // 4 KiB
    local uint  v_slm[2][8][64];  // 4 KiB
    local float ks_slm[2][8];
    local float vs_slm[2][8];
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
    float m_max = -1e30f;
    float l_sum = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Next batch = up to 2 valid groups (<= 8 tokens); SG sg stages token sg's K and V. FIND, then ISSUE as
    // straight-line unconditional loads (an SG without a token reads token 0 and drops it), and STAGE to SLM only
    // after the attention of the current batch, so the loads overlap it.
    #define MS_SP_FIND(OUT_NTOK, MY_TP) { \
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
    #define MS_SP_ISSUE(MY_TP) \
        const long so_ = (long)max(MY_TP, 0) * Hkv + hkv; \
        const uint4 k_in = intel_sub_group_block_read4((global const uint*)(K_cache + so_ * 256)); \
        const uint4 v_in = intel_sub_group_block_read4((global const uint*)(V_cache + so_ * 256)); \
        const float ks_in = K_scale[so_]; \
        const float vs_in = V_scale[so_];
    #define MS_SP_STAGE(BUF, MY_TP) \
        if (MY_TP >= 0) { \
            k_slm[(BUF)][sg][ 0 + lane] = k_in.s0; \
            k_slm[(BUF)][sg][16 + lane] = k_in.s1; \
            k_slm[(BUF)][sg][32 + lane] = k_in.s2; \
            k_slm[(BUF)][sg][48 + lane] = k_in.s3; \
            v_slm[(BUF)][sg][ 0 + lane] = v_in.s0; \
            v_slm[(BUF)][sg][16 + lane] = v_in.s1; \
            v_slm[(BUF)][sg][32 + lane] = v_in.s2; \
            v_slm[(BUF)][sg][48 + lane] = v_in.s3; \
            if (lane == 0) { \
                ks_slm[(BUF)][sg] = ks_in; \
                vs_slm[(BUF)][sg] = vs_in; \
            } \
        }

    int bi = 0;
    int cur_ntok = 0;
    {
        int tp = -1;
        MS_SP_FIND(cur_ntok, tp)
        MS_SP_ISSUE(tp)
        MS_SP_STAGE(0, tp)
    }

    int cur_buf = 0;
    while (cur_ntok > 0) {
        barrier(CLK_LOCAL_MEM_FENCE);
        const int nxt_buf = cur_buf ^ 1;
        int nxt_ntok = 0;
        int nxt_tp = -1;
        MS_SP_FIND(nxt_ntok, nxt_tp)
        MS_SP_ISSUE(nxt_tp)

        for (int t = 0; t < cur_ntok; ++t) {
            local const char8* kt8 = (local const char8*)k_slm[cur_buf][t];
            local const char8* vt8 = (local const char8*)v_slm[cur_buf][t];
            const float8 k0 = convert_float8(kt8[lane]);
            const float8 k1 = convert_float8(kt8[16 + lane]);
            float dp = 0.0f;
            dp = fma(qv[0].s0, k0.s0, dp); dp = fma(qv[0].s1, k0.s1, dp);
            dp = fma(qv[0].s2, k0.s2, dp); dp = fma(qv[0].s3, k0.s3, dp);
            dp = fma(qv[0].s4, k0.s4, dp); dp = fma(qv[0].s5, k0.s5, dp);
            dp = fma(qv[0].s6, k0.s6, dp); dp = fma(qv[0].s7, k0.s7, dp);
            dp = fma(qv[1].s0, k1.s0, dp); dp = fma(qv[1].s1, k1.s1, dp);
            dp = fma(qv[1].s2, k1.s2, dp); dp = fma(qv[1].s3, k1.s3, dp);
            dp = fma(qv[1].s4, k1.s4, dp); dp = fma(qv[1].s5, k1.s5, dp);
            dp = fma(qv[1].s6, k1.s6, dp); dp = fma(qv[1].s7, k1.s7, dp);
            const float sc = sub_group_reduce_add(dp) * ks_slm[cur_buf][t];
            if (sc > m_max) {
                const float alpha = native_exp2((m_max - sc) * LOG2E);
                const float pv_s  = vs_slm[cur_buf][t];
                ov[0] = fma(convert_float8(vt8[lane]),      (float8)(pv_s), ov[0] * alpha);
                ov[1] = fma(convert_float8(vt8[16 + lane]), (float8)(pv_s), ov[1] * alpha);
                l_sum = fma(l_sum, alpha, 1.0f);
                m_max = sc;
            } else {
                const float p_val = native_exp2((sc - m_max) * LOG2E);
                const float pv_s  = p_val * vs_slm[cur_buf][t];
                ov[0] = fma(convert_float8(vt8[lane]),      (float8)(pv_s), ov[0]);
                ov[1] = fma(convert_float8(vt8[16 + lane]), (float8)(pv_s), ov[1]);
                l_sum += p_val;
            }
        }
        MS_SP_STAGE(nxt_buf, nxt_tp)
        cur_buf = nxt_buf;
        cur_ntok = nxt_ntok;
    }
    #undef MS_SP_FIND
    #undef MS_SP_ISSUE
    #undef MS_SP_STAGE

    const long mo = (((long)m * Hq + hq) * num_splits + sid) * 256;
    vstore8(ov[0], 0, Mid_o + mo + lane * 8);
    vstore8(ov[1], 0, Mid_o + mo + 128 + lane * 8);
    if (lane == 0) {
        const long ml = (((long)m * Hq + hq) * num_splits + sid) * 2;
        Mid_ml[ml + 0] = m_max;
        Mid_ml[ml + 1] = l_sum;
    }
}

// -------------------------------------------------------------------------
// 12. W8A16 INT8 lm_head for M = 1..32 rows. qwen4_i8_lm_head_row_w8a16
//     generalized with row0 = group id 1 * 8: each WG covers up to 8 consecutive
//     rows and the 2D block read clamps its height to the rows that exist, so
//     rows past M read as zeros. Every row is one DPAS accumulator chain over
//     its own activations, so a row's logits and its per-WG (max, argmax) are
//     the same wherever the row sits in the batch.
//     Grid: (ceil(V / 128), ceil(M / 8), 1), Local: (128, 1, 1) [8 SGs]
// -------------------------------------------------------------------------
inline int8 ms_i8x16_to_bf16(const uint4 w) {
    const char4 c0 = as_char4(w.x), c1 = as_char4(w.y), c2 = as_char4(w.z), c3 = as_char4(w.w);
    return (int8)(
        (int)((as_uint((float)c0.x) >> 16) | as_uint((float)c0.y)),
        (int)((as_uint((float)c0.z) >> 16) | as_uint((float)c0.w)),
        (int)((as_uint((float)c1.x) >> 16) | as_uint((float)c1.y)),
        (int)((as_uint((float)c1.z) >> 16) | as_uint((float)c1.w)),
        (int)((as_uint((float)c2.x) >> 16) | as_uint((float)c2.y)),
        (int)((as_uint((float)c2.z) >> 16) | as_uint((float)c2.w)),
        (int)((as_uint((float)c3.x) >> 16) | as_uint((float)c3.y)),
        (int)((as_uint((float)c3.z) >> 16) | as_uint((float)c3.w))
    );
}

#if !defined(XE_TARGET_DG2)
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_lm_head_row_w8a16(
    global const ushort* restrict X_bf16,     // [M, H] BF16 (lossless!)
    global const uint*   restrict W_vnni,     // [V/16, H/32, 128] uint32 VNNI
    global const float*  restrict W_sc,       // [V] FP32 per-row scales
    global float*        restrict logits_out, // [M, V] FP32
    global float*        restrict wg_max_val, // [M, num_wg] FP32
    global int*          restrict wg_max_idx, // [M, num_wg] I32
    const int M,
    const int V,
    const int H
) {
    const int wgid   = (int)get_group_id(0);
    const int num_wg = (int)get_num_groups(0);
    const int row0   = (int)get_group_id(1) * 8;   // first of the <= 8 rows of this WG
    const int rows   = min(8, M - row0);
    const int lid    = (int)get_local_id(0);
    const int sg     = lid >> 4;   // 0..7
    const int lane   = lid & 15;
    const int nb     = wgid * 8 + sg;
    const int v      = nb * 16 + lane;
    const int kb_tot = H >> 5;     // H / 32 (64 for H=2048)

    local float slm_val[8][8];
    local int   slm_idx[8][8];

    float8 acc = (float8)(0.0f);
    if (nb * 16 < V) {
        global const uint* wt = W_vnni + (long)nb * kb_tot * 128;
        if (M == 1) {
            for (int kb = 0; kb < kb_tot; ++kb) {
                const uint8 wv = intel_sub_group_block_read8(wt + (long)kb * 128);
                const int k = kb << 5;
                const short8 a0 = (short8)((short)X_bf16[k + lane],      0, 0, 0, 0, 0, 0, 0);
                const short8 a1 = (short8)((short)X_bf16[k + 16 + lane], 0, 0, 0, 0, 0, 0, 0);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, ms_i8x16_to_bf16(wv.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, ms_i8x16_to_bf16(wv.hi), acc);
            }
            const float sc = (v < V) ? W_sc[v] : 0.0f;
            acc.s0 *= sc;
        } else {
            global const ushort* x = X_bf16 + (long)row0 * H;
            const int xb = H * 2;
            for (int kb = 0; kb < kb_tot; ++kb) {
                const uint8 wv = intel_sub_group_block_read8(wt + (long)kb * 128);
                ushort ab[16];
                intel_sub_group_2d_block_read_16b_8r16x2c((global void*)x, xb, rows, xb,
                                                          (int2)(kb << 5, 0), ab);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[0])), ms_i8x16_to_bf16(wv.lo), acc);
                acc = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, &ab[8])), ms_i8x16_to_bf16(wv.hi), acc);
            }
            const float sc = (v < V) ? W_sc[v] : 0.0f;
            acc *= (float8)(sc, sc, sc, sc, sc, sc, sc, sc);
        }
    }

    for (int r = 0; r < rows; ++r) {
        const float lg = (v < V) ? acc[r] : -1e30f;
        if (v < V) logits_out[(long)(row0 + r) * V + v] = lg;
        const float smax = sub_group_reduce_max(lg);
        const int cand = (lg == smax && v < V) ? v : V;
        const int best_v = sub_group_reduce_min(cand);
        if (lane == 0) {
            slm_val[r][sg] = smax;
            slm_idx[r][sg] = best_v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0 && lane < rows) {
        const int r = lane;
        float bval = slm_val[r][0];
        int bidx = slm_idx[r][0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            const float vv = slm_val[r][i];
            const int   ii = slm_idx[r][i];
            if (vv > bval || (vv == bval && ii < bidx)) { bval = vv; bidx = ii; }
        }
        wg_max_val[(long)(row0 + r) * num_wg + wgid] = bval;
        wg_max_idx[(long)(row0 + r) * num_wg + wgid] = bidx;
    }
}

#endif // !XE_TARGET_DG2

// -------------------------------------------------------------------------
// 13. Span-Aware Batched GDN Verify Core (FP32 S_state): replaces C * 2 per-slot
//     GDN verify launches per linear layer with ONE launch across all concurrent
//     verify spans. Loads S_state and conv_ring history once per span, loops
//     sequentially over t = 0..n-1 with exact FP32 arithmetic matching
//     qwen4_gdn_conv_silu_m8_bf16 + qwen4_gdn_step_m8_f32, saves raw_qkv_save
//     and ab_save race-freely, and leaves S_state / conv_ring unmodified.
//     Grid: (Hv, 1, num_spans), Local: (512, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_gdn_verify_spans(
    global const ushort* restrict qkvz,          // [M, in_stride] BF16
    global const ushort* restrict ab_in,         // [M, ab_stride] BF16
    global const float*  restrict A_log,         // [Hv] FP32
    global const float*  restrict dt_bias,       // [Hv] FP32
    global const ushort* restrict conv_w,        // [c_qkv, 4] BF16
    global const ulong*  restrict ring_ptrs,     // [M] -> conv_ring [16, c_qkv] BF16
    global const ulong*  restrict state_ptrs,    // [M] -> S_state [Hv, 128, 128] FP32
    global const ulong*  restrict raw_save_ptrs, // [M] -> raw_qkv_save [max_span, c_qkv] BF16
    global const ulong*  restrict ab_save_ptrs,  // [M] -> ab_save [max_span, ab_stride] BF16
    global const int*    restrict positions,     // [M]
    global const int2*   restrict spans,         // [num_spans] {r0, n}
    global ushort*       restrict o_out,         // [M, Hv * 128] BF16
    const int Hk,
    const int Hv,
    const int in_stride,
    const int ab_stride
) {
    const int hv   = (int)get_group_id(0);
    const int sidx = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;

    const int2 sp = spans[sidx];
    const int r0  = sp.x;
    const int n   = sp.y;
    if (n <= 0) return;

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float q_slm[128];
    local float k_slm[128];
    local float v_slm[128];

    global const ushort* conv_ring = (global const ushort*)(ulong)ring_ptrs[r0];
    global const float*  S_state   = (global const float*)(ulong)state_ptrs[r0];
    global ushort*       raw_save  = (global ushort*)(ulong)raw_save_ptrs[r0];
    global ushort*       ab_save   = (global ushort*)(ulong)ab_save_ptrs[r0];

    global const uint* sp0 = (global const uint*)(S_state + ((long)hv * 128 + v0 + 0) * 128);
    global const uint* sp1 = (global const uint*)(S_state + ((long)hv * 128 + v0 + 1) * 128);
    global const uint* sp2 = (global const uint*)(S_state + ((long)hv * 128 + v0 + 2) * 128);
    global const uint* sp3 = (global const uint*)(S_state + ((long)hv * 128 + v0 + 3) * 128);
    float8 s0 = as_float8(intel_sub_group_block_read8(sp0));
    float8 s1 = as_float8(intel_sub_group_block_read8(sp1));
    float8 s2 = as_float8(intel_sub_group_block_read8(sp2));
    float8 s3 = as_float8(intel_sub_group_block_read8(sp3));
    const float a_exp = exp(A_log[hv]);
    const float dt_b  = dt_bias[hv];
    const int pos0    = positions[r0];

    ushort r3 = 0u, r2 = 0u, r1 = 0u;
    int grp = 0, d = 0, c = 0, cbase = 0;
    if (lid < 384) {
        grp   = lid >> 7;
        d     = lid & 127;
        c     = (grp == 0) ? (hk * 128 + d)
              : (grp == 1) ? (q_dim + hk * 128 + d)
                           : (2 * q_dim + hv * 128 + d);
        cbase = c - lane;
        if (pos0 >= 3) r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        if (pos0 >= 2) r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        if (pos0 >= 1) r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
    }

    const float q_scale = 0.08838834764831845f;
    for (int t = 0; t < n; ++t) {
        const int row = r0 + t;
        global const ushort* ab_row = ab_in + (long)row * ab_stride;
        const ushort a_raw = ab_row[hv];
        const ushort b_raw = ab_row[Hv + hv];
        if (lid == 0) {
            ab_save[(long)t * ab_stride + hv]      = a_raw;
            ab_save[(long)t * ab_stride + Hv + hv] = b_raw;
        }
        if (lid < 384) {
            ushort4 w4 = ((global const ushort4*)conv_w)[c];
            ushort cur_b = intel_sub_group_block_read_us(qkvz + (long)row * in_stride + cbase);
            if (grp == 2 || (hv % gqa) == 0) {
                intel_sub_group_block_write_us(raw_save + (long)t * c_qkv + cbase, cur_b);
            }
            float acc = ms_bf16_to_f32(w4.x) * ms_bf16_to_f32(r3);
            acc = fma(ms_bf16_to_f32(w4.y), ms_bf16_to_f32(r2), acc);
            acc = fma(ms_bf16_to_f32(w4.z), ms_bf16_to_f32(r1), acc);
            acc = fma(ms_bf16_to_f32(w4.w), ms_bf16_to_f32(cur_b), acc);
            float y = acc / (1.0f + exp(-acc));
            float yb_f = ms_bf16_to_f32(ms_f32_to_bf16(y));
            if (grp == 0)      q_slm[d] = yb_f;
            else if (grp == 1) k_slm[d] = yb_f;
            else               v_slm[d] = yb_f;
            r3 = r2;
            r2 = r1;
            r1 = cur_b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 qv = (float8)(
            q_slm[0 * 16 + lane], q_slm[1 * 16 + lane], q_slm[2 * 16 + lane], q_slm[3 * 16 + lane],
            q_slm[4 * 16 + lane], q_slm[5 * 16 + lane], q_slm[6 * 16 + lane], q_slm[7 * 16 + lane]
        );
        float q_sq = sub_group_reduce_add(ms_dot8(qv, qv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        float k_sq = sub_group_reduce_add(ms_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float x_a = ms_bf16_to_f32(a_raw) + dt_b;
        float sp_v = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec = exp(-a_exp * sp_v);
        float bet = 1.0f / (1.0f + exp(-ms_bf16_to_f32(b_raw)));

        float vv0 = v_slm[v0 + 0];
        float vv1 = v_slm[v0 + 1];
        float vv2 = v_slm[v0 + 2];
        float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float m0 = sub_group_reduce_add(ms_dot8(s0, kv));
        float m1 = sub_group_reduce_add(ms_dot8(s1, kv));
        float m2 = sub_group_reduce_add(ms_dot8(s2, kv));
        float m3 = sub_group_reduce_add(ms_dot8(s3, kv));
        s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
        s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
        s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
        s3 = fma((float8)((vv3 - m3) * bet), kv, s3);

        float o0 = sub_group_reduce_add(ms_dot8(s0, qv));
        float o1 = sub_group_reduce_add(ms_dot8(s1, qv));
        float o2 = sub_group_reduce_add(ms_dot8(s2, qv));
        float o3 = sub_group_reduce_add(ms_dot8(s3, qv));
        if (lane == 0) {
            global ushort* orow = o_out + (long)row * (Hv * 128) + hv * 128 + v0;
            orow[0] = ms_f32_to_bf16(o0);
            orow[1] = ms_f32_to_bf16(o1);
            orow[2] = ms_f32_to_bf16(o2);
            orow[3] = ms_f32_to_bf16(o3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// -------------------------------------------------------------------------
// 13b. Span-Aware Batched GDN Verify Core (BF16 S_state, FP32 accumulation).
//      Grid: (Hv, 1, num_spans), Local: (512, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_gdn_verify_spans_bf16s(
    global const ushort* restrict qkvz,
    global const ushort* restrict ab_in,
    global const float*  restrict A_log,
    global const float*  restrict dt_bias,
    global const ushort* restrict conv_w,
    global const ulong*  restrict ring_ptrs,
    global const ulong*  restrict state_ptrs,
    global const ulong*  restrict raw_save_ptrs,
    global const ulong*  restrict ab_save_ptrs,
    global const int*    restrict positions,
    global const int2*   restrict spans,
    global ushort*       restrict o_out,
    const int Hk,
    const int Hv,
    const int in_stride,
    const int ab_stride
) {
    const int hv   = (int)get_group_id(0);
    const int sidx = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;

    const int2 sp = spans[sidx];
    const int r0  = sp.x;
    const int n   = sp.y;
    if (n <= 0) return;

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float q_slm[128];
    local float k_slm[128];
    local float v_slm[128];

    global const ushort* conv_ring = (global const ushort*)(ulong)ring_ptrs[r0];
    global const ushort* S_state   = (global const ushort*)(ulong)state_ptrs[r0];
    global ushort*       raw_save  = (global ushort*)(ulong)raw_save_ptrs[r0];
    global ushort*       ab_save   = (global ushort*)(ulong)ab_save_ptrs[r0];

    global const ushort* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
    global const ushort* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
    global const ushort* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
    global const ushort* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
    float8 s0 = ms_bf16_to_f32_8(intel_sub_group_block_read_us8(sp0));
    float8 s1 = ms_bf16_to_f32_8(intel_sub_group_block_read_us8(sp1));
    float8 s2 = ms_bf16_to_f32_8(intel_sub_group_block_read_us8(sp2));
    float8 s3 = ms_bf16_to_f32_8(intel_sub_group_block_read_us8(sp3));
    const float a_exp = exp(A_log[hv]);
    const float dt_b  = dt_bias[hv];
    const int pos0    = positions[r0];

    ushort r3 = 0u, r2 = 0u, r1 = 0u;
    int grp = 0, d = 0, c = 0, cbase = 0;
    if (lid < 384) {
        grp   = lid >> 7;
        d     = lid & 127;
        c     = (grp == 0) ? (hk * 128 + d)
              : (grp == 1) ? (q_dim + hk * 128 + d)
                           : (2 * q_dim + hv * 128 + d);
        cbase = c - lane;
        if (pos0 >= 3) r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        if (pos0 >= 2) r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        if (pos0 >= 1) r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
    }

    const float q_scale = 0.08838834764831845f;
    for (int t = 0; t < n; ++t) {
        const int row = r0 + t;
        global const ushort* ab_row = ab_in + (long)row * ab_stride;
        const ushort a_raw = ab_row[hv];
        const ushort b_raw = ab_row[Hv + hv];
        if (lid == 0) {
            ab_save[(long)t * ab_stride + hv]      = a_raw;
            ab_save[(long)t * ab_stride + Hv + hv] = b_raw;
        }
        if (lid < 384) {
            ushort4 w4 = ((global const ushort4*)conv_w)[c];
            ushort cur_b = intel_sub_group_block_read_us(qkvz + (long)row * in_stride + cbase);
            if (grp == 2 || (hv % gqa) == 0) {
                intel_sub_group_block_write_us(raw_save + (long)t * c_qkv + cbase, cur_b);
            }
            float acc = ms_bf16_to_f32(w4.x) * ms_bf16_to_f32(r3);
            acc = fma(ms_bf16_to_f32(w4.y), ms_bf16_to_f32(r2), acc);
            acc = fma(ms_bf16_to_f32(w4.z), ms_bf16_to_f32(r1), acc);
            acc = fma(ms_bf16_to_f32(w4.w), ms_bf16_to_f32(cur_b), acc);
            float y = acc / (1.0f + exp(-acc));
            float yb_f = ms_bf16_to_f32(ms_f32_to_bf16(y));
            if (grp == 0)      q_slm[d] = yb_f;
            else if (grp == 1) k_slm[d] = yb_f;
            else               v_slm[d] = yb_f;
            r3 = r2;
            r2 = r1;
            r1 = cur_b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 qv = (float8)(
            q_slm[0 * 16 + lane], q_slm[1 * 16 + lane], q_slm[2 * 16 + lane], q_slm[3 * 16 + lane],
            q_slm[4 * 16 + lane], q_slm[5 * 16 + lane], q_slm[6 * 16 + lane], q_slm[7 * 16 + lane]
        );
        float q_sq = sub_group_reduce_add(ms_dot8(qv, qv));
        qv *= (rsqrt(q_sq + 1e-6f) * q_scale);
        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        float k_sq = sub_group_reduce_add(ms_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float x_a = ms_bf16_to_f32(a_raw) + dt_b;
        float sp_v = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec = exp(-a_exp * sp_v);
        float bet = 1.0f / (1.0f + exp(-ms_bf16_to_f32(b_raw)));

        float vv0 = v_slm[v0 + 0];
        float vv1 = v_slm[v0 + 1];
        float vv2 = v_slm[v0 + 2];
        float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float m0 = sub_group_reduce_add(ms_dot8(s0, kv));
        float m1 = sub_group_reduce_add(ms_dot8(s1, kv));
        float m2 = sub_group_reduce_add(ms_dot8(s2, kv));
        float m3 = sub_group_reduce_add(ms_dot8(s3, kv));
        s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
        s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
        s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
        s3 = fma((float8)((vv3 - m3) * bet), kv, s3);

        float o0 = sub_group_reduce_add(ms_dot8(s0, qv));
        float o1 = sub_group_reduce_add(ms_dot8(s1, qv));
        float o2 = sub_group_reduce_add(ms_dot8(s2, qv));
        float o3 = sub_group_reduce_add(ms_dot8(s3, qv));
        if (lane == 0) {
            global ushort* orow = o_out + (long)row * (Hv * 128) + hv * 128 + v0;
            orow[0] = ms_f32_to_bf16(o0);
            orow[1] = ms_f32_to_bf16(o1);
            orow[2] = ms_f32_to_bf16(o2);
            orow[3] = ms_f32_to_bf16(o3);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// -------------------------------------------------------------------------
// 14. Span-Aware Batched QSA Indexer QK + Pool across M multi-slot verify rows.
//     row_spans[m] = {r0, n} for the contiguous span containing row m (n <= 16 < 60).
//     Matches qwen4_qsa_indexer_qk_pool_bf16 bit-for-bit in one launch for all slots.
//     Grid: (5, 1, M), Local: (64, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_idx_qk_pool_spans(
    global const ushort* restrict iqk_in,     // [M, 640] (4*128 Q + 128 K)
    global const float*  restrict inv_freq,   // [32]
    global const ushort* restrict q_ln_w,     // [128] (1+w)
    global const ushort* restrict k_ln_w,     // [128] (1+w)
    global ushort*       restrict iq_out,     // [M, 4, 128]
    global const ulong*  restrict ring_ptrs,  // [M] -> raw_k_ring [64, 128]
    global const ulong*  restrict pool_ptrs,  // [M] -> k_pool [max_groups, 128]
    global const int*    restrict positions,  // [M]
    global const int2*   restrict row_spans,  // [M] {r0, n}
    const float eps
) {
    const int h    = (int)get_group_id(0);
    const int m    = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;
    local float sg_sq[4];

    const int idx0 = (lid < 32) ? lid : (64 + (lid - 32) * 2);
    const int idx1 = (lid < 32) ? (lid + 32) : (idx0 + 1);

    if (h == 4) {
        const int2 sp     = row_spans[m];
        const int r0      = sp.x;
        const int n       = sp.y;
        const int local_m = m - r0;
        const int pos0    = positions[r0];
        const int g_start = pos0 >> 2;
        const int g_end   = (pos0 + n) >> 2;
        const int g       = g_start + local_m;
        global ushort* raw_k_ring = (global ushort*)(ulong)ring_ptrs[m];
        global ushort* k_pool     = (global ushort*)(ulong)pool_ptrs[m];
        if (g < g_end) {
            float m0 = 0.0f, m1 = 0.0f;
            const int base_p = g * 4;
            for (int k = 0; k < 4; ++k) {
                const int p = base_p + k;
                global const ushort* psrc = (p >= pos0)
                    ? (iqk_in + (long)(r0 + (p - pos0)) * 640 + 512)
                    : (raw_k_ring + (long)(p & 63) * 128);
                m0 += ms_bf16_to_f32(psrc[idx0]);
                m1 += ms_bf16_to_f32(psrc[idx1]);
            }
            float x0 = ms_bf16_to_f32(ms_f32_to_bf16(m0 * 0.25f));
            float x1 = ms_bf16_to_f32(ms_f32_to_bf16(m1 * 0.25f));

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

            x0 = ms_bf16_to_f32(ms_f32_to_bf16(x0 * inv_r * (1.0f + ms_bf16_to_f32(k_ln_w[idx0]))));
            x1 = ms_bf16_to_f32(ms_f32_to_bf16(x1 * inv_r * (1.0f + ms_bf16_to_f32(k_ln_w[idx1]))));

            float y0 = x0, y1 = x1;
            if (lid < 32) {
                const float angle = (float)base_p * inv_freq[lid];
                const float cs = cos(angle);
                const float sn = sin(angle);
                y0 = fma(x0, cs, -x1 * sn);
                y1 = fma(x1, cs,  x0 * sn);
            }
            global ushort* kdst = k_pool + (long)g * 128;
            kdst[idx0] = ms_f32_to_bf16(y0);
            kdst[idx1] = ms_f32_to_bf16(y1);
        }

        const int pos = positions[m];
        global const ushort* src = iqk_in + (long)m * 640 + 512;
        global ushort* rdst = raw_k_ring + (long)(pos & 63) * 128;
        rdst[2 * lid + 0] = src[2 * lid + 0];
        rdst[2 * lid + 1] = src[2 * lid + 1];
        return;
    }

    const int pos = positions[m];
    global const ushort* src = iqk_in + (long)m * 640 + (long)h * 128;
    float x0 = ms_bf16_to_f32(src[idx0]);
    float x1 = ms_bf16_to_f32(src[idx1]);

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

    x0 = ms_bf16_to_f32(ms_f32_to_bf16(x0 * inv_r * (1.0f + ms_bf16_to_f32(q_ln_w[idx0]))));
    x1 = ms_bf16_to_f32(ms_f32_to_bf16(x1 * inv_r * (1.0f + ms_bf16_to_f32(q_ln_w[idx1]))));

    float y0 = x0, y1 = x1;
    if (lid < 32) {
        const float angle = (float)pos * inv_freq[lid];
        const float cs = cos(angle);
        const float sn = sin(angle);
        y0 = fma(x0, cs, -x1 * sn);
        y1 = fma(x1, cs,  x0 * sn);
    }
    global ushort* qdst = iq_out + ((long)m * 4 + h) * 128;
    qdst[idx0] = ms_f32_to_bf16(y0);
    qdst[idx1] = ms_f32_to_bf16(y1);
}

// -------------------------------------------------------------------------
// 15. Batched PLE Conv-Ring Commit across all C verified slots in one launch.
//     meta[s] = {slot_id, pos0, n_commit, verify_row}.
//     Grid: (ceil(C / 256), 1, n_slots), Local: (256, 1, 1)
// -------------------------------------------------------------------------
kernel void qwen4_ms_ple_commit_spans(
    global const ushort* restrict gvn_in,    // [M_verify, C] BF16
    global const ulong*  restrict ple_rings, // [S] -> ple_conv_ring [32, C] BF16
    global const int4*   restrict meta,      // [n_slots] {slot_id, pos0, n_commit, verify_row}
    const int C
) {
    const int c    = (int)get_global_id(0);
    const int sidx = (int)get_group_id(2);
    if (c >= C) return;
    const int4 mt = meta[sidx];
    const int sid        = mt.x;
    const int pos0       = mt.y;
    const int n_commit   = mt.z;
    const int verify_row = mt.w;
    if (n_commit <= 0) return;
    global ushort* conv_ring = (global ushort*)(ulong)ple_rings[sid];
    const int write_start = (n_commit > 16) ? (n_commit - 16) : 0;
    for (int t = write_start; t < n_commit; ++t) {
        conv_ring[(long)((pos0 + t) & 31) * C + c] = gvn_in[(long)(verify_row + t) * C + c];
    }
}

// -------------------------------------------------------------------------
// 16. Batched GDN Verify Commit (FP32 S_state): commits conv_ring and S_state
//     for ALL C concurrent slots in ONE launch per linear layer (30 launches
//     instead of C * 60). Reads saved raw_qkv_save and ab_save via d_ms_tbl_
//     built by qwen4_ms_build_tables_meta.
//     Grid: (Hv, 1, n_slots), Local: (512, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_gdn_commit_spans(
    global const float*  restrict A_log,         // [Hv] FP32
    global const float*  restrict dt_bias,       // [Hv] FP32
    global const ushort* restrict conv_w,        // [c_qkv, 4] BF16
    global const ulong*  restrict ring_ptrs,     // [n_slots] -> conv_ring [16, c_qkv] BF16
    global const ulong*  restrict state_ptrs,    // [n_slots] -> S_state [Hv, 128, 128] FP32
    global const ulong*  restrict raw_save_ptrs, // [n_slots] -> raw_qkv_save [max_span, c_qkv] BF16
    global const ulong*  restrict ab_save_ptrs,  // [n_slots] -> ab_save [max_span, ab_stride] BF16
    global const int4*   restrict meta,          // [n_slots] {slot_id, pos0, n_commit, verify_row}
    const int Hk,
    const int Hv,
    const int ab_stride
) {
    const int hv   = (int)get_group_id(0);
    const int sidx = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;

    const int4 mt     = meta[sidx];
    const int pos0    = mt.y;
    const int n_commit = mt.z;
    if (n_commit <= 0) return;

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float k_slm[128];
    local float v_slm[128];

    global ushort*       conv_ring = (global ushort*)(ulong)ring_ptrs[sidx];
    global float*        S_state   = (global float*)(ulong)state_ptrs[sidx];
    global const ushort* raw_save  = (global const ushort*)(ulong)raw_save_ptrs[sidx];
    global const ushort* ab_save   = (global const ushort*)(ulong)ab_save_ptrs[sidx];

    global uint* sp0 = (global uint*)(S_state + ((long)hv * 128 + v0 + 0) * 128);
    global uint* sp1 = (global uint*)(S_state + ((long)hv * 128 + v0 + 1) * 128);
    global uint* sp2 = (global uint*)(S_state + ((long)hv * 128 + v0 + 2) * 128);
    global uint* sp3 = (global uint*)(S_state + ((long)hv * 128 + v0 + 3) * 128);
    float8 s0 = as_float8(intel_sub_group_block_read8(sp0));
    float8 s1 = as_float8(intel_sub_group_block_read8(sp1));
    float8 s2 = as_float8(intel_sub_group_block_read8(sp2));
    float8 s3 = as_float8(intel_sub_group_block_read8(sp3));
    const float a_exp = exp(A_log[hv]);
    const float dt_b  = dt_bias[hv];
    const int ring_write_start = (n_commit > 3) ? (n_commit - 3) : 0;

    ushort r3 = 0u, r2 = 0u, r1 = 0u;
    int grp = 0, d = 0, c = 0, cbase = 0;
    if (lid < 384) {
        grp   = lid >> 7;
        d     = lid & 127;
        c     = (grp == 0) ? (hk * 128 + d)
              : (grp == 1) ? (q_dim + hk * 128 + d)
                           : (2 * q_dim + hv * 128 + d);
        cbase = c - lane;
        if (pos0 >= 3) r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        if (pos0 >= 2) r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        if (pos0 >= 1) r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
    }

    for (int t = 0; t < n_commit; ++t) {
        global const ushort* ab_row = ab_save + (long)t * ab_stride;
        const float a_val = ms_bf16_to_f32(ab_row[hv]);
        const float b_val = ms_bf16_to_f32(ab_row[Hv + hv]);
        if (lid < 384) {
            ushort cur_b = intel_sub_group_block_read_us(raw_save + (long)t * c_qkv + cbase);
            if (t >= ring_write_start && (grp == 2 || (hv % gqa) == 0)) {
                intel_sub_group_block_write_us(conv_ring + (long)((pos0 + t) & 15) * c_qkv + cbase, cur_b);
            }
            if (grp != 0) {
                ushort4 w4 = ((global const ushort4*)conv_w)[c];
                float acc = ms_bf16_to_f32(w4.x) * ms_bf16_to_f32(r3);
                acc = fma(ms_bf16_to_f32(w4.y), ms_bf16_to_f32(r2), acc);
                acc = fma(ms_bf16_to_f32(w4.z), ms_bf16_to_f32(r1), acc);
                acc = fma(ms_bf16_to_f32(w4.w), ms_bf16_to_f32(cur_b), acc);
                float y = acc / (1.0f + exp(-acc));
                float yb_f = ms_bf16_to_f32(ms_f32_to_bf16(y));
                if (grp == 1) k_slm[d] = yb_f;
                else          v_slm[d] = yb_f;
            }
            r3 = r2;
            r2 = r1;
            r1 = cur_b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        float k_sq = sub_group_reduce_add(ms_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float x_a  = a_val + dt_b;
        float sp_v = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec  = exp(-a_exp * sp_v);
        float bet  = 1.0f / (1.0f + exp(-b_val));

        float vv0 = v_slm[v0 + 0];
        float vv1 = v_slm[v0 + 1];
        float vv2 = v_slm[v0 + 2];
        float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float m0 = sub_group_reduce_add(ms_dot8(s0, kv));
        float m1 = sub_group_reduce_add(ms_dot8(s1, kv));
        float m2 = sub_group_reduce_add(ms_dot8(s2, kv));
        float m3 = sub_group_reduce_add(ms_dot8(s3, kv));
        s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
        s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
        s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
        s3 = fma((float8)((vv3 - m3) * bet), kv, s3);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    intel_sub_group_block_write8(sp0, as_uint8(s0));
    intel_sub_group_block_write8(sp1, as_uint8(s1));
    intel_sub_group_block_write8(sp2, as_uint8(s2));
    intel_sub_group_block_write8(sp3, as_uint8(s3));
}

// -------------------------------------------------------------------------
// 16b. Batched GDN Verify Commit (BF16 S_state, FP32 accumulation).
//      Grid: (Hv, 1, n_slots), Local: (512, 1, 1)
// -------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
kernel void qwen4_ms_gdn_commit_spans_bf16s(
    global const float*  restrict A_log,
    global const float*  restrict dt_bias,
    global const ushort* restrict conv_w,
    global const ulong*  restrict ring_ptrs,
    global const ulong*  restrict state_ptrs,
    global const ulong*  restrict raw_save_ptrs,
    global const ulong*  restrict ab_save_ptrs,
    global const int4*   restrict meta,
    const int Hk,
    const int Hv,
    const int ab_stride
) {
    const int hv   = (int)get_group_id(0);
    const int sidx = (int)get_group_id(2);
    const int lid  = (int)get_local_id(0);
    const int sg   = lid >> 4;
    const int lane = lid & 15;

    const int4 mt     = meta[sidx];
    const int pos0    = mt.y;
    const int n_commit = mt.z;
    if (n_commit <= 0) return;

    const int gqa   = Hv / Hk;
    const int hk    = hv / gqa;
    const int q_dim = Hk * 128;
    const int c_qkv = 2 * q_dim + Hv * 128;
    const int v0    = sg * 4;

    local float k_slm[128];
    local float v_slm[128];

    global ushort*       conv_ring = (global ushort*)(ulong)ring_ptrs[sidx];
    global ushort*       S_state   = (global ushort*)(ulong)state_ptrs[sidx];
    global const ushort* raw_save  = (global const ushort*)(ulong)raw_save_ptrs[sidx];
    global const ushort* ab_save   = (global const ushort*)(ulong)ab_save_ptrs[sidx];

    global ushort* sp0 = S_state + ((long)hv * 128 + v0 + 0) * 128;
    global ushort* sp1 = S_state + ((long)hv * 128 + v0 + 1) * 128;
    global ushort* sp2 = S_state + ((long)hv * 128 + v0 + 2) * 128;
    global ushort* sp3 = S_state + ((long)hv * 128 + v0 + 3) * 128;
    float8 s0 = ms_bf16_to_f32_8(intel_sub_group_block_read_us8(sp0));
    float8 s1 = ms_bf16_to_f32_8(intel_sub_group_block_read_us8(sp1));
    float8 s2 = ms_bf16_to_f32_8(intel_sub_group_block_read_us8(sp2));
    float8 s3 = ms_bf16_to_f32_8(intel_sub_group_block_read_us8(sp3));
    const float a_exp = exp(A_log[hv]);
    const float dt_b  = dt_bias[hv];
    const int ring_write_start = (n_commit > 3) ? (n_commit - 3) : 0;

    ushort r3 = 0u, r2 = 0u, r1 = 0u;
    int grp = 0, d = 0, c = 0, cbase = 0;
    if (lid < 384) {
        grp   = lid >> 7;
        d     = lid & 127;
        c     = (grp == 0) ? (hk * 128 + d)
              : (grp == 1) ? (q_dim + hk * 128 + d)
                           : (2 * q_dim + hv * 128 + d);
        cbase = c - lane;
        if (pos0 >= 3) r3 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 3) & 15) * c_qkv + cbase);
        if (pos0 >= 2) r2 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 2) & 15) * c_qkv + cbase);
        if (pos0 >= 1) r1 = intel_sub_group_block_read_us(conv_ring + (long)((pos0 - 1) & 15) * c_qkv + cbase);
    }

    for (int t = 0; t < n_commit; ++t) {
        global const ushort* ab_row = ab_save + (long)t * ab_stride;
        const float a_val = ms_bf16_to_f32(ab_row[hv]);
        const float b_val = ms_bf16_to_f32(ab_row[Hv + hv]);
        if (lid < 384) {
            ushort cur_b = intel_sub_group_block_read_us(raw_save + (long)t * c_qkv + cbase);
            if (t >= ring_write_start && (grp == 2 || (hv % gqa) == 0)) {
                intel_sub_group_block_write_us(conv_ring + (long)((pos0 + t) & 15) * c_qkv + cbase, cur_b);
            }
            if (grp != 0) {
                ushort4 w4 = ((global const ushort4*)conv_w)[c];
                float acc = ms_bf16_to_f32(w4.x) * ms_bf16_to_f32(r3);
                acc = fma(ms_bf16_to_f32(w4.y), ms_bf16_to_f32(r2), acc);
                acc = fma(ms_bf16_to_f32(w4.z), ms_bf16_to_f32(r1), acc);
                acc = fma(ms_bf16_to_f32(w4.w), ms_bf16_to_f32(cur_b), acc);
                float y = acc / (1.0f + exp(-acc));
                float yb_f = ms_bf16_to_f32(ms_f32_to_bf16(y));
                if (grp == 1) k_slm[d] = yb_f;
                else          v_slm[d] = yb_f;
            }
            r3 = r2;
            r2 = r1;
            r1 = cur_b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 kv = (float8)(
            k_slm[0 * 16 + lane], k_slm[1 * 16 + lane], k_slm[2 * 16 + lane], k_slm[3 * 16 + lane],
            k_slm[4 * 16 + lane], k_slm[5 * 16 + lane], k_slm[6 * 16 + lane], k_slm[7 * 16 + lane]
        );
        float k_sq = sub_group_reduce_add(ms_dot8(kv, kv));
        kv *= rsqrt(k_sq + 1e-6f);

        float x_a  = a_val + dt_b;
        float sp_v = (x_a <= 20.0f) ? log(1.0f + exp(x_a)) : x_a;
        float dec  = exp(-a_exp * sp_v);
        float bet  = 1.0f / (1.0f + exp(-b_val));

        float vv0 = v_slm[v0 + 0];
        float vv1 = v_slm[v0 + 1];
        float vv2 = v_slm[v0 + 2];
        float vv3 = v_slm[v0 + 3];

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        float m0 = sub_group_reduce_add(ms_dot8(s0, kv));
        float m1 = sub_group_reduce_add(ms_dot8(s1, kv));
        float m2 = sub_group_reduce_add(ms_dot8(s2, kv));
        float m3 = sub_group_reduce_add(ms_dot8(s3, kv));
        s0 = fma((float8)((vv0 - m0) * bet), kv, s0);
        s1 = fma((float8)((vv1 - m1) * bet), kv, s1);
        s2 = fma((float8)((vv2 - m2) * bet), kv, s2);
        s3 = fma((float8)((vv3 - m3) * bet), kv, s3);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    intel_sub_group_block_write_us8(sp0, intel_convert_bfloat168_as_ushort8(s0));
    intel_sub_group_block_write_us8(sp1, intel_convert_bfloat168_as_ushort8(s1));
    intel_sub_group_block_write_us8(sp2, intel_convert_bfloat168_as_ushort8(s2));
    intel_sub_group_block_write_us8(sp3, intel_convert_bfloat168_as_ushort8(s3));
}

#if defined(XE_TARGET_DG2)
#define DG2_LMH_SG8_MS
#include "dg2_lmh_sg8.h"
#endif
