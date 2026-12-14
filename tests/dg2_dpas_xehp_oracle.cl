// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 (Xe-HPG) DPAS numeric oracle for the XeHP/SG8 overloads.
//
// The Xe2 overloads take a `short`/`short8` A operand and are dropped by IGC on
// DG2. The XeHP overloads take an `int` (two bf16/fp16) or `int8` (eight int
// with 16 bf16/fp16) A operand; IGC emits real `dpas.8x1` / `dpas.8x8` for
// those even in a 16-wide reqd_sub_group_size kernel. These kernels exercise
// M=1 and M=8 for bf16 and fp16 in SG8 and SG16 kernels, plus int8 k32 in SG8
// and SG16.
//
// Run via tests/dg2_dpas_xehp_oracle.sh (A770M only, Docker).

#ifndef XE_TARGET_DG2
#error "this oracle only builds for the DG2 target (-DXE_TARGET_DG2)"
#endif

#define REQ_SG8  __attribute__((intel_reqd_sub_group_size(8)))
#define REQ_SG16 __attribute__((intel_reqd_sub_group_size(16)))

kernel void x_info(global int* out) {
    const int gid = (int)get_global_id(0);
    out[5 * gid + 0] = (int)get_sub_group_size();
    out[5 * gid + 1] = (int)get_num_sub_groups();
    out[5 * gid + 2] = (int)get_enqueued_local_size(0);
    out[5 * gid + 3] = (int)get_sub_group_id();
    out[5 * gid + 4] = (int)get_sub_group_local_id();
}

// ---- bf16 XeHP overloads ---------------------------------------------------

#define DEF_BF16_M1(NAME, ATTR)                                                                  \
ATTR kernel void NAME(global const int* A, global const int* B,                              \
                      global const float* C0, global float* C)                              \
{                                                                                            \
    const int lane = (int)get_sub_group_local_id();                                          \
    const int av = A[lane];                                                                  \
    const int8 bv = as_int8(vload8(0, B + 8 * lane));                                        \
    const float acc = C0[lane];                                                              \
    C[lane] = intel_sub_group_bf16_bf16_matrix_mad_k16(av, bv, acc);                         \
}

#define DEF_BF16_M8(NAME, ATTR)                                                                  \
ATTR kernel void NAME(global const int* A, global const int* B,                              \
                      global const float* C0, global float* C)                              \
{                                                                                            \
    const int lane = (int)get_sub_group_local_id();                                          \
    const int8 av = as_int8(vload8(0, A + 8 * lane));                                        \
    const int8 bv = as_int8(vload8(0, B + 8 * lane));                                        \
    const float8 acc = vload8(0, C0 + 8 * lane);                                             \
    const float8 r = intel_sub_group_bf16_bf16_matrix_mad_k16(av, bv, acc);                  \
    vstore8(r, 0, C + 8 * lane);                                                             \
}

DEF_BF16_M1(x_bf16_m1_sg8, REQ_SG8)
DEF_BF16_M1(x_bf16_m1_sg16, REQ_SG16)
DEF_BF16_M8(x_bf16_m8_sg8, REQ_SG8)
DEF_BF16_M8(x_bf16_m8_sg16, REQ_SG16)

// ---- fp16 XeHP overloads ---------------------------------------------------

#define DEF_F16_M1(NAME, ATTR)                                                                  \
ATTR kernel void NAME(global const int* A, global const int* B,                              \
                      global const float* C0, global float* C)                              \
{                                                                                            \
    const int lane = (int)get_sub_group_local_id();                                          \
    const int av = A[lane];                                                                  \
    const int8 bv = as_int8(vload8(0, B + 8 * lane));                                        \
    const float acc = C0[lane];                                                              \
    C[lane] = intel_sub_group_f16_f16_matrix_mad_k16(av, bv, acc);                           \
}

#define DEF_F16_M8(NAME, ATTR)                                                                  \
ATTR kernel void NAME(global const int* A, global const int* B,                              \
                      global const float* C0, global float* C)                              \
{                                                                                            \
    const int lane = (int)get_sub_group_local_id();                                          \
    const int8 av = as_int8(vload8(0, A + 8 * lane));                                        \
    const int8 bv = as_int8(vload8(0, B + 8 * lane));                                        \
    const float8 acc = vload8(0, C0 + 8 * lane);                                             \
    const float8 r = intel_sub_group_f16_f16_matrix_mad_k16(av, bv, acc);                    \
    vstore8(r, 0, C + 8 * lane);                                                             \
}

DEF_F16_M1(x_f16_m1_sg8, REQ_SG8)
DEF_F16_M1(x_f16_m1_sg16, REQ_SG16)
DEF_F16_M8(x_f16_m8_sg8, REQ_SG8)
DEF_F16_M8(x_f16_m8_sg16, REQ_SG16)

// ---- int8 k32 --------------------------------------------------------------

#define DEF_I8_M8(NAME, ATTR)                                                                   \
ATTR kernel void NAME(global const int* A, global const int* B,                              \
                      global const int* C0, global int* C)                                   \
{                                                                                            \
    const int lane = (int)get_sub_group_local_id();                                          \
    const int8 av = as_int8(vload8(0, A + 8 * lane));                                        \
    const int8 bv = as_int8(vload8(0, B + 8 * lane));                                        \
    const int8 acc = as_int8(vload8(0, C0 + 8 * lane));                                      \
    const int8 r = intel_sub_group_i8_i8_matrix_mad_k32(av, bv, acc);                        \
    vstore8(r, 0, C + 8 * lane);                                                             \
}

DEF_I8_M8(x_i8_m8_sg8, REQ_SG8)
DEF_I8_M8(x_i8_m8_sg16, REQ_SG16)
