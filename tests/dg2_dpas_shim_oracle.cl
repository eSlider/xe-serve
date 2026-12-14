// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 SG16 DPAS FMA-emulation shim oracle (tests/dg2_dpas_shim_oracle_host.cpp).
//
// Every kernel is a reqd_sub_group_size(16) kernel calling the Xe2 builtin
// names, which kernels/dg2_dpas.h redirects to the FMA emulation on
// XE_TARGET_DG2. Operands are packed in the SG16 layout documented in that
// header and compared with a CPU model of the full matrix product.
//
// Run via tests/dg2_dpas_shim_oracle.sh (A770M only, Docker).

#ifndef XE_TARGET_DG2
#error "this oracle only builds for the DG2 target (-DXE_TARGET_DG2)"
#endif

#include "dg2_dpas.h"

#define REQ_SG16 __attribute__((intel_reqd_sub_group_size(16)))

REQ_SG16 kernel void s_info(global int* out) {
    const int gid = (int)get_global_id(0);
    out[5 * gid + 0] = (int)get_sub_group_size();
    out[5 * gid + 1] = (int)get_num_sub_groups();
    out[5 * gid + 2] = (int)get_enqueued_local_size(0);
    out[5 * gid + 3] = (int)get_sub_group_id();
    out[5 * gid + 4] = (int)get_sub_group_local_id();
}

// ---- 16-bit (bf16/fp16) M=1/4/8, N=16, K=16 --------------------------------

#define DEF_16_M1(NAME, FN)                                             \
REQ_SG16 kernel void NAME(global const ushort* A, global const uint* B, \
                          global const float* C0, global float* C) {    \
    const int lane = (int)get_sub_group_local_id();                     \
    const short a = as_short(A[lane]);                                  \
    const int8 b = as_int8(vload8(0, B + 8 * lane));                    \
    const float c = C0[lane];                                           \
    C[lane] = FN(a, b, c);                                              \
}

#define DEF_16_M4(NAME, FN)                                             \
REQ_SG16 kernel void NAME(global const ushort* A, global const uint* B, \
                          global const float* C0, global float* C) {    \
    const int lane = (int)get_sub_group_local_id();                     \
    const short4 a = as_short4(vload4(0, A + 4 * lane));                \
    const int8 b = as_int8(vload8(0, B + 8 * lane));                    \
    const float4 c = vload4(0, C0 + 4 * lane);                          \
    vstore4(FN(a, b, c), 0, C + 4 * lane);                              \
}

#define DEF_16_M8(NAME, FN)                                             \
REQ_SG16 kernel void NAME(global const ushort* A, global const uint* B, \
                          global const float* C0, global float* C) {    \
    const int lane = (int)get_sub_group_local_id();                     \
    const short8 a = as_short8(vload8(0, A + 8 * lane));                \
    const int8 b = as_int8(vload8(0, B + 8 * lane));                    \
    const float8 c = vload8(0, C0 + 8 * lane);                          \
    vstore8(FN(a, b, c), 0, C + 8 * lane);                              \
}

DEF_16_M1(s_bf16_m1, intel_sub_group_bf16_bf16_matrix_mad_k16)
DEF_16_M4(s_bf16_m4, intel_sub_group_bf16_bf16_matrix_mad_k16)
DEF_16_M8(s_bf16_m8, intel_sub_group_bf16_bf16_matrix_mad_k16)
DEF_16_M1(s_f16_m1,  intel_sub_group_f16_f16_matrix_mad_k16)
DEF_16_M4(s_f16_m4,  intel_sub_group_f16_f16_matrix_mad_k16)
DEF_16_M8(s_f16_m8,  intel_sub_group_f16_f16_matrix_mad_k16)

// ---- int8 k32 M=8, N=16, K=32 ----------------------------------------------

REQ_SG16 kernel void s_i8_m8(global const ushort* A, global const int* B,
                             global const int* C0, global int* C) {
    const int lane = (int)get_sub_group_local_id();
    const short8 a = as_short8(vload8(0, A + 8 * lane));
    const int8 b = vload8(0, B + 8 * lane);
    const int8 c = vload8(0, C0 + 8 * lane);
    vstore8(intel_sub_group_i8_i8_matrix_mad_k32(a, b, c), 0, C + 8 * lane);
}
