// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe1 (Arc A770, A770M, A750, A580) FMA emulation for the Xe2
// sub-group-16 DPAS builtins.
//
// IGC drops the float (bf16/fp16) matrix_mad_k16 builtins for the acm_g10
// target and emits a single 8-wide dpas for the int8 matrix_mad_k32 builtin
// even inside a reqd_sub_group_size(16) kernel (see docs/DG2.md and
// docs/dg2-xehp-dpas-audit.md).  This header replaces the builtins with
// explicit FMA loops over the 16 sub-group lanes, preserving the SG16
// operand/result layout:
//
// 16-bit (bf16/fp16), M=1/4/8, N=16, K=16:
//   A lane l: short{1,4,8} a, component m = A[row m, k=l] (16-bit float)
//   B lane c: int8 b, word w low/high 16-bit = B[k=2w, c], B[k=2w+1, c]
//   C lane c: float{1,4,8}, component m = acc[m] + sum_k A[m, k] * B[k, c]
//
// int8, M=8, N=16, K=32:
//   A lane l: short8 a, component m low byte = A[row m, k=2l],
//             high byte = A[row m, k=2l+1]
//   B lane c: int8 b, word w byte j = B[k=4w+j, c]
//   C lane c: int8, component m = acc[m] + sum_k A[m, k] * B[k, c]
//
// Hardware DPAS on Xe2 has N=16 columns in a 16-wide sub-group, so lane c is
// output column c and the K dimension is spread over the 16 lanes.  The
// emulation is noinline to keep the modules' code size and register pressure
// under control (a single M=8 k16 mad expands to 128 FMAs per lane).

#ifndef XE_DG2_DPAS_H
#define XE_DG2_DPAS_H

// A module whose DG2 kernels use native SG8 XeHP DPAS overloads (the
// `int`/`int8` A-operand forms) can define XE_DG2_NO_DPAS_SHIM before
// including this header to opt out of the SG16 FMA emulation macros.
#if defined(XE_TARGET_DG2) && !defined(XE_DG2_NO_DPAS_SHIM)

#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define DG2_DPAS_FN static inline __attribute__((overloadable, noinline))

// fp16 -> fp32 through integer bit manipulation so the header does not require
// cl_khr_fp16 in modules that only use the bf16/int8 overloads.
static inline float dg2_dpas_f16_to_f32(uint h) {
    const uint sign = (h & 0x8000u) << 16;
    const uint exp  = (h >> 10) & 0x1fu;
    uint mant = h & 0x3ffu;
    uint out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint s = 0u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                ++s;
            }
            out = sign | ((113u - s) << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(out);
}

static inline float dg2_dpas_bf16_to_f32(uint h) {
    return as_float((h & 0xffffu) << 16);
}

static inline int dg2_dpas_sext8(uint x) {
    const int v = (int)(x & 0xffu);
    return (v ^ 0x80) - 0x80;
}

// ---- 16-bit bf16/fp16 matrix_mad_k16: M=1, M=4, M=8 ------------------------

#define DG2_DPAS_DEFINE_16BIT(FN, TOF32)                                          \
DG2_DPAS_FN float FN(short a, int8 b, float c) {                                  \
    uint bw[8];                                                                   \
    vstore8(as_uint8(b), 0, bw);                                                  \
    const uint av = (uint)(ushort)a;                                              \
    float acc = c;                                                                \
    __attribute__((opencl_unroll_hint(1)))                                        \
    for (int k = 0; k < 16; ++k) {                                                \
        const uint qa = sub_group_broadcast(av, k);                               \
        const uint qb = (bw[k >> 1] >> ((k & 1) * 16)) & 0xffffu;                 \
        acc = fma(TOF32(qa), TOF32(qb), acc);                                     \
    }                                                                             \
    return acc;                                                                   \
}                                                                                 \
DG2_DPAS_FN float4 FN(short4 a, int8 b, float4 c) {                               \
    uint bw[8];                                                                   \
    vstore8(as_uint8(b), 0, bw);                                                  \
    uint ap[2];                                                                   \
    ap[0] = (uint)(ushort)a.s0 | ((uint)(ushort)a.s1 << 16);                      \
    ap[1] = (uint)(ushort)a.s2 | ((uint)(ushort)a.s3 << 16);                      \
    float acc[4];                                                                 \
    vstore4(c, 0, acc);                                                           \
    __attribute__((opencl_unroll_hint(1)))                                        \
    for (int k = 0; k < 16; ++k) {                                                \
        const uint qb = (bw[k >> 1] >> ((k & 1) * 16)) & 0xffffu;                 \
        const float bf = TOF32(qb);                                               \
        _Pragma("unroll")                                                         \
        for (int i = 0; i < 2; ++i) {                                             \
            const uint qa = sub_group_broadcast(ap[i], k);                        \
            acc[2 * i]     = fma(TOF32(qa & 0xffffu), bf, acc[2 * i]);            \
            acc[2 * i + 1] = fma(TOF32(qa >> 16),    bf, acc[2 * i + 1]);         \
        }                                                                         \
    }                                                                             \
    return vload4(0, acc);                                                        \
}                                                                                 \
DG2_DPAS_FN float8 FN(short8 a, int8 b, float8 c) {                               \
    uint bw[8];                                                                   \
    vstore8(as_uint8(b), 0, bw);                                                  \
    uint ap[4];                                                                   \
    _Pragma("unroll")                                                             \
    for (int i = 0; i < 4; ++i)                                                   \
        ap[i] = (uint)(ushort)a[2 * i] | ((uint)(ushort)a[2 * i + 1] << 16);      \
    float acc[8];                                                                 \
    vstore8(c, 0, acc);                                                           \
    __attribute__((opencl_unroll_hint(1)))                                        \
    for (int k = 0; k < 16; ++k) {                                                \
        const uint qb = (bw[k >> 1] >> ((k & 1) * 16)) & 0xffffu;                 \
        const float bf = TOF32(qb);                                               \
        _Pragma("unroll")                                                         \
        for (int i = 0; i < 4; ++i) {                                             \
            const uint qa = sub_group_broadcast(ap[i], k);                        \
            acc[2 * i]     = fma(TOF32(qa & 0xffffu), bf, acc[2 * i]);            \
            acc[2 * i + 1] = fma(TOF32(qa >> 16),    bf, acc[2 * i + 1]);         \
        }                                                                         \
    }                                                                             \
    return vload8(0, acc);                                                        \
}

// ---- 16-bit M=2 overload: short2 a, float2 c (added with the EXL3 kernels) -
#define DG2_DPAS_DEFINE_16BIT_M2(FN, TOF32)                                       \
DG2_DPAS_FN float2 FN(short2 a, int8 b, float2 c) {                               \
    uint bw[8];                                                                   \
    vstore8(as_uint8(b), 0, bw);                                                  \
    const uint av = (uint)(ushort)a.s0 | ((uint)(ushort)a.s1 << 16);              \
    float acc0 = c.s0, acc1 = c.s1;                                               \
    __attribute__((opencl_unroll_hint(1)))                                        \
    for (int k = 0; k < 16; ++k) {                                                \
        const uint qa = sub_group_broadcast(av, k);                               \
        const uint qb = (bw[k >> 1] >> ((k & 1) * 16)) & 0xffffu;                 \
        const float bf = TOF32(qb);                                               \
        acc0 = fma(TOF32(qa & 0xffffu), bf, acc0);                                \
        acc1 = fma(TOF32(qa >> 16),     bf, acc1);                                \
    }                                                                             \
    return (float2)(acc0, acc1);                                                  \
}

DG2_DPAS_DEFINE_16BIT(dg2_dpas_bf16_k16, dg2_dpas_bf16_to_f32)
DG2_DPAS_DEFINE_16BIT(dg2_dpas_f16_k16,  dg2_dpas_f16_to_f32)
DG2_DPAS_DEFINE_16BIT_M2(dg2_dpas_bf16_k16, dg2_dpas_bf16_to_f32)
DG2_DPAS_DEFINE_16BIT_M2(dg2_dpas_f16_k16,  dg2_dpas_f16_to_f32)

// ---- int8 matrix_mad_k32: M=8, N=16, K=32 ----------------------------------

DG2_DPAS_FN int8 dg2_dpas_i8_k32(short8 a, int8 b, int8 c) {
    uint bw[8];
    vstore8(as_uint8(b), 0, bw);
    uint ap[4];
    _Pragma("unroll")
    for (int i = 0; i < 4; ++i)
        ap[i] = (uint)(ushort)a[2 * i] | ((uint)(ushort)a[2 * i + 1] << 16);
    int acc[8];
    vstore8(c, 0, acc);
    __attribute__((opencl_unroll_hint(1)))
    for (int l = 0; l < 16; ++l) {
        const uint w = bw[l >> 1];
        const int shift = (l & 1) * 16;
        const int b0 = dg2_dpas_sext8(w >> shift);
        const int b1 = dg2_dpas_sext8(w >> (shift + 8));
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) {
            const uint qa = sub_group_broadcast(ap[i], l);
            const int a0 = dg2_dpas_sext8(qa);
            const int a1 = dg2_dpas_sext8(qa >> 8);
            const int a2 = dg2_dpas_sext8(qa >> 16);
            const int a3 = dg2_dpas_sext8(qa >> 24);
            acc[2 * i]     += a0 * b0 + a1 * b1;
            acc[2 * i + 1] += a2 * b0 + a3 * b1;
        }
    }
    return vload8(0, acc);
}

// ---- int8 x uint8 matrix_mad_k32: M=8, N=16, K=32 --------------------------
// Same layout as i8_i8 above, but the B bytes are unsigned (uint8 words).
DG2_DPAS_FN int8 dg2_dpas_i8_u8_k32(short8 a, uint8 b, int8 c) {
    uint bw[8];
    vstore8(b, 0, bw);
    uint ap[4];
    _Pragma("unroll")
    for (int i = 0; i < 4; ++i)
        ap[i] = (uint)(ushort)a[2 * i] | ((uint)(ushort)a[2 * i + 1] << 16);
    int acc[8];
    vstore8(c, 0, acc);
    __attribute__((opencl_unroll_hint(1)))
    for (int l = 0; l < 16; ++l) {
        const uint w = bw[l >> 1];
        const int shift = (l & 1) * 16;
        const int b0 = (int)((w >> shift) & 0xffu);
        const int b1 = (int)((w >> (shift + 8)) & 0xffu);
        _Pragma("unroll")
        for (int i = 0; i < 4; ++i) {
            const uint qa = sub_group_broadcast(ap[i], l);
            const int a0 = dg2_dpas_sext8(qa);
            const int a1 = dg2_dpas_sext8(qa >> 8);
            const int a2 = dg2_dpas_sext8(qa >> 16);
            const int a3 = dg2_dpas_sext8(qa >> 24);
            acc[2 * i]     += a0 * b0 + a1 * b1;
            acc[2 * i + 1] += a2 * b0 + a3 * b1;
        }
    }
    return vload8(0, acc);
}

// Macro shims so the kernel sources keep calling the Xe2 builtin names.
#define intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c) dg2_dpas_bf16_k16((a), (b), (c))
#define intel_sub_group_f16_f16_matrix_mad_k16(a, b, c)  dg2_dpas_f16_k16((a), (b), (c))
#define intel_sub_group_i8_i8_matrix_mad_k32(a, b, c)    dg2_dpas_i8_k32((a), (b), (c))
#define intel_sub_group_i8_u8_matrix_mad_k32(a, b, c)    dg2_dpas_i8_u8_k32((a), (b), (c))

#endif // XE_TARGET_DG2

#endif // XE_DG2_DPAS_H
