// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the DG2 2-D block IO emulation in kernels/dg2_block_io.h.
//
// Each kernel calls one builtin variant through the shim and writes what every
// lane received into a global buffer, in a fixed slot order
// (out[lane * SLOT + i]). tests/dg2_block_io_oracle_host.cpp fills the input with
// a unique value per element (v = y * 1000 + x) and compares every slot with a
// CPU model of the mapping in SPV_INTEL_2d_block_io:
//
//   * Block Width is padded to the next power of two (Block Height for the
//     transpose variant), padded elements read as zero;
//   * Block Count > 1 means several blocks per row, the next block beginning
//     immediately after the previous one; their results are stored block-major;
//   * if the padded width equals the subgroup size, invocation l gets column l
//     of every row; otherwise it gets a contiguous group of columns per row;
//   * the transform variant packs every two rows into one uint (low row low
//     half, VNNI layout);
//   * the transpose variant assigns block column c to transposed row c, so
//     invocation l reads the BlockWidth consecutive elements of original row l.
//
// Build/run: tests/dg2_block_io_oracle.sh

#if defined(XE_TARGET_DG2)
#include "dg2_block_io.h"
#else
#error "the oracle exercises the DG2 shim; build it with -DXE_TARGET_DG2"
#endif

#define ORACLE_ATTR __attribute__((intel_reqd_sub_group_size(16)))

// Plumbing canary: proves a dispatch reaches the device and the output copy back works.
ORACLE_ATTR
kernel void tcanary(__global uint *out32) {
    const int lane = (int)get_sub_group_local_id();
    out32[lane] = 0xCAFE0000u | (uint)lane;
}

// ---- 16-bit, x1c: one element per lane per row ------------------------------
ORACLE_ATTR
kernel void t16b_8r16x1c(__global const void *in, __global ushort *out, int width_b,
                         int height, int pitch_b, int cx, int cy) {
    ushort d[8];
    intel_sub_group_2d_block_read_16b_8r16x1c(in, width_b, height, pitch_b, (int2)(cx, cy), d);
    const int lane = (int)get_sub_group_local_id();
    for (int i = 0; i < 8; ++i) out[lane * 8 + i] = d[i];
}

ORACLE_ATTR
kernel void t16b_16r16x1c(__global const void *in, __global ushort *out, int width_b,
                          int height, int pitch_b, int cx, int cy) {
    ushort d[16];
    intel_sub_group_2d_block_read_16b_16r16x1c(in, width_b, height, pitch_b, (int2)(cx, cy), d);
    const int lane = (int)get_sub_group_local_id();
    for (int i = 0; i < 16; ++i) out[lane * 16 + i] = d[i];
}

// ---- 16-bit, x2c: two blocks of 16 columns per row -------------------------
ORACLE_ATTR
kernel void t16b_8r16x2c(__global const void *in, __global ushort *out, int width_b,
                         int height, int pitch_b, int cx, int cy) {
    ushort d[16];
    intel_sub_group_2d_block_read_16b_8r16x2c(in, width_b, height, pitch_b, (int2)(cx, cy), d);
    const int lane = (int)get_sub_group_local_id();
    for (int i = 0; i < 16; ++i) out[lane * 16 + i] = d[i];
}

ORACLE_ATTR
kernel void t16b_16r16x2c(__global const void *in, __global ushort *out, int width_b,
                          int height, int pitch_b, int cx, int cy) {
    ushort d[32];
    intel_sub_group_2d_block_read_16b_16r16x2c(in, width_b, height, pitch_b, (int2)(cx, cy), d);
    const int lane = (int)get_sub_group_local_id();
    for (int i = 0; i < 32; ++i) out[lane * 32 + i] = d[i];
}

ORACLE_ATTR
kernel void t16b_32r16x2c(__global const void *in, __global ushort *out, int width_b,
                          int height, int pitch_b, int cx, int cy) {
    ushort d[64];
    intel_sub_group_2d_block_read_16b_32r16x2c(in, width_b, height, pitch_b, (int2)(cx, cy), d);
    const int lane = (int)get_sub_group_local_id();
    for (int i = 0; i < 64; ++i) out[lane * 64 + i] = d[i];
}

// ---- 32-bit, x1c ------------------------------------------------------------
ORACLE_ATTR
kernel void t32b_8r16x1c(__global const void *in, __global uint *out32, int width_b,
                         int height, int pitch_b, int cx, int cy) {
    uint d[8];
    intel_sub_group_2d_block_read_32b_8r16x1c(in, width_b, height, pitch_b, (int2)(cx, cy), d);
    const int lane = (int)get_sub_group_local_id();
    for (int i = 0; i < 8; ++i) out32[lane * 8 + i] = d[i];
}

// ---- transform (VNNI) 16b, 16 rows -----------------------------------------
ORACLE_ATTR
kernel void t16b_transform_16r16x1c(__global const void *in, __global uint *out32, int width_b,
                                    int height, int pitch_b, int cx, int cy) {
    uint d[8];
    intel_sub_group_2d_block_read_transform_16b_16r16x1c(in, width_b, height, pitch_b, (int2)(cx, cy), d);
    const int lane = (int)get_sub_group_local_id();
    for (int i = 0; i < 8; ++i) out32[lane * 8 + i] = d[i];
}

// ---- transpose 32b, 16 rows x 8 columns ------------------------------------
ORACLE_ATTR
kernel void t32b_transpose_16r8x1c(__global const void *in, __global uint *out32, int width_b,
                                   int height, int pitch_b, int cx, int cy) {
    uint d[8];
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c(in, width_b, height, pitch_b, (int2)(cx, cy), d);
    const int lane = (int)get_sub_group_local_id();
    for (int i = 0; i < 8; ++i) out32[lane * 8 + i] = d[i];
}
