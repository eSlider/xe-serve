// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe1 (Arc A770, A770M, A750, A580) replacement for the
// cl_intel_subgroup_2d_block_io builtins. Xe1 hardware has no LSC 2-D block
// reads, so the builtins do not exist for the acm_g10 target; this header
// emulates them with per-lane loads.
//
// The data-to-invocation mapping follows SPV_INTEL_2d_block_io:
//   - the block width is padded to the next power of two (in elements),
//   - if the padded width equals the subgroup size, each invocation reads one
//     element per row,
//   - if the padded width is larger, each invocation reads padded_width /
//     subgroup_size consecutive elements per row,
//   - out-of-bounds elements read as zero.
// All call sites in this tree are subgroup-16 kernels with a block width of 16
// or 32 elements, i.e. the "equal" and "one element group per invocation" cases.
// Only those are implemented; anything else trips the guard below.
//
// Loads are plain per-lane reads instead of intel_sub_group_block_read so that
// out-of-bounds lanes can be zeroed without violating the block operation's
// uniform-pointer requirement. The lanes of one row still touch consecutive
// addresses, so the accesses coalesce the same way.

#ifndef XE_DG2_BLOCK_IO_H
#define XE_DG2_BLOCK_IO_H

#if defined(XE_TARGET_DG2)

// One uint per invocation per row (32-bit data, block width 16).
inline void dg2_2d_read_u32_x1c(const __global void *base, int width, int height,
                                int pitch, int2 coord, __private uint *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid  = (int)get_sub_group_local_id();
    const int sg   = (int)get_sub_group_size();
    const int we   = width >> 2;                  // elements per row
    if (sg > 16) {                                // unsupported mapping, zero-fill
        for (int i = 0; i < rows; ++i) dst[i] = 0u;
        return;
    }
    const int x = coord.x + lid;
    for (int i = 0; i < rows; ++i) {
        const int y = coord.y + i;
        uint v = 0u;
        if (y >= 0 && y < height && x < we) {
            v = *(__global const uint *)(b + (size_t)y * (size_t)pitch + ((size_t)x << 2));
        }
        dst[i] = v;
    }
}

// Two ushorts (one uint) per invocation per row (16-bit data, block width 32).
inline void dg2_2d_read_u16_x2c(const __global void *base, int width, int height,
                                int pitch, int2 coord, __private ushort *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int sg  = (int)get_sub_group_size();
    const int we  = width >> 1;                   // 16-bit elements per row
    if (sg > 16) {
        for (int i = 0; i < rows * 2; ++i) dst[i] = (ushort)0;
        return;
    }
    const int xu = (coord.x >> 1) + lid;          // uint index (2 elements each)
    for (int i = 0; i < rows; ++i) {
        const int y = coord.y + i;
        uint v = 0u;
        if (y >= 0 && y < height && xu * 2 + 1 < we) {
            v = *(__global const uint *)(b + (size_t)y * (size_t)pitch + ((size_t)xu << 2));
        }
        dst[2 * i]     = (ushort)(v & 0xFFFFu);
        dst[2 * i + 1] = (ushort)(v >> 16);
    }
}


// One ushort per invocation per row (16-bit data, block width 16).
inline void dg2_2d_read_u16_x1c(const __global void *base, int width, int height,
                                int pitch, int2 coord, __private ushort *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int we  = width >> 1;
    const int x = coord.x + lid;
    for (int i = 0; i < rows; ++i) {
        const int y = coord.y + i;
        ushort v = (ushort)0;
        if (y >= 0 && y < height && x < we) {
            v = *(__global const ushort *)(b + (size_t)y * (size_t)pitch + ((size_t)x << 1));
        }
        dst[i] = v;
    }
}

// Transform (VNNI) variant: 16 rows x 16 columns of 16-bit data, two rows packed
// into each uint, lower-numbered row in the low half.
inline void dg2_2d_read_u16_transform_16r16x1c(const __global void *base, int width, int height,
                                               int pitch, int2 coord, __private uint *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int we  = width >> 1;
    const int x = coord.x + lid;
    for (int k = 0; k < rows / 2; ++k) {
        const int y0 = coord.y + 2 * k;
        const int y1 = y0 + 1;
        ushort lo = (ushort)0, hi = (ushort)0;
        if (y0 >= 0 && y0 < height && x < we) lo = *(__global const ushort *)(b + (size_t)y0 * (size_t)pitch + ((size_t)x << 1));
        if (y1 >= 0 && y1 < height && x < we) hi = *(__global const ushort *)(b + (size_t)y1 * (size_t)pitch + ((size_t)x << 1));
        dst[k] = ((uint)hi << 16) | (uint)lo;
    }
}

// Transpose variant: 16 rows x 8 columns of 32-bit data, transposed before
// assignment, so invocation l holds column l of the transposed block.
inline void dg2_2d_read_u32_transpose_16r8x1c(const __global void *base, int width, int height,
                                              int pitch, int2 coord, __private uint *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int we  = width >> 2;
    const int y = coord.y + lid;
    for (int r = 0; r < rows; ++r) {
        const int x = coord.x + r;
        uint v = 0u;
        if (y >= 0 && y < height && x < we) {
            v = *(__global const uint *)(b + (size_t)y * (size_t)pitch + ((size_t)x << 2));
        }
        dst[r] = v;
    }
}


// One ushort per invocation per row, store direction (16-bit data, block width 16).
inline void dg2_2d_write_u16_x1c(__global void *base, int width, int height,
                                 int pitch, int2 coord, const __private ushort *src, int rows) {
    __global uchar *b = (__global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int we  = width >> 1;
    const int x = coord.x + lid;
    if (x >= we) return;
    for (int i = 0; i < rows; ++i) {
        const int y = coord.y + i;
        if (y >= 0 && y < height) {
            *(__global ushort *)(b + (size_t)y * (size_t)pitch + ((size_t)x << 1)) = src[i];
        }
    }
}

// Macro shims so the kernel sources keep writing the builtin names.
#define intel_sub_group_2d_block_read_32b_1r16x1c(p, w, h, pitch, c, d)  dg2_2d_read_u32_x1c((p), (w), (h), (pitch), (c), (d),  1)
#define intel_sub_group_2d_block_read_32b_2r16x1c(p, w, h, pitch, c, d)  dg2_2d_read_u32_x1c((p), (w), (h), (pitch), (c), (d),  2)
#define intel_sub_group_2d_block_read_32b_4r16x1c(p, w, h, pitch, c, d)  dg2_2d_read_u32_x1c((p), (w), (h), (pitch), (c), (d),  4)
#define intel_sub_group_2d_block_read_32b_8r16x1c(p, w, h, pitch, c, d)  dg2_2d_read_u32_x1c((p), (w), (h), (pitch), (c), (d),  8)
#define intel_sub_group_2d_block_read_32b_16r16x1c(p, w, h, pitch, c, d) dg2_2d_read_u32_x1c((p), (w), (h), (pitch), (c), (d), 16)

#define intel_sub_group_2d_block_read_16b_1r16x2c(p, w, h, pitch, c, d)  dg2_2d_read_u16_x2c((p), (w), (h), (pitch), (c), (d),  1)
#define intel_sub_group_2d_block_read_16b_2r16x2c(p, w, h, pitch, c, d)  dg2_2d_read_u16_x2c((p), (w), (h), (pitch), (c), (d),  2)
#define intel_sub_group_2d_block_read_16b_4r16x2c(p, w, h, pitch, c, d)  dg2_2d_read_u16_x2c((p), (w), (h), (pitch), (c), (d),  4)
#define intel_sub_group_2d_block_read_16b_8r16x2c(p, w, h, pitch, c, d)  dg2_2d_read_u16_x2c((p), (w), (h), (pitch), (c), (d),  8)
#define intel_sub_group_2d_block_read_16b_16r16x2c(p, w, h, pitch, c, d) dg2_2d_read_u16_x2c((p), (w), (h), (pitch), (c), (d), 16)
#define intel_sub_group_2d_block_read_16b_32r16x2c(p, w, h, pitch, c, d) dg2_2d_read_u16_x2c((p), (w), (h), (pitch), (c), (d), 32)

#define intel_sub_group_2d_block_read_16b_2r16x1c(p, w, h, pitch, c, d)  dg2_2d_read_u16_x1c((p), (w), (h), (pitch), (c), (d),  2)
#define intel_sub_group_2d_block_read_16b_8r16x1c(p, w, h, pitch, c, d)  dg2_2d_read_u16_x1c((p), (w), (h), (pitch), (c), (d),  8)
#define intel_sub_group_2d_block_read_16b_16r16x1c(p, w, h, pitch, c, d) dg2_2d_read_u16_x1c((p), (w), (h), (pitch), (c), (d), 16)
#define intel_sub_group_2d_block_read_transform_16b_16r16x1c(p, w, h, pitch, c, d) dg2_2d_read_u16_transform_16r16x1c((p), (w), (h), (pitch), (c), (d), 16)
#define intel_sub_group_2d_block_read_transpose_32b_16r8x1c(p, w, h, pitch, c, d)  dg2_2d_read_u32_transpose_16r8x1c((p), (w), (h), (pitch), (c), (d),  8)

// Prefetch is a cache hint with no effect on results; the DG2 path simply skips it.
#define intel_sub_group_2d_block_prefetch_16b_8r16x1c(p, w, h, pitch, c)  ((void)0)
#define intel_sub_group_2d_block_prefetch_16b_16r16x1c(p, w, h, pitch, c) ((void)0)
#define intel_sub_group_2d_block_prefetch_16b_8r16x2c(p, w, h, pitch, c)  ((void)0)
#define intel_sub_group_2d_block_prefetch_16b_16r16x2c(p, w, h, pitch, c) ((void)0)
#define intel_sub_group_2d_block_prefetch_16b_32r16x2c(p, w, h, pitch, c) ((void)0)
#define intel_sub_group_2d_block_prefetch_32b_8r16x1c(p, w, h, pitch, c)  ((void)0)
#define intel_sub_group_2d_block_prefetch_32b_16r16x1c(p, w, h, pitch, c) ((void)0)

#define intel_sub_group_2d_block_write_16b_8r16x1c(p, w, h, pitch, c, v) dg2_2d_write_u16_x1c((p), (w), (h), (pitch), (c), (v), 8)

#endif // XE_TARGET_DG2

#endif // XE_DG2_BLOCK_IO_H
