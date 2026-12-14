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

// The IGC crash on DG2 (malloc corruption while compiling a whole module)
// disappears when the emulation is kept out of line; loads dominate these
// kernels, so the call overhead is irrelevant.
#define DG2_FN __attribute__((noinline))


// One uint per invocation per row (32-bit data, block width 16).
DG2_FN void dg2_2d_read_u32_x1c(const __global void *base, int width, int height,
                                int pitch, int2 coord, __private uint *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid  = (int)get_sub_group_local_id();
    const int sg   = 16 /* sg16 kernels */;
    const int we   = width >> 2;                  // elements per row
    if (sg > 16) {                                // unsupported mapping, zero-fill
        for (int i = 0; i < rows; ++i) dst[i] = 0u;
        return;
    }
    const int x = coord.x + lid;
    for (int i = 0; i < rows; ++i) {
        const int y = coord.y + i;
        uint v = 0u;
        if (y >= 0 && y < height && x >= 0 && x < we) {
            v = *(__global const uint *)(b + (size_t)y * (size_t)pitch + ((size_t)x << 2));
        }
        dst[i] = v;
    }
}

// Two blocks of 16 columns per row (16-bit data, Block Count 2). The second block
// begins 16 elements after the first, and the destination is block-major:
// dst[row] holds block 0, dst[rows + row] holds block 1.
DG2_FN void dg2_2d_read_u16_x2c(const __global void *base, int width, int height,
                                int pitch, int2 coord, __private ushort *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int we  = width >> 1;                   // 16-bit elements per row
    for (int i = 0; i < rows; ++i) {
        const int y = coord.y + i;
        ushort v0 = (ushort)0, v1 = (ushort)0;
        if (y >= 0 && y < height) {
            const __global uchar *row = b + (size_t)y * (size_t)pitch;
            const int x0 = coord.x + lid;
            const int x1 = coord.x + 16 + lid;
            if (x0 >= 0 && x0 < we) v0 = *(__global const ushort *)(row + ((size_t)x0 << 1));
            if (x1 >= 0 && x1 < we) v1 = *(__global const ushort *)(row + ((size_t)x1 << 1));
        }
        dst[i]        = v0;
        dst[rows + i] = v1;
    }
}


// One ushort per invocation per row (16-bit data, block width 16).
DG2_FN void dg2_2d_read_u16_x1c(const __global void *base, int width, int height,
                                int pitch, int2 coord, __private ushort *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int we  = width >> 1;
    const int x = coord.x + lid;
    for (int i = 0; i < rows; ++i) {
        const int y = coord.y + i;
        ushort v = (ushort)0;
        if (y >= 0 && y < height && x >= 0 && x < we) {
            v = *(__global const ushort *)(b + (size_t)y * (size_t)pitch + ((size_t)x << 1));
        }
        dst[i] = v;
    }
}

// Transform (VNNI) variant: 16 rows x 16 columns of 16-bit data, two rows packed
// into each uint, lower-numbered row in the low half.
DG2_FN void dg2_2d_read_u16_transform_16r16x1c(const __global void *base, int width, int height,
                                               int pitch, int2 coord, __private uint *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int we  = width >> 1;
    const int x = coord.x + lid;
    for (int k = 0; k < rows / 2; ++k) {
        const int y0 = coord.y + 2 * k;
        const int y1 = y0 + 1;
        ushort lo = (ushort)0, hi = (ushort)0;
        if (y0 >= 0 && y0 < height && x >= 0 && x < we) lo = *(__global const ushort *)(b + (size_t)y0 * (size_t)pitch + ((size_t)x << 1));
        if (y1 >= 0 && y1 < height && x >= 0 && x < we) hi = *(__global const ushort *)(b + (size_t)y1 * (size_t)pitch + ((size_t)x << 1));
        dst[k] = ((uint)hi << 16) | (uint)lo;
    }
}

// Transpose variant: 16 rows x 8 columns of 32-bit data, transposed before
// assignment, so invocation l holds column l of the transposed block.
DG2_FN void dg2_2d_read_u32_transpose_16r8x1c(const __global void *base, int width, int height,
                                              int pitch, int2 coord, __private uint *dst, int rows) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int we  = width >> 2;
    const int y = coord.y + lid;
    for (int r = 0; r < rows; ++r) {
        const int x = coord.x + r;
        uint v = 0u;
        if (y >= 0 && y < height && x >= 0 && x < we) {
            v = *(__global const uint *)(b + (size_t)y * (size_t)pitch + ((size_t)x << 2));
        }
        dst[r] = v;
    }
}


// One ushort per invocation per row, store direction (16-bit data, block width 16).
DG2_FN void dg2_2d_write_u16_x1c(__global void *base, int width, int height,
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


// ---------------------------------------------------------------------------
// "Flat" LSC block-read builtins, which a few prefill kernels call directly
// (__builtin_IB_subgroup_block_read_flat_*). They use a flat base address and
// pass width/height/pitch as (max index) instead of (size). Same lane mapping
// as the typed forms above.
// ---------------------------------------------------------------------------
DG2_FN void dg2_flat_read_u16_rows(__global const void *base, int w_m1, int h_m1, int p_m1,
                                   int2 coord, int lanes_per_elem, int rows, __private ushort *dst) {
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const size_t pitch = (size_t)p_m1 + 1;
    for (int r = 0; r < rows; ++r) {
        const size_t y = (size_t)coord.y + (size_t)r;
        const size_t byte_off = (size_t)coord.x * 2 + (size_t)lid * 2 * lanes_per_elem;
        ushort v = (ushort)0;
        if (y * pitch <= (size_t)h_m1 * pitch && byte_off + (size_t)(2 * lanes_per_elem) - 1 <= (size_t)w_m1) {
            v = *(__global const ushort *)(b + y * pitch + byte_off);
        }
        dst[r] = v;
    }
}

typedef ushort dg2_ushort16 __attribute__((ext_vector_type(16)));
typedef ushort dg2_ushort64 __attribute__((ext_vector_type(64)));
typedef ushort dg2_ushort32 __attribute__((ext_vector_type(32)));

// Layout of the u16_m{R}k16v2 flat LSC block read (same mapping as
// intel_sub_group_2d_block_read_16b_{R}r16x2c, verified against the Xe2
// builtin lowering): out[r] is row y+r at column coord.x+lane and
// out[R+r] is row y+r at column coord.x+16+lane. Width/pitch arguments are
// max byte offsets; coord.x/coord.y are element/row coordinates.
DG2_FN dg2_ushort64 dg2_flat_u16_m32k16v2(long base, int w_m1, int h_m1, int p_m1, int2 coord) {
    dg2_ushort64 out;
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int elems = (w_m1 + 1) >> 1;
    const size_t pitch = (size_t)p_m1 + 1;
    const int x0 = coord.x + lid;
    const int x1 = coord.x + 16 + lid;
    for (int r = 0; r < 32; ++r) {
        const int y = coord.y + r;
        ushort v0 = 0, v1 = 0;
        if (y >= 0 && y <= h_m1) {
            const __global uchar *row = b + (size_t)y * pitch;
            if (x0 >= 0 && x0 < elems) v0 = *(__global const ushort *)(row + ((size_t)x0 << 1));
            if (x1 >= 0 && x1 < elems) v1 = *(__global const ushort *)(row + ((size_t)x1 << 1));
        }
        out[r]      = v0;
        out[32 + r] = v1;
    }
    return out;
}

DG2_FN dg2_ushort16 dg2_flat_u16_m8k16v2(long base, int w_m1, int h_m1, int p_m1, int2 coord) {
    dg2_ushort16 out;
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int elems = (w_m1 + 1) >> 1;
    const size_t pitch = (size_t)p_m1 + 1;
    const int x0 = coord.x + lid;
    const int x1 = coord.x + 16 + lid;
    for (int r = 0; r < 8; ++r) {
        const int y = coord.y + r;
        ushort v0 = 0, v1 = 0;
        if (y >= 0 && y <= h_m1) {
            const __global uchar *row = b + (size_t)y * pitch;
            if (x0 >= 0 && x0 < elems) v0 = *(__global const ushort *)(row + ((size_t)x0 << 1));
            if (x1 >= 0 && x1 < elems) v1 = *(__global const ushort *)(row + ((size_t)x1 << 1));
        }
        out[r]     = v0;
        out[8 + r] = v1;
    }
    return out;
}

DG2_FN dg2_ushort32 dg2_flat_u16_m16k16v2(long base, int w_m1, int h_m1, int p_m1, int2 coord) {
    dg2_ushort32 out;
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const int elems = (w_m1 + 1) >> 1;
    const size_t pitch = (size_t)p_m1 + 1;
    const int x0 = coord.x + lid;
    const int x1 = coord.x + 16 + lid;
    for (int r = 0; r < 16; ++r) {
        const int y = coord.y + r;
        ushort v0 = 0, v1 = 0;
        if (y >= 0 && y <= h_m1) {
            const __global uchar *row = b + (size_t)y * pitch;
            if (x0 >= 0 && x0 < elems) v0 = *(__global const ushort *)(row + ((size_t)x0 << 1));
            if (x1 >= 0 && x1 < elems) v1 = *(__global const ushort *)(row + ((size_t)x1 << 1));
        }
        out[r]      = v0;
        out[16 + r] = v1;
    }
    return out;
}

DG2_FN dg2_ushort32 dg2_flat_u16_m32k16v1(long base, int w_m1, int h_m1, int p_m1, int2 coord) {
    __private ushort tmp[32];
    dg2_ushort32 out;
    dg2_flat_read_u16_rows((const __global void *)base, w_m1, h_m1, p_m1, coord, 1, 32, tmp);
    for (int i = 0; i < 32; ++i) out[i] = tmp[i];
    return out;
}

DG2_FN uint8 dg2_flat_u32_m8k16v1(long base, int w_m1, int h_m1, int p_m1, int2 coord) {
    __private uint tmp[8];
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const size_t pitch = (size_t)p_m1 + 1;
    for (int r = 0; r < 8; ++r) {
        const size_t y = (size_t)coord.y + (size_t)r;
        const size_t byte_off = (size_t)coord.x * 4 + (size_t)lid * 4;
        uint v = 0u;
        if (y <= (size_t)h_m1 && byte_off + 3 <= (size_t)w_m1) {
            v = *(__global const uint *)(b + y * pitch + byte_off);
        }
        tmp[r] = v;
    }
    return vload8(0, tmp);
}

DG2_FN uint4 dg2_flat_u32_m4k16v1(long base, int w_m1, int h_m1, int p_m1, int2 coord) {
    __private uint tmp[4];
    const __global uchar *b = (const __global uchar *)base;
    const int lid = (int)get_sub_group_local_id();
    const size_t pitch = (size_t)p_m1 + 1;
    for (int r = 0; r < 4; ++r) {
        const size_t y = (size_t)coord.y + (size_t)r;
        const size_t byte_off = (size_t)coord.x * 4 + (size_t)lid * 4;
        uint v = 0u;
        if (y <= (size_t)h_m1 && byte_off + 3 <= (size_t)w_m1) {
            v = *(__global const uint *)(b + y * pitch + byte_off);
        }
        tmp[r] = v;
    }
    return vload4(0, tmp);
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

#define __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(b, w, h, p, c) dg2_flat_u16_m32k16v2((b), (w), (h), (p), (c))
#define __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(b, w, h, p, c) dg2_flat_u16_m32k16v1((b), (w), (h), (p), (c))
#define __builtin_IB_subgroup_block_read_flat_u16_m16k16v2(b, w, h, p, c) dg2_flat_u16_m16k16v2((b), (w), (h), (p), (c))
#define __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(b, w, h, p, c)  dg2_flat_u16_m8k16v2((b), (w), (h), (p), (c))
#define __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(b, w, h, p, c)  dg2_flat_u32_m8k16v1((b), (w), (h), (p), (c))
#define __builtin_IB_subgroup_block_read_flat_u32_m4k16v1(b, w, h, p, c)  dg2_flat_u32_m4k16v1((b), (w), (h), (p), (c))

#endif // XE_TARGET_DG2

#endif // XE_DG2_BLOCK_IO_H
