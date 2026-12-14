// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// XeBit3 (xebit3_g16_v1) 3-bit group-16 weight decoder for DG2 SG8 int8 DPAS.
//
// Adapted from the T2c prototype `adapted/xebit3_decode.h`, itself adapted from
// marfrit/arcint @ 5648aabf6ef3a4914e0b13dbc71f080103ae0944 (Apache-2.0; see
// NOTICE): the SG8 row-lane / 32-byte b-operand form of mul_mm_id_i8_sg8.cl.
// Modified for xe-serve: 3-bit Qwen4 XeBit3 path only, helpers prefixed `rs_`.
//
// Layout per output column n (column-major over N, K values in rows of 32 bits):
//   W[n,k] = d_row[n] * (code - 4) * u
//   q_pack[3K/32][N] u32: per 32-weight block j, rows 3j..3j+2 hold low 2 bits
//     of k=0..15, low 2 bits of k=16..31, and bit 2 of k=0..31.
//   u_pack[K/64][N] u16: nibble+1 group scales, two 16-groups per 32-block
//     (nibbles 0,1 for j even; 2,3 for j odd).
// Integer weight w_int = (code-4)*u stays in [-64,48], so it fits signed int8
// and feeds the XeBit3 SG8 i8 x i8 DPAS k32 directly.

#ifndef DG2_MOE_XEBIT3_DECODE_H
#define DG2_MOE_XEBIT3_DECODE_H

static inline uint rs_xb_w4(int a, int b, int c, int d) {
    return ((uint)a & 0xFFu) | (((uint)b & 0xFFu) << 8) |
           (((uint)c & 0xFFu) << 16) | (((uint)d & 0xFFu) << 24);
}

// Four consecutive 3-bit codes from (wlo: 2-bit lanes starting at t, wbit: bit 2
// at bit t) scaled by group u. t is 0, 4, 8 or 12.
static inline uint rs_xb_dec3_word(uint wlo, uint wbit, int t, int u) {
    const int a = ((int)(((wlo >> (2 * t)) & 3u)) | ((int)(((wbit >> t) & 1u)) << 2)) - 4;
    const int b = ((int)(((wlo >> (2 * t + 2)) & 3u)) | ((int)(((wbit >> (t + 1)) & 1u)) << 2)) - 4;
    const int c = ((int)(((wlo >> (2 * t + 4)) & 3u)) | ((int)(((wbit >> (t + 2)) & 1u)) << 2)) - 4;
    const int d = ((int)(((wlo >> (2 * t + 6)) & 3u)) | ((int)(((wbit >> (t + 3)) & 1u)) << 2)) - 4;
    return rs_xb_w4(a * u, b * u, c * u, d * u);
}

// One 32-weight block of one column: w0,w1,w2 = q_pack rows 3j,3j+1,3j+2;
// ul/uh are the k 0..15 / k 16..31 group scales bound to the 32-block.
static inline int8 rs_xb_dec3_32(uint w0, uint w1, uint w2, int ul, int uh) {
    int8 bq;
    bq.s0 = as_int(rs_xb_dec3_word(w0, w2, 0, ul));
    bq.s1 = as_int(rs_xb_dec3_word(w0, w2, 4, ul));
    bq.s2 = as_int(rs_xb_dec3_word(w0, w2, 8, ul));
    bq.s3 = as_int(rs_xb_dec3_word(w0, w2, 12, ul));
    bq.s4 = as_int(rs_xb_dec3_word(w1, w2 >> 16, 0, uh));
    bq.s5 = as_int(rs_xb_dec3_word(w1, w2 >> 16, 4, uh));
    bq.s6 = as_int(rs_xb_dec3_word(w1, w2 >> 16, 8, uh));
    bq.s7 = as_int(rs_xb_dec3_word(w1, w2 >> 16, 12, uh));
    return bq;
}

#endif  // DG2_MOE_XEBIT3_DECODE_H
