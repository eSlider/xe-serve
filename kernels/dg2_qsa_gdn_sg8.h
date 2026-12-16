// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// DG2 / Xe-HPG SG8 native-DPAS QSA attention/indexer and GDN WY kernels.
// Included by kernels/qwen4_dg2_sg8.cl (DG2-only module, XE_TARGET_DG2).
//
// Replaces the SG16 FMA-shim / 2D-shim kernels under the same names on DG2:
//   qwen4_qsa_xmx_prefill_v2_i8          (INT8 KV prompt attention, dense+sparse,
//                                         includes the sparse-tail row fix)
//   qwen4_qsa_indexer_score_xmx_bf16_nb4 (prefill indexer score, 4 blocks x 8 groups)
//   qwen4_gdn_wy_prep_c64                (block-8 exact FP32 WY prep)
//   qwen4_gdn_wy_recur_c64[_bf16s]       (WY recurrence, no flat-LSC reads)
// The old SG16 versions and the v2 flat-LSC recurrence are compiled out under
// XE_TARGET_DG2 (see guards in qwen4_ops.cl), so host dispatch resolves the
// SG8 kernels without name changes.  No 2D block-IO / flat-LSC builtins.
//
// SG8 bf16 DPAS operand layout (XeHP overload):
//   A lane l word m = half2(A[row m, k=2l], A[row m, k=2l+1])
//   B lane c word w = half2(B[k=2w, col c], B[k=2w+1, col c])
//   C lane c comp m = sum_k A[m,k]*B[k,c]  -> dpas.8x8 (8|M0)
// SLM: qsa_prefill 49344 B; indexer nb4 0 B (exact decode 2048 B); wy_prep 51744 B; wy_recur 12288 B.
// All five kernels compile with grf=256, simd=8, spill=0 on dg2-g10-a0.

#if defined(XE_TARGET_DG2)

#undef intel_sub_group_bf16_bf16_matrix_mad_k16
#undef intel_sub_group_f16_f16_matrix_mad_k16
#undef intel_sub_group_i8_i8_matrix_mad_k32
#undef intel_sub_group_i8_u8_matrix_mad_k32

// ===== 1. QSA prefill attention (INT8 KV) =====

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// T5 static prototype: DG2 / Xe-HPG SG8 native-DPAS QSA prompt attention
// (--kv-quant int8, head_dim 256, gqa 8, 16-key tiles, dense + indexer-union sparse).
//
// Clean-room OpenCL C adaptation of the algorithms in qwen4_ops.cl
// (qwen4_qsa_xmx_prefill_v2_i8 / qsa3_prefill).  Unlike the SG16 kernel it
// uses the XeHP SG8 bf16 DPAS overload directly:
//   intel_sub_group_bf16_bf16_matrix_mad_k16(int8 a, int8 b, float8 c)
//   M=8, N=8, K=16; A lane l word m = half2(A[row m, k=2l], A[row m, k=2l+1])
//   B lane c word w = half2(B[k=2w, col c], B[k=2w+1, col c])
//   C lane c component m = sum_k A[m,k]*B[k,c]
// and no 2D block I/O shim, no DG2 DPAS FMA shim.
//
// Geometry: Grid (ceil(M/8), Hkv, 1), Local (256,1,1) = 32 SG8 = 8 GQA heads
// x 4 D-quarters (64 dims each).  Lane c is (key c, key c+8) inside the
// 16-key tile, so the paired K order of PV is the natural DPAS k-pair order
// and P needs no shuffles.  D-quarters keep O at 8 float8 = 64 GRF per lane
// (vs 128 for D-halves) and compile with 0 spill at 256 GRF.
// SLM: k_slm 16 KiB (double), v_slm 16 KiB (double), x_slm 16 KiB (single,
// 4-quarter score combine with 2 barriers/tile) + sparse tail < 1 KiB = < 50 KiB.
//
// Sparse tail fix: the current qsa3_prefill builds one tail tile from row 0's
// unfinished 4-token group.  Here the WG builds the deduplicated union of the
// unfinished tail groups of all 8 query rows (<= 32 tokens, 1-2 tail tiles), and
// masks each token by each row's own tail range.  Correct for non-contiguous
// positions of bucket>=2.


inline float qsa_bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }
inline ushort qsa_f32_to_bf16(float f) { return intel_convert_bfloat16_as_ushort(f); }

// 16 consecutive signed int8 values -> 8 DPAS A/B words (adjacent dim pairs).
inline uint8 qsa_pack_i8x16_adjacent(char16 v) {
    const char8 lo = (char8)(v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7);
    const char8 hi = (char8)(v.s8, v.s9, v.sa, v.sb, v.sc, v.sd, v.se, v.sf);
    const ushort8 a = intel_convert_bfloat168_as_ushort8(convert_float8(lo));
    const ushort8 b = intel_convert_bfloat168_as_ushort8(convert_float8(hi));
    return (uint8)(
        (uint)a.s0 | ((uint)a.s1 << 16), (uint)a.s2 | ((uint)a.s3 << 16),
        (uint)a.s4 | ((uint)a.s5 << 16), (uint)a.s6 | ((uint)a.s7 << 16),
        (uint)b.s0 | ((uint)b.s1 << 16), (uint)b.s2 | ((uint)b.s3 << 16),
        (uint)b.s4 | ((uint)b.s5 << 16), (uint)b.s6 | ((uint)b.s7 << 16));
}

// Two 8-byte rows (key pair) -> 8 DPAS words for one dim's key pair.
inline uint8 qsa_pack_i8pair_8(char8 a, char8 b) {
    const ushort8 ha = intel_convert_bfloat168_as_ushort8(convert_float8(a));
    const ushort8 hb = intel_convert_bfloat168_as_ushort8(convert_float8(b));
    return (uint8)(
        (uint)ha.s0 | ((uint)hb.s0 << 16), (uint)ha.s1 | ((uint)hb.s1 << 16),
        (uint)ha.s2 | ((uint)hb.s2 << 16), (uint)ha.s3 | ((uint)hb.s3 << 16),
        (uint)ha.s4 | ((uint)hb.s4 << 16), (uint)ha.s5 | ((uint)hb.s5 << 16),
        (uint)ha.s6 | ((uint)hb.s6 << 16), (uint)ha.s7 | ((uint)hb.s7 << 16));
}

inline uint qsa_scale_bf16_pair(uint p, float scale) {
    const float a = qsa_bf16_to_f32((ushort)(p & 0xFFFFu)) * scale;
    const float b = qsa_bf16_to_f32((ushort)(p >> 16)) * scale;
    return (uint)qsa_f32_to_bf16(a) | ((uint)qsa_f32_to_bf16(b) << 16);
}

// Slot token in a 16-key tile.  slot is 0..15.
inline int qsa_sg8_slot_token(
    int slot, int J, int is_sparse, int k_end, int n_main, int n_union,
    global const int* restrict ug, global const int* restrict um_i, local const int* tail_tok, int tail_cnt)
{
    if (!is_sparse) {
        const int t = J * 16 + slot;
        return (t < k_end) ? t : -1;
    }
    if (J < n_main) {
        const int entry = J * 4 + (slot >> 2);
        if (entry >= n_union) return -1;
        return (ug[entry] << 2) + (slot & 3);
    }
    const int idx = (J - n_main) * 16 + slot;
    return (idx < tail_cnt) ? tail_tok[idx] : -1;
}

// Row mask (8 bits) of a tile slot token for this lane's row (lane = row 0..7).
inline uint qsa_sg8_dense_row_mask(int J, int tok, const int8 pr, int pos_min) {
    if (J * 16 + 15 <= pos_min) return 0xFFu;
    if (tok < 0) return 0u;
    return (uint)(tok <= pr.s0)        | ((uint)(tok <= pr.s1) << 1) |
           ((uint)(tok <= pr.s2) << 2) | ((uint)(tok <= pr.s3) << 3) |
           ((uint)(tok <= pr.s4) << 4) | ((uint)(tok <= pr.s5) << 5) |
           ((uint)(tok <= pr.s6) << 6) | ((uint)(tok <= pr.s7) << 7);
}

inline uint qsa_sg8_tail_row_mask(int tok, const int8 pr) {
    if (tok < 0) return 0u;
    uint am = 0u;
    #define QSA8_TAIL_BIT(R) { \
        const int _tm = ((pr.s##R + 1) >> 2) * 4; \
        if (pr.s##R >= 0 && tok >= _tm && tok <= pr.s##R) am |= (1u << (R)); \
    }
    QSA8_TAIL_BIT(0) QSA8_TAIL_BIT(1) QSA8_TAIL_BIT(2) QSA8_TAIL_BIT(3)
    QSA8_TAIL_BIT(4) QSA8_TAIL_BIT(5) QSA8_TAIL_BIT(6) QSA8_TAIL_BIT(7)
    #undef QSA8_TAIL_BIT
    return am;
}

#define QSA8_SG_DATA 2048  // uints per K or V tile buffer

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_v2_i8(
    global const ushort* restrict q_in,       // [M, Hq, 256] BF16
    global const char*   restrict k_cache,    // [max_seq, Hkv, 256] INT8
    global const char*   restrict v_cache,    // [max_seq, Hkv, 256] INT8
    global const float*  restrict k_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict v_scale,    // [max_seq, Hkv] FP32
    global const int*    restrict union_g,    // [num_tiles, 4096]
    global const uchar*  restrict union_mask, // [num_tiles, 4096]
    global const int*    restrict union_cnt,  // [num_tiles]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256] BF16
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int is_sparse,
    const int head_base
) {
    const int wg_q  = (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();      // 0..31
    const int lane  = (int)get_sub_group_local_id();// 0..7 = query row
    const int lid   = (int)get_local_id(0);
    const int gqa_h = sg >> 2;                      // GQA head 0..7
    const int dh    = sg & 3;                       // D-quarter 0..3 (64 dims)
    const int gqa_n = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq    = hk * gqa_n + head_base + gqa_h;
    const int m0    = wg_q * 8;
    const int q_cnt = min(8, M - m0);
    const int kv_row = 256;
    const int kv_tok = Hkv * kv_row;
    const int vp    = sg & 7;                       // V staging key pair word (sg<16)
    const int vh    = sg >> 3;                      // V staging D-half (sg<16)
    const float LOG2E = 1.4426950408889634f;

    // Per-row positions: lane r holds row r (SG8 lanes == 8 query rows).
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last = sub_group_broadcast(pos_l, max(q_cnt - 1, 0));
    const int pos_min  = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);

    // Tile list / sparse tail union (deduplicated, <= 32 tokens).
    local int  tail_tok[32];
    local uint tail_cnt_s;
    int k_end = 0, n_union = 0, n_main = 0, n_tail = 0, n_tiles;
    global const int* ug;
    global const uchar* um;
    if (!is_sparse) {
        k_end   = pos_last + 1;
        n_tiles = (k_end + 15) >> 4;
        ug = union_g;
        um = union_mask;
    } else {
        n_union = union_cnt[wg_q];
        n_main  = (n_union + 3) >> 2;
        ug = union_g + (long)wg_q * 4096;
        um = union_mask + (long)wg_q * 4096;
    }
    if (lid == 0) {
        int cnt = 0;
        if (is_sparse) {
            for (int r = 0; r < q_cnt; ++r) {
                const int p = positions[m0 + r];
                const int tmin = ((p + 1) >> 2) * 4;
                for (int t = tmin; t <= p; ++t) {
                    int dup = 0;
                    for (int u = 0; u < cnt; ++u) if (tail_tok[u] == t) { dup = 1; break; }
                    if (!dup && cnt < 32) tail_tok[cnt++] = t;
                }
            }
        }
        tail_cnt_s = (uint)cnt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int tail_cnt = (int)tail_cnt_s;
    if (is_sparse) {
        n_tail  = (tail_cnt + 15) >> 4;
        n_tiles = n_main + n_tail;
    }

    local uint  k_slm[2][QSA8_SG_DATA] __attribute__((aligned(64))); // 16 KiB
    local uint  v_slm[2][QSA8_SG_DATA] __attribute__((aligned(64))); // 16 KiB
    local float x_slm[4096]            __attribute__((aligned(64))); // 32 SG * 2 key groups * 64 (single buffer)

    // ---- staging helpers (called by all SGs; SG sg stages K dim chunk sg and V (vh,vp)) ----
    // K: lane l stages key slots l (group 0) and l+8 (group 1), 16 dims.
    #define QSA8_LOAD_K(J, RAW0, RAW1) { \
        const int _j = (J); \
        const int _tk0 = qsa_sg8_slot_token(lane,     _j, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt); \
        const int _tk1 = qsa_sg8_slot_token(lane + 8, _j, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt); \
        const int _o0 = max(_tk0, 0) * kv_tok + hk * kv_row + sg * 16; \
        const int _o1 = max(_tk1, 0) * kv_tok + hk * kv_row + sg * 16; \
        RAW0 = vload16(0, (global const char*)(k_cache + _o0)); \
        RAW1 = vload16(0, (global const char*)(k_cache + _o1)); \
    }
    #define QSA8_STORE_K(BUFP, RAW0, RAW1) { \
        const uint8 _w0 = qsa_pack_i8x16_adjacent(RAW0); \
        const uint8 _w1 = qsa_pack_i8x16_adjacent(RAW1); \
        intel_sub_group_block_write8(k_slm[(BUFP)] + ((0 * 16 + sg) * 64), _w0); \
        intel_sub_group_block_write8(k_slm[(BUFP)] + ((1 * 16 + sg) * 64), _w1); \
    }
    // V: lane l owns 16 dims (2 dim tiles) of D-half vh; pair word vp = (key vp, key vp+8).
    #define QSA8_LOAD_V(J, RAW0, RAW1) { \
        const int _j = (J); \
        const int _tv0 = qsa_sg8_slot_token(vp,     _j, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt); \
        const int _tv1 = qsa_sg8_slot_token(vp + 8, _j, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt); \
        const int _o0 = max(_tv0, 0) * kv_tok + hk * kv_row + vh * 128 + lane * 16; \
        const int _o1 = max(_tv1, 0) * kv_tok + hk * kv_row + vh * 128 + lane * 16; \
        RAW0 = vload16(0, (global const char*)(v_cache + _o0)); \
        RAW1 = vload16(0, (global const char*)(v_cache + _o1)); \
    }
    #define QSA8_STORE_V(BUFP, RAW0, RAW1) { \
        const char8 _a0 = (char8)(RAW0.s0, RAW0.s1, RAW0.s2, RAW0.s3, RAW0.s4, RAW0.s5, RAW0.s6, RAW0.s7); \
        const char8 _a1 = (char8)(RAW0.s8, RAW0.s9, RAW0.sa, RAW0.sb, RAW0.sc, RAW0.sd, RAW0.se, RAW0.sf); \
        const char8 _b0 = (char8)(RAW1.s0, RAW1.s1, RAW1.s2, RAW1.s3, RAW1.s4, RAW1.s5, RAW1.s6, RAW1.s7); \
        const char8 _b1 = (char8)(RAW1.s8, RAW1.s9, RAW1.sa, RAW1.sb, RAW1.sc, RAW1.sd, RAW1.se, RAW1.sf); \
        const uint8 _wlo = qsa_pack_i8pair_8(_a0, _b0); \
        const uint8 _whi = qsa_pack_i8pair_8(_a1, _b1); \
        local uint* _dst0 = v_slm[(BUFP)] + (vh * 16 + lane * 2 + 0) * 64 + vp * 8; \
        local uint* _dst1 = v_slm[(BUFP)] + (vh * 16 + lane * 2 + 1) * 64 + vp * 8; \
        vstore8(_wlo, 0, _dst0); \
        vstore8(_whi, 0, _dst1); \
    }

    // Prologue: K0->buf0, K1->buf1, V0->buf0; in-flight K2, V1.
    // SG 0..15 stage K dim chunks 0..15 and V (D-half, key pair); the other
    // 16 SGs idle during staging but compute their D-quarter attention.
    if (sg < 16) {
        char16 k0, k1, v0, v1;
        QSA8_LOAD_K(0, k0, k1); QSA8_STORE_K(0, k0, k1);
        QSA8_LOAD_K(1, k0, k1); QSA8_STORE_K(1, k0, k1);
        QSA8_LOAD_V(0, v0, v1); QSA8_STORE_V(0, v0, v1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    // ---- main tile loop ----
    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc0 = (float8)(0.0f), sc1 = (float8)(0.0f);

        if (hvalid) {
            // QK: 4 D-chunks (64-dim quarter) * two 8-key groups.  Q A operand is
            // loaded per chunk from L1-hot q_in (saves 64 GRF vs holding operands).
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int8 qa;
                #define QSA8_QWORD(M) { \
                    uint _qw = 0u; \
                    if ((M) < q_cnt) { \
                        const global uint* _qp = (global const uint*)q_in + \
                            (long)(m0 + (M)) * (long)Hq * 128 + (long)hq * 128 + dh * 32 + c * 8 + lane; \
                        _qw = qsa_scale_bf16_pair(*_qp, scale); \
                    } \
                    qa.s##M = as_int(_qw); \
                }
                QSA8_QWORD(0) QSA8_QWORD(1) QSA8_QWORD(2) QSA8_QWORD(3)
                QSA8_QWORD(4) QSA8_QWORD(5) QSA8_QWORD(6) QSA8_QWORD(7)
                #undef QSA8_QWORD
                const int8 b0 = as_int8(intel_sub_group_block_read8(
                    k_slm[cur] + (0 * 16 + dh * 4 + c) * 64));
                const int8 b1 = as_int8(intel_sub_group_block_read8(
                    k_slm[cur] + (1 * 16 + dh * 4 + c) * 64));
                sc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, b0, sc0);
                sc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, b1, sc1);
            }
            local uint* xwp = (local uint*)(x_slm + sg * 128);
            intel_sub_group_block_write8(xwp,      as_uint8(sc0));
            intel_sub_group_block_write8(xwp + 64, as_uint8(sc1));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Stage tile i+2 K into buf[cur] and tile i+1 V into buf[cur^1]; prefetch next pair.
        if (sg < 16) {
            char16 k0, k1, v0, v1;
            QSA8_LOAD_K(i + 2, k0, k1); QSA8_STORE_K(cur, k0, k1);
            QSA8_LOAD_V(i + 1, v0, v1); QSA8_STORE_V(cur ^ 1, v0, v1);
        }

        if (hvalid) {
            // Sum the 4 D-quarter partial scores of this head (all bit-identical
            // row-wise; addition order fixed q0+q1+q2+q3).
            const int qbase = gqa_h * 4;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q != dh) {
                    local const uint* xrp = (local const uint*)(x_slm + (qbase + q) * 128);
                    sc0 += as_float8(intel_sub_group_block_read8(xrp));
                    sc1 += as_float8(intel_sub_group_block_read8(xrp + 64));
                }
            }

            const int tok0 = qsa_sg8_slot_token(lane,     i, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt);
            const int tok1 = qsa_sg8_slot_token(lane + 8, i, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt);
            uint am0, am1;
            if (!is_sparse) {
                am0 = qsa_sg8_dense_row_mask(i, tok0, pr, pos_min);
                am1 = qsa_sg8_dense_row_mask(i, tok1, pr, pos_min);
            } else if (i < n_main) {
                const int e0 = i * 4 + (lane >> 2);
                const int e1 = i * 4 + ((lane + 8) >> 2);
                am0 = (e0 < n_union) ? (uint)um[e0] : 0u;
                am1 = (e1 < n_union) ? (uint)um[e1] : 0u;
            } else {
                am0 = qsa_sg8_tail_row_mask(tok0, pr);
                am1 = qsa_sg8_tail_row_mask(tok1, pr);
            }
            const float ks0 = (tok0 >= 0) ? k_scale[(long)tok0 * Hkv + hk] : 0.0f;
            const float ks1 = (tok1 >= 0) ? k_scale[(long)tok1 * Hkv + hk] : 0.0f;
            sc0 *= ks0;
            sc1 *= ks1;
            if (am0 != 0xFFu || am1 != 0xFFu) {
                #define QSA8_MASK(S, AM) { \
                    S.s0 = ((AM) & 1u)   ? S.s0 : -1e30f; \
                    S.s1 = ((AM) & 2u)   ? S.s1 : -1e30f; \
                    S.s2 = ((AM) & 4u)   ? S.s2 : -1e30f; \
                    S.s3 = ((AM) & 8u)   ? S.s3 : -1e30f; \
                    S.s4 = ((AM) & 16u)  ? S.s4 : -1e30f; \
                    S.s5 = ((AM) & 32u)  ? S.s5 : -1e30f; \
                    S.s6 = ((AM) & 64u)  ? S.s6 : -1e30f; \
                    S.s7 = ((AM) & 128u) ? S.s7 : -1e30f; \
                }
                if (am0 != 0xFFu) QSA8_MASK(sc0, am0)
                if (am1 != 0xFFu) QSA8_MASK(sc1, am1)
                #undef QSA8_MASK
            }
            const int inc =
                (sc0.s0 > m_max.s0) | (sc0.s1 > m_max.s1) | (sc0.s2 > m_max.s2) | (sc0.s3 > m_max.s3) |
                (sc0.s4 > m_max.s4) | (sc0.s5 > m_max.s5) | (sc0.s6 > m_max.s6) | (sc0.s7 > m_max.s7) |
                (sc1.s0 > m_max.s0) | (sc1.s1 > m_max.s1) | (sc1.s2 > m_max.s2) | (sc1.s3 > m_max.s3) |
                (sc1.s4 > m_max.s4) | (sc1.s5 > m_max.s5) | (sc1.s6 > m_max.s6) | (sc1.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                #define QSA8_MAXCOL(R) nm.s##R = fmax(m_max.s##R, sub_group_reduce_max(fmax(sc0.s##R, sc1.s##R)));
                QSA8_MAXCOL(0) QSA8_MAXCOL(1) QSA8_MAXCOL(2) QSA8_MAXCOL(3)
                QSA8_MAXCOL(4) QSA8_MAXCOL(5) QSA8_MAXCOL(6) QSA8_MAXCOL(7)
                #undef QSA8_MAXCOL
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p0 = native_exp2((sc0 - m_max) * LOG2E);
            const float8 p1 = native_exp2((sc1 - m_max) * LOG2E);
            lp += p0 + p1;

            const float vs0 = (tok0 >= 0) ? v_scale[(long)tok0 * Hkv + hk] : 0.0f;
            const float vs1 = (tok1 >= 0) ? v_scale[(long)tok1 * Hkv + hk] : 0.0f;
            int8 pa;
            #define QSA8_PWORD(M) pa.s##M = as_int( \
                (uint)qsa_f32_to_bf16(p0.s##M * vs0) | ((uint)qsa_f32_to_bf16(p1.s##M * vs1) << 16));
            QSA8_PWORD(0) QSA8_PWORD(1) QSA8_PWORD(2) QSA8_PWORD(3)
            QSA8_PWORD(4) QSA8_PWORD(5) QSA8_PWORD(6) QSA8_PWORD(7)
            #undef QSA8_PWORD
            #define QSA8_PV(D, O) { \
                const int8 _vb = as_int8(intel_sub_group_block_read8( \
                    v_slm[cur] + (dh * 8 + (D)) * 64)); \
                O = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, _vb, O); \
            }
            QSA8_PV(0, o0) QSA8_PV(1, o1) QSA8_PV(2, o2) QSA8_PV(3, o3)
            QSA8_PV(4, o4) QSA8_PV(5, o5) QSA8_PV(6, o6) QSA8_PV(7, o7)
            #undef QSA8_PV
        }
        // All SGs are done reading the single-buffer partial scores.
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (hvalid) {
        // Output: lane c = dim c within each 8-dim tile; o[d].sR is row R.
        #define QSA8_STROW_D(V, R, D) _orow[(D) * 8 + lane] = qsa_f32_to_bf16((V).s##R * _iv);
        #define QSA8_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _ls = sub_group_reduce_add(lp.s##R); \
            const float _iv = (_ls > 0.0f) ? (1.0f / _ls) : 0.0f; \
            global ushort* _orow = out_direct + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 64; \
            QSA8_STROW_D(o0, R, 0) QSA8_STROW_D(o1, R, 1) QSA8_STROW_D(o2, R, 2) QSA8_STROW_D(o3, R, 3) \
            QSA8_STROW_D(o4, R, 4) QSA8_STROW_D(o5, R, 5) QSA8_STROW_D(o6, R, 6) QSA8_STROW_D(o7, R, 7) \
        }
        QSA8_STORE_ROW(0) QSA8_STORE_ROW(1) QSA8_STORE_ROW(2) QSA8_STORE_ROW(3)
        QSA8_STORE_ROW(4) QSA8_STORE_ROW(5) QSA8_STORE_ROW(6) QSA8_STORE_ROW(7)
        #undef QSA8_STORE_ROW
        #undef QSA8_STROW_D
    }
}


__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_qsa_xmx_prefill_v2_i8_qh(
    global const ushort* restrict q_in,       // [M, Hq, 256] BF16
    global const char*   restrict k_cache,    // [max_seq, Hkv, 256] INT8
    global const char*   restrict v_cache,    // [max_seq, Hkv, 256] INT8
    global const float*  restrict k_scale,    // [max_seq, Hkv] FP32
    global const float*  restrict v_scale,    // [max_seq, Hkv] FP32
    global const int*    restrict union_g,    // [num_tiles, 4096]
    global const uchar*  restrict union_mask, // [num_tiles, 4096]
    global const int*    restrict union_cnt,  // [num_tiles]
    global const int*    restrict positions,  // [M]
    global ushort*       restrict out_direct, // [M, Hq, 256] BF16
    const int M,
    const int Hq,
    const int Hkv,
    const float scale,
    const int is_sparse,
    const int head_base
) {
    const int wg_q  = (int)get_group_id(0);
    const int hk    = (int)get_group_id(1);
    const int sg    = (int)get_sub_group_id();      // 0..31
    const int lane  = (int)get_sub_group_local_id();// 0..7 = query row
    const int lid   = (int)get_local_id(0);
    const int gqa_h = sg >> 2;                      // GQA head 0..7
    const int dh    = sg & 3;                       // D-quarter 0..3 (64 dims)
    const int gqa_n = Hq / Hkv;
    const int hvalid = (head_base + gqa_h) < gqa_n;
    const int hq    = hk * gqa_n + head_base + gqa_h;
    const int m0    = wg_q * 8;
    const int q_cnt = min(8, M - m0);
    const int kv_row = 256;
    const int kv_tok = Hkv * kv_row;
    const int vp    = sg & 7;                       // V staging key pair word (sg<16)
    const int vh    = sg >> 3;                      // V staging D-half (sg<16)
    const float LOG2E = 1.4426950408889634f;

    // Per-row positions: lane r holds row r (SG8 lanes == 8 query rows).
    const int pos_l = (lane < q_cnt) ? positions[m0 + lane] : -1;
    int8 pr;
    pr.s0 = sub_group_broadcast(pos_l, 0); pr.s1 = sub_group_broadcast(pos_l, 1);
    pr.s2 = sub_group_broadcast(pos_l, 2); pr.s3 = sub_group_broadcast(pos_l, 3);
    pr.s4 = sub_group_broadcast(pos_l, 4); pr.s5 = sub_group_broadcast(pos_l, 5);
    pr.s6 = sub_group_broadcast(pos_l, 6); pr.s7 = sub_group_broadcast(pos_l, 7);
    const int pos_last = sub_group_broadcast(pos_l, max(q_cnt - 1, 0));
    const int pos_min  = sub_group_reduce_min((lane < q_cnt) ? pos_l : INT_MAX);

    // Tile list / sparse tail union (deduplicated, <= 32 tokens).
    local int  tail_tok[32];
    local uint tail_cnt_s;
    int k_end = 0, n_union = 0, n_main = 0, n_tail = 0, n_tiles;
    global const int* ug;
    global const uchar* um;
    if (!is_sparse) {
        k_end   = pos_last + 1;
        n_tiles = (k_end + 15) >> 4;
        ug = union_g;
        um = union_mask;
    } else {
        n_union = union_cnt[wg_q];
        n_main  = (n_union + 3) >> 2;
        ug = union_g + (long)wg_q * 4096;
        um = union_mask + (long)wg_q * 4096;
    }
    if (lid == 0) {
        int cnt = 0;
        if (is_sparse) {
            for (int r = 0; r < q_cnt; ++r) {
                const int p = positions[m0 + r];
                const int tmin = ((p + 1) >> 2) * 4;
                for (int t = tmin; t <= p; ++t) {
                    int dup = 0;
                    for (int u = 0; u < cnt; ++u) if (tail_tok[u] == t) { dup = 1; break; }
                    if (!dup && cnt < 32) tail_tok[cnt++] = t;
                }
            }
        }
        tail_cnt_s = (uint)cnt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int tail_cnt = (int)tail_cnt_s;
    if (is_sparse) {
        n_tail  = (tail_cnt + 15) >> 4;
        n_tiles = n_main + n_tail;
    }

    local uint  k_slm[2][QSA8_SG_DATA] __attribute__((aligned(64))); // 16 KiB
    local uint  v_slm[2][QSA8_SG_DATA] __attribute__((aligned(64))); // 16 KiB
    local float x_slm[4096]            __attribute__((aligned(64))); // 32 SG * 2 key groups * 64 (single buffer)

    // ---- staging helpers (called by all SGs; SG sg stages K dim chunk sg and V (vh,vp)) ----
    // K: lane l stages key slots l (group 0) and l+8 (group 1), 16 dims.
    #define QSA8QH_LOAD_K(J, RAW0, RAW1) { \
        const int _j = (J); \
        const int _tk0 = qsa_sg8_slot_token(lane,     _j, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt); \
        const int _tk1 = qsa_sg8_slot_token(lane + 8, _j, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt); \
        const int _o0 = max(_tk0, 0) * kv_tok + hk * kv_row + sg * 16; \
        const int _o1 = max(_tk1, 0) * kv_tok + hk * kv_row + sg * 16; \
        RAW0 = vload16(0, (global const char*)(k_cache + _o0)); \
        RAW1 = vload16(0, (global const char*)(k_cache + _o1)); \
    }
    #define QSA8QH_STORE_K(BUFP, RAW0, RAW1) { \
        const uint8 _w0 = qsa_pack_i8x16_adjacent(RAW0); \
        const uint8 _w1 = qsa_pack_i8x16_adjacent(RAW1); \
        intel_sub_group_block_write8(k_slm[(BUFP)] + ((0 * 16 + sg) * 64), _w0); \
        intel_sub_group_block_write8(k_slm[(BUFP)] + ((1 * 16 + sg) * 64), _w1); \
    }
    // V: lane l owns 16 dims (2 dim tiles) of D-half vh; pair word vp = (key vp, key vp+8).
    #define QSA8QH_LOAD_V(J, RAW0, RAW1) { \
        const int _j = (J); \
        const int _tv0 = qsa_sg8_slot_token(vp,     _j, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt); \
        const int _tv1 = qsa_sg8_slot_token(vp + 8, _j, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt); \
        const int _o0 = max(_tv0, 0) * kv_tok + hk * kv_row + vh * 128 + lane * 16; \
        const int _o1 = max(_tv1, 0) * kv_tok + hk * kv_row + vh * 128 + lane * 16; \
        RAW0 = vload16(0, (global const char*)(v_cache + _o0)); \
        RAW1 = vload16(0, (global const char*)(v_cache + _o1)); \
    }
    #define QSA8QH_STORE_V(BUFP, RAW0, RAW1) { \
        const char8 _a0 = (char8)(RAW0.s0, RAW0.s1, RAW0.s2, RAW0.s3, RAW0.s4, RAW0.s5, RAW0.s6, RAW0.s7); \
        const char8 _a1 = (char8)(RAW0.s8, RAW0.s9, RAW0.sa, RAW0.sb, RAW0.sc, RAW0.sd, RAW0.se, RAW0.sf); \
        const char8 _b0 = (char8)(RAW1.s0, RAW1.s1, RAW1.s2, RAW1.s3, RAW1.s4, RAW1.s5, RAW1.s6, RAW1.s7); \
        const char8 _b1 = (char8)(RAW1.s8, RAW1.s9, RAW1.sa, RAW1.sb, RAW1.sc, RAW1.sd, RAW1.se, RAW1.sf); \
        const uint8 _wlo = qsa_pack_i8pair_8(_a0, _b0); \
        const uint8 _whi = qsa_pack_i8pair_8(_a1, _b1); \
        local uint* _dst0 = v_slm[(BUFP)] + (vh * 16 + lane * 2 + 0) * 64 + vp * 8; \
        local uint* _dst1 = v_slm[(BUFP)] + (vh * 16 + lane * 2 + 1) * 64 + vp * 8; \
        vstore8(_wlo, 0, _dst0); \
        vstore8(_whi, 0, _dst1); \
    }

    // Prologue: K0->buf0, K1->buf1, V0->buf0; in-flight K2, V1.
    // SG 0..15 stage K dim chunks 0..15 and V (D-half, key pair); the other
    // 16 SGs idle during staging but compute their D-quarter attention.
    if (sg < 16) {
        char16 k0, k1, v0, v1;
        QSA8QH_LOAD_K(0, k0, k1); QSA8QH_STORE_K(0, k0, k1);
        QSA8QH_LOAD_K(1, k0, k1); QSA8QH_STORE_K(1, k0, k1);
        QSA8QH_LOAD_V(0, v0, v1); QSA8QH_STORE_V(0, v0, v1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);
    float8 lp    = (float8)(0.0f);
    float8 m_max = (float8)(-1e29f);

    // T13 B70 V2B analogue: hoist the four Q A-operand chunks out of the tile loop
    // (Q is constant per WG; each tile reuses qa0..qa3 instead of re-reading q_in).
    int8 qa0 = (int8)(0), qa1 = (int8)(0), qa2 = (int8)(0), qa3 = (int8)(0);
    if (hvalid) {
        #define QSA8QH_Q1(C, M, V) { \
            uint _qw = 0u; \
            if ((M) < q_cnt) { \
                const global uint* _qp = (global const uint*)q_in + \
                    (long)(m0 + (M)) * (long)Hq * 128 + (long)hq * 128 + dh * 32 + (C) * 8 + lane; \
                _qw = qsa_scale_bf16_pair(*_qp, scale); \
            } \
            (V).s##M = as_int(_qw); \
        }
        #define QSA8QH_QLOAD(C, QA) { \
            int8 _qa = (int8)(0); \
            QSA8QH_Q1(C, 0, _qa) QSA8QH_Q1(C, 1, _qa) QSA8QH_Q1(C, 2, _qa) QSA8QH_Q1(C, 3, _qa) \
            QSA8QH_Q1(C, 4, _qa) QSA8QH_Q1(C, 5, _qa) QSA8QH_Q1(C, 6, _qa) QSA8QH_Q1(C, 7, _qa) \
            QA = _qa; \
        }
        QSA8QH_QLOAD(0, qa0)
        QSA8QH_QLOAD(1, qa1)
        QSA8QH_QLOAD(2, qa2)
        QSA8QH_QLOAD(3, qa3)
        #undef QSA8QH_QLOAD
        #undef QSA8QH_Q1
    }

    // ---- main tile loop ----
    for (int i = 0; i < n_tiles; ++i) {
        const int cur = i & 1;
        float8 sc0 = (float8)(0.0f), sc1 = (float8)(0.0f);

        if (hvalid) {
            // QK: 4 D-chunks (64-dim quarter) * two 8-key groups, with hoisted qa0..qa3.
            #define QSA8QH_QK(C, QA) { \
                const int8 _b0 = as_int8(intel_sub_group_block_read8( \
                    k_slm[cur] + (0 * 16 + dh * 4 + (C)) * 64)); \
                const int8 _b1 = as_int8(intel_sub_group_block_read8( \
                    k_slm[cur] + (1 * 16 + dh * 4 + (C)) * 64)); \
                sc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(QA, _b0, sc0); \
                sc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(QA, _b1, sc1); \
            }
            QSA8QH_QK(0, qa0)
            QSA8QH_QK(1, qa1)
            QSA8QH_QK(2, qa2)
            QSA8QH_QK(3, qa3)
            #undef QSA8QH_QK
            local uint* xwp = (local uint*)(x_slm + sg * 128);
            intel_sub_group_block_write8(xwp,      as_uint8(sc0));
            intel_sub_group_block_write8(xwp + 64, as_uint8(sc1));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Stage tile i+2 K into buf[cur] and tile i+1 V into buf[cur^1]; prefetch next pair.
        if (sg < 16) {
            char16 k0, k1, v0, v1;
            QSA8QH_LOAD_K(i + 2, k0, k1); QSA8QH_STORE_K(cur, k0, k1);
            QSA8QH_LOAD_V(i + 1, v0, v1); QSA8QH_STORE_V(cur ^ 1, v0, v1);
        }

        if (hvalid) {
            // Sum the 4 D-quarter partial scores of this head (all bit-identical
            // row-wise; addition order fixed q0+q1+q2+q3).
            const int qbase = gqa_h * 4;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q != dh) {
                    local const uint* xrp = (local const uint*)(x_slm + (qbase + q) * 128);
                    sc0 += as_float8(intel_sub_group_block_read8(xrp));
                    sc1 += as_float8(intel_sub_group_block_read8(xrp + 64));
                }
            }

            const int tok0 = qsa_sg8_slot_token(lane,     i, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt);
            const int tok1 = qsa_sg8_slot_token(lane + 8, i, is_sparse, k_end, n_main, n_union, ug, (global const int*)union_mask, tail_tok, tail_cnt);
            uint am0, am1;
            if (!is_sparse) {
                am0 = qsa_sg8_dense_row_mask(i, tok0, pr, pos_min);
                am1 = qsa_sg8_dense_row_mask(i, tok1, pr, pos_min);
            } else if (i < n_main) {
                const int e0 = i * 4 + (lane >> 2);
                const int e1 = i * 4 + ((lane + 8) >> 2);
                am0 = (e0 < n_union) ? (uint)um[e0] : 0u;
                am1 = (e1 < n_union) ? (uint)um[e1] : 0u;
            } else {
                am0 = qsa_sg8_tail_row_mask(tok0, pr);
                am1 = qsa_sg8_tail_row_mask(tok1, pr);
            }
            const float ks0 = (tok0 >= 0) ? k_scale[(long)tok0 * Hkv + hk] : 0.0f;
            const float ks1 = (tok1 >= 0) ? k_scale[(long)tok1 * Hkv + hk] : 0.0f;
            sc0 *= ks0;
            sc1 *= ks1;
            if (am0 != 0xFFu || am1 != 0xFFu) {
                #define QSA8QH_MASK(S, AM) { \
                    S.s0 = ((AM) & 1u)   ? S.s0 : -1e30f; \
                    S.s1 = ((AM) & 2u)   ? S.s1 : -1e30f; \
                    S.s2 = ((AM) & 4u)   ? S.s2 : -1e30f; \
                    S.s3 = ((AM) & 8u)   ? S.s3 : -1e30f; \
                    S.s4 = ((AM) & 16u)  ? S.s4 : -1e30f; \
                    S.s5 = ((AM) & 32u)  ? S.s5 : -1e30f; \
                    S.s6 = ((AM) & 64u)  ? S.s6 : -1e30f; \
                    S.s7 = ((AM) & 128u) ? S.s7 : -1e30f; \
                }
                if (am0 != 0xFFu) QSA8QH_MASK(sc0, am0)
                if (am1 != 0xFFu) QSA8QH_MASK(sc1, am1)
                #undef QSA8QH_MASK
            }
            const int inc =
                (sc0.s0 > m_max.s0) | (sc0.s1 > m_max.s1) | (sc0.s2 > m_max.s2) | (sc0.s3 > m_max.s3) |
                (sc0.s4 > m_max.s4) | (sc0.s5 > m_max.s5) | (sc0.s6 > m_max.s6) | (sc0.s7 > m_max.s7) |
                (sc1.s0 > m_max.s0) | (sc1.s1 > m_max.s1) | (sc1.s2 > m_max.s2) | (sc1.s3 > m_max.s3) |
                (sc1.s4 > m_max.s4) | (sc1.s5 > m_max.s5) | (sc1.s6 > m_max.s6) | (sc1.s7 > m_max.s7);
            if (sub_group_ballot(inc != 0).x != 0u) {
                float8 nm;
                #define QSA8QH_MAXCOL(R) nm.s##R = fmax(m_max.s##R, sub_group_reduce_max(fmax(sc0.s##R, sc1.s##R)));
                QSA8QH_MAXCOL(0) QSA8QH_MAXCOL(1) QSA8QH_MAXCOL(2) QSA8QH_MAXCOL(3)
                QSA8QH_MAXCOL(4) QSA8QH_MAXCOL(5) QSA8QH_MAXCOL(6) QSA8QH_MAXCOL(7)
                #undef QSA8QH_MAXCOL
                const float8 al = select((float8)(1.0f), native_exp2((m_max - nm) * LOG2E), isgreater(nm, m_max));
                m_max = nm;
                o0 *= al; o1 *= al; o2 *= al; o3 *= al;
                o4 *= al; o5 *= al; o6 *= al; o7 *= al;
                lp *= al;
            }
            const float8 p0 = native_exp2((sc0 - m_max) * LOG2E);
            const float8 p1 = native_exp2((sc1 - m_max) * LOG2E);
            lp += p0 + p1;

            const float vs0 = (tok0 >= 0) ? v_scale[(long)tok0 * Hkv + hk] : 0.0f;
            const float vs1 = (tok1 >= 0) ? v_scale[(long)tok1 * Hkv + hk] : 0.0f;
            int8 pa;
            #define QSA8QH_PWORD(M) pa.s##M = as_int( \
                (uint)qsa_f32_to_bf16(p0.s##M * vs0) | ((uint)qsa_f32_to_bf16(p1.s##M * vs1) << 16));
            QSA8QH_PWORD(0) QSA8QH_PWORD(1) QSA8QH_PWORD(2) QSA8QH_PWORD(3)
            QSA8QH_PWORD(4) QSA8QH_PWORD(5) QSA8QH_PWORD(6) QSA8QH_PWORD(7)
            #undef QSA8QH_PWORD
            #define QSA8QH_PV(D, O) { \
                const int8 _vb = as_int8(intel_sub_group_block_read8( \
                    v_slm[cur] + (dh * 8 + (D)) * 64)); \
                O = intel_sub_group_bf16_bf16_matrix_mad_k16(pa, _vb, O); \
            }
            QSA8QH_PV(0, o0) QSA8QH_PV(1, o1) QSA8QH_PV(2, o2) QSA8QH_PV(3, o3)
            QSA8QH_PV(4, o4) QSA8QH_PV(5, o5) QSA8QH_PV(6, o6) QSA8QH_PV(7, o7)
            #undef QSA8QH_PV
        }
        // All SGs are done reading the single-buffer partial scores.
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (hvalid) {
        // Output: lane c = dim c within each 8-dim tile; o[d].sR is row R.
        #define QSA8QH_STROW_D(V, R, D) _orow[(D) * 8 + lane] = qsa_f32_to_bf16((V).s##R * _iv);
        #define QSA8QH_STORE_ROW(R) if ((R) < q_cnt) { \
            const float _ls = sub_group_reduce_add(lp.s##R); \
            const float _iv = (_ls > 0.0f) ? (1.0f / _ls) : 0.0f; \
            global ushort* _orow = out_direct + ((long)(m0 + (R)) * Hq + hq) * 256 + dh * 64; \
            QSA8QH_STROW_D(o0, R, 0) QSA8QH_STROW_D(o1, R, 1) QSA8QH_STROW_D(o2, R, 2) QSA8QH_STROW_D(o3, R, 3) \
            QSA8QH_STROW_D(o4, R, 4) QSA8QH_STROW_D(o5, R, 5) QSA8QH_STROW_D(o6, R, 6) QSA8QH_STROW_D(o7, R, 7) \
        }
        QSA8QH_STORE_ROW(0) QSA8QH_STORE_ROW(1) QSA8QH_STORE_ROW(2) QSA8QH_STORE_ROW(3)
        QSA8QH_STORE_ROW(4) QSA8QH_STORE_ROW(5) QSA8QH_STORE_ROW(6) QSA8QH_STORE_ROW(7)
        #undef QSA8QH_STORE_ROW
        #undef QSA8QH_STROW_D
    }
}

#undef QSA8_SG_DATA
// ===== 2. QSA indexer score nb4 =====
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// T5 static prototype: DG2 / Xe-HPG SG8 native-DPAS QSA indexer prefill score
// (qwen4_qsa_indexer_score_xmx_bf16_nb4 replacement for the prefill path).
//
// Score(m, g) = sum_{h=0..3} ReLU(Q[m, h, :] . K_pool[g, :]) * (1/sqrt(128)).
// SG8 bf16 DPAS M=8 rows (K groups) x N=8 columns (queries) x K=16 dims:
//   A lane l word m = half2(K[group m, dim 2l],  K[group m, dim 2l+1])
//   B lane c word w = half2(Q[query c, dim 2w],  Q[query c, dim 2w+1])
//   C lane c comp m = dot(K[group m], Q[query c])
//
// Grid (ceil(score_stride/256), ceil(M/8), 1), Local (64,1,1) = 8 SG8.
// Each SG owns 8 queries (lane c = query) and 32 K groups (4 blocks x 8).
// No 2D block I/O and no DG2 DPAS FMA shim: K is gathered with 8 coalesced
// 32-bit global loads per lane/chunk (8 lanes cover a 32 B group row slice),
// Q is loaded directly per query lane.  A T7 prepack can transpose K_pool to
// [dim_pair][group] so one block_read8 loads an A operand.


inline float qsa_i_bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }
inline ushort qsa_i_f32_to_bf16(float f) { return intel_convert_bfloat16_as_ushort(f); }


inline int8 qsa_sg8_load_kblock(global const uint* restrict kbase, int gb, int c,
                                int lane, int lim) {
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
    const long off = (long)c * 8 + lane;
    if (gb + 0 < lim) w0 = kbase[(long)(gb + 0) * 64 + off];
    if (gb + 1 < lim) w1 = kbase[(long)(gb + 1) * 64 + off];
    if (gb + 2 < lim) w2 = kbase[(long)(gb + 2) * 64 + off];
    if (gb + 3 < lim) w3 = kbase[(long)(gb + 3) * 64 + off];
    if (gb + 4 < lim) w4 = kbase[(long)(gb + 4) * 64 + off];
    if (gb + 5 < lim) w5 = kbase[(long)(gb + 5) * 64 + off];
    if (gb + 6 < lim) w6 = kbase[(long)(gb + 6) * 64 + off];
    if (gb + 7 < lim) w7 = kbase[(long)(gb + 7) * 64 + off];
    return (int8)(as_int(w0), as_int(w1), as_int(w2), as_int(w3),
                  as_int(w4), as_int(w5), as_int(w6), as_int(w7));
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void qwen4_qsa_indexer_score_xmx_bf16_nb4(
    global const ushort* restrict iq_in,      // [M, 4, 128] BF16
    global const ushort* restrict k_pool,     // [max_groups, 128] BF16
    global const int*    restrict positions,  // [M]
    global float*        restrict scores_out, // [M, score_stride] FP32
    const int M,
    const int score_stride
) {
    const int g_wg = (int)get_group_id(0) * 256;
    const int m_wg = (int)get_group_id(1) * 8;
    const int sg   = (int)get_sub_group_id();        // 0..7
    const int lane = (int)get_sub_group_local_id();  // query column 0..7
    const int m    = m_wg + lane;
    const int g0   = g_wg + sg * 32;

    int comp = 0;
    if (m < M) comp = (positions[m] + 1) >> 2;
    const int max_cg = sub_group_reduce_max(comp);
    if (g_wg >= max_cg || g_wg >= score_stride) return;
    if (g0 >= max_cg || g0 >= score_stride) return;

    const float inv_s = 0.08838834764831845f;
    // 4 heads x 4 blocks x float8: lane=query, component r=K group r in block.
    float8 a00 = (float8)(0.f), a01 = (float8)(0.f), a02 = (float8)(0.f), a03 = (float8)(0.f);
    float8 a10 = (float8)(0.f), a11 = (float8)(0.f), a12 = (float8)(0.f), a13 = (float8)(0.f);
    float8 a20 = (float8)(0.f), a21 = (float8)(0.f), a22 = (float8)(0.f), a23 = (float8)(0.f);
    float8 a30 = (float8)(0.f), a31 = (float8)(0.f), a32 = (float8)(0.f), a33 = (float8)(0.f);

    global const uint* q0p = (global const uint*)iq_in;
    global const uint* q1p = q0p;
    global const uint* q2p = q0p;
    global const uint* q3p = q0p;
    if (m < M) {
        const long qrow = (long)m * 512;  // 4 * 128 halves = 256 uints
        q0p = (global const uint*)iq_in + (qrow >> 1) + 0 * 64;
        q1p = (global const uint*)iq_in + (qrow >> 1) + 1 * 64;
        q2p = (global const uint*)iq_in + (qrow >> 1) + 2 * 64;
        q3p = (global const uint*)iq_in + (qrow >> 1) + 3 * 64;
    }

    // K is [group, 128] BF16 = [group, 64] uint (dim pairs).
    #pragma unroll 1
    for (int c = 0; c < 8; ++c) {           // 8 chunks of 16 dims = 8 uint pairs
        int8 h0 = (int8)(0), h1 = (int8)(0), h2 = (int8)(0), h3 = (int8)(0);
        if (m < M) {
            h0 = as_int8(vload8(c, q0p));
            h1 = as_int8(vload8(c, q1p));
            h2 = as_int8(vload8(c, q2p));
            h3 = as_int8(vload8(c, q3p));
        }
        #define QSA8_LOAD_KBLOCK(B, ACC0, ACC1, ACC2, ACC3) { \
            const int8 ka = qsa_sg8_load_kblock((global const uint*)k_pool, \
                g0 + (B) * 8, c, lane, min(max_cg, score_stride)); \
            ACC0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h0, ACC0); \
            ACC1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h1, ACC1); \
            ACC2 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h2, ACC2); \
            ACC3 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h3, ACC3); \
        }
        QSA8_LOAD_KBLOCK(0, a00, a10, a20, a30)
        QSA8_LOAD_KBLOCK(1, a01, a11, a21, a31)
        QSA8_LOAD_KBLOCK(2, a02, a12, a22, a32)
        QSA8_LOAD_KBLOCK(3, a03, a13, a23, a33)
        #undef QSA8_LOAD_KBLOCK
    }

    if (m < M) {
        const long row = (long)m * score_stride;
        #define QSA8_STORE_BLOCK(B, A0, A1, A2, A3) { \
            const int _gb = g0 + (B) * 8; \
            float8 _s = fmax(A0, (float8)(0.f)) + fmax(A1, (float8)(0.f)) + \
                        fmax(A2, (float8)(0.f)) + fmax(A3, (float8)(0.f)); \
            _s *= inv_s; \
            if (_gb + 0 < comp && _gb + 0 < score_stride) scores_out[row + _gb + 0] = _s.s0; \
            if (_gb + 1 < comp && _gb + 1 < score_stride) scores_out[row + _gb + 1] = _s.s1; \
            if (_gb + 2 < comp && _gb + 2 < score_stride) scores_out[row + _gb + 2] = _s.s2; \
            if (_gb + 3 < comp && _gb + 3 < score_stride) scores_out[row + _gb + 3] = _s.s3; \
            if (_gb + 4 < comp && _gb + 4 < score_stride) scores_out[row + _gb + 4] = _s.s4; \
            if (_gb + 5 < comp && _gb + 5 < score_stride) scores_out[row + _gb + 5] = _s.s5; \
            if (_gb + 6 < comp && _gb + 6 < score_stride) scores_out[row + _gb + 6] = _s.s6; \
            if (_gb + 7 < comp && _gb + 7 < score_stride) scores_out[row + _gb + 7] = _s.s7; \
        }
        QSA8_STORE_BLOCK(0, a00, a10, a20, a30)
        QSA8_STORE_BLOCK(1, a01, a11, a21, a31)
        QSA8_STORE_BLOCK(2, a02, a12, a22, a32)
        QSA8_STORE_BLOCK(3, a03, a13, a23, a33)
        #undef QSA8_STORE_BLOCK
    }
}

// T13 indexer K_pool 8x8 transpose for zero-gather block_read8 score loads.
// k_pool [Gmax,128] BF16 (= [Gmax,64] uint) -> k_pool_pk [8 c][Gstride g][8 l] uint.
// Then block_read8((c*Gstride + gb)*8) returns lane l component r =
// k_pool[gb + r][c*8 + l], exactly the SG8 DPAS A operand for 8 groups x 16 dims.
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void qwen4_qsa_indexer_kpool_pack_bf16(
    global const ushort* restrict k_pool,
    global uint*         restrict k_pool_pk,
    const int Gmax,
    const int Gstride
) {
    const int idx = (int)get_global_id(0);
    const int c = idx / Gstride;
    const int g = idx - c * Gstride;
    if (c >= 8) return;
    uint4 lo = (uint4)(0u), hi = (uint4)(0u);
    if (g < Gmax) {
        global const uint4* src = (global const uint4*)(((global const uint*)k_pool) + (long)g * 64 + c * 8);
        lo = src[0];
        hi = src[1];
    }
    global uint4* dst = (global uint4*)(k_pool_pk + ((long)c * Gstride + g) * 8);
    dst[0] = lo;
    dst[1] = hi;
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void qwen4_qsa_indexer_score_xmx_bf16_nb4_pk(
    global const ushort* restrict iq_in,      // [M, 4, 128] BF16
    global const uint*   restrict k_pool_pk,  // [8][Gstride][8] uint packed VNNI B/A layout
    global const int*    restrict positions,  // [M]
    global float*        restrict scores_out, // [M, score_stride] FP32
    const int M,
    const int score_stride,
    const int Gstride
) {
    const int g_wg = (int)get_group_id(0) * 256;
    const int m_wg = (int)get_group_id(1) * 8;
    const int sg   = (int)get_sub_group_id();        // 0..7
    const int lane = (int)get_sub_group_local_id();  // query column 0..7
    const int m    = m_wg + lane;
    const int g0   = g_wg + sg * 32;

    int comp = 0;
    if (m < M) comp = (positions[m] + 1) >> 2;
    const int max_cg = sub_group_reduce_max(comp);
    if (g_wg >= max_cg || g_wg >= score_stride) return;
    if (g0 >= max_cg || g0 >= score_stride) return;

    const float inv_s = 0.08838834764831845f;
    // 4 heads x 4 blocks x float8: lane=query, component r=K group r in block.
    float8 a00 = (float8)(0.f), a01 = (float8)(0.f), a02 = (float8)(0.f), a03 = (float8)(0.f);
    float8 a10 = (float8)(0.f), a11 = (float8)(0.f), a12 = (float8)(0.f), a13 = (float8)(0.f);
    float8 a20 = (float8)(0.f), a21 = (float8)(0.f), a22 = (float8)(0.f), a23 = (float8)(0.f);
    float8 a30 = (float8)(0.f), a31 = (float8)(0.f), a32 = (float8)(0.f), a33 = (float8)(0.f);

    global const uint* q0p = (global const uint*)iq_in;
    global const uint* q1p = q0p;
    global const uint* q2p = q0p;
    global const uint* q3p = q0p;
    if (m < M) {
        const long qrow = (long)m * 512;  // 4 * 128 halves = 256 uints
        q0p = (global const uint*)iq_in + (qrow >> 1) + 0 * 64;
        q1p = (global const uint*)iq_in + (qrow >> 1) + 1 * 64;
        q2p = (global const uint*)iq_in + (qrow >> 1) + 2 * 64;
        q3p = (global const uint*)iq_in + (qrow >> 1) + 3 * 64;
    }

    // K is [group, 128] BF16 = [group, 64] uint (dim pairs).
    #pragma unroll 1
    for (int c = 0; c < 8; ++c) {           // 8 chunks of 16 dims = 8 uint pairs
        int8 h0 = (int8)(0), h1 = (int8)(0), h2 = (int8)(0), h3 = (int8)(0);
        if (m < M) {
            h0 = as_int8(vload8(c, q0p));
            h1 = as_int8(vload8(c, q1p));
            h2 = as_int8(vload8(c, q2p));
            h3 = as_int8(vload8(c, q3p));
        }
        #define QSA8_LOAD_KBLOCK(B, ACC0, ACC1, ACC2, ACC3) { \
            const int8 ka = as_int8(intel_sub_group_block_read8( \
                k_pool_pk + ((long)c * Gstride + (g0 + (B) * 8)) * 8)); \
            ACC0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h0, ACC0); \
            ACC1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h1, ACC1); \
            ACC2 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h2, ACC2); \
            ACC3 = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, h3, ACC3); \
        }
        QSA8_LOAD_KBLOCK(0, a00, a10, a20, a30)
        QSA8_LOAD_KBLOCK(1, a01, a11, a21, a31)
        QSA8_LOAD_KBLOCK(2, a02, a12, a22, a32)
        QSA8_LOAD_KBLOCK(3, a03, a13, a23, a33)
        #undef QSA8_LOAD_KBLOCK
    }

    if (m < M) {
        const long row = (long)m * score_stride;
        #define QSA8_STORE_BLOCK(B, A0, A1, A2, A3) { \
            const int _gb = g0 + (B) * 8; \
            float8 _s = fmax(A0, (float8)(0.f)) + fmax(A1, (float8)(0.f)) + \
                        fmax(A2, (float8)(0.f)) + fmax(A3, (float8)(0.f)); \
            _s *= inv_s; \
            if (_gb + 0 < comp && _gb + 0 < score_stride) scores_out[row + _gb + 0] = _s.s0; \
            if (_gb + 1 < comp && _gb + 1 < score_stride) scores_out[row + _gb + 1] = _s.s1; \
            if (_gb + 2 < comp && _gb + 2 < score_stride) scores_out[row + _gb + 2] = _s.s2; \
            if (_gb + 3 < comp && _gb + 3 < score_stride) scores_out[row + _gb + 3] = _s.s3; \
            if (_gb + 4 < comp && _gb + 4 < score_stride) scores_out[row + _gb + 4] = _s.s4; \
            if (_gb + 5 < comp && _gb + 5 < score_stride) scores_out[row + _gb + 5] = _s.s5; \
            if (_gb + 6 < comp && _gb + 6 < score_stride) scores_out[row + _gb + 6] = _s.s6; \
            if (_gb + 7 < comp && _gb + 7 < score_stride) scores_out[row + _gb + 7] = _s.s7; \
        }
        QSA8_STORE_BLOCK(0, a00, a10, a20, a30)
        QSA8_STORE_BLOCK(1, a01, a11, a21, a31)
        QSA8_STORE_BLOCK(2, a02, a12, a22, a32)
        QSA8_STORE_BLOCK(3, a03, a13, a23, a33)
        #undef QSA8_STORE_BLOCK
    }
}
// ===== 3. GDN WY recurrence =====
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// T5 static prototype: DG2 / Xe-HPG SG8 native-DPAS GDN WY recurrence
// (replacement for qwen4_gdn_wy_recur_c64 / _bf16s and the v2 flat-LSC path).
//
// Same contract as qwen4_gdn_wy_recur_c64[_bf16s]:
//   wy_w  [Hv,n_chunks,64,128] BF16   wy_u  [Hv,n_chunks,64,128] BF16
//   wy_kd [Hv,n_chunks,128,64] BF16   wy_qd [Hv,n_chunks,64,128] BF16
//   wy_qk [Hv,n_chunks,64,64]  BF16   chunk_g_end [Hv,n_chunks] FP32
//   S_state [Hv,128,128] FP32/BF16    o_out [M, Hv*128] BF16
// Grid (4, Hv, 1), Local (128,1,1) = 16 SG8.
//
// Mapping (one WG = 32 v-rows of one head):
//   SG = (vg = sg&3, q = sg>>2)
//   - state owner: 8 v-rows v0+vg*8..+7 x 32 keys q*32..+31 in 4 float8 GRF
//     (lane = v row, component = key)
//   - compute owner: same 8 v-rows x 16 tokens q*16..+15
//   Per chunk:
//     1. pack state to S_blk BF16 B-operand layout [8 key chunks][4 v groups][64]
//        (1D block_read/write on local memory, no flat-LSC/2D builtins)
//     2. WS = W@S, O0 = Qd@S (SG8 DPAS M=8 tokens x N=8 v x K=16 keys, 8 chunks)
//        Unew = BF16(U - WS) -> U_pk [4 token chunks][4 v groups][64]
//     3. O = O0 + QK@Unew (4 token chunks), store o_out
//     4. S = g_end*S + Kd^T@Unew (4 token chunks, 4 key blocks)
//     2 barriers per chunk; SLM = S_blk 8 KiB + U_pk 4 KiB = 12 KiB.
// No 2D block I/O shim, no DG2 DPAS FMA shim; 0 spill at 256 GRF (static check).


inline float qsa_r_bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }
inline ushort qsa_r_f32_to_bf16(float f) { return intel_convert_bfloat16_as_ushort(f); }

inline uint qsa_pack_bf16_pair(float a, float b) {
    return (uint)qsa_r_f32_to_bf16(a) | ((uint)qsa_r_f32_to_bf16(b) << 16);
}

// float8 (a0..a7, b0..b7) -> 8 bf16 pair words: (a0,a1),(a2,a3),(a4,a5),(a6,a7),
// then the same for b.  This is both the 16-key state packing and the 16-token
// Unew B-operand packing.
inline uint8 qsa_bf16_words16(float8 a, float8 b) {
    return (uint8)(
        qsa_pack_bf16_pair(a.s0, a.s1), qsa_pack_bf16_pair(a.s2, a.s3),
        qsa_pack_bf16_pair(a.s4, a.s5), qsa_pack_bf16_pair(a.s6, a.s7),
        qsa_pack_bf16_pair(b.s0, b.s1), qsa_pack_bf16_pair(b.s2, b.s3),
        qsa_pack_bf16_pair(b.s4, b.s5), qsa_pack_bf16_pair(b.s6, b.s7));
}

inline float8 qsa_round_bf16_f8(float8 v) {
    const ushort8 b = intel_convert_bfloat168_as_ushort8(v);
    return (float8)(
        as_float((uint)b.s0 << 16), as_float((uint)b.s1 << 16),
        as_float((uint)b.s2 << 16), as_float((uint)b.s3 << 16),
        as_float((uint)b.s4 << 16), as_float((uint)b.s5 << 16),
        as_float((uint)b.s6 << 16), as_float((uint)b.s7 << 16));
}

// 8 rows x 16 dim/col values (as 8 uint pairs) from a row-major uint matrix.
// Row m is read at base + (row0+m)*row_stride + col; rows >= L are zero.
inline int8 qsa_load_a8(global const uint* restrict base, int row0, int row_stride,
                        int col, int L) {
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
    if (row0 + 0 < L) w0 = base[(long)(row0 + 0) * row_stride + col];
    if (row0 + 1 < L) w1 = base[(long)(row0 + 1) * row_stride + col];
    if (row0 + 2 < L) w2 = base[(long)(row0 + 2) * row_stride + col];
    if (row0 + 3 < L) w3 = base[(long)(row0 + 3) * row_stride + col];
    if (row0 + 4 < L) w4 = base[(long)(row0 + 4) * row_stride + col];
    if (row0 + 5 < L) w5 = base[(long)(row0 + 5) * row_stride + col];
    if (row0 + 6 < L) w6 = base[(long)(row0 + 6) * row_stride + col];
    if (row0 + 7 < L) w7 = base[(long)(row0 + 7) * row_stride + col];
    return (int8)(as_int(w0), as_int(w1), as_int(w2), as_int(w3),
                  as_int(w4), as_int(w5), as_int(w6), as_int(w7));
}

// Kd A operand: 8 key rows at token pair (tc*16 + 2*lane, +1).
inline int8 qsa_load_kd8(global const uint* restrict kdu, int key0, int tc,
                         int lane, int L) {
    const int tt = tc * 16 + 2 * lane;
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
    if (tt < L) {
        const int col = tc * 8 + lane;
        const uint mask = (tt + 1 < L) ? 0xFFFFFFFFu : 0x0000FFFFu;
        w0 = kdu[(long)(key0 + 0) * 32 + col] & mask;
        w1 = kdu[(long)(key0 + 1) * 32 + col] & mask;
        w2 = kdu[(long)(key0 + 2) * 32 + col] & mask;
        w3 = kdu[(long)(key0 + 3) * 32 + col] & mask;
        w4 = kdu[(long)(key0 + 4) * 32 + col] & mask;
        w5 = kdu[(long)(key0 + 5) * 32 + col] & mask;
        w6 = kdu[(long)(key0 + 6) * 32 + col] & mask;
        w7 = kdu[(long)(key0 + 7) * 32 + col] & mask;
    }
    return (int8)(as_int(w0), as_int(w1), as_int(w2), as_int(w3),
                  as_int(w4), as_int(w5), as_int(w6), as_int(w7));
}

// One Unew token pair word (tokens t and t+1) for v column.
inline uint qsa_uword(global const ushort* restrict uc, int vcol, int t, int L,
                      float ws_a, float ws_b) {
    uint wa = 0u, wb = 0u;
    if (t < L)
        wa = (uint)qsa_r_f32_to_bf16(qsa_r_bf16_to_f32(uc[(long)t * 128 + vcol]) - ws_a);
    if (t + 1 < L)
        wb = (uint)qsa_r_f32_to_bf16(qsa_r_bf16_to_f32(uc[(long)(t + 1) * 128 + vcol]) - ws_b);
    return wa | (wb << 16);
}

inline uint8 qsa_unew_block(global const ushort* restrict uc, int vcol, int t0, int L,
                            float8 ws0, float8 ws1) {
    return (uint8)(
        qsa_uword(uc, vcol, t0 + 0, L, ws0.s0, ws0.s1),
        qsa_uword(uc, vcol, t0 + 2, L, ws0.s2, ws0.s3),
        qsa_uword(uc, vcol, t0 + 4, L, ws0.s4, ws0.s5),
        qsa_uword(uc, vcol, t0 + 6, L, ws0.s6, ws0.s7),
        qsa_uword(uc, vcol, t0 + 8, L, ws1.s0, ws1.s1),
        qsa_uword(uc, vcol, t0 + 10, L, ws1.s2, ws1.s3),
        qsa_uword(uc, vcol, t0 + 12, L, ws1.s4, ws1.s5),
        qsa_uword(uc, vcol, t0 + 14, L, ws1.s6, ws1.s7));
}


inline void qsa_store_o8(global ushort* restrict o_out, long row0, int row_stride,
                        int vcol, int lim, float8 v) {
    if (lim > 0) o_out[(row0 + 0) * row_stride + vcol] = qsa_r_f32_to_bf16(v.s0);
    if (lim > 1) o_out[(row0 + 1) * row_stride + vcol] = qsa_r_f32_to_bf16(v.s1);
    if (lim > 2) o_out[(row0 + 2) * row_stride + vcol] = qsa_r_f32_to_bf16(v.s2);
    if (lim > 3) o_out[(row0 + 3) * row_stride + vcol] = qsa_r_f32_to_bf16(v.s3);
    if (lim > 4) o_out[(row0 + 4) * row_stride + vcol] = qsa_r_f32_to_bf16(v.s4);
    if (lim > 5) o_out[(row0 + 5) * row_stride + vcol] = qsa_r_f32_to_bf16(v.s5);
    if (lim > 6) o_out[(row0 + 6) * row_stride + vcol] = qsa_r_f32_to_bf16(v.s6);
    if (lim > 7) o_out[(row0 + 7) * row_stride + vcol] = qsa_r_f32_to_bf16(v.s7);
}

#define QSA8_WY_RECUR(NAME, S_TYPE, S_IS_BF16) \
__attribute__((intel_reqd_sub_group_size(8))) \
__attribute__((reqd_work_group_size(128, 1, 1))) \
kernel void NAME( \
    global const ushort* restrict wy_w, \
    global const ushort* restrict wy_u, \
    global const ushort* restrict wy_kd, \
    global const ushort* restrict wy_qd, \
    global const ushort* restrict wy_qk, \
    global const float*  restrict chunk_g_end, \
    global S_TYPE*       restrict S_state, \
    global ushort*       restrict o_out, \
    const int M, \
    const int Hv, \
    const int n_chunks, \
    const int commit_state, \
    const int write_out \
) { \
    const int vblk = (int)get_group_id(0); \
    const int hv   = (int)get_group_id(1); \
    const int lid  = (int)get_local_id(0); \
    const int sg   = lid >> 3; \
    const int lane = lid & 7; \
    const int vg   = sg & 3; \
    const int q    = sg >> 2; \
    const int v0   = vblk * 32; \
    const int vcol = v0 + vg * 8 + lane; \
    \
    local uint S_blk[2048] __attribute__((aligned(64))); \
    local uint U_pk[1024]  __attribute__((aligned(64))); \
    \
    global S_TYPE* sp = S_state + ((long)hv * 128 + vcol) * 128 + q * 32; \
    float8 s0, s1, s2, s3; \
    if (S_IS_BF16) { \
        s0 = (float8)( \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[0]), qsa_r_bf16_to_f32(((global const ushort*)sp)[1]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[2]), qsa_r_bf16_to_f32(((global const ushort*)sp)[3]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[4]), qsa_r_bf16_to_f32(((global const ushort*)sp)[5]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[6]), qsa_r_bf16_to_f32(((global const ushort*)sp)[7])); \
        s1 = (float8)( \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[8]),  qsa_r_bf16_to_f32(((global const ushort*)sp)[9]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[10]), qsa_r_bf16_to_f32(((global const ushort*)sp)[11]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[12]), qsa_r_bf16_to_f32(((global const ushort*)sp)[13]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[14]), qsa_r_bf16_to_f32(((global const ushort*)sp)[15])); \
        s2 = (float8)( \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[16]), qsa_r_bf16_to_f32(((global const ushort*)sp)[17]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[18]), qsa_r_bf16_to_f32(((global const ushort*)sp)[19]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[20]), qsa_r_bf16_to_f32(((global const ushort*)sp)[21]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[22]), qsa_r_bf16_to_f32(((global const ushort*)sp)[23])); \
        s3 = (float8)( \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[24]), qsa_r_bf16_to_f32(((global const ushort*)sp)[25]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[26]), qsa_r_bf16_to_f32(((global const ushort*)sp)[27]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[28]), qsa_r_bf16_to_f32(((global const ushort*)sp)[29]), \
            qsa_r_bf16_to_f32(((global const ushort*)sp)[30]), qsa_r_bf16_to_f32(((global const ushort*)sp)[31])); \
    } else { \
        s0 = vload8(0, (global const float*)sp + 0); \
        s1 = vload8(1, (global const float*)sp + 0); \
        s2 = vload8(2, (global const float*)sp + 0); \
        s3 = vload8(3, (global const float*)sp + 0); \
    } \
    \
    for (int c = 0; c < n_chunks; ++c) { \
        const int t0 = c * 64; \
        const int L  = min(64, M - t0); \
        const long c128 = ((long)hv * n_chunks + c) * (64 * 128); \
        const float g_end = chunk_g_end[(long)hv * n_chunks + c]; \
        const int tbase = q * 16; \
        const int t8 = tbase; \
        \
        /* 1. pack FP32 state to BF16 S_blk B operand layout */ \
        intel_sub_group_block_write8(S_blk + (2 * q * 4 + vg) * 64, \
            qsa_bf16_words16(s0, s1)); \
        intel_sub_group_block_write8(S_blk + ((2 * q + 1) * 4 + vg) * 64, \
            qsa_bf16_words16(s2, s3)); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        \
        /* 2. WS = W@S and O0 = Qd@S over 8 key chunks */ \
        const global uint* Wu  = (global const uint*)(wy_w)  + c128 / 2; \
        const global uint* Qdu = (global const uint*)(wy_qd) + c128 / 2; \
        float8 ws0 = (float8)(0.0f), ws1 = (float8)(0.0f); \
        float8 o0  = (float8)(0.0f), o1  = (float8)(0.0f); \
        __attribute__((opencl_unroll_hint(1))) \
        for (int kc = 0; kc < 8; ++kc) { \
            const int col = kc * 8 + lane; \
            const int8 aw0 = qsa_load_a8(Wu,  tbase,     64, col, L); \
            const int8 aw1 = qsa_load_a8(Wu,  tbase + 8, 64, col, L); \
            const int8 aq0 = qsa_load_a8(Qdu, tbase,     64, col, L); \
            const int8 aq1 = qsa_load_a8(Qdu, tbase + 8, 64, col, L); \
            const int8 sb = as_int8(intel_sub_group_block_read8(S_blk + (kc * 4 + vg) * 64)); \
            ws0 = intel_sub_group_bf16_bf16_matrix_mad_k16(aw0, sb, ws0); \
            o0  = intel_sub_group_bf16_bf16_matrix_mad_k16(aq0, sb, o0); \
            ws1 = intel_sub_group_bf16_bf16_matrix_mad_k16(aw1, sb, ws1); \
            o1  = intel_sub_group_bf16_bf16_matrix_mad_k16(aq1, sb, o1); \
        } \
        \
        const global ushort* u_chunk = wy_u + c128; \
        const uint8 ub = qsa_unew_block(u_chunk, vcol, t8, L, ws0, ws1); \
        intel_sub_group_block_write8(U_pk + (q * 4 + vg) * 64, ub); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        \
        /* 3. O = O0 + QK@Unew (4 input token chunks) and store */ \
        if (write_out) { \
            const global uint* QKu = (global const uint*)(wy_qk) + \
                ((long)hv * n_chunks + c) * 2048; \
            __attribute__((opencl_unroll_hint(1))) \
            for (int tc = 0; tc < 4; ++tc) { \
                const int8 bu = as_int8(intel_sub_group_block_read8(U_pk + (tc * 4 + vg) * 64)); \
                const int col = tc * 8 + lane; \
                const int8 aqk0 = qsa_load_a8(QKu, tbase,     32, col, L); \
                const int8 aqk1 = qsa_load_a8(QKu, tbase + 8, 32, col, L); \
                o0 = intel_sub_group_bf16_bf16_matrix_mad_k16(aqk0, bu, o0); \
                o1 = intel_sub_group_bf16_bf16_matrix_mad_k16(aqk1, bu, o1); \
            } \
            qsa_store_o8(o_out, (long)(t0 + tbase), Hv * 128, hv * 128 + vcol, L - tbase, o0); \
            qsa_store_o8(o_out, (long)(t0 + tbase + 8), Hv * 128, hv * 128 + vcol, L - (tbase + 8), o1); \
        } \
        \
        /* 4. S = g_end*S + Kd^T @ Unew */ \
        s0 *= g_end; s1 *= g_end; s2 *= g_end; s3 *= g_end; \
        const global uint* Kdu = (global const uint*)(wy_kd) + c128 / 2; \
        __attribute__((opencl_unroll_hint(1))) \
        for (int tc = 0; tc < 4; ++tc) { \
            const int8 bu = as_int8(intel_sub_group_block_read8(U_pk + (tc * 4 + vg) * 64)); \
            const int8 ak0 = qsa_load_kd8(Kdu, q * 32 +  0, tc, lane, L); \
            const int8 ak1 = qsa_load_kd8(Kdu, q * 32 +  8, tc, lane, L); \
            const int8 ak2 = qsa_load_kd8(Kdu, q * 32 + 16, tc, lane, L); \
            const int8 ak3 = qsa_load_kd8(Kdu, q * 32 + 24, tc, lane, L); \
            s0 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak0, bu, s0); \
            s1 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak1, bu, s1); \
            s2 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak2, bu, s2); \
            s3 = intel_sub_group_bf16_bf16_matrix_mad_k16(ak3, bu, s3); \
        } \
        if (S_IS_BF16 && c + 1 < n_chunks) { \
            s0 = qsa_round_bf16_f8(s0); s1 = qsa_round_bf16_f8(s1); \
            s2 = qsa_round_bf16_f8(s2); s3 = qsa_round_bf16_f8(s3); \
        } \
    } \
    \
    if (commit_state) { \
        if (S_IS_BF16) { \
            global ushort* spb = (global ushort*)sp; \
            vstore8(intel_convert_bfloat168_as_ushort8(s0), 0,  spb +  0); \
            vstore8(intel_convert_bfloat168_as_ushort8(s1), 0,  spb +  8); \
            vstore8(intel_convert_bfloat168_as_ushort8(s2), 0,  spb + 16); \
            vstore8(intel_convert_bfloat168_as_ushort8(s3), 0,  spb + 24); \
        } else { \
            global float* spf = (global float*)sp; \
            vstore8(s0, 0,  spf +  0); \
            vstore8(s1, 0,  spf +  8); \
            vstore8(s2, 0,  spf + 16); \
            vstore8(s3, 0,  spf + 24); \
        } \
    } \
}

QSA8_WY_RECUR(qwen4_gdn_wy_recur_c64,       float,  0)
QSA8_WY_RECUR(qwen4_gdn_wy_recur_c64_bf16s, ushort, 1)
#undef QSA8_WY_RECUR
// ===== 4. GDN WY prep =====
// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// T5 static prototype: DG2 / Xe-HPG SG8 native-DPAS GDN WY prep
// (replacement for qwen4_gdn_wy_prep_c64; SG16 FMA shim + 2D block IO shim).
//
// Contract matches qwen4_gdn_wy_prep_c64:
//   qkv_conv [M, 2*Hk*128 + Hv*128] BF16 (V at 2*Hk*128 + hv*128)
//   q_norm,k_norm [M,Hk,128] FP32, dec_in,bet_in [M,Hv] FP32
//   wy_w [Hv,n_chunks,64,128] BF16   wy_u [Hv,n_chunks,64,128] BF16
//   wy_kd [Hv,n_chunks,128,64] BF16  wy_qd [Hv,n_chunks,64,128] BF16
//   wy_qk [Hv,n_chunks,64,64] BF16   chunk_g_end [Hv,n_chunks] FP32
// Grid (n_chunks, Hv, 1), Local (64,1,1) = 8 SG8 (one per 8-token block bi).
//
// SG8 bf16 DPAS M=8,N=8,K=16 layout:
//   A lane l word m = half2(A[row m, k=2l], A[row m, k=2l+1])
//   B lane c word w = half2(B[k=2w, col c], B[k=2w+1, col c])
//   C lane c comp m = sum_k A[m,k]*B[k,c]
//
// SLM (< 52 KiB): K_B 16 KiB, Q_B 16 KiB (reused as K_T/V_T 16 KiB),
// Ablk/Tblk 2 x 36 blocks x 256 B = 18 KiB, G/bet < 1 KiB.  No 2D block IO
// or flat-LSC builtins; all SLM operand loads are 1-D block reads.
//
// Algorithm:
//   0. exact FP32 G/bet scan (8-lane sub-group scan across 8 SGs)
//   1. stage BF16 K/Q [token block][dim chunk][word][row], write wy_qd
//   2. K@K^T and Q@K^T via SG8 DPAS -> Ablk (raw A=I+A lower), wy_qk
//   3. exact FP32 8x8 block triangular inversion T=(I+A)^-1 in Tblk
//      (diag blocks in parallel by SG bi; off-diagonal by block distance)
//   4. wy_kd transposed
//   5. SG8 DPAS W=T@(bet*exp(G)*K) and U=T@(bet*V) with A=T*scale, B=K/V
//      staged as [dim block 16][token chunk 4][word 8][dim lane 8].


inline float qsa_p_bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }
inline ushort qsa_p_f32_to_bf16(float f) { return intel_convert_bfloat16_as_ushort(f); }

inline uint qsa_p_pair(float a, float b) {
    return (uint)qsa_p_f32_to_bf16(a) | ((uint)qsa_p_f32_to_bf16(b) << 16);
}

inline int qsa_tri(int bi, int jb) { return ((bi * (bi + 1)) >> 1) + jb; }

// float8 block (lane=column, component=row) helpers on packed 8x8 blocks.
inline float8 qsa_blk_load(local const float* restrict blk) {
    return as_float8(intel_sub_group_block_read8((local const uint*)blk));
}

inline void qsa_blk_store(local float* restrict blk, float8 v) {
    intel_sub_group_block_write8((local uint*)blk, as_uint8(v));
}

// acc += A @ B; acc column-lane (lane=column c, row r), A/B 8x8 row-major blocks.
inline void qsa_mul8_acc(local const float* restrict Ablk, local const float* restrict Bblk,
                         float acc[8]) {
    const float8 av = qsa_blk_load(Ablk);
    const float8 bv = qsa_blk_load(Bblk);
    float a[8], b[8];
    a[0] = av.s0; a[1] = av.s1; a[2] = av.s2; a[3] = av.s3;
    a[4] = av.s4; a[5] = av.s5; a[6] = av.s6; a[7] = av.s7;
    b[0] = bv.s0; b[1] = bv.s1; b[2] = bv.s2; b[3] = bv.s3;
    b[4] = bv.s4; b[5] = bv.s5; b[6] = bv.s6; b[7] = bv.s7;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float bk = b[k];
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            acc[r] = fma(sub_group_broadcast(a[r], k), bk, acc[r]);
    }
}

// out = A @ acc_reg (B held in registers as column-lane float acc[8]).
inline void qsa_mul8_regB(local const float* restrict Ablk, const float acc[8], float out[8]) {
    const float8 av = qsa_blk_load(Ablk);
    float a[8];
    a[0] = av.s0; a[1] = av.s1; a[2] = av.s2; a[3] = av.s3;
    a[4] = av.s4; a[5] = av.s5; a[6] = av.s6; a[7] = av.s7;
    #pragma unroll
    for (int r = 0; r < 8; ++r) out[r] = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float bk = acc[k];
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            out[r] = fma(sub_group_broadcast(a[r], k), bk, out[r]);
    }
}

inline int8 qsa_pack_i8_8(uint w0, uint w1, uint w2, uint w3,
                          uint w4, uint w5, uint w6, uint w7) {
    return (int8)(as_int(w0), as_int(w1), as_int(w2), as_int(w3),
                  as_int(w4), as_int(w5), as_int(w6), as_int(w7));
}

inline int8 qsa_pack_u8_8(uint8 v) {
    return (int8)(as_int(v.s0), as_int(v.s1), as_int(v.s2), as_int(v.s3),
                  as_int(v.s4), as_int(v.s5), as_int(v.s6), as_int(v.s7));
}

// T operand A for one token chunk tc: lane l = input token pair (2l,2l+1),
// word m = T*sc at output token row i0+m for that pair.
inline int8 qsa_build_ta(local const float* restrict Tt, int bi, int tc, int lane,
                         local const float* restrict G, local const float* restrict bet,
                         int L, int use_exp) {
    const int j0 = tc * 16 + 2 * lane;
    const int j1 = j0 + 1;
    const int jb = j0 >> 3;
    const int col = j0 & 7;
    float sc0 = 0.0f, sc1 = 0.0f;
    if (j0 < L) sc0 = use_exp ? (bet[j0] * native_exp(G[j0])) : bet[j0];
    if (j1 < L) sc1 = use_exp ? (bet[j1] * native_exp(G[j1])) : bet[j1];
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
    if (jb <= bi) {
        const local float* tb = Tt + qsa_tri(bi, jb) * 64 + col;
        w0 = qsa_p_pair(tb[0 * 8 + 0] * sc0, tb[0 * 8 + 1] * sc1);
        w1 = qsa_p_pair(tb[1 * 8 + 0] * sc0, tb[1 * 8 + 1] * sc1);
        w2 = qsa_p_pair(tb[2 * 8 + 0] * sc0, tb[2 * 8 + 1] * sc1);
        w3 = qsa_p_pair(tb[3 * 8 + 0] * sc0, tb[3 * 8 + 1] * sc1);
        w4 = qsa_p_pair(tb[4 * 8 + 0] * sc0, tb[4 * 8 + 1] * sc1);
        w5 = qsa_p_pair(tb[5 * 8 + 0] * sc0, tb[5 * 8 + 1] * sc1);
        w6 = qsa_p_pair(tb[6 * 8 + 0] * sc0, tb[6 * 8 + 1] * sc1);
        w7 = qsa_p_pair(tb[7 * 8 + 0] * sc0, tb[7 * 8 + 1] * sc1);
    }
    return qsa_pack_i8_8(w0, w1, w2, w3, w4, w5, w6, w7);
}

__attribute__((intel_reqd_sub_group_size(8)))
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void qwen4_gdn_wy_prep_c64(
    global const ushort* restrict qkv_conv,    // [M, 2*Hk*128 + Hv*128] BF16
    global const float*  restrict q_norm,      // [M, Hk, 128] FP32
    global const float*  restrict k_norm,      // [M, Hk, 128] FP32
    global const float*  restrict dec_in,      // [M, Hv] FP32
    global const float*  restrict bet_in,      // [M, Hv] FP32
    global ushort*       restrict wy_w,        // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_u,        // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_kd,       // [Hv, n_chunks, 128, 64] BF16
    global ushort*       restrict wy_qd,       // [Hv, n_chunks, 64, 128] BF16
    global ushort*       restrict wy_qk,       // [Hv, n_chunks, 64, 64] BF16
    global float*        restrict chunk_g_end, // [Hv, n_chunks] FP32
    const int M,
    const int Hk,
    const int Hv,
    const int n_chunks
) {
    const int ch   = (int)get_group_id(0);
    const int hv_idx = (int)get_group_id(1);
    const int lid  = (int)get_local_id(0);  // 0..63
    const int sg   = lid >> 3;              // 0..7
    const int lane = lid & 7;               // 0..7
    const int hk   = hv_idx / (Hv / Hk);
    const int t0   = ch * 64;
    const int L    = min(64, M - t0);
    const int qk_dim = 2 * Hk * 128;
    const int c_qkv  = qk_dim + Hv * 128;
    const int i0     = sg * 8;
    const int bi     = sg;
    const long c128  = ((long)hv_idx * n_chunks + ch) * (64 * 128);
    const long c64   = ((long)hv_idx * n_chunks + ch) * (64 * 64);
    const long ckd   = ((long)hv_idx * n_chunks + ch) * (128 * 64);

    local uint  K_B[8 * 8 * 64]  __attribute__((aligned(64))); // 16 KiB
    local uint  Q_B[16 * 4 * 64] __attribute__((aligned(64))); // 16 KiB (reused K_T/V_T)
    local float Tblk[36 * 64]    __attribute__((aligned(64))); // 9 KiB
    local float Ablk[36 * 64]    __attribute__((aligned(64))); // 9 KiB
    local float G_slm[64];
    local float bet_slm[64];
    local float sg_sum[8];

    // 0. exact FP32 cumulative log-decay G and beta
    if (lid < 64) {
        float g_i = 0.0f, bt = 0.0f;
        if (lid < L) {
            g_i = log(fmax(dec_in[(long)(t0 + lid) * Hv + hv_idx], 1e-30f));
            bt  = bet_in[(long)(t0 + lid) * Hv + hv_idx];
        }
        const float g_scan = sub_group_scan_inclusive_add(g_i);
        if (lane == 7) sg_sum[sg] = g_scan;
        G_slm[lid] = g_scan;
        bet_slm[lid] = bt;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 64) {
        float prefix = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) if (s < sg) prefix += sg_sum[s];
        G_slm[lid] += prefix;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float G_end = G_slm[L - 1];
    if (lid == 0) chunk_g_end[(long)hv_idx * n_chunks + ch] = native_exp(G_end);
    const float eg = (i0 + lane < L) ? native_exp(G_slm[i0 + lane]) : 0.0f;

    // 1. stage BF16 K/Q (unscaled) into K_B/Q_B and emit wy_qd (Q*exp(G))
    {
        const int tloc = i0 + lane;
        const bool valid = (tloc < L);
        const long qrow = ((long)(t0 + tloc) * Hk + hk) * 128;
        const long qdst_row = (long)tloc; // token row within chunk
        #pragma unroll 1
        for (int dc = 0; dc < 8; ++dc) {
            uint kw[8], qw[8], qd[8];
            const int d = dc * 16;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float k0 = 0.f, k1 = 0.f, q0 = 0.f, q1 = 0.f;
                if (valid) {
                    k0 = k_norm[qrow + d + 2 * e];     k1 = k_norm[qrow + d + 2 * e + 1];
                    q0 = q_norm[qrow + d + 2 * e];     q1 = q_norm[qrow + d + 2 * e + 1];
                }
                kw[e] = qsa_p_pair(k0, k1);
                qw[e] = qsa_p_pair(q0, q1);
                qd[e] = qsa_p_pair(q0 * eg, q1 * eg);
            }
            intel_sub_group_block_write8(K_B + (bi * 8 + dc) * 64,
                (uint8)(kw[0], kw[1], kw[2], kw[3], kw[4], kw[5], kw[6], kw[7]));
            intel_sub_group_block_write8(Q_B + (bi * 8 + dc) * 64,
                (uint8)(qw[0], qw[1], qw[2], qw[3], qw[4], qw[5], qw[6], qw[7]));
            global uint* qdout = (global uint*)(wy_qd + c128) + qdst_row * 64 + dc * 8;
            vstore8((uint8)(qd[0], qd[1], qd[2], qd[3], qd[4], qd[5], qd[6], qd[7]), 0, qdout);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. K@K^T and Q@K^T -> raw A lower blocks + wy_qk
    {
        const long qk_chunk = c64; // ushorts per chunk = 64*64
        #pragma unroll 1
        for (int jb = 0; jb < 8; ++jb) {
            float8 aa = (float8)(0.f), qa = (float8)(0.f);
            if (jb <= bi) {
                #pragma unroll 1
                for (int dc = 0; dc < 8; ++dc) {
                    const int8 ak = as_int8(vload8(0,
                        (local const uint*)(K_B + (bi * 8 + dc) * 64) + lane * 8));
                    const int8 aq = as_int8(vload8(0,
                        (local const uint*)(Q_B + (bi * 8 + dc) * 64) + lane * 8));
                    const int8 bk = as_int8(intel_sub_group_block_read8(
                        K_B + (jb * 8 + dc) * 64));
                    aa = intel_sub_group_bf16_bf16_matrix_mad_k16(ak, bk, aa);
                    qa = intel_sub_group_bf16_bf16_matrix_mad_k16(aq, bk, qa);
                }
            }
            float tvals[8];
            const int jj = jb * 8 + lane;
            #define QSA_PREP_ROW(M, AR, QR) { \
                const int ii = i0 + (M); \
                const bool vis = (ii < L) && (jj <= ii); \
                const float e = vis ? native_exp(G_slm[ii] - G_slm[jj]) : 0.0f; \
                float v = 0.0f; \
                if (jj < ii) { if (ii < L) v = bet_slm[ii] * e * AR.s##M; } \
                else if (jj == ii) v = 1.0f; \
                tvals[M] = v; \
                const ushort qkv = (vis && jb <= bi) ? qsa_p_f32_to_bf16(e * QR.s##M) : (ushort)0; \
                wy_qk[qk_chunk + (long)ii * 64 + jj] = qkv; \
            }
            QSA_PREP_ROW(0, aa, qa) QSA_PREP_ROW(1, aa, qa)
            QSA_PREP_ROW(2, aa, qa) QSA_PREP_ROW(3, aa, qa)
            QSA_PREP_ROW(4, aa, qa) QSA_PREP_ROW(5, aa, qa)
            QSA_PREP_ROW(6, aa, qa) QSA_PREP_ROW(7, aa, qa)
            #undef QSA_PREP_ROW
            if (jb <= bi) {
                qsa_blk_store(Ablk + qsa_tri(bi, jb) * 64,
                    (float8)(tvals[0], tvals[1], tvals[2], tvals[3],
                             tvals[4], tvals[5], tvals[6], tvals[7]));
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. exact FP32 8x8 block inversion T = (I + A)^-1
    // 3a. diagonal blocks (one per SG)
    {
        const float8 av = qsa_blk_load(Ablk + qsa_tri(bi, bi) * 64);
        float ct[8];
        ct[0] = av.s0; ct[1] = av.s1; ct[2] = av.s2; ct[3] = av.s3;
        ct[4] = av.s4; ct[5] = av.s5; ct[6] = av.s6; ct[7] = av.s7;
        #define QSA_DIAG_STEP(I) { \
            float s = (lane < (I)) ? -ct[I] : ((lane == (I)) ? 1.0f : 0.0f); \
            _Pragma("unroll") \
            for (int m = 0; m < (I); ++m) { \
                const float a_im = sub_group_broadcast(ct[I], m); \
                if (lane < m) s = fma(-a_im, ct[m], s); \
            } \
            ct[I] = s; \
        }
        QSA_DIAG_STEP(1) QSA_DIAG_STEP(2) QSA_DIAG_STEP(3) QSA_DIAG_STEP(4)
        QSA_DIAG_STEP(5) QSA_DIAG_STEP(6) QSA_DIAG_STEP(7)
        #undef QSA_DIAG_STEP
        qsa_blk_store(Tblk + qsa_tri(bi, bi) * 64,
            (float8)(ct[0], ct[1], ct[2], ct[3], ct[4], ct[5], ct[6], ct[7]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3b. off-diagonal blocks by increasing block distance d
    #pragma unroll 1
    for (int d = 1; d < 8; ++d) {
        if (sg < 8 - d) {
            const int jb = sg;
            const int bi2 = sg + d;
            float acc[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            #pragma unroll 1
            for (int m = jb; m < bi2; ++m) {
                qsa_mul8_acc(Ablk + qsa_tri(bi2, m) * 64,
                             Tblk + qsa_tri(m, jb) * 64, acc);
            }
            float out[8];
            qsa_mul8_regB(Tblk + qsa_tri(bi2, bi2) * 64, acc, out);
            #pragma unroll
            for (int r = 0; r < 8; ++r) out[r] = -out[r];
            qsa_blk_store(Tblk + qsa_tri(bi2, jb) * 64,
                (float8)(out[0], out[1], out[2], out[3],
                         out[4], out[5], out[6], out[7]));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 4. wy_kd[k, t] = bf16(bf16(K[t,k]) * exp(G_end - G_t))
    {
        global ushort* kdchunk = wy_kd + ckd;
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const int key = j * 8 + lane;
            ushort8 tmp = (ushort8)(0);
            #define QSA_KD_SET(M) { \
                const int tl = i0 + (M); \
                float val = 0.0f; \
                if (tl < L) { \
                    const float kb = qsa_p_bf16_to_f32(qsa_p_f32_to_bf16( \
                        k_norm[((long)(t0 + tl) * Hk + hk) * 128 + key])); \
                    val = kb * native_exp(G_end - G_slm[tl]); \
                } \
                tmp.s##M = qsa_p_f32_to_bf16(val); \
            }
            QSA_KD_SET(0) QSA_KD_SET(1) QSA_KD_SET(2) QSA_KD_SET(3)
            QSA_KD_SET(4) QSA_KD_SET(5) QSA_KD_SET(6) QSA_KD_SET(7)
            #undef QSA_KD_SET
            vstore8(tmp, 0, kdchunk + (long)key * 64 + i0);
        }
    }

    // 5a. stage K_T (BF16 K) into Q_B: [dim block 16][token chunk 4][word 8][dim lane 8]
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        #pragma unroll 1
        for (int dbi = 0; dbi < 2; ++dbi) {
            const int db = sg * 2 + dbi;
            const int dim = db * 8 + lane;
            #pragma unroll 1
            for (int tc = 0; tc < 4; ++tc) {
                uint w[8];
                #pragma unroll
                for (int ww = 0; ww < 8; ++ww) {
                    const int tl0 = tc * 16 + 2 * ww;
                    const int tl1 = tl0 + 1;
                    float a = 0.f, b = 0.f;
                    if (tl0 < L) a = k_norm[((long)(t0 + tl0) * Hk + hk) * 128 + dim];
                    if (tl1 < L) b = k_norm[((long)(t0 + tl1) * Hk + hk) * 128 + dim];
                    w[ww] = qsa_p_pair(a, b);
                }
                intel_sub_group_block_write8(Q_B + (db * 4 + tc) * 64,
                    (uint8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]));
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // 5b. W = T @ (bet*exp(G)*K)
    {
        const int8 at0 = qsa_build_ta(Tblk, bi, 0, lane, G_slm, bet_slm, L, 1);
        const int8 at1 = qsa_build_ta(Tblk, bi, 1, lane, G_slm, bet_slm, L, 1);
        const int8 at2 = qsa_build_ta(Tblk, bi, 2, lane, G_slm, bet_slm, L, 1);
        const int8 at3 = qsa_build_ta(Tblk, bi, 3, lane, G_slm, bet_slm, L, 1);
        global ushort* wchunk = wy_w + c128;
        #pragma unroll 1
        for (int db = 0; db < 16; ++db) {
            const int8 b0 = as_int8(intel_sub_group_block_read8(Q_B + (db * 4 + 0) * 64));
            const int8 b1 = as_int8(intel_sub_group_block_read8(Q_B + (db * 4 + 1) * 64));
            const int8 b2 = as_int8(intel_sub_group_block_read8(Q_B + (db * 4 + 2) * 64));
            const int8 b3 = as_int8(intel_sub_group_block_read8(Q_B + (db * 4 + 3) * 64));
            float8 acc = intel_sub_group_bf16_bf16_matrix_mad_k16(at0, b0, (float8)(0.f));
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(at1, b1, acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(at2, b2, acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(at3, b3, acc);
            const int dim = db * 8 + lane;
            #define QSA_STW(M) { const int tl = i0 + (M); \
                wchunk[(long)tl * 128 + dim] = (tl < L) ? qsa_p_f32_to_bf16(acc.s##M) : (ushort)0; }
            QSA_STW(0) QSA_STW(1) QSA_STW(2) QSA_STW(3)
            QSA_STW(4) QSA_STW(5) QSA_STW(6) QSA_STW(7)
            #undef QSA_STW
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5c. stage V_T into Q_B, U = T @ (bet*V)
    {
        const int v_base = qk_dim + hv_idx * 128;
        #pragma unroll 1
        for (int dbi = 0; dbi < 2; ++dbi) {
            const int db = sg * 2 + dbi;
            const int dim = db * 8 + lane;
            #pragma unroll 1
            for (int tc = 0; tc < 4; ++tc) {
                uint w[8];
                #pragma unroll
                for (int ww = 0; ww < 8; ++ww) {
                    const int tl0 = tc * 16 + 2 * ww;
                    const int tl1 = tl0 + 1;
                    ushort lo = 0, hi = 0;
                    if (tl0 < L) lo = qkv_conv[(long)(t0 + tl0) * c_qkv + v_base + dim];
                    if (tl1 < L) hi = qkv_conv[(long)(t0 + tl1) * c_qkv + v_base + dim];
                    w[ww] = (uint)lo | ((uint)hi << 16);
                }
                intel_sub_group_block_write8(Q_B + (db * 4 + tc) * 64,
                    (uint8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]));
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const int8 au0 = qsa_build_ta(Tblk, bi, 0, lane, G_slm, bet_slm, L, 0);
        const int8 au1 = qsa_build_ta(Tblk, bi, 1, lane, G_slm, bet_slm, L, 0);
        const int8 au2 = qsa_build_ta(Tblk, bi, 2, lane, G_slm, bet_slm, L, 0);
        const int8 au3 = qsa_build_ta(Tblk, bi, 3, lane, G_slm, bet_slm, L, 0);
        global ushort* uchunk = wy_u + c128;
        #pragma unroll 1
        for (int db = 0; db < 16; ++db) {
            const int8 b0 = as_int8(intel_sub_group_block_read8(Q_B + (db * 4 + 0) * 64));
            const int8 b1 = as_int8(intel_sub_group_block_read8(Q_B + (db * 4 + 1) * 64));
            const int8 b2 = as_int8(intel_sub_group_block_read8(Q_B + (db * 4 + 2) * 64));
            const int8 b3 = as_int8(intel_sub_group_block_read8(Q_B + (db * 4 + 3) * 64));
            float8 acc = intel_sub_group_bf16_bf16_matrix_mad_k16(au0, b0, (float8)(0.f));
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(au1, b1, acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(au2, b2, acc);
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(au3, b3, acc);
            const int dim = db * 8 + lane;
            #define QSA_STU(M) { const int tl = i0 + (M); \
                uchunk[(long)tl * 128 + dim] = (tl < L) ? qsa_p_f32_to_bf16(acc.s##M) : (ushort)0; }
            QSA_STU(0) QSA_STU(1) QSA_STU(2) QSA_STU(3)
            QSA_STU(4) QSA_STU(5) QSA_STU(6) QSA_STU(7)
            #undef QSA_STU
        }
    }
}
#endif // XE_TARGET_DG2

// ===== 2b. QSA indexer score: bit-exact M=1..8 decode path =====
// The SG16 qwen4_qsa_indexer_score_xmx_bf16 kernel uses the DG2 FMA shim and spills on
// acm_g10. This SIMT kernel reproduces its FP32 FMA chain exactly (dims 0..127 ascending,
// then ReLU and heads 0..3 summed in order), so scores are bit-identical while running
// without the SG16 shim. Grid: (ceil(score_stride/64), M, 1), Local: (64,1,1).
// One workgroup covers 64 consecutive K groups of one query row. Q (4 heads x 128 BF16 =
// 1 KiB per row) is the same for every thread in the group, so the group expands it to FP32
// once into SLM (2 KiB) instead of re-expanding the same BF16 pairs in every group thread.
// Every FMA below uses the same operands in the same per-head ascending-dim order.
// The early exits before the barrier depend only on group-uniform values (m, group id, positions[m], score_stride).
__attribute__((reqd_work_group_size(64, 1, 1)))
kernel void qwen4_qsa_indexer_score_exact_bf16(
    global const ushort* restrict iq_in,
    global const ushort* restrict k_pool,
    global const int*    restrict positions,
    global float*        restrict scores_out,
    const int M,
    const int score_stride
) {
    local uint q_slm[4 * 128];
    const int lid = (int)get_local_id(0);
    const int m = (int)get_group_id(1);
    if (m >= M) return;
    const int g_base = (int)get_group_id(0) * 64;
    const int comp = (positions[m] + 1) >> 2;
    const int lim = min(comp, score_stride);
    if (g_base >= lim) return;

    // 64 lanes x one uint4 (4 BF16 pairs = 8 dims) cover the [4,128] BF16 query row exactly.
    // Store the expanded FP32 bit patterns as uint so the transfer is bit-exact for any payload.
    const uint4 qv = ((global const uint4*)(iq_in + (long)m * 512))[lid];
    q_slm[lid * 8 + 0] = (qv.x & 0xffffu) << 16;
    q_slm[lid * 8 + 1] = qv.x & 0xffff0000u;
    q_slm[lid * 8 + 2] = (qv.y & 0xffffu) << 16;
    q_slm[lid * 8 + 3] = qv.y & 0xffff0000u;
    q_slm[lid * 8 + 4] = (qv.z & 0xffffu) << 16;
    q_slm[lid * 8 + 5] = qv.z & 0xffff0000u;
    q_slm[lid * 8 + 6] = (qv.w & 0xffffu) << 16;
    q_slm[lid * 8 + 7] = qv.w & 0xffff0000u;
    barrier(CLK_LOCAL_MEM_FENCE);

    const int g = g_base + lid;
    if (g >= lim) return;
    local const uint* q0u = q_slm + 0 * 128;
    local const uint* q1u = q_slm + 1 * 128;
    local const uint* q2u = q_slm + 2 * 128;
    local const uint* q3u = q_slm + 3 * 128;
    global const uint* kp  = (global const uint*)(k_pool + (long)g * 128);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 8
    for (int w = 0; w < 64; ++w) {
        const uint kw = kp[w];
        const float k0 = as_float((kw & 0xffffu) << 16);
        const float k1 = as_float(kw & 0xffff0000u);
        const int d = w * 2;
        const float q00 = as_float(q0u[d]), q01 = as_float(q0u[d + 1]);
        const float q10 = as_float(q1u[d]), q11 = as_float(q1u[d + 1]);
        const float q20 = as_float(q2u[d]), q21 = as_float(q2u[d + 1]);
        const float q30 = as_float(q3u[d]), q31 = as_float(q3u[d + 1]);
        a0 = fma(k0, q00, a0);
        a1 = fma(k0, q10, a1);
        a2 = fma(k0, q20, a2);
        a3 = fma(k0, q30, a3);
        a0 = fma(k1, q01, a0);
        a1 = fma(k1, q11, a1);
        a2 = fma(k1, q21, a2);
        a3 = fma(k1, q31, a3);
    }
    float sum = fmax(a0, 0.0f);
    sum += fmax(a1, 0.0f);
    sum += fmax(a2, 0.0f);
    sum += fmax(a3, 0.0f);
    scores_out[(long)m * score_stride + g] = sum * 0.08838834764831845f;
}
