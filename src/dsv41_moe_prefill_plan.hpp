// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Grouped routed-expert compute for DeepSeek-V4.1 EXL3 layers at S > 16 rows: pure host planner (no Level Zero).
//
// The per-expert path calls exl3_linear_raw once per (expert, row tile of up to 512 rows, projection). The tile's row
// count M picks one of three kernel families, and their arithmetic differs:
//   Dec    M <= 16                       FP16 activations, exl3_mul1_dense_dec_b*
//   I8     16 < M < strip minimum        per-128-group INT8 activations, exl3_mul1_dense_pre_i8_b* (one FMA per 64-K half)
//   Strip  M >= exl3_dp_min_rows          the same INT8 activations, strip dequant + exl3_dp_gemm_i8 (one FMA per 128-K group)
// The grouped path keeps every tile in its family and every row's arithmetic unchanged, and launches each family once
// per block of pairs instead of once per tile. Inside a block the Dec pairs move to the front (block positions
// [0, n_dec)), so each family owns one contiguous range of the per-pair buffers; the per-token combine order (ascending
// expert) is carried by the remapped order table, not by the pair positions.

#include "exl3_dense_prefill_plan.hpp"
#include "qwen4_exl3.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xe2 {

// Kernel family exl3_linear_raw runs for one projection call of M rows (N outputs, K inputs, bits2).
enum class Dsv41Exl3Path : uint8_t { Dec, PreF16, PreI8, StripI8, StripF16 };

struct Dsv41Exl3PathCfg {
    bool strip_on = false;    // L2-strip engine enabled and loaded (exl3_dp_enable_ && exl3_dp_.ready())
    bool prefill_i8 = true;   // INT8 prefill policy (exl3_prefill_i8_)
};

inline constexpr Dsv41Exl3Path dsv41_exl3_path(const Dsv41Exl3PathCfg& c, int M, int N, int K, int bits2, bool out_f32) noexcept {
    const bool is_b3 = bits2 == 3;
    if (!is_b3 && !out_f32 && c.strip_on) {
        const Exl3PrefillDtype pol = c.prefill_i8 ? Exl3PrefillDtype::Int8 : Exl3PrefillDtype::Fp16;
        const Exl3DpPath p = exl3_dp_choose(pol, /*auto_int8=*/true, bits2, M, N, K, /*is_lm_head=*/false);
        if (p == Exl3DpPath::StripInt8) return Dsv41Exl3Path::StripI8;
        if (p == Exl3DpPath::StripFp16) return Dsv41Exl3Path::StripF16;
    }
    if (!is_b3 && c.prefill_i8 && M > 16 && exl3_i8_bits2_index(bits2) >= 0) return Dsv41Exl3Path::PreI8;
    return M <= 16 ? Dsv41Exl3Path::Dec : Dsv41Exl3Path::PreF16;
}

enum class Dsv41MoeFam : uint8_t { Dec = 0, I8 = 1, Strip = 2 };

// Rows per expert tile of the per-expert path (DeepseekV41Model::moe(): min(largest expert, 512)).
inline constexpr int kDsv41MoeRowTile = 512;
// Rows per work-group of the INT8 prefill kernels (EXL3_DEFINE_DENSE_PRE_I8) and of the strip GEMM (exl3_dp_gemm_i8).
inline constexpr int kDsv41MoeI8RowTile = 128;
inline constexpr int kDsv41MoeStripRowTile = kExl3DpWgTileM;

struct Dsv41MoeTile {
    int expert = 0;   // index into the layer's touched-expert list (ascending expert id)
    int p0 = 0;       // first pair in the expert-sorted pair order
    int rows = 0;
    Dsv41MoeFam fam = Dsv41MoeFam::Dec;
};

struct Dsv41MoeBlock {
    int wave = 0;
    int p0 = 0, np = 0;    // pairs [p0, p0 + np): whole tiles, in both the old and the new numbering
    int n_dec = 0;         // Dec pairs: new positions [p0, p0 + n_dec); INT8 (I8 + Strip) pairs follow
    int t0 = 0, t1 = 0;    // tiles [t0, t1)
    int n_strip_items = 0; // distinct experts with Strip tiles
};

struct Dsv41MoeLimits {
    int max_pairs = 4096;       // pairs per block (per-pair scratch)
    int max_dec_rows = 512;     // Dec rows per block (FP16 activation scratch)
    int max_strip_items = 8;    // experts with Strip tiles per block (dequantized weight scratch)
};

struct Dsv41MoePlan {
    std::vector<Dsv41MoeTile> tiles;
    std::vector<Dsv41MoeBlock> blocks;
    std::vector<int32_t> perm;   // new position of old pair p; a permutation inside each block
    int max_np = 0, max_dec = 0, max_q = 0, max_items = 0;
};

// Splits the experts of a layer into the per-expert path's tiles and the tiles into blocks.
//   first:     pair offsets of the touched experts (size n + 1, ascending expert id; first[n] = P)
//   wave_max:  experts per residency wave (blocks never cross a wave)
//   H, I:      hidden and expert intermediate sizes; bits2: w1, w3, w2 bitrates (shared by every touched expert)
// Returns false when a tile would run a family the grouped path does not implement (FP16 prefill, FP16 strips, b3
// above 16 rows) or when the three projections of a tile disagree; the caller keeps the per-expert path then.
inline bool dsv41_moe_plan(const std::vector<int>& first, int wave_max, int H, int I, const int (&bits2)[3],
                           const Dsv41Exl3PathCfg& cfg, const Dsv41MoeLimits& lim, Dsv41MoePlan& plan) {
    plan = Dsv41MoePlan{};
    const int n = (int)first.size() - 1;
    if (n < 1 || wave_max < 1 || lim.max_pairs < kDsv41MoeRowTile || lim.max_dec_rows < 16 || lim.max_strip_items < 1) return false;
    int max_ne = 0;
    for (int i = 0; i < n; ++i) max_ne = std::max(max_ne, first[(size_t)i + 1] - first[(size_t)i]);
    const int tile_cap = std::max(1, std::min(max_ne, kDsv41MoeRowTile));
    auto family = [&](int rows, Dsv41MoeFam& f) {
        const Dsv41Exl3Path p1 = dsv41_exl3_path(cfg, rows, I, H, bits2[0], false);
        const Dsv41Exl3Path p3 = dsv41_exl3_path(cfg, rows, I, H, bits2[1], false);
        const Dsv41Exl3Path p2 = dsv41_exl3_path(cfg, rows, H, I, bits2[2], false);
        if (p1 != p3 || p1 != p2) return false;
        switch (p1) {
            case Dsv41Exl3Path::Dec:     f = Dsv41MoeFam::Dec;   return true;
            case Dsv41Exl3Path::PreI8:   f = Dsv41MoeFam::I8;    return true;
            case Dsv41Exl3Path::StripI8: f = Dsv41MoeFam::Strip; return true;
            default: return false;
        }
    };
    for (int i = 0; i < n; ++i) {
        const int a = first[(size_t)i], ne = first[(size_t)i + 1] - a;
        for (int t0 = 0; t0 < ne; t0 += tile_cap) {
            Dsv41MoeTile t;
            t.expert = i;
            t.p0 = a + t0;
            t.rows = std::min(tile_cap, ne - t0);
            if (!family(t.rows, t.fam)) return false;
            plan.tiles.push_back(t);
        }
    }
    // Blocks: consecutive tiles of one wave within the pair, Dec-row and strip-item limits.
    Dsv41MoeBlock b;
    int last_strip_expert = -1;
    auto close = [&](int t_end) {
        if (t_end > b.t0) {
            b.t1 = t_end;
            plan.blocks.push_back(b);
        }
    };
    for (int ti = 0; ti < (int)plan.tiles.size(); ++ti) {
        const Dsv41MoeTile& t = plan.tiles[(size_t)ti];
        const int wave = t.expert / wave_max;
        const bool new_item = t.fam == Dsv41MoeFam::Strip && t.expert != last_strip_expert;
        const bool fits = ti > b.t0 && wave == b.wave && b.np + t.rows <= lim.max_pairs &&
                          (t.fam != Dsv41MoeFam::Dec || b.n_dec + t.rows <= lim.max_dec_rows) &&
                          (!new_item || b.n_strip_items < lim.max_strip_items);
        if (!fits && ti > 0) {
            close(ti);
            b = Dsv41MoeBlock{};
            b.t0 = ti;
            b.p0 = t.p0;
            last_strip_expert = -1;
        }
        if (ti == 0) b.p0 = t.p0;
        b.wave = wave;
        b.np += t.rows;
        if (t.fam == Dsv41MoeFam::Dec) b.n_dec += t.rows;
        if (t.fam == Dsv41MoeFam::Strip && t.expert != last_strip_expert) {
            ++b.n_strip_items;
            last_strip_expert = t.expert;
        }
    }
    close((int)plan.tiles.size());
    // Dec pairs first inside each block, then the INT8 pairs, both in tile order.
    plan.perm.assign((size_t)first[(size_t)n], -1);
    for (const Dsv41MoeBlock& blk : plan.blocks) {
        int pos = blk.p0;
        for (int pass = 0; pass < 2; ++pass)
            for (int ti = blk.t0; ti < blk.t1; ++ti) {
                const Dsv41MoeTile& t = plan.tiles[(size_t)ti];
                if ((t.fam == Dsv41MoeFam::Dec) != (pass == 0)) continue;
                for (int r = 0; r < t.rows; ++r) plan.perm[(size_t)(t.p0 + r)] = pos++;
            }
        plan.max_np = std::max(plan.max_np, blk.np);
        plan.max_dec = std::max(plan.max_dec, blk.n_dec);
        plan.max_q = std::max(plan.max_q, blk.np - blk.n_dec);
        plan.max_items = std::max(plan.max_items, blk.n_strip_items);
    }
    return true;
}

// Device scratch of the grouped path, bounded by the plan's block maxima (Dsv41MoeLimits), not by S.
struct Dsv41MoeScratchSizes {
    size_t q8 = 0;         // INT8 activations of w1 | w3 (two halves), then the BF16 w2 outputs of every block pair
    size_t a8_half = 0;    // offset of the w3 half for a block of max_q INT8 rows (per block: aligned nq * H)
    size_t sx = 0, sx_half = 0;   // Sx of w1 | w3, [H / 128, nq] each
    size_t xh = 0, xh_half = 0;   // Xhat of w1 | w3, [nq] each
    size_t gp = 0, up = 0;        // [np, I] BF16 (gp also holds the SwiGLU output)
    size_t a8d = 0, sxd = 0, xhd = 0;   // w2 INT8 activations [nq, I], Sx [I / 128, nq], Xhat [nq]
    size_t a_g = 0, a_u = 0, a_d = 0;   // Dec FP16 activations [n_dec, H] x 2, [n_dec, I]
    size_t wq = 0;                // dequantized INT8 weights of the strip items [items, H * I]
    size_t total() const { return q8 + sx + xh + gp + up + a8d + sxd + xhd + a_g + a_u + a_d + wq; }
};

inline constexpr size_t dsv41_moe_align256(size_t v) noexcept { return (v + 255) / 256 * 256; }

inline Dsv41MoeScratchSizes dsv41_moe_scratch_sizes(const Dsv41MoePlan& plan, int H, int I) {
    const size_t mq = (size_t)plan.max_q, mnp = (size_t)plan.max_np, md = (size_t)plan.max_dec;
    Dsv41MoeScratchSizes z;
    z.a8_half = dsv41_moe_align256(mq * (size_t)H);
    z.q8 = std::max(mnp * (size_t)H * 2, 2 * z.a8_half);
    z.sx_half = dsv41_moe_align256(mq * (size_t)(H / 128) * 4);
    z.sx = 2 * z.sx_half;
    z.xh_half = dsv41_moe_align256(mq * 4);
    z.xh = 2 * z.xh_half;
    z.gp = z.up = mnp * (size_t)I * 2;
    z.a8d = mq * (size_t)I;
    z.sxd = mq * (size_t)(I / 128) * 4;
    z.xhd = mq * 4;
    z.a_g = z.a_u = md * (size_t)H * 2;
    z.a_d = md * (size_t)I * 2;
    z.wq = (size_t)plan.max_items * (size_t)H * (size_t)I;
    return z;
}

// Device tables of one block, as int32 offsets into the wave's table array (all counts may be 0).
struct Dsv41MoeBlockTables {
    int pslot = 0;               // [np] expert slot of every block position
    int dgrp = 0, n_dgrp = 0;    // 3 ints per Dec tile: slot, first block position, rows (1..16)
    int i8t = 0, n_i8t = 0;      // 3 ints per I8 work-group row tile: slot, first INT8 row, rows (1..128)
    int sitem = 0, n_sitem = 0;  // 1 int per Strip item (expert): slot
    int srt = 0, n_srt = 0;      // 4 ints per Strip work-group row tile: item, slot, first INT8 row, rows (1..256)
    int tok = 0, n_tok = 0;      // distinct tokens of the block (any order)
};

// Appends the tables of `blk` to `out`. slot_of[i] is the VRAM slot of touched expert i, tok_new the pair tokens in the
// new numbering, mark a per-token scratch (size >= S, any content < 0 or of an earlier block) updated in place.
inline Dsv41MoeBlockTables dsv41_moe_block_tables(const Dsv41MoePlan& plan, int bi, const std::vector<int>& slot_of,
                                                  const int32_t* tok_new, std::vector<int>& mark,
                                                  std::vector<int32_t>& out) {
    const Dsv41MoeBlock& blk = plan.blocks[(size_t)bi];
    Dsv41MoeBlockTables tb;
    auto slot = [&](const Dsv41MoeTile& t) { return (int32_t)slot_of[(size_t)t.expert]; };
    tb.pslot = (int)out.size();
    for (int pass = 0; pass < 2; ++pass)
        for (int ti = blk.t0; ti < blk.t1; ++ti) {
            const Dsv41MoeTile& t = plan.tiles[(size_t)ti];
            if ((t.fam == Dsv41MoeFam::Dec) != (pass == 0)) continue;
            out.insert(out.end(), (size_t)t.rows, slot(t));
        }
    tb.dgrp = (int)out.size();
    for (int ti = blk.t0; ti < blk.t1; ++ti) {
        const Dsv41MoeTile& t = plan.tiles[(size_t)ti];
        if (t.fam != Dsv41MoeFam::Dec) continue;
        out.insert(out.end(), {slot(t), plan.perm[(size_t)t.p0] - blk.p0, t.rows});
        ++tb.n_dgrp;
    }
    // INT8 rows are numbered from the first INT8 block position (new position - p0 - n_dec).
    auto q_row = [&](const Dsv41MoeTile& t) { return plan.perm[(size_t)t.p0] - blk.p0 - blk.n_dec; };
    tb.i8t = (int)out.size();
    for (int ti = blk.t0; ti < blk.t1; ++ti) {
        const Dsv41MoeTile& t = plan.tiles[(size_t)ti];
        if (t.fam != Dsv41MoeFam::I8) continue;
        for (int r = 0; r < t.rows; r += kDsv41MoeI8RowTile) {
            out.insert(out.end(), {slot(t), q_row(t) + r, std::min(kDsv41MoeI8RowTile, t.rows - r)});
            ++tb.n_i8t;
        }
    }
    tb.sitem = (int)out.size();
    std::vector<int> item_of_tile;
    int last = -1;
    for (int ti = blk.t0; ti < blk.t1; ++ti) {
        const Dsv41MoeTile& t = plan.tiles[(size_t)ti];
        if (t.fam != Dsv41MoeFam::Strip) continue;
        if (t.expert != last) {
            out.push_back(slot(t));
            ++tb.n_sitem;
            last = t.expert;
        }
        item_of_tile.push_back(tb.n_sitem - 1);
    }
    tb.srt = (int)out.size();
    size_t si = 0;
    for (int ti = blk.t0; ti < blk.t1; ++ti) {
        const Dsv41MoeTile& t = plan.tiles[(size_t)ti];
        if (t.fam != Dsv41MoeFam::Strip) continue;
        const int item = item_of_tile[si++];
        for (int r = 0; r < t.rows; r += kDsv41MoeStripRowTile) {
            out.insert(out.end(), {item, slot(t), q_row(t) + r, std::min(kDsv41MoeStripRowTile, t.rows - r)});
            ++tb.n_srt;
        }
    }
    tb.tok = (int)out.size();
    for (int p = blk.p0; p < blk.p0 + blk.np; ++p) {
        const int t = tok_new[p];
        if (mark[(size_t)t] == bi) continue;
        mark[(size_t)t] = bi;
        out.push_back(t);
        ++tb.n_tok;
    }
    return tb;
}

}  // namespace xe2
