// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free tests of the DeepSeek-V4.1 grouped prefill MoE planner (src/dsv41_moe_prefill_plan.hpp): the kernel family
// of every projection call, the per-expert tiles, block limits, the pair renumbering, the per-block device tables, the
// scratch bound at any S, and a host model of the FP32 accumulation order (grouped == per-expert bit for bit).
#include "../src/dsv41_moe_prefill_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

constexpr int H = 5120, I = 2304, K = 6;
constexpr Dsv41MoeLimits kLim{4096, 512, 8};
constexpr Dsv41Exl3PathCfg kOn{true, true};
constexpr int kBits4[3] = {4, 4, 4};

// Routing of S tokens over E experts (k distinct each), expert-sorted like DeepseekV41Model::moe().
struct Routing {
    int S = 0, P = 0;
    std::vector<int> first;            // pair offsets of the touched experts (+ P)
    std::vector<int32_t> tok, ord;     // per pair token; per token pair ids in ascending expert order
};

Routing route(int E, int S, double skew, std::mt19937& rng) {
    std::vector<double> pop((size_t)E);
    for (int e = 0; e < E; ++e) pop[(size_t)e] = 1.0 / std::pow(e + 1.0, skew);
    std::shuffle(pop.begin(), pop.end(), rng);
    std::vector<std::vector<int>> by_e((size_t)E);
    for (int t = 0; t < S; ++t) {
        std::vector<double> p = pop;
        for (int j = 0; j < K; ++j) {
            std::discrete_distribution<int> d(p.begin(), p.end());
            const int e = d(rng);
            by_e[(size_t)e].push_back(t);
            p[(size_t)e] = 0.0;
        }
    }
    Routing r;
    r.S = S;
    r.P = S * K;
    r.ord.assign((size_t)r.P, 0);
    std::vector<int> pos((size_t)S, 0);
    for (int e = 0; e < E; ++e) {
        if (by_e[(size_t)e].empty()) continue;
        r.first.push_back((int)r.tok.size());
        for (int t : by_e[(size_t)e]) {
            r.ord[(size_t)t * K + (size_t)pos[(size_t)t]++] = (int)r.tok.size();
            r.tok.push_back(t);
        }
    }
    r.first.push_back(r.P);
    return r;
}

void test_paths() {
    // exl3_linear_raw families for the expert shapes (w1 / w3: N = I, K = H; w2: N = H, K = I)
    check(dsv41_exl3_path(kOn, 16, I, H, 4, false) == Dsv41Exl3Path::Dec, "16 rows -> Dec");
    check(dsv41_exl3_path(kOn, 17, I, H, 4, false) == Dsv41Exl3Path::PreI8, "17 rows -> INT8 prefill");
    check(dsv41_exl3_path(kOn, kExl3DpMinRowsInt8 - 1, H, I, 5, false) == Dsv41Exl3Path::PreI8, "255 rows -> INT8 prefill");
    check(dsv41_exl3_path(kOn, kExl3DpMinRowsInt8, H, I, 5, false) == Dsv41Exl3Path::StripI8, "256 rows -> INT8 strip");
    check(dsv41_exl3_path({false, true}, 512, I, H, 4, false) == Dsv41Exl3Path::PreI8, "strip engine off -> INT8 prefill");
    check(dsv41_exl3_path({true, false}, 17, I, H, 4, false) == Dsv41Exl3Path::PreF16, "FP16 policy -> FP16 prefill");
    check(dsv41_exl3_path({true, false}, kExl3DpMinRowsFp16, I, H, 4, false) == Dsv41Exl3Path::StripF16, "FP16 policy -> FP16 strip");
    check(dsv41_exl3_path(kOn, 512, I, H, 3, false) == Dsv41Exl3Path::PreF16, "b3 above 16 rows -> FP16 prefill");
    check(dsv41_exl3_path(kOn, 512, I, H, 12, false) == Dsv41Exl3Path::PreF16, "b12 below the FP16 strip minimum -> FP16 prefill");
    check(dsv41_exl3_path(kOn, kExl3DpMinRowsFp16, I, H, 12, false) == Dsv41Exl3Path::StripF16, "b12 -> FP16 strip");
    check(dsv41_exl3_path(kOn, 512, I, H, 4, true) == Dsv41Exl3Path::PreI8, "FP32 output never takes a strip");
}

void test_refusals() {
    Dsv41MoePlan plan;
    const std::vector<int> f17 = {0, 17, 40};
    check(dsv41_moe_plan(f17, 8, H, I, kBits4, kOn, kLim, plan), "17 + 23 rows plan");
    check(!dsv41_moe_plan(f17, 8, H, I, kBits4, {true, false}, kLim, plan), "FP16 prefill tiles are refused");
    const int b3[3] = {3, 3, 3};
    check(!dsv41_moe_plan(f17, 8, H, I, b3, kOn, kLim, plan), "b3 above 16 rows is refused");
    const std::vector<int> f16 = {0, 16, 30};
    check(dsv41_moe_plan(f16, 8, H, I, b3, kOn, kLim, plan), "b3 at <= 16 rows is planned (Dec)");
    const int mixed[3] = {4, 4, 12};
    const std::vector<int> f300 = {0, 300};
    check(!dsv41_moe_plan(f300, 8, H, I, mixed, kOn, kLim, plan), "projections in different families are refused");
    check(!dsv41_moe_plan({0}, 8, H, I, kBits4, kOn, kLim, plan), "no expert -> refused");
}

// Tiles, blocks, renumbering and tables of one plan against the rules of the per-expert path.
void check_plan(const Routing& r, int wave_max, const Dsv41MoePlan& plan) {
    const int n = (int)r.first.size() - 1;
    int max_ne = 0;
    for (int i = 0; i < n; ++i) max_ne = std::max(max_ne, r.first[(size_t)i + 1] - r.first[(size_t)i]);
    const int tile_cap = std::max(1, std::min(max_ne, kDsv41MoeRowTile));
    // tiles: the per-expert loop's (expert, t0, nt) in order, each in the family of its row count
    size_t ti = 0;
    bool tiles_ok = true;
    for (int i = 0; i < n; ++i)
        for (int a = r.first[(size_t)i]; a < r.first[(size_t)i + 1]; a += tile_cap) {
            const int nt = std::min(tile_cap, r.first[(size_t)i + 1] - a);
            const Dsv41Exl3Path p = dsv41_exl3_path(kOn, nt, I, H, 4, false);
            const Dsv41MoeFam f = p == Dsv41Exl3Path::Dec ? Dsv41MoeFam::Dec : p == Dsv41Exl3Path::PreI8 ? Dsv41MoeFam::I8 : Dsv41MoeFam::Strip;
            tiles_ok = tiles_ok && ti < plan.tiles.size() && plan.tiles[ti].expert == i && plan.tiles[ti].p0 == a &&
                       plan.tiles[ti].rows == nt && plan.tiles[ti].fam == f;
            ++ti;
        }
    check(tiles_ok && ti == plan.tiles.size(), "tiles equal the per-expert row tiles and their families");
    // blocks: contiguous, whole tiles, one wave, within the limits
    bool blocks_ok = !plan.blocks.empty() && plan.blocks.front().p0 == 0 && plan.blocks.front().t0 == 0;
    int prev_wave = 0;
    for (size_t b = 0; b < plan.blocks.size(); ++b) {
        const Dsv41MoeBlock& bl = plan.blocks[b];
        int np = 0, nd = 0;
        std::set<int> items;
        for (int t = bl.t0; t < bl.t1; ++t) {
            const Dsv41MoeTile& tl = plan.tiles[(size_t)t];
            np += tl.rows;
            if (tl.fam == Dsv41MoeFam::Dec) nd += tl.rows;
            if (tl.fam == Dsv41MoeFam::Strip) items.insert(tl.expert);
            blocks_ok = blocks_ok && tl.expert / wave_max == bl.wave;
        }
        blocks_ok = blocks_ok && np == bl.np && nd == bl.n_dec && (int)items.size() == bl.n_strip_items &&
                    bl.np <= kLim.max_pairs && bl.n_dec <= kLim.max_dec_rows && bl.n_strip_items <= kLim.max_strip_items &&
                    bl.p0 == plan.tiles[(size_t)bl.t0].p0 && bl.wave >= prev_wave;
        if (b + 1 < plan.blocks.size())
            blocks_ok = blocks_ok && plan.blocks[b + 1].t0 == bl.t1 && plan.blocks[b + 1].p0 == bl.p0 + bl.np;
        else
            blocks_ok = blocks_ok && bl.t1 == (int)plan.tiles.size() && bl.p0 + bl.np == r.P;
        prev_wave = bl.wave;
    }
    check(blocks_ok, "blocks are contiguous whole tiles of one wave within the limits");
    // renumbering: a permutation inside each block, Dec pairs first, tile order kept inside each family
    bool perm_ok = (int)plan.perm.size() == r.P;
    for (const Dsv41MoeBlock& bl : plan.blocks) {
        int next_dec = bl.p0, next_q = bl.p0 + bl.n_dec;
        for (int t = bl.t0; t < bl.t1; ++t) {
            const Dsv41MoeTile& tl = plan.tiles[(size_t)t];
            int& next = tl.fam == Dsv41MoeFam::Dec ? next_dec : next_q;
            for (int k = 0; k < tl.rows; ++k) perm_ok = perm_ok && plan.perm[(size_t)(tl.p0 + k)] == next++;
        }
        perm_ok = perm_ok && next_dec == bl.p0 + bl.n_dec && next_q == bl.p0 + bl.np;
    }
    check(perm_ok, "pair renumbering puts Dec pairs first and keeps tile order");
    // tables
    std::vector<int32_t> tok_new((size_t)r.P);
    for (int p = 0; p < r.P; ++p) tok_new[(size_t)plan.perm[(size_t)p]] = r.tok[(size_t)p];
    std::vector<int> slot_of((size_t)n);
    for (int i = 0; i < n; ++i) slot_of[(size_t)i] = 1000 + i;
    std::vector<int> mark((size_t)r.S, -1);
    bool tab_ok = true;
    for (size_t b = 0; b < plan.blocks.size(); ++b) {
        const Dsv41MoeBlock& bl = plan.blocks[b];
        std::vector<int32_t> tab;
        const Dsv41MoeBlockTables tb = dsv41_moe_block_tables(plan, (int)b, slot_of, tok_new.data(), mark, tab);
        const int nq = bl.np - bl.n_dec;
        int dec_rows = 0, i8_rows = 0, strip_rows = 0;
        std::vector<int> pslot_want;
        for (int pass = 0; pass < 2; ++pass)
            for (int t = bl.t0; t < bl.t1; ++t) {
                const Dsv41MoeTile& tl = plan.tiles[(size_t)t];
                if ((tl.fam == Dsv41MoeFam::Dec) == (pass == 0)) pslot_want.insert(pslot_want.end(), (size_t)tl.rows, slot_of[(size_t)tl.expert]);
            }
        tab_ok = tab_ok && std::equal(pslot_want.begin(), pslot_want.end(), tab.begin() + tb.pslot);
        for (int g = 0; g < tb.n_dgrp; ++g) {
            const int32_t* d = tab.data() + tb.dgrp + 3 * g;
            tab_ok = tab_ok && d[2] >= 1 && d[2] <= 16 && d[1] == dec_rows && d[1] + d[2] <= bl.n_dec;
            for (int k = 0; k < d[2]; ++k) tab_ok = tab_ok && tab[(size_t)(tb.pslot + d[1] + k)] == d[0];
            dec_rows += d[2];
        }
        for (int g = 0; g < tb.n_i8t; ++g) {
            const int32_t* d = tab.data() + tb.i8t + 3 * g;
            tab_ok = tab_ok && d[2] >= 1 && d[2] <= kDsv41MoeI8RowTile && d[1] >= 0 && d[1] + d[2] <= nq;
            for (int k = 0; k < d[2]; ++k) tab_ok = tab_ok && tab[(size_t)(tb.pslot + bl.n_dec + d[1] + k)] == d[0];
            i8_rows += d[2];
        }
        for (int g = 0; g < tb.n_srt; ++g) {
            const int32_t* d = tab.data() + tb.srt + 4 * g;
            tab_ok = tab_ok && d[0] >= 0 && d[0] < tb.n_sitem && tab[(size_t)(tb.sitem + d[0])] == d[1] && d[3] >= 1 &&
                     d[3] <= kDsv41MoeStripRowTile && d[2] >= 0 && d[2] + d[3] <= nq;
            for (int k = 0; k < d[3]; ++k) tab_ok = tab_ok && tab[(size_t)(tb.pslot + bl.n_dec + d[2] + k)] == d[1];
            strip_rows += d[3];
        }
        tab_ok = tab_ok && dec_rows == bl.n_dec && i8_rows + strip_rows == nq && tb.n_sitem == bl.n_strip_items;
        std::set<int> toks(tok_new.begin() + bl.p0, tok_new.begin() + bl.p0 + bl.np);
        std::set<int> got(tab.begin() + tb.tok, tab.begin() + tb.tok + tb.n_tok);
        tab_ok = tab_ok && toks == got && (int)toks.size() == tb.n_tok;
    }
    check(tab_ok, "block tables cover every pair once with its slot and family tile");
}

// FP32 accumulation: per-expert (dsv41_moe_accum_bf16 per tile, experts ascending) against the grouped blocks
// (dsv41_moe_accum_block_bf16: each token walks its pairs in combine order and adds those of the block).
void check_accum_order(const Routing& r, const Dsv41MoePlan& plan, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<float> y((size_t)r.P);
    for (float& v : y) v = u(rng) * std::exp2((float)(rng() % 24) - 12.0f);   // wide exponent spread: order matters
    std::vector<float> ref((size_t)r.S, 0.0f), grp((size_t)r.S, 0.0f);
    for (int p = 0; p < r.P; ++p) ref[(size_t)r.tok[(size_t)p]] += y[(size_t)p];
    std::vector<float> y_new((size_t)r.P);
    std::vector<int32_t> tok_new((size_t)r.P), ord_new((size_t)r.P);
    for (int p = 0; p < r.P; ++p) {
        y_new[(size_t)plan.perm[(size_t)p]] = y[(size_t)p];
        tok_new[(size_t)plan.perm[(size_t)p]] = r.tok[(size_t)p];
    }
    for (int i = 0; i < r.P; ++i) ord_new[(size_t)i] = plan.perm[(size_t)r.ord[(size_t)i]];
    std::vector<int> slot_of(r.first.size() - 1, 0), mark((size_t)r.S, -1);
    for (size_t b = 0; b < plan.blocks.size(); ++b) {
        const Dsv41MoeBlock& bl = plan.blocks[b];
        std::vector<int32_t> tab;
        const Dsv41MoeBlockTables tb = dsv41_moe_block_tables(plan, (int)b, slot_of, tok_new.data(), mark, tab);
        for (int q = 0; q < tb.n_tok; ++q) {
            const int t = tab[(size_t)(tb.tok + q)];
            float a = grp[(size_t)t];
            for (int j = 0; j < K; ++j) {
                const int rr = ord_new[(size_t)t * K + (size_t)j] - bl.p0;
                if (rr >= 0 && rr < bl.np) a += y_new[(size_t)(bl.p0 + rr)];
            }
            grp[(size_t)t] = a;
        }
    }
    check(std::memcmp(ref.data(), grp.data(), ref.size() * sizeof(float)) == 0, "grouped FP32 accumulation == per-expert bit for bit");
}

void test_plans() {
    std::mt19937 rng(1017u);
    struct C { int E, S, wave_max; double skew; };
    const C cases[] = {
        {384, 17, 384, 0.0}, {384, 40, 64, 0.5}, {384, 700, 384, 1.0}, {64, 2100, 16, 0.8},
        {384, 8192, 384, 0.6}, {384, 8192, 48, 1.2}, {32, 4096, 32, 0.3},
    };
    for (const C& c : cases) {
        const Routing r = route(c.E, c.S, c.skew, rng);
        Dsv41MoePlan plan;
        check(dsv41_moe_plan(r.first, c.wave_max, H, I, kBits4, kOn, kLim, plan), "plan accepted");
        check_plan(r, c.wave_max, plan);
        check_accum_order(r, plan, rng);
        std::printf("  E=%d S=%d wave_max=%d skew=%.1f: %zu tiles, %zu blocks, max np %d dec %d items %d\n", c.E, c.S,
                    c.wave_max, c.skew, plan.tiles.size(), plan.blocks.size(), plan.max_np, plan.max_dec, plan.max_items);
    }
}

void test_scratch_bound() {
    // Block maxima are capped by the limits, so the scratch does not grow with S.
    Dsv41MoePlan worst;
    worst.max_np = kLim.max_pairs;
    worst.max_q = kLim.max_pairs;
    worst.max_dec = kLim.max_dec_rows;
    worst.max_items = kLim.max_strip_items;
    const size_t bound = dsv41_moe_scratch_sizes(worst, H, I).total();
    std::printf("  scratch bound at H=%d I=%d: %.1f MiB\n", H, I, (double)bound / (1 << 20));
    check(bound <= (size_t)256 << 20, "grouped scratch <= 256 MiB");
    std::mt19937 rng(65536u);
    const Routing r = route(384, 32768, 0.8, rng);
    Dsv41MoePlan plan;
    check(dsv41_moe_plan(r.first, 384, H, I, kBits4, kOn, kLim, plan), "S = 32768 plan accepted");
    check(dsv41_moe_scratch_sizes(plan, H, I).total() <= bound, "S = 32768 scratch within the bound");
    const Dsv41MoeScratchSizes z = dsv41_moe_scratch_sizes(plan, H, I);
    check(z.a8_half % 256 == 0 && z.sx_half % 256 == 0 && z.xh_half % 256 == 0 && z.q8 >= 2 * z.a8_half,
          "w3 halves start 256-byte aligned");
}

}  // namespace

int main() {
    test_paths();
    test_refusals();
    test_plans();
    test_scratch_bound();
    std::printf("test_dsv41_moe_prefill_plan_cpu: %d checks passed\n", g_pass);
    return 0;
}
