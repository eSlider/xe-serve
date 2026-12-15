// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Real-shape GPU check and microbenchmark of the DeepSeek-V4.1 grouped prefill MoE path (S > 16 rows) against the
// per-expert path it replaces. Random EXL3 mul1 experts sit in an expert slab exactly as in the VRAM expert pool
// (9 parts per slot at 256-byte aligned offsets), H = 5120, I = 2304, bits2 = 4 (2.0 bpw) and 5 (2.5 bpw).
//
//   per-expert: DeepseekV41Model::moe() EXL3 loop. Per expert (ascending) and row tile of min(largest expert, 512) rows:
//               gather + exl3_linear_raw x 3 (Dec / INT8 prefill / INT8 strip by tile rows) + dsv41_swiglu
//               + dsv41_moe_accum_bf16, then dsv41_moe_finish_bf16.
//   grouped:    DeepseekV41Model::moe_exl3_grouped_prefill(): dsv41_moe_plan + per wave dsv41_moe_block_tables and
//               dsv41_moe_prefill_block (src/dsv41_moe_prefill.hpp, the launches the model runs), then the same finish.
// Checks per bitrate and routing case: FP32 accumulator and BF16 output bit-identical, every tile family present where
// the case needs it, and 0 B spill on every new kernel. Reports the per-layer time of both paths (host sync before and
// after, AB/BA interleaved, median) including the grouped path's host planning and table upload. With
// XE_SERVE_TS_PROFILE=1 it also prints the per-kernel GPU split of one run of each path.
//
// usage: test_dsv41_grouped_prefill_moe_gpu <kernel_dir> [device_idx=0] [reps=9]

#include "../src/dsv41_moe_prefill.hpp"
#include "../src/exl3_dense_prefill.hpp"
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

constexpr int H = 5120, I = 2304, kTop = 6, kSlots = 64;
constexpr float kSwigluLimit = 10.0f;
constexpr Dsv41MoeLimits kLimits{4096, 512, 8};   // DeepseekV41Model::kGroupedPrefillLimits
constexpr Dsv41Exl3PathCfg kCfg{true, true};       // strip engine on, INT8 prefill (the model's defaults)
static const char* const kAllBits[kExl3NumAllBitrates] = {"b4", "b5", "b6", "b7", "b8", "b10", "b12", "b14", "b16"};

// Pairs sorted by expert ascending, tokens ascending within an expert (DeepseekV41Model::moe() grouping).
struct Routing {
    int S = 0, k = 0, P = 0;
    std::vector<int> experts, first;   // touched experts ascending, first pair of each (+ P)
    std::vector<int32_t> tok, ord;     // per pair token, per token pair ids in ascending expert order
    std::vector<float> pw;             // per pair routing weight
};

static Routing make_routing(int E, const std::vector<std::vector<int>>& ids, const std::vector<std::vector<float>>& w) {
    Routing r;
    r.S = (int)ids.size();
    r.k = (int)ids[0].size();
    r.P = r.S * r.k;
    std::vector<std::vector<std::pair<int, float>>> by_e((size_t)E);
    for (int t = 0; t < r.S; ++t)
        for (int j = 0; j < r.k; ++j) by_e[(size_t)ids[(size_t)t][(size_t)j]].push_back({t, w[(size_t)t][(size_t)j]});
    r.ord.assign((size_t)r.P, 0);
    std::vector<int> ord_pos((size_t)r.S, 0);
    for (int e = 0; e < E; ++e) {
        if (by_e[(size_t)e].empty()) continue;
        r.experts.push_back(e);
        r.first.push_back((int)r.tok.size());
        for (const auto& [t, wt] : by_e[(size_t)e]) {   // tokens ascending (pushed in token order)
            r.ord[(size_t)t * r.k + (size_t)ord_pos[(size_t)t]++] = (int)r.tok.size();
            r.tok.push_back(t);
            r.pw.push_back(wt);
        }
    }
    r.first.push_back(r.P);
    return r;
}

// S tokens with k distinct experts each, expert e routed exactly cnt[e] times (sum = S * k, every cnt <= S): each token
// takes the k experts with the most remaining rows, then the token ids are shuffled so expert rows are scattered.
static std::vector<std::vector<int>> route_counts(const std::vector<int>& cnt, int S, int k, std::mt19937& rng) {
    std::vector<int> rem = cnt, idx(cnt.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<std::vector<int>> ids((size_t)S);
    for (int t = 0; t < S; ++t) {
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return rem[(size_t)a] > rem[(size_t)b]; });
        for (int j = 0; j < k; ++j) {
            ids[(size_t)t].push_back(idx[(size_t)j]);
            --rem[(size_t)idx[(size_t)j]];
        }
    }
    std::shuffle(ids.begin(), ids.end(), rng);
    return ids;
}

// S tokens with k distinct experts each, drawn from a skewed popularity (weight 1 / (rank + 8)) over E experts.
static std::vector<std::vector<int>> route_skewed(int E, int S, int k, std::mt19937& rng) {
    std::vector<double> pop((size_t)E);
    for (int e = 0; e < E; ++e) pop[(size_t)e] = 1.0 / (e + 8.0);
    std::shuffle(pop.begin(), pop.end(), rng);
    std::vector<std::vector<int>> ids((size_t)S);
    for (int t = 0; t < S; ++t) {
        std::vector<double> p = pop;
        for (int j = 0; j < k; ++j) {
            std::discrete_distribution<int> d(p.begin(), p.end());
            const int e = d(rng);
            ids[(size_t)t].push_back(e);
            p[(size_t)e] = 0.0;
        }
    }
    return ids;
}

struct Case {
    std::string name;
    int E = 0, S = 0, wave_max = 0;
    std::vector<std::vector<int>> ids;
    int fams = -1;   // expected tile families (bit 0 Dec, 1 I8, 2 Strip); -1: not checked (random routing)
};
constexpr int kDec = 1, kI8 = 2, kStrip = 4;

struct Bench {
    explicit Bench(L0Runtime& r) : rt(r) {}
    L0Runtime& rt;
    // per-expert path
    ze_kernel_handle_t k_in_f16 = nullptr, k_in_i8 = nullptr, k_dec = nullptr, k_pre_i8 = nullptr;
    ze_kernel_handle_t k_swiglu = nullptr, k_accum = nullptr, k_gather = nullptr, k_finish = nullptr;
    Exl3DpKernels dp;
    // grouped path
    Dsv41MoePrefillKernels kp;
    Dsv41ExpertSlab es;
    int bits2 = 0;
    // data
    void *x = nullptr, *ys = nullptr, *acc = nullptr;
    // per-expert scratch (tile_cap <= 512 rows)
    void *xg = nullptr, *gp_e = nullptr, *up_e = nullptr, *hp_e = nullptr, *yp_e = nullptr;
    void *a_f16 = nullptr, *xi8 = nullptr, *sx = nullptr, *xhat = nullptr, *strip = nullptr;
    // pair tables: old numbering (per-expert), new numbering (grouped)
    void *d_tok = nullptr, *d_pw = nullptr, *d_tok_n = nullptr, *d_pw_n = nullptr, *d_ord_n = nullptr, *d_tab = nullptr;
    size_t d_tab_cap = 0;
    int32_t* h_tab = nullptr;
    size_t h_tab_cap = 0;
    // grouped scratch (bounded by the limits, sized for the largest plan)
    Dsv41MoePrefillBufs gb;
    size_t gb_cap[12] = {};

    void* slab_at(int slot) const { return (uint8_t*)es.slab + (size_t)slot * es.slot_bytes; }

    // exl3_linear_raw(x, ..., y, M, N, Kd, bits2, out_f32 = false) of DeepseekV41Model.
    void linear(const void* xin, int slot, int part, void* y, int M, int N, int Kd) {
        uint8_t* base = (uint8_t*)slab_at(slot);
        void* w = base + es.off[(size_t)part * 3];
        void* suh = base + es.off[(size_t)part * 3 + 1];
        void* svh = base + es.off[(size_t)part * 3 + 2];
        const Dsv41Exl3Path path = dsv41_exl3_path(kCfg, M, N, Kd, bits2, false);
        if (path == Dsv41Exl3Path::StripI8) {
            Exl3DpScratch s{};
            s.strip = strip;
            s.a_i8 = xi8;
            s.sx = sx;
            s.xhat = xhat;
            Exl3DpPart p{};
            p.x = xin; p.suh = suh; p.w_pack = w; p.svh = svh; p.out = y;
            p.M = M; p.N = N; p.K = Kd; p.bits2 = bits2;
            p.ldc = N; p.col_off = 0; p.apply_h128 = 1;
            exl3_dp_launch_part(rt, dp, s, Exl3DpPath::StripInt8, p);
        } else if (path == Dsv41Exl3Path::PreI8) {
            rt.launch(k_in_i8, (uint32_t)M, 1u, 1u, 128u, 1u, 1u, xin, suh, xi8, sx, xhat, M, Kd);
            rt.launch(k_pre_i8, (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                      xi8, sx, xhat, w, svh, y, M, N, Kd, 1);
        } else if (path == Dsv41Exl3Path::Dec) {
            rt.launch(k_in_f16, (uint32_t)(Kd / 128), (uint32_t)M, 1u, 16u, 1u, 1u, xin, suh, a_f16, M, Kd);
            rt.launch(k_dec, (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u, a_f16, w, svh, y, M, N, Kd, 1);
        } else {
            throw std::runtime_error("test: unexpected EXL3 path");
        }
    }

    void run_per_expert(const Routing& r, const std::vector<int>& slot_of, void* out) {
        const int S = r.S;
        rt.memset_zero(acc, (size_t)S * H * 4);
        int max_ne = 0;
        for (size_t i = 0; i + 1 < r.first.size(); ++i) max_ne = std::max(max_ne, r.first[i + 1] - r.first[i]);
        const int tile_cap = std::max(1, std::min(max_ne, kDsv41MoeRowTile));
        for (size_t i = 0; i < r.experts.size(); ++i) {
            const int a = r.first[i], ne = r.first[i + 1] - a, slot = slot_of[i];
            for (int t0 = 0; t0 < ne; t0 += tile_cap) {
                const int nt = std::min(tile_cap, ne - t0), pa = a + t0;
                const void* x_in = (const uint8_t*)x + (size_t)r.tok[(size_t)pa] * H * 2;
                if (nt > 1) {
                    rt.launch(k_gather, (uint32_t)((H + 255) / 256), (uint32_t)nt, 1u, 256u, 1u, 1u,
                              x, (uint8_t*)d_tok + (size_t)pa * 4, xg, nt, H);
                    x_in = xg;
                }
                linear(x_in, slot, 0, gp_e, nt, I, H);
                linear(x_in, slot, 1, up_e, nt, I, H);
                rt.launch(k_swiglu, (uint32_t)((I + 15) / 16), (uint32_t)nt, 1u, 16u, 1u, 1u,
                          gp_e, up_e, (uint8_t*)d_pw + (size_t)pa * 4, hp_e, I, kSwigluLimit, 1);
                linear(hp_e, slot, 2, yp_e, nt, H, I);
                rt.launch(k_accum, (uint32_t)((H + 15) / 16), (uint32_t)nt, 1u, 16u, 1u, 1u,
                          yp_e, (uint8_t*)d_tok + (size_t)pa * 4, acc, nt, H, 0);
            }
        }
        rt.launch(k_finish, (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u, acc, ys, out, S, H);
    }

    // Device scratch i of the grouped path, grown to `bytes` (callers sync first: no launch may still read it).
    void* grow(int i, void* p, size_t bytes) {
        if (gb_cap[i] >= bytes) return p;
        if (p) rt.free_device(p, gb_cap[i]);
        gb_cap[i] = bytes;
        return rt.alloc_device(bytes, 4096);
    }

    // DeepseekV41Model::moe_exl3_grouped_prefill() with every expert resident (slot_of), after the pair renumbering.
    // tok_new: pair tokens in the new numbering.
    void run_grouped(const Routing& r, const Dsv41MoePlan& plan, const std::vector<int>& slot_of_all,
                     const std::vector<int32_t>& tok_new, int wave_max, void* out) {
        gb.sz = dsv41_moe_scratch_sizes(plan, H, I);
        gb.q8 = (uint8_t*)grow(0, gb.q8, gb.sz.q8);
        gb.sx = (uint8_t*)grow(1, gb.sx, gb.sz.sx);
        gb.xh = (uint8_t*)grow(2, gb.xh, gb.sz.xh);
        gb.gp = grow(3, gb.gp, gb.sz.gp);
        gb.up = grow(4, gb.up, gb.sz.up);
        gb.a8d = grow(5, gb.a8d, gb.sz.a8d);
        gb.sxd = grow(6, gb.sxd, gb.sz.sxd);
        gb.xhd = grow(7, gb.xhd, gb.sz.xhd);
        gb.a_g = grow(8, gb.a_g, gb.sz.a_g);
        gb.a_u = grow(9, gb.a_u, gb.sz.a_u);
        gb.a_d = grow(10, gb.a_d, gb.sz.a_d);
        gb.wq = grow(11, gb.wq, gb.sz.wq);
        Dsv41MoeBlockIo io;
        io.x = x;
        io.d_tok = d_tok_n;
        io.d_pw = d_pw_n;
        io.d_ord = d_ord_n;
        io.acc = acc;
        io.H = H;
        io.I = I;
        io.top_k = r.k;
        io.swiglu_limit = kSwigluLimit;
        rt.memset_zero(acc, (size_t)r.S * H * 4);
        const int n = (int)r.experts.size();
        std::vector<int> slot_of((size_t)n, -1), mark((size_t)r.S, -1);
        std::vector<int32_t> tab;
        std::vector<Dsv41MoeBlockTables> tbs;
        size_t bi = 0;
        for (int w0 = 0, wave = 0; w0 < n; w0 += wave_max, ++wave) {
            for (int i = w0; i < std::min(n, w0 + wave_max); ++i) slot_of[(size_t)i] = slot_of_all[(size_t)i];
            tab.clear();
            tbs.clear();
            const size_t b0 = bi;
            for (; bi < plan.blocks.size() && plan.blocks[bi].wave == wave; ++bi)
                tbs.push_back(dsv41_moe_block_tables(plan, (int)bi, slot_of, tok_new.data(), mark, tab));
            if (w0 > 0 || h_tab_cap < tab.size()) rt.sync();
            if (h_tab_cap < tab.size()) {
                if (h_tab) rt.free_host(h_tab);
                h_tab_cap = std::max<size_t>(tab.size() + tab.size() / 2, (size_t)1 << 16);
                h_tab = (int32_t*)rt.alloc_host(h_tab_cap * 4, 64);
            }
            if (d_tab_cap < tab.size() * 4) {
                if (d_tab) rt.free_device(d_tab, d_tab_cap);
                d_tab_cap = std::max<size_t>(tab.size() * 6, (size_t)1 << 18);
                d_tab = rt.alloc_device(d_tab_cap, 256);
            }
            std::memcpy(h_tab, tab.data(), tab.size() * 4);
            rt.h2d(d_tab, h_tab, tab.size() * 4);
            io.d_tab = d_tab;
            for (size_t j = 0; j < tbs.size(); ++j) dsv41_moe_prefill_block(rt, kp, es, gb, plan.blocks[b0 + j], tbs[j], io);
        }
        rt.launch(k_finish, (uint32_t)((H + 15) / 16), (uint32_t)r.S, 1u, 16u, 1u, 1u, acc, ys, out, r.S, H);
    }
};

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static ze_kernel_handle_t no_spill(ze_kernel_handle_t k, const std::string& name) {
    ze_kernel_properties_t kp{};
    kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ze_check(zeKernelGetProperties(k, &kp), name.c_str());
    CHECK(kp.spillMemSize == 0, "%s spills %u B", name.c_str(), (unsigned)kp.spillMemSize);
    return k;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0] [reps=9]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const int reps = argc > 3 ? std::max(1, std::atoi(argv[3])) : 9;
    try {
        L0Runtime rt(dev);
        std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
        ze_module_handle_t m256 = rt.load_module(kdir, "qwen4_exl3", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
        ze_module_handle_t m128 = rt.load_module(kdir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
        ze_module_handle_t mds = rt.load_module(kdir, "deepseek_v41_ops");
        Bench b(rt);
        b.k_in_f16 = rt.get_kernel(m128, "exl3_input_had128_bf16");
        b.k_in_i8 = rt.get_kernel(m128, "exl3_input_had128_actq_g128");
        b.k_swiglu = rt.get_kernel(mds, "dsv41_swiglu");
        b.k_accum = rt.get_kernel(mds, "dsv41_moe_accum_bf16");
        b.k_gather = rt.get_kernel(mds, "dsv41_gather_rows_bf16");
        b.k_finish = rt.get_kernel(mds, "dsv41_moe_finish_bf16");
        b.dp = exl3_dp_load_kernels(rt, kdir, true, b.k_in_f16, b.k_in_i8);
        b.kp.actq = no_spill(rt.get_kernel(m128, "exl3_moe_input_had128_actq_slab_g128"), "exl3_moe_input_had128_actq_slab_g128");
        b.kp.rot = rt.get_kernel(m128, "exl3_moe_input_had128_slab_bf16");
        b.kp.dec_b3 = rt.get_kernel(m128, "exl3_mul1_moe_dec_slab_b3");
        for (size_t i = 0; i < b.kp.dec.size(); ++i)
            b.kp.dec[i] = rt.get_kernel(m128, std::string("exl3_mul1_moe_dec_slab_") + kAllBits[i]);
        for (size_t i = 0; i < b.kp.pre_i8.size(); ++i) {
            const std::string pn = std::string("exl3_mul1_moe_pre_i8_slab_") + kAllBits[i];
            const std::string sn = std::string("exl3_dp_strip_i8_slab_") + kAllBits[i];
            b.kp.pre_i8[i] = no_spill(rt.get_kernel(m256, pn), pn);
            b.kp.strip[i] = no_spill(rt.get_kernel(b.dp.module, sn), sn);
        }
        b.kp.gemm = no_spill(rt.get_kernel(b.dp.module, "exl3_dp_gemm_i8_grp"), "exl3_dp_gemm_i8_grp");
        b.kp.swiglu = b.k_swiglu;
        b.kp.accum = no_spill(rt.get_kernel(mds, "dsv41_moe_accum_block_bf16"), "dsv41_moe_accum_block_bf16");

        std::mt19937 rng(20261214u);
        // Routing cases (k = 6). Row counts cover every family boundary of a 512-row tile: Dec 1..16, I8 17..255 (one
        // and two 128-row work-group tiles), Strip 256..512 (one and two 256-row GEMM tiles), and experts above 512
        // rows whose last tile falls in each family (513 -> 512 + 1, 528 -> 512 + 16, 529 -> 512 + 17, 768 -> 512 + 256).
        std::vector<Case> cases;
        {
            const std::vector<int> ladder = {1, 2, 3, 3, 15, 16, 17, 18, 64, 127, 128, 129, 255, 256, 257, 300, 511, 512,
                                             513, 528, 529, 700, 768, 1024, 1100};   // sum 7776 = 1296 x 6
            const auto ids = route_counts(ladder, 1296, kTop, rng);
            cases.push_back({"ladder", 25, 1296, 25, ids, kDec | kI8 | kStrip});
            cases.push_back({"ladder waves of 4", 25, 1296, 4, ids, kDec | kI8 | kStrip});
        }
        {   // largest expert below 512 rows: tile_cap = 400
            const std::vector<int> c = {400, 380, 300, 260, 255, 200, 150, 128, 129, 100, 58, 40};   // 2400 = 400 x 6
            cases.push_back({"max_ne 400", 12, 400, 12, route_counts(c, 400, kTop, rng), kI8 | kStrip});
        }
        {   // S = 17: experts of 17 rows run INT8 tiles, the rest Dec
            const std::vector<int> c = {17, 17, 17, 17, 17, 15, 2};   // 102 = 17 x 6
            cases.push_back({"S17 boundary", 7, 17, 7, route_counts(c, 17, kTop, rng), kDec | kI8});
        }
        {   // all Dec, more Dec rows than one block holds (1200 > 512)
            std::vector<int> c(96, 12);
            for (int i = 0; i < 48; ++i) ++c[(size_t)(i * 2)];   // 1200 = 200 x 6
            std::uniform_int_distribution<int> ue(0, 95);
            for (int it = 0; it < 400; ++it) {
                const int a = ue(rng), z = ue(rng);
                if (a != z && c[(size_t)a] < 16 && c[(size_t)z] > 1) { ++c[(size_t)a]; --c[(size_t)z]; }
            }
            cases.push_back({"all Dec 96 experts", 96, 200, 96, route_counts(c, 200, kTop, rng), kDec});
        }
        // skewed popularity over all 384 experts (one 8K-token prefill chunk, and half of one)
        cases.push_back({"skewed S=4096", 384, 4096, 384, route_skewed(384, 4096, kTop, rng)});
        cases.push_back({"skewed S=8192", 384, 8192, 384, route_skewed(384, 8192, kTop, rng)});
        cases.push_back({"skewed S=8192 waves of 64", 384, 8192, 64, cases.back().ids});

        int S_max = 0, P_max = 0;
        for (const Case& c : cases) { S_max = std::max(S_max, c.S); P_max = std::max(P_max, c.S * kTop); }
        b.x = rt.alloc_device((size_t)S_max * H * 2, 4096);
        b.ys = rt.alloc_device((size_t)S_max * H * 2, 4096);
        b.acc = rt.alloc_device((size_t)S_max * H * 4, 4096);
        void* out_ref = rt.alloc_device((size_t)S_max * H * 2, 4096);
        void* out_grp = rt.alloc_device((size_t)S_max * H * 2, 4096);
        constexpr int kTile = kDsv41MoeRowTile;
        b.xg = rt.alloc_device((size_t)kTile * H * 2, 4096);
        b.gp_e = rt.alloc_device((size_t)kTile * I * 2, 4096);
        b.up_e = rt.alloc_device((size_t)kTile * I * 2, 4096);
        b.hp_e = rt.alloc_device((size_t)kTile * I * 2, 4096);
        b.yp_e = rt.alloc_device((size_t)kTile * H * 2, 4096);
        b.a_f16 = rt.alloc_device((size_t)kTile * H * 2, 4096);
        b.xi8 = rt.alloc_device((size_t)kTile * H, 4096);
        b.sx = rt.alloc_device((size_t)kTile * (H / 128) * 4, 4096);
        b.xhat = rt.alloc_device((size_t)kTile * (H / 128) * 4, 4096);
        b.strip = rt.alloc_device(exl3_dp_scratch_bytes(), 4096);
        b.d_tok = rt.alloc_device((size_t)P_max * 4, 256);
        b.d_pw = rt.alloc_device((size_t)P_max * 4, 256);
        b.d_tok_n = rt.alloc_device((size_t)P_max * 4, 256);
        b.d_pw_n = rt.alloc_device((size_t)P_max * 4, 256);
        b.d_ord_n = rt.alloc_device((size_t)P_max * 4, 256);
        {
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<uint16_t> hx((size_t)S_max * H), hys((size_t)S_max * H);
            for (auto& v : hx) v = f32_to_bf16(nd(rng));
            for (auto& v : hys) v = f32_to_bf16(0.1f * nd(rng));
            rt.h2d(b.x, hx.data(), hx.size() * 2);
            rt.h2d(b.ys, hys.data(), hys.size() * 2);
            rt.sync();
        }
        const bool ts = std::getenv("XE_SERVE_TS_PROFILE") && std::getenv("XE_SERVE_TS_PROFILE")[0] == '1';

        for (int bits2 : {4, 5}) {
            b.bits2 = bits2;
            const int si = exl3_i8_bits2_index(bits2);
            b.k_dec = rt.get_kernel(m128, std::string("exl3_mul1_dense_dec_") + kAllBits[si]);
            b.k_pre_i8 = rt.get_kernel(m256, std::string("exl3_mul1_dense_pre_i8_") + kAllBits[si]);
            // Slot layout of DeepseekV41Model::load_expert(): (w_pack, suh, svh) x (w1, w3, w2), 256-byte aligned.
            size_t cur = 0;
            for (int pj = 0; pj < 3; ++pj) {
                const size_t N = pj == 2 ? H : I, Kd = pj == 2 ? I : H;
                const size_t sizes[3] = {Kd * N * (size_t)bits2 / 16, Kd * 2, N * 2};
                for (int q = 0; q < 3; ++q) { b.es.off[(size_t)(pj * 3 + q)] = cur; cur = align_up(cur + sizes[q], 256); }
            }
            b.es.slot_bytes = align_up(cur, 4096);
            b.es.bits2 = {bits2, bits2, bits2};
            b.es.slab = rt.alloc_device((size_t)kSlots * b.es.slot_bytes, 4096);
            std::vector<uint8_t> hslot(b.es.slot_bytes);
            uint64_t s64 = 0x9E3779B97F4A7C15ull ^ (uint64_t)bits2;
            auto next = [&]() { s64 ^= s64 << 13; s64 ^= s64 >> 7; s64 ^= s64 << 17; return s64; };
            for (int e = 0; e < kSlots; ++e) {
                for (int pj = 0; pj < 3; ++pj) {
                    const size_t N = pj == 2 ? H : I, Kd = pj == 2 ? I : H;
                    uint64_t* w = (uint64_t*)(hslot.data() + b.es.off[(size_t)pj * 3]);
                    for (size_t i = 0; i < Kd * N * (size_t)bits2 / 128; ++i) w[i] = next();
                    uint16_t* suh = (uint16_t*)(hslot.data() + b.es.off[(size_t)pj * 3 + 1]);
                    for (size_t i = 0; i < Kd; ++i) suh[i] = (next() & 1u) ? 0x3C00u : 0xBC00u;   // +-1.0 f16
                    uint16_t* svh = (uint16_t*)(hslot.data() + b.es.off[(size_t)pj * 3 + 2]);
                    for (size_t i = 0; i < N; ++i) svh[i] = (next() & 1u) ? 0x211Fu : 0xA11Fu;   // +-0.01 f16
                }
                rt.h2d(b.slab_at(e), hslot.data(), b.es.slot_bytes);
                rt.sync();
            }
            std::printf("\n[bits2=%d] %d slots (expert e uses slot e %% %d), slot %zu B\n", bits2, kSlots, kSlots, (size_t)b.es.slot_bytes);
            std::printf("  %-26s %5s %4s %5s | %5s %5s %5s | %4s %5s %6s | %9s %9s %7s | %6s %6s | %8s\n", "case", "S", "E",
                        "wave", "dec", "i8", "strip", "blk", "items", "MiB", "old ms", "grp ms", "speedup", "acc!=", "out!=",
                        "host ms");
            for (const Case& cs : cases) {
                std::uniform_real_distribution<float> uw(0.05f, 0.4f);
                std::vector<std::vector<float>> w((size_t)cs.S, std::vector<float>((size_t)kTop));
                for (auto& row : w) for (auto& v : row) v = uw(rng);
                const Routing r = make_routing(cs.E, cs.ids, w);
                std::vector<int> slot_of(r.experts.size());
                for (size_t i = 0; i < r.experts.size(); ++i) slot_of[i] = r.experts[i] % kSlots;
                const int bits[3] = {bits2, bits2, bits2};

                // grouped path host work of DeepseekV41Model::moe(): plan + pair renumbering
                auto plan_and_renumber = [&](Dsv41MoePlan& plan, std::vector<int32_t>& tok_n, std::vector<float>& pw_n,
                                             std::vector<int32_t>& ord_n) {
                    if (!dsv41_moe_plan(r.first, cs.wave_max, H, I, bits, kCfg, kLimits, plan)) return false;
                    tok_n.assign((size_t)r.P, 0);
                    pw_n.assign((size_t)r.P, 0.0f);
                    ord_n.assign((size_t)r.P, 0);
                    for (int p = 0; p < r.P; ++p) {
                        tok_n[(size_t)plan.perm[(size_t)p]] = r.tok[(size_t)p];
                        pw_n[(size_t)plan.perm[(size_t)p]] = r.pw[(size_t)p];
                    }
                    for (int p = 0; p < r.P; ++p) ord_n[(size_t)p] = plan.perm[(size_t)r.ord[(size_t)p]];
                    return true;
                };
                Dsv41MoePlan plan;
                std::vector<int32_t> tok_n, ord_n;
                std::vector<float> pw_n;
                const bool planned = plan_and_renumber(plan, tok_n, pw_n, ord_n);
                CHECK(planned, "%s bits2=%d: planner refused", cs.name.c_str(), bits2);
                if (!planned) continue;
                std::array<int, 3> fam_rows{};
                for (const Dsv41MoeTile& t : plan.tiles) fam_rows[(size_t)t.fam] += t.rows;
                const int fams = (fam_rows[0] > 0 ? kDec : 0) | (fam_rows[1] > 0 ? kI8 : 0) | (fam_rows[2] > 0 ? kStrip : 0);
                CHECK(cs.fams < 0 || fams == cs.fams, "%s: family rows dec %d i8 %d strip %d", cs.name.c_str(), fam_rows[0],
                      fam_rows[1], fam_rows[2]);
                CHECK(std::all_of(cs.ids.begin(), cs.ids.end(), [](const std::vector<int>& row) {
                          std::vector<int> v = row;
                          std::sort(v.begin(), v.end());
                          return (int)row.size() == kTop && std::adjacent_find(v.begin(), v.end()) == v.end();
                      }), "%s: a token has duplicate experts", cs.name.c_str());
                std::vector<int> waves_of_blocks;
                for (const auto& bl : plan.blocks) waves_of_blocks.push_back(bl.wave);
                CHECK(std::is_sorted(waves_of_blocks.begin(), waves_of_blocks.end()), "%s: blocks out of wave order", cs.name.c_str());

                rt.h2d(b.d_tok, r.tok.data(), (size_t)r.P * 4);
                rt.h2d(b.d_pw, r.pw.data(), (size_t)r.P * 4);
                rt.h2d(b.d_tok_n, tok_n.data(), (size_t)r.P * 4);
                rt.h2d(b.d_pw_n, pw_n.data(), (size_t)r.P * 4);
                rt.h2d(b.d_ord_n, ord_n.data(), (size_t)r.P * 4);
                rt.sync();

                // exactness: FP32 accumulator and BF16 output
                const size_t n_out = (size_t)cs.S * H;
                std::vector<uint32_t> acc_ref(n_out), acc_grp(n_out);
                std::vector<uint16_t> o_ref(n_out), o_grp(n_out);
                b.run_per_expert(r, slot_of, out_ref);
                rt.d2h(acc_ref.data(), b.acc, n_out * 4);
                rt.d2h(o_ref.data(), out_ref, n_out * 2);
                rt.sync();
                b.run_grouped(r, plan, slot_of, tok_n, cs.wave_max, out_grp);
                rt.d2h(acc_grp.data(), b.acc, n_out * 4);
                rt.d2h(o_grp.data(), out_grp, n_out * 2);
                rt.sync();
                size_t nd_acc = 0, nd_out = 0, nz = 0;
                for (size_t i = 0; i < n_out; ++i) {
                    nd_acc += acc_ref[i] != acc_grp[i];
                    nd_out += o_ref[i] != o_grp[i];
                    nz += (acc_ref[i] & 0x7FFFFFFFu) != 0;
                }
                CHECK(nd_acc == 0 && nd_out == 0 && nz > n_out / 2, "%s bits2=%d: %zu acc / %zu out values differ (%zu nonzero)",
                      cs.name.c_str(), bits2, nd_acc, nd_out, nz);

                // time: AB/BA interleaved, host sync before and after each layer; grouped includes its host planning
                std::vector<double> t_old, t_grp, t_host;
                for (int rep = 0; rep < 2 + reps; ++rep) {
                    for (int half = 0; half < 2; ++half) {
                        const bool run_old = (half == 0) == ((rep & 1) == 0);
                        rt.sync();
                        const auto t0 = std::chrono::steady_clock::now();
                        if (run_old) {
                            b.run_per_expert(r, slot_of, out_ref);
                        } else {
                            Dsv41MoePlan pl;
                            std::vector<int32_t> tn, on;
                            std::vector<float> pn;
                            plan_and_renumber(pl, tn, pn, on);
                            const double hms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            if (rep >= 2) t_host.push_back(hms);
                            b.run_grouped(r, pl, slot_of, tn, cs.wave_max, out_grp);
                        }
                        rt.sync();
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        if (rep >= 2) (run_old ? t_old : t_grp).push_back(ms);
                    }
                }
                const double mo = median(t_old), mg = median(t_grp);
                std::printf("  %-26s %5d %4zu %5d | %5d %5d %5d | %4zu %5d %6.1f | %9.3f %9.3f %6.2fx | %6zu %6zu | %8.3f\n",
                            cs.name.c_str(), cs.S, r.experts.size(), cs.wave_max, fam_rows[0], fam_rows[1], fam_rows[2],
                            plan.blocks.size(), plan.max_items, (double)b.gb.sz.total() / (1 << 20), mo, mg, mo / mg,
                            nd_acc, nd_out, median(t_host));
                if (ts) {
                    const std::string tag = cs.name + " bits2=" + std::to_string(bits2);
                    rt.sync();
                    auto t0 = std::chrono::steady_clock::now();
                    rt.ts_begin();
                    b.run_per_expert(r, slot_of, out_ref);
                    rt.sync();
                    rt.ts_dump(("per-expert " + tag).c_str(),
                               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    t0 = std::chrono::steady_clock::now();
                    rt.ts_begin();
                    b.run_grouped(r, plan, slot_of, tok_n, cs.wave_max, out_grp);
                    rt.sync();
                    rt.ts_dump(("grouped " + tag).c_str(),
                               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                std::fflush(stdout);
            }
            rt.free_device(const_cast<void*>(b.es.slab), (size_t)kSlots * b.es.slot_bytes);
        }
        rt.sync();
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
