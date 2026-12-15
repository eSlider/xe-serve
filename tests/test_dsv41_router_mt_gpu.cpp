// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU check and microbenchmark of the DeepSeek-V4.1 multi-token prefill router (dsv41_router_mt_logits +
// dsv41_router_mt_topk) against dsv41_router (bit-identical selected expert ids and routing weights, 0 mismatches).
//
// Shapes: H = 5120, E = 384 top-6 (norm_topk on, route_scale 1.5 and 2.5) and E = 128 top-3,
// S = 17, 100, 512, 4096, 8192, plus exact-tie and near-tie cases (duplicate expert rows with equal or
// 1-ulp-different biases), and a microbenchmark at S = 8192, E = 384, H = 5120.
// Small-S path (decode, verify, DSpark drafts): dsv41_router_sm_logits + dsv41_router_mt_topk at S = 1..16,
// same checks, and a microbenchmark at S = 1, 5, 16 against dsv41_router.
//
// usage: test_dsv41_router_mt_gpu <kernel_dir> [device_idx=0]

#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

constexpr int H = 5120, kMaxE = 512, kMaxTop = 16, kMaxS = 8192;
// Launch geometries of kernels/deepseek_v41_ops.cl: RTR_M = 8, RTR_E = 4 (64 experts per work-group), RTR_TK = 8.

struct Dev {
    L0Runtime& rt;
    void* up(const void* src, size_t bytes) {
        void* p = rt.alloc_device(std::max<size_t>(bytes, 64), 64);
        if (bytes) { rt.h2d(p, src, bytes); rt.sync(); }
        return p;
    }
    void put(void* p, const void* src, size_t bytes) { rt.h2d(p, src, bytes); rt.sync(); }
    template <typename T> std::vector<T> down(void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    try {
        L0Runtime rt(dev);
        std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
        ze_module_handle_t mds = rt.load_module(kdir, "deepseek_v41_ops");
        ze_module_handle_t mds128 = rt.load_module(kdir, "deepseek_v41_ops_decode128");
        ze_kernel_handle_t k_ref = rt.get_kernel(mds, "dsv41_router");
        ze_kernel_handle_t k_logits = rt.get_kernel(mds, "dsv41_router_mt_logits");
        ze_kernel_handle_t k_topk = rt.get_kernel(mds, "dsv41_router_mt_topk");
        ze_kernel_handle_t k_logits128 = rt.get_kernel(mds128, "dsv41_router_mt_logits");
        ze_kernel_handle_t k_topk128 = rt.get_kernel(mds128, "dsv41_router_mt_topk");
        ze_kernel_handle_t k_sm = rt.get_kernel(mds, "dsv41_router_sm_logits");
        ze_kernel_handle_t k_sm128 = rt.get_kernel(mds128, "dsv41_router_sm_logits");
        Dev d{rt};

        std::mt19937 rng(20261214u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint16_t> hx((size_t)kMaxS * H);
        std::vector<uint16_t> hw((size_t)kMaxE * H);
        for (auto& v : hx) v = f32_to_bf16(nd(rng));
        for (auto& v : hw) v = f32_to_bf16(nd(rng));
        std::vector<float> hb(kMaxE);
        std::uniform_real_distribution<float> ub(0.0f, 0.05f);
        for (auto& v : hb) v = ub(rng);

        void* dx = d.up(hx.data(), hx.size() * 2);
        void* dw = d.up(hw.data(), hw.size() * 2);
        void* db = d.up(hb.data(), hb.size() * 4);
        void* di_ref = rt.alloc_device((size_t)kMaxS * kMaxTop * 4, 64);
        void* di_mt = rt.alloc_device((size_t)kMaxS * kMaxTop * 4, 64);
        void* w_ref = rt.alloc_device((size_t)kMaxS * kMaxTop * 4, 64);
        void* w_mt = rt.alloc_device((size_t)kMaxS * kMaxTop * 4, 64);
        void* di_128 = rt.alloc_device((size_t)kMaxS * kMaxTop * 4, 64);
        void* w_128 = rt.alloc_device((size_t)kMaxS * kMaxTop * 4, 64);
        void* dscore = rt.alloc_device((size_t)kMaxS * kMaxE * 4, 64);

        struct Case { int S, E, top; int norm; float scale; const char* tag; };
        const std::vector<Case> cases = {
            {17, 384, 6, 1, 1.5f, "base"},    {100, 384, 6, 1, 1.5f, "base"},   {512, 384, 6, 1, 1.5f, "base"},
            {4096, 384, 6, 1, 1.5f, "base"},  {8192, 384, 6, 1, 1.5f, "base"},
            {17, 384, 6, 1, 2.5f, "base"},    {100, 384, 6, 1, 2.5f, "base"},   {512, 384, 6, 1, 2.5f, "base"},
            {4096, 384, 6, 1, 2.5f, "base"},  {8192, 384, 6, 1, 2.5f, "base"},
            {17, 128, 3, 1, 1.0f, "base"},    {100, 128, 3, 1, 1.0f, "base"},   {512, 128, 3, 1, 1.0f, "base"},
            {4096, 128, 3, 1, 1.0f, "base"},  {8192, 128, 3, 1, 1.0f, "base"},
            {17, 128, 3, 0, 1.5f, "base"},    {100, 128, 3, 0, 1.5f, "base"},
            {100, 384, 16, 0, 1.0f, "top16"},
        };

        auto compare = [&](const Case& cs, const char* tag, bool expect_tie_ids) {
            const size_t n_idx = (size_t)cs.S * cs.top;
            rt.launch(k_ref, (uint32_t)cs.S, 1, 1, 256, 1, 1, dx, dw, db, di_ref, w_ref, H, cs.E, cs.top, cs.norm, cs.scale);
            rt.launch(k_logits, (uint32_t)((cs.E + 63) / 64), (uint32_t)((cs.S + 7) / 8), 1, 256, 1, 1,
                      dx, dw, dscore, cs.S, H, cs.E);
            rt.launch(k_topk, (uint32_t)((cs.S + 7) / 8), 1, 1, 128, 1, 1, dscore, db, di_mt, w_mt,
                      cs.S, cs.E, cs.top, cs.norm, cs.scale);
            rt.launch(k_logits128, (uint32_t)((cs.E + 63) / 64), (uint32_t)((cs.S + 7) / 8), 1, 256, 1, 1,
                      dx, dw, dscore, cs.S, H, cs.E);
            rt.launch(k_topk128, (uint32_t)((cs.S + 7) / 8), 1, 1, 128, 1, 1, dscore, db, di_128, w_128,
                      cs.S, cs.E, cs.top, cs.norm, cs.scale);
            const auto ri = d.down<int32_t>(di_ref, n_idx);
            const auto mi = d.down<int32_t>(di_mt, n_idx);
            const auto m128 = d.down<int32_t>(di_128, n_idx);
            const auto rw = d.down<uint32_t>(w_ref, n_idx);
            const auto mw = d.down<uint32_t>(w_mt, n_idx);
            const auto w128 = d.down<uint32_t>(w_128, n_idx);
            size_t bad_id = 0, bad_w = 0, bad_id128 = 0, bad_w128 = 0;
            for (size_t i = 0; i < n_idx; ++i) {
                if (ri[i] != mi[i]) ++bad_id;
                if (rw[i] != mw[i]) ++bad_w;
                if (ri[i] != m128[i]) ++bad_id128;
                if (rw[i] != w128[i]) ++bad_w128;
            }
            CHECK(bad_id128 == 0 && bad_w128 == 0, "%s S=%d E=%d top=%d 128-module: id diff %zu weight diff %zu",
                  tag, cs.S, cs.E, cs.top, bad_id128, bad_w128);
            bool tie_ok = true;
            if (expect_tie_ids) {
                for (size_t i = 0; i < n_idx; ++i)
                    if (ri[i] != (int32_t)(i % (size_t)cs.top)) tie_ok = false;
            }
            CHECK(bad_id == 0 && bad_w == 0 && tie_ok, "%s S=%d E=%d top=%d norm=%d scale=%.1f: id diff %zu weight diff %zu tie_ok %d",
                  tag, cs.S, cs.E, cs.top, cs.norm, cs.scale, bad_id, bad_w, (int)tie_ok);
            std::printf("  %-12s S=%5d E=%3d top=%2d norm=%d scale=%.1f | id mismatches %zu, weight-bit mismatches %zu%s\n",
                        tag, cs.S, cs.E, cs.top, cs.norm, cs.scale, bad_id, bad_w, expect_tie_ids ? " (tie ids verified)" : "");
        };

        // Small-S path: sm_logits + mt_topk in both modules against dsv41_router.
        auto compare_sm = [&](const Case& cs, const char* tag, bool expect_tie_ids) {
            const size_t n_idx = (size_t)cs.S * cs.top;
            rt.launch(k_ref, (uint32_t)cs.S, 1, 1, 256, 1, 1, dx, dw, db, di_ref, w_ref, H, cs.E, cs.top, cs.norm, cs.scale);
            rt.launch(k_sm, (uint32_t)((cs.E + 3) / 4), 1, 1, 64, 1, 1, dx, dw, dscore, cs.S, H, cs.E);
            rt.launch(k_topk, (uint32_t)((cs.S + 7) / 8), 1, 1, 128, 1, 1, dscore, db, di_mt, w_mt,
                      cs.S, cs.E, cs.top, cs.norm, cs.scale);
            rt.launch(k_sm128, (uint32_t)((cs.E + 3) / 4), 1, 1, 64, 1, 1, dx, dw, dscore, cs.S, H, cs.E);
            rt.launch(k_topk128, (uint32_t)((cs.S + 7) / 8), 1, 1, 128, 1, 1, dscore, db, di_128, w_128,
                      cs.S, cs.E, cs.top, cs.norm, cs.scale);
            const auto ri = d.down<int32_t>(di_ref, n_idx);
            const auto mi = d.down<int32_t>(di_mt, n_idx);
            const auto m128 = d.down<int32_t>(di_128, n_idx);
            const auto rw = d.down<uint32_t>(w_ref, n_idx);
            const auto mw = d.down<uint32_t>(w_mt, n_idx);
            const auto w128 = d.down<uint32_t>(w_128, n_idx);
            size_t bad = 0;
            bool tie_ok = true;
            for (size_t i = 0; i < n_idx; ++i) {
                if (ri[i] != mi[i] || rw[i] != mw[i] || ri[i] != m128[i] || rw[i] != w128[i]) ++bad;
                if (expect_tie_ids && ri[i] != (int32_t)(i % (size_t)cs.top)) tie_ok = false;
            }
            CHECK(bad == 0 && tie_ok, "sm %s S=%d E=%d top=%d norm=%d scale=%.1f: %zu mismatches tie_ok %d",
                  tag, cs.S, cs.E, cs.top, cs.norm, cs.scale, bad, (int)tie_ok);
            return bad;
        };
        auto run_sm_cases = [&](const char* tag, bool expect_tie_ids) {
            size_t bad = 0;
            int n = 0;
            for (int S = 1; S <= 16; ++S) {
                for (const Case& cs : {Case{S, 384, 6, 1, 1.5f, tag}, Case{S, 384, 6, 1, 2.5f, tag},
                                       Case{S, 128, 3, 1, 1.0f, tag}, Case{S, 128, 3, 0, 1.5f, tag},
                                       Case{S, 384, 16, 0, 1.0f, tag}, Case{S, 512, 8, 1, 1.5f, tag},
                                       Case{S, 127, 3, 1, 1.0f, tag}}) {
                    if (expect_tie_ids && cs.E != 384) continue;
                    bad += compare_sm(cs, tag, expect_tie_ids);
                    ++n;
                }
            }
            std::printf("  sm %-9s S=1..16, %d cases | id/weight-bit mismatches %zu%s\n", tag, n, bad,
                        expect_tie_ids ? " (tie ids verified)" : "");
        };

        // Random inputs: every shape and mode.
        d.put(dx, hx.data(), hx.size() * 2);
        d.put(dw, hw.data(), hw.size() * 2);
        d.put(db, hb.data(), hb.size() * 4);
        for (const Case& cs : cases) compare(cs, cs.tag, false);
        run_sm_cases("base", false);

        // Exact-tie case: every expert row and bias identical -> all scores equal, top-k must pick ids 0..top-1.
        {
            std::vector<uint16_t> wt((size_t)kMaxE * H);
            for (int e = 0; e < kMaxE; ++e) std::memcpy(wt.data() + (size_t)e * H, hw.data(), (size_t)H * 2);
            std::vector<float> bt(kMaxE, 50.0f);
            d.put(dw, wt.data(), wt.size() * 2);
            d.put(db, bt.data(), bt.size() * 4);
            const Case cs{100, 384, 6, 1, 1.5f, "all-tie"};
            compare(cs, "all-tie", true);
            run_sm_cases("all-tie", true);
        }
        // Near-tie case: experts 0..15 share one row; bias differs by 1..2 ulp around 50.0 (ties in logits),
        // and the remaining experts carry the same bias but their own rows.
        {
            std::vector<uint16_t> wt = hw;
            for (int e = 1; e < 16; ++e) std::memcpy(wt.data() + (size_t)e * H, wt.data(), (size_t)H * 2);
            std::vector<float> bt = hb;
            float base = 50.0f;
            for (int e = 0; e < 16; ++e) {
                uint32_t u;
                std::memcpy(&u, &base, 4);
                u += (uint32_t)(e % 4);   // 0, 1, 2, 3 ulp around 50.0
                std::memcpy(&bt[(size_t)e], &u, 4);
            }
            d.put(dw, wt.data(), wt.size() * 2);
            d.put(db, bt.data(), bt.size() * 4);
            for (int S : {17, 100, 512}) {
                const Case cs{S, 384, 6, 1, 2.5f, "near-tie"};
                compare(cs, "near-tie", false);
            }
            run_sm_cases("near-tie", false);
            // Restore the random weights and bias.
            d.put(dw, hw.data(), hw.size() * 2);
            d.put(db, hb.data(), hb.size() * 4);
        }

        // Microbenchmark at S = 8192, E = 384, H = 5120 (bit-identical seed data above).
        {
            const int S = 8192, E = 384, top = 6;
            const size_t n_idx = (size_t)S * top;
            auto launch_ref = [&] {
                rt.launch(k_ref, (uint32_t)S, 1, 1, 256, 1, 1, dx, dw, db, di_ref, w_ref, H, E, top, 1, 1.5f);
            };
            auto launch_logits = [&] {
                rt.launch(k_logits, (uint32_t)((E + 63) / 64), (uint32_t)((S + 7) / 8), 1, 256, 1, 1,
                          dx, dw, dscore, S, H, E);
            };
            auto launch_topk = [&] {
                rt.launch(k_topk, (uint32_t)((S + 7) / 8), 1, 1, 128, 1, 1, dscore, db, di_mt, w_mt,
                          S, E, top, 1, 1.5f);
            };
            auto launch_logits128 = [&] {
                rt.launch(k_logits128, (uint32_t)((E + 63) / 64), (uint32_t)((S + 7) / 8), 1, 256, 1, 1,
                          dx, dw, dscore, S, H, E);
            };
            auto launch_topk128 = [&] {
                rt.launch(k_topk128, (uint32_t)((S + 7) / 8), 1, 1, 128, 1, 1, dscore, db, di_128, w_128,
                          S, E, top, 1, 1.5f);
            };
            auto launch_mt = [&] {
                launch_logits();
                launch_topk();
            };
            auto launch_mt128 = [&] {
                launch_logits128();
                launch_topk128();
            };
            auto time_kernel = [&](auto&& fn) {
                std::vector<double> t;
                for (int rep = 0; rep < 1 + 5; ++rep) {
                    rt.sync();
                    const auto t0 = std::chrono::steady_clock::now();
                    fn();
                    rt.sync();
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    if (rep >= 1) t.push_back(ms);
                }
                return median(t);
            };
            constexpr int kWarm = 2, kReps = 9;
            std::vector<double> t_ref, t_mt, t_mt128;
            for (int rep = 0; rep < kWarm + kReps; ++rep) {
                for (int v = 0; v < 3; ++v) {
                    const int which = (v + rep) % 3;
                    rt.sync();
                    const auto t0 = std::chrono::steady_clock::now();
                    if (which == 0) launch_ref();
                    else if (which == 1) launch_mt();
                    else launch_mt128();
                    rt.sync();
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    if (rep >= kWarm) (which == 0 ? t_ref : (which == 1 ? t_mt : t_mt128)).push_back(ms);
                }
            }
            // Verify the timed outputs once more.
            const auto ri = d.down<int32_t>(di_ref, n_idx);
            const auto mi = d.down<int32_t>(di_mt, n_idx);
            const auto m128 = d.down<int32_t>(di_128, n_idx);
            const auto rw = d.down<uint32_t>(w_ref, n_idx);
            const auto mw = d.down<uint32_t>(w_mt, n_idx);
            const auto w128 = d.down<uint32_t>(w_128, n_idx);
            size_t bad_id = 0, bad_w = 0, bad_id128 = 0, bad_w128 = 0;
            for (size_t i = 0; i < n_idx; ++i) {
                if (ri[i] != mi[i]) ++bad_id;
                if (rw[i] != mw[i]) ++bad_w;
                if (ri[i] != m128[i]) ++bad_id128;
                if (rw[i] != w128[i]) ++bad_w128;
            }
            CHECK(bad_id == 0 && bad_w == 0 && bad_id128 == 0 && bad_w128 == 0,
                  "timed S=8192 run differs: 256 id %zu w %zu, 128 id %zu w %zu", bad_id, bad_w, bad_id128, bad_w128);
            const double mr = median(t_ref), mm = median(t_mt), mm128 = median(t_mt128);
            const double ml = time_kernel(launch_logits), mt = time_kernel(launch_topk);
            const double ml128 = time_kernel(launch_logits128), mt128 = time_kernel(launch_topk128);
            std::printf("\n[bench] S=%d E=%d H=%d top=%d (median, sync around each launch)\n", S, E, H, top);
            std::printf("  dsv41_router           : %.3f ms\n", mr);
            std::printf("  router_mt_logits (256) : %.3f ms\n", ml);
            std::printf("  router_mt_topk   (256) : %.3f ms\n", mt);
            std::printf("  router_mt both   (256) : %.3f ms  (%.2fx)\n", mm, mr / mm);
            std::printf("  router_mt_logits (128) : %.3f ms\n", ml128);
            std::printf("  router_mt_topk   (128) : %.3f ms\n", mt128);
            std::printf("  router_mt both   (128) : %.3f ms  (%.2fx)\n", mm128, mr / mm128);
        }
        // Microbenchmark of the small-S path at S = 1, 5, 16 (E = 384, top 6): dsv41_router vs sm_logits + mt_topk.
        {
            const int E = 384, top = 6;
            std::printf("\n[bench] small S, E=%d H=%d top=%d (median of 9, sync around each launch)\n", E, H, top);
            for (int S : {1, 5, 16}) {
                std::vector<double> t_ref, t_sm;
                for (int rep = 0; rep < 2 + 9; ++rep) {
                    for (int v = 0; v < 2; ++v) {
                        const int which = (v + rep) % 2;
                        rt.sync();
                        const auto t0 = std::chrono::steady_clock::now();
                        if (which == 0) {
                            rt.launch(k_ref, (uint32_t)S, 1, 1, 256, 1, 1, dx, dw, db, di_ref, w_ref, H, E, top, 1, 1.5f);
                        } else {
                            rt.launch(k_sm, (uint32_t)((E + 3) / 4), 1, 1, 64, 1, 1, dx, dw, dscore, S, H, E);
                            rt.launch(k_topk, (uint32_t)((S + 7) / 8), 1, 1, 128, 1, 1, dscore, db, di_mt, w_mt,
                                      S, E, top, 1, 1.5f);
                        }
                        rt.sync();
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        if (rep >= 2) (which == 0 ? t_ref : t_sm).push_back(ms);
                    }
                }
                const double mr = median(t_ref), ms = median(t_sm);
                std::printf("  S=%2d  dsv41_router %.3f ms | sm_logits + mt_topk %.3f ms (%.2fx)\n", S, mr, ms, mr / ms);
            }
        }
        rt.sync();
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
