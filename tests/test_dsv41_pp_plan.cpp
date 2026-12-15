// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for ds_plan_pipeline (DeepSeek-V4.1 --pp planner): no GPU.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_dsv41_pp_plan.cpp src/deepseek_v41_model.cpp
//       src/deepseek_v41_engram.cpp src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread
// Shapes follow the released model: 40 layers; layer bytes from the checkpoint arithmetic (dense ~0.36 GiB, MXFP4
// routed experts 384 x 13.5 MiB ~ 5.1 GiB per layer at H 5120 / I 2304); cards of 32 GiB (B70) and 24 GiB (B60).
#include "deepseek_v41_model.hpp"

#include <cstdio>
#include <numeric>
#include <string>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("  FAIL %s:%d %s :: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static constexpr uint64_t GiB = 1ull << 30;

static DsPipelinePlanInput model_in(std::vector<uint64_t> caps, double expert_gib = 5.1, double dense_gib = 0.36) {
    DsPipelinePlanInput in;
    for (int l = 0; l < 40; ++l) {
        in.layer_dense.push_back((uint64_t)(dense_gib * GiB));
        in.layer_bytes.push_back((uint64_t)((dense_gib + expert_gib) * GiB));
    }
    in.first_extra = (uint64_t)(1.3 * GiB);
    in.last_extra = (uint64_t)(1.3 * GiB);
    in.device_cap = std::move(caps);
    return in;
}

static void check_cover(const DsPipelinePlan& p, int L, const char* tag) {
    bool ok = p.stages >= 1 && p.begin.front() == 0 && p.end.back() == L;
    for (int k = 0; k < p.stages; ++k) ok &= p.end[(size_t)k] > p.begin[(size_t)k] && (k == 0 || p.begin[(size_t)k] == p.end[(size_t)k - 1]);
    CHECK(ok, "%s: stages must cover every layer once, contiguous, >= 1 layer each", tag);
}

static void show(const DsPipelinePlan& p, const char* tag) {
    std::printf("  %-34s", tag);
    for (int k = 0; k < p.stages; ++k)
        std::printf(" [%d-%d %.0f/%.0fG %s]", p.begin[(size_t)k], p.end[(size_t)k] - 1, p.need[(size_t)k] / (double)GiB,
                    p.cap[(size_t)k] / (double)GiB, p.resident[(size_t)k] ? "res" : "off");
    std::printf("\n");
}

int main() {
    const uint64_t B70 = 30 * GiB, B60 = 22 * GiB;   // usable after the 2 GiB reserve
    // 1x B70: one stage, offload
    {
        auto p = ds_plan_pipeline(model_in({B70}), 0);
        show(p, "1x B70 auto");
        check_cover(p, 40, "1x");
        CHECK(p.stages == 1 && !p.resident[0], "1x B70 must be one offloading stage");
    }
    // 2x B70: --pp 2 splits evenly, both offload; auto uses both (nothing fits)
    {
        auto p = ds_plan_pipeline(model_in({B70, B70}), 2);
        show(p, "2x B70 --pp 2");
        check_cover(p, 40, "2x");
        const int a = p.end[0] - p.begin[0], b = p.end[1] - p.begin[1];
        CHECK(std::abs(a - b) <= 1, "equal cards must get equal layer counts (got %d / %d)", a, b);
        auto q = ds_plan_pipeline(model_in({B70, B70}), 0);
        CHECK(q.stages == 2, "auto with nothing fitting must use every device (got %d)", q.stages);
    }
    // 8x B70 (240 GiB): 40 x 5.46 + 2.6 = 221 GiB fits -> auto picks the fewest cards with everything resident
    {
        auto p = ds_plan_pipeline(model_in({B70, B70, B70, B70, B70, B70, B70, B70}), 0);
        show(p, "8x B70 auto");
        check_cover(p, 40, "8x");
        bool res = true;
        for (bool r : p.resident) res &= r;
        CHECK(res, "8x B70 auto must hold every expert resident");
        CHECK(p.stages == 8, "221 GiB needs all 8 cards of 30 GiB (got %d)", p.stages);
    }
    // smaller experts (XeBit3 ~3.26 bpw: 3.25 GiB/layer, 3.61 GiB with dense): 147 GiB in all. 5 cards hold 150 GiB by
    // sum, but whole layers do not pack (8 layers + embed = 30.2 GiB > 30), so the fewest resident split is 6 cards
    {
        auto p = ds_plan_pipeline(model_in({B70, B70, B70, B70, B70, B70, B70, B70}, 3.25), 0);
        show(p, "8x B70 auto, XeBit3 experts");
        check_cover(p, 40, "8x x3");
        bool res = true;
        for (bool r : p.resident) res &= r;
        CHECK(res && p.stages == 6, "XeBit3 on 8x B70: 6 resident stages expected (got %d)", p.stages);
    }
    // heterogeneous B70 + B60: layers follow capacity
    {
        auto p = ds_plan_pipeline(model_in({B70, B60}), 2);
        show(p, "B70 + B60 --pp 2");
        check_cover(p, 40, "het");
        CHECK(p.end[0] - p.begin[0] > p.end[1] - p.begin[1], "the bigger card must get more layers");
    }
    // 4x B60
    {
        auto p = ds_plan_pipeline(model_in({B60, B60, B60, B60}), 4);
        show(p, "4x B60 --pp 4");
        check_cover(p, 40, "4x B60");
    }
    // a card too small for its dense share fails closed with a clear message
    {
        bool threw = false;
        try { ds_plan_pipeline(model_in({2 * GiB}), 1); } catch (const std::exception& e) { threw = true; std::printf("  refused: %.120s\n", e.what()); }
        CHECK(threw, "a stage that cannot hold its dense weights must be refused");
        threw = false;
        try { ds_plan_pipeline(model_in({B70}), 2); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "--pp larger than the device count must be refused");
    }
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
