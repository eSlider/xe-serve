// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for ds_plan_pipeline (DeepSeek-V4.1 --pp planner) and ds_prefill_chunk (prefill chunk size): no GPU.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_dsv41_pp_plan.cpp src/deepseek_v41_model.cpp
//       src/deepseek_v41_engram.cpp src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread
// Shapes follow the released model: 40 layers; layer bytes from the checkpoint arithmetic (dense ~0.36 GiB, MXFP4
// routed experts 384 x 13.5 MiB ~ 5.1 GiB per layer at H 5120 / I 2304); cards of 32 GiB (B70) and 24 GiB (B60).
#include "deepseek_v41_model.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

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
    // Imported-KV/index mirrors at a stage boundary must count against the stage that imports them (fail closed).
    {
        DsPipelinePlanInput in = model_in({B70, B70});
        auto p0 = ds_plan_pipeline(in, 2);
        const int b = p0.begin[1];
        in.boundary_extra.assign(41, 0);
        in.boundary_extra[(size_t)b] = 3 * GiB;
        auto p1 = ds_plan_pipeline(in, 2);
        check_cover(p1, 40, "boundary mirror");
        CHECK(p1.begin == p0.begin && p1.end == p0.end, "boundary mirror must not move the cut");
        CHECK(p1.need[1] == p0.need[1] + 3 * GiB, "stage 1 need missing the imported mirror (%llu vs %llu)",
              (unsigned long long)p1.need[1], (unsigned long long)(p0.need[1] + 3 * GiB));
        in.boundary_extra[(size_t)b] = in.device_cap[1];   // imported mirror alone exceeds the device
        bool threw = false;
        try { (void)ds_plan_pipeline(in, 2); } catch (const std::exception& e) {
            threw = std::string(e.what()).find("dense weights") != std::string::npos;
        }
        CHECK(threw, "an imported mirror larger than the device must fail closed");
    }
    // Tight expert-slot packing: never exceed cap, keep >= 1 slot per pool when possible, and leave no whole slot unused.
    {
        auto maximal = [&](const std::vector<DsPoolDemand>& pools, const std::vector<int>& slots, uint64_t cap) {
            uint64_t used = 0;
            for (size_t i = 0; i < pools.size(); ++i) {
                CHECK(slots[i] >= 0 && slots[i] <= pools[i].total_experts, "slot count out of range");
                used += (uint64_t)slots[i] * pools[i].slot_bytes;
            }
            CHECK(used <= cap, "packed slots %llu exceed cap %llu", (unsigned long long)used, (unsigned long long)cap);
            for (size_t i = 0; i < pools.size(); ++i)
                if (slots[i] < pools[i].total_experts)
                    CHECK(used + pools[i].slot_bytes > cap, "left a whole %llu-byte slot unused in pool %zu",
                          (unsigned long long)pools[i].slot_bytes, i);
            return used;
        };
        const std::vector<DsPoolDemand> pools = {{4096, 10}, {8192, 10}, {16384, 4}};
        uint64_t total = 0;
        for (const auto& d : pools) total += d.slot_bytes * (uint64_t)d.total_experts;
        auto all = ds_pack_expert_slots(pools, total);
        CHECK(all[0] == 10 && all[1] == 10 && all[2] == 4, "a cap that holds every expert must keep every expert resident");
        auto allp = ds_pack_expert_slots(pools, total - 1);
        maximal(pools, allp, total - 1);
        CHECK(allp[0] + allp[1] + allp[2] > 0, "packing dropped every slot");
        const uint64_t cap = 12000 * 3 + 500;
        auto packed = ds_pack_expert_slots(pools, cap);
        maximal(pools, packed, cap);
        CHECK(packed[0] >= 1 && packed[1] >= 1 && packed[2] >= 1, "tight packing dropped a pool below one slot");
        auto zero = ds_pack_expert_slots(pools, 0);
        CHECK(zero[0] == 0 && zero[1] == 0 && zero[2] == 0, "zero cap must allocate no slots");
    }
    // Scratch bound: S > 16 grouped prefill, DSpark draft/propose and verify all_logits are covered and monotonic.
    {
        DeepseekV41Config c;
        c.H = 5120; c.inter = 2304; c.vocab = 129280; c.n_layers = 40;
        c.head_dim = 512; c.rope_dim = 64; c.n_heads = 64; c.q_lora = 1280; c.o_lora = 1024; c.o_groups = 8;
        c.window = 128; c.idx_heads = 32; c.idx_dim = 128; c.idx_topk = 512; c.hc = 4;
        c.E = 384; c.top_k = 6; c.engram_heads = 8; c.engram_dim = 256; c.engram_max_ngram = 4;
        c.compress_ratios.assign(40, 2); c.kv_src = {2}; c.idx_src = {2};
        DsScratchParams q;
        q.cfg = &c; q.max_top_k = 6; q.max_experts = 384;
        q.exl3_moe = true; q.largest_exl3_slot = 10ull << 20; q.has_engram = true; q.use_bcs = true;
        q.ctx_end = 1048576;
        q.rows = 1; const uint64_t b1 = ds_scratch_bound_bytes(q);
        q.rows = 16; const uint64_t b16 = ds_scratch_bound_bytes(q);
        q.rows = 17; const uint64_t b17 = ds_scratch_bound_bytes(q);
        q.rows = 32768; const uint64_t b32k = ds_scratch_bound_bytes(q);
        CHECK(b1 < b16 && b16 < b17 && b17 <= b32k, "scratch bound not monotonic (%llu %llu %llu %llu)",
              (unsigned long long)b1, (unsigned long long)b16, (unsigned long long)b17, (unsigned long long)b32k);
        q.rows = 16; q.has_engram = false; const uint64_t b_noeng = ds_scratch_bound_bytes(q);
        CHECK(b_noeng < b16, "engram scratch not counted");
        q.has_engram = true; q.dspark_layers = true; q.dspark_taps = true; c.dspark_block_size = 5;
        c.dspark_target_layers = {37, 38, 39}; c.dspark_markov_rank = 64; c.dspark_E = 128; c.dspark_top_k = 3;
        const uint64_t b_ds = ds_scratch_bound_bytes(q);
        CHECK(b_ds > b16, "DSpark draft/propose scratch not counted");
        const uint64_t h16 = ds_scratch_headroom_bytes(q, 16);
        CHECK(h16 > b16 && (h16 % (1ull << 20)) == 0, "headroom must include the keep-free margin and align up");
    }
    // Prefill chunk size: one chunk while the scratch can be lent, then the largest chunk that fits
    {
        int calls = 0;
        auto always = [&](int, bool) { ++calls; return true; };
        auto never = [&](int, bool) { ++calls; return false; };
        auto upto = [](int lim) { return [lim](int rows, bool) { return rows <= lim; }; };
        CHECK(ds_prefill_chunk(4000, 0, always) == 4000, "a prompt that fits runs in one chunk");
        CHECK(ds_prefill_chunk(32768, 0, always) == 32768, "32K runs in one chunk when the loan fits");
        CHECK(ds_prefill_chunk(20000, 0, always) == 20000, "a 20K prompt runs in one chunk");
        CHECK(ds_prefill_chunk(40000, 0, always) == kDsPrefillMaxChunk, "above 32K: 32K chunks");
        CHECK(ds_prefill_chunk(32768, 0, upto(16384)) == 16384, "32K falls back to the largest chunk that fits");
        CHECK(ds_prefill_chunk(20000, 0, upto(9000)) == 8192, "20K falls back to 8192");
        CHECK(ds_prefill_chunk(32768, 0, upto(2048)) == 2048, "small loan fits a smaller chunk");
        CHECK(ds_prefill_chunk(6000, 0, upto(16)) == 16, "no loan: use the verify reserve");
        bool rejected = false;
        try { (void)ds_prefill_chunk(50000, 0, never); } catch (const std::runtime_error&) { rejected = true; }
        CHECK(rejected, "do not return a chunk that failed the scratch bound");
        bool chunked_seen = false;
        ds_prefill_chunk(32768, 0, [&](int rows, bool chunked) { chunked_seen |= chunked && rows == 32768; return rows == 8192; });
        CHECK(!chunked_seen, "a chunk covering the whole prompt is not chunked");
        calls = 0;
        CHECK(ds_prefill_chunk(32768, 8192, always) == 8192 && calls == 0, "--prefill-chunk is used as given");
        CHECK(ds_prefill_chunk(100, 8192, always) == 100, "a forced chunk is capped at the prompt");
        CHECK(ds_prefill_chunk(70000, 65536, always) == kDsPrefillMaxChunk, "a forced chunk is capped at kDsPrefillMaxChunk");
        bool threw = false;
        try { ds_prefill_chunk(0, 0, always); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "an empty prompt is refused");
    }
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
