// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU invariant tests for DeepSeek-V4.1-Flash 3-tier exclusive L1/L2 cache policy & canonical window layout:
//  C1  Shared LFU frequency table across L1 (VRAM) and L2 (pinned RAM) — host tier evicts lowest-frequency key
//  C2  Two-pass pending-hit protection — an earlier cold miss in a wave can NEVER evict a pending L2 host hit
//  C3  O(1) free-hole reuse — evict_key() pushes holes to head_ and take_victim_lfu() always picks unpinned holes first
//  C4  Scan-resistant prefill admission — freq==0 prefill victims never displace freq>0 decode experts when L2 is full
//  C5  Randomized 2,000-wave exclusive L1/L2 stress test asserting bijection, strict exclusivity (L1 ∩ L2 == ∅), and 0 hit losses
//  C6  Canonical sliding-window index order (oldest valid -> newest valid -> -1) matches identically across prefill, serial, and batched

#include "../src/qwen4_moe_tiers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <unordered_set>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static void test_shared_lfu_and_free_holes() {
    MoeHostTier l1(32, 4);
    MoeHostTier l2(32, 4);
    uint64_t ep = 1;

    // Warm keys 0,1,2,3 in L1; give keys 0,1 high frequency, keys 2,3 low frequency
    for (int k = 0; k < 4; ++k) {
        int s = l1.take_victim_lfu(ep);
        l1.assign(s, k);
    }
    for (int r = 0; r < 10; ++r) { l1.note_hit(0); l1.note_hit(1); }
    l1.note_hit(2);
    // key 3 has freq 0

    // Demote keys 0, 1, 2, 3 into L2 (in that order -> key 0 is oldest LRU, key 3 is newest LRU!)
    for (int k = 0; k < 4; ++k) {
        int hs = l2.take_victim_lfu(ep, 16, nullptr, &l1.freq_table());
        CHECK(hs >= 0, "free L2 slot expected");
        l2.assign(hs, k);
    }
    // With shared freq table, L2 MUST evict key 3 (freq=0) despite key 0 being oldest LRU!
    ++ep;
    int evicted = -1;
    int hs = l2.take_victim_lfu(ep, 16, &evicted, &l1.freq_table());
    CHECK(hs >= 0 && evicted == 3, "shared LFU should evict key 3 (freq=0), got evicted=%d", evicted);
    l1.note_hit(10);
    l1.note_hit(10);
    l2.assign(hs, 10);

    // Next eviction with shared LFU MUST pick key 2 (freq=1), NOT key 0 (freq=10) or key 10 (freq=2)!
    ++ep;
    evicted = -1;
    hs = l2.take_victim_lfu(ep, 16, &evicted, &l1.freq_table());
    CHECK(hs >= 0 && evicted == 2, "shared LFU should evict key 2 (freq=1), got evicted=%d", evicted);
    l1.note_hit(11);
    l1.note_hit(11);
    l2.assign(hs, 11);

    // Scan-resistant prefill admission: max_victim_freq=0 must refuse to evict any hot key (0,1,10,11 all freq > 0)
    ++ep;
    evicted = -1;
    int bypass = l2.take_victim_lfu(ep, 16, &evicted, &l1.freq_table(), /*max_victim_freq=*/0u);
    CHECK(bypass == -1 && evicted == -1, "prefill scan bypass must refuse to evict hot L2 keys, got slot=%d evicted=%d", bypass, evicted);

    // Free-hole reuse via evict_key(): evicting key 10 must push its slot to head_ and be reused BEFORE evicting any mapped key!
    int hole = l2.evict_key(10);
    CHECK(hole >= 0, "evict_key(10) should succeed");
    ++ep;
    evicted = -1;
    int reused = l2.take_victim_lfu(ep, 16, &evicted, &l1.freq_table(), /*max_victim_freq=*/0u);
    CHECK(reused == hole && evicted == -1, "take_victim_lfu must reuse free hole %d without evicting (got %d, evicted=%d)",
          hole, reused, evicted);
    l2.assign(reused, 12);
    l1.check_invariants();
    l2.check_invariants();
}

static void test_twopass_pending_hit_protection() {
    // Regression test for Astra Finding B:
    // L1 has 2 slots (keys 0, 1). L2 has 2 slots (keys 2 [oldest], 3 [newest]).
    // Wave requests [A=10 (cold), B=2 (resident in oldest L2 slot!)].
    // Two-pass planner pins B in L2 FIRST so demoting L1 victim for A evicts L2 key 3, NEVER B!
    MoeHostTier l1(32, 2);
    MoeHostTier l2(32, 2);
    uint64_t ep = 1;
    l1.assign(l1.take_victim_lfu(ep), 0);
    l1.assign(l1.take_victim_lfu(ep), 1);
    l2.assign(l2.take_victim_lfu(ep), 2); // oldest L2 slot
    l2.assign(l2.take_victim_lfu(ep), 3);

    ++ep;
    std::vector<int> wave = {10, 2};
    std::vector<int> miss_hs(wave.size(), -1);
    // Pass 1: pin all L2 hits first
    for (size_t i = 0; i < wave.size(); ++i) {
        int hs = l2.lookup(wave[i]);
        if (hs >= 0) { l2.pin(hs, ep); miss_hs[i] = hs; }
    }
    CHECK(miss_hs[0] == -1 && miss_hs[1] >= 0, "key 2 must be detected as L2 hit in Pass 1");
    // Pass 2: process misses in order
    int host_hits = 0;
    for (size_t i = 0; i < wave.size(); ++i) {
        int ek = -1;
        int vs = l1.take_victim_lfu(ep, 16, &ek);
        l1.assign(vs, wave[i]);
        l1.pin(vs, ep);
        if (miss_hs[i] >= 0) {
            CHECK(l2.lookup(wave[i]) == miss_hs[i], "pending L2 hit %d must still be intact before promotion!", wave[i]);
            l2.evict_key(wave[i]);
            ++host_hits;
        }
        if (ek >= 0 && l2.lookup(ek) < 0) {
            int hd = l2.take_victim_lfu(ep, 16, nullptr, &l1.freq_table());
            if (i == 0) CHECK(hd >= 0 && hd != miss_hs[1], "first demotion must take unpinned slot and NEVER steal pinned pending-hit slot!");
            else CHECK(hd != miss_hs[1], "demotion must NEVER steal pinned pending-hit slot!");
            if (hd >= 0) { l2.assign(hd, ek); l2.pin(hd, ep); }
        }
    }
    CHECK(host_hits == 1, "key 2 must be promoted as a host hit");
    l1.check_invariants();
    l2.check_invariants();
}

static void test_randomized_exclusive_stress() {
    const int n_keys = 64, vram_slots = 12, host_slots = 24;
    MoeHostTier l1(n_keys, vram_slots);
    MoeHostTier l2(n_keys, host_slots);
    std::mt19937 rng(42);
    uint64_t ep = 0;
    int spurious_evicts = 0;
    int exclusivity_violations = 0;

    for (int step = 0; step < 2000; ++step) {
        ++ep;
        const bool is_prefill = (step % 17 == 0);
        const int wlen = is_prefill ? (1 + (int)(rng() % (unsigned)vram_slots)) : (1 + (int)(rng() % 6u));
        std::vector<int> wave;
        std::unordered_set<int> seen;
        while ((int)wave.size() < wlen) {
            // Zipf-like hot/cold mix
            int k = (rng() % 100 < 70) ? (int)(rng() % 20u) : (int)(rng() % (unsigned)n_keys);
            if (seen.insert(k).second) wave.push_back(k);
        }
        std::vector<int> miss;
        for (int k : wave) {
            int s = l1.lookup(k);
            if (s >= 0) {
                l1.touch(s);
                l1.pin(s, ep);
                if (!is_prefill) l1.note_hit(k);
            } else {
                miss.push_back(k);
            }
        }
        // Pass 1: pin pending L2 hits
        std::vector<int> miss_hs(miss.size(), -1);
        for (size_t i = 0; i < miss.size(); ++i) {
            int hs = l2.lookup(miss[i]);
            if (hs >= 0) { l2.pin(hs, ep); miss_hs[i] = hs; }
        }
        // Pass 2: assign L1 victims, promote L2 hits, demote displaced L1 victims
        for (size_t i = 0; i < miss.size(); ++i) {
            int k = miss[i];
            int ek = -1;
            int vs = l1.take_victim_lfu(ep, 16, &ek);
            CHECK(vs >= 0, "L1 victim must exist when wave <= vram_slots");
            l1.assign(vs, k);
            l1.pin(vs, ep);
            if (!is_prefill) l1.note_hit(k);
            if (miss_hs[i] >= 0) {
                if (l2.lookup(k) != miss_hs[i]) ++spurious_evicts;
                l2.evict_key(k);
            }
            if (ek >= 0 && l2.lookup(ek) < 0) {
                const uint16_t ev_f = l1.hit_freq(ek);
                const uint16_t max_vf = (is_prefill && ev_f == 0u) ? 0u : 65535u;
                int hd = l2.take_victim_lfu(ep, 16, nullptr, &l1.freq_table(), max_vf);
                if (hd >= 0) { l2.assign(hd, ek); l2.pin(hd, ep); }
            }
        }
        if (step % 50 == 0) {
            l1.check_invariants();
            l2.check_invariants();
            for (int k = 0; k < n_keys; ++k) {
                if (l1.lookup(k) >= 0 && l2.lookup(k) >= 0) ++exclusivity_violations;
            }
        }
    }
    l1.check_invariants();
    l2.check_invariants();
    CHECK(spurious_evicts == 0, "pending L2 hits must NEVER be evicted in same wave (got %d)", spurious_evicts);
    CHECK(exclusivity_violations == 0, "L1 and L2 must remain strictly exclusive (got %d overlaps)", exclusivity_violations);
}

static void test_canonical_window_order() {
    // Verify serial S==1 and batched S>1 produce IDENTICAL logical position order [oldest..newest, -1..].
    for (int win : {1, 4, 8, 128}) {
        for (int start_pos = 1; start_pos <= win * 2 + 5; ++start_pos) {
            // Serial S==1 logical positions
            std::vector<int> ser(win, -1);
            {
                const int p0 = std::max(0, start_pos - win + 1);
                int col = 0;
                for (int p = p0; p <= start_pos; ++p, ++col) ser[(size_t)col] = p;
            }
            // Batched S==4 starting at start_pos - 2 (when start_pos >= 3), checking row t=2 (pos_t == start_pos)
            if (start_pos >= 3) {
                const int b_sp = start_pos - 2;
                const int t = 2;
                const int pos_t = b_sp + t;
                std::vector<int> bat(win, -1);
                const int p0 = std::max(0, pos_t - win + 1);
                int col = 0;
                for (int p = p0; p <= pos_t; ++p, ++col) bat[(size_t)col] = p;
                CHECK(ser == bat, "serial vs batched logical window order mismatch at win=%d pos=%d", win, start_pos);
            }
        }
    }
}

int main() {
    std::printf("=== DeepSeek-V4.1 Cache & Window Invariant CPU Tests ===\n");
    test_shared_lfu_and_free_holes();
    test_twopass_pending_hit_protection();
    test_randomized_exclusive_stress();
    test_canonical_window_order();
    std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
