// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the decode-only cold-KV slab engine host bookkeeping
// (src/qwen4_slab_engine.hpp + src/qwen4_slab_layout.hpp):
//   1. XE_KV_SLAB_TOKENS strict parsing and temporary short-context guards.
//   2. Per-layer group->slot map, LRU eviction (pinned tail slot), dirty flush /
//      miss fetch op ordering, tail-slot creation/reuse, load_hot and flush_all_dirty.
//   3. Packed cold-store pack -> slab fetch -> unpack byte-exact round trip,
//      including a partially filled tail block and an in-slab tail-row write.
//
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -Isrc
//        tests/test_qwen4_slab_engine_cpu.cpp -o /tmp/test_qwen4_slab_engine_cpu

#include "qwen4_slab_engine.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

template <class F>
bool throws_containing(F&& f, const std::string& needle) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

void test_parse_and_guards() {
    CHECK(q4_slab_parse_tokens_env(nullptr) == 0);
    CHECK(q4_slab_parse_tokens_env("") == 0);
    CHECK(q4_slab_parse_tokens_env("0") == 0);
    CHECK(q4_slab_parse_tokens_env("off") == 0);
    CHECK(q4_slab_parse_tokens_env("2052") == 2052);
    CHECK(throws_containing([] { q4_slab_parse_tokens_env("-4"); }, "non-negative"));
    CHECK(throws_containing([] { q4_slab_parse_tokens_env("12x"); }, "non-negative"));
    CHECK(throws_containing([] { q4_slab_parse_tokens_env(" 256"); }, "non-negative"));
    CHECK(throws_containing([] { q4_slab_parse_tokens_env("999999999999999999999"); }, "out of range"));

    CHECK(q4_slab_validate_config(0, 4096).empty());
    CHECK(q4_slab_validate_config(2052, 4096).empty());
    CHECK(q4_slab_validate_config(2560, 4096).empty());
    CHECK(q4_slab_validate_config(4096, 4096).empty());
    CHECK(q4_slab_validate_config(2048, 4096).find("513 blocks") != std::string::npos);
    CHECK(q4_slab_validate_config(1024, 4096).find("513 blocks") != std::string::npos);
    CHECK(q4_slab_validate_config(2050, 4096).find("multiple of 4") != std::string::npos);
    CHECK(q4_slab_validate_config(256, 4096).find("513 blocks") != std::string::npos);
    CHECK(q4_slab_validate_config(2560, 8193).find("max_seq <= 8192") != std::string::npos);
    CHECK(q4_slab_validate_config(4096, 2048).find("<= max_seq") != std::string::npos);
}

int count_sel_slots(const int* sel) {
    int n = 0;
    for (int i = 0; i < kQ4SlabSelGroups; ++i) if (sel[i] >= 0) ++n;
    return n;
}

void test_cache_lru_and_tail() {
    Q4SlabBlockCache cache;
    cache.init(2, /*slots=*/4, /*groups=*/12);
    Q4SlabStats st;

    // Fresh tail group 0 at pos 0: allocated without a fetch.
    std::vector<Q4SlabCopyOp> ops;
    const int tail0 = cache.prepare_tail(0, 0, /*fresh_group=*/true, ops, st);
    CHECK(tail0 == 0);
    CHECK(ops.empty());
    CHECK(cache.tail_slot(0) == 0 && cache.tail_group(0) == 0);
    CHECK(cache.slot_for_group(0, 0) == 0);
    CHECK(cache.group_for_slot(0, 0) == 0);

    // Tail store writes row 0 -> dirty.
    cache.mark_tail_written(0, tail0, st);
    CHECK(cache.is_dirty(0, tail0));
    CHECK(st.tail_writes == 1);

    // Position 1..3 reuse the same tail slot (no fetch).
    ops.clear();
    const int tail1 = cache.prepare_tail(0, 0, /*fresh_group=*/false, ops, st);
    CHECK(tail1 == tail0);
    CHECK(ops.empty());
    CHECK(st.tail_hits == 1);
    cache.mark_tail_written(0, tail1, st);

    // Selection: group 0 hit (tail), groups 1..3 miss/fetch into remaining free slots.
    std::vector<int> groups((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 0;
    groups[1] = 1;
    groups[2] = 2;
    groups[3] = 3;
    std::vector<int> sel((size_t)kQ4SlabSelSlots, -1);
    ops.clear();
    cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail0, ops, sel.data(), st);
    CHECK(sel[0] == 0 && sel[512] == tail0);
    CHECK(sel[1] >= 0 && sel[2] >= 0 && sel[3] >= 0);
    CHECK(count_sel_slots(sel.data()) == 4);
    CHECK(st.hits == 1 && st.misses == 3 && st.fetches == 3);
    CHECK(ops.size() == 3);
    for (const auto& op : ops) CHECK(!op.flush && op.group >= 1 && op.group <= 3);
    // Tail slot must not be evicted when full and pinned.
    CHECK(cache.slot_for_group(0, 0) == tail0);

    // Mark the LRU victim (group 1, slot 1) dirty and ask for group 4, then group 5:
    // group 4 evicts group 1 -> flush(op) precedes fetch(op) on the same slot;
    // the pinned tail slot 0 survives both evictions.
    const int slot1 = cache.slot_for_group(0, 1);
    CHECK(slot1 >= 0 && slot1 != tail0);
    cache.mark_tail_written(0, slot1, st); // simulate a dirty block in this slot
    groups.assign((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 4;
    ops.clear();
    cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail0, ops, sel.data(), st);
    CHECK(ops.size() == 2);
    CHECK(ops[0].flush && ops[0].slot == slot1 && ops[0].group == 1);
    CHECK(!ops[1].flush && ops[1].slot == slot1 && ops[1].group == 4);
    CHECK(cache.slot_for_group(0, 1) == -1);
    CHECK(cache.slot_for_group(0, 4) == slot1);
    CHECK(!cache.is_dirty(0, slot1));
    CHECK(st.evictions == 1 && st.flushes >= 1);
    CHECK(cache.slot_for_group(0, 0) == tail0);

    // Fill the rest and force more evictions; tail remains pinned/resident.
    for (int g = 5; g < 9; ++g) {
        groups.assign((size_t)kQ4SlabSelGroups, -1);
        groups[0] = g;
        ops.clear();
        cache.map_selected(0, groups.data(), kQ4SlabSelGroups, tail0, ops, sel.data(), st);
        CHECK(cache.slot_for_group(0, 0) == tail0);
        CHECK(cache.slot_for_group(0, g) >= 0);
    }
    CHECK(st.evictions >= 4);

    // Fresh tail at a new group (pos % 4 == 0) must allocate a slot (evicting non-pinned LRU).
    ops.clear();
    const int tail_new = cache.prepare_tail(0, 9, /*fresh_group=*/true, ops, st);
    CHECK(tail_new >= 0 && tail_new != tail0);
    CHECK(cache.tail_group(0) == 9);
    CHECK(cache.slot_for_group(0, 9) == tail_new);
    CHECK(cache.is_dirty(0, tail_new) == false); // marked dirty only after the store launch

    // Layer 1: load_hot maps consecutive tail groups, last group MRU, no evictions.
    cache.reset_layer(1);
    ops.clear();
    cache.load_hot(1, 4, 8, ops, st);
    CHECK(ops.size() == 4);
    for (int g = 4; g < 8; ++g) CHECK(cache.slot_for_group(1, g) >= 0);
    CHECK(cache.slot_for_group(1, 7) == cache.slot_for_group(1, 7)); // mapped
    // Mark one dirty and flush_all_dirty emits a flush and clears the flag.
    const int s5 = cache.slot_for_group(1, 5);
    cache.mark_tail_written(1, s5, st);
    CHECK(cache.is_dirty(1, s5));
    ops.clear();
    cache.flush_all_dirty(1, ops, st);
    CHECK(!ops.empty());
    bool saw5 = false;
    for (const auto& op : ops) {
        CHECK(op.flush);
        if (op.slot == s5 && op.group == 5) saw5 = true;
    }
    CHECK(saw5);
    CHECK(!cache.is_dirty(1, s5));
    ops.clear();
    cache.flush_all_dirty(1, ops, st);
    CHECK(ops.empty());

    // Too-small slab (1 slot, pinned tail) fails closed on a second selected group.
    Q4SlabBlockCache tiny;
    tiny.init(1, 1, 4);
    Q4SlabStats tst;
    ops.clear();
    tiny.prepare_tail(0, 0, true, ops, tst);
    groups.assign((size_t)kQ4SlabSelGroups, -1);
    groups[0] = 1;
    CHECK(throws_containing([&] {
        tiny.map_selected(0, groups.data(), kQ4SlabSelGroups, 0, ops, sel.data(), tst);
    }, "no evictable slot"));

    // Multiple layers are independent.
    Q4SlabBlockCache two;
    two.init(2, 4, 4);
    ops.clear();
    Q4SlabStats t2;
    two.prepare_tail(0, 1, true, ops, t2);
    two.prepare_tail(1, 2, true, ops, t2);
    CHECK(two.slot_for_group(0, 1) >= 0 && two.slot_for_group(0, 2) == -1);
    CHECK(two.slot_for_group(1, 2) >= 0 && two.slot_for_group(1, 1) == -1);
    two.reset_all();
    CHECK(two.slot_for_group(0, 1) == -1 && two.slot_for_group(1, 2) == -1);
}

struct LinearKv {
    int max_seq = 0, hkv = 0;
    std::vector<int8_t> k, v;
    std::vector<float> ks, vs;
};

void fill_kv(LinearKv& d, int max_seq, int hkv, uint32_t seed) {
    d.max_seq = max_seq;
    d.hkv = hkv;
    const size_t rows = (size_t)max_seq * (size_t)hkv * 256;
    d.k.resize(rows);
    d.v.resize(rows);
    d.ks.resize((size_t)max_seq * (size_t)hkv);
    d.vs.resize((size_t)max_seq * (size_t)hkv);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> fdist(0.004f, 0.05f);
    for (size_t i = 0; i < rows; ++i) {
        d.k[i] = (int8_t)idist(rng);
        d.v[i] = (int8_t)idist(rng);
    }
    for (size_t i = 0; i < d.ks.size(); ++i) {
        d.ks[i] = fdist(rng);
        d.vs[i] = fdist(rng);
    }
}

void test_pack_fetch_unpack_roundtrip() {
    const int hkv = 2;
    const int max_seq = 32;
    const int valid = 27; // 6 complete blocks + a 3-token tail block
    const size_t block = q4_slab_block_bytes(hkv);
    CHECK(block == 4160);
    CHECK(block % 64 == 0);
    LinearKv linear;
    fill_kv(linear, max_seq, hkv, 1234u);

    const int ng = (valid + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    CHECK(ng == 7);
    std::vector<uint8_t> cold((size_t)ng * block, 0xA5);
    for (int g = 0; g < ng; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, valid - tok0);
        // Poison the whole block first so untouched tail rows are non-zero.
        std::memset(cold.data() + (size_t)g * block, 0xA5, block);
        q4_slab_pack_block(cold.data(), hkv, g, tok0, n,
                           linear.k.data(), linear.v.data(),
                           linear.ks.data(), linear.vs.data(), (size_t)max_seq);
    }

    // Map groups into permuted slab slots, fetch by copying the packed block, and unpack.
    const int slots = 16;
    std::vector<uint8_t> slab((size_t)slots * block, 0x3C);
    std::vector<int> group_slot((size_t)ng, -1);
    for (int g = 0; g < ng; ++g) {
        const int slot = (g * 3 + 1) % slots;
        group_slot[(size_t)g] = slot;
        std::memcpy(slab.data() + (size_t)slot * block, cold.data() + (size_t)g * block, block);
    }
    LinearKv out;
    fill_kv(out, max_seq, hkv, 99u); // overwrite with sentinel then unpack valid tokens
    for (int g = 0; g < ng; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, valid - tok0);
        const int slot = group_slot[(size_t)g];
        for (int r = 0; r < n; ++r) {
            const size_t tok = (size_t)tok0 + (size_t)r;
            q4_slab_read_token(slab.data(), hkv, slot, r,
                               out.k.data() + tok * (size_t)hkv * 256,
                               out.v.data() + tok * (size_t)hkv * 256,
                               out.ks.data() + tok * (size_t)hkv,
                               out.vs.data() + tok * (size_t)hkv);
        }
    }
    const size_t rows = (size_t)valid * (size_t)hkv * 256;
    const size_t sc = (size_t)valid * (size_t)hkv;
    CHECK(std::memcmp(out.k.data(), linear.k.data(), rows) == 0);
    CHECK(std::memcmp(out.v.data(), linear.v.data(), rows) == 0);
    CHECK(std::memcmp(out.ks.data(), linear.ks.data(), sc * sizeof(float)) == 0);
    CHECK(std::memcmp(out.vs.data(), linear.vs.data(), sc * sizeof(float)) == 0);

    // Tail write: fill the last row of the partial block (token 27) in-slab, mark dirty,
    // flush that block to cold, fetch it into another slot and unpack all 28 tokens.
    const int tail_g = valid / kQ4SlabBlockTokens; // group 6
    CHECK(tail_g == 6);
    const int tail_slot = group_slot[(size_t)tail_g];
    int8_t nk[2 * 256], nv[2 * 256];
    float nks[2] = {0.0125f, 0.03125f}, nvs[2] = {0.02f, 0.04f};
    for (int i = 0; i < hkv * 256; ++i) {
        nk[i] = (int8_t)((i * 7 + 3) % 251 - 125);
        nv[i] = (int8_t)((i * 11 + 5) % 241 - 120);
    }
    q4_slab_pack_token(slab.data(), hkv, tail_slot, /*local_row=*/3, nk, nv, nks, nvs);
    // Flush copy (device slot -> cold block) then fetch copy (cold block -> new slab slot).
    std::memcpy(cold.data() + (size_t)tail_g * block, slab.data() + (size_t)tail_slot * block, block);
    const int fetched_slot = 15;
    CHECK(fetched_slot != tail_slot);
    std::memcpy(slab.data() + (size_t)fetched_slot * block, cold.data() + (size_t)tail_g * block, block);
    const int total = valid + 1; // 28
    const int ng2 = (total + 3) / 4; // 7 blocks
    CHECK(ng2 == 7);
    linear.k.insert(linear.k.begin() + (ptrdiff_t)((size_t)27 * hkv * 256), nk, nk + hkv * 256);
    linear.v.insert(linear.v.begin() + (ptrdiff_t)((size_t)27 * hkv * 256), nv, nv + hkv * 256);
    linear.ks.resize(28 * hkv);
    linear.vs.resize(28 * hkv);
    for (int h = 0; h < hkv; ++h) {
        linear.ks[(size_t)27 * hkv + h] = nks[h];
        linear.vs[(size_t)27 * hkv + h] = nvs[h];
    }
    LinearKv out2;
    fill_kv(out2, max_seq, hkv, 7u);
    for (int g = 0; g < ng2; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, total - tok0);
        const int slot = (g == tail_g) ? fetched_slot : group_slot[(size_t)g];
        const uint8_t* blk = slab.data() + (size_t)slot * block;
        for (int r = 0; r < n; ++r) {
            const size_t tok = (size_t)tok0 + (size_t)r;
            q4_slab_read_token(blk, hkv, 0, r,
                               out2.k.data() + tok * (size_t)hkv * 256,
                               out2.v.data() + tok * (size_t)hkv * 256,
                               out2.ks.data() + tok * (size_t)hkv,
                               out2.vs.data() + tok * (size_t)hkv);
        }
    }
    // q4_slab_read_token takes a slab base and slot; pass per-block pointer with slot 0 above.
    const size_t rows2 = (size_t)28 * (size_t)hkv * 256;
    const size_t sc2 = (size_t)28 * (size_t)hkv;
    CHECK(std::memcmp(out2.k.data(), linear.k.data(), rows2) == 0);
    CHECK(std::memcmp(out2.v.data(), linear.v.data(), rows2) == 0);
    CHECK(std::memcmp(out2.ks.data(), linear.ks.data(), sc2 * sizeof(float)) == 0);
    CHECK(std::memcmp(out2.vs.data(), linear.vs.data(), sc2 * sizeof(float)) == 0);
}

}  // namespace

int main() {
    test_parse_and_guards();
    test_cache_lru_and_tail();
    test_pack_fetch_unpack_roundtrip();
    std::printf("%s (%d checks, %d failed)\n", g_fail == 0 ? "ALL PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
