// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit & fault-injection test for Tier-3 NVMe Prefix Cache (src/qwen4_nvme_prefix_cache.hpp,
// src/qwen4_prefix_cache.hpp, src/cli_config.hpp). No GPU, no Level Zero.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -pthread tests/test_nvme_prefix_cache_cpu.cpp -o /tmp/test_nvme_prefix_cache_cpu
//   /tmp/test_nvme_prefix_cache_cpu
#include "../src/cli_config.hpp"
#include "../src/qwen4_nvme_prefix_cache.hpp"
#include "../src/qwen4_pd_protocol.hpp" // both headers share xe_crc32c: including both must not collide

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0, g_section = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) {                                                       \
            ++g_pass;                                                     \
        } else {                                                          \
            ++g_fail;                                                     \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

#define SECTION(name, fn)                                                  \
    do {                                                                   \
        const int p0 = g_pass, f0 = g_fail;                                \
        ++g_section;                                                       \
        fn();                                                              \
        std::printf("PASS %d: %s (%d checks%s)\n", g_section, name, g_pass - p0, \
                    g_fail == f0 ? "" : ", WITH FAILURES");                \
    } while (0)

static bool throws_with(const std::function<void()>& f, const char* needle) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        static int seq = 0;
        path = fs::temp_directory_path() /
               ("xe_t3_nvme_test_" + std::string(tag) + "_" + std::to_string(::getpid()) + "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str() const { return path.string(); }
};

static std::vector<uint8_t> pattern_bytes(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t x = seed ^ 0x9E3779B9u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        out[i] = static_cast<uint8_t>(x & 0xFFu);
    }
    return out;
}

static std::vector<int32_t> make_tokens(int base, int n) {
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = base + i * 13 + (i % 7);
    return v;
}

static std::vector<uint8_t> flatten_cow(const Q4CowBuf& cb) {
    std::vector<uint8_t> out;
    out.reserve(cb.total_bytes);
    for (const auto& b : cb.blocks) {
        if (b) out.insert(out.end(), b->begin(), b->end());
    }
    return out;
}

static bool cow_equal(const Q4CowBuf& a, const Q4CowBuf& b) {
    return a.block_bytes == b.block_bytes &&
           a.total_bytes == b.total_bytes &&
           flatten_cow(a) == flatten_cow(b);
}

static bool rank_equal(const Q4RankSnapshot& a, const Q4RankSnapshot& b) {
    if (a.len != b.len || a.has_mtp != b.has_mtp || a.gdn_state_dtype != b.gdn_state_dtype) return false;
    if (a.ple_conv_ring != b.ple_conv_ring) return false;
    if (a.S_state != b.S_state || a.conv_ring != b.conv_ring) return false;
    if (a.k_sink != b.k_sink || a.v_sink != b.v_sink || a.idx_raw_k_ring != b.idx_raw_k_ring) return false;
    if (a.mtp_k_sink != b.mtp_k_sink || a.mtp_v_sink != b.mtp_v_sink ||
        a.mtp_idx_raw_k_ring != b.mtp_idx_raw_k_ring) return false;
    auto cow_vec_eq = [](const std::vector<Q4CowBuf>& va, const std::vector<Q4CowBuf>& vb) {
        if (va.size() != vb.size()) return false;
        for (size_t i = 0; i < va.size(); ++i) {
            if (!cow_equal(va[i], vb[i])) return false;
        }
        return true;
    };
    return cow_vec_eq(a.k_cache, b.k_cache) &&
           cow_vec_eq(a.v_cache, b.v_cache) &&
           cow_vec_eq(a.k_scale, b.k_scale) &&
           cow_vec_eq(a.v_scale, b.v_scale) &&
           cow_vec_eq(a.idx_k_pool, b.idx_k_pool) &&
           cow_equal(a.mtp_k_cache, b.mtp_k_cache) &&
           cow_equal(a.mtp_v_cache, b.mtp_v_cache) &&
           cow_equal(a.mtp_k_scale, b.mtp_k_scale) &&
           cow_equal(a.mtp_v_scale, b.mtp_v_scale) &&
           cow_equal(a.mtp_idx_k_pool, b.mtp_idx_k_pool);
}

static bool entry_equal(const Q4PrefixEntry& a, const Q4PrefixEntry& b) {
    if (a.tokens != b.tokens || a.images != b.images ||
        a.has_mtp != b.has_mtp || a.mtp_next_token != b.mtp_next_token || a.has_dflash != b.has_dflash ||
        a.gdn_state_dtype != b.gdn_state_dtype || a.split_len != b.split_len ||
        a.df_k_cache != b.df_k_cache || a.df_v_cache != b.df_v_cache ||
        a.ranks.size() != b.ranks.size()) {
        return false;
    }
    for (size_t r = 0; r < a.ranks.size(); ++r) {
        if (!rank_equal(a.ranks[r], b.ranks[r])) return false;
    }
    return true;
}

static std::shared_ptr<Q4PrefixEntry> make_rich_entry(
    const std::vector<int32_t>& tokens,
    Q4KvLayout layout,
    GdnStateDtype gdn_dtype,
    bool with_mtp,
    bool with_dflash,
    int split_len,
    int n_ranks,
    size_t kv_bytes_per_layer,
    uint32_t seed) {
    auto e = std::make_shared<Q4PrefixEntry>();
    e->tokens = tokens;
    e->has_mtp = with_mtp;
    e->has_dflash = with_dflash;
    e->gdn_state_dtype = gdn_dtype;
    e->split_len = split_len;

    // Include one synthetic image key when token count allows it.
    if (tokens.size() >= 64) {
        Qwen4ImageKey ik;
        const auto raw = pattern_bytes(16, seed + 17);
        ik.digest = sha256_bytes(raw);
        ik.prompt_pos = 8;
        ik.num_tokens = 16;
        ik.grid_h = 4;
        ik.grid_w = 4;
        e->images.push_back(ik);
    }

    const size_t blk = std::max<size_t>(4096, kv_bytes_per_layer / 2);
    const size_t sstate_bytes = (gdn_dtype == GdnStateDtype::BF16) ? 2048 : 4096;
    const bool scaled = (layout.k_quant != Q4KvQuant::Bf16 || layout.v_quant != Q4KvQuant::Bf16);

    e->ranks.resize(static_cast<size_t>(n_ranks));
    for (int r = 0; r < n_ranks; ++r) {
        auto& rk = e->ranks[static_cast<size_t>(r)];
        const uint32_t rs = seed + static_cast<uint32_t>(r) * 997u;
        rk.len = static_cast<int>(tokens.size());
        rk.has_mtp = with_mtp;
        rk.gdn_state_dtype = gdn_dtype;
        rk.ple_conv_ring = pattern_bytes(512, rs + 1);
        rk.S_state = {pattern_bytes(sstate_bytes, rs + 2), {}, pattern_bytes(sstate_bytes, rs + 3)};
        rk.conv_ring = {pattern_bytes(1024, rs + 4), {}, pattern_bytes(1024, rs + 5)};
        rk.k_cache.resize(3);
        rk.v_cache.resize(3);
        rk.idx_raw_k_ring.resize(3);
        rk.idx_k_pool.resize(3);
        if (scaled) {
            rk.k_scale.resize(3);
            rk.v_scale.resize(3);
        }
        if (layout.has_k_sink()) rk.k_sink.resize(3);
        if (layout.has_v_sink()) rk.v_sink.resize(3);

        const auto kraw = pattern_bytes(kv_bytes_per_layer, rs + 10);
        const auto vraw = pattern_bytes(kv_bytes_per_layer, rs + 11);
        const auto iraw = pattern_bytes(4096, rs + 12);
        rk.k_cache[1].assign_flat(kraw.data(), kraw.size(), blk);
        rk.v_cache[1].assign_flat(vraw.data(), vraw.size(), blk);
        rk.idx_raw_k_ring[1] = pattern_bytes(512, rs + 13);
        rk.idx_k_pool[1].assign_flat(iraw.data(), iraw.size(), 2048);
        if (scaled) {
            const auto ks = pattern_bytes(1024, rs + 14);
            const auto vs = pattern_bytes(1024, rs + 15);
            rk.k_scale[1].assign_flat(ks.data(), ks.size(), 512);
            rk.v_scale[1].assign_flat(vs.data(), vs.size(), 512);
        }
        if (layout.has_k_sink()) rk.k_sink[1] = pattern_bytes(2048, rs + 16);
        if (layout.has_v_sink()) rk.v_sink[1] = pattern_bytes(2048, rs + 17);

        if (with_mtp) {
            const auto mk = pattern_bytes(8192, rs + 20);
            const auto mv = pattern_bytes(8192, rs + 21);
            const auto mp = pattern_bytes(2048, rs + 22);
            rk.mtp_k_cache.assign_flat(mk.data(), mk.size(), 4096);
            rk.mtp_v_cache.assign_flat(mv.data(), mv.size(), 4096);
            if (scaled) {
                const auto mks = pattern_bytes(512, rs + 23);
                const auto mvs = pattern_bytes(512, rs + 24);
                rk.mtp_k_scale.assign_flat(mks.data(), mks.size(), 256);
                rk.mtp_v_scale.assign_flat(mvs.data(), mvs.size(), 256);
            }
            if (layout.has_k_sink()) rk.mtp_k_sink = pattern_bytes(1024, rs + 25);
            if (layout.has_v_sink()) rk.mtp_v_sink = pattern_bytes(1024, rs + 26);
            rk.mtp_idx_raw_k_ring = pattern_bytes(256, rs + 27);
            rk.mtp_idx_k_pool.assign_flat(mp.data(), mp.size(), 1024);
        }
    }

    if (with_dflash) {
        e->df_k_cache = {pattern_bytes(4096, seed + 40), pattern_bytes(4096, seed + 41)};
        e->df_v_cache = {pattern_bytes(4096, seed + 42), pattern_bytes(4096, seed + 43)};
    }
    e->recompute_bytes();
    return e;
}

static void flip_bit_in_file(const std::string& path, size_t byte_offset, uint8_t mask = 0x01u) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(f.good());
    f.seekg(static_cast<std::streamoff>(byte_offset));
    char ch = 0;
    f.read(&ch, 1);
    CHECK(f.good());
    ch = static_cast<char>(static_cast<uint8_t>(ch) ^ mask);
    f.seekp(static_cast<std::streamoff>(byte_offset));
    f.write(&ch, 1);
    f.flush();
    CHECK(f.good());
}

// ---------------------------------------------------------------------------
// 1. Round-trip spill & reload across BF16, INT8, k8v4, and GDN BF16 S_state
// ---------------------------------------------------------------------------
static void test_round_trip_all_formats() {
    // Castagnoli CRC32C standard check vector ("123456789" -> 0xE3069283).
    const uint8_t check_vec[9] = {'1','2','3','4','5','6','7','8','9'};
    CHECK(xe_crc32c(check_vec, 9) == 0xE3069283u);

    struct FormatCase {
        const char* name;
        Q4KvLayout layout;
        GdnStateDtype gdn;
        bool mtp;
        bool dflash;
        int ranks;
        bool fsync_writes;
    };
    const FormatCase cases[] = {
        {"bf16_fp32_mtp",      Q4KvLayout::symmetric(Q4KvQuant::Bf16), GdnStateDtype::F32,  true,  false, 2, false},
        {"int8_fp32_dflash",   Q4KvLayout::symmetric(Q4KvQuant::Int8), GdnStateDtype::F32,  false, true,  1, true},
        {"k8v4_fp32_single",   kQ4KvLayoutKInt8VM4b,                   GdnStateDtype::F32,  true,  false, 1, false},
        {"int8_bf16_sstate",   Q4KvLayout::symmetric(Q4KvQuant::Int8), GdnStateDtype::BF16, true,  true,  2, false},
        {"k8v4_bf16_sstate",   kQ4KvLayoutKInt8VM4b,                   GdnStateDtype::BF16, false, false, 1, true},
    };

    for (size_t i = 0; i < std::size(cases); ++i) {
        const auto& c = cases[i];
        TempDir td(c.name);
        const uint64_t model_hash = compute_q4_model_identity_hash(
            "/models/qwen4-35b-a3b", 40, 2048, 2, 256, 248320, c.ranks, 1, 1, c.name);

        NvmePrefixConfig cfg;
        cfg.dir = td.str();
        cfg.max_bytes = 64ULL << 20;
        cfg.model_identity_hash = model_hash;
        cfg.kv_layout = c.layout;
        cfg.fsync_writes = c.fsync_writes;

        const auto tokens = make_tokens(1000 + static_cast<int>(i) * 500, 320);
        auto orig = make_rich_entry(tokens, c.layout, c.gdn, c.mtp, c.dflash, 256, c.ranks, 32768,
                                    101u + static_cast<uint32_t>(i) * 37u);
        std::vector<int> followup = tokens;
        followup.push_back(424242);
        if (c.mtp) orig->mtp_next_token = followup.back();

        std::string key;
        {
            NvmePrefixStore store(cfg);
            CHECK(store.io_mode() == NvmeIoMode::Direct || store.io_mode() == NvmeIoMode::Buffered);
            key = store.make_entry_key(*orig);
            CHECK(store.spill_sync(orig));
            const auto st = store.stats();
            CHECK(st.tier3_spills == 1);
            CHECK(st.entry_count == 1);
            CHECK(st.cur_disk_bytes > kXep3Align);
            CHECK((st.cur_disk_bytes % kXep3Align) == 0);

            NvmeLoadStatus lstat = NvmeLoadStatus::NotFound;
            uint64_t dbytes = 0;
            auto loaded = store.load_entry_from_file(
                store.entry_path_for_key(key), c.gdn, &followup, orig->images, c.mtp, c.dflash, &lstat, &dbytes);
            CHECK(lstat == NvmeLoadStatus::Ok);
            CHECK(loaded != nullptr);
            CHECK(dbytes == st.cur_disk_bytes);
            if (loaded) CHECK(entry_equal(*orig, *loaded));
        }

        // Cold restart: reopen fresh NvmePrefixStore on the same directory and reload via find_and_load!
        {
            NvmePrefixStore reopened(cfg);
            CHECK(reopened.stats().entry_count == 1);
            if (c.mtp) {
                auto fork = followup;
                fork.back() = 0;
                CHECK(!reopened.find_and_load(fork, true, c.dflash, 256, orig->images, c.gdn, 0));
                int pos = -1;
                std::string reason;
                CHECK(reopened.diagnose_miss(fork, true, c.dflash, 256, orig->images, c.gdn, -1, pos, reason));
                CHECK(pos == (int)tokens.size() && reason == "tier3_mtp_lookahead_mismatch");
                CHECK(!reopened.diagnose_miss(fork, false, c.dflash, 256, orig->images, c.gdn, -1, pos, reason));
                NvmeLoadStatus status = NvmeLoadStatus::Ok;
                CHECK(!reopened.load_entry_from_file(reopened.entry_path_for_key(key), c.gdn, &fork,
                                                     orig->images, true, c.dflash, &status));
                CHECK(status == NvmeLoadStatus::TokenMismatch);
            }
            auto loaded = reopened.find_and_load(followup, c.mtp, c.dflash, 256, orig->images, c.gdn, 0);
            CHECK(loaded != nullptr);
            if (loaded) CHECK(entry_equal(*orig, *loaded));
            CHECK(reopened.stats().tier3_hits == 1);
            CHECK(reopened.stats().tier3_bytes_read > 0);

            if (c.mtp) {
                // Old XEP3 v1 entries have no lookahead. Their target state is
                // usable, but they must never satisfy an MTP request.
                auto legacy = std::make_shared<Q4PrefixEntry>(*orig);
                legacy->mtp_next_token = -1;
                const auto old_key = reopened.make_entry_key(*legacy);
                CHECK(old_key != key);
                CHECK(reopened.spill_sync(legacy));
                int pos = -1;
                std::string reason;
                CHECK(reopened.diagnose_miss(followup, true, c.dflash, 256, orig->images, c.gdn, -1, pos, reason));
                CHECK(pos == (int)tokens.size() && reason == "tier3_mtp_lookahead_missing");
                const auto path = reopened.entry_path_for_key(old_key);
                CHECK(!reopened.load_entry_from_file(path, c.gdn, &followup, orig->images, true, c.dflash));
                CHECK(reopened.load_entry_from_file(path, c.gdn, &followup, orig->images, false, c.dflash));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. End-to-end Q4PrefixCache: Tier-2 RAM eviction -> Tier-3 NVMe spill -> Tier-3 hit & promotion
// ---------------------------------------------------------------------------
static void test_end_to_end_eviction_spill_and_promotion() {
    TempDir td("e2e");
    constexpr size_t kHostRam = 64ULL << 30;
    const Q4KvLayout layout = Q4KvLayout::symmetric(Q4KvQuant::Int8);
    const uint64_t model_hash = compute_q4_model_identity_hash(
        "/models/qwen4-35b-a3b", 40, 2048, 2, 256, 248320, 1, 1, 1, "e2e");

    NvmePrefixConfig ncfg;
    ncfg.dir = td.str();
    ncfg.max_bytes = 64ULL << 20;
    ncfg.model_identity_hash = model_hash;
    ncfg.kv_layout = layout;

    auto store = std::make_shared<NvmePrefixStore>(ncfg);
    // 1 MiB Tier-2 RAM budget: fits ONE ~700 KiB snapshot, evicting the older session on switch!
    Q4PrefixCache cache(true, 1, kHostRam);
    cache.attach_tier3(store);
    CHECK(cache.has_tier3());

    const auto tok_a = make_tokens(10000, 1024);
    const auto tok_b = make_tokens(50000, 1024);
    auto entry_a = make_rich_entry(tok_a, layout, GdnStateDtype::F32, false, false, 0, 1, 320 * 1024, 11);
    auto entry_b = make_rich_entry(tok_b, layout, GdnStateDtype::F32, false, false, 0, 1, 320 * 1024, 22);
    CHECK(entry_a->total_bytes <= cache.max_bytes());
    CHECK(entry_a->total_bytes + entry_b->total_bytes > cache.max_bytes());

    // Put Session A into Tier-2 RAM.
    CHECK(cache.put(entry_a));
    CHECK(cache.contains(tok_a, 1024, false, false, entry_a->images));
    CHECK(cache.tier3_stats().tier3_spills == 0);

    // Put Session B -> exceeds 1 MiB Tier-2 RAM -> evicts A and spills A to Tier-3 NVMe!
    CHECK(cache.put(entry_b));
    cache.flush_tier3();
    CHECK(!cache.contains(tok_a, 1024, false, false, entry_a->images));
    CHECK(cache.contains(tok_b, 1024, false, false, entry_b->images));
    {
        const auto s = cache.tier3_stats();
        CHECK(s.tier3_spills == 1);
        CHECK(s.entry_count == 1);
        CHECK(s.cur_disk_bytes > 0);
    }

    // Return to Session A -> Tier-2 misses, Tier-3 hits, loads & promotes A back to Tier-2 RAM (spilling B)!
    std::vector<int> follow_a = tok_a;
    follow_a.push_back(777);
    auto hit_a = cache.find_longest_prefix(follow_a, false, false, 0, entry_a->images, GdnStateDtype::F32);
    CHECK(hit_a != nullptr);
    if (hit_a) CHECK(entry_equal(*entry_a, *hit_a));
    cache.flush_tier3();
    CHECK(cache.contains(tok_a, 1024, false, false, entry_a->images));
    CHECK(!cache.contains(tok_b, 1024, false, false, entry_b->images));
    {
        const auto s = cache.tier3_stats();
        CHECK(s.tier3_hits == 1);
        CHECK(s.tier3_spills == 2); // A and B each written once
        CHECK(s.tier3_bytes_read > 0);
    }

    // Ping-pong back to Session B -> promotes B from Tier-3; A is already persisted on disk so zero redundant write!
    std::vector<int> follow_b = tok_b;
    follow_b.push_back(888);
    auto hit_b = cache.find_best(follow_b, false, false, 0, entry_b->images, GdnStateDtype::F32);
    CHECK(hit_b != nullptr);
    if (hit_b) CHECK(entry_equal(*entry_b, *hit_b));
    cache.flush_tier3();
    {
        const auto s = cache.tier3_stats();
        CHECK(s.tier3_hits == 2);
        CHECK(s.tier3_spills == 2); // zero SSD write amplification on ping-pong!
    }

    // Shorter Tier-2 match (256 tokens) vs longer Tier-3 match (1024 tokens): Tier-3 must win!
    const std::vector<int32_t> tok_a_short(tok_a.begin(), tok_a.begin() + 256);
    auto entry_a_short = make_rich_entry(tok_a_short, layout, GdnStateDtype::F32, false, false, 0, 1, 16 * 1024, 33);
    entry_a_short->images = entry_a->images;
    CHECK(cache.put(entry_a_short));
    CHECK(cache.contains(tok_a_short, 256, false, false, entry_a->images));
    auto hit_long = cache.find_longest_prefix(follow_a, false, false, 0, entry_a->images, GdnStateDtype::F32);
    CHECK(hit_long != nullptr && hit_long->tokens.size() == 1024);
    CHECK(cache.tier3_stats().tier3_hits == 3);
}

// ---------------------------------------------------------------------------
// 3. Corruption injection: single-bit flip in header, payload, token table -> CRC32C fail-closed
// ---------------------------------------------------------------------------
static void test_corruption_injection() {
    TempDir td("corrupt");
    const Q4KvLayout layout = Q4KvLayout::symmetric(Q4KvQuant::Bf16);
    const uint64_t model_hash = compute_q4_model_identity_hash(
        "/models/qwen4-35b-a3b", 40, 2048, 2, 256, 248320, 1, 1, 1, "corrupt");

    NvmePrefixConfig ncfg;
    ncfg.dir = td.str();
    ncfg.max_bytes = 64ULL << 20;
    ncfg.model_identity_hash = model_hash;
    ncfg.kv_layout = layout;

    const auto tokens = make_tokens(2000, 256);
    std::vector<int> followup = tokens;
    followup.push_back(999);
    auto orig = make_rich_entry(tokens, layout, GdnStateDtype::F32, false, false, 0, 1, 32768, 77);

    NvmePrefixStore store(ncfg);
    const std::string key = store.make_entry_key(*orig);
    const std::string path = store.entry_path_for_key(key);

    // Helper: write fresh copy, corrupt, verify fail-closed status.
    auto check_corrupt = [&](const std::function<void(const std::string&)>& mutator, NvmeLoadStatus want) {
        store.clear();
        CHECK(store.spill_sync(orig));
        mutator(path);
        NvmeLoadStatus got = NvmeLoadStatus::Ok;
        auto res = store.load_entry_from_file(path, GdnStateDtype::F32, &followup, orig->images, false, false, &got);
        CHECK(res == nullptr);
        CHECK(got == want);
    };

    // 1. Single-bit flip in magic (offset 0) -> BadMagic
    check_corrupt([](const std::string& p) { flip_bit_in_file(p, 0, 0x01u); }, NvmeLoadStatus::BadMagic);
    // 2. Single-bit flip in version (offset 4) -> BadVersion
    check_corrupt([](const std::string& p) { flip_bit_in_file(p, 4, 0x02u); }, NvmeLoadStatus::BadVersion);
    // 3. Single-bit flip in header metadata (offset 32: model_identity_hash) -> HeaderCrcMismatch
    check_corrupt([](const std::string& p) { flip_bit_in_file(p, 32, 0x80u); }, NvmeLoadStatus::HeaderCrcMismatch);
    // 4. Single-bit flip in header zero-pad (offset 2048) -> HeaderCrcMismatch
    check_corrupt([](const std::string& p) { flip_bit_in_file(p, 2048, 0x04u); }, NvmeLoadStatus::HeaderCrcMismatch);
    // 5. Single-bit flip in token table (offset 4096 + 16) -> PayloadCrcMismatch
    check_corrupt([](const std::string& p) { flip_bit_in_file(p, kXep3Align + 16, 0x01u); }, NvmeLoadStatus::PayloadCrcMismatch);
    // 6. Single-bit flip deep in KV tensor payload -> PayloadCrcMismatch
    check_corrupt([](const std::string& p) { flip_bit_in_file(p, kXep3Align + 8192, 0x40u); }, NvmeLoadStatus::PayloadCrcMismatch);
    // 7. File truncation -> SizeMismatch
    check_corrupt([](const std::string& p) { fs::resize_file(p, kXep3Align + 512); }, NvmeLoadStatus::SizeMismatch);

    // 8. End-to-end through Q4PrefixCache: corrupt file on disk -> clean miss, file unlinked,
    //    tier3_corrupt_rejects incremented, and Cache-Miss Inspector reports tier3_corrupt_rejected!
    store.clear();
    Q4PrefixCache cache(true, 1, 64ULL << 30);
    cache.set_tier3(&store);
    CHECK(store.spill_sync(orig));
    CHECK(fs::exists(path));
    flip_bit_in_file(path, kXep3Align + 24, 0x10u); // flip 1 bit in token table
    const uint64_t rejects_before = cache.tier3_stats().tier3_corrupt_rejects;
    auto miss = cache.find_best(followup, false, false, 0, orig->images, GdnStateDtype::F32);
    CHECK(miss == nullptr);
    CHECK(!fs::exists(path)); // unlinked fail-closed!
    CHECK(cache.tier3_stats().tier3_corrupt_rejects == rejects_before + 1);
    int miss_pos = -1;
    std::string miss_reason;
    cache.diagnose_miss(followup, false, false, 0, orig->images, miss_pos, miss_reason, GdnStateDtype::F32);
    CHECK(miss_pos == 256 && miss_reason == "tier3_corrupt_rejected");
}

// ---------------------------------------------------------------------------
// 4. Cross-dtype / cross-layout / cross-model-identity mismatch -> fail-closed
// ---------------------------------------------------------------------------
static void test_cross_dtype_layout_model_mismatch() {
    TempDir td("mismatch");
    const uint64_t hash_a = compute_q4_model_identity_hash(
        "/models/qwen4-a", 40, 2048, 2, 256, 248320, 1, 1, 1, "a");
    const uint64_t hash_b = compute_q4_model_identity_hash(
        "/models/qwen4-b", 40, 2048, 2, 256, 248320, 1, 1, 1, "b");
    CHECK(hash_a != hash_b);

    const auto tokens = make_tokens(3000, 256);
    std::vector<int> followup = tokens;
    followup.push_back(555);

    // Spill an INT8 + FP32 S_state snapshot under model A.
    NvmePrefixConfig cfg_int8_a;
    cfg_int8_a.dir = td.str();
    cfg_int8_a.max_bytes = 64ULL << 20;
    cfg_int8_a.model_identity_hash = hash_a;
    cfg_int8_a.kv_layout = Q4KvLayout::symmetric(Q4KvQuant::Int8);

    auto snap_int8_f32 = make_rich_entry(tokens, cfg_int8_a.kv_layout, GdnStateDtype::F32, false, false, 0, 1, 16384, 51);
    std::string file_path;
    {
        NvmePrefixStore store_a(cfg_int8_a);
        CHECK(store_a.spill_sync(snap_int8_f32));
        file_path = store_a.entry_path_for_key(store_a.make_entry_key(*snap_int8_f32));
        CHECK(fs::exists(file_path));

        // Same model & layout, wrong GDN S_state dtype (BF16 vs FP32) -> rejected fail-closed!
        NvmeLoadStatus st = NvmeLoadStatus::Ok;
        CHECK(store_a.load_entry_from_file(file_path, GdnStateDtype::BF16, &followup, snap_int8_f32->images,
                                           false, false, &st) == nullptr);
        CHECK(st == NvmeLoadStatus::GdnDtypeMismatch);

        // Through Q4PrefixCache: BF16 query misses FP32 entry and inspector reports tier3_mode_mismatch_gdn_sstate.
        Q4PrefixCache cache(true, 4, 64ULL << 30);
        cache.set_tier3(&store_a);
        CHECK(cache.find_best(followup, false, false, 0, snap_int8_f32->images, GdnStateDtype::BF16) == nullptr);
        int pos = -1;
        std::string reason;
        cache.diagnose_miss(followup, false, false, 0, snap_int8_f32->images, pos, reason, GdnStateDtype::BF16);
        CHECK(pos == 256 && reason == "tier3_mode_mismatch_gdn_sstate");
    }

    // Reopen same directory with k8v4 layout (int8 vs k8v4) -> rejected fail-closed!
    {
        NvmePrefixConfig cfg_k8v4 = cfg_int8_a;
        cfg_k8v4.kv_layout = kQ4KvLayoutKInt8VM4b;
        NvmePrefixStore store_k8v4(cfg_k8v4);
        CHECK(store_k8v4.stats().entry_count == 0); // incompatible file not indexed
        NvmeLoadStatus st = NvmeLoadStatus::Ok;
        CHECK(store_k8v4.load_entry_from_file(file_path, GdnStateDtype::F32, &followup, snap_int8_f32->images,
                                              false, false, &st) == nullptr);
        CHECK(st == NvmeLoadStatus::KvLayoutMismatch);
        CHECK(store_k8v4.find_and_load(followup, false, false, 0, snap_int8_f32->images, GdnStateDtype::F32, 0) == nullptr);
        CHECK(fs::exists(file_path)); // untouched for original layout
    }

    // Reopen same directory with different model_identity_hash -> rejected fail-closed!
    {
        NvmePrefixConfig cfg_model_b = cfg_int8_a;
        cfg_model_b.model_identity_hash = hash_b;
        NvmePrefixStore store_b(cfg_model_b);
        CHECK(store_b.stats().entry_count == 0);
        NvmeLoadStatus st = NvmeLoadStatus::Ok;
        CHECK(store_b.load_entry_from_file(file_path, GdnStateDtype::F32, &followup, snap_int8_f32->images,
                                           false, false, &st) == nullptr);
        CHECK(st == NvmeLoadStatus::ModelIdentityMismatch);
        CHECK(store_b.find_and_load(followup, false, false, 0, snap_int8_f32->images, GdnStateDtype::F32, 0) == nullptr);
    }

    // Also verify BF16 S_state file rejected by FP32 query!
    {
        NvmePrefixStore store_a(cfg_int8_a);
        const auto tok2 = make_tokens(9000, 256);
        std::vector<int> follow2 = tok2;
        follow2.push_back(77);
        auto snap_bf16 = make_rich_entry(tok2, cfg_int8_a.kv_layout, GdnStateDtype::BF16, false, false, 0, 1, 16384, 62);
        CHECK(store_a.spill_sync(snap_bf16));
        const std::string p2 = store_a.entry_path_for_key(store_a.make_entry_key(*snap_bf16));
        NvmeLoadStatus st = NvmeLoadStatus::Ok;
        CHECK(store_a.load_entry_from_file(p2, GdnStateDtype::F32, &follow2, snap_bf16->images,
                                           false, false, &st) == nullptr);
        CHECK(st == NvmeLoadStatus::GdnDtypeMismatch);
    }
}

// ---------------------------------------------------------------------------
// 5. LRU disk quota enforcement, oversized refusal & stale .tmp.* cleanup on startup
// ---------------------------------------------------------------------------
static void test_lru_quota_and_tmp_cleanup() {
    TempDir td("quota");
    // Create stale .tmp.* files before startup.
    const fs::path tmp1 = td.path / ".tmp.deadbeef.12345.0";
    const fs::path tmp2 = td.path / ".tmp.cafebabe.12345.1";
    { std::ofstream(tmp1) << "partial"; std::ofstream(tmp2) << "crash"; }
    CHECK(fs::exists(tmp1) && fs::exists(tmp2));

    const Q4KvLayout layout = Q4KvLayout::symmetric(Q4KvQuant::Bf16);
    const uint64_t model_hash = compute_q4_model_identity_hash(
        "/models/qwen4-35b-a3b", 40, 2048, 2, 256, 248320, 1, 1, 1, "quota");

    const auto t1 = make_tokens(100, 256);
    const auto t2 = make_tokens(2000, 256);
    const auto t3 = make_tokens(4000, 256);
    auto e1 = make_rich_entry(t1, layout, GdnStateDtype::F32, false, false, 0, 1, 32768, 1);
    auto e2 = make_rich_entry(t2, layout, GdnStateDtype::F32, false, false, 0, 1, 32768, 2);
    auto e3 = make_rich_entry(t3, layout, GdnStateDtype::F32, false, false, 0, 1, 32768, 3);
    const uint64_t one_disk = nvme_prefix_detail::estimate_entry_disk_bytes(*e1);
    CHECK(one_disk > kXep3Align && (one_disk % kXep3Align) == 0);

    // Quota fits 2 snapshots, NOT 3!
    NvmePrefixConfig ncfg;
    ncfg.dir = td.str();
    ncfg.max_bytes = 2 * one_disk + kXep3Align;
    ncfg.model_identity_hash = model_hash;
    ncfg.kv_layout = layout;

    NvmePrefixStore store(ncfg);
    CHECK(store.startup_tmp_cleaned() == 2);
    CHECK(!fs::exists(tmp1) && !fs::exists(tmp2));

    // Spill e1, then e2.
    CHECK(store.spill_sync(e1));
    CHECK(store.spill_sync(e2));
    CHECK(store.stats().entry_count == 2);
    CHECK(store.stats().cur_disk_bytes == 2 * one_disk);

    // Hit e1 so e1 becomes MRU and e2 becomes LRU!
    std::vector<int> f1 = t1; f1.push_back(1);
    std::vector<int> f2 = t2; f2.push_back(2);
    std::vector<int> f3 = t3; f3.push_back(3);
    CHECK(store.find_and_load(f1, false, false, 0, e1->images, GdnStateDtype::F32, 0) != nullptr);

    // Spill e3 -> must evict e2 (oldest LRU), keeping e1 and e3 within quota!
    CHECK(store.spill_sync(e3));
    const auto st = store.stats();
    CHECK(st.entry_count == 2);
    CHECK(st.cur_disk_bytes <= ncfg.max_bytes);
    CHECK(st.tier3_evictions == 1);
    CHECK(fs::exists(store.entry_path_for_key(store.make_entry_key(*e1))));
    CHECK(!fs::exists(store.entry_path_for_key(store.make_entry_key(*e2))));
    CHECK(fs::exists(store.entry_path_for_key(store.make_entry_key(*e3))));

    // Inspector reports e2 as tier3_evicted_by_quota.
    int miss_pos = -1;
    std::string miss_reason;
    CHECK(store.diagnose_miss(f2, false, false, 0, e2->images, GdnStateDtype::F32, -1, miss_pos, miss_reason));
    CHECK(miss_pos == 256 && miss_reason == "tier3_evicted_by_quota");

    // Single snapshot larger than max_bytes -> refused cleanly without crashing or evicting valid files!
    const auto t_big = make_tokens(9000, 256);
    auto e_big = make_rich_entry(t_big, layout, GdnStateDtype::F32, false, false, 0, 1, 256 * 1024, 9);
    CHECK(nvme_prefix_detail::estimate_entry_disk_bytes(*e_big) > ncfg.max_bytes);
    CHECK(!store.spill(e_big));
    CHECK(store.stats().tier3_oversized_refusals == 1);
    CHECK(store.stats().entry_count == 2); // e1 and e3 remain intact
}

// ---------------------------------------------------------------------------
// 6. Strict CLI & environment validation
// ---------------------------------------------------------------------------
static void test_cli_and_env_validation() {
    // Default OFF when unset.
    {
        const auto opt = resolve_nvme_prefix_cli(true, false, "", false, "", nullptr, nullptr);
        CHECK(!opt.enabled && opt.dir.empty() && opt.max_gb == 32 && opt.max_bytes() == 0);
    }
    // CLI dir enables with default 32 GiB.
    {
        const auto opt = resolve_nvme_prefix_cli(true, true, "/tmp/nvme_cache", false, "", nullptr, nullptr);
        CHECK(opt.enabled && opt.dir == "/tmp/nvme_cache" && opt.max_gb == 32 &&
              opt.max_bytes() == (32ULL << 30));
    }
    // Env vars work when CLI flags omitted; CLI wins over env.
    {
        const auto env_only = resolve_nvme_prefix_cli(true, false, "", false, "", "/tmp/from_env", "64");
        CHECK(env_only.enabled && env_only.dir == "/tmp/from_env" && env_only.max_gb == 64);
        const auto cli_wins = resolve_nvme_prefix_cli(true, true, "/tmp/from_cli", true, "128", "/tmp/from_env", "64");
        CHECK(cli_wins.enabled && cli_wins.dir == "/tmp/from_cli" && cli_wins.max_gb == 128);
    }
    // Boundary valid values: 1 and 4096.
    CHECK(parse_nvme_prefix_gb_str("1", "--prefix-cache-nvme-gb") == 1);
    CHECK(parse_nvme_prefix_gb_str("4096", "--prefix-cache-nvme-gb") == 4096);

    // Invalid GB values (0, negative, > 4096, non-numeric, suffix, whitespace, float, empty) -> fail closed!
    for (const char* bad : {"0", "-1", "-32", "4097", "999999999999999999999",
                            "abc", "32gb", " 32", "32 ", "32.5", "0x20", "+32", ""}) {
        CHECK(throws_with([&] {
            (void)resolve_nvme_prefix_cli(true, true, "/tmp/x", true, bad, nullptr, nullptr);
        }, "--prefix-cache-nvme-gb"));
    }
    for (const char* bad_env : {"0", "-5", "4097", "notanint", "16G"}) {
        CHECK(throws_with([&] {
            (void)resolve_nvme_prefix_cli(true, false, "", false, "", "/tmp/x", bad_env);
        }, "XE_PREFIX_CACHE_NVME_GB"));
    }

    // Empty explicit CLI dir -> fail closed.
    CHECK(throws_with([&] {
        (void)resolve_nvme_prefix_cli(true, true, "", false, "", nullptr, nullptr);
    }, "non-empty"));

    // Combining with --no-prefix-cache -> fail closed!
    CHECK(throws_with([&] {
        (void)resolve_nvme_prefix_cli(false, true, "/tmp/x", false, "", nullptr, nullptr);
    }, "--no-prefix-cache"));
    CHECK(throws_with([&] {
        (void)resolve_nvme_prefix_cli(false, false, "", false, "", "/tmp/x", nullptr);
    }, "--no-prefix-cache"));
    CHECK(throws_with([&] {
        (void)resolve_nvme_prefix_cli(false, false, "", true, "16", nullptr, nullptr);
    }, "--no-prefix-cache"));

    // Non-directory path -> verify_nvme_prefix_dir_writable fails closed!
    {
        TempDir td("notdir");
        const fs::path reg = td.path / "regular_file";
        { std::ofstream(reg) << "hello"; }
        CHECK(throws_with([&] { verify_nvme_prefix_dir_writable(reg.string()); }, "not a directory"));
    }

    // cli_config.hpp registration matches flag types.
    CHECK(cli_value("prefix-cache-nvme-dir") == CliValue::String);
    CHECK(cli_value("prefix-cache-nvme-gb") == CliValue::Integer);
}

int main() {
    SECTION("Round-trip XEP3 spill & reload (BF16, INT8, k8v4, GDN BF16 S_state, restart)",
            test_round_trip_all_formats);
    SECTION("End-to-end Q4PrefixCache Tier-2 eviction -> Tier-3 NVMe spill -> Tier-3 hit & promotion",
            test_end_to_end_eviction_spill_and_promotion);
    SECTION("Corruption injection (header, token table, payload, truncation) -> CRC32C fail-closed",
            test_corruption_injection);
    SECTION("Cross-dtype / cross-layout / cross-model-identity mismatch -> fail-closed",
            test_cross_dtype_layout_model_mismatch);
    SECTION("LRU disk quota enforcement, oversized refusal & stale .tmp.* cleanup on startup",
            test_lru_quota_and_tmp_cleanup);
    SECTION("Strict CLI & env validation (--prefix-cache-nvme-dir / --prefix-cache-nvme-gb)",
            test_cli_and_env_validation);

    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
