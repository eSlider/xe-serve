// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the host tiers of the routed-expert cache (src/qwen4_moe_tiers.hpp).
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -pthread tests/test_moe_tiers_cpu.cpp -o test_moe_tiers_cpu
//   XE_TIER_TEST_DIR=<dir on a real disk> ./test_moe_tiers_cpu     (default: the current directory; tmpfs has no O_DIRECT)
#include "../src/qwen4_moe_tiers.hpp"

#include <cassert>
#include <fstream>
#include <map>
#include <new>
#include <random>
#include <set>

using namespace xe2;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static size_t g_fail_alloc_size = 0;
static int g_fail_alloc_skip = 0;
static size_t g_alloc_log[64];
static size_t g_alloc_log_count = 0;

void* operator new(std::size_t n) {
    if (g_fail_alloc_size != 0) {
        if (g_alloc_log_count < sizeof(g_alloc_log) / sizeof(g_alloc_log[0])) g_alloc_log[g_alloc_log_count] = n;
        ++g_alloc_log_count;
    }
    if (n == g_fail_alloc_size) {
        if (g_fail_alloc_skip > 0) {
            --g_fail_alloc_skip;
        } else {
            throw std::bad_alloc();
        }
    }
    void* p = std::malloc(n == 0 ? 1 : n);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void operator delete(void* p) noexcept { std::free(p); }
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

struct AllocFailScope {
    explicit AllocFailScope(size_t n, int skip = 0) {
        g_fail_alloc_size = n;
        g_fail_alloc_skip = skip;
        g_alloc_log_count = 0;
    }
    ~AllocFailScope() {
        g_fail_alloc_size = 0;
        g_fail_alloc_skip = 0;
    }
};

static bool throws(const std::function<void()>& f) { try { f(); } catch (const std::exception&) { return true; } return false; }

// ---- MoeHostTier against a naive model -------------------------------------------------------------------------------
static void test_host_tier() {
    std::mt19937 rng(7);
    const int K = 200, S = 24;
    MoeHostTier t(K, S);
    std::vector<uint64_t> last(S, 0);        // 0 = free
    std::vector<uint64_t> pin(S, 0);
    uint64_t clock = 1;
    uint64_t epoch = 1;
    for (int it = 0; it < 20000; ++it) {
        const int op = (int)(rng() % 4);
        if (op == 0 && it % 7 == 0) { ++epoch; continue; }
        if (op <= 1) {   // miss path: victim then assign
            const int key = (int)(rng() % K);
            if (t.lookup(key) >= 0) continue;
            // model: oldest slot not pinned by this epoch; free slots (last == 0) are oldest, in slot order
            int want = -1;
            uint64_t best = UINT64_MAX;
            for (int s = 0; s < S; ++s) if (pin[s] != epoch && last[s] < best) { best = last[s]; want = s; }
            const int got = t.take_victim(epoch);
            CHECK(got == want);
            if (got < 0) { ++epoch; continue; }
            t.assign(got, key); last[got] = clock++; t.pin(got, epoch); pin[got] = epoch;
        } else if (op == 2) {   // hit path: touch and pin
            const int key = (int)(rng() % K);
            const int s = t.lookup(key);
            if (s < 0) continue;
            t.touch(s); last[s] = clock++; t.pin(s, epoch); pin[s] = epoch;
        } else if (it % 11 == 0) t.check_invariants();
    }
    t.check_invariants();
    // every slot pinned: no victim
    ++epoch;
    for (int s = 0; s < S; ++s) t.pin(s, epoch);
    CHECK(t.take_victim(epoch) == -1);
    CHECK(throws([&] { t.assign(0, 0); t.assign(1, 0); }));   // double map of one key
    CHECK(throws([] { MoeHostTier(0, 4); }));
    // seed_freq protects known-hot experts from LFU eviction (and clamps to 65000).
    {
        MoeHostTier lt(16, 4);
        for (int s = 0; s < 4; ++s) lt.assign(s, s);
        lt.seed_freq(0, 40);
        lt.seed_freq(1, 20);
        lt.seed_freq(2, 65500u);
        CHECK(lt.hit_freq(2) == 65000u);
        int evicted = -1;
        const int vs = lt.take_victim_lfu(1, 4, &evicted);
        CHECK(vs == 3 && evicted == 3);
    }
    std::puts("host tier: model match over 20000 ops, invariants hold");
}

static void test_row_region_alignment_math() {
    const size_t ps[] = {0, 1, 2, 7, 511, 512, 4095, 4096, 4097, 4098, 8191, 8192, 8193, 10240, 12296};
    CHECK(moe_row_region_bytes(0) == 0);
    for (size_t per : ps) {
        const size_t got = moe_row_region_bytes(per);
        if (per == 0) continue;
        CHECK(got % kMoeIoAlign == 0);
        size_t want = 0;
        for (size_t skew = 0; skew < kMoeIoAlign; ++skew) want = std::max(want, moe_align_up(skew + per));
        CHECK(got >= want);
        CHECK(got == want);   // tight: per + 4095 already reaches the worst skew before rounding
    }
    std::puts("row-region alignment math: exact tight 4 KiB multiples for unaligned rows");
}

// ---- tier-3 reads over a synthetic shard -------------------------------------------------------------------------------
struct Shard {
    std::string path;
    std::vector<uint8_t> bytes;
    std::vector<std::vector<MoeColdRow>> cold;
    int L, E, T;
};

static Shard make_shard(const std::string& dir, int L, int E, std::vector<size_t> per_expert, uint64_t first_off, bool aligned) {
    Shard s;
    s.L = L; s.E = E; s.T = (int)per_expert.size();
    s.path = dir + "/xe_tier_test_shard.bin";
    uint64_t off = first_off;
    s.cold.assign(L, {});
    for (int l = 0; l < L; ++l)
        for (int t = 0; t < s.T; ++t) {
            const size_t pe = aligned ? per_expert[t] : per_expert[t] + 8;   // unaligned strides force buffered mode
            s.cold[l].push_back({0, off, pe});
            off += (uint64_t)E * pe + 40;   // odd gap: every row starts at a different skew
        }
    s.bytes.resize(off);
    std::mt19937_64 rng(11);
    for (auto& b : s.bytes) b = (uint8_t)rng();
    std::ofstream(s.path, std::ios::binary).write(reinterpret_cast<const char*>(s.bytes.data()), (std::streamsize)s.bytes.size());
    return s;
}

static uint8_t* heap_alloc(size_t n) {
    void* p = nullptr;
    CHECK(posix_memalign(&p, kMoeIoAlign, n) == 0);
    std::memset(p, 0xA5, n);
    return static_cast<uint8_t*>(p);
}

struct ImportedAllocMock {
    int fail_call = 0;   // 1-based allocation call that returns nullptr; 0 = never fail
    int calls = 0, alloc_count = 0, freed_count = 0;
    bool bad_release = false;
    std::vector<std::pair<uint8_t*, size_t>> live;

    uint8_t* alloc(size_t n) {
        ++calls;
        if (fail_call == calls) return nullptr;
        void* p = nullptr;
        if (posix_memalign(&p, kMoeIoAlign, n) != 0 || p == nullptr) return nullptr;
        std::memset(p, 0xA5, n);
        ++alloc_count;
        live.push_back({static_cast<uint8_t*>(p), n});
        return static_cast<uint8_t*>(p);
    }
    void release(uint8_t* p, size_t n) {
        auto it = std::find_if(live.begin(), live.end(), [p](const auto& b) { return b.first == p; });
        if (it == live.end() || it->second != n) bad_release = true;
        else live.erase(it);
        ++freed_count;
        std::free(p);
    }
};

static bool o_direct_ok(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) return false;
    void* b = nullptr; CHECK(posix_memalign(&b, 4096, 4096) == 0);
    const ssize_t n = ::pread(fd, b, 4096, 0);
    std::free(b); ::close(fd);
    return n > 0;
}

static void check_expert(const Shard& s, int layer, int e, const uint8_t* const* src) {
    for (int t = 0; t < s.T; ++t) {
        const auto& row = s.cold[layer][t];
        const uint64_t off = row.base_off + (uint64_t)e * row.per_expert;
        CHECK(std::memcmp(src[t], s.bytes.data() + off, row.per_expert) == 0);
    }
}

static void test_mode(const std::string& dir, const char* mode, bool aligned) {
    const int L = 3, E = 16;
    Shard sh = make_shard(dir, L, E, {8192, 4096, 12288}, 1234, aligned);
    const int host_slots = 20, ring_slots = 8;
    MoeTierStore st(E, sh.cold, {sh.path}, host_slots, ring_slots, heap_alloc, sh.bytes.data() + sh.cold[0][0].base_off, 4, mode);
    if (mode) CHECK(std::string(moe_io_mode_name(st.mode())) == mode);
    std::printf("  mode %-8s (%s): slot %zu B\n", moe_io_mode_name(st.mode()), st.mode_note().c_str(), st.slot_bytes());
    std::mt19937 rng(3);
    std::vector<const uint8_t*> out(8 * sh.T);
    // decode: all sources of one call stay valid together (a later miss never evicts an earlier source of the same call)
    for (int it = 0; it < 400; ++it) {
        const int layer = (int)(rng() % L);
        std::set<int> pick;
        while ((int)pick.size() < 8) pick.insert((int)(rng() % E));
        std::vector<int> ex(pick.begin(), pick.end());
        std::shuffle(ex.begin(), ex.end(), rng);
        st.resolve_decode(layer, ex.data(), 8, out.data());
        for (int i = 0; i < 8; ++i) check_expert(sh, layer, ex[i], &out[(size_t)i * sh.T]);
        if (it % 50 == 0) st.host().check_invariants();
    }
    CHECK(st.stats_decode().t2_hits > 0 && st.stats_decode().t3_reads > 0);
    // a repeat of the same call is all tier-2 hits
    {
        const int ex[4] = {1, 5, 9, 13};
        std::vector<const uint8_t*> a(4 * sh.T);
        st.resolve_decode(0, ex, 4, a.data());
        const auto before = st.stats_decode().t3_reads;
        st.resolve_decode(0, ex, 4, a.data());
        CHECK(st.stats_decode().t3_reads == before);
        for (int i = 0; i < 4; ++i) check_expert(sh, 0, ex[i], &a[(size_t)i * sh.T]);
    }
    // prefill: misses go through the ring, tier 2 is not touched
    const int resident = st.host().resident();
    for (int half = 0; half < 2; ++half) {
        const int ex[4] = {2, 3, 7, 11};
        std::vector<const uint8_t*> a(4 * sh.T);
        st.resolve_prefill(1, ex, 4, half, a.data());
        for (int i = 0; i < 4; ++i) check_expert(sh, 1, ex[i], &a[(size_t)i * sh.T]);
    }
    CHECK(st.host().resident() == resident);
    CHECK(st.stats_prefill().t3_bytes > 0);
    std::vector<int> big(E);
    for (int i = 0; i < E; ++i) big[i] = i;
    std::vector<const uint8_t*> a((size_t)E * sh.T);
    int lay = 0, misses = 0;   // the layer with the fewest tier-2 residents has at least 16 - 20/3 misses
    for (int l = 0, best = -1; l < L; ++l) {
        int m = 0;
        for (int e : big) m += st.host().lookup(l * E + e) < 0;
        if (m > best) { best = m; lay = l; misses = m; }
    }
    CHECK(misses > ring_slots / 2);
    CHECK(throws([&] { st.resolve_prefill(lay, big.data(), E, 0, a.data()); }));   // more misses than a ring half holds
    // the last expert of the last tensor: the aligned superset runs past the end of the file
    {
        const int ex[1] = {E - 1};
        std::vector<const uint8_t*> b(sh.T);
        st.resolve_decode(L - 1, ex, 1, b.data());
        check_expert(sh, L - 1, E - 1, b.data());
    }
    std::remove(sh.path.c_str());
}

static void test_probe_and_failures(const std::string& dir) {
    Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
    {
        MoeTierStore st(8, sh.cold, {sh.path}, 4, 4, heap_alloc, sh.bytes.data() + sh.cold[0][0].base_off, 2);
        std::printf("  probe chose %s: %s\n", moe_io_mode_name(st.mode()), st.mode_note().c_str());
        CHECK(st.mode() == (o_direct_ok(sh.path) ? MoeIoMode::Direct : MoeIoMode::Buffered));
    }
    std::remove(sh.path.c_str());
    Shard un = make_shard(dir, 2, 8, {4096, 8192}, 777, false);
    {
        const bool direct = o_direct_ok(un.path);
        MoeTierStore st(8, un.cold, {un.path}, 4, 4, heap_alloc, un.bytes.data() + un.cold[0][0].base_off, 2);
        CHECK(st.mode() == (direct ? MoeIoMode::Direct : MoeIoMode::Buffered));   // unaligned rows no longer force buffered mode
        const int ex[1] = {5};
        std::vector<const uint8_t*> out((size_t)un.T);
        st.resolve_decode(1, ex, 1, out.data());
        check_expert(un, 1, ex[0], out.data());
        if (!direct) CHECK(throws([&] { MoeTierStore bad(8, un.cold, {un.path}, 4, 4, heap_alloc, nullptr, 2, "direct"); }));
    }
    CHECK(throws([&] { MoeTierStore bad(8, un.cold, {un.path}, 4, 4, heap_alloc, nullptr, 2, "nonsense"); }));
    CHECK(throws([&] { MoeTierStore bad(8, un.cold, {un.path + ".missing"}, 4, 4, heap_alloc, nullptr, 2); }));
    {   // wrong expected bytes: the probe must refuse to continue
        if (o_direct_ok(un.path)) {
            Shard ok = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
            std::vector<uint8_t> wrong(ok.cold[0][0].per_expert, 0x11);
            CHECK(throws([&] { MoeTierStore bad(8, ok.cold, {ok.path}, 4, 4, heap_alloc, wrong.data(), 2); }));
        }
    }
    // short file: a row that points past the end fails closed instead of returning stale bytes
    {
        Shard cut = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        std::ofstream(cut.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(cut.bytes.data()), 5000);
        MoeTierStore st(8, cut.cold, {cut.path}, 4, 4, heap_alloc, nullptr, 2, "buffered");
        const int ex[1] = {7};
        std::vector<const uint8_t*> o(2);
        CHECK(throws([&] { st.resolve_decode(1, ex, 1, o.data()); }));
        std::remove(cut.path.c_str());
    }
    std::remove(un.path.c_str());
    std::puts("probe and fail-closed checks pass");
}


static void test_fault_injection_rollback(const std::string& dir) {
    Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
    MoeTierStore st(8, sh.cold, {sh.path}, 8, 4, heap_alloc, nullptr, 2, "buffered");
    std::vector<const uint8_t*> out(2 * sh.T);
    const int warm[2] = {0, 1};
    st.resolve_decode(1, warm, 2, out.data());
    for (int i = 0; i < 2; ++i) check_expert(sh, 1, warm[i], &out[(size_t)i * sh.T]);
    CHECK(st.host().resident() > 0);

    const auto& row = sh.cold[1][1];
    const uint64_t keep = row.base_off + 2ULL * row.per_expert;   // experts 0..1 of the last tensor stay whole
    std::ofstream(sh.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(sh.bytes.data()), (std::streamsize)keep);
    const int mixed[2] = {0, 7};   // hit in tier 2 + tier-3 read truncated inside expert 7
    bool threw = false;
    try {
        st.resolve_decode(1, mixed, 2, out.data());
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    CHECK(st.host().resident() == 0);
    for (int l = 0; l < sh.L; ++l)
        for (int e = 0; e < sh.E; ++e)
            CHECK(st.host().lookup(l * sh.E + e) == -1);
    st.host().check_invariants();

    const int valid[1] = {1};
    std::vector<const uint8_t*> good(sh.T);
    st.resolve_decode(1, valid, 1, good.data());
    check_expert(sh, 1, valid[0], good.data());
    CHECK(st.host().resident() == 1);
    st.host().check_invariants();
    std::remove(sh.path.c_str());
    std::puts("fault-injection rollback: tier-2 reset is total and later valid reads are exact");
}

static void test_prefill_warm_fill(const std::string& dir) {
    // Cold tier 2: admitted prefill misses read straight into free pinned slots and become decode hits.
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 6, 4, heap_alloc, nullptr, 2, "buffered");
        const int ex[4] = {0, 1, 2, 3};
        const uint8_t admit[4] = {1, 1, 1, 1};
        std::vector<const uint8_t*> out(4 * sh.T);
        st.resolve_prefill(1, ex, 4, 0, out.data(), admit);
        for (int i = 0; i < 4; ++i) check_expert(sh, 1, ex[i], &out[(size_t)i * sh.T]);
        CHECK(st.host().resident() == 4);
        CHECK(st.free_slots() == 2);
        CHECK(st.layer_resident(1) == 4);
        CHECK(st.stats_prefill().t3_reads == 4);
        st.host().check_invariants();

        const auto dec_reads_before = st.stats_decode().t3_reads;
        const auto dec_hits_before = st.stats_decode().t2_hits;
        std::vector<const uint8_t*> dec(4 * sh.T);
        st.resolve_decode(1, ex, 4, dec.data());
        CHECK(st.stats_decode().t3_reads == dec_reads_before);
        CHECK(st.stats_decode().t2_hits == dec_hits_before + 4);
        for (int i = 0; i < 4; ++i) check_expert(sh, 1, ex[i], &dec[(size_t)i * sh.T]);
        std::remove(sh.path.c_str());
    }

    // Full tier 2: admission requests fall back to the bounce ring and never evict warm residents.
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 4, 4, heap_alloc, nullptr, 2, "buffered");
        const int warm[4] = {0, 1, 2, 3};
        std::vector<const uint8_t*> dec(4 * sh.T);
        st.resolve_decode(1, warm, 4, dec.data());
        CHECK(st.host().resident() == 4);
        CHECK(st.free_slots() == 0);
        std::map<int, int> before;
        for (int e : warm) before[e] = st.host().lookup(8 + e);

        const int ex[2] = {4, 5};
        const uint8_t admit[2] = {1, 1};
        std::vector<const uint8_t*> out(2 * sh.T);
        st.resolve_prefill(1, ex, 2, 1, out.data(), admit);
        for (int i = 0; i < 2; ++i) check_expert(sh, 1, ex[i], &out[(size_t)i * sh.T]);
        CHECK(st.host().resident() == 4);
        CHECK(st.free_slots() == 0);
        for (int e : warm) {
            CHECK(st.host().lookup(8 + e) == before[e]);
            CHECK(st.host().lookup(8 + e) >= 0);
        }
        CHECK(st.host().lookup(8 + 4) == -1);
        CHECK(st.host().lookup(8 + 5) == -1);
        st.host().check_invariants();
        std::remove(sh.path.c_str());
    }

    // A failed tier-3 warm-fill read discards every partial tier-2 admission.
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 4, 4, heap_alloc, nullptr, 2, "buffered");
        const auto& row = sh.cold[1][1];
        const uint64_t keep = row.base_off + 2ULL * row.per_expert;
        std::ofstream(sh.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(sh.bytes.data()), (std::streamsize)keep);
        const int ex[2] = {0, 7};
        const uint8_t admit[2] = {1, 1};
        std::vector<const uint8_t*> out(2 * sh.T);
        bool threw = false;
        try {
            st.resolve_prefill(1, ex, 2, 0, out.data(), admit);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(st.host().resident() == 0);
        CHECK(st.free_slots() == st.host_slots());
        st.host().check_invariants();
        std::remove(sh.path.c_str());
    }
    std::puts("prefill warm-fill: cold admissions hit later, full tiers use the ring without eviction, faults reset totally");
}


static void test_bad_alloc_partial_admission_rollback(const std::string& dir) {
    const size_t job_bytes = sizeof(MoePreadPool::Job);

    // A: the first warm admission fails inside add_jobs, before host_.assign mutates tier 2.
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 4, 4, heap_alloc, nullptr, 2, "buffered");
        const int e = 5;
        const int ex[1] = {e};
        const uint8_t admit[1] = {1};
        std::vector<const uint8_t*> out((size_t)sh.T);
        bool bad_alloc = false;
        {
            AllocFailScope fail(job_bytes);
            try {
                st.resolve_prefill(1, ex, 1, 0, out.data(), admit);
            } catch (const std::bad_alloc&) {
                bad_alloc = true;
            }
        }
        CHECK(bad_alloc);
        CHECK(st.host().resident() == 0);
        CHECK(st.host().lookup(8 + e) == -1);
        st.host().check_invariants();

        st.resolve_decode(1, ex, 1, out.data());
        CHECK(st.stats_decode().t2_hits == 0);
        CHECK(st.stats_decode().t3_reads == 1);
        check_expert(sh, 1, e, out.data());
        st.host().check_invariants();
        std::remove(sh.path.c_str());
    }

    // B: the second warm admission throws during the jobs-vector reallocation after expert 3 was assigned.
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 4, 4, heap_alloc, nullptr, 2, "buffered");
        const int ex[2] = {3, 4};
        const uint8_t admit[2] = {1, 1};
        std::vector<const uint8_t*> out((size_t)2 * sh.T);
        bool bad_alloc = false;
        {
            AllocFailScope fail(4 * job_bytes);
            try {
                st.resolve_prefill(1, ex, 2, 0, out.data(), admit);
            } catch (const std::bad_alloc&) {
                bad_alloc = true;
            }
        }
        CHECK(bad_alloc);
        size_t job_sizes[8], n_job_allocs = 0;
        for (size_t i = 0; i < std::min(g_alloc_log_count, sizeof(g_alloc_log) / sizeof(g_alloc_log[0])); ++i) {
            if (g_alloc_log[i] >= job_bytes && g_alloc_log[i] % job_bytes == 0 && n_job_allocs < 8)
                job_sizes[n_job_allocs++] = g_alloc_log[i];
        }
        CHECK(n_job_allocs == 3);
        CHECK(job_sizes[0] == job_bytes);
        CHECK(job_sizes[1] == 2 * job_bytes);
        CHECK(job_sizes[2] == 4 * job_bytes);   // expert 3's two jobs were appended before this throw
        CHECK(st.host().resident() == 0);
        CHECK(st.host().lookup(8 + 3) == -1);
        CHECK(st.host().lookup(8 + 4) == -1);
        st.host().check_invariants();

        st.resolve_decode(1, ex, 2, out.data());
        CHECK(st.stats_decode().t2_hits == 0);
        CHECK(st.stats_decode().t3_reads == 2);
        for (int i = 0; i < 2; ++i) check_expert(sh, 1, ex[i], &out[(size_t)i * sh.T]);
        st.host().check_invariants();
        std::remove(sh.path.c_str());
    }
    std::puts("bad_alloc warm-admission rollback: first and second admission faults reset tier 2 totally");
}


// Exact-EOF shard: row t starts after row t-1's expert array; the final byte of the final expert is the file's final byte.
static Shard make_eof_shard(const std::string& dir, int L, int E, const std::vector<size_t>& per_expert,
                            uint64_t first_off, const std::string& tag) {
    Shard s;
    s.L = L; s.E = E; s.T = (int)per_expert.size();
    s.path = dir + "/xe_tier_test_eof_" + tag + ".bin";
    s.cold.assign((size_t)L, {});
    uint64_t off = first_off;
    std::vector<std::vector<MoeColdRow>> one(1);
    for (int t = 0; t < s.T; ++t) {
        one[0].push_back({0, off, per_expert[(size_t)t]});
        off += (uint64_t)E * per_expert[(size_t)t];
    }
    for (int l = 0; l < L; ++l) s.cold[(size_t)l] = one[0];
    s.bytes.resize((size_t)off);
    std::mt19937_64 rng(19 + (uint64_t)first_off);
    for (auto& b : s.bytes) b = (uint8_t)rng();
    std::ofstream(s.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(s.bytes.data()), (std::streamsize)s.bytes.size());
    return s;
}

static bool throws_short_read(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& ex) { return std::string(ex.what()).find("short pread") != std::string::npos; }
    return false;
}

static void test_unaligned_direct_and_eof(const std::string& dir, bool direct_available) {
    const std::vector<size_t> flash_rows{10240, 12296, 2048, 4097, 4098, 8191, 137};
    const int L = 2, E = 5;
    std::vector<const char*> modes{"buffered"};
    if (direct_available) modes.insert(modes.end(), {"direct", "bounce"});
    for (const char* mode : modes) {
        Shard sh = make_shard(dir, L, E, flash_rows, 1234, true);   // already-unaligned Flash-Next-like row sizes
        MoeTierStore st(E, sh.cold, {sh.path}, 12, 4, heap_alloc, nullptr, 3, mode);
        std::vector<const uint8_t*> out((size_t)sh.T);
        for (int l = 0; l < L; ++l) {
            for (int e = 0; e < E; ++e) {
                const int ex[1] = {e};
                st.resolve_decode(l, ex, 1, out.data());
                check_expert(sh, l, e, out.data());
            }
        }
        std::remove(sh.path.c_str());
    }
    std::puts("unaligned rows: byte-exact in every available I/O mode");

    // EOF remainders that are not filesystem-block multiples. There are zero bytes after the last expert's last byte.
    const int rems[] = {1, 7, 511, 512, 513, 2048, 4095};
    const std::vector<size_t> rows{4097, 137, 8191};
    uint64_t span = 0;
    for (size_t p : rows) span += (uint64_t)E * p;
    for (int rem : rems) {
        uint64_t first = 0;
        for (uint64_t cand = 1; cand < 2 * kMoeIoAlign; ++cand) {
            if ((int)((cand + span) % kMoeIoAlign) == rem) { first = cand; break; }
        }
        CHECK(first != 0);
        const std::string tag = std::to_string(rem);
        Shard sh = make_eof_shard(dir, 1, E, rows, first, tag);
        CHECK((int)(sh.bytes.size() % kMoeIoAlign) == rem);
        for (const char* mode : modes) {
            MoeTierStore st(E, sh.cold, {sh.path}, 8, 4, heap_alloc, nullptr, 2, mode);
            const int ex[1] = {E - 1};
            std::vector<const uint8_t*> out((size_t)sh.T);
            st.resolve_decode(0, ex, 1, out.data());
            check_expert(sh, 0, E - 1, out.data());
        }
        // One byte short must fail closed in every mode, including the O_DIRECT EOF fallback.
        std::ofstream(sh.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(sh.bytes.data()), (std::streamsize)sh.bytes.size() - 1);
        for (const char* mode : modes) {
            MoeTierStore st(E, sh.cold, {sh.path}, 8, 4, heap_alloc, nullptr, 2, mode);
            const int ex[1] = {E - 1};
            std::vector<const uint8_t*> out((size_t)sh.T);
            CHECK(throws_short_read([&] { st.resolve_decode(0, ex, 1, out.data()); }));
        }
        std::remove(sh.path.c_str());
    }
    std::puts("exact unaligned EOF: byte-exact reads, one-byte truncation throws short pread");

    // Direct reusable-range helper: stream a large unaligned tensor in chunks, then exact EOF and fallback behavior.
    {
        const size_t total = 3 * 65536 + 12345;
        const uint64_t base = 1237;
        std::string path = dir + "/xe_tier_test_range.bin";
        std::vector<uint8_t> bytes((size_t)base + total);
        std::mt19937_64 rng(23);
        for (auto& b : bytes) b = (uint8_t)rng();
        std::ofstream(path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
        const int fb = ::open(path.c_str(), O_RDONLY);
        CHECK(fb >= 0);
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        uint8_t* buf = nullptr;
        const size_t chunk_cap = 32768 + 4097;
        CHECK(posix_memalign(reinterpret_cast<void**>(&buf), kMoeIoAlign, moe_row_region_bytes(chunk_cap)) == 0);
        bool direct_ok = true;
        size_t done = 0, cno = 0;
        while (done < total) {
            const size_t len = std::min(chunk_cap, total - done);
            size_t skew = 999999;
            moe_pread_range_exact(fd, fb, base + done, len, buf, moe_row_region_bytes(chunk_cap), skew, direct_ok);
            CHECK(skew == ((base + done) % kMoeIoAlign) || (!direct_ok && skew == 0));
            CHECK(std::memcmp(buf + skew, bytes.data() + base + done, len) == 0);
            done += len;
            ++cno;
        }
        CHECK(cno > 1);
        // Forced buffered fallback: bytes move to offset zero and direct_ok is respected.
        direct_ok = false;
        size_t skew = 77;
        moe_pread_range_exact(fd, fb, base + 17, 4097, buf, moe_row_region_bytes(chunk_cap), skew, direct_ok);
        CHECK(skew == 0);
        CHECK(std::memcmp(buf, bytes.data() + base + 17, 4097) == 0);
        // Truncated range throws.
        const size_t sz = bytes.size();
        std::ofstream(path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)sz - 1);
        direct_ok = true;
        CHECK(throws_short_read([&] { size_t sk = 0; moe_pread_range_exact(fd, fb, base + total - 4097, 4097, buf, moe_row_region_bytes(chunk_cap), sk, direct_ok); }));
        std::free(buf);
        if (fd >= 0) ::close(fd);
        ::close(fb);
        std::remove(path.c_str());
    }
    std::puts("moe_pread_range_exact: multi-chunk unaligned, exact EOF, truncation and fallback pass");
}

static void check_plan_bytes(const Shard& sh, int layer, const std::vector<int>& experts,
                             const std::vector<const uint8_t*>& out, const std::vector<int>& idxs) {
    for (int i : idxs) check_expert(sh, layer, experts[(size_t)i], &out[(size_t)i * sh.T]);
}

static void test_io_plan_pipelining_and_rollback(const std::string& dir, bool direct_available) {
    // Decode plans: hits are valid before I/O starts, and expert-by-expert slices produce exact bytes.
    {
        Shard sh = make_shard(dir, 2, 8, {4097, 8191}, 999, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 10, 4, heap_alloc, nullptr, 2, "buffered");
        const int warm[2] = {0, 1};
        std::vector<const uint8_t*> tmp(2 * sh.T);
        st.resolve_decode(1, warm, 2, tmp.data());
        const auto h0 = st.stats_decode().t2_hits;
        const auto r0 = st.stats_decode().t3_reads;

        const int ex[4] = {0, 2, 1, 3};   // hit, miss, hit, miss
        std::vector<int> experts(ex, ex + 4);
        std::vector<const uint8_t*> out(4 * sh.T);
        MoeIoPlan io;
        st.prepare_decode(1, experts.data(), 4, out.data(), io);
        CHECK(io.ready[0] == 1 && io.ready[1] == 0 && io.ready[2] == 1 && io.ready[3] == 0);
        CHECK(io.n_t3 == 2 && !io.uses_ring && io.host_mutated);
        check_plan_bytes(sh, 1, experts, out, {0, 2});   // hits valid before any start_decode_io
        CHECK(st.start_decode_io(io, 1, 2));
        st.finish_io();
        CHECK(st.start_decode_io(io, 3, 4));
        check_plan_bytes(sh, 1, experts, out, {1});
        st.finish_io();
        check_plan_bytes(sh, 1, experts, out, {0, 1, 2, 3});
        CHECK(st.stats_decode().t2_hits == h0 + 2);
        CHECK(st.stats_decode().t3_reads == r0 + 2);

        std::vector<const uint8_t*> hitout(2 * sh.T);
        MoeIoPlan hits;
        st.prepare_decode(1, warm, 2, hitout.data(), hits);
        CHECK(hits.n_t3 == 0);
        CHECK(!st.start_decode_io(hits, 0, 2));
        st.finish_io();
        check_plan_bytes(sh, 1, std::vector<int>(warm, warm + 2), hitout, {0, 1});

        const int cold[3] = {4, 5, 6};
        std::vector<const uint8_t*> missout(3 * sh.T);
        MoeIoPlan misses;
        st.prepare_decode(1, cold, 3, missout.data(), misses);
        CHECK(misses.n_t3 == 3);
        st.run_decode_io(misses, 0, 3);
        check_plan_bytes(sh, 1, std::vector<int>(cold, cold + 3), missout, {0, 1, 2});
        st.host().check_invariants();
        std::remove(sh.path.c_str());
    }
    std::puts("io-plan decode: hit/miss slicing, all-hit fast path, all-miss path and stats pass");

    // Prefill cold warming: admissions never touch the ring, later decode is entirely tier-2 resident.
    {
        Shard sh = make_shard(dir, 2, 8, {4097, 8191}, 999, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 6, 4, heap_alloc, nullptr, 2, "buffered");
        const int ex[4] = {0, 1, 2, 3};
        const uint8_t admit[4] = {1, 1, 1, 1};
        std::vector<const uint8_t*> out(4 * sh.T);
        MoeIoPlan io;
        st.prepare_prefill(1, ex, 4, 0, out.data(), io, admit);
        CHECK(!io.uses_ring);
        CHECK(io.n_admitted == io.n_t3 && io.n_t3 == 4);
        st.run_prefill_io(io, 0, 4);
        check_plan_bytes(sh, 1, std::vector<int>(ex, ex + 4), out, {0, 1, 2, 3});
        CHECK(st.stats_prefill().t2_admits == 4);
        MoeIoPlan dec;
        std::vector<const uint8_t*> dout(4 * sh.T);
        st.prepare_decode(1, ex, 4, dout.data(), dec);
        CHECK(dec.n_t3 == 0);
        CHECK(!st.start_decode_io(dec, 0, 4));
        check_plan_bytes(sh, 1, std::vector<int>(ex, ex + 4), dout, {0, 1, 2, 3});
        std::remove(sh.path.c_str());
    }

    // Partial warming spills the rest into the ring. Slices spanning interleaved hits/misses stay byte-exact.
    {
        Shard sh = make_shard(dir, 2, 8, {4097, 8191}, 999, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 4, 4, heap_alloc, nullptr, 2, "buffered");
        const int warm[2] = {0, 1};
        std::vector<const uint8_t*> tmp(2 * sh.T);
        st.resolve_decode(1, warm, 2, tmp.data());
        std::map<int, int> warm_slots;
        for (int e : warm) warm_slots[e] = st.host().lookup(8 + e);
        const int ex[5] = {2, 0, 3, 4, 5};       // admit, hit, admit, ring, ring
        const uint8_t admit[5] = {1, 0, 1, 1, 1};
        std::vector<int> experts(ex, ex + 5);
        std::vector<const uint8_t*> out(5 * sh.T);
        MoeIoPlan io;
        st.prepare_prefill(1, experts.data(), 5, 1, out.data(), io, admit);
        CHECK(io.ready[0] == 0 && io.ready[1] == 1 && io.ready[2] == 0 && io.ready[3] == 0 && io.ready[4] == 0);
        CHECK(io.uses_ring);
        CHECK(io.n_admitted == 2 && io.n_t3 == 4);
        check_plan_bytes(sh, 1, experts, out, {1});
        CHECK(st.start_prefill_io(io, 0, 3));   // two admissions with an interleaved hit
        st.finish_io();
        CHECK(st.start_prefill_io(io, 3, 5));   // ring half
        st.finish_io();
        check_plan_bytes(sh, 1, experts, out, {0, 1, 2, 3, 4});
        for (int e : warm) CHECK(st.host().lookup(8 + e) == warm_slots[e]);
        CHECK(st.host().lookup(8 + 4) == -1 && st.host().lookup(8 + 5) == -1);
        st.host().check_invariants();
        std::remove(sh.path.c_str());
    }

    // Unaligned O_DIRECT warm admission becomes a decode tier-2 hit.
    if (direct_available) {
        Shard sh = make_shard(dir, 1, 6, {10240, 4097}, 1234, true);
        MoeTierStore st(6, sh.cold, {sh.path}, 3, 2, heap_alloc, nullptr, 2, "direct");
        const int ex[1] = {4};
        const uint8_t admit[1] = {1};
        std::vector<const uint8_t*> out((size_t)sh.T);
        MoeIoPlan io;
        st.prepare_prefill(0, ex, 1, 0, out.data(), io, admit);
        st.run_prefill_io(io, 0, 1);
        check_expert(sh, 0, 4, out.data());
        MoeIoPlan dec;
        st.prepare_decode(0, ex, 1, out.data(), dec);
        CHECK(dec.n_t3 == 0 && dec.ready[0] == 1);
        check_expert(sh, 0, 4, out.data());
        std::remove(sh.path.c_str());
    }
    std::puts("io-plan prefill: cold warming, partial ring spill, sliced interleaved I/O and admissions pass");

    // Async pool contract: drain is safe in flight, a second start is fail-closed, and truncated finish_io recovers via reset().
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        MoeTierStore st(8, sh.cold, {sh.path}, 8, 4, heap_alloc, nullptr, 2, "buffered");
        const int ex[2] = {0, 1};
        std::vector<const uint8_t*> out(2 * sh.T);
        MoeIoPlan io;
        st.prepare_decode(1, ex, 2, out.data(), io);
        CHECK(st.start_decode_io(io, 0, 2));
        CHECK(throws([&] { st.start_decode_io(io, 0, 2); }));
        st.drain_io_noexcept();
        st.reset();

        const auto& row = sh.cold[1][1];
        const uint64_t keep = row.base_off + 1ULL * row.per_expert;
        std::ofstream(sh.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(sh.bytes.data()), (std::streamsize)keep);
        MoeIoPlan bad;
        st.prepare_decode(1, ex, 2, out.data(), bad);
        CHECK(st.start_decode_io(io, 0, 0) == false);   // empty slices are no-ops even while a valid plan exists
        if (st.start_decode_io(bad, 0, 2)) {
            CHECK(throws([&] { st.finish_io(); }));
        }
        st.reset();
        std::ofstream(sh.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(sh.bytes.data()), (std::streamsize)sh.bytes.size());
        const int valid[1] = {1};
        std::vector<const uint8_t*> good((size_t)sh.T);
        st.resolve_decode(1, valid, 1, good.data());
        check_expert(sh, 1, valid[0], good.data());

        MoeIoPlan pb;
        const uint8_t admit[1] = {1};
        st.prepare_prefill(1, valid, 1, 0, good.data(), pb, admit);
        // A hit now has no tier-3 job; force a miss for the failure path by resetting first.
        st.reset();
        std::ofstream(sh.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(sh.bytes.data()), (std::streamsize)keep);
        st.prepare_prefill(1, valid, 1, 0, good.data(), pb, admit);
        if (st.start_prefill_io(pb, 0, 1)) CHECK(throws([&] { st.finish_io(); }));
        st.reset();
        std::ofstream(sh.path, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(sh.bytes.data()), (std::streamsize)sh.bytes.size());
        st.resolve_decode(1, valid, 1, good.data());
        check_expert(sh, 1, valid[0], good.data());
        st.host().check_invariants();
        std::remove(sh.path.c_str());
    }
    std::puts("io-plan rollback: drain in flight, active-start rejection, truncated finish and reset recovery pass");
}

static void test_imported_host_lifecycle(const std::string& dir) {
    // Case 1: every tier-2 chunk and the ring import successfully; destruction releases exactly those allocations.
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        ImportedAllocMock mock;
        MoeTierStore::AllocHost ai = [&mock](size_t n) { return mock.alloc(n); };
        MoeTierStore::FreeHost fi = [&mock](uint8_t* p, size_t n) { mock.release(p, n); };
        const bool direct = o_direct_ok(sh.path);
        {
            MoeTierStore st(8, sh.cold, {sh.path}, 4, 4, heap_alloc,
                            sh.bytes.data() + sh.cold[0][0].base_off, 2, nullptr, ai, fi);
            CHECK(st.using_imported_host());
            CHECK(mock.alloc_count == 2);   // one host-slot chunk plus the bounce ring
            CHECK(st.mode() == (direct ? MoeIoMode::Direct : MoeIoMode::Buffered));
            if (direct) CHECK(st.mode_note().find("zero-bounce") != std::string::npos);
            const int ex[1] = {6};
            std::vector<const uint8_t*> out((size_t)sh.T);
            st.resolve_decode(1, ex, 1, out.data());
            check_expert(sh, 1, ex[0], out.data());
        }
        CHECK(mock.freed_count == mock.alloc_count);
        CHECK(mock.live.empty());
        CHECK(!mock.bad_release);
        std::remove(sh.path.c_str());
    }

    // Case 2: the second imported allocation fails; the first is released before the stock allocator fallback.
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        ImportedAllocMock mock;
        mock.fail_call = 2;
        MoeTierStore::AllocHost ai = [&mock](size_t n) { return mock.alloc(n); };
        MoeTierStore::FreeHost fi = [&mock](uint8_t* p, size_t n) { mock.release(p, n); };
        {
            MoeTierStore st(8, sh.cold, {sh.path}, 300, 4, heap_alloc,
                            sh.bytes.data() + sh.cold[0][0].base_off, 2, nullptr, ai, fi);
            CHECK(mock.calls == 2);
            CHECK(mock.alloc_count == 1);
            CHECK(mock.freed_count == 1);
            CHECK(mock.live.empty());
            CHECK(!st.using_imported_host());
            const int ex[1] = {2};
            std::vector<const uint8_t*> out((size_t)sh.T);
            st.resolve_decode(1, ex, 1, out.data());
            check_expert(sh, 1, ex[0], out.data());
        }
        CHECK(mock.freed_count == mock.alloc_count);
        CHECK(!mock.bad_release);
        std::remove(sh.path.c_str());
    }

    // Case 3: import is immediately unavailable; the stock allocation path still reads exact bytes.
    {
        Shard sh = make_shard(dir, 2, 8, {4096, 8192}, 777, true);
        ImportedAllocMock mock;
        mock.fail_call = 1;
        MoeTierStore::AllocHost ai = [&mock](size_t n) { return mock.alloc(n); };
        MoeTierStore::FreeHost fi = [&mock](uint8_t* p, size_t n) { mock.release(p, n); };
        MoeTierStore st(8, sh.cold, {sh.path}, 4, 4, heap_alloc,
                        sh.bytes.data() + sh.cold[0][0].base_off, 2, nullptr, ai, fi);
        CHECK(mock.calls == 1);
        CHECK(mock.alloc_count == 0);
        CHECK(mock.freed_count == 0);
        CHECK(!st.using_imported_host());
        const int ex[1] = {7};
        std::vector<const uint8_t*> out((size_t)sh.T);
        st.resolve_decode(1, ex, 1, out.data());
        check_expert(sh, 1, ex[0], out.data());
        CHECK(!mock.bad_release);
        std::remove(sh.path.c_str());
    }
    std::puts("imported host lifecycle: success, partial-failure fallback, and unavailable fallback all pass");
}

// Issue #40: --moe-host-gb 12 against a 13.55 GiB routed set with enough RAM for the full mirror.
static void test_mirror_hint() {
    constexpr uint64_t GiB = 1ULL << 30;
    const uint64_t routed = (uint64_t)(13.55 * (double)GiB);
    const std::string h = moe_mirror_hint(routed, 1.0, 12.0, 24 * GiB);
    CHECK(h.find("--moe-host-gb 13.6 ") != std::string::npos);
    CHECK((uint64_t)(13.6 * (double)GiB) >= routed);                            // the printed value reaches the mirror
    CHECK(moe_mirror_hint(routed, 1.0, 12.0, routed + 4 * GiB - 1).empty());    // mirror + headroom does not fit
    CHECK(!moe_mirror_hint(routed, 1.0, 12.0, routed + 4 * GiB).empty());
    CHECK(moe_mirror_hint(routed, 1.0, -1.0, 24 * GiB).empty());                // auto
    // --pp: a stage holding half the routed bytes still names the command-line total.
    CHECK(moe_mirror_hint(routed / 2, 0.5, 6.0, 24 * GiB).find("--moe-host-gb 13.6 ") != std::string::npos);
    CHECK(moe_mirror_hint(routed / 2, 0.5, 6.0, routed / 2 + 4 * GiB).empty());
    // An exact multiple of 0.1 GiB is not rounded up a step.
    CHECK(moe_mirror_hint(13 * GiB + GiB / 2, 1.0, 12.0, 24 * GiB).find("--moe-host-gb 13.5 ") != std::string::npos);
}

int main() {
    const char* d = std::getenv("XE_TIER_TEST_DIR");
    const std::string dir = d && *d ? d : ".";
    test_host_tier();
    test_mirror_hint();
    Shard probe = make_shard(dir, 1, 4, {4096}, 0, true);
    const bool direct = o_direct_ok(probe.path);
    std::remove(probe.path.c_str());
    std::printf("tier-3 reads over %s (O_DIRECT %s)\n", dir.c_str(), direct ? "available" : "NOT available: direct and bounce modes skipped");
    test_row_region_alignment_math();
    test_mode(dir, "buffered", true);
    test_mode(dir, "buffered", false);
    if (direct) { test_mode(dir, "direct", true); test_mode(dir, "direct", false); test_mode(dir, "bounce", true); test_mode(dir, "bounce", false); }
    test_probe_and_failures(dir);
    test_unaligned_direct_and_eof(dir, direct);
    test_io_plan_pipelining_and_rollback(dir, direct);
    test_fault_injection_rollback(dir);
    test_prefill_warm_fill(dir);
    test_bad_alloc_partial_admission_rollback(dir);
    test_imported_host_lifecycle(dir);
    std::puts("MOE-TIERS-PASS");
    return 0;
}
