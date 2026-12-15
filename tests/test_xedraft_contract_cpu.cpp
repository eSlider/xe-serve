// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU checks for the engine-side XeDraft contract (src/xedraft_contract.hpp) and the expert-union pricing of
// Qwen4AdaptiveK (XE_ADAPTIVE_K_U, src/qwen4_adaptive_k.hpp). No GPU.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_xedraft_contract_cpu.cpp -o /tmp/t && /tmp/t
//
// 1. xedraft_config: the declared form parses; every missing, unknown, mistyped or out-of-range key throws.
// 2. build_xedraft_slots: anchor, grammar-forced known prefix, positional suffix hints (clamped hint_len), masks.
// 3. In-place compact head: TP shards serve every compact index exactly once at its mapped row; 0 extra weight
//    bytes; copied-head bytes are exact; bad maps and shards throw.
// 4. GDN draft trees: chains, tail leaves, leaf siblings and root restarts pass; mid-chain continuing forks, leaves
//    that would read a stale state, and inconsistent depth / mask throw. Paths feed replay_commit_rows unchanged.
// 5. XE_ADAPTIVE_K_U: strict parse; off is the M-only policy; on raises K at code locality, lowers it above
//    random-routing union; the cost curve learns the rho = 1 curve from locality-shifted samples.
#include "qwen4_adaptive_k.hpp"
#include "replay_ssm_commit.hpp"
#include "xedraft_contract.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
template <class F>
static bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static const char* kValidCfg = R"({"xedraft_config": {"format_version": 1, "block_size": 16, "injection_rank": 256,
    "compact_vocab_size": 32768, "hint_max_len": 8, "in_place_lm_head": true, "target_layer_ids": [1, 20, 38]}})";

static XeDraftConfig valid_cfg() { return *parse_xedraft_config(JsonParser::parse(kValidCfg), "test"); }

// ---------------------------------------------------------------- 1. config
static void test_config() {
    const XeDraftConfig c = valid_cfg();
    check(c.format_version == 1 && c.block_size == 16 && c.injection_rank == 256 && c.compact_vocab_size == 32768 &&
              c.hint_max_len == 8 && c.in_place_lm_head && c.target_layer_ids == std::vector<int>{1, 20, 38},
          "config: the declared form parses to its values");
    check(!parse_xedraft_config(JsonParser::parse(R"({"block_size": 8})"), "test").has_value(),
          "config: no xedraft_config section is not an XeDraft drafter");

    // Each case edits one key of the valid object (or removes / adds one).
    struct Bad { const char* what; std::string key; const char* value; };
    const Bad bad[] = {
        {"format_version 2", "format_version", "2"},
        {"format_version string", "format_version", "\"1\""},
        {"block_size 1", "block_size", "1"},
        {"block_size 17", "block_size", "17"},
        {"block_size fractional", "block_size", "8.5"},
        {"injection_rank 0", "injection_rank", "0"},
        {"injection_rank 24 (not a multiple of 16)", "injection_rank", "24"},
        {"injection_rank 528", "injection_rank", "528"},
        {"compact_vocab_size 0", "compact_vocab_size", "0"},
        {"compact_vocab_size negative", "compact_vocab_size", "-5"},
        {"hint_max_len 0", "hint_max_len", "0"},
        {"hint_max_len 17", "hint_max_len", "17"},
        {"in_place_lm_head 1 (not a bool)", "in_place_lm_head", "1"},
        {"target_layer_ids empty", "target_layer_ids", "[]"},
        {"target_layer_ids not an array", "target_layer_ids", "3"},
        {"target_layer_ids negative", "target_layer_ids", "[-1, 4]"},
        {"target_layer_ids duplicate", "target_layer_ids", "[4, 4]"},
        {"target_layer_ids decreasing", "target_layer_ids", "[9, 4]"},
        {"target_layer_ids fractional", "target_layer_ids", "[1.5]"},
        {"unknown key", "selector_rank", "256"},
        {"missing key", "hint_max_len", nullptr},
    };
    for (const Bad& b : bad) {
        JsonVal root = JsonParser::parse(kValidCfg);
        JsonVal& xc = root.obj.at("xedraft_config");
        if (b.value) xc.obj[b.key] = JsonParser::parse(b.value);
        else xc.obj.erase(b.key);
        check(throws([&] { (void)parse_xedraft_config(root, "test"); }), std::string("config rejects: ") + b.what);
    }
    check(throws([] { (void)parse_xedraft_config(JsonParser::parse(R"({"xedraft_config": [1]})"), "t"); }),
          "config rejects: section not an object");

    // Full 15-key schema emitted by tools/xedraft/export_xedraft_xe2.py must parse cleanly.
    const char* kFullExportCfg = R"({"xedraft_config": {
        "format_version": 1, "block_size": 16, "injection_rank": 256, "injection_transfer": "low_rank",
        "compact_vocab_size": 32768, "target_vocab_size": 248320, "num_target_layers": 40,
        "target_layer_ids": [19, 27, 35], "hint_max_len": 8, "in_place_lm_head": true,
        "other_bucket": true, "context_window": 8192, "confidence_temperature": "per_depth",
        "vocab_map_file": "dflash_vocab_map.i32",
        "vocab_map_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}})";
    const XeDraftConfig full = *parse_xedraft_config(JsonParser::parse(kFullExportCfg), "export");
    check(full.target_vocab_size == 248320 && full.num_target_layers == 40 && full.context_window == 8192 &&
              full.vocab_map_file == "dflash_vocab_map.i32" && full.vocab_map_sha256.size() == 64,
          "config: full 15-key export_xedraft_xe2.py schema parses cleanly");

    // format_version = 2 schema (GConv + elementwise_gate, no injection_rank).
    const char* kValidV2Cfg = R"({"xedraft_config": {
        "format_version": 2, "block_size": 16, "conv_group_size": 16, "injection_transfer": "elementwise_gate",
        "compact_vocab_size": 32768, "target_vocab_size": 248320, "num_target_layers": 40,
        "target_layer_ids": [19, 23, 27, 31, 35], "hint_max_len": 8, "in_place_lm_head": true,
        "other_bucket": true, "context_window": 2048, "confidence_temperature": "per_depth",
        "vocab_map_file": "dflash_vocab_map.i32",
        "vocab_map_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}})";
    const XeDraftConfig v2 = *parse_xedraft_config(JsonParser::parse(kValidV2Cfg), "v2");
    check(v2.format_version == 2 && v2.conv_group_size == 16 && v2.injection_rank == 0 &&
              v2.injection_transfer == "elementwise_gate" && v2.context_window == 2048 &&
              v2.target_layer_ids == std::vector<int>{19, 23, 27, 31, 35},
          "config v2: format_version=2 schema parses cleanly without injection_rank");
    {
        JsonVal j = JsonParser::parse(kValidV2Cfg);
        j.obj.at("xedraft_config").obj["format_version"] = JsonParser::parse("3");
        check(throws([&] { (void)parse_xedraft_config(j, "v2"); }), "config rejects: format_version 3");
    }
}

// ---------------------------------------------------------------- 2. slots
static void test_slots() {
    XeDraftConfig c = valid_cfg();
    c.block_size = 8;
    c.hint_max_len = 4;
    const int32_t forced[] = {11, 12};
    const int32_t hint[] = {21, 22, 23};
    const XeDraftSlots s = build_xedraft_slots(c, 1000, 7, forced, hint, 6);
    bool ok = s.n == 8 && s.known == 3 && s.hinted == 3;
    ok = ok && s.slot[0].known_tok == 7 && s.slot[1].known_tok == 11 && s.slot[2].known_tok == 12;
    for (int i = 0; i < 3; ++i) ok = ok && s.slot[(size_t)i].hint_tok == -1 && s.slot[(size_t)i].hint_len == 0;
    for (int i = 3; i < 6; ++i) {
        ok = ok && s.slot[(size_t)i].known_tok == -1 && s.slot[(size_t)i].hint_tok == hint[i - 3] &&
             s.slot[(size_t)i].hint_len == 3; // match length 6 clamped to hint_max_len - 1 = 3 ([0..3] buckets)
    }
    for (int i = 6; i < 8; ++i) ok = ok && s.slot[(size_t)i].known_tok == -1 && s.slot[(size_t)i].hint_tok == -1;
    check(ok, "slots: anchor, 2 forced known, 3 hints (hint_len clamped 6 -> 3), 2 masks");

    const XeDraftSlots plain = build_xedraft_slots(c, 1000, 7, {}, {}, 0);
    bool masks = plain.known == 1 && plain.hinted == 0;
    for (int i = 1; i < 8; ++i) masks = masks && plain.slot[(size_t)i].known_tok == -1 && plain.slot[(size_t)i].hint_tok == -1;
    check(masks, "slots: no grammar, no hints -> anchor + 7 mask slots");

    std::vector<int32_t> long_forced(20, 5);
    const XeDraftSlots full = build_xedraft_slots(c, 1000, 7, long_forced, hint, 3);
    check(full.known == 8 && full.hinted == 0, "slots: a forced run longer than the block fills it and drops hints");

    const int32_t many_hints[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const XeDraftSlots h = build_xedraft_slots(c, 1000, 7, forced, many_hints, 2);
    check(h.known == 3 && h.hinted == 5 && h.slot[7].hint_tok == 5 && h.slot[7].hint_len == 2,
          "slots: hints stop at the block end; short match keeps its length");

    check(throws([&] { (void)build_xedraft_slots(c, 1000, -1, {}, {}, 0); }), "slots reject: negative anchor");
    check(throws([&] { (void)build_xedraft_slots(c, 1000, 1000, {}, {}, 0); }), "slots reject: anchor >= vocab");
    const int32_t bad_forced[] = {3, 1000};
    check(throws([&] { (void)build_xedraft_slots(c, 1000, 7, bad_forced, {}, 0); }), "slots reject: forced token >= vocab");
    const int32_t bad_hint[] = {-3};
    check(throws([&] { (void)build_xedraft_slots(c, 1000, 7, {}, bad_hint, 2); }), "slots reject: negative hint token");
    check(throws([&] { (void)build_xedraft_slots(c, 1000, 7, {}, hint, -1); }), "slots reject: negative match length");
    XeDraftConfig bad_bs = c;
    bad_bs.block_size = 17;
    check(throws([&] { (void)build_xedraft_slots(bad_bs, 1000, 7, {}, {}, 0); }), "slots reject: block_size 17");
}

// ---------------------------------------------------------------- 3. in-place head
static void test_head() {
    // Qwen4 geometry: vocab 248320, hidden 2048, INT8 head with one FP32 scale per row, compact 32768.
    const int vocab = 248320, hidden = 2048, compact = 32768;
    const XeDraftConfig c = valid_cfg();
    std::vector<int32_t> ids((size_t)vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(7);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<int32_t> map(ids.begin(), ids.begin() + compact);

    const InPlaceHeadGatherPlan whole = plan_in_place_head(c, map, vocab, 0, vocab, hidden, 1, 4);
    check(whole.owned.size() == (size_t)compact && whole.remap_exact(map), "head: TP=1 serves all 32768 indices exactly");
    check(whole.row_bytes == 2052 && whole.copied_head_bytes == 67239936ull && InPlaceHeadGatherPlan::extra_weight_bytes == 0,
          "head: a copy would cost 32768 x 2052 = 67,239,936 B; in place adds 0 B");

    for (int tp : {2, 4}) {
        std::vector<int> served((size_t)compact, 0);
        uint64_t copied = 0;
        bool exact = true;
        for (int r = 0; r < tp; ++r) {
            const int lo = (int)((int64_t)vocab * r / tp), hi = (int)((int64_t)vocab * (r + 1) / tp);
            const InPlaceHeadGatherPlan p = plan_in_place_head(c, map, vocab, lo, hi, hidden, 1, 4);
            exact = exact && p.remap_exact(map);
            for (int32_t ci : p.owned) {
                ++served[(size_t)ci];
                exact = exact && map[(size_t)ci] >= lo && map[(size_t)ci] < hi && lo + p.local_row[(size_t)ci] == map[(size_t)ci];
            }
            copied += p.copied_head_bytes;
        }
        const bool once = std::all_of(served.begin(), served.end(), [](int n) { return n == 1; });
        check(exact && once && copied == whole.copied_head_bytes,
              "head: TP=" + std::to_string(tp) + " shards serve each index once at its row; per-rank copy bytes sum to TP=1");
    }

    InPlaceHeadGatherPlan tampered = whole;
    tampered.local_row[5] += 1;
    check(!tampered.remap_exact(map), "head: remap_exact catches a shifted row");

    std::vector<int32_t> dup = map;
    dup[9] = dup[3];
    check(throws([&] { (void)plan_in_place_head(c, dup, vocab, 0, vocab, hidden, 1, 4); }), "head rejects: duplicate target id");
    std::vector<int32_t> oob = map;
    oob[0] = vocab;
    check(throws([&] { (void)plan_in_place_head(c, oob, vocab, 0, vocab, hidden, 1, 4); }), "head rejects: id >= vocab");
    oob[0] = -1;
    check(throws([&] { (void)plan_in_place_head(c, oob, vocab, 0, vocab, hidden, 1, 4); }), "head rejects: negative id");
    std::vector<int32_t> short_map(map.begin(), map.end() - 1);
    check(throws([&] { (void)plan_in_place_head(c, short_map, vocab, 0, vocab, hidden, 1, 4); }),
          "head rejects: map size != compact_vocab_size");
    check(throws([&] { (void)plan_in_place_head(c, map, vocab, 100, 100, hidden, 1, 4); }), "head rejects: empty shard");
    check(throws([&] { (void)plan_in_place_head(c, map, vocab, 0, vocab + 1, hidden, 1, 4); }), "head rejects: shard past vocab");
    check(throws([&] { (void)plan_in_place_head(c, map, vocab, -1, 10, hidden, 1, 4); }), "head rejects: negative shard start");
    XeDraftConfig copy_head = c;
    copy_head.in_place_lm_head = false;
    check(throws([&] { (void)plan_in_place_head(copy_head, map, vocab, 0, vocab, hidden, 1, 4); }),
          "head rejects: config without in_place_lm_head");
}

// ---------------------------------------------------------------- 4. GDN draft trees
static DraftTree make_tree(const std::vector<int>& parent) {
    DraftTree t;
    t.num_draft = (int)parent.size() - 1;
    for (size_t i = 0; i < parent.size(); ++i) {
        t.parent[i] = parent[i];
        t.tokens[i] = (int)i + 100;
        t.depth[i] = parent[i] < 0 ? 0 : t.depth[(size_t)parent[i]] + 1;
        t.mask[i] = (uint16_t)((parent[i] < 0 ? 0u : t.mask[(size_t)parent[i]]) | (1u << i));
    }
    return t;
}
static bool tree_ok(const std::vector<int>& parent) {
    return !throws([&] { validate_gdn_draft_tree(make_tree(parent)); });
}

static void test_trees() {
    check(tree_ok({-1}), "tree: root only");
    check(tree_ok({-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}), "tree: 15-draft chain");
    check(tree_ok({-1, 0, 1, 2, 3, 3, 3}), "tree: chain 1-2-3 with tail leaves 4, 5, 6 under 3");
    check(tree_ok({-1, 0, 1, 2, 2}), "tree: leaf sibling 4 of tail leaf 3 (both under 2)");
    check(tree_ok({-1, 0, 1, 2, 0, 4, 5, 0, 7}), "tree: forest of three chains restarted from the root");
    check(tree_ok({-1, 0, 1, 1, 0, 4}), "tree: chain with a tail leaf, then a root restart chain");

    check(!tree_ok({-1, 0, 1, 1, 3}), "tree rejects: fork at 1 whose second branch (3) continues to 4");
    check(!tree_ok({-1, 0, 1, 2, 1}), "tree rejects: leaf 4 under 1 after 2 carried (S holds node 2, not 1)");
    check(!tree_ok({-1, 0, 1, 2, 3, 2}), "tree rejects: leaf 5 under 2 after 3 carried (stale state)");
    check(!tree_ok({0, 0}), "tree rejects: root parent != -1");
    check(!tree_ok({-1, 1}), "tree rejects: self parent");
    check(!tree_ok({-1, 2, 0}), "tree rejects: forward parent");
    DraftTree bad_depth = make_tree({-1, 0, 1});
    bad_depth.depth[2] = 1;
    check(throws([&] { validate_gdn_draft_tree(bad_depth); }), "tree rejects: depth disagrees with parent");
    DraftTree bad_mask = make_tree({-1, 0, 1});
    bad_mask.mask[2] = 0x5;
    check(throws([&] { validate_gdn_draft_tree(bad_mask); }), "tree rejects: ancestor mask skips node 1");
    DraftTree bad_tok = make_tree({-1, 0});
    bad_tok.tokens[1] = -2;
    check(throws([&] { validate_gdn_draft_tree(bad_tok); }), "tree rejects: negative draft token");
    DraftTree too_big = make_tree({-1, 0});
    too_big.num_draft = 16;
    check(throws([&] { validate_gdn_draft_tree(too_big); }), "tree rejects: num_draft 16");

    // Paths: root-first, position order (depth + 1 rows), and the accepted path is a valid ReplaySSM commit.
    const DraftTree t = make_tree({-1, 0, 1, 2, 3, 3, 0, 6});
    const GdnTreePath p5 = gdn_tree_path(t, 5);
    check(p5.n == 5 && p5.rows[0] == 0 && p5.rows[1] == 1 && p5.rows[2] == 2 && p5.rows[3] == 3 && p5.rows[4] == 5,
          "path: node 5 -> rows {0, 1, 2, 3, 5}");
    const GdnTreePath p7 = gdn_tree_path(t, 7);
    check(p7.n == 3 && p7.rows[0] == 0 && p7.rows[1] == 6 && p7.rows[2] == 7, "path: restart branch node 7 -> rows {0, 6, 7}");
    bool replay_ok = true;
    for (int node = 0; node <= t.num_draft; ++node) {
        const GdnTreePath p = gdn_tree_path(t, node);
        bool ordered = true;
        for (int j = 1; j < p.n; ++j) ordered = ordered && p.rows[(size_t)j] > p.rows[(size_t)j - 1] && t.depth[(size_t)p.rows[(size_t)j]] == j;
        const std::vector<int> order = replay_commit_rows(p.n, p.rows.data(), p.n, t.num_draft + 1, t.parent.data());
        replay_ok = replay_ok && ordered && order == std::vector<int>(p.rows.begin(), p.rows.begin() + p.n);
    }
    check(replay_ok, "path: every node's path is position-ordered and replay_commit_rows accepts it unchanged");
    check(throws([&] { (void)gdn_tree_path(t, 8); }), "path rejects: node outside the tree");
}

// ---------------------------------------------------------------- 5. XE_ADAPTIVE_K_U
static bool parse_env(const char* v, bool& out) {
    if (v) setenv("XE_ADAPTIVE_K_U", v, 1);
    else unsetenv("XE_ADAPTIVE_K_U");
    try {
        out = adaptive_k_u_enabled();
        return true;
    } catch (const std::runtime_error&) {
        return false;
    }
}

static int u_of(double rho, int m) { return (int)std::lround(rho * expected_unique_experts(m)); }

// k the policy settles on after warm-up for a constant per-depth confidence, with `rho_steps` locality samples.
static int settled_k(int tp, float conf, bool on, double rho, std::vector<int>* trace = nullptr) {
    Qwen4VerifyCost cost(tp);
    Qwen4AdaptiveK pol;
    if (on) pol.enable_expert_union(256, 8);
    for (int i = 0; i < 6; ++i) pol.observe_experts(8, u_of(rho, 8));
    float c[Qwen4AdaptiveK::kMaxK];
    std::fill(std::begin(c), std::end(c), conf);
    int k = 0;
    for (int t = 0; t < 10; ++t) {
        k = pol.choose(c, 15, cost);
        if (trace) trace->push_back(k);
    }
    return k;
}

static void test_adaptive_u() {
    bool v = false;
    check(parse_env(nullptr, v) && !v, "XE_ADAPTIVE_K_U unset -> off");
    check(parse_env("", v) && !v, "XE_ADAPTIVE_K_U empty -> off");
    check(parse_env("0", v) && !v, "XE_ADAPTIVE_K_U=0 -> off");
    check(parse_env("1", v) && v, "XE_ADAPTIVE_K_U=1 -> on");
    for (const char* bad : {"true", "on", "2", " 1", "1 ", "yes"}) {
        check(!parse_env(bad, v), std::string("XE_ADAPTIVE_K_U='") + bad + "' throws");
    }
    unsetenv("XE_ADAPTIVE_K_U");

    check(std::fabs(expected_unique_experts(1) - 8.0) < 1e-12 && std::fabs(expected_unique_experts(4) - 30.531) < 0.001 &&
              std::fabs(expected_unique_experts(8) - 57.421) < 0.001 && std::fabs(expected_unique_experts(16) - 101.962) < 0.001,
          "U_random(M; 256, 8): 8, 30.5, 57.4, 102.0 at M = 1, 4, 8, 16");

    Qwen4AdaptiveK dense;
    check(throws([&] { dense.enable_expert_union(0, 0); }) && throws([&] { dense.enable_expert_union(8, 8); }),
          "enable_expert_union rejects a dense target and top_k >= experts");

    // Off: locality samples are ignored and every choice equals a policy that never saw one.
    for (int tp : {1, 2}) {
        for (float conf : {0.5f, 0.7f, 0.8f, 0.95f}) {
            std::vector<int> a, b;
            settled_k(tp, conf, false, 0.65, &a);
            settled_k(tp, conf, false, 1.0, &b);
            check(a == b, "off (TP=" + std::to_string(tp) + ", conf " + std::to_string(conf).substr(0, 4) +
                              "): locality samples change no choice");
        }
    }
    Qwen4AdaptiveK off;
    check(off.observe_experts(8, 40) == 0.0 && off.rho() == 1.0, "off: observe_experts returns 0 and keeps rho = 1");

    // Cost: rho <= 0 (no telemetry) is the M-only observe, bit for bit; rho = 1 prices exactly the M-only curve.
    {
        Qwen4VerifyCost a(1), b(1);
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> ms(8.0, 25.0);
        for (int i = 0; i < 200; ++i) {
            const int m = 2 + (int)(rng() % 15);
            const double vms = ms(rng), fms = 1.0 + 0.01 * (double)(i % 7);
            a.observe(m, vms, fms);
            b.observe(m, vms, fms, 0.0);
        }
        bool same = a.fixed_ms() == b.fixed_ms();
        for (int m = 2; m <= 16; ++m) same = same && a.ver_ms(m) == b.ver_ms(m) && a.samples(m) == b.samples(m);
        check(same, "cost: observe(..., rho = 0) is bit-identical to the M-only observe");
        bool at1 = true;
        for (int tp : {1, 2}) {
            const Qwen4VerifyCost c(tp);
            for (int m = 2; m <= 16; ++m) at1 = at1 && c.ver_ms_at(m, 1.0) == c.ver_ms(m);
        }
        check(at1, "cost: ver_ms_at(m, rho = 1) == ver_ms(m) for every m, 1 GPU and TP");
    }
    {
        bool mono = true;
        for (int tp : {1, 2}) {
            const Qwen4VerifyCost c(tp);
            for (double rho : {0.35, 0.65, 1.0, 1.15}) {
                for (int m = 3; m <= 16; ++m) mono = mono && c.ver_ms_at(m, rho) >= c.ver_ms_at(m - 1, rho);
            }
        }
        check(mono, "cost: ver_ms_at is non-decreasing in m at every rho (TP prior slope below the union slope)");
        const Qwen4VerifyCost c(1);
        check(c.ver_ms_at(16, 0.65) < c.ver_ms(16) && c.ver_ms_at(16, 1.15) > c.ver_ms(16) &&
                  std::fabs(c.ver_ms(16) - c.ver_ms_at(16, 0.65) - 0.35 * 0.67 * 21.05) < 1e-9,
              "cost: 1 GPU, M = 16, rho 0.65 saves 0.35 x 67% x 21.05 ms of MoE time");
    }

    // On: code locality raises k, more-than-random union lowers it, rho = 1 keeps the M-only choice.
    check(settled_k(1, 0.70f, false, 1.0) == 5 && settled_k(1, 0.70f, true, 0.65) == 7,
          "on, 1 GPU, conf 0.70: k 5 -> 7 at code locality rho 0.65");
    check(settled_k(1, 0.80f, false, 1.0) == 7 && settled_k(1, 0.80f, true, 1.15) == 5,
          "on, 1 GPU, conf 0.80: k 7 -> 5 at rho 1.15 (rows touch more experts than random)");
    const int tp2_base = settled_k(2, 0.80f, false, 1.0);
    const int tp2_loc  = settled_k(2, 0.80f, true, 0.65);
    check(tp2_base >= 7 && tp2_loc > tp2_base,
          "on, TP=2, conf 0.80: k rises at code locality rho 0.65");
    bool same_at_1 = true;
    for (int tp : {1, 2}) {
        for (float conf : {0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f}) {
            std::vector<int> a, b;
            settled_k(tp, conf, false, 1.0, &a);
            settled_k(tp, conf, true, 1.0, &b);
            same_at_1 = same_at_1 && a == b;
        }
    }
    check(same_at_1, "on at prose locality rho = 1: every choice equals the M-only policy");

    // rho: EMA of clamped samples; M < 2 and missing telemetry carry no information.
    {
        Qwen4AdaptiveK p;
        p.enable_expert_union(256, 8);
        check(p.observe_experts(1, 8) == 0.0 && p.observe_experts(8, 0) == 0.0 && p.rho() == 1.0,
              "rho: M = 1 and U = 0 samples are ignored");
        const double r0 = p.observe_experts(8, 10); // 10 / 57.4 = 0.17 -> clamped to 0.35
        const double r1 = p.observe_experts(8, 200); // 3.5 -> 1.15
        check(r0 == Qwen4VerifyCost::kRhoMin && r1 == Qwen4VerifyCost::kRhoMax &&
                  std::fabs(p.rho() - (0.35 + 0.25 * (1.15 - 0.35))) < 1e-12,
              "rho: samples clamp to [0.35, 1.15]; first sample sets rho, then EMA 0.25");
    }

    // Learning: verify times of a machine at rho 0.65, normalized on entry, rebuild the rho = 1 curve.
    {
        const Qwen4VerifyCost truth(1);
        Qwen4VerifyCost learn(1);
        for (int rep = 0; rep < 6; ++rep) {
            for (int m = 2; m <= 16; ++m) learn.observe(m, 0.9 * truth.ver_ms_at(m, 0.65), 1.7, 0.65);
        }
        bool close = true;
        for (int m = 2; m <= 16; ++m) {
            const double want = 0.9 * truth.ver_ms_at(m, 0.65) - learn.moe_ms(m) * (0.65 - 1.0);
            close = close && std::fabs(learn.ver_ms(m) - want) < 1e-9 && std::fabs(learn.ver_ms_at(m, 0.65) - 0.9 * truth.ver_ms_at(m, 0.65)) < 1e-9;
        }
        check(close, "cost: samples at rho 0.65 are stored at rho = 1 and priced back exactly at rho 0.65");
    }
}

// ---------------------------------------------------------------- 6. Device-side UE bitmap popcount & replay-safe zeroing
static void test_ue_bitmap_popcount() {
    constexpr int kLayers = 40;
    std::vector<uint32_t> bm((size_t)kLayers * kUeBitmapWordsPerLayer, 0u);

    // Empty bitmap: active_layers = 0, min/max/sum/mean = 0.
    {
        const UeBitmapSummary s = ue_bitmap_popcount_and_clear(bm.data(), kLayers);
        check(s.sum == 0 && s.min_u == 0 && s.max_u == 0 && s.active_layers == 0 && s.rounded_mean() == 0,
              "ue_bitmap: empty bitmap returns zero summary");
    }

    // Step 1: 40 layers, E=512 (covering both Qwen4 E=256 and Flash-Next E=512 word boundaries),
    // duplicates within layer + out-of-range guards, verify exact match against host unique count + full zeroing.
    {
        std::mt19937 rng(20261210u);
        uint32_t exp_sum = 0, exp_min = 9999u, exp_max = 0;
        for (int l = 0; l < kLayers; ++l) {
            const int E = (l & 1) ? 512 : 256;
            std::vector<int> ids;
            std::vector<uint8_t> seen((size_t)E, 0);
            uint32_t uniq = 0;
            // Include boundary ids 0, 31, 32, E-1 and duplicates plus out-of-range guards.
            const int fixed[] = {0, 31, 32, E - 1, 31, 0, -1, E, 999};
            for (int v : fixed) {
                ids.push_back(v);
                if (v >= 0 && v < E && !seen[(size_t)v]) { seen[(size_t)v] = 1; ++uniq; }
            }
            for (int j = 0; j < 24; ++j) {
                const int e = (int)(rng() % (unsigned)E);
                ids.push_back(e);
                if (!seen[(size_t)e]) { seen[(size_t)e] = 1; ++uniq; }
            }
            // Mark in two slices (simulating multi-slot slice union via atomic_or).
            const int mid = (int)ids.size() / 2;
            ue_bitmap_mark_layer(bm.data(), l, ids.data(), mid, E);
            ue_bitmap_mark_layer(bm.data(), l, ids.data() + mid, (int)ids.size() - mid, E);
            exp_sum += uniq;
            exp_min = std::min(exp_min, uniq);
            exp_max = std::max(exp_max, uniq);
        }
        const UeBitmapSummary s1 = ue_bitmap_popcount_and_clear(bm.data(), kLayers);
        const int exp_mean = (int)((exp_sum + (uint32_t)kLayers / 2u) / (uint32_t)kLayers);
        check(s1.sum == exp_sum && s1.min_u == exp_min && s1.max_u == exp_max &&
                  s1.active_layers == (uint32_t)kLayers && s1.rounded_mean() == exp_mean,
              "ue_bitmap: exact popcount, min, max, active_layers and rounded_mean across 40 layers (E=256/512)");

        bool all_zero = true;
        for (uint32_t w : bm) all_zero = all_zero && (w == 0u);
        check(all_zero, "ue_bitmap: popcount_and_clear zeroes every word for replay safety");
    }

    // Step 2 (replayed command list): only a subset of layers active (e.g., PP stage or sparse MoE layers);
    // zero residual contamination from Step 1.
    {
        const int l0_ids[] = {5, 5, 12, 255};          // 3 unique
        const int l7_ids[] = {0, 1, 2, 3, 4, 5, 6, 7}; // 8 unique
        const int l39_ids[] = {511, 511, 510, 0, 64};  // 4 unique
        ue_bitmap_mark_layer(bm.data(), 0, l0_ids, 4, 256);
        ue_bitmap_mark_layer(bm.data(), 7, l7_ids, 8, 256);
        ue_bitmap_mark_layer(bm.data(), 39, l39_ids, 5, 512);
        const UeBitmapSummary s2 = ue_bitmap_popcount_and_clear(bm.data(), kLayers);
        // sum = 3 + 8 + 4 = 15, active_layers = 3, rounded_mean = (15 + 1) / 3 = 5, min = 3, max = 8.
        check(s2.sum == 15 && s2.min_u == 3 && s2.max_u == 8 && s2.active_layers == 3 && s2.rounded_mean() == 5,
              "ue_bitmap: second replay has zero step-1 leakage and handles partial active layers");
        const UeBitmapSummary s3 = ue_bitmap_popcount_and_clear(bm.data(), kLayers);
        check(s3.sum == 0 && s3.active_layers == 0 && s3.min_u == 0 && s3.max_u == 0,
              "ue_bitmap: back-to-back clear without marks stays clean zero");
    }
}

static void test_default_proj_and_vram_reserve() {
    // 1. default_proj validation on format_version = 2
    {
        const std::string ok_json = R"({
            "xedraft_config": {
                "format_version": 2,
                "block_size": 8,
                "conv_group_size": 16,
                "injection_transfer": "elementwise_gate",
                "compact_vocab_size": 65536,
                "hint_max_len": 8,
                "in_place_lm_head": true,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "default_proj": "w4a16"
            }
        })";
        auto c = parse_xedraft_config(JsonParser::parse(ok_json), "test");
        check(c.has_value() && c->default_proj == "w4a16", "default_proj='w4a16' parses cleanly on v2");
    }
    {
        const std::string bad_json = R"({
            "xedraft_config": {
                "format_version": 2,
                "block_size": 8,
                "conv_group_size": 16,
                "injection_transfer": "elementwise_gate",
                "compact_vocab_size": 65536,
                "hint_max_len": 8,
                "in_place_lm_head": true,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "default_proj": "fp8"
            }
        })";
        bool threw = false;
        try {
            (void)parse_xedraft_config(JsonParser::parse(bad_json), "test");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "default_proj='fp8' fails closed");
    }

    // 2. estimate_dflash_vram_reserve_bytes for Glimpse v1 W4 vs INT8 vs Stock DFlash-2
    namespace fs = std::filesystem;
    const fs::path tmp_root = fs::temp_directory_path() / "xe_test_vram_reserve";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);
    {
        // Fake 762 MiB safetensors size via sparse/small file + check relative reserves
        const fs::path gv1_dir = tmp_root / "gv1";
        fs::create_directories(gv1_dir, ec);
        {
            std::ofstream f(gv1_dir / "model.safetensors", std::ios::binary);
            f.seekp((762LL << 20) - 1);
            f.put(0);
        }
        {
            std::ofstream f(gv1_dir / "config.json");
            f << R"({
                "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 5,
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
                "sliding_window": 2048,
                "xedraft_config": {
                    "format_version": 2, "block_size": 8, "conv_group_size": 16,
                    "injection_transfer": "elementwise_gate", "compact_vocab_size": 65536,
                    "hint_max_len": 8, "in_place_lm_head": true,
                    "target_layer_ids": [19, 23, 27, 31, 35],
                    "default_proj": "w4a16"
                }
            })";
        }
        const uint64_t r_w4_c1 = estimate_dflash_vram_reserve_bytes(gv1_dir.string(), 1, nullptr, nullptr);
        const uint64_t r_i8_c1 = estimate_dflash_vram_reserve_bytes(gv1_dir.string(), 1, "0", nullptr);
        const uint64_t r_w4_c4 = estimate_dflash_vram_reserve_bytes(gv1_dir.string(), 4, nullptr, nullptr);
        const uint64_t fallback = (762ULL << 20) + (512ULL << 20);
        check(r_w4_c1 > (250ULL << 20) && r_w4_c1 < (420ULL << 20),
              "Glimpse v1 W4 C=1 reserve is compact (~360 MiB) and safe");
        check(r_i8_c1 > r_w4_c1 && r_i8_c1 < fallback,
              "XE_DFLASH_W4=0 override scales reserve up to INT8+HostSel while beating fallback");
        check(r_w4_c4 > r_w4_c1, "Glimpse v1 W4 C=4 reserve grows cleanly with concurrency");
    }
    {
        const fs::path stk_dir = tmp_root / "stk";
        fs::create_directories(stk_dir, ec);
        {
            std::ofstream f(stk_dir / "model.safetensors", std::ios::binary);
            f.seekp((600LL << 20) - 1);
            f.put(0);
        }
        {
            std::ofstream f(stk_dir / "config.json");
            f << R"({"hidden_size": 2048, "num_hidden_layers": 5})";
        }
        const uint64_t r_stk = estimate_dflash_vram_reserve_bytes(stk_dir.string(), 1, nullptr, nullptr);
        check(r_stk == (600ULL << 20) + (512ULL << 20),
              "Stock DFlash-2 (GPU selector) preserves exact historical safetensors+512MiB reserve");
    }
    {
        const fs::path df2_dir = tmp_root / "df2";
        fs::create_directories(df2_dir, ec);
        {
            std::ofstream f(df2_dir / "model.safetensors", std::ios::binary);
            f.seekp((600ULL << 20) - 1);
            f.put(0);
        }
        {
            std::ofstream f(df2_dir / "config.json");
            f << R"({"hidden_size":2048,"num_hidden_layers":5,"dflash_config":{"block_size":8}})";
        }
        const uint64_t r_df2 = estimate_dflash_vram_reserve_bytes(df2_dir.string(), 1, nullptr, nullptr);
        check(r_df2 == (600ULL << 20),
              "DFlash-2 dflash_config reserve is bounded by the safetensors file (no +512MiB fallback)");
    }
    fs::remove_all(tmp_root, ec);
}

int main() {
    test_config();
    test_slots();
    test_head();
    test_trees();
    test_adaptive_u();
    test_ue_bitmap_popcount();
    test_default_proj_and_vram_reserve();
    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
