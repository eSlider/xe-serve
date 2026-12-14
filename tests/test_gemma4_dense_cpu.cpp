// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only checks for dense Gemma-4 (google/gemma-4-12B-it) support and its DFlash drafter:
//   1. Gemma-4 config parsing: dense vs MoE detection and the fail-closed geometry / config checks.
//   2. decode_bucket boundaries (a verify batch is bit-exact with serial decode only inside one bucket).
//   3. Startup banner label (Dense vs MoE).
//   4. Sliding-window ring addressing past the window, for the target (ring = window + max_batch + 64, prefill chunks,
//      M=1+K verify with rejected drafts) and the drafter (ring = window, committed context only). This is a host model
//      of the kernels' slot formula (slot = pos % ring_cap, keys [pos - window + 1, pos]), not a GPU run.
//   5. The Gemma chat template with thinking on and off, with and without tools.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_gemma4_dense_cpu.cpp src/tokenizer.cpp -o /tmp/test_gemma4_dense_cpu
//   /tmp/test_gemma4_dense_cpu
#include "gemma4_config.hpp"
#include "gemma4_xmx_policy.hpp"
#include "gemma_tool_format.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    ++(ok ? g_pass : g_fail);
}

bool throws_with(const std::function<void()>& fn, const std::string& needle) {
    try {
        fn();
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

std::string layer_types_json(int n, int full_every) {
    std::string s = "[";
    for (int i = 0; i < n; ++i) {
        if (i) s += ",";
        s += ((i + 1) % full_every == 0) ? "\"full_attention\"" : "\"sliding_attention\"";
    }
    return s + "]";
}

// Text config of google/gemma-4-12B-it (dense) as the engine reads it.
std::string dense_cfg(const std::string& moe_flag = "\"enable_moe_block\":false,") {
    return "{\"hidden_size\":3840,\"num_hidden_layers\":48,\"num_attention_heads\":16,\"num_key_value_heads\":8,"
           "\"num_global_key_value_heads\":1,\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":1024,"
           "\"intermediate_size\":15360,\"vocab_size\":262144,\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,"
           "\"attention_k_eq_v\":true," + moe_flag + "\"num_experts\":null,\"top_k_experts\":null,"
           "\"layer_types\":" + layer_types_json(48, 6) + "}";
}

// Text config of Gemma-4-26B-A4B (MoE).
std::string moe_cfg(const std::string& moe_flag = "\"enable_moe_block\":true,") {
    return "{\"hidden_size\":2816,\"num_hidden_layers\":30,\"num_attention_heads\":16,\"num_key_value_heads\":8,"
           "\"num_global_key_value_heads\":2,\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":1024,"
           "\"intermediate_size\":2112,\"moe_intermediate_size\":704,\"num_experts\":128,\"top_k_experts\":8,"
           "\"vocab_size\":262144,\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,\"attention_k_eq_v\":true," +
           moe_flag + "\"layer_types\":" + layer_types_json(30, 6) + "}";
}

std::string e4b_cfg() {
    return "{\"hidden_size\":2560,\"num_hidden_layers\":42,\"num_attention_heads\":8,\"num_key_value_heads\":2,"
           "\"num_global_key_value_heads\":null,\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":512,"
           "\"intermediate_size\":10240,\"vocab_size\":262144,\"enable_moe_block\":false,\"attention_k_eq_v\":false,"
           "\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,"
           "\"hidden_size_per_layer_input\":256,\"vocab_size_per_layer_input\":262144,\"num_kv_shared_layers\":18,"
           "\"layer_types\":" + layer_types_json(42, 6) + "}";
}

xe2::Gemma4Config parse(const std::string& txt) { return xe2::parse_gemma4_text_config(JsonParser::parse(txt)); }

// Replace the one occurrence of `from` in `s` (a config field) with `to`.
std::string sub(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    if (at == std::string::npos || s.find(from, at + 1) != std::string::npos) throw std::logic_error("sub: " + from);
    return s.replace(at, from.size(), to);
}

void test_config() {
    const auto d = parse(dense_cfg());
    check(!d.enable_moe && d.num_experts == 0 && d.top_k == 0 && d.moe_intermediate_size == 0,
          "dense config: enable_moe_block=false -> dense, MoE fields zeroed");
    check(d.hidden_size == 3840 && d.intermediate_size == 15360 && d.num_kv_heads_full == 1 && d.num_layers == 48 &&
          (int)d.is_sliding.size() == 48 && d.is_sliding[0] && !d.is_sliding[5],
          "dense config: H=3840 I=15360 Hkv_full=1, 48 layer types");

    const auto m = parse(moe_cfg());
    check(m.enable_moe && m.num_experts == 128 && m.top_k == 8 && m.moe_intermediate_size == 704,
          "MoE config: enable_moe_block=true -> 128 experts top-8, I_moe=704");
    const auto m2 = parse(moe_cfg(""));
    check(m2.enable_moe && m2.num_experts == 128, "MoE config without enable_moe_block: numeric num_experts -> MoE");
    const auto d2 = parse(dense_cfg(""));
    check(!d2.enable_moe, "dense config without enable_moe_block: null num_experts -> dense");

    const auto e4b = parse(e4b_cfg());
    check(e4b.num_heads == 8 && e4b.num_kv_heads_full == 2 && e4b.per_layer_input == 256,
          "E4B has eight query heads, two global KV heads and 256-wide per-layer embeddings");
    bool kv_owners_ok = true;
    for (int l = 0; l < e4b.num_layers; ++l) {
        const int expected = l < 24 ? l : (e4b.is_sliding[l] ? 22 : 23);
        kv_owners_ok &= e4b.kv_source[l] == expected;
    }
    check(kv_owners_ok, "E4B shares KV with the last owner of its own attention type");
    check(throws_with([] { parse(sub(e4b_cfg(), "\"num_kv_shared_layers\":18", "\"num_kv_shared_layers\":19")); },
                      "supported configuration"), "unsupported KV-sharing layout is rejected");

    // Fail-closed cases.
    check(throws_with([] { parse(dense_cfg("\"enable_moe_block\":true,")); }, "num_experts"),
          "enable_moe_block=true without numeric num_experts is rejected (no silent dense fallback)");
    check(throws_with([] { parse(dense_cfg("\"enable_moe_block\":1,")); }, "enable_moe_block must be a bool"),
          "non-bool enable_moe_block is rejected");
    check(throws_with([] { parse(sub(moe_cfg(), "\"hidden_size\":2816", "\"hidden_size\":3840")); }, "unsupported geometry"),
          "MoE geometry with H=3840 (> 2816 MoE scratch) is rejected");
    check(throws_with([] { parse(sub(dense_cfg(), "\"intermediate_size\":15360", "\"intermediate_size\":16448")); }, "unsupported geometry"),
          "dense I=16448 (> 16384 scratch) is rejected");
    check(throws_with([] { parse(sub(dense_cfg(), "\"hidden_size\":3840", "\"hidden_size\":4224")); }, "unsupported geometry"),
          "dense H=4224 (> 4096) is rejected");
    check(throws_with([] { parse(sub(dense_cfg(), "\"num_hidden_layers\":48", "\"num_hidden_layers\":47")); }, "layer_types size mismatch"),
          "layer_types / num_hidden_layers mismatch is rejected");
    check(throws_with([] { parse(sub(sub(dense_cfg(), "\"num_hidden_layers\":48", "\"num_hidden_layers\":1"), "\"layer_types\":" + layer_types_json(48, 6), "\"layer_types\":[\"chunked_attention\"]")); },
                      "unknown layer type"),
          "unknown layer type is rejected (no silent full-attention fallback)");
    check(throws_with([] { parse(sub(dense_cfg(), "\"sliding_window\":1024", "\"sliding_window\":\"1024\"")); }, "needs integer sliding_window"),
          "non-integer sliding_window is rejected");

    // Dense weight estimate: XeBit4 projections + BF16 tied embedding, close to the 12B checkpoint on disk.
    const double gib = xe2::gemma4_dense_weight_bytes(d) / 1073741824.0;
    check(gib > 6.0 && gib < 9.0, "dense 12B weight estimate is " + std::to_string(gib) + " GiB (expected 6..9)");
}

void test_decode_bucket() {
    const std::vector<std::pair<int, int>> cases = {
        {0, 0}, {127, 0}, {128, 1}, {2047, 1}, {2048, 2}, {8191, 2}, {8192, 3},
        {32767, 3}, {32768, 4}, {65535, 4}, {65536, 5}, {1048575, 5}};
    bool ok = true;
    for (const auto& [p, b] : cases) {
        if (xe2::gemma4_decode_bucket(p) != b) {
            ok = false;
            std::printf("  decode_bucket(%d) = %d, expected %d\n", p, xe2::gemma4_decode_bucket(p), b);
        }
    }
    check(ok, "decode_bucket boundaries 0,127,128,2047,2048,8191,8192,32767,32768,65535,65536,1048575");

    const std::vector<std::pair<int, std::pair<int, int>>> shapes = {
        {0, {1, 1}}, {127, {1, 1}}, {128, {16, 8}}, {2047, {16, 8}}, {2048, {16, 16}},
        {8191, {16, 16}}, {8192, {16, 32}}, {32767, {16, 32}}, {32768, {16, 64}},
        {65535, {16, 64}}, {65536, {16, 128}}, {1048575, {16, 128}}};
    bool shape_ok = true;
    for (const auto& [p, expected] : shapes) {
        const auto shape = xe2::gemma4_decode_split_shape(p);
        if (shape.bucket != xe2::gemma4_decode_bucket(p) || shape.ns_sliding != expected.first || shape.ns_full != expected.second) {
            shape_ok = false;
            std::printf("  decode_split_shape(%d) = {%d,%d,%d}, expected bucket %d and {%d,%d}\n",
                        p, shape.bucket, shape.ns_sliding, shape.ns_full,
                        xe2::gemma4_decode_bucket(p), expected.first, expected.second);
        }
    }
    check(shape_ok, "decode split-shape table matches graph keys at every bucket boundary");
    check(throws_with([] { (void)xe2::gemma4_decode_split_shape_for_bucket(6); }, "bucket out of range"),
          "decode split-shape table rejects an out-of-range graph bucket");
    // The DFlash session shrinks K until pos and pos + K share a bucket.
    auto clamp_k = [](int pos, int k) {
        while (k > 0 && xe2::gemma4_decode_bucket(pos + k) != xe2::gemma4_decode_bucket(pos)) --k;
        return k;
    };
    check(clamp_k(120, 7) == 7 && clamp_k(121, 7) == 6 && clamp_k(127, 7) == 0 && clamp_k(2045, 7) == 2 &&
          clamp_k(2048, 7) == 7,
          "verify K clamps at bucket edges (120->7, 121->6, 127->0, 2045->2, 2048->7)");
}

void test_label() {
    check(xe2::gemma4_model_label(parse(dense_cfg())) == "Gemma-4 Dense (48 layers, H=3840, I=15360)",
          "banner label: Gemma-4 Dense (48 layers, H=3840, I=15360)");
    check(xe2::gemma4_model_label(parse(moe_cfg())) ==
              "Gemma-4 MoE (30 layers, H=2816, I=2112, 128 experts top-8, I_moe=704)",
          "banner label: Gemma-4 MoE (30 layers, H=2816, I=2112, 128 experts top-8, I_moe=704)");
}

// Ring buffer model: each slot remembers which (position, write id) it holds.
struct Ring {
    int cap;
    std::vector<std::pair<int, long>> slot;
    std::vector<long> latest; // per position: id of the newest write
    long next_id = 0;
    Ring(int c, int max_pos) : cap(c), slot((size_t)c, {-1, -1}), latest((size_t)max_pos, -1) {}
    void write(int p) {
        slot[(size_t)(p % cap)] = {p, next_id};
        latest[(size_t)p] = next_id++;
    }
    bool holds(int p) const {
        const auto& s = slot[(size_t)(p % cap)];
        return s.first == p && s.second == latest[(size_t)p];
    }
};

// Target sliding layer: prefill chunks of up to max_batch rows, then DFlash steps that verify 1 + K rows (every row
// stores its K/V before any row attends) and commit 1 + n_acc of them. Every query must find its whole window.
bool target_ring_ok(int window, int max_batch, int n_prompt, int n_gen, unsigned seed) {
    const int cap = xe2::gemma4_sliding_ring_cap(window, max_batch);
    const int max_pos = n_prompt + n_gen + 16;
    Ring ring(cap, max_pos);
    auto forward = [&](int p0, int m) {
        for (int i = 0; i < m; ++i) ring.write(p0 + i);
        for (int i = 0; i < m; ++i) {
            const int q = p0 + i;
            for (int p = std::max(0, q - window + 1); p <= q; ++p) {
                if (!ring.holds(p)) return false;
            }
        }
        return true;
    };
    int pos = 0;
    while (pos < n_prompt) {
        const int m = std::min(max_batch, n_prompt - pos);
        if (!forward(pos, m)) return false;
        pos += m;
    }
    std::mt19937 rng(seed);
    while (pos < n_prompt + n_gen) {
        int k = (int)(rng() % 8);
        while (k > 0 && xe2::gemma4_decode_bucket(pos + k) != xe2::gemma4_decode_bucket(pos)) --k;
        if (!forward(pos, 1 + k)) return false;
        pos += 1 + (k ? (int)(rng() % (k + 1)) : 0);
    }
    return true;
}

// Drafter sliding layer: ring of exactly `window` keys holding committed context [0, anchor); block row b at
// anchor + b reads context keys [max(0, anchor + b - (window - 1)), anchor) (q4df_block_attn_split_bf16).
bool drafter_ring_ok(int window, int n_prompt, int n_gen, int chunk, unsigned seed) {
    const int cap = window;
    const int max_pos = n_prompt + n_gen + 16;
    Ring ring(cap, max_pos);
    auto ingest = [&](int p0, int n) {
        for (int i = 0; i < n; ++i) ring.write(p0 + i);
    };
    auto propose_ok = [&](int anchor, int B) {
        for (int b = 0; b < B; ++b) {
            for (int p = std::max(0, anchor + b - (window - 1)); p < anchor; ++p) {
                if (!ring.holds(p)) return false;
            }
        }
        return true;
    };
    int pos = 0;
    while (pos < n_prompt) {
        const int m = std::min(chunk, n_prompt - pos);
        ingest(pos, m);
        pos += m;
    }
    std::mt19937 rng(seed);
    while (pos < n_prompt + n_gen) {
        const int k = 1 + (int)(rng() % 7);
        if (!propose_ok(pos, 16)) return false; // widest block (XE_G4DF_BLOCK=16)
        const int n_acc = (int)(rng() % (k + 1));
        ingest(pos, 1 + n_acc);
        pos += 1 + n_acc;
    }
    return true;
}

void test_sliding_rings() {
    check(xe2::gemma4_sliding_ring_cap(1024, 128) >= 1024 + 128 - 1 &&
              xe2::gemma4_sliding_ring_cap(2048, 128) >= 2048 + 128 - 1,
          "target ring_cap >= window + max_batch - 1 (window 1024 and 2048)");
    bool ok = true;
    for (int window : {1024, 2048}) {
        for (unsigned seed = 1; seed <= 4; ++seed) {
            ok = ok && target_ring_ok(window, 128, 3 * window + 37, 2 * window, seed);
        }
    }
    check(ok, "target sliding ring: every query sees its full window past 3x window (prefill M=128, verify M<=8)");
    ok = true;
    for (int window : {1024, 2048}) {
        for (unsigned seed = 1; seed <= 4; ++seed) {
            ok = ok && drafter_ring_ok(window, 3 * window + 37, 2 * window, 128, seed);
        }
    }
    check(ok, "drafter sliding ring (cap = window): every block row sees its context window past 3x window");
    // Negative control: a target ring of exactly `window` slots loses keys inside a prefill chunk.
    check(![] {
        Ring ring(1024, 4096);
        for (int p = 0; p < 1024; ++p) ring.write(p);
        for (int i = 0; i < 128; ++i) ring.write(1024 + i);
        for (int p = 1024 - 1023; p <= 1024; ++p) {
            if (!ring.holds(p)) return false;
        }
        return true;
    }(), "negative control: ring_cap == window breaks the first row of a 128-row chunk");
}


struct EnvGuard {
    const char* name;
    bool had_old = false;
    std::string old;
    explicit EnvGuard(const char* n, const char* value) : name(n) {
        if (const char* cur = std::getenv(name)) { had_old = true; old = cur; }
        if (value) ::setenv(name, value, 1);
        else ::unsetenv(name);
    }
    ~EnvGuard() {
        if (had_old) ::setenv(name, old.c_str(), 1);
        else ::unsetenv(name);
    }
};

void test_xmx_policy() {
    const auto dense = parse(dense_cfg());
    const auto moe = parse(moe_cfg());
    const auto e4b = parse(e4b_cfg());

    {
        EnvGuard guard("XE_G4_DEC_FUSE", nullptr);
        check(xe2::gemma4_env_switch("XE_G4_DEC_FUSE", true), "XE_G4_DEC_FUSE unset uses the default");
    }
    {
        EnvGuard guard("XE_G4_DEC_FUSE", "0");
        check(!xe2::gemma4_env_switch("XE_G4_DEC_FUSE", true), "XE_G4_DEC_FUSE=0 parses as false");
    }
    {
        EnvGuard guard("XE_G4_DEC_FUSE", "1");
        check(xe2::gemma4_env_switch("XE_G4_DEC_FUSE", false), "XE_G4_DEC_FUSE=1 parses as true");
    }
    bool invalid_rejected = true;
    for (const char* bad : {"", "2", "true", "-1", "01", "junk"}) {
        try {
            (void)xe2::gemma4_parse_bool_switch("XE_G4_TEST", bad, false);
            invalid_rejected = false;
        } catch (const std::runtime_error& e) {
            invalid_rejected = invalid_rejected && std::string(e.what()).find("must be 0 or 1") != std::string::npos;
        }
    }
    check(invalid_rejected, "XE_G4 boolean parser rejects empty, non-binary, true, signed and padded values");

    check(xe2::gemma4_prefill_max_batch(e4b, 0) == 1024, "E4B prefill chunk default is 1024");
    check(xe2::gemma4_prefill_max_batch(e4b, 16) == 16 && xe2::gemma4_prefill_max_batch(e4b, 4096) == 4096,
          "E4B prefill chunk accepts the 16..4096 multiple-of-16 contract");
    check(throws_with([&] { (void)xe2::gemma4_prefill_max_batch(e4b, 15); }, "multiple of 16"),
          "E4B prefill chunk rejects 15");
    check(throws_with([&] { (void)xe2::gemma4_prefill_max_batch(e4b, 4097); }, "[16, 4096]"),
          "E4B prefill chunk rejects 4097");
    check(xe2::gemma4_prefill_max_batch(dense, 128) == 128, "dense 12B keeps the 128-row prefill batch");
    check(throws_with([&] { (void)xe2::gemma4_prefill_max_batch(dense, 129); }, "needs Gemma-4 E4B"),
          "dense 12B rejects --prefill-chunk 129");
    check(throws_with([&] { (void)xe2::gemma4_prefill_max_batch(moe, 129); }, "needs Gemma-4 E4B"),
          "26B-A4B rejects --prefill-chunk 129");

    check(xe2::gemma4_use_xmx_prefill_full(e4b, true, 16, 8, 512, false, 0, false, true),
          "E4B full-attention XMX prefill gate accepts its exact geometry");
    check(xe2::gemma4_use_xmx_prefill_swa(e4b, true, 16, 8, 256, true, 1024, false, true),
          "E4B sliding-window XMX prefill gate accepts its exact geometry");
    check(xe2::gemma4_use_xmx_prefill_full(dense, true, 16, 8, 512, false, 0, false, true) &&
              xe2::gemma4_use_xmx_prefill_swa(dense, true, 16, 8, 256, true, 1024, false, true),
          "dense 12B also selects XMX prefill with matching separate-KV geometry");
    check(xe2::gemma4_use_xmx_prefill_full(moe, true, 16, 8, 512, false, 0, false, true) &&
              xe2::gemma4_use_xmx_prefill_swa(moe, true, 16, 8, 256, true, 1024, false, true),
          "26B-A4B MoE also selects XMX prefill with matching separate-KV geometry");
    check(!xe2::gemma4_use_xmx_prefill_full(e4b, true, 8, 8, 512, false, 0, false, true),
          "XMX prefill remains limited to M above the decode batch");

    check(xe2::gemma4_use_xmx_decode_full(e4b, true, 1, 8, 512, false, 0, false, true),
          "E4B full-attention XMX decode gate accepts its exact geometry");
    check(xe2::gemma4_use_xmx_decode_full(dense, true, 1, 8, 512, false, 0, false, true) &&
              xe2::gemma4_use_xmx_decode_full(moe, true, 1, 8, 512, false, 0, false, true),
          "dense 12B and 26B-A4B also select XMX full-attention decode with separate KV");
    check(!xe2::gemma4_use_xmx_decode_full(e4b, true, 9, 8, 512, false, 0, false, true),
          "XMX decode remains limited to the decode/verify batch");

    check(xe2::gemma4_use_xmx_lm_head(e4b, true, true) && xe2::gemma4_use_xmx_lm_head(dense, true, true),
          "dense Gemma-4 (E4B and 12B) XMX LM-head gate accepts decode mode and default logits");
    check(!xe2::gemma4_use_xmx_lm_head(dense, false, true) && !xe2::gemma4_use_xmx_lm_head(moe, true, true),
          "XE_G4_DECODE_SIMT=1 disables XMX LM head on dense 12B, and 26B-A4B MoE stays on SIMT");
    check(xe2::gemma4_default_decode_w4a16_dpas(dense, true) && !xe2::gemma4_default_decode_w4a16_dpas(dense, false) &&
              !xe2::gemma4_default_decode_w4a16_dpas(e4b, true) && !xe2::gemma4_default_decode_w4a16_dpas(moe, true),
          "dense 12B enables W4A16 Digit-DPAS decode/verify by default (XE_G4_DECODE_SIMT=1 rolls back)");
    check(xe2::gemma4_use_sk8_wgn1(3840, 15360) && xe2::gemma4_use_sk8_wgn1(5120, 3840) &&
              !xe2::gemma4_use_sk8_wgn1(8192, 3840) && !xe2::gemma4_use_sk8_wgn1(3840, 256),
          "sk8_wgn1 triggers for narrow-N (<= 6144) with K >= 512 and skips wide N / tiny K");
    check(xe2::gemma4_use_xmx_ple(e4b, true, true, 16, 8, 2560, 10752),
          "E4B PLE uses XMX for prefill when prefill XMX is enabled");
    check(!xe2::gemma4_use_xmx_ple(e4b, false, true, 16, 8, 2560, 10752),
          "XE_G4_PREFILL_SIMT=1 restores scalar PLE projection during prefill");
    check(!xe2::gemma4_use_xmx_ple(e4b, true, false, 1, 8, 2560, 10752),
          "XE_G4_DECODE_SIMT=1 restores scalar PLE projection during decode");
    check(!xe2::gemma4_use_xmx_ple(dense, true, true, 16, 8, 2560, 10752),
          "dense 12B never selects the E4B XMX PLE projection");

    check(xe2::gemma4_use_decode_fusions(e4b, true, true, 8, 8, false) &&
              xe2::gemma4_use_decode_fusions(dense, true, true, 8, 8, false),
          "dense Gemma-4 (E4B and 12B) decode fusion gate accepts the W4A16 DPAS path");
    check(!xe2::gemma4_use_decode_fusions(dense, false, true, 8, 8, false) &&
              !xe2::gemma4_use_decode_fusions(moe, true, true, 8, 8, false),
          "XE_G4_DEC_FUSE=0 disables dense 12B fusions, and 26B-A4B MoE never selects them");
    check(xe2::gemma4_prune_shared_prefill(e4b, true, 16, 8, 0, false),
          "E4B shared-KV prefill pruning is enabled in the XMX prefill path");
    check(!xe2::gemma4_prune_shared_prefill(e4b, false, 16, 8, 0, false),
          "XE_G4_PREFILL_SIMT=1 disables shared-KV prefill pruning");
    check(!xe2::gemma4_prune_shared_prefill(dense, true, 16, 8, 0, false),
          "dense 12B never selects E4B shared-KV prefill pruning");
    check(xe2::gemma4_use_e4b_stage2(e4b, true) && xe2::gemma4_use_e4b_stage2(dense, true) &&
              !xe2::gemma4_use_e4b_stage2(e4b, false) && !xe2::gemma4_use_e4b_stage2(dense, false) &&
              !xe2::gemma4_use_e4b_stage2(moe, true),
          "latency-hidden stage-2 selection covers dense Gemma-4 (E4B & 12B) and follows the scalar decode escape hatch");
}

void test_template() {
    Tokenizer tok;
    ChatTemplateOptions opt;
    const std::vector<ChatMessage> msgs{{"system", "Be brief."}, {"user", "Hi"}};

    opt.enable_thinking = true;
    const auto think = tok.apply_chat_template("gemma4", msgs, opt);
    check(think.starts_with("<bos><|turn>system\n<|think|>\nBe brief.\n<turn|>\n"),
          "thinking=true without tools: system turn opens with <|think|> and keeps the system text");
    check(think.ends_with("<|turn>model\n<|channel>thought\n"), "thinking=true: generation prompt opens the thought channel");

    const auto think_nosys = tok.apply_chat_template("gemma4", {{"user", "Hi"}}, opt);
    check(think_nosys.starts_with("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n"),
          "thinking=true with no system message: <|turn>system\\n<|think|>\\n<turn|> is still emitted");

    opt.enable_thinking = false;
    const auto plain = tok.apply_chat_template("gemma4", msgs, opt);
    check(plain.find("<|think|>") == std::string::npos && plain.starts_with("<bos><|turn>system\nBe brief.<turn|>\n"),
          "thinking=false without tools: no <|think|>, system message rendered as an ordinary turn");
    check(plain.ends_with("<|turn>model\n<|channel>thought\n<channel|>"), "thinking=false: empty thought channel closed");

    opt.tools_json = {R"({"type":"function","function":{"name":"f","parameters":{"type":"object"}}})"};
    const auto tools_nothink = tok.apply_chat_template("gemma4", msgs, opt);
    check(tools_nothink.starts_with("<bos><|turn>system\nBe brief.\n<|tool>declaration:f") &&
              tools_nothink.find("<|think|>") == std::string::npos,
          "thinking=false with tools: tool declarations in the system turn, no <|think|>");
    opt.enable_thinking = true;
    const auto tools_think = tok.apply_chat_template("gemma4", msgs, opt);
    check(tools_think.starts_with("<bos><|turn>system\n<|think|>\nBe brief.\n<|tool>declaration:f"),
          "thinking=true with tools: <|think|> then system text then tool declarations");

    opt.tools_json.clear();
    auto native_template = [&](bool thinking) {
        std::string rendered;
        const auto append = [&](std::string_view text) { rendered += text; };
        xe2::render_gemma_chat(msgs, opt, xe2::GemmaToolTags{}, thinking, append, append, true);
        return rendered;
    };
    check(native_template(false) == "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n",
          "E4B template with thinking off leaves the thought channel to the model");
    check(native_template(true) == "<bos><|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n",
          "E4B template with thinking on adds only the system think marker");
}

void test_quant_manifest() {
    auto ok = [](const std::string& txt) {
        try {
            xe2::gemma4_validate_quant_manifest(JsonParser::parse(txt));
            return true;
        } catch (const std::runtime_error&) {
            return false;
        }
    };
    const std::string base = R"("quant_method":"hf_int4_g16","bits":4,"group_size":16,"had_block":128,"had_seed":101)";
    const std::string gptq = base + R"(,"manifest_schema":2,"algorithm":"gptq_full_h_uncentered","algorithm_version":1,)"
        R"("calibration":{},"parity_arm":{},"damp_by_proj":{},"recipe_id":"sha256:x","capture_source":"torch")";
    check(ok("{" + base + "}"), "manifest: v1 RTN (no algorithm) loads");
    check(ok("{" + gptq + "}"), "manifest: v2 GPTQ with recipe, calibration and parity arm loads");
    check(!ok("{" + base + R"(,"algorithm":"awq"})"), "manifest: unknown algorithm is refused");
    check(!ok("{" + base + R"(,"manifest_schema":2})"), "manifest: manifest_schema without algorithm is refused");
    std::string no_arm = gptq;
    no_arm.replace(no_arm.find(R"("parity_arm":{},)"), 16, "");
    check(!ok("{" + no_arm + "}"), "manifest: GPTQ without parity_arm is refused");
    check(!ok("{" + gptq + R"(,"quality":{"nc2_rejected":false}})"), "manifest: quality with nc2_rejected=false is refused");
    check(ok("{" + gptq + R"(,"quality":{"nc2_rejected":true}})"), "manifest: quality with nc2_rejected=true loads");
}

} // namespace

int main() {
    test_config();
    test_decode_bucket();
    test_label();
    test_sliding_rings();
    test_xmx_policy();
    test_template();
    test_quant_manifest();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
