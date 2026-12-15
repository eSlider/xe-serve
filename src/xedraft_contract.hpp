// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Engine-side contract of an XeDraft drafter: the per-slot block input, the xedraft_config section of the drafter
// config.json, the in-place compact LM head plan, and the draft-tree shapes a GDN target verifies without state
// snapshots. Host code only, no GPU; tests/test_xedraft_contract_cpu.cpp checks every rule.
//
// Data shapes:
//   XeDraftSlotIn   [block_size]  known token (fact, p = 1), hint token (suffix-matcher evidence) and hint length
//   XeDraftConfig                 the declared drafter geometry; nothing is inferred from tensor names or shapes
//   InPlaceHeadGatherPlan         compact vocab index -> row of the target's own lm_head (this rank's shard)
//   DraftTree (drafter.hpp)       validated by validate_gdn_draft_tree before a GDN verify may run it
#include "drafter.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kXeDraftMaxSlots = 16;

// One block slot. known_tok >= 0: a token fixed before drafting (slot 0 is the anchor; then grammar-forced tokens).
// known_tok = -1: the drafter predicts this slot. hint_tok >= 0 on a predicted slot: the suffix matcher's proposal,
// with hint_len = the matched n-gram length (its reliability), clamped to hint_max_len.
struct XeDraftSlotIn {
    int32_t known_tok = -1;
    int32_t hint_tok = -1;
    uint8_t hint_len = 0;
};

// xedraft_config of a drafter config.json. Required core keys + optional exporter metadata keys (strictly validated;
// any unknown or mistyped key fails closed).
//   format_version = 1: low-rank DSpine injection (requires injection_rank; optional injection_transfer = "low_rank").
//   format_version = 2: GConv + DSpine elementwise gate (requires conv_group_size and injection_transfer = "elementwise_gate";
//                       injection_rank is omitted / forbidden).
struct XeDraftConfig {
    int format_version = 0;
    int block_size = 0;          // 2..16 slots, slot 0 = anchor
    int injection_rank = 0;      // format_version = 1 only: 16..512, multiple of 16 (one M = 16 DPAS tile)
    int conv_group_size = 0;     // format_version = 2 only: positive GConv group size dividing hidden_size
    int compact_vocab_size = 0;  // rows of the compact head (--dflash-vocab-map)
    int hint_max_len = 0;        // 1..16: number of hint_len embedding buckets [0..hint_max_len - 1]
    bool in_place_lm_head = false; // compact head rows read from the target's lm_head by index
    std::vector<int> target_layer_ids; // tapped target layers, strictly increasing
    // Transfer kind & exporter metadata keys (strictly validated).
    std::string injection_transfer = "low_rank";
    int target_vocab_size = 0;
    int num_target_layers = 0;
    bool other_bucket = true;
    int context_window = 0;
    std::string confidence_temperature = "per_depth";
    std::string block_attention = "causal_open"; // "causal_open" (prefix-consistent) or "bidirectional" (v2.1 legacy)
    std::string vocab_map_file;
    std::string vocab_map_sha256;
    // Optional v3+ selector & host-side suffix-copy calibration fields (100% backwards compatible with v2.x).
    int selector_n_prev = 1;                 // 1..4: previous tokens conditioned on by CandidateSelector
    float proposal_top_p = 1.0f;             // (0, 1]: nucleus filter on the 16-candidate proposal distribution
    int min_hint_match = 0;                  // 0 = runtime default; else 1..16
    int copy_inject_min_len = 0;             // 0 = disabled; else 1..32 min match_len to inject OOV hint into top-16
    std::vector<float> selector_unary_scale; // [block_size - 1] per-depth alpha_unary[d] (empty -> all 1.0)
    std::vector<float> selector_edge_scale;  // [block_size - 1] per-depth beta_edge[d] (empty -> all 1.0)
    std::vector<float> copy_bonus;           // [hint_max_len * (block_size - 1)] host-side suffix-copy logit bonus
    // Optional XeDraft-V1 (AR32) causal micro-decoder & 16K hash suffix ring fields (backwards compatible).
    int selector_top_k = 16;                 // 16..64: GPU top-K candidate pool size (32 or 48 for AR32)
    std::string ar_decoder = "none";         // "none" (legacy bilinear) or "gru_attn_v1" (XeDraft-AR32)
    int ar_dim = 256;                        // 64..512, multiple of 32
    int ar_ffn_dim = 384;                    // 64..1024, multiple of 32
    int ar_heads = 4;                        // 1..16, divides ar_dim
    int ar_cal_hidden = 64;                  // 16..256
    int suffix_ring_cap = 4096;              // power of 2 in [64, 65536] (16384 for AR32)
    std::string default_proj = "int8";       // "int8" (default) or "w4a16" (QAT-trained W4A16 g128)
};

[[noreturn]] inline void xedraft_config_fail(const std::string& who, const std::string& why) {
    throw std::runtime_error(who + ": xedraft_config " + why + " (fail-closed)");
}

// Absent section: not an XeDraft drafter (nullopt). Present: every key validated or the load stops.
inline std::optional<XeDraftConfig> parse_xedraft_config(const JsonVal& root, const std::string& who) {
    if (!root.has("xedraft_config")) return std::nullopt;
    const JsonVal& xc = root.at("xedraft_config");
    if (xc.type != JsonVal::Object) xedraft_config_fail(who, "must be an object");
    auto int_in = [&](const char* key, int64_t lo, int64_t hi) {
        const JsonVal& v = xc.at(key);
        if (!v.is_integral_number()) xedraft_config_fail(who, std::string(key) + " must be an integer");
        if (v.i64 < lo || v.i64 > hi) {
            xedraft_config_fail(who, std::string(key) + " = " + std::to_string(v.i64) + " outside [" +
                                         std::to_string(lo) + ", " + std::to_string(hi) + "]");
        }
        return static_cast<int>(v.i64);
    };
    if (!xc.has("format_version")) xedraft_config_fail(who, "needs format_version");
    XeDraftConfig c;
    c.format_version = int_in("format_version", 1, 2);

    static constexpr const char* kReqKeysV1[] = {"format_version", "block_size",   "injection_rank", "compact_vocab_size",
                                                 "hint_max_len",   "in_place_lm_head", "target_layer_ids"};
    static constexpr const char* kOptKeysV1[] = {"injection_transfer", "target_vocab_size", "num_target_layers",
                                                 "other_bucket",       "context_window",    "confidence_temperature",
                                                 "vocab_map_file",     "vocab_map_sha256"};
    static constexpr const char* kReqKeysV2[] = {"format_version",   "block_size",         "conv_group_size",
                                                 "injection_transfer", "compact_vocab_size", "hint_max_len",
                                                 "in_place_lm_head", "target_layer_ids"};
    static constexpr const char* kOptKeysV2[] = {"target_vocab_size",   "num_target_layers",    "other_bucket",
                                                 "context_window",      "confidence_temperature", "block_attention",
                                                 "vocab_map_file",      "vocab_map_sha256",     "selector_n_prev",
                                                 "proposal_top_p",      "min_hint_match",       "copy_inject_min_len",
                                                 "selector_unary_scale","selector_edge_scale",  "copy_bonus",
                                                 "selector_top_k",      "ar_decoder",           "ar_dim",
                                                 "ar_ffn_dim",          "ar_heads",             "ar_cal_hidden",
                                                 "suffix_ring_cap",     "default_proj"};
    const std::span<const char* const> req_keys =
        (c.format_version == 1) ? std::span<const char* const>(kReqKeysV1) : std::span<const char* const>(kReqKeysV2);
    const std::span<const char* const> opt_keys =
        (c.format_version == 1) ? std::span<const char* const>(kOptKeysV1) : std::span<const char* const>(kOptKeysV2);

    for (const auto& kv : xc.obj) {
        bool known = false;
        for (const char* k : req_keys) known = known || kv.first == k;
        for (const char* k : opt_keys) known = known || kv.first == k;
        if (!known) xedraft_config_fail(who, "key '" + kv.first + "' is not supported");
    }
    for (const char* k : req_keys) {
        if (!xc.has(k)) xedraft_config_fail(who, std::string("needs ") + k);
    }

    c.block_size = int_in("block_size", 2, kXeDraftMaxSlots);
    if (c.format_version == 1) {
        c.injection_rank = int_in("injection_rank", 16, 512);
        if (c.injection_rank % 16 != 0) xedraft_config_fail(who, "injection_rank must be a multiple of 16");
        c.injection_transfer = "low_rank";
        if (xc.has("injection_transfer")) {
            const JsonVal& v = xc.at("injection_transfer");
            if (v.type != JsonVal::String || v.str != "low_rank") {
                xedraft_config_fail(who, "injection_transfer must be 'low_rank'");
            }
            c.injection_transfer = v.str;
        }
    } else {
        c.conv_group_size = int_in("conv_group_size", 1, INT32_MAX);
        const JsonVal& v = xc.at("injection_transfer");
        if (v.type != JsonVal::String || v.str != "elementwise_gate") {
            xedraft_config_fail(who, "format_version 2 requires injection_transfer = 'elementwise_gate'");
        }
        c.injection_transfer = v.str;
        c.block_attention = "bidirectional"; // legacy v2.1 default when omitted; v2.2 sets "causal_open" explicitly
    }
    c.compact_vocab_size = int_in("compact_vocab_size", 1, INT32_MAX);
    c.hint_max_len = int_in("hint_max_len", 1, kXeDraftMaxSlots);
    const JsonVal& ip = xc.at("in_place_lm_head");
    if (ip.type != JsonVal::Bool) xedraft_config_fail(who, "in_place_lm_head must be a bool");
    c.in_place_lm_head = ip.b;
    const JsonVal& ids = xc.at("target_layer_ids");
    if (ids.type != JsonVal::Array || ids.arr.empty()) xedraft_config_fail(who, "target_layer_ids must be a non-empty array");
    for (const JsonVal& v : ids.arr) {
        if (!v.is_integral_number() || v.i64 < 0 || v.i64 > INT32_MAX) {
            xedraft_config_fail(who, "target_layer_ids must hold non-negative integers");
        }
        if (!c.target_layer_ids.empty() && v.i64 <= c.target_layer_ids.back()) {
            xedraft_config_fail(who, "target_layer_ids must be strictly increasing");
        }
        c.target_layer_ids.push_back(static_cast<int>(v.i64));
    }
    if (xc.has("target_vocab_size")) c.target_vocab_size = int_in("target_vocab_size", c.compact_vocab_size, INT32_MAX);
    if (xc.has("num_target_layers")) c.num_target_layers = int_in("num_target_layers", 1, INT32_MAX);
    if (xc.has("other_bucket")) {
        const JsonVal& v = xc.at("other_bucket");
        if (v.type != JsonVal::Bool) xedraft_config_fail(who, "other_bucket must be a bool");
        c.other_bucket = v.b;
    }
    if (xc.has("context_window")) c.context_window = int_in("context_window", 1, 65536);
    if (xc.has("confidence_temperature")) {
        const JsonVal& v = xc.at("confidence_temperature");
        if (v.type != JsonVal::String || v.str != "per_depth") {
            xedraft_config_fail(who, "confidence_temperature must be 'per_depth'");
        }
        c.confidence_temperature = v.str;
    }
    if (xc.has("block_attention")) {
        const JsonVal& v = xc.at("block_attention");
        if (v.type != JsonVal::String || (v.str != "causal_open" && v.str != "bidirectional")) {
            xedraft_config_fail(who, "block_attention must be 'causal_open' or 'bidirectional'");
        }
        c.block_attention = v.str;
    }
    if (xc.has("vocab_map_file")) {
        const JsonVal& v = xc.at("vocab_map_file");
        if (v.type != JsonVal::String || v.str.empty()) xedraft_config_fail(who, "vocab_map_file must be a non-empty string");
        c.vocab_map_file = v.str;
    }
    if (xc.has("vocab_map_sha256")) {
        const JsonVal& v = xc.at("vocab_map_sha256");
        if (v.type != JsonVal::String || v.str.size() != 64) {
            xedraft_config_fail(who, "vocab_map_sha256 must be a 64-hex SHA-256 string");
        }
        c.vocab_map_sha256 = v.str;
    }
    auto parse_float_vec = [&](const char* key, size_t expect_n, float lo, float hi) -> std::vector<float> {
        const JsonVal& v = xc.at(key);
        if (v.type != JsonVal::Array || v.arr.size() != expect_n) {
            xedraft_config_fail(who, std::string(key) + " must be an array of " + std::to_string(expect_n) + " numbers");
        }
        std::vector<float> out(expect_n);
        for (size_t i = 0; i < expect_n; ++i) {
            const JsonVal& e = v.arr[i];
            if (e.type != JsonVal::Number) {
                xedraft_config_fail(who, std::string(key) + "[" + std::to_string(i) + "] must be numeric");
            }
            const float x = static_cast<float>(e.num);
            if (!std::isfinite(x) || x < lo || x > hi) {
                xedraft_config_fail(who, std::string(key) + "[" + std::to_string(i) + "] out of range");
            }
            out[i] = x;
        }
        return out;
    };
    if (xc.has("selector_n_prev")) c.selector_n_prev = int_in("selector_n_prev", 1, 4);
    if (xc.has("proposal_top_p")) {
        const JsonVal& v = xc.at("proposal_top_p");
        if (v.type != JsonVal::Number) {
            xedraft_config_fail(who, "proposal_top_p must be numeric");
        }
        const float p = static_cast<float>(v.num);
        if (!std::isfinite(p) || !(p > 0.0f) || p > 1.0f) {
            xedraft_config_fail(who, "proposal_top_p must be in (0, 1]");
        }
        c.proposal_top_p = p;
    }
    if (xc.has("min_hint_match")) c.min_hint_match = int_in("min_hint_match", 1, kXeDraftMaxSlots);
    if (xc.has("copy_inject_min_len")) c.copy_inject_min_len = int_in("copy_inject_min_len", 0, 32);
    const size_t k_depths = static_cast<size_t>(c.block_size - 1);
    if (xc.has("selector_unary_scale")) {
        c.selector_unary_scale = parse_float_vec("selector_unary_scale", k_depths, 0.0f, 16.0f);
    }
    if (xc.has("selector_edge_scale")) {
        c.selector_edge_scale = parse_float_vec("selector_edge_scale", k_depths, 0.0f, 16.0f);
    }
    if (xc.has("copy_bonus")) {
        c.copy_bonus = parse_float_vec("copy_bonus", static_cast<size_t>(c.hint_max_len) * k_depths, -16.0f, 32.0f);
    }
    if (xc.has("selector_top_k")) c.selector_top_k = int_in("selector_top_k", 16, 64);
    if (xc.has("ar_decoder")) {
        const JsonVal& v = xc.at("ar_decoder");
        if (v.type != JsonVal::String || (v.str != "none" && v.str != "gru_attn_v1")) {
            xedraft_config_fail(who, "ar_decoder must be 'none' or 'gru_attn_v1'");
        }
        c.ar_decoder = v.str;
    }
    if (xc.has("ar_dim")) {
        c.ar_dim = int_in("ar_dim", 64, 512);
        if (c.ar_dim % 32 != 0) xedraft_config_fail(who, "ar_dim must be a multiple of 32");
    }
    if (xc.has("ar_ffn_dim")) {
        c.ar_ffn_dim = int_in("ar_ffn_dim", 64, 1024);
        if (c.ar_ffn_dim % 32 != 0) xedraft_config_fail(who, "ar_ffn_dim must be a multiple of 32");
    }
    if (xc.has("ar_heads")) c.ar_heads = int_in("ar_heads", 1, 16);
    if (c.ar_dim % c.ar_heads != 0) xedraft_config_fail(who, "ar_heads must divide ar_dim");
    if (xc.has("ar_cal_hidden")) c.ar_cal_hidden = int_in("ar_cal_hidden", 16, 256);
    if (xc.has("suffix_ring_cap")) {
        c.suffix_ring_cap = int_in("suffix_ring_cap", 64, 65536);
        if ((c.suffix_ring_cap & (c.suffix_ring_cap - 1)) != 0) {
            xedraft_config_fail(who, "suffix_ring_cap must be a power of 2");
        }
    }
    if (xc.has("default_proj")) {
        const JsonVal& v = xc.at("default_proj");
        if (v.type != JsonVal::String || (v.str != "int8" && v.str != "w4a16")) {
            xedraft_config_fail(who, "default_proj must be 'int8' or 'w4a16'");
        }
        c.default_proj = v.str;
    }
    return c;
}

// Estimate GPU VRAM to reserve for a DFlash-2 / XeDraft drafter before sizing --moe-cache-slots auto.
// Accounts for W4A16 projections and Host-RAM selector/AR32 codebooks so low-VRAM cards (B570/B580/B50)
// convert saved drafter VRAM directly into extra GPU MoE cache slots instead of leaving it idle.
inline uint64_t estimate_dflash_vram_reserve_bytes(const std::string& dflash_dir, int max_concurrent,
                                                   const char* w4_env, const char* host_sel_env) {
    std::error_code ec;
    uint64_t safetensors_bytes = 0;
    for (const auto& de : std::filesystem::recursive_directory_iterator(dflash_dir, ec)) {
        if (de.is_regular_file(ec) && de.path().extension() == ".safetensors") {
            safetensors_bytes += de.file_size(ec);
        }
    }
    const uint64_t fallback = safetensors_bytes + (512ULL << 20);
    const std::string cfg_path = (std::filesystem::path(dflash_dir) / "config.json").string();
    std::ifstream f(cfg_path);
    if (!f) return fallback;
    std::ostringstream ss;
    ss << f.rdbuf();
    JsonVal root;
    try {
        root = JsonParser::parse(ss.str());
    } catch (...) {
        return fallback;
    }
    if (root.type != JsonVal::Object) return fallback;
    // DFlash-2 configs are not XeDraft configs (`dflash_config` instead of `xedraft_config`).
    // Its loader converts to INT8/compact-head and the loaded VRAM is bounded by the safetensors
    // bytes (A770M measured: 0.66 GiB loaded vs 0.736 GiB file); no generic +512 MiB fallback.
    // The default compact INT8 head reads the fixed 64K rows of the target INT8 lm_head in place
    // (only the 4K ring is copied), so its reserve drops by default_compact_v * hidden bytes.
    if (root.has("dflash_config")) {
        uint64_t reserve = safetensors_bytes;
        const char* hi = std::getenv("XE_DFLASH_HEAD_INPLACE");
        const bool head_inplace = !(hi != nullptr && std::string(hi) == "0");
        const char* cv = std::getenv("XE_DFLASH_COMPACT_V");
        if (head_inplace && (cv == nullptr || cv[0] == '\0') &&
            root.has("hidden_size") && root.at("hidden_size").is_integral_number() &&
            root.has("vocab_size") && root.at("vocab_size").is_integral_number()) {
            const uint64_t H = (uint64_t)root.at("hidden_size").i64;
            const uint64_t V = (uint64_t)root.at("vocab_size").i64;
            const uint64_t compact_v = (V > 65536) ? 65536ULL : 0ULL;
            const uint64_t saved = compact_v * H;
            reserve = (reserve > saved) ? (reserve - saved) : 0ULL;
            if (const char* cut = std::getenv("XE_DFLASH_RESERVE_CUT_MB")) {
                const uint64_t mb = (uint64_t)std::max(0, std::atoi(cut));
                const uint64_t bytes = mb << 20;
                reserve = (reserve > bytes) ? (reserve - bytes) : 0ULL;
            }
        }
        return reserve;
    }

    auto env_opt = [](const char* s) -> int {
        if (s == nullptr || s[0] == '\0') return -1;
        if (s[0] == '0' && s[1] == '\0') return 0;
        return 1;
    };
    std::optional<XeDraftConfig> xc;
    try {
        xc = parse_xedraft_config(root, "estimate_dflash_vram_reserve");
    } catch (...) {
        return fallback;
    }
    const bool is_v2 = xc.has_value() && xc->format_version == 2;
    const int w4_flag = env_opt(w4_env);
    const bool use_w4 = (w4_flag >= 0) ? (w4_flag == 1) : (is_v2 && xc->default_proj == "w4a16");
    const int hs_flag = env_opt(host_sel_env);
    const bool host_sel = (hs_flag >= 0) ? (hs_flag == 1) : (use_w4 || is_v2);
    if (!host_sel) return fallback;

    auto get_i = [&](const char* k, int def) -> int {
        if (!root.has(k) || !root.at(k).is_integral_number()) return def;
        return static_cast<int>(root.at(k).i64);
    };
    const int H = get_i("hidden_size", 2048);
    const int I = get_i("intermediate_size", 6144);
    const int L = get_i("num_hidden_layers", 5);
    const int Hq = get_i("num_attention_heads", 16);
    const int Hkv = get_i("num_key_value_heads", 2);
    const int D = get_i("head_dim", 128);
    const int W = get_i("sliding_window", xc && xc->context_window > 0 ? xc->context_window : 2048);
    const int n_taps = (xc && !xc->target_layer_ids.empty()) ? static_cast<int>(xc->target_layer_ids.size()) : 5;
    if (H <= 0 || I <= 0 || L <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0 || W <= 0) return fallback;

    const double elems_fc = (double)H * (double)(n_taps * H);
    const double elems_layer = (double)H * (double)((Hq + 2 * Hkv) * D) +
                               (double)H * (double)(Hq * D) +
                               3.0 * (double)H * (double)I;
    const double proj_bpe = use_w4 ? 0.57 : 1.08;
    const uint64_t weight_bytes = static_cast<uint64_t>((elems_fc + (double)L * elems_layer) * proj_bpe) + (16ULL << 20);
    const uint64_t ring_bytes_per_slot = (uint64_t)L * 2ULL * (uint64_t)W * (uint64_t)(Hkv * D) * 2ULL;
    const uint64_t scratch_per_slot = 24ULL << 20;
    const uint64_t slots = static_cast<uint64_t>(std::max(1, max_concurrent));
    const uint64_t est = weight_bytes + slots * (ring_bytes_per_slot + scratch_per_slot) + (128ULL << 20);
    return std::min(est, fallback);
}

// The block input of one draft step. Slot 0 = anchor. Then the grammar-forced tokens (known, p = 1.0) as far as the
// block reaches. Then one predicted slot per suffix hint, positionally (hint[j] is the proposal for the j-th
// predicted slot). Every other slot is a mask. A token outside [0, vocab_size) stops the step.
struct XeDraftSlots {
    std::array<XeDraftSlotIn, kXeDraftMaxSlots> slot{};
    int n = 0;     // block_size
    int known = 0; // leading known slots, anchor included
    int hinted = 0;
};

inline XeDraftSlots build_xedraft_slots(const XeDraftConfig& cfg, int vocab_size, int32_t anchor_tok,
                                        std::span<const int32_t> forced, std::span<const int32_t> hint,
                                        int hint_match_len) {
    if (cfg.block_size < 2 || cfg.block_size > kXeDraftMaxSlots) {
        throw std::runtime_error("XeDraft slots: block_size " + std::to_string(cfg.block_size) + " outside [2, 16]");
    }
    if (cfg.hint_max_len < 1 || cfg.hint_max_len > kXeDraftMaxSlots) {
        throw std::runtime_error("XeDraft slots: hint_max_len outside [1, 16]");
    }
    auto check_tok = [&](int32_t t, const char* what) {
        if (t < 0 || t >= vocab_size) {
            throw std::runtime_error(std::string("XeDraft slots: ") + what + " token " + std::to_string(t) +
                                     " outside [0, " + std::to_string(vocab_size) + ")");
        }
    };
    if (hint_match_len < 0) throw std::runtime_error("XeDraft slots: negative hint match length");
    XeDraftSlots s;
    s.n = cfg.block_size;
    check_tok(anchor_tok, "anchor");
    s.slot[0].known_tok = anchor_tok;
    s.known = 1;
    for (const int32_t t : forced) {
        check_tok(t, "forced");
        if (s.known == s.n) break; // the grammar forces more than one block holds; the next step takes the rest
        s.slot[(size_t)s.known++].known_tok = t;
    }
    // hint_len_embed has `hint_max_len` buckets indexed [0, hint_max_len - 1].
    const uint8_t len = static_cast<uint8_t>(std::min(hint_match_len, cfg.hint_max_len - 1));
    for (const int32_t t : hint) {
        check_tok(t, "hint");
        const int i = s.known + s.hinted;
        if (i == s.n) break;
        s.slot[(size_t)i].hint_tok = t;
        s.slot[(size_t)i].hint_len = len;
        ++s.hinted;
    }
    return s;
}

// The compact head read in place from the target's lm_head: compact index c reads target row vocab_map[c]. Under
// TP each rank holds rows [vocab_start, vocab_end) and serves the compact indices that land there (rank-local
// top-k, then the merge the verify head already uses). No head copy exists, so the drafter adds 0 bytes of weight
// VRAM; copied_head_bytes is what a copy of this rank's rows would have cost.
struct InPlaceHeadGatherPlan {
    int target_vocab = 0;
    int vocab_start = 0, vocab_end = 0;
    std::vector<int32_t> local_row; // [compact]: row inside this rank's shard, or -1 (another rank's)
    std::vector<int32_t> owned;     // compact indices this rank serves, ascending
    uint64_t row_bytes = 0;         // one lm_head row: hidden * bytes per weight + per-row scale bytes
    uint64_t copied_head_bytes = 0; // owned.size() * row_bytes
    uint64_t unique_16row_blocks = 0; // distinct 16-row DPAS weight blocks touched in this shard
    double read_amplification = 1.0;  // (unique_16row_blocks * 16) / owned.size(); >1.25x signals scattered map
    static constexpr uint64_t extra_weight_bytes = 0;

    // Every compact index this rank serves reads exactly its mapped target row, and no other index is served.
    bool remap_exact(std::span<const int32_t> vocab_map) const {
        if (vocab_map.size() != local_row.size()) return false;
        size_t o = 0;
        for (size_t c = 0; c < vocab_map.size(); ++c) {
            const bool mine = vocab_map[c] >= vocab_start && vocab_map[c] < vocab_end;
            if (mine != (local_row[c] >= 0)) return false;
            if (!mine) continue;
            if (vocab_start + local_row[c] != vocab_map[c]) return false;
            if (o >= owned.size() || owned[o++] != static_cast<int32_t>(c)) return false;
        }
        return o == owned.size();
    }
};

inline InPlaceHeadGatherPlan plan_in_place_head(const XeDraftConfig& cfg, std::span<const int32_t> vocab_map,
                                                int target_vocab, int vocab_start, int vocab_end, int hidden,
                                                int weight_bytes, int row_scale_bytes,
                                                double max_read_amp = 0.0) {
    auto fail = [](const std::string& why) {
        throw std::runtime_error("XeDraft in-place head: " + why + " (fail-closed)");
    };
    if (!cfg.in_place_lm_head) fail("config does not declare in_place_lm_head");
    if (vocab_map.size() != static_cast<size_t>(cfg.compact_vocab_size)) {
        fail("vocab map holds " + std::to_string(vocab_map.size()) + " ids, compact_vocab_size is " +
             std::to_string(cfg.compact_vocab_size));
    }
    if (target_vocab < 1 || cfg.compact_vocab_size > target_vocab) fail("compact vocab larger than the target vocab");
    if (vocab_start < 0 || vocab_start >= vocab_end || vocab_end > target_vocab) {
        fail("shard [" + std::to_string(vocab_start) + ", " + std::to_string(vocab_end) + ") outside [0, " +
             std::to_string(target_vocab) + ")");
    }
    if (hidden < 1 || weight_bytes < 1 || row_scale_bytes < 0) fail("bad row geometry");
    InPlaceHeadGatherPlan p;
    p.target_vocab = target_vocab;
    p.vocab_start = vocab_start;
    p.vocab_end = vocab_end;
    p.local_row.assign(vocab_map.size(), -1);
    std::vector<uint8_t> seen(static_cast<size_t>(target_vocab), 0);
    for (size_t c = 0; c < vocab_map.size(); ++c) {
        const int32_t t = vocab_map[c];
        if (t < 0 || t >= target_vocab) fail("vocab map id " + std::to_string(t) + " outside the target vocab");
        if (seen[(size_t)t]++) fail("vocab map names target id " + std::to_string(t) + " twice");
        if (t < vocab_start || t >= vocab_end) continue;
        p.local_row[c] = t - vocab_start;
        p.owned.push_back(static_cast<int32_t>(c));
    }
    p.row_bytes = static_cast<uint64_t>(hidden) * static_cast<uint64_t>(weight_bytes) +
                  static_cast<uint64_t>(row_scale_bytes);
    p.copied_head_bytes = static_cast<uint64_t>(p.owned.size()) * p.row_bytes;
    // Xe2 INT8 DPAS target lm_head stores 16 vocab rows interleaved per 32 KB block; measure block amplification.
    const size_t shard_blocks = static_cast<size_t>((vocab_end - vocab_start + 15) / 16);
    std::vector<uint8_t> blk_hit(shard_blocks, 0);
    for (int32_t c : p.owned) {
        const size_t b = static_cast<size_t>(p.local_row[(size_t)c] / 16);
        if (!blk_hit[b]) {
            blk_hit[b] = 1;
            ++p.unique_16row_blocks;
        }
    }
    p.read_amplification = p.owned.empty() ? 1.0
                                           : (static_cast<double>(p.unique_16row_blocks) * 16.0) /
                                                 static_cast<double>(p.owned.size());
    if (max_read_amp > 0.0 && p.read_amplification > max_read_amp) {
        fail("vocab map 16-row block read amplification " + std::to_string(p.read_amplification) +
             "x exceeds limit " + std::to_string(max_read_amp) + "x (use a block-aligned vocab map)");
    }
    return p;
}

// Draft-tree shapes a GDN target verifies without state snapshots. Verify walks rows 0..n in order on one
// recurrent state S:
//   restart row  parent[i] == 0: S is reloaded from the committed state before the row
//   chain row    parent[i] == i - 1: S continues from row i - 1
//   leaf row     no children: computed from the current S, its update is not carried to the next row
// Node i must be one of these (parent[0] == -1 for the root). That rule alone still admits a leaf whose parent is
// not the node S currently holds (chain 1-2-3 with 3 a non-leaf, then leaf 4 under 1: S holds row 3, not row 1).
// So the validator also replays the walk and requires S to hold exactly parent[i] at every row i. depth and the
// ancestor mask must agree with parent. Anything else throws; a verify never guesses.
[[noreturn]] inline void gdn_tree_fail(int i, const std::string& why) {
    throw std::invalid_argument("GDN draft tree: node " + std::to_string(i) + " " + why + " (fail-closed)");
}

inline void validate_gdn_draft_tree(const DraftTree& t) {
    if (t.num_draft < 0 || t.num_draft >= kMaxDraftNodes) gdn_tree_fail(0, "num_draft outside [0, 15]");
    const int n = t.num_draft + 1;
    if (t.parent[0] != -1) gdn_tree_fail(0, "is the root and needs parent -1");
    if (t.depth[0] != 0 || t.mask[0] != 1u) gdn_tree_fail(0, "is the root and needs depth 0, mask 1");
    std::array<bool, kMaxDraftNodes> has_child{};
    for (int i = 1; i < n; ++i) {
        const int p = t.parent[(size_t)i];
        if (p < 0 || p >= i) gdn_tree_fail(i, "has parent " + std::to_string(p) + ", not an earlier node");
        has_child[(size_t)p] = true;
        if (t.tokens[(size_t)i] < 0) gdn_tree_fail(i, "has a negative token");
        if (t.depth[(size_t)i] != t.depth[(size_t)p] + 1) gdn_tree_fail(i, "depth disagrees with its parent");
        if (t.mask[(size_t)i] != (uint16_t)(t.mask[(size_t)p] | (1u << i))) gdn_tree_fail(i, "ancestor mask disagrees with its parent");
    }
    int holds = 0; // node whose post-row state S holds; 0 = committed state
    for (int i = 1; i < n; ++i) {
        const int p = t.parent[(size_t)i];
        const bool leaf = !has_child[(size_t)i];
        if (p != i - 1 && p != 0 && !leaf) gdn_tree_fail(i, "forks mid-chain and continues below the fork");
        if (p == 0) holds = 0; // restart row
        if (holds != p) {
            gdn_tree_fail(i, "needs the state after node " + std::to_string(p) + " but S holds node " +
                                 std::to_string(holds));
        }
        if (!leaf) holds = i;
    }
}

// Root-first path to `node` (root 0, ..., node), length depth[node] + 1. Node order is position order, so this is
// the K/V gather order of node's QSA row (keys at pos0 + depth) and, for the accepted node, the rows a ReplaySSM
// commit replays (replay_commit_rows with parent = tree.parent).
struct GdnTreePath {
    std::array<int, kMaxDraftNodes> rows{};
    int n = 0;
};

inline GdnTreePath gdn_tree_path(const DraftTree& t, int node) {
    if (node < 0 || node > t.num_draft) gdn_tree_fail(node, "is not in the tree");
    GdnTreePath path;
    path.n = t.depth[(size_t)node] + 1;
    for (int i = node, j = path.n - 1; j >= 0; --j) {
        if (i < 0) gdn_tree_fail(node, "has a broken parent chain");
        path.rows[(size_t)j] = i;
        i = t.parent[(size_t)i];
    }
    if (path.rows[0] != 0) gdn_tree_fail(node, "does not reach the root at its depth");
    return path;
}

} // namespace xe2
