// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure CPU host runtime helpers for native XeDraft (format_version = 1 & 2) drafters and DFlash tap parity dumps.
// Header-only with no Level-Zero dependency so both src/qwen4_dflash2.cpp / src/qwen4_model.cpp and CPU unit tests
// (tests/test_xedraft_loader_cpu.cpp) execute the exact same parsing, SHA-256 verification, slot embedding,
// open-key block attention masking, suffix matching, and low-rank DSpine injection math.

#include "dspine_b16.hpp"
#include "json_mini.hpp"
#include "qwen4_dflash2_config.hpp"
#include "sha256.hpp"
#include "xedraft_contract.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xe2 {

inline constexpr int kXeDraftSuffixCap = 4096;
inline constexpr int kXeDraftSuffixMaxN = 32;
inline constexpr int kXeDraftSuffixMaxCand = 64;
inline constexpr int kXeDraftMaxHints = 6;

[[noreturn]] inline void xedraft_fail(const std::string& why) {
    throw std::runtime_error("XeDraft (Qwen4): " + why + " (fail-closed)");
}

inline bool is_xedraft_config_json(const JsonVal& root) {
    return root.type == JsonVal::Object && root.has("xedraft_config");
}

// If draft_dir/config.json declares xedraft_config, returns the declared vocab_map_file (default dflash_vocab_map.i32).
// Returns empty string for non-XeDraft checkpoints or unreadable config.
inline std::string peek_xedraft_vocab_map_file(const std::string& draft_dir,
                                               const char* default_file = "dflash_vocab_map.i32") {
    if (draft_dir.empty()) return {};
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) return {};
    const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    try {
        const JsonVal root = JsonParser::parse(txt);
        if (!is_xedraft_config_json(root)) return {};
        const JsonVal& xc = root.at("xedraft_config");
        if (xc.type == JsonVal::Object && xc.has("vocab_map_file") &&
            xc.at("vocab_map_file").type == JsonVal::String && !xc.at("vocab_map_file").as_str().empty()) {
            return xc.at("vocab_map_file").as_str();
        }
        return default_file;
    } catch (...) {
        return {};
    }
}

// Strict boolean env switch XE_XEDRAFT_HINTS (default 1; only "0" or "1" accepted).
inline bool xedraft_hints_enabled() {
    const char* v = std::getenv("XE_XEDRAFT_HINTS");
    if (v == nullptr) return true;
    if (std::strcmp(v, "1") == 0) return true;
    if (std::strcmp(v, "0") == 0) return false;
    xedraft_fail(std::string("XE_XEDRAFT_HINTS must be 0 or 1 (got '") + v + "')");
}

// Strict integer env switch XE_XEDRAFT_PASSES (default 1; only "1" or "2" accepted).
inline int xedraft_passes() {
    const char* v = std::getenv("XE_XEDRAFT_PASSES");
    if (v == nullptr) return 1;
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "2") == 0) return 2;
    xedraft_fail(std::string("XE_XEDRAFT_PASSES must be 1 or 2 (got '") + v + "')");
}

// Strict parser for an XeDraft checkpoint config.json (format_version = 1 or 2).
// Delegates xedraft_config validation to parse_xedraft_config() and validates every top-level field fail-closed.
inline Q4DFlash2Config parse_qwen4_xedraft_config(const JsonVal& root, const Q4DFlash2TargetGeometry& tc,
                                                  XeDraftConfig& out_xe) {
    if (root.type != JsonVal::Object) xedraft_fail("config root must be a JSON object");

    auto xe_opt = parse_xedraft_config(root, "XeDraft (Qwen4)");
    if (!xe_opt.has_value()) xedraft_fail("config is missing xedraft_config");
    out_xe = std::move(*xe_opt);

    if (!root.has("architectures") || root.at("architectures").type != JsonVal::Array ||
        root.at("architectures").arr.size() != 1 || root.at("architectures").arr[0].type != JsonVal::String ||
        root.at("architectures").arr[0].as_str() != "XeDraftModel") {
        xedraft_fail("architectures must be [\"XeDraftModel\"]");
    }
    if (!root.has("model_type") || root.at("model_type").type != JsonVal::String ||
        root.at("model_type").as_str() != "xedraft") {
        xedraft_fail("model_type must be \"xedraft\"");
    }
    if (root.has("torch_dtype") && root.at("torch_dtype").type != JsonVal::Null) {
        if (root.at("torch_dtype").type != JsonVal::String || root.at("torch_dtype").as_str() != "bfloat16") {
            xedraft_fail("torch_dtype must be \"bfloat16\"");
        }
    }
    if (root.has("quantization_config") && root.at("quantization_config").type != JsonVal::Null) {
        xedraft_fail("quantized XeDraft checkpoints are not supported (BF16 only)");
    }

    auto req_int = [&](const char* k) -> int {
        if (!root.has(k) || !root.at(k).is_integral_number()) {
            xedraft_fail(std::string("config needs integer ") + k);
        }
        if (root.at(k).i64 < 0 || root.at(k).i64 > INT32_MAX) {
            xedraft_fail(std::string("config ") + k + " out of int32 range");
        }
        return static_cast<int>(root.at(k).i64);
    };
    auto req_num = [&](const char* k) -> double {
        if (!root.has(k) || root.at(k).type != JsonVal::Number) {
            xedraft_fail(std::string("config needs number ") + k);
        }
        return root.at(k).as_double();
    };

    Q4DFlash2Config cfg;
    cfg.hidden_size       = req_int("hidden_size");
    cfg.intermediate_size = req_int("intermediate_size");
    cfg.num_layers        = req_int("num_hidden_layers");
    cfg.num_heads         = req_int("num_attention_heads");
    cfg.num_kv_heads      = req_int("num_key_value_heads");
    cfg.head_dim          = req_int("head_dim");
    cfg.vocab_size        = req_int("vocab_size");
    cfg.rms_norm_eps      = static_cast<float>(req_num("rms_norm_eps"));
    cfg.rope_theta        = req_num("rope_theta");
    cfg.sliding_window    = (out_xe.context_window > 0) ? out_xe.context_window
                                                        : ((out_xe.format_version == 2) ? 2048 : 8192);
    cfg.is_causal         = true;
    cfg.block_size        = out_xe.block_size;
    cfg.mask_token_id     = 0;
    cfg.conv_group_size   = (out_xe.format_version == 2) ? out_xe.conv_group_size : 16;
    cfg.selector_rank     = 256;
    cfg.selector_top_k    = out_xe.selector_top_k;
    cfg.target_layer_ids  = out_xe.target_layer_ids;

    if (cfg.num_layers < 1) xedraft_fail("num_hidden_layers must be >= 1");
    if (cfg.hidden_size != tc.hidden_size) xedraft_fail("hidden_size != target hidden_size");
    if (cfg.vocab_size != tc.vocab_size) xedraft_fail("vocab_size != target vocab_size");
    if (out_xe.target_vocab_size > 0 && out_xe.target_vocab_size != tc.vocab_size) {
        xedraft_fail("xedraft_config.target_vocab_size != target vocab_size");
    }
    if (out_xe.num_target_layers > 0 && out_xe.num_target_layers != tc.num_layers) {
        xedraft_fail("xedraft_config.num_target_layers != target num_layers");
    }
    if (cfg.head_dim != 128) xedraft_fail("only head_dim=128 is supported");
    if (cfg.num_heads <= 0 || cfg.num_kv_heads <= 0 || cfg.num_heads % cfg.num_kv_heads != 0 ||
        cfg.num_heads / cfg.num_kv_heads > 16) {
        xedraft_fail("need num_attention_heads % num_key_value_heads == 0 and GQA group <= 16");
    }
    if (cfg.hidden_size % 128 != 0 || cfg.intermediate_size % 128 != 0) {
        xedraft_fail("hidden_size and intermediate_size must be multiples of 128");
    }
    if (out_xe.format_version == 1) {
        if (out_xe.injection_rank > cfg.hidden_size) {
            xedraft_fail("injection_rank > hidden_size");
        }
    } else {
        if (cfg.conv_group_size <= 0 || (cfg.hidden_size % cfg.conv_group_size) != 0) {
            xedraft_fail("conv_group_size must divide hidden_size");
        }
    }
    if (out_xe.compact_vocab_size > cfg.vocab_size) {
        xedraft_fail("compact_vocab_size > vocab_size");
    }
    if (!(cfg.rms_norm_eps > 0.0f) || !(cfg.rope_theta > 0.0)) {
        xedraft_fail("rms_norm_eps and rope_theta must be positive");
    }
    if (tc.max_decode_batch < 2) {
        xedraft_fail("target max_decode_batch " + std::to_string(tc.max_decode_batch) + " must be >= 2");
    }
    if (cfg.sliding_window < 1) xedraft_fail("context_window must be >= 1");
    if (cfg.target_layer_ids.empty() || cfg.target_layer_ids.size() > 8) {
        xedraft_fail("target_layer_ids must have 1..8 entries");
    }
    for (int L : cfg.target_layer_ids) {
        if (L < 0 || L + 1 >= tc.num_layers) {
            xedraft_fail("target layer " + std::to_string(L) + " has no layer L+1 to tap");
        }
    }
    if (!out_xe.vocab_map_sha256.empty()) {
        for (char c : out_xe.vocab_map_sha256) {
            if (!std::isxdigit(static_cast<unsigned char>(c))) {
                xedraft_fail("vocab_map_sha256 contains non-hex characters");
            }
        }
    }
    return cfg;
}

// Loads raw little-endian int32 vocab map for XeDraft, verifies SHA-256 against xedraft_config.vocab_map_sha256
// when present, and checks exact length == compact_vocab_size, bounds [0, target_vocab), and uniqueness.
inline std::vector<int> verify_xedraft_vocab_map_file(const std::string& path, const XeDraftConfig& xe_cfg,
                                                      int target_vocab) {
    if (target_vocab <= 0) xedraft_fail("target_vocab must be positive");
    if (path.empty()) xedraft_fail("missing vocab map file (expected dflash_vocab_map.i32)");
    std::ifstream f(path, std::ios::binary);
    if (!f) xedraft_fail("cannot open vocab map " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff bytes = f.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) {
        xedraft_fail("vocab map " + path + " has invalid byte length " + std::to_string(static_cast<long long>(bytes)));
    }
    f.seekg(0);
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    if (!f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes))) {
        xedraft_fail("cannot read vocab map " + path);
    }
    if (!xe_cfg.vocab_map_sha256.empty()) {
        const std::string got = sha256_hex(sha256_bytes(std::span<const uint8_t>(raw.data(), raw.size())));
        std::string want = xe_cfg.vocab_map_sha256;
        for (char& c : want) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (got != want) {
            xedraft_fail("vocab map SHA-256 mismatch on " + path + " (got " + got + ", expected " + want + ")");
        }
    }
    const int n = static_cast<int>(bytes / 4);
    if (n != xe_cfg.compact_vocab_size) {
        xedraft_fail("vocab map " + path + " has " + std::to_string(n) + " ids, expected compact_vocab_size " +
                     std::to_string(xe_cfg.compact_vocab_size));
    }
    std::vector<int> ids(static_cast<size_t>(n));
    std::vector<uint8_t> seen(static_cast<size_t>(target_vocab), 0);
    for (int i = 0; i < n; ++i) {
        const uint8_t* p = raw.data() + static_cast<size_t>(i) * 4;
        const uint32_t u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        const int32_t id = static_cast<int32_t>(u);
        if (id < 0 || id >= target_vocab) {
            xedraft_fail("vocab map id " + std::to_string(id) + " at index " + std::to_string(i) +
                         " outside [0, " + std::to_string(target_vocab) + ")");
        }
        if (seen[static_cast<size_t>(id)]++) {
            xedraft_fail("vocab map id " + std::to_string(id) + " duplicated at index " + std::to_string(i));
        }
        ids[static_cast<size_t>(i)] = id;
    }
    return ids;
}

// Host mirror of q4df_xmx_open_key_mask in kernels/qwen4_dflash2.cl.
// Returns a B-bit mask of query rows r in [0, B) permitted to attend key u of the union key list
// ([max(0, anchor_pos - window), anchor_pos) context keys, followed by block keys 0..B-1).
// Known and hint keys have bit j set in open_mask (bidirectional to all rows); mask keys remain causal (r >= j).
// When open_mask == 1u (anchor-only), identical to standard causal block attention.
constexpr uint32_t xedraft_open_key_mask(int u, int n_ctx_union, int n_tot_union, int B, uint32_t open_mask) {
    if (u >= n_tot_union || B <= 0) return 0u;
    const uint32_t all_rows = (B >= 16) ? 0xFFFFu : ((1u << B) - 1u);
    if (u < n_ctx_union) return all_rows;
    const int j = u - n_ctx_union;
    if ((open_mask >> j) & 1u) return all_rows;
    return all_rows & ~((1u << j) - 1u);
}

// Builds BF16 [B, H] block slot embeddings on host and returns the open_key_mask bitmask (bit i = 1 iff known or hint).
// Matches XeDraftModel.slot_embed (v1, slot_pos_embed == nullptr) and XeDraftV2Model.slot_embed (v2, slot_pos_embed != nullptr):
//   known_tok >= 0: embed_tokens[known_tok] (exact; slot_pos_embed is NEVER added to known anchor/prefix slots)
//   hint_tok  >= 0: base = bf16(bf16(embed_tokens[hint_tok] * hint_gate) + hint_len_embed[min(hint_len, hint_max_len - 1)])
//                   dst  = slot_pos_embed ? bf16(base + slot_pos_embed[i]) : base
//   mask:           dst  = slot_pos_embed ? bf16(mask_embed + slot_pos_embed[i]) : mask_embed
inline uint32_t xedraft_fill_slot_embeddings(const XeDraftSlots& slots, int B, const uint16_t* embed_tokens,
                                             const uint16_t* hint_gate, const uint16_t* hint_len_embed,
                                             const uint16_t* mask_embed, int H, int V, int hint_max_len,
                                             uint16_t* out_blk_emb, const uint16_t* slot_pos_embed = nullptr,
                                             const uint16_t* precomputed_mask_pos = nullptr) {
    if (B < 1 || B > kXeDraftMaxSlots || B > slots.n) xedraft_fail("slot embed B out of range");
    if (H <= 0 || V <= 0 || hint_max_len < 1) xedraft_fail("slot embed geometry invalid");
    if (!embed_tokens || !hint_gate || !hint_len_embed || !mask_embed || !out_blk_emb) {
        xedraft_fail("slot embed null pointer");
    }
    if (slots.slot[0].known_tok < 0) xedraft_fail("slot 0 must be a known anchor token");

    uint32_t open_mask = 0u;
    for (int i = 0; i < B; ++i) {
        const XeDraftSlotIn& s = slots.slot[static_cast<size_t>(i)];
        if (s.known_tok >= 0 && s.hint_tok >= 0) {
            xedraft_fail("slot " + std::to_string(i) + " cannot be both known and hinted");
        }
        uint16_t* dst = out_blk_emb + static_cast<size_t>(i) * static_cast<size_t>(H);
        const uint16_t* pos_row =
            slot_pos_embed ? (slot_pos_embed + static_cast<size_t>(i) * static_cast<size_t>(H)) : nullptr;
        if (s.known_tok >= 0) {
            if (s.known_tok >= V) xedraft_fail("known_tok out of vocab range");
            const uint16_t* src = embed_tokens + static_cast<size_t>(s.known_tok) * static_cast<size_t>(H);
            std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(uint16_t));
            open_mask |= (1u << i);
        } else if (s.hint_tok >= 0) {
            if (s.hint_tok >= V) xedraft_fail("hint_tok out of vocab range");
            const int bucket = std::min(static_cast<int>(s.hint_len), hint_max_len - 1);
            const uint16_t* emb = embed_tokens + static_cast<size_t>(s.hint_tok) * static_cast<size_t>(H);
            const uint16_t* len_row = hint_len_embed + static_cast<size_t>(bucket) * static_cast<size_t>(H);
            for (int c = 0; c < H; ++c) {
                const uint16_t prod = dspine_f32_to_bf16(dspine_bf16(emb[c]) * dspine_bf16(hint_gate[c]));
                const uint16_t base = dspine_f32_to_bf16(dspine_bf16(prod) + dspine_bf16(len_row[c]));
                dst[c] = pos_row ? dspine_f32_to_bf16(dspine_bf16(base) + dspine_bf16(pos_row[c])) : base;
            }
            open_mask |= (1u << i);
        } else if (precomputed_mask_pos) {
            std::memcpy(dst, precomputed_mask_pos + static_cast<size_t>(i) * static_cast<size_t>(H),
                        static_cast<size_t>(H) * sizeof(uint16_t));
        } else if (pos_row) {
            for (int c = 0; c < H; ++c) {
                dst[c] = dspine_f32_to_bf16(dspine_bf16(mask_embed[c]) + dspine_bf16(pos_row[c]));
            }
        } else {
            std::memcpy(dst, mask_embed, static_cast<size_t>(H) * sizeof(uint16_t));
        }
    }
    return open_mask;
}

// Ring buffer of the last kXeDraftSuffixCap (4096) committed tokens, implementing exact longest-suffix matching
// (max_n = 32, max_cand = 64, most recent wins ties), bit-exact with tools/xedraft/train_xedraft.py:suffix_match.
struct XeDraftSuffixMatch {
    int match_len = 0; // longest matched suffix length (0 if no match)
    int end_idx = -1;  // index in current history [0, size-1) where the earlier match ended (-1 if none)
};

class XeDraftSuffixHistory {
public:
    void clear() {
        head_ = 0;
        size_ = 0;
    }

    int size() const { return size_; }

    int32_t at(int idx) const {
        const int pos = (head_ + idx) & (kXeDraftSuffixCap - 1);
        return ring_[static_cast<size_t>(pos)];
    }

    void push(int32_t tok) {
        if (size_ < kXeDraftSuffixCap) {
            const int pos = (head_ + size_) & (kXeDraftSuffixCap - 1);
            ring_[static_cast<size_t>(pos)] = tok;
            ++size_;
        } else {
            ring_[static_cast<size_t>(head_)] = tok;
            head_ = (head_ + 1) & (kXeDraftSuffixCap - 1);
        }
    }

    void push(const int* ids, int n) {
        if (!ids || n <= 0) return;
        const int skip = (n > kXeDraftSuffixCap) ? (n - kXeDraftSuffixCap) : 0;
        for (int i = skip; i < n; ++i) push(ids[i]);
    }

    // Exact mirror of train_xedraft.py:suffix_match(seq, a = total - 1, max_n = 32, max_cand = 64)
    // over the virtual sequence [committed history ..., pending[0 .. pending.size()-1]] without mutating history.
    XeDraftSuffixMatch match_latest_with_suffix(std::span<const int32_t> pending, int max_n = kXeDraftSuffixMaxN,
                                                int max_cand = kXeDraftSuffixMaxCand) const {
        const int p_len = static_cast<int>(pending.size());
        const int total = size_ + p_len;
        if (total < 2 || max_n < 1 || max_cand < 1) return {};
        auto get_at = [&](int i) -> int32_t {
            return (i < size_) ? at(i) : pending[static_cast<size_t>(i - size_)];
        };
        const int a = total - 1;
        const int32_t anchor = get_at(a);
        int best_n = 0;
        int best_e = -1;
        int seen = 0;
        for (int e = a - 1; e >= 0 && seen < max_cand; --e) {
            if (get_at(e) != anchor) continue;
            ++seen;
            int n = 1;
            while (n < max_n && e - n >= 0 && get_at(e - n) == get_at(a - n)) ++n;
            if (n > best_n) {
                best_n = n;
                best_e = e;
            }
        }
        return {best_n, best_e};
    }

    XeDraftSuffixMatch match_latest(int max_n = kXeDraftSuffixMaxN, int max_cand = kXeDraftSuffixMaxCand) const {
        return match_latest_with_suffix({}, max_n, max_cand);
    }

    // Collects positional suffix hints over [committed history ..., pending] for free slots starting at
    // `known_count` up to `K` (at most max_hints), without mutating committed history.
    // Slot j receives virtual_at(e + j) when e + j <= a, matching train_xedraft.py:BlockSampler.slots.
    // min_match_len = 2 filters noisy 1-token matches for XeDraft v2 while keeping min_match_len = 1 for v1 parity.
    void collect_hints_with_suffix(std::span<const int32_t> pending, int K, int known_count, int max_hints,
                                   std::vector<int32_t>& hints_out, int& match_len_out,
                                   int min_match_len = 1) const {
        hints_out.clear();
        match_len_out = 0;
        if (K < known_count || max_hints <= 0) return;
        const XeDraftSuffixMatch m = match_latest_with_suffix(pending);
        if (m.end_idx < 0 || m.match_len < std::max(1, min_match_len)) return;
        const int p_len = static_cast<int>(pending.size());
        const int a = size_ + p_len - 1;
        auto get_at = [&](int i) -> int32_t {
            return (i < size_) ? at(i) : pending[static_cast<size_t>(i - size_)];
        };
        match_len_out = m.match_len;
        const int limit = std::min(K, known_count + max_hints - 1);
        for (int j = known_count; j <= limit; ++j) {
            if (m.end_idx + j > a) break;
            hints_out.push_back(get_at(m.end_idx + j));
        }
    }

    void collect_hints(int K, int known_count, int max_hints, std::vector<int32_t>& hints_out,
                       int& match_len_out, int min_match_len = 1) const {
        collect_hints_with_suffix({}, K, known_count, max_hints, hints_out, match_len_out, min_match_len);
    }

private:
    static_assert((kXeDraftSuffixCap & (kXeDraftSuffixCap - 1)) == 0, "ring capacity must be power of 2");
    std::array<int32_t, kXeDraftSuffixCap> ring_{};
    int head_ = 0;
    int size_ = 0;
};

// CPU reference for XeDraft low-rank DSpine injection:
//   row 0:   h_out[0] = bf16(h_attn[0] + mlp_out[0])
//   row i>0: h_out[i] = bf16(h_attn[i] + mlp_out[i] + gate * (U @ (V @ h_in[i - 1])))
// V: [r, H] BF16, U: [H, r] BF16, gate: [H] BF16, h_in/h_attn/mlp_out/h_out: [B, H] BF16.
inline void xedraft_low_rank_inject_cpu(const uint16_t* h_in, const uint16_t* h_attn, const uint16_t* mlp_out,
                                        const uint16_t* w_down, const uint16_t* w_up, const uint16_t* gate,
                                        uint16_t* h_out, int B, int H, int r) {
    if (B < 1 || H < 1 || r < 1) xedraft_fail("low_rank_inject_cpu invalid shape");
    std::vector<uint16_t> mid(static_cast<size_t>(std::max(0, B - 1)) * static_cast<size_t>(r));
    std::vector<uint16_t> up(static_cast<size_t>(std::max(0, B - 1)) * static_cast<size_t>(H));
    for (int i = 0; i < B - 1; ++i) {
        const uint16_t* x = h_in + static_cast<size_t>(i) * static_cast<size_t>(H);
        uint16_t* m = mid.data() + static_cast<size_t>(i) * static_cast<size_t>(r);
        for (int k = 0; k < r; ++k) {
            const uint16_t* vr = w_down + static_cast<size_t>(k) * static_cast<size_t>(H);
            float acc = 0.0f;
            for (int c = 0; c < H; ++c) acc += dspine_bf16(x[c]) * dspine_bf16(vr[c]);
            m[k] = dspine_f32_to_bf16(acc);
        }
        uint16_t* u = up.data() + static_cast<size_t>(i) * static_cast<size_t>(H);
        for (int c = 0; c < H; ++c) {
            const uint16_t* ur = w_up + static_cast<size_t>(c) * static_cast<size_t>(r);
            float acc = 0.0f;
            for (int k = 0; k < r; ++k) acc += dspine_bf16(m[k]) * dspine_bf16(ur[k]);
            u[c] = dspine_f32_to_bf16(acc);
        }
    }
    for (int i = 0; i < B; ++i) {
        const uint16_t* ha = h_attn + static_cast<size_t>(i) * static_cast<size_t>(H);
        const uint16_t* mo = mlp_out + static_cast<size_t>(i) * static_cast<size_t>(H);
        uint16_t* ho = h_out + static_cast<size_t>(i) * static_cast<size_t>(H);
        const uint16_t* src = (i >= 1) ? (up.data() + static_cast<size_t>(i - 1) * static_cast<size_t>(H)) : nullptr;
        for (int c = 0; c < H; ++c) {
            ho[c] = dspine_inj_residual(ha[c], mo[c], gate[c], src ? src[c] : 0u, i >= 1);
        }
    }
}

// =========================================================================
// Binary tap parity dump format (XETP v1) for XE_DUMP_DFLASH_TAPS=<path>.
// Little-endian header (24 B) + int32 layer_ids[n_taps] + int32 input_ids[m_dump]
// + int32 argmax_ids[m_dump] + float32 taps[n_taps][m_dump][hidden_size].
// =========================================================================
struct XeTapDumpHeader {
    char magic[4] = {'X', 'E', 'T', 'P'};
    uint32_t version = 1;
    uint32_t n_taps = 0;
    uint32_t m_dump = 0;
    uint32_t hidden_size = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(XeTapDumpHeader) == 24, "XeTapDumpHeader must be 24 bytes");

inline void write_dflash_tap_dump(const std::string& path, const std::vector<int>& layer_ids,
                                  const std::vector<int>& input_ids, const std::vector<int>& argmax_ids,
                                  const std::vector<float>& taps_f32, int hidden_size) {
    if (path.empty()) xedraft_fail("tap dump path is empty");
    const size_t n_taps = layer_ids.size();
    const size_t m_dump = input_ids.size();
    if (n_taps == 0 || m_dump == 0 || hidden_size <= 0) xedraft_fail("tap dump empty dimensions");
    if (argmax_ids.size() != m_dump) xedraft_fail("tap dump argmax_ids length mismatch");
    if (taps_f32.size() != n_taps * m_dump * static_cast<size_t>(hidden_size)) {
        xedraft_fail("tap dump taps_f32 element count mismatch");
    }
    XeTapDumpHeader hdr;
    hdr.n_taps = static_cast<uint32_t>(n_taps);
    hdr.m_dump = static_cast<uint32_t>(m_dump);
    hdr.hidden_size = static_cast<uint32_t>(hidden_size);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("XE_DUMP_DFLASH_TAPS: cannot open " + path + " for write");
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(layer_ids.data()), static_cast<std::streamsize>(n_taps * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(input_ids.data()), static_cast<std::streamsize>(m_dump * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(argmax_ids.data()), static_cast<std::streamsize>(m_dump * sizeof(int32_t)));
    ofs.write(reinterpret_cast<const char*>(taps_f32.data()), static_cast<std::streamsize>(taps_f32.size() * sizeof(float)));
    if (!ofs) throw std::runtime_error("XE_DUMP_DFLASH_TAPS: write failed on " + path);
}

struct XeTapDumpData {
    XeTapDumpHeader hdr;
    std::vector<int32_t> layer_ids;
    std::vector<int32_t> input_ids;
    std::vector<int32_t> argmax_ids;
    std::vector<float> taps_f32;
};

inline XeTapDumpData read_dflash_tap_dump(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) xedraft_fail("cannot open tap dump " + path);
    XeTapDumpData d;
    if (!ifs.read(reinterpret_cast<char*>(&d.hdr), sizeof(d.hdr))) xedraft_fail("truncated tap dump header");
    if (std::memcmp(d.hdr.magic, "XETP", 4) != 0 || d.hdr.version != 1) {
        xedraft_fail("bad tap dump magic or version");
    }
    if (d.hdr.n_taps == 0 || d.hdr.m_dump == 0 || d.hdr.hidden_size == 0) {
        xedraft_fail("invalid zero dimension in tap dump");
    }
    d.layer_ids.resize(d.hdr.n_taps);
    d.input_ids.resize(d.hdr.m_dump);
    d.argmax_ids.resize(d.hdr.m_dump);
    d.taps_f32.resize(static_cast<size_t>(d.hdr.n_taps) * d.hdr.m_dump * d.hdr.hidden_size);
    ifs.read(reinterpret_cast<char*>(d.layer_ids.data()), static_cast<std::streamsize>(d.layer_ids.size() * sizeof(int32_t)));
    ifs.read(reinterpret_cast<char*>(d.input_ids.data()), static_cast<std::streamsize>(d.input_ids.size() * sizeof(int32_t)));
    ifs.read(reinterpret_cast<char*>(d.argmax_ids.data()), static_cast<std::streamsize>(d.argmax_ids.size() * sizeof(int32_t)));
    ifs.read(reinterpret_cast<char*>(d.taps_f32.data()), static_cast<std::streamsize>(d.taps_f32.size() * sizeof(float)));
    if (!ifs) xedraft_fail("truncated tap dump payload");
    return d;
}

} // namespace xe2
