// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "batched_spec_draft.hpp"
#include "dspine_b16.hpp"
#include "json_mini.hpp"
#include "qwen4_adaptive_k.hpp"
#include "qwen4_dflash2_config.hpp"
#include "qwen4_dflash2_tp.hpp"
#include "qwen4_model.hpp"
#include "sampler.hpp"
#include "xedraft_ar32.hpp"
#include "xedraft_runtime.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// DFlash-2 block drafter for Qwen4 / Qwen3.8-Flash-Next (DFlash2DraftModel, BF16, 5 layers).
// Context: the HC-mixed attention input of target layer L+1 for each target layer L (feat_tap=1), captured by
// Qwen4Engine::enable_dflash_taps. By default the drafter runs on TP rank 0 only (zero cross-GPU traffic).
// XE_DFLASH_TP=1 with --tp 2 (opt-in) splits it across both GPUs: column-parallel Q|K|V and gate|up,
// row-parallel o_proj and down_proj with a drafter-private all-reduce after each, half the KV rings and half
// the draft head per GPU, and the CandidateSelector codebooks in host RAM.

struct Q4DFW4 {
    void* words = nullptr;
    void* scales = nullptr;
};

struct Q4DFlash2Layer {
    void* input_layernorm = nullptr;          // BF16 [H] (plain w)
    void* post_attention_layernorm = nullptr; // BF16 [H] (plain w)
    void* q_norm = nullptr;                   // BF16 [128] (plain w)
    void* k_norm = nullptr;                   // BF16 [128] (plain w)
    void* attn_base_kernel = nullptr;         // BF16 [2, 2, H]
    void* mlp_base_kernel = nullptr;          // BF16 [2, 2, H]
    void* attn_conv_proj = nullptr;           // BF16 [4G, H]
    void* mlp_conv_proj = nullptr;            // BF16 [4G, H]
    // Shapes are per GPU: Hq, Hkv and I are halved on each rank when XE_DFLASH_TP=1.
    void* qkv_proj = nullptr;                 // BF16 [(Hq + 2 Hkv) * 128, H]; rows from Hq*128 on = context K|V projection
    void* o_proj = nullptr;                   // BF16 [H, Hq * 128]
    void* gate_up = nullptr;                  // BF16 [2 I, H]
    void* down = nullptr;                     // BF16 [H, I]
    // Default propose path: row-wise INT8 (bits = 8, VNNI). o_proj, gate_up and down then exist only here;
    // qkv_proj keeps its BF16 rows for prefill / BF16 ingest_context. kv_i8 is a zero-copy view of qkv_i8's K|V rows.
    // XE_DFLASH_BF16=1 leaves these empty.
    Q4Linear qkv_i8, kv_i8, o_i8, gate_up_i8, down_i8;
    Q4DFW4 qkv_w4, kv_w4, o_w4, gate_up_w4, down_w4;
    void* k_cache = nullptr;                  // BF16 [ring_cap, Hkv, 128]; INT8 with XE_DF_KV_INT8=1
    void* v_cache = nullptr;                  // BF16 [ring_cap, Hkv, 128]; INT8 with XE_DF_KV_INT8=1
    void* k_scale = nullptr;                  // FP32 [ring_cap, Hkv] (XE_DF_KV_INT8=1)
    void* v_scale = nullptr;                  // FP32 [ring_cap, Hkv] (XE_DF_KV_INT8=1)
    void* inj_gate = nullptr;                 // BF16 [H] (dspine_config or XeDraft)
    void* inj_down = nullptr;                 // BF16 [r, H] (XeDraft low-rank DSpine injection)
    void* inj_up = nullptr;                   // BF16 [H, r] (XeDraft low-rank DSpine injection)
    Q4Linear inj_down_i8, inj_up_i8;          // INT8 VNNI (XeDraft; inj_up_i8 when r % 64 == 0)
    void* blk_k_save = nullptr;               // BF16 [8, Hkv, 128] (2-block chained DFlash-2 only)
    void* blk_v_save = nullptr;               // BF16 [8, Hkv, 128] (2-block chained DFlash-2 only)
};

// Sidecar picked up by `--dflash-vocab-map auto` (or when the flag is omitted and this file is present).
// Startup does not rank tokens. tools/build_dflash_vocab_map.py writes this file.
inline constexpr const char kDflashVocabMapFile[] = "dflash_vocab_map.i32";

// Host table for the compact INT8 draft head. slot_id[row] is the token id dflash2_remap_ids reads.
// fixed rows are a prefix of `mapped` (n_prefix == 0 keeps the whole file). The ring is seeded from the
// rest of `mapped` first, then from the smallest ids still outside the head.
struct DflashCompactState {
    int vocab = 0;
    int static_n = 0;
    int ring_n = 0;
    int lru_old = -1;
    int lru_new = -1;
    std::vector<int> slot_id;
    std::vector<int> id_slot;
    std::vector<int> ring_init;
    std::vector<int> lru_older;
    std::vector<int> lru_newer;
    std::vector<char> ring_dirty;
};

[[noreturn]] inline void dflash_vocab_fail(const std::string& why) {
    throw std::runtime_error("DFlash2 (Qwen4): " + why + " (fail-closed)");
}

// Raw little-endian int32 ids, most useful first. The whole file is checked: length, alignment,
// range, and duplicates. A duplicate or out-of-range id past the prefix the head keeps is still rejected.
inline std::vector<int> load_dflash_vocab_map(const std::string& path, int vocab) {
    if (vocab <= 0) dflash_vocab_fail("vocabulary must be positive");
    std::ifstream f(path, std::ios::binary);
    if (!f) dflash_vocab_fail("cannot open --dflash-vocab-map " + path);
    f.seekg(0, std::ios::end);
    const std::streamoff bytes = f.tellg();
    const std::streamoff max_bytes = static_cast<std::streamoff>(vocab) * 4;
    if (bytes <= 0 || (bytes % 4) != 0 || bytes > max_bytes) {
        dflash_vocab_fail("--dflash-vocab-map must hold 1 .. " + std::to_string(vocab) +
                          " raw little-endian int32 ids (" + path + " has " +
                          std::to_string(static_cast<long long>(bytes)) + " bytes)");
    }
    f.seekg(0);
    std::vector<unsigned char> raw(static_cast<size_t>(bytes));
    if (!f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes))) {
        dflash_vocab_fail("cannot read --dflash-vocab-map " + path);
    }
    const int n = static_cast<int>(bytes / 4);
    std::vector<int> ids(static_cast<size_t>(n));
    std::vector<int> at(static_cast<size_t>(vocab), -1);
    for (int i = 0; i < n; ++i) {
        const unsigned char* p = raw.data() + static_cast<size_t>(i) * 4;
        const uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        const int id = static_cast<int32_t>(u);
        if (id < 0 || id >= vocab) {
            dflash_vocab_fail("vocab map id " + std::to_string(id) + " at index " + std::to_string(i) +
                              " is outside [0, V)");
        }
        if (at[static_cast<size_t>(id)] != -1) {
            dflash_vocab_fail("vocab map id " + std::to_string(id) + " repeats at indices " +
                              std::to_string(at[static_cast<size_t>(id)]) + " and " + std::to_string(i));
        }
        at[static_cast<size_t>(id)] = i;
        ids[static_cast<size_t>(i)] = id;
    }
    return ids;
}

inline void dflash_compact_lru_reset(DflashCompactState& st) {
    const int n = st.ring_n;
    st.lru_older.resize(static_cast<size_t>(n));
    st.lru_newer.resize(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) {
        st.lru_older[static_cast<size_t>(r)] = (r + 1 < n) ? r + 1 : -1;
        st.lru_newer[static_cast<size_t>(r)] = r - 1;
    }
    st.lru_old = n - 1;
    st.lru_new = n > 0 ? 0 : -1;
}

inline void dflash_compact_lru_touch(DflashCompactState& st, int r) {
    if (r == st.lru_new) return;
    const int older = st.lru_older[static_cast<size_t>(r)];
    const int newer = st.lru_newer[static_cast<size_t>(r)];
    if (older != -1) st.lru_newer[static_cast<size_t>(older)] = newer;
    else st.lru_old = newer;
    st.lru_older[static_cast<size_t>(newer)] = older;
    st.lru_older[static_cast<size_t>(r)] = st.lru_new;
    st.lru_newer[static_cast<size_t>(r)] = -1;
    st.lru_newer[static_cast<size_t>(st.lru_new)] = r;
    st.lru_new = r;
}

// n_prefix == 0 keeps every id in `mapped` as a fixed row. n_prefix > 0 keeps that prefix and may
// seed the ring from the ids that follow it.
inline DflashCompactState make_dflash_compact_state(const std::vector<int>& mapped, int n_prefix, int ring_n, int vocab) {
    if (vocab <= 0) dflash_vocab_fail("vocabulary must be positive");
    if (ring_n < 0 || ring_n > 4096) dflash_vocab_fail("XE_DFLASH_COMPACT_RING must be an integer in [0, 4096]");
    if (n_prefix < 0 || n_prefix > static_cast<int>(mapped.size())) {
        dflash_vocab_fail("XE_DFLASH_COMPACT_V=" + std::to_string(n_prefix) + " exceeds the " +
                          std::to_string(mapped.size()) + " ids in --dflash-vocab-map");
    }
    const int static_n = n_prefix > 0 ? n_prefix : static_cast<int>(mapped.size());
    if (static_n < 16) dflash_vocab_fail("the compact draft head needs at least 16 fixed ids");
    if (static_cast<int64_t>(static_n) + ring_n > vocab) {
        dflash_vocab_fail("XE_DFLASH_COMPACT_V + XE_DFLASH_COMPACT_RING exceed the vocabulary");
    }
    std::vector<int> seen(static_cast<size_t>(vocab), -1);
    for (int i = 0; i < static_cast<int>(mapped.size()); ++i) {
        const int id = mapped[static_cast<size_t>(i)];
        if (id < 0 || id >= vocab) {
            dflash_vocab_fail("vocab map id " + std::to_string(id) + " at index " + std::to_string(i) +
                              " is outside [0, V)");
        }
        if (seen[static_cast<size_t>(id)] != -1) {
            dflash_vocab_fail("vocab map id " + std::to_string(id) + " repeats at indices " +
                              std::to_string(seen[static_cast<size_t>(id)]) + " and " + std::to_string(i));
        }
        seen[static_cast<size_t>(id)] = i;
    }

    DflashCompactState st;
    st.vocab = vocab;
    st.static_n = static_n;
    st.ring_n = ring_n;
    st.slot_id.assign(static_cast<size_t>(static_n + ring_n), 0);
    st.id_slot.assign(static_cast<size_t>(vocab), -1);
    std::vector<char> taken(static_cast<size_t>(vocab), 0);
    for (int s = 0; s < static_n; ++s) {
        const int id = mapped[static_cast<size_t>(s)];
        st.slot_id[static_cast<size_t>(s)] = id;
        st.id_slot[static_cast<size_t>(id)] = s;
        taken[static_cast<size_t>(id)] = 1;
    }
    for (int i = static_n; i < static_cast<int>(mapped.size()) && static_cast<int>(st.ring_init.size()) < ring_n; ++i) {
        const int id = mapped[static_cast<size_t>(i)];
        if (taken[static_cast<size_t>(id)]) continue;
        taken[static_cast<size_t>(id)] = 1;
        st.ring_init.push_back(id);
    }
    for (int id = 0; id < vocab && static_cast<int>(st.ring_init.size()) < ring_n; ++id) {
        if (taken[static_cast<size_t>(id)]) continue;
        taken[static_cast<size_t>(id)] = 1;
        st.ring_init.push_back(id);
    }
    if (static_cast<int>(st.ring_init.size()) != ring_n) {
        dflash_vocab_fail("not enough token ids left to fill the compact ring");
    }
    for (int r = 0; r < ring_n; ++r) {
        const int slot = static_n + r;
        const int id = st.ring_init[static_cast<size_t>(r)];
        st.slot_id[static_cast<size_t>(slot)] = id;
        st.id_slot[static_cast<size_t>(id)] = slot;
    }
    st.ring_dirty.assign(static_cast<size_t>(ring_n), 0);
    dflash_compact_lru_reset(st);
    return st;
}

// Returns compact-head rows whose token id changed (each row once). Fixed rows are never rewritten.
inline std::vector<int> dflash_compact_observe(DflashCompactState& st, const int* ids, int n) {
    if (st.ring_n == 0 || n <= 0) return {};
    if (ids == nullptr) dflash_vocab_fail("observed token list is null");
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= st.vocab) {
            dflash_vocab_fail("observed token id " + std::to_string(ids[i]) + " out of vocab range");
        }
    }
    std::vector<int> dirty;
    for (int i = 0; i < n; ++i) {
        const int id = ids[i];
        int slot = st.id_slot[static_cast<size_t>(id)];
        if (slot >= 0 && slot < st.static_n) continue;
        if (slot < 0) {
            slot = st.static_n + st.lru_old;
            st.id_slot[static_cast<size_t>(st.slot_id[static_cast<size_t>(slot)])] = -1;
            st.slot_id[static_cast<size_t>(slot)] = id;
            st.id_slot[static_cast<size_t>(id)] = slot;
            const int r = slot - st.static_n;
            if (!st.ring_dirty[static_cast<size_t>(r)]) {
                st.ring_dirty[static_cast<size_t>(r)] = 1;
                dirty.push_back(slot);
            }
        }
        dflash_compact_lru_touch(st, slot - st.static_n);
    }
    for (int slot : dirty) st.ring_dirty[static_cast<size_t>(slot - st.static_n)] = 0;
    return dirty;
}

// Restores the ring to ring_init and the recency list from init. Returns rows that must be gathered again.
inline std::vector<int> dflash_compact_reset(DflashCompactState& st) {
    std::vector<int> dirty;
    for (int r = 0; r < st.ring_n; ++r) {
        const int slot = st.static_n + r;
        if (st.slot_id[static_cast<size_t>(slot)] != st.ring_init[static_cast<size_t>(r)]) {
            st.id_slot[static_cast<size_t>(st.slot_id[static_cast<size_t>(slot)])] = -1;
        }
    }
    for (int r = 0; r < st.ring_n; ++r) {
        const int slot = st.static_n + r;
        if (st.slot_id[static_cast<size_t>(slot)] == st.ring_init[static_cast<size_t>(r)]) continue;
        st.slot_id[static_cast<size_t>(slot)] = st.ring_init[static_cast<size_t>(r)];
        st.id_slot[static_cast<size_t>(st.ring_init[static_cast<size_t>(r)])] = slot;
        dirty.push_back(slot);
    }
    for (char& flag : st.ring_dirty) flag = 0;
    dflash_compact_lru_reset(st);
    return dirty;
}

// Host equivalent of dflash2_remap_ids: a compact-head row index becomes its token id.
inline int dflash_remap_row(const DflashCompactState& st, int row) {
    if (row < 0 || row >= static_cast<int>(st.slot_id.size())) {
        dflash_vocab_fail("compact head row " + std::to_string(row) + " is outside the head");
    }
    return st.slot_id[static_cast<size_t>(row)];
}

inline bool dflash_same_file_bytes(const std::filesystem::path& a, const std::filesystem::path& b) {
    std::ifstream fa(a, std::ios::binary);
    std::ifstream fb(b, std::ios::binary);
    if (!fa || !fb) return false;
    const std::vector<char> ba((std::istreambuf_iterator<char>(fa)), std::istreambuf_iterator<char>());
    const std::vector<char> bb((std::istreambuf_iterator<char>(fb)), std::istreambuf_iterator<char>());
    return ba == bb;
}

// spec "" and allow_sidecar: use dflash_vocab_map.i32 beside the drafter, else beside the model.
// spec "auto": the same search, and a missing file is an error.
// Any other spec is a path and is returned unchanged.
// For XeDraft checkpoints (xedraft_config present), always resolves the drafter's own sidecar map first so it never
// collides with an unrelated model-dir sidecar.
// Two sidecars that both exist and differ are an error for DFlash-2. XE_DFLASH_COMPACT_V=0 passes allow_sidecar false
// so an omitted flag still means the full target head.
inline std::string resolve_dflash_vocab_map(const std::string& spec, const std::string& draft_dir,
                                            const std::string& model_dir, bool allow_sidecar) {
    if (!spec.empty() && spec != "auto") return spec;
    const bool required = (spec == "auto");
    if (const std::string xe_vm = peek_xedraft_vocab_map_file(draft_dir, kDflashVocabMapFile); !xe_vm.empty()) {
        const std::filesystem::path p = std::filesystem::path(draft_dir) / xe_vm;
        std::error_code ec;
        if (std::filesystem::is_regular_file(p, ec) && !ec) return p.string();
        if (required) {
            dflash_vocab_fail("--dflash-vocab-map auto found no " + xe_vm + " beside the XeDraft checkpoint");
        }
        return {};
    }
    if (!required && !allow_sidecar) return {};
    std::vector<std::filesystem::path> found;
    auto consider = [&](const std::string& dir) {
        if (dir.empty()) return;
        const std::filesystem::path p = std::filesystem::path(dir) / kDflashVocabMapFile;
        std::error_code ec;
        if (std::filesystem::is_regular_file(p, ec) && !ec) found.push_back(p);
    };
    consider(draft_dir);
    consider(model_dir);
    if (found.empty()) {
        if (required) {
            dflash_vocab_fail("--dflash-vocab-map auto found no " + std::string(kDflashVocabMapFile) +
                              " beside the drafter or the model");
        }
        return {};
    }
    if (found.size() == 2 && !dflash_same_file_bytes(found[0], found[1])) {
        dflash_vocab_fail(std::string(kDflashVocabMapFile) + " beside the drafter and the model differ (" +
                          found[0].string() + " vs " + found[1].string() + ")");
    }
    return found[0].string();
}

// block_size of a DFlash-2 or XeDraft drafter checkpoint (config.json dflash_config.block_size or
// xedraft_config.block_size), read before the target engine exists so its verify batch can hold one drafter block.
// 0 when the file or the key is missing or out of range: the drafter constructor then stops with the exact problem.
// Unparsable JSON stops here.
inline int peek_dflash2_block_size(const std::string& draft_dir) {
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) return 0;
    const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root;
    try {
        root = JsonParser::parse(txt);
    } catch (const std::exception& e) {
        throw std::runtime_error("DFlash2 (Qwen4): cannot parse " + draft_dir + "/config.json: " + e.what() +
                                 " (fail-closed)");
    }
    const JsonVal* sub = nullptr;
    if (root.has("dflash_config") && root.at("dflash_config").type == JsonVal::Object) {
        sub = &root.at("dflash_config");
    } else if (root.has("xedraft_config") && root.at("xedraft_config").type == JsonVal::Object) {
        sub = &root.at("xedraft_config");
    } else {
        return 0;
    }
    if (!sub->has("block_size") || !sub->at("block_size").is_integral_number()) return 0;
    const int64_t b = sub->at("block_size").i64;
    return (b >= 2 && b <= kQ4DraftMaxRows) ? (int)b : 0;
}

class Qwen4DFlash2Drafter;

// One slot's inputs for Qwen4DFlash2Drafter::propose_batch_slots().
// All slots in a batch must share immutable drafter weights (same target, config, precision, head mode).
struct Q4DFlash2BatchSlot {
    Qwen4DFlash2Drafter* drafter = nullptr;
    int anchor_tok = 0;
    int anchor_pos = 0;
    int k = 0;
    // Optional per-row token overrides for block rows 1..k (e.g. XeDraft forced/suffix-hint tokens);
    // nullptr or negative entries use cfg_.mask_token_id (stock DFlash-2).
    const int* row_tokens = nullptr;
};

struct Q4DFlash2IngestSlot {
    Qwen4DFlash2Drafter* drafter = nullptr;
    int pos0 = 0;
    int n = 0;
    int r0 = 0;
    int target_slot = 0;
};

class Qwen4DFlash2Drafter {
public:
    // target_dir: the target checkpoint (BF16 lm_head.weight rows for compact-head ids beyond this rank's shard).
    // vocab_map: "" or a raw little-endian int32 token id file for the compact draft head (see CompactInt8).
    // The CLI resolves "auto" and a sidecar dflash_vocab_map.i32 before this constructor. Ranking stays offline.
    // enable_chain: allocate 2x sliding-window ring slack + Block-1 KV save buffers for 2-block chained DFlash-2 (K=8..14).
    Qwen4DFlash2Drafter(Qwen4Engine& target, const std::string& kernel_dir, const std::string& draft_dir,
                        const std::string& target_dir, const std::string& vocab_map,
                        const Qwen4DFlash2Drafter* shared_weights = nullptr,
                        bool enable_chain = false);
    // --tp: same drafter on rank 0, or split across both ranks with XE_DFLASH_TP=1.
    Qwen4DFlash2Drafter(Qwen4TPGroup& tp_target, const std::string& kernel_dir, const std::string& draft_dir,
                        const std::string& target_dir, const std::string& vocab_map,
                        const Qwen4DFlash2Drafter* shared_weights = nullptr,
                        bool enable_chain = false);
    ~Qwen4DFlash2Drafter();

    const Q4DFlash2Config& cfg() const { return cfg_; }
    bool is_xedraft() const { return is_xedraft_; }
    bool is_xedraft_v2() const { return is_xedraft_ && xedraft_cfg_.format_version == 2; }
    const XeDraftConfig& xedraft_cfg() const { return xedraft_cfg_; }
    bool xedraft_hints() const { return xe_hints_; }
    int xedraft_passes() const { return xe_passes_; }
    int max_draft() const { return q4_dflash2_effective_max_draft(cfg_.block_size, target_.max_decode_batch_); }
    bool adaptive_k() const { return adaptive_k_; }     // XE_DFLASH_ADAPTIVE_K (default 1; =0 disables): confidence-calibrated adaptive K stopping rule.
    bool async_commit() const { return async_commit_; } // XE_ASYNC_COMMIT (default 1; =0 disables): single-sync deferred commit + ingest + propose pipeline.
    bool defer_ctx() const { return defer_ctx_; }
    bool chain_enabled() const { return chain_enabled_; }
    bool b16() const { return b16_; }
    bool kv_int8() const { return kv_i8_; }
    bool m16_proj() const { return m16_proj_; }
    bool batch_propose_enabled() const { return batch_propose_; }
    int ring_cap() const { return ring_cap_; }
    // Step timing model for adaptive K. Slot drafters share the first drafter's, and it outlives every request.
    Qwen4VerifyCost& verify_cost() { return *verify_cost_; }

    void reset_state();
    size_t kv_snapshot_bytes(int valid_tokens = -1) const;
    void capture_kv_snapshot(std::vector<std::vector<uint8_t>>& k_out,
                             std::vector<std::vector<uint8_t>>& v_out,
                             int valid_tokens = -1);
    // Async prefix-snapshot staging (single-GPU drafter): queue the KV rings into a persistent device staging
    // buffer, stream them via BCS into the tail of the engine's pinned snapshot buffer, then copy to host.
    struct KvSnapshotLayout {
        int num_layers = 0;
        size_t rank_bytes = 0;
        size_t layer_bytes = 0;
    };
    KvSnapshotLayout kv_snapshot_layout(int valid_tokens) const;
    size_t begin_async_kv_snapshot(int valid_tokens);
    void append_async_kv_snapshot_bcs(uint8_t* dst);
    void finish_async_kv_snapshot(const uint8_t* src,
                                  std::vector<std::vector<uint8_t>>& k_out,
                                  std::vector<std::vector<uint8_t>>& v_out,
                                  int valid_tokens);
    static void finish_kv_snapshot_host(const uint8_t* src, const KvSnapshotLayout& layout,
                                        std::vector<std::vector<uint8_t>>& k_out,
                                        std::vector<std::vector<uint8_t>>& v_out);
    void restore_kv_snapshot(const std::vector<std::vector<uint8_t>>& k_in,
                             const std::vector<std::vector<uint8_t>>& v_in);
    // Compact head LRU: put observed token ids into the 4096-row context ring (no-op when ring_n == 0).
    // Call after reset_state() for prompts; propose_submit() adds each anchor token itself.
    void observe_tokens(const int* ids, int n);
    // XeDraft only: single commit hook for the suffix-hint history ring buffer (keeps committed stream [0..pos) exact
    // across normal decode, swarm k=0, thinking force-close, agentic-turbo, suffix-first, and k_cap<=0 paths).
    void commit_xedraft_history(int pos0, const int* ids, int n);
    // XeDraft only: replace the suffix-matcher ring buffer with the exact committed prompt prefix (live prefix hit).
    void reset_history_to(const int* ids, int n);
    // Project the taps of the last target forward (tap rows r0 .. r0+n-1) into drafter context K/V
    // for target positions [pos0, pos0 + n). Call only for rows whose tokens are committed.
    // defer (honoured with XE_ASYNC_COMMIT=1 on the recorded n <= 8 path): submit without the host wait; the
    // next propose() syncs the replay queue. Every other path runs synchronously.
    void ingest_context(int pos0, int n, int r0, bool defer = false);
    // Batched multi-slot context ingest: packs all active slots' committed target taps into ONE shared
    // fc_proj + 5x kv_proj pass (1x weight read instead of Cx), then stores each slot into its own KV ring.
    bool can_batch_ingest(const Q4DFlash2IngestSlot* slots, int n_slots) const;
    void ingest_context_batch(const Q4DFlash2IngestSlot* slots, int n_slots, bool defer = false);
    // Draft K tokens after anchor_tok (sitting at anchor_pos, no target features yet).
    // q_ids_out / q_probs_out: [K, selector_top_k] draft distribution (for sampled verification).
    // conf_out (optional): [K] top_prob_t1 of the selector row each draft is drawn from, taken before the draw.
    // Replays one recorded command list per (K, key splits). XE_DFLASH_NO_GRAPH=1, --no-graph and the
    // timestamp profiler enqueue the same commands on the immediate list instead (same bits).
    // Split propose() into GPU submit + host sampling so multi-slot serving (C>=2) can submit all active
    // slots' propose graphs onto the replay queue behind a single sync_replay_queue() call.
    // propose_submit returns true when work was submitted asynchronously on the replay queue (caller must
    // sync the replay queue before propose_finish); returns false when eager path already synced.
    bool propose_submit(int anchor_tok, int anchor_pos, int K);
    // Returns true when this drafter (the batch leader) can execute slots[0..n_slots-1] in ONE
    // packed <= 16-row batched propose pass (reading shared drafter weights once instead of n_slots times).
    bool can_batch_propose(const Q4DFlash2BatchSlot* slots, int n_slots) const;
    // Batched multi-slot propose: runs shared linear/FFN/lm_head projections ONCE across M_tot = sum(1 + k_i) <= 16
    // while keeping every slot's gconv boundaries, DSpine injection, RoPE positions, KV ring, compact ring rows,
    // and CandidateSelector edge scores 100% isolated (bit-exact with serial propose_submit). Writes each slot's
    // h_cand_idx_ and h_edge_scores_ so per-slot propose_finish() runs unchanged.
    // Returns true when submitted asynchronously on the replay queue (caller syncs before propose_finish).
    bool propose_batch_slots(const Q4DFlash2BatchSlot* slots, int n_slots);
    void sync_propose(); // waits for the replay queue of every drafter GPU
    bool can_parallel_finish() const { return !is_xedraft_ || xe_passes_ == 1; }
    void note_propose_finish(int K, const SamplingParams& sp);
    void propose_finish(int K, const SamplingParams& sp, Sampler& sampler,
                        int* draft_out, int* q_ids_out, float* q_probs_out, float* conf_out = nullptr,
                        bool record_finish = true);
    void propose(int anchor_tok, int anchor_pos, int K, const SamplingParams& sp, Sampler& sampler,
                 int* draft_out, int* q_ids_out, float* q_probs_out, float* conf_out = nullptr);
    // 2-Block Chained DFlash-2: stages Block 1's saved self-attention K/V into uncommitted ring slots
    // [blk1_pos .. blk1_pos + blk1_k - 1] (disjoint from the live sliding window since ring_cap >= 2*window)
    // and runs Block 2 anchored at (anchor_tok, blk1_pos + blk1_k) to draft K2 additional tokens.
    void propose_chained(int blk1_pos, int blk1_k, int anchor_tok, int K2,
                         const SamplingParams& sp, Sampler& sampler,
                         int* draft_out, int* q_ids_out, float* q_probs_out, float* conf_out = nullptr);

private:
    // One GPU's kernels, weight shard, KV rings, draft-head rows, scratch and replay lists.
    struct RankCtx;

    Qwen4DFlash2Drafter(Qwen4Engine& target, Qwen4TPGroup* tp_group, const std::string& kernel_dir,
                        const std::string& draft_dir, const std::string& target_dir, const std::string& vocab_map,
                        const Qwen4DFlash2Drafter* shared_weights, bool enable_chain);

    int tp_size() const { return tp_plan_.tp_size; } // GPUs the drafter itself runs on (1 unless XE_DFLASH_TP=1)
    size_t kv_ring_bytes(int valid_tokens = -1) const;  // one K (or V) ring of one layer on one GPU
    size_t kv_scale_bytes(int valid_tokens = -1) const; // its FP32 scales (XE_DF_KV_INT8=1, else 0)
    // Bit k (1 <= k <= K): verifying k drafts from the anchor replays a list the target already holds. Every bit
    // is set when the target records no list for this step (eager path, mrope, profiler, engine slot >= 8).
    unsigned recorded_verify_mask(int K, bool topk) const;

    // CompactInt8: an INT8 head over a token subset. Rows [0, static_n_) hold fixed ids (the first ids, or a
    // --dflash-vocab-map prefix). Rows [static_n_, head_v_) are a ring. The ring starts as the next ids in the
    // vocab map, then the smallest ids still outside the head. After that, prompt and anchor ids outside the
    // fixed rows replace the least recently seen ring row. By default each row is a bit copy of the target INT8
    // head row; XE_DFLASH_HEAD_W4 requantizes these same rows by groups of 128, including LRU updates. On one GPU
    // under TP the far-row INT8 block is shared across slots (read-only). Each slot keeps its own ring.
    // With XE_DFLASH_TP=1 each GPU holds half the fixed rows and a ring of the ids its own lm-head shard owns.
    enum class Head { Shadow, TargetInt8, TargetBf16, TargetExl3, CompactInt8, CompactBf16 };
    static constexpr int kMaxSplits = 16; // key splits for block attention

    Qwen4Engine& target_;               // rank 0
    Qwen4TPGroup* tp_group_ = nullptr;
    L0Runtime& l0_;                     // rank 0
    Q4DFlash2Config cfg_;
    bool is_xedraft_ = false;
    XeDraftConfig xedraft_cfg_;
    bool xe_hints_ = false;
    bool xe_host_copy_bonus_ = false; // v3+: apply copy_bonus in propose_finish() instead of open_k attention hints
    int xe_passes_ = 1;
    int xe_min_hint_match_ = 2;
    bool xe_sample_filter_ = false;
    float xe_proposal_top_p_ = 1.0f;  // (0, 1]: proposal nucleus filter when xe_sample_filter_ is active
    int xe_sel_n_prev_ = 1;           // 1..4: CandidateSelector multi-predecessor order
    int xe_copy_inject_min_len_ = 0;  // 0 = disabled; min match_len to inject OOV hint into top-16
    bool xe_use_selector_ = true;
    bool xe_use_conf_temp_ = false;
    bool xe_bidir_attn_ = false;
    std::vector<uint16_t> xe_hint_gate_;      // [H] BF16 (XeDraft slot_embed.hint_gate)
    std::vector<uint16_t> xe_hint_len_embed_; // [hint_max_len, H] BF16 (XeDraft slot_embed.hint_len_embed)
    std::vector<uint16_t> xe_mask_embed_;     // [H] BF16 (XeDraft slot_embed.mask_embed)
    std::vector<uint16_t> xe_slot_pos_embed_; // [block_size, H] BF16 (XeDraft v2 slot_embed.slot_pos_embed)
    std::vector<uint16_t> xe_mask_pos_embed_; // [block_size, H] BF16 precomputed bf16(mask_embed + slot_pos_embed[i])
    std::vector<float> xe_conf_temp_;         // [block_size] FP32 (XeDraft confidence.temperature)
    std::vector<float> xe_sel_unary_scale_;   // [block_size - 1] FP32 per-depth alpha_unary[d]
    std::vector<float> xe_sel_edge_scale_;    // [block_size - 1] FP32 per-depth beta_edge[d]
    std::vector<float> xe_copy_bonus_;        // [hint_max_len * (block_size - 1)] FP32 host-side suffix-copy bonus
    XeDraftSuffixHistory xe_hist_;            // last 4096 committed tokens for legacy XeDraft suffix hints
    XeDraftHashSuffixRing xe_hash_hist_;      // 16K O(1) hash-indexed suffix ring for XeDraft-AR32
    int xe_hist_pos_ = 0;                     // logical position of next token expected in xe_hist_
    std::shared_ptr<const XeDraftAR32Weights> ar32_w_; // shared across concurrent slots (0 B GPU VRAM)
    XeDraftAR32Workspace ar32_ws_;            // per-slot reusable CPU scratch
    bool ar32_warmed_ = false;                // warm_start already overlapped with async GPU propose
    void prewarm_ar32(int K, bool prewarm_weights) noexcept;
    int xe_sel_proj_dim() const noexcept {
        return ar32_w_ ? (3 * xedraft_cfg_.ar_dim) : (cfg_.selector_rank * xe_sel_n_prev_);
    }
    uint32_t* h_open_mask_ = nullptr;         // pinned [1] open_key_mask copied to d_open_mask_ each step
    int xe_last_anchor_tok_ = -1;
    int xe_last_anchor_pos_ = -1;
    int xe_last_K_ = 0;
    int xe_last_splits_ = 1;
    Q4DFlash2TpPlan tp_plan_;
    int ring_cap_ = 2048;
    int n_taps_ = 0;
    Head head_ = Head::Shadow;
    int head_v_ = 0;        // draft head rows over all drafter GPUs
    int static_n_ = 0;      // CompactInt8: fixed rows over all drafter GPUs
    int ring_n_ = 0;        // CompactInt8: ring rows over all drafter GPUs (XE_DFLASH_COMPACT_RING, default 4096)
    std::vector<uint8_t> fixed_mask_; // XE_DFLASH_TP=1 CompactInt8: [V] 1 = the id has a fixed row on some GPU
    bool use_i8_ = true;        // XE_DFLASH_BF16=1: BF16 GEMV projections (A/B reference)
    bool use_w4_ = false, head_w4_ = false, fused_head_ = false, small_xmx_ = false, host_sel_ = false;
    // XE_DFLASH_HEAD_INPLACE=1: the compact head's fixed rows are whole 16-row blocks of the target's INT8 lm_head,
    // read in place by q4df_i8_lm_head_inplace_m8 / _m16 (0 copied weight bytes); only the ring is copied.
    bool head_inplace_ = false;
    bool exl3_compact_head_ = false;
    double inplace_read_amp_ = 1.0; // rows read per requested fixed id (1.0 for the first N ids)
    static constexpr double kInPlaceMaxReadAmp = 2.0;
    bool use_ingest_i8_ = true; // XE_DFLASH_INGEST_BF16=1: BF16 fc_w_ + kv_proj in ingest_context (n <= 8)
    bool use_fast_proj_ = true; // XE_DFLASH_FAST_PROJ=0: unfused + qwen4_i8_vnni_dpas_m8 (A/B switch)
    bool use_xmx_attn_ = true;  // XE_DFLASH_NO_XMX_ATTN=1: scalar q4df_block_attn_split_bf16 fallback
    bool use_graph_ = true;     // XE_DFLASH_NO_GRAPH=1: eager propose() / ingest_context() (same-session A/B)
    bool use_topk16_ = true;    // XE_DFLASH_TOPK64=1 (or selector_top_k > 16): qwen4_topk64_s1/s2
    bool adaptive_k_ = false;   // XE_DFLASH_ADAPTIVE_K (default 1; =0 disables): confidence-calibrated adaptive K stopping rule.
    // XE_ASYNC_COMMIT (default 1; =0 disables): single-sync deferred commit + ingest + propose pipeline.
    // propose lists then start with a barrier, which orders them after all earlier work on the replay queue.
    bool async_commit_ = false;
    bool defer_ctx_ = false;
    bool chain_enabled_ = false;
    // XE_DF_B16=1 (or a checkpoint block_size > 8): 16-row propose scratch and q4df_block_attn_xmx_m16_*.
    // On a block_size <= 8 checkpoint the m16 kernel issues the 8-row kernel's operations (exact A/B control).
    bool b16_ = false;
    // XE_DF_KV_INT8=1: INT8 context K/V rings with FP32 per-(slot, kv head) scales, read by the m16 kernel.
    bool kv_i8_ = false;
    // XE_DF_M16_PROJ (default 1; =0 falls back to 2x m8 slices): single-pass M=9..16 INT8 XMX DPAS projections.
    bool m16_proj_ = true;
    // XE_DFLASH_BATCH_PROPOSE (default 1; =0 rolls back to serial propose_submit per slot).
    bool batch_propose_ = true;
    int draft_rows_ = 8;   // single-slot block rows: 8, or kQ4DraftMaxRows with b16_
    int scratch_rows_ = 8; // allocated propose scratch rows: 16 on batch leader when batch_propose_ && tp_size()==1
    std::shared_ptr<Qwen4VerifyCost> verify_cost_;
    void* d_snap_kv_ = nullptr;
    size_t d_snap_kv_bytes_ = 0;
    int d_snap_kv_valid_ = -1;
    int target_slot_ = 0;       // engine slot this drafter serves: the one selected at its latest ingest_context

    // Pinned per-step inputs. Every drafter GPU copies them (the --tp ranks share one L0 context).
    uint16_t* h_blk_emb_ = nullptr;     // pinned [draft_rows_, H]: row 0 = anchor embedding, then mask embeddings
    uint16_t* h_batch_emb_ = nullptr;   // pinned [scratch_rows_, H]: packed multi-slot batch embeddings (leader only)
    int* h_anchor_ = nullptr;           // pinned [2] {anchor_pos, anchor_tok}
    int* h_ingest_args_ = nullptr;      // pinned [2] {pos0, r0}
    int* h_ingest_args2_ = nullptr;     // pinned [2] {pos0+8, r0+8} for n = 9..16 recorded ingest

    // XE_DFLASH_TP=1: CandidateSelector codebooks stay in host RAM (BF16 [V, 256]), shared across slots.
    std::shared_ptr<const std::vector<uint16_t>> h_sel_pred_cb_;
    std::shared_ptr<const std::vector<uint16_t>> h_sel_succ_cb_;
    // XE_DFLASH_TP=1 without peer access: drafter-private host WC all-reduce buffers.
    int tp_slot_stride_ = 0;
    void* h_tp_recv_ = nullptr;
    void* h_tp_flags_ = nullptr;
    size_t h_tp_flags_bytes_ = 0;

    std::vector<std::unique_ptr<RankCtx>> ranks_;

    void init_compact_head(int n_fixed, const std::string& target_dir, const std::string& vocab_map,
                           const Qwen4DFlash2Drafter* shared_weights);
    void init_xedraft_head(const std::string& draft_dir, const std::string& target_dir, const std::string& vocab_map,
                           const Qwen4DFlash2Drafter* shared_weights);
    void load_config(const std::string& draft_dir);
    void load_weights(const std::string& draft_dir);
    void load_xedraft_weights(const std::string& draft_dir);
    bool run_propose_gpu(int K, int splits);
    void setup_tp_allreduce();
    void reset_tp_sync_state();
    void check_tp_errors();
    void stage_chain_kv(int blk1_pos, int blk1_k);
};

static_assert(kQ4DraftMaxRows == Qwen4Engine::kMaxSingleVerifyM,
              "one drafter block must fit one single-pass target verify");

} // namespace xe2
