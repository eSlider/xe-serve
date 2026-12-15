// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen4_dflash2.hpp"
#include "draft_head_blocks.hpp"
#include "json_mini.hpp"
#include "qwen4_dflash_w4.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace xe2 {

namespace {

static constexpr int kIngestChunkRows = 256; // bounded prefill-ingest scratch chunk (saves ~60-180 MiB VRAM)
// DG2 fallback W8A8 ingest scratch can cover a whole 1024-row prefill chunk when the configured chunk is that large;
// fewer host syncs and one command list for the last chunk (opt-in env for A/B, 256 restores the old cap).
static int q4df_ingest_rows(int max_batch, bool use_i8) {
    static const int env_cap = []() {
        const char* e = std::getenv("XE_DFLASH_INGEST_ROWS");
        if (e == nullptr || *e == '\0') return 1024;
        const int v = std::atoi(e);
        return (v >= 256 && v <= 2048) ? v : 1024;
    }();
    const int cap = use_i8 ? env_cap : kIngestChunkRows;
    return (int)std::min<size_t>((size_t)std::max(1, max_batch), (size_t)cap);
}

[[noreturn]] void df_fail(const std::string& why) {
    throw std::runtime_error("DFlash2 (Qwen4): " + why + " (fail-closed)");
}

// A/B switch: unset or "0" -> false, "1" -> true, anything else stops startup.
bool env_switch(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr) return false;
    const std::string s(v);
    if (s != "0" && s != "1") df_fail(std::string(name) + " must be 0 or 1 (got '" + s + "')");
    return s == "1";
}

// A/B switch with explicit default when unset; non-{0,1} stops startup.
bool env_switch_default(const char* name, bool dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr) return dflt;
    const std::string s(v);
    if (s != "0" && s != "1") df_fail(std::string(name) + " must be 0 or 1 (got '" + s + "')");
    return s == "1";
}

// Integer setting: unset -> dflt; anything but plain digits within [lo, hi] stops startup.
int env_int(const char* name, int dflt, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr) return dflt;
    const std::string s(v);
    const bool digits = !s.empty() && s.size() <= 9 &&
                        std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
    const int x = digits ? std::stoi(s) : -1;
    if (x < lo || x > hi) {
        df_fail(std::string(name) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) +
                "] (got '" + s + "')");
    }
    return x;
}

const TensorView& expect_bf16(const SafetensorsStore& st, const std::string& name, const std::vector<int64_t>& shape) {
    if (!st.has(name)) df_fail("missing tensor " + name);
    const auto& ti = st.get(name);
    if (ti.dtype != "BF16") df_fail(name + " is " + ti.dtype + ", expected BF16");
    if (ti.shape != shape) {
        std::string got, want;
        for (auto d : ti.shape) got += std::to_string(d) + ",";
        for (auto d : shape) want += std::to_string(d) + ",";
        df_fail(name + " has shape [" + got + "], expected [" + want + "]");
    }
    return ti;
}

const TensorView& expect_f32(const SafetensorsStore& st, const std::string& name, const std::vector<int64_t>& shape) {
    if (!st.has(name)) df_fail("missing tensor " + name);
    const auto& ti = st.get(name);
    if (ti.dtype != "F32") df_fail(name + " is " + ti.dtype + ", expected F32");
    if (ti.shape != shape) {
        std::string got, want;
        for (auto d : ti.shape) got += std::to_string(d) + ",";
        for (auto d : shape) want += std::to_string(d) + ",";
        df_fail(name + " has shape [" + got + "], expected [" + want + "]");
    }
    return ti;
}

// Row-wise INT8 VNNI of BF16 row blocks [n_i, K] concatenated along dim 0.
Q4Linear int8_rows(L0Runtime& l0, const std::vector<Q4DFRows>& parts, int64_t K) {
    if (parts.size() == 1) return upload_bf16_rows_as_int8_vnni(l0, parts[0].data, parts[0].n, (int)K);
    std::vector<uint16_t> rows;
    for (const auto& p : parts) rows.insert(rows.end(), p.data, p.data + (size_t)p.n * K);
    return upload_bf16_rows_as_int8_vnni(l0, rows.data(), (int)(rows.size() / K), (int)K);
}

Q4DFW4 w4_rows(L0Runtime& l0, const std::vector<Q4DFRows>& parts, int k) {
    size_t elems = 0;
    for (const auto& p : parts) elems += (size_t)p.n * k;
    Q4DFW4 w{l0.alloc_device(elems / 2, 64), l0.alloc_device(elems / 128 * sizeof(float), 64)};
    size_t offset = 0;
    for (const auto& p : parts) {
        auto packed = dflash::pack_w4(p.data, p.n, k);
        l0.h2d(static_cast<uint32_t*>(w.words) + offset / 8, packed.words.data(), packed.words.size()*sizeof(uint32_t));
        l0.h2d(static_cast<float*>(w.scales) + offset / 128, packed.scales.data(), packed.scales.size()*sizeof(float));
        l0.sync();
        offset += (size_t)p.n * k;
    }
    return w;
}

// Uploads BF16 row blocks [n_i, K] concatenated along dim 0 into one device buffer.
void* upload_rows(L0Runtime& l0, const std::vector<Q4DFRows>& parts, int64_t K) {
    size_t total = 0;
    for (const auto& p : parts) total += (size_t)p.n * K * 2;
    void* d = l0.alloc_device(total, 64);
    size_t off = 0;
    for (const auto& p : parts) {
        l0.h2d(static_cast<uint8_t*>(d) + off, p.data, (size_t)p.n * K * 2);
        off += (size_t)p.n * K * 2;
    }
    l0.sync();
    return d;
}

// Uploads BF16 tensors concatenated along dim 0 (rows) into one device buffer.
void* upload_rows(L0Runtime& l0, const std::vector<const TensorView*>& parts) {
    size_t total = 0;
    for (const auto* p : parts) total += p->nbytes;
    void* d = l0.alloc_device(total, 64);
    size_t off = 0;
    for (const auto* p : parts) {
        l0.h2d(static_cast<uint8_t*>(d) + off, p->data, p->nbytes);
        off += p->nbytes;
    }
    l0.sync();
    return d;
}

// XE_SERVE_TS_PROFILE=1: per-kernel GPU times of one eager drafter pass (a no-op without the profiler).
void ts_report(L0Runtime& l0, const char* what, int a, std::chrono::steady_clock::time_point t0) {
    if (!l0.ts_enabled_) return;
    char tag[64];
    std::snprintf(tag, sizeof(tag), "DFlash %s=%d", what, a);
    l0.ts_dump(tag, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

} // namespace

// Per-GPU drafter state. One instance on TP rank 0 (the default), one per rank with XE_DFLASH_TP=1.
struct Qwen4DFlash2Drafter::RankCtx {
    const Qwen4DFlash2Drafter& d_;
    Qwen4Engine& target_;
    L0Runtime& l0_;
    const int rank_;

    uint64_t ingest_seq_ = 0;   // newest deferred ingest submission (reads h_ingest_args_)
    ze_command_list_handle_t graph_propose_[kQ4DraftMaxRows][kMaxSplits + 1]{}; // [K][splits], recorded on first use
    ze_command_list_handle_t graph_ingest_[17]{};                 // [n] for n = 1..16, recorded on first use

    // Bounded LRU cache of recorded batched multi-slot propose command lists (XE_DFLASH_BATCH_PROPOSE=1).
    struct BatchProposeGraphKey {
        uint8_t n_slots = 0;
        std::array<uintptr_t, 8> drafters{};
        std::array<uint8_t, 8> ks{};
        std::array<uint8_t, 8> splits{};
        bool operator==(const BatchProposeGraphKey& o) const noexcept {
            return n_slots == o.n_slots && drafters == o.drafters && ks == o.ks && splits == o.splits;
        }
    };
    struct BatchProposeGraphKeyHash {
        size_t operator()(const BatchProposeGraphKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix64 = [&](uint64_t v) {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix64(k.n_slots);
            for (int i = 0; i < k.n_slots && i < 8; ++i) {
                mix64((uint64_t)k.drafters[(size_t)i]);
                mix64(((uint64_t)k.ks[(size_t)i] << 8) | k.splits[(size_t)i]);
            }
            return (size_t)h;
        }
    };
    struct BatchProposeCachedGraph {
        ze_command_list_handle_t commands = nullptr;
        uint64_t last_use = 0;
    };
    static constexpr size_t kBatchProposeGraphCacheSize = 64;
    std::unordered_map<BatchProposeGraphKey, BatchProposeCachedGraph, BatchProposeGraphKeyHash> batch_propose_graphs_;
    uint64_t batch_propose_tick_ = 0;

    // Bounded LRU cache of recorded batched multi-slot ingest command lists (reads fc_proj + 5x kv_proj ONCE across C slots).
    struct BatchIngestGraphKey {
        uint8_t n_slots = 0;
        std::array<uintptr_t, 8> drafters{};
        std::array<uint8_t, 8> ns{};
        bool operator==(const BatchIngestGraphKey& o) const noexcept {
            return n_slots == o.n_slots && drafters == o.drafters && ns == o.ns;
        }
    };
    struct BatchIngestGraphKeyHash {
        size_t operator()(const BatchIngestGraphKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix64 = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
            mix64(k.n_slots);
            for (int i = 0; i < k.n_slots && i < 8; ++i) {
                mix64((uint64_t)k.drafters[(size_t)i]);
                mix64((uint64_t)k.ns[(size_t)i]);
            }
            return (size_t)h;
        }
    };
    static constexpr size_t kBatchIngestGraphCacheSize = 64;
    std::unordered_map<BatchIngestGraphKey, BatchProposeCachedGraph, BatchIngestGraphKeyHash> batch_ingest_graphs_;
    uint64_t batch_ingest_tick_ = 0;
    static constexpr int kBatchIngestMetaMaxRows = 32;
    static constexpr int kBatchIngestMetaMaxSlots = 16;
    ze_command_list_handle_t graph_batch_ingest_meta_[kBatchIngestMetaMaxRows + 1]{}; // keyed strictly by n_tot (2..32)

    ze_module_handle_t mod_df2_ = nullptr;      // qwen3_dflash2 (shared DFlash2DraftModel kernels)
    ze_module_handle_t mod_q4df_ = nullptr;     // qwen4_dflash2 (256-GRF)
    ze_module_handle_t mod_q4df_128_ = nullptr; // qwen4_dflash2_decode128 (128-GRF)
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_inj_ = nullptr; // XeDraft DSpine residual + injection + plain RMSNorm
    ze_kernel_handle_t k_gconv_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_score_edges_ = nullptr;
    ze_kernel_handle_t k_bf16_to_f32_ = nullptr;
    ze_kernel_handle_t k_taps_gather_ = nullptr;
    ze_kernel_handle_t k_taps_gather_dev_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_dev_ = nullptr;
    ze_kernel_handle_t k_taps_gather_rows_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_rows_bf16_ = nullptr;
    ze_kernel_handle_t k_ctx_kv_rows_i8_ = nullptr;
    ze_kernel_handle_t k_gconv_masked_ = nullptr;
    ze_kernel_handle_t k_post_inj_masked_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_pos_ = nullptr;
    ze_kernel_handle_t k_taps_actq8_dev_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_actq8_ = nullptr;
    ze_kernel_handle_t k_gconv_pre_actq8_ = nullptr;
    ze_kernel_handle_t k_silu_mul_actq8_ = nullptr;
    ze_kernel_handle_t k_attn_merge_actq8_ = nullptr;
    ze_kernel_handle_t k_gconv_post_add_rms_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_nosplit_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_ks8_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_ks16_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_m16_nosplit_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_m16_ks8_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_m16_ks16_ = nullptr;
    ze_kernel_handle_t k_block_attn_xmx_ = nullptr;
    ze_kernel_handle_t k_block_attn_m16_ = nullptr;    // b16_ without XE_DF_KV_INT8
    ze_kernel_handle_t k_block_attn_m16_i8_ = nullptr; // XE_DF_KV_INT8=1
    ze_kernel_handle_t k_block_attn_m16_open_bf16_ = nullptr; // XeDraft open-key XMX m16 (BF16 KV)
    ze_kernel_handle_t k_block_attn_m16_open_i8_ = nullptr;   // XeDraft open-key XMX m16 (INT8 KV)
    ze_kernel_handle_t k_attn_split_open_ = nullptr;          // XeDraft open-key scalar fallback
    ze_kernel_handle_t k_ctx_kv_dev_i8_ = nullptr;     // XE_DF_KV_INT8=1
    ze_kernel_handle_t k_post_inj_ = nullptr;          // dspine_config
    ze_kernel_handle_t k_attn_split_ = nullptr;
    ze_kernel_handle_t k_attn_merge_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_topk64_s1_ = nullptr;
    ze_kernel_handle_t k_topk64_s2_ = nullptr;
    ze_kernel_handle_t k_topk64_s1_fast_ = nullptr;
    ze_kernel_handle_t k_topk64_s2_fast_ = nullptr;
    ze_kernel_handle_t k_topk16_s1_ = nullptr;
    ze_kernel_handle_t k_topk16_s2_ = nullptr;
    ze_kernel_handle_t k_actq8_ = nullptr;
    ze_kernel_handle_t k_i8_dpas_ = nullptr;
    ze_kernel_handle_t k_lmh_actq8_ = nullptr;
    ze_kernel_handle_t k_lmh_i8_ = nullptr;
    ze_kernel_handle_t k_lmh_bf16_ = nullptr;
    ze_kernel_handle_t k_head_gather_ = nullptr;
    ze_kernel_handle_t k_remap_ids_ = nullptr;
    ze_kernel_handle_t k_w4_m8_ = nullptr, k_w4_m16_ = nullptr, k_w4_swiglu_ = nullptr, k_w4_swiglu_m16_ = nullptr;
    ze_kernel_handle_t k_small_xmx_ = nullptr, k_small_xmx_m16_ = nullptr;
    ze_kernel_handle_t k_head_w4_ = nullptr, k_head_i8_top16_ = nullptr, k_gather_w4_ = nullptr;
    // Block-indexed INT8 head (q4df_i8_lm_head_inplace_m8 / _m16): XE_DFLASH_HEAD_INPLACE=1, or 9..16 head rows.
    ze_kernel_handle_t k_lmh_blk_m8_ = nullptr, k_lmh_blk_m16_ = nullptr;
    // XE_DFLASH_TP=1 only
    ze_kernel_handle_t k_tp_ar_host_small_ = nullptr;
    ze_kernel_handle_t k_tp_ar_small_rows_ = nullptr;
    ze_kernel_handle_t k_tp_ar_small_ = nullptr;

    // XE_DFLASH_TP=1: all-reduce state of its own, so drafter epochs never meet the target's.
    void* d_tp_recv_ = nullptr;       // P2P: [2 * tp * tp_slot_stride_] BF16 (peer-written)
    void* d_tp_flags_ = nullptr;      // P2P: [tp] atomic_uint (peer-written)
    void* d_tp_epoch_ = nullptr;      // kTpEpochBytes
    void* d_tp_err_ = nullptr;        // host USM [64 B] spin timeout flag
    void* d_tp_peer_bufs_ = nullptr;  // P2P: [tp] device pointers
    void* d_tp_peer_flags_ = nullptr; // P2P: [tp] device pointers

    // Draft head rows on this GPU. head_v_ == 0 on rank 1 for the shadow head.
    int head_v_ = 0;
    int head_id_offset_ = 0; // XE_DFLASH_TP=1 target heads: added to this shard's top-k indices on the host
    int lm_wg_ = 0;          // lm-head work-groups (TargetInt8 / TargetBf16 / CompactInt8)
    int topk_chunks_ = 0;    // qwen4_topk64_s1 chunks (2048 logits each) covering head_v_
    int topk16_chunks_ = 0;  // lists per row: 1024 logits each, or 128 for the fused head

    // CompactInt8 head. compact_ is the host mirror of d_head_ids_ (row -> token id) plus the ring LRU.
    // Rows are gathered from two INT8 sources: id < head_split_ reads w0[id], else w1[id - head_split_].
    DflashCompactState compact_;
    int head_split_ = 0;
    void* head_w0_ = nullptr;
    void* head_sc0_ = nullptr;
    void* head_w1_ = nullptr;
    void* head_sc1_ = nullptr;
    Q4Linear far_;                   // one-GPU drafter under TP: INT8 VNNI rows [head_split_, V), shared across slots
    void* d_head_w_ = nullptr;       // INT8 VNNI, or tiled W4 [head_v_pad/16, H/8, 16] dwords
    void* d_head_sc_ = nullptr;      // FP32 row scales, or [head_v_pad/16, H/128, 16]
    void* d_head_bf16_ = nullptr;    // BF16 [head_v_, H] (XeDraft CompactBf16 fallback when target has BF16 lm_head)
    void* d_head_ids_ = nullptr;     // I32  [head_v_pad] row -> token id (remaps the top-k indices)
    void* d_head_pairs_ = nullptr;   // I32  [head_v_, 2] {row, id} for q4df_head_gather_rows
    int* h_head_pairs_ = nullptr;    // pinned [head_v_, 2]
    // Copied head rows start at this compact row. 0, or static_n with XE_DFLASH_HEAD_INPLACE=1: rows below it are
    // read in place from the target's INT8 lm_head, and d_head_w_ / d_head_sc_ / the gather pairs hold the ring only.
    int head_copy0_ = 0;
    // Block table of the block-indexed head (draft_head_blocks.hpp): entry >= 0 = target block read in place,
    // < 0 = copied block. Built only when the block kernels are loaded.
    void* d_head_blk_ = nullptr;     // I32 [head_blk_n_]
    int head_blk_n_ = 0;

    // Weights (this GPU's shard)
    void* fc_w_ = nullptr;              // BF16 [H, n_taps * H]
    Q4Linear fc_i8_;                    // INT8 VNNI [H, n_taps * H] (n <= 8 ingest when use_ingest_i8_)
    Q4DFW4 fc_w4_;
    void* hidden_norm_w_ = nullptr;     // BF16 [H]
    void* final_norm_w_ = nullptr;      // BF16 [H]
    void* sel_hidden_proj_ = nullptr;   // BF16 [256, H] (rank 0)
    void* sel_pred_cb_ = nullptr;       // BF16 [V, 256] (one-GPU drafter)
    void* sel_succ_cb_ = nullptr;       // BF16 [V, 256] (one-GPU drafter)
    void* d_inv_freq_ = nullptr;        // FP32 [64]
    std::vector<Q4DFlash2Layer> layers_;

    // Scratch (Hq, Hkv, I are this GPU's)
    void* d_ctx_in_ = nullptr;          // BF16 [max_batch, n_taps * H]
    void* d_fc_out_ = nullptr;          // BF16 [max_batch, H]
    void* d_ctx_norm_ = nullptr;        // BF16 [max_batch, H]
    void* d_ctx_kv_ = nullptr;          // BF16 [max_batch, 2 * Hkv * 128]
    void* d_h_ = nullptr;               // BF16 [8, H] residual stream (scratch rows: draft_rows_)
    void* d_h_alt_ = nullptr;           // BF16 [rows, H] DSpine ping-pong partner of d_h_ (dspine_config only)
    void* d_norm_ = nullptr;            // BF16 [8, H]
    void* d_conv_coeff_ = nullptr;      // BF16 [8, 4G]
    void* d_conv_out_ = nullptr;        // BF16 [8, H]
    void* d_qkv_ = nullptr;             // BF16 [8, (Hq + 2 Hkv) * 128]
    void* d_q_ = nullptr;               // BF16 [8, Hq, 128]
    void* d_kb_ = nullptr;              // BF16 [8, Hkv, 128]
    void* d_vb_ = nullptr;              // BF16 [8, Hkv, 128]
    void* d_attn_part_o_ = nullptr;     // FP32 [8, Hq, splits, 128]
    void* d_attn_part_ml_ = nullptr;    // FP32 [8, Hq, splits, 2]
    void* d_attn_out_ = nullptr;        // BF16 [8, Hq * 128]
    void* d_o_out_ = nullptr;           // BF16 [8, H]
    void* d_mlp_gu_ = nullptr;          // BF16 [8, 2 I]
    void* d_mlp_act_ = nullptr;         // BF16 [8, I]
    void* d_mlp_out_ = nullptr;         // BF16 [8, H]
    void* d_inj_mid_ = nullptr;         // BF16 [rows, r] (XeDraft low-rank DSpine injection bottleneck)
    void* d_inj_up_ = nullptr;          // BF16 [rows, H] (XeDraft low-rank DSpine injection output)
    void* d_open_mask_ = nullptr;       // U32  [1] (XeDraft open_key_mask, copied from h_open_mask_ each step)
    void* d_logits_bf16_ = nullptr;     // BF16 [scratch_rows_, head_v] (shadow head)
    void* d_logits_ = nullptr;          // FP32 [scratch_rows_, head_v]
    void* d_ring_logits_ = nullptr;     // FP32 [scratch_rows_, tail_rows] (CompactInt8 batched ring tail)
    void* d_lm_xi8_ = nullptr;          // I8   [8, H]
    void* d_lm_sx_ = nullptr;           // FP32 [rows]
    void* d_lm_wg_val_ = nullptr;       // FP32 [8, lm_wg]
    void* d_lm_wg_idx_ = nullptr;       // I32  [8, lm_wg]
    void* d_topk_part_val_ = nullptr;   // FP32 [B, topk_chunks, 64] or [B, topk16_chunks, 16]
    void* d_topk_part_idx_ = nullptr;   // I32  [B, topk_chunks, 64] or [B, topk16_chunks, 16]
    void* d_topk_wit_val_ = nullptr;    // FP32 [B, topk_chunks] (qwen4_topk64_s1_fast witness)
    void* d_topk_wit_idx_ = nullptr;    // I32  [B, topk_chunks] (qwen4_topk64_s1_fast witness)
    void* d_xi8_ = nullptr;             // I8   [8, max projection K] (INT8 path)
    void* d_xsx_ = nullptr;             // FP32 [rows]
    void* d_cand_val_ = nullptr;        // FP32 [8, top_k]
    void* d_cand_idx_ = nullptr;        // I32  [8, top_k]
    void* d_sel_hproj_ = nullptr;       // BF16 [8, 256]
    void* d_edge_scores_ = nullptr;     // FP32 [8, top_k, top_k]
    void* d_anchor_ = nullptr;          // I32  [2] {anchor_pos, anchor_tok}, copied from h_anchor_ each step
    void* d_ingest_args_ = nullptr;     // I32  [2] {pos0, r0}, copied from h_ingest_args_ each ingest step
    void* d_ingest_args2_ = nullptr;    // I32  [2] {pos0+8, r0+8} for n = 9..16 recorded ingest
    void* d_ingest_row_meta_ = nullptr; // I32  [32 * 4] {tap_row, pos, slot_idx, 0}
    int*  h_ingest_row_meta_ = nullptr; // pinned [32 * 4]
    void* d_ingest_kv_ptrs_  = nullptr; // U64  [num_layers * 4 * 16] {k, v, ks, vs} per slot
    uint64_t* h_ingest_kv_ptrs_ = nullptr; // pinned [num_layers * 4 * 16]
    size_t ingest_kv_ptrs_bytes_ = 0;
    void* d_batch_row_pos_   = nullptr; // I32  [kQ4DraftMaxRows] per-row RoPE pos for batched propose
    int*  h_batch_row_pos_   = nullptr; // pinned [kQ4DraftMaxRows]

    int* h_cand_idx_ = nullptr;           // pinned [8, top_k]
    float* h_cand_val_ = nullptr;         // pinned [8, top_k] (XE_DFLASH_TP=1)
    uint16_t* h_sel_hproj_ = nullptr;     // pinned [8, 256] (XE_DFLASH_TP=1, rank 0)
    float* h_edge_scores_ = nullptr;      // pinned [8, top_k, top_k] (one-GPU drafter)

    RankCtx(const Qwen4DFlash2Drafter& d, Qwen4Engine& target, int rank)
        : d_(d), target_(target), l0_(target.l0_), rank_(rank) {}
    ~RankCtx() {
        if (!batch_propose_graphs_.empty()) {
            try { l0_.sync_queue(); } catch (...) {}
            for (auto& kv : batch_propose_graphs_) {
                if (kv.second.commands) {
                    try { l0_.destroy_recorded(kv.second.commands); } catch (...) {}
                }
            }
            batch_propose_graphs_.clear();
        }
        if (!batch_ingest_graphs_.empty()) {
            try { l0_.sync_queue(); } catch (...) {}
            for (auto& kv : batch_ingest_graphs_) {
                if (kv.second.commands) {
                    try { l0_.destroy_recorded(kv.second.commands); } catch (...) {}
                }
            }
            batch_ingest_graphs_.clear();
        }
        try {
            if (d_ingest_row_meta_) { l0_.free_device(d_ingest_row_meta_, (size_t)kBatchIngestMetaMaxRows * 4u * sizeof(int)); d_ingest_row_meta_ = nullptr; }
            if (h_ingest_row_meta_) { l0_.free_host(h_ingest_row_meta_); h_ingest_row_meta_ = nullptr; }
            if (d_ingest_kv_ptrs_)  { l0_.free_device(d_ingest_kv_ptrs_, ingest_kv_ptrs_bytes_); d_ingest_kv_ptrs_ = nullptr; }
            if (h_ingest_kv_ptrs_)  { l0_.free_host(h_ingest_kv_ptrs_); h_ingest_kv_ptrs_ = nullptr; }
            if (d_batch_row_pos_)   { l0_.free_device(d_batch_row_pos_, (size_t)kQ4DraftMaxRows * sizeof(int)); d_batch_row_pos_ = nullptr; }
            if (h_batch_row_pos_)   { l0_.free_host(h_batch_row_pos_); h_batch_row_pos_ = nullptr; }
        } catch (...) {}
    }

    void load_kernels(const std::string& kernel_dir);
    void load_weights(const SafetensorsStore& st);
    void load_xedraft_weights(const SafetensorsStore& st);
    void alloc_scratch();
    void build_compact_head(DflashCompactState state); // head_split_ / head_w0_.. must already be set
    void put_head_rows(int n);       // gather h_head_pairs_[0, n) into the compact head, then sync
    void update_head_rows(const std::vector<int>& rows);
    void upload_head_table(const std::vector<int32_t>& table);
    // The block-indexed head serves this K: always under XE_DFLASH_HEAD_INPLACE=1, else 9..16 rows in one pass.
    bool block_head(int K) const { return d_head_blk_ != nullptr && (d_.head_inplace_ || K > kDraftSliceRows); }
    void enqueue_ingest_slice(int n, void* d_args, const int* h_args);
    void enqueue_ctx_kv_store(const Q4DFlash2Layer& lw, int n, void* d_args);
    void enqueue_ctx_kv_store_at(const Q4DFlash2Layer& lw, void* kv_src, int n, void* d_args);
    // Everything ingest_context() runs on the GPU for n = 1..16: H2D of h_ingest_args_, tap gather + fc + norm,
    // and 5 layers of context KV projection + K-norm/RoPE/ring store. No per-step value is a by-value kernel arg.
    void enqueue_ingest(int n);
    void enqueue_ingest_batch(const Q4DFlash2IngestSlot* slots, int n_slots, int n_tot);
    void enqueue_ingest_batch_meta(int n_tot);
    void enqueue_prefill_ingest(int pos0, int n, int r0);
    void enqueue_topk64(int rows, int top_k) {
        if (k_topk64_s1_fast_ && k_topk64_s2_fast_ && d_topk_wit_val_ && d_topk_wit_idx_ && topk_chunks_ <= 128) {
            l0_.launch(k_topk64_s1_fast_, (uint32_t)((topk_chunks_ + 3) / 4), (uint32_t)rows, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, d_topk_wit_val_, d_topk_wit_idx_,
                       head_v_, topk_chunks_);
            l0_.launch(k_topk64_s2_fast_, 1u, (uint32_t)rows, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_topk_wit_val_, d_topk_wit_idx_, d_logits_,
                       d_cand_val_, d_cand_idx_, head_v_, topk_chunks_, top_k);
        } else {
            l0_.launch(k_topk64_s1_, (uint32_t)((topk_chunks_ + 3) / 4), (uint32_t)rows, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk_chunks_);
            l0_.launch(k_topk64_s2_, 1u, (uint32_t)rows, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk_chunks_, top_k);
        }
    }
    // Everything propose() runs on the GPU for one step: H2D of h_blk_emb_ / h_anchor_, 5 layers, head,
    // top-k, selector, D2H of the candidates. No per-step value is a by-value kernel argument.
    void enqueue_propose(int K, int splits);
    void enqueue_xedraft_propose(int K, int splits);
    void enqueue_xedraft_v2_propose(int K, int splits);
    void enqueue_propose_batch(const Q4DFlash2BatchSlot* slots, int n_slots, const int* splits_per_slot,
                               int M_tot, int K_tot);
    void enqueue_block_attn(const Q4DFlash2Layer& lw, int B, int splits);
    void enqueue_block_attn_at(const Q4DFlash2Layer& lw, void* d_anchor_ptr, void* d_open_mask_ptr,
                               int r0, int B, int splits, int part_stride = kMaxSplits);
    void enqueue_draft_logits(void* h_rows, int K);
    void enqueue_draft_logits_batch(void* h_rows, const Q4DFlash2BatchSlot* slots, int n_slots, int K_tot);
    void enqueue_tp_allreduce(void* buf, int B);
    void launch_i8_dpas(const Q4Linear& w_i8, void* y, int B, int N, int K);
    void launch_w4(void* x, const Q4DFW4& w, void* y, int M, int N, int K);
    void launch_w4_swiglu(void* x, const Q4DFW4& w, void* y, int M, int I, int K);
    void launch_small(void* x, void* w, void* y, int M, int N, int K);
    void launch_proj(void* x, void* w_bf16, const Q4Linear& w_i8, void* y, int B, int N, int K);
};

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(Qwen4Engine& target, const std::string& kernel_dir,
                                         const std::string& draft_dir, const std::string& target_dir,
                                         const std::string& vocab_map, const Qwen4DFlash2Drafter* shared_weights,
                                         bool enable_chain)
    : Qwen4DFlash2Drafter(target, nullptr, kernel_dir, draft_dir, target_dir, vocab_map, shared_weights,
                          enable_chain) {}

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(Qwen4TPGroup& tp_target, const std::string& kernel_dir,
                                         const std::string& draft_dir, const std::string& target_dir,
                                         const std::string& vocab_map, const Qwen4DFlash2Drafter* shared_weights,
                                         bool enable_chain)
    : Qwen4DFlash2Drafter(*tp_target.ranks_[0], &tp_target, kernel_dir, draft_dir, target_dir, vocab_map,
                          shared_weights, enable_chain) {}

Qwen4DFlash2Drafter::~Qwen4DFlash2Drafter() {
    if (d_snap_kv_) {
        try { l0_.free_device(d_snap_kv_, d_snap_kv_bytes_); } catch (...) {}
        d_snap_kv_ = nullptr;
        d_snap_kv_bytes_ = 0;
    }
}

Qwen4DFlash2Drafter::Qwen4DFlash2Drafter(Qwen4Engine& target, Qwen4TPGroup* tp_group, const std::string& kernel_dir,
                                         const std::string& draft_dir, const std::string& target_dir,
                                         const std::string& vocab_map, const Qwen4DFlash2Drafter* shared_weights,
                                         bool enable_chain)
    : target_(target), tp_group_(tp_group), l0_(target.l0_) {
    auto t0 = std::chrono::steady_clock::now();
    if (target_.tp_rank_ != 0) df_fail("the drafter is rooted on TP rank 0");
    if (target_.h_embed_tokens_.size() != (size_t)target_.cfg_.vocab_size * target_.cfg_.hidden_size) {
        df_fail("target token embeddings are not resident on the host");
    }
    chain_enabled_ = env_switch_default("XE_DFLASH_CHAIN", enable_chain);
    if (shared_weights) {
        if (&shared_weights->target_ != &target_) df_fail("shared weights require the same target engine");
        cfg_ = shared_weights->cfg_;
        is_xedraft_ = shared_weights->is_xedraft_;
        xedraft_cfg_ = shared_weights->xedraft_cfg_;
        xe_hints_ = shared_weights->xe_hints_;
        xe_host_copy_bonus_ = shared_weights->xe_host_copy_bonus_;
        xe_passes_ = shared_weights->xe_passes_;
        xe_min_hint_match_ = shared_weights->xe_min_hint_match_;
        xe_sample_filter_ = shared_weights->xe_sample_filter_;
        xe_proposal_top_p_ = shared_weights->xe_proposal_top_p_;
        xe_sel_n_prev_ = shared_weights->xe_sel_n_prev_;
        xe_copy_inject_min_len_ = shared_weights->xe_copy_inject_min_len_;
        xe_use_selector_ = shared_weights->xe_use_selector_;
        xe_use_conf_temp_ = shared_weights->xe_use_conf_temp_;
        xe_bidir_attn_ = shared_weights->xe_bidir_attn_;
        xe_hint_gate_ = shared_weights->xe_hint_gate_;
        xe_hint_len_embed_ = shared_weights->xe_hint_len_embed_;
        xe_mask_embed_ = shared_weights->xe_mask_embed_;
        xe_slot_pos_embed_ = shared_weights->xe_slot_pos_embed_;
        xe_mask_pos_embed_ = shared_weights->xe_mask_pos_embed_;
        xe_conf_temp_ = shared_weights->xe_conf_temp_;
        xe_sel_unary_scale_ = shared_weights->xe_sel_unary_scale_;
        xe_sel_edge_scale_ = shared_weights->xe_sel_edge_scale_;
        xe_copy_bonus_ = shared_weights->xe_copy_bonus_;
        ar32_w_ = shared_weights->ar32_w_;
        if (is_xedraft_) xe_hash_hist_.init(static_cast<uint32_t>(xedraft_cfg_.suffix_ring_cap));
        ring_cap_ = shared_weights->ring_cap_;
        n_taps_ = shared_weights->n_taps_;
        chain_enabled_ = shared_weights->chain_enabled_;
    } else {
        load_config(draft_dir);
        if (is_xedraft_) {
            const char* ch_env = std::getenv("XE_DFLASH_CHAIN");
            if (ch_env && std::string(ch_env) == "1") {
                df_fail("XeDraft uses single-pass B<=16 blocks and does not support XE_DFLASH_CHAIN=1");
            }
            chain_enabled_ = false;
            if (const char* ba = std::getenv("XE_XEDRAFT_BLOCK_ATTN"); ba && *ba) {
                if (std::string(ba) == "bidirectional") xe_bidir_attn_ = true;
                else if (std::string(ba) == "causal_open") xe_bidir_attn_ = false;
                else df_fail("XE_XEDRAFT_BLOCK_ATTN must be 'causal_open' or 'bidirectional'");
            } else {
                xe_bidir_attn_ = (xedraft_cfg_.block_attention == "bidirectional");
            }
            xe_sel_n_prev_ = xedraft_cfg_.selector_n_prev;
            xe_proposal_top_p_ = xedraft_cfg_.proposal_top_p;
            xe_copy_inject_min_len_ = xedraft_cfg_.copy_inject_min_len;
            const size_t k_depths = (size_t)(cfg_.block_size - 1);
            xe_sel_unary_scale_ = xedraft_cfg_.selector_unary_scale.empty()
                                      ? std::vector<float>(k_depths, 1.0f)
                                      : xedraft_cfg_.selector_unary_scale;
            xe_sel_edge_scale_ = xedraft_cfg_.selector_edge_scale.empty()
                                     ? std::vector<float>(k_depths, 1.0f)
                                     : xedraft_cfg_.selector_edge_scale;
            xe_copy_bonus_ = xedraft_cfg_.copy_bonus;
            const bool has_host_cb = !xe_copy_bonus_.empty();
            if (std::getenv("XE_XEDRAFT_HINTS") != nullptr) {
                xe_hints_ = xedraft_hints_enabled();
            } else {
                // Default hints ON for v1, legacy bidirectional v2, and v3+ host-side copy_bonus;
                // for causal_open v2 without copy_bonus, opening hint slots mutates the attention mask so keep opt-in.
                xe_hints_ = !is_xedraft_v2() || xe_bidir_attn_ || has_host_cb;
            }
            xe_host_copy_bonus_ = has_host_cb && xe_hints_;
            xe_passes_ = xedraft_passes();
            if (const char* sf = std::getenv("XE_XEDRAFT_SAMPLE_FILTER"); sf && *sf) {
                if (std::string(sf) == "1") xe_sample_filter_ = true;
                else if (std::string(sf) == "0") xe_sample_filter_ = false;
                else df_fail("XE_XEDRAFT_SAMPLE_FILTER must be 0 or 1");
            } else {
                // Default ON when checkpoint specifies proposal_top_p < 1.0 (E-Q1 calibrated), else OFF (v2.x parity).
                xe_sample_filter_ = (xe_proposal_top_p_ < 1.0f);
            }
            if (const char* xs = std::getenv("XE_XEDRAFT_SELECTOR"); xs && *xs) {
                if (std::string(xs) == "1") xe_use_selector_ = true;
                else if (std::string(xs) == "0") xe_use_selector_ = false;
                else df_fail("XE_XEDRAFT_SELECTOR must be 0 or 1");
            } else {
                xe_use_selector_ = is_xedraft_v2();
            }
            if (const char* ct = std::getenv("XE_XEDRAFT_CONF_TEMP"); ct && *ct) {
                if (std::string(ct) == "1") xe_use_conf_temp_ = true;
                else if (std::string(ct) == "0") xe_use_conf_temp_ = false;
                else df_fail("XE_XEDRAFT_CONF_TEMP must be 0 or 1");
            } else {
                // Only apply unary confidence temperature when selector is off (avoids inflating 16-way selector scores).
                xe_use_conf_temp_ = !xe_use_selector_;
            }
            const int def_min_hm = (xedraft_cfg_.min_hint_match > 0)
                                       ? xedraft_cfg_.min_hint_match
                                       : (!is_xedraft_v2() ? 1 : (xe_bidir_attn_ ? 2 : 4));
            xe_min_hint_match_ = env_int("XE_XEDRAFT_MIN_HINT", def_min_hm, 1, 16);
        } else if (chain_enabled_) {
            // Double the ring capacity (2048 -> 4096, power-of-2 preserved) so speculative Block-1 KV
            // writes at [pos .. pos + K1 - 1] never collide with live sliding-window positions [pos - W + 1 .. pos - 1].
            ring_cap_ = std::max(ring_cap_, 2 * cfg_.sliding_window);
        }
    }
    const bool xedraft_auto_w4 = is_xedraft_v2() && xedraft_cfg_.default_proj == "w4a16";
    use_w4_ = env_switch_default("XE_DFLASH_W4", xedraft_auto_w4);
    head_w4_ = env_switch("XE_DFLASH_HEAD_W4");
    fused_head_ = env_switch_default("XE_DFLASH_FUSED_HEAD", head_w4_);
    const bool sharded_exl3_head = target_.vocab_start_ != 0 || target_.vocab_local_ != cfg_.vocab_size;
    const uint64_t used_vram = l0_.alloc_device_bytes_.load(std::memory_order_relaxed);
    const uint64_t free_vram = (l0_.total_vram_bytes_ > used_vram) ? (l0_.total_vram_bytes_ - used_vram) : 0ULL;
    const bool auto_compact_exl3 = is_xedraft_ && !target_.moe_opt_.enabled &&
                                   target_.max_seq_ <= 262144 &&
                                   l0_.total_vram_bytes_ >= (22ULL << 30) &&
                                   (shared_weights ? (shared_weights->head_ == Head::CompactInt8)
                                                   : (free_vram >= (1536ULL << 20)));
    exl3_compact_head_ = target_.lm_head_exl3_.is_exl3 &&
                         (sharded_exl3_head ||
                          env_switch_default("XE_DFLASH_EXL3_COMPACT_HEAD", auto_compact_exl3));
    const bool xe_auto_inplace = is_xedraft_
        ? (xedraft_cfg_.in_place_lm_head &&
           ((target_.use_int8_lmh_ && target_.vocab_start_ == 0) || exl3_compact_head_))
        : (target_.use_int8_lmh_ && target_.vocab_start_ == 0 && cfg_.vocab_size > 65536 &&
           !head_w4_ && !fused_head_);
    head_inplace_ = env_switch_default("XE_DFLASH_HEAD_INPLACE", xe_auto_inplace);
    if (is_xedraft_) {
        xe_hash_hist_.init(static_cast<uint32_t>(xedraft_cfg_.suffix_ring_cap));
    }
    const bool xe_auto_small_xmx = is_xedraft_ && ((4 * (cfg_.hidden_size / cfg_.conv_group_size)) % 16 == 0) &&
                                   (xedraft_cfg_.ar_decoder == "gru_attn_v1" || !xe_use_selector_ ||
                                    ((cfg_.selector_rank * xe_sel_n_prev_) % 16 == 0));
    small_xmx_ = env_switch_default("XE_DFLASH_SMALL_XMX", xe_auto_small_xmx);
    const bool bf16 = env_switch("XE_DFLASH_BF16");
    if (is_xedraft_) {
        if (use_w4_ && !is_xedraft_v2()) {
            df_fail("XeDraft v1 does not support XE_DFLASH_W4 (use v2, default INT8, or XE_DFLASH_BF16=1)");
        }
        if (head_w4_ || fused_head_) {
            df_fail("XeDraft uses in-place INT8 or compact BF16 head: unset XE_DFLASH_HEAD_W4 / XE_DFLASH_FUSED_HEAD");
        }
        if (env_switch("XE_DFLASH_TP")) df_fail("XeDraft is not wired for XE_DFLASH_TP=1");
    }
    if (use_w4_ && (bf16 || env_switch("XE_DFLASH_INGEST_BF16") || !env_switch_default("XE_DFLASH_FAST_PROJ", true)))
        df_fail("XE_DFLASH_W4 is incompatible with BF16 projection/ingest or FAST_PROJ=0");
    const DspineEnv ds_env = dspine_env();
    b16_ = dspine_b16(ds_env.b16, cfg_.block_size);
    kv_i8_ = ds_env.kv_i8;
    m16_proj_ = dspine_m16_proj_enabled();
    batch_propose_ = q4_dflash_batch_propose_enabled();
    draft_rows_ = dspine_draft_rows(b16_);
    // The 8-row projection and head kernels run 9..16-row blocks as 8-row slices (for_each_row_slice). The
    // drafter TP all-reduce slots hold 8 rows; a 16-row block over XE_DFLASH_TP=1 is not wired.
    if (b16_ && env_switch("XE_DFLASH_TP")) {
        df_fail("XE_DF_B16=1 / block_size " + std::to_string(cfg_.block_size) + " is not wired for XE_DFLASH_TP=1 "
                "(8-row all-reduce slots)");
    }
    if (kv_i8_ && chain_enabled_) df_fail("XE_DF_KV_INT8=1 and XE_DFLASH_CHAIN stage BF16 block K/V into the ring: pick one");
    if (kv_i8_ && env_switch("XE_DFLASH_NO_XMX_ATTN")) df_fail("XE_DF_KV_INT8=1 reads the rings with the XMX m16 kernel only");
    if (kv_i8_ && env_switch("XE_DFLASH_TP")) df_fail("XE_DF_KV_INT8=1 is not wired for XE_DFLASH_TP=1");
    if (shared_weights && (shared_weights->b16_ != b16_ || shared_weights->kv_i8_ != kv_i8_ ||
                           shared_weights->m16_proj_ != m16_proj_)) {
        df_fail("shared drafter XE_DF_B16 / XE_DF_KV_INT8 / XE_DF_M16_PROJ differ");
    }
    if (small_xmx_ && (4 * (cfg_.hidden_size / cfg_.conv_group_size)) % 16) df_fail("small XMX requires N%16=0");
    if (shared_weights && shared_weights->use_w4_ != use_w4_) df_fail("shared drafter projection precision differs");
    use_i8_        = !bf16 && !use_w4_;
    use_ingest_i8_ = use_i8_ && !env_switch("XE_DFLASH_INGEST_BF16");
    use_fast_proj_ = use_i8_ && env_switch_default("XE_DFLASH_FAST_PROJ", true);
    use_xmx_attn_  = !env_switch("XE_DFLASH_NO_XMX_ATTN");
    use_graph_     = !env_switch("XE_DFLASH_NO_GRAPH") && !env_switch("XE_NO_GRAPH");
    use_topk16_    = !env_switch("XE_DFLASH_TOPK64") && cfg_.selector_top_k <= 16;
    if ((head_w4_ && !fused_head_) || (fused_head_ && !use_topk16_))
        df_fail("W4 compact head requires fused head; fused head requires top-k <= 16 and TOPK64=0");
    if (head_inplace_ && (head_w4_ || fused_head_)) {
        df_fail("XE_DFLASH_HEAD_INPLACE=1 reads the target's INT8 rows: unset XE_DFLASH_HEAD_W4 / XE_DFLASH_FUSED_HEAD");
    }
    if (head_inplace_ && env_switch("XE_DFLASH_TP")) df_fail("XE_DFLASH_HEAD_INPLACE=1 is not wired for XE_DFLASH_TP=1");
    if (shared_weights && shared_weights->head_inplace_ != head_inplace_) df_fail("shared drafter XE_DFLASH_HEAD_INPLACE differs");
    if (!cfg_.dspine_gate_tensor.empty() && !(use_fast_proj_ || use_w4_)) {
        df_fail("dspine_config injection runs in the fused INT8/W4 propose path: unset XE_DFLASH_BF16 / XE_DFLASH_FAST_PROJ=0");
    }
    // DG2/Xe1 (acm_g10): the default Qwen4 DFlash-2 path (INT8 SG8 DPAS projections, SG8 BF16 DPAS
    // block attention, block-indexed INT8 head) is ported in kernels/qwen4_dflash2.cl. Optional Xe2-only
    // paths still use SG16/XMX kernels and fail closed here instead of dispatching unsupported code.
    const bool is_dg2 = (target_.l0_.arch_tag_ == "acm_g10");
    if (is_dg2) {
        if (is_xedraft_) {
            df_fail("XeDraft checkpoints are not supported on DG2; use the RadixArk Qwen4-35B-A3B-Dflash2 drafter");
        }
        if (use_w4_) df_fail("XE_DFLASH_W4=1 is Xe2-only on DG2; unset it to use the INT8 SG8 DPAS path");
        if (head_w4_ || fused_head_) {
            df_fail("XE_DFLASH_HEAD_W4 / XE_DFLASH_FUSED_HEAD are Xe2-only on DG2; unset them");
        }
        if (small_xmx_) df_fail("XE_DFLASH_SMALL_XMX is Xe2-only on DG2; unset it");
        if (b16_ || cfg_.block_size > 8) {
            df_fail("DFlash-2 block_size > 8 / XE_DF_B16=1 is Xe2-only on DG2 (B <= 8 only)");
        }
        if (kv_i8_) df_fail("XE_DF_KV_INT8=1 is Xe2-only on DG2; unset it");
    }

    // Opt-in: split the drafter across both --tp GPUs. Unset or 0 keeps it on rank 0.
    int drafter_tp = 1;
    if (env_switch("XE_DFLASH_TP")) {
        if (tp_group_ == nullptr || tp_group_->tp_size_ != 2) df_fail("XE_DFLASH_TP=1 requires --tp 2");
        drafter_tp = 2;
    }
    if (shared_weights && shared_weights->tp_size() != drafter_tp) df_fail("shared drafter TP split differs");
    host_sel_ = (drafter_tp > 1) || is_xedraft_ || env_switch_default("XE_DFLASH_HOST_SEL", use_w4_);
    if (shared_weights && shared_weights->host_sel_ != host_sel_) df_fail("shared drafter XE_DFLASH_HOST_SEL differs");
    std::string plan_err;
    if (!make_dflash2_tp_plan(cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                              cfg_.head_dim, drafter_tp, tp_plan_, plan_err)) {
        df_fail("XE_DFLASH_TP=1: " + plan_err);
    }
    scratch_rows_ = (!shared_weights && batch_propose_ && drafter_tp == 1)
                    ? std::max(draft_rows_, kQ4DraftMaxRows) : draft_rows_;
    for (int r = 0; r < tp_size(); ++r) {
        ranks_.push_back(std::make_unique<RankCtx>(*this, r == 0 ? target_ : *tp_group_->ranks_[(size_t)r], r));
        ranks_.back()->load_kernels(kernel_dir);
    }
    adaptive_k_    = env_switch_default("XE_DFLASH_ADAPTIVE_K", max_draft() <= Qwen4AdaptiveK::kMaxK);
    async_commit_  = env_switch_default("XE_ASYNC_COMMIT", true);
    defer_ctx_     = env_switch_default("XE_DFLASH_DEFER_CTX", true);
    if (adaptive_k_ && max_draft() > Qwen4AdaptiveK::kMaxK) df_fail("XE_DFLASH_ADAPTIVE_K=1 covers block_size <= 16");
    verify_cost_ = shared_weights ? shared_weights->verify_cost_ : std::make_shared<Qwen4VerifyCost>(target_.tp_size_);

    if (is_xedraft_) {
        init_xedraft_head(draft_dir, target_dir, vocab_map, shared_weights);
    } else {
        // Draft head: the compact INT8 head when asked for, the XeBit4 shadow head when the target ships one
        // (no TP exchange), else the target head (rank 0's shard, or both shards with XE_DFLASH_TP=1).
        const char* sh_env = std::getenv("XE_DFLASH_SHADOW_HEAD");
        const bool want_shadow = target_.has_shadow_lm_head_ && sh_env && std::string(sh_env) == "1";
        const int default_compact_v = (!want_shadow && target_.use_int8_lmh_ && vocab_map.empty() && cfg_.vocab_size > 65536) ? 65536 : 0;
        const int n_fixed = env_int("XE_DFLASH_COMPACT_V", default_compact_v, 0, cfg_.vocab_size);
        if (fused_head_ && n_fixed == 0 && vocab_map.empty()) df_fail("fused head requires the compact draft head");
        if (head_inplace_ && n_fixed == 0 && vocab_map.empty()) {
            df_fail("XE_DFLASH_HEAD_INPLACE=1 reads the compact head in place: it needs XE_DFLASH_COMPACT_V or --dflash-vocab-map");
        }
        if (n_fixed > 0 || !vocab_map.empty()) {
            if (want_shadow) df_fail("XE_DFLASH_COMPACT_V / --dflash-vocab-map and XE_DFLASH_SHADOW_HEAD=1 exclude each other");
            head_ = Head::CompactInt8;
            init_compact_head(n_fixed, target_dir, vocab_map, shared_weights);
        } else if (want_shadow) {
            head_ = Head::Shadow;
            head_v_ = ranks_[0]->head_v_ = target_.lm_head_draft_.N;
        } else {
            head_ = target_.lm_head_exl3_.is_exl3 ? Head::TargetExl3
                  : (target_.use_int8_lmh_ ? Head::TargetInt8 : Head::TargetBf16);
            for (auto& rk : ranks_) {
                rk->head_v_ = rk->target_.vocab_local_;
                rk->head_id_offset_ = rk->target_.vocab_start_;
                rk->lm_wg_ = (head_ == Head::TargetInt8 || head_ == Head::TargetExl3) ? (rk->head_v_ + 127) / 128 : (rk->head_v_ + 7) / 8;
                head_v_ += rk->head_v_;
                // 9..16 head rows read every target block once: the table names the whole shard in place.
                if (head_ == Head::TargetInt8 && rk->k_lmh_blk_m16_ != nullptr) {
                    std::vector<int32_t> all((size_t)((rk->head_v_ + kHeadBlockRows - 1) / kHeadBlockRows));
                    std::iota(all.begin(), all.end(), 0);
                    rk->upload_head_table(head_block_table(all, 0));
                }
            }
        }
    }
    for (auto& rk : ranks_) {
        rk->topk_chunks_ = (rk->head_v_ + 2047) / 2048;
        rk->topk16_chunks_ = fused_head_ ? rk->lm_wg_ : (rk->head_v_ + 1023) / 1024;
    }

    if (shared_weights) {
        // The second slot has independent mutable K/V, compact vocab rows, scratch, and graphs.
        // Immutable tensors belong to the same target runtime, so their device handles can be reused.
        h_sel_pred_cb_ = shared_weights->h_sel_pred_cb_;
        h_sel_succ_cb_ = shared_weights->h_sel_succ_cb_;
        const size_t bytes = kv_ring_bytes();
        const size_t sc_bytes = kv_scale_bytes();
        const size_t blk_bytes = chain_enabled_ ? (size_t)draft_rows_ * tp_plan_.kv_dim_local * sizeof(uint16_t) : 0;
        for (auto& rk : ranks_) {
            const RankCtx& src = *shared_weights->ranks_[(size_t)rk->rank_];
            rk->fc_w_ = src.fc_w_;
            rk->fc_i8_ = src.fc_i8_;
            rk->fc_w4_ = src.fc_w4_;
            rk->hidden_norm_w_ = src.hidden_norm_w_;
            rk->final_norm_w_ = src.final_norm_w_;
            rk->sel_hidden_proj_ = src.sel_hidden_proj_;
            rk->sel_pred_cb_ = src.sel_pred_cb_;
            rk->sel_succ_cb_ = src.sel_succ_cb_;
            rk->d_inv_freq_ = src.d_inv_freq_;
            rk->layers_ = src.layers_;
            rk->l0_.check_vram_budget(2 * (bytes + sc_bytes + blk_bytes) * rk->layers_.size(), "DFlash2 slot KV");
            for (auto& layer : rk->layers_) {
                layer.k_cache = rk->l0_.alloc_device(bytes, 64);
                layer.v_cache = rk->l0_.alloc_device(bytes, 64);
                layer.k_scale = kv_i8_ ? rk->l0_.alloc_device(sc_bytes, 64) : nullptr;
                layer.v_scale = kv_i8_ ? rk->l0_.alloc_device(sc_bytes, 64) : nullptr;
                layer.blk_k_save = chain_enabled_ ? rk->l0_.alloc_device(blk_bytes, 64) : nullptr;
                layer.blk_v_save = chain_enabled_ ? rk->l0_.alloc_device(blk_bytes, 64) : nullptr;
            }
        }
    } else if (is_xedraft_) {
        load_xedraft_weights(draft_dir);
    } else {
        load_weights(draft_dir);
    }
    if (tp_size() > 1) setup_tp_allreduce();

    const size_t H = (size_t)cfg_.hidden_size, B = (size_t)draft_rows_;
    h_blk_emb_      = static_cast<uint16_t*>(l0_.alloc_host(B * H * 2, 64));
    if (scratch_rows_ > draft_rows_ || (!shared_weights && batch_propose_ && tp_size() == 1)) {
        h_batch_emb_ = static_cast<uint16_t*>(l0_.alloc_host((size_t)scratch_rows_ * H * 2, 64));
    }
    h_anchor_       = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    h_ingest_args_  = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    h_ingest_args2_ = static_cast<int*>(l0_.alloc_host(2 * sizeof(int), 64));
    if (is_xedraft_) {
        h_open_mask_ = static_cast<uint32_t*>(l0_.alloc_host(sizeof(uint32_t), 64));
        *h_open_mask_ = 1u;
        for (size_t r = 1; r < B; ++r) {
            if (is_xedraft_v2() && r < (size_t)cfg_.block_size) {
                const uint16_t* pos_row = xe_slot_pos_embed_.data() + r * H;
                uint16_t* dst = h_blk_emb_ + r * H;
                for (size_t c = 0; c < H; ++c) {
                    dst[c] = dspine_f32_to_bf16(dspine_bf16(xe_mask_embed_[c]) + dspine_bf16(pos_row[c]));
                }
            } else {
                std::memcpy(h_blk_emb_ + r * H, xe_mask_embed_.data(), H * 2);
            }
        }
    } else {
        const uint16_t* mask_row = target_.h_embed_tokens_.data() + (size_t)cfg_.mask_token_id * H;
        for (size_t r = 1; r < B; ++r) std::memcpy(h_blk_emb_ + r * H, mask_row, H * 2);
    }
    for (auto& rk : ranks_) rk->alloc_scratch();

    reset_state();
    // Every drafter GPU taps its own d_mixed_, which the TP ranks hold identically: no cross-GPU tap copy.
    if (!shared_weights) {
        for (auto& rk : ranks_) rk->target_.enable_dflash_taps(cfg_.target_layer_ids);
    }

    std::string taps;
    for (int L : cfg_.target_layer_ids) taps += (taps.empty() ? "" : ",") + std::to_string(L);
    const char* head_name = (head_ == Head::Shadow)      ? "shadow-xebit4"
                          : (head_ == Head::TargetInt8)  ? "target-int8"
                          : (head_ == Head::TargetExl3)  ? "target-exl3"
                          : (head_ == Head::TargetBf16)  ? "target-bf16"
                          : (head_ == Head::CompactBf16) ? "compact-bf16"
                          : head_w4_ ? "compact-w4" : head_inplace_ ? "compact-int8-inplace" : "compact-int8";
    std::string head_cover;
    if (head_ == Head::CompactInt8) {
        head_cover = " (" + std::to_string(static_n_) + (vocab_map.empty() && !is_xedraft_ ? " first ids" : " map ids") + " + " +
                     std::to_string(ring_n_) + " ring" + (ranks_[0]->far_.q_pack ? ", far rows from the target checkpoint" : "") + ")";
        if (head_inplace_) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), " [in place: %d blocks, %.2fx rows per requested id, %.1f MiB not copied]",
                          static_n_ / kHeadBlockRows, inplace_read_amp_,
                          (double)static_n_ * (cfg_.hidden_size + 4) / 1048576.0);
            head_cover += buf;
        }
    } else if (head_ == Head::CompactBf16) {
        head_cover = " (" + std::to_string(static_n_) + " map ids BF16 fallback)";
    } else if (head_ != Head::Shadow && target_.tp_size_ > 1 && tp_size() == 1) {
        // Under TP the target head on rank 0 holds ids [0, V/2) only: drafts never propose ids above it.
        head_cover = " (TP rank-0 shard: draft ids < V only)";
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const char* proj_name = use_w4_ ? "w4a16" : !use_i8_ ? "bf16" : (use_fast_proj_ ? "int8-fast" : "int8-dpas");
    const char* ingest_name = use_w4_ ? "w4a16" : use_ingest_i8_ ? (use_graph_ ? "int8-graph" : "int8-eager")
                                             : (use_graph_ ? "bf16-graph" : "bf16-eager");
    const bool xe_fast_m8_causal = is_xedraft_ && !kv_i8_ && use_xmx_attn_ && !xe_bidir_attn_ &&
                                   !(xe_hints_ && !xe_host_copy_bonus_) && xe_passes_ == 1 && !b16_;
    const char* attn_name = is_xedraft_
        ? (kv_i8_ ? "xmx-m16-open-i8kv" : !use_xmx_attn_ ? "scalar-open" : xe_fast_m8_causal ? "xmx-m8-causal" : "xmx-m16-open")
        : (kv_i8_ ? "xmx-m16-kv-int8" : !use_xmx_attn_ ? "scalar" : b16_ ? "xmx-m16" : "xmx");
    std::printf("[%s] %d layers (H=%d I=%d Hq=%d Hkv=%d block=%d window=%d causal=%d) taps=[%s] (+1 = HC-mixed "
                "input of layer L+1) head=%s V=%d%s proj=%s attn=%s ingest=%s topk=%s sel=%s propose=%s in %.1f ms | GPU alloc: %.2f GiB\n",
                is_xedraft_ ? "xedraft-q4" : "dflash2-q4",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads,
                cfg_.block_size, cfg_.sliding_window, cfg_.is_causal ? 1 : 0, taps.c_str(), head_name, head_v_,
                head_cover.c_str(), proj_name, attn_name, ingest_name,
                fused_head_ ? "fused-top16" : use_topk16_ ? "q4df_topk16" : "qwen4_topk64",
                host_sel_ ? "host" : "gpu",
                use_graph_ ? "graph" : "eager", ms, l0_.alloc_device_bytes_ / 1073741824.0);
    if (is_xedraft_) {
        const char* ba_name = xe_bidir_attn_ ? "bidirectional" : "causal_open";
        if (is_xedraft_v2()) {
            std::printf("[xedraft-q4] format_version=2 conv_group_size=%d transfer=%s block_attn=%s hint_max_len=%d "
                        "hints=%d(host_cb=%d,min=%d,inj=%d) passes=%d filter=%d(p=%.2f) conf_temp=%d selector=%d(k=%d)\n",
                        cfg_.conv_group_size, xedraft_cfg_.injection_transfer.c_str(), ba_name,
                        xedraft_cfg_.hint_max_len, xe_hints_ ? 1 : 0, xe_host_copy_bonus_ ? 1 : 0,
                        xe_min_hint_match_, xe_copy_inject_min_len_, xe_passes_,
                        xe_sample_filter_ ? 1 : 0, xe_proposal_top_p_, xe_use_conf_temp_ ? 1 : 0,
                        xe_use_selector_ ? 1 : 0, xe_sel_n_prev_);
        } else {
            std::printf("[xedraft-q4] format_version=%d inj_rank=%d block_attn=%s hint_max_len=%d hints=%d passes=%d\n",
                        xedraft_cfg_.format_version, xedraft_cfg_.injection_rank, ba_name, xedraft_cfg_.hint_max_len,
                        xe_hints_ ? 1 : 0, xe_passes_);
        }
    }
    if (tp_size() > 1) {
        std::printf("[dflash2-q4] XE_DFLASH_TP=1: split over %d GPUs (%s all-reduce), per GPU Hq=%d Hkv=%d I=%d, "
                    "head rows %d + %d, selector codebooks in host RAM | GPU 1 alloc: %.2f GiB\n",
                    tp_size(), tp_group_->peer_p2p_ ? "P2P" : "host-WC", tp_plan_.num_heads_local,
                    tp_plan_.num_kv_heads_local, tp_plan_.intermediate_local, ranks_[0]->head_v_, ranks_[1]->head_v_,
                    ranks_[1]->l0_.alloc_device_bytes_ / 1073741824.0);
    }
    if (small_xmx_) std::printf("[dflash2-q4] small BF16 XMX conv and selector projections enabled\n");
    if (!cfg_.dspine_gate_tensor.empty()) {
        std::printf("[dflash2-q4] DSpine injection: elementwise gate %s, ping-pong residual\n", cfg_.dspine_gate_tensor.c_str());
    }
    if (adaptive_k_ || async_commit_ || defer_ctx_ || chain_enabled_ || batch_propose_) {
        std::printf("[dflash2-q4-flags] adaptive_k=%d async_commit=%d defer_ctx=%d chain=%d batch_propose=%d ring_cap=%d\n",
                    adaptive_k_ ? 1 : 0, async_commit_ ? 1 : 0, defer_ctx_ ? 1 : 0,
                    chain_enabled_ ? 1 : 0, batch_propose_ ? 1 : 0, ring_cap_);
    }
}

void Qwen4DFlash2Drafter::RankCtx::load_kernels(const std::string& kernel_dir) {
    const std::string flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const std::string flags128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
    mod_df2_      = l0_.load_module(kernel_dir, "qwen3_dflash2", flags);
    mod_q4df_     = l0_.load_module(kernel_dir, "qwen4_dflash2", flags);
    mod_q4df_128_ = l0_.load_module(kernel_dir, "qwen4_dflash2_decode128", flags128);
    k_rmsnorm_            = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_        = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_gconv_              = l0_.get_kernel(mod_df2_, "dflash2_grouped_conv_bf16");
    k_ctx_kv_             = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_bf16_to_f32_        = l0_.get_kernel(mod_df2_, "dflash2_bf16_to_f32");
    k_taps_gather_        = l0_.get_kernel(mod_q4df_, "q4df_taps_gather_bf16");
    k_taps_gather_dev_    = l0_.get_kernel(mod_q4df_128_, "q4df_taps_gather_dev_bf16");
    k_ctx_kv_dev_         = l0_.get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_bf16");
    k_taps_gather_rows_   = l0_.try_get_kernel(mod_q4df_128_, "q4df_taps_gather_rows_bf16");
    k_ctx_kv_rows_bf16_   = l0_.try_get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_rows_bf16");
    k_ctx_kv_rows_i8_     = l0_.try_get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_rows_i8");
    k_gconv_masked_       = l0_.try_get_kernel(mod_q4df_128_, "q4df_gconv_masked_bf16");
    k_post_inj_masked_    = l0_.try_get_kernel(mod_q4df_128_, "q4df_gconv_post_add_rmsnorm_inj_masked_bf16");
    k_qkv_rope_pos_       = l0_.try_get_kernel(mod_q4df_128_, "q4df_qkv_norm_rope_pos_bf16");
    for (ze_kernel_handle_t k : {k_ctx_kv_rows_bf16_, k_ctx_kv_rows_i8_}) {
        if (k != nullptr) {
            ze_check(zeKernelSetIndirectAccess(k, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE),
                     "zeKernelSetIndirectAccess(dflash2_ctx_kv_rows)");
        }
    }
    k_taps_actq8_dev_     = l0_.get_kernel(mod_q4df_128_, "q4df_taps_gather_actq8_dev");
    k_rmsnorm_actq8_      = l0_.get_kernel(mod_q4df_128_, "q4df_rmsnorm_actq8");
    k_gconv_pre_actq8_    = l0_.get_kernel(mod_q4df_128_, "q4df_gconv_pre_actq8");
    k_silu_mul_actq8_     = l0_.get_kernel(mod_q4df_128_, "q4df_silu_mul_actq8");
    k_attn_merge_actq8_   = l0_.get_kernel(mod_q4df_128_, "q4df_attn_merge_actq8");
    k_gconv_post_add_rms_ = l0_.get_kernel(mod_q4df_128_, "q4df_gconv_post_add_rmsnorm_bf16");
    k_i8_dpas_nosplit_    = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_nosplit");
    k_i8_dpas_ks8_        = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks8");
    k_i8_dpas_ks16_       = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks16");
    // 256-GRF build: IGC 2.41 and 2.43 spill this kernel at 128 GRF. The drafter launches at most 32 of its
    // 16-thread work-groups, so the smaller thread count per Xe-core costs no occupancy.
    k_block_attn_xmx_     = l0_.get_kernel(mod_q4df_, "q4df_block_attn_xmx_bf16");
    // Opt-in kernels: looked up only when used, so packs built before them still serve the default path.
    const auto need = [](ze_kernel_handle_t k, const char* name) {
        if (k == nullptr) df_fail(std::string("kernel pack lacks ") + name + ": rebuild with kernels/build_all.sh");
    };
    if (d_.is_xedraft_) {
        if (d_.is_xedraft_v2()) {
            k_post_inj_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_gconv_post_add_rmsnorm_inj_bf16");
            need(k_post_inj_, "q4df_gconv_post_add_rmsnorm_inj_bf16");
        } else {
            k_add_rmsnorm_inj_ = l0_.try_get_kernel(mod_df2_, "dflash2_add_rmsnorm_inj_bf16");
            need(k_add_rmsnorm_inj_, "dflash2_add_rmsnorm_inj_bf16");
        }
        if (d_.kv_i8_) {
            k_block_attn_m16_open_i8_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_open_i8kv");
            need(k_block_attn_m16_open_i8_, "q4df_block_attn_xmx_m16_open_i8kv");
            k_ctx_kv_dev_i8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_i8");
            need(k_ctx_kv_dev_i8_, "q4df_ctx_kv_norm_rope_store_dev_i8");
        } else if (!d_.use_xmx_attn_) {
            k_attn_split_open_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_split_open_bf16");
            need(k_attn_split_open_, "q4df_block_attn_split_open_bf16");
        } else {
            k_block_attn_m16_open_bf16_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_open_bf16");
            need(k_block_attn_m16_open_bf16_, "q4df_block_attn_xmx_m16_open_bf16");
        }
    } else if (d_.kv_i8_) {
        // 256-GRF build: the 16-row accumulators spill at 128 GRF (kernels/build_all.sh records the counts).
        k_block_attn_m16_i8_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_i8kv");
        need(k_block_attn_m16_i8_, "q4df_block_attn_xmx_m16_i8kv");
        k_ctx_kv_dev_i8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_i8");
        need(k_ctx_kv_dev_i8_, "q4df_ctx_kv_norm_rope_store_dev_i8");
    } else if (d_.b16_) {
        k_block_attn_m16_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_bf16");
        need(k_block_attn_m16_, "q4df_block_attn_xmx_m16_bf16");
    }
    if (!d_.cfg_.dspine_gate_tensor.empty()) {
        k_post_inj_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_gconv_post_add_rmsnorm_inj_bf16");
        need(k_post_inj_, "q4df_gconv_post_add_rmsnorm_inj_bf16");
    }
    if (d_.m16_proj_ && d_.use_fast_proj_ &&
        (d_.b16_ || dspine_m16_proj_explicit_on() || d_.scratch_rows_ > kDraftSliceRows)) {
        k_i8_dpas_m16_nosplit_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_nosplit");
        k_i8_dpas_m16_ks8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_ks8");
        k_i8_dpas_m16_ks16_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_ks16");
        if (d_.b16_ || dspine_m16_proj_explicit_on()) {
            need(k_i8_dpas_m16_nosplit_, "q4df_i8_dpas_m16_nosplit");
            need(k_i8_dpas_m16_ks8_, "q4df_i8_dpas_m16_ks8");
            need(k_i8_dpas_m16_ks16_, "q4df_i8_dpas_m16_ks16");
        }
    }
    k_attn_split_         = l0_.get_kernel(mod_q4df_, "q4df_block_attn_split_bf16");
    k_attn_merge_         = l0_.get_kernel(mod_q4df_, "q4df_attn_merge_bf16");
    k_qkv_rope_           = l0_.get_kernel(mod_q4df_, "q4df_qkv_norm_rope_bf16");
    k_score_edges_        = l0_.get_kernel(mod_q4df_, "q4df_score_all_edges_f32");
    k_topk16_s1_          = l0_.get_kernel(mod_q4df_, "q4df_topk16_s1");
    k_topk16_s2_          = l0_.get_kernel(mod_q4df_, "q4df_topk16_s2");
    k_head_gather_        = l0_.get_kernel(mod_q4df_, "q4df_head_gather_rows");
    k_remap_ids_          = l0_.get_kernel(mod_df2_, "dflash2_remap_ids");
    k_silu_mul_           = l0_.get_kernel(target_.mod_ops_, "silu_mul_bf16");
    k_topk64_s1_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_topk64_s1");
    k_topk64_s2_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_topk64_s2");
    if (!env_switch("XE_DFLASH_TOPK64_SLOW")) {
        k_topk64_s1_fast_ = l0_.try_get_kernel(target_.mod_q4_128_, "qwen4_topk64_s1_fast");
        k_topk64_s2_fast_ = l0_.try_get_kernel(target_.mod_q4_128_, "qwen4_topk64_s2_fast");
    }
    k_actq8_              = l0_.get_kernel(target_.mod_q4_128_, "qwen4_actq8_rows");
    k_i8_dpas_            = l0_.get_kernel(target_.mod_q4_128_, "qwen4_i8_vnni_dpas_m8");
    k_lmh_actq8_          = l0_.get_kernel(target_.mod_q4_128_, "qwen4_lm_head_actq8");
    k_lmh_i8_             = l0_.get_kernel(target_.mod_q4_128_, "qwen4_lm_head_i8_vnni_dpas");
    k_lmh_bf16_           = l0_.get_kernel(target_.mod_ops_, "lm_head_bf16_gemv_softcap");
    if (d_.tp_size() > 1) {
        k_tp_ar_host_small_ = l0_.get_kernel(target_.mod_q4_128_, "qwen4_tp_ar_host_small_bf16");
        k_tp_ar_small_rows_ = l0_.try_get_kernel(target_.mod_q4_128_, "qwen4_tp_ar_small_rows_bf16");
        k_tp_ar_small_      = l0_.get_kernel(target_.mod_q4_128_, "qwen4_tp_ar_small_bf16");
    }
    // The block-indexed head: every XE_DFLASH_HEAD_INPLACE=1 step, 9..16-row heads when XE_DF_M16_PROJ is on,
    // and the batched multi-slot leader (reads shared static rows once across all active slots).
    const bool req_blk_head = d_.head_inplace_ || (d_.b16_ && d_.m16_proj_);
    if (!d_.head_w4_ && !d_.fused_head_ &&
        (req_blk_head || (d_.scratch_rows_ > kDraftSliceRows && d_.tp_size() == 1))) {
        k_lmh_blk_m8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_lm_head_inplace_m8");
        k_lmh_blk_m16_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_lm_head_inplace_m16");
        if (req_blk_head) {
            need(k_lmh_blk_m8_, "q4df_i8_lm_head_inplace_m8");
            need(k_lmh_blk_m16_, "q4df_i8_lm_head_inplace_m16");
        }
    }
    if (!(d_.use_w4_ || d_.small_xmx_ || d_.fused_head_)) return;
    const auto xmx = l0_.load_module(kernel_dir, "dflash_xmx", flags128);
    if (d_.use_w4_) {
        k_w4_m8_ = l0_.get_kernel(xmx, "q4df_w4_m8");
        k_w4_m16_ = l0_.get_kernel(xmx, "q4df_w4_m16");
        k_w4_swiglu_ = l0_.get_kernel(xmx, "q4df_w4_swiglu_m8");
        k_w4_swiglu_m16_ = l0_.try_get_kernel(xmx, "q4df_w4_swiglu_m16");
    }
    if (d_.small_xmx_) {
        k_small_xmx_ = l0_.get_kernel(xmx, "q4df_small_bf16_m8");
        k_small_xmx_m16_ = l0_.try_get_kernel(xmx, "q4df_small_bf16_m16");
    }
    if (d_.head_w4_) {
        k_head_w4_ = l0_.get_kernel(xmx, "q4df_head_w4_top16");
        k_gather_w4_ = l0_.get_kernel(xmx, "q4df_head_gather_w4");
    } else if (d_.fused_head_) {
        k_head_i8_top16_ = l0_.get_kernel(xmx, "q4df_head_i8_top16");
    }
}

void Qwen4DFlash2Drafter::init_compact_head(int n_fixed, const std::string& target_dir, const std::string& vocab_map,
                                            const Qwen4DFlash2Drafter* shared) {
    const int V = cfg_.vocab_size;
    const int H = cfg_.hidden_size;
    if (!target_.use_int8_lmh_) df_fail("the compact draft head copies INT8 target head rows: unset XE_BF16_LMH");
    if (target_.vocab_start_ != 0) df_fail("the compact draft head needs the head shard that starts at id 0");

    std::vector<int> mapped;
    if (!vocab_map.empty()) {
        mapped = load_dflash_vocab_map(vocab_map, V);
    } else {
        mapped.resize(n_fixed);
        std::iota(mapped.begin(), mapped.end(), 0);
    }
    // n_fixed == 0 with a map keeps every file id. The no-map path always passes n_fixed == mapped.size().
    const int ring_n = env_int("XE_DFLASH_COMPACT_RING", 4096, 0, 4096);
    if (head_inplace_) {
        // XE_DFLASH_HEAD_INPLACE=1: the fixed rows are whole 16-row blocks of the target head, read in place. The
        // fixed ids widen to the union of their blocks; the rest of the map keeps its order and seeds the ring.
        if (n_fixed > (int)mapped.size()) {
            dflash_vocab_fail("XE_DFLASH_COMPACT_V=" + std::to_string(n_fixed) + " exceeds the " +
                              std::to_string(mapped.size()) + " ids in --dflash-vocab-map");
        }
        InPlaceMap widened = widen_map_in_place(mapped, n_fixed, target_.vocab_local_, V, kInPlaceMaxReadAmp);
        mapped.swap(widened.ids);
        n_fixed = widened.n_fixed;
        inplace_read_amp_ = widened.read_amplification;
    }
    // Validates the whole map. A one-GPU drafter runs this table as is.
    DflashCompactState whole = make_dflash_compact_state(mapped, n_fixed, ring_n, V);
    static_n_ = whole.static_n;
    ring_n_ = whole.ring_n;
    if (!vocab_map.empty() && (int)mapped.size() > static_n_ && ring_n_ > 0) {
        const int from_tail = std::min(ring_n_, (int)mapped.size() - static_n_);
        std::printf("[dflash2-q4] compact ring keeps the next %d vocab-map ids after the %d fixed rows\n",
                    from_tail, static_n_);
    }
    const auto head_bytes = [&](size_t rows) {
        const size_t pad = (rows + 15) / 16 * 16;
        return pad * (head_w4_ ? H / 2 : H) + pad * (head_w4_ ? H / 128 : 1) * sizeof(float) + pad * 4 + rows * 8;
    };
    // In place, only the ring is copied; the id table still covers every row.
    const size_t copied_rows = head_inplace_ ? (size_t)whole.ring_n : whole.slot_id.size();
    const TensorView* lm = nullptr;
    SafetensorsStore st;
    const auto target_lm_head = [&]() {
        if (lm == nullptr) {
            if (target_dir.empty()) df_fail("the compact draft head under TP needs the target checkpoint dir");
            st.open_dir(target_dir);
            lm = &expect_bf16(st, "lm_head.weight", {V, H});
        }
        return reinterpret_cast<const uint16_t*>(lm->data);
    };
    const auto read_local_rows = [](RankCtx& rk, int split) {
        rk.head_split_ = split;
        rk.head_w0_ = rk.head_w1_ = rk.target_.lm_head_i8_w_;
        rk.head_sc0_ = rk.head_sc1_ = rk.target_.lm_head_i8_sc_;
    };

    if (tp_size() == 1) {
        // Under TP this rank's target head holds ids [0, vocab_local_) only. Higher ids the head can hold (a fixed id,
        // or any ring id) come from INT8 rows of lm_head.weight [vocab_local_, V), quantized by the same row-wise
        // routine as the owning rank's head, so their bits match it. Later slots reuse that block.
        RankCtx& rk = *ranks_[0];
        const int split = target_.vocab_local_;
        read_local_rows(rk, split);
        bool need_far = false;
        if (split < V) {
            if (ring_n_ > 0) need_far = true;
            else {
                for (int s = 0; s < static_n_; ++s) {
                    if (whole.slot_id[s] >= split) { need_far = true; break; }
                }
            }
        }
        const RankCtx* src = shared ? shared->ranks_[0].get() : nullptr;
        const bool reuse_far = need_far && src && src->far_.q_pack && src->head_split_ == split;
        const size_t far_bytes = (need_far && !reuse_far) ? (size_t)(V - split) * (H + 4) : 0;
        l0_.check_vram_budget(head_bytes(copied_rows) + whole.slot_id.size() * 4 + far_bytes,
                              "DFlash2 (Qwen4) compact draft head");
        if (reuse_far) {
            rk.far_ = src->far_;
        } else if (need_far) {
            rk.far_ = upload_bf16_rows_as_int8_vnni(l0_, target_lm_head() + (size_t)split * H, V - split, H);
        }
        if (rk.far_.q_pack) {
            rk.head_w1_ = rk.far_.q_pack;
            rk.head_sc1_ = rk.far_.d_row;
        }
        rk.build_compact_head(std::move(whole));
        head_v_ = rk.head_v_;
        return;
    }

    // XE_DFLASH_TP=1: half the fixed rows and an owner-local ring per GPU, so no GPU keeps far rows.
    if (static_n_ < 32) df_fail("XE_DFLASH_TP=1 needs at least 32 fixed compact-head ids (16 per GPU)");
    const int split = ranks_[1]->target_.vocab_start_;
    if (split != ranks_[0]->target_.vocab_local_ || split + ranks_[1]->target_.vocab_local_ != V) {
        df_fail("TP vocab shards do not tile [0, V)");
    }
    std::vector<int> starts, locals;
    for (auto& rk : ranks_) {
        if (!rk->target_.use_int8_lmh_) df_fail("the compact draft head needs the INT8 target head on every rank");
        starts.push_back(rk->target_.vocab_start_);
        locals.push_back(rk->target_.vocab_local_);
    }
    const auto shards = df_partition_compact_head(mapped, static_n_, ring_n_, V, starts, locals);
    fixed_mask_.assign((size_t)V, 0);
    for (int s = 0; s < static_n_; ++s) fixed_mask_[(size_t)whole.slot_id[s]] = 1;
    ring_n_ = 0;
    for (int r = 0; r < 2; ++r) {
        RankCtx& rk = *ranks_[(size_t)r];
        const Q4DFlash2CompactShard& sh = shards[(size_t)r];
        DflashCompactState state = make_dflash_compact_state(sh.mapped, sh.static_n, sh.ring_n(), V);
        ring_n_ += state.ring_n;
        read_local_rows(rk, split);
        // Fixed rows owned by the peer are read only now: quantize them from the checkpoint into a temporary
        // block (same routine, same bits as the owner's head), gather, free.
        int max_remote = -1;
        for (int s = 0; s < state.static_n; ++s) {
            const int id = state.slot_id[(size_t)s];
            if ((id < split) != (r == 0)) max_remote = std::max(max_remote, id);
        }
        Q4Linear remote;
        const int lo = (r == 0) ? split : 0;
        const int rows = max_remote < 0 ? 0 : std::min(V, (max_remote + 16) / 16 * 16) - lo;
        rk.l0_.check_vram_budget(head_bytes(state.slot_id.size()) + (size_t)rows * (H + 4),
                                 "DFlash2 (Qwen4) compact draft head shard");
        if (rows > 0) {
            remote = upload_bf16_rows_as_int8_vnni(rk.l0_, target_lm_head() + (size_t)lo * H, rows, H);
            (r == 0 ? rk.head_w1_ : rk.head_w0_) = remote.q_pack;
            (r == 0 ? rk.head_sc1_ : rk.head_sc0_) = remote.d_row;
        }
        rk.build_compact_head(std::move(state));
        if (rows > 0) {
            read_local_rows(rk, split); // ring ids are all local from here on
            rk.l0_.free_device(remote.q_pack, (size_t)rows * H);
            rk.l0_.free_device(remote.d_row, (size_t)rows * sizeof(float));
        }
        head_v_ += rk.head_v_;
    }
}

void Qwen4DFlash2Drafter::init_xedraft_head(const std::string& draft_dir, const std::string& target_dir,
                                            const std::string& vocab_map, const Qwen4DFlash2Drafter* shared) {
    const int V = cfg_.vocab_size;
    const int H = cfg_.hidden_size;
    const std::string vm_path = !vocab_map.empty()
        ? vocab_map
        : (draft_dir + "/" + (xedraft_cfg_.vocab_map_file.empty() ? std::string(kDflashVocabMapFile)
                                                                  : xedraft_cfg_.vocab_map_file));
    std::vector<int> mapped = verify_xedraft_vocab_map_file(vm_path, xedraft_cfg_, V);

    RankCtx& rk = *ranks_[0];
    if (target_.lm_head_exl3_.is_exl3) {
        if (tp_size() > 1) {
            df_fail("XeDraft EXL3 head does not support XE_DFLASH_TP=1 (run with default rank-0 drafter under --tp 2)");
        }
        if (!exl3_compact_head_) {
            head_ = Head::TargetExl3;
            head_inplace_ = false;
            static_n_ = 0;
            ring_n_ = 0;
            rk.head_v_ = target_.vocab_local_;
            rk.head_id_offset_ = target_.vocab_start_;
            rk.lm_wg_ = (rk.head_v_ + 127) / 128;
            head_v_ = rk.head_v_;
            return;
        }
        // Unpack EXL3 lm_head.trellis once on rank 0 into a shared INT8 VNNI table (far_), then serve a
        // compact in-place head + 4096-token dynamic context ring (unlocks --tp 2 and fast compact INT8 on EXL3).
        head_ = Head::CompactInt8;
        const int ring_n = env_int("XE_DFLASH_COMPACT_RING", 4096, 0, 4096);
        const RankCtx* src = shared ? shared->ranks_[0].get() : nullptr;
        const bool reuse_far = (src != nullptr && src->far_.q_pack != nullptr && src->head_split_ == 0);
        const size_t far_bytes = reuse_far ? 0 : (size_t)V * (size_t)(H + 4);
        const bool use_inplace = head_inplace_ && rk.k_lmh_blk_m8_ != nullptr && rk.k_lmh_blk_m16_ != nullptr;
        head_inplace_ = use_inplace;
        if (use_inplace) {
            InPlaceMap widened = widen_map_in_place(mapped, (int)mapped.size(), V, V, kInPlaceMaxReadAmp);
            mapped.swap(widened.ids);
            static_n_ = widened.n_fixed;
            inplace_read_amp_ = widened.read_amplification;
        } else {
            static_n_ = (int)mapped.size();
        }
        DflashCompactState whole = make_dflash_compact_state(mapped, static_n_, ring_n, V);
        ring_n_ = whole.ring_n;
        const size_t copy_rows = use_inplace ? (size_t)ring_n_ : whole.slot_id.size();
        const size_t copy_pad = (copy_rows + 15) / 16 * 16;
        const size_t head_bytes_need = copy_pad * (size_t)(H + 4) + whole.slot_id.size() * 8 +
                                       ((size_t)(static_n_ + ring_n_) / kHeadBlockRows) * 4 + far_bytes;
        l0_.check_vram_budget(head_bytes_need, "XeDraft EXL3 compact INT8 head");
        if (reuse_far) {
            rk.far_ = src->far_;
        } else {
            if (target_dir.empty()) df_fail("XeDraft EXL3 compact head needs the target checkpoint dir");
            SafetensorsStore st;
            st.open_dir(target_dir);
            if (!st.has("lm_head.trellis") || !st.has("lm_head.suh") || !st.has("lm_head.svh")) {
                df_fail("XeDraft EXL3 compact head requires lm_head.{trellis,suh,svh} in target checkpoint");
            }
            const TensorView& tr = st.get("lm_head.trellis");
            if (tr.shape.size() != 3 || tr.dtype != "I16") {
                df_fail("XeDraft EXL3 compact head: invalid lm_head.trellis rank/dtype");
            }
            const int bits2 = static_cast<int>(tr.shape[2] / 8);
            const int full_K = static_cast<int>(tr.shape[0] * 16);
            const int full_N = static_cast<int>(tr.shape[1] * 16);
            if (!exl3_valid_bits2(bits2) || full_K < H || full_N < V) {
                df_fail("XeDraft EXL3 compact head: lm_head.trellis geometry/bits2 mismatch");
            }
            auto read_f32_vec = [&](const TensorView& tv, int expected_len, const char* name) {
                if (tv.shape.size() != 1 || tv.shape[0] != expected_len) {
                    df_fail(std::string("XeDraft EXL3 compact head: invalid shape for ") + name);
                }
                std::vector<float> out((size_t)expected_len);
                if (tv.dtype == "F32") {
                    std::memcpy(out.data(), tv.data, (size_t)expected_len * sizeof(float));
                } else if (tv.dtype == "F16") {
                    const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
                    for (int i = 0; i < expected_len; ++i) out[(size_t)i] = exl3_f16_to_f32(p[i]);
                } else if (tv.dtype == "BF16") {
                    const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
                    for (int i = 0; i < expected_len; ++i) out[(size_t)i] = exl3_bf16_to_f32(p[i]);
                } else {
                    df_fail(std::string("XeDraft EXL3 compact head: unsupported dtype for ") + name + ": " + tv.dtype);
                }
                return out;
            };
            const std::vector<float> suh = read_f32_vec(st.get("lm_head.suh"), full_K, "lm_head.suh");
            const std::vector<float> svh = read_f32_vec(st.get("lm_head.svh"), full_N, "lm_head.svh");
            std::vector<uint16_t> lm_bf16((size_t)V * (size_t)H);
            const int n_thr = std::max(1, std::min(16, (int)std::max(1u, std::thread::hardware_concurrency())));
            exl3_unpack_matrix_bf16_crop(reinterpret_cast<const uint16_t*>(tr.data),
                                         suh.data(), svh.data(), full_K, full_N, H, V, bits2,
                                         lm_bf16.data(), n_thr);
            rk.far_ = upload_bf16_rows_as_int8_vnni(l0_, lm_bf16.data(), V, H);
        }
        rk.head_split_ = 0;
        rk.head_w0_ = rk.head_w1_ = rk.far_.q_pack;
        rk.head_sc0_ = rk.head_sc1_ = rk.far_.d_row;
        rk.build_compact_head(std::move(whole));
        head_v_ = rk.head_v_;
        return;
    }
    if (target_.use_int8_lmh_) {
        if (target_.vocab_start_ != 0) df_fail("XeDraft compact head needs the target head shard starting at id 0");
        head_ = Head::CompactInt8;
        const int split = target_.vocab_local_;
        bool all_local = true;
        for (int id : mapped) {
            if (id >= split) { all_local = false; break; }
        }
        const int ring_n = env_int("XE_DFLASH_COMPACT_RING", 4096, 0, 4096);
        if (head_inplace_ && all_local && split == V) {
            InPlaceMap widened = widen_map_in_place(mapped, (int)mapped.size(), split, V, kInPlaceMaxReadAmp);
            mapped.swap(widened.ids);
            static_n_ = widened.n_fixed;
            inplace_read_amp_ = widened.read_amplification;
            DflashCompactState whole = make_dflash_compact_state(mapped, static_n_, ring_n, V);
            ring_n_ = whole.ring_n;
            rk.head_split_ = split;
            rk.head_w0_ = rk.head_w1_ = target_.lm_head_i8_w_;
            rk.head_sc0_ = rk.head_sc1_ = target_.lm_head_i8_sc_;
            const size_t ring_pad = ((size_t)ring_n_ + 15) / 16 * 16;
            const size_t ring_bytes = ring_pad * (size_t)(H + 4) + (size_t)ring_n_ * 8;
            l0_.check_vram_budget(whole.slot_id.size() * sizeof(int) +
                                      ((size_t)(static_n_ + ring_n_) / kHeadBlockRows) * 4 + ring_bytes,
                                  "XeDraft in-place head tables + context ring");
            rk.build_compact_head(std::move(whole));
            head_v_ = rk.head_v_;
            return;
        }
        // Fallback to copied compact INT8 head (e.g. TP=2 rank-0 shard where split < V,
        // or explicit XE_DFLASH_HEAD_INPLACE=0).
        head_inplace_ = false;
        DflashCompactState whole = make_dflash_compact_state(mapped, (int)mapped.size(), ring_n, V);
        static_n_ = whole.static_n;
        ring_n_ = whole.ring_n;
        rk.head_split_ = split;
        rk.head_w0_ = rk.head_w1_ = target_.lm_head_i8_w_;
        rk.head_sc0_ = rk.head_sc1_ = target_.lm_head_i8_sc_;
        const bool need_far = !all_local || (split < V && ring_n_ > 0);
        const RankCtx* src = shared ? shared->ranks_[0].get() : nullptr;
        const bool reuse_far = need_far && src && src->far_.q_pack && src->head_split_ == split;
        const size_t pad = (whole.slot_id.size() + 15) / 16 * 16;
        const size_t far_bytes = (need_far && !reuse_far) ? (size_t)(V - split) * (H + 4) : 0;
        l0_.check_vram_budget(pad * (size_t)(H + 4) + pad * 4 + whole.slot_id.size() * 8 + far_bytes,
                              "XeDraft compact INT8 head");
        if (reuse_far) {
            rk.far_ = src->far_;
        } else if (need_far) {
            if (target_dir.empty()) df_fail("XeDraft compact head under TP needs the target checkpoint dir");
            SafetensorsStore st;
            st.open_dir(target_dir);
            const TensorView* lm = &expect_bf16(st, "lm_head.weight", {V, H});
            rk.far_ = upload_bf16_rows_as_int8_vnni(
                l0_, reinterpret_cast<const uint16_t*>(lm->data) + (size_t)split * H, V - split, H);
        }
        if (rk.far_.q_pack) {
            rk.head_w1_ = rk.far_.q_pack;
            rk.head_sc1_ = rk.far_.d_row;
        }
        rk.build_compact_head(std::move(whole));
        head_v_ = rk.head_v_;
        return;
    }

    // Target has no INT8 lm_head (--bf16-head / XE_BF16_LMH=1): clean BF16 compact fallback.
    head_ = Head::CompactBf16;
    head_inplace_ = false;
    static_n_ = (int)mapped.size();
    ring_n_ = 0;
    rk.head_v_ = static_n_;
    rk.lm_wg_ = (rk.head_v_ + 7) / 8;
    head_v_ = rk.head_v_;
    if (shared && shared->ranks_[0]->d_head_bf16_ != nullptr) {
        rk.d_head_bf16_ = shared->ranks_[0]->d_head_bf16_;
        rk.d_head_ids_ = shared->ranks_[0]->d_head_ids_;
        return;
    }
    const size_t w_bytes = (size_t)head_v_ * (size_t)H * sizeof(uint16_t);
    const size_t id_bytes = (size_t)head_v_ * sizeof(int);
    l0_.check_vram_budget(w_bytes + id_bytes, "XeDraft compact BF16 head");
    rk.d_head_ids_ = l0_.alloc_device(id_bytes, 64);
    l0_.h2d(rk.d_head_ids_, mapped.data(), id_bytes);
    l0_.sync();
    rk.d_head_bf16_ = l0_.alloc_device(w_bytes, 64);
    if (!target_dir.empty()) {
        SafetensorsStore st;
        st.open_dir(target_dir);
        const TensorView* lm = &expect_bf16(st, "lm_head.weight", {V, H});
        const auto* src_lm = reinterpret_cast<const uint16_t*>(lm->data);
        std::vector<uint16_t> gathered((size_t)head_v_ * (size_t)H);
        for (int r = 0; r < head_v_; ++r) {
            std::memcpy(gathered.data() + (size_t)r * H, src_lm + (size_t)mapped[(size_t)r] * H, (size_t)H * 2);
        }
        l0_.h2d(rk.d_head_bf16_, gathered.data(), w_bytes);
        l0_.sync();
    } else if (target_.lm_head_bf16_ != nullptr && target_.vocab_start_ == 0) {
        for (int r = 0; r < head_v_; ++r) {
            if (mapped[(size_t)r] >= target_.vocab_local_) {
                df_fail("XeDraft BF16 compact head id outside local target shard without target_dir");
            }
            l0_.d2d(static_cast<uint16_t*>(rk.d_head_bf16_) + (size_t)r * H,
                    static_cast<const uint16_t*>(target_.lm_head_bf16_) + (size_t)mapped[(size_t)r] * H,
                    (size_t)H * 2);
        }
        l0_.sync();
    } else {
        df_fail("XeDraft BF16 compact head needs target checkpoint dir or resident BF16 lm_head");
    }
    target_.imm_dirty_ = false;
}

void Qwen4DFlash2Drafter::RankCtx::build_compact_head(DflashCompactState state) {
    compact_ = std::move(state);
    head_v_ = (int)compact_.slot_id.size();
    lm_wg_ = (head_v_ + 127) / 128;
    head_copy0_ = d_.head_inplace_ ? compact_.static_n : 0;
    const int copy_rows = head_v_ - head_copy0_;
    const size_t H = (size_t)d_.cfg_.hidden_size;
    const size_t head_v_pad = ((size_t)head_v_ + 15) / 16 * 16;
    const size_t copy_pad = ((size_t)copy_rows + 15) / 16 * 16;
    const size_t weight_bytes = copy_pad * (d_.head_w4_ ? H / 2 : H);
    const size_t scale_bytes = copy_pad * (d_.head_w4_ ? H / 128 : 1) * sizeof(float);
    if (copy_pad > 0) {
        d_head_w_  = l0_.alloc_device(weight_bytes, 64);
        d_head_sc_ = l0_.alloc_device(scale_bytes, 64);
        // The lm-head kernels read whole 16-row blocks and mask rows >= head_v_: keep the padding rows zero.
        l0_.memset_zero(d_head_w_, weight_bytes);
        l0_.memset_zero(d_head_sc_, scale_bytes);
    }
    d_head_ids_   = l0_.alloc_device(head_v_pad * sizeof(int), 64);
    d_head_pairs_ = l0_.alloc_device((size_t)std::max(1, copy_rows) * 2 * sizeof(int), 64);
    h_head_pairs_ = static_cast<int*>(l0_.alloc_host((size_t)std::max(1, copy_rows) * 2 * sizeof(int), 64));
    l0_.memset_zero(d_head_ids_, head_v_pad * sizeof(int));
    std::vector<int32_t> in_place;
    if (head_copy0_ > 0) {
        // Row r < head_copy0_ is target row slot_id[r]: whole aligned blocks, as plan_in_place_blocks laid them out.
        if (head_copy0_ % kHeadBlockRows != 0) df_fail("in-place head rows are not whole 16-row blocks");
        for (int r = 0; r < head_copy0_; r += kHeadBlockRows) {
            const int id0 = compact_.slot_id[(size_t)r];
            for (int l = 0; l < kHeadBlockRows; ++l) {
                if (compact_.slot_id[(size_t)(r + l)] != id0 + l || id0 % kHeadBlockRows != 0) {
                    df_fail("in-place head row " + std::to_string(r + l) + " is not row " + std::to_string(l) +
                            " of an aligned target block");
                }
            }
            in_place.push_back(id0 / kHeadBlockRows);
        }
        l0_.h2d(d_head_ids_, compact_.slot_id.data(), (size_t)head_copy0_ * sizeof(int));
        l0_.sync();
    }
    if (k_lmh_blk_m16_ != nullptr) upload_head_table(head_block_table(in_place, copy_rows));
    for (int s = 0; s < copy_rows; ++s) {
        h_head_pairs_[2 * s] = s;
        h_head_pairs_[2 * s + 1] = compact_.slot_id[(size_t)(head_copy0_ + s)];
    }
    put_head_rows(copy_rows);
}

void Qwen4DFlash2Drafter::RankCtx::upload_head_table(const std::vector<int32_t>& table) {
    if (table.empty()) df_fail("empty draft head block table");
    head_blk_n_ = (int)table.size();
    d_head_blk_ = l0_.alloc_device(table.size() * sizeof(int32_t), 64);
    l0_.h2d(d_head_blk_, table.data(), table.size() * sizeof(int32_t));
    l0_.sync();
}

// h_head_pairs_ rows are relative to head_copy0_: the gather writes the copied block and ids [head_copy0_, ...).
void Qwen4DFlash2Drafter::RankCtx::put_head_rows(int n) {
    const int H = d_.cfg_.hidden_size;
    if (n > 0) {
        void* ids = static_cast<int*>(d_head_ids_) + head_copy0_;
        l0_.h2d(d_head_pairs_, h_head_pairs_, (size_t)n * 2 * sizeof(int));
        if (d_.head_w4_)
            l0_.launch(k_gather_w4_, (uint32_t)n, (uint32_t)(H / 128), 1, 16, 1, 1,
                       head_w0_, head_sc0_, head_w1_, head_sc1_, d_head_pairs_,
                       d_head_w_, d_head_sc_, ids, head_split_, H);
        else l0_.launch(k_head_gather_, (uint32_t)n, 1, 1, 64, 1, 1,
                   head_w0_, head_sc0_, head_w1_, head_sc1_, d_head_pairs_,
                   d_head_w_, d_head_sc_, ids, head_split_, H / 32);
    }
    // Sync before h_head_pairs_ is refilled and before a recorded propose() reads the head.
    l0_.sync();
    target_.imm_dirty_ = false;
}

void Qwen4DFlash2Drafter::RankCtx::update_head_rows(const std::vector<int>& rows) {
    if (rows.empty()) return;
    for (size_t m = 0; m < rows.size(); ++m) {
        // Only ring rows change, and the ring sits above every in-place row.
        if (rows[m] < head_copy0_) df_fail("compact head update names in-place row " + std::to_string(rows[m]));
        h_head_pairs_[2 * m] = rows[m] - head_copy0_;
        h_head_pairs_[2 * m + 1] = compact_.slot_id[(size_t)rows[m]];
    }
    put_head_rows((int)rows.size());
}

void Qwen4DFlash2Drafter::observe_tokens(const int* ids, int n) {
    if (n <= 0 || head_ != Head::CompactInt8 || ring_n_ <= 0) return;
    if (tp_size() == 1) {
        ranks_[0]->update_head_rows(dflash_compact_observe(ranks_[0]->compact_, ids, n));
        return;
    }
    const auto routed = df_route_observed(ids, n, fixed_mask_, ranks_[1]->head_split_);
    for (auto& rk : ranks_) {
        const std::vector<int>& mine = routed[(size_t)rk->rank_];
        rk->update_head_rows(dflash_compact_observe(rk->compact_, mine.data(), (int)mine.size()));
    }
}

void Qwen4DFlash2Drafter::commit_xedraft_history(int pos0, const int* ids, int n) {
    if (!is_xedraft_ || !ids || n <= 0) return;
    // Skip any leading tokens already committed (idempotent across prompt/prefix-cache boundaries).
    const int skip = std::max(0, xe_hist_pos_ - pos0);
    if (skip >= n) return;
    if (pos0 > xe_hist_pos_) {
        // Guard against an unexpected logical jump (e.g. unhooked rewind): reset tail cleanly to avoid shifted n-grams.
        xe_hist_.clear();
        xe_hash_hist_.reset();
        xe_hist_pos_ = pos0;
    }
    xe_hist_.push(ids + skip, n - skip);
    xe_hash_hist_.append(ids + skip, n - skip);
    xe_hist_pos_ = pos0 + n;
    ar32_warmed_ = false;
}

void Qwen4DFlash2Drafter::reset_history_to(const int* ids, int n) {
    if (!is_xedraft_) return;
    xe_hist_.clear();
    xe_hash_hist_.reset();
    xe_hist_pos_ = 0;
    ar32_warmed_ = false;
    if (ids && n > 0) {
        xe_hist_.push(ids, n);
        xe_hash_hist_.assign(ids, static_cast<size_t>(n));
        xe_hist_pos_ = n;
    }
}

void Qwen4DFlash2Drafter::setup_tp_allreduce() {
    tp_slot_stride_ = 8 * cfg_.hidden_size; // largest block: 8 rows x H BF16 per rank per slot
    const int tp = tp_size();
    const size_t recv_bytes = (size_t)2 * tp * tp_slot_stride_ * 2u;
    const ze_kernel_indirect_access_flags_t ind =
        ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST | ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED;
    for (auto& rk : ranks_) {
        rk->d_tp_epoch_ = rk->l0_.alloc_device(Qwen4Engine::kTpEpochBytes, 64);
        rk->d_tp_err_   = rk->l0_.alloc_host(64, 64);
        rk->l0_.memset_zero(rk->d_tp_epoch_, Qwen4Engine::kTpEpochBytes);
        std::memset(rk->d_tp_err_, 0, 64);
    }
    if (!tp_group_->peer_p2p_) {
        h_tp_flags_bytes_ = (size_t)tp * 64u * 32u * sizeof(uint32_t);
        h_tp_recv_  = l0_.alloc_host_wc(recv_bytes, 64);
        h_tp_flags_ = l0_.alloc_host_wc(h_tp_flags_bytes_, 64);
        std::memset(h_tp_flags_, 0, h_tp_flags_bytes_);
        for (auto& rk : ranks_) {
            ze_check(zeKernelSetIndirectAccess(rk->k_tp_ar_host_small_, ind), "zeKernelSetIndirectAccess(df_tp_host)");
            rk->l0_.sync();
        }
        return;
    }
    const size_t flag_bytes = (size_t)tp * sizeof(uint32_t);
    std::vector<uint64_t> recv_ptrs((size_t)tp), flag_ptrs((size_t)tp);
    for (auto& rk : ranks_) {
        rk->d_tp_recv_       = rk->l0_.alloc_device_peer(recv_bytes, 64);
        rk->d_tp_flags_      = rk->l0_.alloc_device_peer(flag_bytes, 64);
        rk->d_tp_peer_bufs_  = rk->l0_.alloc_device((size_t)tp * sizeof(uint64_t), 64);
        rk->d_tp_peer_flags_ = rk->l0_.alloc_device((size_t)tp * sizeof(uint64_t), 64);
        rk->l0_.memset_zero(rk->d_tp_flags_, flag_bytes);
        recv_ptrs[(size_t)rk->rank_] = reinterpret_cast<uint64_t>(rk->d_tp_recv_);
        flag_ptrs[(size_t)rk->rank_] = reinterpret_cast<uint64_t>(rk->d_tp_flags_);
    }
    for (auto& rk : ranks_) {
        ze_check(zeKernelSetIndirectAccess(rk->k_tp_ar_small_, ind), "zeKernelSetIndirectAccess(df_tp_small)");
        if (rk->k_tp_ar_small_rows_ != nullptr) {
            ze_check(zeKernelSetIndirectAccess(rk->k_tp_ar_small_rows_, ind), "zeKernelSetIndirectAccess(df_tp_rows)");
        }
        for (auto& peer : ranks_) {
            ze_check(zeContextMakeMemoryResident(rk->l0_.context_, rk->l0_.device_, peer->d_tp_recv_, recv_bytes),
                     "zeContextMakeMemoryResident(df_peer_recv)");
            ze_check(zeContextMakeMemoryResident(rk->l0_.context_, rk->l0_.device_, peer->d_tp_flags_, flag_bytes),
                     "zeContextMakeMemoryResident(df_peer_flags)");
        }
        rk->l0_.h2d(rk->d_tp_peer_bufs_, recv_ptrs.data(), (size_t)tp * sizeof(uint64_t));
        rk->l0_.h2d(rk->d_tp_peer_flags_, flag_ptrs.data(), (size_t)tp * sizeof(uint64_t));
        rk->l0_.sync();
    }
}

void Qwen4DFlash2Drafter::reset_tp_sync_state() {
    for (auto& rk : ranks_) {
        rk->l0_.sync_queue();
        rk->l0_.sync();
        rk->target_.imm_dirty_ = false;
        if (rk->d_tp_flags_) rk->l0_.memset_zero(rk->d_tp_flags_, (size_t)tp_size() * sizeof(uint32_t));
        rk->l0_.memset_zero(rk->d_tp_epoch_, Qwen4Engine::kTpEpochBytes);
        std::memset(rk->d_tp_err_, 0, 64);
        rk->l0_.sync();
    }
    if (h_tp_flags_) std::memset(h_tp_flags_, 0, h_tp_flags_bytes_);
}

// Call only after every drafter queue is synced.
void Qwen4DFlash2Drafter::check_tp_errors() {
    for (auto& rk : ranks_) {
        const uint32_t e = *static_cast<const volatile uint32_t*>(rk->d_tp_err_);
        if (e == 0u) continue;
        const int bad_rank = rk->rank_;
        reset_tp_sync_state();
        df_fail("TP peer barrier timeout on drafter rank " + std::to_string(bad_rank) +
                " (err=" + std::to_string(e) + "); drafter TP sync state reset");
    }
}

void Qwen4DFlash2Drafter::load_config(const std::string& draft_dir) {
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) df_fail("cannot open " + draft_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const JsonVal root = JsonParser::parse(txt);
    const auto& tc = target_.cfg_;
    const Q4DFlash2TargetGeometry geom{tc.hidden_size, tc.num_layers, tc.vocab_size, target_.max_decode_batch_};
    if (is_xedraft_config_json(root)) {
        is_xedraft_ = true;
        cfg_ = parse_qwen4_xedraft_config(root, geom, xedraft_cfg_);
    } else {
        is_xedraft_ = false;
        cfg_ = parse_qwen4_dflash2_config(root, geom);
    }
    n_taps_ = (int)cfg_.target_layer_ids.size();
    ring_cap_ = std::max(2048, cfg_.sliding_window);
}

void Qwen4DFlash2Drafter::load_xedraft_weights(const std::string& draft_dir) {
    SafetensorsStore st;
    st.open_dir(draft_dir);
    // Strict XeDraft tensor census:
    //   format_version = 1: 8 global + 14 per layer (low-rank DSpine injection, no GConv).
    //   format_version = 2: 9 global + 16 per layer (+ optional 3 host-RAM CandidateSelector tensors, OR
    //                       + 27 XeDraft-AR32 causal micro-decoder tensors when ar_decoder == "gru_attn_v1").
    const bool v2 = is_xedraft_v2();
    const bool want_ar32 = v2 && (xedraft_cfg_.ar_decoder == "gru_attn_v1");
    const bool has_sel = v2 && !want_ar32 && st.has("candidate_selector.predecessor_codebook");
    const size_t extra_global = want_ar32 ? 27 : (has_sel ? 3 : 0);
    const size_t expect_tensors = v2 ? ((9 + extra_global) + 16 * (size_t)cfg_.num_layers) : (8 + 14 * (size_t)cfg_.num_layers);
    if (st.num_tensors() != expect_tensors) {
        xedraft_fail("checkpoint has " + std::to_string(st.num_tensors()) + " tensors, expected " +
                     std::to_string(expect_tensors));
    }
    const int64_t H = cfg_.hidden_size;
    const int64_t hmax = xedraft_cfg_.hint_max_len;
    const auto copy_bf16 = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const auto& tv = expect_bf16(st, name, shape);
        const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
        return std::vector<uint16_t>(p, p + tv.nbytes / 2);
    };
    xe_hint_gate_      = copy_bf16("slot_embed.hint_gate", {H});
    xe_hint_len_embed_ = copy_bf16("slot_embed.hint_len_embed", {hmax, H});
    xe_mask_embed_     = copy_bf16("slot_embed.mask_embed", {H});
    if (v2) {
        xe_slot_pos_embed_ = copy_bf16("slot_embed.slot_pos_embed", {cfg_.block_size, H});
        xe_mask_pos_embed_.resize((size_t)cfg_.block_size * (size_t)H);
        for (int i = 0; i < cfg_.block_size; ++i) {
            const uint16_t* pos_row = xe_slot_pos_embed_.data() + (size_t)i * (size_t)H;
            uint16_t* dst = xe_mask_pos_embed_.data() + (size_t)i * (size_t)H;
            for (int c = 0; c < H; ++c) {
                dst[c] = dspine_f32_to_bf16(dspine_bf16(xe_mask_embed_[(size_t)c]) + dspine_bf16(pos_row[(size_t)c]));
            }
        }
    } else {
        xe_slot_pos_embed_.clear();
        xe_mask_pos_embed_.clear();
    }
    (void)expect_bf16(st, "other_head.weight", {1, H});
    const TensorView* temp_tv = &expect_f32(st, "confidence.temperature", {cfg_.block_size});
    const auto* tp = reinterpret_cast<const float*>(temp_tv->data);
    xe_conf_temp_.assign(tp, tp + cfg_.block_size);
    for (int i = 0; i < cfg_.block_size; ++i) {
        if (!std::isfinite(xe_conf_temp_[(size_t)i]) || !(xe_conf_temp_[(size_t)i] > 0.0f)) {
            xedraft_fail("confidence.temperature[" + std::to_string(i) + "] must be finite and > 0");
        }
    }
    if (want_ar32) {
        auto aw = std::make_shared<XeDraftAR32Weights>();
        const int64_t V = cfg_.vocab_size;
        const int64_t D = xedraft_cfg_.ar_dim;
        const int64_t F = xedraft_cfg_.ar_ffn_dim;
        const int64_t H_ar = xedraft_cfg_.ar_heads;
        const int64_t C_cal = xedraft_cfg_.ar_cal_hidden;
        const int64_t max_k = cfg_.block_size - 1;
        aw->ar_dim = (int)D;
        aw->n_heads = (int)H_ar;
        aw->ffn_dim = (int)F;
        aw->cal_hidden = (int)C_cal;
        aw->max_k = (int)max_k;
        aw->vocab_size = (int)V;
        aw->rms_eps = cfg_.rms_norm_eps;
        auto copy_f32 = [&](const std::string& name, const std::vector<int64_t>& shape) {
            const auto& tv = expect_f32(st, name, shape);
            const auto* p = reinterpret_cast<const float*>(tv.data);
            return std::vector<float>(p, p + tv.nbytes / sizeof(float));
        };
        aw->v_in_bf16  = copy_bf16("ar_decoder.v_in", {V, D});
        aw->v_out_bf16 = copy_bf16("ar_decoder.v_out", {V, D});
        aw->b_out_f32  = copy_f32("ar_decoder.b_out", {V});
        aw->w_hist     = copy_f32("ar_decoder.w_hist", {D, 2 * D});
        aw->rms_hist   = copy_f32("ar_decoder.rms_hist", {D});
        aw->e_depth    = copy_f32("ar_decoder.e_depth", {max_k, D});
        aw->rms_in     = copy_f32("ar_decoder.rms_in", {D});
        aw->w_rg       = copy_f32("ar_decoder.w_rg", {2 * D, 2 * D});
        aw->b_rg       = copy_f32("ar_decoder.b_rg", {2 * D});
        aw->w_h        = copy_f32("ar_decoder.w_h", {D, 2 * D});
        aw->b_h        = copy_f32("ar_decoder.b_h", {D});
        aw->w_q        = copy_f32("ar_decoder.w_q", {D, D});
        aw->w_k        = copy_f32("ar_decoder.w_k", {D, D});
        aw->w_v        = copy_f32("ar_decoder.w_v", {D, D});
        aw->w_o        = copy_f32("ar_decoder.w_o", {D, D});
        aw->w_gate     = copy_f32("ar_decoder.w_gate", {F, 2 * D});
        aw->w_up       = copy_f32("ar_decoder.w_up", {F, 2 * D});
        aw->w_down     = copy_f32("ar_decoder.w_down", {D, F});
        aw->rms_out    = copy_f32("ar_decoder.rms_out", {D});
        aw->w_sel      = copy_f32("ar_decoder.w_sel", {D, D});
        aw->w_gamma    = copy_f32("ar_decoder.w_gamma", {H_ar, D});
        aw->b_gamma    = copy_f32("ar_decoder.b_gamma", {H_ar});
        aw->w_cal1     = copy_f32("ar_decoder.w_cal1", {C_cal, D + XeDraftAR32Weights::kPsiDim});
        aw->b_cal1     = copy_f32("ar_decoder.b_cal1", {C_cal});
        aw->w_cal2     = copy_f32("ar_decoder.w_cal2", {4, C_cal});
        aw->b_cal2     = copy_f32("ar_decoder.b_cal2", {4});
        if (!env_switch("XE_XEDRAFT_AR32_FP32")) {
            aw->prepare_i8(/*release_vout_bf16=*/true);
        } else {
            aw->validate();
        }
        ar32_w_ = std::move(aw);
        ranks_[0]->sel_hidden_proj_ = upload_rows(ranks_[0]->l0_, {&expect_bf16(st, "ar_decoder.hidden_proj.weight", {3 * D, H})});
    } else if (has_sel) {
        // Keep the 242 MiB bigram codebooks in host RAM (0 B extra VRAM!) and upload only the [k*R, H] hidden projection.
        const int64_t V = cfg_.vocab_size, R = cfg_.selector_rank;
        const int64_t R_proj = R * (int64_t)xe_sel_n_prev_;
        const auto host_cb = [&](const char* name) {
            const auto* p = reinterpret_cast<const uint16_t*>(expect_bf16(st, name, {V, R}).data);
            return std::make_shared<const std::vector<uint16_t>>(p, p + (size_t)(V * R));
        };
        h_sel_pred_cb_ = host_cb("candidate_selector.predecessor_codebook");
        h_sel_succ_cb_ = host_cb("candidate_selector.successor_codebook");
        ranks_[0]->sel_hidden_proj_ = upload_rows(ranks_[0]->l0_, {&expect_bf16(st, "candidate_selector.hidden_projection.weight", {R_proj, H})});
    }
    ranks_[0]->load_xedraft_weights(st);
}

void Qwen4DFlash2Drafter::RankCtx::load_xedraft_weights(const SafetensorsStore& st) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const bool v2 = d_.is_xedraft_v2();
    const int64_t H = cfg.hidden_size, I = cfg.intermediate_size;
    const int64_t q_dim = (int64_t)cfg.num_heads * 128, kv_dim = (int64_t)cfg.num_kv_heads * 128;
    const int64_t r = v2 ? 0 : d_.xedraft_cfg_.injection_rank;
    const int64_t conv_n = v2 ? (4 * (H / cfg.conv_group_size)) : 0;
    const int n_taps = d_.n_taps_;
    const bool inj_up_i8 = !v2 && d_.use_i8_ && ((r % 64) == 0);

    const int64_t qkv_e  = (q_dim + 2 * kv_dim) * H;
    const int64_t proj_e = H * q_dim + 3 * I * H;
    const int64_t inj_e  = v2 ? 0 : (2 * r * H);
    const int64_t conv_e = v2 ? (2 * 4 * H + 2 * conv_n * H) : 0;
    const auto w4_bytes = [](int64_t n) { return n / 2 + n / 128 * 4; };
    const int64_t bf16_e = 3 * H + 256 + conv_e + ((d_.use_ingest_i8_ || d_.use_w4_) ? 0 : qkv_e) +
                           (d_.use_w4_ ? 0 : (d_.use_i8_ ? ((v2 || inj_up_i8) ? 0 : H * r) : (proj_e + inj_e)));
    const int64_t i8_e   = d_.use_i8_ ? (qkv_e + proj_e + (v2 ? 0 : (r * H + (inj_up_i8 ? H * r : 0)))) : 0;
    const int64_t i8_sc  = d_.use_i8_
        ? 4 * (q_dim + 2 * kv_dim + H + 2 * I + H + (v2 ? 0 : (r + (inj_up_i8 ? H : 0))))
        : 0;
    const int64_t ring_bytes = 2 * (int64_t)(d_.kv_ring_bytes() + d_.kv_scale_bytes());
    const int64_t per_layer_bytes = ring_bytes + 2 * bf16_e + (d_.use_w4_ ? w4_bytes(proj_e + qkv_e) : (i8_e + i8_sc));
    const int64_t fc_e = H * n_taps * H;
    const int64_t global_bytes = (d_.use_w4_ ? w4_bytes(fc_e) : (d_.use_ingest_i8_ ? (fc_e + 4 * H) : (2 * fc_e))) + 4 * H;
    l0_.check_vram_budget((size_t)(global_bytes + cfg.num_layers * per_layer_bytes), "XeDraft (Qwen4) drafter weights");

    const TensorView* tfc = &expect_bf16(st, "fc.weight", {H, H * n_taps});
    const Q4DFRows fc{reinterpret_cast<const uint16_t*>(tfc->data), (int)H};
    if (d_.use_w4_) fc_w4_ = w4_rows(l0_, {fc}, (int)(H * n_taps));
    else if (d_.use_ingest_i8_) fc_i8_ = int8_rows(l0_, {fc}, H * n_taps);
    else fc_w_ = upload_rows(l0_, {tfc});
    hidden_norm_w_ = upload_rows(l0_, {&expect_bf16(st, "hidden_norm.weight", {H})});
    final_norm_w_  = upload_rows(l0_, {&expect_bf16(st, "norm.weight", {H})});

    layers_.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = layers_[l];
        const std::string lp = "layers." + std::to_string(l);
        lw.input_layernorm          = upload_rows(l0_, {&expect_bf16(st, lp + ".input_layernorm.weight", {H})});
        lw.post_attention_layernorm = upload_rows(l0_, {&expect_bf16(st, lp + ".post_attention_layernorm.weight", {H})});
        lw.q_norm                   = upload_rows(l0_, {&expect_bf16(st, lp + ".self_attn.q_norm.weight", {128})});
        lw.k_norm                   = upload_rows(l0_, {&expect_bf16(st, lp + ".self_attn.k_norm.weight", {128})});
        if (v2) {
            lw.attn_base_kernel = upload_rows(l0_, {&expect_bf16(st, lp + ".attention_conv.base_kernel", {2, 2, H})});
            lw.mlp_base_kernel  = upload_rows(l0_, {&expect_bf16(st, lp + ".mlp_conv.base_kernel", {2, 2, H})});
            lw.attn_conv_proj   = upload_rows(l0_, {&expect_bf16(st, lp + ".attention_conv.kernel_projection.weight", {conv_n, H})});
            lw.mlp_conv_proj    = upload_rows(l0_, {&expect_bf16(st, lp + ".mlp_conv.kernel_projection.weight", {conv_n, H})});
            lw.inj_gate         = upload_rows(l0_, {&expect_bf16(st, lp + ".inj_gate", {H})});
        } else {
            lw.inj_gate = upload_rows(l0_, {&expect_bf16(st, lp + ".injection.gate", {H})});
        }
        const auto bf16 = [&](const char* name, const std::vector<int64_t>& shape) {
            return reinterpret_cast<const uint16_t*>(expect_bf16(st, lp + name, shape).data);
        };
        const uint16_t* wq = bf16(".self_attn.q_proj.weight", {q_dim, H});
        const uint16_t* wk = bf16(".self_attn.k_proj.weight", {kv_dim, H});
        const uint16_t* wv = bf16(".self_attn.v_proj.weight", {kv_dim, H});
        const uint16_t* wo = bf16(".self_attn.o_proj.weight", {H, q_dim});
        const uint16_t* wg = bf16(".mlp.gate_proj.weight", {I, H});
        const uint16_t* wu = bf16(".mlp.up_proj.weight", {I, H});
        const uint16_t* wd = bf16(".mlp.down_proj.weight", {H, I});

        const std::vector<Q4DFRows> qkv{{wq, (int)q_dim}, {wk, (int)kv_dim}, {wv, (int)kv_dim}};
        const std::vector<Q4DFRows> gate_up{{wg, (int)I}, {wu, (int)I}};
        const std::vector<Q4DFRows> o{{wo, (int)H}};
        const std::vector<Q4DFRows> down{{wd, (int)H}};

        if (d_.use_w4_) {
            lw.qkv_w4 = w4_rows(l0_, qkv, (int)H);
            lw.kv_w4 = {static_cast<uint32_t*>(lw.qkv_w4.words) + q_dim * H / 8,
                        static_cast<float*>(lw.qkv_w4.scales) + q_dim * H / 128};
            lw.o_w4 = w4_rows(l0_, o, (int)q_dim);
            lw.gate_up_w4 = w4_rows(l0_, gate_up, (int)H);
            lw.down_w4 = w4_rows(l0_, down, (int)I);
        } else {
            if (!d_.use_ingest_i8_) lw.qkv_proj = upload_rows(l0_, qkv, H);
            if (d_.use_i8_) {
                lw.qkv_i8      = int8_rows(l0_, qkv, H);
                lw.kv_i8.bits  = 8;
                lw.kv_i8.K     = (int)H;
                lw.kv_i8.N     = (int)(2 * kv_dim);
                lw.kv_i8.q_pack = static_cast<uint8_t*>(lw.qkv_i8.q_pack) + (size_t)q_dim * (size_t)H;
                lw.kv_i8.d_row  = static_cast<float*>(lw.qkv_i8.d_row) + q_dim;
                lw.o_i8        = int8_rows(l0_, o, q_dim);
                lw.gate_up_i8  = int8_rows(l0_, gate_up, H);
                lw.down_i8     = int8_rows(l0_, down, I);
            } else {
                lw.o_proj  = upload_rows(l0_, o, q_dim);
                lw.gate_up = upload_rows(l0_, gate_up, H);
                lw.down    = upload_rows(l0_, down, I);
            }
        }
        if (!v2) {
            const uint16_t* wid = bf16(".injection.down.weight", {r, H});
            const uint16_t* wiu = bf16(".injection.up.weight", {H, r});
            const std::vector<Q4DFRows> idown{{wid, (int)r}};
            const std::vector<Q4DFRows> iup{{wiu, (int)H}};
            if (d_.use_i8_) {
                lw.inj_down_i8 = int8_rows(l0_, idown, H);
                if (inj_up_i8) lw.inj_up_i8 = int8_rows(l0_, iup, r);
                else lw.inj_up = upload_rows(l0_, iup, r);
            } else {
                lw.inj_down = upload_rows(l0_, idown, H);
                lw.inj_up   = upload_rows(l0_, iup, r);
            }
        }
        const size_t kv_bytes = d_.kv_ring_bytes();
        lw.k_cache = l0_.alloc_device(kv_bytes, 64);
        lw.v_cache = l0_.alloc_device(kv_bytes, 64);
        if (d_.kv_i8_) {
            lw.k_scale = l0_.alloc_device(d_.kv_scale_bytes(), 64);
            lw.v_scale = l0_.alloc_device(d_.kv_scale_bytes(), 64);
        }
    }

    std::vector<float> inv_f(64);
    for (int i = 0; i < 64; ++i) {
        inv_f[i] = 1.0f / std::pow((float)cfg.rope_theta, (float)(2 * i) / 128.0f);
    }
    d_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, inv_f.data(), 64 * sizeof(float));
    l0_.sync();
}

void Qwen4DFlash2Drafter::load_weights(const std::string& draft_dir) {
    SafetensorsStore st;
    st.open_dir(draft_dir);

    // Tensor census: 6 global + 15 per layer, all BF16. Anything else (GPTQ qweight/scales, extra heads) fails closed.
    if (st.has("layers.0.self_attn.q_proj.qweight")) df_fail("GPTQ drafter checkpoints are not supported (use the BF16 checkpoint)");
    const size_t expect_tensors = 6 + (cfg_.dspine_gate_tensor.empty() ? 15 : 16) * (size_t)cfg_.num_layers;
    if (st.num_tensors() != expect_tensors) {
        df_fail("checkpoint has " + std::to_string(st.num_tensors()) + " tensors, expected " + std::to_string(expect_tensors));
    }

    if (host_sel_) {
        const int64_t V = cfg_.vocab_size, R = cfg_.selector_rank;
        const auto host_codebook = [&](const char* name) {
            const auto* p = reinterpret_cast<const uint16_t*>(expect_bf16(st, name, {V, R}).data);
            return std::make_shared<const std::vector<uint16_t>>(p, p + (size_t)(V * R));
        };
        h_sel_pred_cb_ = host_codebook("candidate_selector.predecessor_codebook");
        h_sel_succ_cb_ = host_codebook("candidate_selector.successor_codebook");
    }
    for (auto& rk : ranks_) rk->load_weights(st);
}

void Qwen4DFlash2Drafter::RankCtx::load_weights(const SafetensorsStore& st) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int64_t H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
    const int64_t q_dim = (int64_t)cfg.num_heads * 128, kv_dim = (int64_t)cfg.num_kv_heads * 128;
    // This GPU's share (the whole tensor on a one-GPU drafter).
    const int64_t q_l = d_.tp_plan_.q_dim_local, kv_l = d_.tp_plan_.kv_dim_local, I_l = d_.tp_plan_.intermediate_local;
    const bool sharded = d_.tp_size() > 1;
    const int64_t conv_n = 2 * 2 * (H / cfg.conv_group_size);
    const int64_t R = cfg.selector_rank;
    const int n_taps = d_.n_taps_;

    // Weights + per-layer context K/V rings, checked before the first allocation. The INT8 path keeps
    // o_proj/gate_up/down as INT8 only (+ FP32 row scales) and adds an INT8 copy of q|k|v, whose BF16
    // rows ingest_context still reads.
    const int64_t qkv_e  = (q_l + 2 * kv_l) * H;
    const int64_t proj_e = H * q_l + 3 * I_l * H;
    const int64_t inj_e  = cfg.dspine_gate_tensor.empty() ? 0 : H;
    const int64_t bf16_e = 2 * H + 2 * 4 * H + 256 + 2 * conv_n * H + (d_.use_ingest_i8_ ? 0 : qkv_e) + inj_e;
    const int64_t ring_bytes = 2 * (int64_t)(d_.kv_ring_bytes() + d_.kv_scale_bytes());
    const int64_t i8_sc  = 4 * (q_l + 2 * kv_l + H + 2 * I_l + H);
    const auto w4_bytes = [](int64_t n) { return n / 2 + n / 128 * 4; };
    const int64_t per_layer_bytes = ring_bytes +
                                    (d_.use_w4_ ? 2 * (bf16_e - (d_.use_ingest_i8_ ? 0 : qkv_e)) + w4_bytes(proj_e + qkv_e) :
                                                  2 * bf16_e + (d_.use_i8_ ? proj_e + qkv_e + i8_sc : 2 * proj_e));
    const int64_t fc_e = H * n_taps * H;
    const int64_t sel_e = rank_ == 0 ? R * H + (d_.host_sel_ ? 0 : 2 * V * R) : 0;
    const int64_t global_bytes = (d_.use_w4_ ? w4_bytes(fc_e) : (d_.use_ingest_i8_ ? (fc_e + 4 * H) : 2 * fc_e)) +
                                 2 * (2 * H + sel_e);
    l0_.check_vram_budget((size_t)(global_bytes + cfg.num_layers * per_layer_bytes), "DFlash2 (Qwen4) drafter weights");

    const TensorView* tfc = &expect_bf16(st, "fc.weight", {H, H * n_taps});
    const Q4DFRows fc{reinterpret_cast<const uint16_t*>(tfc->data), (int)H};
    if (d_.use_w4_) fc_w4_ = w4_rows(l0_, {fc}, (int)(H * n_taps));
    else if (d_.use_ingest_i8_) fc_i8_ = int8_rows(l0_, {fc}, H * n_taps);
    else fc_w_ = upload_rows(l0_, {tfc});
    hidden_norm_w_   = upload_rows(l0_, {&expect_bf16(st, "hidden_norm.weight", {H})});
    final_norm_w_    = upload_rows(l0_, {&expect_bf16(st, "norm.weight", {H})});
    if (rank_ == 0) {
        sel_hidden_proj_ = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.hidden_projection.weight", {R, H})});
        if (!d_.host_sel_) {
            sel_pred_cb_ = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.predecessor_codebook", {V, R})});
            sel_succ_cb_ = upload_rows(l0_, {&expect_bf16(st, "candidate_selector.successor_codebook", {V, R})});
        }
    }

    layers_.resize(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = layers_[l];
        const std::string lp = "layers." + std::to_string(l);
        lw.input_layernorm          = upload_rows(l0_, {&expect_bf16(st, lp + ".input_layernorm.weight", {H})});
        lw.post_attention_layernorm = upload_rows(l0_, {&expect_bf16(st, lp + ".post_attention_layernorm.weight", {H})});
        lw.q_norm                   = upload_rows(l0_, {&expect_bf16(st, lp + ".self_attn.q_norm.weight", {128})});
        lw.k_norm                   = upload_rows(l0_, {&expect_bf16(st, lp + ".self_attn.k_norm.weight", {128})});
        lw.attn_base_kernel         = upload_rows(l0_, {&expect_bf16(st, lp + ".attention_conv.base_kernel", {2, 2, H})});
        lw.mlp_base_kernel          = upload_rows(l0_, {&expect_bf16(st, lp + ".mlp_conv.base_kernel", {2, 2, H})});
        lw.attn_conv_proj = upload_rows(l0_, {&expect_bf16(st, lp + ".attention_conv.kernel_projection.weight", {conv_n, H})});
        lw.mlp_conv_proj  = upload_rows(l0_, {&expect_bf16(st, lp + ".mlp_conv.kernel_projection.weight", {conv_n, H})});
        if (!cfg.dspine_gate_tensor.empty()) {
            lw.inj_gate = upload_rows(l0_, {&expect_bf16(st, dspine_gate_name(cfg.dspine_gate_tensor, l), {H})});
        }
        const auto bf16 = [&](const char* name, const std::vector<int64_t>& shape) {
            return reinterpret_cast<const uint16_t*>(expect_bf16(st, lp + name, shape).data);
        };
        const uint16_t* wq = bf16(".self_attn.q_proj.weight", {q_dim, H});
        const uint16_t* wk = bf16(".self_attn.k_proj.weight", {kv_dim, H});
        const uint16_t* wv = bf16(".self_attn.v_proj.weight", {kv_dim, H});
        const uint16_t* wo = bf16(".self_attn.o_proj.weight", {H, q_dim});
        const uint16_t* wg = bf16(".mlp.gate_proj.weight", {I, H});
        const uint16_t* wu = bf16(".mlp.up_proj.weight", {I, H});
        const uint16_t* wd = bf16(".mlp.down_proj.weight", {H, I});

        // Column-parallel Q|K|V and gate|up: this GPU's output rows. Row-parallel o and down: its input columns.
        const std::vector<Q4DFRows> qkv{df_rank_rows(wq, (int)H, rank_, (int)q_l),
                                        df_rank_rows(wk, (int)H, rank_, (int)kv_l),
                                        df_rank_rows(wv, (int)H, rank_, (int)kv_l)};
        const std::vector<Q4DFRows> gate_up{df_rank_rows(wg, (int)H, rank_, (int)I_l),
                                            df_rank_rows(wu, (int)H, rank_, (int)I_l)};
        std::vector<uint16_t> o_cols, down_cols;
        if (sharded) {
            o_cols = df_slice_bf16_cols(wo, (int)H, (int)q_dim, (int)(rank_ * q_l), (int)q_l);
            down_cols = df_slice_bf16_cols(wd, (int)H, (int)I, (int)(rank_ * I_l), (int)I_l);
        }
        const std::vector<Q4DFRows> o{{sharded ? o_cols.data() : wo, (int)H}};
        const std::vector<Q4DFRows> down{{sharded ? down_cols.data() : wd, (int)H}};

        if (d_.use_w4_) {
            lw.qkv_w4 = w4_rows(l0_, qkv, (int)H);
            // Both arrays are N-tile-major. q_l starts a fresh tile.
            lw.kv_w4 = {static_cast<uint32_t*>(lw.qkv_w4.words) + q_l*H/8,
                        static_cast<float*>(lw.qkv_w4.scales) + q_l*H/128};
            lw.o_w4 = w4_rows(l0_, o, (int)q_l);
            lw.gate_up_w4 = w4_rows(l0_, gate_up, (int)H);
            lw.down_w4 = w4_rows(l0_, down, (int)I_l);
        } else {
            if (!d_.use_ingest_i8_) lw.qkv_proj = upload_rows(l0_, qkv, H);
            if (d_.use_i8_) {
                lw.qkv_i8     = int8_rows(l0_, qkv, H);
                // Zero-copy view of K|V rows [q_l, q_l + 2*kv_l) inside VNNI-packed qkv_i8 (q_l % 16 == 0).
                lw.kv_i8.bits   = 8;
                lw.kv_i8.K      = (int)H;
                lw.kv_i8.N      = (int)(2 * kv_l);
                lw.kv_i8.q_pack = static_cast<uint8_t*>(lw.qkv_i8.q_pack) + (size_t)q_l * (size_t)H;
                lw.kv_i8.d_row  = static_cast<float*>(lw.qkv_i8.d_row) + q_l;
                lw.o_i8       = int8_rows(l0_, o, q_l);
                lw.gate_up_i8 = int8_rows(l0_, gate_up, H);
                lw.down_i8    = int8_rows(l0_, down, I_l);
            } else {
                lw.o_proj  = upload_rows(l0_, o, q_l);
                lw.gate_up = upload_rows(l0_, gate_up, H);
                lw.down    = upload_rows(l0_, down, I_l);
            }
        }
        const size_t kv_bytes = d_.kv_ring_bytes();
        lw.k_cache = l0_.alloc_device(kv_bytes, 64);
        lw.v_cache = l0_.alloc_device(kv_bytes, 64);
        if (d_.kv_i8_) {
            lw.k_scale = l0_.alloc_device(d_.kv_scale_bytes(), 64);
            lw.v_scale = l0_.alloc_device(d_.kv_scale_bytes(), 64);
        }
        if (d_.chain_enabled_) {
            const size_t blk_bytes = (size_t)d_.draft_rows_ * kv_l * 2;
            lw.blk_k_save = l0_.alloc_device(blk_bytes, 64);
            lw.blk_v_save = l0_.alloc_device(blk_bytes, 64);
        }
    }

    std::vector<float> inv_f(64);
    for (int i = 0; i < 64; ++i) {
        inv_f[i] = 1.0f / std::pow((float)cfg.rope_theta, (float)(2 * i) / 128.0f);
    }
    d_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, inv_f.data(), 64 * sizeof(float));
    l0_.sync();
}

void Qwen4DFlash2Drafter::RankCtx::alloc_scratch() {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const size_t H = (size_t)cfg.hidden_size, I = (size_t)d_.tp_plan_.intermediate_local;
    const size_t Hq = (size_t)d_.tp_plan_.num_heads_local;
    const size_t q_dim = Hq * 128, kv_dim = (size_t)d_.tp_plan_.kv_dim_local;
    const size_t conv_n = 4 * (H / (size_t)cfg.conv_group_size);
    const size_t ingest_rows = (size_t)q4df_ingest_rows(target_.max_batch_, d_.use_ingest_i8_);
    const size_t tk = (size_t)cfg.selector_top_k;
    const size_t B = (size_t)d_.scratch_rows_;

    if (!d_.use_ingest_i8_) {
        d_ctx_in_   = l0_.alloc_device(ingest_rows * d_.n_taps_ * H * 2, 64);
        d_ctx_norm_ = l0_.alloc_device(ingest_rows * H * 2, 64);
    }
    d_fc_out_   = l0_.alloc_device(ingest_rows * H * 2, 64);
    d_ctx_kv_   = l0_.alloc_device(ingest_rows * 2 * kv_dim * 2, 64);

    d_h_            = l0_.alloc_device(B * H * 2, 64);
    if (!cfg.dspine_gate_tensor.empty() || d_.is_xedraft_) d_h_alt_ = l0_.alloc_device(B * H * 2, 64);
    d_norm_         = l0_.alloc_device(B * H * 2, 64);
    if (!d_.is_xedraft_ || d_.is_xedraft_v2()) {
        d_conv_coeff_ = l0_.alloc_device(B * conv_n * 2, 64);
        d_conv_out_   = l0_.alloc_device(B * H * 2, 64);
    }
    if (d_.is_xedraft_) {
        d_open_mask_ = l0_.alloc_device(sizeof(uint32_t), 64);
        if (!d_.is_xedraft_v2()) {
            d_inj_mid_ = l0_.alloc_device(B * (size_t)d_.xedraft_cfg_.injection_rank * 2, 64);
            d_inj_up_  = l0_.alloc_device(B * H * 2, 64);
        }
    }
    d_qkv_          = l0_.alloc_device(B * (q_dim + 2 * kv_dim) * 2, 64);
    d_q_            = l0_.alloc_device(B * q_dim * 2, 64);
    d_kb_           = l0_.alloc_device(B * kv_dim * 2, 64);
    d_vb_           = l0_.alloc_device(B * kv_dim * 2, 64);
    d_attn_part_o_  = l0_.alloc_device(B * Hq * (size_t)kMaxSplits * 128 * sizeof(float), 64);
    d_attn_part_ml_ = l0_.alloc_device(B * Hq * (size_t)kMaxSplits * 2 * sizeof(float), 64);
    d_attn_out_     = l0_.alloc_device(B * q_dim * 2, 64);
    d_o_out_        = l0_.alloc_device(B * H * 2, 64);
    if (!d_.use_w4_) d_mlp_gu_ = l0_.alloc_device(B * 2 * I * 2, 64);
    d_mlp_act_      = l0_.alloc_device(B * I * 2, 64);
    d_mlp_out_      = l0_.alloc_device(B * H * 2, 64);

    if (head_v_ > 0) {
        if (d_.head_ == Head::Shadow) d_logits_bf16_ = l0_.alloc_device(B * (size_t)head_v_ * 2, 64);
        if (!d_.fused_head_) d_logits_ = l0_.alloc_device(B * (size_t)head_v_ * sizeof(float), 64);
        if (d_.head_ == Head::CompactInt8 && !d_.fused_head_ && !d_.head_w4_ &&
            d_.scratch_rows_ > kDraftSliceRows && d_.tp_size() == 1) {
            const Q4CompactHeadSplit sp = q4_dflash_compact_head_split(d_.static_n_, head_v_);
            if (sp.tail_rows > 0) {
                d_ring_logits_ = l0_.alloc_device(B * (size_t)sp.tail_rows * sizeof(float), 64);
            }
        }
        if (d_.head_ != Head::Shadow) {
            if (!d_.head_w4_ && d_.head_ != Head::CompactBf16) {
                d_lm_xi8_ = l0_.alloc_device(B * H, 64);
                d_lm_sx_ = l0_.alloc_device(B * sizeof(float), 64);
            }
            if (!d_.fused_head_) {
                d_lm_wg_val_ = l0_.alloc_device(B * (size_t)lm_wg_ * sizeof(float), 64);
                d_lm_wg_idx_ = l0_.alloc_device(B * (size_t)lm_wg_ * sizeof(int), 64);
            }
        }
        const size_t part_n = std::max((size_t)topk_chunks_ * 64, (size_t)topk16_chunks_ * 16);
        d_topk_part_val_ = l0_.alloc_device(B * part_n * sizeof(float), 64);
        d_topk_part_idx_ = l0_.alloc_device(B * part_n * sizeof(int), 64);
        if (k_topk64_s1_fast_ && k_topk64_s2_fast_ && topk_chunks_ > 0 && topk_chunks_ <= 128) {
            d_topk_wit_val_ = l0_.alloc_device(B * (size_t)topk_chunks_ * sizeof(float), 64);
            d_topk_wit_idx_ = l0_.alloc_device(B * (size_t)topk_chunks_ * sizeof(int), 64);
        }
        d_cand_val_      = l0_.alloc_device(B * tk * sizeof(float), 64);
        d_cand_idx_      = l0_.alloc_device(B * tk * sizeof(int), 64);
        h_cand_idx_      = static_cast<int*>(l0_.alloc_host_cached(B * tk * sizeof(int), 64));
        if (d_.host_sel_) h_cand_val_ = static_cast<float*>(l0_.alloc_host_cached(B * tk * sizeof(float), 64));
    }
    if (d_.use_i8_) {
        const size_t xi8_rows = d_.use_ingest_i8_ ? std::max(B, ingest_rows) : B;
        d_xi8_ = l0_.alloc_device(xi8_rows * std::max({H, I, q_dim, (size_t)d_.n_taps_ * H}), 64);
        d_xsx_ = l0_.alloc_device(xi8_rows * sizeof(float), 64);
    }
    if (rank_ == 0 && (!d_.is_xedraft_ || d_.h_sel_pred_cb_ != nullptr || d_.ar32_w_ != nullptr)) {
        const size_t sel_proj_dim = d_.is_xedraft_ ? (size_t)d_.xe_sel_proj_dim() : (size_t)cfg.selector_rank;
        d_sel_hproj_ = l0_.alloc_device(B * sel_proj_dim * 2, 64);
        if (d_.host_sel_) {
            h_sel_hproj_ = static_cast<uint16_t*>(l0_.alloc_host_cached(B * sel_proj_dim * 2, 64));
        } else {
            d_edge_scores_ = l0_.alloc_device(B * tk * tk * sizeof(float), 64);
            h_edge_scores_ = static_cast<float*>(l0_.alloc_host_cached(B * tk * tk * sizeof(float), 64));
        }
    }
    d_anchor_        = l0_.alloc_device(2 * sizeof(int), 64);
    d_ingest_args_   = l0_.alloc_device(2 * sizeof(int), 64);
    d_ingest_args2_  = l0_.alloc_device(2 * sizeof(int), 64);
    if (d_.batch_propose_ && d_.tp_size() == 1 && rank_ == 0 &&
        k_taps_gather_rows_ != nullptr && k_ctx_kv_rows_bf16_ != nullptr && k_ctx_kv_rows_i8_ != nullptr) {
        ingest_kv_ptrs_bytes_ = (size_t)cfg.num_layers * 4u * (size_t)kBatchIngestMetaMaxSlots * sizeof(uint64_t);
        d_ingest_row_meta_ = l0_.alloc_device((size_t)kBatchIngestMetaMaxRows * 4u * sizeof(int), 64);
        h_ingest_row_meta_ = static_cast<int*>(l0_.alloc_host((size_t)kBatchIngestMetaMaxRows * 4u * sizeof(int), 64));
        d_ingest_kv_ptrs_  = l0_.alloc_device(ingest_kv_ptrs_bytes_, 64);
        h_ingest_kv_ptrs_  = static_cast<uint64_t*>(l0_.alloc_host(ingest_kv_ptrs_bytes_, 64));
    }
    if (d_.batch_propose_ && d_.tp_size() == 1 && rank_ == 0 && k_qkv_rope_pos_ != nullptr) {
        d_batch_row_pos_ = l0_.alloc_device((size_t)kQ4DraftMaxRows * sizeof(int), 64);
        h_batch_row_pos_ = static_cast<int*>(l0_.alloc_host((size_t)kQ4DraftMaxRows * sizeof(int), 64));
    }
}

size_t Qwen4DFlash2Drafter::kv_ring_bytes(int valid_tokens) const {
    const int n_pos = (valid_tokens >= 0) ? std::min(valid_tokens, ring_cap_) : ring_cap_;
    return (size_t)n_pos * (size_t)tp_plan_.num_kv_heads_local * (size_t)cfg_.head_dim * (kv_i8_ ? 1ULL : 2ULL);
}

size_t Qwen4DFlash2Drafter::kv_scale_bytes(int valid_tokens) const {
    if (!kv_i8_) return 0;
    const int n_pos = (valid_tokens >= 0) ? std::min(valid_tokens, ring_cap_) : ring_cap_;
    return (size_t)n_pos * (size_t)tp_plan_.num_kv_heads_local * sizeof(float);
}

// One layer's K (or V) snapshot: per GPU, the ring rows then (XE_DF_KV_INT8=1) their scales.
size_t Qwen4DFlash2Drafter::kv_snapshot_bytes(int valid_tokens) const {
    return 2ULL * (size_t)cfg_.num_layers * (size_t)tp_size() * (kv_ring_bytes(valid_tokens) + kv_scale_bytes(valid_tokens));
}

// A layer's snapshot is the GPUs' rings back to back. It is only restored by the drafter that took it.
void Qwen4DFlash2Drafter::capture_kv_snapshot(std::vector<std::vector<uint8_t>>& k_out,
                                              std::vector<std::vector<uint8_t>>& v_out,
                                              int valid_tokens) {
    for (auto& rk : ranks_) {
        rk->l0_.drain_deferred();
        rk->l0_.sync();
    }
    const size_t kv_bytes = kv_ring_bytes(valid_tokens);
    const size_t sc_bytes = kv_scale_bytes(valid_tokens);
    const size_t rank_bytes = kv_bytes + sc_bytes;
    const size_t total_bytes = rank_bytes * (size_t)tp_size();
    k_out.resize((size_t)cfg_.num_layers);
    v_out.resize((size_t)cfg_.num_layers);
    // Pre-allocate every destination buffer before queuing any D2H so an allocation failure cannot leave DMA in flight.
    for (size_t l = 0; l < k_out.size(); ++l) {
        k_out[l].resize(total_bytes);
        v_out[l].resize(total_bytes);
    }
    struct SyncOnExit {
        std::vector<std::unique_ptr<RankCtx>>& ranks;
        bool active = true;
        ~SyncOnExit() {
            if (!active) return;
            for (auto& rk : ranks) {
                try { rk->l0_.sync(); } catch (...) {}
            }
        }
    } guard{ranks_};
    for (size_t l = 0; l < k_out.size(); ++l) {
        for (auto& rk : ranks_) {
            uint8_t* kd = k_out[l].data() + (size_t)rk->rank_ * rank_bytes;
            uint8_t* vd = v_out[l].data() + (size_t)rk->rank_ * rank_bytes;
            rk->l0_.d2h(kd, rk->layers_[l].k_cache, kv_bytes);
            rk->l0_.d2h(vd, rk->layers_[l].v_cache, kv_bytes);
            if (sc_bytes) {
                rk->l0_.d2h(kd + kv_bytes, rk->layers_[l].k_scale, sc_bytes);
                rk->l0_.d2h(vd + kv_bytes, rk->layers_[l].v_scale, sc_bytes);
            }
        }
    }
    for (auto& rk : ranks_) rk->l0_.sync();
    guard.active = false;
}

size_t Qwen4DFlash2Drafter::begin_async_kv_snapshot(int valid_tokens) {
    if (tp_size() != 1 || ranks_.empty() || valid_tokens < 0 || cfg_.num_layers <= 0) return 0;
    const size_t kv_bytes = kv_ring_bytes(valid_tokens);
    const size_t sc_bytes = kv_scale_bytes(valid_tokens);
    const size_t rank_bytes = kv_bytes + sc_bytes;
    const size_t layer_bytes = 2 * rank_bytes;
    const size_t total = layer_bytes * (size_t)cfg_.num_layers;
    if (total == 0) return 0;
    auto& rk = *ranks_[0];
    try {
        if (d_snap_kv_bytes_ < total) {
            if (d_snap_kv_) { rk.l0_.free_device(d_snap_kv_, d_snap_kv_bytes_); d_snap_kv_ = nullptr; d_snap_kv_bytes_ = 0; }
            d_snap_kv_ = rk.l0_.alloc_device(total, 64);
            d_snap_kv_bytes_ = total;
        }
        uint8_t* stage = static_cast<uint8_t*>(d_snap_kv_);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const auto& lw = rk.layers_[(size_t)l];
            uint8_t* sk = stage + (size_t)l * layer_bytes;
            uint8_t* sv = sk + rank_bytes;
            if (kv_bytes > 0) {
                rk.l0_.d2d(sk, lw.k_cache, kv_bytes);
                rk.l0_.d2d(sv, lw.v_cache, kv_bytes);
            }
            if (sc_bytes > 0) {
                rk.l0_.d2d(sk + kv_bytes, lw.k_scale, sc_bytes);
                rk.l0_.d2d(sv + kv_bytes, lw.v_scale, sc_bytes);
            }
        }
        d_snap_kv_valid_ = valid_tokens;
        return total;
    } catch (...) {
        return 0;
    }
}

void Qwen4DFlash2Drafter::append_async_kv_snapshot_bcs(uint8_t* dst) {
    if (!d_snap_kv_ || tp_size() != 1 || ranks_.empty() || d_snap_kv_valid_ < 0) return;
    const int valid_tokens = d_snap_kv_valid_;
    const size_t kv_bytes = kv_ring_bytes(valid_tokens);
    const size_t sc_bytes = kv_scale_bytes(valid_tokens);
    const size_t layer_bytes = 2 * (kv_bytes + sc_bytes);
    const uint8_t* stage = static_cast<const uint8_t*>(d_snap_kv_);
    auto& rk = *ranks_[0];
    for (int l = 0; l < cfg_.num_layers; ++l) {
        rk.l0_.d2h_bcs(dst + (size_t)l * layer_bytes, stage + (size_t)l * layer_bytes, layer_bytes, nullptr);
    }
}

Qwen4DFlash2Drafter::KvSnapshotLayout Qwen4DFlash2Drafter::kv_snapshot_layout(int valid_tokens) const {
    KvSnapshotLayout l;
    l.num_layers = cfg_.num_layers;
    l.rank_bytes = kv_ring_bytes(valid_tokens) + kv_scale_bytes(valid_tokens);
    l.layer_bytes = 2 * l.rank_bytes;
    return l;
}

void Qwen4DFlash2Drafter::finish_kv_snapshot_host(const uint8_t* src, const KvSnapshotLayout& layout,
                                                  std::vector<std::vector<uint8_t>>& k_out,
                                                  std::vector<std::vector<uint8_t>>& v_out) {
    k_out.resize((size_t)layout.num_layers);
    v_out.resize((size_t)layout.num_layers);
    for (int l = 0; l < layout.num_layers; ++l) {
        const uint8_t* sk = src + (size_t)l * layout.layer_bytes;
        const uint8_t* sv = sk + layout.rank_bytes;
        k_out[(size_t)l].assign(sk, sk + layout.rank_bytes);
        v_out[(size_t)l].assign(sv, sv + layout.rank_bytes);
    }
}

void Qwen4DFlash2Drafter::finish_async_kv_snapshot(const uint8_t* src,
                                                   std::vector<std::vector<uint8_t>>& k_out,
                                                   std::vector<std::vector<uint8_t>>& v_out,
                                                   int valid_tokens) {
    if (tp_size() != 1) throw std::runtime_error("finish_async_kv_snapshot: single-GPU drafter only");
    finish_kv_snapshot_host(src, kv_snapshot_layout(valid_tokens), k_out, v_out);
}

void Qwen4DFlash2Drafter::restore_kv_snapshot(const std::vector<std::vector<uint8_t>>& k_in,
                                              const std::vector<std::vector<uint8_t>>& v_in) {
    if (k_in.size() != (size_t)cfg_.num_layers || v_in.size() != (size_t)cfg_.num_layers) {
        throw std::runtime_error("Qwen4DFlash2Drafter::restore_kv_snapshot: layer count mismatch");
    }
    const size_t tp = (size_t)tp_size();
    // Validate every layer before queuing any H2D so a mismatch cannot throw with DMA in flight.
    // XE_DF_KV_INT8=1: a GPU's slice is n_pos rows of Hkv * (128 INT8 + one FP32 scale).
    const size_t pos_bytes = kv_ring_bytes(1) + kv_scale_bytes(1);
    for (size_t l = 0; l < k_in.size(); ++l) {
        if (k_in[l].size() % tp != 0 || v_in[l].size() % tp != 0) {
            throw std::runtime_error("Qwen4DFlash2Drafter::restore_kv_snapshot: shard byte size mismatch");
        }
        if (kv_i8_) {
            const size_t ks = k_in[l].size() / tp, vs = v_in[l].size() / tp;
            if (ks != vs || ks % pos_bytes != 0 || ks / pos_bytes > (size_t)ring_cap_) {
                throw std::runtime_error("Qwen4DFlash2Drafter::restore_kv_snapshot: INT8 ring slice size mismatch");
            }
        }
    }
    for (auto& rk : ranks_) rk->l0_.drain_deferred();
    struct SyncOnExit {
        std::vector<std::unique_ptr<RankCtx>>& ranks;
        bool active = true;
        ~SyncOnExit() {
            if (!active) return;
            for (auto& rk : ranks) {
                try { rk->l0_.sync(); } catch (...) {}
            }
        }
    } guard{ranks_};
    for (size_t l = 0; l < k_in.size(); ++l) {
        const size_t k_slice = k_in[l].size() / tp, v_slice = v_in[l].size() / tp;
        for (auto& rk : ranks_) {
            const void* kp = k_in[l].data() + (size_t)rk->rank_ * k_slice;
            const void* vp = v_in[l].data() + (size_t)rk->rank_ * v_slice;
            if (kv_i8_) {
                const int n_pos = (int)(k_slice / pos_bytes);
                const size_t data = kv_ring_bytes(n_pos), sc = kv_scale_bytes(n_pos);
                rk->l0_.h2d(rk->layers_[l].k_cache, kp, data);
                rk->l0_.h2d(rk->layers_[l].v_cache, vp, data);
                rk->l0_.h2d(rk->layers_[l].k_scale, static_cast<const uint8_t*>(kp) + data, sc);
                rk->l0_.h2d(rk->layers_[l].v_scale, static_cast<const uint8_t*>(vp) + data, sc);
                continue;
            }
            rk->l0_.h2d(rk->layers_[l].k_cache, kp, k_slice);
            rk->l0_.h2d(rk->layers_[l].v_cache, vp, v_slice);
        }
    }
    for (auto& rk : ranks_) rk->l0_.sync();
    guard.active = false;
    if (is_xedraft_) {
        xe_hist_.clear();
        xe_hash_hist_.reset();
        xe_hist_pos_ = 0;
        ar32_warmed_ = false;
        if (head_ == Head::CompactInt8 && ring_n_ > 0) {
            for (auto& rk : ranks_) rk->update_head_rows(dflash_compact_reset(rk->compact_));
        }
    }
}

void Qwen4DFlash2Drafter::reset_state() {
    const size_t kv_bytes = kv_ring_bytes();
    for (auto& rk : ranks_) {
        rk->l0_.drain_deferred();
        for (auto& lw : rk->layers_) {
            rk->l0_.memset_zero(lw.k_cache, kv_bytes);
            rk->l0_.memset_zero(lw.v_cache, kv_bytes);
            if (kv_i8_) {
                rk->l0_.memset_zero(lw.k_scale, kv_scale_bytes());
                rk->l0_.memset_zero(lw.v_scale, kv_scale_bytes());
            }
        }
    }
    for (auto& rk : ranks_) {
        rk->l0_.sync();
        rk->target_.imm_dirty_ = false;
    }

    if (is_xedraft_) {
        xe_hist_.clear();
        xe_hash_hist_.reset();
        xe_hist_pos_ = 0;
        ar32_warmed_ = false;
    }
    // Compact head: every request starts from the same ring, whatever earlier requests saw.
    if (head_ != Head::CompactInt8 || ring_n_ <= 0) return;
    for (auto& rk : ranks_) rk->update_head_rows(dflash_compact_reset(rk->compact_));
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_ingest_slice(int n, void* d_args, const int* h_args) {
    const int H = d_.cfg_.hidden_size;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int fc_k = d_.n_taps_ * H;
    const int kv_n = 2 * Hkv * 128;

    // Pinned {pos0, r0}: a recorded list reads it on replay, so ingest_context() refills h_ingest_args_ first.
    l0_.h2d(d_args, h_args, 2 * sizeof(int));

    if (d_.use_ingest_i8_) {
        l0_.launch(k_taps_actq8_dev_, (uint32_t)n, 1, 1, 256, 1, 1,
                   target_.dflash_taps_, d_xi8_, d_xsx_, d_args, H, d_.n_taps_, target_.dflash_tap_stride());
        launch_i8_dpas(fc_i8_, d_fc_out_, n, H, fc_k);
        // Quantize hidden_norm output once for all 5 layers' kv_i8 projections.
        l0_.launch(k_rmsnorm_actq8_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_xi8_, d_xsx_, H, d_.cfg_.rms_norm_eps);
        for (auto& lw : layers_) {
            launch_i8_dpas(lw.kv_i8, d_ctx_kv_, n, kv_n, H);
            enqueue_ctx_kv_store(lw, n, d_args);
        }
    } else {
        l0_.launch(k_taps_gather_dev_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)n, 1, 64, 1, 1,
                   target_.dflash_taps_, d_ctx_in_, d_args, H, d_.n_taps_, target_.dflash_tap_stride());
        if (d_.use_w4_) launch_w4(d_ctx_in_, fc_w4_, d_fc_out_, n, H, fc_k);
        else target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n, H, fc_k);
        l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, d_.cfg_.rms_norm_eps);
        const size_t kv_row0 = (size_t)d_.tp_plan_.q_dim_local * (size_t)H;
        for (auto& lw : layers_) {
            if (d_.use_w4_) launch_w4(d_ctx_norm_, lw.kv_w4, d_ctx_kv_, n, kv_n, H);
            else target_.launch_bf16_linear(d_ctx_norm_, static_cast<uint16_t*>(lw.qkv_proj) + kv_row0, d_ctx_kv_,
                                            n, kv_n, H);
            enqueue_ctx_kv_store(lw, n, d_args);
        }
    }
}

// Context K-norm + RoPE + ring store of n projected rows at positions d_args[0] .. d_args[0] + n - 1.
void Qwen4DFlash2Drafter::RankCtx::enqueue_ctx_kv_store_at(const Q4DFlash2Layer& lw, void* kv_src, int n, void* d_args) {
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    if (d_.kv_i8_) {
        l0_.launch(k_ctx_kv_dev_i8_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                   kv_src, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                   d_args, Hkv, d_.ring_cap_, d_.cfg_.rms_norm_eps);
        return;
    }
    l0_.launch(k_ctx_kv_dev_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
               kv_src, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
               d_args, Hkv, d_.ring_cap_, d_.cfg_.rms_norm_eps);
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_ctx_kv_store(const Q4DFlash2Layer& lw, int n, void* d_args) {
    enqueue_ctx_kv_store_at(lw, d_ctx_kv_, n, d_args);
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_ingest_batch(const Q4DFlash2IngestSlot* slots, int n_slots, int n_tot) {
    const int H = d_.cfg_.hidden_size;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int fc_k = d_.n_taps_ * H;
    const int kv_n = 2 * Hkv * 128;
    if (d_.async_commit_) l0_.barrier();

    int off = 0;
    for (int i = 0; i < n_slots; ++i) {
        const auto& sl = slots[i];
        RankCtx* rk_s = sl.drafter->ranks_[0].get();
        l0_.h2d(rk_s->d_ingest_args_, sl.drafter->h_ingest_args_, 2 * sizeof(int));
        if (d_.use_ingest_i8_) {
            l0_.launch(k_taps_actq8_dev_, (uint32_t)sl.n, 1, 1, 256, 1, 1,
                       target_.dflash_taps_,
                       static_cast<int8_t*>(d_xi8_) + (size_t)off * (size_t)fc_k,
                       static_cast<float*>(d_xsx_) + (size_t)off,
                       rk_s->d_ingest_args_, H, d_.n_taps_, target_.dflash_tap_stride());
        } else {
            l0_.launch(k_taps_gather_dev_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)sl.n, 1, 64, 1, 1,
                       target_.dflash_taps_,
                       static_cast<uint16_t*>(d_ctx_in_) + (size_t)off * (size_t)fc_k,
                       rk_s->d_ingest_args_, H, d_.n_taps_, target_.dflash_tap_stride());
        }
        off += sl.n;
    }

    if (d_.use_ingest_i8_) {
        launch_i8_dpas(fc_i8_, d_fc_out_, n_tot, H, fc_k);
        l0_.launch(k_rmsnorm_actq8_, (uint32_t)n_tot, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_xi8_, d_xsx_, H, d_.cfg_.rms_norm_eps);
        for (int l = 0; l < (int)layers_.size(); ++l) {
            launch_i8_dpas(layers_[(size_t)l].kv_i8, d_ctx_kv_, n_tot, kv_n, H);
            int k_off = 0;
            for (int i = 0; i < n_slots; ++i) {
                RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
                enqueue_ctx_kv_store_at(rk_s->layers_[(size_t)l],
                                        static_cast<uint16_t*>(d_ctx_kv_) + (size_t)k_off * (size_t)kv_n,
                                        slots[i].n, rk_s->d_ingest_args_);
                k_off += slots[i].n;
            }
        }
    } else {
        if (d_.use_w4_) launch_w4(d_ctx_in_, fc_w4_, d_fc_out_, n_tot, H, fc_k);
        else target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n_tot, H, fc_k);
        l0_.launch(k_rmsnorm_, (uint32_t)n_tot, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, d_.cfg_.rms_norm_eps);
        const size_t kv_row0 = (size_t)d_.tp_plan_.q_dim_local * (size_t)H;
        for (int l = 0; l < (int)layers_.size(); ++l) {
            if (d_.use_w4_) launch_w4(d_ctx_norm_, layers_[(size_t)l].kv_w4, d_ctx_kv_, n_tot, kv_n, H);
            else target_.launch_bf16_linear(d_ctx_norm_,
                                            static_cast<uint16_t*>(layers_[(size_t)l].qkv_proj) + kv_row0,
                                            d_ctx_kv_, n_tot, kv_n, H);
            int k_off = 0;
            for (int i = 0; i < n_slots; ++i) {
                RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
                enqueue_ctx_kv_store_at(rk_s->layers_[(size_t)l],
                                        static_cast<uint16_t*>(d_ctx_kv_) + (size_t)k_off * (size_t)kv_n,
                                        slots[i].n, rk_s->d_ingest_args_);
                k_off += slots[i].n;
            }
        }
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_ingest_batch_meta(int n_tot) {
    const int H = d_.cfg_.hidden_size;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int fc_k = d_.n_taps_ * H;
    const int kv_n = 2 * Hkv * 128;
    if (d_.async_commit_) l0_.barrier();

    l0_.h2d(d_ingest_row_meta_, h_ingest_row_meta_, (size_t)n_tot * 4u * sizeof(int));
    l0_.h2d(d_ingest_kv_ptrs_, h_ingest_kv_ptrs_, ingest_kv_ptrs_bytes_);
    l0_.launch(k_taps_gather_rows_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)n_tot, 1, 64, 1, 1,
               target_.dflash_taps_, d_ctx_in_, d_ingest_row_meta_, H, d_.n_taps_, target_.dflash_tap_stride());
    if (d_.use_w4_) launch_w4(d_ctx_in_, fc_w4_, d_fc_out_, n_tot, H, fc_k);
    else target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n_tot, H, fc_k);
    l0_.launch(k_rmsnorm_, (uint32_t)n_tot, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, d_.cfg_.rms_norm_eps);
    const size_t kv_row0 = (size_t)d_.tp_plan_.q_dim_local * (size_t)H;
    for (int l = 0; l < (int)layers_.size(); ++l) {
        const auto& lw = layers_[(size_t)l];
        if (d_.use_w4_) launch_w4(d_ctx_norm_, lw.kv_w4, d_ctx_kv_, n_tot, kv_n, H);
        else target_.launch_bf16_linear(d_ctx_norm_, static_cast<uint16_t*>(lw.qkv_proj) + kv_row0,
                                        d_ctx_kv_, n_tot, kv_n, H);
        auto* ptrs_l = static_cast<uint64_t*>(d_ingest_kv_ptrs_) + (size_t)l * 4u * (size_t)kBatchIngestMetaMaxSlots;
        void* k_ptrs  = static_cast<void*>(ptrs_l + 0 * kBatchIngestMetaMaxSlots);
        void* v_ptrs  = static_cast<void*>(ptrs_l + 1 * kBatchIngestMetaMaxSlots);
        void* ks_ptrs = static_cast<void*>(ptrs_l + 2 * kBatchIngestMetaMaxSlots);
        void* vs_ptrs = static_cast<void*>(ptrs_l + 3 * kBatchIngestMetaMaxSlots);
        if (d_.kv_i8_) {
            l0_.launch(k_ctx_kv_rows_i8_, (uint32_t)Hkv, (uint32_t)n_tot, 1, 64, 1, 1,
                       d_ctx_kv_, lw.k_norm, d_inv_freq_, k_ptrs, v_ptrs, ks_ptrs, vs_ptrs,
                       d_ingest_row_meta_, Hkv, d_.ring_cap_, d_.cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_ctx_kv_rows_bf16_, (uint32_t)Hkv, (uint32_t)n_tot, 1, 64, 1, 1,
                       d_ctx_kv_, lw.k_norm, d_inv_freq_, k_ptrs, v_ptrs,
                       d_ingest_row_meta_, Hkv, d_.ring_cap_, d_.cfg_.rms_norm_eps);
        }
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_ingest(int n) {
    // XE_ASYNC_COMMIT: this list may follow a deferred commit on the replay queue. A barrier without wait events
    // waits for all earlier work on the queue (Level Zero spec), so the order does not rest on driver behaviour.
    if (d_.async_commit_) l0_.barrier();
    if (n <= 8) {
        enqueue_ingest_slice(n, d_ingest_args_, d_.h_ingest_args_);
    } else {
        // n in 9..16: two <=8-row slices inside ONE recorded command list (zero eager fallback, full async defer!).
        enqueue_ingest_slice(8, d_ingest_args_, d_.h_ingest_args_);
        enqueue_ingest_slice(n - 8, d_ingest_args2_, d_.h_ingest_args2_);
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_prefill_ingest(int pos0, int n, int r0) {
    const int H = d_.cfg_.hidden_size;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int fc_k = d_.n_taps_ * H;
    const int kv_n = 2 * Hkv * 128;
    if (d_.use_ingest_i8_) {
        l0_.h2d(d_ingest_args_, d_.h_ingest_args_, 2 * sizeof(int));
        l0_.launch(k_taps_actq8_dev_, (uint32_t)n, 1, 1, 256, 1, 1,
                   target_.dflash_taps_, d_xi8_, d_xsx_, d_ingest_args_, H, d_.n_taps_, target_.dflash_tap_stride());
        auto launch_pre_i8 = [&](const Q4Linear& w, void* out_buf, int N_out, int K_in) {
            if (n <= 8) {
                launch_i8_dpas(w, out_buf, n, N_out, K_in);
                return;
            }
            const uint32_t lsz = (n >= 256) ? 512u : 256u;
            const int m_tile = (int)(lsz >> 1);
            const uint32_t gx = (uint32_t)((N_out + 255) / 256);
            const uint32_t gy = (uint32_t)((n + m_tile - 1) / m_tile);
            l0_.launch(target_.k_i8_row_w8a8_pre_, gx, gy, 1, lsz, 1, 1,
                       d_xi8_, d_xsx_, w.q_pack, w.d_row, out_buf, n, N_out, K_in);
        };
        launch_pre_i8(fc_i8_, d_fc_out_, H, fc_k);
        l0_.launch(k_rmsnorm_actq8_, (uint32_t)n, 1, 1, 256, 1, 1,
                   d_fc_out_, hidden_norm_w_, d_xi8_, d_xsx_, H, d_.cfg_.rms_norm_eps);
        for (auto& lw : layers_) {
            launch_pre_i8(lw.kv_i8, d_ctx_kv_, kv_n, H);
            enqueue_ctx_kv_store(lw, n, d_ingest_args_);
        }
        target_.imm_dirty_ = true;
        return;
    }
    if (d_.kv_i8_) l0_.h2d(d_ingest_args_, d_.h_ingest_args_, 2 * sizeof(int));
    l0_.launch(k_taps_gather_, (uint32_t)((fc_k / 8 + 63) / 64), (uint32_t)n, 1, 64, 1, 1,
               target_.dflash_taps_, d_ctx_in_, H, d_.n_taps_, target_.dflash_tap_stride(), r0);
    if (d_.use_w4_) launch_w4(d_ctx_in_, fc_w4_, d_fc_out_, n, H, fc_k);
    else target_.launch_bf16_linear(d_ctx_in_, fc_w_, d_fc_out_, n, H, fc_k);
    l0_.launch(k_rmsnorm_, (uint32_t)n, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, d_.cfg_.rms_norm_eps);
    // Context K|V reuse the k_proj|v_proj rows of the fused q|k|v weight.
    const size_t kv_row0 = (size_t)d_.tp_plan_.q_dim_local * (size_t)H;
    for (auto& lw : layers_) {
        if (d_.use_w4_) launch_w4(d_ctx_norm_, lw.kv_w4, d_ctx_kv_, n, kv_n, H);
        else target_.launch_bf16_linear(d_ctx_norm_, static_cast<uint16_t*>(lw.qkv_proj) + kv_row0, d_ctx_kv_,
                                        n, kv_n, H);
        if (d_.kv_i8_) {
            enqueue_ctx_kv_store(lw, n, d_ingest_args_); // ingest_context() filled h_ingest_args_ = {pos0, r0}
            continue;
        }
        l0_.launch(k_ctx_kv_, (uint32_t)Hkv, (uint32_t)n, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                   pos0, Hkv, d_.ring_cap_, d_.cfg_.rms_norm_eps);
    }
    target_.imm_dirty_ = true;
}

void Qwen4DFlash2Drafter::ingest_context(int pos0, int n, int r0, bool defer) {
    if (n <= 0) return;
    if (r0 < 0 || pos0 < 0 || r0 + n > target_.dflash_tap_stride()) df_fail("ingest_context rows out of range");
    target_slot_ = target_.active_slot_; // callers ingest with their own slot selected
    if (n > ring_cap_) { // only the last ring_cap positions can ever be attended to
        r0 += n - ring_cap_;
        pos0 += n - ring_cap_;
        n = ring_cap_;
    }
    if (n > 16) { // Prefill ingest: chunked at <=256 rows (uses INT8 W8A8 prefill when use_ingest_i8_).
        const int fc_k = n_taps_ * cfg_.hidden_size;
        const bool has_w8a8_pre = use_ingest_i8_ && target_.k_i8_row_w8a8_pre_ != nullptr &&
                                  ((fc_k & 63) == 0) && ((cfg_.hidden_size & 63) == 0);
        const bool slice_i8_fallback = use_ingest_i8_ && !has_w8a8_pre;
        // The DG2 fallback runs the 8-row row-sliced kernels. enqueue_ingest_slice() already lays all B rows
        // out in one command list (launch_i8_dpas slices B internally), and the prefill scratch is sized for
        // kIngestChunkRows rows, so a 256-row slice avoids the per-8-row host sync without changing math.
        static const bool batch_ingest = env_switch_default("XE_DFLASH_INGEST_BATCH", true);
        const int fallback_step = q4df_ingest_rows(target_.max_batch_, use_ingest_i8_);
        const int step = (slice_i8_fallback && !batch_ingest) ? kDraftSliceRows : fallback_step;
        const bool uses_args = use_ingest_i8_ || kv_i8_;
        if (uses_args) {
            for (auto& rk : ranks_) rk->l0_.wait_submission(rk->ingest_seq_);
        }
        for (int off = 0; off < n; off += step) {
            const int chunk = std::min(step, n - off);
            if (uses_args) {
                h_ingest_args_[0] = pos0 + off;
                h_ingest_args_[1] = r0 + off;
            }
            for (auto& rk : ranks_) {
                if (slice_i8_fallback) {
                    rk->enqueue_ingest_slice(chunk, rk->d_ingest_args_, h_ingest_args_);
                    rk->target_.imm_dirty_ = true;
                } else {
                    rk->enqueue_prefill_ingest(pos0 + off, chunk, r0 + off);
                }
            }
            if (uses_args || off + chunk < n) {
                // Sync before refilling pinned h_ingest_args_ or reusing chunked scratch buffers.
                for (auto& rk : ranks_) {
                    rk->l0_.sync();
                    rk->target_.imm_dirty_ = false;
                }
            }
        }
        return;
    }
    // a deferred ingest list still reads h_ingest_args_ / h_ingest_args2_
    for (auto& rk : ranks_) rk->l0_.wait_submission(rk->ingest_seq_);
    h_ingest_args_[0] = pos0;
    h_ingest_args_[1] = r0;
    if (n > 8) {
        h_ingest_args2_[0] = pos0 + 8;
        h_ingest_args2_[1] = r0 + 8;
    }
    if (use_graph_ && !l0_.ts_enabled_) {
        for (auto& rk : ranks_) {
            ze_command_list_handle_t& g = rk->graph_ingest_[n];
            if (g == nullptr) {
                g = rk->l0_.begin_record();
                rk->enqueue_ingest(n);
                rk->l0_.end_record(g);
            }
            if (rk->target_.imm_dirty_) { rk->l0_.sync(); rk->target_.imm_dirty_ = false; }
        }
        for (auto& rk : ranks_) rk->l0_.submit_recorded(rk->graph_ingest_[n]);
        for (auto& rk : ranks_) {
            if (defer && async_commit_) rk->ingest_seq_ = rk->l0_.defer_last_submission(); // the list starts with the ordering barrier only then
            else rk->l0_.sync_queue();
        }
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        l0_.ts_begin();
        for (auto& rk : ranks_) rk->enqueue_ingest(n);
        for (auto& rk : ranks_) {
            rk->l0_.sync();
            rk->target_.imm_dirty_ = false;
        }
        ts_report(l0_, "ingest n", n, t0);
    }
}

bool Qwen4DFlash2Drafter::can_batch_ingest(const Q4DFlash2IngestSlot* slots, int n_slots) const {
    const RankCtx& rk = *ranks_[0];
    const bool meta_ok = !use_ingest_i8_ && rk.d_ingest_row_meta_ != nullptr && rk.d_ingest_kv_ptrs_ != nullptr;
    const int max_slots = meta_ok ? RankCtx::kBatchIngestMetaMaxSlots : 8;
    if (!batch_propose_ || tp_size() != 1 || slots == nullptr || n_slots < 2 || n_slots > max_slots) return false;
    int n_tot = 0;
    for (int i = 0; i < n_slots; ++i) {
        const auto& sl = slots[i];
        if (sl.drafter == nullptr || &sl.drafter->target_ != &target_ || sl.drafter->tp_size() != 1) return false;
        if (sl.n <= 0 || sl.n > 16 || sl.pos0 < 0 || sl.r0 < 0 || sl.r0 + sl.n > target_.dflash_tap_stride()) return false;
        if (sl.drafter->use_ingest_i8_ != use_ingest_i8_ || sl.drafter->use_w4_ != use_w4_ ||
            sl.drafter->kv_i8_ != kv_i8_ || sl.drafter->ring_cap_ != ring_cap_) return false;
        for (int j = 0; j < i; ++j) {
            if (slots[j].drafter == sl.drafter) return false;
        }
        n_tot += sl.n;
    }
    const int max_n = meta_ok ? RankCtx::kBatchIngestMetaMaxRows
                              : (use_ingest_i8_ ? scratch_rows_ : kQ4DraftMaxRows);
    return n_tot >= 2 && n_tot <= max_n;
}

void Qwen4DFlash2Drafter::ingest_context_batch(const Q4DFlash2IngestSlot* slots, int n_slots, bool defer) {
    if (!can_batch_ingest(slots, n_slots)) {
        for (int i = 0; i < n_slots; ++i) {
            if (slots[i].drafter && slots[i].n > 0) {
                target_.select_slot(slots[i].target_slot);
                slots[i].drafter->ingest_context(slots[i].pos0, slots[i].n, slots[i].r0, defer);
            }
        }
        return;
    }
    RankCtx& rk = *ranks_[0];
    rk.l0_.wait_submission(rk.ingest_seq_);
    int n_tot = 0;
    const bool use_meta = !use_ingest_i8_ && rk.d_ingest_row_meta_ != nullptr && rk.d_ingest_kv_ptrs_ != nullptr;
    if (use_meta) {
        const int L = (int)rk.layers_.size();
        for (int i = 0; i < n_slots; ++i) {
            const auto& sl = slots[i];
            RankCtx* rk_s = sl.drafter->ranks_[0].get();
            rk_s->l0_.wait_submission(rk_s->ingest_seq_);
            sl.drafter->target_slot_ = sl.target_slot;
            for (int l = 0; l < L; ++l) {
                const auto& lw = rk_s->layers_[(size_t)l];
                const size_t base = (size_t)l * 4u * (size_t)RankCtx::kBatchIngestMetaMaxSlots;
                rk.h_ingest_kv_ptrs_[base + 0 * RankCtx::kBatchIngestMetaMaxSlots + (size_t)i] = (uint64_t)(uintptr_t)lw.k_cache;
                rk.h_ingest_kv_ptrs_[base + 1 * RankCtx::kBatchIngestMetaMaxSlots + (size_t)i] = (uint64_t)(uintptr_t)lw.v_cache;
                rk.h_ingest_kv_ptrs_[base + 2 * RankCtx::kBatchIngestMetaMaxSlots + (size_t)i] = (uint64_t)(uintptr_t)lw.k_scale;
                rk.h_ingest_kv_ptrs_[base + 3 * RankCtx::kBatchIngestMetaMaxSlots + (size_t)i] = (uint64_t)(uintptr_t)lw.v_scale;
            }
            for (int t = 0; t < sl.n; ++t) {
                rk.h_ingest_row_meta_[n_tot * 4 + 0] = sl.r0 + t;
                rk.h_ingest_row_meta_[n_tot * 4 + 1] = sl.pos0 + t;
                rk.h_ingest_row_meta_[n_tot * 4 + 2] = i;
                rk.h_ingest_row_meta_[n_tot * 4 + 3] = 0;
                ++n_tot;
            }
        }
        if (use_graph_ && !l0_.ts_enabled_) {
            ze_command_list_handle_t& g = rk.graph_batch_ingest_meta_[n_tot];
            if (g == nullptr) {
                g = rk.l0_.begin_record();
                try {
                    rk.enqueue_ingest_batch_meta(n_tot);
                    rk.l0_.end_record(g);
                } catch (...) {
                    rk.l0_.abort_record();
                    rk.l0_.destroy_recorded(g);
                    g = nullptr;
                    throw;
                }
            }
            if (rk.target_.imm_dirty_) { rk.l0_.sync(); rk.target_.imm_dirty_ = false; }
            rk.l0_.submit_recorded(g);
            if (defer && async_commit_) {
                const uint64_t seq = rk.l0_.defer_last_submission();
                rk.ingest_seq_ = seq;
                for (int i = 0; i < n_slots; ++i) slots[i].drafter->ranks_[0]->ingest_seq_ = seq;
            } else {
                rk.l0_.sync_queue();
            }
        } else {
            rk.enqueue_ingest_batch_meta(n_tot);
            rk.l0_.sync();
            rk.target_.imm_dirty_ = false;
        }
        return;
    }
    RankCtx::BatchIngestGraphKey gkey{};
    gkey.n_slots = static_cast<uint8_t>(n_slots);
    for (int i = 0; i < n_slots; ++i) {
        const auto& sl = slots[i];
        RankCtx* rk_s = sl.drafter->ranks_[0].get();
        rk_s->l0_.wait_submission(rk_s->ingest_seq_);
        sl.drafter->target_slot_ = sl.target_slot;
        sl.drafter->h_ingest_args_[0] = sl.pos0;
        sl.drafter->h_ingest_args_[1] = sl.r0;
        gkey.drafters[(size_t)i] = reinterpret_cast<uintptr_t>(sl.drafter);
        gkey.ns[(size_t)i] = static_cast<uint8_t>(sl.n);
        n_tot += sl.n;
    }
    if (use_graph_ && !l0_.ts_enabled_) {
        auto it = rk.batch_ingest_graphs_.find(gkey);
        if (it == rk.batch_ingest_graphs_.end()) {
            if (rk.batch_ingest_graphs_.size() >= RankCtx::kBatchIngestGraphCacheSize) {
                auto oldest = std::min_element(rk.batch_ingest_graphs_.begin(), rk.batch_ingest_graphs_.end(),
                                               [](const auto& a, const auto& b) {
                                                   return a.second.last_use < b.second.last_use;
                                               });
                rk.l0_.sync_queue();
                rk.l0_.destroy_recorded(oldest->second.commands);
                rk.batch_ingest_graphs_.erase(oldest);
            }
            ze_command_list_handle_t cl = rk.l0_.begin_record();
            try {
                rk.enqueue_ingest_batch(slots, n_slots, n_tot);
                rk.l0_.end_record(cl);
            } catch (...) {
                rk.l0_.abort_record();
                rk.l0_.destroy_recorded(cl);
                throw;
            }
            it = rk.batch_ingest_graphs_.emplace(gkey, RankCtx::BatchProposeCachedGraph{cl, 0}).first;
        }
        it->second.last_use = ++rk.batch_ingest_tick_;
        if (rk.target_.imm_dirty_) { rk.l0_.sync(); rk.target_.imm_dirty_ = false; }
        rk.l0_.submit_recorded(it->second.commands);
        if (defer && async_commit_) {
            const uint64_t seq = rk.l0_.defer_last_submission();
            rk.ingest_seq_ = seq;
            for (int i = 0; i < n_slots; ++i) slots[i].drafter->ranks_[0]->ingest_seq_ = seq;
        } else {
            rk.l0_.sync_queue();
        }
    } else {
        rk.enqueue_ingest_batch(slots, n_slots, n_tot);
        rk.l0_.sync();
        rk.target_.imm_dirty_ = false;
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_draft_logits(void* h_rows, int K) {
    const int H = d_.cfg_.hidden_size;
    // Every head kernel but the shadow linear covers 8 rows; rows 8.. of a 16-row block run as a second slice
    // into the same [K, ...] outputs. K <= 8 is one slice: the launches the 8-row drafter issued.
    const auto bf16_row = [&](void* base, int r0) { return static_cast<void*>(static_cast<uint16_t*>(base) + (size_t)r0 * H); };
    const auto f32_at = [](void* base, size_t off) { return static_cast<void*>(static_cast<float*>(base) + off); };
    const auto i32_at = [](void* base, size_t off) { return static_cast<void*>(static_cast<int*>(base) + off); };
    const size_t part_row = (size_t)lm_wg_ * 16; // q4df_head_*_top16: [K, lm_wg, 16] candidates
    if (d_.head_w4_) {
        for_each_row_slice(K, [&](int r0, int m) {
            l0_.launch(k_head_w4_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1, bf16_row(h_rows, r0), d_head_w_, d_head_sc_,
                       f32_at(d_topk_part_val_, r0 * part_row), i32_at(d_topk_part_idx_, r0 * part_row), m, head_v_, H);
        });
    } else if (d_.head_ == Head::Shadow) {
        target_.launch_linear(target_.lm_head_draft_, h_rows, d_logits_bf16_, K);
        const int tot = K * head_v_;
        l0_.launch(k_bf16_to_f32_, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1,
                   d_logits_bf16_, d_logits_, tot);
    } else if (d_.head_ == Head::TargetExl3) {
        target_.launch_exl3_lm_head_logits(h_rows, d_logits_, K);
    } else if (d_.head_ == Head::TargetInt8 || d_.head_ == Head::CompactInt8) {
        const bool compact = (d_.head_ == Head::CompactInt8);
        l0_.launch(k_lmh_actq8_, (uint32_t)K, 1, 1, 256, 1, 1, h_rows, d_lm_xi8_, d_lm_sx_, H);
        if (block_head(K)) {
            // One pass over the block table for all K rows: target blocks read in place, copied blocks from
            // d_head_w_. Same logits as the 8-row slices below (exact int32 sums, same FP32 order).
            void* tgt_w  = target_.lm_head_i8_w_  ? target_.lm_head_i8_w_  : far_.q_pack;
            void* tgt_sc = target_.lm_head_i8_sc_ ? target_.lm_head_i8_sc_ : far_.d_row;
            void* cp_w   = d_head_w_  ? d_head_w_  : tgt_w;
            void* cp_sc  = d_head_sc_ ? d_head_sc_ : tgt_sc;
            l0_.launch(K > kDraftSliceRows ? k_lmh_blk_m16_ : k_lmh_blk_m8_, (uint32_t)((head_blk_n_ + 7) / 8), 1, 1,
                       128, 1, 1, d_lm_xi8_, d_lm_sx_, tgt_w, tgt_sc, cp_w, cp_sc,
                       d_head_blk_, d_logits_, K, head_v_, H);
            return;
        }
        for_each_row_slice(K, [&](int r0, int m) {
            void* xi = static_cast<int8_t*>(d_lm_xi8_) + (size_t)r0 * H;
            void* sx = f32_at(d_lm_sx_, (size_t)r0);
            if (d_.fused_head_) l0_.launch(k_head_i8_top16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                       xi, sx, d_head_w_, d_head_sc_, f32_at(d_topk_part_val_, r0 * part_row),
                       i32_at(d_topk_part_idx_, r0 * part_row), m, head_v_, H);
            else l0_.launch(k_lmh_i8_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                       xi, sx, compact ? d_head_w_ : target_.lm_head_i8_w_,
                       compact ? d_head_sc_ : target_.lm_head_i8_sc_, f32_at(d_logits_, (size_t)r0 * head_v_),
                       f32_at(d_lm_wg_val_, (size_t)r0 * lm_wg_), i32_at(d_lm_wg_idx_, (size_t)r0 * lm_wg_), m, head_v_, H);
        });
    } else if (d_.head_ == Head::CompactBf16) {
        const float softcap = 0.0f;
        for_each_row_slice(K, [&](int r0, int m) {
            l0_.launch(k_lmh_bf16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                       bf16_row(h_rows, r0), d_head_bf16_, f32_at(d_logits_, (size_t)r0 * head_v_),
                       f32_at(d_lm_wg_val_, (size_t)r0 * lm_wg_), i32_at(d_lm_wg_idx_, (size_t)r0 * lm_wg_),
                       m, head_v_, H, softcap);
        });
    } else {
        const float softcap = 0.0f;
        for_each_row_slice(K, [&](int r0, int m) {
            l0_.launch(k_lmh_bf16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                       bf16_row(h_rows, r0), target_.lm_head_bf16_, f32_at(d_logits_, (size_t)r0 * head_v_),
                       f32_at(d_lm_wg_val_, (size_t)r0 * lm_wg_), i32_at(d_lm_wg_idx_, (size_t)r0 * lm_wg_),
                       m, head_v_, H, softcap);
        });
    }
}

// INT8 VNNI DPAS matmul using already-quantized d_xi8_ / d_xsx_. Uses single-pass M=9..16 kernels when
// B in 9..16, XE_DF_M16_PROJ != 0 and use_fast_proj_, else 8-row slices (exact int32 sums per row).
void Qwen4DFlash2Drafter::RankCtx::launch_i8_dpas(const Q4Linear& w_i8, void* y, int B, int N, int K) {
    if ((N & 15) != 0 || (K & 63) != 0) df_fail("fast INT8 DPAS needs N%16==0 and K%64==0");
    if (B > 8 && B <= 16 && d_.m16_proj_ && d_.use_fast_proj_) {
        if (k_i8_dpas_m16_nosplit_ == nullptr || k_i8_dpas_m16_ks8_ == nullptr || k_i8_dpas_m16_ks16_ == nullptr) {
            if (d_.b16_ || dspine_m16_proj_explicit_on()) {
                df_fail("kernel pack lacks q4df_i8_dpas_m16_*: rebuild with kernels/build_all.sh");
            }
        } else {
            if (N >= 4096) {
                l0_.launch(k_i8_dpas_m16_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1,
                           d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
            } else if (N >= 1024) {
                l0_.launch(k_i8_dpas_m16_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1,
                           d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
            } else {
                l0_.launch(k_i8_dpas_m16_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1,
                           d_xi8_, d_xsx_, w_i8.q_pack, w_i8.d_row, y, B, N, K);
            }
            return;
        }
    }
    auto launch8_range = [&](int base, int count) {
        for_each_row_slice(count, [&](int ro, int m) {
            const int r0 = base + ro;
            void* xi = static_cast<int8_t*>(d_xi8_) + (size_t)r0 * K;
            void* sx = static_cast<float*>(d_xsx_) + r0;
            void* ys = static_cast<uint16_t*>(y) + (size_t)r0 * N;
            if (!d_.use_fast_proj_) {
                l0_.launch(k_i8_dpas_, (uint32_t)(N / 16), 1, 1, (K >= 4096) ? 256u : 128u, 1, 1,
                           xi, sx, w_i8.q_pack, w_i8.d_row, ys, m, N, K);
            } else if (N >= 4096) {
                l0_.launch(k_i8_dpas_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1,
                           xi, sx, w_i8.q_pack, w_i8.d_row, ys, m, N, K);
            } else if (N >= 1024) {
                l0_.launch(k_i8_dpas_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1,
                           xi, sx, w_i8.q_pack, w_i8.d_row, ys, m, N, K);
            } else {
                l0_.launch(k_i8_dpas_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1,
                           xi, sx, w_i8.q_pack, w_i8.d_row, ys, m, N, K);
            }
        });
    };
    // Prefill/ingest B > 16: run full 16-row blocks through the single-pass m16 kernels (half the launches and
    // half the weight reads of 8-row slices; same kb-ascending int32 sums per row, bit-exact with m8 slices).
    static const bool ingest_m16 = []() {
        const char* e = std::getenv("XE_DFLASH_INGEST_M16");
        return !(e != nullptr && std::string(e) == "0");
    }();
    if (ingest_m16 && B > 16 && d_.m16_proj_ && d_.use_fast_proj_ &&
        k_i8_dpas_m16_nosplit_ != nullptr && k_i8_dpas_m16_ks8_ != nullptr && k_i8_dpas_m16_ks16_ != nullptr) {
        const int full16 = (B / 16) * 16;
        for (int r0 = 0; r0 < full16; r0 += 16) {
            void* xi = static_cast<int8_t*>(d_xi8_) + (size_t)r0 * K;
            void* sx = static_cast<float*>(d_xsx_) + r0;
            void* ys = static_cast<uint16_t*>(y) + (size_t)r0 * N;
            if (N >= 4096) {
                l0_.launch(k_i8_dpas_m16_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1,
                           xi, sx, w_i8.q_pack, w_i8.d_row, ys, 16, N, K);
            } else if (N >= 1024) {
                l0_.launch(k_i8_dpas_m16_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1,
                           xi, sx, w_i8.q_pack, w_i8.d_row, ys, 16, N, K);
            } else {
                l0_.launch(k_i8_dpas_m16_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1,
                           xi, sx, w_i8.q_pack, w_i8.d_row, ys, 16, N, K);
            }
        }
        if (full16 < B) launch8_range(full16, B - full16);
        return;
    }
    launch8_range(0, B);
}

// y[B, N] = x[B, K] W^T. INT8 path: per-row INT8 activations, then XMX i8 DPAS with exact int32 sums.
void Qwen4DFlash2Drafter::RankCtx::launch_proj(void* x, void* w_bf16, const Q4Linear& w_i8, void* y, int B, int N, int K) {
    if (!d_.use_i8_) {
        target_.launch_bf16_linear(x, w_bf16, y, B, N, K);
        return;
    }
    l0_.launch(k_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, x, d_xi8_, d_xsx_, K);
    launch_i8_dpas(w_i8, y, B, N, K);
}

void Qwen4DFlash2Drafter::RankCtx::launch_w4(void* x, const Q4DFW4& w, void* y, int M, int N, int K) {
    const int tile = M <= 8 ? 8 : 16;
    l0_.launch(tile == 8 ? k_w4_m8_ : k_w4_m16_, (uint32_t)(N/16), (uint32_t)((M+tile-1)/tile), 1, 128, 1, 1,
               x, w.words, w.scales, y, M, N, K);
}

void Qwen4DFlash2Drafter::RankCtx::launch_w4_swiglu(void* x, const Q4DFW4& w, void* y, int M, int I, int K) {
    if (M > 8 && k_w4_swiglu_m16_ != nullptr) {
        l0_.launch(k_w4_swiglu_m16_, (uint32_t)(I / 16), (uint32_t)((M + 15) / 16), 1, 256, 1, 1,
                   x, w.words, w.scales, y, M, I, K);
        return;
    }
    for_each_row_slice(M, [&](int r0, int m) {
        l0_.launch(k_w4_swiglu_, (uint32_t)(I / 16), 1, 1, 256, 1, 1,
                   static_cast<uint16_t*>(x) + (size_t)r0 * K, w.words,
                   w.scales, static_cast<uint16_t*>(y) + (size_t)r0 * I, m, I, K);
    });
}

void Qwen4DFlash2Drafter::RankCtx::launch_small(void* x, void* w, void* y, int M, int N, int K) {
    if (!d_.small_xmx_) {
        target_.launch_bf16_linear(x, w, y, M, N, K);
        return;
    }
    if (M > 8 && k_small_xmx_m16_ != nullptr) {
        l0_.launch(k_small_xmx_m16_, (uint32_t)(N / 16), (uint32_t)((M + 15) / 16), 1, 128, 1, 1,
                   x, w, y, M, N, K);
        return;
    }
    for_each_row_slice(M, [&](int r0, int m) { // q4df_small_bf16_m8 covers 8 rows
        l0_.launch(k_small_xmx_, (uint32_t)(N/16), 1, 1, 128, 1, 1, static_cast<uint16_t*>(x) + (size_t)r0 * K, w,
                   static_cast<uint16_t*>(y) + (size_t)r0 * N, m, N, K);
    });
}

// XE_DFLASH_TP=1: sums the GPUs' row-parallel partial [B, H] in place. A no-op on a one-GPU drafter.
void Qwen4DFlash2Drafter::RankCtx::enqueue_tp_allreduce(void* buf, int B) {
    const int tp = d_.tp_size();
    if (tp <= 1) return;
    const int H = d_.cfg_.hidden_size;
    if (!d_.tp_group_->peer_p2p_) {
        l0_.launch(k_tp_ar_host_small_, (uint32_t)B, 1u, 1u, 256u, 1u, 1u,
                   buf, d_.h_tp_recv_, d_.h_tp_flags_, d_tp_epoch_, d_tp_err_,
                   rank_, tp, H, d_.tp_slot_stride_);
        return;
    }
    if (!target_.tp_ar_small_1wg_) {
        l0_.launch(k_tp_ar_small_rows_, (uint32_t)B, 1u, 1u, 256u, 1u, 1u,
                   buf, d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                   rank_, tp, H, d_.tp_slot_stride_, target_.tp_p2p_posted_flag_);
    } else {
        l0_.launch(k_tp_ar_small_, 1u, 1u, 1u, 256u, 1u, 1u,
                   buf, d_tp_peer_bufs_, d_tp_peer_flags_, d_tp_epoch_, d_tp_err_,
                   rank_, tp, B * H, d_.tp_slot_stride_);
    }
}

// Block attention partials of B rows starting at row r0 into d_attn_part_o_ / d_attn_part_ml_.
// Each slot's partials are disjoint at offset r0 * Hq * kMaxSplits, so per-slot splits never collide.
void Qwen4DFlash2Drafter::RankCtx::enqueue_block_attn_at(const Q4DFlash2Layer& lw, void* d_anchor_ptr,
                                                         void* d_open_mask_ptr, int r0, int B, int splits,
                                                         int part_stride) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int Hq = d_.tp_plan_.num_heads_local;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int G = Hq / Hkv;
    const int n_hg = (G + 7) / 8;
    const int causal = cfg.is_causal ? 1 : 0;
    const float attn_scale = 1.0f / std::sqrt(128.0f);
    if (B > kQ4DraftMaxRows) df_fail("block attention covers at most 16 rows");
    void* q_ptr  = static_cast<uint16_t*>(d_q_)  + (size_t)r0 * (size_t)Hq * 128;
    void* kb_ptr = static_cast<uint16_t*>(d_kb_) + (size_t)r0 * (size_t)Hkv * 128;
    void* vb_ptr = static_cast<uint16_t*>(d_vb_) + (size_t)r0 * (size_t)Hkv * 128;
    void* po_ptr = static_cast<float*>(d_attn_part_o_)  + (size_t)r0 * (size_t)Hq * (size_t)part_stride * 128;
    void* ml_ptr = static_cast<float*>(d_attn_part_ml_) + (size_t)r0 * (size_t)Hq * (size_t)part_stride * 2;
    if (d_.is_xedraft_) {
        const bool xe_open_attn_hints = d_.xe_hints_ && !d_.xe_host_copy_bonus_;
        if (!d_.kv_i8_ && d_.use_xmx_attn_ && !d_.xe_bidir_attn_ && !xe_open_attn_hints &&
            d_.xe_passes_ == 1 && B <= 8) {
            // Strictly causal anchor-only mask (open_mask == 1u): dispatch the fast 8-row XMX kernel.
            l0_.launch(k_block_attn_xmx_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                       q_ptr, lw.k_cache, lw.v_cache, kb_ptr, vb_ptr, po_ptr, ml_ptr,
                       d_anchor_ptr, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, /*causal=*/1, attn_scale);
            return;
        }
        if (d_.kv_i8_) {
            l0_.launch(k_block_attn_m16_open_i8_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                       q_ptr, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, kb_ptr, vb_ptr, po_ptr, ml_ptr,
                       d_anchor_ptr, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, d_open_mask_ptr, attn_scale);
        } else if (!d_.use_xmx_attn_) {
            l0_.launch(k_attn_split_open_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * G), 1, 1,
                       q_ptr, lw.k_cache, lw.v_cache, kb_ptr, vb_ptr, po_ptr, ml_ptr,
                       d_anchor_ptr, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, d_open_mask_ptr, attn_scale);
        } else {
            l0_.launch(k_block_attn_m16_open_bf16_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                       q_ptr, lw.k_cache, lw.v_cache, kb_ptr, vb_ptr, po_ptr, ml_ptr,
                       d_anchor_ptr, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, d_open_mask_ptr, attn_scale);
        }
        return;
    }
    if (d_.kv_i8_) {
        l0_.launch(k_block_attn_m16_i8_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                   q_ptr, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, kb_ptr, vb_ptr, po_ptr, ml_ptr,
                   d_anchor_ptr, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, causal, attn_scale);
    } else if (!d_.use_xmx_attn_) {
        l0_.launch(k_attn_split_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * G), 1, 1,
                   q_ptr, lw.k_cache, lw.v_cache, kb_ptr, vb_ptr, po_ptr, ml_ptr,
                   d_anchor_ptr, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, causal, attn_scale);
    } else if (d_.b16_) {
        l0_.launch(k_block_attn_m16_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                   q_ptr, lw.k_cache, lw.v_cache, kb_ptr, vb_ptr, po_ptr, ml_ptr,
                   d_anchor_ptr, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, causal, attn_scale);
    } else {
        if (B > 8) df_fail("q4df_block_attn_xmx_bf16 covers at most 8 rows");
        l0_.launch(k_block_attn_xmx_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1,
                   q_ptr, lw.k_cache, lw.v_cache, kb_ptr, vb_ptr, po_ptr, ml_ptr,
                   d_anchor_ptr, B, Hq, Hkv, cfg.sliding_window, d_.ring_cap_, causal, attn_scale);
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_block_attn(const Q4DFlash2Layer& lw, int B, int splits) {
    enqueue_block_attn_at(lw, d_anchor_, d_open_mask_, 0, B, splits);
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_xedraft_propose(int K, int splits) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int B = 1 + K;
    const int H = cfg.hidden_size;
    const int I = d_.tp_plan_.intermediate_local;
    const int Hq = d_.tp_plan_.num_heads_local;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int qkv_n = (Hq + 2 * Hkv) * 128;
    const int inj_r = d_.xedraft_cfg_.injection_rank;
    const bool inj_up_i8 = d_.use_i8_ && ((inj_r % 64) == 0);

    // Always order behind earlier replay-queue work (deferred commit/ingest or another slot's propose_submit).
    l0_.barrier();
    // Pinned sources: a recorded list reads them when it runs, so propose_submit / Pass 2 refills them first.
    l0_.h2d(d_h_, d_.h_blk_emb_, (size_t)B * H * 2);
    l0_.h2d(d_anchor_, d_.h_anchor_, 2 * sizeof(int));
    const bool xe_open_attn_hints = d_.xe_hints_ && !d_.xe_host_copy_bonus_;
    const bool xe_fast_m8_causal = !d_.kv_i8_ && d_.use_xmx_attn_ && !d_.xe_bidir_attn_ && !xe_open_attn_hints &&
                                   d_.xe_passes_ == 1 && B <= 8;
    if (!xe_fast_m8_causal) {
        l0_.h2d(d_open_mask_, d_.h_open_mask_, sizeof(uint32_t));
    }

    // Ping-pong residual buffers: hbuf[layer_in] holds the unmodified layer input so DSpine low-rank injection
    // (row i >= 1 adds gate * up(down(h_in[i - 1])), row 0 adds 0) never races with in-place updates.
    void* const hbuf[2] = {d_h_, d_h_alt_};
    if (d_.use_i8_) {
        l0_.launch(k_rmsnorm_actq8_, (uint32_t)B, 1, 1, 256, 1, 1,
                   hbuf[0], layers_[0].input_layernorm, d_xi8_, d_xsx_, H, cfg.rms_norm_eps);
    } else {
        l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   hbuf[0], layers_[0].input_layernorm, d_norm_, H, cfg.rms_norm_eps);
    }

    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = layers_[l];
        const DspineLayerBufs hb = dspine_layer_bufs(l);

        // 1. QKV projection + QK-norm + RoPE + open-key block attention + O projection (NO conv!).
        if (d_.use_i8_) launch_i8_dpas(lw.qkv_i8, d_qkv_, B, qkv_n, H);
        else target_.launch_bf16_linear(d_norm_, lw.qkv_proj, d_qkv_, B, qkv_n, H);

        l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                   d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                   d_anchor_, Hq, Hkv, cfg.rms_norm_eps);
        enqueue_block_attn(lw, B, splits);

        if (d_.use_i8_ && Hq <= 16) {
            l0_.launch(k_attn_merge_actq8_, (uint32_t)B, 1, 1, (uint32_t)(16 * Hq), 1, 1,
                       d_attn_part_o_, d_attn_part_ml_, d_xi8_, d_xsx_, Hq, splits);
            launch_i8_dpas(lw.o_i8, d_o_out_, B, H, Hq * 128);
        } else {
            l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                       d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
            launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);
        }

        // 2. Out-of-place attention residual add (hbuf[layer_in] -> hbuf[layer_out]) + post_attention_layernorm.
        l0_.launch(k_add_rmsnorm_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                   hbuf[hb.layer_in], d_o_out_, hbuf[hb.layer_out], hbuf[hb.layer_in], lw.inj_gate,
                   lw.post_attention_layernorm, d_norm_, H, cfg.rms_norm_eps, 0);

        // 3. SwiGLU MLP.
        if (d_.use_i8_) {
            l0_.launch(k_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, d_norm_, d_xi8_, d_xsx_, H);
            launch_i8_dpas(lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
            l0_.launch(k_silu_mul_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, d_mlp_gu_, d_xi8_, d_xsx_, I);
            launch_i8_dpas(lw.down_i8, d_o_out_, B, H, I);
        } else {
            target_.launch_bf16_linear(d_norm_, lw.gate_up, d_mlp_gu_, B, 2 * I, H);
            l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, I);
            target_.launch_bf16_linear(d_mlp_act_, lw.down, d_o_out_, B, H, I);
        }

        // 4. DSpine low-rank injection from layer input rows [0 .. B - 2]: up(down(h_in[0..B-2])).
        launch_proj(hbuf[hb.layer_in], lw.inj_down, lw.inj_down_i8, d_inj_mid_, B - 1, inj_r, H);
        if (inj_up_i8) launch_proj(d_inj_mid_, lw.inj_up, lw.inj_up_i8, d_inj_up_, B - 1, H, inj_r);
        else target_.launch_bf16_linear(d_inj_mid_, lw.inj_up, d_inj_up_, B - 1, H, inj_r);

        // 5. MLP residual + gated injection (row 0 adds 0; row i >= 1 adds gate * d_inj_up_[i - 1]) + next RMSNorm.
        void* next_norm_w = (l + 1 < cfg.num_layers) ? layers_[l + 1].input_layernorm : final_norm_w_;
        l0_.launch(k_add_rmsnorm_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                   hbuf[hb.layer_out], d_o_out_, hbuf[hb.layer_out], d_inj_up_, lw.inj_gate,
                   next_norm_w, d_norm_, H, cfg.rms_norm_eps, 1);
        if (l + 1 < cfg.num_layers && d_.use_i8_) {
            l0_.launch(k_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, d_norm_, d_xi8_, d_xsx_, H);
        }
    }

    // 6. Compact LM head (in-place INT8 or compact BF16 fallback) + top-16 + ID remap + D2H.
    void* h_mask = static_cast<uint16_t*>(d_norm_) + H; // rows 1..K predict positions anchor_pos+1 .. anchor_pos+K
    const int top_k = cfg.selector_top_k;
    enqueue_draft_logits(h_mask, K);
    if (d_.use_topk16_) {
        l0_.launch(k_topk16_s1_, (uint32_t)((topk16_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk16_chunks_);
        l0_.launch(k_topk16_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk16_chunks_, top_k);
    } else {
        enqueue_topk64(K, top_k);
    }
    if (d_.head_ == Head::CompactInt8 || d_.head_ == Head::CompactBf16) {
        l0_.launch(k_remap_ids_, (uint32_t)((K * top_k + 255) / 256), 1, 1, 256, 1, 1,
                   d_cand_idx_, d_head_ids_, K * top_k);
    }
    l0_.d2h(h_cand_val_, d_cand_val_, (size_t)K * top_k * sizeof(float));
    l0_.d2h(h_cand_idx_, d_cand_idx_, (size_t)K * top_k * sizeof(int));
    if (rank_ == 0 && (d_.h_sel_pred_cb_ || d_.ar32_w_) && sel_hidden_proj_ && d_sel_hproj_ && h_sel_hproj_) {
        const int sel_proj_dim = d_.xe_sel_proj_dim();
        launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K, sel_proj_dim, H);
        l0_.d2h(h_sel_hproj_, d_sel_hproj_, (size_t)K * (size_t)sel_proj_dim * sizeof(uint16_t));
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_xedraft_v2_propose(int K, int splits) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int B = 1 + K;
    const int H = cfg.hidden_size;
    const int I = d_.tp_plan_.intermediate_local;
    const int Hq = d_.tp_plan_.num_heads_local;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int qkv_n = (Hq + 2 * Hkv) * 128;
    const int conv_n = 4 * (H / cfg.conv_group_size);
    const int pre_side = 0;

    // Always order behind earlier replay-queue work (deferred commit/ingest or another slot's propose_submit).
    l0_.barrier();
    // Pinned sources: a recorded list reads them when it runs, so propose_submit / Pass 2 refills them first.
    l0_.h2d(d_h_, d_.h_blk_emb_, (size_t)B * H * 2);
    l0_.h2d(d_anchor_, d_.h_anchor_, 2 * sizeof(int));
    const bool xe_open_attn_hints = d_.xe_hints_ && !d_.xe_host_copy_bonus_;
    const bool xe_fast_m8_causal = !d_.kv_i8_ && d_.use_xmx_attn_ && !d_.xe_bidir_attn_ && !xe_open_attn_hints &&
                                   d_.xe_passes_ == 1 && B <= 8;
    if (!xe_fast_m8_causal) {
        l0_.h2d(d_open_mask_, d_.h_open_mask_, sizeof(uint32_t));
    }

    // Ping-pong residual buffers: hbuf[layer_in] holds the unmodified layer input so DSpine elementwise gate
    // injection (row i >= 1 adds inj_gate * h_in[i - 1], row 0 adds 0) never races with in-place updates.
    void* const hbuf[2] = {d_h_, d_h_alt_};
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
               hbuf[0], layers_[0].input_layernorm, d_norm_, H, cfg.rms_norm_eps);

    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = layers_[l];
        const DspineLayerBufs hb = dspine_layer_bufs(l);

        // 1. Pre-attention GConv + QKV projection + QK-norm + RoPE + open-key block attention + O projection.
        launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, B, conv_n, H);
        if (d_.use_w4_) {
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_, B, H, cfg.conv_group_size, pre_side);
            launch_w4(d_conv_out_, lw.qkv_w4, d_qkv_, B, qkv_n, H);
        } else if (d_.use_i8_) {
            l0_.launch(k_gconv_pre_actq8_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_xi8_, d_xsx_, H, cfg.conv_group_size);
            launch_i8_dpas(lw.qkv_i8, d_qkv_, B, qkv_n, H);
        } else {
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_, B, H, cfg.conv_group_size, pre_side);
            target_.launch_bf16_linear(d_conv_out_, lw.qkv_proj, d_qkv_, B, qkv_n, H);
        }

        l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                   d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                   d_anchor_, Hq, Hkv, cfg.rms_norm_eps);
        enqueue_block_attn(lw, B, splits);

        if (d_.use_i8_ && Hq <= 16) {
            l0_.launch(k_attn_merge_actq8_, (uint32_t)B, 1, 1, (uint32_t)(16 * Hq), 1, 1,
                       d_attn_part_o_, d_attn_part_ml_, d_xi8_, d_xsx_, Hq, splits);
            launch_i8_dpas(lw.o_i8, d_o_out_, B, H, Hq * 128);
        } else {
            l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                       d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
            if (d_.use_w4_) launch_w4(d_attn_out_, lw.o_w4, d_o_out_, B, H, Hq * 128);
            else launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);
        }

        // 2. Post-attention GConv + out-of-place residual add (hbuf[layer_in] -> hbuf[layer_out]) + post_attention_layernorm.
        l0_.launch(k_post_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.attn_base_kernel, hbuf[hb.layer_in], hbuf[hb.layer_out],
                   hbuf[hb.layer_in], lw.inj_gate, lw.post_attention_layernorm, d_norm_,
                   H, cfg.conv_group_size, cfg.rms_norm_eps, 0);

        // 3. Pre-MLP GConv + SwiGLU MLP.
        launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, B, conv_n, H);
        if (d_.use_w4_) {
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_, B, H, cfg.conv_group_size, pre_side);
            launch_w4_swiglu(d_conv_out_, lw.gate_up_w4, d_mlp_act_, B, I, H);
            launch_w4(d_mlp_act_, lw.down_w4, d_o_out_, B, H, I);
        } else if (d_.use_i8_) {
            l0_.launch(k_gconv_pre_actq8_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_xi8_, d_xsx_, H, cfg.conv_group_size);
            launch_i8_dpas(lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
            l0_.launch(k_silu_mul_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, d_mlp_gu_, d_xi8_, d_xsx_, I);
            launch_i8_dpas(lw.down_i8, d_o_out_, B, H, I);
        } else {
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_, B, H, cfg.conv_group_size, pre_side);
            target_.launch_bf16_linear(d_conv_out_, lw.gate_up, d_mlp_gu_, B, 2 * I, H);
            l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, I);
            target_.launch_bf16_linear(d_mlp_act_, lw.down, d_o_out_, B, H, I);
        }

        // 4. Post-MLP GConv + residual + DSpine elementwise gate injection (row i >= 1 adds inj_gate * h_in[i - 1]) + next RMSNorm.
        void* next_norm_w = (l + 1 < cfg.num_layers) ? layers_[l + 1].input_layernorm : final_norm_w_;
        l0_.launch(k_post_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, hbuf[hb.layer_out], hbuf[hb.layer_out],
                   hbuf[hb.layer_in], lw.inj_gate, next_norm_w, d_norm_,
                   H, cfg.conv_group_size, cfg.rms_norm_eps, 1);
    }

    // 5. Compact LM head (in-place INT8 or compact BF16 fallback) + top-16 + ID remap + D2H.
    void* h_mask = static_cast<uint16_t*>(d_norm_) + H; // rows 1..K predict positions anchor_pos+1 .. anchor_pos+K
    const int top_k = cfg.selector_top_k;
    enqueue_draft_logits(h_mask, K);
    if (d_.use_topk16_) {
        l0_.launch(k_topk16_s1_, (uint32_t)((topk16_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
                   d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk16_chunks_);
        l0_.launch(k_topk16_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                   d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk16_chunks_, top_k);
    } else {
        enqueue_topk64(K, top_k);
    }
    if (d_.head_ == Head::CompactInt8 || d_.head_ == Head::CompactBf16) {
        l0_.launch(k_remap_ids_, (uint32_t)((K * top_k + 255) / 256), 1, 1, 256, 1, 1,
                   d_cand_idx_, d_head_ids_, K * top_k);
    }
    l0_.d2h(h_cand_val_, d_cand_val_, (size_t)K * top_k * sizeof(float));
    l0_.d2h(h_cand_idx_, d_cand_idx_, (size_t)K * top_k * sizeof(int));
    if (rank_ == 0 && (d_.h_sel_pred_cb_ || d_.ar32_w_) && sel_hidden_proj_ && d_sel_hproj_ && h_sel_hproj_) {
        const int sel_proj_dim = d_.xe_sel_proj_dim();
        launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K, sel_proj_dim, H);
        l0_.d2h(h_sel_hproj_, d_sel_hproj_, (size_t)K * (size_t)sel_proj_dim * sizeof(uint16_t));
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_propose(int K, int splits) {
    if (d_.is_xedraft_) {
        if (d_.is_xedraft_v2()) enqueue_xedraft_v2_propose(K, splits);
        else enqueue_xedraft_propose(K, splits);
        return;
    }
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int B = 1 + K;
    const int H = cfg.hidden_size;
    const int I = d_.tp_plan_.intermediate_local;
    const int Hq = d_.tp_plan_.num_heads_local;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int qkv_n = (Hq + 2 * Hkv) * 128;
    const int conv_n = 4 * (H / cfg.conv_group_size);
    const int pre_side = 0, post_side = 1;

    // Always order behind earlier replay-queue work (deferred commit/ingest or another slot's propose_submit).
    l0_.barrier();
    // Pinned sources: a recorded list reads them when it runs, so propose() refills them before each replay.
    l0_.h2d(d_h_, d_.h_blk_emb_, (size_t)B * H * 2);
    l0_.h2d(d_anchor_, d_.h_anchor_, 2 * sizeof(int));

    if (d_.use_fast_proj_ || d_.use_w4_) {
        const bool inject = !cfg.dspine_gate_tensor.empty();
        void* const hbuf[2] = {d_h_, d_h_alt_}; // DSpine ping-pong: hbuf[0] receives the H2D above
        auto pre_conv = [&](void* base) {
            if (d_.use_w4_) {
                l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                           d_norm_, d_conv_coeff_, base, d_conv_out_, B, H, cfg.conv_group_size, pre_side);
            } else {
                l0_.launch(k_gconv_pre_actq8_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_norm_, d_conv_coeff_, base, d_xi8_, d_xsx_, H, cfg.conv_group_size);
            }
        };
        l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, layers_[0].input_layernorm, d_norm_, H, cfg.rms_norm_eps);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers_[l];
            launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, B, conv_n, H);
            pre_conv(lw.attn_base_kernel);
            if (d_.use_w4_) launch_w4(d_conv_out_, lw.qkv_w4, d_qkv_, B, qkv_n, H);
            else launch_i8_dpas(lw.qkv_i8, d_qkv_, B, qkv_n, H);

            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                       d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                       d_anchor_, Hq, Hkv, cfg.rms_norm_eps);
            if (d_.chain_enabled_ && lw.blk_k_save && lw.blk_v_save) {
                const size_t save_bytes = (size_t)K * (size_t)Hkv * 128 * 2;
                l0_.d2d(lw.blk_k_save, d_kb_, save_bytes);
                l0_.d2d(lw.blk_v_save, d_vb_, save_bytes);
            }
            enqueue_block_attn(lw, B, splits);
            if (Hq <= 16 && !d_.use_w4_) {
                l0_.launch(k_attn_merge_actq8_, (uint32_t)B, 1, 1, (uint32_t)(16 * Hq), 1, 1,
                           d_attn_part_o_, d_attn_part_ml_, d_xi8_, d_xsx_, Hq, splits);
                launch_i8_dpas(lw.o_i8, d_o_out_, B, H, Hq * 128);
            } else {
                l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                           d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
                if (d_.use_w4_) launch_w4(d_attn_out_, lw.o_w4, d_o_out_, B, H, Hq * 128);
                else launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);
            }
            enqueue_tp_allreduce(d_o_out_, B);

            // DSpine: the layer input stays in hbuf[layer_in] for the whole layer, so the injection rows the MLP
            // post-add reads are never written by a concurrent work-group (no in-place race).
            const DspineLayerBufs hb = dspine_layer_bufs(l);
            if (inject) {
                l0_.launch(k_post_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.attn_base_kernel, hbuf[hb.layer_in], hbuf[hb.layer_out],
                           hbuf[hb.layer_in], lw.inj_gate, lw.post_attention_layernorm, d_norm_,
                           H, cfg.conv_group_size, cfg.rms_norm_eps, 0);
            } else {
                l0_.launch(k_gconv_post_add_rms_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_h_, lw.post_attention_layernorm,
                           d_norm_, H, cfg.conv_group_size, cfg.rms_norm_eps);
            }

            launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, B, conv_n, H);
            pre_conv(lw.mlp_base_kernel);
            if (d_.use_w4_) {
                launch_w4_swiglu(d_conv_out_, lw.gate_up_w4, d_mlp_act_, B, I, H);
                launch_w4(d_mlp_act_, lw.down_w4, d_o_out_, B, H, I);
            } else {
                launch_i8_dpas(lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
                l0_.launch(k_silu_mul_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, d_mlp_gu_, d_xi8_, d_xsx_, I);
                launch_i8_dpas(lw.down_i8, d_o_out_, B, H, I);
            }
            enqueue_tp_allreduce(d_o_out_, B);

            void* next_norm_w = (l + 1 < cfg.num_layers) ? layers_[l + 1].input_layernorm : final_norm_w_;
            if (inject) {
                l0_.launch(k_post_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, hbuf[hb.layer_out], hbuf[hb.layer_out],
                           hbuf[hb.layer_in], lw.inj_gate, next_norm_w, d_norm_,
                           H, cfg.conv_group_size, cfg.rms_norm_eps, 1);
            } else {
                l0_.launch(k_gconv_post_add_rms_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_h_, next_norm_w,
                           d_norm_, H, cfg.conv_group_size, cfg.rms_norm_eps);
            }
        }
    } else {
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers_[l];
            if (l == 0) {
                l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_h_, lw.input_layernorm, d_norm_, H, cfg.rms_norm_eps);
            } else {
                l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                           d_h_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg.rms_norm_eps);
            }

            launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, B, conv_n, H);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                       B, H, cfg.conv_group_size, pre_side);

            launch_proj(d_conv_out_, lw.qkv_proj, lw.qkv_i8, d_qkv_, B, qkv_n, H);
            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                       d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                       d_anchor_, Hq, Hkv, cfg.rms_norm_eps);
            if (d_.chain_enabled_ && lw.blk_k_save && lw.blk_v_save) {
                const size_t save_bytes = (size_t)K * (size_t)Hkv * 128 * 2;
                l0_.d2d(lw.blk_k_save, d_kb_, save_bytes);
                l0_.d2d(lw.blk_v_save, d_vb_, save_bytes);
            }
            enqueue_block_attn(lw, B, splits);
            l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                       d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
            launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, B, H, Hq * 128);
            enqueue_tp_allreduce(d_o_out_, B);

            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                       B, H, cfg.conv_group_size, post_side);
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, d_conv_out_, lw.post_attention_layernorm, d_norm_, H, cfg.rms_norm_eps);

            launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, B, conv_n, H);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_,
                       B, H, cfg.conv_group_size, pre_side);
            launch_proj(d_conv_out_, lw.gate_up, lw.gate_up_i8, d_mlp_gu_, B, 2 * I, H);
            l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, I);
            launch_proj(d_mlp_act_, lw.down, lw.down_i8, d_o_out_, B, H, I);
            enqueue_tp_allreduce(d_o_out_, B);
            l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                       d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_mlp_out_,
                       B, H, cfg.conv_group_size, post_side);
        }

        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                   d_h_, d_mlp_out_, final_norm_w_, d_norm_, H, cfg.rms_norm_eps);
    }
    void* h_mask = static_cast<uint16_t*>(d_norm_) + H; // rows 1..K predict positions anchor_pos+1 .. anchor_pos+K

    const int top_k = cfg.selector_top_k;
    if (head_v_ > 0) {
        enqueue_draft_logits(h_mask, K);
        if (d_.use_topk16_) {
            if (!d_.fused_head_) l0_.launch(k_topk16_s1_, (uint32_t)((topk16_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
                       d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk16_chunks_);
            l0_.launch(k_topk16_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk16_chunks_, top_k);
        } else {
            enqueue_topk64(K, top_k);
        }
        // Compact head: top-k indices are head rows; the selector and the host need token ids.
        if (d_.head_ == Head::CompactInt8) {
            l0_.launch(k_remap_ids_, (uint32_t)((K * top_k + 255) / 256), 1, 1, 256, 1, 1,
                       d_cand_idx_, d_head_ids_, K * top_k);
        }
    }

    if (!d_.host_sel_) {
        launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K, cfg.selector_rank, H);
        l0_.launch(k_score_edges_, (uint32_t)K, (uint32_t)top_k, 1, 16, 1, 1,
                   sel_pred_cb_, sel_succ_cb_, d_sel_hproj_, d_cand_idx_, d_cand_val_,
                   d_edge_scores_, d_anchor_, top_k);
        l0_.d2h(h_cand_idx_,    d_cand_idx_,    (size_t)K * top_k * sizeof(int));
        l0_.d2h(h_edge_scores_, d_edge_scores_, (size_t)K * top_k * top_k * sizeof(float));
        return;
    }
    // Host-RAM selector (XE_DFLASH_HOST_SEL=1 / XE_DFLASH_W4=1 / XE_DFLASH_TP=1): D2H candidates + h_proj, score active row on CPU.
    if (head_v_ > 0) {
        l0_.d2h(h_cand_val_, d_cand_val_, (size_t)K * top_k * sizeof(float));
        l0_.d2h(h_cand_idx_, d_cand_idx_, (size_t)K * top_k * sizeof(int));
    }
    if (rank_ == 0) {
        launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K, cfg.selector_rank, H);
        l0_.d2h(h_sel_hproj_, d_sel_hproj_, (size_t)K * cfg.selector_rank * sizeof(uint16_t));
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_draft_logits_batch(void* h_rows, const Q4DFlash2BatchSlot* slots,
                                                              int n_slots, int K_tot) {
    if (d_.head_ != Head::CompactInt8 || d_.ring_n_ == 0) {
        enqueue_draft_logits(h_rows, K_tot);
        return;
    }
    const int H = d_.cfg_.hidden_size;
    const auto bf16_row = [&](void* base, int r0) {
        return static_cast<void*>(static_cast<uint16_t*>(base) + (size_t)r0 * (size_t)H);
    };
    const auto f32_at = [](void* base, size_t off) { return static_cast<void*>(static_cast<float*>(base) + off); };
    const auto i32_at = [](void* base, size_t off) { return static_cast<void*>(static_cast<int*>(base) + off); };
    const size_t part_row = (size_t)lm_wg_ * 16;

    // CompactInt8 with per-slot dynamic ring (ring_n_ > 0):
    // When block-indexed INT8 head kernels are available (default v0.14.0+ pack), compute the shared
    // static rows [0, shared_rows) ONCE across all K_tot rows (94%+ of head weight bytes), then compute
    // each slot's tiny per-slot ring tail [shared_rows, head_v_) using that slot's own ring weights.
    if (!d_.fused_head_ && !d_.head_w4_ && d_head_blk_ != nullptr &&
        k_lmh_blk_m8_ != nullptr && k_lmh_blk_m16_ != nullptr && d_ring_logits_ != nullptr) {
        const Q4CompactHeadSplit sp = q4_dflash_compact_head_split(d_.static_n_, head_v_);
        l0_.launch(k_lmh_actq8_, (uint32_t)K_tot, 1, 1, 256, 1, 1, h_rows, d_lm_xi8_, d_lm_sx_, H);
        if (sp.shared_grid_x > 0) {
            void* tgt_w  = target_.lm_head_i8_w_  ? target_.lm_head_i8_w_  : far_.q_pack;
            void* tgt_sc = target_.lm_head_i8_sc_ ? target_.lm_head_i8_sc_ : far_.d_row;
            void* cp_w   = d_head_w_  ? d_head_w_  : tgt_w;
            void* cp_sc  = d_head_sc_ ? d_head_sc_ : tgt_sc;
            l0_.launch(K_tot > kDraftSliceRows ? k_lmh_blk_m16_ : k_lmh_blk_m8_,
                       (uint32_t)sp.shared_grid_x, 1, 1, 128, 1, 1,
                       d_lm_xi8_, d_lm_sx_, tgt_w, tgt_sc,
                       cp_w, cp_sc, d_head_blk_, d_logits_, K_tot, head_v_, H);
        }
        if (sp.tail_rows > 0) {
            const int tail_blks = (sp.tail_rows + kHeadBlockRows - 1) / kHeadBlockRows;
            void* blk_tail = static_cast<int32_t*>(d_head_blk_) + sp.tail_blk_offset;
            void* tgt_w  = target_.lm_head_i8_w_  ? target_.lm_head_i8_w_  : far_.q_pack;
            void* tgt_sc = target_.lm_head_i8_sc_ ? target_.lm_head_i8_sc_ : far_.d_row;
            int k_off = 0;
            for (int i = 0; i < n_slots; ++i) {
                const int ki = slots[i].k;
                const RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
                void* xi = static_cast<int8_t*>(d_lm_xi8_) + (size_t)k_off * (size_t)H;
                void* sx = f32_at(d_lm_sx_, (size_t)k_off);
                void* cp_w_s  = rk_s->d_head_w_  ? rk_s->d_head_w_  : tgt_w;
                void* cp_sc_s = rk_s->d_head_sc_ ? rk_s->d_head_sc_ : tgt_sc;
                l0_.launch(ki > kDraftSliceRows ? k_lmh_blk_m16_ : k_lmh_blk_m8_,
                           (uint32_t)((tail_blks + 7) / 8), 1, 1, 128, 1, 1,
                           xi, sx, tgt_w, tgt_sc,
                           cp_w_s, cp_sc_s, blk_tail, d_ring_logits_, ki, sp.tail_rows, H);
                for (int r = 0; r < ki; ++r) {
                    l0_.d2d(f32_at(d_logits_, (size_t)(k_off + r) * (size_t)head_v_ + (size_t)sp.shared_rows),
                            f32_at(d_ring_logits_, (size_t)r * (size_t)sp.tail_rows),
                            (size_t)sp.tail_rows * sizeof(float));
                }
                k_off += ki;
            }
        }
        return;
    }

    // Fallback when compact head uses W4, fused top-16, or a pack without block-indexed head kernels:
    // run each slot's own compact head into its slice of d_logits_ / d_topk_part_*.
    if (!d_.head_w4_) {
        l0_.launch(k_lmh_actq8_, (uint32_t)K_tot, 1, 1, 256, 1, 1, h_rows, d_lm_xi8_, d_lm_sx_, H);
    }
    int k_off = 0;
    for (int i = 0; i < n_slots; ++i) {
        const int ki = slots[i].k;
        const RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
        if (d_.head_w4_) {
            for_each_row_slice(ki, [&](int r0, int m) {
                l0_.launch(k_head_w4_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                           bf16_row(h_rows, k_off + r0), rk_s->d_head_w_, rk_s->d_head_sc_,
                           f32_at(d_topk_part_val_, (size_t)(k_off + r0) * part_row),
                           i32_at(d_topk_part_idx_, (size_t)(k_off + r0) * part_row), m, head_v_, H);
            });
        } else {
            for_each_row_slice(ki, [&](int r0, int m) {
                void* xi = static_cast<int8_t*>(d_lm_xi8_) + (size_t)(k_off + r0) * (size_t)H;
                void* sx = f32_at(d_lm_sx_, (size_t)(k_off + r0));
                if (d_.fused_head_) {
                    l0_.launch(k_head_i8_top16_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                               xi, sx, rk_s->d_head_w_, rk_s->d_head_sc_,
                               f32_at(d_topk_part_val_, (size_t)(k_off + r0) * part_row),
                               i32_at(d_topk_part_idx_, (size_t)(k_off + r0) * part_row), m, head_v_, H);
                } else {
                    l0_.launch(k_lmh_i8_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                               xi, sx, rk_s->d_head_w_, rk_s->d_head_sc_,
                               f32_at(d_logits_, (size_t)(k_off + r0) * (size_t)head_v_),
                               f32_at(d_lm_wg_val_, (size_t)(k_off + r0) * (size_t)lm_wg_),
                               i32_at(d_lm_wg_idx_, (size_t)(k_off + r0) * (size_t)lm_wg_), m, head_v_, H);
                }
            });
        }
        k_off += ki;
    }
}

void Qwen4DFlash2Drafter::RankCtx::enqueue_propose_batch(const Q4DFlash2BatchSlot* slots, int n_slots,
                                                        const int* splits_per_slot, int M_tot, int K_tot) {
    const Q4DFlash2Config& cfg = d_.cfg_;
    const int H = cfg.hidden_size;
    const int I = d_.tp_plan_.intermediate_local;
    const int Hq = d_.tp_plan_.num_heads_local;
    const int Hkv = d_.tp_plan_.num_kv_heads_local;
    const int q_dim = Hq * 128;
    const int kv_dim = Hkv * 128;
    const int qkv_n = (Hq + 2 * Hkv) * 128;
    const int conv_n = 4 * (H / cfg.conv_group_size);
    const int pre_side = 0, post_side = 1;

    std::array<int, kQ4DraftMaxRows> row_base{};
    std::array<int, kQ4DraftMaxRows> k_off{};
    uint32_t anchor_mask = 0u;
    int r_cur = 0, k_cur = 0;
    for (int i = 0; i < n_slots; ++i) {
        row_base[(size_t)i] = r_cur;
        k_off[(size_t)i] = k_cur;
        anchor_mask |= (1u << r_cur);
        r_cur += 1 + slots[i].k;
        k_cur += slots[i].k;
    }
    bool same_splits = true;
    for (int i = 1; i < n_slots; ++i) {
        if (splits_per_slot[i] != splits_per_slot[0]) { same_splits = false; break; }
    }

    auto bf16_off = [](void* base, size_t elems) -> void* {
        return static_cast<void*>(static_cast<uint16_t*>(base) + elems);
    };
    auto i8_off = [](void* base, size_t elems) -> void* {
        return static_cast<void*>(static_cast<int8_t*>(base) + elems);
    };
    auto f32_off = [](void* base, size_t elems) -> void* {
        return static_cast<void*>(static_cast<float*>(base) + elems);
    };
    auto i32_off = [](void* base, size_t elems) -> void* {
        return static_cast<void*>(static_cast<int*>(base) + elems);
    };

    // Always order behind earlier replay-queue work (deferred commit/ingest).
    l0_.barrier();
    // Pinned sources: H2D packed embeddings into leader's d_h_ and each slot's anchor into its d_anchor_.
    l0_.h2d(d_h_, d_.h_batch_emb_, (size_t)M_tot * (size_t)H * 2);
    if (d_batch_row_pos_ != nullptr && h_batch_row_pos_ != nullptr) {
        l0_.h2d(d_batch_row_pos_, h_batch_row_pos_, (size_t)M_tot * sizeof(int));
    }
    for (int i = 0; i < n_slots; ++i) {
        const RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
        l0_.h2d(rk_s->d_anchor_, slots[i].drafter->h_anchor_, 2 * sizeof(int));
        if (d_.is_xedraft_) {
            l0_.h2d(rk_s->d_open_mask_, slots[i].drafter->h_open_mask_, sizeof(uint32_t));
        }
    }

    if (d_.use_fast_proj_ || d_.use_w4_) {
        const bool inject = !cfg.dspine_gate_tensor.empty() || d_.is_xedraft_v2();
        void* const hbuf[2] = {d_h_, d_h_alt_};
        auto pre_conv_slots = [&](void* base_k) {
            if (d_.use_w4_ && k_gconv_masked_ != nullptr) {
                l0_.launch(k_gconv_masked_, (uint32_t)((H + 255) / 256), (uint32_t)M_tot, 1, 256, 1, 1,
                           d_norm_, d_conv_coeff_, base_k, d_conv_out_,
                           M_tot, H, cfg.conv_group_size, pre_side, anchor_mask);
                return;
            }
            for (int i = 0; i < n_slots; ++i) {
                const int r0 = row_base[(size_t)i];
                const int B_s = 1 + slots[i].k;
                if (d_.use_w4_) {
                    l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B_s, 1, 256, 1, 1,
                               bf16_off(d_norm_, (size_t)r0 * H), bf16_off(d_conv_coeff_, (size_t)r0 * conv_n),
                               base_k, bf16_off(d_conv_out_, (size_t)r0 * H), B_s, H, cfg.conv_group_size, pre_side);
                } else {
                    l0_.launch(k_gconv_pre_actq8_, (uint32_t)B_s, 1, 1, 256, 1, 1,
                               bf16_off(d_norm_, (size_t)r0 * H), bf16_off(d_conv_coeff_, (size_t)r0 * conv_n),
                               base_k, i8_off(d_xi8_, (size_t)r0 * H), f32_off(d_xsx_, (size_t)r0),
                               H, cfg.conv_group_size);
                }
            }
        };

        l0_.launch(k_rmsnorm_, (uint32_t)M_tot, 1, 1, 256, 1, 1,
                   d_h_, layers_[0].input_layernorm, d_norm_, H, cfg.rms_norm_eps);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers_[l];
            launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, M_tot, conv_n, H);
            pre_conv_slots(lw.attn_base_kernel);
            if (d_.use_w4_) launch_w4(d_conv_out_, lw.qkv_w4, d_qkv_, M_tot, qkv_n, H);
            else launch_i8_dpas(lw.qkv_i8, d_qkv_, M_tot, qkv_n, H);

            // Batched QKV RoPE across all M_tot rows when available (1 launch vs C launches).
            const bool batched_rope = (k_qkv_rope_pos_ != nullptr && d_batch_row_pos_ != nullptr);
            if (batched_rope) {
                l0_.launch(k_qkv_rope_pos_, (uint32_t)(Hq + Hkv), (uint32_t)M_tot, 1, 64, 1, 1,
                           d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_,
                           d_q_, d_kb_, d_vb_, d_batch_row_pos_, Hq, Hkv, cfg.rms_norm_eps);
            }
            const bool batched_merge = same_splits && (Hq > 16 || d_.use_w4_);
            // Per-slot block attention against each slot's own KV ring.
            for (int i = 0; i < n_slots; ++i) {
                const int r0 = row_base[(size_t)i];
                const int k_s = slots[i].k;
                const int B_s = 1 + k_s;
                const int splits_s = splits_per_slot[i];
                const RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
                const auto& lw_s = rk_s->layers_[l];

                if (!batched_rope) {
                    l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B_s, 1, 64, 1, 1,
                               bf16_off(d_qkv_, (size_t)r0 * qkv_n), lw.q_norm, lw.k_norm, d_inv_freq_,
                               bf16_off(d_q_, (size_t)r0 * q_dim), bf16_off(d_kb_, (size_t)r0 * kv_dim),
                               bf16_off(d_vb_, (size_t)r0 * kv_dim), rk_s->d_anchor_, Hq, Hkv, cfg.rms_norm_eps);
                }
                if (d_.chain_enabled_ && lw_s.blk_k_save && lw_s.blk_v_save) {
                    const size_t save_bytes = (size_t)k_s * (size_t)kv_dim * 2;
                    l0_.d2d(lw_s.blk_k_save, bf16_off(d_kb_, (size_t)r0 * kv_dim), save_bytes);
                    l0_.d2d(lw_s.blk_v_save, bf16_off(d_vb_, (size_t)r0 * kv_dim), save_bytes);
                }
                enqueue_block_attn_at(lw_s, rk_s->d_anchor_, rk_s->d_open_mask_, r0, B_s, splits_s,
                                      batched_merge ? splits_per_slot[0] : kMaxSplits);
                if (!batched_merge) {
                    void* po_s = f32_off(d_attn_part_o_,  (size_t)r0 * (size_t)Hq * (size_t)kMaxSplits * 128);
                    void* ml_s = f32_off(d_attn_part_ml_, (size_t)r0 * (size_t)Hq * (size_t)kMaxSplits * 2);
                    if (Hq <= 16 && !d_.use_w4_) {
                        l0_.launch(k_attn_merge_actq8_, (uint32_t)B_s, 1, 1, (uint32_t)(16 * Hq), 1, 1,
                                   po_s, ml_s, i8_off(d_xi8_, (size_t)r0 * q_dim), f32_off(d_xsx_, (size_t)r0),
                                   Hq, splits_s);
                    } else {
                        l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B_s, 1, 16, 1, 1,
                                   po_s, ml_s, bf16_off(d_attn_out_, (size_t)r0 * q_dim), Hq, splits_s);
                    }
                }
            }
            if (batched_merge) {
                l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)M_tot, 1, 16, 1, 1,
                           d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits_per_slot[0]);
            }
            if (Hq <= 16 && !d_.use_w4_) {
                launch_i8_dpas(lw.o_i8, d_o_out_, M_tot, H, q_dim);
            } else if (d_.use_w4_) {
                launch_w4(d_attn_out_, lw.o_w4, d_o_out_, M_tot, H, q_dim);
            } else {
                launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, M_tot, H, q_dim);
            }

            // Post-attention causal conv + residual add + RMSNorm (anchor_mask prevents cross-slot conv/inj bleed).
            const DspineLayerBufs hb = dspine_layer_bufs(l);
            if (inject && k_post_inj_masked_ != nullptr) {
                l0_.launch(k_post_inj_masked_, (uint32_t)M_tot, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.attn_base_kernel, hbuf[hb.layer_in],
                           hbuf[hb.layer_out], hbuf[hb.layer_in], lw.inj_gate,
                           lw.post_attention_layernorm, d_norm_,
                           H, cfg.conv_group_size, cfg.rms_norm_eps, 0, anchor_mask);
            } else {
                for (int i = 0; i < n_slots; ++i) {
                    const int r0 = row_base[(size_t)i];
                    const int B_s = 1 + slots[i].k;
                    if (inject) {
                        l0_.launch(k_post_inj_, (uint32_t)B_s, 1, 1, 256, 1, 1,
                                   bf16_off(d_o_out_, (size_t)r0 * H), bf16_off(d_conv_coeff_, (size_t)r0 * conv_n),
                                   lw.attn_base_kernel, bf16_off(hbuf[hb.layer_in], (size_t)r0 * H),
                                   bf16_off(hbuf[hb.layer_out], (size_t)r0 * H),
                                   bf16_off(hbuf[hb.layer_in], (size_t)r0 * H), lw.inj_gate,
                                   lw.post_attention_layernorm, bf16_off(d_norm_, (size_t)r0 * H),
                                   H, cfg.conv_group_size, cfg.rms_norm_eps, 0);
                    } else {
                        l0_.launch(k_gconv_post_add_rms_, (uint32_t)B_s, 1, 1, 256, 1, 1,
                                   bf16_off(d_o_out_, (size_t)r0 * H), bf16_off(d_conv_coeff_, (size_t)r0 * conv_n),
                                   lw.attn_base_kernel, bf16_off(d_h_, (size_t)r0 * H),
                                   lw.post_attention_layernorm, bf16_off(d_norm_, (size_t)r0 * H),
                                   H, cfg.conv_group_size, cfg.rms_norm_eps);
                    }
                }
            }

            launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, M_tot, conv_n, H);
            pre_conv_slots(lw.mlp_base_kernel);
            if (d_.use_w4_) {
                launch_w4_swiglu(d_conv_out_, lw.gate_up_w4, d_mlp_act_, M_tot, I, H);
                launch_w4(d_mlp_act_, lw.down_w4, d_o_out_, M_tot, H, I);
            } else {
                launch_i8_dpas(lw.gate_up_i8, d_mlp_gu_, M_tot, 2 * I, H);
                l0_.launch(k_silu_mul_actq8_, (uint32_t)M_tot, 1, 1, 256, 1, 1, d_mlp_gu_, d_xi8_, d_xsx_, I);
                launch_i8_dpas(lw.down_i8, d_o_out_, M_tot, H, I);
            }

            void* next_norm_w = (l + 1 < cfg.num_layers) ? layers_[l + 1].input_layernorm : final_norm_w_;
            if (inject && k_post_inj_masked_ != nullptr) {
                l0_.launch(k_post_inj_masked_, (uint32_t)M_tot, 1, 1, 256, 1, 1,
                           d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, hbuf[hb.layer_out],
                           hbuf[hb.layer_out], hbuf[hb.layer_in], lw.inj_gate,
                           next_norm_w, d_norm_,
                           H, cfg.conv_group_size, cfg.rms_norm_eps, 1, anchor_mask);
            } else {
                for (int i = 0; i < n_slots; ++i) {
                    const int r0 = row_base[(size_t)i];
                    const int B_s = 1 + slots[i].k;
                    if (inject) {
                        l0_.launch(k_post_inj_, (uint32_t)B_s, 1, 1, 256, 1, 1,
                                   bf16_off(d_o_out_, (size_t)r0 * H), bf16_off(d_conv_coeff_, (size_t)r0 * conv_n),
                                   lw.mlp_base_kernel, bf16_off(hbuf[hb.layer_out], (size_t)r0 * H),
                                   bf16_off(hbuf[hb.layer_out], (size_t)r0 * H),
                                   bf16_off(hbuf[hb.layer_in], (size_t)r0 * H), lw.inj_gate,
                                   next_norm_w, bf16_off(d_norm_, (size_t)r0 * H),
                                   H, cfg.conv_group_size, cfg.rms_norm_eps, 1);
                    } else {
                        l0_.launch(k_gconv_post_add_rms_, (uint32_t)B_s, 1, 1, 256, 1, 1,
                                   bf16_off(d_o_out_, (size_t)r0 * H), bf16_off(d_conv_coeff_, (size_t)r0 * conv_n),
                                   lw.mlp_base_kernel, bf16_off(d_h_, (size_t)r0 * H),
                                   next_norm_w, bf16_off(d_norm_, (size_t)r0 * H),
                                   H, cfg.conv_group_size, cfg.rms_norm_eps);
                    }
                }
            }
        }
    } else {
        auto gconv_slots = [&](void* x_buf, void* base_k, void* out_buf, int side) {
            for (int i = 0; i < n_slots; ++i) {
                const int r0 = row_base[(size_t)i];
                const int B_s = 1 + slots[i].k;
                l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B_s, 1, 256, 1, 1,
                           bf16_off(x_buf, (size_t)r0 * H), bf16_off(d_conv_coeff_, (size_t)r0 * conv_n),
                           base_k, bf16_off(out_buf, (size_t)r0 * H), B_s, H, cfg.conv_group_size, side);
            }
        };
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers_[l];
            if (l == 0) {
                l0_.launch(k_rmsnorm_, (uint32_t)M_tot, 1, 1, 256, 1, 1,
                           d_h_, lw.input_layernorm, d_norm_, H, cfg.rms_norm_eps);
            } else {
                l0_.launch(k_add_rmsnorm_, (uint32_t)M_tot, 1, 1, 256, 1, 1,
                           d_h_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg.rms_norm_eps);
            }
            launch_small(d_norm_, lw.attn_conv_proj, d_conv_coeff_, M_tot, conv_n, H);
            gconv_slots(d_norm_, lw.attn_base_kernel, d_conv_out_, pre_side);
            launch_proj(d_conv_out_, lw.qkv_proj, lw.qkv_i8, d_qkv_, M_tot, qkv_n, H);
            for (int i = 0; i < n_slots; ++i) {
                const int r0 = row_base[(size_t)i];
                const int k_s = slots[i].k;
                const int B_s = 1 + k_s;
                const int splits_s = splits_per_slot[i];
                const RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
                const auto& lw_s = rk_s->layers_[l];
                l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B_s, 1, 64, 1, 1,
                           bf16_off(d_qkv_, (size_t)r0 * qkv_n), lw.q_norm, lw.k_norm, d_inv_freq_,
                           bf16_off(d_q_, (size_t)r0 * q_dim), bf16_off(d_kb_, (size_t)r0 * kv_dim),
                           bf16_off(d_vb_, (size_t)r0 * kv_dim), rk_s->d_anchor_, Hq, Hkv, cfg.rms_norm_eps);
                if (d_.chain_enabled_ && lw_s.blk_k_save && lw_s.blk_v_save) {
                    const size_t save_bytes = (size_t)k_s * (size_t)kv_dim * 2;
                    l0_.d2d(lw_s.blk_k_save, bf16_off(d_kb_, (size_t)r0 * kv_dim), save_bytes);
                    l0_.d2d(lw_s.blk_v_save, bf16_off(d_vb_, (size_t)r0 * kv_dim), save_bytes);
                }
                enqueue_block_attn_at(lw_s, rk_s->d_anchor_, rk_s->d_open_mask_, r0, B_s, splits_s);
                l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B_s, 1, 16, 1, 1,
                           f32_off(d_attn_part_o_,  (size_t)r0 * (size_t)Hq * (size_t)kMaxSplits * 128),
                           f32_off(d_attn_part_ml_, (size_t)r0 * (size_t)Hq * (size_t)kMaxSplits * 2),
                           bf16_off(d_attn_out_, (size_t)r0 * q_dim), Hq, splits_s);
            }
            launch_proj(d_attn_out_, lw.o_proj, lw.o_i8, d_o_out_, M_tot, H, q_dim);
            gconv_slots(d_o_out_, lw.attn_base_kernel, d_conv_out_, post_side);
            l0_.launch(k_add_rmsnorm_, (uint32_t)M_tot, 1, 1, 256, 1, 1,
                       d_h_, d_conv_out_, lw.post_attention_layernorm, d_norm_, H, cfg.rms_norm_eps);

            launch_small(d_norm_, lw.mlp_conv_proj, d_conv_coeff_, M_tot, conv_n, H);
            gconv_slots(d_norm_, lw.mlp_base_kernel, d_conv_out_, pre_side);
            launch_proj(d_conv_out_, lw.gate_up, lw.gate_up_i8, d_mlp_gu_, M_tot, 2 * I, H);
            l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)M_tot, 1, 256, 1, 1,
                       d_mlp_gu_, d_mlp_act_, I);
            launch_proj(d_mlp_act_, lw.down, lw.down_i8, d_o_out_, M_tot, H, I);
            gconv_slots(d_o_out_, lw.mlp_base_kernel, d_mlp_out_, post_side);
        }
        l0_.launch(k_add_rmsnorm_, (uint32_t)M_tot, 1, 1, 256, 1, 1,
                   d_h_, d_mlp_out_, final_norm_w_, d_norm_, H, cfg.rms_norm_eps);
    }

    // Compact every slot's K_s mask rows (skipping anchor row r0) into contiguous d_o_out_ [K_tot, H].
    for (int i = 0; i < n_slots; ++i) {
        const int r0 = row_base[(size_t)i];
        const int ki = slots[i].k;
        l0_.d2d(bf16_off(d_o_out_, (size_t)k_off[(size_t)i] * H),
                bf16_off(d_norm_, (size_t)(r0 + 1) * H), (size_t)ki * (size_t)H * 2);
    }
    void* h_mask = d_o_out_;

    const int top_k = cfg.selector_top_k;
    if (head_v_ > 0) {
        enqueue_draft_logits_batch(h_mask, slots, n_slots, K_tot);
        if (d_.use_topk16_) {
            if (!d_.fused_head_) {
                l0_.launch(k_topk16_s1_, (uint32_t)((topk16_chunks_ + 3) / 4), (uint32_t)K_tot, 1, 64, 1, 1,
                           d_logits_, d_topk_part_val_, d_topk_part_idx_, head_v_, topk16_chunks_);
            }
            l0_.launch(k_topk16_s2_, 1, (uint32_t)K_tot, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk16_chunks_, top_k);
        } else {
            enqueue_topk64(K_tot, top_k);
        }
        // Remap compact head row indices to token IDs using each slot's own d_head_ids_.
        if (d_.head_ == Head::CompactInt8 || d_.head_ == Head::CompactBf16) {
            for (int i = 0; i < n_slots; ++i) {
                const int ki = slots[i].k;
                const RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
                l0_.launch(k_remap_ids_, (uint32_t)((ki * top_k + 255) / 256), 1, 1, 256, 1, 1,
                           i32_off(d_cand_idx_, (size_t)k_off[(size_t)i] * (size_t)top_k),
                           rk_s->d_head_ids_, ki * top_k);
            }
        }
    }

    // Batched CandidateSelector hidden projection once for all K_tot rows, then per-slot edge scoring & D2H
    // directly into each slot's own buffers so per-slot propose_finish() runs unchanged.
    if (d_.is_xedraft_) {
        const bool want_sel = (rank_ == 0 && (d_.h_sel_pred_cb_ || d_.ar32_w_) && sel_hidden_proj_ && d_sel_hproj_);
        const int sel_proj_dim = d_.xe_sel_proj_dim();
        if (want_sel) launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K_tot, sel_proj_dim, H);
        for (int i = 0; i < n_slots; ++i) {
            const int ki = slots[i].k;
            const int ko = k_off[(size_t)i];
            const RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
            void* cidx_s = i32_off(d_cand_idx_, (size_t)ko * (size_t)top_k);
            void* cval_s = f32_off(d_cand_val_, (size_t)ko * (size_t)top_k);
            l0_.d2h(rk_s->h_cand_val_, cval_s, (size_t)ki * (size_t)top_k * sizeof(float));
            l0_.d2h(rk_s->h_cand_idx_, cidx_s, (size_t)ki * (size_t)top_k * sizeof(int));
            if (want_sel && rk_s->h_sel_hproj_) {
                void* hproj_s = bf16_off(d_sel_hproj_, (size_t)ko * (size_t)sel_proj_dim);
                l0_.d2h(rk_s->h_sel_hproj_, hproj_s, (size_t)ki * (size_t)sel_proj_dim * sizeof(uint16_t));
            }
        }
        return;
    }
    launch_small(h_mask, sel_hidden_proj_, d_sel_hproj_, K_tot, cfg.selector_rank, H);
    for (int i = 0; i < n_slots; ++i) {
        const int ki = slots[i].k;
        const int ko = k_off[(size_t)i];
        const RankCtx* rk_s = slots[i].drafter->ranks_[0].get();
        void* hproj_s = bf16_off(d_sel_hproj_, (size_t)ko * (size_t)cfg.selector_rank);
        void* cidx_s  = i32_off(d_cand_idx_,   (size_t)ko * (size_t)top_k);
        void* cval_s  = f32_off(d_cand_val_,   (size_t)ko * (size_t)top_k);
        if (d_.host_sel_) {
            l0_.d2h(rk_s->h_cand_val_,  cval_s,  (size_t)ki * (size_t)top_k * sizeof(float));
            l0_.d2h(rk_s->h_cand_idx_,  cidx_s,  (size_t)ki * (size_t)top_k * sizeof(int));
            l0_.d2h(rk_s->h_sel_hproj_, hproj_s, (size_t)ki * (size_t)cfg.selector_rank * sizeof(uint16_t));
        } else {
            void* edge_s = f32_off(d_edge_scores_, (size_t)ko * (size_t)top_k * (size_t)top_k);
            l0_.launch(k_score_edges_, (uint32_t)ki, (uint32_t)top_k, 1, 16, 1, 1,
                       sel_pred_cb_, sel_succ_cb_, hproj_s, cidx_s, cval_s, edge_s, rk_s->d_anchor_, top_k);
            l0_.d2h(rk_s->h_cand_idx_,    cidx_s, (size_t)ki * (size_t)top_k * sizeof(int));
            l0_.d2h(rk_s->h_edge_scores_, edge_s, (size_t)ki * (size_t)top_k * (size_t)top_k * sizeof(float));
        }
    }
}

bool Qwen4DFlash2Drafter::can_batch_propose(const Q4DFlash2BatchSlot* slots, int n_slots) const {
    if (is_xedraft_ && (!is_xedraft_v2() || !(use_fast_proj_ || use_w4_) || xe_passes_ != 1)) return false;
    if (!batch_propose_ || tp_size() != 1 || h_batch_emb_ == nullptr) return false;
    if (slots == nullptr || n_slots < 2 || n_slots > 8) return false;
    int m_tot = 0;
    for (int i = 0; i < n_slots; ++i) {
        const Qwen4DFlash2Drafter* s = slots[i].drafter;
        if (s == nullptr || &s->target_ != &target_ || s->tp_size() != 1) return false;
        if (s->is_xedraft_ != is_xedraft_ || s->xe_passes_ != xe_passes_) return false;
        for (int j = 0; j < i; ++j) {
            if (slots[j].drafter == s) return false;
        }
        if (s->head_ != head_ || s->head_v_ != head_v_ || s->static_n_ != static_n_ || s->ring_n_ != ring_n_) return false;
        if (s->use_i8_ != use_i8_ || s->use_w4_ != use_w4_ || s->use_fast_proj_ != use_fast_proj_ ||
            s->host_sel_ != host_sel_ || s->head_w4_ != head_w4_ || s->fused_head_ != fused_head_ ||
            s->head_inplace_ != head_inplace_ || s->kv_i8_ != kv_i8_ || s->b16_ != b16_ ||
            s->chain_enabled_ != chain_enabled_) {
            return false;
        }
        if (slots[i].k < 1 || slots[i].k > s->max_draft()) return false;
        m_tot += 1 + slots[i].k;
    }
    return q4_dflash_batch_chunk_eligible(n_slots, m_tot, tp_size(), scratch_rows_, batch_propose_);
}

bool Qwen4DFlash2Drafter::propose_batch_slots(const Q4DFlash2BatchSlot* slots, int n_slots) {
    if (!can_batch_propose(slots, n_slots)) {
        df_fail("propose_batch_slots called with ineligible batch");
    }
    const int H = cfg_.hidden_size;
    const uint16_t* emb_tbl = target_.h_embed_tokens_.data();
    const uint16_t* mask_row = emb_tbl + (size_t)cfg_.mask_token_id * (size_t)H;

    int M_tot = 0, K_tot = 0;
    std::array<int, 8> splits_per_slot{};
    RankCtx& rk = *ranks_[0];
    RankCtx::BatchProposeGraphKey gkey{};
    gkey.n_slots = static_cast<uint8_t>(n_slots);

    for (int i = 0; i < n_slots; ++i) {
        const auto& sl = slots[i];
        Qwen4DFlash2Drafter* df = sl.drafter;
        if (sl.anchor_tok < 0 || sl.anchor_tok >= cfg_.vocab_size) df_fail("propose_batch_slots anchor token out of vocab range");
        if (sl.anchor_pos < 0) df_fail("propose_batch_slots negative anchor position");
        if (sl.k < 1 || sl.k > df->max_draft()) df_fail("propose_batch_slots K out of range");

        df->h_anchor_[0] = sl.anchor_pos;
        df->h_anchor_[1] = sl.anchor_tok;
        if (rk.h_batch_row_pos_ != nullptr) {
            for (int d = 0; d <= sl.k; ++d) rk.h_batch_row_pos_[M_tot + d] = sl.anchor_pos + d;
        }
        df->observe_tokens(&sl.anchor_tok, 1);
        const int max_keys = std::min(sl.anchor_pos, is_xedraft_ ? cfg_.sliding_window : (cfg_.sliding_window - 1)) + 1 + sl.k;
        const int sp = std::clamp((max_keys + 127) / 128, 1, kMaxSplits);
        if (is_xedraft_v2()) {
            std::vector<int32_t> hints;
            int match_len = 0;
            if (df->xe_hints_ && !df->xe_host_copy_bonus_) {
                const int32_t pending[1] = {sl.anchor_tok};
                df->xe_hist_.collect_hints_with_suffix(pending, sl.k, /*known_count=*/1, kXeDraftMaxHints,
                                                       hints, match_len, df->xe_min_hint_match_);
            }
            const XeDraftSlots xsl = build_xedraft_slots(df->xedraft_cfg_, cfg_.vocab_size, sl.anchor_tok,
                                                         {}, hints, match_len);
            const uint16_t* mask_pos = df->xe_mask_pos_embed_.empty() ? nullptr : df->xe_mask_pos_embed_.data();
            const uint32_t om = xedraft_fill_slot_embeddings(xsl, 1 + sl.k, emb_tbl,
                                                             df->xe_hint_gate_.data(), df->xe_hint_len_embed_.data(),
                                                             df->xe_mask_embed_.data(), H, cfg_.vocab_size,
                                                             df->xedraft_cfg_.hint_max_len,
                                                             h_batch_emb_ + (size_t)M_tot * (size_t)H,
                                                             df->xe_slot_pos_embed_.data(), mask_pos);
            *df->h_open_mask_ = df->xe_bidir_attn_ ? ((1u << (1 + sl.k)) - 1u) : om;
            df->xe_last_anchor_tok_ = sl.anchor_tok;
            df->xe_last_anchor_pos_ = sl.anchor_pos;
            df->xe_last_K_ = sl.k;
            df->xe_last_splits_ = sp;
        } else {
            std::memcpy(h_batch_emb_ + (size_t)M_tot * (size_t)H, emb_tbl + (size_t)sl.anchor_tok * (size_t)H, (size_t)H * 2);
            for (int d = 0; d < sl.k; ++d) {
                const int rtok = (sl.row_tokens != nullptr && sl.row_tokens[d] >= 0) ? sl.row_tokens[d] : -1;
                if (rtok >= cfg_.vocab_size) df_fail("propose_batch_slots row token out of vocab range");
                const uint16_t* src = (rtok >= 0) ? (emb_tbl + (size_t)rtok * (size_t)H) : mask_row;
                std::memcpy(h_batch_emb_ + (size_t)(M_tot + 1 + d) * (size_t)H, src, (size_t)H * 2);
            }
        }
        df->verify_cost_->note_submit();

        splits_per_slot[(size_t)i] = sp;
        gkey.drafters[(size_t)i] = reinterpret_cast<uintptr_t>(df);
        gkey.ks[(size_t)i] = static_cast<uint8_t>(sl.k);
        gkey.splits[(size_t)i] = static_cast<uint8_t>(sp);

        M_tot += 1 + sl.k;
        K_tot += sl.k;
    }

    if (use_graph_ && !l0_.ts_enabled_) {
        auto it = rk.batch_propose_graphs_.find(gkey);
        if (it == rk.batch_propose_graphs_.end()) {
            if (rk.batch_propose_graphs_.size() >= RankCtx::kBatchProposeGraphCacheSize) {
                auto oldest = std::min_element(rk.batch_propose_graphs_.begin(), rk.batch_propose_graphs_.end(),
                                               [](const auto& a, const auto& b) {
                                                   return a.second.last_use < b.second.last_use;
                                               });
                rk.l0_.sync_queue();
                rk.l0_.destroy_recorded(oldest->second.commands);
                rk.batch_propose_graphs_.erase(oldest);
            }
            ze_command_list_handle_t cl = rk.l0_.begin_record();
            try {
                rk.enqueue_propose_batch(slots, n_slots, splits_per_slot.data(), M_tot, K_tot);
                rk.l0_.end_record(cl);
            } catch (...) {
                rk.l0_.abort_record();
                try { rk.l0_.destroy_recorded(cl); } catch (...) {}
                throw;
            }
            it = rk.batch_propose_graphs_.emplace(gkey, RankCtx::BatchProposeCachedGraph{cl, 0}).first;
        }
        if (rk.target_.imm_dirty_) { rk.l0_.sync(); rk.target_.imm_dirty_ = false; }
        it->second.last_use = ++rk.batch_propose_tick_;
        rk.l0_.submit_recorded(it->second.commands);
        if (is_xedraft_ && ar32_w_) {
            for (int i = 0; i < n_slots; ++i) {
                slots[i].drafter->prewarm_ar32(slots[i].k, i == 0);
            }
        }
        return true;
    }

    rk.l0_.drain_deferred();
    const auto t0 = std::chrono::steady_clock::now();
    l0_.ts_begin();
    rk.enqueue_propose_batch(slots, n_slots, splits_per_slot.data(), M_tot, K_tot);
    l0_.sync();
    target_.imm_dirty_ = false;
    ts_report(l0_, "propose_batch M", M_tot, t0);
    return false;
}

bool Qwen4DFlash2Drafter::run_propose_gpu(int K, int splits) {
    // With two drafter GPUs every list is recorded on both before either is submitted: a GPU never spins in the
    // all-reduce while the host still records its peer.
    if (use_graph_ && !l0_.ts_enabled_) {
        for (auto& rk : ranks_) {
            ze_command_list_handle_t& g = rk->graph_propose_[K][splits];
            if (g == nullptr) {
                g = rk->l0_.begin_record();
                rk->enqueue_propose(K, splits);
                rk->l0_.end_record(g);
            }
            // ingest_context leaves work on the immediate list; the replay queue does not order behind it.
            if (rk->target_.imm_dirty_) { rk->l0_.sync(); rk->target_.imm_dirty_ = false; }
        }
        for (auto& rk : ranks_) rk->l0_.submit_recorded(rk->graph_propose_[K][splits]);
        return true;
    }
    for (auto& rk : ranks_) rk->l0_.drain_deferred();
    const auto t0 = std::chrono::steady_clock::now();
    l0_.ts_begin();
    if (tp_size() == 1) {
        ranks_[0]->enqueue_propose(K, splits);
        l0_.sync();
        target_.imm_dirty_ = false;
    } else {
        // Eager / profiled: the immediate lists cannot be used, so record throwaway lists.
        std::vector<ze_command_list_handle_t> cls;
        const auto destroy = [&] {
            for (size_t r = 0; r < cls.size(); ++r) ranks_[r]->l0_.destroy_recorded(cls[r]);
        };
        try {
            for (auto& rk : ranks_) {
                if (rk->target_.imm_dirty_) { rk->l0_.sync(); rk->target_.imm_dirty_ = false; }
                cls.push_back(rk->l0_.begin_record());
                rk->enqueue_propose(K, splits);
                rk->l0_.end_record(cls.back());
            }
            for (size_t r = 0; r < cls.size(); ++r) ranks_[r]->l0_.submit_recorded(cls[r]);
            sync_propose();
        } catch (...) {
            for (auto& rk : ranks_) rk->l0_.abort_record();
            destroy();
            throw;
        }
        destroy();
    }
    ts_report(l0_, "propose K", K, t0);
    return false;
}

void Qwen4DFlash2Drafter::prewarm_ar32(int K, bool prewarm_weights) noexcept {
    if (!ar32_w_) return;
    const int tok_m2 = xe_hash_hist_.recent(1);
    const int tok_m1 = xe_hash_hist_.recent(0);
    xedraft_ar32_warm_start(*ar32_w_, ar32_ws_, K, tok_m2, tok_m1);
    if (prewarm_weights) ar32_w_->prewarm_core_l2();
    ar32_warmed_ = true;
}

bool Qwen4DFlash2Drafter::propose_submit(int anchor_tok, int anchor_pos, int K) {
    if (K < 1 || K > max_draft()) df_fail("propose K out of range [1 .. max_draft]");
    if (anchor_tok < 0 || anchor_tok >= cfg_.vocab_size) df_fail("anchor token out of vocab range");
    if (anchor_pos < 0) df_fail("negative anchor position");
    const int H = cfg_.hidden_size;
    // The key split count follows the deepest block row and fixes the attention grid, so it keys the graph.
    const int max_keys = std::min(anchor_pos, is_xedraft_ ? cfg_.sliding_window : (cfg_.sliding_window - 1)) + 1 + K;
    const int splits = std::clamp((max_keys + 127) / 128, 1, kMaxSplits);

    h_anchor_[0] = anchor_pos;
    h_anchor_[1] = anchor_tok;
    if (is_xedraft_) {
        // Anchor enters the compact head context ring before drafting (matches stock DFlash-2), while xe_hist_ stays
        // strictly committed tokens [0 .. anchor_pos) and matches against [xe_hist_, anchor_tok] virtually.
        observe_tokens(&anchor_tok, 1);
        const bool xe_open_attn_hints = xe_hints_ && !xe_host_copy_bonus_;
        if (!xe_open_attn_hints && xe_passes_ == 1) {
            // Rows 1..B-1 of h_blk_emb_ were pre-populated once at init with bf16(mask_embed + slot_pos_embed[r]);
            // only row 0 (anchor token) changes per step.
            std::memcpy(h_blk_emb_, target_.h_embed_tokens_.data() + (size_t)anchor_tok * H, (size_t)H * 2);
            *h_open_mask_ = xe_bidir_attn_ ? ((1u << (1 + K)) - 1u) : 1u;
        } else {
            std::vector<int32_t> hints;
            int match_len = 0;
            if (xe_open_attn_hints) {
                const int32_t pending[1] = {anchor_tok};
                xe_hist_.collect_hints_with_suffix(pending, K, /*known_count=*/1, kXeDraftMaxHints, hints, match_len,
                                                   xe_min_hint_match_);
            }
            const XeDraftSlots slots = build_xedraft_slots(xedraft_cfg_, cfg_.vocab_size, anchor_tok, {}, hints, match_len);
            const uint16_t* slot_pos = is_xedraft_v2() ? xe_slot_pos_embed_.data() : nullptr;
            const uint16_t* mask_pos = xe_mask_pos_embed_.empty() ? nullptr : xe_mask_pos_embed_.data();
            const uint32_t om = xedraft_fill_slot_embeddings(slots, 1 + K, target_.h_embed_tokens_.data(),
                                                             xe_hint_gate_.data(), xe_hint_len_embed_.data(),
                                                             xe_mask_embed_.data(), H, cfg_.vocab_size,
                                                             xedraft_cfg_.hint_max_len, h_blk_emb_, slot_pos, mask_pos);
            *h_open_mask_ = xe_bidir_attn_ ? ((1u << (1 + K)) - 1u) : om;
        }
        xe_last_anchor_tok_ = anchor_tok;
        xe_last_anchor_pos_ = anchor_pos;
        xe_last_K_ = K;
        xe_last_splits_ = splits;
    } else {
        std::memcpy(h_blk_emb_, target_.h_embed_tokens_.data() + (size_t)anchor_tok * H, (size_t)H * 2);
        observe_tokens(&anchor_tok, 1); // compact head: the anchor joins the ring before drafting
    }
    verify_cost_->note_submit();
    const bool async = run_propose_gpu(K, splits);
    if (async && is_xedraft_ && ar32_w_) {
        // Overlap CPU warm-start + L2 weight prewarm with the ~2 ms GPU propose pass.
        prewarm_ar32(K, true);
    } else {
        ar32_warmed_ = false;
    }
    return async;
}

void Qwen4DFlash2Drafter::sync_propose() {
    for (auto& rk : ranks_) rk->l0_.sync_queue();
}

unsigned Qwen4DFlash2Drafter::recorded_verify_mask(int K, bool topk) const {
    if (!target_.use_graph_replay_ || l0_.ts_enabled_ || target_.mrope_step_active_ ||
        target_slot_ < 0 || target_slot_ >= 8) {
        return ~0u;
    }
    unsigned mask = 0;
    for (int k = 1; k <= K; ++k) {
        const int bucket = target_.depth_bucket(h_anchor_[0] + k); // the deepest verify row picks the list
        if (target_.graph_verify_[target_slot_][1 + k][bucket][topk ? 1 : 0]) mask |= 1u << k;
    }
    return mask;
}

void Qwen4DFlash2Drafter::note_propose_finish(int K, const SamplingParams& sp) {
    verify_cost_->note_finish(recorded_verify_mask(K, target_.tp_size_ > 1 || sp.uses_gpu_topk()));
}

void Qwen4DFlash2Drafter::propose_finish(int K, const SamplingParams& sp, Sampler& sampler,
                                         int* draft_out, int* q_ids_out, float* q_probs_out,
                                         float* conf_out, bool record_finish) {
    const int top_k = cfg_.selector_top_k;
    const RankCtx& root = *ranks_[0];

    if (is_xedraft_) {
        float local_probs[64];
        float cal_scores[64];
        float sel_scores[64];
        int local_ids[64];
        if (ar32_w_ && root.h_sel_hproj_) {
            // XeDraft-V1 (AR32) sequential causal micro-decoder + live per-step 16K O(1) hash suffix-copy matcher.
            const int proj_dim = 3 * ar32_w_->ar_dim;
            const int min_copy_len = std::max(3, xe_min_hint_match_);
            if (!ar32_warmed_) {
                const int tok_m2 = xe_hash_hist_.recent(1);
                const int tok_m1 = xe_hash_hist_.recent(0);
                xedraft_ar32_warm_start(*ar32_w_, ar32_ws_, K, tok_m2, tok_m1);
            }
            ar32_warmed_ = false;
            int32_t pending[17];
            pending[0] = xe_last_anchor_tok_;
            for (int step = 0; step < K; ++step) {
                const int* raw_ids = root.h_cand_idx_ + (size_t)step * (size_t)top_k;
                const float* raw_row = root.h_cand_val_ + (size_t)step * (size_t)top_k;
                std::memcpy(local_ids, raw_ids, (size_t)top_k * sizeof(int));
                int copy_len = 0;
                const int copy_tok = xe_hash_hist_.match_next(pending, 1 + step, min_copy_len, copy_len);
                const XeDraftAR32StepOut ar_out = xedraft_ar32_step(
                    *ar32_w_, ar32_ws_, step, pending[step],
                    root.h_sel_hproj_ + (size_t)step * (size_t)proj_dim,
                    local_ids, raw_row, top_k, copy_tok, copy_len, xe_copy_inject_min_len_, sel_scores);
                if (conf_out) {
                    const float scale_mean = 0.5f * (ar_out.alpha + ar_out.beta);
                    if (scale_mean > 1.01f) {
                        const float inv_s = 1.0f / scale_mean;
                        for (int c = 0; c < top_k; ++c) cal_scores[c] = sel_scores[c] * inv_s;
                        conf_out[step] = top_prob_t1(cal_scores, top_k);
                    } else {
                        conf_out[step] = top_prob_t1(sel_scores, top_k);
                    }
                }
                float* p_dst = q_probs_out ? (q_probs_out + (size_t)step * (size_t)top_k) : local_probs;
                int chosen = 0;
                if (xe_sample_filter_) {
                    SamplingParams qsp = sp;
                    if (xe_proposal_top_p_ < 1.0f) {
                        qsp.top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f)
                                        ? std::min(sp.top_p, xe_proposal_top_p_)
                                        : xe_proposal_top_p_;
                    }
                    chosen = sampler.sample_small_logits_filtered(sel_scores, top_k, qsp, p_dst);
                } else {
                    chosen = sampler.sample_small_logits(sel_scores, top_k, sp.temperature, p_dst);
                }
                draft_out[step] = local_ids[chosen];
                pending[1 + step] = draft_out[step];
                if (q_ids_out) std::memcpy(q_ids_out + (size_t)step * (size_t)top_k, local_ids, (size_t)top_k * sizeof(int));
            }
            if (record_finish) verify_cost_->note_finish(recorded_verify_mask(K, target_.tp_size_ > 1 || sp.uses_gpu_topk()));
            return;
        }
        const bool use_sel = xe_use_selector_ && h_sel_pred_cb_ && h_sel_succ_cb_ && root.h_sel_hproj_;
        const int sel_proj_dim = cfg_.selector_rank * xe_sel_n_prev_;
        const int k_depths = cfg_.block_size - 1;
        // Optional v3+ host-side suffix-copy hints (zero attention mask mutation; strictly causal transformer!).
        std::vector<int32_t> host_hints;
        int host_match_len = 0;
        if (xe_host_copy_bonus_) {
            const int32_t pending[1] = {xe_last_anchor_tok_};
            xe_hist_.collect_hints_with_suffix(pending, K, /*known_count=*/1, kXeDraftMaxHints, host_hints,
                                               host_match_len, xe_min_hint_match_);
        }
        auto prev_tok_at = [&](int step, int offset) -> int {
            // offset = 0 -> prev1 (immediately before step), offset = 1 -> prev2, offset = 2 -> prev3...
            const int d_idx = step - 1 - offset;
            if (d_idx >= 0) return draft_out[d_idx];
            if (d_idx == -1) return xe_last_anchor_tok_;
            const int h_back = -2 - d_idx; // 0 = last committed before anchor, 1 = one before that...
            const int hs = xe_hist_.size();
            if (h_back >= 0 && h_back < hs) return xe_hist_.at(hs - 1 - h_back);
            return -1;
        };
        auto sample_step = [&](int step) {
            const int* raw_ids = root.h_cand_idx_ + (size_t)step * top_k;
            const float* raw_row = root.h_cand_val_ + (size_t)step * top_k;
            std::memcpy(local_ids, raw_ids, (size_t)top_k * sizeof(int));
            const float* row = raw_row;
            const float alpha_u = (step < (int)xe_sel_unary_scale_.size()) ? xe_sel_unary_scale_[(size_t)step] : 1.0f;
            const float beta_e  = (step < (int)xe_sel_edge_scale_.size())  ? xe_sel_edge_scale_[(size_t)step]  : 1.0f;
            if (use_sel) {
                int prevs[4] = {-1, -1, -1, -1};
                for (int m = 0; m < xe_sel_n_prev_; ++m) prevs[m] = prev_tok_at(step, m);
                df_score_selector_multi_f32(h_sel_pred_cb_->data(), h_sel_succ_cb_->data(),
                                            root.h_sel_hproj_ + (size_t)step * (size_t)sel_proj_dim,
                                            prevs, xe_sel_n_prev_, local_ids, raw_row, alpha_u, beta_e,
                                            top_k, sel_scores);
                row = sel_scores;
            } else if (alpha_u != 1.0f || xe_host_copy_bonus_) {
                for (int c = 0; c < top_k; ++c) sel_scores[c] = alpha_u * raw_row[c];
                row = sel_scores;
            }
            if (xe_host_copy_bonus_ && host_match_len >= xe_min_hint_match_ && step < (int)host_hints.size() &&
                step < k_depths) {
                const int htok = host_hints[(size_t)step];
                const int bucket = std::min(host_match_len, xedraft_cfg_.hint_max_len - 1);
                const float bonus = xe_copy_bonus_[(size_t)bucket * (size_t)k_depths + (size_t)step];
                if (bonus != 0.0f && htok >= 0 && htok < cfg_.vocab_size) {
                    if (row != sel_scores) {
                        std::memcpy(sel_scores, row, (size_t)top_k * sizeof(float));
                        row = sel_scores;
                    }
                    int hit = -1;
                    int min_c = 0;
                    float mx = sel_scores[0], mn = sel_scores[0];
                    for (int c = 0; c < top_k; ++c) {
                        if (local_ids[c] == htok) hit = c;
                        if (sel_scores[c] > mx) mx = sel_scores[c];
                        if (sel_scores[c] < mn) { mn = sel_scores[c]; min_c = c; }
                    }
                    if (hit >= 0) {
                        sel_scores[hit] += bonus;
                    } else if (xe_copy_inject_min_len_ > 0 && host_match_len >= xe_copy_inject_min_len_) {
                        local_ids[min_c] = htok;
                        sel_scores[min_c] = mx - 1.0f + bonus;
                    }
                }
            }
            if (conf_out) {
                if (xe_use_conf_temp_) {
                    const float inv_t = 1.0f / xe_conf_temp_[(size_t)(1 + step)];
                    for (int c = 0; c < top_k; ++c) cal_scores[c] = row[c] * inv_t;
                    conf_out[step] = top_prob_t1(cal_scores, top_k);
                } else {
                    // Undo Leviathan proposal sharpening (alpha_u, beta_e > 1) when reporting conf_out to adaptive_k_,
                    // so adaptive-K stopping sees calibrated T=1.0 probabilities instead of over-confident 2.3x logits.
                    const float scale_mean = use_sel ? (0.5f * (alpha_u + beta_e)) : alpha_u;
                    if (scale_mean > 1.01f) {
                        const float inv_s = 1.0f / scale_mean;
                        for (int c = 0; c < top_k; ++c) cal_scores[c] = row[c] * inv_s;
                        conf_out[step] = top_prob_t1(cal_scores, top_k);
                    } else {
                        conf_out[step] = top_prob_t1(row, top_k);
                    }
                }
            }
            float* p_dst = q_probs_out ? (q_probs_out + (size_t)step * top_k) : local_probs;
            int chosen = 0;
            if (xe_sample_filter_) {
                SamplingParams qsp = sp;
                if (xe_proposal_top_p_ < 1.0f) {
                    qsp.top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f)
                                    ? std::min(sp.top_p, xe_proposal_top_p_)
                                    : xe_proposal_top_p_;
                }
                chosen = sampler.sample_small_logits_filtered(row, top_k, qsp, p_dst);
            } else {
                chosen = sampler.sample_small_logits(row, top_k, sp.temperature, p_dst);
            }
            draft_out[step] = local_ids[chosen];
            if (q_ids_out) std::memcpy(q_ids_out + (size_t)step * top_k, local_ids, (size_t)top_k * sizeof(int));
        };

        // Pass 1 always supplies slot 1 (d_1) and its exact q_1 distribution.
        sample_step(0);

        if (xe_passes_ == 2 && K >= 2) {
            // Optional 2-Pass Self-Refine: fix known_tok[1] = d_1 (leading known prefix!) and re-draft slots 2..K
            // conditioned on d_1. q_1(d_1) stays from Pass 1 and q_2..q_K come from Pass 2 so Leviathan rejection
            // remains 100% distribution-exact for both greedy and sampled decoding.
            const int32_t forced[1] = {draft_out[0]};
            std::vector<int32_t> hints;
            int match_len = 0;
            if (xe_hints_) {
                const int32_t pending2[2] = {xe_last_anchor_tok_, draft_out[0]};
                xe_hist_.collect_hints_with_suffix(pending2, K, /*known_count=*/2, kXeDraftMaxHints, hints, match_len,
                                                   xe_min_hint_match_);
            }
            const XeDraftSlots slots2 = build_xedraft_slots(xedraft_cfg_, cfg_.vocab_size, xe_last_anchor_tok_,
                                                            forced, hints, match_len);
            const uint16_t* slot_pos = is_xedraft_v2() ? xe_slot_pos_embed_.data() : nullptr;
            const uint32_t om2 = xedraft_fill_slot_embeddings(slots2, 1 + K, target_.h_embed_tokens_.data(),
                                                              xe_hint_gate_.data(), xe_hint_len_embed_.data(),
                                                              xe_mask_embed_.data(), cfg_.hidden_size, cfg_.vocab_size,
                                                              xedraft_cfg_.hint_max_len, h_blk_emb_, slot_pos);
            *h_open_mask_ = xe_bidir_attn_ ? ((1u << (1 + K)) - 1u) : om2;
            if (run_propose_gpu(K, xe_last_splits_)) sync_propose();
        }

        for (int step = 1; step < K; ++step) sample_step(step);
        if (record_finish) verify_cost_->note_finish(recorded_verify_mask(K, target_.tp_size_ > 1 || sp.uses_gpu_topk()));
        return;
    }

    // TP ranks always take the top-k list; one GPU takes it only for GPU top-k sampling.
    if (record_finish) verify_cost_->note_finish(recorded_verify_mask(K, target_.tp_size_ > 1 || sp.uses_gpu_topk()));
    // XE_DFLASH_TP=1: merge the GPUs' candidate shards here and score only the active predecessor row of each
    // step on the host (K x top_k edges instead of K x top_k^2, no second GPU round trip).
    const bool sharded = tp_size() > 1;
    float merged_val[kQ4DraftMaxRows * 64];
    int merged_id[kQ4DraftMaxRows * 64];
    if (sharded) {
        check_tp_errors();
        std::vector<Q4DFlash2CandShard> shards;
        for (const auto& rk : ranks_) {
            if (rk->head_v_ == 0) continue;
            const int offset = head_ == Head::CompactInt8 ? 0 : rk->head_id_offset_;
            shards.push_back({rk->h_cand_val_, rk->h_cand_idx_, offset});
        }
        df_merge_vocab_topk(shards, K, top_k, merged_val, merged_id);
    }
    const int* cand_ids = sharded ? merged_id : root.h_cand_idx_;
    const float* cand_vals = sharded ? merged_val : root.h_cand_val_;

    // Greedy (T=0) or sampled chain over the selector's edge scores; q = the distribution each draft was drawn from.
    int prev_idx = 0;
    float local_probs[64];
    float host_scores[64];
    for (int step = 0; step < K; ++step) {
        const int* ids = cand_ids + (size_t)step * top_k;
        const float* row = host_scores;
        if (host_sel_) {
            df_score_selector_row_f32(h_sel_pred_cb_->data(), h_sel_succ_cb_->data(), root.h_sel_hproj_ + (size_t)step * 256,
                                      step == 0 ? h_anchor_[1] : draft_out[step - 1], ids,
                                      cand_vals + (size_t)step * top_k, top_k, host_scores);
        } else {
            row = root.h_edge_scores_ + ((size_t)step * top_k + prev_idx) * top_k;
        }
        // Taken before this step's draw: an adaptive-K rule may use it to decide whether this draft is verified
        // (the drawn candidate's own q may not; see qwen4_adaptive_k.hpp).
        if (conf_out) conf_out[step] = top_prob_t1(row, top_k);
        float* p_dst = q_probs_out ? (q_probs_out + (size_t)step * top_k) : local_probs;
        const int chosen = sampler.sample_small_logits(row, top_k, sp.temperature, p_dst);
        draft_out[step] = ids[chosen];
        if (q_ids_out) std::memcpy(q_ids_out + (size_t)step * top_k, ids, (size_t)top_k * sizeof(int));
        prev_idx = chosen;
    }
}

void Qwen4DFlash2Drafter::stage_chain_kv(int blk1_pos, int blk1_k) {
    if (!chain_enabled_) df_fail("stage_chain_kv called without chain_enabled");
    if (blk1_pos < 0 || blk1_k < 1 || blk1_k > max_draft()) df_fail("stage_chain_kv args out of range");
    if (ring_cap_ < cfg_.sliding_window + blk1_k) df_fail("ring_cap too small for non-destructive 2-block chaining");
    const size_t row_bytes = (size_t)tp_plan_.kv_dim_local * 2;
    const int slot0 = blk1_pos % ring_cap_;
    const int n1 = std::min(blk1_k, ring_cap_ - slot0);
    const int n2 = blk1_k - n1;
    for (auto& rk : ranks_) {
        L0Runtime& l0 = rk->l0_;
        for (auto& lw : rk->layers_) {
            l0.d2d(static_cast<uint8_t*>(lw.k_cache) + (size_t)slot0 * row_bytes, lw.blk_k_save, (size_t)n1 * row_bytes);
            l0.d2d(static_cast<uint8_t*>(lw.v_cache) + (size_t)slot0 * row_bytes, lw.blk_v_save, (size_t)n1 * row_bytes);
            if (n2 > 0) {
                l0.d2d(lw.k_cache, static_cast<const uint8_t*>(lw.blk_k_save) + (size_t)n1 * row_bytes, (size_t)n2 * row_bytes);
                l0.d2d(lw.v_cache, static_cast<const uint8_t*>(lw.blk_v_save) + (size_t)n1 * row_bytes, (size_t)n2 * row_bytes);
            }
        }
    }
    for (auto& rk : ranks_) {
        rk->l0_.sync();
        rk->target_.imm_dirty_ = false;
    }
}

void Qwen4DFlash2Drafter::propose(int anchor_tok, int anchor_pos, int K, const SamplingParams& sp,
                                  Sampler& sampler, int* draft_out, int* q_ids_out, float* q_probs_out,
                                  float* conf_out) {
    if (propose_submit(anchor_tok, anchor_pos, K)) {
        sync_propose();
    }
    propose_finish(K, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
}

void Qwen4DFlash2Drafter::propose_chained(int blk1_pos, int blk1_k, int anchor_tok, int K2,
                                          const SamplingParams& sp, Sampler& sampler,
                                          int* draft_out, int* q_ids_out, float* q_probs_out,
                                          float* conf_out) {
    if (!chain_enabled_) df_fail("propose_chained requires chain_enabled");
    stage_chain_kv(blk1_pos, blk1_k);
    propose(anchor_tok, blk1_pos + blk1_k, K2, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
}

} // namespace xe2
