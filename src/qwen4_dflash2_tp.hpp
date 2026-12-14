// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure-CPU helpers for the tensor-parallel (XE_DFLASH_TP=1) Qwen4 DFlash-2 drafter.
// Shared verbatim by src/qwen4_dflash2.cpp and tests/test_qwen4_dflash2_tp_cpu.cpp (no Level-Zero dependency).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Q4DFlash2TpPlan {
    int tp_size = 1;
    int num_heads_local = 0;
    int num_kv_heads_local = 0;
    int q_dim_local = 0;
    int kv_dim_local = 0;
    int intermediate_local = 0;
};

// Validates and computes the per-rank geometry. Returns false with a reason when a dimension cannot be
// split across tp_size ranks while keeping the DPAS / XMX alignment of the projection kernels.
inline bool make_dflash2_tp_plan(int hidden_size, int intermediate_size, int num_heads,
                                 int num_kv_heads, int head_dim, int tp_size,
                                 Q4DFlash2TpPlan& out, std::string& err) {
    if (tp_size < 1) {
        err = "tp_size must be >= 1";
        return false;
    }
    if (head_dim != 128) {
        err = "DFlash-2 TP requires head_dim == 128";
        return false;
    }
    if (hidden_size <= 0 || (hidden_size % 128) != 0) {
        err = "hidden_size must be a positive multiple of 128";
        return false;
    }
    if (num_heads <= 0 || (num_heads % tp_size) != 0) {
        err = "num_attention_heads (" + std::to_string(num_heads) + ") is not divisible by tp_size (" +
              std::to_string(tp_size) + ")";
        return false;
    }
    if (num_kv_heads <= 0 || (num_kv_heads % tp_size) != 0) {
        err = "num_key_value_heads (" + std::to_string(num_kv_heads) + ") is not divisible by tp_size (" +
              std::to_string(tp_size) + ")";
        return false;
    }
    if (intermediate_size <= 0 || (intermediate_size % tp_size) != 0) {
        err = "intermediate_size (" + std::to_string(intermediate_size) + ") is not divisible by tp_size (" +
              std::to_string(tp_size) + ")";
        return false;
    }
    const int hq_l = num_heads / tp_size;
    const int hkv_l = num_kv_heads / tp_size;
    if ((hq_l % hkv_l) != 0 || (hq_l / hkv_l) > 16) {
        err = "local GQA geometry invalid (Hq_local=" + std::to_string(hq_l) +
              ", Hkv_local=" + std::to_string(hkv_l) + ")";
        return false;
    }
    const int i_l = intermediate_size / tp_size;
    if ((i_l % 128) != 0) {
        err = "local intermediate_size (" + std::to_string(i_l) + ") must be a multiple of 128";
        return false;
    }
    out.tp_size = tp_size;
    out.num_heads_local = hq_l;
    out.num_kv_heads_local = hkv_l;
    out.q_dim_local = hq_l * head_dim;
    out.kv_dim_local = hkv_l * head_dim;
    out.intermediate_local = i_l;
    err.clear();
    return true;
}

// A block of n BF16 rows of one row-major matrix.
struct Q4DFRows {
    const uint16_t* data = nullptr;
    int n = 0;
};

// Column-parallel weights (Q|K|V, gate|up): rank r owns rows [r * n_local, (r + 1) * n_local) of [N, K].
inline Q4DFRows df_rank_rows(const uint16_t* full, int K, int rank, int n_local) {
    return {full + (size_t)rank * (size_t)n_local * (size_t)K, n_local};
}

// Row-parallel weights (o_proj, down_proj): columns [col0, col0 + col_count) of every row of [N, total_K].
inline std::vector<uint16_t> df_slice_bf16_cols(const uint16_t* src, int N, int total_K,
                                                int col0, int col_count) {
    std::vector<uint16_t> out((size_t)N * (size_t)col_count);
    for (int n = 0; n < N; ++n) {
        std::memcpy(out.data() + (size_t)n * (size_t)col_count,
                    src + (size_t)n * (size_t)total_K + (size_t)col0,
                    (size_t)col_count * sizeof(uint16_t));
    }
    return out;
}

// One rank's share of the compact draft head. mapped = this rank's fixed ids followed by its initial ring
// ids, so make_dflash_compact_state(mapped, static_n, ring_n(), V) builds the rank's table.
struct Q4DFlash2CompactShard {
    std::vector<int> mapped;
    int static_n = 0;
    int ring_n() const { return (int)mapped.size() - static_n; }
};

// Splits a validated compact head across TP ranks.
// - The fixed ids mapped[0, static_n) are split evenly.
// - The ring is split by target lm-head owner: rank r's ring only holds ids of its own shard
//   [vocab_start[r], vocab_start[r] + vocab_local[r]), so ring updates never read a peer's rows.
//   It starts like the one-GPU ring: the vocab-map ids after the fixed prefix first, then the smallest
//   ids that are not fixed, both restricted to the shard.
inline std::vector<Q4DFlash2CompactShard> df_partition_compact_head(
    const std::vector<int>& mapped, int static_n, int ring_n, int vocab_size,
    const std::vector<int>& vocab_start, const std::vector<int>& vocab_local) {
    const int tp = (int)vocab_start.size();
    std::vector<Q4DFlash2CompactShard> shards((size_t)tp);

    int cur = 0;
    for (int r = 0; r < tp; ++r) {
        const int take = (static_n - cur + tp - r - 1) / (tp - r);
        shards[(size_t)r].mapped.assign(mapped.begin() + cur, mapped.begin() + cur + take);
        shards[(size_t)r].static_n = take;
        cur += take;
    }

    std::vector<uint8_t> taken((size_t)vocab_size, 0);
    for (int s = 0; s < static_n; ++s) taken[(size_t)mapped[(size_t)s]] = 1;

    int ring_rem = ring_n;
    for (int r = 0; r < tp; ++r) {
        const int want = ring_rem / (tp - r);
        const int v0 = vocab_start[(size_t)r];
        const int v1 = std::min(vocab_size, v0 + vocab_local[(size_t)r]);
        auto& sh = shards[(size_t)r];
        auto add = [&](int id) {
            if (id < v0 || id >= v1 || taken[(size_t)id] || sh.ring_n() >= want) return;
            taken[(size_t)id] = 1;
            sh.mapped.push_back(id);
        };
        for (size_t i = (size_t)static_n; i < mapped.size(); ++i) add(mapped[i]);
        for (int id = v0; id < v1 && sh.ring_n() < want; ++id) add(id);
        ring_rem -= sh.ring_n();
    }
    return shards;
}

// Routes observed token ids to the rank whose ring may hold them. Ids with a fixed row on any rank are
// dropped; the rest go to their lm-head owner (rank 1 owns [split, V)). An id outside [0, V) throws.
inline std::vector<std::vector<int>> df_route_observed(const int* ids, int n, const std::vector<uint8_t>& fixed_mask,
                                                       int split) {
    std::vector<std::vector<int>> out(2);
    for (int i = 0; i < n; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= (int)fixed_mask.size()) {
            throw std::runtime_error("DFlash2 (Qwen4): observed token id " + std::to_string(id) +
                                     " out of vocab range (fail-closed)");
        }
        if (!fixed_mask[(size_t)id]) out[id < split ? 0 : 1].push_back(id);
    }
    return out;
}

// One TP rank's [K, top_k] draft-head candidate list. id_offset is added to every index (0 for the compact
// head, whose indices are already token ids; the shard's vocab_start for the target heads).
struct Q4DFlash2CandShard {
    const float* val = nullptr; // [K, top_k]
    const int*   idx = nullptr; // [K, top_k]
    int id_offset = 0;
};

// Merges per-rank [K, top_k] lists into the global top_k, sorted by value descending then token id
// ascending. Non-finite logits count as -INFINITY; unfilled slots are (-INFINITY, 0).
inline void df_merge_vocab_topk(const std::vector<Q4DFlash2CandShard>& shards,
                                int K, int top_k,
                                float* out_val, int* out_id) {
    struct Cand {
        float v;
        int id;
    };
    const int n_shards = (int)shards.size();
    std::vector<Cand> buf((size_t)n_shards * (size_t)top_k);
    auto better = [](const Cand& a, const Cand& b) {
        if (a.v != b.v) return a.v > b.v;
        return a.id < b.id;
    };
    for (int step = 0; step < K; ++step) {
        const size_t row = (size_t)step * (size_t)top_k;
        size_t n = 0;
        for (int r = 0; r < n_shards; ++r) {
            const float* sv = shards[(size_t)r].val + row;
            const int*   si = shards[(size_t)r].idx + row;
            const int off   = shards[(size_t)r].id_offset;
            for (int c = 0; c < top_k; ++c) {
                const float raw = sv[c];
                const bool fin = std::isfinite(raw);
                buf[n++] = {fin ? raw : -std::numeric_limits<float>::infinity(),
                            fin ? (si[c] + off) : std::numeric_limits<int>::max()};
            }
        }
        std::partial_sort(buf.begin(), buf.begin() + top_k, buf.begin() + (ptrdiff_t)n, better);
        for (int c = 0; c < top_k; ++c) {
            const bool valid = std::isfinite(buf[(size_t)c].v);
            out_val[row + (size_t)c] = valid ? buf[(size_t)c].v : -std::numeric_limits<float>::infinity();
            out_id[row + (size_t)c]  = valid ? buf[(size_t)c].id : 0;
        }
    }
}

inline float df_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Host CandidateSelector edge scorer for one draft step, in the reduction order of
// q4df_score_all_edges_f32 (kernels/qwen4_dflash2.cl):
//   scores_out[c] = unary_logits[c] + dot(pred_cb[prev_tok] * hidden_proj, succ_cb[cand_ids[c]])
// The selector rank is 256 (16 lanes x (8 + 8) BF16 dims).
inline void df_score_selector_row_f32(const uint16_t* pred_cb,
                                      const uint16_t* succ_cb,
                                      const uint16_t* hidden_proj_row,
                                      int prev_tok,
                                      const int* cand_ids_row,
                                      const float* unary_logits_row,
                                      int top_k,
                                      float* scores_out) {
    const uint16_t* pp = pred_cb + (size_t)prev_tok * 256u;
    float q[256];
    for (int i = 0; i < 256; ++i) {
        q[i] = df_bf16_to_f32(pp[i]) * df_bf16_to_f32(hidden_proj_row[i]);
    }
    for (int c = 0; c < top_k; ++c) {
        const uint16_t* sp = succ_cb + (size_t)cand_ids_row[c] * 256u;
        float lane_dot[16];
        for (int lane = 0; lane < 16; ++lane) {
            float acc = 0.0f;
            const int b0 = lane * 8;
            for (int k = 0; k < 8; ++k) acc = std::fma(q[b0 + k], df_bf16_to_f32(sp[b0 + k]), acc);
            const int b1 = 128 + lane * 8;
            for (int k = 0; k < 8; ++k) acc = std::fma(q[b1 + k], df_bf16_to_f32(sp[b1 + k]), acc);
            lane_dot[lane] = acc;
        }
        // Binary-tree reduction across the 16 lanes.
        for (int stride = 8; stride >= 1; stride >>= 1) {
            for (int l = 0; l < stride; ++l) lane_dot[l] += lane_dot[l + stride];
        }
        scores_out[c] = unary_logits_row[c] + lane_dot[0];
    }
}

// Multi-predecessor (k = 1..4) calibrated host-side CandidateSelector scorer (0 extra codebook RAM):
//   q[i] = sum_{m=0..n_prev-1, prev_toks[m]>=0} pred_cb[prev_toks[m]][i] * hidden_proj_row[m*256 + i]
//   scores_out[c] = alpha_unary * unary_logits[c] + beta_edge * dot(q, succ_cb[cand_ids[c]])
// Bit-identical to df_score_selector_row_f32 when n_prev == 1, alpha_unary == 1.0f, beta_edge == 1.0f.
inline void df_score_selector_multi_f32(const uint16_t* pred_cb,
                                        const uint16_t* succ_cb,
                                        const uint16_t* hidden_proj_row,
                                        const int* prev_toks,
                                        int n_prev,
                                        const int* cand_ids_row,
                                        const float* unary_logits_row,
                                        float alpha_unary,
                                        float beta_edge,
                                        int top_k,
                                        float* scores_out) {
    float q[256] = {};
    for (int m = 0; m < n_prev; ++m) {
        const int ptok = prev_toks[m];
        if (ptok < 0) continue;
        const uint16_t* pp = pred_cb + (size_t)ptok * 256u;
        const uint16_t* hp = hidden_proj_row + (size_t)m * 256u;
        for (int i = 0; i < 256; ++i) {
            q[i] = std::fma(df_bf16_to_f32(pp[i]), df_bf16_to_f32(hp[i]), q[i]);
        }
    }
    for (int c = 0; c < top_k; ++c) {
        const uint16_t* sp = succ_cb + (size_t)cand_ids_row[c] * 256u;
        float lane_dot[16];
        for (int lane = 0; lane < 16; ++lane) {
            float acc = 0.0f;
            const int b0 = lane * 8;
            for (int k = 0; k < 8; ++k) acc = std::fma(q[b0 + k], df_bf16_to_f32(sp[b0 + k]), acc);
            const int b1 = 128 + lane * 8;
            for (int k = 0; k < 8; ++k) acc = std::fma(q[b1 + k], df_bf16_to_f32(sp[b1 + k]), acc);
            lane_dot[lane] = acc;
        }
        for (int stride = 8; stride >= 1; stride >>= 1) {
            for (int l = 0; l < stride; ++l) lane_dot[l] += lane_dot[l + stride];
        }
        scores_out[c] = alpha_unary * unary_logits_row[c] + beta_edge * lane_dot[0];
    }
}

} // namespace xe2
