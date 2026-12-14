// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure-CPU planners, fail-closed switches, and layout helpers for Batched Multi-Slot Speculative
// Drafting (DFlash-2 / XeDraft `propose_batch_slots` and native 1207 MTP `mtp_forward_slots`).
// Header-only with zero Level-Zero dependency so tests/test_batched_spec_draft_cpu.cpp verifies
// every boundary, chunk packing rule, slot isolation mask, and rollback switch without a GPU.

#include "dspine_b16.hpp"
#include "qwen4_verify_rows.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Fail-closed strict boolean switch helper (0/1/unset only; any other value throws).
inline bool parse_strict_batch_switch(const char* name, const char* value, bool dflt) {
    if (value == nullptr || value[0] == '\0') return dflt;
    if (std::strcmp(value, "1") == 0) return true;
    if (std::strcmp(value, "0") == 0) return false;
    throw std::runtime_error("Fail-closed: " + std::string(name) + " must be 0 or 1 (got '" +
                             std::string(value) + "')");
}

// XE_DFLASH_BATCH_PROPOSE=0|1 (default 1): batch multi-slot DFlash-2 / XeDraft propose GEMMs into
// <= 16-row single-pass XMX m16 passes (1x drafter weight read instead of Cx).
inline bool q4_dflash_batch_propose_enabled() {
    return parse_strict_batch_switch("XE_DFLASH_BATCH_PROPOSE", std::getenv("XE_DFLASH_BATCH_PROPOSE"), true);
}

// XE_MTP_BATCH_DRAFT=0|1 (default 1): batch multi-slot MTP 1207 drafting across active slots
// (1 batched MTP pass per draft depth instead of Cx serial M=1 passes).
inline bool q4_mtp_batch_draft_enabled() {
    return parse_strict_batch_switch("XE_MTP_BATCH_DRAFT", std::getenv("XE_MTP_BATCH_DRAFT"), true);
}

// One packed chunk of DFlash-2 / XeDraft slots sharing a single <= 16-row propose pass.
// Every slot i contributes B_i = 1 + k_i contiguous rows: row_base[i] is slot i's anchor row,
// rows [row_base[i] + 1, row_base[i] + B_i) are its k_i mask/hint rows.
struct Q4DFlashBatchChunk {
    int n_slots = 0;                                       // 1..8 slots in this chunk
    int m_tot = 0;                                         // sum(1 + k_i) <= kQ4DraftMaxRows (16)
    int k_tot = 0;                                         // sum(k_i) <= m_tot - n_slots
    uint16_t slot_start_mask = 0;                          // bit p == 1 iff row p is a slot anchor (local_p == 0)
    std::array<int, kQ4DraftMaxRows> src_idx{};            // caller slot index in [0, input_n)
    std::array<int, kQ4DraftMaxRows> k{};                  // k_i >= 1
    std::array<int, kQ4DraftMaxRows> row_base{};           // anchor row in [0, m_tot)
    std::array<int, kQ4DraftMaxRows> row_count{};          // 1 + k_i
    std::array<int, kQ4DraftMaxRows> mask_base{};          // compacted mask offset in [0, k_tot)
};

// Greedily packs active drafting slots (k_i >= 1, 1 + k_i <= max_rows) into <= max_rows chunks,
// preserving caller order. Throws fail-closed on invalid counts or out-of-range k_i.
inline std::vector<Q4DFlashBatchChunk> q4_dflash_plan_batch_chunks(const int* ks, int n_slots,
                                                                   int max_rows = kQ4DraftMaxRows) {
    if (n_slots < 0) throw std::runtime_error("Fail-closed: negative DFlash batch slot count");
    if (max_rows < 2 || max_rows > kQ4DraftMaxRows) {
        throw std::runtime_error("Fail-closed: DFlash batch max_rows must be in [2, 16]");
    }
    if (n_slots == 0) return {};
    if (ks == nullptr) throw std::runtime_error("Fail-closed: null k array in DFlash batch planner");

    std::vector<Q4DFlashBatchChunk> chunks;
    Q4DFlashBatchChunk cur;
    for (int i = 0; i < n_slots; ++i) {
        const int ki = ks[i];
        if (ki < 0) throw std::runtime_error("Fail-closed: negative draft k in DFlash batch planner");
        if (ki == 0) continue;
        const int bi = 1 + ki;
        if (bi > max_rows) {
            throw std::runtime_error("Fail-closed: slot block rows " + std::to_string(bi) +
                                     " exceed DFlash batch max_rows " + std::to_string(max_rows));
        }
        if (cur.n_slots > 0 && cur.m_tot + bi > max_rows) {
            chunks.push_back(cur);
            cur = Q4DFlashBatchChunk{};
        }
        const int s = cur.n_slots++;
        cur.src_idx[(size_t)s] = i;
        cur.k[(size_t)s] = ki;
        cur.row_base[(size_t)s] = cur.m_tot;
        cur.row_count[(size_t)s] = bi;
        cur.mask_base[(size_t)s] = cur.k_tot;
        cur.slot_start_mask = static_cast<uint16_t>(cur.slot_start_mask | (1u << cur.m_tot));
        cur.m_tot += bi;
        cur.k_tot += ki;
    }
    if (cur.n_slots > 0) chunks.push_back(cur);
    return chunks;
}

// Returns true when a planned chunk should take the batched propose path instead of serial propose_submit.
constexpr bool q4_dflash_batch_chunk_eligible(int chunk_slots, int m_tot, int tp_size, int scratch_rows,
                                              bool enabled) noexcept {
    return enabled && chunk_slots >= 2 && m_tot >= 2 && m_tot <= kQ4DraftMaxRows &&
           m_tot <= scratch_rows && tp_size == 1;
}

// CompactInt8 lm_head split between shared static rows [0, shared_rows) (aligned to 128 rows =
// 8 SGs x 16 VNNI rows for q4df_i8_lm_head_inplace_m8/m16) and per-slot tail/ring rows [shared_rows, head_v).
struct Q4CompactHeadSplit {
    int shared_rows = 0;      // multiple of 128, <= static_n
    int tail_rows = 0;        // head_v - shared_rows (per-slot ring + any <128 static tail)
    int shared_grid_x = 0;    // shared_rows / 128
    int tail_blk_offset = 0;  // shared_rows / 16 (block table offset into d_head_blk_)
};

inline Q4CompactHeadSplit q4_dflash_compact_head_split(int static_n, int head_v) {
    if (static_n < 0 || head_v < static_n) {
        throw std::runtime_error("Fail-closed: invalid compact head geometry (static_n=" +
                                 std::to_string(static_n) + ", head_v=" + std::to_string(head_v) + ")");
    }
    Q4CompactHeadSplit sp;
    sp.shared_rows = (static_n / 128) * 128;
    sp.tail_rows = head_v - sp.shared_rows;
    sp.shared_grid_x = sp.shared_rows / 128;
    sp.tail_blk_offset = sp.shared_rows / 16;
    return sp;
}

// Packed multi-slot MTP batch chunk (<= kQ4ExactVerifyRows = 16 rows).
// Used both for depth d=0 (where n_rows_i >= 1 committed rows per primed slot, and k_want==0 slots
// still sync their MTP KV with compute_lm_head=false) and depths d=1..max_k-1 (n_rows_i == 1).
struct Q4MtpBatchChunk {
    int n_slots = 0;                                         // slots in this chunk
    int m_tot = 0;                                           // total input rows <= 16
    int lmh_slots = 0;                                       // slots with compute_lm_head == true
    bool contiguous_state_lanes = true;                      // true iff state_lane[i] == i for all i
    bool direct_lmh_rows = true;                             // true iff all n_rows == 1 and lmh_slots == n_slots
    std::array<int, kQ4ExactVerifyRows> src_idx{};           // caller slot index
    std::array<int, kQ4ExactVerifyRows> state_lane{};        // d_mtp_h_ lane index [0..max_decode_batch_-1]
    std::array<int, kQ4ExactVerifyRows> row_base{};          // start row in [0, m_tot)
    std::array<int, kQ4ExactVerifyRows> row_count{};         // n_rows_i >= 1
    std::array<int, kQ4ExactVerifyRows> last_row{};          // row_base[i] + row_count[i] - 1
    std::array<int, kQ4ExactVerifyRows> lmh_row{};           // compacted output row in [0, lmh_slots), or -1
    std::array<uint8_t, kQ4ExactVerifyRows> want_lmh{};      // 1 if compute_lm_head, else 0
};

// Plans <= max_rows chunks for one MTP depth pass.
// n_rows[i] == 0 skips slot i (inactive at this depth); n_rows[i] >= 1 includes slot i with
// state_lane = i and compute_lm_head = want_lmh[i].
inline std::vector<Q4MtpBatchChunk> q4_mtp_plan_depth_chunks(const int* n_rows, const uint8_t* want_lmh,
                                                             int n_slots, int max_rows = kQ4ExactVerifyRows) {
    if (n_slots < 0) throw std::runtime_error("Fail-closed: negative MTP slot count");
    if (max_rows < 1 || max_rows > kQ4ExactVerifyRows) {
        throw std::runtime_error("Fail-closed: MTP batch max_rows must be in [1, 16]");
    }
    if (n_slots == 0) return {};
    if (n_rows == nullptr || want_lmh == nullptr) {
        throw std::runtime_error("Fail-closed: null pointer in MTP batch planner");
    }

    std::vector<Q4MtpBatchChunk> chunks;
    Q4MtpBatchChunk cur;
    for (int i = 0; i < n_slots; ++i) {
        const int ni = n_rows[i];
        if (ni < 0) throw std::runtime_error("Fail-closed: negative MTP row count");
        if (ni == 0) continue;
        if (ni > max_rows) {
            throw std::runtime_error("Fail-closed: MTP slot row count " + std::to_string(ni) +
                                     " exceeds batch limit " + std::to_string(max_rows));
        }
        if (cur.n_slots > 0 && cur.m_tot + ni > max_rows) {
            chunks.push_back(cur);
            cur = Q4MtpBatchChunk{};
        }
        const int s = cur.n_slots++;
        const bool lmh = (want_lmh[i] != 0);
        cur.src_idx[(size_t)s] = i;
        cur.state_lane[(size_t)s] = i;
        cur.row_base[(size_t)s] = cur.m_tot;
        cur.row_count[(size_t)s] = ni;
        cur.last_row[(size_t)s] = cur.m_tot + ni - 1;
        cur.want_lmh[(size_t)s] = lmh ? 1u : 0u;
        cur.lmh_row[(size_t)s] = lmh ? cur.lmh_slots++ : -1;
        if (i != s) cur.contiguous_state_lanes = false;
        if (ni != 1 || !lmh) cur.direct_lmh_rows = false;
        cur.m_tot += ni;
    }
    if (cur.n_slots > 0) chunks.push_back(cur);
    return chunks;
}

// Returns true when multi-slot MTP drafting should use batched mtp_forward_slots.
constexpr bool q4_mtp_batch_eligible(int primed_slots, bool kv_asym, bool any_full_vocab_stride_mismatch,
                                     bool enabled) noexcept {
    return enabled && primed_slots >= 2 && !kv_asym && !any_full_vocab_stride_mismatch;
}

} // namespace xe2
