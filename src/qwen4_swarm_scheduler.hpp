// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Row-budget planner for batched DFlash speculative rounds (header-only, no Level Zero, CPU-testable:
// tests/test_qwen4_swarm_scheduler_cpu.cpp).
//
// One round verifies every decoding slot in ONE packed forward: slot i contributes an anchor row plus
// k_i draft rows, contiguous, in lane order. The packed batch is capped by the multi-slot verify width
// (kMaxMultiSlotVerifyM = 32 rows, the engine's kMsRows / kGraphSlots extent) and by the engine's
// max_decode_batch_. The planner splits that budget across up to kSwarmMaxSlots = 16 lanes:
//
//   1. every active lane gets its anchor row (no lane is ever starved of decode progress);
//   2. every drafting lane gets the uniform cap  (budget - active) / drafting,  clamped by its own ceiling;
//   3. for C > kSwarmLegacyMaxSlots (4) only: rows the uniform cap leaves unused go one at a time,
//      round-robin from a persisted cursor, to lanes that still want more. The cursor advances past the
//      last recipient, so over consecutive rounds the extra rows rotate and no lane falls behind by more
//      than one row (deficit round-robin).
//
// C <= 4 keeps step 2 only, which is exactly the pre-swarm run_dflash_round arithmetic.
// The plan is an upper bound: adaptive K may lower a lane's k after propose, never raise it.
#include <array>
#include <cstdint>

namespace xe2 {

inline constexpr int kSwarmMaxSlots = 16;        // lanes per round (one bit each in RoundPlan::active_mask)
inline constexpr int kMaxMultiSlotVerifyM = 32;  // packed verify rows per round (== Qwen4Engine::kMsRows)
inline constexpr int kSwarmMaxDraftK = 15;       // per-lane draft rows (DFlash-2 K=7 / Glimpse B=16 K=15)
inline constexpr int kSwarmLegacyMaxSlots = 4;   // C <= 4: uniform cap only (pre-swarm behaviour)

struct SwarmCaps {
    int max_active_slots = kSwarmMaxSlots;
    int max_verify_rows = kMaxMultiSlotVerifyM;
    int max_draft_k = kSwarmMaxDraftK;
};

// Slot identity is {slot_id, epoch}. The epoch increments every time the slot is recycled, so a completion
// tagged with an older epoch belongs to a finished request and must be dropped.
struct SlotLease {
    int slot_id = -1;
    uint64_t req_id = 0;
    uint32_t epoch = 0;
    bool active = false;
    bool prefilling = false;
    bool drafting = false;

    void acquire(int slot, uint64_t req) {
        slot_id = slot;
        req_id = req;
        ++epoch;
        active = true;
        prefilling = true;
        drafting = false;
    }
    void release() {
        ++epoch;
        active = false;
        prefilling = false;
        drafting = false;
    }
    bool accepts(uint32_t event_epoch) const { return active && event_epoch == epoch; }
};

struct RoundPlan {
    uint16_t active_mask = 0;               // bit per lane (C <= 16)
    uint8_t rows = 0;                       // sum(row_count) <= 32; 0 => no valid plan (caller falls back)
    uint8_t drafting_slots = 0;             // active lanes with a drafter
    std::array<int8_t, kSwarmMaxSlots> k_plan{};    // -1 = no drafter / inactive, else 0..7
    std::array<uint8_t, kSwarmMaxSlots> row_base{};  // row of the lane's anchor token
    std::array<uint8_t, kSwarmMaxSlots> row_count{}; // 1 + k_plan for active lanes, 0 otherwise
    uint64_t round_id = 0;
};

// Persisted across rounds by the owning scheduler.
struct SwarmRoundState {
    uint8_t rr_cursor = 0;   // first lane offered a spare row next round
    uint64_t round_id = 0;   // rounds planned so far
};

// k_want[i]: -1 => lane i has no drafter (anchor only); 0..7 => the lane's own draft ceiling before the
// row budget (dflash K, drafter max, remaining tokens, sequence room; 0 when drafting is paused).
// row_budget: the engine's max decode batch. Returns rows == 0 when the active lanes do not fit.
inline RoundPlan plan_swarm_round(const SwarmCaps& caps, int row_budget, uint16_t active_mask,
                                  const std::array<int8_t, kSwarmMaxSlots>& k_want, SwarmRoundState& state) {
    RoundPlan plan;
    plan.k_plan.fill(-1);
    plan.round_id = state.round_id++;
    int budget = row_budget < caps.max_verify_rows ? row_budget : caps.max_verify_rows;
    if (budget > kMaxMultiSlotVerifyM) budget = kMaxMultiSlotVerifyM;
    const int max_k = caps.max_draft_k < kSwarmMaxDraftK ? caps.max_draft_k : kSwarmMaxDraftK;

    int active = 0, drafting = 0;
    std::array<int, kSwarmMaxSlots> ceiling{};
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u)) continue;
        ++active;
        if (k_want[i] < 0) continue;
        ++drafting;
        ceiling[i] = k_want[i] < max_k ? k_want[i] : max_k;
    }
    if (active == 0 || active > caps.max_active_slots || active > budget) return plan;  // fail closed: rows = 0

    const int cap = drafting ? (budget - active) / drafting : 0;
    int used = active;
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u) || k_want[i] < 0) continue;
        plan.k_plan[i] = (int8_t)(ceiling[i] < cap ? ceiling[i] : cap);
        used += plan.k_plan[i];
    }

    if (active > kSwarmLegacyMaxSlots) {
        int spare = budget - used;
        bool progress = true;
        int lane = state.rr_cursor % kSwarmMaxSlots;
        while (spare > 0 && progress) {
            progress = false;
            for (int n = 0; n < kSwarmMaxSlots && spare > 0; ++n, lane = (lane + 1) % kSwarmMaxSlots) {
                if (!(active_mask >> lane & 1u) || k_want[lane] < 0 || plan.k_plan[lane] >= ceiling[lane]) continue;
                ++plan.k_plan[lane];
                --spare;
                progress = true;
                state.rr_cursor = (uint8_t)((lane + 1) % kSwarmMaxSlots);
            }
        }
    }

    int row = 0;
    for (int i = 0; i < kSwarmMaxSlots; ++i) {
        if (!(active_mask >> i & 1u)) continue;
        const int n = 1 + (plan.k_plan[i] > 0 ? plan.k_plan[i] : 0);
        plan.row_base[i] = (uint8_t)row;
        plan.row_count[i] = (uint8_t)n;
        row += n;
    }
    plan.active_mask = active_mask;
    plan.drafting_slots = (uint8_t)drafting;
    plan.rows = (uint8_t)row;
    return plan;
}

}  // namespace xe2
