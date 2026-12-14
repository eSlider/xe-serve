// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native-MTP state of a Qwen4 live slot vs. Tier-1 prefix reuse (header-only, CPU-testable:
// tests/test_qwen4_live_slot_mtp_cpu.cpp).
//
// A native-MTP round covers at most q4_max_mtp_slots() decoding slots (each slot needs 1 + K verify rows and a
// round never exceeds kQ4ExactVerifyRows rows). With more decoding slots the scheduler runs plain batched decode
// and marks every decoding slot's MTP KV stale (Q4LiveSlotState::has_mtp = false), because plain decode does not
// advance it.
//
// A slot whose MTP state is stale still holds an exact KV / GDN prefix, so a request whose prompt extends that
// prefix can reuse it. Requiring has_mtp for the live match made every slot unusable as soon as more than
// q4_max_mtp_slots() requests had decoded together, so agents that resend their conversation each turn only ever
// hit the Tier-2 snapshot tier. The match is relaxed only when the server is busy enough that MTP can no longer cover
// every job (q4_live_match_may_skip_mtp); with fewer active jobs a slot without in-sync MTP state is still refused, as
// before. A job that reuses a slot only through the relaxed match starts without MTP: it never reads stale MTP KV,
// takes no mid-prompt Tier-2 checkpoint from a non-natural start, stores only entries without MTP state (which an MTP
// request cannot restore) and leaves its slot without MTP state, so a later turn at low load can find neither the
// live slot nor a snapshot. A job that matched with the full rule behaves exactly as before.
#include "qwen4_prefix_cache.hpp"
#include "qwen4_verify_rows.hpp"

#include <span>
#include <vector>

namespace xe2 {

// Decoding slots one native-MTP round may cover: each needs a committed row plus its drafts, within the exact range.
constexpr int q4_max_mtp_slots(int max_decode_batch) {
    return (max_decode_batch < kQ4ExactVerifyRows ? max_decode_batch : kQ4ExactVerifyRows) / 2;
}

// True when admitting one more job (`active_jobs` are already running or prefilling) can push the decoding slots past
// q4_max_mtp_slots(): a native-MTP round then cannot cover every slot, so a live slot with stale MTP state is as
// useful to the new job as one with in-sync MTP state.
constexpr bool q4_live_match_may_skip_mtp(int active_jobs, int max_decode_batch) {
    return active_jobs + 1 > q4_max_mtp_slots(max_decode_batch);
}

// Whether a newly admitted job runs native MTP. `reuses_live_slot`: its slot is a live Tier-1 reuse;
// `live_mtp_in_sync`: that match satisfied the full rule (the slot's MTP state is in sync with its KV prefix).
constexpr bool q4_job_mtp_ready(bool want_mtp, bool reuses_live_slot, bool live_mtp_in_sync) {
    return want_mtp && (!reuses_live_slot || live_mtp_in_sync);
}

struct Q4LiveChoice {
    int index = -1;            // position in the free-slot list, -1 when no live slot matches
    int len = 0;               // matched prefix length
    bool mtp_in_sync = true;   // false: matched only through the relaxed rule, the job must start without MTP
};

// Best live slot for `prompt` among `free_slot_ids` (indices into `slots`). A slot is taken with the full rule
// (strict prefix, matching MTP/DFlash modes and image boundaries); with `may_skip_mtp` a request that wants MTP may
// also take a slot whose only mismatch is its MTP state. The longest match wins; at equal length a slot with in-sync
// MTP state beats one without, and otherwise the first one wins.
inline Q4LiveChoice q4_choose_live_slot(const std::vector<int>& free_slot_ids, const std::vector<Q4LiveSlotState>& slots,
                                        const std::vector<int>& prompt, bool want_mtp, bool want_dflash,
                                        std::span<const Qwen4ImageKey> images, GdnStateDtype gdn_dtype,
                                        bool may_skip_mtp) {
    Q4LiveChoice best;
    for (size_t fi = 0; fi < free_slot_ids.size(); ++fi) {
        const Q4LiveSlotState& s = slots[(size_t)free_slot_ids[fi]];
        int len = s.match_strict_prefix(prompt, want_mtp, want_dflash, images, gdn_dtype);
        bool in_sync = true;
        if (len == 0 && want_mtp && may_skip_mtp) {
            len = s.match_strict_prefix(prompt, /*need_mtp=*/false, want_dflash, images, gdn_dtype);
            in_sync = false;
        }
        if (len > best.len || (len > 0 && len == best.len && in_sync && !best.mtp_in_sync)) best = {(int)fi, len, in_sync};
    }
    return best;
}

}  // namespace xe2
