// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for live-slot (Tier-1) reuse vs. native-MTP state (src/qwen4_live_slot_mtp.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_live_slot_mtp_cpu.cpp -o /tmp/test_q4_live_slot_mtp && /tmp/test_q4_live_slot_mtp
//
// Regression: with --max-concurrent 16 --mtp-k 3, once more than 8 slots decoded together every decoding slot lost
// has_mtp, and a live match that required MTP (every request, with --mtp-k > 0) never hit again. Agent sessions that
// resend their conversation each turn then only restored Tier-2 snapshots and re-prefilled the rest. The admission
// loop in src/main.cpp calls q4_choose_live_slot with the arguments checked here.
#include "qwen4_live_slot_mtp.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

using namespace xe2;

static Q4LiveSlotState slot_of(std::vector<int32_t> tokens, bool has_mtp) {
    Q4LiveSlotState s;
    s.tokens = std::move(tokens);
    s.has_mtp = has_mtp;
    s.mtp_next_token = 21;
    s.valid = true;
    return s;
}

int main() {
    // --- row budget: how many decoding slots one MTP round covers
    check("an MTP round covers 8 decoding slots at --max-concurrent 16 and above",
          q4_max_mtp_slots(16) == 8 && q4_max_mtp_slots(32) == 8);
    check("an MTP round covers half the decode batch below 16 rows", q4_max_mtp_slots(8) == 4 && q4_max_mtp_slots(10) == 5);

    // --- the relaxed match only applies when this job would be past what a round can cover
    check("the 8th job at --max-concurrent 16 still gets the full rule", !q4_live_match_may_skip_mtp(7, 16));
    check("the 9th job at --max-concurrent 16 may skip the MTP requirement",
          q4_live_match_may_skip_mtp(8, 16) && q4_live_match_may_skip_mtp(15, 16));
    check("the same threshold follows the decode batch", !q4_live_match_may_skip_mtp(3, 8) && q4_live_match_may_skip_mtp(4, 8));

    // --- job MTP flag
    bool table = true;
    for (int want = 0; want <= 1; ++want)
        for (int live = 0; live <= 1; ++live)
            for (int sync = 0; sync <= 1; ++sync) table &= (q4_job_mtp_ready(want, live, sync) == (want && (!live || sync)));
    check("a job runs MTP only if it wants it and any live slot it reuses matched with in-sync MTP state", table);
    check("a job reusing a slot only through the relaxed match starts without MTP", !q4_job_mtp_ready(true, true, false));
    check("a fresh or snapshot-restored job keeps MTP", q4_job_mtp_ready(true, false, false) && q4_job_mtp_ready(true, false, true));

    // --- slot choice
    const std::vector<int> free_ids = {0, 1};
    const std::vector<Q4LiveSlotState> stale = {slot_of({11, 12, 13, 14, 15, 16}, false), slot_of({90, 91}, true)};
    std::vector<int> prompt = {11, 12, 13, 14, 15, 16, 21, 22, 23};  // the next turn extends slot 0's whole history
    const std::span<const Qwen4ImageKey> no_images;
    const GdnStateDtype dt = GdnStateDtype::F32;

    Q4LiveChoice c = q4_choose_live_slot(free_ids, stale, prompt, true, false, no_images, dt, /*may_skip_mtp=*/false);
    check("below the MTP-slot limit a slot with stale MTP state is refused for a request that wants MTP (as before)", c.index == -1 && c.len == 0);
    c = q4_choose_live_slot(free_ids, stale, prompt, true, false, no_images, dt, true);
    check("above the limit the same slot matches its whole history", c.index == 0 && c.len == 6);
    check("...and is flagged so the job starts without MTP", !c.mtp_in_sync && !q4_job_mtp_ready(true, true, c.mtp_in_sync));
    c = q4_choose_live_slot(free_ids, stale, prompt, false, false, no_images, dt, false);
    check("a request that does not want MTP matches it under the full rule", c.index == 0 && c.len == 6 && c.mtp_in_sync);

    const std::vector<Q4LiveSlotState> both = {slot_of({11, 12, 13, 14, 15, 16}, false), slot_of({11, 12, 13, 14, 15, 16}, true)};
    c = q4_choose_live_slot(free_ids, both, prompt, true, false, no_images, dt, true);
    check("at equal length a slot with in-sync MTP state beats one without, wherever it is in the list",
          c.index == 1 && c.len == 6 && c.mtp_in_sync);
    c = q4_choose_live_slot(free_ids, both, prompt, true, false, no_images, dt, false);
    check("below the limit only the slot with in-sync MTP state matches", c.index == 1 && c.mtp_in_sync);

    std::vector<Q4LiveSlotState> mixed = {slot_of({11, 12, 13, 14}, true), slot_of({11, 12, 13, 14, 15, 16}, false)};
    mixed[0].mtp_next_token = 15; // the token after its four-token prefix in this prompt
    c = q4_choose_live_slot(free_ids, mixed, prompt, true, false, no_images, dt, true);
    check("above the limit the longer match wins even without MTP state", c.index == 1 && c.len == 6 && !c.mtp_in_sync);
    c = q4_choose_live_slot(free_ids, mixed, prompt, true, false, no_images, dt, false);
    check("below the limit the longer match without MTP state is not taken", c.index == 0 && c.len == 4 && c.mtp_in_sync);

    // --- the relaxed rule changes which slots match, never what a match is
    std::vector<int> divergent = prompt;
    divergent[2] = 99;
    check("a divergent token history still misses", q4_choose_live_slot(free_ids, stale, divergent, true, false, no_images, dt, true).index == -1);
    check("a prompt equal to the slot history misses (one fresh token must run for logits)",
          q4_choose_live_slot(free_ids, stale, std::vector<int>{11, 12, 13, 14, 15, 16}, true, false, no_images, dt, true).index == -1);
    std::vector<Q4LiveSlotState> dead = stale;
    dead[0].invalidate();
    check("an invalidated slot misses", q4_choose_live_slot(free_ids, dead, prompt, true, false, no_images, dt, true).index == -1);
    check("a free-slot list restricts the choice (a busy slot is never offered)",
          q4_choose_live_slot({1}, stale, prompt, true, false, no_images, dt, true).index == -1);
    check("a slot with a different GDN state dtype misses",
          q4_choose_live_slot(free_ids, stale, prompt, true, false, no_images, GdnStateDtype::BF16, true).index == -1);

    // --- an image that starts exactly where the slot's history ends cannot be reused by a job that runs MTP
    // (MTP consumes the next token's embedding): the relaxed match may take the slot, but only for a job without MTP.
    std::vector<Qwen4ImageKey> images(1);
    images[0].prompt_pos = 6;
    images[0].num_tokens = 3;
    const std::vector<Q4LiveSlotState> synced = {slot_of({11, 12, 13, 14, 15, 16}, true)};
    c = q4_choose_live_slot({0}, synced, prompt, true, false, images, dt, false);
    check("an image starting at the slot's end blocks a job that would run MTP (full rule)", c.index == -1);
    c = q4_choose_live_slot({0}, synced, prompt, true, false, images, dt, true);
    check("...and the relaxed match takes the slot only as a no-MTP job", c.index == 0 && !c.mtp_in_sync && !q4_job_mtp_ready(true, true, c.mtp_in_sync));
    c = q4_choose_live_slot({0}, synced, prompt, false, false, images, dt, false);
    check("a request without MTP takes it under the full rule", c.index == 0 && c.mtp_in_sync);

    std::printf("%s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
