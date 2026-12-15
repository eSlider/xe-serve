// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the Qwen4 verify-row budget (src/qwen4_verify_rows.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_verify_rows_cpu.cpp -o /tmp/test_q4_verify_rows && /tmp/test_q4_verify_rows
//
// Regression for GitHub issue #55: two DFlash slots with K=7 verify 16 rows in one batch. Rows 9..16 must run the
// exact-M=1 kernels, and no speculative batch may exceed 16 rows, otherwise paired greedy output differs from serial.
#include "qwen4_verify_rows.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

static void check_mtp_logits() {
    using namespace xe2;
    constexpr int shadow = 320, local = 256, vocab = 512;
    const int count = q4_mtp_logit_count(true, shadow, local, vocab);
    check("rank 0 uses the full shadow head even when wider than its target shard", count == shadow);
    check("without a shadow head only the local target shard is readable",
          q4_mtp_logit_count(false, 0, local, vocab) == local);
    auto invalid = [](bool has_shadow, int rows, int shard, int target) {
        try {
            q4_mtp_logit_count(has_shadow, rows, shard, target);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    check("invalid draft widths and target vocabularies fail closed",
          invalid(true, 0, local, vocab) && invalid(true, vocab + 1, local, vocab) &&
          invalid(false, shadow, -1, vocab) && invalid(false, shadow, vocab + 1, vocab) &&
          invalid(true, shadow, local, 0));

    // Poison the first stale entry after the draft head. The same token is valid for target verification.
    std::array<float, vocab> logits{};
    logits[shadow] = 100.0f;
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.95f;
    for (int k : {0, 65, 256}) {
        p.top_k = k;
        Sampler draft, target;
        const int proposal = draft.sample_one(logits.data(), count, p);
        int replacement = -1;
        const bool accepted = target.verify_draft_token(logits.data(), vocab, proposal, p, replacement);
        check("CPU MTP excludes the stale tail and the target retains it at top_k=" + std::to_string(k),
              !p.uses_gpu_topk() && proposal >= 0 && proposal < shadow && !accepted && replacement == shadow);
    }

    p.top_k = 20;
    std::array<int, 64> ids{};
    for (int i = 0; i < 64; ++i) ids[i] = i;
    Sampler topk, reference;
    std::vector<int> q_ids;
    std::vector<float> q_probs;
    const int proposal = topk.sample_topk_with_probs(logits.data(), ids.data(), 64, p, q_ids, q_probs);
    check("top_k=20 still uses the GPU top-64 candidates",
          p.uses_gpu_topk() && proposal == reference.sample_one(logits.data(), count, p));
}

static void check_mtp_options() {
    using namespace xe2;
    constexpr int vocab = 248320;
    check("unconfigured draft uses the entire head",
          q4_exl3_mtp_cols(nullptr, vocab) == 0 && q4_exl3_mtp_cols("0", vocab) == 0);
    check("aligned EXL3 prefix", q4_exl3_mtp_cols("32768", vocab) == 32768);
    check("second row may abut its source", q4_exl3_mtp_cols("512", 1024) == 512);
    for (const char* bad : {"", "x", "-128", " 128", "128 ", "128x", "64", "129", "124288", "99999999999"}) {
        bool rejected = false;
        try { (void)q4_exl3_mtp_cols(bad, vocab); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(std::string("reject malformed or overlapping draft width ") + bad, rejected);
    }
    check("batch K never raises the configured limit",
          q4_mtp_batch_k(nullptr, 5) == 5 && q4_mtp_batch_k("3", 5) == 3 &&
          q4_mtp_batch_k("7", 3) == 3 && q4_mtp_batch_k("3", 0) == 0);
    check("adaptive K sees the effective two-slot depth",
          q4_mtp_round_k(q4_mtp_batch_k("3", 5), 2, 2, true) == 2 &&
          q4_mtp_round_k(q4_mtp_batch_k("3", 5), 2, 2, false) == 3);
    for (const char* bad : {"", "0", "8", "3x", "-1"}) {
        bool rejected = false;
        try { (void)q4_mtp_batch_k(bad, 5); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(std::string("reject invalid batch K ") + bad, rejected);
    }
}

int main() {
    using namespace xe2;
    check_mtp_logits();
    check_mtp_options();

    bool exact_range = true;
    for (int rows = 1; rows <= 32; ++rows) {
        const bool want = rows >= 9 && rows <= 16;
        exact_range &= (q4_verify_exact_m1(true, rows) == want);
        exact_range &= !q4_verify_exact_m1(false, rows);  // serial multi-slot decode never takes the exact path
    }
    check("exact_m1 is set for verify batches of 9..16 rows only", exact_range);

    // Plain batched decode (no speculation) at --max-concurrent 9..32: a 9-row step ran the non-exact M > 8
    // PLE, Hyper-Connection and MoE kernels and every copy of one prompt differed from serial greedy (ndiff 9/9).
    bool plain_range = true;
    for (int rows = 1; rows <= 32; ++rows) plain_range &= (q4_plain_exact_m1(rows) == (rows > 8));
    check("plain decode takes the exact path for every step wider than 8 rows", plain_range);

    check("16 rows are one slice", q4_exact_row_slices(16) == 1 && q4_exact_row_slice(16, 0).rows == 16);
    check("17 rows split 9 + 8", q4_exact_row_slice(17, 0).begin == 0 && q4_exact_row_slice(17, 0).rows == 9 &&
                                     q4_exact_row_slice(17, 1).begin == 9 && q4_exact_row_slice(17, 1).rows == 8);
    check("32 rows split 16 + 16", q4_exact_row_slices(32) == 2 && q4_exact_row_slice(32, 1).begin == 16 &&
                                       q4_exact_row_slice(32, 1).rows == 16);
    check("an out-of-range slice is empty", q4_exact_row_slice(17, 2).rows == 0 && q4_exact_row_slice(0, 0).rows == 0);
    bool tiles = true;
    for (int rows = 1; rows <= 64; ++rows) {
        int next = 0;
        const int n = q4_exact_row_slices(rows);
        tiles &= n == (rows + 15) / 16;
        for (int g = 0; g < n; ++g) {
            const Q4RowSlice sl = q4_exact_row_slice(rows, g);
            tiles &= sl.begin == next && sl.rows >= 1 && sl.rows <= kQ4ExactVerifyRows;
            tiles &= sl.rows * n >= rows - n && sl.rows * n <= rows + n;  // near-equal widths
            next += sl.rows;
        }
        tiles &= next == rows;
    }
    check("slices of 1..64 rows tile the batch in order, each 1..16 rows wide", tiles);

    check("2 slots x K=7 (16 rows) fit: cap 7", q4_spec_draft_cap(16, 2, 2) == 7);
    check("3 slots: cap 4 (15 rows)", q4_spec_draft_cap(16, 3, 3) == 4);
    check("4 slots: cap 3 (16 rows)", q4_spec_draft_cap(16, 4, 4) == 3);
    check("one drafting slot next to a plain slot: cap 14 (callers clamp to the drafter limit)", q4_spec_draft_cap(16, 2, 1) == 14);
    check("an engine buffer of 32 rows does not raise the cap above 16 rows", q4_spec_draft_cap(32, 4, 4) == 3);
    check("an engine buffer of 8 rows keeps the old limit", q4_spec_draft_cap(8, 2, 2) == 3);
    check("no drafting slot: cap 0", q4_spec_draft_cap(16, 2, 0) == 0);
    check("no room left: cap 0", q4_spec_draft_cap(4, 4, 4) == 0);

    check("MTP adaptive K: solo, two drafters, solo again",
          q4_mtp_round_k(3, 1, 1, true) == 3 && q4_mtp_round_k(3, 2, 2, true) == 2 &&
          q4_mtp_round_k(3, 1, 1, true) == 3);
    check("a priming, finishing or sparse peer leaves the remaining draft at K=3",
          q4_mtp_round_k(3, 2, 1, true) == 3);
    check("only active drafts ending before the first sparse row qualify",
          !q4_mtp_dense_draft(128, 0, 2051) && q4_mtp_dense_draft(2047, 3, 2051) &&
          !q4_mtp_dense_draft(2048, 3, 2051) && !q4_mtp_dense_draft(4096, 2, 2051) &&
          q4_mtp_dense_draft(250, 1, 252) && !q4_mtp_dense_draft(251, 1, 252));
    bool pair_limits = true;
    for (int a = 0; a <= 3; ++a) {
        for (int b = 0; b <= 3; ++b) {
            for (int pos : {2047, 2048, 2049, 2050, 2051}) {
                const int dense = int(q4_mtp_dense_draft(pos, a, 2051)) + int(q4_mtp_dense_draft(128, b, 2051));
                const int k = q4_mtp_round_k(3, 2, dense, true);
                const bool cap_pair = a > 0 && b > 0 && pos + a < 2051;
                pair_limits &= std::min(a, k) == (cap_pair && a == 3 ? 2 : a);
                pair_limits &= std::min(b, k) == (cap_pair && b == 3 ? 2 : b);
            }
        }
    }
    check("both drafts respect partial budgets and the original sparse boundary", pair_limits);
    bool adaptive_scope = true;
    for (int k = 0; k <= 7; ++k) {
        for (int slots = 1; slots <= 8; ++slots) {
            for (int proposing = 0; proposing <= slots; ++proposing) {
                adaptive_scope &= q4_mtp_round_k(k, slots, proposing, false) == k;
                const int depth = q4_mtp_round_k(k, slots, proposing, true);
                if (k != 3 || slots != 2 || proposing != 2) adaptive_scope &= depth == k;
                adaptive_scope &= depth <= k;
            }
        }
    }
    check("adaptive K preserves every other configuration and never raises the requested K", adaptive_scope);

    bool within = true, maximal = true;
    for (int buffer : {8, 12, 16, 24, 32}) {
        for (int slots = 1; slots <= 4; ++slots) {
            for (int drafting = 1; drafting <= slots; ++drafting) {
                const int cap = q4_spec_draft_cap(buffer, slots, drafting);
                const int rows = slots + cap * drafting;
                within &= rows <= kQ4ExactVerifyRows && rows <= buffer;
                const int more = slots + (cap + 1) * drafting;
                maximal &= more > kQ4ExactVerifyRows || more > buffer;
            }
        }
    }
    check("slots + cap x drafting never exceeds 16 rows or the engine buffer", within);
    check("the cap is the largest draft depth that stays in range", maximal);

    // Batched MTP (src/main.cpp run_mtp_round): --max-concurrent 3 --mtp-k 3 sized a 12-row engine batch and
    // verified 12 rows on the non-exact kernels; C=5..8 at K=3 sized 20..32 rows, past every exact kernel.
    // Serving sizes the batch as min(16, C*(K+1)) and admits at most min(batch, 16) / 2 slots.
    check("MTP C=3 K=3 keeps K=3 (12 rows)", q4_spec_draft_cap(std::min(16, 3 * 4), 3, 3) >= 3);
    check("MTP C=4 K=3 keeps K=3 (16 rows)", q4_spec_draft_cap(std::min(16, 4 * 4), 4, 4) == 3);
    check("MTP C=5 K=3 caps at K=2 (15 rows)", q4_spec_draft_cap(std::min(16, 5 * 4), 5, 5) == 2);
    check("MTP C=8 K=3 caps at K=1 (16 rows)", q4_spec_draft_cap(std::min(16, 8 * 4), 8, 8) == 1);
    bool mtp_within = true;
    for (int c = 2; c <= 32; ++c) {
        for (int k = 1; k <= 7; ++k) {
            const int buffer = std::max({8, c, std::min(16, c * (k + 1))});
            if (c > std::min(buffer, kQ4ExactVerifyRows) / 2) continue;  // batched MTP declines; plain decode
            for (int primed = 1; primed <= c; ++primed) {
                const int cap = q4_spec_draft_cap(buffer, c, primed);
                const int rows = c + primed * (cap < k ? cap : k);
                mtp_within &= rows <= kQ4ExactVerifyRows && rows <= buffer;
            }
        }
    }
    check("every batched MTP round (C=2..8, K=1..7, any primed subset) stays within 16 rows", mtp_within);

    // A prompt chunk of 9..16 tokens ran the decode kernels when --max-concurrent / the draft depth raised the
    // decode batch to 16, and the prefill kernels on a serial server (batch 8): greedy output changed with the server
    // flags. A prompt chunk must pick its kernels exactly as the serial engine does, whatever the decode batch.
    bool prefill_serial = true, decode_full = true;
    for (int batch = 1; batch <= 32; ++batch) {
        const int serial = batch < 8 ? batch : 8;  // the engine clamps a serial server's decode batch to 8
        prefill_serial &= q4_step_decode_rows(false, batch) == q4_step_decode_rows(false, serial);
        decode_full &= q4_step_decode_rows(true, batch) == batch;
    }
    check("a prompt chunk uses the serial decode/prefill threshold for every decode batch", prefill_serial);
    check("decode and verify steps keep the whole decode batch", decode_full);
    check("serial server: a 12-token prompt runs the prefill kernels", 12 > q4_step_decode_rows(false, 8));
    check("C=4 MTP K=3 server: a 12-token prompt still runs the prefill kernels", 12 > q4_step_decode_rows(false, 16));
    check("C=4 MTP K=3 server: a 16-row verify runs the decode kernels", 16 <= q4_step_decode_rows(true, 16));

    std::printf("%s\n", g_failed ? "FAILED" : "ALL PASS");
    return g_failed ? 1 : 0;
}
