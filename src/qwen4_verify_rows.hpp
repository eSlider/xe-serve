// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <charconv>
#include <stdexcept>
#include <string_view>

// Row budget of one Qwen4 target verify batch (header-only, CPU-testable: tests/test_qwen4_verify_rows_cpu.cpp).
//
// Greedy speculation must match serial greedy bit for bit, so every verify row has to be computed by kernels
// whose reduction order does not depend on the batch width. Rows 1..8 use the M-invariant small-M kernels.
// Rows 9..16 use the single-pass "exact M=1" kernels (or two <=8-row slices) selected by `exact_m1`.
// Above 16 rows no single exact kernel pass exists, so a speculative batch must never grow past it. Plain
// multi-slot decode (one row per slot, up to 32) obeys the same rule and runs wider steps as <= 16-row slices.
//
// The rule is shared by the single-slot verify body, the multi-slot step body (verify and plain decode)
// and the DFlash scheduler that sizes each slot's draft.
namespace xe2 {

inline constexpr int kQ4ExactVerifyRows = 16;

// A packed EXL3 head uses complete 128-column Hadamard tiles. Keep the
// physical pitch unchanged. Compacting consecutive rows in place is safe
// when even the second destination ends before the second source starts.
inline int q4_exl3_mtp_cols(const char* raw, int vocab) {
    if (!raw || std::string_view(raw) == "0") return 0;
    const auto end = raw + std::string_view(raw).size();
    int n = 0;
    const auto result = std::from_chars(raw, end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < 128 || n % 128 || n > vocab / 2)
        throw std::invalid_argument("XE_EXL3_MTP_COLS must be 0 or a positive multiple of 128 up to half the vocabulary");
    return n;
}

// Leave the single-slot depth alone. Two K=3 requests fit the eight-row
// fast path even when a lone stream is allowed a longer draft.
inline int q4_mtp_batch_k(const char* raw, int configured) {
    if (!raw) return configured;
    if (raw[0] < '1' || raw[0] > '7' || raw[1] != '\0')
        throw std::invalid_argument("XE_MTP_BATCH_K must be an integer in [1, 7]");
    return configured < raw[0] - '0' ? configured : raw[0] - '0';
}

// Only the active draft head's output is initialized. A shadow head lives on rank 0
// and can be wider than that rank's shard of the target vocabulary.
inline int q4_mtp_logit_count(bool has_shadow, int shadow_rows, int local_vocab, int target_vocab) {
    const int count = has_shadow ? shadow_rows : local_vocab;
    if (target_vocab <= 0 || count <= 0 || count > target_vocab)
        throw std::invalid_argument("Qwen4 MTP logit count outside the target vocabulary");
    return count;
}

// Rows [begin, begin + rows) of a batch that one exact kernel launch covers.
struct Q4RowSlice {
    int begin = 0;
    int rows = 0;
};

// True when a verify batch of `rows` rows must run the exact-M=1 kernel variants.
constexpr bool q4_verify_exact_m1(bool verify, int rows) {
    return verify && rows > 8 && rows <= kQ4ExactVerifyRows;
}

// Plain (non-speculative) multi-slot decode: greedy rows must also equal serial greedy, so a step of 9..32 rows
// takes the same exact path. Rows 1..8 already run the M-invariant small-M kernels.
constexpr bool q4_plain_exact_m1(int rows) {
    return rows > 8;
}

// A batch wider than 16 rows is cut into ceil(rows / 16) near-equal slices of at most 16 rows; each slice runs the
// exact kernels of its own width (1..8 or 9..16 rows). Slice g of `rows` rows (0 <= g < q4_exact_row_slices(rows)).
constexpr int q4_exact_row_slices(int rows) {
    return rows <= 0 ? 0 : (rows + kQ4ExactVerifyRows - 1) / kQ4ExactVerifyRows;
}
constexpr Q4RowSlice q4_exact_row_slice(int rows, int g) {
    const int n = q4_exact_row_slices(rows);
    if (n == 0 || g < 0 || g >= n) return {};
    const int base = rows / n, extra = rows % n;
    return {g * base + (g < extra ? g : extra), base + (g < extra ? 1 : 0)};
}

// Draft tokens each of `drafting_slots` slots may propose so that the whole batch (`slots` committed rows plus
// the drafts) stays within the exact range. `slots` includes slots that do not draft this round.
constexpr int q4_spec_draft_cap(int max_decode_batch, int slots, int drafting_slots) {
    if (drafting_slots <= 0 || slots <= 0) return 0;
    const int budget = max_decode_batch < kQ4ExactVerifyRows ? max_decode_batch : kQ4ExactVerifyRows;
    const int room = budget - slots;
    return room > 0 ? room / drafting_slots : 0;
}

// Classify the original span before shortening either draft. Keep K unchanged
// if a verify would cross into sparse attention, even on just one slot.
constexpr bool q4_mtp_dense_draft(int pos, int proposals, int first_sparse_pos) {
    return proposals > 0 && pos < first_sparse_pos - proposals;
}

// Two dense K=3 drafters share at most six verify rows. The exact row budget
// and request-specific limits still apply.
constexpr int q4_mtp_round_k(int configured_k, int slots, int dense_drafters, bool adaptive) {
    return adaptive && configured_k == 3 && slots == 2 && dense_drafters == 2 ? 2 : configured_k;
}

// Rows the serial engine (`--max-concurrent 1`, no drafter) runs with the decode kernels: the floor of max_decode_batch.
inline constexpr int kQ4SerialDecodeRows = 8;

// Largest M that one step runs with the decode/verify kernels; a larger M runs the prefill kernels. Decode and
// verify steps may use the whole decode batch. A prompt chunk keeps the serial threshold, so the kernels that
// prefill a prompt (and with them the greedy output) do not depend on --max-concurrent or the draft depth, which
// only size max_decode_batch.
constexpr int q4_step_decode_rows(bool decode_step, int max_decode_batch) {
    if (decode_step) return max_decode_batch;
    return max_decode_batch < kQ4SerialDecodeRows ? max_decode_batch : kQ4SerialDecodeRows;
}

}  // namespace xe2
