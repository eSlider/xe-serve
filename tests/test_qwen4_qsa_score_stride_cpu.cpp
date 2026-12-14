// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// c++ -std=c++20 -Isrc tests/test_qwen4_qsa_score_stride_cpu.cpp -o /tmp/qsa-score-test && /tmp/qsa-score-test
// Chunk-specific prefill strides (the issue #65 replay case) are covered by tests/test_host_pipeline_cpu.cpp.
#include "qwen4_qsa_score_stride.hpp"

using xe2::qwen4_qsa_score_stride;

constexpr int max_seq = 1048576;
constexpr int ratio = 4;

// Each sparse bucket's stride covers its last position, capped by --max-seq.
static_assert(qwen4_qsa_score_stride(2, max_seq, ratio) == 8192 / ratio);
static_assert(qwen4_qsa_score_stride(3, max_seq, ratio) == 32768 / ratio);
static_assert(qwen4_qsa_score_stride(4, max_seq, ratio) == 65536 / ratio);
static_assert(qwen4_qsa_score_stride(5, max_seq, ratio) == max_seq / ratio);
static_assert(qwen4_qsa_score_stride(5, 800001, ratio) == 200001);
static_assert(qwen4_qsa_score_stride(5, max_seq, ratio) >= (799101 / 2048 * 2048) / ratio);

// --max-seq above one million tokens: the deepest bucket must still cover every compressed row.
static_assert(qwen4_qsa_score_stride(5, 2097152, ratio) == 2097152 / ratio);
static_assert(qwen4_qsa_score_stride(5, 1500000, ratio) == 375000);
static_assert(qwen4_qsa_score_stride(5, max_seq, 8) == max_seq / 8);

// The sparse buckets follow the compress ratio: a bucket's stride covers the groups of its last position. A fixed
// 2048 / 8192 / 16384 was only right at ratio 4 and left half of the groups unscored at ratio 2.
static_assert(qwen4_qsa_score_stride(2, max_seq, 2) == 8192 / 2);
static_assert(qwen4_qsa_score_stride(3, max_seq, 2) == 32768 / 2);
static_assert(qwen4_qsa_score_stride(4, max_seq, 2) == 65536 / 2);
static_assert(qwen4_qsa_score_stride(2, max_seq, 8) == 8192 / 8);
static_assert(qwen4_qsa_score_stride(3, max_seq, 8) == 32768 / 8);
static_assert(qwen4_qsa_score_stride(4, max_seq, 8) == 65536 / 8);
// A ratio that does not divide the bucket end rounds up to the next 64 groups.
static_assert(qwen4_qsa_score_stride(2, max_seq, 3) == 2752 && 2752 >= 8192 / 3 && 2752 % 64 == 0);
// --max-seq still clamps every bucket.
static_assert(qwen4_qsa_score_stride(4, 16384, 2) == 8192);

// Dense/sparse boundary: the first position with more complete groups than the selection holds.
using xe2::Q4QsaIndexGeometry;
static_assert(Q4QsaIndexGeometry{4, 2048}.first_sparse_pos() == 2051);
static_assert(Q4QsaIndexGeometry{2, 2048}.first_sparse_pos() == 2049);
static_assert(Q4QsaIndexGeometry{8, 2048}.first_sparse_pos() == 2055);
static_assert(Q4QsaIndexGeometry{4, 2048}.groups_at(2050) == 512 && Q4QsaIndexGeometry{4, 2048}.groups_at(2051) == 513);
static_assert(Q4QsaIndexGeometry{4, 2048}.kernels_support());
static_assert(!Q4QsaIndexGeometry{2, 2048}.kernels_support() && !Q4QsaIndexGeometry{8, 2048}.kernels_support());
static_assert(!Q4QsaIndexGeometry{4, 1024}.kernels_support());

// Include the committed token at pos. Only a dense-to-sparse crossing
// shortens the draft, regardless of the configured index geometry.
constexpr bool check_verify_boundary(Q4QsaIndexGeometry idx, int first) {
    for (int pos = first - 16; pos <= first + 1; ++pos) {
        for (int k = 0; k <= 15; ++k) {
            const int n = idx.cap_verify_draft(pos, k);
            if (idx.cap_verify_rows(pos, k + 1) != n + 1) return false;
            if (n < 0 || n > k) return false;
            if ((pos < first) != (pos + n < first)) return false;
            if (n < k && pos + n != first - 1) return false;
        }
    }
    return true;
}
static_assert(check_verify_boundary({4, 2048}, 2051));
static_assert(check_verify_boundary({2, 2048}, 2049));
static_assert(Q4QsaIndexGeometry{4, 2048}.cap_verify_draft(127, 3) == 3);
static_assert(Q4QsaIndexGeometry{4, 2048}.cap_verify_draft(8191, 7) == 7);

int main() {}
