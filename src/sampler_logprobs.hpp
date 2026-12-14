// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace xe2 {

struct TokenLogprobInfo {
    int token = -1;
    double logprob = 0.0;
    std::vector<std::pair<int, double>> top;
};

// Report the model's original distribution. Temperature, top-k and top-p
// affect the choice, but must not change its likelihood or the alternatives.
inline void set_token_logprobs(TokenLogprobInfo& report, int token, int top_n,
                               const float* logits, int vocab_size) {
    constexpr double neg_inf = -std::numeric_limits<double>::infinity();
    report.token = token;
    report.logprob = neg_inf;
    report.top.clear();
    float maximum = -std::numeric_limits<float>::infinity();
    for (int id = 0; id < vocab_size; ++id) {
        if (std::isfinite(logits[id])) maximum = std::max(maximum, logits[id]);
    }
    if (!std::isfinite(maximum)) return;

    double total = 0.0;
    for (int id = 0; id < vocab_size; ++id) {
        if (!std::isfinite(logits[id])) continue;
        const double shifted = static_cast<double>(logits[id]) - maximum;
        // exp(-40) ~= 4.2e-18 < DBL_EPSILON contributes 0.0 to total >= 1.0.
        if (shifted > -40.0) total += std::exp(shifted);
        if (id == token) report.logprob = shifted;
        if (top_n <= 0) continue;
        const auto capacity = static_cast<size_t>(top_n);
        // IDs are visited in ascending order, so an equal logit never displaces a lower ID.
        if (report.top.size() == capacity && shifted <= report.top.back().second) continue;
        const auto before = std::upper_bound(report.top.begin(), report.top.end(), shifted,
            [](double score, const auto& candidate) { return score > candidate.second; });
        const size_t index = before - report.top.begin();
        if (report.top.size() == capacity) report.top.pop_back();
        report.top.insert(report.top.begin() + index, {id, shifted});
    }

    const double log_total = std::log(total);
    report.logprob -= log_total;
    for (auto& alternative : report.top) alternative.second -= log_total;
}

} // namespace xe2
