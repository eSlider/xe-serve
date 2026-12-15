// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xe2 {

struct SamplingParams {
    float temperature = 0.0f; // 0.0 => greedy argmax (exactness checks only)
    float top_p = 1.0f;       // HTTP [0, 1] (0 keeps the best token), CLI (0, 1]
    int   top_k = 0;          // 0 => disabled
    uint64_t seed = 42;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int penalty_last_n = 64; // default 64 (matches llama.cpp; 0 uses entire generated response for presence/frequency penalties)
    float repetition_penalty = 1.0f;
    int logprob_top = -1; // negative disables reporting, including for greedy decoding
    // Server-internal hard veto (not a client sampling knob): currently the reasoning close token
    // after a prompt that already closed reasoning. CPU selection must treat it as -inf.
    int suppressed_token_id = -1;

    bool reports_logprobs() const { return logprob_top >= 0; }
    bool has_penalties() const {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f;
    }
    bool needs_cpu_selection() const { return temperature > 0.0f || has_penalties() || reports_logprobs(); }
    bool uses_gpu_topk() const {
        return temperature > 0.0f && !has_penalties() && !reports_logprobs() && top_k > 0 && top_k <= 64;
    }
};

class TokenPenaltyState {
    std::unordered_map<int, int> gen_counts_;
    std::unordered_set<int> repetition_seen_; // prompt plus generated tokens evicted from recent_
    std::vector<int> recent_; // ring allocated only for windowed presence/frequency penalties
    size_t oldest_recent_ = 0;

public:
    void seed_prompt(const std::vector<int>& prompt) {
        repetition_seen_.clear();
        repetition_seen_.insert(prompt.begin(), prompt.end());
    }
    void push_generated(int token) { ++gen_counts_[token]; }
    void pop_generated(int token) {
        auto it = gen_counts_.find(token);
        if (it != gen_counts_.end() && --it->second == 0) gen_counts_.erase(it);
    }
    void push_generated(int token, const SamplingParams& p) {
        push_generated(token);
        if (p.penalty_last_n <= 0 || (p.frequency_penalty == 0.0f && p.presence_penalty == 0.0f)) return;
        if (recent_.size() < static_cast<size_t>(p.penalty_last_n)) {
            recent_.push_back(token);
            return;
        }
        const int evicted = recent_[oldest_recent_];
        if (p.repetition_penalty != 1.0f) repetition_seen_.insert(evicted);
        pop_generated(evicted);
        recent_[oldest_recent_] = token;
        if (++oldest_recent_ == recent_.size()) oldest_recent_ = 0;
    }
    void apply_to_logits(float* logits, int vocab, const SamplingParams& p) const {
        const auto adjust = [&](int token, int count) {
            if (token < 0 || token >= vocab || !std::isfinite(logits[token])) return;
            double v = logits[token];
            v = v > 0.0 ? v / p.repetition_penalty : v * p.repetition_penalty;
            if (count > 0) v -= p.presence_penalty + (double)p.frequency_penalty * count;
            constexpr double limit = std::numeric_limits<float>::max();
            logits[token] = (float)std::clamp(v, -limit, limit);
        };
        for (const auto& [token, count] : gen_counts_) adjust(token, count);
        if (p.repetition_penalty != 1.0f) {
            for (int token : repetition_seen_) {
                if (!gen_counts_.contains(token)) adjust(token, 0);
            }
        }
    }
};

struct SamplingFilterOption {
    const char* json_name;
    std::string_view flag;
    float SamplingParams::* field;
    double minimum;
    double maximum;
    bool exclusive_min;
    const char* interval;

    bool accepts(double value) const {
        return std::isfinite(value) && value >= minimum && value <= maximum &&
               (!exclusive_min || static_cast<float>(value) > minimum);
    }
};

inline constexpr std::array sampling_filter_options{
    SamplingFilterOption{"min_p", "--min-p", &SamplingParams::min_p, 0, 1, false, "[0, 1]"},
    SamplingFilterOption{"presence_penalty", "--presence-penalty", &SamplingParams::presence_penalty, -2, 2, false, "[-2, 2]"},
    SamplingFilterOption{"frequency_penalty", "--frequency-penalty", &SamplingParams::frequency_penalty, -2, 2, false, "[-2, 2]"},
    SamplingFilterOption{"repetition_penalty", "--repetition-penalty", &SamplingParams::repetition_penalty, 0, 10, true, "(0, 10]"},
};

inline const SamplingFilterOption* sampling_filter_for_flag(std::string_view flag) {
    const auto it = std::ranges::find(sampling_filter_options, flag, &SamplingFilterOption::flag);
    return it == sampling_filter_options.end() ? nullptr : &*it;
}

inline void copy_sampling_filters(const SamplingParams& from, SamplingParams& to) {
    for (const auto& option : sampling_filter_options) to.*option.field = from.*option.field;
    to.penalty_last_n = from.penalty_last_n;
}

} // namespace xe2
