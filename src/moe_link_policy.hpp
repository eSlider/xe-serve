// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace xe2 {

// Learn from completed full batches only. Do not issue probe reads or change
// the size of the staging buffers. Smaller decode batches keep their default.
class MoeReadPolicy {
public:
    static constexpr size_t default_stripe = 2u << 20;
    static constexpr size_t small_stripe = 256u << 10;

    size_t stripe() const {
        if (samples_ == rounds * 2) return selected_;
        // Alternate the order within pairs so neither arm always gets lane zero.
        return ((samples_ ^ (samples_ >> 1)) & 1) ? small_stripe : default_stripe;
    }

    void observe(size_t bytes, double milliseconds) {
        if (samples_ == rounds * 2 || !bytes || !std::isfinite(milliseconds) || milliseconds <= 0) return;
        const double rate = bytes / milliseconds;
        if (!std::isfinite(rate)) return;
        auto& rates = stripe() == default_stripe ? baseline_ : trial_;
        rates[samples_ / 2] = rate;
        if (++samples_ != rounds * 2) return;
        std::sort(baseline_.begin(), baseline_.end());
        std::sort(trial_.begin(), trial_.end());
        if (trial_[rounds / 2] > baseline_[rounds / 2] * 1.05) selected_ = small_stripe;
    }

private:
    static constexpr int rounds = 7;
    int samples_ = 0;
    size_t selected_ = default_stripe;
    std::array<double, rounds> baseline_{}, trial_{};
};

}  // namespace xe2
