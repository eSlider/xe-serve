// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/moe_link_policy.hpp"

#include <cassert>
#include <limits>

using xe2::MoeReadPolicy;

int main() {
    for (double ratio : {0.5, 1.0, 1.03, 1.1}) {
        MoeReadPolicy policy;
        policy.observe(42, std::numeric_limits<double>::quiet_NaN());
        policy.observe(42, 0);
        policy.observe(0, 1);
        assert(policy.stripe() == MoeReadPolicy::default_stripe);
        int small = 0;
        for (int i = 0; i < 14; ++i) {
            const bool trial = policy.stripe() == MoeReadPolicy::small_stripe;
            small += trial;
            const size_t bytes = (i % 3 + 1) * 1048576;
            const double ms = bytes / 1e6 / (trial ? ratio : 1.0);
            policy.observe(bytes, i == 1 ? 1000 : ms);
        }
        assert(small == 7);
        for (int i = 0; i < 32; ++i) {
            assert(policy.stripe() == (ratio > 1.05 ? MoeReadPolicy::small_stripe : MoeReadPolicy::default_stripe));
            policy.observe(1, 100);
        }
    }
}
