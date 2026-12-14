// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"
#include "sampling_params.hpp"

namespace xe2 {

inline bool parse_sampling_filters(const JsonVal& body, SamplingParams& params, std::string& error) {
    for (const auto& option : sampling_filter_options) {
        if (!body.has(option.json_name)) continue;
        const auto& value = body.at(option.json_name);
        if (value.type == JsonVal::Null) continue;
        if (value.type != JsonVal::Number || !option.accepts(value.as_double())) {
            error = std::string(option.json_name) + " must be a finite number in " + option.interval;
            return false;
        }
        params.*option.field = static_cast<float>(value.as_double());
    }
    if (body.has("penalty_last_n")) {
        const auto& value = body.at("penalty_last_n");
        if (value.type == JsonVal::Null) return true;
        if (value.type != JsonVal::Number || !value.is_int || value.i64 < 0 ||
            value.i64 > std::numeric_limits<int>::max()) {
            error = "penalty_last_n must be a nonnegative integer";
            return false;
        }
        params.penalty_last_n = static_cast<int>(value.i64);
    }
    return true;
}

} // namespace xe2
