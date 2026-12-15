// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "env_num.hpp"

#include <cstdlib>
#include <cstring>

namespace xe2 {

// Boolean environment switch: unset, "" and an explicit off spelling (0/false/no/off) are off;
// 1/true/yes/on are on; any other value stops startup (see env_num.hpp). The previous form treated every
// string except a literal "0" as on, so `XE_NO_MTP=off`, `XE_NO_MTP=false` and `XE_NO_MTP= ` all enabled
// the feature they were meant to disable.
inline bool env_flag_on(const char* name) {
    return env_bool(name);
}

// Boolean environment switch that defaults to ON when unset/empty.
// Explicit 0/false/no/off disables it; other invalid values fail closed.
inline bool env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return env_bool(name);
}

} // namespace xe2
