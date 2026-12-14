// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression for Unicode General_Category=Number pretokenization (Issue #130).
// Includes tokenizer.cpp directly so the anonymous-namespace reference matchers are testable without a GPU.
#include "../src/tokenizer.cpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_failed = 0;
static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}
static bool pieces(const std::string& in, std::vector<std::string_view> want) {
    return pretokenize_qwen2(in) == want;
}
int main() {
    check("ASCII digits and reported Nl/No codepoints are numbers",
          is_unicode_number('3') && is_unicode_number(0x2163) && is_unicode_number(0x216B) &&
          is_unicode_number(0x00BD) && is_unicode_number(0x2460) && is_unicode_number(0x00B2));
    check("letters and punctuation are not numbers",
          !is_unicode_number('m') && !is_unicode_number('+') && !is_unicode_number(0x0301));
    check("leading spaces split before roman numerals",
          pieces(" \u2163", {" ", "\u2163"}) && pieces(" \u216B", {" ", "\u216B"}));
    check("leading spaces split before fractions and circled numbers",
          pieces(" \u00BD", {" ", "\u00BD"}) && pieces(" \u2460", {" ", "\u2460"}));
    check("mixed digit and fraction runs split per Qwen number regex",
          pieces("3\u00BD", {"3", "\u00BD"}));
    check("superscript numbers split after letters",
          pieces("m\u00B2", {"m", "\u00B2"}));
    std::printf("%s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
