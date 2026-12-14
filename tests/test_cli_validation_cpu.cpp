// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Fail-closed request and flag validation that no test covered: the sampling-filter contract shared by
// the CLI flags and the HTTP JSON body, the reasoning-effort string parser, and the idle-exit duration
// parser. All three must reject bad input with a message, never clamp it.
//
// Build & run (no GPU, no model):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_cli_validation_cpu.cpp src/tokenizer.cpp -o /tmp/t_cliv
//   /tmp/t_cliv
#include "../src/cli_config.hpp"
#include "../src/proto_common.hpp"
#include "../src/sampling_filter_json.hpp"
#include "../src/sampling_params.hpp"
#include "../src/tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using namespace xe2;

static int g_fail = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

int main() {
    // 1. Per-request sampling filters: every out-of-range value is a 400, never a clamp.
    {
        struct Case { const char* json; bool ok; const char* why; };
        const Case cases[] = {
            {R"({"min_p":0.05})", true, "min_p in range"},
            {R"({"min_p":0})", true, "min_p lower bound is inclusive"},
            {R"({"min_p":1})", true, "min_p upper bound is inclusive"},
            {R"({"min_p":1.5})", false, "min_p above 1"},
            {R"({"min_p":-0.1})", false, "min_p below 0"},
            {R"({"presence_penalty":-2})", true, "presence_penalty -2 is inclusive"},
            {R"({"presence_penalty":2.01})", false, "presence_penalty above 2"},
            {R"({"frequency_penalty":-2.5})", false, "frequency_penalty below -2"},
            {R"({"repetition_penalty":1.1})", true, "repetition_penalty 1.1"},
            {R"({"repetition_penalty":10})", true, "repetition_penalty 10 is inclusive"},
            {R"({"repetition_penalty":10.5})", false, "repetition_penalty above 10"},
            {R"({"repetition_penalty":0})", false, "repetition_penalty 0 would divide by zero"},
            // (0, 1e-45) passes a double > 0 test but rounds to 0.0f, which is the same divide by zero.
            {R"({"repetition_penalty":1e-50})", false, "repetition_penalty that underflows to 0.0f"},
            {R"({"min_p":"0.5"})", false, "a string is not a number"},
            {R"({"min_p":true})", false, "a bool is not a number"},
            {R"({"min_p":null})", true, "null means unset, not 0"},
            {R"({})", true, "absent means default"},
            {R"({"min_p":1e400})", false, "infinity is not finite"},
            {R"({"penalty_last_n":64})", true, "a positive integer selects a recent history"},
            {R"({"penalty_last_n":0})", true, "zero selects the entire response"},
            {R"({"penalty_last_n":null})", true, "null inherits the default penalty window"},
            {R"({"penalty_last_n":-1})", false, "negative penalty windows are invalid"},
            {R"({"penalty_last_n":64.5})", false, "fractional penalty windows are invalid"},
            {R"({"penalty_last_n":"64"})", false, "string penalty windows are invalid"},
            {R"({"penalty_last_n":true})", false, "boolean penalty windows are invalid"},
            {R"({"penalty_last_n":1e400})", false, "infinite penalty windows are invalid"},
            {R"({"penalty_last_n":2147483648})", false, "a penalty window must fit in an int"},
        };
        for (const auto& c : cases) {
            SamplingParams p;
            std::string err;
            const JsonVal body = JsonParser::parse(c.json);
            const bool ok = parse_sampling_filters(body, p, err);
            check(ok == c.ok, c.why);
            check(c.ok ? err.empty() : !err.empty(), "an error message is set exactly when parsing fails");
        }
        // 2. The error names the field and its interval: the client has to know what to fix.
        SamplingParams p;
        std::string err;
        check(!parse_sampling_filters(JsonParser::parse(R"({"repetition_penalty":0})"), p, err) &&
                  err.find("repetition_penalty") != std::string::npos && err.find("(0, 10]") != std::string::npos,
              "out-of-range error names the field and its interval");
        // 3. An accepted value reaches the field it names, and only that field.
        SamplingParams applied;
        check(parse_sampling_filters(JsonParser::parse(R"({"presence_penalty":1.5})"), applied, err) &&
                  applied.presence_penalty == 1.5f && applied.frequency_penalty == 0.0f &&
                  applied.repetition_penalty == 1.0f && applied.min_p == 0.0f,
              "an accepted filter sets its own field and leaves the others alone");
        applied.penalty_last_n = 64;
        check(parse_sampling_filters(JsonParser::parse(R"({"penalty_last_n":null})"), applied, err) &&
                  applied.penalty_last_n == 64, "null preserves the server's penalty window");
        check(parse_sampling_filters(JsonParser::parse(R"({"penalty_last_n":0})"), applied, err) &&
                  applied.penalty_last_n == 0, "an explicit zero overrides a positive server penalty window");
    }

    // 4. CLI flags and JSON keys are the same knob. `--repetition-penalty` on the CLI and
    //    "repetition_penalty" in the body must resolve to one SamplingParams field, and the flag must be
    //    a known Number option for cli_value(), or --config rejects it as Unknown.
    for (const auto& option : sampling_filter_options) {
        const auto* by_flag = sampling_filter_for_flag(option.flag);
        check(by_flag == &option, "sampling_filter_for_flag() finds the option it belongs to");
        std::string dashed = option.json_name;
        for (char& c : dashed) if (c == '_') c = '-';
        check(std::string(option.flag) == "--" + dashed, "CLI flag is --<json_name with dashes>");
        check(cli_value(dashed) == CliValue::Number, "the filter is a Number option for --config");
    }
    check(sampling_filter_for_flag("--min_p") == nullptr, "an underscore spelling is not a CLI flag");
    check(sampling_filter_for_flag("--min-p-extra") == nullptr, "an unknown flag does not resolve to a filter");
    check(cli_value("penalty-last-n") == CliValue::Integer, "the penalty window is an integer option for --config");

    // 5. Reasoning effort: the tier strings users type, and the aliases must not silently pick a tier.
    {
        struct Case { const char* raw; bool ok; ThinkEffort want; };
        const Case cases[] = {
            {"off", true, ThinkEffort::Off},      {"none", true, ThinkEffort::Off},
            {"disabled", true, ThinkEffort::Off}, {"0", true, ThinkEffort::Off},
            {"false", true, ThinkEffort::Off},    {"low", true, ThinkEffort::Low},
            {"minimal", true, ThinkEffort::Low},  {"medium", true, ThinkEffort::High},
            {"high", true, ThinkEffort::High},    {"xhigh", true, ThinkEffort::XHigh},
            {"max", true, ThinkEffort::XHigh},    {"ultra", true, ThinkEffort::XHigh},
            {"  HIGH ", true, ThinkEffort::High}, {"High", true, ThinkEffort::High},
        };
        for (const auto& c : cases) {
            ThinkEffort e = ThinkEffort::XHigh;
            const bool ok = parse_think_effort_str(c.raw, e);
            check(ok == c.ok, "reasoning-effort tier is accepted");
            if (ok) check(e == c.want, "reasoning-effort tier maps to the documented level");
        }
        for (const char* bad : {"high-ish", "hi", "", "xhigh2", "1", "true", "medium-high"}) {
            ThinkEffort e = ThinkEffort::Low;
            check(!parse_think_effort_str(bad, e), "an unknown reasoning-effort string is rejected");
        }
        // Every accepted tier round-trips through its canonical name.
        for (ThinkEffort e : {ThinkEffort::Off, ThinkEffort::Low, ThinkEffort::High, ThinkEffort::XHigh}) {
            ThinkEffort back = ThinkEffort::High;
            check(parse_think_effort_str(think_effort_name(e), back) && back == e,
                  "think_effort_name() round-trips through parse_think_effort_str()");
        }
    }

    // 6. --idle-exit duration: numeric seconds, suffixed segments, and the off switches.
    {
        auto dur = [](const std::string& raw, double want, bool ok_want, const char* why) {
            double got = -1.0;
            std::string err;
            const bool ok = proto::parse_duration_seconds(raw, got, err);
            check(ok == ok_want, why);
            if (ok && ok_want) check(std::fabs(got - want) < 1e-6, "duration parses to the expected seconds");
        };
        dur("900", 900.0, true, "plain seconds");
        dur("0", 0.0, true, "0 means never");
        dur("off", 0.0, true, "off means never");
        dur("never", 0.0, true, "never means never");
        dur("30s", 30.0, true, "seconds suffix");
        dur("15m", 900.0, true, "minutes suffix");
        dur("1h30m", 5400.0, true, "compound suffix");
        dur("2d", 172800.0, true, "days suffix");
        dur(" 15M ", 900.0, true, "case and whitespace are ignored");
        dur("-5", 0.0, false, "a negative duration is rejected");
        dur("15x", 0.0, false, "an unknown unit is rejected");
        dur("m15", 0.0, false, "a unit with no number is rejected");
        dur("", 0.0, false, "an empty duration is rejected");
        dur("1h30", 0.0, false, "a trailing number with no unit is rejected");
    }

    check(cli_value("log-requests") == CliValue::Flag, "log-requests is a boolean flag, so --config accepts it");
    check(cli_value("default-max-tokens") == CliValue::Integer,
          "default-max-tokens is registered as an Integer option for --config");

    if (g_fail) {
        std::fprintf(stderr, "\n%d CHECK(S) FAILED\n", g_fail);
        return 1;
    }
    std::printf("\nALL CLI VALIDATION CHECKS PASSED!\n");
    return 0;
}
