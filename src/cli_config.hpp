// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "json_mini.hpp"

#include <algorithm>
#include <fstream>
#include <set>
#include <string_view>

namespace xe2 {

enum class CliValue { Unknown, Flag, String, Integer, Number, Chat, OptionalString };

inline CliValue cli_value(std::string_view flag) {
    constexpr std::string_view strings[]{
        "cors-origin", "host", "served-model-name", "model", "kernels", "devices",
        "dflash2", "dflash2-lmhead", "dflash-vocab-map",
        "ngram-table", "ngram-residency", "kv-dtype", "kv-quant", "prompt-ids", "prompt-file",
        "prompt", "system", "dump-logits", "api-key", "idle-exit", "reasoning-effort", "moe-cache-slots", "moe-cache-policy", "moe-host-gb", "moe-kv-lend", "moe-hot-profile", "pp-split",
        "vision-residency", "prefix-cache-nvme-dir", "exl3-prefill-dtype"
    };
    // Switches that take an optional value: a bare `--dflash` / `--vision` / `--loop`, or one followed by a path.
    constexpr std::string_view optional_strings[]{"dflash", "dflash-model", "vision", "loop", "loop-adapter"};
    constexpr std::string_view integers[]{
        "port", "device", "tp", "pp", "max-concurrent", "max-seq", "max-tokens", "default-max-tokens", "suffix-draft",
        "dspark", "dflash-k", "draft-k", "ngram-cache-mb", "mtp-k", "bench-depth",
        "prefill-chunk", "prefix-cache-mb", "prefix-cache-nvme-gb", "top-k", "seed", "max-body-mb", "sse-keep-alive-interval", "loop-depth",
        "decode-steps-per-prefill", "thinking-token-budget", "penalty-last-n"
    };
    constexpr std::string_view numbers[]{"temp", "top-p", "min-p", "presence-penalty", "frequency-penalty", "repetition-penalty", "vram-cap"};
    constexpr std::string_view flags[]{
        "serve", "repl", "verify-w4a8", "dpas-m1", "bf16-head", "bf16-hc", "bf16-lmh",
        "no-bf16-hc", "no-bf16-lmh", "prefix-cache", "no-prefix-cache", "update-check",
        "no-update-check", "think", "no-think", "greedy", "no-greedy", "no-graph",
        "force-spirv", "stop-on-eos", "no-mtp", "no-vision", "print-tokens", "log-requests"
    };
    if (flag == "chat") return CliValue::Chat;
    if (std::ranges::find(optional_strings, flag) != std::end(optional_strings)) return CliValue::OptionalString;
    if (std::ranges::find(strings, flag) != std::end(strings)) return CliValue::String;
    if (std::ranges::find(integers, flag) != std::end(integers)) return CliValue::Integer;
    if (std::ranges::find(numbers, flag) != std::end(numbers)) return CliValue::Number;
    if (std::ranges::find(flags, flag) != std::end(flags)) return CliValue::Flag;
    return CliValue::Unknown;
}

inline std::string cli_option_group(std::string_view flag) {
    if (flag == "dflash-model") return "dflash";
    if (flag == "loop-adapter") return "loop";
    if (flag == "no-vision") return "vision";
    if (flag == "no-prefix-cache" || flag == "prefix-cache") return "prefix-cache-state";
    if (flag == "temp" || flag == "greedy" || flag == "no-greedy") return "temperature";
    if (flag == "prompt" || flag == "prompt-ids" || flag == "prompt-file" || flag == "chat" || flag == "repl") return "prompt";
    for (const char* positive : {"think", "update-check", "bf16-hc", "bf16-lmh"})
        if (flag == std::string("no-") + positive) return positive;
    return std::string(flag);
}

inline bool cli_chat_has_text(std::string_view next) {
    return !next.empty() && !next.starts_with("--") && next != "-h" && next != "-V";
}

inline std::vector<std::string> merge_cli_config(int argc, char** argv) {
    std::vector<std::string> command, explicit_args;
    std::set<std::string> selected;
    std::string path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (command.empty() && explicit_args.empty() && (arg == "serve" || arg == "repl")) {
            command.push_back(arg);
            selected.insert("prompt");
            if (arg == "repl") selected.insert("serve");
            continue;
        }
        if (arg == "--config") {
            if (!path.empty() || i + 1 >= argc || std::string_view(argv[i + 1]).starts_with("--"))
                throw std::invalid_argument("Provide one --config <file.json>");
            path = argv[++i];
            if (path.empty()) throw std::invalid_argument("Missing --config path");
            continue;
        }
        explicit_args.push_back(arg);
        if (!arg.starts_with("--")) continue;
        const auto flag = std::string_view(arg).substr(2);
        selected.insert(cli_option_group(flag));
        if (flag == "prefix-cache-mb") selected.insert("prefix-cache-state");
        if (flag == "repl") selected.insert("serve");
        if (flag == "serve") selected.insert("prompt");
        const auto type = cli_value(flag);
        if (i + 1 < argc && (type == CliValue::String || type == CliValue::Integer || type == CliValue::Number ||
                             ((type == CliValue::Chat || type == CliValue::OptionalString) &&
                              cli_chat_has_text(argv[i + 1]))))
            explicit_args.emplace_back(argv[++i]);
    }

    std::vector<std::string> merged{argv[0]};
    merged.insert(merged.end(), command.begin(), command.end());
    if (!path.empty()) {
        std::ifstream in(path);
        if (!in) throw std::invalid_argument("Cannot open CLI config " + path);
        const std::string text((std::istreambuf_iterator<char>(in)), {});
        JsonVal root;
        if (!JsonParser::try_parse_strict(text, root) || root.type != JsonVal::Object)
            throw std::invalid_argument("CLI config must contain one JSON object");

        std::set<std::string> seen;
        for (const auto& [key, val] : root.obj) {
            std::string flag = key;
            if (flag.starts_with("--")) flag.erase(0, 2);
            std::ranges::replace(flag, '_', '-');
            if (flag == "enable-thinking") flag = "think";
            if (!seen.insert(cli_option_group(flag)).second)
                throw std::invalid_argument("Duplicate CLI config option " + key);
            const auto type = cli_value(flag);
            std::string value;
            std::string option = "--" + flag;
            bool emit_flag = true;
            bool emit_value = true;
            const auto wrong_type = [&] { throw std::invalid_argument("Invalid CLI config value for " + key); };
            switch (type) {
                case CliValue::Unknown: throw std::invalid_argument("Unknown CLI config option " + key);
                case CliValue::Flag:
                    if (val.type != JsonVal::Bool) wrong_type();
                    emit_value = false;
                    if (!val.b) {
                        if (flag == "think" || flag == "prefix-cache" || flag == "update-check" ||
                            flag == "greedy" || flag == "bf16-hc" || flag == "bf16-lmh") option = "--no-" + flag;
                        else if (flag == "bf16-head") {
                            if (!selected.contains("bf16-hc")) merged.push_back("--no-bf16-hc");
                            if (!selected.contains("bf16-lmh")) merged.push_back("--no-bf16-lmh");
                            emit_flag = false;
                        } else if (flag.starts_with("no-") && cli_value(flag.substr(3)) == CliValue::Flag) {
                            option = "--" + flag.substr(3);
                        } else emit_flag = false;
                    }
                    break;
                case CliValue::Chat:
                    if (val.type == JsonVal::Bool) {
                        emit_flag = val.b;
                        // Expand the optional-argument mode into a dedicated switch.
                        option = "--repl";
                        emit_value = false;
                        break;
                    }
                    [[fallthrough]];
                case CliValue::OptionalString:
                    if (val.type == JsonVal::Bool) {
                        emit_value = false;
                        if (!val.b && flag == "vision") option = "--no-vision";
                        else emit_flag = val.b;
                        break;
                    }
                    [[fallthrough]];
                case CliValue::String:
                    if (val.type != JsonVal::String) wrong_type();
                    value = val.str;
                    break;
                case CliValue::Integer:
                    if (flag == "pp" && val.type == JsonVal::String && val.str == "auto") { value = "auto"; break; }   // --pp N|auto
                    if (val.type != JsonVal::Number || !val.is_int || !std::isfinite(val.num)) wrong_type();
                    value = std::to_string(val.i64);
                    break;
                case CliValue::Number:
                    if (val.type != JsonVal::Number || !std::isfinite(val.num)) wrong_type();
                    value = json_stringify(val);
                    break;
            }
            if (!emit_flag || selected.contains(cli_option_group(flag))) continue;
            merged.push_back(option);
            if (emit_value) merged.push_back(value);
        }
    }
    merged.insert(merged.end(), explicit_args.begin(), explicit_args.end());
    return merged;
}

} // namespace xe2
