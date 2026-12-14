// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/cli_config.hpp"
#include "../src/cli_repl.hpp"
#include "../src/qwen4_prefill_checkpoint.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

using namespace xe2;

static std::vector<std::string> merge(std::vector<std::string> args) {
    std::vector<char*> raw;
    for (auto& arg : args) raw.push_back(arg.data());
    return merge_cli_config((int)raw.size(), raw.data());
}

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-cli-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    auto config = (dir / "options.json").string();
    std::ofstream(config) << R"({
        "max_tokens": 44, "model": "/model", "prefix_cache": false,
        "enable_thinking": false, "bf16_hc": true, "greedy": true
    })";
    auto args = merge({"exe", "repl", "--config", config, "--max-tokens", "24", "--think",
                       "--prefix-cache-mb", "64", "--temp", "0.5"});
    assert((args == std::vector<std::string>{"exe", "repl", "--bf16-hc", "--model", "/model",
            "--max-tokens", "24", "--think", "--prefix-cache-mb", "64", "--temp", "0.5"}));
    assert((merge({"exe", "--config", config, "repl", "--max-tokens", "24", "--think",
                    "--prefix-cache-mb", "64", "--temp", "0.5"}) == args));
    std::ofstream(config) << R"({"chat":true,"max_tokens":5})";
    args = merge({"exe", "--config", config});
    assert((args == std::vector<std::string>{"exe", "--repl", "--max-tokens", "5"}));
    // --moe-cache-slots takes <N|auto|off> as one value; a JSON config must spell it as a string.
    std::ofstream(config) << R"({"moe_cache_slots":"auto","vram_cap":9.5})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--moe-cache-slots", "auto", "--vram-cap", "9.5"}));
    assert((merge({"exe", "--config", config, "--moe-cache-slots", "128"}) ==
            std::vector<std::string>{"exe", "--vram-cap", "9.5", "--moe-cache-slots", "128"}));
    assert((merge({"exe", "--moe-cache-slots", "off", "--prompt", "hi"}) ==
            std::vector<std::string>{"exe", "--moe-cache-slots", "off", "--prompt", "hi"}));
    // --pp takes an integer or the word auto; --devices takes csv or all.
    std::ofstream(config) << R"({"pp":2,"devices":"0,1"})";
    assert((merge({"exe", "--config", config}) == std::vector<std::string>{"exe", "--devices", "0,1", "--pp", "2"}));
    std::ofstream(config) << R"({"pp":"auto","devices":"all"})";
    assert((merge({"exe", "--config", config}) == std::vector<std::string>{"exe", "--devices", "all", "--pp", "auto"}));
    assert((merge({"exe", "--config", config, "--pp", "3"}) == std::vector<std::string>{"exe", "--devices", "all", "--pp", "3"}));
    std::ofstream(config) << R"({"pp":"fast"})";
    {
        bool rejected = false;
        try { merge({"exe", "--config", config}); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    std::ofstream(config) << R"({"kv_quant":"int8"})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--kv-quant", "int8"}));
    assert((merge({"exe", "--config", config, "--kv-quant", "bf16"}) ==
            std::vector<std::string>{"exe", "--kv-quant", "bf16"}));
    std::ofstream(config) << R"({"moe_cache_slots":128})";
    {
        bool rejected = false;
        try { merge({"exe", "--config", config}); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    // --moe-cache-policy (global|per-layer|rrip) and --moe-host-gb (<GiB|auto>) take one value each; a JSON config spells
    // --moe-host-gb as a string, like --moe-cache-slots.
    std::ofstream(config) << R"({"moe_cache_slots":"auto","moe_cache_policy":"per-layer","moe_host_gb":"4.5"})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--moe-cache-policy", "per-layer", "--moe-cache-slots", "auto", "--moe-host-gb", "4.5"}));
    assert((merge({"exe", "--config", config, "--moe-cache-policy", "global", "--moe-host-gb", "auto"}) ==
            std::vector<std::string>{"exe", "--moe-cache-slots", "auto", "--moe-cache-policy", "global", "--moe-host-gb", "auto"}));
    assert((merge({"exe", "--moe-cache-policy", "global", "--moe-host-gb", "8", "--prompt", "hi"}) ==
            std::vector<std::string>{"exe", "--moe-cache-policy", "global", "--moe-host-gb", "8", "--prompt", "hi"}));
    // --decode-steps-per-prefill <1..64> is an integer option: a JSON config spells it as a number, the CLI overrides it,
    // and a config that spells it as a string or a fraction is rejected like every other integer option.
    std::ofstream(config) << R"({"decode_steps_per_prefill":4,"max_concurrent":3})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--decode-steps-per-prefill", "4", "--max-concurrent", "3"}));
    assert((merge({"exe", "--config", config, "--decode-steps-per-prefill", "16"}) ==
            std::vector<std::string>{"exe", "--max-concurrent", "3", "--decode-steps-per-prefill", "16"}));
    assert((merge({"exe", "--decode-steps-per-prefill", "8", "--prompt", "hi"}) ==
            std::vector<std::string>{"exe", "--decode-steps-per-prefill", "8", "--prompt", "hi"}));
    for (const char* invalid : {R"({"decode_steps_per_prefill":"4"})", R"({"decode_steps_per_prefill":2.5})",
                                R"({"decode_steps_per_prefill":true})"}) {
        std::ofstream(config) << invalid;
        bool rejected = false;
        try { merge({"exe", "--config", config}); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    std::ofstream(config) << R"({"moe_cache_policy":"rrip"})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--moe-cache-policy", "rrip"}));
    std::ofstream(config) << R"({"moe_cache_policy":"global"})";
    assert((merge({"exe", "--config", config, "--moe-cache-policy", "rrip"}) ==
            std::vector<std::string>{"exe", "--moe-cache-policy", "rrip"}));
    for (const char* invalid : {R"({"moe_cache_policy":3})", R"({"moe_host_gb":4})", R"({"moe_host_gb":true})"}) {
        std::ofstream(config) << invalid;
        bool rejected = false;
        try { merge({"exe", "--config", config}); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    assert((merge({"exe", "--prompt", "--config"}) == std::vector<std::string>{"exe", "--prompt", "--config"}));
    // --dflash / --vision / --loop take an optional value: a JSON config may spell them as a boolean or a path.
    std::ofstream(config) << R"({"max_tokens":5,"dflash_k":3})";
    assert((merge({"exe", "--dflash", "--config", config}) ==
            std::vector<std::string>{"exe", "--dflash-k", "3", "--max-tokens", "5", "--dflash"}));
    assert((merge({"exe", "--config", config, "--dflash", "--dflash-k", "7"}) ==
            std::vector<std::string>{"exe", "--max-tokens", "5", "--dflash", "--dflash-k", "7"}));
    std::ofstream(config) << R"({"dflash":true,"vision":false,"loop":true})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--dflash", "--loop", "--no-vision"}));
    assert((merge({"exe", "--config", config, "--vision", "/vision", "--loop-adapter", "/loop"}) ==
            std::vector<std::string>{"exe", "--dflash", "--vision", "/vision", "--loop-adapter", "/loop"}));
    std::ofstream(config) << R"({"dflash":false,"vision":true,"loop":false})";
    assert((merge({"exe", "--config", config, "--no-vision"}) == std::vector<std::string>{"exe", "--no-vision"}));
    // --vision-residency <vram|ram> takes one string value: a JSON config spells it as a string, the CLI overrides it,
    // and a config that spells it as any other JSON type is rejected. The value itself is checked by the server.
    std::ofstream(config) << R"({"vision_residency":"ram","max_tokens":5})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--max-tokens", "5", "--vision-residency", "ram"}));
    assert((merge({"exe", "--config", config, "--vision-residency", "vram"}) ==
            std::vector<std::string>{"exe", "--max-tokens", "5", "--vision-residency", "vram"}));
    assert((merge({"exe", "--config", config, "--no-vision"}) ==
            std::vector<std::string>{"exe", "--max-tokens", "5", "--vision-residency", "ram", "--no-vision"}));
    assert((merge({"exe", "--vision-residency", "ram", "--prompt", "hi"}) ==
            std::vector<std::string>{"exe", "--vision-residency", "ram", "--prompt", "hi"}));
    for (const char* invalid : {R"({"vision_residency":true})", R"({"vision_residency":1})", R"({"vision_residency":null})"}) {
        std::ofstream(config) << invalid;
        bool rejected = false;
        try { merge({"exe", "--config", config}); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    // --log-requests is a plain boolean flag: true expands to it, false emits nothing, and the CLI spelling never duplicates it.
    std::ofstream(config) << R"({"log_requests":true})";
    assert((merge({"exe", "--config", config}) == std::vector<std::string>{"exe", "--log-requests"}));
    assert((merge({"exe", "--config", config, "--log-requests"}) == std::vector<std::string>{"exe", "--log-requests"}));
    std::ofstream(config) << R"({"log_requests":false})";
    assert((merge({"exe", "--config", config}) == std::vector<std::string>{"exe"}));
    std::ofstream(config) << R"({"dflash_model":"/draft","loop_adapter":"/loop"})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--dflash-model", "/draft", "--loop-adapter", "/loop"}));
    // The v0.6.0 options must keep their types next to the optional-value ones.
    std::ofstream(config) << R"({"kv_quant":"int8","moe_cache_slots":"auto","moe_cache_policy":"rrip","moe_host_gb":"4","print_tokens":true,"decode_steps_per_prefill":2})";
    assert((merge({"exe", "--config", config}) ==
            std::vector<std::string>{"exe", "--decode-steps-per-prefill", "2", "--kv-quant", "int8", "--moe-cache-policy", "rrip",
                                     "--moe-cache-slots", "auto", "--moe-host-gb", "4", "--print-tokens"}));
    for (const char* invalid : {R"({"max_tokens":"1"})", R"({"unknown":1})", R"({"think":true,"no_think":true})",
                                R"({"max_tokens":3.5})", R"({"max_tokens":3} garbage)",
                                R"({"vision":true,"no_vision":true})", R"({"loop":true,"loop_adapter":"/loop"})",
                                R"({"dflash":42})"}) {
        std::ofstream(config) << invalid;
        bool rejected = false;
        try { merge({"exe", "--config", config}); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }

    std::ofstream(dir / "tokenizer.json") << R"({
        "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}
    })";
    Tokenizer tok;
    assert(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    assert(parse_repl_command("  /think off \r") == ReplCommand::ThinkOff);
    assert(parse_repl_command("/think maybe") == ReplCommand::Unknown);
    assert(parse_repl_command("regular /clear") == ReplCommand::Text);
    HttpServerConfig cfg;
    cfg.model_family = "llama";
    cfg.max_seq = 4096;
    int turns = 0;
    std::vector<int> lengths;
    std::istringstream input("/think off\na\nb\n/stats\n/clear\nc\n/exit\nd\n");
    std::ostringstream output;
    assert(run_cli_repl(cfg, tok, [&](const GenerateRequest& req, TokenCallback cb) {
        ++turns;
        assert(req.max_tokens == 10);
        lengths.push_back(req.prompt_ids.size());
        cb(1, nullptr);
        GenerateStats stats;
        stats.prompt_tokens = req.prompt_ids.size();
        stats.cached_tokens = turns - 1;
        stats.completion_tokens = 1;
        return stats;
    }, "", 10, input, output) == 0);
    assert(turns == 3 && lengths[0] < lengths[1] && lengths[0] == lengths[2]);
    assert(output.str().find("cached=1 generated=1") != std::string::npos);

    // Q4PrefillCheckpoint: chunking stays natural (no forced n_prompt - 1 boundary, which regrouped the GDN
    // rows of every cold run with a cache budget). A prompt ending on a 64-row boundary snapshots itself at
    // the end of its last chunk; a short prompt keeps its forced boundary; any other prompt takes no
    // snapshot here (the Tier-2 tail checkpoint covers it).
    Q4PrefixCache cache(true, 4, 64ULL << 30); // fixed host RAM: independent of this machine's MemAvailable
    std::vector<int> prompt(8192, 12);
    const Q4PrefillCheckpoint cold(&cache, prompt, 0);
    const Q4PrefillCheckpoint restored(&cache, prompt, 8191);
    const Q4PrefillCheckpoint disabled(nullptr, prompt, 0);
    assert(cold.chunk_size(0, 2048) == 2048);
    assert(cold.chunk_size(6144, 2048) == 2048);
    assert(cold.chunk_size(8191, 2048) == 1);
    assert(restored.chunk_size(6144, 2048) == 2048);
    assert(disabled.chunk_size(6144, 2048) == 2048);
    {
        // Off the 64-row grid and long: never clamped to n_prompt - 1, never saved here.
        std::vector<int> odd(8200, 12);
        const Q4PrefillCheckpoint c(&cache, odd, 0);
        assert(c.chunk_size(6144, 2048) == 2048 && c.chunk_size(8192, 2048) == 8);
        struct Probe {
            int snapshots = 0;
            size_t prefix_snapshot_bytes(int, bool) const { return 0; }
            std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int>&, bool) {
                ++snapshots;
                return std::make_shared<Q4PrefixEntry>();
            }
        } probe;
        for (int pos = 0; pos < (int)odd.size();) {
            pos += c.chunk_size(pos, 2048);
            c.save(pos, probe, false);
        }
        assert(probe.snapshots == 0);
        // A short prompt keeps the forced boundary: its only chunk ends one token early.
        std::vector<int> shorty(50, 12);
        const Q4PrefillCheckpoint s(&cache, shorty, 0);
        assert(s.chunk_size(0, 2048) == 49 && s.chunk_size(49, 2048) == 1);
        // A 64-token prompt is natural: one chunk, snapshot at its end.
        std::vector<int> natural64(64, 12);
        const Q4PrefillCheckpoint n64(&cache, natural64, 0);
        assert(n64.chunk_size(0, 2048) == 64);
    }

    struct Target {
        int committed = 0;
        int snapshots = 0;
        std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int>& prefix, bool mtp) {
            assert(prefix.size() == static_cast<size_t>(committed));
            ++snapshots;
            auto entry = std::make_shared<Q4PrefixEntry>();
            entry->tokens = prefix;
            entry->has_mtp = mtp;
            return entry;
        }
    };
    struct Drafter {
        int committed = 0;
        void capture_kv_snapshot(std::vector<std::vector<uint8_t>>& keys,
                                 std::vector<std::vector<uint8_t>>& values) {
            assert(committed == 8192);
            keys = {{1, 2}};
            values = {{3, 4}};
        }
    };
    // The next turn extends the prompt, so the end-of-prompt snapshot is a strict prefix of it. An identical
    // repeat is not (a restore must forward at least one token), which is why the lookup uses `extended`.
    std::vector<int> extended = prompt;
    extended.insert(extended.end(), {7, 8, 9});

    Target mtp_target;
    for (int pos = 0; pos < (int)prompt.size();) {
        pos += cold.chunk_size(pos, 2048);
        mtp_target.committed = pos;
        cold.save(pos, mtp_target, true, /*first_token=*/7);
    }
    assert(mtp_target.snapshots == 1);
    assert(!cache.find_best(prompt, true, false));
    const auto mtp_match = cache.find_best(extended, true, false);
    assert(mtp_match && mtp_match->tokens.size() == prompt.size());
    auto other = extended;
    other[prompt.size()] = 42;
    assert(!cache.find_best(other, true, false));
    assert(cache.find_best(other, false, false) == mtp_match);

    // At a short prompt's forced checkpoint the lookahead comes from the
    // prompt, even if the caller supplied a different generated token.
    const std::vector<int> short_prompt(50, 23);
    const Q4PrefillCheckpoint short_cp(&cache, short_prompt, 0);
    mtp_target.committed = 49;
    short_cp.save(49, mtp_target, true, /*first_token=*/7);
    assert(cache.find_best(short_prompt, true, false));
    auto fork = short_prompt;
    fork.back() = 7;
    assert(!cache.find_best(fork, true, false));

    cache.clear();
    Target dflash_target;
    Drafter dflash;
    for (int pos = 0; pos < (int)prompt.size();) {
        pos += cold.chunk_size(pos, 1024);
        dflash_target.committed = dflash.committed = pos;
        cold.save_dflash(pos, dflash_target, dflash);
    }
    assert(dflash_target.snapshots == 1);
    const auto dflash_match = cache.find_best(extended, false, true);
    assert(dflash_match && dflash_match->tokens.size() == prompt.size());
    assert(dflash_match->df_k_cache.at(0).at(1) == 2 && dflash_match->df_v_cache.at(0).at(1) == 4);
    std::printf("TEST-CLI-SERVING-PASS\n");
}
