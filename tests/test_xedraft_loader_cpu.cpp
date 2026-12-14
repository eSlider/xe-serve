// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for the native XeDraft (format_version = 1 & 2) engine loader & runtime helpers
// (src/xedraft_runtime.hpp + src/xedraft_contract.hpp). No GPU, no Level Zero.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_xedraft_loader_cpu.cpp -o /tmp/t && /tmp/t
//
// Covers:
//   1. XeDraft v1 & v2 config parsing + fail-closed checks + SHA-256 vocab map validation + strict env switches.
//   2. Slot embedding math (v1 + v2 slot_pos_embed on mask/hint ONLY, never known slots) + open_key_mask.
//   3. Open-key block attention mask (key_open | causal; open_mask == 1 identical to causal).
//   4. Suffix matcher ring buffer (4096 cap, max_n = 32, max_cand = 64, tie-break most recent, Pass 1/2 hints).
//   5. Low-rank DSpine injection (row 0 = 0, row i = gate * up(down(h_in[i-1])), zero-gate identity, ping-pong).
//   6. XETP v1 DFlash tap parity dump binary format round-trip + fail-closed corruption checks.

#include "qwen4_dflash2_tp.hpp"
#include "xedraft_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

template <class F>
static bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static fs::path make_temp_dir(const char* tag) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path dir = fs::temp_directory_path() / (std::string("xe_xedraft_loader_") + tag + "_" + std::to_string(stamp));
    fs::create_directories(dir);
    return dir;
}

static std::string write_i32_map_and_sha(const fs::path& path, const std::vector<int32_t>& ids) {
    std::vector<uint8_t> raw(ids.size() * 4);
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t u = static_cast<uint32_t>(ids[i]);
        raw[i * 4 + 0] = static_cast<uint8_t>(u & 0xFFu);
        raw[i * 4 + 1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        raw[i * 4 + 2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
        raw[i * 4 + 3] = static_cast<uint8_t>((u >> 24) & 0xFFu);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    return sha256_hex(sha256_bytes(std::span<const uint8_t>(raw.data(), raw.size())));
}

static JsonVal make_valid_xedraft_json(const std::string& sha) {
    const std::string txt = R"({
        "architectures": ["XeDraftModel"],
        "model_type": "xedraft",
        "torch_dtype": "bfloat16",
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "vocab_size": 248320,
        "xedraft_config": {
            "format_version": 1,
            "block_size": 16,
            "injection_rank": 256,
            "injection_transfer": "low_rank",
            "compact_vocab_size": 32,
            "target_vocab_size": 248320,
            "num_target_layers": 40,
            "target_layer_ids": [19, 27, 35],
            "hint_max_len": 8,
            "in_place_lm_head": true,
            "other_bucket": true,
            "context_window": 8192,
            "confidence_temperature": "per_depth",
            "vocab_map_file": "dflash_vocab_map.i32",
            "vocab_map_sha256": ")" + sha + R"("
        }
    })";
    return JsonParser::parse(txt);
}

static JsonVal make_valid_xedraft_v2_json(const std::string& sha) {
    const std::string txt = R"({
        "architectures": ["XeDraftModel"],
        "model_type": "xedraft",
        "torch_dtype": "bfloat16",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000000.0,
        "vocab_size": 248320,
        "xedraft_config": {
            "format_version": 2,
            "block_size": 16,
            "conv_group_size": 16,
            "injection_transfer": "elementwise_gate",
            "compact_vocab_size": 32,
            "target_vocab_size": 248320,
            "num_target_layers": 40,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "hint_max_len": 8,
            "in_place_lm_head": true,
            "other_bucket": true,
            "context_window": 2048,
            "confidence_temperature": "per_depth",
            "vocab_map_file": "dflash_vocab_map.i32",
            "vocab_map_sha256": ")" + sha + R"("
        }
    })";
    return JsonParser::parse(txt);
}

// ---------------------------------------------------------------- 1. Config, SHA-256 vocab map & env switches
static void test_config_and_vocab_sha() {
    const fs::path tmp = make_temp_dir("cfg");
    const std::vector<int32_t> good_ids = [] {
        std::vector<int32_t> v(32);
        std::iota(v.begin(), v.end(), 16); // two aligned 16-row blocks: [16..47]
        return v;
    }();
    const fs::path map_path = tmp / "dflash_vocab_map.i32";
    const std::string sha = write_i32_map_and_sha(map_path, good_ids);

    const Q4DFlash2TargetGeometry tc{2048, 40, 248320, 16};
    const JsonVal root = make_valid_xedraft_json(sha);
    check(is_xedraft_config_json(root), "config: detects xedraft_config");
    check(!is_xedraft_config_json(JsonParser::parse(R"({"dflash_config": {"block_size": 8}})")),
          "config: DFlash2 config is not mistaken for XeDraft");

    XeDraftConfig xe;
    const Q4DFlash2Config cfg = parse_qwen4_xedraft_config(root, tc, xe);
    check(cfg.num_layers == 4 && cfg.hidden_size == 2048 && cfg.intermediate_size == 4096 &&
              cfg.num_heads == 16 && cfg.num_kv_heads == 2 && cfg.head_dim == 128 &&
              cfg.block_size == 16 && cfg.sliding_window == 8192 && cfg.selector_top_k == 16 &&
              cfg.target_layer_ids == std::vector<int>{19, 27, 35} && xe.injection_rank == 256 &&
              xe.compact_vocab_size == 32 && xe.hint_max_len == 8 && xe.in_place_lm_head,
          "config: valid XeDraft format_version=1 parses to exact geometry");

    // Fail-closed top-level and nested mismatches.
    {
        JsonVal j = root;
        j.obj["architectures"] = JsonParser::parse(R"(["DFlash2DraftModel"])");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: wrong architectures");
    }
    {
        JsonVal j = root;
        j.obj["model_type"] = JsonParser::parse(R"("dflash2")");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: wrong model_type");
    }
    {
        JsonVal j = root;
        j.obj["torch_dtype"] = JsonParser::parse(R"("float16")");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: non-bfloat16 torch_dtype");
    }
    {
        JsonVal j = root;
        j.obj["quantization_config"] = JsonParser::parse(R"({"bits": 4})");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: non-null quantization_config");
    }
    {
        JsonVal j = root;
        j.obj["hidden_size"] = JsonParser::parse("1024");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: hidden_size != target hidden_size");
    }
    {
        JsonVal j = root;
        j.obj["head_dim"] = JsonParser::parse("64");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: head_dim != 128");
    }
    {
        JsonVal j = root;
        j.obj["xedraft_config"].obj["target_layer_ids"] = JsonParser::parse("[19, 39]"); // 39 + 1 == 40 OOB
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: target_layer_id without L+1");
    }
    {
        JsonVal j = root;
        j.obj["xedraft_config"].obj["num_target_layers"] = JsonParser::parse("48");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: num_target_layers != target");
    }
    {
        JsonVal j = root;
        j.obj["xedraft_config"].obj["vocab_map_sha256"] = JsonParser::parse(
            R"("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz")");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config rejects: non-hex vocab_map_sha256");
    }
    {
        JsonVal j = root;
        j.obj["xedraft_config"].obj["conv_group_size"] = JsonParser::parse("16");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v1 rejects: conv_group_size key");
    }
    {
        JsonVal j = root;
        j.obj["xedraft_config"].obj["injection_transfer"] = JsonParser::parse(R"("elementwise_gate")");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v1 rejects: elementwise_gate transfer");
    }

    // format_version = 2 (XeDraftGConvB16: GConv + DSpine elementwise_gate + slot_pos_embed, no injection_rank).
    const JsonVal root_v2 = make_valid_xedraft_v2_json(sha);
    check(is_xedraft_config_json(root_v2), "config v2: detects xedraft_config");
    {
        XeDraftConfig xe2_cfg;
        const Q4DFlash2Config cfg2 = parse_qwen4_xedraft_config(root_v2, tc, xe2_cfg);
        check(xe2_cfg.format_version == 2 && xe2_cfg.injection_rank == 0 && xe2_cfg.conv_group_size == 16 &&
                  xe2_cfg.injection_transfer == "elementwise_gate" && cfg2.conv_group_size == 16 &&
                  cfg2.num_layers == 5 && cfg2.hidden_size == 2048 && cfg2.intermediate_size == 6144 &&
                  cfg2.block_size == 16 && cfg2.sliding_window == 2048 &&
                  cfg2.target_layer_ids == std::vector<int>{19, 23, 27, 31, 35} &&
                  q4_dflash2_effective_max_draft(cfg2.block_size, tc.max_decode_batch) == 15,
              "config v2: valid XeDraftGConvB16 parses to exact geometry with max_draft == 15");

        // Omitting optional context_window on v2 defaults to 2048.
        JsonVal j_def_win = root_v2;
        j_def_win.obj["xedraft_config"].obj.erase("context_window");
        XeDraftConfig xe_dw;
        const Q4DFlash2Config cfg_dw = parse_qwen4_xedraft_config(j_def_win, tc, xe_dw);
        check(cfg_dw.sliding_window == 2048, "config v2: omitted context_window defaults to 2048");

        // Valid vocab map SHA-256 verification on v2.
        const std::vector<int> loaded2 = verify_xedraft_vocab_map_file(map_path.string(), xe2_cfg, 248320);
        check(loaded2.size() == 32 && loaded2[0] == 16 && loaded2[31] == 47,
              "config v2: vocab map SHA-256 verification passes");

        // Alternative valid conv_group_size dividing hidden_size (e.g. 32 divides 2048).
        JsonVal j_g32 = root_v2;
        j_g32.obj["xedraft_config"].obj["conv_group_size"] = JsonParser::parse("32");
        XeDraftConfig xe_g32;
        const Q4DFlash2Config cfg_g32 = parse_qwen4_xedraft_config(j_g32, tc, xe_g32);
        check(xe_g32.conv_group_size == 32 && cfg_g32.conv_group_size == 32 &&
                  xe_g32.block_attention == "bidirectional",
              "config v2: conv_group_size = 32 parses cleanly and omitted block_attention defaults to bidirectional");

        // Explicit causal_open block_attention parses cleanly; unknown values fail closed.
        JsonVal j_co = root_v2;
        j_co.obj["xedraft_config"].obj["block_attention"] = JsonParser::parse("\"causal_open\"");
        XeDraftConfig xe_co;
        (void)parse_qwen4_xedraft_config(j_co, tc, xe_co);
        check(xe_co.block_attention == "causal_open", "config v2: explicit block_attention=causal_open parses cleanly");

        JsonVal j_bad_ba = root_v2;
        j_bad_ba.obj["xedraft_config"].obj["block_attention"] = JsonParser::parse("\"sliding\"");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j_bad_ba, tc, x); }),
              "config v2 rejects: unknown block_attention");

        // Non-mutating suffix hint query with virtual pending anchor/draft suffix (F3).
        XeDraftSuffixHistory h;
        const int seq[] = {10, 20, 30, 40, 50, 10};
        h.push(seq, 6);
        std::vector<int32_t> hints_v;
        int ml_v = 0;
        const int32_t pending_anchor[1] = {20};
        h.collect_hints_with_suffix(pending_anchor, 7, /*known_count=*/1, 6, hints_v, ml_v, /*min_match_len=*/2);
        check(h.size() == 6 && ml_v == 2 && hints_v.size() >= 3 &&
                  hints_v[0] == 30 && hints_v[1] == 40 && hints_v[2] == 50,
              "suffix history: collect_hints_with_suffix matches virtual [hist, anchor] without mutating history");
    }

    // Fail-closed checks for format_version = 2.
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["format_version"] = JsonParser::parse("3");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: format_version 3");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["format_version"] = JsonParser::parse("0");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: format_version 0");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj.erase("conv_group_size");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: missing conv_group_size");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["conv_group_size"] = JsonParser::parse("0");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: conv_group_size == 0");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["conv_group_size"] = JsonParser::parse("-16");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: negative conv_group_size");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["conv_group_size"] = JsonParser::parse("24"); // does not divide 2048
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: conv_group_size not dividing hidden_size");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["conv_group_size"] = JsonParser::parse("16.5");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: fractional conv_group_size");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj.erase("injection_transfer");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: missing injection_transfer");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["injection_transfer"] = JsonParser::parse(R"("low_rank")");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: injection_transfer != elementwise_gate");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["injection_rank"] = JsonParser::parse("256");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: unexpected injection_rank key");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["context_window"] = JsonParser::parse("65537");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: context_window > 65536");
    }
    {
        JsonVal j = root_v2;
        j.obj["xedraft_config"].obj["target_layer_ids"] = JsonParser::parse("[1, 5, 9, 13, 17, 21, 25, 29, 33]");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(j, tc, x); }),
              "config v2 rejects: more than 8 target_layer_ids");
    }

    // Vocab map SHA-256 verification.
    {
        const std::vector<int> loaded = verify_xedraft_vocab_map_file(map_path.string(), xe, 248320);
        check(loaded.size() == 32 && loaded[0] == 16 && loaded[31] == 47,
              "vocab map: valid file passes SHA-256 and exact id check");

        // Case-insensitive hex check.
        XeDraftConfig upper_xe = xe;
        for (char& c : upper_xe.vocab_map_sha256) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        check(verify_xedraft_vocab_map_file(map_path.string(), upper_xe, 248320) == loaded,
              "vocab map: uppercase SHA-256 hex matches");

        // Tampered SHA-256 fails closed.
        XeDraftConfig bad_sha = xe;
        bad_sha.vocab_map_sha256[0] = (bad_sha.vocab_map_sha256[0] == 'a') ? 'b' : 'a';
        check(throws([&] { (void)verify_xedraft_vocab_map_file(map_path.string(), bad_sha, 248320); }),
              "vocab map rejects: SHA-256 mismatch");

        // Wrong count fails closed.
        const fs::path short_path = tmp / "short.i32";
        std::vector<int32_t> short_ids(good_ids.begin(), good_ids.end() - 1);
        XeDraftConfig short_xe = xe;
        short_xe.vocab_map_sha256 = write_i32_map_and_sha(short_path, short_ids);
        check(throws([&] { (void)verify_xedraft_vocab_map_file(short_path.string(), short_xe, 248320); }),
              "vocab map rejects: count != compact_vocab_size");

        // Duplicate id fails closed even with matching SHA-256.
        const fs::path dup_path = tmp / "dup.i32";
        std::vector<int32_t> dup_ids = good_ids;
        dup_ids[15] = dup_ids[0];
        XeDraftConfig dup_xe = xe;
        dup_xe.vocab_map_sha256 = write_i32_map_and_sha(dup_path, dup_ids);
        check(throws([&] { (void)verify_xedraft_vocab_map_file(dup_path.string(), dup_xe, 248320); }),
              "vocab map rejects: duplicate token id");

        // Out-of-range id fails closed even with matching SHA-256.
        const fs::path oob_path = tmp / "oob.i32";
        std::vector<int32_t> oob_ids = good_ids;
        oob_ids[3] = 248320;
        XeDraftConfig oob_xe = xe;
        oob_xe.vocab_map_sha256 = write_i32_map_and_sha(oob_path, oob_ids);
        check(throws([&] { (void)verify_xedraft_vocab_map_file(oob_path.string(), oob_xe, 248320); }),
              "vocab map rejects: out-of-range token id");

        // Missing file fails closed.
        check(throws([&] { (void)verify_xedraft_vocab_map_file((tmp / "nope.i32").string(), xe, 248320); }),
              "vocab map rejects: missing file");
    }

    // peek_xedraft_vocab_map_file.
    {
        std::ofstream cfg_out(tmp / "config.json");
        cfg_out << R"({"xedraft_config": {"vocab_map_file": "custom_map.i32"}})";
        cfg_out.close();
        check(peek_xedraft_vocab_map_file(tmp.string()) == "custom_map.i32",
              "peek_xedraft_vocab_map_file reads declared vocab_map_file");
    }

    // Strict env switches: XE_XEDRAFT_HINTS and XE_XEDRAFT_PASSES.
    {
        unsetenv("XE_XEDRAFT_HINTS");
        check(xedraft_hints_enabled(), "XE_XEDRAFT_HINTS unset -> true (default 1)");
        setenv("XE_XEDRAFT_HINTS", "0", 1);
        check(!xedraft_hints_enabled(), "XE_XEDRAFT_HINTS=0 -> false");
        setenv("XE_XEDRAFT_HINTS", "1", 1);
        check(xedraft_hints_enabled(), "XE_XEDRAFT_HINTS=1 -> true");
        for (const char* bad : {"", "true", "2", "yes"}) {
            setenv("XE_XEDRAFT_HINTS", bad, 1);
            check(throws([] { (void)xedraft_hints_enabled(); }),
                  std::string("XE_XEDRAFT_HINTS='") + bad + "' fails closed");
        }
        unsetenv("XE_XEDRAFT_HINTS");

        unsetenv("XE_XEDRAFT_PASSES");
        check(xedraft_passes() == 1, "XE_XEDRAFT_PASSES unset -> 1 (default 1)");
        setenv("XE_XEDRAFT_PASSES", "1", 1);
        check(xedraft_passes() == 1, "XE_XEDRAFT_PASSES=1 -> 1");
        setenv("XE_XEDRAFT_PASSES", "2", 1);
        check(xedraft_passes() == 2, "XE_XEDRAFT_PASSES=2 -> 2");
        for (const char* bad : {"", "0", "3", "two"}) {
            setenv("XE_XEDRAFT_PASSES", bad, 1);
            check(throws([] { (void)xedraft_passes(); }),
                  std::string("XE_XEDRAFT_PASSES='") + bad + "' fails closed");
        }
        unsetenv("XE_XEDRAFT_PASSES");
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

// ---------------------------------------------------------------- 2. Slot embedding math
static void test_slot_embeddings() {
    constexpr int V = 32, H = 16, B = 6, HMax = 4;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = dspine_f32_to_bf16(dist(rng));
        return v;
    };
    const auto embed = rand_bf16((size_t)V * H);
    const auto hgate = rand_bf16(H);
    const auto hlen  = rand_bf16((size_t)HMax * H);
    const auto mask  = rand_bf16(H);

    XeDraftConfig cfg;
    cfg.block_size = B;
    cfg.hint_max_len = HMax;

    // Anchor=3, forced=[7], hints=[11, 15] with match_len=10 (clamped to HMax-1=3), remaining 2 slots masks.
    const int32_t forced[] = {7};
    const int32_t hints[]  = {11, 15};
    const XeDraftSlots slots = build_xedraft_slots(cfg, V, 3, forced, hints, 10);

    std::vector<uint16_t> out((size_t)B * H, 0u);
    const uint32_t om = xedraft_fill_slot_embeddings(slots, B, embed.data(), hgate.data(), hlen.data(), mask.data(),
                                                     H, V, HMax, out.data());
    // Slots 0, 1 known; slots 2, 3 hinted; slots 4, 5 masks -> bits 0,1,2,3 set = 0xFu.
    check(om == 0xFu, "slot_embed: open_key_mask marks known + hint slots only (0xF)");

    bool known_ok = true;
    for (int c = 0; c < H; ++c) {
        known_ok &= (out[0 * H + c] == embed[3 * H + c]);
        known_ok &= (out[1 * H + c] == embed[7 * H + c]);
    }
    check(known_ok, "slot_embed: known slots (anchor + forced prefix) copy embed_tokens bit-for-bit");

    bool hint_ok = true;
    const int clamped_bucket = HMax - 1;
    for (int sidx = 0; sidx < 2; ++sidx) {
        const int row = 2 + sidx;
        const int tok = hints[sidx];
        for (int c = 0; c < H; ++c) {
            const uint16_t prod = dspine_f32_to_bf16(dspine_bf16(embed[(size_t)tok * H + c]) * dspine_bf16(hgate[c]));
            const uint16_t want = dspine_f32_to_bf16(dspine_bf16(prod) + dspine_bf16(hlen[(size_t)clamped_bucket * H + c]));
            hint_ok &= (out[(size_t)row * H + c] == want);
        }
    }
    check(hint_ok, "slot_embed: hint slots compute bf16(bf16(emb * hint_gate) + hint_len_embed[clamped])");

    bool mask_ok = true;
    for (int row = 4; row < B; ++row) {
        for (int c = 0; c < H; ++c) mask_ok &= (out[(size_t)row * H + c] == mask[c]);
    }
    check(mask_ok, "slot_embed: mask slots copy mask_embed bit-for-bit");

    // Anchor-only block returns open_key_mask == 1u.
    const XeDraftSlots plain = build_xedraft_slots(cfg, V, 5, {}, {}, 0);
    const uint32_t om_plain = xedraft_fill_slot_embeddings(plain, B, embed.data(), hgate.data(), hlen.data(),
                                                           mask.data(), H, V, HMax, out.data());
    check(om_plain == 1u, "slot_embed: anchor-only block yields open_key_mask == 1u");

    // XeDraft v2 slot_pos_embed: added ONLY to mask & hint slots, NEVER to known slots (anchor or forced prefix).
    {
        auto slot_pos = rand_bf16((size_t)B * H);
        // Force non-zero values in slots 0 and 1 to catch any accidental addition onto known slots.
        for (int c = 0; c < H; ++c) {
            slot_pos[0 * H + c] = dspine_f32_to_bf16(1.5f);
            slot_pos[1 * H + c] = dspine_f32_to_bf16(-2.25f);
        }
        std::vector<uint16_t> out_v2((size_t)B * H, 0u);
        const uint32_t om_v2 = xedraft_fill_slot_embeddings(slots, B, embed.data(), hgate.data(), hlen.data(),
                                                            mask.data(), H, V, HMax, out_v2.data(), slot_pos.data());
        check(om_v2 == 0xFu, "slot_embed v2: open_key_mask marks known + hint slots only (0xF)");

        bool v2_known_ok = true;
        for (int c = 0; c < H; ++c) {
            v2_known_ok &= (out_v2[0 * H + c] == embed[3 * H + c]);
            v2_known_ok &= (out_v2[1 * H + c] == embed[7 * H + c]);
        }
        check(v2_known_ok, "slot_embed v2: known slots (anchor + forced prefix) do NOT add slot_pos_embed");

        bool v2_hint_ok = true;
        bool v2_hint_changed = false;
        for (int sidx = 0; sidx < 2; ++sidx) {
            const int row = 2 + sidx;
            const int tok = hints[sidx];
            for (int c = 0; c < H; ++c) {
                const uint16_t prod = dspine_f32_to_bf16(dspine_bf16(embed[(size_t)tok * H + c]) * dspine_bf16(hgate[c]));
                const uint16_t base = dspine_f32_to_bf16(dspine_bf16(prod) + dspine_bf16(hlen[(size_t)clamped_bucket * H + c]));
                const uint16_t want = dspine_f32_to_bf16(dspine_bf16(base) + dspine_bf16(slot_pos[(size_t)row * H + c]));
                v2_hint_ok &= (out_v2[(size_t)row * H + c] == want);
                if (out_v2[(size_t)row * H + c] != base) v2_hint_changed = true;
            }
        }
        check(v2_hint_ok && v2_hint_changed,
              "slot_embed v2: hint slots add slot_pos_embed[slot_idx] after hint_gate + hint_len_embed");

        bool v2_mask_ok = true;
        bool v2_mask_changed = false;
        for (int row = 4; row < B; ++row) {
            for (int c = 0; c < H; ++c) {
                const uint16_t want = dspine_f32_to_bf16(dspine_bf16(mask[c]) + dspine_bf16(slot_pos[(size_t)row * H + c]));
                v2_mask_ok &= (out_v2[(size_t)row * H + c] == want);
                if (out_v2[(size_t)row * H + c] != mask[c]) v2_mask_changed = true;
            }
        }
        check(v2_mask_ok && v2_mask_changed,
              "slot_embed v2: mask slots compute bf16(mask_embed + slot_pos_embed[slot_idx])");

        // Zero-initialized slot_pos_embed preserves exact v1 / step-0 DFlash-2 parity.
        const std::vector<uint16_t> zero_pos((size_t)B * H, 0u);
        std::vector<uint16_t> out_v1_ref((size_t)B * H, 0u);
        std::vector<uint16_t> out_v2_zero((size_t)B * H, 0u);
        (void)xedraft_fill_slot_embeddings(slots, B, embed.data(), hgate.data(), hlen.data(), mask.data(),
                                           H, V, HMax, out_v1_ref.data());
        (void)xedraft_fill_slot_embeddings(slots, B, embed.data(), hgate.data(), hlen.data(), mask.data(),
                                           H, V, HMax, out_v2_zero.data(), zero_pos.data());
        bool zero_parity = true;
        for (size_t i = 0; i < out_v1_ref.size(); ++i) {
            zero_parity &= (dspine_bf16(out_v2_zero[i]) == dspine_bf16(out_v1_ref[i]));
        }
        check(zero_parity, "slot_embed v2: zero slot_pos_embed matches v1 numerically on every slot");

        // Full B = 16 (K = 15) block with slot_pos_embed covers slots 0..15 cleanly.
        XeDraftConfig cfg16;
        cfg16.block_size = 16;
        cfg16.hint_max_len = HMax;
        const int32_t forced16[] = {4};
        const int32_t hints16[] = {8, 9, 10, 11, 12, 13};
        const XeDraftSlots slots16 = build_xedraft_slots(cfg16, V, 2, forced16, hints16, 2);
        const auto pos16 = rand_bf16(16 * (size_t)H);
        std::vector<uint16_t> out16(16 * (size_t)H, 0u);
        const uint32_t om16 = xedraft_fill_slot_embeddings(slots16, 16, embed.data(), hgate.data(), hlen.data(),
                                                           mask.data(), H, V, HMax, out16.data(), pos16.data());
        bool b16_ok = (om16 == 0xFFu); // slots 0..1 known + slots 2..7 hints = bits 0..7
        for (int c = 0; c < H; ++c) {
            b16_ok &= (out16[0 * H + c] == embed[2 * H + c]);
            b16_ok &= (out16[1 * H + c] == embed[4 * H + c]);
            b16_ok &= (out16[15 * H + c] == dspine_f32_to_bf16(dspine_bf16(mask[c]) + dspine_bf16(pos16[15 * H + c])));
        }
        check(b16_ok, "slot_embed v2: full B = 16 (K = 15) block handles known, hints, and slot 15 mask");
    }

    // Fail-closed: slot both known and hinted; slot 0 not known.
    XeDraftSlots bad = plain;
    bad.slot[1].known_tok = 2;
    bad.slot[1].hint_tok = 3;
    check(throws([&] {
              (void)xedraft_fill_slot_embeddings(bad, B, embed.data(), hgate.data(), hlen.data(), mask.data(),
                                                 H, V, HMax, out.data());
          }),
          "slot_embed rejects: slot both known and hinted");
    XeDraftSlots no_anchor = plain;
    no_anchor.slot[0].known_tok = -1;
    check(throws([&] {
              (void)xedraft_fill_slot_embeddings(no_anchor, B, embed.data(), hgate.data(), hlen.data(), mask.data(),
                                                 H, V, HMax, out.data());
          }),
          "slot_embed rejects: missing anchor in slot 0");
}

// ---------------------------------------------------------------- 3. Open-key block attention mask
static void test_open_key_mask() {
    // Anchor-only (open_mask == 1u) must be bit-for-bit identical to standard causal attention for all B in 2..16.
    bool causal_match = true;
    for (int B = 2; B <= 16; ++B) {
        const int n_ctx = 10;
        const int n_tot = n_ctx + B;
        const uint32_t all_rows = (B == 16) ? 0xFFFFu : ((1u << B) - 1u);
        for (int u = 0; u < n_tot + 4; ++u) {
            const uint32_t got = xedraft_open_key_mask(u, n_ctx, n_tot, B, 1u);
            uint32_t want = 0u;
            if (u < n_ctx) {
                want = all_rows;
            } else if (u < n_tot) {
                const int j = u - n_ctx;
                for (int r = 0; r < B; ++r) {
                    if (r >= j) want |= (1u << r);
                }
            }
            causal_match &= (got == want);
        }
    }
    check(causal_match, "open_key_mask: open_mask == 1u matches causal attention for every B in 2..16");

    // General open_key_mask (known + hint keys visible to all rows; mask keys causal) matches key_open | causal.
    std::mt19937 rng(1234);
    bool general_match = true;
    for (int trial = 0; trial < 200; ++trial) {
        const int B = 2 + (int)(rng() % 15); // 2..16
        const int n_ctx = (int)(rng() % 33);
        const int n_tot = n_ctx + B;
        const uint32_t open_mask = (rng() | 1u) & ((B == 16) ? 0xFFFFu : ((1u << B) - 1u));
        for (int u = 0; u < n_tot + 3; ++u) {
            const uint32_t got = xedraft_open_key_mask(u, n_ctx, n_tot, B, open_mask);
            uint32_t want = 0u;
            if (u < n_ctx) {
                for (int r = 0; r < B; ++r) want |= (1u << r);
            } else if (u < n_tot) {
                const int j = u - n_ctx;
                const bool key_open = ((open_mask >> j) & 1u) != 0u;
                for (int r = 0; r < B; ++r) {
                    if (key_open || r >= j) want |= (1u << r);
                }
            }
            general_match &= (got == want);
        }
    }
    check(general_match, "open_key_mask: matches (key_open | causal) across 200 random B=2..16 layouts");
}

// ---------------------------------------------------------------- 4. Suffix matcher parity with train_xedraft.py
// Direct brute-force translation of tools/xedraft/train_xedraft.py:suffix_match(seq, a, max_n=32, max_cand=64).
static XeDraftSuffixMatch ref_suffix_match(const std::vector<int32_t>& seq, int a, int max_n = 32, int max_cand = 64) {
    std::vector<int> cands;
    for (int e = a - 1; e >= 0 && (int)cands.size() < max_cand; --e) {
        if (seq[(size_t)e] == seq[(size_t)a]) cands.push_back(e);
    }
    int best_n = 0, best_e = -1;
    for (int e : cands) {
        int n = 1;
        while (n < max_n && e - n >= 0 && seq[(size_t)(e - n)] == seq[(size_t)(a - n)]) ++n;
        if (n > best_n) {
            best_n = n;
            best_e = e;
        }
    }
    return {best_n, best_e};
}

static void test_suffix_matcher() {
    XeDraftSuffixHistory h;
    check(h.match_latest().end_idx == -1 && h.match_latest().match_len == 0,
          "suffix_match: empty history returns (0, -1)");
    h.push(7);
    check(h.match_latest().end_idx == -1, "suffix_match: single token returns (0, -1)");

    // Exact match + tie-break (most recent wins) + Pass 1 / Pass 2 hint collection.
    {
        const std::vector<int32_t> seq = {1, 2, 3, 99, 100, 101, 1, 2, 3, 50, 51, 52, 53, 54, 55, 56, 1, 2, 3};
        h.clear();
        h.push(seq.data(), (int)seq.size());
        const XeDraftSuffixMatch got = h.match_latest();
        const XeDraftSuffixMatch ref = ref_suffix_match(seq, (int)seq.size() - 1);
        check(got.match_len == 3 && got.end_idx == 8 && got.match_len == ref.match_len && got.end_idx == ref.end_idx,
              "suffix_match: tie breaks to most recent occurrence (e=8 over e=2)");

        std::vector<int32_t> hints;
        int mlen = 0;
        h.collect_hints(/*K=*/15, /*known_count=*/1, kXeDraftMaxHints, hints, mlen);
        const std::vector<int32_t> want_p1 = {50, 51, 52, 53, 54, 55}; // slots 1..6 (max_hints=6)
        check(mlen == 3 && hints == want_p1,
              "suffix_match: Pass 1 collects 6 hints for free slots 1..6");

        h.collect_hints(/*K=*/15, /*known_count=*/2, kXeDraftMaxHints, hints, mlen);
        const std::vector<int32_t> want_p2 = {51, 52, 53, 54, 55, 56}; // slots 2..7 (seq[e+2..e+7])
        check(mlen == 3 && hints == want_p2,
              "suffix_match: Pass 2 collects hints at e+2..e+7 for free slots 2..7");
    }

    // max_n = 32 cap and max_cand = 64 cap.
    {
        std::vector<int32_t> seq;
        for (int i = 0; i < 40; ++i) seq.push_back(100 + i);
        seq.push_back(999);
        for (int i = 0; i < 40; ++i) seq.push_back(100 + i);
        h.clear();
        h.push(seq.data(), (int)seq.size());
        const XeDraftSuffixMatch got = h.match_latest();
        check(got.match_len == 32 && got.end_idx == 39, "suffix_match: respects max_n = 32 cap");
    }
    {
        // Put a 5-token match before 70 single-token matches of anchor=42 -> max_cand=64 skips the old 5-match.
        std::vector<int32_t> seq = {1, 2, 3, 4, 42};
        for (int i = 0; i < 70; ++i) {
            seq.push_back(700 + i);
            seq.push_back(42);
        }
        seq.push_back(1);
        seq.push_back(2);
        seq.push_back(3);
        seq.push_back(4);
        seq.push_back(42);
        h.clear();
        h.push(seq.data(), (int)seq.size());
        const XeDraftSuffixMatch got = h.match_latest();
        const XeDraftSuffixMatch ref = ref_suffix_match(seq, (int)seq.size() - 1);
        check(got.match_len == 1 && got.match_len == ref.match_len && got.end_idx == ref.end_idx,
              "suffix_match: respects max_cand = 64 cap identically to train_xedraft.py");
    }

    // Randomized parity + ring wraparound past 4096 tokens.
    {
        std::mt19937 rng(2026);
        std::vector<int32_t> stream(5000);
        for (auto& x : stream) x = (int32_t)(rng() % 12);
        h.clear();
        bool all_match = true;
        for (int i = 0; i < (int)stream.size(); ++i) {
            h.push(stream[(size_t)i]);
            if (i % 53 == 0 || i >= 4990) {
                const int lo = std::max(0, i + 1 - kXeDraftSuffixCap);
                std::vector<int32_t> win(stream.begin() + lo, stream.begin() + i + 1);
                const XeDraftSuffixMatch got = h.match_latest();
                const XeDraftSuffixMatch ref = ref_suffix_match(win, (int)win.size() - 1);
                all_match &= (got.match_len == ref.match_len && got.end_idx == ref.end_idx);
            }
        }
        check(h.size() == kXeDraftSuffixCap && all_match,
              "suffix_match: bit-exact parity with train_xedraft.py across 5000-token ring wraparound");
        h.clear();
        check(h.size() == 0, "suffix_match: clear() empties ring");
    }
}

// ---------------------------------------------------------------- 5. Low-rank DSpine injection
static void test_low_rank_injection() {
    constexpr int B = 8, H = 32, R = 16;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = dspine_f32_to_bf16(dist(rng));
        return v;
    };

    const auto h_in    = rand_bf16((size_t)B * H);
    const auto h_attn  = rand_bf16((size_t)B * H);
    const auto mlp_out = rand_bf16((size_t)B * H);
    const auto w_down  = rand_bf16((size_t)R * H);
    const auto w_up    = rand_bf16((size_t)H * R);
    const auto gate    = rand_bf16(H);
    const std::vector<uint16_t> zero_gate(H, 0u);

    std::vector<uint16_t> h_out((size_t)B * H, 0u);
    std::vector<uint16_t> h_out_zero((size_t)B * H, 0u);
    const auto h_in_snapshot = h_in;

    xedraft_low_rank_inject_cpu(h_in.data(), h_attn.data(), mlp_out.data(),
                                w_down.data(), w_up.data(), gate.data(), h_out.data(), B, H, R);
    xedraft_low_rank_inject_cpu(h_in.data(), h_attn.data(), mlp_out.data(),
                                w_down.data(), w_up.data(), zero_gate.data(), h_out_zero.data(), B, H, R);

    // Row 0 receives zero injection (identical to zero gate and to plain h_attn[0] + mlp_out[0]).
    bool row0_ok = true;
    for (int c = 0; c < H; ++c) {
        const uint16_t plain = dspine_f32_to_bf16(dspine_bf16(h_attn[c]) + dspine_bf16(mlp_out[c]));
        row0_ok &= (h_out[c] == plain && h_out_zero[c] == plain);
    }
    check(row0_ok, "injection: row 0 receives 0 (exact h_attn[0] + mlp_out[0])");

    // Zero gate removes injection for every row.
    bool zg_ok = true;
    for (int i = 0; i < B; ++i) {
        for (int c = 0; c < H; ++c) {
            const uint16_t plain = dspine_f32_to_bf16(dspine_bf16(h_attn[(size_t)i * H + c]) +
                                                      dspine_bf16(mlp_out[(size_t)i * H + c]));
            zg_ok &= (h_out_zero[(size_t)i * H + c] == plain);
        }
    }
    check(zg_ok, "injection: zero gate removes injection for all rows 0..B-1");

    // Rows 1..B-1 differ from zero-gate and match independent FP32 reference of gate * U(V h_in[i-1]).
    int changed_rows = 0;
    float max_err = 0.0f;
    for (int i = 1; i < B; ++i) {
        bool row_changed = false;
        std::vector<float> mid(R, 0.0f);
        for (int k = 0; k < R; ++k) {
            for (int c = 0; c < H; ++c) {
                mid[k] += dspine_bf16(h_in[(size_t)(i - 1) * H + c]) * dspine_bf16(w_down[(size_t)k * H + c]);
            }
            mid[k] = dspine_bf16(dspine_f32_to_bf16(mid[k]));
        }
        for (int c = 0; c < H; ++c) {
            float up_c = 0.0f;
            for (int k = 0; k < R; ++k) up_c += mid[k] * dspine_bf16(w_up[(size_t)c * R + k]);
            const float ref = dspine_bf16(h_attn[(size_t)i * H + c]) + dspine_bf16(mlp_out[(size_t)i * H + c]) +
                              dspine_bf16(gate[c]) * dspine_bf16(dspine_f32_to_bf16(up_c));
            const uint16_t want = dspine_f32_to_bf16(ref);
            const uint16_t got = h_out[(size_t)i * H + c];
            max_err = std::max(max_err, std::fabs(dspine_bf16(got) - dspine_bf16(want)));
            if (got != h_out_zero[(size_t)i * H + c]) row_changed = true;
        }
        if (row_changed) ++changed_rows;
    }
    check(changed_rows == B - 1 && max_err == 0.0f && h_in == h_in_snapshot,
          "injection: rows 1..B-1 match gate * U(V h_in[i-1]) bit-for-bit with h_in intact");

    // Ping-pong buffer alternation invariant across 4 layers.
    bool pp_ok = true;
    for (int l = 0; l < 4; ++l) {
        const DspineLayerBufs hb = dspine_layer_bufs(l);
        pp_ok &= (hb.layer_in != hb.layer_out) && (hb.layer_in == (l & 1));
    }
    check(pp_ok && dspine_final_buf(4) == 0, "injection: ping-pong buffers keep layer_in != layer_out");
}

// ---------------------------------------------------------------- 6. XETP v1 tap dump round-trip
static void test_tap_dump() {
    const fs::path tmp = make_temp_dir("taps");
    const fs::path p = tmp / "taps.bin";
    const std::vector<int> layers = {19, 27, 35};
    const std::vector<int> inputs = {101, 202, 303, 404};
    const std::vector<int> argmax = {202, 303, 404, 505};
    constexpr int H = 16;
    std::vector<float> taps((size_t)layers.size() * inputs.size() * H);
    for (size_t i = 0; i < taps.size(); ++i) taps[i] = static_cast<float>((int)i - 50) * 0.125f;

    write_dflash_tap_dump(p.string(), layers, inputs, argmax, taps, H);
    const XeTapDumpData rd = read_dflash_tap_dump(p.string());
    check(rd.hdr.version == 1 && rd.hdr.n_taps == 3 && rd.hdr.m_dump == 4 && rd.hdr.hidden_size == H &&
              rd.layer_ids == layers && rd.input_ids == inputs && rd.argmax_ids == argmax && rd.taps_f32 == taps,
          "tap_dump: XETP v1 write/read round-trip preserves header, ids, argmax, and FP32 taps");

    // Corrupt magic fails closed.
    {
        std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(0);
        f.write("BAD!", 4);
    }
    check(throws([&] { (void)read_dflash_tap_dump(p.string()); }), "tap_dump rejects: corrupt magic");

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

// ---------------------------------------------------------------- 7. v3+ selector, calibration & precomputed mask_pos
static void test_v3_selector_and_config() {
    // 7a. Config parsing of optional v3+ fields + fail-closed checks.
    const std::string dummy_sha(64, 'a');
    JsonVal root = make_valid_xedraft_v2_json(dummy_sha);
    auto& xc = root.obj["xedraft_config"].obj;
    xc["block_size"] = JsonParser::parse("8");
    xc["hint_max_len"] = JsonParser::parse("4");
    xc["block_attention"] = JsonParser::parse(R"("causal_open")");
    xc["selector_n_prev"] = JsonParser::parse("3");
    xc["proposal_top_p"] = JsonParser::parse("0.92");
    xc["min_hint_match"] = JsonParser::parse("3");
    xc["copy_inject_min_len"] = JsonParser::parse("6");
    xc["selector_unary_scale"] = JsonParser::parse("[1.2, 1.3, 1.4, 1.5, 1.5, 1.6, 1.6]");
    xc["selector_edge_scale"] = JsonParser::parse("[0.8, 1.4, 1.5, 1.6, 1.6, 1.6, 1.6]");
    xc["copy_bonus"] = JsonParser::parse(
        "[0,0,0,0,0,0,0, 0,0,0,0,0,0,0, 0,0,0,0,0,0,0, 1.5,1.4,1.3,1.2,1.1,1.0,0.9]");
    const Q4DFlash2TargetGeometry tc{2048, 40, 248320, 16};
    XeDraftConfig xe{};
    (void)parse_qwen4_xedraft_config(root, tc, xe);
    check(xe.selector_n_prev == 3 && std::fabs(xe.proposal_top_p - 0.92f) < 1e-6f &&
              xe.min_hint_match == 3 && xe.copy_inject_min_len == 6 &&
              xe.selector_unary_scale.size() == 7 && xe.selector_edge_scale.size() == 7 &&
              xe.copy_bonus.size() == 28 && std::fabs(xe.copy_bonus[21] - 1.5f) < 1e-6f,
          "v3 config: parses selector_n_prev, proposal_top_p, scales, copy_bonus cleanly");

    {
        JsonVal bad = root;
        bad.obj["xedraft_config"].obj["selector_n_prev"] = JsonParser::parse("5");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(bad, tc, x); }),
              "v3 config rejects: selector_n_prev > 4");
    }
    {
        JsonVal bad = root;
        bad.obj["xedraft_config"].obj["proposal_top_p"] = JsonParser::parse("0.0");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(bad, tc, x); }),
              "v3 config rejects: proposal_top_p <= 0");
    }
    {
        JsonVal bad = root;
        bad.obj["xedraft_config"].obj["selector_unary_scale"] = JsonParser::parse("[1.0, 1.0]");
        check(throws([&] { XeDraftConfig x; (void)parse_qwen4_xedraft_config(bad, tc, x); }),
              "v3 config rejects: selector_unary_scale wrong length");
    }

    // 7b. df_score_selector_multi_f32 bit-exact parity at k=1 & multi-prev k=3 linearity.
    constexpr int V = 8;
    constexpr int R = 256;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<uint16_t> pred_cb((size_t)V * R), succ_cb((size_t)V * R), hproj(3u * R);
    for (auto& x : pred_cb) x = dspine_f32_to_bf16(ud(rng));
    for (auto& x : succ_cb) x = dspine_f32_to_bf16(ud(rng));
    for (auto& x : hproj)   x = dspine_f32_to_bf16(ud(rng));
    int cand_ids[4] = {1, 3, 5, 7};
    float unary[4] = {2.0f, -0.5f, 1.25f, 0.75f};
    float ref1[4] = {}, got1[4] = {};
    df_score_selector_row_f32(pred_cb.data(), succ_cb.data(), hproj.data(), 2, cand_ids, unary, 4, ref1);
    int prev1[1] = {2};
    df_score_selector_multi_f32(pred_cb.data(), succ_cb.data(), hproj.data(), prev1, 1, cand_ids, unary, 1.0f, 1.0f, 4, got1);
    bool exact_k1 = true;
    for (int c = 0; c < 4; ++c) exact_k1 &= (got1[c] == ref1[c]);
    check(exact_k1, "selector multi: k=1 alpha=1 beta=1 is bit-identical to df_score_selector_row_f32");

    // k=3 with absent prev3 (-1) matches sum of m=0 and m=1 edges with alpha/beta scaling.
    int prev3[3] = {2, 4, -1};
    float got3[4] = {}, edge0[4] = {}, edge1[4] = {};
    float zeros[4] = {0, 0, 0, 0};
    df_score_selector_row_f32(pred_cb.data(), succ_cb.data(), hproj.data(), 2, cand_ids, zeros, 4, edge0);
    df_score_selector_row_f32(pred_cb.data(), succ_cb.data(), hproj.data() + R, 4, cand_ids, zeros, 4, edge1);
    df_score_selector_multi_f32(pred_cb.data(), succ_cb.data(), hproj.data(), prev3, 3, cand_ids, unary, 1.3f, 1.5f, 4, got3);
    float max_err = 0.0f;
    for (int c = 0; c < 4; ++c) {
        const float exp_v = 1.3f * unary[c] + 1.5f * (edge0[c] + edge1[c]);
        max_err = std::max(max_err, std::fabs(got3[c] - exp_v));
    }
    check(max_err < 1e-4f, "selector multi: k=3 with -1 absent prev matches alpha*unary + beta*(e0 + e1)");

    // 7c. precomputed_mask_pos matches scalar bf16(mask + pos) bit-for-bit.
    constexpr int H = 32, B = 4;
    std::vector<uint16_t> emb((size_t)V * H), hgate(H), hlen(4u * H), mask(H), pos((size_t)B * H), pre((size_t)B * H);
    for (auto& x : emb) x = dspine_f32_to_bf16(ud(rng));
    for (auto& x : mask) x = dspine_f32_to_bf16(ud(rng));
    for (auto& x : pos) x = dspine_f32_to_bf16(ud(rng));
    for (int i = 0; i < B; ++i) {
        for (int c = 0; c < H; ++c) {
            pre[(size_t)i * H + c] = dspine_f32_to_bf16(dspine_bf16(mask[c]) + dspine_bf16(pos[(size_t)i * H + c]));
        }
    }
    XeDraftConfig cfg_s{};
    cfg_s.block_size = B;
    cfg_s.hint_max_len = 4;
    const XeDraftSlots sl = build_xedraft_slots(cfg_s, V, 3, {}, {}, 0);
    std::vector<uint16_t> out_a((size_t)B * H), out_b((size_t)B * H);
    const uint32_t om_a = xedraft_fill_slot_embeddings(sl, B, emb.data(), hgate.data(), hlen.data(), mask.data(),
                                                       H, V, 4, out_a.data(), pos.data(), nullptr);
    const uint32_t om_b = xedraft_fill_slot_embeddings(sl, B, emb.data(), hgate.data(), hlen.data(), mask.data(),
                                                       H, V, 4, out_b.data(), pos.data(), pre.data());
    check(om_a == 1u && om_b == 1u && out_a == out_b,
          "slot_embed: precomputed_mask_pos is bit-identical to scalar mask+pos addition");
}

int main() {
    test_config_and_vocab_sha();
    test_slot_embeddings();
    test_open_key_mask();
    test_suffix_matcher();
    test_low_rank_injection();
    test_tap_dump();
    test_v3_selector_and_config();
    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "ALL PASS", g_fail);
    return g_fail ? 1 : 0;
}
