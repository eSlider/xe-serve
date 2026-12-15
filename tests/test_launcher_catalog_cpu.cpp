// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for the `xe-serve launcher` recipe catalog: hardware-tailored v0.15.0 recipes across
// Battlemage card x RAM x disk profiles, fail-closed override validation, local install detection,
// storage probing against a mock /proc/mounts + sysfs tree, and JSON round-trip through json_mini.

#include "../src/json_mini.hpp"
#include "../src/launcher_catalog.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

using namespace xe2;
using namespace xe2::launcher;
namespace fs = std::filesystem;

static int g_fail = 0;
static int g_checks = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

static const std::string kModels = "/models";

static HardwareState make_hw(int gpus, double vram_gib, uint32_t pci, double ram_gb, double disk_gb = 0.0,
                             const std::string& kind = "unknown") {
    HardwareState hw;
    hw.gpus = gpus;
    hw.per_gpu_vram_gb = vram_gib;
    hw.host_ram_gb = ram_gb;
    hw.host_ram_avail_gb = ram_gb * 0.8;
    hw.storage.disk_free_gb = disk_gb;
    hw.storage.storage_kind = kind;
    for (int i = 0; i < gpus; ++i) {
        quickstart::DetectedGpu g;
        g.name = "Intel(R) Graphics";
        g.vram_bytes = static_cast<uint64_t>(std::llround(vram_gib * 1073741824.0));
        g.device_id = pci;
        g.arch_tag = vram_gib >= 28.0 ? "bmg_g31" : "bmg_g21";
        hw.devices.push_back(g);
    }
    return hw;
}

static const Recipe* find(const std::vector<Recipe>& rs, const std::string& id) {
    for (const auto& r : rs) if (r.id == id) return &r;
    return nullptr;
}

static bool has(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

// Value that follows `flag` in argv, or "" when the flag is absent.
static std::string arg_of(const std::vector<std::string>& v, const std::string& flag) {
    for (size_t i = 0; i + 1 < v.size(); ++i) if (v[i] == flag) return v[i + 1];
    return {};
}

static std::vector<std::string> argv_of(const Recipe& r, const LaunchOverrides& ov = {}) {
    return build_serve_argv(r, ov, kModels, "127.0.0.1", 8000);
}

static Recipe need(const std::vector<Recipe>& rs, const std::string& id, const std::string& profile) {
    const Recipe* r = find(rs, id);
    if (!r) {
        std::fprintf(stderr, "FATAL: %s missing recipe %s\n", profile.c_str(), id.c_str());
        std::exit(1);
    }
    return *r;
}

static void common_checks(const std::vector<Recipe>& rs, const std::string& p) {
    int recommended_qwen = 0;
    for (const auto& r : rs) {
        const auto a = argv_of(r);
        check(!a.empty() && a[0] == "serve", p + " " + r.id + ": argv starts with serve");
        check(arg_of(a, "--model") == kModels + "/" + r.model_subdir, p + " " + r.id + ": --model path");
        check(arg_of(a, "--compact-threshold") == "0.85", p + " " + r.id + ": compact threshold 0.85");
        check(arg_of(a, "--host") == "127.0.0.1" && arg_of(a, "--port") == "8000", p + " " + r.id + ": host/port");
        check(!r.provenance.empty() && !r.speed_hint.empty(), p + " " + r.id + ": speed hint + provenance");
        check(r.speed_hint.find("greedy") == std::string::npos, p + " " + r.id + ": no greedy numbers");
        check(!(r.recommended && !r.fits), p + " " + r.id + ": never recommends a non-fitting recipe");
        for (const auto& d : r.downloads) {
            if (d.repo == "turboderp/Qwen4-35B-A3B-exl3")
                check(has(d.exclude, "ngram_embedding.safetensors"), p + " " + r.id + ": excludes ngram_embedding");
        }
        if (r.family == "qwen4" && r.recommended) ++recommended_qwen;
    }
    check(recommended_qwen == 1, p + ": exactly one recommended Qwen4 recipe");
    for (const char* fam : {"qwen4", "deepseek_v41", "gemma4", "qwen3_hybrid", "llama"})
        check(std::any_of(rs.begin(), rs.end(), [&](const Recipe& r) { return r.family == fam; }),
              p + ": family " + fam + " present");
}

static void test_profiles() {
    // 1x B570, 16 GB RAM
    {
        const std::string p = "1x B570 16GB";
        auto hw = make_hw(1, 9.5, 0xE20C, 15.5, 400.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& q = need(rs, "qwen4-35b-a3b-exl3-365", p);
        const auto a = argv_of(q);
        check(q.recommended, p + ": 3.65 recommended");
        check(arg_of(a, "--moe-host-gb") == "4" && has(a, "--moe-cache-slots"), p + ": host 4 + expert cache");
        check(arg_of(a, "--ngram-table") == "/models/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin", p + ": LM4 PLE");
        check(arg_of(a, "--mtp-k") == "2" && arg_of(a, "--max-seq") == "32768", p + ": MTP-K2 32K");
        check(arg_of(a, "--moe-hot-profile") == "/models/qwen4_exl3_365.xeh1", p + ": hot profile");
        check(has(a, "--no-vision") && arg_of(a, "--tp").empty(), p + ": no vision, no tp");
        check(q.provenance == "VRAM-cap sim on B70", p + ": sim provenance");
        check(q.storage_warning.empty(), p + ": NVMe has no storage warning");
        const auto& alt = need(rs, "qwen4-35b-a3b-exl3-317", p);
        check(!alt.recommended && alt.fits, p + ": 3.17 alternative");
        check(!need(rs, "dsv41-1214-exl3-225", p).fits, p + ": DeepSeek does not fit 10 GB");
        check(!need(rs, "qwen38-27b-exl3", p).fits, p + ": Qwen3.8-27B does not fit");
        check(need(rs, "gemma4-12b-exl3", p).fits && need(rs, "llama31-8b-exl3", p).fits, p + ": small models fit");
    }
    // 1x B580, 32 GB RAM
    {
        const std::string p = "1x B580 32GB";
        auto hw = make_hw(1, 11.5, 0xE20B, 31.0, 400.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& q = need(rs, "qwen4-35b-a3b-exl3-365", p);
        const auto a = argv_of(q);
        check(q.recommended && q.provenance == "Native B580 #151", p + ": native B580 receipt");
        check(arg_of(a, "--moe-host-gb") == "14", p + ": host 14");
        check(arg_of(a, "--ngram-table").find("ngram_lm4_row128.bin") != std::string::npos,
              p + ": LM4 because INT8 + 14 GiB mirror overflows 32 GB");
        check(arg_of(a, "--max-seq") == "131072", p + ": 128K");
        check(arg_of(a, "--mtp-weights") == "/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors", p + ": MTP path");
        check(need(rs, "qwen4-35b-a3b-exl3-317", p).provenance == "Native B580 #148", p + ": 3.17 receipt");
    }
    // 2x B580, 96 GB RAM
    {
        const std::string p = "2x B580 96GB";
        auto hw = make_hw(2, 11.5, 0xE20B, 94.0, 600.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& q = need(rs, "qwen4-35b-a3b-exl3-365", p);
        const auto a = argv_of(q);
        check(q.recommended && q.provenance == "Native 2x B580 #164", p + ": native 2x B580 receipt");
        check(arg_of(a, "--tp") == "2" && arg_of(a, "--tp-collective-dtype") == "int8", p + ": tp 2 int8");
        check(!has(a, "--moe-cache-slots") && arg_of(a, "--moe-host-gb").empty(), p + ": tp 2 has no expert cache");
        check(arg_of(a, "--mtp-k") == "3", p + ": MTP-K3");
        check(arg_of(a, "--ngram-table").find("ngram_int8_row128.bin") != std::string::npos, p + ": INT8 PLE");
        check(q.defaults.tp == 2 && q.fits, p + ": fits at tp 2");
        check(!need(rs, "qwen38-27b-exl3", p).fits, p + ": Qwen3.8 dense is single-GPU only");
    }
    // 1x Pro B50, 32 GB RAM
    {
        const std::string p = "1x B50 32GB";
        auto hw = make_hw(1, 15.5, 0xE212, 31.0, 400.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& q = need(rs, "qwen4-35b-a3b-exl3-417", p);
        check(q.recommended && arg_of(argv_of(q), "--moe-host-gb") == "16", p + ": 4.17 host 16");
        const auto& alt = need(rs, "qwen4-35b-a3b-exl3-365", p);
        check(!alt.recommended && arg_of(argv_of(alt), "--moe-host-gb") == "14", p + ": 3.65 host 14 alternative");
    }
    // 1x Pro B60, 32 GB RAM
    {
        const std::string p = "1x B60 32GB";
        auto hw = make_hw(1, 23.5, 0xE211, 31.0, 400.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& q = need(rs, "qwen4-35b-a3b-exl3-417", p);
        const auto a = argv_of(q);
        check(q.recommended && q.provenance == "Native B60 #162", p + ": native B60 receipt");
        check(!has(a, "--moe-cache-slots") && arg_of(a, "--mtp-k") == "3", p + ": resident + MTP-K3");
        check(arg_of(a, "--max-concurrent") == "4" && arg_of(a, "--prefill-layer-slice") == "2", p + ": concurrency + slice");
        check(arg_of(a, "--ngram-table").find("ngram_int8_row128.bin") != std::string::npos, p + ": INT8 PLE");
        check(need(rs, "qwen38-27b-exl3", p).fits, p + ": Qwen3.8 fits 24 GB");
        check(!need(rs, "dsv41-1214-exl3-225", p).fits, p + ": DeepSeek needs 32 GB VRAM");
    }
    // 1x B70, 32 GB RAM
    {
        const std::string p = "1x B70 32GB";
        auto hw = make_hw(1, 30.3, 0xE220, 31.0, 0.0, "unknown");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& q = need(rs, "qwen4-35b-a3b-exl3-417", p);
        const auto a = argv_of(q);
        check(q.recommended && q.provenance == "Native 1x B70", p + ": native 1x B70");
        check(arg_of(a, "--dflash") == "/models/Glimpse-Qwen4-35B-A3B" && arg_of(a, "--dflash-k") == "7", p + ": Glimpse DFlash-7");
        check(arg_of(a, "--mtp-weights").empty() && arg_of(a, "--max-seq") == "262144", p + ": no MTP, 256K");
        bool has_drafter = false;
        for (const auto& d : q.downloads) has_drafter |= d.repo == "SergiioB/Glimpse-Qwen4-35B-A3B";
        check(has_drafter, p + ": Glimpse download part");
        const auto& ds = need(rs, "dsv41-1214-exl3-225", p);
        const auto da = argv_of(ds);
        check(ds.fits && !ds.recommended, p + ": DeepSeek fits but is not recommended on 32 GB RAM");
        check(arg_of(da, "--moe-host-gb") == "7", p + ": host_gb = floor(31 - 24)");
        check(arg_of(da, "--pp").empty() && arg_of(da, "--max-seq") == "32768", p + ": 1 GPU, 32K");
        check(ds.fit_note.find("below 48 GB") != std::string::npos, p + ": low-RAM DeepSeek warning");
    }
    // 1x B70, 128 GB RAM, 500 GB NVMe
    {
        const std::string p = "1x B70 128GB NVMe";
        auto hw = make_hw(1, 30.3, 0xE220, 125.5, 500.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& ds = need(rs, "dsv41-1214-exl3-225", p);
        const auto da = argv_of(ds);
        check(ds.fits && ds.recommended && ds.storage_warning.empty(), p + ": DeepSeek 2.25 recommended on NVMe");
        check(arg_of(da, "--moe-host-gb") == "101", p + ": host_gb = floor(125.5 - 24)");
        check(arg_of(da, "--engram-dir") == "/models/DeepSeek-V4.1-Flash-1214-engram", p + ": engram dir");
        check(arg_of(da, "--moe-hot-profile") == "/models/dsv41_1214_225.xeh1", p + ": DS hot profile");
        check(arg_of(da, "--dspark").empty(), p + ": 2.25 upload has no mtp.* so no --dspark");
        check(arg_of(da, "--kv-quant").empty(), p + ": DeepSeek has no --kv-quant");
        const auto& ds29 = need(rs, "dsv41-1214-exl3-29", p);
        check(ds29.fits && !ds29.recommended, p + ": 2.9 not recommended below 192 GB VRAM+RAM");
        check(ds29.fit_note.find("2.25") != std::string::npos, p + ": 2.9 note points to 2.25");
    }
    // 2x B70, 64 GB RAM, 500 GB NVMe
    {
        const std::string p = "2x B70 64GB NVMe";
        auto hw = make_hw(2, 30.3, 0xE220, 62.0, 500.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& q = need(rs, "qwen4-35b-a3b-exl3-417", p);
        const auto a = argv_of(q);
        check(q.provenance == "Native 2x B70" && arg_of(a, "--tp") == "2" && arg_of(a, "--dflash-k") == "7",
              p + ": tp 2 + Glimpse");
        check(arg_of(a, "--prefill-layer-slice").empty() && arg_of(a, "--max-concurrent").empty(),
              p + ": tp 2 + DFlash avoids unsupported layer-slice and batched flags");
        check(arg_of(argv_of(need(rs, "llama31-8b-exl3", p)), "--max-concurrent").empty(),
              p + ": llama never passes --max-concurrent > 1");
        const auto& ds = need(rs, "dsv41-1214-exl3-225", p);
        const auto da = argv_of(ds);
        check(ds.recommended && arg_of(da, "--pp") == "auto" && arg_of(da, "--devices") == "all", p + ": --pp auto all");
        check(arg_of(da, "--moe-host-gb") == "38" && arg_of(da, "--max-seq") == "131072", p + ": host 38, 128K");
        check(ds.provenance == "Native 2x B70", p + ": DS provenance");
        const auto& ds29 = need(rs, "dsv41-1214-exl3-29", p);
        check(!ds29.recommended && arg_of(argv_of(ds29), "--dspark") == "5", p + ": 2.9 has DSpark, not recommended");
    }
    // 4x B70, 64 GB RAM, 500 GB NVMe
    {
        const std::string p = "4x B70 64GB NVMe";
        auto hw = make_hw(4, 30.3, 0xE220, 62.0, 500.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& ds = need(rs, "dsv41-1214-exl3-225", p);
        check(arg_of(argv_of(ds), "--max-seq") == "131072", p + ": 128K on 4 GPUs");
        check(!need(rs, "dsv41-1214-exl3-29", p).recommended, p + ": 121 + 62 < 192");
        const auto& q = need(rs, "qwen4-35b-a3b-exl3-417", p);
        check(arg_of(argv_of(q), "--tp") == "2" && !q.notes.empty(), p + ": tp 2 with note about spare cards");
        // Same rig with 96 GB RAM crosses the 192 GB line for 2.9 bpw.
        auto hw96 = make_hw(4, 30.3, 0xE220, 94.0, 500.0, "nvme");
        auto rs96 = build_catalog(hw96, kModels, 8000, "127.0.0.1");
        check(need(rs96, "dsv41-1214-exl3-29", p).recommended, p + " 96GB: 2.9 recommended");
    }
    // 2x B70, 64 GB RAM, 500 GB SATA SSD
    {
        const std::string p = "2x B70 64GB SATA";
        auto hw = make_hw(2, 30.3, 0xE220, 62.0, 500.0, "ssd");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        const auto& ds = need(rs, "dsv41-1214-exl3-225", p);
        check(ds.storage_warning.find("SATA") != std::string::npos &&
              ds.storage_warning.find("Qwen4-35B-A3B") != std::string::npos, p + ": SATA warning");
        check(need(rs, "qwen4-35b-a3b-exl3-417", p).storage_warning.empty(), p + ": resident Qwen4 has no warning");
        auto hdd = make_hw(2, 30.3, 0xE220, 62.0, 500.0, "hdd");
        auto rh = build_catalog(hdd, kModels, 8000, "127.0.0.1");
        check(!need(rh, "dsv41-1214-exl3-225", p).recommended &&
              !need(rh, "dsv41-1214-exl3-225", p).storage_warning.empty(), p + ": HDD not recommended");
    }
    // Low disk: 200 GB free
    {
        const std::string p = "2x B70 low disk";
        auto hw = make_hw(2, 30.3, 0xE220, 125.5, 200.0, "nvme");
        auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
        common_checks(rs, p);
        for (const char* id : {"dsv41-1214-exl3-225", "dsv41-1214-exl3-29"}) {
            const auto& ds = need(rs, id, p);
            check(!ds.fits && !ds.recommended, p + " " + id + ": fail-closed on disk");
            check(ds.fit_note.find("Not enough free disk") != std::string::npos, p + " " + id + ": disk note");
        }
        check(need(rs, "qwen4-35b-a3b-exl3-417", p).fits, p + ": Qwen4 still fits");
        auto tiny = make_hw(1, 30.3, 0xE220, 31.0, 20.0, "nvme");
        check(!need(build_catalog(tiny, kModels, 8000, ""), "qwen4-35b-a3b-exl3-417", p).fits, p + ": 20 GB disk blocks Qwen4");
    }
}

static void test_overrides() {
    auto hw = make_hw(1, 11.5, 0xE20B, 31.0, 400.0, "nvme");
    auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
    const Recipe& q = need(rs, "qwen4-35b-a3b-exl3-365", "overrides");
    LaunchOverrides ov;
    ov.max_seq = 65536;
    ov.moe_host_gb = 8;
    ov.kv_quant = "int4";
    ov.compact_threshold = 0.5;
    ov.port = 9000;
    ov.expose_lan = true;
    auto a = build_serve_argv(q, ov, kModels, "127.0.0.1", 8000);
    check(arg_of(a, "--max-seq") == "65536" && arg_of(a, "--moe-host-gb") == "8", "overrides: max_seq + host");
    check(arg_of(a, "--kv-quant") == "int4" && arg_of(a, "--compact-threshold") == "0.50", "overrides: kv + compact");
    check(arg_of(a, "--host") == "0.0.0.0" && arg_of(a, "--port") == "9000", "overrides: LAN + port");
    LaunchOverrides off;
    off.spec_k = 0;
    a = build_serve_argv(q, off, kModels, "127.0.0.1", 8000);
    check(arg_of(a, "--mtp-weights").empty() && arg_of(a, "--mtp-k").empty(), "overrides: spec_k 0 drops MTP");
    LaunchOverrides k3;
    k3.spec_k = 3;
    check(arg_of(build_serve_argv(q, k3, kModels, "", 8000), "--mtp-k") == "3", "overrides: spec_k 3");
    check(arg_of(build_serve_argv(q, {}, kModels, "", 8000), "--host") == "127.0.0.1", "overrides: default loopback");

    auto expect_throw = [&](const Recipe& r, const LaunchOverrides& o, int port, const std::string& what) {
        bool threw = false;
        try {
            (void)build_serve_argv(r, o, kModels, "127.0.0.1", port);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "rejects " + what);
    };
    auto with = [](auto f) { LaunchOverrides o; f(o); return o; };
    expect_throw(q, with([](LaunchOverrides& o) { o.kv_quant = "fp8"; }), 8000, "unknown kv_quant");
    expect_throw(q, with([](LaunchOverrides& o) { o.kv_quant = "int8 --evil"; }), 8000, "kv_quant injection");
    expect_throw(q, with([](LaunchOverrides& o) { o.port = 80; }), 8000, "port 80");
    expect_throw(q, with([](LaunchOverrides& o) { o.port = 70000; }), 8000, "port 70000");
    expect_throw(q, {}, 22, "serve_port 22");
    expect_throw(q, with([](LaunchOverrides& o) { o.max_seq = 512; }), 8000, "max_seq 512");
    expect_throw(q, with([](LaunchOverrides& o) { o.max_seq = 2000000; }), 8000, "max_seq 2M");
    expect_throw(q, with([](LaunchOverrides& o) { o.compact_threshold = 1.5; }), 8000, "compact 1.5");
    expect_throw(q, with([](LaunchOverrides& o) { o.compact_threshold = -0.1; }), 8000, "compact -0.1");
    expect_throw(q, with([](LaunchOverrides& o) { o.compact_threshold = std::nan(""); }), 8000, "compact NaN");
    expect_throw(q, with([](LaunchOverrides& o) { o.spec_k = 17; }), 8000, "spec_k 17");
    expect_throw(q, with([](LaunchOverrides& o) { o.spec_k = -2; }), 8000, "spec_k -2");
    expect_throw(q, with([](LaunchOverrides& o) { o.spec_k = 8; }), 8000, "MTP spec_k 8");
    expect_throw(q, with([](LaunchOverrides& o) { o.moe_host_gb = 2000; }), 8000, "moe_host_gb 2000");
    expect_throw(q, with([](LaunchOverrides& o) { o.moe_host_gb = -5; }), 8000, "moe_host_gb -5");
    const Recipe& gemma = need(rs, "gemma4-12b-exl3", "overrides");
    expect_throw(gemma, with([](LaunchOverrides& o) { o.kv_quant = "int8"; }), 8000, "kv_quant on Gemma");
    expect_throw(gemma, with([](LaunchOverrides& o) { o.moe_host_gb = 8; }), 8000, "moe_host_gb on Gemma");
    const Recipe& ds = need(rs, "dsv41-1214-exl3-225", "overrides");
    expect_throw(ds, with([](LaunchOverrides& o) { o.spec_k = 3; }), 8000, "spec_k on DeepSeek 2.25 (no mtp.*)");
    const Recipe& ds29 = need(rs, "dsv41-1214-exl3-29", "overrides");
    expect_throw(ds29, with([](LaunchOverrides& o) { o.spec_k = 6; }), 8000, "DSpark spec_k 6");
}

static void write_file(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << content;
}

static void test_scan_installed(const fs::path& tmp) {
    const fs::path models = tmp / "models";
    fs::create_directories(models);
    auto hw = make_hw(1, 11.5, 0xE20B, 31.0, 400.0, "nvme");
    auto rs = build_catalog(hw, models.string(), 8000, "127.0.0.1");
    Recipe q = need(rs, "qwen4-35b-a3b-exl3-365", "scan");
    check(!q.installed && q.installed_parts.empty() && q.missing_parts.size() == 2, "scan: empty dir -> nothing installed");

    write_file(models / "Qwen4-35B-A3B-exl3-3.65" / "config.json", "{}");
    write_file(models / "Qwen4-35B-A3B-exl3-3.65" / "model.safetensors", "x");
    write_file(models / "Qwen4-35B-A3B-PLE" / "ngram_lm4_row128.bin", "x");
    scan_installed(q, models.string());
    check(has(q.installed_parts, "model") && has(q.missing_parts, "ple") && !q.installed,
          "scan: model installed, PLE missing its MTP head");

    write_file(models / "Qwen4-35B-A3B-PLE" / "qwen4_mtp_1207_xebit4.safetensors", "x");
    scan_installed(q, models.string());
    check(q.installed && q.missing_parts.empty(), "scan: all parts installed");

    write_file(models / "Qwen4-35B-A3B-exl3-3.65" / "config.json", "");
    scan_installed(q, models.string());
    check(has(q.missing_parts, "model"), "scan: empty config.json is not installed");

    Recipe llama = need(rs, "llama31-8b-exl3", "scan");
    check(has(llama.missing_parts, "model"), "scan: convert-it-yourself recipe starts missing");
    write_file(models / "Llama-3.1-8B-Instruct-exl3" / "config.json", "{}");
    write_file(models / "Llama-3.1-8B-Instruct-exl3" / "model-00001.safetensors", "x");
    scan_installed(llama, models.string());
    check(llama.installed, "scan: converted Llama folder detected");

    auto rs2 = build_catalog(hw, models.string(), 8000, "127.0.0.1");
    check(need(rs2, "llama31-8b-exl3", "scan").installed, "scan: build_catalog runs scan_installed");
}

static void test_storage_probe(const fs::path& tmp) {
    const fs::path sys = tmp / "sys";
    // nvme0n1p2 partition of nvme0n1
    write_file(sys / "devices" / "nvme0n1" / "nvme0n1p2" / "partition", "2");
    // sda1 partition of a SATA SSD, sdb of a rotational HDD, dm-0 mapped onto sda1
    write_file(sys / "devices" / "sda" / "sda1" / "partition", "1");
    write_file(sys / "block" / "sda" / "queue" / "rotational", "0\n");
    write_file(sys / "block" / "sdb" / "queue" / "rotational", "1\n");
    fs::create_directories(sys / "block" / "dm-0" / "slaves");
    write_file(sys / "block" / "dm-0" / "slaves" / "sda1", "");
    fs::create_directories(sys / "class" / "block");
    fs::create_directory_symlink(sys / "devices" / "nvme0n1" / "nvme0n1p2", sys / "class" / "block" / "nvme0n1p2");
    fs::create_directory_symlink(sys / "devices" / "sda" / "sda1", sys / "class" / "block" / "sda1");
    fs::create_directories(sys / "class" / "block" / "sdb");

    check(classify_block_device("nvme0n1p2", sys.string()) == "nvme", "storage: nvme partition");
    check(classify_block_device("sda1", sys.string()) == "ssd", "storage: SATA SSD partition");
    check(classify_block_device("sdb", sys.string()) == "hdd", "storage: rotational disk");
    check(classify_block_device("dm-0", sys.string()) == "ssd", "storage: device-mapper resolves through slave");
    check(classify_block_device("loop7", sys.string()) == "unknown", "storage: unknown device");
    check(classify_block_device("sda1", (tmp / "missing").string()) == "unknown", "storage: unreadable sysfs");

    const fs::path data = tmp / "data dir";
    fs::create_directories(data);
    const fs::path mounts = tmp / "mounts";
    write_file(mounts, "/dev/nvme9n9p9 / ext4 rw 0 0\n"
                       "tmpfs /tmp tmpfs rw 0 0\n"
                       "/dev/sda1 " + fs::canonical(data).string().replace(
                           fs::canonical(data).string().find("data dir"), 8, "data\\040dir") +
                       " ext4 rw 0 0\n");
    const std::string sub = (data / "not-yet" / "models").string(); // nonexistent child resolves to ancestor
    check(mount_source_for_path(sub, mounts.string()) == "/dev/sda1", "storage: longest mount prefix with \\040");
    // /dev/sda1 does not exist in the test sandbox (or canonicalizes to itself); classification uses the mock sysfs.
    const StorageProbe sp = probe_storage(sub, mounts.string(), sys.string());
    check(sp.storage_kind == "ssd", "storage: probe_storage -> ssd, got " + sp.storage_kind);
    check(sp.disk_free_gb > 0.0, "storage: statvfs free space");
    const StorageProbe none = probe_storage(sub, (tmp / "nope").string(), (tmp / "nope").string());
    check(none.storage_kind == "unknown" && none.disk_free_gb > 0.0, "storage: unreadable /proc/mounts never throws");

    write_file(tmp / "meminfo", "MemTotal:       65536000 kB\nMemFree: 1 kB\nMemAvailable:   32768000 kB\n");
    const HostRam hr = probe_host_ram_gb((tmp / "meminfo").c_str());
    check(std::fabs(hr.total_gb - 62.5) < 0.01 && std::fabs(hr.avail_gb - 31.25) < 0.01, "storage: /proc/meminfo RAM");
    const HostRam missing = probe_host_ram_gb((tmp / "nope").c_str());
    check(missing.total_gb == 0.0, "storage: missing meminfo -> 0");
}

static void test_json() {
    auto hw = make_hw(2, 30.3, 0xE220, 62.0, 500.0, "nvme");
    auto rs = build_catalog(hw, kModels, 8000, "127.0.0.1");
    const std::string js = catalog_state_to_json(hw, rs, kModels, "127.0.0.1", 8000);
    JsonVal root;
    bool parsed = true;
    try {
        root = JsonParser::parse(js);
    } catch (const std::exception& e) {
        parsed = false;
        std::fprintf(stderr, "json parse error: %s\n", e.what());
    }
    check(parsed && root.type == JsonVal::Object, "json: parses");
    if (!parsed) return;
    const JsonVal& h = root.at("hardware");
    for (const char* k : {"gpus", "per_gpu_vram_gb", "total_vram_gb", "card_label", "arch", "host_ram_gb",
                          "host_ram_avail_gb", "disk_free_gb", "storage_kind", "devices"})
        check(h.has(k), std::string("json: hardware.") + k);
    check(h.at("gpus").as_int() == 2 && h.at("arch").as_str() == "bmg_g31", "json: hardware values");
    check(h.at("devices").arr.size() == 2 && h.at("devices").arr[0].at("pci_id").as_str() == "0xE220" &&
              h.at("devices").arr[1].at("index").as_int() == 1, "json: devices");
    check(h.at("card_label").as_str().rfind("2x ", 0) == 0, "json: card label");
    const JsonVal& recs = root.at("recipes");
    check(recs.type == JsonVal::Array && recs.arr.size() == rs.size(), "json: recipe count");
    for (const auto& r : recs.arr) {
        for (const char* k : {"id", "family", "name", "subtitle", "badge", "recommended", "fits", "fit_note",
                              "storage_warning", "vram_gb", "ram_gb", "disk_gb", "speed_hint", "provenance", "installed",
                              "installed_parts", "missing_parts", "model_dir", "serve_args", "serve_cmd", "defaults",
                              "downloads", "notes"})
            check(r.has(k), r.at("id").as_str() + ": json key " + k);
        const JsonVal& d = r.at("defaults");
        for (const char* k : {"max_seq", "kv_quant", "moe_host_gb", "spec_mode", "spec_k", "compact_threshold", "pp", "tp"})
            check(d.has(k), r.at("id").as_str() + ": defaults." + k);
        check(r.at("serve_args").arr.at(0).as_str() == "serve", "json: serve_args[0]");
        check(r.at("serve_cmd").as_str().rfind("xe-serve serve ", 0) == 0, "json: serve_cmd");
        for (const auto& p : r.at("downloads").arr) {
            for (const char* k : {"id", "label", "repo", "revision", "exclude", "include", "target_subdir", "size_gb",
                                  "installed", "cmd"})
                check(p.has(k), r.at("id").as_str() + ": downloads." + k);
            check(p.at("cmd").as_str().rfind("hf download ", 0) == 0, "json: hf download cmd");
        }
    }
    const JsonVal& ag = root.at("agents");
    for (const char* k : {"claude", "codex", "opencode", "pi", "curl"}) check(ag.has(k), std::string("json: agents.") + k);
    check(ag.at("claude").as_str() == "xe-serve agent claude --port 8000", "json: claude agent cmd");
    check(js.find("/home/") == std::string::npos && js.find("greedy") == std::string::npos, "json: no private paths, no greedy");
    // Download command keeps the ngram exclude and the revision.
    bool saw = false;
    for (const auto& r : recs.arr)
        for (const auto& p : r.at("downloads").arr)
            if (p.at("repo").as_str() == "turboderp/Qwen4-35B-A3B-exl3") {
                saw = true;
                check(p.at("cmd").as_str() == "hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 "
                                              "--exclude ngram_embedding.safetensors --local-dir /models/Qwen4-35B-A3B-exl3-4.17",
                      "json: Qwen4 download cmd");
            }
    check(saw, "json: Qwen4 download present");
    check(shell_quote("a b") == "'a b'" && shell_quote("it's") == "'it'\\''s'" && shell_quote("") == "''", "shell_quote");
}

int main() {
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path() / ("xe_launcher_catalog_" + std::to_string(::getpid()));
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    test_profiles();
    test_overrides();
    test_scan_installed(tmp);
    test_storage_probe(tmp);
    test_json();
    fs::remove_all(tmp, ec);
    if (g_fail) {
        std::fprintf(stderr, "test_launcher_catalog_cpu: %d/%d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("test_launcher_catalog_cpu: all %d checks passed\n", g_checks);
    return 0;
}
