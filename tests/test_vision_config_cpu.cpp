// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only regression test: vision::load_vision_config_from_dir() must fail closed on a config.json it cannot
// use, and must never divide by a geometry field it read from that file.
//
// Before the fix the whole body sat inside `try { ... } catch (...) { }`, so a corrupt or wrong-typed
// vision_config silently became the built-in defaults, and `cfg.head_dim = cfg.hidden_size / cfg.num_heads`
// raised SIGFPE for `"num_heads": 0` (a signal, not an exception: `catch (...)` cannot intercept it, so the
// process died with no message).
//
// Build & run (no GPU needed; Level Zero is linked but never initialised):
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_vision_config_cpu.cpp src/qwen4_vision.cpp
//       src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread -o /tmp/test_vision_config_cpu
//   /tmp/test_vision_config_cpu
#include "qwen4_vision.hpp"
#include "qwen4_exl3.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& label) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", label.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", label.c_str());
    }
}

std::string write_dir(const std::string& name, const std::string& config_json) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "xe-vision-config" / name;
    std::filesystem::create_directories(dir);
    std::ofstream out(dir / "config.json", std::ios::binary | std::ios::trunc);
    out << config_json;
    out.close();
    return dir.string();
}

// "" when the loader accepted the config, else its rejection message.
std::string try_load(const std::string& dir) {
    xe2::Qwen4VisionConfig cfg;
    try {
        xe2::vision::load_vision_config_from_dir(dir, cfg);
    } catch (const std::exception& e) {
        return e.what();
    } catch (...) {
        return "non-std exception";
    }
    return "";
}

void expect_reject(const std::string& label, const std::string& json) {
    static int n = 0;
    const std::string dir = write_dir("bad_" + std::to_string(n++), json);
    const std::string err = try_load(dir);
    check(!err.empty(), label + " is rejected");
    if (!err.empty()) std::printf("       -> %s\n", err.c_str());
}

// Runs the loader in a child process so a fatal signal is reported instead of killing the test.
void expect_no_crash(const std::string& label, const std::string& json) {
    static int n = 0;
    const std::string dir = write_dir("crash_" + std::to_string(n++), json);
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        xe2::Qwen4VisionConfig cfg;
        try {
            xe2::vision::load_vision_config_from_dir(dir, cfg);
        } catch (...) {
            _exit(1); // rejected: acceptable
        }
        _exit(0);
    }
    int status = 0;
    if (pid < 0 || waitpid(pid, &status, 0) != pid) {
        check(false, label + ": could not fork/wait");
        return;
    }
    if (WIFSIGNALED(status)) {
        check(false, label + ": loader died on signal " + std::to_string(WTERMSIG(status)) +
                         " (SIGFPE = 8 means the integer division by num_heads)");
    } else {
        check(true, label + ": loader neither crashed nor hung (exit " + std::to_string(WEXITSTATUS(status)) + ")");
    }
}

void test_num_heads_zero_does_not_crash() {
    // Pre-fix: hidden_size / 0 -> SIGFPE.
    expect_no_crash("num_heads: 0", R"({"vision_config":{"num_heads":0}})");
    expect_reject("num_heads: 0", R"({"vision_config":{"num_heads":0}})");
    expect_no_crash("num_heads: -16", R"({"vision_config":{"num_heads":-16}})");
}

void test_geometry_must_be_positive() {
    expect_reject("hidden_size: 0", R"({"vision_config":{"hidden_size":0}})");
    expect_reject("num_position_embeddings: 0", R"({"vision_config":{"num_position_embeddings":0}})");
    expect_reject("num_position_embeddings: negative", R"({"vision_config":{"num_position_embeddings":-2304}})");
}

void test_malformed_json_is_reported() {
    // Pre-fix: every one of these was swallowed and the defaults were used.
    expect_reject("truncated JSON", R"({"vision_config":)");
    expect_reject("empty file", "");
    expect_reject("array root", R"([])");
    expect_reject("bare number", R"(5)");
}

void test_wrong_types_are_rejected() {
    expect_reject("string num_heads", R"({"vision_config":{"num_heads":"16"}})");
    expect_reject("fractional depth", R"({"vision_config":{"depth":27.5}})");
    expect_reject("string token id", R"({"vision_start_token_id":"248053"})");
}

void test_valid_config_still_loads() {
    const std::string dir = write_dir("valid", R"({
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_config": {
            "depth": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_heads": 16,
            "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "out_hidden_size": 2048, "num_position_embeddings": 2304
        }})");
    xe2::Qwen4VisionConfig cfg;
    std::string err;
    try {
        xe2::vision::load_vision_config_from_dir(dir, cfg);
    } catch (const std::exception& e) {
        err = e.what();
    }
    check(err.empty(), "a complete Qwen4 vision config loads: " + err);
    check(cfg.head_dim == 72, "head_dim is hidden_size / num_heads (1152 / 16 = 72), got " + std::to_string(cfg.head_dim));
    check(cfg.pos_grid_side == 48, "pos_grid_side is sqrt(num_position_embeddings) = 48, got " + std::to_string(cfg.pos_grid_side));
    check(cfg.image_token_id == 248056, "image_token_id read from config.json");
}

void test_missing_config_keeps_defaults() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "xe-vision-config" / "absent";
    std::filesystem::create_directories(dir);
    xe2::Qwen4VisionConfig cfg;
    std::string err;
    try {
        xe2::vision::load_vision_config_from_dir(dir.string(), cfg);
    } catch (const std::exception& e) {
        err = e.what();
    }
    check(err.empty(), "an absent config.json is not an error (defaults are used): " + err);
    check(cfg.head_dim == 72, "absent config.json leaves the default geometry");
}

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

uint16_t f32_to_f16_simple(float v) {
    // Exact IEEE-754 half for normal/zero values used in synthetic unit tests.
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> out(v.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

std::string write_safetensors(const std::string& tag, const std::vector<StEntry>& entries) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "xe-vision-config";
    std::filesystem::create_directories(dir);
    const std::filesystem::path path = dir / (tag + ".safetensors");
    std::string hdr = "{";
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i) hdr += ",";
        hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d) hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        const size_t end = offset + e.bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
        offset = end;
    }
    hdr += "}";
    const uint64_t hlen = hdr.size();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&hlen), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) out.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }
    out.close();
    return path.string();
}

void add_exl3_linear(std::vector<StEntry>& entries, const std::string& base,
                     int full_K, int full_N, int bits2, uint32_t seed,
                     bool with_mul1 = true, const char* bad_codebook = nullptr) {
    const int tk = full_K / 16, tn = full_N / 16, nw16 = 8 * bits2;
    std::vector<uint16_t> tr(static_cast<size_t>(tk) * static_cast<size_t>(tn) * static_cast<size_t>(nw16));
    uint32_t s = seed;
    for (auto& x : tr) { s = s * 1664525u + 1013904223u; x = static_cast<uint16_t>(s >> 16); }
    std::vector<uint16_t> suh(static_cast<size_t>(full_K)), svh(static_cast<size_t>(full_N));
    for (int i = 0; i < full_K; ++i) suh[i] = f32_to_f16_simple(((i & 1) ? -0.5f : 0.75f) + 0.001f * static_cast<float>(i % 7));
    for (int i = 0; i < full_N; ++i) svh[i] = f32_to_f16_simple(((i & 1) ? 0.5f : -0.25f) + 0.002f * static_cast<float>(i % 5));
    entries.push_back({base + ".trellis", "I16", {tk, tn, nw16}, to_bytes(tr)});
    entries.push_back({base + ".suh", "F16", {full_K}, to_bytes(suh)});
    entries.push_back({base + ".svh", "F16", {full_N}, to_bytes(svh)});
    if (with_mul1) {
        int32_t m1 = 1;
        entries.push_back({base + ".mul1", "I32", {}, to_bytes(std::vector<int32_t>{m1})});
    }
    if (bad_codebook) {
        int32_t m = 1;
        entries.push_back({base + std::string(bad_codebook), "I32", {}, to_bytes(std::vector<int32_t>{m})});
    }
}

xe2::Qwen4VisionConfig make_tiny_vision_cfg() {
    xe2::Qwen4VisionConfig cfg;
    cfg.depth = 1;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 200; // non-128-multiple -> exercises 200 -> 256 EXL3 padding crop
    cfg.num_heads = 2;
    cfg.head_dim = 64;
    cfg.in_channels = 3;
    cfg.patch_size = 2;
    cfg.spatial_merge_size = 2;
    cfg.temporal_patch_size = 2;
    cfg.out_hidden_size = 128;
    cfg.num_position_embeddings = 4;
    cfg.pos_grid_side = 2;
    return cfg;
}

std::vector<StEntry> build_tiny_exl3_vision_entries(const xe2::Qwen4VisionConfig& cfg, bool split_qkv) {
    const int D = cfg.hidden_size;             // 128
    const int I = cfg.intermediate_size;       // 200
    const int I_pad = (I + 127) & ~127;        // 256
    const int M_in = D * cfg.spatial_merge_size * cfg.spatial_merge_size; // 512
    const int P_elems = D * cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
    std::vector<StEntry> e;
    std::vector<uint16_t> patch_w(static_cast<size_t>(P_elems));
    for (size_t i = 0; i < patch_w.size(); ++i) patch_w[i] = f32_to_f16_simple(0.25f * static_cast<float>((i % 5) - 2));
    std::vector<uint16_t> patch_b(static_cast<size_t>(D), f32_to_f16_simple(0.5f));
    std::vector<uint16_t> pos_emb(static_cast<size_t>(cfg.num_position_embeddings * D), xe2::vision::f32_to_bf16_host(-0.125f));
    e.push_back({"model.visual.patch_embed.proj.weight", "F16", {D, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size}, to_bytes(patch_w)});
    e.push_back({"model.visual.patch_embed.proj.bias", "F16", {D}, to_bytes(patch_b)});
    e.push_back({"model.visual.pos_embed.weight", "BF16", {cfg.num_position_embeddings, D}, to_bytes(pos_emb)});

    const std::string p = "model.visual.blocks.0.";
    std::vector<float> norm1_w(static_cast<size_t>(D), 1.25f);
    std::vector<uint16_t> bias_d(static_cast<size_t>(D), f32_to_f16_simple(-0.25f));
    std::vector<uint16_t> bias_ipad(static_cast<size_t>(I_pad), f32_to_f16_simple(0.0f));
    for (int i = 0; i < I; ++i) bias_ipad[i] = f32_to_f16_simple(0.125f * static_cast<float>((i % 7) - 3));
    e.push_back({p + "norm1.weight", "F32", {D}, to_bytes(norm1_w)});
    e.push_back({p + "norm1.bias", "F16", {D}, to_bytes(bias_d)});
    if (split_qkv) {
        add_exl3_linear(e, p + "attn.q_proj", D, D, 12, 101u);
        add_exl3_linear(e, p + "attn.k_proj", D, D, 12, 202u);
        add_exl3_linear(e, p + "attn.v_proj", D, D, 12, 303u);
        e.push_back({p + "attn.q_proj.bias", "F16", {D}, to_bytes(std::vector<uint16_t>(D, f32_to_f16_simple(1.0f)))});
        e.push_back({p + "attn.k_proj.bias", "F16", {D}, to_bytes(std::vector<uint16_t>(D, f32_to_f16_simple(2.0f)))});
        e.push_back({p + "attn.v_proj.bias", "F16", {D}, to_bytes(std::vector<uint16_t>(D, f32_to_f16_simple(3.0f)))});
    } else {
        e.push_back({p + "attn.qkv.weight", "BF16", {3 * D, D}, to_bytes(std::vector<uint16_t>(3 * D * D, xe2::vision::f32_to_bf16_host(0.5f)))});
        e.push_back({p + "attn.qkv.bias", "BF16", {3 * D}, to_bytes(std::vector<uint16_t>(3 * D, xe2::vision::f32_to_bf16_host(-0.5f)))});
    }
    add_exl3_linear(e, p + "attn.proj", D, D, 12, 404u);
    e.push_back({p + "attn.proj.bias", "F16", {D}, to_bytes(bias_d)});
    e.push_back({p + "norm2.weight", "F16", {D}, to_bytes(bias_d)});
    e.push_back({p + "norm2.bias", "F16", {D}, to_bytes(bias_d)});
    add_exl3_linear(e, p + "mlp.linear_fc1", D, I_pad, 12, 505u);
    e.push_back({p + "mlp.linear_fc1.bias", "F16", {I_pad}, to_bytes(bias_ipad)});
    add_exl3_linear(e, p + "mlp.linear_fc2", I_pad, D, 12, 606u);
    e.push_back({p + "mlp.linear_fc2.bias", "F16", {D}, to_bytes(bias_d)});

    e.push_back({"model.visual.merger.norm.weight", "F16", {D}, to_bytes(bias_d)});
    e.push_back({"model.visual.merger.norm.bias", "F16", {D}, to_bytes(bias_d)});
    add_exl3_linear(e, "model.visual.merger.linear_fc1", M_in, M_in, 12, 707u);
    e.push_back({"model.visual.merger.linear_fc1.bias", "F16", {M_in}, to_bytes(std::vector<uint16_t>(M_in, f32_to_f16_simple(0.25f)))});
    add_exl3_linear(e, "model.visual.merger.linear_fc2", M_in, cfg.out_hidden_size, 12, 808u);
    e.push_back({"model.visual.merger.linear_fc2.bias", "F16", {cfg.out_hidden_size}, to_bytes(bias_d)});
    return e;
}

void test_exl3_and_f16_vision_loading() {
    const auto cfg = make_tiny_vision_cfg();
    const int D = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int I_pad = 256;

    // 1. Mixed F16 + F32 + BF16 + EXL3 mul1 (with 200 -> 256 padded MLP fc1/fc2 & bias)
    {
        auto entries = build_tiny_exl3_vision_entries(cfg, /*split_qkv=*/false);
        const std::string path = write_safetensors("exl3_vis_ok", entries);
        xe2::SafetensorsStore st;
        st.open_file(path);
        std::string err;
        check(xe2::vision::validate_vision_safetensors(st, cfg, err),
              "EXL3+F16+F32 vision safetensors validates: " + err);

        // Verify F32 norm1.weight -> BF16
        std::vector<uint16_t> norm1(static_cast<size_t>(D));
        bool converted = false;
        xe2::vision::materialize_vision_tensor_bf16(st, cfg, "model.visual.blocks.0.norm1.weight",
                                                    norm1.data(), norm1.size(), &converted);
        check(converted && norm1[0] == xe2::vision::f32_to_bf16_host(1.25f),
              "F32 norm1.weight converts to exact BF16");

        // Verify 128-padded F16 linear_fc1.bias crops cleanly to I=200
        std::vector<uint16_t> fc1_b(static_cast<size_t>(I));
        xe2::vision::materialize_vision_tensor_bf16(st, cfg, "model.visual.blocks.0.mlp.linear_fc1.bias",
                                                    fc1_b.data(), fc1_b.size(), &converted);
        check(fc1_b[0] == xe2::vision::f32_to_bf16_host(-0.375f) &&
              fc1_b[199] == xe2::vision::f32_to_bf16_host(0.125f * static_cast<float>((199 % 7) - 3)),
              "128-padded F16 mlp.linear_fc1.bias crops to exact I=200");

        // Verify EXL3 mul1 padded fc1 [256, 128] -> cropped [200, 128] matches exl3_unpack_matrix_bf16 bit-for-bit
        std::vector<uint16_t> fc1_w(static_cast<size_t>(I) * static_cast<size_t>(D));
        xe2::vision::materialize_vision_tensor_bf16(st, cfg, "model.visual.blocks.0.mlp.linear_fc1.weight",
                                                    fc1_w.data(), fc1_w.size(), &converted);
        const auto& tr = st.get("model.visual.blocks.0.mlp.linear_fc1.trellis");
        const auto& suh = st.get("model.visual.blocks.0.mlp.linear_fc1.suh");
        const auto& svh = st.get("model.visual.blocks.0.mlp.linear_fc1.svh");
        auto ref_full = xe2::exl3_unpack_matrix_bf16(reinterpret_cast<const uint16_t*>(tr.data),
                                                     reinterpret_cast<const uint16_t*>(suh.data),
                                                     reinterpret_cast<const uint16_t*>(svh.data),
                                                     D, I_pad, 12);
        bool exact_fc1 = true;
        for (int r = 0; r < I; ++r) {
            for (int c = 0; c < D; ++c) {
                if (fc1_w[static_cast<size_t>(r) * D + c] != ref_full[static_cast<size_t>(r) * D + c]) {
                    exact_fc1 = false;
                }
            }
        }
        check(exact_fc1, "EXL3 mul1 padded mlp.linear_fc1 unpacks bit-identical to reference crop");

        // Verify EXL3 mul1 padded fc2 [128, 256] -> cropped [128, 200] matches reference bit-for-bit
        std::vector<uint16_t> fc2_w(static_cast<size_t>(D) * static_cast<size_t>(I));
        xe2::vision::materialize_vision_tensor_bf16(st, cfg, "model.visual.blocks.0.mlp.linear_fc2.weight",
                                                    fc2_w.data(), fc2_w.size(), &converted);
        const auto& tr2 = st.get("model.visual.blocks.0.mlp.linear_fc2.trellis");
        const auto& suh2 = st.get("model.visual.blocks.0.mlp.linear_fc2.suh");
        const auto& svh2 = st.get("model.visual.blocks.0.mlp.linear_fc2.svh");
        auto ref2_full = xe2::exl3_unpack_matrix_bf16(reinterpret_cast<const uint16_t*>(tr2.data),
                                                      reinterpret_cast<const uint16_t*>(suh2.data),
                                                      reinterpret_cast<const uint16_t*>(svh2.data),
                                                      I_pad, D, 12);
        bool exact_fc2 = true;
        for (int r = 0; r < D; ++r) {
            for (int c = 0; c < I; ++c) {
                if (fc2_w[static_cast<size_t>(r) * I + c] != ref2_full[static_cast<size_t>(r) * I_pad + c]) {
                    exact_fc2 = false;
                }
            }
        }
        check(exact_fc2, "EXL3 mul1 padded mlp.linear_fc2 unpacks bit-identical to reference crop");
    }

    // 2. Split attn.{q,k,v}_proj EXL3 + bias fallback when attn.qkv is absent
    {
        auto entries = build_tiny_exl3_vision_entries(cfg, /*split_qkv=*/true);
        const std::string path = write_safetensors("exl3_vis_split_qkv", entries);
        xe2::SafetensorsStore st;
        st.open_file(path);
        std::string err;
        check(xe2::vision::validate_vision_safetensors(st, cfg, err),
              "Split Q/K/V EXL3 vision safetensors validates: " + err);
        std::vector<uint16_t> qkv_b(static_cast<size_t>(3 * D));
        xe2::vision::materialize_vision_tensor_bf16(st, cfg, "model.visual.blocks.0.attn.qkv.bias",
                                                    qkv_b.data(), qkv_b.size());
        check(qkv_b[0] == xe2::vision::f32_to_bf16_host(1.0f) &&
              qkv_b[D] == xe2::vision::f32_to_bf16_host(2.0f) &&
              qkv_b[2 * D] == xe2::vision::f32_to_bf16_host(3.0f),
              "Split Q/K/V bias stacks in [Q, K, V] order");
    }

    // 3. Fail-closed rejections: .mcg codebook, missing .mul1, unsupported dtype I8
    {
        auto entries = build_tiny_exl3_vision_entries(cfg, /*split_qkv=*/false);
        int32_t m = 1;
        entries.push_back({"model.visual.blocks.0.attn.proj.mcg", "I32", {}, to_bytes(std::vector<int32_t>{m})});
        xe2::SafetensorsStore st;
        st.open_file(write_safetensors("exl3_vis_bad_mcg", entries));
        std::string err;
        check(!xe2::vision::validate_vision_safetensors(st, cfg, err),
              "EXL3 .mcg vision codebook is rejected fail-closed");
    }
    {
        auto entries = build_tiny_exl3_vision_entries(cfg, /*split_qkv=*/false);
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [](const StEntry& x) { return x.name == "model.visual.blocks.0.attn.proj.mul1"; }),
                      entries.end());
        xe2::SafetensorsStore st;
        st.open_file(write_safetensors("exl3_vis_no_mul1", entries));
        std::string err;
        check(!xe2::vision::validate_vision_safetensors(st, cfg, err),
              "EXL3 vision tensor missing .mul1 is rejected fail-closed");
    }
    {
        auto entries = build_tiny_exl3_vision_entries(cfg, /*split_qkv=*/false);
        for (auto& x : entries) {
            if (x.name == "model.visual.blocks.0.norm1.bias") {
                x.dtype = "I8";
                x.bytes.resize(static_cast<size_t>(D), 0);
            }
        }
        xe2::SafetensorsStore st;
        st.open_file(write_safetensors("exl3_vis_bad_i8", entries));
        std::string err;
        check(!xe2::vision::validate_vision_safetensors(st, cfg, err),
              "Unsupported I8 dense vision tensor is rejected fail-closed");
    }
}

} // namespace

int main() {
    test_num_heads_zero_does_not_crash();
    test_geometry_must_be_positive();
    test_malformed_json_is_reported();
    test_wrong_types_are_rejected();
    test_valid_config_still_loads();
    test_missing_config_keeps_defaults();
    test_exl3_and_f16_vision_loading();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
