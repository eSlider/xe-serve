// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the NemotronH tensor map and header-only checkpoint validation (src/nemotron_h_layout.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DXE_SAFETENSORS_CPU_ONLY -Isrc tests/test_nemotron_h_layout_cpu.cpp
//       src/safetensors.cpp -o /tmp/t_nh_layout && /tmp/t_nh_layout [model_dir]
//
// Without arguments it checks the map against synthetic inventories. With a checkpoint directory (or
// XE_NEMOTRON_H_DIR) it also runs a shape-only dry run: config.json is parsed, every shard header is read through
// SafetensorsStore (mmap, header bytes only; byte ranges and duplicates are checked there), the index weight_map is
// compared with the shard contents, and every expected tensor must exist with the expected dtype and shape.
// No tensor data is read. What a failure means: the engine would load a checkpoint whose tensors it misreads.
#include "../src/nemotron_h_exl3.hpp"
#include "../src/nemotron_h_layout.hpp"
#include "../src/safetensors.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

using namespace xe2;
using Inventory = std::map<std::string, NemotronHTensorInfo>;

// Small but complete geometry: 4 layers (mamba, moe, attention, moe), 4 experts, GPTQ g8 or BF16.
static std::string tiny_config(bool gptq) {
    std::string q = gptq ? R"("quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 8, "sym": true,
      "desc_act": false, "modules_to_not_convert": ["backbone.embeddings", "lm_head"]},)" : "";
    return std::string("{") + q + R"(
      "model_type": "nemotron_h", "hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 96,
      "layer_norm_epsilon": 1e-5, "layers_block_type": ["mamba", "moe", "attention", "moe"],
      "mamba_num_heads": 8, "mamba_head_dim": 4, "n_groups": 2, "ssm_state_size": 8, "conv_kernel": 4,
      "chunk_size": 16, "mamba_hidden_act": "silu", "use_conv_bias": true,
      "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
      "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
      "moe_shared_expert_intermediate_size": 48, "n_shared_experts": 1, "routed_scaling_factor": 2.5,
      "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
      "num_nextn_predict_layers": 1, "mtp_layers_block_type": ["attention", "moe"]})";
}

static Inventory inventory_of(const NemotronHConfig& c) {
    Inventory inv;
    for (const auto& s : nemotron_h_expected_tensors(c)) inv[s.name] = {s.dtype, s.shape};
    return inv;
}

static std::string error_of(const NemotronHConfig& c, const Inventory& inv) {
    try { (void)validate_nemotron_h_tensors(c, inv); } catch (const std::exception& e) { return e.what(); }
    return "";
}

static void expect_reject(const NemotronHConfig& c, const Inventory& inv, const char* needle, const char* what) {
    const std::string e = error_of(c, inv);
    CHECK(!e.empty() && e.find(needle) != std::string::npos && e.find("fail-closed") != std::string::npos,
          "%s: expected rejection containing '%s', got '%s'", what, needle, e.c_str());
}

static void test_synthetic(bool gptq) {
    const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(tiny_config(gptq)));
    const Inventory good = inventory_of(c);
    // Count: 3 globals + 4 layer norms + mamba (2 linears + 6) + attention (4 linears) + 2 x moe (2 + 2 + 4 x 2 linears).
    const size_t per_linear = gptq ? 4 : 1;
    const size_t want = 3 + 4 + (2 * per_linear + 6) + 4 * per_linear + 2 * (2 + 2 * per_linear + 8 * per_linear);
    CHECK(good.size() == want, "tiny %s inventory %zu, expected %zu", gptq ? "gptq" : "bf16", good.size(), want);

    const NemotronHLayoutReport r = validate_nemotron_h_tensors(c, good);
    CHECK(r.matched == want && r.mtp_declared, "round trip");

    // Shapes of one linear, hand-derived: in_proj K = 64, N = z 32 + xBC (32 + 2*2*8) + dt 8 = 104.
    const std::string ip = "backbone.layers.0.mixer.in_proj";
    if (gptq) {
        CHECK(good.at(ip + ".qweight").shape == std::vector<int64_t>({8, 104}), "qweight [K/8, N]");
        CHECK(good.at(ip + ".qzeros").shape == std::vector<int64_t>({8, 13}), "qzeros [K/G, N/8]");
        CHECK(good.at(ip + ".scales").shape == std::vector<int64_t>({8, 104}) && good.at(ip + ".scales").dtype == "BF16",
              "scales [K/G, N] BF16");
        CHECK(good.at(ip + ".g_idx").shape == std::vector<int64_t>({64}) && good.at(ip + ".g_idx").dtype == "I32", "g_idx [K]");
    } else {
        CHECK(good.at(ip + ".weight").shape == std::vector<int64_t>({104, 64}), "bf16 weight [N, K]");
    }
    CHECK(good.at("backbone.layers.0.mixer.conv1d.weight").shape == std::vector<int64_t>({64, 1, 4}), "conv [CD, 1, k]");
    CHECK(good.at("backbone.layers.1.mixer.gate.e_score_correction_bias").dtype == "F32", "router bias F32");

    const std::string lin = gptq ? ".qweight" : ".weight";
    {
        Inventory inv = good;
        inv.erase("backbone.layers.3.mixer.experts.2.down_proj" + lin);
        expect_reject(c, inv, "missing tensor 'backbone.layers.3.mixer.experts.2.down_proj", "missing expert");
    }
    {
        Inventory inv = good;
        inv["backbone.layers.2.mixer.k_proj" + lin].shape[1] += 8;
        expect_reject(c, inv, "k_proj", "wrong shape");
    }
    {
        Inventory inv = good;
        inv["backbone.layers.0.mixer.A_log"].dtype = "F32";
        expect_reject(c, inv, "A_log' dtype F32", "wrong dtype");
    }
    {
        Inventory inv = good;
        inv["backbone.layers.1.mixer.experts.4.up_proj" + lin] = {"I32", {1}};
        expect_reject(c, inv, "unexpected tensor 'backbone.layers.1.mixer.experts.4", "expert past n_routed_experts");
    }
    {
        Inventory inv = good;
        inv["mtp.layers.0.norm.weight"] = {"BF16", {64}};
        expect_reject(c, inv, "MTP", "mtp tensor");
    }
    {
        Inventory inv = good;
        inv["backbone.layers.2.mixer.q_norm.weight"] = {"BF16", {16}};
        expect_reject(c, inv, "unexpected tensor 'backbone.layers.2.mixer.q_norm.weight'", "unknown q_norm");
    }
}

// gptq_sym4_g64: every linear input width must be a multiple of 64, so the tiny geometry is wider than above.
static std::string tiny_sym4_config(const std::string& quant_override = "") {
    const std::string q = quant_override.empty() ? R"({"quant_method": "gptq_sym4_g64", "bits": 4, "group_size": 64,
      "sym": true, "zero_point": 8, "scale_dtype": "bfloat16", "nibble_order": "xe2_dpas_interleaved",
      "experts_stacked": true, "modules_to_not_convert": ["backbone.embeddings", "lm_head"]})" : quant_override;
    return R"({"quantization_config": )" + q + R"(,
      "model_type": "nemotron_h", "hidden_size": 64, "num_hidden_layers": 4, "vocab_size": 96,
      "layer_norm_epsilon": 1e-5, "layers_block_type": ["mamba", "moe", "attention", "moe"],
      "mamba_num_heads": 16, "mamba_head_dim": 4, "n_groups": 2, "ssm_state_size": 8, "conv_kernel": 4,
      "chunk_size": 16, "mamba_hidden_act": "silu", "use_conv_bias": true,
      "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
      "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
      "moe_shared_expert_intermediate_size": 128, "n_shared_experts": 1, "routed_scaling_factor": 2.5,
      "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
      "num_nextn_predict_layers": 1, "mtp_layers_block_type": ["attention", "moe"]})";
}

static void test_synthetic_sym4() {
    const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(tiny_sym4_config()));
    CHECK(c.quant == NemotronHQuant::GptqSym4G64 && c.quant_group_size == 64, "sym4 parse");
    const Inventory good = inventory_of(c);
    // 3 globals + 4 norms + mamba (2 linears x 2 + 6) + attention (4 x 2) + 2 x moe (2 + shared 2 x 2 + stacked 4).
    const size_t want = 3 + 4 + (4 + 6) + 8 + 2 * (2 + 4 + 4);
    CHECK(good.size() == want, "tiny sym4 inventory %zu, expected %zu", good.size(), want);
    CHECK(validate_nemotron_h_tensors(c, good).matched == want, "sym4 round trip");

    // in_proj K = 64, N = z 64 + xBC (64 + 2*2*8) + dt 16 = 176.
    const std::string ip = "backbone.layers.0.mixer.in_proj";
    CHECK(good.at(ip + ".q_pack").shape == std::vector<int64_t>({8, 176}) && good.at(ip + ".q_pack").dtype == "I32",
          "q_pack I32 [K/8, N]");
    CHECK(good.at(ip + ".q_scale").shape == std::vector<int64_t>({1, 176}) && good.at(ip + ".q_scale").dtype == "BF16",
          "q_scale BF16 [K/64, N]");
    const std::string ex = "backbone.layers.3.mixer.experts.";
    CHECK(good.at(ex + "up_proj.q_pack").shape == std::vector<int64_t>({4, 8, 64}), "stacked up q_pack [E, H/8, I]");
    CHECK(good.at(ex + "down_proj.q_scale").shape == std::vector<int64_t>({4, 1, 64}), "stacked down q_scale [E, I/64, H]");

    {   // A GPTQ leftover is not part of the format.
        Inventory inv = good;
        inv[ip + ".qzeros"] = {"I32", {1, 22}};
        expect_reject(c, inv, "unexpected tensor 'backbone.layers.0.mixer.in_proj.qzeros'", "sym4 leftover qzeros");
    }
    {   // Per-expert (unstacked) tensors are refused; the stacked pair is required.
        Inventory inv = good;
        inv.erase(ex + "up_proj.q_pack");
        inv[ex + "0.up_proj.q_pack"] = {"I32", {8, 64}};
        expect_reject(c, inv, "missing tensor 'backbone.layers.3.mixer.experts.up_proj.q_pack'", "sym4 unstacked experts");
    }
    {
        Inventory inv = good;
        inv[ex + "down_proj.q_pack"].shape[0] = 3;
        expect_reject(c, inv, "experts.down_proj.q_pack' shape [3, 8, 64]", "sym4 expert count");
    }
    {
        Inventory inv = good;
        inv[ip + ".q_scale"].dtype = "F16";
        expect_reject(c, inv, "q_scale' dtype F16", "sym4 scale dtype");
    }

    // The declaration must be complete and exact.
    auto reject_cfg = [](const std::string& from, const std::string& to, const char* needle) {
        std::string q = R"({"quant_method": "gptq_sym4_g64", "bits": 4, "group_size": 64, "sym": true, "zero_point": 8,
          "scale_dtype": "bfloat16", "nibble_order": "xe2_dpas_interleaved", "experts_stacked": true,
          "modules_to_not_convert": ["backbone.embeddings", "lm_head"]})";
        const size_t p = q.find(from);
        if (p == std::string::npos) { std::printf("test bug: '%s'\n", from.c_str()); std::exit(2); }
        q.replace(p, from.size(), to);
        std::string e;
        try { (void)parse_nemotron_h_config(JsonParser::parse(tiny_sym4_config(q))); } catch (const std::exception& x) { e = x.what(); }
        CHECK(!e.empty() && e.find(needle) != std::string::npos && e.find("fail-closed") != std::string::npos,
              "sym4 config '%s' -> '%s': expected '%s', got '%s'", from.c_str(), to.c_str(), needle, e.c_str());
    };
    reject_cfg("\"group_size\": 64", "\"group_size\": 128", "group_size must be 64");
    reject_cfg("\"zero_point\": 8", "\"zero_point\": 7", "zero_point must be 8");
    reject_cfg("\"zero_point\": 8", "\"zero_point\": 0", "'zero_point' out of range");
    reject_cfg("\"zero_point\": 8,", "", "missing 'zero_point'");
    reject_cfg("\"scale_dtype\": \"bfloat16\"", "\"scale_dtype\": \"float16\"", "scale_dtype");
    reject_cfg("\"nibble_order\": \"xe2_dpas_interleaved\"", "\"nibble_order\": \"low_first\"", "nibble_order");
    reject_cfg("\"experts_stacked\": true", "\"experts_stacked\": false", "experts_stacked");
    reject_cfg("\"sym\": true", "\"sym\": false", "sym must be true");
    reject_cfg("\"bits\": 4", "\"bits\": 3", "bits must be 4");
    reject_cfg("\"sym\": true", "\"sym\": true, \"desc_act\": false", "unknown gptq_sym4_g64 quantization_config field 'desc_act'");
    reject_cfg("\"backbone.embeddings\", ", "", "modules_to_not_convert");
}

// nvfp4_modelopt declaration for a schedule, as the ModelOpt release writes it (module lists derived per layer).
static std::string nvfp4_decl(const std::vector<std::string>& sched, int E, bool mtp) {
    std::string fp8, nv, ign = "\"backbone.embeddings\"", ql;
    auto app = [](std::string& s, const std::string& x) { s += (s.empty() ? "" : ", ") + x; };
    for (size_t l = 0; l < sched.size(); ++l) {
        const std::string m = "backbone.layers." + std::to_string(l) + ".mixer.";
        if (sched[l] == "mamba") {
            for (const char* p : {"in_proj", "out_proj"}) {
                app(fp8, "\"" + m + p + "\"");
                app(ql, "\"" + m + p + "\": {\"quant_algo\": \"FP8\"}");
            }
            app(ign, "\"" + m + "conv1d\"");
        } else if (sched[l] == "attention") {
            for (const char* p : {"q_proj", "k_proj", "v_proj", "o_proj"}) app(ign, "\"" + m + p + "\"");
        } else {
            app(ign, "\"" + m + "gate\"");
            std::vector<std::string> mods = {m + "shared_experts.up_proj", m + "shared_experts.down_proj"};
            for (int e = 0; e < E; ++e) {
                mods.push_back(m + "experts." + std::to_string(e) + ".up_proj");
                mods.push_back(m + "experts." + std::to_string(e) + ".down_proj");
            }
            for (const auto& x : mods) {
                app(nv, "\"" + x + "\"");
                app(ql, "\"" + x + "\": {\"quant_algo\": \"W4A16_NVFP4\", \"group_size\": 16}");
            }
        }
    }
    app(nv, "\"lm_head\"");
    app(ql, "\"lm_head\": {\"quant_algo\": \"W4A16_NVFP4\", \"group_size\": 16}");
    if (mtp) app(ign, "\"mtp*\"");
    return R"({"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
      "producer": {"name": "modelopt", "version": "0.44.0rc5"},
      "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"},
      "ignore": [)" + ign + R"(],
      "config_groups": {"group_0": {"input_activations": {"dynamic": false, "num_bits": 8, "type": "float"},
          "weights": {"dynamic": false, "num_bits": 8, "type": "float"}, "targets": [)" + fp8 + R"(]},
        "group_1": {"weights": {"dynamic": false, "group_size": 16, "num_bits": 4, "type": "float"},
          "targets": [)" + nv + R"(]}},
      "quantized_layers": {)" + ql + "}}";
}

static const std::vector<std::string> kTinySched = {"mamba", "moe", "attention", "moe"};

static void test_synthetic_nvfp4() {
    const std::string decl = nvfp4_decl(kTinySched, 4, true);
    const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(tiny_sym4_config(decl)));
    CHECK(c.quant == NemotronHQuant::Nvfp4ModelOpt && c.quant_group_size == 16, "nvfp4 parse");
    const Inventory good = inventory_of(c);
    // 2 globals + lm_head 3 + 4 norms + mamba (2 x 3 + 6) + attention (4 + 2 kv scales)
    // + 2 x moe (2 router + shared 2 x 3 + 4 experts x 2 x 3) + MTP (8 + 6 + 4 experts x 2).
    const size_t want = 2 + 3 + 4 + 12 + 6 + 2 * (2 + 6 + 24) + (8 + 6 + 8);
    CHECK(good.size() == want, "tiny nvfp4 inventory %zu, expected %zu", good.size(), want);
    const NemotronHLayoutReport r = validate_nemotron_h_tensors(c, good);
    CHECK(r.matched == want, "nvfp4 round trip");

    // mamba_num_heads 16 x head_dim 4 = 64 inner; in_proj N = 64 + (64 + 2*2*8) + 16 = 176, K = 64.
    const std::string ip = "backbone.layers.0.mixer.in_proj.", up = "backbone.layers.1.mixer.experts.2.up_proj.",
                      dn = "backbone.layers.3.mixer.experts.0.down_proj.";
    CHECK(good.at(ip + "weight").dtype == "F8_E4M3" && good.at(ip + "weight").shape == std::vector<int64_t>({176, 64}),
          "fp8 weight [N, K]");
    CHECK(good.at(ip + "weight_scale").shape.empty() && good.at(ip + "input_scale").shape == std::vector<int64_t>({1}),
          "fp8 scalar weight_scale, [1] input_scale");
    CHECK(good.at(up + "weight").dtype == "U8" && good.at(up + "weight").shape == std::vector<int64_t>({64, 32}),
          "nvfp4 up weight U8 [I, H/2]");
    CHECK(good.at(dn + "weight_scale").dtype == "F8_E4M3" && good.at(dn + "weight_scale").shape == std::vector<int64_t>({64, 4}),
          "nvfp4 down weight_scale [H, I/16]");
    CHECK(good.at("lm_head.weight_scale_2").dtype == "F32" && good.at("lm_head.weight_scale_2").shape.empty(), "lm_head ws2");
    CHECK(good.at("backbone.layers.1.mixer.gate.weight").dtype == "F32", "router F32");
    CHECK(good.at("backbone.layers.2.mixer.q_proj.weight").dtype == "BF16", "attention BF16");

    auto mut = [&](const char* what, const char* needle, auto&& edit) {
        Inventory inv = good;
        edit(inv);
        expect_reject(c, inv, needle, what);
    };
    mut("ws dtype", "weight_scale' dtype F8_E5M2", [&](Inventory& i) { i[dn + "weight_scale"].dtype = "F8_E5M2"; });
    mut("ws2 shape", "weight_scale_2' shape [1]", [&](Inventory& i) { i[up + "weight_scale_2"].shape = {1}; });
    mut("no input_scale", "missing tensor 'backbone.layers.0.mixer.in_proj.input_scale'", [&](Inventory& i) { i.erase(ip + "input_scale"); });
    mut("bf16 router", "gate.weight' dtype BF16", [&](Inventory& i) { i["backbone.layers.1.mixer.gate.weight"].dtype = "BF16"; });
    mut("packed K", "weight' shape [64, 64]", [&](Inventory& i) { i[up + "weight"].shape = {64, 64}; });
    mut("mtp missing", "missing tensor 'mtp.layers.1.mixer.experts.3.down_proj.weight'",
        [&](Inventory& i) { i.erase("mtp.layers.1.mixer.experts.3.down_proj.weight"); });
    mut("mtp extra", "unexpected tensor 'mtp.layers.2.norm.weight'", [&](Inventory& i) { i["mtp.layers.2.norm.weight"] = {"BF16", {64}}; });
    mut("expert input_scale", "unexpected tensor", [&](Inventory& i) { i[up + "input_scale"] = {"F32", {1}}; });

    // The declaration must match the schedule exactly.
    auto reject_decl = [&](const std::string& from, const std::string& to, const char* needle) {
        std::string q = decl;
        const size_t p = q.find(from);
        if (p == std::string::npos) { std::printf("test bug: '%s'\n", from.c_str()); std::exit(2); }
        q.replace(p, from.size(), to);
        std::string e;
        try { (void)parse_nemotron_h_config(JsonParser::parse(tiny_sym4_config(q))); } catch (const std::exception& x) { e = x.what(); }
        CHECK(!e.empty() && e.find(needle) != std::string::npos && e.find("fail-closed") != std::string::npos,
              "nvfp4 decl '%s' -> '%s': expected '%s', got '%s'", from.c_str(), to.c_str(), needle, e.c_str());
    };
    const std::string q1 = "\"backbone.layers.1.mixer.experts.0.up_proj\": {\"quant_algo\": \"W4A16_NVFP4\", \"group_size\": 16}";
    reject_decl("\"MIXED_PRECISION\"", "\"NVFP4\"", "quant_algo must be 'MIXED_PRECISION'");
    reject_decl("\"quant_algo\": \"MIXED_PRECISION\",", "\"quant_algo\": \"MIXED_PRECISION\", \"awq_block_size\": 64,", "unknown modelopt");
    reject_decl("\"name\": \"modelopt\"", "\"name\": \"other\"", "producer");
    reject_decl("\"kv_cache_scheme\": {\"dynamic\": false, \"num_bits\": 8", "\"kv_cache_scheme\": {\"dynamic\": false, \"num_bits\": 16",
                "kv_cache_scheme");
    reject_decl(q1, "\"backbone.layers.1.mixer.experts.0.up_proj\": {\"quant_algo\": \"W4A16_NVFP4\", \"group_size\": 32}",
                "experts.0.up_proj' must be");
    reject_decl(q1 + ", ", "", "quantized_layers is missing 'backbone.layers.1.mixer.experts.0.up_proj'");
    reject_decl("\"quantized_layers\": {", "\"quantized_layers\": {\"backbone.layers.2.mixer.q_proj\": {\"quant_algo\": \"FP8\"}, ",
                "unexpected module 'backbone.layers.2.mixer.q_proj'");
    reject_decl("\"input_activations\": {\"dynamic\": false", "\"input_activations\": {\"dynamic\": true", "input_activations");
    reject_decl("\"weights\": {\"dynamic\": false, \"group_size\": 16, \"num_bits\": 4, \"type\": \"float\"}",
                "\"input_activations\": {\"dynamic\": false, \"num_bits\": 4, \"type\": \"float\"}, "
                "\"weights\": {\"dynamic\": false, \"group_size\": 16, \"num_bits\": 4, \"type\": \"float\"}",
                "weight-only");
    reject_decl(", \"lm_head\"]", "]", "NVFP4 targets must be exactly");
    reject_decl(", \"mtp*\"", "", "ignore must list exactly");
    reject_decl("\"ignore\": [", "\"ignore\": [\"backbone.norm_f\", ", "ignore must list exactly");
    reject_decl("\"ignore\": [", "\"ignore\": [\"backbone.embeddings\", ", "twice");
    reject_decl("\"config_groups\": {", "\"config_groups\": {\"group_9\": {\"weights\": {}, \"targets\": []}, ", "exactly 2 groups");
    reject_decl("\"producer\": {\"name\": \"modelopt\", \"version\": \"0.44.0rc5\"},", "", "missing 'producer'");
}

// Reference dequantization: hand-packed words in the XeBit4 order decode to the codes that were packed.
static void test_sym4_dequant() {
    const int64_t K = 128, N = 3;
    std::vector<uint32_t> qp((K / 8) * N, 0);
    std::vector<uint16_t> qs((K / 64) * N);
    auto code = [](int64_t k, int64_t n) { return (int)((k * 7 + n * 5 + k / 9) % 16) - 8; };
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            const int j = (int)(k % 8);
            const int shift = j < 4 ? 8 * j : 8 * (j - 4) + 4;  // byte b: low nibble k = b, high nibble k = b + 4
            qp[(k / 8) * N + n] |= (uint32_t)(code(k, n) + 8) << shift;
        }
    }
    // BF16 scales 2^-7 (0x3C00), -0.75 (0xBF40), 3.0 (0x4040), 2^-7 + 2^-14 (0x3C01).
    const uint16_t sv[4] = {0x3C00, 0xBF40, 0x4040, 0x3C01};
    const float sf[4] = {0.0078125f, -0.75f, 3.0f, 0.0078125f + 0.0078125f / 128.0f};
    for (size_t i = 0; i < qs.size(); ++i) qs[i] = sv[i % 4];
    int bad = 0;
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            const float want = sf[((k / 64) * N + n) % 4] * (float)code(k, n);
            const float got = gptq_sym4_g64_weight(qp.data(), qs.data(), N, k, n);
            bad += std::memcmp(&want, &got, sizeof want) != 0;
        }
    }
    CHECK(bad == 0, "sym4 dequant: %d of %lld weights differ", bad, (long long)(K * N));
    // The packed word for k = 0..7, n = 0 decodes positionally: k = 1 at bits 8..11, k = 4 at bits 4..7.
    CHECK(((qp[0] >> 8) & 0xF) == (uint32_t)(code(1, 0) + 8) && ((qp[0] >> 4) & 0xF) == (uint32_t)(code(4, 0) + 8),
          "sym4 nibble positions");
}

// xebit4_mixed: hidden 256, mamba inner 128, q_dim 128, shared 384 (all multiples of 128); moe_intermediate 80 is padded
// to 128 for the down_proj input.
static std::string sign_sha(int K) {
    const std::vector<int8_t> s = make_hadamard_signs(K, 101, "", false);
    return sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

static std::string xmix_quant() {
    return std::string(R"({"quant_method": "xebit4_mixed", "format_version": "xebit_nemotron_h/1", "group_size": 16,
      "had_block": 128, "had_seed": 101, "routed_down_k_pad": 128, "experts_stacked": true, "solver": "rtn",
      "module_formats": {"experts.up_proj": "xebit4_had128", "experts.down_proj": "xebit4_had128",
        "shared_experts.up_proj": "int8_had128", "shared_experts.down_proj": "int8_had128",
        "mamba.in_proj": "int8_had128", "mamba.out_proj": "int8_had128", "attention.q_proj": "int8_had128",
        "attention.k_proj": "int8_had128", "attention.v_proj": "int8_had128", "attention.o_proj": "int8_had128"},
      "hadamard_sign_sha256": {"128": ")") + sign_sha(128) + R"(", "256": ")" + sign_sha(256) + R"(", "384": ")" +
           sign_sha(384) + R"("},
      "modules_to_not_convert": ["backbone.embeddings", "lm_head"]})";
}

static std::string tiny_xmix_config(const std::string& q) {
    return R"({"quantization_config": )" + q + R"(,
      "model_type": "nemotron_h", "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 96,
      "layer_norm_epsilon": 1e-5, "layers_block_type": ["mamba", "moe", "attention", "moe"],
      "mamba_num_heads": 32, "mamba_head_dim": 4, "n_groups": 2, "ssm_state_size": 8, "conv_kernel": 4,
      "chunk_size": 16, "mamba_hidden_act": "silu", "use_conv_bias": true,
      "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
      "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 80,
      "moe_shared_expert_intermediate_size": 384, "n_shared_experts": 1, "routed_scaling_factor": 2.5,
      "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
      "num_nextn_predict_layers": 1, "mtp_layers_block_type": ["attention", "moe"]})";
}

static void test_synthetic_xmix() {
    const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(tiny_xmix_config(xmix_quant())));
    CHECK(c.quant == NemotronHQuant::XeBit4Mixed && c.quant_group_size == 16 && c.routed_down_k_pad == 128, "xmix parse");
    const Inventory good = inventory_of(c);
    // 3 globals + 4 norms + mamba (2 linears x 2 + 6) + attention (4 x 2) + 2 x moe (2 + shared 2 x 2 + stacked 2 x 3).
    const size_t want = 3 + 4 + (4 + 6) + 8 + 2 * (2 + 4 + 6);
    CHECK(good.size() == want, "tiny xmix inventory %zu, expected %zu", good.size(), want);
    CHECK(validate_nemotron_h_tensors(c, good).matched == want, "xmix round trip");
    const std::string ex = "backbone.layers.3.mixer.experts.";
    CHECK(good.at(ex + "up_proj.q_pack").shape == std::vector<int64_t>({4, 32, 80}), "up q_pack [E, H/8, I]");
    CHECK(good.at(ex + "up_proj.u_pack").shape == std::vector<int64_t>({4, 4, 80}) && good.at(ex + "up_proj.u_pack").dtype == "U16",
          "up u_pack U16 [E, H/64, I]");
    CHECK(good.at(ex + "down_proj.q_pack").shape == std::vector<int64_t>({4, 16, 256}), "down q_pack [E, Kpad/8, H]");
    CHECK(good.at(ex + "down_proj.u_pack").shape == std::vector<int64_t>({4, 2, 256}), "down u_pack [E, Kpad/64, H]");
    CHECK(good.at(ex + "down_proj.d_row").shape == std::vector<int64_t>({4, 256}) && good.at(ex + "down_proj.d_row").dtype == "F32",
          "down d_row F32 [E, H]");
    const std::string ip = "backbone.layers.0.mixer.in_proj";  // N = 128 + (128 + 32) + 32 = 320, K = 256
    CHECK(good.at(ip + ".i8_weight").shape == std::vector<int64_t>({320, 256}) && good.at(ip + ".i8_weight").dtype == "I8",
          "int8 weight I8 [N, K]");
    CHECK(good.at(ip + ".i8_scale").shape == std::vector<int64_t>({320}), "int8 scale F32 [N]");
    {   // An unpadded down_proj (K = 80) is not the declared layout.
        Inventory inv = good;
        inv[ex + "down_proj.q_pack"].shape = {4, 10, 256};
        expect_reject(c, inv, "experts.down_proj.q_pack' shape [4, 10, 256]", "xmix unpadded down");
    }
    {
        Inventory inv = good;
        inv[ip + ".weight"] = {"BF16", {320, 256}};
        expect_reject(c, inv, "unexpected tensor 'backbone.layers.0.mixer.in_proj.weight'", "xmix leftover BF16 weight");
    }
    {
        Inventory inv = good;
        inv[ex + "up_proj.u_pack"].dtype = "BF16";
        expect_reject(c, inv, "u_pack' dtype BF16", "xmix u_pack dtype");
    }

    auto reject_cfg = [](const std::string& from, const std::string& to, const char* needle) {
        std::string q = xmix_quant();
        const size_t p = q.find(from);
        if (p == std::string::npos) { std::printf("test bug: '%s'\n", from.c_str()); std::exit(2); }
        q.replace(p, from.size(), to);
        std::string e;
        try { (void)parse_nemotron_h_config(JsonParser::parse(tiny_xmix_config(q))); } catch (const std::exception& x) { e = x.what(); }
        CHECK(!e.empty() && e.find(needle) != std::string::npos && e.find("fail-closed") != std::string::npos,
              "xmix config '%s' -> '%s': expected '%s', got '%s'", from.c_str(), to.c_str(), needle, e.c_str());
    };
    reject_cfg("\"routed_down_k_pad\": 128", "\"routed_down_k_pad\": 80", "routed_down_k_pad 80 must be 128");
    reject_cfg("\"routed_down_k_pad\": 128,", "", "missing 'routed_down_k_pad'");
    reject_cfg("\"experts.down_proj\": \"xebit4_had128\"", "\"experts.down_proj\": \"xebit4_had64\"", "module_formats");
    reject_cfg("\"mamba.in_proj\": \"int8_had128\", ", "", "module_formats");
    reject_cfg("\"group_size\": 16", "\"group_size\": 32", "group_size must be 16");
    reject_cfg("\"had_seed\": 101", "\"had_seed\": 7", "had_seed must be 101");
    reject_cfg("\"solver\": \"rtn\"", "\"solver\": \"gptq\"", "solver must be 'rtn'");
    reject_cfg("\"format_version\": \"xebit_nemotron_h/1\"", "\"format_version\": \"xebit_nemotron_h/2\"", "format_version");
    reject_cfg("\"solver\": \"rtn\"", "\"solver\": \"rtn\", \"bits\": 4", "unknown xebit4_mixed quantization_config field 'bits'");
    reject_cfg("\"128\": \"" + sign_sha(128) + "\", ", "", "must list exactly the rotated input widths");
    reject_cfg(sign_sha(256), sign_sha(384), "SHA-256 mismatch for K=256");
    reject_cfg("\"backbone.embeddings\", ", "", "modules_to_not_convert");
}

// Reference dequantization: hand-packed XeBit4 words and u nibbles decode to d_row * u * q, bit for bit.
static void test_xebit4_dequant() {
    const int64_t K = 128, N = 3;
    std::vector<uint32_t> qp((K / 8) * N, 0);
    std::vector<uint16_t> up((K / 64) * N, 0);
    const float d[3] = {0.001953125f, -0.3f, 1.7e-3f};
    auto code = [](int64_t k, int64_t n) { return (int)((k * 7 + n * 5 + k / 9) % 16) - 8; };
    auto mult = [](int64_t g, int64_t n) { return (int)((g * 3 + n * 11) % 16) + 1; };  // u in 1..16
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            const int j = (int)(k % 8);
            qp[(k / 8) * N + n] |= (uint32_t)(code(k, n) + 8) << (j < 4 ? 8 * j : 8 * (j - 4) + 4);
        }
    }
    for (int64_t g = 0; g < K / 16; ++g) {
        for (int64_t n = 0; n < N; ++n) up[(g / 4) * N + n] |= (uint16_t)((mult(g, n) - 1) << (4 * (g % 4)));
    }
    int bad = 0;
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            const float want = d[n] * (float)(code(k, n) * mult(k / 16, n));
            const float got = xebit4_weight(qp.data(), up.data(), d, N, k, n);
            bad += std::memcmp(&want, &got, sizeof want) != 0;
        }
    }
    CHECK(bad == 0, "xebit4 dequant: %d of %lld weights differ", bad, (long long)(K * N));
    const int8_t w[4] = {-127, 0, 5, 127};
    const float sc[2] = {0.5f, 0.25f};
    CHECK(int8_had128_weight(w, sc, 2, 1, 1) == 31.75f && int8_had128_weight(w, sc, 2, 0, 0) == -63.5f, "int8 dequant");
}

// NVFP4 decoding: every E2M1 and E4M3 code against the arithmetic definition (sign, exponent with bias 1 / 7,
// subnormals at the minimum exponent), and a hand-packed row through nvfp4_weight.
static void test_nvfp4_dequant() {
    static const float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int bad = 0;
    for (uint32_t c = 0; c < 16; ++c) {
        const float want = (c & 8 ? -1.0f : 1.0f) * kE2M1[c & 7], got = nvfp4_e2m1(c);
        bad += std::memcmp(&want, &got, sizeof want) != 0;
    }
    CHECK(bad == 0, "e2m1: %d of 16 codes differ", bad);
    bad = 0;
    for (uint32_t c = 0; c < 256; ++c) {
        if ((c & 0x7F) == 0x7F) continue;  // NaN codes, rejected at load
        const int e = (int)((c >> 3) & 0xF), m = (int)(c & 7);
        const float mag = e == 0 ? std::ldexp((float)m / 8.0f, -6) : std::ldexp(1.0f + (float)m / 8.0f, e - 7);
        const float want = (c & 0x80) ? -mag : mag, got = nvfp4_e4m3(c);
        bad += std::memcmp(&want, &got, sizeof want) != 0;
    }
    CHECK(bad == 0, "e4m3: %d of 254 codes differ", bad);
    CHECK(nvfp4_e4m3(0x7E) == 448.0f && nvfp4_e4m3(0x01) == 0x1p-9f, "e4m3 max 448, min subnormal 2^-9");

    // One row, K = 32: codes k % 16, block scales 0x38 (1.0) and 0x31 (0.5625 = 2^-1 * 1.125), ws2 = 0.1f.
    uint8_t w[16], ws[2] = {0x38, 0x31};
    for (int b = 0; b < 16; ++b) w[b] = (uint8_t)(((2 * b + 1) % 16) << 4 | ((2 * b) % 16));
    bad = 0;
    for (int k = 0; k < 32; ++k) {
        const float want = (kE2M1[(k % 16) & 7] * ((k % 16) & 8 ? -1.0f : 1.0f) * (k < 16 ? 1.0f : 0.5625f)) * 0.1f;
        const float got = nvfp4_weight(w, ws, 0.1f, 32, 0, k);
        bad += std::memcmp(&want, &got, sizeof want) != 0;
    }
    CHECK(bad == 0, "nvfp4_weight: %d of 32 weights differ", bad);
}

// Shape-only dry run on a real checkpoint directory.
static void dry_run(const std::string& dir) {
    std::ifstream in(dir + "/config.json");
    CHECK((bool)in, "cannot open %s/config.json", dir.c_str());
    if (!in) return;
    NemotronHConfig c =
        parse_nemotron_h_config(JsonParser::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>())));
    if (c.quant == NemotronHQuant::Exl3Mul1) nemotron_h_attach_exl3(c, Exl3Config::load_dir(dir));  // per-linear bitrates

    SafetensorsStore st;
    st.open_dir(dir);
    Inventory inv;
    for (const auto& kv : st.tensors()) inv[kv.first] = {kv.second.dtype, kv.second.shape};

    // The index weight_map names the same tensor set and the shard each tensor lives in.
    std::ifstream idx(dir + "/model.safetensors.index.json");
    if (idx) {
        const JsonVal j = JsonParser::parse(std::string((std::istreambuf_iterator<char>(idx)), std::istreambuf_iterator<char>()));
        const auto& wm = j.at("weight_map").obj;
        size_t wrong_shard = 0, absent = 0;
        for (const auto& kv : wm) {
            if (!st.has(kv.first)) { ++absent; continue; }
            const std::string& path = st.file_path(st.get(kv.first).file_idx);
            const std::string base = path.substr(path.find_last_of('/') + 1);
            wrong_shard += base != kv.second.as_str();
        }
        CHECK(wm.size() == inv.size() && absent == 0 && wrong_shard == 0,
              "index: %zu entries vs %zu tensors, %zu absent, %zu in another shard", wm.size(), inv.size(), absent, wrong_shard);
    }

    std::string err;
    NemotronHLayoutReport r;
    try { r = validate_nemotron_h_tensors(c, inv); } catch (const std::exception& e) { err = e.what(); }
    CHECK(err.empty(), "dry run rejected: %s", err.c_str());
    if (err.empty()) {
        std::printf("dry run: %zu shards, %zu/%zu tensors match (dtype + shape), %.2f GiB by header, quant=%s g%d, "
                    "MTP declared=%d present=%d\n",
                    st.num_files(), r.matched, r.expected, (double)r.bytes / (1ull << 30),
                    quant_name(c.quant), c.quant_group_size, (int)r.mtp_declared,
                    (int)(c.quant == NemotronHQuant::Nvfp4ModelOpt && r.mtp_declared));
    }
}

int main(int argc, char** argv) {
    test_synthetic(true);
    test_synthetic(false);
    test_synthetic_sym4();
    test_sym4_dequant();
    test_synthetic_xmix();
    test_xebit4_dequant();
    test_synthetic_nvfp4();
    test_nvfp4_dequant();

    // The published 3.5-Lightning geometry with GPTQ g64 expects 24,255 tensors (3 + 52 + 23 x 14 + 6 x 16 + 23 x 1034).
    {
        const char* cfg = R"({"model_type": "nemotron_h", "hidden_size": 2688, "num_hidden_layers": 52, "vocab_size": 131072,
          "layer_norm_epsilon": 1e-5, "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
          "mamba_num_heads": 64, "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4,
          "chunk_size": 128, "mamba_hidden_act": "silu", "use_conv_bias": true, "num_attention_heads": 32,
          "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
          "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "n_shared_experts": 1,
          "routed_scaling_factor": 2.5, "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
          "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 64, "sym": true, "desc_act": false}})";
        const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(cfg));
        const auto v = nemotron_h_expected_tensors(c);
        CHECK(v.size() == 24255, "published GPTQ inventory %zu", v.size());
        // Expert 127 of the last MoE layer: up K=2688 -> N=1856.
        bool found = false;
        for (const auto& s : v) {
            if (s.name == "backbone.layers.51.mixer.experts.127.up_proj.qweight") {
                found = s.shape == std::vector<int64_t>({336, 1856}) && s.key == "L51.moe.E127.up.qweight";
            }
        }
        CHECK(found, "last expert qweight [336, 1856] keyed L51.moe.E127.up.qweight");
    }

    // The same geometry in gptq_sym4_g64: 3 + 52 + 23 x 10 + 6 x 8 + 23 x 10 = 563 tensors.
    {
        const char* cfg = R"({"model_type": "nemotron_h", "hidden_size": 2688, "num_hidden_layers": 52, "vocab_size": 131072,
          "layer_norm_epsilon": 1e-5, "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
          "mamba_num_heads": 64, "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4,
          "chunk_size": 128, "mamba_hidden_act": "silu", "use_conv_bias": true, "num_attention_heads": 32,
          "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
          "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "n_shared_experts": 1,
          "routed_scaling_factor": 2.5, "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
          "quantization_config": {"quant_method": "gptq_sym4_g64", "bits": 4, "group_size": 64, "sym": true,
            "zero_point": 8, "scale_dtype": "bfloat16", "nibble_order": "xe2_dpas_interleaved", "experts_stacked": true,
            "modules_to_not_convert": ["backbone.embeddings", "lm_head"]}})";
        const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(cfg));
        const auto v = nemotron_h_expected_tensors(c);
        CHECK(v.size() == 563, "published gptq_sym4_g64 inventory %zu", v.size());
        bool found = false;
        for (const auto& s : v) {
            if (s.name == "backbone.layers.51.mixer.experts.down_proj.q_pack") {
                found = s.shape == std::vector<int64_t>({128, 232, 2688}) && s.key == "L51.moe.experts.down.q_pack";
            }
        }
        CHECK(found, "stacked down q_pack [128, 232, 2688] keyed L51.moe.experts.down.q_pack");
    }

    // The same geometry in xebit4_mixed: 3 + 52 + 23 x 10 (mamba) + 6 x 8 (attention) + 23 x 12 (moe) = 609 tensors.
    {
        const char* head = R"({"model_type": "nemotron_h", "hidden_size": 2688, "num_hidden_layers": 52, "vocab_size": 131072,
          "layer_norm_epsilon": 1e-5, "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
          "mamba_num_heads": 64, "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4,
          "chunk_size": 128, "mamba_hidden_act": "silu", "use_conv_bias": true, "num_attention_heads": 32,
          "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
          "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "n_shared_experts": 1,
          "routed_scaling_factor": 2.5, "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
          "quantization_config": )";
        std::string q = xmix_quant();
        q.replace(q.find("\"routed_down_k_pad\": 128"), 24, "\"routed_down_k_pad\": 1920");
        const size_t a = q.find("\"hadamard_sign_sha256\""), b = q.find("},", a) + 2;
        q.replace(a, b - a, "\"hadamard_sign_sha256\": {\"1920\": \"" + sign_sha(1920) + "\", \"2688\": \"" + sign_sha(2688) +
                  "\", \"3712\": \"" + sign_sha(3712) + "\", \"4096\": \"" + sign_sha(4096) + "\"},");
        const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(std::string(head) + q + "}"));
        const auto v = nemotron_h_expected_tensors(c);
        CHECK(v.size() == 609, "published xebit4_mixed inventory %zu", v.size());
        bool found = false;
        for (const auto& s : v) {
            if (s.name == "backbone.layers.51.mixer.experts.down_proj.q_pack") {
                found = s.shape == std::vector<int64_t>({128, 240, 2688}) && s.key == "L51.moe.experts.down.q_pack";
            }
        }
        CHECK(found, "stacked padded down q_pack [128, 240, 2688] keyed L51.moe.experts.down.q_pack");
    }

    // The published geometry in nvfp4_modelopt: 3 globals + 52 norms + 23 mamba x 12 + 6 attention x 6
    // + 23 moe x (2 + 6 + 128 x 6) + MTP 270 = 18,487 tensors, the inventory of the official release.
    {
        std::vector<std::string> sched;
        for (char ch : std::string("MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME")) {
            sched.push_back(ch == 'M' ? "mamba" : ch == 'E' ? "moe" : "attention");
        }
        const std::string cfg = R"({"model_type": "nemotron_h", "hidden_size": 2688, "num_hidden_layers": 52, "vocab_size": 131072,
          "layer_norm_epsilon": 1e-5, "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
          "mamba_num_heads": 64, "mamba_head_dim": 64, "n_groups": 8, "ssm_state_size": 128, "conv_kernel": 4,
          "chunk_size": 128, "mamba_hidden_act": "silu", "use_conv_bias": true, "num_attention_heads": 32,
          "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 128, "num_experts_per_tok": 6,
          "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "n_shared_experts": 1,
          "routed_scaling_factor": 2.5, "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "mlp_hidden_act": "relu2",
          "num_nextn_predict_layers": 1, "mtp_layers_block_type": ["attention", "moe"],
          "quantization_config": )" + nvfp4_decl(sched, 128, true) + "}";
        const NemotronHConfig c = parse_nemotron_h_config(JsonParser::parse(cfg));
        const auto v = nemotron_h_expected_tensors(c);
        CHECK(v.size() == 18487, "published nvfp4_modelopt inventory %zu", v.size());
        bool found = false;
        for (const auto& s : v) {
            if (s.name == "backbone.layers.51.mixer.experts.127.down_proj.weight_scale") {
                found = s.shape == std::vector<int64_t>({2688, 116}) && s.dtype == "F8_E4M3" && s.key == "L51.moe.E127.down.weight_scale";
            }
        }
        CHECK(found, "last expert down weight_scale F8_E4M3 [2688, 116] keyed L51.moe.E127.down.weight_scale");
    }

    const char* dir = argc > 1 ? argv[1] : std::getenv("XE_NEMOTRON_H_DIR");
    if (dir && *dir) {
        try { dry_run(dir); } catch (const std::exception& e) { CHECK(false, "dry run threw: %s", e.what()); }
    } else {
        std::printf("dry run: skipped (pass a model dir or set XE_NEMOTRON_H_DIR)\n");
    }
    std::printf("%s: %d checks, %d failed\n", g_failed ? "FAIL" : "PASS", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
