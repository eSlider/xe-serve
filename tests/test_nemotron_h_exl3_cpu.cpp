// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the NemotronH EXL3 (mul1) checkpoint contract: src/nemotron_h_config.hpp (quantization_config),
// src/nemotron_h_exl3.hpp (per-linear bitrates, mul1 marker, padding, router conversion), src/nemotron_h_layout.hpp
// (expected tensors), and the two ways the engine runs an EXL3 linear:
//   - the dense spine unpacked to int8_had128 (exl3_unpack_part_to_i8_had128 + the engine's FWHT128 input rotation);
//   - routed experts / lm_head as native mul1 trellis: A = fp16(H128(x * suh)), u = A^T T, y = svh * H128(u), with the
//     svh of padded output columns zeroed so those columns are exactly 0.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DXE_SAFETENSORS_CPU_ONLY -Isrc tests/test_nemotron_h_exl3_cpu.cpp
//     -lpthread -o /tmp/t_nh_exl3 && /tmp/t_nh_exl3
//
// What a failure means: an EXL3 checkpoint the engine cannot run exactly would load, a valid one would be refused, or
// a linear would compute something other than the exllamav3 weight W = diag(suh) H T H diag(svh).
#include "../src/hadamard_signs.hpp"
#include "../src/json_mini.hpp"
#include "../src/nemotron_h_config.hpp"
#include "../src/nemotron_h_exl3.hpp"
#include "../src/nemotron_h_layout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, ...)                                                                                                \
    do {                                                                                                                \
        ++g_checks;                                                                                                     \
        if (!(cond)) {                                                                                                  \
            ++g_failed;                                                                                                 \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                            \
            std::printf(__VA_ARGS__);                                                                                   \
            std::printf("\n");                                                                                          \
        }                                                                                                               \
    } while (0)

static bool throws(const std::function<void()>& fn, const char* needle = nullptr) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (needle != nullptr && std::string(e.what()).find(needle) == std::string::npos) {
            std::printf("  (threw, but '%s' lacks '%s')\n", e.what(), needle);
            return false;
        }
        return true;
    }
    return false;
}

// Field values of the public NVIDIA-Nemotron-3.5-Lightning-30B-A3B config.json, plus the quantization_config of the
// public EXL3 4.0 bpw release (exllamav3 1.4.2).
static const char* kBase = R"({
  "architectures": ["NemotronHForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 1,
  "chunk_size": 128, "conv_kernel": 4, "dtype": "bfloat16", "eos_token_id": [2, 11], "expand": 2, "head_dim": 128,
  "hidden_dropout": 0.0, "hidden_size": 2688, "initializer_range": 0.02, "intermediate_size": 1856,
  "layer_norm_epsilon": 1e-05,
  "layers_block_type": ["mamba","moe","mamba","moe","mamba","attention","moe","mamba","moe","mamba","moe","mamba",
    "attention","moe","mamba","moe","mamba","moe","mamba","attention","moe","mamba","moe","mamba","moe","mamba",
    "attention","moe","mamba","moe","mamba","moe","mamba","attention","moe","mamba","moe","mamba","moe","mamba","moe",
    "mamba","attention","moe","mamba","moe","mamba","moe","mamba","moe","mamba","moe"],
  "mamba_head_dim": 64, "mamba_hidden_act": "silu", "mamba_num_heads": 64, "mamba_proj_bias": false,
  "mamba_ssm_cache_dtype": "float32", "max_position_embeddings": 262144, "mlp_bias": false, "mlp_hidden_act": "relu2",
  "model_type": "nemotron_h", "moe_intermediate_size": 1856, "moe_latent_size": null,
  "moe_shared_expert_intermediate_size": 3712, "moe_shared_expert_overlap": true,
  "mtp_layers_block_type": ["attention", "moe"], "n_group": 1, "n_groups": 8, "n_routed_experts": 128,
  "n_shared_experts": 1, "norm_eps": 1e-05, "norm_topk_prob": true, "num_attention_heads": 32,
  "num_experts_per_tok": 6, "num_hidden_layers": 52, "num_key_value_heads": 2, "num_logits_to_keep": 1,
  "num_nextn_predict_layers": 1, "pad_token_id": 0, "partial_rotary_factor": 1.0, "rescale_prenorm_residual": true,
  "residual_in_fp32": false, "rope_theta": 10000, "routed_scaling_factor": 2.5, "sliding_window": null,
  "ssm_state_size": 128, "tie_word_embeddings": false, "time_step_floor": 0.0001, "time_step_max": 0.1,
  "time_step_min": 0.001, "topk_group": 1, "transformers_version": "4.57.6", "use_bias": false, "use_cache": true,
  "use_conv_bias": true, "use_mamba_kernels": true, "vocab_size": 131072
})";

static const char* kExl3 = R"("quantization_config": {"quant_method": "exl3", "version": "1.4.2", "bits": 4.09,
  "head_bits": 6, "calibration": {"rows": 250, "cols": 2048}, "out_scales": "always", "codebook": "mul1"}, )";

static std::string with_quant(const std::string& q) {
    std::string s = kBase;
    const size_t p = s.find("\"architectures\"");
    return s.insert(p, q);
}

static NemotronHConfig parse(const std::string& txt) { return parse_nemotron_h_config(JsonParser::parse(txt)); }

static std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t p = s.find(from);
    if (p == std::string::npos) {
        std::printf("test bug: '%s' not found\n", from.c_str());
        std::exit(2);
    }
    return s.replace(p, from.size(), to);
}

// --- 1. quantization_config --------------------------------------------------------------------------------------
static void test_config() {
    const NemotronHConfig c = parse(with_quant(kExl3));
    CHECK(c.quant == NemotronHQuant::Exl3Mul1, "exl3 config parses as Exl3Mul1");
    CHECK(std::string(quant_name(c.quant)) == "exl3_mul1", "quant name is exl3_mul1");
    CHECK(c.routed_down_k_pad == 1920, "routed down_proj K pads 1856 -> 1920 (got %d)", c.routed_down_k_pad);
    CHECK(c.exl3_bits2.empty(), "bitrates are attached from quantization_config.json, not config.json");

    CHECK(throws([] { parse(with_quant(replace_once(kExl3, "\"mul1\"", "\"mcg\""))); }, "mul1"),
          "codebook mcg is refused");
    CHECK(throws([] { parse(with_quant(replace_once(kExl3, "\"always\"", "\"never\""))); }, "out_scales"),
          "out_scales other than always is refused");
    CHECK(throws([] { parse(with_quant(replace_once(kExl3, "\"head_bits\": 6,", "\"head_bits\": 6, \"tp\": 2,"))); },
                 "unknown exl3"),
          "an unknown exl3 quantization_config field is refused");
    // A hidden width that is not a multiple of 128 cannot run the Hadamard-128 input rotation.
    CHECK(throws([] {
              std::string s = with_quant(kExl3);
              s = replace_once(s, "\"moe_shared_expert_intermediate_size\": 3712", "\"moe_shared_expert_intermediate_size\": 3700");
              parse(s);
          },
                 "multiple of 128"),
          "a shared expert width that is not a multiple of 128 is refused");
}

// --- 2. per-linear bitrates ---------------------------------------------------------------------------------------
static Exl3Config release_storage(const NemotronHConfig& c) {
    Exl3Config q;
    q.quant_method = "exl3";
    q.codebook = "mul1";
    for (const NhExl3Linear& lin : nemotron_h_exl3_linears(c)) {
        Exl3TensorMeta m;
        m.is_exl3 = true;
        m.codebook = "mul1";
        m.bits2 = (lin.role == NhExl3Role::RoutedUp || lin.role == NhExl3Role::RoutedDown) ? 8 : 12;
        q.tensors[lin.name] = m;
    }
    Exl3TensorMeta emb;  // BF16 embedding: listed, not exl3
    q.tensors["backbone.embeddings"] = emb;
    return q;
}

static void test_attach() {
    const NemotronHConfig base = parse(with_quant(kExl3));
    const std::vector<NhExl3Linear> lins = nemotron_h_exl3_linears(base);
    // 23 mamba x 2 + 6 attention x 4 + 23 moe x (2 shared + 128 x 2 routed) + lm_head.
    CHECK(lins.size() == (size_t)(23 * 2 + 6 * 4 + 23 * (2 + 256) + 1), "linear count %zu", lins.size());
    CHECK(lins.front().name == "backbone.layers.0.mixer.in_proj" && lins.front().N == 10304, "in_proj first, N = 10304");
    CHECK(lins.back().name == "lm_head" && lins.back().N == 131072, "lm_head last");

    {
        NemotronHConfig c = base;
        nemotron_h_attach_exl3(c, release_storage(c));
        CHECK(c.exl3_bits2.size() == lins.size(), "every linear has a bitrate");
        CHECK(c.exl3_bits2.at("backbone.layers.1.mixer.experts.7.down_proj") == 8, "routed 4.0 bpw");
        CHECK(c.exl3_bits2.at("backbone.layers.1.mixer.shared_experts.up_proj") == 12, "shared 6.0 bpw");
        CHECK(c.exl3_bits2.at("lm_head") == 12, "lm_head 6.0 bpw");
    }
    auto attach_with = [&](const std::function<void(Exl3Config&)>& edit) {
        NemotronHConfig c = base;
        Exl3Config q = release_storage(c);
        edit(q);
        nemotron_h_attach_exl3(c, q);
    };
    CHECK(throws([&] { attach_with([](Exl3Config& q) { q.tensors.erase("backbone.layers.5.mixer.o_proj"); }); },
                 "o_proj"),
          "a linear without an exl3 entry is refused");
    CHECK(throws([&] { attach_with([](Exl3Config& q) { q.tensors["backbone.layers.3.mixer.experts.9.up_proj"].bits2 = 6; }); },
                 "mix bitrates"),
          "routed experts of one layer at two bitrates are refused");
    CHECK(throws([&] {
              attach_with([](Exl3Config& q) {
                  for (auto& kv : q.tensors) {
                      if (kv.first.find(".experts.") != std::string::npos) kv.second.bits2 = 16;
                  }
              });
          },
                 "MoE kernel"),
          "routed experts above 6 bpw (no MoE kernel) are refused");
    CHECK(throws([&] { attach_with([](Exl3Config& q) { q.tensors["lm_head"].bits2 = 6; }); }, "lm_head"),
          "a 3 bpw lm_head (no FP32 logits kernel) is refused");
    CHECK(throws([&] {
              attach_with([](Exl3Config& q) {
                  Exl3TensorMeta m;
                  m.is_exl3 = true;
                  m.codebook = "mul1";
                  m.bits2 = 12;
                  q.tensors["mtp.layers.0.mixer.q_proj"] = m;
              });
          },
                 "not a linear"),
          "an exl3 tensor outside the config (MTP layer) is refused");
    CHECK(throws([&] { attach_with([](Exl3Config& q) { q.tensors["backbone.layers.0.mixer.in_proj"].codebook = "3inst"; }); },
                 "codebook"),
          "a 3inst linear is refused");
    CHECK(throws([&] {
              NemotronHConfig c = parse(kBase);  // BF16 config
              nemotron_h_attach_exl3(c, release_storage(c));
          },
                 "not an exl3"),
          "attaching exl3 bitrates to a non-exl3 config is refused");
}

// --- 3. tensor map --------------------------------------------------------------------------------------------------
static const NemotronHTensorSpec* find_spec(const std::vector<NemotronHTensorSpec>& v, const std::string& name) {
    for (const auto& s : v) {
        if (s.name == name) return &s;
    }
    return nullptr;
}

static void test_layout() {
    NemotronHConfig c = parse(with_quant(kExl3));
    nemotron_h_attach_exl3(c, release_storage(c));
    const std::vector<NemotronHTensorSpec> want = nemotron_h_expected_tensors(c);
    auto shape_is = [&](const std::string& n, const char* dt, std::vector<int64_t> shape) {
        const NemotronHTensorSpec* s = find_spec(want, n);
        return s != nullptr && s->dtype == dt && s->shape == shape;
    };
    const std::string m0 = "backbone.layers.0.mixer.", m1 = "backbone.layers.1.mixer.";
    // in_proj: K 2688, N 10304 padded to 10368, 6.0 bpw -> 8 * 12 = 96 int16 per 16x16 tile.
    CHECK(shape_is(m0 + "in_proj.trellis", "I16", {168, 648, 96}), "in_proj trellis");
    CHECK(shape_is(m0 + "in_proj.suh", "F16", {2688}), "in_proj suh");
    CHECK(shape_is(m0 + "in_proj.svh", "F16", {10368}), "in_proj svh (padded)");
    CHECK(shape_is(m0 + "in_proj.mul1", "I32", {}), "in_proj mul1");
    // routed relu2 experts: up 2688 -> 1856 (pad 1920), down 1856 (pad 1920) -> 2688, 4.0 bpw.
    CHECK(shape_is(m1 + "experts.0.up_proj.trellis", "I16", {168, 120, 64}), "expert up trellis");
    CHECK(shape_is(m1 + "experts.0.up_proj.svh", "F16", {1920}), "expert up svh");
    CHECK(shape_is(m1 + "experts.127.down_proj.trellis", "I16", {120, 168, 64}), "expert down trellis");
    CHECK(shape_is(m1 + "experts.127.down_proj.suh", "F16", {1920}), "expert down suh (padded K)");
    CHECK(find_spec(want, m1 + "experts.0.gate_proj.trellis") == nullptr, "relu2 experts have no gate_proj");
    CHECK(shape_is(m1 + "gate.weight", "F16", {128, 2688}), "router F16");
    CHECK(shape_is(m1 + "gate.e_score_correction_bias", "F16", {128}), "router bias F16");
    CHECK(shape_is("lm_head.trellis", "I16", {168, 8192, 96}), "lm_head trellis");
    CHECK(shape_is("backbone.embeddings.weight", "BF16", {131072, 2688}), "embedding BF16");

    // The map validates against itself, and refuses a wrong dtype.
    std::map<std::string, NemotronHTensorInfo> have;
    for (const auto& s : want) have[s.name] = NemotronHTensorInfo{s.dtype, s.shape};
    const NemotronHLayoutReport r = validate_nemotron_h_tensors(c, have);
    CHECK(r.matched == want.size(), "full inventory validates");
    have[m0 + "in_proj.suh"].dtype = "BF16";
    CHECK(throws([&] { validate_nemotron_h_tensors(c, have); }, "in_proj.suh"), "BF16 suh is refused");

    NemotronHConfig unattached = parse(with_quant(kExl3));
    CHECK(throws([&] { nemotron_h_expected_tensors(unattached); }), "the tensor map needs attached bitrates");
}

// --- 4. markers, padding, router --------------------------------------------------------------------------------------
static void test_host_helpers() {
    const uint32_t good = kExl3Mul1Const, bad = 0x12345678u;
    CHECK(!throws([&] { nemotron_h_exl3_check_mul1("x", &good, 4); }), "mul1 marker accepted");
    CHECK(throws([&] { nemotron_h_exl3_check_mul1("x", &bad, 4); }, "mul1"), "other multiplier refused");
    CHECK(throws([&] { nemotron_h_exl3_check_mul1("x", &good, 8); }), "wrong marker size refused");

    std::vector<uint16_t> svh(256, 0x3C00);  // 1.0
    nh_exl3_zero_pad_svh(svh.data(), 200, 256);
    bool ok = true;
    for (int n = 0; n < 256; ++n) ok = ok && svh[(size_t)n] == (n < 200 ? 0x3C00 : 0);
    CHECK(ok, "svh pad zeroed, real columns kept");
    CHECK(throws([&] { nh_exl3_zero_pad_svh(svh.data(), 300, 256); }), "pad range out of order refused");

    // BF16 values stored as F16 round-trip exactly; an F16 value with 9+ significant bits does not.
    const uint16_t f16[4] = {0x3C00 /*1*/, 0xC100 /*-2.5*/, 0x2E66 /*0.0999*/, 0x3C01 /*1+2^-10*/};
    uint16_t bf[4];
    const size_t changed = nh_exl3_f16_to_bf16(f16, 4, bf);
    CHECK(bf[0] == 0x3F80 && bf[1] == 0xC020, "1.0 and -2.5 convert exactly");
    CHECK(changed == 2, "two values need rounding (got %zu)", changed);
    CHECK(bf[3] == 0x3F80, "1 + 2^-10 rounds to nearest even 1.0");
}

// --- 5. the two EXL3 compute paths against the exllamav3 weight ------------------------------------------------------
// Random trellis words of a K x N linear; exl3_unpack_matrix_bf16 is W[n, k] in BF16; exact float W below.
struct RandLinear {
    int K, N, bits2;
    std::vector<uint16_t> raw, suh, svh;
};

static RandLinear rand_linear(int K, int N, int bits2, uint32_t seed) {
    RandLinear r{K, N, bits2, {}, {}, {}};
    std::mt19937 g(seed);
    r.raw.resize((size_t)(K / 16) * (N / 16) * 8 * bits2);
    for (auto& w : r.raw) w = (uint16_t)(g() & 0xFFFF);
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    r.suh.resize((size_t)K);
    r.svh.resize((size_t)N);
    for (auto& v : r.suh) v = exl3_f32_to_f16((g() & 1) ? u(g) : -u(g));
    for (auto& v : r.svh) v = exl3_f32_to_f16(0.01f * u(g));
    return r;
}

// W[k][n] = suh[k] * (H T H)[k][n] * svh[n], H the normalized Hadamard-128, in double.
static std::vector<double> exact_weight(const RandLinear& r) {
    std::vector<float> T;
    exl3_decode_raw_trellis_to_T(r.raw.data(), r.K, r.N, r.bits2, T);
    std::vector<double> W((size_t)r.K * r.N);
    auto fwht = [](double* v) {
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const double a = v[j], b = v[j + h];
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
        for (int i = 0; i < 128; ++i) v[i] /= std::sqrt(128.0);
    };
    std::vector<double> col(128);
    for (int n = 0; n < r.N; ++n)
        for (int k0 = 0; k0 < r.K; k0 += 128) {
            for (int j = 0; j < 128; ++j) col[(size_t)j] = T[(size_t)(k0 + j) * r.N + n];
            fwht(col.data());
            for (int j = 0; j < 128; ++j) W[(size_t)(k0 + j) * r.N + n] = col[(size_t)j] * exl3_f16_to_f32(r.suh[(size_t)(k0 + j)]);
        }
    for (int k = 0; k < r.K; ++k)
        for (int n0 = 0; n0 < r.N; n0 += 128) {
            double* row = W.data() + (size_t)k * r.N + n0;
            fwht(row);
            for (int j = 0; j < 128; ++j) row[j] *= exl3_f16_to_f32(r.svh[(size_t)(n0 + j)]);
        }
    return W;
}

// ||b - a|| / ||a|| over the first n entries: unlike a cosine it also catches a wrong scale (a stray 1/sqrt(128)).
static double rel_err(const std::vector<double>& a, const std::vector<double>& b, size_t n) {
    double dd = 0, aa = 0;
    for (size_t i = 0; i < n; ++i) {
        dd += (b[i] - a[i]) * (b[i] - a[i]);
        aa += a[i] * a[i];
    }
    return std::sqrt(dd / aa);
}

static double cosine(const std::vector<double>& a, const std::vector<double>& b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

static void test_compute_paths() {
    // A padded output: 200 real columns of 256 (the in_proj / routed up_proj case), 6.0 and 4.0 bpw.
    for (int bits2 : {12, 8}) {
        RandLinear r = rand_linear(256, 256, bits2, 1234u + (uint32_t)bits2);
        const int n_real = 200;
        nh_exl3_zero_pad_svh(r.svh.data(), n_real, r.N);
        const std::vector<double> W = exact_weight(r);
        std::mt19937 g(7);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> x((size_t)r.K);
        for (auto& v : x) v = exl3_bf16_to_f32(exl3_f32_to_bf16_rtne((float)nd(g)));
        std::vector<double> y_ref((size_t)r.N, 0.0);
        for (int k = 0; k < r.K; ++k)
            for (int n = 0; n < r.N; ++n) y_ref[(size_t)n] += x[(size_t)k] * W[(size_t)k * r.N + n];

        // (a) dense spine: unpack to int8_had128 with the engine's signs, then y = s[n] * sum_k q[n,k] * xr[k] with
        //     xr = H128(x * signs) (qwen4_fwht128_bf16).
        const std::vector<int8_t> signs = make_hadamard_signs(r.K, 101, "", false);
        std::vector<int8_t> q((size_t)r.N * r.K);
        std::vector<float> s((size_t)r.N);
        exl3_unpack_part_to_i8_had128(r.raw.data(), r.suh.data(), r.svh.data(), signs.data(), r.K, r.N, bits2, q.data(),
                                      s.data(), 1);
        std::vector<double> xr((size_t)r.K);
        for (int b = 0; b < r.K; b += 128) {
            double v[128];
            for (int i = 0; i < 128; ++i) v[i] = x[(size_t)(b + i)] * signs[(size_t)(b + i)];
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) {
                        const double a = v[j], c = v[j + h];
                        v[j] = a + c;
                        v[j + h] = a - c;
                    }
            for (int i = 0; i < 128; ++i) xr[(size_t)(b + i)] = v[i] / std::sqrt(128.0);
        }
        std::vector<double> y_i8((size_t)r.N, 0.0);
        for (int n = 0; n < r.N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < r.K; ++k) acc += xr[(size_t)k] * q[(size_t)n * r.K + k];
            y_i8[(size_t)n] = acc * s[(size_t)n];
        }
        const double cos_i8 = cosine(y_ref, y_i8, (size_t)n_real);
        CHECK(cos_i8 >= 0.9999, "bits2=%d int8_had128 unpack cos %.6f >= 0.9999", bits2, cos_i8);
        const double re_i8 = rel_err(y_ref, y_i8, (size_t)n_real);
        CHECK(re_i8 <= 0.02, "bits2=%d int8_had128 unpack relative error %.5f <= 0.02", bits2, re_i8);
        bool pad0 = true;
        for (int n = n_real; n < r.N; ++n) pad0 = pad0 && q[(size_t)n * r.K] == 0 && y_i8[(size_t)n] == 0.0;
        CHECK(pad0, "bits2=%d padded int8 rows are 0", bits2);

        // (b) native trellis chain of exl3_input_had128_bf16 + exl3_mul1_*_dec: A = fp16(H128(x * suh)),
        //     u = A^T T, y = svh * H128(u).
        std::vector<float> T;
        exl3_decode_raw_trellis_to_T(r.raw.data(), r.K, r.N, bits2, T);
        std::vector<float> A((size_t)r.K);
        for (int b = 0; b < r.K; b += 128) {
            float v[128];
            for (int i = 0; i < 128; ++i) v[i] = (float)x[(size_t)(b + i)] * exl3_f16_to_f32(r.suh[(size_t)(b + i)]);
            exl3_fwht_inplace(v, 128);  // normalized: H128 = Sylvester / sqrt(128)
            for (int i = 0; i < 128; ++i) A[(size_t)(b + i)] = exl3_f16_to_f32(exl3_f32_to_f16(v[i]));
        }
        std::vector<float> u((size_t)r.N, 0.0f);
        for (int k = 0; k < r.K; ++k)
            for (int n = 0; n < r.N; ++n) u[(size_t)n] += A[(size_t)k] * T[(size_t)k * r.N + n];
        std::vector<double> y_x3((size_t)r.N);
        for (int n0 = 0; n0 < r.N; n0 += 128) {
            exl3_fwht_inplace(u.data() + n0, 128);
            for (int j = 0; j < 128; ++j) {
                y_x3[(size_t)(n0 + j)] = (double)(u[(size_t)(n0 + j)] * exl3_f16_to_f32(r.svh[(size_t)(n0 + j)]));
            }
        }
        const double cos_x3 = cosine(y_ref, y_x3, (size_t)n_real);
        CHECK(cos_x3 >= 0.99999, "bits2=%d native mul1 chain cos %.7f >= 0.99999", bits2, cos_x3);
        const double re_x3 = rel_err(y_ref, y_x3, (size_t)n_real);
        CHECK(re_x3 <= 0.002, "bits2=%d native mul1 chain relative error %.6f <= 0.002", bits2, re_x3);
        bool x3pad0 = true;
        for (int n = n_real; n < r.N; ++n) x3pad0 = x3pad0 && y_x3[(size_t)n] == 0.0;
        CHECK(x3pad0, "bits2=%d padded native columns are exactly 0 (relu2(0) = 0 feeds down_proj zeros)", bits2);
    }

    // Unpacking needs 128-multiple widths; a ragged N reaches it only through the padded checkpoint shape.
    CHECK(throws([] {
              RandLinear r = rand_linear(128, 144, 8, 3);
              std::vector<int8_t> q(128 * 144);
              std::vector<float> s(144);
              const std::vector<int8_t> signs = make_hadamard_signs(128, 101, "", false);
              exl3_unpack_part_to_i8_had128(r.raw.data(), r.suh.data(), r.svh.data(), signs.data(), 128, 144, 8, q.data(),
                                            s.data(), 1);
          }),
          "int8 unpack refuses N not a multiple of 128");
}

int main() {
    test_config();
    test_attach();
    test_layout();
    test_host_helpers();
    test_compute_paths();
    std::printf("test_nemotron_h_exl3_cpu: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
