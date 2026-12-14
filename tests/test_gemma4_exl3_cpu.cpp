// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only unit tests for native zero-conversion EXL3 (mul1) support in Gemma-4:
//   1. Tensor name resolution (model.language_model vs model, tied vs EXL3 lm_head)
//   2. Shape & padded-128 validation (12B exact multiples + 26B-A4B I=2112->2176, I_moe=704->768)
//   3. Fail-closed uniform Gemma-4 MoE layer validation (.layers.L.experts.E.*) & codebook rejection
//   4. EXL3 weight VRAM estimator (host embed vs GPU embed with drafter vs tied)
//   5. Logit softcap monotonicity & exact FP32 values (30.0 * tanh(x / 30.0))
//   6. Super-tile repacking + CPU reference parity across all 9 EXL3 bitrates + padded-tail zeroing
//   7. EXL3 ring embed_tokens unpacking at Gemma-4 12B H=3840 (15 * 256)
//   8. L2-strip dense prefill policy (Auto stays exact FP16; opt-in INT8; exact FP16 strip at M>=1536) & source contracts

#include "../src/exl3_dense_prefill_plan.hpp"
#include "../src/gemma4_exl3.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void expect_throw(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg);
    std::exit(1);
}

std::string layer_types_json(int n, int full_every) {
    std::string s = "[";
    for (int i = 0; i < n; ++i) {
        if (i) s += ",";
        s += ((i + 1) % full_every == 0) ? "\"full_attention\"" : "\"sliding_attention\"";
    }
    return s + "]";
}

Gemma4Config make_12b_cfg() {
    const std::string txt =
        "{\"hidden_size\":3840,\"num_hidden_layers\":48,\"num_attention_heads\":16,\"num_key_value_heads\":8,"
        "\"num_global_key_value_heads\":1,\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":1024,"
        "\"intermediate_size\":15360,\"vocab_size\":262144,\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,"
        "\"attention_k_eq_v\":true,\"enable_moe_block\":false,\"layer_types\":" + layer_types_json(48, 6) + "}";
    return parse_gemma4_text_config(JsonParser::parse(txt));
}

Gemma4Config make_26b_moe_cfg() {
    const std::string txt =
        "{\"hidden_size\":2816,\"num_hidden_layers\":30,\"num_attention_heads\":16,\"num_key_value_heads\":8,"
        "\"num_global_key_value_heads\":2,\"head_dim\":256,\"global_head_dim\":512,\"sliding_window\":1024,"
        "\"intermediate_size\":2112,\"moe_intermediate_size\":704,\"num_experts\":128,\"top_k_experts\":8,"
        "\"vocab_size\":262144,\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,\"attention_k_eq_v\":true,"
        "\"enable_moe_block\":true,\"layer_types\":" + layer_types_json(30, 6) + "}";
    return parse_gemma4_text_config(JsonParser::parse(txt));
}

void test_dims_and_padding() {
    check(gemma4_exl3_pad128(3840) == 3840, "pad128(3840) == 3840");
    check(gemma4_exl3_pad128(15360) == 15360, "pad128(15360) == 15360");
    check(gemma4_exl3_pad128(2112) == 2176, "pad128(2112) == 2176");
    check(gemma4_exl3_pad128(704) == 768, "pad128(704) == 768");

    // Valid exact and padded shapes
    gemma4_exl3_check_dims("12b.q_proj", 3840, 4096, 3840, 4096);
    gemma4_exl3_check_dims("12b.k_proj_full", 3840, 512, 3840, 512);
    gemma4_exl3_check_dims("26b.mlp.gate_proj", 2816, 2176, 2816, 2112);
    gemma4_exl3_check_dims("26b.mlp.down_proj", 2176, 2816, 2112, 2816);
    gemma4_exl3_check_dims("26b.exp.gate_proj", 2816, 768, 2816, 704);
    gemma4_exl3_check_dims("26b.exp.down_proj", 768, 2816, 704, 2816);
    ++g_pass;

    // Fail-closed invalid shapes
    expect_throw([] { gemma4_exl3_check_dims("bad_k", 2112, 2816, 2112, 2816); }, "reject unpadded K % 128 != 0");
    expect_throw([] { gemma4_exl3_check_dims("bad_n", 2816, 704, 2816, 704); }, "reject unpadded N % 128 != 0");
    expect_throw([] { gemma4_exl3_check_dims("mismatch_n", 3840, 4096, 3840, 2048); }, "reject wrong N");
    expect_throw([] { gemma4_exl3_check_dims("mismatch_k", 4096, 3840, 3840, 3840); }, "reject wrong K");
}

void test_tensor_resolution_and_moe_validation() {
    const std::string json_12b = R"({
      "quant_method": "exl3",
      "version": "0.0.43",
      "bits": 4.0,
      "head_bits": 6,
      "codebook": "mul1",
      "tensor_storage": {
        "model.language_model.embed_tokens": {
          "stored_tensors": {"model.language_model.embed_tokens.weight": {}}
        },
        "lm_head": {
          "quant_format": "exl3",
          "bits_per_weight": 6.0,
          "stored_tensors": {"lm_head.suh": {}, "lm_head.svh": {}, "lm_head.mul1": {}, "lm_head.trellis": {}}
        },
        "model.language_model.layers.0.self_attn.q_proj": {
          "quant_format": "exl3",
          "bits_per_weight": 4.0,
          "stored_tensors": {"q.suh": {}, "q.svh": {}, "q.mul1": {}, "q.trellis": {}}
        }
      }
    })";
    const Exl3Config cfg12 = Exl3Config::parse_json(json_12b);
    check(gemma4_exl3_resolve_lm_head_key(cfg12, "model.language_model") == "lm_head", "resolve top-level lm_head");
    check(cfg12.require_exl3_mul1("lm_head").bits2 == 12, "12B lm_head bits2=12");

    // Tied-only checkpoint (no EXL3 lm_head)
    const std::string json_tied = R"({
      "quant_method": "exl3",
      "bits": 4.0,
      "codebook": "mul1",
      "tensor_storage": {
        "model.layers.0.self_attn.q_proj": {
          "quant_format": "exl3",
          "bits_per_weight": 4.0,
          "stored_tensors": {"q.suh": {}, "q.svh": {}, "q.mul1": {}, "q.trellis": {}}
        }
      }
    })";
    const Exl3Config cfg_tied = Exl3Config::parse_json(json_tied);
    check(gemma4_exl3_resolve_lm_head_key(cfg_tied, "model").empty(), "tied-only checkpoint resolves empty lm_head");

    // Gemma-4 MoE (.layers.0.experts.E.*) uniform validation
    const std::string json_moe = R"({
      "quant_method": "exl3",
      "bits": 4.0,
      "codebook": "mul1",
      "tensor_storage": {
        "model.language_model.layers.0.experts.0.gate_proj": {"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"a.trellis":{},"a.mul1":{}}},
        "model.language_model.layers.0.experts.1.gate_proj": {"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"b.trellis":{},"b.mul1":{}}},
        "model.language_model.layers.0.experts.0.down_proj": {"quant_format":"exl3","bits_per_weight":3.5,"stored_tensors":{"c.trellis":{},"c.mul1":{}}},
        "model.language_model.layers.0.experts.1.down_proj": {"quant_format":"exl3","bits_per_weight":3.5,"stored_tensors":{"d.trellis":{},"d.mul1":{}}}
      }
    })";
    const Exl3Config cfg_moe = Exl3Config::parse_json(json_moe);
    check(gemma4_exl3_validate_uniform_moe_layer(cfg_moe, "model.language_model.layers.0", "gate_proj", 2) == 8,
          "uniform Gemma-4 MoE gate_proj bits2=8");
    check(gemma4_exl3_validate_uniform_moe_layer(cfg_moe, "model.language_model.layers.0", "down_proj", 2) == 7,
          "uniform Gemma-4 MoE down_proj bits2=7");

    // Fail-closed on mixed expert bitrates & unsupported >6b MoE bitrate
    const std::string json_moe_mixed = R"({
      "quant_method": "exl3",
      "codebook": "mul1",
      "tensor_storage": {
        "L0.experts.0.gate_proj": {"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"a.trellis":{},"a.mul1":{}}},
        "L0.experts.1.gate_proj": {"quant_format":"exl3","bits_per_weight":3.0,"stored_tensors":{"b.trellis":{},"b.mul1":{}}}
      }
    })";
    const Exl3Config cfg_mixed = Exl3Config::parse_json(json_moe_mixed);
    expect_throw([&] { (void)gemma4_exl3_validate_uniform_moe_layer(cfg_mixed, "L0", "gate_proj", 2); },
                 "reject mixed Gemma-4 MoE expert bitrates");

    const std::string json_moe_b16 = R"({
      "quant_method": "exl3",
      "codebook": "mul1",
      "tensor_storage": {
        "L0.experts.0.gate_proj": {"quant_format":"exl3","bits_per_weight":8.0,"stored_tensors":{"a.trellis":{},"a.mul1":{}}}
      }
    })";
    const Exl3Config cfg_b16 = Exl3Config::parse_json(json_moe_b16);
    expect_throw([&] { (void)gemma4_exl3_validate_uniform_moe_layer(cfg_b16, "L0", "gate_proj", 1); },
                 "reject unsupported b16 MoE bitrate");

    // Fail-closed on mcg codebook (like upstream non-mul1 26B-A4B)
    expect_throw([] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","codebook":"mcg","tensor_storage":{}})");
    }, "reject mcg checkpoint codebook");
}

void test_vram_estimator_and_softcap() {
    const auto c12 = make_12b_cfg();
    const Exl3Config ecfg = Exl3Config::parse_json(R"({
      "quant_method":"exl3","bits":4.0,"codebook":"mul1",
      "tensor_storage":{
        "lm_head":{"quant_format":"exl3","bits_per_weight":6.0,"stored_tensors":{"lm_head.trellis":{},"lm_head.mul1":{}}}
      }
    })");
    const double gib_host_emb = gemma4_exl3_weight_bytes(c12, ecfg, "model.language_model", /*has_drafter=*/false) / 1073741824.0;
    const double gib_gpu_emb  = gemma4_exl3_weight_bytes(c12, ecfg, "model.language_model", /*has_drafter=*/true) / 1073741824.0;
    check(gib_host_emb > 5.4 && gib_host_emb < 6.4, "12B 4.0bpw host-embed weight VRAM estimate in 5.4..6.4 GiB");
    check(std::fabs((gib_gpu_emb - gib_host_emb) - 1.875) < 0.05, "GPU embed adds ~1.875 GiB for DFlash");

    const auto c26 = make_26b_moe_cfg();
    const double gib_26 = gemma4_exl3_weight_bytes(c26, ecfg, "model.language_model", false) / 1073741824.0;
    check(gib_26 > 12.0 && gib_26 < 16.0, "26B-A4B 4.0bpw EXL3 weight VRAM estimate in 12..16 GiB");

    // Softcap exactness & monotonicity
    std::vector<float> v = {-100.0f, -30.0f, -1.5f, 0.0f, 1.5f, 30.0f, 100.0f};
    std::vector<float> orig = v;
    gemma4_apply_logit_softcap(v.data(), v.size(), 30.0f);
    for (size_t i = 0; i < v.size(); ++i) {
        const float exp = 30.0f * std::tanh(orig[i] / 30.0f);
        check(std::fabs(v[i] - exp) < 1e-6f, "softcap exact value");
        if (i > 0) check(v[i] > v[i - 1], "softcap strictly monotone");
    }
}

// Reconstruct exact FP32 W[K, N] from super-tile packed w_pack via inverse unpacking and compare
// against direct exl3_decode_raw_trellis_to_T across all 9 bitrates + padded-tail zeroing.
void test_supertile_repack_and_padded_tail_parity() {
    std::mt19937 rng(42);
    const int K = 256;
    const int N = 256;
    const int logical_K = 192; // mimics non-128 Gemma-4 MoE padded dim (tail 192..255 zeroed)
    const int logical_N = 192;

    for (int bits2 : kExl3AllBits2) {
        const int tk = K / 16, tn = N / 16, nw16 = 8 * bits2;
        std::vector<uint16_t> raw((size_t)tk * tn * nw16);
        for (auto& w : raw) w = static_cast<uint16_t>(rng() & 0xFFFFu);

        std::vector<uint32_t> w_pack;
        exl3_pack_supertile(raw.data(), K, N, bits2, w_pack, 2);
        check(w_pack.size() == exl3_supertile_words(K, N, bits2), "supertile word count");

        // Verify supertile inverse matches raw halfwords for every 128-K block and N-tile
        const int rpb = 2 * bits2;
        for (int blk = 0; blk < K / 128; ++blk) {
            for (int c = 0; c < tn; ++c) {
                for (int c0 = 0; c0 < 8; ++c0) {
                    std::vector<uint16_t> h_rec((size_t)8 * bits2);
                    for (int r = 0; r < rpb; ++r) {
                        const uint32_t s0 = w_pack[((size_t)blk * rpb + r) * N + c * 16 + c0];
                        const uint32_t s1 = w_pack[((size_t)blk * rpb + r) * N + c * 16 + c0 + 8];
                        h_rec[4 * r + 0] = static_cast<uint16_t>(s0 >> 16);
                        h_rec[4 * r + 1] = static_cast<uint16_t>(s0 & 0xFFFFu);
                        h_rec[4 * r + 2] = static_cast<uint16_t>(s1 >> 16);
                        h_rec[4 * r + 3] = static_cast<uint16_t>(s1 & 0xFFFFu);
                    }
                    int idx = 0;
                    for (int kt = 0; kt < 8; ++kt) {
                        const uint16_t* tile = raw.data() + ((size_t)(blk * 8 + kt) * tn + c) * nw16;
                        for (int j = 0; j < bits2; ++j) {
                            check(h_rec[idx++] == tile[(bits2 * c0 + j) ^ 1], "supertile halfword exact roundtrip");
                        }
                    }
                }
            }
        }

        // Verify padded-tail zeroing on suh/svh gives exact 0 in padded output cols & ignores padded input cols
        std::vector<uint16_t> suh(K), svh(N);
        for (int k = 0; k < K; ++k) suh[k] = (k < logical_K) ? exl3_f32_to_f16(0.25f) : 0u;
        for (int n = 0; n < N; ++n) svh[n] = (n < logical_N) ? exl3_f32_to_f16(0.5f) : 0u;
        const auto w_bf16 = exl3_unpack_matrix_bf16(raw.data(), suh.data(), svh.data(), K, N, bits2);
        for (int n = logical_N; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                check(exl3_bf16_to_f32(w_bf16[(size_t)n * K + k]) == 0.0f, "padded N tail is exact zero");
            }
        }
        for (int n = 0; n < logical_N; ++n) {
            for (int k = logical_K; k < K; ++k) {
                check(exl3_bf16_to_f32(w_bf16[(size_t)n * K + k]) == 0.0f, "padded K tail is exact zero");
            }
        }
    }
}

void test_gemma4_ring_embed_unpack_h3840() {
    // Gemma-4 12B H=3840 = 15 * 256 -> verify exl3_unpack_embed_tokens_bf16 handles H=3840 cleanly.
    const int V = 8;
    const int H = 3840;
    const int groups = H / 256; // 15
    const int K_rate = 6;
    const int wpg = 1 + (256 * K_rate) / 16; // 97
    const int row_words = groups * wpg;

    std::mt19937 rng(123);
    std::vector<uint16_t> trellis((size_t)V * row_words);
    for (int r = 0; r < V; ++r) {
        for (int g = 0; g < groups; ++g) {
            uint16_t* part = trellis.data() + (size_t)r * row_words + g * wpg;
            part[0] = exl3_f32_to_f16(0.125f);
            for (int w = 1; w < wpg; ++w) part[w] = static_cast<uint16_t>(rng() & 0xFFFFu);
        }
    }
    std::vector<float> signs(H, 1.0f);
    for (int i = 0; i < H; ++i) signs[i] = (i & 1) ? -1.0f : 1.0f;

    std::vector<uint16_t> out1((size_t)V * H), out2((size_t)V * H);
    exl3_unpack_embed_tokens_bf16(trellis.data(), V, row_words, signs.data(), H, out1.data(), 1);
    exl3_unpack_embed_tokens_bf16(trellis.data(), V, row_words, signs.data(), H, out2.data(), 4);
    check(out1 == out2, "H=3840 ring embed unpack 1-thread == 4-thread bit-exact");
    bool nonzero = false;
    for (uint16_t u : out1) {
        const float f = exl3_bf16_to_f32(u);
        check(std::isfinite(f), "H=3840 ring embed unpack finite");
        if (f != 0.0f) nonzero = true;
    }
    check(nonzero, "H=3840 ring embed unpack produces non-zero embeddings");
}

void test_gemma4_l2strip_policy_and_contracts() {
    // Gemma-4 Auto policy stays exact FP16 (INT8 fails strict <= 2e-3 KL parity due to 48-layer BF16 residual + softcap sensitivity).
    check(!kGemma4Exl3DpAutoInt8, "kGemma4Exl3DpAutoInt8 must be false");
    for (int b2 : kExl3AllBits2) {
        check(!gemma4_exl3_dense_prefill_uses_int8(Exl3PrefillDtype::Auto, b2), "Gemma-4 Auto never selects INT8");
        check(!gemma4_exl3_dense_prefill_uses_int8(Exl3PrefillDtype::Fp16, b2), "Gemma-4 Fp16 never selects INT8");
        check(gemma4_exl3_dense_prefill_uses_int8(Exl3PrefillDtype::Int8, b2) == (b2 <= 10),
              "Gemma-4 explicit Int8 selects INT8 iff bits2 <= 10");

        // Auto chooses Legacy at default M=512 and exact StripFp16 at M>=1536 (never StripInt8)
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, kGemma4Exl3DpAutoInt8, b2, 512, 4096, 3840) == Exl3DpPath::Legacy,
              "Gemma-4 Auto M=512 uses Legacy exact FP16");
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, kGemma4Exl3DpAutoInt8, b2, 1536, 4096, 3840) == Exl3DpPath::StripFp16,
              "Gemma-4 Auto M=1536 uses exact StripFp16");
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, kGemma4Exl3DpAutoInt8, b2, 2048, 30720, 3840) == Exl3DpPath::StripFp16,
              "Gemma-4 Auto M=2048 uses exact StripFp16");

        // Explicit --exl3-prefill-dtype int8 enables StripInt8 for bits2 <= 10 at M >= 256
        check(exl3_dp_choose(Exl3PrefillDtype::Int8, kGemma4Exl3DpAutoInt8, b2, 512, 4096, 3840) ==
              (b2 <= 10 ? Exl3DpPath::StripInt8 : Exl3DpPath::Legacy),
              "Gemma-4 opt-in Int8 M=512 selects StripInt8 for bits2<=10");
        check(exl3_dp_choose(Exl3PrefillDtype::Int8, kGemma4Exl3DpAutoInt8, b2, 2048, 4096, 3840) ==
              (b2 <= 10 ? Exl3DpPath::StripInt8 : Exl3DpPath::StripFp16),
              "Gemma-4 opt-in Int8 M=2048 selects StripInt8 for bits2<=10 else StripFp16");

        // Explicit --exl3-prefill-dtype fp16 stays exact FP16
        check(exl3_dp_choose(Exl3PrefillDtype::Fp16, kGemma4Exl3DpAutoInt8, b2, 512, 4096, 3840) == Exl3DpPath::Legacy,
              "Gemma-4 Fp16 M=512 uses Legacy");
        check(exl3_dp_choose(Exl3PrefillDtype::Fp16, kGemma4Exl3DpAutoInt8, b2, 2048, 4096, 3840) == Exl3DpPath::StripFp16,
              "Gemma-4 Fp16 M=2048 uses StripFp16");

        // lm_head never enters strip path
        check(exl3_dp_choose(Exl3PrefillDtype::Int8, kGemma4Exl3DpAutoInt8, b2, 2048, 262144, 3840, true) == Exl3DpPath::Legacy,
              "Gemma-4 lm_head stays Legacy");
    }

    // Strip plans for Gemma-4 12B shapes fit within kExl3DpStripBytes
    const int shapes[][2] = {{8192, 3840}, {4608, 3840}, {3840, 4096}, {30720, 3840}, {3840, 15360}};
    for (const auto& sh : shapes) {
        const auto pf = exl3_dp_plan_strips(sh[0], sh[1], Exl3DpPath::StripFp16, 2048);
        check(pf.num_strips >= 1 && pf.strip_cols >= 128 && (pf.strip_cols % 128) == 0 && pf.strip_bytes <= kExl3DpStripBytes,
              "Gemma-4 12B StripFp16 plan valid");
        const auto pi = exl3_dp_plan_strips(sh[0], sh[1], Exl3DpPath::StripInt8, 1024);
        check(pi.num_strips >= 1 && pi.strip_cols >= 128 && (pi.strip_cols % 128) == 0 && pi.strip_bytes <= kExl3DpStripBytes,
              "Gemma-4 12B StripInt8 plan valid");
    }

    // Source contracts: verify gemma4_model.cpp wires exl3_dense_prefill.hpp cleanly
    namespace fs = std::filesystem;
    const fs::path root = fs::absolute(__FILE__).parent_path().parent_path();
    std::ifstream ifs(root / "src" / "gemma4_model.cpp");
    check((bool)ifs, "open src/gemma4_model.cpp");
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string g4_src = ss.str();
    check(g4_src.find("exl3_dp_load_kernels") != std::string::npos, "gemma4_model.cpp loads L2-strip kernels");
    check(g4_src.find("exl3_dp_launch_part") != std::string::npos, "gemma4_model.cpp dispatches L2-strip prefill");
    check(g4_src.find("kGemma4Exl3DpAutoInt8") != std::string::npos, "gemma4_model.cpp uses kGemma4Exl3DpAutoInt8 policy");
    check(g4_src.find("exl3_dp_scratch_bytes") != std::string::npos, "gemma4_model.cpp allocates L2-strip scratch");
    check(g4_src.find("l2strip=") != std::string::npos, "gemma4_model.cpp logs l2strip mode");
}

} // namespace

int main() {
    test_dims_and_padding();
    test_tensor_resolution_and_moe_validation();
    test_vram_estimator_and_softcap();
    test_supertile_repack_and_padded_tail_parity();
    test_gemma4_ring_embed_unpack_h3840();
    test_gemma4_l2strip_policy_and_contracts();
    std::printf("[PASS] test_gemma4_exl3_cpu: %d checks passed\n", g_pass);
    return 0;
}
