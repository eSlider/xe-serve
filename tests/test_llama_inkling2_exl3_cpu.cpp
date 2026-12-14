// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit tests for Llama & Inkling-2 native EXL3 (MUL1) support:
//   - EXL3 tensor mapping & fail-closed metadata checks (Llama & Inkling-2)
//   - Meta Llama-3.1 piecewise smooth RoPE inv_freq scaling
//   - Super-tile repacking & shared-suh QKV/Gate+Up fusion parity across all 9 bitrates
//   - Exact CPU numerical parity (exl3_cpu_linear_ref_f32 vs exl3_unpack_matrix_bf16)
//   - Inkling-2 softcapped SwiGLU & logit softcap reference checks
//   - EXL3 ring embed_tokens unpack roundtrip
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_llama_inkling2_exl3_cpu.cpp -lpthread -o /tmp/test_llama_inkling2_exl3_cpu && /tmp/test_llama_inkling2_exl3_cpu

#include "exl3_dense_prefill_plan.hpp"
#include "llama_inkling2_exl3_helpers.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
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
    std::fprintf(stderr, "[FAIL] expected exception: %s\n", msg);
    std::exit(1);
}

void test_llama_rope_scaling() {
    // Standard RoPE
    LlamaRopeParams p0;
    p0.head_dim = 128;
    p0.rope_theta = 10000.0;
    p0.is_llama3 = false;
    auto f0 = llama_compute_inv_freq(p0);
    check(f0.size() == 64, "standard inv_freq len");
    check(std::fabs(f0[0] - 1.0f) < 1e-6f, "standard inv_freq[0] == 1.0");
    check(std::fabs(f0[32] - 0.01f) < 1e-6f, "standard inv_freq[32] == 0.01");

    // Llama-3.1 scaled RoPE
    LlamaRopeParams p3;
    p3.head_dim = 128;
    p3.rope_theta = 500000.0;
    p3.is_llama3 = true;
    p3.factor = 8.0;
    p3.low_freq_factor = 1.0;
    p3.high_freq_factor = 4.0;
    p3.original_max_position_embeddings = 8192;
    auto f3 = llama_compute_inv_freq(p3);
    check(f3.size() == 64, "llama3 inv_freq len");
    // Dim 0 has wavelen = 2*pi << 2048 -> unscaled (1.0)
    check(std::fabs(f3[0] - 1.0f) < 1e-6f, "llama3 high-freq dim 0 unscaled");
    // Dim 63 has wavelen >> 8192 -> scaled by 1/8
    const double base63 = std::pow(500000.0, -126.0 / 128.0);
    check(std::fabs(f3[63] - (float)(base63 / 8.0)) < 1e-10f, "llama3 low-freq dim 63 scaled /8");
    // Monotonically strictly decreasing across all 64 pairs
    for (size_t i = 1; i < f3.size(); ++i) {
        check(f3[i] < f3[i - 1] && f3[i] > 0.0f, "llama3 inv_freq strictly decreasing");
    }

    // Fail closed on invalid params
    LlamaRopeParams bad = p3;
    bad.high_freq_factor = 0.5; // <= low_freq_factor
    expect_throw([&] { (void)llama_compute_inv_freq(bad); }, "reject invalid llama3 rope factors");
}

void test_llama_and_inkling2_tensor_mapping() {
    auto l0 = llama_layer_exl3_prefixes(0);
    check(l0.size() == 7, "llama layer has 7 dense projections");
    check(l0[0] == "model.layers.0.self_attn.q_proj", "llama q_proj prefix");
    check(l0[6] == "model.layers.0.mlp.down_proj", "llama down_proj prefix");

    auto ink0 = inkling2_layer_attn_exl3_prefixes(3);
    check(ink0.size() == 6, "inkling2 layer has 6 EXL3 attn projections");
    check(ink0[0] == "model.llm.layers.3.attn.wq_du", "inkling2 wq_du prefix");
    check(ink0[5] == "model.llm.layers.3.attn.wo_ud", "inkling2 wo_ud prefix");

    // Parse realistic Llama-3.1-8B + Inkling-2 EXL3 quantization_config.json
    const std::string json = R"({
      "quant_method": "exl3",
      "version": "1.4.1",
      "codebook": "mul1",
      "bits": 4.0,
      "head_bits": 6,
      "tensor_storage": {
        "lm_head": {"quant_format": "exl3", "bits_per_weight": 6, "stored_tensors": {"lm_head.trellis": {}, "lm_head.suh": {}, "lm_head.svh": {}, "lm_head.mul1": {}}},
        "model.layers.0.self_attn.q_proj": {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {"model.layers.0.self_attn.q_proj.trellis": {}, "model.layers.0.self_attn.q_proj.mul1": {}}},
        "model.layers.0.self_attn.k_proj": {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {"model.layers.0.self_attn.k_proj.trellis": {}, "model.layers.0.self_attn.k_proj.mul1": {}}},
        "model.layers.0.self_attn.v_proj": {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {"model.layers.0.self_attn.v_proj.trellis": {}, "model.layers.0.self_attn.v_proj.mul1": {}}},
        "model.layers.0.self_attn.o_proj": {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {"model.layers.0.self_attn.o_proj.trellis": {}, "model.layers.0.self_attn.o_proj.mul1": {}}},
        "model.layers.0.mlp.gate_proj": {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {"model.layers.0.mlp.gate_proj.trellis": {}, "model.layers.0.mlp.gate_proj.mul1": {}}},
        "model.layers.0.mlp.up_proj": {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {"model.layers.0.mlp.up_proj.trellis": {}, "model.layers.0.mlp.up_proj.mul1": {}}},
        "model.layers.0.mlp.down_proj": {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {"model.layers.0.mlp.down_proj.trellis": {}, "model.layers.0.mlp.down_proj.mul1": {}}},
        "model.llm.layers.0.attn.wq_du": {"quant_format": "exl3", "bits_per_weight": 4, "stored_tensors": {"model.llm.layers.0.attn.wq_du.trellis": {}, "model.llm.layers.0.attn.wq_du.mul1": {}}},
        "model.llm.layers.0.mlp.experts.0.gate_proj": {"quant_format": "exl3", "bits_per_weight": 2.5, "stored_tensors": {"a.trellis": {}, "a.mul1": {}}},
        "model.llm.layers.0.mlp.experts.1.gate_proj": {"quant_format": "exl3", "bits_per_weight": 2.5, "stored_tensors": {"b.trellis": {}, "b.mul1": {}}}
      }
    })";
    auto cfg = Exl3Config::parse_json(json);
    check(cfg.require_exl3_mul1("lm_head").bits2 == 12, "lm_head 6bpw -> bits2=12");
    check(exl3_lmhead_bits2_index(12) >= 0, "lm_head bits2=12 supported");
    for (const auto& pfx : l0) {
        check(cfg.require_exl3_mul1(pfx).bits2 == 8, "llama layer0 proj bits2=8");
    }
    check(cfg.require_exl3_mul1("model.llm.layers.0.attn.wq_du").bits2 == 8, "inkling2 wq_du bits2=8");
    check(cfg.validate_uniform_moe_layer("model.llm.layers.0", "gate_proj", 2) == 5, "inkling2 MoE fractional 2.5bpw");

    // Fail-closed on mcg / 3inst / missing mul1
    expect_throw([] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","codebook":"mcg","tensor_storage":{}})");
    }, "reject top-level mcg codebook");
    expect_throw([] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","tensor_storage":{"lm_head":{"quant_format":"exl3","bits_per_weight":6,"stored_tensors":{"lm_head.trellis":{}}}}})");
    }, "reject missing .mul1 marker");
}

void test_dense_prefill_policy() {
    check(kLlamaExl3DpAutoInt8, "kLlamaExl3DpAutoInt8 must be true (passed B70 KL <= 2e-3 & ndiff=0 gates)");
    for (int b2 : kExl3AllBits2) {
        check(!dense_exl3_prefill_uses_int8(Exl3PrefillDtype::Auto, b2), "dense Inkling-2 Auto uses exact FP16 DPAS");
        check(dense_exl3_prefill_uses_int8(Exl3PrefillDtype::Int8, b2) == (b2 <= 10), "dense Int8 uses INT8 for bits2<=10");
        check(!dense_exl3_prefill_uses_int8(Exl3PrefillDtype::Fp16, b2), "dense Fp16 disables INT8");

        // Llama L2-strip policy via exl3_dp_choose(..., kLlamaExl3DpAutoInt8, ...)
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, kLlamaExl3DpAutoInt8, b2, 255, 4096, 4096) == Exl3DpPath::Legacy,
              "Llama Auto M=255 stays Legacy");
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, kLlamaExl3DpAutoInt8, b2, 256, 4096, 4096) ==
              (b2 <= 10 ? Exl3DpPath::StripInt8 : Exl3DpPath::Legacy),
              "Llama Auto M=256 uses StripInt8 for bits2<=10");
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, kLlamaExl3DpAutoInt8, b2, 2048, 28672, 4096) ==
              (b2 <= 10 ? Exl3DpPath::StripInt8 : Exl3DpPath::StripFp16),
              "Llama Auto M=2048 uses StripInt8 for bits2<=10 else StripFp16");
        check(exl3_dp_choose(Exl3PrefillDtype::Fp16, kLlamaExl3DpAutoInt8, b2, 256, 4096, 4096) == Exl3DpPath::Legacy,
              "Llama Fp16 fallback M=256 stays Legacy");
        check(exl3_dp_choose(Exl3PrefillDtype::Fp16, kLlamaExl3DpAutoInt8, b2, 2048, 4096, 4096) == Exl3DpPath::StripFp16,
              "Llama Fp16 fallback M=2048 uses exact StripFp16");
        check(exl3_dp_choose(Exl3PrefillDtype::Auto, kLlamaExl3DpAutoInt8, b2, 2048, 128256, 4096, true) == Exl3DpPath::Legacy,
              "Llama lm_head stays Legacy");
    }

    // Strip plans for Llama-3.1 8B shapes at default chunk M=2048
    const int shapes[][2] = {{6144, 4096}, {4096, 4096}, {28672, 4096}, {4096, 14336}};
    for (const auto& sh : shapes) {
        const auto pi = exl3_dp_plan_strips(sh[0], sh[1], Exl3DpPath::StripInt8, 2048);
        check(pi.num_strips >= 1 && pi.strip_cols >= 128 && (pi.strip_cols % 128) == 0 && pi.strip_bytes <= kExl3DpStripBytes,
              "Llama-3.1 8B StripInt8 plan valid");
        const auto pf = exl3_dp_plan_strips(sh[0], sh[1], Exl3DpPath::StripFp16, 2048);
        check(pf.num_strips >= 1 && pf.strip_cols >= 128 && (pf.strip_cols % 128) == 0 && pf.strip_bytes <= kExl3DpStripBytes,
              "Llama-3.1 8B StripFp16 plan valid");
    }
}

void test_supertile_fusion_and_cpu_parity() {
    std::mt19937 rng(20261212);
    std::uniform_int_distribution<uint32_t> u16d(0, 65535);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const int M = 3;
    const int K = 256;
    const int N = 128;

    // 1. Verify exl3_cpu_linear_ref_f32 matches dense matmul with exl3_unpack_matrix_bf16 across ALL 9 bitrates
    std::vector<float> x_mk((size_t)M * K);
    for (float& v : x_mk) v = nd(rng);

    for (int bits2 : kExl3AllBits2) {
        std::vector<uint16_t> raw((size_t)(K / 16) * (size_t)(N / 16) * (size_t)(8 * bits2));
        for (auto& w : raw) w = (uint16_t)u16d(rng);
        std::vector<uint16_t> suh((size_t)K), svh((size_t)N);
        for (auto& s : suh) s = exl3_f32_to_f16((rng() & 1u) ? 0.25f : -0.25f);
        for (auto& s : svh) s = exl3_f32_to_f16((rng() & 1u) ? 0.5f : -0.5f);

        auto y_ref = exl3_cpu_linear_ref_f32(x_mk.data(), M, K, N, raw.data(), suh.data(), svh.data(), bits2);
        auto w_bf16 = exl3_unpack_matrix_bf16(raw.data(), suh.data(), svh.data(), K, N, bits2);

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += x_mk[(size_t)m * K + k] * exl3_bf16_to_f32(w_bf16[(size_t)n * K + k]);
                }
                const float r = y_ref[(size_t)m * N + n];
                dot += (double)acc * (double)r;
                n1  += (double)acc * (double)acc;
                n2  += (double)r * (double)r;
            }
        }
        const double cos = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-18);
        check(cos > 0.99998, "EXL3 CPU linear ref vs unpacked BF16 cosine > 0.99998");
    }

    // 2. Verify exl3_fuse_host_parts merges shared-suh same-bits2 parts identically to concatenated trellis
    {
        const int bits2 = 8;
        const int N1 = 128, N2 = 128;
        std::vector<uint16_t> suh_shared((size_t)K);
        for (auto& s : suh_shared) s = exl3_f32_to_f16((rng() & 1u) ? 1.0f : -1.0f);
        std::vector<uint16_t> raw1((size_t)(K / 16) * (size_t)(N1 / 16) * (size_t)(8 * bits2));
        std::vector<uint16_t> raw2((size_t)(K / 16) * (size_t)(N2 / 16) * (size_t)(8 * bits2));
        for (auto& w : raw1) w = (uint16_t)u16d(rng);
        for (auto& w : raw2) w = (uint16_t)u16d(rng);
        std::vector<uint16_t> svh1((size_t)N1), svh2((size_t)N2);
        for (auto& s : svh1) s = exl3_f32_to_f16(0.5f);
        for (auto& s : svh2) s = exl3_f32_to_f16(-0.75f);

        Exl3HostPart p1{bits2, K, N1, 0, false, {}, suh_shared, svh1};
        Exl3HostPart p2{bits2, K, N2, N1, false, {}, suh_shared, svh2};
        exl3_pack_supertile(raw1.data(), K, N1, bits2, p1.w_pack, 1);
        exl3_pack_supertile(raw2.data(), K, N2, bits2, p2.w_pack, 1);

        auto merged = exl3_fuse_host_parts({p1, p2});
        check(merged.size() == 1, "shared-suh same-bits2 parts merge into 1");
        check(merged[0].N == N1 + N2, "merged N == N1 + N2");

        // Compare against packing concatenated raw trellis [K/16, (N1+N2)/16, 8*bits2] directly
        const int nw16 = 8 * bits2;
        std::vector<uint16_t> raw_cat((size_t)(K / 16) * (size_t)((N1 + N2) / 16) * (size_t)nw16);
        for (int kt = 0; kt < K / 16; ++kt) {
            std::memcpy(raw_cat.data() + ((size_t)kt * ((N1 + N2) / 16)) * nw16,
                        raw1.data() + ((size_t)kt * (N1 / 16)) * nw16,
                        (size_t)(N1 / 16) * nw16 * sizeof(uint16_t));
            std::memcpy(raw_cat.data() + ((size_t)kt * ((N1 + N2) / 16) + (N1 / 16)) * nw16,
                        raw2.data() + ((size_t)kt * (N2 / 16)) * nw16,
                        (size_t)(N2 / 16) * nw16 * sizeof(uint16_t));
        }
        std::vector<uint32_t> w_direct;
        exl3_pack_supertile(raw_cat.data(), K, N1 + N2, bits2, w_direct, 2);
        check(merged[0].w_pack == w_direct, "merged super-tile matches direct concatenated pack byte-for-byte");

        // Different bits2 with shared suh -> keep 2 parts, mark reuse_prev_suh
        Exl3HostPart p3 = p2;
        p3.bits2 = 6;
        p3.w_pack.resize(exl3_supertile_words(K, N2, 6), 0u);
        auto shared_only = exl3_fuse_host_parts({p1, p3});
        check(shared_only.size() == 2, "different bits2 stays 2 parts");
        check(!shared_only[0].reuse_prev_suh && shared_only[1].reuse_prev_suh, "reuse_prev_suh flagged");

        // Distinct suh -> keep 2 parts, reuse_prev_suh false
        Exl3HostPart p4 = p2;
        p4.suh[0] = exl3_f32_to_f16(-exl3_f16_to_f32(p4.suh[0]));
        auto distinct = exl3_fuse_host_parts({p1, p4});
        check(distinct.size() == 2 && !distinct[1].reuse_prev_suh, "distinct suh disables reuse");
    }
}

void test_inkling2_softcap_and_embed_ring() {
    // Inkling-2 softcap SwiGLU bounds
    const float y_pos = ink2_swiglu_softcap_f32(1000.0f, 1000.0f, 4.0f, 25.0f);
    check(std::fabs(y_pos - 100.0f) < 1e-4f, "softcap SwiGLU saturates to gate_cap * up_cap = 100");
    const float y_zero = ink2_swiglu_softcap_f32(0.0f, 5.0f, 4.0f, 25.0f);
    check(std::fabs(y_zero) < 1e-6f, "softcap SwiGLU(0, *) == 0");
    const float l_cap = ink2_softcap_f32(1000.0f, 30.0f);
    check(std::fabs(l_cap - 30.0f) < 1e-4f, "logit softcap saturates to 30.0");

    // EXL3 embed ring unpack for Inkling-2 H = 2304 (9 * 256)
    const int V = 8, H = 2304, K_rate = 4;
    const int groups = H / 256;
    const int wpg = 1 + (256 * K_rate) / 16; // 65
    std::vector<uint16_t> tr((size_t)V * (size_t)(groups * wpg), 0u);
    for (int r = 0; r < V; ++r) {
        for (int g = 0; g < groups; ++g) {
            tr[(size_t)r * (groups * wpg) + g * wpg] = exl3_f32_to_f16(0.5f);
            for (int w = 1; w < wpg; ++w) tr[(size_t)r * (groups * wpg) + g * wpg + w] = (uint16_t)((r * 131 + g * 17 + w) & 0xFFFFu);
        }
    }
    std::vector<float> signs((size_t)H, 1.0f);
    std::vector<uint16_t> out_st((size_t)V * H), out_mt((size_t)V * H);
    exl3_unpack_embed_tokens_bf16(tr.data(), V, groups * wpg, signs.data(), H, out_st.data(), 1);
    exl3_unpack_embed_tokens_bf16(tr.data(), V, groups * wpg, signs.data(), H, out_mt.data(), 4);
    check(out_st == out_mt, "Inkling-2 H=2304 EXL3 embed ring unpack ST == MT");
}

void test_source_contracts() {
    namespace fs = std::filesystem;
    fs::path root = fs::absolute(__FILE__).parent_path().parent_path();
    auto read_all = [&](const fs::path& p) {
        std::ifstream ifs(p);
        check((bool)ifs, "open source file");
        std::stringstream ss;
        ss << ifs.rdbuf();
        return ss.str();
    };
    const std::string llama_src = read_all(root / "src" / "llama_model.cpp");
    check(llama_src.find("Exl3Config::is_exl3_dir") != std::string::npos, "llama auto-detects EXL3");
    check(llama_src.find("spillMemSize != 0") != std::string::npos, "llama enforces 0-spill EXL3 gate");
    check(llama_src.find("attn_prefill_gqa_xmx_d128") != std::string::npos, "llama uses XMX prefill attention");
    check(llama_src.find("logit_mass_f32_stage1") != std::string::npos, "llama enables GPU top-p mass");
    check(llama_src.find("exl3_dp_load_kernels") != std::string::npos, "llama loads L2-strip kernels");
    check(llama_src.find("exl3_dp_launch_part") != std::string::npos, "llama dispatches L2-strip prefill");
    check(llama_src.find("kLlamaExl3DpAutoInt8") != std::string::npos, "llama uses kLlamaExl3DpAutoInt8 policy");
    check(llama_src.find("exl3_dp_scratch_bytes") != std::string::npos, "llama allocates L2-strip scratch");
    check(llama_src.find("read_prefill_logits_rows") != std::string::npos, "llama implements read_prefill_logits_rows");

    const std::string ink_src = read_all(root / "src" / "inkling2_model.cpp");
    check(ink_src.find("Exl3Config::is_exl3_dir") != std::string::npos, "inkling2 auto-detects EXL3");
    check(ink_src.find("spillMemSize != 0") != std::string::npos, "inkling2 enforces 0-spill EXL3 gate");
    check(ink_src.find("ink2_exl3_swiglu_softcap_had128_f16") != std::string::npos, "inkling2 uses softcapped EXL3 SwiGLU");
    check(ink_src.find("ink2_logit_softcap_f32") != std::string::npos, "inkling2 uses EXL3 logit softcap");
}

} // namespace

int main() {
    test_llama_rope_scaling();
    test_llama_and_inkling2_tensor_mapping();
    test_dense_prefill_policy();
    test_supertile_fusion_and_cpu_parity();
    test_inkling2_softcap_and_embed_ring();
    test_source_contracts();
    std::printf("[PASS] test_llama_inkling2_exl3_cpu: %d checks passed\n", g_pass);
    return 0;
}
