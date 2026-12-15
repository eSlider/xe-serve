// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit tests for DeepSeek-V4.1-Flash EXL3 (mul1) config contract, fail-closed gates,
// canonical model family normalization, and mixed-bitrate (2.0/2.5/4.0/6.0 bpw) super-tile packing.

#include "deepseek_v41_model.hpp"
#include "qwen4_exl3.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::string make_dsv41_config(const std::string& quant_json, int hidden = 5120, int inter = 2304) {
    return std::string(R"({
  "model_type": "deepseek_v41",
  "eos_token_id": 1,
  "quantization_config": )") + quant_json + R"(,
  "text_config": {
    "model_type": "deepseek_v41_text",
    "vocab_size": 129280,
    "hidden_size": )" + std::to_string(hidden) + R"(,
    "moe_intermediate_size": )" + std::to_string(inter) + R"(,
    "num_hidden_layers": 4,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "rope_theta": 10000,
    "compress_rope_theta": 160000,
    "rope_scaling": {
      "rope_type": "yarn",
      "factor": 16,
      "beta_fast": 32,
      "beta_slow": 1,
      "original_max_position_embeddings": 65536
    },
    "n_routed_experts": 16,
    "n_shared_experts": 1,
    "num_experts_per_tok": 6,
    "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc",
    "norm_topk_prob": true,
    "routed_scaling_factor": 1.5,
    "sliding_window": 128,
    "compress_ratios": [0, 0, 2, 2],
    "kv_source_layer_ids": [2],
    "index_source_layer_ids": [2],
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "engram_layer_ids": [1],
    "engram_num_embeddings": [1024],
    "engram_max_ngram_size": 4,
    "engram_n_heads": 8,
    "engram_head_dim": 256
  }
})";
}

static std::string write_tmp(const std::string& name, const std::string& body) {
    const fs::path p = fs::temp_directory_path() / name;
    std::ofstream ofs(p);
    ofs << body;
    return p.string();
}

int main() {
    // 1. Canonical family mapping
    assert(canonical_model_family("deepseek_v41") == "deepseek_v41");
    assert(canonical_model_family("deepseek_v41_text") == "deepseek_v41");

    // 2. EXL3 mul1 config accepted (matches turboderp/DeepSeek-V4.1-Flash-1017-exl3 2.25bpw)
    {
        const std::string p = write_tmp("test_dsv41_exl3_ok.json",
            make_dsv41_config(R"({"quant_method":"exl3","codebook":"mul1","bits":2.18,"head_bits":6})"));
        const auto cfg = xe2::DeepseekV41Config::from_file(p);
        assert(cfg.is_exl3);
        assert(cfg.expert_dtype == "exl3_mul1");
        assert(cfg.H == 5120 && cfg.inter == 2304 && cfg.vocab == 129280);
        fs::remove(p);
    }

    // 3. Non-mul1 EXL3 codebook fails closed
    {
        const std::string p = write_tmp("test_dsv41_exl3_mcg.json",
            make_dsv41_config(R"({"quant_method":"exl3","codebook":"mcg","bits":2.5})"));
        bool threw = false;
        try {
            (void)xe2::DeepseekV41Config::from_file(p);
        } catch (const std::exception& ex) {
            threw = std::string(ex.what()).find("mul1") != std::string::npos;
        }
        assert(threw);
        fs::remove(p);
    }

    // 4. Unaligned EXL3 intermediate size fails closed
    {
        const std::string p = write_tmp("test_dsv41_exl3_unaligned.json",
            make_dsv41_config(R"({"quant_method":"exl3","codebook":"mul1"})", 5120, 2336));
        bool threw = false;
        try {
            (void)xe2::DeepseekV41Config::from_file(p);
        } catch (const std::exception& ex) {
            threw = std::string(ex.what()).find("128-aligned") != std::string::npos;
        }
        assert(threw);
        fs::remove(p);
    }

    // 5. Native FP8 + FP4 config (DeepSeek-V4.1-Flash-1214 / 1017) still accepted cleanly
    {
        const std::string p = write_tmp("test_dsv41_fp8_ok.json",
            make_dsv41_config(R"({"quant_method":"fp8","activation_scheme":"dynamic","weight_block_size":[32,32],"scale_fmt":"ue8m0","expert_dtype":"fp4"})"));
        const auto cfg = xe2::DeepseekV41Config::from_file(p);
        assert(!cfg.is_exl3);
        assert(cfg.expert_dtype == "fp4");
        fs::remove(p);
    }

    // 6. All bitrates (1.5 bpw b3 through 6.0 bpw b12) repack cleanly via exl3_pack_supertile
    for (int bits2 : {3, 4, 5, 8, 12}) {
        assert(xe2::exl3_valid_bits2_with_b3(bits2));
        const int K = 256, N = 256;
        const size_t n_u16 = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(8 * bits2);
        std::vector<uint16_t> raw(n_u16);
        for (size_t i = 0; i < n_u16; ++i) raw[i] = (uint16_t)((i * 2654435761u) >> 16);
        std::vector<uint32_t> w_pack;
        xe2::exl3_pack_supertile(raw.data(), K, N, bits2, w_pack, 1);
        assert(w_pack.size() == xe2::exl3_supertile_words(K, N, bits2));
        assert(w_pack.size() * sizeof(uint32_t) == raw.size() * sizeof(uint16_t));
    }

    // 7. Fail-closed active shared-attention ratio mismatch (P0.5) & non-positive o_groups
    {
        std::string bad = make_dsv41_config(R"({"quant_method":"exl3","codebook":"mul1"})");
        auto pos = bad.find(R"("o_groups": 8)");
        bad.replace(pos, 13, R"("o_groups": 0)");
        const std::string p = write_tmp("test_dsv41_bad_ogroups.json", bad);
        bool threw = false;
        try { (void)xe2::DeepseekV41Config::from_file(p); } catch (const std::exception&) { threw = true; }
        assert(threw);
        fs::remove(p);
    }
    {
        std::string bad = make_dsv41_config(R"({"quant_method":"exl3","codebook":"mul1"})");
        auto pos = bad.find(R"("compress_ratios": [0, 0, 2, 2])");
        bad.replace(pos, 31, R"("compress_ratios": [0, 2, 1, 2])");
        auto pos2 = bad.find(R"("kv_source_layer_ids": [2])");
        bad.replace(pos2, 26, R"("kv_source_layer_ids": [1, 2])");
        auto pos3 = bad.find(R"("index_source_layer_ids": [2])");
        bad.replace(pos3, 29, R"("index_source_layer_ids": [1, 2])");
        const std::string p = write_tmp("test_dsv41_bad_ratio_chain.json", bad);
        bool threw = false;
        try { (void)xe2::DeepseekV41Config::from_file(p); } catch (const std::exception&) { threw = true; }
        assert(threw);
        fs::remove(p);
    }

    std::printf("test_dsv41_exl3_cpu: ALL PASSED\n");
    return 0;
}
