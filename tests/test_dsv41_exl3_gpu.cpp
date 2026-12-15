// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// End-to-end GPU parity & 3-tier / pipeline verification for DeepSeek-V4.1-Flash native EXL3 (mul1).
//
// Builds a synthetic 4-layer EXL3 mul1 checkpoint matching the exact real-world schema of
// turboderp/DeepSeek-V4.1-Flash-1017-exl3:
//   - F16 non-EXL3 weights (ffn.gate.{weight,bias}, engram.wkv.weight, indexer.{wk,weights_proj}.weight)
//   - Grouped 2-slice EXL3 attn.wo_a.slice.{0,1}.{suh,svh,mul1,trellis}
//   - Mixed-bitrate routed experts (2.0 bpw on even layers, 2.5 bpw on odd layers)
//   - 4.0 bpw dense/shared projections & 6.0 bpw head + compressor projections
//   - Standalone ngram_embedding.safetensors (F8_E4M3 + F8_E8M0) + engram_meta.safetensors
//
// Verifies on Intel Xe2 hardware:
//   G1  EXL3 GPU dense/lmhead kernels (M=1 decode, M=37 prefill, bits2={4,5,8,12}) match host exl3_unpack_matrix_bf16 FP32 ref
//   G2  DeepseekV41Model::validate() dry-run passes on the full EXL3 + standalone Engram directory
//   G3  Full forward (prefill S=37 + 8 decode steps): finite non-trivial logits and deterministic greedy tokens
//   G4  3-tier offloaded EXL3 (expert_vram_slots=4, 1 MiB host RAM -> O_DIRECT NVMe + parallel super-tile repack)
//       matches all-resident bit-for-bit (ndiff == 0 across all 9 steps)
//   G5  Pipeline --pp 2 (cut across compressed KV + indexer hand-off) matches --pp 1 bit-for-bit (ndiff == 0)
//   G9  Grouped routed MoE (S <= 16) matches the per-expert path bit-for-bit (bits2 3/5/4, S = 1, 2, 3, 6, 16,
//       resident and 4-slot multi-wave), and each row of S = 16 matches that row run alone (M-invariance)
//   G10 Prefill scratch lent by expert-slab slots: same bits as without a loan (one chunk and three chunks), every
//       slot returned after the prefill, prefill_scratch_bytes() bounds the scratch a prefill really holds
//       and, with --pp 3 (the last stage imports layer 2's KV), everything a stage allocates after setup
//   G11 Grouped prefill MoE (S > 16: Dec, I8 and Strip tiles) matches the per-expert path bit-for-bit (S = 17..2200,
//       resident and 4-slot multi-wave)
//   G12 Skipping the second input rotation of a projection pair with byte-equal suh (as shared_experts.w1 / w3 of the
//       real checkpoint) matches rotating every input (XE_DSV41_NO_PREP_REUSE=1) bit-for-bit
//   G13 Tight VRAM cap: elastic reserve, tight slot packing, offload parity and fail-closed caps
//   G14 DSpark drafter (3 synthetic MTP layers, BF16 main_proj, Markov head, confidence head): dspark_propose drafts,
//       proposal ids and probabilities are identical with the GPU Markov top-64 and the XE_DSV41_MARKOV_CPU reference
//       (greedy, sampled, confidence-gated; prompt 37 and 6 tokens, then after a 3-token accepted step), and a digest
//       of all of them plus the backbone logits (prefill, 3-token step, 4 decode steps) is printed to compare builds
//       (`<kernel_dir> <dev> <work_dir> --g12-only` runs only DSpark G14)

#include "../src/deepseek_v41_model.hpp"
#include "../src/dsv41_repack.hpp"
#include "../src/l0_runtime.hpp"
#include "../src/qwen4_exl3.hpp"
#include "../src/sampler.hpp"
#include "../src/safetensors.hpp"
#include "../src/vram_reserve.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace xe2;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

template <typename T>
static std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void write_safetensors(const fs::path& path, const std::vector<StEntry>& entries) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i) hdr += ",";
        hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); ++d) {
            if (d) hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        const uint64_t end = off + e.bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((hdr.size() + 8) % 8 != 0) hdr.push_back(' ');
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot write " + path.string());
    const uint64_t hlen = hdr.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), (std::streamsize)hdr.size());
    for (const auto& e : entries) {
        if (!e.bytes.empty()) ofs.write(reinterpret_cast<const char*>(e.bytes.data()), (std::streamsize)e.bytes.size());
    }
}

static void add_exl3_tensor(std::vector<StEntry>& entries, const std::string& base,
                            int N, int K, int bits2, float scale, std::mt19937& rng) {
    const int tk = K / 16, tn = N / 16, nw16 = 8 * bits2;
    std::vector<int16_t> tr((size_t)tk * (size_t)tn * (size_t)nw16);
    for (auto& w : tr) w = (int16_t)(rng() & 0xFFFFu);
    std::vector<uint16_t> suh((size_t)K), svh((size_t)N);
    for (int k = 0; k < K; ++k) suh[(size_t)k] = f32_to_f16((rng() & 1u) ? 1.0f : -1.0f);
    for (int n = 0; n < N; ++n) svh[(size_t)n] = f32_to_f16(((rng() & 1u) ? 1.0f : -1.0f) * scale);
    int32_t m1;
    std::memcpy(&m1, &kExl3Mul1Const, 4);
    entries.push_back({base + ".trellis", "I16", {tk, tn, nw16}, to_bytes(tr)});
    entries.push_back({base + ".suh", "F16", {K}, to_bytes(suh)});
    entries.push_back({base + ".svh", "F16", {N}, to_bytes(svh)});
    entries.push_back({base + ".mul1", "I32", {}, to_bytes(std::vector<int32_t>{m1})});
}

// Gives `base` the suh of `from` (same K), as the real checkpoint does for shared_experts.w1 / w3.
static void share_exl3_suh(std::vector<StEntry>& entries, const std::string& from, const std::string& base) {
    const StEntry* src = nullptr;
    StEntry* dst = nullptr;
    for (auto& e : entries) {
        if (e.name == from + ".suh") src = &e;
        if (e.name == base + ".suh") dst = &e;
    }
    if (!src || !dst || src->shape != dst->shape) throw std::runtime_error("share_exl3_suh: " + from + " -> " + base);
    dst->bytes = src->bytes;
}

static void add_bf16(std::vector<StEntry>& entries, const std::string& name, std::vector<int64_t> shape,
                     float scale, std::mt19937& rng, float bias = 0.0f) {
    size_t n = 1;
    for (auto d : shape) n *= (size_t)d;
    std::normal_distribution<float> nd(bias, scale);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
    entries.push_back({name, "BF16", std::move(shape), to_bytes(v)});
}

static void add_f16(std::vector<StEntry>& entries, const std::string& name, std::vector<int64_t> shape,
                    float scale, std::mt19937& rng, float bias = 0.0f) {
    size_t n = 1;
    for (auto d : shape) n *= (size_t)d;
    std::normal_distribution<float> nd(bias, scale);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f32_to_f16(nd(rng));
    entries.push_back({name, "F16", std::move(shape), to_bytes(v)});
}

static void add_f32(std::vector<StEntry>& entries, const std::string& name, std::vector<int64_t> shape,
                    float scale, std::mt19937& rng, float bias = 0.0f) {
    size_t n = 1;
    for (auto d : shape) n *= (size_t)d;
    std::normal_distribution<float> nd(bias, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = nd(rng);
    entries.push_back({name, "F32", std::move(shape), to_bytes(v)});
}

static void build_synthetic_exl3_dir(const fs::path& dir, bool dspark = false) {
    fs::create_directories(dir);
    constexpr int H = 256, inter = 128, vocab = 256, n_layers = 4;
    constexpr int nh = 4, hd = 512, q_lora = 128, o_lora = 128, o_groups = 2;
    constexpr int g_in = nh * hd / o_groups; // 1024
    constexpr int E = 8, idx_h = 32, idx_d = 128, hc = 4;
    constexpr int eg_rows = 64, eg_heads = 8, eg_dim = 256, eg_max_ng = 4;
    constexpr int eg_cols = eg_heads * (eg_max_ng - 1); // 24

    {
        std::ofstream cfg(dir / "config.json", std::ios::binary | std::ios::trunc);
        cfg << R"({
  "model_type": "deepseek_v41",
  "eos_token_id": 1,
  "quantization_config": {
    "quant_method": "exl3",
    "codebook": "mul1",
    "bits": 2.25,
    "head_bits": 6
  },
  "text_config": {
    "model_type": "deepseek_v41_text",
    "vocab_size": 256,
    "hidden_size": 256,
    "moe_intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 128,
    "o_lora_rank": 128,
    "o_groups": 2,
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
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc",
    "norm_topk_prob": true,
    "routed_scaling_factor": 1.5,
    "sliding_window": 16,
    "compress_ratios": [0, 0, 2, 2],
    "kv_source_layer_ids": [2],
    "index_source_layer_ids": [2],
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 12,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "engram_layer_ids": [1],
    "engram_num_embeddings": [64],
    "engram_max_ngram_size": 4,
    "engram_n_heads": 8,
    "engram_head_dim": 256)" << (dspark ? R"(,
    "num_nextn_predict_layers": 3,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 200,
    "dspark_target_layer_ids": [1, 2, 3],
    "dspark_markov_rank": 32,
    "dspark_n_routed_experts": 8,
    "dspark_num_experts_per_tok": 2)" : "") << R"(
  }
})";
    }

    std::mt19937 rng(20261214u);
    std::vector<StEntry> main_entries;
    add_bf16(main_entries, "embed.weight", {vocab, H}, 0.08f, rng);
    add_bf16(main_entries, "norm.weight", {H}, 0.05f, rng, 1.0f);
    add_exl3_tensor(main_entries, "head", vocab, H, 12, 0.03f, rng);

    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_bf16(main_entries, p + "attn_norm.weight", {H}, 0.05f, rng, 1.0f);
        add_bf16(main_entries, p + "ffn_norm.weight", {H}, 0.05f, rng, 1.0f);
        add_f32(main_entries, p + "hc_attn_fn", {24, hc * H}, 0.01f, rng);
        add_f32(main_entries, p + "hc_attn_scale", {3}, 0.01f, rng, 0.1f);
        add_f32(main_entries, p + "hc_attn_base", {24}, 0.05f, rng);
        add_f32(main_entries, p + "hc_ffn_fn", {24, hc * H}, 0.01f, rng);
        add_f32(main_entries, p + "hc_ffn_scale", {3}, 0.01f, rng, 0.1f);
        add_f32(main_entries, p + "hc_ffn_base", {24}, 0.05f, rng);

        add_exl3_tensor(main_entries, p + "attn.wq_a", q_lora, H, 8, 0.03f, rng);
        add_bf16(main_entries, p + "attn.q_norm.weight", {q_lora}, 0.05f, rng, 1.0f);
        add_exl3_tensor(main_entries, p + "attn.wq_b", nh * hd, q_lora, 8, 0.02f, rng);
        add_exl3_tensor(main_entries, p + "attn.wkv", hd, H, 8, 0.03f, rng);
        add_bf16(main_entries, p + "attn.kv_norm.weight", {hd}, 0.05f, rng, 1.0f);
        for (int g = 0; g < o_groups; ++g) {
            add_exl3_tensor(main_entries, p + "attn.wo_a.slice." + std::to_string(g), o_lora, g_in, 12, 0.02f, rng);
        }
        add_exl3_tensor(main_entries, p + "attn.wo_b", H, o_groups * o_lora, 8, 0.03f, rng);
        add_f32(main_entries, p + "attn.attn_sink", {nh}, 0.1f, rng);

        if (l == 2) {
            add_exl3_tensor(main_entries, p + "attn.compressor.wkv", hd, H, 12, 0.02f, rng);
            add_exl3_tensor(main_entries, p + "attn.compressor.wgate", hd, H, 12, 0.02f, rng);
            add_bf16(main_entries, p + "attn.compressor.norm.weight", {hd}, 0.05f, rng, 1.0f);
            add_exl3_tensor(main_entries, p + "attn.indexer.wq_b", idx_h * idx_d, q_lora, 12, 0.02f, rng);
            add_f16(main_entries, p + "attn.indexer.weights_proj.weight", {idx_h, H}, 0.03f, rng);
            add_f16(main_entries, p + "attn.indexer.wk.weight", {idx_d, hd}, 0.03f, rng);
            add_bf16(main_entries, p + "attn.indexer.k_norm.weight", {idx_d}, 0.05f, rng, 1.0f);
            share_exl3_suh(main_entries, p + "attn.compressor.wkv", p + "attn.compressor.wgate");
            share_exl3_suh(main_entries, p + "attn.wq_b", p + "attn.indexer.wq_b");
        }

        // F16 router + EXL3 shared experts + mixed 2.0/2.5 bpw routed experts
        add_f16(main_entries, p + "ffn.gate.weight", {E, H}, 0.05f, rng);
        add_f16(main_entries, p + "ffn.gate.bias", {E}, 0.02f, rng);
        add_exl3_tensor(main_entries, p + "ffn.shared_experts.w1", inter, H, 8, 0.03f, rng);
        add_exl3_tensor(main_entries, p + "ffn.shared_experts.w3", inter, H, 8, 0.03f, rng);
        add_exl3_tensor(main_entries, p + "ffn.shared_experts.w2", H, inter, 8, 0.03f, rng);
        if (l != 1) share_exl3_suh(main_entries, p + "ffn.shared_experts.w1", p + "ffn.shared_experts.w3");

        const int exp_b2 = (l == 0) ? 3 : ((l % 2 == 0) ? 4 : 5); // 1.5 bpw on L0, 2.0 bpw on L2, 2.5 bpw on L1/L3
        for (int e = 0; e < E; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            add_exl3_tensor(main_entries, ep + "w1", inter, H, exp_b2, 0.03f, rng);
            add_exl3_tensor(main_entries, ep + "w3", inter, H, exp_b2, 0.03f, rng);
            add_exl3_tensor(main_entries, ep + "w2", H, inter, exp_b2, 0.03f, rng);
        }

        if (l == 1) {
            add_f16(main_entries, p + "engram.wkv.weight", {H * (hc + 1), eg_cols * eg_dim}, 0.01f, rng);
            add_bf16(main_entries, p + "engram.q_weight", {hc, H}, 0.05f, rng, 1.0f);
            add_bf16(main_entries, p + "engram.k_weight", {hc, H}, 0.05f, rng, 1.0f);
        }
    }
    if (dspark) {
        // DSpark drafter: 3 MTP layers (no compressor), BF16 main_proj over the 3 target-layer taps, Markov + confidence head.
        constexpr int mr = 32;
        add_bf16(main_entries, "mtp.0.main_proj.weight", {H, 3 * H}, 0.03f, rng);
        add_bf16(main_entries, "mtp.0.main_norm.weight", {H}, 0.05f, rng, 1.0f);
        for (int m = 0; m < 3; ++m) {
            const std::string p = "mtp." + std::to_string(m) + ".";
            add_bf16(main_entries, p + "attn_norm.weight", {H}, 0.05f, rng, 1.0f);
            add_bf16(main_entries, p + "ffn_norm.weight", {H}, 0.05f, rng, 1.0f);
            add_f32(main_entries, p + "hc_attn_fn", {24, hc * H}, 0.01f, rng);
            add_f32(main_entries, p + "hc_attn_scale", {3}, 0.01f, rng, 0.1f);
            add_f32(main_entries, p + "hc_attn_base", {24}, 0.05f, rng);
            add_f32(main_entries, p + "hc_ffn_fn", {24, hc * H}, 0.01f, rng);
            add_f32(main_entries, p + "hc_ffn_scale", {3}, 0.01f, rng, 0.1f);
            add_f32(main_entries, p + "hc_ffn_base", {24}, 0.05f, rng);
            add_exl3_tensor(main_entries, p + "attn.wq_a", q_lora, H, 8, 0.03f, rng);
            add_bf16(main_entries, p + "attn.q_norm.weight", {q_lora}, 0.05f, rng, 1.0f);
            add_exl3_tensor(main_entries, p + "attn.wq_b", nh * hd, q_lora, 8, 0.02f, rng);
            add_exl3_tensor(main_entries, p + "attn.wkv", hd, H, 8, 0.03f, rng);
            add_bf16(main_entries, p + "attn.kv_norm.weight", {hd}, 0.05f, rng, 1.0f);
            for (int g = 0; g < o_groups; ++g)
                add_exl3_tensor(main_entries, p + "attn.wo_a.slice." + std::to_string(g), o_lora, g_in, 12, 0.02f, rng);
            add_exl3_tensor(main_entries, p + "attn.wo_b", H, o_groups * o_lora, 8, 0.03f, rng);
            add_f32(main_entries, p + "attn.attn_sink", {nh}, 0.1f, rng);
            add_f16(main_entries, p + "ffn.gate.weight", {E, H}, 0.05f, rng);
            add_f16(main_entries, p + "ffn.gate.bias", {E}, 0.02f, rng);
            add_exl3_tensor(main_entries, p + "ffn.shared_experts.w1", inter, H, 8, 0.03f, rng);
            add_exl3_tensor(main_entries, p + "ffn.shared_experts.w3", inter, H, 8, 0.03f, rng);
            add_exl3_tensor(main_entries, p + "ffn.shared_experts.w2", H, inter, 8, 0.03f, rng);
            for (int e = 0; e < E; ++e) {
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                add_exl3_tensor(main_entries, ep + "w1", inter, H, 4, 0.03f, rng);
                add_exl3_tensor(main_entries, ep + "w3", inter, H, 4, 0.03f, rng);
                add_exl3_tensor(main_entries, ep + "w2", H, inter, 4, 0.03f, rng);
            }
        }
        add_bf16(main_entries, "mtp.2.norm.weight", {H}, 0.05f, rng, 1.0f);
        add_bf16(main_entries, "mtp.2.markov_head.markov_w1.weight", {vocab, mr}, 0.5f, rng);
        add_bf16(main_entries, "mtp.2.markov_head.markov_w2.weight", {vocab, mr}, 0.5f, rng);
        add_f32(main_entries, "mtp.2.confidence_head.proj.weight", {1, H + mr}, 0.05f, rng);
    }
    write_safetensors(dir / "model.safetensors", main_entries);

    // Standalone ngram_embedding.safetensors (exact turboderp EXL3 layout)
    {
        std::vector<uint8_t> codes((size_t)eg_rows * eg_dim);
        std::vector<uint8_t> scales((size_t)eg_rows * (eg_dim / 32));
        for (auto& c : codes) c = (uint8_t)(rng() % 0x70u); // finite FP8 E4M3 codes
        for (auto& s : scales) s = 122u;                     // 2^-5
        write_safetensors(dir / "ngram_embedding.safetensors", {
            {"layers.1.engram.embed.weight", "F8_E4M3", {eg_rows, eg_dim}, std::move(codes)},
            {"layers.1.engram.embed.scale", "F8_E8M0", {eg_rows, eg_dim / 32}, std::move(scales)},
        });
    }
    // Standalone engram_meta.safetensors
    {
        std::vector<int32_t> tmap(vocab);
        for (int i = 0; i < vocab; ++i) tmap[(size_t)i] = i;
        std::vector<int64_t> mult = {17, 31, 53, 97};
        std::vector<int64_t> primes(1 * (eg_max_ng - 1) * eg_heads, 2);
        std::vector<int64_t> offs(eg_cols);
        for (int j = 0; j < eg_cols; ++j) offs[(size_t)j] = j * 2;
        std::vector<int32_t> pad = {2};
        write_safetensors(dir / "engram_meta.safetensors", {
            {"engram.token_map", "I32", {vocab}, to_bytes(tmap)},
            {"engram.hash_multipliers", "I64", {1, eg_max_ng}, to_bytes(mult)},
            {"engram.hash_primes", "I64", {1, eg_max_ng - 1, eg_heads}, to_bytes(primes)},
            {"engram.hash_offsets", "I64", {1, eg_cols}, to_bytes(offs)},
            {"engram.pad_id", "I32", {1}, to_bytes(pad)},
        });
    }
}

static void part1_exl3_kernel_parity(L0Runtime& rt, const std::string& kdir) {
    std::printf("[G1] EXL3 GPU kernel parity vs host exl3_unpack_matrix_bf16 (bits2=4,5,8,12; M=1,37)\n");
    ze_module_handle_t mod = rt.load_module(kdir, "qwen4_exl3");
    ze_module_handle_t mod128 = rt.load_module(kdir, "qwen4_exl3_decode128");
    auto k_in = rt.get_kernel(mod128, "exl3_input_had128_bf16");

    std::mt19937 rng(1337u);
    const int K = 256, N = 256;
    for (int bits2 : {3, 4, 5, 8, 12}) {
        const int tk = K / 16, tn = N / 16, nw16 = 8 * bits2;
        std::vector<uint16_t> raw((size_t)tk * tn * nw16);
        for (auto& w : raw) w = (uint16_t)(rng() & 0xFFFFu);
        std::vector<uint16_t> suh(K), svh(N);
        for (int i = 0; i < K; ++i) suh[(size_t)i] = f32_to_f16((rng() & 1u) ? 1.0f : -1.0f);
        for (int i = 0; i < N; ++i) svh[(size_t)i] = f32_to_f16(((rng() & 1u) ? 1.0f : -1.0f) * 0.05f);

        std::vector<uint16_t> w_ref_bf16 = exl3_unpack_matrix_bf16(raw.data(), suh.data(), svh.data(), K, N, bits2);
        std::vector<uint32_t> w_pack(exl3_supertile_words(K, N, bits2));
        exl3_pack_supertile_into(raw.data(), K, N, bits2, w_pack.data(), 1);

        void* d_w = rt.alloc_device(w_pack.size() * 4, 256);
        void* d_suh = rt.alloc_device(suh.size() * 2, 64);
        void* d_svh = rt.alloc_device(svh.size() * 2, 64);
        rt.h2d(d_w, w_pack.data(), w_pack.size() * 4);
        rt.h2d(d_suh, suh.data(), suh.size() * 2);
        rt.h2d(d_svh, svh.data(), svh.size() * 2);
        rt.sync();

        for (int M : {1, 37}) {
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<uint16_t> x((size_t)M * K);
            for (auto& v : x) v = f32_to_bf16(nd(rng));
            void* d_x = rt.alloc_device(x.size() * 2, 64);
            void* d_a = rt.alloc_device((size_t)M * K * 2, 64);
            void* d_y = rt.alloc_device((size_t)M * N * 2, 64);
            rt.h2d(d_x, x.data(), x.size() * 2);
            rt.sync();
            rt.launch(k_in, (uint32_t)(K / 128), (uint32_t)M, 1u, 16u, 1u, 1u, d_x, d_suh, d_a, M, K);
            const std::string kname = (M <= 16 ? "exl3_mul1_dense_dec_b" : "exl3_mul1_dense_pre_f16_b") + std::to_string(bits2);
            auto k_mm = rt.get_kernel(M <= 16 ? mod128 : mod, kname.c_str());
            if (M <= 16) rt.launch(k_mm, (uint32_t)(N / 128), 1u, 1u, 512u, 1u, 1u, d_a, d_w, d_svh, d_y, M, N, K, 1);
            else rt.launch(k_mm, (uint32_t)(N / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u, d_a, d_w, d_svh, d_y, M, N, K, 1);
            std::vector<uint16_t> got((size_t)M * N);
            rt.sync();
            rt.d2h(got.data(), d_y, got.size() * 2);
            rt.sync();

            double dot = 0, ng = 0, nr = 0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double ref = 0;
                    for (int k = 0; k < K; ++k)
                        ref += (double)bf16_to_f32(x[(size_t)m * K + k]) * (double)bf16_to_f32(w_ref_bf16[(size_t)n * K + k]);
                    double g = (double)bf16_to_f32(got[(size_t)m * N + n]);
                    dot += g * ref;
                    ng += g * g;
                    nr += ref * ref;
                }
            }
            const double cos = dot / (std::sqrt(ng * nr) + 1e-30);
            std::printf("  bits2=%-2d M=%-2d cos=%.6f\n", bits2, M, cos);
            CHECK(cos > 0.999, "EXL3 bits2=%d M=%d cos=%.6f", bits2, M, cos);
            rt.free_device(d_x, x.size() * 2);
            rt.free_device(d_a, (size_t)M * K * 2);
            rt.free_device(d_y, (size_t)M * N * 2);
        }
        rt.free_device(d_w, w_pack.size() * 4);
        rt.free_device(d_suh, suh.size() * 2);
        rt.free_device(d_svh, svh.size() * 2);
    }
}

// Select the largest kept scores above -inf; break ties by position, then emit in position order.
static std::vector<int32_t> topk_oracle(const std::vector<float>& sc, const std::vector<uint8_t>& kp, int rows, int Tc, int k_req,
                                        int out_k, int use_keep, int offset, int kb) {
    std::vector<int32_t> res;
    for (int s = 0; s < rows; ++s) {
        std::vector<std::pair<uint32_t, int>> cand;
        for (int t = 0; t < Tc; ++t) {
            const float v = sc[(size_t)s * Tc + t];
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const bool kept = !use_keep || kp[(size_t)s * ((Tc + kb - 1) / kb) + t / kb];
            if (v > -INFINITY && kept) cand.emplace_back((u & 0x80000000u) ? ~u : (u | 0x80000000u), t);
        }
        std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const int k = std::min({k_req, out_k, (int)cand.size()});
        std::vector<int> idx;
        for (int i = 0; i < k; ++i) idx.push_back(cand[(size_t)i].second);
        std::sort(idx.begin(), idx.end());
        for (int i = 0; i < k; ++i) res.push_back(idx[(size_t)i] + offset);
        for (int i = k; i < out_k; ++i) res.push_back(-1);
    }
    return res;
}

static void part1b_topk_sorted(L0Runtime& rt, const std::string& kdir) {
    std::printf("[G1b] dsv41_topk_sorted radix select vs CPU oracle (masks / ties / -inf tails / shapes)\n");
    ze_module_handle_t mod = rt.load_module(kdir, "deepseek_v41_ops");
    auto kern = rt.get_kernel(mod, "dsv41_topk_sorted");

    std::mt19937 rng(4242u);
    struct Case { int rows, Tc, k_req, out_k, use_keep, offset, kb, mode; };
    const Case cases[] = {
        {3, 1, 8, 8, 0, 0, 1, 0},            // single position
        {3, 1023, 64, 64, 0, 0, 1, 0},       // just under one 1024 tile
        {3, 1024, 64, 64, 0, 0, 1, 0},       // exact tile
        {3, 1025, 64, 64, 0, 0, 1, 0},       // ragged tail
        {3, 4097, 2048, 2048, 0, 0, 1, 0},
        {2, 257, 0, 17, 0, 0, 1, 0},         // empty selection must fill the row
        {2, 32301, 2048, 2048, 0, 0, 1, 0},  // the profiled 32K shape
        {2, 5000, 1000, 1200, 1, 7, 64, 0},  // block keep mask, k < out_k, offset
        {2, 5000, 4000, 1200, 1, 0, 64, 0},  // k_req > out_k, fewer kept than k_req
        {4, 777, 50, 50, 0, 0, 1, 1},        // two-value ties across the threshold
        {4, 777, 50, 50, 0, 0, 1, 2},        // all equal
        {4, 777, 50, 50, 1, 3, 8, 2},        // all-equal kept subset
        {3, 2049, 1024, 1024, 0, 0, 1, 3},   // +inf / -0.0f / +0.0f mix
        {3, 4000, 64, 64, 0, 0, 1, 4},       // every value -inf or masked out
        {3, 4000, 64, 64, 1, 0, 1, 4},       // every value masked out
        {3, 37, 64, 64, 0, 0, 1, 0},         // fewer finite than k_req
    };
    for (const Case& c : cases) {
        std::uniform_real_distribution<float> nd(-3.0f, 3.0f);
        std::vector<float> sc((size_t)c.rows * c.Tc, -INFINITY);
        std::vector<uint8_t> kp((size_t)c.rows * ((c.Tc + c.kb - 1) / c.kb), 1);
        for (size_t i = 0; i < sc.size(); ++i) {
            const float r = nd(rng);
            float v = r;
            if (c.mode == 1) v = (r > 0.0f) ? 1.0f : -1.0f;                      // threshold falls inside a tie group
            if (c.mode == 2) v = 0.25f;                                          // one distinct value
            if (c.mode == 3) {                                                   // signed zeros + infs
                const int j = (int)(i % 11);
                v = j == 0 ? INFINITY : (j == 1 ? -0.0f : (j == 2 ? 0.0f : r));
                v = (j == 3) ? -INFINITY : v;
            }
            sc[i] = c.mode == 4 && !c.use_keep ? -INFINITY : v;
        }
        const int keep_stride = (int)kp.size() / c.rows;
        if (c.use_keep)
            for (size_t i = 0; i < kp.size(); ++i) kp[i] = c.mode != 4 && (i % keep_stride) % 5 != 2;
        const std::vector<int32_t> ref = topk_oracle(sc, kp, c.rows, c.Tc, c.k_req, c.out_k, c.use_keep, c.offset, c.kb);

        void* d_sc = rt.alloc_device(sc.size() * 4, 64);
        void* d_kp = c.use_keep ? rt.alloc_device(kp.size(), 64) : nullptr;
        void* d_out = rt.alloc_device((size_t)c.rows * c.out_k * 4, 64);
        rt.h2d(d_sc, sc.data(), sc.size() * 4);
        if (c.use_keep) rt.h2d(d_kp, kp.data(), kp.size());
        rt.sync();
        rt.launch(kern, (uint32_t)c.rows, 1u, 1u, 256u, 1u, 1u, d_sc, c.use_keep ? d_kp : d_sc, d_out, c.Tc, c.Tc, c.k_req, c.out_k,
                  c.use_keep, c.offset, keep_stride, c.kb, 0, 1);
        std::vector<int32_t> got((size_t)c.rows * c.out_k, 0x7BADBAD);
        rt.sync();
        rt.d2h(got.data(), d_out, got.size() * 4);
        rt.sync();
        int bad = -1;
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != ref[i]) { bad = (int)i; break; }
        std::printf("  rows=%d Tc=%-5d k=%-4d out_k=%-4d keep=%d kb=%d mode=%d : %s\n", c.rows, c.Tc, c.k_req, c.out_k, c.use_keep,
                    c.kb, c.mode, bad < 0 ? "ok" : "MISMATCH");
        CHECK(bad < 0, "topk rows=%d Tc=%d k=%d keep=%d mode=%d first diff at %d got %d want %d", c.rows, c.Tc, c.k_req,
              c.use_keep, c.mode, bad, bad < 0 ? 0 : got[(size_t)bad], bad < 0 ? 0 : ref[(size_t)bad]);
        rt.free_device(d_sc, sc.size() * 4);
        if (c.use_keep) rt.free_device(d_kp, kp.size());
        rt.free_device(d_out, got.size() * 4);
    }
}

// G14: DSpark drafter end to end. Returns the digest of every draft, proposal id and probability.
static uint64_t part_g12_dspark(const std::string& kdir, int dev, const fs::path& work) {
    std::printf("[G12] DSpark dspark_propose: GPU Markov top-64 vs XE_DSV41_MARKOV_CPU reference\n");
    const fs::path dir = work.string() + "_dspark";
    build_synthetic_exl3_dir(dir, /*dspark=*/true);
    DeepseekV41PipelineOptions po;
    po.devices.assign(1, dev);
    po.pp = 1;
    po.model.kernel_dir = kdir;
    po.model.max_seq_len = 128;
    DeepseekV41Pipeline p(dir.string(), po);
    CHECK(p.has_dspark(), "DSpark weights not loaded");
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* d, size_t n) {
        const uint8_t* b = (const uint8_t*)d;
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    };
    struct Draft { std::vector<int> toks; std::vector<std::vector<int>> qi; std::vector<std::vector<float>> qp; };
    auto propose = [&](int tok, int n_acc, int acc_start, bool greedy, bool cpu, const char* conf) {
        setenv("XE_DSV41_MARKOV_CPU", cpu ? "1" : "0", 1);
        if (conf) setenv("XE_DSPARK_CONF", conf, 1); else unsetenv("XE_DSPARK_CONF");
        SamplingParams sp;
        sp.temperature = greedy ? 0.0f : 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 20;
        Sampler sampler(1234);
        Draft d;
        p.dspark_propose(tok, n_acc, acc_start, 5, sp, sampler, greedy, d.toks, d.qi, d.qp);
        return d;
    };
    auto same = [](const Draft& a, const Draft& b) {
        if (a.toks != b.toks || a.qi != b.qi || a.qp.size() != b.qp.size()) return false;
        for (size_t i = 0; i < a.qp.size(); ++i)
            if (a.qp[i].size() != b.qp[i].size() ||
                (!a.qp[i].empty() && std::memcmp(a.qp[i].data(), b.qp[i].data(), a.qp[i].size() * 4) != 0)) return false;
        return true;
    };
    int next_pos = 0, next_tok = 0;
    for (int len : {37, 6}) {
        std::vector<int32_t> prompt((size_t)len);
        for (int i = 0; i < len; ++i) prompt[(size_t)i] = (i * 7 + 3) % 256;
        std::vector<float> lg;
        const int t = p.forward(prompt, 0, &lg);
        mix(&t, 4);
        mix(lg.data(), lg.size() * 4);
        p.dspark_seed_prefill(len);
        int n_acc = 0, acc_start = len, tok = t;
        for (int step = 0; step < 2; ++step) {
            for (int mode = 0; mode < 3; ++mode) {
                const bool greedy = mode == 0;
                const char* conf = mode == 2 ? "0.9" : nullptr;
                const Draft g = propose(tok, n_acc, acc_start, greedy, false, conf);
                const Draft c = propose(tok, n_acc, acc_start, greedy, true, conf);
                const bool ok = same(g, c);
                CHECK(ok, "G12 len=%d step=%d mode=%d GPU drafts differ from the CPU reference", len, step, mode);
                std::printf("  prompt %-2d step %d %-7s drafts:", len, step, mode == 0 ? "greedy" : mode == 1 ? "sampled" : "conf0.9");
                for (int x : g.toks) std::printf(" %d", x);
                std::printf("  (GPU == CPU reference: %s)\n", ok ? "yes" : "NO");
                mix(g.toks.data(), g.toks.size() * 4);
                for (const auto& v : g.qi) mix(v.data(), v.size() * 4);
                for (const auto& v : g.qp) mix(v.data(), v.size() * 4);
            }
            if (step == 0) {
                // Accept a 3-token step [tok, 2 greedy drafts] so the next propose ingests 3 backbone rows.
                const Draft g = propose(tok, n_acc, acc_start, true, false, nullptr);
                const std::vector<int32_t> ver = {tok, g.toks.size() > 0 ? g.toks[0] : 0, g.toks.size() > 1 ? g.toks[1] : 0};
                const int pos = acc_start + n_acc;
                const int nt = p.forward(ver, pos, &lg);
                mix(&nt, 4);
                mix(lg.data(), lg.size() * 4);
                acc_start = pos;
                n_acc = 3;
                tok = nt;
            }
        }
        next_pos = acc_start + n_acc;
        next_tok = tok;
    }
    // Backbone single-token decode after the drafts (S = 1 kernels: mHC, small-row sparse attention, M < 8 linears).
    {
        std::vector<float> lg;
        int t = next_tok;
        for (int s = 0; s < 4; ++s) {
            t = p.forward({t}, next_pos + s, &lg);
            mix(&t, 4);
            mix(lg.data(), lg.size() * 4);
        }
    }
    unsetenv("XE_DSV41_MARKOV_CPU");
    unsetenv("XE_DSPARK_CONF");
    std::printf("  G12 digest %016llx\n", (unsigned long long)h);
    return h;
}

// ---------------------------------------------------------------------------------------------------------------
// Real-shape stage benchmark (mode "bench"): the released DeepSeek-V4.1-Flash geometry (H = 5120, I = 2304, 64 heads,
// q_lora 1280, o_lora 1024 x 8 groups, vocab 129280, hc 4, window 128, index top-k 512, candidate blocks of 8) over
// the first `n_layers` layers, with 16 routed experts (top-6) per layer instead of 384: a token touches the same
// expert bytes, only the router reads a smaller gate. Weights are random; the run measures time, not quality.
// One shard per layer plus an index; the directory is reused when its stamp matches.
// ---------------------------------------------------------------------------------------------------------------
struct FastRng {   // splitmix64: the 6.7 GB of random weights in seconds instead of minutes
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni(float scale) { return ((float)(next() >> 40) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * scale; }
};

static void add_fast(std::vector<StEntry>& entries, const std::string& name, const char* dtype, std::vector<int64_t> shape,
                     float scale, FastRng& r, float bias = 0.0f) {
    size_t n = 1;
    for (auto d : shape) n *= (size_t)d;
    const std::string dt = dtype;
    if (dt == "F32") {
        std::vector<float> v(n);
        for (auto& x : v) x = bias + r.uni(scale);
        entries.push_back({name, dt, std::move(shape), to_bytes(v)});
        return;
    }
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = dt == "BF16" ? f32_to_bf16(bias + r.uni(scale)) : f32_to_f16(bias + r.uni(scale));
    entries.push_back({name, dt, std::move(shape), to_bytes(v)});
}

static void add_exl3_fast(std::vector<StEntry>& entries, const std::string& base, int N, int K, int bits2, float scale, FastRng& r) {
    const int tk = K / 16, tn = N / 16, nw16 = 8 * bits2;
    std::vector<uint64_t> tr(((size_t)tk * tn * nw16 + 3) / 4);
    for (auto& w : tr) w = r.next();
    std::vector<uint8_t> trb((size_t)tk * tn * nw16 * 2);
    std::memcpy(trb.data(), tr.data(), trb.size());
    std::vector<uint16_t> suh((size_t)K), svh((size_t)N);
    for (auto& v : suh) v = f32_to_f16((r.next() & 1u) ? 1.0f : -1.0f);
    for (auto& v : svh) v = f32_to_f16(((r.next() & 1u) ? 1.0f : -1.0f) * scale);
    int32_t m1;
    std::memcpy(&m1, &kExl3Mul1Const, 4);
    entries.push_back({base + ".trellis", "I16", {tk, tn, nw16}, std::move(trb)});
    entries.push_back({base + ".suh", "F16", {K}, to_bytes(suh)});
    entries.push_back({base + ".svh", "F16", {N}, to_bytes(svh)});
    entries.push_back({base + ".mul1", "I32", {}, to_bytes(std::vector<int32_t>{m1})});
}

static void build_real_shape_dir(const fs::path& dir, int n_layers) {
    const std::string stamp = "real-shape v1 L=" + std::to_string(n_layers);
    {
        std::ifstream in(dir / "STAMP");
        std::string s;
        if (in && std::getline(in, s) && s == stamp) return;
    }
    fs::remove_all(dir);
    fs::create_directories(dir);
    constexpr int H = 5120, inter = 2304, vocab = 129280, nh = 64, hd = 512, q_lora = 1280, o_lora = 1024, o_groups = 8;
    constexpr int g_in = nh * hd / o_groups, E = 16, idx_h = 32, idx_d = 128, hc = 4;
    constexpr int eg_rows = 64, eg_heads = 8, eg_dim = 256, eg_max_ng = 4, eg_cols = eg_heads * (eg_max_ng - 1);
    const std::vector<int> kv_src = {2, 8, 14}, engram = {1, 14};
    auto is_in = [](const std::vector<int>& v, int l) { return std::find(v.begin(), v.end(), l) != v.end(); };
    std::string ratios, kv_ids, eg_ids, eg_num;
    for (int l = 0; l < n_layers; ++l) ratios += (l ? "," : "") + std::to_string(l < 2 ? 0 : 2);
    for (int l : kv_src) if (l < n_layers) kv_ids += (kv_ids.empty() ? "" : ",") + std::to_string(l);
    for (int l : engram) if (l < n_layers) { eg_ids += (eg_ids.empty() ? "" : ",") + std::to_string(l); eg_num += (eg_num.empty() ? "" : ",") + std::to_string(eg_rows); }
    {
        std::ofstream cfg(dir / "config.json", std::ios::binary | std::ios::trunc);
        cfg << "{\"model_type\":\"deepseek_v41\",\"eos_token_id\":1,"
               "\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"bits\":2.25,\"head_bits\":6},"
               "\"text_config\":{\"model_type\":\"deepseek_v41_text\",\"vocab_size\":" << vocab << ",\"hidden_size\":" << H
            << ",\"moe_intermediate_size\":" << inter << ",\"num_hidden_layers\":" << n_layers
            << ",\"num_attention_heads\":" << nh << ",\"num_key_value_heads\":1,\"head_dim\":" << hd
            << ",\"qk_rope_head_dim\":64,\"q_lora_rank\":" << q_lora << ",\"o_lora_rank\":" << o_lora << ",\"o_groups\":" << o_groups
            << ",\"swiglu_limit\":10.0,\"rms_norm_eps\":1e-20,\"rope_theta\":10000,\"compress_rope_theta\":160000,"
               "\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":16,\"beta_fast\":32,\"beta_slow\":1,\"original_max_position_embeddings\":65536},"
               "\"n_routed_experts\":" << E << ",\"n_shared_experts\":1,\"num_experts_per_tok\":6,\"scoring_func\":\"sqrtsoftplus\","
               "\"topk_method\":\"noaux_tc\",\"norm_topk_prob\":true,\"routed_scaling_factor\":1.5,\"sliding_window\":128,"
               "\"compress_ratios\":[" << ratios << "],\"kv_source_layer_ids\":[" << kv_ids << "],\"index_source_layer_ids\":[" << kv_ids
            << "],\"index_n_heads\":" << idx_h << ",\"index_head_dim\":" << idx_d << ",\"index_topk\":512,"
               "\"candidate_source_layer_id\":8,\"candidate_topk_blocks\":2048,\"candidate_block_size\":8,"
               "\"hc_mult\":4,\"hc_sinkhorn_iters\":20,\"hc_eps\":1e-6,\"engram_layer_ids\":[" << eg_ids
            << "],\"engram_num_embeddings\":[" << eg_num << "],\"engram_max_ngram_size\":4,\"engram_n_heads\":8,\"engram_head_dim\":256}}";
    }
    FastRng r{20261215u};
    std::vector<std::pair<std::string, std::string>> wmap;   // tensor -> shard
    auto flush = [&](std::vector<StEntry>& es, const std::string& shard) {
        for (const auto& e : es) wmap.push_back({e.name, shard});
        write_safetensors(dir / shard, es);
        es.clear();
    };
    std::vector<StEntry> es;
    add_fast(es, "embed.weight", "BF16", {vocab, H}, 0.08f, r);
    add_fast(es, "norm.weight", "BF16", {H}, 0.05f, r, 1.0f);
    add_exl3_fast(es, "head", vocab, H, 12, 0.03f, r);
    flush(es, "model-embed-head.safetensors");
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_fast(es, p + "attn_norm.weight", "BF16", {H}, 0.05f, r, 1.0f);
        add_fast(es, p + "ffn_norm.weight", "BF16", {H}, 0.05f, r, 1.0f);
        add_fast(es, p + "hc_attn_fn", "F32", {24, hc * H}, 0.01f, r);
        add_fast(es, p + "hc_attn_scale", "F32", {3}, 0.01f, r, 0.1f);
        add_fast(es, p + "hc_attn_base", "F32", {24}, 0.05f, r);
        add_fast(es, p + "hc_ffn_fn", "F32", {24, hc * H}, 0.01f, r);
        add_fast(es, p + "hc_ffn_scale", "F32", {3}, 0.01f, r, 0.1f);
        add_fast(es, p + "hc_ffn_base", "F32", {24}, 0.05f, r);
        add_exl3_fast(es, p + "attn.wq_a", q_lora, H, 8, 0.03f, r);
        add_fast(es, p + "attn.q_norm.weight", "BF16", {q_lora}, 0.05f, r, 1.0f);
        add_exl3_fast(es, p + "attn.wq_b", nh * hd, q_lora, 8, 0.02f, r);
        add_exl3_fast(es, p + "attn.wkv", hd, H, 8, 0.03f, r);
        add_fast(es, p + "attn.kv_norm.weight", "BF16", {hd}, 0.05f, r, 1.0f);
        for (int g = 0; g < o_groups; ++g) add_exl3_fast(es, p + "attn.wo_a.slice." + std::to_string(g), o_lora, g_in, 12, 0.02f, r);
        add_exl3_fast(es, p + "attn.wo_b", H, o_groups * o_lora, 8, 0.03f, r);
        add_fast(es, p + "attn.attn_sink", "F32", {nh}, 0.1f, r);
        if (is_in(kv_src, l)) {
            add_exl3_fast(es, p + "attn.compressor.wkv", hd, H, 12, 0.02f, r);
            add_exl3_fast(es, p + "attn.compressor.wgate", hd, H, 12, 0.02f, r);
            add_fast(es, p + "attn.compressor.norm.weight", "BF16", {hd}, 0.05f, r, 1.0f);
            add_exl3_fast(es, p + "attn.indexer.wq_b", idx_h * idx_d, q_lora, 12, 0.02f, r);
            add_fast(es, p + "attn.indexer.weights_proj.weight", "F16", {idx_h, H}, 0.03f, r);
            add_fast(es, p + "attn.indexer.wk.weight", "F16", {idx_d, hd}, 0.03f, r);
            add_fast(es, p + "attn.indexer.k_norm.weight", "BF16", {idx_d}, 0.05f, r, 1.0f);
        }
        add_fast(es, p + "ffn.gate.weight", "F16", {E, H}, 0.05f, r);
        add_fast(es, p + "ffn.gate.bias", "F16", {E}, 0.02f, r);
        add_exl3_fast(es, p + "ffn.shared_experts.w1", inter, H, 8, 0.03f, r);
        add_exl3_fast(es, p + "ffn.shared_experts.w3", inter, H, 8, 0.03f, r);
        add_exl3_fast(es, p + "ffn.shared_experts.w2", H, inter, 8, 0.03f, r);
        for (int e = 0; e < E; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            add_exl3_fast(es, ep + "w1", inter, H, 4, 0.03f, r);
            add_exl3_fast(es, ep + "w3", inter, H, 4, 0.03f, r);
            add_exl3_fast(es, ep + "w2", H, inter, 4, 0.03f, r);
        }
        if (is_in(engram, l)) {
            add_fast(es, p + "engram.wkv.weight", "F16", {H * (hc + 1), eg_cols * eg_dim}, 0.01f, r);
            add_fast(es, p + "engram.q_weight", "BF16", {hc, H}, 0.05f, r, 1.0f);
            add_fast(es, p + "engram.k_weight", "BF16", {hc, H}, 0.05f, r, 1.0f);
        }
        char shard[64];
        std::snprintf(shard, sizeof(shard), "model-layer-%02d.safetensors", l);
        flush(es, shard);
    }
    {
        std::ofstream idx(dir / "model.safetensors.index.json", std::ios::binary | std::ios::trunc);
        idx << "{\"metadata\":{},\"weight_map\":{";
        for (size_t i = 0; i < wmap.size(); ++i) idx << (i ? "," : "") << "\"" << wmap[i].first << "\":\"" << wmap[i].second << "\"";
        idx << "}}";
    }
    {
        std::vector<StEntry> eg;
        for (int l : engram) {
            if (l >= n_layers) continue;
            std::vector<uint8_t> codes((size_t)eg_rows * eg_dim), scales((size_t)eg_rows * (eg_dim / 32), 122u);
            for (auto& c : codes) c = (uint8_t)(r.next() % 0x70u);
            eg.push_back({"layers." + std::to_string(l) + ".engram.embed.weight", "F8_E4M3", {eg_rows, eg_dim}, std::move(codes)});
            eg.push_back({"layers." + std::to_string(l) + ".engram.embed.scale", "F8_E8M0", {eg_rows, eg_dim / 32}, std::move(scales)});
        }
        write_safetensors(dir / "ngram_embedding.safetensors", eg);
        std::vector<int32_t> tmap(vocab);
        for (int i = 0; i < vocab; ++i) tmap[(size_t)i] = i % 16000;
        const int n_eg = (int)eg.size() / 2;
        std::vector<int64_t> mult((size_t)n_eg * eg_max_ng), primes((size_t)n_eg * (eg_max_ng - 1) * eg_heads, 2), offs((size_t)n_eg * eg_cols);
        for (size_t i = 0; i < mult.size(); ++i) mult[i] = 17 + 14 * (int64_t)i;
        for (size_t j = 0; j < offs.size(); ++j) offs[j] = (int64_t)(j % eg_cols) * 2;
        write_safetensors(dir / "engram_meta.safetensors", {
            {"engram.token_map", "I32", {vocab}, to_bytes(tmap)},
            {"engram.hash_multipliers", "I64", {n_eg, eg_max_ng}, to_bytes(mult)},
            {"engram.hash_primes", "I64", {n_eg, eg_max_ng - 1, eg_heads}, to_bytes(primes)},
            {"engram.hash_offsets", "I64", {n_eg, eg_cols}, to_bytes(offs)},
            {"engram.pad_id", "I32", {1}, to_bytes(std::vector<int32_t>{2})},
        });
    }
    std::ofstream(dir / "STAMP") << stamp << "\n";
}

// Prefill `ctx` tokens, then time `iters` serial decode steps (S = 1) and `iters` verify calls (S = 6, each rolled back
// to the same position) through 1 stage on `dev` and 2 stages on {dev, dev2}. Times are host wall clock per call,
// steady state (5 warm-up calls first). Logits of the first 4 decode steps and of the first verify call are compared
// across the stage counts bit for bit. slots > 0: that many VRAM expert slots per stage (offload).
// Copy primitives a stage hand-off can use between `dev` and `dev2` (one shared context), timed with a sync each, for
// the h payload of S = 1, 6 and 16 rows at H = 5120, hc = 4: P2P push (source list writes the peer), P2P pull (the
// destination list reads the peer), pinned host bounce, pageable host bounce. Median of 200 after 10 warm-ups.
static void bench_hop_primitives(int dev, int dev2) {
    L0Runtime a(dev);
    L0Runtime b(dev2, a.context_);
    const bool peer = L0Runtime::can_access_peer(a, b) && L0Runtime::can_access_peer(b, a);
    const size_t maxb = 16ull * 4 * 5120 * 2 + (256u << 10);   // h of 16 rows plus the five small regions
    void* da = a.alloc_device(maxb, 256);
    void* db = b.alloc_device_peer(maxb, 256);
    void* db2 = b.alloc_device(maxb, 256);
    void* da2 = a.alloc_device_peer(maxb, 256);
    if (peer && a.device_ != b.device_) {
        ze_check(zeContextMakeMemoryResident(a.context_, a.device_, db, maxb), "resident db");
        ze_check(zeContextMakeMemoryResident(b.context_, b.device_, da, maxb), "resident da");
    }
    uint8_t* hp = (uint8_t*)a.alloc_host(maxb, 64);
    std::vector<uint8_t> pg(maxb);
    a.memset_zero(da, maxb);
    b.memset_zero(db2, maxb);
    a.sync();
    b.sync();
    using clk = std::chrono::steady_clock;
    auto time = [&](auto&& fn) {
        std::vector<double> v;
        for (int i = 0; i < 210; ++i) {
            const auto t0 = clk::now();
            fn();
            if (i >= 10) v.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::printf("[hop] devices %d -> %d, peer access %s\n", dev, dev2, peer ? "yes" : "no");
    for (int S : {1, 6, 16}) {
        const size_t n = (size_t)S * 4 * 5120 * 2;
        const double push = peer ? time([&] { a.d2d(db, da, n); a.sync(); }) : -1;
        const double pull = peer ? time([&] { b.d2d(db2, da, n); b.sync(); }) : -1;
        const double pin = time([&] { a.d2h(hp, da, n); a.sync(); b.h2d(db2, hp, n); b.sync(); });
        const double pin_d2h = time([&] { a.d2h(hp, da, n); a.sync(); });
        const double pin_h2d = time([&] { b.h2d(db2, hp, n); b.sync(); });
        const double pag = time([&] { a.d2h(pg.data(), da, n); a.sync(); b.h2d(db2, pg.data(), n); b.sync(); });
        // the regions of one linked verify hand-off at S rows: 3 compressed-KV rows, 3 index-key rows, top-k 512, a
        // 2048-entry candidate mask, h, pm (six copies, one sync)
        const size_t parts[6] = {3 * 1024, 3 * 256, (size_t)S * 512 * 4, (size_t)S * 256, n, (size_t)S * 16};
        auto seq = [&](bool p2p) {
            size_t off = 0;
            for (size_t q : parts) {
                if (p2p) a.d2d((uint8_t*)db + off, (uint8_t*)da + off, q);
                else a.d2h(hp + off, (uint8_t*)da + off, q);
                off += (q + 255) & ~(size_t)255;
            }
            a.sync();
        };
        const double seq_p2p = peer ? time([&] { seq(true); }) : -1;
        const double seq_pin = time([&] { seq(false); });
        std::printf("[hop] S=%2d six-region hand-off: P2P push %.1f us, pinned d2h %.1f us\n", S, seq_p2p, seq_pin);
        std::printf("[hop] S=%2d (%6.1f KiB): P2P push %7.1f us | P2P pull %7.1f us | pinned d2h+h2d %7.1f us (d2h %.1f, h2d %.1f) "
                    "| pageable d2h+h2d %7.1f us\n", S, n / 1024.0, push, pull, pin, pin_d2h, pin_h2d, pag);
    }
    a.free_host(hp);
    a.free_device(da, maxb);
    a.free_device(da2, maxb);
    b.free_device(db, maxb);
    b.free_device(db2, maxb);
}

static void bench_real(const std::string& kdir, int dev, int dev2, const fs::path& dir, int n_layers, int ctx, int iters, int slots) {
    build_real_shape_dir(dir, n_layers);
    bench_hop_primitives(dev, dev2);
    struct Res { std::vector<std::vector<float>> lg; std::vector<int> toks; };
    std::vector<Res> res;
    auto stats = [](std::vector<double> v, double& med, double& mn, double& mean) {
        std::sort(v.begin(), v.end());
        med = v[v.size() / 2];
        mn = v.front();
        mean = 0;
        for (double x : v) mean += x;
        mean /= (double)v.size();
    };
    for (int pp : {1, 2}) {
        DeepseekV41PipelineOptions po;
        po.devices = pp == 1 ? std::vector<int>{dev} : std::vector<int>{dev, dev2};
        po.pp = pp;
        po.model.kernel_dir = kdir;
        po.model.max_seq_len = 8192;
        po.model.expert_vram_slots = slots > 0 ? slots : -1;
        DeepseekV41Pipeline p(dir.string(), po);
        std::printf("[bench] %s\n", p.describe().c_str());
        const int V = p.config().vocab;
        std::vector<int32_t> prompt((size_t)ctx);
        for (int i = 0; i < ctx; ++i) prompt[(size_t)i] = (i * 7 + 3) % V;
        Res r;
        std::vector<float> lg;
        int t = p.prefill(prompt, 0, &lg);
        int pos = ctx;
        for (int s = 0; s < 4; ++s) {   // parity sample
            t = p.forward({t}, pos++, &lg);
            r.lg.push_back(lg);
            r.toks.push_back(t);
        }
        std::vector<int32_t> ver(6);
        for (int j = 0; j < 6; ++j) ver[(size_t)j] = (t + 11 * j) % V;
        p.forward_ex(ver, pos, &lg, DsExecPhase::Verify, DsOutputMode::All);
        p.rollback(pos);
        r.lg.push_back(lg);
        res.push_back(std::move(r));
        using clk = std::chrono::steady_clock;
        std::vector<double> dec, vr;
        for (int s = 0; s < iters + 5; ++s) {
            const auto t0 = clk::now();
            t = p.forward_ex({t}, pos, nullptr, DsExecPhase::Decode, DsOutputMode::Last);
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            ++pos;
            if (s >= 5) dec.push_back(ms);
        }
        for (int s = 0; s < iters + 5; ++s) {
            for (int j = 0; j < 6; ++j) ver[(size_t)j] = (t + 11 * j) % V;
            const auto t0 = clk::now();
            p.forward_ex(ver, pos, nullptr, DsExecPhase::Verify, DsOutputMode::Last);
            p.rollback(pos);
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (s >= 5) vr.push_back(ms);
        }
        double m1, n1, a1, m6, n6, a6;
        stats(dec, m1, n1, a1);
        stats(vr, m6, n6, a6);
        std::printf("[bench] pp=%d L=%d ctx=%d slots=%d | decode S=1: median %.3f ms min %.3f mean %.3f | verify S=6 (+rollback): "
                    "median %.3f ms min %.3f mean %.3f | n=%d\n", pp, n_layers, ctx, slots, m1, n1, a1, m6, n6, a6, iters);
        std::printf("[bench] tiers: %s\n", p.tier_stats().c_str());
    }
    size_t nd = 0, tot = 0;
    for (size_t s = 0; s < res[0].lg.size(); ++s)
        for (size_t i = 0; i < res[0].lg[s].size(); ++i, ++tot) nd += std::memcmp(&res[0].lg[s][i], &res[1].lg[s][i], 4) != 0;
    std::printf("[bench] pp=2 vs pp=1 parity (4 decode + 1 verify S=6 all logits): ndiff=%zu / %zu, toks=%s\n", nd, tot,
                res[0].toks == res[1].toks ? "equal" : "DIFFER");
    CHECK(nd == 0 && res[0].toks == res[1].toks, "bench pp=2 differs from pp=1 (%zu logits)", nd);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0] [work_dir=/tmp/dsv41_exl3_synth] [device2=device_idx]\n"
                             "       %s <kernel_dir> <device_idx> <work_dir> <device2> bench [layers=20] [ctx=4096] [iters=40] [slots=0]\n",
                     argv[0], argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const fs::path work = argc > 3 ? fs::path(argv[3]) : fs::path("/tmp/dsv41_exl3_synth");
    // Stages of a pipeline alternate between device_idx and device2 (two cards: every hand-off crosses PCIe).
    const int dev2 = argc > 4 ? std::atoi(argv[4]) : dev;
    auto stage_devs = [&](int pp) {
        std::vector<int> d((size_t)pp);
        for (int k = 0; k < pp; ++k) d[(size_t)k] = (k % 2) ? dev2 : dev;
        return d;
    };
    if (argc > 5 && std::string(argv[5]) == "bench") {
        try {
            bench_real(argv[1], dev, dev2, work, argc > 6 ? std::atoi(argv[6]) : 20, argc > 7 ? std::atoi(argv[7]) : 4096,
                       argc > 8 ? std::atoi(argv[8]) : 40, argc > 9 ? std::atoi(argv[9]) : 0);
        } catch (const std::exception& e) {
            std::printf("EXCEPTION: %s\n", e.what());
            ++g_fail;
        }
        std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    }
    try {
        if (argc > 4 && std::string(argv[4]) == "--g12-only") {
            part_g12_dspark(kdir, dev, work);
            fs::remove_all(work.string() + "_dspark");
            std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
            return g_fail == 0 ? 0 : 1;
        }
        build_synthetic_exl3_dir(work);
        {
            L0Runtime rt(dev);
            std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
            part1_exl3_kernel_parity(rt, kdir);
            part1b_topk_sorted(rt, kdir);
        }
        // G2: dry-run validate()
        {
            std::printf("[G2] DeepseekV41Model::validate() dry-run on synthetic EXL3 + standalone Engram\n");
            DeepseekV41Options opt;
            opt.kernel_dir = kdir;
            opt.max_seq_len = 128;
            const std::string rep = DeepseekV41Model::validate(work.string(), opt);
            std::printf("%s", rep.c_str());
            CHECK(rep.find("exl3_mul1") != std::string::npos, "validate report missing exl3_mul1");
        }
        // G3, G4, G5: resident vs 3-tier offloaded vs --pp 2
        std::vector<int32_t> prompt(37);
        for (int i = 0; i < 37; ++i) prompt[(size_t)i] = (i * 7 + 3) % 256;
        struct Run { std::vector<std::vector<float>> logits; std::vector<int> toks; std::string tiers; };
        auto run_case = [&](int pp, int slots, size_t host_bytes) {
            DeepseekV41PipelineOptions po;
            po.devices = stage_devs(pp);
            po.pp = pp;
            po.model.kernel_dir = kdir;
            po.model.max_seq_len = 128;
            po.model.expert_vram_slots = slots;
            if (host_bytes > 0) po.host_budget_bytes = host_bytes;
            DeepseekV41Pipeline p(work.string(), po);
            if (host_bytes == 1) {
                for (int i = 0; i < p.num_stages(); ++i)
                    CHECK(p.stage(i).describe().find("host tier 0 slots") != std::string::npos,
                          "stage %d allocated host experts despite a sub-slot budget", i);
            }
            Run r;
            std::vector<float> lg;
            int t = p.forward(prompt, 0, &lg);
            r.logits.push_back(lg);
            r.toks.push_back(t);
            for (int s = 0; s < 8; ++s) {
                t = p.forward({t}, (int)prompt.size() + s, &lg);
                r.logits.push_back(lg);
                r.toks.push_back(t);
            }
            r.tiers = p.tier_stats();
            return r;
        };

        std::printf("[G3] EXL3 all-resident forward (prefill S=37 + 8 decode steps)\n");
        const Run r_res = run_case(1, -1, 0);
        bool all_finite = true;
        double mn = 1e30, mx = -1e30;
        for (const auto& step_lg : r_res.logits)
            for (float v : step_lg) {
                all_finite &= std::isfinite(v);
                mn = std::min(mn, (double)v);
                mx = std::max(mx, (double)v);
            }
        std::printf("  greedy tokens:");
        for (int t : r_res.toks) std::printf(" %d", t);
        std::printf("\n  logits range=[%.4f, %.4f] finite=%d\n", mn, mx, all_finite ? 1 : 0);
        CHECK(all_finite && (mx - mn) > 1e-3, "G3 logits invalid/degenerate");

        auto check_exact = [&](const Run& r, const char* tag) {
            size_t nd = 0;
            for (size_t s = 0; s < r_res.logits.size(); ++s)
                for (size_t i = 0; i < r_res.logits[s].size(); ++i)
                    nd += (std::memcmp(&r.logits[s][i], &r_res.logits[s][i], 4) != 0);
            std::printf("  %-36s ndiff=%zu / %zu, toks=%s, %s\n", tag, nd,
                        r_res.logits.size() * r_res.logits[0].size(),
                        r.toks == r_res.toks ? "equal" : "DIFFER", r.tiers.c_str());
            CHECK(nd == 0 && r.toks == r_res.toks, "%s differed from resident (%zu logits)", tag, nd);
        };

        std::printf("[G4] EXL3 3-tier offload (4 VRAM slots, 1 MiB host RAM -> O_DIRECT NVMe + repack)\n");
        check_exact(run_case(1, 4, 1ull << 20), "3-tier EXL3 (4 VRAM, 1 MiB RAM)");

        std::printf("[G5] EXL3 --pp 2 pipeline (across compressed KV + indexer hand-off)\n");
        check_exact(run_case(2, -1, 0), "--pp 2 resident");
        check_exact(run_case(2, 4, 1ull << 20), "--pp 2 + 3-tier offload");
        check_exact(run_case(2, 4, 1), "--pp 2 + sub-slot host budget");
        // Verify (S = 4 and S = 16, top-k + candidate-free index hand-off of every row) and rollback across the cut
        {
            auto verify_case = [&](int pp, int slots) {
                DeepseekV41PipelineOptions po;
                po.devices = stage_devs(pp);
                po.pp = pp;
                po.model.kernel_dir = kdir;
                po.model.max_seq_len = 128;
                po.model.expert_vram_slots = slots;
                DeepseekV41Pipeline p(work.string(), po);
                std::vector<std::vector<float>> out;
                std::vector<float> lg;
                const int n = (int)prompt.size();
                int t = p.forward(prompt, 0, &lg);
                for (int S : {4, 16}) {
                    std::vector<int32_t> v((size_t)S);
                    for (int j = 0; j < S; ++j) v[(size_t)j] = (t + 5 * j) % 256;
                    p.forward(v, n, &lg, true);
                    out.push_back(lg);
                    p.rollback(n + 1);
                    p.forward({v[1]}, n + 1, &lg);
                    out.push_back(lg);
                    t = p.forward(prompt, 0, &lg);   // a fresh prefill puts the next case on the same context
                }
                return out;
            };
            const auto ref = verify_case(1, -1);
            for (auto [slots, tag] : {std::pair<int, const char*>{-1, "--pp 2 verify+rollback"}, {4, "--pp 2 verify+rollback, 4 slots"}}) {
                const auto got = verify_case(2, slots);
                size_t nd = 0, tot = 0;
                for (size_t s = 0; s < ref.size(); ++s)
                    for (size_t i = 0; i < ref[s].size(); ++i, ++tot) nd += std::memcmp(&ref[s][i], &got[s][i], 4) != 0;
                std::printf("  %-36s ndiff=%zu / %zu\n", tag, nd, tot);
                CHECK(nd == 0, "%s differed from --pp 1 (%zu logits)", tag, nd);
            }
        }

        // G12: reusing the rotated input of a projection pair with byte-equal suh (shared_experts.w1 -> w3 on layers
        //      0, 2, 3; compressor wkv -> wgate and wq_b -> indexer.wq_b on layer 2) is bit-identical to rotating twice.
        std::printf("[G12] shared-suh input rotation reuse vs XE_DSV41_NO_PREP_REUSE=1\n");
        CHECK(r_res.tiers.find("prep_reuse=0") == std::string::npos, "G12 the resident run skipped no rotation: %s",
              r_res.tiers.c_str());
        setenv("XE_DSV41_NO_PREP_REUSE", "1", 1);
        const Run r_noreuse = run_case(1, -1, 0);
        unsetenv("XE_DSV41_NO_PREP_REUSE");
        CHECK(r_noreuse.tiers.find("prep_reuse=0") != std::string::npos, "G12 XE_DSV41_NO_PREP_REUSE=1 still skipped: %s",
              r_noreuse.tiers.c_str());
        check_exact(r_noreuse, "no prep reuse, resident");

        // G6: Direct GPU dsv41_exl3_repack_expert (whole expert, fused suh/svh copy) vs CPU exl3_pack_supertile across
        //     b3..b12, with column-tile counts that leave a partial work-group (19 and 21 tiles of 16)
        std::printf("[G6] Direct GPU dsv41_exl3_repack_expert vs CPU exl3_pack_supertile (b3..b12 + fused suh/svh)\n");
        {
            L0Runtime rt(dev);
            ze_module_handle_t mod = rt.load_module(kdir, "deepseek_v41_ops");
            ze_kernel_handle_t k_rep = rt.get_kernel(mod, "dsv41_exl3_repack_expert");
            std::mt19937 rrng(1337);
            const int pk[3] = {256, 256, 384}, pn[3] = {256, 304, 336};
            for (int bits2 : {3, 4, 5, 6, 7, 8, 10, 12}) {
                Dsv41Repack3 rp{};
                std::vector<std::vector<uint16_t>> raw(3), suh(3), svh(3);
                std::vector<std::vector<uint32_t>> cpu_pack(3);
                size_t cur = 0;
                for (int pj = 0; pj < 3; ++pj) {
                    rp.k[pj] = pk[pj]; rp.n[pj] = pn[pj]; rp.bits2[pj] = bits2;
                    const int tk = pk[pj] / 16, tn = pn[pj] / 16, nw16 = 8 * bits2;
                    raw[(size_t)pj].resize((size_t)tk * tn * nw16);
                    suh[(size_t)pj].resize((size_t)pk[pj]);
                    svh[(size_t)pj].resize((size_t)pn[pj]);
                    for (auto& v : raw[(size_t)pj]) v = (uint16_t)(rrng() & 0xFFFFu);
                    for (auto& v : suh[(size_t)pj]) v = (uint16_t)(rrng() & 0xFFFFu);
                    for (auto& v : svh[(size_t)pj]) v = (uint16_t)(rrng() & 0xFFFFu);
                    exl3_pack_supertile(raw[(size_t)pj].data(), pk[pj], pn[pj], bits2, cpu_pack[(size_t)pj], 1);
                    const size_t sz[3] = {raw[(size_t)pj].size() * 2, suh[(size_t)pj].size() * 2, svh[(size_t)pj].size() * 2};
                    for (int q = 0; q < 3; ++q) { rp.raw_off[(size_t)(pj * 3 + q)] = cur + 2; cur = (cur + sz[q] + 2 + 255) / 256 * 256; }
                }
                // raw base is only 2-byte aligned inside the staged expert (safetensors offsets), the slot parts 256-byte aligned
                std::vector<uint8_t> h_raw(cur, 0);
                size_t dcur = 0;
                for (int pj = 0; pj < 3; ++pj) {
                    std::memcpy(h_raw.data() + rp.raw_off[(size_t)pj * 3], raw[(size_t)pj].data(), raw[(size_t)pj].size() * 2);
                    std::memcpy(h_raw.data() + rp.raw_off[(size_t)pj * 3 + 1], suh[(size_t)pj].data(), suh[(size_t)pj].size() * 2);
                    std::memcpy(h_raw.data() + rp.raw_off[(size_t)pj * 3 + 2], svh[(size_t)pj].data(), svh[(size_t)pj].size() * 2);
                    const size_t sz[3] = {cpu_pack[(size_t)pj].size() * 4, suh[(size_t)pj].size() * 2, svh[(size_t)pj].size() * 2};
                    for (int q = 0; q < 3; ++q) { rp.dst_off[(size_t)(pj * 3 + q)] = dcur; dcur = (dcur + sz[q] + 255) / 256 * 256; }
                }
                void* d_raw = rt.alloc_device(cur, 256);
                void* d_out = rt.alloc_device(dcur, 256);
                rt.h2d(d_raw, h_raw.data(), cur);
                rt.launch(k_rep, dsv41_repack_groups(rp), 1u, 1u, 256u, 1u, 1u, d_raw, d_out, rp);
                std::vector<uint8_t> h_out(dcur, 0);
                rt.d2h(h_out.data(), d_out, dcur);
                rt.sync();
                rt.free_device(d_raw, cur);
                rt.free_device(d_out, dcur);
                for (int pj = 0; pj < 3; ++pj) {
                    const bool ok_pack = std::memcmp(h_out.data() + rp.dst_off[(size_t)pj * 3], cpu_pack[(size_t)pj].data(), cpu_pack[(size_t)pj].size() * 4) == 0;
                    const bool ok_meta = std::memcmp(h_out.data() + rp.dst_off[(size_t)pj * 3 + 1], suh[(size_t)pj].data(), suh[(size_t)pj].size() * 2) == 0 &&
                                         std::memcmp(h_out.data() + rp.dst_off[(size_t)pj * 3 + 2], svh[(size_t)pj].data(), svh[(size_t)pj].size() * 2) == 0;
                    CHECK(ok_pack && ok_meta, "G6 dsv41_exl3_repack_expert bits2=%d w%d mismatch (pack=%d meta=%d)",
                          bits2, pj, ok_pack ? 1 : 0, ok_meta ? 1 : 0);
                }
            }
        }

        // G7: Verify + rollback parity against serial greedy (ndiff == 0)
        std::printf("[G7] Multi-token verify + rollback parity vs serial greedy\n");
        {
            DeepseekV41PipelineOptions po;
            po.devices = {dev};
            po.pp = 1;
            po.model.kernel_dir = kdir;
            po.model.max_seq_len = 128;
            po.model.expert_vram_slots = 4;
            po.host_budget_bytes = 1ull << 20;
            DeepseekV41Pipeline p(work.string(), po);
            std::vector<float> lg_pref;
            int t0 = p.forward(prompt, 0, &lg_pref);
            CHECK(t0 == r_res.toks[0], "G7 prefill token mismatch");
            // Speculatively verify [t0, wrong1, wrong2, wrong3] -> accept only t0 (keep_pos = 38), rollback!
            std::vector<float> lg_ver;
            (void)p.forward({t0, (t0 + 1) % 256, (t0 + 2) % 256, (t0 + 3) % 256}, (int)prompt.size(), &lg_ver, true);
            p.rollback((int)prompt.size() + 1);
            // Next serial decode at pos = 38 must match r_res.logits[2] bit-for-bit!
            std::vector<float> lg_next;
            int t1 = r_res.toks[1];
            int t2 = p.forward({t1}, (int)prompt.size() + 1, &lg_next);
            size_t nd = 0;
            for (size_t i = 0; i < lg_next.size(); ++i) {
                nd += (std::memcmp(&lg_next[i], &r_res.logits[2][i], 4) != 0);
            }
            std::printf("  rollback post-decode: tok=%d (ref %d), ndiff=%zu / %zu\n", t2, r_res.toks[2], nd, lg_next.size());
            CHECK(nd == 0 && t2 == r_res.toks[2], "G7 verify+rollback diverged from serial greedy (%zu logits)", nd);
        }

        // G10: prefill scratch on loan from the expert slab
        std::printf("[G10] Prefill scratch lent by expert-slab slots (bit-exact, slots returned, estimate bound)\n");
        {
            auto run_prefill = [&](int loan_slots, int chunk, int pp = 1) {
                DeepseekV41PipelineOptions po;
                po.devices = stage_devs(pp);
                po.pp = pp;
                po.model.kernel_dir = kdir;
                po.model.max_seq_len = 128;
                po.model.expert_vram_slots = 12;   // 2.5 bpw pool (16 experts) offloads: 12 - 8 per layer = 4 lendable
                po.host_budget_bytes = 64ull << 20;
                po.model.prefill_loan_slots = loan_slots;
                DeepseekV41Pipeline p(work.string(), po);
                Run r;
                std::vector<float> lg;
                for (int rep = 0; rep < 2; ++rep) {   // the second prefill lends slots that hold experts
                    r.logits.clear();
                    r.toks.clear();
                    int t = p.prefill(prompt, chunk, &lg);
                    const int n = (int)prompt.size(), cs = chunk > 0 ? chunk : n;
                    const uint64_t held = p.stage(0).scratch_bytes(), est = p.stage(0).prefill_scratch_bytes(cs, cs < n, n);
                    CHECK(p.stage(0).lent_slots() == 0, "G10 loan of %d slots not returned", loan_slots);
                    if (loan_slots == 0) CHECK(held <= est, "G10 scratch %llu B above estimate %llu B (chunk %d)",
                                               (unsigned long long)held, (unsigned long long)est, chunk);
                    r.logits.push_back(lg);
                    r.toks.push_back(t);
                    for (int s = 0; s < 8; ++s) {
                        t = p.forward({t}, n + s, &lg);
                        r.logits.push_back(lg);
                        r.toks.push_back(t);
                    }
                    const uint64_t peak = p.stage(0).loan_peak_bytes();
                    const uint64_t loan_est = p.stage(0).loan_estimate_bytes();
                    if (loan_slots > 0 || cs < n) CHECK(peak <= loan_est, "G10 loan scratch peak %llu B above estimate %llu B (chunk %d)",
                                                       (unsigned long long)peak, (unsigned long long)loan_est, chunk);
                }
                r.tiers = p.tier_stats();
                return r;
            };
            auto same = [](const Run& a, const Run& b, const char* tag) {
                size_t nd = 0;
                for (size_t s = 0; s < a.logits.size(); ++s)
                    for (size_t i = 0; i < a.logits[s].size(); ++i)
                        nd += (std::memcmp(&a.logits[s][i], &b.logits[s][i], 4) != 0);
                std::printf("  %-36s ndiff=%zu, toks=%s, %s\n", tag, nd, a.toks == b.toks ? "equal" : "DIFFER", b.tiers.c_str());
                CHECK(nd == 0 && a.toks == b.toks, "%s differed (%zu logits)", tag, nd);
            };
            const Run one_ref = run_prefill(0, 0);
            same(r_res, one_ref, "prefill() vs forward(), no loan");
            const Run one_loan = run_prefill(4, 0);
            same(one_ref, one_loan, "one chunk, 4 slots lent");
            CHECK(one_loan.tiers.find("prefill_loans=2 (max 4 slots") != std::string::npos, "G10 loan not taken: %s",
                  one_loan.tiers.c_str());
            const Run ch_ref = run_prefill(0, 16);
            const Run ch_loan = run_prefill(4, 16);
            same(ch_ref, ch_loan, "three chunks, 4 slots lent");
            same(ch_ref, run_prefill(0, 16, 2), "overlapped PP2, 16 + 16 + 5");
            same(run_prefill(0, 20), run_prefill(0, 20, 2), "overlapped PP2, 20 + 17");
            same(run_prefill(0, 20), run_prefill(0, 20, 3), "PP3, fewer chunks than stages");
            same(run_prefill(0, 8), run_prefill(0, 8, 4), "PP4, handoff ring reuse and short tail");

            // After setup a stage grows only by its scratch. With --pp 3 the last stage starts at layer 3 and
            // imports the compressed KV and index keys of kv-source layer 2 (--pp 2 cuts at layer 2 and imports
            // nothing). At this max_seq those copies are ~160 MiB, far above a 37-token scratch: they must be
            // allocated before the expert pool is sized, not at the first prefill.
            DeepseekV41PipelineOptions po;
            po.devices = stage_devs(3);
            po.pp = 3;
            po.model.kernel_dir = kdir;
            po.model.max_seq_len = 1 << 18;
            DeepseekV41Pipeline p(work.string(), po);
            CHECK(p.stage(p.num_stages() - 1).layer_begin() == 3, "G10 last stage starts at layer %d, not after kv source 2",
                  p.stage(p.num_stages() - 1).layer_begin());
            const int n = (int)prompt.size();
            std::vector<float> lg;
            int t = p.prefill(prompt, 0, &lg);
            for (int s = 0; s < 4; ++s) t = p.forward({t}, n + s, &lg);
            for (int k = 0; k < p.num_stages(); ++k) {
                const uint64_t grow = p.stage(k).vram_growth_peak_bytes(), est = p.stage(k).prefill_scratch_bytes(n, false, n);
                std::printf("  --pp 3 stage %d (layers %d-%d): %.1f MiB allocated after setup (scratch bound %.1f MiB)\n", k,
                            p.stage(k).layer_begin(), p.stage(k).layer_end() - 1, grow / 1048576.0, est / 1048576.0);
                CHECK(grow <= est, "G10 stage %d grew %llu B after setup, above its scratch bound %llu B", k,
                      (unsigned long long)grow, (unsigned long long)est);
            }
        }

        // G8: Direct GPU XMX parity: dsv41_bf16_linear_xmx and dsv41_indexer_score_xmx vs their scalar kernels,
        // dsv41_sparse_attn vs a CPU model
        std::printf("[G8] Direct GPU XMX parity (bf16_linear, indexer_score vs scalar; sparse_attn vs CPU)\n");
        {
            L0Runtime rt(dev);
            ze_module_handle_t mod = rt.load_module(kdir, "deepseek_v41_ops");
            std::mt19937 xrng(4242);
            std::normal_distribution<float> nd(0.0f, 0.35f);
            auto cos_f32 = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs) {
                double dot = 0, na = 0, nb = 0;
                max_abs = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double va = a[i], vb = b[i];
                    dot += va * vb; na += va * va; nb += vb * vb;
                    max_abs = std::max(max_abs, std::fabs(va - vb));
                }
                return dot / (std::sqrt(na * nb) + 1e-30);
            };
            // G8a: dsv41_bf16_linear_xmx vs dsv41_bf16_linear_r4 (BF16 and F32 output, non-multiple M=37)
            {
                const int M = 37, N = 80, K = 128;
                std::vector<uint16_t> hx((size_t)M * K), hw((size_t)N * K);
                for (auto& v : hx) v = f32_to_bf16(nd(xrng));
                for (auto& v : hw) v = f32_to_bf16(nd(xrng));
                void* dx = rt.alloc_device(hx.size() * 2, 64);
                void* dw = rt.alloc_device(hw.size() * 2, 64);
                void* dy_ref = rt.alloc_device((size_t)M * N * 4, 64);
                void* dy_xmx = rt.alloc_device((size_t)M * N * 4, 64);
                rt.h2d(dx, hx.data(), hx.size() * 2);
                rt.h2d(dw, hw.data(), hw.size() * 2);
                auto k_ref = rt.get_kernel(mod, "dsv41_bf16_linear_r4");
                auto k_xmx = rt.get_kernel(mod, "dsv41_bf16_linear_xmx");
                for (int out_f32 : {0, 1}) {
                    rt.launch(k_ref, (uint32_t)((N + 15) / 16), (uint32_t)((M + 7) / 8), 1u, 64u, 1u, 1u, dx, dw, dy_ref, M, N, K, K, out_f32);
                    rt.launch(k_xmx, (uint32_t)((N + 31) / 32), (uint32_t)((M + 31) / 32), 1u, 128u, 1u, 1u, dx, dw, dy_xmx, M, N, K, K, out_f32);
                    std::vector<float> f_ref((size_t)M * N), f_xmx((size_t)M * N);
                    if (out_f32) {
                        rt.d2h(f_ref.data(), dy_ref, f_ref.size() * 4);
                        rt.d2h(f_xmx.data(), dy_xmx, f_xmx.size() * 4);
                        rt.sync();
                    } else {
                        std::vector<uint16_t> b_ref((size_t)M * N), b_xmx((size_t)M * N);
                        rt.d2h(b_ref.data(), dy_ref, b_ref.size() * 2);
                        rt.d2h(b_xmx.data(), dy_xmx, b_xmx.size() * 2);
                        rt.sync();
                        for (size_t i = 0; i < b_ref.size(); ++i) { f_ref[i] = bf16_to_f32(b_ref[i]); f_xmx[i] = bf16_to_f32(b_xmx[i]); }
                    }
                    double max_abs = 0;
                    const double c = cos_f32(f_ref, f_xmx, max_abs);
                    std::printf("  bf16_linear_xmx (out_f32=%d): cos=%.7f max_abs=%.6f\n", out_f32, c, max_abs);
                    CHECK(c > 0.99999 && max_abs < 0.05, "G8a bf16_linear_xmx out_f32=%d cos=%.7f max_abs=%.6f", out_f32, c, max_abs);
                }
                rt.free_device(dx, hx.size() * 2); rt.free_device(dw, hw.size() * 2);
                rt.free_device(dy_ref, (size_t)M * N * 4); rt.free_device(dy_xmx, (size_t)M * N * 4);
            }
            // Compare all three mHC outputs, including the final partial four-row group.
            {
                const int rows = 1027, D = 4 * 5120;
                std::vector<uint16_t> x((size_t)rows * D);
                std::vector<float> fn(24 * D), scale(3), base(24);
                for (auto& v : x) v = f32_to_bf16(nd(xrng));
                for (auto* a : {&fn, &scale, &base}) for (auto& v : *a) v = nd(xrng);
                auto upload = [&](const auto& a) {
                    size_t bytes = a.size() * sizeof(a[0]);
                    auto p = rt.alloc_device(bytes, 64);
                    rt.h2d(p, a.data(), bytes);
                    return p;
                };
                auto dx = upload(x), df = upload(fn), ds = upload(scale), db = upload(base);
                auto eval = [&](bool tiled) {
                    std::vector<float> out(rows * 24);
                    auto pre = static_cast<float*>(rt.alloc_device(out.size() * 4, 64));
                    auto post = pre + rows * 4, comb = post + rows * 4;
                    if (tiled)
                        rt.launch(rt.get_kernel(mod, "dsv41_hc_mix_sinkhorn_x4"), (rows + 3) / 4, 1, 1, 256, 1, 1,
                                  dx, df, ds, db, pre, post, comb, D, 1e-6f, 1e-6f, 20, rows);
                    else
                        rt.launch(rt.get_kernel(mod, "dsv41_hc_mix_sinkhorn"), rows, 1, 1, 256, 1, 1,
                                  dx, df, ds, db, pre, post, comb, D, 1e-6f, 1e-6f, 20);
                    rt.d2h(out.data(), pre, out.size() * 4);
                    rt.sync();
                    rt.free_device(pre, out.size() * 4);
                    return out;
                };
                const auto ref = eval(false), got = eval(true);
                CHECK(std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0, "mHC four-row outputs differ");
                rt.free_device(dx, x.size() * 2);
                rt.free_device(df, fn.size() * 4);
                rt.free_device(ds, scale.size() * 4);
                rt.free_device(db, base.size() * 4);
            }
            // G8b: fully masked tiles, a causal boundary crossing 64, and a visible partial tile.
            for (int causal : {5, 121, 0}) {
                const int S = 19, Tc = 137, IH = 32, ID = 128, ratio = 2;
                const float wscale = 0.015625f;
                std::vector<uint16_t> hq((size_t)S * IH * ID), hk((size_t)Tc * ID), hw((size_t)S * IH);
                for (auto& v : hq) v = f32_to_bf16(nd(xrng));
                for (auto& v : hk) v = f32_to_bf16(nd(xrng));
                for (auto& v : hw) v = f32_to_bf16(nd(xrng));
                void* dq = rt.alloc_device(hq.size() * 2, 64);
                void* dk = rt.alloc_device(hk.size() * 2, 64);
                void* dw = rt.alloc_device(hw.size() * 2, 64);
                void* ds_ref = rt.alloc_device((size_t)S * Tc * 4, 64);
                void* ds_xmx = rt.alloc_device((size_t)S * Tc * 4, 64);
                rt.h2d(dq, hq.data(), hq.size() * 2);
                rt.h2d(dk, hk.data(), hk.size() * 2);
                rt.h2d(dw, hw.data(), hw.size() * 2);
                rt.launch(rt.get_kernel(mod, "dsv41_indexer_score"), (uint32_t)((Tc + 15) / 16), (uint32_t)S, 1u, 32u, 1u, 1u,
                          dq, dk, dw, ds_ref, Tc, Tc, causal, ratio, Tc, wscale);
                const size_t qt_elems = (size_t)((S + 7) / 8) * 8 * IH * ID;
                void* dqt = rt.alloc_device(qt_elems * 2, 64);
                rt.launch(rt.get_kernel(mod, "dsv41_ix_q_tiles"), (uint32_t)((qt_elems + 255) / 256), 1u, 1u, 256u, 1u, 1u, dq, dqt, S);
                rt.launch(rt.get_kernel(mod, "dsv41_indexer_score_xmx"), (uint32_t)((Tc + 15) / 16), (uint32_t)((S + 7) / 8), 1u,
                          16u, 1u, 1u, dqt, dk, dw, ds_xmx, Tc, Tc, causal, ratio, Tc, wscale, S);
                std::vector<float> s_ref((size_t)S * Tc), s_xmx((size_t)S * Tc);
                rt.d2h(s_ref.data(), ds_ref, s_ref.size() * 4);
                rt.d2h(s_xmx.data(), ds_xmx, s_xmx.size() * 4);
                rt.sync();
                bool mask_ok = true;
                std::vector<float> v_ref, v_xmx;
                for (size_t i = 0; i < s_ref.size(); ++i) {
                    const bool ir = std::isinf(s_ref[i]) && s_ref[i] < 0;
                    const bool ix = std::isinf(s_xmx[i]) && s_xmx[i] < 0;
                    if (ir != ix) mask_ok = false;
                    else if (!ir) { v_ref.push_back(s_ref[i]); v_xmx.push_back(s_xmx[i]); }
                }
                double max_abs = 0;
                const double c = cos_f32(v_ref, v_xmx, max_abs);
                std::printf("  indexer_score_xmx: mask_ok=%d cos=%.7f max_abs=%.6f\n", mask_ok ? 1 : 0, c, max_abs);
                CHECK(mask_ok && c > 0.99999 && max_abs < 0.05, "G8b indexer_score_xmx mismatch (mask=%d cos=%.7f max_abs=%.6f)",
                      mask_ok ? 1 : 0, c, max_abs);
                rt.free_device(dq, hq.size() * 2); rt.free_device(dk, hk.size() * 2); rt.free_device(dw, hw.size() * 2);
                rt.free_device(dqt, qt_elems * 2);
                rt.free_device(ds_ref, s_ref.size() * 4); rt.free_device(ds_xmx, s_xmx.size() * 4);
            }
            // G8c: dsv41_sparse_attn vs a float64 CPU model of the attention contract (64-wide online-softmax blocks,
            // running max seeded at -1e30, bf16 probabilities before P.V, sink), then row invariance: every row of the
            // batched launch equals the same row launched alone, bit for bit (decode S=1 vs verify S=6 relies on it).
            // Cases: 64 heads and 4 heads (masked tail), several 128-key tiles, -1 holes, kv_b rows, an all-empty row.
            for (const int nh : {64, 4}) {
                const int S = 17, AD = 512, n_a = 160, n_b = 300, nw = 128, nc = 200, topk = nw + nc;
                const float scale = 1.0f / std::sqrt((float)AD);
                std::vector<uint16_t> hq((size_t)S * nh * AD), hka((size_t)n_a * AD), hkb((size_t)n_b * AD);
                for (auto& v : hq) v = f32_to_bf16(nd(xrng));
                for (auto& v : hka) v = f32_to_bf16(nd(xrng));
                for (auto& v : hkb) v = f32_to_bf16(nd(xrng));
                std::vector<float> hsink((size_t)nh);
                for (auto& v : hsink) v = nd(xrng);
                std::vector<int32_t> hiw((size_t)S * nw, -1), hic((size_t)S * nc, -1);
                for (int s = 1; s < S; ++s) {
                    for (int j = 0; j < std::min(nw, 5 + 7 * s); ++j) hiw[(size_t)s * nw + j] = (j * 37 + s) % n_a;
                    if (s >= 3) {
                        for (int j = 0; j < std::min(nc, 11 * s); ++j) {
                            if (j % 5 != 4) hic[(size_t)s * nc + j] = n_a + (j * 13 + s) % n_b;
                        }
                    }
                }
                // CPU model, float64 except the bf16 rounding of the probabilities that enter P.V
                std::vector<float> fo_cpu(hq.size());
                for (int s = 0; s < S; ++s) {
                    for (int h = 0; h < nh; ++h) {
                        const uint16_t* qr = &hq[((size_t)s * nh + h) * AD];
                        std::vector<double> acc(AD, 0.0);
                        double smax = -1e30, sum_exp = 0.0;
                        for (int b = 0; b < (topk + 63) / 64; ++b) {
                            double sc[64];
                            const uint16_t* kr[64];
                            double bmax = -INFINITY;
                            for (int j = 0; j < 64; ++j) {
                                const int pos = b * 64 + j;
                                const int id = pos < nw ? hiw[(size_t)s * nw + pos] : (pos < topk ? hic[(size_t)s * nc + pos - nw] : -1);
                                kr[j] = id < 0 ? nullptr : (id < n_a ? &hka[(size_t)id * AD] : &hkb[(size_t)(id - n_a) * AD]);
                                sc[j] = -INFINITY;
                                if (kr[j] == nullptr) continue;
                                double dot = 0;
                                for (int d = 0; d < AD; ++d) dot += (double)bf16_to_f32(qr[d]) * bf16_to_f32(kr[j][d]);
                                sc[j] = dot * scale;
                                bmax = std::max(bmax, sc[j]);
                            }
                            const double prev = smax;
                            smax = std::max(prev, bmax);
                            const double resc = std::exp(prev - smax);
                            double psum = 0;
                            for (int d = 0; d < AD; ++d) acc[d] *= resc;
                            for (int j = 0; j < 64; ++j) {
                                const double p = std::exp(sc[j] - smax);
                                psum += p;
                                if (kr[j] == nullptr) continue;
                                const double pb = bf16_to_f32(f32_to_bf16((float)p));
                                for (int d = 0; d < AD; ++d) acc[d] += pb * bf16_to_f32(kr[j][d]);
                            }
                            sum_exp = sum_exp * resc + psum;
                        }
                        sum_exp += std::exp((double)hsink[(size_t)h] - smax);
                        for (int d = 0; d < AD; ++d) fo_cpu[((size_t)s * nh + h) * AD + d] = (float)(acc[d] / sum_exp);
                    }
                }
                void* dq = rt.alloc_device(hq.size() * 2, 64);
                void* dka = rt.alloc_device(hka.size() * 2, 64);
                void* dkb = rt.alloc_device(hkb.size() * 2, 64);
                void* dsink = rt.alloc_device(hsink.size() * 4, 64);
                void* diw = rt.alloc_device(hiw.size() * 4, 64);
                void* dic = rt.alloc_device(hic.size() * 4, 64);
                void* do_all = rt.alloc_device(hq.size() * 2, 64);
                void* do_one = rt.alloc_device(hq.size() * 2, 64);
                rt.h2d(dq, hq.data(), hq.size() * 2);
                rt.h2d(dka, hka.data(), hka.size() * 2);
                rt.h2d(dkb, hkb.data(), hkb.size() * 2);
                rt.h2d(dsink, hsink.data(), hsink.size() * 4);
                rt.h2d(diw, hiw.data(), hiw.size() * 4);
                rt.h2d(dic, hic.data(), hic.size() * 4);
                ze_kernel_handle_t k_sa = rt.get_kernel(mod, "dsv41_sparse_attn");
                const uint32_t gx = (uint32_t)((nh + 31) / 32);
                rt.launch(k_sa, gx, (uint32_t)S, 1u, 256u, 1u, 1u, dq, dka, dkb, dsink, diw, dic, do_all, nh, n_a, nw, nc, scale);
                for (int s = 0; s < S; ++s) {
                    const size_t qo = (size_t)s * nh * AD * 2;
                    rt.launch(k_sa, gx, 1u, 1u, 256u, 1u, 1u, (uint8_t*)dq + qo, dka, dkb, dsink, (uint8_t*)diw + (size_t)s * nw * 4,
                              (uint8_t*)dic + (size_t)s * nc * 4, (uint8_t*)do_one + qo, nh, n_a, nw, nc, scale);
                }
                std::vector<uint16_t> bo_all(hq.size()), bo_one(hq.size());
                rt.d2h(bo_all.data(), do_all, bo_all.size() * 2);
                rt.d2h(bo_one.data(), do_one, bo_one.size() * 2);
                rt.sync();
                std::vector<float> fo_gpu(hq.size());
                for (size_t i = 0; i < hq.size(); ++i) fo_gpu[i] = bf16_to_f32(bo_all[i]);
                double max_abs = 0;
                const double c = cos_f32(fo_cpu, fo_gpu, max_abs);
                const bool row_same = bo_all == bo_one;
                std::printf("  sparse_attn nh=%d vs CPU: cos=%.7f max_abs=%.6f, batched vs single-row launches %s\n", nh, c, max_abs,
                            row_same ? "bit-identical" : "DIFFER");
                CHECK(c > 0.99999 && max_abs < 0.05, "G8c sparse_attn nh=%d vs CPU mismatch (cos=%.7f max_abs=%.6f)", nh, c, max_abs);
                CHECK(row_same, "G8c sparse_attn nh=%d is not row-invariant", nh);
                rt.free_device(dq, hq.size() * 2); rt.free_device(dka, hka.size() * 2); rt.free_device(dkb, hkb.size() * 2);
                rt.free_device(dsink, hsink.size() * 4); rt.free_device(diw, hiw.size() * 4); rt.free_device(dic, hic.size() * 4);
                rt.free_device(do_all, hq.size() * 2); rt.free_device(do_one, hq.size() * 2);
            }
            // G8d: grouped wo_a (dsv41_exl3_group_linear: one routed-MoE EXL3 launch for all groups) vs one dense-kernel
            // launch per group with slice copies; rows 1, 6, 9 and 16 (grouped decode kernel), 37 and 300 (prefill kernel, up
            // to 3 tiles per group), then row invariance of the decode path: each row of the 6-row call equals that row called alone.
            {
                ze_module_handle_t mx = rt.load_module(kdir, "qwen4_exl3");
                ze_module_handle_t mx128 = rt.load_module(kdir, "qwen4_exl3_decode128");
                const Dsv41Exl3GroupKernels gk = dsv41_exl3_group_kernels(rt, mod, mx, mx128);
                auto k_in = rt.get_kernel(mx128, "exl3_input_had128_bf16");
                auto k_dec = rt.get_kernel(mx128, "exl3_mul1_dense_dec_b12");
                auto k_pre = rt.get_kernel(mx, "exl3_mul1_dense_pre_f16_b12");
                auto k_copy = rt.get_kernel(mod, "dsv41_slice_copy_bf16");
                const int G = 4, N = 256, Kg = 512, bits2 = 12, max_rows = 300;
                const size_t words = exl3_supertile_words(Kg, N, bits2);
                std::vector<uint32_t> hw(words * G);
                std::vector<uint16_t> hsuh((size_t)G * Kg), hsvh((size_t)G * N);
                for (int g = 0; g < G; ++g) {
                    std::vector<uint16_t> raw((size_t)(Kg / 16) * (N / 16) * 8 * bits2);
                    for (auto& w : raw) w = (uint16_t)(xrng() & 0xFFFFu);
                    exl3_pack_supertile_into(raw.data(), Kg, N, bits2, hw.data() + (size_t)g * words, 1);
                }
                for (auto& v : hsuh) v = f32_to_f16((xrng() & 1u) ? 1.0f : -1.0f);
                for (auto& v : hsvh) v = f32_to_f16(((xrng() & 1u) ? 1.0f : -1.0f) * 0.05f);
                std::vector<uint16_t> hx((size_t)max_rows * G * Kg);
                for (auto& v : hx) v = f32_to_bf16(nd(xrng));
                const size_t out_n = (size_t)max_rows * G * N;
                std::vector<std::pair<void*, size_t>> allocs;
                auto dalloc = [&](size_t bytes, size_t align) { void* p = rt.alloc_device(bytes, align); allocs.push_back({p, bytes}); return p; };
                void* dw = dalloc(hw.size() * 4, 256);
                void* dsuh = dalloc(hsuh.size() * 2, 64);
                void* dsvh = dalloc(hsvh.size() * 2, 64);
                void* dx = dalloc(hx.size() * 2, 64);
                void* d_ref = dalloc(out_n * 2, 64);
                void* d_grp = dalloc(out_n * 2, 64);
                void* d_one = dalloc(out_n * 2, 64);
                void* d_sin = dalloc((size_t)max_rows * Kg * 2, 64);
                void* d_sa = dalloc((size_t)max_rows * Kg * 2, 64);
                void* d_sout = dalloc((size_t)max_rows * N * 2, 64);
                Dsv41Exl3GroupScratch gs;
                gs.ids = dalloc((size_t)max_rows * G * 4, 64);
                gs.perm = dalloc((size_t)max_rows * G * 4, 64);
                gs.tiles = dalloc((size_t)G * 3 * 3 * 4, 64);
                gs.n_tiles = dalloc(64, 64);
                gs.a = dalloc((size_t)max_rows * G * Kg * 2, 64);
                const std::vector<int32_t> grp_tab = dsv41_exl3_group_grp_table(G);
                void* d_grp_tab = dalloc(grp_tab.size() * 4, 64);
                rt.h2d(d_grp_tab, grp_tab.data(), grp_tab.size() * 4);
                gs.grp = d_grp_tab;
                rt.h2d(dw, hw.data(), hw.size() * 4);
                rt.h2d(dsuh, hsuh.data(), hsuh.size() * 2);
                rt.h2d(dsvh, hsvh.data(), hsvh.size() * 2);
                rt.h2d(dx, hx.data(), hx.size() * 2);
                rt.sync();
                const int slot = exl3_bits2_index(bits2);
                for (const int rows : {1, 6, 9, 16, 37, 300}) {
                    for (int g = 0; g < G; ++g) {
                        rt.launch(k_copy, (uint32_t)((Kg + 255) / 256), (uint32_t)rows, 1u, 256u, 1u, 1u, dx, d_sin, rows, G * Kg, g * Kg, Kg, 0, Kg);
                        rt.launch(k_in, (uint32_t)(Kg / 128), (uint32_t)rows, 1u, 16u, 1u, 1u, d_sin, (uint8_t*)dsuh + (size_t)g * Kg * 2, d_sa, rows, Kg);
                        void* wg = (uint8_t*)dw + (size_t)g * words * 4;
                        void* sg = (uint8_t*)dsvh + (size_t)g * N * 2;
                        if (rows <= 16) rt.launch(k_dec, (uint32_t)(N / 128), 1u, 1u, 512u, 1u, 1u, d_sa, wg, sg, d_sout, rows, N, Kg, 1);
                        else rt.launch(k_pre, (uint32_t)(N / 128), (uint32_t)((rows + 127) / 128), 1u, 128u, 1u, 1u, d_sa, wg, sg, d_sout, rows, N, Kg, 1);
                        rt.launch(k_copy, (uint32_t)((N + 255) / 256), (uint32_t)rows, 1u, 256u, 1u, 1u, d_sout, d_ref, rows, N, 0, G * N, g * N, N);
                    }
                    dsv41_exl3_group_linear(rt, gk, gs, slot, dx, dw, dsuh, dsvh, d_grp, rows, G, N, Kg);
                    const size_t n = (size_t)rows * G * N;
                    std::vector<uint16_t> b_ref(n), b_grp(n);
                    rt.d2h(b_ref.data(), d_ref, n * 2);
                    rt.d2h(b_grp.data(), d_grp, n * 2);
                    rt.sync();
                    std::vector<float> f_ref(n), f_grp(n);
                    for (size_t i = 0; i < n; ++i) { f_ref[i] = bf16_to_f32(b_ref[i]); f_grp[i] = bf16_to_f32(b_grp[i]); }
                    double max_abs = 0;
                    const double c = cos_f32(f_ref, f_grp, max_abs);
                    std::printf("  grouped wo_a rows=%d vs per-group launches: cos=%.7f max_abs=%.6f\n", rows, c, max_abs);
                    CHECK(b_ref == b_grp, "G8d grouped wo_a rows=%d mismatch (cos=%.7f max_abs=%.6f)", rows, c, max_abs);
                    if (rows == 6) {
                        for (int r = 0; r < rows; ++r) {
                            dsv41_exl3_group_linear(rt, gk, gs, slot, (uint8_t*)dx + (size_t)r * G * Kg * 2, dw, dsuh, dsvh,
                                                    (uint8_t*)d_one + (size_t)r * G * N * 2, 1, G, N, Kg);
                        }
                        std::vector<uint16_t> b_one(n);
                        rt.d2h(b_one.data(), d_one, n * 2);
                        rt.sync();
                        std::printf("  grouped wo_a 6-row call vs 1-row calls: %s\n", b_one == b_grp ? "bit-identical" : "DIFFER");
                        CHECK(b_one == b_grp, "G8d grouped wo_a decode path is not row-invariant");
                    }
                }
                for (const auto& [p, bytes] : allocs) rt.free_device(p, bytes);
            }
        }

        // G9: grouped routed MoE vs the per-expert path on identical rows (layers 0/1/2 = bits2 3/5/4, E=8, top_k=2)
        std::printf("[G9] Grouped routed MoE vs per-expert path (bits2 3/5/4, S=1,2,3,6,16, resident + 4-slot waves)\n");
        {
            L0Runtime rt(dev);
            auto make = [&](const char* grouped, int slots) {
                setenv("XE_DSV41_GROUPED_MOE", grouped, 1);
                DeepseekV41Options o;
                o.kernel_dir = kdir;
                o.max_seq_len = 128;
                o.expert_vram_slots = slots;
                auto m = std::make_unique<DeepseekV41Model>(rt, work.string(), o);
                unsetenv("XE_DSV41_GROUPED_MOE");
                return m;
            };
            auto per_expert = make("0", -1);
            auto grouped = make("1", -1);
            auto grouped_waves = make("1", 4);
            const int Hs = 256;
            std::mt19937 grng(91);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<uint16_t> rows16((size_t)16 * Hs);
            for (auto& v : rows16) v = f32_to_bf16(nd(grng));
            auto ndiff = [](const std::vector<float>& a, const std::vector<float>& b, double& max_abs) {
                size_t n = 0;
                max_abs = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    n += std::memcmp(&a[i], &b[i], 4) != 0;
                    max_abs = std::max(max_abs, (double)std::fabs(a[i] - b[i]));
                }
                return n;
            };
            for (int l : {0, 1, 2}) {
                for (int S : {1, 2, 3, 6, 16}) {
                    const std::vector<uint16_t> in(rows16.begin(), rows16.begin() + (long)S * Hs);
                    const auto ref = per_expert->debug_moe(l, in);
                    double amax = 0;
                    for (float v : ref) amax = std::max(amax, (double)std::fabs(v));
                    double d0 = 0, d1 = 0;
                    const size_t n0 = ndiff(ref, grouped->debug_moe(l, in), d0);
                    const size_t n1 = ndiff(ref, grouped_waves->debug_moe(l, in), d1);
                    std::printf("  layer %d S=%2d: resident ndiff=%zu (max %.3g), 4-slot ndiff=%zu (max %.3g) / %zu, max|y|=%.4f\n",
                                l, S, n0, d0, n1, d1, ref.size(), amax);
                    CHECK(n0 == 0 && n1 == 0 && amax > 0, "G9 layer %d S=%d grouped differs from per-expert", l, S);
                }
                const auto full = grouped->debug_moe(l, rows16);
                size_t nm = 0;
                for (int r = 0; r < 16; ++r) {
                    const std::vector<uint16_t> one(rows16.begin() + (long)r * Hs, rows16.begin() + (long)(r + 1) * Hs);
                    const auto y1 = grouped->debug_moe(l, one);
                    nm += std::memcmp(y1.data(), full.data() + (size_t)r * Hs, (size_t)Hs * 4) != 0;
                }
                std::printf("  layer %d M-invariance: %zu of 16 rows differ between S=16 and S=1\n", l, nm);
                CHECK(nm == 0, "G9 layer %d grouped MoE is not M-invariant (%zu rows)", l, nm);
            }
        }

        // G11: grouped prefill MoE (S > 16) vs the per-expert path. S from 17 (every expert <= 16 rows: Dec tiles) to
        // 2200 (512-row Strip tiles with I8 / Dec remainders); resident and 4-slot waves (blocks never cross a wave).
        std::printf("[G11] Grouped prefill MoE vs per-expert path (bits2 3/5/4, S=17..2200, resident + 4-slot waves)\n");
        {
            L0Runtime rt(dev);
            auto make = [&](const char* grouped, int slots) {
                setenv("XE_DSV41_GROUPED_PREFILL", grouped, 1);
                DeepseekV41Options o;
                o.kernel_dir = kdir;
                o.max_seq_len = 128;
                o.expert_vram_slots = slots;
                auto m = std::make_unique<DeepseekV41Model>(rt, work.string(), o);
                unsetenv("XE_DSV41_GROUPED_PREFILL");
                return m;
            };
            auto per_expert = make("0", -1);
            auto grouped = make("1", -1);
            auto grouped_waves = make("1", 4);
            const int Hs = 256, kMaxS = 2200;
            std::mt19937 grng(1017);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<uint16_t> rows((size_t)kMaxS * Hs);
            for (auto& v : rows) v = f32_to_bf16(nd(grng));
            auto ndiff = [](const std::vector<float>& a, const std::vector<float>& b) {
                size_t n = 0;
                for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
                return n;
            };
            for (int l : {0, 1, 2}) {
                for (int S : {17, 40, 100, 300, 700, 1100, 2100, 2200}) {
                    const std::vector<uint16_t> in(rows.begin(), rows.begin() + (long)S * Hs);
                    const auto ref = per_expert->debug_moe(l, in);
                    double amax = 0;
                    for (float v : ref) amax = std::max(amax, (double)std::fabs(v));
                    const size_t n0 = ndiff(ref, grouped->debug_moe(l, in));
                    const size_t n1 = ndiff(ref, grouped_waves->debug_moe(l, in));
                    std::printf("  layer %d S=%4d: resident ndiff=%zu, 4-slot ndiff=%zu / %zu, max|y|=%.4f\n", l, S, n0, n1, ref.size(), amax);
                    CHECK(n0 == 0 && n1 == 0 && amax > 0, "G11 layer %d S=%d grouped prefill differs from per-expert", l, S);
                }
            }
            const auto& gr = grouped->grouped_prefill_rows();
            std::printf("  grouped rows per family: Dec %llu, I8 %llu, Strip %llu\n", (unsigned long long)gr[0],
                        (unsigned long long)gr[1], (unsigned long long)gr[2]);
            CHECK(gr[0] > 0 && gr[1] > 0 && gr[2] > 0, "G11 did not exercise every kernel family");
            CHECK(per_expert->grouped_prefill_rows()[1] == 0, "G11 XE_DSV41_GROUPED_PREFILL=0 still ran the grouped path");
        }
        // G13: Tight VRAM cap: computed elastic reserve + tight slot packing, offload parity, and fail-closed caps.
        std::printf("[G13] Tight VRAM cap: elastic reserve, tight slot packing, offload parity and fail-closed caps\n");
        {
            const uint64_t old_res = vram_reserve_bytes();
            const bool old_conf = vram_reserve_configured();
            const std::string old_cap = std::getenv("XE_VRAM_CAP_GIB") ? std::getenv("XE_VRAM_CAP_GIB") : "";
            struct Restore {
                uint64_t res; bool conf; std::string cap;
                ~Restore() {
                    set_vram_reserve_bytes(res, conf);
                    if (cap.empty()) unsetenv("XE_VRAM_CAP_GIB");
                    else setenv("XE_VRAM_CAP_GIB", cap.c_str(), 1);
                }
            } restore{old_res, old_conf, old_cap};
            const uint64_t test_margin = 32ull << 20;
            set_vram_reserve_bytes(test_margin, true);
            auto set_cap = [&](uint64_t bytes) {
                char b[64];
                std::snprintf(b, sizeof(b), "%.15f", (double)bytes / 1073741824.0);
                setenv("XE_VRAM_CAP_GIB", b, 1);
            };
            unsetenv("XE_VRAM_CAP_GIB");
            uint64_t dense = 0, head = 0, slab_all = 0;
            int base_slots = 0;
            {
                L0Runtime rt(dev);
                DeepseekV41Options bo;
                bo.kernel_dir = kdir;
                bo.max_seq_len = 128;
                bo.expert_vram_slots = -1;
                DeepseekV41Model base(rt, work.string(), bo);
                dense = base.vram_setup_bytes() - base.expert_slab_bytes();
                head = base.scratch_headroom_bytes();
                slab_all = base.expert_slab_bytes();
                base_slots = base.total_vram_slots();
                CHECK(head >= (256ull << 20), "G13 computed scratch headroom missing the keep-free reserve (%llu B)",
                      (unsigned long long)head);
                CHECK(dense > 0 && slab_all > 0 && base_slots > 0, "G13 baseline accounting invalid");
            }
            const uint64_t target_slab = (slab_all * 3) / 5;
            const uint64_t cap_ok = dense + test_margin + head + target_slab + 4096;
            set_cap(cap_ok);
            {
                DeepseekV41PipelineOptions po;
                po.devices = {dev};
                po.pp = 1;
                po.host_budget_bytes = 64ull << 10;
                po.model.kernel_dir = kdir;
                po.model.max_seq_len = 128;
                po.model.expert_vram_slots = -1;
                DeepseekV41Pipeline p(work.string(), po);
                const int slot_count = p.stage(0).total_vram_slots();
                std::printf("  tight cap %.1f MiB: dense %.2f MiB, headroom %.1f MiB, %d VRAM slots (all-resident %d)\n",
                            cap_ok / 1048576.0, dense / 1048576.0, head / 1048576.0, slot_count, base_slots);
                CHECK(slot_count > 0 && slot_count < base_slots, "G13 tight cap packed %d slots (resident %d)",
                      slot_count, base_slots);
                Run tr;
                std::vector<float> lg;
                int t = p.prefill(prompt, 0, &lg);
                tr.logits.push_back(lg);
                tr.toks.push_back(t);
                const uint64_t grow_pre = p.stage(0).vram_growth_peak_bytes();
                const uint64_t est_pre = p.stage(0).prefill_scratch_bytes((int)prompt.size(), false, (int)prompt.size());
                CHECK(grow_pre <= est_pre, "G13 prefill growth %llu B above scratch bound %llu B",
                      (unsigned long long)grow_pre, (unsigned long long)est_pre);
                for (int s = 0; s < 8; ++s) {
                    t = p.forward({t}, (int)prompt.size() + s, &lg);
                    tr.logits.push_back(lg);
                    tr.toks.push_back(t);
                }
                const uint64_t est_dec = p.stage(0).prefill_scratch_bytes(16, true, 128);
                const uint64_t grow_all = p.stage(0).vram_growth_peak_bytes();
                CHECK(grow_all <= std::max(est_pre, est_dec), "G13 decode growth %llu B above scratch bound %llu B",
                      (unsigned long long)grow_all, (unsigned long long)std::max(est_pre, est_dec));
                CHECK(p.stage(0).lent_slots() == 0, "G13 tight cap loan not returned");
                tr.tiers = p.tier_stats();
                check_exact(tr, "tight VRAM cap (60% slab)");
            }
            // Fail closed when the cap cannot hold the dense weights + reserve, or not even one expert slot.
            for (const auto& [tag, extra] : std::vector<std::pair<const char*, int64_t>>{
                     {"dense+reserve", -static_cast<int64_t>(head) / 2},
                     {"no expert slot", 1024}}) {
                const uint64_t cap_bad = (uint64_t)((int64_t)dense + (int64_t)test_margin + (int64_t)head + extra);
                set_cap(cap_bad);
                bool threw = false;
                try {
                    DeepseekV41PipelineOptions po;
                    po.devices = {dev};
                    po.pp = 1;
                    po.host_budget_bytes = 64ull << 10;
                    po.model.kernel_dir = kdir;
                    po.model.max_seq_len = 128;
                    DeepseekV41Pipeline p(work.string(), po);
                } catch (const std::exception& e) {
                    threw = true;
                    std::printf("  fail-closed cap (%s): %.100s\n", tag, e.what());
                }
                CHECK(threw, "G13 cap for %s must fail closed", tag);
            }
            unsetenv("XE_VRAM_CAP_GIB");
        }
        part_g12_dspark(kdir, dev, work);
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    fs::remove_all(work);
    fs::remove_all(work.string() + "_dspark");
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
