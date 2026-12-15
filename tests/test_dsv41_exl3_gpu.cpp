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

#include "../src/deepseek_v41_model.hpp"
#include "../src/l0_runtime.hpp"
#include "../src/qwen4_exl3.hpp"
#include "../src/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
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

static void build_synthetic_exl3_dir(const fs::path& dir) {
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
    "engram_head_dim": 256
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
        }

        // F16 router + EXL3 shared experts + mixed 2.0/2.5 bpw routed experts
        add_f16(main_entries, p + "ffn.gate.weight", {E, H}, 0.05f, rng);
        add_f16(main_entries, p + "ffn.gate.bias", {E}, 0.02f, rng);
        add_exl3_tensor(main_entries, p + "ffn.shared_experts.w1", inter, H, 8, 0.03f, rng);
        add_exl3_tensor(main_entries, p + "ffn.shared_experts.w3", inter, H, 8, 0.03f, rng);
        add_exl3_tensor(main_entries, p + "ffn.shared_experts.w2", H, inter, 8, 0.03f, rng);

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

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0] [work_dir=/tmp/dsv41_exl3_synth]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const fs::path work = argc > 3 ? fs::path(argv[3]) : fs::path("/tmp/dsv41_exl3_synth");
    try {
        build_synthetic_exl3_dir(work);
        {
            L0Runtime rt(dev);
            std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
            part1_exl3_kernel_parity(rt, kdir);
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
            po.devices.assign((size_t)pp, dev);
            po.pp = pp;
            po.model.kernel_dir = kdir;
            po.model.max_seq_len = 128;
            po.model.expert_vram_slots = slots;
            if (host_bytes > 0) po.host_budget_bytes = host_bytes;
            DeepseekV41Pipeline p(work.string(), po);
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

        // G6: Direct GPU dsv41_exl3_repack (with fused suh/svh copy) vs CPU exl3_pack_supertile across b3..b12
        std::printf("[G6] Direct GPU dsv41_exl3_repack vs CPU exl3_pack_supertile (b3..b12 + fused suh/svh)\n");
        {
            L0Runtime rt(dev);
            ze_module_handle_t mod = rt.load_module(kdir, "deepseek_v41_ops");
            ze_kernel_handle_t k_rep = rt.get_kernel(mod, "dsv41_exl3_repack");
            std::mt19937 rrng(1337);
            const int rk = 256, rn = 256;
            for (int bits2 : {3, 4, 5, 6, 7, 8, 10, 12}) {
                const int tk = rk / 16, tn = rn / 16, nw16 = 8 * bits2;
                std::vector<uint16_t> raw((size_t)tk * (size_t)tn * (size_t)nw16);
                for (auto& v : raw) v = (uint16_t)(rrng() & 0xFFFFu);
                std::vector<uint16_t> suh((size_t)rk), svh((size_t)rn);
                for (auto& v : suh) v = (uint16_t)(rrng() & 0xFFFFu);
                for (auto& v : svh) v = (uint16_t)(rrng() & 0xFFFFu);
                std::vector<uint32_t> cpu_pack;
                exl3_pack_supertile(raw.data(), rk, rn, bits2, cpu_pack, 1);

                void* d_raw = rt.alloc_device(raw.size() * 2, 256);
                void* d_out = rt.alloc_device(cpu_pack.size() * 4, 256);
                void* d_suh_s = rt.alloc_device(suh.size() * 2, 256);
                void* d_suh_d = rt.alloc_device(suh.size() * 2, 256);
                void* d_svh_s = rt.alloc_device(svh.size() * 2, 256);
                void* d_svh_d = rt.alloc_device(svh.size() * 2, 256);
                rt.h2d(d_raw, raw.data(), raw.size() * 2);
                rt.h2d(d_suh_s, suh.data(), suh.size() * 2);
                rt.h2d(d_svh_s, svh.data(), svh.size() * 2);
                const uint64_t total_wi = (uint64_t)(rk >> 7) * (uint64_t)(rn >> 4) * 8ULL;
                const uint32_t gx = (uint32_t)((total_wi + 255ULL) / 256ULL);
                rt.launch(k_rep, gx, 1u, 1u, 256u, 1u, 1u,
                          d_raw, d_out, rk, rn, bits2,
                          d_suh_s, d_suh_d, rk, d_svh_s, d_svh_d, rn);
                std::vector<uint32_t> gpu_pack(cpu_pack.size(), 0);
                std::vector<uint16_t> gpu_suh(suh.size(), 0), gpu_svh(svh.size(), 0);
                rt.d2h(gpu_pack.data(), d_out, gpu_pack.size() * 4);
                rt.d2h(gpu_suh.data(), d_suh_d, gpu_suh.size() * 2);
                rt.d2h(gpu_svh.data(), d_svh_d, gpu_svh.size() * 2);
                rt.sync();
                rt.free_device(d_raw, raw.size() * 2);
                rt.free_device(d_out, cpu_pack.size() * 4);
                rt.free_device(d_suh_s, suh.size() * 2);
                rt.free_device(d_suh_d, suh.size() * 2);
                rt.free_device(d_svh_s, svh.size() * 2);
                rt.free_device(d_svh_d, svh.size() * 2);
                const bool ok_pack = (gpu_pack == cpu_pack);
                const bool ok_meta = (gpu_suh == suh && gpu_svh == svh);
                CHECK(ok_pack && ok_meta, "G6 dsv41_exl3_repack bits2=%d mismatch (pack=%d meta=%d)",
                      bits2, ok_pack ? 1 : 0, ok_meta ? 1 : 0);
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

        // G8: Direct GPU XMX vs Scalar parity for dsv41_bf16_linear_xmx, dsv41_indexer_score_xmx, dsv41_sparse_attn_xmx
        std::printf("[G8] Direct GPU XMX vs Scalar parity (bf16_linear, indexer_score, sparse_attn)\n");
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
            // G8a: dsv41_bf16_linear_xmx vs dsv41_bf16_linear (BF16 and F32 output, non-multiple M=37)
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
                auto k_ref = rt.get_kernel(mod, "dsv41_bf16_linear");
                auto k_xmx = rt.get_kernel(mod, "dsv41_bf16_linear_xmx");
                for (int out_f32 : {0, 1}) {
                    rt.launch(k_ref, (uint32_t)N, (uint32_t)((M + 7) / 8), 1u, 16u, 1u, 1u, dx, dw, dy_ref, M, N, K, K, out_f32);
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
            // G8b: dsv41_indexer_score_xmx vs dsv41_indexer_score (IH=32, ID=128)
            {
                const int S = 19, Tc = 37, IH = 32, ID = 128, causal = 5, ratio = 2;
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
                rt.launch(rt.get_kernel(mod, "dsv41_indexer_score"), (uint32_t)((Tc + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                          dq, dk, dw, ds_ref, Tc, Tc, causal, ratio, Tc, wscale);
                rt.launch(rt.get_kernel(mod, "dsv41_indexer_score_xmx"), (uint32_t)((Tc + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                          dq, dk, dw, ds_xmx, Tc, Tc, causal, ratio, Tc, wscale);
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
                rt.free_device(ds_ref, s_ref.size() * 4); rt.free_device(ds_xmx, s_xmx.size() * 4);
            }
            // G8c: dsv41_sparse_attn_xmx vs dsv41_sparse_attn (nh=64, AD=512, mixed valid + -1 empty tiles + kv_b)
            {
                const int S = 17, nh = 64, AD = 512, n_a = 24, n_b = 20, nw = 32, nc = 32;
                const float scale = 1.0f / std::sqrt((float)AD);
                std::vector<uint16_t> hq((size_t)S * nh * AD), hka((size_t)n_a * AD), hkb((size_t)n_b * AD);
                for (auto& v : hq) v = f32_to_bf16(nd(xrng));
                for (auto& v : hka) v = f32_to_bf16(nd(xrng));
                for (auto& v : hkb) v = f32_to_bf16(nd(xrng));
                std::vector<float> hsink((size_t)nh);
                for (auto& v : hsink) v = nd(xrng);
                std::vector<int32_t> hiw((size_t)S * nw, -1), hic((size_t)S * nc, -1);
                for (int s = 0; s < S; ++s) {
                    const int n_valid_w = std::min(n_a, s + 3);
                    for (int j = 0; j < n_valid_w; ++j) hiw[(size_t)s * nw + j] = j;
                    if (s >= 4) {
                        for (int j = 0; j < 11; ++j) hic[(size_t)s * nc + j] = n_a + (j % n_b);
                    }
                }
                void* dq = rt.alloc_device(hq.size() * 2, 64);
                void* dka = rt.alloc_device(hka.size() * 2, 64);
                void* dkb = rt.alloc_device(hkb.size() * 2, 64);
                void* dsink = rt.alloc_device(hsink.size() * 4, 64);
                void* diw = rt.alloc_device(hiw.size() * 4, 64);
                void* dic = rt.alloc_device(hic.size() * 4, 64);
                void* do_ref = rt.alloc_device(hq.size() * 2, 64);
                void* do_xmx = rt.alloc_device(hq.size() * 2, 64);
                rt.h2d(dq, hq.data(), hq.size() * 2);
                rt.h2d(dka, hka.data(), hka.size() * 2);
                rt.h2d(dkb, hkb.data(), hkb.size() * 2);
                rt.h2d(dsink, hsink.data(), hsink.size() * 4);
                rt.h2d(diw, hiw.data(), hiw.size() * 4);
                rt.h2d(dic, hic.data(), hic.size() * 4);
                rt.launch(rt.get_kernel(mod, "dsv41_sparse_attn"), (uint32_t)(nh / 4), (uint32_t)S, 1u, 64u, 1u, 1u,
                          dq, dka, dkb, dsink, diw, dic, do_ref, nh, n_a, nw, nc, scale);
                rt.launch(rt.get_kernel(mod, "dsv41_sparse_attn_xmx"), (uint32_t)(nh / 16), (uint32_t)S, 1u, 32u, 1u, 1u,
                          dq, dka, dkb, dsink, diw, dic, do_xmx, nh, n_a, nw, nc, scale);
                std::vector<uint16_t> bo_ref(hq.size()), bo_xmx(hq.size());
                rt.d2h(bo_ref.data(), do_ref, bo_ref.size() * 2);
                rt.d2h(bo_xmx.data(), do_xmx, bo_xmx.size() * 2);
                rt.sync();
                std::vector<float> fo_ref(hq.size()), fo_xmx(hq.size());
                for (size_t i = 0; i < hq.size(); ++i) { fo_ref[i] = bf16_to_f32(bo_ref[i]); fo_xmx[i] = bf16_to_f32(bo_xmx[i]); }
                double max_abs = 0;
                const double c = cos_f32(fo_ref, fo_xmx, max_abs);
                std::printf("  sparse_attn_xmx: cos=%.7f max_abs=%.6f\n", c, max_abs);
                CHECK(c > 0.99999 && max_abs < 0.05, "G8c sparse_attn_xmx mismatch (cos=%.7f max_abs=%.6f)", c, max_abs);
                rt.free_device(dq, hq.size() * 2); rt.free_device(dka, hka.size() * 2); rt.free_device(dkb, hkb.size() * 2);
                rt.free_device(dsink, hsink.size() * 4); rt.free_device(diw, hiw.size() * 4); rt.free_device(dic, hic.size() * 4);
                rt.free_device(do_ref, hq.size() * 2); rt.free_device(do_xmx, hq.size() * 2);
            }
        }
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    fs::remove_all(work);
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
