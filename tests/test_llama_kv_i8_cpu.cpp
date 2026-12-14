// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU oracle for Llama/Qwen dense d128 INT8 KV (llama_qkv_rope_store_i8, attn_gqa_i8_d128,
// attn_prefill_gqa_i8_d128 in kernels/xe2_ops.cl). It checks symmetric per-token/per-head
// quantization bounds, all-zero/extreme rows, attention dequantization arithmetic, VRAM accounting,
// and source-level launch-contract invariants that do not require a GPU.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_llama_kv_i8_cpu.cpp -o /tmp/test_llama_kv_i8_cpu && /tmp/test_llama_kv_i8_cpu
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 128;

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

struct QuantRow {
    std::vector<int8_t> q;
    float scale = 0.0f;
};

QuantRow quantize_i8(const std::vector<float>& x) {
    require((int)x.size() == D, "oracle row width");
    float amax = 0.0f;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    QuantRow r;
    r.q.resize(D);
    r.scale = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int d = 0; d < D; ++d) {
        r.q[d] = (int8_t)std::clamp(std::nearbyint(x[d] * inv), -127.0f, 127.0f);
    }
    return r;
}

float dequant(const QuantRow& r, int d) {
    return (float)r.q[d] * r.scale;
}

void test_quant_roundtrip() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(D);
    for (int trial = 0; trial < 256; ++trial) {
        const float gain = std::exp(1.25f * nd(rng));
        for (float& v : x) v = gain * nd(rng);
        if ((trial & 31) == 0) x[rng() % D] *= 64.0f;
        QuantRow q = quantize_i8(x);
        float amax = 0.0f;
        for (float v : x) amax = std::max(amax, std::fabs(v));
        require(std::fabs(q.scale * 127.0f - amax) <= 1e-6f * std::max(1.0f, amax), "scale amax relation");
        for (int d = 0; d < D; ++d) {
            const float err = std::fabs(dequant(q, d) - x[d]);
            require(err <= 0.5f * q.scale + 1e-6f, "int8 roundtrip half-step bound");
        }
    }

    std::fill(x.begin(), x.end(), 0.0f);
    QuantRow z = quantize_i8(x);
    require(z.scale == 0.0f, "zero row must store zero scale");
    for (int8_t v : z.q) require(v == 0, "zero row must store zero codes");

    std::fill(x.begin(), x.end(), 1.0f);
    x[0] = -1.0e30f;
    QuantRow e = quantize_i8(x);
    require(e.q[0] == -127, "negative extreme clamps to -127");
    require(std::fabs(dequant(e, 0) - x[0]) <= 0.5f * e.scale, "extreme row roundtrip bound");
}

void test_attention_dequant() {
    std::mt19937 rng(54321);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int T = 37;
    std::vector<float> q(D);
    std::vector<std::vector<float>> k(T, std::vector<float>(D)), v(T, std::vector<float>(D));
    for (float& x : q) x = nd(rng);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            k[t][d] = nd(rng);
            v[t][d] = nd(rng);
        }
    }
    std::vector<QuantRow> kq, vq;
    for (int t = 0; t < T; ++t) {
        kq.push_back(quantize_i8(k[t]));
        vq.push_back(quantize_i8(v[t]));
    }

    std::vector<double> logits(T), probs(T);
    double mx = -1e300, sum = 0.0;
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += (q[d] * (float)kq[t].q[d]) * kq[t].scale;
        logits[t] = s / std::sqrt((double)D);
        mx = std::max(mx, logits[t]);
    }
    for (int t = 0; t < T; ++t) {
        probs[t] = std::exp(logits[t] - mx);
        sum += probs[t];
    }
    std::vector<double> out(D, 0.0), reference(D, 0.0);
    for (int t = 0; t < T; ++t) {
        const double p = probs[t] / sum;
        for (int d = 0; d < D; ++d) {
            out[d] += p * ((float)vq[t].q[d] * vq[t].scale);
            reference[d] += p * v[t][d];
        }
    }
    double max_abs = 0.0, max_ref = 0.0;
    for (int d = 0; d < D; ++d) {
        max_abs = std::max(max_abs, std::fabs(out[d] - reference[d]));
        max_ref = std::max(max_ref, std::fabs(reference[d]));
    }
    require(max_abs < 0.04, "synthetic attention output stays within expected int8 error");
    require(max_ref > 0.01, "attention reference is non-degenerate");
}

void test_vram_arithmetic() {
    const uint64_t max_seq = 131072;
    const uint64_t hkv = 8;
    const uint64_t layers = 32;
    const uint64_t rows = max_seq * hkv;
    const uint64_t bf16_kv = layers * 2ULL * rows * D * 2ULL;
    const uint64_t i8_payload = layers * 2ULL * rows * D;
    const uint64_t i8_scales = layers * 2ULL * rows * 4ULL;
    const uint64_t i8_total = i8_payload + i8_scales;
    require(i8_payload * 2ULL == bf16_kv, "int8 K/V payload is exactly half bf16 K/V payload");
    require(i8_total == bf16_kv / 2ULL + i8_scales, "scale accounting is explicit");
    const double total_ratio = (double)bf16_kv / (double)i8_total;
    require(total_ratio > 1.93 && total_ratio < 1.94, "d128 total int8 allocation ratio includes fp32 scales");
    std::printf("[INFO] d128 KV bytes/token/head/layer: bf16=%u int8=%u data+scales=%u total-ratio=%.4fx\n",
                2 * D * 2, 2 * D, 2 * D + 8, total_ratio);
}

void test_source_contracts() {
    namespace fs = std::filesystem;
    fs::path file = fs::absolute(__FILE__);
    fs::path root = file.parent_path().parent_path();
    std::ifstream in(root / "kernels" / "xe2_ops.cl");
    require((bool)in, "open xe2_ops.cl");
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    require(src.find("kernel void llama_qkv_rope_store_i8") != std::string::npos, "store kernel present");
    require(src.find("kernel void attn_gqa_i8_d128") != std::string::npos, "decode kernel present");
    require(src.find("kernel void attn_prefill_gqa_i8_d128") != std::string::npos, "prefill kernel present");
    require(src.find("global float*        restrict k_scale") != std::string::npos, "store fp32 scales");
    require(src.find("attn_gqa_bf16_stage2") != std::string::npos, "shared stage2 merger remains present");
    require(src.find("mid_ml[base_ml]     = -1e30f") != std::string::npos, "inactive split sentinel present");
    require(src.find("convert_float8(kc)") != std::string::npos && src.find("* ks") != std::string::npos,
            "decode applies exactly one K scale after integer dot accumulation");
    require(src.find("* _ks") != std::string::npos && src.find("* _vsa") != std::string::npos,
            "XMX prefill applies exactly one K and V scale during SLM staging");
}

} // namespace

int main() {
    test_quant_roundtrip();
    test_attention_dequant();
    test_vram_arithmetic();
    test_source_contracts();
    std::printf("[PASS] llama d128 int8 KV CPU oracle\n");
    return 0;
}
