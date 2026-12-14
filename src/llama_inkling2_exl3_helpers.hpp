// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure host C++20 EXL3 (MUL1) helpers shared by LlamaDenseEngine, Inkling2Engine,
// and CPU unit tests (zero Level-Zero dependency).

#include "qwen4_exl3.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// =========================================================================
// Llama / Llama-3.1 RoPE inv_freq Precomputation (FP64)
// =========================================================================

struct LlamaRopeParams {
    int    head_dim = 128;
    double rope_theta = 10000.0;
    bool   is_llama3 = false;
    double factor = 1.0;
    double low_freq_factor = 1.0;
    double high_freq_factor = 4.0;
    int    original_max_position_embeddings = 8192;
};

inline std::vector<float> llama_compute_inv_freq(const LlamaRopeParams& p) {
    if (p.head_dim <= 0 || (p.head_dim & 1) != 0) {
        throw std::runtime_error("Fail-closed: llama_compute_inv_freq requires positive even head_dim");
    }
    if (p.is_llama3) {
        if (p.factor <= 0.0 || p.low_freq_factor <= 0.0 ||
            p.high_freq_factor <= p.low_freq_factor ||
            p.original_max_position_embeddings <= 0) {
            throw std::runtime_error("Fail-closed: invalid llama3 rope_scaling parameters");
        }
    }
    const int half = p.head_dim / 2;
    std::vector<float> inv_f(static_cast<size_t>(half));
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double low_freq_wavelen = p.is_llama3
        ? (static_cast<double>(p.original_max_position_embeddings) / p.low_freq_factor)
        : 0.0;
    const double high_freq_wavelen = p.is_llama3
        ? (static_cast<double>(p.original_max_position_embeddings) / p.high_freq_factor)
        : 0.0;
    for (int i = 0; i < half; ++i) {
        double freq = std::pow(p.rope_theta, -static_cast<double>(2 * i) / static_cast<double>(p.head_dim));
        if (p.is_llama3) {
            const double wavelen = kTwoPi / freq;
            if (wavelen > low_freq_wavelen) {
                freq /= p.factor;
            } else if (wavelen >= high_freq_wavelen) {
                const double smooth = (static_cast<double>(p.original_max_position_embeddings) / wavelen -
                                       p.low_freq_factor) /
                                      (p.high_freq_factor - p.low_freq_factor);
                freq = (1.0 - smooth) * (freq / p.factor) + smooth * freq;
            }
        }
        inv_f[static_cast<size_t>(i)] = static_cast<float>(freq);
    }
    return inv_f;
}

// =========================================================================
// Dense EXL3 Prefill Policy for Dense Architectures (Llama / Inkling-2)
//   Matches qwen4_exl3.hpp: Auto/Fp16 -> exact FP16 DPAS (+5.6% faster &
//   0-dKL on Battlemage Xe2 Llama-3.1-8B 4K prefill); Int8 -> opt-in W8xA8.
// =========================================================================

inline constexpr bool dense_exl3_prefill_uses_int8(Exl3PrefillDtype policy, int bits2) noexcept {
    if (!exl3_valid_bits2(bits2) || bits2 >= 12) return false;
    return policy == Exl3PrefillDtype::Int8;
}

// Whether Llama dense EXL3 L2-strip prefill (exl3_dense_prefill_l2.cl) selects INT8 strips under --exl3-prefill-dtype auto.
// Enabled by default: Llama-3.1-8B EXL3 4bpw passed both speed (1.43x 4K, 1.17x 16K, 1.09x 32K on 1x B70) and strict
// quality parity (WT2 KL 1.06e-3, code KL 1.41e-3 <= 2e-3 vs exact FP16; greedy 128/128 ndiff=0; C=16 ndiff=0).
inline constexpr bool kLlamaExl3DpAutoInt8 = true;

// =========================================================================
// Exact Super-Tile Merge Along N (for QKV / Gate+Up with Shared suh & bits2)
// =========================================================================

struct Exl3HostPart {
    int bits2 = 0;
    int K = 0;
    int N = 0;
    int col_offset = 0;
    bool reuse_prev_suh = false;
    std::vector<uint32_t> w_pack; // [(K/128)*(2*bits2), N]
    std::vector<uint16_t> suh;    // [K] FP16
    std::vector<uint16_t> svh;    // [N] FP16
};

inline bool exl3_suh_equal(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) noexcept {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(uint16_t)) == 0);
}

// Merges contiguous parts with identical (K, bits2, suh) along N into a single
// super-tile W_pack + svh, and marks reuse_prev_suh on any remaining part whose
// suh equals the preceding part's suh. Preserves exact mathematical output.
inline std::vector<Exl3HostPart> exl3_fuse_host_parts(std::vector<Exl3HostPart> parts) {
    if (parts.size() <= 1) return parts;
    std::vector<Exl3HostPart> out;
    out.reserve(parts.size());
    for (auto& cur : parts) {
        if (!out.empty()) {
            auto& prev = out.back();
            const bool same_suh = exl3_suh_equal(prev.suh, cur.suh);
            const bool contiguous = (prev.col_offset + prev.N == cur.col_offset);
            if (same_suh && contiguous && prev.K == cur.K && prev.bits2 == cur.bits2) {
                const int rows = (prev.K / 128) * exl3_rows_per_blk(prev.bits2);
                const int new_N = prev.N + cur.N;
                std::vector<uint32_t> merged_w(static_cast<size_t>(rows) * static_cast<size_t>(new_N));
                for (int r = 0; r < rows; ++r) {
                    std::memcpy(merged_w.data() + static_cast<size_t>(r) * static_cast<size_t>(new_N),
                                prev.w_pack.data() + static_cast<size_t>(r) * static_cast<size_t>(prev.N),
                                static_cast<size_t>(prev.N) * sizeof(uint32_t));
                    std::memcpy(merged_w.data() + static_cast<size_t>(r) * static_cast<size_t>(new_N) + prev.N,
                                cur.w_pack.data() + static_cast<size_t>(r) * static_cast<size_t>(cur.N),
                                static_cast<size_t>(cur.N) * sizeof(uint32_t));
                }
                prev.w_pack = std::move(merged_w);
                prev.svh.insert(prev.svh.end(), cur.svh.begin(), cur.svh.end());
                prev.N = new_N;
                continue;
            }
            cur.reuse_prev_suh = same_suh && (prev.K == cur.K);
        }
        out.push_back(std::move(cur));
    }
    return out;
}

// =========================================================================
// Exact CPU Reference for EXL3 Linear & Inkling-2 Softcapped SwiGLU
//   Used by unit tests and synthetic GPU vs CPU reference verification.
// =========================================================================

// Computes Y[M, N] = X[M, K] @ (diag(suh) * H128 * T * H128 * diag(svh)) in FP32.
inline std::vector<float> exl3_cpu_linear_ref_f32(const float* x_mk, int M, int K, int N,
                                                  const uint16_t* raw_trellis_u16,
                                                  const uint16_t* suh_f16,
                                                  const uint16_t* svh_f16,
                                                  int bits2) {
    if (M <= 0 || K <= 0 || (K & 127) != 0 || N <= 0 || (N & 127) != 0 || !exl3_valid_bits2(bits2)) {
        throw std::runtime_error("Fail-closed: exl3_cpu_linear_ref_f32 invalid geometry/bits2");
    }
    std::vector<float> T;
    exl3_decode_raw_trellis_to_T(raw_trellis_u16, K, N, bits2, T);

    std::vector<float> suh(static_cast<size_t>(K));
    std::vector<float> svh(static_cast<size_t>(N));
    for (int k = 0; k < K; ++k) suh[static_cast<size_t>(k)] = exl3_f16_to_f32(suh_f16[k]);
    for (int n = 0; n < N; ++n) svh[static_cast<size_t>(n)] = exl3_f16_to_f32(svh_f16[n]);

    // Step 1: A_rot[m, k] = FWHT128(X[m, k] * suh[k])
    std::vector<float> x_rot(static_cast<size_t>(M) * static_cast<size_t>(K));
    for (int m = 0; m < M; ++m) {
        float* xr = x_rot.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
        const float* xm = x_mk + static_cast<size_t>(m) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) xr[k] = xm[k] * suh[static_cast<size_t>(k)];
        for (int k0 = 0; k0 < K; k0 += 128) exl3_fwht_inplace(xr + k0, 128);
    }

    // Step 2: Z[m, n] = sum_k A_rot[m, k] * T[k, n], then Y[m, n] = FWHT128(Z[m, :]) * svh[n]
    std::vector<float> y_mn(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
    for (int m = 0; m < M; ++m) {
        const float* xr = x_rot.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
        float* ym = y_mn.data() + static_cast<size_t>(m) * static_cast<size_t>(N);
        for (int k = 0; k < K; ++k) {
            const float a = xr[k];
            const float* tk = T.data() + static_cast<size_t>(k) * static_cast<size_t>(N);
            for (int n = 0; n < N; ++n) ym[n] += a * tk[n];
        }
        for (int n0 = 0; n0 < N; n0 += 128) exl3_fwht_inplace(ym + n0, 128);
        for (int n = 0; n < N; ++n) ym[n] *= svh[static_cast<size_t>(n)];
    }
    return y_mn;
}

inline float ink2_softcap_f32(float x, float cap) noexcept {
    return (cap > 0.0f) ? (cap * std::tanh(x / cap)) : x;
}

inline float ink2_swiglu_softcap_f32(float gate, float up, float gate_cap, float up_cap) noexcept {
    const float sig = 1.0f / (1.0f + std::exp(-gate));
    return (ink2_softcap_f32(gate, gate_cap) * sig) * ink2_softcap_f32(up, up_cap);
}

// =========================================================================
// Canonical Tensor Prefix Lists (Llama & Inkling-2)
// =========================================================================

inline std::vector<std::string> llama_layer_exl3_prefixes(int layer) {
    const std::string lp = "model.layers." + std::to_string(layer);
    return {
        lp + ".self_attn.q_proj",
        lp + ".self_attn.k_proj",
        lp + ".self_attn.v_proj",
        lp + ".self_attn.o_proj",
        lp + ".mlp.gate_proj",
        lp + ".mlp.up_proj",
        lp + ".mlp.down_proj",
    };
}

inline std::vector<std::string> inkling2_layer_attn_exl3_prefixes(int layer) {
    const std::string p = "model.llm.layers." + std::to_string(layer) + ".attn.";
    return {
        p + "wq_du",
        p + "wr_du",
        p + "gate_attn",
        p + "wk_dv",
        p + "wv_dv",
        p + "wo_ud",
    };
}

} // namespace xe2
