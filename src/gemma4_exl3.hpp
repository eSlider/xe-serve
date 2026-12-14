// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure host C++20 Gemma-4 EXL3 (mul1) contract helpers:
//   - padded-128 geometry checks (handles 26B-A4B I=2112->2176 and I_moe=704->768 cleanly)
//   - Gemma-4 tensor name resolution (dense & MoE, tied/untied embed_tokens & lm_head)
//   - fail-closed uniform MoE layer bitrate validation (Gemma-4 uses .layers.L.experts.E.*)
//   - exact EXL3 weight VRAM estimator and host logit softcap helper
// Zero Level-Zero dependency so tests/test_gemma4_exl3_cpu.cpp validates every contract without a GPU.

#include "gemma4_config.hpp"
#include "qwen4_exl3.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int gemma4_exl3_pad128(int d) noexcept {
    return (d <= 0) ? 0 : (((d + 127) / 128) * 128);
}

// Fail-closed validation of an EXL3 matrix shape (actual_K, actual_N) against Gemma-4's logical
// (logical_K, logical_N). EXL3 kernels require K % 128 == 0 and N % 128 == 0; upstream EXL3 pads
// non-multiple-of-128 Gemma-4 dims (e.g. 26B-A4B I=2112->2176, I_moe=704->768) up to ceil_128.
inline void gemma4_exl3_check_dims(const std::string& name,
                                   int actual_K, int actual_N,
                                   int logical_K, int logical_N) {
    if (actual_K <= 0 || (actual_K & 127) != 0) {
        throw std::runtime_error("Fail-closed: Gemma-4 EXL3 tensor '" + name + "' requires K % 128 == 0 (got K=" +
                                 std::to_string(actual_K) + ")");
    }
    if (actual_N <= 0 || (actual_N & 127) != 0) {
        throw std::runtime_error("Fail-closed: Gemma-4 EXL3 tensor '" + name + "' requires N % 128 == 0 (got N=" +
                                 std::to_string(actual_N) + ")");
    }
    const int expect_K = gemma4_exl3_pad128(logical_K);
    const int expect_N = gemma4_exl3_pad128(logical_N);
    if (actual_K != expect_K || actual_N != expect_N) {
        throw std::runtime_error("Fail-closed: Gemma-4 EXL3 geometry mismatch for '" + name +
                                 "': got (" + std::to_string(actual_K) + "x" + std::to_string(actual_N) +
                                 "), expected (" + std::to_string(expect_K) + "x" + std::to_string(expect_N) +
                                 ") for logical (" + std::to_string(logical_K) + "x" + std::to_string(logical_N) + ")");
    }
}

// Validates that all E experts in Gemma-4 layer_prefix (e.g. "model.language_model.layers.0")
// share one uniform EXL3 mul1 bitrate for proj_name ("gate_proj" / "up_proj" / "down_proj").
// Gemma-4 checkpoints place experts at "<layer_prefix>.experts.<e>.<proj>".
inline int gemma4_exl3_validate_uniform_moe_layer(const Exl3Config& ecfg,
                                                  const std::string& layer_prefix,
                                                  const std::string& proj_name,
                                                  int E) {
    if (E <= 0) {
        throw std::runtime_error("Fail-closed: gemma4_exl3_validate_uniform_moe_layer requires E > 0");
    }
    const std::string suffix = (proj_name.size() >= 5 && proj_name.compare(proj_name.size() - 5, 5, "_proj") == 0)
                                   ? proj_name
                                   : (proj_name + "_proj");
    int bits2_ref = 0;
    const std::string lp = layer_prefix + ".experts.";
    for (int e = 0; e < E; ++e) {
        const std::string base = lp + std::to_string(e) + "." + suffix;
        const auto& meta = ecfg.require_exl3_mul1(base);
        if (!exl3_moe_valid_bits2(meta.bits2)) {
            throw std::runtime_error("Fail-closed: unsupported Gemma-4 EXL3 MoE bitrate bits2=" +
                                     std::to_string(meta.bits2) + " at '" + base + "' (supported: b4..b12)");
        }
        if (e == 0) {
            bits2_ref = meta.bits2;
        } else if (meta.bits2 != bits2_ref) {
            throw std::runtime_error(
                "Fail-closed: mixed Gemma-4 EXL3 expert bitrates within " + layer_prefix +
                " " + suffix + " (expert 0 has bits2=" + std::to_string(bits2_ref) +
                ", expert " + std::to_string(e) + " has bits2=" + std::to_string(meta.bits2) + ")");
        }
    }
    return bits2_ref;
}

// Resolves EXL3 lm_head tensor base name ("lm_head" or "<pfx>.lm_head") if quantized as EXL3,
// else returns empty string (indicating tied BF16 embed_tokens LM head).
inline std::string gemma4_exl3_resolve_lm_head_key(const Exl3Config& ecfg, const std::string& pfx) {
    if (ecfg.find_matrix("lm_head") != nullptr) return "lm_head";
    const std::string alt = pfx + ".lm_head";
    if (ecfg.find_matrix(alt) != nullptr) return alt;
    return {};
}

// Applies Gemma-4 final_logit_softcapping in-place on FP32 logits (exact match to softcap * tanh(x / softcap)).
// Because softcap * tanh(x / softcap) is strictly monotone, GPU argmax and top-K indices are identical
// before softcapping; applying it on CPU to the top-K slice (or full dumped logits) avoids an extra GPU pass.
inline void gemma4_apply_logit_softcap(float* logits, size_t count, float softcap) noexcept {
    if (!logits || count == 0 || !(softcap > 0.0f)) return;
    const float inv = 1.0f / softcap;
    for (size_t i = 0; i < count; ++i) {
        logits[i] = softcap * std::tanh(logits[i] * inv);
    }
}

// Whether legacy per-tile dense Gemma-4 EXL3 prefill (M > 16, below strip threshold or XE_EXL3_DENSE_STRIP=0)
// uses Zero-Bias W8 x g128 A8 XMX.
// Policy:
//   - Fp16: always exact FP16 DPAS
//   - Int8: Zero-Bias INT8 DPAS for bits2 <= 10 (<= 5.0 bpw), exact FP16 for bits2 >= 12
//   - Auto: exact FP16 DPAS on legacy per-tile path (opt-in INT8 via --exl3-prefill-dtype int8).
inline constexpr bool gemma4_exl3_dense_prefill_uses_int8(Exl3PrefillDtype policy, int bits2) noexcept {
    return exl3_prefill_uses_int8(policy, bits2, /*is_routed_moe=*/false, /*is_lm_head=*/false);
}

// Whether Gemma-4 dense EXL3 L2-strip prefill (exl3_dense_prefill_l2.cl) selects INT8 strips under --exl3-prefill-dtype auto.
// Kept false by default: Gemma-4 12B's 48-layer BF16 residual + softcap amplifies INT8 prefill noise past the 2e-3 KL gate
// (KL 0.18-0.41 vs exact FP16, greedy drift at token 29), while opt-in --exl3-prefill-dtype int8 remains available (+38%..56%
// prefill, DFlash K=4 ndiff=0) and --prefill-chunk 2048 enables exact FP16 L2-strip (+14%..16% prefill, 3.7x closer to M=1 decode).
inline constexpr bool kGemma4Exl3DpAutoInt8 = false;

// Estimates device VRAM bytes required for Gemma-4 EXL3 decoder weights + lm_head/embed_tokens.
inline uint64_t gemma4_exl3_weight_bytes(const Gemma4Config& c, const Exl3Config& ecfg,
                                         const std::string& pfx, bool has_drafter) {
    const uint64_t H = (uint64_t)gemma4_exl3_pad128(c.hidden_size);
    const uint64_t I = (uint64_t)gemma4_exl3_pad128(c.intermediate_size);
    const uint64_t V = (uint64_t)c.vocab_size;

    auto part_bytes = [&](const std::string& name, uint64_t K, uint64_t N, int fallback_bits2) -> uint64_t {
        const Exl3TensorMeta* m = ecfg.find_matrix(name);
        const int b2 = m ? m->bits2 : fallback_bits2;
        return exl3_supertile_words((int)K, (int)N, b2) * sizeof(uint32_t) + (K + N) * sizeof(uint16_t);
    };

    const int default_b2 = (ecfg.bits > 0.0) ? std::max(4, std::min(16, (int)std::llround(ecfg.bits * 2.0))) : 8;
    const std::string lm_key = gemma4_exl3_resolve_lm_head_key(ecfg, pfx);

    uint64_t bytes = H * 2; // final_norm
    if (!lm_key.empty()) {
        bytes += part_bytes(lm_key, H, V, 12);
        if (has_drafter) bytes += V * (uint64_t)c.hidden_size * 2; // GPU embed_tokens for drafter
    } else {
        bytes += V * (uint64_t)c.hidden_size * 2; // GPU tied embed_tokens
    }
    const uint64_t P = (uint64_t)c.per_layer_input;
    if (P) {
        bytes += V * (uint64_t)c.num_layers * P * 2 + (uint64_t)c.num_layers * (uint64_t)c.hidden_size * P * 2 + P * 2;
    }

    for (int l = 0; l < c.num_layers; ++l) {
        const std::string lp = pfx + ".layers." + std::to_string(l);
        const bool sl = c.is_sliding[l];
        const uint64_t D = (uint64_t)(sl ? c.head_dim_sliding : c.head_dim_full);
        const uint64_t Hkv = (uint64_t)(sl ? c.num_kv_heads_sliding : c.num_kv_heads_full);
        const uint64_t q_n = (uint64_t)c.num_heads * D;
        const uint64_t kv_n = Hkv * D;
        const bool writes_kv = c.kv_source.empty() || c.kv_source[l] == l;
        const bool k_eq_v = (!sl) && c.attention_k_eq_v;

        bytes += part_bytes(lp + ".self_attn.q_proj", H, q_n, default_b2);
        if (writes_kv) {
            bytes += part_bytes(lp + ".self_attn.k_proj", H, kv_n, default_b2);
            if (!k_eq_v) bytes += part_bytes(lp + ".self_attn.v_proj", H, kv_n, default_b2);
        }
        bytes += part_bytes(lp + ".self_attn.o_proj", q_n, H, default_b2);
        bytes += part_bytes(lp + ".mlp.gate_proj", H, I, default_b2);
        bytes += part_bytes(lp + ".mlp.up_proj", H, I, default_b2);
        bytes += part_bytes(lp + ".mlp.down_proj", I, H, default_b2);
        bytes += 4 * (uint64_t)c.hidden_size * 2 + 2 * D * 2 + 2;
        if (P) bytes += (2 * (uint64_t)c.hidden_size * P + (uint64_t)c.hidden_size) * 2;
        if (c.enable_moe) {
            const uint64_t I_moe = (uint64_t)gemma4_exl3_pad128(c.moe_intermediate_size);
            const uint64_t E = (uint64_t)c.num_experts;
            bytes += 3 * (uint64_t)c.hidden_size * 2 + (uint64_t)c.hidden_size * 2 + E * (uint64_t)c.hidden_size * 2 + E * 2;
            bytes += E * (part_bytes(lp + ".experts.0.gate_proj", H, I_moe, default_b2) +
                          part_bytes(lp + ".experts.0.up_proj", H, I_moe, default_b2) +
                          part_bytes(lp + ".experts.0.down_proj", I_moe, H, default_b2));
        }
    }
    return bytes;
}

} // namespace xe2
