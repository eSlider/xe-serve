// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "gemma4_config.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace xe2 {

inline bool gemma4_parse_bool_switch(const char* name, const char* value, bool dflt) {
    if (!value) return dflt;
    const std::string v(value);
    if (v != "0" && v != "1") {
        throw std::runtime_error(std::string(name) + " must be 0 or 1 (got '" + v + "')");
    }
    return v == "1";
}

inline bool gemma4_env_switch(const char* name, bool dflt) {
    return gemma4_parse_bool_switch(name, std::getenv(name), dflt);
}

inline bool gemma4_is_e4b(const Gemma4Config& cfg) {
    return cfg.per_layer_input > 0;
}

inline bool gemma4_is_dense(const Gemma4Config& cfg) {
    return !cfg.enable_moe;
}

// Default W4A16 16-bit digit-split XMX DPAS decode/verify path: enabled by default on dense non-E4B
// Gemma-4 (e.g. 12B Dense) so M = 1 serial decode and M = 2..8 speculative verify run the exact same
// integer-accumulated XMX DPAS path (bit-identical ndiff = 0, flat V(8)/V(1) scaling). E4B keeps its
// existing MTP-activated path unless XE_G4_DEC_W4A8=1 is set; MoE keeps SIMT decode.
inline bool gemma4_default_decode_w4a16_dpas(const Gemma4Config& cfg, bool decode_xmx) {
    return decode_xmx && gemma4_is_dense(cfg) && !gemma4_is_e4b(cfg);
}

// Narrow-N / tall-K split-K=8 WG_N=1 DPAS schedule (bit-identical to sk4 under exact int32 accumulation):
// doubles workgroup count and K-parallelism for N <= 6144 when K has at least 8 64-element blocks (K >= 512).
inline bool gemma4_use_sk8_wgn1(int N, int K) {
    return N > 0 && N <= 6144 && (K >> 6) >= 8;
}

inline int gemma4_prefill_max_batch(const Gemma4Config& cfg, int requested, int base_max_batch = 128) {
    if (gemma4_is_e4b(cfg)) {
        constexpr int kDefaultChunk = 1024;
        const int chunk = requested > 0 ? requested : kDefaultChunk;
        if (chunk < 16 || chunk > 4096 || chunk % 16 != 0) {
            throw std::runtime_error("Gemma-4 E4B --prefill-chunk must be a multiple of 16 in [16, 4096]");
        }
        return chunk;
    }
    if (requested > base_max_batch) {
        throw std::runtime_error("--prefill-chunk > " + std::to_string(base_max_batch) +
                                 " needs Gemma-4 E4B (got " + gemma4_model_label(cfg) + ")");
    }
    return base_max_batch;
}

inline bool gemma4_use_xmx_prefill_full(const Gemma4Config& /*cfg*/, bool enabled, int M, int max_decode_batch,
                                        int head_dim, bool is_sliding, int ring_cap, bool k_eq_v, bool has_v_cache) {
    (void)k_eq_v;
    return enabled && M > max_decode_batch && head_dim == 512 && !is_sliding && ring_cap == 0 && has_v_cache;
}

inline bool gemma4_use_xmx_prefill_swa(const Gemma4Config& /*cfg*/, bool enabled, int M, int max_decode_batch,
                                       int head_dim, bool is_sliding, int ring_cap, bool k_eq_v, bool has_v_cache) {
    return enabled && M > max_decode_batch && head_dim == 256 && is_sliding &&
           ring_cap > 0 && !k_eq_v && has_v_cache;
}

inline bool gemma4_use_xmx_decode_full(const Gemma4Config& /*cfg*/, bool enabled, int M, int max_decode_batch,
                                       int head_dim, bool is_sliding, int ring_cap, bool k_eq_v, bool has_v_cache) {
    (void)k_eq_v;
    return enabled && M >= 1 && M <= max_decode_batch && head_dim == 512 && !is_sliding &&
           ring_cap == 0 && has_v_cache;
}

inline bool gemma4_use_xmx_lm_head(const Gemma4Config& cfg, bool decode_xmx, bool default_logits) {
    return decode_xmx && gemma4_is_dense(cfg) && default_logits;
}

inline bool gemma4_use_xmx_ple(const Gemma4Config& cfg, bool prefill_xmx, bool decode_xmx,
                               int M, int max_decode_batch, int K, int N) {
    if (!gemma4_is_e4b(cfg) || K % 32 != 0 || N % 32 != 0) return false;
    return (M > max_decode_batch && prefill_xmx) || (M <= max_decode_batch && decode_xmx);
}

inline bool gemma4_use_decode_fusions(const Gemma4Config& cfg, bool dec_fuse, bool dec_w4a8,
                                      int M, int max_decode_batch, bool force_w4a8) {
    return gemma4_is_dense(cfg) && dec_fuse && dec_w4a8 && M <= max_decode_batch && !force_w4a8 &&
           cfg.hidden_size <= 4096 && (cfg.hidden_size % 128) == 0;
}

inline bool gemma4_prune_shared_prefill(const Gemma4Config& cfg, bool prefill_xmx, int M, int max_decode_batch,
                                        int n_taps, bool m_inv) {
    return gemma4_is_e4b(cfg) && prefill_xmx && cfg.num_kv_shared_layers > 0 && M > max_decode_batch &&
           n_taps == 0 && !m_inv;
}

inline bool gemma4_use_e4b_stage2(const Gemma4Config& cfg, bool decode_xmx) {
    return gemma4_is_dense(cfg) && decode_xmx;
}

} // namespace xe2
