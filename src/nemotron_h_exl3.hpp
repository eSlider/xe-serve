// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemotronH EXL3 (exllamav3, mul1 codebook) checkpoint contract. Pure host code shared by the engine
// (src/nemotron_h_model.cpp), the CPU reference (tests/nemotron_h_ref_generate.cpp) and
// tests/test_nemotron_h_exl3_cpu.cpp.
//
// How the engine runs each linear of an exl3_mul1 checkpoint:
//   - dense spine (Mamba in/out_proj, attention q/k/v/o, shared expert up/down): unpacked once at load into the
//     engine's int8_had128 format (exl3_unpack_part_to_i8_had128 with the engine's own Hadamard-128 signs), so the
//     existing W8A16 decode / XMX prefill kernels run them unchanged;
//   - routed experts (relu2: up_proj then down_proj, no gate_proj): native mul1 trellis, stacked per layer
//     [E, (K/128) * 2 * bits2, N], decoded by the exl3_mul1_moe_* kernels of kernels/qwen4_exl3.cl;
//   - lm_head: native mul1 trellis, FP32 logits from exl3_mul1_lmhead_dec_b*.
// The checkpoint pads every width to a multiple of 128. A routed up_proj's padded output columns are removed by
// zeroing their svh (y[n] = svh[n] * ..., so the column is exactly 0), which is what slicing the output does in
// exllamav3; the routed down_proj then reads exactly-zero padded inputs. in_proj's padded rows are never read.
#include "nemotron_h_config.hpp"
#include "qwen4_exl3.hpp"

#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class NhExl3Role : uint8_t { Dense, RoutedUp, RoutedDown, LmHead };

struct NhExl3Linear {
    std::string name;  // module name, e.g. "backbone.layers.0.mixer.in_proj"
    int K = 0;         // logical input width
    int N = 0;         // logical output width
    NhExl3Role role = NhExl3Role::Dense;
};

inline int nh_exl3_pad128(int v) { return (v + 127) / 128 * 128; }

// Every linear of the config, in load order.
inline std::vector<NhExl3Linear> nemotron_h_exl3_linears(const NemotronHConfig& c) {
    std::vector<NhExl3Linear> v;
    const int H = c.hidden_size;
    for (int l = 0; l < c.num_layers; ++l) {
        const std::string m = "backbone.layers." + std::to_string(l) + ".mixer.";
        switch (c.layers[(size_t)l]) {
        case NemotronHLayer::Mamba:
            v.push_back({m + "in_proj", H, c.mamba_in_proj_n(), NhExl3Role::Dense});
            v.push_back({m + "out_proj", c.mamba_inner(), H, NhExl3Role::Dense});
            break;
        case NemotronHLayer::Attention:
            v.push_back({m + "q_proj", H, c.q_dim(), NhExl3Role::Dense});
            v.push_back({m + "k_proj", H, c.kv_dim(), NhExl3Role::Dense});
            v.push_back({m + "v_proj", H, c.kv_dim(), NhExl3Role::Dense});
            v.push_back({m + "o_proj", c.q_dim(), H, NhExl3Role::Dense});
            break;
        case NemotronHLayer::Moe:
            v.push_back({m + "shared_experts.up_proj", H, c.shared_intermediate_size, NhExl3Role::Dense});
            v.push_back({m + "shared_experts.down_proj", c.shared_intermediate_size, H, NhExl3Role::Dense});
            for (int e = 0; e < c.n_routed_experts; ++e) {
                const std::string ep = m + "experts." + std::to_string(e) + ".";
                v.push_back({ep + "up_proj", H, c.moe_intermediate_size, NhExl3Role::RoutedUp});
                v.push_back({ep + "down_proj", c.moe_intermediate_size, H, NhExl3Role::RoutedDown});
            }
            break;
        }
    }
    v.push_back({"lm_head", H, c.vocab_size, NhExl3Role::LmHead});
    return v;
}

// Attaches the per-tensor bitrates of quantization_config.json to the config (c.exl3_bits2). Fails closed on: a
// linear without an exl3 mul1 entry, an exl3 entry that names no linear of this config (an MTP layer, another
// architecture), routed experts of one (layer, projection) at different bitrates or outside the MoE kernel set
// (b4..b12), and an lm_head bitrate without a native FP32 logits kernel (b8, b10, b12, b16).
inline void nemotron_h_attach_exl3(NemotronHConfig& c, const Exl3Config& q) {
    auto fail = [](const std::string& why) -> void { throw std::runtime_error("NemotronH exl3: " + why + " (fail-closed)"); };
    if (c.quant != NemotronHQuant::Exl3Mul1) fail("config is not an exl3 checkpoint");
    c.exl3_bits2.clear();
    std::set<std::string> names;
    std::map<std::string, int> moe_ref;  // "<layer prefix>|up" -> bits2 of expert 0
    for (const NhExl3Linear& lin : nemotron_h_exl3_linears(c)) {
        const Exl3TensorMeta& meta = q.require_exl3_mul1(lin.name);
        names.insert(lin.name);
        c.exl3_bits2[lin.name] = meta.bits2;
        if (lin.role == NhExl3Role::RoutedUp || lin.role == NhExl3Role::RoutedDown) {
            if (!exl3_moe_valid_bits2(meta.bits2)) {
                fail("routed expert '" + lin.name + "' bits2=" + std::to_string(meta.bits2) +
                     " has no EXL3 MoE kernel (supported 2.0..6.0 bpw)");
            }
            const size_t cut = lin.name.find(".experts.");
            const std::string key = lin.name.substr(0, cut) + (lin.role == NhExl3Role::RoutedUp ? "|up" : "|down");
            auto it = moe_ref.find(key);
            if (it == moe_ref.end()) {
                moe_ref[key] = meta.bits2;
            } else if (it->second != meta.bits2) {
                fail("routed experts of " + key + " mix bitrates (" + std::to_string(it->second) + " and " +
                     std::to_string(meta.bits2) + " at '" + lin.name + "'); the stacked expert kernel needs one");
            }
        }
        if (lin.role == NhExl3Role::LmHead && exl3_lmhead_bits2_index(meta.bits2) < 0) {
            fail("lm_head bits2=" + std::to_string(meta.bits2) + " has no native FP32 logits kernel (supported 4, 5, 6, 8 bpw)");
        }
    }
    for (const auto& kv : q.tensors) {
        if (kv.second.is_exl3 && !names.count(kv.first)) {
            fail("quantization_config.json has an exl3 tensor '" + kv.first + "' that is not a linear of this config");
        }
    }
}

// The mul1 marker tensor of every linear holds the codebook multiplier; anything else is another codebook.
inline void nemotron_h_exl3_check_mul1(const std::string& name, const void* data, size_t nbytes) {
    uint32_t v = 0;
    if (nbytes != 4) throw std::runtime_error("NemotronH exl3: '" + name + ".mul1' is not one I32 (fail-closed)");
    std::memcpy(&v, data, 4);
    if (v != kExl3Mul1Const) {
        throw std::runtime_error("NemotronH exl3: '" + name + ".mul1' multiplier " + std::to_string(v) +
                                 " is not the mul1 codebook 0x83DCD12D (fail-closed)");
    }
}

// F16 -> BF16 (round to nearest even) for the router weight, which the engine's BF16 router GEMV reads. The release
// weights are BF16 values stored as F16 by the converter, so the round trip is exact for every normal value; the
// return value counts elements whose value changed (F16 values with more than 8 significant bits).
inline size_t nh_exl3_f16_to_bf16(const uint16_t* src, size_t n, uint16_t* dst) {
    size_t changed = 0;
    for (size_t i = 0; i < n; ++i) {
        const float f = exl3_f16_to_f32(src[i]);
        dst[i] = exl3_f32_to_bf16_rtne(f);
        if (exl3_bf16_to_f32(dst[i]) != f) ++changed;
    }
    return changed;
}

// svh of a padded output: columns [n_real, n_pad) become exactly 0 in every EXL3 kernel epilogue (y = res * svh).
inline void nh_exl3_zero_pad_svh(uint16_t* svh, int n_real, int n_pad) {
    if (n_real < 0 || n_real > n_pad) throw std::runtime_error("NemotronH exl3: svh pad range out of order (fail-closed)");
    for (int n = n_real; n < n_pad; ++n) svh[n] = 0;
}

} // namespace xe2
