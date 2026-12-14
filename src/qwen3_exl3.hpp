// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native zero-conversion EXL3 (mul1) mapping for the Qwen3.5 / Qwen3.8 dense hybrid engine (GDN + full attention).
//
// Pure host C++20 (no Level-Zero), so tests/test_qwen3_exl3_cpu.cpp checks the tensor-name mapping, the geometry gate,
// the super-tile packing of one projection part and the fused-projection column offsets without a GPU.
//
// Upstream layout (turboderp/Qwen3.8-27B-exl3, quantization_config.json "quant_method": "exl3", "codebook": "mul1"):
//   every quantized HF linear <base> is stored as <base>.trellis (int16 [K/16, N/16, 8*bits2]), <base>.suh (fp16 [K]),
//   <base>.svh (fp16 [N]) and <base>.mul1 (int32 scalar); the engine reads suh/svh/trellis and ignores the scalar.
//   Stays plain: embed_tokens.weight (BF16), *norm.weight, conv1d.weight, A_log, dt_bias, linear_attn.in_proj_a and
//   linear_attn.in_proj_b (FP16 [Hv, H]; only their 2*Hv output rows are tiny, so they run as an INT8 VNNI linear).
//   lm_head is EXL3 (`lm_head.*`, head_bits).
//
// The XeBit engine fuses projections; EXL3 keeps one part per HF linear and writes each part into its column range of
// the fused output, so every consumer kernel (conv, qkv-rope, silu_mul) reads the same layout as before.

#include "qwen3_hybrid_layout.hpp"
#include "qwen4_exl3.hpp"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// One HF linear that is a column range of a fused engine projection.
struct Q3Exl3PartSpec {
    std::string base; // tensor base name, e.g. "model.language_model.layers.0.linear_attn.in_proj_qkv"
    int K = 0;        // input width
    int N = 0;        // output width
};

struct Q3Exl3LinearPlan {
    std::vector<Q3Exl3PartSpec> parts;
    int K = 0;        // shared input width of all parts
    int N = 0;        // fused output width (sum of parts)
};

inline Q3Exl3LinearPlan q3_exl3_make_plan(std::initializer_list<Q3Exl3PartSpec> parts) {
    Q3Exl3LinearPlan p;
    for (const auto& s : parts) {
        if (p.parts.empty()) p.K = s.K;
        if (s.K != p.K || s.K <= 0 || s.N <= 0) {
            throw std::runtime_error("Fail-closed: Qwen3 EXL3 fused projection parts disagree on K at " + s.base);
        }
        p.N += s.N;
        p.parts.push_back(s);
    }
    return p;
}

// Plans for one decoder layer. `lp` is the layer prefix, e.g. "model.language_model.layers.3".
struct Q3Exl3LayerPlan {
    bool is_linear = false;
    Q3Exl3LinearPlan in_proj_qkvz; // GDN: [in_proj_qkv | in_proj_z]
    Q3Exl3LinearPlan out_proj;     // GDN: out_proj
    Q3Exl3LinearPlan qkv_gate;     // attention: [q_proj | k_proj | v_proj]
    Q3Exl3LinearPlan o_proj;       // attention: o_proj
    Q3Exl3LinearPlan gate_up;      // MLP: [gate_proj | up_proj]
    Q3Exl3LinearPlan down;         // MLP: down_proj
    std::string in_proj_a;         // plain FP16 [Hv, H]
    std::string in_proj_b;         // plain FP16 [Hv, H]
};

inline Q3Exl3LayerPlan q3_exl3_layer_plan(const std::string& lp, bool is_linear, const Q3Dims& g) {
    Q3Exl3LayerPlan p;
    p.is_linear = is_linear;
    if (is_linear) {
        const std::string la = lp + ".linear_attn.";
        p.in_proj_qkvz = q3_exl3_make_plan({{la + "in_proj_qkv", g.H, g.c_qkv()},
                                            {la + "in_proj_z", g.H, g.hv_d()}});
        p.out_proj = q3_exl3_make_plan({{la + "out_proj", g.hv_d(), g.H}});
        p.in_proj_a = la + "in_proj_a";
        p.in_proj_b = la + "in_proj_b";
    } else {
        const std::string sa = lp + ".self_attn.";
        p.qkv_gate = q3_exl3_make_plan({{sa + "q_proj", g.H, g.Hq * 2 * g.D},
                                        {sa + "k_proj", g.H, g.Hkv * g.D},
                                        {sa + "v_proj", g.H, g.Hkv * g.D}});
        p.o_proj = q3_exl3_make_plan({{sa + "o_proj", g.q_n(), g.H}});
    }
    p.gate_up = q3_exl3_make_plan({{lp + ".mlp.gate_proj", g.H, g.I}, {lp + ".mlp.up_proj", g.H, g.I}});
    p.down = q3_exl3_make_plan({{lp + ".mlp.down_proj", g.I, g.H}});
    return p;
}

// Every EXL3 base of one layer, in a stable order (used by the CPU test and by the load-time presence gate).
inline std::vector<std::string> q3_exl3_layer_bases(const Q3Exl3LayerPlan& p) {
    std::vector<std::string> out;
    for (const Q3Exl3LinearPlan* lin : {&p.in_proj_qkvz, &p.out_proj, &p.qkv_gate, &p.o_proj, &p.gate_up, &p.down}) {
        for (const auto& part : lin->parts) out.push_back(part.base);
    }
    return out;
}

// Geometry the EXL3 kernels need: K and N multiples of 128, and a bitrate the dense kernels were built for.
inline void q3_exl3_check_part_geometry(const Q3Exl3PartSpec& s, int bits2) {
    if (s.K <= 0 || (s.K & 127) != 0 || s.N <= 0 || (s.N & 127) != 0) {
        throw std::runtime_error("Fail-closed: Qwen3 EXL3 projection " + s.base + " needs K and N multiples of 128 (K=" +
                                 std::to_string(s.K) + ", N=" + std::to_string(s.N) + ")");
    }
    if (!exl3_valid_bits2(bits2)) {
        throw std::runtime_error("Fail-closed: Qwen3 EXL3 projection " + s.base + " has unsupported bits2=" +
                                 std::to_string(bits2));
    }
}

// What a host-side packed part holds before upload.
struct Q3Exl3HostPart {
    int bits2 = 0;
    int K = 0;
    int N = 0;
    int col_offset = 0;
    std::vector<uint32_t> w_pack; // [(K/128) * (2*bits2), N] uint32
    std::vector<uint16_t> suh;    // fp16 [K]
    std::vector<uint16_t> svh;    // fp16 [N]
};

// Shape/dtype view of a trellis tensor (so the packer is testable without a safetensors file).
struct Q3Exl3TrellisView {
    const uint16_t* data = nullptr;
    std::vector<int64_t> shape; // [K/16, N/16, 8*bits2]
    bool dtype_i16 = false;
};

// Validates the trellis against the declared geometry and repacks it into the kernel super-tile layout.
inline Q3Exl3HostPart q3_exl3_pack_part(const Exl3Config& cfg, const Q3Exl3PartSpec& spec,
                                        const Q3Exl3TrellisView& tr, std::vector<uint16_t> suh,
                                        std::vector<uint16_t> svh, int col_offset, int num_threads = 0) {
    const Exl3TensorMeta* meta = cfg.find_matrix(spec.base);
    if (!meta) {
        throw std::runtime_error("Fail-closed: EXL3 tensor '" + spec.base + "' missing from quantization_config.json");
    }
    cfg.require_exl3_mul1(spec.base);
    q3_exl3_check_part_geometry(spec, meta->bits2);
    if (!tr.dtype_i16 || tr.shape.size() != 3 || tr.data == nullptr) {
        throw std::runtime_error("Fail-closed: EXL3 trellis shape/dtype for " + spec.base);
    }
    const int64_t k_tiles = tr.shape[0], n_tiles = tr.shape[1], words = tr.shape[2];
    if (k_tiles * 16 != spec.K || n_tiles * 16 != spec.N || words != 8 * meta->bits2) {
        throw std::runtime_error("Fail-closed: EXL3 geometry mismatch for " + spec.base + " (trellis K=" +
                                 std::to_string(k_tiles * 16) + " N=" + std::to_string(n_tiles * 16) + " words=" +
                                 std::to_string(words) + ", expected K=" + std::to_string(spec.K) + " N=" +
                                 std::to_string(spec.N) + " words=" + std::to_string(8 * meta->bits2) + ")");
    }
    if ((int)suh.size() != spec.K || (int)svh.size() != spec.N) {
        throw std::runtime_error("Fail-closed: EXL3 suh/svh length mismatch for " + spec.base);
    }
    Q3Exl3HostPart out;
    out.bits2 = meta->bits2;
    out.K = spec.K;
    out.N = spec.N;
    out.col_offset = col_offset;
    out.suh = std::move(suh);
    out.svh = std::move(svh);
    exl3_pack_supertile(tr.data, spec.K, spec.N, meta->bits2, out.w_pack, num_threads);
    return out;
}

// Column offsets of the parts inside the fused output.
inline std::vector<int> q3_exl3_col_offsets(const Q3Exl3LinearPlan& p) {
    std::vector<int> off;
    int c = 0;
    for (const auto& part : p.parts) {
        off.push_back(c);
        c += part.N;
    }
    return off;
}

// Largest K and largest part N over all dense linears: sizes the shared activation and part-output scratch.
struct Q3Exl3ScratchDims {
    int max_k = 0;
    int max_part_n = 0;
};

inline Q3Exl3ScratchDims q3_exl3_scratch_dims(const Q3Dims& g) {
    Q3Exl3ScratchDims d;
    for (bool lin : {true, false}) {
        const Q3Exl3LayerPlan p = q3_exl3_layer_plan("L", lin, g);
        for (const Q3Exl3LinearPlan* l : {&p.in_proj_qkvz, &p.out_proj, &p.qkv_gate, &p.o_proj, &p.gate_up, &p.down}) {
            for (const auto& part : l->parts) {
                d.max_k = std::max(d.max_k, part.K);
                d.max_part_n = std::max(d.max_part_n, part.N);
            }
        }
    }
    return d;
}

// 64-byte-aligned device bytes of one packed part (weights + suh + svh), for the pre-upload VRAM estimate.
inline size_t q3_exl3_part_device_bytes(int K, int N, int bits2) {
    auto al = [](size_t b) { return (b + 63u) & ~size_t(63); };
    return al(exl3_supertile_words(K, N, bits2) * sizeof(uint32_t)) + al((size_t)K * 2) + al((size_t)N * 2);
}

} // namespace xe2
