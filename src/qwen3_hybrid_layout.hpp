// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Geometry of the Qwen3 hybrid engine that needs no GPU: what one tensor-parallel rank owns, which columns of a fused
// projection and which inputs of an output projection it loads, how a verify batch is dispatched, the KV cache size, how
// many activation bytes one prefill token costs, and the prefill chunk that fits in VRAM. Tested by
// tests/test_qwen3_hybrid_layout_cpu.cpp and tests/test_qwen3_verify_cpu.cpp.
#include "json_mini.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Q3Shard {
    int rank = 0;
    int size = 1;
};

// Model dimensions, global or per rank. The GDN head dimension is fixed at 128 by the compiled kernels.
struct Q3Dims {
    int H = 0;    // hidden size
    int I = 0;    // MLP intermediate size
    int Hq = 0;   // full-attention query heads
    int Hkv = 0;  // full-attention key/value heads
    int D = 256;  // full-attention head dim
    int Hk = 0;   // GDN key heads
    int Hv = 0;   // GDN value heads

    static constexpr int kGdnDim = 128;

    int c_qkv() const { return (2 * Hk + Hv) * kGdnDim; }   // GDN conv channels: q | k | v
    int hv_d() const { return Hv * kGdnDim; }               // GDN value width
    int in_proj_n() const { return c_qkv() + hv_d() + 2 * Hv; } // q | k | v | z | a | b
    int qkv_gate_n() const { return Hq * 2 * D + 2 * Hkv * D; } // per q head: q | gate, then k, then v
    int q_n() const { return Hq * D; }
};

struct Q3Range {
    int begin = 0;
    int count = 0;
    bool operator==(const Q3Range&) const = default;
};

// Match the floor-division row ownership used by the Qwen4 RS/AG kernels.
inline Q3Range q3_rows(int rows, Q3Shard s) {
    const int lo = int(int64_t(rows) * s.rank / s.size);
    return {lo, int(int64_t(rows) * (s.rank + 1) / s.size) - lo};
}

// Balance 16-row VNNI tiles; BF16 also accepts an incomplete last tile.
inline Q3Range q3_vocab_rows(int vocab, Q3Shard s) {
    if (vocab <= 0 || s.size < 1 || s.rank < 0 || s.rank >= s.size)
        throw std::runtime_error("Qwen3: invalid vocab shard");
    const int tiles = (vocab - 1) / 16 + 1;
    if (tiles < s.size) throw std::runtime_error("Qwen3: fewer vocab tiles than TP ranks");
    auto r = q3_rows(tiles, s);
    return {r.begin * 16, int(std::min<int64_t>(int64_t(r.begin + r.count) * 16, vocab)) - r.begin * 16};
}

// Use the small-AR kernels' row dimension for stripes of a wide hidden vector.
// No more than 32 resident workgroups or 32 independent host flag slots.
inline int q3_ar_stripes(int h, int m) {
    int n = 1;
    while (h / n > 2048 && m * n * 2 <= 32 && h % (16 * n) == 0) n *= 2;
    return n;
}

inline int q3_range_total(const std::vector<Q3Range>& ranges) {
    int n = 0;
    for (const auto& r : ranges) n += r.count;
    return n;
}

// What one rank computes. H is replicated, every head count and the MLP width are split evenly.
inline Q3Dims q3_local_dims(const Q3Dims& g, const Q3Shard& s) {
    if (s.size < 1 || s.rank < 0 || s.rank >= s.size) throw std::runtime_error("Qwen3 TP: invalid rank/size");
    if (s.size == 1) return g;
    auto need = [&](int v, const char* what) {
        if (v % s.size != 0)
            throw std::runtime_error(std::string("Qwen3 TP: ") + what + "=" + std::to_string(v) +
                                     " is not divisible by --tp " + std::to_string(s.size));
    };
    need(g.I, "intermediate_size");
    need(g.Hq, "num_attention_heads");
    need(g.Hkv, "num_key_value_heads");
    need(g.Hk, "linear_num_key_heads");
    need(g.Hv, "linear_num_value_heads");
    Q3Dims l = g;
    l.I = g.I / s.size;
    l.Hq = g.Hq / s.size;
    l.Hkv = g.Hkv / s.size;
    l.Hk = g.Hk / s.size;
    l.Hv = g.Hv / s.size;
    // down_proj, GDN out_proj and attention o_proj are split along K. The block Hadamard rotation (64 or 128 wide)
    // only stays local when every rank's K slice starts and ends on a 128 boundary.
    if (l.I % 128 != 0)
        throw std::runtime_error("Qwen3 TP: intermediate_size / --tp = " + std::to_string(l.I) + " is not a multiple of 128");
    return l;
}

// Global output columns of the fused GDN in_proj [q | k | v | z | a | b] that this rank keeps, in its local order.
inline std::vector<Q3Range> q3_gdn_in_proj_cols(const Q3Dims& g, const Q3Dims& l, const Q3Shard& s) {
    const int D = Q3Dims::kGdnDim;
    const int hk0 = s.rank * l.Hk, hv0 = s.rank * l.Hv;
    const int v_base = 2 * g.Hk * D, z_base = g.c_qkv(), a_base = z_base + g.hv_d(), b_base = a_base + g.Hv;
    return {
        {hk0 * D, l.Hk * D},               // q
        {g.Hk * D + hk0 * D, l.Hk * D},    // k
        {v_base + hv0 * D, l.hv_d()},      // v
        {z_base + hv0 * D, l.hv_d()},      // z
        {a_base + hv0, l.Hv},              // a
        {b_base + hv0, l.Hv},              // b
    };
}

// Global output columns of the fused full-attention projection that this rank keeps. Each q head is 2*D wide (query and
// output gate); k and v are laid out per KV head.
inline std::vector<Q3Range> q3_qkv_gate_cols(const Q3Dims& g, const Q3Dims& l, const Q3Shard& s) {
    const int hq0 = s.rank * l.Hq, hkv0 = s.rank * l.Hkv;
    const int k_base = g.Hq * 2 * g.D, v_base = k_base + g.Hkv * g.D;
    return {
        {hq0 * 2 * g.D, l.Hq * 2 * g.D},
        {k_base + hkv0 * g.D, l.Hkv * g.D},
        {v_base + hkv0 * g.D, l.Hkv * g.D},
    };
}

// Global output columns of the fused [gate_proj | up_proj] that this rank keeps.
inline std::vector<Q3Range> q3_gate_up_cols(const Q3Dims& g, const Q3Dims& l, const Q3Shard& s) {
    const int i0 = s.rank * l.I;
    return {{i0, l.I}, {g.I + i0, l.I}};
}

// Global output width of each HF projection fused into one linear, in prefix order. load_fused_linear checks every
// part against these, not only the sum.
inline std::vector<int> q3_gdn_in_proj_parts(const Q3Dims& g) { return {g.c_qkv(), g.hv_d(), g.Hv, g.Hv}; } // qkv|z|a|b
inline std::vector<int> q3_gdn_qkvz_parts(const Q3Dims& g) { return {g.c_qkv(), g.hv_d()}; }
inline std::vector<int> q3_gdn_ab_parts(const Q3Dims& g) { return {g.Hv, g.Hv}; }
inline std::vector<int> q3_qkv_gate_parts(const Q3Dims& g) { return {g.Hq * 2 * g.D, g.Hkv * g.D, g.Hkv * g.D}; }
inline std::vector<int> q3_gate_up_parts(const Q3Dims& g) { return {g.I, g.I}; }

// ---- speculative verify --------------------------------------------------------------------------------------------

// Largest batch the decode-class kernels take in one pass: the committed token plus 15 drafts.
constexpr int kQ3MaxVerifyRows = 16;

// How one [M, K] -> [M, N] projection is dispatched.
enum class Q3Gemm {
    SimtPerRow, // FP32 SIMT decode kernel: M == 1, or a K too wide for the INT32 DPAS accumulator
    DpasA16,    // XMX, each activation row as two INT8 digit rows: one pass over the weights for the whole batch
    DpasA8,     // XMX, INT8 activations: prefill, and the --verify-w4a8 arm
};

struct Q3LinearPlan {
    Q3Gemm kind = Q3Gemm::SimtPerRow;
    int tile_rows = 0; // DPAS tile height: 8, 16, 32, 64 or 128 (0 for SimtPerRow)
    int rows = 0;      // activation rows the GEMM reads: 2*M for DpasA16, else M
};

// decode_batch is the widest M that counts as decode or verify (the 128-GRF split-K kernels, tiles up to 32 rows).
inline Q3LinearPlan q3_plan_linear(int M, int bits, int K, int decode_batch, bool verify_a8, bool dpas_m1) {
    // Worst-case accumulator magnitude per input: 128*128 for unpacked 4-bit weights, half that for 3-bit.
    const bool dpas_safe = (int64_t)K * (bits == 3 ? 8192 : 16384) <= (int64_t)INT32_MAX;
    if ((M == 1 && !dpas_m1) || !dpas_safe) return {Q3Gemm::SimtPerRow, 0, M};
    const bool a16 = M <= decode_batch && !verify_a8;
    const int rows = a16 ? 2 * M : M;
    int tile = 8;
    while (tile < rows && tile < 128) tile *= 2;
    return {a16 ? Q3Gemm::DpasA16 : Q3Gemm::DpasA8, tile, rows};
}

// Narrow-N / tall-K split-K=8 WG_N=1 DPAS schedule for decode/verify tiles (m8/m16/m32):
// bit-identical to sk4 (exact integer DPAS accumulation), doubling WG count and K-parallelism for N <= 6144.
// XeBit4 loops over 64-K blocks (K >> 6 >= 8 => K >= 512); XeBit3 loops over 128-K blocks (K >> 7 >= 8 => K >= 1024).
// Two 8-bit linear formats share bits == 8 and differ only in their input rotation:
//   Vnni   (had_block 0):   unrotated INT8 VNNI (MTP layer loaded from BF16, EXL3 in_proj_a/b), activations
//                           quantized per row;
//   Had128 (had_block 128): int8_had128 checkpoint weights, activations go through sign flip + FWHT128 first.
// Any other combination has no kernel path and is refused.
enum class Q3I8Kind { None, Vnni, Had128 };

inline Q3I8Kind q3_i8_kind(int bits, int had_block) {
    if (bits != 8) return Q3I8Kind::None;
    if (had_block == 0) return Q3I8Kind::Vnni;
    if (had_block == 128) return Q3I8Kind::Had128;
    throw std::runtime_error("Fail-closed: 8-bit linear with had_block=" + std::to_string(had_block) +
                             " (require 0 for unrotated VNNI or 128 for int8_had128)");
}

inline bool q3_use_sk8_wgn1(int N, int K, int bits) {
    if (N <= 0 || N > 6144) return false;
    return (bits == 3) ? ((K >> 7) >= 8) : ((K >> 6) >= 8);
}

struct Q3QuantHeader {
    std::string quant_method;
    std::string layout;
    std::string format_version;
    std::string xebit_tier;
    int default_bits = 4;
    int default_had_block = 128;
    uint64_t had_seed = 101;
    bool require_sign_sha = false;
};

// Fail-closed validation of Qwen3Hybrid config.json quantization_config with clear actionable diagnostics
// (never leaks raw "JSON missing key: layout" on upstream FP8 / AWQ / GPTQ / BF16 checkpoints).
inline Q3QuantHeader q3_validate_quant_config(const JsonVal& root) {
    if (!root.has("quantization_config") || root.at("quantization_config").type != JsonVal::Object) {
        throw std::runtime_error(
            "Missing quantization_config in config.json (fail-closed). "
            "xe-serve Qwen3Hybrid runs XeBit4 / XeBit3.6m / XeBit3 checkpoints; "
            "for raw BF16 or GGUF checkpoints, quantize to XeBit first or use vLLM / llama.cpp.");
    }
    const auto& qc = root.at("quantization_config");
    if (!qc.has("quant_method") || qc.at("quant_method").type != JsonVal::String) {
        throw std::runtime_error(
            "Invalid quantization_config: missing string key 'quant_method' (fail-closed). "
            "xe-serve Qwen3Hybrid requires an XeBit4 / XeBit3.6m / XeBit3 checkpoint.");
    }
    const std::string qm = qc.at("quant_method").as_str();
    if (!qc.has("layout") || qc.at("layout").type != JsonVal::String) {
        throw std::runtime_error(
            "Unsupported quantization_config (quant_method='" + qm +
            "', missing required 'layout' key — fail-closed). "
            "This appears to be a non-XeBit checkpoint (e.g. upstream FP8 / AWQ / GPTQ / compressed-tensors). "
            "xe-serve Qwen3Hybrid requires an XeBit4 (layout='xe2_dpas_native_v1'), "
            "XeBit3 (layout='xebit3_g16_v1'), XeBitMixed (layout='xebit_mixed_v1'), "
            "or XeBit8.6 (layout='int8_had128_v1') checkpoint; "
            "quantize to XeBit first or use vLLM / llama.cpp.");
    }
    const std::string layout = qc.at("layout").as_str();
    const std::string fv = (qc.has("format_version") && qc.at("format_version").type == JsonVal::String)
                               ? qc.at("format_version").as_str()
                               : "";
    Q3QuantHeader out;
    out.quant_method = qm;
    out.layout = layout;
    out.format_version = fv;
    if (layout == "xe2_dpas_native_v1" && (qm == "hf_int4_g16" || qm == "xebit4" || qm == "xebit")) {
        out.default_bits = 4;
        out.xebit_tier = qc.has("xebit_tier") ? qc.at("xebit_tier").as_str() : "XeBit4";
        out.require_sign_sha = (fv == "hf_int4_g16/2");
    } else if (layout == "xebit3_g16_v1" && (qm == "xebit3" || qm == "xebit")) {
        out.default_bits = 3;
        out.xebit_tier = qc.has("xebit_tier") ? qc.at("xebit_tier").as_str() : "XeBit3";
        out.require_sign_sha = true;
    } else if (layout == "xebit_mixed_v1" && qm == "xebit") {
        out.default_bits = 0; // must come from quantized_modules[mod].bits (3, 4, or 8)
        out.xebit_tier = qc.has("xebit_tier") ? qc.at("xebit_tier").as_str() : "XeBitMixed";
        out.require_sign_sha = true;
    } else if (layout == "int8_had128_v1" && (qm == "int8_had128" || qm == "xebit")) {
        out.default_bits = 8;
        out.xebit_tier = qc.has("xebit_tier") ? qc.at("xebit_tier").as_str() : "XeBit8.6";
        out.require_sign_sha = true;
    } else {
        throw std::runtime_error("Unsupported quant_method/layout (fail-closed): " + qm + " / " + layout);
    }
    const bool has_gs = qc.has("group_size") && qc.at("group_size").is_integral_number();
    const int64_t qc_gs = has_gs ? qc.at("group_size").as_int() : -1;
    const int64_t want_gs = (out.default_bits == 8) ? 0 : 16;
    if (!has_gs || qc_gs != want_gs) {
        throw std::runtime_error(
            "Unsupported or missing group_size in quantization_config (require 0 for int8_had128_v1, 16 otherwise)");
    }
    if (!qc.has("rotation") || qc.at("rotation").type != JsonVal::String) {
        throw std::runtime_error("Missing rotation in quantization_config (require Had128NoPerm or HadAutoNoPerm)");
    }
    const std::string rot = qc.at("rotation").as_str();
    if (rot != "Had128NoPerm" && rot != "HadAutoNoPerm") {
        throw std::runtime_error("Unsupported rotation (require Had128NoPerm or HadAutoNoPerm): " + rot);
    }
    if (out.require_sign_sha && !qc.has("sign_sha256_by_k")) {
        throw std::runtime_error("Fail-closed: format " + fv + " requires sign_sha256_by_k");
    }
    if (qc.has("hadamard_block")) {
        if (fv == "hf_int4_g16/2") {
            throw std::runtime_error("Fail-closed: hf_int4_g16/2 must use per-module had_block, not legacy hadamard_block");
        }
        out.default_had_block = (int)qc.at("hadamard_block").as_int();
        if (out.default_had_block != 128 && out.default_had_block != 64) {
            throw std::runtime_error("Unsupported hadamard_block (require 128 or 64)");
        }
    }
    out.had_seed = qc.has("had_seed") ? (uint64_t)qc.at("had_seed").as_int(101) : 101ULL;
    return out;
}

// ---- full-attention KV cache ---------------------------------------------------------------------------------------

enum class Q3KvQuant { Bf16, Int8 };

// Device bytes of one (position, KV head) row of K (or of V): the row itself and its scale.
struct Q3KvRowBytes {
    size_t data = 0;
    size_t scale = 0;
};
inline Q3KvRowBytes q3_kv_row_bytes(Q3KvQuant quant, int head_dim) {
    if (quant == Q3KvQuant::Int8) return {(size_t)head_dim, sizeof(float)};
    return {(size_t)head_dim * 2, 0};
}

// The XMX prefill attention reads the key cache in tiles of positions, so the length is rounded up.
inline size_t q3_kv_rows(int max_seq) { return ((size_t)max_seq + 63) & ~(size_t)63; }

// K, V and their scales for one full-attention layer.
inline size_t q3_kv_layer_bytes(Q3KvQuant quant, const Q3Dims& l, int max_seq) {
    const Q3KvRowBytes row = q3_kv_row_bytes(quant, l.D);
    return 2 * q3_kv_rows(max_seq) * (size_t)l.Hkv * (row.data + row.scale);
}

// Split-KV attention records one graph per position bucket. The attention kernel takes each row's split count from its
// own position and clamps it to the graph's count, so a bucket must offer at least that many for every position in it:
// otherwise a verify row and the same token decoded serially would sum in a different order. The BF16 kernel
// (attn_gqa_bf16_d256) and the INT8 one (qwen4_attn_gqa_i8_d256) have different tables.
constexpr int kQ3SplitBuckets = 6;
inline int q3_split_bucket(int pos) {
    return (pos < 128) ? 0 : ((pos < 2048) ? 1 : ((pos < 8192) ? 2 : ((pos < 32768) ? 3 : ((pos < 65536) ? 4 : 5))));
}
inline int q3_bucket_splits(Q3KvQuant quant, int bucket) {
    constexpr int bf16[kQ3SplitBuckets] = {1, 8, 16, 32, 64, 128};
    constexpr int int8[kQ3SplitBuckets] = {4, 16, 16, 32, 64, 128};
    return quant == Q3KvQuant::Int8 ? int8[bucket] : bf16[bucket];
}

// ---- prefill chunk -------------------------------------------------------------------------------------------------

constexpr int kQ3MinAutoChunk = 128;
constexpr int kQ3MaxAutoChunk = 2048;
constexpr int kQ3MaxChunk = 4096;

// Rows per sub-range of the chunked GDN prefill: a multiple of 64 (the WY chunk length), at most the batch.
// Returns 0 when the batch is too small for the chunked path.
inline int q3_wy_sub_rows(int max_batch, int requested) {
    if (max_batch < 64) return 0;
    const int want = requested > 0 ? requested : 512;
    return std::max(64, (std::min(want, max_batch) / 64) * 64);
}

// Device bytes of the activation scratch that grows with the prefill chunk. Buffers that never live at the same time
// share one allocation: the three wide projection outputs, and the GDN output with the attention output.
struct Q3ScratchPerRow {
    size_t hidden = 0, norm = 0, proj = 0, ab = 0, q = 0, gate = 0, attn_out = 0, o_out = 0, mlp_act = 0, mlp_out = 0;
    size_t xi8 = 0, ids = 0;
    size_t total() const {
        return hidden + norm + proj + ab + q + gate + attn_out + o_out + mlp_act + mlp_out + xi8 + ids;
    }
};

inline Q3ScratchPerRow q3_scratch_per_row(const Q3Dims& l) {
    Q3ScratchPerRow r;
    const size_t bf16 = 2;
    r.hidden = (size_t)l.H * bf16;
    r.norm = (size_t)l.H * bf16;
    r.proj = (size_t)std::max({l.in_proj_n(), l.qkv_gate_n(), 2 * l.I}) * bf16;
    r.ab = (size_t)2 * l.Hv * bf16;
    r.q = (size_t)l.q_n() * bf16;
    r.gate = (size_t)l.q_n() * bf16;
    r.attn_out = (size_t)std::max(l.q_n(), l.hv_d()) * bf16;
    r.o_out = (size_t)l.H * bf16;
    r.mlp_act = (size_t)l.I * bf16;
    r.mlp_out = (size_t)l.H * bf16;
    r.xi8 = (size_t)std::max({l.H, l.I, l.hv_d(), l.q_n()});
    r.ids = 2 * sizeof(int32_t) + sizeof(float);
    return r;
}

// The largest chunk whose scratch fits. requested > 0 is honoured as given (the VRAM budget check then decides);
// requested == 0 picks a power of two in [128, 2048]. free_bytes == 0 means the device did not report its memory.
inline int q3_pick_prefill_chunk(int requested, size_t per_row_bytes, uint64_t free_bytes) {
    if (requested < 0 || requested > kQ3MaxChunk)
        throw std::runtime_error("Qwen3 hybrid --prefill-chunk must be in [1, " + std::to_string(kQ3MaxChunk) + "], got " +
                                 std::to_string(requested));
    if (requested > 0) return requested;
    if (free_bytes == 0) return 512;
    for (int c = kQ3MaxAutoChunk; c > kQ3MinAutoChunk; c /= 2) {
        if ((uint64_t)per_row_bytes * (uint64_t)c <= free_bytes) return c;
    }
    return kQ3MinAutoChunk;
}

// ---- speculative decode & MTP geometry ----------------------------------------------------------------------------

// Validates Qwen3.5/3.8 native MTP layer geometry (one full-attention block on Rank 0).
inline void q3_validate_mtp_geometry(const Q3Dims& g, int rotary_dim, bool attn_output_gate) {
    if (g.H <= 0 || (g.H % 128) != 0)
        throw std::runtime_error("Qwen3 MTP: hidden_size must be a positive multiple of 128");
    if (g.I <= 0 || (g.I % 128) != 0)
        throw std::runtime_error("Qwen3 MTP: intermediate_size must be a positive multiple of 128");
    if (g.D != 256 || rotary_dim != 64 || !attn_output_gate)
        throw std::runtime_error("Qwen3 MTP: requires head_dim=256, rotary_dim=64, attn_output_gate=true");
    if (g.Hq <= 0 || g.Hkv <= 0 || (g.Hq % g.Hkv) != 0 || (g.Hq / g.Hkv) > 16)
        throw std::runtime_error("Qwen3 MTP: invalid attention head counts");
    if ((g.q_n() % 64) != 0 || (g.qkv_gate_n() % 16) != 0)
        throw std::runtime_error("Qwen3 MTP: projection widths must align to 64/16");
}

// Overload used when validating an external MTP sidecar config against loaded target dims.
inline bool q3_validate_mtp_geometry(const Q3Dims& target, int h, int i, int hq, int hkv, int d, int n_layers) {
    return n_layers >= 1 && h == target.H && i == target.I &&
           hq == target.Hq && hkv == target.Hkv && d == target.D &&
           h > 0 && (h % 128) == 0 && i > 0 && (i % 128) == 0 &&
           hq > 0 && hkv > 0 && (hq % hkv) == 0 && d == 256;
}

// Column slices of mtp.fc.weight [H, 2*H] corresponding to [inputs_embeds | hidden_states].
inline std::pair<Q3Range, Q3Range> q3_split_fc_col_ranges(int H) {
    if (H <= 0 || (H % 128) != 0)
        throw std::runtime_error("Qwen3 MTP: hidden_size must be a positive multiple of 128");
    return {{0, H}, {H, H}};
}

// Device weight bytes for the Rank-0 Qwen3 MTP layer (all linears quantized to INT8 VNNI, or BF16).
inline size_t q3_mtp_weight_bytes(const Q3Dims& g, bool int8_quantized) {
    const size_t H = (size_t)g.H;
    const size_t I = (size_t)g.I;
    const size_t D = (size_t)g.D;
    const size_t qkvg = (size_t)g.qkv_gate_n();
    const size_t qn = (size_t)g.q_n();
    const size_t norm_elems = 5 * H + 2 * D;
    const size_t lin_elems = 2 * H * H + qkvg * H + H * qn + 2 * I * H + H * I;
    const size_t scale_bytes = int8_quantized ? (2 * H + qkvg + H + 2 * I + H) * sizeof(float) : 0;
    return norm_elems * 2 + lin_elems * (int8_quantized ? 1 : 2) + scale_bytes;
}

// Device KV cache bytes for the Rank-0 Qwen3 MTP full-attention layer.
inline size_t q3_mtp_kv_bytes(const Q3Dims& g, int max_seq) {
    const size_t kv_rows = ((size_t)std::max(1, max_seq) + 63) & ~(size_t)63;
    return 2ULL * kv_rows * (size_t)g.Hkv * (size_t)g.D * sizeof(uint16_t);
}

inline bool q3_commit_span_valid(int pos0, int n_commit, int max_decode_batch, int max_seq) {
    return pos0 >= 0 && n_commit >= 1 && n_commit <= max_decode_batch && pos0 + n_commit <= max_seq;
}

inline int q3_dflash_splits(int anchor_pos, int sliding_window, int K = 7, int max_splits = 32) {
    const int max_keys = std::min(std::max(0, anchor_pos), std::max(1, sliding_window) - 1) + 1 + std::max(1, K);
    int s = (max_keys <= 128) ? 1 : ((max_keys <= 512) ? 8 : ((max_keys <= 1536) ? 16 : 32));
    return std::clamp(s, 1, std::max(1, max_splits));
}

} // namespace xe2
