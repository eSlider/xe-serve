// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// W8A16 INT8 tensor contract for the Qwen4-35B-A3B XeBit tiers above XeBit4 (docs/QUANTIZATION-TIERS.md):
//   XeBit4.9 Standard  int8_had128 dense + shared expert, XeBit4 routed experts
//   XeBit5.5 High      int8 dense + shared expert, XeBit4 gate_up + int8_g128 expert down_proj
//   XeBit6.2 Ultra     int8 dense + shared expert, XeBit4 gate_up + int8_g128 expert down_proj (all 40 layers)
//   XeBit8.3 Max       int8_g128 everywhere
// Host-only and Level-Zero-free on purpose: tests/test_i8_tiers_and_prefix.cpp runs the same tag validation,
// config declaration, TP slicing and reference math that src/qwen4_model.cpp loads with.

#include "json_mini.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {
namespace i8tiers {

// ---------------------------------------------------------------------------
// Storage contract (fail closed: the format is declared, never read off a shape)
//
// A module stored in a W8A16 INT8 tier ships exactly two tensors and nothing else:
//   <module>.i8_weight : I8  [N, K] row-major (routed experts: [E, N, K])
//   <module>.i8_scale  : F32 [N, K/128] for int8_g128, F32 [N] for int8_had128
//                        (routed experts: F32 [E, N, K/128], int8_g128 only)
// int8_g128:   y[m][n] = sum_g s[n][g] * sum_{k in g} x[m][k] * w[n][k]   (g = 128-wide K groups)
// int8_had128: one symmetric scale per row; the cutter stores w'[n] = FWHT128(signs * w[n]) per
//              128-block and the engine feeds FWHT128(signs * x) (signs_by_k_) into the same dot product.
// ---------------------------------------------------------------------------
inline constexpr int kGroup = 128;    // K per int8_g128 scale, and the FWHT block of int8_had128
inline constexpr int kHadBlock = 128;
inline constexpr int kColTile = 16;   // every INT8 kernel tiles N in 16-column blocks

struct Meta {
    int group_size = 0; // 128 = int8_g128, 0 = per-row scale
    int had_block = 0;  // 128 = int8_had128 (weights FWHT-128 rotated), 0 = not rotated

    bool same(const Meta& o) const { return group_size == o.group_size && had_block == o.had_block; }
};

inline bool i8_is_g128(const Meta& m) { return m.group_size == kGroup && m.had_block == 0; }
inline bool i8_is_had128(const Meta& m) { return m.group_size == 0 && m.had_block == kHadBlock; }
inline bool i8_is_known(const Meta& m) { return i8_is_g128(m) || i8_is_had128(m); }

inline std::string i8_describe(const Meta& m) {
    if (i8_is_g128(m)) return "int8_g128";
    if (i8_is_had128(m)) return "int8_had128";
    return "unsupported (group_size=" + std::to_string(m.group_size) +
           ", had_block=" + std::to_string(m.had_block) + ")";
}

inline std::string i8_shape_str(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "]";
}

inline bool i8_shape_is(const std::vector<int64_t>& shape, const std::vector<int64_t>& want) {
    return shape == want;
}

inline int64_t i8_numel(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t nbytes = 0;
};

// Shapes a full INT8 module must have for its tier and geometry (i8_weight, then i8_scale).
inline void i8_expected_shapes(const Meta& meta, bool is_moe, int E, int K, int N,
                               std::vector<int64_t>& w_exp, std::vector<int64_t>& s_exp) {
    const int64_t G = K / kGroup;
    w_exp = is_moe ? std::vector<int64_t>{E, N, K} : std::vector<int64_t>{N, K};
    if (is_moe)                s_exp = {E, N, G};
    else if (i8_is_g128(meta)) s_exp = {N, G};
    else                       s_exp.assign(1, N); // Avoid GCC 12's -Warray-bounds on a one-element initializer list.
}

// Full-tensor check of one module against the tier config.json declares for it and the geometry the
// engine drives it with. Returns "" when consistent, else the fail-closed reason.
inline std::string i8_validate_module(const Meta& meta, const TensorInfo& w, const TensorInfo& s,
                                      bool is_moe, int E, int K, int N) {
    if (!i8_is_known(meta)) return "declares an unsupported INT8 tier: " + i8_describe(meta);
    if (is_moe && !i8_is_g128(meta)) {
        return "routed experts support int8_g128 only (declared " + i8_describe(meta) + ")";
    }
    if (K <= 0 || K % kGroup != 0) return "K=" + std::to_string(K) + " is not a positive multiple of 128";
    if (N <= 0 || N % kColTile != 0) return "N=" + std::to_string(N) + " is not a positive multiple of 16";
    if (is_moe && E <= 0) return "E must be positive (got " + std::to_string(E) + ")";
    std::vector<int64_t> w_exp, s_exp;
    i8_expected_shapes(meta, is_moe, E, K, N, w_exp, s_exp);
    if (w.dtype != "I8") return "i8_weight dtype must be I8 (got " + w.dtype + ")";
    if (!i8_shape_is(w.shape, w_exp)) {
        return "i8_weight shape must be " + i8_shape_str(w_exp) + " (got " + i8_shape_str(w.shape) + ")";
    }
    if (s.dtype != "F32") return "i8_scale dtype must be F32 (got " + s.dtype + ")";
    if (!i8_shape_is(s.shape, s_exp)) {
        return "i8_scale shape must be " + i8_shape_str(s_exp) + " for " + i8_describe(meta) +
               " (got " + i8_shape_str(s.shape) + ")";
    }
    if (w.nbytes != (size_t)i8_numel(w_exp)) return "i8_weight byte count does not match its shape";
    if (s.nbytes != (size_t)i8_numel(s_exp) * sizeof(float)) return "i8_scale byte count does not match its shape";
    return "";
}

// ---------------------------------------------------------------------------
// config.json declaration. Hadamard rotation cannot be read off a tensor (a per-row scale looks the
// same with and without it), so every i8_weight module needs one of:
//   quantization_config.int8 = { "group_size": 128|0, "had_block": 128|0 }        (checkpoint-wide default)
//   quantization_config.quantized_modules["<module>"] = { "bits": 8, "group_size": .., "had_block": .. }
// ---------------------------------------------------------------------------
class I8TierTable {
public:
    // `qc` is config.json's quantization_config (any non-object value: no INT8 declared at all).
    static I8TierTable from_config(const JsonVal& qc) {
        I8TierTable t;
        if (qc.type != JsonVal::Object) return t;
        if (qc.has("int8")) {
            const JsonVal& d = qc.at("int8");
            if (d.type != JsonVal::Object) {
                throw std::runtime_error("Fail-closed: quantization_config.int8 must be an object {group_size, had_block}");
            }
            t.default_ = parse_meta(d, "quantization_config.int8");
            t.has_default_ = true;
        }
        if (qc.has("quantized_modules")) {
            const JsonVal& qm = qc.at("quantized_modules");
            if (qm.type != JsonVal::Object) {
                throw std::runtime_error("Fail-closed: quantization_config.quantized_modules must be an object");
            }
            for (const auto& kv : qm.obj) {
                const std::string where = "quantization_config.quantized_modules[\"" + kv.first + "\"]";
                if (kv.second.type != JsonVal::Object) {
                    throw std::runtime_error("Fail-closed: " + where + " must be an object");
                }
                // XeBit3 / XeBit4 modules list no bits here (Qwen4 reads them off q_pack), or 3|4 like Qwen3: not INT8.
                if (!kv.second.has("bits")) continue;
                const JsonVal& b = kv.second.at("bits");
                if (b.type != JsonVal::Number) throw std::runtime_error("Fail-closed: " + where + " needs an integer \"bits\"");
                if (b.i64 == 8) {
                    t.modules_[kv.first] = parse_meta(kv.second, where);
                } else {
                    // Kept so a module that ships .i8_weight against a 3/4-bit declaration fails with its cause.
                    t.modules_.erase(kv.first);
                    t.other_bits_[kv.first] = b.i64;
                }
            }
        }
        return t;
    }

    // The tier of a module that carries .i8_weight. Throws when config.json does not declare it.
    Meta resolve(const std::string& module) const {
        const auto it = modules_.find(module);
        if (it != modules_.end()) return it->second;
        const auto other = other_bits_.find(module);
        if (other != other_bits_.end()) {
            throw std::runtime_error("Fail-closed: " + module + " carries .i8_weight but config.json declares bits=" +
                                     std::to_string(other->second) + " for it");
        }
        if (has_default_) return default_;
        throw std::runtime_error(
            "Fail-closed: " + module + " carries .i8_weight but config.json does not declare its INT8 tier: set "
            "quantization_config.quantized_modules[\"" + module + "\"] = {\"bits\": 8, \"group_size\": .., \"had_block\": ..} "
            "(int8_g128 = 128/0, int8_had128 = 0/128) or a checkpoint-wide quantization_config.int8 default");
    }

    bool has_module(const std::string& module) const { return modules_.count(module) > 0; }
    bool has_default() const { return has_default_; }

private:
    static Meta parse_meta(const JsonVal& o, const std::string& where) {
        const auto rd = [&](const char* key) -> int {
            if (!o.has(key) || o.at(key).type != JsonVal::Number) {
                throw std::runtime_error("Fail-closed: " + where + " needs an integer \"" + key + "\"");
            }
            const int64_t v = o.at(key).i64;
            if (v < 0 || v > 4096) throw std::runtime_error("Fail-closed: " + where + "." + key + " is out of range");
            return (int)v;
        };
        Meta m;
        m.group_size = rd("group_size");
        m.had_block = rd("had_block");
        if (!i8_is_known(m)) {
            throw std::runtime_error("Fail-closed: " + where + " declares an unsupported INT8 tier (" + i8_describe(m) +
                                     "); need group_size 128 / had_block 0 (int8_g128) or group_size 0 / had_block 128 (int8_had128)");
        }
        return m;
    }

    Meta default_;
    bool has_default_ = false;
    std::map<std::string, Meta> modules_;
    std::map<std::string, int64_t> other_bits_;
};

// ---------------------------------------------------------------------------
// VNNI tile order of the W8A16 decode/prefill kernels: [N, K] row-major INT8 -> [N/16, K/32, 8, 16] uint32, so one
// intel_sub_group_block_read8 gives lane c the eight 4-byte K groups of column nb * 16 + c (DPAS B operand).
// ---------------------------------------------------------------------------
inline std::vector<uint32_t> i8_pack_vnni(const int8_t* src, int N, int K) {
    if ((N & 15) != 0 || (K & 31) != 0) {
        throw std::runtime_error("i8_pack_vnni requires N % 16 == 0 and K % 32 == 0");
    }
    const int nb_tot = N >> 4, kb_tot = K >> 5;
    std::vector<uint32_t> dst((size_t)nb_tot * kb_tot * 128);
    for (int nb = 0; nb < nb_tot; ++nb) {
        for (int kb = 0; kb < kb_tot; ++kb) {
            uint32_t* out = dst.data() + ((size_t)nb * kb_tot + kb) * 128;
            for (int c = 0; c < 16; ++c) {
                for (int r = 0; r < 8; ++r) {
                    std::memcpy(&out[r * 16 + c], src + (size_t)(nb * 16 + c) * K + kb * 32 + 4 * r, 4);
                }
            }
        }
    }
    return dst;
}

// DG2/Xe1 SG8 VNNI tile order: [N/8, K/32, 8, 8] uint32 so one SG8
// intel_sub_group_block_read8 returns all 8 K-quads (32 INT8) of an 8-column
// tile (lane c, component r = out[r*8+c]). Same byte count as i8_pack_vnni.
inline std::vector<uint32_t> i8_pack_vnni_sg8(const int8_t* src, int N, int K) {
    if ((N & 7) != 0 || (K & 31) != 0) {
        throw std::runtime_error("i8_pack_vnni_sg8 requires N % 8 == 0 and K % 32 == 0");
    }
    const int nb_tot = N >> 3, kb_tot = K >> 5;
    std::vector<uint32_t> dst((size_t)nb_tot * kb_tot * 64);
    for (int nb = 0; nb < nb_tot; ++nb) {
        for (int kb = 0; kb < kb_tot; ++kb) {
            uint32_t* out = dst.data() + ((size_t)nb * kb_tot + kb) * 64;
            for (int c = 0; c < 8; ++c) {
                for (int r = 0; r < 8; ++r) {
                    std::memcpy(&out[r * 8 + c], src + (size_t)(nb * 8 + c) * K + kb * 32 + 4 * r, 4);
                }
            }
        }
    }
    return dst;
}

// ---------------------------------------------------------------------------
// K-split count of the W8A16 decode GEMV qwen4_i8_row_decode_pf. It is a function of (N, K) only, never
// of M, so serial decode (M = 1) and speculative verify (M = 2..8) run the same DPAS chains and the same
// SLM reduction tree (greedy ndiff = 0).
//   N >= kDecWideN (when wide_ks1): KS = 1, the arithmetic of qwen4_i8_row_decode_nosplit.
//   otherwise: ks_narrow when K / 64 >= ks_narrow (ks_narrow = 8 is the arithmetic of
//   qwen4_i8_row_decode), else 4 when K / 64 >= 4, else 2.
// ---------------------------------------------------------------------------
inline constexpr int kDecWideN = 4096;
inline int i8_dec_pf_ks(int N, int K, int ks_narrow, bool wide_ks1) {
    if (wide_ks1 && N >= kDecWideN) return 1;
    const int t_tot = K / 64;
    if (t_tot >= ks_narrow) return ks_narrow;
    return t_tot >= 4 ? 4 : 2;
}

// ---------------------------------------------------------------------------
// TP sharding. Every helper copies one rank's shard out of the full host tensor; the kernels then
// read the shard as a standalone matrix, so dequant(shard) == the matching slice of dequant(full)
// by construction (tests/test_i8_tiers_and_prefix.cpp asserts it).
// ---------------------------------------------------------------------------
inline int i8_shard_len(int full, int tp_size) {
    if (tp_size <= 0 || full <= 0 || full % tp_size != 0) {
        throw std::runtime_error("Fail-closed: cannot split " + std::to_string(full) + " rows over tp=" +
                                 std::to_string(tp_size));
    }
    return full / tp_size;
}

// Rows [row0, row0 + nrows) of a row-major [rows, width] matrix (column-parallel shard). The leading
// axis of i8_weight and of both i8_scale layouts is N, so it serves weights and scales alike.
template <typename T>
inline void i8_copy_rows(const T* src, int rows, int width, int row0, int nrows, T* dst) {
    if (rows <= 0 || width <= 0 || nrows <= 0 || row0 < 0 || row0 + nrows > rows) {
        throw std::runtime_error("Fail-closed: INT8 row slice [" + std::to_string(row0) + ", +" +
                                 std::to_string(nrows) + ") is out of bounds for " + std::to_string(rows) + " rows");
    }
    std::memcpy(dst, src + (size_t)row0 * width, (size_t)nrows * width * sizeof(T));
}

// Column-parallel gate|up shard of a fused [rows = 2 * i_full, width] matrix: rank r keeps
// gate rows [r * i_loc, +i_loc) then up rows [i_full + r * i_loc, +i_loc), which is the gate|up
// order the SiLU*up consumers index.
template <typename T>
inline void i8_copy_gate_up_rows(const T* src, int rows, int i_full, int i_loc, int rank, int width, T* dst) {
    if (rank < 0 || i_loc <= 0 || rows != 2 * i_full || i_full % i_loc != 0 || i_full / i_loc <= rank) {
        throw std::runtime_error("Fail-closed: INT8 gate|up shard is inconsistent (rows=" + std::to_string(rows) +
                                 ", i_full=" + std::to_string(i_full) + ", i_loc=" + std::to_string(i_loc) +
                                 ", rank=" + std::to_string(rank) + ")");
    }
    i8_copy_rows(src, rows, width, rank * i_loc, i_loc, dst);
    i8_copy_rows(src, rows, width, i_full + rank * i_loc, i_loc, dst + (size_t)i_loc * width);
}

// Row-parallel K shard of an [n, full_k] INT8 matrix: columns [k0, k0 + k_len), k0 / k_len 128-aligned
// so every int8_g128 group (and every int8_had128 FWHT block) stays whole.
inline void i8_copy_k_slice_i8(const int8_t* src, int n, int full_k, int k0, int k_len, int8_t* dst) {
    if (n <= 0 || k0 < 0 || k_len <= 0 || k0 % kGroup != 0 || k_len % kGroup != 0 || k0 + k_len > full_k) {
        throw std::runtime_error("Fail-closed: INT8 K slice [" + std::to_string(k0) + ", +" + std::to_string(k_len) +
                                 ") must be 128-aligned inside K=" + std::to_string(full_k));
    }
    for (int r = 0; r < n; ++r) {
        std::memcpy(dst + (size_t)r * k_len, src + (size_t)r * full_k + k0, (size_t)k_len);
    }
}

// The same K shard of its [n, full_k / 128] int8_g128 scales: scale columns [k0 / 128, +k_len / 128).
inline void i8_copy_k_slice_scale(const float* src, int n, int full_k, int k0, int k_len, float* dst) {
    const int g0 = k0 / kGroup, g_len = k_len / kGroup;
    if (n <= 0 || full_k % kGroup != 0 || g0 < 0 || g_len <= 0 || g0 + g_len > full_k / kGroup) {
        throw std::runtime_error("Fail-closed: INT8 scale K slice is out of bounds for K=" + std::to_string(full_k));
    }
    for (int r = 0; r < n; ++r) {
        std::memcpy(dst + (size_t)r * g_len, src + (size_t)r * (full_k / kGroup) + g0, (size_t)g_len * sizeof(float));
    }
}

// ---------------------------------------------------------------------------
// Reference math (golden definition of the two tiers; the checkpoint cutter and the CPU test use it)
// ---------------------------------------------------------------------------
inline uint16_t i8_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

inline float i8_bf16_round(float f) {
    const uint32_t u = (uint32_t)i8_f32_to_bf16(f) << 16;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

inline int8_t i8_quantize_one(float v, float inv_scale) {
    const int q = (int)std::lrintf(v * inv_scale);
    return (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
}

// Symmetric int8_g128: s[n][g] = max|w[n, 128g .. 128g+128)| / 127, q = rint(w / s) in [-127, 127].
inline void i8_quant_g128(const float* w, int n, int k, int8_t* q, float* s) {
    if (n <= 0 || k <= 0 || k % kGroup != 0) throw std::runtime_error("i8_quant_g128: K must be a positive multiple of 128");
    const int g_cnt = k / kGroup;
    for (int r = 0; r < n; ++r) {
        for (int g = 0; g < g_cnt; ++g) {
            const float* wr = w + (size_t)r * k + (size_t)g * kGroup;
            float amax = 0.0f;
            for (int i = 0; i < kGroup; ++i) amax = std::max(amax, std::fabs(wr[i]));
            const float sc = std::max(amax, 1e-12f) / 127.0f;
            s[(size_t)r * g_cnt + g] = sc;
            const float inv = 1.0f / sc;
            int8_t* qr = q + (size_t)r * k + (size_t)g * kGroup;
            for (int i = 0; i < kGroup; ++i) qr[i] = i8_quantize_one(wr[i], inv);
        }
    }
}

inline void i8_dequant_g128(const int8_t* q, const float* s, int n, int k, float* w) {
    const int g_cnt = k / kGroup;
    for (int r = 0; r < n; ++r) {
        for (int g = 0; g < g_cnt; ++g) {
            const float sc = s[(size_t)r * g_cnt + g];
            float* wr = w + (size_t)r * k + (size_t)g * kGroup;
            const int8_t* qr = q + (size_t)r * k + (size_t)g * kGroup;
            for (int i = 0; i < kGroup; ++i) wr[i] = (float)qr[i] * sc;
        }
    }
}

// Symmetric per-row INT8 (the int8_had128 scale): s[n] = max|w[n]| / 127.
inline void i8_quant_row(const float* w, int n, int k, int8_t* q, float* s) {
    if (n <= 0 || k <= 0) throw std::runtime_error("i8_quant_row: empty matrix");
    for (int r = 0; r < n; ++r) {
        const float* wr = w + (size_t)r * k;
        float amax = 0.0f;
        for (int i = 0; i < k; ++i) amax = std::max(amax, std::fabs(wr[i]));
        const float sc = std::max(amax, 1e-12f) / 127.0f;
        s[r] = sc;
        const float inv = 1.0f / sc;
        for (int i = 0; i < k; ++i) q[(size_t)r * k + i] = i8_quantize_one(wr[i], inv);
    }
}

inline void i8_dequant_row(const int8_t* q, const float* s, int n, int k, float* w) {
    for (int r = 0; r < n; ++r) {
        for (int i = 0; i < k; ++i) w[(size_t)r * k + i] = (float)q[(size_t)r * k + i] * s[r];
    }
}

// Orthonormal 128-point Sylvester FWHT in natural index order: H[i][j] = (-1)^popcount(i & j) / sqrt(128).
// qwen4_fwht128_bf16 and q4_fwht128_sg16 compute the same transform in a lane-major layout.
inline void i8_fwht128(float* a) {
    for (int len = 1; len < kHadBlock; len <<= 1) {
        for (int i = 0; i < kHadBlock; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    const float inv = 0.08838834764831845f; // 1/sqrt(128)
    for (int i = 0; i < kHadBlock; ++i) a[i] *= inv;
}

// int8_had128 activation rotation, per 128-block: y = FWHT128(signs * x). K % 128 == 0.
inline void i8_had128_rotate(const float* x, int k, const int8_t* signs, float* y) {
    if (k <= 0 || k % kHadBlock != 0) throw std::runtime_error("i8_had128_rotate: K must be a positive multiple of 128");
    for (int b = 0; b < k; b += kHadBlock) {
        float t[kHadBlock];
        for (int i = 0; i < kHadBlock; ++i) t[i] = x[b + i] * (float)signs[b + i];
        i8_fwht128(t);
        std::memcpy(y + b, t, kHadBlock * sizeof(float));
    }
}

// int8_had128 weight fold: w'[n] = w[n] * diag(signs) * H, so that w' . FWHT128(signs * x) == w . x.
inline void i8_had128_fold_weights(const float* w, int n, int k, const int8_t* signs, float* out) {
    if (k <= 0 || k % kHadBlock != 0) throw std::runtime_error("i8_had128_fold_weights: K must be a positive multiple of 128");
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < k; b += kHadBlock) {
            float t[kHadBlock];
            for (int i = 0; i < kHadBlock; ++i) t[i] = w[(size_t)r * k + b + i] * (float)signs[b + i];
            i8_fwht128(t);
            std::memcpy(out + (size_t)r * k + b, t, kHadBlock * sizeof(float));
        }
    }
}

} // namespace i8tiers
} // namespace xe2
