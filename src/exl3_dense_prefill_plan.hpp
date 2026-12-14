// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// L2-strip dequant-once dense EXL3 prefill: pure host policy and strip planner.
//
// Pairs with kernels/exl3_dense_prefill_l2.cl (see src/exl3_dense_prefill.hpp for the Level-Zero launch wrapper).
// Kept free of Level-Zero so CPU unit tests can pin the policy, the strip geometry and the kernel-source constants.
//
//   Y = ((X * suh) H128 * T) H128 * diag(svh)       (the rotations are never applied to the weights)
//
// A projection [K, N] is decoded once per N-strip into an L2-resident scratch (INT8 VNNI: K * n bytes, exact FP16
// VNNI: 2 * K * n bytes) and multiplied against all M rows by one XMX GEMM per strip.

#include "qwen4_exl3.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace xe2 {

// Pinned to EXL3_DP_SG_M / EXL3_DP_SG_N in kernels/exl3_dense_prefill_l2.cl (SG tile = 32 x 32, sub-group size 16).
inline constexpr int kExl3DpSgM        = 8;
inline constexpr int kExl3DpSgN        = 4;
inline constexpr int kExl3DpWgTileM    = 32 * kExl3DpSgM;       // output rows per work-group
inline constexpr int kExl3DpWgTileN    = 32 * kExl3DpSgN;       // output columns per work-group (one aligned H128 group)
inline constexpr int kExl3DpWgThreads  = 16 * kExl3DpSgM * kExl3DpSgN;
inline constexpr int kExl3DpStripAlign = 128;                   // strips are whole H128 groups
inline constexpr int kExl3DpBlocksPerItem = 2;                  // 128-K blocks decoded per sub-group in the strip kernels
inline constexpr int kExl3DpCores      = 32;                    // Xe cores of an Arc Pro B70 (default wave size; the loader reads the real count)
// A 24 MiB L2 (B70) holds the strip plus the streamed activation tiles; 12 MiB was the best measured strip size.
inline constexpr size_t kExl3DpStripBytes = 12u << 20;
enum class Exl3DpPath { Legacy = 0, StripInt8 = 1, StripFp16 = 2 };

// Fewest prompt rows of a chunk for which a strip path beats the existing per-tile kernels. Measured on a B70, prefill wall
// time of one Qwen3.8-27B chunk, per-tile -> strips: INT8 263 -> 229 ms at 256 rows and 806 -> 432 ms at 1024; exact FP16
// 263 -> 597 ms at 256 rows, 806 -> 884 ms at 1024 and 1187 -> 1153 ms at 1536. A strip of exact FP16 weights is twice as
// wide in bytes, so few work-groups share each strip and short chunks cannot fill the GPU.
inline constexpr int kExl3DpMinRowsInt8 = 256;
inline constexpr int kExl3DpMinRowsFp16 = 1536;

inline const char* exl3_dp_path_name(Exl3DpPath p) noexcept {
    switch (p) {
        case Exl3DpPath::Legacy:    return "legacy";
        case Exl3DpPath::StripInt8: return "strip-int8";
        case Exl3DpPath::StripFp16: return "strip-fp16";
    }
    return "legacy";
}

// Opt-out for same-binary A/B control: XE_EXL3_DENSE_STRIP=0 keeps every projection on the per-tile decode kernels.
inline bool exl3_dp_parse_enable_env(const char* raw) {
    if (raw == nullptr || raw[0] == '\0' || raw[0] == '1') return true;
    if (raw[0] == '0') return false;
    throw std::runtime_error("Fail-closed: XE_EXL3_DENSE_STRIP must be 0 or 1 (got '" + std::string(raw) + "')");
}

inline constexpr bool exl3_dp_shape_ok(int N, int K) noexcept {
    return N > 0 && K > 0 && N % kExl3DpStripAlign == 0 && K % 128 == 0;
}

// Picks the prefill path of one dense projection part (a decode batch never reaches this function).
//   Fp16 policy  -> exact FP16 strips for every bitrate (cos >= 0.99999 against the per-tile FP16 kernels).
//   Int8 policy  -> INT8 W8 x g128 A8 strips for bits2 <= 10, exact FP16 strips for bits2 >= 12.
//   Auto policy  -> auto_int8 selects INT8 for bits2 <= 10. kExl3DpAutoInt8 is true: the INT8 strip path passed the
//                   real-logit quality gate (Qwen3.8-27B 4.0 bpw, WT2 and code, KL mean 8.8e-4 / 1.3e-3 against the
//                   exact FP16 prefill, below the +2.0e-3 limit) and matches the existing INT8 kernels' numerics.
//   The lm_head, shapes that are not whole H128 groups and chunks shorter than the path's minimum rows stay on the
//   existing per-tile kernels (fail closed).
inline constexpr bool kExl3DpAutoInt8 = true;

inline constexpr int exl3_dp_min_rows(Exl3DpPath p) noexcept {
    return p == Exl3DpPath::StripInt8 ? kExl3DpMinRowsInt8 : kExl3DpMinRowsFp16;
}

inline constexpr Exl3DpPath exl3_dp_choose(Exl3PrefillDtype policy, bool auto_int8, int bits2, int M, int N, int K,
                                           bool is_lm_head = false) noexcept {
    if (is_lm_head || !exl3_dp_shape_ok(N, K) || !exl3_valid_bits2(bits2)) return Exl3DpPath::Legacy;
    const bool i8_ok = bits2 <= 10;
    Exl3DpPath path = Exl3DpPath::StripFp16;
    switch (policy) {
        case Exl3PrefillDtype::Fp16: break;
        case Exl3PrefillDtype::Int8: if (i8_ok) path = Exl3DpPath::StripInt8; break;
        case Exl3PrefillDtype::Auto: if (auto_int8 && i8_ok) path = Exl3DpPath::StripInt8; break;
    }
    return M >= exl3_dp_min_rows(path) ? path : Exl3DpPath::Legacy;
}

inline constexpr size_t exl3_dp_bytes_per_weight(Exl3DpPath p) noexcept {
    return p == Exl3DpPath::StripInt8 ? 1 : 2;
}

struct Exl3DpStripPlan {
    int    strip_cols = 0;   // columns of every strip but the last (multiple of 128)
    int    num_strips = 0;
    size_t strip_bytes = 0;  // scratch bytes of the widest strip
    int    waves      = 0;   // GEMM waves over the whole projection (one 8x4 work-group fills one Xe core)
};

// Waves of one strip: wg_cols x wg_rows work-groups over `cores` Xe cores (one 8x4 work-group fills a core at 256 GRF).
// A partly filled wave costs as much as a full one.
inline constexpr int exl3_dp_strip_waves(int wg_cols, int wg_rows, int cores) noexcept {
    return (wg_cols * wg_rows + cores - 1) / cores;
}

// Strips of c groups of 128 columns (all but a possibly narrower last strip) that fit max_bytes. The width is the one
// with the fewest GEMM waves for M rows, and among those the fewest strips: on 32 cores a 2048-row chunk lands on multiples
// of 512 columns (4 work-group columns x 8 row tiles = 32 work-groups = exactly one wave). Requires exl3_dp_shape_ok(N, K).
inline constexpr Exl3DpStripPlan exl3_dp_plan_strips(int N, int K, Exl3DpPath path, int M = 2048, int cores = kExl3DpCores,
                                                     size_t max_bytes = kExl3DpStripBytes) noexcept {
    Exl3DpStripPlan plan;
    if (path == Exl3DpPath::Legacy || !exl3_dp_shape_ok(N, K) || M < 1 || cores < 1) return plan;
    const size_t per_col = static_cast<size_t>(K) * exl3_dp_bytes_per_weight(path);
    int groups = N / kExl3DpStripAlign;
    int cap = static_cast<int>(max_bytes / per_col / kExl3DpStripAlign);
    if (cap < 1) cap = 1;
    if (cap > groups) cap = groups;
    const int wg_rows = (M + kExl3DpWgTileM - 1) / kExl3DpWgTileM;
    constexpr int kColsPerGroup = kExl3DpStripAlign / kExl3DpWgTileN;  // work-group columns per 128-column group (1)
    int best_c = cap, best_waves = 0, best_strips = 0;
    for (int c = cap; c >= 1; --c) {
        const int full = groups / c, rem = groups % c;
        const int waves = full * exl3_dp_strip_waves(c * kColsPerGroup, wg_rows, cores) +
                          (rem > 0 ? exl3_dp_strip_waves(rem * kColsPerGroup, wg_rows, cores) : 0);
        const int strips = full + (rem > 0 ? 1 : 0);
        if (c == cap || waves < best_waves || (waves == best_waves && strips < best_strips)) {
            best_c = c; best_waves = waves; best_strips = strips;
        }
    }
    plan.strip_cols  = best_c * kExl3DpStripAlign;
    plan.num_strips  = (groups + best_c - 1) / best_c;
    plan.strip_bytes = static_cast<size_t>(plan.strip_cols) * per_col;
    plan.waves       = best_waves;
    return plan;
}

// Scratch the strip engine needs per engine: the widest strip over both dtypes at the default cap.
inline constexpr size_t exl3_dp_scratch_bytes() noexcept { return kExl3DpStripBytes + 4096; }

// Index of a bitrate in the 6 INT8 strip kernels (b4, b5, b6, b7, b8, b10); -1 when INT8 strips do not exist for it.
inline constexpr int exl3_dp_i8_slot(int bits2) noexcept { return exl3_i8_bits2_index(bits2); }
inline constexpr int exl3_dp_f16_slot(int bits2) noexcept { return exl3_bits2_index(bits2); }

}  // namespace xe2
