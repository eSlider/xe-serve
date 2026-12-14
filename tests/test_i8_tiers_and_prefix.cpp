// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU golden test for the W8A16 INT8 checkpoint tiers (src/qwen4_i8_tiers.hpp) and the Tier-2
// system-boundary prefix-cache checkpoints (src/qwen4_prefix_cache.hpp). No GPU, no Level Zero: it
// exercises the same tag validation, config declaration, TP slicing and reference math that
// src/qwen4_model.cpp loads with, and the chunk plan the sessions in src/main.cpp prefill with.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o /tmp/test_i8_tiers_and_prefix tests/test_i8_tiers_and_prefix.cpp
//   /tmp/test_i8_tiers_and_prefix
#include "../src/qwen4_i8_tiers.hpp"
#include "../src/qwen4_prefix_cache.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

using xe2::i8tiers::I8TierTable;
using xe2::i8tiers::Meta;
using xe2::i8tiers::TensorInfo;
using xe2::Q4PrefixCache;
using xe2::Q4CaptureRefusalStats;

// Fixed host RAM for cache budgets, so the cache tests do not depend on this machine's MemAvailable.
static constexpr size_t kHostRam = 64ULL << 30;
using xe2::Q4PrefixEntry;
using xe2::Tier2CheckpointPlan;
using xe2::q4_natural_boundary;
using xe2::q4_split_compatible;
using xe2::q4_vision_chunk_tokens;
using xe2::q4_image_prefix_boundary;
using xe2::q4_prefix_images;
using xe2::q4_match_prefix_images;
using xe2::Qwen4ImageKey;

static int g_pass = 0, g_fail = 0, g_section = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) {                                                       \
            ++g_pass;                                                     \
        } else {                                                          \
            ++g_fail;                                                     \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                 \
    } while (0)

#define SECTION(name, fn)                                                  \
    do {                                                                   \
        const int p0 = g_pass, f0 = g_fail;                                \
        ++g_section;                                                       \
        fn();                                                              \
        std::printf("PASS %d: %s (%d checks%s)\n", g_section, name, g_pass - p0, \
                    g_fail == f0 ? "" : ", WITH FAILURES");                \
    } while (0)

// True when `f` throws a std::exception whose message contains `needle`.
static bool throws_with(const std::function<void()>& f, const char* needle) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

static TensorInfo ti(const char* dtype, std::vector<int64_t> shape, bool exact_bytes = true) {
    TensorInfo t;
    t.dtype = dtype;
    t.shape = std::move(shape);
    const int64_t n = xe2::i8tiers::i8_numel(t.shape);
    t.nbytes = exact_bytes ? (size_t)n * (t.dtype == "I8" ? 1 : 4) : (size_t)n + 999;
    return t;
}

// ---------------------------------------------------------------------------
// 1. Storage tags
// ---------------------------------------------------------------------------
static void test_tags() {
    using namespace xe2::i8tiers;
    CHECK(i8_is_g128(Meta{128, 0}));
    CHECK(i8_is_had128(Meta{0, 128}));
    CHECK(i8_is_known(Meta{128, 0}));
    CHECK(i8_is_known(Meta{0, 128}));
    // The runtime row-INT8 VNNI tag (0, 0) and every other pair are not checkpoint tiers.
    CHECK(!i8_is_known(Meta{0, 0}));
    CHECK(!i8_is_known(Meta{128, 128}));
    CHECK(!i8_is_known(Meta{64, 0}));
    CHECK(!i8_is_known(Meta{0, 64}));
    CHECK(!i8_is_known(Meta{-1, 0}));
    CHECK(i8_describe(Meta{128, 0}) == "int8_g128");
    CHECK(i8_describe(Meta{0, 128}) == "int8_had128");
    CHECK(i8_describe(Meta{64, 64}) == "unsupported (group_size=64, had_block=64)");
    CHECK((Meta{128, 0}.same(Meta{128, 0})));
    CHECK(!(Meta{128, 0}.same(Meta{0, 128})));
    CHECK(kGroup == 128 && kHadBlock == 128 && kColTile == 16);
}

// ---------------------------------------------------------------------------
// 2. Fail-closed module validation
// ---------------------------------------------------------------------------
static void test_validation() {
    using namespace xe2::i8tiers;
    const Meta g128{128, 0}, had{0, 128}, bad{64, 0};
    // Accept matrix: the three stored layouts, nothing inferred from a shape.
    CHECK(i8_validate_module(g128, ti("I8", {64, 256}), ti("F32", {64, 2}), false, 0, 256, 64) == "");
    CHECK(i8_validate_module(had, ti("I8", {64, 256}), ti("F32", {64}), false, 0, 256, 64) == "");
    CHECK(i8_validate_module(g128, ti("I8", {4, 64, 256}), ti("F32", {4, 64, 2}), true, 4, 256, 64) == "");
    // Reusing the output vectors must replace the entire group shape with a single per-row dimension.
    std::vector<int64_t> weights, scales;
    i8_expected_shapes(g128, true, 4, 256, 64, weights, scales);
    i8_expected_shapes(had, false, 0, 256, 64, weights, scales);
    CHECK(scales == std::vector<int64_t>{64});
    // A per-row scale never passes for a g128 declaration, nor a group scale for had128.
    CHECK(i8_validate_module(g128, ti("I8", {64, 256}), ti("F32", {64}), false, 0, 256, 64).find("i8_scale shape must be [64, 2] for int8_g128") != std::string::npos);
    CHECK(i8_validate_module(had, ti("I8", {64, 256}), ti("F32", {64, 2}), false, 0, 256, 64).find("i8_scale shape must be [64] for int8_had128") != std::string::npos);
    const auto msg = [](const Meta& m, const TensorInfo& w, const TensorInfo& s, bool moe, int E, int K, int N) {
        return i8_validate_module(m, w, s, moe, E, K, N);
    };
    const auto has = [](const std::string& reason, const char* needle) {
        return reason.find(needle) != std::string::npos;
    };
    // Reject matrix: one reason per contract violation.
    CHECK(has(msg(bad, ti("I8", {64, 256}), ti("F32", {64}), false, 0, 256, 64), "unsupported INT8 tier"));
    CHECK(has(msg(Meta{0, 0}, ti("I8", {64, 256}), ti("F32", {64}), false, 0, 256, 64), "unsupported INT8 tier"));
    CHECK(has(msg(had, ti("I8", {4, 64, 256}), ti("F32", {4, 64, 2}), true, 4, 256, 64), "int8_g128 only"));
    CHECK(has(msg(g128, ti("I8", {64, 200}), ti("F32", {64, 2}), false, 0, 200, 64), "multiple of 128"));
    CHECK(has(msg(g128, ti("I8", {64, 0}), ti("F32", {64, 0}), false, 0, 0, 64), "multiple of 128"));
    CHECK(has(msg(g128, ti("I8", {50, 256}), ti("F32", {50, 2}), false, 0, 256, 50), "multiple of 16"));
    CHECK(has(msg(g128, ti("I8", {0, 64, 256}), ti("F32", {0, 64, 2}), true, 0, 256, 64), "E must be positive"));
    CHECK(has(msg(g128, ti("BF16", {64, 256}), ti("F32", {64, 2}), false, 0, 256, 64), "i8_weight dtype must be I8"));
    CHECK(has(msg(g128, ti("I8", {64, 256}), ti("BF16", {64, 2}), false, 0, 256, 64), "i8_scale dtype must be F32"));
    // The same byte count in another shape is still the wrong shape.
    CHECK(has(msg(g128, ti("I8", {32, 512}), ti("F32", {64, 2}), false, 0, 256, 64), "i8_weight shape must be [64, 256]"));
    CHECK(has(msg(g128, ti("I8", {64, 256}), ti("F32", {2, 64}), false, 0, 256, 64), "i8_scale shape must be"));
    CHECK(has(msg(g128, ti("I8", {256, 64}), ti("F32", {4, 64, 2}), true, 4, 256, 64), "i8_weight shape must be [4, 64, 256]"));
    CHECK(has(msg(g128, ti("I8", {64, 256}, false), ti("F32", {64, 2}), false, 0, 256, 64), "i8_weight byte count"));
    CHECK(has(msg(g128, ti("I8", {64, 256}), ti("F32", {64, 2}, false), false, 0, 256, 64), "i8_scale byte count"));
}

// ---------------------------------------------------------------------------
// 3. config.json declaration (I8TierTable)
// ---------------------------------------------------------------------------
static void test_tier_table() {
    using namespace xe2::i8tiers;
    // Checkpoint-wide default.
    const I8TierTable dflt = I8TierTable::from_config(JsonParser::parse(
        R"({"int8": {"group_size": 128, "had_block": 0}})"));
    CHECK(dflt.has_default());
    CHECK(!dflt.has_module("anything"));
    CHECK(dflt.resolve("model.layers.0.mlp").same(Meta{128, 0}));
    // Per-module tiers, no default: undeclared modules that ship .i8_weight fail closed.
    const I8TierTable per = I8TierTable::from_config(JsonParser::parse(
        R"({"quantized_modules": {
              "dense.a": {"bits": 8, "group_size": 0, "had_block": 128},
              "moe.b":   {"bits": 8, "group_size": 128, "had_block": 0},
              "x4.c":    {"bits": 4, "group_size": 32},
              "x3.d":    {},
              "x4.e":    {"bits": 3}
            }})"));
    CHECK(!per.has_default());
    CHECK(per.has_module("dense.a") && per.has_module("moe.b"));
    CHECK(per.resolve("dense.a").same(Meta{0, 128}));
    CHECK(per.resolve("moe.b").same(Meta{128, 0}));
    CHECK(!per.has_module("x4.c") && !per.has_module("x3.d") && !per.has_module("x4.e"));
    CHECK(throws_with([&] { per.resolve("not.declared"); }, "does not declare its INT8 tier"));
    // A module declared 4-bit that carries .i8_weight reports the contradiction.
    CHECK(throws_with([&] { per.resolve("x4.c"); }, "declares bits=4 for it"));
    CHECK(throws_with([&] { per.resolve("x4.e"); }, "declares bits=3 for it"));
    CHECK(throws_with([&] { per.resolve("x3.d"); }, "does not declare its INT8 tier"));
    // Per-module entries override the default; the default still serves the rest.
    const I8TierTable both = I8TierTable::from_config(JsonParser::parse(
        R"({"int8": {"group_size": 128, "had_block": 0},
            "quantized_modules": {"a": {"bits": 8, "group_size": 0, "had_block": 128}}})"));
    CHECK(both.resolve("a").same(Meta{0, 128}));
    CHECK(both.resolve("zzz").same(Meta{128, 0}));
    // Empty / absent config: nothing is INT8.
    const I8TierTable none = I8TierTable::from_config(JsonVal());
    CHECK(!none.has_default());
    CHECK(throws_with([&] { none.resolve("a"); }, "does not declare its INT8 tier"));
    // Malformed declarations.
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"int8": 128})")); }, "must be an object"));
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"int8": {"group_size": 128}})")); }, "had_block"));
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"int8": {"group_size": 128, "had_block": 128}})")); },
                      "unsupported INT8 tier"));
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"int8": {"group_size": -1, "had_block": 0}})")); },
                      "out of range"));
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"int8": {"group_size": 1000000000, "had_block": 0}})")); },
                      "out of range"));
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"int8": {"group_size": "128", "had_block": 0}})")); },
                      "integer \"group_size\""));
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"quantized_modules": []})")); }, "must be an object"));
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"quantized_modules": {"a": 8}})")); }, "must be an object"));
    CHECK(throws_with([&] { I8TierTable::from_config(JsonParser::parse(R"({"quantized_modules": {"a": {"bits": "8"}}})")); },
                      "integer \"bits\""));
}

// ---------------------------------------------------------------------------
// 4. Quantisation math
// ---------------------------------------------------------------------------
static void test_quant_math() {
    using namespace xe2::i8tiers;
    // BF16 round-to-nearest-even, including both tie cases.
    CHECK(i8_f32_to_bf16(1.0f) == 0x3F80);
    CHECK(i8_f32_to_bf16(1.00390625f) == 0x3F80);  // 1 + 2^-8: tie towards even
    CHECK(i8_f32_to_bf16(1.0078125f) == 0x3F81);
    CHECK(i8_f32_to_bf16(1.01171875f) == 0x3F82);  // tie away from the odd 0x3F81
    CHECK(i8_f32_to_bf16(-2.0f) == 0xC000);
    CHECK(i8_f32_to_bf16(0.0f) == 0x0000);
    CHECK(i8_bf16_round(1.00390625f) == 1.0f);
    CHECK(i8_bf16_round(-1.0078125f) == -1.0078125f);
    // rint in the default rounding mode, clamped to +-127.
    CHECK(i8_quantize_one(0.5f, 1.0f) == 0);
    CHECK(i8_quantize_one(1.5f, 1.0f) == 2);
    CHECK(i8_quantize_one(2.5f, 1.0f) == 2);
    CHECK(i8_quantize_one(200.0f, 1.0f) == 127);
    CHECK(i8_quantize_one(-200.0f, 1.0f) == -127);
    CHECK(i8_quantize_one(-0.4f, 1.0f) == 0);

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    const int N = 16, K = 256, G = K / 128;
    std::vector<float> w((size_t)N * K);
    for (auto& v : w) v = uni(rng);
    std::vector<int8_t> q((size_t)N * K);
    std::vector<float> s((size_t)N * G), back((size_t)N * K);
    i8_quant_g128(w.data(), N, K, q.data(), s.data());
    i8_dequant_g128(q.data(), s.data(), N, K, back.data());
    float max_err = 0.0f, max_sc = 0.0f;
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < G; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(w[(size_t)n * K + g * 128 + i]));
            CHECK(std::fabs(s[(size_t)n * G + g] - amax / 127.0f) <= 1e-7f * amax);
            max_sc = std::max(max_sc, s[(size_t)n * G + g]);
            for (int i = 0; i < 128; ++i) {
                const int8_t qq = q[(size_t)n * K + g * 128 + i];
                CHECK(qq >= -127 && qq <= 127);
                max_err = std::max(max_err, std::fabs(w[(size_t)n * K + g * 128 + i] - back[(size_t)n * K + g * 128 + i]));
            }
        }
    }
    CHECK(max_err <= 0.5f * max_sc * (1.0f + 1e-5f));  // rint(w / s): at most half a step off
    // A row of exact multiples of its own scale round-trips bit for bit; an all-zero row gets a floor
    // scale and zeros.
    std::vector<float> ex((size_t)2 * K, 0.0f), s2(2), b2((size_t)2 * K);
    std::vector<int8_t> q2((size_t)2 * K);
    for (int k = 0; k < K; ++k) ex[(size_t)k] = 0.25f * (float)((k % 255) - 127);  // absmax 127 * 0.25
    i8_quant_row(ex.data(), 2, K, q2.data(), s2.data());
    i8_dequant_row(q2.data(), s2.data(), 2, K, b2.data());
    for (int k = 0; k < K; ++k) CHECK(b2[(size_t)k] == ex[(size_t)k]);
    CHECK(s2[0] == 0.25f);
    for (int k = 0; k < K; ++k) CHECK(q2[(size_t)(K + k)] == 0 && b2[(size_t)(K + k)] == 0.0f);
    CHECK(s2[1] > 0.0f);
    // Row scale is the row absmax / 127, and the largest weight lands on +-127.
    std::vector<float> w3((size_t)N * K), s3((size_t)N), b3((size_t)N * K);
    std::vector<int8_t> q3((size_t)N * K);
    for (auto& v : w3) v = uni(rng);
    i8_quant_row(w3.data(), N, K, q3.data(), s3.data());
    i8_dequant_row(q3.data(), s3.data(), N, K, b3.data());
    for (int n = 0; n < N; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(w3[(size_t)n * K + k]));
        CHECK(std::fabs(s3[(size_t)n] - amax / 127.0f) <= 1e-7f * amax);
        int qmax = 0;
        for (int k = 0; k < K; ++k) {
            qmax = std::max(qmax, std::abs((int)q3[(size_t)n * K + k]));
            CHECK(std::fabs(w3[(size_t)n * K + k] - b3[(size_t)n * K + k]) <= 0.5f * s3[(size_t)n] * (1.0f + 1e-5f));
        }
        CHECK(qmax == 127);
    }
    CHECK(throws_with([&] { i8_quant_g128(w.data(), N, 100, q.data(), s.data()); }, "multiple of 128"));
    CHECK(throws_with([&] { i8_quant_row(w.data(), 0, K, q.data(), s.data()); }, "empty matrix"));
}

// ---------------------------------------------------------------------------
// 5. Hadamard rotation: Sylvester definition, involution, weight-fold identity
// ---------------------------------------------------------------------------
static void test_hadamard() {
    using namespace xe2::i8tiers;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    float a[128], y[128], z[128];
    for (int i = 0; i < 128; ++i) a[i] = uni(rng);
    std::memcpy(y, a, sizeof(a));
    i8_fwht128(y);
    // H[i][j] = (-1)^popcount(i & j) / sqrt(128), natural index order.
    for (int i = 0; i < 128; ++i) {
        float ref = 0.0f;
        for (int j = 0; j < 128; ++j) {
            const int pc = __builtin_popcount((unsigned)(i & j));
            ref += (pc & 1 ? -1.0f : 1.0f) * a[j];
        }
        ref *= 0.08838834764831845f;
        CHECK(std::fabs(ref - y[i]) <= 2e-5f * (1.0f + std::fabs(ref)));
    }
    std::memcpy(z, y, sizeof(y));
    i8_fwht128(z);
    for (int i = 0; i < 128; ++i) CHECK(std::fabs(z[i] - a[i]) <= 2e-5f * (1.0f + std::fabs(a[i])));

    // Fold identity: w' = w * diag(signs) * H and x' = FWHT128(signs * x) give w' . x' == w . x
    // block by block, i.e. for any K that is a multiple of 128.
    const int N = 8, K = 256;
    std::vector<float> w((size_t)N * K), x((size_t)K), wr((size_t)N * K), xr((size_t)K);
    std::vector<int8_t> signs((size_t)K);
    std::uniform_int_distribution<int> sgn(0, 1);
    for (auto& v : w) v = i8_bf16_round(uni(rng));
    for (auto& v : x) v = i8_bf16_round(uni(rng));
    for (auto& v : signs) v = (int8_t)(sgn(rng) ? 1 : -1);
    i8_had128_fold_weights(w.data(), N, K, signs.data(), wr.data());
    i8_had128_rotate(x.data(), K, signs.data(), xr.data());
    for (int n = 0; n < N; ++n) {
        float ref = 0.0f, folded = 0.0f;
        for (int k = 0; k < K; ++k) {
            ref += w[(size_t)n * K + k] * x[(size_t)k];
            folded += wr[(size_t)n * K + k] * xr[(size_t)k];
        }
        CHECK(std::fabs(ref - folded) <= 2e-5f * (1.0f + std::fabs(ref)));
    }
    // The fold is block local, so a TP row-parallel K shard folded with the offset signs is exactly
    // the matching columns of the full fold (load_i8_linear_row_slice + lin.signs rely on it).
    std::vector<float> wcol((size_t)N * 128), part((size_t)N * 128);
    for (int n = 0; n < N; ++n) std::memcpy(&wcol[(size_t)n * 128], &w[(size_t)n * K + 128], 128 * sizeof(float));
    i8_had128_fold_weights(wcol.data(), N, 128, signs.data() + 128, part.data());
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < 128; ++k) CHECK(part[(size_t)n * 128 + k] == wr[(size_t)n * K + 128 + k]);
    }
    CHECK(throws_with([&] { std::vector<float> o(100); i8_had128_rotate(x.data(), 100, signs.data(), o.data()); },
                      "multiple of 128"));
    CHECK(throws_with([&] { i8_had128_fold_weights(w.data(), N, 100, signs.data(), wr.data()); }, "multiple of 128"));
}

// ---------------------------------------------------------------------------
// 6. TP sharding of stored tensors
// ---------------------------------------------------------------------------
static void test_tp_sharding() {
    using namespace xe2::i8tiers;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> qi(-8, 8);
    const int N = 64, K = 256, G = K / 128, M = 3;
    // Unit scales and small integers keep every reference sum exact, so shard and full results must
    // compare bitwise.
    std::vector<int8_t> q((size_t)N * K);
    for (auto& v : q) v = (int8_t)qi(rng);
    std::vector<float> s((size_t)N * G, 1.0f);
    std::vector<float> x((size_t)M * K);
    for (auto& v : x) v = (float)qi(rng);
    // y[m][n] over the shard's K range [row0, +k_len): sum_g s[n][g] * sum_{k in g} x[m][k] q[n][k].
    const auto gemm = [&](const int8_t* qq, const float* ss, int rows, int k_len, int row0) {
        std::vector<float> y((size_t)M * (size_t)rows, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < rows; ++n) {
                float acc = 0.0f;
                for (int g = 0; g < k_len / 128; ++g) {
                    float part = 0.0f;
                    for (int i = 0; i < 128; ++i) {
                        part += x[(size_t)m * K + (size_t)row0 + (size_t)g * 128 + (size_t)i] *
                                (float)qq[(size_t)n * (size_t)k_len + (size_t)g * 128 + (size_t)i];
                    }
                    acc += part * ss[(size_t)n * (size_t)(k_len / 128) + (size_t)g];
                }
                y[(size_t)m * (size_t)rows + (size_t)n] = acc;
            }
        }
        return y;
    };
    const std::vector<float> y_full = gemm(q.data(), s.data(), N, K, 0);

    // Column-parallel (TP = 2): rank r holds output rows [r * N/2, +N/2), weights and scales alike.
    const int NL = i8_shard_len(N, 2);
    CHECK(NL == 32);
    for (int r = 0; r < 2; ++r) {
        std::vector<int8_t> qs((size_t)NL * (size_t)K);
        std::vector<float> ss((size_t)NL * (size_t)G);
        i8_copy_rows(q.data(), N, K, r * NL, NL, qs.data());
        i8_copy_rows(s.data(), N, G, r * NL, NL, ss.data());
        CHECK(std::memcmp(qs.data(), q.data() + (size_t)r * (size_t)NL * (size_t)K, qs.size()) == 0);
        CHECK(std::memcmp(ss.data(), s.data() + (size_t)r * (size_t)NL * (size_t)G, ss.size() * sizeof(float)) == 0);
        const std::vector<float> y_shard = gemm(qs.data(), ss.data(), NL, K, 0);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < NL; ++n) CHECK(y_shard[(size_t)m * (size_t)NL + (size_t)n] == y_full[(size_t)m * (size_t)N + (size_t)(r * NL + n)]);
        }
    }
    // gate | up column shard: rank r gets gate rows [r * I_loc, +I_loc) then the matching up rows.
    const int I_full = 32, I_loc = i8_shard_len(I_full, 2);
    CHECK(I_loc == 16);
    std::vector<int8_t> gu((size_t)2 * (size_t)I_full * (size_t)K);
    for (auto& v : gu) v = (int8_t)qi(rng);
    for (int r = 0; r < 2; ++r) {
        std::vector<int8_t> shard((size_t)2 * (size_t)I_loc * (size_t)K);
        i8_copy_gate_up_rows(gu.data(), 2 * I_full, I_full, I_loc, r, K, shard.data());
        for (int i = 0; i < I_loc; ++i) {
            CHECK(std::memcmp(&shard[(size_t)i * (size_t)K], &gu[(size_t)(r * I_loc + i) * (size_t)K], (size_t)K) == 0);
            CHECK(std::memcmp(&shard[(size_t)(I_loc + i) * (size_t)K], &gu[(size_t)(I_full + r * I_loc + i) * (size_t)K], (size_t)K) == 0);
        }
    }
    // Row-parallel (TP = 2): rank r holds K columns [r * K/2, +K/2); partial sums add up to the full result.
    const int KL = i8_shard_len(K, 2);
    const int GL = KL / 128;
    std::vector<std::vector<float>> partial(2);
    for (int r = 0; r < 2; ++r) {
        std::vector<int8_t> qs((size_t)N * (size_t)KL);
        std::vector<float> ss((size_t)N * (size_t)GL);
        i8_copy_k_slice_i8(q.data(), N, K, r * KL, KL, qs.data());
        i8_copy_k_slice_scale(s.data(), N, K, r * KL, KL, ss.data());
        for (int n = 0; n < N; ++n) {
            CHECK(std::memcmp(qs.data() + (size_t)n * (size_t)KL, q.data() + (size_t)n * (size_t)K + (size_t)r * (size_t)KL, (size_t)KL) == 0);
            CHECK(std::memcmp(ss.data() + (size_t)n * (size_t)GL, s.data() + (size_t)n * (size_t)G + (size_t)r * (size_t)GL, (size_t)GL * sizeof(float)) == 0);
        }
        partial[(size_t)r] = gemm(qs.data(), ss.data(), N, KL, r * KL);
    }
    for (size_t i = 0; i < y_full.size(); ++i) CHECK(partial[0][i] + partial[1][i] == y_full[i]);
    // Fail-closed slicing.
    CHECK(throws_with([&] { i8_shard_len(65, 2); }, "cannot split 65 rows"));
    CHECK(throws_with([&] { i8_shard_len(64, 0); }, "cannot split"));
    CHECK(throws_with([&] { i8_shard_len(64, 3); }, "cannot split 64 rows over tp=3"));
    std::vector<int8_t> scratch((size_t)N * 128);
    std::vector<float> sscratch((size_t)N * GL);
    CHECK(throws_with([&] { i8_copy_k_slice_i8(q.data(), N, K, 64, 128, scratch.data()); }, "128-aligned"));
    CHECK(throws_with([&] { i8_copy_k_slice_i8(q.data(), N, K, 0, 100, scratch.data()); }, "128-aligned"));
    CHECK(throws_with([&] { i8_copy_k_slice_i8(q.data(), N, K, 256, 128, scratch.data()); }, "128-aligned"));
    CHECK(throws_with([&] { i8_copy_rows(q.data(), N, K, 48, 32, scratch.data()); }, "out of bounds"));
    CHECK(throws_with([&] { i8_copy_gate_up_rows(gu.data(), 2 * I_full, I_full, 24, 1, K, scratch.data()); }, "inconsistent"));
    CHECK(!throws_with([&] { i8_copy_k_slice_scale(s.data(), N, K, KL, KL, sscratch.data()); }, "x"));
    CHECK(throws_with([&] { i8_copy_k_slice_scale(s.data(), N, K, 64, 128, sscratch.data()); }, "out of bounds") == false);
    CHECK(throws_with([&] { i8_copy_k_slice_scale(s.data(), N, K, 256, 128, sscratch.data()); }, "out of bounds"));
}

// ---------------------------------------------------------------------------
// 7. Tier-2 checkpoint plan
// ---------------------------------------------------------------------------
struct Step { int begin, end, take; };

// The prefill loop of run_qwen4_session: chunk ends and the mid-prompt checkpoint after each.
static std::vector<Step> simulate(Tier2CheckpointPlan plan, int cap, int cached_tokens) {
    std::vector<Step> steps;
    int pos = cached_tokens;
    while (pos < plan.n_prompt) {
        const int ch = plan.clamp_chunk_end(pos, std::min(cap, plan.n_prompt - pos));
        const bool last = (pos + ch == plan.n_prompt);
        steps.push_back({pos, pos + ch, last ? 0 : plan.checkpoint_len(pos + ch, cap)});
        pos += ch;
    }
    return steps;
}

static bool ends_with(const std::vector<Step>& steps, int len) {
    for (const auto& s : steps) {
        if (s.end == len) return true;
    }
    return false;
}

static std::vector<int> takes_of(const std::vector<Step>& steps) {
    std::vector<int> t;
    for (const auto& s : steps) {
        if (s.take) t.push_back(s.take);
    }
    return t;
}

static std::vector<int> ends_of(const std::vector<Step>& steps) {
    std::vector<int> e;
    for (const auto& s : steps) e.push_back(s.end);
    return e;
}

static void test_plan() {
    Q4PrefixCache cache(true, 256, kHostRam);
    const int S = 320, nA = 340;
    // System boundary: every prefill of the prompt ends a chunk at S, whatever the cap or the restore
    // point, and the request that passes S first checkpoints exactly there, nowhere else.
    for (int cap : {128, 512, 1024}) {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, nA, 0, S);
        CHECK(p.can_save && p.system_len == S && p.split_at == S);
        const auto steps = simulate(p, cap, 0);
        CHECK(ends_with(steps, S));
        CHECK((takes_of(steps) == std::vector<int>{S}));
        CHECK(p.split_len_for(S) == S);
        CHECK(p.split_len_for(S - 1) == 0);
        CHECK(!p.tail_on);  // 340 = S + 20 is not a natural end, but no boundary is left before it
    }
    // Restored on a natural boundary at or after S: no split, entries still carry S.
    for (int cached : {S, S + 64, 832}) {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, 1000, cached, S);
        CHECK(p.system_len == S && p.split_at == 0 && p.can_save);
        CHECK(p.tail_on);  // 1000 - 320 = 680 is not a multiple of 64
        const auto steps = simulate(p, 512, cached);
        CHECK(steps.front().begin == cached);
        for (const auto& s : steps) CHECK(s.end == 1000 || q4_natural_boundary(s.end, S));
    }
    // A run that starts off the 64-row grid (a live slot or a legacy snapshot at an arbitrary length)
    // is not reproducible: it forces the split but captures nothing.
    for (int cached : {20, 150, S + 20}) {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, 1500, cached, S);
        CHECK(!p.can_save && !p.tail_on && p.next_ladder == 0);
        CHECK(p.system_len == S);
        CHECK(p.split_at == (cached < S ? S : 0));
        for (const auto& s : simulate(p, 512, cached)) CHECK(s.take == 0);
        CHECK(p.checkpoint_len(8192, 512) == 0);
        CHECK(!p.keep_end_entry(1324) && !p.keep_end_entry(1500));
    }
    // Too short a system block, or none: nothing is forced, historical behaviour.
    for (int sys : {0, 255, -5}) {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, nA, 0, sys);
        // No system boundary: nothing is forced. The tail checkpoint applies (nA is not a natural end).
        CHECK(p.system_len == 0 && p.split_at == 0 && p.can_save && p.tail_on);
        CHECK(p.split_len_for(nA) == 0);
        CHECK(p.keep_end_entry(317));  // any end-of-prompt length is still stored
        CHECK(p.next_ladder == 8192);
    }
    // A system block that is not a strict prefix of the prompt is not a boundary.
    CHECK(Tier2CheckpointPlan::make(&cache, 300, 0, 300).system_len == 0);
    CHECK(Tier2CheckpointPlan::make(&cache, 300, 0, 400).system_len == 0);
    CHECK(Tier2CheckpointPlan::make(&cache, 256, 0, 256).system_len == 0);
    CHECK(Tier2CheckpointPlan::make(&cache, 257, 0, 256).split_at == 256);
    // Inactive cache (disabled, or no host-RAM budget): no split, no checkpoint, no tail.
    Q4PrefixCache off(false, 256), nobudget(true, 0);
    for (const Q4PrefixCache* c : {(const Q4PrefixCache*)&off, (const Q4PrefixCache*)&nobudget, (const Q4PrefixCache*)nullptr}) {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(c, 9000, 0, S);
        CHECK(!p.can_save && p.system_len == 0 && p.split_at == 0 && p.next_ladder == 0 && !p.tail_on);
        CHECK(p.checkpoint_len(8192, 1024) == 0);
        CHECK(p.keep_end_entry(9000));
    }
    CHECK(!Tier2CheckpointPlan::make(&cache, 0, 0, S).can_save);

    // Ladder: a snapshot at the first natural boundary at or past each 8192 * 2^j rung.
    {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, 20000, 0, 0);
        CHECK(p.system_len == 0 && p.split_at == 0 && p.can_save && p.tail_on);
        const auto steps = simulate(p, 1024, 0);
        // Two rungs, then the tail: 20000 is not a natural end, so the last chunk end more than 64 tokens
        // before it (19456) is taken, a boundary a cold run of any longer prompt also has.
        CHECK((takes_of(steps) == std::vector<int>{8192, 16384, 19456}));
        CHECK(p.keep_end_entry(19456));
        Tier2CheckpointPlan q = Tier2CheckpointPlan::make(&cache, 20000, 0, 0);
        CHECK(q.checkpoint_len(4096, 1024) == 0);
        CHECK(q.checkpoint_len(8192, 1024) == 8192);
        CHECK(q.checkpoint_len(9216, 1024) == 0);
        CHECK(q.checkpoint_len(16384, 1024) == 16384);
        CHECK(q.checkpoint_len(17408, 1024) == 0);
        CHECK(q.checkpoint_len(19456, 1024) == 19456);  // the tail
        CHECK(q.split_len_for(8192) == 0);
    }
    // Without a system boundary the tail follows the same rule as with one: only a prompt that does not
    // end on a natural boundary, and only when more than kTailMargin tokens follow the system boundary
    // (0 here). A prompt that does end on one is served by its own end-of-prompt snapshot instead.
    for (int n : {65, 127, 1000, 2049, 20000}) {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, n, 0, 0);
        CHECK(p.tail_on == (n % 64 != 0));
    }
    for (int n : {64, 128, 1024, 8192, 20032}) CHECK(!Tier2CheckpointPlan::make(&cache, n, 0, 0).tail_on);
    for (int n : {1, 33, 63, 64}) CHECK(!Tier2CheckpointPlan::make(&cache, n, 0, 0).tail_on);
    // A run that starts off the 64-row grid never takes a tail, with or without a system boundary.
    CHECK(!Tier2CheckpointPlan::make(&cache, 1500, 37, 0).tail_on);
    // snapshot_fits: the system boundary is forced only when a snapshot of it would be stored. The
    // predicate is asked about the aligned boundary, the plan keeps that boundary as system_len either way,
    // and an unset predicate keeps the historical forced split.
    {
        int asked = -1;
        const auto fits = [&](bool answer) {
            return [&asked, answer](int len) { asked = len; return answer; };
        };
        Tier2CheckpointPlan yes = Tier2CheckpointPlan::make(&cache, 1500, 0, 300, fits(true));
        CHECK(asked == 256 && yes.system_len == 256 && yes.split_at == 256);
        asked = -1;
        Tier2CheckpointPlan no = Tier2CheckpointPlan::make(&cache, 1500, 0, 300, fits(false));
        CHECK(asked == 256 && no.system_len == 256 && no.split_at == 0 && no.can_save);
        CHECK(no.clamp_chunk_end(0, 512) == 512);  // the run is not split at 256
        CHECK(Tier2CheckpointPlan::make(&cache, 1500, 0, 300).split_at == 256);
        // Resuming at or past the boundary needs no split and never asks.
        asked = -1;
        Tier2CheckpointPlan past = Tier2CheckpointPlan::make(&cache, 1500, 256, 300, fits(false));
        CHECK(past.split_at == 0 && past.system_len == 256);
        // Below the minimum system prefix there is no boundary to ask about.
        asked = -1;
        CHECK(Tier2CheckpointPlan::make(&cache, 1500, 0, 255, fits(true)).system_len == 0 && asked == -1);
    }
    // A ladder rung never fires from a non-reproducible run.
    {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, 20000, 1500, 0);
        CHECK(!p.can_save && p.checkpoint_len(8192, 1024) == 0);
    }
    // System boundary + tail (S = 320, cap 512, 1500 tokens): 320, then 1344 (= S + 16 * 64).
    {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, 1500, 0, S);
        CHECK(p.tail_on);
        const auto steps = simulate(p, 512, 0);
        CHECK((ends_of(steps) == std::vector<int>{320, 832, 1344, 1500}));
        CHECK((takes_of(steps) == std::vector<int>{320, 1344}));
        CHECK(p.split_len_for(320) == 320 && p.split_len_for(1344) == 320);
        // The prompt ends off the grid: its own end-of-prompt snapshot would not be reproducible.
        CHECK(!p.keep_end_entry(1500));
        // Same prompt restored at S: no system snapshot, the tail only.
        Tier2CheckpointPlan r = Tier2CheckpointPlan::make(&cache, 1500, S, S);
        CHECK(r.split_at == 0 && r.tail_on && r.keep_end_entry(1500) == false);
        CHECK((takes_of(simulate(r, 512, S)) == std::vector<int>{1344}));
        // ... and under the scheduler's 512 / 1024 caps alike.
        Tier2CheckpointPlan r2 = Tier2CheckpointPlan::make(&cache, 1500, S, S);
        CHECK((takes_of(simulate(r2, 1024, S)) == std::vector<int>{1344}));
    }
    // A prompt that ends on a natural boundary is served by its end-of-prompt snapshot: no tail.
    for (int n : {S + 64, S + 1024, S + 4096}) {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, n, 0, S);
        CHECK(!p.tail_on);
        CHECK(p.keep_end_entry(n));
        for (const auto& s : simulate(p, 512, 0)) CHECK(s.take != n);
    }
    // The tail keeps >= 64 tokens of margin: with exactly 64 left the end snapshot is natural instead.
    {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, 1408, S, S);  // S + 1024 + 64
        CHECK(!p.tail_on && p.keep_end_entry(1408));
        Tier2CheckpointPlan q = Tier2CheckpointPlan::make(&cache, 1409, S, S);  // one past it
        CHECK(q.tail_on && !q.keep_end_entry(1409));
        CHECK((takes_of(simulate(q, 512, S)) == std::vector<int>{1344}));
        CHECK(q.checkpoint_len(832, 512) == 0);  // 1345 - 832 = 513 is a full chunk away
    }
    // Short prompt right after the system block: only the system snapshot exists.
    {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, 400, 0, S);
        CHECK((takes_of(simulate(p, 512, 0)) == std::vector<int>{320}));
        CHECK(!p.keep_end_entry(400));
    }
    // clamp_chunk_end never lengthens a chunk and never splits twice.
    {
        Tier2CheckpointPlan p = Tier2CheckpointPlan::make(&cache, 1500, 0, S);
        CHECK(p.clamp_chunk_end(0, 512) == 320);
        CHECK(p.clamp_chunk_end(0, 320) == 320);
        CHECK(p.clamp_chunk_end(0, 200) == 200);
        CHECK(p.clamp_chunk_end(320, 832) == 832);
        CHECK(p.clamp_chunk_end(0, 0) == 0);
        const Tier2CheckpointPlan z = Tier2CheckpointPlan::make(&cache, 1500, 0, 0);
        CHECK(z.clamp_chunk_end(0, 512) == 512 && z.clamp_chunk_end(0, 200) == 200);
    }
}

// ---------------------------------------------------------------------------
// 8. Chunking invariant: every boundary is a 64-row GDN boundary
// ---------------------------------------------------------------------------
static void test_chunk_invariant() {
    Q4PrefixCache cache(true, 256, kHostRam);
    // Without a system split, every non-final chunk end is a multiple of 64 for every cap xe-serve uses.
    for (int n : {65, 1000, 2049, 8193, 12000}) {
        for (int cap : {128, 512, 1024, 2048}) {
            const auto steps = simulate(Tier2CheckpointPlan::make(&cache, n, 0, 0), cap, 0);
            for (const auto& s : steps) {
                if (s.end != n) CHECK(s.end % 64 == 0);
            }
        }
    }
    // With a system split S: ends before S are plain multiples of 64, S itself is an end, and every
    // later end is S + 64k, for any cap and any natural restore point. That is what makes a restore
    // at S, at the tail or at a rung bit-exact against the request's own cold run under another cap.
    for (int raw_s : {256, 300, 517, 1023, 1024, 2049, 3000}) {
        const int S = raw_s & ~63;  // effective split after the numerically neutral alignment
        for (int n : {raw_s + 1, raw_s + 63, raw_s + 64, raw_s + 65, raw_s + 1000, raw_s + 8192}) {
            for (int cap : {128, 512, 1024, 2048}) {
                for (int cached : {0, 64, 128, 192, 256, S, S + 512, S + 1024}) {
                    if (cached >= n) continue;
                    Tier2CheckpointPlan plan = Tier2CheckpointPlan::make(&cache, n, cached, raw_s);
                    CHECK(plan.can_save);
                    CHECK(plan.system_len == S);
                    CHECK(plan.split_at == (cached < S ? S : 0));
                    const auto steps = simulate(plan, cap, cached);
                    if (cached < S) CHECK(ends_with(steps, S));
                    for (const auto& s : steps) {
                        if (s.end == n) continue;  // the prompt end is wherever the user stopped typing
                        if (s.end < S) {
                            CHECK(s.end % 64 == 0);
                        } else {
                            CHECK((s.end - S) % 64 == 0);
                        }
                        if (s.take) {
                            CHECK(ends_with(steps, s.take));
                            CHECK(q4_natural_boundary(s.take, S));
                        }
                    }
                }
            }
        }
    }
    // Every checkpoint length is a chunk end of the run that takes it.
    for (int S : {0, 300}) {
        for (int n : {1500, 3000, 9000, 17000}) {
            for (int cap : {512, 1024}) {
                const auto steps = simulate(Tier2CheckpointPlan::make(&cache, n, 0, S), cap, 0);
                for (const auto& s : steps) {
                    if (s.take) CHECK(ends_with(steps, s.take));
                    if (s.take && S == 0) CHECK(q4_natural_boundary(s.take, 0));
                }
            }
        }
    }
    // Natural-boundary predicate: multiples of 64, or S + 64k once a split is declared.
    CHECK(q4_natural_boundary(0, 0) && q4_natural_boundary(64, 0) && q4_natural_boundary(8192, 0));
    CHECK(!q4_natural_boundary(1, 0) && !q4_natural_boundary(1500, 0) && !q4_natural_boundary(63, 0));
    CHECK(q4_natural_boundary(300, 300) && q4_natural_boundary(1324, 300) && q4_natural_boundary(256, 300));
    CHECK(!q4_natural_boundary(1325, 300) && !q4_natural_boundary(1500, 300) && !q4_natural_boundary(320, 300));
}

// ---------------------------------------------------------------------------
// 9. Prefix cache: branching chat requests hit the system-boundary snapshot and restore it byte-exact
// ---------------------------------------------------------------------------
// Stand-in for the engine state after `tokens`: a byte pattern that depends on every token, so a
// restored snapshot can be compared against what the restoring request expects for its own prefix.
static std::vector<uint8_t> fake_kv(const std::vector<int32_t>& tokens) {
    std::vector<uint8_t> b(tokens.size() * 16u + 64u);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < tokens.size(); ++i) {
        h = (h ^ (uint32_t)tokens[i]) * 16777619u;
        for (int j = 0; j < 16; ++j) b[i * 16u + (size_t)j] = (uint8_t)((h >> (8 * (j & 3))) + j);
    }
    for (size_t j = 0; j < 64; ++j) b[tokens.size() * 16u + j] = (uint8_t)h;
    return b;
}

static std::vector<int32_t> first(const std::vector<int32_t>& v, int len) {
    return std::vector<int32_t>(v.begin(), v.begin() + len);
}

static std::shared_ptr<Q4PrefixEntry> fake_entry(const std::vector<int32_t>& tokens, int len, bool mtp,
                                                 bool dflash, int split_len) {
    auto e = std::make_shared<Q4PrefixEntry>();
    e->tokens = first(tokens, len);
    e->has_mtp = mtp;
    e->has_dflash = dflash;
    e->split_len = split_len;
    e->ranks.resize(1);
    e->ranks[0].len = len;
    e->ranks[0].has_mtp = mtp;
    e->ranks[0].k_cache = {fake_kv(e->tokens)};
    e->ranks[0].v_cache = {fake_kv(e->tokens)};
    e->recompute_bytes();
    return e;
}

static std::vector<int32_t> seq(int base, int n) {
    std::vector<int32_t> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = base + i * 7;
    return v;
}

static void test_mtp_lookahead() {
    Q4PrefixCache cache(true, 64, kHostRam);
    auto a = seq(42, 2112);
    auto b = a;
    b[2048] = 0; // token zero is a valid lookahead
    xe2::Q4LiveSlotState live;
    live.tokens = first(a, 2048);
    live.valid = live.has_mtp = true;
    int pos = 0;
    std::string reason;
    auto diagnose_live = [&](const std::vector<int>& prompt) {
        live.diagnose_mtp_miss(prompt, {}, xe2::GdnStateDtype::F32, pos, reason);
    };
    CHECK(live.match_strict_prefix(a, true, false) == 0);
    diagnose_live(a);
    CHECK(pos == 2048 && reason == "live_mtp_lookahead_missing");
    live.mtp_next_token = a[2048];
    CHECK(live.match_strict_prefix(a, true, false) == 2048);
    CHECK(live.match_strict_prefix(b, true, false) == 0);
    CHECK(live.match_strict_prefix(b, false, false) == 2048);
    reason.clear();
    pos = 0;
    diagnose_live(a);
    diagnose_live(live.tokens);
    auto different = b;
    different[2047] = 0;
    diagnose_live(different);
    CHECK(pos == 0 && reason.empty());
    diagnose_live(b);
    CHECK(pos == 2048 && reason == "live_mtp_lookahead_mismatch");
    pos = 2049;
    reason = "token_mismatch";
    diagnose_live(b);
    CHECK(pos == 2049 && reason == "token_mismatch");
    live.invalidate();
    CHECK(live.mtp_next_token == -1);

    auto make = [&](const std::vector<int32_t>& tokens, int n) {
        auto e = fake_entry(tokens, n, true, false, 0);
        e->mtp_next_token = tokens[n];
        auto& r = e->ranks[0];
        constexpr int block = xe2::Q4CowBuf::kBlockTokens;
        std::vector<uint8_t> bytes(n, 5);
        r.k_cache[0].assign_flat(bytes.data(), bytes.size(), block);
        bytes.back() = static_cast<uint8_t>(tokens[n]);
        r.mtp_k_cache.assign_flat(bytes.data(), bytes.size(), block);
        r.mtp_v_scale.assign_flat(bytes.data(), bytes.size(), block);
        r.mtp_idx_k_pool.assign_flat(bytes.data(), bytes.size(), block);
        return e;
    };
    auto shorter = make(a, 1024);
    auto left = make(a, 2048);
    auto right = make(b, 2048);
    CHECK(cache.put(left));
    CHECK(!cache.find_best(b, true, false));
    cache.diagnose_miss(b, true, false, 0, {}, pos, reason);
    CHECK(pos == 2048 && reason == "mtp_lookahead_mismatch");
    cache.diagnose_miss(different, true, false, 0, {}, pos, reason);
    CHECK(pos == 2047 && reason == "token_mismatch");
    CHECK(cache.put(shorter));
    CHECK(cache.find_best(a, true, false) == left);
    CHECK(cache.find_best(b, true, false) == shorter);
    CHECK(cache.find_best(b, false, false) == left);
    CHECK(!cache.contains(b, 2048, true, false));
    CHECK(cache.put(right));
    CHECK(cache.find_best(a, true, false) == left);
    CHECK(cache.find_best(b, true, false) == right);
    const auto& l = left->ranks[0];
    const auto& r = right->ranks[0];
    CHECK(l.k_cache[0].blocks[1] == r.k_cache[0].blocks[1]);
    CHECK(l.mtp_k_cache.blocks[0] == shorter->ranks[0].mtp_k_cache.blocks[0]);
    CHECK(l.mtp_k_cache.blocks[0] == r.mtp_k_cache.blocks[0]);
    CHECK(l.mtp_k_cache.blocks[1] != r.mtp_k_cache.blocks[1]);
    CHECK(l.mtp_v_scale.blocks[1] != r.mtp_v_scale.blocks[1]);
    CHECK(l.mtp_idx_k_pool.blocks[1] != r.mtp_idx_k_pool.blocks[1]);
    CHECK(r.mtp_k_cache.blocks[1]->data()[1023] == 0);

    // An unbound pre-fix snapshot may itself have stale MTP rows in earlier
    // blocks. Promoting it for target-only use must not contaminate new entries.
    cache.clear();
    auto legacy = make(a, 2048);
    legacy->mtp_next_token = -1;
    CHECK(cache.put(legacy));
    CHECK(!cache.find_best(a, true, false));
    cache.diagnose_miss(a, true, false, 0, {}, pos, reason);
    CHECK(pos == 2048 && reason == "mtp_lookahead_missing");
    CHECK(cache.find_best(a, false, false) == legacy);
    auto fresh = make(a, 1024);
    CHECK(cache.put(fresh));
    CHECK(fresh->ranks[0].k_cache[0].blocks[0] == legacy->ranks[0].k_cache[0].blocks[0]);
    CHECK(fresh->ranks[0].mtp_k_cache.blocks[0] != legacy->ranks[0].mtp_k_cache.blocks[0]);
}

static void test_cache_branching() {
    Q4PrefixCache cache(true, 64, kHostRam);
    const int S = 320;
    // Chat turns sharing a 320-token system prompt + tool definitions, with different user turns.
    const std::vector<int32_t> sys = seq(1000, S);
    std::vector<int32_t> prompt_a = sys, prompt_b = sys, prompt_c = sys;
    const std::vector<int32_t> ua = seq(9000, 20), ub = seq(7000, 20), uc = seq(5000, 1180);
    prompt_a.insert(prompt_a.end(), ua.begin(), ua.end());
    prompt_b.insert(prompt_b.end(), ub.begin(), ub.end());
    prompt_c.insert(prompt_c.end(), uc.begin(), uc.end());

    // Turn A (cold): nothing to restore; the plan splits the prefill at S and checkpoints there.
    CHECK(cache.find_best(prompt_a, false, false, S) == nullptr);
    Tier2CheckpointPlan pa = Tier2CheckpointPlan::make(&cache, (int)prompt_a.size(), 0, S);
    CHECK(pa.split_at == S);
    auto entry_s = fake_entry(prompt_a, S, false, false, pa.split_len_for(S));
    CHECK(entry_s->split_len == S);
    CHECK(cache.put(entry_s));
    CHECK(cache.contains(prompt_a, S, false, false));
    // A request that declares no system boundary may restore the aligned split snapshot: both runs
    // group those rows in the same plain 64-row blocks.
    const auto unsplit_hit = cache.find_best(prompt_b, false, false, 0);
    CHECK(unsplit_hit && (int)unsplit_hit->tokens.size() == S);

    // Turn B: shares only the system block. It hits the S snapshot with cached_tokens == S, and what it
    // restores is byte-identical to the state of its own first S tokens.
    auto snap_b = cache.find_best(prompt_b, false, false, S);
    CHECK(snap_b != nullptr);
    CHECK(snap_b && (int)snap_b->tokens.size() == S);
    CHECK(snap_b && snap_b->tokens == sys);
    CHECK(snap_b && snap_b->split_len == S);
    CHECK(snap_b && snap_b->ranks[0].len == S && !snap_b->has_mtp && !snap_b->has_dflash);
    CHECK(snap_b && snap_b->ranks[0].k_cache[0] == fake_kv(sys));
    CHECK(snap_b && snap_b->ranks[0].v_cache[0] == fake_kv(first(prompt_b, S)));
    const int cached_b = snap_b ? (int)snap_b->tokens.size() : 0;
    Tier2CheckpointPlan pb = Tier2CheckpointPlan::make(&cache, (int)prompt_b.size(), cached_b, S);
    CHECK(cached_b == S && cached_b > 0);
    CHECK(pb.split_at == 0 && pb.system_len == S);
    const auto steps_b = simulate(pb, 512, cached_b);
    CHECK(steps_b.size() == 1 && steps_b[0].begin == S);
    // ... where its cold run had to prefill everything up to S first.
    const auto cold_b = simulate(Tier2CheckpointPlan::make(&cache, (int)prompt_b.size(), 0, S), 512, 0);
    CHECK(cold_b.size() == 2 && cold_b[0].begin == 0 && cold_b[0].end == S);
    // The stats the HTTP layer reports move with it.
    cache.hits_snap += 1;
    cache.saved_tokens += (uint64_t)cached_b;
    CHECK(cache.hits_snap == 1 && cache.saved_tokens == (uint64_t)S);

    // A third turn (long user message) restores at S and adds a tail snapshot for the turn after it.
    auto snap_c = cache.find_best(prompt_c, false, false, S);
    CHECK(snap_c && (int)snap_c->tokens.size() == S);
    Tier2CheckpointPlan pc = Tier2CheckpointPlan::make(&cache, (int)prompt_c.size(), S, S);
    // 1500 tokens: S = 320, then 832, 1344 (tail: 1436 - 1344 = 92 < 512), 1500.
    CHECK((takes_of(simulate(pc, 512, S)) == std::vector<int>{1344}));
    CHECK(cache.put(fake_entry(prompt_c, 1344, false, false, pc.split_len_for(1344))));
    CHECK(!pc.keep_end_entry(1500));  // its end-of-prompt length is off the grid: not stored
    // Turn D extends turn C: it restores from the tail boundary (1344 = S + 16 * 64), not from S.
    std::vector<int32_t> prompt_d = prompt_c;
    const std::vector<int32_t> ud = seq(3000, 20);
    prompt_d.insert(prompt_d.end(), ud.begin(), ud.end());
    auto snap_d = cache.find_best(prompt_d, false, false, S);
    CHECK(snap_d && (int)snap_d->tokens.size() == 1344);
    CHECK(snap_d && snap_d->ranks[0].k_cache[0] == fake_kv(first(prompt_d, 1344)));
    CHECK(snap_d && snap_d->split_len == S);
    // An unrelated system prompt never matches (strict token prefix required).
    std::vector<int32_t> other = seq(1000, S);
    other[(size_t)(S - 1)] += 1;
    const std::vector<int32_t> ue = seq(9000, 20);
    other.insert(other.end(), ue.begin(), ue.end());
    CHECK(cache.find_best(other, false, false, S) == nullptr);
    // Flags: an MTP or DFlash session never restores a plain snapshot.
    CHECK(cache.find_best(prompt_b, true, false, S) == nullptr);
    CHECK(cache.find_best(prompt_b, false, true, S) == nullptr);
    // An entry equal to the whole prompt is not a prefix hit (>= 1 token must still run for logits).
    auto snap_w = cache.find_best(sys, false, false, S);
    CHECK(snap_w == nullptr);
    // A legacy end-of-prompt snapshot at an arbitrary length is not served to a system-boundary request.
    std::vector<int32_t> prompt_e = sys;
    const std::vector<int32_t> ue2 = seq(6000, 221);  // ends at 541 = S + 221: off the grid
    prompt_e.insert(prompt_e.end(), ue2.begin(), ue2.end());
    CHECK(cache.put(fake_entry(prompt_e, 541, false, false, S)));
    auto snap_e = cache.find_best(prompt_e, false, false, S);
    CHECK(snap_e && (int)snap_e->tokens.size() == S);
    // ... but it still is to a request without a system boundary (historical behaviour).
    CHECK(cache.put(fake_entry(prompt_e, 541, false, false, 0)));
    auto prompt_e2 = prompt_e; prompt_e2.push_back(9999);
    auto snap_e0 = cache.find_best(prompt_e2, false, false, 0);
    CHECK(snap_e0 && (int)snap_e0->tokens.size() == 541);
    // The longest compatible prefix wins.
    std::vector<int32_t> prompt_f = prompt_c;
    const std::vector<int32_t> uf = seq(8000, 300);
    prompt_f.insert(prompt_f.end(), uf.begin(), uf.end());
    auto snap_f = cache.find_best(prompt_f, false, false, S);
    CHECK(snap_f && (int)snap_f->tokens.size() == 1344);
}

// ---------------------------------------------------------------------------
// 10. Split compatibility across different system boundaries
// ---------------------------------------------------------------------------
static void test_split_compat() {
    // Same split, none on both sides: any length (historical end-of-prompt snapshots).
    CHECK(q4_split_compatible(1500, 0, 0));
    CHECK(q4_split_compatible(317, 0, 0));
    // Same system split: only at a natural boundary of that split.
    CHECK(q4_split_compatible(300, 300, 300));
    CHECK(q4_split_compatible(1324, 300, 300));
    CHECK(!q4_split_compatible(1500, 300, 300));
    CHECK(!q4_split_compatible(320, 300, 300));
    CHECK(!q4_split_compatible(301, 300, 300));
    // Different splits: only a 64-row boundary inside the region both processed as plain 64-row blocks.
    CHECK(q4_split_compatible(256, 300, 512));    // 256 <= floor(300 / 64) * 64 and <= floor(512 / 64) * 64
    CHECK(!q4_split_compatible(300, 300, 512));   // not 64-aligned
    CHECK(!q4_split_compatible(320, 300, 512));   // past the plain region of the 300 split
    CHECK(q4_split_compatible(256, 300, 0));      // an unsplit request is plain everywhere
    CHECK(!q4_split_compatible(320, 300, 0));     // ... but these rows were split at 300
    CHECK(q4_split_compatible(256, 0, 300));
    CHECK(!q4_split_compatible(320, 0, 300));     // the request's rows would be split at 300
    CHECK(q4_split_compatible(1024, 0, 3000));
    CHECK(!q4_split_compatible(3000, 0, 3000));
    CHECK(q4_split_compatible(2944, 0, 3000));
    CHECK(!q4_split_compatible(2945, 0, 3000));

    // Regression for the PR #30 system boundary: a raw 1039-token system prompt is checkpointed
    // and served at the numerically neutral 64-row boundary 1024. Exercise the production helper,
    // not a duplicated inline mask.
    const std::vector<int> prompt2048(2048, 0);
    CHECK(xe2::q4_request_split(prompt2048, 1039) == 1024);
    CHECK(xe2::q4_request_split(prompt2048, 2048) == 0);
    CHECK(xe2::q4_request_split(prompt2048, 255) == 0);
    CHECK(xe2::q4_request_split(prompt2048, 256) == 256);
    CHECK(xe2::q4_request_split(prompt2048, 0) == 0);
    const int aligned_system = xe2::q4_request_split(prompt2048, 1039);
    CHECK(aligned_system == 1024);
    CHECK(q4_split_compatible(1024, aligned_system, aligned_system));
    CHECK(q4_split_compatible(8192, aligned_system, aligned_system));
    CHECK(q4_split_compatible(1088, aligned_system, aligned_system));
    CHECK(!q4_split_compatible(8192, aligned_system, 1039));
    CHECK(!q4_split_compatible(1088, aligned_system, 1039));

    Q4PrefixCache cache(true, 64, kHostRam);
    const std::vector<int32_t> sys = seq(1000, 300);
    std::vector<int32_t> big = sys;
    const std::vector<int32_t> more = seq(4000, 212);
    big.insert(big.end(), more.begin(), more.end());  // a 512-token "system" that extends the first one
    const std::vector<int32_t> u = seq(9000, 20);
    big.insert(big.end(), u.begin(), u.end());
    CHECK(cache.put(fake_entry(big, 300, false, false, 300)));
    CHECK(cache.put(fake_entry(big, 256, false, false, 0)));
    // A request whose boundary is 512 gets the plain-region snapshot (256), not the 300-token state that
    // was taken under the 300 split ...
    auto hit512 = cache.find_best(big, false, false, 512);
    CHECK(hit512 && (int)hit512->tokens.size() == 256);
    // ... while a request with the 300 boundary gets the longer one.
    auto hit300 = cache.find_best(big, false, false, 300);
    CHECK(hit300 && (int)hit300->tokens.size() == 300);
}

// ---------------------------------------------------------------------------
// 11. Budget: an oversized snapshot is refused for that key, and the refusal does not
//     poison other lengths. Snapshot bytes are not monotonic in the prefix length: the
//     drafter's kv_ring_bytes clamps at ring_cap_, so a capture refused at N says nothing
//     about N+k. Callers make their own exact estimate before capturing.
// ---------------------------------------------------------------------------
static void test_budget() {
    Q4PrefixCache tiny(true, 1, kHostRam);  // 1 MiB
    CHECK(tiny.enabled() && tiny.max_bytes() == ((size_t)1 << 20));
    std::vector<int32_t> big(300000, 7);
    CHECK(!tiny.put(fake_entry(big, 300000, false, false, 0)));
    CHECK(!tiny.contains(big, 300000, false, false));
    CHECK(!tiny.put(fake_entry(big, 300000, true, false, 0)));
    // A later, longer capture is still attempted rather than pre-filtered out by the refusal above.
    std::vector<int32_t> bigger(400000, 7);
    CHECK(!tiny.put(fake_entry(bigger, 400000, false, false, 0)));
    // Refusals are counted and the largest one recorded, so an operator can see whether the budget
    // is binding. This is the only signal that a snapshot was declined: lookup misses report
    // token_mismatch / mode_mismatch / empty, never a budget reason.
    const Q4CaptureRefusalStats refused = tiny.capture_refusal_stats();
    CHECK(refused.count == 3);
    CHECK(refused.max_bytes > tiny.max_bytes());
    CHECK(refused.max_tokens >= 300000);
    // A cache that never refused reports zero, and the metrics layer omits the series entirely.
    Q4PrefixCache never(true, 64, kHostRam);
    std::vector<int32_t> small(20000, 7);
    CHECK(never.put(fake_entry(small, 20000, false, false, 0)));
    const Q4CaptureRefusalStats clean = never.capture_refusal_stats();
    CHECK(clean.count == 0 && clean.max_bytes == 0 && clean.max_tokens == 0);
    // Refusal is per-entry, so a cache that can hold a smaller key still stores it.
    Q4PrefixCache roomy(true, 4, kHostRam);
    std::vector<int32_t> p(20000, 7);
    CHECK(roomy.put(fake_entry(p, 20000, false, false, 0)));
    CHECK(roomy.size() == 1);
    CHECK(roomy.put(fake_entry(p, 20000, true, false, 0)));  // different flags: a different key
    CHECK(roomy.size() == 2);
    CHECK(roomy.put(fake_entry(p, 20000, false, false, 128)));
    CHECK(roomy.size() == 2);
    CHECK(roomy.contains(p, 20000, false, false));
    CHECK(roomy.contains(p, 20000, true, false));
    CHECK(!roomy.contains(p, 19999, false, false));
    CHECK(!roomy.contains(p, 20001, false, false));
    // Disabled cache: nothing is stored or matched.
    Q4PrefixCache off(false, 64);
    CHECK(!off.put(fake_entry(p, 1000, false, false, 0)));
    CHECK(off.find_best(p, false, false, 0) == nullptr);
    CHECK(!off.should_save(5000, 0));
    roomy.clear();
    CHECK(roomy.size() == 0 && !roomy.contains(p, 20000, false, false));
    // The end-of-prompt gate is unchanged.
    CHECK(roomy.should_save(5000, 0));
    CHECK(!roomy.should_save(5000, 4990));
    CHECK(!roomy.should_save(31, 0));
}

// Tier-2 host-RAM budget: auto stays capped at 4096 MiB; an explicit --prefix-cache-mb may exceed
// that cap up to 25% of MemAvailable. Pure function, so independent of this host's RAM.
static void test_budget_selection() {
    constexpr size_t MiB = 1ULL << 20, GiB = 1ULL << 30;
    const auto sel = &Q4PrefixCache::select_budget_bytes;
    // Auto: min(4096 MiB, 25%).
    CHECK(sel(128 * GiB, -1) == 4096 * MiB);
    CHECK(sel(8 * GiB, -1) == 2 * GiB);
    // Explicit above the auto cap is honoured (the PR #42 report: 8192 MiB clamped to 4096 MiB).
    CHECK(sel(128 * GiB, 8192) == 8192 * MiB);
    CHECK(sel(128 * GiB, 1024) == 1024 * MiB);
    // Explicit is still bounded by 25% of MemAvailable, exactly and with fractional MiB.
    CHECK(sel(128 * GiB, 32768) == 32 * GiB);
    CHECK(sel(128 * GiB, 32769) == 32 * GiB);
    CHECK(sel(8 * GiB, 8192) == 2 * GiB);
    CHECK(sel(8 * GiB + 1024, 8192) == 2 * GiB + 256);
    CHECK(sel(8 * GiB + 4 * MiB + 1024, 2049) == 2049 * MiB);
    // Oversized requests cannot overflow the MiB -> bytes shift.
    CHECK(sel(128 * GiB, 262144) == 32 * GiB);
    CHECK(sel(128 * GiB, std::numeric_limits<int64_t>::max()) == 32 * GiB);
    CHECK(sel(std::numeric_limits<size_t>::max(), std::numeric_limits<int64_t>::max()) == std::numeric_limits<size_t>::max() / 4);
    // Low-RAM guard: below 8 GiB available Tier-2 is off for auto and explicit budgets alike.
    CHECK(sel(8 * GiB - 1, -1) == 0);
    CHECK(sel(8 * GiB - 1, 8192) == 0);
    CHECK(sel(0, 8192) == 0);
    CHECK(sel(128 * GiB, 0) == 0);
    // Constructor paths that never read /proc/meminfo.
    Q4PrefixCache off(false, 8192), zero(true, 0);
    CHECK(!off.enabled() && off.max_bytes() == 0);
    CHECK(zero.enabled() && zero.max_bytes() == 0);  // Tier-1 live reuse stays on with no Tier-2 budget.
}

static void test_multimodal_cache() {
    using namespace xe2;
    const std::array<uint8_t, 3> abc{'a', 'b', 'c'};
    CHECK(sha256_hex(sha256_bytes(abc)) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    std::array<uint8_t, 112> data{};
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i);
    Sha256 streamed;
    streamed.update(std::span(data).first(31));
    streamed.update(std::span(data).subspan(31, 42));
    streamed.update(std::span(data).subspan(73));
    CHECK(sha256_hex(streamed.finish()) ==
          "09373f127d34e61dbbaa8bc4499c87074f2ddb10e1b465f506d7d70a15011979");
    const std::array<uint8_t, 3> abd{'a', 'b', 'd'};
    const Qwen4ImageKey a{sha256_bytes(abc), 3, 4, 4, 4};
    Qwen4ImageKey b = a;
    b.digest = sha256_bytes(abd);
    const std::vector<int32_t> prompt(24, 42);
    const std::vector<Qwen4ImageKey> image_a{a}, image_b{b};
    Q4LiveSlotState live;
    live.tokens.assign(prompt.begin(), prompt.begin() + 16);
    live.images = image_a;
    live.valid = true;
    CHECK(live.match_strict_prefix(prompt, false, false, image_a) == 16);
    CHECK(live.match_strict_prefix(prompt, false, false, image_b) == 0);
    CHECK(live.match_strict_prefix(prompt, false, false) == 0);

    Q4PrefixCache cache(true, 4, kHostRam);
    auto first = fake_entry(prompt, 8, false, false, 0);
    first->images = image_a;
    CHECK(cache.put(first));
    CHECK(cache.find_best(prompt, false, false, 0, image_a) == first);
    CHECK(!cache.find_best(prompt, false, false, 0, image_b));
    auto other = fake_entry(prompt, 8, false, false, 0);
    other->images = image_b;
    CHECK(cache.put(other));
    CHECK(cache.size() == 2 && cache.find_best(prompt, false, false, 0, image_a) == first);
    CHECK(cache.find_best(prompt, false, false, 0, image_b) == other);

    Qwen4ImageKey next = a;
    next.prompt_pos = 11;
    const std::vector<Qwen4ImageKey> both{a, next};
    auto longest = fake_entry(prompt, 16, false, false, 0);
    longest->images = both;
    CHECK(cache.put(longest));
    CHECK(cache.find_best(prompt, false, false, 0, both) == longest);
    next.digest = b.digest;
    const std::vector<Qwen4ImageKey> substitution{a, next};
    CHECK(cache.find_best(prompt, false, false, 0, substitution) == first);
    CHECK(q4_image_prefix_boundary(both, 11, false));
    CHECK(!q4_image_prefix_boundary(both, 11, true));
    CHECK(!q4_image_prefix_boundary(both, 12, false));
    CHECK(q4_image_prefix_boundary(both, 15, false));
    CHECK(!q4_match_prefix_images(image_a, both, 12, false));
    live.invalidate();
    CHECK(live.images.empty());
}

// The fields Tier2CheckpointPlan::make sets once the host budget is non-zero. make() itself returns
// an empty plan when MemAvailable is under 8 GiB (every explicit budget is clamped to 0), so the
// chunk decision is checked against this plan directly.
static Tier2CheckpointPlan funded_plan(int n, int cached, int system_prefix) {
    Tier2CheckpointPlan p;
    p.n_prompt = n;
    if (system_prefix >= Tier2CheckpointPlan::kMinSystemPrefix && system_prefix < n) {
        const int aligned = system_prefix & ~63;
        if (aligned >= Tier2CheckpointPlan::kMinSystemPrefix) {
            p.system_len = aligned;
            if (cached < aligned) p.split_at = aligned;
        }
    }
    p.can_save = q4_natural_boundary(cached, p.system_len);
    p.tail_on = p.can_save && (n > p.system_len + Tier2CheckpointPlan::kTailMargin) &&
                !q4_natural_boundary(n, p.system_len);
    p.next_ladder = p.can_save ? Tier2CheckpointPlan::kLadderBase : 0;
    return p;
}

static Qwen4ImageKey image_key(const char* bytes, int pos, int ntok) {
    Qwen4ImageKey k;
    k.digest = xe2::sha256_bytes(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bytes), 3));
    k.prompt_pos = pos;
    k.num_tokens = ntok;
    k.grid_h = 4;
    k.grid_w = 4;
    return k;
}

// End-of-prompt snapshot length from Q4PrefillCheckpoint, assuming should_save is true.
static int end_snapshot_len(int n, std::span<const Qwen4ImageKey> images) {
    int pos = 0;
    if (q4_natural_boundary(n, 0)) pos = n;
    else if (n <= Tier2CheckpointPlan::kTailMargin) pos = n >= 33 ? n - 1 : n;
    if (pos > 0 && q4_image_prefix_boundary(images, pos, false)) return pos;
    return 0;
}

// Lengths a funded cache would store for one prefill, using the same chunk rule as the sessions.
static std::vector<int> prefill_snapshots(const std::vector<int32_t>& prompt,
                                          std::span<const Qwen4ImageKey> images, int cap,
                                          int system_prefix, bool mtp) {
    Tier2CheckpointPlan plan = funded_plan((int)prompt.size(), 0, system_prefix);
    std::vector<int> stored;
    const int n = plan.n_prompt;
    int pos = 0;
    while (pos < n) {
        int ch = plan.system_len > 0 ? plan.clamp_chunk_end(pos, std::min(cap, n - pos))
                                     : std::min(cap, n - pos);
        // Short prompts still force the end checkpoint one token early. No image list changes that
        // unless the forced position itself cuts an image (then Q4PrefillCheckpoint stores nothing
        // and chunk_size stays natural).
        if (plan.system_len == 0) {
            const int end_at = end_snapshot_len(n, images);
            if (end_at > pos && end_at < n && n <= Tier2CheckpointPlan::kTailMargin) ch = std::min(ch, end_at - pos);
        }
        ch = q4_vision_chunk_tokens(pos, ch, cap, images, mtp, plan);
        const bool last = (pos + ch == n);
        if (!last) {
            const int take = plan.checkpoint_len(pos + ch, cap);
            if (take > 0 && q4_image_prefix_boundary(images, take, mtp)) stored.push_back(take);
        }
        pos += ch;
    }
    const int end_at = (plan.system_len == 0) ? end_snapshot_len(n, images) : 0;
    if (end_at > 0 && end_at < n) stored.push_back(end_at);
    if (plan.system_len > 0 && plan.keep_end_entry(n) && q4_image_prefix_boundary(images, n, mtp)) stored.push_back(n);
    return stored;
}

// find_best's accept rule for one stored prefix of `prompt` (same tokens, image keys may differ).
static int restore_len(const std::vector<int>& stored, const std::vector<int32_t>& base,
                       std::span<const Qwen4ImageKey> stored_images, const std::vector<int32_t>& prompt,
                       std::span<const Qwen4ImageKey> requested, bool mtp) {
    int best = 0;
    for (int len : stored) {
        if (len <= 0 || len >= (int)prompt.size() || len > (int)base.size() || len <= best) continue;
        if (std::memcmp(base.data(), prompt.data(), (size_t)len * sizeof(int32_t)) != 0) continue;
        const auto prefix = q4_prefix_images(stored_images, len);
        if (q4_match_prefix_images(prefix, requested, len, mtp)) best = len;
    }
    return best;
}

static void test_vision_cache_engagement() {
    // Text chunking is untouched: an empty image list never pulls a chunk back.
    {
        Tier2CheckpointPlan once = funded_plan(3400, 0, 0);
        std::vector<int> ends;
        for (int pos = 0; pos < 3400;) {
            int ch = std::min(2048, 3400 - pos);
            ch = q4_vision_chunk_tokens(pos, ch, 2048, {}, false, once);
            ends.push_back(pos + ch);
            pos += ch;
        }
        CHECK((ends == ends_of(simulate(funded_plan(3400, 0, 0), 2048, 0))));
    }

    // Qwen vision tokens for a factor-32 grid: (side/32)^2. The probe's question is a short tail,
    // so the image covers every 64-row boundary strictly inside the prompt. Nothing is stored, and
    // an identical resend is not a strict prefix of the live slot (that slot holds prompt + generation).
    struct ProbeShape { const char* name; int side_tokens; };
    const ProbeShape probes[] = {{"576", 18 * 18}, {"1024", 32 * 32}, {"1536", 48 * 48}, {"2048", 64 * 64}};
    for (const auto& shape : probes) {
        const int header = 24;   // chat template before <|image_pad|>
        const int trailer = 20;  // vision_end + question + generation prompt
        const int image_at = header;
        const int n = header + shape.side_tokens + trailer;
        std::vector<int32_t> prompt = seq(11, n);
        const Qwen4ImageKey red = image_key("red", image_at, shape.side_tokens);
        const Qwen4ImageKey blue = image_key("blu", image_at, shape.side_tokens);
        const std::vector<Qwen4ImageKey> keys{red};
        const auto stored = prefill_snapshots(prompt, keys, 2048, 0, false);
        CHECK(stored.empty());
        CHECK(restore_len(stored, prompt, keys, prompt, keys, false) == 0);
        CHECK(restore_len(stored, prompt, keys, prompt, std::vector<Qwen4ImageKey>{blue}, false) == 0);
        // Live slot after generation is longer than the resend, so it misses. A true extension hits,
        // and only for the same image bytes.
        xe2::Q4LiveSlotState live;
        live.tokens = prompt;
        live.tokens.push_back(99);
        live.images = keys;
        live.valid = true;
        CHECK(live.match_strict_prefix(prompt, false, false, keys) == 0);
        std::vector<int32_t> extended = live.tokens;
        extended.push_back(100);
        CHECK(live.match_strict_prefix(extended, false, false, keys) == (int)live.tokens.size());
        CHECK(live.match_strict_prefix(extended, false, false, std::vector<Qwen4ImageKey>{blue}) == 0);
        (void)shape.name;
    }

    // A short system prompt is not a Tier-2 boundary (minimum 256). Same miss as the probe.
    {
        const int n = 24 + 324 + 20;
        std::vector<int32_t> prompt = seq(11, n);
        const std::vector<Qwen4ImageKey> keys{image_key("red", 24, 324)};
        const auto stored = prefill_snapshots(prompt, keys, 2048, 100, false);
        CHECK(stored.empty());
        CHECK(xe2::q4_request_split(prompt, 100) == 0);
        CHECK(restore_len(stored, prompt, keys, prompt, keys, false) == 0);
    }

    // A system block of at least 256 tokens snapshots before the image. The follow-up restores it.
    {
        const int n = 400;
        std::vector<int32_t> prompt = seq(11, n);
        const std::vector<Qwen4ImageKey> keys{image_key("red", 300, 40)};
        const auto stored = prefill_snapshots(prompt, keys, 2048, 300, false);
        CHECK((stored == std::vector<int>{256}));
        CHECK(restore_len(stored, prompt, keys, prompt, keys, false) == 256);
        const std::vector<Qwen4ImageKey> other{image_key("blu", 300, 40)};
        // The system snapshot contains no image, so a different picture still restores the system block.
        CHECK(restore_len(stored, prompt, keys, prompt, other, false) == 256);
    }

    // Changelog geometry: the image ends before token 2048 and the prompt is longer than 2112, so the
    // first prefill chunk (2048) is an image-safe tail boundary. An identical resend restores 2048.
    // A different image with the same token ids does not.
    {
        const int n = 2200;
        std::vector<int32_t> prompt = seq(11, n);
        const Qwen4ImageKey red = image_key("red", 24, 256);
        const Qwen4ImageKey blue = image_key("blu", 24, 256);
        const std::vector<Qwen4ImageKey> keys{red};
        const auto stored = prefill_snapshots(prompt, keys, 2048, 0, false);
        CHECK((stored == std::vector<int>{2048}));
        CHECK(restore_len(stored, prompt, keys, prompt, keys, false) == 2048);
        CHECK(restore_len(stored, prompt, keys, prompt, std::vector<Qwen4ImageKey>{blue}, false) == 0);
        std::vector<int32_t> longer = prompt;
        longer.push_back(5);
        CHECK(restore_len(stored, prompt, keys, longer, keys, false) == 2048);
    }

    // One prefill chunk, but the image ends more than 64 tokens before the prompt. The tail boundary
    // after the image is kept, so an identical resend restores it. A short trailer (the probe) has
    // no such boundary; this is the same image with a longer question.
    {
        const int n = 800;
        std::vector<int32_t> prompt = seq(11, n);
        const Qwen4ImageKey red = image_key("red", 24, 256); // [24, 280)
        const Qwen4ImageKey blue = image_key("blu", 24, 256);
        const std::vector<Qwen4ImageKey> keys{red};
        const auto stored = prefill_snapshots(prompt, keys, 2048, 0, false);
        CHECK((stored == std::vector<int>{704}));
        CHECK(restore_len(stored, prompt, keys, prompt, keys, false) == 704);
        CHECK(restore_len(stored, prompt, keys, prompt, std::vector<Qwen4ImageKey>{blue}, false) == 0);
    }

    // The bug: a 2048-token chunk ends inside the image, and the last chunk would swallow the only
    // image-safe tail boundary. The chunk stops on that boundary, so a resend restores the image.
    {
        const int image_at = 32;
        const int image_tokens = 3000; // image occupies [32, 3032)
        const int n = 3400;
        std::vector<int32_t> prompt = seq(11, n);
        const Qwen4ImageKey red = image_key("red", image_at, image_tokens);
        const Qwen4ImageKey blue = image_key("blu", image_at, image_tokens);
        const std::vector<Qwen4ImageKey> keys{red};
        CHECK(!q4_image_prefix_boundary(keys, 2048, false));
        // 3400 - 64 = 3336, so the latest 64-row boundary in the tail window is 3328.
        CHECK(q4_image_prefix_boundary(keys, 3328, false));
        const auto stored = prefill_snapshots(prompt, keys, 2048, 0, false);
        CHECK((stored == std::vector<int>{3328}));
        CHECK(restore_len(stored, prompt, keys, prompt, keys, false) == 3328);
        CHECK(restore_len(stored, prompt, keys, prompt, std::vector<Qwen4ImageKey>{blue}, false) == 0);
        // A question that diverges before the snapshot (right after the image) does not reuse it.
        std::vector<int32_t> other_question = prompt;
        other_question[3032] ^= 1;
        CHECK(restore_len(stored, prompt, keys, other_question, keys, false) == 0);
        // The same prefix extended past the snapshot does.
        std::vector<int32_t> follow = prompt;
        follow.push_back(8);
        CHECK(restore_len(stored, prompt, keys, follow, keys, false) == 3328);
    }

    // Short prompt, image finished well before the forced n-1 snapshot: an identical resend hits.
    // The same length with the image covering that token stores nothing.
    {
        std::vector<int32_t> prompt = seq(11, 50);
        const std::vector<Qwen4ImageKey> early{image_key("red", 3, 4)};
        const auto stored = prefill_snapshots(prompt, early, 2048, 0, false);
        CHECK((stored == std::vector<int>{49}));
        CHECK(restore_len(stored, prompt, early, prompt, early, false) == 49);
        const std::vector<Qwen4ImageKey> late{image_key("red", 10, 40)}; // [10, 50) covers token 49
        CHECK(prefill_snapshots(prompt, late, 2048, 0, false).empty());
        CHECK(restore_len({}, prompt, late, prompt, late, false) == 0);
    }
}

static void test_dflash_long_tier2_ingest() {
    using namespace xe2;
    constexpr int W = 2048;
    Q4PrefixCache cache(true, 64, kHostRam);

    auto simulate_dflash = [&](int n_prompt, int cached_tokens, int sys_raw, int chunk_cap, bool cache_on,
                               std::vector<int>& saved_out, int& total_ingested_out) {
        saved_out.clear();
        total_ingested_out = 0;
        Tier2CheckpointPlan plan = Tier2CheckpointPlan::make(cache_on ? &cache : nullptr, n_prompt, cached_tokens, sys_raw);
        Q4DFlashIngestTracker tracker = Q4DFlashIngestTracker::from_cached(cached_tokens, W);
        // Ground-truth ring buffer storing which token position sits in each ring slot `p % W`.
        std::vector<int> ring(W, -1);
        if (cached_tokens > 0) {
            for (int p = std::max(0, cached_tokens - W); p < cached_tokens; ++p) ring[p % W] = p;
        }
        auto verify_ring = [&](int at_len) {
            const int lo = std::max(0, at_len - W);
            for (int p = lo; p < at_len; ++p) {
                if (ring[p % W] != p) return false;
            }
            return true;
        };

        int pos = cached_tokens;
        while (pos < n_prompt) {
            const int ch = (plan.system_len > 0)
                ? plan.clamp_chunk_end(pos, std::min(chunk_cap, n_prompt - pos))
                : std::min(chunk_cap, n_prompt - pos);
            const int end = pos + ch;
            int first = 0, last = 0;
            if (Q4DFlashIngestTracker::chunk_span(pos, end, plan, n_prompt, W, chunk_cap, cache_on, first, last)) {
                CHECK(first >= pos && last <= end && first < last);
                for (int p = first; p < last; ++p) ring[p % W] = p;
                total_ingested_out += (last - first);
                tracker.record_ingest(first, last);
            }
            if (end < n_prompt && cache_on) {
                const int take = plan.checkpoint_len(end, chunk_cap);
                if (take > 0) {
                    CHECK(tracker.ring_complete(take, W));
                    CHECK(verify_ring(take));
                    saved_out.push_back(take);
                }
            }
            pos = end;
        }
        CHECK(tracker.ring_complete(n_prompt, W));
        CHECK(verify_ring(n_prompt));
    };

    // 1. 124K coding chat (non-64-aligned prompt + 12K system prompt): saves system, ladder, AND tail!
    {
        std::vector<int> saved;
        int ingested = 0;
        const int n_prompt = 124017;
        const int sys_raw = 12000; // aligned S = 11968
        simulate_dflash(n_prompt, 0, sys_raw, 512, true, saved, ingested);
        // System split (11968), ladder rungs (16576, 32960, 65728), and tail (123648 or 123904) all captured!
        CHECK(std::find(saved.begin(), saved.end(), 11968) != saved.end());
        CHECK(!saved.empty() && saved.back() >= n_prompt - 512 - 64 && saved.back() < n_prompt - 64);
        CHECK(ingested < 20000); // skips unused middle tokens while capturing every checkpoint!

        // Follow-up turn (e.g., <think> stripped, prompt extended by 780 tokens) restores the tail checkpoint.
        const int tail_len = saved.back();
        std::vector<int> saved2;
        int ingested2 = 0;
        simulate_dflash(n_prompt + 780, tail_len, sys_raw, 512, true, saved2, ingested2);
        CHECK(!saved2.empty() && saved2.back() >= (n_prompt + 780) - 512 - 64);
        CHECK(ingested2 == (n_prompt + 780) - tail_len);
    }

    // 2. Unsplit (> 2048) prompt with no system boundary: saves ladder + tail checkpoints cleanly.
    {
        std::vector<int> saved;
        int ingested = 0;
        simulate_dflash(16500, 0, 0, 512, true, saved, ingested);
        CHECK((saved == std::vector<int>{8192, 16384}));
    }

    // 3. Cache disabled: ingests only the final sliding_window tokens, saves nothing.
    {
        std::vector<int> saved;
        int ingested = 0;
        simulate_dflash(124017, 0, 12000, 512, false, saved, ingested);
        CHECK(saved.empty());
        CHECK(ingested == W);
    }

    // 4. Short prompt (< sliding_window) with system split: ingests all tokens, saves system checkpoint.
    {
        std::vector<int> saved;
        int ingested = 0;
        simulate_dflash(1500, 0, 320, 512, true, saved, ingested);
        CHECK((saved == std::vector<int>{320, 1344}));
        CHECK(ingested == 1500);
    }

    // 5. Restored just before prompt end (gap < chunk_cap): ring stays complete with no mid-prompt saves needed.
    {
        std::vector<int> saved;
        int ingested = 0;
        simulate_dflash(124017, 123968, 12000, 512, true, saved, ingested);
        CHECK(saved.empty());
        CHECK(ingested == 124017 - 123968);
    }
}

static void test_cow_dedup_and_miss_inspector() {
    // 1. COW block deduplication across ladder rungs (8K -> 16K -> 32K) shares 100% of prefix blocks!
    constexpr size_t kHostRam = 64ULL << 30;
    Q4PrefixCache cache(true, 64, kHostRam); // 64 MiB budget
    constexpr size_t kBlkBytes = 65536;      // synthetic 64 KiB per 1024-token block (4 MiB @ 32K)
    auto make_cow_entry = [&](int len, int tok_bias = 0) {
        auto e = std::make_shared<Q4PrefixEntry>();
        e->tokens.resize(len);
        for (int i = 0; i < len; ++i) e->tokens[i] = 1000 + i + (i >= 4096 ? tok_bias : 0);
        e->ranks.resize(1);
        e->ranks[0].len = len;
        e->ranks[0].k_cache.resize(1);
        e->ranks[0].v_cache.resize(1);
        std::vector<uint8_t> raw((size_t)(len / xe2::Q4CowBuf::kBlockTokens) * kBlkBytes, 0x5A);
        e->ranks[0].k_cache[0].assign_flat(raw.data(), raw.size(), kBlkBytes);
        e->ranks[0].v_cache[0].assign_flat(raw.data(), raw.size(), kBlkBytes);
        return e;
    };

    auto e8  = make_cow_entry(8192);
    auto e16 = make_cow_entry(16384);
    auto e32 = make_cow_entry(32768);
    CHECK(cache.put(e8));
    const size_t bytes_after_8 = cache.cur_bytes();
    CHECK(cache.put(e16));
    CHECK(cache.put(e32));
    // All 8 blocks of e8 and 16 blocks of e16 must share pointers with e32!
    CHECK(e32->ranks[0].k_cache[0].blocks[0].get() == e8->ranks[0].k_cache[0].blocks[0].get());
    CHECK(e32->ranks[0].k_cache[0].blocks[7].get() == e8->ranks[0].k_cache[0].blocks[7].get());
    CHECK(e32->ranks[0].k_cache[0].blocks[15].get() == e16->ranks[0].k_cache[0].blocks[15].get());
    // Exact COW accounting: only 32 unique K+V blocks + non-COW metadata (tokens) of e8+e16+e32!
    const size_t expected_dedup = (size_t)32 * kBlkBytes * 2 + e8->non_cow_bytes() + e16->non_cow_bytes() + e32->non_cow_bytes();
    const size_t naive_sum = e8->total_bytes + e16->total_bytes + e32->total_bytes;
    CHECK(cache.cur_bytes() == expected_dedup);
    CHECK(cache.cur_bytes() < naive_sum * 2 / 3);
    CHECK(bytes_after_8 > 0 && cache.cur_bytes() >= e32->total_bytes);

    // Diverging branch at token 4096 shares blocks [0..3] and keeps blocks [4..7] distinct!
    auto e8_branch = make_cow_entry(8192, /*tok_bias=*/999);
    CHECK(cache.put(e8_branch));
    CHECK(e8_branch->ranks[0].k_cache[0].blocks[3].get() == e8->ranks[0].k_cache[0].blocks[3].get());
    CHECK(e8_branch->ranks[0].k_cache[0].blocks[4].get() != e8->ranks[0].k_cache[0].blocks[4].get());

    // 2. Cache-Miss Inspector: exact first diverging token index and reason!
    int miss_pos = -1;
    std::string miss_reason;
    std::vector<int> q = e8->tokens;
    q.push_back(777);
    // Asking for MTP when only non-MTP entry is stored -> mode_mismatch_mtp at exact entry len!
    cache.diagnose_miss(q, /*need_mtp=*/true, /*need_dflash=*/false, 0, {}, miss_pos, miss_reason);
    CHECK(miss_pos == 8192 && miss_reason == "mode_mismatch_mtp");

    // Mutate token 123 -> token_mismatch at exact pos 123!
    std::vector<int> q2 = e8->tokens;
    q2[123] = -999;
    cache.diagnose_miss(q2, false, false, 0, {}, miss_pos, miss_reason);
    CHECK(miss_pos == 123 && miss_reason == "token_mismatch");

    // Empty cache -> empty at pos 0!
    cache.clear();
    CHECK(cache.cur_bytes() == 0);
    cache.diagnose_miss(q2, false, false, 0, {}, miss_pos, miss_reason);
    CHECK(miss_pos == 0 && miss_reason == "empty");
}

// #55: two chats share only the chat-template header. When one chat's snapshot is refused or evicted, its
// follow-up used to be reported as token_mismatch at the end of that header (position 19 on the B65 run),
// the same answer as for an unrelated prompt. The inspector must name the dropped snapshot instead.
static void test_miss_inspector_names_dropped_snapshots() {
    constexpr int kHeader = 19;
    const std::vector<int32_t> header = seq(100, kHeader);
    auto chat = [&](int base, int body) {
        std::vector<int32_t> t = header;
        const std::vector<int32_t> b = seq(base, body);
        t.insert(t.end(), b.begin(), b.end());
        return t;
    };
    auto follow_up = [&](const std::vector<int32_t>& t) {
        std::vector<int32_t> f = t;
        const std::vector<int32_t> more = seq(50000, 27);
        f.insert(f.end(), more.begin(), more.end());
        return std::vector<int>(f.begin(), f.end());
    };
    const std::vector<int32_t> a = chat(3000, 20000), b = chat(9000, 20000), unrelated = chat(500000, 20000);
    int pos = -1;
    std::string reason;

    // Budget fits one 20K-token snapshot (about 0.7 MiB of fake KV) but not two.
    const size_t one = fake_entry(a, (int)a.size(), false, false, 0)->total_bytes;
    Q4PrefixCache cache(true, 1, kHostRam);
    CHECK(cache.max_bytes() >= one && cache.max_bytes() < 2 * one);
    CHECK(cache.put(fake_entry(a, (int)a.size(), false, false, 0)));

    // B arrives after A and evicts it: A's follow-up reports the eviction at A's own length.
    CHECK(cache.put(fake_entry(b, (int)b.size(), false, false, 0)));
    CHECK(cache.find_best(follow_up(a), false, false, 0) == nullptr);
    cache.diagnose_miss(follow_up(a), false, false, 0, {}, pos, reason);
    CHECK(pos == (int)a.size() && reason == "evicted_by_budget");
    // B itself still hits, and an unrelated chat is still a plain token mismatch at the shared header.
    CHECK(cache.find_best(follow_up(b), false, false, 0) != nullptr);
    cache.diagnose_miss(follow_up(unrelated), false, false, 0, {}, pos, reason);
    CHECK(pos == kHeader && reason == "token_mismatch");

    // Storing A again clears the claim, so a later miss is not blamed on an eviction that was repaired.
    CHECK(cache.put(fake_entry(a, (int)a.size(), false, false, 0)));
    CHECK(cache.find_best(follow_up(a), false, false, 0) != nullptr);
    cache.diagnose_miss(follow_up(b), false, false, 0, {}, pos, reason);
    CHECK(pos == (int)b.size() && reason == "evicted_by_budget");
    CHECK(cache.put(fake_entry(b, (int)b.size(), false, false, 0)));
    // Both put() calls above evicted the other chat again; only the newest drop may be reported for it.
    cache.diagnose_miss(follow_up(a), false, false, 0, {}, pos, reason);
    CHECK(pos == (int)a.size() && reason == "evicted_by_budget");

    // A snapshot larger than the whole budget is refused: the follow-up says so rather than blaming the header.
    Q4PrefixCache tiny(true, 1, kHostRam);
    const std::vector<int32_t> big = chat(1000, 300000);
    CHECK(tiny.put(fake_entry(a, (int)a.size(), false, false, 0)));
    CHECK(!tiny.put(fake_entry(big, (int)big.size(), false, false, 0)));
    tiny.diagnose_miss(follow_up(big), false, false, 0, {}, pos, reason);
    CHECK(pos == (int)big.size() && reason == "capture_refused");

    // A dropped snapshot built for MTP does not explain a miss for a request that cannot use it differently:
    // the mode flags must match what find_best would have required.
    Q4PrefixCache modes(true, 1, kHostRam);
    CHECK(modes.put(fake_entry(a, (int)a.size(), false, false, 0)));
    CHECK(modes.put(fake_entry(b, (int)b.size(), true, false, 0)));
    modes.diagnose_miss(follow_up(a), /*need_mtp=*/true, false, 0, {}, pos, reason);
    CHECK(reason != "evicted_by_budget");
    modes.diagnose_miss(follow_up(a), /*need_mtp=*/false, false, 0, {}, pos, reason);
    CHECK(pos == (int)a.size() && reason == "evicted_by_budget");

    // The record is bounded: 100 distinct dropped chats keep memory flat and the newest stay reportable.
    Q4PrefixCache churn(true, 1, kHostRam);
    std::vector<std::vector<int32_t>> chats;
    for (int i = 0; i < 100; ++i) {
        chats.push_back(chat(30000 + i * 5000, 20000));
        CHECK(churn.put(fake_entry(chats.back(), (int)chats.back().size(), false, false, 0)));
    }
    churn.diagnose_miss(follow_up(chats[98]), false, false, 0, {}, pos, reason);
    CHECK(pos == (int)chats[98].size() && reason == "evicted_by_budget");
    churn.diagnose_miss(follow_up(chats[0]), false, false, 0, {}, pos, reason);
    CHECK(pos == kHeader && reason == "token_mismatch"); // forgotten, and honestly unexplained

    churn.clear();
    churn.diagnose_miss(follow_up(chats[98]), false, false, 0, {}, pos, reason);
    CHECK(pos == 0 && reason == "empty");
}

// Resident set size of this process in bytes (Linux /proc/self/statm), 0 when unavailable.
static size_t self_rss_bytes() {
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (!f) return 0;
    unsigned long size = 0, resident = 0;
    const int n = std::fscanf(f, "%lu %lu", &size, &resident);
    std::fclose(f);
    return n == 2 ? (size_t)resident * (size_t)sysconf(_SC_PAGESIZE) : 0;
}

static void test_page_backed_cow_blocks() {
    // 1. Q4PageAllocator: page-aligned, zero-filled storage; resize default-initialises on top of zero pages.
    {
        xe2::Q4PageBytes b(3 * 4096 + 17);
        CHECK(((uintptr_t)b.data() % 4096) == 0);
        bool zero = true;
        for (uint8_t v : b) zero &= (v == 0);
        CHECK(zero);
        b.assign(b.size(), 0xA5);
        CHECK(b.front() == 0xA5 && b.back() == 0xA5);
        xe2::Q4PageBytes empty;
        CHECK(empty.empty() && empty.data() == nullptr);
    }
    // 2. Freed COW blocks go back to the kernel at once (no allocator heap holds them).
    const size_t rss0 = self_rss_bytes();
    if (rss0 == 0) return; // no /proc: nothing more to measure
    constexpr size_t kBig = 96ULL << 20;
    {
        std::vector<uint8_t> raw(kBig, 0x3C);
        xe2::Q4CowBuf buf;
        buf.assign_flat(raw.data(), raw.size(), 512 * 1024); // 192 blocks of 512 KiB, like INT8 QSA KV
        CHECK(buf.blocks.size() == kBig / (512 * 1024));
        CHECK(buf == raw);
        raw.clear();
        raw.shrink_to_fit();
        const size_t rss_held = self_rss_bytes();
        CHECK(rss_held >= rss0 + kBig - (8ULL << 20));
        buf.clear();
        const size_t rss_freed = self_rss_bytes();
        CHECK(rss_freed + kBig - (8ULL << 20) <= rss_held);
    }
    // 3. Entries the prefix cache evicts release their KV blocks before put() returns.
    {
        constexpr size_t kHostRam = 64ULL << 30;
        Q4PrefixCache cache(true, 64, kHostRam); // 64 MiB budget: one 40 MiB entry fits, two do not
        auto make_entry = [](int bias) {
            auto e = std::make_shared<Q4PrefixEntry>();
            e->tokens.resize(4096);
            for (int i = 0; i < 4096; ++i) e->tokens[i] = bias + i;
            e->ranks.resize(1);
            e->ranks[0].len = 4096;
            e->ranks[0].k_cache.resize(1);
            std::vector<uint8_t> raw(40ULL << 20, (uint8_t)bias);
            e->ranks[0].k_cache[0].assign_flat(raw.data(), raw.size(), 512 * 1024);
            return e;
        };
        CHECK(cache.put(make_entry(1)));
        const size_t rss_one = self_rss_bytes();
        CHECK(cache.put(make_entry(100000)));
        CHECK(cache.size() == 1);
        const size_t rss_after_evict = self_rss_bytes();
        CHECK(rss_after_evict <= rss_one + (8ULL << 20));
        cache.clear();
        CHECK(self_rss_bytes() + (32ULL << 20) <= rss_after_evict);
    }
}

int main() {
    SECTION("INT8 tier tags: int8_g128 / int8_had128, VNNI (0,0) and unknown pairs rejected", test_tags);
    SECTION("fail-closed module validation: accept matrix + one reason per contract violation", test_validation);
    SECTION("config.json declaration: checkpoint default, per-module tiers, bits contradictions, malformed", test_tier_table);
    SECTION("quantisation math: BF16 RNE, rint/clamp, int8_g128 and per-row round trips", test_quant_math);
    SECTION("Hadamard: Sylvester definition, involution, weight-fold identity, block-local TP shard", test_hadamard);
    SECTION("TP sharding: column, gate|up and row-parallel shards equal the full tensor bit for bit", test_tp_sharding);
    SECTION("Tier-2 plan: system split, ladder rungs, tail boundary, off-grid runs, inactive cache", test_plan);
    SECTION("chunking invariant: every boundary and checkpoint is a 64-row GDN boundary", test_chunk_invariant);
    SECTION("prefix cache: branching chat turns hit the system snapshot and restore it byte-exact", test_cache_branching);
    SECTION("MTP lookahead protects live slots, snapshot branches and COW boundaries", test_mtp_lookahead);
    SECTION("split compatibility across different system boundaries", test_split_compat);
    SECTION("budget: oversized snapshots refused per key, without poisoning other lengths", test_budget);
    SECTION("budget selection: auto 4096 MiB cap, explicit up to 25% MemAvailable, overflow-safe", test_budget_selection);
    SECTION("vision prefix cache keys: image identity, substitutions, and span boundaries", test_multimodal_cache);
    SECTION("vision prefix engagement: probe shapes miss, image-safe tail hits, distinct images miss", test_vision_cache_engagement);
    SECTION("DFlash-2 long (>2048) Tier-2 ingest: system, ladder, and tail rings stay bit-exact", test_dflash_long_tier2_ingest);
    SECTION("COW Tier-2 KV block deduplication & Cache-Miss Inspector (#50)", test_cow_dedup_and_miss_inspector);
    SECTION("Cache-Miss Inspector names refused and evicted snapshots instead of the shared header (#55)",
            test_miss_inspector_names_dropped_snapshots);
    SECTION("page-backed COW blocks: zero-filled, and freed or evicted snapshots leave the resident set",
            test_page_backed_cow_blocks);

    std::printf("%s: %d checks passed, %d failed\n", g_fail ? "FAILED" : "ALL PASSED", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
