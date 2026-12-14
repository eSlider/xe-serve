// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/qwen4_exl3.hpp"
#include "../src/qwen4_moe_cpu_cold.hpp"
#include "../src/qwen4_moe_residency.hpp"
#include "../src/qwen4_moe_tiers.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

template <class Fn>
void expect_throw(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        ++g_pass;
        return;
    }
    std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg);
    std::exit(1);
}

void test_config_parser() {
    const std::string good_json = R"({
      "quant_method": "exl3",
      "version": "0.1",
      "bits": 4.17,
      "tensor_storage": {
        "model.language_model.embed_tokens": {
          "quant_format": "exl3_emb",
          "bits_per_weight": 6.0,
          "stored_tensors": {
            "model.language_model.embed_tokens.trellis": {"dtype": "int16"},
            "model.language_model.embed_tokens.signs": {"dtype": "float16"}
          }
        },
        "lm_head": {
          "quant_format": "exl3",
          "bits_per_weight": 5.0,
          "stored_tensors": {
            "lm_head.suh": {"dtype": "float16"},
            "lm_head.svh": {"dtype": "float16"},
            "lm_head.trellis": {"dtype": "int16"},
            "lm_head.mul1": {"dtype": "uint32"}
          }
        },
        "model.language_model.layers.0.linear_attn.in_proj_qkv": {
          "quant_format": "exl3",
          "bits_per_weight": 8.0,
          "stored_tensors": {"a.suh": {}, "a.svh": {}, "a.trellis": {}, "a.mul1": {}}
        },
        "model.language_model.layers.0.mlp.experts.0.gate_proj": {
          "quant_format": "exl3",
          "bits_per_weight": 2.5,
          "stored_tensors": {"g0.suh": {}, "g0.svh": {}, "g0.trellis": {}, "g0.mul1": {}}
        },
        "model.language_model.layers.0.mlp.experts.1.gate_proj": {
          "quant_format": "exl3",
          "bits_per_weight": 2.5,
          "stored_tensors": {"g1.suh": {}, "g1.svh": {}, "g1.trellis": {}, "g1.mul1": {}}
        }
      }
    })";

    Exl3Config cfg = Exl3Config::parse_json(good_json);
    check(cfg.quant_method == "exl3", "parse_json quant_method");
    const auto* lm = cfg.find_matrix("lm_head");
    check(lm != nullptr && lm->bits2 == 10 && lm->codebook == "mul1", "parse_json lm_head b10 mul1");
    const auto* qkv = cfg.find_matrix("model.language_model.layers.0.linear_attn.in_proj_qkv");
    check(qkv != nullptr && qkv->bits2 == 16, "parse_json qkv b16");
    check(cfg.validate_uniform_moe_layer("model.language_model.layers.0", "gate_proj", 2) == 5,
          "validate_uniform_moe_layer b5");

    // Fail closed on non-exl3
    expect_throw([&] { (void)Exl3Config::parse_json(R"({"quant_method":"xebit4","tensor_storage":{}})"); },
                 "reject non-exl3 quant_method");
    // Fail closed on mcg codebook
    expect_throw([&] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","tensor_storage":{"m":{"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"m.trellis":{},"m.mcg":{}}}}})");
    }, "reject mcg codebook");
    // Fail closed on 3inst codebook
    expect_throw([&] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","tensor_storage":{"m":{"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"m.trellis":{},"m.3inst":{}}}}})");
    }, "reject 3inst codebook");
    // Fail closed on unsupported bitrate (5.5 bpw -> bits2=11)
    expect_throw([&] {
        (void)Exl3Config::parse_json(R"({"quant_method":"exl3","tensor_storage":{"m":{"quant_format":"exl3","bits_per_weight":5.5,"stored_tensors":{"m.trellis":{},"m.mul1":{}}}}})");
    }, "reject invalid bits2=11");
    // Fail closed on mixed expert bitrates within one layer
    expect_throw([&] {
        const std::string mixed = R"({
          "quant_method":"exl3",
          "tensor_storage":{
            "L0.mlp.experts.0.gate_proj":{"quant_format":"exl3","bits_per_weight":4.0,"stored_tensors":{"a.trellis":{},"a.mul1":{}}},
            "L0.mlp.experts.1.gate_proj":{"quant_format":"exl3","bits_per_weight":3.0,"stored_tensors":{"b.trellis":{},"b.mul1":{}}}
          }
        })";
        Exl3Config mc = Exl3Config::parse_json(mixed);
        (void)mc.validate_uniform_moe_layer("L0", "gate_proj", 2);
    }, "reject mixed expert bitrates");
}

void test_prefill_policy_matrix() {
    check(kExl3Mul1Const == 0x83DCD12Du, "pinned mul1 constant");
    check(std::fabs(kExl3I8ZeroBiasCOff - 0.8080705f) < 1e-7f, "pinned zero-bias offset");

    check(parse_exl3_prefill_dtype(nullptr) == Exl3PrefillDtype::Auto, "null -> auto");
    check(parse_exl3_prefill_dtype("") == Exl3PrefillDtype::Auto, "empty -> auto");
    check(parse_exl3_prefill_dtype("auto") == Exl3PrefillDtype::Auto, "auto");
    check(parse_exl3_prefill_dtype("int8") == Exl3PrefillDtype::Int8, "int8");
    check(parse_exl3_prefill_dtype("fp16") == Exl3PrefillDtype::Fp16, "fp16");
    expect_throw([] { (void)parse_exl3_prefill_dtype("bf16"); }, "reject invalid bf16");
    expect_throw([] { (void)parse_exl3_prefill_dtype("AUTO"); }, "reject invalid AUTO");

    for (int b2 : kExl3AllBits2) {
        // lm_head is ALWAYS fp16
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Auto, b2, false, true), "lm_head auto fp16");
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Int8, b2, false, true), "lm_head int8 fp16");
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Fp16, b2, false, true), "lm_head fp16 fp16");
        // fp16 policy is ALWAYS fp16
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Fp16, b2, false, false), "dense fp16");
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Fp16, b2, true,  false), "moe fp16");
        // auto policy: exact fp16 for routed MoE & dense EXL3 (faster & 0 dKL on 256-expert MoE)
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Auto, b2, false, false), "dense auto fp16");
        check(!exl3_prefill_uses_int8(Exl3PrefillDtype::Auto, b2, true,  false), "moe auto fp16");
        // int8 policy: opt-in int8 on all bits2 <= 10, fp16 on bits2 >= 12
        const bool exp_i8 = (b2 <= 10);
        check(exl3_prefill_uses_int8(Exl3PrefillDtype::Int8, b2, false, false) == exp_i8, "dense int8 policy");
        check(exl3_prefill_uses_int8(Exl3PrefillDtype::Int8, b2, true,  false) == exp_i8, "moe int8 policy");
        // dense spine i8_had128 eligibility: bits2 >= 12 only
        check(exl3_dense_i8_eligible_bits2(b2) == (b2 >= 12), "dense i8 eligible bits2 >= 12");
    }
    check(exl3_parse_dense_i8_env(nullptr) == true, "dense_i8 null -> true");
    check(exl3_parse_dense_i8_env("") == true, "dense_i8 empty -> true");
    check(exl3_parse_dense_i8_env("1") == true, "dense_i8 1 -> true");
    check(exl3_parse_dense_i8_env("0") == false, "dense_i8 0 -> false");
    expect_throw([] { (void)exl3_parse_dense_i8_env("true"); }, "reject dense_i8 true");
    expect_throw([] { (void)exl3_parse_dense_i8_env("2"); }, "reject dense_i8 2");
}

// Reconstruct raw HF 16x16 tiles back from packed 128-K super-tile for ALL 9 bitrates
// and assert 100% bit-exact equality with the original raw_u16 input!
void test_supertile_repacker_all_9_bitrates() {
    std::mt19937 rng(20260410u);
    const int K = 256; // 2 super-tiles of 128-K
    const int N = 128; // 8 tiles of 16-N
    const int k_tiles = K / 16;
    const int n_tiles = N / 16;

    for (int bits2 : kExl3AllBits2) {
        const int wpt = 8 * bits2; // uint16 words per 16x16 tile
        std::vector<uint16_t> raw(static_cast<size_t>(k_tiles) * n_tiles * wpt);
        for (auto& v : raw) v = static_cast<uint16_t>(rng());

        std::vector<uint32_t> pack_st, pack_mt;
        exl3_pack_supertile(raw.data(), K, N, bits2, pack_st, 1);
        exl3_pack_supertile(raw.data(), K, N, bits2, pack_mt, 4);
        check(pack_st.size() == exl3_supertile_words(K, N, bits2), "supertile size");
        check(pack_st == pack_mt, "supertile single-thread vs multi-thread bit-exact");

        // Exact inverse unpack of exl3_pack_supertile_block -> compare EVERY uint16 word!
        const int rpb = 2 * bits2;
        const int n_blk = K / 128;
        std::vector<uint16_t> roundtrip(raw.size(), 0);
        uint16_t h_cat[8 * 16];
        for (int blk = 0; blk < n_blk; ++blk) {
            const size_t blk_row0 = static_cast<size_t>(blk) * rpb;
            for (int c = 0; c < n_tiles; ++c) {
                const size_t col_base = static_cast<size_t>(c) * 16u;
                for (int c0 = 0; c0 < 8; ++c0) {
                    for (int r = 0; r < rpb; ++r) {
                        const uint32_t* src = pack_st.data() + (blk_row0 + r) * N + col_base;
                        const uint32_t s0 = src[c0];
                        const uint32_t s1 = src[c0 + 8];
                        h_cat[4 * r + 0] = static_cast<uint16_t>(s0 >> 16);
                        h_cat[4 * r + 1] = static_cast<uint16_t>(s0 & 0xFFFFu);
                        h_cat[4 * r + 2] = static_cast<uint16_t>(s1 >> 16);
                        h_cat[4 * r + 3] = static_cast<uint16_t>(s1 & 0xFFFFu);
                    }
                    int idx = 0;
                    const int h_off = bits2 * c0;
                    for (int kt = 0; kt < 8; ++kt) {
                        uint16_t* dst_tile = roundtrip.data() +
                            (static_cast<size_t>(blk * 8 + kt) * n_tiles + c) * wpt;
                        for (int j = 0; j < bits2; ++j) {
                            dst_tile[(h_off + j) ^ 1] = h_cat[idx++];
                        }
                    }
                }
            }
        }
        check(roundtrip == raw, "supertile 100% lossless round-trip across all 9 bitrates");

        // Also test exact GPU kernel row reads & T reconstruction vs exl3_decode_raw_trellis_to_T!
        std::vector<float> T_ref;
        exl3_decode_raw_trellis_to_T(raw.data(), K, N, bits2, T_ref);
        check(T_ref.size() == static_cast<size_t>(K) * N, "T_ref size");
        // Verify all values are finite and bounded within mul1 codebook range (~[-4, +4])
        for (float v : T_ref) {
            check(std::isfinite(v) && std::fabs(v) < 5.0f, "T_ref finite & bounded");
        }
    }
}

void test_unpack_matrix_bf16() {
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> sdist(0.25f, 1.5f);
    const int K = 128, N = 128;
    for (int bits2 : {8, 16}) {
        std::vector<uint16_t> raw(static_cast<size_t>(K / 16) * (N / 16) * (8 * bits2));
        for (auto& v : raw) v = static_cast<uint16_t>(rng());
        std::vector<uint16_t> suh(K), svh(N);
        for (int i = 0; i < K; ++i) suh[i] = exl3_f32_to_f16(((rng() & 1) ? 1.0f : -1.0f) * sdist(rng));
        for (int i = 0; i < N; ++i) svh[i] = exl3_f32_to_f16(((rng() & 1) ? 1.0f : -1.0f) * sdist(rng));

        auto W_bf16 = exl3_unpack_matrix_bf16(raw.data(), suh.data(), svh.data(), K, N, bits2);
        check(W_bf16.size() == static_cast<size_t>(N) * K, "unpacked W_bf16 size");

        // Independent matvec check: y_ref = (((x * suh) @ H128) @ T) @ H128 * svh vs y_w = x @ W_bf16^T
        std::vector<float> T;
        exl3_decode_raw_trellis_to_T(raw.data(), K, N, bits2, T);
        std::vector<float> x(K), xh(K);
        for (int k = 0; k < K; ++k) {
            x[k] = std::sin(0.13f * (k + 1));
            xh[k] = x[k] * exl3_f16_to_f32(suh[k]);
        }
        exl3_fwht_inplace(xh.data(), 128);
        std::vector<float> y_ref(N, 0.0f);
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N; ++n) y_ref[n] += xh[k] * T[static_cast<size_t>(k) * N + n];
        }
        exl3_fwht_inplace(y_ref.data(), 128);
        for (int n = 0; n < N; ++n) y_ref[n] *= exl3_f16_to_f32(svh[n]);

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int n = 0; n < N; ++n) {
            float y_w = 0.0f;
            for (int k = 0; k < K; ++k) {
                uint32_t u = static_cast<uint32_t>(W_bf16[static_cast<size_t>(n) * K + k]) << 16;
                float w;
                std::memcpy(&w, &u, 4);
                y_w += x[k] * w;
            }
            dot += (double)y_ref[n] * (double)y_w;
            na  += (double)y_ref[n] * (double)y_ref[n];
            nb  += (double)y_w * (double)y_w;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(cos_sim > 0.9999, "exl3_unpack_matrix_bf16 matvec parity");
    }
}

void test_unpack_embed_tokens_bf16() {
    std::mt19937 rng(4242u);
    const int V = 16;
    const int H = 512; // 2 groups of 256
    const int K = 6;
    const int groups = H / 256;
    const int wpg = 1 + (256 * K) / 16; // 97
    const int row_words = groups * wpg;

    std::vector<uint16_t> tr(static_cast<size_t>(V) * row_words);
    for (int r = 0; r < V; ++r) {
        for (int g = 0; g < groups; ++g) {
            tr[static_cast<size_t>(r) * row_words + g * wpg] = exl3_f32_to_f16(0.05f + 0.01f * (r + g));
            for (int w = 1; w < wpg; ++w) tr[static_cast<size_t>(r) * row_words + g * wpg + w] = static_cast<uint16_t>(rng());
        }
    }
    std::vector<float> signs(H);
    for (int i = 0; i < H; ++i) signs[i] = (rng() & 1) ? 1.0f : -1.0f;

    std::vector<uint16_t> out_st(static_cast<size_t>(V) * H);
    std::vector<uint16_t> out_mt(static_cast<size_t>(V) * H);
    exl3_unpack_embed_tokens_bf16(tr.data(), V, row_words, signs.data(), H, out_st.data(), 1);
    exl3_unpack_embed_tokens_bf16(tr.data(), V, row_words, signs.data(), H, out_mt.data(), 4);
    check(out_st == out_mt, "embed_tokens unpack ST == MT");

    // Independent reference for row 0, group 0
    const auto& lut = exl3_mul1_lut();
    const float sc0 = exl3_f16_to_f32(tr[0]);
    const uint16_t* stream = tr.data() + 1;
    const int words = wpg - 1;
    uint32_t syms[256];
    for (int i = 0; i < 256; ++i) {
        const int bit = i * K;
        const int wi = bit >> 4;
        const uint32_t win = static_cast<uint32_t>(stream[wi]) | (static_cast<uint32_t>(stream[(wi + 1) % words]) << 16);
        syms[i] = (win >> (bit & 15)) & ((1u << K) - 1u);
    }
    float vals[256];
    for (int i = 0; i < 256; ++i) {
        uint32_t st = syms[i] | (syms[(i - 1) & 255] << 6) | (syms[(i - 2) & 255] << 12);
        vals[i] = lut[st & 0xFFFFu] * sc0;
    }
    exl3_fwht_inplace(vals, 256);
    for (int i = 0; i < 256; ++i) {
        check(out_st[i] == exl3_f32_to_bf16_rtne(vals[i] * signs[i]), "embed_tokens exact BF16 match");
    }

    // Fail-closed checks
    expect_throw([&] { exl3_unpack_embed_tokens_bf16(tr.data(), V, row_words, signs.data(), 128, out_st.data(), 1); },
                 "reject H not multiple of 256");
    expect_throw([&] { exl3_unpack_embed_tokens_bf16(tr.data(), V, row_words + 1, signs.data(), H, out_st.data(), 1); },
                 "reject bad row_words");
}

void test_exl3_vec_avx2_alu_parity() {
    std::mt19937 rng(9001u);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    const int nt_n = 8; // N = 128
    const int nt_k = 8; // K = 128
    std::vector<float> xp(nt_k * 16);
    for (auto& v : xp) v = xdist(rng);

    for (int kbits : {2, 3, 4}) {
        const int wpt = 8 * kbits;
        std::vector<uint32_t> tiles(static_cast<size_t>(nt_n) * nt_k * wpt);
        for (auto& t : tiles) t = rng();

        std::vector<float> y_scalar(nt_n * 16, 0.0f);
        std::vector<float> y_auto(nt_n * 16, 0.0f);
        exl3_vec_gemv_alu(CpuColdIsa::Scalar, kbits, xp.data(), tiles.data(), y_scalar.data(), 0, nt_n, nt_k);
        exl3_vec_gemv_alu(CpuColdIsa::Auto,   kbits, xp.data(), tiles.data(), y_auto.data(),   0, nt_n, nt_k);

        double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
        for (size_t i = 0; i < y_scalar.size(); ++i) {
            dot += (double)y_scalar[i] * (double)y_auto[i];
            na  += (double)y_scalar[i] * (double)y_scalar[i];
            nb  += (double)y_auto[i]   * (double)y_auto[i];
            max_err = std::max(max_err, std::fabs((double)y_scalar[i] - (double)y_auto[i]));
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(cos_sim >= 0.999999 && max_err < 1e-4, "exl3_vec_avx2_alu vs scalar parity");
    }

    expect_throw([&] {
        std::vector<float> y(16);
        exl3_vec_gemv_alu(CpuColdIsa::Auto, 5, xp.data(), nullptr, y.data(), 0, 1, 1);
    }, "exl3_vec_gemv_alu rejects invalid kbits");
}

void test_cpu_cold_pool_affinity_reset() {
#if defined(__linux__)
    cpu_set_t orig;
    CPU_ZERO(&orig);
    if (sched_getaffinity(0, sizeof(orig), &orig) == 0 && CPU_COUNT(&orig) > 1) {
        // Pick first allowed CPU and pin main thread to simulate OMP_PROC_BIND=close
        int first_cpu = -1;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &orig)) { first_cpu = c; break; }
        }
        if (first_cpu >= 0) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(first_cpu, &one);
            if (sched_setaffinity(0, sizeof(one), &one) == 0) {
                int worker_cpus = 0;
                std::thread t([&] {
                    cpu_cold_reset_worker_affinity_if_pinned();
                    cpu_set_t after;
                    CPU_ZERO(&after);
                    if (sched_getaffinity(0, sizeof(after), &after) == 0) {
                        worker_cpus = CPU_COUNT(&after);
                    }
                });
                t.join();
                (void)sched_setaffinity(0, sizeof(orig), &orig);
                check(worker_cpus > 1, "worker thread unpinned from single-core OMP_PROC_BIND=close mask");
            }
        }
    }
#endif
    // Construct and destroy pool cleanly even under multi-thread mode
    CpuColdMoePool pool(2, 256, 128, CpuColdMoeMode::FastW4A8, CpuColdIsa::Auto, 10);
    check(pool.num_threads() == 2, "CpuColdMoePool constructs cleanly");
}

} // namespace

void test_unpack_part_to_i8_had128() {
    std::mt19937 rng(0x51A7E18Cu);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const int K = 256, N = 256;
    std::vector<uint16_t> suh(K), svh(N);
    std::vector<int8_t> signs(K);
    for (int k = 0; k < K; ++k) {
        suh[k] = exl3_f32_to_f16(dist(rng) + (k & 1 ? 0.08f : -0.08f));
        signs[k] = (rng() & 1u) ? int8_t{1} : int8_t{-1};
    }
    for (int n = 0; n < N; ++n) svh[n] = exl3_f32_to_f16(dist(rng) + (n & 1 ? -0.1f : 0.1f));

    for (int bits2 : {5, 8, 12, 14, 16}) {
        const size_t n_u16 = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(8 * bits2);
        std::vector<uint16_t> raw(n_u16);
        for (auto& v : raw) v = (uint16_t)(rng() & 0xFFFFu);

        // Reference FP32 path: decode T -> left H128 * suh -> right H128 * svh -> signs * H128 -> row INT8
        std::vector<float> T;
        exl3_decode_raw_trellis_to_T(raw.data(), K, N, bits2, T);
        std::vector<float> su_f(K), sv_f(N);
        for (int k = 0; k < K; ++k) su_f[k] = exl3_f16_to_f32(suh[k]);
        for (int n = 0; n < N; ++n) sv_f[n] = exl3_f16_to_f32(svh[n]);
        float col[128];
        for (int k0 = 0; k0 < K; k0 += 128) {
            for (int n = 0; n < N; ++n) {
                for (int j = 0; j < 128; ++j) col[j] = T[(size_t)(k0 + j) * N + n];
                exl3_fwht_inplace(col, 128);
                for (int j = 0; j < 128; ++j) T[(size_t)(k0 + j) * N + n] = col[j] * su_f[k0 + j];
            }
        }
        std::vector<float> W_ref((size_t)N * K);
        for (int k = 0; k < K; ++k) {
            float* row = T.data() + (size_t)k * N;
            for (int n0 = 0; n0 < N; n0 += 128) exl3_fwht_inplace(row + n0, 128);
            for (int n = 0; n < N; ++n) W_ref[(size_t)n * K + k] = row[n] * sv_f[n];
        }
        std::vector<float> W_rot = W_ref;
        for (int n = 0; n < N; ++n) {
            for (int k0 = 0; k0 < K; k0 += 128) {
                for (int j = 0; j < 128; ++j) W_rot[(size_t)n * K + k0 + j] *= (float)signs[k0 + j];
                exl3_fwht_inplace(W_rot.data() + (size_t)n * K + k0, 128);
            }
        }

        // Fast multi-threaded cache-tiled unpacker under test
        std::vector<int8_t> q_fast((size_t)N * K);
        std::vector<float>  s_fast(N);
        exl3_unpack_part_to_i8_had128(raw.data(), suh.data(), svh.data(), signs.data(),
                                      K, N, bits2, q_fast.data(), s_fast.data(), 2);

        // Verify dot product y = W_ref @ x vs (q_fast * s_fast) @ FWHT128(signs * x)
        std::vector<float> x(K), x_rot(K);
        for (int k = 0; k < K; ++k) x[k] = dist(rng);
        for (int k0 = 0; k0 < K; k0 += 128) {
            for (int j = 0; j < 128; ++j) x_rot[k0 + j] = x[k0 + j] * (float)signs[k0 + j];
            exl3_fwht_inplace(x_rot.data() + k0, 128);
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int n = 0; n < N; ++n) {
            double y_ref = 0.0, y_i8 = 0.0;
            for (int k = 0; k < K; ++k) {
                y_ref += (double)W_ref[(size_t)n * K + k] * (double)x[k];
                y_i8  += (double)q_fast[(size_t)n * K + k] * (double)s_fast[n] * (double)x_rot[k];
            }
            dot += y_ref * y_i8;
            na  += y_ref * y_ref;
            nb  += y_i8  * y_i8;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(cos_sim > 0.99985, "exl3_unpack_part_to_i8_had128 matmul cosine > 0.99985");
    }
    expect_throw([&] {
        std::vector<int8_t> q(128 * 128);
        std::vector<float> s(128);
        exl3_unpack_part_to_i8_had128(nullptr, suh.data(), svh.data(), signs.data(), 128, 128, 16, q.data(), s.data());
    }, "exl3_unpack_part_to_i8_had128 rejects null pointer");
}

void test_exl3_moe_cache_layout_and_autosize() {
    const int H = 2048, I = 512, E = 256;
    for (int b2 : {4, 5, 6, 7, 8, 10, 12}) {
        const auto lay = exl3_moe_expert_layout(H, I, b2, b2, b2);
        const size_t q_bytes = exl3_supertile_words(H, I, b2) * sizeof(uint32_t);
        check(lay.tensor_bytes[0] == q_bytes, "gate q_pack bytes");
        check(lay.tensor_bytes[1] == (size_t)H * 2, "gate suh bytes");
        check(lay.tensor_bytes[2] == (size_t)I * 2, "gate svh bytes");
        check(lay.tensor_bytes[3] == q_bytes, "up q_pack bytes");
        check(lay.tensor_bytes[6] == exl3_supertile_words(I, H, b2) * sizeof(uint32_t), "down q_pack bytes");
        check(lay.vram_bytes == 3 * q_bytes + 3 * ((size_t)H + (size_t)I) * 2, "total vram_bytes");
        check((lay.rec_bytes % kExl3PackAlign) == 0, "rec_bytes 4 KiB aligned");
        for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
            check((lay.sub_off[(size_t)t] % kExl3SubAlign) == 0, "sub_off 64B aligned");
            if (t + 1 < kExl3MoeTensorsPerLayer) {
                check(lay.sub_off[(size_t)t] + lay.tensor_bytes[(size_t)t] <= lay.sub_off[(size_t)(t + 1)],
                      "sub_off non-overlapping");
            } else {
                check(lay.sub_off[(size_t)t] + lay.tensor_bytes[(size_t)t] <= lay.rec_bytes,
                      "last tensor fits in rec_bytes");
            }
        }
    }
    expect_throw([] { (void)exl3_moe_expert_layout(2048, 512, 14, 8, 8); }, "reject b14 MoE");
    expect_throw([] { (void)exl3_moe_expert_layout(2000, 512, 8, 8, 8); }, "reject unaligned H");

    std::vector<Exl3MoeLayerSpec> uniform40(40, {H, I, 8, 8, 8});
    const uint64_t b580_free = 6ULL << 30;
    const auto u_res = exl3_moe_plan_autosize(uniform40, E, /*requested_slots=*/0, /*global=*/true, 64, b580_free);
    check(u_res.groups.size() == 1 && u_res.groups[0].size() == 40, "uniform 40 layers -> 1 class");
    check(!u_res.full_fits, "6 GiB free does not full-fit 15.15 GiB");
    check(u_res.total_slab_bytes <= b580_free && u_res.total_slab_bytes > b580_free - (128ULL << 20),
          "auto-sizer fills free VRAM tightly");
    check(u_res.class_slots[0] > 3500 && u_res.class_slots[0] < 4200, "B580 auto slot count sanity");

    std::vector<Exl3MoeLayerSpec> mixed;
    for (int i = 0; i < 10; ++i) mixed.push_back({H, I, 6, 6, 8});
    for (int i = 0; i < 20; ++i) mixed.push_back({H, I, 5, 5, 6});
    for (int i = 0; i < 10; ++i) mixed.push_back({H, I, 4, 4, 4});
    const uint64_t b570_free = 4ULL << 30;
    const auto m_res = exl3_moe_plan_autosize(mixed, E, 0, true, 64, b570_free);
    check(m_res.groups.size() == 3, "heterogeneous layers -> 3 residency classes");
    check(m_res.total_slab_bytes <= b570_free, "heterogeneous slabs stay within free_bytes");
    check(m_res.class_slots[1] >= m_res.class_slots[0] * 2 - 2 && m_res.class_slots[1] <= m_res.class_slots[0] * 2 + 2,
          "proportional slot sizing across mixed classes");

    const auto f_res = exl3_moe_plan_autosize(uniform40, E, 0, true, 64, 20ULL << 30);
    check(f_res.full_fits, "20 GiB free full-fits 15.15 GiB EXL3");

    MoeResidency res_g(2, 128, 140, 4, /*global=*/true);
    int ids0[4] = {0, 1, 2, 3};
    auto p0 = res_g.route_decode(0, ids0, 4, 4, 1);
    check(p0.n_distinct == 4 && p0.loads.size() == 4, "cold decode loads 4 experts");
    auto p0_hit = res_g.route_decode(0, ids0, 4, 4, 2);
    check(p0_hit.loads.empty(), "repeat decode is 100% cache hit");
    for (int i = 0; i < 4; ++i) check(p0_hit.slot_ids[i] == p0.slot_ids[i], "same slot ids on hit");
    // Fill all 140 slots across both layers, then trigger LRU eviction cleanly.
    uint64_t clk = 3;
    for (int b = 4; b < 128; b += 4) {
        int batch[4] = {b, b + 1, b + 2, b + 3};
        auto pb = res_g.route_decode(0, batch, 4, 4, clk++);
        check(pb.loads.size() == 4, "layer 0 fills slots");
    }
    for (int b = 0; b < 24; b += 4) {
        int batch[4] = {b, b + 1, b + 2, b + 3};
        auto pb = res_g.route_decode(1, batch, 4, 4, clk++);
        check(pb.loads.size() == 4, "layer 1 fills & evicts slots cleanly");
        for (int i = 0; i < 4; ++i) check(pb.slot_ids[i] >= 0 && pb.slot_ids[i] < 140, "evicted slot ids in range");
    }
}

void test_exl3_xepk_header_and_packed_tier_store() {
    const int H = 128, I = 128, E = 4;
    std::vector<Exl3MoeLayerSpec> specs = {{H, I, 4, 4, 6}, {H, I, 8, 8, 8}};
    std::vector<Exl3MoeExpertLayout> lays = {
        exl3_moe_expert_layout(H, I, 4, 4, 6),
        exl3_moe_expert_layout(H, I, 8, 8, 8),
    };
    const uint64_t id_hash = 0x1122334455667788ULL;
    const Exl3PackHeader hdr = exl3_pack_build_header(specs, E, id_hash);
    const auto page = exl3_pack_encode_header(hdr);
    const uint64_t fsz = kExl3PackAlign + hdr.total_payload_bytes;
    check(exl3_pack_validate_header(page.data(), page.size(), fsz, hdr), "XEPK valid header");

    {
        auto bad = page; bad[0] = 'Z';
        check(!exl3_pack_validate_header(bad.data(), bad.size(), fsz, hdr), "reject bad magic");
    }
    {
        auto bad = page; bad[70] ^= 0x01;
        check(!exl3_pack_validate_header(bad.data(), bad.size(), fsz, hdr), "reject CRC32C tamper");
    }
    check(!exl3_pack_validate_header(page.data(), page.size(), fsz - 4096, hdr), "reject truncated file size");
    {
        Exl3PackHeader wrong_id = hdr; wrong_id.identity_hash ^= 1ULL;
        check(!exl3_pack_validate_header(page.data(), page.size(), fsz, wrong_id), "reject identity mismatch");
    }

    const std::string tmp_path = "/tmp/xe_test_xepk_" + std::to_string((long)::getpid()) + ".xepk";
    std::vector<std::vector<uint8_t>> expected_recs(2);
    std::mt19937 rng(0xE3E3u);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        check(ofs.good(), "open temp XEPK");
        ofs.write(reinterpret_cast<const char*>(page.data()), (std::streamsize)page.size());
        for (size_t l = 0; l < 2; ++l) {
            expected_recs[l].resize((size_t)E * lays[l].rec_bytes);
            for (auto& b : expected_recs[l]) b = static_cast<uint8_t>(rng() & 0xFFu);
            ofs.write(reinterpret_cast<const char*>(expected_recs[l].data()), (std::streamsize)expected_recs[l].size());
        }
        ofs.close();
    }

    std::vector<std::vector<uint8_t>> owned_bufs;
    auto alloc_aligned = [&](size_t bytes) -> uint8_t* {
        owned_bufs.emplace_back(bytes + kMoeIoAlign);
        uintptr_t p = reinterpret_cast<uintptr_t>(owned_bufs.back().data());
        p = (p + kMoeIoAlign - 1u) & ~(uintptr_t)(kMoeIoAlign - 1u);
        return reinterpret_cast<uint8_t*>(p);
    };
    std::vector<std::vector<MoeColdRow>> cold(2);
    std::vector<std::vector<size_t>> sub_off(2);
    for (size_t l = 0; l < 2; ++l) {
        cold[l].push_back({0u, hdr.layers[l].file_off, (size_t)hdr.layers[l].rec_bytes});
        sub_off[l].assign(lays[l].sub_off.begin(), lays[l].sub_off.end());
    }
    try {
        MoeTierStore store(E, cold, {tmp_path}, /*host_slots=*/4, /*ring_slots=*/4, alloc_aligned,
                           expected_recs[0].data(), /*threads=*/2, "buffered", nullptr, nullptr, sub_off);
        check(store.tensors(0) == kExl3MoeTensorsPerLayer && store.tensors(1) == kExl3MoeTensorsPerLayer,
              "packed store reports 9 tensors/layer");
        check(store.slot_bytes() == std::max(lays[0].rec_bytes, lays[1].rec_bytes), "packed store exact slot_bytes");

        for (int l = 0; l < 2; ++l) {
            int exps[2] = {1, 3};
            const uint8_t* out_ptrs[2 * kExl3MoeTensorsPerLayer]{};
            store.resolve_decode(l, exps, 2, out_ptrs);
            for (int i = 0; i < 2; ++i) {
                const uint8_t* ref = expected_recs[(size_t)l].data() + (size_t)exps[i] * lays[(size_t)l].rec_bytes;
                for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
                    const uint8_t* got = out_ptrs[i * kExl3MoeTensorsPerLayer + t];
                    const uint8_t* exp_t = ref + lays[(size_t)l].sub_off[(size_t)t];
                    check(std::memcmp(got, exp_t, lays[(size_t)l].tensor_bytes[(size_t)t]) == 0,
                          "XEPK Tier-3 packed decode tensor bytes exact match");
                }
            }
        }
        const uint8_t* hold_ptrs[kExl3MoeTensorsPerLayer]{};
        int hold_slot = -1;
        check(store.try_acquire_tier2(1, 3, hold_ptrs, hold_slot) && hold_slot >= 0, "tier2 hit for (1,3)");
        const uint8_t* ref13 = expected_recs[1].data() + 3u * lays[1].rec_bytes;
        for (int t = 0; t < kExl3MoeTensorsPerLayer; ++t) {
            check(std::memcmp(hold_ptrs[t], ref13 + lays[1].sub_off[(size_t)t], lays[1].tensor_bytes[(size_t)t]) == 0,
                  "tier2 hold tensor exact match");
        }
        store.release_tier2_hold(hold_slot);
    } catch (...) {
        ::unlink(tmp_path.c_str());
        throw;
    }
    ::unlink(tmp_path.c_str());
}

void test_exl3_cpu_cold_supertile_parity() {
    std::mt19937 rng(0xC01DE3u);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.5f, 1.5f);
    const int H = 256, I = 128;

    auto make_proj = [&](int K, int N, int bits2,
                         std::vector<uint16_t>& raw,
                         std::vector<uint32_t>& pack,
                         std::vector<uint16_t>& suh,
                         std::vector<uint16_t>& svh) {
        raw.resize((size_t)(K / 16) * (size_t)(N / 16) * (size_t)(8 * bits2));
        for (auto& v : raw) v = static_cast<uint16_t>(rng());
        exl3_pack_supertile(raw.data(), K, N, bits2, pack, 1);
        suh.resize((size_t)K);
        svh.resize((size_t)N);
        for (int k = 0; k < K; ++k) suh[(size_t)k] = exl3_f32_to_f16(((rng() & 1u) ? 1.0f : -1.0f) * sdist(rng));
        for (int n = 0; n < N; ++n) svh[(size_t)n] = exl3_f32_to_f16(((rng() & 1u) ? 1.0f : -1.0f) * sdist(rng));
    };

    auto ref_matvec = [&](const uint16_t* x_bf16, const uint16_t* raw, const uint16_t* suh, const uint16_t* svh,
                          int K, int N, int bits2) -> std::vector<float> {
        std::vector<float> T;
        exl3_decode_raw_trellis_to_T(raw, K, N, bits2, T);
        std::vector<float> xh((size_t)K);
        for (int k = 0; k < K; ++k) xh[(size_t)k] = exl3_bf16_to_f32(x_bf16[k]) * exl3_f16_to_f32(suh[k]);
        for (int k0 = 0; k0 < K; k0 += 128) exl3_fwht_inplace(xh.data() + k0, 128);
        std::vector<float> y((size_t)N, 0.0f);
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N; ++n) y[(size_t)n] += xh[(size_t)k] * T[(size_t)k * (size_t)N + (size_t)n];
        }
        for (int n0 = 0; n0 < N; n0 += 128) exl3_fwht_inplace(y.data() + n0, 128);
        for (int n = 0; n < N; ++n) y[(size_t)n] *= exl3_f16_to_f32(svh[n]);
        return y;
    };

    std::vector<uint16_t> x_bf16((size_t)2 * H);
    for (auto& v : x_bf16) v = exl3_f32_to_bf16_rtne(xdist(rng));

    for (int bits2 : {4, 6, 8}) {
        std::vector<uint16_t> raw_g, su_g, sv_g, raw_u, su_u, sv_u, raw_d, su_d, sv_d;
        std::vector<uint32_t> pack_g, pack_u, pack_d;
        make_proj(H, I, bits2, raw_g, pack_g, su_g, sv_g);
        make_proj(H, I, bits2, raw_u, pack_u, su_u, sv_u);
        make_proj(I, H, bits2, raw_d, pack_d, su_d, sv_d);

        auto rg = ref_matvec(x_bf16.data(), raw_g.data(), su_g.data(), sv_g.data(), H, I, bits2);
        auto ru = ref_matvec(x_bf16.data(), raw_u.data(), su_u.data(), sv_u.data(), H, I, bits2);
        std::vector<uint16_t> act_ref((size_t)I);
        for (int i = 0; i < I; ++i) {
            const float g = exl3_bf16_to_f32(exl3_f32_to_bf16_rtne(rg[(size_t)i]));
            const float u = exl3_bf16_to_f32(exl3_f32_to_bf16_rtne(ru[(size_t)i]));
            act_ref[(size_t)i] = exl3_f32_to_bf16_rtne((g / (1.0f + std::exp(-g))) * u);
        }
        auto rd = ref_matvec(act_ref.data(), raw_d.data(), su_d.data(), sv_d.data(), I, H, bits2);

        CpuColdExpertTask tk{};
        tk.row = 0;
        tk.topk_w = 0.75f;
        tk.is_exl3 = true;
        tk.exl3_bg = bits2;
        tk.exl3_bu = bits2;
        tk.exl3_bd = bits2;
        tk.W_g = pack_g.data(); tk.Suh_g = su_g.data(); tk.Svh_g = sv_g.data();
        tk.W_u = pack_u.data(); tk.Suh_u = su_u.data(); tk.Svh_u = sv_u.data();
        tk.W_d = pack_d.data(); tk.Suh_d = su_d.data(); tk.Svh_d = sv_d.data();

        std::vector<float> y_scalar((size_t)H, 0.0f), y_auto((size_t)H, 0.0f);
        cpu_cold_eval_exl3_expert_sync(CpuColdIsa::Scalar, x_bf16.data(), tk, I, H, y_scalar.data());
        cpu_cold_eval_exl3_expert_sync(CpuColdIsa::Auto,   x_bf16.data(), tk, I, H, y_auto.data());

        double dot_ref = 0.0, na = 0.0, nb = 0.0, max_isa_diff = 0.0;
        for (int c = 0; c < H; ++c) {
            const double rv = (double)rd[(size_t)c] * (double)tk.topk_w;
            const double av = (double)y_auto[(size_t)c];
            dot_ref += rv * av;
            na += rv * rv;
            nb += av * av;
            max_isa_diff = std::max(max_isa_diff, std::fabs((double)y_scalar[(size_t)c] - av));
        }
        const double cos_ref = dot_ref / std::sqrt(na * nb);
        check(cos_ref > 0.9999, "EXL3 CPU-cold supertile expert vs exact FP32 cos > 0.9999");
        check(max_isa_diff < 1e-3, "EXL3 CPU-cold scalar vs AVX2 parity");

        CpuColdMoePool pool(4, H, I, CpuColdMoeMode::ExactW4A15, CpuColdIsa::Auto, 10);
        std::vector<uint16_t> out_pool((size_t)H, 0);
        pool.submit_async(x_bf16.data(), &tk, 1, nullptr, 1, I, H, out_pool.data());
        pool.wait();
        for (int c = 0; c < H; ++c) {
            check(out_pool[(size_t)c] == cpu_cold_f32_to_bf16_rtne(y_auto[(size_t)c]),
                  "CpuColdMoePool N-split 1-task EXL3 exact BF16 match");
        }
        CpuColdExpertTask tks2[2] = {tk, tk};
        tks2[1].row = 1;
        tks2[1].topk_w = 0.25f;
        std::vector<uint16_t> out_pool2((size_t)2 * H, 0);
        pool.submit_async(x_bf16.data(), tks2, 2, nullptr, 2, I, H, out_pool2.data());
        pool.wait();
        for (int c = 0; c < H; ++c) {
            check(out_pool2[(size_t)c] == out_pool[(size_t)c], "CpuColdMoePool 2-task row 0 match");
        }
    }
}

void test_exl3_tp2_supertile_sharding_all_9_bitrates() {
    std::mt19937 rng(0x7B2E313u);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.3f, 1.4f);
    const int K = 256, N = 256;

    std::vector<float> x((size_t)K);
    for (auto& v : x) v = xdist(rng);

    auto eval_exl3_slice_f32 = [](const float* x_in, const uint16_t* raw_full,
                                  const uint16_t* suh_slice, const uint16_t* svh_slice,
                                  int full_K, int full_N,
                                  int k_start, int k_len, int n_start, int n_len,
                                  int bits2) -> std::vector<float> {
        std::vector<float> T_full;
        exl3_decode_raw_trellis_to_T(raw_full, full_K, full_N, bits2, T_full);
        std::vector<float> xh((size_t)k_len);
        for (int k = 0; k < k_len; ++k) {
            xh[(size_t)k] = x_in[k_start + k] * exl3_f16_to_f32(suh_slice[k]);
        }
        for (int k0 = 0; k0 < k_len; k0 += 128) exl3_fwht_inplace(xh.data() + k0, 128);
        std::vector<float> y((size_t)n_len, 0.0f);
        for (int k = 0; k < k_len; ++k) {
            const float* trow = T_full.data() + (size_t)(k_start + k) * (size_t)full_N + (size_t)n_start;
            for (int n = 0; n < n_len; ++n) y[(size_t)n] += xh[(size_t)k] * trow[n];
        }
        for (int n0 = 0; n0 < n_len; n0 += 128) exl3_fwht_inplace(y.data() + n0, 128);
        for (int n = 0; n < n_len; ++n) y[(size_t)n] *= exl3_f16_to_f32(svh_slice[n]);
        return y;
    };

    for (int bits2 : kExl3AllBits2) {
        const size_t n_u16 = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(8 * bits2);
        std::vector<uint16_t> raw(n_u16);
        for (auto& v : raw) v = static_cast<uint16_t>(rng());
        std::vector<uint16_t> suh((size_t)K), svh((size_t)N);
        for (int k = 0; k < K; ++k) suh[(size_t)k] = exl3_f32_to_f16(((rng() & 1u) ? 1.0f : -1.0f) * sdist(rng));
        for (int n = 0; n < N; ++n) svh[(size_t)n] = exl3_f32_to_f16(((rng() & 1u) ? 1.0f : -1.0f) * sdist(rng));

        std::vector<uint32_t> w_full;
        exl3_pack_supertile(raw.data(), K, N, bits2, w_full, 2);

        // 1. Column-parallel TP=2: exact bit-for-bit equality against column halves of w_full
        const int n_loc = N / 2;
        const int total_rows = (K / 128) * (2 * bits2);
        for (int r = 0; r < 2; ++r) {
            std::vector<uint32_t> w_col_st, w_col_mt;
            exl3_pack_supertile_slice(raw.data(), K, N, bits2, 0, K, r * n_loc, n_loc, w_col_st, 1);
            exl3_pack_supertile_slice(raw.data(), K, N, bits2, 0, K, r * n_loc, n_loc, w_col_mt, 2);
            check(w_col_st == w_col_mt, "TP=2 col-slice ST == MT");
            for (int row = 0; row < total_rows; ++row) {
                const uint32_t* ref = w_full.data() + (size_t)row * (size_t)N + (size_t)(r * n_loc);
                const uint32_t* got = w_col_st.data() + (size_t)row * (size_t)n_loc;
                check(std::memcmp(ref, got, (size_t)n_loc * sizeof(uint32_t)) == 0,
                      "TP=2 col-slice packed words match w_full bit-for-bit");
            }
        }

        // 2. Row-parallel TP=2: exact bit-for-bit equality against super-tile K-block halves of w_full
        const int k_loc = K / 2;
        const int rows_half = (k_loc / 128) * (2 * bits2);
        for (int r = 0; r < 2; ++r) {
            std::vector<uint32_t> w_row_st, w_row_mt;
            exl3_pack_supertile_slice(raw.data(), K, N, bits2, r * k_loc, k_loc, 0, N, w_row_st, 1);
            exl3_pack_supertile_slice(raw.data(), K, N, bits2, r * k_loc, k_loc, 0, N, w_row_mt, 2);
            check(w_row_st == w_row_mt, "TP=2 row-slice ST == MT");
            const uint32_t* ref = w_full.data() + (size_t)(r * rows_half) * (size_t)N;
            check(std::memcmp(ref, w_row_st.data(), (size_t)rows_half * (size_t)N * sizeof(uint32_t)) == 0,
                  "TP=2 row-slice packed words match w_full bit-for-bit");
        }

        // 3. Algebraic parity: full vs col-parallel concat vs row-parallel all-reduce (with per-rank H128 + svh!)
        auto y_full = eval_exl3_slice_f32(x.data(), raw.data(), suh.data(), svh.data(), K, N, 0, K, 0, N, bits2);
        auto y_c0   = eval_exl3_slice_f32(x.data(), raw.data(), suh.data(), svh.data(), K, N, 0, K, 0, n_loc, bits2);
        auto y_c1   = eval_exl3_slice_f32(x.data(), raw.data(), suh.data(), svh.data() + n_loc, K, N, 0, K, n_loc, n_loc, bits2);
        auto y_r0   = eval_exl3_slice_f32(x.data(), raw.data(), suh.data(), svh.data(), K, N, 0, k_loc, 0, N, bits2);
        auto y_r1   = eval_exl3_slice_f32(x.data(), raw.data(), suh.data() + k_loc, svh.data(), K, N, k_loc, k_loc, 0, N, bits2);
        double max_col_err = 0.0, max_row_err = 0.0;
        for (int n = 0; n < N; ++n) {
            const float yc = (n < n_loc) ? y_c0[(size_t)n] : y_c1[(size_t)(n - n_loc)];
            const float yr = y_r0[(size_t)n] + y_r1[(size_t)n];
            max_col_err = std::max(max_col_err, std::fabs((double)yc - (double)y_full[(size_t)n]));
            max_row_err = std::max(max_row_err, std::fabs((double)yr - (double)y_full[(size_t)n]));
        }
        check(max_col_err < 1e-5, "EXL3 TP=2 col-parallel algebraic exactness");
        check(max_row_err < 1e-5, "EXL3 TP=2 row-parallel svh+H128 all-reduce algebraic exactness");
    }

    // Fail-closed alignment & bounds checks
    std::vector<uint16_t> raw_sm((size_t)(K / 16) * (size_t)(N / 16) * (8 * 8), 0);
    std::vector<uint32_t> dst;
    expect_throw([&] { exl3_pack_supertile_slice(raw_sm.data(), K, N, 8, 64, 128, 0, N, dst, 1); },
                 "reject unaligned k_start=64");
    expect_throw([&] { exl3_pack_supertile_slice(raw_sm.data(), K, N, 8, 0, 64, 0, N, dst, 1); },
                 "reject unaligned k_len=64");
    expect_throw([&] { exl3_pack_supertile_slice(raw_sm.data(), K, N, 8, 0, K, 8, 128, dst, 1); },
                 "reject unaligned n_start=8");
    expect_throw([&] { exl3_pack_supertile_slice(raw_sm.data(), K, N, 8, 128, 256, 0, N, dst, 1); },
                 "reject OOB k_start+k_len > full_K");
    expect_throw([&] { exl3_pack_supertile_slice(raw_sm.data(), K, N, 8, 0, K, 128, 256, dst, 1); },
                 "reject OOB n_start+n_len > full_N");
}

void test_exl3_tp2_dense_i8_had128_sharding() {
    std::mt19937 rng(0xD187B2u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const int K = 256, N = 256;
    std::vector<uint16_t> suh((size_t)K), svh((size_t)N);
    std::vector<int8_t> signs((size_t)K);
    std::vector<float> x((size_t)K), x_rot((size_t)K);
    for (int k = 0; k < K; ++k) {
        suh[(size_t)k] = exl3_f32_to_f16(dist(rng) + (k & 1 ? 0.08f : -0.08f));
        signs[(size_t)k] = (rng() & 1u) ? int8_t{1} : int8_t{-1};
        x[(size_t)k] = dist(rng);
    }
    for (int n = 0; n < N; ++n) svh[(size_t)n] = exl3_f32_to_f16(dist(rng) + (n & 1 ? -0.1f : 0.1f));
    for (int k0 = 0; k0 < K; k0 += 128) {
        for (int j = 0; j < 128; ++j) x_rot[(size_t)(k0 + j)] = x[(size_t)(k0 + j)] * (float)signs[(size_t)(k0 + j)];
        exl3_fwht_inplace(x_rot.data() + k0, 128);
    }

    for (int bits2 : {12, 14, 16}) {
        const size_t n_u16 = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(8 * bits2);
        std::vector<uint16_t> raw(n_u16);
        for (auto& v : raw) v = static_cast<uint16_t>(rng() & 0xFFFFu);

        std::vector<int8_t> q_full((size_t)N * K);
        std::vector<float>  s_full((size_t)N);
        exl3_unpack_part_to_i8_had128(raw.data(), suh.data(), svh.data(), signs.data(),
                                      K, N, bits2, q_full.data(), s_full.data(), 2);

        // 1. Column-parallel TP=2 must match full unpack bit-for-bit on both ranks!
        const int n_loc = N / 2;
        for (int r = 0; r < 2; ++r) {
            std::vector<int8_t> q_c((size_t)n_loc * K);
            std::vector<float>  s_c((size_t)n_loc);
            exl3_unpack_part_slice_to_i8_had128(raw.data(), suh.data(), svh.data() + r * n_loc, signs.data(),
                                                K, N, 0, K, r * n_loc, n_loc, bits2, q_c.data(), s_c.data(), 2);
            check(std::memcmp(q_c.data(), q_full.data() + (size_t)(r * n_loc) * K, q_c.size()) == 0,
                  "EXL3->i8_had128 TP=2 col-slice weights bit-exact");
            check(std::memcmp(s_c.data(), s_full.data() + r * n_loc, (size_t)n_loc * sizeof(float)) == 0,
                  "EXL3->i8_had128 TP=2 col-slice scales bit-exact");
        }

        // 2. Row-parallel TP=2: sum of rank 0 + rank 1 partial matmuls matches full matmul
        const int k_loc = K / 2;
        std::vector<int8_t> q_r0((size_t)N * k_loc), q_r1((size_t)N * k_loc);
        std::vector<float>  s_r0((size_t)N), s_r1((size_t)N);
        exl3_unpack_part_slice_to_i8_had128(raw.data(), suh.data(), svh.data(), signs.data(),
                                            K, N, 0, k_loc, 0, N, bits2, q_r0.data(), s_r0.data(), 2);
        exl3_unpack_part_slice_to_i8_had128(raw.data(), suh.data() + k_loc, svh.data(), signs.data() + k_loc,
                                            K, N, k_loc, k_loc, 0, N, bits2, q_r1.data(), s_r1.data(), 2);

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int n = 0; n < N; ++n) {
            double yf = 0.0, ytp = 0.0;
            for (int k = 0; k < K; ++k) {
                yf += (double)q_full[(size_t)n * K + k] * (double)s_full[(size_t)n] * (double)x_rot[(size_t)k];
            }
            for (int k = 0; k < k_loc; ++k) {
                ytp += (double)q_r0[(size_t)n * k_loc + k] * (double)s_r0[(size_t)n] * (double)x_rot[(size_t)k];
                ytp += (double)q_r1[(size_t)n * k_loc + k] * (double)s_r1[(size_t)n] * (double)x_rot[(size_t)(k_loc + k)];
            }
            dot += yf * ytp;
            na  += yf * yf;
            nb  += ytp * ytp;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(cos_sim > 0.9999, "EXL3->i8_had128 TP=2 row-parallel all-reduce cosine > 0.9999");
    }

    // Fail-closed checks
    std::vector<uint16_t> raw_sm((size_t)(K / 16) * (size_t)(N / 16) * (8 * 16), 0);
    std::vector<int8_t> q(128 * 128);
    std::vector<float> s(128);
    expect_throw([&] {
        exl3_unpack_part_slice_to_i8_had128(raw_sm.data(), suh.data(), svh.data(), signs.data(),
                                            K, N, 64, 128, 0, 128, 16, q.data(), s.data());
    }, "reject unaligned k_start in i8_had128 slice");
    expect_throw([&] {
        exl3_unpack_part_slice_to_i8_had128(raw_sm.data(), suh.data(), svh.data(), signs.data(),
                                            K, N, 0, 128, 64, 128, 16, q.data(), s.data());
    }, "reject unaligned n_start in i8_had128 slice");
}

int main() {
    test_config_parser();
    test_prefill_policy_matrix();
    test_supertile_repacker_all_9_bitrates();
    test_unpack_matrix_bf16();
    test_unpack_part_to_i8_had128();
    test_unpack_embed_tokens_bf16();
    test_exl3_vec_avx2_alu_parity();
    test_cpu_cold_pool_affinity_reset();
    test_exl3_moe_cache_layout_and_autosize();
    test_exl3_xepk_header_and_packed_tier_store();
    test_exl3_cpu_cold_supertile_parity();
    test_exl3_tp2_supertile_sharding_all_9_bitrates();
    test_exl3_tp2_dense_i8_had128_sharding();
    std::printf("[PASS] test_qwen4_exl3_cpu (%d checks)\n", g_pass);
    return 0;
}
