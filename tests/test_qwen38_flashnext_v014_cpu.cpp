// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Comprehensive CPU unit tests for Qwen3.8-Flash-Next (180B, qwen4_exp, 48L = 36 GDN + 12 QSA,
// H=2560, Hq=24, Hkv=2, G=12, D=256, E=512, top_k=10, inter=640, hc_rank=320, PLE=160,
// Hk=16, Hv=48) v0.14.0 first-class parity:
//   1. k8v4 asymmetric KV layout + G=12 head_base/SLM contracts on 48L (36 GDN + 12 QSA)
//   2. XE_MOE_CPU_COLD=1|fast for top_k=10 & E=512 (H=2560, I=640) in 3b/3b, 3b/4b, and 4b/4b
//   3. DFlash-2 config parsing & vocab_map for third-party Qwen3.8-Flash-Next-DFlash2 checkpoints
//   4. M3 XMX decode attention G=12 dispatch, --prefill-layer-slice up to 48L, and BF16 GDN S_state

#include "qwen4_dflash2_config.hpp"
#include "qwen4_gdn_state.hpp"
#include "qwen4_kv_layout.hpp"
#include "qwen4_layer_slice.hpp"
#include "qwen4_moe_cpu_cold.hpp"
#include "qwen4_moe_residency.hpp"
#include "qwen4_multislot_dispatch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace xe2;

int g_failed = 0;

void check(const char* name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++g_failed;
}

template <typename Fn>
bool throws_any(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (...) {
        return true;
    }
}

// Qwen3.8-Flash-Next 48L layer pattern: 3 GDN + 1 QSA repeating 12 times = 36 GDN + 12 QSA.
std::vector<bool> flashnext_48l_is_linear() {
    std::vector<bool> is_lin(48, true);
    for (int l = 3; l < 48; l += 4) is_lin[(size_t)l] = false;
    return is_lin;
}

// Pack synthetic XeBit4 expert weights [N, K] (K % 128 == 0) matching cpu_cold_gemv_xebit4_scalar layout.
struct SyntheticExpert {
    int bits = 4;
    int K = 0;
    int N = 0;
    std::vector<uint32_t> W;
    std::vector<uint16_t> U;
    std::vector<float> D;
    std::vector<float> Bias;
};

SyntheticExpert make_synthetic_expert(int bits, int N, int K, uint32_t seed) {
    SyntheticExpert e;
    e.bits = bits;
    e.N = N;
    e.K = K;
    std::mt19937 rng(seed);
    if (bits == 4) {
        const int n_blocks = K / 128;
        e.W.resize((size_t)N * (size_t)(K / 8));
        e.U.resize((size_t)N * (size_t)(n_blocks * 2));
        e.D.resize((size_t)N);
        e.Bias.resize((size_t)N);
        std::uniform_int_distribution<uint32_t> nib(0, 15);
        std::uniform_real_distribution<float> sc(0.01f, 0.08f);
        std::uniform_real_distribution<float> bs(-0.02f, 0.02f);
        for (int n = 0; n < N; ++n) {
            e.D[(size_t)n] = sc(rng);
            e.Bias[(size_t)n] = bs(rng);
            for (int w = 0; w < K / 8; ++w) {
                uint32_t word = 0;
                for (int b = 0; b < 8; ++b) word |= (nib(rng) << (4 * b));
                e.W[(size_t)n * (size_t)(K / 8) + (size_t)w] = word;
            }
            for (int u = 0; u < n_blocks * 2; ++u) {
                e.U[(size_t)n * (size_t)(n_blocks * 2) + (size_t)u] = 0x2222u;
            }
        }
    } else {
        // XeBit3: 3 uint32 words per 32 weights = 3 * (K / 32) words per row.
        const int words_per_row = (K / 32) * 3;
        const int n_blocks = K / 128;
        e.W.resize((size_t)N * (size_t)words_per_row);
        e.U.resize((size_t)N * (size_t)(n_blocks * 2));
        e.D.resize((size_t)N);
        e.Bias.resize((size_t)N);
        std::uniform_int_distribution<uint32_t> u32dist(0, 0xFFFFFFFFu);
        std::uniform_real_distribution<float> sc(0.01f, 0.08f);
        std::uniform_real_distribution<float> bs(-0.02f, 0.02f);
        for (int n = 0; n < N; ++n) {
            e.D[(size_t)n] = sc(rng);
            e.Bias[(size_t)n] = bs(rng);
            for (int w = 0; w < words_per_row; ++w) {
                e.W[(size_t)n * (size_t)words_per_row + (size_t)w] = u32dist(rng);
            }
            for (int u = 0; u < n_blocks * 2; ++u) {
                e.U[(size_t)n * (size_t)(n_blocks * 2) + (size_t)u] = 0x2222u;
            }
        }
    }
    return e;
}

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream f(p);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// -------------------------------------------------------------------------
// 1. k8v4 Asymmetric KV + Native XMX Prefill for G = 12 (48L Flash-Next)
// -------------------------------------------------------------------------
void test_k8v4_flashnext_g12() {
    const auto is_lin = flashnext_48l_is_linear();
    const Q4KvGeometry g = q4_kv_geometry(is_lin, /*n_kv_heads=*/2, /*head_dim=*/256,
                                          /*idx_head_dim=*/128, /*idx_compress_ratio=*/4, /*with_mtp=*/false);
    check("Flash-Next 48L KV geometry: 36 GDN + 12 QSA",
          g.n_total_layers == 48 && g.n_gdn_layers() == 36 && g.n_qsa_layers == 12 && g.n_kv_layers() == 12);

    const Q4KvGeometry g_mtp = q4_kv_geometry(is_lin, 2, 256, 128, 4, true);
    check("Flash-Next 48L KV geometry with MTP: 13 KV-owning layers", g_mtp.n_kv_layers() == 13);

    // k8v4 per-side byte parity: K matches int8, V matches manifold_4b, ~2.6x smaller than bf16.
    for (uint64_t seq : {32768ULL, 131072ULL, 262144ULL, 524288ULL, 1048576ULL}) {
        const auto a  = q4_kv_slot_bytes(g, kQ4KvLayoutKInt8VM4b, seq);
        const auto bf = q4_kv_slot_bytes(g, Q4KvLayout::symmetric(Q4KvQuant::Bf16), seq);
        const auto i8 = q4_kv_slot_bytes(g, Q4KvLayout::symmetric(Q4KvQuant::Int8), seq);
        const auto m4 = q4_kv_slot_bytes(g, Q4KvLayout::symmetric(Q4KvQuant::Manifold4b), seq);
        const bool ok = (a.k == i8.k && a.k_scale == i8.k_scale &&
                         a.v == m4.v && a.v_scale == m4.v_scale &&
                         a.idx == i8.idx && a.total() < i8.total() && a.total() * 2 < bf.total());
        if (!ok) {
            check("Flash-Next 48L k8v4 slot bytes parity", false);
            return;
        }
    }
    check("Flash-Next 48L k8v4 slot bytes parity across 32K..1M", true);

    // Q4RankSnapshotV2 encode/decode round-trip, tamper fail-closed, and 48L vs 40L mismatch check.
    const std::vector<uint8_t> payload = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    const Q4RankSnapshotV2 snap{kQ4KvLayoutKInt8VM4b, g, /*len=*/262144};
    auto wire = q4_snapshot_v2_encode(snap, payload);
    std::span<const uint8_t> dec_payload;
    const auto dec = q4_snapshot_v2_decode(wire, &dec_payload);
    Q4KvGeometry g40 = g;
    g40.n_total_layers = 40;
    g40.n_qsa_layers = 10;
    check("Flash-Next 48L k8v4 Q4RankSnapshotV2 round-trip",
          dec == snap && dec_payload.size() == payload.size() &&
          q4_snapshot_restorable(dec, kQ4KvLayoutKInt8VM4b, g) &&
          !q4_snapshot_restorable(dec, kQ4KvLayoutKInt8VM4b, g40));
    wire.back() ^= 0xFFu;
    check("Flash-Next 48L k8v4 snapshot rejects tampered payload checksum",
          throws_any([&] { (void)q4_snapshot_v2_decode(wire); }));

    // XMX prefill dispatch threshold with Flash-Next top_k=10 (--moe-cache-slots caps step_decode_rows=6).
    check("k8v4 XMX prefill gate respects Flash-Next step_decode_rows=6",
          !q4_k8v4_use_xmx_prefill(true, 1, 6) && !q4_k8v4_use_xmx_prefill(true, 6, 6) &&
          q4_k8v4_use_xmx_prefill(true, 7, 6) && q4_k8v4_use_xmx_prefill(true, 512, 6) &&
          !q4_k8v4_use_xmx_prefill(false, 512, 6));

    // G=12 head_base multi-pass coverage oracle (Hq=24, Hkv=2, gqa=12, passes hb={0,8}):
    // every head 0..23 must be written exactly once with zero write collisions when head_base + sg >= gqa.
    {
        constexpr int Hq = 24, Hkv = 2, gqa = 12;
        std::array<int, Hq> writes{};
        for (int hb = 0; hb < gqa; hb += 8) {
            for (int hkv = 0; hkv < Hkv; ++hkv) {
                for (int sg = 0; sg < 8; ++sg) {
                    if (hb + sg < gqa) {
                        const int hq = hkv * gqa + hb + sg;
                        writes[(size_t)hq]++;
                    }
                }
            }
        }
        bool exact_once = true;
        for (int hq = 0; hq < Hq; ++hq) {
            if (writes[(size_t)hq] != 1) exact_once = false;
        }
        check("G=12 head_base={0,8} writes all 24 heads exactly once (zero collision)", exact_once);
    }

    // Source invariant checks on kernels/qwen4_kv_manifold.cl & kernels/xe2_ops.cl.
    const std::string kv_cl = read_text_file("kernels/qwen4_kv_manifold.cl");
    const std::string xe2_cl = read_text_file("kernels/xe2_ops.cl");
    check("qwen4_kv_manifold.cl uses cooperative staging for G >= 8 (G=12 Flash-Next)",
          kv_cl.find("if (G >= 8)") != std::string::npos);
    check("qwen4_kv_manifold.cl guards sparse s1 stores with head_base + sg < gqa",
          kv_cl.find("if (head_base + sg < gqa)") != std::string::npos);
    check("xe2_ops.cl attn_gqa_xmx_d256 generalizes G <= 16 with head_base",
          xe2_cl.find("if (D != 256 || G < 1 || G > 16 || Hq != G * Hkv) return;") != std::string::npos);
}

// -------------------------------------------------------------------------
// 2. XE_MOE_CPU_COLD=1|fast for top_k = 10 & E = 512 (H = 2560, I = 640)
// -------------------------------------------------------------------------
void test_cpu_cold_moe_flashnext() {
    constexpr int L = 48;
    constexpr int E = 512;
    constexpr int H = 2560;
    constexpr int I = 640;
    constexpr int top_k = 10;

    // Eligibility contract: 3b/3b, 3b/4b, 4b/4b at top_k=10, H=2560, I=640.
    check("cpu_cold_moe_layer_eligible accepts Flash-Next 3b/3b, 3b/4b, 4b/4b (top_k=10)",
          cpu_cold_moe_layer_eligible(3, 3, false, false, top_k, H, I, H, 2 * I, H) &&
          cpu_cold_moe_layer_eligible(3, 4, false, false, top_k, H, I, H, 2 * I, H) &&
          cpu_cold_moe_layer_eligible(4, 4, false, false, top_k, H, I, H, 2 * I, H));
    check("cpu_cold_moe_layer_eligible rejects INT8 tier and top_k > 16",
          !cpu_cold_moe_layer_eligible(8, 8, true, true, top_k, H, I, H, 2 * I, H) &&
          !cpu_cold_moe_layer_eligible(4, 4, false, false, 17, H, I, H, 2 * I, H) &&
          !cpu_cold_moe_layer_eligible(4, 4, false, false, 0, H, I, H, 2 * I, H));
    check("cpu_cold_moe_step_eligible caps M*top_k <= 64 (M=1..6 ok, M=7 rejected for top_k=10)",
          cpu_cold_moe_step_eligible(1, 6, 10) && cpu_cold_moe_step_eligible(6, 6, 10) &&
          !cpu_cold_moe_step_eligible(7, 8, 10) && !cpu_cold_moe_step_eligible(0, 6, 10));

    // Miss tracker for 48L x 512E (including expert 511 on layer 47).
    CpuColdMissTracker tracker;
    tracker.init(L, E, /*promote_thresh=*/2);
    check("CpuColdMissTracker(48, 512, promote=2): first miss offloads, second promotes",
          tracker.should_offload_to_cpu(47, 511) == true &&
          tracker.should_offload_to_cpu(47, 511) == false);
    tracker.clear_expert(47, 511);
    check("CpuColdMissTracker(48, 512): clear_expert resets streak",
          tracker.should_offload_to_cpu(47, 511) == true);

    // MoeResidency partial routing for M=6, top_k=10 (P=60 <= 64) on 48L x 512E.
    {
        MoeResidency res(L, E, /*S=*/512, /*W=*/32, /*global=*/true);
        std::array<int32_t, 60> ids{};
        std::array<uint8_t, 60> skip{};
        for (int p = 0; p < 60; ++p) {
            ids[(size_t)p] = (p * 7) % E;
            skip[(size_t)p] = (p % 3 == 0) ? 1 : 0; // skip 20 cold experts, route 40 hot/promoted
        }
        // Make skip mask consistent per expert id (required by route_decode_partial).
        std::array<int, E> e_skip{};
        e_skip.fill(-1);
        for (int p = 0; p < 60; ++p) {
            const int e = ids[(size_t)p];
            if (e_skip[(size_t)e] < 0) e_skip[(size_t)e] = skip[(size_t)p];
            skip[(size_t)p] = (uint8_t)e_skip[(size_t)e];
        }
        const MoeDecodePlan plan = res.route_decode_partial(/*layer=*/47, ids.data(), skip.data(), 60, top_k, /*clock=*/1);
        bool slots_ok = (plan.n_pairs == 60);
        for (int p = 0; p < 60; ++p) {
            if (skip[(size_t)p]) {
                if (plan.slot_ids[p] != -1) slots_ok = false;
            } else {
                if (plan.slot_ids[p] < 0 || plan.slot_ids[p] >= 512) slots_ok = false;
            }
        }
        check("MoeResidency(48, 512) route_decode_partial M=6 top_k=10 (P=60)", slots_ok);
    }

    // End-to-end CpuColdMoePool execution at H=2560, I=640, top_k=10, M=2 (20 tasks) for 3b/3b, 3b/4b, 4b/4b.
    std::mt19937 rng(20260414u);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> wdist(0.02f, 0.25f);
    constexpr int M = 2;
    std::vector<uint16_t> x_rot((size_t)M * (size_t)H);
    for (auto& v : x_rot) v = cpu_cold_f32_to_bf16_rtne(xdist(rng));
    std::vector<int8_t> ed_signs((size_t)I);
    for (int i = 0; i < I; ++i) ed_signs[(size_t)i] = ((i * 13 + 7) & 1) ? int8_t(1) : int8_t(-1);

    const std::array<std::pair<int, int>, 3> bit_pairs = {{{3, 3}, {3, 4}, {4, 4}}};
    for (const auto& [gu_b, dn_b] : bit_pairs) {
        // 10 distinct experts for top_k=10 across M=2 rows (20 tasks total).
        std::vector<SyntheticExpert> gu_exps, dn_exps;
        gu_exps.reserve(top_k);
        dn_exps.reserve(top_k);
        for (int k = 0; k < top_k; ++k) {
            gu_exps.push_back(make_synthetic_expert(gu_b, 2 * I, H, 1000u + (uint32_t)(gu_b * 100 + dn_b * 10 + k)));
            dn_exps.push_back(make_synthetic_expert(dn_b, H, I, 2000u + (uint32_t)(gu_b * 100 + dn_b * 10 + k)));
        }
        std::array<CpuColdExpertTask, M * top_k> tasks{};
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < top_k; ++k) {
                auto& tk = tasks[(size_t)(m * top_k + k)];
                tk.row = m;
                tk.topk_w = wdist(rng);
                tk.gu_bits = gu_b;
                tk.dn_bits = dn_b;
                tk.W_gu = gu_exps[(size_t)k].W.data();
                tk.U_gu = gu_exps[(size_t)k].U.data();
                tk.D_gu = gu_exps[(size_t)k].D.data();
                tk.Bias_gu = gu_exps[(size_t)k].Bias.data();
                tk.W_dn = dn_exps[(size_t)k].W.data();
                tk.U_dn = dn_exps[(size_t)k].U.data();
                tk.D_dn = dn_exps[(size_t)k].D.data();
                tk.Bias_dn = dn_exps[(size_t)k].Bias.data();
            }
        }

        for (CpuColdMoeMode mode : {CpuColdMoeMode::ExactW4A15, CpuColdMoeMode::FastW4A8}) {
            // Scalar reference oracle in the exact same mode (accumulates weighted expert outputs per row).
            std::vector<float> ref_sum((size_t)M * (size_t)H, 0.0f);
            for (int p = 0; p < M * top_k; ++p) {
                const auto& tk = tasks[(size_t)p];
                cpu_cold_eval_expert_sync(mode, CpuColdIsa::Scalar,
                                          x_rot.data() + (size_t)tk.row * (size_t)H, tk, ed_signs.data(),
                                          I, H, ref_sum.data() + (size_t)tk.row * (size_t)H);
            }

            CpuColdMoePool pool(/*threads=*/2, H, I, mode);
            std::vector<uint16_t> out_bf16((size_t)M * (size_t)H, 0);
            pool.submit_async(x_rot.data(), tasks.data(), M * top_k, ed_signs.data(), M, I, H, out_bf16.data());
            pool.wait(nullptr);

            double err_sq = 0.0, ref_sq = 0.0;
            bool finite = true;
            for (size_t idx = 0; idx < ref_sum.size(); ++idx) {
                const float got = cpu_cold_bf16_to_f32(out_bf16[idx]);
                const float ref = cpu_cold_bf16_to_f32(cpu_cold_f32_to_bf16_rtne(ref_sum[idx]));
                if (!std::isfinite(got)) finite = false;
                const double d = (double)got - (double)ref;
                err_sq += d * d;
                ref_sq += (double)ref * (double)ref;
            }
            const double rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : 0.0;
            const double tol = 1e-4;
            char label[160];
            std::snprintf(label, sizeof(label),
                          "CpuColdMoePool H=2560 I=640 top_k=10 M=2 %db/%db mode=%s (rel_L2=%.2e <= %.1e)",
                          gu_b, dn_b, cpu_cold_moe_mode_name(mode), rel_l2, tol);
            check(label, finite && rel_l2 <= tol);
        }
    }
}

// -------------------------------------------------------------------------
// 3. DFlash-2 Config Parsing for incoai/Qwen3.8-Flash-Next-DFlash2
// -------------------------------------------------------------------------
std::string make_flashnext_dflash2_json(const std::string& extra_root = "",
                                        const std::string& extra_dc = "",
                                        bool include_root_causal = true,
                                        bool is_causal = false,
                                        bool use_rope_params = true,
                                        int block_size = 8,
                                        const std::string& taps = "[1, 12, 24, 36, 46]") {
    std::ostringstream ss;
    ss << "{\n"
       << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
       << "  \"hidden_size\": 2560,\n"
       << "  \"intermediate_size\": 7680,\n"
       << "  \"num_hidden_layers\": 5,\n"
       << "  \"num_attention_heads\": 20,\n"
       << "  \"num_key_value_heads\": 2,\n"
       << "  \"head_dim\": 128,\n"
       << "  \"vocab_size\": 248320,\n"
       << "  \"sliding_window\": 2048,\n"
       << "  \"rms_norm_eps\": 1e-6,\n";
    if (include_root_causal) {
        ss << "  \"is_causal\": " << (is_causal ? "true" : "false") << ",\n";
    }
    if (use_rope_params) {
        ss << "  \"rope_parameters\": {\"rope_theta\": 10000000.0, \"rope_type\": \"default\", \"partial_rotary_factor\": 1.0},\n";
    } else {
        ss << "  \"rope_theta\": 10000000.0,\n"
           << "  \"rope_scaling\": null,\n";
    }
    if (!extra_root.empty()) ss << "  " << extra_root << ",\n";
    ss << "  \"dflash_config\": {\n"
       << "    \"block_size\": " << block_size << ",\n"
       << "    \"mask_token_id\": 248077,\n"
       << "    \"conv_group_size\": 16,\n"
       << "    \"conv_kernel_size\": 2,\n"
       << "    \"selector_rank\": 256,\n"
       << "    \"selector_top_k\": 16,\n";
    if (!extra_dc.empty()) ss << "    " << extra_dc << ",\n";
    ss << "    \"target_layer_ids\": " << taps << "\n"
       << "  }\n"
       << "}\n";
    return ss.str();
}

void test_dflash2_flashnext_config() {
    const Q4DFlash2TargetGeometry fn_resident{2560, 48, 248320, 8};
    const Q4DFlash2TargetGeometry fn_moecache{2560, 48, 248320, 6}; // 1x B70 --moe-cache-slots: 64 / 10 = 6
    const Q4DFlash2TargetGeometry fn_b16{2560, 48, 248320, 16};

    // Valid non-causal Flash-Next DFlash-2 with num_target_layers omitted, null, and explicit 48.
    {
        const auto c_omit = parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json(), fn_resident);
        check("DFlash-2 Flash-Next: H=2560, 48L taps=[1,12,24,36,46], num_target_layers omitted, non-causal",
              c_omit.hidden_size == 2560 && c_omit.num_heads == 20 && c_omit.num_kv_heads == 2 &&
              c_omit.block_size == 8 && !c_omit.is_causal && c_omit.target_layer_ids.size() == 5 &&
              c_omit.target_layer_ids.back() == 46);

        const auto c_null = parse_qwen4_dflash2_config_json(
            make_flashnext_dflash2_json("\"num_target_layers\": null, \"quantization_config\": null, \"block_size\": null",
                                        "\"num_target_layers\": null"),
            fn_resident);
        check("DFlash-2 Flash-Next: null num_target_layers, quantization_config, root.block_size accepted",
              c_null.hidden_size == 2560 && c_null.block_size == 8);

        const auto c_48 = parse_qwen4_dflash2_config_json(
            make_flashnext_dflash2_json("\"num_target_layers\": 48", "\"num_target_layers\": 48"), fn_resident);
        check("DFlash-2 Flash-Next: explicit num_target_layers=48 accepted", c_48.hidden_size == 2560);
    }

    // Causal attention & is_causal in dflash_config & top-level rope_theta.
    {
        const auto c_causal = parse_qwen4_dflash2_config_json(
            make_flashnext_dflash2_json("", "\"is_causal\": true", /*include_root_causal=*/false,
                                        /*is_causal=*/true, /*use_rope_params=*/false),
            fn_resident);
        check("DFlash-2 Flash-Next: is_causal=true in dflash_config + top-level rope_theta accepted",
              c_causal.is_causal == true && c_causal.rope_theta == 10000000.0);

        const auto c_b16 = parse_qwen4_dflash2_config_json(
            make_flashnext_dflash2_json("", "", true, false, true, /*block_size=*/16), fn_b16);
        check("DFlash-2 Flash-Next: block_size=16 accepted", c_b16.block_size == 16);
        check("DFlash-2: a full 16-row block needs no chain at K=15",
              !q4_dflash2_needs_chain(15, c_b16.block_size, 16) &&
              !q4_dflash2_needs_chain(8, c_b16.block_size, 32));
        check("DFlash-2: only a usable second block needs chain buffers",
              !q4_dflash2_needs_chain(7, 8, 16) && q4_dflash2_needs_chain(8, 8, 16) &&
              q4_dflash2_needs_chain(15, 8, 16) && !q4_dflash2_needs_chain(15, 8, 8) &&
              !q4_dflash2_needs_chain(7, 8, 6));
    }

    // 1x B70 --moe-cache-slots (max_decode_batch=6) accepts block_size=8 drafter and caps max_draft to 5.
    {
        const auto c_mc = parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json(), fn_moecache);
        check("DFlash-2 Flash-Next: block_size=8 loads under --moe-cache-slots (max_decode_batch=6 -> max_draft=5)",
              c_mc.block_size == 8 && q4_dflash2_effective_max_draft(c_mc.block_size, fn_moecache.max_decode_batch) == 5 &&
              q4_dflash2_effective_max_draft(c_mc.block_size, fn_resident.max_decode_batch) == 7 &&
              q4_dflash2_effective_max_draft(16, fn_b16.max_decode_batch) == 15);
    }

    // Fail-closed negative checks.
    check("DFlash-2 Flash-Next: rejects num_target_layers=40 mismatch on 48L target",
          throws_any([&] {
              parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json("\"num_target_layers\": 40"), fn_resident);
          }));
    check("DFlash-2 Flash-Next: rejects tap layer 47 (no layer 48 to tap on 48L target)",
          throws_any([&] {
              parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json("", "", true, false, true, 8, "[1, 12, 24, 36, 47]"),
                                              fn_resident);
          }));
    check("DFlash-2 Flash-Next: rejects non-null quantization_config",
          throws_any([&] {
              parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json("\"quantization_config\": {\"bits\": 4}"),
                                              fn_resident);
          }));
    check("DFlash-2 Flash-Next: rejects missing is_causal in both root and dflash_config",
          throws_any([&] {
              parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json("", "", /*include_root_causal=*/false),
                                              fn_resident);
          }));
    check("DFlash-2 Flash-Next: rejects disagreeing is_causal between root and dflash_config",
          throws_any([&] {
              parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json("", "\"is_causal\": true", true, false),
                                              fn_resident);
          }));
    check("DFlash-2 Flash-Next: rejects disagreeing root.block_size vs dflash_config.block_size",
          throws_any([&] {
              parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json("\"block_size\": 16", "", true, false, true, 8),
                                              fn_resident);
          }));
    check("DFlash-2 Flash-Next: rejects hidden_size mismatch (2560 vs 2048 target)",
          throws_any([&] {
              parse_qwen4_dflash2_config_json(make_flashnext_dflash2_json(), Q4DFlash2TargetGeometry{2048, 48, 248320, 8});
          }));
}

// -------------------------------------------------------------------------
// 4. M3 XMX Decode Attention G=12, 48L Layer Slice, and BF16 GDN S_state
// -------------------------------------------------------------------------
void test_xmx_layer_slice_and_gdn_bf16() {
    // M3 XMX decode attention for G=12 (Hq=24, Hkv=2, D=256).
    check("M3 XMX decode attention supports G=12 D=256 (grid_y = 2 * 2 = 4)",
          q4_xmx_attn_gqa_supported(12, 256) && q4_xmx_attn_gqa_supported(8, 256) &&
          !q4_xmx_attn_gqa_supported(4, 256) && !q4_xmx_attn_gqa_supported(12, 128) &&
          q4_xmx_attn_grid_y(2, 12) == 4u && q4_xmx_attn_grid_y(2, 8) == 2u);
    {
        const auto p0 = q4_plan_ms_attn(true, false, true, true, 0, 0, 8, 128, 12, 256);
        const auto p1 = q4_plan_ms_attn(true, false, true, true, 0, 1, 16, 128, 12, 256);
        const auto p_off = q4_plan_ms_attn(true, false, false, true, 0, 1, 16, 128, 12, 256);
        const auto p_miss = q4_plan_ms_attn(true, false, true, false, 0, 1, 16, 128, 12, 256);
        check("Multi-slot QSA G=12 dispatches DenseBf16Xmx (b=0, b=0+1) and honors XE_ATTN_XMX=0 / missing-kernel fallback",
              p0.mode == Q4MsAttnMode::DenseBf16Xmx && p0.num_splits == 4 &&
              p1.mode == Q4MsAttnMode::DenseBf16Xmx && p1.num_splits == 16 &&
              p_off.mode == Q4MsAttnMode::DenseBf16Scalar &&
              p_miss.mode == Q4MsAttnMode::FallbackPerSpan);
    }

    // --prefill-layer-slice up to 48L (kQ4MaxLayerSlice == 64).
    check("kQ4MaxLayerSlice == 64 and accepts 48L Flash-Next while rejecting 49 on 48L / 65 global",
          kQ4MaxLayerSlice == 64 &&
          q4_resolve_prefill_layer_slice(48, nullptr) == 48 &&
          q4_resolve_prefill_layer_slice(std::nullopt, "48") == 48 &&
          throws_any([] { q4_resolve_prefill_layer_slice(65, nullptr); }) &&
          !throws_any([] { q4_check_prefill_layer_slice_supported(48, 1, 1, false, false, true, 48); }) &&
          throws_any([] { q4_check_prefill_layer_slice_supported(49, 1, 1, false, false, true, 48); }));

    // Full 0..48 layer coverage across slice sizes {0, 1, 2, 4, 6, 8, 12, 16, 24, 48}.
    bool all_48_ok = true;
    for (int sl : {0, 1, 2, 4, 6, 8, 12, 16, 24, 48}) {
        PrefillSliceState st;
        st.begin_chunk(/*slot=*/0, /*tok_begin=*/0, /*tok_end=*/512, /*n_layers=*/48, sl, /*last_chunk=*/true, /*ple_idx=*/1);
        int expected_l = 0;
        int ple_runs = 0;
        while (st.in_flight()) {
            const auto p = st.next_slice();
            if (p.layer_begin != expected_l || p.layer_end <= p.layer_begin || p.layer_end > 48) all_48_ok = false;
            if (p.runs_ple) ++ple_runs;
            expected_l = p.layer_end;
            st.complete_slice(p);
        }
        if (expected_l != 48 || ple_runs != 1) all_48_ok = false;
    }
    check("PrefillSliceState covers all 48 Flash-Next layers cleanly for slice={0,1,2,4,6,8,12,16,24,48}", all_48_ok);

    // Stash layout byte accounting for Flash-Next (M=512, H=2560, hc_count=4, ple_embed_dim=2560, 5 taps).
    {
        const auto lo = q4_prefill_slice_stash_layout(/*slice_layers=*/4, 512, 2560, 4, 2560, 5);
        check("PrefillSliceStashLayout exact bytes for Flash-Next H=2560",
              lo.hc_state_bytes == 512ULL * 10240ULL * 2ULL &&
              lo.ple_in_bytes == 512ULL * 2560ULL * 2ULL &&
              lo.dflash_taps_bytes == 5ULL * 512ULL * 2560ULL * 2ULL &&
              lo.total_bytes() == lo.hc_state_bytes + lo.ple_in_bytes + lo.positions_bytes + lo.mrope_pos_bytes + lo.dflash_taps_bytes);
    }

    // XE_GDN_SSTATE=bf16 byte accounting for Flash-Next (36 GDN layers, Hk=16, Hv=48, Dk=128, Dv=128).
    {
        constexpr uint64_t kMiB = 1ULL << 20;
        const uint64_t layer_f32 = gdn_sstate_layer_bytes(GdnStateDtype::F32, 48, 128, 128);
        const uint64_t layer_bf  = gdn_sstate_layer_bytes(GdnStateDtype::BF16, 48, 128, 128);
        const uint64_t slot_f32  = gdn_sstate_bytes(GdnStateDtype::F32, 36, 48, 128, 128, 1);
        const uint64_t slot_bf   = gdn_sstate_bytes(GdnStateDtype::BF16, 36, 48, 128, 128, 1);
        const uint64_t c16_tr_f32 = gdn_sstate_step_traffic_bytes(GdnStateDtype::F32, 36, 48, 128, 128, 16);
        const uint64_t c16_tr_bf  = gdn_sstate_step_traffic_bytes(GdnStateDtype::BF16, 36, 48, 128, 128, 16);
        const uint64_t tp2_bf     = gdn_sstate_bytes(GdnStateDtype::BF16, 36, 24, 128, 128, 1);
        check("XE_GDN_SSTATE=bf16 Flash-Next (36 GDN, Hv=48): 1.5 MiB/layer, 54 MiB/slot (2x less than 108 MiB FP32)",
              layer_f32 == 3ULL * kMiB && layer_bf * 2ULL == layer_f32 &&
              slot_f32 == 108ULL * kMiB && slot_bf == 54ULL * kMiB &&
              c16_tr_bf * 2ULL == c16_tr_f32 && tp2_bf == 27ULL * kMiB);
    }
}

} // namespace

int main() {
    test_k8v4_flashnext_g12();
    test_cpu_cold_moe_flashnext();
    test_dflash2_flashnext_config();
    test_xmx_layer_slice_and_gdn_bf16();
    std::printf("Summary: %d failure(s)\n", g_failed);
    return g_failed ? 1 : 0;
}
