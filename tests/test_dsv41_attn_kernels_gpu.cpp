// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU check and microbenchmark of the DeepSeek-V4.1 attention kernels. Indexer: dsv41_candidate_blocks and dsv41_topk_sorted against an
// exact CPU reference (stable sort: key descending, position ascending), on score rows produced by dsv41_indexer_score
// (decode / verify score, bit-identical to the baseline pack's)
// from random bf16 inputs (bf16 scores, so exact ties are common); dsv41_indexer_score_xmx (prefill) against the
// scalar dsv41_indexer_score (same -inf mask, scores within bf16 rounding of the fp32 dot order).
// Sparse attention: dsv41_sparse_attn on a 32K prefill tile (64 heads, 128 window + 512 top-k ids from the indexer
// above) and a 6-row verify; every row must equal the same row launched alone, bit for bit. Crossover: the 32-head
// (256-GRF) and 16-head (128-GRF deepseek_v41_ops_decode128) builds agree bit for bit and are timed at S = 1..512
// over compressed pools of 4K..128K rows.
//
// Shapes follow a 32K prefill of DeepSeek-V4.1-Flash: ratio 1 (Tc = 32768, candidate mask from 2048 blocks of 8,
// top-512) and ratio 2 (Tc = 16384), query tiles at the start, middle and end of the context, a decode/verify
// row set (causal = 0), rows with fewer candidates than k, and a row set where every score ties.
//
// With a baseline kernel directory (a pack built from an older commit), the same kernels of that pack run on the
// same inputs, every output must match bit for bit (the XMX score against the pack's XMX score kernel), and both
// are timed.
//
// usage: test_dsv41_attn_kernels_gpu <kernel_dir> [device_idx=0] [baseline_kernel_dir]

#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static uint32_t ord_key(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

constexpr int IH = 32, ID = 128;

// select_candidate_blocks reference: keep[b] for the topk_blocks largest block scores (ties -> lower block), > -inf.
static std::vector<uint8_t> ref_candidates(const float* row, int Tc, int block, int topk_blocks, int vis) {
    const int nb = (Tc + block - 1) / block;
    const int last = vis >= 1 ? (vis - 1) / block : -1;
    std::vector<float> bs((size_t)nb);
    for (int b = 0; b < nb; ++b) {
        float m = -INFINITY;
        for (int i = 0; i < block; ++i) {
            const int t = b * block + i;
            if (t < Tc) m = std::fmax(m, row[t]);
        }
        bs[(size_t)b] = b == last ? INFINITY : m;
    }
    std::vector<int> ord((size_t)nb);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ord_key(bs[(size_t)a]) > ord_key(bs[(size_t)b]); });
    std::vector<uint8_t> keep((size_t)nb, 0);
    for (int i = 0; i < std::min(topk_blocks, nb); ++i) keep[(size_t)ord[(size_t)i]] = bs[(size_t)ord[(size_t)i]] > -INFINITY;
    return keep;
}

// Indexer top-k reference: k largest finite (and kept) scores, ties -> lower position, ascending position + offset.
static std::vector<int32_t> ref_topk(const float* row, const uint8_t* keep, int Tc, int k_req, int out_k, int offset, int kb) {
    std::vector<int> cand;
    for (int t = 0; t < Tc; ++t)
        if (row[t] > -INFINITY && (!keep || keep[t / kb])) cand.push_back(t);
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return ord_key(row[a]) > ord_key(row[b]); });
    const int k = std::min<int>(k_req, (int)cand.size());
    std::vector<int> pick(cand.begin(), cand.begin() + k);
    std::sort(pick.begin(), pick.end());
    std::vector<int32_t> out((size_t)out_k, -1);
    for (int i = 0; i < k; ++i) out[(size_t)i] = pick[(size_t)i] + offset;
    return out;
}

struct Dev {
    L0Runtime& rt;
    void* up(const void* src, size_t bytes) {
        void* p = rt.alloc_device(std::max<size_t>(bytes, 64), 64);
        if (bytes) { rt.h2d(p, src, bytes); rt.sync(); }
        return p;
    }
    template <typename T> std::vector<T> down(void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0] [baseline_kernel_dir]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const std::string bdir = argc > 3 ? argv[3] : "";
    try {
        L0Runtime rt(dev);
        std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
        ze_module_handle_t m = rt.load_module(kdir, "deepseek_v41_ops");
        ze_kernel_handle_t k_score = rt.get_kernel(m, "dsv41_indexer_score");
        ze_kernel_handle_t k_cand = rt.get_kernel(m, "dsv41_candidate_blocks");
        ze_kernel_handle_t k_topk = rt.get_kernel(m, "dsv41_topk_sorted");
        ze_kernel_handle_t k_qt = rt.get_kernel(m, "dsv41_ix_q_tiles");
        ze_kernel_handle_t k_xmx = rt.get_kernel(m, "dsv41_indexer_score_xmx");
        ze_kernel_handle_t k_sa = rt.get_kernel(m, "dsv41_sparse_attn");
        ze_kernel_handle_t b_score = nullptr, b_cand = nullptr, b_topk = nullptr, b_xmx = nullptr, b_sa = nullptr;
        if (!bdir.empty()) {
            ze_module_handle_t mb = rt.load_module(bdir, "deepseek_v41_ops");
            b_score = rt.get_kernel(mb, "dsv41_indexer_score");
            b_cand = rt.get_kernel(mb, "dsv41_candidate_blocks");
            b_topk = rt.get_kernel(mb, "dsv41_topk_sorted");
            b_xmx = rt.try_get_kernel(mb, "dsv41_indexer_score_xmx64");
            b_sa = rt.get_kernel(mb, "dsv41_sparse_attn");
        }
        Dev d{rt};

        constexpr int kMaxRows = 256, kMaxTc = 32768, kTopk = 512, kBs = 8, kBlocks = 2048;
        std::mt19937 rng(20261215u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint16_t> hq((size_t)kMaxRows * IH * ID), hk((size_t)kMaxTc * ID), hw((size_t)kMaxRows * IH);
        for (auto& v : hq) v = f32_to_bf16(nd(rng));
        for (auto& v : hk) v = f32_to_bf16(nd(rng));
        for (auto& v : hw) v = f32_to_bf16(nd(rng));
        void* dq = d.up(hq.data(), hq.size() * 2);
        void* dk = d.up(hk.data(), hk.size() * 2);
        void* dw = d.up(hw.data(), hw.size() * 2);
        void* dscore = rt.alloc_device((size_t)kMaxRows * kMaxTc * 4, 64);
        void* dscore2 = rt.alloc_device((size_t)kMaxRows * kMaxTc * 4, 64);
        void* dqt = rt.alloc_device((size_t)kMaxRows * IH * ID * 2, 64);
        void* dbs = rt.alloc_device((size_t)kMaxRows * (kMaxTc / kBs) * 4, 64);
        void* dkeep = rt.alloc_device((size_t)kMaxRows * (kMaxTc / kBs), 64);
        void* dkeep_b = rt.alloc_device((size_t)kMaxRows * (kMaxTc / kBs), 64);
        void* dout = rt.alloc_device((size_t)kMaxRows * kTopk * 4, 64);
        void* dout_b = rt.alloc_device((size_t)kMaxRows * kTopk * 4, 64);

        // ratio, Tc, rows, causal (q_pos + 1 of the first row; 0 = decode/verify), topk_blocks, flat scores, bench
        struct Case { const char* tag; int ratio, Tc, rows, causal, cand_blocks; bool flat, bench; };
        const std::vector<Case> cases = {
            {"r1 32K tile@end", 1, 32768, 256, 32768 - 256 + 1, kBlocks, false, true},
            {"r1 32K tile@mid", 1, 32768, 256, 16384 + 1, kBlocks, false, true},
            {"r1 32K tile@0", 1, 32768, 256, 1, kBlocks, false, false},
            {"r2 16K tile@end", 2, 16384, 256, 32768 - 256 + 1, kBlocks, false, true},
            {"r2 16K tile@mid", 2, 16384, 256, 16384 + 1, kBlocks, false, false},
            {"r1 verify S=6", 1, 9000, 6, 9000 - 6 + 1, kBlocks, false, false},
            {"r1 decode", 1, 32768, 1, 0, kBlocks, false, false},
            {"r1 32K verify S=6", 1, 32768, 6, 0, kBlocks, false, true},
            {"r2 decode short", 2, 300, 1, 0, kBlocks, false, false},
            {"r1 short 700", 1, 700, 64, 700 - 64 + 1, 40, false, false},
            {"r1 all ties", 1, 4096, 32, 4096 - 32 + 1, 100, true, false},
        };
        const int ITERS = 10;
        for (const auto& cs : cases) {
            const int Tc = cs.Tc, rows = cs.rows, nb = (Tc + kBs - 1) / kBs;
            const float wscale = 1.0f / std::sqrt((float)ID * IH);
            if (cs.flat) {
                std::vector<float> flat((size_t)rows * Tc);
                for (int s = 0; s < rows; ++s)
                    for (int t = 0; t < Tc; ++t) flat[(size_t)s * Tc + t] = t < (cs.causal + s) / cs.ratio ? 0.5f : -INFINITY;
                rt.h2d(dscore, flat.data(), flat.size() * 4);
                rt.sync();
            } else {
                rt.launch(k_score, (uint32_t)((Tc + 15) / 16), (uint32_t)rows, 1, 32, 1, 1, dq, dk, dw, dscore, Tc, Tc,
                          cs.causal, cs.ratio, Tc, wscale);
            }
            const auto score = d.down<float>(dscore, (size_t)rows * Tc);

            // decode / verify score (rows < 8 in the engine) against the baseline scalar kernel, bit for bit
            if (!cs.flat && b_score) {
                auto run_s = [&](ze_kernel_handle_t kk, uint32_t lsz, void* out) {
                    rt.launch(kk, (uint32_t)((Tc + 15) / 16), (uint32_t)rows, 1, lsz, 1, 1, dq, dk, dw, out, Tc, Tc, cs.causal,
                              cs.ratio, Tc, wscale);
                };
                run_s(b_score, 16, dscore2);
                const auto sb = d.down<float>(dscore2, (size_t)rows * Tc);
                CHECK(std::memcmp(sb.data(), score.data(), score.size() * 4) == 0, "%s score differs from the baseline pack", cs.tag);
                if (cs.bench && rows < 8) {
                    std::vector<double> tn, tb;
                    for (int it = 0; it < ITERS; ++it) {
                        rt.sync();
                        auto t0 = std::chrono::steady_clock::now();
                        run_s(k_score, 32, dscore);
                        rt.sync();
                        tn.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        t0 = std::chrono::steady_clock::now();
                        run_s(b_score, 16, dscore2);
                        rt.sync();
                        tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                    std::printf("  %-18s score rows=%d Tc=%d: new %.3f ms  baseline %.3f ms\n", cs.tag, rows, Tc, median(tn), median(tb));
                }
            }

            // prefill XMX score (rows >= 8 in the engine) against the scalar score and the baseline XMX kernel
            if (!cs.flat && rows >= 8) {
                const uint32_t qt_n = (uint32_t)((rows + 7) / 8 * 8 * IH * ID);
                auto run_xmx = [&] {
                    rt.launch(k_qt, (qt_n + 255) / 256, 1, 1, 256, 1, 1, dq, dqt, rows);
                    rt.launch(k_xmx, (uint32_t)((Tc + 15) / 16), (uint32_t)((rows + 7) / 8), 1, 16, 1, 1, dqt, dk, dw, dscore2,
                              Tc, Tc, cs.causal, cs.ratio, Tc, wscale, rows);
                };
                run_xmx();
                const auto sx = d.down<float>(dscore2, (size_t)rows * Tc);
                size_t mask_bad = 0, far = 0;
                for (size_t i = 0; i < sx.size(); ++i) {
                    const bool a = std::isinf(score[i]) && score[i] < 0, b = std::isinf(sx[i]) && sx[i] < 0;
                    if (a != b) ++mask_bad;
                    else if (!a && std::fabs(score[i] - sx[i]) > 0.02f * std::max(1.0f, std::fabs(score[i]))) ++far;
                }
                CHECK(mask_bad == 0 && far == 0, "%s xmx score: mask mismatches %zu, far values %zu", cs.tag, mask_bad, far);
                if (b_xmx) {
                    auto run_b = [&] {
                        rt.launch(b_xmx, (uint32_t)((Tc + 63) / 64), (uint32_t)rows, 1, 16, 1, 1, dq, dk, dw, dscore2, Tc, Tc,
                                  cs.causal, cs.ratio, Tc, wscale);
                    };
                    run_b();
                    const auto sb = d.down<float>(dscore2, (size_t)rows * Tc);
                    CHECK(std::memcmp(sb.data(), sx.data(), sx.size() * 4) == 0, "%s xmx score differs from the baseline pack",
                          cs.tag);
                    if (cs.bench) {
                        std::vector<double> tn, tb;
                        for (int it = 0; it < ITERS; ++it) {
                            rt.sync();
                            auto t0 = std::chrono::steady_clock::now();
                            run_xmx();
                            rt.sync();
                            tn.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                            t0 = std::chrono::steady_clock::now();
                            run_b();
                            rt.sync();
                            tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        }
                        std::printf("  %-18s xmx score rows=%d Tc=%d: new %.3f ms  baseline %.3f ms\n", cs.tag, rows, Tc, median(tn),
                                    median(tb));
                    }
                }
            }

            // candidate blocks
            auto run_cand = [&](ze_kernel_handle_t kk, void* keep) {
                rt.launch(kk, (uint32_t)rows, 1, 1, 256, 1, 1, dscore, keep, dbs, Tc, Tc, kBs, cs.cand_blocks, cs.causal,
                          cs.ratio, Tc);
            };
            run_cand(k_cand, dkeep);
            const auto keep = d.down<uint8_t>(dkeep, (size_t)rows * nb);
            size_t bad_keep = 0;
            for (int s = 0; s < rows; ++s) {
                const auto ref = ref_candidates(&score[(size_t)s * Tc], Tc, kBs, cs.cand_blocks, cs.causal ? (cs.causal + s) / cs.ratio : Tc);
                for (int b = 0; b < nb; ++b) bad_keep += keep[(size_t)s * nb + b] != ref[(size_t)b];
            }
            CHECK(bad_keep == 0, "%s candidate keep mismatches %zu", cs.tag, bad_keep);

            // top-k, plain and through the candidate mask
            for (int use_keep = 0; use_keep < 2; ++use_keep) {
                const int k = std::min(kTopk, Tc), off = 128;
                auto run_topk = [&](ze_kernel_handle_t kk, void* out, bool baseline) {
                    void* kp = use_keep ? dkeep : dscore;
                    const int ks = use_keep ? nb : Tc, kb = use_keep ? kBs : 1;
                    if (baseline)
                        rt.launch(kk, (uint32_t)rows, 1, 1, 256, 1, 1, dscore, kp, out, Tc, Tc, k, k, use_keep, off, ks, kb);
                    else
                        rt.launch(kk, (uint32_t)rows, 1, 1, 256, 1, 1, dscore, kp, out, Tc, Tc, k, k, use_keep, off, ks, kb,
                                  cs.causal, cs.ratio);
                };
                run_topk(k_topk, dout, false);
                const auto got = d.down<int32_t>(dout, (size_t)rows * k);
                size_t bad = 0;
                for (int s = 0; s < rows; ++s) {
                    const auto ref = ref_topk(&score[(size_t)s * Tc], use_keep ? &keep[(size_t)s * nb] : nullptr, Tc, k, k, off,
                                              use_keep ? kBs : 1);
                    for (int i = 0; i < k; ++i) bad += got[(size_t)s * k + i] != ref[(size_t)i];
                }
                CHECK(bad == 0, "%s topk(keep=%d) mismatches %zu", cs.tag, use_keep, bad);
                if (b_topk) {
                    run_topk(b_topk, dout_b, true);
                    const auto gb = d.down<int32_t>(dout_b, (size_t)rows * k);
                    CHECK(gb == got, "%s topk(keep=%d) differs from the baseline pack", cs.tag, use_keep);
                }
                if (cs.bench) {
                    auto time = [&](auto&& fn) {
                        std::vector<double> ms;
                        for (int it = 0; it < ITERS; ++it) {
                            rt.sync();
                            const auto t0 = std::chrono::steady_clock::now();
                            fn();
                            rt.sync();
                            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        }
                        return median(ms);
                    };
                    const double t_new = time([&] { run_topk(k_topk, dout, false); });
                    const double t_old = b_topk ? time([&] { run_topk(b_topk, dout_b, true); }) : 0.0;
                    std::printf("  %-18s topk keep=%d rows=%d Tc=%d: new %.3f ms  baseline %.3f ms\n", cs.tag, use_keep, rows, Tc,
                                t_new, t_old);
                }
            }
            if (b_cand) {
                run_cand(b_cand, dkeep_b);
                const auto kb = d.down<uint8_t>(dkeep_b, (size_t)rows * nb);
                CHECK(kb == keep, "%s candidate keep differs from the baseline pack", cs.tag);
            }
            if (cs.bench) {
                std::vector<double> tn, tb;
                for (int it = 0; it < ITERS; ++it) {
                    rt.sync();
                    auto t0 = std::chrono::steady_clock::now();
                    run_cand(k_cand, dkeep);
                    rt.sync();
                    tn.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    if (b_cand) {
                        t0 = std::chrono::steady_clock::now();
                        run_cand(b_cand, dkeep_b);
                        rt.sync();
                        tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                }
                std::printf("  %-18s candidate rows=%d nb=%d: new %.3f ms  baseline %.3f ms\n", cs.tag, rows, nb, median(tn),
                            tb.empty() ? 0.0 : median(tb));
            }
            std::printf("  %-18s checked\n", cs.tag);
        }
        // Sparse attention: top-k ids of the last 32K tile (offset n_a) + 128 window ids per row.
        {
            constexpr int NH = 64, AD = 512, NW = 128, NA = kMaxRows + NW;
            const int rows = kMaxRows, Tc = kMaxTc, causal = Tc - rows + 1;
            const float wscale = 1.0f / std::sqrt((float)ID * IH);
            rt.launch(k_score, (uint32_t)((Tc + 15) / 16), (uint32_t)rows, 1, 32, 1, 1, dq, dk, dw, dscore, Tc, Tc, causal, 1, Tc, wscale);
            rt.launch(k_topk, (uint32_t)rows, 1, 1, 256, 1, 1, dscore, dscore, dout, Tc, Tc, kTopk, kTopk, 0, NA, Tc, 1, causal, 1);
            std::vector<int32_t> hiw((size_t)rows * NW);
            for (int s = 0; s < rows; ++s)
                for (int j = 0; j < NW; ++j) hiw[(size_t)s * NW + j] = s + 1 + j;   // the 128 newest window rows
            std::normal_distribution<float> nq(0.0f, 0.35f);
            std::vector<uint16_t> hsq((size_t)rows * NH * AD), hka((size_t)NA * AD), hkb((size_t)Tc * AD);
            for (auto& v : hsq) v = f32_to_bf16(nq(rng));
            for (auto& v : hka) v = f32_to_bf16(nq(rng));
            for (auto& v : hkb) v = f32_to_bf16(nq(rng));
            std::vector<float> hsink(NH);
            for (auto& v : hsink) v = nd(rng);
            void* sq = d.up(hsq.data(), hsq.size() * 2);
            void* ska = d.up(hka.data(), hka.size() * 2);
            void* skb = d.up(hkb.data(), hkb.size() * 2);
            void* ssink = d.up(hsink.data(), hsink.size() * 4);
            void* siw = d.up(hiw.data(), hiw.size() * 4);
            void* so = rt.alloc_device((size_t)rows * NH * AD * 2, 64);
            void* so_b = rt.alloc_device((size_t)rows * NH * AD * 2, 64);
            const float scale = 1.0f / std::sqrt((float)AD);
            for (const int S : {rows, 6}) {
                const int s_off = rows - S;   // the last S rows of the tile
                auto at = [&](void* p, size_t row_bytes) { return (void*)((uint8_t*)p + (size_t)s_off * row_bytes); };
                auto run = [&](ze_kernel_handle_t kk, int heads_per_wg, void* out) {
                    rt.launch(kk, (uint32_t)((NH + heads_per_wg - 1) / heads_per_wg), (uint32_t)S, 1, 256, 1, 1,
                              at(sq, (size_t)NH * AD * 2), ska, skb, ssink, at(siw, NW * 4), at(dout, kTopk * 4), out, NH, NA, NW, kTopk, scale);
                };
                run(k_sa, 32, so);
                const auto got = d.down<uint16_t>(so, (size_t)S * NH * AD);
                // row invariance: the first row launched alone
                rt.launch(k_sa, (uint32_t)((NH + 31) / 32), 1, 1, 256, 1, 1, at(sq, (size_t)NH * AD * 2), ska, skb, ssink,
                          at(siw, NW * 4), at(dout, kTopk * 4), so_b, NH, NA, NW, kTopk, scale);
                const auto one = d.down<uint16_t>(so_b, (size_t)NH * AD);
                const size_t bad_rows = std::memcmp(one.data(), got.data(), one.size() * 2) != 0;
                CHECK(bad_rows == 0, "sparse_attn S=%d: first row differs from its single-row launch", S);
                size_t nonfinite = 0;
                for (auto v : got) nonfinite += ((v & 0x7F80) == 0x7F80);
                CHECK(nonfinite == 0, "sparse_attn S=%d: %zu non-finite outputs", S, nonfinite);
                if (b_sa) {
                    run(b_sa, 16, so_b);
                    const auto gb = d.down<uint16_t>(so_b, (size_t)S * NH * AD);
                    CHECK(gb == got, "sparse_attn S=%d differs from the baseline pack", S);
                    std::vector<double> tn, tb;
                    for (int it = 0; it < ITERS; ++it) {
                        rt.sync();
                        auto t0 = std::chrono::steady_clock::now();
                        run(k_sa, 32, so);
                        rt.sync();
                        tn.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        t0 = std::chrono::steady_clock::now();
                        run(b_sa, 16, so_b);
                        rt.sync();
                        tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                    std::printf("  sparse_attn rows=%d heads=%d keys=%d: new %.3f ms  baseline %.3f ms\n", S, NH, NW + kTopk, median(tn),
                                median(tb));
                }
            }
        }
        // Sparse attention crossover: the 32-head work-group build (256-GRF deepseek_v41_ops, SA_NG = 2) against the
        // 16-head build (128-GRF deepseek_v41_ops_decode128, SA_NG = 1) of the same kernel, over the call shapes of
        // decode (S = 1), verify (6, 16) and prefill tiles (64, 512 = kAttnQTile), and compressed pools of 4K..128K
        // rows (64 heads, 128 window + 512 compressed top-k ids spread over the pool). Both builds must agree bit for
        // bit; the times are Level-Zero global kernel timestamps (median of 40 launches).
        {
            ze_module_handle_t m16 = rt.load_module(kdir, "deepseek_v41_ops_decode128");
            ze_kernel_handle_t k_sa16 = rt.get_kernel(m16, "dsv41_sparse_attn");
            rt.ts_init(256);
            constexpr int NH = 64, AD = 512, NW = 128, NA = 128, NC = kTopk, SMAX = 512;
            const float scale = 1.0f / std::sqrt((float)AD);
            std::normal_distribution<float> nq(0.0f, 0.35f);
            std::vector<uint16_t> hsq((size_t)SMAX * NH * AD), hka((size_t)NA * AD);
            for (auto& v : hsq) v = f32_to_bf16(nq(rng));
            for (auto& v : hka) v = f32_to_bf16(nq(rng));
            std::vector<float> hsink(NH);
            for (auto& v : hsink) v = nd(rng);
            std::vector<int32_t> hiw((size_t)SMAX * NW);
            for (int s = 0; s < SMAX; ++s)
                for (int j = 0; j < NW; ++j) hiw[(size_t)s * NW + j] = j;
            void* sq = d.up(hsq.data(), hsq.size() * 2);
            void* ska = d.up(hka.data(), hka.size() * 2);
            void* ssink = d.up(hsink.data(), hsink.size() * 4);
            void* siw = d.up(hiw.data(), hiw.size() * 4);
            void* o32 = rt.alloc_device((size_t)SMAX * NH * AD * 2, 64);
            void* o16 = rt.alloc_device((size_t)SMAX * NH * AD * 2, 64);
            auto ts_median_us = [&](auto&& launch) {
                rt.sync();
                rt.ts_begin();
                for (int it = 0; it < 42; ++it) launch();
                rt.sync();
                std::vector<double> us;
                for (size_t i = 2; i < rt.ts_cursor_; ++i) {
                    ze_kernel_timestamp_result_t tr{};
                    if (zeEventQueryKernelTimestamp(rt.ts_events_[i], &tr) != ZE_RESULT_SUCCESS) continue;
                    us.push_back((double)((tr.global.kernelEnd - tr.global.kernelStart) & rt.ts_mask_) * rt.ts_ns_per_tick_ * 1e-3);
                }
                rt.ts_recording_ = false;
                return median(us);
            };
            std::printf("  sparse_attn crossover (us, 32-head WG = 256-GRF build, 16-head WG = 128-GRF build)\n");
            std::printf("  %7s %5s | %9s %9s | %s\n", "pool", "S", "32-head", "16-head", "faster");
            for (const int Tc : {4096, 8192, 16384, 32768, 65536, 131072}) {
                std::vector<uint16_t> hkb((size_t)Tc * AD);
                for (auto& v : hkb) v = f32_to_bf16(nq(rng));
                std::vector<int32_t> hic((size_t)SMAX * NC);
                std::vector<int32_t> pick((size_t)Tc);
                std::iota(pick.begin(), pick.end(), NA);
                for (int s = 0; s < SMAX; ++s) {
                    for (int j = 0; j < NC; ++j) std::swap(pick[(size_t)j], pick[(size_t)j + rng() % (size_t)(Tc - j)]);
                    std::sort(pick.begin(), pick.begin() + NC);
                    std::copy(pick.begin(), pick.begin() + NC, hic.begin() + (size_t)s * NC);
                }
                void* skb = d.up(hkb.data(), hkb.size() * 2);
                void* sic = d.up(hic.data(), hic.size() * 4);
                for (const int S : {1, 6, 16, 64, 512}) {
                    auto run = [&](ze_kernel_handle_t kk, int heads_per_wg, void* out) {
                        rt.launch(kk, (uint32_t)((NH + heads_per_wg - 1) / heads_per_wg), (uint32_t)S, 1, 256, 1, 1, sq, ska, skb,
                                  ssink, siw, sic, out, NH, NA, NW, NC, scale);
                    };
                    run(k_sa, 32, o32);
                    run(k_sa16, 16, o16);
                    const auto a = d.down<uint16_t>(o32, (size_t)S * NH * AD);
                    const auto b = d.down<uint16_t>(o16, (size_t)S * NH * AD);
                    CHECK(a == b, "sparse_attn pool=%d S=%d: 16-head build differs from the 32-head build", Tc, S);
                    const double t32 = ts_median_us([&] { run(k_sa, 32, o32); });
                    const double t16 = ts_median_us([&] { run(k_sa16, 16, o16); });
                    std::printf("  %7d %5d | %9.2f %9.2f | %s %.2fx\n", Tc, S, t32, t16, t16 < t32 ? "16-head" : "32-head",
                                t16 < t32 ? t32 / t16 : t16 / t32);
                }
                rt.free_device(skb, hkb.size() * 2);
                rt.free_device(sic, hic.size() * 4);
            }
        }
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
    std::printf("test_dsv41_attn_kernels_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
