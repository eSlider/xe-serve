// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU check and microbenchmark of the Split-K EXL3 dense decode (src/exl3_dense_dec_sk.hpp) on the projection shapes
// of the EXL3 engines (Qwen4, DeepSeek-V4.1, Llama, Gemma-4, Qwen3.8, Inkling-2), without a model:
//   1. M invariance: through the production launcher exl3_dense_dec_launch, every row of an M = 6 and an M = 16 launch
//      equals the same row launched alone (M = 1), bit for bit; checked for the Split-K and single-pass kernels.
//   2. Split-K against the single-pass kernel: only the FP32 order of the K-block sums differs, so the outputs must
//      agree to cosine >= 0.999999 and every element within max(2 bf16 ulps of the element, RMS / 128): the two bf16
//      roundings of slightly different FP32 sums differ by an ulp or two, and near-zero outputs (where the order changes
//      the cancellation) need the RMS-scaled floor.
//   3. FP32 output (exl3_mul1_dense_dec_sk_reduce_f32) against the lm_head kernel of the same bit rate: the same M
//      invariance, cosine >= 0.999999 and max error <= 1e-4 of the output RMS (no bf16 rounding on either side).
//   4. Timing from Level-Zero global kernel timestamps (pass 1 + reduce for Split-K), sk = 1 (single pass) / 2 / 4 / 8,
//      M = 1 and 6, with weights rotated over >= 96 MiB of copies so every launch reads its weights from GDDR6 as in a
//      real decode step (an L2-hot loop would overstate the bandwidth). The planner's sk is marked with '*'.
//
// usage: test_exl3_dec_sk_gpu <kernel_dir> [device_idx=0] [iters=40]
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o test_exl3_dec_sk_gpu tests/test_exl3_dec_sk_gpu.cpp src/l0_runtime.cpp -lze_loader -lpthread

#include "../src/exl3_dense_dec_sk.hpp"
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static uint16_t f32_to_f16(float f) {
    // round-to-nearest-even FP16 for |f| in the normal range used here
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t r = (uint32_t)(e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t)(sign | r);
}
static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Shape { const char* tag; int N, K, bits2; };

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <kernel_dir> [device_idx=0] [iters=40]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const int iters = argc > 3 ? std::max(4, std::atoi(argv[3])) : 40;
    try {
        L0Runtime rt(dev);
        rt.ts_init(8192);
        ze_module_handle_t m = rt.load_module(kdir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
        Exl3DecSk sk_on = exl3_dec_sk_load(rt, m);
        if (!sk_on.enabled) {
            std::printf("XE_EXL3_NO_SK=1 is set: nothing to test\n");
            return 2;
        }
        Exl3DecSk sk_off;  // disabled: single-pass kernel
        std::array<ze_kernel_handle_t, kExl3NumAllBitrates> dec{};
        for (size_t i = 0; i < dec.size(); ++i)
            dec[i] = rt.get_kernel(m, "exl3_mul1_dense_dec_b" + std::to_string(kExl3AllBits2[i]));

        const Shape shapes[] = {
            {"qwen4 k/v_proj b12", 512, 2048, 12},
            {"qwen4 shared gate/up b10", 512, 2048, 10},
            {"qwen4 index_qk b12", 640, 2048, 12},
            {"qwen4 vision attn b12", 1152, 1152, 12},
            {"qwen4 shared down b10", 2048, 512, 10},
            {"qwen4 o_proj b12", 2048, 4096, 12},
            {"qwen4 in_proj_z b10", 4096, 2048, 10},
            {"qwen4 in_proj_qkv b10", 8192, 2048, 10},
            {"dsv41 wkv/c_wkv b12", 512, 5120, 12},
            {"dsv41 wo_a slice b12", 1024, 4096, 12},
            {"dsv41 wq_a b12", 1280, 5120, 12},
            {"dsv41 sw1/sw3 b12", 2304, 5120, 12},
            {"dsv41 i_wq_b b12", 4096, 1280, 12},
            {"dsv41 wo_b b12", 5120, 8192, 12},
            {"dsv41 sw2 b12", 5120, 2304, 12},
            {"dsv41 wkv b3", 512, 5120, 3},
            {"llama8b k/v b8", 1024, 4096, 8},
            {"gemma4-12b kv b8", 1024, 3840, 8},
            {"qwen38-27b kv b8", 1024, 5120, 8},
            {"generic 1920 b8", 1920, 4096, 8},
            {"generic 256 b16", 256, 4096, 16},
        };

        std::mt19937 rng(1234);
        std::uniform_int_distribution<uint32_t> ub;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<double> sk_speedups;
        std::printf("%-26s %5s %5s %3s %2s | %9s %9s %9s %9s | %4s %8s %6s\n", "shape", "N", "K", "b", "M", "sk1 us",
                    "sk2 us", "sk4 us", "sk8 us", "pick", "pick/sk1", "%peak");
        for (const Shape& sh : shapes) {
            const int N = sh.N, K = sh.K, b = sh.bits2;
            const int rows_per_blk = 2 * b;
            const size_t w_words = (size_t)(K / 128) * rows_per_blk * N;
            const size_t w_bytes = w_words * 4;
            const int ncopy = (int)std::max<size_t>(2, ((size_t)96 << 20) / w_bytes + 1);
            std::vector<uint32_t> hw(w_words);
            for (auto& v : hw) v = ub(rng);
            std::vector<void*> dw((size_t)ncopy);
            for (auto& p : dw) {
                p = rt.alloc_device(w_bytes, 64);
                rt.h2d(p, hw.data(), w_bytes);
                rt.sync();
            }
            std::vector<uint16_t> hsvh((size_t)N), ha((size_t)16 * K);
            for (auto& v : hsvh) v = f32_to_f16(0.5f + 0.25f * std::fabs(nd(rng)));
            for (auto& v : ha) v = f32_to_f16(0.1f * nd(rng));
            void* dsvh = rt.alloc_device((size_t)N * 2, 64);
            void* da = rt.alloc_device((size_t)16 * K * 2, 64);
            void* d_out = rt.alloc_device((size_t)16 * N * 2, 64);
            void* d_one = rt.alloc_device((size_t)N * 2, 64);
            void* d_part = rt.alloc_device(exl3_dec_sk_part_bytes(8, 16, N), 64);  // every sk of the sweep
            rt.h2d(dsvh, hsvh.data(), hsvh.size() * 2);
            rt.h2d(da, ha.data(), ha.size() * 2);
            rt.sync();
            const int slot = exl3_bits2_index(b);
            ze_kernel_handle_t k_dec = b == 3 ? rt.get_kernel(m, "exl3_mul1_dense_dec_b3") : dec[(size_t)slot];
            ze_kernel_handle_t k_sk1 = b == 3 ? sk_on.pass1_b3 : sk_on.pass1[(size_t)slot];
            auto down = [&](void* p, size_t n) {
                std::vector<uint16_t> v(n);
                rt.sync();
                rt.d2h(v.data(), p, n * 2);
                rt.sync();
                return v;
            };

            // 1 + 2: invariance and Split-K vs single pass, through the production launcher.
            for (const Exl3DecSk* s : {&sk_on, &sk_off}) {
                const char* nm = s->enabled ? "split-k" : "single-pass";
                for (const int M : {6, 16}) {
                    exl3_dense_dec_launch(rt, *s, k_dec, b, da, dw[0], dsvh, d_out, M, N, K, 1);
                    const auto all = down(d_out, (size_t)M * N);
                    int bad = 0;
                    for (int r = 0; r < M; ++r) {
                        exl3_dense_dec_launch(rt, *s, k_dec, b, (uint16_t*)da + (size_t)r * K, dw[0], dsvh, d_one, 1, N, K, 1);
                        const auto one = down(d_one, (size_t)N);
                        bad += std::memcmp(one.data(), all.data() + (size_t)r * N, (size_t)N * 2) != 0;
                    }
                    CHECK(bad == 0, "%s %s M=%d: %d rows differ from their M=1 launch", sh.tag, nm, M, bad);
                }
            }
            {
                const int M = 16;
                exl3_dense_dec_launch(rt, sk_on, k_dec, b, da, dw[0], dsvh, d_out, M, N, K, 1);
                const auto a = down(d_out, (size_t)M * N);
                exl3_dense_dec_launch(rt, sk_off, k_dec, b, da, dw[0], dsvh, d_out, M, N, K, 1);
                const auto r = down(d_out, (size_t)M * N);
                double dot = 0, na = 0, nr = 0, max_err = 0;
                int nonfinite = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double x = bf16_to_f32(a[i]), y = bf16_to_f32(r[i]);
                    if (!std::isfinite(x) || !std::isfinite(y)) { ++nonfinite; continue; }
                    dot += x * y; na += x * x; nr += y * y;
                    max_err = std::max(max_err, std::fabs(x - y));
                }
                const double rms = std::sqrt(nr / (double)a.size());
                int far = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double x = bf16_to_f32(a[i]), y = bf16_to_f32(r[i]);
                    const double mag = std::max(std::fabs(x), std::fabs(y));
                    const double ulp = mag > 0 ? std::ldexp(1.0, std::ilogb(mag) - 7) : 0.0;
                    far += std::fabs(x - y) > std::max(2.0 * ulp, rms / 128.0);
                }
                const double cs = dot / std::sqrt(na * nr + 1e-300);
                CHECK(nonfinite == 0 && cs >= 0.999999 && far == 0, "%s split-k vs single-pass: cos=%.9f far=%d nonfinite=%d",
                      sh.tag, cs, far, nonfinite);
                std::printf("  %-26s split-k vs single-pass: cos=%.10f max_err/rms=%.5f\n", sh.tag, cs, max_err / rms);
            }

            // FP32 output (lm_head kernel family vs Split-K + FP32 reduce), M invariance and agreement.
            if (exl3_dec_sk_split(N, K, sk_on.target_wgs) > 1 && (b == 8 || b == 10 || b == 12 || b == 16)) {
                ze_kernel_handle_t k_lmh = rt.get_kernel(m, "exl3_mul1_lmhead_dec_b" + std::to_string(b));
                void* f_all = rt.alloc_device((size_t)6 * N * 4, 64);
                void* f_one = rt.alloc_device((size_t)N * 4, 64);
                auto downf = [&](void* p, size_t n) {
                    std::vector<float> v(n);
                    rt.sync();
                    rt.d2h(v.data(), p, n * 4);
                    rt.sync();
                    return v;
                };
                exl3_dense_dec_launch(rt, sk_on, k_lmh, b, da, dw[0], dsvh, f_all, 6, N, K, 1, true);
                const auto all = downf(f_all, (size_t)6 * N);
                int bad = 0;
                for (int r = 0; r < 6; ++r) {
                    exl3_dense_dec_launch(rt, sk_on, k_lmh, b, (uint16_t*)da + (size_t)r * K, dw[0], dsvh, f_one, 1, N, K, 1, true);
                    const auto one = downf(f_one, (size_t)N);
                    bad += std::memcmp(one.data(), all.data() + (size_t)r * N, (size_t)N * 4) != 0;
                }
                CHECK(bad == 0, "%s split-k f32 M=6: %d rows differ from their M=1 launch", sh.tag, bad);
                exl3_dense_dec_launch(rt, sk_off, k_lmh, b, da, dw[0], dsvh, f_all, 6, N, K, 1, true);
                const auto ref = downf(f_all, (size_t)6 * N);
                double dot = 0, na = 0, nr = 0, max_err = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    dot += (double)all[i] * ref[i]; na += (double)all[i] * all[i]; nr += (double)ref[i] * ref[i];
                    max_err = std::max(max_err, (double)std::fabs(all[i] - ref[i]));
                }
                const double cs = dot / std::sqrt(na * nr + 1e-300);
                const double rel = max_err / std::sqrt(nr / (double)ref.size());
                CHECK(cs >= 0.999999 && rel <= 1e-4, "%s split-k f32 vs lm_head kernel: cos=%.10f max_err/rms=%.2e", sh.tag, cs, rel);
                std::printf("  %-26s split-k f32 vs lm_head kernel: cos=%.10f max_err/rms=%.2e\n", sh.tag, cs, rel);
                rt.free_device(f_all, (size_t)6 * N * 4);
                rt.free_device(f_one, (size_t)N * 4);
            }

            // 3: GPU timestamps, weights rotated over the copies.
            const int pick = exl3_dec_sk_split(N, K, sk_on.target_wgs);
            for (const int M : {1, 6}) {
                double us[4] = {0, 0, 0, 0};
                const int sks[4] = {1, 2, 4, 8};
                for (int t = 0; t < 4; ++t) {
                    const int sk = sks[t];
                    if (sk > 1 && 4 * sk > K / 128) { us[t] = -1; continue; }
                    rt.sync();
                    rt.ts_begin();
                    for (int it = 0; it < iters; ++it) {
                        void* w = dw[(size_t)(it % ncopy)];
                        if (sk == 1) {
                            rt.launch(k_dec, (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u, da, w, dsvh, d_out, M, N, K, 1);
                        } else {
                            rt.launch(k_sk1, (uint32_t)((N + 127) / 128), (uint32_t)sk, 1u, 512u, 1u, 1u, da, w, d_part, M, N, K, 1);
                            rt.launch(sk_on.reduce, (uint32_t)((N + 127) / 128), (uint32_t)M, 1u, 128u, 1u, 1u, d_part, dsvh, d_out, M, N, sk, 1);
                        }
                    }
                    rt.sync();
                    std::vector<double> per_it((size_t)iters, 0.0);
                    const size_t per = sk == 1 ? 1 : 2;
                    for (size_t i = 0; i < rt.ts_cursor_; ++i) {
                        ze_kernel_timestamp_result_t tr{};
                        if (zeEventQueryKernelTimestamp(rt.ts_events_[i], &tr) != ZE_RESULT_SUCCESS) continue;
                        const uint64_t dt = (tr.global.kernelEnd - tr.global.kernelStart) & rt.ts_mask_;
                        per_it[i / per] += (double)dt * rt.ts_ns_per_tick_ * 1e-3;
                    }
                    rt.ts_recording_ = false;
                    std::sort(per_it.begin() + 2, per_it.end());  // drop the 2 warm-up iterations
                    us[t] = per_it[2 + (per_it.size() - 2) / 2];
                }
                const int pt = pick == 1 ? 0 : pick == 2 ? 1 : pick == 4 ? 2 : 3;
                const double floor_us = (double)w_bytes / 608e3;  // 608 GB/s GDDR6 peak, bytes / (GB/s) -> us
                char cell[4][16];
                for (int t = 0; t < 4; ++t) {
                    if (us[t] < 0) std::snprintf(cell[t], sizeof cell[t], "%9s", "-");
                    else std::snprintf(cell[t], sizeof cell[t], "%8.2f%c", us[t], t == pt ? '*' : ' ');
                }
                std::printf("%-26s %5d %5d %3d %2d | %s %s %s %s | %4d %7.2fx %5.1f%%\n", sh.tag, N, K, b, M, cell[0], cell[1],
                            cell[2], cell[3], pick, us[0] / us[pt], 100.0 * floor_us / us[pt]);
                if (pick > 1) sk_speedups.push_back(us[0] / us[pt]);
            }
            for (auto* p : dw) rt.free_device(p, w_bytes);
            rt.free_device(dsvh, (size_t)N * 2);
            rt.free_device(da, (size_t)16 * K * 2);
            rt.free_device(d_out, (size_t)16 * N * 2);
            rt.free_device(d_one, (size_t)N * 2);
            rt.free_device(d_part, exl3_dec_sk_part_bytes(8, 16, N));
        }
        // 5% band: medians of one session move a few percent between runs.
        for (const double s : sk_speedups) CHECK(s >= 0.95, "a planner-picked Split-K launch is slower than the single pass (%.2fx)", s);
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
    std::printf("test_exl3_dec_sk_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
