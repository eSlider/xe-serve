// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Real-shape GPU check and microbenchmark of the DeepSeek-V4.1 cold-expert GPU repack (dsv41_exl3_repack_expert in
// kernels/deepseek_v41_ops.cl, one launch per expert) for H = 5120, I = 2304, bits2 = 4 and 5.
//
// An expert arrives from NVMe as raw trellis tiles [K/16, N/16, 8 * bits2] u16 for w1 (K = H, N = I), w3 (H, I) and
// w2 (I, H), plus suh/svh vectors. The repack writes the supertile layout the decode kernels read. Checks: every
// projection is byte-identical to the CPU reference exl3_pack_supertile and suh/svh are copied unchanged, with the raw
// parts only 2-byte aligned as in a staged safetensors extent. Reports the GPU timestamp time of one expert (median of 40
// experts rotating through a pool larger than L2) and the achieved GB/s against 608 GB/s (read raw + write packed).
//
// usage: test_dsv41_repack_gpu <kernel_dir> [device_idx=0]      (XE_SERVE_TS_PROFILE=1 enables the timings)

#include "../src/dsv41_repack.hpp"
#include "../src/l0_runtime.hpp"
#include "../src/qwen4_exl3.hpp"

#include <algorithm>
#include <array>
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

constexpr int H = 5120, I = 2304;
constexpr int kPool = 8;   // experts rotated through, > 2 x L2

struct Proj { int K, N; };
static const std::array<Proj, 3> kProj = {{{H, I}, {H, I}, {I, H}}};

static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

// GPU timestamp us of the kernels launched by `fn` (summed per call), median over `reps` calls.
template <class F>
static double gpu_us(L0Runtime& rt, int reps, F&& fn) {
    for (int i = 0; i < 40; ++i) fn(i);   // ramp the GPU clock before timing
    rt.sync();
    rt.ts_begin();
    std::vector<size_t> ends;
    for (int i = 0; i < reps; ++i) {
        fn(i);
        rt.sync();
        ends.push_back(rt.ts_cursor_);
    }
    rt.ts_recording_ = false;
    std::vector<double> per;
    size_t b = 0;
    for (size_t e : ends) {
        double t = 0;
        for (size_t i = b; i < e; ++i) {
            ze_kernel_timestamp_result_t tr{};
            if (zeEventQueryKernelTimestamp(rt.ts_events_[i], &tr) != ZE_RESULT_SUCCESS) continue;
            t += (double)((tr.global.kernelEnd - tr.global.kernelStart) & rt.ts_mask_) * rt.ts_ns_per_tick_ * 1e-3;
        }
        per.push_back(t);
        b = e;
    }
    return median(per);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    try {
        L0Runtime rt(dev);
        std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
        ze_module_handle_t mod = rt.load_module(kdir, "deepseek_v41_ops");
        ze_kernel_handle_t k_rep = rt.get_kernel(mod, "dsv41_exl3_repack_expert");
        std::mt19937 rng(20261215u);

        for (int bits2 : {4, 5}) {
            // Raw expert as read from NVMe: (raw, suh, svh) x (w1, w3, w2), 256-byte aligned, one device buffer.
            std::array<size_t, 9> roff{};
            size_t cur = 0;
            for (int pj = 0; pj < 3; ++pj) {
                const size_t K = (size_t)kProj[(size_t)pj].K, N = (size_t)kProj[(size_t)pj].N;
                const size_t sizes[3] = {K * N * (size_t)bits2 / 16, K * 2, N * 2};
                for (int q = 0; q < 3; ++q) { roff[(size_t)(pj * 3 + q)] = cur; cur = align_up(cur + sizes[q], 256); }
            }
            const size_t raw_bytes = align_up(cur, 4096);
            // Packed slot, same offsets: the layout of DeepseekV41Model::load_expert().
            std::vector<uint8_t> hraw(raw_bytes);
            for (auto& v : hraw) v = (uint8_t)rng();
            std::vector<std::vector<uint32_t>> cpu(3);
            for (int pj = 0; pj < 3; ++pj) {
                const auto& pr = kProj[(size_t)pj];
                exl3_pack_supertile((const uint16_t*)(hraw.data() + roff[(size_t)pj * 3]), pr.K, pr.N, bits2, cpu[(size_t)pj], 8);
            }
            void* d_raw[kPool];
            void* d_slot[kPool];
            for (int i = 0; i < kPool; ++i) {
                d_raw[i] = rt.alloc_device(raw_bytes, 4096);
                d_slot[i] = rt.alloc_device(raw_bytes, 4096);
                rt.h2d(d_raw[i], hraw.data(), raw_bytes);
            }
            rt.sync();

            Dsv41Repack3 rp{};
            for (int pj = 0; pj < 3; ++pj) {
                rp.k[pj] = kProj[(size_t)pj].K;
                rp.n[pj] = kProj[(size_t)pj].N;
                rp.bits2[pj] = bits2;
                for (int q = 0; q < 3; ++q) { rp.raw_off[(size_t)(pj * 3 + q)] = roff[(size_t)(pj * 3 + q)]; rp.dst_off[(size_t)(pj * 3 + q)] = roff[(size_t)(pj * 3 + q)]; }
            }
            auto launch_expert = [&](int e) {
                rt.launch(k_rep, dsv41_repack_groups(rp), 1u, 1u, 256u, 1u, 1u, (const uint8_t*)d_raw[e], (uint8_t*)d_slot[e], rp);
            };
            auto check_slot = [&](int e, const char* tag) {
                std::vector<uint8_t> out(raw_bytes);
                rt.d2h(out.data(), d_slot[e], raw_bytes);
                rt.sync();
                for (int pj = 0; pj < 3; ++pj) {
                    const auto& pr = kProj[(size_t)pj];
                    const size_t pb = (size_t)pr.K * pr.N * (size_t)bits2 / 16;
                    CHECK(cpu[(size_t)pj].size() * 4 == pb && std::memcmp(out.data() + roff[(size_t)pj * 3], cpu[(size_t)pj].data(), pb) == 0,
                          "%s bits2=%d w%d packed differs from exl3_pack_supertile", tag, bits2, pj);
                    CHECK(std::memcmp(out.data() + roff[(size_t)pj * 3 + 1], hraw.data() + roff[(size_t)pj * 3 + 1], (size_t)pr.K * 2) == 0 &&
                          std::memcmp(out.data() + roff[(size_t)pj * 3 + 2], hraw.data() + roff[(size_t)pj * 3 + 2], (size_t)pr.N * 2) == 0,
                          "%s bits2=%d w%d suh/svh differ", tag, bits2, pj);
                }
            };

            launch_expert(0);
            rt.sync();
            check_slot(0, "whole-expert");
            std::printf("\n[bits2=%d] expert %.2f MiB raw (w1+w3+w2)\n", bits2, 3.0 * H * I * bits2 / 16 / (1 << 20));

            if (rt.ts_enabled_) {
                const double mib = 3.0 * H * I * bits2 / 16 / (1 << 20);
                const double bytes = 2.0 * 3.0 * (double)H * I * bits2 / 16;   // read raw + write packed
                const double us = gpu_us(rt, 40, [&](int i) { launch_expert(i % kPool); });
                std::printf("  repack (1 launch / expert): %.1f us  %.0f GB/s (%.0f%% of 608)  floor %.1f us for %.2f MiB read + write\n",
                            us, bytes / us * 1e-3, bytes / us * 1e-3 / 608.0 * 100.0, bytes / 608e3, mib);
            }
            for (int i = 0; i < kPool; ++i) { rt.free_device(d_raw[i], raw_bytes); rt.free_device(d_slot[i], raw_bytes); }
        }
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
