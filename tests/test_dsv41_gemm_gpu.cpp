// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU parity test for the blocked-tiling BF16-weight linear kernel `dsv41_bf16_linear_xmx_blk` against the
// shared 32x32-tile kernel `dsv41_bf16_linear_xmx` (kernels/deepseek_v41_ops.cl): every output byte must match.
//
// Shapes covered:
//   Engram wkv       N=25600, K=6144, M = 1, 6, 17, 512, 4096   (bf16 out)
//   Indexer i_wproj  N=32,    K=5120, M = 6, 512                (bf16 out)
//   Indexer i_wk     N=128,   K=512,  M = 6, 512, plus M=17 with fp32 out
//   N/M tail shape   N=100,   K=128,  M = 17, 64                (partial N panel and partial M block)
//
// Build: g++ -std=c++20 -O2 -Isrc tests/test_dsv41_gemm_gpu.cpp src/l0_runtime.cpp -lze_loader -pthread \
//            -o build/test_dsv41_gemm_gpu
// Run:   build/test_dsv41_gemm_gpu <kernel_dir> [device_idx=0]

#include "../src/l0_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static std::vector<uint16_t> random_bf16(size_t n, std::mt19937& rng) {
    // Finite bf16 values with a wide exponent spread (down to 2^-12, up to 2^4) and full mantissa entropy: the
    // fp32 dot products round on every path and the bf16 output conversion sees ties.
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const uint32_t sign = rng() & 1u;
        const uint32_t exp = 127u - 12u + (rng() % 17u);
        const uint32_t mant = rng() & 0x7Fu;
        x = (uint16_t)((sign << 15) | (exp << 7) | mant);
    }
    return v;
}

static void run_case(L0Runtime& rt, ze_kernel_handle_t k_ref, ze_kernel_handle_t k_new, int M, int N, int K,
                     int x_stride, int out_f32, std::mt19937& rng) {
    const size_t out_bytes = (size_t)M * (size_t)N * (size_t)(out_f32 ? 4 : 2);
    const std::vector<uint16_t> x = random_bf16((size_t)M * (size_t)x_stride, rng);
    const std::vector<uint16_t> w = random_bf16((size_t)N * (size_t)K, rng);
    void* d_x = rt.alloc_device(x.size() * 2, 256);
    void* d_w = rt.alloc_device(w.size() * 2, 256);
    void* d_ref = rt.alloc_device(out_bytes, 256);
    void* d_new = rt.alloc_device(out_bytes, 256);
    rt.h2d(d_x, x.data(), x.size() * 2);
    rt.h2d(d_w, w.data(), w.size() * 2);
    rt.sync();
    rt.launch(k_ref, (uint32_t)((N + 31) / 32), (uint32_t)((M + 31) / 32), 1u, 128u, 1u, 1u,
              d_x, d_w, d_ref, M, N, K, x_stride, out_f32);
    const int mg = (M + 31) / 32, ng = (N + 127) / 128;
    rt.launch(k_new, (uint32_t)(mg * ng), 1u, 1u, 128u, 1u, 1u,
              d_x, d_w, d_new, M, N, K, x_stride, out_f32);
    rt.sync();
    std::vector<uint8_t> ref(out_bytes), got(out_bytes);
    rt.d2h(ref.data(), d_ref, out_bytes);
    rt.d2h(got.data(), d_new, out_bytes);
    rt.sync();
    size_t ndiff = 0, first = (size_t)-1;
    for (size_t i = 0; i < out_bytes; ++i)
        if (ref[i] != got[i]) { ++ndiff; if (first == (size_t)-1) first = i; }
    if (ndiff != 0) {
        const size_t elem = first / (size_t)(out_f32 ? 4 : 2);
        std::printf("    first diff at byte %zu (row %zu col %zu): ref=%02x%02x new=%02x%02x\n", first,
                    elem / (size_t)N, elem % (size_t)N, ref[first + 1], ref[first], got[first + 1], got[first]);
    }
    CHECK(ndiff == 0, "M=%d N=%d K=%d x_stride=%d out_f32=%d: %zu of %zu output bytes differ", M, N, K, x_stride,
          out_f32, ndiff, out_bytes);
    rt.free_device(d_x, x.size() * 2);
    rt.free_device(d_w, w.size() * 2);
    rt.free_device(d_ref, out_bytes);
    rt.free_device(d_new, out_bytes);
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
        ze_kernel_handle_t k_ref = rt.get_kernel(mod, "dsv41_bf16_linear_xmx");
        ze_kernel_handle_t k_new = rt.get_kernel(mod, "dsv41_bf16_linear_xmx_blk");
        std::mt19937 rng(20261214u);

        std::printf("[P1] Engram wkv shape N=25600 K=6144\n");
        for (int M : {1, 6, 17, 512, 4096}) run_case(rt, k_ref, k_new, M, 25600, 6144, 6144, 0, rng);

        std::printf("[P2] Indexer i_wproj shape N=32 K=5120\n");
        for (int M : {6, 512}) run_case(rt, k_ref, k_new, M, 32, 5120, 5120, 0, rng);

        std::printf("[P3] Indexer i_wk shape N=128 K=512 (bf16 and fp32 out)\n");
        for (int M : {6, 512}) run_case(rt, k_ref, k_new, M, 128, 512, 512, 0, rng);
        run_case(rt, k_ref, k_new, 17, 128, 512, 512, 1, rng);

        std::printf("[P4] Partial N panel and partial M block: N=100 K=128\n");
        for (int M : {17, 64}) run_case(rt, k_ref, k_new, M, 100, 128, 128, 0, rng);
        run_case(rt, k_ref, k_new, 17, 100, 128, 128, 1, rng);

        std::printf("%d checks passed, %d failed\n", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 1;
    }
}
