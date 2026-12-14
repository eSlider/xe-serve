// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Silicon conformance test of the L2-strip dense EXL3 prefill engine (kernels/exl3_dense_prefill_l2.cl +
// src/exl3_dense_prefill.hpp) against the existing per-tile prefill kernels of kernels/qwen4_exl3.cl, WITHOUT a model:
//   1. every FP16 strip kernel (b4 .. b16) and every INT8 strip kernel (b4 .. b10) through the production host path
//      exl3_dp_launch_part (prep + planner + strips + GEMM + epilogue), on a partial row tile (M = 300) and a partial
//      last strip,
//   2. a multi-strip projection (K = 17408 forces 512-column strips) and a 2048-row chunk,
//   3. two parts written into one fused output row (ldc / col_off),
//   4. the no-output-Hadamard epilogue (apply_h128 = 0),
//   5. outlier activations (per-128-group INT8 scales).
// FP16 strips must match the existing exact FP16 kernels (cosine >= 0.99999); INT8 strips must match the existing INT8
// kernels' numerics (cosine >= 0.99999) and stay within the INT8 error budget of the exact FP16 result (cosine >= 0.9998).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o test_exl3_dense_prefill_gpu tests/test_exl3_dense_prefill_gpu.cpp src/l0_runtime.cpp -lze_loader -lpthread
//   ZE_AFFINITY_MASK=<idle gpu> ./test_exl3_dense_prefill_gpu <kernel_dir> [device_idx=0]
#include "../src/exl3_dense_prefill.hpp"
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

static uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
static float bf2f(uint16_t b) { uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t f2h(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return static_cast<uint16_t>(sign);
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t h = sign | (static_cast<uint32_t>(e) << 10) | (m >> 13);
    if ((m & 0x1FFFu) > 0x1000u || ((m & 0x1FFFu) == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

struct Cmp { double cos, rel_rms; };
// Compares columns [c0, c0 + n) of two row-major BF16 matrices with pitches pa / pb.
static Cmp compare(const std::vector<uint16_t>& a, int pa, const std::vector<uint16_t>& b, int pb, int M, int c0a, int c0b, int n) {
    double dot = 0, na = 0, nb = 0, de = 0;
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < n; ++c) {
            const double x = bf2f(a[static_cast<size_t>(m) * pa + c0a + c]);
            const double y = bf2f(b[static_cast<size_t>(m) * pb + c0b + c]);
            dot += x * y; na += x * x; nb += y * y; de += (x - y) * (x - y);
        }
    }
    return {dot / std::sqrt(na * nb + 1e-30), std::sqrt(de / (na + 1e-30))};
}

struct Fixture {
    L0Runtime& rt;
    Exl3DpKernels dp;
    ze_kernel_handle_t k_in_f16 = nullptr, k_in_i8 = nullptr;
    std::mt19937 rng{20261213};

    void* up(const void* h, size_t bytes) {
        void* p = rt.alloc_device(bytes, 64);
        rt.h2d(p, h, bytes);
        rt.sync();
        return p;
    }
    void* zeros(size_t bytes) {
        void* p = rt.alloc_device(bytes, 64);
        rt.memset_zero(p, bytes);
        rt.sync();
        return p;
    }
};

struct Weights {
    int N = 0, K = 0, bits2 = 0;
    void* w = nullptr;     // canonical 128-K super-tile pack
    void* svh = nullptr;   // [N] FP16
};

static Weights make_weights(Fixture& f, int N, int K, int bits2) {
    Weights w; w.N = N; w.K = K; w.bits2 = bits2;
    std::vector<uint32_t> hw(static_cast<size_t>(K / 128) * (2 * bits2) * N);
    for (auto& v : hw) v = static_cast<uint32_t>(f.rng());
    std::vector<uint16_t> hsvh(N);
    for (auto& s : hsvh) s = f2h(0.5f + static_cast<float>(f.rng() % 1000) / 1000.0f);
    w.w = f.up(hw.data(), hw.size() * 4);
    w.svh = f.up(hsvh.data(), hsvh.size() * 2);
    return w;
}

struct Acts {
    int M = 0, K = 0;
    void* x = nullptr;     // [M, K] BF16
    void* suh = nullptr;   // [K] FP16
};

static Acts make_acts(Fixture& f, int M, int K, float outlier) {
    Acts a; a.M = M; a.K = K;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> hx(static_cast<size_t>(M) * K), hsuh(K);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) hx[static_cast<size_t>(m) * K + k] = f2bf(nd(f.rng) * ((k == 17 || k == 1031 % K) ? outlier : 1.0f));
    for (auto& s : hsuh) s = f2h((f.rng() & 1) ? 1.0f : -1.0f);
    a.x = f.up(hx.data(), hx.size() * 2);
    a.suh = f.up(hsuh.data(), hsuh.size() * 2);
    return a;
}

// Reference outputs of the existing per-tile kernels (exact FP16 and, for bits2 <= 10, INT8) as BF16 [M, N].
struct Ref { std::vector<uint16_t> f16, i8; bool has_i8 = false; };

static Ref run_reference(Fixture& f, ze_module_handle_t mod_ref, const Acts& a, const Weights& w, int apply) {
    const int M = a.M, N = w.N, K = w.K;
    const std::string bn = "b" + std::to_string(w.bits2);
    ze_kernel_handle_t k16 = f.rt.get_kernel(mod_ref, "exl3_mul1_dense_pre_f16_" + bn);
    void* a16 = f.zeros(static_cast<size_t>(M) * K * 2);
    void* o16 = f.zeros(static_cast<size_t>(M) * N * 2);
    f.rt.launch(f.k_in_f16, static_cast<uint32_t>(K / 128), static_cast<uint32_t>(M), 1u, 16u, 1u, 1u, a.x, a.suh, a16, M, K);
    f.rt.launch(k16, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 127) / 128), 1u, 128u, 1u, 1u, a16, w.w, w.svh, o16, M, N, K, apply);
    Ref r;
    r.f16.resize(static_cast<size_t>(M) * N);
    f.rt.sync();
    f.rt.d2h(r.f16.data(), o16, r.f16.size() * 2);
    f.rt.sync();
    if (w.bits2 <= 10) {
        ze_kernel_handle_t k8 = f.rt.get_kernel(mod_ref, "exl3_mul1_dense_pre_i8_" + bn);
        void* a8 = f.zeros(static_cast<size_t>(M) * K);
        void* sx = f.zeros(static_cast<size_t>(K / 128) * M * 4);
        void* xh = f.zeros(static_cast<size_t>(M) * 4);
        void* o8 = f.zeros(static_cast<size_t>(M) * N * 2);
        f.rt.launch(f.k_in_i8, static_cast<uint32_t>(M), 1u, 1u, 128u, 1u, 1u, a.x, a.suh, a8, sx, xh, M, K);
        f.rt.launch(k8, static_cast<uint32_t>((N + 127) / 128), static_cast<uint32_t>((M + 127) / 128), 1u, 128u, 1u, 1u, a8, sx, xh, w.w, w.svh, o8, M, N, K, apply);
        r.i8.resize(static_cast<size_t>(M) * N);
        f.rt.sync();
        f.rt.d2h(r.i8.data(), o8, r.i8.size() * 2);
        f.rt.sync();
        r.has_i8 = true;
    }
    return r;
}

static Exl3DpScratch make_scratch(Fixture& f, int M, int K) {
    Exl3DpScratch s;
    s.strip = f.zeros(exl3_dp_scratch_bytes());
    s.a_f16 = f.zeros(static_cast<size_t>(M) * K * 2);
    s.a_i8  = f.zeros(static_cast<size_t>(M) * K);
    s.sx    = f.zeros(static_cast<size_t>(K / 128) * M * 4);
    s.xhat  = f.zeros(static_cast<size_t>(M) * 4);
    return s;
}

static std::vector<uint16_t> run_strips(Fixture& f, const Exl3DpScratch& s, Exl3DpPath path, const Acts& a, const Weights& w, int apply, int ldc, int col_off, void* out) {
    Exl3DpPart p;
    p.x = a.x; p.suh = a.suh; p.w_pack = w.w; p.svh = w.svh; p.out = out;
    p.M = a.M; p.N = w.N; p.K = w.K; p.bits2 = w.bits2; p.ldc = ldc; p.col_off = col_off; p.apply_h128 = apply;
    exl3_dp_launch_part(f.rt, f.dp, s, path, p);
    f.rt.sync();
    std::vector<uint16_t> h(static_cast<size_t>(a.M) * ldc);
    f.rt.d2h(h.data(), out, h.size() * 2);
    f.rt.sync();
    return h;
}

static void check_case(Fixture& f, ze_module_handle_t mod_ref, const char* tag, int M, int N, int K, int bits2, float outlier, int apply) {
    const Acts a = make_acts(f, M, K, outlier);
    const Weights w = make_weights(f, N, K, bits2);
    const Ref ref = run_reference(f, mod_ref, a, w, apply);
    const Exl3DpScratch s = make_scratch(f, M, K);
    void* out = f.zeros(static_cast<size_t>(M) * N * 2);
    const std::vector<uint16_t> n16 = run_strips(f, s, Exl3DpPath::StripFp16, a, w, apply, N, 0, out);
    const Cmp c16 = compare(ref.f16, N, n16, N, M, 0, 0, N);
    CHECK(c16.cos >= 0.99999 && c16.rel_rms <= 1e-3, "%s b%d FP16 strips vs existing FP16: cos=%.8f rel_rms=%.3e", tag, bits2, c16.cos, c16.rel_rms);
    std::printf("  %-34s b%-2d M=%-4d N=%-5d K=%-5d  FP16 cos=%.8f rel_rms=%.2e", tag, bits2, M, N, K, c16.cos, c16.rel_rms);
    if (ref.has_i8) {
        void* out8 = f.zeros(static_cast<size_t>(M) * N * 2);
        const std::vector<uint16_t> n8 = run_strips(f, s, Exl3DpPath::StripInt8, a, w, apply, N, 0, out8);
        const Cmp c8 = compare(ref.i8, N, n8, N, M, 0, 0, N);
        const Cmp cx = compare(ref.f16, N, n8, N, M, 0, 0, N);
        CHECK(c8.cos >= 0.99999 && c8.rel_rms <= 1e-3, "%s b%d INT8 strips vs existing INT8: cos=%.8f rel_rms=%.3e", tag, bits2, c8.cos, c8.rel_rms);
        CHECK(cx.cos >= 0.9998, "%s b%d INT8 strips vs exact FP16: cos=%.8f", tag, bits2, cx.cos);
        std::printf("  | INT8 vs i8 cos=%.8f rel_rms=%.2e, vs f16 cos=%.6f", c8.cos, c8.rel_rms, cx.cos);
    }
    std::printf("\n");
}

// Two parts of one fused projection written into one output row through ldc / col_off.
static void check_fused(Fixture& f, ze_module_handle_t mod_ref) {
    const int M = 300, N1 = 256, N2 = 384, K = 512, bits2 = 8;
    const Acts a = make_acts(f, M, K, 1.0f);
    const Weights w1 = make_weights(f, N1, K, bits2), w2 = make_weights(f, N2, K, bits2);
    const Ref r1 = run_reference(f, mod_ref, a, w1, 1), r2 = run_reference(f, mod_ref, a, w2, 1);
    const Exl3DpScratch s = make_scratch(f, M, K);
    const int ldc = N1 + N2;
    for (Exl3DpPath path : {Exl3DpPath::StripFp16, Exl3DpPath::StripInt8}) {
        void* out = f.zeros(static_cast<size_t>(M) * ldc * 2);
        run_strips(f, s, path, a, w1, 1, ldc, 0, out);
        const std::vector<uint16_t> h = run_strips(f, s, path, a, w2, 1, ldc, N1, out);
        const auto& e1 = path == Exl3DpPath::StripFp16 ? r1.f16 : r1.i8;
        const auto& e2 = path == Exl3DpPath::StripFp16 ? r2.f16 : r2.i8;
        const Cmp c1 = compare(e1, N1, h, ldc, M, 0, 0, N1);
        const Cmp c2 = compare(e2, N2, h, ldc, M, 0, N1, N2);
        CHECK(c1.cos >= 0.99999 && c2.cos >= 0.99999, "fused parts %s: cos %.8f / %.8f", exl3_dp_path_name(path), c1.cos, c2.cos);
        std::printf("  fused 2 parts (ldc=%d, col_off=%d) %-10s cos=%.8f / %.8f\n", ldc, N1, exl3_dp_path_name(path), c1.cos, c2.cos);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    L0Runtime rt(dev);
    std::printf("device %s arch=%s\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
    Fixture f{rt, {}};
    ze_module_handle_t mod_ref = rt.load_module(kdir, "qwen4_exl3", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    f.k_in_f16 = rt.get_kernel(mod_ref, "exl3_input_had128_bf16");
    f.k_in_i8 = rt.get_kernel(mod_ref, "exl3_input_had128_actq_g128");
    // exl3_dp_load_kernels throws on any strip / GEMM kernel with spillMemSize != 0 (the load-time 0-spill gate).
    f.dp = exl3_dp_load_kernels(rt, kdir, /*want_i8=*/true, f.k_in_f16, f.k_in_i8);
    std::printf("loaded exl3_dense_prefill_l2: 15 strip kernels + 2 GEMMs, spillMemSize == 0 for all, cores=%d\n", f.dp.cores);

    std::printf("[1] every bitrate, partial row tile (M = 300), 3 strip columns, K = 1024\n");
    for (int b2 : kExl3AllBits2) check_case(f, mod_ref, "all bitrates", 300, 384, 1024, b2, 1.0f, 1);

    std::printf("[2] model shapes: 2048-row chunk and a multi-strip K = 17408 projection (b8)\n");
    check_case(f, mod_ref, "chunk 2048 x 2304 x 5120", 2048, 2304, 5120, 8, 1.0f, 1);
    check_case(f, mod_ref, "multi-strip 2048 x 5120 x 17408", 2048, 5120, 17408, 8, 1.0f, 1);
    check_case(f, mod_ref, "tail chunk 257 rows", 257, 1024, 2048, 8, 1.0f, 1);

    std::printf("[3] fused output row\n");
    check_fused(f, mod_ref);

    std::printf("[4] no output Hadamard (apply_h128 = 0)\n");
    for (int b2 : {4, 8, 12}) check_case(f, mod_ref, "apply_h128 = 0", 300, 256, 512, b2, 1.0f, 0);

    std::printf("[5] outlier activations (x50 on two input channels)\n");
    check_case(f, mod_ref, "outliers", 512, 512, 2048, 8, 50.0f, 1);

    std::printf("test_exl3_dense_prefill_gpu: %d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
