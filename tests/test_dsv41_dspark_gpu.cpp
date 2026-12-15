// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU parity check and real-shape microbenchmark of the DeepSeek-V4.1-Flash DSpark drafter sub-ops
// (DeepseekV41Model::dspark_propose), with the GDDR6 byte floor of every sub-op.
//
// Shapes: the DeepSeek-V4.1-Flash-1214 config (block B = 5, H = 5120, hc = 4, V = 129280, markov rank 256,
// sliding window 128, 64 heads x 512, 3 DSpark MTP layers).
//
//   P1 dsv41_dspark_block_init == the host-built draft block (h, pm, attention index list), bit for bit, for
//      pos_next in {0, 1, 3, 77, 127, 128, 129, 5000}.
//   P2 dsv41_markov_bias_topk64_s1 + dsv41_markov_topk64_s2 == the XE_DSV41_MARKOV_CPU reference (bias from
//      dsv41_bf16_linear_r4, base + bias and an exact top-64 on the host): top-64 values bit for bit, indices
//      equal. Markov rank 32 / 128 / 160 / 256 / 512, V = 129280 / 2049 / 1000, exact ties (duplicate markov_w2
//      rows), NaN / +-Inf base logits, an all -Inf row, large weights; both GRF builds.
//   P3 dsv41_bf16_linear_r4: row r of an M-row call == the same row alone (M = 2 / 5 / 7 / 8), N tails, fp32 and
//      bf16 output, and cos > 0.999999 against an fp64 host dot product at the real lm_head shape.
//   B1..B5 microbenchmarks (median of 7 blocks): runtime round trips, block setup, Markov step, BF16 and EXL3
//      lm_head, the mHC / norm / sparse-attention kernels of one DSpark MTP layer.
//
//   --digest: hashes of the outputs of the kernels this change edits in place or dispatches differently
//      (dsv41_hc_mix_sinkhorn, dsv41_hc_mix_sinkhorn_x4, dsv41_rmsnorm_bf16, dsv41_sparse_attn from both GRF builds,
//      the M < 8 BF16 linear) on fixed inputs, using only kernels present in the previous and the new pack.
//      Run once with each pack: equal lines prove the outputs are bit-identical.
//
// usage: test_dsv41_dspark_gpu <kernel_dir> [device_idx=0] [--digest]

#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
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
static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// DeepSeek-V4.1-Flash-1214 DSpark shapes.
constexpr int H = 5120, HC = 4, B = 5, V = 129280, MR = 256, WIN = 128, NH = 64, HD = 512, Q_LORA = 1280;
constexpr int N_MTP = 3, kTop = 64;
constexpr double kPeakGBs = 608.0;   // B70 / B65 GDDR6 peak

struct Dev {
    L0Runtime& rt;
    void* alloc(size_t bytes) { return rt.alloc_device(std::max<size_t>(bytes, 64), 256); }
    void* up(const void* src, size_t bytes) {
        void* p = alloc(bytes);
        if (bytes) { rt.h2d(p, src, bytes); rt.sync(); }
        return p;
    }
    void put(void* p, const void* src, size_t bytes) { rt.h2d(p, src, bytes); rt.sync(); }
    template <typename T> std::vector<T> down(const void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

using pclock = std::chrono::steady_clock;
// Median per-call microseconds over 7 blocks of `reps` calls; `fn` enqueues one call, the block ends with sync().
static double bench_us(L0Runtime& rt, int reps, const std::function<void()>& fn) {
    for (int i = 0; i < 3; ++i) fn();
    rt.sync();
    std::vector<double> t;
    for (int b = 0; b < 7; ++b) {
        const auto t0 = pclock::now();
        for (int i = 0; i < reps; ++i) fn();
        rt.sync();
        t.push_back(std::chrono::duration<double, std::micro>(pclock::now() - t0).count() / reps);
    }
    std::sort(t.begin(), t.end());
    return t[3];
}
static void row(const char* name, double us, double bytes) {
    if (bytes > 0) {
        const double floor_us = bytes / (kPeakGBs * 1e3);
        std::printf("  %-56s %9.2f us | floor %8.2f us | %5.1f%% of 608 GB/s\n", name, us, floor_us, 100.0 * floor_us / us);
    } else {
        std::printf("  %-56s %9.2f us\n", name, us);
    }
}

// The M < 8 BF16 linear of the pack: dsv41_bf16_linear_r4 (4 rows per sub-group), or the one-row-per-sub-group
// dsv41_bf16_linear of earlier packs.
struct Bf16Lin {
    ze_kernel_handle_t k = nullptr;
    bool r4 = false;
    void operator()(L0Runtime& rt, const void* x, const void* w, void* y, int M, int N, int Kd, int out_f32) const {
        if (r4) rt.launch(k, (uint32_t)((N + 15) / 16), (uint32_t)((M + 7) / 8), 1u, 64u, 1u, 1u, x, w, y, M, N, Kd, Kd, out_f32);
        else rt.launch(k, (uint32_t)N, (uint32_t)((M + 7) / 8), 1u, 16u, 1u, 1u, x, w, y, M, N, Kd, Kd, out_f32);
    }
};
static Bf16Lin find_lin(L0Runtime& rt, ze_module_handle_t m) {
    Bf16Lin l;
    l.k = rt.try_get_kernel(m, "dsv41_bf16_linear_r4");
    l.r4 = l.k != nullptr;
    if (!l.r4) l.k = rt.get_kernel(m, "dsv41_bf16_linear");
    return l;
}

static int digest_mode(L0Runtime& rt, const std::string& kdir) {
    ze_module_handle_t mds = rt.load_module(kdir, "deepseek_v41_ops");
    ze_module_handle_t mds128 = rt.load_module(kdir, "deepseek_v41_ops_decode128");
    Dev d{rt};
    std::mt19937 rng(77u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int hcH = HC * H, mix = (2 + HC) * HC, S = 16;
    std::vector<uint16_t> xh((size_t)S * hcH);
    for (auto& v : xh) v = f32_to_bf16(nd(rng));
    std::vector<float> fn((size_t)mix * hcH), sc = {0.5f, 0.7f, 0.9f}, bs((size_t)mix);
    for (auto& v : fn) v = nd(rng) * 0.01f;
    for (auto& v : bs) v = nd(rng) * 0.1f;
    std::vector<uint16_t> nw((size_t)hcH);
    for (auto& v : nw) v = f32_to_bf16(1.0f + 0.05f * nd(rng));
    void* d_x = d.up(xh.data(), xh.size() * 2);
    void* d_fn = d.up(fn.data(), fn.size() * 4);
    void* d_sc = d.up(sc.data(), 12);
    void* d_bs = d.up(bs.data(), bs.size() * 4);
    void* d_nw = d.up(nw.data(), nw.size() * 2);
    void* d_pre = d.alloc((size_t)S * 16), *d_post = d.alloc((size_t)S * 16), *d_comb = d.alloc((size_t)S * 64);
    void* d_y = d.alloc(xh.size() * 2);
    auto hc_digest = [&](int rows) {
        const auto a = d.down<float>(d_pre, (size_t)rows * 4), b = d.down<float>(d_post, (size_t)rows * 4);
        const auto c = d.down<float>(d_comb, (size_t)rows * 16);
        return (unsigned long long)fnv(c.data(), c.size() * 4, fnv(b.data(), b.size() * 4, fnv(a.data(), a.size() * 4)));
    };
    for (ze_module_handle_t m : {mds, mds128}) {
        const char* tag = m == mds ? "256" : "128";
        for (int rows : {1, 5, 16}) {
            for (int iters : {20, 1}) {
                rt.launch(rt.get_kernel(m, "dsv41_hc_mix_sinkhorn"), (uint32_t)rows, 1u, 1u, 256u, 1u, 1u, d_x, d_fn, d_sc,
                          d_bs, d_pre, d_post, d_comb, hcH, 1e-6f, 1e-6f, iters);
                std::printf("digest grf%s hc_mix_sinkhorn rows=%-2d iters=%-2d %016llx\n", tag, rows, iters, hc_digest(rows));
            }
        }
        for (int rows : {6, 16}) {
            rt.launch(rt.get_kernel(m, "dsv41_hc_mix_sinkhorn_x4"), (uint32_t)((rows + 3) / 4), 1u, 1u, 256u, 1u, 1u, d_x, d_fn,
                      d_sc, d_bs, d_pre, d_post, d_comb, hcH, 1e-6f, 1e-6f, 20, rows);
            std::printf("digest grf%s hc_mix_sinkhorn_x4 rows=%-2d %016llx\n", tag, rows, hc_digest(rows));
        }
        for (int N : {H, Q_LORA, HD, hcH, 1000}) {
            rt.launch(rt.get_kernel(m, "dsv41_rmsnorm_bf16"), (uint32_t)S, 1u, 1u, 128u, 1u, 1u, d_x, d_nw, d_y, N, N, N, 1e-20f);
            const auto y = d.down<uint16_t>(d_y, (size_t)S * N);
            std::printf("digest grf%s rmsnorm N=%-5d %016llx\n", tag, N, (unsigned long long)fnv(y.data(), y.size() * 2));
        }
    }
    {
        std::vector<uint16_t> qh((size_t)S * NH * HD), kvh((size_t)(WIN + 8) * HD);
        for (auto& v : qh) v = f32_to_bf16(nd(rng) * 0.3f);
        for (auto& v : kvh) v = f32_to_bf16(nd(rng) * 0.3f);
        std::vector<float> sink((size_t)NH);
        for (auto& v : sink) v = nd(rng);
        void* d_q = d.up(qh.data(), qh.size() * 2);
        void* d_kv = d.up(kvh.data(), kvh.size() * 2);
        void* d_sink = d.up(sink.data(), sink.size() * 4);
        void* d_o = d.alloc(qh.size() * 2);
        for (int n_win : {0, 3, 77, 128}) {
            const int nwc = n_win + B;
            std::vector<int32_t> iw((size_t)B * nwc);
            for (int t = 0; t < B; ++t) {
                int col = 0;
                for (int j = 0; j < n_win; ++j) iw[(size_t)t * nwc + col++] = j;
                for (int j = 0; j < B; ++j) iw[(size_t)t * nwc + col++] = WIN + j;
            }
            void* d_iw = d.up(iw.data(), iw.size() * 4);
            for (ze_module_handle_t m : {mds, mds128}) {
                const uint32_t hpw = m == mds ? 32u : 16u;
                rt.launch(rt.get_kernel(m, "dsv41_sparse_attn"), (uint32_t)((NH + hpw - 1) / hpw), (uint32_t)B, 1u, 256u, 1u, 1u,
                          d_q, d_kv, d_kv, d_sink, d_iw, d_iw, d_o, NH, WIN + B, nwc, 0, 1.0f / std::sqrt((float)HD));
                const auto o = d.down<uint16_t>(d_o, (size_t)B * NH * HD);
                std::printf("digest sparse_attn n_win=%-3d (both builds) %016llx\n", n_win, (unsigned long long)fnv(o.data(), o.size() * 2));
            }
            rt.free_device(d_iw, std::max<size_t>(iw.size() * 4, 64));
        }
    }
    {
        const Bf16Lin lin = find_lin(rt, mds);
        for (int N : {4096, 1001}) {
            std::vector<uint16_t> w((size_t)N * H);
            for (auto& v : w) v = f32_to_bf16(nd(rng) * 0.02f);
            void* d_w = d.up(w.data(), w.size() * 2);
            void* d_o = d.alloc((size_t)8 * N * 4);
            for (int M : {1, 5, 7}) {
                for (int out_f32 : {1, 0}) {
                    lin(rt, d_x, d_w, d_o, M, N, H, out_f32);
                    const auto o = d.down<uint8_t>(d_o, (size_t)M * N * (out_f32 ? 4 : 2));
                    std::printf("digest bf16_linear(M<8) N=%-4d M=%d f32=%d %016llx\n", N, M, out_f32,
                                (unsigned long long)fnv(o.data(), o.size()));
                }
            }
            rt.free_device(d_w, w.size() * 2);
            rt.free_device(d_o, (size_t)8 * N * 4);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0] [--digest]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    try {
        L0Runtime rt(dev);
        std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
        if (argc > 3 && std::string(argv[3]) == "--digest") return digest_mode(rt, kdir);
        ze_module_handle_t mds = rt.load_module(kdir, "deepseek_v41_ops");
        ze_module_handle_t mds128 = rt.load_module(kdir, "deepseek_v41_ops_decode128");
        ze_module_handle_t mex128 = rt.load_module(kdir, "qwen4_exl3_decode128");
        auto kk = [&](const char* n) { return rt.get_kernel(mds, n); };
        ze_kernel_handle_t k_lin4 = kk("dsv41_bf16_linear_r4");
        ze_kernel_handle_t k_s2 = kk("dsv41_markov_topk64_s2");
        ze_kernel_handle_t k_fused = kk("dsv41_markov_bias_topk64_s1");
        ze_kernel_handle_t k_fused128 = rt.get_kernel(mds128, "dsv41_markov_bias_topk64_s1");
        ze_kernel_handle_t k_s2_128 = rt.get_kernel(mds128, "dsv41_markov_topk64_s2");
        ze_kernel_handle_t k_init = kk("dsv41_dspark_block_init");
        ze_kernel_handle_t k_mix = kk("dsv41_hc_mix_sinkhorn");
        ze_kernel_handle_t k_pre = kk("dsv41_hc_pre");
        ze_kernel_handle_t k_post = kk("dsv41_hc_post");
        ze_kernel_handle_t k_rms = kk("dsv41_rmsnorm_bf16");
        ze_kernel_handle_t k_attn = kk("dsv41_sparse_attn");
        ze_kernel_handle_t k_attn128 = rt.get_kernel(mds128, "dsv41_sparse_attn");
        ze_kernel_handle_t k_in_f16 = rt.get_kernel(mex128, "exl3_input_had128_bf16");
        ze_kernel_handle_t k_lmh12 = rt.get_kernel(mex128, "exl3_mul1_lmhead_dec_b12");
        Dev d{rt};
        std::mt19937 rng(20261215u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto lin4 = [&](const void* x, const void* w, void* y, int M, int N, int Kd, int out_f32) {
            rt.launch(k_lin4, (uint32_t)((N + 15) / 16), (uint32_t)((M + 7) / 8), 1u, 64u, 1u, 1u, x, w, y, M, N, Kd, Kd, out_f32);
        };

        // ------------------------------------------------------------------------------------------------------
        // P1: draft block setup
        // ------------------------------------------------------------------------------------------------------
        std::printf("[P1] dsv41_dspark_block_init vs host-built block (B=%d, H=%d, hc=%d, win=%d)\n", B, H, HC, WIN);
        std::vector<uint16_t> tok_h(H), noise_h(H);
        for (auto& v : tok_h) v = f32_to_bf16(nd(rng));
        for (auto& v : noise_h) v = f32_to_bf16(nd(rng));
        void* d_tok = d.up(tok_h.data(), (size_t)H * 2);
        void* d_noise = d.up(noise_h.data(), (size_t)H * 2);
        void* d_h = d.alloc((size_t)B * HC * H * 2);
        void* d_pm = d.alloc((size_t)B * HC * 4);
        void* d_iw = d.alloc((size_t)B * (WIN + B) * 4);
        // The host construction dspark_propose used before the block moved to the device.
        auto host_block = [&](int pos_next, std::vector<uint16_t>& hh, std::vector<float>& pm0, std::vector<int32_t>& iw) {
            hh.assign((size_t)B * HC * H, 0);
            for (int t = 0; t < B; ++t) {
                const uint16_t* src_row = (t == 0) ? tok_h.data() : noise_h.data();
                for (int r = 0; r < HC; ++r) std::memcpy(hh.data() + ((size_t)t * HC + r) * H, src_row, (size_t)H * 2);
            }
            pm0.assign((size_t)B * HC, 0.0f);
            for (int t = 0; t < B; ++t) pm0[(size_t)t * HC] = 1.0f;
            const int n_win = std::min(WIN, pos_next), nw = n_win + B;
            iw.assign((size_t)B * nw, 0);
            for (int t = 0; t < B; ++t) {
                int col = 0;
                for (int j = 0; j < n_win; ++j) iw[(size_t)t * nw + col++] = j;
                for (int j = 0; j < B; ++j) iw[(size_t)t * nw + col++] = WIN + j;
            }
        };
        auto launch_init = [&](int pos_next) {
            const int n_win = std::min(WIN, pos_next), nw = n_win + B;
            rt.launch(k_init, (uint32_t)((std::max(H, nw) + 255) / 256), (uint32_t)B, 1u, 256u, 1u, 1u,
                      d_tok, d_noise, d_h, d_pm, d_iw, H, n_win, WIN, nw);
        };
        for (int pos_next : {0, 1, 3, 77, 127, 128, 129, 5000}) {
            std::vector<uint16_t> hh;
            std::vector<float> pm0;
            std::vector<int32_t> iw;
            host_block(pos_next, hh, pm0, iw);
            launch_init(pos_next);
            const auto gh = d.down<uint16_t>(d_h, hh.size());
            const auto gp = d.down<float>(d_pm, pm0.size());
            const auto gi = d.down<int32_t>(d_iw, iw.size());
            const bool ok_h = std::memcmp(gh.data(), hh.data(), hh.size() * 2) == 0;
            const bool ok_p = std::memcmp(gp.data(), pm0.data(), pm0.size() * 4) == 0;
            const bool ok_i = gi == iw;
            CHECK(ok_h && ok_p && ok_i, "pos_next=%d h=%d pm=%d iw=%d", pos_next, (int)ok_h, (int)ok_p, (int)ok_i);
            std::printf("  pos_next=%-5d nw=%-3zu h/pm/iw bit-identical: %s\n", pos_next, iw.size() / B,
                        (ok_h && ok_p && ok_i) ? "yes" : "NO");
        }

        // ------------------------------------------------------------------------------------------------------
        // P2: Markov bias + top-64
        // ------------------------------------------------------------------------------------------------------
        std::printf("[P2] dsv41_markov_bias_topk64_s1 + dsv41_markov_topk64_s2 vs XE_DSV41_MARKOV_CPU reference\n");
        constexpr int kMaxMr = 512;
        std::vector<uint16_t> w2_h((size_t)V * kMaxMr);
        void* d_w2 = d.alloc(w2_h.size() * 2);
        void* d_emb = d.alloc((size_t)kMaxMr * 2);
        void* d_base = d.alloc((size_t)B * V * 4);
        void* d_bias = d.alloc((size_t)V * 4);
        const int max_chunks = (V + 2047) / 2048;
        void* d_pv = d.alloc((size_t)max_chunks * kTop * 4);
        void* d_pi = d.alloc((size_t)max_chunks * kTop * 4);
        void* d_ov = d.alloc((size_t)kTop * 4);
        void* d_oi = d.alloc((size_t)kTop * 4);
        auto gpu_markov = [&](const void* base_row, int Vc, int mr, bool grf128) {
            const int n_chunks = (Vc + 2047) / 2048;
            rt.launch(grf128 ? k_fused128 : k_fused, (uint32_t)n_chunks, 1u, 1u, 256u, 1u, 1u,
                      base_row, d_emb, d_w2, d_pv, d_pi, Vc, mr);
            rt.launch(grf128 ? k_s2_128 : k_s2, 1u, 1u, 1u, 512u, 1u, 1u, d_pv, d_pi, d_ov, d_oi, n_chunks, kTop);
        };
        struct MkCase { int Vc, mr; uint32_t seed; const char* kind; };
        const std::vector<MkCase> mk_cases = {
            {V, 256, 1, "normal"},  {V, 256, 2, "normal"},  {V, 256, 3, "normal"}, {V, 128, 4, "normal"},
            {V, 160, 5, "normal"},  {V, 512, 6, "normal"},  {2049, 256, 7, "normal"}, {1000, 256, 8, "normal"},
            {V, 256, 9, "ties"},    {V, 256, 10, "nonfinite"}, {V, 256, 11, "allneginf"}, {V, 256, 12, "large"},
            {1000, 32, 13, "ties"},
        };
        for (const auto& cs : mk_cases) {
            std::mt19937 r2(cs.seed);
            const std::string kind = cs.kind;
            const float wscale = (kind == "large") ? 64.0f : 0.05f;
            for (size_t i = 0; i < (size_t)cs.Vc * cs.mr; ++i) w2_h[i] = f32_to_bf16(nd(r2) * wscale);
            std::vector<uint16_t> emb((size_t)cs.mr);
            for (auto& v : emb) v = f32_to_bf16(nd(r2));
            std::vector<float> base((size_t)B * cs.Vc);
            for (auto& v : base) v = nd(r2) * 3.0f;
            if (kind == "ties") {
                // These rows copy row 3 and share its base logit: exact value ties, ordered by index.
                for (int v : {7, 19, 64, 65, 400, 999, 7000, 100000}) {
                    if (v >= cs.Vc) continue;
                    std::memcpy(&w2_h[(size_t)v * cs.mr], &w2_h[(size_t)3 * cs.mr], (size_t)cs.mr * 2);
                    for (int t = 0; t < B; ++t) base[(size_t)t * cs.Vc + v] = base[(size_t)t * cs.Vc + 3] = 40.0f;
                }
            } else if (kind == "nonfinite") {
                for (int i = 0; i < 4000; ++i) {
                    const size_t p = (size_t)(r2() % (uint32_t)(B * cs.Vc));
                    const int c = i % 3;
                    base[p] = c == 0 ? std::numeric_limits<float>::quiet_NaN()
                            : c == 1 ? std::numeric_limits<float>::infinity() : -std::numeric_limits<float>::infinity();
                }
            } else if (kind == "allneginf") {
                for (auto& v : base) v = -std::numeric_limits<float>::infinity();
            }
            d.put(d_w2, w2_h.data(), (size_t)cs.Vc * cs.mr * 2);
            d.put(d_emb, emb.data(), (size_t)cs.mr * 2);
            d.put(d_base, base.data(), base.size() * 4);
            lin4(d_emb, d_w2, d_bias, 1, cs.Vc, cs.mr, 1);
            const auto bias = d.down<float>(d_bias, (size_t)cs.Vc);
            int bad = 0, bad128 = 0;
            bool tie_order = true;
            for (int t = 0; t < B; ++t) {
                // Reference: base + bias in fp32, non-finite -> excluded, sorted by value desc then index asc.
                std::vector<std::pair<float, int>> all;
                for (int v = 0; v < cs.Vc; ++v) {
                    const float x = base[(size_t)t * cs.Vc + v] + bias[(size_t)v];
                    if (std::isfinite(x)) all.emplace_back(x, v);
                }
                const size_t nk = std::min<size_t>(kTop, all.size());
                std::partial_sort(all.begin(), all.begin() + (long)nk, all.end(), [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                const void* base_row = (const uint8_t*)d_base + (size_t)t * cs.Vc * 4;
                for (bool g128 : {false, true}) {
                    gpu_markov(base_row, cs.Vc, cs.mr, g128);
                    const auto gv = d.down<float>(d_ov, kTop);
                    const auto gi = d.down<int32_t>(d_oi, kTop);
                    int mism = 0;
                    for (size_t j = 0; j < (size_t)kTop; ++j) {
                        if (j < nk) mism += fbits(gv[j]) != fbits(all[j].first) || gi[j] != all[j].second;
                        else mism += !(std::isinf(gv[j]) && gv[j] < 0) || gi[j] != 0;   // empty slots: -inf, id 0
                    }
                    (g128 ? bad128 : bad) += mism;
                    if (!g128)
                        for (int j = 1; j < kTop; ++j)
                            if (gv[(size_t)j] == gv[(size_t)j - 1] && gi[(size_t)j] < gi[(size_t)j - 1]) tie_order = false;
                }
            }
            CHECK(bad == 0 && bad128 == 0 && tie_order, "V=%d mr=%d %s: %d / %d (128-GRF) top-64 mismatches, tie order %d",
                  cs.Vc, cs.mr, cs.kind, bad, bad128, (int)tie_order);
            std::printf("  V=%-6d mr=%-3d %-9s seed=%-2u top-64 mismatches vs reference: %d/%d, 128-GRF %d/%d\n",
                        cs.Vc, cs.mr, cs.kind, cs.seed, bad, B * kTop, bad128, B * kTop);
        }

        // ------------------------------------------------------------------------------------------------------
        // P3: dsv41_bf16_linear_r4 (M < 8 path: BF16 lm_head, XE_DSV41_MARKOV_CPU bias, BF16 projections)
        // ------------------------------------------------------------------------------------------------------
        std::printf("[P3] dsv41_bf16_linear_r4: row invariance, N tails, fp64 reference at N=%d, K=%d\n", V, H);
        const size_t head_elems = (size_t)V * H;
        std::vector<uint16_t> head_h(head_elems);
        for (size_t i = 0; i < head_elems; ++i) head_h[i] = f32_to_bf16(nd(rng) * 0.02f);
        void* d_head = d.up(head_h.data(), head_elems * 2);
        std::vector<uint16_t> xh((size_t)8 * H);
        for (auto& v : xh) v = f32_to_bf16(nd(rng));
        void* d_x = d.up(xh.data(), xh.size() * 2);
        void* d_lg = d.alloc((size_t)8 * V * 4);
        void* d_lg2 = d.alloc((size_t)8 * V * 4);
        for (int N : {V, 1001, 4}) {
            for (int out_f32 : {1, 0}) {
                const size_t es = out_f32 ? 4 : 2;
                lin4(d_x, d_head, d_lg, 8, N, H, out_f32);
                const auto all8 = d.down<uint8_t>(d_lg, (size_t)8 * N * es);
                for (int M : {2, 5, 7}) {
                    lin4(d_x, d_head, d_lg2, M, N, H, out_f32);
                    const auto got = d.down<uint8_t>(d_lg2, (size_t)M * N * es);
                    CHECK(std::memcmp(got.data(), all8.data(), got.size()) == 0, "r4 N=%d M=%d f32=%d != rows of M=8", N, M, out_f32);
                }
                for (int r : {0, 4, 7}) {
                    lin4((const uint8_t*)d_x + (size_t)r * H * 2, d_head, d_lg2, 1, N, H, out_f32);
                    const auto got = d.down<uint8_t>(d_lg2, (size_t)N * es);
                    CHECK(std::memcmp(got.data(), all8.data() + (size_t)r * N * es, got.size()) == 0,
                          "r4 N=%d row %d alone f32=%d != row of M=8", N, r, out_f32);
                }
            }
        }
        {
            lin4(d_x, d_head, d_lg, 5, V, H, 1);
            const auto got = d.down<float>(d_lg, (size_t)5 * V);
            double dot = 0, ng = 0, nr = 0;
            for (int m = 0; m < 5; ++m) {
                for (int n = 0; n < V; n += 97) {
                    double ref = 0;
                    for (int k = 0; k < H; ++k)
                        ref += (double)bf16_to_f32(xh[(size_t)m * H + k]) * (double)bf16_to_f32(head_h[(size_t)n * H + k]);
                    const double g = got[(size_t)m * V + n];
                    dot += g * ref; ng += g * g; nr += ref * ref;
                }
            }
            const double c = dot / (std::sqrt(ng * nr) + 1e-300);
            CHECK(c > 0.999999, "r4 cos=%.9f", c);
            std::printf("  M=1..8 rows equal alone and in a batch (N = %d / 1001 / 4, fp32 and bf16); cos vs fp64 = %.9f\n", V, c);
        }

        // ------------------------------------------------------------------------------------------------------
        // B1: runtime round trips (each one is paid once per Markov draft step or per draft block)
        // ------------------------------------------------------------------------------------------------------
        std::printf("[B1] runtime round trips\n");
        std::vector<uint8_t> h512(512);
        void* pinned = rt.alloc_host(4096, 64);
        void* d_small = d.alloc(4096);
        row("sync() on an idle queue", bench_us(rt, 50, [&] { rt.sync(); }), 0);
        row("h2d 512 B (pageable std::vector) + sync", bench_us(rt, 50, [&] { rt.h2d(d_small, h512.data(), 512); rt.sync(); }), 0);
        row("h2d 512 B (USM host) + sync", bench_us(rt, 50, [&] { rt.h2d(d_small, pinned, 512); rt.sync(); }), 0);
        row("d2h 2 x 256 B + sync", bench_us(rt, 50, [&] {
                rt.d2h(h512.data(), d_ov, 256); rt.d2h(h512.data() + 256, d_oi, 256); rt.sync(); }), 0);

        // ------------------------------------------------------------------------------------------------------
        // B2: draft block setup (dspark_propose step 2)
        // ------------------------------------------------------------------------------------------------------
        std::printf("[B2] draft block setup, pos_next = 5000 (nw = %d)\n", WIN + B);
        const double init_bytes = (double)H * 2 * 2 + (double)B * HC * H * 2 + B * HC * 4 + B * (WIN + B) * 4;
        row("before: host build + 3 h2d + sync", bench_us(rt, 20, [&] {
                std::vector<uint16_t> hh;
                std::vector<float> pm0;
                std::vector<int32_t> iw;
                host_block(5000, hh, pm0, iw);
                rt.h2d(d_h, hh.data(), hh.size() * 2);
                rt.h2d(d_pm, pm0.data(), pm0.size() * 4);
                rt.h2d(d_iw, iw.data(), iw.size() * 4);
                rt.sync(); }), init_bytes);
        row("after: dsv41_dspark_block_init (queued, no sync)", bench_us(rt, 200, [&] { launch_init(5000); }), init_bytes);
        row("after: dsv41_dspark_block_init + sync", bench_us(rt, 50, [&] { launch_init(5000); rt.sync(); }), init_bytes);

        // ------------------------------------------------------------------------------------------------------
        // B3: one Markov draft step (dspark_propose step 5, run up to K = 5 times per draft)
        // ------------------------------------------------------------------------------------------------------
        std::printf("[B3] Markov step, V=%d, markov rank %d (markov_w2 %.1f MiB)\n", V, MR, (double)V * MR * 2 / 1048576.0);
        for (size_t i = 0; i < (size_t)V * MR; ++i) w2_h[i] = f32_to_bf16(nd(rng) * 0.05f);
        d.put(d_w2, w2_h.data(), (size_t)V * MR * 2);
        const int n_chunks = max_chunks;
        const double w2_bytes = (double)V * MR * 2;
        row("dsv41_bf16_linear_r4 bias (XE_DSV41_MARKOV_CPU path)", bench_us(rt, 20, [&] { lin4(d_emb, d_w2, d_bias, 1, V, MR, 1); }),
            w2_bytes + V * 4.0);
        row("dsv41_markov_bias_topk64_s1", bench_us(rt, 20, [&] {
                rt.launch(k_fused, (uint32_t)n_chunks, 1u, 1u, 256u, 1u, 1u, d_base, d_emb, d_w2, d_pv, d_pi, V, MR); }),
            w2_bytes + V * 4.0);
        row("dsv41_markov_topk64_s2", bench_us(rt, 20, [&] {
                rt.launch(k_s2, 1u, 1u, 1u, 512u, 1u, 1u, d_pv, d_pi, d_ov, d_oi, n_chunks, kTop); }), 0);
        row("s1 + s2 (device chain)", bench_us(rt, 20, [&] { gpu_markov(d_base, V, MR, false); }), w2_bytes + V * 4.0);
        std::vector<uint16_t> emb_step((size_t)MR);
        float vals[kTop];
        int idxs[kTop];
        row("step: h2d emb + s1 + s2 + d2h + sync", bench_us(rt, 20, [&] {
                std::memcpy(pinned, emb_step.data(), (size_t)MR * 2);
                rt.h2d(d_emb, pinned, (size_t)MR * 2);
                gpu_markov(d_base, V, MR, false);
                rt.d2h(vals, d_ov, sizeof(vals));
                rt.d2h(idxs, d_oi, sizeof(idxs));
                rt.sync(); }), w2_bytes + V * 4.0);

        // ------------------------------------------------------------------------------------------------------
        // B4: lm_head over the B = 5 draft rows
        // ------------------------------------------------------------------------------------------------------
        std::printf("[B4] lm_head, N=%d, K=%d\n", V, H);
        const double head_bytes = (double)V * H * 2;
        row("BF16 head M=5: dsv41_bf16_linear_r4", bench_us(rt, 5, [&] { lin4(d_x, d_head, d_lg, B, V, H, 1); }), head_bytes);
        row("BF16 head M=1: dsv41_bf16_linear_r4", bench_us(rt, 5, [&] { lin4(d_x, d_head, d_lg, 1, V, H, 1); }), head_bytes);
        rt.free_device(d_head, head_elems * 2);
        {
            // EXL3 6.0 bpw head (head_bits 6 -> bits2 12): data-independent decode cost, random trellis.
            const size_t w_bytes = (size_t)V * H * 12 / 16;
            void* d_wp = d.alloc(w_bytes + 4096);
            std::vector<uint8_t> junk(w_bytes / 64);
            for (auto& v : junk) v = (uint8_t)rng();
            for (size_t off = 0; off < w_bytes; off += junk.size())
                rt.h2d((uint8_t*)d_wp + off, junk.data(), std::min(junk.size(), w_bytes - off));
            rt.sync();
            std::vector<uint16_t> svh((size_t)V, 0x3C00);   // fp16 1.0
            void* d_svh = d.up(svh.data(), svh.size() * 2);
            std::vector<uint16_t> suh((size_t)H, 0x3C00);
            void* d_suh = d.up(suh.data(), suh.size() * 2);
            void* d_a16 = d.alloc((size_t)B * H * 2);
            row("EXL3 head: exl3_input_had128_bf16", bench_us(rt, 50, [&] {
                    rt.launch(k_in_f16, (uint32_t)(H / 128), (uint32_t)B, 1u, 16u, 1u, 1u, d_x, d_suh, d_a16, B, H); }),
                (double)B * H * 4);
            row("EXL3 head: exl3_mul1_lmhead_dec_b12 (6.0 bpw), M=5", bench_us(rt, 5, [&] {
                    rt.launch(k_lmh12, (uint32_t)((V + 127) / 128), 1u, 1u, 512u, 1u, 1u, d_a16, d_wp, d_svh, d_lg, B, V, H, 1); }),
                (double)w_bytes + V * 2.0 + (double)B * V * 4);
            rt.free_device(d_wp, w_bytes + 4096);
        }

        // ------------------------------------------------------------------------------------------------------
        // B5: per-layer mHC / norm / sparse attention kernels at B = 5 (each runs 2x per layer, 3 layers per draft)
        // ------------------------------------------------------------------------------------------------------
        std::printf("[B5] DSpark MTP layer kernels, B=%d (per call)\n", B);
        {
            const int hcH = HC * H, mix = (2 + HC) * HC;
            std::vector<float> fn((size_t)mix * hcH);
            for (auto& v : fn) v = nd(rng) * 0.01f;
            void* d_fn = d.up(fn.data(), fn.size() * 4);
            std::vector<float> sc = {0.5f, 0.5f, 0.5f}, bs((size_t)mix, 0.1f);
            void* d_sc = d.up(sc.data(), 12);
            void* d_bs = d.up(bs.data(), bs.size() * 4);
            void* d_pre = d.alloc((size_t)B * 16), *d_post = d.alloc((size_t)B * 16), *d_comb = d.alloc((size_t)B * 64);
            std::vector<uint16_t> hh((size_t)B * hcH);
            for (auto& v : hh) v = f32_to_bf16(nd(rng));
            d.put(d_h, hh.data(), hh.size() * 2);
            void* d_h2 = d.alloc(hh.size() * 2);
            void* d_xa = d.alloc((size_t)B * H * 2), *d_xn = d.alloc((size_t)B * H * 2);
            std::vector<uint16_t> nw_h((size_t)H, f32_to_bf16(1.0f));
            void* d_nw = d.up(nw_h.data(), nw_h.size() * 2);
            for (int rows : {B, 1}) {
                char nm[96];
                std::snprintf(nm, sizeof(nm), "dsv41_hc_mix_sinkhorn, S = %d%s", rows, rows == 1 ? " (backbone decode)" : "");
                row(nm, bench_us(rt, 50, [&] {
                        rt.launch(k_mix, (uint32_t)rows, 1u, 1u, 256u, 1u, 1u, d_h, d_fn, d_sc, d_bs, d_pre, d_post, d_comb, hcH,
                                  1e-6f, 1e-6f, 20); }), (double)mix * hcH * 4 + (double)rows * hcH * 2);
            }
            row("dsv41_hc_pre", bench_us(rt, 50, [&] {
                    rt.launch(k_pre, (uint32_t)(H / 16), (uint32_t)B, 1u, 16u, 1u, 1u, d_h, d_pre, d_xa, H); }),
                (double)B * hcH * 2 + (double)B * H * 2);
            row("dsv41_rmsnorm_bf16 (H)", bench_us(rt, 50, [&] {
                    rt.launch(k_rms, (uint32_t)B, 1u, 1u, 128u, 1u, 1u, d_xa, d_nw, d_xn, H, H, H, 1e-20f); }),
                (double)B * H * 4 + H * 2.0);
            row("dsv41_rmsnorm_bf16 (q_lora 1280)", bench_us(rt, 50, [&] {
                    rt.launch(k_rms, (uint32_t)B, 1u, 1u, 128u, 1u, 1u, d_xa, d_nw, d_xn, Q_LORA, Q_LORA, Q_LORA, 1e-20f); }),
                (double)B * Q_LORA * 4);
            row("dsv41_hc_post", bench_us(rt, 50, [&] {
                    rt.launch(k_post, (uint32_t)(H / 16), (uint32_t)B, 1u, 16u, 1u, 1u, d_xn, d_h, d_post, d_comb, d_h2, H); }),
                (double)B * H * 2 + 2.0 * B * hcH * 2);
            // DSparkAttention core: q [B, 64, 512] over [win_kv (128) ; kv block (5)], nw = 133.
            std::vector<uint16_t> qh((size_t)B * NH * HD), kvh((size_t)(WIN + B) * HD);
            for (auto& v : qh) v = f32_to_bf16(nd(rng) * 0.1f);
            for (auto& v : kvh) v = f32_to_bf16(nd(rng) * 0.1f);
            void* d_q = d.up(qh.data(), qh.size() * 2);
            void* d_kv = d.up(kvh.data(), kvh.size() * 2);
            void* d_kvcat = d.alloc(kvh.size() * 2);
            void* d_o = d.alloc(qh.size() * 2);
            std::vector<float> sink((size_t)NH, 0.0f);
            void* d_sink = d.up(sink.data(), sink.size() * 4);
            launch_init(5000);
            const float scale = 1.0f / std::sqrt((float)HD);
            const double attn_bytes = 2.0 * qh.size() * 2 + (double)kvh.size() * 2;
            row("dsv41_sparse_attn 256-GRF (32 heads / group)", bench_us(rt, 50, [&] {
                    rt.launch(k_attn, (uint32_t)((NH + 31) / 32), (uint32_t)B, 1u, 256u, 1u, 1u, d_q, d_kv, d_kv, d_sink,
                              d_iw, d_iw, d_o, NH, WIN + B, WIN + B, 0, scale); }), attn_bytes);
            row("dsv41_sparse_attn 128-GRF (16 heads / group)", bench_us(rt, 50, [&] {
                    rt.launch(k_attn128, (uint32_t)((NH + 15) / 16), (uint32_t)B, 1u, 256u, 1u, 1u, d_q, d_kv, d_kv, d_sink,
                              d_iw, d_iw, d_o, NH, WIN + B, WIN + B, 0, scale); }), attn_bytes);
            row("kv_cat: d2d win_kv (128 KiB) + d2d block (5 KiB)", bench_us(rt, 50, [&] {
                    rt.d2d(d_kvcat, d_kv, (size_t)WIN * HD * 2);
                    rt.d2d((uint8_t*)d_kvcat + (size_t)WIN * HD * 2, d_kv, (size_t)B * HD * 2); }),
                2.0 * kvh.size() * 2);
        }
        rt.free_device(d_w2, w2_h.size() * 2);
        rt.free_host(pinned);
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 1;
    }
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
