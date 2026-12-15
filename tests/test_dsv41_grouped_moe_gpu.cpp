// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Real-shape GPU check and microbenchmark of the DeepSeek-V4.1 grouped routed-MoE path (S <= 16) against the
// per-expert path it replaces. Random EXL3 mul1 experts sit in an expert slab exactly as in the VRAM expert pool
// (9 parts per slot at 256-byte aligned offsets), H = 5120, I = 2304, bits2 = 4 (2.0 bpw) and 5 (2.5 bpw).
//
// The two launch sequences mirror DeepseekV41Model::moe() for an all-resident layer:
//   per-expert: memset + per expert ascending [gather] + (exl3_input_had128_bf16 + exl3_mul1_dense_dec_b*) x 3
//               + dsv41_swiglu + dsv41_moe_accum_bf16, then dsv41_moe_finish_bf16
//   grouped:    exl3_moe_input_had128_slab_bf16 (w1+w3) + exl3_mul1_moe_dec_slab_b* (w1+w3) + dsv41_swiglu
//               + exl3_moe_input_had128_slab_bf16 (w2) + exl3_mul1_moe_dec_slab_b* (w2) + dsv41_moe_combine
//   fused:      the grouped path with dsv41_swiglu + the w2 exl3_moe_input_had128_slab_bf16 replaced by one
//               dsv41_moe_swiglu_rot_slab (5 launches per layer)
// Checks (per bitrate and routing case): combined output bit-identical between the paths (per-expert, grouped, fused),
// and every row of S > 1 bit-identical to that token routed alone (M-invariance). Reports the per-layer GPU time of both paths (host sync
// before and after, AB/BA interleaved, median of 30 reps) and the launches per layer. With XE_SERVE_TS_PROFILE=1 it also
// prints the GPU timestamp time (median of 40 reps over rotating expert sets, so L2 never holds the weights) and the
// achieved GB/s of every kernel of the grouped chain against the 608 GB/s GDDR6 peak.
//
// usage: test_dsv41_grouped_moe_gpu <kernel_dir> [device_idx=0]

#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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
static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

constexpr int H = 5120, I = 2304, E = 32, kMaxS = 16, kMaxTop = 6;
constexpr float kSwigluLimit = 10.0f;

// One routing case: S tokens, top_k experts each, `distinct` experts in total (token t takes pool[(t * k + j) % distinct]).
struct Case { int S, k, distinct; };

// Pairs sorted by expert ascending, tokens ascending within an expert (DeepseekV41Model::moe() grouping).
struct Routing {
    int S = 0, k = 0, P = 0;
    std::vector<int> experts, first;          // distinct experts ascending, first pair of each (+ P)
    std::vector<int32_t> tok, ord, pslot, grp; // per pair token, per token pair order, per pair slot, 3 ints per expert
    std::vector<float> pw;                     // per pair routing weight
};

static Routing make_routing(const std::vector<std::vector<int>>& ids, const std::vector<std::vector<float>>& w) {
    Routing r;
    r.S = (int)ids.size();
    r.k = (int)ids[0].size();
    r.P = r.S * r.k;
    std::vector<int> cnt(E, 0);
    for (const auto& t : ids) for (int e : t) ++cnt[(size_t)e];
    r.ord.assign((size_t)r.P, 0);
    std::vector<int> ord_pos((size_t)r.S, 0);
    for (int e = 0; e < E; ++e) {
        if (cnt[(size_t)e] == 0) continue;
        r.experts.push_back(e);
        r.first.push_back((int)r.tok.size());
        r.grp.insert(r.grp.end(), {e, (int)r.tok.size(), cnt[(size_t)e]});
        for (int t = 0; t < r.S; ++t)
            for (int j = 0; j < r.k; ++j)
                if (ids[(size_t)t][(size_t)j] == e) {
                    r.ord[(size_t)t * r.k + (size_t)ord_pos[(size_t)t]++] = (int)r.tok.size();
                    r.tok.push_back(t);
                    r.pw.push_back(w[(size_t)t][(size_t)j]);
                    r.pslot.push_back(e);   // all resident: slot = expert id
                }
    }
    r.first.push_back(r.P);
    return r;
}

struct Bench {
    L0Runtime& rt;
    ze_kernel_handle_t k_rot = nullptr, k_dec = nullptr, k_rot_slab = nullptr, k_dec_slab = nullptr;
    ze_kernel_handle_t k_swrot = nullptr, k_swiglu = nullptr, k_accum = nullptr, k_finish = nullptr, k_combine = nullptr, k_gather = nullptr;
    std::array<uint64_t, 9> off{};
    uint64_t sb = 0;
    void* slab = nullptr;
    void *x = nullptr, *ys = nullptr;
    // scratch
    void *a_f16 = nullptr, *xg = nullptr, *gp = nullptr, *up = nullptr, *hp = nullptr, *yp = nullptr, *acc = nullptr;
    void *a_g = nullptr, *a_u = nullptr, *a_d = nullptr;
    void *d_tok = nullptr, *d_pw = nullptr, *d_ord = nullptr, *d_pslot = nullptr, *d_grp = nullptr;
    int32_t *h_tok = nullptr, *h_ord = nullptr, *h_pslot = nullptr, *h_grp = nullptr;
    float* h_pw = nullptr;
    int launches = 0;

    void launch_count() { ++launches; }

    void stage(const Routing& r) {
        std::memcpy(h_tok, r.tok.data(), (size_t)r.P * 4);
        std::memcpy(h_pw, r.pw.data(), (size_t)r.P * 4);
        std::memcpy(h_ord, r.ord.data(), (size_t)r.P * 4);
        std::memcpy(h_pslot, r.pslot.data(), (size_t)r.P * 4);
        std::memcpy(h_grp, r.grp.data(), r.grp.size() * 4);
    }

    // Per-expert path of DeepseekV41Model::moe() (EXL3, all resident, S <= 16: one row tile per expert).
    void run_per_expert(const Routing& r, void* out) {
        launches = 0;
        const int S = r.S;
        if (S > 1) rt.h2d(d_tok, h_tok, (size_t)r.P * 4);
        rt.h2d(d_pw, h_pw, (size_t)r.P * 4);
        rt.memset_zero(acc, (size_t)S * H * 4); launch_count();
        const int single_tok = S == 1 ? 1 : 0;
        for (size_t i = 0; i < r.experts.size(); ++i) {
            const int a = r.first[i], nt = r.first[i + 1] - a;
            uint8_t* base = (uint8_t*)slab + (size_t)r.experts[i] * sb;
            const void* x_in = x;
            if (S > 1) {
                if (nt == 1) {
                    x_in = (const uint8_t*)x + (size_t)r.tok[(size_t)a] * H * 2;
                } else {
                    rt.launch(k_gather, (uint32_t)((H + 255) / 256), (uint32_t)nt, 1u, 256u, 1u, 1u,
                              x, (uint8_t*)d_tok + (size_t)a * 4, xg, nt, H); launch_count();
                    x_in = xg;
                }
            }
            auto lin = [&](const void* xin, int part, void* y, int N, int Kd) {
                rt.launch(k_rot, (uint32_t)(Kd / 128), (uint32_t)nt, 1u, 16u, 1u, 1u, xin, base + off[(size_t)part * 3 + 1], a_f16, nt, Kd);
                rt.launch(k_dec, (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                          a_f16, base + off[(size_t)part * 3], base + off[(size_t)part * 3 + 2], y, nt, N, Kd, 1);
                launches += 2;
            };
            lin(x_in, 0, gp, I, H);
            lin(x_in, 1, up, I, H);
            rt.launch(k_swiglu, (uint32_t)((I + 15) / 16), (uint32_t)nt, 1u, 16u, 1u, 1u,
                      gp, up, (uint8_t*)d_pw + (size_t)a * 4, hp, I, kSwigluLimit, 1); launch_count();
            lin(hp, 2, yp, H, I);
            void* tok_ptr = single_tok ? d_pw : (void*)((uint8_t*)d_tok + (size_t)a * 4);
            rt.launch(k_accum, (uint32_t)((H + 15) / 16), (uint32_t)nt, 1u, 16u, 1u, 1u, yp, tok_ptr, acc, nt, H, single_tok);
            launch_count();
        }
        rt.launch(k_finish, (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u, acc, ys, out, S, H); launch_count();
    }

    // Grouped path of DeepseekV41Model::moe() (one wave).
    void run_grouped(const Routing& r, void* out) {
        launches = 0;
        const int P = r.P, G = (int)r.experts.size();
        void* none = nullptr;
        rt.h2d(d_tok, h_tok, (size_t)P * 4);
        rt.h2d(d_pw, h_pw, (size_t)P * 4);
        rt.h2d(d_ord, h_ord, (size_t)P * 4);
        rt.h2d(d_pslot, h_pslot, (size_t)P * 4);
        rt.h2d(d_grp, h_grp, (size_t)G * 3 * 4);
        rt.launch(k_rot_slab, (uint32_t)(H / 128), (uint32_t)P, 2u, 16u, 1u, 1u,
                  x, d_tok, d_pslot, slab, a_g, a_u, sb, off[1], off[4], P, H);
        rt.launch(k_dec_slab, (uint32_t)((I + 127) / 128), (uint32_t)G, 2u, 512u, 1u, 1u,
                  a_g, a_u, slab, d_grp, gp, up, sb, off[0], off[2], off[3], off[5], I, H, 1);
        rt.launch(k_swiglu, (uint32_t)((I + 15) / 16), (uint32_t)P, 1u, 16u, 1u, 1u, gp, up, d_pw, hp, I, kSwigluLimit, 1);
        rt.launch(k_rot_slab, (uint32_t)(I / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                  hp, none, d_pslot, slab, a_d, a_d, sb, off[7], off[7], P, I);
        rt.launch(k_dec_slab, (uint32_t)((H + 127) / 128), (uint32_t)G, 1u, 512u, 1u, 1u,
                  a_d, a_d, slab, d_grp, yp, yp, sb, off[6], off[8], off[6], off[8], H, I, 1);
        rt.launch(k_combine, (uint32_t)(H / 16), (uint32_t)r.S, 1u, 16u, 1u, 1u, yp, d_ord, ys, out, H, r.k);
        launches = 6;
    }

    // Grouped path with SwiGLU fused into the w2 input rotation.
    void run_fused(const Routing& r, void* out) {
        launches = 0;
        const int P = r.P, G = (int)r.experts.size();
        rt.h2d(d_tok, h_tok, (size_t)P * 4);
        rt.h2d(d_pw, h_pw, (size_t)P * 4);
        rt.h2d(d_ord, h_ord, (size_t)P * 4);
        rt.h2d(d_pslot, h_pslot, (size_t)P * 4);
        rt.h2d(d_grp, h_grp, (size_t)G * 3 * 4);
        rt.launch(k_rot_slab, (uint32_t)(H / 128), (uint32_t)P, 2u, 16u, 1u, 1u,
                  x, d_tok, d_pslot, slab, a_g, a_u, sb, off[1], off[4], P, H);
        rt.launch(k_dec_slab, (uint32_t)((I + 127) / 128), (uint32_t)G, 2u, 512u, 1u, 1u,
                  a_g, a_u, slab, d_grp, gp, up, sb, off[0], off[2], off[3], off[5], I, H, 1);
        launch_swrot(P);
        rt.launch(k_dec_slab, (uint32_t)((H + 127) / 128), (uint32_t)G, 1u, 512u, 1u, 1u,
                  a_d, a_d, slab, d_grp, yp, yp, sb, off[6], off[8], off[6], off[8], H, I, 1);
        rt.launch(k_combine, (uint32_t)(H / 16), (uint32_t)r.S, 1u, 16u, 1u, 1u, yp, d_ord, ys, out, H, r.k);
        launches = 5;
    }

    void launch_swrot(int P) {
        rt.launch(k_swrot, (uint32_t)(I / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                  gp, up, d_pw, d_pslot, slab, a_d, sb, off[7], P, I, kSwigluLimit, 1);
    }

    // One kernel of the grouped chain (stage 0..6: rot w1/w3, dec w1/w3, swiglu, rot w2, dec w2, combine, fused swiglu+rot).
    void launch_stage(const Routing& r, int st, void* out) {
        const int P = r.P, G = (int)r.experts.size();
        void* none = nullptr;
        switch (st) {
        case 0: rt.launch(k_rot_slab, (uint32_t)(H / 128), (uint32_t)P, 2u, 16u, 1u, 1u,
                          x, d_tok, d_pslot, slab, a_g, a_u, sb, off[1], off[4], P, H); break;
        case 1: rt.launch(k_dec_slab, (uint32_t)((I + 127) / 128), (uint32_t)G, 2u, 512u, 1u, 1u,
                          a_g, a_u, slab, d_grp, gp, up, sb, off[0], off[2], off[3], off[5], I, H, 1); break;
        case 2: rt.launch(k_swiglu, (uint32_t)((I + 15) / 16), (uint32_t)P, 1u, 16u, 1u, 1u, gp, up, d_pw, hp, I, kSwigluLimit, 1); break;
        case 3: rt.launch(k_rot_slab, (uint32_t)(I / 128), (uint32_t)P, 1u, 16u, 1u, 1u,
                          hp, none, d_pslot, slab, a_d, a_d, sb, off[7], off[7], P, I); break;
        case 4: rt.launch(k_dec_slab, (uint32_t)((H + 127) / 128), (uint32_t)G, 1u, 512u, 1u, 1u,
                          a_d, a_d, slab, d_grp, yp, yp, sb, off[6], off[8], off[6], off[8], H, I, 1); break;
        case 5: rt.launch(k_combine, (uint32_t)(H / 16), (uint32_t)r.S, 1u, 16u, 1u, 1u, yp, d_ord, ys, out, H, r.k); break;
        default: launch_swrot(P); break;
        }
    }
};

static std::vector<uint16_t> fetch(L0Runtime& rt, const void* d, size_t n) {
    std::vector<uint16_t> h(n);
    rt.d2h(h.data(), d, n * 2);
    rt.sync();
    return h;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}


// GPU timestamp (not host) time of one kernel of the grouped chain: `reps` launches over rotating routings, so the weights
// of an expert set are never L2-resident from the previous launch. Returns the median in microseconds.
static double stage_gpu_us(L0Runtime& rt, Bench& b, const std::vector<Routing>& rots, int st, void* out, int reps) {
    rt.sync();
    for (int pass = 0; pass < 2; ++pass) {   // pass 0 ramps the GPU clock, pass 1 is timed
    if (pass == 1) rt.ts_begin();
    for (int i = 0; i < (pass == 0 ? 2 * reps : reps); ++i) {
        b.stage(rots[(size_t)i % rots.size()]);
        const Routing& r = rots[(size_t)i % rots.size()];
        // the tables are device-resident copies of the staged routing; the h2d is not a timestamped kernel
        rt.h2d(b.d_tok, b.h_tok, (size_t)r.P * 4);
        rt.h2d(b.d_pw, b.h_pw, (size_t)r.P * 4);
        rt.h2d(b.d_ord, b.h_ord, (size_t)r.P * 4);
        rt.h2d(b.d_pslot, b.h_pslot, (size_t)r.P * 4);
        rt.h2d(b.d_grp, b.h_grp, r.grp.size() * 4);
        b.launch_stage(r, st, out);
        rt.sync();
    }
    }
    rt.ts_recording_ = false;
    std::vector<double> us;
    for (size_t i = 0; i < rt.ts_cursor_; ++i) {
        ze_kernel_timestamp_result_t tr{};
        if (zeEventQueryKernelTimestamp(rt.ts_events_[i], &tr) != ZE_RESULT_SUCCESS) continue;
        us.push_back((double)((tr.global.kernelEnd - tr.global.kernelStart) & rt.ts_mask_) * rt.ts_ns_per_tick_ * 1e-3);
    }
    return us.empty() ? 0.0 : median(us);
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
        ze_module_handle_t m128 = rt.load_module(kdir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
        ze_module_handle_t mds = rt.load_module(kdir, "deepseek_v41_ops");
        Bench b{rt};
        b.k_rot = rt.get_kernel(m128, "exl3_input_had128_bf16");
        b.k_rot_slab = rt.get_kernel(m128, "exl3_moe_input_had128_slab_bf16");
        b.k_swiglu = rt.get_kernel(mds, "dsv41_swiglu");
        b.k_swrot = rt.get_kernel(mds, "dsv41_moe_swiglu_rot_slab");
        b.k_accum = rt.get_kernel(mds, "dsv41_moe_accum_bf16");
        b.k_finish = rt.get_kernel(mds, "dsv41_moe_finish_bf16");
        b.k_combine = rt.get_kernel(mds, "dsv41_moe_combine");
        b.k_gather = rt.get_kernel(mds, "dsv41_gather_rows_bf16");

        const int P_max = kMaxS * kMaxTop;
        b.x = rt.alloc_device((size_t)kMaxS * H * 2, 256);
        b.ys = rt.alloc_device((size_t)kMaxS * H * 2, 256);
        b.a_f16 = rt.alloc_device((size_t)kMaxS * H * 2, 256);
        b.xg = rt.alloc_device((size_t)kMaxS * H * 2, 256);
        b.gp = rt.alloc_device((size_t)P_max * I * 2, 256);
        b.up = rt.alloc_device((size_t)P_max * I * 2, 256);
        b.hp = rt.alloc_device((size_t)P_max * I * 2, 256);
        b.yp = rt.alloc_device((size_t)P_max * H * 2, 256);
        b.acc = rt.alloc_device((size_t)kMaxS * H * 4, 256);
        b.a_g = rt.alloc_device((size_t)P_max * H * 2, 256);
        b.a_u = rt.alloc_device((size_t)P_max * H * 2, 256);
        b.a_d = rt.alloc_device((size_t)P_max * I * 2, 256);
        b.d_tok = rt.alloc_device((size_t)P_max * 4, 256);
        b.d_pw = rt.alloc_device((size_t)P_max * 4, 256);
        b.d_ord = rt.alloc_device((size_t)P_max * 4, 256);
        b.d_pslot = rt.alloc_device((size_t)P_max * 4, 256);
        b.d_grp = rt.alloc_device((size_t)P_max * 3 * 4, 256);
        b.h_tok = (int32_t*)rt.alloc_host((size_t)P_max * 4, 64);
        b.h_pw = (float*)rt.alloc_host((size_t)P_max * 4, 64);
        b.h_ord = (int32_t*)rt.alloc_host((size_t)P_max * 4, 64);
        b.h_pslot = (int32_t*)rt.alloc_host((size_t)P_max * 4, 64);
        b.h_grp = (int32_t*)rt.alloc_host((size_t)P_max * 3 * 4, 64);
        void* out_ref = rt.alloc_device((size_t)kMaxS * H * 2, 256);
        void* out_grp = rt.alloc_device((size_t)kMaxS * H * 2, 256);
        void* out_one = rt.alloc_device((size_t)kMaxS * H * 2, 256);
        void* out_fus = rt.alloc_device((size_t)kMaxS * H * 2, 256);

        std::mt19937 rng(20261214u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        {
            std::vector<uint16_t> hx((size_t)kMaxS * H), hys((size_t)kMaxS * H);
            for (auto& v : hx) v = f32_to_bf16(nd(rng));
            for (auto& v : hys) v = f32_to_bf16(0.1f * nd(rng));
            rt.h2d(b.x, hx.data(), hx.size() * 2);
            rt.h2d(b.ys, hys.data(), hys.size() * 2);
            rt.sync();
        }

        const std::vector<Case> cases = {
            {1, 6, 6}, {2, 6, 6}, {2, 6, 12}, {3, 6, 12}, {6, 6, 6}, {6, 6, 12}, {6, 6, 25}, {16, 6, 32},
            {5, 3, 12},   // DSpark drafter shape (B = 5 rows, top-3)
        };
        constexpr int kWarm = 3, kReps = 30;
        for (int bits2 : {4, 5}) {
            b.k_dec = rt.get_kernel(m128, "exl3_mul1_dense_dec_b" + std::to_string(bits2));
            b.k_dec_slab = rt.get_kernel(m128, "exl3_mul1_moe_dec_slab_b" + std::to_string(bits2));
            // Slot layout of DeepseekV41Model::load_expert(): (w_pack, suh, svh) x (w1, w3, w2), 256-byte aligned.
            size_t cur = 0;
            for (int pj = 0; pj < 3; ++pj) {
                const size_t N = pj == 2 ? H : I, Kd = pj == 2 ? I : H;
                const size_t sizes[3] = {Kd * N * (size_t)bits2 / 16, Kd * 2, N * 2};
                for (int q = 0; q < 3; ++q) { b.off[(size_t)(pj * 3 + q)] = cur; cur = align_up(cur + sizes[q], 256); }
            }
            b.sb = align_up(cur, 4096);
            b.slab = rt.alloc_device((size_t)E * b.sb, 4096);
            std::vector<uint8_t> hslot(b.sb);
            for (int e = 0; e < E; ++e) {
                for (int pj = 0; pj < 3; ++pj) {
                    const size_t N = pj == 2 ? H : I, Kd = pj == 2 ? I : H;
                    uint32_t* w = (uint32_t*)(hslot.data() + b.off[(size_t)pj * 3]);
                    for (size_t i = 0; i < Kd * N * (size_t)bits2 / 64; ++i) w[i] = rng();
                    uint16_t* suh = (uint16_t*)(hslot.data() + b.off[(size_t)pj * 3 + 1]);
                    for (size_t i = 0; i < Kd; ++i) suh[i] = (rng() & 1u) ? 0x3C00u : 0xBC00u;   // +-1.0 f16
                    uint16_t* svh = (uint16_t*)(hslot.data() + b.off[(size_t)pj * 3 + 2]);
                    for (size_t i = 0; i < N; ++i) svh[i] = (rng() & 1u) ? 0x211Fu : 0xA11Fu;   // +-0.01 f16
                }
                rt.h2d((uint8_t*)b.slab + (size_t)e * b.sb, hslot.data(), b.sb);
                rt.sync();
            }
            const double expert_mib = 3.0 * (double)H * I * bits2 / 16 / (1 << 20);
            std::printf("\n[bits2=%d] %d experts, %.2f MiB weights per expert, slot %zu B\n", bits2, E, expert_mib, (size_t)b.sb);
            std::printf("  %3s %3s %8s | %7s %7s | %9s %9s %9s %7s | %6s %10s %6s | %7s\n", "S", "k", "distinct", "L_old",
                        "L_grp", "old ms", "grp ms", "fus ms", "speedup", "ndiff", "max|diff|", "M-inv", "grp GB/s");
            for (const Case& cs : cases) {
                std::vector<int> pool(E);
                std::iota(pool.begin(), pool.end(), 0);
                std::shuffle(pool.begin(), pool.end(), rng);
                std::uniform_real_distribution<float> uw(0.05f, 0.4f);
                std::vector<std::vector<int>> ids((size_t)cs.S, std::vector<int>((size_t)cs.k));
                std::vector<std::vector<float>> w((size_t)cs.S, std::vector<float>((size_t)cs.k));
                for (int t = 0; t < cs.S; ++t)
                    for (int j = 0; j < cs.k; ++j) {
                        ids[(size_t)t][(size_t)j] = pool[(size_t)((t * cs.k + j) % cs.distinct)];
                        w[(size_t)t][(size_t)j] = uw(rng);
                    }
                const Routing r = make_routing(ids, w);
                CHECK((int)r.experts.size() == cs.distinct, "routing has %zu distinct experts, wanted %d", r.experts.size(), cs.distinct);
                b.stage(r);

                // exactness: per-expert vs grouped
                b.run_per_expert(r, out_ref);
                const int l_old = b.launches;
                const auto ref = fetch(rt, out_ref, (size_t)cs.S * H);
                b.run_grouped(r, out_grp);
                const int l_grp = b.launches;
                const auto grp = fetch(rt, out_grp, (size_t)cs.S * H);
                size_t ndiff = 0;
                double max_diff = 0, amax = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    ndiff += ref[i] != grp[i];
                    max_diff = std::max(max_diff, (double)std::fabs(bf16_to_f32(ref[i]) - bf16_to_f32(grp[i])));
                    amax = std::max(amax, (double)std::fabs(bf16_to_f32(ref[i])));
                }
                CHECK(ndiff == 0 && amax > 0, "bits2=%d S=%d distinct=%d: grouped differs (%zu values)", bits2, cs.S, cs.distinct, ndiff);
                b.run_fused(r, out_fus);
                const auto fus = fetch(rt, out_fus, (size_t)cs.S * H);
                size_t ndiff_f = 0;
                for (size_t i = 0; i < ref.size(); ++i) ndiff_f += ref[i] != fus[i];
                CHECK(ndiff_f == 0, "bits2=%d S=%d distinct=%d: fused swiglu+rot differs from per-expert (%zu values)", bits2, cs.S, cs.distinct, ndiff_f);

                // M-invariance: every token routed alone (its own x and shared-expert rows) through the grouped path
                // equals its row of the S-row call
                size_t m_rows = 0;
                void* const x_all = b.x;
                void* const ys_all = b.ys;
                for (int t = 0; cs.S > 1 && t < cs.S; ++t) {
                    const Routing r1 = make_routing({ids[(size_t)t]}, {w[(size_t)t]});
                    b.stage(r1);
                    b.x = (uint8_t*)x_all + (size_t)t * H * 2;
                    b.ys = (uint8_t*)ys_all + (size_t)t * H * 2;
                    b.run_grouped(r1, out_one);
                    const auto one = fetch(rt, out_one, (size_t)H);
                    m_rows += std::memcmp(one.data(), grp.data() + (size_t)t * H, (size_t)H * 2) != 0;
                }
                b.x = x_all;
                b.ys = ys_all;
                CHECK(m_rows == 0, "bits2=%d S=%d distinct=%d: %zu rows differ from the token alone", bits2, cs.S, cs.distinct, m_rows);
                b.stage(r);

                // time: AB/BA interleaved, host sync before and after each layer
                std::vector<double> t_old, t_grp, t_fus;
                for (int rep = 0; rep < kWarm + kReps; ++rep) {
                    for (int q = 0; q < 3; ++q) {
                        const int variant = (q + rep) % 3;   // rotate the order so no variant always follows the same one
                        rt.sync();
                        const auto t0 = std::chrono::steady_clock::now();
                        if (variant == 0) b.run_per_expert(r, out_ref);
                        else if (variant == 1) b.run_grouped(r, out_grp);
                        else b.run_fused(r, out_fus);
                        rt.sync();
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        if (rep >= kWarm) (variant == 0 ? t_old : variant == 1 ? t_grp : t_fus).push_back(ms);
                    }
                }
                const double mo = median(t_old), mg = median(t_grp), mf = median(t_fus);
                const double gbs = cs.distinct * expert_mib * (1 << 20) / (mg * 1e-3) / 1e9;
                std::printf("  %3d %3d %8d | %7d %7d | %9.3f %9.3f %9.3f %6.2fx | %6zu %10.3g %6s | %7.1f\n", cs.S, cs.k, cs.distinct,
                            l_old, l_grp, mo, mg, mf, mo / mg, ndiff, max_diff, m_rows == 0 ? "exact" : "DIFF", gbs);

                if (rt.ts_enabled_) {
                    // GPU timestamp floor report: every kernel of the grouped chain, rotating expert sets.
                    std::vector<Routing> rots;
                    for (int q = 0; q < 6; ++q) {
                        std::shuffle(pool.begin(), pool.end(), rng);
                        std::vector<std::vector<int>> ids2((size_t)cs.S, std::vector<int>((size_t)cs.k));
                        for (int t = 0; t < cs.S; ++t)
                            for (int j = 0; j < cs.k; ++j) ids2[(size_t)t][(size_t)j] = pool[(size_t)((t * cs.k + j) % cs.distinct)];
                        rots.push_back(make_routing(ids2, w));
                    }
                    const double bytes_dec_w13 = (double)cs.distinct * 2.0 * ((double)H * I * bits2 / 16 + (double)H * 2 + (double)I * 2);
                    const double bytes_dec_w2 = (double)cs.distinct * ((double)I * H * bits2 / 16 + (double)I * 2 + (double)H * 2);
                    static const char* names[7] = {"rot w1/w3", "dec w1/w3", "swiglu", "rot w2", "dec w2", "combine", "swiglu+rot (fused)"};
                    std::printf("    GPU us / GB/s (%% of 608) S=%d distinct=%d:", cs.S, cs.distinct);
                    double chain = 0, fused_chain = 0;
                    for (int st = 0; st < 7; ++st) {
                        const double us = stage_gpu_us(rt, b, rots, st, out_one, 40);
                        const double by = st == 1 ? bytes_dec_w13 : st == 4 ? bytes_dec_w2 : 0.0;
                        if (st != 6) chain += us;
                        if (st != 2 && st != 3) fused_chain += us;
                        if (by > 0) std::printf("  [%s %.1f us %.0f GB/s %.0f%%]", names[st], us, by / us * 1e-3, by / us * 1e-3 / 608.0 * 100.0);
                        else std::printf("  [%s %.1f us]", names[st], us);
                    }
                    std::printf("  chain %.1f us, fused chain %.1f us\n", chain, fused_chain);
                }
            }
            rt.free_device(b.slab, (size_t)E * b.sb);
        }
        rt.sync();
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
