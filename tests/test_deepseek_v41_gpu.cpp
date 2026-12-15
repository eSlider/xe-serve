// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU parity suite for DeepSeek-V4.1-Flash (kernels/deepseek_v41_ops.cl + src/deepseek_v41_model.cpp).
//
// Reference vectors come from tools/dsv41_reference.py, which runs the official inference/model.py and
// inference/engram.py (with a pure-PyTorch port of inference/kernel.py) on the CPU:
//   part 1  components.safetensors: every kernel at the released geometry against the reference op
//   part 2  mini/: a synthetic 7-layer checkpoint in the released schema; the engine prefills 300 tokens and decodes
//           8 greedy steps; logits, greedy tokens and per-layer residual streams are compared with the reference.
//           The same run is repeated with a tiny VRAM expert pool + host tier (3-tier offload) and must match the
//           all-resident run bit for bit.
//   part 3  mini_x3lm4/: the XeBit3 + LM4 fixture of tools/dsv41_compress_fixture.py (opt-in contracts).
//   part 4  the same fixture through 1, 2 and 3 pipeline stages (full forward, bit-exact across stage counts).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc -o /tmp/test_deepseek_v41_gpu tests/test_deepseek_v41_gpu.cpp
//       src/deepseek_v41_model.cpp src/deepseek_v41_engram.cpp src/safetensors.cpp src/l0_runtime.cpp -lze_loader -lpthread
//   ZE_AFFINITY_MASK=1 flock /tmp/gpu1.lock /tmp/test_deepseek_v41_gpu <kernel_dir> <ref_dir>
#include "../src/deepseek_v41_model.hpp"
#include "../src/l0_runtime.hpp"
#include "../src/safetensors.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static int32_t bf_ord(uint16_t b) { return (b & 0x8000) ? -(int32_t)(b & 0x7FFF) : (int32_t)b; }

struct Dev {
    L0Runtime& rt;
    template <typename T> void* up(const std::vector<T>& v) {
        void* p = rt.alloc_device(std::max<size_t>(v.size() * sizeof(T), 64), 64);
        if (!v.empty()) { rt.h2d(p, v.data(), v.size() * sizeof(T)); rt.sync(); }
        return p;
    }
    void* alloc(size_t bytes) { void* p = rt.alloc_device(std::max<size_t>(bytes, 64), 64); rt.memset_zero(p, std::max<size_t>(bytes, 64)); rt.sync(); return p; }
    template <typename T> std::vector<T> down(const void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

template <typename T> static std::vector<T> tget(const SafetensorsStore& st, const std::string& name) {
    const auto& tv = st.get(name);
    if (tv.nbytes % sizeof(T) != 0) throw std::runtime_error("tensor size mismatch for " + name);
    std::vector<T> v(tv.nbytes / sizeof(T));
    std::memcpy(v.data(), tv.data, tv.nbytes);
    return v;
}

struct UlpStats { size_t n = 0, gt1 = 0, gt2 = 0; int32_t max_ulp = 0; double max_rel = 0; };
static UlpStats cmp_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    UlpStats s;
    s.n = ref.size();
    double ref_rms = 0;
    for (auto r : ref) ref_rms += (double)bf2f(r) * bf2f(r);
    ref_rms = std::sqrt(ref_rms / std::max<size_t>(1, ref.size()));
    for (size_t i = 0; i < ref.size(); ++i) {
        const int32_t d = std::abs(bf_ord(got[i]) - bf_ord(ref[i]));
        s.max_ulp = std::max(s.max_ulp, d);
        s.gt1 += d > 1;
        s.gt2 += d > 2;
        s.max_rel = std::max(s.max_rel, std::fabs((double)bf2f(got[i]) - bf2f(ref[i])) / (ref_rms + 1e-30));
    }
    return s;
}
static void report(const char* tag, const UlpStats& s) {
    std::printf("  %-28s n=%-8zu max_ulp=%-4d >1ulp=%-6zu >2ulp=%-6zu max|err|/rms=%.2e\n", tag, s.n, s.max_ulp, s.gt1, s.gt2, s.max_rel);
}

// ---------------------------------------------------------------------------------------------------------------
static void part1_components(L0Runtime& rt, ze_module_handle_t mod, const std::string& ref_dir) {
    std::printf("[part 1] kernel components vs official reference ops\n");
    SafetensorsStore st;
    st.open_file(ref_dir + "/components.safetensors");
    Dev d{rt};
    auto K = [&](const char* n) { return rt.get_kernel(mod, n); };

    // act_quant fp8 (codes, scales, in-place)
    {
        auto x = tget<uint16_t>(st, "aq.x");
        const int M = 7, N = 5120, nb = M * N / 32;
        void* dx = d.up(x);
        void* dq = d.alloc(M * N);
        void* ds = d.alloc(nb);
        rt.launch(K("dsv41_act_quant_fp8"), nb, 1, 1, 16, 1, 1, dx, dq, ds, N, nb, 0);
        auto q = d.down<uint8_t>(dq, M * N);
        auto s = d.down<uint8_t>(ds, nb);
        auto rq = tget<uint8_t>(st, "aq.q");
        auto rs = tget<uint8_t>(st, "aq.s");
        size_t bq = 0, bs = 0;
        for (size_t i = 0; i < rq.size(); ++i) bq += q[i] != rq[i];
        for (size_t i = 0; i < rs.size(); ++i) bs += s[i] != rs[i];
        CHECK(bq == 0 && bs == 0, "act_quant codes %zu / scales %zu mismatches", bq, bs);
        rt.launch(K("dsv41_act_quant_fp8"), nb, 1, 1, 16, 1, 1, dx, dq, ds, N, nb, 1);
        auto qd = d.down<uint16_t>(dx, M * N);
        auto ri = tget<uint16_t>(st, "aq.inplace");
        size_t bi = 0;
        for (size_t i = 0; i < ri.size(); ++i) bi += qd[i] != ri[i];
        CHECK(bi == 0, "act_quant in-place %zu mismatches", bi);
        std::printf("  act_quant fp8 ue8m0/32       codes %zu/%zu scales %zu/%zu in-place %zu/%zu bit-exact\n",
                    rq.size() - bq, rq.size(), rs.size() - bs, rs.size(), ri.size() - bi, ri.size());
    }
    // fp4 qdq: e8m0 / 32 and e4m3 / 16
    for (int mode = 0; mode < 2; ++mode) {
        auto x = tget<uint16_t>(st, mode == 0 ? "f4.x" : "f4kv.x");
        auto r = tget<uint16_t>(st, mode == 0 ? "f4.e8m0" : "f4kv.e4m3");
        void* dx = d.up(x);
        const int nb = (int)x.size() / 32;
        rt.launch(K("dsv41_fp4_qdq"), nb, 1, 1, 16, 1, 1, dx, nb, mode);
        auto y = d.down<uint16_t>(dx, x.size());
        size_t bad = 0;
        for (size_t i = 0; i < r.size(); ++i) bad += y[i] != r[i];
        CHECK(bad == 0, "fp4 qdq mode %d: %zu mismatches", mode, bad);
        std::printf("  fp4_act_quant %-14s %zu/%zu bit-exact\n", mode == 0 ? "e8m0/32" : "e4m3/16", r.size() - bad, r.size());
    }
    // FP8 / MXFP4 linear (decode M = 1, prefill M = 37 / 21)
    struct LinCase { const char* tag; int N, K; bool fp4; int Ms[2]; };
    for (LinCase c : {LinCase{"lin_a", 4096, 1280, false, {1, 37}}, LinCase{"lin_b", 5120, 8192, false, {1, 37}},
                      LinCase{"f4_w13", 2304, 5120, true, {1, 21}}, LinCase{"f4_w2", 5120, 2304, true, {1, 21}}}) {
        void* dw = d.up(tget<uint8_t>(st, std::string(c.tag) + ".w"));
        void* dws = d.up(tget<uint8_t>(st, std::string(c.tag) + ".ws"));
        for (int M : c.Ms) {
            auto x = tget<uint16_t>(st, std::string(c.tag) + ".x" + std::to_string(M));
            void* dx = d.up(x);
            void* dq = d.alloc((size_t)M * c.K);
            void* ds = d.alloc((size_t)M * c.K / 32);
            void* dy = d.alloc((size_t)M * c.N * 2);
            const int nb = M * c.K / 32;
            rt.launch(K("dsv41_act_quant_fp8"), nb, 1, 1, 16, 1, 1, dx, dq, ds, c.K, nb, 0);
            const uint32_t gy = (uint32_t)((M + 7) / 8);
            if (c.fp4) rt.launch(K("dsv41_fp4_linear"), c.N, gy, 1, 16, 1, 1, dq, ds, dw, dws, dy, M, c.N, c.K);
            else rt.launch(K("dsv41_fp8_linear"), c.N, gy, 1, 16, 1, 1, dq, ds, dw, dws, dy, M, c.N, c.K, c.K, 0, c.N);
            auto y = d.down<uint16_t>(dy, (size_t)M * c.N);
            auto s = cmp_bf16(y, tget<uint16_t>(st, std::string(c.tag) + ".y" + std::to_string(M)));
            char tag[64];
            std::snprintf(tag, sizeof(tag), "%s %s M=%d", c.fp4 ? "mxfp4" : "fp8", c.tag, M);
            report(tag, s);
            CHECK(s.max_rel <= 8e-3 && s.gt1 * 1000 <= s.n, "%s ulp %d (>1: %zu) rel %.2e", tag, s.max_ulp, s.gt1, s.max_rel);
        }
    }
    // mHC mixes + Sinkhorn, hc_pre, hc_post
    {
        const int n = 5, H = 5120, D = 4 * H;
        void* dx = d.up(tget<uint16_t>(st, "hc.x"));
        void* dfn = d.up(tget<float>(st, "hc.fn"));
        void* dsc = d.up(tget<float>(st, "hc.scale"));
        void* dba = d.up(tget<float>(st, "hc.base"));
        void* dpre = d.alloc(n * 16), *dpost = d.alloc(n * 16), *dcomb = d.alloc(n * 64);
        rt.launch(K("dsv41_hc_mix_sinkhorn"), n, 1, 1, 256, 1, 1, dx, dfn, dsc, dba, dpre, dpost, dcomb, D, 1e-20f, 1e-6f, 20);
        double worst = 0;
        for (auto [dp, nm, cnt] : {std::tuple{dpre, "hc.pre", n * 4}, std::tuple{dpost, "hc.post", n * 4}, std::tuple{dcomb, "hc.comb", n * 16}}) {
            auto g = d.down<float>(dp, cnt);
            auto r = tget<float>(st, nm);
            for (int i = 0; i < cnt; ++i) worst = std::max(worst, std::fabs((double)g[i] - r[i]) / (std::fabs((double)r[i]) + 1e-6));
        }
        std::printf("  mHC mixes+split+sinkhorn20   max rel err %.2e (pre, post, comb; fp32)\n", worst);
        CHECK(worst < 1e-4, "hc sinkhorn rel err %.3e", worst);
        void* dpm = d.up(tget<float>(st, "hc.premix"));
        void* dy = d.alloc(n * H * 2);
        rt.launch(K("dsv41_hc_pre"), H / 16, n, 1, 16, 1, 1, dx, dpm, dy, H);
        auto s1 = cmp_bf16(d.down<uint16_t>(dy, n * H), tget<uint16_t>(st, "hc.pre_out"));
        report("hc_pre", s1);
        CHECK(s1.max_ulp <= 1, "hc_pre ulp %d", s1.max_ulp);
        // hc_post with the reference post / comb (isolates the kernel)
        void* drp = d.up(tget<float>(st, "hc.post"));
        void* drc = d.up(tget<float>(st, "hc.comb"));
        void* dyy = d.up(tget<uint16_t>(st, "hc.y"));
        void* dout = d.alloc(n * D * 2);
        rt.launch(K("dsv41_hc_post"), H / 16, n, 1, 16, 1, 1, dyy, dx, drp, drc, dout, H);
        auto s2 = cmp_bf16(d.down<uint16_t>(dout, n * D), tget<uint16_t>(st, "hc.post_out"));
        report("hc_post", s2);
        CHECK(s2.max_ulp <= 1, "hc_post ulp %d", s2.max_ulp);
    }
    // router
    {
        const int T = 11, H = 5120, E = 384, k = 6;
        void* dx = d.up(tget<uint16_t>(st, "rt.x"));
        void* dw = d.up(tget<uint16_t>(st, "rt.w"));
        void* db = d.up(tget<float>(st, "rt.b"));
        void* di = d.alloc(T * k * 4), *dwt = d.alloc(T * k * 4);
        rt.launch(K("dsv41_router"), T, 1, 1, 256, 1, 1, dx, dw, db, di, dwt, H, E, k, 1, 1.5f);
        auto gi = d.down<int32_t>(di, T * k);
        auto gw = d.down<float>(dwt, T * k);
        auto ri = tget<int32_t>(st, "rt.idx");
        auto rw = tget<float>(st, "rt.wt");
        size_t bad = 0;
        double werr = 0;
        for (int i = 0; i < T * k; ++i) { bad += gi[i] != ri[i]; werr = std::max(werr, std::fabs((double)gw[i] - rw[i]) / rw[i]); }
        std::printf("  router sqrtsoftplus/noaux_tc  idx %zu/%d exact, weight max rel err %.2e\n", (size_t)(T * k) - bad, T * k, werr);
        CHECK(bad == 0 && werr < 1e-5, "router idx bad %zu werr %.3e", bad, werr);
    }
    // swiglu limit 10 with routing weight
    {
        const int R = 13, I = 2304;
        void* dg = d.up(tget<uint16_t>(st, "sw.g"));
        void* du = d.up(tget<uint16_t>(st, "sw.u"));
        void* drw = d.up(tget<float>(st, "sw.rw"));
        void* dout = d.alloc(R * I * 2);
        rt.launch(K("dsv41_swiglu"), I / 16, R, 1, 16, 1, 1, dg, du, drw, dout, I, 10.0f, 1);
        auto s = cmp_bf16(d.down<uint16_t>(dout, R * I), tget<uint16_t>(st, "sw.out"));
        report("swiglu limit=10", s);
        CHECK(s.max_ulp <= 1, "swiglu ulp %d", s.max_ulp);
    }
    // rmsnorm
    {
        const int R = 6, N = 5120;
        void* dx = d.up(tget<uint16_t>(st, "rn.x"));
        void* dw = d.up(tget<uint16_t>(st, "rn.w"));
        void* dy = d.alloc(R * N * 2);
        rt.launch(K("dsv41_rmsnorm_bf16"), R, 1, 1, 128, 1, 1, dx, dw, dy, N, N, N, 1e-20f);
        auto s = cmp_bf16(d.down<uint16_t>(dy, R * N), tget<uint16_t>(st, "rn.out"));
        report("rmsnorm eps=1e-20", s);
        CHECK(s.max_ulp <= 1, "rmsnorm ulp %d", s.max_ulp);
    }
    // sparse attention
    {
        const int m = 3, h = 64, D = 512, topk = 640;
        void* dq = d.up(tget<uint16_t>(st, "sa.q"));
        void* dkv = d.up(tget<uint16_t>(st, "sa.kv"));
        void* dsk = d.up(tget<float>(st, "sa.sink"));
        void* di = d.up(tget<int32_t>(st, "sa.idx"));
        void* dout = d.alloc((size_t)m * h * D * 2);
        // split the KV rows at 128 into two bases to exercise the window / compressed addressing
        void* dkv_b = (uint8_t*)dkv + 128 * D * 2;
        // all indices go through the window list; the compressed list is empty (nc = 0)
        rt.launch(K("dsv41_sparse_attn"), (h + 31) / 32, m, 1, 256, 1, 1, dq, dkv, dkv_b, dsk, di, di, dout, h, 128, topk, 0, 1.0f / std::sqrt(512.0f));
        auto s = cmp_bf16(d.down<uint16_t>(dout, (size_t)m * h * D), tget<uint16_t>(st, "sa.out"));
        report("sparse_attn MQA 64x512", s);
        CHECK(s.max_ulp <= 4 && s.gt2 * 200 <= s.n, "sparse attn ulp %d (>2: %zu)", s.max_ulp, s.gt2);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Part 2 gates. The mini checkpoint has random weights, which makes the network chaotic: a 1-ulp difference in one
// fp32 reduction (RMSNorm sum of squares, attention dot products) flips an FP8 activation code or a near-tie expert
// choice and grows layer by layer. The official reference is not stable under that either: the same model.py with
// float64 GEMM accumulation (tools/dsv41_reference.py --f64) disagrees with the fp32 run on every greedy token. So
// end-to-end equality is not a meaningful gate here. The gates are what an exact port must satisfy:
//   G1  MoE on the reference's own input rows: bit-exact (last row of layers 0-2); 300 rows of layer 1: rel < 1e-5
//   G2  layer 0 attention on the reference's own input: projections exact, output within the sparse_attn ulp bound
//   G3  determinism: the engine replaying its own forward input reproduces its forward output bit for bit
//   G4  layer 0 of the full forward equals the f64-accumulation reference (needs mini_ref_f64.safetensors)
//   G5  router ids of layer 0 equal the reference's; logits finite
//   G6  the 3-tier offload run (64 VRAM slots, 300 host slots, checkpoint reads) equals the resident run bit for bit
// The per-layer drift against both references and the greedy tokens are printed, not gated.
static std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) { uint32_t u; std::memcpy(&u, &v[i], 4); o[i] = (uint16_t)(u >> 16); }
    return o;
}
struct Diff { double rel = 0; int32_t max_ulp = 0; size_t ndiff = 0, n = 0; };
static Diff diff_bf16(const std::vector<float>& g, const std::vector<float>& r) {
    Diff d;
    double num = 0, den = 0;
    d.n = r.size();
    for (size_t i = 0; i < r.size(); ++i) {
        num += (g[i] - r[i]) * (double)(g[i] - r[i]); den += (double)r[i] * r[i];
        d.max_ulp = std::max(d.max_ulp, std::abs(bf_ord(to_bf16({g[i]})[0]) - bf_ord(to_bf16({r[i]})[0])));
        d.ndiff += g[i] != r[i];
    }
    d.rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return d;
}
static void show(const char* name, const Diff& d) {
    std::printf("    %-34s rel L2 %.3e  max ulp %d  differing %zu/%zu\n", name, d.rel, d.max_ulp, d.ndiff, d.n);
}

static void part2_mini(int device, const std::string& kdir, const std::string& ref_dir) {
    std::printf("[part 2] mini checkpoint (7 layers, released schema, random weights): prefill 300 + decode 8\n");
    const std::string mdir = ref_dir + "/mini";
    SafetensorsStore ref;
    ref.open_file(mdir + "/mini_ref.safetensors");
    std::unique_ptr<SafetensorsStore> r64;
    if (FILE* f = std::fopen((mdir + "/mini_ref_f64.safetensors").c_str(), "rb")) {
        std::fclose(f);
        r64 = std::make_unique<SafetensorsStore>();
        r64->open_file(mdir + "/mini_ref_f64.safetensors");
    }
    auto prompt = tget<int32_t>(ref, "prompt");
    auto greedy_ref = tget<int32_t>(ref, "greedy");
    const int D = (int)greedy_ref.size() - 1;
    const int H = 5120;

    std::vector<std::vector<float>> logits_all[2];
    std::vector<int> greedy_all[2];
    std::map<std::string, std::vector<float>> eng;
    for (int run = 0; run < 2; ++run) {
        DeepseekV41Options opt;
        opt.kernel_dir = kdir;
        opt.device = device;
        opt.max_seq_len = 512;
        opt.capture_taps = true;
        if (run == 1) { opt.expert_vram_slots = 64; opt.expert_host_slots = 300; }   // forces VRAM -> RAM -> NVMe traffic
        DeepseekV41Model m(mdir, opt);
        std::printf("  run %d: %s\n", run, m.describe().c_str());
        std::vector<float> lg;
        m.forward(prompt, 0, &lg);
        logits_all[run].push_back(lg);
        if (run == 0) {
            for (const auto& kv : m.debug_taps()) eng[kv.first] = kv.second;
            for (int l = 0; l < m.config().n_layers; ++l) eng["layer" + std::to_string(l) + ".prefill_last"] = m.layer_tap(l);
        }
        auto argmax = [](const std::vector<float>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); };
        greedy_all[run].push_back(argmax(lg));
        for (int s = 0; s < D; ++s) {
            // teacher-forced on the reference greedy path so both runs and the reference see the same tokens
            m.forward(std::vector<int32_t>{greedy_ref[s]}, (int)prompt.size() + s, &lg);
            logits_all[run].push_back(lg);
            greedy_all[run].push_back(argmax(lg));
        }
        if (run == 0) {
            for (int l = 0; l < m.config().n_layers; ++l) eng["layer" + std::to_string(l) + ".decode_last"] = m.layer_tap(l);
            // G5: router ids of layer 0 (its input is exact)
            {
                auto r = tget<int32_t>(ref, "layer0.gate.idx_last");
                const auto& g = eng.at("layer0.gate.idx_last");
                bool same = r.size() == g.size();
                for (size_t i = 0; same && i < r.size(); ++i) same = (int)g[i] == r[i];
                std::printf("    layer 0 router ids (last row): %s\n", same ? "identical" : "DIFFERENT");
                CHECK(same, "layer 0 router ids differ from the reference");
            }
            // G1: MoE alone on the reference's input
            for (int l = 0; l < 3; ++l) {
                const std::string lk = "layer" + std::to_string(l);
                auto d = diff_bf16(m.debug_moe(l, to_bf16(tget<float>(ref, lk + ".ffn.in_last"))), tget<float>(ref, lk + ".ffn.out_last"));
                show((lk + " MoE, ref input (1 row)").c_str(), d);
                CHECK(d.ndiff == 0, "%s MoE on the reference input differs in %zu values", lk.c_str(), d.ndiff);
            }
            {
                auto xin = tget<float>(ref, "layer1.ffn.in_full");
                auto d = diff_bf16(m.debug_moe(1, to_bf16(xin)), tget<float>(ref, "layer1.ffn.out_full"));
                show("layer1 MoE, ref input (300 rows)", d);
                // a few near-zero values move: the reference's own 32-wide block dots change order with M (part 1)
                CHECK(d.rel < 1e-5 && d.ndiff * 10000 <= d.n, "layer 1 MoE on 300 reference rows: rel %.3e, %zu differ", d.rel, d.ndiff);
                // G3: determinism
                auto rep = diff_bf16(m.debug_moe(1, to_bf16(eng.at("layer1.ffn.in_full"))), eng.at("layer1.ffn.out_full"));
                show("layer1 MoE replay of own input", rep);
                CHECK(rep.ndiff == 0, "MoE replay differs from the forward output in %zu values", rep.ndiff);
                size_t rows_diff = 0;
                const auto& ein = eng.at("layer1.ffn.in_full");
                for (size_t t = 0; t < prompt.size(); ++t)
                    rows_diff += !std::equal(ein.begin() + (long)(t * H), ein.begin() + (long)((t + 1) * H), xin.begin() + (long)(t * H));
                std::printf("    (forward input of layer 1 MoE differs from the reference's in %zu/%zu rows: upstream fp32 reduction order)\n",
                            rows_diff, prompt.size());
            }
            // G2: layer 0 attention alone on the reference's input
            {
                auto out = m.debug_attention(0, to_bf16(tget<float>(ref, "layer0.attn.in_full")));
                for (const char* pj : {"wq_a.out_last", "q_norm.out_last", "wkv.out_last", "kv_norm.out_last"}) {
                    auto d = diff_bf16(m.debug_taps().at(std::string("dbg.attn.") + pj), tget<float>(ref, std::string("layer0.attn.") + pj));
                    show((std::string("layer0 attn ") + pj).c_str(), d);
                    CHECK(d.ndiff == 0, "layer 0 attention %s differs in %zu values", pj, d.ndiff);
                }
                auto dq = diff_bf16(m.debug_taps().at("dbg.attn.wq_b.out_last"), tget<float>(ref, "layer0.attn.wq_b.out_last"));
                show("layer0 attn wq_b.out_last", dq);
                CHECK(dq.max_ulp <= 1 && dq.ndiff * 1000 <= dq.n, "layer 0 wq_b: max ulp %d, %zu differ", dq.max_ulp, dq.ndiff);
                auto d = diff_bf16(out, tget<float>(ref, "layer0.attn.out_last"));
                show("layer0 attention output", d);
                CHECK(d.rel < 1e-2, "layer 0 attention output rel %.3e", d.rel);
            }
        }
        std::printf("  run %d expert tiers: %s\n", run, m.tier_stats().c_str());
    }
    for (int s = 0; s <= D; ++s) {
        const auto& g = logits_all[0][s];
        bool finite = true;
        for (float v : g) finite = finite && std::isfinite(v);
        CHECK(finite, "step %d logits not finite", s);
        size_t diff = 0;
        for (size_t i = 0; i < g.size(); ++i) diff += std::memcmp(&g[i], &logits_all[1][s][i], 4) != 0;
        CHECK(diff == 0, "step %d: tiered run differs from the resident run in %zu logits", s, diff);
        eng[s == 0 ? std::string("logits.prefill") : "logits.decode" + std::to_string(s - 1)] = g;
    }
    std::printf("    3-tier offload run vs resident run: %s\n", "compared bit for bit on all logits (see checks)");
    // G4 + the drift table
    auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0, den = 0;
        for (size_t i = 0; i < b.size(); ++i) { num += (a[i] - b[i]) * (double)(a[i] - b[i]); den += (double)b[i] * b[i]; }
        return std::sqrt(num / den);
    };
    if (r64) {
        for (const char* k : {"layer0.attn.out_last", "layer0.ffn.out_last"}) {
            const double e = rel(eng.at(k), tget<float>(*r64, k));
            std::printf("    %-34s vs f64 reference: rel L2 %.3e\n", k, e);
            CHECK(e == 0.0, "%s differs from the f64 reference (rel %.3e)", k, e);
        }
        const double e = rel(eng.at("layer0.prefill_last"), tget<float>(*r64, "layer0.prefill_last"));
        std::printf("    %-34s vs f64 reference: rel L2 %.3e\n", "layer0 residual (4 x 5120)", e);
        CHECK(e < 1e-5, "layer 0 residual vs f64 rel %.3e", e);
    } else {
        std::printf("    (no mini_ref_f64.safetensors: G4 skipped; run tools/dsv41_reference.py --f64)\n");
    }
    std::printf("  drift (rel L2, printed only):\n  %-24s %12s %12s %12s\n", "tap", "engine-ref32", "engine-f64", "ref32-f64");
    for (int l = 0; l < 7; ++l) {
        const std::string k = "layer" + std::to_string(l) + ".prefill_last";
        auto a = tget<float>(ref, k);
        if (r64) { auto b = tget<float>(*r64, k); std::printf("  %-24s %12.3e %12.3e %12.3e\n", k.c_str(), rel(eng.at(k), a), rel(eng.at(k), b), rel(a, b)); }
        else std::printf("  %-24s %12.3e\n", k.c_str(), rel(eng.at(k), a));
    }
    {
        const std::string k = "logits.prefill";
        auto a = tget<float>(ref, k);
        if (r64) { auto b = tget<float>(*r64, k); std::printf("  %-24s %12.3e %12.3e %12.3e\n", k.c_str(), rel(eng.at(k), a), rel(eng.at(k), b), rel(a, b)); }
    }
    std::printf("  greedy  ref32:");
    for (auto v : greedy_ref) std::printf(" %d", v);
    if (r64) { std::printf("\n  greedy  ref64:"); for (auto v : tget<int32_t>(*r64, "greedy")) std::printf(" %d", v); }
    std::printf("\n  greedy engine:");
    for (auto v : greedy_all[0]) std::printf(" %d", v);
    std::printf("\n");
}

// Part 3: the two opt-in contracts of docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md on the fixture written by
// tools/dsv41_compress_fixture.py (mini_x3lm4/: XeBit3 experts + LM4 Engram tables).
//   G7  validate() accepts the fixture; fail-closed cases are refused (both Engram formats present under auto, LM4
//       header with non-ascending centroids, LM4 file truncated by one byte)
//   G8  LM4 rows decoded on the GPU equal the reference decode bit for bit
//   G9  XeBit3 MoE (layers 0-2) on the reference FFN input: rel L2 < 1e-2 against the float64 XeBit3 reference, and
//       at least 10x closer to it than to the native-MXFP4 reference output (the comparison sees the format change)
//   G10 XeBit3 MoE through a 16-slot VRAM pool + host tier equals the resident run bit for bit
static bool refused(const std::string& dir, const DeepseekV41Options& o, const char* what) {
    try {
        DeepseekV41Model::validate(dir, o);
    } catch (const std::exception& e) {
        std::printf("    refused (%s): %.160s\n", what, e.what());
        return true;
    }
    return false;
}

static void copy_file(const std::string& src, const std::string& dst, long truncate_by, bool break_centroids) {
    FILE* in = std::fopen(src.c_str(), "rb");
    FILE* out = std::fopen(dst.c_str(), "wb");
    if (!in || !out) throw std::runtime_error("cannot copy " + src);
    std::vector<uint8_t> b;
    uint8_t chunk[1 << 16];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof(chunk), in)) > 0) b.insert(b.end(), chunk, chunk + n);
    std::fclose(in);
    if (break_centroids) std::memcpy(b.data() + 44, b.data() + 40, 4);   // centroid[1] = centroid[0]
    b.resize(b.size() - (size_t)truncate_by);
    std::fwrite(b.data(), 1, b.size(), out);
    std::fclose(out);
}

static void part3_contracts(int device, const std::string& kdir, const std::string& ref_dir) {
    std::printf("[part 3] opt-in contracts: XeBit3 experts + LM4 Engram (mini_x3lm4 fixture)\n");
    const std::string xdir = ref_dir + "/mini_x3lm4", ndir = ref_dir + "/mini";
    SafetensorsStore xref;
    xref.open_file(xdir + "/x3_ref.safetensors");
    SafetensorsStore nref;
    nref.open_file(ndir + "/mini_ref.safetensors");

    // G7
    DeepseekV41Options vo;
    bool ok = true;
    try {
        std::printf("%s", DeepseekV41Model::validate(xdir, vo).c_str());
    } catch (const std::exception& e) {
        ok = false;
        std::printf("    validate: %s\n", e.what());
    }
    CHECK(ok, "G7 validate() accepts the XeBit3 + LM4 fixture");
    DeepseekV41Options both = vo;
    both.engram_dirs = {xdir};
    CHECK(refused(ndir, both, "FP8 tensors + LM4 files, auto"), "G7 both Engram formats under auto must be refused");
    both.engram_format = DsEngramFormat::Lm4;
    bool lm4_ok = true;
    try { DeepseekV41Model::validate(ndir, both); } catch (const std::exception& e) { lm4_ok = false; std::printf("    %s\n", e.what()); }
    CHECK(lm4_ok, "G7 --engram-format lm4 with an --engram-dir resolves the conflict");
    const std::string bad = "/tmp/dsv41_bad_lm4";
    std::filesystem::remove_all(bad);
    std::filesystem::create_directories(bad);
    copy_file(xdir + "/engram_layer_1_lm4.bin", bad + "/engram_layer_1_lm4.bin", 0, true);
    DeepseekV41Options bo = vo;
    bo.engram_dirs = {bad};
    bo.engram_format = DsEngramFormat::Lm4;
    CHECK(refused(ndir, bo, "non-ascending centroids"), "G7 bad centroids must be refused");
    copy_file(xdir + "/engram_layer_1_lm4.bin", bad + "/engram_layer_1_lm4.bin", 1, false);
    CHECK(refused(ndir, bo, "truncated file"), "G7 truncated LM4 file must be refused");
    std::filesystem::remove_all(bad);

    for (int run = 0; run < 2; ++run) {
        DeepseekV41Options opt;
        opt.kernel_dir = kdir;
        opt.device = device;
        opt.max_seq_len = 512;
        if (run == 1) { opt.expert_vram_slots = 16; opt.expert_host_slots = 8; }
        static std::vector<float> resident[3];
        DeepseekV41Model m(xdir, opt);
        std::printf("  run %d: %s\n", run, m.describe().c_str());
        if (run == 0) {
            // G8
            for (int li = 0; li < 2; ++li) {
                auto ids = tget<int64_t>(xref, "engram" + std::to_string(li) + ".ids");
                auto d = diff_bf16(m.debug_engram_rows(li, ids), tget<float>(xref, "engram" + std::to_string(li) + ".rows"));
                show(("LM4 engram" + std::to_string(li) + " rows").c_str(), d);
                CHECK(d.ndiff == 0, "G8 LM4 decode engram%d: %zu values differ", li, d.ndiff);
            }
        }
        for (int l = 0; l < 3; ++l) {
            const std::string lk = "layer" + std::to_string(l);
            auto x = to_bf16(tget<float>(xref, lk + ".moe_in"));
            auto got = m.debug_moe(l, x);
            if (run == 0) {
                resident[l] = got;
                auto d = diff_bf16(got, tget<float>(xref, lk + ".moe_out"));
                auto dn = diff_bf16(got, tget<float>(nref, lk + ".ffn.out_last"));
                show((lk + " XeBit3 MoE vs XeBit3 ref").c_str(), d);
                show((lk + " XeBit3 MoE vs native ref").c_str(), dn);
                CHECK(d.rel < 1e-2, "G9 %s XeBit3 MoE rel %.3e", lk.c_str(), d.rel);
                CHECK(dn.rel > 10 * d.rel, "G9 %s format change not visible (native %.3e vs x3 %.3e)", lk.c_str(), dn.rel, d.rel);
            } else {
                auto d = diff_bf16(got, resident[l]);
                CHECK(d.ndiff == 0, "G10 %s tiered XeBit3 MoE differs from resident in %zu values", lk.c_str(), d.ndiff);
            }
        }
        if (run == 1) std::printf("  tiers: %s\n", m.tier_stats().c_str());
    }
    std::printf("\n");
}

// Part 4: pipeline stages on the XeBit3 + LM4 fixture (full forward: prefill 300 + decode 8). --pp 2 and --pp 3 run
// every stage on the same device (separate runtimes, host copies at each boundary), which exercises the whole stage
// hand-off without touching a second GPU.
//   G11 --pp 2 and --pp 3 logits equal --pp 1 bit for bit at every step; greedy tokens equal
//   G12 --pp 2 with a 16-slot VRAM pool per stage (host tier + checkpoint reads) equals --pp 1 bit for bit
//   G13 two stages cut before every layer 1..6 equal --pp 1 bit for bit (each shared-cache hand-off case)
static void part4_pipeline(int device, const std::string& kdir, const std::string& ref_dir) {
    std::printf("[part 4] pipeline stages (XeBit3 + LM4 fixture): --pp 1 vs --pp 2 vs --pp 3, prefill 300 + decode 8\n");
    const std::string xdir = ref_dir + "/mini_x3lm4";
    SafetensorsStore ref;
    ref.open_file(ref_dir + "/mini/mini_ref.safetensors");
    auto prompt = tget<int32_t>(ref, "prompt");
    const int D = 8;
    struct Run { std::vector<std::vector<float>> logits; std::vector<int> toks; };
    auto run = [&](int pp, int slots) {
        DeepseekV41PipelineOptions po;
        po.devices.assign((size_t)pp, device);
        po.pp = pp;
        po.model.kernel_dir = kdir;
        po.model.max_seq_len = 512;
        po.model.expert_vram_slots = slots;
        if (slots > 0) po.host_budget_bytes = 64ull << 20;
        DeepseekV41Pipeline p(xdir, po);
        std::printf("  --pp %d%s: %s\n", pp, slots > 0 ? " (16 VRAM slots/stage)" : "", p.describe().c_str());
        Run r;
        std::vector<float> lg;
        int t = p.forward(prompt, 0, &lg);
        r.logits.push_back(lg);
        r.toks.push_back(t);
        for (int s = 0; s < D; ++s) {
            t = p.forward({t}, (int)prompt.size() + s, &lg);
            r.logits.push_back(lg);
            r.toks.push_back(t);
        }
        if (slots > 0) std::printf("  tiers: %s\n", p.tier_stats().c_str());
        return r;
    };
    const Run r1 = run(1, -1);
    std::printf("  greedy --pp 1:");
    for (int t : r1.toks) std::printf(" %d", t);
    std::printf("\n");
    bool finite = true;
    for (float v : r1.logits[0]) finite &= std::isfinite(v);
    CHECK(finite, "G11 --pp 1 prefill logits must be finite");
    auto same = [&](const Run& r, const char* tag, const char* gate) {
        size_t nd = 0;
        for (size_t s = 0; s < r1.logits.size(); ++s)
            for (size_t i = 0; i < r1.logits[s].size(); ++i) nd += std::memcmp(&r.logits[s][i], &r1.logits[s][i], 4) != 0;
        std::printf("    %-28s logits differing %zu / %zu, tokens %s\n", tag, nd, r1.logits.size() * r1.logits[0].size(),
                    r.toks == r1.toks ? "equal" : "DIFFER");
        CHECK(nd == 0 && r.toks == r1.toks, "%s %s differs from --pp 1 (%zu logits)", gate, tag, nd);
    };
    same(run(2, -1), "--pp 2", "G11");
    same(run(3, -1), "--pp 3", "G11");
    same(run(2, 16), "--pp 2, 16 slots/stage", "G12");

    // G13: every possible two-stage cut (the planner picks only some): stages built by hand on one runtime each
    L0Runtime rt_a(device), rt_b(device);
    for (int cut = 1; cut < 7; ++cut) {
        DeepseekV41Options oa, ob;
        oa.kernel_dir = ob.kernel_dir = kdir;
        oa.max_seq_len = ob.max_seq_len = 512;
        oa.layer_end = cut;
        ob.layer_begin = cut;
        Run r;
        {
            DeepseekV41Model a(rt_a, xdir, oa), b(rt_b, xdir, ob);
            DsStageState io;
            std::vector<float> lg;
            a.forward_stage(prompt, 0, &io, nullptr);
            int t = b.forward_stage(prompt, 0, &io, &lg);
            r.logits.push_back(lg);
            r.toks.push_back(t);
            for (int st = 0; st < D; ++st) {
                a.forward_stage({t}, (int)prompt.size() + st, &io, nullptr);
                t = b.forward_stage({t}, (int)prompt.size() + st, &io, &lg);
                r.logits.push_back(lg);
                r.toks.push_back(t);
            }
        }
        same(r, ("cut before layer " + std::to_string(cut)).c_str(), "G13");
    }
    std::printf("\n");
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <kernel_dir> <ref_dir> [device_idx=0] [parts=1234]\n", argv[0]); return 2; }
    const std::string kdir = argv[1], ref_dir = argv[2];
    const int dev = argc > 3 ? std::atoi(argv[3]) : 0;
    const std::string parts = argc > 4 ? argv[4] : "12";
    try {
        if (parts.find('1') != std::string::npos) {
            L0Runtime rt(dev);
            std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
            ze_module_handle_t mod = rt.load_module(kdir, "deepseek_v41_ops");
            part1_components(rt, mod, ref_dir);
        }
        if (parts.find('2') != std::string::npos) part2_mini(dev, kdir, ref_dir);
        if (parts.find('3') != std::string::npos) part3_contracts(dev, kdir, ref_dir);
        if (parts.find('4') != std::string::npos) part4_pipeline(dev, kdir, ref_dir);
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
