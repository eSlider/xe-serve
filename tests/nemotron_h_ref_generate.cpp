// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU reference greedy generation for a NemotronH xebit4_mixed or exl3_mul1 checkpoint (no GPU). It runs the model one token at a
// time in double precision on the dequantized checkpoint weights and rounds to BF16 exactly where the GPU engine
// (src/nemotron_h_model.cpp) stores a BF16 buffer, so its token ids are the oracle for the engine's greedy ndiff.
// Block math: src/nemotron_h_ref.hpp (router: route_sigmoid_topk; XeBit4 / int8 decoding: src/nemotron_h_layout.hpp).
// exl3_mul1: the dense spine is unpacked to int8_had128 with the engine's function and signs (exl3_unpack_part_to_i8_had128),
// routed experts and lm_head run the native mul1 chain (A = fp16(H128(x * suh)), u = A^T T, y = svh * H128(u)), the
// router reads its F16 weight rounded to BF16. XE_REF_EXL3_EXACT=1 instead runs the dense spine on the exllamav3 weight
// W = diag(suh) H T H diag(svh) (BF16, exl3_unpack_matrix_bf16): the reference for the int8 unpack's own error.
// Prints the generated ids and, per step, the gap between the two largest logits (a small gap marks a step where
// FP32-vs-double rounding could legitimately flip the argmax).
//
//   cmake --build build --target nemotron_h_ref_generate
//   build/nemotron_h_ref_generate <model_dir> <prompt_ids.csv> <n_tokens> [threads=8] [last_logits.f32]
// The optional last argument writes the FP32 logits of the last step (same layout as xe-serve --dump-logits).
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "nemotron_h_config.hpp"
#include "nemotron_h_exl3.hpp"
#include "nemotron_h_layout.hpp"
#include "nemotron_h_ref.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace xe2;
namespace ref = xe2::nemotron_h_ref;

static int g_threads = 8;

static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
static double bf(double v) { return bf2f(f2bf((float)v)); }  // the value a BF16 GPU buffer holds

static void parallel_for(int n, const std::function<void(int, int)>& fn) {
    std::vector<std::thread> th;
    const int T = std::max(1, std::min(g_threads, n));
    for (int t = 0; t < T; ++t) th.emplace_back([&, t] { fn((int)((int64_t)n * t / T), (int)((int64_t)n * (t + 1) / T)); });
    for (auto& x : th) x.join();
}

using Vec = std::vector<double>;

// One dense EXL3 linear as the engine holds it (int8_had128 rows [Np, K] + scales) or, in exact mode, its BF16
// exllamav3 weight [Np, K].
struct DenseX3 {
    int K = 0, N = 0;
    std::vector<int8_t> q;
    std::vector<float> s;
    std::vector<uint16_t> w_bf16;
};

struct Model {
    NemotronHConfig c;
    SafetensorsStore st;
    std::map<int, std::vector<int8_t>> signs;
    bool x3 = false, x3_exact = false;
    std::map<std::string, DenseX3> dense;  // exl3: every dense linear
    std::vector<float> lm_T;               // exl3: lm_head trellis decoded once, [K, Np] (pre-Hadamard)
    const uint8_t* t(const std::string& n) const { return st.get(n).data; }
    double bfw(const std::string& n, size_t i) const { return bf2f(((const uint16_t*)t(n))[i]); }
};

// rmsnorm_bf16: out = bf16(x * rsqrt(mean(x^2) + eps) * w)
static Vec rmsnorm(const Model& m, const Vec& x, const std::string& w) {
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double r = 1.0 / std::sqrt(ss / (double)x.size() + m.c.norm_eps);
    Vec o(x.size());
    for (size_t i = 0; i < x.size(); ++i) o[i] = bf(x[i] * r * m.bfw(w, i));
    return o;
}

// qwen4_fwht128_bf16 over `rows` rows of width K.
static Vec fwht(const Model& m, const Vec& x, int K) {
    const std::vector<int8_t>& s = m.signs.at(K);
    Vec y(x.size());
    for (size_t r0 = 0; r0 < x.size(); r0 += (size_t)K) {
        for (int b = 0; b < K; b += 128) {
            double v[128];
            for (int i = 0; i < 128; ++i) v[i] = x[r0 + (size_t)b + i] * s[(size_t)b + i];
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) { const double a = v[j], c = v[j + h]; v[j] = a + c; v[j + h] = a - c; }
            for (int i = 0; i < 128; ++i) y[r0 + (size_t)b + i] = bf(v[i] / std::sqrt(128.0));
        }
    }
    return y;
}

// int8_had128 linear on a rotated input: y[n] = bf16(i8_scale[n] * sum_k x[k] * i8_weight[n][k]).
static Vec i8lin(const Model& m, const std::string& name, const Vec& xr) {
    auto x3 = m.dense.find(name);
    if (x3 != m.dense.end()) {
        const DenseX3& d = x3->second;
        Vec y((size_t)d.N);
        parallel_for(d.N, [&](int a, int b) {
            for (int n = a; n < b; ++n) {
                double acc = 0.0;
                const int8_t* row = d.q.data() + (size_t)n * d.K;
                for (int k = 0; k < d.K; ++k) acc += xr[(size_t)k] * row[k];
                y[(size_t)n] = bf(acc * d.s[(size_t)n]);
            }
        });
        return y;
    }
    const TensorView& w = m.st.get(name + ".i8_weight");
    const int N = (int)w.shape[0], K = (int)w.shape[1];
    const int8_t* W = (const int8_t*)w.data;
    const float* sc = (const float*)m.t(name + ".i8_scale");
    Vec y((size_t)N);
    parallel_for(N, [&](int a, int b) {
        for (int n = a; n < b; ++n) {
            double acc = 0.0;
            const int8_t* row = W + (size_t)n * K;
            for (int k = 0; k < K; ++k) acc += xr[(size_t)k] * row[k];
            y[(size_t)n] = bf(acc * sc[n]);
        }
    });
    return y;
}

// A dense linear on an unrotated BF16 input: int8_had128 on H128(x * signs), or (exl3 exact mode) the BF16 weight.
static Vec dlin(const Model& m, const std::string& name, const Vec& x, int K) {
    if (m.x3_exact) {
        const DenseX3& d = m.dense.at(name);
        Vec y((size_t)d.N);
        parallel_for(d.N, [&](int a, int b) {
            for (int n = a; n < b; ++n) {
                double acc = 0.0;
                const uint16_t* row = d.w_bf16.data() + (size_t)n * d.K;
                for (int k = 0; k < d.K; ++k) acc += x[(size_t)k] * bf2f(row[k]);
                y[(size_t)n] = bf(acc);
            }
        });
        return y;
    }
    return i8lin(m, name, fwht(m, x, K));
}

// The native mul1 chain of exl3_input_had128_bf16 + exl3_mul1_*_dec on a decoded trellis T [K, Np]: A = fp16(H128(x *
// suh)), u = A^T T, y = svh * H128(u) (FP32-equivalent value, not rounded).
static Vec x3chain(const std::vector<float>& T, const uint16_t* suh, const uint16_t* svh, int K, int Np, const Vec& x,
                   bool par) {
    std::vector<double> A((size_t)K);
    for (int b = 0; b < K; b += 128) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = (float)(x[(size_t)(b + i)] * exl3_f16_to_f32(suh[b + i]));
        exl3_fwht_inplace(v, 128);  // normalized: H128 = Sylvester / sqrt(128)
        for (int i = 0; i < 128; ++i) A[(size_t)(b + i)] = exl3_f16_to_f32(exl3_f32_to_f16(v[i]));
    }
    Vec u((size_t)Np, 0.0);
    auto mac = [&](int a, int b) {  // a, b multiples of 128
        for (int k = 0; k < K; ++k) {
            const float* row = T.data() + (size_t)k * Np;
            for (int n = a; n < b; ++n) u[(size_t)n] += A[(size_t)k] * row[n];
        }
        for (int n0 = a; n0 < b; n0 += 128) {
            double* v = u.data() + n0;
            for (int h = 1; h < 128; h <<= 1)
                for (int i = 0; i < 128; i += 2 * h)
                    for (int j = i; j < i + h; ++j) { const double p = v[j], q = v[j + h]; v[j] = p + q; v[j + h] = p - q; }
            for (int j = 0; j < 128; ++j) v[j] = v[j] / std::sqrt(128.0) * exl3_f16_to_f32(svh[n0 + j]);
        }
    };
    if (par) {
        parallel_for(Np / 128, [&](int a, int b) { mac(a * 128, b * 128); });
    } else {
        mac(0, Np);
    }
    return u;
}

// One routed EXL3 expert projection, decoded from its own trellis.
static Vec x3expert(const Model& m, const std::string& name, const Vec& x) {
    const TensorView& t = m.st.get(name + ".trellis");
    const int K = (int)t.shape[0] * 16, Np = (int)t.shape[1] * 16;
    std::vector<float> T;
    exl3_decode_raw_trellis_to_T((const uint16_t*)t.data, K, Np, m.c.exl3_bits2.at(name), T);
    return x3chain(T, (const uint16_t*)m.t(name + ".suh"), (const uint16_t*)m.t(name + ".svh"), K, Np, x, false);
}

// One stacked XeBit4 expert matrix: t[n] = d_row[n] * sum_k x[k] * u * q (FP32-equivalent value, not rounded).
static Vec x4lin(const Model& m, const std::string& pfx, int e, const Vec& x) {
    const TensorView& q = m.st.get(pfx + ".q_pack");
    const int K = (int)q.shape[1] * 8, N = (int)q.shape[2];
    const uint32_t* Q = (const uint32_t*)q.data + (size_t)e * (K / 8) * N;
    const uint16_t* U = (const uint16_t*)m.t(pfx + ".u_pack") + (size_t)e * (K / 64) * N;
    const float* Dr = (const float*)m.t(pfx + ".d_row") + (size_t)e * N;
    Vec y((size_t)N);
    parallel_for(N, [&](int a, int b) {
        for (int n = a; n < b; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                // xebit4_weight(...) / d_row: the integer u * (nib - 8), exact
                static constexpr int kShift[8] = {0, 8, 16, 24, 4, 12, 20, 28};
                const int nib = (int)((Q[(size_t)(k / 8) * N + n] >> kShift[k % 8]) & 0xFu) - 8;
                const int uu = (int)((U[(size_t)(k / 64) * N + n] >> (4 * ((k / 16) % 4))) & 0xFu) + 1;
                acc += x[(size_t)k] * (nib * uu);
            }
            y[(size_t)n] = acc * Dr[n];
        }
    });
    return y;
}

struct State {
    std::map<int, Vec> conv, ssm;           // per Mamba layer: conv history [(K-1) * CD] (BF16 values), SSM [H*P*N]
    std::map<int, std::vector<Vec>> k, v;   // per attention layer: per position [Hkv * D]
};

static Vec mamba(const Model& m, int l, const Vec& xn, State& s) {
    const NemotronHConfig& c = m.c;
    const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
    const int I = c.mamba_inner(), CD = c.mamba_conv_dim(), H = c.mamba_num_heads, P = c.mamba_head_dim, G = c.mamba_n_groups,
              N = c.ssm_state_size, Kc = c.conv_kernel;
    const Vec zx = dlin(m, p + "in_proj", xn, c.hidden_size);
    Vec& hist = s.conv[l];
    if (hist.empty()) hist.assign((size_t)(Kc - 1) * CD, 0.0);
    Vec co((size_t)CD);
    for (int ch = 0; ch < CD; ++ch) {
        double acc = m.bfw(p + "conv1d.bias", (size_t)ch);
        for (int j = 0; j < Kc - 1; ++j) acc += m.bfw(p + "conv1d.weight", (size_t)ch * Kc + j) * hist[(size_t)j * CD + ch];
        acc += m.bfw(p + "conv1d.weight", (size_t)ch * Kc + Kc - 1) * zx[(size_t)I + ch];
        co[(size_t)ch] = bf(ref::silu(acc));
    }
    for (int ch = 0; ch < CD; ++ch) {
        for (int j = 0; j < Kc - 2; ++j) hist[(size_t)j * CD + ch] = hist[(size_t)(j + 1) * CD + ch];
        hist[(size_t)(Kc - 2) * CD + ch] = zx[(size_t)I + ch];
    }
    Vec& h = s.ssm[l];
    if (h.empty()) h.assign((size_t)H * P * N, 0.0);
    Vec y((size_t)I);
    for (int hh = 0; hh < H; ++hh) {
        double dt = ref::softplus(zx[(size_t)I + CD + hh] + m.bfw(p + "dt_bias", (size_t)hh));
        dt = std::min(std::max(dt, (double)c.time_step_limit_min), (double)c.time_step_limit_max);
        const double dA = std::exp(dt * -std::exp(m.bfw(p + "A_log", (size_t)hh)));
        const int g = hh / (H / G);
        for (int pp = 0; pp < P; ++pp) {
            const double xv = co[(size_t)hh * P + pp];
            double acc = 0.0;
            for (int n = 0; n < N; ++n) {
                double& sn = h[((size_t)hh * P + pp) * N + n];
                sn = (double)(float)(sn * dA + dt * xv * co[(size_t)I + g * N + n]);  // the GPU state is FP32
                acc += sn * co[(size_t)I + G * N + g * N + n];
            }
            y[(size_t)hh * P + pp] = bf(acc + m.bfw(p + "D", (size_t)hh) * xv);
        }
    }
    const int GS = I / G;
    Vec gn((size_t)I);
    for (int g0 = 0; g0 < I; g0 += GS) {
        double ss = 0.0;
        Vec gv((size_t)GS);
        for (int i = 0; i < GS; ++i) { gv[(size_t)i] = y[(size_t)g0 + i] * ref::silu(zx[(size_t)g0 + i]); ss += gv[(size_t)i] * gv[(size_t)i]; }
        const double r = 1.0 / std::sqrt(ss / GS + c.norm_eps);
        for (int i = 0; i < GS; ++i) gn[(size_t)g0 + i] = bf(gv[(size_t)i] * r * m.bfw(p + "norm.weight", (size_t)g0 + i));
    }
    return dlin(m, p + "out_proj", gn, I);
}

static Vec attention(const Model& m, int l, const Vec& xn, State& s) {
    const NemotronHConfig& c = m.c;
    const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
    const int Hq = c.num_heads, Hkv = c.num_kv_heads, D = c.head_dim, QD = c.q_dim(), KD = c.kv_dim();
    const Vec q = dlin(m, p + "q_proj", xn, c.hidden_size), k = dlin(m, p + "k_proj", xn, c.hidden_size),
              v = dlin(m, p + "v_proj", xn, c.hidden_size);
    (void)QD; (void)KD;
    s.k[l].push_back(k);
    s.v[l].push_back(v);
    const auto& K = s.k[l];
    const auto& V = s.v[l];
    const double scale = 1.0 / std::sqrt((double)D);
    Vec o((size_t)Hq * D);
    for (int h = 0; h < Hq; ++h) {
        const int kh = h / (Hq / Hkv);
        Vec sc(K.size());
        double mx = -1e300;
        for (size_t t = 0; t < K.size(); ++t) {
            double d = 0.0;
            for (int i = 0; i < D; ++i) d += q[(size_t)h * D + i] * K[t][(size_t)kh * D + i];
            sc[t] = d * scale;
            mx = std::max(mx, sc[t]);
        }
        double sum = 0.0;
        for (double& x : sc) { x = std::exp(x - mx); sum += x; }
        for (int i = 0; i < D; ++i) {
            double acc = 0.0;
            for (size_t t = 0; t < K.size(); ++t) acc += sc[t] * V[t][(size_t)kh * D + i];
            o[(size_t)h * D + i] = bf(acc / sum);
        }
    }
    return dlin(m, p + "o_proj", o, c.q_dim());
}

static Vec moe(const Model& m, int l, const Vec& xn) {
    const NemotronHConfig& c = m.c;
    const std::string p = "backbone.layers." + std::to_string(l) + ".mixer.";
    const int H = c.hidden_size, E = c.n_routed_experts, Ie = c.moe_intermediate_size, Kp = c.routed_down_k_pad;
    std::vector<float> logits((size_t)E);
    std::vector<float> bias((size_t)E);
    if (m.x3) {  // F16 router weight read as BF16, F16 bias as FP32 (the engine's conversion at load)
        const uint16_t* gw = (const uint16_t*)m.t(p + "gate.weight");
        std::vector<uint16_t> gb((size_t)E * H);
        (void)nh_exl3_f16_to_bf16(gw, gb.size(), gb.data());
        for (int e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int i = 0; i < H; ++i) acc += xn[(size_t)i] * bf2f(gb[(size_t)e * H + i]);
            logits[(size_t)e] = (float)acc;
            bias[(size_t)e] = exl3_f16_to_f32(((const uint16_t*)m.t(p + "gate.e_score_correction_bias"))[e]);
        }
    } else {
        for (int e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int i = 0; i < H; ++i) acc += xn[(size_t)i] * m.bfw(p + "gate.weight", (size_t)e * H + i);
            logits[(size_t)e] = (float)acc;
        }
        std::memcpy(bias.data(), m.t(p + "gate.e_score_correction_bias"), (size_t)E * 4);
    }
    const ref::RouterChoice rc = ref::route_sigmoid_topk(logits.data(), bias.data(), E, c.top_k, c.norm_topk_prob,
                                                         c.routed_scaling_factor);
    Vec sa = dlin(m, p + "shared_experts.up_proj", xn, H);
    for (double& v : sa) v = bf(ref::relu2(v));
    const Vec sh = dlin(m, p + "shared_experts.down_proj", sa, c.shared_intermediate_size);
    Vec acc((size_t)H, 0.0);
    if (m.x3) {
        // Routed relu2 experts on the native trellis: up (BF16 out), relu2 (BF16), down over the padded width (the
        // padded inputs are exactly 0), BF16 out, then the FP32 weighted sum plus the shared expert.
        const int TK = (int)rc.experts.size();
        std::vector<Vec> dn((size_t)TK);
        parallel_for(TK, [&](int a, int b) {
            for (int k = a; k < b; ++k) {
                const std::string ep = p + "experts." + std::to_string(rc.experts[(size_t)k]) + ".";
                const Vec u = x3expert(m, ep + "up_proj", xn);
                Vec av((size_t)Kp, 0.0);
                for (int i = 0; i < Ie; ++i) av[(size_t)i] = bf(ref::relu2(bf(u[(size_t)i])));
                dn[(size_t)k] = x3expert(m, ep + "down_proj", av);
            }
        });
        for (int n = 0; n < H; ++n) {
            float f = 0.0f;
            for (int k = 0; k < TK; ++k) f = std::fma(rc.weights[(size_t)k], (float)bf(dn[(size_t)k][(size_t)n]), f);
            f = std::fma(1.0f, (float)sh[(size_t)n], f);
            acc[(size_t)n] = f;
        }
        Vec out((size_t)H);
        for (int n = 0; n < H; ++n) out[(size_t)n] = bf(acc[(size_t)n]);
        return out;
    }
    const Vec xr = fwht(m, xn, H);
    for (size_t k = 0; k < rc.experts.size(); ++k) {
        const int e = rc.experts[k];
        const Vec u = x4lin(m, p + "experts.up_proj", e, xr);
        Vec a((size_t)Kp, 0.0);
        for (int i = 0; i < Ie; ++i) a[(size_t)i] = bf(ref::relu2(u[(size_t)i]));
        const Vec dn = x4lin(m, p + "experts.down_proj", e, fwht(m, a, Kp));
        for (int n = 0; n < H; ++n) acc[(size_t)n] += bf(dn[(size_t)n]) * (double)rc.weights[k];
    }
    Vec out((size_t)H);
    for (int n = 0; n < H; ++n) out[(size_t)n] = bf(acc[(size_t)n] + sh[(size_t)n]);
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s <model_dir> <prompt_ids.csv> <n_tokens> [threads] [last_logits.f32]\n", argv[0]); return 2; }
    const std::string dir = argv[1];
    const int n_gen = std::atoi(argv[3]);
    if (argc > 4) g_threads = std::atoi(argv[4]);
    Model m;
    {
        std::ifstream in(dir + "/config.json");
        m.c = parse_nemotron_h_config(JsonParser::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>())));
    }
    m.x3 = m.c.quant == NemotronHQuant::Exl3Mul1;
    if (m.c.quant != NemotronHQuant::XeBit4Mixed && !m.x3) { std::fprintf(stderr, "only xebit4_mixed or exl3_mul1\n"); return 2; }
    if (m.x3) {
        nemotron_h_attach_exl3(m.c, Exl3Config::load_dir(dir));
        const char* ex = std::getenv("XE_REF_EXL3_EXACT");
        m.x3_exact = ex != nullptr && std::string(ex) == "1";
    }
    m.st.open_dir(dir);
    {
        std::map<std::string, NemotronHTensorInfo> inv;
        for (const auto& kv : m.st.tensors()) inv[kv.first] = {kv.second.dtype, kv.second.shape};
        (void)validate_nemotron_h_tensors(m.c, inv);
    }
    for (const auto& kv : m.c.hadamard_sign_sha256) m.signs[kv.first] = make_hadamard_signs(kv.first, 101, kv.second, true);
    if (m.x3) {
        for (int k : {m.c.hidden_size, m.c.mamba_inner(), m.c.q_dim(), m.c.shared_intermediate_size}) {
            m.signs[k] = make_hadamard_signs(k, 101, "", false);  // the engine's signs for EXL3 (load())
        }
        for (const NhExl3Linear& lin : nemotron_h_exl3_linears(m.c)) {
            const TensorView& t = m.st.get(lin.name + ".trellis");
            const int K = (int)t.shape[0] * 16, Np = (int)t.shape[1] * 16, b2 = m.c.exl3_bits2.at(lin.name);
            nemotron_h_exl3_check_mul1(lin.name, m.t(lin.name + ".mul1"), m.st.get(lin.name + ".mul1").nbytes);
            const uint16_t* raw = (const uint16_t*)t.data;
            std::vector<uint16_t> svh((const uint16_t*)m.t(lin.name + ".svh"), (const uint16_t*)m.t(lin.name + ".svh") + Np);
            if (lin.role == NhExl3Role::LmHead) {
                exl3_decode_raw_trellis_to_T(raw, K, Np, b2, m.lm_T);
                continue;
            }
            if (lin.role != NhExl3Role::Dense) continue;
            nh_exl3_zero_pad_svh(svh.data(), lin.N, Np);
            DenseX3& d = m.dense[lin.name];
            d.K = K;
            d.N = Np;
            if (m.x3_exact) {
                d.w_bf16 = exl3_unpack_matrix_bf16(raw, (const uint16_t*)m.t(lin.name + ".suh"), svh.data(), K, Np, b2);
            } else {
                d.q.resize((size_t)Np * K);
                d.s.resize((size_t)Np);
                exl3_unpack_part_to_i8_had128(raw, (const uint16_t*)m.t(lin.name + ".suh"), svh.data(), m.signs.at(K).data(), K,
                                              Np, b2, d.q.data(), d.s.data(), g_threads);
            }
        }
        std::fprintf(stderr, "[ref] exl3 mul1: %zu dense linears %s, lm_head trellis decoded\n", m.dense.size(),
                     m.x3_exact ? "as exact BF16 weights" : "unpacked to int8_had128");
    }
    std::vector<int> prompt;
    {
        std::ifstream in(argv[2]);
        std::string tok;
        while (std::getline(in, tok, ',')) if (!tok.empty()) prompt.push_back(std::stoi(tok));
    }
    const int H = m.c.hidden_size, V = m.c.vocab_size;
    State s;
    std::vector<int> seq = prompt, gen;
    std::vector<double> gaps;
    for (size_t pos = 0; gen.size() < (size_t)n_gen; ++pos) {
        const int tok = seq[pos];
        Vec hidden((size_t)H);
        for (int i = 0; i < H; ++i) hidden[(size_t)i] = m.bfw("backbone.embeddings.weight", (size_t)tok * H + i);
        Vec delta;
        for (int l = 0; l < m.c.num_layers; ++l) {
            if (l > 0) for (int i = 0; i < H; ++i) hidden[(size_t)i] = bf(hidden[(size_t)i] + delta[(size_t)i]);
            const Vec xn = rmsnorm(m, hidden, "backbone.layers." + std::to_string(l) + ".norm.weight");
            switch (m.c.layers[(size_t)l]) {
            case NemotronHLayer::Mamba: delta = mamba(m, l, xn, s); break;
            case NemotronHLayer::Attention: delta = attention(m, l, xn, s); break;
            case NemotronHLayer::Moe: delta = moe(m, l, xn); break;
            }
        }
        if (pos + 1 < seq.size()) continue;  // prompt token: only the state matters
        for (int i = 0; i < H; ++i) hidden[(size_t)i] = bf(hidden[(size_t)i] + delta[(size_t)i]);
        const Vec xn = rmsnorm(m, hidden, "backbone.norm_f.weight");
        std::vector<double> logit((size_t)V);
        if (m.x3) {
            const TensorView& t = m.st.get("lm_head.trellis");
            const Vec y = x3chain(m.lm_T, (const uint16_t*)m.t("lm_head.suh"), (const uint16_t*)m.t("lm_head.svh"), H,
                                  (int)t.shape[1] * 16, xn, true);
            for (int v = 0; v < V; ++v) logit[(size_t)v] = (float)y[(size_t)v];  // FP32 logits
        }
        const uint16_t* W = m.x3 ? nullptr : (const uint16_t*)m.t("lm_head.weight");
        if (!m.x3) parallel_for(V, [&](int a, int b) {
            for (int v = a; v < b; ++v) {
                double acc = 0.0;
                for (int i = 0; i < H; ++i) acc += xn[(size_t)i] * bf2f(W[(size_t)v * H + i]);
                logit[(size_t)v] = acc;
            }
        });
        int best = 0;
        for (int v = 1; v < V; ++v) if (logit[(size_t)v] > logit[(size_t)best]) best = v;
        double second = -1e300;
        for (int v = 0; v < V; ++v) if (v != best) second = std::max(second, logit[(size_t)v]);
        gen.push_back(best);
        gaps.push_back(logit[(size_t)best] - second);
        seq.push_back(best);
        std::fprintf(stderr, "step %zu: %d (gap %.4f)\n", gen.size(), best, gaps.back());
        if (argc > 5 && gen.size() == (size_t)n_gen) {
            std::vector<float> f(logit.begin(), logit.end());
            std::ofstream(argv[5], std::ios::binary).write((const char*)f.data(), (std::streamsize)(f.size() * 4));
        }
    }
    std::printf("[ref tokens]");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n[ref top1-top2 gap]");
    for (double g : gaps) std::printf(" %.3f", g);
    std::printf("\n");
    return 0;
}
