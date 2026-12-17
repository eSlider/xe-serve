// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only bit-exactness check for the DG2 qwen4_hc_comb_norm_inj_bf16 fast path
// (kernels/qwen4_ops.cl q4_hc_comb_inj_slots):
//   OLD: load all NT tokens' hv/pv/inj up front, keep hv/pv arrays live across both
//        barriers, and keep iv[4] live through phase 3.
//   NEW (DG2): stream one token at a time in phase 1, keep only token 0's post-combine
//        uint4 in a register, re-read later tokens' state rows in phase 3, and compute
//        the inject dots with only the current row live.
// Every arithmetic expression, FMA/reduce order, subgroup reduce, SLM layout/order,
// BF16 rounding and partial_inj order matches the original kernel. This test models
// the workgroup (nblk = H/128 subgroups of 16 lanes) and compares the full outputs
// (hc_state, hc_normed, partial_inj) bit for bit over H, M/launch modes and flags.
//
// Build and run from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off
//       tests/test_hc_comb_norm_inj_cpu.cpp -o /tmp/test_hc_comb_norm_inj_cpu
//   /tmp/test_hc_comb_norm_inj_cpu
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        if (g_fail <= 20) std::printf("[FAIL] %s\n", what);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

float sg_reduce(const std::array<float, 16>& v) {
    std::array<float, 16> t = v;
    for (int s = 8; s >= 1; s >>= 1)
        for (int l = 0; l < s; ++l) t[l] = t[l] + t[l + s];
    return t[0];
}

using Vec8 = std::array<uint16_t, 8>;

void unpack8(const Vec8& u, float* v) {
    for (int j = 0; j < 8; ++j) v[j] = bf16_to_f32(u[j]);
}
Vec8 pack8(const float* v) {
    Vec8 r{};
    for (int j = 0; j < 8; ++j) r[j] = f32_to_bf16(v[j]);
    return r;
}

struct Buffers {
    int M = 0, H = 0;
    std::vector<uint16_t> state;      // [M, 4*H]
    std::vector<uint16_t> prev_blk;   // [M, H]
    std::vector<float> prev_inj;      // [M, 4]
    std::vector<uint16_t> norm_w;     // [4*H]
    std::vector<uint16_t> w_inj;      // [4, 4*H]
    float eps = 1e-6f;
};

struct Outputs {
    std::vector<uint16_t> norm;
    std::vector<uint16_t> state;
    std::vector<float> part;
};

bool same_f32bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x != y) return false;
    }
    return true;
}

constexpr uint32_t kSentinelBits = 0xA5A5A5A5u;
std::vector<float> sentinel_part(int M) {
    std::vector<float> v((size_t)M * 16);
    const float f = std::bit_cast<float>(kSentinelBits);
    std::fill(v.begin(), v.end(), f);
    return v;
}

// One q4_hc_comb_inj_slots call for stream s starting at token m_base (NT consecutive tokens).
void sim_slots(bool old_order, const Buffers& in, int m_base, int s, int NT, int has_prev, int has_inj,
               Outputs& out) {
    const int H = in.H;
    const int nthr = H / 8;
    const int nblk = nthr / 16;

    std::vector<std::array<float, 32>> sg_sq(NT);
    std::vector<std::array<std::array<float, 32>, 4>> sg_inj(NT);
    for (int t = 0; t < NT; ++t) {
        sg_sq[t].fill(0.0f);
        for (int k = 0; k < 4; ++k) sg_inj[t][k].fill(0.0f);
    }
    std::vector<Vec8> held((size_t)NT * nthr);  // OLD: hv[t] live across the barriers
    std::vector<Vec8> hv0(nthr);                // NEW: token 0 kept across the barriers
    std::vector<float> sums(nthr);
    std::vector<float> dots((size_t)4 * nthr);

    // Phase 1: optional residual combine + sum-of-squares + subgroup reduce -> SLM.
    for (int t = 0; t < NT; ++t) {
        const int tok = m_base + t;
        const long row = (long)tok * (4 * H) + (long)s * H;
        const long prow = (long)tok * H;
        for (int lid = 0; lid < nthr; ++lid) {
            Vec8 hv{};
            for (int j = 0; j < 8; ++j) hv[j] = out.state[(size_t)(row + lid * 8 + j)];
            float x[8];
            unpack8(hv, x);
            if (has_prev) {
                Vec8 pv{};
                for (int j = 0; j < 8; ++j) pv[j] = in.prev_blk[(size_t)(prow + lid * 8 + j)];
                float p[8];
                unpack8(pv, p);
                const float inj = in.prev_inj[(size_t)tok * 4 + s];
                for (int j = 0; j < 8; ++j) x[j] = std::fma(p[j], inj, x[j]);
                hv = pack8(x);
                for (int j = 0; j < 8; ++j) out.state[(size_t)(row + lid * 8 + j)] = hv[j];
                unpack8(hv, x);
            }
            if (old_order) {
                held[(size_t)t * nthr + lid] = hv;
            } else if (t == 0) {
                hv0[lid] = hv;
            }
            float sum_sq = 0.0f;
            for (int j = 0; j < 8; ++j) sum_sq = std::fma(x[j], x[j], sum_sq);
            sums[lid] = sum_sq;
        }
        for (int sg = 0; sg < nblk; ++sg) {
            std::array<float, 16> lanes{};
            for (int l = 0; l < 16; ++l) lanes[l] = sums[sg * 16 + l];
            sg_sq[t][sg] = sg_reduce(lanes);
        }
    }

    // Phase 2 (after barrier): one subgroup per token folds and writes rsqrt to SLM.
    for (int t = 0; t < NT; ++t) {
        if (t < nblk) {
            std::array<float, 16> lanes{};
            for (int l = 0; l < 16; ++l) lanes[l] = (l < nblk) ? sg_sq[t][l] : 0.0f;
            float sum = sg_reduce(lanes);
            if (nblk > 16) {
                std::array<float, 16> lanes2{};
                for (int l = 0; l < 16; ++l) lanes2[l] = (16 + l < nblk) ? sg_sq[t][16 + l] : 0.0f;
                sum += sg_reduce(lanes2);
            }
            sg_sq[t][0] = 1.0f / std::sqrt(sum / (float)H + in.eps);
        }
    }

    // Phase 3 (after barrier): normalize + store BF16 + four inject dots per token.
    for (int t = 0; t < NT; ++t) {
        const int tok = m_base + t;
        const long row = (long)tok * (4 * H) + (long)s * H;
        const float inv_r = sg_sq[t][0];
        for (int lid = 0; lid < nthr; ++lid) {
            Vec8 hv{};
            if (old_order) {
                hv = held[(size_t)t * nthr + lid];
            } else if (t == 0) {
                hv = hv0[lid];
            } else {
                for (int j = 0; j < 8; ++j) hv[j] = out.state[(size_t)(row + lid * 8 + j)];
            }
            float x[8], w[8], nv[8];
            unpack8(hv, x);
            Vec8 wv{};
            for (int j = 0; j < 8; ++j) wv[j] = in.norm_w[(size_t)s * H + lid * 8 + j];
            unpack8(wv, w);
            for (int j = 0; j < 8; ++j) nv[j] = (x[j] * inv_r) * (1.0f + w[j]);
            const Vec8 on = pack8(nv);
            for (int j = 0; j < 8; ++j) out.norm[(size_t)(row + lid * 8 + j)] = on[j];
            if (has_inj) {
                for (int k = 0; k < 4; ++k) {
                    Vec8 iv{};
                    const long wrow = (long)k * (4L * H) + (long)s * H;
                    for (int j = 0; j < 8; ++j) iv[j] = in.w_inj[(size_t)(wrow + lid * 8 + j)];
                    float q[8];
                    unpack8(iv, q);
                    float a = std::fma(nv[0], q[0], 0.0f);
                    for (int j = 1; j < 8; ++j) a = std::fma(nv[j], q[j], a);
                    dots[(size_t)k * nthr + lid] = a;
                }
            }
        }
        if (has_inj) {
            for (int k = 0; k < 4; ++k) {
                for (int sg = 0; sg < nblk; ++sg) {
                    std::array<float, 16> lanes{};
                    for (int l = 0; l < 16; ++l) lanes[l] = dots[(size_t)k * nthr + sg * 16 + l];
                    sg_inj[t][k][sg] = sg_reduce(lanes);
                }
            }
        }
    }

    // Phase 4 (after barrier): four subgroups fold the partial inject dots.
    if (has_inj) {
        for (int t = 0; t < NT; ++t) {
            const int tok = m_base + t;
            for (int k = 0; k < 4 && k < nblk; ++k) {
                std::array<float, 16> lanes{};
                for (int l = 0; l < 16; ++l) lanes[l] = (l < nblk) ? sg_inj[t][k][l] : 0.0f;
                float sum = sg_reduce(lanes);
                if (nblk > 16) {
                    std::array<float, 16> lanes2{};
                    for (int l = 0; l < 16; ++l) lanes2[l] = (16 + l < nblk) ? sg_inj[t][k][16 + l] : 0.0f;
                    sum += sg_reduce(lanes2);
                }
                out.part[(size_t)tok * 16 + s * 4 + k] = sum;
            }
        }
    }
}

Outputs run_kernel_sim(bool old_order, const Buffers& in, int mode, int has_prev, int has_inj) {
    const int M = in.M;
    const int H = in.H;
    Outputs out;
    out.state = in.state;
    out.norm.assign((size_t)M * 4 * H, 0xAAAAu);
    out.part = sentinel_part(M);
    const int ngroups = (mode == 0) ? M : (M + 3) / 4;
    const int tpw = (M > ngroups) ? 4 : 1;
    for (int g1 = 0; g1 < ngroups; ++g1) {
        const int m = g1 * tpw;
        for (int s = 0; s < 4; ++s) {
            if (tpw == 4 && m + 4 <= M) {
                sim_slots(old_order, in, m, s, 4, has_prev, has_inj, out);
            } else {
                const int nt = std::min(tpw, M - m);
                for (int t = 0; t < nt; ++t)
                    sim_slots(old_order, in, m + t, s, 1, has_prev, has_inj, out);
            }
        }
    }
    return out;
}

Buffers make_inputs(int M, int H, int variant, std::mt19937& rng) {
    Buffers b;
    b.M = M;
    b.H = H;
    b.state.resize((size_t)M * 4 * H);
    b.prev_blk.resize((size_t)M * H);
    b.prev_inj.resize((size_t)M * 4);
    b.norm_w.resize((size_t)4 * H);
    b.w_inj.resize((size_t)4 * 4 * H);
    b.eps = 1e-6f;
    std::uniform_real_distribution<float> uf(-1.5f, 1.5f);
    const auto gen = [&](size_t n, std::vector<uint16_t>& dst, int pat) {
        for (size_t i = 0; i < n; ++i) {
            float v;
            if (variant == 0) v = uf(rng);
            else if (variant == 1) v = ((i + pat) & 1) ? 0.0f : -0.0f;
            else v = ((i + pat) % 3 == 0) ? 1.0f : (((i + pat) % 3 == 1) ? -0.5f : 0.25f);
            dst[i] = f32_to_bf16(v);
        }
    };
    gen(b.state.size(), b.state, 0);
    gen(b.prev_blk.size(), b.prev_blk, 1);
    gen(b.norm_w.size(), b.norm_w, 2);
    gen(b.w_inj.size(), b.w_inj, 3);
    for (size_t i = 0; i < b.prev_inj.size(); ++i) {
        if (variant == 0) b.prev_inj[i] = 0.5f + 1.5f * uf(rng);
        else if (variant == 1) b.prev_inj[i] = (i & 1) ? -0.0f : 0.0f;
        else b.prev_inj[i] = (i & 1) ? 1.5f : -0.75f;
    }
    return b;
}

} // namespace

int main() {
    std::mt19937 rng(0x5EED1u);
    const int shapes[] = {512, 1024, 2048, 2176, 2560, 3200, 4096};
    const int ms[] = {1, 3, 4, 5};
    int case_idx = 0;
    for (int H : shapes) {
        for (int M : ms) {
            for (int has_prev = 0; has_prev <= 1; ++has_prev) {
                for (int has_inj = 0; has_inj <= 1; ++has_inj) {
                    for (int mode = 0; mode <= 1; ++mode) {
                        const int variant = case_idx % 3;
                        Buffers in = make_inputs(M, H, variant, rng);
                        const Outputs oa = run_kernel_sim(true, in, mode, has_prev, has_inj);
                        const Outputs ob = run_kernel_sim(false, in, mode, has_prev, has_inj);
                        bool ok = (oa.state == ob.state) && (oa.norm == ob.norm) && same_f32bits(oa.part, ob.part);
                        if (!has_prev) ok = ok && (oa.state == in.state);
                        if (!has_inj) ok = ok && same_f32bits(oa.part, sentinel_part(M));
                        if (!ok) {
                            std::printf("[FAIL] H=%d M=%d mode=%d prev=%d inj=%d variant=%d state=%d norm=%d part=%d\n",
                                        H, M, mode, has_prev, has_inj, variant, (int)(oa.state == ob.state),
                                        (int)(oa.norm == ob.norm), (int)same_f32bits(oa.part, ob.part));
                        }
                        check(ok, "DG2 streamed q4_hc_comb_inj_slots matches original bits");
                        ++case_idx;
                    }
                }
            }
        }
    }
    std::printf("%s (%d passed, %d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
