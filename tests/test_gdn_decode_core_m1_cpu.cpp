// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU-only bit-exactness check for the DG2 qwen4_gdn_decode_core_m1 restructure:
//   1. Phase 2+3 processes the four S rows one at a time (row read -> decay -> dot ->
//      reduce -> fma -> dot -> reduce -> BF16 output -> optional commit) instead of
//      keeping all four rows live. The arithmetic per row, including q4_dot8 add order
//      and the 16-lane subgroup reduction order, is unchanged.
//   2. Phase 4 computes the gated BF16 value once, then branches only on the optional
//      sign multiply + FWHT-128. The old duplicated branches produced the same bits.
//
// The emulator keeps the kernel's 16-lane layout: lane l component j is column
// j*16+l for q/k/v/z/o, and intel_sub_group_block_read8/block_write8 map lane l
// component j to row element j*16+l. It compares old and new orderings bit for bit
// on random and edge-value inputs.
//
// Build and run from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off
//       tests/test_gdn_decode_core_m1_cpu.cpp -o /tmp/test_gdn_decode_core_m1_cpu
//   /tmp/test_gdn_decode_core_m1_cpu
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

// Same rounding as kernels/qwen4_ops.cl f32_to_bf16 (intel_convert_bfloat16_as_ushort).
uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

float q4_dot8(const std::array<float, 8>& a, const std::array<float, 8>& b) {
    std::array<float, 8> p{};
    for (int j = 0; j < 8; ++j) p[j] = a[j] * b[j];
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// Deterministic model of sub_group_reduce_add: one scalar per lane -> scalar for all lanes.
// Both the old and new orderings use the same reduction, so the exact tree is not required
// for the equivalence check; a fixed binary tree keeps the test deterministic.
float sg_reduce(const std::array<float, 16>& v) {
    std::array<float, 16> t = v;
    for (int s = 8; s >= 1; s >>= 1) {
        for (int l = 0; l < s; ++l) t[l] = t[l] + t[l + s];
    }
    return t[0];
}

using Lane8 = std::array<std::array<float, 8>, 16>; // [lane][component j]

struct RowState {
    Lane8 s;
};

// Phase 2+3 old ordering: all four rows live simultaneously (original kernel body).
void phase23_old(const std::array<RowState, 4>& src, const Lane8& qv, const Lane8& kv,
                 const std::array<float, 4>& vv, float dec, float bet, int commit,
                 std::array<RowState, 4>& dst, std::array<uint16_t, 4>& o_out) {
    Lane8 s[4] = {src[0].s, src[1].s, src[2].s, src[3].s};
    std::array<std::array<float, 16>, 4> d{}, e{};
    float m[4], del[4], o[4];
    for (int r = 0; r < 4; ++r)
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j) s[r][l][j] *= dec;
    for (int r = 0; r < 4; ++r) {
        for (int l = 0; l < 16; ++l) d[r][l] = q4_dot8(s[r][l], kv[l]);
        m[r] = sg_reduce(d[r]);
        del[r] = (vv[r] - m[r]) * bet;
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j)
                s[r][l][j] = std::fma(del[r], kv[l][j], s[r][l][j]);
        for (int l = 0; l < 16; ++l) e[r][l] = q4_dot8(s[r][l], qv[l]);
        o[r] = sg_reduce(e[r]);
        o_out[r] = f32_to_bf16(o[r]);
    }
    for (int r = 0; r < 4; ++r) {
        if (commit) dst[r].s = s[r];
        else dst[r].s = src[r].s;
    }
}

// Phase 2+3 new ordering: one S row in flight at a time.
void phase23_new(const std::array<RowState, 4>& src, const Lane8& qv, const Lane8& kv,
                 const std::array<float, 4>& vv, float dec, float bet, int commit,
                 std::array<RowState, 4>& dst, std::array<uint16_t, 4>& o_out) {
    for (int r = 0; r < 4; ++r) {
        Lane8 s = src[r].s;
        std::array<float, 16> d{}, e{};
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j) s[l][j] *= dec;
        for (int l = 0; l < 16; ++l) d[l] = q4_dot8(s[l], kv[l]);
        const float m = sg_reduce(d);
        const float del = (vv[r] - m) * bet;
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j)
                s[l][j] = std::fma(del, kv[l][j], s[l][j]);
        for (int l = 0; l < 16; ++l) e[l] = q4_dot8(s[l], qv[l]);
        const float o = sg_reduce(e);
        o_out[r] = f32_to_bf16(o);
        dst[r].s = commit ? s : src[r].s;
    }
}

bool same_row_bits(const RowState& a, const RowState& b) {
    for (int l = 0; l < 16; ++l)
        for (int j = 0; j < 8; ++j)
            if (std::bit_cast<uint32_t>(a.s[l][j]) != std::bit_cast<uint32_t>(b.s[l][j])) return false;
    return true;
}

// Exact model of q4o_fwht128_sg16 (16-lane subgroup, 8 components per lane).
void fwht128_sg16(Lane8& v) {
    for (int m : {1, 2, 4, 8}) {
        Lane8 old = v;
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j) {
                const float o = old[l ^ m][j];
                v[l][j] = (l & m) ? (o - old[l][j]) : (old[l][j] + o);
            }
    }
    for (int l = 0; l < 16; ++l) {
        for (int j = 0; j < 8; j += 2) {
            const float a = v[l][j], b = v[l][j + 1];
            v[l][j] = a + b; v[l][j + 1] = a - b;
        }
        for (int j = 0; j < 8; j += 4) {
            const float a0 = v[l][j], a1 = v[l][j + 1], b0 = v[l][j + 2], b1 = v[l][j + 3];
            v[l][j] = a0 + b0; v[l][j + 2] = a0 - b0;
            v[l][j + 1] = a1 + b1; v[l][j + 3] = a1 - b1;
        }
        const float inv_s = 0.088388347648f;
        for (int j = 0; j < 4; ++j) {
            const float a = v[l][j], b = v[l][j + 4];
            v[l][j] = (a + b) * inv_s;
            v[l][j + 4] = (a - b) * inv_s;
        }
    }
}

// Phase 4 old ordering: identical gate computation duplicated in both branches.
void phase4_old(Lane8 o_v, const Lane8& z, const std::array<uint16_t, 8>& nw_u,
                const std::array<int8_t, 128>& sgn, bool has_signs, float inv_r,
                std::array<uint16_t, 128>& y_out) {
    if (has_signs) {
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j) {
                const float xn = bf16_to_f32(f32_to_bf16(o_v[l][j] * inv_r));
                const float nw = bf16_to_f32(nw_u[j]);
                const float gate = 1.0f / (1.0f + std::exp(-z[l][j]));
                const uint16_t yb = f32_to_bf16((xn * nw) * gate);
                o_v[l][j] = bf16_to_f32(yb) * static_cast<float>(sgn[j * 16 + l]);
            }
        fwht128_sg16(o_v);
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j)
                y_out[j * 16 + l] = f32_to_bf16(o_v[l][j]);
    } else {
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j) {
                const float xn = bf16_to_f32(f32_to_bf16(o_v[l][j] * inv_r));
                const float nw = bf16_to_f32(nw_u[j]);
                const float gate = 1.0f / (1.0f + std::exp(-z[l][j]));
                y_out[j * 16 + l] = f32_to_bf16((xn * nw) * gate);
            }
    }
}

// Phase 4 new ordering: gate computed once, branch only on signs + FWHT.
void phase4_new(Lane8 o_v, const Lane8& z, const std::array<uint16_t, 8>& nw_u,
                const std::array<int8_t, 128>& sgn, bool has_signs, float inv_r,
                std::array<uint16_t, 128>& y_out) {
    std::array<std::array<uint16_t, 8>, 16> yb{};
    for (int l = 0; l < 16; ++l)
        for (int j = 0; j < 8; ++j) {
            const float xn = bf16_to_f32(f32_to_bf16(o_v[l][j] * inv_r));
            const float nw = bf16_to_f32(nw_u[j]);
            const float gate = 1.0f / (1.0f + std::exp(-z[l][j]));
            yb[l][j] = f32_to_bf16((xn * nw) * gate);
        }
    if (has_signs) {
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j)
                o_v[l][j] = bf16_to_f32(yb[l][j]) * static_cast<float>(sgn[j * 16 + l]);
        fwht128_sg16(o_v);
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j)
                y_out[j * 16 + l] = f32_to_bf16(o_v[l][j]);
    } else {
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j)
                y_out[j * 16 + l] = yb[l][j];
    }
}

} // namespace

int main() {
    std::mt19937 rng(0x5EED1u);
    std::uniform_real_distribution<float> uf(-2.0f, 2.0f);
    std::uniform_int_distribution<int> ub(0, 255);

    // 1. Phase 2+3 row-order equivalence over random and adversarial inputs.
    for (int tc = 0; tc < 64; ++tc) {
        std::array<RowState, 4> src{}, dst_old{}, dst_new{};
        for (int r = 0; r < 4; ++r)
            for (int l = 0; l < 16; ++l)
                for (int j = 0; j < 8; ++j) {
                    float v = uf(rng);
                    if (tc == 0) v = 0.0f;
                    else if (tc == 1) v = (r == 0) ? -0.0f : ((l + j) & 1 ? 1e-30f : -1e-30f);
                    else if (tc == 2) v = (r == 3 && l == 15 && j == 7) ? 3.0e38f : v;
                    src[r].s[l][j] = v;
                }
        Lane8 qv{}, kv{};
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j) { qv[l][j] = uf(rng); kv[l][j] = uf(rng); }
        std::array<float, 4> vv{};
        for (int r = 0; r < 4; ++r) vv[r] = uf(rng);
        float dec = (tc == 3) ? 0.0f : ((tc == 4) ? 1.0f : 0.5f + 0.01f * (tc % 17));
        float bet = (tc == 5) ? 1.0f : 0.25f * (1 + (tc % 3));
        const int commit = tc & 1;
        std::array<uint16_t, 4> o_old{}, o_new{};
        phase23_old(src, qv, kv, vv, dec, bet, commit, dst_old, o_old);
        phase23_new(src, qv, kv, vv, dec, bet, commit, dst_new, o_new);
        bool ok = true;
        for (int r = 0; r < 4; ++r) {
            ok &= (o_old[r] == o_new[r]);
            ok &= same_row_bits(dst_old[r], dst_new[r]);
            if (!commit) ok &= same_row_bits(dst_new[r], src[r]);
        }
        check(ok, "phase 2+3 row-at-a-time matches old all-rows-live bits");
    }

    // 2. Phase 4 gate-hoist equivalence with and without signs / FWHT.
    for (int tc = 0; tc < 64; ++tc) {
        Lane8 o_v{}, z{};
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 8; ++j) { o_v[l][j] = uf(rng); z[l][j] = uf(rng); }
        std::array<uint16_t, 8> nw_u{};
        for (int j = 0; j < 8; ++j) nw_u[j] = f32_to_bf16(0.5f + 0.125f * (tc & 3));
        std::array<int8_t, 128> sgn{};
        for (int k = 0; k < 128; ++k) sgn[k] = (ub(rng) & 1) ? 1 : -1;
        const bool has_signs = (tc & 1) != 0;
        const float inv_r = 1.0f / (1.0f + 0.01f * (tc % 7));
        std::array<uint16_t, 128> y_old{}, y_new{};
        phase4_old(o_v, z, nw_u, sgn, has_signs, inv_r, y_old);
        phase4_new(o_v, z, nw_u, sgn, has_signs, inv_r, y_new);
        check(y_old == y_new, "phase 4 hoisted gate matches duplicated-branch bits");
    }

    std::printf("%s (%d passed, %d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
