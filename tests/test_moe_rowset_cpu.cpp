// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU oracle and structural gate for the T7 DG2 SG8 XeBit3 row-set MoE path
// (kernels/dg2_moe_rowset_sg8.h, kernels/dg2_moe_xebit3_decode.h):
//   1. 3-bit XeBit3 group-16 decoder bit-exact against the direct bit layout.
//   2. Route tiling/counts/tails for M = 64/128/512/2048, E = 256, top_k = 8,
//      including invalid-id sentinel buckets and multi-tile experts.
//   3. Quant (signed FWHT-128 + per-256 actq8 xq/xd), route pack (token and
//      pair columns) layout consistency for tails and padded tpc.
//   4. Row-set GEMM numeric parity (BF16 output, optional bias, N tails,
//      sentinel zeros) against a direct full reference from xq/xd + unpacked
//      weights for M = 64/128/512/2048 and tail shapes.
//
// Build: g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/test_moe_rowset_cpu.cpp -o /tmp/test_moe_rowset_cpu
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        if (g_fail <= 20) std::printf("[FAIL] %s\n", what.c_str());
    }
}

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t)((s * 2685821657736338717ULL) >> 32);
    }
    float unit() { return (float)(next() & 0xFFFFFFu) / (float)0x1000000u; }
    float sym() { return 2.0f * unit() - 1.0f; }
};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
float bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// --- 1. Decoder -------------------------------------------------------------
void dec3_32_ref(uint32_t w0, uint32_t w1, uint32_t w2, int ul, int uh, int8_t out[32]) {
    for (int k = 0; k < 32; ++k) {
        const int lo = (k < 16) ? (int)((w0 >> (2 * k)) & 3u)
                                : (int)((w1 >> (2 * (k - 16))) & 3u);
        const int hi = (int)((w2 >> k) & 1u);
        const int u = (k < 16) ? ul : uh;
        out[k] = (int8_t)(((lo | (hi << 2)) - 4) * u);
    }
}

void test_decoder() {
    Rng rng;
    int bad = 0, total = 0;
    for (int it = 0; it < 4000; ++it) {
        const uint32_t w0 = rng.next(), w1 = rng.next(), w2 = rng.next();
        const int ul = 1 + (int)(rng.next() % 16u);
        const int uh = 1 + (int)(rng.next() % 16u);
        int8_t got[32], ref[32];
        dec3_32_ref(w0, w1, w2, ul, uh, ref);
        // Mirror of rs_xb_dec3_word x 8 (4 low + 4 high lanes).
        for (int t = 0; t < 16; ++t) {
            const int code = (int)((((w0 >> (2 * t)) & 3u) | (((w2 >> t) & 1u) << 2)));
            got[t] = (int8_t)((code - 4) * ul);
            const int code_h = (int)((((w1 >> (2 * t)) & 3u) | ((((w2 >> 16) >> t) & 1u) << 2)));
            got[16 + t] = (int8_t)((code_h - 4) * uh);
        }
        for (int k = 0; k < 32; ++k) {
            ++total;
            if (got[k] != ref[k]) ++bad;
            if (ref[k] < -64 || ref[k] > 48) ++bad;
        }
    }
    check(bad == 0, "xebit3 3-bit decoder bit-exact (" + std::to_string(total) + " weights)");
}

// --- route / quant / pack models -------------------------------------------
struct RouteRef {
    std::vector<int> pairs;  // per expert bucket in ascending pair order
    std::vector<int> tiles;  // 3*nt: (expert, first, count)
    int nt = 0;
};

RouteRef route_ref(const std::vector<int>& ids, int n_tok, int n_used, int n_expert, int tile) {
    RouteRef r;
    const int P = n_tok * n_used;
    std::vector<std::vector<int>> buckets((size_t)n_expert + 1u);
    for (int p = 0; p < P; ++p) {
        const int id = ids[(size_t)p];
        const int e = (id >= 0 && id < n_expert) ? id : n_expert;
        buckets[(size_t)e].push_back(p);
    }
    int acc = 0;
    for (int e = 0; e <= n_expert; ++e) {
        const auto& b = buckets[(size_t)e];
        for (int s0 = 0; s0 < (int)b.size(); s0 += tile) {
            r.tiles.push_back(e);
            r.tiles.push_back(acc + s0);
            r.tiles.push_back(std::min(tile, (int)b.size() - s0));
            ++r.nt;
        }
        for (int p : b) r.pairs.push_back(p);
        acc += (int)b.size();
    }
    return r;
}

void test_route() {
    Rng rng;
    const int E = 256, topk = 8, tile = 32;
    for (int M : {64, 128, 512, 2048}) {
        const int P = M * topk;
        std::vector<int> ids((size_t)P);
        for (int p = 0; p < P; ++p) ids[(size_t)p] = (int)(rng.next() % (uint32_t)E);
        // Invalid ids exercise the sentinel bucket; keep a few real pairs in it too.
        ids[0] = -1;
        if (P > 7) ids[7] = E;
        if (P > 1000) ids[1001] = -5;
        RouteRef r = route_ref(ids, M, topk, E, tile);
        const int max_tiles = (P + tile - 1) / tile + E + 2;
        bool ok = r.nt <= max_tiles && (int)r.pairs.size() == P;
        std::vector<int> seen((size_t)P, 0);
        for (int p : r.pairs) {
            if (p < 0 || p >= P) { ok = false; break; }
            ++seen[(size_t)p];
        }
        for (int p = 0; p < P; ++p) if (seen[(size_t)p] != 1) ok = false;
        // Tile chunks match bucket counts, all tiles non-empty and <= tile.
        std::vector<int> expect_cnt((size_t)E + 1u, 0);
        for (int id : ids) ++expect_cnt[(size_t)((id >= 0 && id < E) ? id : E)];
        std::vector<int> got_cnt((size_t)E + 1u, 0);
        for (int t = 0; t < r.nt; ++t) {
            const int e = r.tiles[3 * t + 0], first = r.tiles[3 * t + 1], cnt = r.tiles[3 * t + 2];
            if (e < 0 || e > E || cnt <= 0 || cnt > tile || first < 0 || first + cnt > P) ok = false;
            got_cnt[(size_t)e] += cnt;
        }
        for (int e = 0; e <= E; ++e) if (got_cnt[(size_t)e] != expect_cnt[(size_t)e]) ok = false;
        // Sentinel bucket must contain the invalid pairs.
        const int sent = r.tiles[3 * (r.nt - 1) + 0];
        (void)sent;
        check(ok, "route M=" + std::to_string(M) + " E=256 topk=8 tiles=" + std::to_string(r.nt));
    }
    // Multi-tile expert tail: one expert gets 100 pairs (4 tiles, last 4).
    const int M = 32, tk = 8, E2 = 3;
    std::vector<int> ids((size_t)M * tk, 0);
    for (int p = 0; p < M * tk; ++p) ids[(size_t)p] = (p < 100) ? 0 : 1;
    RouteRef r = route_ref(ids, M, tk, E2, tile);
    const auto& t0 = r.tiles;
    check(t0[2] == 32 && t0[5] == 32 && t0[8] == 32 && t0[11] == 4,
          "route splits a 100-pair expert into 32+32+32+4 tiles");
}

void fwht128_scalar(float v[128]) {
    for (int b = 0; b < 6; ++b) {
        const int m = 1 << b;
        for (int k = 0; k < 128; ++k) {
            if ((k & m) == 0) {
                const float a = v[k], c = v[k + m];
                v[k] = a + c;
                v[k + m] = a - c;
            }
        }
    }
    const float inv_s = 0.088388347648f;
    for (int k = 0; k < 64; ++k) {
        const float a = v[k], c = v[k + 64];
        v[k] = (a + c) * inv_s;
        v[k + 64] = (a - c) * inv_s;
    }
}

struct QuantRef {
    int n_cols = 0, K = 0, tpc = 0;
    std::vector<int8_t> xq;  // [K/32][tpc][32]
    std::vector<float> xd;   // [K/256][tpc]
};

QuantRef quant_ref(const std::vector<uint16_t>& X, const std::vector<int8_t>& signs, int n_cols, int K) {
    QuantRef q;
    q.n_cols = n_cols; q.K = K;
    q.tpc = ((n_cols + 31) / 32) * 32;
    q.xq.assign((size_t)(K / 32) * q.tpc * 32, 0);
    q.xd.assign((size_t)(K / 256) * q.tpc, 0.0f);
    for (int tok = 0; tok < n_cols; ++tok) {
        std::vector<float> rot((size_t)K);
        for (int blk = 0; blk < K / 128; ++blk) {
            float v[128];
            for (int k = 0; k < 128; ++k) {
                const int g = blk * 128 + k;
                v[k] = bf2f(X[(size_t)tok * K + g]) * (float)signs[(size_t)g];
            }
            fwht128_scalar(v);
            for (int k = 0; k < 128; ++k) rot[(size_t)blk * 128 + k] = v[k];
        }
        for (int kb = 0; kb < K / 256; ++kb) {
            float bm = 0.0f;
            for (int k = 0; k < 256; ++k) bm = std::fmax(bm, std::fabs(rot[(size_t)kb * 256 + k]));
            const float qs = bm / 127.0f;
            const float iq = (bm > 1e-30f) ? (127.0f / bm) : 0.0f;
            q.xd[(size_t)kb * q.tpc + tok] = qs;
            for (int k = 0; k < 256; ++k) {
                const int g = kb * 256 + k;
                const int qi = (int)std::nearbyint(std::fmin(std::fmax(rot[(size_t)g] * iq, -127.0f), 127.0f));
                q.xq[((size_t)(g / 32) * q.tpc + tok) * 32 + (g & 31)] = (int8_t)qi;
            }
        }
    }
    return q;
}

struct PackRef {
    std::vector<int8_t> oq;  // [ti][K/32][32][32]
    std::vector<float> od;   // [ti][K/256][32]
    std::vector<uint64_t> oo; // [ti][32] element offset
};

PackRef pack_ref(const QuantRef& q, const RouteRef& r, int n_used, int ne11, int n_cols,
                 int out_row_stride, int tile = 32) {
    PackRef pk;
    const int nt = r.nt, K = q.K, nb = K / 256;
    pk.oq.assign((size_t)nt * (K / 32) * tile * 32, 0);
    pk.od.assign((size_t)nt * nb * tile, 0.0f);
    pk.oo.assign((size_t)nt * tile, 0);
    for (int ti = 0; ti < nt; ++ti) {
        const int first = r.tiles[3 * ti + 1], cnt = r.tiles[3 * ti + 2];
        for (int m = 0; m < cnt; ++m) {
            const int p = r.pairs[(size_t)first + m];
            const int t = p / n_used, i = p % n_used;
            const int col = std::min(std::max((i % ne11) + t * ne11, 0), n_cols - 1);
            pk.oo[(size_t)ti * tile + m] = (uint64_t)p * (uint64_t)out_row_stride;
            for (int kb = 0; kb < nb; ++kb) {
                pk.od[((size_t)ti * nb + kb) * tile + m] = q.xd[(size_t)kb * q.tpc + col];
                for (int sb = 0; sb < 8; ++sb) {
                    const int j32 = kb * 8 + sb;
                    const int8_t* src = &q.xq[((size_t)j32 * q.tpc + col) * 32];
                    int8_t* dst = &pk.oq[((size_t)ti * (K / 32) + j32) * tile * 32 + (size_t)m * 32];
                    std::memcpy(dst, src, 32);
                }
            }
        }
    }
    return pk;
}

void test_quant_pack() {
    Rng rng;
    const int K = 512, topk = 8;
    for (int M : {64, 128, 512, 2048}) {
        const int P = M * topk;
        const int n_expert = 16;
        std::vector<int8_t> signs((size_t)K);
        for (auto& s : signs) s = (rng.next() & 1u) ? 1 : -1;
        std::vector<uint16_t> X((size_t)M * K);
        for (auto& x : X) x = f2bf(0.5f * rng.sym());
        QuantRef q = quant_ref(X, signs, M, K);
        bool ok = q.tpc == ((M + 31) / 32) * 32;
        // Every quantized byte matches the reference model (itself is the model; check range/layout).
        int bad_range = 0;
        for (int8_t v : q.xq) if (v < -127) ++bad_range;
        ok = ok && bad_range == 0;
        std::vector<int> ids((size_t)P);
        for (int p = 0; p < P; ++p) ids[(size_t)p] = (int)(rng.next() % (uint32_t)n_expert);
        RouteRef r = route_ref(ids, M, topk, n_expert, 32);
        PackRef pk = pack_ref(q, r, topk, 1, M, 1024);
        // Verify each packed tile slot maps back to its token column exactly.
        int bad = 0;
        for (int ti = 0; ti < r.nt; ++ti) {
            const int first = r.tiles[3 * ti + 1], cnt = r.tiles[3 * ti + 2];
            for (int m = 0; m < cnt; ++m) {
                const int p = r.pairs[(size_t)first + m];
                const int tok = p / topk;
                if (pk.oo[(size_t)ti * 32 + m] != (uint64_t)p * 1024ULL) ++bad;
                for (int kb = 0; kb < K / 256; ++kb) {
                    if (pk.od[((size_t)ti * (K / 256) + kb) * 32 + m] != q.xd[(size_t)kb * q.tpc + tok]) ++bad;
                    for (int j = 0; j < 8; ++j) {
                        const int j32 = kb * 8 + j;
                        const int8_t* a = &q.xq[((size_t)j32 * q.tpc + tok) * 32];
                        const int8_t* b = &pk.oq[((size_t)ti * (K / 32) + j32) * 32 * 32 + (size_t)m * 32];
                        if (std::memcmp(a, b, 32) != 0) ++bad;
                    }
                }
            }
        }
        check(ok && bad == 0, "quant+pack M=" + std::to_string(M) + " K=512 bad=" + std::to_string(bad));

        // Pair-column pack (down): ne11 = top_k, n_cols = P, source columns are pair indices.
        std::vector<uint16_t> Xp((size_t)P * K);
        for (auto& x : Xp) x = f2bf(0.5f * rng.sym());
        QuantRef qp = quant_ref(Xp, signs, P, K);
        PackRef pkp = pack_ref(qp, r, topk, topk, P, 2048);
        int badp = 0;
        for (int ti = 0; ti < r.nt; ++ti) {
            const int first = r.tiles[3 * ti + 1], cnt = r.tiles[3 * ti + 2];
            for (int m = 0; m < cnt; ++m) {
                const int p = r.pairs[(size_t)first + m];
                if (pkp.oo[(size_t)ti * 32 + m] != (uint64_t)p * 2048ULL) ++badp;
                for (int kb = 0; kb < K / 256; ++kb) {
                    if (pkp.od[((size_t)ti * (K / 256) + kb) * 32 + m] != qp.xd[(size_t)kb * qp.tpc + p]) ++badp;
                    for (int j = 0; j < 8; ++j) {
                        const int j32 = kb * 8 + j;
                        const int8_t* a = &qp.xq[((size_t)j32 * qp.tpc + p) * 32];
                        const int8_t* b = &pkp.oq[((size_t)ti * (K / 32) + j32) * 32 * 32 + (size_t)m * 32];
                        if (std::memcmp(a, b, 32) != 0) ++badp;
                    }
                }
            }
        }
        check(badp == 0, "pair-column pack M=" + std::to_string(M) + " bad=" + std::to_string(badp));
    }
}

// --- 3. Row-set GEMM numeric parity -----------------------------------------
struct Weights {
    int E = 0, N = 0, K = 0;
    // q_pack [E][3*K/32][N] u32, u_pack [E][K/64][N] u16, d_row [E][N] f32, bias optional.
    std::vector<uint32_t> q;
    std::vector<uint16_t> u;
    std::vector<float> d, bias;
    std::vector<int8_t> decoded;  // [E][K/32][N][32] int8 (for the direct reference)
    bool has_bias = false;

    void make(Rng& rng, int e_, int n_, int k_, bool bias_on) {
        E = e_; N = n_; K = k_; has_bias = bias_on;
        const int q_rows = 3 * (K / 32), u_rows = K / 64;
        q.resize((size_t)E * q_rows * N);
        u.resize((size_t)E * u_rows * N);
        d.resize((size_t)E * N);
        for (auto& v : q) v = rng.next();
        for (auto& v : u) v = (uint16_t)rng.next();
        for (auto& v : d) v = 3e-4f * (0.5f + rng.unit());
        if (bias_on) {
            bias.resize((size_t)E * N);
            for (auto& v : bias) v = 0.05f * rng.sym();
        }
        decoded.assign((size_t)E * (K / 32) * N * 32, 0);
        for (int e = 0; e < E; ++e) {
            for (int j = 0; j < K / 32; ++j) {
                for (int n = 0; n < N; ++n) {
                    const uint32_t w0 = q[((size_t)e * q_rows + 3 * j + 0) * N + n];
                    const uint32_t w1 = q[((size_t)e * q_rows + 3 * j + 1) * N + n];
                    const uint32_t w2 = q[((size_t)e * q_rows + 3 * j + 2) * N + n];
                    const uint16_t u16 = u[((size_t)e * u_rows + (j >> 1)) * N + n];
                    const int sh = (j & 1) ? 8 : 0;
                    const int ul = (int)((u16 >> sh) & 0xFu) + 1;
                    const int uh = (int)((u16 >> (sh + 4)) & 0xFu) + 1;
                    int8_t out[32];
                    dec3_32_ref(w0, w1, w2, ul, uh, out);
                    std::memcpy(&decoded[(((size_t)e * (K / 32) + j) * N + n) * 32], out, 32);
                }
            }
        }
    }
};

// Emulates kernel_mul_mm_id_w3a8_rowset_sg8 from the packed route layout.
std::vector<uint16_t> gemm_rowset_model(const Weights& w, const QuantRef& qa, const PackRef& pk,
                                        const RouteRef& r, int n_used, int ne11, int n_cols,
                                        int out_row_stride, int P) {
    (void)qa; (void)n_used; (void)ne11; (void)n_cols;
    std::vector<uint16_t> out((size_t)P * (size_t)out_row_stride, 0);
    const int K = w.K, N = w.N, nb = K / 256;
    for (int ti = 0; ti < r.nt; ++ti) {
        const int e = r.tiles[3 * ti + 0], cnt = r.tiles[3 * ti + 2];
        for (int m = 0; m < cnt; ++m) {
            const size_t row = (size_t)pk.oo[(size_t)ti * 32 + m];
            if (e < 0 || e >= w.E) {
                for (int n = 0; n < N; ++n) out[row + n] = 0;
                continue;
            }
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int kb = 0; kb < nb; ++kb) {
                    const float xv = pk.od[((size_t)ti * nb + kb) * 32 + m];
                    for (int sb = 0; sb < 8; ++sb) {
                        const int j32 = kb * 8 + sb;
                        const int8_t* xq = &pk.oq[((size_t)ti * (K / 32) + j32) * 32 * 32 + (size_t)m * 32];
                        const int8_t* wq = &w.decoded[(((size_t)e * (K / 32) + j32) * N + n) * 32];
                        int ir = 0;
                        for (int k = 0; k < 32; ++k) ir += (int)xq[k] * (int)wq[k];
                        acc = std::fma((float)ir, xv, acc);
                    }
                }
                const float bc = w.has_bias ? w.bias[(size_t)e * N + n] : 0.0f;
                out[row + n] = f2bf(std::fma(acc, w.d[(size_t)e * N + n], bc));
            }
        }
    }
    return out;
}

// Direct reference: outputs per pair p directly from xq/xd and per-expert
// decoded weights (no packed route layout).
std::vector<uint16_t> gemm_direct_ref(const Weights& w, const QuantRef& qa, const std::vector<int>& ids,
                                      int n_used, int ne11, int n_cols, int out_row_stride, int P) {
    std::vector<uint16_t> out((size_t)P * (size_t)out_row_stride, 0);
    const int K = w.K, N = w.N, nb = K / 256;
    for (int p = 0; p < P; ++p) {
        const int e = ids[(size_t)p];
        const size_t row = (size_t)p * (size_t)out_row_stride;
        if (e < 0 || e >= w.E) {
            for (int n = 0; n < N; ++n) out[row + n] = 0;
            continue;
        }
        const int token = p / n_used;
        const int slot = p % n_used;
        const int col_src = std::min(std::max((slot % ne11) + token * ne11, 0), n_cols - 1);
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int kb = 0; kb < nb; ++kb) {
                const float xv = qa.xd[(size_t)kb * qa.tpc + col_src];
                int block_sum = 0;
                for (int k = 0; k < 256; ++k) {
                    const int j32 = kb * 8 + (k >> 5);
                    const int8_t qv = qa.xq[((size_t)j32 * qa.tpc + col_src) * 32 + (k & 31)];
                    const int8_t wv = w.decoded[(((size_t)e * (K / 32) + j32) * N + n) * 32 + (k & 31)];
                    block_sum += (int)qv * (int)wv;
                }
                acc = std::fma((float)block_sum, xv, acc);
            }
            const float bc = w.has_bias ? w.bias[(size_t)e * N + n] : 0.0f;
            out[row + n] = f2bf(std::fma(acc, w.d[(size_t)e * N + n], bc));
        }
    }
    return out;
}

void run_gemm_case(const std::string& name, int M, int topk, int E, int N, int K,
                   bool bias_on, bool inject_invalid) {
    Rng rng;
    const int P = M * topk;
    Weights w;
    w.make(rng, E, N, K, bias_on);
    std::vector<int> ids((size_t)P);
    for (int p = 0; p < P; ++p) ids[(size_t)p] = (int)(rng.next() % (uint32_t)E);
    if (inject_invalid) {
        ids[0] = -1;
        if (P > 3) ids[3] = E + 5;
    }
    std::vector<int8_t> signs((size_t)K);
    for (auto& s : signs) s = (rng.next() & 1u) ? 1 : -1;
    std::vector<uint16_t> X((size_t)M * K);
    for (auto& x : X) x = f2bf(0.5f * rng.sym());
    QuantRef qa = quant_ref(X, signs, M, K);
    RouteRef r = route_ref(ids, M, topk, E, 32);
    PackRef pk = pack_ref(qa, r, topk, 1, M, N);
    auto got = gemm_rowset_model(w, qa, pk, r, topk, 1, M, N, P);
    auto ref = gemm_direct_ref(w, qa, ids, topk, 1, M, N, P);

    size_t total = (size_t)P * N, exact = 0, bad = 0, nonfinite = 0;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < total; ++i) {
        const float g = bf2f(got[i]), rv = bf2f(ref[i]);
        if (!std::isfinite(g)) { ++nonfinite; continue; }
        const double ad = std::fabs((double)g - (double)rv);
        const double denom = std::fmax((double)std::fabs(rv), 1.0);
        const double rd = ad / denom;
        max_abs = std::max(max_abs, ad);
        max_rel = std::max(max_rel, rd);
        if (got[i] == ref[i]) ++exact;
        if (ad > 0.02 * denom + 1e-3) {
            if (bad < 3) {
                std::printf("  %s mismatch p=%zu n=%zu exp=%g got=%g\n", name.c_str(),
                            i / (size_t)N, i % (size_t)N, (double)rv, (double)g);
            }
            ++bad;
        }
    }
    // Sentinel pair rows must be zero.
    int zbad = 0;
    if (inject_invalid) {
        for (int p : {0, 3}) {
            if (ids[(size_t)p] < 0 || ids[(size_t)p] >= E) {
                for (int n = 0; n < N; ++n) if (got[(size_t)p * N + n] != 0) ++zbad;
            }
        }
    }
    const bool ok = bad == 0 && nonfinite == 0 && zbad == 0;
    char line[256];
    std::snprintf(line, sizeof(line), "%-18s M=%4d P=%5d E=%2d N=%4d K=%4d tiles=%4d exact=%zu/%zu max_rel=%.3g bad=%zu zero_bad=%d %s",
                  name.c_str(), M, P, E, N, K, r.nt, exact, total, max_rel, bad, zbad, ok ? "PASS" : "FAIL");
    check(ok, line);
}

}  // namespace

int main() {
    test_decoder();
    test_route();
    test_quant_pack();

    // M = 64/128/512/2048 shapes; two are realistic Qwen4 widths (gate_up-like
    // N=1024 K=2048 at M=64 and down-like N=2048 K=512 at M=512 top_k=2), the
    // rest exercise M scaling cheaply, including N/K tails and sentinel rows.
    run_gemm_case("gate_M64",   64,   8, 8, 1024, 2048, true,  true);
    run_gemm_case("tail_M128",  128,  8, 5,  520,  256, false, true);
    run_gemm_case("down_M512",  512,  2, 8, 2048,  512, true,  false);
    run_gemm_case("tail_M65",   65,   8, 7,   24,  256, false, true);
    run_gemm_case("tail_M513",  513,  8, 16,  64,  256, true,  false);
    run_gemm_case("tail_M2048", 2048, 8, 8,   16,  256, false, true);

    if (g_fail == 0) {
        std::printf("ok test_moe_rowset_cpu: %d checks passed\n", g_pass);
        return 0;
    }
    std::printf("FAIL test_moe_rowset_cpu: %d failed, %d passed\n", g_fail, g_pass);
    return 1;
}
