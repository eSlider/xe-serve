// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU oracle and layout checks for the Qwen4 decode cold-KV slab prototype
// (src/qwen4_slab_layout.hpp, kernels/qwen4_ops.cl *_slab kernels).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -Isrc
//       tests/test_qwen4_slab_layout_cpu.cpp -o /tmp/test_qwen4_slab_layout_cpu
//
// Checks:
//   1. Exact packed block-of-4 byte layout offsets/alignment for Hkv=2 (4160 B/block).
//   2. Pack/unpack round-trip for identity and permuted slots, partial rows 1..4, poison rows.
//   3. Reference decode tail-slot allocation (fresh slot at pos%4==0, reuse at 1..3).
//   4. Baseline-vs-slab CPU attention models (same arithmetic order) on identical K/V/scales:
//      identity and permuted slot mappings, tail lengths 0..3, short-context -1 padding,
//      interspersed -1 holes, multiple rows and num_splits, plus a CPU double reference check.
//      Results must be bit-identical (Mid_o/Mid_ml compared as raw uint32 bits).
//   5. sel_groups[512] -> sel_slots[513] mapping with -1 padding and tail at [512].
#include "qwen4_slab_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { \
    if (cond) ++g_pass; \
    else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline float fma_model(float a, float b, float c) { return a * b + c; }
inline float sg16_reduce_add(const float lane_vals[16]) {
    float a[16];
    for (int i = 0; i < 16; ++i) a[i] = lane_vals[i];
    for (int s = 8; s > 0; s >>= 1)
        for (int i = 0; i < s; ++i) a[i] = a[i] + a[i + s];
    return a[0];
}

struct KvData {
    int max_seq = 0, hkv = 0;
    std::vector<int8_t> k, v;       // [max_seq, hkv, 256]
    std::vector<float> ks, vs;      // [max_seq, hkv]
};

void make_kv(KvData& d, int max_seq, int hkv, uint32_t seed) {
    d.max_seq = max_seq;
    d.hkv = hkv;
    const size_t rows = (size_t)max_seq * hkv * 256;
    d.k.resize(rows);
    d.v.resize(rows);
    d.ks.resize((size_t)max_seq * hkv);
    d.vs.resize((size_t)max_seq * hkv);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> fdist(0.004f, 0.05f);
    for (size_t i = 0; i < rows; ++i) {
        d.k[i] = (int8_t)idist(rng);
        d.v[i] = (int8_t)idist(rng);
    }
    for (size_t i = 0; i < d.ks.size(); ++i) {
        d.ks[i] = fdist(rng);
        d.vs[i] = fdist(rng);
    }
    // Exercise the amax == 0 scale branch on token 0 head 0.
    for (int h = 0; h < hkv; ++h) {
        d.ks[h] = 0.0f;
        d.vs[h] = 0.0f;
    }
    for (int i = 0; i < hkv * 256; ++i) {
        d.k[i] = 0;
        d.v[i] = 0;
    }
}

std::vector<uint8_t> build_slab(const KvData& d, int num_slots,
                                const std::vector<int>& slot_of_group,
                                uint8_t poison = 0xA5) {
    const size_t block = q4_slab_block_bytes(d.hkv);
    std::vector<uint8_t> slab((size_t)num_slots * block, poison);
    const int num_groups = (d.max_seq + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    for (int g = 0; g < num_groups; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, d.max_seq - tok0);
        q4_slab_pack_block(slab.data(), d.hkv, slot_of_group[g], tok0, n,
                           d.k.data(), d.v.data(), d.ks.data(), d.vs.data(), (size_t)d.max_seq);
    }
    return slab;
}

// Dedicated tail slot for row m: pack only the valid tail rows 0..tail_len-1 and leave the
// remaining rows of the 4-token block poisoned (proves the slab kernel never reads past tail_len).
int pack_poison_tail_slot(std::vector<uint8_t>& slab, const KvData& d, int slot, int tail_start,
                          int tail_len) {
    uint8_t* blk = slab.data() + q4_slab_block_offset(d.hkv, slot);
    std::memset(blk, 0x3C, q4_slab_block_bytes(d.hkv));
    for (int r = 0; r < tail_len; ++r) {
        const int tok = tail_start + r;
        q4_slab_pack_token(slab.data(), d.hkv, slot, r,
                           d.k.data() + (size_t)tok * d.hkv * 256,
                           d.v.data() + (size_t)tok * d.hkv * 256,
                           d.ks.data() + (size_t)tok * d.hkv,
                           d.vs.data() + (size_t)tok * d.hkv);
    }
    return slot;
}

struct TokRef {
    int tok;    // linear token index (baseline path)
    int slot;   // slab slot (slab path)
    int row;    // local row 0..3 (slab path)
};

// Baseline split/traversal: full blocks from sel_groups[512], tail block at logical block 512.
void collect_toks_baseline(const int* sel_groups, int m, int pos, int num_splits, int sid,
                           std::vector<TokRef>& out) {
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;
    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int* sgrp = sel_groups + (size_t)m * 512;
    for (int blk = b0; blk < b1; ++blk) {
        if (blk < 512) {
            const int g = sgrp[blk];
            if (g == -1) continue;
            for (int r = 0; r < 4; ++r) out.push_back({g * 4 + r, -1, r});
        } else {
            for (int r = 0; r < tail_len; ++r) out.push_back({tail_start + r, -1, r});
        }
    }
}

// Slab traversal: full blocks from sel_slots[0..511], tail slot at [512].
void collect_toks_slab(const int* sel_slots, int m, int pos, int num_splits, int sid,
                       std::vector<TokRef>& out) {
    const int comp_g = (pos + 1) >> 2;
    const int tail_start = comp_g * 4;
    const int tail_len = (pos + 1) - tail_start;
    const int total_blks = 512 + (tail_len > 0 ? 1 : 0);
    const int b0 = (sid * total_blks) / num_splits;
    const int b1 = ((sid + 1) * total_blks) / num_splits;
    const int* sslot = sel_slots + (size_t)m * 513;
    for (int blk = b0; blk < b1; ++blk) {
        const int slot = sslot[blk];
        if (slot < 0) continue;
        if (blk < 512) {
            for (int r = 0; r < 4; ++r) out.push_back({-1, slot, r});
        } else {
            for (int r = 0; r < tail_len; ++r) out.push_back({-1, slot, r});
        }
    }
}

struct AttnArgs {
    const KvData* d = nullptr;
    const std::vector<uint16_t>* q = nullptr;
    const int* positions = nullptr;
    const int* sel_groups = nullptr;
    const int* sel_slots = nullptr;
    const uint8_t* slab = nullptr;
    int M = 0, Hq = 0, Hkv = 0, num_splits = 0, head_base = 0;
    float scale = 0.0f;
};

// One CPU pass of qwen4_qsa_sparse_attn_stage1_i8 semantics (slab=false) or its _slab twin
// (slab=true), preserving the per-head online-softmax update order and split assignment.
void run_attn_model(bool slab, const AttnArgs& a, std::vector<float>& mid_o, std::vector<float>& mid_ml,
                    std::vector<TokRef>* toks_dump = nullptr, int dump_m = -1, int dump_hkv = 0,
                    int dump_sid = 0) {
    const int M = a.M, Hq = a.Hq, Hkv = a.Hkv, S = a.num_splits;
    const int gqa = Hq / Hkv;
    mid_o.assign((size_t)M * Hq * S * 256, 0.0f);
    mid_ml.assign((size_t)M * Hq * S * 2, 0.0f);
    const float LOG2E = 1.4426950408889634f;
    for (int m = 0; m < M; ++m) {
        const int pos = a.positions[m];
        for (int hkv = 0; hkv < Hkv; ++hkv) {
            for (int sid = 0; sid < S; ++sid) {
                std::vector<TokRef> toks;
                if (slab)
                    collect_toks_slab(a.sel_slots, m, pos, S, sid, toks);
                else
                    collect_toks_baseline(a.sel_groups, m, pos, S, sid, toks);
                if (toks_dump && m == dump_m && hkv == dump_hkv && sid == dump_sid) *toks_dump = toks;
                for (int sg = 0; sg < 8; ++sg) {
                    const int hq = hkv * gqa + std::min(a.head_base + sg, gqa - 1);
                    float qv[2][16][8];
                    float ov[2][16][8];
                    for (int lane = 0; lane < 16; ++lane) {
                        for (int v = 0; v < 2; ++v) {
                            for (int j = 0; j < 8; ++j) {
                                const size_t qoff =
                                    ((size_t)m * Hq + hq) * 256 + (size_t)v * 128 + (size_t)lane * 8 + j;
                                qv[v][lane][j] = bf16_to_f32((*a.q)[qoff]) * a.scale;
                                ov[v][lane][j] = 0.0f;
                            }
                        }
                    }
                    float m_max = -1e30f;
                    float l_sum = 0.0f;
                    for (const TokRef& tr : toks) {
                        const int8_t* krow = nullptr;
                        const int8_t* vrow = nullptr;
                        float ks = 0.0f, vs = 0.0f;
                        if (!slab) {
                            const int tok = tr.tok;
                            krow = a.d->k.data() + ((size_t)tok * Hkv + hkv) * 256;
                            vrow = a.d->v.data() + ((size_t)tok * Hkv + hkv) * 256;
                            ks = a.d->ks[(size_t)tok * Hkv + hkv];
                            vs = a.d->vs[(size_t)tok * Hkv + hkv];
                        } else {
                            const uint8_t* blk = a.slab + q4_slab_block_offset(Hkv, tr.slot);
                            krow = reinterpret_cast<const int8_t*>(
                                blk + q4_slab_k_offset(Hkv, tr.row, hkv));
                            vrow = reinterpret_cast<const int8_t*>(
                                blk + q4_slab_v_offset(Hkv, tr.row, hkv));
                            std::memcpy(&ks, blk + q4_slab_k_scale_offset(Hkv, tr.row, hkv), 4);
                            std::memcpy(&vs, blk + q4_slab_v_scale_offset(Hkv, tr.row, hkv), 4);
                        }
                        float dp_lane[16];
                        for (int lane = 0; lane < 16; ++lane) {
                            float dp = 0.0f;
                            for (int j = 0; j < 8; ++j)
                                dp = fma_model(qv[0][lane][j], (float)krow[(size_t)lane * 8 + j], dp);
                            for (int j = 0; j < 8; ++j)
                                dp = fma_model(qv[1][lane][j], (float)krow[128 + (size_t)lane * 8 + j], dp);
                            dp_lane[lane] = dp;
                        }
                        const float sc = sg16_reduce_add(dp_lane) * ks;
                        if (sc > m_max) {
                            const float alpha = std::exp2((m_max - sc) * LOG2E);
                            const float pv_s = vs;
                            for (int lane = 0; lane < 16; ++lane) {
                                for (int j = 0; j < 8; ++j) {
                                    const float v0 = (float)vrow[(size_t)lane * 8 + j];
                                    const float v1 = (float)vrow[128 + (size_t)lane * 8 + j];
                                    ov[0][lane][j] = fma_model(v0, pv_s, ov[0][lane][j] * alpha);
                                    ov[1][lane][j] = fma_model(v1, pv_s, ov[1][lane][j] * alpha);
                                }
                            }
                            l_sum = fma_model(l_sum, alpha, 1.0f);
                            m_max = sc;
                        } else {
                            const float p_val = std::exp2((sc - m_max) * LOG2E);
                            const float pv_s = p_val * vs;
                            for (int lane = 0; lane < 16; ++lane) {
                                for (int j = 0; j < 8; ++j) {
                                    const float v0 = (float)vrow[(size_t)lane * 8 + j];
                                    const float v1 = (float)vrow[128 + (size_t)lane * 8 + j];
                                    ov[0][lane][j] = fma_model(v0, pv_s, ov[0][lane][j]);
                                    ov[1][lane][j] = fma_model(v1, pv_s, ov[1][lane][j]);
                                }
                            }
                            l_sum += p_val;
                        }
                    }
                    const size_t mo = (((size_t)m * Hq + hq) * S + sid) * 256;
                    for (int lane = 0; lane < 16; ++lane) {
                        for (int j = 0; j < 8; ++j) {
                            mid_o[mo + (size_t)lane * 8 + j] = ov[0][lane][j];
                            mid_o[mo + 128 + (size_t)lane * 8 + j] = ov[1][lane][j];
                        }
                    }
                    const size_t ml = (((size_t)m * Hq + hq) * S + sid) * 2;
                    mid_ml[ml + 0] = m_max;
                    mid_ml[ml + 1] = l_sum;
                }
            }
        }
    }
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

size_t bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
    return n;
}

// ----------------------------- 1. layout -----------------------------
void test_layout() {
    CHECK(kQ4SlabBlockTokens == 4);
    CHECK(kQ4SlabSelGroups == 512);
    CHECK(kQ4SlabSelSlots == 513);
    CHECK(q4_slab_k_bytes(2) == 2048);
    CHECK(q4_slab_block_bytes(2) == 4160);
    CHECK(q4_slab_k_offset(2, 0, 0) == 0);
    CHECK(q4_slab_k_offset(2, 0, 1) == 256);
    CHECK(q4_slab_k_offset(2, 3, 1) == 7 * 256);
    CHECK(q4_slab_v_offset(2, 0, 0) == 2048);
    CHECK(q4_slab_v_offset(2, 3, 1) == 4096 - 256);
    CHECK(q4_slab_k_scale_offset(2, 0, 0) == 4096);
    CHECK(q4_slab_k_scale_offset(2, 3, 1) == 4124);
    CHECK(q4_slab_v_scale_offset(2, 0, 0) == 4128);
    CHECK(q4_slab_v_scale_offset(2, 3, 1) == 4156);
    bool align_ok = true;
    for (int slot = 0; slot < 1024; ++slot) {
        if ((q4_slab_block_offset(2, slot) % 64) != 0) align_ok = false;
        for (int r = 0; r < 4; ++r) {
            for (int h = 0; h < 2; ++h) {
                if ((q4_slab_k_offset(2, r, h) % 16) != 0) align_ok = false;
                if ((q4_slab_v_offset(2, r, h) % 16) != 0) align_ok = false;
                if ((q4_slab_k_scale_offset(2, r, h) % 4) != 0) align_ok = false;
                if ((q4_slab_v_scale_offset(2, r, h) % 4) != 0) align_ok = false;
                const size_t k0 = q4_slab_k_offset(2, r, h);
                const size_t v0 = q4_slab_v_offset(2, r, h);
                // Regions do not overlap.
                if (!(k0 + 256 <= v0 || v0 + 256 <= k0)) align_ok = false;
            }
        }
    }
    CHECK(align_ok);
}

// ----------------------------- 2 + 3. pack / tail -----------------------------
void test_pack_and_tail() {
    const int Hkv = 2, max_seq = 37;
    KvData d;
    make_kv(d, max_seq, Hkv, 7);
    const int num_groups = (max_seq + 3) / 4;
    const int num_slots = num_groups + 11;
    std::vector<int> perm(num_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(99);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> slot_of_group(num_groups);
    for (int g = 0; g < num_groups; ++g) slot_of_group[g] = perm[g];
    for (int g = 0; g < num_groups; ++g) {
        CHECK(slot_of_group[g] >= 0 && slot_of_group[g] < num_slots);
    }
    // Round-trip every token via header read/write, with identity and permuted slots.
    for (int ident = 0; ident < 2; ++ident) {
        const int nslots = num_slots;
        std::vector<int> mapg(num_groups);
        for (int g = 0; g < num_groups; ++g) mapg[g] = ident ? slot_of_group[g] : g;
        std::vector<uint8_t> s = build_slab(d, nslots, mapg, 0x5A);
        for (int tok = 0; tok < max_seq; ++tok) {
            const int g = tok / 4, r = tok % 4;
            std::vector<int8_t> k(Hkv * 256), v(Hkv * 256);
            std::vector<float> ks(Hkv), vs(Hkv);
            q4_slab_read_token(s.data(), Hkv, mapg[g], r, k.data(), v.data(), ks.data(), vs.data());
            const bool ok = std::memcmp(k.data(), d.k.data() + (size_t)tok * Hkv * 256, Hkv * 256) == 0 &&
                            std::memcmp(v.data(), d.v.data() + (size_t)tok * Hkv * 256, Hkv * 256) == 0 &&
                            std::memcmp(ks.data(), d.ks.data() + (size_t)tok * Hkv, Hkv * 4) == 0 &&
                            std::memcmp(vs.data(), d.vs.data() + (size_t)tok * Hkv, Hkv * 4) == 0;
            CHECK(ok);
        }
    }
    // Partial block packing with 1..4 rows leaves the unwritten rows poisoned.
    for (int n = 1; n <= 4; ++n) {
        const int slot = 3;
        std::vector<uint8_t> s((size_t)num_slots * q4_slab_block_bytes(Hkv), 0xEE);
        q4_slab_pack_block(s.data(), Hkv, slot, 4 * 2, n, d.k.data(), d.v.data(), d.ks.data(), d.vs.data(), max_seq);
        bool ok = true;
        for (int tok = 0; tok < max_seq; ++tok) {
            const int g = tok / 4;
            if (g != 2) continue;
            const int r = tok % 4;
            if (r >= n) continue;
            std::vector<int8_t> k(Hkv * 256), v(Hkv * 256);
            std::vector<float> ks(Hkv), vs(Hkv);
            q4_slab_read_token(s.data(), Hkv, slot, r, k.data(), v.data(), ks.data(), vs.data());
            ok &= std::memcmp(k.data(), d.k.data() + (size_t)tok * Hkv * 256, Hkv * 256) == 0;
            ok &= std::memcmp(v.data(), d.v.data() + (size_t)tok * Hkv * 256, Hkv * 256) == 0;
            ok &= std::memcmp(ks.data(), d.ks.data() + (size_t)tok * Hkv, Hkv * 4) == 0;
            ok &= std::memcmp(vs.data(), d.vs.data() + (size_t)tok * Hkv, Hkv * 4) == 0;
        }
        for (int r = n; r < 4; ++r) {
            for (int h = 0; h < Hkv; ++h) {
                ok &= s[q4_slab_block_offset(Hkv, slot) + q4_slab_k_offset(Hkv, r, h)] == 0xEE;
                ok &= s[q4_slab_block_offset(Hkv, slot) + q4_slab_v_offset(Hkv, r, h)] == 0xEE;
            }
        }
        CHECK(ok);
    }
    // Tail slot allocation: fresh slot at pos%4==0, reuse for 1..3.
    Q4SlabTailSlot ts;
    const int expected[10] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2};
    bool tail_ok = true;
    for (int pos = 0; pos < 10; ++pos) {
        if (ts.slot_for_pos(pos) != expected[pos]) tail_ok = false;
    }
    CHECK(tail_ok);
    // Write tokens 0..8 through the tail-slot rule into permuted slots; verify linear equivalence.
    std::vector<uint8_t> slab2((size_t)64 * q4_slab_block_bytes(Hkv), 0xCC);
    Q4SlabTailSlot ts2;
    std::vector<int> slot_for_tail;
    for (int pos = 0; pos < 9; ++pos) {
        const int local_slot = ts2.slot_for_pos(pos);
        // Offset into the slab by a small permutation base so slots are not identity.
        const int slot = 10 + local_slot;
        if ((pos & 3) == 0) slot_for_tail.push_back(slot);
        q4_slab_pack_token(slab2.data(), Hkv, slot, pos & 3,
                           d.k.data() + (size_t)pos * Hkv * 256,
                           d.v.data() + (size_t)pos * Hkv * 256,
                           d.ks.data() + (size_t)pos * Hkv,
                           d.vs.data() + (size_t)pos * Hkv);
    }
    bool store_ok = slot_for_tail.size() == 3 && slot_for_tail[0] == 10 &&
                    slot_for_tail[1] == 11 && slot_for_tail[2] == 12;
    for (int pos = 0; pos < 9; ++pos) {
        const int slot = 10 + (pos / 4);
        std::vector<int8_t> k(Hkv * 256), v(Hkv * 256);
        std::vector<float> ks(Hkv), vs(Hkv);
        q4_slab_read_token(slab2.data(), Hkv, slot, pos & 3, k.data(), v.data(), ks.data(), vs.data());
        store_ok &= std::memcmp(k.data(), d.k.data() + (size_t)pos * Hkv * 256, Hkv * 256) == 0;
        store_ok &= std::memcmp(v.data(), d.v.data() + (size_t)pos * Hkv * 256, Hkv * 256) == 0;
        store_ok &= std::memcmp(ks.data(), d.ks.data() + (size_t)pos * Hkv, Hkv * 4) == 0;
        store_ok &= std::memcmp(vs.data(), d.vs.data() + (size_t)pos * Hkv, Hkv * 4) == 0;
    }
    CHECK(store_ok);
    // sel_groups -> sel_slots mapping preserves -1 padding and puts tail slot at [512].
    std::vector<int> sg(512, -1), sslot(513, -7);
    sg[0] = 0; sg[3] = 4; sg[511] = 2;
    std::vector<int> gslot(num_groups);
    for (int g = 0; g < num_groups; ++g) gslot[g] = 2 * g + 1;
    q4_slab_map_sel_slots(sslot.data(), sg.data(), gslot.data(), num_groups, 17);
    CHECK(sslot[0] == 1);
    CHECK(sslot[1] == -1);
    CHECK(sslot[3] == 9);
    CHECK(sslot[511] == 5);
    CHECK(sslot[512] == 17);
    bool map_neg_ok = true;
    for (int i = 0; i < 512; ++i) {
        if (i != 0 && i != 3 && i != 511 && sslot[i] != -1) map_neg_ok = false;
    }
    CHECK(map_neg_ok);
}

// ----------------------------- 4. attention oracle -----------------------------
struct Case {
    std::string name;
    std::vector<int> positions;
    bool short_ctx = false;
    bool holes = false;
    bool poison_tail = true;
    int splits = 1;
    int head_base = 0;
    int Hq = 16, Hkv = 2;
    bool check_double = false;
};

void build_selection_case(const Case& c, const KvData& d, const std::vector<int>& slot_of_group,
                          int, std::vector<uint8_t>& slab,
                          std::vector<int>& sel_groups, std::vector<int>& sel_slots) {
    const int M = (int)c.positions.size();
    sel_groups.assign((size_t)M * 512, -1);
    sel_slots.assign((size_t)M * 513, -1);
    const int num_groups = (d.max_seq + 3) / 4;
    int next_tail_slot = num_groups;
    std::mt19937 rng(12345);
    for (int m = 0; m < M; ++m) {
        const int pos = c.positions[m];
        const int comp_g = (pos + 1) >> 2;
        const int tail_start = comp_g * 4;
        const int tail_len = (pos + 1) - tail_start;
        std::vector<int> picked;
        if (comp_g <= 512) {
            for (int g = 0; g < comp_g; ++g) picked.push_back(g);
        } else {
            std::vector<int> all(comp_g);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            all.resize(512);
            std::sort(all.begin(), all.end());
            picked = all;
        }
        std::vector<int> row_groups(512, -1);
        if (c.holes) {
            // Up to 256 picks at even indices, -1 in between (kernel must skip -1 anywhere).
            const int n = std::min<int>(256, (int)picked.size());
            for (int i = 0; i < n; ++i) row_groups[2 * i] = picked[i];
        } else {
            for (size_t i = 0; i < picked.size() && i < 512; ++i) row_groups[i] = picked[i];
        }
        for (int i = 0; i < 512; ++i) {
            sel_groups[(size_t)m * 512 + i] = row_groups[i];
            const int g = row_groups[i];
            sel_slots[(size_t)m * 513 + i] = (g == -1) ? -1 : slot_of_group[g];
        }
        if (tail_len > 0) {
            int tail_slot = -1;
            if (c.poison_tail) {
                tail_slot = pack_poison_tail_slot(slab, d, next_tail_slot, tail_start, tail_len);
                ++next_tail_slot;
            } else {
                tail_slot = slot_of_group[comp_g];
            }
            sel_slots[(size_t)m * 513 + 512] = tail_slot;
        }
    }
}

// Independent double-precision dense attention over the intended token set for one split (sanity).
double double_ref_rel_err(const Case& c, const KvData& d, const std::vector<uint16_t>& q,
                          const std::vector<int>& sel_groups, int m, int split, int hq,
                          const std::vector<float>& mid_o) {
    const int Hq = c.Hq, Hkv = c.Hkv, gqa = Hq / Hkv, S = c.splits;
    const int hkv = hq / gqa;
    const float scale = 1.0f / 16.0f;
    const int pos = c.positions[m];
    std::vector<TokRef> toks;
    collect_toks_baseline(sel_groups.data(), m, pos, S, split, toks);
    // Reference logits/weights (double).
    const int nt = (int)toks.size();
    std::vector<double> sc(nt);
    double mx = -1e300;
    for (int i = 0; i < nt; ++i) {
        double dot = 0.0;
        const int tok = toks[i].tok;
        const int8_t* kr = d.k.data() + ((size_t)tok * Hkv + hkv) * 256;
        for (int dim = 0; dim < 256; ++dim)
            dot += (double)(bf16_to_f32(q[((size_t)m * Hq + hq) * 256 + dim]) * scale) * (double)kr[dim];
        sc[i] = dot * (double)d.ks[(size_t)tok * Hkv + hkv];
        if (sc[i] > mx) mx = sc[i];
    }
    double den = 0.0;
    for (int i = 0; i < nt; ++i) {
        sc[i] = std::exp(sc[i] - mx);
        den += sc[i];
    }
    if (den == 0.0) return 0.0;
    // Mid_o split stores unnormalized weighted sum in the kernel (ov/l_sum is done by stage 2).
    // Reference matches the kernel's raw split output: sum p_i * v_i (unnormalized, max-shifted).
    const size_t mo = (((size_t)m * Hq + hq) * S + split) * 256;
    double err = 0.0, norm = 0.0;
    for (int dim = 0; dim < 256; ++dim) {
        double ref = 0.0;
        for (int i = 0; i < nt; ++i) {
            const int tok = toks[i].tok;
            const int8_t* vr = d.v.data() + ((size_t)tok * Hkv + hkv) * 256;
            ref += sc[i] * (double)vr[dim] * (double)d.vs[(size_t)tok * Hkv + hkv];
        }
        const double got = mid_o[mo + dim];
        err += (got - ref) * (got - ref);
        norm += ref * ref;
    }
    return std::sqrt(err / std::max(1e-30, norm));
}

void test_attention_cases() {
    const int Hkv = 2, max_seq = 2200;  // 550 groups; supports 512 selected + tail up to pos 2053+
    KvData d;
    make_kv(d, max_seq, Hkv, 0xC0FFEEu);
    const int num_groups = max_seq / 4;
    const int num_slots = num_groups + 64;
    std::vector<int> perm(num_groups);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(2026);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> slot_identity(num_groups), slot_perm(num_groups);
    for (int g = 0; g < num_groups; ++g) {
        slot_identity[g] = g;
        slot_perm[g] = perm[g];
    }

    const Case cases[] = {
        {"short_ctx_id", {0, 1, 2, 3, 4, 5, 6, 7}, true, false, true, 1, 0, 16, 2, true},
        {"short_ctx_perm_splits3", {0, 1, 2, 3, 4, 5, 6, 7}, true, false, true, 3, 0, 16, 2, false},
        {"full512_id_tail0_3", {2045, 2046, 2047, 2048, 2050, 2051, 2052, 2053}, false, false, true, 1, 0, 16, 2, true},
        {"full512_perm_splits4", {2045, 2046, 2047, 2048, 2050, 2051, 2052, 2053}, false, false, true, 4, 0, 16, 2, false},
        {"full512_perm_shared_tail_splits3", {2047, 2048, 2049, 2050}, false, false, false, 3, 0, 16, 2, false},
        {"short_ctx_holes_splits8", {0, 1, 2, 3, 4, 5, 6, 7}, true, true, true, 8, 0, 16, 2, false},
        {"full512_holes_splits5", {2045, 2046, 2047, 2048, 2050, 2051, 2052, 2053}, false, true, true, 5, 0, 16, 2, false},
        {"one_row_tail2_splits64", {2049}, false, false, true, 64, 0, 16, 2, false},
        {"full512_gqa12_hb0", {2048, 2049, 2050, 2051}, false, false, true, 2, 0, 24, 2, false},
        {"full512_gqa12_hb8", {2048, 2049, 2050, 2051}, false, false, true, 2, 8, 24, 2, false},
    };
    const float scale = 1.0f / 16.0f;
    for (const Case& c : cases) {
        const int M = (int)c.positions.size();
        const int Hq = c.Hq;
        std::vector<uint16_t> q((size_t)M * Hq * 256);
        std::mt19937 qrng(0xBEEF + (uint32_t)c.positions[0] + (uint32_t)c.head_base);
        std::normal_distribution<float> gauss(0.0f, 0.5f);
        for (auto& x : q) x = f32_to_bf16(gauss(qrng));
        for (int mode = 0; mode < 2; ++mode) {
            const std::vector<int>& mapg = mode == 0 ? slot_identity : slot_perm;
            auto slab = build_slab(d, num_slots, mapg, 0xA5);
            std::vector<int> sel_groups, sel_slots;
            build_selection_case(c, d, mapg, num_slots, slab, sel_groups, sel_slots);
            AttnArgs base;
            base.d = &d; base.q = &q; base.positions = c.positions.data();
            base.sel_groups = sel_groups.data(); base.sel_slots = sel_slots.data();
            base.slab = slab.data(); base.M = M; base.Hq = Hq; base.Hkv = Hkv;
            base.num_splits = c.splits; base.head_base = c.head_base; base.scale = scale;
            std::vector<float> mo_base, ml_base, mo_slab, ml_slab;
            std::vector<TokRef> toks_base, toks_slab;
            run_attn_model(false, base, mo_base, ml_base, &toks_base, 0, 0, 0);
            run_attn_model(true, base, mo_slab, ml_slab, &toks_slab, 0, 0, 0);
            bool tok_ok = toks_base.size() == toks_slab.size();
            const int comp_g0 = (c.positions[0] + 1) >> 2;
            const int tail_start0 = comp_g0 * 4;
            const int tail_slot0 = sel_slots[512];
            for (size_t i = 0; tok_ok && i < toks_base.size(); ++i) {
                // slot/row must point to the same token content in the slab mapping.
                const int tok = toks_base[i].tok;
                const int expected_slot = (tok >= tail_start0) ? tail_slot0 : mapg[tok / 4];
                tok_ok &= toks_slab[i].slot == expected_slot;
                tok_ok &= toks_slab[i].row == (tok & 3);
            }
            CHECK(tok_ok);
            const bool eq_o = bit_equal(mo_base, mo_slab);
            const bool eq_ml = bit_equal(ml_base, ml_slab);
            if (!eq_o || !eq_ml) {
                std::printf("FAIL %s mode=%d tok_base=%zu tok_slab=%zu mid_o_diffs=%zu mid_ml_diffs=%zu\n",
                            c.name.c_str(), mode, toks_base.size(), toks_slab.size(),
                            bit_diffs(mo_base, mo_slab), bit_diffs(ml_base, ml_slab));
            }
            CHECK(eq_o);
            CHECK(eq_ml);
            if (c.check_double && mode == 0) {
                double worst = 0.0;
                for (int m = 0; m < std::min(M, 2); ++m) {
                    for (int hq = std::min(Hq - 1, 3); hq >= 0; hq -= 3) {
                        const double e = double_ref_rel_err(c, d, q, sel_groups, m, 0, hq, mo_base);
                        if (!(e <= worst)) worst = e;
                    }
                }
                CHECK(worst < 1e-2);
            }
        }
    }
}

}  // namespace

int main() {
    test_layout();
    test_pack_and_tail();
    test_attention_cases();
    std::printf("%s (%d checks, %d failed)\n", g_fail ? "FAILED" : "ALL PASS", g_pass + g_fail, g_fail);
    return g_fail ? 1 : 0;
}
