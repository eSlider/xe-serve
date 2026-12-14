// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit test suite for Batched Multi-Slot Speculative Drafting:
//   - Part A: DFlash-2 / XeDraft `propose_batch_slots` planner, compact-head split,
//             gconv / DSpine injection / KV-ring isolation, and bit-exact serial parity
//   - Part B: Native 1207 MTP `mtp_forward_slots` depth planner, non-contiguous state_lane
//             routing, k=0 sync-only slots, and bit-exact greedy + seeded sampled parity
//   - Strict fail-closed rollback switches: XE_DFLASH_BATCH_PROPOSE, XE_MTP_BATCH_DRAFT

#include "batched_spec_draft.hpp"
#include "dspine_b16.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using xe2::dspine_bf16;
using xe2::dspine_f32_to_bf16;
using xe2::dspine_inj_residual;

bool throws_fail_closed(const std::function<void()>& fn) {
    try {
        fn();
        return false;
    } catch (const std::runtime_error& e) {
        return std::string(e.what()).find("Fail-closed") != std::string::npos;
    }
}

void set_env_var(const char* name, const char* val) {
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
}

// ---------------------------------------------------------------------------
// 1. Strict fail-closed env switches
// ---------------------------------------------------------------------------
void test_env_switches() {
    auto check_switch = [](const char* name, bool (*getter)()) {
        set_env_var(name, nullptr);
        assert(getter() == true);
        set_env_var(name, "");
        assert(getter() == true);
        set_env_var(name, "1");
        assert(getter() == true);
        set_env_var(name, "0");
        assert(getter() == false);
        for (const char* bad : {"2", "-1", "true", "false", "yes", "no", "on", "off", " 1", "0 "}) {
            set_env_var(name, bad);
            assert(throws_fail_closed([&]() { (void)getter(); }));
        }
        set_env_var(name, nullptr);
    };
    check_switch("XE_DFLASH_BATCH_PROPOSE", xe2::q4_dflash_batch_propose_enabled);
    check_switch("XE_MTP_BATCH_DRAFT", xe2::q4_mtp_batch_draft_enabled);
    std::printf("[PASS] test_env_switches (XE_DFLASH_BATCH_PROPOSE + XE_MTP_BATCH_DRAFT fail-closed)\n");
}

// ---------------------------------------------------------------------------
// 2. DFlash-2 / XeDraft chunk planner & eligibility
// ---------------------------------------------------------------------------
void test_dflash_batch_planner() {
    // C=1, K=7 -> 1 chunk, 8 rows, ineligible (needs >= 2 slots)
    {
        const int ks[1] = {7};
        const auto ch = xe2::q4_dflash_plan_batch_chunks(ks, 1);
        assert(ch.size() == 1);
        assert(ch[0].n_slots == 1 && ch[0].m_tot == 8 && ch[0].k_tot == 7);
        assert(ch[0].slot_start_mask == 0x0001u);
        assert(!xe2::q4_dflash_batch_chunk_eligible(ch[0].n_slots, ch[0].m_tot, 1, 16, true));
    }

    // C=2, K=7 -> 1 chunk, 16 rows, 14 draft rows
    {
        const int ks[2] = {7, 7};
        const auto ch = xe2::q4_dflash_plan_batch_chunks(ks, 2);
        assert(ch.size() == 1);
        assert(ch[0].n_slots == 2 && ch[0].m_tot == 16 && ch[0].k_tot == 14);
        assert(ch[0].row_base[0] == 0 && ch[0].row_base[1] == 8);
        assert(ch[0].mask_base[0] == 0 && ch[0].mask_base[1] == 7);
        assert(ch[0].slot_start_mask == ((1u << 0) | (1u << 8)));
        assert(xe2::q4_dflash_batch_chunk_eligible(ch[0].n_slots, ch[0].m_tot, 1, 16, true));
        assert(!xe2::q4_dflash_batch_chunk_eligible(ch[0].n_slots, ch[0].m_tot, 1, 16, false));
        assert(!xe2::q4_dflash_batch_chunk_eligible(ch[0].n_slots, ch[0].m_tot, 2, 16, true));
        assert(!xe2::q4_dflash_batch_chunk_eligible(ch[0].n_slots, ch[0].m_tot, 1, 8, true));
    }

    // C=4, K=3 -> 1 chunk, 16 rows, 12 draft rows
    {
        const int ks[4] = {3, 3, 3, 3};
        const auto ch = xe2::q4_dflash_plan_batch_chunks(ks, 4);
        assert(ch.size() == 1);
        assert(ch[0].n_slots == 4 && ch[0].m_tot == 16 && ch[0].k_tot == 12);
        assert(ch[0].slot_start_mask == 0x1111u);
        for (int s = 0; s < 4; ++s) {
            assert(ch[0].src_idx[s] == s);
            assert(ch[0].row_base[s] == 4 * s);
            assert(ch[0].row_count[s] == 4);
            assert(ch[0].mask_base[s] == 3 * s);
        }
        assert(xe2::q4_dflash_batch_chunk_eligible(ch[0].n_slots, ch[0].m_tot, 1, 16, true));
    }

    // C=8, K=1 -> 1 chunk, 16 rows, 8 draft rows
    {
        const int ks[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        const auto ch = xe2::q4_dflash_plan_batch_chunks(ks, 8);
        assert(ch.size() == 1);
        assert(ch[0].n_slots == 8 && ch[0].m_tot == 16 && ch[0].k_tot == 8);
        assert(ch[0].slot_start_mask == 0x5555u);
        assert(xe2::q4_dflash_batch_chunk_eligible(ch[0].n_slots, ch[0].m_tot, 1, 16, true));
    }

    // C=16, K=1 (Swarm 32 rows) -> 2 full 16-row chunks (8x fewer weight reads vs 16 serial!)
    {
        std::array<int, 16> ks{};
        ks.fill(1);
        const auto ch = xe2::q4_dflash_plan_batch_chunks(ks.data(), 16);
        assert(ch.size() == 2);
        for (int c = 0; c < 2; ++c) {
            assert(ch[c].n_slots == 8 && ch[c].m_tot == 16 && ch[c].k_tot == 8);
            assert(xe2::q4_dflash_batch_chunk_eligible(ch[c].n_slots, ch[c].m_tot, 1, 16, true));
            for (int s = 0; s < 8; ++s) assert(ch[c].src_idx[s] == c * 8 + s);
        }
    }

    // Mixed k with paused (k=0) slots and heterogeneous lengths
    {
        const int ks[6] = {3, 0, 5, 2, 0, 1};
        const auto ch = xe2::q4_dflash_plan_batch_chunks(ks, 6);
        assert(ch.size() == 1);
        assert(ch[0].n_slots == 4 && ch[0].m_tot == 15 && ch[0].k_tot == 11);
        assert(ch[0].src_idx[0] == 0 && ch[0].src_idx[1] == 2 && ch[0].src_idx[2] == 3 && ch[0].src_idx[3] == 5);
        assert(ch[0].row_base[0] == 0 && ch[0].row_base[1] == 4 && ch[0].row_base[2] == 10 && ch[0].row_base[3] == 13);
        assert(ch[0].mask_base[0] == 0 && ch[0].mask_base[1] == 3 && ch[0].mask_base[2] == 8 && ch[0].mask_base[3] == 10);
        assert(ch[0].slot_start_mask == ((1u << 0) | (1u << 4) | (1u << 10) | (1u << 13)));
    }

    // Overflow split: {7, 7, 3} -> chunk 0 (16 rows, eligible) + chunk 1 (4 rows, serial fallback)
    {
        const int ks[3] = {7, 7, 3};
        const auto ch = xe2::q4_dflash_plan_batch_chunks(ks, 3);
        assert(ch.size() == 2);
        assert(ch[0].n_slots == 2 && ch[0].m_tot == 16);
        assert(ch[1].n_slots == 1 && ch[1].m_tot == 4 && ch[1].src_idx[0] == 2);
        assert(xe2::q4_dflash_batch_chunk_eligible(ch[0].n_slots, ch[0].m_tot, 1, 16, true));
        assert(!xe2::q4_dflash_batch_chunk_eligible(ch[1].n_slots, ch[1].m_tot, 1, 16, true));
    }

    // Fail-closed invalid inputs
    {
        const int neg_k[1] = {-1};
        const int big_k[1] = {16};
        assert(throws_fail_closed([&]() { (void)xe2::q4_dflash_plan_batch_chunks(neg_k, -1); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_dflash_plan_batch_chunks(nullptr, 2); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_dflash_plan_batch_chunks(neg_k, 1); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_dflash_plan_batch_chunks(big_k, 1, 16); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_dflash_plan_batch_chunks(big_k, 1, 1); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_dflash_plan_batch_chunks(big_k, 1, 17); }));
    }
    std::printf("[PASS] test_dflash_batch_planner\n");
}

// ---------------------------------------------------------------------------
// 3. Compact head 128-row split math
// ---------------------------------------------------------------------------
void test_compact_head_split() {
    {
        const auto sp = xe2::q4_dflash_compact_head_split(65536, 65536 + 4096);
        assert(sp.shared_rows == 65536);
        assert(sp.tail_rows == 4096);
        assert(sp.shared_grid_x == 512);
        assert(sp.tail_blk_offset == 4096);
    }
    {
        // Unaligned static_n = 20000 (not multiple of 128): rounds down to 19968, 32+4096 = 4128 tail
        const auto sp = xe2::q4_dflash_compact_head_split(20000, 24096);
        assert(sp.shared_rows == 19968);
        assert(sp.shared_rows % 128 == 0);
        assert(sp.tail_rows == 4128);
        assert(sp.shared_grid_x == 156);
        assert(sp.tail_blk_offset == 1248);
    }
    {
        const auto sp = xe2::q4_dflash_compact_head_split(65536, 65536);
        assert(sp.shared_rows == 65536 && sp.tail_rows == 0 && sp.shared_grid_x == 512);
    }
    assert(throws_fail_closed([]() { (void)xe2::q4_dflash_compact_head_split(-1, 100); }));
    assert(throws_fail_closed([]() { (void)xe2::q4_dflash_compact_head_split(200, 100); }));
    std::printf("[PASS] test_compact_head_split\n");
}

// ---------------------------------------------------------------------------
// 4. Bit-exact CPU reference for Batched DFlash-2 / XeDraft vs Serial
//    Checks gconv boundary isolation, DSpine injection isolation, per-slot
//    KV-ring attention, split CompactInt8 lm_head + remap, and CandidateSelector!
// ---------------------------------------------------------------------------
struct RefSlot {
    int anchor_tok = 0;
    int anchor_pos = 0;
    int k = 0;
    std::vector<int> row_tokens; // optional XeDraft hint/forced tokens (size k, -1 = mask)
    // Per-slot context KV ring [ring_cap, D] BF16
    std::vector<uint16_t> k_ring;
    std::vector<uint16_t> v_ring;
    // Per-slot compact head mapping [head_v]: static [0..static_n) shared, ring [static_n..head_v) unique
    std::vector<int> head_ids;
};

// Host mirror of q4df_gconv_step_us8 (for one slot block [B, H])
void ref_gconv_block(const uint16_t* x, const uint16_t* coeff, const uint16_t* base, uint16_t* out,
                     int B, int H, int group_size, int side) {
    const int G = H / group_size;
    for (int p = 0; p < B; ++p) {
        for (int c = 0; c < H; ++c) {
            const int g = c / group_size;
            const float b0 = dspine_bf16(base[(side * 2 + 0) * H + c]);
            const float d0 = dspine_bf16(coeff[((p * 2 + side) * 2 + 0) * G + g]);
            float acc = (b0 + d0) * dspine_bf16(x[p * H + c]);
            if (p >= 1) {
                const float b1 = dspine_bf16(base[(side * 2 + 1) * H + c]);
                const float d1 = dspine_bf16(coeff[((p * 2 + side) * 2 + 1) * G + g]);
                acc = std::fma(b1 + d1, dspine_bf16(x[(p - 1) * H + c]), acc);
            }
            out[p * H + c] = dspine_f32_to_bf16(acc);
        }
    }
}

void ref_block_attn(const uint16_t* q, const uint16_t* k_ring, const uint16_t* v_ring,
                    const uint16_t* k_blk, const uint16_t* v_blk, uint16_t* out,
                    int anchor_pos, int B, int D, int window, int ring_cap, bool causal) {
    const float scale = 1.0f / std::sqrt((float)D);
    for (int b = 0; b < B; ++b) {
        const int p = anchor_pos + b;
        const int c_lo = std::max(0, p - (window - 1));
        const int n_ctx = anchor_pos - c_lo;
        const int n_blk = causal ? (b + 1) : B;
        const int n_tot = n_ctx + n_blk;
        float mx = -std::numeric_limits<float>::infinity();
        std::vector<float> sc((size_t)n_tot);
        for (int t = 0; t < n_tot; ++t) {
            const uint16_t* kr = (t < n_ctx) ? (k_ring + (size_t)((c_lo + t) % ring_cap) * D)
                                             : (k_blk + (size_t)(t - n_ctx) * D);
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += dspine_bf16(q[b * D + d]) * dspine_bf16(kr[d]);
            sc[(size_t)t] = dot * scale;
            mx = std::max(mx, sc[(size_t)t]);
        }
        float sum = 0.0f;
        std::vector<float> acc((size_t)D, 0.0f);
        for (int t = 0; t < n_tot; ++t) {
            const float w = std::exp(sc[(size_t)t] - mx);
            sum += w;
            const uint16_t* vr = (t < n_ctx) ? (v_ring + (size_t)((c_lo + t) % ring_cap) * D)
                                             : (v_blk + (size_t)(t - n_ctx) * D);
            for (int d = 0; d < D; ++d) acc[(size_t)d] += w * dspine_bf16(vr[d]);
        }
        for (int d = 0; d < D; ++d) out[b * D + d] = dspine_f32_to_bf16(acc[(size_t)d] / sum);
    }
}

void ref_i8_head_rows(const int8_t* x_i8, const float* x_sx,
                      const int8_t* w_i8, const float* w_sc,
                      float* logits, int M, int V_out, int stride_out, int col_off, int H) {
    for (int r = 0; r < M; ++r) {
        for (int v = 0; v < V_out; ++v) {
            int32_t acc = 0;
            for (int k = 0; k < H; ++k) acc += (int32_t)x_i8[r * H + k] * (int32_t)w_i8[v * H + k];
            logits[r * stride_out + col_off + v] = (float)acc * x_sx[r] * w_sc[v];
        }
    }
}

void test_dflash_batched_bit_exact_reference() {
    std::mt19937 rng(20260417u);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> i8dist(-127, 127);

    constexpr int H = 32;
    constexpr int G_SZ = 16;
    constexpr int CONV_N = 4 * (H / G_SZ);
    constexpr int RING_CAP = 32;
    constexpr int WINDOW = 16;
    constexpr int VOCAB = 600;
    constexpr int STATIC_N = 280; // intentionally non-multiple of 128 to exercise aligned split + tail!
    constexpr int RING_N = 64;
    constexpr int HEAD_V = STATIC_N + RING_N;
    constexpr int MASK_ID = VOCAB - 1;

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = dspine_f32_to_bf16(udist(rng));
        return v;
    };

    const auto emb_tbl = rand_bf16((size_t)VOCAB * H);
    const auto base_k  = rand_bf16((size_t)4 * H);
    const auto inj_g   = rand_bf16((size_t)H);
    const auto w_conv  = rand_bf16((size_t)CONV_N * H);
    const auto w_qkv   = rand_bf16((size_t)3 * H * H);
    const auto w_o     = rand_bf16((size_t)H * H);
    std::vector<int8_t> target_lmh_w((size_t)VOCAB * H);
    std::vector<float> target_lmh_sc((size_t)VOCAB);
    for (auto& c : target_lmh_w) c = static_cast<int8_t>(i8dist(rng));
    for (auto& s : target_lmh_sc) s = 0.01f + std::fabs(udist(rng)) * 0.05f;

    // 4 slots summing to M_tot = 16 with heterogeneous k = {5, 2, 4, 1} (sum(1+k)=6+3+5+2=16),
    // different anchor positions, different KV rings, different compact rings, and optional XeDraft hints!
    const int ks[4] = {5, 2, 4, 1};
    const int anchors[4] = {17, 42, 105, 311};
    const int positions[4] = {5, 19, 0, 27};
    std::vector<RefSlot> slots(4);
    for (int s = 0; s < 4; ++s) {
        slots[s].anchor_tok = anchors[s];
        slots[s].anchor_pos = positions[s];
        slots[s].k = ks[s];
        slots[s].k_ring = rand_bf16((size_t)RING_CAP * H);
        slots[s].v_ring = rand_bf16((size_t)RING_CAP * H);
        slots[s].row_tokens.assign((size_t)ks[s], -1);
        if (s == 1) slots[s].row_tokens[0] = 88; // XeDraft suffix hint on slot 1 row 1!
        slots[s].head_ids.resize((size_t)HEAD_V);
        for (int r = 0; r < STATIC_N; ++r) slots[s].head_ids[(size_t)r] = r;
        for (int r = 0; r < RING_N; ++r) slots[s].head_ids[(size_t)(STATIC_N + r)] = STATIC_N + (r + s * 17) % (VOCAB - STATIC_N);
    }

    auto bf16_gemm = [](const uint16_t* x, const uint16_t* w, uint16_t* y, int M, int N, int K) {
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += dspine_bf16(x[m * K + k]) * dspine_bf16(w[n * K + k]);
                y[m * N + n] = dspine_f32_to_bf16(acc);
            }
        }
    };
    auto quant_i8_rows = [](const uint16_t* x, int8_t* xi8, float* sx, int M, int K) {
        for (int m = 0; m < M; ++m) {
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(dspine_bf16(x[m * K + k])));
            amax = std::max(amax, 1e-12f);
            sx[m] = amax / 127.0f;
            const float inv = 127.0f / amax;
            for (int k = 0; k < K; ++k) {
                xi8[m * K + k] = static_cast<int8_t>(std::nearbyint(std::clamp(dspine_bf16(x[m * K + k]) * inv, -127.0f, 127.0f)));
            }
        }
    };

    for (int causal_i = 0; causal_i < 2; ++causal_i) {
        for (int inject_i = 0; inject_i < 2; ++inject_i) {
            const bool causal = (causal_i != 0);
            const bool inject = (inject_i != 0);

            // --- Serial per-slot reference ---
            std::vector<std::vector<float>> serial_logits(4);
            std::vector<std::vector<int>> serial_argmax_tok(4);
            for (int s = 0; s < 4; ++s) {
                const int B = 1 + slots[s].k;
                std::vector<uint16_t> h((size_t)B * H), coeff((size_t)B * CONV_N), gpre((size_t)B * H);
                std::vector<uint16_t> qkv((size_t)B * 3 * H), q((size_t)B * H), kb((size_t)B * H), vb((size_t)B * H);
                std::vector<uint16_t> ao((size_t)B * H), oo((size_t)B * H), gpost((size_t)B * H), h_out((size_t)B * H);
                std::memcpy(h.data(), emb_tbl.data() + (size_t)slots[s].anchor_tok * H, (size_t)H * 2);
                for (int d = 0; d < slots[s].k; ++d) {
                    const int tid = slots[s].row_tokens[(size_t)d] >= 0 ? slots[s].row_tokens[(size_t)d] : MASK_ID;
                    std::memcpy(h.data() + (size_t)(1 + d) * H, emb_tbl.data() + (size_t)tid * H, (size_t)H * 2);
                }
                bf16_gemm(h.data(), w_conv.data(), coeff.data(), B, CONV_N, H);
                ref_gconv_block(h.data(), coeff.data(), base_k.data(), gpre.data(), B, H, G_SZ, 0);
                bf16_gemm(gpre.data(), w_qkv.data(), qkv.data(), B, 3 * H, H);
                for (int b = 0; b < B; ++b) {
                    std::memcpy(q.data()  + (size_t)b * H, qkv.data() + (size_t)(b * 3 + 0) * H, (size_t)H * 2);
                    std::memcpy(kb.data() + (size_t)b * H, qkv.data() + (size_t)(b * 3 + 1) * H, (size_t)H * 2);
                    std::memcpy(vb.data() + (size_t)b * H, qkv.data() + (size_t)(b * 3 + 2) * H, (size_t)H * 2);
                }
                ref_block_attn(q.data(), slots[s].k_ring.data(), slots[s].v_ring.data(),
                               kb.data(), vb.data(), ao.data(), slots[s].anchor_pos, B, H, WINDOW, RING_CAP, causal);
                bf16_gemm(ao.data(), w_o.data(), oo.data(), B, H, H);
                ref_gconv_block(oo.data(), coeff.data(), base_k.data(), gpost.data(), B, H, G_SZ, 1);
                for (int b = 0; b < B; ++b) {
                    for (int c = 0; c < H; ++c) {
                        const uint16_t src = (b >= 1) ? h[(size_t)(b - 1) * H + c] : 0;
                        h_out[(size_t)b * H + c] = dspine_inj_residual(h[(size_t)b * H + c], gpost[(size_t)b * H + c],
                                                                       inj_g[(size_t)c], src, inject && b >= 1);
                    }
                }
                // Compact head logits (full [k, HEAD_V])
                std::vector<int8_t> xi8((size_t)slots[s].k * H);
                std::vector<float> sx((size_t)slots[s].k);
                quant_i8_rows(h_out.data() + H, xi8.data(), sx.data(), slots[s].k, H);
                std::vector<int8_t> cw((size_t)HEAD_V * H);
                std::vector<float> csc((size_t)HEAD_V);
                for (int v = 0; v < HEAD_V; ++v) {
                    const int tid = slots[s].head_ids[(size_t)v];
                    std::memcpy(cw.data() + (size_t)v * H, target_lmh_w.data() + (size_t)tid * H, (size_t)H);
                    csc[(size_t)v] = target_lmh_sc[(size_t)tid];
                }
                serial_logits[s].assign((size_t)slots[s].k * HEAD_V, 0.0f);
                ref_i8_head_rows(xi8.data(), sx.data(), cw.data(), csc.data(),
                                 serial_logits[s].data(), slots[s].k, HEAD_V, HEAD_V, 0, H);
                serial_argmax_tok[s].resize((size_t)slots[s].k);
                for (int d = 0; d < slots[s].k; ++d) {
                    int best_v = 0;
                    for (int v = 1; v < HEAD_V; ++v) {
                        if (serial_logits[s][(size_t)d * HEAD_V + v] > serial_logits[s][(size_t)d * HEAD_V + best_v]) best_v = v;
                    }
                    serial_argmax_tok[s][(size_t)d] = slots[s].head_ids[(size_t)best_v];
                }
            }

            // --- Batched multi-slot propose_batch_slots simulation ---
            const auto chunks = xe2::q4_dflash_plan_batch_chunks(ks, 4);
            assert(chunks.size() == 1);
            const auto& ch = chunks[0];
            const int M_tot = ch.m_tot;
            const int K_tot = ch.k_tot;
            std::vector<uint16_t> h((size_t)M_tot * H), coeff((size_t)M_tot * CONV_N), gpre((size_t)M_tot * H);
            std::vector<uint16_t> qkv((size_t)M_tot * 3 * H), q((size_t)M_tot * H), kb((size_t)M_tot * H), vb((size_t)M_tot * H);
            std::vector<uint16_t> ao((size_t)M_tot * H), oo((size_t)M_tot * H), gpost((size_t)M_tot * H), h_out((size_t)M_tot * H);

            for (int s = 0; s < ch.n_slots; ++s) {
                const int r0 = ch.row_base[(size_t)s];
                std::memcpy(h.data() + (size_t)r0 * H, emb_tbl.data() + (size_t)slots[s].anchor_tok * H, (size_t)H * 2);
                for (int d = 0; d < slots[s].k; ++d) {
                    const int tid = slots[s].row_tokens[(size_t)d] >= 0 ? slots[s].row_tokens[(size_t)d] : MASK_ID;
                    std::memcpy(h.data() + (size_t)(r0 + 1 + d) * H, emb_tbl.data() + (size_t)tid * H, (size_t)H * 2);
                }
            }
            // Shared GEMM 1: conv_proj ONCE for M_tot
            bf16_gemm(h.data(), w_conv.data(), coeff.data(), M_tot, CONV_N, H);
            // Isolated per-slot pre-gconv (verify naive full-batch gconv WOULD differ at slot boundary!)
            std::vector<uint16_t> naive_gpre((size_t)M_tot * H);
            ref_gconv_block(h.data(), coeff.data(), base_k.data(), naive_gpre.data(), M_tot, H, G_SZ, 0);
            for (int s = 0; s < ch.n_slots; ++s) {
                const int r0 = ch.row_base[(size_t)s];
                const int Bs = ch.row_count[(size_t)s];
                ref_gconv_block(h.data() + (size_t)r0 * H, coeff.data() + (size_t)r0 * CONV_N,
                                base_k.data(), gpre.data() + (size_t)r0 * H, Bs, H, G_SZ, 0);
            }
            // Negative control: slot 1's anchor row MUST differ from naive un-isolated batched gconv!
            bool boundary_differs = false;
            for (int c = 0; c < H; ++c) {
                if (naive_gpre[(size_t)ch.row_base[1] * H + c] != gpre[(size_t)ch.row_base[1] * H + c]) {
                    boundary_differs = true;
                    break;
                }
            }
            assert(boundary_differs);

            // Shared GEMM 2: QKV ONCE for M_tot
            bf16_gemm(gpre.data(), w_qkv.data(), qkv.data(), M_tot, 3 * H, H);
            for (int m = 0; m < M_tot; ++m) {
                std::memcpy(q.data()  + (size_t)m * H, qkv.data() + (size_t)(m * 3 + 0) * H, (size_t)H * 2);
                std::memcpy(kb.data() + (size_t)m * H, qkv.data() + (size_t)(m * 3 + 1) * H, (size_t)H * 2);
                std::memcpy(vb.data() + (size_t)m * H, qkv.data() + (size_t)(m * 3 + 2) * H, (size_t)H * 2);
            }
            // Isolated per-slot block attention on each slot's own KV ring
            for (int s = 0; s < ch.n_slots; ++s) {
                const int r0 = ch.row_base[(size_t)s];
                const int Bs = ch.row_count[(size_t)s];
                ref_block_attn(q.data() + (size_t)r0 * H, slots[s].k_ring.data(), slots[s].v_ring.data(),
                               kb.data() + (size_t)r0 * H, vb.data() + (size_t)r0 * H,
                               ao.data() + (size_t)r0 * H, slots[s].anchor_pos, Bs, H, WINDOW, RING_CAP, causal);
            }
            // Shared GEMM 3: o_proj ONCE for M_tot
            bf16_gemm(ao.data(), w_o.data(), oo.data(), M_tot, H, H);
            // Isolated per-slot post-gconv + DSpine residual injection
            for (int s = 0; s < ch.n_slots; ++s) {
                const int r0 = ch.row_base[(size_t)s];
                const int Bs = ch.row_count[(size_t)s];
                ref_gconv_block(oo.data() + (size_t)r0 * H, coeff.data() + (size_t)r0 * CONV_N,
                                base_k.data(), gpost.data() + (size_t)r0 * H, Bs, H, G_SZ, 1);
                for (int b = 0; b < Bs; ++b) {
                    const int row = r0 + b;
                    const bool is_start = ((ch.slot_start_mask >> row) & 1u) != 0u;
                    assert(is_start == (b == 0));
                    for (int c = 0; c < H; ++c) {
                        const uint16_t src = (!is_start) ? h[(size_t)(row - 1) * H + c] : 0;
                        h_out[(size_t)row * H + c] = dspine_inj_residual(
                            h[(size_t)row * H + c], gpost[(size_t)row * H + c],
                            inj_g[(size_t)c], src, inject && !is_start);
                    }
                }
            }

            // Compact K_tot mask rows & run split CompactInt8 lm_head (shared static ONCE + per-slot tail)
            std::vector<uint16_t> h_mask((size_t)K_tot * H);
            for (int s = 0; s < ch.n_slots; ++s) {
                std::memcpy(h_mask.data() + (size_t)ch.mask_base[(size_t)s] * H,
                            h_out.data() + (size_t)(ch.row_base[(size_t)s] + 1) * H,
                            (size_t)slots[s].k * H * 2);
            }
            std::vector<int8_t> xi8((size_t)K_tot * H);
            std::vector<float> sx((size_t)K_tot);
            quant_i8_rows(h_mask.data(), xi8.data(), sx.data(), K_tot, H);

            const auto split = xe2::q4_dflash_compact_head_split(STATIC_N, HEAD_V);
            std::vector<float> batch_logits((size_t)K_tot * HEAD_V, -9999.0f);
            // Shared static pass [0, split.shared_rows) ONCE across all K_tot rows!
            ref_i8_head_rows(xi8.data(), sx.data(), target_lmh_w.data(), target_lmh_sc.data(),
                             batch_logits.data(), K_tot, split.shared_rows, HEAD_V, 0, H);
            // Per-slot tail pass [split.shared_rows, HEAD_V)
            for (int s = 0; s < ch.n_slots; ++s) {
                const int ko = ch.mask_base[(size_t)s];
                const int ks_i = slots[s].k;
                std::vector<int8_t> tw((size_t)split.tail_rows * H);
                std::vector<float> tsc((size_t)split.tail_rows);
                for (int t = 0; t < split.tail_rows; ++t) {
                    const int tid = slots[s].head_ids[(size_t)(split.shared_rows + t)];
                    std::memcpy(tw.data() + (size_t)t * H, target_lmh_w.data() + (size_t)tid * H, (size_t)H);
                    tsc[(size_t)t] = target_lmh_sc[(size_t)tid];
                }
                std::vector<float> ring_out((size_t)ks_i * split.tail_rows);
                ref_i8_head_rows(xi8.data() + (size_t)ko * H, sx.data() + ko, tw.data(), tsc.data(),
                                 ring_out.data(), ks_i, split.tail_rows, split.tail_rows, 0, H);
                for (int r = 0; r < ks_i; ++r) {
                    std::memcpy(batch_logits.data() + (size_t)(ko + r) * HEAD_V + split.shared_rows,
                                ring_out.data() + (size_t)r * split.tail_rows,
                                (size_t)split.tail_rows * sizeof(float));
                }
            }

            // Bit-exact comparison of EVERY logit and EVERY drafted token (ndiff = 0)!
            for (int s = 0; s < ch.n_slots; ++s) {
                const int ko = ch.mask_base[(size_t)s];
                for (int d = 0; d < slots[s].k; ++d) {
                    int best_v = 0;
                    for (int v = 0; v < HEAD_V; ++v) {
                        const float got = batch_logits[(size_t)(ko + d) * HEAD_V + v];
                        const float ref = serial_logits[s][(size_t)d * HEAD_V + v];
                        assert(std::memcmp(&got, &ref, sizeof(float)) == 0);
                        if (got > batch_logits[(size_t)(ko + d) * HEAD_V + best_v]) best_v = v;
                    }
                    assert(slots[s].head_ids[(size_t)best_v] == serial_argmax_tok[s][(size_t)d]);
                }
            }
        }
    }
    std::printf("[PASS] test_dflash_batched_bit_exact_reference (causal/non-causal x DFlash2/DSpine/XeDraft, ndiff=0)\n");
}

// ---------------------------------------------------------------------------
// 5. MTP multi-slot depth planner, state_lane routing & bit-exact parity
// ---------------------------------------------------------------------------
void test_mtp_batch_planner_and_parity() {
    // Eligibility matrix
    assert(xe2::q4_mtp_batch_eligible(2, false, false, true));
    assert(xe2::q4_mtp_batch_eligible(4, false, false, true));
    assert(!xe2::q4_mtp_batch_eligible(1, false, false, true));
    assert(!xe2::q4_mtp_batch_eligible(4, true, false, true));   // kv_asym
    assert(!xe2::q4_mtp_batch_eligible(4, false, true, true));   // full_vocab stride mismatch
    assert(!xe2::q4_mtp_batch_eligible(4, false, false, false)); // XE_MTP_BATCH_DRAFT=0

    // Heterogeneous C=4: k_want = {3, 1, 0 (sync-only), 2}, d0 n_rows = {4, 2, 3, 1}
    {
        const int d0_n[4] = {4, 2, 3, 1};
        const uint8_t d0_lmh[4] = {1, 1, 0, 1};
        const auto d0 = xe2::q4_mtp_plan_depth_chunks(d0_n, d0_lmh, 4);
        assert(d0.size() == 1);
        assert(d0[0].n_slots == 4 && d0[0].m_tot == 10 && d0[0].lmh_slots == 3);
        assert(d0[0].contiguous_state_lanes == true);
        assert(d0[0].direct_lmh_rows == false);
        assert(d0[0].row_base[0] == 0 && d0[0].last_row[0] == 3 && d0[0].lmh_row[0] == 0);
        assert(d0[0].row_base[1] == 4 && d0[0].last_row[1] == 5 && d0[0].lmh_row[1] == 1);
        assert(d0[0].row_base[2] == 6 && d0[0].last_row[2] == 8 && d0[0].lmh_row[2] == -1);
        assert(d0[0].row_base[3] == 9 && d0[0].last_row[3] == 9 && d0[0].lmh_row[3] == 2);

        // Depth d=1: only slots 0 and 3 remain (k_want > 1) -> non-contiguous state_lanes {0, 3}!
        const int d1_n[4] = {1, 0, 0, 1};
        const uint8_t d1_lmh[4] = {1, 0, 0, 1};
        const auto d1 = xe2::q4_mtp_plan_depth_chunks(d1_n, d1_lmh, 4);
        assert(d1.size() == 1);
        assert(d1[0].n_slots == 2 && d1[0].m_tot == 2 && d1[0].lmh_slots == 2);
        assert(d1[0].contiguous_state_lanes == false);
        assert(d1[0].direct_lmh_rows == true);
        assert(d1[0].src_idx[0] == 0 && d1[0].state_lane[0] == 0);
        assert(d1[0].src_idx[1] == 3 && d1[0].state_lane[1] == 3);

        // Depth d=2: only slot 0 remains
        const int d2_n[4] = {1, 0, 0, 0};
        const uint8_t d2_lmh[4] = {1, 0, 0, 0};
        const auto d2 = xe2::q4_mtp_plan_depth_chunks(d2_n, d2_lmh, 4);
        assert(d2.size() == 1 && d2[0].n_slots == 1 && d2[0].state_lane[0] == 0);
    }

    // Overflow d0 chunking (> 16 total rows): {6, 6, 6} -> 2 chunks ({6,6}=12, {6}=6)
    {
        const int n[3] = {6, 6, 6};
        const uint8_t lmh[3] = {1, 1, 1};
        const auto ch = xe2::q4_mtp_plan_depth_chunks(n, lmh, 3, 16);
        assert(ch.size() == 2);
        assert(ch[0].n_slots == 2 && ch[0].m_tot == 12 && ch[0].state_lane[0] == 0 && ch[0].state_lane[1] == 1);
        assert(ch[1].n_slots == 1 && ch[1].m_tot == 6 && ch[1].state_lane[0] == 2 && !ch[1].contiguous_state_lanes);
    }

    // Fail-closed invalid inputs
    {
        const int bad_n[1] = {17};
        const uint8_t lmh[1] = {1};
        assert(throws_fail_closed([&]() { (void)xe2::q4_mtp_plan_depth_chunks(bad_n, lmh, -1); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_mtp_plan_depth_chunks(nullptr, lmh, 1); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_mtp_plan_depth_chunks(bad_n, nullptr, 1); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_mtp_plan_depth_chunks(bad_n, lmh, 1, 16); }));
        assert(throws_fail_closed([&]() { (void)xe2::q4_mtp_plan_depth_chunks(bad_n, lmh, 1, 0); }));
    }

    // End-to-end stateful CPU reference: slot-major serial MTP vs depth-major batched MTP
    // with per-slot KV history, heterogeneous d0 lengths, k=0 sync slot, and mixed greedy + seeded sampling!
    struct SimSlot {
        std::vector<int> d0_toks;
        std::vector<int> d0_pos;
        std::vector<float> h_save; // [n_d0]
        int k_want = 0;
        int cur_pos = 0;
        bool sampled = false;
        uint32_t seed = 0;
    };
    std::vector<SimSlot> sims = {
        {{11, 22, 33}, {10, 11, 12}, {0.3f, -0.4f, 0.7f}, 3, 13, false, 101},
        {{44},         {20},         {0.9f},              1, 21, true,  202},
        {{55, 66},     {30, 31},     {-0.2f, 0.5f},       0, 32, false, 303}, // sync-only!
        {{77, 88},     {40, 41},     {0.1f, -0.8f},       2, 42, true,  404},
    };

    auto mtp_step_cell = [](float& kv_acc, int tok, int pos, float h_in) -> float {
        // Deterministic per-slot recurrent state + token/pos mix
        const float mix = std::sin((float)tok * 0.13f + (float)pos * 0.07f) + 0.5f * h_in;
        kv_acc = 0.85f * kv_acc + mix;
        return std::tanh(kv_acc + 0.25f * mix);
    };
    auto pick_tok = [](float h_out, bool sampled, std::mt19937& prng) -> int {
        const int base = (int)(std::fabs(h_out) * 1000.0f) % 500;
        if (!sampled) return base;
        return (base + (int)(prng() % 17u)) % 500;
    };

    // Serial execution (slot-major)
    std::vector<float> ser_kv(4, 0.0f), ser_h(4, 0.0f);
    std::vector<std::vector<int>> ser_drafts(4);
    for (int i = 0; i < 4; ++i) {
        std::mt19937 prng(sims[i].seed);
        float h_last = 0.0f;
        for (size_t r = 0; r < sims[i].d0_toks.size(); ++r) {
            h_last = mtp_step_cell(ser_kv[i], sims[i].d0_toks[r], sims[i].d0_pos[r], sims[i].h_save[r]);
        }
        ser_h[i] = h_last;
        if (sims[i].k_want > 0) {
            int t0 = pick_tok(h_last, sims[i].sampled, prng);
            ser_drafts[i].push_back(t0);
            for (int d = 1; d < sims[i].k_want; ++d) {
                h_last = mtp_step_cell(ser_kv[i], ser_drafts[i].back(), sims[i].cur_pos + d - 1, h_last);
                ser_h[i] = h_last;
                ser_drafts[i].push_back(pick_tok(h_last, sims[i].sampled, prng));
            }
        }
    }

    // Batched execution (depth-major using q4_mtp_plan_depth_chunks + state_lane routing)
    std::vector<float> bat_kv(4, 0.0f), bat_h_lanes(4, 0.0f);
    std::vector<std::vector<int>> bat_drafts(4);
    std::vector<std::mt19937> bat_prngs;
    for (int i = 0; i < 4; ++i) bat_prngs.emplace_back(sims[i].seed);

    std::array<int, 4> d0_n{};
    std::array<uint8_t, 4> d0_w{};
    int max_k = 0;
    for (int i = 0; i < 4; ++i) {
        d0_n[i] = (int)sims[i].d0_toks.size();
        d0_w[i] = sims[i].k_want > 0 ? 1u : 0u;
        max_k = std::max(max_k, sims[i].k_want);
    }
    int passes = 0;
    for (const auto& ch : xe2::q4_mtp_plan_depth_chunks(d0_n.data(), d0_w.data(), 4)) {
        ++passes;
        std::vector<float> lmh_h((size_t)ch.lmh_slots);
        for (int s = 0; s < ch.n_slots; ++s) {
            const int i = ch.src_idx[(size_t)s];
            float h_last = 0.0f;
            for (size_t r = 0; r < sims[i].d0_toks.size(); ++r) {
                h_last = mtp_step_cell(bat_kv[i], sims[i].d0_toks[r], sims[i].d0_pos[r], sims[i].h_save[r]);
            }
            bat_h_lanes[(size_t)ch.state_lane[(size_t)s]] = h_last;
            if (ch.want_lmh[(size_t)s]) lmh_h[(size_t)ch.lmh_row[(size_t)s]] = h_last;
        }
        for (int s = 0; s < ch.n_slots; ++s) {
            if (!ch.want_lmh[(size_t)s]) continue;
            const int i = ch.src_idx[(size_t)s];
            bat_drafts[i].push_back(pick_tok(lmh_h[(size_t)ch.lmh_row[(size_t)s]], sims[i].sampled, bat_prngs[i]));
        }
    }
    for (int d = 1; d < max_k; ++d) {
        std::array<int, 4> dn_n{};
        std::array<uint8_t, 4> dn_w{};
        for (int i = 0; i < 4; ++i) {
            if (sims[i].k_want > d) { dn_n[i] = 1; dn_w[i] = 1u; }
        }
        for (const auto& ch : xe2::q4_mtp_plan_depth_chunks(dn_n.data(), dn_w.data(), 4)) {
            ++passes;
            std::vector<float> lmh_h((size_t)ch.lmh_slots);
            for (int s = 0; s < ch.n_slots; ++s) {
                const int i = ch.src_idx[(size_t)s];
                const int lane = ch.state_lane[(size_t)s];
                const float h_in = bat_h_lanes[(size_t)lane];
                const float h_out = mtp_step_cell(bat_kv[i], bat_drafts[i].back(), sims[i].cur_pos + d - 1, h_in);
                bat_h_lanes[(size_t)lane] = h_out;
                lmh_h[(size_t)ch.lmh_row[(size_t)s]] = h_out;
            }
            for (int s = 0; s < ch.n_slots; ++s) {
                const int i = ch.src_idx[(size_t)s];
                bat_drafts[i].push_back(pick_tok(lmh_h[(size_t)ch.lmh_row[(size_t)s]], sims[i].sampled, bat_prngs[i]));
            }
        }
    }

    assert(passes == 3); // 3 batched passes instead of 7 serial passes (and 3 vs 12 for uniform C=4, K=3)!
    for (int i = 0; i < 4; ++i) {
        assert(bat_drafts[i] == ser_drafts[i]);
        assert(std::memcmp(&bat_kv[i], &ser_kv[i], sizeof(float)) == 0);
        assert(std::memcmp(&bat_h_lanes[i], &ser_h[i], sizeof(float)) == 0);
    }
    std::printf("[PASS] test_mtp_batch_planner_and_parity (ndiff=0 across greedy, sampled, k=0 sync & non-contiguous lanes)\n");
}

} // namespace

int main() {
    test_env_switches();
    test_dflash_batch_planner();
    test_compact_head_split();
    test_dflash_batched_bit_exact_reference();
    test_mtp_batch_planner_and_parity();
    std::printf("ALL BATCHED SPECULATIVE DRAFTING CPU TESTS PASSED!\n");
    return 0;
}
