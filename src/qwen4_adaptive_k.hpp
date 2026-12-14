// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace xe2 {

// XE_ADAPTIVE_K_U: price verify rows by the expert union U(M) as well as by M. Unset, empty or "0": off (the
// policy is the M-only policy, bit for bit). "1": on. Any other value stops startup.
inline bool adaptive_k_u_enabled() {
    const char* v = std::getenv("XE_ADAPTIVE_K_U");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) return false;
    if (std::strcmp(v, "1") == 0) return true;
    throw std::runtime_error("Fail-closed: XE_ADAPTIVE_K_U must be 0 or 1 (got '" + std::string(v) + "')");
}

// Expected distinct experts that m rows touch in one MoE layer when each row picks k of e experts uniformly at
// random: e * (1 - (1 - k/e)^m). Qwen4 (e = 256, k = 8): U(1) = 8, U(4) = 30.5, U(8) = 57.4, U(16) = 102.
inline double expected_unique_experts(int m, int e = 256, int k = 8) {
    if (m < 1 || e < 1 || k < 1 || k > e) return 0.0;
    return (double)e * (1.0 - std::pow(1.0 - (double)k / (double)e, (double)m));
}

// Device-side 16-byte unique-expert bitmap contract (mirrors qwen4_ue_mark_bitmap + qwen4_ue_popcount_clear).
// Each layer occupies 16 uint32 words = 512 bits (covers E <= 512: Qwen4 E=256, Flash-Next E=512).
// Popcount-and-clear zeroes the bitmap in place so recorded command lists are 100% replay-safe.
inline constexpr int kUeBitmapWordsPerLayer = 16;
inline constexpr int kUeBitmapMaxExperts = kUeBitmapWordsPerLayer * 32;

struct UeBitmapSummary {
    uint32_t sum = 0;
    uint32_t min_u = 0;
    uint32_t max_u = 0;
    uint32_t active_layers = 0;

    int rounded_mean() const noexcept {
        if (active_layers == 0) return 0;
        return static_cast<int>((static_cast<uint64_t>(sum) + active_layers / 2u) / active_layers);
    }
};

inline void ue_bitmap_mark_layer(uint32_t* bitmap, int layer, const int* topk_ids, int P, int E) noexcept {
    if (!bitmap || !topk_ids || layer < 0 || P <= 0 || E <= 0) return;
    const int cap = std::min(E, kUeBitmapMaxExperts);
    uint32_t* row = bitmap + static_cast<size_t>(layer) * kUeBitmapWordsPerLayer;
    for (int i = 0; i < P; ++i) {
        const int e = topk_ids[i];
        if (e >= 0 && e < cap) {
            row[e >> 5] |= (1u << (e & 31));
        }
    }
}

inline UeBitmapSummary ue_bitmap_popcount_and_clear(uint32_t* bitmap, int num_layers) noexcept {
    UeBitmapSummary out{};
    if (!bitmap || num_layers <= 0) return out;
    uint32_t umin = 0xFFFFFFFFu;
    for (int layer = 0; layer < num_layers; ++layer) {
        uint32_t* row = bitmap + static_cast<size_t>(layer) * kUeBitmapWordsPerLayer;
        uint32_t u = 0;
        for (int w = 0; w < kUeBitmapWordsPerLayer; ++w) {
            const uint32_t bits = row[w];
            if (bits != 0u) {
                u += static_cast<uint32_t>(std::popcount(bits));
                row[w] = 0u;
            }
        }
        if (u > 0u) {
            out.sum += u;
            umin = std::min(umin, u);
            out.max_u = std::max(out.max_u, u);
            out.active_layers += 1u;
        }
    }
    out.min_u = (out.active_layers > 0u) ? umin : 0u;
    return out;
}

// T = 1 softmax probability of the best finite score in a DFlash-2 selector row: the drafter's own
// confidence in that step. 0 when no score is finite. Under greedy decoding the chosen candidate is the
// best one, so this is also the T = 1 probability of the chosen candidate.
inline float top_prob_t1(const float* scores, int n) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(scores[i]) && scores[i] > mx) mx = scores[i];
    }
    if (!std::isfinite(mx)) return 0.0f;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (std::isfinite(scores[i])) sum += std::exp((double)scores[i] - (double)mx);
    }
    return (float)(1.0 / sum);
}

// Wall time of one DFlash-2 step: verify time by row count M = 1 + k, plus the fixed part (draft + commit +
// ingest). It belongs to the machine and the checkpoint, not to a request, so the drafter owns one and the
// policies of all requests and slots read it.
//
// It also carries what a k costs the first time. The target records one verify command list per M, depth bucket
// and slot, and pays for it on first use: startup records them for positions below 8192 only. With several
// drafting slots the list is keyed on the whole row mix. The drafter reports both facts (note_submit,
// note_finish) before the policy chooses.
//
// Each M keeps an EMA (0.25) of the median of its last 3 samples, so one slow step never reaches it. A bin
// counts as measured from its third sample. The newest measurement wins: measured bins on either side are
// clipped to keep the curve non-decreasing in M (a bin the policy stopped visiting cannot hold the others up).
// Unmeasured bins are interpolated between measured ones; outside the measured range they keep the prior's
// shape scaled to the nearest measured bin. With no measured bin the curve is the prior.
class Qwen4VerifyCost {
public:
    static constexpr int kMinM = 2, kMaxM = 16;
    // Recording one verify list, ms. 2x B70, 2026-12-08: three of them cost ~78 ms of a 56-step run.
    static constexpr double kRecordMs = 25.0;

    // Priors for M = 2..16 in ms, Arc Pro B70, Qwen4-35B-A3B-XeBit4.9, 2026-12-08. They only start the model:
    // three samples of an M replace its entry. M = 2..7 and 9..16 extrapolate the measured slopes.
    //   1x : endpoints from M = 1 serial (8.3 ms wall) and M = 8 verify (13.6 ms GPU active); +0.85 ms/row.
    //   TP : 2x B70. Slope 0.27 ms per row from the M = 4 and M = 8 timestamp profiles. The M = 8 level is
    //        anchored on the 10.1 ms mean verify wall time of a K = 7 run, whose mix of M was not logged.
    //
    // Expert-union split (used only under XE_ADAPTIVE_K_U=1). The MoE part of the M = 16 prior is 67% on 1 GPU
    // (about 15 of 22.4 ms: 102 experts x 40 layers x 1.93 MB at 520 GB/s) and 57.5% on TP = 2 (8.8 of 15.3 ms),
    // both derived, not measured per M. Below M = 16 it follows the random-routing union U(M) / U(16).
    explicit Qwen4VerifyCost(int tp_world) : fixed_prior_(tp_world > 1 ? 1.5 : 1.7) {
        static constexpr double one[kBins] = {
            9.20, 10.00, 10.85, 11.70, 12.55, 13.40, 14.25,
            15.10, 15.95, 16.80, 17.65, 18.50, 19.35, 20.20, 21.05
        };
        static constexpr double tp[kBins] = {
            8.55, 8.82, 9.10, 9.37, 9.64, 9.91, 10.18,
            10.45, 10.72, 10.99, 11.26, 11.53, 11.80, 12.07, 12.34
        };
        for (int i = 0; i < kBins; ++i) prior_[i] = ver_[i] = tp_world > 1 ? tp[i] : one[i];
        moe_ref_ms_ = (tp_world > 1 ? 0.575 : 0.67) * prior_[kBins - 1];
    }

    // One step that recorded no command list: m_ver verify rows took verify_ms, the rest of the step fixed_ms.
    // XE_ADAPTIVE_K_U=1 passes the step's locality rho = U_measured / U_random(m_ver): the sample is moved to
    // rho = 1 before it enters its bin, so the curve stays the random-routing curve ver_ms_at() prices from.
    // rho <= 0: the step has no expert telemetry, and the sample enters as measured.
    void observe(int m_ver, double verify_ms, double fixed_ms, double rho) {
        if (m_ver >= kMinM && m_ver <= kMaxM && usable(verify_ms) && rho > 0.0 && std::isfinite(rho)) {
            verify_ms -= moe_ms(m_ver) * (std::clamp(rho, kRhoMin, kRhoMax) - 1.0);
        }
        observe(m_ver, verify_ms, fixed_ms);
    }

    void observe(int m_ver, double verify_ms, double fixed_ms) {
        if (usable(fixed_ms)) fixed_.add(fixed_ms);
        if (m_ver < kMinM || m_ver > kMaxM || !usable(verify_ms)) return;
        const int i = m_ver - kMinM;
        bin_[i].add(verify_ms);
        if (!bin_[i].measured()) return;
        for (int j = 0; j < kBins; ++j) {
            if (j == i || !bin_[j].measured()) continue;
            bin_[j].value = j < i ? std::min(bin_[j].value, bin_[i].value) : std::max(bin_[j].value, bin_[i].value);
        }
        rebuild();
    }

    double ver_ms(int m) const { return ver_[std::clamp(m, kMinM, kMaxM) - kMinM]; }
    // MoE part of ver_ms(m) under random routing: moe_ref_ms * U(m) / U(16).
    double moe_ms(int m) const {
        m = std::clamp(m, kMinM, kMaxM);
        return moe_ref_ms_ * expected_unique_experts(m) / expected_unique_experts(kMaxM);
    }
    // Verify time of m rows whose experts overlap with locality rho (1 = random routing, < 1 = rows share
    // experts): V(m, rho) = ver_ms(m) + moe_ms(m) * (rho - 1), i.e. the dense part plus rho * the MoE part.
    // A row never makes a verify cheaper: where the TP prior's slope (0.27 ms/row) is below the MoE union's
    // slope at small M, the curve is held at its value for m - 1.
    double ver_ms_at(int m, double rho) const {
        m = std::clamp(m, kMinM, kMaxM);
        rho = std::clamp(rho, kRhoMin, kRhoMax);
        double v = 0.0;
        for (int j = kMinM; j <= m; ++j) v = std::max(v, ver_ms(j) + moe_ms(j) * (rho - 1.0));
        return v;
    }
    static constexpr double kRhoMin = 0.35, kRhoMax = 1.15;
    double fixed_ms() const { return fixed_.measured() ? fixed_.value : fixed_prior_; }
    int samples(int m) const { return bin_[std::clamp(m, kMinM, kMaxM) - kMinM].n; }
    // A slot's draft was submitted. The submits between two finishes are the slots of one round.
    void note_submit() {
        if (round_done_) { slots_ = 0; round_done_ = false; }
        ++slots_;
    }
    // A slot's draft is about to be chosen from. Bit k of `recorded`: the target already holds the list that
    // verifies k drafts at this depth; a target that records no lists passes every bit.
    void note_finish(unsigned recorded) {
        round_done_ = true;
        recorded_ = recorded;
    }
    unsigned recorded() const { return recorded_; }
    int drafting_slots() const { return slots_; }

private:
    static constexpr int kBins = kMaxM - kMinM + 1;
    static constexpr double kTimeAlpha = 0.25;

    struct MedianEma {
        double last[3] = {};
        double value = 0.0;
        int n = 0;
        bool measured() const { return n >= 3; }
        void add(double x) {
            last[n % 3] = x;
            if (++n < 3) return;
            const double med = std::max(std::min(last[0], last[1]), std::min(std::max(last[0], last[1]), last[2]));
            value = n == 3 ? med : value + kTimeAlpha * (med - value);
        }
    };

    static bool usable(double ms) { return ms > 0.0 && std::isfinite(ms); }

    void rebuild() {
        int lo = -1; // the measured bin below i
        for (int i = 0; i < kBins; ++i) {
            if (!bin_[i].measured()) continue;
            const double v = bin_[i].value;
            for (int j = lo + 1; j < i; ++j) {
                ver_[j] = lo < 0 ? prior_[j] * (v / prior_[i])
                                 : bin_[lo].value + (v - bin_[lo].value) * (double)(j - lo) / (double)(i - lo);
            }
            ver_[i] = v;
            lo = i;
        }
        for (int j = lo + 1; lo >= 0 && j < kBins; ++j) ver_[j] = prior_[j] * (bin_[lo].value / prior_[lo]);
    }

    double prior_[kBins] = {};
    double ver_[kBins] = {};
    double fixed_prior_;
    double moe_ref_ms_ = 0.0;
    unsigned recorded_ = ~0u;
    int slots_ = 0;
    bool round_done_ = false;
    MedianEma bin_[kBins];
    MedianEma fixed_;
};

// XE_DFLASH_ADAPTIVE_K=1: how many of the k_cap drafts of a step the target verifies.
//
//   E_tok(k) = 1 + sum_{j<k} prod_{d<=j} p_hat[d]       expected tokens a step emits when it verifies k drafts
//   score(k) = E_tok(k) / (fixed_ms + ver_ms(k + 1))     tokens per ms, from Qwen4VerifyCost
//   p_hat[d] = clamp(0.55 ema_acc[d] + 0.45 conf[d], 0.05, 0.98)
//
// ema_acc[d] is the accept rate at depth d given that depth d was verified: prior 0.78 worth 4 observations,
// then an EMA (0.12). The first 3 steps verify every draft. Every 64th step is a probe, alternating between
// every draft and half of them: the cost model needs two different M to learn the slope, and a policy that
// settled on one k would otherwise never measure another.
//
// The candidates are {1, 2, 3, 5, 7} plus k_cap. One whose list is not recorded yet becomes available only
// after the steps so far would have saved kRecordMs with it (rent or buy), so a short run records no more lists
// than a fixed k and a long run still moves to the better k. Probes never record one. When no candidate is
// recorded, a step has to record some list, and all of them are available. With two or more drafting slots the
// policy verifies k_cap: one list per row mix, and the drafter cannot see which mixes are recorded.
//
// Exactness. Which drafts are verified is a stopping rule: verifying depth d may depend only on what is fixed
// before draft d is drawn, i.e. history and conf[0..d], where conf[d] is top_prob_t1 of the row draft d is
// drawn from (a function of drafts 0..d-1). choose() therefore walks the candidates in order and, at k = d,
// compares stopping with the best candidate above d, taking p_hat of depths past d from history alone. Which
// candidates exist depends on history only (recorded lists and savings of earlier steps).
// Looking at draft d's own probability, or at a later row (which depends on draft d), conditions the test at
// depth d on its own draw and biases sampled output (tests/test_wave3_cpu.cpp measures both). Greedy output
// is the same for every k, as long as the verify rows are M-invariant.
//
// XE_ADAPTIVE_K_U=1 (enable_expert_union): verify rows are priced at the request's expert locality,
// cost.ver_ms_at(M, rho), instead of cost.ver_ms(M). rho is an EMA (0.25) of clamp(U / U_random(M), 0.35, 1.15)
// over finished verify steps (observe_experts), so it is history only and the stopping rule stays exact.
// Code that reuses experts across rows (rho ~ 0.65) makes extra rows cheaper and raises k; prose (rho ~ 1) does
// not. Off, the policy calls cost.ver_ms() exactly as before.
class Qwen4AdaptiveK {
public:
    static constexpr int kMaxK = Qwen4VerifyCost::kMaxM - 1;  // drafts per step (block_size - 1)
    static constexpr int kWarmupSteps = 3;
    static constexpr int kProbePeriod = 64;
    static constexpr unsigned kCandidates = 0xAAAEu; // bit k: {1, 2, 3, 5, 7, 9, 11, 13, 15}

    Qwen4AdaptiveK() {
        for (int d = 0; d < kMaxK; ++d) ema_acc_[d] = kAccPrior;
    }

    // Turns on expert-union pricing for a target with `experts` routed experts, `top_k` per row.
    void enable_expert_union(int experts, int top_k) {
        if (experts < 2 || top_k < 1 || top_k >= experts) {
            throw std::runtime_error("Fail-closed: XE_ADAPTIVE_K_U=1 needs a MoE target (experts=" +
                                     std::to_string(experts) + ", top_k=" + std::to_string(top_k) + ")");
        }
        u_experts_ = experts;
        u_top_k_ = top_k;
    }
    bool expert_union() const { return u_experts_ > 0; }

    // Locality of one finished verify step of m_ver rows, from VerifyFeedback::unique_experts (mean over layers).
    // Returns the step's clamped rho, or 0 when the sample carries no information (off, M < 2, no telemetry).
    double observe_experts(int m_ver, int unique_experts) {
        if (!expert_union() || m_ver < 2 || unique_experts <= 0) return 0.0;
        const double u_rand = expected_unique_experts(m_ver, u_experts_, u_top_k_);
        const double r = std::clamp((double)unique_experts / u_rand, Qwen4VerifyCost::kRhoMin, Qwen4VerifyCost::kRhoMax);
        rho_ = rho_n_++ == 0 ? r : rho_ + kRhoAlpha * (r - rho_);
        return r;
    }
    double rho() const { return rho_; }
    int rho_samples() const { return rho_n_; }

    // conf[0..k_cap-1]: top_prob_t1 of each step's selector row (propose's conf_out). Returns k in [1, k_cap].
    int choose(const float* conf, int k_cap, const Qwen4VerifyCost& cost) {
        k_cap = std::clamp(k_cap, 1, kMaxK);
        const int step = steps_++;
        if (step < kWarmupSteps || cost.drafting_slots() > 1) return k_cap;

        const unsigned cand = (kCandidates & upto(k_cap)) | (1u << k_cap);
        const unsigned ready = cand & cost.recorded();
        unsigned avail = ready ? ready : cand;
        for (unsigned m = cand & ~avail; m; m &= m - 1) {
            const int k = std::countr_zero(m);
            if (saved_ms_[k] >= Qwen4VerifyCost::kRecordMs) avail |= 1u << k;
        }

        int k = std::countr_zero(avail);
        if (step % kProbePeriod == 0) {
            const unsigned half = avail & upto(std::max(1, k_cap / 2));
            if ((step / kProbePeriod) % 2) k = highest(avail);
            else if (half) k = highest(half);
        } else {
            double p[kMaxK];
            for (int d = 0; d < k_cap; ++d) p[d] = blend(ema_acc_[d], ema_acc_[d]); // not reached yet: history only
            p[0] = blend(ema_acc_[0], conf[0]);
            int seen = 0; // p[0..seen] include this step's confidence
            for (unsigned m = avail & (avail - 1); m; m &= m - 1) {
                while (seen < k) { ++seen; p[seen] = blend(ema_acc_[seen], conf[seen]); }
                const double stop = score(p, k, cost);
                double cont = 0.0;
                for (unsigned a = m; a; a &= a - 1) cont = std::max(cont, score(p, std::countr_zero(a), cost));
                if (!(cont > stop)) break; // ties stop: the shorter verify
                k = std::countr_zero(m);
            }
        }

        if (!((cost.recorded() >> k) & 1u)) saved_ms_[k] = 0.0; // this step records it
        // What each unavailable candidate would have saved on this step. It only affects later steps, so every
        // confidence of this step may enter.
        if (cand & ~avail) {
            double p[kMaxK];
            for (int d = 0; d < k_cap; ++d) p[d] = blend(ema_acc_[d], conf[d]);
            const double rate = score(p, k, cost);
            for (unsigned m = cand & ~avail; m; m &= m - 1) {
                const int a = std::countr_zero(m);
                const double ms = cost.fixed_ms() + ver(cost, a + 1);
                saved_ms_[a] += std::max(0.0, expected_tokens(p, a) / rate - ms);
            }
        }
        return k;
    }

    // Exact stopping-rule decision for 2-Block Chained DFlash-2: given Block 1 confidences conf_b1[0..k1-1]
    // (all fixed BEFORE draft d_{k1-1} is drawn, preserving zero sampling bias!) and Block 2 draft cost draft2_ms,
    // returns the optimal Block 2 length k2 in [0..k2_cap] maximizing expected tok/ms (0 = skip Block 2).
    int should_chain_block2(const float* conf_b1, int k1, int k2_cap, double draft2_ms,
                            const Qwen4VerifyCost& cost) const {
        if (k1 < 1 || k2_cap < 1 || k1 + k2_cap > kMaxK) return 0;
        // Guard against wasting a 2nd GPU draft pass when the boundary token d_{k1-1} is highly uncertain.
        // Still a strict stopping rule: conf_b1[k1-1] is fixed BEFORE draft d_{k1-1} is drawn.
        if (conf_b1 && conf_b1[k1 - 1] < 0.35f) return 0;
        const double fixed = cost.fixed_ms();
        double reach = 1.0, e_tok = 1.0;
        for (int d = 0; d < k1; ++d) {
            const double pd = conf_b1 ? blend(ema_acc_[d], conf_b1[d]) : blend(ema_acc_[d], ema_acc_[d]);
            reach *= pd;
            e_tok += reach;
        }
        const double base_score = e_tok / (fixed + ver(cost, k1 + 1));
        double best_score = base_score;
        int best_k2 = 0;
        // Predict Block-2 per-token acceptance by blending per-depth EMA with Block-1's tail confidence
        // (both known strictly before draft d_{k1-1} is drawn, preserving zero sampling bias).
        double tail_conf = ema_acc_[k1 - 1];
        if (conf_b1) {
            const int t0 = std::max(0, k1 - 3);
            double sum = 0.0;
            for (int d = t0; d < k1; ++d) sum += (double)conf_b1[d];
            tail_conf = std::min((double)conf_b1[k1 - 1], sum / (double)(k1 - t0));
        }
        const double d2 = std::max(0.0, draft2_ms);
        for (int j = 1; j <= k2_cap; ++j) {
            const double pd = blend(ema_acc_[k1 + j - 1], tail_conf);
            reach *= pd;
            e_tok += reach;
            const double s = e_tok / (fixed + d2 + ver(cost, k1 + j + 1));
            if (s > best_score) {
                best_score = s;
                best_k2 = j;
            }
        }
        return best_k2;
    }

    // After Block 2 has proposed k2_cap tokens with conf_b2[0..k2_cap-1], choose the optimal prefix [1..k2_cap]
    // using the exact stopping rule (walking depths in order, never peeking at a draft's own draw).
    int choose_block2_prefix(const float* conf_b1, int k1, const float* conf_b2, int k2_cap,
                             double draft2_ms, const Qwen4VerifyCost& cost) const {
        k2_cap = std::clamp(k2_cap, 1, kMaxK - k1);
        const double fixed = cost.fixed_ms() + std::max(0.0, draft2_ms);
        double p[kMaxK];
        for (int d = 0; d < k1; ++d) p[d] = conf_b1 ? blend(ema_acc_[d], conf_b1[d]) : blend(ema_acc_[d], ema_acc_[d]);
        for (int j = 0; j < k2_cap; ++j) p[k1 + j] = blend(ema_acc_[k1 + j], ema_acc_[k1 + j]);
        if (conf_b2) p[k1] = blend(ema_acc_[k1], conf_b2[0]);
        int k2 = 1;
        for (int j = 1; j < k2_cap; ++j) {
            if (conf_b2) p[k1 + j] = blend(ema_acc_[k1 + j], conf_b2[j]);
            double reach = 1.0, e_tok = 1.0, stop = 0.0, cont = 0.0;
            for (int i = 0; i < k1 + k2_cap; ++i) {
                reach *= p[i];
                e_tok += reach;
                if (i + 1 == k1 + j) stop = e_tok / (fixed + ver(cost, k1 + j + 1));
                else if (i + 1 > k1 + j) cont = std::max(cont, e_tok / (fixed + ver(cost, i + 2)));
            }
            if (!(cont > stop)) break;
            k2 = j + 1;
        }
        return k2;
    }

    // Zero-GPU-cost suffix extension after k1 neural drafts: chooses s in [0..suffix_avail] maximizing tok/ms.
    int choose_suffix_ext(const float* conf_b1, int k1, int suffix_avail, int match_len,
                          const Qwen4VerifyCost& cost) const {
        const int cap = std::min(suffix_avail, kMaxK - k1);
        if (k1 < 1 || cap <= 0) return 0;
        const double fixed = cost.fixed_ms();
        double reach = 1.0, e_tok = 1.0;
        for (int d = 0; d < k1; ++d) {
            const double pd = conf_b1 ? blend(ema_acc_[d], conf_b1[d]) : blend(ema_acc_[d], ema_acc_[d]);
            reach *= pd;
            e_tok += reach;
        }
        const double suf_prior = std::clamp(0.55 + 0.08 * (double)match_len, 0.60, 0.96);
        double best_score = e_tok / (fixed + ver(cost, k1 + 1));
        int best_s = 0;
        for (int j = 1; j <= cap; ++j) {
            const double pd = std::clamp(0.50 * ema_acc_[k1 + j - 1] + 0.50 * suf_prior, 0.10, 0.98);
            reach *= pd;
            e_tok += reach;
            const double s = e_tok / (fixed + ver(cost, k1 + j + 1));
            if (s > best_score) {
                best_score = s;
                best_s = j;
            }
        }
        return best_s;
    }

    // A step verified k drafts and accepted n_acc of them: depths 0..n_acc-1 accepted, depth n_acc rejected.
    void observe(int k, int n_acc) {
        const int last = std::min({n_acc, k - 1, kMaxK - 1});
        for (int d = 0; d <= last; ++d) {
            const double w = std::max(kAccAlpha, 1.0 / (kAccPriorN + n_obs_[d] + 1));
            ema_acc_[d] += w * ((d < n_acc ? 1.0 : 0.0) - ema_acc_[d]);
            ++n_obs_[d];
        }
    }

    double ema_acc(int d) const { return ema_acc_[d]; }

private:
    static constexpr double kAccPrior = 0.78, kAccPriorN = 4.0, kAccAlpha = 0.12, kRhoAlpha = 0.25;

    static unsigned upto(int k) { return ((2u << k) - 1u) & ~1u; } // bits 1..k
    static int highest(unsigned m) { return std::bit_width(m) - 1; }

    static double expected_tokens(const double* p, int k) {
        double reach = 1.0, e_tok = 1.0;
        for (int j = 0; j < k; ++j) { reach *= p[j]; e_tok += reach; }
        return e_tok;
    }
    double ver(const Qwen4VerifyCost& cost, int m) const {
        return expert_union() ? cost.ver_ms_at(m, rho_) : cost.ver_ms(m);
    }
    double score(const double* p, int k, const Qwen4VerifyCost& cost) const {
        return expected_tokens(p, k) / (cost.fixed_ms() + ver(cost, k + 1));
    }

    static double blend(double acc, double conf) {
        if (!(conf >= 0.0)) conf = 0.0; // NaN
        return std::clamp(0.55 * acc + 0.45 * conf, 0.05, 0.98);
    }

    double ema_acc_[kMaxK] = {};
    int n_obs_[kMaxK] = {};
    double saved_ms_[kMaxK + 1] = {}; // [k]: time k would have saved while its list was missing
    int steps_ = 0;
    int u_experts_ = 0, u_top_k_ = 0; // > 0: XE_ADAPTIVE_K_U=1
    double rho_ = 1.0;
    int rho_n_ = 0;
};

// XE_DFLASH_LOCALITY_K: unset = auto (on when every condition below holds), 0 = off, 1 = on or stop startup.
enum class LocalityKMode { Auto, Off, On };
inline LocalityKMode locality_k_mode() {
    const char* v = std::getenv("XE_DFLASH_LOCALITY_K");
    if (v == nullptr || v[0] == '\0') return LocalityKMode::Auto;
    if (std::strcmp(v, "0") == 0) return LocalityKMode::Off;
    if (std::strcmp(v, "1") == 0) return LocalityKMode::On;
    throw std::runtime_error("Fail-closed: XE_DFLASH_LOCALITY_K must be 0 or 1 (got '" + std::string(v) + "')");
}

// The serving facts the C = 1 locality ceiling needs. Every one must hold; the first that does not is the reason.
struct LocalityKInputs {
    LocalityKMode mode = LocalityKMode::Auto;
    bool expert_union = false;  // XE_ADAPTIVE_K_U=1
    bool adaptive_k = true;     // XE_DFLASH_ADAPTIVE_K is not 0
    int max_concurrent = 1;
    bool moe_cache = false;     // --moe-cache-slots / host offload active
    int gpus = 1;               // --tp * --pp
    int block_size = 0;         // drafter block_size (0 = unknown)
    int dflash_k = 7;           // --dflash-k or its default
    bool dflash_k_set = false;  // the user pinned --dflash-k: it stays a hard ceiling
};

struct LocalityKPlan {
    int base = 0;       // ceiling while locality is not confirmed (--dflash-k)
    int full = 0;       // ceiling once it is: min(block_size - 1, 15); == base when off
    const char* why_off = nullptr;
    bool on() const { return full > base; }
};

// Throws when XE_DFLASH_LOCALITY_K=1 asks for the ceiling and a condition fails (fail-closed); auto stays off quietly.
inline LocalityKPlan plan_locality_k(const LocalityKInputs& in) {
    LocalityKPlan p;
    p.base = p.full = in.dflash_k;
    const int full = std::min(in.block_size - 1, Qwen4AdaptiveK::kMaxK);
    if (in.mode == LocalityKMode::Off) p.why_off = "XE_DFLASH_LOCALITY_K=0";
    else if (!in.expert_union) p.why_off = "needs XE_ADAPTIVE_K_U=1";
    else if (!in.adaptive_k) p.why_off = "needs XE_DFLASH_ADAPTIVE_K on";
    else if (in.max_concurrent != 1) p.why_off = "C >= 2 keeps the swarm caps";
    else if (in.moe_cache) p.why_off = "the MoE expert cache keeps K <= --dflash-k";
    else if (in.gpus != 1) p.why_off = "needs one GPU (no --tp / --pp)";
    else if (in.dflash_k_set) p.why_off = "--dflash-k pins the ceiling";
    else if (full <= in.dflash_k) p.why_off = "needs a drafter block_size >= 9";
    if (p.why_off == nullptr) {
        p.full = full;
    } else if (in.mode == LocalityKMode::On) {
        throw std::runtime_error(std::string("Fail-closed: XE_DFLASH_LOCALITY_K=1: ") + p.why_off);
    }
    return p;
}

// C = 1 locality ceiling: how many drafts one DFlash-2 step may propose. It starts at base and lifts to full while
// the request's verify rows reuse experts (rho EMA < kRhoOn: extra rows cost little MoE traffic) and drafts reach
// the end of the base ceiling often (tail EMA >= kTailOn). It drops back when rho > kRhoOff or the tail EMA falls
// under kTailOff. A tail sample is a finished step that verified >= base drafts: hit = accepted >= base.
// Inputs are finished steps only, so the ceiling is history and the adaptive stopping rule stays exact; greedy
// output is the same for every ceiling.
class Qwen4LocalityKCeiling {
public:
    static constexpr double kRhoOn = 0.70, kRhoOff = 0.80;
    static constexpr double kTailOn = 0.40, kTailOff = 0.25, kTailAlpha = 0.125;
    static constexpr int kMinSamples = 8;

    Qwen4LocalityKCeiling(int base, int full) : base_(base), full_(std::max(base, full)) {}

    int cap() const { return lifted_ ? full_ : base_; }
    bool lifted() const { return lifted_; }
    int lifts() const { return lifts_; }
    double tail() const { return tail_; }

    // A finished step: k drafts verified, n_acc accepted. rho / rho_samples: Qwen4AdaptiveK::rho() / rho_samples().
    void observe(int k, int n_acc, double rho, int rho_samples) {
        if (full_ == base_) return;
        if (k >= base_) {
            const double hit = n_acc >= base_ ? 1.0 : 0.0;
            tail_ = tail_n_++ == 0 ? hit : tail_ + kTailAlpha * (hit - tail_);
        }
        const bool ready = tail_n_ >= kMinSamples && rho_samples >= kMinSamples;
        if (!lifted_) {
            if (ready && rho < kRhoOn && tail_ >= kTailOn) {
                lifted_ = true;
                ++lifts_;
            }
        } else if (rho > kRhoOff || tail_ < kTailOff) {
            lifted_ = false;
        }
    }

private:
    int base_, full_;
    bool lifted_ = false;
    int lifts_ = 0;
    double tail_ = 0.0;
    int tail_n_ = 0;
};

} // namespace xe2
