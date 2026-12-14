// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "sampling_params.hpp"
#include "sampler_logprobs.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace xe2 {


// What an engine's GPU top-p readback returns: the topk kernels plus kernels/xe2_ops.cl logit_mass_f32_stage1/2.
struct GpuTop64Mass {
    static constexpr int K = 64;
    static constexpr int kMassWorkGroups = 128;  // logit_mass_f32_stage1 grid (256 lanes each); see logit_mass_rel_bound
    float val[K];           // the K largest logits, value descending, ties by lower id
    int idx[K];
    float mass = 0.0f;         // float sum of exp((v - max) / T) over finite v > max - 30 T
    bool row_has_nan = false;  // the top-k order is then not trusted
};

// Bound on |M_ref - M_gpu| / M_gpu, where M_ref is the double sum sample_one forms (weights by CPU expf, descending
// order) and M_gpu the float GpuTop64Mass::mass of the same row. Every weight is positive, so a float sum along any
// binary tree in which no term passes more than d roundings is within gamma_d = d u / (1 - d u) of its exact value
// (u = 2^-24). The kernels give d = (L - 1) + 15 + 15 (stage 1: L = ceil(V / (num_wg * 256)) terms per lane in
// order, then two 16-value sub-group sums, each at most 15 roundings deep in any order) + (L2 - 1) + 15 + 15
// (stage 2, L2 = ceil(num_wg / 256)). Each GPU weight differs from the CPU expf weight by at most 4 ulp <= 8u
// relative (OpenCL exp <= 3 ulp, glibc expf < 1 ulp; the argument (v - max) * (1 / T) rounds identically). A
// contracted cutoff may move terms of weight < 1e-13 in or out, and M >= 1 (the maximum contributes exp(0) = 1):
// V * 1e-13 relative. The double reference sum adds V * 2^-53. Second-order terms are covered by the 1.01 factor.
inline double logit_mass_rel_bound(int V, int num_wg = GpuTop64Mass::kMassWorkGroups) {
    const double u = 0x1p-24;
    const long lanes = (long)num_wg * 256;
    const long L = (V + lanes - 1) / lanes, L2 = (num_wg + 255) / 256;
    const double d = (double)((L - 1) + 30 + (L2 - 1) + 30);
    const double gamma = d * u / (1.0 - d * u);
    return 1.01 * (gamma + 8.0 * u + (double)V * 1e-13 + (double)V * 0x1p-53);
}

class Sampler {
    std::mt19937_64 rng_;
    std::vector<std::pair<int, float>> active_;
    std::vector<uint32_t> keys_, keys_tmp_;  // keep_nucleus scratch

    TokenPenaltyState penalties_;
    std::vector<float> adjusted_logits_;
    TokenLogprobInfo report_;

    const float* adjusted(const float* logits, int vocab, const SamplingParams& p, int* out_suppress_id = nullptr) {
        if (out_suppress_id) *out_suppress_id = -1;
        const bool suppress = p.suppressed_token_id >= 0 && p.suppressed_token_id < vocab;
        if (!p.has_penalties()) {
            if (suppress && out_suppress_id && !p.reports_logprobs()) {
                // Avoid copying the entire 248K-float logit row just to mask one suppressed token.
                *out_suppress_id = p.suppressed_token_id;
                return logits;
            }
            if (!suppress) return logits;
        }
        adjusted_logits_.assign(logits, logits + vocab);
        penalties_.apply_to_logits(adjusted_logits_.data(), vocab, p);
        if (suppress) adjusted_logits_[(size_t)p.suppressed_token_id] = -std::numeric_limits<float>::infinity();
        return adjusted_logits_.data();
    }

    int record(int token, const SamplingParams& p) {
        if (p.has_penalties()) penalties_.push_generated(token, p);
        return token;
    }

    // Exact argmax matching GPU kernels (strictly finite preference, tie-break lowest index).
    static int argmax_finite(const float* logits, int V, int suppress_id = -1) {
        int best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (i == suppress_id) continue;
            float v = logits[i];
            if (std::isfinite(v) && v > best_v) {
                best_v = v;
                best = i;
            }
        }
        return best;
    }

    // Build normalized target distribution over finite logits > max - 30*T
    // (exp(-30) ~= 9.36e-14, well below FP32 mantissa precision).
    // Applies optional top_k and top_p filtering identically to HuggingFace/vLLM.
    void build_dist(const float* logits, int V, const SamplingParams& p, int suppress_id = -1) {
        active_.clear();
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < V; ++i) {
            if (i == suppress_id) continue;
            float v = logits[i];
            if (std::isfinite(v) && v > mx) mx = v;
        }
        if (!std::isfinite(mx)) {
            active_.emplace_back(0, 1.0f);
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float cutoff = mx - 30.0f * p.temperature;
        const bool min_p_enabled = p.min_p > 0.0f;
        const float threshold = min_p_enabled
            ? std::max(cutoff, mx + p.temperature * std::log(p.min_p)) : cutoff;
        // A denormal temperature overflows 1/T to inf and (v - mx) * inf is NaN at v == mx, which would
        // poison every weight: that is greedy in practice, so sample greedily.
        if (!std::isfinite(inv_t)) {
            active_.emplace_back(argmax_finite(logits, V, suppress_id), 1.0f);
            return;
        }
        const auto by_weight = [](const auto& a, const auto& b) {
            return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
        };
        if (p.top_k > 0 && p.top_k <= 256) {
            // Exact monotonicity fast path: since i visits 0..V-1 in ascending order (new i > any existing id),
            // a candidate can displace the K-th worst (w_id, w_ew) iff its FP32 exp weight is strictly greater
            // (ew > w_ew), which requires v > w_logit. That skips ~99.9% of std::exp() calls while staying
            // 100% bit-identical to computing exp() on all V logits and sorting by (ew desc, id asc).
            const size_t K = (size_t)p.top_k;
            struct HeapElem { int id; float ew; float logit; };
            std::vector<HeapElem> heap;
            heap.reserve(K);
            bool heapified = false;
            const auto worse = [](const HeapElem& a, const HeapElem& b) {
                return (a.ew != b.ew) ? (a.ew > b.ew) : (a.id < b.id);
            };
            for (int i = 0; i < V; ++i) {
                if (i == suppress_id) continue;
                const float v = logits[i];
                if (!std::isfinite(v) || !(min_p_enabled ? v >= threshold : v > threshold)) continue;
                if (heap.size() < K) {
                    heap.push_back({i, std::exp((v - mx) * inv_t), v});
                } else {
                    if (!heapified) {
                        std::make_heap(heap.begin(), heap.end(), worse);
                        heapified = true;
                    }
                    if (v > heap.front().logit) {
                        const float ew = std::exp((v - mx) * inv_t);
                        if (ew > heap.front().ew) {
                            std::pop_heap(heap.begin(), heap.end(), worse);
                            heap.back() = {i, ew, v};
                            std::push_heap(heap.begin(), heap.end(), worse);
                        }
                    }
                }
            }
            if (heap.empty()) {
                active_.emplace_back(argmax_finite(logits, V, suppress_id), 1.0f);
                return;
            }
            for (const auto& e : heap) active_.emplace_back(e.id, e.ew);
            // Match exact reference order: only sort when top_k actually truncated (>K survivors) or top_p < 1.
            if (heapified || p.top_p < 1.0f) {
                std::sort(active_.begin(), active_.end(), by_weight);
            }
        } else {
            for (int i = 0; i < V; ++i) {
                if (i == suppress_id) continue;
                float v = logits[i];
                if (std::isfinite(v) && (min_p_enabled ? v >= threshold : v > threshold)) {
                    active_.emplace_back(i, std::exp((v - mx) * inv_t));
                }
            }
            if (active_.empty()) {
                active_.emplace_back(argmax_finite(logits, V, suppress_id), 1.0f);
                return;
            }
            // Weight descending, then token id ascending: a strict total order (ids are unique), so a partial sort
            // keeps exactly the elements, in exactly the order, that a full sort would put first.
            if (p.top_k > 0 && p.top_k < (int)active_.size()) {
                std::partial_sort(active_.begin(), active_.begin() + p.top_k, active_.end(), by_weight);
                active_.resize((size_t)p.top_k);
            } else if (p.top_p < 1.0f) {
                const double kept = keep_nucleus(p.top_p);
                const float inv_kept = (kept > 0.0) ? (float)(1.0 / kept) : 1.0f;
                for (auto& kv : active_) kv.second *= inv_kept;
                return;
            }
        }
        double sum = 0.0;
        for (const auto& kv : active_) sum += kv.second;
        if (p.top_p < 1.0f && active_.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            const double thresh = (double)p.top_p * sum;
            for (size_t i = 0; i < active_.size(); ++i) {
                cum += active_[i].second;
                keep = i + 1;
                if (cum >= thresh) break;
            }
            active_.resize(keep);
            sum = cum;
        }
        const float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
        for (auto& kv : active_) kv.second *= inv_sum;
    }

    // Ascending LSD radix sort of 32-bit keys, 11 + 11 + 10 bits; a pass whose digit is the same for every key is skipped.
    static void radix_sort_u32(std::vector<uint32_t>& a, std::vector<uint32_t>& tmp) {
        const size_t n = a.size();
        if (n < 2) return;
        tmp.resize(n);
        static constexpr int kShift[3] = {0, 11, 22};
        uint32_t cnt[3][2048] = {};
        for (uint32_t k : a) {
            ++cnt[0][k & 2047u];
            ++cnt[1][(k >> 11) & 2047u];
            ++cnt[2][k >> 22];
        }
        for (int pass = 0; pass < 3; ++pass) {
            uint32_t* c = cnt[pass];
            const int sh = kShift[pass];
            if (c[(a[0] >> sh) & 2047u] == n) continue;
            uint32_t run = 0;
            for (int d = 0; d < 2048; ++d) { const uint32_t x = c[d]; c[d] = run; run += x; }
            for (uint32_t k : a) tmp[c[(k >> sh) & 2047u]++] = k;
            a.swap(tmp);
        }
    }

    // Top-p over every entry of active_ (no top_k cut). A full (weight desc, id asc) sort of 131K-248K entries cost
    // ~10 ms per row at T = 1. Only two things depend on that order: the running double sum, which needs just the
    // weights in descending order, and which entries the cut keeps. So this sorts the 32-bit weights alone (positive
    // finite floats order like their bit patterns), sums them and finds the cut as the full sort would, then sorts only
    // the entries whose weight reaches the cut weight. active_ ends up holding exactly the entries, in exactly the
    // order, that the full sort followed by the cut kept. Returns their sum (the whole sum when one entry remains).
    double keep_nucleus(float top_p) {
        const size_t n = active_.size();
        keys_.resize(n);
        for (size_t i = 0; i < n; ++i) keys_[i] = std::bit_cast<uint32_t>(active_[i].second);
        radix_sort_u32(keys_, keys_tmp_);
        double sum = 0.0;
        for (size_t i = n; i-- > 0;) sum += std::bit_cast<float>(keys_[i]);
        if (n < 2) return sum;
        const double thresh = (double)top_p * sum;
        double cum = 0.0;
        size_t keep = 0;
        while (keep < n) {
            cum += std::bit_cast<float>(keys_[n - 1 - keep]);
            ++keep;
            if (cum >= thresh) break;
        }
        const float w_cut = std::bit_cast<float>(keys_[n - keep]);
        const auto mid = std::partition(active_.begin(), active_.end(), [w_cut](const auto& kv) { return kv.second >= w_cut; });
        std::sort(active_.begin(), mid, [](const auto& a, const auto& b) {
            return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
        });
        active_.resize(keep);
        return cum;
    }

    int draw_from_active() {
        double tot = 0.0;
        for (const auto& kv : active_) tot += kv.second;
        // !(x > 0) also rejects NaN, which would otherwise make the uniform draw undefined.
        if (!(tot > 0.0) || !std::isfinite(tot)) return active_[0].first;
        std::uniform_real_distribution<double> uni(0.0, tot);
        double r = uni(rng_);
        double acc = 0.0;
        int last = active_[0].first;
        for (const auto& kv : active_) {
            last = kv.first;
            acc += kv.second;
            if (r < acc) return kv.first;
        }
        return last;
    }

    void build_dist_from_topk(const float* vals, const int* idxs, int K, const SamplingParams& p) {
        active_.clear();
        if (K <= 0) { active_.emplace_back(0, 1.0f); return; }
        float mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < K; ++i) {
            if (std::isfinite(vals[i]) && vals[i] > mx) mx = vals[i];
        }
        if (!std::isfinite(mx)) { active_.emplace_back(idxs[0], 1.0f); return; }
        const float inv_t = 1.0f / p.temperature;
        const float cutoff = mx - 30.0f * p.temperature;
        const bool min_p_enabled = p.min_p > 0.0f;
        const float threshold = min_p_enabled
            ? std::max(cutoff, mx + p.temperature * std::log(p.min_p)) : cutoff;
        if (!std::isfinite(inv_t)) { active_.emplace_back(idxs[0], 1.0f); return; } // see build_dist()
        for (int i = 0; i < K; ++i) {
            float v = vals[i];
            if (std::isfinite(v) && (min_p_enabled ? v >= threshold : v > threshold)) {
                active_.emplace_back(idxs[i], std::exp((v - mx) * inv_t));
            }
        }
        if (active_.empty()) { active_.emplace_back(idxs[0], 1.0f); return; }
        std::sort(active_.begin(), active_.end(),
                  [](const auto& a, const auto& b) {
                      return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                  });
        if (p.top_k > 0 && p.top_k < (int)active_.size()) active_.resize((size_t)p.top_k);
        double sum = 0.0;
        for (const auto& kv : active_) sum += kv.second;
        if (p.top_p < 1.0f && active_.size() > 1) {
            double cum = 0.0;
            size_t keep = 0;
            const double thresh = (double)p.top_p * sum;
            for (size_t i = 0; i < active_.size(); ++i) {
                cum += active_[i].second;
                keep = i + 1;
                if (cum >= thresh) break;
            }
            active_.resize(keep);
            sum = cum;
        }
        const float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
        for (auto& kv : active_) kv.second *= inv_sum;
    }

    bool reject_sample_active(int draft_tok, const int* q_ids, const float* q_probs, int n_q,
                              int& replacement_tok) {
        double p_d = 0.0;
        for (const auto& kv : active_) {
            if (kv.first == draft_tok) { p_d = kv.second; break; }
        }
        double q_d = 0.0;
        for (int j = 0; j < n_q; ++j) {
            if (q_ids[j] == draft_tok) { q_d = q_probs[j]; break; }
        }
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double u = uni(rng_);
        if (q_d > 0.0 && u * q_d < p_d) {
            return true;
        }
        // Residual distribution: r(t) = max(0, p(t) - q(t))
        double r_tot = 0.0;
        for (auto& kv : active_) {
            double qv = 0.0;
            for (int j = 0; j < n_q; ++j) {
                if (q_ids[j] == kv.first) { qv = q_probs[j]; break; }
            }
            double rv = (double)kv.second - qv;
            kv.second = (rv > 0.0) ? (float)rv : 0.0f;
            r_tot += kv.second;
        }
        if (r_tot <= 1e-12) {
            // Degenerate FP rounding boundary (p == q): accept/emit draft_tok
            replacement_tok = draft_tok;
            return true;
        }
        double r = uni(rng_) * r_tot;
        double acc = 0.0;
        int last = active_[0].first;
        for (const auto& kv : active_) {
            if (kv.second <= 0.0f) continue;
            last = kv.first;
            acc += kv.second;
            if (r < acc) { replacement_tok = kv.first; return false; }
        }
        replacement_tok = last;
        return false;
    }

public:
    explicit Sampler(uint64_t seed = 42) : rng_(seed) { active_.reserve(1024); }

    Sampler(const SamplingParams& p, const std::vector<int>& prompt) : Sampler(p.seed) {
        if (p.repetition_penalty != 1.0f) penalties_.seed_prompt(prompt);
    }

    const TokenLogprobInfo* logprobs(const SamplingParams& p) const {
        return p.reports_logprobs() ? &report_ : nullptr;
    }

    int sample_one(const float* logits, int V, const SamplingParams& p) {
        int suppress_id = -1;
        logits = adjusted(logits, V, p, &suppress_id);
        const bool greedy = p.temperature <= 0.0f;
        int choice;
        if (greedy) {
            choice = argmax_finite(logits, V, suppress_id);
        } else {
            build_dist(logits, V, p, suppress_id);
            choice = draw_from_active();
        }
        if (p.reports_logprobs()) set_token_logprobs(report_, choice, p.logprob_top, logits, V);
        return record(choice, p);
    }

    // Advances the sampler over grammar-forced rows (exactly one finite logit) that jump-forward emits without
    // sampling, exactly as sample_one() advances on such a row: one RNG draw per row unless greedy
    // (build_dist() keeps the single survivor at weight 1 on every branch and draw_from_active() draws once),
    // and the penalty count of each token. Logprob reports need the row's logits, so they throw.
    void advance_forced_draws(std::span<const int> forced, const SamplingParams& p) {
        if (p.reports_logprobs()) throw std::logic_error("jump-forward cannot report logprobs for forced rows");
        for (const int token : forced) {
            if (!(p.temperature <= 0.0f)) {
                std::uniform_real_distribution<double> uni(0.0, 1.0);
                (void)uni(rng_);
            }
            record(token, p);
        }
    }

    // Top-p sampling from the GPU top-64 instead of the whole vocabulary. Valid only for the settings below: there
    // sample_one keeps every finite logit v > max - 30 T, sorts them by (weight exp((v - max) / T) desc, id asc),
    // cuts at the first prefix whose double sum reaches top_p x (the double sum of all kept weights) and draws once.
    // This builds the same weights for the 64 listed logits in the same order and draws only when both facts below
    // are proven; otherwise it draws nothing and returns false, and the caller runs sample_one on the full row.
    //  1. The cut lands on the same prefix for every total mass inside the error bound of the GPU float sum
    //     (logit_mass_rel_bound): the prefix sums are the reference's own, only the total is uncertain.
    //  2. The last kept weight is strictly greater than the weight of the 64th logit. Every token past the 64 has a
    //     logit <= the 64th, so (expf is monotone here: no inversion in an exhaustive scan of every float in [-104, 0] on glibc; the C
    //     standard does not promise it, so a libm without that property would need this rechecked) a weight <= the
    //     64th weight: none of them, and no weight tie with a lower token id, can enter that prefix. This holds
    //     whatever order the top-k kernel gives equal logits.
    static bool nucleus_from_topk_ok(const SamplingParams& p) {
        return p.temperature > 0.0f && p.top_k == 0 && p.top_p > 0.0f && p.top_p < 1.0f && p.min_p <= 0.0f && !p.has_penalties() &&
               !p.reports_logprobs() && p.suppressed_token_id < 0;
    }
    bool sample_nucleus_from_topk(const GpuTop64Mass& g, int V, const SamplingParams& p, int& out_token) {
        if (!nucleus_from_topk_ok(p)) throw std::logic_error("sample_nucleus_from_topk: unsupported sampling settings");
        const float inv_t = 1.0f / p.temperature;
        if (!std::isfinite(inv_t) || g.row_has_nan || !(g.mass > 0.0f) || !std::isfinite(g.mass)) return false;
        for (int i = 0; i < GpuTop64Mass::K; ++i) {
            if (!std::isfinite(g.val[i])) return false;  // fewer than 64 finite logits (the top-k kernels drop non-finite ones): full row
        }
        const float mx = g.val[0];
        const float cutoff = mx - 30.0f * p.temperature;
        active_.clear();
        for (int i = 0; i < GpuTop64Mass::K; ++i) {
            if (g.val[i] > cutoff) active_.emplace_back(g.idx[i], std::exp((g.val[i] - mx) * inv_t));
        }
        std::sort(active_.begin(), active_.end(), [](const auto& a, const auto& b) {
            return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
        });
        const double err = logit_mass_rel_bound(V);
        const double mass = (double)g.mass;
        const double thresh_lo = (double)p.top_p * (mass * (1.0 - err));
        const double thresh_hi = (double)p.top_p * (mass * (1.0 + err));
        double cum = 0.0;
        size_t keep = 0;
        while (keep < active_.size() && cum < thresh_lo) cum += active_[keep++].second;
        if (cum < thresh_hi) return false;  // past the 64 values, or the cut depends on the rounding of the mass
        const float last = g.val[GpuTop64Mass::K - 1];
        const float w_out = last > cutoff ? std::exp((last - mx) * inv_t) : 0.0f;
        if (!(active_[keep - 1].second > w_out)) return false;  // a token past the 64 could enter the prefix
        active_.resize(keep);
        const float inv_sum = (float)(1.0 / cum);
        for (auto& kv : active_) kv.second *= inv_sum;
        out_token = record(draw_from_active(), p);
        return true;
    }

    // Exact lossless Target-Sample Matching against a point-mass draft candidate:
    //   Draw sampled ~ p_target(logits).
    //   Accept iff sampled == draft_tok; otherwise emit sampled.
    // Properties:
    //   1. Marginal output distribution is identically p_target (zero division / residual drift).
    //   2. Acceptance rate equals p_target(draft_tok) (optimal for any deterministic/argmax draft).
    //   3. Consumes exactly 1 RNG draw per output position -> when target verify logits are
    //      M-invariant (verified ndiff=0 on Inkling-2-Mini M=1..14), speculative decode produces
    //      the exact same token stream bit-for-bit as serial decode for the same seed. When target
    //      reduction splits vary with batch max_pos (e.g., Gemma-4 FlashDecoding split boundaries),
    //      the marginal output distribution remains exact while tie-adjacent draws may differ.
    bool verify_draft_token(const float* logits, int V, int draft_tok,
                            const SamplingParams& p, int& replacement_tok) {
        int sampled = sample_one(logits, V, p);
        if (sampled == draft_tok) return true;
        replacement_tok = sampled;
        return false;
    }

    // Exact sampling from pre-extracted GPU top-K pairs (exact whenever p.top_k > 0 && p.top_k <= K).
    int sample_from_topk(const float* vals, const int* idxs, int K, const SamplingParams& p) {
        if (p.temperature <= 0.0f) return (K > 0) ? idxs[0] : 0;
        build_dist_from_topk(vals, idxs, K, p);
        return draw_from_active();
    }

    bool verify_draft_token_topk(const float* vals, const int* idxs, int K, int draft_tok,
                                 const SamplingParams& p, int& replacement_tok) {
        int sampled = sample_from_topk(vals, idxs, K, p);
        if (sampled == draft_tok) return true;
        replacement_tok = sampled;
        return false;
    }

    // Build filtered (temp/top_k/top_p) distribution over GPU top-K pairs, export (out_ids, out_probs)
    // summing to 1.0, and draw one token from it (for lossless Leviathan/Chen proposal sampling).
    int sample_topk_with_probs(const float* vals, const int* idxs, int K, const SamplingParams& p,
                               std::vector<int>& out_ids, std::vector<float>& out_probs) {
        out_ids.clear();
        out_probs.clear();
        if (p.temperature <= 0.0f || K <= 0) {
            int tok = (K > 0) ? idxs[0] : 0;
            out_ids.push_back(tok);
            out_probs.push_back(1.0f);
            return tok;
        }
        build_dist_from_topk(vals, idxs, K, p);
        out_ids.reserve(active_.size());
        out_probs.reserve(active_.size());
        for (const auto& kv : active_) {
            out_ids.push_back(kv.first);
            out_probs.push_back(kv.second);
        }
        return draw_from_active();
    }

    // Standard Leviathan/Chen (2023) lossless speculative rejection sampling against a sparse
    // realized draft distribution q = {(q_ids[j], q_probs[j]), j=0..n_q-1}.
    // Guarantees exact marginal output distribution == p_target (zero bias).
    bool verify_draft_token_dist(const float* logits, int V, int draft_tok,
                                 const int* q_ids, const float* q_probs, int n_q,
                                 const SamplingParams& p, int& replacement_tok) {
        if (p.temperature <= 0.0f) return verify_draft_token(logits, V, draft_tok, p, replacement_tok);
        build_dist(adjusted(logits, V, p), V, p);
        const bool accepted = reject_sample_active(draft_tok, q_ids, q_probs, n_q, replacement_tok);
        record(accepted ? draft_tok : replacement_tok, p);
        return accepted;
    }

    bool verify_draft_token_dist_topk(const float* vals, const int* idxs, int K, int draft_tok,
                                      const int* q_ids, const float* q_probs, int n_q,
                                      const SamplingParams& p, int& replacement_tok) {
        if (p.temperature <= 0.0f) {
            int g = (K > 0) ? idxs[0] : 0;
            if (g == draft_tok) return true;
            replacement_tok = g;
            return false;
        }
        build_dist_from_topk(vals, idxs, K, p);
        return reject_sample_active(draft_tok, q_ids, q_probs, n_q, replacement_tok);
    }

    // Sample a token from a small candidate score vector (e.g. 16 DFlash-2 candidates) and
    // return the normalized probabilities q_probs[0..n-1].
    int sample_small_logits(const float* scores, int n, float temp, float* out_probs) {
        float mx = -std::numeric_limits<float>::infinity();
        int best = 0;
        for (int i = 0; i < n; ++i) {
            if (std::isfinite(scores[i]) && scores[i] > mx) { mx = scores[i]; best = i; }
        }
        // A denormal or NaN temperature overflows 1/T to inf or NaN, and (best - mx) * inf is NaN; T < 1e-6 is
        // greedy in practice. All of them draw the argmax and report the one-hot law they drew from.
        const float inv_t = 1.0f / temp;
        if (temp <= 0.0f || !std::isfinite(mx) || !std::isfinite(inv_t) || inv_t > 1e6f) {
            for (int i = 0; i < n; ++i) out_probs[i] = (i == best) ? 1.0f : 0.0f;
            return best;
        }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            float v = std::isfinite(scores[i]) ? std::exp((scores[i] - mx) * inv_t) : 0.0f;
            out_probs[i] = v;
            sum += v;
        }
        double inv_s = (sum > 0.0) ? (1.0 / sum) : 1.0;
        for (int i = 0; i < n; ++i) out_probs[i] = (float)(out_probs[i] * inv_s);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        double r = uni(rng_);
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            acc += out_probs[i];
            if (r < acc) return i;
        }
        // float rounding left r above the summed mass: take the argmax, which always has q > 0 (the last
        // candidate may have q = 0, and a draft with q = 0 is never accepted).
        return best;
    }

    // Same as sample_small_logits, but also applies sp.top_k and sp.top_p truncation so the draft proposal
    // support matches the target's nucleus/top-k support (100% distribution-exact under Leviathan rejection).
    int sample_small_logits_filtered(const float* scores, int n, const SamplingParams& sp, float* out_probs) {
        if (sp.temperature <= 0.0f || n <= 1) return sample_small_logits(scores, n, sp.temperature, out_probs);
        float mx = -std::numeric_limits<float>::infinity();
        int best = 0;
        for (int i = 0; i < n; ++i) {
            if (std::isfinite(scores[i]) && scores[i] > mx) { mx = scores[i]; best = i; }
        }
        const float inv_t = 1.0f / sp.temperature;
        if (!std::isfinite(mx) || !std::isfinite(inv_t) || inv_t > 1e6f) {
            for (int i = 0; i < n; ++i) out_probs[i] = (i == best) ? 1.0f : 0.0f;
            return best;
        }
        int order[64];
        const int lim = std::min(n, 64);
        for (int i = 0; i < lim; ++i) order[i] = i;
        std::sort(order, order + lim, [&](int a, int b) {
            const float va = std::isfinite(scores[a]) ? scores[a] : -std::numeric_limits<float>::infinity();
            const float vb = std::isfinite(scores[b]) ? scores[b] : -std::numeric_limits<float>::infinity();
            return va > vb;
        });
        int keep_n = lim;
        if (sp.top_k > 0 && sp.top_k < keep_n) keep_n = sp.top_k;
        double sum = 0.0;
        double w[64];
        for (int j = 0; j < keep_n; ++j) {
            const int idx = order[j];
            w[j] = std::isfinite(scores[idx]) ? std::exp((double)(scores[idx] - mx) * (double)inv_t) : 0.0;
            sum += w[j];
        }
        if (sum <= 0.0) {
            for (int i = 0; i < n; ++i) out_probs[i] = (i == best) ? 1.0f : 0.0f;
            return best;
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            double kept_sum = 0.0;
            int cut = keep_n;
            for (int j = 0; j < keep_n; ++j) {
                const double p = w[j] / sum;
                if (j > 0 && cum >= (double)sp.top_p) { cut = j; break; }
                cum += p;
                kept_sum += w[j];
            }
            keep_n = std::max(1, cut);
            sum = kept_sum;
        }
        for (int i = 0; i < n; ++i) out_probs[i] = 0.0f;
        const double inv_s = 1.0 / sum;
        for (int j = 0; j < keep_n; ++j) out_probs[order[j]] = (float)(w[j] * inv_s);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double r = uni(rng_);
        double acc = 0.0;
        for (int j = 0; j < keep_n; ++j) {
            acc += out_probs[order[j]];
            if (r < acc) return order[j];
        }
        return order[0];
    }
};

} // namespace xe2
