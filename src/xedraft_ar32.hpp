// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure CPU host runtime for the XeDraft-AR32 sequential causal micro-decoder and 16K O(1) hash-indexed
// suffix-copy ring. Header-only with no Level-Zero dependency so src/qwen4_dflash2.cpp and CPU parity
// tests (tests/test_xedraft_ar32_cpu.cpp) execute identical AVX2/scalar math.
// Uses runtime __attribute__((target("avx2,fma"))) dispatch (portable -O3 builds get full AVX2 speed)
// and optional load-time per-row INT8 packing (4x smaller L2/L3 footprint -> ~0.10 ms per 7-step round).

#include "dspine_b16.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define XE2_AR32_X86_SIMD 1
#include <immintrin.h>
#endif

namespace xe2 {

inline void xedraft_ar32_fail(const std::string& msg) {
    throw std::runtime_error("Fail-closed XeDraft-AR32: " + msg);
}

// ============================================================================
// 16,384-token O(1) trigram hash-chained suffix-copy matcher (Host RAM ~192 KB)
// ============================================================================
class XeDraftHashSuffixRing {
public:
    static constexpr uint32_t kDefaultCap = 16384u;
    static constexpr uint32_t kHashBuckets = 65536u;
    static constexpr uint32_t kHashMask = kHashBuckets - 1u;
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;
    static constexpr int kMaxChainWalk = 16;
    static constexpr int kMaxMatchLen = 16;

    explicit XeDraftHashSuffixRing(uint32_t cap = kDefaultCap) { init(cap); }

    void init(uint32_t cap) {
        if (cap < 64u || (cap & (cap - 1u)) != 0u) {
            xedraft_ar32_fail("suffix ring capacity must be a power of 2 >= 64");
        }
        cap_ = cap;
        mask_ = cap - 1u;
        ring_.assign(cap_, 0);
        prev_.assign(cap_, kEmpty);
        head_.assign(kHashBuckets, kEmpty);
        total_ = 0u;
    }

    void reset() {
        std::fill(head_.begin(), head_.end(), kEmpty);
        total_ = 0u;
    }

    uint32_t size() const noexcept { return (total_ < cap_) ? total_ : cap_; }
    uint32_t total_count() const noexcept { return total_; }
    uint32_t capacity() const noexcept { return cap_; }

    int32_t at_abs(uint32_t abs_pos) const noexcept { return ring_[abs_pos & mask_]; }

    int32_t recent(uint32_t back) const noexcept {
        if (back >= size()) return -1;
        return ring_[(total_ - 1u - back) & mask_];
    }

    void append(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        for (int i = 0; i < n; ++i) append_one(toks[i]);
    }

    void append_one(int32_t tok) {
        const uint32_t pos = total_;
        ring_[pos & mask_] = tok;
        ++total_;
        if (pos >= 2u) {
            const uint32_t h = hash3(ring_[(pos - 2u) & mask_], ring_[(pos - 1u) & mask_], tok);
            prev_[pos & mask_] = head_[h];
            head_[h] = pos;
        } else {
            prev_[pos & mask_] = kEmpty;
        }
    }

    void assign(const int32_t* toks, size_t n) {
        reset();
        if (!toks || n == 0) return;
        const size_t start = (n > cap_) ? (n - cap_) : 0;
        for (size_t i = start; i < n; ++i) append_one(toks[i]);
    }

    int32_t match_next(const int32_t* pending, int n_pending, int min_len, int& out_match_len) const noexcept {
        out_match_len = 0;
        if (!pending || n_pending <= 0 || min_len < 3) return -1;
        const uint32_t hist_sz = size();
        if (hist_sz < 4u) return -1;

        auto vget_from_end = [&](int back) -> int32_t {
            if (back < n_pending) return pending[n_pending - 1 - back];
            const uint32_t cb = static_cast<uint32_t>(back - n_pending);
            if (cb >= hist_sz) return -1;
            return ring_[(total_ - 1u - cb) & mask_];
        };

        const int32_t t0 = vget_from_end(0);
        const int32_t t1 = vget_from_end(1);
        const int32_t t2 = vget_from_end(2);
        if (t0 < 0 || t1 < 0 || t2 < 0) return -1;

        const uint32_t min_valid = (total_ > cap_) ? (total_ - cap_) : 0u;
        const uint32_t h = hash3(t2, t1, t0);
        uint32_t cur = head_[h];
        int best_len = 0;
        int32_t best_next = -1;
        int steps = 0;

        while (cur != kEmpty && cur >= min_valid + 2u && steps < kMaxChainWalk) {
            ++steps;
            if (cur + 1u < total_ &&
                ring_[cur & mask_] == t0 &&
                ring_[(cur - 1u) & mask_] == t1 &&
                ring_[(cur - 2u) & mask_] == t2) {
                int ml = 3;
                while (ml < kMaxMatchLen && cur >= min_valid + static_cast<uint32_t>(ml)) {
                    const int32_t vt = vget_from_end(ml);
                    if (vt < 0 || ring_[(cur - static_cast<uint32_t>(ml)) & mask_] != vt) break;
                    ++ml;
                }
                if (ml > best_len) {
                    best_len = ml;
                    best_next = ring_[(cur + 1u) & mask_];
                    if (best_len >= kMaxMatchLen) break;
                }
            }
            const uint32_t nxt = prev_[cur & mask_];
            if (nxt >= cur) break;
            cur = nxt;
        }
        if (best_len >= min_len) {
            out_match_len = best_len;
            return best_next;
        }
        return -1;
    }

private:
    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint32_t x = static_cast<uint32_t>(a) * 2654435761u;
        x ^= static_cast<uint32_t>(b) * 2246822519u + 0x9e3779b9u + (x << 6) + (x >> 2);
        x ^= static_cast<uint32_t>(c) * 3266489917u + 0x9e3779b9u + (x << 6) + (x >> 2);
        return (x ^ (x >> 16)) & kHashMask;
    }

    uint32_t cap_ = kDefaultCap;
    uint32_t mask_ = kDefaultCap - 1u;
    uint32_t total_ = 0u;
    std::vector<int32_t> ring_;
    std::vector<uint32_t> prev_;
    std::vector<uint32_t> head_;
};

// ============================================================================
// Portable Runtime-Dispatched AVX2/FMA + Scalar Math Primitives
// ============================================================================
namespace ar32_detail {

inline bool has_avx2_fma() noexcept {
#if defined(XE2_AR32_X86_SIMD)
    static const bool ok = []() noexcept -> bool {
#if defined(__GNUC__) && !defined(__clang__)
        __builtin_cpu_init();
#endif
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return ok;
#else
    return false;
#endif
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float silu_f32(float x) noexcept { return x * sigmoid_f32(x); }

inline float softplus_f32(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

struct I8Mat {
    int M = 0;
    int K = 0;
    std::vector<int8_t> w;     // [M, K] symmetric per-row INT8
    std::vector<float> scale;  // [M] max_abs / 127.0f
    std::vector<int32_t> rsum; // [M] sum_k w[r, k] (for u8 = i8 + 128 offset correction)

    void quantize_from(const float* src, int rows, int cols) {
        M = rows;
        K = cols;
        w.resize(static_cast<size_t>(M) * K);
        scale.resize(static_cast<size_t>(M));
        rsum.resize(static_cast<size_t>(M));
        for (int r = 0; r < M; ++r) {
            const float* row = src + static_cast<size_t>(r) * K;
            float mx = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float a = std::fabs(row[k]);
                if (a > mx) mx = a;
            }
            const float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
            const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            scale[static_cast<size_t>(r)] = sc;
            int8_t* dst = w.data() + static_cast<size_t>(r) * K;
            int32_t s = 0;
            for (int k = 0; k < K; ++k) {
                int q = static_cast<int>(std::lrintf(row[k] * inv));
                q = std::clamp(q, -127, 127);
                dst[k] = static_cast<int8_t>(q);
                s += q;
            }
            rsum[static_cast<size_t>(r)] = s;
        }
    }
};

inline void bf16_row_to_f32_scalar(const uint16_t* src, float* dst, int n) noexcept {
    for (int i = 0; i < n; ++i) dst[i] = dspine_bf16(src[i]);
}

inline float dot_f32_scalar(const float* a, const float* b, int n) noexcept {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

inline void matvec_f32_scalar(const float* W, const float* x, const float* bias, float* y, int M, int K) noexcept {
    for (int r = 0; r < M; ++r) {
        const float v = dot_f32_scalar(W + static_cast<size_t>(r) * K, x, K);
        y[r] = bias ? (v + bias[r]) : v;
    }
}

inline void matvec_i8_scalar(const I8Mat& W, const float* x, const float* bias, float* y) noexcept {
    float mx = 0.0f;
    for (int k = 0; k < W.K; ++k) {
        const float a = std::fabs(x[k]);
        if (a > mx) mx = a;
    }
    const float sx = (mx > 1e-12f) ? (mx / 127.0f) : 0.0f;
    const float inv_x = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
    int8_t xq[1024];
    for (int k = 0; k < W.K; ++k) {
        xq[k] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(x[k] * inv_x)), -127, 127));
    }
    for (int r = 0; r < W.M; ++r) {
        const int8_t* wr = W.w.data() + static_cast<size_t>(r) * W.K;
        int32_t acc = 0;
        for (int k = 0; k < W.K; ++k) acc += static_cast<int32_t>(wr[k]) * static_cast<int32_t>(xq[k]);
        const float v = static_cast<float>(acc) * (W.scale[static_cast<size_t>(r)] * sx);
        y[r] = bias ? (v + bias[r]) : v;
    }
}

#if defined(XE2_AR32_X86_SIMD)
__attribute__((target("avx2,fma")))
inline void bf16_row_to_f32_avx2(const uint16_t* src, float* dst, int n) noexcept {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u32));
    }
    for (; i < n; ++i) dst[i] = dspine_bf16(src[i]);
}

__attribute__((target("avx2,fma")))
inline float dot_f32_avx2(const float* a, const float* b, int n) noexcept {
    __m256 v0 = _mm256_setzero_ps();
    __m256 v1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
        v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), v1);
    }
    v0 = _mm256_add_ps(v0, v1);
    for (; i + 8 <= n; i += 8) {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float acc = _mm_cvtss_f32(s);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

__attribute__((target("avx2,fma")))
inline float dot_bf16_f32_avx2(const float* a, const uint16_t* b_bf16, int n) noexcept {
    __m256 v0 = _mm256_setzero_ps();
    __m256 v1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i u0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + i));
        __m128i u1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + i + 8));
        __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u0), 16));
        __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u1), 16));
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), f0, v0);
        v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), f1, v1);
    }
    v0 = _mm256_add_ps(v0, v1);
    for (; i + 8 <= n; i += 8) {
        __m128i u0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_bf16 + i));
        __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u0), 16));
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), f0, v0);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float acc = _mm_cvtss_f32(s);
    for (; i < n; ++i) acc += a[i] * dspine_bf16(b_bf16[i]);
    return acc;
}

__attribute__((target("avx2,fma")))
inline float dot_i8_f32_avx2(const float* a, const int8_t* b_i8, int n) noexcept {
    __m256 v0 = _mm256_setzero_ps();
    __m256 v1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_i8 + i));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8)));
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), f0, v0);
        v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), f1, v1);
    }
    v0 = _mm256_add_ps(v0, v1);
    for (; i + 8 <= n; i += 8) {
        __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b_i8 + i));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), f0, v0);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float acc = _mm_cvtss_f32(s);
    for (; i < n; ++i) acc += a[i] * static_cast<float>(b_i8[i]);
    return acc;
}

__attribute__((target("avx2,fma")))
inline float hsum_f32_avx2(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
inline int32_t hsum_i32_avx2(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
inline void matvec_f32_avx2(const float* W, const float* x, const float* bias, float* y, int M, int K) noexcept {
    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const float* w0 = W + static_cast<size_t>(r) * K;
        const float* w1 = w0 + K;
        const float* w2 = w1 + K;
        const float* w3 = w2 + K;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int k = 0;
        for (; k + 8 <= K; k += 8) {
            __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), vx, a3);
        }
        float s0 = hsum_f32_avx2(a0), s1 = hsum_f32_avx2(a1), s2 = hsum_f32_avx2(a2), s3 = hsum_f32_avx2(a3);
        for (; k < K; ++k) {
            const float xv = x[k];
            s0 += w0[k] * xv; s1 += w1[k] * xv; s2 += w2[k] * xv; s3 += w3[k] * xv;
        }
        if (bias) { s0 += bias[r]; s1 += bias[r + 1]; s2 += bias[r + 2]; s3 += bias[r + 3]; }
        y[r] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < M; ++r) {
        const float v = dot_f32_avx2(W + static_cast<size_t>(r) * K, x, K);
        y[r] = bias ? (v + bias[r]) : v;
    }
}

// Fast AVX2 INT8 matvec: quantizes x -> u8 = round(x/sx) + 128 in [1..255], computes 32 MACs/iter via
// _mm256_maddubs_epi16(u8_x, i8_w) + _mm256_madd_epi16(..., ones), then subtracts 128 * rsum[r].
// Requires K % 32 == 0 and K <= 1024 (holds for all AR32 core matrices).
__attribute__((target("avx2,fma")))
inline void matvec_i8_avx2(const I8Mat& W, const float* x, const float* bias, float* y) noexcept {
    const int M = W.M, K = W.K;
    // Find max|x|
    __m256 vmx = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int k = 0; k < K; k += 8) {
        vmx = _mm256_max_ps(vmx, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + k)));
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmx), _mm256_extractf128_ps(vmx, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    const float mx = _mm_cvtss_f32(m128);
    if (mx <= 1e-12f) {
        if (bias) std::memcpy(y, bias, static_cast<size_t>(M) * sizeof(float));
        else std::memset(y, 0, static_cast<size_t>(M) * sizeof(float));
        return;
    }
    // Quantize x -> u8 = round(x / sx) + 64 in [1..127] so |u8 * i8 + u8 * i8| <= 2 * 127 * 127 = 32258 < 32767
    // (100% impossible to saturate _mm256_maddubs_epi16).
    const float sx = mx / 63.0f;
    const float inv_x = 63.0f / mx;
    alignas(32) uint8_t xu[1024];
    const __m256 vinv = _mm256_set1_ps(inv_x);
    const __m256 voff = _mm256_set1_ps(64.0f);
    const __m256 vmin = _mm256_set1_ps(1.0f);
    const __m256 vmax = _mm256_set1_ps(127.0f);
    for (int k = 0; k < K; k += 8) {
        __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(x + k), vinv, voff);
        v = _mm256_min_ps(_mm256_max_ps(v, vmin), vmax);
        __m256i vi = _mm256_cvtps_epi32(v);
        __m128i lo = _mm256_castsi256_si128(vi);
        __m128i hi = _mm256_extracti128_si256(vi, 1);
        __m128i p16 = _mm_packus_epi32(lo, hi);
        __m128i p8 = _mm_packus_epi16(p16, p16);
        std::memcpy(xu + k, &p8, 8);
    }

    const __m256i ones16 = _mm256_set1_epi16(1);

    int r = 0;
    for (; r + 4 <= M; r += 4) {
        const int8_t* w0 = W.w.data() + static_cast<size_t>(r) * K;
        const int8_t* w1 = w0 + K;
        const int8_t* w2 = w1 + K;
        const int8_t* w3 = w2 + K;
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            __m256i vx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xu + k));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + k))), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + k))), ones16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + k))), ones16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + k))), ones16));
        }
        const float v0 = static_cast<float>(hsum_i32_avx2(a0) - 64 * W.rsum[r]) * (W.scale[r] * sx);
        const float v1 = static_cast<float>(hsum_i32_avx2(a1) - 64 * W.rsum[r + 1]) * (W.scale[r + 1] * sx);
        const float v2 = static_cast<float>(hsum_i32_avx2(a2) - 64 * W.rsum[r + 2]) * (W.scale[r + 2] * sx);
        const float v3 = static_cast<float>(hsum_i32_avx2(a3) - 64 * W.rsum[r + 3]) * (W.scale[r + 3] * sx);
        y[r]     = bias ? (v0 + bias[r])     : v0;
        y[r + 1] = bias ? (v1 + bias[r + 1]) : v1;
        y[r + 2] = bias ? (v2 + bias[r + 2]) : v2;
        y[r + 3] = bias ? (v3 + bias[r + 3]) : v3;
    }
    for (; r < M; ++r) {
        const int8_t* wr = W.w.data() + static_cast<size_t>(r) * K;
        __m256i acc = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            __m256i vx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xu + k));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + k))), ones16));
        }
        const float v = static_cast<float>(hsum_i32_avx2(acc) - 64 * W.rsum[r]) * (W.scale[r] * sx);
        y[r] = bias ? (v + bias[r]) : v;
    }
}
#endif

inline void bf16_row_to_f32(const uint16_t* src, float* dst, int n) noexcept {
#if defined(XE2_AR32_X86_SIMD)
    if (has_avx2_fma()) { bf16_row_to_f32_avx2(src, dst, n); return; }
#endif
    bf16_row_to_f32_scalar(src, dst, n);
}

inline float dot_f32(const float* a, const float* b, int n) noexcept {
#if defined(XE2_AR32_X86_SIMD)
    if (has_avx2_fma()) return dot_f32_avx2(a, b, n);
#endif
    return dot_f32_scalar(a, b, n);
}

inline float dot_bf16_f32(const float* a, const uint16_t* b_bf16, int n) noexcept {
#if defined(XE2_AR32_X86_SIMD)
    if (has_avx2_fma()) return dot_bf16_f32_avx2(a, b_bf16, n);
#endif
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * dspine_bf16(b_bf16[i]);
    return acc;
}

inline float dot_i8_f32(const float* a, const int8_t* b_i8, int n) noexcept {
#if defined(XE2_AR32_X86_SIMD)
    if (has_avx2_fma()) return dot_i8_f32_avx2(a, b_i8, n);
#endif
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * static_cast<float>(b_i8[i]);
    return acc;
}

inline void matvec_f32(const float* W, const float* x, const float* bias, float* y, int M, int K) noexcept {
#if defined(XE2_AR32_X86_SIMD)
    if (has_avx2_fma()) { matvec_f32_avx2(W, x, bias, y, M, K); return; }
#endif
    matvec_f32_scalar(W, x, bias, y, M, K);
}

inline void matvec_i8(const I8Mat& W, const float* x, const float* bias, float* y) noexcept {
#if defined(XE2_AR32_X86_SIMD)
    if (has_avx2_fma() && (W.K % 32 == 0) && W.K <= 1024) {
        matvec_i8_avx2(W, x, bias, y);
        return;
    }
#endif
    matvec_i8_scalar(W, x, bias, y);
}

inline void rms_norm_f32(const float* x, const float* w, float* y, int D, float eps = 1e-6f) noexcept {
    const float ss = dot_f32(x, x, D) / static_cast<float>(D);
    const float inv = 1.0f / std::sqrt(ss + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv * w[i];
}

} // namespace ar32_detail

// ============================================================================
// XeDraft-AR32 Weights & Per-Slot Scratch Workspace
// ============================================================================
struct XeDraftAR32Weights {
    int ar_dim = 256;
    int n_heads = 4;
    int ffn_dim = 384;
    int cal_hidden = 64;
    int max_k = 16;
    int vocab_size = 0;
    float rms_eps = 1e-6f;
    bool use_i8_core = false; // populated by prepare_i8()

    // Folded token tables in Host RAM (0 B GPU VRAM):
    std::vector<uint16_t> v_in_bf16;   // [V, D] BF16
    std::vector<uint16_t> v_out_bf16;  // [V, D] BF16
    std::vector<float>    b_out_f32;   // [V] FP32

    // Warm-start history projection
    std::vector<float> w_hist;         // [D, 2*D]
    std::vector<float> rms_hist;       // [D]

    // Depth embedding & input RMSNorm
    std::vector<float> e_depth;        // [max_k, D]
    std::vector<float> rms_in;         // [D]

    // SiLU-GRU cell
    std::vector<float> w_rg;           // [2*D, 2*D]
    std::vector<float> b_rg;           // [2*D]
    std::vector<float> w_h;            // [D, 2*D]
    std::vector<float> b_h;            // [D]

    // 4-Head Causal Prefix Mini-Attention
    std::vector<float> w_q;            // [D, D]
    std::vector<float> w_k;            // [D, D]
    std::vector<float> w_v;            // [D, D]
    std::vector<float> w_o;            // [D, D]

    // SwiGLU FFN
    std::vector<float> w_gate;         // [ffn_dim, 2*D]
    std::vector<float> w_up;           // [ffn_dim, 2*D]
    std::vector<float> w_down;         // [D, ffn_dim]
    std::vector<float> rms_out;        // [D]

    // Multi-Head Bilinear Candidate Scorer
    std::vector<float> w_sel;          // [D, D]
    std::vector<float> w_gamma;        // [n_heads, D]
    std::vector<float> b_gamma;        // [n_heads]

    // Entropy-Adaptive Calibration & Neural Confidence MLP
    static constexpr int kPsiDim = 5;
    std::vector<float> w_cal1;         // [cal_hidden, D + 5]
    std::vector<float> b_cal1;         // [cal_hidden]
    std::vector<float> w_cal2;         // [4, cal_hidden]
    std::vector<float> b_cal2;         // [4]

    // Optional load-time per-row INT8 packed core weights (~1.05 MiB total -> L2/L3 hot!)
    // plus fused QKV / Gate+Up mats and per-row INT8 v_out (~63.5 MiB -> fits L3, 2x fewer cache lines).
    ar32_detail::I8Mat i8_hist, i8_rg, i8_h, i8_q, i8_k, i8_v, i8_qkv, i8_o, i8_gate, i8_up, i8_gate_up, i8_down, i8_sel;
    std::vector<int8_t> v_out_i8;      // [V, D] per-row INT8 (populated by prepare_i8)
    std::vector<float>  v_out_scale;   // [V] max_abs / 127.0f

    void validate() const {
        if (ar_dim <= 0 || (ar_dim % 32) != 0) xedraft_ar32_fail("ar_dim must be a positive multiple of 32");
        if (n_heads <= 0 || (ar_dim % n_heads) != 0) xedraft_ar32_fail("n_heads must divide ar_dim");
        if (ffn_dim <= 0 || (ffn_dim % 32) != 0 || cal_hidden <= 0 || max_k < 1 || vocab_size <= 0) {
            xedraft_ar32_fail("invalid AR32 dimensions (ffn_dim must be a positive multiple of 32)");
        }
        const size_t D = static_cast<size_t>(ar_dim);
        const size_t F = static_cast<size_t>(ffn_dim);
        const size_t C = static_cast<size_t>(cal_hidden);
        const size_t V = static_cast<size_t>(vocab_size);
        auto chk = [](const char* name, size_t got, size_t exp) {
            if (got != exp) {
                xedraft_ar32_fail(std::string(name) + " size mismatch: got " + std::to_string(got) +
                                  ", expected " + std::to_string(exp));
            }
        };
        chk("v_in_bf16", v_in_bf16.size(), V * D);
        chk("v_out_bf16", v_out_bf16.size(), V * D);
        chk("b_out_f32", b_out_f32.size(), V);
        chk("w_hist", w_hist.size(), D * 2 * D);
        chk("rms_hist", rms_hist.size(), D);
        chk("e_depth", e_depth.size(), static_cast<size_t>(max_k) * D);
        chk("rms_in", rms_in.size(), D);
        chk("w_rg", w_rg.size(), 2 * D * 2 * D);
        chk("b_rg", b_rg.size(), 2 * D);
        chk("w_h", w_h.size(), D * 2 * D);
        chk("b_h", b_h.size(), D);
        chk("w_q", w_q.size(), D * D);
        chk("w_k", w_k.size(), D * D);
        chk("w_v", w_v.size(), D * D);
        chk("w_o", w_o.size(), D * D);
        chk("w_gate", w_gate.size(), F * 2 * D);
        chk("w_up", w_up.size(), F * 2 * D);
        chk("w_down", w_down.size(), D * F);
        chk("rms_out", rms_out.size(), D);
        chk("w_sel", w_sel.size(), D * D);
        chk("w_gamma", w_gamma.size(), static_cast<size_t>(n_heads) * D);
        chk("b_gamma", b_gamma.size(), static_cast<size_t>(n_heads));
        chk("w_cal1", w_cal1.size(), C * (D + kPsiDim));
        chk("b_cal1", b_cal1.size(), C);
        chk("w_cal2", w_cal2.size(), 4 * C);
        chk("b_cal2", b_cal2.size(), 4);
    }

    void prepare_i8(bool release_vout_bf16 = false) {
        validate();
        const int D = ar_dim, F = ffn_dim;
        i8_hist.quantize_from(w_hist.data(), D, 2 * D);
        i8_rg.quantize_from(w_rg.data(), 2 * D, 2 * D);
        i8_h.quantize_from(w_h.data(), D, 2 * D);
        i8_q.quantize_from(w_q.data(), D, D);
        i8_k.quantize_from(w_k.data(), D, D);
        i8_v.quantize_from(w_v.data(), D, D);
        {
            std::vector<float> qkv;
            qkv.reserve(static_cast<size_t>(3 * D) * static_cast<size_t>(D));
            qkv.insert(qkv.end(), w_q.begin(), w_q.end());
            qkv.insert(qkv.end(), w_k.begin(), w_k.end());
            qkv.insert(qkv.end(), w_v.begin(), w_v.end());
            i8_qkv.quantize_from(qkv.data(), 3 * D, D);
        }
        i8_o.quantize_from(w_o.data(), D, D);
        i8_gate.quantize_from(w_gate.data(), F, 2 * D);
        i8_up.quantize_from(w_up.data(), F, 2 * D);
        {
            std::vector<float> gu;
            gu.reserve(static_cast<size_t>(2 * F) * static_cast<size_t>(2 * D));
            gu.insert(gu.end(), w_gate.begin(), w_gate.end());
            gu.insert(gu.end(), w_up.begin(), w_up.end());
            i8_gate_up.quantize_from(gu.data(), 2 * F, 2 * D);
        }
        i8_down.quantize_from(w_down.data(), D, F);
        i8_sel.quantize_from(w_sel.data(), D, D);
        // Pack v_out_bf16 [V, D] to per-row symmetric INT8 (half host RAM & half L3/DRAM cache lines).
        const size_t V = static_cast<size_t>(vocab_size);
        const size_t Du = static_cast<size_t>(D);
        v_out_i8.resize(V * Du);
        v_out_scale.resize(V);
        std::vector<float> row_f(Du);
        for (size_t r = 0; r < V; ++r) {
            ar32_detail::bf16_row_to_f32(v_out_bf16.data() + r * Du, row_f.data(), D);
            float mx = 0.0f;
            for (size_t c = 0; c < Du; ++c) {
                const float a = std::fabs(row_f[c]);
                if (a > mx) mx = a;
            }
            const float sc = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
            const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
            v_out_scale[r] = sc;
            int8_t* dst = v_out_i8.data() + r * Du;
            for (size_t c = 0; c < Du; ++c) {
                int q = static_cast<int>(std::lrintf(row_f[c] * inv));
                dst[c] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
        if (release_vout_bf16) {
            std::vector<uint16_t>().swap(v_out_bf16);
        }
        use_i8_core = true;
    }

    // Touch core INT8 weights into L2/L3 cache while GPU propose is in flight (zero wall-time cost).
    void prewarm_core_l2() const noexcept {
        if (!use_i8_core) return;
        const ar32_detail::I8Mat* mats[7] = {&i8_rg, &i8_h, &i8_qkv, &i8_o, &i8_gate_up, &i8_down, &i8_sel};
        volatile uint8_t acc = 0;
        for (const auto* m : mats) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(m->w.data());
            const size_t n = m->w.size();
            for (size_t i = 0; i < n; i += 64) {
                acc = static_cast<uint8_t>(acc ^ p[i]);
            }
        }
        (void)acc;
    }
};

struct XeDraftAR32Workspace {
    int D = 0;
    int max_steps = 0;
    std::vector<float> s;
    std::vector<float> k_cache;
    std::vector<float> v_cache;
    std::vector<float> buf_2d;
    std::vector<float> buf_rg;
    std::vector<float> buf_u;
    std::vector<float> buf_sp;
    std::vector<float> buf_q;
    std::vector<float> buf_qkv;
    std::vector<float> buf_attn;
    std::vector<float> buf_a;
    std::vector<float> buf_ff1;
    std::vector<float> buf_ff2;
    std::vector<float> buf_gu;
    std::vector<float> buf_sel;
    std::vector<float> buf_cal_in;
    std::vector<float> buf_cal_h;
    std::vector<float> cand_vout;

    void ensure(const XeDraftAR32Weights& w, int K) {
        if (D == w.ar_dim && max_steps >= K && (int)buf_ff1.size() >= w.ffn_dim &&
            (int)buf_cal_h.size() >= w.cal_hidden) {
            return;
        }
        D = w.ar_dim;
        max_steps = std::max(K, 16);
        s.resize(static_cast<size_t>(D));
        k_cache.resize(static_cast<size_t>(max_steps + 1) * D);
        v_cache.resize(static_cast<size_t>(max_steps + 1) * D);
        buf_2d.resize(static_cast<size_t>(2 * D));
        buf_rg.resize(static_cast<size_t>(2 * D));
        buf_u.resize(static_cast<size_t>(D));
        buf_sp.resize(static_cast<size_t>(D));
        buf_q.resize(static_cast<size_t>(D));
        buf_qkv.resize(static_cast<size_t>(3 * D));
        buf_attn.resize(static_cast<size_t>(D));
        buf_a.resize(static_cast<size_t>(D));
        buf_ff1.resize(static_cast<size_t>(w.ffn_dim));
        buf_ff2.resize(static_cast<size_t>(w.ffn_dim));
        buf_gu.resize(static_cast<size_t>(2 * w.ffn_dim));
        buf_sel.resize(static_cast<size_t>(D));
        buf_cal_in.resize(static_cast<size_t>(D + XeDraftAR32Weights::kPsiDim));
        buf_cal_h.resize(static_cast<size_t>(w.cal_hidden));
        cand_vout.resize(64u * static_cast<size_t>(D));
    }
};

struct XeDraftAR32StepOut {
    float alpha = 1.0f;
    float beta = 1.0f;
    float kappa_copy = 0.0f;
    float p_acc_hat = 0.5f;
};

inline void xedraft_ar32_warm_start(const XeDraftAR32Weights& w, XeDraftAR32Workspace& ws, int K,
                                    int tok_m2, int tok_m1) {
    ws.ensure(w, K);
    const int D = w.ar_dim;
    if (tok_m2 >= 0 && tok_m2 < w.vocab_size) {
        ar32_detail::bf16_row_to_f32(w.v_in_bf16.data() + static_cast<size_t>(tok_m2) * D, ws.buf_2d.data(), D);
    } else {
        std::memset(ws.buf_2d.data(), 0, static_cast<size_t>(D) * sizeof(float));
    }
    if (tok_m1 >= 0 && tok_m1 < w.vocab_size) {
        ar32_detail::bf16_row_to_f32(w.v_in_bf16.data() + static_cast<size_t>(tok_m1) * D, ws.buf_2d.data() + D, D);
    } else {
        std::memset(ws.buf_2d.data() + D, 0, static_cast<size_t>(D) * sizeof(float));
    }
    if (w.use_i8_core) {
        ar32_detail::matvec_i8(w.i8_hist, ws.buf_2d.data(), nullptr, ws.buf_u.data());
    } else {
        ar32_detail::matvec_f32(w.w_hist.data(), ws.buf_2d.data(), nullptr, ws.buf_u.data(), D, 2 * D);
    }
    ar32_detail::rms_norm_f32(ws.buf_u.data(), w.rms_hist.data(), ws.s.data(), D, w.rms_eps);
    if (w.use_i8_core) {
        ar32_detail::matvec_i8(w.i8_k, ws.s.data(), nullptr, ws.k_cache.data());
        ar32_detail::matvec_i8(w.i8_v, ws.s.data(), nullptr, ws.v_cache.data());
    } else {
        ar32_detail::matvec_f32(w.w_k.data(), ws.s.data(), nullptr, ws.k_cache.data(), D, D);
        ar32_detail::matvec_f32(w.w_v.data(), ws.s.data(), nullptr, ws.v_cache.data(), D, D);
    }
}

inline XeDraftAR32StepOut xedraft_ar32_step(const XeDraftAR32Weights& w, XeDraftAR32Workspace& ws,
                                            int step, int prev_tok, const uint16_t* z_row_bf16,
                                            int* cand_ids, const float* raw_unary, int top_k,
                                            int copy_tok, int copy_len, int copy_inject_min_len,
                                            float* scores_out) {
    const int D = w.ar_dim;
    const int H = w.n_heads;
    const int hd = D / H;
    const int F = w.ffn_dim;

    auto mv = [&](const ar32_detail::I8Mat& wi8, const std::vector<float>& wf32,
                  const float* x, const float* b, float* y, int M, int K) noexcept {
        if (w.use_i8_core) ar32_detail::matvec_i8(wi8, x, b, y);
        else ar32_detail::matvec_f32(wf32.data(), x, b, y, M, K);
    };

    float z_in[512], z_ffn[512], z_qry[512], v_prev[512];
    ar32_detail::bf16_row_to_f32(z_row_bf16, z_in, D);
    ar32_detail::bf16_row_to_f32(z_row_bf16 + D, z_ffn, D);
    ar32_detail::bf16_row_to_f32(z_row_bf16 + 2 * D, z_qry, D);

    if (prev_tok >= 0 && prev_tok < w.vocab_size) {
        ar32_detail::bf16_row_to_f32(w.v_in_bf16.data() + static_cast<size_t>(prev_tok) * D, v_prev, D);
    } else {
        std::memset(v_prev, 0, static_cast<size_t>(D) * sizeof(float));
    }
    const float* ed = w.e_depth.data() + static_cast<size_t>(std::min(step, w.max_k - 1)) * D;
    for (int i = 0; i < D; ++i) ws.buf_u[i] = v_prev[i] + z_in[i] + ed[i];
    ar32_detail::rms_norm_f32(ws.buf_u.data(), w.rms_in.data(), ws.buf_u.data(), D, w.rms_eps);

    // 2. SiLU-GRU step
    std::memcpy(ws.buf_2d.data(), ws.s.data(), static_cast<size_t>(D) * sizeof(float));
    std::memcpy(ws.buf_2d.data() + D, ws.buf_u.data(), static_cast<size_t>(D) * sizeof(float));
    mv(w.i8_rg, w.w_rg, ws.buf_2d.data(), w.b_rg.data(), ws.buf_rg.data(), 2 * D, 2 * D);
    for (int i = 0; i < D; ++i) {
        const float r_i = ar32_detail::sigmoid_f32(ws.buf_rg[i]);
        ws.buf_2d[i] = r_i * ws.s[i];
    }
    mv(w.i8_h, w.w_h, ws.buf_2d.data(), w.b_h.data(), ws.buf_sp.data(), D, 2 * D);
    for (int i = 0; i < D; ++i) {
        const float g_i = ar32_detail::sigmoid_f32(ws.buf_rg[D + i]);
        const float st = ar32_detail::silu_f32(ws.buf_sp[i]);
        ws.buf_sp[i] = (1.0f - g_i) * ws.s[i] + g_i * st;
    }

    // 3. 4-Head Causal Prefix Mini-Attention
    const int n_kv = step + 2;
    float* k_cur = ws.k_cache.data() + static_cast<size_t>(step + 1) * D;
    float* v_cur = ws.v_cache.data() + static_cast<size_t>(step + 1) * D;
    const float* q_ptr = ws.buf_q.data();
    if (w.use_i8_core) {
        ar32_detail::matvec_i8(w.i8_qkv, ws.buf_sp.data(), nullptr, ws.buf_qkv.data());
        q_ptr = ws.buf_qkv.data();
        std::memcpy(k_cur, ws.buf_qkv.data() + D, static_cast<size_t>(D) * sizeof(float));
        std::memcpy(v_cur, ws.buf_qkv.data() + 2 * D, static_cast<size_t>(D) * sizeof(float));
    } else {
        ar32_detail::matvec_f32(w.w_q.data(), ws.buf_sp.data(), nullptr, ws.buf_q.data(), D, D);
        ar32_detail::matvec_f32(w.w_k.data(), ws.buf_sp.data(), nullptr, k_cur, D, D);
        ar32_detail::matvec_f32(w.w_v.data(), ws.buf_sp.data(), nullptr, v_cur, D, D);
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    float aw[32];
    for (int h = 0; h < H; ++h) {
        const float* qh = q_ptr + h * hd;
        float mx = -1e30f;
        for (int t = 0; t < n_kv; ++t) {
            const float* kh = ws.k_cache.data() + static_cast<size_t>(t) * D + h * hd;
            const float sc = ar32_detail::dot_f32(qh, kh, hd) * attn_scale;
            aw[t] = sc;
            if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (int t = 0; t < n_kv; ++t) {
            aw[t] = std::exp(aw[t] - mx);
            sum += aw[t];
        }
        const float inv_sum = 1.0f / std::max(sum, 1e-30f);
        float* oh = ws.buf_attn.data() + h * hd;
        std::memset(oh, 0, static_cast<size_t>(hd) * sizeof(float));
        for (int t = 0; t < n_kv; ++t) {
            const float wt = aw[t] * inv_sum;
            const float* vh = ws.v_cache.data() + static_cast<size_t>(t) * D + h * hd;
            for (int j = 0; j < hd; ++j) oh[j] += wt * vh[j];
        }
    }
    mv(w.i8_o, w.w_o, ws.buf_attn.data(), nullptr, ws.buf_a.data(), D, D);
    for (int i = 0; i < D; ++i) ws.buf_a[i] += ws.buf_sp[i];

    // 4. SwiGLU FFN on [a_d, z_ffn[d]] + residual + RMSNorm -> s_d
    std::memcpy(ws.buf_2d.data(), ws.buf_a.data(), static_cast<size_t>(D) * sizeof(float));
    std::memcpy(ws.buf_2d.data() + D, z_ffn, static_cast<size_t>(D) * sizeof(float));
    if (w.use_i8_core) {
        ar32_detail::matvec_i8(w.i8_gate_up, ws.buf_2d.data(), nullptr, ws.buf_gu.data());
        const float* gu_g = ws.buf_gu.data();
        const float* gu_u = ws.buf_gu.data() + F;
        for (int i = 0; i < F; ++i) ws.buf_ff1[i] = ar32_detail::silu_f32(gu_g[i]) * gu_u[i];
    } else {
        ar32_detail::matvec_f32(w.w_gate.data(), ws.buf_2d.data(), nullptr, ws.buf_ff1.data(), F, 2 * D);
        ar32_detail::matvec_f32(w.w_up.data(), ws.buf_2d.data(), nullptr, ws.buf_ff2.data(), F, 2 * D);
        for (int i = 0; i < F; ++i) ws.buf_ff1[i] = ar32_detail::silu_f32(ws.buf_ff1[i]) * ws.buf_ff2[i];
    }
    mv(w.i8_down, w.w_down, ws.buf_ff1.data(), nullptr, ws.buf_u.data(), D, F);
    for (int i = 0; i < D; ++i) ws.buf_u[i] += ws.buf_a[i];
    ar32_detail::rms_norm_f32(ws.buf_u.data(), w.rms_out.data(), ws.s.data(), D, w.rms_eps);

    // 5. Unary logits & optional dynamic per-step suffix-copy OOV injection
    float raw_u[64];
    float u_eff[64];
    std::memcpy(raw_u, raw_unary, static_cast<size_t>(top_k) * sizeof(float));
    std::memcpy(u_eff, raw_u, static_cast<size_t>(top_k) * sizeof(float));
    int copy_hit = -1;
    if (copy_tok >= 0 && copy_tok < w.vocab_size && copy_len >= 2) {
        for (int c = 0; c < top_k; ++c) {
            if (cand_ids[c] == copy_tok) { copy_hit = c; break; }
        }
        if (copy_hit < 0 && copy_inject_min_len > 0 && copy_len >= copy_inject_min_len && top_k >= 2) {
            copy_hit = top_k - 1;
            cand_ids[copy_hit] = copy_tok;
            u_eff[copy_hit] = raw_u[std::min(7, top_k - 1)];
        }
    }

    // 6. Unary summary psi_d
    float u_max = raw_u[0];
    for (int c = 1; c < top_k; ++c) if (raw_u[c] > u_max) u_max = raw_u[c];
    float p_sum = 0.0f;
    float p_tmp[64];
    for (int c = 0; c < top_k; ++c) {
        p_tmp[c] = std::exp(raw_u[c] - u_max);
        p_sum += p_tmp[c];
    }
    const float inv_p = 1.0f / std::max(p_sum, 1e-30f);
    float ent = 0.0f;
    for (int c = 0; c < top_k; ++c) {
        const float pc = p_tmp[c] * inv_p;
        if (pc > 1e-12f) ent -= pc * std::log(pc);
    }
    std::memcpy(ws.buf_cal_in.data(), ws.s.data(), static_cast<size_t>(D) * sizeof(float));
    ws.buf_cal_in[D + 0] = ent;
    ws.buf_cal_in[D + 1] = raw_u[0] - raw_u[std::min(1, top_k - 1)];
    ws.buf_cal_in[D + 2] = raw_u[0] - raw_u[std::min(4, top_k - 1)];
    ws.buf_cal_in[D + 3] = static_cast<float>(std::min(std::max(copy_len, 0), 16)) / 16.0f;
    ws.buf_cal_in[D + 4] = static_cast<float>(step) / 7.0f;

    // 7. Calibration & neural confidence MLP f_cal
    ar32_detail::matvec_f32(w.w_cal1.data(), ws.buf_cal_in.data(), w.b_cal1.data(),
                            ws.buf_cal_h.data(), w.cal_hidden, D + XeDraftAR32Weights::kPsiDim);
    for (int i = 0; i < w.cal_hidden; ++i) ws.buf_cal_h[i] = ar32_detail::silu_f32(ws.buf_cal_h[i]);
    float cal_out[4];
    ar32_detail::matvec_f32(w.w_cal2.data(), ws.buf_cal_h.data(), w.b_cal2.data(), cal_out, 4, w.cal_hidden);
    XeDraftAR32StepOut out;
    out.alpha = 0.4f + 1.8f * ar32_detail::sigmoid_f32(cal_out[0]);
    out.beta = 0.4f + 1.8f * ar32_detail::sigmoid_f32(cal_out[1]);
    out.kappa_copy = (copy_len >= 2) ? cal_out[2] : 0.0f;
    out.p_acc_hat = ar32_detail::sigmoid_f32(cal_out[3]);

    // 8. Multi-Head Gated Bilinear Candidate Scoring over c = 0..top_k-1
    // Exact residual superset of 3-way CP-tensor: q_sel = (z_qry * v_prev) + W_sel * s_d
    mv(w.i8_sel, w.w_sel, ws.s.data(), nullptr, ws.buf_sel.data(), D, D);
    for (int i = 0; i < D; ++i) ws.buf_sel[i] += z_qry[i] * v_prev[i];

    float gamma[16];
    ar32_detail::matvec_f32(w.w_gamma.data(), ws.s.data(), w.b_gamma.data(), gamma, H, D);
    for (int h = 0; h < H; ++h) {
        const float gh = ar32_detail::softplus_f32(gamma[h]);
        float* qh = ws.buf_sel.data() + h * hd;
        for (int j = 0; j < hd; ++j) qh[j] *= gh;
    }

    const bool use_vout_i8 = w.use_i8_core && !w.v_out_i8.empty();
    for (int c = 0; c < top_k; ++c) {
#if defined(XE2_AR32_X86_SIMD)
        if (c + 4 < top_k) {
            const int pid = cand_ids[c + 4];
            if (pid >= 0 && pid < w.vocab_size) {
                if (use_vout_i8) {
                    const char* pf = reinterpret_cast<const char*>(w.v_out_i8.data() + static_cast<size_t>(pid) * D);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 128, _MM_HINT_T0);
                } else {
                    const char* pf = reinterpret_cast<const char*>(w.v_out_bf16.data() + static_cast<size_t>(pid) * D);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 256, _MM_HINT_T0);
                }
            }
        }
#endif
        const int cid = cand_ids[c];
        float delta = 0.0f;
        if (cid >= 0 && cid < w.vocab_size) {
            if (use_vout_i8) {
                delta = ar32_detail::dot_i8_f32(ws.buf_sel.data(),
                                                w.v_out_i8.data() + static_cast<size_t>(cid) * D, D) *
                            w.v_out_scale[static_cast<size_t>(cid)] +
                        w.b_out_f32[static_cast<size_t>(cid)];
            } else {
                delta = ar32_detail::dot_bf16_f32(ws.buf_sel.data(),
                                                  w.v_out_bf16.data() + static_cast<size_t>(cid) * D, D) +
                        w.b_out_f32[static_cast<size_t>(cid)];
            }
        }
        float sc = out.alpha * u_eff[c] + out.beta * delta;
        if (c == copy_hit) sc += out.kappa_copy;
        scores_out[c] = sc;
    }
    return out;
}

} // namespace xe2
