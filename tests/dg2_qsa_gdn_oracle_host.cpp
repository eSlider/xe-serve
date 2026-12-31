// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the DG2 SG8 native-DPAS QSA/GDN kernels in
// kernels/qwen4_ops.cl (kernels/dg2_qsa_gdn_sg8.h, acm_g10 / pci 0x5690):
//   - qwen4_qsa_xmx_prefill_v2_i8 (dense M=29, sparse tail-only regression,
//     sparse union + tail)
//   - qwen4_qsa_indexer_score_xmx_bf16_nb4
//   - qwen4_gdn_wy_prep_c64 (M=96 with partial last chunk)
//   - qwen4_gdn_wy_recur_c64 and _bf16s (M=96, partial last chunk)
// Every kernel is checked against a CPU model of the same BF16/INT8 math.
// Docker only, discrete Arc A770/A770M only (pci 0x5690).

#include <level_zero/ze_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "FATAL %s ze_result_t=0x%08x\n", what, (unsigned)r);
        std::exit(2);
    }
}

uint64_t g_rng = 0x123456789abcdef0ULL;
uint32_t rnd() {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 2685821657736338717ULL) >> 32);
}
float rnd_unit() { return (float)(rnd() & 0xFFFFFFu) / (float)0x1000000u; }
float rnd_sym() { return rnd_unit() * 2.0f - 1.0f; }
float rnd_gauss() {
    // Sum of uniforms: enough for deterministic test data.
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) s += rnd_sym();
    return s * 0.40824829f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float bf16r(float f) { return bf16_to_f32(f32_to_bf16(f)); }

struct Dev {
    ze_driver_handle_t drv = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t list = nullptr;

    void init() {
        check(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
        uint32_t nd = 0;
        check(zeDriverGet(&nd, nullptr), "zeDriverGet(count)");
        std::vector<ze_driver_handle_t> drv_v(nd);
        check(zeDriverGet(&nd, drv_v.data()), "zeDriverGet");
        bool found = false;
        for (uint32_t d = 0; d < nd && !found; ++d) {
            uint32_t nde = 0;
            check(zeDeviceGet(drv_v[d], &nde, nullptr), "zeDeviceGet(count)");
            std::vector<ze_device_handle_t> devs(nde);
            check(zeDeviceGet(drv_v[d], &nde, devs.data()), "zeDeviceGet");
            for (uint32_t i = 0; i < nde; ++i) {
                ze_device_properties_t p{};
                p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                check(zeDeviceGetProperties(devs[i], &p), "zeDeviceGetProperties");
                if (p.deviceId == 0x5690) {
                    drv = drv_v[d];
                    dev = devs[i];
                    ze_context_desc_t cd{};
                    cd.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
                    check(zeContextCreate(drv, &cd, &ctx), "zeContextCreate");
                    found = true;
                    std::printf("device: %s pci=0x%04x\n", p.name, p.deviceId);
                    break;
                }
            }
        }
        if (!found) {
            std::fprintf(stderr, "FATAL no A770/A770M (pci 0x5690) found\n");
            std::exit(2);
        }
        uint32_t ordinal = 0, ng = 0;
        check(zeDeviceGetCommandQueueGroupProperties(dev, &ng, nullptr), "queue groups");
        std::vector<ze_command_queue_group_properties_t> groups(ng);
        for (auto& g : groups) g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        check(zeDeviceGetCommandQueueGroupProperties(dev, &ng, groups.data()), "queue groups");
        for (uint32_t i = 0; i < ng; ++i)
            if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { ordinal = i; break; }
        ze_command_queue_desc_t qd{};
        qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qd.ordinal = ordinal;
        qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        check(zeCommandQueueCreate(ctx, dev, &qd, &queue), "zeCommandQueueCreate");
        ze_command_list_desc_t ld{};
        ld.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        ld.commandQueueGroupOrdinal = ordinal;
        check(zeCommandListCreate(ctx, dev, &ld, &list), "zeCommandListCreate");
    }

    ze_module_handle_t module(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::perror(path.c_str()); std::exit(2); }
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<char> buf((size_t)sz);
        if (std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) { std::perror("read"); std::exit(2); }
        std::fclose(f);
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        const bool spv = path.size() >= 4 && path.substr(path.size() - 4) == ".spv";
        md.format = spv ? ZE_MODULE_FORMAT_IL_SPIRV : ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = buf.size();
        md.pInputModule = reinterpret_cast<const uint8_t*>(buf.data());
        md.pBuildFlags = spv ? "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DXE_TARGET_DG2" : nullptr;
        ze_module_build_log_handle_t log = nullptr;
        ze_module_handle_t m = nullptr;
        ze_result_t r = zeModuleCreate(ctx, dev, &md, &m, &log);
        if (log) {
            size_t n = 0;
            zeModuleBuildLogGetString(log, &n, nullptr);
            if (n > 1) {
                std::string s(n, '\0');
                zeModuleBuildLogGetString(log, &n, s.data());
                std::printf("build log: %s\n", s.c_str());
            }
            zeModuleBuildLogDestroy(log);
        }
        check(r, path.c_str());
        return m;
    }

    void* alloc_dev(size_t bytes) {
        ze_device_mem_alloc_desc_t dd{};
        dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        dd.ordinal = 0;
        void* p = nullptr;
        check(zeMemAllocDevice(ctx, &dd, bytes ? bytes : 64, 64, dev, &p), "alloc_dev");
        return p;
    }
    void copy(void* dst, const void* src, size_t bytes) {
        check(zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr), "memcpy");
        check(zeCommandListClose(list), "close copy");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec copy");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync copy");
        check(zeCommandListReset(list), "reset copy");
    }
    void exec() {
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
    }
};

int compare_bf16(const char* label, const std::vector<uint16_t>& got,
                 const std::vector<uint16_t>& ref, double abs_tol, double rel_tol) {
    double max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0;
    int bad = 0;
    const size_t n = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        double g = bf16_to_f32(got[i]), r = bf16_to_f32(ref[i]);
        if (!std::isfinite(g)) { ++bad; continue; }
        double ad = std::fabs(g - r);
        double rd = ad / std::max(1e-6, std::fabs(r));
        max_abs = std::max(max_abs, ad);
        max_rel = std::max(max_rel, rd);
        sum_sq += ad * ad;
        if (ad > abs_tol && rd > rel_tol) ++bad;
    }
    double rms = std::sqrt(sum_sq / std::max<size_t>(1, n));
    std::printf("  %-12s max_abs=%.6g max_rel=%.6g rms_abs=%.6g bad=%d/%zu\n",
                label, max_abs, max_rel, rms, bad, n);
    return bad;
}

int compare_f32(const char* label, const std::vector<float>& got,
                const std::vector<float>& ref, double abs_tol, double rel_tol) {
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    const size_t n = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        double ad = std::fabs((double)got[i] - (double)ref[i]);
        if (!std::isfinite((double)got[i])) { ++bad; continue; }
        double rd = ad / std::max(1e-6, std::fabs((double)ref[i]));
        max_abs = std::max(max_abs, ad);
        max_rel = std::max(max_rel, rd);
        if (ad > abs_tol && rd > rel_tol) ++bad;
    }
    std::printf("  %-12s max_abs=%.6g max_rel=%.6g bad=%d/%zu\n",
                label, max_abs, max_rel, bad, n);
    return bad;
}

// ----------------------------- QSA prefill INT8 ref -----------------------------
struct QsaVis {
    std::vector<int> toks;
};

void qsa_ref(const std::vector<uint16_t>& q_in, const std::vector<int8_t>& k_cache,
             const std::vector<int8_t>& v_cache, const std::vector<float>& k_scale,
             const std::vector<float>& v_scale, const std::vector<int>& positions,
             const std::vector<std::vector<int>>* visible, int M, int Hq, int Hkv,
             float scale, std::vector<uint16_t>& out) {
    const int D = 256;
    out.assign((size_t)M * Hq * D, 0);
    std::vector<float> qb(D), score(4096), p(4096), acc(D);
    for (int m = 0; m < M; ++m) {
        for (int hq = 0; hq < Hq; ++hq) {
            const int hk = hq / (Hq / Hkv);
            for (int d = 0; d < D; ++d) {
                float qv = bf16_to_f32(q_in[((size_t)m * Hq + hq) * D + d]);
                qb[d] = bf16r(qv * scale);
            }
            const std::vector<int>& toks = visible ? (*visible)[m] : std::vector<int>{};
            const int nt = (int)toks.size();
            float mx = -1e30f;
            for (int j = 0; j < nt; ++j) {
                const int t = toks[j];
                double s = 0.0;
                const int8_t* kr = k_cache.data() + ((size_t)t * Hkv + hk) * D;
                for (int d = 0; d < D; ++d) s += (double)qb[d] * (double)kr[d];
                float sf = (float)(s * (double)k_scale[(size_t)t * Hkv + hk]);
                score[j] = sf;
                mx = std::max(mx, sf);
            }
            double lsum = 0.0;
            for (int j = 0; j < nt; ++j) {
                float pv = std::exp(score[j] - mx);
                p[j] = pv;
                lsum += pv;
            }
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int j = 0; j < nt; ++j) {
                const int t = toks[j];
                float psc = bf16r(p[j] * v_scale[(size_t)t * Hkv + hk]);
                const int8_t* vr = v_cache.data() + ((size_t)t * Hkv + hk) * D;
                for (int d = 0; d < D; ++d) acc[d] += psc * (float)vr[d];
            }
            const float inv = (lsum > 0.0) ? (float)(1.0 / lsum) : 0.0f;
            for (int d = 0; d < D; ++d)
                out[((size_t)m * Hq + hq) * D + d] = f32_to_bf16(acc[d] * inv);
        }
    }
}

// ----------------------------- indexer ref -----------------------------
void idx_ref(const std::vector<uint16_t>& iq, const std::vector<uint16_t>& kpool,
             const std::vector<int>& positions, int M, int score_stride,
             std::vector<float>& out) {
    out.assign((size_t)M * score_stride, 0.0f);
    const float inv_s = 0.08838834764831845f;
    for (int m = 0; m < M; ++m) {
        const int comp = (positions[m] + 1) >> 2;
        for (int g = 0; g < std::min(comp, score_stride); ++g) {
            double sum = 0.0;
            for (int h = 0; h < 4; ++h) {
                double dot = 0.0;
                const uint16_t* qp = iq.data() + ((size_t)m * 4 + h) * 128;
                const uint16_t* kp = kpool.data() + (size_t)g * 128;
                for (int d = 0; d < 128; ++d)
                    dot += (double)bf16_to_f32(qp[d]) * (double)bf16_to_f32(kp[d]);
                sum += std::max(0.0, dot);
            }
            out[(size_t)m * score_stride + g] = (float)(sum * inv_s);
        }
    }
}

// Bit-exact FP32 FMA chain of qwen4_qsa_indexer_score_exact_bf16: per head dims 0..127 ascending,
// then ReLU(a0)+ReLU(a1)+ReLU(a2)+ReLU(a3) in that order and the final scale. Real values only.
void idx_exact_ref(const std::vector<uint16_t>& iq, const std::vector<uint16_t>& kpool,
                   const std::vector<int>& positions, int M, int score_stride,
                   std::vector<float>& out) {
    out.assign((size_t)M * score_stride, 0.0f);
    const float inv_s = 0.08838834764831845f;
    for (int m = 0; m < M; ++m) {
        const int comp = std::min((positions[m] + 1) >> 2, score_stride);
        for (int g = 0; g < comp; ++g) {
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint16_t* kp = kpool.data() + (size_t)g * 128;
            for (int d = 0; d < 128; ++d) {
                const float k = bf16_to_f32(kp[d]);
                for (int h = 0; h < 4; ++h) {
                    const uint16_t* qp = iq.data() + ((size_t)m * 4 + h) * 128;
                    a[h] = std::fma(k, bf16_to_f32(qp[d]), a[h]);
                }
            }
            float sum = std::fmax(a[0], 0.0f);
            sum += std::fmax(a[1], 0.0f);
            sum += std::fmax(a[2], 0.0f);
            sum += std::fmax(a[3], 0.0f);
            out[(size_t)m * score_stride + g] = sum * inv_s;
        }
    }
}

// ----------------------------- GDN WY prep ref -----------------------------
void wy_prep_ref(const std::vector<uint16_t>& qkv_conv,
                 const std::vector<float>& q_norm, const std::vector<float>& k_norm,
                 const std::vector<float>& dec_in, const std::vector<float>& bet_in,
                 int M, int Hk, int Hv, int n_chunks,
                 std::vector<uint16_t>& wy_w, std::vector<uint16_t>& wy_u,
                 std::vector<uint16_t>& wy_kd, std::vector<uint16_t>& wy_qd,
                 std::vector<uint16_t>& wy_qk, std::vector<float>& chunk_g_end) {
    const int D = 128;
    wy_w.assign((size_t)Hv * n_chunks * 64 * D, 0);
    wy_u.assign((size_t)Hv * n_chunks * 64 * D, 0);
    wy_kd.assign((size_t)Hv * n_chunks * D * 64, 0);
    wy_qd.assign((size_t)Hv * n_chunks * 64 * D, 0);
    wy_qk.assign((size_t)Hv * n_chunks * 64 * 64, 0);
    chunk_g_end.assign((size_t)Hv * n_chunks, 0.0f);
    const int qk_dim = 2 * Hk * D;
    const int c_qkv = qk_dim + Hv * D;
    for (int hv = 0; hv < Hv; ++hv) {
        const int hk = hv / (Hv / Hk);
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = c * 64;
            const int L = std::min(64, M - t0);
            double G[64], bet[64];
            for (int t = 0; t < 64; ++t) {
                double gi = 0.0;
                if (t < L) {
                    float d = dec_in[(size_t)(t0 + t) * Hv + hv];
                    gi = std::log((double)std::max(d, 1e-30f));
                }
                G[t] = (t ? G[t - 1] : 0.0) + gi;
                bet[t] = (t < L) ? (double)bet_in[(size_t)(t0 + t) * Hv + hv] : 0.0;
            }
            const double G_end = G[L - 1];
            chunk_g_end[(size_t)hv * n_chunks + c] = (float)std::exp(G_end);
            std::vector<float> Kb(64 * D, 0.0f), Qb(64 * D, 0.0f);
            for (int t = 0; t < L; ++t) {
                const size_t qbase = ((size_t)(t0 + t) * Hk + hk) * D;
                for (int d = 0; d < D; ++d) {
                    Kb[t * D + d] = bf16r(k_norm[qbase + d]);
                    Qb[t * D + d] = bf16r(q_norm[qbase + d]);
                    float qd = q_norm[qbase + d] * (float)std::exp(G[t]);
                    wy_qd[((size_t)hv * n_chunks + c) * 64 * D + (size_t)t * D + d] = f32_to_bf16(qd);
                }
            }
            double A[64][64] = {};
            for (int i = 0; i < L; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += (double)Kb[i * D + d] * (double)Kb[j * D + d];
                    double e = std::exp(G[i] - G[j]);
                    if (j < i) A[i][j] = bet[i] * e * dot;
                    else A[i][j] = 1.0;
                    double qdot = 0.0;
                    for (int d = 0; d < D; ++d) qdot += (double)Qb[i * D + d] * (double)Kb[j * D + d];
                    wy_qk[((size_t)hv * n_chunks + c) * 64 * 64 + (size_t)i * 64 + j] =
                        (j <= i) ? f32_to_bf16((float)(e * qdot)) : (uint16_t)0;
                }
            }
            // Exact lower inversion (double) of I+A.
            double T[64][64] = {};
            for (int i = 0; i < L; ++i) {
                for (int j = 0; j <= i; ++j) {
                    if (i == j) T[i][j] = 1.0;
                    else {
                        double s = 0.0;
                        for (int m = j; m < i; ++m) s -= A[i][m] * T[m][j];
                        T[i][j] = s;
                    }
                }
            }
            for (int i = 0; i < L; ++i) {
                // ablk_bf: bf16(T * bet * exp(G)); aw_bf: bf16(T * bet)
                std::vector<float> ablk_bf(L), aw_bf(L);
                for (int j = 0; j < L; ++j) {
                    const double sc = bet[j] * std::exp(G[j]);
                    ablk_bf[j] = bf16r((float)(T[i][j] * sc));
                    aw_bf[j] = bf16r((float)(T[i][j] * bet[j]));
                }
                for (int d = 0; d < D; ++d) {
                    double sw = 0.0, su = 0.0;
                    for (int j = 0; j < L; ++j) {
                        sw += (double)ablk_bf[j] * (double)Kb[j * D + d];
                        float vv = bf16_to_f32(qkv_conv[(size_t)(t0 + j) * c_qkv + qk_dim + hv * D + d]);
                        su += (double)aw_bf[j] * (double)vv;
                    }
                    wy_w[((size_t)hv * n_chunks + c) * 64 * D + (size_t)i * D + d] = f32_to_bf16((float)sw);
                    wy_u[((size_t)hv * n_chunks + c) * 64 * D + (size_t)i * D + d] = f32_to_bf16((float)su);
                }
            }
            for (int k = 0; k < D; ++k) {
                for (int t = 0; t < 64; ++t) {
                    uint16_t v = 0;
                    if (t < L) {
                        float kf = bf16r(k_norm[((size_t)(t0 + t) * Hk + hk) * D + k]);
                        v = f32_to_bf16(kf * (float)std::exp(G_end - G[t]));
                    }
                    wy_kd[((size_t)hv * n_chunks + c) * D * 64 + (size_t)k * 64 + t] = v;
                }
            }
        }
    }
}

// ----------------------------- GDN WY recur ref -----------------------------
template <typename ST>
void wy_recur_ref(const std::vector<uint16_t>& wy_w, const std::vector<uint16_t>& wy_u,
                  const std::vector<uint16_t>& wy_kd, const std::vector<uint16_t>& wy_qd,
                  const std::vector<uint16_t>& wy_qk, const std::vector<float>& gend,
                  const std::vector<ST>& S_init_typed, int M, int Hv, int n_chunks,
                  std::vector<uint16_t>& o_out, std::vector<ST>& S_out) {
    const int D = 128;
    const size_t surv = (size_t)128 * 128;
    std::vector<float> S0((size_t)Hv * surv);
    o_out.assign((size_t)M * Hv * D, 0);
    S_out.resize((size_t)Hv * surv);
    for (size_t i = 0; i < S0.size(); ++i) {
        if constexpr (sizeof(ST) == 2) S0[i] = bf16_to_f32((uint16_t)S_init_typed[i]);
        else S0[i] = (float)S_init_typed[i];
    }
    for (int hv = 0; hv < Hv; ++hv) {
        std::vector<float> S(S0.begin() + (size_t)hv * surv, S0.begin() + (size_t)(hv + 1) * surv);
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = c * 64;
            const int L = std::min(64, M - t0);
            const size_t cw = ((size_t)hv * n_chunks + c) * 64 * D;
            const size_t ckd = ((size_t)hv * n_chunks + c) * D * 64;
            const size_t cqk = ((size_t)hv * n_chunks + c) * 64 * 64;
            const float ge = gend[(size_t)hv * n_chunks + c];
            std::vector<float> Sbf(surv);
            for (size_t i = 0; i < surv; ++i) Sbf[i] = bf16r(S[i]);
            std::vector<float> unew(64 * D, 0.0f);
            for (int t = 0; t < L; ++t) {
                for (int v = 0; v < D; ++v) {
                    double ws = 0.0, o0 = 0.0;
                    for (int k = 0; k < D; ++k) {
                        double sv = Sbf[(size_t)v * D + k];
                        ws += (double)bf16_to_f32(wy_w[cw + (size_t)t * D + k]) * sv;
                        o0 += (double)bf16_to_f32(wy_qd[cw + (size_t)t * D + k]) * sv;
                    }
                    float u = bf16_to_f32(wy_u[cw + (size_t)t * D + v]);
                    unew[t * D + v] = bf16r(u - (float)ws);
                    double o = o0;
                    for (int tp = 0; tp < 64; ++tp)
                        o += (double)bf16_to_f32(wy_qk[cqk + (size_t)t * 64 + tp]) * unew[tp * D + v];
                    o_out[(size_t)(t0 + t) * Hv * D + hv * D + v] = f32_to_bf16((float)o);
                }
            }
            std::vector<float> S2(surv);
            for (int v = 0; v < D; ++v) {
                for (int k = 0; k < D; ++k) {
                    double d = 0.0;
                    for (int tp = 0; tp < 64; ++tp)
                        d += (double)bf16_to_f32(wy_kd[ckd + (size_t)k * 64 + tp]) * unew[tp * D + v];
                    float nv = ge * S[(size_t)v * D + k] + (float)d;
                    S2[(size_t)v * D + k] = (sizeof(ST) == 2 && c + 1 < n_chunks) ? bf16r(nv) : nv;
                }
            }
            S.swap(S2);
        }
        for (size_t i = 0; i < surv; ++i) {
            if (sizeof(ST) == 2) S_out[(size_t)hv * surv + i] = (ST)f32_to_bf16(S[i]);
            else S_out[(size_t)hv * surv + i] = (ST)S[i];
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <qwen4_dg2_sg8_acm_g10.bin>\n", argv[0]);
        return 2;
    }
    const char* mod_path = argv[1];
    Dev L0;
    L0.init();
    ze_module_handle_t mod = L0.module(mod_path);
    ze_module_handle_t hfmod = mod;
    auto create_kernel = [&](const char* name) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(mod, &kd, &k), name);
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        check(zeKernelGetProperties(k, &kp), "zeKernelGetProperties");
        std::printf("kernel %-42s spill=%u private=%u local=%u maxSG=%u reqSG=%u\n",
                    name, kp.spillMemSize, kp.privateMemSize, kp.localMemSize,
                    kp.maxSubgroupSize, kp.requiredSubgroupSize);
        return k;
    };
    auto set_args = [](ze_kernel_handle_t k, std::initializer_list<std::pair<const void*, size_t>> args) {
        uint32_t idx = 0;
        for (const auto& a : args)
            check(zeKernelSetArgumentValue(k, idx++, a.second, a.first), "set arg");
    };
    int failures = 0;

    // ================= 1. QSA prefill INT8: dense M=29 =================
    {
        const int M = 29, Hq = 16, Hkv = 2, D = 256, max_seq = 2400;
        const float scale = 1.0f / 16.0f;
        std::vector<uint16_t> q_in((size_t)M * Hq * D);
        for (auto& x : q_in) x = f32_to_bf16(rnd_gauss() * 0.5f);
        std::vector<int8_t> k_cache((size_t)max_seq * Hkv * D), v_cache((size_t)max_seq * Hkv * D);
        for (size_t i = 0; i < k_cache.size(); ++i) k_cache[i] = (int8_t)(rnd() % 17 - 8);
        for (size_t i = 0; i < v_cache.size(); ++i) v_cache[i] = (int8_t)(rnd() % 255 - 127);
        std::vector<float> ks((size_t)max_seq * Hkv), vs((size_t)max_seq * Hkv);
        for (size_t i = 0; i < ks.size(); ++i) { ks[i] = 0.015f + 0.01f * rnd_unit(); vs[i] = 0.015f + 0.01f * rnd_unit(); }
        std::vector<int> pos(M);
        for (int m = 0; m < M; ++m) pos[m] = m;
        const int n_wg = (M + 7) / 8;
        std::vector<int> ug((size_t)n_wg * 4096, 0), ucnt(n_wg, 0);
        std::vector<uint8_t> um((size_t)n_wg * 4096, 0);
        std::vector<uint16_t> out_ref;
        std::vector<std::vector<int>> visible(M);
        for (int m = 0; m < M; ++m) for (int t = 0; t <= pos[m]; ++t) visible[m].push_back(t);
        qsa_ref(q_in, k_cache, v_cache, ks, vs, pos, &visible, M, Hq, Hkv, scale, out_ref);
        auto run_qsa = [&](const std::vector<int>& pos_v, const std::vector<int>& ug_v,
                           const std::vector<uint8_t>& um_v, const std::vector<int>& ucnt_v,
                           int Mv, int is_sparse, int n_wg_v) {
            void* dq = L0.alloc_dev(q_in.size() * 2); L0.copy(dq, q_in.data(), q_in.size() * 2);
            void* dk = L0.alloc_dev(k_cache.size()); L0.copy(dk, k_cache.data(), k_cache.size());
            void* dv = L0.alloc_dev(v_cache.size()); L0.copy(dv, v_cache.data(), v_cache.size());
            void* dks = L0.alloc_dev(ks.size() * 4); L0.copy(dks, ks.data(), ks.size() * 4);
            void* dvs = L0.alloc_dev(vs.size() * 4); L0.copy(dvs, vs.data(), vs.size() * 4);
            void* dug = L0.alloc_dev(ug_v.size() * 4); L0.copy(dug, ug_v.data(), ug_v.size() * 4);
            void* dum = L0.alloc_dev(um_v.size()); L0.copy(dum, um_v.data(), um_v.size());
            void* duc = L0.alloc_dev(ucnt_v.size() * 4); L0.copy(duc, ucnt_v.data(), ucnt_v.size() * 4);
            void* dp = L0.alloc_dev(pos_v.size() * 4); L0.copy(dp, pos_v.data(), pos_v.size() * 4);
            void* dout = L0.alloc_dev(q_in.size() * 2);
            ze_kernel_handle_t k = create_kernel("qwen4_qsa_xmx_prefill_v2_i8");
            int mrun = Mv, hq = Hq, hkv = Hkv, hb = 0;
            set_args(k, {{&dq, 8}, {&dk, 8}, {&dv, 8}, {&dks, 8}, {&dvs, 8},
                         {&dug, 8}, {&dum, 8}, {&duc, 8}, {&dp, 8}, {&dout, 8},
                         {&mrun, 4}, {&hq, 4}, {&hkv, 4}, {&scale, 4}, {&is_sparse, 4}, {&hb, 4}});
            check(zeKernelSetGroupSize(k, 256, 1, 1), "grp qsa");
            ze_group_count_t gc{(uint32_t)((Mv + 7) / 8), (uint32_t)Hkv, 1};
            check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch qsa");
            L0.exec();
            std::vector<uint16_t> got((size_t)Mv * Hq * D);
            L0.copy(got.data(), dout, got.size() * 2);
            zeKernelDestroy(k);
            zeMemFree(L0.ctx, dq); zeMemFree(L0.ctx, dk); zeMemFree(L0.ctx, dv);
            zeMemFree(L0.ctx, dks); zeMemFree(L0.ctx, dvs); zeMemFree(L0.ctx, dug);
            zeMemFree(L0.ctx, dum); zeMemFree(L0.ctx, duc); zeMemFree(L0.ctx, dp); zeMemFree(L0.ctx, dout);
            return got;
        };
        std::printf("[QSA prefill INT8 dense M=29]\n");
        std::vector<uint16_t> got = run_qsa(pos, ug, um, ucnt, M, 0, n_wg);
        failures += compare_bf16("out_direct", got, out_ref, 4e-2, 4e-2);
        std::printf("[QSA prefill INT8 dense M=29 hoisted-Q qh]\n");
        {
            std::vector<uint16_t> got_qh;
            void* dq = L0.alloc_dev(q_in.size() * 2); L0.copy(dq, q_in.data(), q_in.size() * 2);
            void* dk = L0.alloc_dev(k_cache.size()); L0.copy(dk, k_cache.data(), k_cache.size());
            void* dv = L0.alloc_dev(v_cache.size()); L0.copy(dv, v_cache.data(), v_cache.size());
            void* dks = L0.alloc_dev(ks.size() * 4); L0.copy(dks, ks.data(), ks.size() * 4);
            void* dvs = L0.alloc_dev(vs.size() * 4); L0.copy(dvs, vs.data(), vs.size() * 4);
            void* dug = L0.alloc_dev(ug.size() * 4); L0.copy(dug, ug.data(), ug.size() * 4);
            void* dum = L0.alloc_dev(um.size()); L0.copy(dum, um.data(), um.size());
            void* duc = L0.alloc_dev(ucnt.size() * 4); L0.copy(duc, ucnt.data(), ucnt.size() * 4);
            void* dp = L0.alloc_dev(pos.size() * 4); L0.copy(dp, pos.data(), pos.size() * 4);
            void* dout = L0.alloc_dev(q_in.size() * 2);
            ze_kernel_handle_t k = create_kernel("qwen4_qsa_xmx_prefill_v2_i8_qh");
            int mrun = M, hq = Hq, hkv = Hkv, is_sp = 0, hb = 0;
            set_args(k, {{&dq, 8}, {&dk, 8}, {&dv, 8}, {&dks, 8}, {&dvs, 8},
                         {&dug, 8}, {&dum, 8}, {&duc, 8}, {&dp, 8}, {&dout, 8},
                         {&mrun, 4}, {&hq, 4}, {&hkv, 4}, {&scale, 4}, {&is_sp, 4}, {&hb, 4}});
            check(zeKernelSetGroupSize(k, 256, 1, 1), "grp qsa qh");
            ze_group_count_t gc{(uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1};
            check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch qsa qh");
            L0.exec();
            got_qh.resize((size_t)M * Hq * D);
            L0.copy(got_qh.data(), dout, got_qh.size() * 2);
            failures += compare_bf16("out_qh", got_qh, out_ref, 4e-2, 4e-2);
            int nd = 0;
            for (size_t i = 0; i < got.size(); ++i) if (got[i] != got_qh[i]) ++nd;
            std::printf("  qh vs v2 bit-diffs=%d/%zu\n", nd, got.size());
            failures += nd ? 1 : 0;
            zeKernelDestroy(k);
            zeMemFree(L0.ctx, dq); zeMemFree(L0.ctx, dk); zeMemFree(L0.ctx, dv);
            zeMemFree(L0.ctx, dks); zeMemFree(L0.ctx, dvs); zeMemFree(L0.ctx, dug);
            zeMemFree(L0.ctx, dum); zeMemFree(L0.ctx, duc); zeMemFree(L0.ctx, dp); zeMemFree(L0.ctx, dout);
        }

        // Sparse tail-only regression: non-contiguous positions across different 4-token tail groups.
        std::printf("[QSA prefill INT8 sparse tail-only regression M=8 non-contiguous]\n");
        const int Ms = 8;
        std::vector<int> pos_s = {2051, 2056, 2062, 2068, 2075, 2081, 2088, 2094};
        std::vector<int> ug0 = ug, ucnt_s(n_wg, 0);
        std::vector<std::vector<int>> vis_s(Ms);
        for (int m = 0; m < Ms; ++m) {
            int p = pos_s[m];
            int tmin = ((p + 1) >> 2) * 4;
            for (int t = tmin; t <= p; ++t) vis_s[m].push_back(t);
        }
        std::vector<uint16_t> qs(q_in.begin(), q_in.begin() + (size_t)Ms * Hq * D);
        std::vector<uint16_t> ref_s;
        qsa_ref(qs, k_cache, v_cache, ks, vs, pos_s, &vis_s, Ms, Hq, Hkv, scale, ref_s);
        // run_qsa captures q_in/M=29; make a small copy call via lambda replacement: reuse q_in pointer but kernel only reads Ms rows and out uses Ms.
        {
            void* dq = L0.alloc_dev(qs.size() * 2); L0.copy(dq, qs.data(), qs.size() * 2);
            void* dk = L0.alloc_dev(k_cache.size()); L0.copy(dk, k_cache.data(), k_cache.size());
            void* dv = L0.alloc_dev(v_cache.size()); L0.copy(dv, v_cache.data(), v_cache.size());
            void* dks = L0.alloc_dev(ks.size() * 4); L0.copy(dks, ks.data(), ks.size() * 4);
            void* dvs = L0.alloc_dev(vs.size() * 4); L0.copy(dvs, vs.data(), vs.size() * 4);
            void* dug = L0.alloc_dev(ug0.size() * 4); L0.copy(dug, ug0.data(), ug0.size() * 4);
            void* dum = L0.alloc_dev(um.size()); L0.copy(dum, um.data(), um.size());
            void* duc = L0.alloc_dev(ucnt_s.size() * 4); L0.copy(duc, ucnt_s.data(), ucnt_s.size() * 4);
            void* dp = L0.alloc_dev(pos_s.size() * 4); L0.copy(dp, pos_s.data(), pos_s.size() * 4);
            void* dout = L0.alloc_dev(qs.size() * 2);
            ze_kernel_handle_t k = create_kernel("qwen4_qsa_xmx_prefill_v2_i8");
            int mrun = Ms, hq = Hq, hkv = Hkv, is_sp = 1, hb = 0;
            set_args(k, {{&dq, 8}, {&dk, 8}, {&dv, 8}, {&dks, 8}, {&dvs, 8},
                         {&dug, 8}, {&dum, 8}, {&duc, 8}, {&dp, 8}, {&dout, 8},
                         {&mrun, 4}, {&hq, 4}, {&hkv, 4}, {&scale, 4}, {&is_sp, 4}, {&hb, 4}});
            check(zeKernelSetGroupSize(k, 256, 1, 1), "grp qsa tail");
            ze_group_count_t gc{1, (uint32_t)Hkv, 1};
            check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch qsa tail");
            L0.exec();
            std::vector<uint16_t> gs(qs.size());
            L0.copy(gs.data(), dout, gs.size() * 2);
            failures += compare_bf16("out_tail", gs, ref_s, 4e-2, 4e-2);
            zeKernelDestroy(k);
            zeMemFree(L0.ctx, dq); zeMemFree(L0.ctx, dk); zeMemFree(L0.ctx, dv);
            zeMemFree(L0.ctx, dks); zeMemFree(L0.ctx, dvs); zeMemFree(L0.ctx, dug);
            zeMemFree(L0.ctx, dum); zeMemFree(L0.ctx, duc); zeMemFree(L0.ctx, dp); zeMemFree(L0.ctx, dout);
        }

        // Sparse union + tail: M=16 contiguous around 2100, two wg tiles, union groups per tile.
        std::printf("[QSA prefill INT8 sparse union+tail M=16]\n");
        const int Mu = 16;
        std::vector<int> pos_u(Mu);
        for (int m = 0; m < Mu; ++m) pos_u[m] = 2100 + m;
        const int n_wg_u = 2;
        std::vector<int> ug_u((size_t)n_wg_u * 4096, 0), ucnt_u(n_wg_u, 0);
        std::vector<uint8_t> um_u((size_t)n_wg_u * 4096, 0);
        // Per 8-row tile select two complete groups (from earlier tokens) with varied row masks.
        for (int w = 0; w < n_wg_u; ++w) {
            ug_u[(size_t)w * 4096 + 0] = 500 + w * 3;
            ug_u[(size_t)w * 4096 + 1] = 520 + w * 2;
            um_u[(size_t)w * 4096 + 0] = (uint8_t)0xF3;
            um_u[(size_t)w * 4096 + 1] = (uint8_t)0x5C;
            ucnt_u[w] = 2;
        }
        std::vector<std::vector<int>> vis_u(Mu);
        for (int m = 0; m < Mu; ++m) {
            const int w = m / 8, r = m % 8;
            for (int e = 0; e < ucnt_u[w]; ++e) {
                if (um_u[(size_t)w * 4096 + e] & (1u << r)) {
                    int g = ug_u[(size_t)w * 4096 + e];
                    for (int t = 0; t < 4; ++t) vis_u[m].push_back(g * 4 + t);
                }
            }
            int p = pos_u[m];
            int tmin = ((p + 1) >> 2) * 4;
            for (int t = tmin; t <= p; ++t) vis_u[m].push_back(t);
            std::sort(vis_u[m].begin(), vis_u[m].end());
            vis_u[m].erase(std::unique(vis_u[m].begin(), vis_u[m].end()), vis_u[m].end());
        }
        std::vector<uint16_t> ref_u;
        qsa_ref(q_in, k_cache, v_cache, ks, vs, pos_u, &vis_u, Mu, Hq, Hkv, scale, ref_u);
        {
            void* dq = L0.alloc_dev((size_t)Mu * Hq * D * 2); L0.copy(dq, q_in.data(), (size_t)Mu * Hq * D * 2);
            void* dk = L0.alloc_dev(k_cache.size()); L0.copy(dk, k_cache.data(), k_cache.size());
            void* dv = L0.alloc_dev(v_cache.size()); L0.copy(dv, v_cache.data(), v_cache.size());
            void* dks = L0.alloc_dev(ks.size() * 4); L0.copy(dks, ks.data(), ks.size() * 4);
            void* dvs = L0.alloc_dev(vs.size() * 4); L0.copy(dvs, vs.data(), vs.size() * 4);
            void* dug = L0.alloc_dev(ug_u.size() * 4); L0.copy(dug, ug_u.data(), ug_u.size() * 4);
            void* dum = L0.alloc_dev(um_u.size()); L0.copy(dum, um_u.data(), um_u.size());
            void* duc = L0.alloc_dev(ucnt_u.size() * 4); L0.copy(duc, ucnt_u.data(), ucnt_u.size() * 4);
            void* dp = L0.alloc_dev(pos_u.size() * 4); L0.copy(dp, pos_u.data(), pos_u.size() * 4);
            void* dout = L0.alloc_dev((size_t)Mu * Hq * D * 2);
            ze_kernel_handle_t k = create_kernel("qwen4_qsa_xmx_prefill_v2_i8");
            int mrun = Mu, hq = Hq, hkv = Hkv, is_sp = 1, hb = 0;
            set_args(k, {{&dq, 8}, {&dk, 8}, {&dv, 8}, {&dks, 8}, {&dvs, 8},
                         {&dug, 8}, {&dum, 8}, {&duc, 8}, {&dp, 8}, {&dout, 8},
                         {&mrun, 4}, {&hq, 4}, {&hkv, 4}, {&scale, 4}, {&is_sp, 4}, {&hb, 4}});
            check(zeKernelSetGroupSize(k, 256, 1, 1), "grp qsa union");
            ze_group_count_t gc{2, (uint32_t)Hkv, 1};
            check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch qsa union");
            L0.exec();
            std::vector<uint16_t> gu((size_t)Mu * Hq * D);
            L0.copy(gu.data(), dout, gu.size() * 2);
            failures += compare_bf16("out_union", gu, ref_u, 4e-2, 4e-2);
            zeKernelDestroy(k);
            zeMemFree(L0.ctx, dq); zeMemFree(L0.ctx, dk); zeMemFree(L0.ctx, dv);
            zeMemFree(L0.ctx, dks); zeMemFree(L0.ctx, dvs); zeMemFree(L0.ctx, dug);
            zeMemFree(L0.ctx, dum); zeMemFree(L0.ctx, duc); zeMemFree(L0.ctx, dp); zeMemFree(L0.ctx, dout);
        }
    }

    // ================= 2. Indexer score nb4 =================
    {
        const int M = 29, stride = 512, max_g = 512;
        std::printf("[QSA indexer score nb4 BF16 M=29 stride=512]\n");
        std::vector<uint16_t> iq((size_t)M * 4 * 128), kp((size_t)max_g * 128);
        for (auto& x : iq) x = f32_to_bf16(rnd_gauss() * 0.5f);
        for (auto& x : kp) x = f32_to_bf16(rnd_gauss() * 0.5f);
        std::vector<int> pos(M);
        for (int m = 0; m < M; ++m) pos[m] = (int)((m * 71) % 2048);
        pos[M - 1] = 2047; // comp = 512, covers last group
        std::vector<float> ref;
        idx_ref(iq, kp, pos, M, stride, ref);
        void* diq = L0.alloc_dev(iq.size() * 2); L0.copy(diq, iq.data(), iq.size() * 2);
        void* dkp = L0.alloc_dev(kp.size() * 2); L0.copy(dkp, kp.data(), kp.size() * 2);
        void* dp = L0.alloc_dev(pos.size() * 4); L0.copy(dp, pos.data(), pos.size() * 4);
        void* ds = L0.alloc_dev((size_t)M * stride * 4);
        ze_kernel_handle_t k = create_kernel("qwen4_qsa_indexer_score_xmx_bf16_nb4");
        int mrun = M, st = stride;
        set_args(k, {{&diq, 8}, {&dkp, 8}, {&dp, 8}, {&ds, 8}, {&mrun, 4}, {&st, 4}});
        check(zeKernelSetGroupSize(k, 64, 1, 1), "grp idx");
        ze_group_count_t gc{(uint32_t)((stride + 255) / 256), (uint32_t)((M + 7) / 8), 1};
        check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch idx");
        L0.exec();
        std::vector<float> got((size_t)M * stride);
        L0.copy(got.data(), ds, got.size() * 4);
        failures += compare_f32("scores", got, ref, 3e-2, 3e-2);
        zeKernelDestroy(k);
        zeMemFree(L0.ctx, diq); zeMemFree(L0.ctx, dkp); zeMemFree(L0.ctx, dp); zeMemFree(L0.ctx, ds);

        std::printf("[T13 QSA indexer K_pool pack + packed score M=29 stride=512]\n");
        const int Gstride = ((stride + 31) / 32) * 32;
        std::vector<uint32_t> pk((size_t)8 * Gstride * 8, 0u);
        void* diq2 = L0.alloc_dev(iq.size() * 2); L0.copy(diq2, iq.data(), iq.size() * 2);
        void* dksrc2 = L0.alloc_dev(kp.size() * 2); L0.copy(dksrc2, kp.data(), kp.size() * 2);
        void* dpos2 = L0.alloc_dev(pos.size() * 4); L0.copy(dpos2, pos.data(), pos.size() * 4);
        void* dpk = L0.alloc_dev(pk.size() * 4);
        ze_kernel_handle_t kpack = create_kernel("qwen4_qsa_indexer_kpool_pack_bf16");
        int gmax = max_g, gs = Gstride;
        set_args(kpack, {{&dksrc2, 8}, {&dpk, 8}, {&gmax, 4}, {&gs, 4}});
        check(zeKernelSetGroupSize(kpack, 256, 1, 1), "grp pack");
        ze_group_count_t gc_p{(uint32_t)((8LL * Gstride + 255) / 256), 1, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, kpack, &gc_p, nullptr, 0, nullptr), "launch pack");
        L0.exec();
        zeKernelDestroy(kpack);
        void* ds2 = L0.alloc_dev((size_t)M * stride * 4);
        ze_kernel_handle_t kscore = create_kernel("qwen4_qsa_indexer_score_xmx_bf16_nb4_pk");
        int mrun2 = M, st2 = stride, gs2 = Gstride;
        set_args(kscore, {{&diq2, 8}, {&dpk, 8}, {&dpos2, 8}, {&ds2, 8}, {&mrun2, 4}, {&st2, 4}, {&gs2, 4}});
        check(zeKernelSetGroupSize(kscore, 64, 1, 1), "grp pk score");
        ze_group_count_t gc2{(uint32_t)((stride + 255) / 256), (uint32_t)((M + 7) / 8), 1};
        check(zeCommandListAppendLaunchKernel(L0.list, kscore, &gc2, nullptr, 0, nullptr), "launch pk score");
        L0.exec();
        std::vector<float> got_pk((size_t)M * stride);
        L0.copy(got_pk.data(), ds2, got_pk.size() * 4);
        failures += compare_f32("scores_pk", got_pk, ref, 3e-2, 3e-2);
        int ndp = 0;
        for (size_t i = 0; i < got.size(); ++i) if (got[i] != got_pk[i]) ++ndp;
        std::printf("  packed vs nb4 bit-diffs=%d/%zu\n", ndp, got.size());
        failures += ndp ? 1 : 0;
        zeKernelDestroy(kscore);
        zeMemFree(L0.ctx, diq2); zeMemFree(L0.ctx, dksrc2); zeMemFree(L0.ctx, dpos2);
        zeMemFree(L0.ctx, dpk); zeMemFree(L0.ctx, ds2);
    }

    // ================= 2b. Indexer score exact decode path (SLM-staged Q) =================
    {
        struct ExactCase { int M, stride; std::vector<int> pos; };
        const std::vector<ExactCase> cases = {
            {1, 1024, {4095}},                                                // comp = stride, all active
            {4, 2048, {8191, 1000, 4096, 8190}},                              // mixed partial / full rows
            {8, 1025, {4099, 0, 4100, 4095, 1, 4101, 1234, 2}},               // stride not a multiple of 64
        };
        std::printf("[QSA indexer exact BF16 decode path]\n");
        for (const auto& c : cases) {
            const int M = c.M, stride = c.stride;
            std::vector<uint16_t> iq((size_t)M * 4 * 128), kp((size_t)stride * 128);
            for (auto& x : iq) x = f32_to_bf16(rnd_gauss() * 0.5f);
            for (auto& x : kp) x = f32_to_bf16(rnd_gauss() * 0.5f);
            std::vector<float> ref;
            idx_exact_ref(iq, kp, c.pos, M, stride, ref);
            const uint32_t sentinel = 0x7FC0DEADu;
            std::vector<uint32_t> init((size_t)M * stride, sentinel);
            void* diq = L0.alloc_dev(iq.size() * 2); L0.copy(diq, iq.data(), iq.size() * 2);
            void* dkp = L0.alloc_dev(kp.size() * 2); L0.copy(dkp, kp.data(), kp.size() * 2);
            void* dp  = L0.alloc_dev(c.pos.size() * 4); L0.copy(dp, c.pos.data(), c.pos.size() * 4);
            void* ds  = L0.alloc_dev(init.size() * 4); L0.copy(ds, init.data(), init.size() * 4);
            ze_kernel_handle_t k = create_kernel("qwen4_qsa_indexer_score_exact_bf16");
            int mrun = M, st = stride;
            set_args(k, {{&diq, 8}, {&dkp, 8}, {&dp, 8}, {&ds, 8}, {&mrun, 4}, {&st, 4}});
            check(zeKernelSetGroupSize(k, 64, 1, 1), "grp idx exact");
            ze_group_count_t gc{(uint32_t)((stride + 63) / 64), (uint32_t)M, 1};
            check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch idx exact");
            L0.exec();
            std::vector<uint32_t> got(init.size());
            L0.copy(got.data(), ds, got.size() * 4);
            int bitdiff = 0, sentdiff = 0;
            for (int m = 0; m < M; ++m) {
                const int comp = std::min((c.pos[m] + 1) >> 2, stride);
                for (int g = 0; g < stride; ++g) {
                    const size_t idx = (size_t)m * stride + g;
                    if (g < comp) {
                        uint32_t rb;
                        std::memcpy(&rb, &ref[idx], 4);
                        if (got[idx] != rb) ++bitdiff;
                    } else if (got[idx] != sentinel) {
                        ++sentdiff;
                    }
                }
            }
            std::printf("  exact M=%d stride=%d bit-diffs=%d sentinel-diffs=%d\n", M, stride, bitdiff, sentdiff);
            failures += (bitdiff || sentdiff) ? 1 : 0;
            zeKernelDestroy(k);
            zeMemFree(L0.ctx, diq); zeMemFree(L0.ctx, dkp); zeMemFree(L0.ctx, dp); zeMemFree(L0.ctx, ds);
        }
    }

    // ================= 3. GDN WY prep (M=96, partial last chunk) =================
    std::vector<uint16_t> wy_w, wy_u, wy_kd, wy_qd, wy_qk;
    std::vector<float> gend;
    const int Hk = 16, Hv = 32, Mw = 96, nch = 2;
    const int qk_dim = 2 * Hk * 128;
    const int c_qkv = qk_dim + Hv * 128;
    {
        std::printf("[GDN WY prep SG8 M=96 Hk=16 Hv=32 n_chunks=2]\n");
        std::vector<uint16_t> qkv_conv((size_t)Mw * c_qkv);
        for (auto& x : qkv_conv) x = f32_to_bf16(rnd_gauss() * 0.4f);
        std::vector<float> qn((size_t)Mw * Hk * 128), kn((size_t)Mw * Hk * 128);
        for (auto& x : qn) x = rnd_gauss() * 0.4f;
        for (auto& x : kn) x = rnd_gauss() * 0.4f;
        std::vector<float> dec((size_t)Mw * Hv), bet((size_t)Mw * Hv);
        for (size_t i = 0; i < dec.size(); ++i) { dec[i] = 0.88f + 0.1f * rnd_unit(); bet[i] = 0.05f + 0.2f * rnd_unit(); }
        wy_prep_ref(qkv_conv, qn, kn, dec, bet, Mw, Hk, Hv, nch,
                    wy_w, wy_u, wy_kd, wy_qd, wy_qk, gend);
        void* dqkv = L0.alloc_dev(qkv_conv.size() * 2); L0.copy(dqkv, qkv_conv.data(), qkv_conv.size() * 2);
        void* dqn = L0.alloc_dev(qn.size() * 4); L0.copy(dqn, qn.data(), qn.size() * 4);
        void* dkn = L0.alloc_dev(kn.size() * 4); L0.copy(dkn, kn.data(), kn.size() * 4);
        void* ddec = L0.alloc_dev(dec.size() * 4); L0.copy(ddec, dec.data(), dec.size() * 4);
        void* dbet = L0.alloc_dev(bet.size() * 4); L0.copy(dbet, bet.data(), bet.size() * 4);
        void* dww = L0.alloc_dev(wy_w.size() * 2);
        void* dwu = L0.alloc_dev(wy_u.size() * 2);
        void* dwkd = L0.alloc_dev(wy_kd.size() * 2);
        void* dwqd = L0.alloc_dev(wy_qd.size() * 2);
        void* dwqk = L0.alloc_dev(wy_qk.size() * 2);
        void* dge = L0.alloc_dev(gend.size() * 4);
        ze_kernel_handle_t k = create_kernel("qwen4_gdn_wy_prep_c64");
        int mrun = Mw, hk = Hk, hv = Hv, nc = nch;
        set_args(k, {{&dqkv, 8}, {&dqn, 8}, {&dkn, 8}, {&ddec, 8}, {&dbet, 8},
                     {&dww, 8}, {&dwu, 8}, {&dwkd, 8}, {&dwqd, 8}, {&dwqk, 8}, {&dge, 8},
                     {&mrun, 4}, {&hk, 4}, {&hv, 4}, {&nc, 4}});
        check(zeKernelSetGroupSize(k, 64, 1, 1), "grp prep");
        ze_group_count_t gc{(uint32_t)nch, (uint32_t)Hv, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch prep");
        L0.exec();
        std::vector<uint16_t> gww(wy_w.size()), gwu(wy_u.size()), gwkd(wy_kd.size()),
            gwqd(wy_qd.size()), gwqk(wy_qk.size());
        std::vector<float> gge(gend.size());
        L0.copy(gww.data(), dww, gww.size() * 2); L0.copy(gwu.data(), dwu, gwu.size() * 2);
        L0.copy(gwkd.data(), dwkd, gwkd.size() * 2); L0.copy(gwqd.data(), dwqd, gwqd.size() * 2);
        L0.copy(gwqk.data(), dwqk, gwqk.size() * 2); L0.copy(gge.data(), dge, gge.size() * 4);
        failures += compare_f32("chunk_g_end", gge, gend, 2e-5, 2e-5);
        failures += compare_bf16("wy_qd", gwqd, wy_qd, 3e-2, 3e-2);
        failures += compare_bf16("wy_qk", gwqk, wy_qk, 4e-2, 4e-2);
        failures += compare_bf16("wy_kd", gwkd, wy_kd, 4e-2, 4e-2);
        failures += compare_bf16("wy_w", gww, wy_w, 5e-2, 5e-2);
        failures += compare_bf16("wy_u", gwu, wy_u, 5e-2, 5e-2);
        zeKernelDestroy(k);
        zeMemFree(L0.ctx, dqkv); zeMemFree(L0.ctx, dqn); zeMemFree(L0.ctx, dkn);
        zeMemFree(L0.ctx, ddec); zeMemFree(L0.ctx, dbet); zeMemFree(L0.ctx, dww);
        zeMemFree(L0.ctx, dwu); zeMemFree(L0.ctx, dwkd); zeMemFree(L0.ctx, dwqd);
        zeMemFree(L0.ctx, dwqk); zeMemFree(L0.ctx, dge);
    }

    // ================= 4. GDN WY recur FP32 and BF16 state (M=96, partial last chunk) =================
    for (int state_bf16 = 0; state_bf16 < 2; ++state_bf16) {
        std::printf("[GDN WY recur SG8 %s M=96 Hv=32 n_chunks=2]\n",
                    state_bf16 ? "BF16 state" : "FP32 state");
        // Fresh random WY inputs with valid propagation through 2 chunks; zero padded last-chunk rows.
        std::vector<uint16_t> rw = wy_w, ru = wy_u, rkd = wy_kd, rqd = wy_qd, rqk = wy_qk;
        for (auto& x : rw) x = f32_to_bf16(bf16_to_f32(x) * 0.35f);
        for (auto& x : ru) x = f32_to_bf16(bf16_to_f32(x) * 0.35f);
        for (auto& x : rqd) x = f32_to_bf16(bf16_to_f32(x) * 0.35f);
        for (auto& x : rkd) x = f32_to_bf16(bf16_to_f32(x) * 0.35f);
        for (auto& x : rqk) x = f32_to_bf16(bf16_to_f32(x) * 0.35f);
        std::vector<float> rg = gend;
        // zero padded rows/cols of chunk 1 (M=96 -> L=32)
        auto zero_chunk_tail = [&]() {
            for (int hv = 0; hv < Hv; ++hv) {
                for (int c = 0; c < nch; ++c) {
                    int t0 = c * 64, L = std::min(64, Mw - t0);
                    size_t cw = ((size_t)hv * nch + c) * 64 * 128;
                    size_t ckd = ((size_t)hv * nch + c) * 128 * 64;
                    size_t cqk = ((size_t)hv * nch + c) * 64 * 64;
                    for (int t = L; t < 64; ++t) {
                        for (int d = 0; d < 128; ++d) {
                            rw[cw + (size_t)t * 128 + d] = 0;
                            ru[cw + (size_t)t * 128 + d] = 0;
                            rqd[cw + (size_t)t * 128 + d] = 0;
                            rkd[ckd + (size_t)d * 64 + t] = 0;
                        }
                        for (int j = 0; j < 64; ++j) rqk[cqk + (size_t)t * 64 + j] = 0;
                    }
                }
            }
        };
        zero_chunk_tail();
        const size_t surv = (size_t)128 * 128;
        std::vector<float> S0f((size_t)Hv * surv);
        for (auto& x : S0f) x = rnd_gauss() * 0.2f;
        std::vector<uint16_t> S0b(S0f.size());
        for (size_t i = 0; i < S0f.size(); ++i) S0b[i] = f32_to_bf16(S0f[i]);
        std::vector<uint16_t> o_ref;
        std::vector<float> S_ref_f;
        std::vector<uint16_t> S_ref_b;
        if (state_bf16) wy_recur_ref<uint16_t>(rw, ru, rkd, rqd, rqk, rg, S0b, Mw, Hv, nch, o_ref, S_ref_b);
        else            wy_recur_ref<float>(rw, ru, rkd, rqd, rqk, rg, S0f, Mw, Hv, nch, o_ref, S_ref_f);
        void* dww = L0.alloc_dev(rw.size() * 2); L0.copy(dww, rw.data(), rw.size() * 2);
        void* dwu = L0.alloc_dev(ru.size() * 2); L0.copy(dwu, ru.data(), ru.size() * 2);
        void* dwkd = L0.alloc_dev(rkd.size() * 2); L0.copy(dwkd, rkd.data(), rkd.size() * 2);
        void* dwqd = L0.alloc_dev(rqd.size() * 2); L0.copy(dwqd, rqd.data(), rqd.size() * 2);
        void* dwqk = L0.alloc_dev(rqk.size() * 2); L0.copy(dwqk, rqk.data(), rqk.size() * 2);
        void* dge = L0.alloc_dev(rg.size() * 4); L0.copy(dge, rg.data(), rg.size() * 4);
        void* ds = L0.alloc_dev((state_bf16 ? S0b.size() * 2 : S0f.size() * 4));
        if (state_bf16) L0.copy(ds, S0b.data(), S0b.size() * 2);
        else            L0.copy(ds, S0f.data(), S0f.size() * 4);
        void* dout = L0.alloc_dev((size_t)Mw * Hv * 128 * 2);
        ze_kernel_handle_t k = create_kernel(state_bf16 ? "qwen4_gdn_wy_recur_c64_bf16s"
                                                        : "qwen4_gdn_wy_recur_c64");
        int mrun = Mw, hv = Hv, nc = nch, commit = 1, wout = 1;
        set_args(k, {{&dww, 8}, {&dwu, 8}, {&dwkd, 8}, {&dwqd, 8}, {&dwqk, 8}, {&dge, 8},
                     {&ds, 8}, {&dout, 8}, {&mrun, 4}, {&hv, 4}, {&nc, 4}, {&commit, 4}, {&wout, 4}});
        check(zeKernelSetGroupSize(k, 128, 1, 1), "grp recur");
        ze_group_count_t gc{4, (uint32_t)Hv, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch recur");
        L0.exec();
        std::vector<uint16_t> got((size_t)Mw * Hv * 128);
        L0.copy(got.data(), dout, got.size() * 2);
        failures += compare_bf16("o_out", got, o_ref, 5e-2, 5e-2);
        if (state_bf16) {
            std::vector<uint16_t> Sg(S0b.size());
            L0.copy(Sg.data(), ds, Sg.size() * 2);
            failures += compare_bf16("S_state", Sg, S_ref_b, 5e-2, 5e-2);
        } else {
            std::vector<float> Sg(S0f.size());
            L0.copy(Sg.data(), ds, Sg.size() * 4);
            failures += compare_f32("S_state", Sg, S_ref_f, 2e-3, 5e-2);
        }
        zeKernelDestroy(k);
        zeMemFree(L0.ctx, dww); zeMemFree(L0.ctx, dwu); zeMemFree(L0.ctx, dwkd);
        zeMemFree(L0.ctx, dwqd); zeMemFree(L0.ctx, dwqk); zeMemFree(L0.ctx, dge);
        zeMemFree(L0.ctx, ds); zeMemFree(L0.ctx, dout);
    }

    // ================= 5. hf_dpas_m32_sk4 (XeBit4 W4A8 dense prompt GEMM) =================
    {
        const int M = 29, N = 37, K = 128;
        std::printf("[hf_dpas_m32_sk4 SG8 W4A8 M=29 N=37 K=128]\n");
        std::vector<int8_t> A((size_t)M * K);
        for (auto& x : A) x = (int8_t)(rnd() % 255 - 127);
        std::vector<uint32_t> W((size_t)(K / 8) * N);
        for (auto& x : W) x = rnd();
        std::vector<uint16_t> U((size_t)(K / 64) * N);
        for (auto& x : U) x = (uint16_t)rnd();
        std::vector<float> Sx(M), Dr(N), Bias(N);
        for (auto& x : Sx) x = 1e-4f + 3e-4f * rnd_unit();
        for (auto& x : Dr) x = 0.05f + 0.1f * rnd_unit();
        for (auto& x : Bias) x = rnd_sym() * 0.1f;
        // CPU decode of the interleaved XeBit4 packing.
        std::vector<int8_t> Wdec((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                const int row = k / 8, kin = k % 8;
                const int nib_idx = (kin < 4) ? (2 * kin) : (2 * (kin - 4) + 1);
                const uint32_t word = W[(size_t)row * N + n];
                const int code = (int)((word >> (4 * nib_idx)) & 0xFu);
                const int grp = (k % 64) / 16;
                const int un = (int)((U[(size_t)(k / 64) * N + n] >> (4 * grp)) & 0xFu) + 1;
                Wdec[(size_t)n * K + k] = (int8_t)((code - 8) * un);
            }
        }
        std::vector<uint16_t> Cref((size_t)M * N, 0), Cgot((size_t)M * N, 0);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                long long s = 0;
                for (int k = 0; k < K; ++k)
                    s += (long long)A[(size_t)m * K + k] * (long long)Wdec[(size_t)n * K + k];
                float fv = (float)s * (Sx[m] * Dr[n]) + Bias[n];
                Cref[(size_t)m * N + n] = f32_to_bf16(fv);
            }
        void* dA = L0.alloc_dev(A.size()); L0.copy(dA, A.data(), A.size());
        void* dW = L0.alloc_dev(W.size() * 4); L0.copy(dW, W.data(), W.size() * 4);
        void* dU = L0.alloc_dev(U.size() * 2); L0.copy(dU, U.data(), U.size() * 2);
        void* dSx = L0.alloc_dev(Sx.size() * 4); L0.copy(dSx, Sx.data(), Sx.size() * 4);
        void* dDr = L0.alloc_dev(Dr.size() * 4); L0.copy(dDr, Dr.data(), Dr.size() * 4);
        void* dBias = L0.alloc_dev(Bias.size() * 4); L0.copy(dBias, Bias.data(), Bias.size() * 4);
        void* dC = L0.alloc_dev(Cref.size() * 2);
        void* dCi = L0.alloc_dev((size_t)M * N * 4);
        ze_kernel_handle_t k = nullptr;
        {
            ze_kernel_desc_t kd{}; kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
            kd.pKernelName = "hf_dpas_m32_sk4";
            check(zeKernelCreate(hfmod, &kd, &k), "hf_dpas_m32_sk4");
            ze_kernel_properties_t kp{}; kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
            check(zeKernelGetProperties(k, &kp), "hf props");
            std::printf("kernel %-42s spill=%u private=%u local=%u maxSG=%u reqSG=%u\n",
                        "hf_dpas_m32_sk4", kp.spillMemSize, kp.privateMemSize, kp.localMemSize,
                        kp.maxSubgroupSize, kp.requiredSubgroupSize);
        }
        int mrun = M, nrun = N, krun = K, dump = 0;
        set_args(k, {{&dA, 8}, {&dW, 8}, {&dU, 8}, {&dSx, 8}, {&dDr, 8}, {&dBias, 8},
                     {&dC, 8}, {&dCi, 8}, {&mrun, 4}, {&nrun, 4}, {&krun, 4}, {&dump, 4}});
        check(zeKernelSetGroupSize(k, 128, 1, 1), "grp hf");
        ze_group_count_t gc{(uint32_t)((N + 31) / 32), (uint32_t)((M + 31) / 32), 1};
        check(zeCommandListAppendLaunchKernel(L0.list, k, &gc, nullptr, 0, nullptr), "launch hf");
        L0.exec();
        L0.copy(Cgot.data(), dC, Cgot.size() * 2);
        failures += compare_bf16("C_bf16", Cgot, Cref, 2e-2, 2e-2);
        zeKernelDestroy(k);
        zeMemFree(L0.ctx, dA); zeMemFree(L0.ctx, dW); zeMemFree(L0.ctx, dU);
        zeMemFree(L0.ctx, dSx); zeMemFree(L0.ctx, dDr); zeMemFree(L0.ctx, dBias);
        zeMemFree(L0.ctx, dC); zeMemFree(L0.ctx, dCi);
    }

    std::printf("RESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
