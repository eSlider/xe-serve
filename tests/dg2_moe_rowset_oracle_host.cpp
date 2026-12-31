// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the T7 DG2 SG8 XeBit3 row-set long-M MoE kernels in
// kernels/qwen4_dg2_sg8.cl (acm_g10 / pci 0x5690):
//   qwen4_moe_route_tiles_sg8
//   qwen4_moe_rowset_quant_had128_sg8
//   qwen4_moe_rowset_silu_quant_had128_sg8
//   qwen4_moe_rowset_pack_sg8
//   qwen4_moe_w3a8_rowset_sg8
// Cases cover M=64/128/512/2048 shapes, pair/tile tails, N/K tails, invalid
// id sentinel rows, bias/null-bias, token and pair activation columns and a
// two-stage gate_up -> SiLU*up+FWHT+quant (pair_map) -> down chain against
// CPU references. Docker only, discrete card only.

#include <level_zero/ze_api.h>

#include <algorithm>
#include <chrono>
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

struct Arg {
    bool is_ptr;
    const void* p;
    int v;
};
Arg PA(const void* p) { return Arg{true, p, 0}; }
Arg IA(int v) { return Arg{false, nullptr, v}; }

struct Dev {
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t list = nullptr;
    ze_module_handle_t mod = nullptr;

    void init() {
        check(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
        uint32_t nd = 0;
        check(zeDriverGet(&nd, nullptr), "zeDriverGet(count)");
        std::vector<ze_driver_handle_t> drv(nd);
        check(zeDriverGet(&nd, drv.data()), "zeDriverGet");
        bool found = false;
        for (uint32_t d = 0; d < nd && !found; ++d) {
            uint32_t nde = 0;
            check(zeDeviceGet(drv[d], &nde, nullptr), "zeDeviceGet(count)");
            std::vector<ze_device_handle_t> devs(nde);
            check(zeDeviceGet(drv[d], &nde, devs.data()), "zeDeviceGet");
            for (uint32_t i = 0; i < nde; ++i) {
                ze_device_properties_t p{};
                p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                check(zeDeviceGetProperties(devs[i], &p), "zeDeviceGetProperties");
                if (p.deviceId == 0x5690) {
                    dev = devs[i];
                    ze_context_desc_t cd{};
                    cd.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
                    check(zeContextCreate(drv[d], &cd, &ctx), "zeContextCreate");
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
        for (uint32_t i = 0; i < ng; ++i) {
            if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { ordinal = i; break; }
        }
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

    void module(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) { std::perror(path); std::exit(2); }
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> bin((size_t)sz);
        if (std::fread(bin.data(), 1, (size_t)sz, f) != (size_t)sz) { std::perror("read"); std::exit(2); }
        std::fclose(f);
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = bin.size();
        md.pInputModule = bin.data();
        md.pBuildFlags = "-ze-opt-large-register-file";
        ze_module_build_log_handle_t log = nullptr;
        ze_result_t r = zeModuleCreate(ctx, dev, &md, &mod, &log);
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
        check(r, path);
    }

    void* alloc(size_t bytes) {
        ze_host_mem_alloc_desc_t hd{};
        hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        void* p = nullptr;
        check(zeMemAllocHost(ctx, &hd, bytes ? bytes : 64, 64, &p), "alloc");
        std::memset(p, 0, bytes);
        return p;
    }

    ze_kernel_handle_t kernel(const char* name) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(mod, &kd, &k), name);
        ze_kernel_properties_t pr{};
        pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(k, &pr) == ZE_RESULT_SUCCESS &&
            (std::strstr(name, "moe_route_tiles_sg8") != nullptr ||
             std::strstr(name, "rowset_") != nullptr || std::strstr(name, "w3a8_rowset") != nullptr)) {
            std::printf("  [kernel %s] reqSubGroup=%u localMem=%u private=%u spill=%u\n",
                        name, pr.requiredSubgroupSize, pr.localMemSize,
                        pr.privateMemSize, pr.spillMemSize);
        }
        return k;
    }

    void launch(ze_kernel_handle_t k, uint32_t lx, uint32_t gx, uint32_t gy,
                const std::vector<Arg>& args) {
        uint32_t idx = 0;
        for (const Arg& a : args) {
            if (a.is_ptr) {
                const void* p = a.p;
                check(zeKernelSetArgumentValue(k, idx++, sizeof(void*), &p), "arg ptr");
            } else {
                int v = a.v;
                check(zeKernelSetArgumentValue(k, idx++, sizeof(int), &v), "arg int");
            }
        }
        check(zeKernelSetGroupSize(k, lx, 1, 1), "group size");
        ze_group_count_t gc{gx, gy, 1};
        check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
    }

    double launch_timed(ze_kernel_handle_t k, uint32_t lx, uint32_t gx, uint32_t gy,
                        const std::vector<Arg>& args, int reps) {
        uint32_t idx = 0;
        for (const Arg& a : args) {
            if (a.is_ptr) {
                const void* p = a.p;
                check(zeKernelSetArgumentValue(k, idx++, sizeof(void*), &p), "arg ptr");
            } else {
                int v = a.v;
                check(zeKernelSetArgumentValue(k, idx++, sizeof(int), &v), "arg int");
            }
        }
        check(zeKernelSetGroupSize(k, lx, 1, 1), "group size");
        ze_group_count_t gc{gx, gy, 1};
        for (int i = 0; i < reps; ++i)
            check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(list), "close");
        const auto t0 = std::chrono::steady_clock::now();
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        const auto t1 = std::chrono::steady_clock::now();
        check(zeCommandListReset(list), "reset");
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    }
};

// ------------------------------ CPU references -----------------------------
void dec3_32_ref(uint32_t w0, uint32_t w1, uint32_t w2, int ul, int uh, int8_t out[32]) {
    for (int k = 0; k < 32; ++k) {
        const int lo = (k < 16) ? (int)((w0 >> (2 * k)) & 3u)
                                : (int)((w1 >> (2 * (k - 16))) & 3u);
        const int hi = (int)((w2 >> k) & 1u);
        const int u = (k < 16) ? ul : uh;
        out[k] = (int8_t)(((lo | (hi << 2)) - 4) * u);
    }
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

void quant_ref(const uint16_t* X, const int8_t* signs, int n_cols, int K,
               std::vector<int8_t>& xq, std::vector<float>& xd, int* tpc_out = nullptr) {
    const int tpc = ((n_cols + 31) / 32) * 32;
    if (tpc_out) *tpc_out = tpc;
    xq.assign((size_t)(K / 32) * tpc * 32, 0);
    xd.assign((size_t)(K / 256) * tpc, 0.0f);
    std::vector<float> rot((size_t)K);
    for (int tok = 0; tok < n_cols; ++tok) {
        for (int blk = 0; blk < K / 128; ++blk) {
            float v[128];
            for (int k = 0; k < 128; ++k) {
                const int g = blk * 128 + k;
                v[k] = bf2f(X[(size_t)tok * K + g]) * (float)signs[g];
            }
            fwht128_scalar(v);
            for (int k = 0; k < 128; ++k) rot[(size_t)blk * 128 + k] = v[k];
        }
        for (int kb = 0; kb < K / 256; ++kb) {
            float bm = 0.0f;
            for (int k = 0; k < 256; ++k) bm = std::fmax(bm, std::fabs(rot[(size_t)kb * 256 + k]));
            const float qs = bm / 127.0f;
            const float iq = (bm > 1e-30f) ? (127.0f / bm) : 0.0f;
            xd[(size_t)kb * tpc + tok] = qs;
            for (int k = 0; k < 256; ++k) {
                const int g = kb * 256 + k;
                const int qi = (int)std::nearbyint(std::fmin(std::fmax(rot[(size_t)g] * iq, -127.0f), 127.0f));
                xq[((size_t)(g / 32) * tpc + tok) * 32 + (g & 31)] = (int8_t)qi;
            }
        }
    }
}

void silu_quant_ref(const uint16_t* GU, const int8_t* signs, int P, int I, int tpc,
                    std::vector<int8_t>& xq, std::vector<float>& xd) {
    xq.assign((size_t)(I / 32) * tpc * 32, 0);
    xd.assign((size_t)(I / 256) * tpc, 0.0f);
    std::vector<float> rot((size_t)I);
    const int N2 = 2 * I;
    for (int p = 0; p < P; ++p) {
        for (int blk = 0; blk < I / 128; ++blk) {
            float v[128];
            for (int k = 0; k < 128; ++k) {
                const int g = blk * 128 + k;
                const float gf = bf2f(GU[(size_t)p * N2 + g]);
                const float uf = bf2f(GU[(size_t)p * N2 + I + g]);
                const float act = (gf / (1.0f + std::exp(-gf))) * uf;
                const uint16_t bf = f2bf(act);
                v[k] = bf2f(bf) * (float)signs[g];
            }
            fwht128_scalar(v);
            for (int k = 0; k < 128; ++k) rot[(size_t)blk * 128 + k] = v[k];
        }
        for (int kb = 0; kb < I / 256; ++kb) {
            float bm = 0.0f;
            for (int k = 0; k < 256; ++k) bm = std::fmax(bm, std::fabs(rot[(size_t)kb * 256 + k]));
            const float qs = bm / 127.0f;
            const float iq = (bm > 1e-30f) ? (127.0f / bm) : 0.0f;
            xd[(size_t)kb * tpc + p] = qs;
            for (int k = 0; k < 256; ++k) {
                const int g = kb * 256 + k;
                const int qi = (int)std::nearbyint(std::fmin(std::fmax(rot[(size_t)g] * iq, -127.0f), 127.0f));
                xq[((size_t)(g / 32) * tpc + p) * 32 + (g & 31)] = (int8_t)qi;
            }
        }
    }
}

struct Weights {
    int E = 0, N = 0, K = 0;
    bool has_bias = false;
    std::vector<uint32_t> q;
    std::vector<uint16_t> u;
    std::vector<float> d, bias;
    std::vector<int8_t> dec;  // [E][K/32][N][32]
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
            for (auto& v : bias) v = 0.04f * rng.sym();
        }
        dec.assign((size_t)E * (K / 32) * N * 32, 0);
        for (int e = 0; e < E; ++e)
            for (int j = 0; j < K / 32; ++j)
                for (int n = 0; n < N; ++n) {
                    const uint32_t w0 = q[((size_t)e * q_rows + 3 * j + 0) * N + n];
                    const uint32_t w1 = q[((size_t)e * q_rows + 3 * j + 1) * N + n];
                    const uint32_t w2 = q[((size_t)e * q_rows + 3 * j + 2) * N + n];
                    const uint16_t u16 = u[((size_t)e * u_rows + (j >> 1)) * N + n];
                    const int sh = (j & 1) ? 8 : 0;
                    dec3_32_ref(w0, w1, w2, (int)((u16 >> sh) & 0xFu) + 1,
                                (int)((u16 >> (sh + 4)) & 0xFu) + 1,
                                &dec[(((size_t)e * (K / 32) + j) * N + n) * 32]);
                }
    }
};

bool verify_route(const std::vector<int>& ids, int M, int topk, int E,
                  const int* pairs_host, const int* tiles_host, int nt, std::string& why) {
    const int P = M * topk;
    const int max_tiles = (P + 31) / 32 + E + 2;
    if (nt <= 0 || nt > max_tiles) { why = "nt out of bounds"; return false; }
    std::vector<int> seen((size_t)P, 0), expect_cnt((size_t)E + 1, 0), got_cnt((size_t)E + 1, 0);
    for (int p = 0; p < P; ++p) {
        const int id = ids[(size_t)p];
        ++expect_cnt[(size_t)((id >= 0 && id < E) ? id : E)];
    }
    for (int p = 0; p < P; ++p) {
        const int v = pairs_host[p];
        if (v < 0 || v >= P) { why = "pair value out of range"; return false; }
        ++seen[(size_t)v];
    }
    for (int p = 0; p < P; ++p) if (seen[(size_t)p] != 1) { why = "pair missing/duplicate"; return false; }
    for (int t = 0; t < nt; ++t) {
        const int e = tiles_host[3 * t + 0], first = tiles_host[3 * t + 1], cnt = tiles_host[3 * t + 2];
        if (e < 0 || e > E || cnt <= 0 || cnt > 32 || first < 0 || first + cnt > P) {
            why = "tile fields out of bounds"; return false;
        }
        got_cnt[(size_t)e] += cnt;
        for (int m = 0; m < cnt; ++m) {
            const int p = pairs_host[first + m];
            const int id = ids[(size_t)p];
            const int want_e = (id >= 0 && id < E) ? id : E;
            if (want_e != e) { why = "pair in wrong expert bucket"; return false; }
        }
    }
    for (int e = 0; e <= E; ++e) if (got_cnt[(size_t)e] != expect_cnt[(size_t)e]) {
        why = "bucket counts mismatch"; return false;
    }
    return true;
}

bool cmp_quant(const int8_t* gxq, const float* gxd,
               const std::vector<int8_t>& rxq, const std::vector<float>& rxd,
               int K, int tpc, int n_cols, const char* tag, int* exact_out) {
    size_t exact = 0, total = 0, bad = 0;
    double max_rel = 0.0;
    for (int kb = 0; kb < K / 256; ++kb) {
        for (int c = 0; c < n_cols; ++c) {
            const float gs = gxd[(size_t)kb * tpc + c], rs = rxd[(size_t)kb * tpc + c];
            const double srel = std::fabs((double)gs - (double)rs) / std::fmax((double)std::fabs(rs), 1e-12);
            max_rel = std::max(max_rel, srel);
            if (srel > 0.02) ++bad;
            for (int k = 0; k < 256; ++k) {
                const int gidx = kb * 256 + k;
                const int j32 = gidx / 32, off = gidx & 31;
                const int gq = (int)gxq[((size_t)j32 * tpc + c) * 32 + off];
                const int rq = (int)rxq[((size_t)j32 * tpc + c) * 32 + off];
                const double gv = (double)gq * (double)gs, rv = (double)rq * (double)rs;
                const double ad = std::fabs(gv - rv);
                const double denom = std::fmax(std::fabs(rv), 1.0);
                if (ad > 0.05 * denom + 2.0) {
                    if (bad < 3) std::printf("  %s quant mismatch kb=%d c=%d k=%d exp_q=%d got_q=%d exp_s=%g got_s=%g\n",
                                             tag, kb, c, k, rq, gq, rs, gs);
                    ++bad;
                }
                if (gq == rq) ++exact;
                ++total;
            }
        }
    }
    if (exact_out) *exact_out = (int)(exact * 100 / std::max<size_t>(total, 1));
    if (bad) std::printf("  %s quant bad=%zu max_sx_rel=%.3g\n", tag, bad, max_rel);
    return bad == 0;
}

bool cmp_pack(const int8_t* gxq, const float* gxd, int tpc, int K,
              const int* pairs_host, const int* tiles_host, int nt,
              int n_used, int ne11, int n_cols, int out_row_stride,
              const int8_t* goq, const float* god, const uint64_t* goo,
              std::string& why) {
    const int nb = K / 256;
    size_t bad = 0;
    for (int ti = 0; ti < nt; ++ti) {
        const int first = tiles_host[3 * ti + 1], cnt = tiles_host[3 * ti + 2];
        for (int m = 0; m < cnt; ++m) {
            const int p = pairs_host[first + m];
            const int t = p / n_used, i = p % n_used;
            const int col = std::min(std::max((i % ne11) + t * ne11, 0), n_cols - 1);
            if (goo[(size_t)ti * 32 + m] != (uint64_t)p * (uint64_t)out_row_stride) ++bad;
            for (int kb = 0; kb < nb; ++kb) {
                const float exp_d = gxd[(size_t)kb * tpc + col];
                if (std::memcmp(&god[((size_t)ti * nb + kb) * 32 + m], &exp_d, 4) != 0) ++bad;
                for (int sb = 0; sb < 8; ++sb) {
                    const int j32 = kb * 8 + sb;
                    const int8_t* src = gxq + ((size_t)j32 * tpc + col) * 32;
                    const int8_t* dst = goq + ((size_t)ti * (K / 32) + j32) * 32 * 32 + (size_t)m * 32;
                    if (std::memcmp(src, dst, 32) != 0) ++bad;
                }
            }
        }
    }
    if (bad) why = "pack mismatch count=" + std::to_string(bad);
    return bad == 0;
}

void gemm_direct_ref(const Weights& w, const int8_t* xq, const float* xd, int tpc,
                     const std::vector<int>& ids, int n_used, int ne11, int n_cols,
                     int out_row_stride, int P, std::vector<uint16_t>& out) {
    out.assign((size_t)P * (size_t)out_row_stride, 0);
    const int K = w.K, N = w.N, nb = K / 256;
    for (int p = 0; p < P; ++p) {
        const int e = ids[(size_t)p];
        const size_t row = (size_t)p * (size_t)out_row_stride;
        if (e < 0 || e >= w.E) continue;
        const int token = p / n_used, slot = p % n_used;
        const int col = std::min(std::max((slot % ne11) + token * ne11, 0), n_cols - 1);
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int kb = 0; kb < nb; ++kb) {
                const float xv = xd[(size_t)kb * tpc + col];
                int block_sum = 0;
                for (int k = 0; k < 256; ++k) {
                    const int j32 = kb * 8 + (k >> 5);
                    const int8_t qv = xq[((size_t)j32 * tpc + col) * 32 + (k & 31)];
                    const int8_t wv = w.dec[(((size_t)e * (K / 32) + j32) * N + n) * 32 + (k & 31)];
                    block_sum += (int)qv * (int)wv;
                }
                acc = std::fma((float)block_sum, xv, acc);
            }
            const float bc = w.has_bias ? w.bias[(size_t)e * N + n] : 0.0f;
            out[row + n] = f2bf(std::fma(acc, w.d[(size_t)e * N + n], bc));
        }
    }
}

bool cmp_out(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
             const std::vector<int>& ids, int E, int N, int P, const char* tag,
             int* exact_out) {
    size_t exact = 0, bad = 0, nonfinite = 0, total = got.size();
    double max_rel = 0.0;
    for (size_t i = 0; i < total; ++i) {
        const float g = bf2f(got[i]), r = bf2f(ref[i]);
        if (!std::isfinite(g)) { ++nonfinite; continue; }
        const double ad = std::fabs((double)g - (double)r);
        const double denom = std::fmax((double)std::fabs(r), 1.0);
        const double rd = ad / denom;
        max_rel = std::max(max_rel, rd);
        if (got[i] == ref[i]) ++exact;
        if (ad > 0.02 * denom + 1e-3) {
            if (bad < 3) std::printf("  %s mismatch p=%zu n=%zu exp=%g got=%g\n",
                                     tag, i / (size_t)N, i % (size_t)N, (double)r, (double)g);
            ++bad;
        }
    }
    size_t zbad = 0;
    for (int p = 0; p < P; ++p) {
        if (ids[(size_t)p] >= 0 && ids[(size_t)p] < E) continue;
        for (int n = 0; n < N; ++n) if (got[(size_t)p * N + n] != 0) ++zbad;
    }
    if (exact_out) *exact_out = (int)(exact * 100 / std::max<size_t>(total, 1));
    if (bad || nonfinite || zbad) {
        std::printf("  %s bad=%zu nonfinite=%zu zero_bad=%zu max_rel=%.3g\n", tag, bad, nonfinite, zbad, max_rel);
    }
    return bad == 0 && nonfinite == 0 && zbad == 0;
}

// ------------------------------ GPU test cases -----------------------------
struct Kernels {
    ze_kernel_handle_t route, quant, silu, pack, gemm;
};
Kernels g_k{};

int g_fail = 0, g_total = 0;

// Chunked layer-major calls pass local activation rows with a non-zero global
// output column tok0: X row 0 maps to xq/xd column tok0.
void run_quant_tok0_case(Dev& D) {
    ++g_total;
    Rng rng;
    const int K = 512, n = 17, tok0 = 32;
    const int tpc = ((tok0 + n + 31) / 32) * 32;
    std::vector<int8_t> signs((size_t)K);
    for (auto& s : signs) s = (rng.next() & 1u) ? 1 : -1;
    std::vector<uint16_t> X((size_t)n * K);
    for (auto& x : X) x = f2bf(0.5f * rng.sym());
    void* pX = D.alloc(X.size() * 2);
    void* pSigns = D.alloc(signs.size());
    void* pXq = D.alloc((size_t)K * tpc);
    void* pXd = D.alloc((size_t)(K / 256) * tpc * 4);
    std::memcpy(pX, X.data(), X.size() * 2);
    std::memcpy(pSigns, signs.data(), signs.size());
    const uint32_t lx = (uint32_t)((K / 128) * 8);
    D.launch(g_k.quant, lx, (uint32_t)n, 1,
             {PA(pX), PA(pSigns), PA(pXq), PA(pXd), IA(K), IA(tpc), IA(tok0)});
    std::vector<int8_t> rq;
    std::vector<float> rd;
    quant_ref(X.data(), signs.data(), n, K, rq, rd);
    const int tpc_ref = ((n + 31) / 32) * 32;
    size_t bad = 0, exact = 0, total = 0;
    for (int kb = 0; kb < K / 256; ++kb) {
        for (int c = 0; c < n; ++c) {
            const int gc = tok0 + c;
            const float gs = ((const float*)pXd)[(size_t)kb * tpc + gc];
            const float rs = rd[(size_t)kb * tpc_ref + c];
            if (std::fabs((double)gs - (double)rs) > 0.02 * std::fmax(std::fabs((double)rs), 1e-12)) ++bad;
            for (int k = 0; k < 256; ++k) {
                const int gidx = kb * 256 + k;
                const int j32 = gidx / 32, off = gidx & 31;
                const int gq = (int)((const int8_t*)pXq)[((size_t)j32 * tpc + gc) * 32 + off];
                const int rq_ = (int)rq[((size_t)j32 * tpc_ref + c) * 32 + off];
                const double gv = (double)gq * (double)gs, rv = (double)rq_ * (double)rs;
                if (std::fabs(gv - rv) > 0.05 * std::fmax(std::fabs(rv), 1.0) + 2.0) ++bad;
                if (gq == rq_) ++exact;
                ++total;
            }
        }
    }
    const bool ok = (bad == 0);
    std::printf("  %-18s K=%d rows=%d tok0=%d tpc=%d q_exact=%d%% %s\n",
                "quant_tok0", K, n, tok0, tpc,
                (int)(exact * 100 / std::max<size_t>(total, 1)), ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
    zeMemFree(D.ctx, pX); zeMemFree(D.ctx, pSigns); zeMemFree(D.ctx, pXq); zeMemFree(D.ctx, pXd);
}

void run_case(Dev& D, const std::string& name, int M, int topk, int E, int N, int K,
              bool bias_on, bool inject_invalid, bool pair_columns) {
    ++g_total;
    Rng rng;
    const int P = M * topk;
    const int P_tok = M * topk;
    const int n_cols = pair_columns ? P_tok : M;
    const int ne11 = pair_columns ? topk : 1;
    const int tpc = ((n_cols + 31) / 32) * 32;
    Weights w;
    w.make(rng, E, N, K, bias_on);
    std::vector<int> ids((size_t)P);
    for (int p = 0; p < P; ++p) ids[(size_t)p] = (int)(rng.next() % (uint32_t)E);
    if (inject_invalid) {
        ids[0] = -1;
        if (P > 3) ids[3] = E + 2;
        if (P > 17) ids[17] = -9;
    }
    std::vector<int8_t> signs((size_t)K);
    for (auto& s : signs) s = (rng.next() & 1u) ? 1 : -1;
    std::vector<uint16_t> X((size_t)n_cols * K);
    for (auto& x : X) x = f2bf(0.5f * rng.sym());

    void* pIds = D.alloc(ids.size() * 4);
    void* pPairs = D.alloc((size_t)P * 4);
    void* pTiles = D.alloc(((size_t)((P + 31) / 32 + E + 2)) * 3 * 4);
    void* pNt = D.alloc(64);
    std::memcpy(pIds, ids.data(), ids.size() * 4);
    D.launch(g_k.route, 256, 1, 1, {PA(pIds), PA(pPairs), PA(pTiles), PA(pNt),
                                    IA(topk), IA(M), IA(E), IA(32)});
    const int nt = *(const int*)pNt;
    std::vector<int> pairs_gpu((size_t)P), tiles_gpu((size_t)nt * 3);
    std::memcpy(pairs_gpu.data(), pPairs, pairs_gpu.size() * 4);
    std::memcpy(tiles_gpu.data(), pTiles, tiles_gpu.size() * 4);
    std::string why;
    bool ok = verify_route(ids, M, topk, E, pairs_gpu.data(), tiles_gpu.data(), nt, why);

    // Quantize source activations (token columns or pair columns).
    void* pX = D.alloc(X.size() * 2);
    void* pSigns = D.alloc(signs.size());
    void* pXq = D.alloc((size_t)K * tpc);
    void* pXd = D.alloc((size_t)(K / 256) * tpc * 4);
    std::memcpy(pX, X.data(), X.size() * 2);
    std::memcpy(pSigns, signs.data(), signs.size());
    const uint32_t q_lx = (uint32_t)((K / 128) * 8);
    D.launch(g_k.quant, q_lx, (uint32_t)n_cols, 1,
             {PA(pX), PA(pSigns), PA(pXq), PA(pXd), IA(K), IA(tpc), IA(0)});
    std::vector<int8_t> rq;
    std::vector<float> rd;
    quant_ref(X.data(), signs.data(), n_cols, K, rq, rd);
    int q_exact = 0;
    ok = ok && cmp_quant((const int8_t*)pXq, (const float*)pXd, rq, rd, K, tpc, n_cols, name.c_str(), &q_exact);

    // Pack into route tile order.
    void* pOq = D.alloc((size_t)nt * K * 32);
    void* pOd = D.alloc((size_t)nt * (K / 256) * 32 * 4);
    void* pOo = D.alloc((size_t)nt * 32 * 8);
    D.launch(g_k.pack, 8, 32, (uint32_t)nt,
             {PA(pXq), PA(pXd), PA(pPairs), PA(pTiles), PA(pNt), PA(pOq), PA(pOd), PA(pOo),
              IA(tpc), IA(topk), IA(ne11), IA(n_cols), IA(N), IA(K)});
    std::string pwhy;
    ok = ok && cmp_pack((const int8_t*)pXq, (const float*)pXd, tpc, K, pairs_gpu.data(), tiles_gpu.data(), nt,
                        topk, ne11, n_cols, N, (const int8_t*)pOq, (const float*)pOd,
                        (const uint64_t*)pOo, pwhy);
    if (!pwhy.empty()) std::printf("  %s %s\n", name.c_str(), pwhy.c_str());

    // GEMM.
    void* pWq = D.alloc(w.q.size() * 4);
    void* pWu = D.alloc(w.u.size() * 2);
    void* pWd = D.alloc(w.d.size() * 4);
    void* pBias = w.has_bias ? D.alloc(w.bias.size() * 4) : nullptr;
    void* pDst = D.alloc((size_t)P * N * 2);
    std::memcpy(pWq, w.q.data(), w.q.size() * 4);
    std::memcpy(pWu, w.u.data(), w.u.size() * 2);
    std::memcpy(pWd, w.d.data(), w.d.size() * 4);
    if (w.has_bias) std::memcpy(pBias, w.bias.data(), w.bias.size() * 4);
    const uint32_t gemm_gy = (uint32_t)((N + 127) / 128);
    const std::vector<Arg> gargs = {PA(pWq), PA(pWu), PA(pWd), PA(pBias), PA(pOq), PA(pOd),
                                    PA(pTiles), PA(pNt), PA(pOo), PA(pDst), IA(K), IA(N), IA(E)};
    D.launch(g_k.gemm, 64, (uint32_t)nt, gemm_gy, gargs);
    std::vector<uint16_t> got((size_t)P * N), ref;
    std::memcpy(got.data(), pDst, got.size() * 2);
    gemm_direct_ref(w, (const int8_t*)pXq, (const float*)pXd, tpc, ids, topk, ne11, n_cols, N, P, ref);
    int o_exact = 0;
    ok = ok && cmp_out(got, ref, ids, E, N, P, name.c_str(), &o_exact);

    const double ms = D.launch_timed(g_k.gemm, 64, (uint32_t)nt, gemm_gy, gargs, 5);
    std::printf("  %-18s M=%4d P=%5d E=%2d N=%4d K=%4d cols=%s tiles=%4d q_exact=%d%% out_exact=%d%% gemm=%.3fms %s",
                name.c_str(), M, P, E, N, K, pair_columns ? "pair" : "token", nt, q_exact, o_exact, ms,
                ok ? "PASS" : "FAIL");
    if (!why.empty()) std::printf(" route: %s", why.c_str());
    std::printf("\n");
    if (!ok) ++g_fail;

    zeMemFree(D.ctx, pIds); zeMemFree(D.ctx, pPairs); zeMemFree(D.ctx, pTiles); zeMemFree(D.ctx, pNt);
    zeMemFree(D.ctx, pX); zeMemFree(D.ctx, pSigns); zeMemFree(D.ctx, pXq); zeMemFree(D.ctx, pXd);
    zeMemFree(D.ctx, pOq); zeMemFree(D.ctx, pOd); zeMemFree(D.ctx, pOo);
    zeMemFree(D.ctx, pWq); zeMemFree(D.ctx, pWu); zeMemFree(D.ctx, pWd);
    if (pBias) zeMemFree(D.ctx, pBias);
    zeMemFree(D.ctx, pDst);
}

void run_two_stage_case(Dev& D, int M, int topk, int E, int I, int Ndown, bool inject_invalid) {
    ++g_total;
    Rng rng;
    const int K = 256;
    const int P = M * topk;
    const int N2 = 2 * I;
    const int tpc_tok = ((M + 31) / 32) * 32;
    const int tpc_pair = ((P + 31) / 32) * 32;
    Weights wgu, wdn;
    wgu.make(rng, E, N2, K, true);
    wdn.make(rng, E, Ndown, I, false);
    std::vector<int> ids((size_t)P);
    for (int p = 0; p < P; ++p) ids[(size_t)p] = (int)(rng.next() % (uint32_t)E);
    if (inject_invalid) { ids[0] = -1; if (P > 5) ids[5] = E; }
    std::vector<int8_t> s_gu((size_t)K), s_dn((size_t)I);
    for (auto& s : s_gu) s = (rng.next() & 1u) ? 1 : -1;
    for (auto& s : s_dn) s = (rng.next() & 1u) ? 1 : -1;
    std::vector<uint16_t> X((size_t)M * K);
    for (auto& x : X) x = f2bf(0.5f * rng.sym());

    void* pIds = D.alloc(ids.size() * 4);
    void* pPairs = D.alloc((size_t)P * 4);
    void* pTiles = D.alloc(((size_t)((P + 31) / 32 + E + 2)) * 3 * 4);
    void* pNt = D.alloc(64);
    void* pX = D.alloc(X.size() * 2);
    void* pSgu = D.alloc(s_gu.size());
    void* pSdn = D.alloc(s_dn.size());
    void* pXq = D.alloc((size_t)K * tpc_tok);
    void* pXd = D.alloc((size_t)(K / 256) * tpc_tok * 4);
    std::memcpy(pIds, ids.data(), ids.size() * 4);
    std::memcpy(pX, X.data(), X.size() * 2);
    std::memcpy(pSgu, s_gu.data(), s_gu.size());
    std::memcpy(pSdn, s_dn.data(), s_dn.size());
    D.launch(g_k.route, 256, 1, 1, {PA(pIds), PA(pPairs), PA(pTiles), PA(pNt),
                                    IA(topk), IA(M), IA(E), IA(32)});
    const int nt = *(const int*)pNt;
    std::vector<int> pairs_gpu((size_t)P), tiles_gpu((size_t)nt * 3);
    std::memcpy(pairs_gpu.data(), pPairs, pairs_gpu.size() * 4);
    std::memcpy(tiles_gpu.data(), pTiles, tiles_gpu.size() * 4);
    std::string why;
    bool ok = verify_route(ids, M, topk, E, pairs_gpu.data(), tiles_gpu.data(), nt, why);
    D.launch(g_k.quant, (uint32_t)((K / 128) * 8), (uint32_t)M, 1,
             {PA(pX), PA(pSgu), PA(pXq), PA(pXd), IA(K), IA(tpc_tok), IA(0)});
    std::vector<int8_t> rq;
    std::vector<float> rd;
    quant_ref(X.data(), s_gu.data(), M, K, rq, rd);
    int q_exact = 0;
    ok = ok && cmp_quant((const int8_t*)pXq, (const float*)pXd, rq, rd, K, tpc_tok, M, "two_stage_gu", &q_exact);
    void* pOq = D.alloc((size_t)nt * K * 32);
    void* pOd = D.alloc((size_t)nt * (K / 256) * 32 * 4);
    void* pOo = D.alloc((size_t)nt * 32 * 8);
    D.launch(g_k.pack, 8, 32, (uint32_t)nt,
             {PA(pXq), PA(pXd), PA(pPairs), PA(pTiles), PA(pNt), PA(pOq), PA(pOd), PA(pOo),
              IA(tpc_tok), IA(topk), IA(1), IA(M), IA(N2), IA(K)});
    void* pWgu_q = D.alloc(wgu.q.size() * 4);
    void* pWgu_u = D.alloc(wgu.u.size() * 2);
    void* pWgu_d = D.alloc(wgu.d.size() * 4);
    void* pWgu_b = D.alloc(wgu.bias.size() * 4);
    void* pGU = D.alloc((size_t)P * N2 * 2);
    std::memcpy(pWgu_q, wgu.q.data(), wgu.q.size() * 4);
    std::memcpy(pWgu_u, wgu.u.data(), wgu.u.size() * 2);
    std::memcpy(pWgu_d, wgu.d.data(), wgu.d.size() * 4);
    std::memcpy(pWgu_b, wgu.bias.data(), wgu.bias.size() * 4);
    D.launch(g_k.gemm, 64, (uint32_t)nt, (uint32_t)((N2 + 127) / 128),
             {PA(pWgu_q), PA(pWgu_u), PA(pWgu_d), PA(pWgu_b), PA(pOq), PA(pOd),
              PA(pTiles), PA(pNt), PA(pOo), PA(pGU), IA(K), IA(N2), IA(E)});

    // silu_quant with a pair_map permutation (layer-major/cache-wave style).
    std::vector<int> map((size_t)P);
    for (int i = 0; i < P; ++i) map[(size_t)i] = (int)(((uint64_t)i * 7u) % (uint32_t)P);
    void* pMap = D.alloc(map.size() * 4);
    std::memcpy(pMap, map.data(), map.size() * 4);
    void* pXq2 = D.alloc((size_t)I * tpc_pair);
    void* pXd2 = D.alloc((size_t)(I / 256) * tpc_pair * 4);
    D.launch(g_k.silu, (uint32_t)((I / 128) * 8), (uint32_t)P, 1,
             {PA(pGU), PA(pSdn), PA(pXq2), PA(pXd2), PA(pMap), IA(I), IA(tpc_pair)});
    std::vector<int8_t> rq2;
    std::vector<float> rd2;
    silu_quant_ref((const uint16_t*)pGU, s_dn.data(), P, I, tpc_pair, rq2, rd2);
    int sq_exact = 0;
    ok = ok && cmp_quant((const int8_t*)pXq2, (const float*)pXd2, rq2, rd2, I, tpc_pair, P, "silu_quant", &sq_exact);
    void* pOq2 = D.alloc((size_t)nt * I * 32);
    void* pOd2 = D.alloc((size_t)nt * (I / 256) * 32 * 4);
    void* pOo2 = D.alloc((size_t)nt * 32 * 8);
    D.launch(g_k.pack, 8, 32, (uint32_t)nt,
             {PA(pXq2), PA(pXd2), PA(pPairs), PA(pTiles), PA(pNt), PA(pOq2), PA(pOd2), PA(pOo2),
              IA(tpc_pair), IA(topk), IA(topk), IA(P), IA(Ndown), IA(I)});
    void* pWdn_q = D.alloc(wdn.q.size() * 4);
    void* pWdn_u = D.alloc(wdn.u.size() * 2);
    void* pWdn_d = D.alloc(wdn.d.size() * 4);
    void* pOUT = D.alloc((size_t)P * Ndown * 2);
    std::memcpy(pWdn_q, wdn.q.data(), wdn.q.size() * 4);
    std::memcpy(pWdn_u, wdn.u.data(), wdn.u.size() * 2);
    std::memcpy(pWdn_d, wdn.d.data(), wdn.d.size() * 4);
    D.launch(g_k.gemm, 64, (uint32_t)nt, (uint32_t)((Ndown + 127) / 128),
             {PA(pWdn_q), PA(pWdn_u), PA(pWdn_d), PA((const void*)nullptr), PA(pOq2), PA(pOd2),
              PA(pTiles), PA(pNt), PA(pOo2), PA(pOUT), IA(I), IA(Ndown), IA(E)});
    std::vector<uint16_t> got((size_t)P * Ndown), ref;
    std::memcpy(got.data(), pOUT, got.size() * 2);
    gemm_direct_ref(wdn, (const int8_t*)pXq2, (const float*)pXd2, tpc_pair, ids,
                    topk, topk, P, Ndown, P, ref);
    int o_exact = 0;
    ok = ok && cmp_out(got, ref, ids, E, Ndown, P, "two_stage", &o_exact);
    std::printf("  %-18s M=%4d P=%5d E=%2d I=%3d Ndn=%3d tiles=%4d q_exact=%d%% silu_exact=%d%% out_exact=%d%% %s\n",
                "two_stage", M, P, E, I, Ndown, nt, q_exact, sq_exact, o_exact, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;

    zeMemFree(D.ctx, pIds); zeMemFree(D.ctx, pPairs); zeMemFree(D.ctx, pTiles); zeMemFree(D.ctx, pNt);
    zeMemFree(D.ctx, pX); zeMemFree(D.ctx, pSgu); zeMemFree(D.ctx, pSdn); zeMemFree(D.ctx, pXq); zeMemFree(D.ctx, pXd);
    zeMemFree(D.ctx, pOq); zeMemFree(D.ctx, pOd); zeMemFree(D.ctx, pOo);
    zeMemFree(D.ctx, pWgu_q); zeMemFree(D.ctx, pWgu_u); zeMemFree(D.ctx, pWgu_d); zeMemFree(D.ctx, pWgu_b);
    zeMemFree(D.ctx, pGU); zeMemFree(D.ctx, pMap); zeMemFree(D.ctx, pXq2); zeMemFree(D.ctx, pXd2);
    zeMemFree(D.ctx, pOq2); zeMemFree(D.ctx, pOd2); zeMemFree(D.ctx, pOo2);
    zeMemFree(D.ctx, pWdn_q); zeMemFree(D.ctx, pWdn_u); zeMemFree(D.ctx, pWdn_d); zeMemFree(D.ctx, pOUT);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <qwen4_dg2_sg8_dg2.bin>\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    D.module(argv[1]);
    {
        uint32_t nk = 0;
        check(zeModuleGetKernelNames(D.mod, &nk, nullptr), "kernel names");
        std::vector<const char*> names(nk);
        check(zeModuleGetKernelNames(D.mod, &nk, names.data()), "kernel names");
        const char* req[] = {"qwen4_moe_route_tiles_sg8", "qwen4_moe_rowset_quant_had128_sg8",
                             "qwen4_moe_rowset_silu_quant_had128_sg8", "qwen4_moe_rowset_pack_sg8",
                             "qwen4_moe_w3a8_rowset_sg8"};
        for (const char* r : req) {
            bool found = false;
            for (uint32_t i = 0; i < nk; ++i) if (!std::strcmp(names[i], r)) found = true;
            if (!found) { std::fprintf(stderr, "FAIL missing kernel %s\n", r); return 1; }
        }
    }
    g_k.route = D.kernel("qwen4_moe_route_tiles_sg8");
    g_k.quant = D.kernel("qwen4_moe_rowset_quant_had128_sg8");
    g_k.silu  = D.kernel("qwen4_moe_rowset_silu_quant_had128_sg8");
    g_k.pack  = D.kernel("qwen4_moe_rowset_pack_sg8");
    g_k.gemm  = D.kernel("qwen4_moe_w3a8_rowset_sg8");

    std::printf("\n==== DG2 SG8 XeBit3 row-set MoE oracle ====\n");
    // Token-column projections: gate_up shapes (N=1024 K=2048; N=512 K=256)
    run_case(D, "gate_M64",    64,   8, 8, 1024, 2048, true,  true,  false);
    run_case(D, "M128_small",  128,  8, 8,  128,  256, false, false, false);
    run_case(D, "tail_M65_N520", 65, 8, 5,  520,  256, false, true,  false);
    run_case(D, "tail_M129_N24", 129, 8, 7,  24,   512, true,  true,  false);
    // Pair-column projection: down shape (N=2048 K=512), M=512 top_k=2.
    run_case(D, "down_M512",   512,  2, 8, 2048,  512, true,  false, true);
    // M=2048 scaling / N tail.
    run_case(D, "tail_M2048",  2048, 8, 8,  16,   256, false, true,  false);

    run_two_stage_case(D, 64, 2, 4, 256, 64, true);
    run_quant_tok0_case(D);

    std::printf("\n==== SUMMARY ====\n%d/%d cases FAILED\n", g_fail, g_total);
    return g_fail ? 1 : 0;
}
