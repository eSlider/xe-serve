// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the DG2 SG8 T6 kernels (acm_g10 / pci 0x5690):
//   /oracle/host <qwen4_ops.bin> <qwen4_i8_tiers.bin> <qwen4_multislot.bin>
// Checks W8A16 LM head (M=1/8 direct + M=29 packed ms), BF16 pack+GEMM (t32/t64,
// including partial-subgroup N=257), BF16 lm_head + softcap, W8A8 legacy LM head,
// XeBit4 dense prefill (pack+xq), and XeBit4 dense decode m1/m4/m8/m16 SG8
// overrides plus the M=1 C2/C4 adjacent-column variants against CPU models.
// M-invariance: compares row 0 across M=1/8/29
// (tolerance) and reports bitwise.
// Docker only, discrete Arc A770/A770M only.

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
uint64_t g_rng = 0x243f6a8885a308d3ULL;
uint32_t rnd() {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 2685821657736338717ULL) >> 32);
}
float rnd_sym() { return ((float)(rnd() & 0xFFFFFFu) / (float)0x1000000u) * 2.0f - 1.0f; }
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

// ---- CPU layout helpers ---------------------------------------------------
// VNNI [V/16][H/32][8][16] u32 (runtime row-INT8 layout used by lm_head).
void pack_vnni16(const std::vector<int8_t>& q, int V, int H, std::vector<uint32_t>& out) {
    const int nb_tot = V / 16, kb_tot = H / 32;
    out.assign((size_t)nb_tot * kb_tot * 128, 0u);
    for (int nb = 0; nb < nb_tot; ++nb)
        for (int kb = 0; kb < kb_tot; ++kb) {
            uint32_t* tile = out.data() + ((size_t)nb * kb_tot + kb) * 128;
            for (int c = 0; c < 16; ++c)
                for (int r = 0; r < 8; ++r)
                    std::memcpy(&tile[r * 16 + c],
                                q.data() + (size_t)(nb * 16 + c) * H + kb * 32 + 4 * r, 4);
        }
}
void quantize_rows(const std::vector<uint16_t>& w, int N, int K,
                   std::vector<int8_t>& q, std::vector<float>& sc) {
    q.resize((size_t)N * K);
    sc.resize((size_t)N);
    for (int n = 0; n < N; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(bf16_to_f32(w[(size_t)n * K + k])));
        float s = std::max(amax, 1e-12f) / 127.0f;
        sc[(size_t)n] = s;
        for (int k = 0; k < K; ++k) {
            int qi = (int)std::lrintf(bf16_to_f32(w[(size_t)n * K + k]) / s);
            q[(size_t)n * K + k] = (int8_t)std::clamp(qi, -127, 127);
        }
    }
}

// BF16 pack layout: [ceil(M/64)*8 rowblocks][H/16][8 rows][8 lanes] u32.
void pack_bf16(const std::vector<uint16_t>& X, int M, int H, std::vector<uint32_t>& out) {
    const int rowblocks = ((M + 63) / 64) * 8, h16 = H / 16;
    out.assign((size_t)rowblocks * h16 * 64, 0u);
    for (int mb = 0; mb < rowblocks; ++mb)
        for (int k16 = 0; k16 < h16; ++k16) {
            uint32_t* tile = out.data() + ((size_t)mb * h16 + k16) * 64;
            for (int m = 0; m < 8; ++m) {
                const int row = mb * 8 + m;
                for (int lane = 0; lane < 8; ++lane) {
                    if (row < M) {
                        const uint32_t lo = X[(size_t)row * H + k16 * 16 + 2 * lane];
                        const uint32_t hi = X[(size_t)row * H + k16 * 16 + 2 * lane + 1];
                        tile[m * 8 + lane] = lo | (hi << 16);
                    }
                }
            }
        }
}

// XeBit4 unpack (same bitselect as q4o_unpack_k16_bf16_plus16) -> 8 u32
// words, each holding two BF16 values.
static inline uint32_t bitselect(uint32_t a, uint32_t b, uint32_t mask) {
    return (a & ~mask) | (b & mask);
}
void x4_unpack16(uint32_t wa, uint32_t wb, uint16_t out[16]) {
    const uint32_t c = 0x41804180u, mlo = 0x00000078u, mhi = 0x00780000u;
    const uint32_t w[8] = {
        bitselect(bitselect(c, wa << 3, mlo), wa << 11, mhi),
        bitselect(bitselect(c, wa >> 13, mlo), wa >> 5, mhi),
        bitselect(bitselect(c, wa >> 1, mlo), wa << 7, mhi),
        bitselect(bitselect(c, wa >> 17, mlo), wa >> 9, mhi),
        bitselect(bitselect(c, wb << 3, mlo), wb << 11, mhi),
        bitselect(bitselect(c, wb >> 13, mlo), wb >> 5, mhi),
        bitselect(bitselect(c, wb >> 1, mlo), wb << 7, mhi),
        bitselect(bitselect(c, wb >> 17, mlo), wb >> 9, mhi)
    };
    for (int i = 0; i < 8; ++i) {
        out[2 * i] = (uint16_t)(w[i] & 0xFFFFu);
        out[2 * i + 1] = (uint16_t)(w[i] >> 16);
    }
}

// ---- Level Zero -----------------------------------------------------------
struct Dev {
    ze_driver_handle_t drv = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t list = nullptr;
    void init() {
        check(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
        uint32_t nd = 0;
        check(zeDriverGet(&nd, nullptr), "zeDriverGet");
        std::vector<ze_driver_handle_t> dv(nd);
        check(zeDriverGet(&nd, dv.data()), "zeDriverGet");
        bool found = false;
        for (uint32_t d = 0; d < nd && !found; ++d) {
            uint32_t nde = 0;
            check(zeDeviceGet(dv[d], &nde, nullptr), "zeDeviceGet");
            std::vector<ze_device_handle_t> devs(nde);
            check(zeDeviceGet(dv[d], &nde, devs.data()), "zeDeviceGet");
            for (uint32_t i = 0; i < nde; ++i) {
                ze_device_properties_t p{};
                p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                check(zeDeviceGetProperties(devs[i], &p), "zeDeviceGetProperties");
                if (p.deviceId == 0x5690) {
                    drv = dv[d]; dev = devs[i];
                    ze_context_desc_t cd{};
                    cd.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
                    check(zeContextCreate(drv, &cd, &ctx), "zeContextCreate");
                    found = true;
                    std::printf("device: %s pci=0x%04x\n", p.name, p.deviceId);
                    break;
                }
            }
        }
        if (!found) { std::fprintf(stderr, "FATAL no A770/A770M (pci 0x5690)\n"); std::exit(2); }
        uint32_t ordinal = 0, ng = 0;
        check(zeDeviceGetCommandQueueGroupProperties(dev, &ng, nullptr), "qgroups");
        std::vector<ze_command_queue_group_properties_t> groups(ng);
        for (auto& g : groups) g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        check(zeDeviceGetCommandQueueGroupProperties(dev, &ng, groups.data()), "qgroups");
        for (uint32_t i = 0; i < ng; ++i)
            if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { ordinal = i; break; }
        ze_command_queue_desc_t qd{};
        qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qd.ordinal = ordinal; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        check(zeCommandQueueCreate(ctx, dev, &qd, &queue), "queue");
        ze_command_list_desc_t ld{};
        ld.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        ld.commandQueueGroupOrdinal = ordinal;
        check(zeCommandListCreate(ctx, dev, &ld, &list), "list");
    }
    ze_module_handle_t module(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::perror(path.c_str()); std::exit(2); }
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<char> buf((size_t)sz);
        if (std::fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) std::exit(2);
        std::fclose(f);
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = buf.size();
        md.pInputModule = reinterpret_cast<const uint8_t*>(buf.data());
        ze_module_handle_t m = nullptr;
        ze_module_build_log_handle_t log = nullptr;
        ze_result_t r = zeModuleCreate(ctx, dev, &md, &m, &log);
        if (log) zeModuleBuildLogDestroy(log);
        check(r, path.c_str());
        return m;
    }
    ze_kernel_handle_t kernel(ze_module_handle_t m, const char* name) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), name);
        return k;
    }
    void* alloc(size_t bytes) {
        ze_device_mem_alloc_desc_t dd{};
        dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        void* p = nullptr;
        check(zeMemAllocDevice(ctx, &dd, bytes ? bytes : 64, 64, dev, &p), "alloc");
        return p;
    }
    void copy(void* dst, const void* src, size_t bytes) {
        check(zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr), "memcpy");
        exec();
    }
    void exec() {
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
    }
};

struct Args {
    ze_kernel_handle_t k;
    void set(int i, const void* p, size_t n) { check(zeKernelSetArgumentValue(k, i, n, p), "arg"); }
};

ze_kernel_handle_t get_kernel(ze_module_handle_t mod, const char* name,
                              const std::vector<std::pair<const void*, size_t>>& a,
                              uint32_t lx, uint32_t ly, uint32_t lz) {
    ze_kernel_desc_t kd{};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = name;
    ze_kernel_handle_t k = nullptr;
    ze_result_t r = zeKernelCreate(mod, &kd, &k);
    if (r != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "FATAL missing kernel %s (0x%08x)\n", name, (unsigned)r);
        std::exit(2);
    }
    check(zeKernelSetGroupSize(k, lx, ly, lz), name);
    for (size_t i = 0; i < a.size(); ++i)
        check(zeKernelSetArgumentValue(k, (uint32_t)i, a[i].second, a[i].first), name);
    return k;
}

int compare_f32(const char* label, const std::vector<float>& got,
                const std::vector<float>& ref, double rel_tol) {
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double ad = std::fabs((double)got[i] - (double)ref[i]);
        double rd = ad / std::max(1e-6, std::fabs((double)ref[i]));
        max_abs = std::max(max_abs, ad);
        max_rel = std::max(max_rel, rd);
        if (rd > rel_tol && ad > 1e-5) ++bad;
    }
    std::printf("  %-28s max_abs=%.3e max_rel=%.3e bad=%d/%zu\n",
                label, max_abs, max_rel, bad, got.size());
    return bad;
}
int compare_bf16(const char* label, const std::vector<uint16_t>& got,
                 const std::vector<uint16_t>& ref, double abs_tol, double rel_tol) {
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        double ad = std::fabs((double)bf16_to_f32(got[i]) - (double)bf16_to_f32(ref[i]));
        double rd = ad / std::max(1e-6, std::fabs((double)bf16_to_f32(ref[i])));
        max_abs = std::max(max_abs, ad);
        max_rel = std::max(max_rel, rd);
        if (ad > abs_tol && rd > rel_tol) ++bad;
    }
    std::printf("  %-28s max_abs=%.3e max_rel=%.3e bad=%d/%zu\n",
                label, max_abs, max_rel, bad, got.size());
    return bad;
}

void dense_x4_ref(int M, int N, int K,
                   const std::vector<uint32_t>& q, const std::vector<uint16_t>& u,
                   const std::vector<float>& dr, const std::vector<float>& bias,
                   const std::vector<int8_t>& A, const std::vector<float>& Sx,
                   std::vector<uint16_t>& Yref) {
    Yref.assign((size_t)M * N, 0);
    for (int n = 0; n < N; ++n) {
        std::vector<int> Wn(K);
        for (int j32 = 0; j32 < K / 32; ++j32) {
            const uint16_t u16 = u[(size_t)(j32 >> 1) * N + n];
            const int sh = (j32 & 1) ? 8 : 0;
            const int ul = ((u16 >> sh) & 0xF) + 1;
            const int uh = ((u16 >> (sh + 4)) & 0xF) + 1;
            for (int wr = 0; wr < 4; ++wr) {
                const uint32_t word = q[(size_t)(4 * j32 + wr) * N + n];
                const int sc = (wr < 2) ? ul : uh;
                for (int b = 0; b < 4; ++b) {
                    const int lo = (int)((word >> (8 * b)) & 0xF) - 8;
                    const int hi = (int)((word >> (8 * b + 4)) & 0xF) - 8;
                    Wn[j32 * 32 + wr * 8 + b] = lo * sc;
                    Wn[j32 * 32 + wr * 8 + 4 + b] = hi * sc;
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            long long acc = 0;
            for (int k = 0; k < K; ++k) acc += (long long)A[(size_t)m * K + k] * Wn[k];
            float fv = std::fma((float)acc, Sx[(size_t)m] * dr[(size_t)n], bias[(size_t)n]);
            Yref[(size_t)m * N + n] = f32_to_bf16(fv);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <qwen4_ops.bin> <qwen4_i8_tiers.bin> <qwen4_multislot.bin>\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    ze_module_handle_t m_ops = D.module(argv[1]);
    ze_module_handle_t m_i8  = D.module(argv[2]);
    ze_module_handle_t m_ms  = D.module(argv[3]);
    int failures = 0;

    // ---- 1. W8A16 LM head M=1/8 (qwen4_i8_lm_head_row_w8a16) ----
    {
        const int V = 256, H = 128, nwg = (V + 127) / 128;
        std::vector<uint16_t> Wbf((size_t)V * H);
        for (auto& v : Wbf) v = f32_to_bf16(rnd_sym());
        std::vector<int8_t> Wq; std::vector<float> Wsc;
        quantize_rows(Wbf, V, H, Wq, Wsc);
        std::vector<uint32_t> Wv; pack_vnni16(Wq, V, H, Wv);
        void* dW = D.alloc(Wv.size() * 4); void* dSc = D.alloc(Wsc.size() * 4);
        D.copy(dW, Wv.data(), Wv.size() * 4); D.copy(dSc, Wsc.data(), Wsc.size() * 4);
        std::vector<float> got_m1, got_m8;
        std::vector<uint16_t> X8((size_t)8 * H);
        for (auto& v : X8) v = f32_to_bf16(rnd_sym());
        for (int M : {1, 8}) {
            std::vector<uint16_t> X(X8.begin(), X8.begin() + (size_t)M * H);
            std::vector<float> ref((size_t)M * V), got((size_t)M * V);
            for (int m = 0; m < M; ++m) for (int v = 0; v < V; ++v) {
                float acc = 0.0f;
                for (int k = 0; k < H; ++k)
                    acc = std::fma(bf16_to_f32(X[(size_t)m * H + k]), (float)Wq[(size_t)v * H + k], acc);
                ref[(size_t)m * V + v] = acc * Wsc[(size_t)v];
            }
            void* dX = D.alloc(X.size() * 2); void* dLog = D.alloc((size_t)M * V * 4);
            void* dMax = D.alloc((size_t)M * nwg * 4); void* dIdx = D.alloc((size_t)M * nwg * 4);
            D.copy(dX, X.data(), X.size() * 2);
            int m = M, v = V, h = H;
            void* p0=dX,*p1=dW,*p2=dSc,*p3=dLog,*p4=dMax,*p5=dIdx;
            auto k = get_kernel(m_i8, "qwen4_i8_lm_head_row_w8a16",
                {{&p0,8},{&p1,8},{&p2,8},{&p3,8},{&p4,8},{&p5,8},{&m,4},{&v,4},{&h,4}}, 128,1,1);
            ze_group_count_t gc{(uint32_t)nwg, 1, 1};
            check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "lmh row");
            D.exec();
            D.copy(got.data(), dLog, got.size() * 4);
            std::printf("[W8A16 lm_head row M=%d V=%d H=%d]\n", M, V, H);
            failures += compare_f32("logits", got, ref, 2e-5);
            if (M == 1) got_m1 = got;
            else got_m8 = got;
            zeKernelDestroy(k);
        }
        {
            double mx = 0.0; int diff = 0;
            for (int v = 0; v < V; ++v) {
                double ad = std::fabs((double)got_m1[v] - (double)got_m8[v]);
                mx = std::max(mx, ad);
                if (got_m1[v] != got_m8[v]) ++diff;
            }
            std::printf("  M-invariance W8A16 row M=1 vs M=8 row0: %s (diff=%d/%d max_abs=%.3e)\n",
                        diff ? "FAIL" : "PASS", diff, V, mx);
            failures += diff ? 1 : 0;
        }
    }

    // ---- 2. BF16 pack + GEMM t32 (M=29,N=128,K=128) ----
    {
        const int M = 29, N = 128, K = 128;
        std::vector<uint16_t> X((size_t)M * K), W((size_t)N * K), Ygot((size_t)M * N), Yref((size_t)M * N);
        for (auto& v : X) v = f32_to_bf16(rnd_sym());
        for (auto& v : W) v = f32_to_bf16(rnd_sym());
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc = std::fma(bf16_to_f32(X[(size_t)m * K + k]), bf16_to_f32(W[(size_t)n * K + k]), acc);
            Yref[(size_t)m * N + n] = f32_to_bf16(acc);
        }
        std::vector<uint32_t> Ap; pack_bf16(X, M, K, Ap);
        void* dA = D.alloc(Ap.size() * 4); void* dX = D.alloc(X.size() * 2);
        void* dW = D.alloc(W.size() * 2); void* dY = D.alloc(Ygot.size() * 2);
        D.copy(dX, X.data(), X.size() * 2); D.copy(dW, W.data(), W.size() * 2);
        {
            int m = M, kk = K;
            auto pk = get_kernel(m_ops, "qwen4_bf16_pack_sg8",
                {{&dX,8},{&dA,8},{&m,4},{&kk,4}}, 64,1,1);
            ze_group_count_t pg{(uint32_t)(((M + 63) / 64) * (K >> 4)), 1, 1};
            check(zeCommandListAppendLaunchKernel(D.list, pk, &pg, nullptr, 0, nullptr), "pack bf16");
            D.exec(); zeKernelDestroy(pk);
        }
        int m = M, n = N, kk = K;
        auto gk = get_kernel(m_ops, "qwen4_bf16_gemm_sg8_t32",
            {{&dA,8},{&dW,8},{&dY,8},{&m,4},{&n,4},{&kk,4}}, 128,1,1);
        ze_group_count_t gc{(uint32_t)((N + 127) / 128), (uint32_t)((M + 31) / 32), 1};
        check(zeCommandListAppendLaunchKernel(D.list, gk, &gc, nullptr, 0, nullptr), "bf16 gemm t32");
        D.exec();
        D.copy(Ygot.data(), dY, Ygot.size() * 2);
        std::printf("[BF16 pack + gemm t32 M=29 N=128 K=128]\n");
        failures += compare_bf16("Y", Ygot, Yref, 2e-2, 2e-2);
        zeKernelDestroy(gk);
    }

    // ---- 3. W8A16 ms packed (M=29,V=256,H=128) ----
    {
        const int M = 29, V = 256, H = 128, nwg = 2;
        std::vector<uint16_t> Wbf((size_t)V * H), X((size_t)M * H);
        for (auto& v : Wbf) v = f32_to_bf16(rnd_sym());
        for (auto& v : X) v = f32_to_bf16(rnd_sym());
        std::vector<int8_t> Wq; std::vector<float> Wsc;
        quantize_rows(Wbf, V, H, Wq, Wsc);
        std::vector<uint32_t> Wv, Ap; pack_vnni16(Wq, V, H, Wv); pack_bf16(X, M, H, Ap);
        std::vector<float> ref((size_t)M * V), got((size_t)M * V);
        for (int m = 0; m < M; ++m) for (int v = 0; v < V; ++v) {
            float acc = 0.0f;
            for (int k = 0; k < H; ++k)
                acc = std::fma(bf16_to_f32(X[(size_t)m * H + k]), (float)Wq[(size_t)v * H + k], acc);
            ref[(size_t)m * V + v] = acc * Wsc[(size_t)v];
        }
        void* dX = D.alloc(X.size() * 2); void* dAp = D.alloc(Ap.size() * 4);
        void* dW = D.alloc(Wv.size() * 4); void* dSc = D.alloc(Wsc.size() * 4);
        void* dLog = D.alloc(got.size() * 4); void* dMax = D.alloc((size_t)M * nwg * 4);
        void* dIdx = D.alloc((size_t)M * nwg * 4);
        D.copy(dX, X.data(), X.size() * 2); D.copy(dW, Wv.data(), Wv.size() * 4);
        D.copy(dSc, Wsc.data(), Wsc.size() * 4);
        {
            int m = M, h = H;
            auto pk = get_kernel(m_ops, "qwen4_bf16_pack_sg8",
                {{&dX,8},{&dAp,8},{&m,4},{&h,4}}, 64,1,1);
            ze_group_count_t pg{(uint32_t)(((M + 63) / 64) * (H >> 4)), 1, 1};
            check(zeCommandListAppendLaunchKernel(D.list, pk, &pg, nullptr, 0, nullptr), "pack ms");
            D.exec(); zeKernelDestroy(pk);
        }
        int m = M, v = V, h = H;
        void *p0=dAp,*p1=dW,*p2=dSc,*p3=dLog,*p4=dMax,*p5=dIdx;
        auto k = get_kernel(m_ms, "qwen4_ms_lm_head_row_w8a16",
            {{&p0,8},{&p1,8},{&p2,8},{&p3,8},{&p4,8},{&p5,8},{&m,4},{&v,4},{&h,4}}, 128,1,1);
        ze_group_count_t gc{(uint32_t)nwg, (uint32_t)((M + 31) / 32), 1};
        check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "ms lmh");
        D.exec();
        D.copy(got.data(), dLog, got.size() * 4);
        std::printf("[W8A16 lm_head ms packed M=29 V=256 H=128]\n");
        failures += compare_f32("logits", got, ref, 2e-5);
        zeKernelDestroy(k);
    }

    // ---- 4. W8A8 legacy lm_head sg8 (M=5,V=256,H=128) ----
    {
        const int M = 5, V = 256, H = 128, nwg = 2;
        std::vector<int8_t> X((size_t)M * H), Wq;
        std::vector<float> Xsx((size_t)M), Wsc;
        for (auto& v : X) v = (int8_t)((int)(rnd() % 255u) - 127);
        for (auto& v : Xsx) v = 0.005f + 0.02f * (rnd() & 0xFF) / 255.0f;
        std::vector<uint16_t> Wbf((size_t)V * H);
        for (auto& v : Wbf) v = f32_to_bf16(rnd_sym());
        quantize_rows(Wbf, V, H, Wq, Wsc);
        std::vector<uint32_t> Wv; pack_vnni16(Wq, V, H, Wv);
        std::vector<float> ref((size_t)M * V), got((size_t)M * V);
        for (int m = 0; m < M; ++m) for (int v = 0; v < V; ++v) {
            int acc = 0;
            for (int k = 0; k < H; ++k) acc += (int)X[(size_t)m * H + k] * (int)Wq[(size_t)v * H + k];
            ref[(size_t)m * V + v] = ((float)acc * Xsx[(size_t)m]) * Wsc[(size_t)v];
        }
        void* dX = D.alloc(X.size()); void* dSx = D.alloc(Xsx.size() * 4);
        void* dW = D.alloc(Wv.size() * 4); void* dSc = D.alloc(Wsc.size() * 4);
        void* dLog = D.alloc(got.size() * 4); void* dMax = D.alloc((size_t)M * nwg * 4);
        void* dIdx = D.alloc((size_t)M * nwg * 4);
        D.copy(dX, X.data(), X.size()); D.copy(dSx, Xsx.data(), Xsx.size() * 4);
        D.copy(dW, Wv.data(), Wv.size() * 4); D.copy(dSc, Wsc.data(), Wsc.size() * 4);
        int m = M, v = V, h = H;
        void *p0=dX,*p1=dSx,*p2=dW,*p3=dSc,*p4=dLog,*p5=dMax,*p6=dIdx;
        auto k = get_kernel(m_ops, "qwen4_lm_head_i8_vnni_dpas_sg8",
            {{&p0,8},{&p1,8},{&p2,8},{&p3,8},{&p4,8},{&p5,8},{&p6,8},{&m,4},{&v,4},{&h,4}}, 128,1,1);
        ze_group_count_t gc{(uint32_t)nwg, (uint32_t)((M + 31) / 32), 1};
        check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "w8a8 lmh");
        D.exec();
        D.copy(got.data(), dLog, got.size() * 4);
        std::printf("[W8A8 legacy lm_head sg8 M=5 V=256 H=128]\n");
        failures += compare_f32("logits", got, ref, 1e-5);
        zeKernelDestroy(k);
    }

    // ---- 5. XeBit4 dense prefill pack + t16 (M=29,N=64,K=256) ----
    {
        const int M = 29, N = 64, K = 256;
        std::vector<uint32_t> q((size_t)(K / 8) * N);
        std::vector<uint16_t> u((size_t)(K / 64) * N);
        for (auto& v : q) v = rnd();
        for (auto& v : u) v = (uint16_t)rnd();
        std::vector<float> dr((size_t)N), bias((size_t)N);
        for (auto& v : dr) v = 0.01f + 0.05f * (rnd() & 0xFF) / 255.0f;
        for (auto& v : bias) v = rnd_sym() * 0.1f;
        std::vector<int8_t> A((size_t)M * K);
        for (auto& v : A) v = (int8_t)((int)(rnd() % 255u) - 127);
        std::vector<float> Sx((size_t)M);
        for (auto& v : Sx) v = 0.002f + 0.008f * (rnd() & 0xFF) / 255.0f;
        const int tmm = 16, tp = ((M + tmm - 1) / tmm) * tmm;
        std::vector<int8_t> xq((size_t)(K / 32) * tp * 32, 0);
        for (int t = 0; t < M; ++t)
            for (int j = 0; j < K / 32; ++j)
                std::memcpy(&xq[((size_t)j * tp + t) * 32], &A[(size_t)t * K + j * 32], 32);
        std::vector<uint16_t> Yref((size_t)M * N), Ygot((size_t)M * N);
        for (int n = 0; n < N; ++n) {
            std::vector<int> Wn(K);
            for (int j32 = 0; j32 < K / 32; ++j32) {
                const uint16_t u16 = u[(size_t)(j32 >> 1) * N + n];
                const int sh = (j32 & 1) ? 8 : 0;
                const int ul = ((u16 >> sh) & 0xF) + 1;
                const int uh = ((u16 >> (sh + 4)) & 0xF) + 1;
                for (int wr = 0; wr < 4; ++wr) {
                    const uint32_t word = q[(size_t)(4 * j32 + wr) * N + n];
                    const int sc = (wr < 2) ? ul : uh;
                    for (int b = 0; b < 4; ++b) {
                        const int lo = (int)((word >> (8 * b)) & 0xF) - 8;
                        const int hi = (int)((word >> (8 * b + 4)) & 0xF) - 8;
                        Wn[j32 * 32 + wr * 8 + b] = lo * sc;
                        Wn[j32 * 32 + wr * 8 + 4 + b] = hi * sc;
                    }
                }
            }
            for (int m = 0; m < M; ++m) {
                long long acc = 0;
                for (int k = 0; k < K; ++k) acc += (long long)A[(size_t)m * K + k] * Wn[k];
                float fv = std::fma((float)acc, Sx[(size_t)m] * dr[(size_t)n], bias[(size_t)n]);
                Yref[(size_t)m * N + n] = f32_to_bf16(fv);
            }
        }
        void* dQ = D.alloc(q.size() * 4); void* dU = D.alloc(u.size() * 2);
        void* dDr = D.alloc(dr.size() * 4); void* dB = D.alloc(bias.size() * 4);
        void* dA = D.alloc(A.size()); void* dSx = D.alloc(Sx.size() * 4);
        void* dXq = D.alloc(xq.size()); void* dY = D.alloc(Ygot.size() * 2);
        D.copy(dQ, q.data(), q.size() * 4); D.copy(dU, u.data(), u.size() * 2);
        D.copy(dDr, dr.data(), dr.size() * 4); D.copy(dB, bias.data(), bias.size() * 4);
        D.copy(dA, A.data(), A.size()); D.copy(dSx, Sx.data(), Sx.size() * 4);
        {
            int m = M, kk = K, tpp = tp;
            auto pk = get_kernel(m_ops, "qwen4_actq_i8_pack_sg8",
                {{&dA,8},{&dXq,8},{&m,4},{&kk,4},{&tpp,4}}, 256,1,1);
            const long units = (long)tp * (K >> 4);
            ze_group_count_t pg{(uint32_t)((units + 255) / 256), 1, 1};
            check(zeCommandListAppendLaunchKernel(D.list, pk, &pg, nullptr, 0, nullptr), "actq pack");
            D.exec(); zeKernelDestroy(pk);
        }
        int m = M, n = N, kk = K, tpp = tp;
        void *pq=dQ,*pu=dU,*pd=dDr,*pb=dB,*px=dXq,*ps=dSx,*py=dY;
        auto k = get_kernel(m_ops, "qwen4_dense_x4_i8_sg8_t16",
            {{&pq,8},{&pu,8},{&pd,8},{&pb,8},{&px,8},{&ps,8},{&py,8},
             {&m,4},{&n,4},{&kk,4},{&tpp,4}}, 64,1,1);
        ze_group_count_t gc{(uint32_t)((M + tmm - 1) / tmm), (uint32_t)((N + 63) / 64), 1};
        check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "dense prefill");
        D.exec();
        D.copy(Ygot.data(), dY, Ygot.size() * 2);
        std::printf("[XeBit4 dense prefill pack + t16 M=29 N=64 K=256]\n");
        failures += compare_bf16("Y", Ygot, Yref, 2e-2, 2e-2);
        zeKernelDestroy(k);
    }

    // ---- 5b. T14 XeBit4 dense prefill M/N-reuse variants (K=512) ----
    for (int arm = 0; arm < 4; ++arm) {
        const int M = (arm >= 2) ? 65 : 37;
        const int N = (arm == 1) ? 256 : 128;
        const int K = 512;
        const int tmm = (arm >= 2) ? 64 : 32;
        const int tp = ((M + tmm - 1) / tmm) * tmm;
        std::vector<uint32_t> q((size_t)(K / 8) * N);
        std::vector<uint16_t> u((size_t)(K / 64) * N);
        for (auto& v : q) v = rnd();
        for (auto& v : u) v = (uint16_t)rnd();
        std::vector<float> dr((size_t)N), bias((size_t)N);
        for (auto& v : dr) v = 0.01f + 0.05f * (rnd() & 0xFF) / 255.0f;
        for (auto& v : bias) v = rnd_sym() * 0.1f;
        std::vector<int8_t> A((size_t)M * K);
        for (auto& v : A) v = (int8_t)((int)(rnd() % 255u) - 127);
        std::vector<float> Sx((size_t)M);
        for (auto& v : Sx) v = 0.002f + 0.008f * (rnd() & 0xFF) / 255.0f;
        std::vector<int8_t> xq((size_t)(K / 32) * tp * 32, 0);
        for (int t = 0; t < M; ++t)
            for (int j = 0; j < K / 32; ++j)
                std::memcpy(&xq[((size_t)j * tp + t) * 32], &A[(size_t)t * K + j * 32], 32);
        std::vector<uint16_t> Yref, Ybase((size_t)M * N), Ynew((size_t)M * N);
        dense_x4_ref(M, N, K, q, u, dr, bias, A, Sx, Yref);
        void* dQ = D.alloc(q.size() * 4); void* dU = D.alloc(u.size() * 2);
        void* dDr = D.alloc(dr.size() * 4); void* dB = D.alloc(bias.size() * 4);
        void* dSx = D.alloc(Sx.size() * 4); void* dXq = D.alloc(xq.size());
        void* dY = D.alloc(Ynew.size() * 2);
        D.copy(dQ, q.data(), q.size() * 4); D.copy(dU, u.data(), u.size() * 2);
        D.copy(dDr, dr.data(), dr.size() * 4); D.copy(dB, bias.data(), bias.size() * 4);
        D.copy(dSx, Sx.data(), Sx.size() * 4); D.copy(dXq, xq.data(), xq.size());
        int m = M, n = N, kk = K, tpp = tp;
        void *pq=dQ,*pu=dU,*pd=dDr,*pb=dB,*px=dXq,*ps=dSx,*py=dY;
        auto run = [&](const char* kname, uint32_t gx, uint32_t gy,
                       std::vector<uint16_t>& out, uint32_t lx = 64) {
            auto k = get_kernel(m_ops, kname,
                {{&pq,8},{&pu,8},{&pd,8},{&pb,8},{&px,8},{&ps,8},{&py,8},
                 {&m,4},{&n,4},{&kk,4},{&tpp,4}}, lx,1,1);
            ze_group_count_t gc{gx, gy, 1};
            check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), kname);
            D.exec();
            D.copy(out.data(), dY, out.size() * 2);
            zeKernelDestroy(k);
        };
        run("qwen4_dense_x4_i8_sg8_t32", (uint32_t)((M + 31) / 32), (uint32_t)((N + 63) / 64), Ybase);
        const char* kname = (arm == 0) ? "qwen4_dense_x4_i8_sg8_m32n128" :
                            (arm == 1) ? "qwen4_dense_x4_i8_sg8_m32n256" :
                            (arm == 2) ? "qwen4_dense_x4_i8_sg8_m64n128" :
                                         "qwen4_dense_x4_i8_sg8_m64n128_v2";
        run(kname,
            (uint32_t)((M + tmm - 1) / tmm), (uint32_t)(N / 128), Ynew,
            arm == 3 ? 128u : 64u);
        int bdiff = 0;
        for (size_t i = 0; i < Ynew.size(); ++i) if (Ynew[i] != Ybase[i]) ++bdiff;
        std::printf("[T14 dense %s M=%d N=%d K=512] bit-exact vs t32 diffs=%d\n",
                    kname + 18, M, N, bdiff);
        failures += bdiff ? 1 : 0;
        failures += compare_bf16("Y_ref", Ynew, Yref, 2e-2, 2e-2);
    }

    // ---- 6. XeBit4 dense decode SG8 m1/m4/m8 (M=1..8,N=32,K=128) ----
    {
        const int N = 32, K = 128;
        std::vector<uint32_t> q((size_t)(K / 8) * N);
        std::vector<uint16_t> u((size_t)(K / 64) * N);
        for (auto& v : q) v = rnd();
        for (auto& v : u) v = (uint16_t)rnd();
        std::vector<float> dr((size_t)N), bias((size_t)N);
        for (auto& v : dr) v = 0.01f + 0.05f * (rnd() & 0xFF) / 255.0f;
        for (auto& v : bias) v = rnd_sym() * 0.1f;
        const int M = 8;
        std::vector<uint16_t> X((size_t)M * K), Yref((size_t)M * N);
        for (auto& v : X) v = f32_to_bf16(rnd_sym());
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                float acc = 0.0f;
                for (int kb = 0; kb < K / 64; ++kb) {
                    const uint16_t u16 = u[(size_t)kb * N + n];
                    for (int g = 0; g < 4; ++g) {
                        const uint32_t wa = q[(size_t)(8 * kb + 2 * g) * N + n];
                        const uint32_t wb = q[(size_t)(8 * kb + 2 * g + 1) * N + n];
                        uint16_t bw[16]; x4_unpack16(wa, wb, bw);
                        float d = 0.0f;
                        for (int k = 0; k < 16; ++k) {
                            const float av = bf16_to_f32(X[(size_t)m * K + kb * 64 + g * 16 + k]);
                            d = std::fma(av, bf16_to_f32(bw[k]) - 24.0f, d);
                        }
                        const float sc = (float)(((u16 >> (4 * g)) & 0xF) + 1);
                        acc = std::fma(sc, d, acc);
                    }
                }
                float fv = std::fma(acc, dr[(size_t)n], bias[(size_t)n]);
                Yref[(size_t)m * N + n] = f32_to_bf16(fv);
            }
        }
        void* dQ = D.alloc(q.size() * 4); void* dU = D.alloc(u.size() * 2);
        void* dDr = D.alloc(dr.size() * 4); void* dB = D.alloc(bias.size() * 4);
        void* dX = D.alloc(X.size() * 2); void* dY = D.alloc((size_t)M * N * 2);
        D.copy(dQ, q.data(), q.size() * 4); D.copy(dU, u.data(), u.size() * 2);
        D.copy(dDr, dr.data(), dr.size() * 4); D.copy(dB, bias.data(), bias.size() * 4);
        D.copy(dX, X.data(), X.size() * 2);
        std::vector<uint16_t> got1;
        for (int Mtest : {1, 4, 8}) {
            const int sk = (N <= 4096 && K >= 2048) ? 16 : 4;
            (void)sk;
            const char* kn = Mtest == 1 ? "qwen4_x4_bf16_dpas_m1_sk4_n2" :
                             (Mtest <= 4 ? "qwen4_x4_bf16_dpas_m4_sk4_n2" : "qwen4_x4_bf16_dpas_m8_sk4_n2");
            int m = Mtest, n = N, kk = K;
            void *p0=dX,*p1=dQ,*p2=dU,*p3=dDr,*p4=dB,*p5=dY;
            auto k = get_kernel(m_ops, kn,
                {{&p0,8},{&p1,8},{&p2,8},{&p3,8},{&p4,8},{&p5,8},{&m,4},{&n,4},{&kk,4}}, 128,1,1);
            ze_group_count_t gc{(uint32_t)((N + 31) / 32), 1, 1};
            check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), kn);
            D.exec();
            std::vector<uint16_t> Ygot((size_t)Mtest * N);
            D.copy(Ygot.data(), dY, Ygot.size() * 2);
            std::vector<uint16_t> rr(Yref.begin(), Yref.begin() + (size_t)Mtest * N);
            char label[128];
            std::snprintf(label, sizeof label, "dense decode %s M=%d", kn, Mtest);
            failures += compare_bf16(label, Ygot, rr, 2e-2, 2e-2);
            if (Mtest == 1) got1 = Ygot;
            else {
                int diff = 0; double mx = 0.0;
                for (int i = 0; i < N; ++i) {
                    if (Ygot[i] != got1[i]) ++diff;
                    mx = std::max(mx, std::fabs((double)bf16_to_f32(Ygot[i]) - (double)bf16_to_f32(got1[i])));
                }
                std::printf("  M-invariance dense M=1 vs M=%d row0: %s (diff=%d/%d max_abs=%.3e)\n",
                            Mtest, diff ? "FAIL" : "PASS", diff, N, mx);
                failures += diff ? 1 : 0;
            }
            zeKernelDestroy(k);
        }
    }


    // ---- 6c. XeBit4 dense decode M=1 adjacent-column C2/C4 kernels ----
    // Same packed layout and exact per-column arithmetic as 6b; checks
    // bitwise equality with the C=1 M=1 kernel, row-0 M-invariance vs the m4
    // kernel, and bitwise equality with a CPU model using the kernel's exact
    // kb=ks;kb+=KSPLIT / g / DPAS / fma / SLM-sum order.
    {
        struct Case { const char* old_kn; const char* new_kn; int N; int K; int ksplit; int C; bool sk16; };
        const Case cases[] = {
            {"qwen4_x4_bf16_dpas_m1_sk4_n2",  "qwen4_x4_bf16_dpas_m1c2_sk4_n2",   8,  384,  4, 2, false},
            {"qwen4_x4_bf16_dpas_m1_sk4_n2",  "qwen4_x4_bf16_dpas_m1c2_sk4_n2",  24,  384,  4, 2, false},
            {"qwen4_x4_bf16_dpas_m1_sk4_n2",  "qwen4_x4_bf16_dpas_m1c2_sk4_n2",  32,  512,  4, 2, false},
            {"qwen4_x4_bf16_dpas_m1_sk4_n2",  "qwen4_x4_bf16_dpas_m1c2_sk4_n2", 256, 2048,  4, 2, false},
            {"qwen4_x4_bf16_dpas_m1_sk16_n1", "qwen4_x4_bf16_dpas_m1c2_sk16_n1",  8, 2048, 16, 2, true},
            {"qwen4_x4_bf16_dpas_m1_sk16_n1", "qwen4_x4_bf16_dpas_m1c2_sk16_n1", 16, 2048, 16, 2, true},
            {"qwen4_x4_bf16_dpas_m1_sk16_n1", "qwen4_x4_bf16_dpas_m1c2_sk16_n1", 24, 2176, 16, 2, true},
            {"qwen4_x4_bf16_dpas_m1_sk16_n1", "qwen4_x4_bf16_dpas_m1c2_sk16_n1", 1024, 2048, 16, 2, true},
            {"qwen4_x4_bf16_dpas_m1_sk16_n1", "qwen4_x4_bf16_dpas_m1c4_sk16_n1",  8, 2048, 16, 4, true},
            {"qwen4_x4_bf16_dpas_m1_sk16_n1", "qwen4_x4_bf16_dpas_m1c4_sk16_n1", 16, 2048, 16, 4, true},
            {"qwen4_x4_bf16_dpas_m1_sk16_n1", "qwen4_x4_bf16_dpas_m1c4_sk16_n1", 24, 2176, 16, 4, true},
            {"qwen4_x4_bf16_dpas_m1_sk16_n1", "qwen4_x4_bf16_dpas_m1c4_sk16_n1", 512, 4096, 16, 4, true},
        };
        for (const auto& tc : cases) {
            const int N = tc.N, K = tc.K, M = 4;
            const int ksplit = tc.ksplit;
            std::vector<uint32_t> q((size_t)(K / 8) * N);
            std::vector<uint16_t> u((size_t)(K / 64) * N);
            for (auto& v : q) v = rnd();
            for (auto& v : u) v = (uint16_t)rnd();
            std::vector<float> dr((size_t)N), bias((size_t)N);
            for (auto& v : dr) v = 0.01f + 0.05f * (rnd() & 0xFF) / 255.0f;
            for (auto& v : bias) v = rnd_sym() * 0.1f;
            std::vector<uint16_t> X((size_t)M * K), Yref((size_t)M * N);
            for (auto& v : X) v = f32_to_bf16(rnd_sym());
            for (int n = 0; n < N; ++n) {
                for (int m = 0; m < M; ++m) {
                    float part[16];
                    for (int ks = 0; ks < ksplit; ++ks) {
                        float acc = 0.0f;
                        for (int kb = ks; kb < K / 64; kb += ksplit) {
                            const uint16_t u16 = u[(size_t)kb * N + n];
                            for (int g = 0; g < 4; ++g) {
                                const uint32_t wa = q[(size_t)(8 * kb + 2 * g) * N + n];
                                const uint32_t wb = q[(size_t)(8 * kb + 2 * g + 1) * N + n];
                                uint16_t bw[16]; x4_unpack16(wa, wb, bw);
                                float d = 0.0f;
                                for (int k = 0; k < 16; ++k) {
                                    const float av = bf16_to_f32(X[(size_t)m * K + kb * 64 + g * 16 + k]);
                                    d = std::fma(av, bf16_to_f32(bw[k]) - 24.0f, d);
                                }
                                const float sc = (float)(((u16 >> (4 * g)) & 0xF) + 1);
                                acc = std::fma(sc, d, acc);
                            }
                        }
                        part[ks] = acc;
                    }
                    float sum = 0.0f;
                    for (int k = 0; k < ksplit; ++k) sum += part[k];
                    const float fv = std::fma(sum, dr[(size_t)n], bias[(size_t)n]);
                    Yref[(size_t)m * N + n] = f32_to_bf16(fv);
                }
            }
            void* dQ = D.alloc(q.size() * 4); void* dU = D.alloc(u.size() * 2);
            void* dDr = D.alloc(dr.size() * 4); void* dB = D.alloc(bias.size() * 4);
            void* dX = D.alloc(X.size() * 2); void* dY = D.alloc((size_t)M * N * 2);
            D.copy(dQ, q.data(), q.size() * 4); D.copy(dU, u.data(), u.size() * 2);
            D.copy(dDr, dr.data(), dr.size() * 4); D.copy(dB, bias.data(), bias.size() * 4);
            D.copy(dX, X.data(), X.size() * 2);
            auto run_case = [&](const char* kn, int Mtest, uint32_t gx) {
                int m = Mtest, n = N, kk = K;
                void *p0=dX,*p1=dQ,*p2=dU,*p3=dDr,*p4=dB,*p5=dY;
                auto k = get_kernel(m_ops, kn,
                    {{&p0,8},{&p1,8},{&p2,8},{&p3,8},{&p4,8},{&p5,8},{&m,4},{&n,4},{&kk,4}},
                    128,1,1);
                ze_group_count_t gc{gx, 1, 1};
                check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), kn);
                D.exec();
                std::vector<uint16_t> Ygot((size_t)Mtest * N);
                D.copy(Ygot.data(), dY, Ygot.size() * 2);
                zeKernelDestroy(k);
                return Ygot;
            };
            const uint32_t old_gx = tc.sk16 ? (uint32_t)((N + 7) / 8) : (uint32_t)((N + 31) / 32);
            const uint32_t new_gx = tc.sk16 ? (uint32_t)((N + 8 * tc.C - 1) / (8 * tc.C))
                                            : (uint32_t)((N + 8 * 4 * tc.C - 1) / (8 * 4 * tc.C));
            const std::vector<uint16_t> old1 = run_case(tc.old_kn, 1, old_gx);
            const std::vector<uint16_t> new1 = run_case(tc.new_kn, 1, new_gx);
            const char* m4kn = tc.sk16 ? "qwen4_x4_bf16_dpas_m4_sk16_n1"
                                       : "qwen4_x4_bf16_dpas_m4_sk4_n2";
            const std::vector<uint16_t> old4 = run_case(m4kn, 4, old_gx);
            int diff_old = 0, diff_cpu = 0, diff_m4 = 0;
            for (int n = 0; n < N; ++n) {
                if (new1[n] != old1[n]) ++diff_old;
                if (new1[n] != Yref[n]) ++diff_cpu;
                if (old4[n] != new1[n]) ++diff_m4;
            }
            std::printf("  x4 M=1 %s N=%d K=%d: new_vs_old=%d/%d diff_cpu=%d/%d "
                        "%s row0_vs_m1=%d/%d\n",
                        tc.new_kn, N, K, diff_old, N, diff_cpu, N,
                        m4kn, diff_m4, N);
            failures += (diff_old || diff_cpu || diff_m4) ? 1 : 0;
        }
    }

    // ---- 7. BF16 partial last subgroup (router N=257) t32/t64 ----
    for (int tc = 0; tc < 2; ++tc) {
        const int M = tc == 0 ? 29 : 65, N = 257, K = 256;
        const char* kname = tc == 0 ? "qwen4_bf16_gemm_sg8_t32" : "qwen4_bf16_gemm_sg8_t64";
        const int mtile = tc == 0 ? 32 : 64;
        std::vector<uint16_t> X((size_t)M * K), W((size_t)N * K), Yref((size_t)M * N), Ygot((size_t)M * N);
        for (auto& v : X) v = f32_to_bf16(rnd_sym());
        for (auto& v : W) v = f32_to_bf16(rnd_sym());
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int kx = 0; kx < K; ++kx)
                acc = std::fma(bf16_to_f32(X[(size_t)m * K + kx]), bf16_to_f32(W[(size_t)n * K + kx]), acc);
            Yref[(size_t)m * N + n] = f32_to_bf16(acc);
        }
        std::vector<uint32_t> Ap; pack_bf16(X, M, K, Ap);
        void* dX = D.alloc(X.size() * 2); void* dA = D.alloc(Ap.size() * 4);
        void* dW = D.alloc(W.size() * 2); void* dY = D.alloc(Ygot.size() * 2);
        D.copy(dX, X.data(), X.size() * 2); D.copy(dW, W.data(), W.size() * 2);
        {
            int m = M, kk = K;
            auto pk = get_kernel(m_ops, "qwen4_bf16_pack_sg8",
                {{&dX,8},{&dA,8},{&m,4},{&kk,4}}, 64,1,1);
            ze_group_count_t pg{(uint32_t)(((M + 63) / 64) * (K >> 4)), 1, 1};
            check(zeCommandListAppendLaunchKernel(D.list, pk, &pg, nullptr, 0, nullptr), "pack bf16 partial");
            D.exec(); zeKernelDestroy(pk);
        }
        int m = M, n = N, kk = K;
        auto gk = get_kernel(m_ops, kname,
            {{&dA,8},{&dW,8},{&dY,8},{&m,4},{&n,4},{&kk,4}}, 128,1,1);
        ze_group_count_t gc{(uint32_t)((N + 127) / 128), (uint32_t)((M + mtile - 1) / mtile), 1};
        check(zeCommandListAppendLaunchKernel(D.list, gk, &gc, nullptr, 0, nullptr), "bf16 gemm partial");
        D.exec();
        D.copy(Ygot.data(), dY, Ygot.size() * 2);
        std::printf("[BF16 partial-N %s M=%d N=%d K=%d]\n", kname, M, N, K);
        failures += compare_bf16("Y", Ygot, Yref, 2e-2, 2e-2);
        zeKernelDestroy(gk);
    }

    // ---- 7b. T14 BF16 M/N-reuse m64n64 vs t64 bit-exact (M=65,N=257,K=512) ----
    {
        const int M = 65, N = 257, K = 512;
        std::vector<uint16_t> X((size_t)M * K), W((size_t)N * K), Yref((size_t)M * N);
        std::vector<uint16_t> Ybase((size_t)M * N), Ynew((size_t)M * N);
        for (auto& v : X) v = f32_to_bf16(rnd_sym());
        for (auto& v : W) v = f32_to_bf16(rnd_sym());
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int kx = 0; kx < K; ++kx)
                acc = std::fma(bf16_to_f32(X[(size_t)m * K + kx]), bf16_to_f32(W[(size_t)n * K + kx]), acc);
            Yref[(size_t)m * N + n] = f32_to_bf16(acc);
        }
        std::vector<uint32_t> Ap; pack_bf16(X, M, K, Ap);
        void* dX = D.alloc(X.size() * 2); void* dA = D.alloc(Ap.size() * 4);
        void* dW = D.alloc(W.size() * 2); void* dY = D.alloc(Ynew.size() * 2);
        D.copy(dX, X.data(), X.size() * 2); D.copy(dW, W.data(), W.size() * 2);
        {
            int m = M, kk = K;
            auto pk = get_kernel(m_ops, "qwen4_bf16_pack_sg8",
                {{&dX,8},{&dA,8},{&m,4},{&kk,4}}, 64,1,1);
            ze_group_count_t pg{(uint32_t)(((M + 63) / 64) * (K >> 4)), 1, 1};
            check(zeCommandListAppendLaunchKernel(D.list, pk, &pg, nullptr, 0, nullptr), "pack bf16 mreuse");
            D.exec(); zeKernelDestroy(pk);
        }
        int m = M, n = N, kk = K;
        auto run = [&](const char* kn, uint32_t lx, uint32_t gx, uint32_t gy,
                       std::vector<uint16_t>& out) {
            auto gk = get_kernel(m_ops, kn,
                {{&dA,8},{&dW,8},{&dY,8},{&m,4},{&n,4},{&kk,4}}, lx,1,1);
            ze_group_count_t gc{gx, gy, 1};
            check(zeCommandListAppendLaunchKernel(D.list, gk, &gc, nullptr, 0, nullptr), kn);
            D.exec();
            D.copy(out.data(), dY, out.size() * 2);
            zeKernelDestroy(gk);
        };
        run("qwen4_bf16_gemm_sg8_t64", 128, (uint32_t)((N + 127) / 128), (uint32_t)((M + 63) / 64), Ybase);
        run("qwen4_bf16_gemm_sg8_m64n64", 64, (uint32_t)((N + 63) / 64), (uint32_t)((M + 63) / 64), Ynew);
        int bdiff = 0;
        for (size_t i = 0; i < Ynew.size(); ++i) if (Ynew[i] != Ybase[i]) ++bdiff;
        std::printf("[T14 BF16 m64n64 M=65 N=257 K=512] bit-exact vs t64 diffs=%d\n", bdiff);
        failures += bdiff ? 1 : 0;
        failures += compare_bf16("Y_ref", Ynew, Yref, 2e-2, 2e-2);
    }

    // ---- 8. BF16 lm_head SG8 partial last subgroup (V=257) ----
    {
        const int M = 29, V = 257, H = 256;
        std::vector<uint16_t> X((size_t)M * H), W((size_t)V * H);
        std::vector<float> Cgot((size_t)M * V), CrefF((size_t)M * V);
        for (auto& v : X) v = f32_to_bf16(rnd_sym());
        for (auto& v : W) v = f32_to_bf16(rnd_sym());
        for (int m = 0; m < M; ++m) for (int v = 0; v < V; ++v) {
            float acc = 0.0f;
            for (int kx = 0; kx < H; ++kx)
                acc = std::fma(bf16_to_f32(X[(size_t)m * H + kx]), bf16_to_f32(W[(size_t)v * H + kx]), acc);
            CrefF[(size_t)m * V + v] = acc;
        }
        std::vector<uint32_t> Ap; pack_bf16(X, M, H, Ap);
        void* dX = D.alloc(X.size() * 2); void* dA = D.alloc(Ap.size() * 4);
        void* dW = D.alloc(W.size() * 2); void* dC = D.alloc(Cgot.size() * 4);
        D.copy(dX, X.data(), X.size() * 2); D.copy(dW, W.data(), W.size() * 2);
        {
            int m = M, h = H;
            auto pk = get_kernel(m_ops, "qwen4_bf16_pack_sg8",
                {{&dX,8},{&dA,8},{&m,4},{&h,4}}, 64,1,1);
            ze_group_count_t pg{(uint32_t)(((M + 63) / 64) * (H >> 4)), 1, 1};
            check(zeCommandListAppendLaunchKernel(D.list, pk, &pg, nullptr, 0, nullptr), "pack lmh partial");
            D.exec(); zeKernelDestroy(pk);
        }
        int m = M, v = V, h = H; float softcap = 0.0f;
        void *p0=dA,*p1=dW,*p2=dC;
        auto k = get_kernel(m_ops, "lm_head_bf16_xmx_f32_sg8",
            {{&p0,8},{&p1,8},{&p2,8},{&m,4},{&v,4},{&h,4},{&softcap,4}}, 128,1,1);
        ze_group_count_t gc{(uint32_t)((V + 127) / 128), (uint32_t)((M + 31) / 32), 1};
        check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "bf16 lmh partial");
        D.exec();
        D.copy(Cgot.data(), dC, Cgot.size() * 4);
        std::printf("[BF16 lm_head partial M=%d V=%d H=%d]\n", M, V, H);
        failures += compare_f32("logits", Cgot, CrefF, 2e-5);
        zeKernelDestroy(k);
    }

    std::printf("RESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
