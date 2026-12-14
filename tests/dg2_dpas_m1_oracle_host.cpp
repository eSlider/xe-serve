// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Host side of the DG2 DPAS M=1 oracle (tests/dg2_dpas_m1_oracle.cl).
//
// Runs on the Arc A770M (pci 0x5690) only, inside Docker. Three layers:
//
//   1. dispatch facts   - sub-group size the kernel really runs with
//                         (requiredSubgroupSize from zeKernelGetProperties and
//                         get_sub_group_size() from the kernel itself),
//   2. plain DPAS k16   - identical mad() with B from an immediate constant and
//                         with B loaded from memory, A = bf16 1.0, so the
//                         expected value is -384.0 (0xC3C00000) in every output,
//   3. the real GEMV    - qwen4_x4_bf16_dpas_m1_sk4_n2 / _sk16_n1 out of the
//                         engine's own qwen4_ops module, plus m8/m16 controls,
//                         against a CPU model of the XeBit4 packing.
//
// X_rot is filled with bf16 1.0, which makes the CPU model independent of the
// DPAS operand lane layout: every k is visited exactly once, so
//   out[col] = D[col] * sum_k (q[col,k] - 8) * (u[col,k/16] + 1) + bias[col].
//
// usage: dg2_dpas_m1_oracle <min.spv> [qwen4_ops.spv]
// exit code 0 = everything matched, 1 = a case differed.

#include <level_zero/ze_api.h>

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

uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

std::string f2hex(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    char b[32];
    std::snprintf(b, sizeof b, "0x%08x", u);
    return b;
}

std::string u2hex(uint16_t u) {
    char b[16];
    std::snprintf(b, sizeof b, "0x%04x", u);
    return b;
}

std::string u2hex32(uint32_t u) {
    char b[16];
    std::snprintf(b, sizeof b, "0x%08x", u);
    return b;
}

// ---- XeBit4 4-bit row layout (mirrors kernels/qwen4_ops.cl) ----------------

struct Q4Case {
    int N = 0, K = 0, k8 = 0, n_kb = 0;
    std::vector<uint32_t> W;    // [k8][N], nibble (k % 8) of row k / 8
    std::vector<uint16_t> U;    // [n_kb][N], nibble g of U[kb][col]
    std::vector<float> D, Bb;   // per-column scale / bias
    std::vector<uint16_t> X;    // [K] bf16 1.0

    void build(int n, int k) {
        N = n;
        K = k;
        k8 = k / 8;
        n_kb = k / 64;
        W.assign((size_t)k8 * N, 0u);
        for (int col = 0; col < N; ++col) {
            for (int kk = 0; kk < K; ++kk) {
                const uint32_t q = (uint32_t)((col + kk) & 15);
                W[(size_t)(kk / 8) * N + col] |= q << (4 * (kk % 8));
            }
        }
        U.assign((size_t)n_kb * N, 0u);
        for (int col = 0; col < N; ++col) {
            for (int g = 0; g < n_kb * 4; ++g) {
                const uint32_t u = (uint32_t)((2 * col + g) & 15);
                U[(size_t)(g / 4) * N + col] |= (uint16_t)(u << (4 * (g % 4)));
            }
        }
        D.assign(N, 1.0f);
        Bb.assign(N, 0.0f);
        X.assign(K, 0x3F80u);
    }

    // exact integer dot per column, then bf16 round-to-nearest-even like the
    // kernel's intel_convert_bfloat16_as_ushort(fma(sum, dc, bc)).
    std::vector<uint16_t> ref() const {
        std::vector<uint16_t> out((size_t)N, 0u);
        for (int col = 0; col < N; ++col) {
            long s = 0;
            for (int kk = 0; kk < K; ++kk) {
                const int q = (col + kk) & 15;
                const int u = (2 * col + kk / 16) & 15;
                s += (q - 8) * (u + 1);
            }
            const float v = std::fma((float)s, D[col], Bb[col]);
            out[col] = bf16_rne(v);
        }
        return out;
    }
};

// ---- Level Zero plumbing --------------------------------------------------

struct Dev {
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t list = nullptr;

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
        uint32_t ordinal = 0;
        uint32_t ng = 0;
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

    ze_module_handle_t module(const char* spv_path) {
        FILE* f = std::fopen(spv_path, "rb");
        if (!f) { std::perror(spv_path); std::exit(2); }
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<char> spv((size_t)sz);
        if (std::fread(spv.data(), 1, (size_t)sz, f) != (size_t)sz) { std::perror("read"); std::exit(2); }
        std::fclose(f);
        ze_module_desc_t md{};
        md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
        md.format = ZE_MODULE_FORMAT_IL_SPIRV;
        md.inputSize = (size_t)sz;
        md.pInputModule = reinterpret_cast<const uint8_t*>(spv.data());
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
        check(r, spv_path);
        return m;
    }

    ze_kernel_handle_t kernel(ze_module_handle_t m, const char* name, uint32_t* req_sg) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        ze_result_t r = zeKernelCreate(m, &kd, &k);
        if (r != ZE_RESULT_SUCCESS) {
            std::printf("  [skip] kernel %s (ze_result_t=0x%08x)\n", name, (unsigned)r);
            return nullptr;
        }
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(k, &kp) == ZE_RESULT_SUCCESS && req_sg) *req_sg = kp.requiredSubgroupSize;
        return k;
    }

    void run(ze_kernel_handle_t k, uint32_t gx, uint32_t gy, uint32_t gz,
             uint32_t lx, uint32_t ly, uint32_t lz) {
        check(zeKernelSetGroupSize(k, lx, ly, lz), "group size");
        ze_group_count_t gc{gx, gy, gz};
        check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
    }

    void* alloc(size_t bytes, bool zero = true) {
        ze_host_mem_alloc_desc_t hd{};
        hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        void* p = nullptr;
        check(zeMemAllocHost(ctx, &hd, bytes ? bytes : 64, 64, &p), "alloc");
        if (zero) std::memset(p, 0, bytes);
        return p;
    }
};

int g_failures = 0;

void set_arg(ze_kernel_handle_t k, uint32_t i, size_t n, const void* p) {
    check(zeKernelSetArgumentValue(k, i, n, p), "set arg");
}

// ---- 1. dispatch facts ----------------------------------------------------

void probe_info(Dev& D, ze_module_handle_t m) {
    std::printf("\n== dispatch facts ==\n");
    const int items = 128;
    int* out = static_cast<int*>(D.alloc((size_t)items * 5 * sizeof(int)));
    ze_kernel_handle_t k = D.kernel(m, "t_info", nullptr);
    if (!k) { std::exit(1); }
    set_arg(k, 0, sizeof(void*), &out);
    D.run(k, 1, 1, 1, (uint32_t)items, 1, 1);
    std::printf("  t_info (local=128): sub_group_size=%d num_sub_groups=%d "
                "enqueued_local=%d sg0 id/lane=%d/%d  sg%d id/lane=%d/%d\n",
                out[0], out[1], out[2], out[3], out[4], (items / out[0]) - 1,
                out[5 * (items - 1) + 3], out[5 * (items - 1) + 4]);
    if (out[0] != 16 || out[1] != items / 16) {
        std::printf("  FAIL: expected sub_group_size 16 and %d sub-groups\n", items / 16);
        ++g_failures;
    }
    zeKernelDestroy(k);
    // t_info is only a diagnostics kernel; leave the buffer (host USM, freed by exit).

    // A read-back probe: does a kernel see the host USM input buffer at all?
    uint32_t* A = static_cast<uint32_t*>(D.alloc(16 * sizeof(uint32_t)));
    uint32_t* O = static_cast<uint32_t*>(D.alloc(16 * sizeof(uint32_t)));
    float* F = static_cast<float*>(D.alloc(16 * sizeof(float)));
    for (int i = 0; i < 16; ++i) A[i] = 0xDEADBE00u + (uint32_t)i;
    ze_kernel_handle_t e = D.kernel(m, "t_echo", nullptr);
    if (e) {
        set_arg(e, 0, sizeof(void*), &A);
        set_arg(e, 1, sizeof(void*), &O);
        set_arg(e, 2, sizeof(void*), &F);
        D.run(e, 1, 1, 1, 16, 1, 1);
        std::printf("  t_echo: A[0]=%s A[15]=%s -> O[0]=%s O[15]=%s F[0]=%s\n",
                    u2hex32(A[0]).c_str(), u2hex32(A[15]).c_str(),
                    u2hex32(O[0]).c_str(), u2hex32(O[15]).c_str(), f2hex(F[0]).c_str());
        if (O[0] != A[0] || O[15] != A[15]) {
            std::printf("  FAIL: the kernel does not read the host USM input buffer\n");
            ++g_failures;
        }
        zeKernelDestroy(e);
    }
}

// ---- 2. plain DPAS k16 ----------------------------------------------------

// Compares a kernel launched with one 16-lane subgroup against `expected`
// (repeated for every slot the kernel writes per lane).
void compare_plain(Dev& D, ze_module_handle_t m, const char* name, int slots_per_lane,
                   int lanes, float expected, bool mem_b) {
    const int n_out = lanes * slots_per_lane;
    float* C = static_cast<float*>(D.alloc((size_t)n_out * sizeof(float)));
    uint16_t* A = static_cast<uint16_t*>(D.alloc((size_t)lanes * 8 * sizeof(uint16_t)));
    uint32_t* B = static_cast<uint32_t*>(D.alloc((size_t)lanes * 8 * sizeof(uint32_t)));
    for (int i = 0; i < lanes * 8; ++i) A[i] = 0x3F80u;                  // bf16 1.0
    for (int i = 0; i < lanes * 8; ++i) B[i] = 0xC1C0C1C0u;              // bf16 -24 x2
    ze_kernel_handle_t k = D.kernel(m, name, nullptr);
    if (!k) return;
    set_arg(k, 0, sizeof(void*), &A);
    if (mem_b) { set_arg(k, 1, sizeof(void*), &B); set_arg(k, 2, sizeof(void*), &C); }
    else       { set_arg(k, 1, sizeof(void*), &C); }
    D.run(k, 1, 1, 1, (uint32_t)lanes, 1, 1);
    int bad = 0;
    for (int i = 0; i < n_out; ++i) {
        if (C[i] != expected) {
            if (!bad) {
                std::printf("  %-16s slot %3d exp %s (%.1f) got %s (%.6g)  <-- first diff\n",
                            name, i, f2hex(expected).c_str(), expected, f2hex(C[i]).c_str(), C[i]);
            }
            ++bad;
        }
    }
    std::printf("  %-16s B=%-4s %s  (%d/%d slots differ, lane0=%s)\n", name,
                mem_b ? "mem" : "const", bad ? "FAIL" : "PASS", bad, n_out,
                f2hex(C[0]).c_str());
    if (bad) ++g_failures;
    zeKernelDestroy(k);
}

void probe_plain(Dev& D, ze_module_handle_t m) {
    std::printf("\n== plain DPAS k16, A = bf16 1.0, B = bf16 -24 (expect -384.0) ==\n");
    const float exp = -384.0f;
    compare_plain(D, m, "t_m1_const",    1, 16, exp, false);
    compare_plain(D, m, "t_m1_mem",      1, 16, exp, true);
    compare_plain(D, m, "t_m1n8_const",  4, 16, exp, false);
    compare_plain(D, m, "t_m1n8_mem",    4, 16, exp, true);
    compare_plain(D, m, "t_m8_const",    8, 16, exp, false);
    compare_plain(D, m, "t_m8_mem",      8, 16, exp, true);

    // int8 DPAS k32: A = B = 0x01010101 x8 per lane -> 32 ones per dot.
    {
        const int n = 16 * 8;
        int* C = static_cast<int*>(D.alloc((size_t)n * sizeof(int)));
        uint32_t* A = static_cast<uint32_t*>(D.alloc((size_t)n * sizeof(uint32_t)));
        uint32_t* B = static_cast<uint32_t*>(D.alloc((size_t)n * sizeof(uint32_t)));
        for (int i = 0; i < n; ++i) { A[i] = 0x01010101u; B[i] = 0x01010101u; }
        ze_kernel_handle_t k = D.kernel(m, "t_i8_m8", nullptr);
        if (k) {
            set_arg(k, 0, sizeof(void*), &A);
            set_arg(k, 1, sizeof(void*), &B);
            set_arg(k, 2, sizeof(void*), &C);
            D.run(k, 1, 1, 1, 16, 1, 1);
            int bad = 0;
            for (int i = 0; i < n; ++i) if (C[i] != 32) ++bad;
            std::printf("  %-16s B=mem   %s  (%d/%d slots != 32)\n",
                        "t_i8_m8", bad ? "FAIL" : "PASS", bad, n);
            std::printf("      lanes 0,7,8,15 slots 0..7:");
            const int lanes_show[4] = {0, 7, 8, 15};
            for (int t = 0; t < 4; ++t) {
                std::printf(" | lane %2d:", lanes_show[t]);
                for (int j = 0; j < 8; ++j) std::printf(" %d", C[lanes_show[t] * 8 + j]);
            }
            std::printf("   (expect 32 everywhere)\n");
            if (bad) ++g_failures;
            zeKernelDestroy(k);
        }
    }

    // The same int8 mad from a sub-group-8 kernel.
    {
        const int n = 8 * 8;
        int* C = static_cast<int*>(D.alloc((size_t)n * sizeof(int)));
        uint32_t* A = static_cast<uint32_t*>(D.alloc((size_t)n * sizeof(uint32_t)));
        uint32_t* B = static_cast<uint32_t*>(D.alloc((size_t)n * sizeof(uint32_t)));
        for (int i = 0; i < n; ++i) { A[i] = 0x01010101u; B[i] = 0x01010101u; }
        ze_kernel_handle_t k = D.kernel(m, "t_i8_m8_sg8", nullptr);
        if (k) {
            set_arg(k, 0, sizeof(void*), &A);
            set_arg(k, 1, sizeof(void*), &B);
            set_arg(k, 2, sizeof(void*), &C);
            D.run(k, 1, 1, 1, 8, 1, 1);
            int bad = 0;
            for (int i = 0; i < n; ++i) if (C[i] != 32) ++bad;
            std::printf("  %-16s B=mem   %s  (%d/%d slots != 32)  lane0 slots:",
                        "t_i8_m8_sg8", bad ? "FAIL" : "PASS", bad, n);
            for (int j = 0; j < 8; ++j) std::printf(" %d", C[j]);
            std::printf("\n");
            if (bad) ++g_failures;
            zeKernelDestroy(k);
        }
    }

    // Same bits splatted from a runtime argument.
    {
        float* C = static_cast<float*>(D.alloc(16 * sizeof(float)));
        uint16_t* A = static_cast<uint16_t*>(D.alloc(16 * 8 * sizeof(uint16_t)));
        for (int i = 0; i < 16 * 8; ++i) A[i] = 0x3F80u;
        ze_kernel_handle_t k = D.kernel(m, "t_m1_splat", nullptr);
        if (k) {
            const uint32_t pat = 0xC1C0C1C0u;
            set_arg(k, 0, sizeof(void*), &A);
            set_arg(k, 1, sizeof(void*), &C);
            set_arg(k, 2, sizeof(uint32_t), &pat);
            D.run(k, 1, 1, 1, 16, 1, 1);
            int bad = 0;
            for (int i = 0; i < 16; ++i) if (C[i] != exp) ++bad;
            std::printf("  %-16s B=arg   %s  (%d/16 slots differ, lane0=%s)\n",
                        "t_m1_splat", bad ? "FAIL" : "PASS", bad, f2hex(C[0]).c_str());
            if (bad) ++g_failures;
            zeKernelDestroy(k);
        }
    }
}

// ---- 3. the real / copied XeBit4 M=1 GEMV ---------------------------------

struct GemvResult {
    int nan = 0, inf = 0, mismatch = 0, total = 0;
    int first_bad = -1;
    uint16_t exp = 0, got = 0;
    uint16_t v0 = 0;
};

GemvResult run_gemv(Dev& D, ze_module_handle_t m, const char* name, Q4Case& t, int M,
                    uint32_t lx, bool has_b24) {
    GemvResult r;
    const size_t c_elems = (size_t)M * t.N;
    uint16_t* Cb = static_cast<uint16_t*>(D.alloc(c_elems * sizeof(uint16_t)));
    uint32_t* B24 = static_cast<uint32_t*>(D.alloc((size_t)16 * 8 * sizeof(uint32_t)));
    for (int i = 0; i < 16 * 8; ++i) B24[i] = 0xC1C0C1C0u;
    ze_kernel_handle_t k = D.kernel(m, name, nullptr);
    if (!k) { r.total = -1; return r; }
    uint32_t req = 0;
    {
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(k, &kp) == ZE_RESULT_SUCCESS) req = kp.requiredSubgroupSize;
    }
    const int wg_n = (lx == 256u) ? 1 : 2;
    const uint32_t gx = (uint32_t)((t.N + wg_n * 16 - 1) / (wg_n * 16));
    void* pX = t.X.data();
    void* pW = t.W.data();
    void* pU = t.U.data();
    void* pD = t.D.data();
    void* pB = t.Bb.data();
    int n = t.N, kk = t.K;
    set_arg(k, 0, sizeof(void*), &pX);
    set_arg(k, 1, sizeof(void*), &pW);
    set_arg(k, 2, sizeof(void*), &pU);
    set_arg(k, 3, sizeof(void*), &pD);
    set_arg(k, 4, sizeof(void*), &pB);
    set_arg(k, 5, sizeof(void*), &Cb);
    uint32_t argi = 6;
    if (has_b24) { set_arg(k, argi++, sizeof(void*), &B24); }
    set_arg(k, argi++, sizeof(int), &M);
    set_arg(k, argi++, sizeof(int), &n);
    set_arg(k, argi++, sizeof(int), &kk);
    D.run(k, gx, (uint32_t)((M + 15) / 16), 1, lx, 1, 1);

    const auto ref = t.ref();
    r.total = (int)c_elems;
    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < t.N; ++col) {
            const uint16_t got = Cb[(size_t)row * t.N + col];
            const uint16_t exp = ref[(size_t)col];
            const uint32_t e = ((uint32_t)got >> 7) & 0xFFu;
            if (e == 0xFFu) {
                if ((got & 0x3FFu) != 0) ++r.nan; else ++r.inf;
            }
            if (got != exp) {
                if (!r.mismatch) { r.first_bad = row * t.N + col; r.exp = exp; r.got = got; }
                ++r.mismatch;
            }
        }
    }
    r.v0 = Cb[0];
    std::printf("  %-28s M=%-2d local=%-3u reqSG=%-2u ref[0]=%s got[0]=%s  "
                "nan=%d inf=%d diff=%d/%d\n",
                name, M, lx, req, u2hex(ref[0]).c_str(), u2hex(r.v0).c_str(),
                r.nan, r.inf, r.mismatch, r.total);
    if (r.first_bad >= 0) {
        std::printf("      first diff: row %d col %d  exp %s  got %s\n",
                    r.first_bad / t.N, r.first_bad % t.N,
                    u2hex(r.exp).c_str(), u2hex(r.got).c_str());
    }
    if (r.nan || r.inf || r.mismatch) ++g_failures;
    zeKernelDestroy(k);
    return r;
}

void probe_gemv(Dev& D, ze_module_handle_t min_mod, ze_module_handle_t ops_mod, const char* label) {
    std::printf("\n== XeBit4 XeMX GEMV, X_rot = bf16 1.0, CPU model of the packing (%s) ==\n", label);
    Q4Case t1; t1.build(32, 256);      // sk4_n2: n_kb = 4 -> every K_SPLIT subgroup works
    Q4Case t2; t2.build(16, 1024);     // sk16_n1: n_kb = 16

    run_gemv(D, min_mod, "t_q4x4_m1_sk4_const",  t1, 1, 128u, true);
    run_gemv(D, min_mod, "t_q4x4_m1_sk4_mem",    t1, 1, 128u, true);
    run_gemv(D, min_mod, "t_q4x4_m1_sk16_const", t2, 1, 256u, true);
    run_gemv(D, min_mod, "t_q4x4_m1_sk16_mem",   t2, 1, 256u, true);
    if (ops_mod) {
        run_gemv(D, ops_mod, "qwen4_x4_bf16_dpas_m1_sk4_n2",  t1, 1, 128u, false);
        run_gemv(D, ops_mod, "qwen4_x4_bf16_dpas_m1_sk16_n1", t2, 1, 256u, false);
        run_gemv(D, ops_mod, "qwen4_x4_bf16_dpas_m8_sk4_n2",  t1, 8, 128u, false);
        run_gemv(D, ops_mod, "qwen4_x4_bf16_dpas_m16_sk4_n2", t1, 16, 128u, false);
        run_gemv(D, ops_mod, "qwen4_x4_bf16_dpas_m8_sk16_n1", t2, 8, 256u, false);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <min.spv> [qwen4_ops.spv]...\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    ze_module_handle_t min_mod = D.module(argv[1]);
    probe_info(D, min_mod);
    probe_plain(D, min_mod);
    probe_gemv(D, min_mod, nullptr, "this test's copies");
    for (int i = 2; i < argc; ++i) {
        ze_module_handle_t ops_mod = D.module(argv[i]);
        probe_gemv(D, min_mod, ops_mod, argv[i]);
    }
    std::printf("\n%s: %d failing case(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
