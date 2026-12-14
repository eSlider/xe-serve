// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Host side of the DG2 XeHP/SG8 DPAS oracle (tests/dg2_dpas_xehp_oracle.cl).
// A770M (pci 0x5690) only, Docker only.
//
// Verified layout (SG8, XeHP int/int8 overloads):
//   16-bit (bf16/fp16), M=1, N=8, K=16:
//     A lane l: int low half = A[k=2l], high half = A[k=2l+1]
//     B lane c: int word w low = B[k=2w, c], high = B[k=2w+1, c]
//     C lane c: dot_k A[k] * B[k, c]
//   16-bit, M=8, N=8, K=16:
//     A lane l word m: low/high = A[m, 2l], A[m, 2l+1]   (lane = k pair, word = M row)
//     B lane c word w: low/high = B[2w, c], B[2w+1, c]   (lane = N col, word = k pair)
//     C lane c slot m: sum_k A[m, k] * B[k, c]
//   int8, M=8, N=8, K=32 (SG8):
//     A lane l word m: byte b = A[m, 4l+b]               (lane = k quad, word = M row)
//     B lane c word w: byte b = B[4w+b, c]               (lane = N col, word = k quad)
//     C lane c word m: sum_k A[m, k] * B[k, c]
//
// The same overloads in an SG16 (reqd_sub_group_size(16)) kernel emit a single
// 8-wide dpas and only write half of the result:
//   M=1: lanes 0..7 computed, lanes 8..15 untouched;
//   M=8 int8/16-bit: only slots 0..3 of 8 per lane written (B lanes b and b+8
//   alias), so the SG16 kernels that the engine uses cannot be repaired by just
//   changing the overload; they must become SG8 kernels.
//
// Exit 0 = all SG8 numeric checks passed. SG16 results are reported as
// diagnostics (and also checked; a fixed IGC would flip them to PASS).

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

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

uint16_t f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t e = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (e == 0) return (uint16_t)sign;
    if (e == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    int exp = (int)e - 127 + 15;
    if (exp <= 0) {
        uint32_t m = mant | 0x800000u;
        const int shift = 14 - exp;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        uint32_t res = m >> shift;
        if (rem > half || (rem == half && (res & 1u))) ++res;
        return (uint16_t)(sign | res);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) { m = 0; ++exp; }
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

using PackFn = uint16_t (*)(float);
uint32_t pack2(PackFn fn, float lo, float hi) {
    return (uint32_t)fn(lo) | ((uint32_t)fn(hi) << 16);
}

int32_t pack_i8(int b0, int b1, int b2, int b3) {
    return (int32_t)((uint32_t)(uint8_t)b0 | ((uint32_t)(uint8_t)b1 << 8) |
                     ((uint32_t)(uint8_t)b2 << 16) | ((uint32_t)(uint8_t)b3 << 24));
}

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

    void run(ze_module_handle_t m, const char* name,
             const void* A, const void* B, const void* C0, const void* C,
             uint32_t lanes) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), name);
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &A), "arg0");
        check(zeKernelSetArgumentValue(k, 1, sizeof(void*), &B), "arg1");
        check(zeKernelSetArgumentValue(k, 2, sizeof(void*), &C0), "arg2");
        check(zeKernelSetArgumentValue(k, 3, sizeof(void*), &C), "arg3");
        check(zeKernelSetGroupSize(k, lanes, 1, 1), "group size");
        ze_group_count_t gc{1, 1, 1};
        check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
        zeKernelDestroy(k);
    }

    void* alloc(size_t bytes) {
        ze_host_mem_alloc_desc_t hd{};
        hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        void* p = nullptr;
        check(zeMemAllocHost(ctx, &hd, bytes ? bytes : 64, 64, &p), "alloc");
        std::memset(p, 0, bytes);
        return p;
    }
};

int g_sg8_failures = 0;
int g_sg16_failures = 0;

std::vector<float> run_m1(Dev& D, ze_module_handle_t m, const char* name, int sg,
                          const std::vector<uint32_t>& A,
                          const std::vector<uint32_t>& B,
                          const std::vector<float>& C0) {
    std::vector<uint32_t> a = A, b = B;
    std::vector<float> c0 = C0, c((size_t)sg, 0.0f);
    void* pA = D.alloc(a.size() * 4); std::memcpy(pA, a.data(), a.size() * 4);
    void* pB = D.alloc(b.size() * 4); std::memcpy(pB, b.data(), b.size() * 4);
    void* pC0 = D.alloc(c0.size() * 4); std::memcpy(pC0, c0.data(), c0.size() * 4);
    void* pC = D.alloc(c.size() * 4);
    D.run(m, name, pA, pB, pC0, pC, (uint32_t)sg);
    std::memcpy(c.data(), pC, c.size() * 4);
    return c;
}

std::vector<float> run_m8(Dev& D, ze_module_handle_t m, const char* name, int sg,
                          const std::vector<uint32_t>& A,
                          const std::vector<uint32_t>& B,
                          const std::vector<float>& C0) {
    std::vector<uint32_t> a = A, b = B;
    std::vector<float> c0 = C0, c((size_t)sg * 8, 0.0f);
    void* pA = D.alloc(a.size() * 4); std::memcpy(pA, a.data(), a.size() * 4);
    void* pB = D.alloc(b.size() * 4); std::memcpy(pB, b.data(), b.size() * 4);
    void* pC0 = D.alloc(c0.size() * 4); std::memcpy(pC0, c0.data(), c0.size() * 4);
    void* pC = D.alloc(c.size() * 4);
    D.run(m, name, pA, pB, pC0, pC, (uint32_t)sg);
    std::memcpy(c.data(), pC, c.size() * 4);
    return c;
}

std::vector<int> run_i8(Dev& D, ze_module_handle_t m, const char* name, int sg,
                        const std::vector<uint32_t>& A,
                        const std::vector<uint32_t>& B,
                        const std::vector<int>& C0) {
    std::vector<uint32_t> a = A, b = B;
    std::vector<int> c0 = C0, c((size_t)sg * 8, 0);
    void* pA = D.alloc(a.size() * 4); std::memcpy(pA, a.data(), a.size() * 4);
    void* pB = D.alloc(b.size() * 4); std::memcpy(pB, b.data(), b.size() * 4);
    void* pC0 = D.alloc(c0.size() * 4); std::memcpy(pC0, c0.data(), c0.size() * 4);
    void* pC = D.alloc(c.size() * 4);
    D.run(m, name, pA, pB, pC0, pC, (uint32_t)sg);
    std::memcpy(c.data(), pC, c.size() * 4);
    return c;
}

// ---- bf16/fp16 M=1 ---------------------------------------------------------

bool probe_m1(Dev& D, ze_module_handle_t m, const char* name, int sg,
              PackFn pack, const char* label) {
    std::printf("\n== %s M=1 SG%d (%s) ==\n", label, sg, name);
    std::vector<uint32_t> A((size_t)sg), B((size_t)sg * 8);
    std::vector<float> C0((size_t)sg, 0.0f);

    // all-ones x -24 dot over 16 -> -384
    for (int l = 0; l < sg; ++l) A[l] = pack2(pack, 1.0f, 1.0f);
    for (int i = 0; i < sg * 8; ++i) B[i] = pack2(pack, -24.0f, -24.0f);
    auto c = run_m1(D, m, name, sg, A, B, C0);
    int sane_bad = 0;
    for (int l = 0; l < sg; ++l) if (c[l] != -384.0f) ++sane_bad;
    std::printf("  sanity -384: %s (%d/%d lanes wrong)", sane_bad ? "FAIL" : "PASS", sane_bad, sg);
    if (sg == 16) {
        std::printf("  lanes 0..7:");
        for (int l = 0; l < 8; ++l) std::printf(" %.0f", c[l]);
        std::printf(" | 8..15:");
        for (int l = 8; l < 16; ++l) std::printf(" %.0f", c[l]);
    } else {
        std::printf("  lane0..7:");
        for (int l = 0; l < sg; ++l) std::printf(" %.0f", c[l]);
    }
    std::printf("\n");

    // accumulator 3.0
    std::fill(C0.begin(), C0.end(), 3.0f);
    c = run_m1(D, m, name, sg, A, B, C0);
    int acc_bad = 0;
    for (int l = 0; l < sg; ++l) if (c[l] != -381.0f) ++acc_bad;
    std::printf("  acc=3 -> -381: %s (%d/%d wrong)\n", acc_bad ? "FAIL" : "PASS", acc_bad, sg);
    std::fill(C0.begin(), C0.end(), 0.0f);

    int layout_bad = 0;
    if (sg == 8) {
        // layout model: A[k] = ((k*3+1)%7)-3, B[k,c] = ((c*5+k*2)%5)-2
        int Aref[16], Bref[8][16];
        for (int k = 0; k < 16; ++k) Aref[k] = ((k * 3 + 1) % 7) - 3;
        for (int l = 0; l < 8; ++l)
            for (int k = 0; k < 16; ++k) Bref[l][k] = ((l * 5 + k * 2) % 5) - 2;
        for (int l = 0; l < 8; ++l)
            A[l] = pack2(pack, (float)Aref[2 * l], (float)Aref[2 * l + 1]);
        for (int l = 0; l < 8; ++l)
            for (int w = 0; w < 8; ++w)
                B[l * 8 + w] = pack2(pack, (float)Bref[l][2 * w], (float)Bref[l][2 * w + 1]);
        c = run_m1(D, m, name, 8, A, B, C0);
        for (int l = 0; l < 8; ++l) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) sum += Aref[k] * Bref[l][k];
            if (c[l] != (float)sum) {
                if (!layout_bad) std::printf("  layout first diff lane %d: exp %.0f got %.0f\n", l, (float)sum, c[l]);
                ++layout_bad;
            }
        }
        std::printf("  CPU layout model (A lane=2k pair, B lane=col): %s (%d/8 lanes wrong)\n",
                    layout_bad ? "FAIL" : "PASS", layout_bad);
    } else {
        std::printf("  CPU layout model: skipped (SG16 output is mangled; see sanity pattern)\n");
    }
    const bool ok = (sane_bad == 0 && acc_bad == 0 && layout_bad == 0);
    if (sg == 8) { if (!ok) ++g_sg8_failures; } else { if (!ok) ++g_sg16_failures; }
    return ok;
}

// ---- bf16/fp16 M=8 ---------------------------------------------------------

bool probe_m8(Dev& D, ze_module_handle_t m, const char* name, int sg,
              PackFn pack, const char* label) {
    std::printf("\n== %s M=8 SG%d (%s) ==\n", label, sg, name);
    std::vector<uint32_t> A((size_t)sg * 8), B((size_t)sg * 8);
    std::vector<float> C0((size_t)sg * 8, 0.0f);

    for (int i = 0; i < sg * 8; ++i) {
        A[i] = pack2(pack, 1.0f, 1.0f);
        B[i] = pack2(pack, -24.0f, -24.0f);
    }
    auto c = run_m8(D, m, name, sg, A, B, C0);
    int sane_bad = 0;
    for (int i = 0; i < sg * 8; ++i) if (c[i] != -384.0f) ++sane_bad;
    std::printf("  sanity -384: %s (%d/%d slots wrong)", sane_bad ? "FAIL" : "PASS", sane_bad, sg * 8);
    if (sg == 16) {
        std::printf("  lane0 slots:");
        for (int s = 0; s < 8; ++s) std::printf(" %.0f", c[s]);
    } else {
        std::printf("  lane0 slots:");
        for (int s = 0; s < 8; ++s) std::printf(" %.0f", c[s]);
    }
    std::printf("\n");

    std::fill(C0.begin(), C0.end(), 3.0f);
    c = run_m8(D, m, name, sg, A, B, C0);
    int acc_bad = 0;
    for (int i = 0; i < sg * 8; ++i) if (c[i] != -381.0f) ++acc_bad;
    std::printf("  acc=3 -> -381: %s (%d/%d wrong)\n", acc_bad ? "FAIL" : "PASS", acc_bad, sg * 8);
    std::fill(C0.begin(), C0.end(), 0.0f);

    int layout_bad = 0;
    if (sg == 8) {
        // layout model: A[m,k]=((m*3+k*5)%7)-3, B[k,c]=((k*2+c*3)%5)-2
        int Aref[8][16], Bref[16][8];
        for (int r = 0; r < 8; ++r)
            for (int k = 0; k < 16; ++k) Aref[r][k] = ((r * 3 + k * 5) % 7) - 3;
        for (int k = 0; k < 16; ++k)
            for (int l = 0; l < 8; ++l) Bref[k][l] = ((k * 2 + l * 3) % 5) - 2;
        for (int l = 0; l < 8; ++l)
            for (int r = 0; r < 8; ++r) {
                const int k0 = 2 * l;
                A[l * 8 + r] = pack2(pack, (float)Aref[r][k0], (float)Aref[r][k0 + 1]);
            }
        for (int l = 0; l < 8; ++l)
            for (int w = 0; w < 8; ++w) {
                const int k0 = 2 * w;
                B[l * 8 + w] = pack2(pack, (float)Bref[k0][l], (float)Bref[k0 + 1][l]);
            }
        c = run_m8(D, m, name, 8, A, B, C0);
        for (int l = 0; l < 8; ++l)
            for (int r = 0; r < 8; ++r) {
                int sum = 0;
                for (int k = 0; k < 16; ++k) sum += Aref[r][k] * Bref[k][l];
                if (c[l * 8 + r] != (float)sum) {
                    if (!layout_bad)
                        std::printf("  layout first diff lane %d slot %d: exp %.0f got %.0f\n",
                                    l, r, (float)sum, c[l * 8 + r]);
                    ++layout_bad;
                }
            }
        std::printf("  CPU layout model (A lane=k pair word=row, B lane=col): %s (%d/64 slots wrong)\n",
                    layout_bad ? "FAIL" : "PASS", layout_bad);
    } else {
        std::printf("  CPU layout model: skipped (SG16 output is mangled; see sanity pattern)\n");
    }
    const bool ok = (sane_bad == 0 && acc_bad == 0 && layout_bad == 0);
    if (sg == 8) { if (!ok) ++g_sg8_failures; } else { if (!ok) ++g_sg16_failures; }
    return ok;
}

// ---- int8 k32 M=8 ----------------------------------------------------------

bool probe_i8(Dev& D, ze_module_handle_t m, const char* name, int sg) {
    std::printf("\n== int8 k32 M=8 SG%d (%s) ==\n", sg, name);
    std::vector<uint32_t> A((size_t)sg * 8), B((size_t)sg * 8);
    std::vector<int> C0((size_t)sg * 8, 0);
    for (int i = 0; i < sg * 8; ++i) { A[i] = 0x01010101u; B[i] = 0x01010101u; }
    auto c = run_i8(D, m, name, sg, A, B, C0);
    int sane_bad = 0;
    for (int i = 0; i < sg * 8; ++i) if (c[i] != 32) ++sane_bad;
    std::printf("  sanity 32: %s (%d/%d slots wrong)  lane0:", sane_bad ? "FAIL" : "PASS", sane_bad, sg * 8);
    for (int s = 0; s < 8; ++s) std::printf(" %d", c[s]);
    std::printf("\n");

    std::fill(C0.begin(), C0.end(), 7);
    c = run_i8(D, m, name, sg, A, B, C0);
    int acc_bad = 0;
    for (int i = 0; i < sg * 8; ++i) if (c[i] != 39) ++acc_bad;
    std::printf("  acc=7 -> 39: %s (%d/%d wrong)\n", acc_bad ? "FAIL" : "PASS", acc_bad, sg * 8);
    std::fill(C0.begin(), C0.end(), 0);

    int layout_bad = 0;
    if (sg == 8) {
        // layout model: A[m,k]=((m*7+k*3)%9)-4, B[k,c]=((c*5+k*2)%7)-3
        int Aref[8][32], Bref[32][8];
        for (int r = 0; r < 8; ++r)
            for (int k = 0; k < 32; ++k) Aref[r][k] = ((r * 7 + k * 3) % 9) - 4;
        for (int k = 0; k < 32; ++k)
            for (int l = 0; l < 8; ++l) Bref[k][l] = ((l * 5 + k * 2) % 7) - 3;
        for (int l = 0; l < 8; ++l)
            for (int r = 0; r < 8; ++r) {
                const int k0 = 4 * l;
                A[l * 8 + r] = (uint32_t)pack_i8(Aref[r][k0], Aref[r][k0 + 1], Aref[r][k0 + 2], Aref[r][k0 + 3]);
            }
        for (int l = 0; l < 8; ++l)
            for (int w = 0; w < 8; ++w) {
                const int k0 = 4 * w;
                B[l * 8 + w] = (uint32_t)pack_i8(Bref[k0][l], Bref[k0 + 1][l], Bref[k0 + 2][l], Bref[k0 + 3][l]);
            }
        c = run_i8(D, m, name, 8, A, B, C0);
        for (int l = 0; l < 8; ++l)
            for (int r = 0; r < 8; ++r) {
                int sum = 0;
                for (int k = 0; k < 32; ++k) sum += Aref[r][k] * Bref[k][l];
                if (c[l * 8 + r] != sum) {
                    if (!layout_bad)
                        std::printf("  layout first diff lane %d slot %d: exp %d got %d\n",
                                    l, r, sum, c[l * 8 + r]);
                    ++layout_bad;
                }
            }
        std::printf("  CPU layout model (A lane=k quad word=row, B lane=col): %s (%d/64 slots wrong)\n",
                    layout_bad ? "FAIL" : "PASS", layout_bad);
    } else {
        std::printf("  CPU layout model: skipped (SG16 output is mangled; see sanity pattern)\n");
    }
    const bool ok = (sane_bad == 0 && acc_bad == 0 && layout_bad == 0);
    if (sg == 8) { if (!ok) ++g_sg8_failures; } else { if (!ok) ++g_sg16_failures; }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <oracle.spv>\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    ze_module_handle_t m = D.module(argv[1]);

    {
        int* out = static_cast<int*>(D.alloc(16 * 5 * sizeof(int)));
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "x_info";
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), "x_info");
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &out), "arg");
        check(zeKernelSetGroupSize(k, 16, 1, 1), "gs");
        ze_group_count_t gc{1, 1, 1};
        check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(D.list), "close");
        check(zeCommandQueueExecuteCommandLists(D.queue, 1, &D.list, nullptr), "exec");
        check(zeCommandQueueSynchronize(D.queue, UINT64_MAX), "sync");
        check(zeCommandListReset(D.list), "reset");
        std::printf("x_info local=16: sub_group_size=%d num_sub_groups=%d enqueued=%d\n",
                    out[0], out[1], out[2]);
        zeKernelDestroy(k);
    }

    std::printf("\n---- SG8: XeHP int/int8 overloads (the usable DG2 path) ----\n");
    const bool b_sg8 = probe_m1(D, m, "x_bf16_m1_sg8", 8, bf16_bits, "bf16");
    const bool f_sg8 = probe_m1(D, m, "x_f16_m1_sg8", 8, f16_bits, "fp16");
    const bool bm8_sg8 = probe_m8(D, m, "x_bf16_m8_sg8", 8, bf16_bits, "bf16");
    const bool fm8_sg8 = probe_m8(D, m, "x_f16_m8_sg8", 8, f16_bits, "fp16");
    const bool i8_sg8 = probe_i8(D, m, "x_i8_m8_sg8", 8);

    std::printf("\n---- SG16: same overloads inside reqd_sub_group_size(16) ----\n");
    const bool b_sg16 = probe_m1(D, m, "x_bf16_m1_sg16", 16, bf16_bits, "bf16");
    const bool f_sg16 = probe_m1(D, m, "x_f16_m1_sg16", 16, f16_bits, "fp16");
    const bool bm8_sg16 = probe_m8(D, m, "x_bf16_m8_sg16", 16, bf16_bits, "bf16");
    const bool fm8_sg16 = probe_m8(D, m, "x_f16_m8_sg16", 16, f16_bits, "fp16");
    const bool i8_sg16 = probe_i8(D, m, "x_i8_m8_sg16", 16);

    std::printf("\n==== SUMMARY ====\n");
    std::printf("  SG8  bf16 M=1 %s | fp16 M=1 %s | bf16 M=8 %s | fp16 M=8 %s | int8 k32 %s\n",
                b_sg8 ? "PASS" : "FAIL", f_sg8 ? "PASS" : "FAIL",
                bm8_sg8 ? "PASS" : "FAIL", fm8_sg8 ? "PASS" : "FAIL", i8_sg8 ? "PASS" : "FAIL");
    std::printf("  SG16 bf16 M=1 %s | fp16 M=1 %s | bf16 M=8 %s | fp16 M=8 %s | int8 k32 %s\n",
                b_sg16 ? "PASS" : "FAIL", f_sg16 ? "PASS" : "FAIL",
                bm8_sg16 ? "PASS" : "FAIL", fm8_sg16 ? "PASS" : "FAIL", i8_sg16 ? "PASS" : "FAIL");
    std::printf("SG8 failures: %d (must be 0), SG16 failures: %d (known IGC 2.28.4 defect)\n",
                g_sg8_failures, g_sg16_failures);
    return g_sg8_failures ? 1 : 0;
}
