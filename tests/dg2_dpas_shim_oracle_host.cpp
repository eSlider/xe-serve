// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Host side of the DG2 SG16 DPAS FMA-emulation shim oracle
// (tests/dg2_dpas_shim_oracle.cl). A770M (pci 0x5690) only, Docker only.
//
// Verifies every shim shape against a CPU model of the full GEMM with the
// operand/result layout documented in kernels/dg2_dpas.h:
//   16-bit (bf16/fp16) M=1/4/8, N=16, K=16
//   int8 M=8, N=16, K=32
// Two data sets per shape: exact small integers (bit-exact comparison,
// proves the layout and accumulate) and random finite 16-bit values
// (relative-tolerance comparison, exercises fp16/bf16 conversion).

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

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t s = 0u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; ++s; }
            out = sign | ((113u - s) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

using BitsFn = uint16_t (*)(float);
using DecFn = float (*)(uint16_t);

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
             const void* A, const void* B, const void* C0, const void* C) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), name);
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &A), "arg0");
        check(zeKernelSetArgumentValue(k, 1, sizeof(void*), &B), "arg1");
        check(zeKernelSetArgumentValue(k, 2, sizeof(void*), &C0), "arg2");
        check(zeKernelSetArgumentValue(k, 3, sizeof(void*), &C), "arg3");
        check(zeKernelSetGroupSize(k, 16, 1, 1), "group size");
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

int g_failures = 0;

uint32_t g_rng = 0x12345678u;
uint32_t rnd32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

bool probe_16(Dev& D, ze_module_handle_t m, const char* name,
              int M, BitsFn pack, DecFn decode, const char* label,
              uint16_t exp_mask, uint16_t exp_full) {
    bool ok = true;
    for (int pass = 0; pass < 2; ++pass) {
        const bool exact = (pass == 0);
        std::vector<std::vector<uint16_t>> A(M, std::vector<uint16_t>(16));
        std::vector<std::vector<uint16_t>> B(16, std::vector<uint16_t>(16));
        std::vector<std::vector<float>> C0(M, std::vector<float>(16));
        if (exact) {
            for (int r = 0; r < M; ++r)
                for (int k = 0; k < 16; ++k) {
                    const int v = ((r * 3 + k * 5 + 1) % 7) - 3;
                    A[r][k] = pack((float)v);
                }
            for (int k = 0; k < 16; ++k)
                for (int c = 0; c < 16; ++c) {
                    const int v = ((c * 5 + k * 2 + 2) % 5) - 2;
                    B[k][c] = pack((float)v);
                }
            for (int r = 0; r < M; ++r)
                for (int c = 0; c < 16; ++c)
                    C0[r][c] = (float)(((r + c * 3) % 5) - 2);
        } else {
            for (int r = 0; r < M; ++r)
                for (int k = 0; k < 16; ++k) {
                    uint16_t bits;
                    do { bits = (uint16_t)rnd32(); } while ((bits & exp_mask) == exp_full ||
                        (exp_mask == 0x7F80u && (((bits >> 7) & 0xFFu) < 120u || ((bits >> 7) & 0xFFu) > 135u)));
                    A[r][k] = bits;
                }
            for (int k = 0; k < 16; ++k)
                for (int c = 0; c < 16; ++c) {
                    uint16_t bits;
                    do { bits = (uint16_t)rnd32(); } while ((bits & exp_mask) == exp_full ||
                        (exp_mask == 0x7F80u && (((bits >> 7) & 0xFFu) < 120u || ((bits >> 7) & 0xFFu) > 135u)));
                    B[k][c] = bits;
                }
            for (int r = 0; r < M; ++r)
                for (int c = 0; c < 16; ++c)
                    C0[r][c] = 0.0f;
        }

        std::vector<uint16_t> Adev(16 * M);
        for (int l = 0; l < 16; ++l)
            for (int r = 0; r < M; ++r) Adev[l * M + r] = A[r][l];
        std::vector<uint32_t> Bdev(16 * 8);
        for (int c = 0; c < 16; ++c)
            for (int w = 0; w < 8; ++w)
                Bdev[c * 8 + w] = (uint32_t)B[2 * w][c] | ((uint32_t)B[2 * w + 1][c] << 16);
        std::vector<float> C0dev(16 * M);
        for (int l = 0; l < 16; ++l)
            for (int r = 0; r < M; ++r) C0dev[l * M + r] = C0[r][l];

        void* pA = D.alloc(Adev.size() * 2); std::memcpy(pA, Adev.data(), Adev.size() * 2);
        void* pB = D.alloc(Bdev.size() * 4); std::memcpy(pB, Bdev.data(), Bdev.size() * 4);
        void* pC0 = D.alloc(C0dev.size() * 4); std::memcpy(pC0, C0dev.data(), C0dev.size() * 4);
        void* pC = D.alloc(16 * M * 4);
        D.run(m, name, pA, pB, pC0, pC);
        std::vector<float> got(16 * M);
        std::memcpy(got.data(), pC, got.size() * 4);
        zeMemFree(D.ctx, pA); zeMemFree(D.ctx, pB);
        zeMemFree(D.ctx, pC0); zeMemFree(D.ctx, pC);

        int bad = 0;
        for (int l = 0; l < 16; ++l)
            for (int r = 0; r < M; ++r) {
                double ref = (double)C0[r][l];
                double sum_abs = 0.0;
                for (int k = 0; k < 16; ++k) {
                    const double a = (double)decode(A[r][k]);
                    const double b = (double)decode(B[k][l]);
                    ref += a * b;
                    sum_abs += std::fabs(a * b);
                }
                const float g = got[l * M + r];
                bool good;
                if (exact) {
                    good = (g == (float)ref);
                } else {
                    const double tol = 2e-5 * (1.0 + sum_abs + std::fabs(ref));
                    good = std::isfinite(g) && std::fabs((double)g - ref) <= tol;
                }
                if (!good) {
                    if (bad == 0)
                        std::printf("  %s pass=%d first diff lane %d slot %d: exp %.7g got %.7g\n",
                                    name, pass, l, r, (float)ref, g);
                    ++bad;
                }
            }
        if (bad) ok = false;
        std::printf("  %-10s M=%d %-12s: %s (%d/%d slots wrong)\n",
                    label, M, exact ? "exact-layout" : "random-bits",
                    bad ? "FAIL" : "PASS", bad, 16 * M);
    }
    if (!ok) ++g_failures;
    return ok;
}

bool probe_i8(Dev& D, ze_module_handle_t m) {
    const int M = 8;
    bool ok = true;
    for (int pass = 0; pass < 2; ++pass) {
        const bool exact = (pass == 0);
        int A[M][32], B[32][16], C0[M][16];
        for (int r = 0; r < M; ++r)
            for (int k = 0; k < 32; ++k)
                A[r][k] = exact ? (((r * 7 + k * 3) % 9) - 4) : ((int)(rnd32() % 17) - 8);
        for (int k = 0; k < 32; ++k)
            for (int c = 0; c < 16; ++c)
                B[k][c] = exact ? (((c * 5 + k * 2) % 7) - 3) : ((int)(rnd32() % 17) - 8);
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < 16; ++c)
                C0[r][c] = exact ? (((r * 3 + c) % 5) - 2) : ((int)(rnd32() % 9) - 4);

        std::vector<uint16_t> Adev(16 * 8);
        for (int l = 0; l < 16; ++l)
            for (int r = 0; r < 8; ++r)
                Adev[l * 8 + r] = (uint16_t)((uint8_t)A[r][2 * l] |
                                             ((uint16_t)(uint8_t)A[r][2 * l + 1] << 8));
        std::vector<int32_t> Bdev(16 * 8);
        for (int c = 0; c < 16; ++c)
            for (int w = 0; w < 8; ++w)
                Bdev[c * 8 + w] = pack_i8(B[4 * w][c], B[4 * w + 1][c],
                                          B[4 * w + 2][c], B[4 * w + 3][c]);
        std::vector<int32_t> C0dev(16 * 8);
        for (int l = 0; l < 16; ++l)
            for (int r = 0; r < 8; ++r) C0dev[l * 8 + r] = C0[r][l];

        void* pA = D.alloc(Adev.size() * 2); std::memcpy(pA, Adev.data(), Adev.size() * 2);
        void* pB = D.alloc(Bdev.size() * 4); std::memcpy(pB, Bdev.data(), Bdev.size() * 4);
        void* pC0 = D.alloc(C0dev.size() * 4); std::memcpy(pC0, C0dev.data(), C0dev.size() * 4);
        void* pC = D.alloc(16 * 8 * 4);
        D.run(m, "s_i8_m8", pA, pB, pC0, pC);
        std::vector<int32_t> got(16 * 8);
        std::memcpy(got.data(), pC, got.size() * 4);
        zeMemFree(D.ctx, pA); zeMemFree(D.ctx, pB);
        zeMemFree(D.ctx, pC0); zeMemFree(D.ctx, pC);

        int bad = 0;
        for (int l = 0; l < 16; ++l)
            for (int r = 0; r < 8; ++r) {
                int ref = C0[r][l];
                for (int k = 0; k < 32; ++k) ref += A[r][k] * B[k][l];
                if (got[l * 8 + r] != ref) {
                    if (bad == 0)
                        std::printf("  s_i8_m8 pass=%d first diff lane %d slot %d: exp %d got %d\n",
                                    pass, l, r, ref, got[l * 8 + r]);
                    ++bad;
                }
            }
        if (bad) ok = false;
        std::printf("  %-10s M=8 %-12s: %s (%d/%d slots wrong)\n",
                    "int8 k32", exact ? "exact-layout" : "random-bits",
                    bad ? "FAIL" : "PASS", bad, 16 * 8);
    }
    if (!ok) ++g_failures;
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <shim_oracle.spv>\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    ze_module_handle_t m = D.module(argv[1]);

    {
        int* out = static_cast<int*>(D.alloc(16 * 5 * sizeof(int)));
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "s_info";
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), "s_info");
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &out), "arg");
        check(zeKernelSetGroupSize(k, 16, 1, 1), "gs");
        ze_group_count_t gc{1, 1, 1};
        check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(D.list), "close");
        check(zeCommandQueueExecuteCommandLists(D.queue, 1, &D.list, nullptr), "exec");
        check(zeCommandQueueSynchronize(D.queue, UINT64_MAX), "sync");
        check(zeCommandListReset(D.list), "reset");
        std::printf("s_info local=16: sub_group_size=%d num_sub_groups=%d enqueued=%d\n",
                    out[0], out[1], out[2]);
        if (out[0] != 16) {
            std::printf("FATAL sub-group size is not 16\n");
            return 1;
        }
        zeKernelDestroy(k);
    }

    std::printf("\n---- SG16 DPAS FMA shim oracle ----\n");
    probe_16(D, m, "s_bf16_m1", 1, bf16_bits, bf16_to_f32, "bf16", 0x7F80u, 0x7F80u);
    probe_16(D, m, "s_bf16_m4", 4, bf16_bits, bf16_to_f32, "bf16", 0x7F80u, 0x7F80u);
    probe_16(D, m, "s_bf16_m8", 8, bf16_bits, bf16_to_f32, "bf16", 0x7F80u, 0x7F80u);
    probe_16(D, m, "s_f16_m1",  1, f16_bits,  f16_to_f32,  "fp16", 0x7C00u, 0x7C00u);
    probe_16(D, m, "s_f16_m4",  4, f16_bits,  f16_to_f32,  "fp16", 0x7C00u, 0x7C00u);
    probe_16(D, m, "s_f16_m8",  8, f16_bits,  f16_to_f32,  "fp16", 0x7C00u, 0x7C00u);
    probe_i8(D, m);

    std::printf("\n==== SUMMARY ====\n");
    std::printf("shim failures: %d (must be 0)\n", g_failures);
    return g_failures ? 1 : 0;
}
