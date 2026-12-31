// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the DG2 SG8 native XeHP int8 DPAS XeBit3 dense kernels
// (kernels/xebit3_kernels.cl, built for acm_g10 / pci 0x5690).
//
// Every case generates arbitrary packed XeBit3 weights (q_pack uint words +
// 4-bit u_pack nibbles), an int8 activation matrix and float scales, runs the
// real engine kernel through Level Zero on the Arc A770/A770M and compares the
// bf16 output with a CPU model of:
//   unpack_k32_xebit3_s8 -> integer GEMM (SG8 DPAS C layout) -> float epilogue.
// It covers all six small/tall kernel names, the sk8_wgn1 variants, the
// 256Mx256N kernel (lx=256 and lx=512), dump_i32==2 digit recombination, N and
// M tails, K % 128 == 64 tails, the 8-lane SG8 geometry and actual-model-sized
// shapes. Docker only, discrete card only.
//
// Exit 0 = every case passed.

#include <level_zero/ze_api.h>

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

uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
uint32_t rnd() {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 2685821657736338717ULL) >> 32);
}
float rnd_unit() { return (float)(rnd() & 0xFFFFFFu) / (float)0x1000000u; }

// CPU mirror of unpack_k32_xebit3_s8() in kernels/xebit3_kernels.cl.
uint32_t swar_unpack4_x3(uint32_t nib4, uint32_t u, uint32_t y_lo, uint32_t y_inv) {
    const uint32_t prod = nib4 * u;
    return ((prod | 0x80808080u) - y_lo) ^ ((prod ^ y_inv) & 0x80808080u);
}
uint32_t pack4_3b(uint32_t lo8, uint32_t hi4) {
    return ((((lo8 & 0x33u) * 0x00001001u) & 0x00030003u) |
            (((lo8 & 0xCCu) * 0x00040040u) & 0x03000300u) |
            ((hi4 * 0x00810204u) & 0x04040404u));
}
void unpack_k32_x3_cpu(uint32_t lo0, uint32_t lo1, uint32_t hi,
                       uint32_t u0, uint32_t u1, uint32_t out[8]) {
    const uint32_t y0_lo  = ((4u * u0) & 0x7Fu) * 0x01010101u;
    const uint32_t y0_inv = (~(4u * u0)) * 0x01010101u;
    const uint32_t y1_lo  = ((4u * u1) & 0x7Fu) * 0x01010101u;
    const uint32_t y1_inv = (~(4u * u1)) * 0x01010101u;
    out[0] = swar_unpack4_x3(pack4_3b( lo0        & 0xFFu,  hi        & 0xFu), u0, y0_lo, y0_inv);
    out[1] = swar_unpack4_x3(pack4_3b((lo0 >>  8) & 0xFFu, (hi >>  4) & 0xFu), u0, y0_lo, y0_inv);
    out[2] = swar_unpack4_x3(pack4_3b((lo0 >> 16) & 0xFFu, (hi >>  8) & 0xFu), u0, y0_lo, y0_inv);
    out[3] = swar_unpack4_x3(pack4_3b((lo0 >> 24) & 0xFFu, (hi >> 12) & 0xFu), u0, y0_lo, y0_inv);
    out[4] = swar_unpack4_x3(pack4_3b( lo1        & 0xFFu, (hi >> 16) & 0xFu), u1, y1_lo, y1_inv);
    out[5] = swar_unpack4_x3(pack4_3b((lo1 >>  8) & 0xFFu, (hi >> 20) & 0xFu), u1, y1_lo, y1_inv);
    out[6] = swar_unpack4_x3(pack4_3b((lo1 >> 16) & 0xFFu, (hi >> 24) & 0xFu), u1, y1_lo, y1_inv);
    out[7] = swar_unpack4_x3(pack4_3b((lo1 >> 24) & 0xFFu, (hi >> 28) & 0xFu), u1, y1_lo, y1_inv);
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

    void* alloc(size_t bytes) {
        ze_host_mem_alloc_desc_t hd{};
        hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        void* p = nullptr;
        check(zeMemAllocHost(ctx, &hd, bytes ? bytes : 64, 64, &p), "alloc");
        std::memset(p, 0, bytes);
        return p;
    }

    void launch_std(ze_module_handle_t m, const char* name, uint32_t lx, uint32_t gx, uint32_t gy,
                    void* A_i8, void* W, void* U, void* Sx, void* D_row, void* Bias,
                    void* C_bf16, void* C_i32, int M, int N, int K, int dump) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), name);
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &A_i8), "arg0");
        check(zeKernelSetArgumentValue(k, 1, sizeof(void*), &W), "arg1");
        check(zeKernelSetArgumentValue(k, 2, sizeof(void*), &U), "arg2");
        check(zeKernelSetArgumentValue(k, 3, sizeof(void*), &Sx), "arg3");
        check(zeKernelSetArgumentValue(k, 4, sizeof(void*), &D_row), "arg4");
        check(zeKernelSetArgumentValue(k, 5, sizeof(void*), &Bias), "arg5");
        check(zeKernelSetArgumentValue(k, 6, sizeof(void*), &C_bf16), "arg6");
        check(zeKernelSetArgumentValue(k, 7, sizeof(void*), &C_i32), "arg7");
        check(zeKernelSetArgumentValue(k, 8, sizeof(int), &M), "arg8");
        check(zeKernelSetArgumentValue(k, 9, sizeof(int), &N), "arg9");
        check(zeKernelSetArgumentValue(k, 10, sizeof(int), &K), "arg10");
        check(zeKernelSetArgumentValue(k, 11, sizeof(int), &dump), "arg11");
        check(zeKernelSetGroupSize(k, lx, 1, 1), "group size");
        ze_group_count_t gc{gx, gy, 1};
        check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
        zeKernelDestroy(k);
    }

    double batch_std(ze_module_handle_t m, const char* name, uint32_t lx, uint32_t gx, uint32_t gy,
                     void* A_i8, void* W, void* U, void* Sx, void* D_row, void* Bias,
                     void* C_bf16, void* C_i32, int M, int N, int K, int reps) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), name);
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &A_i8), "arg0");
        check(zeKernelSetArgumentValue(k, 1, sizeof(void*), &W), "arg1");
        check(zeKernelSetArgumentValue(k, 2, sizeof(void*), &U), "arg2");
        check(zeKernelSetArgumentValue(k, 3, sizeof(void*), &Sx), "arg3");
        check(zeKernelSetArgumentValue(k, 4, sizeof(void*), &D_row), "arg4");
        check(zeKernelSetArgumentValue(k, 5, sizeof(void*), &Bias), "arg5");
        check(zeKernelSetArgumentValue(k, 6, sizeof(void*), &C_bf16), "arg6");
        check(zeKernelSetArgumentValue(k, 7, sizeof(void*), &C_i32), "arg7");
        check(zeKernelSetArgumentValue(k, 8, sizeof(int), &M), "arg8");
        check(zeKernelSetArgumentValue(k, 9, sizeof(int), &N), "arg9");
        check(zeKernelSetArgumentValue(k, 10, sizeof(int), &K), "arg10");
        int dump = 0;
        check(zeKernelSetArgumentValue(k, 11, sizeof(int), &dump), "arg11");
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
        zeKernelDestroy(k);
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    }

    double batch_m256(ze_module_handle_t m, uint32_t lx, uint32_t gx, uint32_t gy,
                      void* A_i8, void* W, void* U, void* Sx, void* D_row, void* Bias,
                      void* C_bf16, int M, int N, int K, int reps) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "xebit3_dpas_m256_n256";
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), "m256");
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &A_i8), "arg0");
        check(zeKernelSetArgumentValue(k, 1, sizeof(void*), &W), "arg1");
        check(zeKernelSetArgumentValue(k, 2, sizeof(void*), &U), "arg2");
        check(zeKernelSetArgumentValue(k, 3, sizeof(void*), &Sx), "arg3");
        check(zeKernelSetArgumentValue(k, 4, sizeof(void*), &D_row), "arg4");
        check(zeKernelSetArgumentValue(k, 5, sizeof(void*), &Bias), "arg5");
        check(zeKernelSetArgumentValue(k, 6, sizeof(void*), &C_bf16), "arg6");
        check(zeKernelSetArgumentValue(k, 7, sizeof(int), &M), "arg7");
        check(zeKernelSetArgumentValue(k, 8, sizeof(int), &N), "arg8");
        check(zeKernelSetArgumentValue(k, 9, sizeof(int), &K), "arg9");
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
        zeKernelDestroy(k);
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    }

    void launch_m256(ze_module_handle_t m, uint32_t lx, uint32_t gx, uint32_t gy,
                     void* A_i8, void* W, void* U, void* Sx, void* D_row, void* Bias,
                     void* C_bf16, int M, int N, int K) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "xebit3_dpas_m256_n256";
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), "m256");
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &A_i8), "arg0");
        check(zeKernelSetArgumentValue(k, 1, sizeof(void*), &W), "arg1");
        check(zeKernelSetArgumentValue(k, 2, sizeof(void*), &U), "arg2");
        check(zeKernelSetArgumentValue(k, 3, sizeof(void*), &Sx), "arg3");
        check(zeKernelSetArgumentValue(k, 4, sizeof(void*), &D_row), "arg4");
        check(zeKernelSetArgumentValue(k, 5, sizeof(void*), &Bias), "arg5");
        check(zeKernelSetArgumentValue(k, 6, sizeof(void*), &C_bf16), "arg6");
        check(zeKernelSetArgumentValue(k, 7, sizeof(int), &M), "arg7");
        check(zeKernelSetArgumentValue(k, 8, sizeof(int), &N), "arg8");
        check(zeKernelSetArgumentValue(k, 9, sizeof(int), &K), "arg9");
        check(zeKernelSetGroupSize(k, lx, 1, 1), "group size");
        ze_group_count_t gc{gx, gy, 1};
        check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
        zeKernelDestroy(k);
    }
};

struct Shape {
    const char* kernel;
    int M;       // rows seen by the kernel (2 * M_orig for dump_i32 == 2)
    int M_orig;  // output rows
    int N, K;
    int dump;
    bool use_bias;
};

// Geometry matching src/qwen4_model.cpp launch_linear bits==3 DG2 branch.
void geometry(const Shape& s, uint32_t& lx, uint32_t& gx, uint32_t& gy) {
    const std::string k = s.kernel;
    if (k == "xebit3_dpas_m256_n256") {
        gx = (uint32_t)((s.N + 255) / 256);
        const bool use_l512 = (s.M >= 256) && (gx * (uint32_t)((s.M + 255) / 256) >= 32u);
        lx = use_l512 ? 512u : 256u;
        const int m_tile = use_l512 ? 256 : 128;
        gy = (uint32_t)((s.M + m_tile - 1) / m_tile);
        return;
    }
    int sg_m = 8;
    int tile_n = 32;
    lx = 64;
    if (k.find("_sk8_wgn1") != std::string::npos) {
        tile_n = 16;
        if (k.find("m8_") != std::string::npos) sg_m = 8;
        else if (k.find("m16_") != std::string::npos) sg_m = 16;
        else sg_m = 32;
    } else if (k.find("m8_") != std::string::npos) {
        sg_m = 8;
    } else if (k.find("m16_") != std::string::npos) {
        sg_m = 16;
    } else if (k.find("m32_") != std::string::npos) {
        sg_m = 32;
    } else if (k.find("m64_") != std::string::npos) {
        sg_m = 64;
        lx = 64;
    } else {
        sg_m = 128;
        lx = 32;
    }
    gx = (uint32_t)((s.N + tile_n - 1) / tile_n);
    gy = (uint32_t)((s.M + sg_m - 1) / sg_m);
}

void bf16_to_f32_bits(uint16_t h, float& f) {
    const uint32_t u = (uint32_t)h << 16;
    std::memcpy(&f, &u, 4);
}

bool run_case(Dev& D, ze_module_handle_t mod, const Shape& s, bool verbose) {
    const int M = s.M, Mo = s.M_orig, N = s.N, K = s.K;
    const int q_rows = 3 * (K / 32);
    const int u_rows = K / 64;
    const size_t a_bytes = (size_t)M * K;
    const size_t w_bytes = (size_t)q_rows * N * 4;
    const size_t u_bytes = (size_t)u_rows * N * 2;
    std::vector<int8_t> A(a_bytes);
    std::vector<uint32_t> W((size_t)q_rows * N);
    std::vector<uint16_t> U((size_t)u_rows * N);
    std::vector<float> Sx((size_t)Mo), Drow((size_t)N), Bias((size_t)N);
    for (size_t i = 0; i < A.size(); ++i) A[i] = (int8_t)((int)(rnd() % 33) - 16);
    for (size_t i = 0; i < W.size(); ++i) W[i] = rnd();
    for (size_t i = 0; i < U.size(); ++i) {
        const uint32_t u0 = rnd() & 0xFu, u1 = rnd() & 0xFu, u2 = rnd() & 0xFu, u3 = rnd() & 0xFu;
        U[i] = (uint16_t)(u0 | (u1 << 4) | (u2 << 8) | (u3 << 12));
    }
    for (size_t i = 0; i < Sx.size(); ++i) Sx[i] = 5e-4f + 1e-3f * rnd_unit();
    for (size_t i = 0; i < Drow.size(); ++i) Drow[i] = -0.5f + rnd_unit();
    for (size_t i = 0; i < Bias.size(); ++i) Bias[i] = -0.25f + 0.5f * rnd_unit();

    // CPU reference: unpack B[k, c], integer GEMM on int8 rows/cols, bf16 epilogue.
    std::vector<int8_t> B((size_t)K * N);
    for (int kb = 0; kb < K / 32; ++kb) {
        const size_t wr = (size_t)kb * 3 * N;
        const size_t ur = (size_t)(kb >> 1) * N;
        const bool hi_half = (kb & 1) != 0;
        for (int c = 0; c < N; ++c) {
            const uint32_t lo0 = W[wr + c];
            const uint32_t lo1 = W[wr + N + c];
            const uint32_t hi = W[wr + 2 * (size_t)N + c];
            const uint32_t u4 = U[ur + c];
            const uint32_t u0 = ((hi_half ? (u4 >> 8) : u4) & 0xFu) + 1u;
            const uint32_t u1 = ((hi_half ? (u4 >> 12) : (u4 >> 4)) & 0xFu) + 1u;
            uint32_t words[8];
            unpack_k32_x3_cpu(lo0, lo1, hi, u0, u1, words);
            for (int w = 0; w < 8; ++w)
                for (int b = 0; b < 4; ++b)
                    B[(size_t)(kb * 32 + 4 * w + b) * N + c] =
                        (int8_t)((words[w] >> (8 * b)) & 0xFFu);
        }
    }
    std::vector<int32_t> acc((size_t)M * N, 0);
    for (int m = 0; m < M; ++m) {
        int32_t* am = acc.data() + (size_t)m * N;
        const int8_t* arow = A.data() + (size_t)m * K;
        for (int k = 0; k < K; ++k) {
            const int a = arow[k];
            if (a == 0) continue;
            const int8_t* brow = B.data() + (size_t)k * N;
            for (int c = 0; c < N; ++c) am[c] += a * (int)brow[c];
        }
    }
    std::vector<float> ref((size_t)Mo * N);
    if (s.dump == 2) {
        for (int r = 0; r < Mo; ++r) {
            for (int c = 0; c < N; ++c) {
                const int32_t shi = acc[(size_t)(2 * r) * N + c];
                const int32_t slo = acc[(size_t)(2 * r + 1) * N + c];
                const long comb = ((long)shi << 8) + (long)slo;
                const float bc = s.use_bias ? Bias[c] : -0.0f;
                ref[(size_t)r * N + c] =
                    std::fma((float)comb, Sx[r] * Drow[c], bc);
            }
        }
    } else {
        for (int r = 0; r < Mo; ++r) {
            for (int c = 0; c < N; ++c) {
                const float bc = s.use_bias ? Bias[c] : 0.0f;
                const float fv = std::fma((float)acc[(size_t)r * N + c], Sx[r] * Drow[c], bc);
                ref[(size_t)r * N + c] = fv;
            }
        }
    }

    void* pA = D.alloc(a_bytes);
    void* pW = D.alloc(w_bytes);
    void* pU = D.alloc(u_bytes);
    void* pSx = D.alloc((size_t)Mo * 4);
    void* pD = D.alloc((size_t)N * 4);
    void* pB = D.alloc((size_t)N * 4);
    void* pC = D.alloc((size_t)Mo * N * 2);
    void* pCi = D.alloc(64);
    std::memcpy(pA, A.data(), a_bytes);
    std::memcpy(pW, W.data(), w_bytes);
    std::memcpy(pU, U.data(), u_bytes);
    std::memcpy(pSx, Sx.data(), (size_t)Mo * 4);
    std::memcpy(pD, Drow.data(), (size_t)N * 4);
    std::memcpy(pB, Bias.data(), (size_t)N * 4);

    uint32_t lx = 0, gx = 0, gy = 0;
    geometry(s, lx, gx, gy);
    const auto t0 = std::chrono::steady_clock::now();
    if (std::string(s.kernel) == "xebit3_dpas_m256_n256") {
        D.launch_m256(mod, lx, gx, gy, pA, pW, pU, pSx, pD, s.use_bias ? pB : nullptr, pC, M, N, K);
    } else {
        D.launch_std(mod, s.kernel, lx, gx, gy, pA, pW, pU, pSx, pD, s.use_bias ? pB : nullptr,
                     pC, pCi, M, N, K, s.dump);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::vector<uint16_t> got((size_t)Mo * N);
    std::memcpy(got.data(), pC, got.size() * 2);

    int bad = 0, exact = 0, nonfinite = 0;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = 0.0f;
        bf16_to_f32_bits(got[i], g);
        const float r = ref[i];
        if (!std::isfinite(g)) {
            ++nonfinite;
            if (nonfinite <= 3) std::printf("  nonfinite at %zu: got bits=0x%04x ref=%g\n", i, got[i], r);
            continue;
        }
        const double ad = std::fabs((double)g - (double)r);
        const double denom = std::fmax((double)std::fabs(r), 1.0);
        const double rd = ad / denom;
        if (ad > max_abs) max_abs = ad;
        if (rd > max_rel) max_rel = rd;
        uint32_t ub;
        std::memcpy(&ub, &r, 4);
        uint32_t lsb = (ub >> 16) & 1u;
        ub += 0x7FFFu + lsb;
        const uint16_t rb = (uint16_t)(ub >> 16);
        if (got[i] == rb) ++exact;
        if (ad > 0.02 * denom + 1e-3) {
            if (bad < 3) std::printf("  mismatch at row=%zu col=%zu exp=%g bits=0x%04x got=%g bits=0x%04x\n",
                                     i / (size_t)N, i % (size_t)N, r, rb, g, got[i]);
            ++bad;
        }
    }
    const bool ok = (bad == 0 && nonfinite == 0);
    if (verbose || !ok) {
        std::printf("  %-30s M=%3d(Mo=%3d) N=%4d K=%4d dump=%d bias=%d lx=%3u g=%3ux%-3u "
                    "exact=%zu/%zu max_abs=%.3g max_rel=%.3g bad=%d ms=%.3f  %s\n",
                    s.kernel, M, Mo, N, K, s.dump, (int)s.use_bias, lx, gx, gy,
                    (size_t)exact, got.size(), max_abs, max_rel, bad + nonfinite, ms,
                    ok ? "PASS" : "FAIL");
    }
    zeMemFree(D.ctx, pA); zeMemFree(D.ctx, pW); zeMemFree(D.ctx, pU);
    zeMemFree(D.ctx, pSx); zeMemFree(D.ctx, pD); zeMemFree(D.ctx, pB);
    zeMemFree(D.ctx, pC); zeMemFree(D.ctx, pCi);
    return ok;
}

bool bench_case(Dev& D, ze_module_handle_t mod, const char* kernel, int M, int N, int K, int reps) {
    const int q_rows = 3 * (K / 32), u_rows = K / 64;
    Shape s{kernel, M, M, N, K, 0, true};
    uint32_t lx = 0, gx = 0, gy = 0;
    geometry(s, lx, gx, gy);
    std::vector<int8_t> A((size_t)M * K);
    std::vector<uint32_t> W((size_t)q_rows * N);
    std::vector<uint16_t> U((size_t)u_rows * N);
    std::vector<float> Sx((size_t)M), Drow((size_t)N), Bias((size_t)N);
    for (size_t i = 0; i < A.size(); ++i) A[i] = (int8_t)((int)(rnd() % 33) - 16);
    for (size_t i = 0; i < W.size(); ++i) W[i] = rnd();
    for (size_t i = 0; i < U.size(); ++i) U[i] = (uint16_t)(rnd() & 0xFFFFu);
    for (size_t i = 0; i < Sx.size(); ++i) Sx[i] = 1e-3f;
    for (size_t i = 0; i < Drow.size(); ++i) Drow[i] = 0.25f;
    for (size_t i = 0; i < Bias.size(); ++i) Bias[i] = 0.0f;
    void* pA = D.alloc((size_t)M * K);
    void* pW = D.alloc(W.size() * 4);
    void* pU = D.alloc(U.size() * 2);
    void* pSx = D.alloc((size_t)M * 4);
    void* pD = D.alloc((size_t)N * 4);
    void* pB = D.alloc((size_t)N * 4);
    void* pC = D.alloc((size_t)M * N * 2);
    void* pCi = D.alloc(64);
    std::memcpy(pA, A.data(), A.size());
    std::memcpy(pW, W.data(), W.size() * 4);
    std::memcpy(pU, U.data(), U.size() * 2);
    std::memcpy(pSx, Sx.data(), Sx.size() * 4);
    std::memcpy(pD, Drow.data(), Drow.size() * 4);
    std::memcpy(pB, Bias.data(), Bias.size() * 4);
    // Warm up once, then time a command-list batch of synchronous kernel executions.
    if (std::string(kernel) == "xebit3_dpas_m256_n256")
        D.launch_m256(mod, lx, gx, gy, pA, pW, pU, pSx, pD, pB, pC, M, N, K);
    else
        D.launch_std(mod, kernel, lx, gx, gy, pA, pW, pU, pSx, pD, pB, pC, pCi, M, N, K, 0);
    const double ms = (std::string(kernel) == "xebit3_dpas_m256_n256")
        ? D.batch_m256(mod, lx, gx, gy, pA, pW, pU, pSx, pD, pB, pC, M, N, K, reps)
        : D.batch_std(mod, kernel, lx, gx, gy, pA, pW, pU, pSx, pD, pB, pC, pCi, M, N, K, reps);
    const double ops = 2.0 * (double)M * (double)N * (double)K;
    std::printf("bench %-26s M=%d N=%d K=%d lx=%u: %.3f ms/launch (%.1f GOPS int8-equiv)\n",
                kernel, M, N, K, lx, ms, ops / (ms * 1e6));
    zeMemFree(D.ctx, pA); zeMemFree(D.ctx, pW); zeMemFree(D.ctx, pU);
    zeMemFree(D.ctx, pSx); zeMemFree(D.ctx, pD); zeMemFree(D.ctx, pB);
    zeMemFree(D.ctx, pC); zeMemFree(D.ctx, pCi);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <xebit3_kernels.spv>\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    ze_module_handle_t mod = D.module(argv[1]);

    {
        uint32_t nk = 0;
        check(zeModuleGetKernelNames(mod, &nk, nullptr), "kernel names count");
        std::vector<const char*> names(nk);
        check(zeModuleGetKernelNames(mod, &nk, names.data()), "kernel names");
        std::printf("module kernels (%u):", nk);
        for (uint32_t i = 0; i < nk; ++i) std::printf(" %s", names[i]);
        std::printf("\n");
        const char* required[] = {
            "xebit3_dpas_m8_sk4", "xebit3_dpas_m16_sk4", "xebit3_dpas_m32_sk4",
            "xebit3_dpas_m64_n16_wg16", "xebit3_dpas_m128_n16_wg8", "xebit3_dpas_m128_n16",
            "xebit3_dpas_m256_n256", "xebit3_dpas_m8_sk8_wgn1", "xebit3_dpas_m16_sk8_wgn1",
            "xebit3_dpas_m32_sk8_wgn1", "xebit3_decode_fused_m1", "xebit3_decode_fused_had64_m1",
        };
        for (const char* req : required) {
            bool found = false;
            for (uint32_t i = 0; i < nk; ++i) if (!std::strcmp(names[i], req)) { found = true; break; }
            if (!found) { std::fprintf(stderr, "FAIL missing kernel %s\n", req); return 1; }
        }
    }

    const Shape cases[] = {
        // Small-M dump_i32==2 (W3A16 digit rows) + tails.
        {"xebit3_dpas_m8_sk4",       4,  2,   64, 128, 2, true},  // engine M=2
        {"xebit3_dpas_m8_sk4",       8,  4,  128, 128, 2, true},
        {"xebit3_dpas_m8_sk4",       6,  3,   33, 192, 2, false},
        {"xebit3_dpas_m16_sk4",     16,  8,   64, 192, 2, true},
        {"xebit3_dpas_m16_sk4",     10,  5,   17, 128, 2, false},
        {"xebit3_dpas_m16_sk4",     16, 16,   65, 192, 0, true},  // engine M=16 W3A8
        // sk8_wgn1 variants (qwen3 hybrid narrow-N path).
        {"xebit3_dpas_m8_sk8_wgn1",  8,  4,   32, 448, 2, true},
        {"xebit3_dpas_m16_sk8_wgn1",16,  8,   17, 512, 2, false},
        {"xebit3_dpas_m32_sk8_wgn1",32, 32,   48, 512, 0, true},
        // Small-M normal W3A8 + model-like and tail shapes.
        {"xebit3_dpas_m32_sk4",     29, 29,   33, 192, 0, true},
        {"xebit3_dpas_m32_sk4",     29, 29, 1536, 5120, 0, true},
        // Tall M buckets with partial rows / N tail / K 64 tail.
        {"xebit3_dpas_m64_n16_wg16", 33, 33,  257, 192, 0, true},
        {"xebit3_dpas_m64_n16_wg16", 64, 64,  256, 128, 0, false},
        {"xebit3_dpas_m128_n16_wg8", 65, 65,  129, 192, 0, true},
        {"xebit3_dpas_m128_n16_wg8",128,128,  256, 128, 0, false},
        {"xebit3_dpas_m128_n16",     65, 65,  257, 192, 0, true},
        {"xebit3_dpas_m128_n16",    128,128,  256, 128, 0, false},
        // 256Mx256N at lx=256 (m_tile=128) and lx=512 (m_tile=256).
        {"xebit3_dpas_m256_n256",    65, 65,  257, 192, 0, true},
        {"xebit3_dpas_m256_n256",   128,128,  256, 128, 0, true},  // engine M=128
        {"xebit3_dpas_m256_n256",   129,129,  257, 192, 0, false},
        {"xebit3_dpas_m256_n256",   256,256,  256, 128, 0, true},
        {"xebit3_dpas_m256_n256",   256,256, 8192, 128, 0, true}, // lx=512 (gx*ceil(M/256)=32)
    };
    int fail = 0;
    std::printf("\n==== XeBit3 dense SG8 DPAS numeric oracle ====\n");
    for (const auto& s : cases) {
        if (!run_case(D, mod, s, true)) ++fail;
    }

    std::printf("\n==== DG2 SG8 XeBit3 dense kernel timing (synchronous launch) ====\n");
    bench_case(D, mod, "xebit3_dpas_m32_sk4", 29, 8192, 2048, 10);
    bench_case(D, mod, "xebit3_dpas_m32_sk4", 29, 1536, 5120, 10);
    bench_case(D, mod, "xebit3_dpas_m64_n16_wg16", 64, 2048, 5120, 10);
    bench_case(D, mod, "xebit3_dpas_m64_n16_wg16", 128, 2048, 5120, 10);
    bench_case(D, mod, "xebit3_dpas_m128_n16", 128, 2048, 5120, 10);
    bench_case(D, mod, "xebit3_dpas_m256_n256", 128, 2048, 5120, 10);
    bench_case(D, mod, "xebit3_dpas_m256_n256", 256, 2048, 5120, 10);

    std::printf("\n==== SUMMARY ====\n%d/%zu cases FAILED\n", fail, sizeof(cases) / sizeof(cases[0]));
    return fail ? 1 : 0;
}
