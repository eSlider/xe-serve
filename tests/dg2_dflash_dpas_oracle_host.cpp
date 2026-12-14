// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the DG2/Xe1 Qwen4 DFlash-2 kernels in kernels/qwen4_dflash2.cl
// (native SG8 XeHP int8/bf16 DPAS, built for acm_g10 / pci 0x5690).
//
// Covers:
//   - q4df_i8_dpas_m8_{nosplit,ks8,ks16} and q4df_i8_dpas_m16_{nosplit,ks8,ks16}
//     against an exact int32 + FP32-scale + RNE-BF16 CPU model, with N tails
//     and K split counts.
//   - q4df_i8_lm_head_inplace_{m8,m16} against the block-table CPU model
//     (target/copied blocks, tail V, float bit-exact logits).
//   - q4df_block_attn_xmx_bf16 (SG8 BF16 DPAS block attention, B <= 8) against
//     a full CPU causal/non-causal windowed attention reference after merging
//     split-KV partials (1..3 splits, ring wrap, block-only and context keys).
//
// Docker only, discrete A770/A770M (pci 0x5690) only. Exit 0 = every case passed.

#include <level_zero/ze_api.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_cases = 0;

void check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "FATAL %s ze_result_t=0x%08x\n", what, (unsigned)r);
        std::exit(2);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t float_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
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

    void* alloc(size_t bytes) {
        ze_host_mem_alloc_desc_t hd{};
        hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        void* p = nullptr;
        check(zeMemAllocHost(ctx, &hd, bytes ? bytes : 64, 64, &p), "alloc");
        std::memset(p, 0, bytes);
        return p;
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

    void run(ze_module_handle_t m, const char* name, uint32_t lx, uint32_t gx, uint32_t gy,
             const std::function<void(ze_kernel_handle_t)>& set_args) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), name);
        set_args(k);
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

void set_ptr(ze_kernel_handle_t k, uint32_t i, void* p) {
    check(zeKernelSetArgumentValue(k, i, sizeof(void*), &p), "arg ptr");
}
void set_i32(ze_kernel_handle_t k, uint32_t i, int v) {
    check(zeKernelSetArgumentValue(k, i, sizeof(v), &v), "arg i32");
}
void set_f32(ze_kernel_handle_t k, uint32_t i, float v) {
    check(zeKernelSetArgumentValue(k, i, sizeof(v), &v), "arg f32");
}

// ---------------------------------------------------------------------------
// INT8 VNNI projections
// ---------------------------------------------------------------------------

uint32_t pack4(const int8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

std::vector<uint32_t> pack_vnni(const std::vector<int8_t>& w, int N, int K) {
    std::vector<uint32_t> d((size_t)(N / 16) * (K / 32) * 128);
    for (int nb = 0; nb < N / 16; ++nb) {
        for (int kb = 0; kb < K / 32; ++kb) {
            uint32_t* out = d.data() + ((size_t)nb * (K / 32) + kb) * 128;
            for (int c = 0; c < 16; ++c) {
                const int8_t* row = w.data() + (size_t)(nb * 16 + c) * K + kb * 32;
                for (int r = 0; r < 8; ++r) out[r * 16 + c] = pack4(row + r * 4);
            }
        }
    }
    return d;
}

void test_projection(Dev& D, ze_module_handle_t m, const char* kname, int M, int N, int K) {
    ++g_cases;
    std::mt19937 rng(0x12340000u + (uint32_t)M * 131u + (uint32_t)N * 17u + (uint32_t)K);
    std::uniform_int_distribution<int> qi(-127, 127);
    std::uniform_real_distribution<float> sf(0.001f, 0.01f);
    std::vector<int8_t> X((size_t)M * K), Wrow((size_t)N * K);
    for (auto& v : X) v = (int8_t)qi(rng);
    for (auto& v : Wrow) v = (int8_t)qi(rng);
    std::vector<float> sx((size_t)M), sc((size_t)N);
    for (auto& v : sx) v = sf(rng);
    for (auto& v : sc) v = sf(rng);
    auto Wvnni = pack_vnni(Wrow, N, K);

    void* pX = D.alloc(X.size() * sizeof(int8_t));
    void* pSx = D.alloc(sx.size() * sizeof(float));
    void* pW = D.alloc(Wvnni.size() * sizeof(uint32_t));
    void* pSc = D.alloc(sc.size() * sizeof(float));
    void* pY = D.alloc((size_t)M * N * sizeof(uint16_t));
    std::memcpy(pX, X.data(), X.size());
    std::memcpy(pSx, sx.data(), sx.size() * sizeof(float));
    std::memcpy(pW, Wvnni.data(), Wvnni.size() * sizeof(uint32_t));
    std::memcpy(pSc, sc.data(), sc.size() * sizeof(float));
    std::memset(pY, 0xCD, (size_t)M * N * sizeof(uint16_t));

    const std::string kn(kname);
    uint32_t lx = 256, gx = 1;
    if (kn.find("nosplit") != std::string::npos) { lx = 128; gx = (uint32_t)((N + 127) / 128); }
    else if (kn.find("ks8") != std::string::npos) { lx = 256; gx = (uint32_t)((N + 31) / 32); }
    else { lx = 256; gx = (uint32_t)(N / 16); }

    D.run(m, kname, lx, gx, 1, [&](ze_kernel_handle_t k) {
        set_ptr(k, 0, pX); set_ptr(k, 1, pSx); set_ptr(k, 2, pW); set_ptr(k, 3, pSc); set_ptr(k, 4, pY);
        set_i32(k, 5, M); set_i32(k, 6, N); set_i32(k, 7, K);
    });

    const uint16_t* Y = static_cast<const uint16_t*>(pY);
    int bad = 0;
    float worst = 0.0f;
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
            int32_t s = 0;
            const int8_t* xr = X.data() + (size_t)r * K;
            const int8_t* wr = Wrow.data() + (size_t)c * K;
            for (int k = 0; k < K; ++k) s += (int32_t)xr[k] * (int32_t)wr[k];
            float v = (float)s;
            v = v * sx[(size_t)r];
            v = v * sc[(size_t)c];
            const uint16_t exp = f32_to_bf16(v);
            if (Y[(size_t)r * N + c] != exp) {
                if (bad < 4) {
                    std::printf("  mismatch %s M=%d N=%d K=%d r=%d c=%d exp=0x%04x got=0x%04x\n",
                                kname, M, N, K, r, c, exp, Y[(size_t)r * N + c]);
                }
                ++bad;
            }
            worst = std::max(worst, std::fabs(bf16_to_f32(exp) - bf16_to_f32(Y[(size_t)r * N + c])));
        }
    }
    const bool ok = (bad == 0);
    std::printf("[%s] %-26s M=%2d N=%3d K=%3d (%dx%d)\n", ok ? "PASS" : "FAIL", kname, M, N, K, lx, gx);
    if (!ok) ++g_fail;
}

// ---------------------------------------------------------------------------
// Block-indexed INT8 draft lm_head
// ---------------------------------------------------------------------------

void test_lm_head(Dev& D, ze_module_handle_t m, const char* kname, int M, int V, int H) {
    ++g_cases;
    const int n_tgt_blocks = 5; // 80 target rows; blk entries pick target blocks 0..4
    const int n_cp_blocks = 4;  // 64 copied rows
    std::mt19937 rng(0x56780000u + (uint32_t)M * 97u + (uint32_t)V * 13u + (uint32_t)H);
    std::uniform_int_distribution<int> qi(-127, 127);
    std::uniform_real_distribution<float> sf(0.001f, 0.01f);
    std::vector<int8_t> X((size_t)M * H);
    std::vector<int8_t> Wtgt_rows((size_t)n_tgt_blocks * 16 * H);
    std::vector<int8_t> Wcp_rows((size_t)n_cp_blocks * 16 * H);
    for (auto& v : X) v = (int8_t)qi(rng);
    for (auto& v : Wtgt_rows) v = (int8_t)qi(rng);
    for (auto& v : Wcp_rows) v = (int8_t)qi(rng);
    std::vector<float> sx((size_t)M), sc_tgt((size_t)n_tgt_blocks * 16), sc_cp((size_t)n_cp_blocks * 16);
    for (auto& v : sx) v = sf(rng);
    for (auto& v : sc_tgt) v = sf(rng);
    for (auto& v : sc_cp) v = sf(rng);
    auto Wtgt = pack_vnni(Wtgt_rows, n_tgt_blocks * 16, H);
    auto Wcp = pack_vnni(Wcp_rows, n_cp_blocks * 16, H);
    const int n_blk = (V + 15) / 16;
    std::vector<int32_t> blk((size_t)n_blk);
    for (int b = 0; b < n_blk; ++b) {
        if (b % 3 == 0) blk[(size_t)b] = -1 - (b % n_cp_blocks);
        else blk[(size_t)b] = b % n_tgt_blocks;
    }

    void* pX = D.alloc(X.size());
    void* pSx = D.alloc(sx.size() * sizeof(float));
    void* pWt = D.alloc(Wtgt.size() * sizeof(uint32_t));
    void* pSt = D.alloc(sc_tgt.size() * sizeof(float));
    void* pWc = D.alloc(Wcp.size() * sizeof(uint32_t));
    void* pSc = D.alloc(sc_cp.size() * sizeof(float));
    void* pBlk = D.alloc(blk.size() * sizeof(int32_t));
    void* pLog = D.alloc((size_t)M * V * sizeof(float));
    std::memcpy(pX, X.data(), X.size());
    std::memcpy(pSx, sx.data(), sx.size() * sizeof(float));
    std::memcpy(pWt, Wtgt.data(), Wtgt.size() * sizeof(uint32_t));
    std::memcpy(pSt, sc_tgt.data(), sc_tgt.size() * sizeof(float));
    std::memcpy(pWc, Wcp.data(), Wcp.size() * sizeof(uint32_t));
    std::memcpy(pSc, sc_cp.data(), sc_cp.size() * sizeof(float));
    std::memcpy(pBlk, blk.data(), blk.size() * sizeof(int32_t));
    std::memset(pLog, 0, (size_t)M * V * sizeof(float));

    const uint32_t gx = (uint32_t)((n_blk + 7) / 8);
    D.run(m, kname, 128, gx, 1, [&](ze_kernel_handle_t k) {
        set_ptr(k, 0, pX); set_ptr(k, 1, pSx); set_ptr(k, 2, pWt); set_ptr(k, 3, pSt);
        set_ptr(k, 4, pWc); set_ptr(k, 5, pSc); set_ptr(k, 6, pBlk); set_ptr(k, 7, pLog);
        set_i32(k, 8, M); set_i32(k, 9, V); set_i32(k, 10, H);
    });

    const float* logits = static_cast<const float*>(pLog);
    int bad = 0;
    for (int r = 0; r < M; ++r) {
        for (int s = 0; s < V; ++s) {
            const int b = s / 16, lane = s % 16;
            const int e = blk[(size_t)b];
            const bool cp = e < 0;
            const int rb = cp ? -1 - e : e;
            const int8_t* wr = (cp ? Wcp_rows.data() : Wtgt_rows.data()) + ((size_t)rb * 16 + lane) * H;
            int32_t sum = 0;
            const int8_t* xr = X.data() + (size_t)r * H;
            for (int k = 0; k < H; ++k) sum += (int32_t)xr[k] * (int32_t)wr[k];
            float v = (float)sum;
            v = v * sx[(size_t)r];
            const float wsc = cp ? sc_cp[(size_t)rb * 16 + lane] : sc_tgt[(size_t)rb * 16 + lane];
            v = v * wsc;
            const float got = logits[(size_t)r * V + s];
            if (float_bits(got) != float_bits(v)) {
                if (bad < 4) {
                    std::printf("  mismatch %s M=%d V=%d H=%d r=%d s=%d exp=%.8g got=%.8g\n",
                                kname, M, V, H, r, s, v, got);
                }
                ++bad;
            }
        }
    }
    const bool ok = (bad == 0);
    std::printf("[%s] %-26s M=%2d V=%3d H=%3d (%d group(s))\n", ok ? "PASS" : "FAIL", kname, M, V, H, gx);
    if (!ok) ++g_fail;
}

// ---------------------------------------------------------------------------
// SG8 BF16 block attention
// ---------------------------------------------------------------------------

void test_block_attn(Dev& D, ze_module_handle_t m, int B, int window, int ring_cap,
                     int anchor_pos, bool causal, int splits) {
    ++g_cases;
    const int Hq = 16, Hkv = 2, hd = 128, G = Hq / Hkv;
    const int c_lo_min = std::max(0, anchor_pos - (window - 1));
    const int n_ctx = std::max(0, anchor_pos - c_lo_min);
    const int n_tot = n_ctx + B;
    const int n_hg = (G + 7) / 8;
    const float scale = 1.0f / std::sqrt((float)hd);
    const int ring_mask = ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
    auto ring_slot = [&](int pos) -> int { return ring_mask ? (pos & ring_mask) : (pos % ring_cap); };
    auto mask_ref = [&](int u) -> uint32_t {
        if (u >= n_tot) return 0u;
        const int k_pos = (u < n_ctx) ? (c_lo_min + u) : (anchor_pos + (u - n_ctx));
        const int mb = std::min(B - 1, k_pos - anchor_pos + (window - 1));
        uint32_t m = (mb >= 0) ? ((2u << mb) - 1u) : 0u;
        if (causal && u >= n_ctx) {
            const int j = u - n_ctx;
            m &= ~((1u << j) - 1u);
        }
        return m;
    };

    std::mt19937 rng(0x9a000000u + (uint32_t)B * 31u + (uint32_t)window * 7u + (uint32_t)anchor_pos * 3u +
                     (uint32_t)splits * 101u + (causal ? 17u : 0u));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rnd_bf16 = [&]() -> uint16_t { return f32_to_bf16(dist(rng)); };

    std::vector<uint16_t> q((size_t)B * Hq * hd);
    std::vector<uint16_t> k_ctx((size_t)ring_cap * Hkv * hd), v_ctx((size_t)ring_cap * Hkv * hd);
    std::vector<uint16_t> k_blk((size_t)B * Hkv * hd), v_blk((size_t)B * Hkv * hd);
    for (auto& x : q) x = rnd_bf16();
    for (auto& x : k_ctx) x = rnd_bf16();
    for (auto& x : v_ctx) x = rnd_bf16();
    for (auto& x : k_blk) x = rnd_bf16();
    for (auto& x : v_blk) x = rnd_bf16();
    std::vector<int32_t> anchor = {anchor_pos, 0};
    void* pq = D.alloc(q.size() * 2);
    void* pkc = D.alloc(k_ctx.size() * 2);
    void* pvc = D.alloc(v_ctx.size() * 2);
    void* pkb = D.alloc(k_blk.size() * 2);
    void* pvb = D.alloc(v_blk.size() * 2);
    void* ppo = D.alloc((size_t)B * Hq * splits * hd * sizeof(float));
    void* pml = D.alloc((size_t)B * Hq * splits * 2 * sizeof(float));
    void* pan = D.alloc(anchor.size() * sizeof(int32_t));
    std::memcpy(pq, q.data(), q.size() * 2);
    std::memcpy(pkc, k_ctx.data(), k_ctx.size() * 2);
    std::memcpy(pvc, v_ctx.data(), v_ctx.size() * 2);
    std::memcpy(pkb, k_blk.data(), k_blk.size() * 2);
    std::memcpy(pvb, v_blk.data(), v_blk.size() * 2);
    std::memcpy(pan, anchor.data(), anchor.size() * sizeof(int32_t));
    std::memset(ppo, 0, (size_t)B * Hq * splits * hd * sizeof(float));
    std::memset(pml, 0, (size_t)B * Hq * splits * 2 * sizeof(float));

    const uint32_t gx = (uint32_t)(Hkv * n_hg), gy = (uint32_t)splits;
    D.run(m, "q4df_block_attn_xmx_bf16", 256, gx, gy, [&](ze_kernel_handle_t k) {
        set_ptr(k, 0, pq); set_ptr(k, 1, pkc); set_ptr(k, 2, pvc); set_ptr(k, 3, pkb); set_ptr(k, 4, pvb);
        set_ptr(k, 5, ppo); set_ptr(k, 6, pml); set_ptr(k, 7, pan);
        set_i32(k, 8, B); set_i32(k, 9, Hq); set_i32(k, 10, Hkv);
        set_i32(k, 11, window); set_i32(k, 12, ring_cap); set_i32(k, 13, causal ? 1 : 0);
        set_f32(k, 14, scale);
    });

    const float* po = static_cast<const float*>(ppo);
    const float* ml = static_cast<const float*>(pml);
    auto bf = [](uint16_t h) { return bf16_to_f32(h); };
    int bad = 0;
    float worst = 0.0f;
    for (int b = 0; b < B && bad < 4; ++b) {
        for (int hq = 0; hq < Hq && bad < 4; ++hq) {
            const int hkv = hq / G;
            std::vector<float> ref_o((size_t)hd, 0.0f);
            double sum_p = 0.0;
            std::vector<float> scores;
            std::vector<int> key_ids;
            for (int u = 0; u < n_tot; ++u) {
                if (((mask_ref(u) >> b) & 1u) == 0u) continue;
                const uint16_t* kp;
                if (u < n_ctx) {
                    const int pos = c_lo_min + u;
                    const size_t off = ((size_t)ring_slot(pos) * Hkv + hkv) * hd;
                    kp = k_ctx.data() + off;
                } else {
                    const int j = u - n_ctx;
                    kp = k_blk.data() + ((size_t)j * Hkv + hkv) * hd;
                }
                const uint16_t* qr = q.data() + ((size_t)b * Hq + hq) * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += bf(qr[d]) * bf(kp[d]);
                scores.push_back(dot * scale);
                key_ids.push_back(u);
            }
            if (scores.empty()) continue;
            const float mx = *std::max_element(scores.begin(), scores.end());
            std::vector<float> p(scores.size());
            for (size_t i = 0; i < scores.size(); ++i) {
                p[i] = std::exp(scores[i] - mx);
                sum_p += p[i];
            }
            for (size_t i = 0; i < key_ids.size(); ++i) {
                const int u = key_ids[i];
                const uint16_t* vp;
                if (u < n_ctx) {
                    const int pos = c_lo_min + u;
                    const size_t off = ((size_t)ring_slot(pos) * Hkv + hkv) * hd;
                    vp = v_ctx.data() + off;
                } else {
                    const int j = u - n_ctx;
                    vp = v_blk.data() + ((size_t)j * Hkv + hkv) * hd;
                }
                const float pw = p[i] / (float)sum_p;
                for (int d = 0; d < hd; ++d) ref_o[(size_t)d] += pw * bf(vp[d]);
            }
            // Merge split-KV partials.
            float m_all = -FLT_MAX;
            for (int s = 0; s < splits; ++s) {
                const size_t midx = (((size_t)b * Hq + hq) * splits + s) * 2;
                if (ml[midx + 1] > 0.0f) m_all = std::max(m_all, ml[midx]);
            }
            if (m_all == -FLT_MAX) continue;
            std::vector<float> osum((size_t)hd, 0.0f);
            float lsum = 0.0f;
            for (int s = 0; s < splits; ++s) {
                const size_t midx = (((size_t)b * Hq + hq) * splits + s) * 2;
                const float ls = ml[midx + 1];
                if (!(ls > 0.0f)) continue;
                const float ws = std::exp(ml[midx] - m_all);
                lsum += ls * ws;
                const size_t oidx = (((size_t)b * Hq + hq) * splits + s) * hd;
                for (int d = 0; d < hd; ++d) osum[(size_t)d] += po[oidx + (size_t)d] * ws;
            }
            if (!(lsum > 0.0f)) { ++bad; continue; }
            for (int d = 0; d < hd; ++d) {
                const float got = osum[(size_t)d] / lsum;
                const float diff = std::fabs(got - ref_o[(size_t)d]);
                worst = std::max(worst, diff);
                if (diff > 2e-2f) {
                    if (bad < 4) {
                        std::printf("  mismatch attn B=%d win=%d ring=%d anchor=%d causal=%d splits=%d b=%d hq=%d d=%d exp=%.6f got=%.6f diff=%.6f\n",
                                    B, window, ring_cap, anchor_pos, causal ? 1 : 0, splits, b, hq, d,
                                    ref_o[(size_t)d], got, diff);
                    }
                    ++bad;
                    break;
                }
            }
        }
    }
    const bool ok = (bad == 0);
    std::printf("[%s] block_attn B=%d window=%d ring=%d anchor=%d causal=%d splits=%d (grid %ux%d)\n",
                ok ? "PASS" : "FAIL", B, window, ring_cap, anchor_pos, causal ? 1 : 0, splits, gx, gy);
    if (!ok) {
        std::printf("  worst abs diff %.6g\n", worst);
        ++g_fail;
    } else {
        std::printf("  max abs diff %.3g\n", worst);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <qwen4_dflash2.spv>\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    ze_module_handle_t m = D.module(argv[1]);

    std::printf("\n---- SG8 int8 DPAS projections ----\n");
    test_projection(D, m, "q4df_i8_dpas_m8_nosplit", 1, 144, 128);
    test_projection(D, m, "q4df_i8_dpas_m8_nosplit", 5, 256, 256);
    test_projection(D, m, "q4df_i8_dpas_m8_nosplit", 8, 128, 64);
    test_projection(D, m, "q4df_i8_dpas_m8_ks8", 3, 80, 128);
    test_projection(D, m, "q4df_i8_dpas_m8_ks8", 8, 256, 256);
    test_projection(D, m, "q4df_i8_dpas_m8_ks16", 7, 64, 128);
    test_projection(D, m, "q4df_i8_dpas_m8_ks16", 2, 32, 256);
    test_projection(D, m, "q4df_i8_dpas_m16_nosplit", 9, 144, 128);
    test_projection(D, m, "q4df_i8_dpas_m16_nosplit", 13, 256, 256);
    test_projection(D, m, "q4df_i8_dpas_m16_nosplit", 16, 128, 64);
    test_projection(D, m, "q4df_i8_dpas_m16_ks8", 9, 80, 128);
    test_projection(D, m, "q4df_i8_dpas_m16_ks8", 16, 256, 256);
    test_projection(D, m, "q4df_i8_dpas_m16_ks16", 12, 64, 128);
    test_projection(D, m, "q4df_i8_dpas_m16_ks16", 16, 32, 256);

    std::printf("\n---- SG8 int8 DPAS block-indexed draft head ----\n");
    test_lm_head(D, m, "q4df_i8_lm_head_inplace_m8", 1, 40, 128);
    test_lm_head(D, m, "q4df_i8_lm_head_inplace_m8", 4, 48, 256);
    test_lm_head(D, m, "q4df_i8_lm_head_inplace_m8", 8, 144, 128);
    test_lm_head(D, m, "q4df_i8_lm_head_inplace_m16", 9, 40, 128);
    test_lm_head(D, m, "q4df_i8_lm_head_inplace_m16", 12, 48, 256);
    test_lm_head(D, m, "q4df_i8_lm_head_inplace_m16", 16, 144, 128);

    std::printf("\n---- SG8 BF16 DPAS block attention ----\n");
    test_block_attn(D, m, 4, 32, 64, 100, true, 1);
    test_block_attn(D, m, 4, 32, 64, 100, true, 3);
    test_block_attn(D, m, 8, 16, 32, 20, true, 2);
    test_block_attn(D, m, 1, 8, 8, 0, true, 1);
    test_block_attn(D, m, 4, 16, 32, 10, false, 1);
    test_block_attn(D, m, 8, 64, 64, 63, true, 4);

    std::printf("\n==== SUMMARY: %d case(s), %d failure(s) ====\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
