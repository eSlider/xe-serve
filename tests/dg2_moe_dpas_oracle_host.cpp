// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the DG2 SG8 native XeBit3 MoE kernels in
// kernels/qwen4_moe_kernels.cl (acm_g10 / pci 0x5690):
//   - qwen4_moe_w3a8_dpas_tile64_bf16 / tile128_bf16 (gate_up / down + Perm)
//   - qwen4_moe_w3a8_gu_silu_had128_actq8_i512 / _i640
//   - qwen4_moe_x3_gu_silu_prerot_fast / _down_red_prerot_fast (bf16 SG8)
//   - qwen4_moe_x3_gu_silu_bf16_xmx_grp_routed / _down_bf16_xmx_grp_routed
//     (grouped M=2..8 SG8 verify, PR #145 group-table layout) vs M=1 fast
//     per-pair kernels (bit-exact rows) and CPU reference, plus group_m8
//     table layout check. The optional second module argument runs the
//     grouped suite against the decode128 module too.
// Every case is compared with a CPU model of the XeBit3 SWAR 3-bit unpack,
// integer GEMM, scale/bias epilogue, SiLU/FWHT-128/actq8 and bf16 decode.
// Docker only, discrete card only.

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

uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
uint32_t rnd() {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 2685821657736338717ULL) >> 32);
}
float rnd_unit() { return (float)(rnd() & 0xFFFFFFu) / (float)0x1000000u; }
float rnd_sym() { return 2.0f * rnd_unit() - 1.0f; }

uint16_t bf16_from_f32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// CPU mirror of q4_unpack_x3_k32_s8_us (2 x 16 group-16 scales, 32 x 3-bit q).
uint32_t dswap(uint32_t x, uint32_t m, uint32_t d) {
    const uint32_t t = ((x >> d) ^ x) & m;
    return x ^ t ^ (t << d);
}
int8_t s8_from_u3_word(uint32_t nib4, uint16_t u, int byte) {
    const uint32_t v = (nib4 * (uint32_t)u + (0x80808080u - (uint32_t)u * 0x04040404u)) ^ 0x80808080u;
    return (int8_t)((v >> (8 * byte)) & 0xFFu);
}
void unpack_x3_k32(const uint32_t w0, const uint32_t w1, const uint32_t w2,
                   uint16_t u0, uint16_t u1, int out[32]) {
    const uint32_t l0 = dswap(dswap(w0, 0x0000F0F0u, 12u), 0x00CC00CCu, 6u);
    const uint32_t l1 = dswap(dswap(w1, 0x0000F0F0u, 12u), 0x00CC00CCu, 6u);
    const uint32_t h  = dswap(dswap(w2, 0x0000CCCCu, 14u), 0x00AA00AAu, 7u);
    const uint32_t nib[8] = {
        ((l0     ) & 0x03030303u) | ((h << 2) & 0x04040404u),
        ((l0 >> 2) & 0x03030303u) | ((h >> 2) & 0x04040404u),
        ((l0 >> 4) & 0x03030303u) | ((h << 1) & 0x04040404u),
        ((l0 >> 6) & 0x03030303u) | ((h >> 3) & 0x04040404u),
        ((l1     ) & 0x03030303u) | ((h     ) & 0x04040404u),
        ((l1 >> 2) & 0x03030303u) | ((h >> 4) & 0x04040404u),
        ((l1 >> 4) & 0x03030303u) | ((h >> 1) & 0x04040404u),
        ((l1 >> 6) & 0x03030303u) | ((h >> 5) & 0x04040404u)
    };
    const uint16_t us[8] = {u0, u0, u0, u0, u1, u1, u1, u1};
    for (int w = 0; w < 8; ++w)
        for (int b = 0; b < 4; ++b)
            out[4 * w + b] = (int)s8_from_u3_word(nib[w], us[w], b);
}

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

    ze_module_handle_t module(const char* path) {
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
        return mod;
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
            (std::strstr(name, "w3a8_dpas_tile") || std::strstr(name, "w3a8_gu_silu") ||
             std::strstr(name, "x3_gu_silu_prerot_fast") || std::strstr(name, "x3_down_red_prerot_fast") ||
             std::strstr(name, "x3_gu_silu_bf16_xmx_grp_routed") || std::strstr(name, "x3_down_bf16_xmx_grp_routed"))) {
            std::printf("  [kernel %s] reqSubGroup=%u localMem=%u private=%u spill=%u\n",
                        name, pr.requiredSubgroupSize,
                        pr.localMemSize, pr.privateMemSize, pr.spillMemSize);
        }
        return k;
    }

    void launch(ze_kernel_handle_t k, uint32_t lx, uint32_t gx, uint32_t gy,
                const std::vector<const void*>& ptrs, const std::vector<int>& ints) {
        uint32_t idx = 0;
        for (const void* p : ptrs) {
            void* pv = const_cast<void*>(p);
            check(zeKernelSetArgumentValue(k, idx++, sizeof(void*), &pv), "arg ptr");
        }
        for (int v : ints) {
            int iv = v;
            check(zeKernelSetArgumentValue(k, idx++, sizeof(int), &iv), "arg int");
        }
        check(zeKernelSetGroupSize(k, lx, 1, 1), "group size");
        ze_group_count_t gc{gx, gy, 1};
        check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
    }

    void launch_timed(ze_kernel_handle_t k, uint32_t lx, uint32_t gx, uint32_t gy,
                      const std::vector<const void*>& ptrs, const std::vector<int>& ints,
                      int reps, double* ms_out) {
        uint32_t idx = 0;
        for (const void* p : ptrs) {
            void* pv = const_cast<void*>(p);
            check(zeKernelSetArgumentValue(k, idx++, sizeof(void*), &pv), "arg ptr");
        }
        for (int v : ints) {
            int iv = v;
            check(zeKernelSetArgumentValue(k, idx++, sizeof(int), &iv), "arg int");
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
        *ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    }
};

// Build tiles from P random expert ids (same tile grouping as bucket_scan).
struct TileData {
    std::vector<int> ids;
    std::vector<int> tiles; // 3 * nt
    std::vector<int> starts;
    int P = 0, E = 0;
};
TileData make_tiles_random(int P, int E, int tile_sz, int sentinel_tiles) {
    TileData td;
    td.P = P; td.E = E;
    td.ids.resize(P);
    std::vector<int> count(E, 0);
    for (int i = 0; i < P; ++i) {
        td.ids[i] = (int)(rnd() % (uint32_t)E);
        count[td.ids[i]]++;
    }
    int off = 0;
    for (int e = 0; e < E; ++e) {
        for (int pos = 0; pos < count[e]; pos += tile_sz) {
            td.tiles.push_back(e);
            td.tiles.push_back(off + pos);
            td.tiles.push_back(std::min(tile_sz, count[e] - pos));
        }
        off += count[e];
    }
    for (int s = 0; s < sentinel_tiles; ++s) {
        td.tiles.push_back(E);
        td.tiles.push_back(0);
        td.tiles.push_back(std::min(3, P));
    }
    return td;
}

// Deterministic tile list with one large expert segment (tests >8 / >64 rows).
TileData make_tiles_many(int P, int E, int tile_sz) {
    TileData td;
    td.P = P; td.E = E;
    int off = 0;
    for (int e = 0; e < E && off < P; ++e) {
        const int c = std::min(P - off, (e == 0) ? std::min(P, tile_sz) : std::max(1, P / E));
        for (int pos = 0; pos < c; pos += tile_sz) {
            td.tiles.push_back(e);
            td.tiles.push_back(off + pos);
            td.tiles.push_back(std::min(tile_sz, c - pos));
        }
        off += c;
    }
    while (off < P) { td.tiles.push_back(0); td.tiles.push_back(off); td.tiles.push_back(1); ++off; }
    return td;
}

struct CaseStats {
    int bad = 0, exact = 0, total = 0, nonfinite = 0;
    double max_abs = 0, max_rel = 0;
};

void cmp_bf16(const uint16_t* got, const std::vector<float>& ref, size_t n,
              double tol_rel, CaseStats* st, const char* tag) {
    for (size_t i = 0; i < n; ++i) {
        const float g = bf16_to_f32(got[i]);
        const float r = ref[i];
        if (!std::isfinite(g)) { st->nonfinite++; continue; }
        const double ad = std::fabs((double)g - (double)r);
        const double denom = std::fmax((double)std::fabs(r), 1.0);
        const double rd = ad / denom;
        st->max_abs = std::max(st->max_abs, ad);
        st->max_rel = std::max(st->max_rel, rd);
        if (got[i] == bf16_from_f32(r)) st->exact++;
        if (ad > tol_rel * denom + 1e-3) {
            if (st->bad < 4) std::printf("  %s mismatch idx=%zu exp=%g got=%g\n", tag, i, r, g);
            st->bad++;
        }
    }
    st->total += (int)n;
}

// ---------------------------------------------------------------------------
// 1. Tile W3A8 oracle
// ---------------------------------------------------------------------------
bool run_tile_case(Dev& D, const char* kname, int tile_sz, int P, int E, int N, int K,
                   bool use_perm, int sentinel_tiles, bool many_mode, bool bias_on,
                   bool verbose) {
    TileData td = many_mode ? make_tiles_many(P, E, tile_sz)
                            : make_tiles_random(P, E, tile_sz, 0);
    const int nt = (int)td.tiles.size() / 3;
    std::vector<int> ntiles = {nt};
    std::vector<int> perm(P);
    if (use_perm) {
        for (int i = 0; i < P; ++i) perm[i] = (i + 7) % P;
    } else {
        perm.clear();
    }
    const int sent_rows = sentinel_tiles ? std::min(3, P) : 0;
    if (sentinel_tiles) {
        // A bucket-E (invalid expert) tile lives in its own pair rows. Append
        // them past P; Perm must be null for this check (no Perm entry exists).
        td.tiles.push_back(E);
        td.tiles.push_back(P);
        td.tiles.push_back(sent_rows);
    }
    const int rows_alloc = P + sent_rows;
    const bool is_pk = (std::strstr(kname, "_pk") != nullptr);
    std::vector<int> toff;
    size_t pad_rows = 0;
    if (is_pk) {
        toff.assign((size_t)nt, 0);
        for (int t = 0; t < nt; ++t) {
            toff[(size_t)t] = (int)pad_rows;
            const int tlen = td.tiles[3 * t + 2];
            pad_rows += (size_t)(((tlen + 7) / 8) * 8);
        }
    }

    const int w_rows = (K / 32) * 3;
    const int k64 = K / 64;
    std::vector<uint32_t> W((size_t)E * w_rows * N);
    std::vector<uint16_t> U((size_t)E * k64 * N);
    std::vector<float> Drow((size_t)E * N), Bias((size_t)E * N);
    std::vector<int8_t> Xi8((size_t)P * K);
    std::vector<float> Sx(P);
    for (auto& v : W) v = rnd();
    for (auto& v : U) v = (uint16_t)rnd();
    for (auto& v : Drow) v = 5e-4f * (0.5f + rnd_unit());
    for (auto& v : Bias) v = bias_on ? 0.05f * rnd_sym() : 0.0f;
    for (auto& v : Xi8) v = (int8_t)((int)(rnd() % 129u) - 64);
    for (auto& v : Sx) v = 5e-4f * (0.5f + rnd_unit());

    // CPU reference: C[dst*N+col] = bf16(fma(int_dot, Sx[row]*D, Bias))
    std::vector<float> ref((size_t)rows_alloc * N, 0.0f);
    std::vector<uint8_t> written((size_t)rows_alloc * N, 0);
    for (int t = 0; t < nt; ++t) {
        const int e = td.tiles[3 * t + 0];
        const int start = td.tiles[3 * t + 1];
        const int len = td.tiles[3 * t + 2];
        for (int m = 0; m < len; ++m) {
            const int row = start + m;
            const int dst = use_perm ? perm[row] : row;
            if (e >= E) {
                for (int c = 0; c < N; ++c) { ref[(size_t)dst * N + c] = 0.0f; written[(size_t)dst * N + c] = 1; }
                continue;
            }
            for (int c = 0; c < N; ++c) {
                int64_t acc = 0;
                const int8_t* xr = &Xi8[(size_t)row * K];
                for (int kb = 0; kb < k64; ++kb) {
                    const int wr = kb * 6;
                    const uint16_t u = U[((size_t)e * k64 + kb) * N + c];
                    const uint16_t u0 = (uint16_t)((u & 0xFu) + 1u);
                    const uint16_t u1 = (uint16_t)(((u >> 4) & 0xFu) + 1u);
                    const uint16_t u2 = (uint16_t)(((u >> 8) & 0xFu) + 1u);
                    const uint16_t u3 = (uint16_t)(((u >> 12) & 0xFu) + 1u);
                    int a[32], b[32];
                    unpack_x3_k32(W[((size_t)e * w_rows + wr + 0) * N + c],
                                  W[((size_t)e * w_rows + wr + 1) * N + c],
                                  W[((size_t)e * w_rows + wr + 2) * N + c], u0, u1, a);
                    unpack_x3_k32(W[((size_t)e * w_rows + wr + 3) * N + c],
                                  W[((size_t)e * w_rows + wr + 4) * N + c],
                                  W[((size_t)e * w_rows + wr + 5) * N + c], u2, u3, b);
                    for (int k = 0; k < 32; ++k) acc += (int64_t)xr[kb * 64 + k] * a[k];
                    for (int k = 0; k < 32; ++k) acc += (int64_t)xr[kb * 64 + 32 + k] * b[k];
                }
                const float dc = Drow[(size_t)e * N + c];
                const float bc = bias_on ? Bias[(size_t)e * N + c] : 0.0f;
                ref[(size_t)dst * N + c] = std::fma((float)acc, Sx[row] * dc, bc);
                written[(size_t)dst * N + c] = 1;
            }
        }
    }

    void* pXi = D.alloc(Xi8.size());
    void* pSx = D.alloc(Sx.size() * 4);
    void* pW = D.alloc(W.size() * 4);
    void* pU = D.alloc(U.size() * 2);
    void* pD = D.alloc(Drow.size() * 4);
    void* pB = D.alloc(Bias.size() * 4);
    void* pPerm = use_perm ? D.alloc(perm.size() * 4) : nullptr;
    void* pTiles = D.alloc(td.tiles.size() * 4);
    void* pNt = D.alloc(4);
    void* pC = D.alloc((size_t)rows_alloc * N * 2);
    void* pToff = is_pk ? D.alloc((size_t)nt * 4) : nullptr;
    void* pPacked = is_pk ? D.alloc(std::max<size_t>(1, pad_rows) * (size_t)K) : nullptr;
    std::memcpy(pXi, Xi8.data(), Xi8.size());
    std::memcpy(pSx, Sx.data(), Sx.size() * 4);
    std::memcpy(pW, W.data(), W.size() * 4);
    std::memcpy(pU, U.data(), U.size() * 2);
    std::memcpy(pD, Drow.data(), Drow.size() * 4);
    std::memcpy(pB, Bias.data(), Bias.size() * 4);
    if (use_perm) std::memcpy(pPerm, perm.data(), perm.size() * 4);
    std::memcpy(pTiles, td.tiles.data(), td.tiles.size() * 4);
    std::memcpy(pNt, ntiles.data(), 4);
    if (is_pk) {
        std::memcpy(pToff, toff.data(), toff.size() * 4);
        ze_kernel_handle_t pk = D.kernel("qwen4_moe_pack_a8_tiles_pk");
        D.launch(pk, 256, (uint32_t)nt, 16, {pXi, pTiles, pToff, pPacked}, {K, nt, E});
        zeKernelDestroy(pk);
    }

    ze_kernel_handle_t k = D.kernel(kname);
    const uint32_t cols = (std::string(kname).find("tile128") != std::string::npos) ? 128u : 64u;
    (void)cols;
    const uint32_t gx = (uint32_t)(nt * ((N + 255) / 256));
    const uint32_t lx_tile = 128u;
    const std::vector<const void*> ptrs = is_pk
        ? std::vector<const void*>{pPacked, pSx, pW, pU, pD, pB, pPerm, pTiles, pToff, pNt, pC}
        : std::vector<const void*>{pXi, pSx, pW, pU, pD, pB, pPerm, pTiles, pNt, pC};
    const std::vector<int> ints = {P, N, K, E};
    D.launch(k, lx_tile, gx, 1, ptrs, ints);

    const uint16_t* got = (const uint16_t*)pC;
    CaseStats st;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!written[i]) continue;
        const float g = bf16_to_f32(got[i]);
        const float r = ref[i];
        if (!std::isfinite(g)) { st.nonfinite++; continue; }
        const double ad = std::fabs((double)g - (double)r);
        const double denom = std::fmax((double)std::fabs(r), 1.0);
        st.max_abs = std::max(st.max_abs, ad);
        st.max_rel = std::max(st.max_rel, ad / denom);
        if (got[i] == bf16_from_f32(r)) st.exact++;
        if (ad > 0.02 * denom + 1e-3) {
            if (st.bad < 3) std::printf("  mismatch idx=%zu exp=%g got=%g\n", i, r, g);
            st.bad++;
        }
        st.total++;
    }
    const bool ok = st.bad == 0 && st.nonfinite == 0;
    std::printf("  %-32s P=%3d E=%3d N=%4d K=%4d tiles=%3d perm=%d sent=%d exact=%d/%d max_rel=%.3g bad=%d %s\n",
                kname, P, E, N, K, nt, (int)use_perm, sentinel_tiles, st.exact, st.total,
                st.max_rel, st.bad + st.nonfinite, ok ? "PASS" : "FAIL");
    if (verbose) {
        double ms = 0.0;
        D.launch_timed(k, 128, gx, 1, ptrs, ints, 10, &ms);
        std::printf("    timing: %.3f ms/launch\n", ms);
    }
    zeKernelDestroy(k);
    zeMemFree(D.ctx, pXi); zeMemFree(D.ctx, pSx); zeMemFree(D.ctx, pW); zeMemFree(D.ctx, pU);
    zeMemFree(D.ctx, pD); zeMemFree(D.ctx, pB); if (pPerm) zeMemFree(D.ctx, pPerm);
    zeMemFree(D.ctx, pTiles); zeMemFree(D.ctx, pNt); zeMemFree(D.ctx, pC);
    if (pToff) zeMemFree(D.ctx, pToff);
    if (pPacked) zeMemFree(D.ctx, pPacked);
    return ok;
}

// ---------------------------------------------------------------------------
// 2. Fused gate_up + SiLU + FWHT128 + actq8 oracle (I = 512 or 640)
// ---------------------------------------------------------------------------
void fwht128_scalar(float v[128]) {
    // Same butterfly bit order as q4_fwht128_sg16 / q4_dg2_fwht128_sg8:
    // bits 0..5 unscaled, final bit 6 with 1/sqrt(128).
    for (int b = 0; b < 6; ++b) {
        const int m = 1 << b;
        for (int k = 0; k < 128; ++k) {
            if ((k & m) == 0) {
                const float a = v[k], c = v[k + m];
                v[k] = a + c; v[k + m] = a - c;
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

bool run_fused_case(Dev& D, const char* kname, int I, int tile_sz, int P, int E, int K,
                    int sentinel_tiles, bool verbose) {
    TileData td = make_tiles_many(P, E, tile_sz);
    // add optional sentinel tile
    for (int s = 0; s < sentinel_tiles; ++s) {
        td.tiles.push_back(E); td.tiles.push_back(0); td.tiles.push_back(std::min(2, P));
    }
    const int nt = (int)td.tiles.size() / 3;
    std::vector<int> ntiles = {nt};
    const bool is_pk = (std::strstr(kname, "_pk") != nullptr);
    std::vector<int> toff;
    size_t pad_rows = 0;
    if (is_pk) {
        toff.assign((size_t)nt, 0);
        for (int t = 0; t < nt; ++t) {
            toff[(size_t)t] = (int)pad_rows;
            const int tlen = td.tiles[3 * t + 2];
            pad_rows += (size_t)(((tlen + 7) / 8) * 8);
        }
    }
    const int N2 = 2 * I;
    const int w_rows = (K / 32) * 3;
    const int k64 = K / 64;
    std::vector<uint32_t> W((size_t)E * w_rows * N2);
    std::vector<uint16_t> U((size_t)E * k64 * N2);
    std::vector<float> Drow((size_t)E * N2), Bias((size_t)E * N2);
    std::vector<int8_t> Xi8((size_t)P * K);
    std::vector<float> Sx(P);
    std::vector<int8_t> Signs(I);
    for (auto& v : W) v = rnd();
    for (auto& v : U) v = (uint16_t)rnd();
    for (auto& v : Drow) v = 2e-4f * (0.5f + rnd_unit());
    for (auto& v : Bias) v = 0.02f * rnd_sym();
    for (auto& v : Xi8) v = (int8_t)((int)(rnd() % 129u) - 64);
    for (auto& v : Sx) v = 5e-4f * (0.5f + rnd_unit());
    for (auto& v : Signs) v = (rnd() & 1u) ? 1 : -1;

    // Reference: exact integer gate/up, bf16 epilogue, SiLU*up rounded to bf16,
    // FWHT-128 per 128 block with Signs, global amax, actq8.
    const float bfmin = 1e-12f;
    std::vector<float> act((size_t)P * I, 0.0f);
    for (int p = 0; p < P; ++p) {
        if (p < (int)(td.tiles.size() / 3)) {}
        // find expert containing p (sorted start positions)
        int e = -1;
        for (int t = 0; t < nt; ++t) {
            const int st = td.tiles[3 * t + 1];
            const int ln = td.tiles[3 * t + 2];
            if (p >= st && p < st + ln) { e = td.tiles[3 * t + 0]; break; }
        }
        if (e < 0 || e >= E) { continue; } // zeros
        for (int c = 0; c < I; ++c) {
            int64_t accg = 0, accu = 0;
            const int8_t* xr = &Xi8[(size_t)p * K];
            for (int kb = 0; kb < k64; ++kb) {
                const uint16_t ug = U[((size_t)e * k64 + kb) * N2 + c];
                const uint16_t uu = U[((size_t)e * k64 + kb) * N2 + I + c];
                for (int half = 0; half < 2; ++half) {
                    const int wr = kb * 6 + half * 3;
                    const uint16_t u0g = (uint16_t)((((ug >> (half * 8)) & 0xFu)) + 1u);
                    const uint16_t u1g = (uint16_t)((((ug >> (half * 8 + 4)) & 0xFu)) + 1u);
                    const uint16_t u0u = (uint16_t)((((uu >> (half * 8)) & 0xFu)) + 1u);
                    const uint16_t u1u = (uint16_t)((((uu >> (half * 8 + 4)) & 0xFu)) + 1u);
                    int ag[32], au[32];
                    unpack_x3_k32(W[((size_t)e * w_rows + wr + 0) * N2 + c],
                                  W[((size_t)e * w_rows + wr + 1) * N2 + c],
                                  W[((size_t)e * w_rows + wr + 2) * N2 + c], u0g, u1g, ag);
                    unpack_x3_k32(W[((size_t)e * w_rows + wr + 0) * N2 + I + c],
                                  W[((size_t)e * w_rows + wr + 1) * N2 + I + c],
                                  W[((size_t)e * w_rows + wr + 2) * N2 + I + c], u0u, u1u, au);
                    for (int k = 0; k < 32; ++k) {
                        accg += (int64_t)xr[kb * 64 + half * 32 + k] * ag[k];
                        accu += (int64_t)xr[kb * 64 + half * 32 + k] * au[k];
                    }
                }
            }
            const float g_bf = bf16_to_f32(bf16_from_f32(
                std::fma((float)accg, Sx[p] * Drow[(size_t)e * N2 + c], Bias[(size_t)e * N2 + c])));
            const float u_bf = bf16_to_f32(bf16_from_f32(
                std::fma((float)accu, Sx[p] * Drow[(size_t)e * N2 + I + c], Bias[(size_t)e * N2 + I + c])));
            const float av = (g_bf / (1.0f + std::exp(-g_bf))) * u_bf;
            act[(size_t)p * I + c] = bf16_to_f32(bf16_from_f32(av));
        }
    }
    std::vector<int8_t> ref_q((size_t)P * I);
    std::vector<float> ref_sx(P);
    for (int p = 0; p < P; ++p) {
        float vbuf[128];
        float amax = 1e-12f;
        std::vector<float> rot(I);
        for (int b = 0; b < I / 128; ++b) {
            for (int k = 0; k < 128; ++k)
                vbuf[k] = act[(size_t)p * I + b * 128 + k] * (float)Signs[b * 128 + k];
            fwht128_scalar(vbuf);
            for (int k = 0; k < 128; ++k) {
                rot[b * 128 + k] = vbuf[k];
                amax = std::fmax(amax, std::fabs(vbuf[k]));
            }
        }
        ref_sx[p] = amax / 127.0f;
        const float inv = 127.0f / amax;
        for (int k = 0; k < I; ++k) {
            const float qf = std::nearbyint(std::fmin(std::fmax(rot[k] * inv, -127.0f), 127.0f));
            ref_q[(size_t)p * I + k] = (int8_t)(int)qf;
        }
    }

    void* pXi = D.alloc(Xi8.size());
    void* pSx = D.alloc(Sx.size() * 4);
    void* pW = D.alloc(W.size() * 4);
    void* pU = D.alloc(U.size() * 2);
    void* pD = D.alloc(Drow.size() * 4);
    void* pB = D.alloc(Bias.size() * 4);
    void* pSigns = D.alloc(Signs.size());
    void* pTiles = D.alloc(td.tiles.size() * 4);
    void* pNt = D.alloc(4);
    const size_t out_xi_bytes = is_pk ? std::max<size_t>((size_t)P, pad_rows) * (size_t)I
                                       : (size_t)P * I;
    void* pOutXi = D.alloc(out_xi_bytes);
    void* pOutSx = D.alloc((size_t)P * 4);
    void* pToff = is_pk ? D.alloc((size_t)nt * 4) : nullptr;
    void* pPacked = is_pk ? D.alloc(std::max<size_t>(1, pad_rows) * (size_t)K) : nullptr;
    std::memcpy(pXi, Xi8.data(), Xi8.size());
    std::memcpy(pSx, Sx.data(), Sx.size() * 4);
    std::memcpy(pW, W.data(), W.size() * 4);
    std::memcpy(pU, U.data(), U.size() * 2);
    std::memcpy(pD, Drow.data(), Drow.size() * 4);
    std::memcpy(pB, Bias.data(), Bias.size() * 4);
    std::memcpy(pSigns, Signs.data(), Signs.size());
    std::memcpy(pTiles, td.tiles.data(), td.tiles.size() * 4);
    std::memcpy(pNt, ntiles.data(), 4);
    if (is_pk) {
        std::memcpy(pToff, toff.data(), toff.size() * 4);
        ze_kernel_handle_t pk = D.kernel("qwen4_moe_pack_a8_tiles_pk");
        D.launch(pk, 256, (uint32_t)nt, 16, {pXi, pTiles, pToff, pPacked}, {K, nt, E});
        zeKernelDestroy(pk);
    }

    ze_kernel_handle_t k = D.kernel(kname);
    const uint32_t lx = 256u;
    const uint32_t gx = (uint32_t)(nt * 2);
    const std::vector<const void*> ptrs = is_pk
        ? std::vector<const void*>{pPacked, pSx, pW, pU, pD, pB, pSigns, pTiles, pToff, pNt, pOutXi, pOutSx}
        : std::vector<const void*>{pXi, pSx, pW, pU, pD, pB, pSigns, pTiles, pNt, pOutXi, pOutSx};
    const std::vector<int> ints = {P, K, E};
    D.launch(k, lx, gx, 1, ptrs, ints);

    const int8_t* gq = (const int8_t*)pOutXi;
    const float* gsx = (const float*)pOutSx;
    std::vector<int> row_t, row_r;
    if (is_pk) {
        row_t.assign((size_t)P, -1);
        row_r.assign((size_t)P, -1);
        for (int t = 0; t < nt; ++t) {
            const int et = td.tiles[3 * t + 0];
            if (et < 0 || et >= E) continue;
            const int stt = td.tiles[3 * t + 1];
            const int lnt = td.tiles[3 * t + 2];
            for (int r = 0; r < lnt && stt + r < P; ++r) {
                row_t[(size_t)(stt + r)] = t;
                row_r[(size_t)(stt + r)] = r;
            }
        }
    }
    auto get_gq = [&](int p, int k2) -> int8_t {
        if (!is_pk) return gq[(size_t)p * I + k2];
        const int t = row_t[(size_t)p];
        if (t < 0) return 0;
        const int rr = row_r[(size_t)p];
        const int rb = rr >> 3, m = rr & 7;
        const int k32 = k2 >> 5, l = (k2 & 31) >> 2;
        const long off = ((long)(toff[(size_t)t] + rb * 8)) * I +
                         (long)k32 * 256 + m * 32 + l * 4 + (k2 & 3);
        return gq[off];
    };
    CaseStats st;
    double max_sx_rel = 0.0;
    int bad_sx = 0;
    for (int p = 0; p < P; ++p) {
        const double srel = std::fabs((double)gsx[p] - (double)ref_sx[p]) /
                            std::fmax((double)std::fabs(ref_sx[p]), 1e-12);
        max_sx_rel = std::max(max_sx_rel, srel);
        if (srel > 0.02) bad_sx++;
        for (int k2 = 0; k2 < I; ++k2) {
            const int8_t gqk = get_gq(p, k2);
            const double gval = (double)gqk * (double)gsx[p];
            const double rval = (double)ref_q[(size_t)p * I + k2] * (double)ref_sx[p];
            const double ad = std::fabs(gval - rval);
            const double denom = std::fmax(std::fabs(rval), 1.0);
            st.max_abs = std::max(st.max_abs, ad);
            st.max_rel = std::max(st.max_rel, ad / denom);
            if (gqk == ref_q[(size_t)p * I + k2]) st.exact++;
            if (ad > 0.05 * denom + 2.0) {
                if (st.bad < 3) std::printf("  mismatch p=%d k=%d exp_q=%d got_q=%d exp_sx=%g got_sx=%g\n",
                                            p, k2, (int)ref_q[(size_t)p * I + k2], (int)gqk,
                                            ref_sx[p], gsx[p]);
                st.bad++;
            }
            st.total++;
        }
    }
    const bool ok = st.bad == 0 && st.nonfinite == 0 && bad_sx == 0;
    std::printf("  %-32s I=%3d P=%3d E=%3d K=%4d tiles=%3d exact_q=%d/%d max_rel=%.3g max_sx_rel=%.3g bad=%d %s\n",
                kname, I, P, E, K, nt, st.exact, st.total, st.max_rel, max_sx_rel,
                st.bad + st.nonfinite + bad_sx, ok ? "PASS" : "FAIL");
    if (verbose) {
        double ms = 0.0;
        D.launch_timed(k, lx, gx, 1, ptrs, ints, 10, &ms);
        std::printf("    timing: %.3f ms/launch\n", ms);
    }
    zeKernelDestroy(k);
    zeMemFree(D.ctx, pXi); zeMemFree(D.ctx, pSx); zeMemFree(D.ctx, pW); zeMemFree(D.ctx, pU);
    zeMemFree(D.ctx, pD); zeMemFree(D.ctx, pB); zeMemFree(D.ctx, pSigns);
    zeMemFree(D.ctx, pTiles); zeMemFree(D.ctx, pNt); zeMemFree(D.ctx, pOutXi); zeMemFree(D.ctx, pOutSx);
    if (pToff) zeMemFree(D.ctx, pToff);
    if (pPacked) zeMemFree(D.ctx, pPacked);
    return ok;
}

// ---------------------------------------------------------------------------
// 3. Fast decode (bf16 SG8) oracle
// ---------------------------------------------------------------------------
bool run_fast_gu_case(Dev& D, int P, int I, int K, int E, int in_div, bool verbose) {
    const int N2 = 2 * I;
    const int w_rows = (K / 32) * 3;
    const int k64 = K / 64;
    const int Min = (P + in_div - 1) / in_div;
    std::vector<uint16_t> X((size_t)Min * K);
    std::vector<uint32_t> W((size_t)E * w_rows * N2);
    std::vector<uint16_t> U((size_t)E * k64 * N2);
    std::vector<float> Drow((size_t)E * N2), Bias((size_t)E * N2);
    std::vector<int> Ids(P);
    for (auto& v : X) v = bf16_from_f32(0.5f * rnd_sym());
    for (auto& v : W) v = rnd();
    for (auto& v : U) v = (uint16_t)rnd();
    for (auto& v : Drow) v = 3e-4f * (0.5f + rnd_unit());
    for (auto& v : Bias) v = 0.05f * rnd_sym();
    for (int i = 0; i < P; ++i) Ids[i] = (int)(rnd() % (uint32_t)E);
    if (P > 2) Ids[1] = -1; // invalid expert sentinel path

    std::vector<float> ref((size_t)P * I);
    for (int p = 0; p < P; ++p) {
        const int e = Ids[p];
        if (e < 0 || e >= E) {
            for (int c = 0; c < I; ++c) ref[(size_t)p * I + c] = 0.0f;
            continue;
        }
        const int in_row = p / in_div;
        const uint16_t* xr = &X[(size_t)in_row * K];
        for (int c = 0; c < I; ++c) {
            double acc = 0.0;
            auto eval_col = [&](int col) -> double {
                double a = 0.0;
                for (int blk = 0; blk < K / 128; ++blk) {
                    const int wk0 = blk * 12;
                    const int uk0 = blk * 2;
                    const uint16_t u0 = U[((size_t)e * k64 + uk0) * N2 + col];
                    const uint16_t u1 = U[((size_t)e * k64 + uk0 + 1) * N2 + col];
                    for (int b32 = 0; b32 < 4; ++b32) {
                        const uint16_t u4 = (b32 < 2) ? u0 : u1;
                        const int sh0 = (b32 & 1) * 8;
                        const float sc0 = (float)(((u4 >> sh0) & 0xFu) + 1u);
                        const float sc1 = (float)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
                        int qv[32];
                        unpack_x3_k32(W[((size_t)e * w_rows + wk0 + b32 * 3 + 0) * N2 + col],
                                      W[((size_t)e * w_rows + wk0 + b32 * 3 + 1) * N2 + col],
                                      W[((size_t)e * w_rows + wk0 + b32 * 3 + 2) * N2 + col],
                                      1, 1, qv); // values are q-4 when u = 1
                        double d0 = 0.0, d1 = 0.0;
                        const int kbase = blk * 128 + b32 * 32;
                        for (int k = 0; k < 16; ++k)
                            d0 += (double)bf16_to_f32(xr[kbase + k]) * (double)qv[k];
                        for (int k = 0; k < 16; ++k)
                            d1 += (double)bf16_to_f32(xr[kbase + 16 + k]) * (double)qv[16 + k];
                        a = std::fma((double)sc0, d0, a);
                        a = std::fma((double)sc1, d1, a);
                    }
                }
                return a;
            };
            const double g = (double)Drow[(size_t)e * N2 + c] * eval_col(c) + (double)Bias[(size_t)e * N2 + c];
            const double u = (double)Drow[(size_t)e * N2 + I + c] * eval_col(I + c) + (double)Bias[(size_t)e * N2 + I + c];
            const float gv = bf16_to_f32(bf16_from_f32((float)g));
            const float uv = bf16_to_f32(bf16_from_f32((float)u));
            const float act = (gv / (1.0f + std::exp(-gv))) * uv;
            ref[(size_t)p * I + c] = act;
            (void)acc;
        }
    }

    void* pX = D.alloc(X.size() * 2);
    void* pW = D.alloc(W.size() * 4);
    void* pU = D.alloc(U.size() * 2);
    void* pD = D.alloc(Drow.size() * 4);
    void* pB = D.alloc(Bias.size() * 4);
    void* pIds = D.alloc(Ids.size() * 4);
    void* pOut = D.alloc((size_t)P * I * 2);
    std::memcpy(pX, X.data(), X.size() * 2);
    std::memcpy(pW, W.data(), W.size() * 4);
    std::memcpy(pU, U.data(), U.size() * 2);
    std::memcpy(pD, Drow.data(), Drow.size() * 4);
    std::memcpy(pB, Bias.data(), Bias.size() * 4);
    std::memcpy(pIds, Ids.data(), Ids.size() * 4);

    ze_kernel_handle_t k = D.kernel("qwen4_moe_x3_gu_silu_prerot_fast");
    const uint32_t gx = (uint32_t)((I + 15) / 16), gy = (uint32_t)P;
    const std::vector<const void*> ptrs = {pX, pW, pU, pD, pB, pIds, pOut};
    const std::vector<int> ints = {I, K, E, in_div};
    D.launch(k, 128, gx, gy, ptrs, ints);

    const uint16_t* got = (const uint16_t*)pOut;
    CaseStats st;
    cmp_bf16(got, ref, ref.size(), 0.03, &st, "gu_fast");
    // invalid expert rows must be zero
    int zbad = 0;
    for (int p = 0; p < P; ++p) {
        if (Ids[p] >= 0 && Ids[p] < E) continue;
        for (int c = 0; c < I; ++c) if (got[(size_t)p * I + c] != 0) zbad++;
    }
    const bool ok = st.bad == 0 && st.nonfinite == 0 && zbad == 0;
    std::printf("  %-32s P=%3d I=%3d K=%4d E=%2d zero_bad=%d exact=%d/%d max_rel=%.3g bad=%d %s\n",
                "x3_gu_silu_prerot_fast", P, I, K, E, zbad, st.exact, st.total, st.max_rel,
                st.bad + st.nonfinite, ok ? "PASS" : "FAIL");
    if (verbose) {
        double ms = 0.0;
        D.launch_timed(k, 128, gx, gy, ptrs, ints, 10, &ms);
        std::printf("    timing: %.3f ms/launch\n", ms);
    }
    zeKernelDestroy(k);
    zeMemFree(D.ctx, pX); zeMemFree(D.ctx, pW); zeMemFree(D.ctx, pU);
    zeMemFree(D.ctx, pD); zeMemFree(D.ctx, pB); zeMemFree(D.ctx, pIds); zeMemFree(D.ctx, pOut);
    return ok;
}

bool run_fast_down_case(Dev& D, int M, int N, int K, int E, bool verbose) {
    const int P = M * 8;
    const int w_rows = (K / 32) * 3;
    const int k64 = K / 64;
    std::vector<uint16_t> Act((size_t)P * K);
    std::vector<uint32_t> W((size_t)E * w_rows * N);
    std::vector<uint16_t> U((size_t)E * k64 * N);
    std::vector<float> Drow((size_t)E * N), Bias((size_t)E * N);
    std::vector<int> Ids(P);
    std::vector<float> Weights(P);
    std::vector<uint16_t> ShOut((size_t)M * N);
    std::vector<float> ShGate(M);
    for (auto& v : Act) v = bf16_from_f32(0.5f * rnd_sym());
    for (auto& v : W) v = rnd();
    for (auto& v : U) v = (uint16_t)rnd();
    for (auto& v : Drow) v = 3e-4f * (0.5f + rnd_unit());
    for (auto& v : Bias) v = 0.05f * rnd_sym();
    for (int i = 0; i < P; ++i) Ids[i] = (int)(rnd() % (uint32_t)E);
    if (P > 3) Ids[3] = E; // sentinel
    for (auto& v : Weights) v = 0.15f * rnd_unit();
    for (auto& v : ShOut) v = bf16_from_f32(0.5f * rnd_sym());
    for (auto& v : ShGate) v = 0.3f + 0.5f * rnd_unit();

    std::vector<float> ref((size_t)M * N);
    for (int m = 0; m < M; ++m) {
        for (int col = 0; col < N; ++col) {
            double sum = 0.0;
            for (int ek = 0; ek < 8; ++ek) {
                const int p = m * 8 + ek;
                const int e = Ids[p];
                if (e < 0 || e >= E) continue;
                const uint16_t* xr = &Act[(size_t)p * K];
                double a = 0.0;
                for (int blk = 0; blk < K / 128; ++blk) {
                    const int wk0 = blk * 12;
                    const int uk0 = blk * 2;
                    const uint16_t u0 = U[((size_t)e * k64 + uk0) * N + col];
                    const uint16_t u1 = U[((size_t)e * k64 + uk0 + 1) * N + col];
                    for (int b32 = 0; b32 < 4; ++b32) {
                        const uint16_t u4 = (b32 < 2) ? u0 : u1;
                        const int sh0 = (b32 & 1) * 8;
                        const double sc0 = (double)(((u4 >> sh0) & 0xFu) + 1u);
                        const double sc1 = (double)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
                        int qv[32];
                        unpack_x3_k32(W[((size_t)e * w_rows + wk0 + b32 * 3 + 0) * N + col],
                                      W[((size_t)e * w_rows + wk0 + b32 * 3 + 1) * N + col],
                                      W[((size_t)e * w_rows + wk0 + b32 * 3 + 2) * N + col],
                                      1, 1, qv);
                        double d0 = 0.0, d1 = 0.0;
                        const int kbase = blk * 128 + b32 * 32;
                        for (int k = 0; k < 16; ++k)
                            d0 += (double)bf16_to_f32(xr[kbase + k]) * (double)qv[k];
                        for (int k = 0; k < 16; ++k)
                            d1 += (double)bf16_to_f32(xr[kbase + 16 + k]) * (double)qv[16 + k];
                        a = std::fma(sc0, d0, a);
                        a = std::fma(sc1, d1, a);
                    }
                }
                const float out_e = bf16_to_f32(bf16_from_f32(
                    (float)std::fma(a, (double)Drow[(size_t)e * N + col], (double)Bias[(size_t)e * N + col])));
                sum += (double)out_e * (double)Weights[p];
            }
            const float sh = bf16_to_f32(ShOut[(size_t)m * N + col]) * ShGate[m];
            ref[(size_t)m * N + col] = (float)sum + sh;
        }
    }

    void* pAct = D.alloc(Act.size() * 2);
    void* pW = D.alloc(W.size() * 4);
    void* pU = D.alloc(U.size() * 2);
    void* pD = D.alloc(Drow.size() * 4);
    void* pB = D.alloc(Bias.size() * 4);
    void* pIds = D.alloc(Ids.size() * 4);
    void* pWt = D.alloc(Weights.size() * 4);
    void* pSh = D.alloc(ShOut.size() * 2);
    void* pSg = D.alloc(ShGate.size() * 4);
    void* pOut = D.alloc((size_t)M * N * 2);
    std::memcpy(pAct, Act.data(), Act.size() * 2);
    std::memcpy(pW, W.data(), W.size() * 4);
    std::memcpy(pU, U.data(), U.size() * 2);
    std::memcpy(pD, Drow.data(), Drow.size() * 4);
    std::memcpy(pB, Bias.data(), Bias.size() * 4);
    std::memcpy(pIds, Ids.data(), Ids.size() * 4);
    std::memcpy(pWt, Weights.data(), Weights.size() * 4);
    std::memcpy(pSh, ShOut.data(), ShOut.size() * 2);
    std::memcpy(pSg, ShGate.data(), ShGate.size() * 4);

    ze_kernel_handle_t k = D.kernel("qwen4_moe_x3_down_red_prerot_fast");
    const uint32_t gx = (uint32_t)((N + 15) / 16), gy = (uint32_t)M;
    const std::vector<const void*> ptrs = {pAct, pW, pU, pD, pB, pIds, pWt, pSh, pSg, pOut};
    const std::vector<int> ints = {N, K, E};
    D.launch(k, 256, gx, gy, ptrs, ints);

    const uint16_t* got = (const uint16_t*)pOut;
    CaseStats st;
    cmp_bf16(got, ref, ref.size(), 0.03, &st, "down_fast");
    const bool ok = st.bad == 0 && st.nonfinite == 0;
    std::printf("  %-32s M=%2d N=%4d K=%4d E=%2d exact=%d/%d max_rel=%.3g bad=%d %s\n",
                "x3_down_red_prerot_fast", M, N, K, E, st.exact, st.total, st.max_rel,
                st.bad + st.nonfinite, ok ? "PASS" : "FAIL");
    if (verbose) {
        double ms = 0.0;
        D.launch_timed(k, 256, gx, gy, ptrs, ints, 10, &ms);
        std::printf("    timing: %.3f ms/launch\n", ms);
    }
    zeKernelDestroy(k);
    zeMemFree(D.ctx, pAct); zeMemFree(D.ctx, pW); zeMemFree(D.ctx, pU);
    zeMemFree(D.ctx, pD); zeMemFree(D.ctx, pB); zeMemFree(D.ctx, pIds);
    zeMemFree(D.ctx, pWt); zeMemFree(D.ctx, pSh); zeMemFree(D.ctx, pSg); zeMemFree(D.ctx, pOut);
    return ok;
}

// ---------------------------------------------------------------------------
// 4. Grouped M=2..8 XeBit3 SG8 verify oracle (PR #145 group-table layout)
// ---------------------------------------------------------------------------
std::vector<int> make_unique_ids(int M, int E, int top_k) {
    // Router top-k selects distinct experts per token. The grouped [3*64] table stores one
    // top-k slot nibble per token per unique expert, so duplicates inside a token are not
    // representable (and cannot occur from top-k routing).
    std::vector<int> ids((size_t)M * top_k);
    std::vector<int> pool(E);
    for (int i = 0; i < E; ++i) pool[i] = i;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const int j = k + (int)(rnd() % (uint32_t)(E - k));
            std::swap(pool[k], pool[j]);
            ids[(size_t)m * top_k + k] = pool[k];
        }
    }
    return ids;
}

std::vector<int> make_grp_cpu(const std::vector<int>& Ids, int M, int top_k, int E, int gs) {
    std::vector<int> Grp((size_t)3 * gs, 0);
    for (int i = 0; i < gs; ++i) { Grp[i] = -1; Grp[gs + i] = 0; Grp[2 * gs + i] = 0; }
    const int P = M * top_k;
    int n = 0;
    for (int q = 0; q < P && q < gs; ++q) {
        const int idq = Ids[q];
        const int e = (idq >= 0 && idq < E) ? idq : -1;
        if (e < 0) continue;
        bool lead = true;
        for (int j = 0; j < q; ++j) {
            const int idj = Ids[j];
            const int ej = (idj >= 0 && idj < E) ? idj : -1;
            if (ej == e) { lead = false; break; }
        }
        if (!lead) continue;
        uint32_t mask = 0, slot = 0;
        for (int j = q; j < P; ++j) {
            const int idj = Ids[j];
            const int ej = (idj >= 0 && idj < E) ? idj : -1;
            if (ej == e) {
                const int t = j / top_k;
                mask |= 1u << t;
                slot |= (uint32_t)(j - t * top_k) << (4 * t);
            }
        }
        Grp[n] = e; Grp[gs + n] = (int)mask; Grp[2 * gs + n] = (int)slot;
        ++n;
    }
    return Grp;
}

bool check_group_kernel(Dev& D, const std::vector<int>& Ids, const std::vector<int>& grp_cpu,
                        int M, int top_k, int E, int gs, void** pGrp_out, bool verbose) {
    const int P = M * top_k;
    std::vector<int> grp_gpu(grp_cpu.size(), 0);
    void* pIds = D.alloc(Ids.size() * 4);
    void* pGrp = D.alloc(grp_cpu.size() * 4);
    std::memcpy(pIds, Ids.data(), Ids.size() * 4);
    ze_kernel_handle_t kg = D.kernel("qwen4_moe_group_m8");
    const std::vector<const void*> ptrs = {pIds, pGrp};
    const std::vector<int> ints = {P, E, top_k};
    D.launch(kg, (uint32_t)gs, 1, 1, ptrs, ints);
    std::memcpy(grp_gpu.data(), pGrp, grp_gpu.size() * 4);
    int bad = 0;
    for (size_t i = 0; i < grp_cpu.size(); ++i) if (grp_gpu[i] != grp_cpu[i]) {
        if (bad < 3) std::printf("  group kernel mismatch idx=%zu exp=%d got=%d\n", i, grp_cpu[i], grp_gpu[i]);
        ++bad;
    }
    const bool ok = bad == 0;
    std::printf("  %-32s M=%d P=%d E=%d gs=%d groups_bad=%d %s\n",
                "qwen4_moe_group_m8", M, P, E, gs, bad, ok ? "PASS" : "FAIL");
    zeKernelDestroy(kg);
    zeMemFree(D.ctx, pIds);
    if (pGrp_out) *pGrp_out = pGrp;
    else zeMemFree(D.ctx, pGrp);
    (void)verbose;
    return ok;
}

bool run_grp_gu_case(Dev& D, int M, int I, int K, int E, bool verbose) {
    const int P = M * 8;
    const int N2 = 2 * I;
    const int w_rows = (K / 32) * 3;
    const int k64 = K / 64;
    std::vector<uint16_t> X((size_t)M * K);
    std::vector<uint32_t> W((size_t)E * w_rows * N2);
    std::vector<uint16_t> U((size_t)E * k64 * N2);
    std::vector<float> Drow((size_t)E * N2), Bias((size_t)E * N2);
    std::vector<int> Ids(P);
    for (auto& v : X) v = bf16_from_f32(0.5f * rnd_sym());
    for (auto& v : W) v = rnd();
    for (auto& v : U) v = (uint16_t)rnd();
    for (auto& v : Drow) v = 3e-4f * (0.5f + rnd_unit());
    for (auto& v : Bias) v = 0.05f * rnd_sym();
    // Repeated experts across tokens exercise grouping; each token has distinct top-k experts
    // (as produced by the router), which the bitmask/nibble group table requires.
    Ids = make_unique_ids(M, E, 8);

    std::vector<float> ref((size_t)P * I);
    for (int p = 0; p < P; ++p) {
        const int e = Ids[p];
        const uint16_t* xr = &X[(size_t)(p / 8) * K];
        for (int c = 0; c < I; ++c) {
            auto eval_col = [&](int col) -> double {
                double a = 0.0;
                for (int blk = 0; blk < K / 128; ++blk) {
                    const int wk0 = blk * 12, uk0 = blk * 2;
                    const uint16_t u0 = U[((size_t)e * k64 + uk0) * N2 + col];
                    const uint16_t u1 = U[((size_t)e * k64 + uk0 + 1) * N2 + col];
                    for (int b32 = 0; b32 < 4; ++b32) {
                        const uint16_t u4 = (b32 < 2) ? u0 : u1;
                        const int sh0 = (b32 & 1) * 8;
                        const double sc0 = (double)(((u4 >> sh0) & 0xFu) + 1u);
                        const double sc1 = (double)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
                        int qv[32];
                        unpack_x3_k32(W[((size_t)e * w_rows + wk0 + b32 * 3 + 0) * N2 + col],
                                      W[((size_t)e * w_rows + wk0 + b32 * 3 + 1) * N2 + col],
                                      W[((size_t)e * w_rows + wk0 + b32 * 3 + 2) * N2 + col],
                                      1, 1, qv);
                        double d0 = 0.0, d1 = 0.0;
                        const int kbase = blk * 128 + b32 * 32;
                        for (int k = 0; k < 16; ++k) d0 += (double)bf16_to_f32(xr[kbase + k]) * (double)qv[k];
                        for (int k = 0; k < 16; ++k) d1 += (double)bf16_to_f32(xr[kbase + 16 + k]) * (double)qv[16 + k];
                        a = std::fma(sc0, d0, a);
                        a = std::fma(sc1, d1, a);
                    }
                }
                return a;
            };
            const double g = (double)Drow[(size_t)e * N2 + c] * eval_col(c) + (double)Bias[(size_t)e * N2 + c];
            const double u = (double)Drow[(size_t)e * N2 + I + c] * eval_col(I + c) + (double)Bias[(size_t)e * N2 + I + c];
            const float gv = bf16_to_f32(bf16_from_f32((float)g));
            const float uv = bf16_to_f32(bf16_from_f32((float)u));
            ref[(size_t)p * I + c] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
    }

    std::vector<int> grp_cpu = make_grp_cpu(Ids, M, 8, E, 64);
    void* pGrp = nullptr;
    bool ok = check_group_kernel(D, Ids, grp_cpu, M, 8, E, 64, &pGrp, false);

    void* pX = D.alloc(X.size() * 2);
    void* pW = D.alloc(W.size() * 4);
    void* pU = D.alloc(U.size() * 2);
    void* pD = D.alloc(Drow.size() * 4);
    void* pB = D.alloc(Bias.size() * 4);
    void* pIds = D.alloc(Ids.size() * 4);
    void* pOutFast = D.alloc((size_t)P * I * 2);
    void* pOutGrp = D.alloc((size_t)P * I * 2);
    std::memcpy(pX, X.data(), X.size() * 2);
    std::memcpy(pW, W.data(), W.size() * 4);
    std::memcpy(pU, U.data(), U.size() * 2);
    std::memcpy(pD, Drow.data(), Drow.size() * 4);
    std::memcpy(pB, Bias.data(), Bias.size() * 4);
    std::memcpy(pIds, Ids.data(), Ids.size() * 4);

    const uint32_t gx = (uint32_t)((I + 15) / 16);
    {
        ze_kernel_handle_t k = D.kernel("qwen4_moe_x3_gu_silu_prerot_fast");
        const std::vector<const void*> ptrs = {pX, pW, pU, pD, pB, pIds, pOutFast};
        const std::vector<int> ints = {I, K, E, 8};
        D.launch(k, 128, gx, (uint32_t)P, ptrs, ints);
        zeKernelDestroy(k);
    }
    {
        ze_kernel_handle_t k = D.kernel("qwen4_moe_x3_gu_silu_bf16_xmx_grp_routed");
        const std::vector<const void*> ptrs = {pX, pW, pU, pD, pB, pGrp, pOutGrp};
        const std::vector<int> ints = {I, K, M};
        D.launch(k, 128, gx, (uint32_t)P, ptrs, ints);
        if (verbose) {
            double ms = 0.0;
            D.launch_timed(k, 128, gx, (uint32_t)P, ptrs, ints, 10, &ms);
            std::printf("    timing: %.3f ms/launch\n", ms);
        }
        zeKernelDestroy(k);
    }
    const uint16_t* got_fast = (const uint16_t*)pOutFast;
    const uint16_t* got_grp = (const uint16_t*)pOutGrp;
    CaseStats st;
    cmp_bf16(got_grp, ref, ref.size(), 0.03, &st, "gu_grp");
    int bitdiff = 0;
    for (size_t i = 0; i < (size_t)P * I; ++i) if (got_grp[i] != got_fast[i]) ++bitdiff;
    ok = ok && st.bad == 0 && st.nonfinite == 0 && bitdiff == 0;
    std::printf("  %-32s M=%d P=%3d I=%3d K=%4d E=%2d bitdiff=%d exact=%d/%d max_rel=%.3g bad=%d %s\n",
                "x3_gu_silu_bf16_xmx_grp_routed", M, P, I, K, E, bitdiff, st.exact, st.total,
                st.max_rel, st.bad + st.nonfinite, ok ? "PASS" : "FAIL");
    zeMemFree(D.ctx, pX); zeMemFree(D.ctx, pW); zeMemFree(D.ctx, pU);
    zeMemFree(D.ctx, pD); zeMemFree(D.ctx, pB); zeMemFree(D.ctx, pIds);
    zeMemFree(D.ctx, pOutFast); zeMemFree(D.ctx, pOutGrp); zeMemFree(D.ctx, pGrp);
    return ok;
}

bool run_grp_down_case(Dev& D, int M, int N, int K, int E, bool verbose) {
    const int P = M * 8;
    const int w_rows = (K / 32) * 3;
    const int k64 = K / 64;
    std::vector<uint16_t> Act((size_t)P * K);
    std::vector<uint32_t> W((size_t)E * w_rows * N);
    std::vector<uint16_t> U((size_t)E * k64 * N);
    std::vector<float> Drow((size_t)E * N), Bias((size_t)E * N);
    std::vector<int> Ids(P);
    std::vector<float> Weights(P);
    std::vector<uint16_t> ShOut((size_t)M * N);
    std::vector<float> ShGate(M);
    for (auto& v : Act) v = bf16_from_f32(0.5f * rnd_sym());
    for (auto& v : W) v = rnd();
    for (auto& v : U) v = (uint16_t)rnd();
    for (auto& v : Drow) v = 3e-4f * (0.5f + rnd_unit());
    for (auto& v : Bias) v = 0.05f * rnd_sym();
    Ids = make_unique_ids(M, E, 8);
    if (P > 5) Ids[5] = -1; // invalid pair: fast sets zero, grouped omits it
    for (auto& v : Weights) v = 0.15f * rnd_unit();
    for (auto& v : ShOut) v = bf16_from_f32(0.5f * rnd_sym());
    for (auto& v : ShGate) v = 0.3f + 0.5f * rnd_unit();

    std::vector<float> ref((size_t)M * N);
    for (int m = 0; m < M; ++m) for (int col = 0; col < N; ++col) {
        double sum = 0.0;
        for (int ek = 0; ek < 8; ++ek) {
            const int p = m * 8 + ek, e = Ids[p];
            if (e < 0 || e >= E) continue;
            const uint16_t* xr = &Act[(size_t)p * K];
            double a = 0.0;
            for (int blk = 0; blk < K / 128; ++blk) {
                const int wk0 = blk * 12, uk0 = blk * 2;
                const uint16_t u0 = U[((size_t)e * k64 + uk0) * N + col];
                const uint16_t u1 = U[((size_t)e * k64 + uk0 + 1) * N + col];
                for (int b32 = 0; b32 < 4; ++b32) {
                    const uint16_t u4 = (b32 < 2) ? u0 : u1;
                    const int sh0 = (b32 & 1) * 8;
                    const double sc0 = (double)(((u4 >> sh0) & 0xFu) + 1u);
                    const double sc1 = (double)(((u4 >> (sh0 + 4)) & 0xFu) + 1u);
                    int qv[32];
                    unpack_x3_k32(W[((size_t)e * w_rows + wk0 + b32 * 3 + 0) * N + col],
                                  W[((size_t)e * w_rows + wk0 + b32 * 3 + 1) * N + col],
                                  W[((size_t)e * w_rows + wk0 + b32 * 3 + 2) * N + col], 1, 1, qv);
                    double d0 = 0.0, d1 = 0.0;
                    const int kbase = blk * 128 + b32 * 32;
                    for (int k = 0; k < 16; ++k) d0 += (double)bf16_to_f32(xr[kbase + k]) * (double)qv[k];
                    for (int k = 0; k < 16; ++k) d1 += (double)bf16_to_f32(xr[kbase + 16 + k]) * (double)qv[16 + k];
                    a = std::fma(sc0, d0, a);
                    a = std::fma(sc1, d1, a);
                }
            }
            const float out_e = bf16_to_f32(bf16_from_f32(
                (float)std::fma(a, (double)Drow[(size_t)e * N + col], (double)Bias[(size_t)e * N + col])));
            sum += (double)out_e * (double)Weights[p];
        }
        const float sh = bf16_to_f32(ShOut[(size_t)m * N + col]) * ShGate[m];
        ref[(size_t)m * N + col] = (float)sum + sh;
    }

    std::vector<int> grp_cpu = make_grp_cpu(Ids, M, 8, E, 64);
    void* pGrp = nullptr;
    bool ok = check_group_kernel(D, Ids, grp_cpu, M, 8, E, 64, &pGrp, false);

    void* pAct = D.alloc(Act.size() * 2);
    void* pW = D.alloc(W.size() * 4);
    void* pU = D.alloc(U.size() * 2);
    void* pD = D.alloc(Drow.size() * 4);
    void* pB = D.alloc(Bias.size() * 4);
    void* pIds = D.alloc(Ids.size() * 4);
    void* pWt = D.alloc(Weights.size() * 4);
    void* pSh = D.alloc(ShOut.size() * 2);
    void* pSg = D.alloc(ShGate.size() * 4);
    void* pOutFast = D.alloc((size_t)M * N * 2);
    void* pOutGrp = D.alloc((size_t)M * N * 2);
    std::memcpy(pAct, Act.data(), Act.size() * 2);
    std::memcpy(pW, W.data(), W.size() * 4);
    std::memcpy(pU, U.data(), U.size() * 2);
    std::memcpy(pD, Drow.data(), Drow.size() * 4);
    std::memcpy(pB, Bias.data(), Bias.size() * 4);
    std::memcpy(pIds, Ids.data(), Ids.size() * 4);
    std::memcpy(pWt, Weights.data(), Weights.size() * 4);
    std::memcpy(pSh, ShOut.data(), ShOut.size() * 2);
    std::memcpy(pSg, ShGate.data(), ShGate.size() * 4);

    const uint32_t gx = (uint32_t)((N + 15) / 16);
    {
        ze_kernel_handle_t k = D.kernel("qwen4_moe_x3_down_red_prerot_fast");
        const std::vector<const void*> ptrs = {pAct, pW, pU, pD, pB, pIds, pWt, pSh, pSg, pOutFast};
        const std::vector<int> ints = {N, K, E};
        D.launch(k, 256, gx, (uint32_t)M, ptrs, ints);
        zeKernelDestroy(k);
    }
    {
        ze_kernel_handle_t k = D.kernel("qwen4_moe_x3_down_bf16_xmx_grp_routed");
        const std::vector<const void*> ptrs = {pAct, pW, pU, pD, pB, pSh, pIds, pGrp, pWt, pSg, pOutGrp};
        const std::vector<int> ints = {N, K, E, M};
        D.launch(k, 256, gx, 1, ptrs, ints);
        if (verbose) {
            double ms = 0.0;
            D.launch_timed(k, 256, gx, 1, ptrs, ints, 10, &ms);
            std::printf("    timing: %.3f ms/launch\n", ms);
        }
        zeKernelDestroy(k);
    }
    const uint16_t* got_fast = (const uint16_t*)pOutFast;
    const uint16_t* got_grp = (const uint16_t*)pOutGrp;
    CaseStats st;
    cmp_bf16(got_grp, ref, ref.size(), 0.03, &st, "down_grp");
    int bitdiff = 0;
    for (size_t i = 0; i < (size_t)M * N; ++i) if (got_grp[i] != got_fast[i]) ++bitdiff;
    ok = ok && st.bad == 0 && st.nonfinite == 0 && bitdiff == 0;
    std::printf("  %-32s M=%d N=%4d K=%4d E=%2d bitdiff=%d exact=%d/%d max_rel=%.3g bad=%d %s\n",
                "x3_down_bf16_xmx_grp_routed", M, N, K, E, bitdiff, st.exact, st.total,
                st.max_rel, st.bad + st.nonfinite, ok ? "PASS" : "FAIL");
    zeMemFree(D.ctx, pAct); zeMemFree(D.ctx, pW); zeMemFree(D.ctx, pU);
    zeMemFree(D.ctx, pD); zeMemFree(D.ctx, pB); zeMemFree(D.ctx, pIds);
    zeMemFree(D.ctx, pWt); zeMemFree(D.ctx, pSh); zeMemFree(D.ctx, pSg);
    zeMemFree(D.ctx, pOutFast); zeMemFree(D.ctx, pOutGrp); zeMemFree(D.ctx, pGrp);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <qwen4_moe_kernels_dg2.bin> [qwen4_moe_kernels_decode128_dg2.bin]\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    D.module(argv[1]);
    int fail = 0, total = 0;
    auto run = [&](bool ok) { ++total; if (!ok) ++fail; };

    std::printf("\n==== DG2 SG8 MoE W3A8 tile64/tile128 oracle ====\n");
    // M=29-like (232 pairs / ~160 experts), gate_up shape and down shape + Perm.
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16", 64, 232, 256, 1024, 2048, false, 0, false, true, true));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16", 64, 232, 256, 2048, 512, true, 0, false, true, false));
    // Tails: N=789 (lane + 256-col tail), K=192 (64 tail), sentinel tile.
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16", 64, 37, 11, 789, 192, false, 1, false, true, false));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16", 64, 37, 11, 789, 192, false, 1, false, false, false));
    // Multi-row-block len=50 (>8 rows) and K=64.
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16", 64, 50, 4, 300, 64, true, 0, true, true, false));
    // tile128 with len=120 (>64 rows), N tail.
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile128_bf16", 128, 120, 4, 520, 128, true, 0, true, true, false));
    // T13 opt-in r32 variants: 32-row weight-unpack reuse must match the same CPU oracle.
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16_r32", 64, 232, 256, 1024, 2048, false, 0, false, true, true));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16_r32", 64, 232, 256, 2048, 512, true, 0, false, true, false));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16_r32", 64, 37, 11, 789, 192, false, 1, false, true, false));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16_r32", 64, 37, 11, 789, 192, false, 1, false, false, false));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile64_bf16_r32", 64, 50, 4, 300, 64, true, 0, true, true, false));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile128_bf16_r32", 128, 120, 4, 520, 128, true, 0, true, true, false));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile128_bf16_r32", 128, 512, 4, 260, 256, false, 1, true, true, false));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile128_bf16_r32_pk", 128, 120, 4, 520, 128, true, 0, true, true, false));
    run(run_tile_case(D, "qwen4_moe_w3a8_dpas_tile128_bf16_r32_pk", 128, 512, 4, 260, 256, false, 1, true, true, false));

    std::printf("\n==== DG2 SG8 MoE W3A8 fused gate_up+SiLU+Had128+actq8 oracle ====\n");
    run(run_fused_case(D, "qwen4_moe_w3a8_gu_silu_had128_actq8_i512", 512, 64, 29, 8, 2048, 0, true));
    run(run_fused_case(D, "qwen4_moe_w3a8_gu_silu_had128_actq8_i512", 512, 64, 47, 4, 192, 0, false));
    run(run_fused_case(D, "qwen4_moe_w3a8_gu_silu_had128_actq8_i512_pk", 512, 64, 29, 8, 2048, 0, false));
    run(run_fused_case(D, "qwen4_moe_w3a8_gu_silu_had128_actq8_i512_pk", 512, 64, 47, 4, 192, 0, false));
    run(run_fused_case(D, "qwen4_moe_w3a8_gu_silu_had128_actq8_i512_pk", 512, 128, 160, 4, 256, 0, false));
    // vr > 32 exercises the two-half path (rows 32..63 then 0..31).
    run(run_fused_case(D, "qwen4_moe_w3a8_gu_silu_had128_actq8_i640", 640, 64, 37, 4, 128, 0, false));
    run(run_fused_case(D, "qwen4_moe_w3a8_gu_silu_had128_actq8_i640", 640, 64, 9, 4, 512, 0, false));

    std::printf("\n==== DG2 SG8 MoE fast decode oracle (bf16 SG8 dpas.8x1) ====\n");
    run(run_fast_gu_case(D, 24, 512, 2048, 16, 8, true));
    run(run_fast_gu_case(D, 17, 640, 512, 16, 8, false));
    run(run_fast_down_case(D, 1, 2048, 512, 16, true));
    run(run_fast_down_case(D, 2, 784, 256, 16, false));

    auto run_grouped_suite = [&](bool verbose) {
        run(run_grp_gu_case(D, 2, 512, 2048, 16, false));
        run(run_grp_gu_case(D, 8, 512, 2048, 16, verbose));
        run(run_grp_gu_case(D, 5, 512, 2048, 16, false));
        run(run_grp_gu_case(D, 8, 640, 512, 16, false));
        run(run_grp_down_case(D, 2, 2048, 512, 16, false));
        run(run_grp_down_case(D, 8, 2048, 512, 16, verbose));
        run(run_grp_down_case(D, 5, 784, 256, 16, false));
    };
    std::printf("\n==== DG2 SG8 MoE grouped M=2..8 verify oracle (PR #145 layout, 256-GRF) ====\n");
    run_grouped_suite(true);
    if (argc >= 3) {
        D.module(argv[2]);
        std::printf("\n==== DG2 SG8 MoE grouped M=2..8 verify oracle (decode128 module) ====\n");
        run_grouped_suite(false);
    }

    std::printf("\n==== SUMMARY ====\n%d/%d cases FAILED\n", fail, total);
    return fail ? 1 : 0;
}
