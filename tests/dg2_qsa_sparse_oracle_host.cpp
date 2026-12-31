// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Bit-exact parity oracle for the DG2 QSA decode kernels:
//   * qwen4_qsa_sparse_attn_stage1_i8: loads the old and new DG2 modules
//     (128-GRF decode128 and 256-GRF ops), launches the kernel on identical
//     synthetic Q / INT8 K,V / scales / positions / sel_groups across tail
//     lengths, split counts, holes, all-empty/padding, M>1, GQA<=8 and GQA>8
//     head_base passes, and compares Mid_o / Mid_ml bit-for-bit (memcmp).
//   * qwen4_qsa_topk512_select (+ _hist/_collect routing): compares old-vs-new
//     output groups bit-for-bit across whole/SLM, local-collect and ghist rows,
//     aligned/unaligned strides, M>1, duplicate/tie-heavy rows, and checks
//     ghist re-zeroing and selected-group validity.
// Also prints kernel spill/local/reqSG and fails if the stage1 kernel spills or
// if the topk select spill/SLM footprint changes (topk is kept at baseline).
//
// Usage: host <old128.bin> <new128.bin> <old256.bin> <new256.bin>

#include <level_zero/ze_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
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
float rnd_sym() { return rnd_unit() * 2.0f - 1.0f; }
uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

struct L0 {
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
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = buf.size();
        md.pInputModule = reinterpret_cast<const uint8_t*>(buf.data());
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

    void* alloc(size_t bytes) {
        ze_device_mem_alloc_desc_t dd{};
        dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        dd.ordinal = 0;
        void* p = nullptr;
        check(zeMemAllocDevice(ctx, &dd, bytes ? bytes : 64, 64, dev, &p), "alloc");
        return p;
    }
    void copy(void* dst, const void* src, size_t bytes) {
        if (!bytes) return;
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

struct KernelInfo {
    ze_kernel_handle_t kernel = nullptr;
    ze_kernel_properties_t props{};
};

KernelInfo make_kernel(ze_module_handle_t mod, const char* name) {
    KernelInfo ki;
    ze_kernel_desc_t kd{};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = name;
    check(zeKernelCreate(mod, &kd, &ki.kernel), name);
    ki.props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    check(zeKernelGetProperties(ki.kernel, &ki.props), "zeKernelGetProperties");
    return ki;
}

void set_args(ze_kernel_handle_t k, const std::vector<std::pair<const void*, size_t>>& args) {
    uint32_t idx = 0;
    for (const auto& a : args)
        check(zeKernelSetArgumentValue(k, idx++, a.second, a.first), "set arg");
}

struct Case {
    const char* name;
    int M, Hq, Hkv, splits;
    std::vector<int> positions;
    int sel_mode;     // 0 full sorted, 1 shuffled holes, 2 partial sparse, 3 all -1
    int n_valid_hint; // for modes 1/2
};

void fill_sel(std::vector<int>& sel, int pos, int mode, int n_hint) {
    const int comp_g = (pos + 1) >> 2;
    sel.assign(512, -1);
    std::vector<int> groups(std::max(0, comp_g));
    for (int i = 0; i < comp_g; ++i) groups[i] = i;
    // deterministic shuffle
    for (int i = (int)groups.size() - 1; i > 0; --i) {
        int j = (int)(rnd() % (uint32_t)(i + 1));
        std::swap(groups[i], groups[j]);
    }
    int nv = 0;
    if (mode == 0) nv = std::min(comp_g, 512);
    else if (mode == 1) nv = std::min(comp_g, std::max(1, n_hint));
    else if (mode == 2) nv = std::min(comp_g, std::max(1, n_hint));
    else nv = 0;
    if (mode == 0) {
        for (int i = 0; i < nv; ++i) sel[i] = groups[i];
        std::sort(sel.begin(), sel.end());
    } else if (mode == 1 || mode == 2) {
        // Scatter valid groups across the 512 slots, keeping -1 holes/padding.
        std::vector<int> slots(512);
        for (int i = 0; i < 512; ++i) slots[i] = i;
        for (int i = 511; i > 0; --i) {
            int j = (int)(rnd() % (uint32_t)(i + 1));
            std::swap(slots[i], slots[j]);
        }
        for (int i = 0; i < nv; ++i) sel[slots[i]] = groups[i];
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <old128.bin> <new128.bin> <old256.bin> <new256.bin>\n", argv[0]);
        return 2;
    }
    L0 L;
    L.init();

    struct ModPair {
        const char* tag;
        ze_module_handle_t oldm;
        ze_module_handle_t newm;
    };
    ModPair mods[2] = {
        {"128-GRF decode128", L.module(argv[1]), L.module(argv[2])},
        {"256-GRF ops",       L.module(argv[3]), L.module(argv[4])},
    };

    int failures = 0;
    for (int mi = 0; mi < 2; ++mi) {
        KernelInfo ko = make_kernel(mods[mi].oldm, "qwen4_qsa_sparse_attn_stage1_i8");
        KernelInfo kn = make_kernel(mods[mi].newm, "qwen4_qsa_sparse_attn_stage1_i8");
        std::printf("[%s] kernel properties:\n", mods[mi].tag);
        std::printf("  old: spill=%u private=%u local=%u maxSG=%u reqSG=%u\n",
                    ko.props.spillMemSize, ko.props.privateMemSize, ko.props.localMemSize,
                    ko.props.maxSubgroupSize, ko.props.requiredSubgroupSize);
        std::printf("  new: spill=%u private=%u local=%u reqSG=%u\n",
                    kn.props.spillMemSize, kn.props.privateMemSize, kn.props.localMemSize,
                    kn.props.requiredSubgroupSize);
        if (kn.props.spillMemSize != 0) {
            std::printf("  FAIL new kernel spill=%u != 0\n", kn.props.spillMemSize);
            ++failures;
        }
        if (kn.props.localMemSize != 8576) {
            std::printf("  FAIL new kernel local=%u != 8576\n", kn.props.localMemSize);
            ++failures;
        }
        if (kn.props.privateMemSize != 0) {
            std::printf("  FAIL new kernel private=%u != 0\n", kn.props.privateMemSize);
            ++failures;
        }
        zeKernelDestroy(ko.kernel);
        zeKernelDestroy(kn.kernel);
    }

    const int max_seq = 65536;
    const int D = 256;
    const int Hkv_data = 2; // shared cache supports all test Hkv<=2
    const float scale = 1.0f / 16.0f;
    std::vector<int8_t> k_cache((size_t)max_seq * Hkv_data * D);
    std::vector<int8_t> v_cache(k_cache.size());
    for (auto& x : k_cache) x = (int8_t)(rnd() & 0xFF);
    for (auto& x : v_cache) x = (int8_t)(rnd() & 0xFF);
    std::vector<float> k_scale((size_t)max_seq * Hkv_data);
    std::vector<float> v_scale(k_scale.size());
    for (auto& x : k_scale) x = 0.004f + 0.008f * rnd_unit();
    for (auto& x : v_scale) x = 0.01f + 0.03f * rnd_unit();

    void* dK = L.alloc(k_cache.size());
    void* dV = L.alloc(v_cache.size());
    void* dKS = L.alloc(k_scale.size() * 4);
    void* dVS = L.alloc(v_scale.size() * 4);
    L.copy(dK, k_cache.data(), k_cache.size());
    L.copy(dV, v_cache.data(), v_cache.size());
    L.copy(dKS, k_scale.data(), k_scale.size() * 4);
    L.copy(dVS, v_scale.data(), v_scale.size() * 4);

    std::vector<Case> cases = {
        {"prod_like_full", 1, 16, 2, 32, {45018}, 0, 512},
        {"prod_like_holes", 1, 16, 2, 32, {45018}, 1, 380},
        {"prod_like_partial", 1, 16, 2, 32, {8191}, 2, 7},
        {"tail0_holes", 1, 16, 2, 32, {8191}, 1, 350},
        {"tail1_holes", 1, 16, 2, 32, {8192}, 1, 450},
        {"tail2_holes", 1, 16, 2, 32, {8193}, 1, 300},
        {"tail3_full", 1, 16, 2, 32, {8194}, 0, 512},
        {"splits1_full", 1, 16, 2, 1, {4095}, 0, 512},
        {"splits3_holes", 1, 16, 2, 3, {4095}, 1, 411},
        {"splits7_full", 1, 16, 2, 7, {5000}, 0, 512},
        {"splits64_holes", 1, 16, 2, 64, {8191}, 1, 500},
        {"M3_mixed", 3, 16, 2, 32, {8191, 8192, 8193}, 1, 280},
        {"gqa16", 1, 32, 2, 32, {8194}, 1, 400},
        {"gqa12", 1, 24, 2, 32, {8194}, 0, 512},
        {"gqa12_hkv1", 1, 12, 1, 32, {8194}, 1, 333},
        {"gqa4", 2, 8, 2, 16, {3000, 3001}, 1, 250},
        {"gqa1", 1, 2, 2, 4, {8191}, 0, 512},
        {"pos0_tail_only", 1, 16, 2, 32, {0}, 3, 0},
        {"pos0_extra_tail", 1, 16, 2, 32, {0}, 0, 512},
        {"pos3_one_group", 1, 16, 2, 32, {3}, 0, 512},
        {"pos2051_sparse_edge", 1, 16, 2, 32, {2051}, 0, 512},
        {"pos8191_empty", 1, 16, 2, 32, {8191}, 3, 0},
        {"pos65504_full", 1, 16, 2, 32, {65504}, 0, 512},
        {"pos65504_holes", 1, 16, 2, 32, {65504}, 1, 509},
    };

    for (int mi = 0; mi < 2; ++mi) {
        KernelInfo ko = make_kernel(mods[mi].oldm, "qwen4_qsa_sparse_attn_stage1_i8");
        KernelInfo kn = make_kernel(mods[mi].newm, "qwen4_qsa_sparse_attn_stage1_i8");
        int mod_fail = 0;
        for (const auto& c : cases) {
            const int M = c.M, Hq = c.Hq, Hkv = c.Hkv, S = c.splits;
            const int gqa = Hq / Hkv;
            std::vector<uint16_t> Q((size_t)M * Hq * D);
            for (auto& x : Q) x = f32_to_bf16(rnd_sym() * 2.0f);
            std::vector<int> sel((size_t)M * 512);
            for (int m = 0; m < M; ++m) {
                std::vector<int> row;
                fill_sel(row, c.positions[m], c.sel_mode, c.n_valid_hint);
                std::memcpy(sel.data() + (size_t)m * 512, row.data(), 512 * sizeof(int));
            }
            const size_t no = (size_t)M * Hq * S * D;
            const size_t nml = (size_t)M * Hq * S * 2;
            void* dQ = L.alloc(Q.size() * 2); L.copy(dQ, Q.data(), Q.size() * 2);
            void* dSel = L.alloc(sel.size() * 4); L.copy(dSel, sel.data(), sel.size() * 4);
            void* dPos = L.alloc(c.positions.size() * 4); L.copy(dPos, c.positions.data(), c.positions.size() * 4);
            void* dOo = L.alloc(no * 4);
            void* dOm = L.alloc(no * 4);
            void* dMlo = L.alloc(nml * 4);
            void* dMlm = L.alloc(nml * 4);
            // Sentinel fill so any unwritten output is caught as a difference.
            const uint32_t sent = 0xA5A5A5A5u;
            std::vector<uint32_t> fill_o(no, sent), fill_ml(nml, sent);
            L.copy(dOo, fill_o.data(), no * 4);
            L.copy(dOm, fill_o.data(), no * 4);
            L.copy(dMlo, fill_ml.data(), nml * 4);
            L.copy(dMlm, fill_ml.data(), nml * 4);

            auto run = [&](KernelInfo& ki, void* dO, void* dMl, int hb) {
                int hq = Hq, hkv = Hkv, splits = S, base = hb;
                float sc = scale;
                set_args(ki.kernel, {
                    {&dQ, 8}, {&dK, 8}, {&dV, 8}, {&dKS, 8}, {&dVS, 8},
                    {&dSel, 8}, {&dPos, 8}, {&dO, 8}, {&dMl, 8},
                    {&hq, 4}, {&hkv, 4}, {&splits, 4}, {&sc, 4}, {&base, 4},
                });
                check(zeKernelSetGroupSize(ki.kernel, 128, 1, 1), "group size");
                ze_group_count_t gc{(uint32_t)Hkv, (uint32_t)S, (uint32_t)M};
                check(zeCommandListAppendLaunchKernel(L.list, ki.kernel, &gc, nullptr, 0, nullptr), "launch");
                L.exec();
            };
            for (int hb = 0; hb < gqa; hb += 8) {
                run(ko, dOo, dMlo, hb);
                run(kn, dOm, dMlm, hb);
            }
            std::vector<uint32_t> oo(no), om(no), mlo(nml), mlm(nml);
            L.copy(oo.data(), dOo, no * 4);
            L.copy(om.data(), dOm, no * 4);
            L.copy(mlo.data(), dMlo, nml * 4);
            L.copy(mlm.data(), dMlm, nml * 4);
            const bool ok_o = std::memcmp(oo.data(), om.data(), no * 4) == 0;
            const bool ok_ml = std::memcmp(mlo.data(), mlm.data(), nml * 4) == 0;
            size_t bad_o = 0, bad_ml = 0;
            for (size_t i = 0; i < no && !ok_o; ++i) if (oo[i] != om[i]) { if (!bad_o) std::printf("  first Mid_o diff idx=%zu old=0x%08x new=0x%08x\n", i, oo[i], om[i]); ++bad_o; }
            for (size_t i = 0; i < nml && !ok_ml; ++i) if (mlo[i] != mlm[i]) { if (!bad_ml) std::printf("  first Mid_ml diff idx=%zu old=0x%08x new=0x%08x\n", i, mlo[i], mlm[i]); ++bad_ml; }
            if (!ok_o || !ok_ml) {
                std::printf("[%s] FAIL %-22s M=%d Hq=%d Hkv=%d S=%d pos=%d mode=%d diffs o=%zu ml=%zu\n",
                            mods[mi].tag, c.name, M, Hq, Hkv, S, c.positions[0], c.sel_mode, bad_o, bad_ml);
                ++mod_fail;
            } else {
                std::printf("[%s] PASS %-22s M=%d Hq=%d Hkv=%d S=%d pos=%d mode=%d\n",
                            mods[mi].tag, c.name, M, Hq, Hkv, S, c.positions[0], c.sel_mode);
            }
            zeMemFree(L.ctx, dQ); zeMemFree(L.ctx, dSel); zeMemFree(L.ctx, dPos);
            zeMemFree(L.ctx, dOo); zeMemFree(L.ctx, dOm); zeMemFree(L.ctx, dMlo); zeMemFree(L.ctx, dMlm);
        }
        std::printf("[%s] summary: %d/%zu cases failed\n", mods[mi].tag, mod_fail, cases.size());
        failures += mod_fail;
        zeKernelDestroy(ko.kernel);
        zeKernelDestroy(kn.kernel);
    }

    // ---- qwen4_qsa_topk512_select (+ hist/collect) old-vs-new bit-exact parity ----
    {
        struct TopkCase {
            const char* name;
            int M, comp_g, stride, kind;
        };
        auto topk_hg = [](int rows, int stride) {
            if (rows <= 0 || rows > 512 || stride <= 4096) return 0;
            if (rows < 16 && stride <= 8192) return 0;
            int hg = 128 / rows;
            if (hg < 1) hg = 1;
            if (hg > 32) hg = 32;
            return hg;
        };
        auto fill_scores = [](std::vector<uint32_t>& row, int n, int kind) {
            const int stride = (int)row.size();
            for (int i = 0; i < stride; ++i) {
                uint32_t v;
                if (i >= n) {
                    v = rnd();  // poisoned tail beyond comp_g: kernels must mask it
                } else if (kind == 1) {
                    v = 0x3f800000u;  // all equal: >2048-way tie at the 512th key
                } else if (kind == 2) {
                    v = (i % 3 == 0) ? 0x40000000u : ((i % 3 == 1) ? 0x3f800000u : 0x3f000000u);
                } else if (kind == 3) {
                    v = (uint32_t)(i + 1);
                } else if (kind == 4) {
                    v = ((i & 7) == 0) ? 0x40800000u : (rnd() & 0x7fffffffu);
                } else {
                    v = rnd() & 0x7fffffffu;
                }
                row[i] = v;
            }
        };
        const std::vector<TopkCase> tcases = {
            {"whole_512", 1, 512, 512, 0},
            {"whole_513_align", 1, 513, 516, 0},
            {"whole_1024_unalign", 1, 1024, 1025, 0},
            {"whole_4096_align", 1, 4096, 4096, 0},
            {"whole_4096_ties", 1, 4096, 4096, 1},
            {"local_4097_align", 1, 4097, 4100, 0},
            {"local_4097_unalign", 1, 4097, 4099, 0},
            {"local_6000_align", 1, 6000, 6004, 0},
            {"local_8192_align", 1, 8192, 8192, 0},
            {"local_8192_unalign", 1, 8192, 8193, 0},
            {"local_8192_ties", 1, 8192, 8192, 1},
            {"ghist_8193_align", 1, 8193, 8196, 0},
            {"ghist_8193_unalign", 1, 8193, 8197, 0},
            {"ghist_16384_align", 1, 16384, 16384, 0},
            {"ghist_16384_ties", 1, 16384, 16384, 1},
            {"ghist_8193_dup3", 1, 8193, 8196, 2},
            {"ghist_9000_kind4", 1, 9000, 9003, 4},
            {"ghist_65536_align", 1, 65536, 65536, 0},
            {"M3_ghist", 3, 8193, 16388, 0},
            {"M4_ghist_unalign", 4, 9000, 9003, 0},
            {"M17_ghist", 17, 8193, 8200, 0},
            {"M17_ghist_ties", 17, 8193, 8200, 1},
        };
        for (int mi = 0; mi < 2; ++mi) {
            struct TopkK {
                KernelInfo hist, collect, select;
            };
            TopkK ko{}, kn{};
            ko.hist = make_kernel(mods[mi].oldm, "qwen4_qsa_topk512_hist");
            ko.collect = make_kernel(mods[mi].oldm, "qwen4_qsa_topk512_collect");
            ko.select = make_kernel(mods[mi].oldm, "qwen4_qsa_topk512_select");
            kn.hist = make_kernel(mods[mi].newm, "qwen4_qsa_topk512_hist");
            kn.collect = make_kernel(mods[mi].newm, "qwen4_qsa_topk512_collect");
            kn.select = make_kernel(mods[mi].newm, "qwen4_qsa_topk512_select");
            std::printf("[%s] topk512_select properties: old spill=%u local=%u | new spill=%u private=%u local=%u reqSG=%u\n",
                        mods[mi].tag, ko.select.props.spillMemSize, ko.select.props.localMemSize,
                        kn.select.props.spillMemSize, kn.select.props.privateMemSize,
                        kn.select.props.localMemSize, kn.select.props.requiredSubgroupSize);
            int tmod_fail = 0;
            if (kn.select.props.spillMemSize != ko.select.props.spillMemSize) {
                std::printf("  FAIL topk512_select spill old=%u new=%u changed\n",
                            ko.select.props.spillMemSize, kn.select.props.spillMemSize);
                ++tmod_fail;
            }
            if (kn.select.props.localMemSize != 24864 || ko.select.props.localMemSize != 24864) {
                std::printf("  FAIL topk512_select local old=%u new=%u != 24864\n",
                            ko.select.props.localMemSize, kn.select.props.localMemSize);
                ++tmod_fail;
            }
            for (auto* set : {&ko, &kn}) {
                for (KernelInfo* ki : {&set->hist, &set->collect, &set->select})
                    check(zeKernelSetGroupSize(ki->kernel, 256, 1, 1), "topk group size");
            }
            for (const auto& c : tcases) {
                const int M = c.M, stride = c.stride, hg = topk_hg(M, c.stride);
                std::vector<uint32_t> scores((size_t)M * stride);
                for (int r = 0; r < M; ++r) {
                    std::vector<uint32_t> row(stride, 0u);
                    fill_scores(row, c.comp_g, c.kind);
                    std::copy(row.begin(), row.end(), scores.begin() + (size_t)r * stride);
                }
                std::vector<int> positions(M);
                for (int r = 0; r < M; ++r) positions[r] = 4 * c.comp_g - 1;
                const size_t gh_words = (size_t)M * 2048;
                const size_t reg = (size_t)std::max(1, M * hg);
                const size_t out_words = (size_t)M * 512;
                std::vector<uint32_t> zeros(gh_words, 0u);
                std::vector<int> sent_out(out_words, -777);
                void* dScores = L.alloc(scores.size() * 4);
                void* dPos = L.alloc((size_t)M * 4);
                void* dGhist = L.alloc(gh_words * 4);
                void* dCand = L.alloc(reg * 2048 * 4);
                void* dCnt = L.alloc(reg * 4);
                void* dOutOld = L.alloc(out_words * 4);
                void* dOutNew = L.alloc(out_words * 4);
                L.copy(dScores, scores.data(), scores.size() * 4);
                L.copy(dPos, positions.data(), (size_t)M * 4);
                auto run_pipe = [&](TopkK& kk, void* dOut) {
                    L.copy(dGhist, zeros.data(), gh_words * 4);
                    L.copy(dOut, sent_out.data(), out_words * 4);
                    int stride_v = stride, hg_v = hg;
                    ze_group_count_t gh{(uint32_t)hg, (uint32_t)M, 1};
                    if (hg > 0) {
                        set_args(kk.hist.kernel, {{&dScores, 8}, {&dPos, 8}, {&dGhist, 8}, {&stride_v, 4}});
                        check(zeCommandListAppendLaunchKernel(L.list, kk.hist.kernel, &gh, nullptr, 0, nullptr), "topk hist launch");
                        L.exec();
                        set_args(kk.collect.kernel, {{&dScores, 8}, {&dPos, 8}, {&dGhist, 8}, {&dCand, 8}, {&dCnt, 8}, {&stride_v, 4}});
                        check(zeCommandListAppendLaunchKernel(L.list, kk.collect.kernel, &gh, nullptr, 0, nullptr), "topk collect launch");
                        L.exec();
                    }
                    set_args(kk.select.kernel, {{&dScores, 8}, {&dPos, 8}, {&dGhist, 8}, {&dCand, 8}, {&dCnt, 8}, {&dOut, 8}, {&stride_v, 4}, {&hg_v, 4}});
                    ze_group_count_t gs{(uint32_t)M, 1, 1};
                    check(zeCommandListAppendLaunchKernel(L.list, kk.select.kernel, &gs, nullptr, 0, nullptr), "topk select launch");
                    L.exec();
                };
                run_pipe(ko, dOutOld);
                run_pipe(kn, dOutNew);
                std::vector<int> oo(out_words), on(out_words);
                std::vector<uint32_t> gh(gh_words);
                L.copy(oo.data(), dOutOld, out_words * 4);
                L.copy(on.data(), dOutNew, out_words * 4);
                L.copy(gh.data(), dGhist, gh_words * 4);
                const bool ok_out = std::memcmp(oo.data(), on.data(), out_words * 4) == 0;
                bool ok_gh = true;
                for (size_t i = 0; i < gh_words; ++i) if (gh[i] != 0u) { ok_gh = false; break; }
                bool ok_valid = true;
                for (int r = 0; r < M && ok_valid; ++r) {
                    std::vector<uint8_t> seen((size_t)c.comp_g, 0);
                    for (int j = 0; j < 512; ++j) {
                        const int g = oo[(size_t)r * 512 + j];
                        if (g < 0 || g >= c.comp_g || seen[(size_t)g]) { ok_valid = false; break; }
                        seen[(size_t)g] = 1;
                    }
                }
                if (!ok_out || !ok_gh || !ok_valid) {
                    size_t bad = 0;
                    for (size_t i = 0; i < out_words; ++i) if (oo[i] != on[i]) { if (!bad) std::printf("  first topk out diff idx=%zu old=%d new=%d\n", i, oo[i], on[i]); ++bad; }
                    std::printf("[%s] TOPK FAIL %-20s M=%d comp_g=%d stride=%d hg=%d diffs=%zu ghist_zero=%d valid=%d\n",
                                mods[mi].tag, c.name, M, c.comp_g, stride, hg, bad, (int)ok_gh, (int)ok_valid);
                    ++tmod_fail;
                } else {
                    std::printf("[%s] TOPK PASS %-20s M=%d comp_g=%d stride=%d hg=%d\n",
                                mods[mi].tag, c.name, M, c.comp_g, stride, hg);
                }
                zeMemFree(L.ctx, dScores); zeMemFree(L.ctx, dPos); zeMemFree(L.ctx, dGhist);
                zeMemFree(L.ctx, dCand); zeMemFree(L.ctx, dCnt); zeMemFree(L.ctx, dOutOld); zeMemFree(L.ctx, dOutNew);
            }
            std::printf("[%s] topk summary: %d/%zu cases failed\n", mods[mi].tag, tmod_fail, tcases.size());
            failures += tmod_fail;
            for (auto* set : {&ko, &kn}) {
                zeKernelDestroy(set->hist.kernel); zeKernelDestroy(set->collect.kernel); zeKernelDestroy(set->select.kernel);
            }
        }
    }
    zeMemFree(L.ctx, dK); zeMemFree(L.ctx, dV); zeMemFree(L.ctx, dKS); zeMemFree(L.ctx, dVS);
    std::printf("RESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
