// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the DG2 qwen4_hc_comb_norm_inj_bf16 kernel in kernels/qwen4_ops.cl
// (acm_g10 / pci 0x5690), grid (4, ceil(M/T), 1) with T=1 or 4, local (H/8, 1, 1).
//
//   /oracle/host <module.bin> [<module.bin> ...]
//
// Each module is run on identical inputs over H (nblk = H/128 = 4..32, including the
// nblk > 16 second-stage SLM reduction), M / launch modes (hot M=1 decode, multi-token
// decode, full T=4 prefill group and mixed T=4 + T=1 tail group), has_prev {0,1} and
// has_inj {0,1}. Outputs (hc_state, hc_normed, partial_inj) must be deterministic per
// module and bit-identical across all supplied modules (baseline vs candidate 128/256-GRF).
// has_prev=0 must leave hc_state unchanged and has_inj=0 must leave partial_inj unchanged.
//
// Docker only, discrete Arc A770/A770M only (pci 0x5690).

#include <level_zero/ze_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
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
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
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
        md.format = ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = buf.size();
        md.pInputModule = reinterpret_cast<const uint8_t*>(buf.data());
        md.pBuildFlags = "-ze-opt-large-register-file";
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
        void* p = nullptr;
        check(zeMemAllocDevice(ctx, &dd, bytes ? bytes : 64, 64, dev, &p), "alloc");
        return p;
    }
    void release(void* p) {
        if (p) check(zeMemFree(ctx, p), "free");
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

ze_kernel_handle_t make_kernel(ze_module_handle_t mod) {
    const char* name = "qwen4_hc_comb_norm_inj_bf16";
    ze_kernel_desc_t kd{};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = name;
    ze_kernel_handle_t k = nullptr;
    ze_result_t r = zeKernelCreate(mod, &kd, &k);
    if (r != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "FATAL missing kernel %s (0x%08x)\n", name, (unsigned)r);
        std::exit(2);
    }
    ze_kernel_properties_t kp{};
    kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    check(zeKernelGetProperties(k, &kp), "zeKernelGetProperties");
    std::printf("kernel %-38s spill=%u private=%u local=%u maxSG=%u reqSG=%u\n",
                name, kp.spillMemSize, kp.privateMemSize, kp.localMemSize,
                kp.maxSubgroupSize, kp.requiredSubgroupSize);
    if (kp.requiredSubgroupSize != 16) {
        std::printf("  FAIL required subgroup size %u (expected 16)\n", kp.requiredSubgroupSize);
        std::exit(2);
    }
    return k;
}

struct Case {
    int H;
    int M;
    int mode;       // 0: grid.y = M (decode, T=1); 1: grid.y = ceil(M/4) (prefill, T=4/1)
    int has_prev;
    int has_inj;
};

struct Inputs {
    std::vector<uint16_t> state;
    std::vector<uint16_t> prev_blk;
    std::vector<float> prev_inj;
    std::vector<uint16_t> norm_w;
    std::vector<uint16_t> w_inj;
    std::vector<float> part_sentinel;
};

struct Result {
    std::vector<uint16_t> state;
    std::vector<uint16_t> norm;
    std::vector<float> part;
};

Inputs make_inputs(const Case& c) {
    Inputs in;
    const size_t M = (size_t)c.M, H = (size_t)c.H;
    in.state.resize(M * 4 * H);
    in.prev_blk.resize(M * H);
    in.prev_inj.resize(M * 4);
    in.norm_w.resize(4 * H);
    in.w_inj.resize(4 * 4 * H);
    for (auto& v : in.state) v = f32_to_bf16(rnd_sym());
    for (auto& v : in.prev_blk) v = f32_to_bf16(rnd_sym());
    for (auto& v : in.prev_inj) v = 0.5f + 1.5f * rnd_sym();
    for (auto& v : in.norm_w) v = f32_to_bf16(0.2f * rnd_sym());
    for (auto& v : in.w_inj) v = f32_to_bf16(0.05f * rnd_sym());
    const float sent = std::bit_cast<float>(0xA5A5A5A5u);
    in.part_sentinel.assign(M * 16, sent);
    return in;
}

Result run_case(Dev& D, ze_kernel_handle_t k, const Case& c, const Inputs& in) {
    const size_t M = (size_t)c.M, H = (size_t)c.H;
    void* dstate = D.alloc(in.state.size() * 2);
    void* dprev = D.alloc(in.prev_blk.size() * 2);
    void* dpinj = D.alloc(in.prev_inj.size() * 4);
    void* dnw = D.alloc(in.norm_w.size() * 2);
    void* dwinj = D.alloc(in.w_inj.size() * 2);
    void* dnorm = D.alloc(M * 4 * H * 2);
    void* dpart = D.alloc(M * 16 * 4);
    D.copy(dstate, in.state.data(), in.state.size() * 2);
    D.copy(dprev, in.prev_blk.data(), in.prev_blk.size() * 2);
    D.copy(dpinj, in.prev_inj.data(), in.prev_inj.size() * 4);
    D.copy(dnw, in.norm_w.data(), in.norm_w.size() * 2);
    D.copy(dwinj, in.w_inj.data(), in.w_inj.size() * 2);
    D.copy(dpart, in.part_sentinel.data(), in.part_sentinel.size() * 4);

    int Harg = c.H, hp = c.has_prev, hi = c.has_inj, n_tok = c.M;
    float eps = 1e-6f;
    void* pstate = dstate; void* pprev = dprev; void* ppinj = dpinj;
    void* pnw = dnw; void* pwinj = dwinj; void* pnorm = dnorm; void* ppart = dpart;
    uint32_t ai = 0;
    auto set = [&](const void* p, size_t sz) {
        check(zeKernelSetArgumentValue(k, ai++, (uint32_t)sz, p), "set arg");
    };
    set(&pstate, sizeof(void*)); set(&pprev, sizeof(void*)); set(&ppinj, sizeof(void*));
    set(&pnw, sizeof(void*)); set(&pwinj, sizeof(void*)); set(&pnorm, sizeof(void*));
    set(&ppart, sizeof(void*));
    set(&Harg, sizeof(int)); set(&hp, sizeof(int)); set(&hi, sizeof(int));
    set(&eps, sizeof(float)); set(&n_tok, sizeof(int));
    check(zeKernelSetGroupSize(k, (uint32_t)(c.H / 8), 1, 1), "group size");
    const uint32_t gy = (uint32_t)((c.mode == 0) ? c.M : (c.M + 3) / 4);
    ze_group_count_t gc{4u, gy, 1u};
    check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "launch hc comb norm inj");
    D.exec();

    Result r;
    r.state.resize(in.state.size());
    r.norm.resize(M * 4 * H);
    r.part.resize(M * 16);
    D.copy(r.state.data(), dstate, r.state.size() * 2);
    D.copy(r.norm.data(), dnorm, r.norm.size() * 2);
    D.copy(r.part.data(), dpart, r.part.size() * 4);

    D.release(dstate); D.release(dprev); D.release(dpinj); D.release(dnw);
    D.release(dwinj); D.release(dnorm); D.release(dpart);
    return r;
}

int exact_u16(const char* label, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    int diff = 0;
    size_t first = SIZE_MAX;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        if (a[i] != b[i]) { ++diff; if (first == SIZE_MAX) first = i; }
    if (a.size() != b.size()) diff += 1000000;
    if (diff) {
        std::printf("  %-46s bit-diffs=%d/%zu", label, diff, a.size());
        if (first != SIZE_MAX) std::printf(" first[%zu] 0x%04x vs 0x%04x", first, a[first], b[first]);
        std::printf("\n");
    }
    return diff;
}

int exact_f32bits(const char* label, const std::vector<float>& a, const std::vector<float>& b) {
    int diff = 0;
    size_t first = SIZE_MAX;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x != y) { ++diff; if (first == SIZE_MAX) first = i; }
    }
    if (a.size() != b.size()) diff += 1000000;
    if (diff) {
        std::printf("  %-46s bit-diffs=%d/%zu", label, diff, a.size());
        if (first != SIZE_MAX)
            std::printf(" first[%zu] 0x%08x vs 0x%08x", first,
                        std::bit_cast<uint32_t>(a[first]), std::bit_cast<uint32_t>(b[first]));
        std::printf("\n");
    }
    return diff;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <module.bin> [<module.bin> ...]\n", argv[0]);
        return 2;
    }
    Dev D;
    D.init();
    g_rng = 0x9e3779b97f4a7c15ULL;
    std::vector<Case> cases;
    for (int H : {512, 1024, 2048, 2560, 3200, 4096}) {
        for (int hp = 0; hp <= 1; ++hp)
            for (int hi = 0; hi <= 1; ++hi)
                cases.push_back({H, 1, 0, hp, hi});
        cases.push_back({H, 3, 0, 1, 1});
        for (int hp = 0; hp <= 1; ++hp)
            for (int hi = 0; hi <= 1; ++hi) {
                cases.push_back({H, 4, 1, hp, hi});
                cases.push_back({H, 5, 1, hp, hi});
            }
    }
    std::vector<Inputs> inputs;
    inputs.reserve(cases.size());
    for (const Case& c : cases) inputs.push_back(make_inputs(c));
    std::printf("cases: %zu\n", cases.size());

    std::vector<std::string> labels;
    std::vector<std::vector<Result>> all_results;
    int failures = 0;
    for (int argi = 1; argi < argc; ++argi) {
        std::string path = argv[argi];
        std::string base_name = path.substr(path.find_last_of('/') + 1);
        labels.push_back(base_name);
        std::printf("\n=== module %s ===\n", path.c_str());
        ze_module_handle_t mod = D.module(path);
        ze_kernel_handle_t k = make_kernel(mod);
        std::vector<Result> results;
        results.reserve(cases.size());
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const Case& c = cases[ci];
            Result r = run_case(D, k, c, inputs[ci]);
            char ctx[160];
            std::snprintf(ctx, sizeof(ctx), "%s H=%d M=%d mode=%d prev=%d inj=%d state",
                          base_name.c_str(), c.H, c.M, c.mode, c.has_prev, c.has_inj);
            if (!c.has_prev) failures += exact_u16(ctx, r.state, inputs[ci].state);
            std::snprintf(ctx, sizeof(ctx), "%s H=%d M=%d prev=%d inj=%d part preserved",
                          base_name.c_str(), c.H, c.M, c.has_prev, c.has_inj);
            if (!c.has_inj) failures += exact_f32bits(ctx, r.part, inputs[ci].part_sentinel);
            if (ci == 0 || (c.M == 5 && c.mode == 1)) {
                Result r2 = run_case(D, k, c, inputs[ci]);
                std::snprintf(ctx, sizeof(ctx), "%s H=%d M=%d repeat state",
                              base_name.c_str(), c.H, c.M);
                failures += exact_u16(ctx, r2.state, r.state);
                std::snprintf(ctx, sizeof(ctx), "%s H=%d M=%d repeat norm",
                              base_name.c_str(), c.H, c.M);
                failures += exact_u16(ctx, r2.norm, r.norm);
                std::snprintf(ctx, sizeof(ctx), "%s H=%d M=%d repeat part",
                              base_name.c_str(), c.H, c.M);
                failures += exact_f32bits(ctx, r2.part, r.part);
            }
            results.push_back(std::move(r));
        }
        all_results.push_back(std::move(results));
        zeKernelDestroy(k);
        zeModuleDestroy(mod);
    }

    if (labels.size() >= 2) {
        std::printf("\n=== cross-module bit-exact parity ===\n");
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const Case& c = cases[ci];
            const Result& ref = all_results[0][ci];
            for (size_t mi = 1; mi < labels.size(); ++mi) {
                const Result& cur = all_results[mi][ci];
                char pfx[256];
                std::snprintf(pfx, sizeof(pfx), "%s vs %s H=%d M=%d mode=%d prev=%d inj=%d",
                              labels[mi].c_str(), labels[0].c_str(), c.H, c.M, c.mode, c.has_prev, c.has_inj);
                std::string s = std::string(pfx) + " state";
                failures += exact_u16(s.c_str(), cur.state, ref.state);
                s = std::string(pfx) + " norm";
                failures += exact_u16(s.c_str(), cur.norm, ref.norm);
                s = std::string(pfx) + " part";
                failures += exact_f32bits(s.c_str(), cur.part, ref.part);
            }
        }
    }

    std::printf("\nRESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
