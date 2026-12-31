// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric bit-exact parity oracle for the DG2 prefill spill-removal change to
// fused_fwht128_actq and fused_fwht128_actq16 (kernels/hf_int4_kernels.cl,
// FWHT_ACTQ_CACHED 5 -> 2 on acm_g10 / pci 0x5690).
//
// Every module argument is inspected for both kernels (grid M, local 256). Any
// module under /cand/ must report spill=0 for both kernels; all modules that
// contain a kernel are compared bit-for-bit on identical inputs (candidate
// 128/256-GRF builds and optional /baseline modules). K=2048/4096 cover the
// Qwen4 dense linears without tail recompute; K=8192 exercises the tail path.
//
// Docker only, discrete Arc A770/A770M only (pci 0x5690).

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

uint64_t g_rng = 0x243f6a8885a308d3ULL;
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
    void release(void* p) { if (p) check(zeMemFree(ctx, p), "free"); }
    void copy(void* dst, const void* src, size_t bytes) {
        if (!bytes) return;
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

bool module_has_kernel(ze_module_handle_t mod, const char* name) {
    uint32_t n = 0;
    check(zeModuleGetKernelNames(mod, &n, nullptr), "kernel names count");
    std::vector<const char*> names(n);
    check(zeModuleGetKernelNames(mod, &n, names.data()), "kernel names");
    for (uint32_t i = 0; i < n; ++i)
        if (std::strcmp(names[i], name) == 0) return true;
    return false;
}

ze_kernel_handle_t create_kernel(ze_module_handle_t mod, const char* name) {
    ze_kernel_desc_t kd{};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = name;
    ze_kernel_handle_t k = nullptr;
    check(zeKernelCreate(mod, &kd, &k), name);
    return k;
}

void set_args(ze_kernel_handle_t k, const std::vector<std::pair<const void*, size_t>>& args) {
    uint32_t idx = 0;
    for (const auto& a : args)
        check(zeKernelSetArgumentValue(k, idx++, a.second, a.first), "set arg");
}

struct Case { const char* name; int M, K; };
struct Inputs {
    std::vector<uint16_t> x;
    std::vector<int8_t> signs;
};
struct Out {
    std::vector<int8_t> xi8;
    std::vector<float> sx;
};

Inputs make_inputs(const Case& c) {
    Inputs in;
    in.x.resize((size_t)c.M * c.K);
    for (auto& v : in.x) v = f32_to_bf16(1.5f * rnd_sym());
    in.signs.resize((size_t)c.K);
    for (auto& v : in.signs) v = (rnd() & 1u) ? 1 : -1;
    return in;
}

Out run_kernel(Dev& D, ze_kernel_handle_t k, const Case& c, const Inputs& in, int out_rows) {
    void* dx = D.alloc(in.x.size() * 2);
    void* ds = D.alloc(in.signs.size());
    void* dy = D.alloc((size_t)c.M * out_rows * c.K);
    void* dsc = D.alloc((size_t)c.M * sizeof(float));
    D.copy(dx, in.x.data(), in.x.size() * 2);
    D.copy(ds, in.signs.data(), in.signs.size());
    int K = c.K;
    void* px = dx; void* ps = ds; void* py = dy; void* psc = dsc;
    set_args(k, {{&px, sizeof(void*)}, {&ps, sizeof(void*)}, {&py, sizeof(void*)},
                 {&psc, sizeof(void*)}, {&K, sizeof(int)}});
    check(zeKernelSetGroupSize(k, 256, 1, 1), "group size");
    ze_group_count_t gc{(uint32_t)c.M, 1u, 1u};
    check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "launch");
    D.exec();
    Out o;
    o.xi8.resize((size_t)c.M * out_rows * c.K);
    o.sx.resize((size_t)c.M);
    D.copy(o.xi8.data(), dy, o.xi8.size());
    D.copy(o.sx.data(), dsc, o.sx.size() * sizeof(float));
    D.release(dx); D.release(ds); D.release(dy); D.release(dsc);
    return o;
}

int exact_bytes(const char* label, const void* a, size_t na, const void* b, size_t nb) {
    if (na != nb) { std::printf("  %-58s size mismatch %zu vs %zu\n", label, na, nb); return 1; }
    int diff = 0; size_t first = SIZE_MAX;
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < na; ++i)
        if (pa[i] != pb[i]) { ++diff; if (first == SIZE_MAX) first = i; }
    if (diff) std::printf("  %-58s diffs=%d/%zu first=%zu\n", label, diff, na, first);
    return diff;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <module.bin> [<module.bin> ...]\n", argv[0]);
        return 2;
    }
    const char* kernels[2] = {"fused_fwht128_actq", "fused_fwht128_actq16"};
    const int out_rows[2] = {1, 2};
    const Case cases[] = {
        {"M4 K2048", 4, 2048},
        {"M3 K4096", 3, 4096},
        {"M2 K8192 tail", 2, 8192},
    };
    std::vector<Inputs> inputs;
    for (const auto& c : cases) inputs.push_back(make_inputs(c));

    Dev D;
    D.init();
    g_rng = 0x243f6a8885a308d3ULL;

    std::vector<std::string> labels;
    std::vector<bool> present[2];
    std::vector<std::vector<Out>> results[2]; // [kernel][module][case]
    int failures = 0;

    for (int argi = 1; argi < argc; ++argi) {
        const std::string path = argv[argi];
        const bool cand = path.rfind("/cand/", 0) == 0;
        std::printf("\n=== module %s ===\n", path.c_str());
        ze_module_handle_t mod = D.module(path);
        labels.push_back(path);
        for (int ki = 0; ki < 2; ++ki) {
            const bool has = module_has_kernel(mod, kernels[ki]);
            present[ki].push_back(has);
            results[ki].emplace_back();
            if (!has) continue;
            ze_kernel_handle_t k = create_kernel(mod, kernels[ki]);
            ze_kernel_properties_t kp{};
            kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
            check(zeKernelGetProperties(k, &kp), "props");
            std::printf("  %-24s spill=%u private=%u local=%u maxSG=%u reqSG=%u\n",
                        kernels[ki], kp.spillMemSize, kp.privateMemSize, kp.localMemSize,
                        kp.maxSubgroupSize, kp.requiredSubgroupSize);
            if (cand && kp.spillMemSize != 0) {
                std::printf("  FAIL candidate %s spill=%u != 0\n", kernels[ki], kp.spillMemSize);
                ++failures;
            }
            if (kp.requiredSubgroupSize != 16) {
                std::printf("  FAIL %s required subgroup size %u != 16\n", kernels[ki], kp.requiredSubgroupSize);
                ++failures;
            }
            for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci)
                results[ki].back().push_back(run_kernel(D, k, cases[ci], inputs[ci], out_rows[ki]));
            zeKernelDestroy(k);
        }
        zeModuleDestroy(mod);
    }

    std::printf("\n=== cross-module bit-exact parity ===\n");
    for (int ki = 0; ki < 2; ++ki) {
        int ref = -1;
        for (int mi = 0; mi < (int)labels.size(); ++mi)
            if (present[ki][(size_t)mi]) { ref = mi; break; }
        for (int mi = 0; mi < (int)labels.size(); ++mi) {
            if (!present[ki][(size_t)mi] || mi == ref) continue;
            for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
                char lab[256];
                std::snprintf(lab, sizeof(lab), "%s %s vs %s %s", labels[(size_t)mi].c_str(), kernels[ki],
                              labels[(size_t)ref].c_str(), cases[ci].name);
                const Out& a = results[ki][(size_t)mi][ci];
                const Out& b = results[ki][(size_t)ref][ci];
                failures += exact_bytes(lab, a.xi8.data(), a.xi8.size(), b.xi8.data(), b.xi8.size());
                failures += exact_bytes(lab, a.sx.data(), a.sx.size() * sizeof(float),
                                       b.sx.data(), b.sx.size() * sizeof(float));
            }
        }
    }

    std::printf("\nRESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
