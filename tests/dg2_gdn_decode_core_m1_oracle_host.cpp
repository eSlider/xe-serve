// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the DG2 qwen4_gdn_decode_core_m1 kernel in kernels/qwen4_ops.cl
// (acm_g10 / pci 0x5690), grid (Hv=32, 1, 1), local (512, 1, 1).
//
//   /oracle/host <module.bin> [<module.bin> ...]
//
// Each module is run on identical inputs for positions {0,1,2,3,17}, with and
// without sign x FWHT-128, and with commit_state 1 (recurrence writes S_state and
// the conv ring) or 0 (verify/save path leaves both untouched). Outputs (y_out,
// S_state, conv_ring) must be deterministic per module, bit-identical across all
// supplied modules (baseline vs candidate 128/256-GRF), and commit_state=0 must
// leave S_state and conv_ring byte-identical to their pre-launch values.
//
// Docker only, discrete Arc A770/A770M only (pci 0x5690).

#include <level_zero/ze_api.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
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
float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

constexpr int kH = 2048;
constexpr int kHk = 16;
constexpr int kHv = 32;
constexpr int kDk = 128;
constexpr int kDv = 128;
constexpr int kQdim = kHk * kDk;                         // 2048
constexpr int kCqkv = 2 * kQdim + kHv * kDv;             // 8192
constexpr int kInStride = kCqkv + kHv * kDv;             // 12288
constexpr int kAbStride = 2 * kHv;                       // 64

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

ze_kernel_handle_t make_kernel(ze_module_handle_t mod, const char* name) {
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
    check(zeKernelSetGroupSize(k, 512, 1, 1), name);
    return k;
}

struct Inputs {
    std::vector<uint16_t> x_in;
    std::vector<uint16_t> w_ab;
    std::vector<uint16_t> raw_qkvz;
    std::vector<uint16_t> conv_w;
    std::vector<uint16_t> conv_ring0;
    std::vector<float> A_log;
    std::vector<float> dt_bias;
    std::vector<float> S0;
    std::vector<uint16_t> norm_w;
    std::vector<int8_t> signs;
};

void fill_inputs(Inputs& in) {
    in.x_in.resize((size_t)kH);
    for (auto& v : in.x_in) v = f32_to_bf16(rnd_sym() * 0.5f);
    in.w_ab.resize((size_t)kAbStride * kH);
    for (auto& v : in.w_ab) v = f32_to_bf16(rnd_sym() * 0.25f);
    in.raw_qkvz.resize((size_t)kInStride);
    for (auto& v : in.raw_qkvz) v = f32_to_bf16(rnd_sym() * 0.75f);
    in.conv_w.resize((size_t)kInStride * 4);
    for (auto& v : in.conv_w) v = f32_to_bf16(rnd_sym() * 0.5f);
    in.conv_ring0.resize((size_t)16 * kInStride);
    for (auto& v : in.conv_ring0) v = f32_to_bf16(rnd_sym() * 0.5f);
    in.A_log.resize((size_t)kHv);
    for (auto& v : in.A_log) v = -1.5f + 2.0f * rnd_unit();
    in.dt_bias.resize((size_t)kHv);
    for (auto& v : in.dt_bias) v = -0.5f + rnd_unit();
    in.S0.resize((size_t)kHv * 128 * 128);
    for (auto& v : in.S0) v = rnd_sym() * 0.375f;
    in.norm_w.resize((size_t)128);
    for (auto& v : in.norm_w) v = f32_to_bf16(0.5f + 1.0f * rnd_unit());
    in.signs.resize((size_t)kHv * 128);
    for (auto& v : in.signs) v = (rnd() & 1u) ? (int8_t)1 : (int8_t)-1;
}

struct Result {
    std::vector<uint16_t> y_out;
    std::vector<float> S_state;
    std::vector<uint16_t> conv_ring;
};

struct Case {
    const char* name;
    int pos;
    int commit;
    bool signs;
};

Result run_case(Dev& D, ze_kernel_handle_t k, const Inputs& in, const Case& c) {
    void* dx = D.alloc(in.x_in.size() * 2);
    void* dw = D.alloc(in.w_ab.size() * 2);
    void* dqkvz = D.alloc(in.raw_qkvz.size() * 2);
    void* dcw = D.alloc(in.conv_w.size() * 2);
    void* dring = D.alloc(in.conv_ring0.size() * 2);
    void* dalog = D.alloc(in.A_log.size() * 4);
    void* ddt = D.alloc(in.dt_bias.size() * 4);
    void* ds = D.alloc(in.S0.size() * 4);
    void* dnw = D.alloc(in.norm_w.size() * 2);
    void* dsigns = D.alloc(in.signs.size());
    void* dy = D.alloc((size_t)kHv * 128 * 2);
    void* dpos = D.alloc(sizeof(int));

    D.copy(dx, in.x_in.data(), in.x_in.size() * 2);
    D.copy(dw, in.w_ab.data(), in.w_ab.size() * 2);
    D.copy(dqkvz, in.raw_qkvz.data(), in.raw_qkvz.size() * 2);
    D.copy(dcw, in.conv_w.data(), in.conv_w.size() * 2);
    D.copy(dring, in.conv_ring0.data(), in.conv_ring0.size() * 2);
    D.copy(dalog, in.A_log.data(), in.A_log.size() * 4);
    D.copy(ddt, in.dt_bias.data(), in.dt_bias.size() * 4);
    D.copy(ds, in.S0.data(), in.S0.size() * 4);
    D.copy(dnw, in.norm_w.data(), in.norm_w.size() * 2);
    D.copy(dsigns, in.signs.data(), in.signs.size());
    int pos = c.pos;
    D.copy(dpos, &pos, sizeof(int));

    void* px = dx; void* pw = dw; void* pqkvz = dqkvz; void* pcw = dcw;
    void* pring = dring; void* palog = dalog; void* pdt = ddt; void* ps = ds;
    void* pnw = dnw; void* psigns = c.signs ? dsigns : nullptr;
    void* py = dy; void* ppos = dpos;
    int h = kH, hk = kHk, hv = kHv, commit = c.commit;
    float eps = 1e-6f;
    uint32_t ai = 0;
    auto set = [&](const void* p, size_t sz) {
        check(zeKernelSetArgumentValue(k, ai++, (uint32_t)sz, p), "set arg");
    };
    set(&px, sizeof(void*)); set(&pw, sizeof(void*)); set(&pqkvz, sizeof(void*));
    set(&pcw, sizeof(void*)); set(&pring, sizeof(void*)); set(&palog, sizeof(void*));
    set(&pdt, sizeof(void*)); set(&ps, sizeof(void*)); set(&pnw, sizeof(void*));
    set(&psigns, sizeof(void*)); set(&py, sizeof(void*)); set(&ppos, sizeof(void*));
    set(&h, sizeof(int)); set(&hk, sizeof(int)); set(&hv, sizeof(int));
    set(&commit, sizeof(int)); set(&eps, sizeof(float));

    ze_group_count_t gc{(uint32_t)kHv, 1, 1};
    check(zeCommandListAppendLaunchKernel(D.list, k, &gc, nullptr, 0, nullptr), "launch gdn core");
    D.exec();

    Result r;
    r.y_out.resize((size_t)kHv * 128);
    r.S_state.resize(in.S0.size());
    r.conv_ring.resize(in.conv_ring0.size());
    D.copy(r.y_out.data(), dy, r.y_out.size() * 2);
    D.copy(r.S_state.data(), ds, r.S_state.size() * 4);
    D.copy(r.conv_ring.data(), dring, r.conv_ring.size() * 2);

    D.release(dx); D.release(dw); D.release(dqkvz); D.release(dcw); D.release(dring);
    D.release(dalog); D.release(ddt); D.release(ds); D.release(dnw); D.release(dsigns);
    D.release(dy); D.release(dpos);
    return r;
}

int exact_u16(const char* label, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    int diff = 0;
    size_t first = SIZE_MAX;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        if (a[i] != b[i]) { ++diff; if (first == SIZE_MAX) first = i; }
    if (a.size() != b.size()) diff += 1000000;
    std::printf("  %-38s bit-diffs=%d/%zu", label, diff, a.size());
    if (first != SIZE_MAX) std::printf(" first[%zu] 0x%04x vs 0x%04x", first, a[first], b[first]);
    std::printf("\n");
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
    std::printf("  %-38s bit-diffs=%d/%zu", label, diff, a.size());
    if (first != SIZE_MAX)
        std::printf(" first[%zu] 0x%08x vs 0x%08x", first,
                    std::bit_cast<uint32_t>(a[first]), std::bit_cast<uint32_t>(b[first]));
    std::printf("\n");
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
    Inputs in;
    g_rng = 0x9e3779b97f4a7c15ULL;
    fill_inputs(in);

    const Case cases[] = {
        {"pos=0  commit=1 signs=1", 0, 1, true},
        {"pos=1  commit=1 signs=0", 1, 1, false},
        {"pos=2  commit=1 signs=1", 2, 1, true},
        {"pos=3  commit=1 signs=0", 3, 1, false},
        {"pos=17 commit=1 signs=1", 17, 1, true},
        {"pos=5  commit=0 signs=1", 5, 0, true},
    };
    constexpr int kCases = (int)(sizeof(cases) / sizeof(cases[0]));
    int failures = 0;

    std::vector<std::string> labels;
    std::vector<std::vector<Result>> all_results;

    for (int argi = 1; argi < argc; ++argi) {
        std::string path = argv[argi];
        std::string base_name = path.substr(path.find_last_of('/') + 1);
        labels.push_back(base_name);
        std::printf("\n=== module %s ===\n", path.c_str());
        ze_module_handle_t mod = D.module(path);
        ze_kernel_handle_t k = make_kernel(mod, "qwen4_gdn_decode_core_m1");

        std::vector<Result> results;
        for (int ci = 0; ci < kCases; ++ci) {
            const Case& c = cases[ci];
            Result r = run_case(D, k, in, c);
            std::printf("[%s]\n", c.name);
            bool finite = true;
            for (const auto& v : r.S_state) finite &= std::isfinite(v);
            for (const auto& v : r.y_out) finite &= std::isfinite(bf16_to_f32(v));
            if (!finite) { ++failures; std::printf("  FAIL non-finite output\n"); }
            if (!c.commit) {
                failures += exact_f32bits("commit=0 S_state preserved", r.S_state, in.S0);
                failures += exact_u16("commit=0 conv_ring preserved", r.conv_ring, in.conv_ring0);
            }
            if (ci == 0) {
                Result r2 = run_case(D, k, in, c);
                failures += exact_u16("repeat y_out", r2.y_out, r.y_out);
                failures += exact_f32bits("repeat S_state", r2.S_state, r.S_state);
                failures += exact_u16("repeat conv_ring", r2.conv_ring, r.conv_ring);
            }
            results.push_back(std::move(r));
        }
        all_results.push_back(std::move(results));
        zeKernelDestroy(k);
        zeModuleDestroy(mod);
    }

    if (labels.size() >= 2) {
        std::printf("\n=== cross-module bit-exact parity ===\n");
        for (int ci = 0; ci < kCases; ++ci) {
            const Result& ref = all_results[0][ci];
            for (size_t mi = 1; mi < labels.size(); ++mi) {
                const Result& cur = all_results[mi][ci];
                std::string pfx = labels[mi] + " vs " + labels[0] + " " + cases[ci].name;
                failures += exact_u16((pfx + " y_out").c_str(), cur.y_out, ref.y_out);
                failures += exact_f32bits((pfx + " S_state").c_str(), cur.S_state, ref.S_state);
                failures += exact_u16((pfx + " conv_ring").c_str(), cur.conv_ring, ref.conv_ring);
            }
        }
    }

    std::printf("\nRESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
