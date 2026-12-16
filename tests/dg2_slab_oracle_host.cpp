// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Numeric oracle for the Qwen4 decode cold-KV slab kernels in kernels/qwen4_ops.cl (DG2 /
// acm_g10, pci 0x5690):
//   - qwen4_qsa_sparse_attn_stage1_i8      vs qwen4_qsa_sparse_attn_stage1_i8_slab
//   - qwen4_qkv_gate_norm_rope_store_i8_v2 vs qwen4_qkv_gate_norm_rope_store_i8_v2_slab
//
// Identical K/V/scales and selections are fed to the baseline and slab kernels for:
//   * short-context rows with -1 selection padding,
//   * full 512-group selections with tail lengths 0..3 (including poison rows past tail_len),
//   * interspersed -1 holes, multiple positions/rows and num_splits up to 64,
//   * identity and random/permuted slot mappings,
//   * GQA 8 and GQA 12 head_base 0/8 passes,
//   * store kernels at local=16 (M<16 / M=1) and local=128 packed (M>=16), fresh tail slot
//     allocation at pos%4==0, zero-amax rows, and untouched-slot poison checks.
// Results must be byte-exact (memcmp) between baseline and slab.
//
// Build/run: tests/dg2_slab_oracle.sh (Docker only, DG2 only, no SYCL).
// usage: dg2_slab_oracle <qwen4_ops_decode128_dg2.bin|.spv>

#include <level_zero/ze_api.h>

#include "qwen4_slab_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace xe2;

void check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "FATAL %s ze_result_t=0x%08x\n", what, (unsigned)r);
        std::exit(2);
    }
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
        const bool spv = path.size() >= 4 && path.substr(path.size() - 4) == ".spv";
        md.format = spv ? ZE_MODULE_FORMAT_IL_SPIRV : ZE_MODULE_FORMAT_NATIVE;
        md.inputSize = buf.size();
        md.pInputModule = reinterpret_cast<const uint8_t*>(buf.data());
        md.pBuildFlags = spv ? "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DXE_TARGET_DG2" : nullptr;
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

    ze_kernel_handle_t kernel(ze_module_handle_t m, const char* name) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(m, &kd, &k), name);
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        check(zeKernelGetProperties(k, &kp), "zeKernelGetProperties");
        std::printf("kernel %-46s spill=%u private=%u local=%u reqSG=%u\n",
                    name, kp.spillMemSize, kp.privateMemSize, kp.localMemSize, kp.requiredSubgroupSize);
        return k;
    }

    void* alloc_dev(size_t bytes) {
        ze_device_mem_alloc_desc_t dd{};
        dd.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        dd.ordinal = 0;
        void* p = nullptr;
        check(zeMemAllocDevice(ctx, &dd, bytes ? bytes : 64, 64, dev, &p), "alloc_dev");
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
    void free_dev(void* p) { if (p) check(zeMemFree(ctx, p), "zeMemFree"); }
};

struct Rng {
    uint64_t s = 0x123456789abcdef0ULL;
    explicit Rng(uint64_t seed = 0x123456789abcdef0ULL) : s(seed) {}
    uint32_t u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t)((s * 2685821657736338717ULL) >> 32);
    }
    float unit() { return (float)(u32() & 0xFFFFFFu) / (float)0x1000000u; }
    float sym() { return unit() * 2.0f - 1.0f; }
    float gauss() {
        float v = 0.0f;
        for (int i = 0; i < 6; ++i) v += sym();
        return v * 0.40824829f;
    }
    int range(int lo, int hi) { return lo + (int)(u32() % (uint32_t)(hi - lo + 1)); }
};

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
struct HostKv {
    int max_seq = 0, hkv = 0;
    std::vector<int8_t> k, v;
    std::vector<float> ks, vs;
};

void make_host_kv(HostKv& d, int max_seq, int hkv, uint64_t seed) {
    d.max_seq = max_seq;
    d.hkv = hkv;
    const size_t rows = (size_t)max_seq * hkv * 256;
    d.k.resize(rows);
    d.v.resize(rows);
    d.ks.resize((size_t)max_seq * hkv);
    d.vs.resize((size_t)max_seq * hkv);
    Rng rng(seed);
    for (size_t i = 0; i < rows; ++i) {
        d.k[i] = (int8_t)rng.range(-127, 127);
        d.v[i] = (int8_t)rng.range(-127, 127);
    }
    for (size_t i = 0; i < d.ks.size(); ++i) {
        d.ks[i] = 0.004f + 0.05f * rng.unit();
        d.vs[i] = 0.004f + 0.05f * rng.unit();
    }
    // Token 0: amax == 0 scale branch.
    for (int h = 0; h < hkv; ++h) {
        d.ks[h] = 0.0f;
        d.vs[h] = 0.0f;
    }
    for (int i = 0; i < hkv * 256; ++i) {
        d.k[i] = 0;
        d.v[i] = 0;
    }
}

std::vector<uint8_t> make_slab(const HostKv& d, int num_slots,
                               const std::vector<int>& slot_of_group, uint8_t poison) {
    std::vector<uint8_t> slab((size_t)num_slots * q4_slab_block_bytes(d.hkv), poison);
    const int num_groups = (d.max_seq + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    for (int g = 0; g < num_groups; ++g) {
        const int tok0 = g * kQ4SlabBlockTokens;
        const int n = std::min(kQ4SlabBlockTokens, d.max_seq - tok0);
        q4_slab_pack_block(slab.data(), d.hkv, slot_of_group[g], tok0, n,
                           d.k.data(), d.v.data(), d.ks.data(), d.vs.data(), (size_t)d.max_seq);
    }
    return slab;
}

int pack_poison_tail_slot(std::vector<uint8_t>& slab, const HostKv& d, int slot, int tail_start,
                          int tail_len) {
    uint8_t* blk = slab.data() + q4_slab_block_offset(d.hkv, slot);
    std::memset(blk, 0x3C, q4_slab_block_bytes(d.hkv));
    for (int r = 0; r < tail_len; ++r) {
        const int tok = tail_start + r;
        q4_slab_pack_token(slab.data(), d.hkv, slot, r,
                           d.k.data() + (size_t)tok * d.hkv * 256,
                           d.v.data() + (size_t)tok * d.hkv * 256,
                           d.ks.data() + (size_t)tok * d.hkv,
                           d.vs.data() + (size_t)tok * d.hkv);
    }
    return slot;
}

struct AttnCase {
    const char* name;
    std::vector<int> positions;
    bool holes;
    bool poison_tail;
    int splits;
    int Hq;
    int Hkv;
    bool use_perm;
};

void build_selection(const AttnCase& c, const HostKv& d, const std::vector<int>& slot_of_group,
                     std::vector<uint8_t>& slab, std::vector<int>& sel_groups,
                     std::vector<int>& sel_slots) {
    const int M = (int)c.positions.size();
    const int num_groups = (d.max_seq + kQ4SlabBlockTokens - 1) / kQ4SlabBlockTokens;
    sel_groups.assign((size_t)M * kQ4SlabSelGroups, -1);
    sel_slots.assign((size_t)M * kQ4SlabSelSlots, -1);
    int next_tail_slot = num_groups;
    Rng rng(0xABC123ULL);
    std::vector<int> row_groups(kQ4SlabSelGroups);
    for (int m = 0; m < M; ++m) {
        const int pos = c.positions[m];
        const int comp_g = (pos + 1) >> 2;
        const int tail_start = comp_g * 4;
        const int tail_len = (pos + 1) - tail_start;
        std::vector<int> picked;
        if (comp_g <= kQ4SlabSelGroups) {
            for (int g = 0; g < comp_g; ++g) picked.push_back(g);
        } else {
            std::vector<int> all(comp_g);
            std::iota(all.begin(), all.end(), 0);
            for (int i = (int)all.size() - 1; i > 0; --i)
                std::swap(all[i], all[rng.range(0, i)]);
            all.resize(kQ4SlabSelGroups);
            std::sort(all.begin(), all.end());
            picked = all;
        }
        std::fill(row_groups.begin(), row_groups.end(), -1);
        if (c.holes) {
            const int n = std::min<int>((int)kQ4SlabSelGroups / 2, (int)picked.size());
            for (int i = 0; i < n; ++i) row_groups[2 * i] = picked[i];
        } else {
            for (size_t i = 0; i < picked.size() && i < (size_t)kQ4SlabSelGroups; ++i)
                row_groups[i] = picked[i];
        }
        for (int i = 0; i < kQ4SlabSelGroups; ++i)
            sel_groups[(size_t)m * kQ4SlabSelGroups + i] = row_groups[i];
        int* srow = sel_slots.data() + (size_t)m * kQ4SlabSelSlots;
        int tail_slot = -1;
        if (tail_len > 0) {
            if (c.poison_tail) {
                tail_slot = pack_poison_tail_slot(slab, d, next_tail_slot, tail_start, tail_len);
                ++next_tail_slot;
            } else {
                tail_slot = slot_of_group[comp_g];
            }
        }
        q4_slab_map_sel_slots(srow, row_groups.data(), slot_of_group.data(), num_groups, tail_slot);
    }
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

struct DeviceBufs {
    void *q = nullptr, *k = nullptr, *v = nullptr, *ks = nullptr, *vs = nullptr;
    void *slab = nullptr, *selg = nullptr, *sels = nullptr, *pos = nullptr;
    void *mo_b = nullptr, *ml_b = nullptr, *mo_s = nullptr, *ml_s = nullptr;
    ~DeviceBufs() {}
    void free_all(Dev& L0) {
        L0.free_dev(q); L0.free_dev(k); L0.free_dev(v); L0.free_dev(ks); L0.free_dev(vs);
        L0.free_dev(slab); L0.free_dev(selg); L0.free_dev(sels); L0.free_dev(pos);
        L0.free_dev(mo_b); L0.free_dev(ml_b); L0.free_dev(mo_s); L0.free_dev(ml_s);
        q = k = v = ks = vs = slab = selg = sels = pos = mo_b = ml_b = mo_s = ml_s = nullptr;
    }
};

bool run_attention_case(Dev& L0, ze_kernel_handle_t kb, ze_kernel_handle_t ks,
                        const char* label, const AttnCase& c, const HostKv& d,
                        const std::vector<int>& slot_of_group, int num_slots, uint64_t qseed) {
    const int M = (int)c.positions.size();
    const int Hq = c.Hq, Hkv = c.Hkv, S = c.splits;
    const float scale = 1.0f / 16.0f;
    std::vector<uint8_t> slab = make_slab(d, num_slots, slot_of_group, 0xA5);
    std::vector<int> selg, sels;
    build_selection(c, d, slot_of_group, slab, selg, sels);
    Rng rng(qseed);
    std::vector<uint16_t> q((size_t)M * Hq * 256);
    for (auto& x : q) x = f32_to_bf16(rng.gauss() * 0.5f);
    std::vector<float> zeros_o((size_t)M * Hq * S * 256, 0.0f);
    std::vector<float> zeros_ml((size_t)M * Hq * S * 2, 0.0f);

    DeviceBufs b;
    b.q = L0.alloc_dev(q.size() * 2);
    b.k = L0.alloc_dev(d.k.size());
    b.v = L0.alloc_dev(d.v.size());
    b.ks = L0.alloc_dev(d.ks.size() * 4);
    b.vs = L0.alloc_dev(d.vs.size() * 4);
    b.slab = L0.alloc_dev(slab.size());
    b.selg = L0.alloc_dev(selg.size() * 4);
    b.sels = L0.alloc_dev(sels.size() * 4);
    b.pos = L0.alloc_dev((size_t)M * 4);
    b.mo_b = L0.alloc_dev(zeros_o.size() * 4);
    b.ml_b = L0.alloc_dev(zeros_ml.size() * 4);
    b.mo_s = L0.alloc_dev(zeros_o.size() * 4);
    b.ml_s = L0.alloc_dev(zeros_ml.size() * 4);
    L0.copy(b.q, q.data(), q.size() * 2);
    L0.copy(b.k, d.k.data(), d.k.size());
    L0.copy(b.v, d.v.data(), d.v.size());
    L0.copy(b.ks, d.ks.data(), d.ks.size() * 4);
    L0.copy(b.vs, d.vs.data(), d.vs.size() * 4);
    L0.copy(b.slab, slab.data(), slab.size());
    L0.copy(b.selg, selg.data(), selg.size() * 4);
    L0.copy(b.sels, sels.data(), sels.size() * 4);
    L0.copy(b.pos, c.positions.data(), (size_t)M * 4);
    L0.copy(b.mo_b, zeros_o.data(), zeros_o.size() * 4);
    L0.copy(b.ml_b, zeros_ml.data(), zeros_ml.size() * 4);
    L0.copy(b.mo_s, zeros_o.data(), zeros_o.size() * 4);
    L0.copy(b.ml_s, zeros_ml.data(), zeros_ml.size() * 4);

    const int gqa = Hq / Hkv;
    const int npass = (gqa + 7) / 8;
    for (int pass = 0; pass < npass; ++pass) {
        int mrun = M, hq = Hq, hkv = Hkv, splits = S, head_base = pass * 8;
        float sc = scale;
        {
            uint32_t idx = 0;
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.q), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.k), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.v), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.ks), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.vs), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.selg), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.pos), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.mo_b), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 8, &b.ml_b), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 4, &hq), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 4, &hkv), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 4, &splits), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 4, &sc), "arg");
            check(zeKernelSetArgumentValue(kb, idx++, 4, &head_base), "arg");
            check(zeKernelSetGroupSize(kb, 128, 1, 1), "grp kb");
            ze_group_count_t gc{(uint32_t)Hkv, (uint32_t)S, (uint32_t)mrun};
            check(zeCommandListAppendLaunchKernel(L0.list, kb, &gc, nullptr, 0, nullptr), "launch kb");
            L0.exec();
        }
        {
            uint32_t idx = 0;
            check(zeKernelSetArgumentValue(ks, idx++, 8, &b.q), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 8, &b.slab), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 8, &b.sels), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 8, &b.pos), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 8, &b.mo_s), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 8, &b.ml_s), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 4, &hq), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 4, &hkv), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 4, &splits), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 4, &sc), "arg");
            check(zeKernelSetArgumentValue(ks, idx++, 4, &head_base), "arg");
            check(zeKernelSetGroupSize(ks, 128, 1, 1), "grp ks");
            ze_group_count_t gc{(uint32_t)Hkv, (uint32_t)S, (uint32_t)mrun};
            check(zeCommandListAppendLaunchKernel(L0.list, ks, &gc, nullptr, 0, nullptr), "launch ks");
            L0.exec();
        }
    }
    std::vector<float> mo_b(zeros_o.size()), ml_b(zeros_ml.size());
    std::vector<float> mo_s(zeros_o.size()), ml_s(zeros_ml.size());
    L0.copy(mo_b.data(), b.mo_b, mo_b.size() * 4);
    L0.copy(ml_b.data(), b.ml_b, ml_b.size() * 4);
    L0.copy(mo_s.data(), b.mo_s, mo_s.size() * 4);
    L0.copy(ml_s.data(), b.ml_s, ml_s.size() * 4);
    const bool eq_o = std::memcmp(mo_b.data(), mo_s.data(), mo_b.size() * 4) == 0;
    const bool eq_ml = std::memcmp(ml_b.data(), ml_s.data(), ml_b.size() * 4) == 0;
    const bool fin = all_finite(mo_b) && all_finite(ml_b);
    size_t diff_o = 0, diff_ml = 0;
    for (size_t i = 0; i < mo_b.size(); ++i)
        if (std::memcmp(&mo_b[i], &mo_s[i], 4) != 0) ++diff_o;
    for (size_t i = 0; i < ml_b.size(); ++i)
        if (std::memcmp(&ml_b[i], &ml_s[i], 4) != 0) ++diff_ml;
    const bool ok = eq_o && eq_ml && fin;
    std::printf("[%s] attention %-36s M=%d Hq=%d splits=%d passes=%d perm=%d : Mid_o=%zu B Mid_ml=%zu B "
                "bit_diffs=%zu/%zu finite=%d\n",
                ok ? "PASS" : "FAIL", label, M, Hq, S, npass, c.use_perm ? 1 : 0,
                mo_b.size() * 4, ml_b.size() * 4, diff_o + diff_ml, mo_b.size() + ml_b.size(), fin ? 1 : 0);
    b.free_all(L0);
    return ok;
}

bool run_store_case(Dev& L0, ze_kernel_handle_t kb, ze_kernel_handle_t ks, const char* label,
                    const std::vector<int>& positions, int local_size, int zero_row, uint64_t seed) {
    const int M = (int)positions.size();
    const int Hq = 16, Hkv = 2, D = 256;
    const int max_seq = 64;
    const float eps = 1e-6f;
    const size_t row_stride = (size_t)Hq * 512 + (size_t)2 * Hkv * 256;
    const int num_slots = 16;
    const size_t block_bytes = q4_slab_block_bytes(Hkv);
    Rng rng(seed);
    std::vector<uint16_t> qkv((size_t)M * row_stride);
    for (auto& x : qkv) x = f32_to_bf16(rng.gauss() * 0.7f);
    if (zero_row >= 0 && zero_row < M) {
        for (size_t i = (size_t)zero_row * row_stride + (size_t)Hq * 512;
             i < (size_t)(zero_row + 1) * row_stride; ++i)
            qkv[i] = 0;
    }
    std::vector<float> inv_freq(32);
    for (auto& x : inv_freq) x = 0.0005f + 0.04f * rng.unit();
    std::vector<uint16_t> qnw(256), knw(256);
    for (auto& x : qnw) x = f32_to_bf16(1.0f + 0.2f * rng.sym());
    for (auto& x : knw) x = f32_to_bf16(1.0f + 0.2f * rng.sym());
    std::vector<int> tail_slots(M);
    Q4SlabTailSlot ts;
    for (int m = 0; m < M; ++m) tail_slots[m] = ts.slot_for_pos(positions[m]);
    const uint8_t kpoison = 0xAA, vpoison = 0xBB, slab_poison = 0x55;
    std::vector<uint8_t> k_lin_host((size_t)max_seq * Hkv * D, kpoison);
    std::vector<uint8_t> v_lin_host((size_t)max_seq * Hkv * D, vpoison);
    std::vector<float> ks_host((size_t)max_seq * Hkv, -7.0f);
    std::vector<float> vs_host((size_t)max_seq * Hkv, -9.0f);
    std::vector<uint8_t> slab_host((size_t)num_slots * block_bytes, slab_poison);
    std::vector<uint16_t> qb((size_t)M * Hq * D, 0), gb = qb, qs = qb, gs = qb;

    void* d_qkv = L0.alloc_dev(qkv.size() * 2);
    void* d_pos = L0.alloc_dev((size_t)M * 4);
    void* d_inv = L0.alloc_dev(inv_freq.size() * 4);
    void* d_qnw = L0.alloc_dev(qnw.size() * 2);
    void* d_knw = L0.alloc_dev(knw.size() * 2);
    void* d_ts = L0.alloc_dev((size_t)M * 4);
    void* d_klin = L0.alloc_dev(k_lin_host.size());
    void* d_vlin = L0.alloc_dev(v_lin_host.size());
    void* d_kslin = L0.alloc_dev(ks_host.size() * 4);
    void* d_vslin = L0.alloc_dev(vs_host.size() * 4);
    void* d_qb = L0.alloc_dev(qb.size() * 2);
    void* d_gb = L0.alloc_dev(gb.size() * 2);
    void* d_qs = L0.alloc_dev(qs.size() * 2);
    void* d_gs = L0.alloc_dev(gs.size() * 2);
    void* d_slab = L0.alloc_dev(slab_host.size());
    L0.copy(d_qkv, qkv.data(), qkv.size() * 2);
    L0.copy(d_pos, positions.data(), (size_t)M * 4);
    L0.copy(d_inv, inv_freq.data(), inv_freq.size() * 4);
    L0.copy(d_qnw, qnw.data(), qnw.size() * 2);
    L0.copy(d_knw, knw.data(), knw.size() * 2);
    L0.copy(d_ts, tail_slots.data(), (size_t)M * 4);
    L0.copy(d_klin, k_lin_host.data(), k_lin_host.size());
    L0.copy(d_vlin, v_lin_host.data(), v_lin_host.size());
    L0.copy(d_kslin, ks_host.data(), ks_host.size() * 4);
    L0.copy(d_vslin, vs_host.data(), vs_host.size() * 4);
    L0.copy(d_qb, qb.data(), qb.size() * 2);
    L0.copy(d_gb, gb.data(), gb.size() * 2);
    L0.copy(d_qs, qs.data(), qs.size() * 2);
    L0.copy(d_gs, gs.data(), gs.size() * 2);
    L0.copy(d_slab, slab_host.data(), slab_host.size());

    const int gx = (local_size == 128) ? (Hq + Hkv + 7) / 8 : (Hq + Hkv);
    int dM = M, hq = Hq, hkv = Hkv;
    float deps = eps;
    {
        uint32_t idx = 0;
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_qkv), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_pos), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_inv), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_qnw), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_knw), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_qb), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_gb), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_klin), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_vlin), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_kslin), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 8, &d_vslin), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 4, &hq), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 4, &hkv), "arg");
        check(zeKernelSetArgumentValue(kb, idx++, 4, &deps), "arg");
        check(zeKernelSetGroupSize(kb, (uint32_t)local_size, 1, 1), "grp kb");
        ze_group_count_t gc{(uint32_t)gx, (uint32_t)dM, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, kb, &gc, nullptr, 0, nullptr), "launch kb");
        L0.exec();
    }
    {
        uint32_t idx = 0;
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_qkv), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_pos), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_inv), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_qnw), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_knw), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_qs), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_gs), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_slab), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 8, &d_ts), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 4, &hq), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 4, &hkv), "arg");
        check(zeKernelSetArgumentValue(ks, idx++, 4, &deps), "arg");
        check(zeKernelSetGroupSize(ks, (uint32_t)local_size, 1, 1), "grp ks");
        ze_group_count_t gc{(uint32_t)gx, (uint32_t)dM, 1};
        check(zeCommandListAppendLaunchKernel(L0.list, ks, &gc, nullptr, 0, nullptr), "launch ks");
        L0.exec();
    }
    L0.copy(k_lin_host.data(), d_klin, k_lin_host.size());
    L0.copy(v_lin_host.data(), d_vlin, v_lin_host.size());
    L0.copy(ks_host.data(), d_kslin, ks_host.size() * 4);
    L0.copy(vs_host.data(), d_vslin, vs_host.size() * 4);
    L0.copy(qb.data(), d_qb, qb.size() * 2);
    L0.copy(gb.data(), d_gb, gb.size() * 2);
    L0.copy(qs.data(), d_qs, qs.size() * 2);
    L0.copy(gs.data(), d_gs, gs.size() * 2);
    L0.copy(slab_host.data(), d_slab, slab_host.size());

    bool ok = std::memcmp(qb.data(), qs.data(), qb.size() * 2) == 0 &&
              std::memcmp(gb.data(), gs.data(), gb.size() * 2) == 0;
    size_t mismatch_rows = 0, poison_bad = 0;
    std::vector<uint8_t> written((size_t)num_slots * 4, 0);
    for (int m = 0; m < M; ++m) {
        const int pos = positions[m];
        const int slot = tail_slots[m];
        const int row = pos & 3;
        written[(size_t)slot * 4 + row] = 1;
        const uint8_t* blk = slab_host.data() + q4_slab_block_offset(Hkv, slot);
        for (int h = 0; h < Hkv; ++h) {
            const uint8_t* k_lin = k_lin_host.data() + ((size_t)pos * Hkv + h) * D;
            const uint8_t* v_lin = v_lin_host.data() + ((size_t)pos * Hkv + h) * D;
            const uint8_t* k_slab = blk + q4_slab_k_offset(Hkv, row, h);
            const uint8_t* v_slab = blk + q4_slab_v_offset(Hkv, row, h);
            const uint8_t* ks_lin = reinterpret_cast<const uint8_t*>(&ks_host[(size_t)pos * Hkv + h]);
            const uint8_t* vs_lin = reinterpret_cast<const uint8_t*>(&vs_host[(size_t)pos * Hkv + h]);
            const uint8_t* ks_slab = blk + q4_slab_k_scale_offset(Hkv, row, h);
            const uint8_t* vs_slab = blk + q4_slab_v_scale_offset(Hkv, row, h);
            if (std::memcmp(k_lin, k_slab, D) != 0 || std::memcmp(v_lin, v_slab, D) != 0 ||
                std::memcmp(ks_lin, ks_slab, 4) != 0 || std::memcmp(vs_lin, vs_slab, 4) != 0)
                ++mismatch_rows;
        }
    }
    for (int slot = 0; slot < num_slots; ++slot) {
        const uint8_t* blk = slab_host.data() + q4_slab_block_offset(Hkv, slot);
        for (int row = 0; row < 4; ++row) {
            if (written[(size_t)slot * 4 + row]) continue;
            for (int h = 0; h < Hkv; ++h) {
                for (int d = 0; d < D; ++d) {
                    if (blk[q4_slab_k_offset(Hkv, row, h) + d] != slab_poison) ++poison_bad;
                    if (blk[q4_slab_v_offset(Hkv, row, h) + d] != slab_poison) ++poison_bad;
                }
                for (int b = 0; b < 4; ++b) {
                    if (blk[q4_slab_k_scale_offset(Hkv, row, h) + b] != slab_poison) ++poison_bad;
                    if (blk[q4_slab_v_scale_offset(Hkv, row, h) + b] != slab_poison) ++poison_bad;
                }
            }
        }
    }
    ok = ok && mismatch_rows == 0 && poison_bad == 0;
    std::printf("[%s] store %-36s M=%d local=%d zero_row=%d rows=%zu poison_bad=%zu\n",
                ok ? "PASS" : "FAIL", label, M, local_size, zero_row, mismatch_rows, poison_bad);
    L0.free_dev(d_qkv); L0.free_dev(d_pos); L0.free_dev(d_inv); L0.free_dev(d_qnw); L0.free_dev(d_knw);
    L0.free_dev(d_ts); L0.free_dev(d_klin); L0.free_dev(d_vlin); L0.free_dev(d_kslin);
    L0.free_dev(d_vslin); L0.free_dev(d_qb); L0.free_dev(d_gb); L0.free_dev(d_qs);
    L0.free_dev(d_gs); L0.free_dev(d_slab);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <qwen4_ops_decode128_dg2.bin|.spv>\n", argv[0]);
        return 2;
    }
    Dev L0;
    L0.init();
    ze_module_handle_t mod = L0.module(argv[1]);
    ze_kernel_handle_t k_attn_base = L0.kernel(mod, "qwen4_qsa_sparse_attn_stage1_i8");
    ze_kernel_handle_t k_attn_slab = L0.kernel(mod, "qwen4_qsa_sparse_attn_stage1_i8_slab");
    ze_kernel_handle_t k_store_base = L0.kernel(mod, "qwen4_qkv_gate_norm_rope_store_i8_v2");
    ze_kernel_handle_t k_store_slab = L0.kernel(mod, "qwen4_qkv_gate_norm_rope_store_i8_v2_slab");

    const int Hkv = 2, max_seq = 2200;
    HostKv d;
    make_host_kv(d, max_seq, Hkv, 0xC0FFEEULL);
    const int num_groups = max_seq / 4;
    const int num_slots = num_groups + 64;
    std::vector<int> slot_id(num_groups), slot_perm(num_groups);
    for (int g = 0; g < num_groups; ++g) slot_id[g] = g;
    std::iota(slot_perm.begin(), slot_perm.end(), 0);
    {
        Rng rng(2026);
        for (int i = num_groups - 1; i > 0; --i)
            std::swap(slot_perm[i], slot_perm[rng.range(0, i)]);
    }

    const std::vector<AttnCase> cases = {
        {"short_ctx_id", {0, 1, 2, 3, 4, 5, 6, 7}, false, true, 1, 16, 2, false},
        {"short_ctx_perm_splits3", {0, 1, 2, 3, 4, 5, 6, 7}, false, true, 3, 16, 2, true},
        {"full512_id_tail0_3", {2045, 2046, 2047, 2048, 2050, 2051, 2052, 2053}, false, true, 1, 16, 2, false},
        {"full512_perm_splits4", {2045, 2046, 2047, 2048, 2050, 2051, 2052, 2053}, false, true, 4, 16, 2, true},
        {"shared_tail_perm_splits3", {2047, 2048, 2049, 2050}, false, false, 3, 16, 2, true},
        {"short_ctx_holes_splits8", {0, 1, 2, 3, 4, 5, 6, 7}, true, true, 8, 16, 2, false},
        {"full512_holes_perm_splits5", {2045, 2046, 2047, 2048, 2050, 2051, 2052, 2053}, true, true, 5, 16, 2, true},
        {"one_row_tail2_splits64_perm", {2049}, false, true, 64, 16, 2, true},
        {"gqa12_perm_both_head_bases", {2048, 2049, 2050, 2051}, false, true, 2, 24, 2, true},
    };
    int failures = 0;
    uint64_t qseed = 0x51AB0001ULL;
    for (const AttnCase& c : cases) {
        const std::vector<int>& mapg = c.use_perm ? slot_perm : slot_id;
        if (!run_attention_case(L0, k_attn_base, k_attn_slab, c.name, c, d, mapg, num_slots, qseed++))
            ++failures;
    }

    {
        std::vector<int> pos10;
        for (int i = 0; i < 10; ++i) pos10.push_back(i);
        if (!run_store_case(L0, k_store_base, k_store_slab, "m10_local16_pos0_9_partial", pos10, 16, 3, 0x5701))
            ++failures;
    }
    {
        std::vector<int> pos18;
        for (int i = 0; i < 18; ++i) pos18.push_back(i);
        if (!run_store_case(L0, k_store_base, k_store_slab, "m18_local128_packed_pos0_17", pos18, 128, 5, 0x5702))
            ++failures;
    }
    {
        if (!run_store_case(L0, k_store_base, k_store_slab, "m1_local16_pos4", {4}, 16, 0, 0x5703))
            ++failures;
    }

    zeKernelDestroy(k_attn_base);
    zeKernelDestroy(k_attn_slab);
    zeKernelDestroy(k_store_base);
    zeKernelDestroy(k_store_slab);
    if (failures) {
        std::printf("SLAB ORACLE FAILED (%d failure(s))\n", failures);
        return 1;
    }
    std::printf("ALL SLAB ORACLE CHECKS PASSED (byte-exact baseline vs slab)\n");
    return 0;
}
