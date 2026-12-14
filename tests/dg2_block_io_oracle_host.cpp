// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// Host side of the DG2 2-D block IO oracle (tests/dg2_block_io_oracle.cl).
//
// Loads a SPIR-V module with the oracle kernels, fills a 2-D region with a unique
// value per element (v = y * 1000 + x), dispatches every variant for several
// coordinates, and compares each lane's destination slots against a CPU model of
// SPV_INTEL_2d_block_io (see the comment at the top of the .cl file).
//
// All buffers are Level Zero host USM so the test needs no copy commands: clear,
// launch, synchronize, read.
//
// usage: dg2_block_io_oracle <oracle.spv>
// exit code 0 = every case matches, 1 = at least one case differs.

#include <level_zero/ze_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kLanes = 16;
constexpr int kRows = 64;        // rows in the 2-D region
constexpr int kCols = 256;       // 16-bit elements per row
constexpr int kPitchBytes = kCols * 2;

void check(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS) {
        std::fprintf(stderr, "FATAL %s ze_result_t=0x%08x\n", what, (unsigned)r);
        std::exit(2);
    }
}

// ---- CPU model of the mapping (SPV_INTEL_2d_block_io) ----------------------

struct Variant {
    const char* name;
    const char* kernel;
    int elem_bytes;    // 2 or 4
    int block_w;       // columns per block, in elements
    int block_h;       // rows per block
    int count;         // Block Count
    bool transform;    // 16-bit VNNI transform
    bool transpose;    // 32-bit transpose
    int slots;         // destination elements per invocation
    bool out32;        // destination slot type
};

int next_pow2(int v) {
    int p = 1;
    while (p < v) p <<= 1;
    return p;
}

// Width of the region in elements for a given element size: width and pitch are
// both kPitchBytes, so a 32-bit view has half as many elements per row.
int cols_of(int elem_bytes) { return kPitchBytes / elem_bytes; }

uint32_t pattern(int elem_bytes, int y, int x) {
    if (y < 0 || y >= kRows || x < 0 || x >= cols_of(elem_bytes)) return 0;
    const uint32_t v = (uint32_t)y * 1000u + (uint32_t)x;
    return elem_bytes == 4 ? v : (v & 0x7FFFu);
}

// Fill the byte image of the region so that element (y, x) of a 16-bit or 32-bit
// view holds pattern(elem_bytes, y, x).
void fill_image(void* dst, int elem_bytes) {
    std::memset(dst, 0, (size_t)kRows * kPitchBytes);
    const int cols = cols_of(elem_bytes);
    for (int y = 0; y < kRows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const uint32_t v = pattern(elem_bytes, y, x);
            uint8_t* base = static_cast<uint8_t*>(dst) + (size_t)y * kPitchBytes;
            if (elem_bytes == 4) std::memcpy(base + (size_t)x * 4, &v, 4);
            else { const uint16_t h = (uint16_t)v; std::memcpy(base + (size_t)x * 2, &h, 2); }
        }
    }
}

std::vector<uint32_t> model(const Variant& v, int cx, int cy, int lane) {
    std::vector<uint32_t> out((size_t)v.slots, 0u);
    const int padded_w = v.transpose ? v.block_w : next_pow2(v.block_w);
    const int per_group = padded_w / kLanes;
    if (v.transpose) {
        // Block Height is padded, then transposed: invocation l holds the
        // block_w consecutive elements of original row (cy + l).
        for (int r = 0; r < v.block_w; ++r) out[(size_t)r] = pattern(v.elem_bytes, cy + lane, cx + r);
        return out;
    }
    if (v.transform) {
        // Row pairs packed into one uint, lower row in the lower half.
        for (int k = 0; k < v.block_h / 2; ++k) {
            const uint32_t lo = pattern(v.elem_bytes, cy + 2 * k, cx + lane);
            const uint32_t hi = pattern(v.elem_bytes, cy + 2 * k + 1, cx + lane);
            out[(size_t)k] = lo | (hi << 16);
        }
        return out;
    }
    // Plain load: block-major, then row-major, then the lane's column group.
    for (int k = 0; k < v.count; ++k) {
        for (int r = 0; r < v.block_h; ++r) {
            for (int e = 0; e < per_group; ++e) {
                const int x = cx + k * v.block_w + lane * per_group + e;
                out[(size_t)(k * v.block_h * per_group + r * per_group + e)] =
                    pattern(v.elem_bytes, cy + r, x);
            }
        }
    }
    return out;
}

// ---- Level Zero plumbing ---------------------------------------------------

struct Runner {
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t list = nullptr;
    ze_module_handle_t module = nullptr;
    void* h_in = nullptr;      // host USM, kRows * kCols * 4 bytes
    void* h_out16 = nullptr;   // host USM, kLanes * 64 * 2 bytes
    void* h_out32 = nullptr;   // host USM, kLanes * 16 * 4 bytes
    size_t in_bytes = (size_t)kRows * kCols * 4;
    size_t out16_bytes = (size_t)kLanes * 64 * 2;
    size_t out32_bytes = (size_t)kLanes * 16 * 4;

    void init(const char* spv_path) {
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
        uint32_t ng = 0;
        check(zeDeviceGetCommandQueueGroupProperties(dev, &ng, nullptr), "queue groups");
        std::vector<ze_command_queue_group_properties_t> groups(ng);
        for (auto& g : groups) g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        check(zeDeviceGetCommandQueueGroupProperties(dev, &ng, groups.data()), "queue groups");
        uint32_t ordinal = 0;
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
        ze_result_t r = zeModuleCreate(ctx, dev, &md, &module, &log);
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
        check(r, "zeModuleCreate");
        uint32_t nk = 0;
        check(zeModuleGetKernelNames(module, &nk, nullptr), "kernel names");
        std::printf("kernels in module: %u\n", nk);

        ze_host_mem_alloc_desc_t hd{};
        hd.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
        check(zeMemAllocHost(ctx, &hd, in_bytes, 64, &h_in), "alloc h_in");
        check(zeMemAllocHost(ctx, &hd, out16_bytes, 64, &h_out16), "alloc h_out16");
        check(zeMemAllocHost(ctx, &hd, out32_bytes, 64, &h_out32), "alloc h_out32");
        std::memset(h_in, 0, in_bytes);
        std::memset(h_out16, 0, out16_bytes);
        std::memset(h_out32, 0, out32_bytes);
    }

    // Dispatch one subgroup of a kernel that takes (in, out, w, h, pitch, cx, cy).
    void launch(const char* name, void* out_ptr, int cx, int cy) {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = name;
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(module, &kd, &k), name);
        check(zeKernelSetGroupSize(k, kLanes, 1, 1), "group size");
        const int width_b = kPitchBytes;
        const int height = kRows;
        const int pitch_b = kPitchBytes;
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &h_in), "arg0");
        check(zeKernelSetArgumentValue(k, 1, sizeof(void*), &out_ptr), "arg1");
        check(zeKernelSetArgumentValue(k, 2, sizeof(int), &width_b), "arg2");
        check(zeKernelSetArgumentValue(k, 3, sizeof(int), &height), "arg3");
        check(zeKernelSetArgumentValue(k, 4, sizeof(int), &pitch_b), "arg4");
        check(zeKernelSetArgumentValue(k, 5, sizeof(int), &cx), "arg5");
        check(zeKernelSetArgumentValue(k, 6, sizeof(int), &cy), "arg6");
        ze_group_count_t gc{1, 1, 1};
        check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "launch");
        check(zeCommandListClose(list), "close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "sync");
        check(zeCommandListReset(list), "reset");
        zeKernelDestroy(k);
    }

    void canary() {
        ze_kernel_desc_t kd{};
        kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kd.pKernelName = "tcanary";
        ze_kernel_handle_t k = nullptr;
        check(zeKernelCreate(module, &kd, &k), "tcanary create");
        check(zeKernelSetGroupSize(k, kLanes, 1, 1), "tcanary group size");
        check(zeKernelSetArgumentValue(k, 0, sizeof(void*), &h_out32), "tcanary arg0");
        ze_group_count_t gc{1, 1, 1};
        check(zeCommandListAppendLaunchKernel(list, k, &gc, nullptr, 0, nullptr), "tcanary launch");
        check(zeCommandListClose(list), "tcanary close");
        check(zeCommandQueueExecuteCommandLists(queue, 1, &list, nullptr), "tcanary exec");
        check(zeCommandQueueSynchronize(queue, UINT64_MAX), "tcanary sync");
        check(zeCommandListReset(list), "tcanary reset");
        zeKernelDestroy(k);
        const uint32_t* u = static_cast<const uint32_t*>(h_out32);
        std::printf("canary: lane0=0x%08x lane15=0x%08x\n", u[0], u[kLanes - 1]);
        if (u[0] != 0xCAFE0000u || u[kLanes - 1] != (0xCAFE0000u | (kLanes - 1))) {
            std::fprintf(stderr, "FATAL canary mismatch: the dispatch path is broken, not the shim\n");
            std::exit(2);
        }
        std::memset(h_out32, 0, out32_bytes);
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <oracle.spv>\n", argv[0]);
        return 2;
    }
    Runner R;
    R.init(argv[1]);
    R.canary();

    const Variant variants[] = {
        {"16b_8r16x1c", "t16b_8r16x1c", 2, 16, 8, 1, false, false, 8, false},
        {"16b_16r16x1c", "t16b_16r16x1c", 2, 16, 16, 1, false, false, 16, false},
        {"16b_8r16x2c", "t16b_8r16x2c", 2, 16, 8, 2, false, false, 16, false},
        {"16b_16r16x2c", "t16b_16r16x2c", 2, 16, 16, 2, false, false, 32, false},
        {"16b_32r16x2c", "t16b_32r16x2c", 2, 16, 32, 2, false, false, 64, false},
        {"32b_8r16x1c", "t32b_8r16x1c", 4, 16, 8, 1, false, false, 8, true},
        {"transform_16b_16r16x1c", "t16b_transform_16r16x1c", 2, 16, 16, 1, true, false, 8, true},
        {"transpose_32b_16r8x1c", "t32b_transpose_16r8x1c", 4, 8, 16, 1, false, true, 8, true},
    };

    int failures = 0;
    std::printf("\n%-26s %-18s %-6s %s\n", "variant", "case", "result",
                "first difference (lane/slot expected -> got)");
    std::printf("%-26s %-18s %-6s %s\n", "--------------------------", "------------------", "------",
                "--------------------------------------------------------");
    for (const auto& v : variants) {
        fill_image(R.h_in, v.elem_bytes);
        const int cols = cols_of(v.elem_bytes);
        const int cases[][3] = {
            {32, 8, 0},                  // interior, 16-aligned
            {10, 5, 1},                  // interior, not 16-aligned
            {cols - 16, 8, 2},           // right edge: the second block is out of range
            {32, kRows - 3, 3},          // bottom edge: partial rows read as zero
        };
        for (const auto& c : cases) {
            void* out_ptr = v.out32 ? R.h_out32 : R.h_out16;
            const size_t bytes = v.out32 ? R.out32_bytes : R.out16_bytes;
            std::memset(out_ptr, 0, bytes);
            R.launch(v.kernel, out_ptr, c[0], c[1]);
            const char* case_name = c[2] == 0 ? "interior" : c[2] == 1 ? "interior-unaligned"
                                  : c[2] == 2 ? "right-edge" : "bottom-edge";
            int bad = 0, bad_lane = -1, bad_slot = -1;
            uint32_t bad_exp = 0, bad_got = 0;
            for (int lane = 0; lane < kLanes && bad == 0; ++lane) {
                const auto exp = model(v, c[0], c[1], lane);
                for (int i = 0; i < v.slots; ++i) {
                    const uint32_t e = exp[(size_t)i];
                    uint32_t g;
                    if (v.out32) {
                        g = static_cast<const uint32_t*>(out_ptr)[(size_t)lane * v.slots + i];
                    } else {
                        const uint16_t* u = static_cast<const uint16_t*>(out_ptr);
                        g = u[(size_t)lane * v.slots + i];
                    }
                    if (e != g) {
                        bad_lane = lane;
                        bad_slot = i;
                        bad_exp = e;
                        bad_got = g;
                        ++bad;
                        break;
                    }
                }
            }
            if (bad == 0) {
                std::printf("%-26s %-18s PASS\n", v.name, case_name);
            } else {
                ++failures;
                std::printf("%-26s %-18s FAIL   lane %d slot %d  exp 0x%04x (%u) -> got 0x%04x (%u)\n",
                            v.name, case_name, bad_lane, bad_slot, bad_exp, bad_exp, bad_got, bad_got);
            }
        }
    }
    std::printf("\n%s: %d failing case(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
