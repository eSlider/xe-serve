// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// L2-strip dequant-once dense EXL3 prefill: Level-Zero launch wrapper for kernels/exl3_dense_prefill_l2.cl.
//
// One call runs a whole dense projection part (fused or not) for a prefill chunk:
//   1. rotate + (INT8: per-128-group quantize) the activations with the existing input-prep kernels,
//   2. for every N-strip: decode the trellis weights once into an L2-resident VNNI scratch, then run one XMX GEMM
//      whose epilogue applies H128, svh and the INT8 zero-bias term and writes BF16 straight into the fused output
//      row (ldc / col_off), so multi-part projections need no staging copy.
// Any engine with EXL3 mul1 dense projections can use it (Qwen3 hybrid today; Gemma-4 / Llama / Inkling-2 later):
// it only needs the canonical 128-K super-tile weight pack, suh / svh vectors and BF16 activations.

#include "exl3_dense_prefill_plan.hpp"
#include "l0_runtime.hpp"

#include <array>
#include <string>

namespace xe2 {

struct Exl3DpKernels {
    ze_module_handle_t module = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  strip_i8{};   // b4, b5, b6, b7, b8, b10
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> strip_f16{};  // b4 .. b16
    ze_kernel_handle_t gemm_i8  = nullptr;
    ze_kernel_handle_t gemm_f16 = nullptr;
    // Input prep kernels of the existing module qwen4_exl3_decode128 (supplied by the caller, which already loaded it).
    ze_kernel_handle_t prep_f16 = nullptr;  // exl3_input_had128_bf16
    ze_kernel_handle_t prep_i8  = nullptr;  // exl3_input_had128_actq_g128
    int cores = kExl3DpCores;               // Xe cores of the device = work-groups per GEMM wave (strip planner input)
    bool ready() const { return module != nullptr && gemm_f16 != nullptr; }
};

// Device buffers shared by all projections of one engine (sized by the caller for its largest M and K).
struct Exl3DpScratch {
    void* strip = nullptr;  // >= exl3_dp_scratch_bytes()
    void* a_f16 = nullptr;  // [M, K] FP16 rotated activations (StripFp16)
    void* a_i8  = nullptr;  // [M, K] INT8 rotated activations (StripInt8)
    void* sx    = nullptr;  // [K / 128, M] FP32 per-group scales (StripInt8)
    void* xhat  = nullptr;  // [M] FP32 sum of the dequantized rotated activations (StripInt8)
};

struct Exl3DpPart {
    const void* x      = nullptr;  // [M, K] BF16 activations (the normalized hidden state)
    const void* suh    = nullptr;  // [K] FP16
    const void* w_pack = nullptr;  // canonical 128-K super-tile layout [(K/128) * 2 * bits2, N] uint32
    const void* svh    = nullptr;  // [N] FP16
    void*       out    = nullptr;  // BF16 output base; this part writes columns [col_off, col_off + N) of every row
    int M = 0, N = 0, K = 0, bits2 = 0;
    int ldc = 0;                   // output row pitch in elements (the fused projection width)
    int col_off = 0;               // first output column of this part
    int apply_h128 = 1;            // 1 for every dense projection (output Hadamard)
    bool prep_done = false;        // the scratch already holds this x rotated with this suh (same M, K, path)
};

inline Exl3DpKernels exl3_dp_load_kernels(L0Runtime& l0, const std::string& kernel_dir, bool want_i8,
                                          ze_kernel_handle_t prep_f16, ze_kernel_handle_t prep_i8) {
    Exl3DpKernels k;
    {
        ze_device_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        if (zeDeviceGetProperties(l0.device_, &props) == ZE_RESULT_SUCCESS && props.numSlices > 0 && props.numSubslicesPerSlice > 0) {
            k.cores = static_cast<int>(props.numSlices * props.numSubslicesPerSlice);
        }
    }
    k.module = l0.load_module(kernel_dir, "exl3_dense_prefill_l2", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    auto zero_spill = [](ze_kernel_handle_t h, const std::string& name) -> ze_kernel_handle_t {
        ze_kernel_properties_t zp{};
        zp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(h, &zp), name.c_str());
        if (zp.spillMemSize != 0) {
            throw std::runtime_error("Fail-closed: EXL3 strip kernel " + name + " violated the 0-spill gate (spillMemSize=" +
                                     std::to_string(zp.spillMemSize) + ")");
        }
        return h;
    };
    static constexpr const char* kBitNames[kExl3NumAllBitrates] = {"b4", "b5", "b6", "b7", "b8", "b10", "b12", "b14", "b16"};
    for (size_t i = 0; i < k.strip_f16.size(); ++i) {
        const std::string nm = std::string("exl3_dp_strip_f16_") + kBitNames[i];
        k.strip_f16[i] = zero_spill(l0.get_kernel(k.module, nm), nm);
    }
    k.gemm_f16 = zero_spill(l0.get_kernel(k.module, "exl3_dp_gemm_f16"), "exl3_dp_gemm_f16");
    k.prep_f16 = prep_f16;
    if (want_i8) {
        for (size_t i = 0; i < k.strip_i8.size(); ++i) {
            const std::string nm = std::string("exl3_dp_strip_i8_") + kBitNames[i];
            k.strip_i8[i] = zero_spill(l0.get_kernel(k.module, nm), nm);
        }
        k.gemm_i8 = zero_spill(l0.get_kernel(k.module, "exl3_dp_gemm_i8"), "exl3_dp_gemm_i8");
        k.prep_i8 = prep_i8;
    }
    return k;
}

// Runs one dense part end to end. path must be StripInt8 or StripFp16 (exl3_dp_choose).
inline void exl3_dp_launch_part(L0Runtime& l0, const Exl3DpKernels& k, const Exl3DpScratch& s, Exl3DpPath path,
                                const Exl3DpPart& p) {
    if (path == Exl3DpPath::Legacy || !k.ready() || !exl3_dp_shape_ok(p.N, p.K) || p.M < 1) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part without strip kernels or on an unsupported shape");
    }
    const bool i8 = path == Exl3DpPath::StripInt8;
    const int slot = i8 ? exl3_dp_i8_slot(p.bits2) : exl3_dp_f16_slot(p.bits2);
    if (slot < 0) throw std::runtime_error("Fail-closed: exl3_dp_launch_part invalid bits2=" + std::to_string(p.bits2));
    ze_kernel_handle_t k_strip = i8 ? k.strip_i8[static_cast<size_t>(slot)] : k.strip_f16[static_cast<size_t>(slot)];
    if (k_strip == nullptr || (i8 && (k.gemm_i8 == nullptr || k.prep_i8 == nullptr || s.a_i8 == nullptr || s.sx == nullptr || s.xhat == nullptr))) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part INT8 strips were not loaded / allocated");
    }
    const Exl3DpStripPlan plan = exl3_dp_plan_strips(p.N, p.K, path, p.M, k.cores);
    if (plan.strip_bytes > exl3_dp_scratch_bytes()) {
        throw std::runtime_error("Fail-closed: exl3_dp_launch_part strip does not fit the scratch");
    }

    if (p.prep_done) {
    } else if (i8) {
        l0.launch(k.prep_i8, (uint32_t)p.M, 1u, 1u, 128u, 1u, 1u, p.x, p.suh, s.a_i8, s.sx, s.xhat, p.M, p.K);
    } else {
        l0.launch(k.prep_f16, (uint32_t)(p.K / 128), (uint32_t)p.M, 1u, 16u, 1u, 1u, p.x, p.suh, s.a_f16, p.M, p.K);
    }
    const uint32_t blk_groups = (uint32_t)((p.K / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem);
    const uint32_t gy = (uint32_t)((p.M + kExl3DpWgTileM - 1) / kExl3DpWgTileM);
    for (int n_begin = 0; n_begin < p.N; n_begin += plan.strip_cols) {
        const int n_cnt = std::min(plan.strip_cols, p.N - n_begin);
        l0.launch(k_strip, (uint32_t)((n_cnt + 127) / 128), blk_groups, 1u, 128u, 1u, 1u,
                  p.w_pack, s.strip, p.N, n_begin, n_cnt, p.K, kExl3DpBlocksPerItem);
        const uint32_t gx = (uint32_t)((n_cnt + kExl3DpWgTileN - 1) / kExl3DpWgTileN);
        if (i8) {
            l0.launch(k.gemm_i8, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_i8, s.sx, s.xhat, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
        } else {
            l0.launch(k.gemm_f16, gx, gy, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                      s.a_f16, s.strip, p.svh, p.out, p.M, n_cnt, p.K, n_begin, p.ldc, p.col_off, p.apply_h128);
        }
    }
}

}  // namespace xe2
