// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Grouped EXL3 mul1 projection for DeepSeek-V4.1 attn.wo_a: G independent [N, K] weights of one bitrate stored in one
// slab (group g at offset g), applied in ONE launch of the routed-MoE kernels of qwen4_exl3.cl instead of G launches
// plus 2 * G slice copies. Pair p = r * G + g reads x[p * K .. p * K + K) (row r, head block g of the attention output)
// and writes y[p * N .. p * N + N) (row r, columns [g * N, g * N + N) of wa), so neither side needs a copy.
//   rows <= kDsv41GroupDecRows: exl3_mul1_moe_dec_* in its grouped mode, one work-group per (group, 128 columns) over
//                                all rows of the group, so each group's weights are decoded once per call instead of
//                                once per row. The kernel is M-invariant, so decode (1 row) and verify (S rows) give
//                                identical rows (test G8d).
//   more rows:                   exl3_mul1_moe_pre_f16_* over group-major 128-pair tiles (input rotated in that order).

#include "l0_runtime.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kDsv41GroupBitrates = 7;    // b4 b5 b6 b7 b8 b10 b12: the bitrates with routed-MoE kernels
inline constexpr int kDsv41GroupDecRows = 16;    // same split as the dense projections (decode kernels up to 16 rows)

struct Dsv41Exl3GroupKernels {
    ze_kernel_handle_t pairs = nullptr;   // dsv41_group_pairs (deepseek_v41_ops)
    ze_kernel_handle_t prep = nullptr;    // exl3_moe_input_had128_bf16 (qwen4_exl3_decode128)
    std::array<ze_kernel_handle_t, kDsv41GroupBitrates> dec{};   // exl3_mul1_moe_dec_b* (qwen4_exl3_decode128)
    std::array<ze_kernel_handle_t, kDsv41GroupBitrates> pre{};   // exl3_mul1_moe_pre_f16_b* (qwen4_exl3)
};

// Scratch of one call: ids / perm [rows * G] int, tiles [G * ceil(rows / 128) * 3] int, n_tiles [1] int,
// a [rows * G * K] fp16 (the rotated input); grp: the device copy of dsv41_exl3_group_grp_table(G) (constant).
struct Dsv41Exl3GroupScratch {
    void* ids = nullptr;
    void* perm = nullptr;
    void* tiles = nullptr;
    void* n_tiles = nullptr;
    void* a = nullptr;
    const void* grp = nullptr;
};

// Group descriptors of exl3_mul1_moe_dec_* (Grp != 0) for every decode row count: entry rows - 1 (rows = 1..16) holds
// 6 * G ints laid out as the kernel reads them (gs = G): [0, G) expert = group u, [G, 2G) row mask, [2G, 3G) 4-bit
// slot of rows 0..7, [3G, 4G) of rows 8..15, [4G, 6G) unused (rows 16..31). Row t of group u is pair t * G + u.
inline constexpr int kDsv41GroupGrpInts = 6;
inline std::vector<int32_t> dsv41_exl3_group_grp_table(int G) {
    if (G < 1 || G > 16) throw std::runtime_error("Fail-closed: grouped EXL3 decode supports 1..16 groups");
    std::vector<int32_t> t((size_t)kDsv41GroupDecRows * kDsv41GroupGrpInts * (size_t)G, 0);
    for (int rows = 1; rows <= kDsv41GroupDecRows; ++rows) {
        int32_t* e = t.data() + (size_t)(rows - 1) * kDsv41GroupGrpInts * (size_t)G;
        for (int u = 0; u < G; ++u) {
            uint32_t lo = 0, hi = 0;
            for (int r = 0; r < 8; ++r) lo |= (uint32_t)u << (4 * r);
            for (int r = 0; r < 8; ++r) hi |= (uint32_t)u << (4 * r);
            e[u] = u;
            e[G + u] = (int32_t)((1u << rows) - 1u);
            e[2 * G + u] = (int32_t)lo;
            e[3 * G + u] = (int32_t)hi;
        }
    }
    return t;
}

inline Dsv41Exl3GroupKernels dsv41_exl3_group_kernels(L0Runtime& rt, ze_module_handle_t mod_ds, ze_module_handle_t mod_exl3,
                                                      ze_module_handle_t mod_exl3_128) {
    auto zero_spill = [&](ze_module_handle_t m, const std::string& name) {
        ze_kernel_handle_t k = rt.get_kernel(m, name);
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(k, &kp) == ZE_RESULT_SUCCESS && kp.spillMemSize > 0) {
            throw std::runtime_error("Fail-closed: kernel '" + name + "' spilled " + std::to_string(kp.spillMemSize) + " B");
        }
        return k;
    };
    static constexpr const char* kBits[kDsv41GroupBitrates] = {"b4", "b5", "b6", "b7", "b8", "b10", "b12"};
    Dsv41Exl3GroupKernels k;
    k.pairs = zero_spill(mod_ds, "dsv41_group_pairs");
    k.prep = zero_spill(mod_exl3_128, "exl3_moe_input_had128_bf16");
    for (int i = 0; i < kDsv41GroupBitrates; ++i) {
        k.dec[(size_t)i] = zero_spill(mod_exl3_128, std::string("exl3_mul1_moe_dec_") + kBits[i]);
        k.pre[(size_t)i] = zero_spill(mod_exl3, std::string("exl3_mul1_moe_pre_f16_") + kBits[i]);
    }
    return k;
}

// slot = exl3_bits2_index(bits2), which must be < kDsv41GroupBitrates. K and N are multiples of 128.
inline void dsv41_exl3_group_linear(L0Runtime& rt, const Dsv41Exl3GroupKernels& k, const Dsv41Exl3GroupScratch& s, int slot,
                                    const void* x, const void* w_pack, const void* suh, const void* svh, void* y,
                                    int rows, int G, int N, int K) {
    if (slot < 0 || slot >= kDsv41GroupBitrates || rows < 1 || G < 1 || N % 128 != 0 || K % 128 != 0) {
        throw std::runtime_error("Fail-closed: dsv41_exl3_group_linear on an unsupported shape or bitrate");
    }
    const int P = rows * G;
    const bool dec = rows <= kDsv41GroupDecRows;
    rt.launch(k.pairs, (uint32_t)((P + 255) / 256), 1u, 1u, 256u, 1u, 1u, s.ids, s.perm, s.tiles, s.n_tiles, rows, G);
    rt.launch(k.prep, (uint32_t)(K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, x, suh, s.ids, dec ? static_cast<void*>(nullptr) : s.perm, s.a, P, K, G, 1);
    if (dec) {
        if (!s.grp || G > 16) throw std::runtime_error("Fail-closed: grouped EXL3 decode without its group table");
        // dual gate/up signature: the second operand set is unused with a grid depth of 1; top_k = G maps row t of
        // group u to pair t * G + u
        const void* grp = static_cast<const uint8_t*>(s.grp) + (size_t)(rows - 1) * kDsv41GroupGrpInts * (size_t)G * 4;
        rt.launch(k.dec[(size_t)slot], (uint32_t)(N / 128), 1u, (uint32_t)G, 512u, 1u, 1u, s.a, w_pack, svh, y, s.a, w_pack, svh, y,
                  s.ids, grp, P, N, K, G, G, G, rows > 8 ? 1 : 0, 1);
    } else {
        const int n_tiles = G * ((rows + 127) / 128);
        rt.launch(k.pre[(size_t)slot], (uint32_t)(n_tiles * (N / 128)), 1u, 1u, 128u, 1u, 1u, s.a, w_pack, svh, s.perm, s.tiles,
                  s.n_tiles, y, P, N, K, G, 1);
    }
}

}  // namespace xe2
