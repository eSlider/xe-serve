// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
#pragma once

// Argument block and grid of the dsv41_exl3_repack_expert kernel (kernels/deepseek_v41_ops.cl): the GPU repack of one
// cold DeepSeek-V4.1 EXL3 expert (w1, w3, w2) from the raw NVMe tile layout to the supertile slot layout, one launch.

#include <cstdint>

namespace xe2 {

// Must match dsv41_rp3 in kernels/deepseek_v41_ops.cl field for field (all offsets are bytes from the raw / slot base).
struct Dsv41Repack3 {
    uint64_t raw_off[9];   // [projection * 3 + {w, suh, svh}] inside the staged raw expert
    uint64_t dst_off[9];   // same parts inside the slot
    int32_t k[3];
    int32_t n[3];
    int32_t bits2[3];
};
static_assert(sizeof(Dsv41Repack3) == 184, "Dsv41Repack3 must match the dsv41_rp3 kernel struct");

constexpr int kDsv41RepackTiles = 8;   // RP_T: column tiles of 16 per work-group

// Work-groups of the launch (local size 256).
inline uint32_t dsv41_repack_groups(const Dsv41Repack3& d) {
    uint64_t g = 0;
    for (int p = 0; p < 3; ++p) {
        const int tn = d.n[p] >> 4;
        g += (uint64_t)(d.k[p] >> 7) * (uint64_t)((tn + kDsv41RepackTiles - 1) / kDsv41RepackTiles);
    }
    return (uint32_t)g;
}

}  // namespace xe2
