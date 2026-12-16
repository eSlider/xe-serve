// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Decode-only cold-KV slab layout for Qwen4 QSA INT8 KV (plain RoPE, prototype scope).
// No Level-Zero dependency: shared by host pack helpers, the CPU oracle and the GPU oracle.
//
// One slab block packs four consecutive tokens (one indexer compression group) for all Hkv KV
// heads, so one BCS copy moves a complete miss block. Storage is [layer][slot][2080*Hkv B]:
// with Hkv = 2 one block is 4160 B (K 2048 + V 2048 + K scale 32 + V scale 32).
//
// Byte layout within block `slot` (all offsets in bytes, base 64 B aligned):
//   K data     [0, 4*Hkv*256)             local row r=0..3, head h=0..Hkv-1 at
//                                         ((r*Hkv + h) * 256), 256 B per token/head row (token-major,
//                                         head-interleaved exactly like the baseline K_cache row).
//   V data     [4*Hkv*256, 8*Hkv*256)     same indexing as K data.
//   K scales   [8*Hkv*256, +4*Hkv*4)      FP32 per token/head at (r*Hkv + h)*4.
//   V scales   [+4*Hkv*4, +8*Hkv*4)       FP32 per token/head at (r*Hkv + h)*4.
// Total block bytes = 2*4*Hkv*256 + 2*4*Hkv*4 = 2080*Hkv (Hkv=2 -> 4160 = 65*64).
//
// Alignment: the slab base is 64 B aligned (L0Runtime::alloc_device(..., 64)); the block stride
// 4160 = 65*64 keeps every Hkv=2 block base 64 B aligned. Every K/V row offset is a multiple of
// 256 B, so every row the kernels load with intel_sub_group_block_read4 (16 B aligned) or write
// with intel_sub_group_block_write_uc8 (8 B aligned) is at least 64 B aligned. Every FP32 scale
// offset is 4 B aligned. No vectorized load change is needed relative to the linear kernels.
//
// Host tail-slot rule (decode): at pos % 4 == 0 the host allocates a fresh slab slot for the new
// four-token block; positions 1..3 of that block reuse the same tail slot. The store kernel takes
// tail_slots[m] and writes token pos to local row pos & 3, i.e. logical token row
// tail_slot*4 + (pos & 3), in the packed block above. The sparse-attention kernel receives
// sel_slots[m][0..511] = slot of each selected full group (-1 padding) and sel_slots[m][512] =
// tail slot for the partial block. Baseline tail_len = (pos+1) - 4*((pos+1)>>2) is 1..3 inside a
// block (0 at a 4-token boundary, where the completed group is selected normally); the kernels
// keep that formula and the local-row logic covers all four local rows 0..3.
//
// Note on the Gate 0 microbenchmark: it measured 4096 B BCS block copies; a real Hkv=2 slab block
// is 4160 B (+1.6%). The copy count is identical (one copy per miss block).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace xe2 {

inline constexpr int kQ4SlabBlockTokens = 4;
inline constexpr int kQ4SlabHeadDim = 256;
inline constexpr int kQ4SlabSelGroups = 512;
inline constexpr int kQ4SlabSelSlots = kQ4SlabSelGroups + 1;  // tail slot at [512]

inline constexpr size_t q4_slab_k_bytes(int hkv) {
    return (size_t)hkv * (size_t)kQ4SlabBlockTokens * (size_t)kQ4SlabHeadDim;
}

inline constexpr size_t q4_slab_block_bytes(int hkv) {
    return 2 * q4_slab_k_bytes(hkv) +
           (size_t)kQ4SlabBlockTokens * (size_t)hkv * 2 * sizeof(float);
}

inline constexpr size_t q4_slab_block_offset(int hkv, int slot) {
    if (slot < 0) throw std::out_of_range("q4_slab_block_offset: negative slot");
    return (size_t)slot * q4_slab_block_bytes(hkv);
}

inline constexpr size_t q4_slab_row_index(int hkv, int local_row, int hkv_head) {
    if (local_row < 0 || local_row >= kQ4SlabBlockTokens)
        throw std::out_of_range("q4_slab_row_index: local_row out of range");
    if (hkv_head < 0 || hkv_head >= hkv) throw std::out_of_range("q4_slab_row_index: head out of range");
    return (size_t)local_row * (size_t)hkv + (size_t)hkv_head;
}

inline constexpr size_t q4_slab_k_offset(int hkv, int local_row, int hkv_head) {
    return q4_slab_row_index(hkv, local_row, hkv_head) * (size_t)kQ4SlabHeadDim;
}

inline constexpr size_t q4_slab_v_offset(int hkv, int local_row, int hkv_head) {
    return q4_slab_k_bytes(hkv) + q4_slab_k_offset(hkv, local_row, hkv_head);
}

inline constexpr size_t q4_slab_k_scale_offset(int hkv, int local_row, int hkv_head) {
    return 2 * q4_slab_k_bytes(hkv) + q4_slab_row_index(hkv, local_row, hkv_head) * sizeof(float);
}

inline constexpr size_t q4_slab_v_scale_offset(int hkv, int local_row, int hkv_head) {
    return q4_slab_k_scale_offset(hkv, 0, 0) +
           (size_t)kQ4SlabBlockTokens * (size_t)hkv * sizeof(float) +
           q4_slab_row_index(hkv, local_row, hkv_head) * sizeof(float);
}

static_assert(kQ4SlabBlockTokens == 4, "slab block is 4 tokens");
static_assert(q4_slab_k_bytes(2) == 2048, "Hkv=2 K region is 2048 B");
static_assert(q4_slab_block_bytes(2) == 4160, "Hkv=2 block is K+V+scales = 4160 B");
static_assert(q4_slab_v_offset(2, 0, 0) == 2048, "V starts after K");
static_assert(q4_slab_k_scale_offset(2, 0, 0) == 4096, "K scales start at 4096");
static_assert(q4_slab_v_scale_offset(2, 0, 0) == 4128, "V scales start at 4128");
static_assert(q4_slab_v_scale_offset(2, 3, 1) + sizeof(float) == 4160, "last V scale ends the block");

// Pack one token row from baseline linear layout ([Hkv,256] K/V, [Hkv] FP32 scales) into a slab
// block's local row. The caller owns poisoning/unwritten rows of partial tail blocks.
inline void q4_slab_pack_token(uint8_t* slab, int hkv, int slot, int local_row,
                               const int8_t* k_tok, const int8_t* v_tok,
                               const float* k_scale_tok, const float* v_scale_tok) {
    if (!slab || !k_tok || !v_tok || !k_scale_tok || !v_scale_tok)
        throw std::invalid_argument("q4_slab_pack_token: null pointer");
    uint8_t* blk = slab + q4_slab_block_offset(hkv, slot);
    for (int h = 0; h < hkv; ++h) {
        std::memcpy(blk + q4_slab_k_offset(hkv, local_row, h),
                    k_tok + (size_t)h * kQ4SlabHeadDim, kQ4SlabHeadDim);
        std::memcpy(blk + q4_slab_v_offset(hkv, local_row, h),
                    v_tok + (size_t)h * kQ4SlabHeadDim, kQ4SlabHeadDim);
        std::memcpy(blk + q4_slab_k_scale_offset(hkv, local_row, h), k_scale_tok + h, sizeof(float));
        std::memcpy(blk + q4_slab_v_scale_offset(hkv, local_row, h), v_scale_tok + h, sizeof(float));
    }
}

// Pack n_tokens (1..4) starting at tok0 from the baseline linear arrays
// K/V [max_seq, Hkv, 256] and K/V scale [max_seq, Hkv] into a slab block.
inline void q4_slab_pack_block(uint8_t* slab, int hkv, int slot, int tok0, int n_tokens,
                               const int8_t* k_linear, const int8_t* v_linear,
                               const float* k_scale_linear, const float* v_scale_linear,
                               size_t max_seq) {
    if (n_tokens < 1 || n_tokens > kQ4SlabBlockTokens)
        throw std::out_of_range("q4_slab_pack_block: n_tokens must be 1..4");
    if (tok0 < 0 || (size_t)tok0 + (size_t)n_tokens > max_seq)
        throw std::out_of_range("q4_slab_pack_block: token range out of bounds");
    const size_t row_elems = (size_t)hkv * kQ4SlabHeadDim;
    for (int r = 0; r < n_tokens; ++r) {
        const size_t tok = (size_t)tok0 + (size_t)r;
        q4_slab_pack_token(slab, hkv, slot, r,
                           k_linear + tok * row_elems, v_linear + tok * row_elems,
                           k_scale_linear + tok * (size_t)hkv, v_scale_linear + tok * (size_t)hkv);
    }
}

// Unpack one slab local row back to baseline token-row form (oracle/CPU test helper).
inline void q4_slab_read_token(const uint8_t* slab, int hkv, int slot, int local_row,
                               int8_t* k_tok, int8_t* v_tok,
                               float* k_scale_tok, float* v_scale_tok) {
    if (!slab || !k_tok || !v_tok || !k_scale_tok || !v_scale_tok)
        throw std::invalid_argument("q4_slab_read_token: null pointer");
    const uint8_t* blk = slab + q4_slab_block_offset(hkv, slot);
    for (int h = 0; h < hkv; ++h) {
        std::memcpy(k_tok + (size_t)h * kQ4SlabHeadDim,
                    blk + q4_slab_k_offset(hkv, local_row, h), kQ4SlabHeadDim);
        std::memcpy(v_tok + (size_t)h * kQ4SlabHeadDim,
                    blk + q4_slab_v_offset(hkv, local_row, h), kQ4SlabHeadDim);
        std::memcpy(k_scale_tok + h, blk + q4_slab_k_scale_offset(hkv, local_row, h), sizeof(float));
        std::memcpy(v_scale_tok + h, blk + q4_slab_v_scale_offset(hkv, local_row, h), sizeof(float));
    }
}

// Map baseline sel_groups[512] (group indices, -1 padding) through group_slot[group] to the
// slab kernel's sel_slots[513]; sel_slots[512] is the tail slot.
inline void q4_slab_map_sel_slots(int* sel_slots, const int* sel_groups, const int* group_slot,
                                  int num_groups, int tail_slot) {
    if (!sel_slots || !sel_groups || !group_slot || num_groups < 0)
        throw std::invalid_argument("q4_slab_map_sel_slots: invalid argument");
    for (int i = 0; i < kQ4SlabSelGroups; ++i) {
        const int g = sel_groups[i];
        if (g == -1) {
            sel_slots[i] = -1;
        } else {
            if (g < 0 || g >= num_groups) throw std::out_of_range("q4_slab_map_sel_slots: group out of range");
            sel_slots[i] = group_slot[g];
        }
    }
    sel_slots[kQ4SlabSelGroups] = tail_slot;
}

// Reference host tail-slot allocation for decode: allocate fresh at pos % 4 == 0, reuse at 1..3.
// The returned slot is what the store kernel receives as tail_slots[m] for this position.
struct Q4SlabTailSlot {
    int tail_slot = -1;
    int next_slot = 0;
    int slot_for_pos(int pos) {
        if ((pos & 3) == 0) tail_slot = next_slot++;
        return tail_slot;
    }
};

}  // namespace xe2
