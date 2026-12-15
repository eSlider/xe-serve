// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Grouped routed-expert compute for DeepSeek-V4.1 EXL3 layers at S > 16 rows: Level-Zero launch sequence of one block
// (plan and tables: src/dsv41_moe_prefill_plan.hpp). Used by DeepseekV41Model::moe_exl3_grouped_prefill() and by
// tests/test_dsv41_grouped_prefill_moe_gpu.cpp, so the real-shape test runs the launches the model runs.
//
// Per block of pairs:
//   INT8 pairs (I8 and Strip tiles, block positions [n_dec, np)): exl3_moe_input_had128_actq_slab_g128 for w1 + w3;
//     I8 row tiles through exl3_mul1_moe_pre_i8_slab_b*; Strip experts through exl3_dp_strip_i8_slab_b* (dequantize
//     each expert's projection once) + exl3_dp_gemm_i8_grp (one GEMM over all their row tiles).
//   Dec pairs (tiles of <= 16 rows, block positions [0, n_dec)): exl3_moe_input_had128_slab_bf16 +
//     exl3_mul1_moe_dec_slab_b*, the kernels of the S <= 16 grouped path.
//   dsv41_swiglu over the block (in place in gp), the same three families for w2 into per-pair outputs, then
//   dsv41_moe_accum_block_bf16 adds the block's pairs to the FP32 accumulator in each token's combine order.
// Every row runs the arithmetic of its per-expert tile, and the accumulator receives each token's experts one by one in
// ascending expert order, so it equals the per-expert path bit for bit.

#include "dsv41_moe_prefill_plan.hpp"
#include "exl3_dense_prefill_plan.hpp"
#include "l0_runtime.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace xe2 {

struct Dsv41MoePrefillKernels {
    ze_kernel_handle_t actq = nullptr;                              // exl3_moe_input_had128_actq_slab_g128 (decode128)
    ze_kernel_handle_t rot = nullptr;                               // exl3_moe_input_had128_slab_bf16 (decode128)
    ze_kernel_handle_t dec_b3 = nullptr;                            // exl3_mul1_moe_dec_slab_b3 (decode128)
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> dec{};      // exl3_mul1_moe_dec_slab_b4..b16 (decode128)
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> pre_i8{};    // exl3_mul1_moe_pre_i8_slab_b4..b10 (qwen4_exl3)
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> strip{};     // exl3_dp_strip_i8_slab_b4..b10 (exl3_dense_prefill_l2)
    ze_kernel_handle_t gemm = nullptr;                              // exl3_dp_gemm_i8_grp (exl3_dense_prefill_l2)
    ze_kernel_handle_t swiglu = nullptr;                            // dsv41_swiglu
    ze_kernel_handle_t accum = nullptr;                             // dsv41_moe_accum_block_bf16

    ze_kernel_handle_t dec_kernel(int bits2) const {
        const int idx = exl3_bits2_index(bits2);
        const ze_kernel_handle_t k = bits2 == 3 ? dec_b3 : (idx >= 0 ? dec[(size_t)idx] : nullptr);
        if (k == nullptr) throw std::runtime_error("Fail-closed: no grouped EXL3 MoE decode kernel for bits2=" + std::to_string(bits2));
        return k;
    }
    template <size_t N>
    static ze_kernel_handle_t i8_kernel(const std::array<ze_kernel_handle_t, N>& ks, int bits2) {
        const int idx = exl3_i8_bits2_index(bits2);
        const ze_kernel_handle_t k = idx >= 0 ? ks[(size_t)idx] : nullptr;
        if (k == nullptr) throw std::runtime_error("Fail-closed: no grouped EXL3 INT8 prefill kernel for bits2=" + std::to_string(bits2));
        return k;
    }
};

// One expert per slot: (w_pack, suh, svh) x (w1, w3, w2) at off[3 * part + {0, 1, 2}].
struct Dsv41ExpertSlab {
    const void* slab = nullptr;
    uint64_t slot_bytes = 0;
    std::array<uint64_t, 9> off{};
    std::array<int, 3> bits2{};   // w1, w3, w2
};

struct Dsv41MoePrefillBufs {
    uint8_t *q8 = nullptr, *sx = nullptr, *xh = nullptr;
    void *gp = nullptr, *up = nullptr, *a8d = nullptr, *sxd = nullptr, *xhd = nullptr;
    void *a_g = nullptr, *a_u = nullptr, *a_d = nullptr, *wq = nullptr;
    Dsv41MoeScratchSizes sz;
};

struct Dsv41MoeBlockIo {
    const void* x = nullptr;       // [S, H] BF16 MoE input
    const void* d_tok = nullptr;   // [P] token of every pair (new numbering)
    const void* d_pw = nullptr;    // [P] routing weight of every pair (new numbering)
    const void* d_ord = nullptr;   // [S * top_k] combine order (new pair ids)
    const void* d_tab = nullptr;   // the wave's int32 tables (Dsv41MoeBlockTables offsets)
    void* acc = nullptr;           // [S, H] FP32 accumulator
    int H = 0, I = 0, top_k = 0;
    float swiglu_limit = 0.0f;
};

inline void dsv41_moe_prefill_block(L0Runtime& rt, const Dsv41MoePrefillKernels& k, const Dsv41ExpertSlab& es,
                                    const Dsv41MoePrefillBufs& b, const Dsv41MoeBlock& blk, const Dsv41MoeBlockTables& tb,
                                    const Dsv41MoeBlockIo& io) {
    const int H = io.H, I = io.I;
    const int np = blk.np, nd = blk.n_dec, nq = np - nd;
    const uint64_t sb = es.slot_bytes;
    const auto& off = es.off;
    const auto& bits = es.bits2;
    void* none = nullptr;
    auto T = [&](int o) { return (void*)((const uint8_t*)io.d_tab + (size_t)o * 4); };
    const uint8_t* tok_b = (const uint8_t*)io.d_tok + (size_t)blk.p0 * 4;
    void* pslot_q = (uint8_t*)T(tb.pslot) + (size_t)nd * 4;
    uint8_t* a8g = b.q8;
    uint8_t* a8u = b.q8 + dsv41_moe_align256((size_t)nq * (size_t)H);
    uint8_t* sxg = b.sx;
    uint8_t* sxu = b.sx + b.sz.sx_half;
    uint8_t* xhg = b.xh;
    uint8_t* xhu = b.xh + b.sz.xh_half;
    uint8_t* gp_q = (uint8_t*)b.gp + (size_t)nd * (size_t)I * 2;
    uint8_t* up_q = (uint8_t*)b.up + (size_t)nd * (size_t)I * 2;
    // Strip experts: dequantize projection z of every item once, then one GEMM over all their row tiles.
    auto strip = [&](const void* a8, const void* sxp, const void* xhp, void* outp, int bits2, int N, int Kd,
                     uint64_t w_off, uint64_t svh_off) {
        rt.launch(Dsv41MoePrefillKernels::i8_kernel(k.strip, bits2), (uint32_t)((N + 127) / 128),
                  (uint32_t)((Kd / 128 + kExl3DpBlocksPerItem - 1) / kExl3DpBlocksPerItem), (uint32_t)tb.n_sitem,
                  128u, 1u, 1u, es.slab, T(tb.sitem), b.wq, sb, w_off, N, Kd, kExl3DpBlocksPerItem);
        rt.launch(k.gemm, (uint32_t)(N / kExl3DpWgTileN), (uint32_t)tb.n_srt, 1u, (uint32_t)kExl3DpWgThreads, 1u, 1u,
                  a8, sxp, xhp, b.wq, es.slab, T(tb.srt), outp, sb, svh_off, nq, N, Kd, 1);
    };

    // w1 and w3
    if (nq > 0) {
        rt.launch(k.actq, (uint32_t)nq, 2u, 1u, 128u, 1u, 1u, io.x, tok_b + (size_t)nd * 4, pslot_q, es.slab,
                  a8g, sxg, xhg, a8u, sxu, xhu, sb, off[1], off[4], nq, H);
    }
    if (tb.n_i8t > 0) {
        if (bits[0] == bits[1]) {
            rt.launch(Dsv41MoePrefillKernels::i8_kernel(k.pre_i8, bits[0]), (uint32_t)((I + 127) / 128), (uint32_t)tb.n_i8t, 2u,
                      128u, 1u, 1u, a8g, sxg, xhg, a8u, sxu, xhu, es.slab, T(tb.i8t), gp_q, up_q,
                      sb, off[0], off[2], off[3], off[5], nq, I, H, 1);
        } else {
            rt.launch(Dsv41MoePrefillKernels::i8_kernel(k.pre_i8, bits[0]), (uint32_t)((I + 127) / 128), (uint32_t)tb.n_i8t, 1u,
                      128u, 1u, 1u, a8g, sxg, xhg, a8g, sxg, xhg, es.slab, T(tb.i8t), gp_q, gp_q,
                      sb, off[0], off[2], off[0], off[2], nq, I, H, 1);
            rt.launch(Dsv41MoePrefillKernels::i8_kernel(k.pre_i8, bits[1]), (uint32_t)((I + 127) / 128), (uint32_t)tb.n_i8t, 1u,
                      128u, 1u, 1u, a8u, sxu, xhu, a8u, sxu, xhu, es.slab, T(tb.i8t), up_q, up_q,
                      sb, off[3], off[5], off[3], off[5], nq, I, H, 1);
        }
    }
    if (tb.n_sitem > 0) {
        strip(a8g, sxg, xhg, gp_q, bits[0], I, H, off[0], off[2]);
        strip(a8u, sxu, xhu, up_q, bits[1], I, H, off[3], off[5]);
    }
    if (nd > 0) {
        rt.launch(k.rot, (uint32_t)(H / 128), (uint32_t)nd, 2u, 16u, 1u, 1u,
                  io.x, tok_b, T(tb.pslot), es.slab, b.a_g, b.a_u, sb, off[1], off[4], nd, H);
        if (bits[0] == bits[1]) {
            rt.launch(k.dec_kernel(bits[0]), (uint32_t)((I + 127) / 128), (uint32_t)tb.n_dgrp, 2u, 512u, 1u, 1u,
                      b.a_g, b.a_u, es.slab, T(tb.dgrp), b.gp, b.up, sb, off[0], off[2], off[3], off[5], I, H, 1);
        } else {
            rt.launch(k.dec_kernel(bits[0]), (uint32_t)((I + 127) / 128), (uint32_t)tb.n_dgrp, 1u, 512u, 1u, 1u,
                      b.a_g, b.a_g, es.slab, T(tb.dgrp), b.gp, b.gp, sb, off[0], off[2], off[0], off[2], I, H, 1);
            rt.launch(k.dec_kernel(bits[1]), (uint32_t)((I + 127) / 128), (uint32_t)tb.n_dgrp, 1u, 512u, 1u, 1u,
                      b.a_u, b.a_u, es.slab, T(tb.dgrp), b.up, b.up, sb, off[3], off[5], off[3], off[5], I, H, 1);
        }
    }
    rt.launch(k.swiglu, (uint32_t)((I + 15) / 16), (uint32_t)np, 1u, 16u, 1u, 1u,
              b.gp, b.up, (const uint8_t*)io.d_pw + (size_t)blk.p0 * 4, b.gp, I, io.swiglu_limit, 1);

    // w2 into the per-pair outputs yp, which reuse q8 (the w1 / w3 INT8 activations are dead now)
    uint8_t* yp = b.q8;
    uint8_t* yp_q = b.q8 + (size_t)nd * (size_t)H * 2;
    if (nq > 0) {
        rt.launch(k.actq, (uint32_t)nq, 1u, 1u, 128u, 1u, 1u, gp_q, none, pslot_q, es.slab,
                  b.a8d, b.sxd, b.xhd, b.a8d, b.sxd, b.xhd, sb, off[7], off[7], nq, I);
    }
    if (tb.n_i8t > 0) {
        rt.launch(Dsv41MoePrefillKernels::i8_kernel(k.pre_i8, bits[2]), (uint32_t)((H + 127) / 128), (uint32_t)tb.n_i8t, 1u,
                  128u, 1u, 1u, b.a8d, b.sxd, b.xhd, b.a8d, b.sxd, b.xhd, es.slab, T(tb.i8t), yp_q, yp_q,
                  sb, off[6], off[8], off[6], off[8], nq, H, I, 1);
    }
    if (tb.n_sitem > 0) strip(b.a8d, b.sxd, b.xhd, yp_q, bits[2], H, I, off[6], off[8]);
    if (nd > 0) {
        rt.launch(k.rot, (uint32_t)(I / 128), (uint32_t)nd, 1u, 16u, 1u, 1u,
                  b.gp, none, T(tb.pslot), es.slab, b.a_d, b.a_d, sb, off[7], off[7], nd, I);
        rt.launch(k.dec_kernel(bits[2]), (uint32_t)((H + 127) / 128), (uint32_t)tb.n_dgrp, 1u, 512u, 1u, 1u,
                  b.a_d, b.a_d, es.slab, T(tb.dgrp), yp, yp, sb, off[6], off[8], off[6], off[8], H, I, 1);
    }
    rt.launch(k.accum, (uint32_t)((H + 255) / 256), (uint32_t)tb.n_tok, 1u, 256u, 1u, 1u,
              yp, io.d_ord, T(tb.tok), io.acc, H, io.top_k, blk.p0, np);
}

}  // namespace xe2
