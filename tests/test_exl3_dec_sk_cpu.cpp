// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU checks of the Split-K EXL3 dense decode planner (src/exl3_dense_dec_sk.hpp):
//   1. the split of the projection shapes measured on B70 (64 work-group slots; tests/test_exl3_dec_sk_gpu.cpp),
//   2. every K lane of every split owns at least one 128-row block,
//   3. the partial scratch allocated at load covers every (N, K) at M = 16, for B70 and the 20-core bmg_g21 SKUs,
//   4. full grids stay single-pass.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_exl3_dec_sk_cpu.cpp -o test_exl3_dec_sk_cpu

#include "../src/exl3_dense_dec_sk.hpp"

#include <cstdio>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

int main() {
    struct Case { int N, K, sk; const char* tag; };
    const Case b70[] = {
        {512, 2048, 4, "qwen4 k/v_proj, shared gate/up (16 K blocks cap the split)"},
        {640, 2048, 4, "qwen4 index_qk_proj"},
        {1152, 1152, 2, "qwen4 vision attention (9 K blocks)"},
        {2048, 512, 1, "qwen4 shared down_proj (4 K blocks)"},
        {2048, 4096, 8, "qwen4 o_proj / out_proj"},
        {4096, 2048, 1, "qwen4 in_proj_z: half-full grid, short K"},
        {8192, 2048, 1, "qwen4 q_proj / in_proj_qkv: full grid"},
        {512, 5120, 8, "dsv41 wkv, compressor wkv / wgate"},
        {1024, 4096, 8, "dsv41 wo_a slice"},
        {1280, 5120, 8, "dsv41 wq_a"},
        {2304, 5120, 8, "dsv41 shared w1 / w3"},
        {4096, 1280, 1, "dsv41 indexer wq_b: half-full grid, short K"},
        {5120, 8192, 8, "dsv41 wo_b: half-full grid, long K"},
        {5120, 2304, 1, "dsv41 shared w2: half-full grid, short K"},
        {1024, 3840, 4, "gemma4-12b k/v (30 K blocks)"},
    };
    for (const Case& c : b70) {
        const int sk = exl3_dec_sk_split(c.N, c.K, 64);
        CHECK(sk == c.sk, "%s N=%d K=%d: sk=%d, expected %d", c.tag, c.N, c.K, sk, c.sk);
    }
    for (const int target : {40, 64}) {   // B580 / B60 (20 Xe cores), B70 (32 Xe cores)
        int bad_lane = 0, bad_bytes = 0, bad_full = 0;
        for (int N = 128; N <= 4 * target * 128; N += 128) {
            for (int K = 128; K <= 16384; K += 128) {
                const int sk = exl3_dec_sk_split(N, K, target);
                bad_lane += sk > 1 && 4 * sk > K / 128;
                bad_bytes += exl3_dec_sk_part_bytes(sk, 16, N) > exl3_dec_sk_max_part_bytes(target) && sk > 1;
                bad_full += (N + 127) / 128 >= target && sk != 1;
                bad_lane += sk != 1 && sk != 2 && sk != 4 && sk != 8;
            }
        }
        CHECK(bad_lane == 0, "target=%d: %d splits leave a K lane without a block or are not 2/4/8", target, bad_lane);
        CHECK(bad_bytes == 0, "target=%d: %d shapes overflow the partial scratch", target, bad_bytes);
        CHECK(bad_full == 0, "target=%d: %d full grids were split", target, bad_full);
    }
    std::printf("test_exl3_dec_sk_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
