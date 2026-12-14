// SPDX-License-Identifier: Apache-2.0
#include "propose_finish_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void test_cross_generation_stress() {
    xe2::ProposeFinishPool pool(4);
    const int sizes[] = {2, 4, 8, 1, 3, 7, 2, 8, 4, 5};
    constexpr int kRounds = 400;

    for (int r = 0; r < kRounds; ++r) {
        const int n = sizes[r % (int)(sizeof(sizes) / sizeof(sizes[0]))];
        std::vector<std::atomic<int>> hits((size_t)n);
        for (int i = 0; i < n; ++i) hits[(size_t)i].store(0, std::memory_order_relaxed);
        std::vector<int> out((size_t)n, -1);

        pool.run(n, [&](int idx) {
            // Deliberately stagger worker exit times so earlier-generation workers
            // overlap with the caller starting the next generation.
            if (((r + idx) & 7) == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(25));
            }
            hits[(size_t)idx].fetch_add(1, std::memory_order_relaxed);
            out[(size_t)idx] = r * 100 + idx;
        });

        for (int i = 0; i < n; ++i) {
            check(hits[(size_t)i].load(std::memory_order_relaxed) == 1,
                  "each item executed exactly once");
            check(out[(size_t)i] == r * 100 + i,
                  "item output matches current generation");
        }
    }
}

void test_exception_propagation_and_recovery() {
    xe2::ProposeFinishPool pool(3);
    bool caught = false;
    try {
        pool.run(6, [](int idx) {
            if (idx == 3) throw std::runtime_error("worker_boom");
            if (idx == 5) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()) == "worker_boom");
    }
    check(caught, "worker exception propagates to caller without deadlock");

    // Pool must remain healthy after an exception.
    std::vector<int> vals(4, 0);
    pool.run(4, [&](int idx) { vals[(size_t)idx] = idx + 10; });
    for (int i = 0; i < 4; ++i) {
        check(vals[(size_t)i] == i + 10, "pool recovers cleanly after worker exception");
    }
}

} // namespace

int main() {
    test_cross_generation_stress();
    test_exception_propagation_and_recovery();
    if (g_fail == 0) {
        std::printf("test_propose_finish_pool_cpu: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test_propose_finish_pool_cpu: %d FAIL(s)\n", g_fail);
    return 1;
}
