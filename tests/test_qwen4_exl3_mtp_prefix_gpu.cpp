// SPDX-License-Identifier: Apache-2.0
// Run with the EXL3 kernel directory. Check each compacted draft row against the full FP32 head.
#include "../src/l0_runtime.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using xe2::L0Runtime;
using u16 = uint16_t;
using u32 = uint32_t;
std::mt19937 rng(193);
template <class T> struct Buf {
    L0Runtime& r;
    std::vector<T> host;
    size_t sz;
    void* ptr;
    Buf(L0Runtime& rt, int n) : r(rt), host(n), sz(n * sizeof(T)), ptr(rt.alloc_device(sz)) {}
    void up() {
        L0Runtime::DmaUnwindGuard guard(r);
        r.h2d(ptr, host.data(), sz);
        r.sync();
    }
    void clear() {
        std::fill(host.begin(), host.end(), T(112));
        up();
    }
    auto down() {
        L0Runtime::DmaUnwindGuard guard(r);
        r.d2h(host.data(), ptr, sz);
        r.sync();
        return host;
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { r.free_device(ptr, sz); }
};
} // namespace
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    L0Runtime rt(0);
    auto mod = rt.load_module(argv[1], "qwen4_exl3_decode128");
    constexpr int N = 4096, K = 2048;
    Buf<u16> x(rt, 16 * K), s(rt, N);
    Buf<u32> w(rt, N * K / 4), y(rt, N * 16 + 128);
    for (auto& v : w.host)
        v = rng();
    for (auto& v : x.host)
        v = (rng() & 0x8000) | (0x2a00 + rng() % 4096);
    for (auto& v : s.host)
        v = 0x3400 + rng() % 1024;
    w.up();
    x.up();
    s.up();
    int cases = 0;
    // Use the physical weight pitch even when dispatching only a prefix.
    for (int bits : {8, 10, 12, 16}) {
        auto name = "exl3_mul1_lmhead_dec_b" + std::to_string(bits);
        auto kernel = rt.get_kernel(mod, name.c_str());
        for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16}) {
            auto run = [&](int n) {
                y.clear();
                rt.launch(kernel, n / 128, 1, 1, 512, 1, 1, x.ptr, w.ptr, s.ptr, y.ptr, m, N, K, 1);
                auto* ptr = static_cast<u32*>(y.ptr);
                if (n < N)
                    for (int r = 1; r < m; ++r)
                        rt.d2d(ptr + r * n, ptr + r * N, n * sizeof(float));
                rt.sync();
                return y.down();
            };
            auto full = run(N);
            for (int n : {128, 384, 1024, 2048}) {
                const auto small = run(n);
                for (int r = 0; r < m; ++r)
                    for (int col = 0; col < n; ++col) {
                        if (full[r * N + col] != small[r * n + col]) {
                            printf("FAIL %d %d %d %d %d\n", bits, m, n, r, col);
                            return 1;
                        }
                    }
                for (size_t j = m * N; j < small.size(); ++j)
                    if (small[j] != 112) return 1;
                ++cases;
            }
        }
    }
    printf("EXL3 prefix vs full head: PASS %d bitwise cases\n", cases);
}
