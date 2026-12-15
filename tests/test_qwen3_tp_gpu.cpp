// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Native two-card integration gate. Run once per head format (default BF16,
// XE_Q3_INT8_HEAD=1 for W8A16). Needs the current kernel pack and a Qwen3 checkpoint.
//   cmake --build build --target test_qwen3_tp_gpu -j
//   build/test_qwen3_tp_gpu MODEL_DIR kernels
#include "qwen3_hybrid_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Reference {
    std::vector<int> tokens;
    std::vector<float> first_logits;
};

void check_topk(xe2::Qwen3HybridEngine& e, int rows, const int* greedy) {
    const int v = e.cfg_.vocab_size;
    std::vector<float> logits((size_t)rows * v), val(rows * 64);
    std::vector<int> ids(rows * 64), order(v);
    e.read_all_logits(logits.data(), rows);
    e.read_topk_logits(rows, 64, val.data(), ids.data());
    for (int r = 0; r < rows; ++r) {
        const float* row = logits.data() + (size_t)r * v;
        require(std::all_of(row, row + v, [](float x) { return std::isfinite(x); }), "non-finite logit");
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 64, order.end(), [&](int a, int b) {
            return row[a] == row[b] ? a < b : row[a] > row[b];
        });
        require(order[0] == greedy[r], "global argmax mismatch");
        for (int j = 0; j < 64; ++j) {
            require(order[j] == ids[64*r+j] && row[order[j]] == val[64*r+j], "global top-64 mismatch");
        }
    }
}

void run(const char* model, const char* kernels, bool p2p, bool sp, bool bcs, Reference& ref) {
    setenv("XE_TP_NO_P2P", p2p ? "0" : "1", 1);
    setenv("XE_Q3_TP_SP", sp ? "1" : "0", 1);
    setenv("XE_Q3_TP_BCS", bcs ? "1" : "0", 1);
    // A loaded MTP head forces all-reduce prefill, which would turn the RS/AG arms into a second AR run (#159).
    setenv("XE_NO_MTP", "1", 1);
    xe2::Qwen3HybridTPGroup g({0, 1}, false, kernels, model, 8192, 2048);
    require(g.peer_p2p() == p2p, "requested P2P transport unavailable");
    auto& e = g.leader();
    require(!e.cfg_.has_mtp && e.tp_.sp == sp, "requested prefill schedule (RS/AG or AR) is not the one that runs");
    require(!bcs || e.tp_.overlap, "test requested BCS but the copy engines were unavailable");
    e.use_dpas_m1_ = true;
    const bool baseline = ref.tokens.empty();
    const int V = e.cfg_.vocab_size;
    std::vector<int> tok(2048), pos(2048), out(2048);
    std::vector<float> logits(V);
    int at = 0;
    auto prefill = [&] {
        e.reset_state();
        at = 0;
        // Reuse the event pool, take the non-tiled path for an odd M, then
        // gather one final hidden row for a head with vocabulary on both GPUs.
        for (int m : {2048, 17, 2048}) {
            for (int i = 0; i < m; ++i) tok[i] = (37 * (at + i) + 42) % V;
            std::iota(pos.begin(), pos.begin() + m, at);
            const bool last = at == 2065;
            e.forward_batch(tok.data(), pos.data(), m, last ? out.data() : nullptr,
                            last, last ? logits.data() : nullptr);
            at += m;
        }
        if (ref.first_logits.empty()) ref.first_logits = logits;
        require(std::memcmp(ref.first_logits.data(), logits.data(), V * sizeof(float)) == 0,
                "prefill FP32 logits differ from host all-reduce");
        check_topk(e, 1, &out[2047]);
        return out[2047];
    };
    int token = prefill();
    std::vector<int> actual{token};
    for (int j = 1; j < 64; ++j, ++at) {
        const auto records = e.l0_.records_;
        e.forward_batch(&token, &at, 1, &token);
        if (j > 1) require(e.l0_.records_ == records, "serial step re-recorded");
        actual.push_back(token);
    }
    if (baseline) ref.tokens = actual;
    require(actual == ref.tokens, "64-token serial parity mismatch");

    require(prefill() == ref.tokens[0], "reset+prefill changed the first token");
    for (int j = 0, step = 0; j + 1 < 64; ++step) {
        const int m = std::min(2 + step % 7, 63 - j);
        std::iota(pos.begin(), pos.begin() + m, at);
        const auto records = e.l0_.records_;
        e.forward_batch(&ref.tokens[j], pos.data(), m, out.data(), true, nullptr, true);
        if (step >= 7 && m == 2 + step % 7)
            require(e.l0_.records_ == records, "repeated verify shape re-recorded");
        require(std::equal(out.begin(), out.begin()+m, ref.tokens.begin()+j+1), "verify != serial");
        check_topk(e, m, out.data());
        const int commit = std::max(1, m - step % 3);
        e.commit_gdn_state(at, commit);
        j += commit;
        at += commit;
    }
    std::printf("PASS: %s %s %s: serial 0/64, verify, full logits, top-64\n",
                p2p ? "P2P" : "host", sp ? "RS/AG" : "AR", bcs ? "BCS" : "CCS");
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: test_qwen3_tp_gpu MODEL_DIR KERNEL_DIR\n"); return 2; }
    try {
        Reference ref;
        for (bool p2p : {false, true}) {
            run(argv[1], argv[2], p2p, false, false, ref);
            run(argv[1], argv[2], p2p, true, false, ref);
            run(argv[1], argv[2], p2p, true, true, ref);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
