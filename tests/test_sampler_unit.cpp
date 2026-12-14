// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/sampler.hpp"

#include <array>
#include <cassert>
#include <cmath>

using namespace xe2;

int main() {
    SamplingParams p;
    TokenPenaltyState state;
    state.seed_prompt({0, 0, 1, 4});
    state.push_generated(0);
    state.push_generated(2);
    state.push_generated(2);
    state.push_generated(4);
    p.repetition_penalty = 2.0f;
    p.presence_penalty = 0.5f;
    p.frequency_penalty = 0.25f;
    constexpr std::array original{8.0f, -2.0f, 4.0f, 1.0f, -INFINITY};
    auto row = original;
    state.apply_to_logits(row.data(), row.size(), p);
    assert((row == std::array{3.25f, -4.0f, 1.0f, 1.0f, -INFINITY}));
    state.pop_generated(2);
    state.pop_generated(2);
    row = original;
    state.apply_to_logits(row.data(), row.size(), p);
    assert(row[2] == 4.0f);
    p.presence_penalty = -1.0f;
    p.frequency_penalty = -1.0f;
    p.repetition_penalty = 1.0f;
    row = original;
    state.apply_to_logits(row.data(), row.size(), p);
    assert(row[0] == 10.0f && row[1] == original[1]);

    // Frequency and presence counts expire. Repetition still sees the prompt and all generated tokens.
    p = {};
    p.penalty_last_n = 2;
    p.presence_penalty = 0.5f;
    p.frequency_penalty = 0.25f;
    p.repetition_penalty = 2.0f;
    TokenPenaltyState recent;
    recent.seed_prompt({1});
    for (int token : {0, 2, 2}) recent.push_generated(token, p);
    row = original;
    recent.apply_to_logits(row.data(), row.size(), p);
    assert((row == std::array{4.0f, -4.0f, 1.0f, 1.0f, -INFINITY}));
    recent.push_generated(3, p);
    row = original;
    recent.apply_to_logits(row.data(), row.size(), p);
    assert(row[2] == 1.25f && row[3] == -0.25f);
    recent.push_generated(0, p);
    row = original;
    recent.apply_to_logits(row.data(), row.size(), p);
    assert(row[0] == 3.25f && row[2] == 2.0f);

    // A window by itself must preserve the ordinary selection path.
    p = {};
    p.penalty_last_n = 64;
    assert(!p.has_penalties() && !p.needs_cpu_selection());

    const std::array logits{4.0f, 3.8f, 1.0f, 0.0f};
    const std::array ids{0, 1, 2, 3};
    p = {};
    p.temperature = 0.7f;
    p.top_k = 3;
    p.min_p = 0.5f;
    Sampler full(4), topk(4), with_probs(5);
    for (int i = 0; i < 50; ++i) {
        const int chosen = full.sample_one(logits.data(), logits.size(), p);
        assert(chosen == 0 || chosen == 1);
        assert(topk.sample_from_topk(logits.data(), ids.data(), 3, p) == chosen);
    }
    std::vector<int> active;
    std::vector<float> probs;
    with_probs.sample_topk_with_probs(logits.data(), ids.data(), 3, p, active, probs);
    assert((active == std::vector{0, 1}));
    assert(std::abs(probs[0] + probs[1] - 1.0f) < 1e-6f);
    const std::array edge{0.0f, -30.0f};
    p.temperature = 1.0f;
    p.min_p = std::exp(-31.0f);
    with_probs.sample_topk_with_probs(edge.data(), ids.data(), edge.size(), p, active, probs);
    assert(active.size() == 2 && probs[1] > 0.0f);
    p.min_p = 1.0f;
    assert(full.sample_one(logits.data(), logits.size(), p) == 0);

    // One accepted draft, a rejected draft, then a different step on the same request.
    const std::array first{4.0f, 3.8f, 1.0f};
    const std::array second{4.0f, 3.7f, 1.0f};
    const std::array third{4.0f, 3.6f, 2.0f};
    const std::array fourth{4.0f, 3.2f, 2.6f};
    p = {};
    p.repetition_penalty = 1.25f;
    p.presence_penalty = 0.5f;
    for (const float temperature : {0.0f, 0.7f}) {
        p.temperature = temperature;
        p.min_p = 1.0f;
        Sampler serial(p, {0});
        Sampler speculative(p, {0});
        assert(serial.sample_one(first.data(), 3, p) == 1);
        assert(speculative.sample_one(first.data(), 3, p) == 1);
        int replacement = -1;
        assert(serial.sample_one(second.data(), 3, p) == 0);
        assert(speculative.verify_draft_token(second.data(), 3, 0, p, replacement));
        assert(serial.sample_one(third.data(), 3, p) == 0);
        assert(!speculative.verify_draft_token(third.data(), 3, 2, p, replacement));
        assert(replacement == 0);
        assert(serial.sample_one(fourth.data(), 3, p) ==
               speculative.sample_one(fourth.data(), 3, p));

        // With a point-mass proposal disjoint from the target min-p support, the residual
        // places all mass on the target winner. The rejected proposal never enters history.
        Sampler rejection(p, {0});
        assert(rejection.sample_one(first.data(), 3, p) == 1);
        constexpr int draft = 2;
        constexpr float mass = 1.0;
        assert(!rejection.verify_draft_token_dist(second.data(), 3, draft, &draft, &mass, 1, p, replacement));
        assert(replacement == 0);
        assert(rejection.sample_one(third.data(), 3, p) == 0);
    }

    // The accepted token and the replacement advance the window. The rejected draft does not.
    p = {};
    p.penalty_last_n = 1;
    p.presence_penalty = 1.0f;
    for (const float temperature : {0.0f, 0.7f}) {
        p.temperature = temperature;
        p.min_p = 1.0f;
        Sampler serial(p, {}), speculative(p, {});
        constexpr std::array logits{2.0f, 1.5f, -1.0f};
        assert(serial.sample_one(logits.data(), 3, p) == 0);
        assert(speculative.sample_one(logits.data(), 3, p) == 0);
        int replacement = -1;
        assert(serial.sample_one(logits.data(), 3, p) == 1);
        assert(speculative.verify_draft_token(logits.data(), 3, 1, p, replacement));
        assert(serial.sample_one(logits.data(), 3, p) == 0);
        assert(!speculative.verify_draft_token(logits.data(), 3, 2, p, replacement));
        assert(replacement == 0);
        assert(serial.sample_one(logits.data(), 3, p) == 1);
        assert(speculative.sample_one(logits.data(), 3, p) == 1);
    }

    // Grammar-forced tokens use the same window as ordinary target samples.
    p.temperature = 0.0f;
    Sampler forced(p, {});
    constexpr std::array forced_tokens{0, 1};
    forced.advance_forced_draws(forced_tokens, p);
    constexpr std::array probe{1.5f, 2.0f, -1.0f};
    assert(forced.sample_one(probe.data(), probe.size(), p) == 0);
}
