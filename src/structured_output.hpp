// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct JsonVal;
class Tokenizer;

namespace xe2 {

class JsonGrammar;
class StructuredVocabulary;
class Sampler;
struct SamplingParams;

struct StructuredConstraintSpec {
    enum class Mode { None, JsonObject, JsonSchema };
    Mode mode = Mode::None;
    std::shared_ptr<const JsonGrammar> grammar;
};

StructuredConstraintSpec parse_response_format(const JsonVal& body);
std::shared_ptr<const StructuredVocabulary> build_structured_vocabulary(const Tokenizer& tokenizer);

class StructuredOutput {
public:
    StructuredOutput(const StructuredConstraintSpec& spec, const Tokenizer& tokenizer,
                     std::shared_ptr<const StructuredVocabulary> vocabulary, bool starts_in_thinking,
                     std::string_view thinking_end = "</think>", int thinking_start = -1);
    ~StructuredOutput();

    // The grammar position. Valid only for the object that saved it.
    struct Checkpoint {
        bool thinking = false;
        int thinking_start = -1;
        int current = 0;
        std::string pending;
        std::string text;
    };
    Checkpoint save_state() const;
    void restore_state(const Checkpoint& checkpoint);

    void mask(float* logits, int size, const std::set<int>& eos);
    void accept(int token);
    bool prefix_is_valid(std::string_view text);
    bool complete() const;
    bool is_thinking() const;
    // Returns true when thinking is active AND none of the top-k candidate tokens are blocked by
    // EOS or an invalid post-delimiter JSON suffix. When true, sampling directly from GPU top-k
    // is mathematically identical to masking the full vocabulary first.
    bool thinking_topk_unblocked(const float* vals, const int* ids, int k, const std::set<int>& eos);

    // Agentic Turbo jump-forward. A row is forced when mask() would leave exactly one finite logit and that
    // token is not in `eos` (|A| == 1, EOS not in A): masked greedy and masked sampling both emit it with
    // probability 1. Returns up to max_run such tokens in order, derived from the committed state only; the
    // live state is unchanged on return. Empty while a reasoning block is open or a reasoning-start token is
    // still allowed, so jump-forward starts only after the close tag.
    std::vector<int> probe_forced_run(int max_run, const std::set<int>& eos);
    // Accepts a run from probe_forced_run. Each token is derived again from the committed state; a token that
    // is not the forced one throws std::logic_error and leaves the state as it was before the call.
    void commit_forced_run(std::span<const int> tokens, const std::set<int>& eos);
    // Jump-forward skips the target logits of forced rows: off when the response reports logprobs, and while
    // reasoning is open or can still open.
    bool can_jump_forward(bool reports_logprobs) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

int sample_structured_target(Sampler& sampler, float* row, int size, const SamplingParams& params,
                             StructuredOutput* structured, const std::set<int>& eos);

} // namespace xe2
