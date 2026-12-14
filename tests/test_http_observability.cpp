// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/http_metrics.hpp"
#include "../src/http_observability.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace xe2;

int main() {
    auto metrics = std::make_shared<HttpMetricsRegistry>([] { return 99; }, std::function<Q4CaptureRefusalStats()>{}, [] { return 3; });
    {
        HttpMetricsRegistry::Request a(metrics);
        a.start();
        HttpMetricsRegistry::Request b(metrics);
        for (const char* line : {"xe_serve_num_requests_running 1\n", "xe_serve_num_requests_waiting 1\n"})
            assert(metrics->prometheus().find(line) != std::string::npos);
    }
    GenerateStats s;
    s.prompt_tokens = 20;
    s.cached_tokens = 12;
    s.prefill_tokens = 8;
    s.completion_tokens = 4;
    s.prefill_ms = 250;
    s.decode_ms = 125;
    s.spec_drafted = 4;
    s.spec_accepted = 2;
    s.prefix_result = PrefixCacheResult::Snapshot;
    metrics->record(s);
    const auto first_scrape = metrics->prometheus();
    metrics->record(GenerateStats{}); // A cancelled request that never acquired a slot.
    assert(metrics->prometheus() == first_scrape);
    GenerateStats partial_prefill;
    partial_prefill.prompt_tokens = 30;
    partial_prefill.cached_tokens = 10;
    partial_prefill.prefill_tokens = 3;
    partial_prefill.prefill_ms = 125;
    metrics->record(partial_prefill);
    GenerateStats one_token;
    one_token.prompt_tokens = 2;
    one_token.prefill_tokens = 2;
    one_token.completion_tokens = 1;
    one_token.prefill_ms = 125;
    one_token.decode_ms = 0.001; // Clock overhead with an empty decode loop.
    metrics->record(one_token);
    for (const char* line : {"xe_serve_num_requests_running 0\n", "xe_serve_num_requests_waiting 0\n",
                             "xe_serve_prompt_tokens_total 52\n", "xe_serve_cached_tokens_total 22\n",
                             "xe_serve_prefill_tokens_total 13\n", "xe_serve_generation_tokens_total 5\n",
                             "xe_serve_decode_tokens_total 3\n", "xe_serve_prefill_seconds_total 0.5\n",
                             "xe_serve_decode_seconds_total 0.125\n",
                             "xe_serve_spec_drafted_tokens_total 4\n", "xe_serve_spec_accepted_tokens_total 2\n",
                             "xe_serve_prefix_cache_hits_total{tier=\"snapshot\"} 1\n",
                             "xe_serve_prefix_cache_bytes 99\n",
                             "xe_serve_kv_pool_exhausted_total 3\n"})
        assert(metrics->prometheus().find(line) != std::string::npos);

    // Capture-refusal telemetry: present when the backend supplies it, absent when it does not.
    // A refusal is a declined Tier-2 capture, not a lookup miss, and no existing series reports it.
    auto refusal_metrics = std::make_shared<HttpMetricsRegistry>(
        [] { return 99; }, [] { return Q4CaptureRefusalStats{3, 512ULL * 1024 * 1024, 400000}; });
    refusal_metrics->record(GenerateStats{});
    for (const char* line : {"xe_serve_prefix_cache_capture_refused_total 3\n",
                             "xe_serve_prefix_cache_capture_refused_bytes 536870912\n",
                             "xe_serve_prefix_cache_capture_refused_tokens 400000\n"})
        assert(refusal_metrics->prometheus().find(line) != std::string::npos);
    // No cache to report on: the series are omitted rather than reported as zero.
    assert(first_scrape.find("xe_serve_prefix_cache_capture_refused_total") == std::string::npos);

    // Scheduler queue series appear only when the backend hands the registry a QueueWaitStats.
    assert(first_scrape.find("xe_serve_scheduler_pending") == std::string::npos);
    auto queue = std::make_shared<QueueWaitStats>();
    queue->set_gauges(4, 2);
    queue->record_admitted(QueueWaitReason::NoSlot, 0.3);
    auto queue_metrics = std::make_shared<HttpMetricsRegistry>(
        std::function<uint64_t()>{}, std::function<Q4CaptureRefusalStats()>{}, std::function<uint64_t()>{}, queue);
    // The scrape stream runs at max_digits10: bucket bounds and the sum must still read as short decimals.
    queue->record_admitted(QueueWaitReason::KvPoolAdmit, 60.4);
    for (const char* line : {"xe_serve_scheduler_queue_seconds_bucket{reason=\"no_slot\",le=\"0.005\"} 0\n",
                             "xe_serve_scheduler_queue_seconds_bucket{reason=\"no_slot\",le=\"0.5\"} 1\n",
                             "xe_serve_scheduler_queue_seconds_sum{reason=\"kv_pool_admit\"} 60.4\n",
                             "xe_serve_scheduler_pending 4\n", "xe_serve_scheduler_free_slots 2\n", "xe_serve_scheduler_starting 0\n",
                             "xe_serve_scheduler_queue_seconds_count{reason=\"no_slot\"} 1\n"})
        assert(queue_metrics->prometheus().find(line) != std::string::npos);

    const auto dir = std::filesystem::temp_directory_path() / ("xe-observability-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"Ã©":3},"merges":[]},
      "added_tokens":[{"id":4,"content":"<special>","special":true}],
      "decoder":{"type":"Replace","pattern":{"String":"▁"},"content":" "}
    })";
    Tokenizer tok;
    assert(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    std::vector<int32_t> ids;
    std::string error;
    assert(parse_token_ids(JsonParser::parse("[0,3]"), tok.vocab_size(), ids, error));
    assert((ids == std::vector<int32_t>{0, 3}));
    assert(JsonParser::parse(tokenize_result(ids, 8192)).at("count").as_int() == 2);
    assert(JsonParser::parse(detokenize_result(tok, ids)).at("prompt").str == "aé");
    for (const char* bad : {"[1.0]", "[-1]", "[5]", "[true]", "[\"0\"]"})
        assert(!parse_token_ids(JsonParser::parse(bad), tok.vocab_size(), ids, error));
    const auto token_prompt = JsonParser::parse(R"({"prompt":[0,3]})");
    assert(parse_completion_prompt(tok, token_prompt, true, ids, error));
    assert((ids == std::vector<int32_t>{0, 3}));
    assert(!parse_completion_prompt(tok, token_prompt, false, ids, error));
    assert(parse_completion_prompt(tok, JsonParser::parse(R"({"prompt":"ab"})"), false, ids, error));
    assert((ids == std::vector<int32_t>{0, 1}));
    std::string response;
    assert(make_detokenize_response(tok, JsonParser::parse(R"({"tokens":[0,3]})"), response, error));
    assert(JsonParser::parse(response).at("prompt").str == "aé");
    for (const char* req : {R"({"tokens":[0,4,3]})",
                            R"({"tokens":[0,4,3],"skip_special_tokens":false})"}) {
        assert(make_detokenize_response(tok, JsonParser::parse(req), response, error));
        assert(JsonParser::parse(response).at("prompt").str == "a<special>é");
    }
    assert(make_detokenize_response(tok, JsonParser::parse(
        R"({"tokens":[0,4,3],"skip_special_tokens":true})"), response, error));
    assert(JsonParser::parse(response).at("prompt").str == "aé");
    assert(!make_detokenize_response(tok, JsonParser::parse(
        R"({"tokens":[0],"skip_special_tokens":1})"), response, error));
    assert(!make_detokenize_response(tok, JsonParser::parse("{}"), response, error));
    JsonVal unused;
    assert(!JsonParser::try_parse_strict("[--1]", unused));

    SamplingParams p;
    assert(parse_logprobs(JsonParser::parse(R"({"logprobs":true,"top_logprobs":20})"), true, p, error));
    assert(p.logprob_top == 20);
    assert(parse_logprobs(JsonParser::parse(R"({"logprobs":2})"), false, p, error));
    assert(p.logprob_top == 2);
    assert(!parse_logprobs(JsonParser::parse(R"({"logprobs":true,"top_logprobs":21})"), true, p, error));
    assert(!parse_logprobs(JsonParser::parse(R"({"logprobs":2})"), true, p, error));

    p.temperature = 0.3f;
    p.top_k = 1;
    p.top_p = 0.05f;
    p.logprob_top = 4;
    constexpr float logits[]{0.0f, 1.0f, 2.0f, 3.0f};
    Sampler sampler(42);
    const int id = sampler.sample_one(logits, 4, p);
    assert(id == 3);
    const auto info = *sampler.logprobs(p);
    const double normalizer = std::log(1.0 + std::exp(1.0) + std::exp(2.0) + std::exp(3.0));
    assert(info.token == id && std::abs(info.logprob - logits[id] + normalizer) < 1e-6);
    assert(info.top.size() == 4 && info.top[0].first == 3);
    double sum = 0.0;
    for (const auto& [token, value] : info.top) {
        assert(std::abs(value - logits[token] + normalizer) < 1e-6);
        sum += std::exp(value);
    }
    assert(std::abs(sum - 1.0) < 1e-8);
    const HttpLogprob row{info, 6};
    auto chat = JsonParser::parse(format_logprobs(tok, {&row, 1}, true));
    const auto& alt = chat.at("content").arr[0].at("top_logprobs").arr[0];
    assert(alt.at("token").str == "é" && alt.at("bytes").arr[0].as_int() == 195 &&
           alt.at("bytes").arr[1].as_int() == 169);
    auto completion = JsonParser::parse(format_logprobs(tok, {&row, 1}, false));
    assert(completion.at("text_offset").arr[0].as_int() == 6);

    HttpLogprobReports stream_reports;
    stream_reports.record(&info, "é");
    assert(stream_reports.deliver(tok, true, true) == ",\"logprobs\":" + format_logprobs(tok, {&row, 1}, true));
    assert(stream_reports.deliver(tok, true, true).empty());
    HttpLogprobReports buffered_reports;
    buffered_reports.record(&info, "é");
    buffered_reports.record(&info, "é");
    assert(buffered_reports.deliver(tok, false, false).empty());
    const HttpLogprob rows[]{{info, 0}, {info, 1}};
    assert(buffered_reports.response_field(tok, false) == ",\"logprobs\":" + format_logprobs(tok, rows, false));

    p.temperature = 0.0f;
    assert(sampler.sample_one(logits, 4, p) == 3);
    assert(sampler.logprobs(p)->logprob == info.logprob);
    assert(sampler.logprobs(p)->top == info.top);
    const float extreme[]{1e30f, 1e30f, -1e30f, -std::numeric_limits<float>::infinity()};
    assert(sampler.sample_one(extreme, 4, p) == 0);
    const auto& ties = *sampler.logprobs(p);
    assert(ties.top.size() == 3 && ties.top[0].first == 0 && ties.top[1].first == 1);
    assert(std::abs(ties.logprob + std::log(2.0)) < 1e-8);
}
