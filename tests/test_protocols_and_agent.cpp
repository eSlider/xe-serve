// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free unit tests for Anthropic Messages API, OpenAI Responses API,
// /v1/capabilities, --api-key auth, --idle-exit duration parsing, update-check
// opt-outs, auto max-seq context sizing, and coding-agent launcher plans.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_protocols_and_agent.cpp -o /tmp/test_protocols_and_agent && /tmp/test_protocols_and_agent
#include "agent_launcher.hpp"
#include "anthropic_api.hpp"
#include "proto_common.hpp"
#include "responses_api.hpp"
#include "response_history.hpp"
#include "update_check.hpp"
#include "version.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace xe2;

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

static bool has_substr(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

static std::string find_env_val(const std::vector<std::pair<std::string, std::string>>& envs, const std::string& key) {
    for (const auto& kv : envs) {
        if (kv.first == key) return kv.second;
    }
    return "";
}

static bool has_vec_str(const std::vector<std::string>& v, const std::string& s) {
    for (const auto& x : v) {
        if (x == s) return true;
    }
    return false;
}

// ---- 1. Anthropic Messages API tests --------------------------------------------------------

static void test_anthropic_request_translation() {
    // System blocks + user text/image + assistant thinking/tool_use + tool_result + tools + thinking budget
    const std::string body = R"({
        "model": "qwen4",
        "max_tokens": 1024,
        "stream": true,
        "system": [
            {"type": "text", "text": "You are concise.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Follow instructions."}
        ],
        "thinking": {"type": "enabled", "budget_tokens": 16000},
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            },
            {
                "type": "web_search_20250305",
                "name": "web_search"
            }
        ],
        "tool_choice": {"type": "any"},
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "Inspect this"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
            ]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Need to read file.", "signature": "xe-serve-local.abc"},
                {"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {"path": "README.md"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": [
                    {"type": "text", "text": "hello world"},
                    {"type": "image", "source": {"type": "base64", "data": "BBBB"}}
                ]}
            ]}
        ]
    })";
    JsonVal in = JsonParser::parse(body);
    JsonVal out;
    std::string err;
    std::vector<std::string> warnings;
    bool ok = anthropic::translate_request(in, out, err, warnings, /*require_max_tokens=*/true);
    check(ok, "anthropic: translate full request with system blocks, tools, thinking, image placeholder");
    check(out.at("max_tokens").as_int() == 1024, "anthropic: max_tokens preserved");
    check(out.at("stream").as_bool() == true, "anthropic: stream preserved");
    check(out.at("enable_thinking").as_bool() == true && out.at("reasoning_effort").as_str() == "high",
          "anthropic: thinking budget 16000 maps to reasoning_effort=high");
    check(out.at("tools").arr.size() == 1 &&
              out.at("tools").arr[0].at("function").at("name").as_str() == "read_file",
          "anthropic: custom tool translated and server tool skipped");
    check(out.at("tool_choice").as_str() == "required", "anthropic: tool_choice any -> required");

    const auto& msgs = out.at("messages").arr;
    check(msgs.size() == 4, "anthropic: system + user + assistant + tool messages emitted");
    check(msgs[0].at("role").as_str() == "system" &&
              msgs[0].at("content").as_str() == "You are concise.\nFollow instructions.",
          "anthropic: system blocks joined with newline");
    check(msgs[1].at("role").as_str() == "user" &&
              has_substr(msgs[1].at("content").as_str(), proto::kImageOmitted),
          "anthropic: user image block gracefully replaced with text-only placeholder");
    check(msgs[2].at("role").as_str() == "assistant" &&
              msgs[2].at("reasoning").as_str() == "Need to read file." &&
              msgs[2].at("tool_calls").arr.size() == 1 &&
              msgs[2].at("tool_calls").arr[0].at("id").as_str() == "toolu_01",
          "anthropic: assistant thinking and tool_use translated");
    check(msgs[3].at("role").as_str() == "tool" &&
              msgs[3].at("tool_call_id").as_str() == "toolu_01" &&
              has_substr(msgs[3].at("content").as_str(), "hello world") &&
              has_substr(msgs[3].at("content").as_str(), proto::kImageOmitted),
          "anthropic: tool_result with image placeholder translated");
    check(warnings.size() >= 3, "anthropic: lossy substitutions recorded in warnings");

    // count_tokens: require_max_tokens = false accepts omitted max_tokens
    JsonVal ct_in = JsonParser::parse(R"({"model":"qwen4","system":"sys","messages":[{"role":"user","content":"hi"}]})");
    JsonVal ct_out;
    std::vector<std::string> ct_warn;
    check(!anthropic::translate_request(ct_in, ct_out, err, ct_warn, /*require_max_tokens=*/true),
          "anthropic: /v1/messages rejects missing max_tokens");
    check(anthropic::translate_request(ct_in, ct_out, err, ct_warn, /*require_max_tokens=*/false),
          "anthropic: /v1/messages/count_tokens accepts missing max_tokens");

    // tool_choice tool + none + thinking budget bands
    JsonVal tc_tool = JsonParser::parse(
        R"({"max_tokens":64,"thinking":{"type":"enabled","budget_tokens":32000},"tool_choice":{"type":"tool","name":"f"},"messages":[{"role":"user","content":"x"}]})");
    JsonVal tc_out;
    check(anthropic::translate_request(tc_tool, tc_out, err, ct_warn, true) &&
              tc_out.at("reasoning_effort").as_str() == "xhigh" &&
              tc_out.at("tool_choice").at("function").at("name").as_str() == "f",
          "anthropic: budget>=24576 -> xhigh and tool_choice=tool translated");

    JsonVal tc_none = JsonParser::parse(
        R"({"max_tokens":64,"thinking":{"type":"disabled"},"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"x"}]})");
    check(anthropic::translate_request(tc_none, tc_out, err, ct_warn, true) &&
              tc_out.at("enable_thinking").as_bool() == false &&
              tc_out.at("tool_choice").as_str() == "none",
          "anthropic: thinking disabled and tool_choice=none translated");

    // Context overflow wording
    check(anthropic::prompt_too_long_message(40000, 32767) == "prompt is too long: 40000 tokens > 32767 maximum",
          "anthropic: context overflow message matches expected compaction string");
}

static void test_anthropic_sse_and_cache_tokens() {
    anthropic::MessageAssembler m("msg_test123", "qwen4-35b");
    std::string sse;
    sse += m.start(1000, 750);
    sse += m.thinking("Step 1");
    sse += m.text("\n  Hello ");
    sse += m.text("world!\n");
    sse += m.tool_use(proto::ToolCallOut{"call_42", "run_cmd", "{\"cmd\":\"ls\"}"});

    proto::UsageCounts u;
    u.prompt_tokens = 1000;
    u.cached_tokens = 750;
    u.completion_tokens = 55;
    sse += m.finish("tool_use", "", u);

    check(has_substr(sse, "event: message_start\n"), "anthropic SSE: message_start emitted");
    check(has_substr(sse, "event: ping\n"), "anthropic SSE: ping emitted");
    check(has_substr(sse, "\"cache_read_input_tokens\":750"), "anthropic SSE: cache_read_input_tokens wired");
    check(has_substr(sse, "\"input_tokens\":250"), "anthropic SSE: input_tokens excludes cache_read_input_tokens");
    check(has_substr(sse, "\"type\":\"thinking_delta\""), "anthropic SSE: thinking_delta emitted");
    check(has_substr(sse, "\"type\":\"signature_delta\""), "anthropic SSE: signature_delta emitted");
    check(has_substr(sse, "\"type\":\"text_delta\""), "anthropic SSE: text_delta emitted");
    check(has_substr(sse, "\"type\":\"input_json_delta\""), "anthropic SSE: input_json_delta emitted");
    check(has_substr(sse, "\"id\":\"toolu_42\""), "anthropic SSE: call_42 normalized to toolu_42");
    check(has_substr(sse, "event: content_block_stop\n"), "anthropic SSE: content_block_stop emitted");
    check(has_substr(sse, "event: message_delta\n"), "anthropic SSE: message_delta emitted");
    check(has_substr(sse, "event: message_stop\n"), "anthropic SSE: message_stop emitted");

    const std::string err_ev = anthropic::MessageAssembler::error_event("api_error", "boom");
    check(has_substr(err_ev, "event: error\n") && has_substr(err_ev, "\"message\":\"boom\""),
          "anthropic SSE: error event formatted");

    // Non-streaming JSON + cache_read_input_tokens
    const std::string full = m.message_json("tool_use", "", u);
    JsonVal parsed = JsonParser::parse(full);
    check(parsed.at("id").as_str() == "msg_test123" && parsed.at("stop_reason").as_str() == "tool_use",
          "anthropic JSON: id and stop_reason valid");
    check(parsed.at("content").arr.size() == 3 &&
              parsed.at("content").arr[0].at("type").as_str() == "thinking" &&
              parsed.at("content").arr[1].at("type").as_str() == "text" &&
              parsed.at("content").arr[1].at("text").as_str() == "Hello world!" &&
              parsed.at("content").arr[2].at("type").as_str() == "tool_use" &&
              parsed.at("content").arr[2].at("id").as_str() == "toolu_42",
          "anthropic JSON: thinking + trimmed text + tool_use content blocks assembled");
    check(parsed.at("usage").at("input_tokens").as_int() == 250 &&
              parsed.at("usage").at("cache_read_input_tokens").as_int() == 750 &&
              parsed.at("usage").at("output_tokens").as_int() == 55,
          "anthropic JSON: usage reports exact cache_read_input_tokens and uncached input_tokens");
}

// ---- 2. OpenAI Responses API tests ----------------------------------------------------------

static void test_responses_request_and_sse() {
    const std::string body = R"({
        "model": "qwen4",
        "instructions": "Be helpful.",
        "max_output_tokens": 512,
        "stream": true,
        "reasoning": {"effort": "high"},
        "tools": [
            {"type": "function", "name": "shell", "description": "Run cmd", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
            {"type": "custom", "name": "apply_patch", "description": "Apply diff"}
        ],
        "tool_choice": "auto",
        "input": [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Fix bug"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAA"}
            ]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checking files"}]},
            {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": "{\"cmd\":\"git status\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "clean"}
        ]
    })";
    JsonVal in = JsonParser::parse(body);
    JsonVal out;
    std::string err;
    std::vector<std::string> warnings;
    std::set<std::string> custom_tools;
    bool ok = responses::translate_request(in, out, err, warnings, custom_tools);
    check(ok, "responses: translate multi-item request with instructions, reasoning, function_call, custom tool");
    check(out.at("max_tokens").as_int() == 512, "responses: max_output_tokens -> max_tokens");
    check(out.at("reasoning").at("effort").as_str() == "high", "responses: reasoning.effort preserved");
    check(custom_tools.count("apply_patch") == 1, "responses: custom tool recorded");
    check(out.at("messages").arr.size() == 4, "responses: system + user + assistant(reasoning+call) + tool");
    check(out.at("messages").arr[0].at("role").as_str() == "system" &&
              out.at("messages").arr[0].at("content").as_str() == "Be helpful.",
          "responses: instructions mapped to system message");
    check(has_substr(out.at("messages").arr[1].at("content").as_str(), proto::kImageOmitted),
          "responses: input_image replaced with text-only placeholder");
    check(out.at("messages").arr[2].at("reasoning").as_str() == "Checking files" &&
              out.at("messages").arr[2].at("tool_calls").arr[0].at("id").as_str() == "call_1",
          "responses: reasoning attached to assistant tool call turn");
    check(out.at("messages").arr[3].at("role").as_str() == "tool" &&
              out.at("messages").arr[3].at("tool_call_id").as_str() == "call_1" &&
              out.at("messages").arr[3].at("content").as_str() == "clean",
          "responses: function_call_output mapped to tool role");

    // String input shorthand and continuation through the session store.
    JsonVal str_in = JsonParser::parse(R"({"input":"hello"})");
    JsonVal str_out;
    check(responses::translate_request(str_in, str_out, err, warnings, custom_tools) &&
              str_out.at("messages").arr.size() == 1 && str_out.at("messages").arr[0].at("content").as_str() == "hello",
          "responses: string input shorthand translated");
    responses::ResponseHistory history({.bytes = 1024 * 1024, .responses = 2});
    using HistoryError = responses::ResponseHistory::Error;
    JsonVal first = JsonParser::parse(R"({"store":true,"input":"hello"})");
    responses::ResponseHistory::Request first_request;
    check(history.resolve(first, first_request) == HistoryError::None,
          "responses: store first request");
    history.remember("resp_old", std::move(first_request), {
        R"({"type":"function_call","call_id":"call_1","name":"capture","arguments":"{}"})"
    });
    JsonVal prev_in = JsonParser::parse(
        R"({"previous_response_id":"resp_old","store":true,"input":[{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_image","image_url":"data:image/jpeg;base64,abc"}]}]})");
    responses::ResponseHistory::Request next_request;
    check(history.resolve(prev_in, next_request) == HistoryError::None &&
              responses::translate_request(prev_in, str_out, err, warnings, custom_tools, true, next_request.input_segments()) &&
              str_out.at("messages").arr.size() == 3 &&
              str_out.at("messages").arr[1].at("tool_calls").arr[0].at("id").str == "call_1" &&
              str_out.at("messages").arr[2].at("content").arr[0].at("image_url").at("url").str ==
                  "data:image/jpeg;base64,abc",
          "responses: assemble stored tool call and new image result");
    const auto full = JsonParser::parse(
        R"({"input":[{"role":"user","content":"hello"},{"type":"function_call","call_id":"call_1","name":"capture","arguments":"{}"},{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_image","image_url":"data:image/jpeg;base64,abc"}]}]})");
    JsonVal full_out;
    check(responses::translate_request(full, full_out, err, warnings, custom_tools, true) &&
              json_stringify(full_out) == json_stringify(str_out),
          "responses: segmented multimodal translation matches full replay");
    history.remember("resp_new", std::move(next_request), {
        R"({"type":"message","role":"assistant","content":[{"type":"output_text","text":"a bird"}]})"
    });
    JsonVal other_in = JsonParser::parse(R"({"store":true,"input":"separate conversation"})");
    responses::ResponseHistory::Request other_request;
    check(history.resolve(other_in, other_request) == HistoryError::None,
          "responses: separate history");
    history.remember("resp_other", std::move(other_request), {});
    JsonVal check_eviction = JsonParser::parse(R"({"previous_response_id":"resp_old","input":"hi"})");
    responses::ResponseHistory::Request evicted;
    check(history.resolve(check_eviction, evicted) == HistoryError::UnknownResponse,
          "responses: expired identifier is rejected");
    JsonVal branch = JsonParser::parse(R"({"previous_response_id":"resp_new","input":"still there?"})");
    responses::ResponseHistory::Request branch_request;
    check(history.resolve(branch, branch_request) == HistoryError::None &&
              branch_request.input_segments().size() == 3 && branch_request.input_segments().front().size() == 2,
          "responses: live descendants retain evicted ancestors");

    responses::ResponseHistory replay({.bytes = 32 * 1024, .responses = 16});
    JsonVal archived = JsonParser::parse(R"({"store":true,"input":"inspect the frame"})");
    archived.obj["input"].str.append(6000, 'x');
    responses::ResponseHistory::Request archived_request;
    check(replay.resolve(archived, archived_request) == HistoryError::None,
          "responses: expand original history before storing actual assembled output");
    responses::ResponseAssembler output("resp_actual", "qwen4-35b", 1700000000, {"custom"});
    output.reasoning("Checking the frame");
    output.text("I will inspect it.");
    output.tool_call(proto::ToolCallOut{"call_regular", "capture", "{}"});
    output.tool_call(proto::ToolCallOut{"call_custom", "custom", R"({"input":"label"})"});
    output.finish(proto::UsageCounts{}, true);
    check(replay.remember(output.id(), std::move(archived_request), output.output_items()),
          "responses: retain actual incomplete output with reasoning, text and two tools");
    JsonVal result_in = JsonParser::parse(
        R"({"previous_response_id":"resp_actual","store":true,"input":[{"type":"function_call_output","call_id":"call_regular","output":"frame"},{"type":"custom_tool_call_output","call_id":"call_custom","output":"labelled"}]})");
    responses::ResponseHistory::Request result_request;
    const bool round_trip = replay.resolve(result_in, result_request) == HistoryError::None &&
        responses::translate_request(result_in, str_out, err, warnings, custom_tools, false, result_request.input_segments());
    check(round_trip && str_out.at("messages").arr.size() == 4 &&
              str_out.at("messages").arr[1].at("reasoning").str == "Checking the frame" &&
              str_out.at("messages").arr[1].at("content").str == "I will inspect it." &&
              str_out.at("messages").arr[1].at("tool_calls").arr.size() == 2 &&
              str_out.at("messages").arr[3].at("tool_call_id").str == "call_custom",
          "responses: replay reproduces the assistant turn and both tool calls");
    check(replay.remember("resp_result", std::move(result_request), {}),
          "responses: shared segments are charged only once");
    std::string previous = "resp_result";
    for (int i = 0; i < 3; ++i) {
        auto follow_up = JsonParser::parse(R"({"store":true,"input":"continue"})");
        follow_up.obj["previous_response_id"] = proto::jv_str(previous);
        responses::ResponseHistory::Request follow_up_request;
        const auto next = "resp_shared_" + std::to_string(i);
        check(replay.resolve(follow_up, follow_up_request) == HistoryError::None &&
                  replay.remember(next, std::move(follow_up_request), {}),
              "responses: keep a short continuation that shares a large ancestor");
        previous = next;
    }
    JsonVal one_off = JsonParser::parse(R"({"previous_response_id":"resp_actual","store":false,"input":"read only"})");
    one_off.obj["input"].str.append(40000, 'x');
    responses::ResponseHistory::Request one_off_request;
    check(replay.resolve(one_off, one_off_request) == HistoryError::None &&
              !replay.remember("resp_read_only", std::move(one_off_request), {}),
          "responses: read-only continuation can exceed the storage budget");

    responses::ResponseHistory small({.bytes = 2048, .responses = 4});
    JsonVal nested = JsonParser::parse(R"({"store":true,"input":[{"role":"user","content":"start","metadata":[]}]})");
    auto& metadata = nested.obj.at("input").arr[0].obj.at("metadata").arr;
    metadata.resize(200);
    responses::ResponseHistory::Request small_request;
    check(small.resolve(nested, small_request) == HistoryError::None &&
              !small.remember("resp_large", std::move(small_request), {}),
          "responses: retention accounts for nested JSON nodes");

    using namespace std::chrono_literals;
    const auto start = responses::ResponseHistory::Clock::time_point{};
    responses::ResponseHistory expiring({.ttl = 2s});
    auto parent = JsonParser::parse(R"({"store":true,"input":"parent"})");
    responses::ResponseHistory::Request parent_request;
    check(expiring.resolve(parent, parent_request, start) == HistoryError::None &&
              expiring.remember("resp_parent", std::move(parent_request), {}, start),
          "responses: seed an expiring response");
    auto child = JsonParser::parse(R"({"store":true,"input":"child","previous_response_id":"resp_parent"})");
    responses::ResponseHistory::Request child_request;
    check(expiring.resolve(child, child_request, start + 1s) == HistoryError::None,
          "responses: lookup before the age limit");
    auto pinned = child_request.input_segments().front();
    const auto before_expiry = expiring.stats(start + 1s);
    const auto expired = expiring.stats(start + 2s);
    check(before_expiry.entries == 1 && expired.entries == 0 && expired.expirations == 1 && expired.bytes == 0 &&
              pinned.front().at("content").str == "parent",
          "responses: TTL releases the ID while an in-flight continuation retains the input");
    check(expiring.remember("resp_child", std::move(child_request), {}, start + 2s),
          "responses: a continuation admitted before expiration can finish");
    auto next = JsonParser::parse(R"({"input":"next","previous_response_id":"resp_child"})");
    responses::ResponseHistory::Request next_child;
    check(expiring.resolve(next, next_child, start + 3s) == HistoryError::None &&
              next_child.input_segments().size() == 3 &&
              next_child.input_segments().front().front().at("content").str == "parent",
          "responses: newer IDs retain shared ancestors after old IDs expire");

    responses::ResponseHistory disabled({.bytes = 0});
    auto off = JsonParser::parse(R"({"store":true,"input":"a"})");
    responses::ResponseHistory::Request off_request;
    check(disabled.resolve(off, off_request) == HistoryError::None && !off_request.store &&
              off_request.input_segments().empty() && off.has("input") && disabled.stats().refused == 1,
          "responses: disabled history leaves stateless input intact");
    responses::ResponseHistory timeless({.expanded_bytes = 1024, .ttl = 0s});
    auto seed = JsonParser::parse(R"({"store":true,"input":"small"})");
    responses::ResponseHistory::Request seed_request;
    check(timeless.resolve(seed, seed_request, start) == HistoryError::None &&
              timeless.remember("resp_seed", std::move(seed_request), {}, start) &&
              timeless.stats(start + 24h).entries == 1,
          "responses: zero TTL leaves capacity-based retention active");
    auto oversize = JsonParser::parse(R"({"input":"large","previous_response_id":"resp_seed"})");
    oversize.obj["input"].str.append(1024, 'x');
    responses::ResponseHistory::Request oversize_request;
    check(timeless.resolve(oversize, oversize_request, start + 24h) == HistoryError::TooLarge &&
              timeless.stats(start + 24h).too_large == 1,
          "responses: expanded input has a separate per-request limit");
    auto output_seed = JsonParser::parse(R"({"store":true,"input":"small"})");
    responses::ResponseHistory::Request output_request;
    check(timeless.resolve(output_seed, output_request, start) == HistoryError::None &&
              !timeless.remember("resp_oversize", std::move(output_request),
                                {R"({"type":"message","content":")" + std::string(1024, 'x') + R"("})"}, start),
          "responses: refuse to store output that already exceeds the expanded limit");

    responses::HistoryAdmission admission(100);
    bool rejected = false;
    {
        responses::HistoryAdmission::Lease active(admission, 75);
        std::thread worker([&] {
            responses::HistoryAdmission::Lease competing(admission, 26);
            rejected = !competing;
        });
        worker.join();
        check(active && rejected && admission.used_bytes() == 75 && admission.rejected() == 1,
              "responses: concurrent preparation is charged before admission");
    }
    check(admission.used_bytes() == 0 &&
              static_cast<bool>(responses::HistoryAdmission::Lease(admission, 100)),
          "responses: release workspace budget on scope exit");

    responses::ResponseHistory concurrent({.bytes = 64 * 1024, .responses = 16, .ttl = 2s});
    auto root = JsonParser::parse(R"({"store":true,"input":"shared frame history"})");
    responses::ResponseHistory::Request root_request;
    check(concurrent.resolve(root, root_request, start) == HistoryError::None &&
              concurrent.remember("resp_root", std::move(root_request), {}, start),
          "responses: seed shared history for concurrent readers");
    std::atomic<bool> shared_ok{true};
    std::vector<std::jthread> writers;
    for (int worker = 0; worker < 4; ++worker) {
        writers.emplace_back([&, worker] {
            for (int turn = 0; turn < 24; ++turn) {
                auto input = JsonParser::parse(R"({"store":true,"input":"branch","previous_response_id":"resp_root"})");
                responses::ResponseHistory::Request fork;
                const auto id = "resp_branch_" + std::to_string(worker) + "_" + std::to_string(turn);
                if (concurrent.resolve(input, fork, start + 1s) != HistoryError::None ||
                    !concurrent.remember(id, std::move(fork), {}, start + 1s)) shared_ok = false;
                const auto snapshot = concurrent.stats(start + 1s);
                if (snapshot.entries > 16 || snapshot.bytes > 64 * 1024) shared_ok = false;
            }
        });
    }
    for (auto& writer : writers) writer.join();
    const auto retired = concurrent.stats(start + 3s);
    check(shared_ok && retired.entries == 0 && retired.bytes == 0 &&
              retired.evictions > 0 && retired.expirations == 16,
          "responses: concurrent branches share ancestry through eviction and TTL cleanup");

    // SSE + non-streaming ResponseAssembler + cached_tokens
    responses::ResponseAssembler ra("resp_test1", "qwen4-35b", 1700000000, custom_tools);
    std::string sse;
    sse += ra.begin();
    sse += ra.reasoning("Thinking...");
    sse += ra.text("Running shell.");
    sse += ra.tool_call(proto::ToolCallOut{"call_9", "shell", "{\"cmd\":\"ls\"}"});
    proto::UsageCounts u;
    u.prompt_tokens = 2000;
    u.cached_tokens = 1500;
    u.completion_tokens = 80;
    u.reasoning_tokens = 30;
    sse += ra.finish(u, /*truncated=*/false);

    check(has_substr(sse, "event: response.created\n"), "responses SSE: response.created");
    check(has_substr(sse, "event: response.in_progress\n"), "responses SSE: response.in_progress");
    check(has_substr(sse, "event: response.output_item.added\n"), "responses SSE: output_item.added");
    check(has_substr(sse, "event: response.reasoning_summary_text.delta\n"), "responses SSE: reasoning_summary_text.delta");
    check(has_substr(sse, "event: response.content_part.added\n"), "responses SSE: content_part.added");
    check(has_substr(sse, "event: response.output_text.delta\n"), "responses SSE: output_text.delta");
    check(has_substr(sse, "event: response.function_call_arguments.delta\n"), "responses SSE: function_call_arguments.delta");
    check(has_substr(sse, "event: response.function_call_arguments.done\n"), "responses SSE: function_call_arguments.done");
    check(has_substr(sse, "event: response.output_item.done\n"), "responses SSE: output_item.done");
    check(has_substr(sse, "event: response.completed\n"), "responses SSE: response.completed");
    check(has_substr(sse, "\"cached_tokens\":1500"), "responses SSE: input_tokens_details.cached_tokens wired");

    JsonVal rj = JsonParser::parse(ra.response_json("completed", &u, false));
    check(rj.at("status").as_str() == "completed" && rj.at("output").arr.size() == 3,
          "responses JSON: status=completed with reasoning + message + function_call output items");
    check(rj.at("usage").at("input_tokens").as_int() == 2000 &&
              rj.at("usage").at("input_tokens_details").at("cached_tokens").as_int() == 1500 &&
              rj.at("usage").at("output_tokens").as_int() == 80 &&
              rj.at("usage").at("output_tokens_details").at("reasoning_tokens").as_int() == 30 &&
              rj.at("usage").at("total_tokens").as_int() == 2080,
          "responses JSON: exact usage + input_tokens_details.cached_tokens + reasoning_tokens");
}

// ---- 3. Capabilities, Auth, Duration & Update-check opt-outs --------------------------------

static void test_capabilities_auth_duration_and_optouts() {
    const std::string cap_json =
        R"({"object":"capabilities","protocols":["chat","completions","messages","responses"],"model":"Qwen4-35B-A3B-XeBit4","max_seq":458752,"max_concurrent":2,"tools":true,"reasoning":true,"prefix_cache":true,"version":")"
        XE_SERVE_VERSION R"("})";
    agent::ServerCapabilities cap;
    std::string err;
    check(agent::parse_capabilities(cap_json, cap, err), "capabilities: parses valid /v1/capabilities JSON");
    check(cap.has_protocol("chat") && cap.has_protocol("completions") &&
              cap.has_protocol("messages") && cap.has_protocol("responses"),
          "capabilities: all 4 protocols present");
    check(cap.model == "Qwen4-35B-A3B-XeBit4" && cap.max_seq == 458752 &&
              cap.max_concurrent == 2 && cap.tools && cap.reasoning && cap.prefix_cache &&
              cap.version == XE_SERVE_VERSION,
          "capabilities: model, max_seq, max_concurrent, tools, reasoning, prefix_cache, version parsed");

    check(agent::check_protocol_compatibility(cap, "claude", err), "capabilities: claude passes when messages supported");
    check(agent::check_protocol_compatibility(cap, "codex", err), "capabilities: codex passes when responses supported");

    // Fail-closed test when server lacks required protocol
    agent::ServerCapabilities old_cap;
    check(agent::parse_capabilities(R"({"protocols":["chat","completions"],"model":"m","max_seq":32768})", old_cap, err),
          "capabilities: parses legacy chat-only capabilities");
    check(!agent::check_protocol_compatibility(old_cap, "claude", err),
          "capabilities: fails closed for claude when messages protocol missing");
    check(!agent::check_protocol_compatibility(old_cap, "codex", err),
          "capabilities: fails closed for codex when responses protocol missing");
    check(agent::check_protocol_compatibility(old_cap, "aider", err),
          "capabilities: allows aider when chat protocol present");

    // --api-key auth checks
    std::unordered_map<std::string, std::string> h_empty;
    check(proto::is_authorized_headers(h_empty, ""), "auth: disabled when api_key is empty");
    check(!proto::is_authorized_headers(h_empty, "secret-123"), "auth: rejects missing header when api_key set");
    std::unordered_map<std::string, std::string> h_bearer = {{"authorization", "Bearer secret-123"}};
    check(proto::is_authorized_headers(h_bearer, "secret-123"), "auth: accepts matching Authorization: Bearer");
    check(!proto::is_authorized_headers(h_bearer, "secret-124"), "auth: rejects mismatched Bearer key");
    std::unordered_map<std::string, std::string> h_bearer_ci = {{"authorization", "bearer   secret-123  "}};
    check(proto::is_authorized_headers(h_bearer_ci, "secret-123"), "auth: accepts case-insensitive Bearer with whitespace");
    std::unordered_map<std::string, std::string> h_xapi = {{"x-api-key", "secret-123"}};
    check(proto::is_authorized_headers(h_xapi, "secret-123"), "auth: accepts matching x-api-key header");
    std::unordered_map<std::string, std::string> h_xapi_bad = {{"x-api-key", "wrong"}};
    check(!proto::is_authorized_headers(h_xapi_bad, "secret-123"), "auth: rejects wrong x-api-key header");

    // --idle-exit duration parsing
    double sec = -1.0;
    check(proto::parse_duration_seconds("15m", sec, err) && sec == 900.0, "duration: 15m -> 900s");
    check(proto::parse_duration_seconds("900", sec, err) && sec == 900.0, "duration: 900 -> 900s");
    check(proto::parse_duration_seconds("1h30m", sec, err) && sec == 5400.0, "duration: 1h30m -> 5400s");
    check(proto::parse_duration_seconds("0", sec, err) && sec == 0.0, "duration: 0 -> disabled");
    check(proto::parse_duration_seconds("off", sec, err) && sec == 0.0, "duration: off -> disabled");
    check(!proto::parse_duration_seconds("-10", sec, err), "duration: negative rejected");
    check(!proto::parse_duration_seconds("abc", sec, err), "duration: garbage rejected");

    // Update-check opt-outs: DO_NOT_TRACK=1, CI, XE_SERVE_NO_UPDATE_CHECK=1, XE_NO_UPDATE_CHECK=1
    const char* opt_vars[] = {"XE_NO_UPDATE_CHECK", "XE_SERVE_NO_UPDATE_CHECK", "DO_NOT_TRACK", "CI"};
    std::unordered_map<std::string, std::pair<bool, std::string>> saved;
    for (const char* v : opt_vars) {
        const char* cur = std::getenv(v);
        saved[v] = {cur != nullptr, cur ? std::string(cur) : ""};
        ::unsetenv(v);
    }
    check(!update_check_opted_out(), "update_check: enabled when no opt-out env vars set");
    for (const char* v : opt_vars) {
        ::setenv(v, "1", 1);
        check(update_check_opted_out(), std::string("update_check: opted out when ") + v + "=1");
        ::setenv(v, "0", 1);
        check(!update_check_opted_out(), std::string("update_check: not opted out when ") + v + "=0");
        ::unsetenv(v);
    }
    ::setenv("CI", "true", 1);
    check(update_check_opted_out(), "update_check: opted out when CI=true");
    for (const char* v : opt_vars) {
        if (saved[v].first) ::setenv(v, saved[v].second.c_str(), 1);
        else ::unsetenv(v);
    }
}

// ---- 4. Auto max-seq context sizing (NO 128K cap!) ------------------------------------------

static void test_auto_max_seq_sizing() {
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

    // Qwen4-35B-A3B config: 40 layers (10 full QSA + 30 GDN), 2 KV heads, head_dim=256, MTP=1, max_pos=1M
    agent::ModelKvSpec q4;
    q4.model_type = "qwen4_moe";
    q4.num_hidden_layers = 40;
    q4.num_full_attn_layers = 10;
    q4.num_kv_heads = 2;
    q4.head_dim = 256;
    q4.has_mtp = true;
    q4.max_position_embeddings = 1048576;

    // 1x B70 (32 GiB) + XeBit4 (~20 GiB weights) -> >= 384K (393,216) .. 448K (458,752)
    {
        agent::ContextSizingInput in{32ULL * kGiB, /*tp=*/1, /*slots=*/1, 20ULL * kGiB, q4};
        auto r = agent::compute_auto_max_seq(in);
        check(r.max_seq >= 393216 && r.max_seq <= 458752,
              "auto max-seq: 1x B70 32GB + XeBit4 -> " + std::to_string(r.max_seq) + " (expected 384K..448K, no 128K cap)");
    }
    // 2x B70 TP=2 (32 GiB each) + XeBit4 (~20 GiB total) -> 1M (1,048,576)
    {
        agent::ContextSizingInput in{32ULL * kGiB, /*tp=*/2, /*slots=*/1, 20ULL * kGiB, q4};
        auto r = agent::compute_auto_max_seq(in);
        check(r.max_seq == 1048576 && r.clamped_by_model_max,
              "auto max-seq: 2x B70 TP=2 + XeBit4 -> " + std::to_string(r.max_seq) + " (expected 1M = 1048576)");
    }
    // 1x B60 (24 GiB) + XeBit3 (~16 GiB weights) -> 256K (262,144)
    {
        agent::ContextSizingInput in{24ULL * kGiB, /*tp=*/1, /*slots=*/1, 16ULL * kGiB, q4};
        auto r = agent::compute_auto_max_seq(in);
        check(r.max_seq == 262144,
              "auto max-seq: 1x B60 24GB + XeBit3 -> " + std::to_string(r.max_seq) + " (expected 256K = 262144)");
    }
    // 2x B50 TP=2 (16 GiB each) + XeBit4 (20 GiB) -> >= 256K, XeBit3 (16 GiB) -> 384K..448K
    {
        agent::ContextSizingInput in4{16ULL * kGiB, /*tp=*/2, /*slots=*/1, 20ULL * kGiB, q4};
        auto r4 = agent::compute_auto_max_seq(in4);
        agent::ContextSizingInput in3{16ULL * kGiB, /*tp=*/2, /*slots=*/1, 16ULL * kGiB, q4};
        auto r3 = agent::compute_auto_max_seq(in3);
        check(r4.max_seq >= 262144 && r3.max_seq >= 393216 && r3.max_seq <= 458752,
              "auto max-seq: 2x B50 TP=2 -> XeBit4=" + std::to_string(r4.max_seq) +
                  ", XeBit3=" + std::to_string(r3.max_seq) + " (expected 256K..448K)");
    }
    // config.json parsing with nested text_config + layer_types + rope_scaling
    {
        JsonVal cfg = JsonParser::parse(R"({
            "model_type": "qwen4_moe",
            "text_config": {
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "mtp_num_hidden_layers": 1,
                "max_position_embeddings": 262144,
                "rope_scaling": {"original_max_position_embeddings": 262144, "factor": 4.0},
                "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention",
                                "linear_attention","linear_attention","linear_attention","full_attention"]
            }
        })");
        auto kv = agent::parse_model_kv_spec(cfg);
        check(kv.model_type == "qwen4_moe" && kv.num_full_attn_layers == 2 &&
                  kv.num_kv_heads == 2 && kv.head_dim == 256 && kv.has_mtp &&
                  kv.max_position_embeddings == 1048576,
              "auto max-seq: parse_model_kv_spec reads text_config, layer_types, mtp, and rope_scaling");
    }
}

// ---- 5. Harness env / argv / print / sync generation ----------------------------------------

static void test_harness_plans() {
    std::string err;

    // Claude Code: unsets ANTHROPIC_API_KEY, sets ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN + NO_PROXY
    {
        agent::LaunchConfig cfg;
        cfg.harness = "claude";
        cfg.host = "127.0.0.1";
        cfg.port = 8000;
        cfg.model_id = "Qwen4-35B-A3B-XeBit4";
        cfg.max_seq = 458752;
        cfg.api_key = "k-local";
        cfg.existing_no_proxy = "corp.internal";
        agent::LaunchPlan p;
        check(agent::build_launch_plan(cfg, p, err), "harness claude: builds launch plan");
        check(p.required_protocol == "messages", "harness claude: requires messages protocol");
        check(has_vec_str(p.unset_env, "ANTHROPIC_API_KEY"), "harness claude: unsets ANTHROPIC_API_KEY");
        check(find_env_val(p.set_env, "ANTHROPIC_BASE_URL") == "http://127.0.0.1:8000",
              "harness claude: sets ANTHROPIC_BASE_URL");
        check(find_env_val(p.set_env, "ANTHROPIC_AUTH_TOKEN") == "k-local",
              "harness claude: sets ANTHROPIC_AUTH_TOKEN");
        check(find_env_val(p.set_env, "NO_PROXY") == "corp.internal,127.0.0.1,localhost",
              "harness claude: merges NO_PROXY with 127.0.0.1,localhost");
        const std::string exp = agent::format_env_exports(p);
        check(has_substr(exp, "unset ANTHROPIC_API_KEY\n") && has_substr(exp, "export ANTHROPIC_BASE_URL="),
              "harness claude: env export script emits unset + export");
    }

    // Codex: exact -c flags including wire_api="responses", model_context_window, model_auto_compact_token_limit, web_search="disabled"
    {
        agent::LaunchConfig cfg;
        cfg.harness = "codex";
        cfg.port = 8080;
        cfg.model_id = "Qwen4-35B-A3B-XeBit4";
        cfg.max_seq = 458752;
        agent::LaunchPlan p;
        check(agent::build_launch_plan(cfg, p, err), "harness codex: builds launch plan");
        check(p.required_protocol == "responses", "harness codex: requires responses protocol");
        check(p.argv[0] == "codex", "harness codex: binary is codex");
        check(has_vec_str(p.argv, "model_providers.xe-serve.wire_api=\"responses\""),
              "harness codex: sets -c wire_api=\"responses\"");
        check(has_vec_str(p.argv, "model_providers.xe-serve.base_url=\"http://127.0.0.1:8080/v1\""),
              "harness codex: sets -c base_url");
        check(has_vec_str(p.argv, "model_context_window=458752"),
              "harness codex: sets -c model_context_window=<max_seq>");
        check(has_vec_str(p.argv, "model_auto_compact_token_limit=389939"),
              "harness codex: sets -c model_auto_compact_token_limit");
        check(has_vec_str(p.argv, "web_search=\"disabled\""),
              "harness codex: sets -c web_search=\"disabled\"");
        check(find_env_val(p.set_env, "NO_PROXY") == "127.0.0.1,localhost",
              "harness codex: sets NO_PROXY=127.0.0.1,localhost");
    }

    // Cline: print-only settings
    {
        agent::LaunchConfig cfg;
        cfg.harness = "cline";
        cfg.port = 8000;
        cfg.model_id = "Qwen4-35B-A3B-XeBit4";
        cfg.max_seq = 393216;
        cfg.prefix_cache = true;
        agent::LaunchPlan p;
        check(agent::build_launch_plan(cfg, p, err), "harness cline: builds launch plan");
        check(p.print_only && p.argv.empty(), "harness cline: print_only with no binary exec");
        check(has_substr(p.instructions, "OpenAI Compatible") &&
                  has_substr(p.instructions, "http://127.0.0.1:8000/v1") &&
                  has_substr(p.instructions, "Qwen4-35B-A3B-XeBit4") &&
                  has_substr(p.instructions, "393216") &&
                  has_substr(p.instructions, "Supports Prompt Cache: true"),
              "harness cline: prints complete OpenAI-compatible settings");
    }

    // Remaining harnesses: opencode, aider, pi, omp, droid, env openai
    for (const char* name : {"opencode", "aider", "pi", "omp", "droid"}) {
        agent::LaunchConfig cfg;
        cfg.harness = name;
        cfg.model_id = "m";
        cfg.max_seq = 262144;
        agent::LaunchPlan p;
        check(agent::build_launch_plan(cfg, p, err) && !p.argv.empty() && p.argv[0] == name,
              std::string("harness ") + name + ": builds valid env/argv plan");
    }
    {
        agent::LaunchConfig cfg;
        cfg.harness = "openai";
        cfg.model_id = "m";
        agent::LaunchPlan p;
        check(!agent::build_launch_plan(cfg, p, err, /*for_env_cmd=*/false),
              "harness openai: rejected for `agent`");
        check(agent::build_launch_plan(cfg, p, err, /*for_env_cmd=*/true) &&
                  find_env_val(p.set_env, "OPENAI_BASE_URL") == "http://127.0.0.1:8000/v1",
              "harness openai: allowed for `env openai`");
    }

    // --sync rejected on non-sync harnesses, succeeds on pi/omp into isolated temp dir
    {
        agent::LaunchConfig cfg;
        cfg.harness = "claude";
        cfg.sync_config = true;
        agent::LaunchPlan p;
        check(!agent::build_launch_plan(cfg, p, err), "harness claude: rejects --sync (no config writes)");

        std::string tmp_home = "/tmp/xe-serve-test-sync-" + std::to_string(::getpid());
        std::filesystem::remove_all(tmp_home);
        std::string written;
        check(agent::sync_agent_models_json("pi", "http://127.0.0.1:8000/v1", "k", "qwen4", 393216, written, err, tmp_home),
              "harness pi --sync: writes models.json cleanly");
        std::ifstream ifs(written);
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonVal j = JsonParser::parse(raw);
        check(j.at("providers").at("xe-serve").at("models").arr[0].at("contextWindow").as_int() == 393216,
              "harness pi --sync: preserves exact max_seq contextWindow");
        std::filesystem::remove_all(tmp_home);
    }
}


void test_vision_protocols_and_vram_sizing() {
    // 1. compute_auto_max_seq: vision_vram_bytes = 1 GiB reduces available KV cache by exact 1 GiB vs 0
    {
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        agent::ContextSizingInput in0;
        in0.per_gpu_vram_bytes = 24ULL * kGiB;
        in0.tp_size = 1;
        in0.max_concurrent = 1;
        in0.total_weights_bytes = 18ULL * kGiB;
        in0.vision_vram_bytes = 0;
        in0.kv.model_type = "qwen4_moe";
        in0.kv.num_full_attn_layers = 10;
        in0.kv.num_kv_heads = 2;
        in0.kv.head_dim = 256;

        agent::ContextSizingInput in1 = in0;
        in1.vision_vram_bytes = 1ULL * kGiB;

        auto r0 = agent::compute_auto_max_seq(in0);
        auto r1 = agent::compute_auto_max_seq(in1);
        check(r1.overhead_bytes == r0.overhead_bytes + 1ULL * kGiB,
              "vision sizing: overhead_bytes increases by exact 1 GiB when vision enabled");
        check(r0.available_kv_bytes == r1.available_kv_bytes + 1ULL * kGiB,
              "vision sizing: available_kv_bytes decreases by exact 1 GiB when vision enabled");
        check(r1.max_seq < r0.max_seq,
              "vision sizing: max_seq tightens safely when vision enabled on 24 GiB card");
    }

    // 2. Anthropic /v1/messages: vision_enabled=false keeps [image omitted], vision_enabled=true passes image_url
    {
        JsonVal in = JsonParser::parse(R"({
            "model": "qwen4",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                    {"type": "text", "text": "What is in this image?"}
                ]
            }]
        })");
        JsonVal out_off, out_on;
        std::string err;
        std::vector<std::string> w_off, w_on;
        check(anthropic::translate_request(in, out_off, err, w_off, true, /*vision_enabled=*/false),
              "anthropic vision off: translates cleanly");
        check(out_off.at("messages").arr[0].at("content").type == JsonVal::String &&
              has_substr(out_off.at("messages").arr[0].at("content").str, proto::kImageOmitted),
              "anthropic vision off: preserves [image omitted] placeholder");
        check(anthropic::translate_request(in, out_on, err, w_on, true, /*vision_enabled=*/true),
              "anthropic vision on: translates cleanly");
        const auto& c = out_on.at("messages").arr[0].at("content");
        check(c.type == JsonVal::Array && c.arr.size() == 2 &&
              c.arr[0].at("type").str == "image_url" &&
              c.arr[0].at("image_url").at("url").str == "data:image/png;base64,iVBORw0KGgo=" &&
              c.arr[1].at("type").str == "text" &&
              c.arr[1].at("text").str == "What is in this image?" &&
              w_on.empty(),
              "anthropic vision on: passes base64 image as OpenAI image_url data URI in order");
    }

    // 3. Responses /v1/responses: vision_enabled=true passes input_image through as image_url
    {
        JsonVal in = JsonParser::parse(R"({
            "model": "qwen4",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQ"},
                    {"type": "input_text", "text": "Describe"}
                ]
            }]
        })");
        JsonVal out;
        std::string err;
        std::vector<std::string> warnings;
        std::set<std::string> custom_tools;
        check(responses::translate_request(in, out, err, warnings, custom_tools, /*vision_enabled=*/true),
              "responses vision on: translates cleanly");
        const auto& c = out.at("messages").arr[0].at("content");
        check(c.type == JsonVal::Array && c.arr.size() == 2 &&
              c.arr[0].at("type").str == "image_url" &&
              c.arr[0].at("image_url").at("url").str == "data:image/jpeg;base64,/9j/4AAQ",
              "responses vision on: passes input_image as OpenAI image_url");
    }

    // 3b. Issue #46: images inside tool results reach the chat body as image_url parts on vision
    // servers, keep the text-only placeholder otherwise, and keep the text-only result unchanged.
    {
        JsonVal in = JsonParser::parse(R"({
            "model": "qwen4",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "Take a screenshot"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": "shot", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": [
                        {"type": "text", "text": "Captured:"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                        {"type": "text", "text": "done"}
                    ]},
                    {"type": "text", "text": "What do you see?"}
                ]}
            ]
        })");
        JsonVal out_on, out_off;
        std::string err;
        std::vector<std::string> w_on, w_off;
        check(anthropic::translate_request(in, out_on, err, w_on, true, /*vision_enabled=*/true),
              "anthropic vision on: tool_result with image translates cleanly");
        const auto& tool = out_on.at("messages").arr[2];
        const auto& tc = tool.at("content");
        check(tool.at("role").str == "tool" && tool.at("tool_call_id").str == "toolu_01" &&
              tc.type == JsonVal::Array && tc.arr.size() == 3 &&
              tc.arr[0].at("type").str == "text" && tc.arr[0].at("text").str == "Captured:\n" &&
              tc.arr[1].at("type").str == "image_url" &&
              tc.arr[1].at("image_url").at("url").str == "data:image/png;base64,iVBORw0KGgo=" &&
              tc.arr[2].at("type").str == "text" && tc.arr[2].at("text").str == "\ndone" && w_on.empty(),
              "anthropic vision on: tool_result image becomes an image_url part between its texts");
        check(out_on.at("messages").arr[3].at("role").str == "user" &&
              out_on.at("messages").arr[3].at("content").str == "What do you see?",
              "anthropic vision on: user text after tool_result stays a separate user turn");
        check(anthropic::translate_request(in, out_off, err, w_off, true, /*vision_enabled=*/false) &&
                  out_off.at("messages").arr[2].at("content").type == JsonVal::String &&
                  out_off.at("messages").arr[2].at("content").str ==
                      std::string("Captured:\n") + proto::kImageOmitted + "\ndone",
              "anthropic vision off: tool_result image keeps the text placeholder");

        JsonVal bad = JsonParser::parse(R"({"model":"qwen4","max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"t","content":[{"type":"image","source":{"type":"url","url":"https://x/y.png"}}]}]}]})");
        check(!anthropic::translate_request(bad, out_on, err, w_on, true, /*vision_enabled=*/true) &&
                  has_substr(err, "messages.0.content: image.source.url only supports inline data:image"),
              "anthropic vision on: remote tool_result image URL fails closed");

        JsonVal text_only = JsonParser::parse(R"({"model":"qwen4","max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"t","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}]})");
        check(anthropic::translate_request(text_only, out_on, err, w_on, true, /*vision_enabled=*/true) &&
                  out_on.at("messages").arr[0].at("content").type == JsonVal::String &&
                  out_on.at("messages").arr[0].at("content").str == "a\nb",
              "anthropic vision on: text-only tool_result stays a plain string");
    }
    {
        JsonVal in = JsonParser::parse(R"({
            "model": "qwen4",
            "input": [
                {"type": "message", "role": "user", "content": "Take a screenshot"},
                {"type": "function_call", "call_id": "call_1", "name": "shot", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": [
                    {"type": "input_text", "text": "Captured:"},
                    {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
                ]},
                {"type": "function_call_output", "call_id": "call_2", "output": "plain"}
            ]
        })");
        JsonVal out_on, out_off;
        std::string err;
        std::vector<std::string> warnings;
        std::set<std::string> custom_tools;
        check(responses::translate_request(in, out_on, err, warnings, custom_tools, /*vision_enabled=*/true),
              "responses vision on: function_call_output with image translates cleanly");
        const auto& tool = out_on.at("messages").arr[2];
        const auto& tc = tool.at("content");
        check(tool.at("role").str == "tool" && tool.at("tool_call_id").str == "call_1" &&
              tc.type == JsonVal::Array && tc.arr.size() == 2 &&
              tc.arr[0].at("text").str == "Captured:" && tc.arr[1].at("type").str == "image_url" &&
              tc.arr[1].at("image_url").at("url").str == "data:image/png;base64,iVBORw0KGgo=",
              "responses vision on: function_call_output image becomes an image_url part");
        check(out_on.at("messages").arr[3].at("content").type == JsonVal::String &&
              out_on.at("messages").arr[3].at("content").str == "plain",
              "responses vision on: text-only function_call_output stays a plain string");
        check(responses::translate_request(in, out_off, err, warnings, custom_tools, /*vision_enabled=*/false) &&
                  out_off.at("messages").arr[2].at("content").type == JsonVal::String &&
                  has_substr(out_off.at("messages").arr[2].at("content").str, proto::kImageOmitted),
              "responses vision off: function_call_output image keeps the text placeholder");
    }

    // 4. Capabilities parser reads vision & vision_vram_mib
    {
        agent::ServerCapabilities cap;
        std::string err;
        check(agent::parse_capabilities(
                  R"({"protocols":["chat","messages"],"model":"q4","family":"qwen4_moe","max_seq":65536,"vision":true,"vision_vram_mib":852})",
                  cap, err) &&
              cap.vision && cap.vision_vram_mib == 852,
              "capabilities: parses vision=true and vision_vram_mib=852");
    }
}

static void test_responses_format_and_sampling() {
    JsonVal out;
    std::string err;
    std::vector<std::string> warnings;
    std::set<std::string> custom_tools;
    const auto translate = [&](const char* body) {
        warnings.clear();
        err.clear();
        return responses::translate_request(JsonParser::parse(body), out, err, warnings, custom_tools);
    };
    for (const char* body : {R"({"input":"hi"})", R"({"input":"hi","text":{"format":null}})",
                             R"({"input":"hi","text":{"format":{"type":"text"}}})"}) {
        check(translate(body) && !out.has("response_format") && warnings.empty(),
              "responses: plain text needs no response_format or warning");
    }
    check(translate(R"({"input":"hi","text":{"format":{"type":"json_object"}}})") &&
              json_stringify(out.at("response_format")) == R"({"type":"json_object"})" && warnings.empty(),
          "responses: json_object selects chat JSON mode");
    check(translate(R"({"input":"hi","text":{"format":{
              "type":"json_schema","name":"answer","schema":{"type":"object"},
              "strict":true,"description":"An answer"
          }}})") &&
              json_stringify(out.at("response_format")) ==
                  R"({"json_schema":{"description":"An answer","name":"answer","schema":{"type":"object"},"strict":true},"type":"json_schema"})" &&
              warnings.empty(),
          "responses: flat JSON schema maps to the chat schema wrapper");
    for (const char* body : {R"({"input":"hi","text":{"format":{"type":"yaml"}}})",
                             R"({"input":"hi","text":{"format":{"type":true}}})",
                             R"({"input":"hi","text":{"format":{}}})",
                             R"({"input":"hi","text":{"format":"json_object"}})"}) {
        check(!translate(body) && has_substr(err, "text.format"), "responses: reject invalid text.format");
    }

    // A non-object `text` must fail closed instead of silently dropping the requested format.
    for (const char* body : {R"({"input":"hi","text":"json_object"})", R"({"input":"hi","text":7})",
                             R"({"input":"hi","text":[]})", R"({"input":"hi","text":true})"}) {
        check(!translate(body) && has_substr(err, "text must be an object"), "responses: reject non-object text");
    }
    check(translate(R"({"input":"hi","text":null})") && !out.has("response_format") && warnings.empty(),
          "responses: null text is the same as no text");

    check(translate(R"({"input":"hi","temperature":0.5,"top_p":0.9,"top_k":12,"min_p":0.1,
                      "presence_penalty":0.25,"frequency_penalty":0.125,"repetition_penalty":1.25,
                      "typical_p":1.0,"seed":9007199254740993})") &&
              out.at("temperature").as_double() == 0.5 && out.at("top_p").as_double() == 0.9 &&
              out.at("top_k").as_int() == 12 && out.at("min_p").as_double() == 0.1 &&
              out.at("presence_penalty").as_double() == 0.25 && out.at("frequency_penalty").as_double() == 0.125 &&
              out.at("repetition_penalty").as_double() == 1.25 && out.at("typical_p").as_double() == 1.0 &&
              out.at("seed").as_int() == 9007199254740993LL,
          "responses: forward sampling values without losing seed precision");
    check(translate(R"({"input":"hi","temperature":"bad","top_p":false,"seed":null})") &&
              out.at("temperature").type == JsonVal::String && out.at("top_p").type == JsonVal::Bool && !out.has("seed"),
          "responses: forward invalid sampling types for validation and omit nulls");
}

int main() {
    test_anthropic_request_translation();
    test_anthropic_sse_and_cache_tokens();
    test_responses_request_and_sse();
    test_responses_format_and_sampling();
    test_capabilities_auth_duration_and_optouts();
    test_auto_max_seq_sizing();
    test_harness_plans();
    test_vision_protocols_and_vram_sizing();
    {
        agent::ServerCapabilities cap;
        std::string err;
        check(agent::parse_capabilities(
                  R"({"protocols":["chat","responses"],"model":"m","max_seq":262144,"effective_max_seq":112000,"compact_at_tokens":89600})",
                  cap, err) &&
                  cap.max_seq == 262144 && cap.effective_max_seq == 112000 && cap.compact_at_tokens == 89600,
              "capabilities: parses effective_max_seq and compact_at_tokens");
        agent::LaunchConfig lcfg;
        lcfg.harness = "codex";
        lcfg.model_id = "m";
        lcfg.max_seq = cap.effective_max_seq;
        lcfg.compact_at_tokens = cap.compact_at_tokens;
        agent::LaunchPlan plan;
        check(agent::build_launch_plan(lcfg, plan, err), "codex: builds plan with server compact_at_tokens");
        bool has_ctx = false, has_cmp = false;
        for (const auto& a : plan.argv) {
            if (a == "model_context_window=112000") has_ctx = true;
            if (a == "model_auto_compact_token_limit=89600") has_cmp = true;
        }
        check(has_ctx && has_cmp, "codex: honors effective_max_seq and server compact_at_tokens");
    }
    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("ALL PROTOCOL & AGENT LAUNCHER TESTS PASSED!\n");
    return 0;
}
