// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free regression tests for the HTTP request/response boundary (src/http_server.cpp).
//
// The real server runs in-process against a stub backend and a three-token tokenizer, so everything
// the server decides before and around generation is observable on any machine: input validation,
// error status codes, authentication, SSE framing, failure reporting.
//
// Build and run (one command line; CI uses the same flags):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_http_boundary_cpu.cpp src/http_server.cpp src/tokenizer.cpp src/structured_output.cpp -lpthread -o /tmp/t_hb
//   /tmp/t_hb
#include "../src/http_server.hpp"
#include "../src/json_mini.hpp"
#include "../src/sampler.hpp"
#include "http_test_client.hpp"

#include <signal.h>
#include <stdlib.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace http_test;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what, const std::string& detail = "") {
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s%s%s\n", what.c_str(), detail.empty() ? "" : "\n      ", detail.substr(0, 400).c_str());
}

std::string status_of(const std::string& response) { return response.substr(0, response.find("\r\n")); }
std::string body_of(const std::string& response) {
    const size_t at = response.find("\r\n\r\n");
    return at == std::string::npos ? std::string() : response.substr(at + 4);
}
bool has(const std::string& text, const std::string& needle) { return text.find(needle) != std::string::npos; }

std::string header_of(const std::string& response, const std::string& name) {
    const size_t end = response.find("\r\n\r\n");
    const size_t at = response.find("\r\n" + name + ": ");
    return (at == std::string::npos || at > end) ? std::string()
                                                 : response.substr(at + name.size() + 4, response.find("\r\n", at + 2) - at - name.size() - 4);
}

// What the stub backend saw and does. Every test resets it through `Backend::reset()`.
struct Backend {
    std::atomic<int> calls{0};
    std::atomic<int> tokens{2};       // tokens emitted per request
    std::atomic<bool> fail{false};    // throw std::runtime_error instead of generating
    std::atomic<bool> blocked{false};
    std::atomic<int> token_ms{0};     // pause before each token
    GenerateRequest last;             // copy of the most recent request
    std::vector<int> script;          // token ids to emit instead of `tokens` x id 0 (guarded by mu)
    std::mutex mu;

    void reset() {
        calls = 0;
        tokens = 2;
        fail = false;
        token_ms = 0;
        std::lock_guard lock(mu);
        script.clear();
    }
    GenerateStats run(const GenerateRequest& req, const TokenCallback& cb) {
        std::vector<int> ids;
        {
            std::lock_guard lock(mu);
            last = req;
            ids = script;
        }
        ++calls;
        blocked.wait(true);
        if (fail) throw std::runtime_error("Fail-closed: stub engine failure");
        GenerateStats s;
        s.prompt_tokens = (int)req.prompt_ids.size();
        const int n = ids.empty() ? tokens.load() : (int)ids.size();
        for (int i = 0; i < n && i < req.max_tokens; ++i) {
            if (token_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(token_ms));
            ++s.completion_tokens;
            if (!cb(ids.empty() ? 0 : ids[(size_t)i], nullptr)) break;
        }
        s.finish_reason = s.completion_tokens >= req.max_tokens ? "length" : "stop";
        return s;
    }
};

Backend g_backend;

// Runs `body(port)` against a fresh server. SIGINT is the server's own shutdown path.
void with_server(const Tokenizer& tok, HttpServerConfig cfg, const std::function<void(int)>& body) {
    cfg.port = test_port();
    cfg.model_id = "stub";
    if (cfg.model_family.empty()) cfg.model_family = "qwen4";
    cfg.default_thinking = false;
    g_backend.reset();
    int exit_code = -1;
    std::thread server([&] {
        exit_code = run_openai_http_server(cfg, tok, [](const GenerateRequest& r, TokenCallback cb) {
            return g_backend.run(r, cb);
        });
    });
    body(cfg.port);
    assert(::kill(getpid(), SIGINT) == 0);
    server.join();
    check(exit_code == 0, "server exits cleanly");
}

std::string request(int port, std::string_view path, std::string_view json) {
    Client c(port);
    c.send(post(json, path));
    return c.response();
}

// --- scalar knobs of the wrong JSON type are refused, never replaced by a default ------------------

void test_scalar_types(int port) {
    const struct { const char* path; const char* body; const char* message; } bad[] = {
        {"/v1/completions", R"({"prompt":"a","stream":"true"})", "stream must be a boolean"},
        {"/v1/completions", R"({"prompt":"a","stream":1})", "stream must be a boolean"},
        {"/v1/completions", R"({"prompt":"a","stream_options":"x"})", "stream_options must be an object"},
        {"/v1/completions", R"({"prompt":"a","stream":true,"stream_options":{"include_usage":"yes"}})",
         "stream_options.include_usage must be a boolean"},
        {"/v1/completions", R"({"prompt":"a","max_tokens":"3"})", "max_tokens must be a number"},
        {"/v1/completions", R"({"prompt":"a","max_completion_tokens":[3]})", "max_completion_tokens must be a number"},
        {"/v1/completions", R"({"prompt":"a","temperature":"0.1"})", "temperature must be a number"},
        {"/v1/completions", R"({"prompt":"a","top_p":"0.9"})", "top_p must be a number"},
        {"/v1/completions", R"({"prompt":"a","top_k":true})", "top_k must be a number"},
        {"/v1/completions", R"({"prompt":"a","seed":"7"})", "seed must be a number"},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"a"}],"enable_thinking":"false"})",
         "enable_thinking must be a boolean"},
        {"/v1/chat/completions",
         R"({"messages":[{"role":"user","content":"a"}],"chat_template_kwargs":{"enable_thinking":"false"}})",
         "enable_thinking must be a boolean"},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"a"}],"chat_template_kwargs":"x"})",
         "chat_template_kwargs must be an object"},
        {"/v1/chat/completions",
         R"({"messages":[{"role":"user","content":"a"}],"chat_template_kwargs":{"preserve_thinking":1}})",
         "preserve_thinking must be a boolean"},
        // The Messages and Responses adapters feed the same pipeline.
        {"/v1/messages", R"({"max_tokens":3,"temperature":"0.5","messages":[{"role":"user","content":"a"}]})",
         "temperature must be a number"},
        {"/v1/messages", R"({"max_tokens":3,"stream":"yes","messages":[{"role":"user","content":"a"}]})",
         "stream must be a boolean"},
        {"/v1/responses", R"({"input":"a","stream":"yes"})", "stream must be a boolean"},
        {"/v1/responses", R"({"input":"a","max_output_tokens":"9"})", "max_output_tokens must be a number"},
    };
    for (const auto& c : bad) {
        const auto r = request(port, c.path, c.body);
        check(status_of(r) == "HTTP/1.1 400 Bad Request", std::string("400 for ") + c.body, status_of(r));
        check(has(body_of(r), c.message), std::string("message '") + c.message + "' for " + c.body, body_of(r));
    }
    check(g_backend.calls == 0, "a refused request never reaches the backend");

    // null means "unset" and must keep working; so must correct types.
    const char* good[] = {
        R"({"prompt":"a","stream":null,"stream_options":null,"max_tokens":null,"temperature":null,"top_p":null,"top_k":null,"seed":null})",
        R"({"prompt":"a","max_tokens":1,"temperature":0.5,"top_p":0.9,"top_k":4,"seed":7,"stream":false})",
    };
    for (const char* body : good) {
        const auto r = request(port, "/v1/completions", body);
        check(status_of(r) == "HTTP/1.1 200 OK", std::string("200 for ") + body, body_of(r));
    }
    {
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.max_tokens == 1 && g_backend.last.sampling.top_k == 4, "typed knobs reach the backend");
    }
}

// --- options that would change the answer's shape are refused, not ignored ---------------------------

void test_unsupported_shape_options(int port) {
    const struct { const char* path; const char* body; const char* message; } bad[] = {
        {"/v1/completions", R"({"prompt":"a","n":3})", "n is not supported"},
        {"/v1/completions", R"({"prompt":"a","n":"1"})", "n is not supported"},
        {"/v1/completions", R"({"prompt":"a","n":1.5})", "n is not supported"},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"a"}],"n":2})", "n is not supported"},
        {"/v1/completions", R"({"prompt":"a","best_of":4})", "best_of is not supported"},
        {"/v1/completions", R"({"prompt":"a","echo":true})", "echo is not supported"},
        {"/v1/completions", R"({"prompt":"a","echo":"yes"})", "echo is not supported"},
        {"/v1/completions", R"({"prompt":"a","suffix":"b"})", "suffix is not supported"},
    };
    for (const auto& c : bad) {
        const auto r = request(port, c.path, c.body);
        check(status_of(r) == "HTTP/1.1 400 Bad Request", std::string("400 for ") + c.body, status_of(r));
        check(has(body_of(r), c.message), std::string("message '") + c.message + "' for " + c.body, body_of(r));
    }
    check(g_backend.calls == 0, "a refused request never reaches the backend");
    for (const char* body : {R"({"prompt":"a","n":1,"best_of":1,"echo":false,"suffix":null})",
                             R"({"prompt":"a","n":null,"best_of":null,"echo":null})"}) {
        const auto r = request(port, "/v1/completions", body);
        check(status_of(r) == "HTTP/1.1 200 OK", std::string("200 for ") + body, body_of(r));
    }
}

// --- stop strings: typed and bounded ----------------------------------------------------------------

void test_stop_strings(int port) {
    std::string many = R"({"prompt":"a","stop":[)";
    for (int i = 0; i < 17; ++i) many += (i ? ",\"s" : "\"s") + std::to_string(i) + "\"";
    many += "]}";
    const std::string long_stop = R"({"prompt":"a","stop":")" + std::string(1025, 'x') + "\"}";
    const struct { std::string body; const char* message; } bad[] = {
        {R"({"prompt":"a","stop":5})", "stop must be a string or an array of strings"},
        {R"({"prompt":"a","stop":{"a":1}})", "stop must be a string or an array of strings"},
        {R"({"prompt":"a","stop":["x",3]})", "stop must be a string or an array of strings"},
        {many, "stop accepts at most 16 strings"},
        {long_stop, "each stop string must be at most 1024 bytes"},
    };
    for (const auto& c : bad) {
        const auto r = request(port, "/v1/completions", c.body);
        check(status_of(r) == "HTTP/1.1 400 Bad Request", "400 for " + c.body.substr(0, 60), status_of(r));
        check(has(body_of(r), c.message), std::string("message '") + c.message + "'", body_of(r));
    }
    check(g_backend.calls == 0, "a refused request never reaches the backend");

    std::string sixteen = R"({"prompt":"a","stop":[)";
    for (int i = 0; i < 16; ++i) sixteen += (i ? ",\"s" : "\"s") + std::to_string(i) + "\"";
    sixteen += "]}";
    for (const char* body : {R"({"prompt":"a","stop":null})", R"({"prompt":"a","stop":"END"})"}) {
        const auto r = request(port, "/v1/completions", body);
        check(status_of(r) == "HTTP/1.1 200 OK", std::string("200 for ") + body, body_of(r));
    }
    check(status_of(request(port, "/v1/completions", sixteen)) == "HTTP/1.1 200 OK", "exactly 16 stop strings are accepted");
    {
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.stop_strings.size() == 16, "all 16 stop strings reach the backend");
    }
    {
        const auto ok = request(port, "/v1/completions", R"({"prompt":"a","stop":["END",""]})");
        check(status_of(ok) == "HTTP/1.1 200 OK", "a short list with an empty entry is accepted");
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.stop_strings == std::vector<std::string>{"END"}, "empty stop strings are dropped");
    }
}

// --- the whole body must be one JSON object, on every endpoint --------------------------------------

void test_json_documents(int port) {
    const struct { const char* path; const char* ok; } routes[] = {
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"a"}]})"},
        {"/v1/completions", R"({"prompt":"a"})"},
        {"/v1/messages", R"({"max_tokens":3,"messages":[{"role":"user","content":"a"}]})"},
        {"/v1/messages/count_tokens", R"({"messages":[{"role":"user","content":"a"}]})"},
        {"/v1/responses", R"({"input":"a"})"},
        {"/tokenize", R"({"prompt":"a"})"},
    };
    for (const auto& route : routes) {
        const std::string path = route.path;
        const auto good = request(port, path, std::string(route.ok) + " \n\t");
        check(status_of(good) == "HTTP/1.1 200 OK", "trailing whitespace is fine on " + path, body_of(good));
        for (const char* tail : {" garbage", "{}", R"( {"a":1})", "x"}) {
            const auto r = request(port, path, std::string(route.ok) + tail);
            check(status_of(r) == "HTTP/1.1 400 Bad Request", "trailing data is refused on " + path, status_of(r));
            check(has(body_of(r), "Invalid JSON"), "trailing data message on " + path, body_of(r));
        }
        for (const char* body : {"[]", "7", "null", "", "{"}) {
            const auto r = request(port, path, body);
            check(status_of(r) == "HTTP/1.1 400 Bad Request", std::string("non-object body '") + body + "' on " + path, status_of(r));
        }
    }
}

// --- a backend failure is reported, logged and counted -----------------------------------------------

double metric(int port, const std::string& name) {
    Client c(port);
    c.send("GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const auto body = body_of(c.response());
    const size_t at = body.find("\n" + name + " ");
    check(at != std::string::npos, "metric " + name + " is exported");
    return at == std::string::npos ? -1.0 : std::stod(body.substr(at + name.size() + 2));
}

std::string stream_to_end(int port, std::string_view path, std::string_view json) {
    Client c(port);
    c.send(post(json, path));
    return c.until_closed();
}

JsonVal completed_response(const std::string& stream) {
    constexpr std::string_view event = "event: response.completed\ndata: ";
    const auto start = stream.find(event);
    if (start == std::string::npos) return {};
    const auto payload = start + event.size();
    return JsonParser::parse(stream.substr(payload, stream.find('\n', payload) - payload))
        .at("response");
}

void test_responses_continuation(int port) {
    constexpr std::string_view route = "/v1/responses";
    const auto stream = stream_to_end(port, route, R"({"input":"a","stream":true,"store":true})");
    const auto first = completed_response(stream);
    check(status_of(stream) == "HTTP/1.1 200 OK" && first.has("id") &&
              first.at("store").as_bool(false), "SSE completion confirms the response is retained", stream);
    if (!first.has("id")) return;

    const std::string id = first.at("id").str;
    const auto delta = [&](const std::string& previous) {
        return R"({"input":"a","stream":true,"store":false,"previous_response_id":)" +
            json_escape(previous) + "}";
    };
    const auto next = completed_response(stream_to_end(port, route, delta(id)));
    check(next.has("id") && next.at("previous_response_id").str == id &&
              !next.at("store").as_bool(true),
          "the stored ID is available immediately and read-only continuation is supported");
    if (!next.has("id")) return;
    std::vector<int32_t> continued_ids;
    {
        std::lock_guard lock(g_backend.mu);
        continued_ids = g_backend.last.prompt_ids;
    }
    auto full = JsonParser::parse(R"({"input":[{"role":"user","content":"a"}]})");
    for (const auto& item : first.at("output").arr) full.obj["input"].arr.push_back(item);
    full.obj["input"].arr.push_back(JsonParser::parse(R"({"role":"user","content":"a"})"));
    check(status_of(request(port, route, json_stringify(full))) == "HTTP/1.1 200 OK",
          "the full conversation can be replayed as a stateless request");
    {
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.prompt_ids == continued_ids, "continuation and full replay give identical backend prompt IDs");
    }
    const auto transient = request(port, route, delta(next.at("id").str));
    check(status_of(transient) == "HTTP/1.1 404 Not Found" &&
              has(body_of(transient), "previous_response_not_found"),
          "a non-stored continuation ID is unavailable", transient);
    check(metric(port, "xe_serve_response_history_entries") == 1.0 &&
              metric(port, "xe_serve_response_history_hits_total") == 1.0 &&
              metric(port, "xe_serve_response_history_misses_total") == 1.0 &&
              metric(port, "xe_serve_response_history_in_flight_bytes") == 0.0 &&
              metric(port, "xe_serve_vision_image_cache_entries") == 0.0,
          "metrics count retained IDs and lookups and release working memory");
    Client c(port);
    c.send("GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const auto stats = body_of(c.response());
    check(!has(stats, id) && !has(stats, next.at("id").str), "Prometheus metrics omit response identifiers");
}

void test_responses_expiration(int port) {
    constexpr std::string_view route = "/v1/responses";
    const auto response = request(port, route, R"({"input":"a","store":true})");
    const auto first = JsonParser::parse(body_of(response));
    check(first.has("id") && first.at("store").as_bool(false), "a response with a TTL is initially retained", response);
    if (!first.has("id")) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    const auto expired = request(port, route, R"({"input":"a","stream":true,"previous_response_id":)" +
                                 json_escape(first.at("id").str) + "}");
    check(status_of(expired) == "HTTP/1.1 404 Not Found" &&
              header_of(expired, "Content-Type").starts_with("application/json") &&
              has(body_of(expired), "previous_response_not_found") &&
              metric(port, "xe_serve_response_history_expirations_total") == 1.0,
          "expired IDs fail before SSE and increment TTL metrics", expired);
}

void test_responses_admission(int port) {
    constexpr std::string_view route = "/v1/responses";
    g_backend.blocked = true;
    const std::string near_budget = R"({"store":true,"input":")" + std::string(1600, 'a') + R"("})";
    std::string first;
    std::jthread active([&] { first = request(port, route, near_budget); });
    for (int attempt = 0; g_backend.calls == 0 && attempt < 400; ++attempt)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Client competing(port);
    competing.send(post(near_budget, route));
    const bool refused_while_busy = competing.readable(2000);
    g_backend.blocked = false;
    g_backend.blocked.notify_all();
    const auto busy = competing.response();
    active.join();
    check(refused_while_busy && status_of(first) == "HTTP/1.1 200 OK" &&
              status_of(busy) == "HTTP/1.1 503 Service Unavailable" &&
              has(body_of(busy), "response_history_busy"),
          "temporary workspace pressure fails before generation", busy);
    check(metric(port, "xe_serve_response_history_busy_total") == 1.0 &&
              status_of(request(port, route, near_budget)) == "HTTP/1.1 200 OK",
          "released workspace accepts a retry");
    const auto oversized = request(port, route, R"({"store":true,"input":")" + std::string(4096, 'a') + R"("})");
    check(status_of(oversized) == "HTTP/1.1 413 Payload Too Large" &&
              has(body_of(oversized), "request_too_large"), "permanent workspace limit reports 413", oversized);
}

void test_backend_failure(int port) {
    check(metric(port, "xe_serve_requests_failed_total") == 0.0, "no failures counted at start");
    g_backend.fail = true;

    // Capture stderr: the server must log the failure, a stream hides it behind HTTP 200.
    char log_path[] = "/tmp/xe-http-boundary-log-XXXXXX";
    const int log_fd = ::mkstemp(log_path);
    assert(log_fd >= 0);
    std::fflush(stderr);
    const int saved_stderr = ::dup(2);
    ::dup2(log_fd, 2);

    const auto plain = request(port, "/v1/completions", R"({"prompt":"a"})");
    check(status_of(plain) == "HTTP/1.1 500 Internal Server Error", "non-stream failure is HTTP 500", status_of(plain));

    const auto chat_stream = stream_to_end(port, "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"a"}],"stream":true})");
    check(has(chat_stream, "\"type\":\"server_error\""), "chat stream carries the error event", chat_stream);
    check(!has(chat_stream, "[DONE]"), "no [DONE] after an error in a chat stream", chat_stream);

    const auto text_stream = stream_to_end(port, "/v1/completions", R"({"prompt":"a","stream":true})");
    check(has(text_stream, "Fail-closed: stub engine failure"), "completions stream carries the message", text_stream);
    check(!has(text_stream, "[DONE]"), "no [DONE] after an error in a completions stream", text_stream);

    const auto messages_stream = stream_to_end(port, "/v1/messages",
        R"({"max_tokens":3,"stream":true,"messages":[{"role":"user","content":"a"}]})");
    check(has(messages_stream, "event: error"), "Messages stream carries an error event", messages_stream);

    const auto responses_stream = stream_to_end(port, "/v1/responses", R"({"input":"a","stream":true})");
    check(has(responses_stream, "response.failed"), "Responses stream carries response.failed", responses_stream);

    std::fflush(stderr);
    ::dup2(saved_stderr, 2);
    ::close(saved_stderr);
    std::string log;
    {
        std::ifstream in(log_path);
        log.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    ::close(log_fd);
    ::unlink(log_path);
    check(has(log, "[http] POST /v1/completions failed: Fail-closed: stub engine failure"),
          "the server logs the failure with method and path", log);
    check(has(log, "[http] POST /v1/messages failed:") && has(log, "[http] POST /v1/responses failed:"),
          "Messages and Responses failures are logged too", log);

    check(metric(port, "xe_serve_requests_failed_total") == 5.0, "five failed requests counted");
    g_backend.fail = false;
    check(status_of(request(port, "/v1/completions", R"({"prompt":"a"})")) == "HTTP/1.1 200 OK", "server still serves");
    check(metric(port, "xe_serve_requests_failed_total") == 5.0, "a successful request does not count as a failure");
}

// --- temperature and top_p outside their documented range are refused, not clamped -------------------------

void test_sampling_ranges(int port) {
    const struct { const char* knob; const char* value; const char* message; } bad[] = {
        {"temperature", "-1", "temperature must be between 0 and 2 (got -1)"},
        {"temperature", "-0.001", "temperature must be between 0 and 2"},
        {"temperature", "2.5", "temperature must be between 0 and 2 (got 2.5)"},
        {"temperature", "1e300", "temperature must be between 0 and 2 (got 1e+300)"},
        {"temperature", "1e999", "temperature must be between 0 and 2"},
        {"top_p", "-0.1", "top_p must be between 0 and 1 (got -0.1)"},
        {"top_p", "1.5", "top_p must be between 0 and 1 (got 1.5)"},
        {"top_p", "5", "top_p must be between 0 and 1 (got 5)"},
        {"top_p", "1e300", "top_p must be between 0 and 1"},
    };
    for (const auto& c : bad) {
        const std::string knob = std::string("\"") + c.knob + "\":" + c.value;
        const struct { const char* path; std::string body; } routes[] = {
            {"/v1/completions", "{\"prompt\":\"a\"," + knob + "}"},
            {"/v1/completions", "{\"prompt\":\"a\",\"stream\":true," + knob + "}"},
            {"/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]," + knob + "}"},
            {"/v1/messages", "{\"max_tokens\":3,\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]," + knob + "}"},
            {"/v1/responses", "{\"input\":\"a\"," + knob + "}"},
        };
        for (const auto& r : routes) {
            const auto resp = request(port, r.path, r.body);
            const std::string label = std::string(r.path) + " " + knob;
            check(status_of(resp) == "HTTP/1.1 400 Bad Request", label + " is HTTP 400", status_of(resp));
            // The Messages adapter states its own 0..1 temperature range.
            const bool anthropic_range = std::string(r.path) == "/v1/messages" && std::string(c.knob) == "temperature";
            check(has(resp, anthropic_range ? "must be between 0 and 1" : c.message), label + " says why", body_of(resp));
        }
    }
    check(g_backend.calls == 0, "no out-of-range request reached the backend");

    // Messages API: temperature is 0..1, so 1.5 is valid on the OpenAI routes only.
    const std::string msg = R"({"max_tokens":3,"messages":[{"role":"user","content":"a"}],"temperature":)";
    const auto over = request(port, "/v1/messages", msg + "1.5}");
    check(status_of(over) == "HTTP/1.1 400 Bad Request" && has(over, "temperature: must be between 0 and 1") &&
              has(over, "invalid_request_error"), "Messages: temperature 1.5 is refused", over);
    check(status_of(request(port, "/v1/messages", msg + "1}")) == "HTTP/1.1 200 OK", "Messages: temperature 1 is accepted");
    check(status_of(request(port, "/v1/completions", R"({"prompt":"a","temperature":1.5})")) == "HTTP/1.1 200 OK",
          "completions: temperature 1.5 is accepted");

    // The edges and ordinary values are accepted and reach the sampler unchanged.
    for (const char* ok : {"0", "2", "0.7"}) {
        const auto resp = request(port, "/v1/completions", std::string(R"({"prompt":"a","temperature":)") + ok + "}");
        check(status_of(resp) == "HTTP/1.1 200 OK", std::string("temperature ") + ok + " is accepted", resp);
    }
    check(g_backend.last.sampling.temperature == 0.7f, "temperature 0.7 reaches the backend unchanged");
    for (const char* ok : {"0", "0.95", "1"}) {
        const auto resp = request(port, "/v1/responses", std::string(R"({"input":"a","top_p":)") + ok + "}");
        check(status_of(resp) == "HTTP/1.1 200 OK", std::string("top_p ") + ok + " is accepted", resp);
    }
    // The highest probability is below 1%. Rounding top_p=0 up to 0.01 admits a second token.
    for (int k : {0, 150}) {
        const auto resp = request(port, "/v1/completions",
            R"({"prompt":"a","temperature":1,"top_p":0,"seed":42,"top_k":)" + std::to_string(k) + "}");
        check(status_of(resp) == "HTTP/1.1 200 OK", "top_p=0 with a wide nucleus is accepted", resp);
        const auto sp = g_backend.last.sampling;
        check(sp.top_p == 0.0f && sp.top_k == k, "zero top_p preserves explicit top_k");
        xe2::Sampler sampler(sp, {});
        float logits[200] = {};
        logits[42] = 0.05f;
        for (int draw = 0; draw < 32; ++draw)
            check(sampler.sample_one(logits, 200, sp) == 42, "top_p=0 only draws the maximum");
    }
    check(status_of(request(port, "/v1/responses", R"({"input":"a","temperature":2})")) == "HTTP/1.1 200 OK",
          "Responses: temperature 2 is accepted");
    check(g_backend.last.sampling.temperature == 2.0f, "temperature 2 reaches the backend unchanged");
}

void test_penalty_window(int port) {
    const struct { const char* path; const char* body_prefix; bool stream; } routes[] = {
        {"/v1/completions", R"({"prompt":"a")", false},
        {"/v1/completions", R"({"prompt":"a","stream":true)", true},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"a"}])", false},
        {"/v1/responses", R"({"input":"a")", false},
    };
    for (const auto& route : routes) {
        const std::string prefix = route.body_prefix;
        const int before = g_backend.calls;
        for (const char* invalid : {"-1", "1.5", "true", "\"64\"", "2147483648"}) {
            const auto response = request(port, route.path, prefix + ",\"penalty_last_n\":" + invalid + "}");
            check(status_of(response) == "HTTP/1.1 400 Bad Request" &&
                      has(response, "penalty_last_n must be a nonnegative integer"),
                  std::string(route.path) + " rejects invalid penalty window " + invalid, response);
        }
        check(g_backend.calls == before, "invalid windows are rejected before calling the backend");

        const struct { const char* field; int expected; } valid[] = {
            {"", 64}, {R"(,"penalty_last_n":null)", 64}, {R"(,"penalty_last_n":0)", 0},
            {R"(,"penalty_last_n":16)", 16},
        };
        for (const auto& value : valid) {
            Client client(port);
            client.send(post(prefix + value.field + "}", route.path));
            const auto response = client.response();
            if (route.stream && status_of(response) == "HTTP/1.1 200 OK")
                check(has(client.until_closed(), "data: [DONE]"), "the streaming request completed");
            std::lock_guard lock(g_backend.mu);
            check(status_of(response) == "HTTP/1.1 200 OK" &&
                      g_backend.last.sampling.penalty_last_n == value.expected,
                  std::string(route.path) + " applies the expected penalty window", response);
        }
    }
    const auto messages = request(port, "/v1/messages",
        R"({"max_tokens":3,"messages":[{"role":"user","content":"a"}],"penalty_last_n":16})");
    check(status_of(messages) == "HTTP/1.1 400 Bad Request" &&
              has(messages, "penalty_last_n is only supported on OpenAI-compatible endpoints"),
          "Messages rejects the OpenAI-compatible request override", messages);
}

// --- everything that can fail fast fails before the 200 header of a stream ---------------------------------

void test_stream_prevalidation(int port) {
    const std::string user = R"("messages":[{"role":"user","content":"a"}])";
    const struct { const char* what; const char* path; std::string body; } cases[] = {
        {"unsatisfiable response_format", "/v1/chat/completions",
         "{" + user + R"(,"stream":true,"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"bogus"}}}})"},
        {"response_format with stop strings", "/v1/chat/completions",
         "{" + user + R"(,"stream":true,"stop":"x","response_format":{"type":"json_object"}})"},
        {"tool schema that is not an object", "/v1/chat/completions",
         "{" + user + R"(,"stream":true,"tools":[{"type":"function","function":{"name":"f","parameters":"nope"}}]})"},
        {"tool_choice naming an unknown tool", "/v1/chat/completions",
         "{" + user + R"(,"stream":true,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],)"
         R"("tool_choice":{"type":"function","function":{"name":"g"}}})"},
        {"max_tokens below 1", "/v1/completions", R"({"prompt":"a","stream":true,"max_tokens":0})"},
        {"max_tokens of the wrong type", "/v1/completions", R"({"prompt":"a","stream":true,"max_tokens":"9"})"},
        {"prompt longer than the context", "/v1/completions", "{\"prompt\":\"" + std::string(64, 'a') + "\",\"stream\":true}"},
        {"chat prompt longer than the context", "/v1/chat/completions",
         "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"" + std::string(64, 'a') + "\"}]}"},
        {"Messages prompt longer than the context", "/v1/messages",
         "{\"max_tokens\":3,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"" + std::string(64, 'a') + "\"}]}"},
        {"Messages without max_tokens", "/v1/messages", "{\"stream\":true," + user + "}"},
        {"Responses prompt longer than the context", "/v1/responses",
         "{\"stream\":true,\"input\":\"" + std::string(64, 'a') + "\"}"},
    };
    for (const auto& c : cases) {
        const auto r = request(port, c.path, c.body);
        const std::string label = std::string(c.what) + " (stream:true)";
        check(status_of(r) == "HTTP/1.1 400 Bad Request", label + " is HTTP 400, not a 200 stream", status_of(r) + " " + body_of(r));
        check(header_of(r, "Content-Type").rfind("application/json", 0) == 0, label + " answers JSON, not an event stream", r);
    }
    const auto unknown = request(port, "/v1/responses",
        R"({"stream":true,"input":"a","previous_response_id":"resp_1"})");
    check(status_of(unknown) == "HTTP/1.1 404 Not Found" &&
              header_of(unknown, "Content-Type").starts_with("application/json") &&
              has(body_of(unknown), "previous_response_not_found"),
          "unknown Responses ID fails with typed 404 before opening SSE", unknown);
    check(g_backend.calls == 0, "none of them reached the backend");

    // max_tokens above what is left of the context is a documented clamp (finish_reason "length"), not an error.
    g_backend.tokens = 1000;
    const auto clamped = request(port, "/v1/completions", "{\"prompt\":\"" + std::string(10, 'a') + "\",\"max_tokens\":100000}");
    check(status_of(clamped) == "HTTP/1.1 200 OK", "max_tokens beyond the context is served", clamped);
    check(g_backend.last.max_tokens == 32 - 10, "max_tokens is clamped to the room left in the context",
          std::to_string(g_backend.last.max_tokens));
    check(has(clamped, "\"finish_reason\":\"length\""), "and the answer says it stopped on length", clamped);
    g_backend.reset();

    // A failure that only the engine can report happens after the headers: it is one OpenAI-style error
    // event (what the official SDKs raise as an API error), then the stream closes without [DONE].
    g_backend.fail = true;
    const auto failed = stream_to_end(port, "/v1/chat/completions", "{" + user + R"(,"stream":true})");
    check(status_of(failed) == "HTTP/1.1 200 OK" && has(failed, "text/event-stream"), "an engine failure arrives inside the stream", failed);
    const size_t at = failed.find("data: {\"error\":");
    check(at != std::string::npos, "the failure is a data event with an error object", failed);
    if (at != std::string::npos) {
        const auto event = failed.substr(at + 6, failed.find("\n\n", at) - at - 6);
        const auto doc = JsonParser::parse_document(event);
        check(doc.type == JsonVal::Object && doc.has("error") && doc.at("error").has("message") && doc.at("error").has("type"),
              "the error object has message and type", event);
    }
    g_backend.fail = false;
}

// --- idle and slow sockets cannot starve the worker pool -------------------------------------------------

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void test_idle_sockets(int port) {
    constexpr int kWorkers = 8; // max(8, 4 x max_concurrent) with max_concurrent = 1
    std::vector<std::unique_ptr<Client>> idle;
    for (int i = 0; i < kWorkers; ++i) idle.push_back(std::make_unique<Client>(port));
    // Half of them have sent a request line and no more: a slow header, not just a silent socket.
    for (int i = 0; i < kWorkers; i += 2) idle[(size_t)i]->send("GET /health HTTP/1.1\r\nHost: localhost\r\n");

    // A ninth caller with a real request waits for a free worker for at most the header timeout (1 s here).
    const auto t0 = std::chrono::steady_clock::now();
    Client real(port);
    real.send(health);
    const auto answer = real.response();
    const double waited = seconds_since(t0);
    check(status_of(answer) == "HTTP/1.1 200 OK", "a real request is served while 8 sockets sit idle", answer);
    check(waited < 3.0, "the real request waits no longer than the header timeout", std::to_string(waited) + " s");

    // Every idle socket was told why and closed.
    for (auto& c : idle) {
        const auto got = c->until_closed();
        check(has(got, "408 Request Timeout"), "an idle socket gets 408 and is closed", got);
    }
}

void test_slow_phases_are_not_cut(int port) {
    // The header budget ends with the headers: a body that arrives later than that is still read.
    {
        const std::string body = R"({"prompt":"a"})";
        Client c(port);
        c.send("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n");
        std::this_thread::sleep_for(1500ms);
        c.send(body);
        const auto r = c.response();
        check(status_of(r) == "HTTP/1.1 200 OK", "a body that arrives after the header timeout is still served", r);
    }
    // A stream that runs longer than every read budget is not cut either.
    {
        g_backend.tokens = 5;
        g_backend.token_ms = 500; // 2.5 s of generation against a 1 s header timeout
        const auto r = stream_to_end(port, "/v1/completions", R"({"prompt":"a","stream":true})");
        check(has(r, "[DONE]"), "a stream longer than the header timeout completes", r);
        g_backend.reset();
    }
    // A finished connection that sends nothing more is closed after the keep-alive idle time.
    {
        Client c(port);
        c.send(health);
        check(status_of(c.response()) == "HTTP/1.1 200 OK", "keep-alive connection serves its request");
        const auto t0 = std::chrono::steady_clock::now();
        c.until_closed();
        check(seconds_since(t0) < 3.0, "an idle kept-alive connection is closed after the idle timeout",
              std::to_string(seconds_since(t0)) + " s");
    }
}

// --- CORS preflight accepts the headers the official SDKs send from a browser; the origin stays as configured -----

std::string preflight(int port, const std::string& request_headers, const std::string& origin = "https://app.example") {
    Client c(port);
    std::string req = "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: " + origin +
                      "\r\nAccess-Control-Request-Method: POST\r\n";
    if (!request_headers.empty()) req += "Access-Control-Request-Headers: " + request_headers + "\r\n";
    c.send(req + "\r\n");
    return c.response();
}

void test_cors_preflight(int port) {
    const std::string sdk =
        "authorization, content-type, x-stainless-arch, x-stainless-lang, x-stainless-os, x-stainless-package-version, "
        "x-stainless-retry-count, x-stainless-runtime, x-stainless-runtime-version, x-stainless-timeout, "
        "anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, openai-organization, openai-project, x-api-key";
    const auto ok = preflight(port, sdk);
    check(status_of(ok) == "HTTP/1.1 204 No Content", "preflight answers 204", status_of(ok));
    const auto allowed = header_of(ok, "Access-Control-Allow-Headers");
    for (const char* name : {"x-stainless-os", "x-stainless-retry-count", "x-stainless-runtime-version", "anthropic-version",
                             "anthropic-dangerous-direct-browser-access", "openai-organization", "openai-project", "authorization",
                             "content-type", "x-api-key"})
        check(has(allowed, name), std::string("preflight allows ") + name, allowed);
    check(header_of(ok, "Access-Control-Allow-Origin") == "https://app.example", "origin is the configured one", ok);
    check(header_of(ok, "Access-Control-Allow-Methods") == "GET, POST, OPTIONS", "methods are unchanged", ok);
    check(!header_of(ok, "Access-Control-Max-Age").empty(), "preflight can be cached", ok);

    // Mixed case and spacing are tolerated.
    check(has(header_of(preflight(port, "Content-Type,X-Stainless-Lang"), "Access-Control-Allow-Headers"), "X-Stainless-Lang"),
          "names are matched case-insensitively");

    // Anything outside the list is not allowed: the answer falls back to the fixed list, without the stray name.
    for (const char* bad : {"content-type, x-evil", "x-stainless-", "x-stainless-os_bad", "x-stainlessos", "cookie"}) {
        const auto resp = preflight(port, bad);
        const auto got = header_of(resp, "Access-Control-Allow-Headers");
        check(!has(got, "x-evil") && !has(got, "x-stainless-os_bad") && !has(got, "cookie") && !has(got, "x-stainlessos"),
              std::string("a header outside the list is not echoed: ") + bad, got);
        check(has(got, "Authorization") && has(got, "anthropic-beta"), "fallback is the fixed list", got);
    }
    check(has(header_of(preflight(port, ""), "Access-Control-Allow-Headers"), "Authorization"),
          "a preflight without Access-Control-Request-Headers gets the fixed list");

    // An origin the operator did not configure is not echoed or widened.
    const auto other = preflight(port, "content-type", "https://evil.example");
    check(header_of(other, "Access-Control-Allow-Origin") == "https://app.example" && !has(other, "evil.example"),
          "the allowed origin never follows the request's Origin", other);
    check(header_of(request(port, "/v1/completions", R"({"prompt":"a"})"), "Access-Control-Allow-Origin") == "https://app.example",
          "ordinary responses carry the configured origin");
}

// --- a prompt the KV pool cannot hold is a 400 before any header, not a 500 or an error in a 200 stream ------

void test_pool_capacity(int port) {
    constexpr int kPool = 8; // tokens; one 'a' is one token with the test tokenizer
    const std::string too_long(20, 'a');
    const std::string at_limit(kPool, 'a');
    const std::string fits(kPool - 1, 'a');

    for (const bool stream : {false, true}) {
        const std::string s = stream ? R"(,"stream":true)" : "";
        const auto label = std::string(stream ? "stream" : "plain") + ": ";
        const auto r = stream_to_end(port, "/v1/completions", "{\"prompt\":\"" + too_long + "\"" + s + "}");
        check(status_of(r) == "HTTP/1.1 400 Bad Request", label + "prompt larger than the pool is HTTP 400", status_of(r));
        check(header_of(r, "Content-Type").rfind("application/json", 0) == 0, label + "the 400 is a JSON body, not an event stream", r);
        check(has(r, "context_length_exceeded"), label + "error code is context_length_exceeded", r);
        check(has(r, "20 tokens") && has(r, "capacity 8 tokens"), label + "message names the prompt length and the pool size", r);
    }
    check(g_backend.calls == 0, "a refused prompt never reaches the backend (no slot or pool page is taken)");

    // The other three routes refuse it the same way, each in its own error shape.
    const auto chat = request(port, "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"" + too_long + "\"}],\"stream\":true}");
    check(status_of(chat) == "HTTP/1.1 400 Bad Request" && has(chat, "unified KV pool"), "chat: 400 naming the pool", chat);
    const auto messages = request(port, "/v1/messages",
        "{\"max_tokens\":3,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"" + too_long + "\"}]}");
    check(status_of(messages) == "HTTP/1.1 400 Bad Request" && has(messages, "\"type\":\"invalid_request_error\"") &&
              has(messages, "unified KV pool"), "messages: 400 naming the pool", messages);
    const auto responses = request(port, "/v1/responses", "{\"stream\":true,\"input\":\"" + too_long + "\"}");
    check(status_of(responses) == "HTTP/1.1 400 Bad Request" && has(responses, "context_length_exceeded"),
          "responses: 400 with context_length_exceeded", responses);
    check(g_backend.calls == 0, "none of the four routes reached the backend");

    // Boundary: the prompt plus one generated token must fit.
    check(status_of(request(port, "/v1/completions", "{\"prompt\":\"" + at_limit + "\"}")) == "HTTP/1.1 400 Bad Request",
          "a prompt as long as the pool leaves no room to generate: 400");
    g_backend.tokens = 100;
    const auto ok = request(port, "/v1/completions", "{\"prompt\":\"" + fits + "\",\"max_tokens\":50}");
    check(status_of(ok) == "HTTP/1.1 200 OK", "a prompt that fits is served", ok);
    check(g_backend.last.max_tokens == 1, "max_tokens is clamped to what the pool has left",
          std::to_string(g_backend.last.max_tokens));
    check(has(ok, "\"finish_reason\":\"length\""), "the clamped request ends with finish_reason length", ok);

    // Nothing is counted as a backend failure and the server keeps serving.
    check(metric(port, "xe_serve_requests_failed_total") == 0.0, "client-caused rejections are not counted as failures");
    check(status_of(request(port, "/v1/completions", R"({"prompt":"a"})")) == "HTTP/1.1 200 OK", "server still serves");
}

// --- an unauthenticated caller cannot make the server read its body -------------------------------------

void test_auth_before_body(int port) {
    const struct { const char* label; const char* headers; } cases[] = {
        {"no key", ""},
        {"wrong key", "Authorization: Bearer nope\r\n"},
        {"wrong x-api-key", "x-api-key: nope\r\n"},
    };
    for (const auto& c : cases) {
        // 50 MB announced, none sent: the server must answer 401 from the headers alone.
        Client announced(port);
        announced.send(std::string("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n") + c.headers +
                       "Content-Length: 50000000\r\n\r\n{");
        check(announced.readable(1500), std::string(c.label) + ": 401 arrives without the body");
        if (announced.readable(0)) {
            const auto r = announced.response();
            check(status_of(r) == "HTTP/1.1 401 Unauthorized", std::string(c.label) + ": status", status_of(r));
            check(has(r, "WWW-Authenticate: Bearer"), std::string(c.label) + ": WWW-Authenticate header", r);
        }
        // Expect: 100-continue must not invite the upload either.
        Client expecting(port);
        expecting.send(std::string("POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\n") + c.headers +
                       "Transfer-Encoding: chunked\r\n\r\n");
        check(expecting.readable(1500), std::string(c.label) + ": chunked 401 arrives without the body");
        if (expecting.readable(0)) {
            const auto r = expecting.response();
            check(status_of(r) == "HTTP/1.1 401 Unauthorized", std::string(c.label) + ": chunked status (not 100 Continue)", status_of(r));
        }
    }
    check(g_backend.calls == 0, "no unauthenticated request reaches the backend");

    // Public routes and authenticated requests are unchanged.
    Client health(port);
    health.send(http_test::health);
    check(status_of(health.response()) == "HTTP/1.1 200 OK", "GET /health stays open");
    Client preflight(port);
    preflight.send("OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
    check(has(preflight.until_closed(), "204 No Content"), "OPTIONS preflight stays open");
    for (const char* header : {"Authorization: Bearer sekret\r\n", "x-api-key: sekret\r\n"}) {
        Client ok(port);
        const std::string body = R"({"prompt":"a"})";
        ok.send(std::string("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n") + header +
                "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
        const auto r = ok.response();
        check(status_of(r) == "HTTP/1.1 200 OK", std::string("valid key works: ") + header, r);
    }
}

void test_http_topk_model_card_inheritance(int port) {
    // Server started with --greedy (default_sampling: T=0, top_k=0) and model_card_top_k=20.
    // 1. Default greedy request stays greedy (T=0, top_k=0).
    {
        const auto r = request(port, "/v1/completions", R"({"prompt":"a","stream":false})");
        check(status_of(r) == "HTTP/1.1 200 OK", "greedy default returns 200", body_of(r));
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.sampling.temperature == 0.0f && g_backend.last.sampling.top_k == 0,
              "greedy default keeps T=0 and top_k=0");
    }
    // 2. OpenAI client sets temperature>0 without top_k -> inherits model_card_top_k=20 (uses_gpu_topk=true).
    {
        const auto r = request(port, "/v1/completions", R"({"prompt":"a","temperature":0.7,"stream":false})");
        check(status_of(r) == "HTTP/1.1 200 OK", "omitted top_k with T>0 returns 200", body_of(r));
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.sampling.top_k == 20 && g_backend.last.sampling.uses_gpu_topk(),
              "omitted top_k with T>0 inherits model_card_top_k=20 (fast GPU top-k path)");
    }
    // 3. OpenAI client passes top_k:null with temperature>0 -> treated as omitted, inherits model_card_top_k=20.
    {
        const auto r = request(port, "/v1/completions", R"({"prompt":"a","temperature":0.8,"top_k":null,"stream":false})");
        check(status_of(r) == "HTTP/1.1 200 OK", "null top_k with T>0 returns 200", body_of(r));
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.sampling.top_k == 20 && g_backend.last.sampling.uses_gpu_topk(),
              "null top_k with T>0 inherits model_card_top_k=20");
    }
    // 4. Explicit top_k=0 with temperature>0 is NEVER distorted (preserved as 0 for exact full-vocab verification).
    {
        const auto r = request(port, "/v1/completions", R"({"prompt":"a","temperature":0.7,"top_k":0,"stream":false})");
        check(status_of(r) == "HTTP/1.1 200 OK", "explicit top_k=0 with T>0 returns 200", body_of(r));
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.sampling.top_k == 0 && !g_backend.last.sampling.uses_gpu_topk(),
              "explicit top_k=0 with T>0 is preserved untouched");
    }
    // 5. Explicit top_k=100 with temperature>0 is NEVER distorted.
    {
        const auto r = request(port, "/v1/completions", R"({"prompt":"a","temperature":0.7,"top_k":100,"stream":false})");
        check(status_of(r) == "HTTP/1.1 200 OK", "explicit top_k=100 with T>0 returns 200", body_of(r));
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.sampling.top_k == 100 && !g_backend.last.sampling.uses_gpu_topk(),
              "explicit top_k=100 with T>0 is preserved untouched");
    }
    // 6. Explicit temperature=0 keeps greedy top_k=0 even when model_card_top_k=20.
    {
        const auto r = request(port, "/v1/completions", R"({"prompt":"a","temperature":0.0,"stream":false})");
        check(status_of(r) == "HTTP/1.1 200 OK", "explicit T=0 returns 200", body_of(r));
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.sampling.temperature == 0.0f && g_backend.last.sampling.top_k == 0,
              "explicit T=0 stays greedy with top_k=0");
    }
}

// --- NemotronH (model_family nemotron_h): no tool calling, <think> reasoning, thinking budget ids -------
// The engine serves one sequence (src/main.cpp); what the HTTP layer decides for this family is checked here
// with a byte-level test tokenizer that carries the template's control tokens.

struct NemotronIds { int im_start, im_end, think, think_end; };

void test_nemotron_h(int port, const Tokenizer& tok, NemotronIds id) {
    const std::string tool = R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}])";
    const struct { const char* path; std::string body; const char* message; } bad[] = {
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"tools":)" + tool + "}", "unavailable for model family 'nemotron_h'"},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"tools":)" + tool + "}", "unavailable for model family 'nemotron_h'"},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":"required","tools":)" + tool + "}", "unavailable for model family 'nemotron_h'"},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"},{"role":"tool","tool_call_id":"a","content":"1"}]})",
         "unavailable for model family 'nemotron_h'"},
        {"/v1/chat/completions",
         R"({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"user","content":"ok"}],"stream":true})",
         "unavailable for model family 'nemotron_h'"},
        {"/v1/messages", R"({"max_tokens":3,"stream":true,"tools":[{"name":"f","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"hi"}]})", "unavailable for model family 'nemotron_h'"},
        {"/v1/responses", R"({"input":"hi","stream":true,"tools":[{"type":"function","name":"f","parameters":{"type":"object"}}]})", "unavailable for model family 'nemotron_h'"},
    };
    for (const auto& c : bad) {
        const auto r = request(port, c.path, c.body);
        check(status_of(r) == "HTTP/1.1 400 Bad Request", "nemotron_h: 400 for " + c.body, status_of(r));
        check(!has(header_of(r, "Content-Type"), "event-stream"), "nemotron_h: the refusal is not a stream: " + c.body, r);
        check(has(body_of(r), c.message), std::string("nemotron_h: message '") + c.message + "' for " + c.body, body_of(r));
    }
    check(g_backend.calls == 0, "nemotron_h: a refused tool request never reaches the backend");

    Client caps(port);
    caps.send("GET /v1/capabilities HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const auto cap = body_of(caps.response());
    check(has(cap, "\"tools\":false") && has(cap, "\"reasoning\":true") && has(cap, "\"family\":\"nemotron_h\""),
          "nemotron_h: capabilities say reasoning without tools", cap);

    // Thinking on: the prompt ends "<|im_start|>assistant\n<think>\n" and generation starts inside the block; the
    // text up to </think> is reasoning, the rest is content. Stream and plain bodies carry the same split.
    const std::vector<int> a = tok.encode("a", false);
    {
        std::lock_guard lock(g_backend.mu);
        g_backend.script = {a[0], id.think_end, a[0], a[0]};
    }
    const std::string on = R"({"messages":[{"role":"system","content":"s"},{"role":"user","content":"hi"}],"enable_thinking":true,"thinking_token_budget":4)";
    const auto plain = request(port, "/v1/chat/completions", on + "}");
    check(status_of(plain) == "HTTP/1.1 200 OK", "nemotron_h: thinking chat is served", plain);
    check(has(body_of(plain), R"("reasoning_content":"a")") && has(body_of(plain), R"("content":"aa")"),
          "nemotron_h: </think> splits reasoning from content", body_of(plain));
    {
        std::lock_guard lock(g_backend.mu);
        const auto& p = g_backend.last.prompt_ids;
        const std::vector<int> nl = tok.encode("\n", false);
        check(p.size() > 3 && p[0] == id.im_start && p[p.size() - 2] == id.think && p.back() == nl[0],
              "nemotron_h: the prompt starts with <|im_start|> and ends with the open <think>\\n");
        const xe2::ThinkingBudget& tb = g_backend.last.thinking_budget;
        xe2::ThinkingBudget closed = tb;
        closed.on_token(id.think_end);
        check(tb.phase() == xe2::ThinkingBudget::Phase::InThink && tb.budget() == 4 &&
                  tb.forced_close_token() == id.think_end && g_backend.last.thinking_close_id == id.think_end &&
                  closed.phase() == xe2::ThinkingBudget::Phase::Closed,
              "nemotron_h: the backend gets the budget, starts inside <think> and closes at </think>");
    }
    const auto streamed = stream_to_end(port, "/v1/chat/completions", on + R"(,"stream":true})");
    check(has(streamed, R"("reasoning_content":"a")") && has(streamed, R"("content":"a")") && has(streamed, "[DONE]"),
          "nemotron_h: the stream carries the same split", streamed);

    // Thinking off: the prompt closes an empty block ("<think></think>"); generation is content only.
    {
        std::lock_guard lock(g_backend.mu);
        g_backend.script = {a[0], a[0]};
    }
    const auto off = request(port, "/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false})");
    check(has(body_of(off), R"("content":"aa")") && !has(body_of(off), "reasoning_content\":\"a"), "nemotron_h: thinking off is content", body_of(off));
    {
        std::lock_guard lock(g_backend.mu);
        const auto& p = g_backend.last.prompt_ids;
        check(p.size() > 2 && p[p.size() - 2] == id.think && p.back() == id.think_end &&
                  g_backend.last.thinking_budget.phase() != xe2::ThinkingBudget::Phase::InThink,
              "nemotron_h: thinking off ends the prompt with <think></think>");
    }
    check(metric(port, "xe_serve_requests_failed_total") == 0.0, "nemotron_h: nothing counted as a backend failure");
}

// --- a thinking budget is applied or refused before any header, never ignored ------------------------
// All three protocols carry it: thinking_token_budget (and its aliases), Messages thinking.budget_tokens,
// Responses reasoning.budget_tokens. Each case runs with and without stream:true.

const std::string kUser = R"("messages":[{"role":"user","content":"a"}])";

struct BudgetCase {
    const char* what;
    const char* path;
    std::string body; // without the closing brace, so ",\"stream\":true" can be appended
    int budget;       // what the backend must receive
};

std::vector<BudgetCase> budget_cases(int n) {
    const std::string b = std::to_string(n);
    return {
        {"chat thinking_token_budget", "/v1/chat/completions", "{" + kUser + R"(,"thinking_token_budget":)" + b, n},
        {"chat reasoning.budget_tokens", "/v1/chat/completions", "{" + kUser + R"(,"reasoning":{"budget_tokens":)" + b + "}", n},
        {"completions reasoning_budget", "/v1/completions", R"({"prompt":"a","reasoning_budget":)" + b, n},
        {"Messages thinking.budget_tokens", "/v1/messages",
         "{" + kUser + R"(,"max_tokens":3,"thinking":{"type":"enabled","budget_tokens":)" + b + "}", n},
        {"Responses reasoning.budget_tokens", "/v1/responses", R"({"input":"a","reasoning":{"budget_tokens":)" + b + "}", n},
    };
}

void test_thinking_budget_refused(int port, const std::string& expect) {
    for (const auto& c : budget_cases(64)) {
        for (const char* tail : {"}", R"(,"stream":true})"}) {
            const auto r = request(port, c.path, c.body + tail);
            const std::string label = std::string(c.what) + (tail[0] == '}' ? "" : " (stream:true)");
            check(status_of(r) == "HTTP/1.1 400 Bad Request" && has(body_of(r), expect),
                  label + ": budget 64 is HTTP 400 '" + expect + "', not ignored", status_of(r) + " " + body_of(r));
        }
    }
    check(g_backend.calls == 0, "refused budgets never reach the backend");
    // Without a positive budget the request is served as before.
    for (const char* body : {R"({"prompt":"a"})", R"({"prompt":"a","thinking_token_budget":-1})",
                             R"({"prompt":"a","thinking_token_budget":0})"}) {
        const auto r = request(port, "/v1/completions", body);
        check(status_of(r) == "HTTP/1.1 200 OK", std::string("no positive budget is served: ") + body, r);
        std::lock_guard lock(g_backend.mu);
        check(g_backend.last.thinking_budget.budget() <= 0, std::string("backend sees no positive budget: ") + body);
    }
}

void test_thinking_budget_applied(int port) {
    for (const auto& c : budget_cases(64)) {
        for (const char* tail : {"}", R"(,"stream":true})"}) {
            const int before = g_backend.calls;
            const bool stream = tail[0] != '}';
            // A stream's headers go out before the backend runs: read it to the end.
            const auto r = stream ? stream_to_end(port, c.path, c.body + tail) : request(port, c.path, c.body + tail);
            const std::string label = std::string(c.what) + (stream ? " (stream:true)" : "");
            check(status_of(r) == "HTTP/1.1 200 OK" && g_backend.calls == before + 1, label + ": served", status_of(r) + " " + body_of(r));
            std::lock_guard lock(g_backend.mu);
            check(g_backend.last.thinking_budget.enabled() && g_backend.last.thinking_budget.budget() == c.budget,
                  label + ": the backend receives the budget");
        }
    }
    const auto r = request(port, "/v1/chat/completions", "{" + kUser + "}");
    std::lock_guard lock(g_backend.mu);
    check(status_of(r) == "HTTP/1.1 200 OK" && !g_backend.last.thinking_budget.enabled(),
          "no budget field: the backend's budget stays disabled");
}

} // namespace

int main() {
    const auto temp = std::filesystem::temp_directory_path() / ("xe-http-boundary-" + std::to_string(getpid()));
    std::filesystem::create_directory(temp);
    std::ofstream(temp / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{"a":0,"{":1,"}":2},"merges":[]}})";
    Tokenizer tok;
    assert(tok.load(temp.string()));
    std::filesystem::remove_all(temp);

    with_server(tok, HttpServerConfig{}, [](int port) {
        test_scalar_types(port);
        g_backend.reset();
        test_unsupported_shape_options(port);
        g_backend.reset();
        test_stop_strings(port);
        g_backend.reset();
        test_json_documents(port);
        g_backend.reset();
        test_backend_failure(port);
        g_backend.reset();
        test_sampling_ranges(port);
    });

    {
        HttpServerConfig cfg;
        cfg.default_sampling.penalty_last_n = 64;
        with_server(tok, cfg, test_penalty_window);
    }
    with_server(tok, HttpServerConfig{}, test_responses_continuation);
    {
        HttpServerConfig cfg;
        cfg.response_history.ttl = std::chrono::seconds(1);
        with_server(tok, cfg, test_responses_expiration);
    }
    {
        HttpServerConfig cfg;
        cfg.response_history.in_flight_bytes = 12 * 1024;
        with_server(tok, cfg, test_responses_admission);
    }

    {
        HttpServerConfig cfg;
        cfg.api_key = "sekret";
        with_server(tok, cfg, [](int port) { test_auth_before_body(port); });
    }

    {
        HttpServerConfig cfg;
        cfg.max_seq = 32;
        with_server(tok, cfg, [](int port) { test_stream_prevalidation(port); });
    }

    {
        HttpServerConfig cfg;
        cfg.header_timeout_seconds = 1.0;
        cfg.keep_alive_idle_seconds = 1.0;
        with_server(tok, cfg, [](int port) {
            test_idle_sockets(port);
            test_slow_phases_are_not_cut(port);
        });
    }

    {
        HttpServerConfig cfg;
        cfg.cors_origin = "https://app.example";
        with_server(tok, cfg, [](int port) { test_cors_preflight(port); });
        // No --cors-origin: no CORS header at all (the default stays closed).
        with_server(tok, HttpServerConfig{}, [](int port) {
            check(!has(preflight(port, "x-stainless-os"), "Access-Control"), "without --cors-origin a preflight carries no CORS header");
        });
    }

    {
        HttpServerConfig cfg;
        cfg.kv_pool_capacity_tokens = [] { return 8; };
        with_server(tok, cfg, [](int port) { test_pool_capacity(port); });
    }

    {
        HttpServerConfig cfg;
        cfg.default_sampling.temperature = 0.0f;
        cfg.default_sampling.top_k = 0;
        cfg.model_card_top_k = 20;
        with_server(tok, cfg, [](int port) { test_http_topk_model_card_inheritance(port); });
    }

    {
        // Byte-level vocabulary (one token per byte character) plus the NemotronH template's control tokens.
        const auto dir = std::filesystem::temp_directory_path() / ("xe-http-boundary-nh-" + std::to_string(getpid()));
        std::filesystem::create_directory(dir);
        std::string vocab, added;
        int next = 0;
        auto add_vocab = [&](const std::string& t) {
            vocab += (vocab.empty() ? "" : ",") + std::string("\"") + t + "\":" + std::to_string(next);
            return next++;
        };
        for (int b = 0; b < 256; ++b) {
            // GPT-2 bytes_to_unicode: printable Latin-1 bytes map to themselves, the rest to U+0100 + n.
            const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            static int shifted = 0;
            const int cp = keep ? b : 256 + shifted++;
            std::string u;
            if (cp < 0x80) u = std::string(1, (char)cp);
            else { u += (char)(0xC0 | (cp >> 6)); u += (char)(0x80 | (cp & 0x3F)); }
            if (u == "\"" || u == "\\") u = "\\" + u;
            add_vocab(u);
        }
        NemotronIds id{};
        for (auto [name, slot] : {std::pair<const char*, int*>{"<|im_start|>", &id.im_start}, {"<|im_end|>", &id.im_end},
                                  {"<think>", &id.think}, {"</think>", &id.think_end}}) {
            *slot = add_vocab(name);
            added += (added.empty() ? "" : ",") + std::string(R"({"id":)") + std::to_string(*slot) + R"(,"content":")" + name +
                     R"(","special":false})";
        }
        std::ofstream(dir / "tokenizer.json") << R"({"added_tokens":[)" << added << R"(],"model":{"type":"BPE","vocab":{)"
                                              << vocab << R"(},"merges":[]}})";
        Tokenizer nh;
        assert(nh.load(dir.string()));
        std::filesystem::remove_all(dir);
        HttpServerConfig cfg;
        cfg.model_family = "nemotron_h";
        cfg.thinking_budget_enforced = true; // as the NemotronH serve path in src/main.cpp
        with_server(nh, cfg, [&](int port) { test_nemotron_h(port, nh, id); });
    }

    {
        // A vocabulary with a <think> block, so a budget has something to close.
        const auto dir = std::filesystem::temp_directory_path() / ("xe-http-boundary-think-" + std::to_string(getpid()));
        std::filesystem::create_directory(dir);
        std::ofstream(dir / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{"a":0,"{":1,"}":2},"merges":[]},)"
            R"("added_tokens":[{"id":3,"content":"<think>","special":true},{"id":4,"content":"</think>","special":true}]})";
        Tokenizer think_tok;
        assert(think_tok.load(dir.string()));
        std::filesystem::remove_all(dir);
        // A serve path that does not declare budgets refuses them.
        HttpServerConfig cfg;
        cfg.model_family = "qwen3_5";
        with_server(think_tok, cfg, [](int port) {
            test_thinking_budget_refused(port, "not supported by the 'qwen3_5' serve path");
        });
        cfg.thinking_budget_enforced = true;
        with_server(think_tok, cfg, [](int port) { test_thinking_budget_applied(port); });
        // An enforcing path on a vocabulary with no reasoning block (Llama-3) refuses them too.
        cfg.model_family = "llama";
        with_server(tok, cfg, [](int port) { test_thinking_budget_refused(port, "no reasoning block"); });
    }

    {
        // Issue #98: --default-max-tokens caps requests that omit max_tokens / max_completion_tokens /
        // max_output_tokens (or pass null), while explicit client values still override and clamp to avail.
        HttpServerConfig cfg;
        cfg.max_seq = 128;
        cfg.default_max_tokens = 24;
        with_server(tok, cfg, [&](int port) {
            // 1. /v1/capabilities reports default_max_tokens.
            {
                Client c(port);
                c.send("GET /v1/capabilities HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
                const std::string r = c.response();
                check(has(status_of(r), "200"), "default-max-tokens: /v1/capabilities returns 200", status_of(r));
                check(has(body_of(r), "\"default_max_tokens\":24"),
                      "default-max-tokens: /v1/capabilities exposes default_max_tokens", body_of(r));
            }
            // 2. /v1/chat/completions omitting max_tokens uses default_max_tokens.
            {
                const std::string body = R"({"model":"stub","messages":[{"role":"user","content":"a"}]})";
                const std::string r = request(port, "/v1/chat/completions", body);
                check(has(status_of(r), "200"), "default-max-tokens: chat without max_tokens returns 200", status_of(r));
                std::lock_guard lock(g_backend.mu);
                check(g_backend.last.max_tokens == 24, "default-max-tokens: chat omitted max_tokens uses 24",
                      std::to_string(g_backend.last.max_tokens));
            }
            // 3. /v1/chat/completions with "max_tokens": null also uses default_max_tokens.
            {
                const std::string body = R"({"model":"stub","messages":[{"role":"user","content":"a"}],"max_tokens":null})";
                const std::string r = request(port, "/v1/chat/completions", body);
                check(has(status_of(r), "200"), "default-max-tokens: chat null max_tokens returns 200", status_of(r));
                std::lock_guard lock(g_backend.mu);
                check(g_backend.last.max_tokens == 24, "default-max-tokens: chat null max_tokens uses 24",
                      std::to_string(g_backend.last.max_tokens));
            }
            // 4. Explicit max_tokens and max_completion_tokens override default_max_tokens (and still clamp to avail).
            {
                const std::string body = R"({"model":"stub","messages":[{"role":"user","content":"a"}],"max_tokens":50})";
                const std::string r = request(port, "/v1/chat/completions", body);
                check(has(status_of(r), "200"), "default-max-tokens: explicit max_tokens returns 200", status_of(r));
                std::lock_guard lock(g_backend.mu);
                check(g_backend.last.max_tokens == 50, "default-max-tokens: explicit max_tokens overrides 24",
                      std::to_string(g_backend.last.max_tokens));
            }
            {
                const std::string body = R"({"model":"stub","messages":[{"role":"user","content":"a"}],"max_completion_tokens":12})";
                const std::string r = request(port, "/v1/chat/completions", body);
                check(has(status_of(r), "200"), "default-max-tokens: explicit max_completion_tokens returns 200", status_of(r));
                std::lock_guard lock(g_backend.mu);
                check(g_backend.last.max_tokens == 12, "default-max-tokens: explicit max_completion_tokens overrides 24",
                      std::to_string(g_backend.last.max_tokens));
            }
            // 5. /v1/completions and /v1/responses inherit default_max_tokens when omitted.
            {
                const std::string body = R"({"model":"stub","prompt":"a"})";
                const std::string r = request(port, "/v1/completions", body);
                check(has(status_of(r), "200"), "default-max-tokens: completions without max_tokens returns 200", status_of(r));
                std::lock_guard lock(g_backend.mu);
                check(g_backend.last.max_tokens == 24, "default-max-tokens: completions omitted max_tokens uses 24",
                      std::to_string(g_backend.last.max_tokens));
            }
            {
                const std::string body = R"({"model":"stub","input":"a"})";
                const std::string r = request(port, "/v1/responses", body);
                check(has(status_of(r), "200"), "default-max-tokens: responses without max_output_tokens returns 200", status_of(r));
                std::lock_guard lock(g_backend.mu);
                check(g_backend.last.max_tokens == 24, "default-max-tokens: responses omitted max_output_tokens uses 24",
                      std::to_string(g_backend.last.max_tokens));
            }
            // 6. When remaining context is smaller than default_max_tokens, clamp to remaining context.
            {
                const std::string prompt(120, 'a');
                const std::string body = std::string(R"({"model":"stub","prompt":")") + prompt + R"("})";
                const std::string r = request(port, "/v1/completions", body);
                check(has(status_of(r), "200"), "default-max-tokens: tight prompt clamps to avail", status_of(r));
                std::lock_guard lock(g_backend.mu);
                check(g_backend.last.max_tokens == 8, "default-max-tokens: clamped to max_seq - prompt (8)",
                      std::to_string(g_backend.last.max_tokens));
            }
        });
    }

    // Effective context budget & compaction-trigger signals (KV-pool-capped effective_max_seq, live /health
    // used/free tokens, /v1/models max_model_len, /v1/capabilities, /tokenize, /v1/messages/count_tokens,
    // X-Xe-Context-* + X-Xe-Compact-Recommended on SSE/plain/400, and Anthropic prompt_too_long on pool overflow).
    {
        HttpServerConfig cfg;
        cfg.max_seq = 128;
        cfg.kv_pool_capacity_tokens = [] { return 20; };
        cfg.kv_pool_free_tokens = [] { return 12; };
        cfg.compact_threshold = 0.75; // compact_at_tokens = floor(20 * 0.75) = 15
        with_server(tok, cfg, [](int port) {
            auto get = [&](const char* path) {
                Client c(port);
                c.send(std::string("GET ") + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
                return c.response();
            };
            const std::string models = get("/v1/models");
            check(has(models, "\"max_model_len\":20"), "models reports KV-pool-capped effective_max_seq", models);
            const std::string caps = get("/v1/capabilities");
            check(has(caps, "\"max_seq\":128") && has(caps, "\"effective_max_seq\":20") &&
                  has(caps, "\"kv_pool_capacity_tokens\":20") && has(caps, "\"compact_threshold\":0.75") &&
                  has(caps, "\"compact_at_tokens\":15"),
                  "capabilities exposes effective_max_seq and compaction threshold", caps);
            const std::string health = get("/health");
            check(has(health, "\"effective_max_seq\":20") && has(health, "\"kv_pool_capacity_tokens\":20") &&
                  has(health, "\"kv_pool_used_tokens\":8") && has(health, "\"kv_pool_free_tokens\":12") &&
                  has(health, "\"compact_at_tokens\":15"),
                  "health exposes live KV pool used/free tokens and compaction threshold", health);

            // Preflight /tokenize below vs at compaction threshold.
            const std::string tok_low = request(port, "/tokenize", R"({"prompt":"aaaaaaaaaa"})"); // 10 tokens
            check(has(tok_low, "\"count\":10") && has(tok_low, "\"max_model_len\":20") &&
                  has(tok_low, "\"remaining_tokens\":10") && has(tok_low, "\"fits\":true") &&
                  has(tok_low, "\"compact_at_tokens\":15") && has(tok_low, "\"compact_recommended\":false"),
                  "tokenize below threshold reports fits=true, compact_recommended=false", tok_low);
            const std::string tok_hi = request(port, "/tokenize", R"({"prompt":"aaaaaaaaaaaaaaaa"})"); // 16 tokens
            check(has(tok_hi, "\"count\":16") && has(tok_hi, "\"remaining_tokens\":4") &&
                  has(tok_hi, "\"fits\":true") && has(tok_hi, "\"compact_recommended\":true"),
                  "tokenize at/above threshold reports compact_recommended=true", tok_hi);

            // Preflight /v1/messages/count_tokens preserves input_tokens and adds budget fields.
            const std::string cnt = request(port, "/v1/messages/count_tokens",
                R"({"messages":[{"role":"user","content":"aaaaaaaaaaaaaaaa"}]})");
            check(has(cnt, "\"input_tokens\":") && has(cnt, "\"effective_max_seq\":20") &&
                  has(cnt, "\"compact_at_tokens\":15") && has(cnt, "\"compact_recommended\":true"),
                  "messages/count_tokens reports compaction recommendation", cnt);

            // Non-streaming completion below vs crossing threshold (prompt + completion_tokens).
            g_backend.tokens = 2;
            const std::string r_low = request(port, "/v1/completions", R"({"prompt":"aaaaa","max_tokens":2})"); // 5+2=7
            check(header_of(r_low, "X-Xe-Context-Limit") == "20" &&
                  header_of(r_low, "X-Xe-Context-Used") == "7" &&
                  header_of(r_low, "X-Xe-Context-Remaining") == "13" &&
                  header_of(r_low, "X-Xe-Context-Pressure") == "0.350" &&
                  header_of(r_low, "X-Xe-Compact-Recommended").empty(),
                  "plain response below threshold carries X-Xe-Context-* without Compact-Recommended", r_low);

            g_backend.tokens = 3;
            const std::string r_hi = request(port, "/v1/completions",
                R"({"prompt":"aaaaaaaaaaaaa","max_tokens":3})"); // 13+3=16 >= 15
            check(header_of(r_hi, "X-Xe-Context-Limit") == "20" &&
                  header_of(r_hi, "X-Xe-Context-Used") == "16" &&
                  header_of(r_hi, "X-Xe-Context-Remaining") == "4" &&
                  header_of(r_hi, "X-Xe-Compact-Recommended") == "true",
                  "plain response crossing threshold emits X-Xe-Compact-Recommended: true", r_hi);

            // Streaming SSE carries X-Xe-Context-* and X-Xe-Compact-Recommended right on the initial 200 header.
            const std::string r_sse = stream_to_end(port, "/v1/completions",
                R"({"prompt":"aaaaaaaaaaaaaaaa","max_tokens":2,"stream":true})"); // 16 >= 15
            check(status_of(r_sse) == "HTTP/1.1 200 OK" &&
                  header_of(r_sse, "X-Xe-Context-Limit") == "20" &&
                  header_of(r_sse, "X-Xe-Context-Used") == "16" &&
                  header_of(r_sse, "X-Xe-Context-Remaining") == "4" &&
                  header_of(r_sse, "X-Xe-Compact-Recommended") == "true",
                  "SSE stream emits X-Xe-Context-* and X-Xe-Compact-Recommended on initial header", r_sse);

            // Overflow on /v1/messages when pool-limited leads with Anthropic prompt_too_long AND names the KV pool.
            const std::string too_long(24, 'a');
            const std::string m400 = request(port, "/v1/messages",
                "{\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"" + too_long + "\"}]}");
            check(status_of(m400) == "HTTP/1.1 400 Bad Request" &&
                  has(m400, "prompt is too long:") && has(m400, "unified KV pool") &&
                  header_of(m400, "X-Xe-Context-Limit") == "20" &&
                  header_of(m400, "X-Xe-Context-Remaining") == "0" &&
                  header_of(m400, "X-Xe-Compact-Recommended") == "true",
                  "pool-limited /v1/messages 400 leads with prompt is too long + unified KV pool + headers", m400);
        });

        // compact_threshold = 0 disables X-Xe-Compact-Recommended on in-budget requests.
        cfg.compact_threshold = 0.0;
        with_server(tok, cfg, [](int port) {
            g_backend.tokens = 2;
            const std::string r = request(port, "/v1/completions", R"({"prompt":"aaaaaaaaaaaaaaaa","max_tokens":2})");
            check(header_of(r, "X-Xe-Context-Limit") == "20" &&
                  header_of(r, "X-Xe-Compact-Recommended").empty(),
                  "compact_threshold=0 omits X-Xe-Compact-Recommended on in-budget requests", r);
        });
    }

    if (g_failures) {
        std::fprintf(stderr, "test_http_boundary_cpu: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_http_boundary_cpu: all checks passed\n");
    return 0;
}
