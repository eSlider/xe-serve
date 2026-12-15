// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// `xe-serve launcher`: a zero-dependency local control plane. It serves the launcher web UI, starts and stops one
// managed `xe-serve serve` child, probes its /health, and runs Hugging Face downloads in the background.
//
// The catalog (recipes, download parts) and the UI asset stay outside this module: they reach it only through
// LauncherCallbacks, so this file compiles and tests on its own.
//
// Process hygiene: children start with fork() + execv() (never a shell), each in its own process group, with
// stdout+stderr captured into a 250-line ring. Every child is reaped by pid; nothing calls waitpid(-1).
#pragma once

#include <sys/types.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace xe2::launcher {

// What the managed server's GET /health reported on the last probe. `reachable` is false when the probe failed
// (refused, timed out, non-200, or a body that is not a JSON object).
struct HealthSnapshot {
    bool reachable = false;
    int effective_max_seq = 0;
    int kv_pool_capacity_tokens = 0;
    int kv_pool_used_tokens = 0;
    int kv_pool_free_tokens = 0;
    int compact_at_tokens = 0;
    int active_requests = 0;
};

struct ServerRuntimeState {
    std::string status = "stopped"; // stopped | starting | running | error
    std::string recipe_id;
    pid_t pid = 0;
    int port = 8000;
    std::string host = "127.0.0.1";
    int64_t started_at_s = 0;
    std::string cmd;
    std::string last_error;
    HealthSnapshot health;
    std::vector<std::string> logs;
};

struct DownloadRuntimeState {
    std::string status = "idle"; // idle | running | done | error | cancelled
    std::string recipe_id;
    std::string part_id;
    std::string repo;
    std::string target_dir;
    std::string last_error;
    std::vector<std::string> logs;
};

struct LauncherCallbacks {
    // The `serve` command to run. serve_argv excludes argv[0]; the server runs LauncherConfig::binary_path.
    // port <= 0 means LauncherConfig::serve_port. display_cmd empty means "built from binary_path + serve_argv".
    struct StartSpec {
        std::string recipe_id;
        std::vector<std::string> serve_argv;
        int port = 8000;
        std::string host = "127.0.0.1";
        std::string display_cmd;
    };
    // One `hf download` call. target_dir is relative to LauncherConfig::models_dir (or an absolute path inside it).
    struct DownloadSpec {
        std::string recipe_id;
        std::string part_id;
        std::string repo;
        std::string revision;
        std::vector<std::string> include;
        std::vector<std::string> exclude;
        std::string target_dir;
    };

    // Body of GET /. Empty function: a minimal placeholder page.
    std::function<std::string()> ui_html;
    // Body of GET /api/state. Empty function: default_state_json().
    std::function<std::string(const ServerRuntimeState&, const DownloadRuntimeState&)> build_state_json;
    // Throw std::exception to reject a request (unknown recipe, bad override): the message becomes a 400.
    std::function<StartSpec(const std::string& recipe_id, const std::string& overrides_json)> resolve_start;
    // part_id empty: every part of the recipe. Throw std::exception to reject (400).
    std::function<std::vector<DownloadSpec>(const std::string& recipe_id, const std::string& part_id)>
        resolve_downloads;
};

struct LauncherConfig {
    std::string host = "127.0.0.1";
    int port = 8080; // 0 binds an ephemeral port; read it back with LauncherServer::bound_port()
    int serve_port = 8000;
    std::string models_dir;
    std::string binary_path = "/proc/self/exe";
    std::string api_key;
    bool open_browser = false;
};

enum class ArgsResult { Ok, Help, Error };

// Parses argv[1..argc) (argv[0] is the subcommand name and is skipped). Accepts `--flag value` and `--flag=value`
// for --host, --port, --serve-port, --models-dir, --api-key; plus --open and -h/--help. Unknown flags, missing
// values and out-of-range ports return Error with a message in *error.
ArgsResult parse_launcher_args(int argc, char** argv, LauncherConfig& cfg, std::string* error = nullptr);
std::string launcher_usage();

// `owner/name`, each part [A-Za-z0-9._-]+, no "..", no leading '-' or '.', at most 96 chars per part.
bool validate_hf_repo_id(const std::string& repo);
// True when `target` (relative to `root`, or absolute) names `root` itself or a path below it. Rejects empty
// strings, NUL bytes, ".." components, components that start with '-', and existing symlinks that escape `root`.
bool validate_subpath_safe(const std::string& root, const std::string& target);
// Lexical join used for --local-dir: target if absolute, else root + "/" + target.
std::string resolve_subpath(const std::string& root, const std::string& target);

// Parses a /health body. reachable = the body is a JSON object. effective_max_seq falls back to "max_seq";
// kv_pool_free_tokens falls back to capacity - used.
HealthSnapshot parse_health_snapshot_json(const std::string& json);

// JSON object fragments for a state body; build_state_json callbacks can embed them.
std::string server_state_json(const ServerRuntimeState& s);
std::string download_state_json(const DownloadRuntimeState& d);
std::string default_state_json(const ServerRuntimeState& s, const DownloadRuntimeState& d); // {"server":..,"download":..}

class LauncherServer {
public:
    LauncherServer(LauncherConfig cfg, LauncherCallbacks cb);
    ~LauncherServer(); // request_stop() + full child/thread cleanup
    LauncherServer(const LauncherServer&) = delete;
    LauncherServer& operator=(const LauncherServer&) = delete;

    // Binds and listens. Returns false with *error on failure.
    bool listen(std::string* error = nullptr);
    int bound_port() const { return bound_port_; }
    // Accept loop; returns after request_stop(), once every child is stopped and every thread is joined.
    void serve();
    // Thread-safe, async-signal-unsafe. Makes serve() return within ~250 ms.
    void request_stop() { stop_.store(true); }

    // Current state with the child refreshed (waitpid WNOHANG) and /health probed. Thread-safe.
    ServerRuntimeState server_state();
    DownloadRuntimeState download_state();

private:
    struct Response {
        int code = 200;
        std::string content_type = "application/json";
        std::string body;
        bool www_auth = false;
    };
    struct Request;

    void handle_connection(int fd);
    Response route(const Request& req);
    Response handle_start(const std::string& body);
    Response handle_stop();
    Response handle_download(const std::string& body);
    Response handle_download_cancel();

    void refresh_child_locked(); // needs srv_mu_
    void stop_child();
    void join_server_reader();
    void cancel_download_and_join();
    void shutdown_all();
    void download_worker(std::string tool, std::vector<LauncherCallbacks::DownloadSpec> specs);
    void open_browser_async(const std::string& url);

    LauncherConfig cfg_;
    LauncherCallbacks cb_;
    int listen_fd_ = -1;
    int bound_port_ = 0;
    std::atomic<bool> stop_{false};
    std::mutex shutdown_mu_;
    bool shut_down_ = false;

    std::mutex srv_mu_;
    ServerRuntimeState srv_;
    std::deque<std::string> srv_logs_;
    std::thread srv_reader_;

    std::mutex dl_mu_;
    DownloadRuntimeState dl_;
    std::deque<std::string> dl_logs_;
    pid_t dl_pid_ = 0;
    bool dl_cancel_ = false;
    std::thread dl_thread_;

    std::thread browser_thread_;
};

} // namespace xe2::launcher
