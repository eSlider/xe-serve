// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free tests for the `xe-serve launcher` control plane: argument parsing, input validation, /health parsing,
// and a real loopback server that starts, probes, stops and downloads with stand-in child processes.
//
// g++ -std=c++20 -O2 -Wall -Wextra -Wuninitialized -Isrc tests/test_launcher_server_cpu.cpp src/launcher_server.cpp
//   -lpthread -o /tmp/test_launcher_server_cpu && /tmp/test_launcher_server_cpu

#include "launcher_server.hpp"

#include "json_mini.hpp"

#include <arpa/inet.h>
#include <dirent.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace xe2::launcher;

static int g_fail = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                  \
        }                                                                              \
    } while (0)

static void wait_ms(int ms) {
    pollfd none{-1, 0, 0};
    ::poll(&none, 0, ms);
}

// ---------------------------------------------------------------- tiny HTTP client

struct HttpResp {
    int code = 0;
    std::string headers;
    std::string body;
};

static HttpResp http(int port, const std::string& method, const std::string& path, const std::string& body = "",
                     const std::vector<std::string>& extra_headers = {"Content-Type: application/json"}) {
    HttpResp r;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, (sockaddr*)&sa, sizeof(sa)) != 0) {
        ::close(fd);
        return r;
    }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                      "\r\nConnection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    for (const auto& h : extra_headers) req += h + "\r\n";
    req += "\r\n" + body;
    (void)!::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
    std::string resp;
    char buf[4096];
    ssize_t n;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, (size_t)n);
    ::close(fd);
    if (resp.size() >= 12) r.code = std::atoi(resp.substr(9, 3).c_str());
    const size_t e = resp.find("\r\n\r\n");
    if (e != std::string::npos) {
        r.headers = resp.substr(0, e);
        r.body = resp.substr(e + 4);
    }
    return r;
}

static JsonVal parse(const std::string& s) {
    JsonVal v;
    if (!JsonParser::try_parse_strict(s, v)) std::fprintf(stderr, "unparseable JSON: %s\n", s.c_str());
    return v;
}

static bool pid_gone(pid_t pid) {
    // Reaped and gone: not our child any more, and no such process.
    int st = 0;
    const bool not_child = ::waitpid(pid, &st, WNOHANG) < 0 && errno == ECHILD;
    const bool no_proc = ::kill(pid, 0) != 0 && errno == ESRCH;
    return not_child && no_proc;
}

// ---------------------------------------------------------------- unit tests

static void test_parse_args() {
    {
        LauncherConfig c;
        char a0[] = "launcher";
        char* argv[] = {a0};
        CHECK(parse_launcher_args(1, argv, c) == ArgsResult::Ok);
        CHECK(c.host == "127.0.0.1" && c.port == 8080 && c.serve_port == 8000 && c.models_dir.empty() &&
              c.api_key.empty() && !c.open_browser && c.binary_path == "/proc/self/exe");
    }
    {
        LauncherConfig c;
        std::vector<std::string> a = {"launcher", "--host", "0.0.0.0", "--port=9090", "--serve-port", "8123",
                                      "--models-dir", "/srv/models", "--api-key=k3y", "--open"};
        std::vector<char*> argv;
        for (auto& s : a) argv.push_back(s.data());
        std::string err;
        CHECK(parse_launcher_args((int)argv.size(), argv.data(), c, &err) == ArgsResult::Ok);
        CHECK(c.host == "0.0.0.0" && c.port == 9090 && c.serve_port == 8123 && c.models_dir == "/srv/models" &&
              c.api_key == "k3y" && c.open_browser);
    }
    auto run = [](std::vector<std::string> a) {
        LauncherConfig c;
        std::vector<char*> argv;
        for (auto& s : a) argv.push_back(s.data());
        std::string err;
        const ArgsResult r = parse_launcher_args((int)argv.size(), argv.data(), c, &err);
        if (r == ArgsResult::Error) CHECK(!err.empty());
        return r;
    };
    CHECK(run({"launcher", "--help"}) == ArgsResult::Help);
    CHECK(run({"launcher", "-h"}) == ArgsResult::Help);
    CHECK(run({"launcher", "--bogus"}) == ArgsResult::Error);
    CHECK(run({"launcher", "serve"}) == ArgsResult::Error);
    CHECK(run({"launcher", "--port"}) == ArgsResult::Error);
    CHECK(run({"launcher", "--port", "abc"}) == ArgsResult::Error);
    CHECK(run({"launcher", "--port", "70000"}) == ArgsResult::Error);
    CHECK(run({"launcher", "--port", "-1"}) == ArgsResult::Error);
    CHECK(run({"launcher", "--port", "80x"}) == ArgsResult::Error);
    CHECK(run({"launcher", "--port", "0"}) == ArgsResult::Ok);
    CHECK(run({"launcher", "--serve-port", "0"}) == ArgsResult::Error);
    CHECK(run({"launcher", "--models-dir="}) == ArgsResult::Error);
    CHECK(run({"launcher", "--open=yes"}) == ArgsResult::Error);
    CHECK(!launcher_usage().empty());
}

static void test_validation() {
    CHECK(validate_hf_repo_id("SergiioB/Glimpse-Qwen4-35B-A3B"));
    CHECK(validate_hf_repo_id("org_1/model.v2-exl3"));
    CHECK(!validate_hf_repo_id(""));
    CHECK(!validate_hf_repo_id("noslash"));
    CHECK(!validate_hf_repo_id("a/b/c"));
    CHECK(!validate_hf_repo_id("/model"));
    CHECK(!validate_hf_repo_id("org/"));
    CHECK(!validate_hf_repo_id("org/../etc"));
    CHECK(!validate_hf_repo_id("org/a..b"));
    CHECK(!validate_hf_repo_id("-org/model"));
    CHECK(!validate_hf_repo_id("org/--include=x"));
    CHECK(!validate_hf_repo_id("org/model;rm"));
    CHECK(!validate_hf_repo_id("org/mo del"));
    CHECK(!validate_hf_repo_id("org/model$(id)"));
    CHECK(!validate_hf_repo_id(".org/model"));

    CHECK(validate_subpath_safe("/srv/models", "qwen4/exl3-4.17"));
    CHECK(validate_subpath_safe("/srv/models", "./qwen4"));
    CHECK(validate_subpath_safe("/srv/models/", "/srv/models/qwen4"));
    CHECK(validate_subpath_safe("models", "qwen4"));
    CHECK(!validate_subpath_safe("/srv/models", ""));
    CHECK(!validate_subpath_safe("", "qwen4"));
    CHECK(!validate_subpath_safe("/srv/models", "../etc"));
    CHECK(!validate_subpath_safe("/srv/models", "qwen4/../../etc"));
    CHECK(!validate_subpath_safe("/srv/models", "/etc/passwd"));
    CHECK(!validate_subpath_safe("/srv/models", "/srv/models-evil/x"));
    CHECK(!validate_subpath_safe("/srv/models", "-rf"));
    CHECK(!validate_subpath_safe("/srv/models", std::string("a\0b", 3)));
    CHECK(!validate_subpath_safe("models", "/abs"));
    CHECK(resolve_subpath("/srv/models/", "q") == "/srv/models/q");

    // A symlink inside the root that points outside it is refused.
    char tmpl[] = "/tmp/launcher_test_XXXXXX";
    const char* dir = ::mkdtemp(tmpl);
    CHECK(dir != nullptr);
    if (dir) {
        const std::string root = std::string(dir) + "/models";
        ::mkdir(root.c_str(), 0700);
        CHECK(::symlink("/etc", (root + "/escape").c_str()) == 0);
        CHECK(!validate_subpath_safe(root, "escape/sub"));
        CHECK(validate_subpath_safe(root, "fresh/sub"));
        ::unlink((root + "/escape").c_str());
        ::rmdir(root.c_str());
        ::rmdir(dir);
    }
}

static void test_health_json() {
    const HealthSnapshot a = parse_health_snapshot_json(
        "{\"status\":\"ok\",\"effective_max_seq\":262144,\"kv_pool_capacity_tokens\":300000,"
        "\"kv_pool_used_tokens\":1000,\"kv_pool_free_tokens\":299000,\"compact_at_tokens\":250000,"
        "\"active_requests\":2}");
    CHECK(a.reachable && a.effective_max_seq == 262144 && a.kv_pool_capacity_tokens == 300000 &&
          a.kv_pool_used_tokens == 1000 && a.kv_pool_free_tokens == 299000 && a.compact_at_tokens == 250000 &&
          a.active_requests == 2);
    // Today's /health reports max_seq only; free falls back to capacity - used.
    const HealthSnapshot b = parse_health_snapshot_json(
        "{\"status\":\"ok\",\"max_seq\":131072,\"kv_pool_capacity_tokens\":100,\"kv_pool_used_tokens\":40}");
    CHECK(b.reachable && b.effective_max_seq == 131072 && b.kv_pool_free_tokens == 60 && b.active_requests == 0);
    CHECK(!parse_health_snapshot_json("").reachable);
    CHECK(!parse_health_snapshot_json("not json").reachable);
    CHECK(!parse_health_snapshot_json("[1,2]").reachable);
    CHECK(!parse_health_snapshot_json("{\"a\":1} trailing").reachable);
    CHECK(parse_health_snapshot_json("{\"max_seq\":1e30}").effective_max_seq == 2147483647);
}

// ---------------------------------------------------------------- fake /health endpoint

struct FakeHealth {
    int fd = -1;
    int port = 0;
    std::atomic<bool> stop{false};
    std::thread th;
    void start() {
        fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        ::bind(fd, (sockaddr*)&sa, sizeof(sa));
        ::listen(fd, 8);
        socklen_t len = sizeof(sa);
        ::getsockname(fd, (sockaddr*)&sa, &len);
        port = ntohs(sa.sin_port);
        th = std::thread([this] {
            while (!stop.load()) {
                pollfd p{fd, POLLIN, 0};
                if (::poll(&p, 1, 50) != 1) continue;
                const int c = ::accept(fd, nullptr, nullptr);
                if (c < 0) continue;
                char buf[2048];
                (void)!::recv(c, buf, sizeof(buf), 0);
                const std::string body = "{\"status\":\"ok\",\"max_seq\":65536,\"active_requests\":1}";
                const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                (void)!::send(c, resp.data(), resp.size(), MSG_NOSIGNAL);
                ::close(c);
            }
        });
    }
    ~FakeHealth() {
        stop = true;
        if (th.joinable()) th.join();
        if (fd >= 0) ::close(fd);
    }
};

// ---------------------------------------------------------------- loopback server

static int open_fd_count() {
    int n = 0;
    if (DIR* d = ::opendir("/proc/self/fd")) {
        while (::readdir(d)) ++n;
        ::closedir(d);
    }
    return n;
}

static void run_loopback_server() {
    FakeHealth health;
    health.start();

    char tmpl[] = "/tmp/launcher_srv_XXXXXX";
    const std::string tmp = ::mkdtemp(tmpl);
    const std::string models = tmp + "/models";
    const std::string bin = tmp + "/bin";
    ::mkdir(models.c_str(), 0700);
    ::mkdir(bin.c_str(), 0700);
    // Stand-in for `hf`: prints its argv and either succeeds or sleeps until cancelled.
    {
        std::ofstream f(bin + "/hf");
        f << "#!/bin/sh\necho \"fake-hf $*\"\ncase \"$2\" in slow/*) exec sleep 30;; esac\nexit 0\n";
    }
    ::chmod((bin + "/hf").c_str(), 0700);
    const std::string old_path = std::getenv("PATH") ? std::getenv("PATH") : "";
    ::setenv("PATH", (bin + ":" + old_path).c_str(), 1);

    LauncherConfig cfg;
    cfg.port = 0;
    cfg.serve_port = health.port;
    cfg.models_dir = models;
    cfg.binary_path = "/bin/sleep";

    LauncherCallbacks cb;
    cb.ui_html = [] { return std::string("<!doctype html><title>launcher test</title>"); };
    std::string seen_overrides;
    cb.resolve_start = [&](const std::string& id, const std::string& ov) {
        if (id != "sleep") throw std::runtime_error("unknown recipe: " + id);
        seen_overrides = ov;
        LauncherCallbacks::StartSpec s;
        s.recipe_id = id;
        s.serve_argv = {"30"};
        s.port = 0; // -> cfg.serve_port
        return s;
    };
    cb.resolve_downloads = [](const std::string& id, const std::string& part) {
        LauncherCallbacks::DownloadSpec d;
        d.recipe_id = id;
        d.part_id = part;
        d.target_dir = "qwen4";
        if (id == "ok") d.repo = "org/model";
        else if (id == "slow") d.repo = "slow/model";
        else if (id == "badrepo") d.repo = "org/../x";
        else if (id == "traverse") { d.repo = "org/model"; d.target_dir = "../../etc"; }
        else if (id == "badpat") { d.repo = "org/model"; d.include = {"--token=x"}; }
        else throw std::runtime_error("unknown recipe");
        return std::vector<LauncherCallbacks::DownloadSpec>{d};
    };

    LauncherServer srv(cfg, cb);
    std::string err;
    CHECK(srv.listen(&err));
    const int port = srv.bound_port();
    CHECK(port > 0);
    std::thread loop([&] { srv.serve(); });

    // UI
    HttpResp r = http(port, "GET", "/");
    CHECK(r.code == 200);
    CHECK(r.headers.find("text/html; charset=utf-8") != std::string::npos);
    CHECK(r.headers.find("Cache-Control: no-store") != std::string::npos);
    CHECK(r.body.find("launcher test") != std::string::npos);
    CHECK(http(port, "GET", "/index.html").code == 200);
    CHECK(http(port, "GET", "/nope").code == 404);
    CHECK(http(port, "GET", "/api/nope").code == 404);
    CHECK(http(port, "POST", "/api/state", "{}").code == 405);

    // State while stopped: the fake /health answers, the server itself is stopped.
    r = http(port, "GET", "/api/state");
    CHECK(r.code == 200);
    CHECK(r.headers.find("application/json") != std::string::npos);
    JsonVal st = parse(r.body);
    CHECK(st.has("server") && st.at("server").at("status").str == "stopped");
    CHECK(st.at("server").at("health").at("reachable").b);
    CHECK(st.at("server").at("health").at("effective_max_seq").i64 == 65536);
    CHECK(st.at("download").at("status").str == "idle");

    // Bad input
    CHECK(http(port, "POST", "/api/start", "{not json").code == 400);
    CHECK(http(port, "POST", "/api/start", "[]").code == 400);
    CHECK(http(port, "POST", "/api/start", "{\"recipe_id\":\"\"}").code == 400);
    CHECK(http(port, "POST", "/api/start", "{\"recipe_id\":\"x\",\"overrides\":3}").code == 400);
    CHECK(http(port, "POST", "/api/start", "{\"recipe_id\":\"unknown\"}").code == 400);
    CHECK(http(port, "POST", "/api/start", "{\"recipe_id\":\"sleep\"}", {"Content-Type: text/plain"}).code == 415);
    CHECK(http(port, "POST", "/api/start", "{\"recipe_id\":\"sleep\"}",
               {"Content-Type: application/json", "Origin: http://evil.example"}).code == 403);

    // Start /bin/sleep 30
    r = http(port, "POST", "/api/start", "{\"recipe_id\":\"sleep\",\"overrides\":{\"max_seq\":4096}}");
    CHECK(r.code == 200);
    JsonVal sr = parse(r.body);
    CHECK(sr.has("ok") && sr.at("ok").b);
    const pid_t pid = sr.has("pid") ? (pid_t)sr.at("pid").i64 : 0;
    CHECK(pid > 0);
    CHECK(sr.has("cmd") && sr.at("cmd").str == "/bin/sleep 30");
    CHECK(seen_overrides == "{\"max_seq\":4096}");
    CHECK(pid > 0 && ::kill(pid, 0) == 0);
    CHECK(pid > 0 && ::getpgid(pid) == pid);

    r = http(port, "GET", "/api/state");
    st = parse(r.body);
    CHECK(st.at("server").at("status").str == "running"); // child alive + /health reachable
    CHECK(st.at("server").at("pid").i64 == pid);
    CHECK(st.at("server").at("port").i64 == health.port);
    CHECK(st.at("server").at("recipe_id").str == "sleep");
    CHECK(http(port, "POST", "/api/start", "{\"recipe_id\":\"sleep\"}").code == 409);

    // Stop: reaped, no zombie.
    r = http(port, "POST", "/api/stop", "");
    CHECK(r.code == 200 && r.body == "{\"ok\":true}");
    CHECK(pid > 0 && pid_gone(pid));
    st = parse(http(port, "GET", "/api/state").body);
    CHECK(st.at("server").at("status").str == "stopped" && st.at("server").at("pid").i64 == 0);
    CHECK(http(port, "POST", "/api/stop", "").code == 200); // idempotent

    // A child that exits non-zero on its own is reported as an error.
    r = http(port, "POST", "/api/start", "{\"recipe_id\":\"sleep\"}");
    CHECK(r.code == 200);
    const pid_t pid2 = (pid_t)parse(r.body).at("pid").i64;
    ::kill(pid2, SIGKILL);
    siginfo_t si{};
    CHECK(::waitid(P_PID, (id_t)pid2, &si, WEXITED | WNOWAIT) == 0); // wait for the exit, leave the reap to the launcher
    st = parse(http(port, "GET", "/api/state").body);
    CHECK(st.at("server").at("status").str == "error");
    CHECK(st.at("server").at("last_error").str.find("signal 9") != std::string::npos);
    CHECK(pid_gone(pid2));

    // Downloads: validation
    CHECK(http(port, "POST", "/api/download", "{\"recipe_id\":\"badrepo\"}").code == 400);
    CHECK(http(port, "POST", "/api/download", "{\"recipe_id\":\"traverse\"}").code == 400);
    CHECK(http(port, "POST", "/api/download", "{\"recipe_id\":\"badpat\"}").code == 400);
    CHECK(http(port, "POST", "/api/download", "{\"recipe_id\":\"nope\"}").code == 400);
    CHECK(http(port, "POST", "/api/download/cancel", "").code == 409);

    // Download: success through the fake `hf`
    r = http(port, "POST", "/api/download", "{\"recipe_id\":\"ok\",\"part_id\":\"main\"}");
    CHECK(r.code == 200);
    std::string dstatus;
    for (int i = 0; i < 200; ++i) {
        st = parse(http(port, "GET", "/api/state").body);
        dstatus = st.at("download").at("status").str;
        if (dstatus != "running") break;
        wait_ms(10);
    }
    CHECK(dstatus == "done");
    bool saw_args = false;
    for (const auto& l : st.at("download").at("logs").arr)
        if (l.str == "fake-hf download org/model --local-dir " + models + "/qwen4") saw_args = true;
    CHECK(saw_args);
    CHECK(st.at("download").at("repo").str == "org/model");
    CHECK(st.at("download").at("part_id").str == "main");

    // Download: cancel a slow one
    r = http(port, "POST", "/api/download", "{\"recipe_id\":\"slow\"}");
    CHECK(r.code == 200);
    CHECK(http(port, "POST", "/api/download", "{\"recipe_id\":\"slow\"}").code == 409);
    wait_ms(100);
    CHECK(http(port, "POST", "/api/download/cancel", "").code == 200);
    for (int i = 0; i < 200; ++i) {
        st = parse(http(port, "GET", "/api/state").body);
        if (st.at("download").at("status").str == "cancelled") break;
        wait_ms(10);
    }
    CHECK(st.at("download").at("status").str == "cancelled");

    // Auth: a second server with an API key.
    {
        LauncherConfig acfg = cfg;
        acfg.api_key = "s3cret";
        acfg.serve_port = 1; // nothing listens there
        LauncherServer asrv(acfg, LauncherCallbacks{});
        CHECK(asrv.listen(&err));
        std::thread aloop([&] { asrv.serve(); });
        const int ap = asrv.bound_port();
        HttpResp ar = http(ap, "GET", "/api/state");
        CHECK(ar.code == 401);
        CHECK(ar.headers.find("WWW-Authenticate: Bearer") != std::string::npos);
        CHECK(http(ap, "GET", "/api/state", "", {"Authorization: Bearer wrong"}).code == 401);
        CHECK(http(ap, "GET", "/api/state", "", {"Authorization: Bearer s3cre"}).code == 401);
        CHECK(http(ap, "GET", "/api/state", "", {"Authorization: Bearer s3cret"}).code == 200);
        CHECK(http(ap, "GET", "/api/state", "", {"x-api-key: s3cret"}).code == 200);
        CHECK(http(ap, "GET", "/", "", {}).code == 200); // the UI page itself is public
        CHECK(http(ap, "POST", "/api/start", "{\"recipe_id\":\"x\"}",
                   {"Authorization: Bearer s3cret", "Content-Type: application/json"}).code == 500); // no resolver
        asrv.request_stop();
        aloop.join();
    }

    // Oversized request and DNS-rebinding Host.
    CHECK(http(port, "POST", "/api/start", std::string(70 * 1024, 'x')).code == 413);
    {   // DNS rebinding: a non-loopback Host on a loopback-bound launcher.
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons((uint16_t)port);
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        CHECK(::connect(fd, (sockaddr*)&sa, sizeof(sa)) == 0);
        const std::string req = "GET /api/state HTTP/1.1\r\nHost: rebind.example:8080\r\nConnection: close\r\n\r\n";
        (void)!::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
        char buf[256] = {};
        const ssize_t n = ::recv(fd, buf, sizeof(buf) - 1, 0);
        CHECK(n > 12 && std::strncmp(buf + 9, "403", 3) == 0);
        ::close(fd);
    }

    // Shutdown with a running child: request_stop() must kill and reap it.
    r = http(port, "POST", "/api/start", "{\"recipe_id\":\"sleep\"}");
    CHECK(r.code == 200);
    const pid_t pid3 = (pid_t)parse(r.body).at("pid").i64;
    srv.request_stop();
    loop.join();
    CHECK(pid_gone(pid3));

    ::setenv("PATH", old_path.c_str(), 1);
    ::unlink((bin + "/hf").c_str());
    ::rmdir(bin.c_str());
    ::rmdir((models + "/qwen4").c_str());
    ::rmdir(models.c_str());
    ::rmdir(tmp.c_str());
}

static void test_loopback_server() {
    const int fds_before = open_fd_count();
    run_loopback_server();
    CHECK(open_fd_count() == fds_before); // no leaked sockets or pipes
}

int main() {
    test_parse_args();
    test_validation();
    test_health_json();
    test_loopback_server();
    if (g_fail) {
        std::fprintf(stderr, "test_launcher_server_cpu: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_launcher_server_cpu: all checks passed\n");
    return 0;
}
