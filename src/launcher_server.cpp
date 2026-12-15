// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "launcher_server.hpp"

#include "json_mini.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <stdexcept>

namespace xe2::launcher {
namespace {

constexpr size_t kMaxRequestBytes = 64 * 1024;
constexpr size_t kLogLines = 250;
constexpr size_t kMaxLineBytes = 4096;
constexpr int kHealthTimeoutMs = 300;
constexpr int kStopGraceMs = 4000;

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

void push_line(std::deque<std::string>& ring, std::string line) {
    if (line.size() > kMaxLineBytes) line.resize(kMaxLineBytes);
    ring.push_back(std::move(line));
    while (ring.size() > kLogLines) ring.pop_front();
}

bool send_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

std::string err_json(const std::string& msg) { return "{\"ok\":false,\"error\":" + json_escape(msg) + "}"; }

// Display only: the child never runs through a shell.
std::string shell_quote(const std::string& a) {
    const bool safe = !a.empty() && std::all_of(a.begin(), a.end(), [](char c) {
        return std::isalnum((unsigned char)c) || std::strchr("-_./=:,+@%", c) != nullptr;
    });
    if (safe) return a;
    std::string out = "'";
    for (char c : a) out += (c == '\'') ? std::string("'\\''") : std::string(1, c);
    return out + "'";
}

std::string join_display(const std::vector<std::string>& argv) {
    std::string out;
    for (const auto& a : argv) {
        if (!out.empty()) out += ' ';
        out += shell_quote(a);
    }
    return out;
}

bool parse_port(const std::string& s, int lo, int& out) {
    if (s.empty() || s.size() > 5) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    const int v = std::atoi(s.c_str());
    if (v < lo || v > 65535) return false;
    out = v;
    return true;
}

bool is_loopback_name(const std::string& h) {
    return h == "localhost" || h == "::1" || h == "[::1]" || h.rfind("127.", 0) == 0;
}

// "host:port" / "[v6]:port" / "host" -> host (brackets kept off).
std::string authority_host(const std::string& authority) {
    if (!authority.empty() && authority[0] == '[') {
        const size_t e = authority.find(']');
        return e == std::string::npos ? authority : authority.substr(1, e - 1);
    }
    const size_t c = authority.find(':');
    return lower(c == std::string::npos ? authority : authority.substr(0, c));
}

bool constant_time_equal(const std::string& a, const std::string& b) {
    const size_t n = std::max(a.size(), b.size());
    unsigned diff = (unsigned)(a.size() ^ b.size());
    for (size_t i = 0; i < n; ++i) {
        const unsigned char x = i < a.size() ? (unsigned char)a[i] : 0;
        const unsigned char y = i < b.size() ? (unsigned char)b[i] : 0;
        diff |= (unsigned)(x ^ y);
    }
    return diff == 0;
}

std::string find_in_path(const std::string& name) {
    const char* path = std::getenv("PATH");
    if (!path) return {};
    std::string p(path);
    size_t start = 0;
    while (start <= p.size()) {
        size_t end = p.find(':', start);
        if (end == std::string::npos) end = p.size();
        std::string dir = p.substr(start, end - start);
        if (dir.empty()) dir = ".";
        const std::string cand = dir + "/" + name;
        struct stat st {};
        if (::stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(cand.c_str(), X_OK) == 0) return cand;
        start = end + 1;
    }
    return {};
}

// fork() + execv() with stdin=/dev/null and stdout+stderr on a pipe; the child leads its own process group.
// Everything the child touches is prepared before fork(): between fork and exec only async-signal-safe calls run.
bool spawn_captured(const std::string& path, const std::vector<std::string>& argv, pid_t& pid_out, int& out_fd,
                    std::string& error) {
    std::vector<char*> cargv;
    cargv.reserve(argv.size() + 1);
    for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
    cargv.push_back(nullptr);

    const int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (devnull < 0) { error = std::string("open /dev/null: ") + std::strerror(errno); return false; }
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) {
        error = std::string("pipe2: ") + std::strerror(errno);
        ::close(devnull);
        return false;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        error = std::string("fork: ") + std::strerror(errno);
        ::close(devnull); ::close(fds[0]); ::close(fds[1]);
        return false;
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        sigset_t all;
        sigemptyset(&all);
        ::sigprocmask(SIG_SETMASK, &all, nullptr);
        ::signal(SIGPIPE, SIG_DFL);
        ::dup2(devnull, 0);
        ::dup2(fds[1], 1);
        ::dup2(fds[1], 2);
        ::execv(path.c_str(), cargv.data());
        static const char msg[] = "launcher: execv failed\n";
        const ssize_t ignored = ::write(2, msg, sizeof(msg) - 1);
        (void)ignored;
        ::_exit(127);
    }
    ::setpgid(pid, pid); // closes the race with the child's own setpgid; EACCES after exec is fine
    ::close(devnull);
    ::close(fds[1]);
    pid_out = pid;
    out_fd = fds[0];
    return true;
}

// Reads fd to EOF, calling on_line for each '\n'- or '\r'-terminated non-empty line (progress bars use '\r').
template <class F> void read_lines(int fd, F&& on_line) {
    std::string cur;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        for (ssize_t i = 0; i < n; ++i) {
            const char c = buf[i];
            if (c == '\n' || c == '\r') {
                if (!cur.empty()) on_line(std::move(cur));
                cur.clear();
            } else if (cur.size() < kMaxLineBytes) {
                cur.push_back(c);
            }
        }
    }
    if (!cur.empty()) on_line(std::move(cur));
}

std::string describe_exit(int st) {
    if (WIFEXITED(st)) return "exited with code " + std::to_string(WEXITSTATUS(st));
    if (WIFSIGNALED(st)) return "killed by signal " + std::to_string(WTERMSIG(st));
    return "ended";
}

int clamp_int(const JsonVal& v) {
    if (v.type != JsonVal::Number) return 0;
    const double d = v.is_int ? (double)v.i64 : v.num;
    if (!(d > (double)INT_MIN)) return d < 0 ? INT_MIN : 0;
    if (d > (double)INT_MAX) return INT_MAX;
    return (int)d;
}

// GET http://127.0.0.1:<port>/health with one overall deadline.
HealthSnapshot probe_health(int port) {
    HealthSnapshot none;
    if (port <= 0 || port > 65535) return none;
    const int64_t deadline = now_ms() + kHealthTimeoutMs;
    auto remaining = [&] { return (int)std::max<int64_t>(0, deadline - now_ms()); };

    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) return none;
    struct FdGuard { int fd; ~FdGuard() { ::close(fd); } } guard{fd};
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, (sockaddr*)&sa, sizeof(sa)) != 0) {
        if (errno != EINPROGRESS) return none;
        pollfd p{fd, POLLOUT, 0};
        if (::poll(&p, 1, remaining()) != 1) return none;
        int soerr = 0;
        socklen_t len = sizeof(soerr);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &len) != 0 || soerr != 0) return none;
    }
    const std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                            "\r\nConnection: close\r\nAccept: application/json\r\n\r\n";
    size_t off = 0;
    while (off < req.size()) {
        pollfd p{fd, POLLOUT, 0};
        if (::poll(&p, 1, remaining()) != 1) return none;
        const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        if (n < 0 && (errno == EAGAIN || errno == EINTR)) continue;
        if (n <= 0) return none;
        off += (size_t)n;
    }
    std::string resp;
    char buf[4096];
    while (resp.size() < kMaxRequestBytes) {
        pollfd p{fd, POLLIN, 0};
        if (::poll(&p, 1, remaining()) != 1) return none;
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0 && (errno == EAGAIN || errno == EINTR)) continue;
        if (n < 0) return none;
        if (n == 0) break;
        resp.append(buf, (size_t)n);
    }
    if (resp.rfind("HTTP/1.", 0) != 0 || resp.size() < 12 || resp.compare(9, 3, "200") != 0) return none;
    const size_t hdr_end = resp.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return none;
    // The serve endpoint answers with Content-Length and closes; chunked bodies are not expected here.
    return parse_health_snapshot_json(resp.substr(hdr_end + 4));
}

} // namespace

// ---------------------------------------------------------------- argument parsing & validation

std::string launcher_usage() {
    return "Usage: xe-serve launcher [options]\n"
           "  --host <addr>        Control-plane bind address (default 127.0.0.1)\n"
           "  --port <n>           Control-plane port, 0 = ephemeral (default 8080)\n"
           "  --serve-port <n>     Port of the managed `xe-serve serve` (default 8000)\n"
           "  --models-dir <dir>   Root directory for model downloads (required for downloads)\n"
           "  --api-key <key>      Require `Authorization: Bearer <key>` on /api/*\n"
           "  --open               Open the UI in the default browser\n"
           "  -h, --help           Show this help\n";
}

ArgsResult parse_launcher_args(int argc, char** argv, LauncherConfig& cfg, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return ArgsResult::Error;
    };
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i] ? argv[i] : "";
        std::string value;
        bool has_inline = false;
        if (arg.rfind("--", 0) == 0) {
            const size_t eq = arg.find('=');
            if (eq != std::string::npos) {
                value = arg.substr(eq + 1);
                arg = arg.substr(0, eq);
                has_inline = true;
            }
        }
        if (arg == "-h" || arg == "--help") {
            if (has_inline) return fail("--help takes no value");
            return ArgsResult::Help;
        }
        if (arg == "--open") {
            if (has_inline) return fail("--open takes no value");
            cfg.open_browser = true;
            continue;
        }
        const bool takes_value =
            arg == "--host" || arg == "--port" || arg == "--serve-port" || arg == "--models-dir" || arg == "--api-key";
        if (!takes_value) return fail("unknown launcher option: " + arg);
        if (!has_inline) {
            if (i + 1 >= argc || !argv[i + 1]) return fail(arg + " requires a value");
            value = argv[++i];
        }
        if (value.empty()) return fail(arg + " requires a non-empty value");
        if (arg == "--host") {
            cfg.host = value;
        } else if (arg == "--port") {
            if (!parse_port(value, 0, cfg.port)) return fail("--port must be an integer in 0..65535, got '" + value + "'");
        } else if (arg == "--serve-port") {
            if (!parse_port(value, 1, cfg.serve_port))
                return fail("--serve-port must be an integer in 1..65535, got '" + value + "'");
        } else if (arg == "--models-dir") {
            cfg.models_dir = value;
        } else {
            cfg.api_key = value;
        }
    }
    return ArgsResult::Ok;
}

bool validate_hf_repo_id(const std::string& repo) {
    const size_t slash = repo.find('/');
    if (slash == std::string::npos || repo.find('/', slash + 1) != std::string::npos) return false;
    if (repo.find("..") != std::string::npos) return false;
    for (const std::string& part : {repo.substr(0, slash), repo.substr(slash + 1)}) {
        if (part.empty() || part.size() > 96 || part[0] == '-' || part[0] == '.') return false;
        for (char c : part)
            if (!std::isalnum((unsigned char)c) && c != '.' && c != '_' && c != '-') return false;
    }
    return true;
}

namespace {
// Splits on '/', drops "" and "."; returns false on "..", a NUL byte, or a component starting with '-'.
bool lexical_components(const std::string& p, std::vector<std::string>& out) {
    if (p.find('\0') != std::string::npos) return false;
    size_t start = 0;
    while (start <= p.size()) {
        size_t end = p.find('/', start);
        if (end == std::string::npos) end = p.size();
        const std::string c = p.substr(start, end - start);
        if (c == "..") return false;
        if (!c.empty() && c[0] == '-') return false;
        if (!c.empty() && c != ".") out.push_back(c);
        start = end + 1;
    }
    return true;
}
} // namespace

std::string resolve_subpath(const std::string& root, const std::string& target) {
    if (!target.empty() && target[0] == '/') return target;
    std::string r = root;
    while (r.size() > 1 && r.back() == '/') r.pop_back();
    return r + "/" + target;
}

bool validate_subpath_safe(const std::string& root, const std::string& target) {
    if (root.empty() || target.empty()) return false;
    if (root.find('\0') != std::string::npos) return false;
    std::vector<std::string> root_c, root_check, full_c;
    // The root is trusted operator input but must still be lexically normal for the prefix test below.
    if (!lexical_components(root, root_c)) return false;
    const bool root_abs = root[0] == '/';
    if (target[0] == '/' && !root_abs) return false;
    if (!lexical_components(resolve_subpath(root, target), full_c)) return false;
    if (full_c.size() < root_c.size() || !std::equal(root_c.begin(), root_c.end(), full_c.begin())) return false;

    // Existing symlinks must not lead out: compare the real path of the deepest existing ancestor.
    char real_root[PATH_MAX];
    if (::realpath(root.c_str(), real_root) == nullptr) return true; // nothing exists yet: lexical check is all
    std::string probe = resolve_subpath(root, target);
    char real_probe[PATH_MAX];
    while (::realpath(probe.c_str(), real_probe) == nullptr) {
        const size_t s = probe.find_last_of('/');
        if (s == std::string::npos || s == 0) return false;
        probe.resize(s);
    }
    const std::string rr(real_root), rp(real_probe);
    if (rp == rr) return true;
    const std::string prefix = rr == "/" ? rr : rr + "/";
    return rp.rfind(prefix, 0) == 0;
}

HealthSnapshot parse_health_snapshot_json(const std::string& json) {
    HealthSnapshot h;
    JsonVal v;
    if (!JsonParser::try_parse_strict(json, v) || v.type != JsonVal::Object) return h;
    h.reachable = true;
    auto get = [&](const char* k) { return v.has(k) ? clamp_int(v.at(k)) : 0; };
    h.effective_max_seq = v.has("effective_max_seq") ? get("effective_max_seq") : get("max_seq");
    h.kv_pool_capacity_tokens = get("kv_pool_capacity_tokens");
    h.kv_pool_used_tokens = get("kv_pool_used_tokens");
    h.kv_pool_free_tokens = v.has("kv_pool_free_tokens")
                                ? get("kv_pool_free_tokens")
                                : std::max(0, h.kv_pool_capacity_tokens - h.kv_pool_used_tokens);
    h.compact_at_tokens = get("compact_at_tokens");
    h.active_requests = get("active_requests");
    return h;
}

// ---------------------------------------------------------------- state JSON

namespace {
std::string logs_json(const std::vector<std::string>& logs) {
    std::string out = "[";
    for (size_t i = 0; i < logs.size(); ++i) {
        if (i) out += ',';
        out += json_escape(logs[i]);
    }
    return out + "]";
}
} // namespace

std::string server_state_json(const ServerRuntimeState& s) {
    const HealthSnapshot& h = s.health;
    const int64_t uptime = s.started_at_s > 0 && s.pid > 0 ? std::max<int64_t>(0, (int64_t)std::time(nullptr) - s.started_at_s) : 0;
    return "{\"status\":" + json_escape(s.status) + ",\"recipe_id\":" + json_escape(s.recipe_id) +
           ",\"pid\":" + std::to_string((long long)s.pid) + ",\"port\":" + std::to_string(s.port) +
           ",\"host\":" + json_escape(s.host) + ",\"started_at_s\":" + std::to_string(s.started_at_s) +
           ",\"uptime_s\":" + std::to_string(uptime) + ",\"cmd\":" + json_escape(s.cmd) +
           ",\"last_error\":" + json_escape(s.last_error) + ",\"health\":{\"reachable\":" +
           (h.reachable ? "true" : "false") + ",\"effective_max_seq\":" + std::to_string(h.effective_max_seq) +
           ",\"kv_pool_capacity_tokens\":" + std::to_string(h.kv_pool_capacity_tokens) +
           ",\"kv_pool_used_tokens\":" + std::to_string(h.kv_pool_used_tokens) +
           ",\"kv_pool_free_tokens\":" + std::to_string(h.kv_pool_free_tokens) +
           ",\"compact_at_tokens\":" + std::to_string(h.compact_at_tokens) +
           ",\"active_requests\":" + std::to_string(h.active_requests) + "},\"logs\":" + logs_json(s.logs) + "}";
}

std::string download_state_json(const DownloadRuntimeState& d) {
    return "{\"status\":" + json_escape(d.status) + ",\"recipe_id\":" + json_escape(d.recipe_id) +
           ",\"part_id\":" + json_escape(d.part_id) + ",\"repo\":" + json_escape(d.repo) +
           ",\"target_dir\":" + json_escape(d.target_dir) + ",\"last_error\":" + json_escape(d.last_error) +
           ",\"logs\":" + logs_json(d.logs) + "}";
}

std::string default_state_json(const ServerRuntimeState& s, const DownloadRuntimeState& d) {
    return "{\"server\":" + server_state_json(s) + ",\"download\":" + download_state_json(d) + "}";
}

// ---------------------------------------------------------------- LauncherServer

struct LauncherServer::Request {
    std::string method, path;
    std::vector<std::pair<std::string, std::string>> headers; // names lowercased
    std::string body;
    std::string header(const std::string& name) const {
        for (const auto& [k, v] : headers)
            if (k == name) return v;
        return {};
    }
    bool has_header(const std::string& name) const {
        for (const auto& kv : headers)
            if (kv.first == name) return true;
        return false;
    }
};

LauncherServer::LauncherServer(LauncherConfig cfg, LauncherCallbacks cb) : cfg_(std::move(cfg)), cb_(std::move(cb)) {
    srv_.port = cfg_.serve_port;
}

LauncherServer::~LauncherServer() {
    request_stop();
    shutdown_all();
}

bool LauncherServer::listen(std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
    if (listen_fd_ >= 0) return fail("already listening");
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    addrinfo* res = nullptr;
    const std::string port = std::to_string(cfg_.port);
    const int gai = ::getaddrinfo(cfg_.host.c_str(), port.c_str(), &hints, &res);
    if (gai != 0) return fail("cannot resolve --host '" + cfg_.host + "': " + ::gai_strerror(gai));
    std::string last = "no address";
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
        const int fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol);
        if (fd < 0) { last = std::strerror(errno); continue; }
        const int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 16) == 0) {
            sockaddr_storage ss{};
            socklen_t len = sizeof(ss);
            if (::getsockname(fd, (sockaddr*)&ss, &len) == 0) {
                bound_port_ = ss.ss_family == AF_INET6 ? ntohs(((sockaddr_in6*)&ss)->sin6_port)
                                                       : ntohs(((sockaddr_in*)&ss)->sin_port);
            }
            listen_fd_ = fd;
            break;
        }
        last = std::strerror(errno);
        ::close(fd);
    }
    ::freeaddrinfo(res);
    if (listen_fd_ < 0) return fail("cannot bind " + cfg_.host + ":" + port + ": " + last);
    return true;
}

void LauncherServer::serve() {
    if (listen_fd_ < 0) {
        std::string err;
        if (!listen(&err)) {
            std::cerr << "[launcher] " << err << "\n";
            return;
        }
    }
    const std::string shown_host = cfg_.host == "0.0.0.0" || cfg_.host == "::" ? "127.0.0.1" : cfg_.host;
    const std::string url = "http://" + (shown_host.find(':') != std::string::npos ? "[" + shown_host + "]" : shown_host) +
                            ":" + std::to_string(bound_port_) + "/";
    std::cerr << "[launcher] UI at " << url << "\n" << std::flush;
    if (cfg_.open_browser) open_browser_async(url);

    while (!stop_.load()) {
        pollfd p{listen_fd_, POLLIN, 0};
        const int r = ::poll(&p, 1, 250);
        if (r <= 0) continue;
        const int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0) continue;
        handle_connection(fd);
        ::close(fd);
    }
    shutdown_all();
}

void LauncherServer::handle_connection(int fd) {
    timeval tv{5, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    auto reply = [&](const Response& r) {
        const char* reason = r.code == 200 ? "OK" : r.code == 400 ? "Bad Request" : r.code == 401 ? "Unauthorized"
                           : r.code == 403 ? "Forbidden" : r.code == 404 ? "Not Found" : r.code == 405 ? "Method Not Allowed"
                           : r.code == 409 ? "Conflict" : r.code == 413 ? "Payload Too Large"
                           : r.code == 415 ? "Unsupported Media Type" : r.code == 503 ? "Service Unavailable"
                           : "Internal Server Error";
        std::string head = "HTTP/1.1 " + std::to_string(r.code) + " " + reason + "\r\nContent-Type: " + r.content_type +
                           "\r\nContent-Length: " + std::to_string(r.body.size()) +
                           "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n";
        if (r.www_auth) head += "WWW-Authenticate: Bearer\r\n";
        send_all(fd, head + "\r\n" + r.body);
    };
    auto error = [&](int code, const std::string& msg) {
        Response r;
        r.code = code;
        r.body = err_json(msg);
        reply(r);
    };

    std::string buf;
    size_t hdr_end = std::string::npos;
    char tmp[4096];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxRequestBytes) return error(413, "request too large");
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return; // timeout or peer closed before a full header
        buf.append(tmp, (size_t)n);
    }

    Request req;
    const size_t line_end = buf.find("\r\n");
    const std::string line = buf.substr(0, line_end);
    const size_t s1 = line.find(' ');
    const size_t s2 = s1 == std::string::npos ? std::string::npos : line.find(' ', s1 + 1);
    if (s2 == std::string::npos || line.compare(s2 + 1, 5, "HTTP/") != 0) return error(400, "malformed request line");
    req.method = line.substr(0, s1);
    req.path = line.substr(s1 + 1, s2 - s1 - 1);
    if (const size_t q = req.path.find('?'); q != std::string::npos) req.path.resize(q);

    size_t pos = line_end + 2;
    while (pos < hdr_end) {
        size_t e = buf.find("\r\n", pos);
        if (e == std::string::npos || e > hdr_end) e = hdr_end;
        const std::string h = buf.substr(pos, e - pos);
        const size_t colon = h.find(':');
        if (colon == std::string::npos) return error(400, "malformed header");
        std::string v = h.substr(colon + 1);
        const size_t a = v.find_first_not_of(" \t");
        const size_t b = v.find_last_not_of(" \t");
        v = a == std::string::npos ? std::string() : v.substr(a, b - a + 1);
        req.headers.emplace_back(lower(h.substr(0, colon)), v);
        pos = e + 2;
    }
    if (req.has_header("transfer-encoding")) return error(400, "chunked request bodies are not supported");

    size_t content_length = 0;
    if (req.has_header("content-length")) {
        const std::string cl = req.header("content-length");
        if (cl.empty() || cl.size() > 7 || !std::all_of(cl.begin(), cl.end(), ::isdigit))
            return error(400, "bad Content-Length");
        content_length = (size_t)std::stoul(cl);
    }
    if (content_length > kMaxRequestBytes || hdr_end + 4 + content_length > kMaxRequestBytes + 4096)
        return error(413, "request too large");
    req.body = buf.substr(hdr_end + 4);
    while (req.body.size() < content_length) {
        const ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_length - req.body.size()), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return error(400, "truncated body");
        req.body.append(tmp, (size_t)n);
    }
    if (req.body.size() > content_length) req.body.resize(content_length);

    reply(route(req));
}

LauncherServer::Response LauncherServer::route(const Request& req) {
    auto error = [](int code, const std::string& msg) {
        Response r;
        r.code = code;
        r.body = err_json(msg);
        return r;
    };

    // DNS-rebinding guard: a loopback-bound control plane answers only loopback Host names.
    if (is_loopback_name(lower(cfg_.host)) && req.has_header("host") && !is_loopback_name(authority_host(req.header("host"))))
        return error(403, "Host header is not a loopback name");
    // Cross-site guard: a browser Origin must match the Host it talks to.
    if (req.has_header("origin")) {
        std::string origin = req.header("origin");
        const size_t scheme = origin.find("://");
        const std::string authority = scheme == std::string::npos ? origin : origin.substr(scheme + 3);
        if (lower(authority) != lower(req.header("host"))) return error(403, "cross-origin request refused");
    }

    if (req.path == "/" || req.path == "/index.html") {
        if (req.method != "GET") return error(405, "use GET");
        Response r;
        r.content_type = "text/html; charset=utf-8";
        r.body = cb_.ui_html ? cb_.ui_html()
                             : "<!doctype html><meta charset=utf-8><title>xe-serve launcher</title>"
                               "<p>xe-serve launcher: no UI bundled. Use the /api/state JSON endpoint.</p>";
        return r;
    }
    if (req.path.rfind("/api/", 0) != 0) return error(404, "not found");

    if (!cfg_.api_key.empty()) {
        std::string token;
        const std::string auth = req.header("authorization");
        if (lower(auth.substr(0, 7)) == "bearer ") token = auth.substr(7);
        else token = req.header("x-api-key");
        if (token.empty() || !constant_time_equal(token, cfg_.api_key)) {
            Response r = error(401, "missing or invalid API key");
            r.www_auth = true;
            return r;
        }
    }

    const bool known = req.path == "/api/state" || req.path == "/api/start" || req.path == "/api/stop" ||
                       req.path == "/api/download" || req.path == "/api/download/cancel";
    if (!known) return error(404, "not found");

    if (req.path == "/api/state") {
        if (req.method != "GET") return error(405, "use GET");
        const ServerRuntimeState s = server_state();
        const DownloadRuntimeState d = download_state();
        Response r;
        r.body = cb_.build_state_json ? cb_.build_state_json(s, d) : default_state_json(s, d);
        return r;
    }

    if (req.method != "POST") return error(405, "use POST");
    // Requiring application/json forces a CORS preflight from browsers, which this server never grants.
    const std::string ct = lower(req.header("content-type"));
    if (ct.rfind("application/json", 0) != 0) return error(415, "Content-Type must be application/json");

    try {
        if (req.path == "/api/start") return handle_start(req.body);
        if (req.path == "/api/stop") return handle_stop();
        if (req.path == "/api/download") return handle_download(req.body);
        return handle_download_cancel();
    } catch (const std::exception& e) {
        return error(500, e.what());
    }
}

void LauncherServer::refresh_child_locked() {
    if (srv_.pid <= 0) return;
    int st = 0;
    const pid_t r = ::waitpid(srv_.pid, &st, WNOHANG);
    if (r == 0) return;
    if (r == srv_.pid) {
        const bool clean = WIFEXITED(st) && WEXITSTATUS(st) == 0;
        srv_.status = clean ? "stopped" : "error";
        srv_.last_error = clean ? std::string() : "server " + describe_exit(st);
        push_line(srv_logs_, "[launcher] server " + describe_exit(st));
    } else {
        srv_.status = "error";
        srv_.last_error = std::string("waitpid: ") + std::strerror(errno);
    }
    srv_.pid = 0;
}

ServerRuntimeState LauncherServer::server_state() {
    int port = 0;
    {
        std::lock_guard<std::mutex> lk(srv_mu_);
        refresh_child_locked();
        port = srv_.port;
    }
    const HealthSnapshot h = probe_health(port); // outside the lock: up to 300 ms
    std::lock_guard<std::mutex> lk(srv_mu_);
    refresh_child_locked();
    srv_.health = h;
    if (srv_.pid > 0) srv_.status = h.reachable ? "running" : "starting";
    ServerRuntimeState out = srv_;
    out.logs.assign(srv_logs_.begin(), srv_logs_.end());
    return out;
}

DownloadRuntimeState LauncherServer::download_state() {
    std::lock_guard<std::mutex> lk(dl_mu_);
    DownloadRuntimeState out = dl_;
    out.logs.assign(dl_logs_.begin(), dl_logs_.end());
    return out;
}

LauncherServer::Response LauncherServer::handle_start(const std::string& body) {
    auto error = [](int code, const std::string& msg) {
        Response r;
        r.code = code;
        r.body = err_json(msg);
        return r;
    };
    JsonVal v;
    if (!JsonParser::try_parse_strict(body, v) || v.type != JsonVal::Object) return error(400, "body must be a JSON object");
    if (!v.has("recipe_id") || v.at("recipe_id").type != JsonVal::String || v.at("recipe_id").str.empty())
        return error(400, "recipe_id must be a non-empty string");
    std::string overrides = "{}";
    if (v.has("overrides")) {
        if (v.at("overrides").type != JsonVal::Object) return error(400, "overrides must be a JSON object");
        overrides = json_stringify(v.at("overrides"));
    }
    const std::string recipe_id = v.at("recipe_id").str;

    {
        std::lock_guard<std::mutex> lk(srv_mu_);
        refresh_child_locked();
        if (srv_.pid > 0) return error(409, "a server is already running (pid " + std::to_string(srv_.pid) + ")");
    }
    if (!cb_.resolve_start) return error(500, "launcher has no recipe resolver");
    LauncherCallbacks::StartSpec spec;
    try {
        spec = cb_.resolve_start(recipe_id, overrides);
    } catch (const std::exception& e) {
        return error(400, e.what());
    }

    std::vector<std::string> argv;
    argv.reserve(spec.serve_argv.size() + 1);
    argv.push_back(cfg_.binary_path);
    argv.insert(argv.end(), spec.serve_argv.begin(), spec.serve_argv.end());
    const std::string display = spec.display_cmd.empty() ? join_display(argv) : spec.display_cmd;

    join_server_reader(); // the previous child's reader has hit EOF or will once its group is gone
    pid_t pid = 0;
    int out_fd = -1;
    std::string err;
    if (!spawn_captured(cfg_.binary_path, argv, pid, out_fd, err)) {
        std::lock_guard<std::mutex> lk(srv_mu_);
        srv_.status = "error";
        srv_.last_error = err;
        return error(500, err);
    }
    {
        std::lock_guard<std::mutex> lk(srv_mu_);
        srv_logs_.clear();
        push_line(srv_logs_, "$ " + display);
        srv_.status = "starting";
        srv_.recipe_id = spec.recipe_id.empty() ? recipe_id : spec.recipe_id;
        srv_.pid = pid;
        srv_.port = spec.port > 0 ? spec.port : cfg_.serve_port;
        srv_.host = spec.host.empty() ? "127.0.0.1" : spec.host;
        srv_.started_at_s = (int64_t)std::time(nullptr);
        srv_.cmd = display;
        srv_.last_error.clear();
        srv_.health = HealthSnapshot{};
    }
    srv_reader_ = std::thread([this, out_fd] {
        read_lines(out_fd, [this](std::string l) {
            std::lock_guard<std::mutex> lk(srv_mu_);
            push_line(srv_logs_, std::move(l));
        });
        ::close(out_fd);
    });
    Response r;
    r.body = "{\"ok\":true,\"pid\":" + std::to_string((long long)pid) + ",\"cmd\":" + json_escape(display) + "}";
    return r;
}

void LauncherServer::stop_child() {
    pid_t pid = 0;
    {
        std::lock_guard<std::mutex> lk(srv_mu_);
        refresh_child_locked();
        pid = srv_.pid;
    }
    if (pid > 0) {
        ::kill(-pid, SIGTERM);
        int st = 0;
        pid_t r = 0;
        const int64_t deadline = now_ms() + kStopGraceMs;
        while ((r = ::waitpid(pid, &st, WNOHANG)) == 0 && now_ms() < deadline) {
            pollfd none{-1, 0, 0};
            ::poll(&none, 0, 20); // bounded wait for the exit the SIGTERM asked for
        }
        if (r == 0) {
            ::kill(-pid, SIGKILL);
            r = ::waitpid(pid, &st, 0);
        }
        ::kill(-pid, SIGKILL); // stragglers in the group would hold the log pipe open
        std::lock_guard<std::mutex> lk(srv_mu_);
        push_line(srv_logs_, "[launcher] stopped: server " + describe_exit(st));
        srv_.pid = 0;
        srv_.status = "stopped";
        srv_.last_error.clear();
        srv_.health = HealthSnapshot{};
    }
    join_server_reader();
}

void LauncherServer::join_server_reader() {
    if (srv_reader_.joinable()) srv_reader_.join();
}

LauncherServer::Response LauncherServer::handle_stop() {
    stop_child();
    Response r;
    r.body = "{\"ok\":true}";
    return r;
}

LauncherServer::Response LauncherServer::handle_download(const std::string& body) {
    auto error = [](int code, const std::string& msg) {
        Response r;
        r.code = code;
        r.body = err_json(msg);
        return r;
    };
    JsonVal v;
    if (!JsonParser::try_parse_strict(body, v) || v.type != JsonVal::Object) return error(400, "body must be a JSON object");
    if (!v.has("recipe_id") || v.at("recipe_id").type != JsonVal::String || v.at("recipe_id").str.empty())
        return error(400, "recipe_id must be a non-empty string");
    std::string part_id;
    if (v.has("part_id")) {
        if (v.at("part_id").type != JsonVal::String) return error(400, "part_id must be a string");
        part_id = v.at("part_id").str;
    }
    {
        std::lock_guard<std::mutex> lk(dl_mu_);
        if (dl_.status == "running") return error(409, "a download is already running");
    }
    if (cfg_.models_dir.empty()) return error(400, "downloads need --models-dir");
    if (!cb_.resolve_downloads) return error(500, "launcher has no download resolver");
    std::vector<LauncherCallbacks::DownloadSpec> specs;
    try {
        specs = cb_.resolve_downloads(v.at("recipe_id").str, part_id);
    } catch (const std::exception& e) {
        return error(400, e.what());
    }
    if (specs.empty()) return error(400, "nothing to download for this recipe");

    auto safe_arg = [](const std::string& s) {
        return !s.empty() && s[0] != '-' && s.find('\0') == std::string::npos && s.find('\n') == std::string::npos;
    };
    for (const auto& s : specs) {
        if (!validate_hf_repo_id(s.repo)) return error(400, "invalid Hugging Face repo id: " + s.repo);
        if (!validate_subpath_safe(cfg_.models_dir, s.target_dir))
            return error(400, "target_dir escapes --models-dir: " + s.target_dir);
        if (!s.revision.empty() && (!safe_arg(s.revision) || s.revision.find("..") != std::string::npos))
            return error(400, "invalid revision: " + s.revision);
        for (const auto& p : s.include)
            if (!safe_arg(p)) return error(400, "invalid include pattern");
        for (const auto& p : s.exclude)
            if (!safe_arg(p)) return error(400, "invalid exclude pattern");
    }
    std::string tool = find_in_path("hf");
    if (tool.empty()) tool = find_in_path("huggingface-cli");
    if (tool.empty()) return error(503, "neither `hf` nor `huggingface-cli` is on PATH (pip install -U huggingface_hub)");

    if (dl_thread_.joinable()) dl_thread_.join(); // status is not "running", so the old worker has finished
    {
        std::lock_guard<std::mutex> lk(dl_mu_);
        dl_ = DownloadRuntimeState{};
        dl_.status = "running";
        dl_.recipe_id = v.at("recipe_id").str;
        dl_.part_id = part_id;
        dl_logs_.clear();
        dl_cancel_ = false;
        dl_pid_ = 0;
    }
    dl_thread_ = std::thread(&LauncherServer::download_worker, this, tool, std::move(specs));
    Response r;
    r.body = "{\"ok\":true}";
    return r;
}

void LauncherServer::download_worker(std::string tool, std::vector<LauncherCallbacks::DownloadSpec> specs) {
    for (const auto& s : specs) {
        std::vector<std::string> argv{tool, "download", s.repo};
        if (!s.revision.empty()) argv.insert(argv.end(), {"--revision", s.revision});
        if (!s.include.empty()) {
            argv.push_back("--include");
            argv.insert(argv.end(), s.include.begin(), s.include.end());
        }
        if (!s.exclude.empty()) {
            argv.push_back("--exclude");
            argv.insert(argv.end(), s.exclude.begin(), s.exclude.end());
        }
        const std::string local_dir = resolve_subpath(cfg_.models_dir, s.target_dir);
        argv.insert(argv.end(), {"--local-dir", local_dir});

        pid_t pid = 0;
        int out_fd = -1;
        std::string err;
        {
            std::lock_guard<std::mutex> lk(dl_mu_);
            if (dl_cancel_) return;
            dl_.part_id = s.part_id.empty() ? dl_.part_id : s.part_id;
            dl_.repo = s.repo;
            dl_.target_dir = local_dir;
            push_line(dl_logs_, "$ " + join_display(argv));
            if (!spawn_captured(tool, argv, pid, out_fd, err)) {
                dl_.status = "error";
                dl_.last_error = err;
                return;
            }
            dl_pid_ = pid; // set under the same lock cancel uses, so a cancel never misses this child
        }
        read_lines(out_fd, [this](std::string l) {
            std::lock_guard<std::mutex> lk(dl_mu_);
            push_line(dl_logs_, std::move(l));
        });
        ::close(out_fd);
        int st = 0;
        while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}

        std::lock_guard<std::mutex> lk(dl_mu_);
        dl_pid_ = 0;
        if (dl_cancel_) return; // status already "cancelled"
        if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) {
            dl_.status = "error";
            dl_.last_error = s.repo + ": download " + describe_exit(st);
            push_line(dl_logs_, "[launcher] " + dl_.last_error);
            return;
        }
    }
    std::lock_guard<std::mutex> lk(dl_mu_);
    if (dl_.status == "running") dl_.status = "done";
}

LauncherServer::Response LauncherServer::handle_download_cancel() {
    std::lock_guard<std::mutex> lk(dl_mu_);
    if (dl_.status != "running") {
        Response r;
        r.code = 409;
        r.body = err_json("no download is running");
        return r;
    }
    dl_cancel_ = true;
    dl_.status = "cancelled";
    push_line(dl_logs_, "[launcher] download cancelled");
    if (dl_pid_ > 0) ::kill(-dl_pid_, SIGTERM);
    Response r;
    r.body = "{\"ok\":true}";
    return r;
}

void LauncherServer::cancel_download_and_join() {
    {
        std::lock_guard<std::mutex> lk(dl_mu_);
        if (dl_.status == "running") {
            dl_cancel_ = true;
            dl_.status = "cancelled";
        }
        // SIGKILL: on shutdown nothing waits for a graceful hf exit; partial files resume on the next run.
        if (dl_pid_ > 0) ::kill(-dl_pid_, SIGKILL);
    }
    if (dl_thread_.joinable()) dl_thread_.join();
}

void LauncherServer::open_browser_async(const std::string& url) {
    const std::string opener = find_in_path("xdg-open");
    if (opener.empty()) return;
    pid_t pid = 0;
    int out_fd = -1;
    std::string err;
    if (!spawn_captured(opener, {opener, url}, pid, out_fd, err)) return;
    browser_thread_ = std::thread([pid, out_fd] {
        read_lines(out_fd, [](std::string) {});
        ::close(out_fd);
        int st = 0;
        while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    });
}

void LauncherServer::shutdown_all() {
    std::lock_guard<std::mutex> lk(shutdown_mu_);
    if (shut_down_) return;
    shut_down_ = true;
    stop_child();
    cancel_download_and_join();
    if (browser_thread_.joinable()) browser_thread_.join();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

} // namespace xe2::launcher
