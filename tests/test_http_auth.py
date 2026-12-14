#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU-free API-key tests for the OpenAI HTTP server (--api-key / XE_API_KEY).

Builds tests/http_mock_server.cpp (the real src/http_server.cpp with a stub backend) and checks which
requests get through with and without a key. No GPU, no model and no tokenizer file are needed.

    python3 tests/test_http_auth.py [--bin build/xe-serve]

The startup checks live in main.cpp, so they are run against the real binary when it exists
(they exit before any device or model is touched); without it they are skipped.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = "sk-test-0123456789abcdef"
FAILED = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port: int, method: str, path: str, headers=None, body: bytes = b""):
    """One raw HTTP/1.1 exchange. Returns (status, header dict with lower-case names, body text)."""
    lines = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", "Connection: close"]
    for k, v in (headers or {}).items():
        lines.append(f"{k}: {v}")
    if body:
        lines.append(f"Content-Length: {len(body)}")
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode() + body
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(raw)
        chunks = []
        while True:
            data = s.recv(65536)
            if not data:
                break
            chunks.append(data)
    resp = b"".join(chunks).decode("utf-8", errors="replace")
    head, _, text = resp.partition("\r\n\r\n")
    head_lines = head.split("\r\n")
    status = int(head_lines[0].split()[1]) if head_lines and len(head_lines[0].split()) >= 2 else 0
    hdrs = {}
    for line in head_lines[1:]:
        k, _, v = line.partition(":")
        hdrs[k.strip().lower()] = v.strip()
    return status, hdrs, text


class MockServer:
    def __init__(self, binary: Path, *args: str):
        self.port = free_port()
        self.proc = subprocess.Popen([str(binary), "--port", str(self.port), *args],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return
            except OSError:
                if self.proc.poll() is not None:
                    break
                time.sleep(0.05)
        raise RuntimeError(f"mock server did not start: {self.proc.communicate()}")

    def stop(self):
        self.proc.send_signal(signal.SIGTERM)
        out, err = self.proc.communicate(timeout=15)
        return self.proc.returncode, out, err


def build_mock(out_dir: Path) -> Path:
    binary = out_dir / "http_mock_server"
    cmd = [os.environ.get("CXX") or "g++", "-std=c++20", "-O1", "-Wall", "-Wextra", f"-I{ROOT / 'src'}",
           str(ROOT / "tests" / "http_mock_server.cpp"), str(ROOT / "src" / "http_server.cpp"),
           str(ROOT / "src" / "tokenizer.cpp"), str(ROOT / "src" / "structured_output.cpp"), "-o", str(binary), "-lpthread"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"building the mock server failed:\n{r.stderr}")
    check("mock server builds without warnings", r.stderr.strip() == "", r.stderr.strip()[:300])
    return binary


def test_without_key(binary: Path):
    srv = MockServer(binary)
    try:
        check("no key: GET /v1/models is open", request(srv.port, "GET", "/v1/models")[0] == 200)
        st = request(srv.port, "GET", "/v1/models", {"Authorization": "Bearer anything"})[0]
        check("no key: an Authorization header is ignored", st == 200, f"status {st}")
    finally:
        rc, out, _ = srv.stop()
    check("no key: banner says auth=none", "auth=none" in out, out.strip()[:200])
    check("no key: SIGTERM exits with rc=0", rc == 0, f"rc {rc}")


def test_with_key(binary: Path):
    srv = MockServer(binary, "--api-key", KEY)
    p = srv.port
    bearer = {"Authorization": f"Bearer {KEY}"}
    try:
        check("GET /health stays open", request(p, "GET", "/health")[0] == 200)
        check("GET /v1/health stays open", request(p, "GET", "/v1/health")[0] == 200)
        check("OPTIONS preflight stays open", request(p, "OPTIONS", "/v1/chat/completions")[0] == 204)

        st, hdrs, text = request(p, "GET", "/v1/models")
        check("no header: 401", st == 401, f"status {st}")
        check("401 carries WWW-Authenticate: Bearer", hdrs.get("www-authenticate") == "Bearer", str(hdrs))
        try:
            err = json.loads(text)["error"]
        except (ValueError, KeyError):
            err = {}
        check("401 body is an OpenAI-style error", err.get("type") == "authentication_error"
              and err.get("code") == "invalid_api_key", text[:200])
        check("401 body does not contain the key", KEY not in text)

        rejected = {
            "wrong key": f"Bearer {KEY[:-1]}x",
            "key prefix": f"Bearer {KEY[:-1]}",
            "key with suffix": f"Bearer {KEY}x",
            "empty key": "Bearer ",
            "scheme only": "Bearer",
            "no scheme": KEY,
            "Basic scheme": f"Basic {KEY}",
            "scheme glued to key": f"Bearer{KEY}",
            "different case": f"Bearer {KEY.upper()}",
        }
        for name, value in rejected.items():
            st = request(p, "GET", "/v1/models", {"Authorization": value})[0]
            check(f"rejected: {name}", st == 401, f"status {st}")

        accepted = {
            "exact key": f"Bearer {KEY}",
            "lower-case scheme": f"bearer {KEY}",
            "extra spaces": f"Bearer   {KEY}  ",
        }
        for name, value in accepted.items():
            st = request(p, "GET", "/v1/models", {"Authorization": value})[0]
            check(f"accepted: {name}", st == 200, f"status {st}")
        st = request(p, "GET", "/v1/models", {"authorization": f"Bearer {KEY}"})[0]
        check("accepted: lower-case header name", st == 200, f"status {st}")

        body = b'{"model":"mock","messages":[{"role":"user","content":"hi"}]}'
        json_hdr = {"Content-Type": "application/json"}
        for path in ("/v1/chat/completions", "/v1/completions"):
            st = request(p, "POST", path, json_hdr, body)[0]
            check(f"POST {path} without key: 401", st == 401, f"status {st}")
        # With the key the request must get past authentication. Broken JSON is then refused by the
        # request parser, which proves the 400 comes from behind the gate.
        st = request(p, "POST", "/v1/chat/completions", {**json_hdr, **bearer}, b"{")[0]
        check("POST with key reaches the request parser (400 on broken JSON)", st == 400, f"status {st}")

        check("unknown path without key: 401 (no route enumeration)", request(p, "GET", "/nope")[0] == 401)
        check("unknown path with key: 404", request(p, "GET", "/nope", bearer)[0] == 404)
    finally:
        rc, out, err = srv.stop()
    check("banner says auth=api-key", "auth=api-key" in out, out.strip()[:200])
    check("the key is never logged", KEY not in out and KEY not in err)
    check("SIGTERM exits with rc=0", rc == 0, f"rc {rc}")


def test_non_loopback_warning(binary: Path):
    srv = MockServer(binary, "--host", "0.0.0.0")
    _, _, err = srv.stop()
    check("0.0.0.0 without key prints a warning", "[WARNING]" in err and "--api-key" in err, err.strip()[:200])
    srv = MockServer(binary, "--host", "0.0.0.0", "--api-key", KEY)
    _, _, err = srv.stop()
    check("0.0.0.0 with key prints no warning", "[WARNING]" not in err, err.strip()[:200])


def test_startup_checks(xe_serve: Path):
    """main.cpp refuses unusable keys before it opens a device or a model."""
    def run(args, env_key=None):
        env = {k: v for k, v in os.environ.items() if k != "XE_API_KEY"}
        if env_key is not None:
            env["XE_API_KEY"] = env_key
        r = subprocess.run([str(xe_serve), *args], capture_output=True, text=True, env=env, timeout=60)
        return r.returncode, r.stderr

    missing = "/nonexistent-xe-serve-model"
    rc, err = run(["serve", "--model", missing, "--api-key", ""])
    check("startup: empty --api-key is refused", rc == 1 and "--api-key is set but empty" in err, err.strip()[:200])
    rc, err = run(["serve", "--model", missing], env_key="")
    check("startup: empty XE_API_KEY is refused", rc == 1 and "XE_API_KEY is set but empty" in err, err.strip()[:200])
    rc, err = run(["serve", "--model", missing, "--api-key", "two words"])
    check("startup: key with whitespace is refused", rc == 1 and "whitespace" in err, err.strip()[:200])
    rc, err = run(["--model", missing, "--chat", "hi", "--api-key", KEY])
    check("startup: --api-key without serve is refused", rc == 1 and "requires --serve" in err, err.strip()[:200])
    rc, err = run(["--model", missing, "--chat", "hi"], env_key="")
    check("startup: XE_API_KEY is ignored outside serve mode", "XE_API_KEY" not in err, err.strip()[:200])
    rc, err = run(["serve", "--model", missing, "--api-key", KEY])
    check("startup: a valid key passes the key check", "api-key" not in err.lower() and KEY not in err, err.strip()[:200])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=str(ROOT / "build" / "xe-serve"),
                    help="xe-serve binary for the startup checks (skipped when missing)")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        binary = build_mock(Path(tmp))
        test_without_key(binary)
        test_with_key(binary)
        test_non_loopback_warning(binary)

    xe_serve = Path(args.bin)
    if xe_serve.is_file():
        test_startup_checks(xe_serve)
    else:
        print(f"[SKIP] startup checks: {xe_serve} not found")

    if FAILED:
        print(f"\n{len(FAILED)} CHECK(S) FAILED: {', '.join(FAILED)}")
        sys.exit(1)
    print("\nALL API-KEY CHECKS PASSED!")


if __name__ == "__main__":
    main()
