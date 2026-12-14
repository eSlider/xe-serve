#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Bit-exactness suite for the v0.4.2 dynamic hybrid prefix cache (Qwen4-35B-A3B).

The prefix cache must never change model outputs: a request served from a cache
hit (live-slot reuse or host-RAM snapshot restore) has to be bit-identical to
the same request computed from scratch with --no-prefix-cache. This script
verifies that, plus the surrounding behavioral gates:

  G1 parity             every prompt, cache phase vs no-cache baseline
  G2 prefix sharing     P2 = P1 + suffix reuses P1's state and matches baseline;
                        also FAILS if the hit did not visibly fire, so a silent
                        miss can never pass the suite vacuously
  G3 suffix divergence  P2/P3 share a prefix, differ after it; each matches
                        its own baseline (and are sanity-checked to differ)
  G4 repeat             the same prompt sent twice is identical (note: v0.4.2
                        only ever reuses STRICT prefixes, so an exact repeat
                        of a saved prompt is a miss and recomputes in full)
  G5 eviction           a tiny --prefix-cache-mb budget forces LRU eviction;
                        re-requests after eviction pressure still match
  G6 concurrency        two jobs sharing a prefix fired simultaneously both
                        match baseline

Each phase boots a fresh server on its own port (server state is per-process),
runs the same master prompt sequence, and compares against the baseline:

  phase 1  baseline   --no-prefix-cache            (ground truth)
  phase 2  cache      default budget (auto)        (gates G1-G4, G6)
  phase 3  evict      --prefix-cache-mb 250        (gate G5)

With --check-prefill-opts the uncached sequence runs with neither optimization,
each alone, then both. Check actual prefill work on the first serial P1 in each
run, before any repeated or concurrent requests. Cache and eviction use both.

Usage (needs a GPU and the model, e.g. on a Xe2 box):

  python3 tests/test_prefix_cache_parity.py --model /path/to/qwen4-35b-a3b-xebit4 --device 1

Server logs are kept in a /tmp directory printed at the end. Exits 0 on
success, 1 on any gate failure.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PREFILL_CHUNK = 256

# ---------------------------------------------------------------------------
# Deterministic prompt set (server-side tokenization; greedy sampling makes
# outputs reproducible, so plain text comparisons are exact).
# ---------------------------------------------------------------------------

def _rep(sentence: str, n: int) -> str:
    return sentence * n

_FOX = "The quick brown fox jumps over the lazy dog while numbers 0123456789 keep streaming past the window. "
_ZEBRA = "Zebra questions fizz and buzz while wallabies jinx the midnight barometer quietly. "
_GRAPE = "Grapefruit moonlight cascades over velvet thunder while penguins march in orderly circles. "
_COPP = "Copper canyons whisper at dawn and umbrellas orbit the slowly turning Saturn rings. "
# Prefix pairs MUST survive the tokenizer seam: encode(base) has to be an exact
# token prefix of encode(base + suffix), or the cache's strict-prefix memcmp
# misses and the hit paths go untested. Bases are newline-terminated because a
# trailing space merges with the next word (" Z" is one token in this vocab),
# which breaks the seam. Verified with the repo's C++ tokenizer (same code
# path as the server); the G2 hit-exercised check re-verifies at runtime.
P1 = _rep(_FOX, 50) + "\n"
P2 = P1 + _rep(_ZEBRA, 8) + "Suffix A: what happens next in the mountains?\n"
P3 = P1 + _rep(_GRAPE, 8) + "Suffix B: what happens next in the ocean?\n"
E1 = _rep(_ZEBRA, 50)                                 # distinct, no shared prefix
E2 = _rep(_GRAPE, 50)
E3 = _rep(_COPP, 50)
E4 = _rep(_FOX, 47) + " an unrelated ending about harbor lights and slow trains.\n"
C1 = _rep(_COPP, 34) + "\n"
C2 = C1 + _rep(_ZEBRA, 6) + "concurrent suffix: what else?\n"

# Master sequence run against every phase, in this order.
SEQUENCE = [
    ("P1", P1),
    ("P2", P2),          # shares P1's full state -> cache hit path
    ("P3", P3),          # shares P1 again after P2 (suffix divergence)
    ("P1", P1),          # exact repeat -> miss by design, must still match
    ("E1", E1),
    ("E2", E2),
    ("E3", E3),          # eviction pressure under the tiny budget
    ("E4", E4),
    ("E1", E1),          # re-request after eviction
    ("C1", C1),
    ("C2", C2),          # shares C1's state
]


# ---------------------------------------------------------------------------
# Server management
# ---------------------------------------------------------------------------

class Server:
    def __init__(self, binary, model, kernels, device, port, extra_args, log_path, max_seq, max_concurrent, mtp_k,
                 env=None):
        cmd = [
            str(binary), "--serve",
            "--model", str(model),
            "--kernels", str(kernels),
            "--device", str(device),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-seq", str(max_seq),
            "--max-concurrent", str(max_concurrent),
            "--mtp-k", str(mtp_k),
            "--no-update-check",
        ] + list(extra_args)
        # A large auto chunk can swallow P1 without a single intermediate
        # checkpoint. Its last MTP row need not match either suffix. Give all
        # phases the same natural checkpoint inside the shared prefix.
        if mtp_k > 0 and "--prefill-chunk" not in cmd:
            cmd += ["--prefill-chunk", "256"]
        self.port = port
        self.log_path = Path(log_path)
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, cwd=str(REPO), env=env)

    def wait_ready(self, timeout_s):
        url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early (rc={self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(url, timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(2.0)
        raise RuntimeError(f"server not healthy after {timeout_s}s; see {self.log_path}")

    def log_text(self):
        try:
            return self.log_path.read_text(errors="replace")
        except OSError:
            return ""

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        try:
            self._log.close()
        except OSError:
            pass


def generate(port, prompt, max_tokens, timeout_s=600):
    body = json.dumps({"prompt": prompt, "temperature": 0, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        resp = json.load(r)
    return {
        "text": resp["choices"][0]["text"],
        "prompt_tokens": resp.get("usage", {}).get("prompt_tokens", 0),
        "cache_n": resp.get("timings", {}).get("cache_n"),
        "prompt_ms": resp.get("timings", {}).get("prompt_ms", 0.0),
    }


def check_prefill_paths(srv, phase, tokens, ple, mtp):
    # The first chunk has no hint. A partial tail may fall below the decode
    # threshold, so require coverage of at least the full chunks.
    full_chunks = tokens // PREFILL_CHUNK
    if full_chunks < 3:
        raise RuntimeError("P1 must span at least three full prefill chunks")
    matches = re.findall(r"^\[prefill-test\] prepared=(\d+) reused=(\d+) mtp_only=(\d+)$",
                         srv.log_text(), re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError(f"{phase}: expected one P1 prefill report, found {len(matches)}")
    prepared, reused, mtp_only = map(int, matches[0])
    print(f"  P1: prepared={prepared} reused={reused} mtp_only={mtp_only}")
    if prepared != reused or (ple and reused < full_chunks - 1) or (not ple and reused):
        raise RuntimeError(f"{phase}: unexpected P1 hint counts (PLE={ple}, prepared={prepared}, reused={reused})")
    if (mtp and mtp_only < full_chunks) or (not mtp and mtp_only):
        raise RuntimeError(f"{phase}: unexpected P1 cache-only count (MTP={mtp}, mtp_only={mtp_only})")


@contextmanager
def run_phase(name, args, port, extra_args, logdir, *, ple=1, mtp=1):
    env = None
    if args.check_prefill_opts:
        # Force multiple staging-bank swaps even on the short prefix fixtures.
        extra_args = [*extra_args, "--prefill-chunk", str(PREFILL_CHUNK), "--prefill-layer-slice", "0"]
        env = dict(os.environ, XE_PERF_MTP_CACHE_ONLY=str(mtp), XE_PERF_PLE_HINT=str(ple),
                   XE_TEST_PREFILL_PATHS="1")
    print(f"\n=== phase '{name}': port {port} {' '.join(extra_args)}")
    srv = Server(args.bin, args.model, args.kernels, args.device, port, extra_args,
                 Path(logdir) / f"{name}.log", args.max_seq, args.max_concurrent, args.mtp_k, env=env)
    try:
        srv.wait_ready(args.load_timeout)
        results = []
        for label, prompt in SEQUENCE:
            t0 = time.time()
            r = generate(port, prompt, args.max_tokens)
            if name == "cache" and label == "P2" and args.mtp_k > 0:
                if not 0 < (r["cache_n"] or 0) <= results[0]["prompt_tokens"]:
                    raise RuntimeError("P2 did not reuse a shared MTP prefix")
                print(f"  P2 reused {r['cache_n']} tokens from P1")
            r["label"] = label
            r["wall_s"] = time.time() - t0
            if args.check_prefill_opts and not results and "--no-prefix-cache" in extra_args:
                check_prefill_paths(srv, name, r["prompt_tokens"], ple, mtp)
            results.append(r)
            print(f"  {label:3s} prompt_tokens={r['prompt_tokens']:5d} "
                  f"prompt_ms={r['prompt_ms']:8.1f} wall={r['wall_s']:6.1f}s")
        yield srv, results
    finally:
        srv.stop()


def assert_startup_mode(srv, expect_substr, phase):
    line = next((l for l in srv.log_text().splitlines() if l.startswith("[prefix-cache]")), "")
    if expect_substr not in line:
        raise RuntimeError(f"phase '{phase}': expected '[prefix-cache] ...{expect_substr}...' in startup log, got: {line!r}")
    print(f"  startup: {line.strip()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Bit-exactness suite for the v0.4.2 hybrid prefix cache")
    ap.add_argument("--model", required=True, help="Path to the Qwen4-35B-A3B model directory")
    ap.add_argument("--bin", default=str(REPO / "build" / "xe-serve"))
    ap.add_argument("--kernels", default=str(REPO / "kernels"))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--port-base", type=int, default=8100, help="phases use port-base through +2 (+5 with --check-prefill-opts)")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--max-concurrent", type=int, default=2,
                    help="2 exercises the batch scheduler path; 1 the single-session path")
    ap.add_argument("--mtp-k", type=int, default=1, help="MTP width (1 exercises MTP state in the cache)")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--cache-mb", type=int, default=-1,
                    help="host LRU budget for the cache phase (-1 = auto, as in production)")
    ap.add_argument("--evict-mb", type=int, default=250,
                    help="tiny budget for the eviction phase (forces LRU eviction)")
    ap.add_argument("--load-timeout", type=int, default=300)
    ap.add_argument("--check-prefill-opts", action="store_true",
                    help="Check all four combinations of Qwen4 MTP cache-only and PLE prefetch, "
                         "then test cache reuse and eviction with both on.")
    args = ap.parse_args()
    if args.check_prefill_opts and (args.mtp_k < 1 or args.max_concurrent < 2):
        ap.error("--check-prefill-opts requires MTP and at least two scheduler slots")

    failures = []
    notes = []
    logdir = Path(tempfile.mkdtemp(prefix="pcparity-"))
    print(f"server logs: {logdir}")

    try:
        # ---- phase 1: baseline (no cache) --------------------------------
        with run_phase("baseline", args, args.port_base, ["--no-prefix-cache"], logdir, ple=0, mtp=0) as (srv, base):
            assert_startup_mode(srv, "disabled", "baseline")
        if args.check_prefill_opts:
            modes = (("ple", 1, 0), ("mtp", 0, 1), ("prefill", 1, 1))
            for offset, (name, ple, mtp) in enumerate(modes, start=3):
                with run_phase(name, args, args.port_base + offset, ["--no-prefix-cache"], logdir,
                               ple=ple, mtp=mtp) as (srv, optimized):
                    assert_startup_mode(srv, "disabled", name)
                for ref, got in zip(base, optimized, strict=True):
                    if not ref["text"] or ref["text"] != got["text"] or ref["prompt_tokens"] != got["prompt_tokens"]:
                        failures.append(f"Prefill parity: '{ref['label']}' empty or differs in {name}")
            # Compare cache hits against the last uncached phase (both on).
            base = optimized
        base_by_label = {}
        for r in base:
            base_by_label.setdefault(r["label"], []).append(r)

        # ---- phase 2: cache enabled --------------------------------------
        cache_args = [] if args.cache_mb < 0 else ["--prefix-cache-mb", str(args.cache_mb)]
        with run_phase("cache", args, args.port_base + 1, cache_args, logdir) as (srv, cached):
            assert_startup_mode(srv, "enabled", "cache")
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=2) as pool:
                c1 = pool.submit(generate, srv.port, C1, args.max_tokens)
                c2 = pool.submit(generate, srv.port, C2, args.max_tokens)
                concurrent = (c1.result(), c2.result())
            conc_wall = time.time() - t0

        # G1 parity: every response bit-identical to baseline.
        g1_ok = True
        for r in cached:
            b = base_by_label[r["label"]][0]  # first occurrence is ground truth for repeats
            if r["text"] != b["text"]:
                g1_ok = False
                failures.append(f"G1 parity: '{r['label']}' differs from baseline")
        print(f"\n[G1 parity         ] {'PASS' if g1_ok else 'FAIL'} ({len(cached)} responses vs baseline)")

        # G2 prefix sharing: P2/P3 match baseline and P2 actually hit.
        # Check the server's cached token count directly in the prefill matrix.
        p2, p3 = cached[1], cached[2]
        g2_ok = (p2["text"] == base_by_label["P2"][0]["text"] and
                 p3["text"] == base_by_label["P3"][0]["text"])
        b_p2 = base_by_label["P2"][0]
        if args.check_prefill_opts:
            hit_fired = b_p2["cache_n"] == 0 and 0 < (p2["cache_n"] or 0) < p2["prompt_tokens"]
        else:
            hit_fired = b_p2["prompt_ms"] > 0 and p2["prompt_ms"] <= 0.7 * b_p2["prompt_ms"]
        if b_p2["prompt_ms"] > 0:
            notes.append(f"G2 info: P2 prefill baseline={b_p2['prompt_ms']:.1f}ms cached={p2['prompt_ms']:.1f}ms "
                         f"({b_p2['prompt_ms'] / max(p2['prompt_ms'], 0.001):.1f}x speedup)")
        print(f"[G2 prefix sharing ] {'PASS' if g2_ok else 'FAIL'} | hit-exercised "
              f"{'PASS' if hit_fired else 'FAIL'}")
        if not g2_ok:
            failures.append("G2 prefix sharing: P2/P3 differ from baseline")
        if not hit_fired:
            failures.append("G2 hit-exercised: P2 did not demonstrate a hit (check tokenizer seams / cache budget)")

        # G3 suffix divergence: sanity that P2/P3 actually diverge (warn only).
        if p2["text"] == p3["text"]:
            notes.append("G3 warn: P2 and P3 produced identical text; suffix divergence not exercised")
        print(f"[G3 suffix diverg. ] {'WARN' if p2['text'] == p3['text'] else 'PASS'} (correctness covered by G1)")

        # G4 repeat: second P1 identical to first and to baseline (miss by design).
        p1_first, p1_repeat = cached[0], cached[3]
        g4_ok = p1_first["text"] == p1_repeat["text"] == base_by_label["P1"][0]["text"]
        print(f"[G4 repeat         ] {'PASS' if g4_ok else 'FAIL'} "
              "(exact repeats miss by design: v0.4.2 reuses strict prefixes only)")

        # G6 concurrency: C1 and C2 fired simultaneously.
        g6_ok = (concurrent[0]["text"] == base_by_label["C1"][0]["text"] and
                 concurrent[1]["text"] == base_by_label["C2"][0]["text"])
        print(f"[G6 concurrency    ] {'PASS' if g6_ok else 'FAIL'} (C1+C2 simultaneous in {conc_wall:.1f}s)")
        if not g6_ok:
            failures.append("G6 concurrency: simultaneous prefix-sharing jobs differ from baseline")

        # ---- phase 3: eviction (tiny budget) ------------------------------
        with run_phase("evict", args, args.port_base + 2,
                       ["--prefix-cache-mb", str(args.evict_mb)], logdir) as (srv, evicted):
            assert_startup_mode(srv, f"budget={args.evict_mb} MiB", "evict")
        g5_ok = True
        for r in evicted:
            b = base_by_label[r["label"]][0]
            if r["text"] != b["text"]:
                g5_ok = False
                failures.append(f"G5 eviction: '{r['label']}' differs from baseline after eviction pressure")
        print(f"[G5 eviction       ] {'PASS' if g5_ok else 'FAIL'} (budget={args.evict_mb} MiB, "
              "re-requests after LRU eviction still exact)")
    finally:
        print(f"\nserver logs kept in: {logdir}")

    print()
    for n in notes:
        print(n)
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("ALL PREFIX-CACHE BIT-EXACTNESS CHECKS PASSED")


if __name__ == "__main__":
    main()
