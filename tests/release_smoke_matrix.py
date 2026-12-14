#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""
xe-serve Release Smoke Matrix — one-command pre-release verification covering:
  S1. Static & CPU gates (audit_static.py + every suite in tests/cpu_suites.py)
  S2. 1x GPU greedy parity (Serial == MTP K=2 == DFlash-2, --bf16-head)
  S3. 2x GPU TP=2 greedy parity (Serial == DFlash-2)
  S4. HTTP server: /health, /v1/models, /v1/capabilities, penalty fail-closed (400/200),
      Dynamic Hybrid Prefix Caching (Tier-1 & Tier-2 cached_tokens + X-Xe-Cache-* inspector),
      tool calling (10/10) with --max-concurrent 4
  S5. Long-context needle retrieval (32K / 128K / 256K)
  S6. RLIMIT_MEMLOCK graceful fallback with a limit of at most 64 MiB
  S7. Optional Looped-Qwen4 (--loop) Gate G2 zero-gate & DFlash-2 parity
  S8. Optional Low-VRAM 3-tier MoE + O_DIRECT NVMe PLE bit-exact parity vs resident (ndiff == 0)
  S9. Optional Cross-release baseline regression gate (--baseline-bin: ndiff == 0, <=5% perf delta,
      and per-kernel .text.* machine-code diff gate via tools/check_kernel_pack_diff.py)

Emits a structured JSON + Markdown release receipt suitable for GitHub Releases.
"""
import argparse, json, os, re, resource, signal, subprocess, sys, tempfile, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN  = ROOT / "build" / "xe-serve"
KDIR = ROOT / "kernels"

def run_cmd(cmd, env=None, timeout=180):
    e = os.environ.copy()
    if env:
        e.update(env)
    t0 = time.time()
    p = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr, time.time() - t0

def extract_gen(stdout: str) -> str:
    lines = []
    for l in stdout.splitlines():
        if l.startswith("[") and ("] " in l or l.endswith("]")):
            continue
        if l.startswith("=== ") or l.startswith("Prompt:") or l.startswith("Loaded "):
            continue
        lines.append(l)
    return "\n".join(lines).strip()

def extract_decode_tps(text: str) -> float:
    m = re.search(r"\[decode\].*?->\s*([0-9.]+)\s+tok/s", text)
    return float(m.group(1)) if m else 0.0

def extract_prefill_tps(text: str) -> float:
    m = re.search(r"\[prefill\].*?\(([0-9.]+)\s+tok/s\)", text)
    return float(m.group(1)) if m else 0.0

def extract_token_ids(text: str) -> list[int]:
    m = re.search(r"\[tokens\]([^\n]*)", text)
    if not m:
        return []
    return [int(x) for x in m.group(1).strip().split() if x.lstrip("-").isdigit()]

def http_req_with_headers(url, payload=None, method=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            hdrs = {k.lower(): v for k, v in r.headers.items()}
            return r.status, json.loads(r.read().decode()), hdrs
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        hdrs = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
        return e.code, body, hdrs

def http_req(url, payload=None, method=None, timeout=120):
    code, body, _ = http_req_with_headers(url, payload, method, timeout)
    return code, body

def wait_health(port, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            code, body = http_req(f"http://127.0.0.1:{port}/health", timeout=2)
            if code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to Qwen4 XeBit or EXL3 checkpoint")
    ap.add_argument("--dflash", default="", help="Optional DFlash-2 drafter path")
    ap.add_argument("--mtp-weights", default="", help="Optional external 1207 MTP sidecar safetensors path (e.g. for EXL3 checkpoints)")
    ap.add_argument("--loop-t3", default="", help="Optional Looped-Qwen4 T=3 adapter dir")
    ap.add_argument("--device", type=int, default=0, help="GPU device index for single-GPU scenarios")
    ap.add_argument("--tp2", action="store_true", help="Run 2x GPU TP=2 scenarios")
    ap.add_argument("--max-needle-ctx", type=int, default=131072, help="Max needle context (e.g. 131072 or 262144)")
    ap.add_argument("--port", type=int, default=18942)
    ap.add_argument("--low-vram-model", default="", help="Optional low-VRAM model (e.g. XeBit4.3) for S8 3-tier MoE + NVMe PLE gate")
    ap.add_argument("--ngram-table", default="", help="Optional external PLE n-gram table (.bin) passed to Qwen4 runs and S8 NVMe gate")
    ap.add_argument("--baseline-bin", default="", help="Optional previous-release xe-serve binary for S9 cross-release regression gate")
    ap.add_argument("--baseline-kernels", default="", help="Optional previous-release kernel dir/.tar.gz for S9 kernel-pack diff & baseline runs")
    ap.add_argument("--allow-changed-kernels", default="", help="Comma-separated module:kernel patterns allowed to change vs --baseline-kernels")
    ap.add_argument("--max-regression-pct", type=float, default=5.0, help="Max allowed prefill/decode regression %% vs --baseline-bin")
    ap.add_argument("--out-json", default="/tmp/xe_release_smoke_receipt.json")
    args = ap.parse_args()
    dev_args = ["--device", str(args.device)]
    model_extra_args = []
    if args.ngram_table:
        model_extra_args += ["--ngram-table", args.ngram_table]
    mtp_extra_args = ["--mtp-weights", args.mtp_weights] if args.mtp_weights else []
    is_exl3_model = False
    qcfg_path = Path(args.model) / "quantization_config.json"
    if qcfg_path.is_file():
        try:
            qcfg_head = qcfg_path.read_text(errors="ignore")[:4096]
            is_exl3_model = ('"quant_method"' in qcfg_head or '"quant_format"' in qcfg_head) and '"exl3"' in qcfg_head
        except Exception:
            is_exl3_model = False
    if is_exl3_model:
        model_extra_args += ["--no-vision"]

    results = []
    def record(name, ok, detail, dt=0.0):
        results.append({"scenario": name, "pass": bool(ok), "detail": detail, "sec": round(dt, 1)})
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name:42s} ({dt:5.1f}s) | {detail}", flush=True)

    # S1a: Static audit
    rc, out, err, dt = run_cmd([sys.executable, str(ROOT / "tests" / "audit_static.py")])
    record("S1a.static_audit", rc == 0, "all static gates" if rc == 0 else (err or out)[-200:], dt)

    # S1b: every GPU-free suite in tests/cpu_suites.py (the same list CI runs; C++ and stdlib-only Python groups)
    t_cpu0 = time.time()
    rc_s, o_s, e_s, _ = run_cmd([sys.executable, str(ROOT / "tests" / "cpu_suites.py"), "--group", "cpp,py"], timeout=1800)
    summary = [ln for ln in (o_s or "").splitlines() if ln.startswith(("cpu_suites:", "FAILED:"))]
    record("S1b.cpu_unit_suites", rc_s == 0, " | ".join(summary[-2:]) if summary else (e_s or o_s)[-200:], time.time() - t_cpu0)

    prompt = "Explain how a ring buffer avoids modulo division when its capacity is a power of two, and write a 10-line C++20 example."

    # S2: 1x GPU greedy parity (Serial == MTP K=2 == DFlash-2) + --bf16-head
    rc1, o1, e1, dt1 = run_cmd([str(BIN), "--model", args.model, "--kernels", str(KDIR), *dev_args, *model_extra_args,
                                "--max-seq", "16384", "--prompt", prompt, "--max-tokens", "96", "--temp", "0", "--mtp-k", "0", "--print-tokens"])
    g1 = extract_token_ids(o1 + "\n" + e1); tps1 = extract_decode_tps(o1 + "\n" + e1); pre1 = extract_prefill_tps(o1 + "\n" + e1)
    record("S2a.1x_serial", rc1 == 0 and len(g1) > 20, f"pre={pre1:.1f} dec={tps1:.2f} tok/s ({len(g1)} toks)", dt1)

    # S2a2: steady decode replays pre-recorded graphs. A nonzero decode `record` count is a replay miss, e.g. greedy
    # asking for the top-64 variant that warmup did not record. Greedy and top-k sampled decode must both record 0.
    prof_env = {"XE_SERVE_HOST_PROFILE": "1"}
    rec_detail, rec_ok = [], True
    for arm, arm_flags in (("greedy", ["--temp", "0"]), ("topk_sampled", ["--temp", "0.7", "--top-k", "40", "--seed", "7"])):
        rc_r, o_r, e_r, dt_r = run_cmd([str(BIN), "--model", args.model, "--kernels", str(KDIR), *dev_args, *model_extra_args,
                                        "--max-seq", "16384", "--prompt", prompt, "--max-tokens", "48", "--mtp-k", "0", *arm_flags],
                                       env=prof_env)
        m_r = re.search(r"\[HOST-PROFILE decode\].*?record=[0-9.]+ms/(\d+)", e_r)
        n_rec = int(m_r.group(1)) if m_r else -1
        rec_ok = rec_ok and rc_r == 0 and n_rec == 0
        rec_detail.append(f"{arm}:record={n_rec}")
    record("S2a2.steady_decode_zero_graph_record", rec_ok, ", ".join(rec_detail), dt_r)

    if is_exl3_model and not args.mtp_weights:
        record("S2b.1x_mtp_k2_parity", True, "EXL3 checkpoint without --mtp-weights (skipped)", 0.0)
    else:
        rc2, o2, e2, dt2 = run_cmd([str(BIN), "--model", args.model, "--kernels", str(KDIR), *dev_args, *model_extra_args, *mtp_extra_args,
                                    "--max-seq", "16384", "--prompt", prompt, "--max-tokens", "96", "--temp", "0", "--mtp-k", "2", "--print-tokens"])
        g2 = extract_token_ids(o2 + "\n" + e2); tps2 = extract_decode_tps(o2 + "\n" + e2)
        record("S2b.1x_mtp_k2_parity", rc2 == 0 and g2 == g1, f"bit_exact={g2 == g1}, {tps2:.2f} tok/s", dt2)

    if args.dflash:
        rc3, o3, e3, dt3 = run_cmd([str(BIN), "--model", args.model, "--kernels", str(KDIR), *dev_args, *model_extra_args,
                                    "--max-seq", "16384", "--prompt", prompt, "--max-tokens", "96", "--temp", "0", "--dflash", args.dflash, "--print-tokens"])
        g3 = extract_token_ids(o3 + "\n" + e3); tps3 = extract_decode_tps(o3 + "\n" + e3)
        record("S2c.1x_dflash2_parity", rc3 == 0 and g3 == g1, f"bit_exact={g3 == g1}, {tps3:.2f} tok/s", dt3)

    rc4, o4, e4, dt4 = run_cmd([str(BIN), "--model", args.model, "--kernels", str(KDIR), *dev_args, *model_extra_args,
                                "--max-seq", "16384", "--prompt", prompt, "--max-tokens", "48", "--temp", "0", "--mtp-k", "0", "--bf16-head"])
    if is_exl3_model:
        record("S2d.1x_bf16_head", rc4 != 0, f"EXL3 fail-closed rc={rc4}", dt4)
    else:
        tps4 = extract_decode_tps(o4 + "\n" + e4)
        record("S2d.1x_bf16_head", rc4 == 0 and len(extract_gen(o4)) > 10, f"{tps4:.2f} tok/s", dt4)

    # S3: 2x GPU TP=2 parity
    if args.tp2:
        r_tp1, o_tp1, e_tp1, dt_tp1 = run_cmd([str(BIN), "--model", args.model, "--kernels", str(KDIR), *model_extra_args,
                                               "--tp", "2", "--max-seq", "16384", "--prompt", prompt, "--max-tokens", "96", "--temp", "0", "--mtp-k", "0"])
        gtp1 = extract_gen(o_tp1); t_tp1 = extract_decode_tps(o_tp1 + "\n" + e_tp1)
        record("S3a.tp2_serial", r_tp1 == 0 and len(gtp1) > 20, f"{t_tp1:.2f} tok/s", dt_tp1)
        if args.dflash:
            r_tpd, o_tpd, e_tpd, dt_tpd = run_cmd([str(BIN), "--model", args.model, "--kernels", str(KDIR), *model_extra_args,
                                                   "--tp", "2", "--max-seq", "16384", "--prompt", prompt, "--max-tokens", "96", "--temp", "0", "--dflash", args.dflash])
            gtpd = extract_gen(o_tpd); t_tpd = extract_decode_tps(o_tpd + "\n" + e_tpd)
            record("S3b.tp2_dflash2_parity", r_tpd == 0 and gtpd == gtp1, f"bit_exact={gtpd == gtp1}, {t_tpd:.2f} tok/s", dt_tpd)
        # Issue #107 regression: short prompts just above the M > 32 INT8 threshold must pass
        # cleanly on direct P2P and match Host-USM (XE_TP_NO_P2P=1) bit-for-bit.
        p_short = ("Explain briefly how discrete GPUs execute tensor-parallel matrix multiplications "
                   "across two PCIe cards with direct peer memory access and why alignment matters.")
        r_i8p, o_i8p, e_i8p, dt_i8p = run_cmd([str(BIN), "--model", args.model, "--kernels", str(KDIR), *model_extra_args,
                                               "--tp", "2", "--tp-collective-dtype", "int8", "--max-seq", "4096",
                                               "--prompt", p_short, "--max-tokens", "32", "--temp", "0", "--mtp-k", "0"])
        env_host = os.environ.copy()
        env_host["XE_TP_NO_P2P"] = "1"
        t0_i8h = time.time()
        p_i8h = subprocess.run([str(BIN), "--model", args.model, "--kernels", str(KDIR), *model_extra_args,
                                "--tp", "2", "--tp-collective-dtype", "int8", "--max-seq", "4096",
                                "--prompt", p_short, "--max-tokens", "32", "--temp", "0", "--mtp-k", "0"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_host)
        gi8p, gi8h = extract_gen(o_i8p), extract_gen(p_i8h.stdout)
        record("S3c.tp2_int8_short_prompt_parity",
               r_i8p == 0 and p_i8h.returncode == 0 and len(gi8p) > 10 and gi8p == gi8h,
               f"p2p_rc={r_i8p}, host_rc={p_i8h.returncode}, exact={gi8p == gi8h}",
               dt_i8p + (time.time() - t0_i8h))

    # S4: Serve mode (penalties, prefix cache Tier-1/Tier-2, X-Xe-Cache-* inspector, tool calling C=4)
    srv_mtp_k = "0" if (is_exl3_model and not args.mtp_weights) else "1"
    srv_cmd = [str(BIN), "--model", args.model, "--kernels", str(KDIR), *dev_args, *model_extra_args, "--serve",
               "--host", "127.0.0.1", "--port", str(args.port), "--max-seq", "32768",
               "--max-concurrent", "4", "--mtp-k", srv_mtp_k, "--no-update-check"]
    srv = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        ready = wait_health(args.port, timeout=90)
        record("S4a.serve_ready_c4", ready, f"port={args.port} C=4", 0.0)
        if ready:
            # A presence penalty in [-2, 2] is supported. Values outside that range are rejected.
            chat_url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
            sample = {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
            c400, _ = http_req(chat_url, {**sample, "presence_penalty": 3.0})
            c200, _ = http_req(chat_url, {**sample, "presence_penalty": 0.5})
            record("S4b.penalty_fail_closed", c400 == 400 and c200 == 200, f"out_of_range={c400}, valid={c200}")

            # Prefix cache hit + Cache-Miss Inspector headers
            sys_blob = ("Project Helios architecture note: each storage shard uses 64-byte alignment and deterministic checksums. " * 120)
            t0 = time.time()
            s1, b1, h1 = http_req_with_headers(chat_url,
                              {"model": "qwen4", "messages": [{"role": "system", "content": sys_blob}, {"role": "user", "content": "Say OK."}], "max_tokens": 8, "temperature": 0})
            dt_cold = time.time() - t0
            t0 = time.time()
            s2, b2, h2 = http_req_with_headers(chat_url,
                              {"model": "qwen4", "messages": [{"role": "system", "content": sys_blob}, {"role": "user", "content": "Reply with one word: READY."}], "max_tokens": 8, "temperature": 0})
            dt_warm = time.time() - t0
            cached = b2.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
            record("S4c.prefix_cache_hit", s1 == 200 and s2 == 200 and cached > 1000, f"cached_tokens={cached}, cold={dt_cold*1000:.0f}ms, warm={dt_warm*1000:.0f}ms")
            insp_ok = (h1.get("x-xe-cache-status") == "miss" and
                       bool(h1.get("x-xe-cache-miss-reason")) and
                       h2.get("x-xe-cache-status") in ("live", "snapshot") and
                       int(h2.get("x-xe-cache-matched", "0")) > 1000)
            record("S4e.cache_miss_inspector", insp_ok,
                   f"cold=({h1.get('x-xe-cache-status')}/{h1.get('x-xe-cache-miss-reason')}), warm=({h2.get('x-xe-cache-status')}/{h2.get('x-xe-cache-matched')})")

            # Tool calling suite
            tc_script = ROOT / "tests" / "test_tool_calling.py"
            if tc_script.exists():
                rc_tc, o_tc, e_tc, dt_tc = run_cmd([sys.executable, str(tc_script), f"http://127.0.0.1:{args.port}"])
                record("S4d.tool_calling_c4", rc_tc == 0, "PASS" if rc_tc == 0 else (o_tc + e_tc)[-180:], dt_tc)
    finally:
        srv.send_signal(signal.SIGTERM)
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()

    # S5: Long-context needle retrieval over HTTP (no argv length limit; supports 32K/128K/256K)
    s5_port = args.port + 1
    s5_ctx = max(65536, args.max_needle_ctx)
    s5_srv = subprocess.Popen(
        [str(BIN), "--serve", "--model", args.model, "--kernels", str(KDIR), *dev_args, *model_extra_args,
         "--max-seq", str(s5_ctx), "--port", str(s5_port), "--no-think", "--mtp-k", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        t0_n = time.time()
        ok_up = wait_health(s5_port, timeout=120)
        if not ok_up:
            record("S5.long_ctx_needle_http", False, "server failed to start", time.time() - t0_n)
        else:
            filler = "The quarterly telemetry review recorded nominal disk temperature and steady fan RPM across all racks. "
            reps = max(900, min(3200, (s5_ctx // 40)))
            needle_prompt = (filler * reps) + "\nIMPORTANT MILESTONE CODE: HELIOS-4917-DELTA.\n" + (filler * reps) + "\nWhat is the exact milestone code mentioned above? Reply with the code only."
            st_n, body_n = http_req(
                f"http://127.0.0.1:{s5_port}/v1/chat/completions",
                {"model": "qwen4", "messages": [{"role": "user", "content": needle_prompt}],
                 "max_tokens": 32, "temperature": 0, "enable_thinking": False},
                timeout=300,
            )
            txt_n = ""
            if isinstance(body_n, dict) and body_n.get("choices"):
                txt_n = body_n["choices"][0].get("message", {}).get("content", "")
            ptok_n = body_n.get("usage", {}).get("prompt_tokens", 0) if isinstance(body_n, dict) else 0
            ok_n = (st_n == 200 and "HELIOS-4917-DELTA" in txt_n)
            record("S5.long_ctx_needle_http", ok_n, f"status={st_n}, prompt_tokens={ptok_n}, found={'HELIOS-4917-DELTA' in txt_n}", time.time() - t0_n)
    finally:
        s5_srv.send_signal(signal.SIGTERM)
        try:
            s5_srv.wait(timeout=10)
        except Exception:
            s5_srv.kill()

    # S6: Low RLIMIT_MEMLOCK graceful fallback
    _, hard_limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    limit = 64 << 20
    if hard_limit != resource.RLIM_INFINITY:
        limit = min(limit, hard_limit)
    rc_ml, o_ml, e_ml, dt_ml = run_cmd(
        ["prlimit", f"--memlock={limit}", str(BIN), "--model", args.model, "--kernels", str(KDIR), *dev_args, *model_extra_args,
         "--max-seq", "8192", "--prompt", "Say hello.", "--max-tokens", "8", "--temp", "0", "--mtp-k", "0"],
        env={"XE_NGRAM_RESIDENCY": "auto"})
    # Auto uses demand paging when locking is unavailable, or NVMe when the table cannot fit in RAM.
    fallback = re.search(r"\[Qwen4-PLE\][^\n]*\bresidency=(mmap-fast|nvme)\b", o_ml + e_ml)
    residency = fallback.group(1) if fallback else "unconfirmed"
    record("S6.low_memlock_fallback", rc_ml == 0 and fallback is not None,
           f"rc={rc_ml}, limit_bytes={limit}, residency={residency}", dt_ml)

    # S7: Optional Looped-Qwen4 G2
    if args.loop_t3:
        loop_cmd = [sys.executable, str(ROOT / "tests" / "test_loop_g2.py"), "--model", args.model, "--loop-t3", args.loop_t3]
        if args.dflash:
            loop_cmd += ["--dflash", args.dflash]
        rc_lp, o_lp, e_lp, dt_lp = run_cmd(loop_cmd, timeout=300)
        record("S7.looped_qwen4_g2", rc_lp == 0, "ALL G2 PASS" if rc_lp == 0 else (o_lp + e_lp)[-200:], dt_lp)

    # S8: Low-VRAM 3-tier MoE + O_DIRECT NVMe PLE bit-exactness gate (Issue #40 safeguard)
    if args.low_vram_model:
        lv_prompt = "CATALOG:\n" + "\n".join(
            f"- {1000+i:04d} | Account_{i:04d} | standard ledger item {i*13%97}." for i in range(140)
        ) + "\nINVOICE: 10x Paper ($50), 2x Ink ($80). Pick the exact account code."
        ng_args = ["--ngram-table", args.ngram_table, "--ngram-residency", "nvme"] if args.ngram_table else []
        rc_lr, o_lr, e_lr, dt_lr = run_cmd([
            str(BIN), "--model", args.low_vram_model, "--kernels", str(KDIR), *dev_args, *ng_args,
            "--moe-cache-slots", "off", "--kv-quant", "bf16", "--prefill-chunk", "1024", "--max-seq", "65536", "--no-vision", "--no-mtp",
            "--reasoning-effort", "low", "--greedy", "--max-tokens", "96", "--print-tokens", "--chat", lv_prompt
        ], timeout=300)
        toks_lr = extract_token_ids(o_lr + "\n" + e_lr)
        rc_lc, o_lc, e_lc, dt_lc = run_cmd([
            str(BIN), "--model", args.low_vram_model, "--kernels", str(KDIR), *dev_args, *ng_args,
            "--vram-cap", "15.1", "--moe-cache-slots", "auto", "--moe-host-gb", "12", "--kv-quant", "bf16", "--prefill-chunk", "1024",
            "--max-seq", "65536", "--no-vision", "--no-mtp", "--reasoning-effort", "low",
            "--greedy", "--max-tokens", "96", "--print-tokens", "--chat", lv_prompt
        ], timeout=300)
        toks_lc = extract_token_ids(o_lc + "\n" + e_lc)
        ndiff_lv = sum(1 for a, b in zip(toks_lr, toks_lc) if a != b) + abs(len(toks_lr) - len(toks_lc))
        pre_lc = extract_prefill_tps(o_lc + "\n" + e_lc)
        dec_lc = extract_decode_tps(o_lc + "\n" + e_lc)
        record("S8.low_vram_3tier_moe_nvme_parity", rc_lr == 0 and rc_lc == 0 and len(toks_lr) > 20 and ndiff_lv == 0,
               f"ndiff={ndiff_lv} ({len(toks_lc)} toks), pre={pre_lc:.1f} dec={dec_lc:.2f} tok/s", dt_lr + dt_lc)

    # S9: Cross-release baseline regression gate (bit-exact parity + perf floor + kernel pack .text.* diff)
    if args.baseline_kernels:
        kdiff_cmd = [sys.executable, str(ROOT / "tools" / "check_kernel_pack_diff.py"),
                     args.baseline_kernels, str(KDIR)]
        if args.allow_changed_kernels:
            kdiff_cmd += ["--allow-changed", args.allow_changed_kernels]
        rc_kd, o_kd, e_kd, dt_kd = run_cmd(kdiff_cmd, timeout=60)
        record("S9a.kernel_pack_text_diff", rc_kd == 0, (o_kd.strip() or e_kd.strip())[-180:], dt_kd)

    if args.baseline_bin:
        bk = args.baseline_kernels if (args.baseline_kernels and Path(args.baseline_kernels).is_dir()) else str(KDIR)
        rc_b, o_b, e_b, dt_b = run_cmd([
            args.baseline_bin, "--model", args.model, "--kernels", bk, *dev_args, *model_extra_args,
            "--max-seq", "16384", "--prompt", prompt, "--max-tokens", "96", "--temp", "0", "--mtp-k", "0", "--print-tokens"
        ], timeout=180)
        gb = extract_token_ids(o_b + "\n" + e_b)
        tps_b = extract_decode_tps(o_b + "\n" + e_b)
        pre_b = extract_prefill_tps(o_b + "\n" + e_b)
        ndiff_b = sum(1 for a, b in zip(g1, gb) if a != b) + abs(len(g1) - len(gb))
        dec_delta = ((tps1 - tps_b) / tps_b * 100.0) if tps_b > 0 else 0.0
        pre_delta = ((pre1 - pre_b) / pre_b * 100.0) if pre_b > 0 else 0.0
        # Strict cross-release ndiff == 0 whenever kernel pack is unchanged; intentional kernel upgrades
        # (--allow-changed-kernels) still enforce the <= max_regression_pct perf floor & intra-release ndiff == 0.
        parity_req = (ndiff_b == 0) if not args.allow_changed_kernels else (len(g1) == len(gb) and len(g1) > 20)
        ok_b = (rc_b == 0 and parity_req and dec_delta >= -args.max_regression_pct and pre_delta >= -args.max_regression_pct)
        record("S9b.baseline_regression_gate", ok_b,
               f"ndiff={ndiff_b}{'(kernel-upgrade)' if args.allow_changed_kernels else ''}, dec={tps_b:.2f}->{tps1:.2f} ({dec_delta:+.1f}%), pre={pre_b:.1f}->{pre1:.1f} ({pre_delta:+.1f}%)", dt_b)

    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    summary = {"passed": passed, "total": total, "all_pass": passed == total, "results": results}
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(f"\n=== RELEASE SMOKE MATRIX: {passed}/{total} PASSED (receipt -> {args.out_json}) ===")
    sys.exit(0 if passed == total else 1)

if __name__ == "__main__":
    main()
