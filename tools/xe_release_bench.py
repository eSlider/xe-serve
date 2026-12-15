#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Cross-release before/after benchmark tool for xe-serve upgrades.

Run BEFORE upgrading (e.g. on v0.13.0) and AFTER upgrading (e.g. on v0.14.0)
with real model-card sampling across serial, speculative, long-context,
concurrent serving, layer-sliced prefill, prefix-cache, and VRAM/capacity
scenarios, then compare the two JSON receipts side-by-side.

The compare command matches concurrent prefill runs by layer slice. Older builds
without the option contribute only the default run. The report command shows
the effect of slicing within one build. Local JSON retains diagnostic measurements.
Public speed figures require sampling with T > 0, 0 < P <= 1 and K = 0 or K >= 2.

Usage:
  python3 tools/xe_release_bench.py run --model <dir> [--dflash <dir>] --out before.json
  # ... upgrade xe-serve ...
  python3 tools/xe_release_bench.py run --model <dir> [--dflash <dir>] --out after.json
  python3 tools/xe_release_bench.py compare before.json after.json [--markdown]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Default real-world model-card sampling (Qwen4-35B-A3B recommended sampling).
DEFAULT_TEMP = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20
DEFAULT_SEED = 42

S6_SCENARIOS = (("S6a_tbt_stall_default", 0), ("S6b_tbt_stall_layer_slice2", 2))
SAMPLING_REQUIREMENTS = "model-card sampling with T > 0, 0 < P <= 1 and either K = 0 or K >= 2"

SHORT_CODE_PROMPT = (
    "Design a clean, production-grade C++20 bounded MPMC ring buffer with "
    "wait-free enqueue/dequeue fast paths, cache-line padding to avoid false "
    "sharing, and clear memory ordering rationale. Show the header and explain "
    "each atomic ordering choice concisely."
)

CONCURRENT_PROMPTS = [
    "Explain how Linux demand paging interacts with mmap and page cache eviction in 6 concise bullets.",
    "Write a concise Python async HTTP rate limiter using a token bucket with burst support.",
    "Compare BF16, INT8 per-head, and asymmetric K8V4 KV-cache quantization trade-offs for long-context LLMs.",
    "Write a clean Rust iterator adapter that yields sliding windows of size k over a slice.",
    "Explain how speculative decoding rejection sampling preserves the exact target distribution.",
    "Design a lock-free single-producer single-consumer queue in C++20 and verify acquire/release semantics.",
    "Summarize the key differences between tensor parallelism, pipeline parallelism, and expert parallelism.",
    "Write a SQL query using window functions to compute 7-day rolling p95 latency per service.",
]


def make_long_prompt(target_tokens: int) -> str:
    """Deterministic synthetic technical log/spec prompt of ~target_tokens."""
    # ~18 tokens per line on Qwen/Gemma/Llama tokenizers.
    return make_long_prompt_lines(max(20, target_tokens // 18))


def make_long_prompt_lines(n_lines: int) -> str:
    """The make_long_prompt() text with an exact number of log lines (the context sweep fits this to a token budget)."""
    lines = [
        "SYSTEM ARCHITECTURE AUDIT LOG (read carefully and answer the final question concisely):"
    ]
    for i in range(n_lines):
        svc = f"svc_{i % 19:02d}"
        lat = 11.4 + (i * 7 % 43) * 0.3
        mem = 256 + (i * 29 % 1024)
        lines.append(
            f"- entry={i:05d} service={svc} shard={i % 8} p99_ms={lat:.1f} "
            f"rss_mb={mem} status=ok checksum={(i * 2654435761) & 0xFFFF:04x}"
        )
    lines.append(
        "QUESTION: Summarize the top 3 recurring structural fields in this log "
        "and propose a compact binary wire framing layout in 5 short bullet points."
    )
    return "\n".join(lines)


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def fmt_sse_p95(row: Dict[str, Any]) -> str:
    gap = row.get("tbt_p95_ms")
    return f"{gap} ms" if gap is not None else "n/a"


def parse_version(text: str) -> str:
    m = re.search(r"xe-serve\s+([0-9]+\.[0-9]+\.[0-9]+[^\s]*)", text)
    if m:
        return m.group(1)
    first = text.strip().splitlines()
    return first[0].strip() if first else "unknown"


def version_tuple(v: str) -> Tuple[int, int, int]:
    """Parse semantic version string into an integer (major, minor, patch) tuple."""
    m = re.match(r"^\s*v?(\d+)\.(\d+)\.(\d+)", v or "")
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def probe_binary(bin_path: str) -> Dict[str, Any]:
    """Detect xe-serve version and supported CLI flags without touching GPU."""
    ver_proc = subprocess.run(
        [bin_path, "--version"], capture_output=True, text=True, timeout=15
    )
    help_proc = subprocess.run(
        [bin_path, "--help"], capture_output=True, text=True, timeout=15
    )
    help_txt = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    version = parse_version((ver_proc.stdout or "") + "\n" + (ver_proc.stderr or "") + "\n" + help_txt)
    caps = {
        "k8v4": "k8v4" in help_txt,
        "prefill_layer_slice": "--prefill-layer-slice" in help_txt,
        "nvme_prefix_cache": "--prefix-cache-nvme-dir" in help_txt,
        "tp_collective_dtype": "--tp-collective-dtype" in help_txt,
        "vision_residency": "--vision-residency" in help_txt,
        "gdn_sstate_bf16": version_tuple(version) >= (0, 14, 0) or "k8v4" in help_txt,
        "dflash_c16": "k8v4" in help_txt and "--prefill-layer-slice" in help_txt,
    }
    return {"bin": bin_path, "version": version, "capabilities": caps}


def parse_cli_metrics(output: str) -> Dict[str, Any]:
    """Parse prefill, decode, VRAM, GPU, KV, and MoE metrics from xe-serve logs."""
    res: Dict[str, Any] = {}
    m_gpu = re.search(
        r"\[L0\]\s+Device\s+\d+:\s+([^\n]+?)\s+\([^)]*arch=([^\s,)]+)[^)]*VRAM=([0-9.]+)\s*GiB\)",
        output,
    )
    if m_gpu:
        res["gpu_name"] = m_gpu.group(1).strip()
        res["gpu_arch"] = m_gpu.group(2).strip()
        res["gpu_vram_gib"] = float(m_gpu.group(3))

    m_pre = re.search(
        r"\[prefill\]\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)",
        output,
    )
    if m_pre:
        res["prompt_tokens"] = int(m_pre.group(1))
        res["prefill_ms"] = float(m_pre.group(2))
        res["prefill_tps"] = float(m_pre.group(3))

    m_dec = re.search(
        r"\[decode\]\s+(\d+)\s+tokens(?:\s+\((\d+)\s+steps(?:,\s+avg\s+([0-9.]+)\s+tok/step)?\))?\s+in\s+([0-9.]+)\s+ms\s*->\s*([0-9.]+)\s+tok/s",
        output,
    )
    if m_dec:
        res["gen_tokens"] = int(m_dec.group(1))
        if m_dec.group(2):
            res["decode_steps"] = int(m_dec.group(2))
        if m_dec.group(3):
            res["avg_tok_per_step"] = float(m_dec.group(3))
        elif res.get("decode_steps", 0) > 0:
            res["avg_tok_per_step"] = round(res["gen_tokens"] / res["decode_steps"], 2)
        res["decode_ms"] = float(m_dec.group(4))
        res["decode_tps"] = float(m_dec.group(5))

    # Speculative stats share one shape across drafters ("[mtp-K3: drafted=.. accepted=.. accept_rate=..%",
    # "[mtp-g4-K3: ...", "[dflash2-K7: ...", "[suffix-draft: ..."). Read them from the same [decode] line as the
    # throughput above, so model text or another section of the log can never supply them.
    if m_dec:
        line_end = output.find("\n", m_dec.end())
        dec_line = output[m_dec.start(): len(output) if line_end < 0 else line_end]
        spec = re.search(r"drafted=(\d+)\s+accepted=(\d+)\s+accept_rate=([0-9.]+)%", dec_line)
        if spec:
            res["spec_drafted"] = int(spec.group(1))
            res["spec_accepted"] = int(spec.group(2))
            res["accept_rate_pct"] = float(spec.group(3))

    m_w = re.search(r"VRAM weights=([0-9.]+)\s*GiB", output)
    if m_w:
        res["vram_weights_gib"] = float(m_w.group(1))

    m_tot = re.search(
        r"Total VRAM allocated\s*\(([^)]+)\):\s*([0-9.]+)\s*GiB",
        output,
    )
    if m_tot:
        res["vram_alloc_detail"] = m_tot.group(1).strip()
        res["vram_allocated_gib"] = float(m_tot.group(2))
        m_kv = re.search(r"kv=([^\s,)]+)", m_tot.group(1))
        if m_kv:
            res["kv_mode"] = m_kv.group(1)
        m_pool = re.search(r"pool<=([0-9.]+)\s*GiB", m_tot.group(1))
        if m_pool:
            res["kv_pool_max_gib"] = float(m_pool.group(1))

    m_scr = re.search(r"Shared phase scratch arena:\s*([0-9.]+)\s*MiB", output)
    if m_scr:
        res["scratch_mib"] = float(m_scr.group(1))

    m_mc = re.search(r"\[moe-cache\]\s+K=(\d+)\s+of\s+(\d+).*VRAM\s+([0-9.]+)\s+GiB", output)
    if m_mc:
        res["moe_cache_slots_per_layer"] = int(m_mc.group(1))
        res["moe_cache_vram_gib"] = float(m_mc.group(3))

    m_gdn = re.search(r"GDN S_state.*?([0-9.]+)\s*MiB", output, re.IGNORECASE)
    if m_gdn:
        res["gdn_sstate_mib"] = float(m_gdn.group(1))

    return res


def detect_model_family(model_dir: str) -> Dict[str, Any]:
    cfg_path = Path(model_dir) / "config.json"
    info: Dict[str, Any] = {
        "model_dir": str(model_dir),
        "model_name": Path(model_dir).name,
        "model_type": "unknown",
        "is_qwen3_hybrid": False,
        "native_mtp_layers": 0,
        "mtp_weights_present": None,
    }
    if not cfg_path.is_file():
        return info
    try:
        cfg = json.loads(cfg_path.read_text())
        tc = cfg.get("text_config", cfg)
        info["model_type"] = cfg.get("model_type") or tc.get("model_type") or "unknown"
        info["is_qwen3_hybrid"] = str(info["model_type"]).lower() in ("qwen3_5", "qwen3_5_text")
        # Native MTP head declared by the checkpoint (Qwen3.5/3.8 hybrids); S2 and the MTP sweep run only then.
        for src in (tc, cfg):
            for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
                val = src.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > info["native_mtp_layers"]:
                    info["native_mtp_layers"] = val
        # A declaration alone is not enough: a converter may strip the mtp.* tensors. When the shard index lists
        # tensors, record whether any mtp.* weight is present (None when there is no index to check).
        idx_path = Path(model_dir) / "model.safetensors.index.json"
        info["mtp_weights_present"] = None
        if idx_path.is_file():
            try:
                wm = json.loads(idx_path.read_text()).get("weight_map")
                if not isinstance(wm, dict):
                    raise ValueError("weight_map is not an object")
                info["mtp_weights_present"] = any(k.startswith("mtp.") or ".mtp." in k for k in wm)
            except Exception:
                # Fail closed: an unreadable index does not prove the MTP tensors exist.
                info["mtp_weights_present"] = False
                info["shard_index_error"] = True
        info["num_hidden_layers"] = tc.get("num_hidden_layers")
        info["max_position_embeddings"] = tc.get("max_position_embeddings") or cfg.get("max_position_embeddings")
        info["hidden_size"] = tc.get("hidden_size")
        layer_types = tc.get("layer_types") or []
        info["num_linear_layers"] = sum(1 for t in layer_types if t == "linear_attention")
        info["num_full_attn_layers"] = sum(1 for t in layer_types if t != "linear_attention")
        info["linear_num_value_heads"] = tc.get("linear_num_value_heads") or 32
    except Exception:
        pass
    return info


def estimate_qwen4_vram_capacity(
    gpu_vram_gib: float,
    weights_gib: float,
    reserve_gib: float = 1.0,
    num_full_layers: int = 10,
    num_linear_layers: int = 30,
    linear_num_value_heads: int = 32,
    kv_heads: int = 2,
    head_dim: int = 256,
    max_pos: int = 1048576,
    with_mtp: bool = True,
) -> Dict[str, Any]:
    """Compute Qwen4-35B-A3B KV capacity (with 2 MiB paged chunk rounding) & GDN state footprint."""
    if gpu_vram_gib <= 0 or weights_gib <= 0:
        return {}
    # Account for ~1.0 GiB driver reserve + ~1.05 GiB scratch/arena/GDN/MTP runtime overhead
    # (matches test_q4_asymmetric_kv_cpu: INT8 max 991,232 tok vs k8v4 max 1,048,576 tok on 30.30 GiB B70).
    usable_gib = max(0.0, gpu_vram_gib - weights_gib - reserve_gib - 1.05)
    usable_bytes = int(usable_gib * (1024.0 ** 3))
    kv_layers = num_full_layers + (1 if with_mtp else 0)
    chunk = 2 * 1024 * 1024

    def round2m(n: int) -> int:
        return ((n + chunk - 1) // chunk) * chunk if n > 0 else 0

    def slot_bytes(mode: str, seq: int) -> int:
        idx_b = round2m(((seq + 3) // 4) * 128 * 2)
        if mode == "bf16":
            kv_b = round2m(seq * kv_heads * head_dim * 2)
            return kv_layers * (2 * kv_b + idx_b)
        if mode == "int8":
            kv_b = round2m(seq * kv_heads * head_dim)
            sc_b = round2m(seq * kv_heads * 4)
            return kv_layers * (2 * kv_b + 2 * sc_b + idx_b)
        # k8v4: K=INT8, V=Manifold4b (half bytes + 4-row sink)
        k_b = round2m(seq * kv_heads * head_dim)
        ks_b = round2m(seq * kv_heads * 4)
        v_b = round2m(seq * kv_heads * (head_dim // 2))
        vs_b = round2m(seq * kv_heads * 4)
        return kv_layers * (k_b + ks_b + v_b + vs_b + idx_b)

    max_ctx = {}
    for mode in ("bf16", "int8", "k8v4"):
        lo, hi = 0, max_pos // 4096
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if slot_bytes(mode, mid * 4096) <= usable_bytes:
                lo = mid
            else:
                hi = mid - 1
        max_ctx[mode] = lo * 4096
    # GDN S_state per slot: 30 linear layers * 32 v_heads * 128 * 128 * sizeof(dtype) = 60 MiB FP32 / 30 MiB BF16
    gdn_fp32_mib = num_linear_layers * linear_num_value_heads * 128 * 128 * 4 / (1024.0 ** 2)
    gdn_bf16_mib = gdn_fp32_mib / 2.0
    return {
        "usable_kv_gib": round(usable_gib, 2),
        "max_ctx_bf16": max_ctx["bf16"],
        "max_ctx_int8": max_ctx["int8"],
        "max_ctx_k8v4": max_ctx["k8v4"],
        "gdn_sstate_fp32_mib_per_slot": round(gdn_fp32_mib, 1),
        "gdn_sstate_bf16_mib_per_slot": round(gdn_bf16_mib, 1),
    }


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_server_ready(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def stream_chat_request(
    port: int,
    prompt: str,
    max_tokens: int,
    temp: float,
    top_p: float,
    top_k: int,
    seed: int,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    """Use server token counts and measure client-visible SSE text arrival times."""
    payload = {
        "model": "xe-serve",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
    }
    body = json.dumps(payload).encode("utf-8")
    t_start = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    status = 0
    chunk_times: List[float] = []
    finished = False
    usage = None
    timings = {}
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            return {"ok": False, "status": status, "error": resp.read(300).decode("utf-8", errors="replace")}
        while True:
            raw = resp.readline()
            if not raw:
                raise ValueError("SSE stream ended before [DONE]")
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if not isinstance(obj, dict) or "error" in obj:
                raise ValueError(f"SSE error: {str(obj)[:300]}")
            if obj.get("usage") is not None:
                if usage is not None or not isinstance(obj["usage"], dict):
                    raise ValueError("Invalid or duplicate SSE usage")
                usage = obj["usage"]
                timings = obj.get("timings") or {}
            choices = obj.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1 or (choices and not isinstance(choices[0], dict)):
                raise ValueError("Invalid SSE choices")
            if choices:
                if finished:
                    raise ValueError("SSE choice after finish")
                reason = choices[0].get("finish_reason")
                if reason is not None:
                    if reason not in ("stop", "length"):
                        raise ValueError(f"Unexpected SSE finish reason: {reason}")
                    finished = True
                delta = choices[0].get("delta", {})
                if not isinstance(delta, dict):
                    raise ValueError("Invalid SSE delta")
                parts = (delta.get("content"), delta.get("reasoning_content"))
                if any(part is not None and not isinstance(part, str) for part in parts):
                    raise ValueError("Invalid SSE text")
                if any(parts):
                    chunk_times.append(time.perf_counter())
        t_end = time.perf_counter()
        if not finished:
            raise ValueError("Missing SSE finish reason")
        if not chunk_times:
            raise ValueError("No text or reasoning deltas")
        if not usage or any(type(usage.get(k)) is not int or usage[k] <= 0
                            for k in ("completion_tokens", "prompt_tokens")):
            raise ValueError("Missing or invalid SSE token usage")
        comp_toks, prompt_toks = usage["completion_tokens"], usage["prompt_tokens"]
        details = usage.get("prompt_tokens_details") or {}
        if not isinstance(details, dict):
            raise ValueError("Invalid SSE prompt token details")
        cached_toks = details.get("cached_tokens")
        if cached_toks is not None and (type(cached_toks) is not int or not 0 <= cached_toks <= prompt_toks):
            raise ValueError("Invalid SSE cached_tokens")
    except (OSError, http.client.HTTPException, ValueError) as exc:
        return {"ok": False, "status": status, "error": str(exc)[:300]}
    finally:
        conn.close()

    ttft_ms = (chunk_times[0] - t_start) * 1000.0
    # Keep v1 tbt_* field names for compatibility. SSE deltas can merge or hide tokens.
    tbts_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    decode_tps = timings.get("predicted_per_second") if isinstance(timings, dict) else None
    # The first delta may contain multiple tokens. Only the server knows the decode interval.
    if type(decode_tps) not in (float, int) or not 0 < decode_tps < math.inf:
        decode_tps = None
    return {
        "ok": True,
        "status": 200,
        "request_start": t_start,
        "first_delta": chunk_times[0],
        "last_delta": chunk_times[-1],
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round((t_end - t_start) * 1000.0, 2),
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "tbt_p50_ms": round(percentile(tbts_ms, 50), 2) if tbts_ms else None,
        "tbt_p95_ms": round(percentile(tbts_ms, 95), 2) if tbts_ms else None,
        "tbt_p99_ms": round(percentile(tbts_ms, 99), 2) if tbts_ms else None,
        "tbt_max_ms": round(max(tbts_ms), 2) if tbts_ms else None,
    }


def run_cli_scenario(
    bin_path: str,
    base_args: List[str],
    extra_args: List[str],
    prompt: str,
    max_tokens: int,
    sampling_args: List[str],
    repeats: int = 2,
    extra_env: Optional[Dict[str, str]] = None,
    timeout_s: int = 300,
) -> Dict[str, Any]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    runs: List[Dict[str, Any]] = []
    for rep in range(repeats):
        cmd = [
            bin_path,
            *base_args,
            *extra_args,
            *sampling_args,
            "--max-tokens",
            str(max_tokens),
            "--chat",
            prompt,
        ]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            runs.append({"returncode": -1, "wall_s": round(time.perf_counter() - t0, 2),
                         "error": f"timeout after {timeout_s}s"})
            break
        dt = time.perf_counter() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = parse_cli_metrics(combined)
        m["returncode"] = proc.returncode
        m["wall_s"] = round(dt, 2)
        if proc.returncode != 0:
            m["error"] = combined[-400:].strip()
        runs.append(m)
        if proc.returncode != 0:
            break

    ok_runs = [r for r in runs if r.get("returncode") == 0 and "decode_tps" in r]
    if not ok_runs:
        return {"status": "error", "runs": runs, "failed_runs": len(runs),
                "error": runs[-1].get("error", "failed") if runs else "no runs"}

    dec_vals = [r["decode_tps"] for r in ok_runs]
    pre_vals = [r["prefill_tps"] for r in ok_runs if "prefill_tps" in r]
    pre_ms_vals = [r["prefill_ms"] for r in ok_runs if "prefill_ms" in r]
    ref = ok_runs[-1]
    out: Dict[str, Any] = {
        "status": "ok",
        "repeats": len(ok_runs),
        "decode_tps_median": round(statistics.median(dec_vals), 2),
        "decode_tps_runs": [round(x, 2) for x in dec_vals],
        "prefill_tps_median": round(statistics.median(pre_vals), 1) if pre_vals else 0.0,
        "prefill_ms_median": round(statistics.median(pre_ms_vals), 1) if pre_ms_vals else 0.0,
        "prompt_tokens": ref.get("prompt_tokens", 0),
        "gen_tokens": ref.get("gen_tokens", 0),
    }
    out["spec_drafted_runs"] = [int(r.get("spec_drafted") or 0) for r in ok_runs]
    failed = [r for r in runs if r not in ok_runs]
    if failed:
        out["failed_runs"] = len(failed)
        out["error"] = failed[-1].get("error", "failed")
    acc_vals = [r["accept_rate_pct"] for r in ok_runs if "accept_rate_pct" in r]
    if acc_vals:
        out["accept_rate_pct_median"] = round(statistics.median(acc_vals), 1)
        out["accept_rate_pct_runs"] = [round(x, 1) for x in acc_vals]
    for k in (
        "avg_tok_per_step",
        "spec_drafted",
        "vram_weights_gib",
        "vram_allocated_gib",
        "kv_mode",
        "kv_pool_max_gib",
        "scratch_mib",
        "gpu_name",
        "gpu_arch",
        "gpu_vram_gib",
        "moe_cache_vram_gib",
    ):
        if k in ref:
            out[k] = ref[k]
    return out


def run_serve_concurrent_scenario(
    bin_path: str,
    base_args: List[str],
    serve_extra: List[str],
    concurrency: int,
    max_tokens: int,
    temp: float,
    top_p: float,
    top_k: int,
    seed: int,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    port = find_free_port()
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = [
        bin_path,
        "serve",
        *base_args,
        "--max-concurrent",
        str(concurrency),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *serve_extra,
    ]
    log_fd, log_path = tempfile.mkstemp(prefix="xe_bench_srv_", suffix=".log")
    os.close(log_fd)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            if not wait_server_ready(port, proc, timeout_s=240.0):
                tail = Path(log_path).read_text(errors="replace")[-400:]
                return {"status": "error", "error": f"server failed to start: {tail}"}
            # Warmup 1 short request
            stream_chat_request(port, "Say ok.", 8, temp, top_p, top_k, seed)
            t0 = time.perf_counter()
            results: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                futs = [
                    ex.submit(
                        stream_chat_request,
                        port,
                        CONCURRENT_PROMPTS[i % len(CONCURRENT_PROMPTS)],
                        max_tokens,
                        temp,
                        top_p,
                        top_k,
                        seed + i,
                    )
                    for i in range(concurrency)
                ]
                for f in concurrent.futures.as_completed(futs):
                    results.append(f.result())
            wall_s = max(1e-6, time.perf_counter() - t0)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    srv_log = Path(log_path).read_text(errors="replace")
    try:
        os.remove(log_path)
    except OSError:
        pass

    ok = [r for r in results if r.get("ok")]
    if len(ok) != concurrency:
        failed = [r for r in results if not r.get("ok")]
        return {"status": "error", "ok_count": len(ok), "concurrency": concurrency, "error": str(failed[:2])}
    total_toks = sum(r["completion_tokens"] for r in ok)
    agg_tps = total_toks / wall_s
    parsed = parse_cli_metrics(srv_log)
    # Keep aggregate throughput even when a slot lacks server timings or SSE gaps.
    have_rates = all(r["decode_tps"] is not None for r in ok)
    have_gaps = all(r["tbt_p95_ms"] is not None for r in ok)
    out = {
        "status": "ok",
        "concurrency": concurrency,
        "total_tokens": total_toks,
        "wall_s": round(wall_s, 2),
        "aggregate_tps": round(agg_tps, 2),
        "per_slot_tps_median": round(statistics.median(r["decode_tps"] for r in ok), 2) if have_rates else None,
        "ttft_p50_ms": round(percentile([r["ttft_ms"] for r in ok], 50), 1),
        "ttft_p95_ms": round(percentile([r["ttft_ms"] for r in ok], 95), 1),
        "tbt_p95_ms": round(percentile([r["tbt_p95_ms"] for r in ok], 95), 2) if have_gaps else None,
        "tbt_p99_ms": round(percentile([r["tbt_p99_ms"] for r in ok], 99), 2) if have_gaps else None,
    }
    if "vram_allocated_gib" in parsed:
        out["vram_allocated_gib"] = parsed["vram_allocated_gib"]
    return out


def run_layer_slice_tbt_scenario(
    bin_path: str,
    base_args: List[str],
    serve_extra: List[str],
    slice_layers: int,
    temp: float,
    top_p: float,
    top_k: int,
    seed: int,
    *,
    supports_slice: bool = False,
) -> Dict[str, Any]:
    """Measure gaps in streamed text during a concurrent long prefill."""
    port = find_free_port()
    extra = list(serve_extra)
    # Override XE_PREFILL_LAYER_SLICE even for the baseline. Older binaries
    # lack this flag entirely and can only run the default scenario.
    if supports_slice or slice_layers > 0:
        extra += ["--prefill-layer-slice", str(slice_layers)]
    cmd = [
        bin_path,
        "serve",
        *base_args,
        "--max-concurrent",
        "2",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *extra,
    ]
    log_fd, log_path = tempfile.mkstemp(prefix="xe_bench_slice_", suffix=".log")
    os.close(log_fd)
    long_prompt = make_long_prompt(8192)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            if not wait_server_ready(port, proc, timeout_s=240.0):
                tail = Path(log_path).read_text(errors="replace")[-400:]
                return {"status": "error", "error": f"server failed to start: {tail}"}
            stream_chat_request(port, "Hi", 4, temp, top_p, top_k, seed)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                dec_fut = ex.submit(
                    stream_chat_request, port, SHORT_CODE_PROMPT, 220, temp, top_p, top_k, seed
                )
                time.sleep(0.35)  # let decode enter steady state, then hit with 8K prefill
                pre_fut = ex.submit(
                    stream_chat_request, port, long_prompt, 16, temp, top_p, top_k, seed + 1
                )
                dec_res = dec_fut.result()
                pre_res = pre_fut.result()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    try:
        os.remove(log_path)
    except OSError:
        pass
    if not dec_res.get("ok") or not pre_res.get("ok"):
        return {"status": "error", "decode": dec_res, "prefill": pre_res}
    if not dec_res["first_delta"] < pre_res["request_start"] < dec_res["last_delta"]:
        return {"status": "error", "error": "Prefill request did not start during streamed decode"}
    return {
        "status": "ok",
        "slice_layers": slice_layers,
        "decode_tps": dec_res["decode_tps"],
        "tbt_p50_ms": dec_res["tbt_p50_ms"],
        "tbt_p95_ms": dec_res["tbt_p95_ms"],
        "tbt_p99_ms": dec_res["tbt_p99_ms"],
        "tbt_max_ms": dec_res["tbt_max_ms"],
        "interfering_prompt_tokens": pre_res["prompt_tokens"],
        "interfering_ttft_ms": pre_res["ttft_ms"],
    }


def run_prefix_cache_scenario(
    bin_path: str,
    base_args: List[str],
    serve_extra: List[str],
    prompt_tokens_target: int,
    temp: float,
    top_p: float,
    top_k: int,
    seed: int,
) -> Dict[str, Any]:
    """Measure cold vs warm prefix-cache return TTFT over HTTP."""
    port = find_free_port()
    cmd = [
        bin_path,
        "serve",
        *base_args,
        "--max-concurrent",
        "2",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *serve_extra,
    ]
    log_fd, log_path = tempfile.mkstemp(prefix="xe_bench_pfx_", suffix=".log")
    os.close(log_fd)
    base_prefix = make_long_prompt(prompt_tokens_target)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            if not wait_server_ready(port, proc, timeout_s=240.0):
                tail = Path(log_path).read_text(errors="replace")[-400:]
                return {"status": "error", "error": f"server failed to start: {tail}"}
            cold = stream_chat_request(port, base_prefix + "\nPart A: list 3 risks.", 24, temp, top_p, top_k, seed)
            warm = stream_chat_request(port, base_prefix + "\nPart B: list 3 mitigations.", 24, temp, top_p, top_k, seed + 1)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    try:
        os.remove(log_path)
    except OSError:
        pass
    if not cold.get("ok") or not warm.get("ok"):
        return {"status": "error", "cold": cold, "warm": warm}
    if cold["cached_tokens"] != 0 or not warm["cached_tokens"]:
        return {"status": "error", "error": "Expected a cold request followed by a confirmed cache hit",
                "cold_cached_tokens": cold["cached_tokens"], "warm_cached_tokens": warm["cached_tokens"]}
    speedup = cold["ttft_ms"] / max(1e-3, warm["ttft_ms"])
    return {
        "status": "ok",
        "prompt_tokens": warm["prompt_tokens"],
        "cached_tokens": warm["cached_tokens"],
        "cold_ttft_ms": cold["ttft_ms"],
        "warm_ttft_ms": warm["ttft_ms"],
        "ttft_speedup_x": round(speedup, 2),
    }


def parse_depths(spec: str) -> List[int]:
    """'4096,16k,262144' -> [4096, 16384, 262144] (sorted, unique; 'k' = 1024)."""
    out: List[int] = []
    for raw in (spec or "").split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        mult = 1024 if tok.endswith("k") else 1
        val = int(tok[:-1] if tok.endswith("k") else tok) * mult
        if val <= 0:
            raise ValueError(f"invalid --ctx-sweep depth: {raw!r}")
        out.append(val)
    return sorted(set(out))


def round_up(n: int, multiple: int) -> int:
    return ((n + multiple - 1) // multiple) * multiple


def sweep_server_max_seq(depths: List[int], gen_tokens: int, max_ctx: int) -> int:
    """Server --max-seq for a sweep: deepest point + output + margin, capped at the model's context window."""
    want = round_up(max(depths) + gen_tokens + 1024, 1024)
    return min(want, max_ctx) if max_ctx > 0 else want


def sweep_budget(depth: int, server_max_seq: int, gen_tokens: int, margin: int = 64) -> int:
    """Largest prompt (incl. chat template) for one sweep point that still leaves room for the output."""
    return max(0, min(depth, server_max_seq - gen_tokens - margin))


def fit_long_prompt(count_fn, budget: int, max_iter: int = 8) -> Tuple[Optional[str], int]:
    """make_long_prompt_lines() text whose templated token count is <= budget and close to it.

    count_fn(prompt) returns the server's chat-templated token count (POST /tokenize with messages), so the fit
    holds for any tokenizer and chat template. Returns (None, minimum_count) when even the shortest prompt is too long.
    """
    n_lo = 1
    c_lo = count_fn(make_long_prompt_lines(n_lo))
    if c_lo > budget:
        return None, c_lo
    c_cal = count_fn(make_long_prompt_lines(n_lo + 400))
    per_line = max(1e-3, (c_cal - c_lo) / 400.0)
    best_n, best_c = n_lo, c_lo
    n = n_lo + int((budget - c_lo) / per_line)
    for _ in range(max_iter):
        n = max(n_lo, n)
        c = count_fn(make_long_prompt_lines(n))
        if c <= budget:
            if c > best_c:
                best_n, best_c = n, c
            if budget - c <= max(64.0, 2.0 * per_line):
                break
            n += max(1, int((budget - c) / per_line))
        else:
            n -= int((c - budget) / per_line) + 1
    return make_long_prompt_lines(best_n), best_c


def http_post_json(port: int, path: str, payload: Dict[str, Any], timeout_s: float) -> Tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(raw)
        except Exception:
            return resp.status, raw[:400]
    finally:
        conn.close()


def parse_chat_timings(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Prefill/decode/acceptance from a non-streaming /v1/chat/completions response ('usage' + 'timings')."""
    def obj_field(src: Any, key: str) -> Dict[str, Any]:
        val = src.get(key) if isinstance(src, dict) else None
        return val if isinstance(val, dict) else {}

    def integer(val: Any) -> Optional[int]:
        return val if type(val) is int else None

    def rate(val: Any, digits: int) -> Optional[float]:
        return round(float(val), digits) if type(val) in (int, float) and math.isfinite(val) else None

    usage, tm = obj_field(obj, "usage"), obj_field(obj, "timings")
    details = obj_field(usage, "prompt_tokens_details")
    # Missing or malformed fields stay None so sweep_point_problem() rejects the point instead of reading 0.
    out: Dict[str, Any] = {
        "prompt_tokens": integer(usage.get("prompt_tokens")),
        "cached_tokens": integer(tm["cache_n"] if "cache_n" in tm else details.get("cached_tokens")),
        "gen_tokens": integer(usage.get("completion_tokens")),
        "prefill_tps": rate(tm.get("prompt_per_second"), 1),
        "decode_tps": rate(tm.get("predicted_per_second"), 2),
    }
    if "cache_n" in tm and "cached_tokens" in details and tm["cache_n"] != details["cached_tokens"]:
        out["cache_conflict"] = [tm["cache_n"], details["cached_tokens"]]
    if "spec_drafted" in tm:
        out["spec_drafted"] = integer(tm.get("spec_drafted"))
        out["spec_accepted"] = integer(tm.get("spec_accepted"))
        out["accept_rate_pct"] = rate(tm.get("spec_accept_rate"), 1)
    return out


def canonical_devices(value: Any, tp: Optional[int] = None) -> Optional[str]:
    """'2, 03' -> '2,3'. None unless every entry is a GPU index, no index repeats and (with tp) the count matches."""
    if not isinstance(value, str):
        return None
    parts = [part.strip() for part in value.split(",")]
    if not all(re.fullmatch(r"[0-9]{1,3}", part) for part in parts):
        return None
    ids = [int(part) for part in parts]
    if len(set(ids)) != len(ids) or (tp is not None and len(ids) != tp):
        return None
    return ",".join(str(i) for i in ids)


def mtp_scenario_result(s2: Dict[str, Any], explicit_weights: bool = False) -> Dict[str, Any]:
    """S2 counts only when every measured repeat drafted; otherwise an error without rates."""
    drafted = s2.get("spec_drafted_runs") or []
    if (not explicit_weights and s2.get("status") == "error"
            and "requires native MTP weights" in str(s2.get("error", ""))):
        # xe-serve found no MTP tensors although config.json declares a head (e.g. no shard index to check).
        return {"status": "unsupported", "note": "checkpoint has no native MTP weights; pass --mtp-weights"}
    if s2.get("status") != "ok" or (drafted and min(drafted) > 0):
        return s2
    out: Dict[str, Any] = {"status": "error", "spec_drafted_runs": drafted,
                           "error": "MTP run reported no drafted tokens in at least one repeat (MTP head not active?)"}
    if "failed_runs" in s2:
        out["failed_runs"] = s2["failed_runs"]
        out["run_error"] = s2.get("error", "")
    return out


def sweep_point_problem(point: Dict[str, Any], fitted: int, expect_mtp: bool) -> str:
    """Why a parsed sweep point is not a valid measurement ('' when it is)."""
    def positive(key: str) -> bool:
        val = point.get(key)
        return type(val) in (int, float) and math.isfinite(val) and val > 0

    if not positive("prefill_tps"):
        return "no prefill timing"
    gen = point.get("gen_tokens")
    if type(gen) is not int or gen < 2 or not positive("decode_tps"):
        return f"no decode step ({gen} generated tokens)"
    if point.get("cache_conflict"):
        return f"cache counts disagree (timings, usage): {point['cache_conflict']}"
    cached = point.get("cached_tokens")
    if type(cached) is not int:
        return "server reported no cache count"
    if cached != 0:
        return f"{cached} prompt tokens came from the prefix cache"
    if point.get("prompt_tokens") != fitted:
        return f"server saw {point.get('prompt_tokens')} prompt tokens, /tokenize said {fitted}"
    if expect_mtp:
        drafted, accepted, pct = point.get("spec_drafted"), point.get("spec_accepted"), point.get("accept_rate_pct")
        if type(drafted) is not int or drafted <= 0:
            return "MTP mode without drafted tokens"
        if type(accepted) is not int or not 0 <= accepted <= drafted:
            return f"inconsistent draft counts ({accepted} accepted of {drafted} drafted)"
        if (type(pct) not in (int, float) or not math.isfinite(pct) or not 0 <= pct <= 100
                or abs(pct - 100.0 * accepted / drafted) > 0.1):
            return f"acceptance rate {pct} does not match {accepted}/{drafted}"
    elif "spec_drafted" in point:
        return "plain mode reported drafted tokens"
    return ""


def run_ctx_sweep_scenario(
    bin_path: str,
    base_args: List[str],
    mode_extra: List[str],
    depths: List[int],
    gen_tokens: int,
    temp: float,
    top_p: float,
    top_k: int,
    seed: int,
    max_ctx: int,
    extra_env: Optional[Dict[str, str]] = None,
    expect_mtp: bool = False,
) -> Dict[str, Any]:
    """Prefill + decode (+ speculative acceptance) across context depths through one HTTP serve process.

    Uses the server instead of the CLI because a long prompt passed as one argv string hits the 128 KiB Linux
    per-argument limit. --no-prefix-cache keeps the shared prompt prefix of the sweep points from being reused;
    every point reports the cached token count so that can be checked.
    """
    eligible = [d for d in depths if not (max_ctx > 0 and d > max_ctx)]
    if not eligible:
        return {"status": "error", "error": f"every sweep depth exceeds max_position_embeddings {max_ctx}",
                "gen_tokens": gen_tokens,
                "points": [{"target_tokens": d, "status": "skipped",
                            "note": f"exceeds max_position_embeddings {max_ctx}"} for d in depths]}
    server_max_seq = sweep_server_max_seq(eligible, gen_tokens, max_ctx)
    port = find_free_port()
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = [
        bin_path, "serve", *base_args,
        "--max-concurrent", "1", "--no-prefix-cache", "--max-seq", str(server_max_seq),
        "--host", "127.0.0.1", "--port", str(port), *mode_extra,
    ]
    sampling = {"temperature": temp, "top_p": top_p, "top_k": top_k, "seed": seed}
    points: List[Dict[str, Any]] = []
    setup_error = ""
    log_fd, log_path = tempfile.mkstemp(prefix="xe_bench_sweep_", suffix=".log")
    os.close(log_fd)
    try:
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            try:
                if not wait_server_ready(port, proc, timeout_s=600.0):
                    setup_error = "server failed to start: " + Path(log_path).read_text(errors="replace")[-400:]
                else:
                    def count_fn(prompt: str) -> int:
                        st, obj = http_post_json(port, "/tokenize",
                                                 {"messages": [{"role": "user", "content": prompt}]}, 600.0)
                        count = obj.get("count") if isinstance(obj, dict) else None
                        if st != 200 or type(count) is not int or count <= 0:
                            raise RuntimeError(f"/tokenize failed ({st}): {str(obj)[:200]}")
                        return count

                    try:
                        st, obj = http_post_json(port, "/v1/chat/completions", {
                            "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 8, **sampling}, 600.0)
                        if st != 200:
                            setup_error = f"warm-up request failed: HTTP {st}: {str(obj)[:300]}"
                    except Exception as e:
                        setup_error = f"warm-up request failed: {e}"[:400]
                    for depth in ([] if setup_error else depths):
                        budget = sweep_budget(depth, server_max_seq, gen_tokens)
                        point: Dict[str, Any] = {"target_tokens": depth, "budget_tokens": budget}
                        if max_ctx > 0 and depth > max_ctx:
                            point.update(status="skipped", note=f"exceeds max_position_embeddings {max_ctx}")
                            points.append(point)
                            continue
                        try:
                            prompt, fitted = fit_long_prompt(count_fn, budget)
                            if prompt is None:
                                point.update(status="skipped",
                                             note=f"shortest prompt has {fitted} tokens > budget {budget}")
                                points.append(point)
                                continue
                            timeout = 300.0 + fitted / 200.0 + gen_tokens * 2.0
                            t0 = time.perf_counter()
                            st, obj = http_post_json(port, "/v1/chat/completions", {
                                "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": gen_tokens, "stream": False, **sampling}, timeout)
                            point["wall_s"] = round(time.perf_counter() - t0, 2)
                            if st != 200 or not isinstance(obj, dict):
                                point.update(status="error", error=f"HTTP {st}: {str(obj)[:300]}")
                            elif "timings" not in obj:
                                point.update(status="error", error="response has no 'timings' (binary too old?)")
                            else:
                                point.update(parse_chat_timings(obj))
                                problem = sweep_point_problem(point, fitted, expect_mtp)
                                point["status"] = "error" if problem else "ok"
                                if problem:
                                    point["error"] = problem
                        except Exception as e:  # one failed depth must not lose the receipt
                            point.update(status="error", error=str(e)[:300])
                        points.append(point)
                        print(f"      depth {depth}: {point.get('status')} prompt={point.get('prompt_tokens', '-')} "
                              f"pre={point.get('prefill_tps', '-')} dec={point.get('decode_tps', '-')} "
                              f"accept={point.get('accept_rate_pct', '-')} {point.get('error', '')}", flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        srv_log = Path(log_path).read_text(errors="replace")
    finally:
        try:
            os.remove(log_path)
        except OSError:
            pass
    if setup_error:
        return {"status": "error", "max_seq": server_max_seq, "gen_tokens": gen_tokens, "points": [],
                "error": setup_error}
    measured = [p for p in points if p.get("status") != "skipped"]
    ok = [p for p in measured if p.get("status") == "ok"]
    out: Dict[str, Any] = {
        "status": "ok" if measured and len(ok) == len(measured) else ("partial" if ok else "error"),
        "max_seq": server_max_seq,
        "gen_tokens": gen_tokens,
        "points": points,
    }
    parsed = parse_cli_metrics(srv_log)
    for k in ("vram_allocated_gib", "vram_weights_gib", "kv_mode", "gpu_name", "gpu_arch", "gpu_vram_gib"):
        if k in parsed:
            out[k] = parsed[k]
    return out


def build_base_args(args: argparse.Namespace) -> List[str]:
    """xe-serve argv shared by every scenario. Without --tp this is exactly the pre-TP argv."""
    tp = int(getattr(args, "tp", 1) or 1)
    base: List[str] = ["--model", args.model]
    if tp > 1:
        devices = getattr(args, "devices", "") or ",".join(str(args.device + r) for r in range(tp))
        base += ["--tp", str(tp), "--devices", devices]
    else:
        base += ["--device", str(args.device)]
    if args.kernels:
        base += ["--kernels", args.kernels]
    if args.no_vision:
        base.append("--no-vision")
    if args.vram_cap:
        base += ["--vram-cap", str(args.vram_cap)]
    if args.moe_cache_slots:
        base += ["--moe-cache-slots", args.moe_cache_slots]
    # --greedy in --extra-args selects the sampling mode (see cmd_run); it is not forwarded as a base flag.
    base += [arg for arg in (args.extra_args or "").split() if arg != "--greedy"]
    return base


def cmd_run(args: argparse.Namespace) -> int:
    bin_path = args.bin or shutil.which("xe-serve") or "./build/xe-serve"
    if not Path(bin_path).exists() and shutil.which(bin_path) is None:
        print(f"ERROR: xe-serve binary not found: {bin_path}", file=sys.stderr)
        return 1

    probe = probe_binary(bin_path)
    if args.label:
        probe["version"] = args.label
    caps = probe["capabilities"]
    model_info = detect_model_family(args.model)
    model_type = str(model_info.get("model_type") or "").lower()
    is_qwen4 = "qwen4" in model_type
    # --max-concurrent > 1 is accepted for exactly these types (xe-serve fails closed otherwise).
    multi_slot = model_type in ("qwen4_moe", "qwen4")
    extra_tokens = (args.extra_args or "").split()
    extra_flags = {t.split("=", 1)[0] for t in extra_tokens}  # "--tp=2" is the flag "--tp"
    mtp_weights = getattr(args, "mtp_weights", "") or ""
    qwen3_mtp = (bool(model_info.get("is_qwen3_hybrid"))
                 and ((int(model_info.get("native_mtp_layers") or 0) > 0 and model_info.get("mtp_weights_present") is not False)
                      or bool(mtp_weights)))
    mtp_capable = args.mtp_k > 0 and (is_qwen4 or qwen3_mtp)
    tp = getattr(args, "tp", 1)
    tp = 1 if tp is None else int(tp)
    devices = getattr(args, "devices", None)
    if devices is not None and not devices.strip():
        # An empty value (e.g. an unset shell variable) must not fall back to GPUs 0..tp-1.
        print("ERROR: --devices is empty; omit it to use --device .. --device+tp-1", file=sys.stderr)
        return 2
    devices = devices or ""
    if tp < 1:
        print("ERROR: --tp must be >= 1", file=sys.stderr)
        return 2
    if args.device < 0 or args.mtp_k < 0:
        print("ERROR: --device and --mtp-k must be >= 0", file=sys.stderr)
        return 2
    if devices and tp == 1:
        print("ERROR: --devices is for --tp > 1; use --device N for a single GPU", file=sys.stderr)
        return 2
    if devices:
        canonical = canonical_devices(devices, tp)
        if not canonical:
            print(f"ERROR: --devices {devices!r} must list exactly --tp {tp} distinct GPU indices", file=sys.stderr)
            return 2
        # Normalized ("2, 03" -> "2,3") so the receipt and xe-serve see the same GPUs.
        args.devices = devices = canonical
    # These have their own options: through --extra-args they would bypass the validation above, reach
    # scenarios that cannot take them (--mtp-weights with --no-mtp), or hide a VRAM-cap simulation.
    clash = sorted(extra_flags & {"--tp", "--devices", "--device", "--pp", "--pp-split", "--model",
                                  "--vram-cap", "--mtp-weights"})
    if clash:
        print(f"ERROR: --extra-args must not set {clash[0]}; use the tool's own options", file=sys.stderr)
        return 2
    # xe-serve reads these from the environment, which every scenario inherits.
    inherited = [v for v in ("XE_VRAM_CAP_GIB", "XE_MTP_WEIGHTS") if v in os.environ]
    if inherited:
        print(f"ERROR: unset {inherited[0]}; use --vram-cap / --mtp-weights so the receipt records it", file=sys.stderr)
        return 2
    if mtp_weights and not mtp_capable:
        print("ERROR: --mtp-weights needs --mtp-k > 0 and a Qwen4 or Qwen3.5/3.8 hybrid checkpoint", file=sys.stderr)
        return 2
    if mtp_weights and "--no-mtp" in extra_flags:
        print("ERROR: --mtp-weights cannot be combined with --no-mtp in --extra-args", file=sys.stderr)
        return 2
    ctx_spec = getattr(args, "ctx_sweep", None)
    try:
        sweep_depths = parse_depths(ctx_spec or "")
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    sweep_tokens = getattr(args, "ctx_sweep_tokens", 256)
    sweep_tokens = 256 if sweep_tokens is None else int(sweep_tokens)
    if ctx_spec is not None and not sweep_depths:
        print("ERROR: --ctx-sweep lists no depth; omit it to skip the sweep", file=sys.stderr)
        return 2
    if sweep_depths and sweep_tokens < 2:
        print("ERROR: --ctx-sweep-tokens must be >= 2 (a decode rate needs at least two generated tokens)", file=sys.stderr)
        return 2

    # The binary gives --greedy precedence over all sampling flags. Keep the
    # receipt and HTTP scenarios consistent when it comes from --extra-args.
    sampling = "greedy" if "--greedy" in extra_tokens else args.sampling
    if sampling == "greedy":
        temp, top_p, top_k = 0.0, 1.0, 0
        sampling_args = ["--greedy"]
    else:
        temp, top_p, top_k = args.temp, args.top_p, args.top_k
        sampling_args = [
            "--temp",
            str(temp),
            "--top-p",
            str(top_p),
            "--top-k",
            str(top_k),
            "--seed",
            str(args.seed),
        ]

    base_args = build_base_args(args)

    max_seq = args.max_seq
    repeats = 1 if args.profile == "quick" else 2
    max_toks = 160 if args.profile == "quick" else 256
    long_toks = 4096 if args.profile == "quick" else (8192 if args.profile == "standard" else 16384)

    print(
        f"=== xe-serve Release Benchmark ({probe['version']}, profile={args.profile}, "
        f"sampling={sampling} T={temp} P={top_p} K={top_k} seed={args.seed}) ===",
        flush=True,
    )
    print(f"Model: {model_info['model_name']} ({model_info['model_type']}) | Caps: {caps}", flush=True)

    scenarios: Dict[str, Any] = {}
    gpu_vram_gib = 0.0
    weights_gib = 0.0
    gpu_name = "unknown"
    gpu_arch = "unknown"

    def capture_hw(res: Dict[str, Any]) -> None:
        nonlocal gpu_vram_gib, weights_gib, gpu_name, gpu_arch
        if res.get("gpu_vram_gib"):
            gpu_vram_gib = res["gpu_vram_gib"]
        if res.get("vram_weights_gib"):
            weights_gib = res["vram_weights_gib"]
        if res.get("gpu_name"):
            gpu_name = res["gpu_name"]
        if res.get("gpu_arch"):
            gpu_arch = res["gpu_arch"]

    # S1: Serial Decode (real model-card sampling)
    print("[S1] Serial decode...", flush=True)
    s1 = run_cli_scenario(
        bin_path,
        base_args,
        ["--max-seq", str(max_seq), "--no-mtp"],
        SHORT_CODE_PROMPT,
        max_toks,
        sampling_args,
        repeats=repeats,
    )
    capture_hw(s1)
    scenarios["S1_serial_sampled"] = s1
    print(f"     -> dec={s1.get('decode_tps_median')} tok/s | pre={s1.get('prefill_tps_median')} tok/s | VRAM={s1.get('vram_allocated_gib')} GiB", flush=True)

    # S2: Built-in MTP (Qwen4, and Qwen3.5/3.8 hybrids whose checkpoint declares a native MTP head)
    if mtp_capable:
        print(f"[S2] MTP-K{args.mtp_k} decode...", flush=True)
        s2 = run_cli_scenario(
            bin_path,
            base_args,
            ["--max-seq", str(max_seq), "--mtp-k", str(args.mtp_k)] + (["--mtp-weights", mtp_weights] if mtp_weights else []),
            SHORT_CODE_PROMPT,
            max_toks,
            sampling_args,
            repeats=repeats,
        )
        # Every measured repeat must have drafted, or the medians would mix MTP and non-MTP runs.
        s2 = mtp_scenario_result(s2, explicit_weights=bool(mtp_weights))
        scenarios["S2_mtp_sampled"] = s2
        print(f"     -> dec={s2.get('decode_tps_median')} tok/s | avg_tok/step={s2.get('avg_tok_per_step')} "
              f"| accept={s2.get('accept_rate_pct_median')}%", flush=True)

    # S3: DFlash-2 / DFlash (when provided)
    if args.dflash:
        print(f"[S3] DFlash K={args.dflash_k} decode...", flush=True)
        s3 = run_cli_scenario(
            bin_path,
            base_args,
            ["--max-seq", str(max_seq), "--dflash", args.dflash, "--dflash-k", str(args.dflash_k)],
            SHORT_CODE_PROMPT,
            max_toks,
            sampling_args,
            repeats=repeats,
        )
        scenarios["S3_dflash_sampled"] = s3
        print(f"     -> dec={s3.get('decode_tps_median')} tok/s | avg_tok/step={s3.get('avg_tok_per_step')}", flush=True)

    # S4: Long-context prefill + decode (BF16 / INT8 KV + v0.14 k8v4 & BF16 GDN S_state)
    long_prompt = make_long_prompt(long_toks)
    print(f"[S4a] Long-context ({long_toks} tok) INT8 KV...", flush=True)
    s4_i8 = run_cli_scenario(
        bin_path,
        base_args,
        ["--max-seq", str(max(max_seq, long_toks + 2048)), "--kv-quant", "int8", "--no-mtp"],
        long_prompt,
        128,
        sampling_args,
        repeats=repeats,
    )
    scenarios["S4a_long_int8_kv"] = s4_i8
    print(f"      -> pre={s4_i8.get('prefill_tps_median')} tok/s | dec={s4_i8.get('decode_tps_median')} tok/s | VRAM={s4_i8.get('vram_allocated_gib')} GiB", flush=True)

    if is_qwen4 and caps["k8v4"] and tp > 1:
        scenarios["S4b_long_k8v4_1m"] = {"status": "unsupported", "note": "--kv-quant k8v4 requires --tp 1"}
    elif is_qwen4 and caps["k8v4"] and not args.moe_cache_slots:
        print(f"[S4b] Long-context ({long_toks} tok) 1M-capable k8v4 asymmetric KV (v0.14+)...", flush=True)
        k8v4_seq = 1048576 if gpu_vram_gib >= 28.0 else max(max_seq, long_toks + 2048)
        s4_k8v4 = run_cli_scenario(
            bin_path,
            base_args,
            ["--max-seq", str(k8v4_seq), "--kv-quant", "k8v4", "--no-mtp"],
            long_prompt,
            128,
            sampling_args,
            repeats=1,
        )
        scenarios["S4b_long_k8v4_1m"] = s4_k8v4
        print(f"      -> pre={s4_k8v4.get('prefill_tps_median')} tok/s | dec={s4_k8v4.get('decode_tps_median')} tok/s | max_seq={k8v4_seq} | VRAM={s4_k8v4.get('vram_allocated_gib')} GiB", flush=True)
    elif is_qwen4:
        scenarios["S4b_long_k8v4_1m"] = {"status": "unsupported", "note": "requires xe-serve v0.14.0+ (--kv-quant k8v4)"}

    if is_qwen4 and caps["gdn_sstate_bf16"]:
        print(f"[S4c] Long-context ({long_toks} tok) opt-in BF16 GDN S_state (2x less state VRAM)...", flush=True)
        s4_bf16s = run_cli_scenario(
            bin_path,
            base_args,
            ["--max-seq", str(max(max_seq, long_toks + 2048)), "--kv-quant", "int8", "--no-mtp"],
            long_prompt,
            128,
            sampling_args,
            repeats=1,
            extra_env={"XE_GDN_SSTATE": "bf16"},
        )
        scenarios["S4c_long_gdn_bf16_sstate"] = s4_bf16s
        print(f"      -> pre={s4_bf16s.get('prefill_tps_median')} tok/s | dec={s4_bf16s.get('decode_tps_median')} tok/s | VRAM={s4_bf16s.get('vram_allocated_gib')} GiB", flush=True)
    elif is_qwen4:
        scenarios["S4c_long_gdn_bf16_sstate"] = {"status": "unsupported", "note": "requires xe-serve v0.14.0+ (XE_GDN_SSTATE=bf16)"}

    # S5..S7: Concurrent serve, layer-sliced TBT, and prefix cache (standard / monster)
    if args.profile in ("standard", "monster"):
        serve_c = 8 if gpu_vram_gib >= 20.0 else 4
        if not multi_slot:
            scenarios["S5a_serve_plain_concurrent"] = {
                "status": "unsupported",
                "note": f"--max-concurrent > 1 is supported on qwen4_moe / qwen4 only (model_type={model_info.get('model_type')})",
            }
        else:
            print(f"[S5a] Concurrent HTTP serve C={serve_c} plain...", flush=True)
            s5a = run_serve_concurrent_scenario(
                bin_path,
                base_args,
                ["--max-seq", str(max_seq), "--kv-quant", "int8", "--no-mtp"],
                serve_c,
                128,
                temp,
                top_p,
                top_k,
                args.seed,
            )
            scenarios["S5a_serve_plain_concurrent"] = s5a
            print(f"      -> agg={s5a.get('aggregate_tps')} tok/s | p95 SSE gap={fmt_sse_p95(s5a)}", flush=True)

        if args.dflash and is_qwen4:
            df_c = 8 if (caps["dflash_c16"] and gpu_vram_gib >= 22.0) else (4 if gpu_vram_gib >= 20.0 else 2)
            print(f"[S5b] Concurrent HTTP serve C={df_c} DFlash-2 swarm...", flush=True)
            s5b = run_serve_concurrent_scenario(
                bin_path,
                base_args,
                ["--max-seq", str(max_seq), "--kv-quant", "int8", "--dflash", args.dflash, "--dflash-k", str(args.dflash_k)],
                df_c,
                128,
                temp,
                top_p,
                top_k,
                args.seed,
            )
            scenarios["S5b_serve_dflash_concurrent"] = s5b
            print(f"      -> agg={s5b.get('aggregate_tps')} tok/s | C={df_c}", flush=True)

        if is_qwen4:
            print("[S6a] SSE gaps during concurrent prefill (default, slice=off)...", flush=True)
            s6_off = run_layer_slice_tbt_scenario(
                bin_path, base_args, ["--max-seq", str(max_seq), "--kv-quant", "int8", "--no-mtp"],
                0, temp, top_p, top_k, args.seed, supports_slice=caps["prefill_layer_slice"],
            )
            scenarios["S6a_tbt_stall_default"] = s6_off
            print(f"      -> p95={s6_off.get('tbt_p95_ms')} ms | p99={s6_off.get('tbt_p99_ms')} ms | max={s6_off.get('tbt_max_ms')} ms", flush=True)

            if caps["prefill_layer_slice"] and tp > 1:
                scenarios["S6b_tbt_stall_layer_slice2"] = {"status": "unsupported",
                                                           "note": "--prefill-layer-slice requires --tp 1"}
            elif caps["prefill_layer_slice"]:
                print("[S6b] SSE gaps during concurrent prefill (--prefill-layer-slice 2, v0.14+)...", flush=True)
                s6_on = run_layer_slice_tbt_scenario(
                    bin_path, base_args, ["--max-seq", str(max_seq), "--kv-quant", "int8", "--no-mtp"],
                    2, temp, top_p, top_k, args.seed,
                )
                scenarios["S6b_tbt_stall_layer_slice2"] = s6_on
                print(f"      -> p95={s6_on.get('tbt_p95_ms')} ms | p99={s6_on.get('tbt_p99_ms')} ms | max={s6_on.get('tbt_max_ms')} ms", flush=True)
            else:
                scenarios["S6b_tbt_stall_layer_slice2"] = {"status": "unsupported", "note": "requires xe-serve v0.14.0+ (--prefill-layer-slice)"}

        if not multi_slot:
            # S7 serves two slots with INT8 KV, which xe-serve accepts for multi-slot Qwen4 only. Qwen3.5/3.8
            # hybrids would not hit anyway: their live slot is reused only when the whole previous request is an
            # exact prefix of the next prompt, and S7's two prompts diverge.
            scenarios["S7_prefix_cache_return"] = {
                "status": "unsupported",
                "note": ("Qwen3 hybrid live-slot reuse needs the previous request as an exact prefix; "
                         "S7's diverging prompt pair cannot hit") if model_info.get("is_qwen3_hybrid")
                        else f"--max-concurrent > 1 is supported on qwen4_moe / qwen4 only (model_type={model_type})",
            }
        else:
            print("[S7] Prefix cache cold -> warm return TTFT...", flush=True)
            pfx_extra = ["--max-seq", str(max_seq), "--kv-quant", "int8", "--no-mtp"]
            if args.nvme_dir and caps["nvme_prefix_cache"]:
                pfx_extra += ["--prefix-cache-nvme-dir", args.nvme_dir, "--prefix-cache-nvme-gb", "16"]
            s7 = run_prefix_cache_scenario(
                bin_path, base_args, pfx_extra, 4096, temp, top_p, top_k, args.seed
            )
            scenarios["S7_prefix_cache_return"] = s7
            print(f"     -> cold={s7.get('cold_ttft_ms')} ms -> warm={s7.get('warm_ttft_ms')} ms ({s7.get('ttft_speedup_x')}x)", flush=True)

    # S8: opt-in context-depth sweep (prefill + decode across the context window, plain and MTP) over HTTP serve
    if sweep_depths:
        max_ctx = int(model_info.get("max_position_embeddings") or 0)
        sweep_modes: Dict[str, Any] = {}
        mode_list: List[Tuple[str, List[str]]] = [("plain", ["--no-mtp"])]
        if mtp_capable and (scenarios.get("S2_mtp_sampled") or {}).get("status") != "unsupported":
            mode_list.append((f"mtp_k{args.mtp_k}", ["--mtp-k", str(args.mtp_k)]
                              + (["--mtp-weights", mtp_weights] if mtp_weights else [])))
        for mode_name, mode_extra in mode_list:
            print(f"[S8] Context sweep {mode_name} at {sweep_depths} ({sweep_tokens} tok/point)...", flush=True)
            sweep_modes[mode_name] = run_ctx_sweep_scenario(
                bin_path, base_args, mode_extra, sweep_depths, sweep_tokens,
                temp, top_p, top_k, args.seed, max_ctx, expect_mtp=(mode_name != "plain"),
            )
            capture_hw(sweep_modes[mode_name])
        statuses = {m.get("status") for m in sweep_modes.values()}
        scenarios["S8_ctx_sweep"] = {
            "status": "ok" if statuses == {"ok"} else ("error" if statuses == {"error"} else "partial"),
            "depths": sweep_depths,
            "gen_tokens": sweep_tokens,
            "modes": sweep_modes,
        }

    vram_summary = {}
    if is_qwen4 and gpu_vram_gib > 0 and weights_gib > 0:
        vram_summary = estimate_qwen4_vram_capacity(
            gpu_vram_gib=gpu_vram_gib,
            weights_gib=weights_gib,
            num_full_layers=int(model_info.get("num_full_attn_layers") or 10),
            num_linear_layers=int(model_info.get("num_linear_layers") or 30),
            linear_num_value_heads=int(model_info.get("linear_num_value_heads") or 32),
            max_pos=int(model_info.get("max_position_embeddings") or 1048576),
        )
        vram_summary["weights_gib"] = weights_gib
        vram_summary["gpu_vram_gib"] = gpu_vram_gib
        vram_summary["k8v4_supported"] = caps["k8v4"]
        vram_summary["gdn_bf16_sstate_supported"] = caps["gdn_sstate_bf16"]
        vram_summary["nvme_prefix_cache_supported"] = caps["nvme_prefix_cache"]

    hw_inventory = collect_hardware_inventory(bin_path)

    receipt = {
        "schema": "xe_release_bench_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": hw_inventory.get("distro", platform.system()),
            "kernel": hw_inventory.get("kernel", platform.release()),
            "arch": platform.machine(),
            "gpu_name": gpu_name,
            "gpu_arch": gpu_arch,
            "gpu_vram_gib": gpu_vram_gib,
            "hardware_inventory": hw_inventory,
        },
        "binary": probe,
        "model": model_info,
        "config": {
            "profile": args.profile,
            "sampling": sampling,
            "temp": temp,
            "top_p": top_p,
            "top_k": top_k,
            "seed": args.seed,
            "max_seq": max_seq,
            "dflash": bool(args.dflash),
            "vram_cap": args.vram_cap,
            "moe_cache_slots": args.moe_cache_slots,
            "tp": tp,
            "devices": (devices or ",".join(str(args.device + r) for r in range(tp))) if tp > 1 else str(args.device),
            "mtp_k": args.mtp_k,
            "mtp_weights": bool(mtp_weights),
            "ctx_sweep": sweep_depths,
        },
        "vram_and_capacity": vram_summary,
        "scenarios": scenarios,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nSaved benchmark receipt -> {out_path}", flush=True)
    return 0


def fmt_delta(before: Optional[float], after: Optional[float], lower_is_better: bool = False) -> str:
    if before is None or after is None or before <= 0:
        return "n/a"
    pct = ((after - before) / before) * 100.0
    if lower_is_better:
        if 0 < after < before:
            return f"{pct:+.1f}% ({before / after:.2f}x faster)"
        return f"{pct:+.1f}%"
    return f"{pct:+.2f}%"


def sampled_receipt(receipt: Dict[str, Any]) -> bool:
    cfg = receipt.get("config") or {}
    temp, p, k = cfg.get("temp"), cfg.get("top_p"), cfg.get("top_k")
    # The v1 runner records all three settings. Positive temperature alone
    # cannot undo a filter that leaves just one candidate. K=0 disables top-k.
    return (cfg.get("sampling") == "model-card"
            and type(temp) in (float, int) and 0 < temp < math.inf
            and type(p) in (float, int) and 0 < p <= 1
            and type(k) is int and (k == 0 or k >= 2))


def prefill_gaps(row: Dict[str, Any], layers: int) -> Tuple[Optional[float], str, str]:
    """Return p99 for comparisons and display cells for p99 and maximum."""
    status = row.get("status")
    if status != "ok":
        return None, status if status in ("unsupported", "error") else "n/a", "n/a"
    # Older receipts can identify the variant by scenario key alone.
    recorded = row.get("slice_layers", layers)
    if type(recorded) is not int or recorded != layers:
        return None, "slice mismatch", "n/a"
    p99, worst = row.get("tbt_p99_ms"), row.get("tbt_max_ms")
    if type(p99) not in (int, float) or not 0 <= p99 < math.inf:
        return None, "n/a", "n/a"
    maximum = f"{worst:.1f} ms" if type(worst) in (int, float) and 0 <= worst < math.inf else "n/a"
    return p99, f"{p99:.1f} ms", maximum


def vram_label(receipt: Dict[str, Any]) -> str:
    cap = (receipt.get("config") or {}).get("vram_cap")
    if not cap:
        return ""
    gpu = (receipt.get("host") or {}).get("gpu_name", "unknown GPU")
    return f"VRAM-cap sim on {'B70' if 'B70' in gpu else gpu} ({cap} GiB)"


def _sweep_modes(sweep: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    modes = sweep.get("modes") if isinstance(sweep, dict) else None
    return {str(k): v for k, v in modes.items() if isinstance(v, dict)} if isinstance(modes, dict) else {}


def _sweep_points(sweep: Dict[str, Any], mode: str) -> Dict[int, Dict[str, Any]]:
    pts = _sweep_modes(sweep).get(mode, {}).get("points")
    return {p["target_tokens"]: p for p in pts if isinstance(p, dict) and type(p.get("target_tokens")) is int} \
        if isinstance(pts, list) else {}


def _mode_status(sweep: Dict[str, Any], mode: str) -> str:
    status = _sweep_modes(sweep).get(mode, {}).get("status")
    return status if status in ("ok", "partial", "error") else "n/a"


def _fmt_point(p: Optional[Dict[str, Any]], field: str, digits: int, missing: str = "n/a") -> str:
    """A number for an 'ok' point, the point's status otherwise, `missing` when there is no point."""
    if not p:
        return missing
    if p.get("status") != "ok":
        return p.get("status") if p.get("status") in ("error", "skipped") else "n/a"
    val = p.get(field)
    return f"{val:.{digits}f}" if type(val) in (int, float) and math.isfinite(val) else "n/a"


def topology_label(cfg: Dict[str, Any]) -> str:
    """'TP=2 over GPUs 2,3' or 'single GPU 0' from a receipt config (receipts before --tp: single GPU).
    GPU lists that are not plain indices, or do not match the TP size, are shown as '?'."""
    tp = cfg.get("tp")
    tp = tp if type(tp) is int and tp >= 1 else 1
    dev = canonical_devices(cfg.get("devices"), tp)
    if tp > 1:
        return f"TP={tp} over GPUs {dev or '?'} (throughput is the whole group, VRAM is per GPU)"
    return f"single GPU {dev}" if dev else "single GPU"


def sweep_comparison_lines(sweep_b: Dict[str, Any], sweep_a: Dict[str, Any], vb: str, va: str) -> List[str]:
    """Markdown table of the S8 context sweep: one row per mode and depth, before -> after."""
    if not sweep_b and not sweep_a:
        return []
    modes = sorted(set(_sweep_modes(sweep_b)) | set(_sweep_modes(sweep_a)), key=lambda m: (m != "plain", m))
    if not modes:
        return ["", "### Context-Depth Sweep (Real Sampling, HTTP serve, prefix cache off)", "",
                f"No measured points (sweep status: `{sweep_b.get('status', 'n/a')}` -> `{sweep_a.get('status', 'n/a')}`)."]
    gen_b, gen_a = sweep_b.get("gen_tokens"), sweep_a.get("gen_tokens")
    lines = [
        "",
        "### Context-Depth Sweep (Real Sampling, HTTP serve, prefix cache off)",
        "",
        f"One request per point, up to {gen_a or gen_b or '?'} generated tokens. Decode is the server's "
        "`predicted_per_second`, reasoning tokens included.",
    ]
    if gen_b and gen_a and gen_b != gen_a:
        lines.append(f"**Not comparable:** {gen_b} vs {gen_a} generated tokens per point.")
    lines += [
        "",
        f"| Mode | Target ctx | Prompt tok `{vb}` / `{va}` | Prefill `{vb}` -> `{va}` (tok/s) "
        f"| Decode `{vb}` -> `{va}` (tok/s) | Accept `{vb}` -> `{va}` (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in modes:
        pb, pa = _sweep_points(sweep_b, mode), _sweep_points(sweep_a, mode)
        # A side without points (server failed to start, mode missing) shows its mode status instead of numbers.
        mb, ma = (_mode_status(sweep_b, mode) if not pb else "n/a"), (_mode_status(sweep_a, mode) if not pa else "n/a")
        if not pb and not pa:
            lines.append(f"| `{mode}` | — | n/a | {mb} -> {ma} | {mb} -> {ma} | {mb} -> {ma} |")
            continue
        for depth in sorted(set(pb) | set(pa)):
            b, a = pb.get(depth), pa.get(depth)
            tb, ta = (b or {}).get("prompt_tokens") or "n/a", (a or {}).get("prompt_tokens") or "n/a"
            prompt_tok = f"{tb} / {ta}" + (" (differs)" if b and a and tb != ta else "")
            gb, ga = (b or {}).get("gen_tokens"), (a or {}).get("gen_tokens")
            if b and a and b.get("status") == a.get("status") == "ok" and None not in (gb, ga) and gb != ga:
                prompt_tok += f" (output {gb} / {ga} tok)"
            acc = (lambda p, m: _fmt_point(p, "accept_rate_pct", 1, m)) if mode != "plain" else (lambda p, m: "—")
            lines.append(
                f"| `{mode}` | {depth:,} | {prompt_tok} "
                f"| {_fmt_point(b, 'prefill_tps', 1, mb)} -> {_fmt_point(a, 'prefill_tps', 1, ma)} "
                f"| {_fmt_point(b, 'decode_tps', 2, mb)} -> {_fmt_point(a, 'decode_tps', 2, ma)} "
                f"| {acc(b, mb)} -> {acc(a, ma)} |"
            )
    return lines


def sweep_report_lines(sweep: Dict[str, Any]) -> List[str]:
    """Markdown table of the S8 context sweep for a single receipt."""
    if not sweep:
        return []
    gen = sweep.get("gen_tokens") if type(sweep.get("gen_tokens")) is int else "?"
    lines = [
        "",
        "### Context-Depth Sweep (Real Sampling, HTTP serve, prefix cache off)",
        "",
        f"One request per point, up to {gen} generated tokens. Decode is the server's `predicted_per_second`, "
        "reasoning tokens included.",
        "",
        "| Mode | Target ctx | Prompt tok | Prefill (tok/s) | Decode (tok/s) | Accept (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    modes = sorted(_sweep_modes(sweep), key=lambda m: (m != "plain", m))
    if not modes:
        return lines[:4] + ["", f"No measured points (sweep status: `{_mode_status({'modes': {'x': sweep}}, 'x')}`)."]
    for mode in modes:
        points = _sweep_points(sweep, mode)
        if not points:
            status = _mode_status(sweep, mode)
            lines.append(f"| `{mode}` | — | n/a | {status} | {status} | {status} |")
        for depth, p in sorted(points.items()):
            lines.append(
                f"| `{mode}` | {depth:,} | {p.get('prompt_tokens') or 'n/a'} | {_fmt_point(p, 'prefill_tps', 1)} "
                f"| {_fmt_point(p, 'decode_tps', 2)} | {_fmt_point(p, 'accept_rate_pct', 1) if mode != 'plain' else '—'} |"
            )
    return lines


def build_comparison_markdown(before: Dict[str, Any], after: Dict[str, Any]) -> str:
    vb = before.get("binary", {}).get("version", "before")
    va = after.get("binary", {}).get("version", "after")
    host = after.get("host", before.get("host", {}))
    model = after.get("model", before.get("model", {}))
    cfg = after.get("config", {})
    sb = before.get("scenarios", {})
    sa = after.get("scenarios", {})
    if not all(sampled_receipt(r) for r in (before, after)):
        return f"Throughput comparison omitted. Both receipts require {SAMPLING_REQUIREMENTS}.\n"

    lines: List[str] = [
        f"## xe-serve Release Benchmark: `{vb}` -> `{va}`",
        "",
        f"- **GPU:** `{host.get('gpu_name', 'unknown')}` (`{host.get('gpu_arch', '?')}`, `{host.get('gpu_vram_gib', 0):.2f} GiB` usable VRAM)",
        f"- **Topology:** {topology_label(before.get('config') or {})}"
        + ("" if topology_label(before.get("config") or {}) == topology_label(cfg) else f" -> {topology_label(cfg)}"),
        f"- **Model:** `{model.get('model_name', 'unknown')}` (`{model.get('model_type', '?')}`)",
        f"- **Sampling:** `{cfg.get('sampling', 'model-card')}` (`temp={cfg.get('temp')}`, `top_p={cfg.get('top_p')}`, `top_k={cfg.get('top_k')}`, `seed={cfg.get('seed')}`)",
        "",
        "### Throughput & Latency (Real Sampling)",
        "",
        f"| Scenario | `{vb}` | `{va}` | Delta | Notes |",
        "|---|---:|---:|---:|---|",
    ]
    for label, receipt in (("After", after), ("Before", before)):
        if simulation := vram_label(receipt):
            lines.insert(1, f"\n**{label}** {simulation}")

    def add_tps_row(key: str, label: str, field: str = "decode_tps_median", unit: str = "tok/s", note_fn=None) -> None:
        rb = sb.get(key) or {}
        ra = sa.get(key) or {}
        if not rb and not ra:
            return
        vb_val = rb.get(field) if rb.get("status") == "ok" else None
        va_val = ra.get(field) if ra.get("status") == "ok" else None
        s_b = f"{vb_val:.2f} {unit}" if vb_val is not None else rb.get("status", "n/a")
        s_a = f"{va_val:.2f} {unit}" if va_val is not None else ra.get("status", "n/a")
        delta = fmt_delta(vb_val, va_val)
        note = note_fn(rb, ra) if note_fn else ""
        lines.append(f"| {label} | {s_b} | {s_a} | **{delta}** | {note} |")

    add_tps_row(
        "S1_serial_sampled",
        "Serial Decode (sampled)",
        note_fn=lambda b, a: f"pre: {b.get('prefill_tps_median', 0):.0f} -> {a.get('prefill_tps_median', 0):.0f} tok/s",
    )
    add_tps_row(
        "S2_mtp_sampled",
        "MTP Speculative (sampled)",
        note_fn=lambda b, a: (
            f"tok/step: {b.get('avg_tok_per_step', 'n/a')} -> {a.get('avg_tok_per_step', 'n/a')}, "
            f"accept: {b.get('accept_rate_pct_median', 'n/a')} -> {a.get('accept_rate_pct_median', 'n/a')} %"
        ),
    )
    add_tps_row(
        "S3_dflash_sampled",
        "DFlash-2 Speculative (sampled)",
        note_fn=lambda b, a: f"tok/step: {b.get('avg_tok_per_step', 'n/a')} -> {a.get('avg_tok_per_step', 'n/a')}",
    )
    add_tps_row(
        "S4a_long_int8_kv",
        "Long-Ctx INT8 KV Prefill",
        field="prefill_tps_median",
        note_fn=lambda b, a: f"dec: {b.get('decode_tps_median', 0):.1f} -> {a.get('decode_tps_median', 0):.1f} tok/s",
    )
    add_tps_row(
        "S4b_long_k8v4_1m",
        "Long-Ctx `k8v4` (1M-fit) Prefill",
        field="prefill_tps_median",
        note_fn=lambda b, a: f"dec: {a.get('decode_tps_median', 'n/a')} tok/s (new in v0.14.0)" if a.get("status") == "ok" else a.get("note", ""),
    )
    add_tps_row(
        "S4c_long_gdn_bf16_sstate",
        "Long-Ctx BF16 GDN `S_state` Decode",
        field="decode_tps_median",
        note_fn=lambda b, a: "2x less GDN state VRAM (60 -> 30 MiB/slot)" if a.get("status") == "ok" else a.get("note", ""),
    )
    add_tps_row(
        "S5a_serve_plain_concurrent",
        "Concurrent Serve Plain (agg)",
        field="aggregate_tps",
        note_fn=lambda b, a: f"C={a.get('concurrency', b.get('concurrency', '?'))}, p95 SSE gap {fmt_sse_p95(b)} -> {fmt_sse_p95(a)}",
    )
    add_tps_row(
        "S5b_serve_dflash_concurrent",
        "Concurrent Serve DFlash Swarm (agg)",
        field="aggregate_tps",
        note_fn=lambda b, a: f"C={b.get('concurrency', '?')} -> C={a.get('concurrency', '?')}",
    )

    # The release delta holds the slice setting fixed. A missing baseline
    # for slice=2 (e.g. v0.13) cannot be replaced with a no-slice result.
    for key, layers in S6_SCENARIOS:
        if key not in sb and key not in sa:
            continue
        b, before_ms, before_max = prefill_gaps(sb.get(key) or {}, layers)
        a, after_ms, after_max = prefill_gaps(sa.get(key) or {}, layers)
        lines.append(
            f"| Concurrent prefill (p99 SSE gap, `slice={layers or 'off'}`) | {before_ms} | {after_ms} "
            f"| **{fmt_delta(b, a, lower_is_better=True)}** | worst: {before_max} -> {after_max} |"
        )

    # Prefix cache return TTFT row
    s7_b = sb.get("S7_prefix_cache_return") or {}
    s7_a = sa.get("S7_prefix_cache_return") or {}
    if s7_b.get("status") == "ok" or s7_a.get("status") == "ok":
        wb = s7_b.get("warm_ttft_ms")
        wa = s7_a.get("warm_ttft_ms")
        lines.append(
            f"| Prefix Cache Warm Return (`TTFT`) | {f'{wb:.1f} ms' if wb else 'n/a'} "
            f"| {f'{wa:.1f} ms' if wa else 'n/a'} "
            f"| **{fmt_delta(wb, wa, lower_is_better=True)}** "
            f"| speedup vs cold: {s7_b.get('ttft_speedup_x', '?')}x -> {s7_a.get('ttft_speedup_x', '?')}x |"
        )

    lines += sweep_comparison_lines(sb.get("S8_ctx_sweep") or {}, sa.get("S8_ctx_sweep") or {}, vb, va)

    # VRAM & Capacity Reductions Summary
    vc_b = before.get("vram_and_capacity") or {}
    vc_a = after.get("vram_and_capacity") or {}
    if vc_a or vc_b:
        lines += [
            "",
            "### VRAM, Memory & Context Capacity",
            "",
            f"| Dimension | `{vb}` | `{va}` | Gain |",
            "|---|---:|---:|---|",
        ]
        if vc_a.get("weights_gib"):
            lines.append(
                f"| Resident Weights VRAM | {vc_b.get('weights_gib', vc_a['weights_gib']):.2f} GiB "
                f"| {vc_a['weights_gib']:.2f} GiB | — |"
            )
        if vc_a.get("max_ctx_bf16"):
            ctx_b_max = vc_b.get("max_ctx_int8", vc_a.get("max_ctx_int8", 0))
            ctx_a_max = vc_a.get("max_ctx_k8v4") if vc_a.get("k8v4_supported") else vc_a.get("max_ctx_int8", 0)
            lines.append(
                f"| Max Single-Card Context (BF16 / INT8 / `k8v4`) | {vc_a['max_ctx_bf16']:,} / {ctx_b_max:,} / n/a "
                f"| {vc_a['max_ctx_bf16']:,} / {vc_a['max_ctx_int8']:,} / **{ctx_a_max:,}** "
                f"| {'1M fit on 1 card (`k8v4`)' if ctx_a_max >= 1048576 else '+KV capacity (`k8v4`)'} |"
            )
        if vc_a.get("gdn_sstate_fp32_mib_per_slot"):
            fp32_m = vc_a["gdn_sstate_fp32_mib_per_slot"]
            bf16_m = vc_a["gdn_sstate_bf16_mib_per_slot"]
            lines.append(
                f"| GDN Recurrent `S_state` / Slot | {fp32_m:.1f} MiB (FP32) "
                f"| **{bf16_m:.1f} MiB** (`XE_GDN_SSTATE=bf16`) "
                f"| **2.0x less state VRAM** (saves {(fp32_m - bf16_m) * 16:.0f} MiB at C=16) |"
            )
        lines.append(
            f"| Tier-3 NVMe Prefix Spillover | {'yes' if vc_b.get('nvme_prefix_cache_supported') else 'no'} "
            f"| **{'yes (`XEP3 v1` O_DIRECT)' if vc_a.get('nvme_prefix_cache_supported') else 'no'}** "
            f"| Zero-RAM cold session retention |"
        )

    return "\n".join(lines) + "\n"


def _read_text_quiet(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _parse_bar2_gib(resource_text: str) -> Optional[float]:
    lines = [ln.strip() for ln in resource_text.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return None
    parts = lines[2].split()
    if len(parts) < 2:
        return None
    try:
        start = int(parts[0], 16)
        end = int(parts[1], 16)
        if end > start:
            return round((end - start + 1) / (1024.0 ** 3), 2)
    except ValueError:
        pass
    return None


def collect_hardware_inventory(bin_path: str = "") -> Dict[str, Any]:
    """Collect a privacy-sanitized hardware & driver profile (no hostnames, IPs, or local paths)."""
    distro = platform.system()
    os_release = _read_text_quiet(Path("/etc/os-release"))
    m_pretty = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', os_release, re.M)
    if m_pretty:
        distro = m_pretty.group(1).strip()

    cpu_model = platform.processor() or "unknown"
    cpuinfo = _read_text_quiet(Path("/proc/cpuinfo"))
    m_cpu = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
    if m_cpu:
        cpu_model = re.sub(r"\s+", " ", m_cpu.group(1).strip())

    ram_total_gib: Optional[float] = None
    ram_avail_gib: Optional[float] = None
    meminfo = _read_text_quiet(Path("/proc/meminfo"))
    m_tot = re.search(r"^MemTotal:\s*(\d+)\s*kB", meminfo, re.M)
    m_av = re.search(r"^MemAvailable:\s*(\d+)\s*kB", meminfo, re.M)
    if m_tot:
        ram_total_gib = round(int(m_tot.group(1)) / (1024.0 * 1024.0), 1)
    if m_av:
        ram_avail_gib = round(int(m_av.group(1)) / (1024.0 * 1024.0), 1)

    nvme_count = 0
    sys_block = Path("/sys/block")
    if sys_block.is_dir():
        nvme_count = sum(1 for p in sys_block.iterdir() if p.name.startswith("nvme"))

    gpus: List[Dict[str, Any]] = []
    pci_root = Path("/sys/bus/pci/devices")
    if pci_root.is_dir():
        for idx, dev in enumerate(sorted(pci_root.iterdir())):
            vendor = _read_text_quiet(dev / "vendor").lower()
            pci_class = _read_text_quiet(dev / "class").lower()
            if vendor != "0x8086" or not pci_class.startswith("0x03"):
                continue
            device_id = _read_text_quiet(dev / "device").lower().replace("0x", "")
            cur_spd = _read_text_quiet(dev / "current_link_speed")
            cur_w = _read_text_quiet(dev / "current_link_width")
            max_spd = _read_text_quiet(dev / "max_link_speed")
            max_w = _read_text_quiet(dev / "max_link_width")
            bar2_gib = _parse_bar2_gib(_read_text_quiet(dev / "resource"))
            display_connected = False
            drm_dir = dev / "drm"
            if drm_dir.is_dir():
                for card_dir in drm_dir.iterdir():
                    if not card_dir.name.startswith("card"):
                        continue
                    for conn in card_dir.glob(f"{card_dir.name}-*"):
                        if _read_text_quiet(conn / "status").lower() == "connected":
                            display_connected = True
            gpus.append(
                {
                    "index": len(gpus),
                    "pci_id": f"8086:{device_id}" if device_id else "8086:unknown",
                    "pcie_current": f"{cur_spd} x{cur_w}".strip() if (cur_spd or cur_w) else "unknown",
                    "pcie_max": f"{max_spd} x{max_w}".strip() if (max_spd or max_w) else "unknown",
                    "rebar_bar2_gib": bar2_gib,
                    "display_connected": display_connected,
                }
            )

    packages: Dict[str, str] = {}
    if shutil.which("dpkg-query"):
        for pkg in ("libze1", "libze-intel-gpu1", "intel-opencl-icd"):
            try:
                cp = subprocess.run(
                    ["dpkg-query", "-W", "-f=${Version}", pkg],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if cp.returncode == 0 and cp.stdout.strip():
                    packages[pkg] = cp.stdout.strip()
            except Exception:
                pass

    devices_list: List[str] = []
    if bin_path and Path(bin_path).exists():
        try:
            cp = subprocess.run([bin_path, "--list-devices"], capture_output=True, text=True, timeout=15)
            for ln in (cp.stdout + "\n" + cp.stderr).splitlines():
                s = ln.strip()
                if s and ("Intel" in s or "Arc" in s or "Device" in s or "VRAM" in s or "GiB" in s):
                    devices_list.append(re.sub(r"/[^\s]+", "<path>", s))
        except Exception:
            pass

    return {
        "distro": distro,
        "kernel": platform.release(),
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_threads": os.cpu_count() or 0,
        "ram_total_gib": ram_total_gib,
        "ram_available_gib": ram_avail_gib,
        "nvme_devices": nvme_count,
        "intel_gpus": gpus,
        "runtime_packages": packages,
        "xe_serve_devices": devices_list[:8],
    }


def sanitize_receipt_for_public(receipt: Dict[str, Any]) -> Dict[str, Any]:
    """Export known fields only. Raw logs, commands, errors and unrecognized fields stay local."""
    def fields(src: dict, labels: str = "", numbers: str = "") -> dict:
        out = {}
        for key in labels.split():
            value = src.get(key)
            if isinstance(value, str) and value.isprintable():
                # PCIe link speeds contain a slash. Discard paths even in user-supplied labels.
                plain = value.replace("GT/s", "") if key.startswith("pcie_") else value
                if not re.search(r"[/\\|`<>]", plain):
                    out[key] = value
        for key in numbers.split():
            value = src.get(key)
            if type(value) in (int, float, bool) and math.isfinite(value):
                out[key] = value
        return out

    clean = fields(receipt, "schema timestamp_utc")
    clean["binary"] = fields(receipt.get("binary") or {}, "version")
    clean["model"] = fields(receipt.get("model") or {}, "model_name model_type", "weights_gib max_position_embeddings")
    raw_cfg = receipt.get("config") or {}
    clean["config"] = fields(raw_cfg, "profile sampling moe_cache_slots",
                             "temp top_p top_k seed max_seq dflash vram_cap mtp_weights")
    # Topology: exact integers and a plain index list only (no free text, no booleans).
    if type(raw_cfg.get("tp")) is int and raw_cfg["tp"] >= 1:
        clean["config"]["tp"] = raw_cfg["tp"]
    if type(raw_cfg.get("mtp_k")) is int and raw_cfg["mtp_k"] >= 0:
        clean["config"]["mtp_k"] = raw_cfg["mtp_k"]
    devices = canonical_devices(raw_cfg.get("devices"), clean["config"].get("tp"))
    if devices:
        clean["config"]["devices"] = devices
    host = receipt.get("host") or {}
    clean["host"] = fields(host, "os kernel arch gpu_name gpu_arch", "gpu_vram_gib")
    hw = host.get("hardware_inventory")
    if hw:
        inv = fields(hw, "distro kernel arch cpu_model", "cpu_threads ram_total_gib ram_available_gib nvme_devices")
        inv["intel_gpus"] = [fields(g, "pci_id pcie_current pcie_max", "index rebar_bar2_gib display_connected")
                             for g in hw.get("intel_gpus") or []]
        inv["runtime_packages"] = fields(hw.get("runtime_packages") or {}, "libze1 libze-intel-gpu1 intel-opencl-icd")
        clean["host"]["hardware_inventory"] = inv
    clean["vram_and_capacity"] = fields(receipt.get("vram_and_capacity") or {}, numbers=(
        "weights_gib gpu_vram_gib usable_kv_gib max_ctx_bf16 max_ctx_int8 max_ctx_k8v4 k8v4_supported "
        "gdn_sstate_fp32_mib_per_slot gdn_sstate_bf16_mib_per_slot gdn_bf16_sstate_supported nvme_prefix_cache_supported"))
    clean["scenarios"] = {}
    for name in ("S1_serial_sampled", "S2_mtp_sampled", "S3_dflash_sampled", "S4a_long_int8_kv",
                 "S4b_long_k8v4_1m", "S4c_long_gdn_bf16_sstate", "S5a_serve_plain_concurrent",
                 "S5b_serve_dflash_concurrent", "S6a_tbt_stall_default", "S6b_tbt_stall_layer_slice2",
                 "S7_prefix_cache_return"):
        row = (receipt.get("scenarios") or {}).get(name)
        if not row or row.get("status") not in ("ok", "unsupported", "error"):
            continue
        result = {"status": row["status"]}
        if type(row.get("failed_runs")) is int and row["failed_runs"] > 0:
            result["failed_runs"] = row["failed_runs"]       # shown whether or not the scenario passed
        if row["status"] == "ok" and sampled_receipt(receipt):
            result.update(fields(row, "kv_mode", (
                "repeats prompt_tokens gen_tokens decode_tps_median prefill_tps_median prefill_ms_median "
                "avg_tok_per_step accept_rate_pct_median failed_runs vram_weights_gib vram_allocated_gib kv_pool_max_gib scratch_mib moe_cache_vram_gib "
                "concurrency total_tokens wall_s aggregate_tps per_slot_tps_median ttft_p50_ms ttft_p95_ms "
                "slice_layers decode_tps tbt_p50_ms tbt_p95_ms tbt_p99_ms tbt_max_ms interfering_prompt_tokens "
                "interfering_ttft_ms cached_tokens cold_ttft_ms warm_ttft_ms ttft_speedup_x")))
        clean["scenarios"][name] = result
    sweep = (receipt.get("scenarios") or {}).get("S8_ctx_sweep")
    if isinstance(sweep, dict) and sweep.get("status") in ("ok", "partial", "error"):
        result = {"status": sweep["status"]}
        if sampled_receipt(receipt):
            result.update(fields(sweep, numbers="gen_tokens"))
            modes = {}
            for mode, m in _sweep_modes(sweep).items():
                # Mode names come from the runner ("plain", "mtp_k3"); anything else stays local.
                if not re.fullmatch(r"plain|mtp_k[0-9]+", mode):
                    continue
                points = []
                for pt in m.get("points") if isinstance(m.get("points"), list) else []:
                    if not isinstance(pt, dict) or pt.get("status") not in ("ok", "error", "skipped"):
                        continue
                    numbers = "target_tokens" + (
                        " prompt_tokens cached_tokens gen_tokens prefill_tps decode_tps"
                        " spec_drafted spec_accepted accept_rate_pct" if pt["status"] == "ok" else "")
                    points.append({"status": pt["status"], **fields(pt, numbers=numbers)})
                status = m.get("status") if m.get("status") in ("ok", "partial", "error") else "error"
                modes[mode] = {"status": status, "points": points, **fields(m, numbers="max_seq")}
            result["modes"] = modes
        clean["scenarios"]["S8_ctx_sweep"] = result
    return clean


def build_hardware_report_markdown(receipt: Dict[str, Any]) -> str:
    """Format a sanitized cross-card hardware + benchmark receipt for GitHub Issue submission."""
    pub = sanitize_receipt_for_public(receipt)
    ver = pub.get("binary", {}).get("version", "unknown")
    host = pub.get("host", {})
    hw = host.get("hardware_inventory") or {}
    model = pub.get("model", {})
    cfg = pub.get("config", {})
    sc = pub.get("scenarios", {})

    gpu_label = host.get("gpu_name", "unknown")
    if host.get("gpu_arch") and host.get("gpu_arch") != "unknown":
        gpu_label += f" (`{host.get('gpu_arch')}`"
        if host.get("gpu_vram_gib"):
            gpu_label += f", `{host.get('gpu_vram_gib'):.2f} GiB` L0 VRAM"
        gpu_label += ")"

    lines: List[str] = [
        f"## {vram_label(pub) or 'Native Hardware & Cross-Card Benchmark Report'} (`xe-serve {ver}`)",
        "",
        "### Hardware & Runtime Profile (Sanitized)",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| **xe-serve Version** | `{ver}` |",
        f"| **Primary GPU** | {gpu_label} |",
        f"| **Topology** | {topology_label(cfg)} |",
        f"| **CPU** | {hw.get('cpu_model', 'unknown')} ({hw.get('cpu_threads', '?')} threads) |",
        f"| **Host RAM** | `{hw.get('ram_total_gib', '?')} GiB` total (`{hw.get('ram_available_gib', '?')} GiB` available) |",
        f"| **NVMe Drives** | `{hw.get('nvme_devices', 'unknown')}` |",
        f"| **OS & Kernel** | {hw.get('distro', host.get('os', 'unknown'))} · `{hw.get('kernel', host.get('kernel', '?'))}` (`{hw.get('arch', host.get('arch', '?'))}`) |",
        f"| **Model** | `{model.get('model_name', 'unknown')}` (`{model.get('model_type', '?')}`, `{model.get('weights_gib', pub['vram_and_capacity'].get('weights_gib', '?'))} GiB`) |",
        f"| **Sampling** | `{cfg.get('sampling', 'unknown')}` (`T={cfg.get('temp')}`, `P={cfg.get('top_p')}`, `K={cfg.get('top_k')}`, `seed={cfg.get('seed')}`) |",
    ]
    pkgs = hw.get("runtime_packages") or {}
    if pkgs:
        pkg_str = ", ".join(f"`{k}={v}`" for k, v in sorted(pkgs.items()))
        lines.append(f"| **Level-Zero / Driver Packages** | {pkg_str} |")

    intel_gpus = hw.get("intel_gpus") or []
    if intel_gpus:
        lines += [
            "",
            "#### Detected Intel GPU Topology",
            "",
            "| # | PCI ID | PCIe Endpoint (Current / Max) | ReBAR (BAR2) | Display Attached |",
            "|---:|---|---|---:|---|",
        ]
        for g in intel_gpus:
            bar = f"{g['rebar_bar2_gib']} GiB" if g.get("rebar_bar2_gib") is not None else "unknown"
            disp = {True: "yes", False: "no"}.get(g.get("display_connected"), "unknown")
            lines.append(
                f"| {g.get('index', 0)} | `{g.get('pci_id', '?')}` | `{g.get('pcie_current', '?')}` / `{g.get('pcie_max', '?')}` | {bar} | {disp} |"
            )

    if not sampled_receipt(pub):
        lines += ["", f"Throughput omitted. Reporting speed requires {SAMPLING_REQUIREMENTS}.", ""]
        return "\n".join(lines)
    lines += [
        "",
        "### Benchmark Results (Real Sampling)",
        "",
        "| Scenario | Metric | Value | Notes |",
        "|---|---|---:|---|",
    ]

    def _add_row(key: str, label: str, metric: str, field: str, unit: str, note_fn=None) -> None:
        r = sc.get(key) or {}
        if not r:
            return
        if r.get("status") == "ok" and r.get(field) is not None:
            val = f"**{r[field]:.2f} {unit}**"
            note = note_fn(r) if note_fn else ""
        else:
            val = f"`{r.get('status', 'n/a')}`"
            note = r.get("note", "")
        lines.append(f"| {label} | {metric} | {val} | {note} |")

    _add_row("S1_serial_sampled", "Serial Decode", "Decode", "decode_tps_median", "tok/s",
             lambda r: f"prefill {r.get('prefill_tps_median', 0):.0f} tok/s")
    _add_row("S2_mtp_sampled", "MTP Speculative", "Decode", "decode_tps_median", "tok/s",
             lambda r: f"avg {r.get('avg_tok_per_step', 'n/a')} tok/step, accept {r.get('accept_rate_pct_median', 'n/a')} %")
    _add_row("S3_dflash_sampled", "DFlash-2 Speculative", "Decode", "decode_tps_median", "tok/s",
             lambda r: f"avg {r.get('avg_tok_per_step', 'n/a')} tok/step")
    _add_row("S4a_long_int8_kv", "Long-Context INT8 KV", "Prefill", "prefill_tps_median", "tok/s",
             lambda r: f"decode {r.get('decode_tps_median', 0):.1f} tok/s")
    _add_row("S4b_long_k8v4_1m", "Long-Context `k8v4`", "Prefill", "prefill_tps_median", "tok/s",
             lambda r: f"decode {r.get('decode_tps_median', 0):.1f} tok/s")
    _add_row("S5a_serve_plain_concurrent", "Concurrent Serve (Plain)", "Aggregate", "aggregate_tps", "tok/s",
             lambda r: f"C={r.get('concurrency', '?')}, p95 SSE gap {fmt_sse_p95(r)}")
    _add_row("S5b_serve_dflash_concurrent", "Concurrent Serve (DFlash)", "Aggregate", "aggregate_tps", "tok/s",
             lambda r: f"C={r.get('concurrency', '?')}")

    if any(key in sc for key, _ in S6_SCENARIOS):
        (_, off, off_max), (_, sliced, sliced_max) = (
            prefill_gaps(sc.get(key) or {}, layers) for key, layers in S6_SCENARIOS
        )
        lines.append(
            f"| Concurrent prefill (same build, `slice=off` -> `slice=2`) | p99 SSE gap | "
            f"**{off} -> {sliced}** | worst {off_max} -> {sliced_max} |"
        )

    lines += sweep_report_lines(sc.get("S8_ctx_sweep") or {})

    compact_json = json.dumps(pub, indent=2)
    lines += [
        "",
        "<details>",
        "<summary>Structured JSON Receipt (sanitized for cross-card comparison)</summary>",
        "",
        "```json",
        compact_json,
        "```",
        "</details>",
        "",
    ]
    return "\n".join(lines)


def cmd_report(args: argparse.Namespace) -> int:
    if args.from_receipt:
        receipt = json.loads(Path(args.from_receipt).read_text(encoding="utf-8"))
    else:
        if not args.model:
            print("Error: --model is required unless --from-receipt is provided.", file=sys.stderr)
            return 2
        out_json = args.out_json or str(Path(args.out).with_suffix(".json"))
        run_ns = argparse.Namespace(
            model=args.model,
            dflash=args.dflash,
            bin=args.bin,
            kernels=args.kernels,
            device=args.device,
            profile=args.profile,
            sampling=args.sampling,
            temp=args.temp,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
            max_seq=args.max_seq,
            mtp_k=args.mtp_k,
            dflash_k=args.dflash_k,
            no_vision=args.no_vision,
            vram_cap=args.vram_cap,
            moe_cache_slots=args.moe_cache_slots,
            nvme_dir=args.nvme_dir,
            extra_args=args.extra_args,
            label=args.label,
            tp=args.tp,
            devices=args.devices,
            ctx_sweep=args.ctx_sweep,
            ctx_sweep_tokens=args.ctx_sweep_tokens,
            mtp_weights=args.mtp_weights,
            out=out_json,
        )
        rc = cmd_run(run_ns)
        if rc != 0:
            return rc
        receipt = json.loads(Path(out_json).read_text(encoding="utf-8"))

    md = build_hardware_report_markdown(receipt)
    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    public = sanitize_receipt_for_public(receipt)
    ver = public["binary"].get("version", "unknown")
    gpu = vram_label(public) or public["host"].get("gpu_name", "unknown GPU")
    model_name = public["model"].get("model_name", "model")
    print(f"\nWrote sanitized hardware & benchmark report -> {out_md}", flush=True)
    print("Nothing was uploaded. Inspect the file, then optionally submit it via:", flush=True)
    print(
        f'  gh issue create --repo SergiioB/xe-serve --label benchmark,community-hardware '
        f'--title "[Benchmark] {gpu} - {model_name} (xe-serve {ver})" --body-file "{out_md}"',
        flush=True,
    )
    print("Or paste its contents into: https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml", flush=True)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    before = json.loads(Path(args.before).read_text())
    after = json.loads(Path(args.after).read_text())
    md = build_comparison_markdown(before, after)
    print(md)
    if args.out_md:
        Path(args.out_md).write_text(md)
        print(f"Wrote Markdown report -> {args.out_md}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="xe-serve Before/After Release Benchmark & Community Hardware Report Tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_run_args(p: argparse.ArgumentParser, model_required: bool) -> None:
        p.add_argument("--model", required=model_required, default="", help="Path to model checkpoint directory")
        p.add_argument("--dflash", default="", help="Optional DFlash / DFlash-2 drafter directory")
        p.add_argument("--bin", default="", help="Path to xe-serve binary (default: xe-serve in PATH or ./build/xe-serve)")
        p.add_argument("--kernels", default="", help="Optional kernel pack directory")
        p.add_argument("--device", type=int, default=0, help="GPU device index (default: 0)")
        p.add_argument("--profile", choices=["quick", "standard", "monster"], default="quick" if not model_required else "standard")
        p.add_argument("--sampling", choices=["model-card", "greedy"], default="model-card")
        p.add_argument("--temp", type=float, default=DEFAULT_TEMP)
        p.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
        p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)
        p.add_argument("--max-seq", type=int, default=32768)
        p.add_argument("--mtp-k", type=int, default=2)
        p.add_argument("--dflash-k", type=int, default=7)
        p.add_argument("--no-vision", action="store_true", default=True, help="Disable vision encoder (default)")
        p.add_argument("--with-vision", dest="no_vision", action="store_false", help="Enable vision encoder")
        p.add_argument("--vram-cap", type=float, default=0.0)
        p.add_argument("--moe-cache-slots", default="")
        p.add_argument("--nvme-dir", default="", help="Optional NVMe prefix-cache directory for S7")
        p.add_argument("--extra-args", default="", help="Extra CLI args forwarded to xe-serve")
        p.add_argument("--label", default="", help="Optional version label override for pre-release receipts")
        p.add_argument("--tp", type=int, default=1,
                       help="Tensor-parallel GPU count: passes --tp N --devices ... instead of --device (default: 1)")
        p.add_argument("--devices", default=None,
                       help="Comma-separated GPU indices for --tp (default: --device .. --device+tp-1)")
        p.add_argument("--ctx-sweep", default=None,
                       help="Opt-in S8 context-depth sweep over HTTP serve, e.g. 4096,16384,32768,65536,131072,262144 "
                            "(points are fitted to the model's chat template and capped at max_position_embeddings)")
        p.add_argument("--ctx-sweep-tokens", type=int, default=256,
                       help="Generated tokens per S8 sweep point, at least 2 (default: 256)")
        p.add_argument("--mtp-weights", default="",
                       help="External MTP weights for S2 and the MTP sweep only (never with --no-mtp scenarios)")

    p_run = sub.add_parser("run", help="Run benchmark suite and write a JSON receipt")
    _add_run_args(p_run, model_required=True)
    p_run.add_argument("--out", required=True, help="Output JSON receipt path")

    p_rep = sub.add_parser("report", help="Generate a sanitized hardware + benchmark Markdown report for GitHub issues")
    _add_run_args(p_rep, model_required=False)
    p_rep.add_argument("--from-receipt", default="", help="Format an existing JSON receipt instead of running benchmarks")
    p_rep.add_argument("--out-json", default="", help="Optional JSON output path when running benchmarks")
    p_rep.add_argument("--out", default="hardware_report.md", help="Output Markdown report path (default: hardware_report.md)")

    p_cmp = sub.add_parser("compare", help="Compare before.json and after.json receipts")
    p_cmp.add_argument("before", help="Before-upgrade JSON receipt")
    p_cmp.add_argument("after", help="After-upgrade JSON receipt")
    p_cmp.add_argument("--markdown", action="store_true", help="Emit Markdown (default)")
    p_cmp.add_argument("--out-md", default="", help="Optional path to save Markdown report")

    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "report":
        return cmd_report(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
