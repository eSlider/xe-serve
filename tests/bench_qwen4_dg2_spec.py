#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""DG2/A770M Qwen4 speculative-decode benchmark: plain / embedded MTP / DFlash-2 K sweep.

Each cell runs a fresh xe-serve CLI process (cold boot; pass --lock to share the GPU),
records the raw stdout/stderr, and writes one JSON row per run. Greedy token IDs are
compared across every repeat and against the plain baseline for the same prompt
(ndiff must be 0). Default flags match the T8 A770M XeBit3 baseline:
--kv-quant int8 --max-seq 8192 --moe-cache-slots auto --moe-host-gb 14 --no-vision.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

PREFILL_RE = re.compile(r"\[prefill\] (\d+) tokens in ([0-9.]+) ms \(([0-9.]+) tok/s\), first_tok=(-?\d+)")
DECODE_RE = re.compile(r"\[decode\] (\d+) tokens \((\d+) steps\) in ([0-9.]+) ms -> ([0-9.]+) tok/s")
TOKENS_RE = re.compile(r"^\[tokens\]((?: -?\d+)+)\s*$", re.MULTILINE)
SPEC_RE = re.compile(
    r"\[(?P<kind>dflash|mtp)-K(?P<k>\d+): drafted=(?P<drafted>\d+) accepted=(?P<accepted>\d+) "
    r"accept_rate=(?P<accept_rate>[0-9.]+)% avg_tok_per_step=(?P<avg_tok>[0-9.]+) \| "
    r"draft=(?P<draft_ms>[0-9.]+)ms verify=(?P<verify_ms>[0-9.]+)ms"
    r"(?: commit(?:\+ingest)?=(?P<commit_ms>[0-9.]+)ms)?")
TOTAL_VRAM_RE = re.compile(r"\[Qwen4\] Total VRAM allocated.*?: ([0-9.]+) GiB")
DRAFTER_VRAM_RE = re.compile(r"\[dflash2-q4\].*GPU alloc: ([0-9.]+) GiB")
DRAFTER_MEM_RE = re.compile(r"\|\- drafter:\s+([0-9.]+) GiB")
MOE_VRAM_RE = re.compile(r"\[moe-cache\].*?VRAM ([0-9.]+) GiB")

WORDS = (
    "archive bridge calm dawn edge field grain harbor island journal kernel ladder "
    "meadow narrow ocean pencil quiet river stone timber urban valley window yellow "
    "zebra anchor beacon candle desert ember forest garden hollow ivory jasmine kettle "
    "lantern marble nectar orchard pebble quartz ribbon silver temple umbrella velvet "
    "whisper xenon yonder zenith"
).split()


def make_prompt(approx_tokens: int) -> str:
    if approx_tokens <= 32:
        return "Say hello in one short sentence."
    # ~0.75 tokens per English word plus punctuation and the chat template.
    n = max(4, int(approx_tokens * 0.78))
    text = " ".join(WORDS[(i * 7 + 3) % len(WORDS)] for i in range(n))
    return f"Summarize the following notes in two sentences. {text}."


def ndiff(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    d = sum(x != y for x, y in zip(a[:n], b[:n])) + abs(len(a) - len(b))
    return d


def median_range(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"n": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def parse_run(stdout: str, stderr: str) -> dict:
    text = stdout + "\n" + stderr
    out: dict = {}
    pre = PREFILL_RE.search(text)
    dec = DECODE_RE.search(text)
    tok = TOKENS_RE.search(stdout)
    if pre:
        out.update(prefill_tokens=int(pre.group(1)), prefill_ms=float(pre.group(2)),
                   prefill_tok_s=float(pre.group(3)), first_token=int(pre.group(4)))
    if dec:
        out.update(decode_tokens=int(dec.group(1)), decode_steps=int(dec.group(2)),
                   decode_ms=float(dec.group(3)), decode_tok_s=float(dec.group(4)))
    if tok:
        out["tokens"] = [int(x) for x in tok.group(1).split()]
    specs = [m.groupdict() for m in SPEC_RE.finditer(text)]
    if specs:
        # Last line is the whole-run summary printed by the engine.
        s = specs[-1]
        out["spec"] = {
            "kind": s["kind"], "k": int(s["k"]), "drafted": int(s["drafted"]),
            "accepted": int(s["accepted"]), "accept_rate": float(s["accept_rate"]),
            "avg_tok_per_step": float(s["avg_tok"]),
            "draft_ms": float(s["draft_ms"]), "verify_ms": float(s["verify_ms"]),
            "commit_ms": float(s["commit_ms"]) if s["commit_ms"] is not None else None,
        }
    vrams = TOTAL_VRAM_RE.findall(text)
    if vrams:
        out["qwen4_vram_gib"] = float(vrams[-1])
    dvrams = DRAFTER_VRAM_RE.findall(text)
    if dvrams:
        out["dflash_total_vram_gib"] = float(dvrams[-1])
    dmrams = DRAFTER_MEM_RE.findall(text)
    if dmrams:
        out["drafter_vram_gib"] = float(dmrams[-1])
    elif dvrams:
        out["drafter_vram_gib"] = float(dvrams[-1])
    mvrams = MOE_VRAM_RE.findall(text)
    if mvrams:
        out["moe_cache_vram_gib"] = float(mvrams[-1])
    return out


def mode_label(mode: str, k: int) -> str:
    return f"{mode}-k{k}" if mode in ("mtp", "dflash") else mode


def build_cmd(args, prompt: str, mode: str, k: int) -> list[str]:
    cmd = [
        str(args.binary), "--model", str(args.model), "--kernels", str(args.kernels),
        "--device", str(args.device), "--chat", prompt,
        "--max-tokens", str(args.max_tokens), "--max-seq", str(args.max_seq),
        "--kv-quant", "int8", "--moe-cache-slots", str(args.moe_cache_slots),
        "--moe-host-gb", str(args.moe_host_gb), "--no-vision", "--greedy",
        "--print-tokens", "--no-update-check",
    ]
    if args.ngram_table:
        cmd += ["--ngram-table", str(args.ngram_table)]
    if args.moe_hot_profile:
        cmd += ["--moe-hot-profile", str(args.moe_hot_profile)]
    if args.prefill_chunk:
        cmd += ["--prefill-chunk", str(args.prefill_chunk)]
    if mode == "plain":
        cmd += ["--mtp-k", "0"]
    elif mode == "mtp":
        cmd += ["--mtp-k", str(k)]
    elif mode == "dflash":
        cmd += ["--dflash", str(args.dflash), "--dflash-k", str(k)]
    else:
        raise ValueError(mode)
    cmd += list(args.extra_arg or [])
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xe-serve", "--binary", dest="binary", type=Path, default=Path("build/xe-serve"))
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--dflash", required=True, type=Path)
    ap.add_argument("--kernels", type=Path, default=Path("kernels"))
    ap.add_argument("--ngram-table", type=Path, default=None)
    ap.add_argument("--moe-hot-profile", type=Path, default=None)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--moe-cache-slots", default="auto")
    ap.add_argument("--moe-host-gb", default="14")
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--contexts", default="29,512,2048", help="Approximate prompt token lengths")
    ap.add_argument("--mtp-ks", default="2,3")
    ap.add_argument("--dflash-ks", default="1,3,5,7")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--timeout-s", type=int, default=600)
    ap.add_argument("--lock", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--extra-arg", action="append", default=[])
    args = ap.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    mtp_ks = [int(x) for x in args.mtp_ks.split(",") if x.strip()]
    dflash_ks = [int(x) for x in args.dflash_ks.split(",") if x.strip()]
    arms = [("plain", 0)] + [("mtp", k) for k in mtp_ks] + [("dflash", k) for k in dflash_ks]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out.parent / (args.out.stem + "-raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    prompts = {ctx: make_prompt(ctx) for ctx in contexts}

    for ctx in contexts:
        prompt = prompts[ctx]
        for rep in range(args.repeats):
            for mode, k in arms:
                label = mode_label(mode, k)
                cmd = build_cmd(args, prompt, mode, k)
                full = cmd
                if args.lock:
                    full = ["flock", str(args.lock)] + full
                tag = f"ctx{ctx}-{label}-r{rep}"
                print(f"run {tag}", flush=True)
                t0 = time.time()
                try:
                    proc = subprocess.run(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                          text=True, timeout=args.timeout_s)
                    rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
                    err = None
                except subprocess.TimeoutExpired as exc:
                    rc = 124
                    stdout = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                    stderr = (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                    err = f"timeout after {args.timeout_s}s"
                wall = time.time() - t0
                (raw_dir / f"{tag}.stdout.log").write_text(stdout)
                (raw_dir / f"{tag}.stderr.log").write_text(stderr)
                row = {
                    "context_approx": ctx, "mode": mode, "k": k, "label": label, "repeat": rep,
                    "status": "ok" if rc == 0 else "error", "returncode": rc,
                    "wall_s": round(wall, 3), "cmd": cmd,
                    "prompt_sha256": __import__("hashlib").sha256(prompt.encode()).hexdigest(),
                }
                if err:
                    row["error"] = err
                if rc == 0:
                    parsed = parse_run(stdout, stderr)
                    row.update(parsed)
                    if "tokens" not in parsed or "decode_tok_s" not in parsed:
                        row["status"] = "parse_error"
                        row["error"] = "missing [decode] or [tokens] in output"
                else:
                    row["error"] = row.get("error") or (stderr + stdout)[-2000:]
                rows.append(row)
                with args.out.open("a") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                print(f"  {row['status']} wall={wall:.1f}s prefill={row.get('prefill_tok_s')} "
                      f"decode={row.get('decode_tok_s')} vram={row.get('qwen4_vram_gib')}", flush=True)

    # Parity: every repeat must match itself and the plain baseline for that context.
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    for ctx in contexts:
        base = next((r for r in ok_rows if r["context_approx"] == ctx and r["mode"] == "plain" and r["repeat"] == 0), None)
        if not base:
            continue
        ref_tokens = base["tokens"]
        for r in ok_rows:
            if r["context_approx"] == ctx:
                r["ndiff_vs_plain"] = ndiff(r["tokens"], ref_tokens)
    for ctx in contexts:
        for mode, k in arms:
            label = mode_label(mode, k)
            rr = [r for r in ok_rows if r["context_approx"] == ctx and r["label"] == label]
            if len(rr) >= 2:
                ref = rr[0]["tokens"]
                for r in rr:
                    r["ndiff_vs_repeat0"] = ndiff(r["tokens"], ref)

    # Rewrite JSONL with parity fields.
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))

    summary: dict = {"model": str(args.model), "dflash": str(args.dflash),
                     "contexts": {}, "commands": {}}
    for ctx in contexts:
        ps = {}
        for mode, k in arms:
            label = mode_label(mode, k)
            rr = [r for r in ok_rows if r["context_approx"] == ctx and r["label"] == label]
            if not rr:
                continue
            spec = next((r.get("spec") for r in rr if r.get("spec")), None)
            ps[label] = {
                "n": len(rr),
                "prefill_tokens": sorted({r.get("prefill_tokens") for r in rr if r.get("prefill_tokens") is not None}),
                "prefill_tok_s": median_range([r["prefill_tok_s"] for r in rr if "prefill_tok_s" in r]),
                "decode_tok_s": median_range([r["decode_tok_s"] for r in rr if "decode_tok_s" in r]),
                "decode_ms": median_range([r["decode_ms"] for r in rr if "decode_ms" in r]),
                "drafted": median_range([r["spec"]["drafted"] for r in rr if r.get("spec")]),
                "accepted": median_range([r["spec"]["accepted"] for r in rr if r.get("spec")]),
                "accept_rate": median_range([r["spec"]["accept_rate"] for r in rr if r.get("spec")]),
                "avg_tok_per_step": median_range([r["spec"]["avg_tok_per_step"] for r in rr if r.get("spec")]),
                "draft_ms": median_range([r["spec"]["draft_ms"] for r in rr if r.get("spec")]),
                "verify_ms": median_range([r["spec"]["verify_ms"] for r in rr if r.get("spec")]),
                "qwen4_vram_gib": sorted({r.get("qwen4_vram_gib") for r in rr if r.get("qwen4_vram_gib") is not None}),
                "drafter_vram_gib": sorted({r.get("drafter_vram_gib") for r in rr if r.get("drafter_vram_gib") is not None}),
                "moe_cache_vram_gib": sorted({r.get("moe_cache_vram_gib") for r in rr if r.get("moe_cache_vram_gib") is not None}),
                "ndiff_vs_plain": sorted({r.get("ndiff_vs_plain") for r in rr if r.get("ndiff_vs_plain") is not None}),
                "ndiff_vs_repeat0": sorted({r.get("ndiff_vs_repeat0") for r in rr if r.get("ndiff_vs_repeat0") is not None}),
                "spec": spec,
            }
        summary["contexts"][ctx] = ps
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {args.out} and {summary_path}")

    failures = [r for r in rows if r.get("status") != "ok"]
    parity_bad = [r for r in rows if r.get("ndiff_vs_plain") not in (None, 0) or
                  r.get("ndiff_vs_repeat0") not in (None, 0)]
    return 1 if (failures or parity_bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
