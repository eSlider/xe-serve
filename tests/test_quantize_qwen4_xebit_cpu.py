#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only, offline checks for tools/quantize_qwen4_xebit.py (no GPU, no network, no model files).

  python3 tests/test_quantize_qwen4_xebit_cpu.py

Needs torch, safetensors and numpy.
  1. The tool starts in both modes: the first log line names the mode (GPTQ or RTN) instead of raising NameError.
  2. --expert-chunk-gate-up / --expert-chunk-down reject values below 1 at the command line.
  3. solve_experts_fast gives byte-identical packs for any expert chunk size, so the chunk flags change peak
     device memory only.

What this does not prove: XPU or CUDA numerics, peak memory on a real card, or any quality number.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "quantize_qwen4_xebit.py"
sys.path.insert(0, str(TOOL.parent))
import quantize_qwen4_xebit as tool  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + detail) if detail and not ok else ''}")
    failures += 0 if ok else 1


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    empty_src = tmp / "empty_bf16"
    empty_src.mkdir()

    # 1. Startup log line in both modes. The empty source then fails on its missing index, after the log line.
    for mode, extra in (("RTN", ["--rtn-only"]), ("GPTQ", ["--corpus-pt", tmp / "corpus.pt"])):
        r = run("--bf16-dir", empty_src, "--stage-dir", tmp / f"stage_{mode}", "--device", "cpu", *extra)
        check(f"{mode} mode starts without NameError", "NameError" not in r.stderr, r.stderr[-400:])
        check(f"{mode} mode logs its mode and expert chunks",
              f"mode={mode} | expert_chunks=gate_up:64,down:256" in r.stdout, r.stdout[-400:])

    # 2. Chunk flags are validated where they enter.
    for flag in ("--expert-chunk-gate-up", "--expert-chunk-down"):
        for bad in ("0", "-4"):
            r = run("--bf16-dir", empty_src, "--stage-dir", tmp / "stage_bad", "--rtn-only", flag, bad)
            check(f"{flag} {bad} is rejected", r.returncode == 2 and "positive integer" in r.stderr, r.stderr[-300:])
    r = run("--bf16-dir", empty_src, "--stage-dir", tmp / "stage_ok", "--rtn-only",
            "--expert-chunk-gate-up", "8", "--expert-chunk-down", "16")
    check("custom chunk sizes reach the log line", "expert_chunks=gate_up:8,down:16" in r.stdout, r.stdout[-400:])

# 3. Expert chunk size does not change the solved packs.
torch.manual_seed(0)
experts, n, k, tokens = 6, 16, 128, 512
w_all = (torch.randn(experts, n, k) * 0.05).to(torch.bfloat16)
h_raw, eff = [], []
for e in range(experts):
    rows = 0 if e == 2 else 64 * (e + 1)  # expert 2 saw no tokens and falls back to the prior Hessian
    x = torch.randn(max(rows, 1), k, dtype=torch.float64)
    h_raw.append((x.T @ x) if rows else torch.zeros(k, k, dtype=torch.float64))
    eff.append(float(rows))
h_raw = torch.stack(h_raw).float()
eff_cnt = torch.tensor(eff, dtype=torch.float32)
x_prior = torch.randn(tokens, k, dtype=torch.float64)
h_prior = (x_prior.T @ x_prior) / tokens
signs = tool.signs_for_k(k, tool.HAD_SEED)
dev = torch.device("cpu")


def solve(chunk):
    return tool.solve_experts_fast(w_all, (h_raw,), eff_cnt, h_prior, signs, 0.05, dev, (4, 3), chunk_size=chunk)


ref = solve(experts)
check("reference solve used GPTQ for some experts", ref[4]["gptq_cnt"] > 0 and ref[3]["gptq_cnt"] > 0,
      f"gptq_cnt 4b={ref[4]['gptq_cnt']} 3b={ref[3]['gptq_cnt']}")
for chunk in (1, 4, 5):
    got = solve(chunk)
    same = all(
        torch.equal(got[bits][key], ref[bits][key]) for bits in (4, 3) for key in ("q_pack", "u_pack", "d_row")
    ) and all(got[bits]["gptq_cnt"] == ref[bits]["gptq_cnt"] for bits in (4, 3))
    check(f"chunk_size={chunk} matches chunk_size={experts} byte for byte", same)

print()
if failures:
    print(f"{failures} CHECK(S) FAILED")
    sys.exit(1)
print("ALL QUANTIZE_QWEN4_XEBIT CPU CHECKS PASSED!")
