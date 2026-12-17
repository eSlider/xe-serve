#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Regression for the 0-spill gate itself, not for the kernels it gates.

`kernels/build_all.sh` decides PASS from `.ze_info` YAML that it parses inline. That parser is the
only thing standing between a spilled kernel and a release, and nothing runs it unless ocloc is
installed. The failure it must never have is the silent one: a renamed or missing IGC field turns
every kernel into "0 spills" and the gate keeps printing PASS.

No GPU, no ocloc, no network. The parser is lifted out of the script text and called directly.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = (ROOT / "kernels/build_all.sh").read_text()

failures = []


def check(ok, what):
    print(("[PASS] " if ok else "[FAIL] ") + what)
    if not ok:
        failures.append(what)


# Lift `parse_stats` (and the `ze_info_text` it belongs to) out of the embedded Python.
start = SCRIPT.index("def ze_info_text")
end = SCRIPT.index("ocloc_bin = os.environ.get")
ns = {"re": re, "struct": __import__("struct"), "os": __import__("os")}
exec(SCRIPT[start:end], ns)
parse_stats = ns["parse_stats"]

# 1. A spilled kernel is reported with its spill size, and a clean one with 0.
yaml = """
kernels:
  - name: q4_matmul_w8a16
    grf_count: 256
    spill_size: 0
  - name: q4_decode_fused_m4
    grf_count: 128
    spill_size: 16
kernels_misc_info:
  - name: q4_matmul_w8a16
    spill_size: 4
"""
stats = parse_stats(yaml)
check(stats.get("q4_matmul_w8a16") == (256, 0), "spill_size: 0 parses as 0 spills")
check(stats.get("q4_decode_fused_m4") == (128, 16), "8-byte spill is reported, not rounded away")
check(len(stats) == 2, "kernels after the kernels_misc_info split are not counted (got %d of 2)" % len(stats))

# 2. Documented hazard: a kernel block without `spill_size` is treated as 0 spills. If IGC renames the
# field, the gate would pass everything, so the count gate below is the only thing left that notices.
check(parse_stats("kernels:\n  - name: k\n    grf_count: 128\n") == {"k": (128, 0)},
      "a missing spill_size field defaults to 0 spills (known silent-pass path)")

# 3. A block without grf_count is dropped entirely from the gate. Same story, so the exact kernel
# count is the guard that keeps the gate honest. It must stay in the script and it must be an equality.
check('if len(stats) != exp_n:' in SCRIPT and 'DEV_EXPECTED_COUNTS.get((stem, dev), expected_n)' in SCRIPT,
      "kernel-count gate compares with != (not a lower bound)")
check("KERNEL COUNT GATE FAILED" in SCRIPT, "kernel-count gate raises instead of warning")
check("DISPATCHED KERNEL FILTER EMPTY" in SCRIPT,
      "a prefix filter that matches nothing raises instead of gating zero kernels")
check('if spills:' in SCRIPT and "HARD 0-SPILL GATE FAILED" in SCRIPT,
      "a non-zero spill raises HARD 0-SPILL GATE FAILED")

# 4. Every module is gated on both device profiles, and the decode modules are gated on 128 GRF too.
check('DEVS = [d.strip() for d in os.environ.get("KERNEL_DEVS", "bmg_g21,bmg_g31")' in SCRIPT
      and 'for dev in DEVS:' in SCRIPT, "both bmg_g21 and bmg_g31 are checked by default")
check("(g != 128 or sp != 0)" in SCRIPT, "128-GRF decode modules fail on the wrong GRF count as well as spills")

print()
if failures:
    print("%d CHECK(S) FAILED" % len(failures))
    sys.exit(1)
print("ALL 0-SPILL GATE CHECKS PASSED!")
