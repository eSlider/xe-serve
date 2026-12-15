#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""GPU regression for Qwen4 adaptive MTP depth as two decoding jobs become one.

Check serial greedy parity, solo K=3 counters and shared verify width in both
orders. The optional fixed-depth counter check needs the slot handoff fix.
"""
import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path

from spec_parity_sweep import compare, parse_cell, serve, stream, verify_rows

LONG = ("Write an extensive Rust library that parses a streaming CSV file. "
        "Include complete code, 16 unit tests, examples and performance analysis.")
SHORT = ("Write a detailed essay of at least 2500 words on scheduling railway timetables. "
         "Give concrete examples of capacity planning, connection times and disruption recovery.")


def counters(reply):
    t = reply["timings"]
    return t["spec_drafted"], t["spec_accepted"], t["draft_rounds"]


def stagger(args, short, long_first):
    jobs = [(args, LONG), (short, SHORT)]
    if not long_first:
        jobs.reverse()
    first = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(stream, *jobs[0], True, False, first_piece=first)
        if not first.wait(30):
            raise RuntimeError("first request produced no text")
        time.sleep(0.075)
        b = pool.submit(stream, *jobs[1], True, False)
        survivor, peer = (a, b) if long_first else (b, a)
        other = peer.result()
        if survivor.done():
            raise RuntimeError("long stream did not outlive the short stream")
        result = survivor.result()
    for r in (result, other):
        if r["timings"].get("spec_batched_steps", 0) <= 0:
            raise RuntimeError("requests did not share a verify step")
    return result, other


def check_prefix(args, refs):
    # spec_batched_steps counts shared verification, even with serial drafts.
    # Require the multi-row readback too, independently for each sampling mode.
    os.environ.update(XE_EXL3_MTP_COLS="65536", XE_MTP_BATCH_K="3", XE_MTP_BATCH_DRAFT="1")
    log = args.out / "prefix.log"
    with serve(args, parse_cell("mtp/5/2"), 8192, log):
        for top_k in (None, 0, 65):
            start = log.stat().st_size
            barrier = threading.Barrier(2)
            with ThreadPoolExecutor(2) as pool:
                jobs = [pool.submit(stream, args, text, True, False, barrier, sample_top_k=top_k)
                        for text in (LONG, SHORT)]
                replies = [job.result() for job in jobs]
            for ref, reply in zip(refs, replies):
                timings = reply["timings"]
                if not reply["pieces"] or not timings.get("spec_batched_steps") or not timings.get("spec_drafted"):
                    raise RuntimeError(f"no shared verification for top_k={top_k}")
                if top_k is None and compare(ref, reply)["ndiff"] != 0:
                    raise RuntimeError("greedy output differs from the serial target")
            if top_k is not None and b"MTP draft readback rows=2 cols=65536" not in log.read_bytes()[start:]:
                raise RuntimeError(f"missing packed readback for top_k={top_k}")
            print(f"PASS EXL3 prefix, two streams, top_k={top_k} (None means greedy)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build/xe-serve")
    parser.add_argument("--kernels", default="kernels")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mtp-weights")
    parser.add_argument("--ngram-table")
    parser.add_argument("--exl3-prefix", action="store_true",
                        help="check packed draft readback on single-GPU EXL3 instead of handoff counters")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--port", type=int, default=18976)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--check-handoff-state", action="store_true",
                        help="also check fixed-depth survivor counters with the slot restoration fix")
    parser.set_defaults(max_tokens=256, kv_quant="int8", prefill_chunk=1536, prefix_cache=False)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    short = copy(args)
    short.max_tokens = args.max_tokens if args.exl3_prefix else 72
    with serve(args, None, 8192, args.out / "serial.log"):
        ref = stream(args, LONG, True, False)
        ref_short = stream(short, SHORT, True, False)
    for r, limit in ((ref, args.max_tokens), (ref_short, short.max_tokens)):
        if not r["pieces"] or r["timings"]["predicted_n"] != limit:
            raise RuntimeError("incomplete serial reference")
    if args.mtp_weights:
        os.environ["XE_MTP_WEIGHTS"] = args.mtp_weights
    if args.exl3_prefix:
        check_prefix(args, (ref, ref_short))
        return
    fixed_solo = None
    for adaptive in (False, True):
        os.environ["XE_MTP_ADAPTIVE_K"] = str(int(adaptive))
        log = args.out / f"mtp-{int(adaptive)}.log"
        with serve(args, parse_cell("mtp/3/2"), 8192, log):
            solo = stream(args, LONG, True, False)
            if solo["timings"]["predicted_n"] != args.max_tokens or compare(ref, solo)["ndiff"] != 0:
                raise RuntimeError("solo MTP differs from serial")
            if not adaptive:
                fixed_solo = counters(solo)
            elif counters(solo) != fixed_solo:
                raise RuntimeError("adaptive depth changed the solo draft counters")
            for long_first in (True, False):
                got, peer = stagger(args, short, long_first)
                if (got["timings"]["predicted_n"] != args.max_tokens or
                        peer["timings"]["predicted_n"] != short.max_tokens):
                    raise RuntimeError("incomplete staggered streams")
                if compare(ref, got)["ndiff"] != 0 or compare(ref_short, peer)["ndiff"] != 0:
                    raise RuntimeError("staggered streams differ from serial")
                if args.check_handoff_state and not adaptive and counters(solo) != counters(got):
                    raise RuntimeError(f"solo vs surviving draft counters {counters(solo)} vs {counters(got)}")
                if adaptive:
                    drafted, _, rounds = counters(got)
                    if not 2 * rounds < drafted < 3 * rounds:
                        raise RuntimeError("expected both K=2 and K=3 in the surviving stream")
        rows = verify_rows(log.read_text(errors="replace"))["max"]
        if rows != (6 if adaptive else 8):
            raise RuntimeError(f"unexpected maximum shared verify width {rows}")
        print(f"PASS adaptive={adaptive} both survivor orders, max shared verify rows={rows}")


if __name__ == "__main__":
    main()
