#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Live check (needs a running server with the prefix cache on and a Qwen4 checkpoint) that a tool call keeps the
order its parameters were generated in across a client round trip.

  python3 tests/tool_call_order_live_check.py --host 127.0.0.1 --port 8000 [--apis openai,anthropic,responses]

Per API it runs three greedy, non-streaming turns: (1) a request that makes the model call `draw_box` with seven
parameters whose natural order is not alphabetical (color,x1,y1,z1,x2,y2,z2), (2) the continuation after the tool
result, with the assistant turn resent exactly as the server returned it, (3) a follow-up user message. It prints
`X-Xe-Cache-Status` and `X-Xe-Cache-Matched` per turn. Per API: OK = turn 2 is `live` and the call came back in a
non-alphabetical order; FAIL = turn 2 is not `live` (what a server that re-sorts the arguments does);
INCONCLUSIVE = no call with at least two parameters, or turn 2 is live but the call came back alphabetical. Exit
code: 1 if any API FAILs (a failure is never hidden by an inconclusive one), else 2 if any is inconclusive, else
0. Not part of tests/cpu_suites.py: it needs a GPU server."""
import argparse
import http.client
import json
import sys

FIELDS = ["color", "x1", "y1", "z1", "x2", "y2", "z2"]
SCHEMA = {"type": "object", "properties": {"color": {"type": "string"}, **{k: {"type": "integer"} for k in FIELDS[1:]}},
          "required": FIELDS}
DESC = "Fill a box of cells between two corners (inclusive) with one color."
U1 = ("Use the draw_box tool exactly once to fill the box from corner (1,2,3) to corner (4,5,6) with the color red. "
      "Call the tool first; do not write other text before it.")
U3 = "Now use draw_box once more to fill the box from corner (7,8,9) to corner (10,11,12) with the color blue."
RESULT = "ok: 64 cells filled"


def post(args, path, body, headers=None):
    conn = http.client.HTTPConnection(args.host, args.port, timeout=1800)
    conn.request("POST", path, json.dumps(body).encode(), {"content-type": "application/json", **(headers or {})})
    resp = conn.getresponse()
    raw = resp.read()
    hdr = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:200]!r}")
    return json.loads(raw), hdr


def keys(arguments):
    obj = json.loads(arguments) if isinstance(arguments, str) else arguments
    return list(obj) if isinstance(obj, dict) else []


def openai(args):
    tool = {"type": "function", "function": {"name": "draw_box", "description": DESC, "parameters": SCHEMA}}
    msgs, out = [{"role": "user", "content": U1}], []
    for turn in (1, 2, 3):
        j, h = post(args, "/v1/chat/completions", {"model": args.model, "messages": msgs, "tools": [tool], "temperature": 0, "max_tokens": 8000})
        m = j["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        out.append((h, [keys(c["function"]["arguments"]) for c in calls]))
        sent = {"role": "assistant", "content": m.get("content") or ""}
        sent.update({k: m[k] for k in ("reasoning_content", "tool_calls") if m.get(k)})
        msgs.append(sent)
        msgs += [{"role": "tool", "tool_call_id": c["id"], "content": RESULT} for c in calls]
        if turn == 2:
            msgs.append({"role": "user", "content": U3})
    return out


def anthropic(args):
    tool = {"name": "draw_box", "description": DESC, "input_schema": SCHEMA}
    msgs, out = [{"role": "user", "content": U1}], []
    for turn in (1, 2, 3):
        j, h = post(args, "/v1/messages", {"model": args.model, "max_tokens": 8000, "temperature": 0, "tools": [tool], "messages": msgs},
                    {"anthropic-version": "2023-06-01"})
        uses = [b for b in j["content"] if b["type"] == "tool_use"]
        out.append((h, [list(b["input"]) for b in uses]))
        msgs.append({"role": "assistant", "content": j["content"]})
        res = [{"type": "tool_result", "tool_use_id": b["id"], "content": RESULT} for b in uses]
        msgs.append({"role": "user", "content": res + ([{"type": "text", "text": U3}] if turn == 2 else [])})
    return out


def responses(args):
    tool = {"type": "function", "name": "draw_box", "description": DESC, "parameters": SCHEMA}
    items, out = [{"role": "user", "content": U1}], []
    for turn in (1, 2, 3):
        j, h = post(args, "/v1/responses", {"model": args.model, "input": items, "tools": [tool], "temperature": 0,
                                            "max_output_tokens": 8000, "store": False})
        calls = [o for o in j["output"] if o["type"] == "function_call"]
        out.append((h, [keys(o["arguments"]) for o in calls]))
        items += j["output"] + [{"type": "function_call_output", "call_id": o["call_id"], "output": RESULT} for o in calls]
        if turn == 2:
            items.append({"role": "user", "content": U3})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="qwen4-xebit49")
    ap.add_argument("--apis", default="openai,anthropic,responses")
    args = ap.parse_args()
    codes = []
    for api in args.apis.split(","):
        turns = {"openai": openai, "anthropic": anthropic, "responses": responses}[api](args)
        for n, (h, orders) in enumerate(turns, 1):
            print(f"{api:9} turn {n}: {h.get('x-xe-cache-status')} matched={h.get('x-xe-cache-matched')} call key order={orders[:1]}")
        orders = [o for o in turns[0][1] if len(o) >= 2]
        shuffled = [o for o in orders if o != sorted(o)]
        live = turns[1][0].get("x-xe-cache-status") == "live"
        if not orders:
            verdict, code = "INCONCLUSIVE (no tool call with >= 2 parameters)", 2
        elif not live:
            verdict, code = "FAIL (turn 2 is not live)", 1
        elif not shuffled:
            verdict, code = "INCONCLUSIVE (turn 2 is live but the call came back alphabetical, which proves nothing)", 2
        else:
            verdict, code = "OK", 0
        print(f"{api:9} -> {verdict}")
        codes.append(code)
    return 1 if 1 in codes else max(codes, default=0)  # a failure is never hidden by an inconclusive API


if __name__ == "__main__":
    sys.exit(main())
