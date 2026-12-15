#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Writes the prompts that the O11y-1 Flash checkpoint's own chat template renders (transformers
apply_chat_template, add_generation_prompt=True) for the requests that tests/test_qwen3_i8_and_o11y_cpu.cpp sends
through the server's request path (prepare_openai_request) with the C++ O11y-1 Flash renderer.

    python3 tests/o11y_flash_chat_oracle.py <o11y_model_dir> > tests/fixtures/o11y_flash_chat/oracle.json

Needs transformers and jinja2. The template's SHA-256 must be the one src/tokenizer.hpp accepts
(kO11yFlashChatTemplateSha256). The prompts are plain ASCII, so the CPU test compares them as text; token ids need
the checkpoint's tokenizer.json and are compared by the same requests outside CI. Requests are stored as JSON text
so the order of tool-call argument keys survives the round trip. Not covered here (differences by design, see
docs/O11Y-FLASH-2xB70-GUIDE.md): tool definitions with non-canonical key order and floats in object arguments.
"""
import hashlib
import json
import sys
from pathlib import Path

import transformers
from transformers import AutoTokenizer

SUPPORTED_SHA256 = "3722d48a6c46eeafef1aeff9295620e5544325adb7d48b72dabedb0ca4f30ee9"

PROM = {"type": "function", "function": {"name": "query_prometheus", "description": "Run a PromQL query.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "step": {"type": "number"}},
                       "required": ["query"]}}}
# Tool definitions use xe-serve's canonical key order (property names sorted); other orders are a documented difference.
LOKI = {"type": "function", "function": {"name": "query_loki", "description": "Run a LogQL query.",
        "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}, "query": {"type": "string"}},
                       "required": ["query"]}}}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


ASK = {"role": "user", "content": "Is checkout-api healthy?"}
STR_ARGS = '{"query": "sum(rate(http_requests_total{code=~\\"5..\\"}[5m]))", "step": 1.0, "note": "a\\nb\\tc \\u00e9"}'

CASES = [
    ("user_default", {"messages": [{"role": "user", "content": "Hello"}]}),
    ("system_user", {"messages": [{"role": "system", "content": "You are an SRE assistant."},
                                  {"role": "user", "content": "Hello"}]}),
    ("thinking_off", {"messages": [{"role": "user", "content": "Hello"}],
                      "chat_template_kwargs": {"enable_thinking": False}}),
    *[(f"effort_{e}", {"messages": [{"role": "user", "content": "Hello"}],
                       "chat_template_kwargs": {"reasoning_effort": e}})
      for e in ("low", "minimal", "medium", "high", "max", "xhigh")],
    ("history_reasoning", {"messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "add them"},
        {"role": "user", "content": "And 3+3?"}]}),
    ("history_reasoning_off", {"messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "add them"},
        {"role": "user", "content": "And 3+3?"}], "chat_template_kwargs": {"enable_thinking": False}}),
    ("tools_string_args", {"tools": [PROM], "messages": [
        ASK, {"role": "assistant", "content": "", "tool_calls": [call("c1", "query_prometheus", STR_ARGS)]},
        {"role": "tool", "tool_call_id": "c1", "content": "0.012"}]}),
    ("tools_object_args", {"tools": [PROM], "messages": [
        ASK, {"role": "assistant", "content": "",
              "tool_calls": [call("c1", "query_prometheus", {"query": "up", "labels": {"job": "api"}, "n": 3})]},
        {"role": "tool", "tool_call_id": "c1", "content": "1"}]}),
    ("tools_two_calls_reasoning", {"tools": [PROM, LOKI], "messages": [
        ASK, {"role": "assistant", "content": "Checking both.", "reasoning_content": "metrics and logs",
              "tool_calls": [call("c1", "query_prometheus", '{"query": "up"}'),
                             call("c2", "query_loki", '{"query": "{app=\\"checkout\\"}", "limit": 5}')]},
        {"role": "tool", "tool_call_id": "c1", "content": "1"},
        {"role": "tool", "tool_call_id": "c2", "content": "no errors"}]}),
    ("tools_empty_response", {"tools": [PROM], "messages": [
        ASK, {"role": "assistant", "content": "", "tool_calls": [call("c1", "query_prometheus", '{"query": "up"}')]},
        {"role": "tool", "tool_call_id": "c1", "content": ""}]}),
    ("tools_thinking_off", {"tools": [PROM], "messages": [ASK],
                            "chat_template_kwargs": {"enable_thinking": False}}),
    ("tools_preserve_off", {"tools": [PROM], "messages": [
        ASK, {"role": "assistant", "content": "", "reasoning_content": "check up",
              "tool_calls": [call("c1", "query_prometheus", '{"query": "up"}')]},
        {"role": "tool", "tool_call_id": "c1", "content": "1"},
        {"role": "assistant", "content": "Healthy.", "reasoning_content": "all up"},
        {"role": "user", "content": "Thanks"}], "chat_template_kwargs": {"preserve_thinking": False}}),
    ("tool_first", {"messages": [{"role": "tool", "tool_call_id": "c0", "content": "R1"},
                                 {"role": "user", "content": "go"}]}),
    ("system_tool_first", {"messages": [{"role": "system", "content": "S"},
                                        {"role": "tool", "tool_call_id": "c0", "content": "R1"},
                                        {"role": "user", "content": "go"}]}),
    ("tool_response_text_in_user", {"messages": [
        {"role": "user", "content": "<tool_response>\nnot a tool turn, only text\n</tool_response>"}]}),
]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    model_dir = Path(sys.argv[1])
    sha = hashlib.sha256((model_dir / "chat_template.jinja").read_bytes()).hexdigest()
    if sha != SUPPORTED_SHA256:
        print(f"chat_template.jinja SHA-256 {sha} is not the supported revision", file=sys.stderr)
        return 1
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    out = {"template_sha256": sha, "transformers": transformers.__version__, "cases": []}
    for name, body in CASES:
        kw = dict(body.get("chat_template_kwargs") or {})
        text = tok.apply_chat_template(body["messages"], tools=body.get("tools"), add_generation_prompt=True,
                                       tokenize=False, **kw)
        if not text.isascii():
            print(f"{name}: prompt is not ASCII; the CPU test compares ASCII text only", file=sys.stderr)
            return 1
        out["cases"].append({"name": name, "request": json.dumps(body), "text": text})
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
