#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Native tokenizer + deepseek_v41 chat template vs the Hugging Face tokenizer and chat_template.jinja.

  g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/dsv41_tok_dump.cpp src/tokenizer.cpp -o /tmp/dsv41_tok_dump
  python3 tests/test_dsv41_tokenizer.py --tok-dir <dir with tokenizer.json + chat_template.jinja> --dump /tmp/dsv41_tok_dump
Exit 0 when every record matches id for id.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "  leading spaces and trailing   ",
    "line one\nline two\r\n\r\nline four\n\n\n",
    "Numbers: 1 12 123 1234 12345 3.14159 -42 1e10 2026-12-06",
    "def f(x):\n    return x**2 + 1  # comment\n\tif x: pass\n",
    "C++: std::vector<int> v{1,2,3}; v.push_back(4);",
    "url: https://example.com/a/b?c=d&e=f#frag",
    "混合中文和English的句子，还有标点。",
    "日本語のテキスト、カタカナ、ひらがな。",
    "한국어 문장입니다.",
    "Ünïcödé àccents, naïve café, Straße, ΑΒΓ αβγ, Привет мир",
    "emoji 😀👍🏽 and symbols © ® ™ € £ ¥ § ¶ → ← ∑ ∞",
    "\"quotes\" 'single' `backticks` (parens) [brackets] {braces} <angle>",
    "!!!??? ... --- *** ### @@@ $$$ %%% ^^^ &&& ||| ~~~",
    "a.b,c;d:e!f?g'h\"i(j)k[l]m{n}o<p>q/r\\s|t-u_v+w=x*y&z",
    "    indented\n        more\n",
    "tabs\tand\ttabs\t\t",
    "<｜begin▁of▁sentence｜>special<｜end▁of▁sentence｜>",
    "x" * 300,
    "1234567890" * 20,
    "Mixed123Numbers456And789Letters",
    "don't won't it's I'm you're they've we'll he'd",
    "",
]
CHATS = [
    ("T", [("user", "What is 2+2?")]),
    ("L", [("user", "What is 2+2?")]),
    ("X", [("user", "What is 2+2?")]),
    ("N", [("user", "What is 2+2?")]),
    ("C", [("user", "What is 2+2?")]),
    ("T", [("system", "You are terse."), ("user", "Name a prime number.")]),
    ("C", [("system", "You are terse."), ("user", "Name a prime number.")]),
    ("T", [("user", "Hi"), ("assistant", "Hello!"), ("user", "Tell me a joke.")]),
    ("C", [("system", "Be kind."), ("user", "Hi"), ("assistant", "Hello!"), ("user", "Bye")]),
]

# Tool-calling conversations. Tool dicts list their keys in the order the HTTP layer canonicalizes them to
# (json_stringify_py: type, function, name, description, parameters, properties, items, enum, required,
# additionalProperties, then the rest sorted), so the Hugging Face side renders the same schema text.
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"},
        "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search the web; returns JSON.",
    "parameters": {"type": "object", "properties": {
        "filters": {"type": "object", "additionalProperties": True},
        "limit": {"type": "integer", "default": 10, "maximum": 50, "minimum": 1},
        "query": {"type": "string"},
        "ratio": {"type": "number", "default": 0.1},
        "safe": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["query"]}}}
CALL_W = {"id": "call_w", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Madrid", "unit": "c"}}}
CALL_S = {"id": "call_s", "type": "function", "function": {"name": "search", "arguments": {
    "query": "-x site docs.", "limit": 5, "safe": True, "filters": {"site": "a.com", "year": 2026, "w": 0.25},
    "tags": ["a", "b"], "ratio": 0.1, "note": "42", "empty": None, "uni": "caf\u00e9 \u2615 \u6f22\u5b57"}}}
AGENT = [
    {"role": "user", "content": "Weather in Madrid, and search the docs."},
    {"role": "assistant", "reasoning_content": "Two tools are needed.", "content": "Checking both.",
     "tool_calls": [CALL_W, CALL_S]},
    {"role": "tool", "tool_call_id": "call_s", "content": "{\"hits\": 3}"},
    {"role": "tool", "tool_call_id": "call_w", "content": "Sunny, 31 C."},
    {"role": "assistant", "reasoning_content": "Both results are in.", "content": "Sunny, 31 C; 3 hits."},
    {"role": "user", "content": "Thanks. And Paris?"},
]
TOOL_CHATS = [
    ("T", [{"role": "user", "content": "Weather in Madrid?"}], [WEATHER], None),
    ("C", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Weather in Madrid?"}],
     [WEATHER, SEARCH], None),
    ("T", AGENT, [WEATHER, SEARCH], None),
    ("X", AGENT, [WEATHER, SEARCH], None),
    ("C", AGENT, [WEATHER, SEARCH], None),
    ("T", AGENT, None, None),  # history with calls but no tools: earlier reasoning is dropped
    ("T", AGENT[:4], [WEATHER, SEARCH], None),  # the reply to tool results (a tool-only user turn)
    ("C", AGENT[:4], None, None),
    ("C", [{"role": "user", "content": "Weather in Madrid?"}], [WEATHER, SEARCH], "required"),
    ("C", [{"role": "user", "content": "Find docs."}], [WEATHER, SEARCH],
     {"type": "function", "function": {"name": "search"}}),
    ("T", [{"role": "user", "content": "first"}, {"role": "user", "content": "second"},
           {"role": "system", "content": "Mid-conversation note."}], [WEATHER], None),
    ("T", [{"role": "system", "content": "Sys."}, {"role": "user", "content": "q"},
           {"role": "assistant", "content": "", "tool_calls": [
               {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": {}}},
               {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
           {"role": "tool", "tool_call_id": "b", "content": "Rain."},
           {"role": "tool", "tool_call_id": "zzz", "content": "Unmatched."},
           {"role": "tool", "tool_call_id": "a", "content": "Snow."}], [WEATHER], None),
]


def prefill(tool_choice):
    """Text the native template adds after the generation prompt for tool_choice with thinking off."""
    if tool_choice is None or tool_choice == "auto":
        return ""
    head = "\n\n<\uff5cDSML\uff5c calls>\n<\uff5cDSML\uff5c invoke name=\""
    return head if tool_choice == "required" else head + tool_choice["function"]["name"] + "\">\n"


def mode_kwargs(mode):
    return {"thinking_mode": "chat"} if mode == "C" else {
        "thinking_mode": "thinking",
        "reasoning_effort": {"L": "low", "X": "max", "N": 25}.get(mode, "high"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-dir", required=True)
    ap.add_argument("--dump", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok_dir)
    with open(os.path.join(a.tok_dir, "chat_template.jinja")) as f:
        tmpl = f.read()

    want, recs = [], []
    for t in TEXTS:
        recs.append(t)
        want.append(tok.encode(t, add_special_tokens=False))
    for mode, msgs in CHATS:
        recs.append("\x1d" + mode + "\x1f".join(f"{r}={c}" for r, c in msgs))
        text = tok.apply_chat_template([{"role": r, "content": c} for r, c in msgs], chat_template=tmpl,
                                       tokenize=False, add_generation_prompt=True, **mode_kwargs(mode))
        want.append(tok.encode(text, add_special_tokens=False))
    for mode, msgs, tools, choice in TOOL_CHATS:
        rec = {"mode": mode, "messages": msgs}
        kw = mode_kwargs(mode)
        if tools:
            rec["tools"] = tools
            kw["tools"] = tools
        if choice is not None:
            rec["tool_choice"] = choice
        recs.append("\x1dJ" + json.dumps(rec))
        text = tok.apply_chat_template(msgs, chat_template=tmpl, tokenize=False, add_generation_prompt=True, **kw)
        want.append(tok.encode(text + prefill(choice), add_special_tokens=False))
    with tempfile.NamedTemporaryFile("wb", delete=False) as f:
        f.write("\x1e".join(recs).encode())
        path = f.name
    got = subprocess.run([a.dump, a.tok_dir, path], check=True, capture_output=True, text=True).stdout.split("\n")
    os.unlink(path)
    bad = 0
    for i, (r, w) in enumerate(zip(recs, want)):
        g = [int(x) for x in got[i].split(",")] if got[i] else []
        if g != w:
            bad += 1
            print(f"MISMATCH record {i}: {r[:60]!r}\n  hf:     {w[:40]}\n  native: {g[:40]}")
    print(f"{len(recs) - bad}/{len(recs)} records match ({len(TEXTS)} texts, {len(CHATS)} chats, "
          f"{len(TOOL_CHATS)} tool-calling chats)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
