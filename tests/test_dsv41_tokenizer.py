#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Native tokenizer + deepseek_v41 chat template vs the Hugging Face tokenizer and chat_template.jinja.

  g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/dsv41_tok_dump.cpp src/tokenizer.cpp -o /tmp/dsv41_tok_dump
  python3 tests/test_dsv41_tokenizer.py --tok-dir <dir with tokenizer.json + chat_template.jinja> --dump /tmp/dsv41_tok_dump
Exit 0 when every record matches id for id.
"""
import argparse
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
    ("C", [("user", "What is 2+2?")]),
    ("T", [("system", "You are terse."), ("user", "Name a prime number.")]),
    ("C", [("system", "You are terse."), ("user", "Name a prime number.")]),
    ("T", [("user", "Hi"), ("assistant", "Hello!"), ("user", "Tell me a joke.")]),
    ("C", [("system", "Be kind."), ("user", "Hi"), ("assistant", "Hello!"), ("user", "Bye")]),
]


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
                                       tokenize=False, add_generation_prompt=True,
                                       thinking_mode="thinking" if mode == "T" else "chat")
        want.append(tok.encode(text, add_special_tokens=False))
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
    print(f"{len(recs) - bad}/{len(recs)} records match ({len(TEXTS)} texts, {len(CHATS)} chats)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
