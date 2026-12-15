#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Write a small DeepSeek-style tokenizer for the mini test checkpoints (vocab 8192), so the CLI --chat path and the
HTTP /v1/chat/completions path can run end to end on them. Same pre-tokenizer and decoder as the released
tokenizer.json (copied from --like), byte-level BPE trained on a fixed text, and the chat special tokens; ids 0 and 1
are <｜begin▁of▁sentence｜> / <｜end▁of▁sentence｜> as in the release.

  python3 tests/dsv41_mini_tokenizer.py --like <released tokenizer.json> --vocab 8192 --out <dir>
"""
import argparse
import json
import os

SPECIALS = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>",
            "<think>", "</think>"]
CORPUS = ("The quick brown fox jumps over the lazy dog. What is two plus two? Name a prime number. "
          "Hello, how are you today? I am a helpful assistant. Reasoning Effort: 75 (range 1-100, the higher the "
          "value, the more thorough the reasoning)\n\n0123456789 Tell me a short story about the sea.\n") * 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--like", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer, pre_tokenizers, trainers
    like = json.load(open(a.like))
    tmp = Tokenizer.from_str(json.dumps({"version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
                                         "normalizer": like["normalizer"], "pre_tokenizer": like["pre_tokenizer"],
                                         "post_processor": None, "decoder": like["decoder"],
                                         "model": {"type": "BPE", "vocab": {}, "merges": []}}))
    trainer = trainers.BpeTrainer(vocab_size=min(a.vocab, 2048), special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tmp.train_from_iterator([CORPUS], trainer)
    os.makedirs(a.out, exist_ok=True)
    tmp.save(os.path.join(a.out, "tokenizer.json"))
    assert tmp.token_to_id(SPECIALS[0]) == 0 and tmp.token_to_id(SPECIALS[1]) == 1
    assert tmp.get_vocab_size() <= a.vocab
    with open(os.path.join(a.out, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": SPECIALS[0], "eos_token": SPECIALS[1], "tokenizer_class": "PreTrainedTokenizerFast",
                   "add_bos_token": False, "add_eos_token": False}, f)
    print(f"{a.out}/tokenizer.json: {tmp.get_vocab_size()} tokens")


if __name__ == "__main__":
    main()
