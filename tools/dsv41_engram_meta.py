#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Write engram_meta.safetensors: the Engram hash constants the xe-serve deepseek_v41 loader reads
(docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md section 5).

The constants come from the official inference/engram.py, imported from --inference-dir, so they cannot drift from
the reference: build_compressed_token_map (needs the tokenizer), EngramLayout (primes), compute_hash_multipliers and
the NgramHashState offsets / pad id.

  python3 tools/dsv41_engram_meta.py --inference-dir <snapshot>/inference --config <snapshot>/config.json \
      --tokenizer <dir with tokenizer.json> --out <model_dir>/engram_meta.safetensors

--token-map-from FILE takes engram.token_map from an existing safetensors instead of a tokenizer (test fixtures whose
token map is synthetic); every other constant is still computed by engram.py.

Token ids >= len(tokenizer) (the embedding table is padded past the tokenizer) get the compressed pad id; the count
is printed. engram.py would index out of range on them, so the reference never hashes them.
"""
import argparse
import importlib
import json
import os
import sys
import types

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inference-dir", required=True)
    ap.add_argument("--config", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokenizer", help="tokenizer directory (transformers AutoTokenizer, fast)")
    src.add_argument("--token-map-from", help="safetensors file holding engram.token_map")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    tc = cfg.get("text_config", cfg)
    vocab = tc["vocab_size"]
    sys.path.insert(0, os.path.abspath(a.inference_dir))
    engram = importlib.import_module("engram")

    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, use_fast=True)
        token_map, cvs = engram.build_compressed_token_map(tok)
    else:
        with safe_open(a.token_map_from, "pt") as f:
            token_map = [int(v) for v in f.get_tensor("engram.token_map").tolist()]
        cvs = max(token_map) + 1
    if cvs != tc["engram_compressed_vocab_size"]:
        sys.exit(f"compressed vocab {cvs} != engram_compressed_vocab_size {tc['engram_compressed_vocab_size']}: "
                 "wrong tokenizer (every multiplier depends on it)")
    if len(token_map) > vocab:
        sys.exit(f"tokenizer has {len(token_map)} ids but vocab_size is {vocab}")

    args = types.SimpleNamespace(
        engram_layer_ids=tuple(tc["engram_layer_ids"]), engram_max_ngram_size=tc["engram_max_ngram_size"],
        engram_n_heads=tc["engram_n_heads"], engram_vocab_size=tc["engram_vocab_size"],
        engram_num_embeddings=tuple(tc["engram_num_embeddings"]), engram_head_dim=tc["engram_head_dim"],
        engram_pad_id=tc.get("engram_pad_token_id", 2), engram_compressed_vocab_size=cvs,
        max_batch_size=1, max_seq_len=8)
    layout = engram.EngramLayout.from_args(args)
    engram.build_compressed_token_map = lambda tokenizer: (token_map, cvs)
    st = engram.NgramHashState(args, layout, tokenizer=None)

    pad = int(st.pad_id)
    tail = vocab - len(token_map)
    full = token_map + [pad] * tail
    primes = st.primes.to(torch.int64)
    offsets = st.offsets.to(torch.int64)
    nL, ng, nh = len(layout.layer_ids), layout.max_ngram_size, layout.n_heads
    assert tuple(primes.shape) == (nL, ng - 1, nh) and tuple(offsets.shape) == (nL, (ng - 1) * nh)
    end = offsets + primes.reshape(nL, -1)
    for li, rows in enumerate(layout.num_embeddings):
        if int(end[li].max()) > rows:
            sys.exit(f"engram layer {layout.layer_ids[li]}: bucket ranges end at {int(end[li].max())} > {rows} rows")
    out = {
        "engram.token_map": torch.tensor(full, dtype=torch.int32),
        "engram.hash_multipliers": st.multipliers.to(torch.int64).contiguous(),
        "engram.hash_primes": primes.contiguous(),
        "engram.hash_offsets": offsets.contiguous(),
        "engram.pad_id": torch.tensor([pad], dtype=torch.int32),
    }
    save_file(out, a.out)
    print(f"{a.out}: vocab {vocab} (tokenizer ids {len(token_map)}, {tail} tail ids -> pad), compressed {cvs}, "
          f"pad {pad}, layers {list(layout.layer_ids)}, rows used {[int(e.max()) for e in end]} of "
          f"{list(layout.num_embeddings)}")


if __name__ == "__main__":
    main()
