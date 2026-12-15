#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Convert incoai/Qwen3.8-27B-DFlash2 (BF16) + target o11y-1-flash lm_head to XeBit4 for xe-serve --dflash2."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_dflash_vocab_map import build_ids, load_tokenizer
from quantize_o11y_flash_xebit import (
    GROUP_SIZE,
    HAD_BLOCK,
    HAD_SEED,
    atomic_write_json,
    checked_sqnr_db,
    pack_xebit4,
    readback_shard_tensor_sha256,
    rotate_had128,
    rtn_g16_solve_4bit,
    sign_sha256_for_k,
    signs_for_k,
    unrotate_had128,
    verify_xebit4_pack,
)

DFLASH2_LINEAR_SUFFIXES = (
    ".attention_conv.kernel_projection.weight",
    ".mlp_conv.kernel_projection.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def is_dflash2_quant_linear(name: str) -> bool:
    return name.startswith("layers.") and any(name.endswith(sfx) for sfx in DFLASH2_LINEAR_SUFFIXES)


@torch.no_grad()
def quantize_matrix_xebit4(
    w_bf16: torch.Tensor,
    device: torch.device,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    n_rows, k_cols = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    signs = signs_for_k(k_cols, HAD_SEED)
    w_dev = w_bf16.to(device=device, dtype=torch.float32)
    w_rot = rotate_had128(w_dev, signs)
    d_row, q_u8, u_u8 = rtn_g16_solve_4bit(w_rot)
    w_rec_rot = (
        (q_u8.float() - 8.0).reshape(n_rows, k_cols // GROUP_SIZE, GROUP_SIZE)
        * (u_u8.float() + 1.0).unsqueeze(-1)
    ).reshape(n_rows, k_cols) * d_row[:, None]
    q_pack, u_pack = pack_xebit4(q_u8, u_u8)
    d_cpu = d_row.detach().cpu().to(torch.float32).contiguous()
    verify_xebit4_pack(q_pack, u_pack, d_cpu, w_rec_rot.cpu())

    w_unrot = unrotate_had128(w_rec_rot, signs)
    sqnr = checked_sqnr_db(w_dev, w_unrot, name)
    if sqnr < 14.0:
        raise RuntimeError(f"XeBit4 SQNR gate failed on {name}: {sqnr:.2f} dB < 14.0 dB")
    return q_pack, u_pack, d_cpu, sqnr


def load_target_lm_head(target_dir: Path) -> torch.Tensor:
    """The target's output head; its input embedding only when config.json ties the two."""
    keys = ["lm_head.weight", "model.language_model.lm_head.weight"]
    cfg_path = target_dir / "config.json"
    if cfg_path.is_file():
        tcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tied = tcfg.get("tie_word_embeddings")
        if tied is None:
            tied = (tcfg.get("text_config") or {}).get("tie_word_embeddings")
        if tied is True:
            keys += ["model.language_model.embed_tokens.weight", "model.embed_tokens.weight"]
    idx_path = target_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        for key in keys:
            if key in wm:
                with safe_open(str(target_dir / wm[key]), framework="pt", device="cpu") as f:
                    return f.get_tensor(key)
        raise RuntimeError(f"Could not locate {keys[0]} in {idx_path}")
    st_path = target_dir / "model.safetensors"
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for key in keys:
            if key in f.keys():
                return f.get_tensor(key)
    raise RuntimeError(f"Could not locate {keys[0]} in {target_dir}")


def convert_dflash2(
    drafter_src: Path,
    target_dir: Path,
    dst_dir: Path,
    compact_vocab: int = 65536,
    device_str: str = "cpu",
) -> None:
    t0 = time.time()
    cfg = json.loads((drafter_src / "config.json").read_text(encoding="utf-8"))
    archs = cfg.get("architectures", [])
    if "DFlash2DraftModel" not in archs:
        raise RuntimeError(f"Expected DFlash2DraftModel in config.json, got {archs}")
    if compact_vocab % 32 != 0 or compact_vocab < 256:
        raise RuntimeError(f"--compact-vocab must be a multiple of 32 >= 256, got {compact_vocab}")

    for src in (drafter_src, target_dir):
        if src.expanduser().resolve() == dst_dir.expanduser().resolve():
            raise RuntimeError(f"--dst must differ from the source directory {src}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)

    src_st = drafter_src / "model.safetensors"
    if not src_st.is_file():
        raise RuntimeError(f"Missing {src_st}")

    out_tensors: dict[str, torch.Tensor] = {}
    quantized_modules: dict[str, dict] = {}
    needed_ks: set[int] = set()
    sqnrs: list[float] = []

    print(f"[dflash2-quant] Quantizing 5-layer DFlash-2 drafter from {drafter_src} -> {dst_dir}", flush=True)
    with safe_open(str(src_st), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        for name in keys:
            t = f.get_tensor(name)
            if is_dflash2_quant_linear(name):
                prefix = name[: -len(".weight")]
                n_out, k_in = int(t.shape[0]), int(t.shape[1])
                needed_ks.add(k_in)
                q_pack, u_pack, d_row, sqnr = quantize_matrix_xebit4(t, device, name)
                sqnrs.append(sqnr)
                out_tensors[f"{prefix}.q_pack"] = q_pack
                out_tensors[f"{prefix}.u_pack"] = u_pack
                out_tensors[f"{prefix}.d_row"] = d_row
                quantized_modules[prefix] = {
                    "bits": 4,
                    "group_size": GROUP_SIZE,
                    "had_block": HAD_BLOCK,
                    "bias_corr": False,
                    "shape": [n_out, k_in],
                }
            else:
                if t.is_floating_point() and not torch.isfinite(t).all():
                    raise AssertionError(f"Non-finite values in copied tensor {name}")
                if t.dtype != torch.bfloat16:
                    t = t.to(torch.bfloat16)
                out_tensors[name] = t.contiguous().cpu()

    if not sqnrs:
        raise RuntimeError(f"No linear modules to quantize in {drafter_src}")
    tmp_model = dst_dir / "model.safetensors.partial"
    final_model = dst_dir / "model.safetensors"
    save_file(out_tensors, str(tmp_model), metadata={"format": "pt", "xe_tier": "XeBit4", "xe_drafter": "DFlash2"})
    os.replace(tmp_model, final_model)
    tensor_sha256 = readback_shard_tensor_sha256(final_model)
    manifest_files = {final_model.name: sorted(tensor_sha256)}

    cfg["quantization_config"] = {
        "quant_method": "xebit",
        "format_version": "xebit4/1",
        "layout": "xe2_dpas_native_v1",
        "xebit_tier": "XeBit4",
        "bits": 4,
        "group_size": GROUP_SIZE,
        "rotation": "Had128NoPerm",
        "had_block": HAD_BLOCK,
        "had_seed": HAD_SEED,
        "sign_sha256_by_k": {str(k): sign_sha256_for_k(k, HAD_SEED) for k in sorted(needed_ks)},
        "quantized_modules": dict(sorted(quantized_modules.items())),
    }
    atomic_write_json(dst_dir / "config.json", cfg)
    for aux in ("LICENSE", "README.md"):
        if (drafter_src / aux).is_file():
            shutil.copy2(drafter_src / aux, dst_dir / aux)

    print(
        f"[dflash2-quant] Wrote {final_model.name} ({final_model.stat().st_size / (1024**3):.2f} GiB, "
        f"{len(sqnrs)} XeBit4 modules, mean SQNR = {sum(sqnrs) / len(sqnrs):.2f} dB)",
        flush=True,
    )

    tok_path = target_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise RuntimeError(f"Missing tokenizer.json in {target_dir}")
    _id_to_tok, vocab, merges, specials = load_tokenizer(tok_path)
    ranked_ids = build_ids(vocab, merges, specials, compact_vocab, None)

    print(f"[dflash2-head] Slicing top-{compact_vocab} rows from {target_dir} lm_head.weight...", flush=True)
    lm_w = load_target_lm_head(target_dir)
    if lm_w.ndim != 2 or int(lm_w.shape[1]) != int(cfg["hidden_size"]):
        raise RuntimeError(f"Target lm_head shape mismatch: {tuple(lm_w.shape)}")

    idx_t = torch.tensor(ranked_ids, dtype=torch.int64)
    sub_w = lm_w.index_select(0, idx_t).contiguous()
    hq, hu, hd, head_sqnr = quantize_matrix_xebit4(sub_w, device, "lm_head.compact")

    head_tag = f"{compact_vocab // 1024}k" if compact_vocab % 1024 == 0 else str(compact_vocab)
    head_file = dst_dir / f"o11y_c_lmhead_{head_tag}.safetensors"
    tmp_head = dst_dir / (head_file.name + ".partial")
    save_file(
        {
            "lm_head.id_map": idx_t.contiguous().cpu(),
            "lm_head.q_pack": hq,
            "lm_head.u_pack": hu,
            "lm_head.d_row": hd,
        },
        str(tmp_head),
        metadata={"format": "pt", "xe_tier": "XeBit4", "compact_vocab": str(compact_vocab)},
    )
    os.replace(tmp_head, head_file)
    head_sha = readback_shard_tensor_sha256(head_file)
    tensor_sha256.update(head_sha)
    manifest_files[head_file.name] = sorted(head_sha)
    atomic_write_json(
        dst_dir / "tensor_sha256_manifest.json",
        {
            "format": "xe_tensor_sha256_v1",
            "tier": "XeBit4",
            "num_tensors": len(tensor_sha256),
            "files": manifest_files,
            "tensors": dict(sorted(tensor_sha256.items())),
        },
    )
    print(
        f"[dflash2-head] Wrote {head_file} ({head_file.stat().st_size / (1024**2):.1f} MiB, "
        f"SQNR = {head_sqnr:.2f} dB) in {time.time() - t0:.1f}s total",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert Qwen3.8-27B-DFlash2 + target lm_head to XeBit4 for xe-serve")
    ap.add_argument("--drafter-src", type=Path, required=True, help="Path to BF16 DFlash2DraftModel directory")
    ap.add_argument("--target-model", type=Path, required=True, help="Path to target o11y-1-flash(-XeBit8.6) directory")
    ap.add_argument("--dst", type=Path, required=True, help="Output XeBit4 DFlash-2 directory")
    ap.add_argument("--compact-vocab", type=int, default=65536, help="Compact draft head rows (multiple of 32)")
    ap.add_argument("--device", type=str, default="cpu", help="Torch device (default: cpu)")
    args = ap.parse_args(argv)
    convert_dflash2(args.drafter_src, args.target_model, args.dst, args.compact_vocab, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
