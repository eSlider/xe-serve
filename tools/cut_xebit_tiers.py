#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Cut the 4 verified xe-serve v0.5.0 Qwen4-35B-A3B XeBit tiers from BF16 + base XeBit4.

One-variable tier progression (all dense GDN/QSA + shared expert in `int8_had128`,
Hyper-Connections + `lm_head` stored BF16 and repacked to lossless W8A16 VNNI at runtime):

  - `4.2` (`fast`)     : XeBit4 MoE + XeBit4 dense GDN/QSA/shared gate_up copied from the base, only
                         `mlp.shared_expert.down_proj` in `int8_had128`
  - `4.3` (`compact`)  : XeBit3 MoE `gate_up_proj` + XeBit4 MoE `down_proj` + `int8_had128` dense/shared
  - `4.9` (`standard`) : XeBit4 MoE `gate_up_proj` + XeBit4 MoE `down_proj` + `int8_had128` dense/shared
  - `6.1` (`ultra`)    : XeBit4 MoE `gate_up_proj` + `int8_g128` MoE `down_proj` (all 40L) + `int8_had128` dense/shared
  - `8.6` (`max`)      : `int8_g128` MoE `gate_up_proj` + `int8_g128` MoE `down_proj` (all 40L) + `int8_had128` dense/shared

Automatically bundles `qwen4_vision.safetensors` (either from `--vision-safetensors` or
extracted directly from `--bf16-dir` `model.visual.*` BF16 weights), updates `config.json`
with the fail-closed `quantization_config` contract (`src/qwen4_i8_tiers.hpp`), and writes
`tensor_sha256_manifest.json` (both per-tensor hashes for `xe-serve inspect --verify-sha256`
and per-file shard/vision hashes).
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HAD_SEED = 101
SHARD_LIMIT_BYTES = 4_400_000_000

TIER_ALIASES = {
    "4.2": "fast",
    "fast": "fast",
    "4.3": "compact",
    "compact": "compact",
    "4.9": "standard",
    "standard": "standard",
    "6.1": "ultra",
    "ultra": "ultra",
    "8.6": "max",
    "max": "max",
}

TIER_TAG_MAP = {
    "fast": "XeBit4.2",
    "compact": "XeBit4.3",
    "standard": "XeBit4.9",
    "ultra": "XeBit6.1",
    "max": "XeBit8.6",
}

DENSE_SUFFIXES = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
)

HC_SUFFIXES = (
    "attn_hyper_connection.input_mix_weight_down",
    "attn_hyper_connection.input_mix_weight_up",
    "mlp_hyper_connection.input_mix_weight_down",
    "mlp_hyper_connection.input_mix_weight_up",
)


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu:0")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    return torch.device(spec)


def make_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / (n ** 0.5)).to(dtype)


def signs_for_k(k: int, seed: int = HAD_SEED) -> torch.Tensor:
    """Exact C++ std::mt19937(had_seed * 100003 + K), bit 0 -> {-1, +1}."""
    s = (seed * 100003 + k) & 0xFFFFFFFF
    mt = [0] * 624
    mt[0] = s
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
    idx = 624
    out = np.empty(k, dtype=np.int8)
    for pos in range(k):
        if idx >= 624:
            for kk in range(624):
                y = (mt[kk] & 0x80000000) | (mt[(kk + 1) % 624] & 0x7FFFFFFF)
                mt[kk] = mt[(kk + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if (y & 1) else 0)
            idx = 0
        y = mt[idx]
        idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        out[pos] = 1 if (y & 1) else -1
    return torch.from_numpy(out)


def quant_i8_g128(w: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-128 INT8 (int8_g128): q I8 [..., K], scale F32 [..., K//128]."""
    wf = w.to(dev, dtype=torch.float32)
    shape = wf.shape
    k = shape[-1]
    assert k % 128 == 0, f"K={k} must be a multiple of 128"
    vg = wf.reshape(*shape[:-1], k // 128, 128)
    sc = (vg.abs().amax(dim=-1) / 127.0).clamp_min(1e-12 / 127.0)
    q = torch.clamp(torch.round(vg / sc.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).reshape(shape)
    return q.cpu().contiguous(), sc.cpu().contiguous()


def quant_i8_had128(
    w: torch.Tensor, signs_map: dict[int, torch.Tensor], h128: torch.Tensor, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Hadamard-128 rotated symmetric per-row INT8 (int8_had128): q I8 [N, K], scale F32 [N]."""
    wf = w.to(dev, dtype=torch.float32)
    n, k = wf.shape
    assert k % 128 == 0, f"K={k} must be a multiple of 128"
    s = signs_map[k]
    wr = (wf * s[None, :]).reshape(n, k // 128, 128) @ h128
    wr = wr.reshape(n, k)
    sc = (wr.abs().amax(dim=-1) / 127.0).clamp_min(1e-12 / 127.0)
    q = torch.clamp(torch.round(wr / sc[:, None]), -127.0, 127.0).to(torch.int8)
    return q.cpu().contiguous(), sc.cpu().contiguous()


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def extract_vision_safetensors(bf16_dir: Path, bf_idx: dict[str, str], dst: Path) -> int:
    """Extract all `model.visual.*` BF16 ViT + merger tensors into standalone qwen4_vision.safetensors."""
    vis_keys = sorted(k for k in bf_idx if k.startswith("model.visual."))
    if not vis_keys:
        return 0
    by_shard: dict[str, list[str]] = {}
    for k in vis_keys:
        by_shard.setdefault(bf_idx[k], []).append(k)
    vis_tensors: dict[str, torch.Tensor] = {}
    for sh, keys in by_shard.items():
        with safe_open(str(bf16_dir / sh), framework="pt", device="cpu") as fh:
            for k in keys:
                vis_tensors[k] = fh.get_tensor(k).contiguous()
    save_file(vis_tensors, str(dst))
    return len(vis_tensors)


def make_reader(root: Path, idx: dict[str, str]):
    cache: dict[str, object] = {}

    def get(k: str) -> torch.Tensor:
        sh = idx[k]
        if sh not in cache:
            if len(cache) >= 3:
                old = next(iter(cache))
                cache.pop(old).__exit__(None, None, None)
            fh = safe_open(str(root / sh), framework="pt", device="cpu")
            fh.__enter__()
            cache[sh] = fh
        return cache[sh].get_tensor(k)

    def close() -> None:
        for fh in cache.values():
            fh.__exit__(None, None, None)
        cache.clear()

    return get, close


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Cut one of the 4 verified xe-serve v0.5.0 Qwen4-35B-A3B XeBit tiers (4.3 / 4.9 / 6.1 / 8.6)."
    )
    ap.add_argument(
        "--tier",
        required=True,
        choices=sorted(TIER_ALIASES.keys()),
        help="Target XeBit tier: 4.2|fast, 4.3|compact, 4.9|standard, 6.1|ultra, or 8.6|max.",
    )
    ap.add_argument(
        "--bf16-dir",
        type=Path,
        required=True,
        help="Path to upstream Hugging Face Qwen/Qwen4-35B-A3B BF16 directory.",
    )
    ap.add_argument(
        "--base-xebit4-dir",
        "--x4-dir",
        dest="base_xebit4_dir",
        type=Path,
        required=True,
        help="Path to base XeBit4 checkpoint directory (from quantize_qwen4_xebit.py --assemble-out).",
    )
    ap.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help="Staged layers directory from quantize_qwen4_xebit.py (supplies XeBit3 MoE gate_up_proj for --tier 4.3).",
    )
    ap.add_argument(
        "--base-xebit3-dir",
        "--x36-dir",
        dest="base_xebit3_dir",
        type=Path,
        default=None,
        help="Alternative pre-assembled XeBit3 checkpoint directory supplying MoE gate_up_proj for --tier 4.3.",
    )
    ap.add_argument(
        "--vision-safetensors",
        type=Path,
        default=None,
        help="Optional pre-extracted qwen4_vision.safetensors to bundle. If omitted, extracted automatically from --bf16-dir.",
    )
    ap.add_argument(
        "--no-vision",
        action="store_true",
        help="Skip bundling or extracting qwen4_vision.safetensors.",
    )
    ap.add_argument(
        "--ngram-table",
        type=Path,
        default=None,
        help="Optional exported ngram_int8_row128.bin or ngram_lm4_row128.bin to symlink into --out-dir.",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for the cut XeBit tier checkpoint.")
    ap.add_argument("--device", default="cpu", help="Device for INT8 rotation/quantization: cpu (default), auto, xpu:0, or cuda:0.")
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 8), help="CPU threads (default: min(16, cpu_count)).")
    args = ap.parse_args()

    tier_key = TIER_ALIASES[args.tier]
    tier_tag = TIER_TAG_MAP[tier_key]
    dev = resolve_device(args.device)
    torch.set_num_threads(args.threads)

    if tier_key == "compact" and args.stage_dir is None and args.base_xebit3_dir is None:
        raise SystemExit("--tier 4.3 (compact) requires --stage-dir <dir> (from quantize_qwen4_xebit.py) or --base-xebit3-dir <dir>.")

    t0 = time.monotonic()
    bf16_dir = args.bf16_dir
    x4_dir = args.base_xebit4_dir
    out_dir = args.out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer / config / license metadata from base_xebit4_dir.
    for fn in sorted(os.listdir(x4_dir)):
        if fn.endswith(".safetensors") or fn.endswith(".bin") or fn in (
            "model.safetensors.index.json",
            "tensor_sha256_manifest.json",
        ):
            continue
        src_p = x4_dir / fn
        if src_p.is_file():
            shutil.copy2(src_p, out_dir / fn)

    if args.ngram_table is not None:
        ng_src = args.ngram_table.resolve()
        if not ng_src.is_file():
            raise SystemExit(f"--ngram-table does not exist: {ng_src}")
        os.symlink(ng_src, out_dir / ng_src.name)

    # Fail-closed verification of Hadamard-128 sign vectors against base config.json.
    with open(x4_dir / "config.json", "r", encoding="utf-8") as f:
        base_cfg = json.load(f)
    expected_sha = base_cfg["quantization_config"]["hadamard_sign_sha256"]
    signs_map: dict[int, torch.Tensor] = {}
    for k in (256, 512, 2048, 4096, 8192):
        s_i8 = signs_for_k(k, HAD_SEED)
        got = hashlib.sha256(s_i8.numpy().tobytes()).hexdigest()
        assert got == expected_sha[str(k)], f"Hadamard sign SHA256 mismatch for K={k}: {got} != {expected_sha[str(k)]}"
        signs_map[k] = s_i8.to(dev, dtype=torch.float32)
    h128 = make_hadamard(128, dev, torch.float32)

    with open(bf16_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        bf_idx = json.load(f)["weight_map"]
    with open(x4_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        x4_idx = json.load(f)["weight_map"]

    get_bf, close_bf = make_reader(bf16_dir, bf_idx)
    get_x4, close_x4 = make_reader(x4_dir, x4_idx)

    x36_idx: dict[str, str] = {}
    get_x36 = close_x36 = None
    if tier_key == "compact" and args.base_xebit3_dir is not None:
        with open(args.base_xebit3_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
            x36_idx = json.load(f)["weight_map"]
        get_x36, close_x36 = make_reader(args.base_xebit3_dir, x36_idx)

    moe_gu_x3 = tier_key == "compact"
    moe_dn_i8 = tier_key in ("ultra", "max")
    moe_gu_i8 = tier_key == "max"

    weight_map: dict[str, str] = {}
    tensor_manifest: dict[str, dict] = {}
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 1
    shard_paths: list[str] = []
    tot_bytes = 0

    def flush_shard() -> None:
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        tmp_name = f"model-TMP-{shard_idx:05d}.safetensors"
        save_file(shard_tensors, str(out_dir / tmp_name))
        for k in shard_tensors:
            weight_map[k] = tmp_name
        shard_paths.append(tmp_name)
        print(
            f"  [{tier_tag}] wrote shard {shard_idx} ({len(shard_tensors)} tensors, {shard_bytes / (1024 ** 3):.2f} GiB)",
            flush=True,
        )
        shard_tensors = {}
        shard_bytes = 0
        shard_idx += 1

    def emit(k: str, t: torch.Tensor) -> None:
        nonlocal shard_bytes, tot_bytes
        tc = t.detach().cpu().contiguous()
        nb = tc.numel() * tc.element_size()
        if shard_bytes > 0 and shard_bytes + nb > SHARD_LIMIT_BYTES:
            flush_shard()
        shard_tensors[k] = tc
        shard_bytes += nb
        tot_bytes += nb
        tensor_manifest[k] = {"dtype": str(tc.dtype), "shape": list(tc.shape), "sha256": sha256_tensor(tc)}

    replaced_prefixes = {
        "model.language_model.hyper_connection_mixer.input_mix_weight_down",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up",
    }
    dense_i8_suffixes = ("mlp.shared_expert.down_proj",) if tier_key == "fast" else DENSE_SUFFIXES
    for li in range(40):
        lp = f"model.language_model.layers.{li}"
        for suf in dense_i8_suffixes:
            replaced_prefixes.add(f"{lp}.{suf}")
        for suf in HC_SUFFIXES:
            replaced_prefixes.add(f"{lp}.{suf}")
        if moe_dn_i8:
            replaced_prefixes.add(f"{lp}.mlp.experts.down_proj")
        if moe_gu_i8 or moe_gu_x3:
            replaced_prefixes.add(f"{lp}.mlp.experts.gate_up_proj")

    def is_replaced(k: str) -> bool:
        for p in replaced_prefixes:
            if k == p or k.startswith(p + "."):
                return True
        return False

    print(f"=== Cutting {tier_tag} ({tier_key}) -> {out_dir} on {dev} ===", flush=True)

    # 1. Copy all non-replaced tensors from base XeBit4 verbatim (embed_tokens, lm_head, lm_head_draft, norms, MTP, kept XeBit4 MoE).
    for k in sorted(x4_idx.keys()):
        if not is_replaced(k):
            emit(k, get_x4(k))

    # 1b. For compact (XeBit4.3): emit XeBit3 MoE gate_up_proj from --stage-dir or --base-xebit3-dir.
    if moe_gu_x3:
        if args.stage_dir is not None:
            layer_dir = args.stage_dir / "layers"
            for li in range(40):
                lp = f"model.language_model.layers.{li}"
                mod = f"{lp}.mlp.experts.gate_up_proj"
                with safe_open(str(layer_dir / f"layer_{li:02d}.safetensors"), framework="pt", device="cpu") as fh:
                    for role in ("q_pack", "u_pack", "d_row"):
                        emit(f"{mod}.{role}", fh.get_tensor(f"{mod}.x3.{role}"))
        else:
            assert get_x36 is not None
            for k in sorted(x36_idx.keys()):
                if ".mlp.experts.gate_up_proj." in k and ".language_model.layers." in k:
                    emit(k, get_x36(k))

    # 2. Emit BF16 final HC mixer + per-layer BF16 HC + int8_had128 Dense/Shared + int8_g128 MoE.
    for mk in (
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    ):
        emit(mk, get_bf(mk))

    qmods: dict[str, dict] = {}
    for li in range(40):
        lp = f"model.language_model.layers.{li}"
        for suf in HC_SUFFIXES:
            k = f"{lp}.{suf}.weight"
            emit(k, get_bf(k))
        for suf in dense_i8_suffixes:
            bk = f"{lp}.{suf}.weight"
            if bk not in bf_idx:
                continue
            q, s = quant_i8_had128(get_bf(bk), signs_map, h128, dev)
            emit(f"{lp}.{suf}.i8_weight", q)
            emit(f"{lp}.{suf}.i8_scale", s)
        if moe_dn_i8:
            mod = f"{lp}.mlp.experts.down_proj"
            q, s = quant_i8_g128(get_bf(mod), dev)
            emit(f"{mod}.i8_weight", q)
            emit(f"{mod}.i8_scale", s)
            qmods[mod] = {"bits": 8, "group_size": 128, "had_block": 0}
        if moe_gu_i8:
            mod = f"{lp}.mlp.experts.gate_up_proj"
            q, s = quant_i8_g128(get_bf(mod), dev)
            emit(f"{mod}.i8_weight", q)
            emit(f"{mod}.i8_scale", s)
            qmods[mod] = {"bits": 8, "group_size": 128, "had_block": 0}
        if (li + 1) % 10 == 0:
            print(f"  [{tier_tag}] processed layers 0..{li} ({time.monotonic() - t0:.1f}s)", flush=True)

    flush_shard()
    close_bf()
    close_x4()
    if close_x36 is not None:
        close_x36()

    n_sh = len(shard_paths)
    final_map: dict[str, str] = {}
    for idx_s, old_name in enumerate(shard_paths, 1):
        new_name = f"model-{idx_s:05d}-of-{n_sh:05d}.safetensors"
        (out_dir / old_name).rename(out_dir / new_name)
        for k, v in weight_map.items():
            if v == old_name:
                final_map[k] = new_name

    with open(out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": tot_bytes, "tier": tier_tag}, "weight_map": final_map}, f, indent=2)

    # Bundle or extract qwen4_vision.safetensors (333 BF16 ViT + merger tensors, ~851.8 MiB).
    if not args.no_vision:
        vis_dst = out_dir / "qwen4_vision.safetensors"
        if args.vision_safetensors is not None:
            if not args.vision_safetensors.is_file():
                raise SystemExit(f"--vision-safetensors not found: {args.vision_safetensors}")
            try:
                os.link(args.vision_safetensors, vis_dst)
            except OSError:
                shutil.copy2(args.vision_safetensors, vis_dst)
            print(f"  [{tier_tag}] bundled {vis_dst.name} ({vis_dst.stat().st_size / (1024 ** 2):.1f} MiB)", flush=True)
        else:
            n_vis = extract_vision_safetensors(bf16_dir, bf_idx, vis_dst)
            if n_vis > 0:
                print(
                    f"  [{tier_tag}] extracted {n_vis} model.visual.* tensors -> {vis_dst.name} "
                    f"({vis_dst.stat().st_size / (1024 ** 2):.1f} MiB)",
                    flush=True,
                )

    # Update config.json with the exact fail-closed quantization_config contract.
    with open(out_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    qc = cfg.setdefault("quantization_config", {})
    qc["int8"] = {"group_size": 0, "had_block": 128}
    if qmods:
        qc["quantized_modules"] = qmods
    else:
        qc.pop("quantized_modules", None)
    # dense_bits declares the width of q_pack (XeBit) dense modules; tools/xe_census.py fails closed when it
    # disagrees with the q/u shape. `fast` keeps the base XeBit4 dense modules, so they are 4-bit; its one
    # INT8 module (shared_expert.down_proj) carries .i8_weight under the checkpoint-wide `int8` default.
    dense_q = 4 if tier_key == "fast" else 8
    qc["dense_bits"] = {"gdn": dense_q, "qsa": dense_q, "shared": dense_q, "hc": 16}
    qc["moe_bits"] = {
        "gate_up": 8 if moe_gu_i8 else (3 if moe_gu_x3 else 4),
        "down": 8 if moe_dn_i8 else 4,
    }
    qc["tier"] = tier_tag
    qc["xebit_tier"] = tier_tag
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # Write combined SHA-256 manifest: per-tensor (for `xe-serve inspect --verify-sha256`) + per-file (shards + vision).
    file_manifest: dict[str, dict] = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and not p.is_symlink() and p.name.endswith(".safetensors"):
            file_manifest[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    with open(out_dir / "tensor_sha256_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "tier": tier_tag,
                "num_tensors": len(tensor_manifest),
                "tensors": tensor_manifest,
                "files": file_manifest,
            },
            f,
            indent=2,
        )

    print(
        f"DONE {tier_tag} ({tier_key}) -> {out_dir} | decoder={tot_bytes / (1024 ** 3):.3f} GiB "
        f"across {n_sh} shards ({len(tensor_manifest)} tensors) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
