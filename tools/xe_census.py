#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""
xe_census.py — Unified, fail-closed tensor header census for XeBit safetensors
checkpoints and GGUF files.

Computes one apples-to-apples metric across all formats:
    effective_bpw = 8 * decoder_weight_bytes / decoder_params

Excludes auxiliary/sidecar tensors (MTP draft head, shadow lm_head, host/NVMe
PLE engram tables) from effective_bpw and reports them on separate lines.
Also computes max-fitting context windows across Intel Arc Pro GPU topologies
(1x B50 through 4x B70) with NO artificial 128K cap.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

# Standard Intel Arc Pro topologies: (name, cards, usable_gib_per_gpu)
# Usable VRAM = nominal - 0.5 GiB driver/system reserve; fit keeps >= 1.25 GiB runtime headroom.
TOPOLOGIES = [
    ("1x B50 (16 GB)",  1, 15.5),
    ("1x B60 (24 GB)",  1, 23.5),
    ("1x B70 (32 GB)",  1, 31.5),
    ("2x B50 (32 GB)",  2, 15.5),
    ("2x B60 (48 GB)",  2, 23.5),
    ("2x B70 (64 GB)",  2, 31.5),
    ("4x B70 (128 GB)", 4, 31.5),
]

# Rung ladder by unified decoder effective bpw
def rung_for_bpw(bpw: float) -> str:
    if bpw < 3.5:
        return "Mini"
    if bpw < 4.5:
        return "Compact"
    if bpw < 5.2:
        return "Standard"
    if bpw < 5.9:
        return "Unclassified"
    if bpw < 7.0:
        return "Ultra"
    if bpw < 12.0:
        return "Max"
    return "Native"

# GGUF type table: (name, block_elements, block_bytes)
GGML_TYPES = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",   32,  18),
    3:  ("Q4_1",   32,  20),
    6:  ("Q5_0",   32,  22),
    7:  ("Q5_1",   32,  24),
    8:  ("Q8_0",   32,  34),
    9:  ("Q8_1",   32,  36),
    10: ("Q2_K",  256,  84),
    11: ("Q3_K",  256, 110),
    12: ("Q4_K",  256, 144),
    13: ("Q5_K",  256, 176),
    14: ("Q6_K",  256, 210),
    15: ("Q8_K",  256, 292),
    16: ("IQ2_XXS",256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS",256, 98),
    19: ("IQ1_S",  256, 50),
    20: ("IQ4_NL",  32, 18),
    21: ("IQ3_S",  256,110),
    22: ("IQ2_S",  256, 82),
    23: ("IQ4_XS", 256,136),
    24: ("I8",       1,  1),
    25: ("I16",      1,  2),
    26: ("I32",      1,  4),
    27: ("I64",      1,  8),
    28: ("F64",      1,  8),
    29: ("IQ1_M",  256, 56),
    30: ("BF16",     1,  2),
    34: ("TQ1_0",  256, 54),
    35: ("TQ2_0",  256, 66),
    39: ("MXFP4",   32, 17),
}

_XEBIT_RATIO_TO_BITS = {8: 4, 6: 3, 4: 2}
_SIGN_HASH_CACHE = {}


def mt19937_sign_bytes(k: int, had_seed: int = 101) -> bytes:
    """Exact C++ std::mt19937(had_seed * 100003 + K), bit 0 -> {-1, +1} as int8 bytes."""
    if k <= 0 or k > (1 << 28):
        raise RuntimeError(f"Fail-closed: invalid Hadamard sign length K={k}")
    seed = (had_seed * 100003 + k) & 0xFFFFFFFF
    mt = [0] * 624
    mt[0] = seed
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
    idx = 624
    out = bytearray(k)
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
        out[pos] = 1 if (y & 1) else 0xFF
    return bytes(out)


def hadamard_sign_sha256(k: int, had_seed: int = 101) -> str:
    key = (k, had_seed)
    if key not in _SIGN_HASH_CACHE:
        _SIGN_HASH_CACHE[key] = hashlib.sha256(mt19937_sign_bytes(k, had_seed)).hexdigest()
    return _SIGN_HASH_CACHE[key]


def _int_config_value(obj: dict, key: str, where: str):
    if key not in obj:
        return None
    v = obj[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise RuntimeError(f"Fail-closed: {where}.{key} must be an integer")
    return v


def _module_name_variants(base: str) -> list[str]:
    out = [base]
    for prefix in ("model.language_model.", "model."):
        if base.startswith(prefix):
            stripped = base[len(prefix):]
            if stripped not in out:
                out.append(stripped)
    return out


def declared_xebit_bits(base: str, qc: dict) -> int | None:
    """Return the declared sub-byte/integer width for a q_pack group, or None if undeclared.

    Precedence is most-specific quantized_modules metadata, then module-family declarations
    (moe_bits / dense_bits / MTP sidecars), then a checkpoint-wide bits/layout declaration.
    """
    if not isinstance(qc, dict) or not qc:
        return None

    qmods = qc.get("quantized_modules")
    if qmods is not None:
        if not isinstance(qmods, dict):
            raise RuntimeError("Fail-closed: quantization_config.quantized_modules must be an object")
        variants = _module_name_variants(base)
        hit = None
        for key, meta in qmods.items():
            if key in variants:
                hit = (key, meta)
                break
        if hit is not None:
            key, meta = hit
            if not isinstance(meta, dict):
                raise RuntimeError(f"Fail-closed: quantized_modules[{key!r}] must be an object")
            bits = _int_config_value(meta, "bits", f"quantized_modules[{key!r}]")
            if bits is not None:
                return bits

    lower = base.lower()
    mtp = lower.startswith("mtp.") or ".mtp." in lower or "nextn" in lower
    if "lm_head_draft" in lower or "shadow" in lower:
        bits = _int_config_value(qc, "shadow_draft_lm_head_bits", "quantization_config")
        if bits is not None:
            return bits

    if ".experts." in lower or "_exps" in lower:
        if mtp:
            bits = _int_config_value(qc, "mtp_moe_bits", "quantization_config")
            if bits is not None:
                return bits
        moe_bits = qc.get("moe_bits")
        if moe_bits is not None:
            if not isinstance(moe_bits, dict):
                raise RuntimeError("Fail-closed: quantization_config.moe_bits must be an object")
            if "gate_up_proj" in lower:
                bits = _int_config_value(moe_bits, "gate_up", "quantization_config.moe_bits")
            elif "down_proj" in lower:
                bits = _int_config_value(moe_bits, "down", "quantization_config.moe_bits")
            else:
                bits = None
            if bits is not None:
                return bits

    dense_bits = qc.get("dense_bits")
    if dense_bits is not None and not mtp:
        if not isinstance(dense_bits, dict):
            raise RuntimeError("Fail-closed: quantization_config.dense_bits must be an object")
        family = None
        if "shared_expert" in lower or "_shexp" in lower:
            family = "shared"
        elif "hyper_connection" in lower or "hc_" in lower or ".hc." in lower:
            family = "hc"
        elif "linear_attn" in lower or "ssm_" in lower or "in_proj" in lower:
            family = "gdn"
        elif "self_attn" in lower or "attn" in lower:
            family = "qsa"
        if family is not None:
            bits = _int_config_value(dense_bits, family, "quantization_config.dense_bits")
            if bits is not None:
                return bits

    bits = _int_config_value(qc, "bits", "quantization_config")
    if bits is not None:
        return bits

    layout = qc.get("layout")
    quant_method = qc.get("quant_method")
    if layout == "xebit3_g16_v1" or quant_method == "xebit3":
        return 3
    if layout == "xe2_dpas_native_v1" or quant_method in ("hf_int4_g16", "xebit4"):
        return 4
    return None


def shape_ratio_xebit_bits(q_k: int, u_k: int, base: str) -> int:
    if u_k == 0 or q_k % u_k != 0:
        raise RuntimeError(f"Fail-closed: non-integral XeBit q/u row ratio for {base}: q_k={q_k} u_k={u_k}")
    ratio = q_k // u_k
    bits = _XEBIT_RATIO_TO_BITS.get(ratio)
    if bits is None:
        raise RuntimeError(f"Fail-closed: unknown XeBit q/u ratio {ratio} for {base}")
    return bits


def validate_declared_xebit_bits(base: str, q_k: int, u_k: int, qc: dict) -> tuple[int, bool]:
    """Return (bits, used_shape_fallback), failing closed on declared/shape disagreement."""
    shape_bits = shape_ratio_xebit_bits(q_k, u_k, base)
    declared = declared_xebit_bits(base, qc)
    if declared is None:
        lower = base.lower()
        mtp_sidecar = lower.startswith("mtp.") or ".mtp." in lower or "nextn" in lower
        return shape_bits, not (mtp_sidecar and shape_bits == 4)
    if declared not in (2, 3, 4):
        raise RuntimeError(
            f"Fail-closed: {base} carries q_pack/u_pack but quantization_config declares bits={declared} "
            "(expected a 2/3/4-bit XeBit module)"
        )
    if declared != shape_bits:
        raise RuntimeError(
            f"Fail-closed: declared XeBit bits={declared} disagree with q/u shape bits={shape_bits} for {base} "
            f"(q_k={q_k}, u_k={u_k})"
        )
    return declared, False


def load_quantization_config(path: Path, raw_cfg: dict) -> tuple[dict, str]:
    qcfg_p = path / "quantization_config.json"
    if qcfg_p.exists():
        qc = json.loads(qcfg_p.read_text())
        if not isinstance(qc, dict):
            raise RuntimeError("Fail-closed: quantization_config.json must contain a JSON object")
        return qc, "quantization_config.json"
    qc = raw_cfg.get("quantization_config") if isinstance(raw_cfg, dict) else None
    if qc is None and isinstance(raw_cfg, dict) and isinstance(raw_cfg.get("text_config"), dict):
        qc = raw_cfg["text_config"].get("quantization_config")
    if qc is not None:
        if not isinstance(qc, dict):
            raise RuntimeError("Fail-closed: config.json quantization_config must be a JSON object")
        return qc, "config.json"
    return {}, "none"


def validate_sign_hash_maps(qc: dict, observed_ks: set[int]) -> tuple[list[str], dict]:
    warnings = []
    stats = {"entries_validated": 0, "observed_covered": 0, "maps": []}
    if not qc:
        return warnings, stats
    had_seed = _int_config_value(qc, "had_seed", "quantization_config")
    if had_seed is None:
        had_seed = 101
    if had_seed < 0 or had_seed > 0xFFFFFFFF:
        raise RuntimeError("Fail-closed: quantization_config.had_seed is out of uint32 range")

    for map_key in ("sign_sha256_by_k", "hadamard_sign_sha256"):
        if map_key not in qc:
            continue
        sha_map = qc[map_key]
        if not isinstance(sha_map, dict):
            raise RuntimeError(f"Fail-closed: quantization_config.{map_key} must be an object")
        stats["maps"].append(map_key)
        map_ks = set()
        for raw_k, expected in sha_map.items():
            if not raw_k.isdigit():
                raise RuntimeError(f"Fail-closed: invalid {map_key} key {raw_k!r}")
            k = int(raw_k)
            if k <= 0 or k % 64 != 0:
                raise RuntimeError(f"Fail-closed: invalid {map_key} K={k}")
            if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected):
                raise RuntimeError(f"Fail-closed: malformed Hadamard sign SHA-256 for K={k}")
            got = hadamard_sign_sha256(k, had_seed)
            if got.lower() != expected.lower():
                raise RuntimeError(
                    f"Fail-closed: Hadamard sign SHA-256 mismatch for K={k} in {map_key}: "
                    f"got {got} expected {expected.lower()}"
                )
            map_ks.add(k)
            stats["entries_validated"] += 1
        covered = observed_ks & map_ks
        stats["observed_covered"] += len(covered)
        missing = sorted(observed_ks - map_ks)
        if missing:
            raise RuntimeError(
                f"Fail-closed: {map_key} has no sign-hash entries for observed packed tensor K values "
                + ",".join(str(k) for k in missing[:8])
                + ("..." if len(missing) > 8 else "")
            )
    return warnings, stats


def classify_tensor(name: str) -> str:
    n = name.lower()
    if "ngram" in n or "engram" in n or "ple_table" in n or "per_layer_embed" in n:
        return "ple_table"
    if n.startswith("model.visual.") or n.startswith("visual.") or "vision_tower" in n:
        return "vision"
    if n.startswith("mtp.") or ".mtp." in n or "nextn" in n:
        return "mtp"
    if "lm_head_draft" in n or "shadow" in n:
        return "shadow_head"
    if "embed_tokens" in n or "token_embd" in n:
        return "embed"
    if n.startswith("lm_head") or n.startswith("output."):
        return "lm_head"
    if "hc_" in n or ".hc." in n or "hyper_connection" in n:
        return "hc"
    if "shared_expert" in n or "_shexp" in n:
        return "shared_expert"
    if "experts" in n or "_exps" in n:
        return "routed_moe"
    if "linear_attn" in n or "self_attn" in n or "ssm_" in n or "attn_" in n:
        return "dense_attn_gdn"
    return "norms_other"

def parse_safetensors_dir(path: Path) -> dict:
    files = sorted(glob.glob(str(path / "*.safetensors")))
    if not files:
        raise RuntimeError(f"No .safetensors files found in {path}")
    cfg = {}
    raw_cfg = {}
    cfg_p = path / "config.json"
    if cfg_p.exists():
        raw_cfg = json.loads(cfg_p.read_text())
        if not isinstance(raw_cfg, dict):
            raise RuntimeError("Fail-closed: config.json must contain a JSON object")
        cfg = raw_cfg.get("text_config", raw_cfg)
    qcfg, qcfg_source = load_quantization_config(path, raw_cfg)

    cats = {}
    packed_bases = {}  # base -> {"bits": b, "q_shape": ..., "d_row_shape": ...}
    exl3_bases = {}    # base -> {"cat": cat, "trellis": ..., "suh": ..., "svh": ..., "signs": ...}
    is_exl3_ckpt = (qcfg.get("quant_method") == "exl3")
    plain_tensors = []
    warnings = []

    for fp in files:
        with open(fp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            nb = meta["data_offsets"][1] - meta["data_offsets"][0]
            shape = meta["shape"]
            dtype = meta["dtype"]
            cat = classify_tensor(name)
            c = cats.setdefault(cat, {"bytes": 0, "params": 0, "tensors": 0})
            c["bytes"] += nb
            c["tensors"] += 1

            # Detect native EXL3 tensors (*.trellis / *.suh / *.svh / *.mul1 / *.mcg / *.3inst / *.signs)
            if is_exl3_ckpt:
                matched_exl3 = None
                for leaf in (".trellis", ".suh", ".svh", ".mul1", ".mcg", ".3inst", ".signs"):
                    if name.endswith(leaf):
                        base = name[:-len(leaf)]
                        eb = exl3_bases.setdefault(base, {"cat": cat})
                        eb[leaf[1:]] = (shape, dtype)
                        matched_exl3 = leaf
                        break
                if matched_exl3 is not None:
                    continue

            # Detect packed XeBit tensors (*.q_pack / *.u_pack / *.d_row / *.bias_corr / *.i8_weight)
            matched_leaf = None
            for leaf in (".q_pack", ".u_pack", ".d_row", ".bias_corr", ".i8_weight", ".i8_scale"):
                if name.endswith(leaf):
                    base = name[:-len(leaf)]
                    pb = packed_bases.setdefault(base, {"cat": cat})
                    pb[leaf[1:]] = (shape, dtype)
                    matched_leaf = leaf
                    break
            if matched_leaf is not None:
                continue
            if name.endswith((".scales", ".scale", ".d_block", ".zeros", ".qzeros")):
                continue
            if name.endswith((".qweight", ".weight_q")):
                ne = 1
                for d in shape:
                    ne *= d
                if dtype in ("I32", "U32"):
                    ne *= 8
                c["params"] += ne
                continue
            plain_tensors.append((cat, name, shape, dtype))

    for base, eb in exl3_bases.items():
        cat = eb["cat"]
        if "trellis" in eb:
            tshape, _ = eb["trellis"]
            if len(tshape) == 3:
                K = tshape[0] * 16
                N = tshape[1] * 16
                if K <= 0 or N <= 0:
                    raise RuntimeError(f"Fail-closed: invalid EXL3 trellis shape for {base}: {tshape}")
                cats[cat]["params"] += K * N
            elif len(tshape) == 2 and "signs" in eb:
                sshape, _ = eb["signs"]
                h_dim = 1
                for d in sshape:
                    h_dim *= d
                if tshape[0] <= 0 or h_dim <= 0:
                    raise RuntimeError(f"Fail-closed: invalid EXL3 embedding shape for {base}: trellis={tshape} signs={sshape}")
                cats[cat]["params"] += tshape[0] * h_dim
            else:
                raise RuntimeError(f"Fail-closed: unsupported EXL3 trellis shape for {base}: {tshape} (keys={list(eb.keys())})")
        else:
            raise RuntimeError(f"Fail-closed: incomplete EXL3 tensor group {base}: {list(eb.keys())}")

    observed_ks = set()
    fallback_bases = []
    declared_groups = 0
    for base, pb in packed_bases.items():
        cat = pb["cat"]
        if "q_pack" in pb and "u_pack" in pb and "d_row" in pb:
            qshape, _ = pb["q_pack"]
            ushape, _ = pb["u_pack"]
            dshape, _ = pb["d_row"]
            # XeBit G16 layout: u_pack is [K/64, N] or [E, K/64, N] (each U16 holds 4 x 4-bit G16 micro-scales)
            # Declared metadata selects the bit width first; the q/u row ratio is a consistency check,
            # with an explicit warning when legacy checkpoints leave the bit width undeclared.
            if len(qshape) == 2 and len(ushape) == 2 and len(dshape) == 1:
                N = dshape[0]
                u_k, q_k = ushape[0], qshape[0]
                if ushape[1] != N or qshape[1] != N or u_k == 0:
                    raise RuntimeError(f"Fail-closed: inconsistent 2D XeBit shapes for {base}: q={qshape} u={ushape} d={dshape}")
                bits, fallback = validate_declared_xebit_bits(base, q_k, u_k, qcfg)
                K = u_k * 64
                observed_ks.add(K)
                if fallback:
                    fallback_bases.append(base)
                else:
                    declared_groups += 1
                cats[cat]["params"] += N * K
            elif len(qshape) == 3 and len(ushape) == 3 and len(dshape) == 2:
                E, N = dshape
                u_k, q_k = ushape[1], qshape[1]
                if qshape[0] != E or ushape[0] != E or qshape[2] != N or ushape[2] != N or u_k == 0:
                    raise RuntimeError(f"Fail-closed: inconsistent 3D XeBit shapes for {base}: q={qshape} u={ushape} d={dshape}")
                bits, fallback = validate_declared_xebit_bits(base, q_k, u_k, qcfg)
                K = u_k * 64
                observed_ks.add(K)
                if fallback:
                    fallback_bases.append(base)
                else:
                    declared_groups += 1
                cats[cat]["params"] += E * N * K
            else:
                raise RuntimeError(f"Fail-closed: unsupported XeBit rank for {base}: q={qshape} u={ushape} d={dshape}")
        elif "i8_weight" in pb:
            wshape, _ = pb["i8_weight"]
            ne = 1
            for d in wshape:
                ne *= d
            cats[cat]["params"] += ne
        else:
            raise RuntimeError(f"Fail-closed: unrecognized XeBit tensor group {base}: {list(pb.keys())}")

    if fallback_bases:
        warnings.append(
            f"shape-ratio fallback inferred XeBit bit width for {len(fallback_bases)} packed group(s) "
            f"without a matching quantization_config declaration (first: {fallback_bases[0]})"
        )

    if observed_ks and qcfg:
        group_size = _int_config_value(qcfg, "group_size", "quantization_config")
        if group_size is not None and group_size != 16:
            raise RuntimeError(f"Fail-closed: q_pack/u_pack census requires declared group_size=16 (got {group_size})")
        had_block = _int_config_value(qcfg, "had_block", "quantization_config")
        if had_block is None:
            had_block = _int_config_value(qcfg, "hadamard_block", "quantization_config")
        if had_block is not None and had_block not in (64, 128):
            raise RuntimeError(f"Fail-closed: unsupported declared Hadamard block {had_block} (require 64 or 128)")

    sign_warnings, sign_stats = validate_sign_hash_maps(qcfg, observed_ks)
    warnings.extend(sign_warnings)

    for cat, name, shape, dtype in plain_tensors:
        ne = 1
        for d in shape:
            ne *= d
        cats[cat]["params"] += ne

    quantization = {
        "source": qcfg_source,
        "quant_method": qcfg.get("quant_method"),
        "declared_bits": qcfg.get("bits"),
        "group_size": qcfg.get("group_size"),
        "had_block": qcfg.get("had_block", qcfg.get("hadamard_block")),
        "had_seed": qcfg.get("had_seed", 101),
        "packed_groups": len(packed_bases),
        "exl3_groups": len(exl3_bases),
        "declared_groups": declared_groups,
        "shape_fallback_groups": len(fallback_bases),
        "sign_hashes": sign_stats,
    }
    return {
        "format": "safetensors",
        "path": str(path),
        "config": cfg,
        "categories": cats,
        "quantization": quantization,
        "warnings": warnings,
    }

def _gguf_read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")

def _gguf_skip_val(f, vtype):
    fixed = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    if vtype in fixed:
        f.seek(fixed[vtype], 1)
    elif vtype == 8:
        _gguf_read_str(f)
    elif vtype == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        for _ in range(cnt):
            _gguf_skip_val(f, et)
    else:
        raise RuntimeError(f"Fail-closed: unknown GGUF metadata type {vtype}")

def parse_gguf(path: Path) -> dict:
    cats = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise RuntimeError(f"Fail-closed: {path} is not GGUF (magic={magic!r})")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            _gguf_read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            _gguf_skip_val(f, vt)
        for _ in range(n_tensors):
            name = _gguf_read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tcode = struct.unpack("<I", f.read(4))[0]
            _off = struct.unpack("<Q", f.read(8))[0]
            if tcode not in GGML_TYPES:
                raise RuntimeError(f"Fail-closed: unknown GGML tensor type {tcode} on {name}")
            _, blk_e, blk_b = GGML_TYPES[tcode]
            ne = 1
            for d in dims:
                ne *= d
            nb = (ne // blk_e) * blk_b
            cat = classify_tensor(name)
            c = cats.setdefault(cat, {"bytes": 0, "params": 0, "tensors": 0})
            c["bytes"] += nb
            c["params"] += ne
            c["tensors"] += 1
    return {"format": "gguf", "path": str(path), "config": {}, "categories": cats,
            "quantization": {"source": "none"}, "warnings": []}

def estimate_kv_bytes_per_tok(cfg: dict, tp: int, int8_kv: bool = False) -> tuple[int, int]:
    """Return (kv_bytes_per_tok_per_gpu, max_pos) from config.json."""
    max_pos = int(cfg.get("max_position_embeddings", 262144))
    hkv = int(cfg.get("num_key_value_heads", 2))
    hd = int(cfg.get("head_dim", 256))
    lt = cfg.get("layer_types")
    if isinstance(lt, list) and lt:
        n_qsa = sum(1 for x in lt if x == "full_attention")
        has_qsa_idx = True  # Qwen4 QSA indexer pool
    else:
        n_qsa = int(cfg.get("num_hidden_layers", 32))
        has_qsa_idx = False
    kv_elem = 1 if int8_kv else 2
    hkv_local = max(1, hkv // tp)
    idx_b = 64 if has_qsa_idx else 0
    per_layer = 2 * hkv_local * hd * kv_elem + idx_b
    # Add 1 full MTP layer on rank 0 for Qwen4-class hybrid models
    mtp_b = (2 * hkv * hd * kv_elem + idx_b) if has_qsa_idx else 0
    return n_qsa * per_layer + mtp_b, max_pos

def round_context(raw_toks: int, max_pos: int) -> int:
    toks = min(raw_toks, max_pos)
    if toks < 16384:
        return 0
    if toks >= 1048576:
        return 1048576
    # Snap down to clean 64K / 32K increments so defaults are generous & never artificially capped at 128K
    step = 65536 if toks >= 131072 else 32768
    return (toks // step) * step

def fmt_ctx(toks: int) -> str:
    if toks <= 0:
        return "-"
    if toks == 1048576:
        return "1M"
    return f"{toks // 1024}K"

def compute_fit_table(weight_bytes_1gpu: int, cfg: dict, int8_kv: bool = False) -> list[dict]:
    rows = []
    w_gib = weight_bytes_1gpu / (1024 ** 3)
    for label, cards, usable in TOPOLOGIES:
        # TP sharding leaves ~4% replicated overhead (norms/embed/small scratch)
        w_per_gpu = w_gib if cards == 1 else (w_gib * (1.0 / cards + 0.025))
        headroom = 1.25  # workspace + DFlash/MTP scratch
        avail_kv_gib = usable - w_per_gpu - headroom
        bpt, max_pos = estimate_kv_bytes_per_tok(cfg, cards, int8_kv=int8_kv)
        max_ctx = 0
        if avail_kv_gib > 0 and bpt > 0:
            raw_toks = int((avail_kv_gib * (1024 ** 3)) // bpt)
            max_ctx = round_context(raw_toks, max_pos)
        rows.append({
            "topology": label,
            "cards": cards,
            "weights_gib_per_gpu": round(w_per_gpu, 2),
            "avail_kv_gib_per_gpu": round(max(0.0, avail_kv_gib), 2),
            "max_context": max_ctx,
            "max_context_label": fmt_ctx(max_ctx),
        })
    return rows

# ---------------------------------------------------------------------------------------------------------------
# MXFP4 exact-INT8 exponent-span census (--mxfp4-census)
#
# MXFP4 (OCP MX): blocks of 32 E2M1 values m in {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}, one E8M0 scale 2^(e - 127)
# per block (code 255 is NaN). In a group of G consecutive values along K, let e_min be the smallest scale code
# among blocks holding a nonzero value. With s = 2^(e_min - 128) (= 2^(e_min - 127) / 2):
#     value = m * 2^(e_b - 127) = q * s,  q = 2m * 2^(e_b - e_min),  |2m| <= 12  =>  |q| <= 12 * 2^span.
# So q fits int8 exactly iff span = max e_b - min e_b <= 3 (|q| <= 96); span 4 needs |q| = 192. s is a power of two,
# so q * s is exact in FP32. With int8 activations (|a| <= 127) an int32 DPAS sum is exact while
# K * 96 * 127 < 2^31, i.e. K <= MXFP4_K_MAX. All-zero blocks are representable at any scale and do not count.
# Span > 3 is refused (exit 2), never clamped or re-quantized.
# ---------------------------------------------------------------------------------------------------------------
MXFP4_BLOCK = 32
MXFP4_SPAN_MAX = 3
MXFP4_K_MAX = (2**31 - 1) // (12 * 2**MXFP4_SPAN_MAX * 127)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_X2 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def mxfp4_codes(blocks):
    """U8 [..., nb, 16] packed nibbles (low nibble = even element) -> U8 [..., nb, 32] E2M1 codes."""
    import numpy as np
    return np.stack([blocks & 0xF, blocks >> 4], axis=-1).reshape(*blocks.shape[:-1], MXFP4_BLOCK)


def mxfp4_dequant_fp32(blocks, scales):
    """FP32 reference: [..., nb, 16] blocks, [..., nb] E8M0 scales -> [..., nb * 32]."""
    import numpy as np
    if (scales == 255).any():
        raise ValueError("E8M0 scale code 255 (NaN)")
    vals = np.array(_E2M1, dtype=np.float32)[mxfp4_codes(blocks)]
    out = np.ldexp(vals, (scales.astype(np.int32) - 127)[..., None])
    return out.reshape(*blocks.shape[:-2], -1)


def mxfp4_group_spans(blocks, scales, group: int):
    """Per-group (span, e_min) over blocks with a nonzero value; all-zero groups have span 0, e_min 127."""
    import numpy as np
    if group % MXFP4_BLOCK or group <= 0:
        raise ValueError(f"group {group} must be a positive multiple of {MXFP4_BLOCK}")
    bpg = group // MXFP4_BLOCK
    nb = scales.shape[-1]
    if nb % bpg:
        raise ValueError(f"{nb * MXFP4_BLOCK} values per row are not a multiple of group {group}")
    if (scales == 255).any():
        raise ValueError("E8M0 scale code 255 (NaN)")
    nonzero = (mxfp4_codes(blocks) & 7).any(axis=-1).reshape(*scales.shape[:-1], nb // bpg, bpg)
    e = scales.astype(np.int16).reshape(nonzero.shape)
    e_max = np.where(nonzero, e, -1).max(axis=-1)
    e_min = np.where(nonzero, e, 256).min(axis=-1)
    live = nonzero.any(axis=-1)
    return np.where(live, e_max - e_min, 0), np.where(live, e_min, 127)


def mxfp4_to_int8(blocks, scales, group: int):
    """Exact conversion: returns (q int8 [..., K], exp int32 [..., K / group]) with value = q * 2^exp.

    Raises ValueError when any group has span > 3 (no fallback) or K exceeds the int32 accumulation bound.
    """
    import numpy as np
    k = scales.shape[-1] * MXFP4_BLOCK
    if k > MXFP4_K_MAX:
        raise ValueError(f"K = {k} > {MXFP4_K_MAX}: an int8 x int8 DPAS sum could overflow int32")
    span, e_min = mxfp4_group_spans(blocks, scales, group)
    if (span > MXFP4_SPAN_MAX).any():
        raise ValueError(f"exponent span {int(span.max())} > {MXFP4_SPAN_MAX}: not exactly representable in int8")
    bpg = group // MXFP4_BLOCK
    shift = scales.astype(np.int32) - np.repeat(e_min, bpg, axis=-1)
    codes = mxfp4_codes(blocks)
    q2m = np.array(_E2M1_X2, dtype=np.int32)[codes]
    q = np.where(q2m != 0, q2m << np.clip(shift, 0, MXFP4_SPAN_MAX)[..., None], 0)
    return q.astype(np.int8).reshape(*scales.shape[:-1], k), (e_min - 128).astype(np.int32)


def _safetensors_tensors(path: Path) -> dict:
    """name -> (file, dtype, shape, data offset, nbytes) for every tensor of a safetensors checkpoint dir."""
    out = {}
    for fp in sorted(glob.glob(str(path / "*.safetensors"))):
        with open(fp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            if name in out:
                raise RuntimeError(f"Fail-closed: tensor {name} appears in more than one shard")
            a, b = meta["data_offsets"]
            out[name] = (fp, meta["dtype"], tuple(meta["shape"]), 8 + hlen + a, b - a)
    return out


def mxfp4_census(path: Path, group: int = 128, verify_rows: int = 16) -> dict:
    """Exponent-span census of a checkpoint that declares quant_method "mxfp4" (blocks/scales tensor pairs)."""
    import numpy as np
    if not path.is_dir():
        raise RuntimeError("Fail-closed: --mxfp4-census reads a safetensors checkpoint directory")
    raw_cfg = {}
    if (path / "config.json").exists():
        raw_cfg = json.loads((path / "config.json").read_text())
    qcfg, source = load_quantization_config(path, raw_cfg)
    if qcfg.get("quant_method") != "mxfp4":
        raise RuntimeError(f"Fail-closed: {source} does not declare quant_method \"mxfp4\" "
                           "(the format is never inferred from tensor names or shapes)")
    tensors = _safetensors_tensors(path)
    index_sha = hashlib.sha256(json.dumps({k: list(v[1:3]) + [v[4]] for k, v in sorted(tensors.items())},
                                          sort_keys=True).encode()).hexdigest()
    rng = np.random.default_rng(0)
    rows_out, worst = [], []
    tot_groups = tot_viol = 0
    for name in sorted(n for n in tensors if n.endswith("_blocks")):
        base = name.removesuffix("_blocks")
        if base + "_scales" not in tensors:
            raise RuntimeError(f"Fail-closed: {name} has no {base}_scales")
        fb, db, sb, ob, nbb = tensors[name]
        fs, ds, ss, os_, nbs = tensors[base + "_scales"]
        if db != "U8" or ds != "U8" or sb[:-1] != ss or sb[-1] != MXFP4_BLOCK // 2:
            raise RuntimeError(f"Fail-closed: {base}: need U8 blocks [..., nb, 16] and U8 scales [..., nb], "
                               f"got {db}{list(sb)} / {ds}{list(ss)}")
        blocks = np.memmap(fb, dtype=np.uint8, mode="r", offset=ob, shape=sb)
        scales = np.memmap(fs, dtype=np.uint8, mode="r", offset=os_, shape=ss)
        if (scales == 255).any():
            raise RuntimeError(f"Fail-closed: {base}: E8M0 scale code 255 (NaN) at "
                               f"{np.argwhere(scales == 255)[0].tolist()}")
        k = ss[-1] * MXFP4_BLOCK
        if k > MXFP4_K_MAX:
            raise RuntimeError(f"Fail-closed: {base}: K = {k} > {MXFP4_K_MAX} (int32 DPAS accumulation bound)")
        span, e_min = mxfp4_group_spans(blocks, scales, group)
        hist = np.bincount(np.minimum(span.ravel(), 15), minlength=16)
        viol = int((span > MXFP4_SPAN_MAX).sum())
        tot_groups += span.size
        tot_viol += viol
        for idx in np.argsort(span.ravel())[::-1][:32]:
            if span.ravel()[idx] <= MXFP4_SPAN_MAX:
                break
            pos = np.unravel_index(idx, span.shape)
            worst.append({"tensor": base, "group": [int(i) for i in pos], "span": int(span[pos]),
                          "e_min": int(e_min[pos]) - 127})
        exact_rows = None
        if viol == 0 and verify_rows > 0:
            b2 = blocks.reshape(-1, *sb[-2:])
            s2 = scales.reshape(-1, ss[-1])
            pick = rng.choice(b2.shape[0], size=min(verify_rows, b2.shape[0]), replace=False)
            q, ex = mxfp4_to_int8(b2[pick], s2[pick], group)
            rec = np.ldexp(q.astype(np.float32), np.repeat(ex, group, axis=-1))
            if not np.array_equal(rec, mxfp4_dequant_fp32(b2[pick], s2[pick])):
                raise RuntimeError(f"Fail-closed: {base}: int8 reconstruction differs from the FP32 reference")
            exact_rows = int(pick.size)
        rows_out.append({"name": base, "shape": list(ss[:-1]) + [k], "blocks": int(scales.size),
                         "groups": int(span.size), "span_hist": {str(i) if i < 15 else "15+": int(c)
                                                                  for i, c in enumerate(hist) if c},
                         "max_span": int(span.max()) if span.size else 0, "violations": viol,
                         "violation_rate": viol / span.size if span.size else 0.0,
                         "bytes": nbb + nbs, "exact_rows_verified": exact_rows})
    verdict = "incompatible" if not rows_out else ("exact" if tot_viol == 0 else "mixed")
    worst.sort(key=lambda w: -w["span"])
    return {
        "schema": "xe-serve.mxfp4-census.v1", "path": str(path), "group": group, "span_max": MXFP4_SPAN_MAX,
        "k_max": MXFP4_K_MAX, "tensors": rows_out, "groups": tot_groups, "violations": tot_viol,
        "violation_rate": tot_viol / tot_groups if tot_groups else 0.0, "worst_groups": worst[:32],
        "verdict": verdict, "sha256": index_sha,
    }


def main():
    ap = argparse.ArgumentParser(description="Unified safetensors/GGUF effective-bpw census & max-context fit calculator")
    ap.add_argument("target", help="Path to safetensors checkpoint dir or .gguf file")
    ap.add_argument("--int8-runtime-head", action="store_true", help="Account for runtime INT8 lm_head & HC quantization in VRAM fit")
    ap.add_argument("--int8-kv", action="store_true", help="Compute fit table with INT8 KV cache instead of BF16 KV")
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON (xe-serve.tier.json format)")
    ap.add_argument("--mxfp4-census", action="store_true",
                    help="E8M0 exponent-span census of a declared MXFP4 checkpoint; exits 2 unless every group has span <= 3")
    ap.add_argument("--mxfp4-group", type=int, default=128, help="values per shared int8 scale for --mxfp4-census (multiple of 32)")
    ap.add_argument("--mxfp4-verify-rows", type=int, default=16, help="random rows per tensor checked bit-exact vs FP32")
    args = ap.parse_args()

    if args.mxfp4_census:
        out = mxfp4_census(Path(args.target), args.mxfp4_group, args.mxfp4_verify_rows)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"=== mxfp4 census: {Path(out['path']).name} (group {out['group']}, span <= {out['span_max']}, "
                  f"K <= {out['k_max']}) ===")
            for t in out["tensors"]:
                print(f"  {t['name']:48s} max_span {t['max_span']:2d}  violations {t['violations']}/{t['groups']}")
            print(f"Verdict: {out['verdict']} ({out['violations']}/{out['groups']} groups over span {out['span_max']})")
        if out["verdict"] != "exact":
            print(f"[REFUSE] MXFP4 -> exact INT8 needs verdict 'exact', got '{out['verdict']}'", file=sys.stderr)
            sys.exit(2)
        return

    p = Path(args.target)
    info = parse_gguf(p) if p.is_file() and p.suffix == ".gguf" else parse_safetensors_dir(p)
    cats = info["categories"]

    aux_cats = {"mtp", "shadow_head", "ple_table", "vision"}
    dec_bytes = sum(v["bytes"] for k, v in cats.items() if k not in aux_cats)
    dec_params = sum(v["params"] for k, v in cats.items() if k not in aux_cats)
    eff_bpw = (8.0 * dec_bytes / dec_params) if dec_params else 0.0
    rung = rung_for_bpw(eff_bpw)

    # GPU VRAM weights estimate (exclude host PLE; include MTP/shadow if present)
    gpu_bytes = sum(v["bytes"] for k, v in cats.items() if k != "ple_table")
    if args.int8_runtime_head:
        lmh_c = cats.get("lm_head", {})
        lmh_bpw = (8.0 * lmh_c.get("bytes", 0) / lmh_c.get("params", 1)) if lmh_c.get("params") else 0.0
        if lmh_bpw >= 12.0:
            gpu_bytes -= int(lmh_c.get("bytes", 0) * 0.5)
        hc_c = cats.get("hc", {})
        hc_bpw = (8.0 * hc_c.get("bytes", 0) / hc_c.get("params", 1)) if hc_c.get("params") else 0.0
        if hc_bpw >= 12.0:
            gpu_bytes -= int(hc_c.get("bytes", 0) * 0.5)

    fit_bf16 = compute_fit_table(gpu_bytes, info["config"], int8_kv=False)
    fit_i8kv = compute_fit_table(gpu_bytes, info["config"], int8_kv=True)

    is_exl3 = (info.get("quantization", {}).get("quant_method") == "exl3")
    warnings = list(info.get("warnings", []))
    if not is_exl3 and rung == "Unclassified":
        warnings.append(
            f"effective bpw {eff_bpw:.3f} falls in the dropped 5.2-5.9 High band; "
            "no shipped quantization tier label applies"
        )

    out = {
        "schema": "xe-serve.tier.v1",
        "path": info["path"],
        "format": info["format"],
        "decoder_params": dec_params,
        "decoder_bytes": dec_bytes,
        "decoder_gib": round(dec_bytes / (1024 ** 3), 3),
        "effective_bpw": round(eff_bpw, 3),
        "tier_bpw_label": f"EXL3-{eff_bpw:.2f}" if is_exl3 else f"XeBit{eff_bpw:.1f}",
        "rung": "EXL3" if is_exl3 else rung,
        "gpu_resident_gib": round(gpu_bytes / (1024 ** 3), 3),
        "sidecars_gib": {k: round(cats[k]["bytes"] / (1024 ** 3), 3) for k in sorted(aux_cats) if k in cats},
        "categories": {k: {"gib": round(v["bytes"] / (1024 ** 3), 3), "params_b": round(v["params"] / 1e9, 4), "tensors": v["tensors"]} for k, v in sorted(cats.items())},
        "fit_bf16_kv": fit_bf16,
        "fit_int8_kv": fit_i8kv,
        "quantization": info.get("quantization", {"source": "none"}),
        "warnings": warnings,
    }

    for warning in warnings:
        print(f"[WARN] {warning}", file=sys.stderr)

    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"=== xe_census: {Path(info['path']).name} ({info['format']}) ===")
    print(f"Decoder : {dec_params / 1e9:.4f} B params | {dec_bytes / 1024**3:.3f} GiB | {eff_bpw:.3f} eff bpw -> {out['tier_bpw_label']} ({rung})")
    print(f"GPU tot : {gpu_bytes / 1024**3:.3f} GiB (incl. MTP/shadow, excl. host PLE)")
    if out["sidecars_gib"]:
        sc_str = ", ".join(f"{k}={v:.3f} GiB" for k, v in out["sidecars_gib"].items())
        print(f"Sidecars: {sc_str}")
    print("\nBreakdown:")
    for k, v in out["categories"].items():
        bpw_k = (8.0 * cats[k]["bytes"] / cats[k]["params"]) if cats[k]["params"] else 0.0
        print(f"  {k:16s} {v['gib']:7.3f} GiB  ({v['params_b']:7.4f} B params, {bpw_k:5.2f} bpw, {v['tensors']:4d} tensors)")
    print("\nMax-Fitting Context Defaults (NO 128K cap):")
    fit_sel = fit_i8kv if args.int8_kv else fit_bf16
    kv_tag = "INT8 KV" if args.int8_kv else "BF16 KV"
    for r, ri in zip(fit_bf16, fit_i8kv):
        print(f"  {r['topology']:16s} weights~{r['weights_gib_per_gpu']:5.2f} GiB/GPU | BF16 KV max: {r['max_context_label']:>4s} | INT8 KV max: {ri['max_context_label']:>4s}")

if __name__ == "__main__":
    main()
