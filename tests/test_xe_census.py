#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only tests for tools/xe_census.py declared-format validation.

Builds tiny synthetic safetensors headers (no model weights, no GPU, no network) and checks:
  1. quantization_config.json takes precedence over config.json quantization_config.
  2. Declared XeBit bits are validated against q_pack/u_pack shape ratios.
  3. Legacy undeclared checkpoints fall back to the ratio only with an explicit warning.
  4. Hadamard sign_sha256_by_k entries are regenerated and validated against actual tensor K.
  5. The dropped High rung never reappears in the tier ladder.

  python3 tests/test_xe_census.py
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import xe_census  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + detail) if detail and not ok else ''}")
    failures += 0 if ok else 1


def write_safetensors(path, tensors):
    dtype_size = {"I32": 4, "U16": 2, "F32": 4, "I8": 1, "BF16": 2}
    header = {}
    off = 0
    for name, (dtype, shape) in tensors.items():
        ne = 1
        for d in shape:
            ne *= d
        nb = ne * dtype_size[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + bytes(off))


def packed_dir(tmp, name, bits=4, k=64, n=2, base="model.layers.0.self_attn.q_proj"):
    d = tmp / name
    d.mkdir()
    ratio = bits * 2
    u_k = k // 64
    q_k = u_k * ratio
    write_safetensors(d / "model.safetensors", {
        base + ".q_pack": ("I32", (q_k, n)),
        base + ".u_pack": ("U16", (u_k, n)),
        base + ".d_row": ("F32", (n,)),
    })
    (d / "config.json").write_text(json.dumps({
        "max_position_embeddings": 32768,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_hidden_layers": 1,
    }))
    return d, base


def expect_raises(name, fn, needle):
    try:
        fn()
    except RuntimeError as e:
        check(name, needle in str(e), str(e))
        return
    check(name, False, "expected RuntimeError")


def main():
    check("Hadamard SHA-256 matches the fixed K=512 oracle",
          xe_census.hadamard_sign_sha256(512, 101)
          == "9656c7da1b7e56512dd48f540de6737f19ed24e8013638709865094ac54ee0df")
    check("shape ratio maps 8/6/4 to 4/3/2 bits",
          [xe_census.shape_ratio_xebit_bits(r, 1, "x") for r in (8, 6, 4)] == [4, 3, 2])
    check("dropped High rung is absent and the 5.2-5.9 band is unclassified",
          xe_census.rung_for_bpw(5.19) == "Standard"
          and xe_census.rung_for_bpw(5.5) == "Unclassified"
          and xe_census.rung_for_bpw(6.9) == "Ultra")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        d, base = packed_dir(tmp, "declared", bits=4, k=64)
        good_qcfg = {
            "quant_method": "hf_int4_g16",
            "bits": 4,
            "group_size": 16,
            "had_block": 128,
            "had_seed": 101,
            "sign_sha256_by_k": {"64": xe_census.hadamard_sign_sha256(64, 101)},
        }
        (d / "quantization_config.json").write_text(json.dumps(good_qcfg))
        info = xe_census.parse_safetensors_dir(d)
        check("standalone quantization_config declares 4-bit format cleanly",
              info["warnings"] == []
              and info["quantization"]["source"] == "quantization_config.json"
              and info["quantization"]["declared_groups"] == 1
              and info["quantization"]["shape_fallback_groups"] == 0
              and info["quantization"]["sign_hashes"]["entries_validated"] == 1)
        check("packed tensor params use actual K", info["categories"]["dense_attn_gdn"]["params"] == 128)

        cfg = json.loads((d / "config.json").read_text())
        cfg["quantization_config"] = dict(good_qcfg, bits=3)
        (d / "config.json").write_text(json.dumps(cfg))
        info2 = xe_census.parse_safetensors_dir(d)
        check("standalone quantization_config shadows conflicting embedded config",
              info2["warnings"] == [] and info2["quantization"]["source"] == "quantization_config.json")

        (d / "quantization_config.json").unlink()
        expect_raises("embedded declared bits=3 conflicts with 4-bit shapes",
                      lambda: xe_census.parse_safetensors_dir(d), "declared XeBit bits=3")

        cfg["quantization_config"] = dict(good_qcfg)
        cfg["quantization_config"].pop("sign_sha256_by_k")
        (d / "config.json").write_text(json.dumps(cfg))
        info3 = xe_census.parse_safetensors_dir(d)
        check("embedded config.json quantization_config is used when standalone is absent",
              info3["warnings"] == [] and info3["quantization"]["source"] == "config.json")

        bad = dict(good_qcfg)
        bad["sign_sha256_by_k"] = {"64": "0" * 64}
        cfg["quantization_config"] = bad
        (d / "config.json").write_text(json.dumps(cfg))
        expect_raises("tampered sign hash fails closed",
                      lambda: xe_census.parse_safetensors_dir(d), "SHA-256 mismatch")

        missing = dict(good_qcfg)
        missing["sign_sha256_by_k"] = {"128": xe_census.hadamard_sign_sha256(128, 101)}
        cfg["quantization_config"] = missing
        (d / "config.json").write_text(json.dumps(cfg))
        expect_raises("missing sign-hash coverage for observed K fails closed",
                      lambda: xe_census.parse_safetensors_dir(d), "observed packed tensor K")

        bad_group = dict(good_qcfg)
        bad_group["group_size"] = 32
        cfg["quantization_config"] = bad_group
        (d / "config.json").write_text(json.dumps(cfg))
        expect_raises("declared group_size other than 16 fails closed",
                      lambda: xe_census.parse_safetensors_dir(d), "group_size=16")

        legacy, _ = packed_dir(tmp, "legacy", bits=4, k=64)
        legacy_info = xe_census.parse_safetensors_dir(legacy)
        check("undeclared legacy checkpoint emits shape-ratio fallback warning",
              legacy_info["quantization"]["source"] == "none"
              and legacy_info["quantization"]["shape_fallback_groups"] == 1
              and any("shape-ratio fallback" in w for w in legacy_info["warnings"]))

        moe, moe_base = packed_dir(tmp, "moe3", bits=3, k=64,
                                   base="model.language_model.layers.0.mlp.experts.gate_up_proj")
        mcfg = json.loads((moe / "config.json").read_text())
        mcfg["quantization_config"] = {
            "quant_method": "hf_int4_g16",
            "group_size": 16,
            "had_block": 128,
            "moe_bits": {"gate_up": 3, "down": 4},
        }
        (moe / "config.json").write_text(json.dumps(mcfg))
        minfo = xe_census.parse_safetensors_dir(moe)
        check("moe_bits.gate_up declares XeBit3 without shape fallback",
              minfo["warnings"] == []
              and minfo["quantization"]["declared_groups"] == 1
              and minfo["quantization"]["shape_fallback_groups"] == 0)


        mtp_dir, mtp_base = packed_dir(tmp, "mtp_sidecar", bits=4, k=64,
                                       base="mtp.hyper_connection_mixer.proj")
        mtp_cfg = json.loads((mtp_dir / "config.json").read_text())
        mtp_cfg["quantization_config"] = {
            "quant_method": "xebit_mixed",
            "group_size": 16,
            "dense_bits": {"hc": 16, "qsa": 8, "gdn": 4, "shared": 4},
        }
        (mtp_dir / "config.json").write_text(json.dumps(mtp_cfg))
        mtp_info = xe_census.parse_safetensors_dir(mtp_dir)
        check("packed MTP sidecars ignore main dense_bits and accept 4-bit shape ratio",
              mtp_info["warnings"] == []
              and mtp_info["quantization"]["shape_fallback_groups"] == 0
              and mtp_info["quantization"]["declared_groups"] == 1)
        check("main decoder dense_bits remain strict",
              xe_census.declared_xebit_bits("model.layers.0.self_attn.q_proj", mtp_cfg["quantization_config"]) == 8)

        cli = subprocess.run([sys.executable, str(REPO / "tools" / "xe_census.py"), str(moe), "--json"],
                             capture_output=True, text=True)
        payload = json.loads(cli.stdout) if cli.returncode == 0 else {}
        check("CLI JSON carries quantization metadata and warnings",
              cli.returncode == 0
              and payload.get("quantization", {}).get("source") == "config.json"
              and payload.get("warnings") == []
              and payload.get("rung") != "High",
              cli.stderr)

    print("FAILED" if failures else "ALL PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
