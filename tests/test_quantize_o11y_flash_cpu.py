#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""CPU-only unit tests for tools/quantize_o11y_flash_xebit.py across XeBit8.6, XeBit5.8, and XeBit4."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file as save_safetensors

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import quantize_o11y_flash_xebit as qtool  # noqa: E402


def _make_synthetic_o11y_bf16_checkpoint(src_dir: Path) -> None:
    """Builds a minimal 2-layer Qwen3.5 hybrid BF16 sharded checkpoint (layer 0 GDN, layer 1 Full-Attn + MTP + Visual)."""
    src_dir.mkdir(parents=True, exist_ok=True)
    h = 128
    inter = 256
    hq, hkv, d = 4, 2, 64
    hk, dk, hv, dv = 2, 64, 4, 64
    c_qkv = 2 * hk * dk + hv * dv  # 512
    v = 160

    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "language_model_only": False,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "head_dim": d,
            "attn_output_gate": True,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": hk,
            "linear_key_head_dim": dk,
            "linear_num_value_heads": hv,
            "linear_value_head_dim": dv,
            "max_position_embeddings": 262144,
            "mtp_num_hidden_layers": 1,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "vocab_size": v,
        },
        "vision_config": {"depth": 1, "hidden_size": 64, "out_hidden_size": h},
    }
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (src_dir / "chat_template.jinja").write_text("{#- O11y-1 Flash chat template. -#}\n", encoding="utf-8")
    (src_dir / "generation_config.json").write_text(
        json.dumps({"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "eos_token_id": [248046, 248044]}) + "\n",
        encoding="utf-8",
    )
    (src_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}) + "\n",
        encoding="utf-8",
    )
    (src_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "added_tokens": []}) + "\n",
        encoding="utf-8",
    )

    gen = torch.Generator().manual_seed(2026)

    def rand_bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.04).to(torch.bfloat16)

    lp0 = "model.language_model.layers.0"
    lp1 = "model.language_model.layers.1"

    shard1 = {
        "model.language_model.embed_tokens.weight": rand_bf16((v, h)),
        f"{lp0}.input_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
        f"{lp0}.post_attention_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
        f"{lp0}.linear_attn.in_proj_qkv.weight": rand_bf16((c_qkv, h)),
        f"{lp0}.linear_attn.in_proj_z.weight": rand_bf16((hv * dv, h)),
        f"{lp0}.linear_attn.in_proj_a.weight": rand_bf16((16, h)),  # >= 16 and % 16 == 0
        f"{lp0}.linear_attn.in_proj_b.weight": rand_bf16((16, h)),
        f"{lp0}.linear_attn.out_proj.weight": rand_bf16((h, hv * dv)),
        f"{lp0}.linear_attn.conv1d.weight": rand_bf16((c_qkv, 1, 4)),
        f"{lp0}.linear_attn.A_log": torch.linspace(0.1, 1.0, hv, dtype=torch.float32),
        f"{lp0}.linear_attn.dt_bias": torch.zeros((hv,), dtype=torch.float32),
        f"{lp0}.linear_attn.norm.weight": torch.ones((dv,), dtype=torch.bfloat16),
        f"{lp0}.mlp.gate_proj.weight": rand_bf16((inter, h)),
        f"{lp0}.mlp.up_proj.weight": rand_bf16((inter, h)),
        f"{lp0}.mlp.down_proj.weight": rand_bf16((h, inter)),
        "model.visual.patch_embed.weight": rand_bf16((32, 32)),
    }

    shard2 = {
        f"{lp1}.input_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
        f"{lp1}.post_attention_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
        f"{lp1}.self_attn.q_norm.weight": torch.ones((d,), dtype=torch.bfloat16),
        f"{lp1}.self_attn.k_norm.weight": torch.ones((d,), dtype=torch.bfloat16),
        f"{lp1}.self_attn.q_proj.weight": rand_bf16((hq * 2 * d, h)),
        f"{lp1}.self_attn.k_proj.weight": rand_bf16((hkv * d, h)),
        f"{lp1}.self_attn.v_proj.weight": rand_bf16((hkv * d, h)),
        f"{lp1}.self_attn.o_proj.weight": rand_bf16((h, hq * d)),
        f"{lp1}.mlp.gate_proj.weight": rand_bf16((inter, h)),
        f"{lp1}.mlp.up_proj.weight": rand_bf16((inter, h)),
        f"{lp1}.mlp.down_proj.weight": rand_bf16((h, inter)),
        "model.language_model.norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "lm_head.weight": rand_bf16((v, h)),
        "mtp.pre_fc_norm_embedding.weight": torch.ones((h,), dtype=torch.bfloat16),
        "mtp.pre_fc_norm_hidden.weight": torch.ones((h,), dtype=torch.bfloat16),
        "mtp.norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "mtp.fc.weight": rand_bf16((h, 2 * h)),
    }

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    save_safetensors(shard1, str(src_dir / s1_name))
    save_safetensors(shard2, str(src_dir / s2_name))

    wm = {k: s1_name for k in shard1}
    wm.update({k: s2_name for k in shard2})
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}, indent=2) + "\n",
        encoding="utf-8",
    )

    sums = [
        f"{qtool.file_sha256(src_dir / s1_name)}  {s1_name}",
        f"{qtool.file_sha256(src_dir / s2_name)}  {s2_name}",
    ]
    (src_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def _read_file_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


def _read_safetensors_headers(model_dir: Path) -> dict[str, dict]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    headers: dict[str, dict] = {}
    for shard_name in sorted(set(idx["weight_map"].values())):
        with (model_dir / shard_name).open("rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            for k, v in hdr.items():
                if k != "__metadata__":
                    headers[k] = v
    return headers


class TestQuantizeO11yFlash(unittest.TestCase):
    def test_dflash2_head_uses_embeddings_only_when_tied(self) -> None:
        import quantize_o11y_dflash2_xebit4 as qdf2

        emb = torch.randn(32, 16, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory(prefix="xe_o11y_head_") as tmp:
            for tied, top_level in ((True, None), (True, True), (False, False), (None, None)):
                d = Path(tmp) / f"t_{tied}_{top_level}"
                d.mkdir()
                save_safetensors({"model.language_model.embed_tokens.weight": emb}, str(d / "model.safetensors"))
                cfg = {"text_config": {"tie_word_embeddings": tied}, "tie_word_embeddings": top_level}
                (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                if tied is True:  # a null top-level value falls back to text_config
                    self.assertTrue(torch.equal(qdf2.load_target_lm_head(d), emb))
                else:  # untied (or unknown): never substitute the input embedding for the output head
                    with self.assertRaises(RuntimeError):
                        qdf2.load_target_lm_head(d)

    def test_hadamard_sign_determinism_and_orthogonality(self) -> None:
        # Must match src/hadamard_signs.hpp MT19937 seed = (101 * 100003 + K) & 0xFFFFFFFF
        s128 = qtool.signs_for_k(128, 101)
        self.assertEqual(s128.dtype, torch.int8)
        self.assertEqual(set(s128.tolist()), {-1, 1})
        w = torch.randn(32, 256, dtype=torch.float32)
        s256 = qtool.signs_for_k(256, 101)
        w_rot = qtool.rotate_had128(w, s256)
        w_back = qtool.unrotate_had128(w_rot, s256)
        self.assertLess(float((w - w_back).abs().max().item()), 1e-5)

    def test_all_three_tiers_end_to_end_and_census(self) -> None:
        with tempfile.TemporaryDirectory(prefix="xe_o11y_quant_") as tmp:
            root = Path(tmp)
            src = root / "bf16_src"
            _make_synthetic_o11y_bf16_checkpoint(src)

            # 1. Tier 8.6 (XeBit8.6 Max: 100% int8_had128 on all 15 linear projections)
            dst_86 = root / "out_86"
            with self.assertRaises(SystemExit):  # never convert into the source directory
                qtool.main(["--src", str(src), "--dst", str(src), "--tier", "8.6", "--device", "cpu"])
            rc = qtool.main(["--src", str(src), "--dst", str(dst_86), "--tier", "8.6", "--device", "cpu"])
            self.assertEqual(rc, 0)
            summary_86 = qtool.verify_converted_checkpoint(dst_86)
            self.assertEqual(summary_86["tier"], "XeBit8.6")
            self.assertEqual(summary_86["layout"], "int8_had128_v1")
            self.assertEqual(summary_86["num_quantized_modules"], 15)  # 5 GDN + 3 MLP + 4 Attn + 3 MLP
            hdr_86 = _read_safetensors_headers(dst_86)
            self.assertNotIn("model.visual.patch_embed.weight", hdr_86)
            self.assertIn("mtp.fc.weight", hdr_86)
            self.assertEqual(hdr_86["model.language_model.layers.0.linear_attn.A_log"]["dtype"], "F32")
            self.assertTrue((dst_86 / "chat_template.jinja").is_file())
            self.assertTrue((dst_86 / "generation_config.json").is_file())
            qcfg_86 = json.loads((dst_86 / "config.json").read_text(encoding="utf-8"))["quantization_config"]
            self.assertEqual(qcfg_86["group_size"], 0)
            self.assertEqual(qcfg_86["int8"]["group_size"], 0)
            self.assertEqual((qcfg_86["source_repo"], qcfg_86["source_revision"]), ("local", "local"))
            for mod, meta in qcfg_86["quantized_modules"].items():  # the loader needs bits, group_size and shape
                self.assertEqual((meta["bits"], meta["group_size"], len(meta["shape"])), (8, 0, 2), mod)

            # Verify tools/xe_census.py (xe-serve.tier.v1 schema) parses the converted XeBit8.6 checkpoint cleanly
            census_proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "xe_census.py"), str(dst_86), "--json"],
                capture_output=True,
                text=True,
                check=True,
            )
            census_86 = json.loads(census_proc.stdout)
            self.assertEqual(census_86["schema"], "xe-serve.tier.v1")
            self.assertEqual(census_86["rung"], "Max")
            self.assertEqual(census_86["warnings"], [])
            self.assertEqual(census_86["quantization"]["packed_groups"], 15)

            # 2. Tier 5.8 (XeBit5.8 Ultra: 9 Attn/GDN in int8_had128 + 6 MLP in XeBit4 with I16 u_pack)
            dst_58 = root / "out_58"
            rc = qtool.main(["--src", str(src), "--dst", str(dst_58), "--tier", "5.8", "--device", "cpu"])
            self.assertEqual(rc, 0)
            summary_58 = qtool.verify_converted_checkpoint(dst_58)
            self.assertEqual(summary_58["tier"], "XeBit5.8")
            self.assertEqual(summary_58["layout"], "xebit_mixed_v1")
            hdr_58 = _read_safetensors_headers(dst_58)
            self.assertEqual(hdr_58["model.language_model.layers.0.linear_attn.in_proj_qkv.i8_weight"]["dtype"], "I8")
            self.assertEqual(hdr_58["model.language_model.layers.1.self_attn.q_proj.i8_weight"]["dtype"], "I8")
            self.assertEqual(hdr_58["model.language_model.layers.0.mlp.gate_proj.q_pack"]["dtype"], "I32")
            self.assertEqual(hdr_58["model.language_model.layers.0.mlp.gate_proj.u_pack"]["dtype"], "I16")
            self.assertEqual(hdr_58["model.language_model.layers.0.mlp.gate_proj.d_row"]["dtype"], "F32")

            # 3. Tier 4.0 (XeBit4 Standard + GPTQ Hessian path check)
            hess_dir = root / "hessians"
            hess_dir.mkdir(parents=True)
            x_cal = torch.randn(64, 128, dtype=torch.float32)
            torch.save(x_cal.T @ x_cal, str(hess_dir / "model.language_model.layers.0.mlp.gate_proj.pt"))

            dst_40 = root / "out_40"
            rc = qtool.main(
                [
                    "--src",
                    str(src),
                    "--dst",
                    str(dst_40),
                    "--tier",
                    "4.0",
                    "--device",
                    "cpu",
                    "--hessian-dir",
                    str(hess_dir),
                    "--no-mtp",
                ]
            )
            self.assertEqual(rc, 0)
            summary_40 = qtool.verify_converted_checkpoint(dst_40)
            self.assertEqual(summary_40["tier"], "XeBit4")
            self.assertEqual(summary_40["layout"], "xe2_dpas_native_v1")
            cfg_40 = json.loads((dst_40 / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("hadamard_block", cfg_40["quantization_config"])
            self.assertEqual(cfg_40["quantization_config"]["solver"], "gptq_cholesky_g16")
            self.assertEqual(cfg_40["text_config"]["mtp_num_hidden_layers"], 0)

            # 4. Calibration JSONL generator
            cal_jsonl = root / "o11y_cal.jsonl"
            self.assertEqual(qtool.main(["--build-o11y-calibration-jsonl", str(cal_jsonl)]), 0)
            self.assertEqual(len(cal_jsonl.read_text(encoding="utf-8").splitlines()), 128)

            # 5. DFlash-2 XeBit4 + compact target lm_head converter (tools/quantize_o11y_dflash2_xebit4.py)
            import quantize_o11y_dflash2_xebit4 as qdf2
            from safetensors.torch import save_file

            df_src = root / "df_src"
            df_dst = root / "df_dst"
            df_src.mkdir()
            h_dim, i_dim, v_dim = 128, 256, 512
            (df_src / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["DFlash2DraftModel"],
                        "hidden_size": h_dim,
                        "intermediate_size": i_dim,
                        "num_hidden_layers": 1,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 1,
                        "head_dim": 128,
                        "vocab_size": v_dim,
                        "num_target_layers": 2,
                        "rms_norm_eps": 1e-6,
                        "rope_parameters": {"rope_theta": 10000000},
                        "dflash_config": {
                            "block_size": 8,
                            "conv_group_size": 16,
                            "conv_kernel_size": 2,
                            "mask_token_id": 1,
                            "selector_rank": 256,
                            "selector_top_k": 16,
                            "target_layer_ids": [0, 1],
                        },
                    }
                ),
                encoding="utf-8",
            )
            save_file(
                {
                    "fc.weight": torch.randn(h_dim, 2 * h_dim, dtype=torch.bfloat16),
                    "hidden_norm.weight": torch.ones(h_dim, dtype=torch.bfloat16),
                    "norm.weight": torch.ones(h_dim, dtype=torch.bfloat16),
                    "candidate_selector.hidden_projection.weight": torch.randn(256, h_dim, dtype=torch.bfloat16),
                    "candidate_selector.predecessor_codebook": torch.randn(v_dim, 256, dtype=torch.bfloat16),
                    "candidate_selector.successor_codebook": torch.randn(v_dim, 256, dtype=torch.bfloat16),
                    "layers.0.input_layernorm.weight": torch.ones(h_dim, dtype=torch.bfloat16),
                    "layers.0.post_attention_layernorm.weight": torch.ones(h_dim, dtype=torch.bfloat16),
                    "layers.0.self_attn.q_norm.weight": torch.ones(128, dtype=torch.bfloat16),
                    "layers.0.self_attn.k_norm.weight": torch.ones(128, dtype=torch.bfloat16),
                    "layers.0.attention_conv.base_kernel": torch.randn(2, 2, h_dim, dtype=torch.bfloat16),
                    "layers.0.mlp_conv.base_kernel": torch.randn(2, 2, h_dim, dtype=torch.bfloat16),
                    "layers.0.attention_conv.kernel_projection.weight": torch.randn(32, h_dim, dtype=torch.bfloat16),
                    "layers.0.mlp_conv.kernel_projection.weight": torch.randn(32, h_dim, dtype=torch.bfloat16),
                    "layers.0.self_attn.q_proj.weight": torch.randn(256, h_dim, dtype=torch.bfloat16),
                    "layers.0.self_attn.k_proj.weight": torch.randn(128, h_dim, dtype=torch.bfloat16),
                    "layers.0.self_attn.v_proj.weight": torch.randn(128, h_dim, dtype=torch.bfloat16),
                    "layers.0.self_attn.o_proj.weight": torch.randn(h_dim, 256, dtype=torch.bfloat16),
                    "layers.0.mlp.gate_proj.weight": torch.randn(i_dim, h_dim, dtype=torch.bfloat16),
                    "layers.0.mlp.up_proj.weight": torch.randn(i_dim, h_dim, dtype=torch.bfloat16),
                    "layers.0.mlp.down_proj.weight": torch.randn(h_dim, i_dim, dtype=torch.bfloat16),
                },
                str(df_src / "model.safetensors"),
            )
            # A target whose tokenizer, special tokens and output head agree (the XeBit8.6 fixture above has only
            # 160 vocabulary rows, fewer than the smallest compact head).
            df_target = root / "df_target"
            df_target.mkdir()
            (df_target / "tokenizer.json").write_text(
                json.dumps(
                    {
                        "model": {"type": "BPE", "vocab": {f"tok{i}": i for i in range(v_dim)}, "merges": []},
                        "added_tokens": [
                            {"id": v_dim, "content": "<|endoftext|>", "special": True},
                            {"id": v_dim + 1, "content": "<|im_end|>", "special": True},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (df_target / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}), encoding="utf-8"
            )
            (df_target / "config.json").write_text(
                json.dumps({"hidden_size": h_dim, "tie_word_embeddings": False}), encoding="utf-8"
            )
            save_file({"lm_head.weight": torch.randn(v_dim + 2, h_dim, dtype=torch.bfloat16)}, str(df_target / "model.safetensors"))
            args = ["--drafter-src", str(df_src), "--target-model", str(df_target), "--compact-vocab", "256"]
            with self.assertRaises(RuntimeError):  # never write into a source directory
                qdf2.main(args + ["--dst", str(df_src)])
            self.assertEqual(qdf2.main(args + ["--dst", str(df_dst)]), 0)
            df_hdr = _read_file_header(df_dst / "model.safetensors")
            self.assertEqual(df_hdr["layers.0.self_attn.q_proj.q_pack"]["dtype"], "I32")
            self.assertEqual(df_hdr["layers.0.self_attn.q_proj.u_pack"]["dtype"], "I16")
            head = df_dst / "o11y_c_lmhead_256.safetensors"  # exact row count below 1024 (no "_0k")
            head_hdr = _read_file_header(head)
            self.assertEqual(head_hdr["lm_head.id_map"]["dtype"], "I64")
            self.assertEqual(head_hdr["lm_head.u_pack"]["dtype"], "I16")
            manifest = json.loads((df_dst / "tensor_sha256_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("lm_head.q_pack", manifest["tensors"])  # the compact head is covered
            self.assertEqual(set(manifest["files"]), {"model.safetensors", head.name})

            # A NaN weight must fail the SQNR gate instead of passing as 99 dB.
            nan_w = torch.randn(32, 128, dtype=torch.bfloat16)
            nan_w[0, 0] = float("nan")
            with self.assertRaises(AssertionError):
                qdf2.quantize_matrix_xebit4(nan_w, torch.device("cpu"), "nan_test")
            with self.assertRaises(AssertionError):
                qtool.checked_sqnr_db(nan_w.float(), torch.zeros(32, 128), "nan_test")
            self.assertEqual(qtool.checked_sqnr_db(torch.zeros(16, 16), torch.zeros(16, 16), "zeros"), 99.0)
            # A zero matrix reconstructed as non-zero is an error, not a perfect score.
            with self.assertRaises(AssertionError):
                qtool.checked_sqnr_db(torch.zeros(16, 16), torch.ones(16, 16), "zeros_wrong")


if __name__ == "__main__":
    unittest.main()
