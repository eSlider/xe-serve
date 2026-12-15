#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Multi-tier XeBit converter for grafanalabs/o11y-1-flash (BF16 -> XeBit8.6 / XeBit5.8 / XeBit4).

Converts the merged BF16 Qwen3.5/Qwen3.8 hybrid checkpoint (48 Gated-DeltaNet linear-attention layers +
16 gated full-attention layers + embedded MTP speculative head) into a fail-closed xe-serve checkpoint
for Intel Arc Pro B70 / Xe2 GPUs.

Supported quality tiers (--tier):
  8.6 (aliases: max, xebit8.6, int8)  [DEFAULT]
      All 64 layers' attention, GDN and MLP linear projections in 8-bit Hadamard-128 W8A16/W8A8
      (int8_had128: .i8_weight I8 [N, K] + .i8_scale F32 [N]); every module must pass a 34 dB SQNR gate.

  5.8 (aliases: ultra, xebit5.8, mixed)
      LoRA-aware hybrid tier: the fine-tuned projections (all 64 layers' self_attn and linear_attn
      projections) in 8-bit int8_had128, the frozen MLP projections (gate_proj, up_proj, down_proj)
      in 4-bit XeBit4 (Hadamard-128 + group-16 dual scale).

  4.0 (aliases: 4, standard, xebit4)
      All 64 layers' linear projections in 4-bit XeBit4 (xe2_dpas_native_v1 / hf_int4_g16/2); every
      module must pass a 14 dB SQNR gate.

  Memory use depends on --tp, --max-seq and --kv-quant; docs/O11Y-FLASH-2xB70-GUIDE.md lists measured
  and estimated figures for 2x Arc Pro B70 (--tp 2).

Safety & verification guarantees:
  - Bit-exact MT19937 Hadamard-128 sign generation matching src/hadamard_signs.hpp (had_seed=101),
    verified via sign_sha256_by_k in config.json.
  - Mandatory pack -> unpack / unrotate mathematical round-trip gate on every quantized matrix before
    any shard is committed.
  - Atomic .partial -> .safetensors shard commits with resumable progress tracking and disk readback
    per-tensor SHA-256 manifest (tensor_sha256_manifest.json) compatible with:
      ./build/xe-serve inspect <dst> --verify-sha256
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:
    fcntl = None  # Windows portability

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

DEFAULT_HF_REPO = "grafanalabs/o11y-1-flash"
DEFAULT_HF_REVISION = "fa9d1604b16a9f6bbbca0604132d75925a3a186c"

HAD_SEED = 101
HAD_BLOCK = 128
GROUP_SIZE = 16

ATTN_GDN_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.in_proj_a.weight",
    ".linear_attn.in_proj_b.weight",
    ".linear_attn.out_proj.weight",
)

MLP_SUFFIXES = (
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

ALL_LINEAR_SUFFIXES = ATTN_GDN_SUFFIXES + MLP_SUFFIXES

VISION_PREFIXES = (
    "model.visual.",
    "visual.",
    "model.vision_tower.",
    "model.embed_vision.",
)

MTP_PREFIXES = (
    "mtp.",
    "model.mtp.",
)

AUX_FILES_TO_COPY = (
    "LICENSE",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


@dataclass(frozen=True)
class TierSpec:
    canonical: str      # "8.6" | "5.8" | "4.0"
    tier_name: str      # "XeBit8.6" | "XeBit5.8" | "XeBit4"
    quant_method: str   # "xebit" | "hf_int4_g16"
    format_version: str # "int8_had128/1" | "xebit_mixed/2" | "hf_int4_g16/2"
    layout: str         # "int8_had128_v1" | "xebit_mixed_v1" | "xe2_dpas_native_v1"
    attn_gdn_bits: int  # 8 or 4
    mlp_bits: int       # 8 or 4
    top_group_size: int # 0 for pure int8_had128_v1, 16 otherwise


TIER_MAP: dict[str, TierSpec] = {}
for _aliases, _spec in (
    (
        ("8.6", "8.8", "max", "xebit8.6", "xebit8.8", "xebit86", "int8", "int8_had128"),
        TierSpec(
            canonical="8.6",
            tier_name="XeBit8.6",
            quant_method="xebit",
            format_version="int8_had128/1",
            layout="int8_had128_v1",
            attn_gdn_bits=8,
            mlp_bits=8,
            top_group_size=0,
        ),
    ),
    (
        ("5.8", "6.4", "ultra", "xebit5.8", "xebit6.4", "xebit58", "mixed"),
        TierSpec(
            canonical="5.8",
            tier_name="XeBit5.8",
            quant_method="xebit",
            format_version="xebit_mixed/2",
            layout="xebit_mixed_v1",
            attn_gdn_bits=8,
            mlp_bits=4,
            top_group_size=16,
        ),
    ),
    (
        ("4.0", "4", "standard", "xebit4", "int4"),
        TierSpec(
            canonical="4.0",
            tier_name="XeBit4",
            quant_method="hf_int4_g16",
            format_version="hf_int4_g16/2",
            layout="xe2_dpas_native_v1",
            attn_gdn_bits=4,
            mlp_bits=4,
            top_group_size=16,
        ),
    ),
):
    for _a in _aliases:
        TIER_MAP[_a] = _spec


def resolve_tier(raw: str) -> TierSpec:
    key = raw.strip().lower()
    if key not in TIER_MAP:
        raise ValueError(f"Unsupported --tier '{raw}'. Choose from: 8.6 (max), 5.8 (ultra), 4.0 (xebit4).")
    return TIER_MAP[key]


# ---------------------------------------------------------------------------
# Bit-exact MT19937 Hadamard-128 sign generator (matches src/hadamard_signs.hpp)
# ---------------------------------------------------------------------------
_SIGN_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def signs_for_k(k: int, seed: int = HAD_SEED) -> torch.Tensor:
    if k <= 0 or (k % 64) != 0:
        raise ValueError(f"Hadamard dimension K={k} must be positive and divisible by 64")
    ck = (int(k), int(seed))
    if ck in _SIGN_CACHE:
        return _SIGN_CACHE[ck]
    s = (int(seed) * 100003 + int(k)) & 0xFFFFFFFF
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
    t = torch.from_numpy(out)
    _SIGN_CACHE[ck] = t
    return t


def sign_sha256_for_k(k: int, seed: int = HAD_SEED) -> str:
    return hashlib.sha256(signs_for_k(k, seed).numpy().tobytes()).hexdigest()


_HAD_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def make_hadamard(dev: torch.device, bs: int = HAD_BLOCK) -> torch.Tensor:
    key = (str(dev), bs)
    if key not in _HAD_CACHE:
        h = torch.tensor([[1.0]], device=dev, dtype=torch.float32)
        while h.shape[0] < bs:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _HAD_CACHE[key] = h / math.sqrt(float(bs))
    return _HAD_CACHE[key]


@torch.no_grad()
def rotate_had128(w: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Applies block-diagonal Sylvester Hadamard-128 after deterministic +/-1 sign flip: (w * s) @ H_128."""
    k = w.shape[-1]
    if (k % HAD_BLOCK) != 0 or k != signs.numel():
        raise ValueError(f"rotate_had128 requires K ({k}) % {HAD_BLOCK} == 0 and signs.numel() == K")
    xs = w.float() * signs.to(device=w.device, dtype=torch.float32)
    return (xs.reshape(-1, HAD_BLOCK) @ make_hadamard(w.device, HAD_BLOCK)).reshape(xs.shape)


@torch.no_grad()
def unrotate_had128(w_rot: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Exact inverse of rotate_had128: (w_rot @ H_128) * s."""
    un = (w_rot.float().reshape(-1, HAD_BLOCK) @ make_hadamard(w_rot.device, HAD_BLOCK)).reshape(w_rot.shape)
    return un * signs.to(device=w_rot.device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 8-bit int8_had128 solver + verification gate
# ---------------------------------------------------------------------------
@torch.no_grad()
def solve_int8_had128(w_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantizes rotated [N, K] FP32 weights to int8_had128 (.i8_weight I8 [N, K], .i8_scale F32 [N]).

    Each row keeps the lowest-MSE scale of four clipping ratios (0.965 to 1.0 of row_amax / 127) on
    [-127, 127]; scales are finite and non-negative. Quality is gated afterwards by verify_int8_had128.
    """
    if w_rot.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(w_rot.shape)}")
    n, k = w_rot.shape
    if n < 16 or (n % 16) != 0 or (k % HAD_BLOCK) != 0:
        raise ValueError(f"int8_had128 requires N>=16, N%16==0, K%128==0; got [{n}, {k}]")
    if not torch.isfinite(w_rot).all():
        raise ValueError("Non-finite values found in rotated weights before int8_had128 solve")

    dev = w_rot.device
    row_amax = w_rot.abs().amax(dim=1)
    nonzero = row_amax > 0.0
    ratios = (0.965, 0.980, 0.992, 1.000)

    best_err = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)
    best_scale = torch.zeros((n,), device=dev, dtype=torch.float32)
    best_q = torch.zeros((n, k), device=dev, dtype=torch.int8)

    for r in ratios:
        sc = torch.where(nonzero, (row_amax * r) / 127.0, torch.zeros_like(row_amax))
        inv_sc = torch.where(sc > 0.0, 1.0 / sc.clamp_min(1e-30), torch.zeros_like(sc))
        q_f = torch.clamp(torch.round(w_rot * inv_sc[:, None]), -127.0, 127.0)
        rec = q_f * sc[:, None]
        err = (w_rot - rec).pow(2).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, sc, best_scale)
        best_q = torch.where(better[:, None], q_f.to(torch.int8), best_q)

    w_rec_rot = best_q.float() * best_scale[:, None]
    return best_q.cpu().contiguous(), best_scale.cpu().contiguous(), w_rec_rot


@torch.no_grad()
def verify_int8_had128(
    i8_weight: torch.Tensor,
    i8_scale: torch.Tensor,
    w_orig: torch.Tensor,
    signs: torch.Tensor,
    min_sqnr_db: float = 34.0,
) -> float:
    if i8_weight.dtype != torch.int8 or i8_scale.dtype != torch.float32:
        raise AssertionError(f"Bad int8_had128 dtypes: {i8_weight.dtype} / {i8_scale.dtype}")
    if i8_weight.ndim != 2 or i8_scale.ndim != 1 or i8_weight.shape[0] != i8_scale.shape[0]:
        raise AssertionError(f"Bad int8_had128 shapes: {tuple(i8_weight.shape)} / {tuple(i8_scale.shape)}")
    if not torch.isfinite(i8_scale).all() or bool((i8_scale < 0).any().item()):
        raise AssertionError("Non-finite or negative i8_scale detected")

    dev = w_orig.device
    w_rot_rec = i8_weight.to(dev, dtype=torch.float32) * i8_scale.to(dev, dtype=torch.float32)[:, None]
    w_unrot = unrotate_had128(w_rot_rec, signs)
    sqnr = checked_sqnr_db(w_orig, w_unrot, "int8_had128 module")
    if sqnr < min_sqnr_db:
        raise AssertionError(f"int8_had128 SQNR gate failed: {sqnr:.2f} dB < {min_sqnr_db:.2f} dB")
    return sqnr


# ---------------------------------------------------------------------------
# 4-bit XeBit4 (Group-16 dual-scale) RTN / GPTQ solver + Xe2 DPAS packing
# ---------------------------------------------------------------------------
DAMPING_BY_KIND = {
    "attn_gdn": 0.05,
    "gate_up": 0.10,
    "down": 0.35,
}


@torch.no_grad()
def rtn_g16_solve_4bit(w_rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, k = w_rot.shape
    if n < 16 or (n % 16) != 0 or (k % 64) != 0:
        raise ValueError(f"XeBit4 requires N>=16, N%16==0, K%64==0; got [{n}, {k}]")
    ng = k // GROUP_SIZE
    wg = w_rot.reshape(n, ng, GROUP_SIZE)
    row_amax = wg.abs().amax(dim=(1, 2)).clamp_min(1e-12)
    dev = w_rot.device
    u_grid = torch.arange(1, 17, device=dev, dtype=torch.float32)
    ratios = (0.76, 0.82, 0.88, 0.94, 1.00, 1.06)

    best_err = torch.full((n,), 1e30, device=dev, dtype=torch.float32)
    best_d = torch.zeros(n, device=dev, dtype=torch.float32)
    best_q = torch.zeros((n, k), device=dev, dtype=torch.uint8)
    best_u = torch.zeros((n, ng), device=dev, dtype=torch.uint8)
    chunk_n = 256 if k >= 8192 else 512

    for r in ratios:
        dc = (row_amax * r) / 112.0
        re = torch.zeros(n, device=dev, dtype=torch.float32)
        qc = torch.empty((n, k), device=dev, dtype=torch.uint8)
        uc = torch.empty((n, ng), device=dev, dtype=torch.uint8)
        for s0 in range(0, n, chunk_n):
            s1 = min(n, s0 + chunk_n)
            wsub = wg[s0:s1]
            step = (dc[s0:s1, None, None, None] * u_grid[None, None, :, None]).clamp_min(1e-18)
            q_try = torch.clamp(torch.round(wsub[:, :, None, :] / step), -8.0, 7.0)
            rec = q_try * step
            err = (wsub[:, :, None, :] - rec).pow(2).sum(dim=-1)
            best_uidx = err.argmin(dim=-1)
            re[s0:s1] = err.gather(-1, best_uidx.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            uc[s0:s1] = best_uidx.to(torch.uint8)
            q_pick = q_try.gather(2, best_uidx[:, :, None, None].expand(-1, -1, 1, GROUP_SIZE)).squeeze(2)
            qc[s0:s1] = (q_pick + 8.0).to(torch.uint8).reshape(s1 - s0, k)
        better = re < best_err
        best_err = torch.where(better, re, best_err)
        best_d = torch.where(better, dc, best_d)
        best_q = torch.where(better[:, None], qc, best_q)
        best_u = torch.where(better[:, None], uc, best_u)

    return best_d, best_q, best_u


@torch.no_grad()
def gptq_g16_solve_4bit(
    w_rot: torch.Tensor,
    h_rot: torch.Tensor,
    damping_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-16 Cholesky GPTQ error-feedback solver in rotated Hadamard-128 coordinates."""
    n, k = w_rot.shape
    ng = k // GROUP_SIZE
    dev = w_rot.device
    h = h_rot.to(device=dev, dtype=torch.float64)
    h = 0.5 * (h + h.T)
    diag_mean = float(torch.diagonal(h).mean().clamp_min(1e-12).item())
    damp = damping_ratio * diag_mean
    idx = torch.arange(k, device=dev)
    h[idx, idx] += damp
    chol = torch.linalg.cholesky(h)
    h_inv = torch.cholesky_inverse(chol)
    h_inv_u = torch.linalg.cholesky(h_inv, upper=True).to(torch.float32)

    w = w_rot.clone().float()
    d_row, _, _ = rtn_g16_solve_4bit(w)
    d_row = d_row.clamp_min(1e-18)
    u_grid = torch.arange(1, 17, device=dev, dtype=torch.float32)
    q_out = torch.empty((n, k), device=dev, dtype=torch.uint8)
    u_out = torch.empty((n, ng), device=dev, dtype=torch.uint8)

    block_cols = 128
    for b0 in range(0, k, block_cols):
        b1 = min(k, b0 + block_cols)
        w_blk = w[:, b0:b1].clone()
        err_blk = torch.zeros((n, b1 - b0), device=dev, dtype=torch.float32)
        h_blk = h_inv_u[b0:b1, b0:b1]

        for g_off in range(0, b1 - b0, GROUP_SIZE):
            c0 = g_off
            c1 = g_off + GROUP_SIZE
            g_idx = (b0 + g_off) // GROUP_SIZE
            wg = w_blk[:, c0:c1]
            step = (d_row[:, None, None] * u_grid[None, :, None]).clamp_min(1e-18)
            q_try = torch.clamp(torch.round(wg[:, None, :] / step), -8.0, 7.0)
            rec = q_try * step
            g_err = (wg[:, None, :] - rec).pow(2).sum(dim=-1)
            uidx = g_err.argmin(dim=-1)
            u_out[:, g_idx] = uidx.to(torch.uint8)

            chosen_step = (d_row * (uidx.float() + 1.0)).clamp_min(1e-18)
            for j in range(c0, c1):
                col_w = w_blk[:, j]
                qj = torch.clamp(torch.round(col_w / chosen_step), -8.0, 7.0)
                rec_j = qj * chosen_step
                q_out[:, b0 + j] = (qj + 8.0).to(torch.uint8)
                d_diag = h_blk[j, j].clamp_min(1e-12)
                delta = (col_w - rec_j) / d_diag
                err_blk[:, j] = delta
                if j + 1 < b1 - b0:
                    w_blk[:, j + 1 :] -= delta[:, None] * h_blk[j, j + 1 :][None, :]

        if b1 < k:
            w[:, b1:] -= err_blk @ h_inv_u[b0:b1, b1:]

    return d_row, q_out, u_out


def load_rust_rtn(path: Path, threads: int, opencl_device: int | None = None):
    library = ctypes.CDLL(str(path.resolve()))
    if opencl_device is None:
        solve_native = library.xe_gemma4_rtn_g16
        solve_native.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 3
        solve_native.restype = None

        def run(*args):
            solve_native(*args, threads)
    else:
        initialize = library.xe_gemma4_rtn_opencl_init
        initialize.argtypes = [ctypes.c_size_t]
        initialize.restype = ctypes.c_void_p
        free = library.xe_gemma4_rtn_opencl_free
        free.argtypes = [ctypes.c_void_p]
        free.restype = None
        solve_native = library.xe_gemma4_rtn_opencl_solve
        solve_native.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_size_t, ctypes.c_uint32]
        solve_native.restype = ctypes.c_int
        context = initialize(opencl_device)
        if not context:
            raise RuntimeError(f"Could not initialize Rust RTN on OpenCL GPU {opencl_device}")

        def run(*args):
            if solve_native(context, *args):
                raise RuntimeError("Rust OpenCL RTN solve failed")

        weakref.finalize(run, free, context)

    def solve(w_rot: torch.Tensor):
        n, k = w_rot.shape
        w_cpu = w_rot.detach().to(device="cpu", dtype=torch.float32).contiguous()
        d_row = torch.zeros(n, dtype=torch.float32, device="cpu")
        quants = torch.zeros((n, k), dtype=torch.uint8, device="cpu")
        scales = torch.zeros((n, k // GROUP_SIZE), dtype=torch.uint8, device="cpu")
        run(w_cpu.data_ptr(), d_row.data_ptr(), quants.data_ptr(), scales.data_ptr(), n, k)
        return d_row, quants, scales

    return solve


@torch.no_grad()
def pack_xebit4(q_plus8: torch.Tensor, u_minus1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs Group-16 4-bit weights into Xe2 DPAS native layout.

    IMPORTANT: Qwen3HybridEngine (src/qwen3_hybrid_model.cpp) checks:
      - .q_pack : I32 [K / 8, N]
      - .u_pack : I16 [K / 64, N]  (signed int16 safetensors dtype "I16", NOT "U16")
    """
    n, k = q_plus8.shape
    dev = q_plus8.device
    qb = q_plus8.to(torch.int64).reshape(n, k // 8, 8)
    bytes4 = (qb[:, :, 0:4] & 0xF) | ((qb[:, :, 4:8] & 0xF) << 4)
    shifts = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64).view(1, 1, 4)
    q_pack = (bytes4 << shifts).sum(dim=-1).to(torch.uint32).view(torch.int32).permute(1, 0).contiguous()

    ub = u_minus1.to(torch.int32).reshape(n, k // 64, 4)
    su = (4 * torch.arange(4, device=dev, dtype=torch.int32)).view(1, 1, 4)
    u_pack = (ub << su).sum(dim=-1).to(torch.uint16).view(torch.int16).permute(1, 0).contiguous()
    return q_pack.cpu(), u_pack.cpu()


@torch.no_grad()
def verify_xebit4_pack(
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    w_rec_rot: torch.Tensor,
) -> float:
    if q_pack.dtype != torch.int32 or u_pack.dtype != torch.int16 or d_row.dtype != torch.float32:
        raise AssertionError(f"Bad XeBit4 dtypes: {q_pack.dtype}, {u_pack.dtype}, {d_row.dtype}")
    k8, n = q_pack.shape
    k = k8 * 8
    dev = q_pack.device
    qw = (q_pack.to(torch.int64) & 0xFFFFFFFF).permute(1, 0)
    shifts = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64).view(1, 1, 4)
    by = (qw.unsqueeze(-1) >> shifts) & 0xFF
    q = torch.cat([(by & 0xF) - 8, ((by >> 4) & 0xF) - 8], dim=-1).reshape(n, k // 16, 16)
    uw = (u_pack.view(torch.uint16).to(torch.int32) & 0xFFFF).permute(1, 0)
    su = (4 * torch.arange(4, device=dev, dtype=torch.int32)).view(1, 1, 4)
    u = (((uw.unsqueeze(-1) >> su) & 0xF) + 1).reshape(n, k // 16, 1)
    chk = (q * u).reshape(n, k).float() * d_row.to(dev)[:, None]
    drift = float((chk - w_rec_rot.to(dev)).abs().max().item())
    if not math.isfinite(drift) or drift > 1e-4:
        raise AssertionError(f"XeBit4 pack/unpack round-trip drift {drift:.3e} > 1e-4")
    return drift


# ---------------------------------------------------------------------------
# File / SHA-256 / Safetensors readback helpers
# ---------------------------------------------------------------------------
def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu:0")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    return torch.device(name)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def verify_source_sha256sums(src: Path) -> int:
    sums_file = src / "SHA256SUMS"
    if not sums_file.is_file():
        return 0
    checked = 0
    for raw_line in sums_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        want_sha = parts[0].strip().lower()
        rel_name = parts[1].strip().lstrip("*./")
        target = src / rel_name
        if not target.is_file():
            continue
        got_sha = file_sha256(target)
        if got_sha != want_sha:
            raise RuntimeError(
                f"Source SHA256SUMS mismatch on {rel_name}: got {got_sha}, expected {want_sha}"
            )
        checked += 1
    return checked


def checked_sqnr_db(w_ref: torch.Tensor, w_rec: torch.Tensor, name: str) -> float:
    """SQNR of a reconstruction in dB. Non-finite inputs or sums raise: a NaN must never pass a gate as 99 dB."""
    if not torch.isfinite(w_ref).all() or not torch.isfinite(w_rec).all():
        raise AssertionError(f"Non-finite weights or reconstruction in {name}")
    ref = w_ref.float()
    sig = float(ref.pow(2).sum().item())
    noise = float((ref - w_rec.float().to(ref.device)).pow(2).sum().item())
    if not (math.isfinite(sig) and math.isfinite(noise)):
        raise AssertionError(f"Non-finite SQNR sums in {name}")
    if sig <= 1e-20:
        if noise > 1e-20:
            raise AssertionError(f"All-zero {name} reconstructed with error {noise:.3e}")
        return 99.0  # an all-zero matrix reconstructed exactly
    return 10.0 * math.log10(sig / max(noise, 1e-30))


def atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".partial")
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def readback_shard_tensor_sha256(shard_path: Path) -> dict[str, str]:
    """Reads back a written .safetensors shard from disk and computes raw payload SHA-256 per tensor.

    Matches src/checkpoint_inspect.cpp::verify_manifest() byte for byte.
    """
    out: dict[str, str] = {}
    with shard_path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise RuntimeError(f"Truncated safetensors header in {shard_path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise RuntimeError(f"Truncated safetensors JSON header in {shard_path}")
        header = json.loads(hdr_raw.decode("utf-8"))
        data_base = 8 + hdr_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            nbytes = int(end) - int(begin)
            if nbytes < 0:
                raise RuntimeError(f"Negative tensor span for {name} in {shard_path}")
            f.seek(data_base + int(begin))
            h = hashlib.sha256()
            rem = nbytes
            while rem > 0:
                chunk = f.read(min(rem, 4 * 1024 * 1024))
                if not chunk:
                    raise RuntimeError(f"Unexpected EOF reading tensor {name} in {shard_path}")
                h.update(chunk)
                rem -= len(chunk)
            out[name] = h.hexdigest()
    return out


def classify_tensor(
    name: str,
    tier: TierSpec,
    keep_mtp: bool,
    keep_vision: bool,
) -> tuple[str, int]:
    """Returns (action, bits):
      - ('drop', 0)     : strip unused vision / disabled MTP tensor
      - ('copy', 0)     : keep unquantized tensor (BF16, or F32 for A_log / dt_bias)
      - ('quantize', 8) : quantize linear .weight to int8_had128
      - ('quantize', 4) : quantize linear .weight to XeBit4
    """
    if name.startswith(VISION_PREFIXES):
        return ("copy", 0) if keep_vision else ("drop", 0)
    if name.startswith(MTP_PREFIXES):
        return ("copy", 0) if keep_mtp else ("drop", 0)

    is_decoder_layer = (
        name.startswith("model.language_model.layers.") or name.startswith("model.layers.")
    )
    if is_decoder_layer:
        if name.endswith(ATTN_GDN_SUFFIXES):
            return ("quantize", tier.attn_gdn_bits)
        if name.endswith(MLP_SUFFIXES):
            return ("quantize", tier.mlp_bits)

    return ("copy", 0)


def damping_for_tensor_name(name: str) -> float:
    if name.endswith(".mlp.down_proj.weight"):
        return DAMPING_BY_KIND["down"]
    if name.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight")):
        return DAMPING_BY_KIND["gate_up"]
    return DAMPING_BY_KIND["attn_gdn"]


def load_source_weight_map(src: Path) -> tuple[list[Path], dict[str, Path]]:
    index_path = src / "model.safetensors.index.json"
    single_path = src / "model.safetensors"
    if index_path.is_file():
        wm_raw = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wm_raw.values()))
        shards = [src / s for s in shard_names]
        weight_map = {k: src / v for k, v in wm_raw.items()}
    elif single_path.is_file():
        shards = [single_path]
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            weight_map = {k: single_path for k in f.keys()}
    else:
        raise FileNotFoundError(
            f"{src} contains neither model.safetensors.index.json nor model.safetensors"
        )
    missing = [p.name for p in shards if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{src} is missing shard(s): {', '.join(missing)}")
    return shards, weight_map


def hf_download_dir(src_arg: str, cache_dir: Path | None) -> Path:
    """Directory an hf:// source is downloaded into (known before the download starts)."""
    repo_id = src_arg[len("hf://") :].split("@", 1)[0]
    return (cache_dir if cache_dir else Path.cwd() / (repo_id.split("/")[-1] + "-bf16-src")).resolve()


def maybe_download_hf(src_arg: str, hf_revision: str, cache_dir: Path | None) -> tuple[Path, str, str]:
    if not src_arg.startswith("hf://"):
        p = Path(src_arg).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Source directory does not exist: {p}")
        return p, "local", "local"  # provenance of a local directory is unknown; do not claim the HF repo

    spec = src_arg[len("hf://") :]
    if "@" in spec:
        repo_id, rev = spec.split("@", 1)
    else:
        repo_id, rev = spec, hf_revision
    from huggingface_hub import snapshot_download

    local_dir = hf_download_dir(src_arg, cache_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching {repo_id}@{rev} -> {local_dir} ...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        revision=rev,
        local_dir=str(local_dir),
    )
    return local_dir.resolve(), repo_id, rev


# ---------------------------------------------------------------------------
# Optional synthetic O11y domain calibration corpus generator (for 4-bit GPTQ)
# ---------------------------------------------------------------------------
def write_o11y_calibration_corpus(out_jsonl: Path) -> None:
    """Writes a diverse observability domain corpus (PromQL, LogQL, TraceQL, Grafana Dashboard JSON, SRE RCA)."""
    samples = [
        "sum by (namespace, pod) (rate(http_requests_total{status=~\"5..\", job=\"checkout-api\"}[5m])) / sum by (namespace, pod) (rate(http_requests_total{job=\"checkout-api\"}[5m]))",
        "histogram_quantile(0.99, sum by (le, service) (rate(rpc_server_duration_seconds_bucket{cluster=\"prod-eu-west-1\"}[10m])))",
        "sum by (app) (count_over_time({namespace=\"payments\", container=\"envoy\"} |= \"upstream_reset_before_response_started\" | logfmt | duration_ms > 500 [15m]))",
        "{ resource.service.name = \"ingester\" && span.http.status_code >= 500 && duration > 250ms } | select(resource.k8s.pod.name, span.db.statement, duration)",
        "{\"schemaVersion\": 39, \"title\": \"Checkout SLO Overview\", \"templating\": {\"list\": [{\"name\": \"namespace\", \"type\": \"query\", \"query\": \"label_values(http_requests_total, namespace)\"}]}, \"annotations\": {\"list\": [{\"name\": \"Deploys\", \"enable\": true, \"expr\": \"{app=\\\"checkout\\\", event=~\\\"deploy|rollback\\\"}\"}]}, \"panels\": [{\"id\": 1, \"type\": \"timeseries\", \"title\": \"Error Ratio\", \"gridPos\": {\"h\": 8, \"w\": 12, \"x\": 0, \"y\": 0}, \"datasource\": {\"type\": \"prometheus\", \"uid\": \"prom-main\"}, \"targets\": [{\"refId\": \"A\", \"datasource\": {\"type\": \"prometheus\", \"uid\": \"prom-main\"}, \"expr\": \"sum(rate(http_requests_total{namespace=~\\\"${namespace:regex}\\\",status=~\\\"5..\\\"}[5m])) / sum(rate(http_requests_total{namespace=~\\\"${namespace:regex}\\\"}[5m]))\"}]}]}",
        "Root cause analysis: starting at 14:07 UTC, p99 write latency on Mimir ingester-zone-b spiked from 18 ms to 1.42 s following a 3.8x cardinality surge on metric kafka_consumer_partition_lag.",
    ]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for idx in range(128):
            rec = {"id": idx, "text": samples[idx % len(samples)]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[corpus] Wrote 128 observability calibration records to {out_jsonl}", flush=True)


# ---------------------------------------------------------------------------
# Checkpoint conversion pipeline
# ---------------------------------------------------------------------------
def build_output_config(
    src_cfg: dict[str, Any],
    tier: TierSpec,
    quantized_modules: dict[str, dict[str, Any]],
    needed_ks: set[int],
    keep_mtp: bool,
    keep_vision: bool,
    source_repo: str,
    source_revision: str,
    used_gptq: bool,
) -> dict[str, Any]:
    cfg = json.loads(json.dumps(src_cfg))
    cfg.pop("quantization_config", None)
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"].pop("quantization_config", None)
        if not keep_mtp and "mtp_num_hidden_layers" in cfg["text_config"]:
            cfg["text_config"]["mtp_num_hidden_layers"] = 0

    if not keep_vision:
        cfg["language_model_only"] = True
        cfg.pop("vision_config", None)

    tc = cfg.get("text_config", cfg)
    h = int(tc["hidden_size"])
    inter = int(tc["intermediate_size"])
    hq = int(tc["num_attention_heads"])
    hd = int(tc.get("head_dim", h // hq))
    hv = int(tc.get("linear_num_value_heads", hq))
    dv = int(tc.get("linear_value_head_dim", 128))
    needed_ks = set(needed_ks) | {h, inter, hq * hd, hv * dv, 2 * h}

    sign_sha = {str(k): sign_sha256_for_k(k, HAD_SEED) for k in sorted(needed_ks)}

    qcfg: dict[str, Any] = {
        "quant_method": tier.quant_method,
        "format_version": tier.format_version,
        "layout": tier.layout,
        "tier": tier.tier_name,
        "xebit_tier": tier.tier_name,
        "group_size": tier.top_group_size,
        "rotation": "Had128NoPerm",
        "had_block": HAD_BLOCK,
        "had_seed": HAD_SEED,
        "solver": "gptq_cholesky_g16" if (used_gptq and tier.mlp_bits == 4) else "mse_grid_rtn",
        "sign_sha256_by_k": sign_sha,
        "source_repo": source_repo,
        "source_revision": source_revision,
        "quantized_modules": dict(sorted(quantized_modules.items())),
    }
    if tier.attn_gdn_bits == tier.mlp_bits:
        qcfg["bits"] = tier.attn_gdn_bits
    if tier.attn_gdn_bits == 8 or tier.mlp_bits == 8:
        qcfg["int8"] = {
            "format": "int8_had128",
            "group_size": 0,
            "had_block": HAD_BLOCK,
            "had_seed": HAD_SEED,
        }
    cfg["quantization_config"] = qcfg
    return cfg


def convert_checkpoint(args: argparse.Namespace) -> None:
    t0 = time.time()
    tier = resolve_tier(args.tier)
    dev = resolve_device(args.device)
    dst = Path(args.dst).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
    src_dir = (
        hf_download_dir(args.src, cache_dir)
        if str(args.src).startswith("hf://")
        else Path(args.src).expanduser().resolve()
    )
    if src_dir == dst:
        raise SystemExit("error: --dst must differ from the source directory (the conversion would overwrite it)")
    dst.mkdir(parents=True, exist_ok=True)

    lock_file = None
    if fcntl is not None:
        lock_file = (dst / ".convert.lock").open("w")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"error: another conversion process holds {dst / '.convert.lock'}") from exc

    src, source_repo, source_rev = maybe_download_hf(args.src, args.hf_revision, cache_dir)
    if Path(src).resolve() == dst:
        raise SystemExit("error: --dst must differ from the source directory")

    if not args.skip_src_sha256:
        n_sha = verify_source_sha256sums(src)
        if n_sha > 0:
            print(f"[sha256] Verified {n_sha} source files against {src / 'SHA256SUMS'}", flush=True)

    src_cfg_path = src / "config.json"
    if not src_cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src}")
    src_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    model_type = src_cfg.get("model_type") or src_cfg.get("text_config", {}).get("model_type")
    if model_type not in ("qwen3_5", "qwen3_5_text"):
        raise ValueError(f"Expected model_type qwen3_5 or qwen3_5_text, got '{model_type}'")

    rust_rtn = None
    if args.rtn_lib:
        rust_rtn = load_rust_rtn(Path(args.rtn_lib), args.rtn_threads, args.rtn_opencl_device)

    hessian_dir = Path(args.hessian_dir).expanduser().resolve() if args.hessian_dir else None
    if hessian_dir and not hessian_dir.is_dir():
        raise FileNotFoundError(f"--hessian-dir does not exist: {hessian_dir}")

    shards, weight_map = load_source_weight_map(src)
    shard_to_keys: dict[Path, list[str]] = {s: [] for s in shards}
    for k_name in sorted(weight_map.keys()):
        shard_to_keys[weight_map[k_name]].append(k_name)

    max_shard_bytes = max(int(float(args.shard_max_gb) * (1024**3)), 16 * 1024 * 1024)
    progress_path = dst / ".quantize_progress.json"
    state: dict[str, Any] = {
        "tier": tier.tier_name,
        "completed_source_shards": [],
        "written_shards": [],
        "weight_map": {},
        "tensor_sha256": {},
        "quantized_modules": {},
        "needed_ks": [],
    }
    if progress_path.is_file() and not args.overwrite:
        loaded = json.loads(progress_path.read_text(encoding="utf-8"))
        if loaded.get("tier") == tier.tier_name:
            state = loaded
            print(
                f"[resume] Resuming {tier.tier_name}: "
                f"{len(state['completed_source_shards'])}/{len(shards)} source shards already committed",
                flush=True,
            )

    completed_src = set(state["completed_source_shards"])
    written_shards: list[str] = list(state["written_shards"])
    out_weight_map: dict[str, str] = dict(state["weight_map"])
    tensor_sha256: dict[str, str] = dict(state["tensor_sha256"])
    quantized_modules: dict[str, dict[str, Any]] = dict(state["quantized_modules"])
    needed_ks: set[int] = set(int(x) for x in state["needed_ks"])

    buf_tensors: dict[str, torch.Tensor] = {}
    buf_bytes = 0
    total_i8 = 0
    total_x4 = 0
    total_copied = 0
    total_dropped = 0
    sqnr_i8_list: list[float] = []
    sqnr_x4_list: list[float] = []
    used_gptq = False

    def flush_output_shard() -> None:
        nonlocal buf_tensors, buf_bytes
        if not buf_tensors:
            return
        shard_idx = len(written_shards) + 1
        tmp_name = f"tmp-shard-{shard_idx:05d}.safetensors"
        tmp_partial = dst / (tmp_name + ".partial")
        final_tmp = dst / tmp_name
        save_safetensors(buf_tensors, str(tmp_partial), metadata={"format": "pt"})
        os.replace(tmp_partial, final_tmp)
        shard_hashes = readback_shard_tensor_sha256(final_tmp)
        if set(shard_hashes.keys()) != set(buf_tensors.keys()):
            raise RuntimeError(f"Readback tensor key mismatch in {final_tmp}")
        for t_key, sha in shard_hashes.items():
            out_weight_map[t_key] = tmp_name
            tensor_sha256[t_key] = sha
        written_shards.append(tmp_name)
        buf_tensors = {}
        buf_bytes = 0

    print(
        f"[quantize] Source={src} | Dst={dst} | Tier={tier.tier_name} "
        f"(Attn/GDN={tier.attn_gdn_bits}-bit, MLP={tier.mlp_bits}-bit) | Device={dev}",
        flush=True,
    )

    for s_idx, shard_path in enumerate(shards, start=1):
        if shard_path.name in completed_src:
            continue
        keys = shard_to_keys[shard_path]
        t_shard = time.time()
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for name in keys:
                action, bits = classify_tensor(
                    name, tier, keep_mtp=not args.no_mtp, keep_vision=args.keep_vision
                )
                if action == "drop":
                    total_dropped += 1
                    continue

                tensor = f.get_tensor(name)
                if action == "copy":
                    if name.endswith((".A_log", ".dt_bias")) and tensor.dtype == torch.float32:
                        out_t = tensor.contiguous()
                    elif tensor.dtype == torch.bfloat16:
                        out_t = tensor.contiguous()
                    else:
                        out_t = tensor.to(torch.bfloat16).contiguous()
                    if not torch.isfinite(out_t.float()).all():
                        raise ValueError(f"Non-finite values in copied tensor {name}")
                    t_bytes = out_t.numel() * out_t.element_size()
                    if buf_bytes > 0 and buf_bytes + t_bytes > max_shard_bytes:
                        flush_output_shard()
                    buf_tensors[name] = out_t
                    buf_bytes += t_bytes
                    total_copied += 1
                    continue

                # Quantize linear .weight -> int8_had128 (8-bit) or XeBit4 (4-bit)
                if not name.endswith(".weight") or tensor.ndim != 2:
                    raise ValueError(f"Cannot quantize non-2D or non-.weight tensor {name}: {tuple(tensor.shape)}")
                pfx = name[: -len(".weight")]
                n_rows, k_cols = int(tensor.shape[0]), int(tensor.shape[1])
                needed_ks.add(k_cols)
                signs = signs_for_k(k_cols, HAD_SEED)
                w_dev = tensor.to(device=dev, dtype=torch.float32)
                w_rot = rotate_had128(w_dev, signs)

                if bits == 8:
                    i8_w, i8_s, _ = solve_int8_had128(w_rot)
                    sqnr = verify_int8_had128(i8_w, i8_s, w_dev, signs)
                    sqnr_i8_list.append(sqnr)
                    new_items = {
                        f"{pfx}.i8_weight": i8_w,
                        f"{pfx}.i8_scale": i8_s,
                    }
                    quantized_modules[pfx] = {
                        "bits": 8,
                        "group_size": 0,
                        "had_block": HAD_BLOCK,
                        "bias_corr": False,
                        "shape": [n_rows, k_cols],
                    }
                    total_i8 += 1
                elif bits == 4:
                    h_file = (hessian_dir / f"{pfx}.pt") if hessian_dir else None
                    if h_file and h_file.is_file():
                        h_raw = torch.load(str(h_file), map_location=dev, weights_only=True).float()
                        h_rot = rotate_had128(rotate_had128(h_raw, signs).T, signs).T
                        d_row, q_u8, u_u8 = gptq_g16_solve_4bit(
                            w_rot, h_rot, damping_for_tensor_name(name)
                        )
                        used_gptq = True
                    elif rust_rtn is not None:
                        d_row, q_u8, u_u8 = rust_rtn(w_rot)
                        d_row = d_row.to(dev)
                        q_u8 = q_u8.to(dev)
                        u_u8 = u_u8.to(dev)
                    else:
                        d_row, q_u8, u_u8 = rtn_g16_solve_4bit(w_rot)

                    w_rec_rot = (
                        (q_u8.float() - 8.0).reshape(n_rows, k_cols // 16, 16)
                        * (u_u8.float() + 1.0).unsqueeze(-1)
                    ).reshape(n_rows, k_cols) * d_row[:, None]
                    q_pack, u_pack = pack_xebit4(q_u8, u_u8)
                    d_cpu = d_row.detach().cpu().to(torch.float32).contiguous()
                    verify_xebit4_pack(q_pack, u_pack, d_cpu, w_rec_rot.cpu())

                    w_unrot = unrotate_had128(w_rec_rot, signs)
                    sqnr = checked_sqnr_db(w_dev, w_unrot, name)
                    if sqnr < 14.0:
                        raise AssertionError(f"XeBit4 SQNR gate failed on {name}: {sqnr:.2f} dB < 14.0 dB")
                    sqnr_x4_list.append(sqnr)

                    new_items = {
                        f"{pfx}.q_pack": q_pack,
                        f"{pfx}.u_pack": u_pack,
                        f"{pfx}.d_row": d_cpu,
                    }
                    quantized_modules[pfx] = {
                        "bits": 4,
                        "group_size": GROUP_SIZE,
                        "had_block": HAD_BLOCK,
                        "bias_corr": False,
                        "shape": [n_rows, k_cols],
                    }
                    total_x4 += 1
                else:
                    raise ValueError(f"Unsupported quantization bits={bits}")

                item_bytes = sum(t.numel() * t.element_size() for t in new_items.values())
                if buf_bytes > 0 and buf_bytes + item_bytes > max_shard_bytes:
                    flush_output_shard()
                buf_tensors.update(new_items)
                buf_bytes += item_bytes

        flush_output_shard()
        completed_src.add(shard_path.name)
        state = {
            "tier": tier.tier_name,
            "completed_source_shards": sorted(completed_src),
            "written_shards": written_shards,
            "weight_map": out_weight_map,
            "tensor_sha256": tensor_sha256,
            "quantized_modules": quantized_modules,
            "needed_ks": sorted(needed_ks),
        }
        atomic_write_json(progress_path, state)
        dt_s = time.time() - t_shard
        print(
            f"  [{s_idx:02d}/{len(shards):02d}] {shard_path.name} committed in {dt_s:.1f}s "
            f"(i8={total_i8}, xebit4={total_x4}, copied={total_copied}, dropped={total_dropped})",
            flush=True,
        )

    flush_output_shard()

    # Rename tmp-shard-NNNNN.safetensors -> model-NNNNN-of-MMMMM.safetensors
    num_out_shards = len(written_shards)
    if num_out_shards == 0:
        raise RuntimeError("No output shards were produced")
    rename_map: dict[str, str] = {}
    for idx, old_name in enumerate(written_shards, start=1):
        final_name = (
            "model.safetensors"
            if (num_out_shards == 1 and args.single_shard_if_one)
            else f"model-{idx:05d}-of-{num_out_shards:05d}.safetensors"
        )
        rename_map[old_name] = final_name
        old_p = dst / old_name
        new_p = dst / final_name
        if old_p.exists() and old_p != new_p:
            os.replace(old_p, new_p)

    final_weight_map = {k: rename_map.get(v, v) for k, v in sorted(out_weight_map.items())}
    total_size_bytes = sum((dst / fn).stat().st_size for fn in sorted(set(final_weight_map.values())))

    atomic_write_json(
        dst / "model.safetensors.index.json",
        {
            "metadata": {"total_size": total_size_bytes},
            "weight_map": final_weight_map,
        },
    )

    out_cfg = build_output_config(
        src_cfg=src_cfg,
        tier=tier,
        quantized_modules=quantized_modules,
        needed_ks=needed_ks,
        keep_mtp=not args.no_mtp,
        keep_vision=args.keep_vision,
        source_repo=source_repo,
        source_revision=source_rev,
        used_gptq=used_gptq,
    )
    atomic_write_json(dst / "config.json", out_cfg)

    atomic_write_json(
        dst / "tensor_sha256_manifest.json",
        {
            "format": "xe_tensor_sha256_v1",
            "tier": tier.tier_name,
            "num_tensors": len(tensor_sha256),
            "tensors": dict(sorted(tensor_sha256.items())),
        },
    )

    for aux in AUX_FILES_TO_COPY:
        if not args.keep_vision and aux in ("preprocessor_config.json", "video_preprocessor_config.json"):
            continue
        sp = src / aux
        if sp.is_file():
            shutil.copy2(sp, dst / aux)

    if progress_path.exists():
        progress_path.unlink()

    if lock_file is not None:
        lock_file.close()

    elapsed = time.time() - t0
    msg = [
        f"[done] {tier.tier_name} checkpoint ready at {dst} ({total_size_bytes / (1024**3):.2f} GiB across {num_out_shards} shard(s), {elapsed:.1f}s)"
    ]
    if sqnr_i8_list:
        msg.append(f"  int8_had128 modules : {len(sqnr_i8_list)} (mean SQNR = {sum(sqnr_i8_list)/len(sqnr_i8_list):.2f} dB)")
    if sqnr_x4_list:
        msg.append(f"  XeBit4 modules      : {len(sqnr_x4_list)} (mean SQNR = {sum(sqnr_x4_list)/len(sqnr_x4_list):.2f} dB)")
    print("\n".join(msg), flush=True)


# ---------------------------------------------------------------------------
# Standalone fail-closed checkpoint auditor (--verify-only <MODEL_DIR>)
# ---------------------------------------------------------------------------
def verify_converted_checkpoint(model_dir: Path) -> dict[str, Any]:
    model_dir = model_dir.expanduser().resolve()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if "quantization_config" not in cfg:
        raise RuntimeError("Missing quantization_config in config.json")
    qc = cfg["quantization_config"]
    seed = int(qc.get("had_seed", HAD_SEED))
    for k_str, want_sha in qc.get("sign_sha256_by_k", {}).items():
        got_sha = sign_sha256_for_k(int(k_str), seed)
        if got_sha != want_sha:
            raise RuntimeError(f"sign_sha256_by_k mismatch for K={k_str}: got {got_sha}, expected {want_sha}")

    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx["weight_map"]
    manifest = json.loads((model_dir / "tensor_sha256_manifest.json").read_text(encoding="utf-8"))
    m_tensors: dict[str, str] = manifest["tensors"]
    if int(manifest.get("num_tensors", -1)) != len(wm) or set(m_tensors.keys()) != set(wm.keys()):
        raise RuntimeError("tensor_sha256_manifest.json key set does not match model.safetensors.index.json")

    actual_hashes: dict[str, str] = {}
    dtype_by_tensor: dict[str, str] = {}
    shape_by_tensor: dict[str, list[int]] = {}
    for shard_name in sorted(set(wm.values())):
        sp = model_dir / shard_name
        actual_hashes.update(readback_shard_tensor_sha256(sp))
        with sp.open("rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                dtype_by_tensor[k] = meta["dtype"]
                shape_by_tensor[k] = [int(x) for x in meta["shape"]]

    for t_name, want_sha in m_tensors.items():
        if actual_hashes.get(t_name) != want_sha:
            raise RuntimeError(f"Tensor SHA-256 mismatch on {t_name}")

    qmods: dict[str, dict[str, Any]] = qc.get("quantized_modules", {})
    for mod_pfx, meta in qmods.items():
        bits = int(meta["bits"])
        n_rows, k_cols = int(meta["shape"][0]), int(meta["shape"][1])
        if bits == 8:
            w_key, s_key = f"{mod_pfx}.i8_weight", f"{mod_pfx}.i8_scale"
            if dtype_by_tensor.get(w_key) != "I8" or shape_by_tensor.get(w_key) != [n_rows, k_cols]:
                raise RuntimeError(f"Invalid {w_key}: dtype={dtype_by_tensor.get(w_key)} shape={shape_by_tensor.get(w_key)}")
            if dtype_by_tensor.get(s_key) != "F32" or shape_by_tensor.get(s_key) != [n_rows]:
                raise RuntimeError(f"Invalid {s_key}: dtype={dtype_by_tensor.get(s_key)} shape={shape_by_tensor.get(s_key)}")
        elif bits == 4:
            q_key, u_key, d_key = f"{mod_pfx}.q_pack", f"{mod_pfx}.u_pack", f"{mod_pfx}.d_row"
            if dtype_by_tensor.get(q_key) != "I32" or shape_by_tensor.get(q_key) != [k_cols // 8, n_rows]:
                raise RuntimeError(f"Invalid {q_key}: dtype={dtype_by_tensor.get(q_key)} shape={shape_by_tensor.get(q_key)}")
            if dtype_by_tensor.get(u_key) != "I16" or shape_by_tensor.get(u_key) != [k_cols // 64, n_rows]:
                raise RuntimeError(f"Invalid {u_key}: dtype={dtype_by_tensor.get(u_key)} shape={shape_by_tensor.get(u_key)}")
            if dtype_by_tensor.get(d_key) != "F32" or shape_by_tensor.get(d_key) != [n_rows]:
                raise RuntimeError(f"Invalid {d_key}: dtype={dtype_by_tensor.get(d_key)} shape={shape_by_tensor.get(d_key)}")
        else:
            raise RuntimeError(f"Unsupported bits={bits} in quantized_modules[{mod_pfx}]")

    summary = {
        "tier": qc.get("xebit_tier", qc.get("tier")),
        "layout": qc.get("layout"),
        "num_tensors": len(wm),
        "num_quantized_modules": len(qmods),
        "sha256_verified": True,
    }
    print(f"[verify] OK: {json.dumps(summary)}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert grafanalabs/o11y-1-flash (BF16) -> xe-serve XeBit8.6 / XeBit5.8 / XeBit4"
    )
    p.add_argument(
        "--src",
        type=str,
        default=None,
        help=f"Local BF16 checkpoint dir OR hf://{DEFAULT_HF_REPO}[@revision]",
    )
    p.add_argument("--dst", type=str, default=None, help="Output xe-serve checkpoint directory")
    p.add_argument(
        "--tier",
        type=str,
        default="8.6",
        help="Quality tier: 8.6 (max, default), 5.8 (ultra, LoRA-aware hybrid), or 4.0 (xebit4)",
    )
    p.add_argument(
        "--hf-revision",
        type=str,
        default=DEFAULT_HF_REVISION,
        help=f"Pinned Hugging Face revision when --src uses hf:// (default: {DEFAULT_HF_REVISION})",
    )
    p.add_argument("--cache-dir", type=str, default=None, help="Download cache dir for hf:// sources")
    p.add_argument("--device", type=str, default="auto", help="Compute device: auto, xpu:0, cuda:0, cpu")
    p.add_argument("--shard-max-gb", type=float, default=4.0, help="Target max output shard size in GiB")
    p.add_argument("--single-shard-if-one", action="store_true", help="Name single shard model.safetensors")
    p.add_argument("--no-mtp", action="store_true", help="Strip embedded MTP speculative decoding weights")
    p.add_argument("--keep-vision", action="store_true", help="Keep unused model.visual.* weights")
    p.add_argument("--skip-src-sha256", action="store_true", help="Skip SHA256SUMS check on source dir")
    p.add_argument("--overwrite", action="store_true", help="Ignore existing progress file and reconvert")
    p.add_argument("--rtn-lib", type=str, default=None, help="Optional native libgemma4_rtn.so for 4-bit tiers")
    p.add_argument("--rtn-threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--rtn-opencl-device", type=int, default=None)
    p.add_argument("--hessian-dir", type=str, default=None, help="Optional directory of <prefix>.pt Hessians for 4-bit GPTQ")
    p.add_argument(
        "--build-o11y-calibration-jsonl",
        type=str,
        default=None,
        help="Write a 128-sample observability domain calibration JSONL and exit",
    )
    p.add_argument(
        "--verify-only",
        type=str,
        default=None,
        help="Verify an already-converted checkpoint directory and exit",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.build_o11y_calibration_jsonl:
        write_o11y_calibration_corpus(Path(args.build_o11y_calibration_jsonl))
        return 0
    if args.verify_only:
        verify_converted_checkpoint(Path(args.verify_only))
        return 0
    if not args.src or not args.dst:
        raise SystemExit("error: --src and --dst are required (or use --verify-only / --build-o11y-calibration-jsonl)")
    convert_checkpoint(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
