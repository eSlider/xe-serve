#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Standalone Qwen4-35B-A3B XeBit4 / XeBit3 Quantizer (Hadamard-128 + Group-16 GPTQ/RTN).

Produces per-layer staged XeBit4 (`hf_int4_g16/1`) and XeBit3 (`xebit3_g16_v1`) packed
tensors from an upstream Hugging Face `Qwen/Qwen4-35B-A3B` BF16 checkpoint, and can
assemble a runnable base XeBit4 checkpoint ready for `tools/cut_xebit_tiers.py`.

Key algorithmic details:
  - Contiguous non-permuted blockwise Sylvester Hadamard-128 rotation (`had_block = 128`,
    deterministic MT19937 sign seed `had_seed * 100003 + K` with `had_seed = 101`, bit-exact
    with `src/hadamard_signs.hpp`).
  - Two-stage group-16 quantization (`d_row` FP32 row super-scale x 4-bit integer group
    multiplier `u in [1..16]` x signed 4-bit `q in [-8..7]` or 3-bit `q in [-4..3]`).
  - Native Xe2 DPAS bit-packed layouts (`q_pack` int32, `u_pack` uint16, `d_row` float32)
    with mandatory pack/unpack round-trip drift checks (`<= 1e-4`).
  - With `--corpus-pt`: full Hessian-calibrated GPTQ (exact `2n^3/3` reverse-Cholesky +
    triangular solve, overlapped CPU Cholesky / device GPTQ, stacked 4-bit + 3-bit expert
    solve, per-expert RTN fallback when GPTQ loss does not improve).
  - With `--rtn-only`: calibration-free Hadamard-128 + group-16 RTN (no calibration corpus
    required).
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

HAD_SEED = 101
HAD_BLOCK = 128
GROUP_SIZE = 16
SHARD_LIMIT_BYTES = 4_200_000_000

_HAD_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_EYE_CACHE: dict[int, torch.Tensor] = {}


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu:0")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    return torch.device(spec)


# ---------------------------------------------------------------------------
# Deterministic MT19937 Hadamard-128 rotation (bit-exact with src/hadamard_signs.hpp)
# ---------------------------------------------------------------------------
def signs_for_k(k: int, seed: int = HAD_SEED) -> torch.Tensor:
    """Deterministic {-1, +1} int8 sign vector matching C++ std::mt19937(seed*100003 + K)."""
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
    return torch.from_numpy(out)


def sign_sha256_for_k(k: int, seed: int = HAD_SEED) -> str:
    return hashlib.sha256(signs_for_k(k, seed).numpy().tobytes()).hexdigest()


def make_hadamard(bs: int, device: torch.device) -> torch.Tensor:
    key = (bs, str(device))
    if key not in _HAD_CACHE:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while h.shape[0] < bs:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        _HAD_CACHE[key] = h / math.sqrt(float(bs))
    return _HAD_CACHE[key]


@torch.no_grad()
def rotate_had_noperm(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Blockwise orthonormal Hadamard-128 rotation along the last dimension."""
    k = x.shape[-1]
    assert k % HAD_BLOCK == 0 and k == signs.numel(), f"K={k} incompatible with signs={signs.numel()}"
    h = make_hadamard(HAD_BLOCK, x.device)
    xs = x.float() * signs.to(device=x.device, dtype=torch.float32)
    return (xs.reshape(-1, HAD_BLOCK) @ h).reshape(xs.shape)


# ---------------------------------------------------------------------------
# Safetensors shard reader & Qwen4 BF16 forward primitives (for GPTQ calibration)
# ---------------------------------------------------------------------------
class ShardReader:
    def __init__(self, root: Path, max_open: int = 2):
        self.root = Path(root)
        with open(self.root / "model.safetensors.index.json", "r", encoding="utf-8") as f:
            self.wmap = json.load(f)["weight_map"]
        self.cache: dict[str, object] = {}
        self.max_open = max_open

    def get(self, key: str) -> torch.Tensor:
        fn = self.wmap[key]
        if fn not in self.cache:
            if len(self.cache) >= self.max_open:
                old = next(iter(self.cache))
                self.cache[old].__exit__(None, None, None)
                del self.cache[old]
                if hasattr(os, "posix_fadvise"):
                    try:
                        fd = os.open(str(self.root / old), os.O_RDONLY)
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                        os.close(fd)
                    except OSError:
                        pass
            fh = safe_open(str(self.root / fn), framework="pt", device="cpu")
            fh.__enter__()
            self.cache[fn] = fh
        return self.cache[fn].get_tensor(key)

    def has(self, key: str) -> bool:
        return key in self.wmap

    def close(self) -> None:
        for fh in self.cache.values():
            fh.__exit__(None, None, None)
        self.cache.clear()


def gemma_rmsnorm(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, group_size: int | None = None
) -> torch.Tensor:
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        out = out.flatten(-2)
    else:
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (out * (1.0 + w.float())).to(x.dtype)


def rmsnorm_gated(
    x: torch.Tensor, w: torch.Tensor, gate: torch.Tensor, eps: float = 1e-6, act: str = "sigmoid"
) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = w * xf.to(dt)
    gf = gate.float()
    g = torch.sigmoid(gf) if act == "sigmoid" else F.silu(gf)
    return (out * g).to(dt)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    r = cos.shape[-1]
    xr, xn = x[..., :r], x[..., r:]
    xr = (xr * cos) + (rotate_half(xr) * sin)
    return torch.cat((xr, xn), dim=-1)


def build_rope_1d(
    positions: torch.Tensor,
    head_dim: int = 256,
    partial_factor: float = 0.25,
    theta: float = 10000000.0,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    rot_dim = int(head_dim * partial_factor)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rot_dim, 2, device=positions.device, dtype=torch.float32) / rot_dim)
    )
    freqs = positions.float()[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def hf_ngram_ids(
    input_ids: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_id: int = 248044,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
) -> torch.Tensor:
    """Exact Qwen4 PLE N-gram hasher matching Hugging Face modeling_qwen4_moe.py."""
    b, t = input_ids.shape
    ctx_len = ngram_size - 1
    prev = torch.full((b, ctx_len), eos_id, dtype=torch.long, device=input_ids.device)
    hist = torch.cat([prev, input_ids.long()], dim=-1)
    length = hist.shape[1]
    pos = torch.arange(length, device=hist.device, dtype=torch.long)
    eos_pos = torch.where(hist == eos_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((b, 1), -1), prev_eos_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start

    shifted = [hist]
    for s in range(1, ngram_size):
        src = pos - s
        gather_pos = src.clamp_min(0).unsqueeze(0).expand(b, -1)
        sh = hist.gather(dim=1, index=gather_pos)
        valid = (pos_in_seg >= s) & (src.unsqueeze(0) >= 0)
        shifted.append(torch.where(valid, sh, hist.new_full((), eos_id)))

    blocks = []
    for ng in range(2, ngram_size + 1):
        si = (ng - 2) * heads_per_ngram
        ei = si + heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for p in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p] * multipliers[p])
        hv = vocab_sizes[si:ei]
        ho = offsets[si:ei]
        ids = torch.remainder(mixed.unsqueeze(-1), hv.view(1, 1, -1))
        blocks.append(ids + ho.view(1, 1, -1))
    return torch.cat(blocks, dim=-1)[:, -t:]


def gather_ngram_rows(
    sr: ShardReader, ngram_ids: torch.Tensor, ngram_bf16_path: Path | None = None
) -> torch.Tensor:
    """Gather exact BF16 PLE embeddings [B, T, 16, 128] -> [B, T, 2048]."""
    b, t, hn = ngram_ids.shape
    if ngram_bf16_path is not None and ngram_bf16_path.is_file():
        flat_ids = ngram_ids.reshape(-1).cpu().tolist()
        fd = os.open(str(ngram_bf16_path), os.O_RDONLY)
        try:
            buf = bytearray(len(flat_ids) * 256)
            mv = memoryview(buf)
            for i, rid in enumerate(flat_ids):
                off = 4096 + int(rid) * 256
                mv[i * 256 : (i + 1) * 256] = os.pread(fd, 256, off)
        finally:
            os.close(fd)
        arr = np.frombuffer(buf, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(b, t, hn * 128)

    # Fallback: read directly from the 128 BF16 safetensors PLE shards using actual shard boundaries.
    flat_t = ngram_ids.reshape(-1).cpu()
    out = torch.empty((flat_t.shape[0], 128), dtype=torch.bfloat16)
    row_base = 0
    for si in range(128):
        k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"
        fn = sr.wmap[k]
        with safe_open(str(sr.root / fn), framework="pt", device="cpu") as fh:
            nrows = fh.get_slice(k).get_shape()[0]
            mask = (flat_t >= row_base) & (flat_t < row_base + nrows)
            if mask.any():
                w = fh.get_tensor(k)
                out[mask] = w[flat_t[mask] - row_base]
        row_base += nrows
    return out.reshape(b, t, hn * 128)


# ---------------------------------------------------------------------------
# Vectorized Xe2 DPAS native bit packers & unpackers (XeBit4 & XeBit3)
# ---------------------------------------------------------------------------
@torch.no_grad()
def pack_xebit4_batch(q_plus8: torch.Tensor, u_minus1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [B, N, K] into hf_int4_g16/1 Xe2 DPAS native layout: q_pack [B, K//8, N] i32, u_pack [B, K//64, N] u16."""
    b, n, k = q_plus8.shape
    dev = q_plus8.device
    qb = q_plus8.to(torch.int64).reshape(b, n, k // 8, 8)
    lo = qb[:, :, :, 0:4] & 0xF
    hi = qb[:, :, :, 4:8] & 0xF
    bytes4 = lo | (hi << 4)
    shifts = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64).view(1, 1, 1, 4)
    q_pack = (bytes4 << shifts).sum(dim=-1).to(torch.uint32).view(torch.int32).permute(0, 2, 1).contiguous()

    ub = u_minus1.to(torch.int32).reshape(b, n, k // 64, 4)
    su = (4 * torch.arange(4, device=dev, dtype=torch.int32)).view(1, 1, 1, 4)
    u_pack = (ub << su).sum(dim=-1).to(torch.uint16).permute(0, 2, 1).contiguous()
    return q_pack, u_pack


@torch.no_grad()
def unpack_xebit4_batch(q_pack: torch.Tensor, u_pack: torch.Tensor) -> torch.Tensor:
    b, k8, n = q_pack.shape
    k = k8 * 8
    dev = q_pack.device
    qw = (q_pack.to(torch.int64) & 0xFFFFFFFF).permute(0, 2, 1)
    shifts = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64).view(1, 1, 1, 4)
    by = (qw.unsqueeze(-1) >> shifts) & 0xFF
    lo = (by & 0xF) - 8
    hi = ((by >> 4) & 0xF) - 8
    q = torch.cat([lo, hi], dim=-1).reshape(b, n, k // 16, 16)

    uw = (u_pack.to(torch.int32) & 0xFFFF).permute(0, 2, 1)
    su = (4 * torch.arange(4, device=dev, dtype=torch.int32)).view(1, 1, 1, 4)
    u = (((uw.unsqueeze(-1) >> su) & 0xF) + 1).reshape(b, n, k // 16, 1)
    return (q * u).reshape(b, n, k).to(torch.int8)


@torch.no_grad()
def pack_xebit3_batch(q_plus4: torch.Tensor, u_minus1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [B, N, K] into xebit3_g16_v1 layout: q_pack [B, 3*(K//32), N] i32, u_pack [B, K//64, N] u16."""
    b, n, k = q_plus4.shape
    dev = q_plus4.device
    nb = k // 32
    qb = q_plus4.to(torch.int64).reshape(b, n, nb, 32)
    lo2 = qb & 0x3
    hi1 = (qb >> 2) & 0x1
    s2 = (2 * torch.arange(16, device=dev, dtype=torch.int64)).view(1, 1, 1, 16)
    s1 = torch.arange(32, device=dev, dtype=torch.int64).view(1, 1, 1, 32)
    w_lo0 = (lo2[:, :, :, :16] << s2).sum(dim=-1)
    w_lo1 = (lo2[:, :, :, 16:] << s2).sum(dim=-1)
    w_hi = (hi1 << s1).sum(dim=-1)
    q_pack = (
        torch.stack([w_lo0, w_lo1, w_hi], dim=3)
        .reshape(b, n, 3 * nb)
        .to(torch.uint32)
        .view(torch.int32)
        .permute(0, 2, 1)
        .contiguous()
    )

    ub = u_minus1.to(torch.int32).reshape(b, n, k // 64, 4)
    su = (4 * torch.arange(4, device=dev, dtype=torch.int32)).view(1, 1, 1, 4)
    u_pack = (ub << su).sum(dim=-1).to(torch.uint16).permute(0, 2, 1).contiguous()
    return q_pack, u_pack


@torch.no_grad()
def unpack_xebit3_batch(q_pack: torch.Tensor, u_pack: torch.Tensor) -> torch.Tensor:
    b, k3, n = q_pack.shape
    nb = k3 // 3
    k = nb * 32
    dev = q_pack.device
    qw = (q_pack.to(torch.int64) & 0xFFFFFFFF).reshape(b, nb, 3, n).permute(0, 3, 1, 2)
    s2 = (2 * torch.arange(16, device=dev, dtype=torch.int64)).view(1, 1, 1, 16)
    s1 = torch.arange(32, device=dev, dtype=torch.int64).view(1, 1, 1, 32)
    lo0 = (qw[:, :, :, 0:1] >> s2) & 0x3
    lo1 = (qw[:, :, :, 1:2] >> s2) & 0x3
    hi = (qw[:, :, :, 2:3] >> s1) & 0x1
    lo = torch.cat([lo0, lo1], dim=-1)
    q = ((lo | (hi << 2)) - 4).reshape(b, n, k // 16, 16)

    uw = (u_pack.to(torch.int32) & 0xFFFF).permute(0, 2, 1)
    su = (4 * torch.arange(4, device=dev, dtype=torch.int32)).view(1, 1, 1, 4)
    u = (((uw.unsqueeze(-1) >> su) & 0xF) + 1).reshape(b, n, k // 16, 1)
    return (q * u).reshape(b, n, k).to(torch.int8)


# ---------------------------------------------------------------------------
# Two-stage Group-16 RTN & Reverse-Cholesky Stacked GPTQ Solvers
# ---------------------------------------------------------------------------
@torch.no_grad()
def rtn_g16_solve(w_rot: torch.Tensor, bits: int):
    n, k = w_rot.shape
    ng = k // GROUP_SIZE
    wg = w_rot.reshape(n, ng, GROUP_SIZE)
    row_amax = wg.abs().amax(dim=(1, 2)).clamp_min(1e-12)
    u_grid = torch.arange(1, 17, device=w_rot.device, dtype=torch.float32)
    if bits == 4:
        q_lo, q_hi, q_off, div_max = -8.0, 7.0, 8, 112.0
        ratios = (0.76, 0.82, 0.88, 0.94, 1.00, 1.06)
    else:
        q_lo, q_hi, q_off, div_max = -4.0, 3.0, 4, 48.0
        ratios = (0.68, 0.76, 0.84, 0.92, 1.00)

    best_err = torch.full((n,), 1e30, device=w_rot.device)
    best_d = torch.zeros(n, device=w_rot.device, dtype=torch.float32)
    best_q = torch.zeros((n, k), device=w_rot.device, dtype=torch.uint8)
    best_u = torch.zeros((n, ng), device=w_rot.device, dtype=torch.uint8)
    chunk_n = 512 if k >= 4096 else 2048

    for r in ratios:
        dc = (row_amax * r) / div_max
        re = torch.zeros(n, device=w_rot.device, dtype=torch.float32)
        qc = torch.empty((n, k), device=w_rot.device, dtype=torch.uint8)
        uc = torch.empty((n, ng), device=w_rot.device, dtype=torch.uint8)
        for s0 in range(0, n, chunk_n):
            s1 = min(n, s0 + chunk_n)
            wsub = wg[s0:s1]
            step = (dc[s0:s1, None, None, None] * u_grid[None, None, :, None]).clamp_min(1e-18)
            q_try = torch.clamp(torch.round(wsub[:, :, None, :] / step), q_lo, q_hi)
            rec = q_try * step
            err = (wsub[:, :, None, :] - rec).pow(2).sum(dim=-1)
            best_uidx = err.argmin(dim=-1)
            re[s0:s1] = err.gather(-1, best_uidx.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            uc[s0:s1] = best_uidx.to(torch.uint8)
            q_pick = q_try.gather(2, best_uidx[:, :, None, None].expand(-1, -1, 1, GROUP_SIZE)).squeeze(2)
            qc[s0:s1] = (q_pick + q_off).to(torch.uint8).reshape(s1 - s0, k)
        better = re < best_err
        best_err = torch.where(better, re, best_err)
        best_d = torch.where(better, dc, best_d)
        best_q = torch.where(better[:, None], qc, best_q)
        best_u = torch.where(better[:, None], uc, best_u)

    w_rec = (
        (best_q.to(torch.float32) - q_off).reshape(n, ng, GROUP_SIZE)
        * (best_u.to(torch.float32) + 1.0).unsqueeze(-1)
    ).reshape(n, k) * best_d[:, None]
    return best_d, best_q, best_u, w_rec


def get_eye_f64(k: int) -> torch.Tensor:
    if k not in _EYE_CACHE:
        _EYE_CACHE[k] = torch.eye(k, dtype=torch.float64)
    return _EYE_CACHE[k]


@torch.no_grad()
def compute_cholesky_u(h: torch.Tensor, damp: float = 0.01):
    """Exact U = cholesky(H^{-1})^T via reverse-Cholesky + triangular solve (2n^3/3 FLOPs)."""
    h64 = h.detach().double() if h.device.type == "cpu" else h.detach().cpu().double()
    k = h64.shape[0]
    diag = torch.diagonal(h64)
    dead = diag <= 0.0
    if dead.any():
        h64 = h64.clone()
        h64[dead, dead] = 1.0
    mean_d = float(diag[~dead].mean()) if (~dead).any() else 1.0
    if not math.isfinite(mean_d) or mean_d <= 0.0:
        mean_d = 1.0
    idx = torch.arange(k)
    eye_k = get_eye_f64(k)
    for mult in (1.0, 4.0, 16.0, 64.0):
        hd = h64.clone()
        hd[idx, idx] += (damp * mult) * mean_d
        try:
            hf = torch.flip(hd, (0, 1))
            lr = torch.linalg.cholesky(hf)
            lri = torch.linalg.solve_triangular(lr, eye_k, upper=False)
            u = torch.flip(lri, (0, 1))
            if torch.isfinite(u).all():
                return u.float(), dead
        except RuntimeError:
            continue
    return None, dead


@torch.no_grad()
def gptq_g16_solve_stacked(
    w_rot: torch.Tensor,
    u_mat: torch.Tensor,
    dead: torch.Tensor,
    d_rows_list: list[torch.Tensor],
    bits_list: tuple[int, ...],
    bs: int = 128,
):
    """Solve all bit-widths in bits_list simultaneously in one stacked batched pass."""
    b, n, k = w_rot.shape
    nb = len(bits_list)
    ng = k // GROUP_SIZE
    dev = w_rot.device

    w_base = w_rot.clone()
    if dead.any():
        w_base.masked_fill_(dead[:, None, :], 0.0)
    w_work = w_base.repeat(nb, 1, 1)
    d_all = torch.cat(d_rows_list, dim=0)
    lo_t = torch.cat([torch.full((b, 1), -8.0 if bi == 4 else -4.0, device=dev) for bi in bits_list], dim=0)
    hi_t = torch.cat([torch.full((b, 1), 7.0 if bi == 4 else 3.0, device=dev) for bi in bits_list], dim=0)
    off_t = torch.cat([torch.full((b, 1), 8.0 if bi == 4 else 4.0, device=dev) for bi in bits_list], dim=0)

    u_grid = torch.arange(1, 17, device=dev, dtype=torch.float32)
    step_all = (d_all[:, :, None, None] * u_grid[None, None, :, None]).clamp_min(1e-18)
    udiag_rep = torch.diagonal(u_mat, dim1=1, dim2=2).clamp_min(1e-12).repeat(nb, 1)
    u_rep = u_mat.repeat(nb, 1, 1)

    qf_out = torch.empty((nb * b, n, k), device=dev, dtype=torch.float32)
    u_out = torch.empty((nb * b, n, ng), device=dev, dtype=torch.uint8)
    w_rec = torch.empty((nb * b, n, k), device=dev, dtype=torch.float32)

    lo_4d = lo_t[:, :, None, None]
    hi_4d = hi_t[:, :, None, None]

    for b0 in range(0, k, bs):
        b1 = min(k, b0 + bs)
        blen = b1 - b0
        w_blk = w_work[:, :, b0:b1].clone()
        u_blk = u_rep[:, b0:b1, b0:b1]
        err = torch.empty_like(w_blk)

        for g0 in range(0, blen, GROUP_SIZE):
            g1 = g0 + GROUP_SIZE
            wg = w_blk[:, :, g0:g1]
            qt = torch.clamp(torch.round(wg[:, :, None, :] / step_all), lo_4d, hi_4d)
            err_u = (wg[:, :, None, :] - qt * step_all).pow(2).sum(dim=-1)
            best_uidx = err_u.argmin(dim=-1)
            u_out[:, :, (b0 + g0) // GROUP_SIZE] = best_uidx.to(torch.uint8)
            g_step = (d_all * (best_uidx.float() + 1.0)).clamp_min(1e-18)

            for j in range(GROUP_SIZE):
                col_i = g0 + j
                wcol = w_blk[:, :, col_i]
                qcol = torch.clamp(torch.round(wcol / g_step), lo_t, hi_t)
                rcol = qcol * g_step
                qf_out[:, :, b0 + col_i] = qcol + off_t
                w_rec[:, :, b0 + col_i] = rcol
                e_col = (wcol - rcol) / udiag_rep[:, b0 + col_i : b0 + col_i + 1]
                err[:, :, col_i] = e_col
                if col_i + 1 < blen:
                    w_blk[:, :, col_i + 1 :] -= e_col[:, :, None] * u_blk[:, col_i, col_i + 1 :][:, None, :]
        if b1 < k:
            w_work[:, :, b1:] -= torch.bmm(err, u_rep[:, b0:b1, b1:])

    q_u8 = qf_out.to(torch.uint8)
    return (
        [q_u8[t * b : (t + 1) * b] for t in range(nb)],
        [u_out[t * b : (t + 1) * b] for t in range(nb)],
        [w_rec[t * b : (t + 1) * b] for t in range(nb)],
    )


@torch.no_grad()
def solve_linear_single(
    w_bf16: torch.Tensor,
    h_cpu: torch.Tensor | None,
    signs: torch.Tensor,
    damp: float,
    dev: torch.device,
    solve_bits: tuple[int, ...] = (4,),
    u_cached=None,
):
    """Quantize a [N, K] dense projection (GPTQ + RTN fallback when h_cpu is given, else RTN)."""
    if h_cpu is None:
        u_cpu, dead_cpu = None, None
    elif u_cached is not None:
        u_cpu, dead_cpu = u_cached
    else:
        u_cpu, dead_cpu = compute_cholesky_u(h_cpu, damp=damp)

    w_rot = rotate_had_noperm(w_bf16.to(dev, dtype=torch.float32), signs).unsqueeze(0)
    d_list, qr_list, ur_list, rr_list = [], [], [], []
    for bits in solve_bits:
        d_r, q_r, u_r, rec_r = rtn_g16_solve(w_rot[0], bits)
        d_list.append(d_r.unsqueeze(0))
        qr_list.append(q_r.unsqueeze(0))
        ur_list.append(u_r.unsqueeze(0))
        rr_list.append(rec_r.unsqueeze(0))

    if u_cpu is not None and h_cpu is not None:
        h_dev = h_cpu.to(dev, dtype=torch.float32).unsqueeze(0)
        u_dev = u_cpu.to(dev).unsqueeze(0)
        dead_dev = dead_cpu.to(dev).unsqueeze(0)
        qg_list, ug_list, rg_list = gptq_g16_solve_stacked(w_rot, u_dev, dead_dev, d_list, solve_bits, bs=128)
    else:
        h_dev = None
        qg_list, ug_list, rg_list = qr_list, ur_list, rr_list

    out = {}
    for ti, bits in enumerate(solve_bits):
        if u_cpu is not None and h_dev is not None:
            diff_r = w_rot - rr_list[ti]
            loss_r = float((torch.bmm(diff_r, h_dev) * diff_r).sum().item())
            diff_g = w_rot - rg_list[ti]
            loss_g = float((torch.bmm(diff_g, h_dev) * diff_g).sum().item())
            use_g = math.isfinite(loss_g) and (loss_g <= loss_r * 1.0001)
        else:
            use_g = False
        bq = qg_list[ti] if use_g else qr_list[ti]
        bu = ug_list[ti] if use_g else ur_list[ti]
        brec = rg_list[ti] if use_g else rr_list[ti]
        bd = d_list[ti]
        if bits == 4:
            qp, up = pack_xebit4_batch(bq, bu)
            chk = unpack_xebit4_batch(qp, up).float() * bd[:, :, None]
        else:
            qp, up = pack_xebit3_batch(bq, bu)
            chk = unpack_xebit3_batch(qp, up).float() * bd[:, :, None]
        max_rt = float((chk - brec).abs().max().item())
        assert max_rt <= 1e-4, f"Pack/unpack round-trip drift {max_rt} on bits={bits}"
        out[bits] = {
            "q_pack": qp[0].cpu(),
            "u_pack": up[0].cpu(),
            "d_row": bd[0].cpu(),
            "mode": "gptq" if use_g else "rtn",
        }
    return out, (u_cpu, dead_cpu)


@torch.no_grad()
def solve_experts_rtn(
    w_all_bf16: torch.Tensor,
    signs: torch.Tensor,
    dev: torch.device,
    solve_bits: tuple[int, ...] = (4, 3),
    chunk_size: int = 32,
):
    """Calibration-free Hadamard-128 + group-16 RTN solve for all 256 routed experts."""
    e_cnt, n, k = w_all_bf16.shape
    out = {}
    for bits in solve_bits:
        rows_q = (k // 8) if bits == 4 else (3 * (k // 32))
        out[bits] = {
            "q_pack": torch.empty((e_cnt, rows_q, n), dtype=torch.int32),
            "u_pack": torch.empty((e_cnt, k // 64, n), dtype=torch.uint16),
            "d_row": torch.empty((e_cnt, n), dtype=torch.float32),
            "gptq_cnt": 0,
        }
    for e0 in range(0, e_cnt, chunk_size):
        e1 = min(e_cnt, e0 + chunk_size)
        b = e1 - e0
        w_rot = rotate_had_noperm(w_all_bf16[e0:e1].to(dev, dtype=torch.float32).reshape(b * n, k), signs)
        for bits in solve_bits:
            dr, qr, ur, rr = rtn_g16_solve(w_rot, bits)
            qr = qr.view(b, n, k)
            ur = ur.view(b, n, k // GROUP_SIZE)
            dr = dr.view(b, n)
            rr = rr.view(b, n, k)
            for s0 in range(0, b, 16):
                s1 = min(b, s0 + 16)
                if bits == 4:
                    qp, up = pack_xebit4_batch(qr[s0:s1], ur[s0:s1])
                    chk = unpack_xebit4_batch(qp, up).float() * dr[s0:s1, :, None]
                else:
                    qp, up = pack_xebit3_batch(qr[s0:s1], ur[s0:s1])
                    chk = unpack_xebit3_batch(qp, up).float() * dr[s0:s1, :, None]
                max_rt = float((chk - rr[s0:s1]).abs().max().item())
                assert max_rt <= 1e-4, f"Pack/unpack round-trip drift {max_rt} on e={e0 + s0}..{e0 + s1} bits={bits}"
                out[bits]["q_pack"][e0 + s0 : e0 + s1] = qp.cpu()
                out[bits]["u_pack"][e0 + s0 : e0 + s1] = up.cpu()
                out[bits]["d_row"][e0 + s0 : e0 + s1] = dr[s0:s1].cpu()
    return out


@torch.no_grad()
def solve_experts_fast(
    w_all_bf16: torch.Tensor,
    h_exp_gpu_halves: tuple[torch.Tensor, ...],
    eff_cnt_cpu: torch.Tensor,
    h_prior_cpu_f64: torch.Tensor,
    signs: torch.Tensor,
    damp: float,
    dev: torch.device,
    solve_bits: tuple[int, ...] = (4, 3),
    chunk_size: int = 64,
):
    """Overlapped background CPU reverse-Cholesky + stacked [nb*B, N, K] device GPTQ for 256 experts."""
    e_cnt, n, k = w_all_bf16.shape
    out = {}
    for bits in solve_bits:
        rows_q = (k // 8) if bits == 4 else (3 * (k // 32))
        out[bits] = {
            "q_pack": torch.empty((e_cnt, rows_q, n), dtype=torch.int32),
            "u_pack": torch.empty((e_cnt, k // 64, n), dtype=torch.uint16),
            "d_row": torch.empty((e_cnt, n), dtype=torch.float32),
            "gptq_cnt": 0,
        }

    u_prior, dead_prior = compute_cholesky_u(h_prior_cpu_f64, damp=damp)

    def fetch_h_chunk_cpu(e0: int, e1: int) -> torch.Tensor:
        if len(h_exp_gpu_halves) == 1:
            return h_exp_gpu_halves[0][e0:e1].cpu()
        parts = []
        if e0 < 128:
            parts.append(h_exp_gpu_halves[0][e0 : min(128, e1)].cpu())
        if e1 > 128:
            parts.append(h_exp_gpu_halves[1][max(0, e0 - 128) : e1 - 128].cpu())
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def compute_chol_chunk_cpu(h_raw_cpu: torch.Tensor, e0: int, e1: int):
        b = e1 - e0
        h_out = torch.empty((b, k, k), dtype=torch.float32)
        u_out = torch.empty((b, k, k), dtype=torch.float32)
        dead_out = torch.empty((b, k), dtype=torch.bool)
        valid_out = [False] * b
        for bi in range(b):
            e = e0 + bi
            ec = float(eff_cnt_cpu[e].item())
            if ec < 1e-6:
                h_out[bi] = h_prior_cpu_f64.float()
                if u_prior is not None:
                    u_out[bi] = u_prior
                    valid_out[bi] = True
                else:
                    u_out[bi] = torch.eye(k, dtype=torch.float32)
                dead_out[bi] = dead_prior
            else:
                hc = h_raw_cpu[bi].double() / ec
                if ec < 4096.0:
                    alpha = min((4096.0 / ec - 1.0) * 0.1, 2.0)
                    hc = (hc + alpha * h_prior_cpu_f64) / (1.0 + alpha)
                h_out[bi] = hc.float()
                uc, dc = compute_cholesky_u(hc, damp=damp)
                if uc is not None:
                    u_out[bi] = uc
                    valid_out[bi] = True
                else:
                    u_out[bi] = torch.eye(k, dtype=torch.float32)
                dead_out[bi] = dc
        return h_out, u_out, dead_out, valid_out

    chunks = [(e0, min(e_cnt, e0 + chunk_size)) for e0 in range(0, e_cnt, chunk_size)]
    with ThreadPoolExecutor(max_workers=1) as ex:
        h0_cpu = fetch_h_chunk_cpu(*chunks[0])
        fut = ex.submit(compute_chol_chunk_cpu, h0_cpu, *chunks[0])

        for ci, (e0, e1) in enumerate(chunks):
            b = e1 - e0
            h_c, u_c, dead_c, valid_u = fut.result()
            del h0_cpu

            if ci + 1 < len(chunks):
                h0_cpu = fetch_h_chunk_cpu(*chunks[ci + 1])
                fut = ex.submit(compute_chol_chunk_cpu, h0_cpu, *chunks[ci + 1])
            else:
                h0_cpu = None

            h_dev = h_c.to(dev, non_blocking=False)
            u_dev = u_c.to(dev, non_blocking=False)
            dead_dev = dead_c.to(dev, non_blocking=False)
            del h_c, u_c, dead_c

            w_chunk = w_all_bf16[e0:e1].to(dev, dtype=torch.float32)
            w_rot = rotate_had_noperm(w_chunk.reshape(b * n, k), signs).view(b, n, k)
            del w_chunk

            d_list, qr_list, ur_list, rr_list = [], [], [], []
            for bits in solve_bits:
                dr, qr, ur, rr = rtn_g16_solve(w_rot.reshape(b * n, k), bits)
                d_list.append(dr.view(b, n))
                qr_list.append(qr.view(b, n, k))
                ur_list.append(ur.view(b, n, k // GROUP_SIZE))
                rr_list.append(rr.view(b, n, k))

            qg_list, ug_list, rg_list = gptq_g16_solve_stacked(w_rot, u_dev, dead_dev, d_list, solve_bits, bs=128)
            del u_dev, dead_dev

            valid_t = torch.tensor(valid_u, device=dev, dtype=torch.bool)
            for ti, bits in enumerate(solve_bits):
                diff_r = w_rot - rr_list[ti]
                loss_r = (torch.bmm(diff_r, h_dev) * diff_r).sum(dim=(-1, -2)).double()
                del diff_r
                diff_g = w_rot - rg_list[ti]
                loss_g = (torch.bmm(diff_g, h_dev) * diff_g).sum(dim=(-1, -2)).double()
                del diff_g

                use_g = valid_t & torch.isfinite(loss_g) & (loss_g <= loss_r * 1.0001)
                out[bits]["gptq_cnt"] += int(use_g.sum().item())

                bq = torch.where(use_g[:, None, None], qg_list[ti], qr_list[ti])
                bu = torch.where(use_g[:, None, None], ug_list[ti], ur_list[ti])
                brec = torch.where(use_g[:, None, None], rg_list[ti], rr_list[ti])
                bd = d_list[ti]

                for s0 in range(0, b, 16):
                    s1 = min(b, s0 + 16)
                    if bits == 4:
                        qp, up = pack_xebit4_batch(bq[s0:s1], bu[s0:s1])
                        chk = unpack_xebit4_batch(qp, up).float() * bd[s0:s1, :, None]
                    else:
                        qp, up = pack_xebit3_batch(bq[s0:s1], bu[s0:s1])
                        chk = unpack_xebit3_batch(qp, up).float() * bd[s0:s1, :, None]
                    max_rt = float((chk - brec[s0:s1]).abs().max().item())
                    assert max_rt <= 1e-4, f"Pack/unpack round-trip drift {max_rt} on e={e0 + s0}..{e0 + s1} bits={bits}"
                    out[bits]["q_pack"][e0 + s0 : e0 + s1] = qp.cpu()
                    out[bits]["u_pack"][e0 + s0 : e0 + s1] = up.cpu()
                    out[bits]["d_row"][e0 + s0 : e0 + s1] = bd[s0:s1].cpu()

            del w_rot, h_dev, d_list, qr_list, ur_list, rr_list, qg_list, ug_list, rg_list
    return out


# ---------------------------------------------------------------------------
# Stage 1: Quantize all 40 layers + tail/MTP into stage_dir/layers/
# ---------------------------------------------------------------------------
def load_calibration_ids(corpus_pt: Path, cal_seqs: int) -> torch.Tensor:
    obj = torch.load(str(corpus_pt), map_location="cpu", weights_only=False)
    if isinstance(obj, torch.Tensor):
        rows = obj[:cal_seqs]
    elif isinstance(obj, dict):
        if "cal_rows" in obj:
            rows = obj["cal_rows"][:cal_seqs]
        elif "input_ids" in obj:
            rows = obj["input_ids"][:cal_seqs]
        else:
            raise KeyError(f"Expected cal_rows or input_ids key in {corpus_pt}, got {list(obj.keys())}")
    else:
        raise TypeError(f"Unsupported corpus object type {type(obj)} in {corpus_pt}")
    t = rows.long() if isinstance(rows, torch.Tensor) else torch.tensor(rows, dtype=torch.long)
    assert t.ndim == 2, f"Calibration token tensor must be 2D [S, T], got shape {tuple(t.shape)}"
    return t


def run_stage_quantize(args) -> None:
    t_all = time.monotonic()
    bf16_dir = Path(args.bf16_dir)
    stage_dir = Path(args.stage_dir)
    layer_dir = stage_dir / "layers"
    layer_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)

    use_gptq = (not args.rtn_only) and (args.corpus_pt is not None)
    if (not args.rtn_only) and (args.corpus_pt is None):
        raise SystemExit("Pass --corpus-pt <tokens.pt> for GPTQ calibration, or --rtn-only for calibration-free RTN.")

    print(
        f"=== [QUANTIZE] layers [{args.start_layer}..{args.end_layer}) | mode={'GPTQ' if use_gptq else 'RTN'} "
        f"| expert_chunks=gate_up:{args.expert_chunk_gate_up},down:{args.expert_chunk_down} | device={dev} | cpu_threads={torch.get_num_threads()} ===",
        flush=True,
    )

    sr = ShardReader(bf16_dir, max_open=2)
    with open(bf16_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    layer_types = cfg["text_config"]["layer_types"]
    eos_id = cfg["text_config"]["eos_token_id"]
    if isinstance(eos_id, list):
        eos_id = eos_id[0]

    signs_map = {k: signs_for_k(k, HAD_SEED).to(dev) for k in (256, 512, 2048, 4096, 8192)}

    if use_gptq:
        cal_ids = load_calibration_ids(Path(args.corpus_pt), args.cal_seqs)
        s_cnt, seq_t = cal_ids.shape
        mb = args.mb_seqs
        mult = sr.get("model.language_model.layers.1.ple.ple_embedding.layer_multipliers").long()
        vsz = sr.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes").long()
        offs = sr.get("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets").long()

        # Persistent Hessian buffers on device (~5.55 GiB total).
        h_exp_in_lo = torch.zeros((128, 2048, 2048), dtype=torch.float32, device=dev)
        h_exp_in_hi = torch.zeros((128, 2048, 2048), dtype=torch.float32, device=dev)
        h_exp_dn = torch.zeros((256, 512, 512), dtype=torch.float32, device=dev)
        eff_cnt_gpu = torch.zeros(256, dtype=torch.float32, device=dev)
        h_exp_in_halves = (h_exp_in_lo, h_exp_in_hi)
        h_exp_dn_halves = (h_exp_dn,)

        h_ahc_dn = torch.zeros((8192, 8192), dtype=torch.float64, device=dev)
        h_ahc_up = torch.zeros((256, 256), dtype=torch.float64, device=dev)
        h_attn_in = torch.zeros((2048, 2048), dtype=torch.float64, device=dev)
        h_attn_out = torch.zeros((4096, 4096), dtype=torch.float64, device=dev)
        h_mhc_dn = torch.zeros((8192, 8192), dtype=torch.float64, device=dev)
        h_mhc_up = torch.zeros((256, 256), dtype=torch.float64, device=dev)
        h_moe_in_layer = torch.zeros((2048, 2048), dtype=torch.float64, device=dev)
        h_sh_dn = torch.zeros((512, 512), dtype=torch.float64, device=dev)

        w_emb = sr.get("model.language_model.embed_tokens.weight")
        h_cpu = w_emb[cal_ids].repeat(1, 1, 4).contiguous()
        del w_emb
        positions = torch.arange(seq_t, device=dev).unsqueeze(0)
        cos1, sin1 = build_rope_1d(positions, 256, 0.25, 10000000.0, torch.bfloat16)

    stats = {}
    bg_save_ex = ThreadPoolExecutor(max_workers=1)
    bg_save_fut = None

    for li in range(40):
        if li >= args.end_layer:
            break
        out_path = layer_dir / f"layer_{li:02d}.safetensors"
        lp = f"model.language_model.layers.{li}"
        is_gdn = layer_types[li] == "linear_attention"
        need_solve = (li >= args.start_layer) and (args.force or not out_path.exists())

        if (not use_gptq) and (not need_solve):
            continue

        t_l = time.monotonic()
        ahc_d = sr.get(f"{lp}.attn_hyper_connection.input_mix_weight_down.weight").to(dev)
        ahc_u = sr.get(f"{lp}.attn_hyper_connection.input_mix_weight_up.weight").to(dev)
        mhc_d = sr.get(f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight").to(dev)
        mhc_u = sr.get(f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight").to(dev)

        if is_gdn:
            w_qkv = sr.get(f"{lp}.linear_attn.in_proj_qkv.weight").to(dev)
            w_z = sr.get(f"{lp}.linear_attn.in_proj_z.weight").to(dev)
            w_ao = sr.get(f"{lp}.linear_attn.out_proj.weight").to(dev)
        else:
            w_q = sr.get(f"{lp}.self_attn.q_proj.weight").to(dev)
            w_k = sr.get(f"{lp}.self_attn.k_proj.weight").to(dev)
            w_v = sr.get(f"{lp}.self_attn.v_proj.weight").to(dev)
            w_ao = sr.get(f"{lp}.self_attn.o_proj.weight").to(dev)

        w_sg = sr.get(f"{lp}.mlp.shared_expert.gate_proj.weight").to(dev)
        w_su = sr.get(f"{lp}.mlp.shared_expert.up_proj.weight").to(dev)
        w_sd = sr.get(f"{lp}.mlp.shared_expert.down_proj.weight").to(dev)
        w_egu = sr.get(f"{lp}.mlp.experts.gate_up_proj").to(dev)
        w_edn = sr.get(f"{lp}.mlp.experts.down_proj").to(dev)

        t_hess = 0.0
        if use_gptq:
            ahc_n = sr.get(f"{lp}.attn_hyper_connection.hc_norm.weight").to(dev)
            ahc_i = sr.get(f"{lp}.attn_hyper_connection.block_inject_weight.weight").to(dev)
            mhc_n = sr.get(f"{lp}.mlp_hyper_connection.hc_norm.weight").to(dev)
            mhc_i = sr.get(f"{lp}.mlp_hyper_connection.block_inject_weight.weight").to(dev)
            if is_gdn:
                w_a = sr.get(f"{lp}.linear_attn.in_proj_a.weight").to(dev)
                w_b = sr.get(f"{lp}.linear_attn.in_proj_b.weight").to(dev)
                w_cv = sr.get(f"{lp}.linear_attn.conv1d.weight").to(dev)
                a_log = sr.get(f"{lp}.linear_attn.A_log").to(dev)
                dt_b = sr.get(f"{lp}.linear_attn.dt_bias").to(dev)
                w_gn = sr.get(f"{lp}.linear_attn.norm.weight").to(dev)
            else:
                qn = sr.get(f"{lp}.self_attn.q_norm.weight").to(dev)
                kn = sr.get(f"{lp}.self_attn.k_norm.weight").to(dev)
            w_r = sr.get(f"{lp}.mlp.gate.weight").to(dev)
            w_shg = sr.get(f"{lp}.mlp.shared_expert_gate.weight").to(dev)

            ple_embs = None
            if li == 1:
                print("  [L01] Gathering PLE N-gram embeddings...", flush=True)
                ng_ids = hf_ngram_ids(cal_ids, mult, vsz, offs, eos_id)
                ple_embs = gather_ngram_rows(sr, ng_ids, Path(args.ngram_bf16) if args.ngram_bf16 else None)
                ple_wk = sr.get(f"{lp}.ple.key_proj.weight").to(dev)
                ple_wv = sr.get(f"{lp}.ple.value_proj.weight").to(dev)
                ple_nk = sr.get(f"{lp}.ple.norm_key.weight").to(dev)
                ple_nq = sr.get(f"{lp}.ple.norm_query.weight").to(dev)
                ple_nc = sr.get(f"{lp}.ple.norm_conv.weight").to(dev)
                ple_cv = sr.get(f"{lp}.ple.conv1d.weight").to(dev)

            if need_solve:
                h_exp_in_lo.zero_()
                h_exp_in_hi.zero_()
                h_exp_dn.zero_()
                eff_cnt_gpu.zero_()
                h_ahc_dn.zero_()
                h_ahc_up.zero_()
                h_attn_in.zero_()
                h_attn_out.zero_()
                h_mhc_dn.zero_()
                h_mhc_up.zero_()
                h_moe_in_layer.zero_()
                h_sh_dn.zero_()
                n_tok_valid = 0

            for s0 in range(0, s_cnt, mb):
                s1 = min(s_cnt, s0 + mb)
                b = s1 - s0
                hb = h_cpu[s0:s1].to(dev)

                if li == 1:
                    pe = ple_embs[s0:s1].to(dev)
                    kn_p = gemma_rmsnorm(F.linear(pe, ple_wk), ple_nk, 1e-6, group_size=2048).unflatten(-1, (4, 2048))
                    v_p = F.linear(pe, ple_wv).unsqueeze(-2)
                    qn_p = gemma_rmsnorm(hb, ple_nq, 1e-6, group_size=2048).unflatten(-1, (4, 2048))
                    gv = (torch.sigmoid((qn_p * kn_p).sum(dim=-1, keepdim=True) * (2048.0 ** -0.5)) * v_p).flatten(-2)
                    gvn = gemma_rmsnorm(gv, ple_nc, 1e-6, group_size=2048)
                    cv_out = F.conv1d(F.pad(gvn.transpose(1, 2), (9, 0)), ple_cv, dilation=3, groups=8192).transpose(1, 2)
                    hb = hb + gv + F.silu(cv_out)

                hn = gemma_rmsnorm(hb, ahc_n, 1e-6, group_size=2048)
                lr_a = F.silu(F.linear(hn, ahc_d) / 4.0)
                up_a = torch.sigmoid(F.linear(lr_a, ahc_u)).unflatten(-1, (4, 2048))
                mixed = (up_a * hn.unflatten(-1, (4, 2048))).mean(dim=-2)
                inj = 2.0 * torch.sigmoid(F.linear(hn, ahc_i) / 4.0)

                if need_solve:
                    hn_v = rotate_had_noperm(hn[:, 1:].reshape(-1, 8192).float(), signs_map[8192])
                    h_ahc_dn.add_((hn_v.T @ hn_v).double())
                    lr_v = rotate_had_noperm(lr_a[:, 1:].reshape(-1, 256).float(), signs_map[256])
                    h_ahc_up.add_((lr_v.T @ lr_v).double())
                    mx_v = rotate_had_noperm(mixed[:, 1:].reshape(-1, 2048).float(), signs_map[2048])
                    h_attn_in.add_((mx_v.T @ mx_v).double())
                    del hn_v, lr_v, mx_v

                if is_gdn:
                    qkv = F.silu(
                        F.conv1d(F.pad(F.linear(mixed, w_qkv).transpose(1, 2), (3, 0)), w_cv, groups=8192).transpose(1, 2)
                    )
                    z = F.linear(mixed, w_z).view(b, seq_t, 32, 128)
                    a = F.linear(mixed, w_a)
                    b_g = F.linear(mixed, w_b)
                    beta = torch.sigmoid(b_g.float())
                    g = -a_log.float().exp() * F.softplus(a.float() + dt_b.float())
                    q_g, k_g, v_g = torch.split(qkv, [2048, 2048, 4096], dim=-1)
                    q_g = F.normalize(q_g.view(b, seq_t, 16, 128).float(), p=2, dim=-1, eps=1e-6) * (128.0 ** -0.5)
                    k_g = F.normalize(k_g.view(b, seq_t, 16, 128).float(), p=2, dim=-1, eps=1e-6)
                    v_g = v_g.view(b, seq_t, 32, 128).float()
                    q_g = q_g.repeat_interleave(2, dim=2)
                    k_g = k_g.repeat_interleave(2, dim=2)
                    state = torch.zeros(b, 32, 128, 128, device=dev, dtype=torch.float32)
                    outs = torch.empty(b, seq_t, 32, 128, device=dev, dtype=torch.float32)
                    for t_idx in range(seq_t):
                        qt, kt, vt = q_g[:, t_idx], k_g[:, t_idx], v_g[:, t_idx]
                        gt = g[:, t_idx].exp()[:, :, None, None]
                        bt = beta[:, t_idx][:, :, None]
                        state = state * gt
                        kv_mem = (state * kt[:, :, :, None]).sum(dim=2)
                        delta = (vt - kv_mem) * bt
                        state = state + kt[:, :, :, None] * delta[:, :, None, :]
                        outs[:, t_idx] = (state * qt[:, :, :, None]).sum(dim=2)
                    y_pre_o = rmsnorm_gated(outs.to(mixed.dtype), w_gn, z, eps=1e-6, act="sigmoid").reshape(b, seq_t, 4096)
                else:
                    cos = cos1.expand(b, -1, -1)
                    sin = sin1.expand(b, -1, -1)
                    qg = F.linear(mixed, w_q).view(b, seq_t, 16, 512)
                    q, gate = torch.chunk(qg, 2, dim=-1)
                    gate = gate.reshape(b, seq_t, 4096)
                    q = apply_partial_rope(gemma_rmsnorm(q, qn, 1e-6).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
                    k = apply_partial_rope(
                        gemma_rmsnorm(F.linear(mixed, w_k).view(b, seq_t, 2, 256), kn, 1e-6).transpose(1, 2),
                        cos.unsqueeze(1),
                        sin.unsqueeze(1),
                    )
                    v = F.linear(mixed, w_v).view(b, seq_t, 2, 256).transpose(1, 2)
                    ao = F.scaled_dot_product_attention(
                        q, k.repeat_interleave(8, 1), v.repeat_interleave(8, 1), is_causal=True, scale=256.0 ** -0.5
                    )
                    y_pre_o = ao.transpose(1, 2).reshape(b, seq_t, 4096) * torch.sigmoid(gate)

                if need_solve:
                    yo_v = rotate_had_noperm(y_pre_o[:, 1:].reshape(-1, 4096).float(), signs_map[4096])
                    h_attn_out.add_((yo_v.T @ yo_v).double())
                    del yo_v
                attn_out = F.linear(y_pre_o, w_ao)
                hb = hb + (attn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

                hn = gemma_rmsnorm(hb, mhc_n, 1e-6, group_size=2048)
                lr_m = F.silu(F.linear(hn, mhc_d) / 4.0)
                up_m = torch.sigmoid(F.linear(lr_m, mhc_u)).unflatten(-1, (4, 2048))
                mixed = (up_m * hn.unflatten(-1, (4, 2048))).mean(dim=-2)
                inj = 2.0 * torch.sigmoid(F.linear(hn, mhc_i) / 4.0)

                if need_solve:
                    hn_v = rotate_had_noperm(hn[:, 1:].reshape(-1, 8192).float(), signs_map[8192])
                    h_mhc_dn.add_((hn_v.T @ hn_v).double())
                    lr_v = rotate_had_noperm(lr_m[:, 1:].reshape(-1, 256).float(), signs_map[256])
                    h_mhc_up.add_((lr_v.T @ lr_v).double())
                    del hn_v, lr_v

                xf = mixed.reshape(-1, 2048)
                sh_act = F.silu(F.linear(xf, w_sg)) * F.linear(xf, w_su)
                sh_out = torch.sigmoid(F.linear(xf, w_shg)) * F.linear(sh_act, w_sd)
                r_probs_all = F.softmax(F.linear(xf, w_r), dim=-1, dtype=torch.float32)

                if need_solve:
                    valid_idx = (torch.arange(b * seq_t, device=dev) % seq_t) != 0
                    xf_v = xf[valid_idx]
                    xr_v = rotate_had_noperm(xf_v.float(), signs_map[2048])
                    h_moe_in_layer.add_((xr_v.T @ xr_v).double())
                    sha_v = rotate_had_noperm(sh_act[valid_idx].float(), signs_map[512])
                    h_sh_dn.add_((sha_v.T @ sha_v).double())
                    n_tok_valid += int(xf_v.shape[0])

                    rp_v = r_probs_all[valid_idx]
                    top32_p, top32_e = torch.topk(rp_v, 32, dim=-1)
                    flat_e32 = top32_e.reshape(-1)
                    flat_t32 = torch.arange(xf_v.shape[0], device=dev).repeat_interleave(32)
                    flat_p32 = top32_p.reshape(-1)
                    ord32 = torch.argsort(flat_e32)
                    se32, st32, sp32 = flat_e32[ord32], flat_t32[ord32], flat_p32[ord32]
                    cnt32 = torch.bincount(se32, minlength=256).cpu().tolist()
                    pos32 = 0
                    for e, c in enumerate(cnt32):
                        if c == 0:
                            continue
                        ts = st32[pos32 : pos32 + c]
                        ps = sp32[pos32 : pos32 + c]
                        pos32 += c
                        eff_cnt_gpu[e] += ps.sum()
                        xe_r = xr_v[ts]
                        wxe_r = xe_r * ps[:, None]
                        if e < 128:
                            h_exp_in_lo[e].add_(wxe_r.T @ xe_r)
                        else:
                            h_exp_in_hi[e - 128].add_(wxe_r.T @ xe_r)
                        gu = F.linear(xf_v[ts], w_egu[e])
                        g1, u1 = gu.chunk(2, dim=-1)
                        he_r = rotate_had_noperm((F.silu(g1) * u1).float(), signs_map[512])
                        h_exp_dn[e].add_((he_r * ps[:, None]).T @ he_r)

                topk_w, topk_i = torch.topk(r_probs_all, 8, dim=-1)
                topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(xf.dtype)
                moe_out = torch.zeros_like(xf)
                fe8 = topk_i.reshape(-1)
                ft8 = torch.arange(xf.shape[0], device=dev).repeat_interleave(8)
                fw8 = topk_w.reshape(-1)
                ord8 = torch.argsort(fe8)
                se8, st8, sw8 = fe8[ord8], ft8[ord8], fw8[ord8]
                cnt8 = torch.bincount(se8, minlength=256).cpu().tolist()
                pos8 = 0
                for e, c in enumerate(cnt8):
                    if c == 0:
                        continue
                    ts = st8[pos8 : pos8 + c]
                    ws = sw8[pos8 : pos8 + c]
                    pos8 += c
                    gu = F.linear(xf[ts], w_egu[e])
                    g1, u1 = gu.chunk(2, dim=-1)
                    y = F.linear(F.silu(g1) * u1, w_edn[e]) * ws[:, None]
                    moe_out.index_add_(0, ts, y.to(moe_out.dtype))
                hb = hb + ((moe_out + sh_out).reshape(b, seq_t, 2048).unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
                h_cpu[s0:s1] = hb.cpu()

            if li == 1:
                del ple_embs, ple_wk, ple_wv, ple_nk, ple_nq, ple_nc, ple_cv

            if not need_solve:
                print(f"  [L{li:02d}] Forward-only done in {time.monotonic() - t_l:4.1f}s", flush=True)
                del w_egu, w_edn
                continue

            h_ahc_dn_c = (h_ahc_dn / n_tok_valid).cpu()
            h_ahc_up_c = (h_ahc_up / n_tok_valid).cpu()
            h_attn_in_c = (h_attn_in / n_tok_valid).cpu()
            h_attn_out_c = (h_attn_out / n_tok_valid).cpu()
            h_mhc_dn_c = (h_mhc_dn / n_tok_valid).cpu()
            h_mhc_up_c = (h_mhc_up / n_tok_valid).cpu()
            h_moe_in_c = (h_moe_in_layer / n_tok_valid).cpu()
            h_sh_dn_c = (h_sh_dn / n_tok_valid).cpu()
            eff_cnt_c = eff_cnt_gpu.cpu().double()
            t_hess = time.monotonic() - t_l
        else:
            h_ahc_dn_c = h_ahc_up_c = h_attn_in_c = h_attn_out_c = None
            h_mhc_dn_c = h_mhc_up_c = h_moe_in_c = h_sh_dn_c = None
            eff_cnt_c = None

        save_tensors = {}

        def add_packed(name: str, res_dict: dict):
            for bits, d in res_dict.items():
                pfx = f"{name}.x{bits}"
                save_tensors[f"{pfx}.q_pack"] = d["q_pack"]
                save_tensors[f"{pfx}.u_pack"] = d["u_pack"]
                save_tensors[f"{pfx}.d_row"] = d["d_row"]

        r, _ = solve_linear_single(ahc_d, h_ahc_dn_c, signs_map[8192], 0.05, dev, (4,))
        add_packed(f"{lp}.attn_hyper_connection.input_mix_weight_down", r)
        r, _ = solve_linear_single(ahc_u, h_ahc_up_c, signs_map[256], 0.05, dev, (4,))
        add_packed(f"{lp}.attn_hyper_connection.input_mix_weight_up", r)
        r, _ = solve_linear_single(mhc_d, h_mhc_dn_c, signs_map[8192], 0.05, dev, (4,))
        add_packed(f"{lp}.mlp_hyper_connection.input_mix_weight_down", r)
        r, _ = solve_linear_single(mhc_u, h_mhc_up_c, signs_map[256], 0.05, dev, (4,))
        add_packed(f"{lp}.mlp_hyper_connection.input_mix_weight_up", r)

        if is_gdn:
            r, u_ai = solve_linear_single(w_qkv, h_attn_in_c, signs_map[2048], 0.05, dev, (4,))
            add_packed(f"{lp}.linear_attn.in_proj_qkv", r)
            r, _ = solve_linear_single(w_z, h_attn_in_c, signs_map[2048], 0.05, dev, (4,), u_cached=u_ai)
            add_packed(f"{lp}.linear_attn.in_proj_z", r)
            r, _ = solve_linear_single(w_ao, h_attn_out_c, signs_map[4096], 0.05, dev, (4,))
            add_packed(f"{lp}.linear_attn.out_proj", r)
        else:
            r, u_ai = solve_linear_single(w_q, h_attn_in_c, signs_map[2048], 0.05, dev, (4,))
            add_packed(f"{lp}.self_attn.q_proj", r)
            r, _ = solve_linear_single(w_k, h_attn_in_c, signs_map[2048], 0.05, dev, (4,), u_cached=u_ai)
            add_packed(f"{lp}.self_attn.k_proj", r)
            r, _ = solve_linear_single(w_v, h_attn_in_c, signs_map[2048], 0.05, dev, (4,), u_cached=u_ai)
            add_packed(f"{lp}.self_attn.v_proj", r)
            r, _ = solve_linear_single(w_ao, h_attn_out_c, signs_map[4096], 0.05, dev, (4,))
            add_packed(f"{lp}.self_attn.o_proj", r)

        r, u_mi = solve_linear_single(w_sg, h_moe_in_c, signs_map[2048], 0.10, dev, (4,))
        add_packed(f"{lp}.mlp.shared_expert.gate_proj", r)
        r, _ = solve_linear_single(w_su, h_moe_in_c, signs_map[2048], 0.10, dev, (4,), u_cached=u_mi)
        add_packed(f"{lp}.mlp.shared_expert.up_proj", r)
        r, _ = solve_linear_single(w_sd, h_sh_dn_c, signs_map[512], 0.25, dev, (4,))
        add_packed(f"{lp}.mlp.shared_expert.down_proj", r)

        t_dense = time.monotonic() - t_l - t_hess

        if use_gptq:
            r_gu = solve_experts_fast(
                w_egu, h_exp_in_halves, eff_cnt_c, h_moe_in_c, signs_map[2048], 0.05, dev, (4, 3),
                chunk_size=args.expert_chunk_gate_up,
            )
            r_dn = solve_experts_fast(
                w_edn, h_exp_dn_halves, eff_cnt_c, h_sh_dn_c, signs_map[512], 0.15, dev, (4, 3),
                chunk_size=args.expert_chunk_down,
            )
        else:
            r_gu = solve_experts_rtn(w_egu, signs_map[2048], dev, (4, 3), chunk_size=32)
            r_dn = solve_experts_rtn(w_edn, signs_map[512], dev, (4, 3), chunk_size=64)

        for bits in (4, 3):
            save_tensors[f"{lp}.mlp.experts.gate_up_proj.x{bits}.q_pack"] = r_gu[bits]["q_pack"]
            save_tensors[f"{lp}.mlp.experts.gate_up_proj.x{bits}.u_pack"] = r_gu[bits]["u_pack"]
            save_tensors[f"{lp}.mlp.experts.gate_up_proj.x{bits}.d_row"] = r_gu[bits]["d_row"]
            save_tensors[f"{lp}.mlp.experts.down_proj.x{bits}.q_pack"] = r_dn[bits]["q_pack"]
            save_tensors[f"{lp}.mlp.experts.down_proj.x{bits}.u_pack"] = r_dn[bits]["u_pack"]
            save_tensors[f"{lp}.mlp.experts.down_proj.x{bits}.d_row"] = r_dn[bits]["d_row"]

        gptq_cnt4 = r_gu[4]["gptq_cnt"]
        gptq_cnt3 = r_gu[3]["gptq_cnt"]
        del r_gu, r_dn, w_egu, w_edn

        if bg_save_fut is not None:
            bg_save_fut.result()

        def _bg_save(tensors_d, final_p):
            tmp_p = final_p.with_suffix(".tmp")
            save_safetensors(tensors_d, str(tmp_p))
            os.replace(tmp_p, final_p)
            tensors_d.clear()

        bg_save_fut = bg_save_ex.submit(_bg_save, save_tensors, out_path)

        tot_s = time.monotonic() - t_l
        stats[f"layer_{li:02d}"] = {
            "hess_s": round(t_hess, 1),
            "dense_s": round(t_dense, 1),
            "total_s": round(tot_s, 1),
            "gptq4": gptq_cnt4,
            "gptq3": gptq_cnt3,
        }
        print(
            f"  [L{li:02d}] DONE in {tot_s:5.1f}s (hess={t_hess:4.1f}s dense={t_dense:4.1f}s "
            f"exp={tot_s - t_hess - t_dense:4.1f}s) | gptq4={gptq_cnt4}/256 gptq3={gptq_cnt3}/256",
            flush=True,
        )

    if bg_save_fut is not None:
        bg_save_fut.result()
    bg_save_ex.shutdown(wait=True)

    # Tail: Final HC mixer + Shadow XeBit4 draft lm_head + MTP layer 0.
    tail_path = layer_dir / "tail_and_mtp.safetensors"
    if (not args.skip_tail) and (args.force or not tail_path.exists()):
        print("\n=== [TAIL] Final HC Mixer + Shadow XeBit4 draft lm_head + MTP Layer 0 ===", flush=True)
        t_tail = time.monotonic()
        tail_tensors = {}
        fhc_d = sr.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight").to(dev)
        fhc_u = sr.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight").to(dev)

        if use_gptq:
            fhc_n = sr.get("model.language_model.hyper_connection_mixer.hc_norm.weight").to(dev)
            h_ahc_dn.zero_()
            h_ahc_up.zero_()
            h_attn_in.zero_()
            n_v = 0
            for s0 in range(0, s_cnt, mb):
                s1 = min(s_cnt, s0 + mb)
                hb = h_cpu[s0:s1].to(dev)
                hn = gemma_rmsnorm(hb, fhc_n, 1e-6, group_size=2048)
                lr = F.silu(F.linear(hn, fhc_d) / 4.0)
                up = torch.sigmoid(F.linear(lr, fhc_u)).unflatten(-1, (4, 2048))
                mx = (up * hn.unflatten(-1, (4, 2048))).mean(dim=-2)
                hn_v = rotate_had_noperm(hn[:, 1:].reshape(-1, 8192).float(), signs_map[8192])
                h_ahc_dn.add_((hn_v.T @ hn_v).double())
                lr_v = rotate_had_noperm(lr[:, 1:].reshape(-1, 256).float(), signs_map[256])
                h_ahc_up.add_((lr_v.T @ lr_v).double())
                mx_v = rotate_had_noperm(mx[:, 1:].reshape(-1, 2048).float(), signs_map[2048])
                h_attn_in.add_((mx_v.T @ mx_v).double())
                n_v += int(mx_v.shape[0])
            h_f_dn_c = (h_ahc_dn / n_v).cpu()
            h_f_up_c = (h_ahc_up / n_v).cpu()
            h_lmh_c = (h_attn_in / n_v).cpu()
        else:
            h_f_dn_c = h_f_up_c = h_lmh_c = None

        for nm, w, hc, k in [
            ("model.language_model.hyper_connection_mixer.input_mix_weight_down", fhc_d, h_f_dn_c, 8192),
            ("model.language_model.hyper_connection_mixer.input_mix_weight_up", fhc_u, h_f_up_c, 256),
        ]:
            res, _ = solve_linear_single(w, hc, signs_map[k], 0.05, dev, (4,))
            for role in ("q_pack", "u_pack", "d_row"):
                tail_tensors[f"{nm}.x4.{role}"] = res[4][role]

        print("  Packing shadow XeBit4 draft lm_head...", flush=True)
        lm_w = sr.get("lm_head.weight")
        vocab_n = lm_w.shape[0]
        lm_q4 = torch.empty((2048 // 8, vocab_n), dtype=torch.int32)
        lm_u4 = torch.empty((2048 // 64, vocab_n), dtype=torch.uint16)
        lm_d4 = torch.empty((vocab_n,), dtype=torch.float32)
        u_lmh_cached = compute_cholesky_u(h_lmh_c, damp=0.05) if h_lmh_c is not None else None
        for v0 in range(0, vocab_n, 16384):
            v1 = min(vocab_n, v0 + 16384)
            res, _ = solve_linear_single(lm_w[v0:v1], h_lmh_c, signs_map[2048], 0.05, dev, (4,), u_cached=u_lmh_cached)
            lm_q4[:, v0:v1] = res[4]["q_pack"]
            lm_u4[:, v0:v1] = res[4]["u_pack"]
            lm_d4[v0:v1] = res[4]["d_row"]
        tail_tensors["lm_head_draft.x4.q_pack"] = lm_q4
        tail_tensors["lm_head_draft.x4.u_pack"] = lm_u4
        tail_tensors["lm_head_draft.x4.d_row"] = lm_d4

        print("  Packing MTP layer 0 (dense XeBit4 + experts XeBit4 & XeBit3)...", flush=True)
        for nm, k in [
            ("mtp.layers.0.self_attn.q_proj", 2048),
            ("mtp.layers.0.self_attn.k_proj", 2048),
            ("mtp.layers.0.self_attn.v_proj", 2048),
            ("mtp.layers.0.self_attn.o_proj", 4096),
            ("mtp.layers.0.mlp.shared_expert.gate_proj", 2048),
            ("mtp.layers.0.mlp.shared_expert.up_proj", 2048),
            ("mtp.layers.0.mlp.shared_expert.down_proj", 512),
            ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down", 8192),
            ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up", 256),
            ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down", 8192),
            ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up", 256),
            ("mtp.hyper_connection_mixer.input_mix_weight_down", 8192),
            ("mtp.hyper_connection_mixer.input_mix_weight_up", 256),
            ("mtp.fc_embedding", 2048),
            ("mtp.fc_hidden", 2048),
        ]:
            w = sr.get(f"{nm}.weight")
            wr = rotate_had_noperm(w.to(dev, dtype=torch.float32), signs_map[k])
            dr, qr, ur, _ = rtn_g16_solve(wr, 4)
            qp, up = pack_xebit4_batch(qr.unsqueeze(0), ur.unsqueeze(0))
            tail_tensors[f"{nm}.x4.q_pack"] = qp[0].cpu()
            tail_tensors[f"{nm}.x4.u_pack"] = up[0].cpu()
            tail_tensors[f"{nm}.x4.d_row"] = dr.cpu()

        for proj, k, n in [("gate_up_proj", 2048, 1024), ("down_proj", 512, 2048)]:
            we = sr.get(f"mtp.layers.0.mlp.experts.{proj}")
            for bits in (4, 3):
                rows_q = (k // 8) if bits == 4 else (3 * (k // 32))
                q_all = torch.empty((256, rows_q, n), dtype=torch.int32)
                u_all = torch.empty((256, k // 64, n), dtype=torch.uint16)
                d_all = torch.empty((256, n), dtype=torch.float32)
                for e0 in range(0, 256, 32):
                    e1 = e0 + 32
                    wr = rotate_had_noperm(we[e0:e1].to(dev, dtype=torch.float32).reshape(32 * n, k), signs_map[k])
                    dr, qr, ur, _ = rtn_g16_solve(wr, bits)
                    qr = qr.view(32, n, k)
                    ur = ur.view(32, n, k // GROUP_SIZE)
                    dr = dr.view(32, n)
                    qp, up = pack_xebit4_batch(qr, ur) if bits == 4 else pack_xebit3_batch(qr, ur)
                    q_all[e0:e1], u_all[e0:e1], d_all[e0:e1] = qp.cpu(), up.cpu(), dr.cpu()
                tail_tensors[f"mtp.layers.0.mlp.experts.{proj}.x{bits}.q_pack"] = q_all
                tail_tensors[f"mtp.layers.0.mlp.experts.{proj}.x{bits}.u_pack"] = u_all
                tail_tensors[f"mtp.layers.0.mlp.experts.{proj}.x{bits}.d_row"] = d_all

        tmp_t = tail_path.with_suffix(".tmp")
        save_safetensors(tail_tensors, str(tmp_t))
        os.replace(tmp_t, tail_path)
        print(f"  Saved {tail_path} in {time.monotonic() - t_tail:.1f}s", flush=True)

    stats_file = stage_dir / f"quant_stats_{args.start_layer}_{args.end_layer}.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"\n=== [STAGE DONE] layers [{args.start_layer}..{args.end_layer}) in {time.monotonic() - t_all:.1f}s ===", flush=True)
    sr.close()


# ---------------------------------------------------------------------------
# Stage 2 (optional): Assemble base XeBit4 checkpoint from stage_dir/layers/
# ---------------------------------------------------------------------------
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


def assemble_base_xebit4(bf16_dir: Path, stage_dir: Path, out_dir: Path) -> None:
    """Assemble a base XeBit4 checkpoint (all dense/shared/MoE in XeBit4, BF16 HC/lm_head/embed)."""
    print(f"\n=== [ASSEMBLE base XeBit4] -> {out_dir} ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    layer_dir = stage_dir / "layers"
    sr = ShardReader(bf16_dir, max_open=2)

    for fn in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja", "LICENSE"):
        src = bf16_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)
    for src_rel, dst_name in (
        ("tokenizer-compat/tokenizer.json", "tokenizer.json"),
        ("tokenizer-compat/chat_template.jinja", "chat_template.jinja"),
    ):
        src = bf16_dir / src_rel
        if src.is_file():
            shutil.copy2(src, out_dir / dst_name)

    with open(out_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["quantization_config"] = {
        "quant_method": "hf_int4_g16",
        "format_version": "xebit_qwen4/1",
        "tier": "XeBit4",
        "group_size": GROUP_SIZE,
        "had_block": HAD_BLOCK,
        "had_seed": HAD_SEED,
        "hadamard_sign_sha256": {str(k): sign_sha256_for_k(k, HAD_SEED) for k in (256, 512, 2048, 4096, 8192)},
        "mtp_convention": {"grouped_2048": True, "pos_shift": 1},
        "dense_bits": {"gdn": 4, "qsa": 4, "shared": 4, "hc": 16},
        "moe_bits": {"gate_up": 4, "down": 4},
        "mtp_moe_bits": 4,
        "shadow_draft_lm_head_bits": 4,
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    weight_map: dict[str, str] = {}
    tensor_manifest: dict[str, dict] = {}
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_idx = 1
    shard_tmp_names: list[str] = []
    total_bytes = 0

    def flush_shard() -> None:
        nonlocal shard_tensors, shard_bytes, shard_idx
        if not shard_tensors:
            return
        tmp_fn = f"model-TMP-{shard_idx:05d}.safetensors"
        save_safetensors(shard_tensors, str(out_dir / tmp_fn))
        for k in shard_tensors:
            weight_map[k] = tmp_fn
        shard_tmp_names.append(tmp_fn)
        print(f"  Wrote shard {shard_idx} ({len(shard_tensors)} tensors, {shard_bytes / (1024 ** 3):.2f} GiB)", flush=True)
        shard_tensors = {}
        shard_bytes = 0
        shard_idx += 1

    def emit(name: str, t: torch.Tensor) -> None:
        nonlocal shard_bytes, total_bytes
        tc = t.detach().cpu().contiguous()
        nb = tc.numel() * tc.element_size()
        if shard_bytes > 0 and shard_bytes + nb > SHARD_LIMIT_BYTES:
            flush_shard()
        shard_tensors[name] = tc
        shard_bytes += nb
        total_bytes += nb
        tensor_manifest[name] = {"dtype": str(tc.dtype), "shape": list(tc.shape), "sha256": sha256_tensor(tc)}

    def emit_packed(fh, name: str, bits: int) -> None:
        for role in ("q_pack", "u_pack", "d_row"):
            emit(f"{name}.{role}", fh.get_tensor(f"{name}.x{bits}.{role}"))

    emit("model.language_model.embed_tokens.weight", sr.get("model.language_model.embed_tokens.weight"))
    emit("lm_head.weight", sr.get("lm_head.weight"))
    emit("model.language_model.hyper_connection_mixer.hc_norm.weight", sr.get("model.language_model.hyper_connection_mixer.hc_norm.weight"))
    emit("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", sr.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"))
    emit("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", sr.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"))

    with safe_open(str(layer_dir / "tail_and_mtp.safetensors"), framework="pt", device="cpu") as tfh:
        emit_packed(tfh, "lm_head_draft", 4)
        for k in (
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.hyper_connection_mixer.hc_norm.weight",
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
            "mtp.layers.0.mlp.gate.weight",
            "mtp.layers.0.mlp.shared_expert_gate.weight",
        ):
            emit(k, sr.get(k))
        for nm in (
            "mtp.fc_embedding",
            "mtp.fc_hidden",
            "mtp.hyper_connection_mixer.input_mix_weight_down",
            "mtp.hyper_connection_mixer.input_mix_weight_up",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_up",
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down",
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",
            "mtp.layers.0.self_attn.q_proj",
            "mtp.layers.0.self_attn.k_proj",
            "mtp.layers.0.self_attn.v_proj",
            "mtp.layers.0.self_attn.o_proj",
            "mtp.layers.0.mlp.shared_expert.gate_proj",
            "mtp.layers.0.mlp.shared_expert.up_proj",
            "mtp.layers.0.mlp.shared_expert.down_proj",
        ):
            emit_packed(tfh, nm, 4)
        emit_packed(tfh, "mtp.layers.0.mlp.experts.gate_up_proj", 4)
        emit_packed(tfh, "mtp.layers.0.mlp.experts.down_proj", 4)

    for li in range(40):
        lp = f"model.language_model.layers.{li}"
        is_gdn = (li % 4) != 3
        with safe_open(str(layer_dir / f"layer_{li:02d}.safetensors"), framework="pt", device="cpu") as fh:
            if li == 1:
                for pk in (
                    "ple.key_proj.weight",
                    "ple.value_proj.weight",
                    "ple.conv1d.weight",
                    "ple.norm_key.weight",
                    "ple.norm_query.weight",
                    "ple.norm_conv.weight",
                    "ple.ple_embedding.layer_multipliers",
                    "ple.ple_embedding.ngram_heads_offsets",
                    "ple.ple_embedding.ngram_heads_vocab_sizes",
                ):
                    emit(f"{lp}.{pk}", sr.get(f"{lp}.{pk}"))

            for hc_sub in ("attn_hyper_connection", "mlp_hyper_connection"):
                emit(f"{lp}.{hc_sub}.hc_norm.weight", sr.get(f"{lp}.{hc_sub}.hc_norm.weight"))
                emit(f"{lp}.{hc_sub}.block_inject_weight.weight", sr.get(f"{lp}.{hc_sub}.block_inject_weight.weight"))
                emit(f"{lp}.{hc_sub}.input_mix_weight_down.weight", sr.get(f"{lp}.{hc_sub}.input_mix_weight_down.weight"))
                emit(f"{lp}.{hc_sub}.input_mix_weight_up.weight", sr.get(f"{lp}.{hc_sub}.input_mix_weight_up.weight"))

            if is_gdn:
                for k in ("in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight"):
                    emit(f"{lp}.linear_attn.{k}", sr.get(f"{lp}.linear_attn.{k}"))
                for proj in ("in_proj_qkv", "in_proj_z", "out_proj"):
                    emit_packed(fh, f"{lp}.linear_attn.{proj}", 4)
            else:
                for k in (
                    "q_norm.weight",
                    "k_norm.weight",
                    "indexer.index_qk_proj.weight",
                    "indexer.q_layernorm.weight",
                    "indexer.k_layernorm.weight",
                ):
                    emit(f"{lp}.self_attn.{k}", sr.get(f"{lp}.self_attn.{k}"))
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    emit_packed(fh, f"{lp}.self_attn.{proj}", 4)

            emit(f"{lp}.mlp.gate.weight", sr.get(f"{lp}.mlp.gate.weight"))
            emit(f"{lp}.mlp.shared_expert_gate.weight", sr.get(f"{lp}.mlp.shared_expert_gate.weight"))
            for proj in ("gate_proj", "up_proj", "down_proj"):
                emit_packed(fh, f"{lp}.mlp.shared_expert.{proj}", 4)

            emit_packed(fh, f"{lp}.mlp.experts.gate_up_proj", 4)
            emit_packed(fh, f"{lp}.mlp.experts.down_proj", 4)

    flush_shard()
    n_sh = len(shard_tmp_names)
    final_map: dict[str, str] = {}
    file_manifest: dict[str, dict] = {}
    for idx_s, old_name in enumerate(shard_tmp_names, 1):
        new_name = f"model-{idx_s:05d}-of-{n_sh:05d}.safetensors"
        p_new = out_dir / new_name
        (out_dir / old_name).rename(p_new)
        file_manifest[new_name] = {"bytes": p_new.stat().st_size, "sha256": sha256_file(p_new)}
        for k, v in weight_map.items():
            if v == old_name:
                final_map[k] = new_name

    with open(out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_bytes, "tier": "XeBit4"}, "weight_map": final_map}, f, indent=2)
    with open(out_dir / "tensor_sha256_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "tier": "XeBit4",
                "num_tensors": len(tensor_manifest),
                "tensors": tensor_manifest,
                "files": file_manifest,
            },
            f,
            indent=2,
        )
    print(f"=== [ASSEMBLE DONE] {len(tensor_manifest)} tensors across {n_sh} shards -> {out_dir} ===", flush=True)
    sr.close()


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Quantize Qwen4-35B-A3B BF16 into staged XeBit4/XeBit3 tensors and optionally assemble a base XeBit4 checkpoint."
    )
    ap.add_argument("--bf16-dir", type=Path, required=True, help="Path to upstream Hugging Face Qwen/Qwen4-35B-A3B BF16 directory.")
    ap.add_argument("--stage-dir", type=Path, required=True, help="Working directory for staged per-layer safetensors (layers/layer_00..39 + tail_and_mtp).")
    ap.add_argument(
        "--corpus-pt",
        type=Path,
        default=None,
        help="Optional pre-tokenized [S, T] calibration token IDs (.pt tensor or dict with cal_rows/input_ids) for GPTQ.",
    )
    ap.add_argument(
        "--rtn-only",
        action="store_true",
        help="Skip calibration forward/Hessians and use calibration-free Hadamard-128 + group-16 RTN.",
    )
    ap.add_argument(
        "--ngram-bf16",
        type=Path,
        default=None,
        help="Optional flat ngram_bf16.bin from export_qwen4_ngrams.py for fast Layer-1 PLE gather during GPTQ.",
    )
    ap.add_argument("--cal-seqs", type=int, default=128, help="Number of calibration sequences from --corpus-pt (default: 128).")
    ap.add_argument("--mb-seqs", type=int, default=8, help="Calibration forward microbatch size (default: 8).")
    ap.add_argument("--start-layer", type=int, default=0, help="First decoder layer to solve (inclusive, default: 0).")
    ap.add_argument("--end-layer", type=int, default=40, help="Last decoder layer to solve (exclusive, default: 40).")
    ap.add_argument("--skip-tail", action="store_true", help="Skip final HC mixer, shadow lm_head, and MTP layer 0.")
    ap.add_argument("--device", default="auto", help="Compute device: auto (default: xpu/cuda/cpu), xpu:0, cuda:0, or cpu.")
    ap.add_argument("--cpu-threads", type=int, default=4, help="CPU threads for background reverse-Cholesky (default: 4).")
    ap.add_argument("--force", action="store_true", help="Re-solve and overwrite existing staged layer files.")
    ap.add_argument(
        "--expert-chunk-gate-up",
        type=positive_int,
        default=64,
        help="Experts per GPTQ solve chunk for mlp.experts.gate_up_proj (default: 64). Chunking changes peak "
        "device memory only, not the result; 16 GB cards need about 8.",
    )
    ap.add_argument(
        "--expert-chunk-down",
        type=positive_int,
        default=256,
        help="Experts per GPTQ solve chunk for mlp.experts.down_proj (default: 256). Chunking changes peak "
        "device memory only, not the result; 16 GB cards need about 16.",
    )
    ap.add_argument(
        "--assemble-out",
        type=Path,
        default=None,
        help="If set, assemble a runnable base XeBit4 checkpoint into this directory after staging.",
    )
    ap.add_argument(
        "--assemble-only",
        action="store_true",
        help="Skip layer quantization and assemble --assemble-out directly from existing --stage-dir/layers.",
    )
    args = ap.parse_args()

    if not args.assemble_only:
        run_stage_quantize(args)
    if args.assemble_out is not None:
        assemble_base_xebit4(args.bf16_dir, args.stage_dir, args.assemble_out)
    elif args.assemble_only:
        raise SystemExit("--assemble-only requires --assemble-out <dir>.")


if __name__ == "__main__":
    main()
