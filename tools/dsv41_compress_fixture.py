#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Build a compressed DeepSeek-V4.1-Flash fixture from the mini checkpoint of tools/dsv41_reference.py.

It exercises the two opt-in contracts of docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md end to end:
  * XeBit3 (xebit3_g16_v1) routed experts: every MXFP4 expert is dequantized, rotated with the per-K Hadamard signs
    and re-quantized (plain round-to-nearest; this is a format fixture, not a quality recipe);
  * LM4 Engram tables: engram_layer_<L>_lm4.bin with 16 centroids fitted to the FP8 codes and the e8m0 scales kept.

Outputs in <out>/:
  model.safetensors, config.json          compressed checkpoint (dense tensors copied unchanged)
  engram_layer_<L>_lm4.bin                 one per Engram layer
  x3_ref.safetensors                       references: MoE output of layers 0-2 on the mini reference's FFN input rows
                                           ("layer<l>.moe_out"), and decoded bf16 Engram rows ("engram<li>.rows" /
                                           "engram<li>.ids")

  python3 tools/dsv41_compress_fixture.py --ref-dir <inference dir> --mini <out>/mini --out <out>/mini_x3lm4
"""
import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------------- Hadamard signs
class MT19937:
    """std::mt19937 with the single-integer seed (init_genrand)."""

    def __init__(self, seed):
        self.mt = [0] * 624
        self.i = 624
        self.mt[0] = seed & 0xFFFFFFFF
        for k in range(1, 624):
            self.mt[k] = (1812433253 * (self.mt[k - 1] ^ (self.mt[k - 1] >> 30)) + k) & 0xFFFFFFFF

    def __call__(self):
        if self.i >= 624:
            for k in range(624):
                y = (self.mt[k] & 0x80000000) | (self.mt[(k + 1) % 624] & 0x7FFFFFFF)
                self.mt[k] = self.mt[(k + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.i = 0
        y = self.mt[self.i]
        self.i += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF


def hadamard_signs(K, had_seed):
    """src/hadamard_signs.hpp make_hadamard_signs: int8 +-1, seed (had_seed * 100003 + K) mod 2^32."""
    g = MT19937((had_seed * 100003 + K) & 0xFFFFFFFF)
    s = np.array([(g() & 1) * 2 - 1 for _ in range(K)], dtype=np.int8)
    return s, hashlib.sha256(s.tobytes()).hexdigest()


def sylvester(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


H128 = torch.tensor(sylvester(128), dtype=torch.float64)


def rotate(x, signs):
    """x [..., K] -> per 128-block H128 (s * x) / sqrt(128) (float64)."""
    K = x.shape[-1]
    xs = x.double() * torch.tensor(signs, dtype=torch.float64)
    xb = xs.reshape(*x.shape[:-1], K // 128, 128)
    return (xb @ H128.T / np.sqrt(128.0)).reshape(x.shape)


# ------------------------------------------------------------------------------------------------- formats
FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float64)


def e8m0(b):
    b = b.to(torch.int32)
    return torch.where(b == 0, torch.tensor(2.0 ** -127, dtype=torch.float64), torch.pow(2.0, (b - 127).double()))


def mxfp4_dequant(w_i8, s_e8m0):
    u = w_i8.view(torch.uint8)
    vals = torch.stack([FP4[(u & 15).long()], FP4[(u >> 4).long()]], -1).flatten(-2)   # [N, K]
    return vals * e8m0(s_e8m0.view(torch.uint8)).repeat_interleave(32, -1)


def x3_quantize(w_rot):
    """Round-to-nearest xebit3_g16_v1 of rotated weights [N, K] -> q_pack [3K/32, N] i32, u_pack [K/64, N] i16, d_row [N]."""
    N, K = w_rot.shape
    g = w_rot.reshape(N, K // 16, 16)
    amax = g.abs().amax(-1)                                         # [N, G]
    d = (amax.amax(-1) / (4.0 * 16.0)).clamp_min(1e-30)              # [N]
    u = torch.clamp(torch.ceil(amax / (4.0 * d[:, None])) - 1, 0, 15)
    step = (u + 1) * d[:, None]
    q = torch.clamp(torch.round(g / step[..., None]) + 4, 0, 7).to(torch.int64)   # [N, G, 16]
    # pack: per 32-block b: word 0 = low 2 bits of weights 0-15, word 1 = of 16-31, word 2 = high bits (0-15 | 16-31 << 16)
    qb = q.reshape(N, K // 32, 32)
    lo = qb & 3
    hi = (qb >> 2) & 1
    sh2 = torch.arange(16, dtype=torch.int64) * 2
    sh1 = torch.arange(16, dtype=torch.int64)
    w0 = (lo[..., :16] << sh2).sum(-1)
    w1 = (lo[..., 16:] << sh2).sum(-1)
    w2 = (hi[..., :16] << sh1).sum(-1) | ((hi[..., 16:] << sh1).sum(-1) << 16)
    words = torch.stack([w0, w1, w2], -1).reshape(N, 3 * K // 32)   # [N, 3K/32]
    q_pack = (words.T.contiguous() & 0xFFFFFFFF).to(torch.int64)
    q_pack = torch.where(q_pack >= 2 ** 31, q_pack - 2 ** 32, q_pack).to(torch.int32)
    ug = u.to(torch.int64).reshape(N, K // 64, 4)
    upk = (ug << (torch.arange(4, dtype=torch.int64) * 4)).sum(-1)   # [N, K/64]
    u_pack = torch.where(upk >= 2 ** 15, upk - 2 ** 16, upk).T.contiguous().to(torch.int16)
    w_deq = ((q - 4).double() * step[..., None]).reshape(N, K)
    return q_pack, u_pack, d.float(), w_deq, step


def x3_dequant(q_pack, u_pack, d_row, K):
    """Reference decode of the stored tensors (independent of x3_quantize's intermediates)."""
    N = q_pack.shape[1]
    words = (q_pack.to(torch.int64) & 0xFFFFFFFF).T.reshape(N, K // 32, 3)
    r16 = torch.arange(16, dtype=torch.int64)
    lo = torch.cat([(words[..., 0:1] >> (2 * r16)) & 3, (words[..., 1:2] >> (2 * r16)) & 3], -1)
    hi = torch.cat([(words[..., 2:3] >> r16) & 1, (words[..., 2:3] >> (16 + r16)) & 1], -1)
    q = (lo | (hi << 2)).reshape(N, K)
    upk = (u_pack.to(torch.int64) & 0xFFFF).T                        # [N, K/64]
    u = ((upk[..., None] >> (torch.arange(4, dtype=torch.int64) * 4)) & 15).reshape(N, K // 16)
    step = (u + 1).double() * d_row.double()[:, None]
    return (q - 4).double() * step.repeat_interleave(16, -1)


# ------------------------------------------------------------------------------------------------- LM4
E4M3 = None


def e4m3_table():
    global E4M3
    if E4M3 is None:
        E4M3 = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).double()
    return E4M3


def fit_centroids(v, iters=30):
    """1-D Lloyd-Max with 16 levels on a sample of values."""
    v = np.sort(v.astype(np.float64))
    c = np.quantile(v, (np.arange(16) + 0.5) / 16)
    for _ in range(iters):
        t = (c[:-1] + c[1:]) / 2
        idx = np.searchsorted(t, v)
        for k in range(16):
            sel = v[idx == k]
            if sel.size:
                c[k] = sel.mean()
        c = np.sort(c)
    c = c.astype(np.float32)
    for k in range(1, 16):   # strictly ascending in fp32
        if not c[k] > c[k - 1]:
            c[k] = np.nextafter(c[k - 1], np.float32(np.inf))
    return c


def write_lm4(path, layer_id, codes_u8, scales_u8, cent):
    rows = codes_u8.shape[0]
    vals = e4m3_table()[codes_u8.long()].numpy()                    # [rows, 256] in e4m3 units
    t = (cent[:-1].astype(np.float64) + cent[1:].astype(np.float64)) / 2
    idx = np.searchsorted(t, vals).astype(np.uint8)
    packed = (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8)
    hdr = bytearray(4096)
    struct.pack_into("<8sIIQIIII", hdr, 0, b"XEDSLM4\x00", 1, 1, rows, 256, 136, 32, layer_id)
    struct.pack_into("<16f", hdr, 40, *cent.tolist())
    struct.pack_into("<II", hdr, 104, 0, 0)
    struct.pack_into("<Q", hdr, 144, 4096)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(np.concatenate([packed, scales_u8.numpy().astype(np.uint8)], 1).tobytes())
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True, help="official inference/ directory (for the reference helpers)")
    ap.add_argument("--mini", required=True, help="mini checkpoint directory written by dsv41_reference.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--had-seed", type=int, default=20261206)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sys.path.insert(0, HERE)
    import dsv41_reference as R   # act_quant / fp8_gemm ports
    os.makedirs(a.out, exist_ok=True)

    cfg = json.load(open(os.path.join(a.mini, "config.json")))
    tc = cfg.get("text_config", cfg)
    H, I, E, L = tc["hidden_size"], tc["moe_intermediate_size"], tc["n_routed_experts"], tc["num_hidden_layers"]
    sH, shaH = hadamard_signs(H, a.had_seed)
    sI, shaI = hadamard_signs(I, a.had_seed)

    src = safe_open(os.path.join(a.mini, "model.safetensors"), "pt")
    out = {}
    # Routing of the reference FFN input rows of layers 0-2 (model.py Gate, sqrtsoftplus, gate_temp 1), computed first
    # so only the routed experts' decoded weights are kept in RAM (all of them would be tens of GiB in float64).
    assert tc.get("scoring_func", "sqrtsoftplus") == "sqrtsoftplus" and tc.get("gate_temp", 1.0) == 1.0
    ref = safe_open(os.path.join(a.mini, "mini_ref.safetensors"), "pt")
    route = {}
    for l in range(3):
        x = ref.get_tensor(f"layer{l}.ffn.in_last").to(torch.bfloat16)[None]   # [1, H]
        gw = src.get_tensor(f"layers.{l}.ffn.gate.weight").float()
        gb = src.get_tensor(f"layers.{l}.ffn.gate.bias").float()
        scores = torch.nn.functional.softplus(x.float() @ gw.T).sqrt()
        idx = (scores + gb).topk(tc["num_experts_per_tok"], dim=-1)[1][0]
        wts = scores[0, idx]
        if tc.get("norm_topk_prob", True):
            wts = wts / (wts.sum() + 1e-20)
        route[l] = (x, idx, wts * tc["routed_scaling_factor"])
    keep = {(l, int(e)) for l in route for e in route[l][1]}
    x3 = {}   # (l, e, proj) -> decoded rotated weight [N, K] float64, routed experts of layers 0-2 only
    for name in src.keys():
        if ".ffn.experts." in name or ".engram.embed." in name:
            continue
        out[name] = src.get_tensor(name)
    for l in range(L):
        for e in range(E):
            for pj in ("w1", "w3", "w2"):
                p = f"layers.{l}.ffn.experts.{e}.{pj}"
                w = mxfp4_dequant(src.get_tensor(p + ".weight"), src.get_tensor(p + ".scale"))
                signs = sI if pj == "w2" else sH
                w_rot = rotate(w, signs)
                q_pack, u_pack, d_row, _, _ = x3_quantize(w_rot)
                out[p + ".q_pack"], out[p + ".u_pack"], out[p + ".d_row"] = q_pack, u_pack, d_row
                if (l, e) in keep:
                    x3[(l, e, pj)] = x3_dequant(q_pack, u_pack, d_row, w.shape[1])
        print(f"layer {l}: {E} experts -> xebit3_g16_v1", flush=True)
    save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(a.out, "model.safetensors"))
    cfg["quantization_config"]["expert_dtype"] = "xebit3_g16_v1"
    cfg["quantization_config"]["had_seed"] = a.had_seed
    cfg["quantization_config"]["hadamard_sign_sha256"] = {str(H): shaH, str(I): shaI}
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    # LM4 Engram tables + decoded reference rows
    refs = {}
    gen = torch.Generator().manual_seed(7)
    for li, layer in enumerate(tc["engram_layer_ids"]):
        codes = src.get_tensor(f"layers.{layer}.engram.embed.weight").view(torch.uint8)
        scales = src.get_tensor(f"layers.{layer}.engram.embed.scale").view(torch.uint8)
        rows = codes.shape[0]
        sample = codes[torch.randint(0, rows, (min(rows, 4096),), generator=gen)]
        cent = fit_centroids(e4m3_table()[sample.long()].numpy().reshape(-1))
        idx = write_lm4(os.path.join(a.out, f"engram_layer_{layer}_lm4.bin"), layer, codes, scales, cent)
        ids = torch.cat([torch.tensor([0, rows - 1]), torch.randint(0, rows, (62,), generator=gen)])
        dec = torch.tensor(cent, dtype=torch.float32)[torch.from_numpy(idx[ids.numpy()]).long()]
        dec = dec * e8m0(scales[ids]).float().repeat_interleave(32, -1)
        refs[f"engram{li}.ids"] = ids.to(torch.int64)
        refs[f"engram{li}.rows"] = dec.to(torch.bfloat16).float()
        print(f"engram layer {layer}: LM4 {rows} rows, centroids {np.round(cent, 3).tolist()}", flush=True)

    # MoE reference on the mini reference's FFN input rows (layers 0-2), XeBit3 semantics
    torch.set_default_dtype(torch.bfloat16)

    def x3_linear(xb, wdeq, signs):
        xq = xb.clone()
        R.act_quant(xq, 32, "ue8m0", torch.float32, True)            # FP8 quant-dequant, in place (bf16)
        return (rotate(xq.float(), signs) @ wdeq.T).float().to(torch.bfloat16)

    def fp8_linear(xb, p):
        xq, s = R.act_quant(xb.clone(), 32, "ue8m0", torch.float32)
        return R.fp8_gemm(xq, s, out[p + ".weight"], out[p + ".scale"], torch.float32, 32)

    for l in range(3):
        x, idx, wts = route[l]
        y = torch.zeros(1, H, dtype=torch.float32)
        for j in sorted(range(len(idx)), key=lambda j: int(idx[j])):
            e = int(idx[j])
            g = x3_linear(x, x3[(l, e, "w1")], sH).float()
            u = x3_linear(x, x3[(l, e, "w3")], sH).float()
            lim = tc["swiglu_limit"]
            u = torch.clamp(u, -lim, lim)
            g = torch.clamp(g, max=lim)
            h = (torch.nn.functional.silu(g) * u * wts[j]).to(torch.bfloat16)
            y += x3_linear(h, x3[(l, e, "w2")], sI).float()
        sp = f"layers.{l}.ffn.shared_experts."
        g = fp8_linear(x, sp + "w1").float()
        u = fp8_linear(x, sp + "w3").float()
        u = torch.clamp(u, -tc["swiglu_limit"], tc["swiglu_limit"])
        g = torch.clamp(g, max=tc["swiglu_limit"])
        y += fp8_linear((torch.nn.functional.silu(g) * u).to(torch.bfloat16), sp + "w2").float()
        refs[f"layer{l}.moe_out"] = y.to(torch.bfloat16).float()[0]
        refs[f"layer{l}.moe_in"] = x.float()[0]
    torch.set_default_dtype(torch.float32)
    save_file({k: v.contiguous() for k, v in refs.items()}, os.path.join(a.out, "x3_ref.safetensors"))
    print(f"fixture written to {a.out} (signs K={H} {shaH[:16]}..., K={I} {shaI[:16]}...)")


if __name__ == "__main__":
    main()
