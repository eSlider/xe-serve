#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""DeepSeek-V4.1-Flash reference vectors for the xe-serve GPU parity suite.

Runs the OFFICIAL `inference/model.py` + `inference/engram.py` forward pass (imported unmodified from --ref-dir) on the CPU.
The official `kernel.py` is TileLang/CUDA only, so this file installs a pure-PyTorch module named `kernel` that ports its
six kernels operation for operation (same block sizes, same clamps, same scale rounding, same bf16 rounding points).

Outputs (all safetensors, readable by xe-serve's SafetensorsStore):
  <out>/components.safetensors   per-op cases at the released geometry (H 5120, head_dim 512, E 384, top_k 6, ...)
  <out>/mini/                    a synthetic multi-layer checkpoint in the released on-disk schema
                                 (model.safetensors + config.json), plus mini_ref.safetensors with the
                                 prefill + decode logits and per-layer hidden states.

  python3 tools/dsv41_reference.py --ref-dir <snapshot>/inference --out <dir> [--threads 4]
"""
import argparse
import importlib
import json
import math
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

FP8_MAX = 448.0
FP4_MAX = 6.0
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


# ------------------------------------------------------------------------------------------------------------------
# Pure-PyTorch port of inference/kernel.py
# ------------------------------------------------------------------------------------------------------------------
def _pow2_ceil_scale(amax: torch.Tensor, max_inv: float) -> torch.Tensor:
    """fast_round_scale: 2^ceil(log2(amax * max_inv)) from the IEEE bits (amax * max_inv computed in fp32)."""
    v = (amax.float() * torch.tensor(max_inv, dtype=torch.float32)).contiguous()
    bits = v.view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return ((e + 127) << 23).to(torch.int32).view(torch.float32)


def fp32_to_e2m1(v: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even fp32 -> e2m1 value (returned as fp32), saturating at +-6. Input is already clamped."""
    a = v.abs()
    # grid 0,0.5,1,1.5,2,3,4,6 ; midpoints with RNE ties to the even code (codes: 0..7, even code = even mantissa bit)
    out = torch.zeros_like(a)
    out = torch.where(a > 0.25, 0.5, out)
    out = torch.where(a >= 0.75, 1.0, out)   # 0.75 tie -> 1.0 (code 2, even)
    out = torch.where(a > 1.25, 1.5, out)    # 1.25 tie -> 1.0 (code 2)
    out = torch.where(a >= 1.75, 2.0, out)   # 1.75 tie -> 2.0 (code 4)
    out = torch.where(a > 2.5, 3.0, out)     # 2.5 tie -> 2.0 (code 4)
    out = torch.where(a >= 3.5, 4.0, out)    # 3.5 tie -> 4.0 (code 6)
    out = torch.where(a > 5.0, 6.0, out)     # 5.0 tie -> 4.0 (code 6)
    return torch.copysign(out, v)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    N = x.size(-1)
    assert N % block_size == 0
    xb = x.float().unflatten(-1, (-1, block_size))
    amax = xb.abs().amax(-1).clamp_min(1e-4)
    if scale_fmt is not None:
        s = _pow2_ceil_scale(amax, 1 / FP8_MAX)
    else:
        s = amax * torch.tensor(1 / FP8_MAX, dtype=torch.float32)
    q = (xb / s.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        y = (q.float() * s.unsqueeze(-1)).flatten(-2).to(x.dtype)
        x.copy_(y)
        return x
    return q.flatten(-2), s.to(scale_dtype)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    N = x.size(-1)
    assert N % block_size == 0
    xb = x.float().unflatten(-1, (-1, block_size))
    amax = xb.abs().amax(-1)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(6 * (2 ** -9))
        s = (amax / FP4_MAX).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(6 * (2 ** -126))
        s = _pow2_ceil_scale(amax, 1 / FP4_MAX)
    q = fp32_to_e2m1((xb / s.unsqueeze(-1)).clamp(-FP4_MAX, FP4_MAX))
    assert inplace, "only the in-place (quant + dequant) form is used by model.py"
    x.copy_((q * s.unsqueeze(-1)).flatten(-2).to(x.dtype))
    return x


# --f64: every GEMM (FP8 / FP4 blocks, bf16 F.linear, the two sparse_attn products) accumulates in float64 and rounds once. It is the same math with
# an exact summation, so the distance between the fp32 and the f64 reference is the reference's own rounding noise.
F64 = False


def _blocked_gemm(a_vals, a_s, b_vals, b_s_full, kb):
    """sum_k (A_k . B_k) * sa_k * sb_k with one fp32 partial per 32-wide K block (the kernel's C_local)."""
    M, K = a_vals.shape
    N = b_vals.shape[0]
    dt = torch.float64 if F64 else torch.float32
    acc = torch.zeros(M, N, dtype=dt)
    for k in range(K // kb):
        part = a_vals[:, k * kb:(k + 1) * kb].to(dt) @ b_vals[:, k * kb:(k + 1) * kb].to(dt).T
        acc += part * a_s[:, k:k + 1].to(dt) * b_s_full[:, k].unsqueeze(0).to(dt)
    return acc.float()


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    av = a.reshape(M, K).float()
    asc = a_s.reshape(M, -1).float()
    bs_full = b_s.float().repeat_interleave(block_size, dim=0)[:N]   # [N, K/bs]
    c = _blocked_gemm(av, asc, b.float(), bs_full, block_size)
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], N)


def fp4_unpack(b):
    u = b.view(torch.uint8)
    lo, hi = (u & 0x0F).long(), (u >> 4).long()
    return torch.stack([FP4_TABLE[lo], FP4_TABLE[hi]], dim=-1).flatten(-2)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert act_block_size == 32
    c = _blocked_gemm(a.reshape(M, K).float(), a_s.reshape(M, -1).float(), fp4_unpack(b), b_s.float(), 32)
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], N)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """FlashAttention-style online softmax over 64-wide index blocks, probabilities rounded to bf16 before P.V."""
    b, m, h, d = q.shape
    topk = topk_idxs.size(-1)
    block = 64
    o = torch.empty_like(q)
    for bi in range(b):
        for mi in range(m):
            qf = q[bi, mi].float()                      # [h, d]
            acc_o = torch.zeros(h, d)
            sum_exp = torch.zeros(h)
            smax = torch.full((h,), -1e30)
            for t in range(0, max(topk, 1), block):
                idx = topk_idxs[bi, mi, t:t + block].long()
                if idx.numel() < block:
                    idx = torch.cat([idx, idx.new_full((block - idx.numel(),), -1)])
                valid = idx != -1
                kvb = torch.where(valid.unsqueeze(-1), kv[bi, idx.clamp_min(0)].float(), 0.0)
                acc_s = torch.where(valid, 0.0, -math.inf).unsqueeze(0).expand(h, block).clone()
                acc_s = acc_s + ((qf.double() @ kvb.double().T).float() if F64 else qf @ kvb.T)
                acc_s = acc_s * softmax_scale
                prev = smax.clone()
                smax = torch.maximum(prev, acc_s.amax(-1))
                scale = torch.exp(prev - smax)
                p = torch.exp(acc_s - smax.unsqueeze(-1))
                sum_exp = sum_exp * scale + p.sum(-1)
                pv = p.to(torch.bfloat16).float()
                acc_o = acc_o * scale.unsqueeze(-1) + ((pv.double() @ kvb.double()).float() if F64 else pv @ kvb)
            sum_exp = sum_exp + torch.exp(attn_sink.float() - smax)
            o[bi, mi] = (acc_o / sum_exp.unsqueeze(-1)).to(q.dtype)
    return o


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    mx = mixes.float()
    pre = torch.sigmoid(mx[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mx[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (mx[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def install_stub_modules():
    km = types.ModuleType("kernel")
    for fn in (act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn):
        setattr(km, fn.__name__, fn)
    sys.modules["kernel"] = km
    ip = types.ModuleType("image_processor")
    ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = 0, 1, 2, 3
    sys.modules["image_processor"] = ip
    vm = types.ModuleType("vision")

    class _Unused(torch.nn.Module):
        def __init__(self, *a, **k):
            raise RuntimeError("vision is out of scope for the text parity suite")

    vm.ViT = vm.Aligner = _Unused
    sys.modules["vision"] = vm


# ------------------------------------------------------------------------------------------------------------------
# Synthetic weights in the released on-disk dtypes
# ------------------------------------------------------------------------------------------------------------------
def rnd_fp8(gen, shape, std=1.0):
    return (torch.randn(shape, generator=gen) * std).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


def rnd_e8m0(gen, shape, lo, hi):
    e = torch.randint(lo, hi + 1, shape, generator=gen).float()
    return torch.pow(2.0, e).to(torch.float8_e8m0fnu)


def rnd_bf16(gen, shape, std):
    return (torch.randn(shape, generator=gen) * std).to(torch.bfloat16)


def rnd_fp4_bytes(gen, shape):
    return torch.randint(0, 256, shape, generator=gen, dtype=torch.int32).to(torch.uint8)


def fp8_block_dequant(w, s, bs=32):
    sf = s.float().repeat_interleave(bs, 0)[: w.size(0)].repeat_interleave(bs, 1)[:, : w.size(1)]
    return (w.float() * sf).to(torch.bfloat16)


# ------------------------------------------------------------------------------------------------------------------
# Component cases at the released geometry
# ------------------------------------------------------------------------------------------------------------------
def build_components(out, gen):
    T = {}

    def put(name, t):
        T[name] = t.contiguous()

    # act_quant (fp8, ue8m0, block 32): rows of the real widths; includes tiny / huge / zero blocks
    x = rnd_bf16(gen, (7, 5120), 1.0)
    x[1, :32] = 0
    x[2, 32:64] *= 1e-6
    x[3, 64:96] *= 300
    put("aq.x", x)
    q, s = act_quant(x.clone(), 32, "ue8m0", torch.float8_e8m0fnu)
    put("aq.q", q.view(torch.uint8))
    put("aq.s", s.view(torch.uint8))
    put("aq.inplace", act_quant(x.clone(), 32, "ue8m0", torch.float8_e8m0fnu, True))

    # fp4_act_quant in-place: indexer (e8m0 / 32) and compressed KV (e4m3 / 16)
    xi = rnd_bf16(gen, (9, 32 * 128), 0.7)
    xi[0, :32] = 0
    put("f4.x", xi)
    put("f4.e8m0", fp4_act_quant(xi.clone(), 32, True))
    xk = rnd_bf16(gen, (9, 512), 0.7)
    xk[0, :16] = 0
    put("f4kv.x", xk)
    put("f4kv.e4m3", fp4_act_quant(xk.clone(), 16, True, scale_dtype=torch.float8_e4m3fn))

    # fp8 linear: wq_b (N 32768 too big for a unit case: use 4096 x 1280) and wo_b-like 5120 x 8192, M = 1 and 37
    for tag, N, K in (("lin_a", 4096, 1280), ("lin_b", 5120, 8192)):
        w = rnd_fp8(gen, (N, K), 1.0)
        ws = rnd_e8m0(gen, (N // 32, K // 32), -10, -6)
        put(f"{tag}.w", w.view(torch.uint8))
        put(f"{tag}.ws", ws.view(torch.uint8))
        for M in (1, 37):
            xa = rnd_bf16(gen, (M, K), 1.0)
            put(f"{tag}.x{M}", xa)
            aq, asc = act_quant(xa.clone(), 32, "ue8m0", torch.float8_e8m0fnu)
            torch.set_default_dtype(torch.bfloat16)
            put(f"{tag}.y{M}", fp8_gemm(aq, asc, w, ws, torch.float8_e8m0fnu, 32))
            torch.set_default_dtype(torch.float32)

    # MXFP4 expert linear, released shapes: w1 [2304, 5120] and w2 [5120, 2304]
    for tag, N, K in (("f4_w13", 2304, 5120), ("f4_w2", 5120, 2304)):
        w = rnd_fp4_bytes(gen, (N, K // 2))
        ws = rnd_e8m0(gen, (N, K // 32), -9, -5)
        put(f"{tag}.w", w)
        put(f"{tag}.ws", ws.view(torch.uint8))
        for M in (1, 21):
            xa = rnd_bf16(gen, (M, K), 1.0)
            put(f"{tag}.x{M}", xa)
            aq, asc = act_quant(xa.clone(), 32, "ue8m0", torch.float8_e8m0fnu)
            torch.set_default_dtype(torch.bfloat16)
            put(f"{tag}.y{M}", fp4_gemm(aq, asc, w, ws, torch.float8_e8m0fnu, 32))
            torch.set_default_dtype(torch.float32)

    # mHC: mixes = rms(x_flat) * (x_flat @ fn^T); Sinkhorn split; pre / post apply
    n, hc, H = 5, 4, 5120
    xs = rnd_bf16(gen, (n, hc, H), 1.0)
    fn = torch.randn(24, hc * H, generator=gen) * 0.01
    base = torch.randn(24, generator=gen) * 0.5
    scale = torch.tensor([0.9, 1.1, 1.3])
    put("hc.x", xs)
    put("hc.fn", fn)
    put("hc.base", base)
    put("hc.scale", scale)
    xf = xs.flatten(1).float()
    rs = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-20)
    mixes = F.linear(xf, fn) * rs
    put("hc.mixes", mixes)
    pre, post, comb = hc_split_sinkhorn(mixes.unsqueeze(0), scale, base, 4, 20, 1e-6)
    put("hc.pre", pre[0])
    put("hc.post", post[0])
    put("hc.comb", comb[0])
    pm = torch.rand(n, hc, generator=gen)
    put("hc.premix", pm)
    put("hc.pre_out", torch.sum(pm.unsqueeze(-1) * xs.float(), dim=1).to(torch.bfloat16))
    y = rnd_bf16(gen, (n, H), 1.0)
    put("hc.y", y)
    hp = post[0].unsqueeze(-1) * y.unsqueeze(-2) + torch.sum(comb[0].unsqueeze(-1) * xs.unsqueeze(-2), dim=1)
    put("hc.post_out", hp.to(torch.bfloat16))

    # router: sqrtsoftplus + noaux_tc, E 384, top 6, norm, scale 1.5 (Gate.forward verbatim)
    xr = rnd_bf16(gen, (11, 5120), 1.0)
    wr = rnd_bf16(gen, (384, 5120), 0.02)
    br = torch.randn(384, generator=gen) * 0.1
    put("rt.x", xr)
    put("rt.w", wr)
    put("rt.b", br)
    sc = F.softplus(F.linear(xr.float(), wr.float())).sqrt()
    idx = (sc + br).topk(6, dim=-1)[1]
    wt = sc.gather(1, idx)
    wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * 1.5
    put("rt.idx", idx.int())
    put("rt.wt", wt)

    # swiglu with limit 10 (Expert.forward middle), weights folded in, bf16 out
    g = torch.randn(13, 2304, generator=gen) * 8
    u = torch.randn(13, 2304, generator=gen) * 8
    rw = torch.rand(13, 1, generator=gen)
    put("sw.g", g.to(torch.bfloat16))
    put("sw.u", u.to(torch.bfloat16))
    put("sw.rw", rw)
    gg, uu = g.to(torch.bfloat16).float(), u.to(torch.bfloat16).float()
    uu = uu.clamp(-10, 10)
    gg = gg.clamp(max=10)
    put("sw.out", (rw * (F.silu(gg) * uu)).to(torch.bfloat16))

    # rmsnorm eps 1e-20
    xn = rnd_bf16(gen, (6, 5120), 2.0)
    wn = rnd_bf16(gen, (5120,), 1.0)
    put("rn.x", xn)
    put("rn.w", wn)
    xf = xn.float()
    put("rn.out", (wn * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-20))).to(torch.bfloat16))

    # sparse attention, MQA 64 heads x 512, window + compressed indices with -1 holes, sinks
    m, h, d, nkv, topk = 3, 64, 512, 900, 640
    qa = rnd_bf16(gen, (1, m, h, d), 1.0)
    kva = rnd_bf16(gen, (1, nkv, d), 1.0)
    sink = torch.randn(h, generator=gen)
    ti = torch.randint(0, nkv, (1, m, topk), generator=gen).int()
    ti[0, 0, 100:200] = -1
    ti[0, 2, :] = -1
    ti[0, 2, 5] = 17
    put("sa.q", qa[0])
    put("sa.kv", kva[0])
    put("sa.sink", sink)
    put("sa.idx", ti[0])
    put("sa.out", sparse_attn(qa, kva, sink, ti, d ** -0.5)[0])
    save_file(T, os.path.join(out, "components.safetensors"))
    print(f"components: {len(T)} tensors")


# ------------------------------------------------------------------------------------------------------------------
# Mini multi-layer model through the official Transformer
# ------------------------------------------------------------------------------------------------------------------
MINI_CFG = {
    "model_type": "deepseek_v41",
    "architectures": ["DeepseekV41ForCausalLM"],
    "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32],
                            "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
    "text_config": {
        "model_type": "deepseek_v41_text",
        "vocab_size": 8192, "hidden_size": 5120, "moe_intermediate_size": 256, "num_hidden_layers": 7,
        "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64,
        "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8, "hidden_act": "silu", "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20, "tie_word_embeddings": False, "max_position_embeddings": 1048576,
        "rope_theta": 10000, "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
                                              "original_max_position_embeddings": 65536},
        "n_routed_experts": 384, "n_shared_experts": 1, "num_experts_per_tok": 6, "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc", "norm_topk_prob": True, "routed_scaling_factor": 1.5, "sliding_window": 128,
        "compress_ratios": [0, 0, 2, 2, 1, 1, 1], "compress_rope_theta": 160000,
        "kv_source_layer_ids": [2, 4], "index_source_layer_ids": [2, 4, 6],
        "index_n_heads": 32, "index_head_dim": 128, "index_topk": 48,
        "candidate_source_layer_id": 4, "candidate_topk_blocks": 12, "candidate_block_size": 8,
        "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
        "engram_layer_ids": [1, 4], "engram_num_embeddings": [0, 0], "engram_max_ngram_size": 4,
        "engram_vocab_size": 1000, "engram_n_heads": 8, "engram_head_dim": 256, "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 3001, "num_nextn_predict_layers": 0, "dspark_block_size": 0,
        "eos_token_id": 1, "bos_token_id": 0,
    },
}


def args_from_config(model_mod, tc, max_seq_len):
    rs = tc["rope_scaling"]
    return model_mod.ModelArgs(
        max_batch_size=1, max_seq_len=max_seq_len, temperature=0, dtype="fp8", expert_dtype="fp4",
        vocab_size=tc["vocab_size"], dim=tc["hidden_size"], moe_inter_dim=tc["moe_intermediate_size"],
        n_layers=tc["num_hidden_layers"], n_mtp_layers=0, n_heads=tc["num_attention_heads"],
        n_routed_experts=tc["n_routed_experts"], n_shared_experts=tc["n_shared_experts"],
        n_activated_experts=tc["num_experts_per_tok"], score_func=tc["scoring_func"],
        norm_topk_prob=tc["norm_topk_prob"], route_scale=tc["routed_scaling_factor"], swiglu_limit=tc["swiglu_limit"],
        q_lora_rank=tc["q_lora_rank"], head_dim=tc["head_dim"], rope_head_dim=tc["qk_rope_head_dim"],
        norm_eps=tc["rms_norm_eps"], o_groups=tc["o_groups"], o_lora_rank=tc["o_lora_rank"],
        window_size=tc["sliding_window"], compress_ratios=tuple(tc["compress_ratios"]),
        kv_source_layers=tuple(tc["kv_source_layer_ids"]), index_source_layers=tuple(tc["index_source_layer_ids"]),
        compress_rope_theta=tc["compress_rope_theta"], original_seq_len=rs["original_max_position_embeddings"],
        rope_theta=tc["rope_theta"], rope_factor=rs["factor"], beta_fast=rs["beta_fast"], beta_slow=rs["beta_slow"],
        index_n_heads=tc["index_n_heads"], index_head_dim=tc["index_head_dim"], index_topk=tc["index_topk"],
        candidate_source_layer=tc["candidate_source_layer_id"], candidate_topk_blocks=tc["candidate_topk_blocks"],
        candidate_block_size=tc["candidate_block_size"], hc_mult=tc["hc_mult"],
        hc_sinkhorn_iters=tc["hc_sinkhorn_iters"], hc_eps=tc["hc_eps"],
        engram_layer_ids=tuple(tc["engram_layer_ids"]), engram_num_embeddings=tuple(tc["engram_num_embeddings"]),
        engram_max_ngram_size=tc["engram_max_ngram_size"], engram_vocab_size=tc["engram_vocab_size"],
        engram_n_heads=tc["engram_n_heads"], engram_head_dim=tc["engram_head_dim"],
        engram_pad_id=tc["engram_pad_token_id"], engram_compressed_vocab_size=tc["engram_compressed_vocab_size"],
        dspark_block_size=0,
    )


def synthetic_token_map(vocab, compressed):
    """Stand-in for build_compressed_token_map (needs the real tokenizer): a fixed many-to-one map onto `compressed` ids
    that uses every compressed id. Written to the checkpoint as `engram.token_map` so the engine reads the same map."""
    g = np.random.default_rng(4242)
    lookup = np.concatenate([np.arange(compressed), g.integers(0, compressed, vocab - compressed)])
    g.shuffle(lookup)
    return [int(v) for v in lookup], compressed


def _install_f64_linear():
    lin = F.linear

    def linear64(x, w, b=None):
        if x.dtype in (torch.float32, torch.bfloat16) and w.dtype in (torch.float32, torch.bfloat16):
            y = lin(x.double(), w.double(), None if b is None else b.double())
            return y.to(torch.promote_types(x.dtype, w.dtype))
        return lin(x, w, b)
    F.linear = linear64


def build_mini(out, ref_dir, gen):
    sys.path.insert(0, ref_dir)
    engram = importlib.import_module("engram")
    tc = MINI_CFG["text_config"]
    token_map, cvs = synthetic_token_map(tc["vocab_size"], tc["engram_compressed_vocab_size"])
    engram.build_compressed_token_map = lambda tokenizer: (token_map, cvs)
    model_mod = importlib.import_module("model")

    # table rows: each layer's table must hold every (n-gram, head) prime range
    tmp_args = types.SimpleNamespace(engram_layer_ids=tc["engram_layer_ids"], engram_max_ngram_size=4,
                                     engram_n_heads=8, engram_vocab_size=tc["engram_vocab_size"],
                                     engram_num_embeddings=(0, 0), engram_head_dim=256)
    lay = engram.EngramLayout.from_args(tmp_args)
    tc["engram_num_embeddings"] = [int(sum(sum(p) for p in layer)) + 13 for layer in lay.primes]

    max_seq = 512
    torch.set_default_dtype(torch.bfloat16)
    args = args_from_config(model_mod, tc, max_seq)
    model = model_mod.Transformer(args, tokenizer=None)
    torch.set_default_dtype(torch.float32)

    ckpt = {}
    H = tc["hidden_size"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".scale") and p.dtype == torch.float8_e8m0fnu:
                continue  # filled together with its weight
            mod_name = name.rsplit(".", 1)[0]
            if p.dtype == torch.float8_e4m3fn and name.endswith(".weight") and ".engram.embed." not in name:
                std = 1.0
                w = rnd_fp8(gen, tuple(p.shape), std)
                sc_name = mod_name + ".scale"
                sp = dict(model.named_parameters())[sc_name]
                k_in = p.shape[1]
                lo, hi = (-9, -7) if k_in >= 4096 else (-8, -6)
                s = rnd_e8m0(gen, tuple(sp.shape), lo, hi)
                p.copy_(w)
                sp.copy_(s)
                ckpt[name], ckpt[sc_name] = w, s
            elif p.dtype == torch.float4_e2m1fn_x2:
                sc_name = mod_name + ".scale"
                sp = dict(model.named_parameters())[sc_name]
                w = rnd_fp4_bytes(gen, tuple(p.shape))
                s = rnd_e8m0(gen, tuple(sp.shape), -8, -6)
                p.view(torch.uint8).copy_(w)
                sp.copy_(s)
                ckpt[name], ckpt[sc_name] = w.view(torch.int8), s
            elif ".engram.embed.weight" in name:
                w = rnd_fp8(gen, tuple(p.shape), 1.0)
                s = rnd_e8m0(gen, (p.shape[0], p.shape[1] // 32), -6, -3)
                p.copy_(w)
                model.get_parameter(mod_name + ".scale").copy_(s)
                ckpt[name], ckpt[mod_name + ".scale"] = w, s
            elif name.endswith("attn.wo_a.weight"):
                w = rnd_fp8(gen, tuple(p.shape), 1.0)
                s = rnd_e8m0(gen, (p.shape[0] // 32, p.shape[1] // 32), -9, -7)
                p.copy_(fp8_block_dequant(w, s))
                ckpt[name], ckpt[name.replace("weight", "scale")] = w, s
            elif name.endswith("attn_sink"):
                v = torch.randn(p.shape, generator=gen)
                p.copy_(v)
                ckpt[name] = v
            elif ".hc_" in name:
                if name.endswith("_fn"):
                    v = torch.randn(p.shape, generator=gen) * 0.01
                elif name.endswith("_base"):
                    v = torch.randn(p.shape, generator=gen) * 0.5
                else:
                    v = 0.5 + torch.rand(p.shape, generator=gen)
                p.copy_(v)
                ckpt[name] = v
            elif name.endswith("gate.bias"):
                v = torch.randn(p.shape, generator=gen) * 0.05
                p.copy_(v)
                ckpt[name] = v
            elif "norm" in name or name.endswith("q_weight") or name.endswith("k_weight"):
                v = (1.0 + 0.1 * torch.randn(p.shape, generator=gen)).to(torch.bfloat16)
                p.copy_(v)
                ckpt[name] = v
            else:   # bf16 tensors (embed, head, gate.weight, compressor, indexer wk / weights_proj), fp32 promoted in model
                fan_in = p.shape[-1] if p.dim() > 1 else 1
                std = 1.0 if name == "embed.weight" else fan_in ** -0.5
                v = rnd_bf16(gen, tuple(p.shape), std)
                p.copy_(v.to(p.dtype))
                ckpt[name] = v
    # engram hash metadata, read straight from the official NgramHashState buffers (see the schema doc)
    eh = model.engram_hash
    ckpt["engram.token_map"] = eh.token_map.to(torch.int32)
    ckpt["engram.hash_multipliers"] = eh.multipliers.to(torch.int64)
    ckpt["engram.hash_primes"] = eh.primes.to(torch.int64)
    ckpt["engram.hash_offsets"] = eh.offsets.to(torch.int64)
    ckpt["engram.pad_id"] = torch.tensor([int(eh.pad_id)], dtype=torch.int32)

    mini = os.path.join(out, "mini")
    os.makedirs(mini, exist_ok=True)
    if not F64:   # the f64 run reuses the checkpoint (same generator, same weights)
        save_file({k: v.contiguous() for k, v in ckpt.items()}, os.path.join(mini, "model.safetensors"))
        with open(os.path.join(mini, "config.json"), "w") as f:
            json.dump(MINI_CFG, f, indent=1)
    else:
        _install_f64_linear()

    # prompt + greedy decode with per-layer taps
    P, D = 300, 8
    ids = torch.randint(3, tc["vocab_size"], (1, P), generator=gen)
    taps = {}
    hooks = []
    for li, layer in enumerate(model.layers):
        def mk(li):
            def hook(mod, inp, outp):
                taps.setdefault(li, []).append(outp[0].detach().clone())
            return hook
        hooks.append(layer.register_forward_hook(mk(li)))
    # sub-block taps of the first layers (prefill only): attention / FFN input and output, router ids
    sub = {}
    for li in range(min(3, len(model.layers))):
        layer = model.layers[li]
        def mks(key):
            def hook(mod, inp, outp):
                if key not in sub:
                    o = outp[1] if key.endswith("gate") else outp
                    sub[key] = (inp[0].detach().clone(), o.detach().clone())
            return hook
        hooks.append(layer.attn.register_forward_hook(mks(f"layer{li}.attn")))
        hooks.append(layer.ffn.register_forward_hook(mks(f"layer{li}.ffn")))
        hooks.append(layer.ffn.gate.register_forward_hook(mks(f"layer{li}.gate")))
    full = {}
    def mkf(key, which):
        def hook(mod, inp, outp):
            if key not in full:
                t = inp[0] if which == "in" else (outp[0] if isinstance(outp, tuple) else outp)
                full[key] = t.detach().float().reshape(-1, t.shape[-1]).clone()
        return hook
    hooks.append(model.layers[0].register_forward_hook(mkf("layer0.out_full", "out")))
    hooks.append(model.layers[1].register_forward_hook(mkf("layer1.out_full", "out")))
    hooks.append(model.layers[1].attn.register_forward_hook(mkf("layer1.attn.out_full", "out")))
    hooks.append(model.layers[1].ffn.register_forward_hook(mkf("layer1.ffn.in_full", "in")))
    hooks.append(model.layers[1].ffn.register_forward_hook(mkf("layer1.ffn.out_full", "out")))
    if model.layers[1].engram is not None:
        hooks.append(model.layers[1].engram.register_forward_hook(mkf("layer1.engram.in_full", "in")))
        hooks.append(model.layers[1].engram.register_forward_hook(mkf("layer1.engram.out_full", "out")))
    # layer 0 attention internals (prefill): projection outputs, and the full attention input for an isolated replay
    a0 = model.layers[0].attn
    for nm in ("wq_a", "q_norm", "wq_b", "wkv", "kv_norm", "wo_b"):
        hooks.append(getattr(a0, nm).register_forward_hook(mks(f"layer0.attn.{nm}")))
    torch.set_default_dtype(torch.bfloat16)
    ref = {"prompt": ids[0].int()}
    _, logits, _ = model(ids, 0)
    ref["logits.prefill"] = logits[0].float()
    toks = [int(logits[0].argmax())]
    for step in range(D):
        cur = torch.tensor([[toks[-1]]])
        _, logits, _ = model(cur, P + step)
        ref[f"logits.decode{step}"] = logits[0].float()
        toks.append(int(logits[0].argmax()))
    torch.set_default_dtype(torch.float32)
    for h in hooks:
        h.remove()
    ref["greedy"] = torch.tensor(toks, dtype=torch.int32)
    for li, outs in taps.items():
        ref[f"layer{li}.prefill_last"] = outs[0][0, -1].float()       # [hc, H] at the last prompt position
        ref[f"layer{li}.decode_last"] = outs[-1][0, -1].float()
    for key, (i, o) in sub.items():
        if key.endswith("gate"):
            ref[key + ".idx_last"] = o.reshape(-1, o.shape[-1])[-1].int()
        else:
            ref[key + ".in_last"] = i.reshape(-1, i.shape[-1])[-1].float()
            ref[key + ".out_last"] = o.reshape(-1, o.shape[-1])[-1].float()
        if key in ("layer0.attn", "layer1.attn", "layer2.attn"):
            ref[key + ".in_full"] = i.reshape(-1, i.shape[-1]).float()
    ref.update(full)
    save_file({k: v.contiguous() for k, v in ref.items()}, os.path.join(mini, "mini_ref_f64.safetensors" if F64 else "mini_ref.safetensors"))
    print(f"mini: {len(ckpt)} checkpoint tensors, greedy {toks}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True, help="official inference/ directory (model.py, engram.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-mini", action="store_true")
    ap.add_argument("--skip-components", action="store_true")
    ap.add_argument("--f64", action="store_true", help="mini only: float64 GEMM accumulation, writes mini_ref_f64.safetensors")
    a = ap.parse_args()
    global F64
    F64 = a.f64
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    install_stub_modules()
    gen = torch.Generator().manual_seed(20261206)
    if not a.skip_components:
        build_components(a.out, gen)
    if not a.skip_mini:
        build_mini(a.out, os.path.abspath(a.ref_dir), gen)


if __name__ == "__main__":
    main()
