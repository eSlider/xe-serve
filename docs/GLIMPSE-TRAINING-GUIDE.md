# Glimpse v1 — End-to-End Open Training & Deployment Guide

This guide documents the complete, reproducible pipeline used to build, train, quantize, verify, and deploy **[`SergiioB/Glimpse-Qwen4-35B-A3B`](https://huggingface.co/SergiioB/Glimpse-Qwen4-35B-A3B)** — an EXL3-aligned, `W4A16-QAT` speculative drafter for `Qwen/Qwen4-35B-A3B` running on Intel Arc Battlemage (Xe2) GPUs in [`xe-serve`](https://github.com/SergiioB/xe-serve).

> **Design Principle:** Speculative decoding quality is governed by **exact alignment** between the drafter's training distribution, its quantized runtime arithmetic, and the deployed target's post-filter sampling distribution (`T=1.0, top_p=0.95, top_k=20`). Every step below enforces that contract end to end.

---

## 1. Architecture Overview

Glimpse v1 extends the 5-layer parallel block drafter topology (`H=2048, I=6144, Hq=16, Hkv=2, head_dim=128, block_size=8 / K=7, window=2048`) with four co-designed upgrades that cut VRAM by ~60% while raising live acceptance and multi-slot concurrency:

| Component | Stock DFlash-2 | **Glimpse v1** | Why It Matters |
|---|---|---|---|
| **Backbone weights** | BF16 / INT8 (`~0.61 GiB` @ C=1) | **`W4A16 (g128)` QAT STE** (`default_proj: "w4a16"`) | Fits cleanly in Xe2 L2/VRAM; frees `+120` extra MoE expert slots on `10–16 GB` cards |
| **Block attention** | Bidirectional full block | **`causal_open` + `slot_pos_embed` + `inj_gate`** | Eliminates slot ambiguity and feeds adjacent hidden state across block slots |
| **Token selection** | Independent parallel argmax/top-p | **Zero-VRAM Host-RAM `AR32` (`gru_attn_v1`, `top_k=64`) + `16K` O(1) suffix-copy ring** | Captures intra-block token dependencies (`y_0 -> y_1 -> ... -> y_6`) at zero GPU VRAM cost, parallelized across CPU workers at `C > 1` |
| **LM Head** | Full target head only | **Hardware-adaptive:** `compact-int8-inplace` (`65,536` 16-aligned static + `4,096` dynamic ring) on `>= 22 GiB` resident / `--tp 2`; `0`-VRAM `target-exl3` on `10–16 GB` & `> 256K` | `1.00×` read amplification (zero wasted rows), lifts static CJK coverage `< 58% -> 84.5–85.2%`, and unlocks `--tp 2` |

### Target Feature Taps
Glimpse consumes 5 target hidden states:
- `target_layer_ids = [19, 23, 27, 31, 35]` (each tap captures the HC-mixed input of layer `L + 1`, projected from `5 * 2048 -> 2048` through `fc.weight` + `hidden_norm.weight`).

---

## 2. Stage 1 — 100% On-Policy EXL3 Trajectory Capture

Training on generic off-policy web text (e.g., raw Alpaca/Wikipedia without the model's chat template) introduces a severe acceptance drop (`-5 to -13 tok/s`) because live serving always runs through Qwen4's exact `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>...</think>` template and generates EXL3-quantized distributions.

### Recommended Corpus Mix
Capture trajectories **directly from the deployed target checkpoint** (`Qwen4-35B-A3B EXL3 4.17bpw`) under **real model-card sampling** (`T=1.0, top_p=0.95, top_k=20`) across **13 balanced groups**:
1. **7 English domains (~70%):** `code`, `code_edit`, `refactor`, `json_tools`, `math`, `prose`, `think` (with active `<think>...</think>` reasoning traces).
2. **7 Languages (~30%, balanced ~4.3% each):** `es`, `zh`, `fr`, `de`, `ja`, `pt`, `ko` (native prompts across chat, code, math, and technical prose).
3. **Strict Disjoint Split:** Stratify 90% train / 10% validation by prompt family **before** windowing so validation prompts never overlap with training templates.

### Teacher Tap & Sparse Distribution Extraction
For each captured chat-templated trajectory `(prompt_ids + assistant_ids)`:
1. Run one teacher forward pass (no KV cache) over the full sequence `L` (e.g. `max_total = 768..1024`) to capture `taps[L, 5, 2048]` at layers `[19, 23, 27, 31, 35]` and `final_hidden[prompt_len-1 : L, 2048]`.
2. Project `final_hidden` through the target `lm_head` and apply the **exact live sampling filter** (`T=1.0, top_p=0.95, top_k=20`), storing only the sparse `(top_idx[20], top_prob[20])` per assistant position.
3. Save compact NVMe shards (`taps` BF16, `toks` int32, `t_ids` int32, `t_probs` FP16, `prompt_len`, `group`), then free the teacher GPU memory before training.

> **Supervision rule:** Keep the full chat-templated prompt in `taps` (so the 2K sliding attention and 16K suffix-copy ring match live serving 1:1), but supervise **only assistant positions** (`anchor >= prompt_len`).

---

## 3. Stage 2 — Corpus-Weighted 16-Aligned Multilingual 65K Vocab Map (`ML65K`)

`xe-serve`'s `compact-int8-inplace` LM head loads 16-row contiguous blocks from the target EXL3 checkpoint (`4,096` blocks = `65,536` static tokens) plus a `4,096`-token dynamic ring for out-of-map tokens.

Naive `0..65535` BPE prefix maps contain almost no CJK tokens (`< 58%` coverage on `zh/ja/ko`), forcing constant dynamic ring misses. Instead, build `dflash_vocab_map.i32` directly from on-policy assistant frequencies:

1. Accumulate normalized assistant token frequencies separately for `en` (weight `0.52`) and each of the 7 languages `es/zh/fr/de/ja/pt/ko` (weight `0.48 / 7` each).
2. Pin mandatory blocks:
   - Blocks `0..255` (ASCII, bytes, whitespace, punctuation, code syntax).
   - Every 16-row block containing any special control token (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`).
3. Score every remaining 16-row block `b in [0, V/16)` by the sum of weighted token frequencies inside `[16b, 16b + 16)` (plus a tiny `1e-9 / (b + 1)` tie-breaker).
4. Pick the top `4,096 - len(must_blocks)` blocks, sort block indices ascending, expand to `65,536` strictly increasing `int32` IDs, and write `dflash_vocab_map.i32` + record its SHA-256 in `config.json` (`xedraft_config.vocab_map_sha256`).

**Measured Impact (zero retraining required):**
- Static token coverage: `zh 48.7% -> 84.5%`, `ja 54.8% -> 84.8%`, `ko 57.8% -> 85.2%`, `en 96.8%`.
- Read amplification: **`1.00×`** (`4,096` exact 16-row blocks, `0` wasted rows, `128.2 MiB` zero-copy).
- Live `1× B70` speedup gain from swapping the vocab map alone: **`+8.8 tok/s` EN (`268.5 -> 277.3`)** and **`+8.3 tok/s` ML (`188.7 -> 197.0`)**.

---

## 4. Stage 3 — W4A16-QAT Backbone + AR32 Joint Training

### Weight Initialization
- Initialize the 5-layer backbone from `RadixArk/Qwen4-35B-A3B-Dflash2` (preserving pretrained multi-million-token language representations).
- Zero-initialize the new residual projections (`inj_gate`, `slot_pos_embed`, and low-rank AR32 residual heads) so Step 0 starts at exact baseline acceptance.

### Bit-Exact `W4A16 (g128)` Fake Quantization (STE)
During every forward pass, apply group-128 symmetric 4-bit quantization with Straight-Through Estimator (STE) to all linear projections (`fc.weight`, `q/k/v/o_proj`, `gate/up/down_proj`):
- Reshape weight `[Out, In]` into `[Out, In / 128, 128]`.
- Compute per-group scale `s = max(|w|) / 7.0` (clamped `>= 1e-8`), quantize `q = clamp(round(w / s), -8, 7)`, dequantize `w_hat = q * s`, and pass gradients via `w + (w_hat - w).detach()`.
- At evaluation time, quantize weights in-place so validation `tau7` reflects the exact deployed W4A16 weights.

### Composite Loss Function (Four Critical Invariants)
Given `K = 7` draft depths with geometric decay `w_d = 0.88^d` (normalized):

1. **Full-Vocab 248K Backbone Distillation (`0.75 * L_bb`):**
   - Compute `log_q_all = log_softmax(lg, dim=-1)` over the **entire 248,320 vocabulary** — **NEVER** over top-64 candidates alone! (Top-64-only `log_softmax` leaves the other 248,256 logits unconstrained and immediately degrades recall.)
   - Combine `0.70 * KL(p_teacher_top20 || q_all) + 0.30 * CE(lg, gt_next)` weighted by `w_d`.
2. **AR32 Candidate Distillation (`0.55 * L_ar_kl`):**
   - Build top-64 candidates per depth (injecting exact 3-gram suffix matches from the 16K ring).
   - Run the causal `AR32` micro-decoder (`ar_dim=256, 4 heads, ffn=384`) with scheduled sampling (`ss_prob = 0.50`) so it learns to recover from its own stochastic draws.
   - Minimize masked cross-entropy against the normalized teacher mass falling inside top-64.
3. **Exact Expected-Acceptance Survival Loss (`0.50 * L_surv`):**
   - At each depth `d = 0..6`, compute smooth overlap `alpha_d = 0.5 * (p_sum + 1 - ||p_cand - q_ar||_1)` (differentiable proxy for `sum(min(p, q))`).
   - **Invariant:** Accumulate `exp_acc += alive * alpha_d` **BEFORE** updating `alive = alive * alpha_d` (advancing `alive` first down-weights hard depths and stalls learning).
   - `L_surv = -mean(exp_acc)`.
4. **Confidence Calibration (`0.15 * L_conf`) + Trust-Region Anchor + EMA:**
   - `AR32` outputs sigmoid probabilities `p_acc_hat` in `(0, 1)`; train with `F.binary_cross_entropy(p_acc_hat, alpha_ex.detach())` (**never** `binary_cross_entropy_with_logits`, which applies double-sigmoid).
   - Add `anchor_l2 = 0.05` L2 regularization toward Step 0 pretrained backbone weights (excluding `inj_gate` and `slot_pos_embed`) and maintain EMA weights (`decay = 0.990`).
5. **Long-Context RoPE Augmentation:**
   - On 30% of training sequences, sample a log-uniform RoPE position offset in `[4096, 262144]` (and add mild `tap_noise_std = 0.008` to match EXL3/KV-quantization jitter) so acceptance remains flat from `4K` to `157K+`.

### Optimizer & Stopping Gate
- `AdamW(betas=(0.9, 0.95), weight_decay=0.005)`, gradient accumulation `8`, clip norm `1.0`.
- Gentle fine-tuning LRs: `lr_bb = 8e-6`, `lr_ar = 2.5e-5`, cosine decay to `0.1x` with `10%` linear warmup.
- **Strict Non-Regression Export Gate:** Evaluate EMA weights on the strictly disjoint 13-group validation set at both `pos_offset = 0` and `pos_offset = 131072` (`128K`). Export a new checkpoint **only** when `0.45 * en + 0.35 * ml + 0.20 * pos128k` improves with zero regression (`>= -0.01`) on both EN and ML.

---

## 5. Stage 4 — Export Contract & Fail-Closed Tensor Manifest

Export exactly **116 tensors** to `model.safetensors` + `config.json` + `dflash_vocab_map.i32`:
- Backbone: `fc.weight`, `hidden_norm.weight`, `norm.weight`, `slot_embed.{hint_gate, hint_len_embed, mask_embed, slot_pos_embed}`, `other_head.weight` (`[1, 2048]` BF16), `confidence.temperature` (`[8]` FP32), plus 16 tensors × 5 layers (`layers.0..4.*` including `inj_gate`).
- Folded Host-RAM `AR32` tables: pre-fold `v_in` (`[V, 256]` BF16), `v_out` (`[V, 256]` BF16), `b_out` (`[V]` FP32), plus the 26 small FP32 GRU/attention/calibration weights (`ar_decoder.*`).
- Set `"default_proj": "w4a16"`, `"block_attention": "causal_open"`, `"vocab_map_file": "dflash_vocab_map.i32"`, and the exact `"vocab_map_sha256"` in `config.json`. `xe-serve` verifies every tensor shape, dtype, and SHA-256 fail-closed at load time.

---

## 6. Stage 5 — Runtime Verification Protocol (Zero-Regression Gate)

Every checkpoint and runtime change must pass all five gates before publishing:

1. **0-Spill Dual-SKU Kernel Gate:** `./kernels/build_all.sh` passes with `spillMemSize == 0` on both `bmg_g21` and `bmg_g31`.
2. **Static & CPU Suites:** `python3 tests/audit_static.py` (15/15 gates) and CPU contract/scheduler/AR32 suites (`tests/cpu_suites.py`).
3. **Bit-Exact Lossless Greedy Parity (`ndiff = 0`):** Compare `--greedy` plain vs `--dflash <dir> --dflash-k 7` at `C=1`, `C=4`, `2× GPU --tp 2`, and `XeBit4.9` backwards compatibility — **strictly 0 token differences**. Never report `--greedy` `tok/s` as a headline speed metric.
4. **Matched Real-Sampling Suite (`T=1.0, top_p=0.95, top_k=20`, zero env vars):**
   - 7 English domains + 7 languages on held-out prompts.
   - Full context scaling (`4K -> 16K -> 32K -> 64K -> 128K+` with `--kv-quant int8`).
   - Concurrency scaling (`C=1, 2, 4, 8`) and multi-card VRAM-cap / `--tp 2` verification (explicitly labeling `--vram-cap` runs as `VRAM-cap sim on B70`).
5. **Reproducible Quick Start:**
   ```bash
   xe-serve serve \
     --model <path/to/Qwen4-35B-A3B-EXL3> \
     --dflash SergiioB/Glimpse-Qwen4-35B-A3B \
     --dflash-k 7 \
     --kv-quant int8 \
     --max-seq 262144
   ```
