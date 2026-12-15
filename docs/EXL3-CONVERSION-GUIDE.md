# EXL3 for xe-serve: Convert, Check, Run

`xe-serve` `v0.15.0` loads **EXL3** (`mul1` codebook) from [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT) with no conversion step. Skip to section 4 if a ready checkpoint exists. XeBit checkpoints keep working.

| Family | Ready checkpoint we ran | Notes |
|---|---|---|
| Qwen4-35B-A3B | `turboderp/Qwen4-35B-A3B-exl3` rev `4.17bpw_h5_ng8` | Needs the shared PLE table. 1 GPU, `--tp 2`, or 3-tier expert cache |
| Gemma-4 12B | `turboderp/gemma-4-12B-it-exl3` rev `4.00bpw_mul1` | `lm_head` EXL3 (`6.0 bpw`) or tied |
| Qwen3.8-27B (dense) | `turboderp/Qwen3.8-27B-exl3` (`4.00 bpw`) | Only `4.0 bpw` was run |
| NemotronH 30B-A3B | `YeahItsHunter/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-exl3-4bpw` | Experts `4.0 bpw`, spine + head `6.0 bpw` |
| Llama-3.1 8B | community `mul1` `4.00 bpw` (`hb6`) | turboderp's `Llama-3.1-8B-Instruct-exl3` `4.0bpw` branch is legacy `3inst`; `xe-serve` rejects it |
| Inkling-2 | none public | Tested on a synthetic full-size checkpoint only |

## 1. What you need

| Item | Requirement |
|---|---|
| Convert GPU | NVIDIA (CUDA `sm_75`+) or AMD (ROCm). exllamav3 does not run on Intel Arc: convert elsewhere, copy the folder to the Arc PC |
| Disk | BF16 source + a work dir the size of the output + the output |
| Time | ~0.9–1.3 h per Qwen4-35B-A3B encode on one A100 (projected from encoder throughput) |
| Arc PC | `xe-serve` `v0.15.0`, kernel pack SHA-256 `6feb15bfb04517fb58948f4c188fbc2c0a4e6d8fbf443de759d6c186c8e8240c` (`93` required files) |

## 2. Install exllamav3 (`v1.7.4`)

```bash
pip install <wheel-matching-your-python-torch-cuda>   # https://github.com/turboderp-org/exllamav3/releases
git clone https://github.com/turboderp-org/exllamav3.git && cd exllamav3 && python convert.py -h
```

## 3. Convert (Qwen4-35B-A3B)

```bash
BF16=~/models/Qwen4-35B-A3B; BPW=4.0; OUT=~/models/Qwen4-35B-A3B-exl3-$BPW; WORK=~/work/exl3-$BPW
python convert.py -i "$BF16" -o "$OUT" -w "$WORK" -b $BPW -hb 5 -ngb 8 -cr 125 -cc 4096   # 125 x 4096 = default 250 x 2048 tokens
python convert.py -w "$WORK" -r                                                          # resume after an interruption
```

| Flag | Use | Why |
|---|---|---|
| `-hb` | `5` (or `6`) | `xe-serve` has Qwen4 `lm_head` kernels for 4, 5, 6, 8 bpw only |
| `-ngb` | `8` | Keeps calibration close to the PLE table `xe-serve` serves |
| `-cr` / `-cc` | `125` / `4096` | Rule 3 below |
| `-cb`, `-eb` | leave default (`mul1`, `16`) | Other codebooks stop at load. `embed_tokens` sits in host RAM, so quantizing it saves no VRAM |
| `-rcp` | recipe YAML | Per-tensor bitrates instead of `-b` (pin the spine at 8 bpw: `"*.linear_attn.*": 8`, `"*.self_attn.*": 8`, `"*.mlp.shared_expert.*": 8`). Not run end to end on Qwen4: check the load line first |

Other families use the same flags (default `-cr`/`-cc`, `-hb 6`, keep `mul1`):
`python convert.py -i <bf16> -o <out> -w <work> -b 4.0 -hb 6`. We ran `xe-serve` on the ready checkpoints above, not on outputs of these exact commands.

### The 4 `xe-serve` rules

1. **`mul1` only.** `xe-serve inspect` and the loader reject `mcg`, `3inst` and legacy v0.0.0 files, non-`mul1` codebooks and bitrates without a kernel (experts: `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0` bpw, one bitrate per layer and projection). `q/k/v` must be all EXL3 or none.
2. **Spine at `>= 6.0 bpw`.** The spine is everything outside the routed experts (GDN, attention `q/k/v/o`, shared expert). At `>= 6 bpw` it unpacks at load to fast INT8 `int8_had128` with `0.00 GiB` extra VRAM (`XE_EXL3_DENSE_I8=0` turns it off). A `5.0 bpw` spine measured `-13.8%` decode and `-24.7%` prefill at `4K` (real sampling, `1× B70`, `n=3`).
3. **Calibrate Qwen4 at `4K` tokens** (`-cc 4096`). Qwen4 sparse attention starts at token `2,052` (`first_sparse_pos = 2051`), so `2K` rows never exercise it. Use a mix (prose, code, math, tool-call JSON, multilingual) with zero overlap with your eval text; `-cd mix.safetensors` takes an `input_ids` tensor of shape `(rows, cols)`. The size of the gain on EXL3 alone is not isolated: a community run changed corpus and length together and saw Qwen4 KL fall `0.0471 -> 0.0312`. Gemma-4, Llama and Qwen3.8 can use `2K`–`4K`.
4. **Keep the PLE table exact (Qwen4).** `xe-serve` ignores the checkpoint's `ngram_embedding.safetensors` and reads `--ngram-table`. Never serve a lossy count-pruned table: swapping one for the exact table cut Code KL `46.4%` on a public checkpoint.

### PLE table ladder (3 tiers, 0 extra VRAM, same engine path)

| Table | Size | Host RAM / disk | Get it |
|---|---:|---|---|
| `ngram_lm4_row128.bin` (`LM4`) | `9.54 GiB` | 16–32 GB RAM | `hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin` |
| `ngram_int8_row128.bin` (`INT8`, default) | `19.37 GiB` | 32–48 GB RAM | `hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin` |
| `ngram_bf16.bin` (`BF16`, lossless) | `38.15 GiB` | 64+ GB RAM pinned (~0 speed cost), or `--ngram-residency nvme` (`O_DIRECT`, `256 MiB` cache) on 16–32 GB RAM | `python3 tools/export_qwen4_ngrams.py --bf16-dir <Qwen4 BF16 dir> --out-dir <dir> --formats bf16` |

## 4. Check before you serve

```bash
python3 tools/xe_census.py "$OUT" --int8-runtime-head      # effective bpw, label EXL3-<bpw>, context-fit table
xe-serve inspect "$OUT" --verify-sha256                    # tensor groups (.trellis/.suh/.svh); fails closed on legacy files
xe-serve serve --model "$OUT" --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin --port 8000
# [Qwen4] Loaded 40L EXL3 (mul1, dense=8.0b(i8_had128), moe=4.0/4.0b, ...) | VRAM weights=17.19 GiB
```

`dense=…(i8_had128)` = INT8 fast spine; `(exl3)` = slower native path. The census counts the host embedding, so its bpw is higher than the repo name. Contributors: `python3 tests/release_smoke_matrix.py --model "$OUT"` (`ndiff = 0` parity) and `docs/QUANTIZING-MODELS.md` for KL.

**Qwen4 vision & embedded MTP.** Upstream EXL3 Qwen4 checkpoints embed `F16` + EXL3 `mul1` `model.visual.*` tensors and an EXL3-quantized `mtp3.safetensors`. `xe-serve` loads and converts embedded `F16`/EXL3 `mul1` vision weights to BF16 natively on startup (supporting both `--vision-residency vram` and `--vision-residency ram`, zero extra flags; pass `--no-vision` on 10–12 GB cards or for 1M context). Incompatible EXL3 `mtp3.safetensors` auto-disables cleanly; pass `--mtp-weights <qwen4_mtp_1207_xebit4.safetensors> --mtp-k 2` for MTP, or `--no-mtp` to silence.

## 5. Run it (all cards & 6 families)

```bash
# Download Qwen4 EXL3 without the duplicate 19.37 GiB ngram_embedding.safetensors (pick ONE revision):
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.17bpw_h4_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.17
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE
PLE=~/models/Qwen4-35B-A3B-PLE

# Qwen4, B570 / B580 (10-12 GB, 32 GB RAM): EXL3 3.65 (quality) or 3.17 (speed) — use --moe-host-gb 4 + ngram_lm4_row128.bin on 16 GB RAM
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000
# Qwen4, Pro B50 (16 GB, 32+ GB RAM): EXL3 4.17 needs --moe-host-gb 16 (15.15 GiB experts); 3.65 / 3.17 fit --moe-host-gb 14
# Qwen4, Pro B60 / B65 / B70 (24-32 GB), 100% resident (1M on 32 GB: --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --mtp-weights $PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --port 8000
# Qwen4, 2 GPUs: add --tp 2 --tp-collective-dtype int8 (no --moe-cache-slots with --tp 2)
# Gemma-4 12B (DFlash: add --dflash ~/models/gemma4-12B-it-DFlash --dflash-k 4)
xe-serve serve --model ~/models/gemma-4-12B-it-exl3 --kv-dtype bf16 --max-seq 32768 --port 8000
# Qwen3.8-27B
xe-serve serve --model ~/models/Qwen3.8-27B-exl3 --kv-quant int8 --max-seq 262144 --port 8000
# Llama-3.1 8B (many users, INT8 KV)
xe-serve serve --model ~/models/Llama-3.1-8B-Instruct-exl3 --kv-quant int8 --max-seq 33024 --max-concurrent 16 --port 8000
# NemotronH 30B-A3B (tested from the CLI; HTTP serving with EXL3 not tested)
xe-serve --model ~/models/Nemotron-3.5-Lightning-30B-A3B-exl3 --max-seq 8192 --chat "Your question" --max-tokens 256 --temp 1.0 --top-p 0.95 --top-k 0
# Inkling-2: xe-serve serve --model <dir>   (no public EXL3 checkpoint yet)
```

## 6. `--exl3-prefill-dtype auto|fp16|int8` (env `XE_EXL3_PREFILL_DTYPE`)

| Engine | `auto` (default) | `fp16` | `int8` |
|---|---|---|---|
| Qwen4 | INT8 zero-bias kernels for routed experts at `<= 5 bpw`; exact FP16 above | Exact FP16 | INT8 W8xA8 at `<= 5 bpw` |
| Qwen3.8 / Llama-3.1 | INT8 **L2-Strip** (dequant once into L2, one XMX GEMM) for `<= 5 bpw`, from `256` rows | Exact FP16 strips from `1,536` rows | Same as `auto` |
| Gemma-4 12B | Exact FP16 L2-Strip (`--prefill-chunk 2048`): the 48-layer residual + logit softcap amplifies INT8 prefill noise past the KL gate | Same | Opt-in INT8 (`1.38–1.56×` faster, DFlash `K=4` `ndiff = 0`) |
| NemotronH | Spine INT8 at load, experts on FP16 prefill kernels | Not tested | Not tested |

`XE_EXL3_DENSE_STRIP=0` restores per-tile kernels (same-binary A/B). L2-Strip ran on silicon only on `bmg_g31` (B70); `bmg_g21` cards pass the `0 B` spill gate but are untested.

## 7. Which EXL3 size, which card (Qwen4-35B-A3B)

| Card | Pick | GPU weights | Evidence (`VRAM-cap sim on B70` unless noted Native) |
|---|---|---:|---|
| B570 (10 GB) | **EXL3 3.65** (quality) or **EXL3 3.17** (speed) | `15.33` / `13.40 GiB` + cache | `9.2 GiB` cap (`host 14`, `ndiff=0`): `3.17` **`94.18` / `123.66`** MTP-K2 · `3.65` **`88.12` / `101.89`** |
| B580 (12 GB) | **EXL3 3.65** (`-40%` coding KL vs XeBit4.3) or **EXL3 3.17** | `15.33` / `13.40 GiB` + cache | `11.2 GiB` cap (`host 14`, `ndiff=0`): `3.17` **`94.32` / `122.13`** (beats XeBit4.3 `91.92`/`119.66`) · `3.65` **`89.51` / `110.57`** (`4,861` slots) |
| Pro B50 (16 GB) | **EXL3 4.17** (`--moe-host-gb 16`), **EXL3 3.65/3.17** (`14`), or `XeBit4.3` | `17.19` / `15.33` / `13.40 GiB` | `15.0 GiB` cap: `4.17` (`host 16`) **`92.97` / `123.49`** · `3.17` (`host 14`) **`95.03` / `125.24`** · `3.65` **`89.63` / `115.65`** |
| Pro B60 (24 GB) | **EXL3 4.17** (default) or **EXL3 3.65** (max KV), 100% resident | `17.21` / `15.33 GiB` | `22.8 GiB` cap: `4.17` **`124.53` / `175.21`** (`+0.51 GiB` KV vs XeBit4.9) · `3.65` **`125.10` / `181.47`** (`5.35 GiB` KV) |
| B65 / B70 (32 GB) | **EXL3 4.17** | `17.19 GiB` | Native B70: `11,570` → `8,873 tok/s` prefill (`4K` → `256K`), `125.1` → `115.5` decode, `298.2` DFlash-7 |
| 2× B60 / B65 / B70 | **EXL3 4.17 `--tp 2`** | `8.89 GiB` per GPU | Native `2× B70`: `13,909–15,502` P2P prefill, `148.97` decode, `241.31` MTP-K2 |

Net KL over the BF16 floor (5-domain suite, lower is better): EXL3 4.17 (`17.20 GiB`) prose `0.04778` / code `0.03764`; 3.17 (`13.22`) `0.10100` / `0.10792`; 2.65 (`11.18`) `0.16527` / `0.17519`.

## 8. Publishing a checkpoint

Name it `<org>/<Model>-exl3` with one revision per size. Keep `quantization_config.json` as `convert.py` wrote it. In the model card list the exllamav3 version, the full `convert.py` command, `xe_census.py` output, the `xe-serve` version, and every speed with its sampler and hardware. Label capped runs `VRAM-cap sim on B70`. Use `--greedy` only for `ndiff = 0` checks, never for a speed.
