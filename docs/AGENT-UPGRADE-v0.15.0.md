# Upgrade Guide: `xe-serve v0.15.0`

Plain-English upgrade guide for humans and coding agents.

> **New kernel pack required:** `87` files (`29` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`; `0 B` spill on `bmg_g21` & `bmg_g31`), SHA-256 `376343817cc64f464aaf87c8ddb76200634bf5a8de93fb1bf34ebeded27b8797`. A `v0.14.x` (or `v0.15.0-rc.1`/`rc.2`) pack fails closed cleanly.

## 1. How to Upgrade (Native or Docker)

**Pre-release soak (`v0.15.0-rc.3` — leaves `main` and `:latest` untouched):**
```bash
# Native Linux (downloads the verified 87-file v0.15.0-rc.3 kernel pack & compiles binary)
git fetch --tags && git checkout v0.15.0-rc.3 && ./install.sh --install-bin
xe-serve --version   # xe-serve 0.15.0-rc.3

# Docker (GHCR — does not move :latest or :0.14)
docker pull ghcr.io/sergiiob/xe-serve:v0.15.0-rc.3
```

**Stable (`v0.15.0` once promoted to `main`):**
```bash
git pull --ff-only && ./install.sh --install-bin   # or: docker pull ghcr.io/sergiiob/xe-serve:v0.15.0
```

Your existing **XeBit** models keep working with zero changes and **zero speed regressions** (`XeBit4.9` is `+3.7%` faster at `4K` and `+22.6%` faster at `256K` on `1× B70` vs `v0.14.0`).

---

## 2. Why We Adopted EXL3 — and What You Gain

Previously, `xe-serve` relied on our own `XeBit` format. Before `v0.15.0`, we tested **27 quantized `Qwen4-35B-A3B` checkpoints across 6 formats** (`EXL3`, `EXLR8`, `Unsloth GGUF`, `XeBit`, `FITQ`, `ISTA`) on the exact same prose + coding accuracy harness:

- **Open ecosystem, zero conversion:** Download standard **EXL3 (`mul1`)** checkpoints straight from Hugging Face and run them directly — no waiting for custom `XeBit` conversions or proprietary files.
- **Higher accuracy in less VRAM:** Trellis coding (`EXL3`) beats scalar quantization (`XeBit` and `GGUF`) at every memory size from `11.5` to `25.1 GiB`. Example: `EXL3 4.17` (`17.19 GiB`) uses **`1.08 GiB` less GPU weight memory** than `XeBit4.9` while scoring better on both prose and code (and beats `Unsloth UD-IQ4_XS` with `-1.29 GiB` less VRAM).
- **More room for long context:** On `24 GB` (`Pro B60`, `VRAM-cap sim on B70`), `EXL3 4.17` frees **`+0.51 GiB` (`+17.2%`)** extra KV cache headroom vs `XeBit4.9`, and on `32 GB` (`B65/B70`) fits **`1M` context** (`--kv-quant k8v4`) in `18.32 GiB`.
- **All 6 model families supported natively:** `Qwen4-35B-A3B` (1×, 2× `--tp 2`, 3-tier offload, 1M), `Gemma-4 12B`, `Qwen3.8-27B`, `NemotronH 30B-A3B`, `Llama-3.1 8B`, and `Inkling-2`.
- **Same top-tier Battlemage speed:** `1× B70` `Qwen4 EXL3 4.17` hits `11,570 → 8,873 tok/s` prefill (`4K → 256K`), `120.2 → 115.5 tok/s` decode, **`298.2 tok/s`** DFlash-7, **`582.5 tok/s`** at `C=32`; `2× B70` hits **`15,502 tok/s`** prefill (`32K`) and **`241.3 tok/s`** MTP-K2 (all real model-card sampling `T=1.0, P=0.95, K=20`).

---

## 3. Should You Switch to EXL3? (Card Picker)

| Your GPU | Best Choice | Why |
|---|---|---|
| **B65 / B70 (`32 GB`)** | **Switch to `EXL3 4.17`** (`17.19 GiB`) | Higher accuracy, `-1.08 GiB` weights, matches `XeBit4.9` speed, `1M` `k8v4` fits |
| **Pro B60 (`24 GB`)** | **`EXL3 4.17`** (or **`EXL3 3.65`** for max context) | `VRAM-cap sim on B70`: `4.17` saves `-0.51 GiB` (`+17.2%` KV); `3.65` gives `5.35 GiB` KV (`+54%`) at `125.1` / `181.5` MTP-K2 |
| **Pro B50 (`16 GB`, 32 GB+ RAM)** | **`EXL3 4.17` (`--moe-host-gb 16`)**, **`EXL3 3.65` (`14`)**, or `XeBit4.3` (`14`) | `VRAM-cap sim on B70`: `4.17` needs `16` (`93.0` / `123.5` MTP-K2); `3.65` (`13.27 GiB` experts) & `3.17` (`11.40 GiB`) fit `14` (`89.6–95.0` / `115.7–125.2` MTP-K2) |
| **B570 / B580 (`10–12 GB`)** | **`EXL3 3.65`** (quality) · **`EXL3 3.17`** (speed) · or `XeBit4.3` | `VRAM-cap sim on B70` (`11.2 GiB`): **`EXL3 3.17`** (`94.3` / **`122.1`** MTP-K2) beats `XeBit4.3` (`91.9` / `119.7`); **`EXL3 3.65`** (`89.5` / `110.6`, `4,861` slots) is smaller and has `-40%` net coding error vs `XeBit4.3` (`EXL3 4.17` is larger: `80.5` / `95.9`) |
| **2× B60 / B65 / B70 (`--tp 2`)** | **`EXL3 4.17 --tp 2`** | Native `2× B70`: `13,909–15,502` prefill, `149.0` decode, `241.3` MTP-K2 |

### How to Switch Qwen4 from XeBit to EXL3 (3 Steps)

1. **Download ONE EXL3 revision** (pass `--exclude ngram_embedding.safetensors` to skip the duplicate `19.37 GiB` shard and reuse your PLE table):
   - `24–32 GB` / `2×` / `Pro B50`: `hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17`
   - `10–16 GB` quality (`-40%` coding error vs XeBit4.3): `--revision 3.65bpw_h5_ng8`
   - `10–12 GB` max speed (beats XeBit4.3 on B580): `--revision 3.17bpw_h4_ng8`
2. **Reuse your existing PLE table and drafter** (`ngram_int8_row128.bin`, `ngram_lm4_row128.bin`, `qwen4_mtp_1207_xebit4.safetensors`, or `DFlash-2`).
   - *Optional lossless PLE (`0` extra VRAM):* `ngram_bf16.bin` (`38.15 GiB`, 64+ GB RAM or `--ngram-residency nvme`), exported via `python3 tools/export_qwen4_ngrams.py --bf16-dir <BF16 dir> --out-dir <dir> --formats bf16`.
3. **Launch with the right flags for your card** (embedded `F16`/EXL3 `mul1` Qwen4 vision loads natively out of the box — pass `--no-vision` on 10–12 GB cards or for `1M` context, and `--mtp-weights` for `1207` MTP since EXL3 `mtp3.safetensors` auto-disables cleanly):
```bash
# 10-12 GB (B570 / B580, 32 GB RAM; use --moe-host-gb 4 on 16 GB RAM)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision

# 16 GB (Pro B50, 32+ GB RAM — use --moe-host-gb 16 for 4.17, or 14 for 3.65/3.17)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --moe-host-gb 16 --mtp-weights ~/models/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision

# 24-32 GB (Pro B60 / B65 / B70, 100% resident; add --tp 2 --tp-collective-dtype int8 on 2 GPUs)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --kv-quant int8 --max-seq 262144 --dflash --dflash-k 7 --max-concurrent 4 --prefill-layer-slice 2
```

For converting your own EXL3 models and launching Gemma-4, Qwen3.8, NemotronH, Llama-3.1, or Inkling-2, see [`docs/EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md).

---

## 4. Key New Flags & Agent Checklist

| Flag / Env | Plain-English Meaning |
|---|---|
| `--exl3-prefill-dtype auto\|fp16\|int8` (`XE_EXL3_PREFILL_DTYPE`) | Prefill compute mode. `auto` (default) uses fast INT8 on Qwen4 routed experts (`<= 5 bpw`) and Qwen3.8/Llama L2-Strip (`2.0×`/`1.43×`), exact FP16 on Gemma-4 and `>= 6 bpw`. |
| `--moe-host-gb <GiB\|auto>` | Host RAM expert mirror. **Agents: always use `16` (not `14`) for Qwen4 EXL3 4.17 on 16 GB cards with 32 GB+ RAM.** |
| `--ngram-residency auto\|ram\|nvme\|mmap` | Where the host PLE table lives (`LM4` `9.54 GiB` / `INT8` `19.37 GiB` / lossless `BF16` `38.15 GiB`). |
| `XE_EXL3_DENSE_I8=0\|1` | Unpack `>= 6 bpw` spine to INT8 at load (default `1`). Set `0` if you need bit-identical `--tp 2` vs `1× GPU`. |
| `XE_EXL3_DENSE_STRIP=0\|1`, `XE_EXL3_MOE_PRE_TILE=auto\|32\|128` | Toggle L2-Strip dense prefill (default `1`) or Qwen4 MoE prefill tile. |
| `XE_TP_NO_P2P=1`, `XE_NO_TP_RS_FUSE=1`, `XE_GDN_SSTATE=bf16` | Force host-memory TP (no P2P), disable fused INT8 reduce-scatter, or halve Qwen4 recurrent state (`60 → 30 MiB/slot`) for `C=16..32`. |

**Fail-closed rules (never guess a format):** Rejects non-`mul1` codebooks (including turboderp's legacy `Llama-3.1-8B-Instruct-exl3` `4.0bpw`), expert bitrates outside `2.0/2.5/3.0/3.5/4.0/5.0/6.0`, mixed `q/k/v` storage, `--tp 2` with `--moe-cache-slots`, `--tp 2` on the 5 non-Qwen4 EXL3 engines, and any kernel with `spillMemSize != 0`.

**Known limits:** NemotronH EXL3 was verified via CLI; Inkling-2 EXL3 on a synthetic checkpoint; native B570/B580/Pro B50/Pro B60 EXL3 runs await community reports; a `2×` prompt of exactly `8,191` tokens had `1/32` token drift vs single-chunk.

---

## 5. 14 Community Fixes Shipped in `v0.15.0`

Thank you to everyone who shipped PRs, bug reports, and native Intel Arc receipts:
- **`@Danmoreng`** — MTP lookahead check across Tier-1/2/3 prefix cache (`#120`), bounded CPU MTP sampling (`#129`), HTTP `top_p=0` (`#116`), GCC 12 / `CXX` CPU tests (`#118`), DFlash block-16 chaining (`#123`), `xe_release_bench.py` hardening (`#122`).
- **`@popisec`** — Tier-1 live-slot reuse above `C > 8` (`#113`, `0% → 89–100%`) and preserved tool-call argument key order across OpenAI/Anthropic/Responses (`#141`).
- **`@RileyCurrin`** — batched DFlash stop-token commit fix (`#114`). **`@OMSKremer`** — Qwen3 hybrid TP MTP top-k & `inspect` KV sizing (`#112`).
- **Issues & native receipts:** batched multi-slot speculation (`#111`), Unicode number tokenization (`#130`, `@florianhoffmann305`, `@vogeligor-oss`), packed MTP census (`#131`, `@maxious`), clearer Level-Zero virtual-memory refusal errors (`#139`, `@thebaronofsd`, `@vogeligor-oss`), ZFS `recordsize=4K` PLE note & native B70 receipt (`#138`, `#93`, `#143`, `@dtarkent2-sys`).

---

## 6. Optional: Share a Sanitized Hardware Report (~3 min)

On a **B570, B580, Pro B50, Pro B60, Pro B65, multi-GPU rig, or 16 GB RAM PC**, generate a privacy-sanitized report (no hostnames, IPs, or paths; never auto-uploads):

```bash
python3 tools/xe_release_bench.py report --model <model_dir> --profile quick --out hardware_report.md
```

Paste into **[Native Hardware Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**. *Coding agents: strictly optional — ask the user first.* Missing a model? Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)**.
