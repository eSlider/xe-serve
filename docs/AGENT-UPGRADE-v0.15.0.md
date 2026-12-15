# Upgrade Guide: `xe-serve v0.15.0`

Plain-English upgrade guide for humans and coding agents.

> **New kernel pack required:** `93` required files (`31` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`, `96` total with optional `qwen3_verify_shared_kv`; `0 B` spill on `bmg_g21` & `bmg_g31`), SHA-256 `3a5bae0fa52f925b40afb34d8e6af26b38f257ddabcde42064ac0357b42819ee`. A `v0.14.x` (or `v0.15.0-rc.1`/`rc.2`/`rc.3`) pack fails closed cleanly.

## 1. How to Upgrade (Native or Docker)

```bash
# Native Linux (downloads the verified 93-file v0.15.0 kernel pack & compiles binary)
git pull --ff-only && ./install.sh --install-bin
xe-serve --version   # xe-serve 0.15.0

# Docker (GHCR)
docker pull ghcr.io/sergiiob/xe-serve:v0.15.0
```

Your existing **XeBit** models keep working with zero changes and **zero speed regressions** (`XeBit4.9` is `+3.7%` faster at `4K` and `+22.6%` faster at `256K` on `1× B70` vs `v0.14.0`).

---

## 2. Why We Adopted EXL3 — and What You Gain

Previously, `xe-serve` relied on our own `XeBit` format. Before `v0.15.0`, we tested **27 quantized `Qwen4-35B-A3B` checkpoints across 6 formats** (`EXL3`, `EXLR8`, `Unsloth GGUF`, `XeBit`, `FITQ`, `ISTA`) on the exact same prose + coding accuracy harness:

- **Open ecosystem, zero conversion:** Download standard **EXL3 (`mul1`)** checkpoints straight from Hugging Face and run them directly — no waiting for custom `XeBit` conversions or proprietary files.
- **Higher accuracy in less VRAM:** Trellis coding (`EXL3`) beats scalar quantization (`XeBit` and `GGUF`) at every memory size from `11.5` to `25.1 GiB`. Example: `EXL3 4.17` (`17.19 GiB`) uses **`1.08 GiB` less GPU weight memory** than `XeBit4.9` while scoring better on both prose and code (and beats `Unsloth UD-IQ4_XS` with `-1.29 GiB` less VRAM).
- **More room for long context:** On `24 GB` (`Pro B60`, `VRAM-cap sim on B70`), `EXL3 4.17` frees **`+0.51 GiB` (`+17.2%`)** extra KV cache headroom vs `XeBit4.9`, and on `32 GB` (`B65/B70`) fits **`1M` context** (`--kv-quant k8v4`) in `18.32 GiB`.
- **All 7 model families supported natively:** `Qwen4-35B-A3B` (1×, 2× `--tp 2`, 3-tier offload, `1M`, **Glimpse v1** drafter, native Vision), **DeepSeek-V4.1-Flash (`763B` `1214` & `748B` `1017`, EXL3 `mul1` + FP8/MXFP4 + XeBit3 + DSpark + `--pp auto`)**, `Gemma-4 12B`, `Qwen3.8-27B`, `NemotronH 30B-A3B`, `Llama-3.1 8B`, and `Inkling-2`.
- **Same top-tier Battlemage speed:** `1× B70` `Qwen4 EXL3 4.17` hits `11,570 → 8,873 tok/s` prefill (`4K → 256K`), `120.2 → 115.5 tok/s` decode, **`275.95 tok/s`** EN avg / **`417.5 tok/s`** `C=8` with **Glimpse v1** (`SergiioB/Glimpse-Qwen4-35B-A3B`), **`298.2 tok/s`** DFlash-7, **`582.5 tok/s`** at `C=32`; `2× B70` hits **`15,502 tok/s`** prefill (`32K`), **`241.3 tok/s`** MTP-K2, and **`374.9 tok/s`** Glimpse v1 (all real model-card sampling `T=1.0, P=0.95, K=20`).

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
   - `10–12 GB` smallest (`13.40 GiB`; ties XeBit4.3 serial on a native B580, `#148`): `--revision 3.17bpw_h4_ng8`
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

## 4. DeepSeek-V4.1-Flash (`763B` `1214` & `748B` `1017`) — Simple Setup Guide (VRAM × RAM × NVMe)

`xe-serve v0.15.0` runs **DeepSeek-V4.1-Flash** natively on Intel Arc Battlemage GPUs across **EXL3 `mul1`** (`1.5–6.0 bpw`), official **FP8 + MXFP4**, and **XeBit3** checkpoints, with automatic multi-GPU pipeline split (`--pp auto`), `0 B`-spill Xe2 kernels, P2P GPU hand-off, native **DSpark** speculative decoding (`--dspark 5`, `ndiff = 0`), and automatic AMD X3D L3 Engram caching.

### How Memory Separation Works (3 Simple Tiers)
1. **GPU VRAM (automatic via `--pp auto`):** Holds the shared dense layers, KV cache, and as many hot routed experts as fit across your GPUs (`--devices 0,1,...`). You do **not** need to size VRAM manually.
2. **Host RAM (`--moe-host-gb <GiB>`):** Holds the warm routed experts that do not fit in VRAM.
   - **Rule of thumb:** set `--moe-host-gb` to **`Your System RAM − 24 GB`** (leave room for Linux/desktop so you never OOM):
     - `64 GB` RAM → **`--moe-host-gb 36`** (up to `40` on headless servers)
     - `128 GB` RAM → **`--moe-host-gb 96`**
     - `256 GB` RAM → **`--moe-host-gb 208`**
     - `512 GB` RAM → **`--moe-host-gb 440`**
3. **Fast NVMe (`--engram-dir <DIR>`, automatic `O_DIRECT`):** Holds any remaining cold experts **plus** the two external FP8 Engram shards (`~189 GiB`).
   - **No `--moe-direct-io` flag exists:** `xe-serve` enables zero-bounce `O_DIRECT` NVMe streaming automatically (with buffered fallback if the filesystem refuses `O_DIRECT`).
   - **Keep Engram on NVMe** (never waste `64–128 GB` host RAM on it). You can split layer 1 and layer 14 across two NVMe drives by repeating `--engram-dir /nvme1 --engram-dir /nvme2`.
   - **Instant warm starts (`--moe-hot-profile <file>`):** Saves your hottest experts across restarts so the very first prompt starts warm (`2.78×` faster TTFT and `2.04×` faster first-prompt decode).

### Which Model Quant Should You Download?

| Your Rig | Recommended Download (Pure EXL3 `mul1`) | Total NVMe Space *(Model + Engram)* | Notes |
|---|---|---|---|
| **64 GB RAM** (`2× B70` / `2× B60` / `1× B70`) — **Fastest** | **`joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw`** (`148 GiB`, latest `1214`) or **`turboderp/DeepSeek-V4.1-Flash-1017-exl3`** (`--revision 2.25bpw`, `145 GiB`, bundles DSpark) | **`~337 GiB`** (`148 + 189 GiB`) | Smallest footprint & highest speed on 64 GB RAM. Note: `joaosump` omits `mtp.*` (run without `--dspark` unless you add `1214` `mtp.*` shards). |
| **64–128 GB RAM** (`2× B70`) — **Best Quality** | [**`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`**](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) (`199 GiB`, `97.14%` Top-1, `KL 0.00985`, bundles DSpark) | **`~388 GiB`** (`199 + 189 GiB`) | Sweet spot for `128 GB` RAM (~80% of experts fit in VRAM+RAM); also works on `64 GB` RAM with heavier NVMe streaming. |
| **256–512 GB RAM** (`2×–4× B70`) | **`Mia-AiLab` `1214` `2.9bpw`** (`199 GiB`, 100% resident in VRAM+RAM) or **Official [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`FP8 + MXFP4`, `~320 GiB`) | **`~388 GiB`** (`EXL3`) / **`~510 GiB`** (`FP8/MXFP4`) | **Zero NVMe expert misses** after warmup (`100%` VRAM + RAM resident). |

> **Engram setup (one-time for external-Engram `1214` EXL3 uploads):** Download `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` (`~189 GiB`) from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) into a folder and pass `--engram-dir <folder>`. If your EXL3 folder does not include `engram.*` hash metadata, generate `engram_meta.safetensors` once with `python3 tools/dsv41_engram_meta.py`.
> **Incompatible uploads (fail-closed by design):** `mcg` codebooks (`BobClawblaw/...-1214-...-mcg`), hybrid FP8-dense+`.mcg` (`PixelML`), and Apple `SiOQ` (`unigilby`) are refused cleanly — use pure **`mul1`** EXL3 or official FP8+MXFP4.

### Copy-Paste Launch Commands by GPU VRAM × System RAM

> **Prefer 1-click auto-detection?** Run **`xe-serve launcher --open`** (`http://127.0.0.1:8080`) — it auto-detects your GPUs, RAM, and NVMe/SATA disk and builds these exact commands for you.
> **Never mix `1017` and `1214` Engram shards:** pair `1214` models with `deepseek-ai/DeepSeek-V4.1-Flash-1214` shards 47–48 (`~189 GiB`, `~340 GiB` total for `2.25bpw` / `~390 GiB` total for `2.9bpw`), and `1017` models with `deepseek-ai/DeepSeek-V4.1-Flash-1017` shards 47–48. Full copy-paste download blocks and SATA SSD guidance live in [`docs/HARDWARE-SETUP-GUIDE.md` §6](HARDWARE-SETUP-GUIDE.md#6-deepseek-v41-flash-setup-guide-vram-ram-and-nvme).

| Hardware Setup | Ready-to-Run Command (`xe-serve serve --model <dir> --engram-dir <engram> ...`) | Verified Speed / Notes *(Real Sampling `T=1.0, P=0.95`)* |
|---|---|---|
| **1× Pro B70 (`32 GB`) + `64 GB` RAM** | `--moe-host-gb 36 --max-seq 65536 --dspark 5 --moe-hot-profile <dir>/hot.xeh1 --compact-threshold 0.85` | Use `2.25 bpw` (`~340 GiB` disk); fastest Gen4/Gen5 NVMe recommended. |
| **1× Pro B70 (`32 GB`) + `128 GB` RAM** | `--moe-host-gb 96 --max-seq 65536 --dspark 5 --moe-hot-profile <dir>/hot.xeh1 --compact-threshold 0.85` | `2.25 bpw` fits `~128 GiB` in VRAM+RAM (minimal NVMe expert misses). |
| **2× Pro B70 (`64 GB`) + `64 GB` RAM** *(DDR4/DDR5)* | `--pp auto --devices all --moe-host-gb 36 --max-seq 131072 --dspark 5 --moe-hot-profile <dir>/hot.xeh1 --compact-threshold 0.85` *(up to `40` headless; omit `--dspark 5` if checkpoint lacks `mtp.*`)* | **`1017 2.25bpw` (`n=3` med):** `4K` `222.6` → `32K` **`730.3 tok/s`** (`44.2 s` TTFT) · sustain **`21.08 tok/s`** · **`1214 2.25bpw` (`128K`):** **`704–709 tok/s`** `32K` prefill · **`20.54 tok/s`** sustain · `K=5` (`14.56`) beats `K=1..4` (`12.92–14.16`) on 384-tok bursts; warm first prompt **`5.51 s` TTFT**. |
| **2× Pro B70 (`64 GB`) + `128 GB` RAM** | `--pp auto --devices all --moe-host-gb 96 --max-seq 131072 --dspark 5 --moe-hot-profile <dir>/hot.xeh1 --compact-threshold 0.85` | Fits `100%` of `2.25bpw` or `~80%` of `2.9bpw` in `VRAM + RAM`. |
| **4× Pro B70 (`128 GB`) + `64 GB` RAM** | `--pp auto --devices all --moe-host-gb 36 --max-seq 131072 --dspark 5 --moe-hot-profile <dir>/hot.xeh1 --compact-threshold 0.85` *(NEVER `> 36` on `64 GB` RAM!)* | `2.25bpw` is nearly `100%` resident in `128 GB VRAM + 36 GB RAM`; `2.9bpw` `~80%` resident. |
| **4× Pro B70 (`128 GB`) + `128–256 GB` RAM** | `--pp auto --devices all --moe-host-gb 96\|208 --max-seq 131072 --dspark 5 --compact-threshold 0.85` | `2.9bpw` `100%` VRAM+RAM resident (or official `FP8/MXFP4` with `256+ GB` RAM). |
| **SATA SSD (`~0.5 GB/s`, no NVMe)** | Pick **`2.25 bpw`** + `--moe-hot-profile` (and `--dspark 0` on short cold prompts), or use **`Qwen4-35B-A3B EXL3 4.17`** (`17 GiB`, 100% VRAM) | SATA cold expert/Engram misses are `6–14×` slower than NVMe. |

### Every DeepSeek Flag in One Line
- `--pp auto` + `--devices 0,1` (or `all`) — automatically splits layers across your GPUs and sizes VRAM expert caches.
- `--moe-host-gb <GiB>` — host RAM cache for warm experts (`RAM − 24 GB` on desktop).
- `--engram-dir <DIR>` — path to external **FP8** Engram shards (`model-00047/00048-of-00048.safetensors` from the matching official `1214` or `1017` repo, repeatable across 2 NVMe drives). **No public LM4 Engram download exists** (the `9.54 GiB` `LM4` table is for Qwen4-35B-A3B PLE only — DeepSeek reads official FP8 Engram shards straight from NVMe with zero conversion).
- `--dspark 5` — lossless speculative drafting (`ndiff = 0`; requires `mtp.*` weights in the checkpoint).
- `--max-seq <N>` — context window (`131072` fits easily on `2× B70` thanks to compressed MLA KV).
- `--moe-hot-profile <PATH>` — persists hot experts to disk so restarts start warm immediately.
- `--reasoning-effort off|low|high|xhigh` (or request `"reasoning_effort": "off"|"low"|"high"|"xhigh"|1..100`) — controls DeepSeek thinking depth natively.
- `--compact-threshold 0.85` — signals clients via `X-Xe-Compact-Recommended: true` and `/v1/models` effective `max_model_len` before hitting `HTTP 400 context_length_exceeded`.

> **Qwen4 PLE table reminder (`0` extra VRAM):** `16–32 GB` RAM → `ngram_lm4_row128.bin` (`9.54 GiB`); `32–48 GB` RAM → `ngram_int8_row128.bin` (`19.37 GiB`); `64+ GB` RAM → lossless `ngram_bf16.bin` (`38.15 GiB`, `--ngram-residency ram|nvme`).

---

### Reproducing DeepSeek EXL3 logits

For a serial versus DSpark comparison, keep the prompt IDs, **actual prefill chunk boundaries**, compute policy and generation limit identical. Compare `--greedy --dspark 0` with `--greedy --dspark 5` using `--print-tokens`. One `32K` sweep and four `8K` chunks can produce different logits because routed EXL3 experts pick FP16 vs INT8 tile arithmetic by per-expert row count, while serial vs `--dspark 5` stays `ndiff = 0` at every fixed chunk size.

## 5. Key New Flags & Agent Checklist

| Flag / Env | Plain-English Meaning |
|---|---|
| `--pp auto` · `--devices 0,1,...` | Automatic multi-GPU pipeline split across Arc cards (DeepSeek-V4.1-Flash & supported multi-GPU models), sizing each GPU's VRAM expert cache automatically. |
| `--dspark <N>` | Enable native DeepSeek-V4.1-Flash DSpark speculative drafting (recommended `--dspark 5`; `ndiff = 0` greedy parity verified). |
| `--engram-dir <DIR>` · `--engram-format auto\|fp8\|lm4` | Repeatable directory search paths for DeepSeek Engram tables (lets you split L1 & L14 across two NVMe drives). |
| `--moe-host-gb <GiB\|auto>` | Host RAM expert mirror (`16` for Qwen4 EXL3 `4.17` on 16 GB cards; `36` on `64 GB` RAM / `96` on `128 GB` RAM / `208` on `256 GB` RAM for DeepSeek). |
| `--moe-hot-profile <PATH>` | Persistent hot-expert ranking (`XEH1`) for Qwen4 MoE and DeepSeek-V4.1-Flash — eliminates cold-start slowdown after restart. |
| `--compact-threshold <0..1>` (`XE_COMPACT_THRESHOLD`) | Fraction of effective context (`min(max_seq, kv_pool_capacity)`, default `0.85`, `0` disables) at which `X-Xe-Compact-Recommended: true` and preflight `compact_recommended` fire before `HTTP 400 context_length_exceeded`. |
| `--exl3-prefill-dtype auto\|fp16\|int8` (`XE_EXL3_PREFILL_DTYPE`) | Prefill compute mode (`auto` uses fast INT8 on Qwen4 `<= 5 bpw` and Qwen3.8/Llama L2-Strip, exact FP16 on Gemma-4 and `>= 6 bpw`). |
| `--ngram-residency auto\|ram\|nvme\|mmap` | Where the Qwen4 host PLE table lives (`LM4` `9.54 GiB` / `INT8` `19.37 GiB` / lossless `BF16` `38.15 GiB`). |
| `XE_EXL3_DENSE_I8=0\|1`, `XE_EXL3_NO_SK=1` | Unpack `>= 6 bpw` spine to INT8 at load (`0` for bit-exact `--tp 2` vs `1×`); disable Split-K narrow dense decode (`1` restores single-pass). |
| `XE_EXL3_DENSE_STRIP=0\|1`, `XE_EXL3_MOE_PRE_TILE=auto\|32\|128` | Toggle L2-Strip dense prefill (default `1`) or Qwen4 MoE prefill tile. |
| `XE_TP_NO_P2P=1`, `XE_PP_NO_P2P=1`, `XE_DSV41_LINK_SYNC=1`, `XE_GDN_SSTATE=bf16` | Force host-memory TP / PP hand-off, restore host wait on `--pp`, or halve Qwen4 recurrent state (`60 → 30 MiB/slot`) for `C=16..32`. |

**Fail-closed rules (never guess a format):** Rejects non-`mul1` codebooks (including `mcg` DeepSeek EXL3 uploads and turboderp's legacy `Llama-3.1-8B-Instruct-exl3` `4.0bpw`), unsupported expert bitrates, mixed `q/k/v` storage, `--tp 2` with `--moe-cache-slots`, `--tp 2` on non-Qwen4 EXL3 engines, and any kernel with `spillMemSize != 0`.

**Known limits:** `joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` omits `mtp.*` DSpark weights (`Mia-AiLab` `1214` `2.9bpw` and `turboderp` `1017` `2.25bpw` include them); `PixelML` hybrid FP8-dense+EXL3 and `mcg` uploads fail closed; NemotronH EXL3 was verified via CLI; Inkling-2 EXL3 on a synthetic checkpoint; native B570/Pro B50 EXL3 runs await community reports (`#151` / `#148` verified native B580 EXL3 `3.65` / `3.17`, `#157` native Pro B60 EXL3 `3.65`, `#155` `2× B70` EXL3 `5.13`); on `bmg_g21` (B580) the default INT8 group-32 HC weights cost `~5%` MTP-K2 decode (`#148`, use `XE_HC_G32=0`); a `2×` prompt of exactly `8,191` tokens had `1/32` token drift vs single-chunk.

---

## 6. Community PRs & Fixes Shipped in `v0.15.0`

Thank you to everyone who shipped PRs, bug reports, and native Intel Arc receipts:
- **`@Danmoreng`** — opt-in compact `65,536`-token EXL3 MTP draft vocab & batch depth limits (`#154`), Qwen4 MTP/Glimpse QSA transition boundary fix (`#152`), opt-in Qwen4 prefill shortcuts & two-request MTP depth (`#125`, `#127`), MTP lookahead check across Tier-1/2/3 prefix cache (`#120`), bounded CPU MTP sampling (`#129`), HTTP `top_p=0` (`#116`), GCC 12 / `CXX` CPU tests (`#118`), DFlash block-16 chaining (`#123`), `xe_release_bench.py` hardening (`#122`).
- **`@popisec22`** — Tier-1 live-slot reuse above `C > 8` (`#113`, `0% → 89–100%`), preserved tool-call argument key order across OpenAI/Anthropic/Responses (`#141`), scheduler queue metrics & `--log-requests` (`#142`).
- **`@timnevits`** — opt-in penalty history window (`#150`).
- **`@sneakyjoe-agent`** — native `2× Pro B70` EXL3 `5.13` receipt (`#155`).
- **`@RileyCurrin`** — batched DFlash stop-token commit fix (`#114`). **`@OMSKremer`** — `xe_release_bench.py --tp`, Qwen3 MTP & context-depth sweep (`#149`), Qwen3 hybrid TP MTP top-k & `inspect` KV sizing (`#112`).
- **Issues & native receipts:** native Arc Pro B65 Glimpse v1 vs DFlash-2 918-req study (`#165`, `@timnevits`), first native `2× Arc B580 TP=2` EXL3 `3.65` (`#164`, `@PBCOnGit`), native `1× Pro B70` `C=16` `667.4 tok/s` (`#163`, `@dtarkent2-sys`), first native Arc Pro B60 EXL3 `4.17` (`#162`) & `3.65` (`#157`), native Arc B580 EXL3 `3.65` (`#151`, `@Pipshag`), native B580 XeBit4.3 vs EXL3 `3.17` and the `XE_HC_G32` finding (`#148`, `@vogeligor-oss`), native B70 XeBit4.9 (`#147`), `2× B70` field notes (`#153`), batched multi-slot speculation (`#111`), Unicode number tokenization (`#130`, `@florianhoffmann305`, `@vogeligor-oss`), packed MTP census (`#131`, `@maxious`), clearer Level-Zero virtual-memory refusal errors (`#139`, `@thebaronofsd`, `@vogeligor-oss`), ZFS `recordsize=4K` PLE note & native B70 receipt (`#138`, `#93`, `#143`, `@dtarkent2-sys`).

---

## 7. Optional: Share a Sanitized Hardware Report (~3 min)

On a **B570, B580, Pro B50, Pro B60, Pro B65, multi-GPU rig, or 16 GB RAM PC**, generate a privacy-sanitized report (no hostnames, IPs, or paths; never auto-uploads):

```bash
python3 tools/xe_release_bench.py report --model <model_dir> --profile quick --out hardware_report.md
```

Paste into **[Native Hardware Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**. *Coding agents: strictly optional — ask the user first.* Missing a model? Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)**.
