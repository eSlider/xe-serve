# Upgrade Guide: `xe-serve v0.15.0`

Plain-English upgrade guide for humans and coding agents.

> **New kernel pack required:** `93` required files (`31` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`, `96` total with optional `qwen3_verify_shared_kv`; `0 B` spill on `bmg_g21` & `bmg_g31`), SHA-256 `6feb15bfb04517fb58948f4c188fbc2c0a4e6d8fbf443de759d6c186c8e8240c`. A `v0.14.x` (or `v0.15.0-rc.1`/`rc.2`/`rc.3`) pack fails closed cleanly.

## 1. How to Upgrade (Native or Docker)

**Pre-release soak (`v0.15.0-rc.4` — leaves `Latest` and `:latest` untouched):**
```bash
# Native Linux (downloads the verified 93-file v0.15.0-rc.4 kernel pack & compiles binary)
git fetch --tags && git checkout v0.15.0-rc.4 && ./install.sh --install-bin
xe-serve --version   # xe-serve 0.15.0-rc.4

# Docker (GHCR — does not move :latest or :0.14)
docker pull ghcr.io/sergiiob/xe-serve:v0.15.0-rc.4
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

## 4. DeepSeek-V4.1-Flash (`763B` `1214` & `748B` `1017`) — Quants, RAM/Disk Sizing & Engram/PLE Guide

`v0.15.0-rc.4` ships full native support for **DeepSeek-V4.1-Flash** — both the **latest `1214` (`763B`, 40L, 512 routed experts)** and `1017` (`748B`) — across **EXL3 `mul1`** (`1.5–6.0 bpw`), native **FP8 + MXFP4** (`fp4`), and **XeBit3** (`xebit3_g16_v1`), with automatic multi-GPU pipeline parallelism (`--pp auto`), `0 B`-spill Xe2 XMX DPAS prefill, native **DSpark** speculative decoding (`--dspark 5`, `ndiff = 0`), and automatic **AMD X3D / large-L3** Engram caching.

### Current Checkpoint Availability for the New `1214` (`763B`) vs `1017` (`748B`) — Honest Status
- **NEW `1214` (`763B`) — Works natively on `v0.15.0-rc.4` today:**
  - **EXL3 `2.92bpw` `mul1` calibrated (`199 GiB` / `41` shards, `97.14%` Top-1, `KL 0.00985` vs source):** [**`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`**](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) — 100% pure `mul1` EXL3 (dense + MoE + `head=6b` + `mtp=4b`), zero `.mcg` tags! **Requires the two external FP8 Engram shards** (`model-00047-of-00048.safetensors` & `model-00048-of-00048.safetensors`, `~189 GiB`) from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) passed via `--engram-dir <dir>` (can live on a second NVMe!). Best on **`128–512 GB` RAM** hosts (also runs on `64 GB` RAM with heavier NVMe streaming).
  - **Official FP8 + MXFP4:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`~320 GB` weights + `~189 GiB` FP8 Engram — best for `256–512 GB` RAM hosts).
  - **No public `1214` `2.25bpw` `mul1` yet:** For tight `2× Pro B70 + 64 GB RAM` rigs wanting the smallest `~145 GB` footprint, no calibrated `1214` `2.25bpw` (`mul1`) has been uploaded yet (`turboderp` has `1017` `2.25bpw` only so far).
  - **Watch out for incompatible `1214` uploads (fail-closed by design):**
    - `BobClawblaw/DeepSeek-V4.1-Flash-1214-EXL3-2.5bpw-dense6bpw-mcg` uses the `mcg` codebook (only `mul1` is supported).
    - `PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw` uses hybrid FP8-dense + `.mcg/.mul1` tags (fails closed on `rc.4`).
    - `unigilby/...-1214-SiOQ-2.9bpw-*` / `2.1bpw-*` are TensorFold `SiOQ`, **not** EXL3.
- **Older `1017` (`748B`, pure EXL3 `mul1`) — Works natively today:**
  - **`2.25bpw` (`~145 GB`):** [`turboderp/DeepSeek-V4.1-Flash-1017-exl3`](https://huggingface.co/turboderp/DeepSeek-V4.1-Flash-1017-exl3/tree/2.25bpw) (`--revision 2.25bpw`) — smallest footprint for `2× Pro B70 + 64 GB RAM` until `1214` `2.25bpw` lands.
  - **`2.5–3.07bpw` (`~188–223 GB`):** `BobClawblaw/...-1017-Abyss1-EXL3-2.5bpw-dense6bpw-mul1`, `LibertAIDAI/...-1017-EXL3-2.9bpw`, `cglab-org/...-1017-EXL3-3.07bpw`.

### Recommended Quant, Flags & Storage by Hardware (GPU × Host RAM × NVMe)

| Hardware Setup | Recommended Quant | Required NVMe Space *(Model + Engram)* | Recommended Flags (`xe-serve serve ...`) | Expected Behavior (Observed) |
|---|---|---|---|---|
| **2× Arc Pro B70 (`64 GB` VRAM) + `64 GB` RAM** | **`1214` `EXL3 2.9bpw`** (`Mia-AiLab`) or **`1017` `EXL3 2.25bpw`** (`turboderp`, fastest on 64 GB RAM until `1214` `2.25bpw` drops) | **`~390 GB`** (`1214` `2.9bpw` + shards 47–48) / **`~335 GB`** (`1017` `2.25bpw`) | `--pp auto --devices 0,1 --moe-host-gb 36 --engram-dir <shards_47_48_dir> --dspark 5 --max-seq 32768` *(keep `--moe-host-gb <= 36` on 64 GB desktop systems)* | **Measured live (`1017` `2.25bpw`, `T=1.0, P=0.95`):** `96.0` (cold `4K`) → **`252.0` (`8K`) → `263.7` (`16K`) → `271.0 tok/s` (`32K`)** prefill; `8.05–10.88 tok/s` decode; **`15.6–15.7 tok/s`** sustained 6K+ codegen; warm `256`-tok TTFT **`3.95 s`**. |
| **2× Arc Pro B70 (`64 GB` VRAM) + `128 GB` RAM** | **`1214` `EXL3 2.9bpw` `mul1`** (`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`) | **`~390 GB`** *(199 GiB weights + 189 GiB shards 47–48)* | `--pp auto --devices 0,1 --moe-host-gb 96 --engram-dir <shards_47_48_dir> --dspark 5 --max-seq 32768` | Fits nearly the entire active routed expert working set in `VRAM + L2 RAM`, eliminating most NVMe expert misses. |
| **2×–4× Arc Pro B70 + `256–512 GB` RAM** | **`1214` `EXL3 2.9bpw` `mul1`** (`Mia-AiLab`, `97.14%` Top-1) or **Official `1214` FP8 + MXFP4** | **`~390 GB`** (`EXL3 2.9bpw`) / **`~520 GB`** (`FP8/MXFP4`) | `--pp auto --devices 0,1 --moe-host-gb 240 --engram-dir <shards_47_48_dir> --dspark 5 --max-seq 65536` *(set `--moe-host-gb` to `RAM - 48 GiB`)* | **100% resident in `VRAM + RAM` with zero NVMe expert misses** (`O_DIRECT` only triggers if any cold miss reaches disk). |
| **1× Arc Pro B70 / 2× Pro B60 + `64–128 GB` RAM** | **EXL3 `2.25bpw` `mul1`** (or `1214` `2.9bpw` on 128 GB RAM) | **`~335–390 GB`** | `--pp auto --moe-host-gb 36 --engram-dir <engram_dir> --dspark 5 --max-seq 16384` | Lower L1 VRAM cache share → heavier L2 RAM / L3 NVMe reliance; use fastest Gen4/Gen5 NVMe available. |

### Where to Put Engram / PLE Tables & Practical Rules Observed
1. **Put DeepSeek Engram (`~203 GB` FP8 or `~100 GB` LM4) on fast NVMe — NOT in Host RAM on `64–128 GB` boxes:**
   - DeepSeek-V4.1-Flash stores massive Engram embedding tables on **layer 1 and layer 14** (`~203 GB` in native FP8, or `~100 GB` if compressed to `engram_layer_<L>_lm4.bin`).
   - Always keep your host RAM budget dedicated to **`--moe-host-gb`** (hot routed experts), and leave Engram on NVMe via `mmap`/`pread`.
   - **Multi-NVMe split supported:** Pass **`--engram-dir /nvme1/engram --engram-dir /nvme2/engram`** (repeatable) to split layer 1 and layer 14 across separate NVMe drives so Engram doesn't crowd your model shard disk! For checkpoints without inline `engram.*` hash metadata (such as `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`), generate `engram_meta.safetensors` once with `python3 tools/dsv41_engram_meta.py`.
2. **AMD X3D / Large-L3 CPU Cache Auto-Detection:**
   - `xe-serve` automatically reads CPU L3 cache topology from Linux `sysfs` (e.g. `96 MiB` L3 on Ryzen 5700X3D / 7800X3D / 9800X3D) and pins hot Engram lookup buckets for L3 residency (**~95.9% L3 hit rate** observed — NVMe Engram overhead drops to near zero with zero extra flags).
3. **Zero-bounce `O_DIRECT` NVMe streaming is automatic by default (no flag needed):**
   - `xe-serve` automatically opens checkpoint shards with `O_DIRECT` and streams cold experts straight into pinned host buffers (`alloc_imported_host`) so the Linux page cache does not double-buffer streamed experts or starve `--moe-host-gb` on `64–128 GB` RAM hosts.
4. **Expect a 1-prompt cold warmup (normal & by design):**
   - The first cold `4K` prompt populates the L1 VRAM + L2 RAM expert caches (`~42 s` / `96 tok/s` on `2× B70 + 64 GB RAM`). Once warm, anti-thrash L2 admission holds a **`93.4%` L1+L2 hit rate** across `8K → 16K → 32K`, jumping prefill to **`252–271 tok/s`** and dropping warm TTFT to **`3.95 s`**.
5. **Qwen4 PLE table placement reminder (`0` extra VRAM):**
   - `16–32 GB` RAM: `ngram_lm4_row128.bin` (`9.54 GiB`, `mmap-fast` on NVMe/RAM).
   - `32–48 GB` RAM: `ngram_int8_row128.bin` (`19.37 GiB`).
   - `64+ GB` RAM (or fast NVMe): lossless `ngram_bf16.bin` (`38.15 GiB`, `--ngram-residency ram|nvme`).

---

## 5. Key New Flags & Agent Checklist

| Flag / Env | Plain-English Meaning |
|---|---|
| `--pp auto` · `--devices 0,1,...` | Automatic multi-GPU pipeline split across Arc cards (DeepSeek-V4.1-Flash & supported multi-GPU models), sizing each GPU's VRAM expert cache automatically. |
| `--dspark <N>` | Enable native DeepSeek-V4.1-Flash DSpark speculative drafting (recommended `--dspark 5`; `ndiff = 0` greedy parity verified). |
| `--engram-dir <DIR>` · `--engram-format auto\|fp8\|lm4` | Repeatable directory search paths for DeepSeek Engram tables (lets you split L1 & L14 across two NVMe drives). |
| `--exl3-prefill-dtype auto\|fp16\|int8` (`XE_EXL3_PREFILL_DTYPE`) | Prefill compute mode. `auto` (default) uses fast INT8 on Qwen4 routed experts (`<= 5 bpw`) and Qwen3.8/Llama L2-Strip (`2.0×`/`1.43×`), exact FP16 on Gemma-4 and `>= 6 bpw`. |
| `--moe-host-gb <GiB\|auto>` | Host RAM expert mirror. **Agents: use `16` (not `14`) for Qwen4 EXL3 4.17 on 16 GB cards (`32 GB+` RAM); use `36` on `64 GB` RAM / `96` on `128 GB` RAM for DeepSeek.** |
| `--ngram-residency auto\|ram\|nvme\|mmap` | Where the Qwen4 host PLE table lives (`LM4` `9.54 GiB` / `INT8` `19.37 GiB` / lossless `BF16` `38.15 GiB`). |
| `XE_EXL3_DENSE_I8=0\|1` | Unpack `>= 6 bpw` spine to INT8 at load (default `1`). Set `0` if you need bit-identical `--tp 2` vs `1× GPU`. |
| `XE_EXL3_DENSE_STRIP=0\|1`, `XE_EXL3_MOE_PRE_TILE=auto\|32\|128` | Toggle L2-Strip dense prefill (default `1`) or Qwen4 MoE prefill tile. |
| `XE_TP_NO_P2P=1`, `XE_NO_TP_RS_FUSE=1`, `XE_GDN_SSTATE=bf16` | Force host-memory TP (no P2P), disable fused INT8 reduce-scatter, or halve Qwen4 recurrent state (`60 → 30 MiB/slot`) for `C=16..32`. |

**Fail-closed rules (never guess a format):** Rejects non-`mul1` codebooks (including `mcg` DeepSeek EXL3 uploads and turboderp's legacy `Llama-3.1-8B-Instruct-exl3` `4.0bpw`), unsupported expert bitrates, mixed `q/k/v` storage, `--tp 2` with `--moe-cache-slots`, `--tp 2` on non-Qwen4 EXL3 engines, and any kernel with `spillMemSize != 0`.

**Known limits:** For **`1214`**, **`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`** (`199 GiB`, 100% pure `mul1`, pass `1214` shards 47–48 via `--engram-dir`) and official `1214` FP8+MXFP4 (`256–512 GB` RAM) work natively today — no `1214` `2.25bpw` `mul1` exists yet (`1017` `2.25 / 2.5 / 2.9 / 3.07bpw` `mul1` also work natively; `PixelML` hybrid FP8-dense+EXL3 and `mcg` uploads fail closed on `rc.4`); NemotronH EXL3 was verified via CLI; Inkling-2 EXL3 on a synthetic checkpoint; native B570/Pro B50 EXL3 runs await community reports (`#151` / `#148` verified native B580 EXL3 `3.65` / `3.17`, `#157` native Pro B60 EXL3 `3.65`, `#155` `2× B70` EXL3 `5.13`); on `bmg_g21` (B580) the default INT8 group-32 HC weights cost `~5%` MTP-K2 decode (`#148`, use `XE_HC_G32=0`); a `2×` prompt of exactly `8,191` tokens had `1/32` token drift vs single-chunk.

---

## 6. Community PRs & Fixes Shipped in `v0.15.0`

Thank you to everyone who shipped PRs, bug reports, and native Intel Arc receipts:
- **`@Danmoreng`** — opt-in compact `65,536`-token EXL3 MTP draft vocab & batch depth limits (`#154`), Qwen4 MTP/Glimpse QSA transition boundary fix (`#152`), opt-in Qwen4 prefill shortcuts & two-request MTP depth (`#125`, `#127`), MTP lookahead check across Tier-1/2/3 prefix cache (`#120`), bounded CPU MTP sampling (`#129`), HTTP `top_p=0` (`#116`), GCC 12 / `CXX` CPU tests (`#118`), DFlash block-16 chaining (`#123`), `xe_release_bench.py` hardening (`#122`).
- **`@popisec22`** — Tier-1 live-slot reuse above `C > 8` (`#113`, `0% → 89–100%`), preserved tool-call argument key order across OpenAI/Anthropic/Responses (`#141`), scheduler queue metrics & `--log-requests` (`#142`).
- **`@timnevits`** — opt-in penalty history window (`#150`).
- **`@sneakyjoe-agent`** — native `2× Pro B70` EXL3 `5.13` receipt (`#155`).
- **`@RileyCurrin`** — batched DFlash stop-token commit fix (`#114`). **`@OMSKremer`** — `xe_release_bench.py --tp`, Qwen3 MTP & context-depth sweep (`#149`), Qwen3 hybrid TP MTP top-k & `inspect` KV sizing (`#112`).
- **Issues & native receipts:** first native Arc Pro B60 EXL3 `3.65` (`#157`), native Arc B580 EXL3 `3.65` (`#151`, `@Pipshag`), native B580 XeBit4.3 vs EXL3 `3.17` and the `XE_HC_G32` finding (`#148`, `@vogeligor-oss`), native B70 XeBit4.9 (`#147`), `2× B70` field notes (`#153`), batched multi-slot speculation (`#111`), Unicode number tokenization (`#130`, `@florianhoffmann305`, `@vogeligor-oss`), packed MTP census (`#131`, `@maxious`), clearer Level-Zero virtual-memory refusal errors (`#139`, `@thebaronofsd`, `@vogeligor-oss`), ZFS `recordsize=4K` PLE note & native B70 receipt (`#138`, `#93`, `#143`, `@dtarkent2-sys`).

---

## 7. Optional: Share a Sanitized Hardware Report (~3 min)

On a **B570, B580, Pro B50, Pro B60, Pro B65, multi-GPU rig, or 16 GB RAM PC**, generate a privacy-sanitized report (no hostnames, IPs, or paths; never auto-uploads):

```bash
python3 tools/xe_release_bench.py report --model <model_dir> --profile quick --out hardware_report.md
```

Paste into **[Native Hardware Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**. *Coding agents: strictly optional — ask the user first.* Missing a model? Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)**.
