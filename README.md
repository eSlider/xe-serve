<p align="center">
  <img src="docs/assets/xe-serve-banner.png" alt="xe-serve — Standalone C++20 Level-Zero Inference Engine for Intel Arc" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SergiioB/xe-serve/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/xe-serve?style=flat-square&color=0EA5E9" alt="Latest Release" /></a>
  <a href="docs/HARDWARE-SETUP-GUIDE.md"><img src="https://img.shields.io/badge/setup-Hardware%20Guide%20(B570%E2%86%92B70)-10B981?style=flat-square" alt="Hardware Setup Guide" /></a>
  <a href="docs/BENCHMARKS.md"><img src="https://img.shields.io/badge/benchmarks-Verified%20Receipts-2563EB?style=flat-square" alt="Verified Benchmarks" /></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/changelog-Keep%20a%20Changelog-1E3A5F?style=flat-square" alt="Changelog" /></a>
  <a href="https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f"><img src="https://img.shields.io/badge/Hugging%20Face-Models-F59E0B?style=flat-square" alt="Hugging Face Models" /></a>
  <a href="https://discord.gg/VvJ5urCfva"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-334155?style=flat-square" alt="License" /></a>
</p>

<p align="center"><b>English</b> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a></p>

**`xe-serve`** is a standalone C++20 LLM inference engine built directly on Intel **Level-Zero** with prebuilt, hard-gated **0-spill Xe2** kernels for **discrete Intel Arc Battlemage GPUs (`B570`, `B580`, `Pro B50`, `Pro B60`, `Pro B65`, `Pro B65 Super`, `Pro B70`) on Linux**.

- **Standard Hugging Face weights — zero proprietary baking:** Run public **EXL3 (`mul1`)** checkpoints straight off Hugging Face across **all 7 model families** with zero offline conversion or 100+ GB prep step (every XeBit tier and native DeepSeek FP8/MXFP4 also stay supported).
- **Zero Intel oneAPI, SYCL, Python, or PyTorch:** Ships as a small C++20 binary (`g++` + `libze1`) + SHA-256-verified 93-file AOT kernel pack (`bmg_g21` + `bmg_g31` + SPIR-V). Installs in seconds with no multi-GB compiler SDK.
- **Built for every Battlemage card & `16 GB` RAM PCs — not only 32 GB workstation rigs:** Dynamic 3-tier `VRAM -> RAM -> O_DIRECT NVMe` MoE streaming, `9.54 GiB` `LM4` PLE tables, and NVMe prefix-cache spillover bring `Qwen4-35B-A3B` to `10–16 GB` Arc cards and modest host RAM (and `748B` DeepSeek-V4.1-Flash to `2× Pro B70`).
- **7 architectures + multimodal + agentic APIs:** Qwen4 (text + native vision + `--loop` + `--lora` + **Glimpse v1** / DFlash-2 / `1207` MTP), **DeepSeek-V4.1-Flash (`748B`/`763B`, `1017` & `1214`, EXL3 + FP8/MXFP4 + DSpark + multi-GPU `--pp auto`)**, Qwen3.8/3.5 (dense, hybrid & `180B`), Gemma-4 (`E4B`/`12B`/`26B`/`31B`), NemotronH `30B-A3B`, Llama-3.1/3.3, and Inkling-2 — serving **OpenAI Chat**, **Anthropic Messages (`/v1/messages`)**, and **OpenAI Responses (`/v1/responses`)** with fast constrained JSON/tool output and `ndiff = 0` speculative parity.
- **Verified honesty:** Every headline speed uses **real model-card sampling** across full `4K -> 256K+` context curves (never greedy `temp=0` cherry-picks), backed by a hard 0-spill compiler gate on both `bmg_g21` & `bmg_g31`, 15 static ABI/DMA gates, and 130+ CI suites.

> **Not on Linux with a discrete Intel Arc Battlemage GPU?**
> - **Distributed multi-PC LAN clusters, Windows, or Intel AI PCs (Panther Lake / Lunar Lake / Arrow Lake iGPU & NPU):** use **[Cascadia](https://github.com/labscommunity/cascadia)** (Apache-2.0) or **[Cascadia Enterprise](https://cascadia.to)** — the go-to runtime for distributed Intel fleets (measured up to **`310.1 tok/s`** aggregate across 2× 64 GB Panther Lake AI PCs on `Qwen4-35B-A3B` preview). See **[`docs/CASCADIA.md`](docs/CASCADIA.md)**.

---

## Quick Start

### 1. Install (Linux Native or Docker)
```bash
# Prerequisites on Ubuntu/Debian (Intel Level-Zero GPU runtime + C++20 compiler; no oneAPI/SYCL/Python needed):
sudo apt update && sudo apt install -y libze1 libze-dev libze-intel-gpu1 cmake g++

# Linux Native (recommended — downloads the SHA-256-verified 93-file Xe2 kernel pack & builds xe-serve):
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin
xe-serve --list-devices

# Auto-detect your Arc GPU + host RAM and print your exact download + launch commands (or launch the embedded Web UI):
xe-serve quickstart
xe-serve launcher --open          # zero-dep Web UI on http://127.0.0.1:8080 (downloads, recipes, live KV & agent tabs)
```
Prefer zero-build Docker? Pull `ghcr.io/sergiiob/xe-serve:latest` (see [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) for the `docker run` flags; local prebuilt tarballs also work with `./install.sh --prebuilt --bundle <tar.gz>`).

### 2. Download `Qwen4-35B-A3B`
```bash
# Install the Hugging Face CLI if you don't have `hf` yet (add --break-system-packages on Ubuntu 24.04+):
pip3 install --user huggingface_hub

# Pick ONE model (EXL3-first, no conversion; --exclude skips the duplicate 19.37 GiB ngram shard; XeBit4.3/4.9 still work):
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17   # 17.19 GiB (16–32 GB)
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65   # 15.33 GiB (10–16 GB quality; or 3.17bpw_h4_ng8 for the smallest 13.40 GiB)

# Pick ONE PLE table + optional 1207 MTP sidecar (SergiioB/Qwen4-35B-A3B-PLE; 0 extra VRAM):
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE    # 9.54 GiB (16 GB RAM)
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE   # 19.37 GiB (32+ GB RAM)
# Lossless BF16 PLE (38.15 GiB, 64+ GB RAM or --ngram-residency nvme): see docs/EXL3-CONVERSION-GUIDE.md

# Optional Apache-2.0 DFlash-2 drafter (best on 24–32 GB cards):
xe-serve addon install dflash
```

### 3. Launch (Exact Recipes — Pick Your Card & RAM)
*(On `10–16 GB` cards, `--moe-host-gb` caps pinned host RAM for cold experts and `--moe-hot-profile` keeps hot experts warm in VRAM; `--no-vision` frees `~1 GiB` on `10–12 GB` cards.)*
```bash
PLE=~/models/Qwen4-35B-A3B-PLE; MTP=$PLE/qwen4_mtp_1207_xebit4.safetensors

# 1x Arc B570 / B580 (10–12 GB VRAM): --moe-host-gb 4 (16 GB RAM) or 14 (32 GB RAM); exl3-3.65 (quality) or exl3-3.17 (smallest)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-3.65 --ngram-table $PLE/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B50 (16 GB VRAM) + 32+ GB RAM — EXL3 4.17 needs --moe-host-gb 16 (or exl3-3.65 / XeBit4.3 with 14)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --moe-cache-slots auto --moe-host-gb 16 --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# 1x Arc Pro B60 (24 GB VRAM) + 32+ GB RAM — EXL3 4.17, 100% resident (or exl3-3.65 for +54% KV)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --max-concurrent 4 --mtp-weights $MTP --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072 --port 8000

# 1x Arc Pro B65 / B65 Super / B70 (32 GB VRAM) — low-latency coding (or --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1 for 1M)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --port 8000

# 2x Arc Pro B60 / B70 (TP=2)
xe-serve serve --model ~/models/Qwen4-35B-A3B-exl3-4.17 --ngram-table $PLE/ngram_int8_row128.bin \
  --tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7 --max-seq 1048576 --port 8000
```

> **Running DeepSeek-V4.1-Flash (`748B`/`763B`)?** Jump straight to **[`docs/HARDWARE-SETUP-GUIDE.md` §6](docs/HARDWARE-SETUP-GUIDE.md#6-deepseek-v41-flash-setup-guide-vram-ram-and-nvme)** for the exact VRAM × RAM × NVMe/SATA table and copy-paste download + launch commands — or run **`xe-serve launcher --open`** for 1-click auto-detection.

### 4. Connect Coding Agents Directly (OpenAI, Anthropic & Responses APIs)
```bash
xe-serve agent claude   --model ~/models/Qwen4-35B-A3B-exl3-4.17   # native /v1/messages
xe-serve agent codex    --model ~/models/Qwen4-35B-A3B-exl3-4.17   # native /v1/responses (stateful)
xe-serve agent opencode                                           # reuses running server on :8000
xe-serve agent pi       --model ~/models/Qwen4-35B-A3B-exl3-4.17
```

---

## Why `xe-serve`?

| What Matters on an Intel Arc PC | How `xe-serve` Handles It |
|---|---|
| **Standard HF weights, zero lock-in** | Runs standard public **EXL3 (`mul1`)** checkpoints directly across all 7 model families with zero offline weight-baking or huge prep disk overhead (plus full XeBit and native DeepSeek FP8/MXFP4 compatibility). |
| **Zero oneAPI / SYCL / Python bloat** | Pure C++20 (`g++` + `libze1`) + prebuilt SHA-256-verified 93-file **0-spill** Xe2 kernel pack (`./install.sh --install-bin` or Docker). No multi-GB compiler SDK or fragile runtime pinning. |
| **Every Arc card (`10–32 GB`) & `16 GB` RAM PCs** | Streams cold MoE experts (`VRAM -> RAM -> O_DIRECT NVMe`), uses `9.54 GiB` `LM4` PLE tables, and spills cold prefix cache to NVMe (`--prefix-cache-nvme-dir`) — no 45–64 GB RAM wall or workstation-only lock-in. |
| **True `1M` single-card context & smooth concurrency** | Fits `1,048,576` tokens on one 32 GB GPU (`--kv-quant k8v4`), cuts concurrent prefill decode stutter `p99 TBT` by **`9.5×`** (`--prefill-layer-slice 2`), and scales to `C=32` (`604.3 tok/s` sampled, XeBit4.9). |
| **7 model families, 3 agent APIs & strict honesty** | Qwen4 (text + vision + `--loop` + `--lora` + **Glimpse v1**), **DeepSeek-V4.1-Flash (`748B`/`763B`)**, Gemma-4, Qwen3.8 (`27B`/`180B`), NemotronH, Llama-3.1 and Inkling-2; OpenAI + Anthropic + Responses APIs; fast constrained JSON/tools; bit-exact speculative parity (`ndiff = 0`); real model-card sampling across full context curves. |

---

## Community Verified Receipts & Reference Scaling

Real third-party community machines alongside our `1×` / `2×` Arc Pro B70 reference rig (full curves, quality KL tables, and exact commands in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** and **[`CHANGELOG.md`](CHANGELOG.md)**):

| Hardware | Source / Receipt | Model & Mode | Verified Result |
|---|---|---|---|
| **1× Arc Pro B65 (32 GB)** | Community [`#165`](https://github.com/SergiioB/xe-serve/issues/165) & [`#106`](https://github.com/SergiioB/xe-serve/issues/106) (`@timnevits`, `v0.15.0-rc.4` / `v0.14.0`) | `Qwen4` **EXL3 `4.17` Glimpse v1** & `XeBit4.9` `k8v4` | `#165` (918 sampled reqs): Glimpse v1 **`216.9`** code / **`199.7`** EN mean (`+3.7%` vs DFlash-2, **`181.9` @ `157K`**, `36/36` `ndiff = 0`, 2-chat `256K` cache `49.2 s → 0.41 s`) · `#106`: **`1,048,320` live** (`78.2 tok/s`, `27.70 GiB`) |
| **2× Arc Pro B70 (64 GB)** | Community [`#155`](https://github.com/SergiioB/xe-serve/issues/155) (`@sneakyjoe-agent`, `v0.15.0-rc.3`) & [`#77`](https://github.com/SergiioB/xe-serve/issues/77) (`@jds1-ai`, `v0.14.0`) | `Qwen4` EXL3 `5.13` & `XeBit4.9`, `TP=2` | `#155` (EXL3 `5.13`): **`159.28`** `--tp 2` serial (`+28%` vs `124.37` `1×`) · **`16,648`** 4K prefill · `305.6–327.8` dual-card serve (`356K` live) · `#77`: **`275.7`** DFlash-7 · `266.7` `C=4` |
| **1× & 2× Arc Pro B60 (24 GB)** | Community [`#162`](https://github.com/SergiioB/xe-serve/issues/162) & [`#157`](https://github.com/SergiioB/xe-serve/issues/157) (`v0.15.0-rc.3`), [`#133`](https://github.com/SergiioB/xe-serve/issues/133) / [`#132`](https://github.com/SergiioB/xe-serve/issues/132) (`@maxious`, `v0.14.1`) | **EXL3 `4.17` / `3.65`** & `XeBit4.9` (`1×`), `XeBit6.1` (`2× TP=2`) | `#162` (**EXL3 `4.17`**, resident): **`94.5`** serial · **`132.4`** MTP · `slice=2` `165 → 27.5 ms` · `13.9×` prefix cache · `#157` (`3.65`): **`92.6`** / **`126.4`** MTP-K2 · `#133`/`#132`: `1× B60` **`348.3`** `C=8`, `2× B60` **`217.0` @ `256K`** |
| **1× Arc Pro B50 (16 GB, 70W)** | Community [`#74`](https://github.com/SergiioB/xe-serve/issues/74) / [`#40`](https://github.com/SergiioB/xe-serve/issues/40) (`@VisorDTE`, `v0.14.0`) & [`PR #58`](https://github.com/SergiioB/xe-serve/pull/58) | `Qwen4-XeBit3 / 4.3`, DFlash-2 / MTP-K2 | `v0.14.0` RAG (`XeBit3` + DFlash-2 + `slice=2`): **`103.7 tok/s`** (`95.5%` cache hit) · `512K` INT8 live · **`77.9 tok/s`** MTP-K2 + Vision (`PR #58`) |
| **1× & 2× Arc B580 (12 GB)** | Community [`#164`](https://github.com/SergiioB/xe-serve/issues/164) (`@PBCOnGit`, `2× TP=2`), [`#151`](https://github.com/SergiioB/xe-serve/issues/151) (`@Pipshag`) & [`#148`](https://github.com/SergiioB/xe-serve/issues/148) / [`#43`](https://github.com/SergiioB/xe-serve/issues/43) / [`#49`](https://github.com/SergiioB/xe-serve/issues/49) (`@vogeligor-oss`) | `Qwen4` **EXL3 `3.65` / `3.17`** & `XeBit4.3`, `Gemma-4 12B` | `#164` (**`2× B580 TP=2` EXL3 `3.65`**): **`139.4`** serial · **`183.0`** MTP-K3 · **`8,489`** 19K prefill · **`259.7`** `C=4` · `#151` (`1×` EXL3 `3.65`, display): **`83.0`** / **`108–120`** MTP+Vis · `#148`: XeBit4.3 **`85.2`** / **`114.2`** MTP-K2 · Gemma-4 **`73.2`** |
| **1× Arc Pro B70 (32 GB)** | Author `v0.15.0` (`T=1.0, P=0.95, K=20`), community [`#163`](https://github.com/SergiioB/xe-serve/issues/163) / [`#143`](https://github.com/SergiioB/xe-serve/issues/143) / [`#93`](https://github.com/SergiioB/xe-serve/issues/93) (`@dtarkent2-sys`) & [`#147`](https://github.com/SergiioB/xe-serve/issues/147) | `Qwen4` EXL3 4.17 / XeBit4.9 & `180B` Flash-Next | EXL3 **`125.1`** serial · **`219.4`** MTP-K2 · **`298.2`** DFlash-7 · prefill **`11,570 → 8,873`** (`4K → 256K`) · `#163` (**EXL3 `4.17`, `C=16` `bf16` GDN**): **`667.4 tok/s`** combined (`0.40 J/tok`, 16/16 tools) · `#147` **`135.2` / `188.9`** · `#93` **`154.0` @ `505K`** |
| **2× Arc Pro B70 (64 GB)** | Author `v0.15.0` (EXL3 `--tp 2` & `--pp 2`, `T=1.0, P=0.95`) | `Qwen4` EXL3 4.17 & **`DeepSeek-V4.1-Flash 748B`** EXL3 `2.25` | Qwen4: **`13,909–15,502`** P2P prefill · **`148.97`** decode · **`241.31`** MTP-K2 · **`374.9`** Glimpse v1 · DeepSeek 748B (`40 GiB` host cache, `--dspark 5`, `ndiff = 0`): **`20.54–21.08`** sustained decode · **`381 → 730`** prefill (`8K → 32K`) |
| **1× Arc B570 (10 GB) / 16 GB RAM** | `VRAM-cap sim on B70` *(not native B570)* | `Qwen4-XeBit4.3` + `LM4` NVMe | `66.6–93.1 tok/s` 3-tier NVMe (`9.2 GiB` cap, `ndiff = 0`) — *native B570 receipts welcome below* |
| **Pro B50 / Pro B60 / B580 EXL3** | `VRAM-cap sim on B70` *(not native)*, `v0.15.0` | `Qwen4` EXL3 `4.17 / 3.65 / 3.17` | Pro B50 (`15.0 GiB`): `4.17` (`host 16`) **`92.97`/`123.49`**, `3.17` (`host 14`) **`95.03`/`125.24`** · Pro B60 (`22.8 GiB`): `4.17` **`124.53`/`175.21`** (`+0.51 GiB` KV), `3.65` **`125.10`/`181.47`** (`5.35 GiB` KV; the sim keeps B70 bandwidth, native B60 `#157` is `~26%` lower) · B580 (`11.2 GiB`): **`3.17` `94.32`/`122.13`** beats XeBit4.3 (`91.92`/`119.66`) in the sim only (native `#148`: tie serial, `-6.5%` MTP-K2); **`3.65` `89.51`/`110.57`** (`-40%` coding KL vs XeBit4.3) |

<p align="center">
  <img src="docs/assets/v015-release-overview.png" alt="xe-serve v0.15.0 native EXL3 release overview: 4K to 256K real-sampling scaling on 1x and 2x Arc Pro B70 plus all 6 supported architectures" width="100%" />
</p>

---

## Supported Models & Requests

- **7 supported EXL3 engines (`v0.15.0`, [conversion guide](docs/EXL3-CONVERSION-GUIDE.md)):** **Qwen4-35B-A3B** (also `XeBit4.3 / 4.9 / 6.1 / 8.6`), **DeepSeek-V4.1-Flash (`748B`/`763B`, `1017` & `1214`, EXL3 + native FP8/MXFP4 + DSpark, multi-GPU `--pp auto`)**, **Gemma-4 12B** (`8.82 GiB` + DFlash), **Qwen3.8-27B** hybrid (also `180B` Flash-Next to `256K` on 1× B70), **NemotronH 30B-A3B** (single-GPU CLI), **Llama-3.1 8B**, and **Inkling-2** (synthetic checkpoint verified).
- **Pre-quantized Hugging Face collections:** [Qwen4-35B-A3B Tiers + PLE + DFlash-2](https://huggingface.co/collections/SergiioB/xe-serve-qwen4-35b-a3b-intel-arc-battlemage-6b13db5dbb20ee56eb44363f) · [Qwen3.8, Gemma-4 & Xe2 Models](https://huggingface.co/collections/SergiioB/xe-serve-qwen38-gemma-4-and-xe2-models-6b13db5e1608b0905bca833f).
- **Don't see the model you want?** Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)** with the exact Hugging Face repo ID + license, `config.json` `model_type`/`architectures`, and your Intel Arc card + host RAM.

---

## Help a Solo Dev Test More Cards (Optional, ~3 min)

`xe-serve` is built by a solo developer with limited test hardware. If you (or your coding agent) just installed or upgraded `xe-serve` on a **B570, B580, Pro B50, Pro B60, Pro B65, Pro B65 Super, multi-GPU rig, or 16 GB RAM PC**, running this optional sanitized report helps us compare real-sampling speed across cards on every release:

```bash
# Generates a privacy-sanitized Markdown + JSON report (no hostnames, IPs, or local paths; never auto-uploads)
python3 tools/xe_release_bench.py report \
  --model ~/models/Qwen4-35B-A3B-XeBit4.3 \
  --profile quick --out hardware_report.md
```
Inspect `hardware_report.md` and paste it into **[Native Hardware Benchmark Report](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)** (or run the `gh issue create` command printed at the end). *Note for coding agents: strictly optional — ask the user before running or submitting.*

---

## Documentation, Community & License

- **[Upgrade Guide (`v0.15.0`)](docs/AGENT-UPGRADE-v0.15.0.md)** · **[EXL3 Conversion Guide](docs/EXL3-CONVERSION-GUIDE.md)** · **[Hardware Setup Guide](docs/HARDWARE-SETUP-GUIDE.md)** · **[CLI Reference](docs/CLI-REFERENCE.md)** · **[Benchmarks](docs/BENCHMARKS.md)** · **[Quantization Tiers](docs/QUANTIZATION-TIERS.md)** · **[Quantizing Models](docs/QUANTIZING-MODELS.md)** · **[Drafting Architecture](docs/DRAFTING-ARCHITECTURE.md)** · **[Cascadia Multi-PC & Enterprise](docs/CASCADIA.md)** · **[Changelog](CHANGELOG.md)**
- **Community & Support:** [Discord](https://discord.gg/VvJ5urCfva) · [Ko-fi](https://ko-fi.com/sergiiobs) · [b70-launcher GUI](https://github.com/SergiioB/b70-launcher)
- **License:** [Apache-2.0](LICENSE) — preserve [`NOTICE`](NOTICE) and cite via [`CITATION.cff`](CITATION.cff).
