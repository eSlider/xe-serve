# AGENTS.md — `xe-serve`

Standalone C++20 Level-Zero inference engine with custom **0-spill** Xe2 (Battlemage) OpenCL AOT kernels for the full discrete Intel Arc Battlemage lineup (**Arc B570 / B580 / Pro B50 / Pro B60 / Pro B65 / Pro B65 Super / Pro B70**) on Linux. Pure C++20 (`g++` + `libze1`): **zero Intel oneAPI, zero SYCL compiler, zero Python runtime, zero PyTorch**; optional official Docker image at `ghcr.io/sergiiob/xe-serve` (since `v0.7.1`).

## Core Differentiation & Architectural Pillars

- **Standard public weights, zero proprietary baking:** Native zero-conversion **EXL3 (`mul1`)** across all **7 supported model families** straight from Hugging Face (no custom engine-locked weight bakes, no 100+ GB offline prep pipeline), alongside full zero-regression XeBit and native DeepSeek FP8/MXFP4 support.
- **Zero-bloat install & hard 0-spill AOT pack:** Prebuilt SHA-256-verified 93-file kernel pack (`bmg_g21` + `bmg_g31` + SPIR-V) with a hard `0 B` register-spill gate on every dispatched kernel — no multi-gigabyte oneAPI/SYCL SDK or fragile toolchain pinning.
- **Full consumer-to-workstation hardware coverage (`10–32 GB` VRAM & `16 GB` RAM PCs):** First-class support from `10 GB` B570 / `12 GB` B580 / `16 GB` Pro B50 through `24 GB` Pro B60 and `32 GB` Pro B65 / B65 Super / B70 (`1×` & `--tp 2` / `--pp auto`) via 3-tier `VRAM -> RAM -> O_DIRECT NVMe` MoE streaming, 3-tier PLE (`LM4 9.54 GiB / INT8 19.37 GiB / BF16 38.15 GiB`), and Tier-3 NVMe prefix-cache spillover.
- **7 model families + native multimodal + agentic serving:** Qwen4 (text + native vision + `--loop` + `--lora` + **Glimpse v1** / DFlash-2 / `1207` MTP), **DeepSeek-V4.1-Flash (`748B`/`763B` `1017` & `1214`, EXL3 + FP8/MXFP4 + DSpark + `--pp auto`)**, Qwen3.8/3.5 (dense, hybrid & `180B`), Gemma-4 (`E4B`/`12B`/`26B`/`31B`), NemotronH `30B-A3B` (Mamba-2 + DFlash XMX), Llama-3.1/3.3, and Inkling-2 — with native **OpenAI Chat**, **Anthropic Messages (`/v1/messages`)**, and **OpenAI Responses (`/v1/responses`)** APIs, fast constrained JSON/tool output, and `1M` single-card context (`k8v4`).
- **Provable correctness & benchmark honesty:** Fail-closed format contracts, bit-exact speculative parity (`ndiff = 0`), 15 static ABI/DMA/hygiene gates + 130+ CI suites, and **real model-card sampling** full-context curves (`4K -> 256K+`) only — never greedy `temp=0` speed headlines or mislabeled VRAM-cap simulations.

> **Upgrading to `v0.15.0`?** Start with [`docs/AGENT-UPGRADE-v0.15.0.md`](docs/AGENT-UPGRADE-v0.15.0.md) (new 31-module / 93-file kernel pack SHA-256 `3a5bae0fa52f925b40afb34d8e6af26b38f257ddabcde42064ac0357b42819ee`, **DeepSeek-V4.1-Flash `748B`/`763B` `1017` & `1214`** with EXL3 `mul1` + DSpark + XMX prefill + X3D L3 Engram + `--pp auto`, native zero-conversion EXL3 `mul1` on all 7 engines, **Glimpse v1** drafter `SergiioB/Glimpse-Qwen4-35B-A3B` + Waves 1–4B, native `F16`/EXL3 `mul1` Qwen4 Vision, `--exl3-prefill-dtype auto|fp16|int8`, L2-Strip dense prefill, 3-tier PLE `LM4 / INT8 / BF16`, Pro B50 EXL3 `--moe-host-gb 16`, zero-regression XeBit4.9, and 21 community PRs/fixes). Older hops: [`docs/AGENT-UPGRADE-v0.14.0.md`](docs/AGENT-UPGRADE-v0.14.0.md), [`docs/AGENT-UPGRADE-v0.13.1.md`](docs/AGENT-UPGRADE-v0.13.1.md), [`docs/AGENT-UPGRADE-v0.13.0.md`](docs/AGENT-UPGRADE-v0.13.0.md), [`docs/AGENT-UPGRADE-v0.12.0.md`](docs/AGENT-UPGRADE-v0.12.0.md), [`docs/AGENT-UPGRADE-v0.11.1.md`](docs/AGENT-UPGRADE-v0.11.1.md), [`docs/AGENT-UPGRADE-v0.11.0.md`](docs/AGENT-UPGRADE-v0.11.0.md), [`docs/AGENT-UPGRADE-v0.10.0.md`](docs/AGENT-UPGRADE-v0.10.0.md), [`docs/AGENT-UPGRADE-v0.9.0.md`](docs/AGENT-UPGRADE-v0.9.0.md), [`docs/AGENT-UPGRADE-v0.8.1.md`](docs/AGENT-UPGRADE-v0.8.1.md), [`docs/AGENT-UPGRADE-v0.8.0.md`](docs/AGENT-UPGRADE-v0.8.0.md), [`docs/AGENT-UPGRADE-v0.7.1.md`](docs/AGENT-UPGRADE-v0.7.1.md), [`docs/AGENT-UPGRADE-v0.7.0.md`](docs/AGENT-UPGRADE-v0.7.0.md), [`docs/AGENT-UPGRADE-v0.6.0.md`](docs/AGENT-UPGRADE-v0.6.0.md), [`docs/AGENT-UPGRADE-v0.5.0.md`](docs/AGENT-UPGRADE-v0.5.0.md).

## Repo map

- `src/` — Engine, Level-Zero runtime (`l0_runtime.*`), model engines (`qwen4_model.*`, `qwen3_hybrid_model.*`, `gemma4_model.*`, `inkling2_model.*`, `llama_model.*`), EXL3 loaders and kernels (`*_exl3.hpp`, `exl3_dense_prefill*.hpp`), HTTP protocols (`http_server.*`, `anthropic_api.hpp`, `responses_api.hpp`, `proto_common.hpp`), prefix cache (`qwen4_prefix_cache.hpp`), loop adapter (`qwen4_loop_adapter.hpp`), harness launcher (`agent_launcher.hpp`).
- `kernels/` — OpenCL C sources + AOT packs (`*_bmg_g21.bin`, `*_bmg_g31.bin`, `*.spv`) built via `kernels/build_all.sh`.
- `tools/` — `xe_release_bench.py` (cross-release real-sampling before/after benchmark & Markdown comparison report), `xe_census.py` (unified safetensors/GGUF effective-bpw census & fit table), `convert_ngram_lm4.py`, `quantize_gemma4_12b_xebit4.py` (dense `gemma-4-12B-it` BF16 -> `XeBit4` with `--gptq`).
- `docs/` — `AGENT-UPGRADE-v0.5.0.md` to `AGENT-UPGRADE-v0.15.0.md` (per-version upgrade guides & checklists), `EXL3-CONVERSION-GUIDE.md`, `HARDWARE-SETUP-GUIDE.md`, `QUANTIZATION-TIERS.md` (EXL3 + XeBit ladders & GPU picker), `BENCHMARKS.md`, `DRAFTING-ARCHITECTURE.md`, `CASCADIA.md` (go-to distributed multi-PC, Windows & AI PC stack, Panther Lake 64 GB metrics, Cascadia OSS & Enterprise, shared vs separate files, planned Cascadia-side adapter).
- `tests/` — `audit_static.py` (12 static gates), `cpu_suites.py` (the GPU-free suite list CI runs; add every new `test_*.cpp` / `test_*.py` there, CI-wiring gate fails otherwise), `release_smoke_matrix.py`, unit tests (`test_*.cpp`), `test_tool_calling.py`.
- `CHANGELOG.md` — Keep-a-Changelog release history. Update on every user-visible change.

## Setup & build (Linux native)

Requires `intel-level-zero-gpu`, `libze1`, `libze-dev`, `cmake`, `g++` (C++20).

```bash
./install.sh --install-bin          # verify SHA-256 kernel pack, build & install ~/.local/bin/xe-serve
cmake --build build -j              # incremental C++ rebuild
./kernels/build_all.sh              # rebuild all AOT kernel packs + enforce 0-spill gate (needs ocloc)
```

## Quick Card Picker (Out-of-the-Box Recommendations — `v0.15.0`)

Use this table whenever recommending a model, context length, or launch command for an Intel Arc Battlemage rig (peak GDDR6 bandwidths: **B70/B65 `608 GB/s` · B60 & B580 `456 GB/s` · B570 `380 GB/s` · Pro B50 `224 GB/s`**; full measurement shapes, caveats, and receipts in [`docs/HARDWARE-SETUP-GUIDE.md`](docs/HARDWARE-SETUP-GUIDE.md) and [`docs/QUANTIZATION-TIERS.md`](docs/QUANTIZATION-TIERS.md)):

| If You Own... | Best Default Model | Context Window | Observed / Expected Speed *(Measured On)* | Ready-to-Run Flags (`xe-serve serve ...`) |
|---|---|---|---|---|
| **1× Arc B570** (`10 GB`, `380 GB/s`) | `Gemma-4 12B` EXL3 (`6.95 GiB`) / XeBit4 or **`Qwen4-35B-A3B` EXL3 `3.65`/`3.17`** / `XeBit4.3` | `32K` (`VRAM-cap sim on B70`, `9.2 GiB`) | **`VRAM-cap sim on B70` (`v0.15.0`, `9.2 GiB`, `--moe-host-gb 14`):** `EXL3 3.17` **`94.18`** / **`123.66`** MTP-K2 · `EXL3 3.65` **`88.12`** / **`101.89`** MTP-K2 (`4,179` slots, `-40%` coding KL vs XeBit4.3); native B570 untested | `--moe-cache-slots auto --moe-host-gb 14 --kv-quant int8 --max-seq 32768 --no-vision --mtp-weights .../qwen4_mtp_1207_xebit4.safetensors --mtp-k 2` |
| **1× Arc B580** (`12 GB`, `456 GB/s`) | **`Qwen4-35B-A3B` EXL3 `3.65`** (quality), **`EXL3 3.17`** (smallest), or `XeBit4.3` *(w/ `1207` MTP; fastest MTP-K2 on a native B580, `#148`)* | **`32K`** BF16 KV · **`128K–192K`** w/ `--kv-quant int8\|int4` | **Native (`v0.15.0-rc.2`, `#151`, `@Pipshag`, display attached):** **`EXL3 3.65`** **`83.0`** serial (`2,199` 9.5K prefill) · **`108–120`** MTP-K2/K3 + Vision (`192K` INT4 KV) · **`94–114` @ `66K`** · **Native (`v0.15.0-rc.1/rc.2`, `#148`, `@vogeligor-oss`):** XeBit4.3 **`85.2`** / **`114.2`** MTP-K2 (`119.2` with `XE_HC_G32=0`) · EXL3 `3.17` `85.7` / `107.1` (`114.8` with `XE_HC_G32=0`, `-22%` 9.5K prefill) · **Native (`v0.8.0/v0.8.1`, `#43`/`#49`, `@vogeligor-oss`):** XeBit4.3 MTP **`98–123`**; Gemma-4 12B **`40.8 -> 73.2`** DFlash `K=4` · **`VRAM-cap sim on B70` (`v0.15.0`, `11.2 GiB`):** **`EXL3 3.17`** **`94.32`** / **`122.13`** MTP-K2 (beats XeBit4.3 `91.92` / `119.66` in the sim only) · **`EXL3 3.65`** **`89.51`** / **`110.57`** (`4,861` slots, `-40%` coding KL) · `EXL3 4.17` `80.50` / `95.94` | `--moe-cache-slots auto --moe-host-gb 14 --mtp-weights .../qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision` *(32 GB RAM + `LM4` table: `~23 GiB` RAM, zero NVMe expert reads)* |
| **1× Arc Pro B50** (`16 GB`, `224 GB/s`, 70W LP) | **`EXL3 4.17`** (`--moe-host-gb 16`), **`EXL3 3.65`/`3.17`** (`--moe-host-gb 14`), or `XeBit4.3` (`14`) | **`512K`** live INT8 (`#74`); `64K` BF16 (`#40`) | **Native (`v0.14.0`, `#74`, `@VisorDTE`):** `XeBit3` + DFlash-2 + `slice=2` **`103.7 tok/s`** (`95.5%` cache hit) · **Native PR (`PR #58`, `@arryndoestech`):** **`77.9 tok/s`** MTP `K=2` + Vision · **`VRAM-cap sim on B70` (`v0.15.0`, `15.0 GiB`):** `EXL3 4.17` (`host 16`) **`92.97`** / **`123.49`** MTP-K2 · `EXL3 3.17` (`host 14`) **`95.03`** / **`125.24`** · `EXL3 3.65` (`host 14`) **`89.63`** / **`115.65`** · `XeBit4.3` `98.34` / `143.68` | `--moe-cache-slots auto --moe-host-gb 14 --mtp-weights .../qwen4_mtp_1207_xebit4.safetensors --mtp-k 2 --kv-quant int8 --max-seq 131072` *(EXL3 `4.17`: use `--moe-host-gb 16`)* |
| **1× Arc Pro B60** (`24 GB`, `456 GB/s`) | **`Qwen4-35B-A3B` EXL3 4.17** or `XeBit4.9` *(100% resident; `XeBit6.1` does not fit `1× B60`)* | **`112K–128K`** live INT8 (`#133`) | **Native (`v0.15.0-rc.3`, `#157`, EXL3 `3.65`, 100% resident):** **`92.6`** serial · **`126.4`** MTP-K2 · `6,495` 9.5K prefill · **Native (`v0.14.1`, `#133`, `@maxious`, `XeBit4.9`):** **`105.1`** serial · **`141.5`** MTP-K2 · **`144.2`** DFlash-7 · **`312.9–348.3`** `C=8` · `slice=2` `p99 TBT` `130.9->15.9 ms` · **`VRAM-cap sim on B70` (`v0.15.0`, `22.8 GiB`):** EXL3 **`124.53`** serial / `175.21` MTP-K2 in `18.32 GiB` (`-0.51 GiB` VRAM, `+0.51 GiB` KV vs XeBit4.9) | `--max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072` *(or `--dflash --dflash-k 7 --max-concurrent 2`)* |
| **1× Arc Pro B65 / B65 Super / B70** (`32 GB`, `608 GB/s`) | **`Qwen4-35B-A3B` EXL3 4.17** *(default, `17.19 GiB`)*, `XeBit4.9`, `XeBit6.1` Ultra, or `Qwen3.8-Flash-Next 180B` (`256K`, `64 GB RAM`) | **`1,048,320` (`1M`)** LIVE on `1× B65` (`#106`) & `1× B70` (`--kv-quant k8v4`); `512K` INT8 (`#93`) | **Native B70 (`v0.15.0`, real sampling `T=1.0, P=0.95, K=20`):** EXL3 **`11,570 -> 8,873`** prefill (`4K -> 256K`) · **`120.2 -> 115.5`** decode · **`125.1`** serial · **`219.4`** MTP-K2 · **`298.2`** DFlash-7 · **`562.9 / 582.5`** `C=16 / 32`; XeBit4.9 (zero regression) **`12,101 -> 9,017`** prefill · **`568.2 / 604.3`** `C=16 / 32` · **Native B65 (`v0.14.0`, `#106`, `@timnevits`):** **`1,048,320` `k8v4`** (`78.2 tok/s`, `27.70 GiB`, `4/4` exact) · **Community B70 (`v0.14.1`, `#143`, `@dtarkent2-sys` / `#147`):** `131.8` / `135.2` serial · `179.4` / `188.9` MTP-K2 *(native B65 Super untested)* | **Latency (`C=1..4`):** `--dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2` · **Throughput (`C=16..32`):** `XE_GDN_SSTATE=bf16` plain `--max-concurrent 16` · **1M fit:** `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1` |
| **2× Arc Pro B50 / B60 / B70** (`--tp 2`) | EXL3 4.17 (`8.89 GiB`/GPU) or `XeBit4.9` (`2× B50`) · `XeBit6.1` Ultra (`2× B60/B70`) · `XeBit8.6` Max | **`256K` LIVE** `2× B60` Ultra (`#132`); `1M+Vis` (`2× B70`) is a `v0.5.0` fit | **Native `2× B70` (`v0.15.0`, EXL3):** **`13,909 / 15,410 / 15,502`** P2P prefill (`4K / 16K / 32K`) · **`148.97`** decode · **`241.31`** MTP-K2 · **`374.9`** Glimpse v1 · **`#155` (`@sneakyjoe-agent`, `v0.15.0-rc.3`, EXL3 `5.13`):** **`159.28`** `--tp 2` serial (`16,648` 4K prefill), `305.6–327.8` dual-card serve (`356K` live) · **`#77` (`@jds1-ai`):** **`275.7`** DFlash-7 · **Native `2× B60` (`v0.14.1`, `#132`, `@maxious`, `XeBit6.1`):** **`137.3`** serial · **`217.0 tok/s` @ `256K`** DFlash-7 | `--tp 2 --tp-collective-dtype int8 --max-concurrent 4 --mtp-k 3 --max-seq 1048576` *(or `--tp 2 --tp-collective-dtype int8 --dflash --dflash-k 7`)* |
| **16 GB Host RAM PC** (any 10–16 GB Arc) | `Qwen4-35B-A3B-XeBit4.3` + `LM4` (`9.54 GiB`) NVMe PLE | `32K` measured in the capped-B70 fit (`64K–128K` is fit-derived) | Zero-bounce 3-tier `VRAM -> RAM -> O_DIRECT NVMe` (`ndiff = 0`): **`VRAM-cap sim on B70` (`v0.15.0`, `15.0 GiB`, `32K`):** XeBit4.3 **`46.51`**, EXL3 4.17 `44.13 tok/s`; `66.6–93.1 tok/s` at `9.2 GiB` (`v0.6.0`); Tier-3 NVMe prefix spillover `3.11×` `61K` return at `0` extra RAM (`v0.14.0`) | Add `--moe-host-gb 4 --ngram-table .../ngram_lm4_row128.bin --prefix-cache-mb 1024 --prefix-cache-nvme-dir <nvme_dir>` |

> **`v0.15.0` re-measured the `1× B70`, `2× B70` and capped-B70 figures above** on the final `a37d565` build (`n=3` median, real sampling). Every other card figure keeps the version and receipt it was measured on. All `Pro B50`, `16 GB RAM PC` and `Pro B60` EXL3 rows (plus B580 `3.17`/`4.17` caps) are `VRAM-cap sim on B70`, never native receipts; native B580 EXL3 `3.65` / `3.17` is verified in `#151` (`@Pipshag`) / `#148` (`@vogeligor-oss`) and native B60 EXL3 `3.65` in `#157` (`~26%` below the B60 sim, as `456` vs `608 GB/s` predicts), while native B570/B50 EXL3 runs remain untested.
> **B580 MTP tip (`#148`, `#151`):** the default INT8 group-32 HC weights (`XE_HC_G32`) cost `~5%` MTP-K2 decode on a native B580; `XE_HC_G32=0` restores `v0.14.1` speed. MTP vs serial stays `ndiff = 0` either way. Measure your own delta with `python3 tools/xe_release_bench.py`.
> **PLE ladder (`0` extra VRAM):** `ngram_lm4_row128.bin` `9.54 GiB` (16–32 GB RAM) · `ngram_int8_row128.bin` `19.37 GiB` (32–48 GB RAM) · `ngram_bf16.bin` `38.15 GiB` lossless (`python3 tools/export_qwen4_ngrams.py --formats bf16`; 64+ GB RAM or `--ngram-residency nvme`).
> **Other EXL3 families (`1× B70`, `v0.15.0`, real sampling):** Gemma-4 12B `2,423` prefill / `56.82` decode at `4K` (`6.95 GiB`) · Qwen3.8-27B `2,561` / `28.99` with INT8 L2-Strip · NemotronH 30B-A3B `7,972` / `119.83` (CLI) · Llama-3.1 8B `4,734` / `94.66` with INT8 L2-Strip · Inkling-2 verified on a synthetic checkpoint. Conversion and recipes: [`docs/EXL3-CONVERSION-GUIDE.md`](docs/EXL3-CONVERSION-GUIDE.md).
> **NemotronH Lightning 30B-A3B (`xebit4_mixed`, `v0.13.1+`, `1x B70` only):** one GPU, one sequence (`serve` serializes requests; no prefix cache, no tools, no batching). `117.0 tok/s` model-card sampling (`T=1.0, P=0.95`), CLI `--dflash --dflash-k 7` (`21.7 GiB` peak VRAM): `183.0 tok/s` chat sampled (`54.9%` acceptance; use only above `~25%` acceptance). No B50/B60/B580 run yet.
> **Display tip (Issue #29):** Keep desktop monitors on the iGPU when possible — running a desktop compositor on the inference Arc card can cut decode throughput nearly in half.
> **`1207` MTP on 12–16 GB Arc cards (`v0.8.1`):** Uses only `11` MoE cache slots (`~0.5 GiB`, zero extra drafter repo) vs `24` slots (`~1.2 GiB`) for DFlash-2; in a `VRAM-cap sim on B70 (11.2 GiB)` (`B580` capacity), `1207` MTP `K=2/3` beats both plain and DFlash-2 on code and prose (`ndiff = 0`). Existing XeBit downloads can add `--mtp-weights .../qwen4_mtp_1207_xebit4.safetensors`.
> **Dual 124K+ chats (`v0.8.1` / `v0.14.0`):** Prefer `--kv-quant int8` (fits both `124K` chats in the default `4096 MiB` cache: `4/4` follow-up hits in `5.1 s`, `23.7 GiB` VRAM). On tight host RAM, add `--prefix-cache-nvme-dir <dir>` to spill cold snapshots to `O_DIRECT` NVMe (`3.11×` faster `61K` return at zero extra RAM).
> **Gemma-4 12B Dense (`v0.8.0` / `v0.14.0`):** `7.96 + 0.86 = 8.82 GiB` VRAM @ `32K` (`--kv-dtype bf16-shared`), `53.9 → 77.3 tok/s` on `1× B70` (`ndiff = 0` including `> 2048` wrap); standalone serving without a drafter now enables Tier-2 COW prefix cache by default (`4.96×` faster `4.8K` restore, `exact = True`). Native B580 receipt exists in Issue `#49`, while native B570/B50 speeds are not yet measured.

## Quantization tiers & context defaults

One unified metric computed by `python3 tools/xe_census.py <dir|gguf> --int8-runtime-head`:
`effective_bpw = 8 * decoder_weight_bytes / decoder_params` (host/NVMe PLE engram and MTP/shadow heads reported separately).

**From `v0.15.0` the default Qwen4-35B-A3B format across Intel Arc cards is EXL3 (`mul1`, no conversion; `docs/EXL3-CONVERSION-GUIDE.md`): `4.17` (`17.19 GiB`) on 24–32 GB / `2×` GPUs, `3.65` (`15.33 GiB`, `-40%` coding KL vs XeBit4.3) or `3.17` (`13.40 GiB`, smallest; ties XeBit4.3 serial on a native B580, `#148`) on 10–16 GB cards.** All 4 shipped `Qwen4-35B-A3B` XeBit tiers (`docs/QUANTIZATION-TIERS.md`) stay supported with zero regressions:
- **Compact (`XeBit4.3`, `4.29 bpw`, `16.24 GiB` VRAM)** — `1× B570/B580/B50` (`--moe-cache-slots auto`) or `1× B60` (`224K` resident).
- **Standard (`XeBit4.9`, `4.91 bpw`, `18.74 GiB` VRAM)** — daily driver for `1× B65/B70` (`384K`) / `1× B60` (`112–128K`) / `2× B50` (`256K`).
- **Ultra (`XeBit6.1`, `6.11 bpw`, `23.66 GiB` VRAM)** — max `1× B70` quality (`192–224K`) / `2× B60` (`768K`) / `2× B70` (`1M + Vision`).
- **Max (`XeBit8.6`, `8.56 bpw`, `32.22 GiB` VRAM)** — all-W8A16 INT8 near-lossless (`2× B60` `256K`, `2× B70` `896K`).

**Context rule:** Never default recipes or auto-sizers to `128K` or low contexts when GPU VRAM fits more. Default to the largest practical context window up to `max_position_embeddings` (`1,048,576` on Qwen4).

## Release Channels & Pre-Release Policy

- **Stable milestone:** `v0.X.0` (new platform capability or format; ships a new kernel pack). **Patch train:** `v0.X.1..N` (models, drafters, speed, bug fixes; reuses the same pack when no `.cl` file changed).
- **Pre-releases:** `v0.X.0-rc.N` / `-alpha.N` publish only the `:v0.X.Y-<pre>` Docker tag and never move `:latest` or `:0.X`. Full rules and the qualification protocol (DEC-063): `skills/xe-serve-contracts/SKILL.md` §6.

## Invariants & verification

- **0-spill kernel gate:** Every dispatched OpenCL kernel must compile with 0 spills on both `bmg_g21` and `bmg_g31`.
- **Fail closed:** Never infer tensor quant format from filenames or shapes; reject unknown formats, mismatched loop depths, or unsupported penalties cleanly.
- **DMA safety:** Never return or free a host vector before `l0_.sync()` after `l0_.h2d()`.
- **Public hygiene:** No private host paths, LAN IPs, credentials, or tool/agent attribution in commits, code, or docs.
- **EXL3 fail-closed:** `mul1` codebook only; expert bitrate in `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0`; load-time `spillMemSize == 0` gate. `--tp 2` with the default INT8 spine is not token-identical to 1 GPU on long generations; `XE_EXL3_DENSE_I8=0` is.
- **Native tool calling ships whole:** every model family whose official `chat_template.jinja` defines a tool-calling format must render it (tools, assistant calls, tool results, tool-choice prefill) and parse the model's calls, streaming and non-streaming, on OpenAI Chat, Anthropic Messages and OpenAI Responses before `Tokenizer::supports_tool_calling()` returns `true`; the render is verified token-for-token against that `chat_template.jinja` (model: `tests/test_dsv41_tokenizer.py`).
- **Bit-exact speculative parity:** Greedy `--mtp-k > 0` and `--dflash` must match serial greedy (`ndiff = 0`). Opt-in `XE_G4DF_BATCH_VERIFY=1` (Gemma-4 dense) and `XE_MOE_CPU_COLD=1|fast` (hybrid CPU+GPU cold MoE) are outside this guarantee.
- **Benchmark & claim hygiene (ZERO greedy speed inflation):**
  - **NEVER** publish `--greedy` (`temp=0`) `tok/s` as a headline speed figure in `README.md`, release notes, charts, social cards, or posts. Use `--greedy` **strictly** for `ndiff = 0` bit-exactness verification. Every published decode, speculative, or concurrent `tok/s` claim MUST use **real model-card sampling** (e.g. `T=1.0, P=0.95, K=20` on Qwen4) via `tools/xe_release_bench.py`.
  - **Full-context scaling curves required:** Prefill and decode benchmarks MUST be measured and plotted **across the whole context window** (e.g. `4K → 16K → 32K → 64K → 128K → 256K / 512K+`) so real context-depth falloff is always visible — NEVER cherry-pick a single `0K` or `8K` point.
  - **Honest hardware provenance:** NEVER present `--vram-cap` simulations on B70 as native B570/B580/B50/B60 receipts; always label them explicitly `VRAM-cap sim on B70`.
  - **Visual asset gate:** Follow `skills/xe-serve-release-visuals/SKILL.md` (Swiss-editorial HTML/CSS + SVG at 2× DPI + `ffmpeg` animated explainers) and visually inspect every generated `.png`/video frame before committing or posting to confirm zero overlap, zero clipping, zero greedy speed numbers, and accurate labels.
- **README, Docs & Release Onboarding Structure Gate (permanent):**
  - Keep `README.md` concise (`<= 200` lines), evergreen, and agent-scannable in this exact order: **(1)** short plain-English pitch + top-of-page Cascadia signpost (`docs/CASCADIA.md`, within line `<= 35`), **(2)** `## Quick Start` (within line `<= 50`) with OS prereqs, `./install.sh --install-bin`, `xe-serve quickstart`, exact card×RAM copy-paste recipes, and `xe-serve agent ...`, **(3)** concise plain-English `Why xe-serve?`, **(4)** `Community Verified Receipts` table + real-sampling scaling curve, **(5)** `Supported Models` + `model-request.yml` ("Don't see the model you want?"), and **(6)** optional solo-dev `tools/xe_release_bench.py report` + `native-hardware-benchmark.yml` (with explicit agent opt-in rule: never auto-upload, ask user first).
  - **NEVER** add `## What's New`, release-delta walls, or per-version before/after sections to `README.md` — all release deltas belong in `CHANGELOG.md` and `docs/AGENT-UPGRADE-v*.md`, full benchmark tables in `docs/BENCHMARKS.md`, and full CLI flag docs in `docs/CLI-REFERENCE.md`.
  - Keep `docs/CASCADIA.md` simple and direct (`<= 90` lines, zero AI slop/academic bloat): what Cascadia OSS & Enterprise are, when to use them, basic verified metrics, and quick 2-PC setup.
  - Keep `.github/ISSUE_TEMPLATE/native-hardware-benchmark.yml` version-agnostic (no hardcoded release tags) and include the optional `tools/xe_release_bench.py report` + `model-request.yml` callout in every `docs/AGENT-UPGRADE-v*.md` and GitHub Release note.
  - Enforced permanently by `check_readme_hygiene()` in `tests/audit_static.py`.

Run before every commit or release:

```bash
python3 tests/audit_static.py       # static, ABI, warning, DMA, Docker parity & hygiene gates
python3 tests/release_smoke_matrix.py --model <dir> [--dflash <dir>] [--tp2]
```

## Contributor Skills Pack

Repository-local contributor skills live under `skills/` and install with the repository (or through the public skills installer). Load the narrowest skill for the PR, then add `xe-serve-contracts` whenever correctness, privacy, ABI, or release evidence is in scope:

| PR / question type | Skill to load |
|---|---|
| Engineering rules, fail-closed behavior, kernel ABI, DMA lifetime, privacy, release evidence | `skills/xe-serve-contracts/SKILL.md` |
| Whole-repository orientation, engine map, architectural invariants, measured dead ends | `skills/xe-serve-architecture/SKILL.md` |
| OpenCL/XMX kernel optimization, 0-spill proof, measured kernel PR | `skills/xe-serve-kernel-pr/SKILL.md` |
| DFlash-2, `1207` MTP, DSpark, suffix drafting, adaptive K, speculative verify parity | `skills/xe-serve-speculative-decoding/SKILL.md` |
| Unified paged KV, VRAM reserve, Tier-1/Tier-2 prefix cache, snapshots, QSA depth boundaries, `--kv-quant` | `skills/xe-serve-kv-and-prefix-cache/SKILL.md` |
| XeBit/INT8 and EXL3 formats, Hadamard rotation, census accounting, MoE VRAM/RAM/NVMe residency, LM4 PLE | `skills/xe-serve-quantization-and-moe-offload/SKILL.md` |
| OpenAI/Anthropic/Responses APIs, SSE, reasoning splitters, tools, structured outputs, metrics | `skills/xe-serve-serving-and-protocols/SKILL.md` |
| `--tp`, `--pp`, P2P/host relay, command-list graphs, graph keys/invalidation, multi-slot batching | `skills/xe-serve-multi-gpu-and-graphs/SKILL.md` |
| Adding a model architecture, checkpoint variant, tokenizer family, or conversion path | `skills/xe-serve-adding-a-model/SKILL.md` |
| Release charts, social cards, animated explainers, consumer-first release copy, visual truth gates | `skills/xe-serve-release-visuals/SKILL.md` |
| Upstream Intel XPU/Xe2 optimization and kernel-doctor reference material | `skills/intel-xpu-inference-optimisation/SKILL.md` |

The vendored upstream skill is hash-locked by `skills/intel-xpu-inference-optimisation/.upstream-sync.json`. Before release, verify the payload and public-hygiene scan with:

```bash
./tools/sync_xpu_skill.sh --check
```

Use `./tools/sync_xpu_skill.sh --from <local_checkout>` or `./tools/sync_xpu_skill.sh --ref <branch_or_tag>` to refresh it from upstream.

## Community

- **Discord:** https://discord.gg/VvJ5urCfva (discussion, support, native B570/B580/B50/B60/B65 benchmarks, and contributor coordination for `xe-serve`).
