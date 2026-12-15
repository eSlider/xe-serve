# xe-serve Benchmarks

Native Level-Zero C++20 engine for Intel Arc Xe2. Every `tok/s` here uses **real model-card sampling**; `--greedy` is used only for `ndiff = 0` parity. Each row names its hardware, build and sample count. Measure your own before/after with `python3 tools/xe_release_bench.py`.

<p align="center">
  <img src="assets/v015-release-overview.png" alt="xe-serve v0.15.0 release overview: 4K to 256K real-sampling EXL3 scaling on 1x and 2x Arc Pro B70 and all 6 model families" width="100%">
</p>
<p align="center">
  <img src="assets/v015-pareto-and-cards.png" alt="xe-serve v0.15.0 quality vs VRAM comparison and Intel Arc card-tier performance matrix" width="100%">
</p>

## 1. `v0.15.0` method

- **Native B70:** `1×` / `2× Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable, `608 GB/s`), one GPU locked per run, `n=3` median over seeds `42, 43, 44` (`256K` and single-shot rows are `n=1`).
- **Sampling:** `T=1.0, P=0.95, K=20` (Qwen4, Gemma-4, Qwen3.8, Llama, Inkling-2); `K=0` on NemotronH.
- **`VRAM-cap sim on B70`:** `--vram-cap` simulations, never native B580 / B50 / B60 receipts.
- **Qwen4 EXL3** = `turboderp/Qwen4-35B-A3B-exl3` rev `4.17bpw_h5_ng8`. Kernel pack SHA-256 `3a5bae0fa52f925b40afb34d8e6af26b38f257ddabcde42064ac0357b42819ee` (`93` required files).

## 2. `1× B70`, Qwen4-35B-A3B, `--kv-quant int8`, prefill / decode `tok/s`

| Depth | EXL3 4.17 prefill | EXL3 decode | XeBit4.9 prefill | XeBit4.9 decode | `v0.14.0` XeBit4.9 prefill (cross-build) |
|---:|---:|---:|---:|---:|---:|
| 128 | `2,445.7` | `125.29` | n/a | n/a | n/a |
| 4K | **`11,570.3`** (`354.0 ms`) | `120.22` | **`12,101.2`** | `120.49` | `11,665` |
| 32K | **`10,879.2`** (`3,012.0 ms`) | `120.07` | **`11,088.0`** | `120.87` | n/a |
| 128K | **`9,919.6`** (`13,187.6 ms`) | `118.41` | not run | not run | n/a |
| 256K (`n=1`) | **`8,872.5`** (`29,516.9 ms`) | `115.50` | **`9,017.3`** | `117.18` | `7,353` |

XeBit4.9 has **zero regression** against `v0.14.0`: `4K` `+3.7%`, `256K` `+22.6%` (cross-build comparison). EXL3 and XeBit4.9 come from the same `a37d565` build.

| Mode, `1× B70` (short code prompt) | EXL3 4.17 | XeBit4.9 |
|---|---:|---:|
| Serial | `125.14` | `125.41` |
| `1207` MTP `K=2` | `219.39` | `233.17` |
| DFlash-2 `K=7` | `298.19` | `272.69` (peak `299.30`) |
| HTTP `C=16` plain, `XE_GDN_SSTATE=bf16` | `562.87` (`35.18`/slot) | `568.21` (`35.51`/slot) |
| HTTP `C=32` plain, `XE_GDN_SSTATE=bf16` | `582.53` (`18.20`/slot) | **`604.34`** (`18.89`/slot) |

`v0.14.0` XeBit4.9 `C=16` / `C=32`: `515.2` / `536.1` (`+10.3%` / `+12.7%` now). `1M` single-card fit (`--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1`): EXL3 `18.32 GiB` + `10.97 GiB` KV pool, `4K` prefill `11,214.3`, decode `116.36`.

**Quality (EXL3 4.17 vs BF16 logits).** Prefill: WikiText-2 KL `0.059919` (limit `0.0652`), Code KL `0.112708` (limit `0.1156`), top-1 `90.53%` / `92.53%`. Sequential: `0.058441` / `0.095273`.

**Parity (`ndiff = 0`):** MTP and DFlash `96/96` on both formats; `tests/release_smoke_matrix.py` `14/14` on EXL3 4.17.

## 3. `2× B70` (`--tp 2 --tp-collective-dtype int8`), Qwen4 EXL3 4.17

| Depth / mode | Prefill `tok/s` | Decode `tok/s` | Build |
|---|---:|---:|---|
| P2P `4K` | `13,908.7` (peak `14,582.9`) | `147.22` | `a37d565`, `n=3` |
| P2P `16K` | `15,410.0` (peak `15,934.5`) | n/a | `a37d565` |
| P2P `32K` | `15,502.4` (peak `15,653.2`) | `148.11` | `a37d565` |
| Host-USM (`XE_TP_NO_P2P=1`) `32K` | `14,926.4` | `151.12` | `a37d565` |
| P2P `128K` / `256K` | `14,223` / `12,219` | `142.5` / `136.0` | `1f3d32b` |

Serial `148.97` (peak `155.46`); `1207` MTP `K=2` `241.31` (peak `268.29`, `1.62×`); `ndiff = 0` on MTP (`96/96`) and P2P vs Host-USM (`64/64`). XeBit4.9 on `2× B70` (`v0.14.0`): P2P `13,145–13,899` prefill, Host-USM `13,066`.

## 4. All six model families on EXL3 (`1× B70`, `a37d565`)

| Family (checkpoint) | Prefill / decode `tok/s` | VRAM | Speculation, concurrency | Parity |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (`4.17bpw_h5_ng8`) | `4K` `11,570` / `120.2`; `256K` `8,873` / `115.5` | `18.32` (`1M`) / `19.34 GiB` | see section 2 | MTP and DFlash `ndiff = 0` |
| **Gemma-4 12B** (`4.00 bpw`, `T=1.0 P=0.95 K=20`) | `4K` `2,422.7` / `56.82`; `32K` `1,984.4` / `47.43` (XeBit4 `4K`, `n=1`: `1,720.3` / `50.76`) | `6.95 GiB` (`M=512`) / `7.78` (`M=2048`) at `32K` vs XeBit4 `8.21` | DFlash `K=4` `88.53` (peak `101.68`) on code, `60.32` plain | DFlash `ndiff = 0` (`128/128`); Tier-2 prefix cache `5.39×`, `exact = True` |
| **Qwen3.8-27B** hybrid | `4K` `2,560.9` / `28.99`; `32K` `1,846.1` / `23.73`; `128K` (`n=1`) `889.3` / `17.79`; `256K` (`n=1`) `532.5` / `12.64` | `15.93` (`4K`) → `23.56 GiB` (`256K`) | Single stream | INT8 L2-Strip vs FP16 `ndiff = 0` (`96/96`); live prefix cache `8.06×` |
| **NemotronH 30B-A3B** (`K=0`) | `4K` `7,972.4` / `119.83` (XeBit4 `n=1`: `7,567.2` / `113.55`); `32K` `6,434.9` / `90.68` | `17.55` (`8K`) / `17.71 GiB` (`32K`) vs XeBit4 `18.46` | Chat `131.41` → DFlash-7 `160.77` | DFlash-7 `ndiff = 0` (`256/256`); `657/657` GPU verify checks |
| **Llama-3.1 8B** (`4.00 bpw mul1 hb6`, INT8 KV) | `4K` `4,734.0` / `94.66`; `16K` `2,040.8` / `67.67`; `32K` `1,141.3` / `50.08` | `5.64` (`4K`) → `9.51 GiB` (`C=16`) | Engine `C=16`: `791.19` (ctx `128`), `381.81` (ctx `4096`) | `ndiff = 0` (`128/128`); `C=16` vs `C=1` `ndiff = 0` |
| **Inkling-2** (synthetic `24L/128E` checkpoint) | CLI `4K` `302.2` / `60.80` | `11.71 GiB` weights | Engine `C=4` `166.57`, `C=8` `211.85` | CPU FP32 oracle: `5/5` top-1, `cos >= 0.999785`. Engine speed on that shape, not a trained model |

HTTP `serve` with `--max-concurrent > 1` is Qwen4-only by design; Gemma-4, Qwen3.8 and NemotronH serve one request at a time. NemotronH EXL3 ran from the CLI only. The NemotronH 5-prompt logit gate has a ±`0.03` FP32 summation-order sensitivity in `add_rmsnorm_bf16` that is identical on EXL3 and XeBit4.

**L2-Strip dense prefill** (dequant once into L2, one XMX GEMM; `bmg_g31` silicon only):

| Model | `4K` before → after | Other depths | Quality |
|---|---|---|---|
| Qwen3.8-27B (INT8) | `1,281.0 → 2,525.0` (`1.97×`) | `32K` `1,065.5 → 1,827.6`; `256K` `355 → 410.7` | KL `8.8e-4` / `1.3e-3` (limit `2.0e-3`) |
| Llama-3.1 8B (INT8 `auto`) | `3,196.0 → 4,576.0` (`1.43×`) | `16K` `1,707 → 1,994`; `32K` `1,035 → 1,133` | KL `1.06e-3` / `1.41e-3`; `ndiff = 0` |
| Gemma-4 12B (exact FP16 `auto`) | `2,037.7 → 2,327.4` (`+14.2%`) | `32K` `1,708.6 → 1,977.2` (`+15.7%`) | `3.7×` closer to `M=1` decode; opt-in INT8 `3,187.9` at `M=1024` |

Gemma-4 stays on exact FP16 because its 48 layers with BF16 residual and logit softcap amplify INT8 prefill noise past the KL gate.

## 5. Card caps, Qwen4 (`VRAM-cap sim on B70`, `n=3`, `--kv-quant int8`)

| Cap (card) | Format | VRAM alloc | Serial | `4K` prefill | MTP `K=2` | `ndiff` |
|---|---|---:|---:|---:|---:|---|
| `9.2 GiB` (B570), `--moe-host-gb 14` | EXL3 `3.65` / `3.17` | `7.48` / `7.48 GiB` | `88.12` / **`94.18`** | n/a | `101.89` / **`123.66`** | `0` |
| `11.2 GiB` (B580), `--moe-host-gb 14` | EXL3 `4.17` / `3.65` / `3.17` / XeBit4.3 | `8.71 GiB` | `80.50` / `89.51` / **`94.32`** / `91.92` | `1,452` (`4.17`) / `2,950` (`XB`) | `95.94` / `110.57` / **`122.13`** / `119.66` | `0` |
| `15.0 GiB` (Pro B50), `--moe-host-gb 14` | EXL3 `4.17` (spills) / `3.65` / `3.17` | `12.51 GiB` | `43.40` / `89.63` / **`95.03`** | `598.5` (`4.17`) | `51.20` / `115.65` / **`125.24`** | `0` |
| `15.0 GiB` (Pro B50), `--moe-host-gb 16` | EXL3 `4.17` | `12.51 GiB` | **`92.97`** | n/a | **`123.49`** | `0` |
| `15.0 GiB` (Pro B50), `--moe-host-gb 14` | XeBit4.3 | `12.51 GiB` | `98.34` | `2,310.6` | `143.68` | `0` |
| `15.0 GiB`, 16 GB RAM PC, `--moe-host-gb 4` | EXL3 `4.17` / XeBit4.3 | `13.50 GiB` | `44.13` / `46.51` | n/a | n/a | `0` vs resident |
| `22.8 GiB` (Pro B60), 100% resident | EXL3 `4.17` / `3.65` / `3.17` | `18.32` / `15.33` / `13.40 GiB` (`3.48` / `5.35` / `7.29` KV) | `124.53` / `125.10` / **`125.31`** | `11,543.1` (`4.17`) | `175.21` / `181.47` / **`196.51`** | `0` |
| `22.8 GiB` (Pro B60), 100% resident | XeBit4.9 | `18.83 GiB` (`2.97` KV) | `125.66` | `11,409.2` | `198.66` | `0` |

EXL3 `4.17` routed experts are `15.15 GiB` (needing `--moe-host-gb 16` on Pro B50 to avoid `XEPK v1` NVMe spillover), while **`EXL3 3.65`** (`13.27 GiB` experts, `-40%` net coding error vs XeBit4.3) and **`EXL3 3.17`** (`11.40 GiB` experts, beating XeBit4.3 on the capped B580 plain & MTP-K2; a native B580 ties serial and is `6.5%` slower MTP-K2, `#148`) fit inside `--moe-host-gb 14` with `4,861` / `5,714` global GPU cache slots at `11.2 GiB`. On the B60 cap `EXL3 4.17` saves `0.51 GiB` (`+17.2%` KV) and `EXL3 3.65` unlocks `5.35 GiB` KV (`+54%`). B60 prefill at `32K` / `128K`: EXL3 `4.17` `10,463.6` / `9,566.6`, XeBit4.9 `10,438.6` / `9,494.5`. `--prefill-layer-slice 2` `p99` TBT: EXL3 `81.35 → 14.12 ms` (`5.76×`), XeBit4.9 `77.11 → 14.32 ms` (`5.38×`).

## 6. Community native receipts

| Card | Issue, author, version | Result |
|---|---|---|
| **1× B70** | `#147`, `v0.14.1` | XeBit4.9: `135.16` serial · `188.93` MTP-K2 · `10,755.6` `9.5K` prefill (INT8 KV) · `10,161.1` (`k8v4`) |
| **1× B70** | `#143` `@dtarkent2-sys`, `v0.14.1` | XeBit4.9: `131.80` serial · `179.44` MTP-K2 · `9,574.6` `9.5K` prefill (INT8 KV) · `9,638.8` (`k8v4`) |
| **1× B70** | `#93` `@dtarkent2-sys`; `#77` `@jds1-ai`, `v0.14.0` | `502K` needles, ZFS `recordsize=4K` `165×` less PLE I/O; `1M` `k8v4` `3/3` needles |
| **2× B70** | `#155` `@sneakyjoe-agent`, `v0.15.0-rc.3` | EXL3 `5.13`: `1×` `124.37` / `123.91` (`11,283–11,353` 4K prefill) → `--tp 2` **`159.28`** (`+28%`), **`16,648`** 4K prefill (`+47%`); dual-card live `356K` serve (INT4 KV, Vision, DFlash-7): `327.8` cold / `305.6` warm (`165.4` warm single card) |
| **2× B70** | `#77` `@jds1-ai`, `v0.14.0` | DFlash-7 `275.7` median · `266.7` `C=4` |
| **2× B70** | `#153`, `v0.14.1`, third-party `xenithium-bench` quick suite, thinking off, **sampling not stated** | Cards on separate PCIe root complexes (host-staged `--tp 2`). XeBit4.9 `--max-concurrent 16`: `187` `C=1` · `448` `C=8` total. XeBit8.6 + DFlash-2 `K=7` (one slot): `369` `C=1`, `252` at `32K` depth. Field figures; not comparable with `xe_release_bench.py` rows |
| **1× B65** | `#106` `@timnevits`, `v0.14.0` | `1,048,320` live `k8v4`: `2,960` prefill, `78.2` decode, `27.70 GiB`; DFlash-7 `228.3` |
| **1× B60** | `#157`, `v0.15.0-rc.3` | **First native B60 EXL3** `3.65` (100% resident): `92.61` serial · `126.35` MTP-K2 · `6,494.8` `9.5K` prefill (INT8 KV) · `6,087.9` (`k8v4`) |
| **1× B60** | `#133` `@maxious`, `v0.14.1` | XeBit4.9: `105.1` serial · `141.5` MTP-K2 · `144.2` DFlash-7 · `348.3` `C=8`; `slice=2` `p99` TBT `130.9 → 15.9 ms` |
| **2× B60** | `#132` `@maxious`, `v0.14.1` | XeBit6.1: `137.3` serial · `209.1` MTP-K2 · `217.0` DFlash-7 at `256K` · `359.2` `C=8` |
| **1× Pro B50** | `#74` `@VisorDTE`, `v0.14.0`; `PR #58` | XeBit3 + DFlash-2 + `slice=2` `103.7` (`95.5%` cache hit); MTP-K2 + Vision `77.9` |
| **1× B580** | `#148` `@vogeligor-oss`, `v0.15.0-rc.1/rc.2` | XeBit4.3: `85.23` serial · `114.17` MTP-K2 · `3,509.2` `9.5K` prefill; EXL3 `3.17`: `85.72` · `107.08` · `2,714.3`. `XE_HC_G32=0` lifts MTP-K2 to `119.19` / `114.75` |
| **1× B580** | `#151` `@Pipshag`, `v0.15.0-rc.2` | **EXL3 `3.65`** (display attached, PCIe 4.0 x8): **`83.00`** serial (`79.4` @ `9.5K` INT8 KV, `2,198.5` prefill); daily serve (`--kv-quant int4 --max-seq 196608 --vision --vision-residency ram --moe-host-gb 14` + `1207` MTP `K=2/3`): **`108–120`** code/think · **`94–114`** at `66K` prompt (`~2,100` prefill) |
| **1× B580** | `#43`, `#49` `@vogeligor-oss` | XeBit4.3 MTP `98–123` (`v0.8.1`); Gemma-4 12B `73.2` DFlash `K=4` (`v0.8.0`) |

## 7. Reference: earlier releases (kept for provenance)

- **`v0.14.0`, `1× B70`, XeBit4.9, real sampling:** serial `132.1`, MTP-K2 `174.9`, DFlash-2 `183.5`; `C=16` / `C=32` `515.2` / `536.1`; DFlash-2 `C=16` swarm `329.7`; `1M` `k8v4` XMX prefill `10,261` (`8K`) / `9,917` (`32K`) / `9,366` (`64K`); `p99` TBT `118.5 → 12.8 ms` (`slice=2`).
- **`v0.5.0` quiet-host `n=3`** (`1×` / `2× B70`, `12K` alloc): serial / DFlash-K7 `0K` decode `tok/s` and parity `96/96`:

| Tier | Weight VRAM | `2K` prefill | Serial `0K` | DFlash-K7 `0K` |
|---|---:|---:|---:|---:|
| XeBit4.3 (`1×`) | `16.24 GiB` | `7,392.0` | `115.59` | `224.67` |
| XeBit4.9 (`1×`) | `18.74 GiB` | `7,728.6` | `116.93` | `199.23` |
| XeBit6.1 (`1×`) | `23.66 GiB` | `7,504.7` | `114.12` | `197.83` |
| XeBit4.9 (`2× TP=2`) | `10.44 GiB/GPU` | `8,642.6` | `140.64` | `221.87` |
| XeBit8.6 (`2× TP=2`) | `17.84 GiB/GPU` | `7,943.1` | `134.40` | `218.20` |

- **`v0.2.0`, `1× B70`:** Qwen3.8-27B `30.5–31.1` serial → `145–152` Code with DFlash-2; Gemma-4-26B-A4B `98.1` serial → `118.9` with Suffix-4; Inkling-2-Mini `52.2 → 68.5` with DSpark `K=5`.
- **`v0.4.2` prefix cache:** `32K` TTFT `5,685 → 41 ms` (`137×`), `1× B70` live and Tier-2, bit-exact.
- **Low-RAM hosts:** `--ngram-residency nvme` ran `4.15 GiB` peak RSS at `98.7%` of full-RAM speed (`171.9 tok/s`, `ndiff = 0`, `v0.3.0`).

## 8. What `xe-serve` runs

| Family (`model_type`) | Formats |
|---|---|
| Qwen4-35B-A3B (`qwen4_moe`) | EXL3 `mul1`, XeBit3 / 4.3 / 4.9 / 6.1 / 8.6, `--tp`, `--max-concurrent`, MoE cache |
| Qwen3.5 / 3.8 hybrid, Gemma-4 (12B, 26B-A4B), NemotronH, Llama / Qwen dense, Inkling-2 | EXL3 `mul1` and/or XeBit4 / native formats per family |

Not supported (fail closed): GGUF (use `llama.cpp`), FP8 / AWQ / EXL2 / GPTQ-G128 and non-`mul1` EXL3 (use `vLLM XPU`). Kernel binaries are distributed via GitHub Releases (`KERNEL_PACK_VERSION` and `KERNELS_SHA256` in `install.sh`) or built with `bash kernels/build_all.sh`.

Apache 2.0, see [LICENSE](../LICENSE).
