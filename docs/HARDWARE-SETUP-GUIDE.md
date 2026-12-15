# Hardware Setup Guide (`xe-serve v0.15.0`)

Pick your card and RAM, copy one recipe. Every number carries its provenance tag.

> **Provenance tags.** **Native B70**: `1×` / `2× Arc Pro B70` (`bmg_g31`, `30.30 GiB` usable, `608 GB/s`). **`VRAM-cap sim on B70`**: a B70 limited with `--vram-cap` (`15.0` / `11.2` / `9.2 GiB`). It checks VRAM residency, expert slots, hit rate, PCIe/NVMe cost and `ndiff = 0`, **not native card speed**. **Native community**: a real card, credited by issue. Real sampling (`T=1.0, P=0.95, K=20`) unless noted; `--greedy` is used only for `ndiff = 0` parity.

## 1. Prerequisites and upgrade

1. Linux `xe` DRM driver + Intel Level Zero runtime. Your user is in `render` and `video` (`/dev/dri/renderD128` readable).
2. **Kernel pack `v0.15.0`**: `93` required files (`31` modules x `bmg_g21`, `bmg_g31`, `.spv`, `96` total with optional `qwen3_verify_shared_kv`), SHA-256 `3a5bae0fa52f925b40afb34d8e6af26b38f257ddabcde42064ac0357b42819ee`. A `v0.14.x` pack or older fails closed. Refresh: `./install.sh --install-bin`, or build locally with `bash kernels/build_all.sh` (needs `intel-ocloc`). Steps: [`AGENT-UPGRADE-v0.15.0.md`](AGENT-UPGRADE-v0.15.0.md).
3. `xe-serve quickstart` detects your GPU and RAM and prints the exact download and launch commands.
4. **Docker:** `docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro ghcr.io/sergiiob/xe-serve:v0.15.0 serve --model /models/Qwen4-35B-A3B-exl3-4.17 --host 0.0.0.0 --port 8000`

## 2. Card x RAM picker (Qwen4-35B-A3B)

| Card | RAM | Model | PLE table | Key flags | Measured |
|---|---|---|---|---|---|
| **B570** (10 GB) | 16–32 GB | **EXL3 3.65** / **3.17** or XeBit4.3 | `LM4` / `INT8` | `--moe-cache-slots auto --moe-host-gb 4\|14 --no-vision` | `VRAM-cap sim on B70` (`9.2 GiB`, `host 14`): `EXL3 3.17` `94.18` / `123.66` MTP-K2; `EXL3 3.65` `88.12` / `101.89`; XeBit4.3 `66.6–101.4` (`v0.6.0`); native B570 untested |
| **B580** (12 GB) | 16 GB | **EXL3 3.65** / XeBit4.3 | `LM4` | `--moe-host-gb 4 --mtp-k 2` | Same flags as B570 16 GB; `VRAM-cap sim on B70` (16 GB RAM PC row below) |
| **B580** | 32 GB | **EXL3 3.65** (quality), **EXL3 3.17** (smallest), or XeBit4.3 (fastest native MTP) | `LM4` | `--moe-host-gb 14 --mtp-k 2` (`~23 GiB` RAM, `0` NVMe expert reads) | **Native `#151` (`@Pipshag`, display attached, EXL3 `3.65`):** `83.0` serial, **`108–120`** MTP-K2/K3 + Vision (`192K` INT4 KV), `94–114` @ `66K` · Native `#148` (`rc.1/rc.2`): XeBit4.3 `85.2` / `114.2` MTP-K2, EXL3 `3.17` `85.7` / `107.1` · Native `#49` XeBit4.3: `98–123` MTP · `VRAM-cap sim on B70` (`11.2 GiB`): **`EXL3 3.17`** `94.32` / **`122.13`** MTP-K2 (beats XeBit4.3 `91.92` / `119.66` in the sim only); `EXL3 3.65` `89.51` / `110.57` (`-40%` coding KL) |
| **Pro B50** (16 GB) | 32 GB | **EXL3 3.65** / **3.17** or XeBit4.3 | `INT8` | `--moe-host-gb 14 --mtp-k 2` | `VRAM-cap sim on B70` (`15.0 GiB`): `EXL3 3.17` `95.03` / `125.24`, `EXL3 3.65` `89.63` / `115.65`, XeBit4.3 `98.34` / `143.68`. Native `#74`: `103.7` DFlash-2 |
| **Pro B50** | 32 GB+ | **EXL3 4.17** | `INT8` | `--moe-host-gb 16 --mtp-k 2` (full `15.15 GiB` mirror) | `VRAM-cap sim on B70`: `92.97` serial, `123.49` MTP-K2. At `14`: `43.40` / `51.20` (Tier-3 NVMe) |
| **Pro B60** (24 GB) | 32 GB+ | **EXL3 4.17**, 100% resident | `INT8` | `--max-concurrent 4 --mtp-k 3 --prefill-layer-slice 2` | `VRAM-cap sim on B70` (`22.8 GiB`): `124.53` serial, `175.21` MTP-K2, `18.32 GiB`, `+0.51 GiB` KV vs XeBit4.9. Native `#157` (`rc.3`): EXL3 `3.65` `92.6` / `126.4` MTP-K2. Native `#133`: XeBit4.9 `105.1` |
| **1× B65 / B70** (32 GB) | 32 GB+ | **EXL3 4.17** or XeBit4.9 | `INT8` or `BF16` | `--dflash --dflash-k 7 --max-concurrent 4 --kv-quant int8` | Native B70: EXL3 `125.14` serial, `219.39` MTP-K2, `298.19` DFlash-7; XeBit4.9 `125.41` / `233.17` / `272.69` |
| **2× B60 / B70** | 64 GB | EXL3 4.17 `--tp 2` or XeBit6.1 | `INT8` | `--tp 2 --tp-collective-dtype int8` | Native `2× B70`: `148.97` serial, `241.31` MTP-K2. Native `2× B60` `#132` (XeBit6.1): `137.3` / `217.0` DFlash-7 at `256K` |

Speeds are decode `tok/s`, `n=3` median, `--kv-quant int8`, real sampling, `v0.15.0` unless a `#` receipt names another version. B580 and Pro B50 cap rows use `11.2` and `15.0 GiB`.

**PLE table (0 extra VRAM):**

| Table | Size | Host | Use when |
|---|---:|---|---|
| `ngram_lm4_row128.bin` | `9.54 GiB` | 16–32 GB RAM | 16 GB RAM PCs |
| `ngram_int8_row128.bin` | `19.37 GiB` | 32–48 GB RAM | Default |
| `ngram_bf16.bin` | `38.15 GiB` | 64+ GB RAM, or `--ngram-residency nvme` | Lossless; `python3 tools/export_qwen4_ngrams.py --bf16-dir <dir> --out-dir <dir> --formats bf16` |

On a 16 GB RAM PC, `--moe-host-gb 4` streams experts `VRAM → RAM → O_DIRECT NVMe` (check `[MoE-Tier] ... io=direct` at startup). `VRAM-cap sim on B70` (`15.0 GiB` cap, `32K`, `v0.15.0`): EXL3 `44.13`, XeBit4.3 `46.51 tok/s`, both `ndiff = 0` vs resident.

## 3. Recipes (copy, set paths)

```bash
# One-time downloads (pick ONE Qwen4 EXL3 revision; --exclude skips the duplicate 19.37 GiB ngram shard)
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 4.17bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-4.17  # 16-32 GB cards
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.65bpw_h5_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.65  # 10-16 GB quality
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 3.17bpw_h4_ng8 --exclude ngram_embedding.safetensors --local-dir ~/models/Qwen4-35B-A3B-exl3-3.17  # 10-12 GB smallest
hf download SergiioB/Qwen4-35B-A3B-PLE --include ngram_int8_row128.bin ngram_lm4_row128.bin qwen4_mtp_1207_xebit4.safetensors --local-dir ~/models/Qwen4-35B-A3B-PLE
PLE=~/models/Qwen4-35B-A3B-PLE; MTP=$PLE/qwen4_mtp_1207_xebit4.safetensors
E417=~/models/Qwen4-35B-A3B-exl3-4.17; E365=~/models/Qwen4-35B-A3B-exl3-3.65; E317=~/models/Qwen4-35B-A3B-exl3-3.17

# B570 / B580 (10-12 GB), 16 GB RAM (NVMe 3-tier spillover; swap $E365 for $E317 for max speed)
xe-serve serve --model $E365 --ngram-table $PLE/ngram_lm4_row128.bin --moe-cache-slots auto --moe-host-gb 4 \
  --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 32768 --no-vision --port 8000

# B580 (12 GB), 32 GB RAM (full pinned RAM mirror, 0 NVMe expert reads; use $E365 for quality or $E317 for speed)
xe-serve serve --model $E365 --ngram-table $PLE/ngram_lm4_row128.bin --moe-cache-slots auto --moe-host-gb 14 \
  --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# Pro B50 (16 GB), 32+ GB RAM: EXL3 4.17 (--moe-host-gb 16)  |  EXL3 3.65 / 3.17 (use $E365 / $E317 + --moe-host-gb 14)
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin --moe-cache-slots auto --moe-host-gb 16 \
  --moe-hot-profile ~/.cache/xe-serve/qwen4-exl3.xeh1 --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# Pro B60 (24 GB), 32+ GB RAM (100% resident; swap $E417 for $E365 for +54% KV headroom)
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin --max-concurrent 4 --mtp-weights $MTP --mtp-k 3 \
  --prefill-layer-slice 2 --kv-quant int8 --max-seq 131072 --no-vision --port 8000

# B65 / B70 (32 GB) daily driver (add XE_GDN_SSTATE=bf16 and --max-concurrent 16..32 for many users)
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin --dflash --dflash-k 7 \
  --max-concurrent 4 --kv-quant int8 --max-seq 262144 --prefill-layer-slice 2 --port 8000
# B65 / B70, full 1M context on one card
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin \
  --kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1 --port 8000
# 2x B60 / B70
xe-serve serve --model $E417 --ngram-table $PLE/ngram_int8_row128.bin --tp 2 --tp-collective-dtype int8 \
  --mtp-weights $MTP --mtp-k 2 --kv-quant int8 --max-seq 1048576 --no-vision --port 8000
```

Notes: `--moe-hot-profile` is created on first run and keeps your hottest experts in VRAM. `--no-vision` frees `~1 GiB` on 10–12 GB cards. Add `--prefix-cache-nvme-dir <dir> --prefix-cache-nvme-gb 64` (Qwen4 only) to spill cold prefix snapshots to `O_DIRECT` NVMe (`3.11×` faster `61K` return at `0` extra RAM, `exact = True`). `--tp 2` does not combine with `--moe-cache-slots`.

## 4. Tips that change speed

1. **Keep the display off the inference GPU (`#29`).** A compositor on the same Arc card cut decode `107.8 → 75.5 tok/s` (`1× B70`, `v0.7.1`) and held utilization near `43–55%`. Move monitors to the iGPU. One CPU core at `100%` during decode is normal.
2. **ZFS PLE tables (`#93`, `@dtarkent2-sys`, PR `#138`).** `recordsize=1M` causes `~256–306×` read amplification on random `O_DIRECT` PLE reads. A child dataset cut NVMe reads `165×` (`57.97 GiB → 359.8 MiB`), decode `+25%` to `+46%`, `8K` prefill `+64%`:
   `sudo zfs create -o recordsize=4K -o compression=off -o atime=off <pool>/models/ple`
3. **Benchmark MoE offload with real text, not `--bench-depth`.** It repeats a short prompt, keeps the same experts hot, and read `3,115–3,207 tok/s` prefill on a B580 where real text gave about half (`@vogeligor-oss`, `#43`). Use `tools/xe_release_bench.py`.
4. **`--moe-host-gb` is the knob on 16 GB cards.** `12` vs `8` GiB on a native B50 gave `2.2×` faster prefill-heavy runs (`#40`). Use `auto` on 32+ GB RAM hosts, or `14` / `16` to hold every routed expert pinned.
5. **B580: try `XE_HC_G32=0` with MTP (`#148`, `#151`).** The default INT8 group-32 HC weights cost `~5%` MTP-K2 decode on a native B580 (`114.2 → 119.2 tok/s`, XeBit4.3, real sampling); `XE_HC_G32=0` restores `v0.14.1` speed. On the same card `XE_GDN_SSTATE=bf16` was `~18%` slower at `15K–66K` (`#151`); keep it for many-user B70 serving only.
6. **Two cards on separate PCIe root complexes (`#153`, `#155`):** `--tp 2` then uses host-staged collectives. Two independent single-GPU servers can serve more users than one `--tp 2` pair; measure both.
7. **Prebuilt binary needs GLIBC `2.43` (`#151`, `#153`).** On Ubuntu 24.04 (GLIBC `2.39`) build the release tag from source (`cmake`, `g++` 13, `~2 min`) and keep the prebuilt kernel pack, or use the Docker image.
8. **Prefix cache:** on by default (Tier-2 RAM). `--no-prefix-cache` turns it off. Gemma-4 12B restores `4.8K` tokens `4.96×` faster (`exact = True`).

## 5. Native community receipts

| Card | Issue / PR, author, version | Result |
|---|---|---|
| **1× B70** | `#163` `@dtarkent2-sys`, `v0.15.0-rc.4`, `46 GiB` RAM | Swift EXL3 `4.17` + `XE_GDN_SSTATE=bf16` (`C=16`, `2 × 16 × 1,024`): **`667.4 tok/s`** combined (repeat `653.4`, `42.0` median/client, `~0.40 J/tok`, `16/16` mock tools) |
| **1× B70** | `#147`, `v0.14.1`, `125.6 GiB` RAM | XeBit4.9: **`135.16`** serial · **`188.93`** MTP-K2 (`2.15` tok/step) · **`10,755.6`** `9.5K` prefill (INT8 KV) · `10,161.1` (`k8v4`) |
| **1× B70** | `#143` `@dtarkent2-sys`, `v0.14.1`, `46 GiB` RAM | XeBit4.9 + NVMe PLE: **`131.80`** serial · **`179.44`** MTP-K2 (`+36.1%`) · **`9,574.6`** `9.5K` prefill (INT8 KV) · `9,638.8` (`k8v4`) |
| **1× B70** | `#77` `@jds1-ai`, `v0.14.0`; `#93` `@dtarkent2-sys` | `1M` `k8v4` `3/3` needles, `256K` prefill `6,603`; `502K` needles, `0.11 s` Vision-in-RAM |
| **2× B70** | `#155` `@sneakyjoe-agent`, `v0.15.0-rc.3`; `#77` `@jds1-ai`, `v0.14.0` | EXL3 `5.13` (`#155`): **`159.28`** `--tp 2` serial (`16,648` 4K prefill), `305.6–327.8` dual-card serve (`356K` live) · `#77`: **`275.69`** DFlash-7 median · `266.7` `C=4` · `9,964` `11K` prefill |
| **1× B65** | `#165` & `#106` `@timnevits`, `v0.15.0-rc.4` / `v0.14.0` | `#165` (EXL3 `4.17`, 918 sampled reqs): Glimpse v1 **`216.9`** code / **`199.7`** EN mean (`+3.7%` vs DFlash-2, **`181.9` @ `157K`**, `36/36` HTTP + `192/192` CLI `ndiff = 0`, 2-chat `256K` RAM-cache `49.2 s → 0.41 s`) · `#106`: **`1,048,320`** live `k8v4` (`78.2` decode, `27.70 GiB`) |
| **1× B60** | `#162` & `#157`, `v0.15.0-rc.3`, `39.1 GiB` RAM | **Native B60 EXL3 (`100%` resident):** `#162` (`4.17`, `17.21 GiB`): **`94.48`** serial · **`132.36`** MTP (`2.43` tok/step) · **`5,250`** 19K INT8 prefill (`89.9` decode) · `169.9` `C=8` · `slice=2` `165 → 27.5 ms` · `13.9×` prefix cache · `#157` (`3.65`, `15.33 GiB`): **`92.61`** / **`126.35`** MTP-K2 · **`6,495`** 9.5K prefill |
| **1× & 2× B60** | `#133` / `#132` `@maxious`, `v0.14.1`; `#59`, `#3` `@jds1-ai` | `1× B60` XeBit4.9: `105.1` serial, `141.5` MTP-K2, `144.2` DFlash-7, `348.3` `C=8`, `slice=2` `p99` TBT `130.9 → 15.9 ms`. `2× B60` XeBit6.1: `137.3` serial, `209.1` MTP-K2, `217.0` DFlash-7 at `256K`, `359.2` `C=8` |
| **1× B50** | `#40`, `#74` `@VisorDTE`; `PR #58` `@arryndoestech` | `64K` BF16: `41.7` decode (`#40`, `v0.6.0`); `XeBit3` + DFlash-2 + `slice=2`: **`103.7`** (`95.5%` cache hit, `v0.14.0`); `480K` INT8 `38.5`; MTP-K2 + Vision `77.9` vs `51.4` plain |
| **2× B580** | `#164` `@PBCOnGit`, `v0.15.0-rc.4`, `91.2 GiB` RAM | **First native `2× B580 TP=2` EXL3 (`3.65`, `7.95 GiB`/GPU):** **`139.41`** serial · **`183.02`** MTP-K3 (`2.3` tok/step) · **`168.87`** DFlash-2 · **`8,489.4`** 19K INT8 prefill (`129.6` decode) · **`259.71`** `C=4` (`p95` SSE `18.88 ms`) · `5.97×` prefix cache |
| **1× B580** | `#148` `@vogeligor-oss`, `v0.15.0-rc.1/rc.2` | XeBit4.3: **`85.23`** serial · **`114.17`** MTP-K2 · **`3,509.2`** `9.5K` prefill (`0.14.1`: `86.80` / `120.57` / `3,399.5`; rc.1 `XE_HC_G32=0`: `86.23` / `119.19`). EXL3 `3.17` (rc.2): `85.72` serial · `107.08` MTP-K2 (`114.75` with `XE_HC_G32=0`) · `2,714.3` prefill (`-22%`). MTP vs serial `ndiff = 0` |
| **1× B580** | `#151` `@Pipshag`, `v0.15.0-rc.2`; `#43`, `#49` `@vogeligor-oss` | **EXL3 `3.65`** (`#151`, display attached): **`83.0`** serial (`2,199` 9.5K prefill), **`108–120`** `1207` MTP `K=2/3` + Vision (`192K` INT4 KV), **`94–114` @ `66K`** · XeBit4.3 (`#43/#49`): `68–72` plain, `98–123` MTP (`ndiff = 0`); Gemma-4 12B `40.8 → 73.2` DFlash `K=4` |

Capped-B70 reference (not native B580, `11.2 GiB`): `98.72 → 101.38 tok/s` serial after the `v0.14.0` fast-MoE fix (`+2.69%`, `ndiff = 0`).

## 6. DeepSeek-V4.1-Flash Setup Guide (VRAM, RAM and NVMe)

Or skip manual flags completely: run **`xe-serve launcher --open`** (`http://127.0.0.1:8080`) to auto-detect your GPUs, RAM, and NVMe/SATA disk and get 1-click download + launch cards.

### How Memory & Disk Split (3 Simple Tiers)
1. **GPU VRAM (automatic via `--pp auto --devices all`):** Dense backbone + KV cache + hottest routed experts across all selected Arc GPUs.
2. **Host RAM (`--moe-host-gb <GiB>`):** Pinned RAM cache for warm routed experts. **Hard safety rule: set `--moe-host-gb` to `Total RAM − 24 GiB`** (`36` on `64 GB` desktop RAM / up to `40` headless · `96` on `128 GB` RAM · `208` on `256 GB` RAM — **never exceed `36–40` on a `64 GB` RAM machine even with `4× B70`!**).
3. **Storage (`--engram-dir <dir>` + cold experts, automatic `O_DIRECT`):** Holds cold experts + the external FP8 Engram shards (`~189 GiB`). Keep Engram on NVMe (never host RAM). Repeat `--engram-dir /nvme1 --engram-dir /nvme2` to split across two drives.

> **Storage & `500 GB` disk guide (NVMe vs SATA SSD):**
> - **Total disk needed:** `2.25 bpw` + Engram = **`~340 GiB`** (fits `500 GB` with `~160 GiB` spare) · `2.9 bpw` + Engram = **`~390 GiB`** (fits `500 GB` tightly — pass `--local-dir` and keep `HF_HOME` on the same drive or clear cache so HF doesn't double-store shards).
> - **SATA SSD (`~0.5 GB/s`) vs NVMe (`3–7 GB/s`):** Cold expert/Engram `O_DIRECT` misses are **`6–14×` slower** on SATA SSD. If you only have a SATA SSD: **(a)** always choose **`2.25 bpw`** + **`--moe-hot-profile`** (and `--dspark 0` on short cold prompts to avoid extra disk reads on rejected drafts) so warm experts stay in VRAM + RAM, or **(b)** run **`Qwen4-35B-A3B EXL3 4.17`** (`17 GiB`, 100% VRAM resident, zero disk streaming, `149–375 tok/s` on `2× B70`).

### Step 1: Pick ONE Checkpoint & Its Matching Engram (Never Mix `1214` and `1017`!)

**Option A — Latest `1214` (`763B`) — Best Quality (`2.9 bpw`, bundles DSpark `mtp.*`) or Smallest (`2.25 bpw`, no `mtp.*`):**
```bash
# Pick ONE 1214 model:
#   Best quality (199 GiB, ~390 GiB total with Engram, bundles DSpark --dspark 5; best on 128+ GB RAM or 4x B70):
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir ~/models/dsv41-1214-2.9
#   OR smallest 1214 (148 GiB, ~340 GiB total with Engram; omits mtp.* so run WITHOUT --dspark):
hf download joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw --local-dir ~/models/dsv41-1214-2.25

# Matching 1214 external FP8 Engram shards + inference/engram.py (~189 GiB, required for both 1214 uploads above):
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --include "model-00047-of-00048.safetensors" "model-00048-of-00048.safetensors" "config.json" "inference/*" \
  --local-dir ~/models/dsv41-1214-engram

# One-time metadata helper (required if the EXL3 folder has no inline engram_meta.safetensors):
python3 tools/dsv41_engram_meta.py --inference-dir ~/models/dsv41-1214-engram/inference \
  --config ~/models/dsv41-1214-engram/config.json --tokenizer ~/models/dsv41-1214-2.9 \
  --out ~/models/dsv41-1214-2.9/engram_meta.safetensors
```

**Option B — `1017` (`748B`) `2.25 bpw` — Fastest Out-of-the-Box with DSpark on `64 GB` RAM (`145 GiB`, bundles `mtp.*`):**
```bash
# 1017 EXL3 2.25bpw (~145 GiB, bundles DSpark --dspark 5):
hf download turboderp/DeepSeek-V4.1-Flash-1017-exl3 --revision 2.25bpw --local-dir ~/models/dsv41-1017-2.25
# Matching 1017 Engram shards ONLY (never mix 1214 Engram shards with a 1017 model!):
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --include "model-00047-of-00048.safetensors" "model-00048-of-00048.safetensors" \
  --local-dir ~/models/dsv41-1017-engram
```
*(Incompatible uploads rejected fail-closed: `mcg` codebooks, hybrid FP8-dense+`.mcg`, and Apple `SiOQ`.)*

### Step 2: Pick Your Exact VRAM × RAM Launch Row

| GPU VRAM | Host RAM | Best Quant | Exact Flags (`xe-serve serve --model <dir> --engram-dir <engram> ...`) |
|---|---|---|---|
| **1× 32 GB** (`B65`/`B70`) | `64 GB` | `2.25 bpw` (`~340 GiB` disk) | `--moe-host-gb 36 --max-seq 65536 --dspark 5 --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` |
| **1× 32 GB** (`B65`/`B70`) | `128 GB` | `2.25 bpw` (`~340 GiB` disk) | `--moe-host-gb 96 --max-seq 65536 --dspark 5 --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` |
| **2× 32 GB** (`64 GB` VRAM) | `64 GB` (DDR4/DDR5) | `2.25 bpw` (`~340 GiB` disk) | `--pp auto --devices all --moe-host-gb 36 --max-seq 131072 --dspark 5 --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` *(up to `40` headless)* |
| **2× 32 GB** (`64 GB` VRAM) | `128 GB` | `2.9 bpw` (quality) or `2.25 bpw` (100% VRAM+RAM) | `--pp auto --devices all --moe-host-gb 96 --max-seq 131072 --dspark 5 --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` |
| **4× 32 GB** (`128 GB` VRAM) | `64 GB` | `2.25 bpw` (~100% VRAM+RAM!) or `2.9 bpw` (~80% VRAM+RAM) | `--pp auto --devices all --moe-host-gb 36 --max-seq 131072 --dspark 5 --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 --compact-threshold 0.85` *(NEVER `> 36` on `64 GB` RAM!)* |
| **4× 32 GB** (`128 GB` VRAM) | `128–256 GB` | `2.9 bpw` (100% resident) or official `FP8/MXFP4` | `--pp auto --devices all --moe-host-gb 96\|208 --max-seq 131072 --dspark 5 --compact-threshold 0.85` |

> **DSpark (`--dspark`) note:** Omit `--dspark 5` if your checkpoint omits `mtp.*` (such as `joaosump` `1214 2.25bpw`). Among speculative depths (`K = 1..5`), `--dspark 5` is fastest (`14.56` vs `12.92–14.16 tok/s` for `K=1..4` on a 384-tok burst, scaling to **`20.54–21.08 tok/s`** sustained; `32K` prefill **`704–730 tok/s`**, `2× B70`, real sampling `T=1.0, P=0.95`). On short cold prompts or SATA SSDs, `--dspark 0` can be faster by avoiding disk reads on rejected draft tokens. `--moe-hot-profile` speeds up restarts **`2.0–2.8×`** (`15.30 → 5.51 s` TTFT).

## 7. Other models

| Model | Command | Evidence |
|---|---|---|
| **Gemma-4 12B** (XeBit4 or EXL3), `8.82 GiB` at `32K` | `xe-serve serve --model <dir> --dflash <drafter> --dflash-k 4 --max-seq 32768 --kv-dtype bf16-shared` | XeBit4: `53.9 → 77.3` DFlash (`v0.8.0`). EXL3: `56.82` decode, `2,423` prefill at `4K`, `88.53` DFlash `K=4` (`v0.15.0`, `6.95 GiB`) |
| **Qwen3.8-27B** EXL3, Llama-3.1 8B EXL3 | see [`EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md) | Qwen3.8 `2,561` prefill / `28.99` decode at `4K`; Llama `4,734` / `94.66` |
| **NemotronH 30B-A3B** EXL3 (`1× B70`, CLI) | `xe-serve --model <dir> --chat "..." --dflash <drafter> --dflash-k 7` | `131.41` serial → `160.77` DFlash-7 (`K=0`) |
| **Qwen3.8-Flash-Next 180B** XeBit3 | `xe-serve serve --model <dir> --pp auto --devices all --max-seq 262144 --no-vision` | `2× B70`: `70.89` (`0K`) → `44.00` (`256K`) (`v0.7.0`); `1× B70` `--moe-cache-slots auto --moe-host-gb 28`: `30.15` at `2K` |
| **Gemma-4-26B-A4B** | `xe-serve serve --model <dir> --moe-cache-slots auto --max-seq 32768` | `VRAM-cap sim on B70` (`9.2 GiB`): `80.0 tok/s` (`v0.6.0`) |

## 8. Agent quick flags

| Goal | Flags / env |
|---|---|
| `1M` on one card | `--kv-quant k8v4 --max-seq 1048576 --no-vision --max-concurrent 1` |
| Stable latency during long prefill | `--prefill-layer-slice 2` (`9.25×` lower `p99` TBT, `exact = True`) |
| `C=16..32` serving | `--max-concurrent 32 --kv-quant int8`, `XE_GDN_SSTATE=bf16` |
| Faster `--tp 2` prefill | `--tp-collective-dtype int8` (`M > 32` only) |
| Cap host RAM (16 GB PCs) | `--moe-host-gb 4` |
| Cap thinking tokens | `--thinking-token-budget <N>` |
| Pre-overflow context compaction signal | `--compact-threshold 0.85` (adds `X-Xe-Context-*` headers & `/health` KV stats) |
| EXL3 prefill precision | `--exl3-prefill-dtype auto\|fp16\|int8` |

Full flag list: [`CLI-REFERENCE.md`](CLI-REFERENCE.md).

## 9. Submit native results (B570 / B580 / Pro B50 / Pro B60 / B65)

We own Arc Pro B70s only, so every other card's rows above are `VRAM-cap sim on B70` or community receipts. Run `python3 tools/xe_release_bench.py report` (sanitized, never auto-uploads) and use the [Native Hardware Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml) form, or open a PR on this guide. Submissions are credited by GitHub handle.
