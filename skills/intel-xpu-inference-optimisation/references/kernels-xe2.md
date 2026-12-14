# Battlemage Xe2 (`bmg_g31`) GPU Kernel Engineering Guide

Only write or modify GPU kernels after (1) config/engine levers plateau, (2) profiling proves a removable wall-time share that clears `>= 10%` end-to-end, and (3) your correctness lane (Class 1 / Class 2 / Class 3) is frozen in `PLAN.md`.

---

## 1. What Wins on Intel Xe2 (`bmg_g31`)

1. **AOT compilation with large GRF mode:**
   ```bash
   icpx -fsycl -fsycl-targets=spir64_gen \
     -Xs "-device bmg_g31 -options -ze-opt-large-register-file" \
     -O3 -std=c++20 -fPIC -shared \
     -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET -DCUTLASS_VERSIONS_GENERATED
   ```
   - `128 KB SLM` per Xe-core; `256` GRF (`-ze-opt-large-register-file`) prevents catastrophic scratch-memory spills on CUTLASS XMX tiles.
   - Always compile against pinned `intel/sycl-tla` + `vllm-xpu-kernels` headers so `cuda_runtime_api.h` is never pulled in.
2. **16-byte aligned weight layouts:** Xe2 splits misaligned 16-byte global loads (`2.3x–4.7x` measured throughput delta in Strata). Repack unaligned formats (`IQ3_XXS` 98 B, `IQ4_XS` 136 B, `Q8_0` 34 B) or use planar register layouts (stride-3 register regions turn into slow per-element moves!).
3. **CUTLASS Xe2 grouped GEMM + 1-WG SLM route-sort + fused activation (`M=8..2048`):**
   - On Inkling 2 Mini, native NVFP4 (`e2m1`+`e4m3`/16, branchless exact E4M3 subnormal+normal scale decode, `rel_l2 <= 5e-5` vs FP32) CUTLASS Xe2 + `vllm-xpu-kernels` MXFP8 CUTLASS Xe2 + 1-WG SLM route-sort + fused softcapped SwiGLU cut `M=8` verify 44-visit MoE time from ~93 ms to ~25 ms and lifted end-to-end card-sampling decode **+40.5% (`57.2 -> 80.4 tok/s`)** and cold prefill **+23.6% (`3,172 -> 3,920 tok/s`)**.
   - Keep a safe fallback to PyTorch `argsort`/`scatter_add` when route count exceeds the 1-WG SLM sort ceiling.
4. **Fused multi-token MoE GEMV (`M=2..8`, e.g. `mul_mat_vec_q_moe_mt`):** Prevents speculative verification from degrading into `k` serial GEMVs or padded `BM=16` prefill tiles.
5. **Prefix-attention DPAS without wide SLM staging (`XPU_ATTN_PREF=256`):** Splits long-context prefix attention cleanly across Xe2 DPAS units (`90 tok/s @ 32K`, `51 tok/s @ 131K` on TensorFold 27B).
6. **Peer-store dual-card collectives without remote atomics:** Write partial buffers directly across PCIe (`~19.9 us` for 160 KiB) and synchronize with a lightweight flag — never cross-queue `memcpy` events (`DNR-032`) or remote atomics (absent on B70 PCIe).
7. **FP8 KV prefill via ONE reusable 256 MiB BF16 scratch + Chunked-LSE merge (`5.4x–11x` speedup up to 512K):** On Intel Triton XPU, 1-byte `float8_e4m3fn` / `uint8` `tl.make_tensor_descriptor` loads break Xe2's 16-bit DPAS block layout (`256.6 ms` inline FP8 vs `46.8 ms` BF16 at 64K; `~510 ms` at 128K!). Materializing active pages into ONE fixed-size module-level BF16 scratch (`<= 256 MiB`, filled in 128-page slices) and — above 64K — looping over 64K key windows (`k_lo_tok` / `k_hi_tok`) with exact FP32 online FlashAttention LSE merging (`lse_max_err = 5.7e-6`) runs native BF16 2D-block-load attention at **`46.4 ms` (`11x` faster at 128K, `91%–97%` of BF16 prefill all the way to 512K: `1,822 / 1,378 / 1,055 / 905 tok/s` at `128K / 245K / 384K / 496K`!)**. Covers 100% of SWA layers (`~12 MiB`) in 1 pass. Never allocate dynamic `torch.empty((n_active, ...))` per prefill chunk or PyTorch XPU's caching allocator fragments multi-GiB and hits `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`!
8. **Porting ViT Vision Towers to Intel XPU without PTX/CUDA:** Replace CUDA PTX `cvt.rn.bf16.f32` inline asm and FA2/FA3/FA4 `flash_attn_varlen_func(causal=False)` with vectorized PyTorch XPU ops + native `F.scaled_dot_product_attention(..., is_causal=False)` per image slice — zero Triton JIT stall, `29.3 ms` for 2 images across 23 BF16 ViT layers (`cos = 0.9994` vs CPU BF16, `+0.55 GiB` VRAM, 4/4 live multimodal PASS).
9. **ESIMD `PagedXmx<M>` (`M=1..8`, BF16 & FP8) Supersedes Both Triton `tl.dot` AND SIMT `M=1` Decode Attention:**
   - **Why Triton `tl.dot` and `icpx` `joint_matrix` both fail long-context decode:** Triton `tl.dot` pads `M=1, G=3` into `16` rows (`81%` wasted -> `50.24 ms` @ 256K FP8) and suffers sequential combine/L2 overhead on high `constexpr` splits (`DNR-030`); meanwhile `icpx 2026.1` `sycl::ext::oneapi::detail::get_wi_data(sg, acc)` inside a K-loop spills the entire `joint_matrix` accumulator (`23.7 -> 70.6 ms` = `3x` regression!).
   - **Why ESIMD `PagedXmx<M>` (`workgroup=1`, zero SLM, zero subgroups, zero barriers) wins across ALL `M=1..8`:**
     - Grid = `(num_splits, KV_H, ceil(G*M / 8))`: packs `R = G*M` query rows directly into `8`-row XMX tiles (`M=1` = 1 tile, `M=8` = 3 tiles).
     - Hardware `lsc_load_2d<u32,4,16,transpose>` for K and `lsc_load_2d<u8/u16,16,16,vnni>` for V — zero cross-lane movement, zero `get_wi_data`, 100% GRF under `-ze-opt-large-register-file`.
     - **3-op branchless SIMD FP8 E4M3 -> FP16 dequant (zero LUT!):** `((u & 127) << 7) | ((u & 128) << 8)` then `× 256.0f` — beats even our `4.76x` SYCL SIMT `M=1` SLM-LUT kernel (`1,025 us` vs `1,407 us` @ 256K FP8 = right on the `~8.2 ms` `521 GB/s` floor!) AND keeps `M=8` (`206 GFLOPs` @ 256K) on hardware `xmx::dpas<8,8>`!
     - **Runtime split grid + small parallel combine (`EsimdCombineGated`) + fixed per-window splits (`SWA=16, FULL=128`):** dodges `DNR-030` (zero re-JIT, zero sequential combine stall — live split sweep `{32, 64, 96, 128}` stayed within `±3%` with `128` winning deep context!).
     - **Live verified on Card 1 (`INK2_ESIMD_DECODE_ATTN=1`, Vision + FP8 KV + DSpark `k=7`, `ctx=262144`, `FULL_DECODE_ONLY`):** `24/24` kernel parity PASS (`rel_l2 = 2.43–2.63e-3`, `max_abs <= 2.4e-4`), `2.46x / 1.71x / 1.90x` full 48-visit layer mix vs Triton, live decode **`54.1 -> 68.0` (+12% step/s @ 64K), `59.6 -> 76.1` (+19% @ 128K), `37.6 -> 56.6 tok/s` (+33% @ 245K)**, and **`-22%` to `-34%` J/token** (`6.12 -> 4.06 J/tok` @ 245K), `391`/`14`/JSON/`128K` needle/Vision OCR PASS, `0` faults!
   - **Historical SIMT `M=1` baseline (still valid when ESIMD is unavailable):** Zero-spill 4-SG/WG SIMT `SingleTokSplitKernel` hit **`4.76x`** (`50.24 -> 10.56 ms`) and lifted live graph-replayed `M=1` decode **`+19.8%` @ 64K, `+39.3%` @ 128K, `+71.0%` @ 256K (`20.07 -> 34.32 tok/s`)**, while proving `M=8` SIMT is compute-bound (`109.8 ms` vs `40.7 ms` XMX).
10. **Chunked (`<= 8K`) oneDNN Prefix SDPA + Triton Relative-Bias Tail (`+12.7%` @ 64K, `+19.9%` @ 128K, `+27.6%` @ 245K LIVE!):**
    - Outside a model's finite relative-bias band (`dist >= 1024`), full attention has **zero relative bias**. Running the bias-free prefix in **`<= 8K`-token chunks** through native oneDNN flash SDPA (with ONE persistent `16 MiB` scratch + reshape gather, zero per-window allocations!) and merging with the `1024`-token Triton relative-bias tail via FP32 LSE jumped live native Inkling FP8+Vision+DSpark cold prefill **`2,706 -> 3,050 tok/s` (`+12.7%` @ 64K)**, **`2,149 -> 2,576 tok/s` (`+19.9%` @ 128K)**, and **`1,586 -> 2,024 tok/s` (`+27.6%` @ 245K)** — with zero `dmesg` faults and `128K` exact needle + Vision OCR PASS!
    - **Critical oneDNN SDPA trap:** Single-shot oneDNN SDPA degrades superlinearly past `~32K` windows (slower than Triton!); **chunking to `<= 8K` windows with a tiny persistent scratch is mandatory.**
    - **SWA ring is a capacity/`mbt` lever, NOT a decode-speed lever:** At `M=8` verify, 40 local `1024`-token SWA visits are **launch-bound (`1.94 ms` FP8 vs `1.95 ms` BF16 vs `1.93 ms` ring = `0%` speed delta)**. Build a fixed `(1024 + mbt)` SWA ring to unlock `mbt=4096` at `256K` (`+3.31 GiB` KV saved), not to speed up decode!
11. **Exact-Tail Single-Slot Prefix Caching (`RingPrefix` + `PrefillTail`, `INK2_RING_PREFIX_CACHE=1` — `49.6 s -> 0.21 s` exact resend & `0.47 s` new-turn @ `128K`, `0.35–0.38 s` every turn in a 5-turn `75K` session!):**
    - Prefix-cache divergence on hybrid conv/SWA/speculative models (vLLM `#53912` class — reproduced live on flag-off stock vLLM diverging at token 12–72 with AND without DSpark!) comes from missing recurrent/ring snapshots AND **chunk-size-dependent numerics on the final tail**.
    - Cap hits to a hit-aligned frontier (`RingPrefix`), snapshot conv/KV rows (`slack + W - 1` rows so all short-conv taps at any admitted boundary stay covered!) + last `slack` token IDs/hidden rows (`PrefillTail`), replay exact tail outputs, fail closed on unreachable hits, and verify with the **`cold -> resend-1 -> resend-2 -> +new-turn -> new-salt`** exact SHA-256 + multi-turn gate (**live verified on Card 1 across previously-vetoed `mod 128 = 44..68` lengths:** `18K: 5.35 -> 0.05 s` resend / `0.18–0.23 s` new-turn; `75K: 25.4 -> 0.14 s` resend / `0.33 s` new-turn; `128K: 49.6 -> 0.21 s` resend / `0.47 s` new-turn — `105x–236x` TTFT! **5-turn growing `75K` session:** every turn hit `cached=75,008` in **`0.35–0.38 s`** and Turn 4 recalled needles from BOTH Turn 0 and Turn 2!).
    - **4 mandatory vLLM-0.34 XPU invariants for hybrid prefix caching:**
      1. **Size `slack` from `cache_hit_alignment_tokens = LCM(group_block_sizes)`, NOT `block_size` alone!** On hybrid conv/SWA/full-attn models, vLLM aligns prefix hits to `hit_tokens = LCM(16, 128, 64) = 128` (`hash_tokens = 16`). A hardcoded `slack = 32` only admits `prompt mod 128 ∈ [9, 32]` (**~19% hit rate — 81% missed!**). Set **`slack = max(32, hit_tokens + 8)` (= `136`)** and scan `hit_tokens`-aligned boundaries so **~100% of prompt lengths & growing multi-turn turns hit**!
      2. **Multimodal models null `input_ids` (`model_runner.py`):** set `requires_raw_input_tokens = True` (opt-in behind the flag!) so raw `input_ids` flow alongside `inputs_embeds`, and skip tail capture when `IMAGE_PAD_ID` is present.
      3. **Speculative decode re-prefills (`DSpark`):** scope the fail-closed coverage guard to a fresh request's first forward via block-table page fingerprint (`block_table[0,0]`) and keep `ring_high` monotonic (`max`).
      4. **Wider state window (`slack + W - 1`):** capture `W - 1` extra cache rows ahead of the `slack` token-ID tail so short-conv kernel taps at the hit boundary never read stale slots.
12. **Always gate custom kernels behind an opt-in env flag** (default `0` = exact stock behavior), **reserve persistent scratches before vLLM startup KV sizing**, **pass CPU batch metadata instead of per-layer `.item()` device syncs**, and test **under graph replay** (`FULL_DECODE_ONLY`), never only eager mode!

---

## 2. What FAILS on Intel Xe2 (Closed Kernel Classes — Do Not Waste Time)

| Closed Pattern | Measured Outcome on B70 | Root Cause |
|---|---|---|
| **Persistent Megakernels (`ADR-0009`)** | Closed by architecture audit | No safe global cross-workgroup barriers across all 32 Xe-cores; persistent occupancy conflicts with 256-GRF XMX tiles; decode is bandwidth/issue-bound, not launch-bound once graphs are ON |
| **Wide 256-lane WG SLM K/V staging (`DNR-018`)** | **5x SLOWER** (`46.6 -> 9.0 tok/s` at 32K) | Register pressure (`6 Q heads x 16 lanes` per subgroup @ 256 GRF) spills to scratch |
| **Fusing tiny kernels under graph replay** | `0%` end-to-end gain | XPU graphs already amortize launch overhead; wall time lives inside the large GEMM/GEMV/attention kernels |
| **Software pipelining / manual LSC prefetch in decode GEMV** | `M=16` `39 -> 86 ms` (slower) or noise | Register spills destroy occupancy on Xe2 |
| **Lookup-table (LUT) dequant codebooks** | **4x slower** than ALU bit-unpack | SLM bank conflicts & latency lose to register ALU bit-ops on Xe2 |
| **Subgroup-shuffle probe trellis without DPAS (`DNR-029`)** | `28.7x` (`M=1`) to `62x` (`M=8`) slower than DPAS INT4 | 4 shuffles + 32-bit mul without DPAS starves XMX |
| **Blind microbench-driven GEMM swaps (`DNR-030`)** | `-1.1%` to `-6.1%` end-to-end (`XPU_GU_WIDE64=1`) | Isolated kernel time did not shrink the critical path of the full speculative round |
| **2-card `unitrace --device-timing` (`DNR-022`, `DNR-028`)** | Hangs, segfaults, `xe` Engine memory CAT error | Cross-device timestamped event wait bug on `compute-runtime 26.05` (use `--host-timing` or per-rank profilers) |

---

## 3. Device-Side Graph-Safe Grouped MoE Prefill & Fail-Closed Admission (`vllm-hf-int4-g16-xpu v0.2.0`, v3.9.0)

- **Pair vs grouped MoE crossover (`432` quiet-host cooled samples, `M = 1..512`):**
  - Keep the low-overhead pair dispatch path for small `M` (`M = 1..16`; at `M=16`, Qwen eager grouped dipped to `0.903x` pair).
  - Switch to **device-side histogram -> prefix scan -> token scatter -> grouped W4A16 GEMM** (zero host sync, zero host sort, XPU-graph-safe, bit-exact vs pair!) from `M >= 32` onward: **`3.41x` eager / `3.52x` graph** faster on `Gemma-4-26B` (`128E`) and **`3.27x` / `3.46x`** on `Qwen3.6-35B` (`256E`) at `M=512`.
  - Across `M = 8..64`, packed 4-bit beats stock BF16 by **`1.48x–2.06x` eager** and **`2.18x–2.73x` graph replay**. At `M=512`, BF16 still beats W4A16 packed (`3.97` vs `7.17 ms` Gemma; `3.36` vs `4.59 ms` Qwen) until DPAS Step B grouped MoE prefill lands.
- **Mandatory fail-closed Xe2 2D block-I/O & MoE admission invariants:**
  1. Validate **effective q-pack base 64-byte alignment**, legal 2D block width/pitch/surface geometry, and `N >= 16`, `N % 16 == 0` (safe fallback under `auto`, hard fail under forced native).
  2. Reject empty expert banks (`E == 0`), validate `int64` routing IDs before narrowing to `int32`, and assert `processed == admitted` before first forward so missing expert banks can never silently fall through to uninitialized BF16 weights.
  3. Never encode raw-bank provenance as a spoofable string prefix (e.g. `"block_sparse_moe:"`) — use a typed key `tuple[bool, str]` (`is_raw_bank, member_name`) and cover it with a negative spoofing unit test!

---

### 3.1 Dense `HF-INT4-G16` Decode/Prefill Forensics: GRF Split, Small-M DPAS & Prefill A-Tile Ceiling (v3.10.0)

Forensic audit of dense `HF-INT4-G16` OpenCL/Level-Zero kernels on B70 (`608 GB/s` pin, `540.8 GB/s` copy, `586 GB/s` best oneDNN BF16 GEMV read stream, `32` Xe-cores, `SIMD16`) uncovered why `C=1` decode trailed stock `GPTQ-G128` by `4.00 ms/tok` (`29.48` vs `33.42 tok/s`), `C=4` trailed by **`-34.7%` per request** (clean reps: `20.02` vs `30.66 tok/s/req`), and `C=8` trailed by **`-23.5%` per request** (`21.42` vs `27.99`), even though extra `G16` scale bytes account for only **`0.55–0.75 ms` (`~0.7 tok/s`)** at `C=1`:

1. **The 256-GRF Occupancy Trap (Always Split Decode vs. Prefill Zebins!):**
   - Compiling *every* kernel with `-ze-opt-large-register-file` (256 GRF) halves EU thread occupancy (4 vs 8 threads/EU). On `N=5120` projections (`mlp_down`, `out_proj`, `o_proj`), a `160 WG x 8 SG` decode grid executes as **1.25 waves** instead of `0.625` waves, causing `44–55%` of the entire decode gap (`mlp_down` dropped to `445 GB/s` vs `518 GB/s` on `mlp_up`).
   - **Rule:** Ship **two zebins** — compile memory-bound decode, small-M `sk4`, and `actq` kernels at **128 GRF** (verifying zero spill on `m4`), and keep only register-heavy tall DPAS prefill tiles at **256 GRF**.
2. **Never Use Broadcast-FMA Decode Above `M=1` — Move `M=1..32` Decode onto XMX DPAS:**
   - The fused W4A16 decode kernel recomputes FWHT-128 inside every 32-column workgroup for every row `m` (`~352x` logical FWHT redundancy across a full decode step) with FP32 FMAs growing linearly in `M`, making `M=4` W4A16 slower per token than `M=8` W4A8 DPAS (`49.95` vs `46.69 ms/step`).
   - **Two XMX DPAS designs for `M=1..32` (same V1 packed weights, eliminating the `M=4 -> 5` precision cliff and unlocking strict MTP verification):**
     - **W4A16-on-DPAS:** Keep FP16 rotated activations after a shared single-pass FWHT; SWAR-unpack `(q - 8) * u` exactly into FP16 and run FP16 XMX DPAS (`M=1..32` flat latency curve, requires KL + `DNR-009` parity gate).
     - **Digit-DPAS W4A16:** Run one shared FWHT (FP32), split each row into `D=2` (16-bit, `±32.6K` levels) or `D=3` (23-bit) balanced signed 8-bit digits placed into **spare DPAS M-rows** (`M=4 x D=2 = 8` rows = 100% XMX row utilization!), SWAR-unpack exact int8 `(q - 8) * u` once, run `intel_sub_group_i8_i8_matrix_mad_k32`, and recombine `sum acc_j * 256^(D-1-j)` in the FP32 epilogue (`[THEOREM]`: exact int8 weights, int32 cannot overflow for `K <= 132,104`, **100% M-invariant** integer accumulation!).
3. **Eliminate Pathological Dispatch & Redundant Passes:**
   - **Never split `M=3` into `M=2 + M=1`:** Launching both sequentially reads the entire weight matrix **twice** (fatal for `MTP k=2` verification). Implement a native `m3` kernel or unified DPAS tile.
   - **Single-pass in-register `actq`:** Never read `x` twice and compute FWHT twice inside `fused_fwht_actq`; hold rotated blocks in registers (`~+2%` free prefill).
   - **Tiny-N grid starvation (`in_proj_ba`, `N=96`):** Launching 3 workgroups across 32 Xe-cores 48 times/token is pure latency overhead; fuse into `qkvz` (`N=16,480`) or keep dense.
4. **Prefill `58%` TOPS Ceiling Diagnostic (`142–172` vs `270–288 TOPS` oneDNN INT8):**
   - Before rewriting the prefill kernel, run a **1-hour decisive diagnostic**: feed pre-expanded `int8` weights directly into the existing tall W4A8 DPAS kernel. If throughput jumps to `>= 250 TOPS`, weight unpack ALU is the bottleneck; if it stays at `~170 TOPS`, **16× redundant A-tile reads across subgroups** in the workgroup are the bottleneck — fix via SLM-shared A staging or a 32-column subgroup tile (projected `+28–30%` prefill, pushing end-to-end prefill from `1.28x` toward `~1.7–1.8x` over stock W4A16).


## 4. Mandatory Kernel Verification Checklist

Before running a full benchmark with any new/modified Xe2 kernel:
1. **Unit parity vs exact FP32/FP64 reference** across every row count `M` served (`M = 1, 2, 4, 8, 16, 64, 512, 2048`) AND edge-case scales (including E4M3 subnormals, zero rows, masked padding tokens).
2. **Graph capture & replay check:** Verify the kernel runs identically inside `FULL_DECODE_ONLY` XPU graph replay vs eager mode (no host-side dynamic allocations or broken pointer captures!).
3. **Full-round attribution:** Interleaved `control -> candidate -> control` on the actual engine of record.
4. **Correctness lane + scenario suite:** Exact-answer battery + multi-depth retrieval + `dmesg` clean + VRAM restored to baseline.

---

### Cross-SKU Battlemage `ocloc` AOT Portability (`bmg_g31` vs `bmg_g21`, v3.15.0)

- **Arc Pro B70 (`bmg_g31`, 32 Xe-cores / 32 GB)** and **Arc Pro B60 / B50 / B580 (`bmg_g21`, 16–20 Xe-cores / 12–24 GB)** share the exact same Xe2 DPAS (`K16 BF16`, `K32 INT8`), 2D block-I/O, and 128/256-GRF register file ISA.
- However, prebuilt Level Zero zebins (`ocloc compile -device bmg_g31`) are device-tagged and will not load verbatim on `bmg_g21`. Parameterize `build_kernels.sh` with `OCLOC_DEVICE="${HF_INT4_G16_OCLOC_DEVICE:-bmg_g31}"` so `bmg_g21` users can rebuild in ~20 s with `HF_INT4_G16_OCLOC_DEVICE=bmg_g21 bash hf_int4_g16_xpu/native/build_kernels.sh`.
- **Verified inside `vllm/vllm-openai-xpu:v0.31.0` (`ocloc 26.27.39122.11`):** All **52/52** native kernels in `hf_int4_kernels.cl` compile cleanly for `bmg_g21` with **0 register spills** (`256 GRF` prefill, `128 GRF` decode, `.ze_info` verified). Live runtime numbers on B60/B50 hardware remain unmeasured until community PRs land.


---

### Native Level Zero Xe2 Wave 4 Patterns (`Qwen4-35B-A3B`, `xe-serve v0.3.1`)

Proven on `1×` and `2× Intel Arc Pro B70` (`bmg_g31`, 230 W) under official normal sampling (`T=1.0, top_p=0.95, top_k=20`), lifting `XeBit4` decode from `125.4 → 143.1 tok/s` (`K=0`) / `168.2 → 186.1 tok/s` (`K=1`) on `1× B70` and `148.5 → 172.9` (`K=0`) / `201.1 → 236.8 tok/s` (`K=1`) on `2× B70 --tp 2`:

1. **Fold shared-expert GEMV into MoE decode (`D1-a`, `-160` launches/step) with bit-exact parity:** Appending shared-expert rows (`q >= P`) onto the routed-expert `gate_up + SiLU + prerot` and `down` kernels eliminates 160 small launches per decode step. **Critical parity detail:** shared rows MUST preserve the exact BF16 intermediate rounding and IEEE `exp` (not `native_exp`) of the unfused path; omitting BF16 rounding caused `KL = 0.023–0.040`, while matching it restored `KL = 0.000000` (`max_diff = 0.000000`).
2. **Producer-fused Had128 (`D1-b`, `-40` launches/step):** Fuse the 128-wide Walsh-Hadamard transform directly into the preceding RMSNorm / gating producer kernels instead of launching a standalone Had128 pass (`KL = 0.000000`).
3. **Subgroup occupancy sizing on B70 (`D3`):** B70 exposes `2,048` hardware subgroups (`32 Xe-cores × 8 EUs × 8 threads`). Small-N decode GEMVs (`N <= 2048`) launched at `32` subgroups/WG starve occupancy and run at `~300 GB/s` due to 5–7 µs start/tail overhead; sizing to `s16`/`s8` with branchless `bf16_gemv` improves utilization with `KL = 0.000000`.
4. **N-slice-fastest MoE tile dispatch + 1-WG parallel bucket scan (`P1-a/b`):** Dispatching MoE prefill tiles with N-slice fastest improves L2 reuse on weights, and replacing a serial 32-thread bucket prefix scan with a 1-WG parallel scan (`qwen4_moe_bucket_scan_par`) removes `~1.4 ms/chunk` (`bit-exact=True`).
5. **TP=2 sequence-parallel Hyper-Connections (`T1`) + fused decode all-reduce (`D2`):** On TP=2 prefill, running 4-stream Hyper-Connection projections on each rank's own row shard instead of duplicating full-chunk HC lifted 16K prefill from `6,253 → 6,578 tok/s` (`bit-exact=True`, including odd token counts `M=35`). On TP=2 decode, fusing the small all-reduce directly into the next `comb_norm` removes `78` launches/step (`bit-exact=True`).
6. **Cross-IGC 0-spill portability (`ocloc 26.05` & `26.44+`):** Adding `__attribute__((opencl_unroll_hint(1)))` on inner tile loops kept all `13/13` kernel packs at **0 register spills** on both `bmg_g21` and `bmg_g31` across `IGC 2.28.4` and `IGC 2.43.9` (verified live on `79,789`-tok 3-code NIAH `3/3`).

---

### `xe-serve v0.5.0` Dual-SKU (`bmg_g21` + `bmg_g31`) 0-Spill & Prefill/Vocab Lessons (2026-12-06)

- **Hard 0-Spill Gate across BOTH `bmg_g21` (B50/B570/B580/B60) and `bmg_g31` (B65/B70) and BOTH IGC generations (`ocloc 26.05` / IGC `2.28.4` and `ocloc 26.44` / IGC `2.43.9`):**
  - Never compile or ship an OpenCL kernel pack without verifying `0 B` private memory / register spills on BOTH `bmg_g21` and `bmg_g31` via `kernels/build_all.sh`.
  - Use **dual-zebin compilation** (`default` 256-GRF for tall prefill tiles, `decode128` 128-GRF for latency-bound `M=1..16` decode/verify kernels) to avoid EU occupancy stalls while maintaining `0 B` spill.
- **`DNR-056` (`tile64` + `P1-a` N-slice-fastest dispatch + 1-WG parallel bucket scan):** On `moe_intermediate_size=512` (`256` experts top-8), `tile64` with `__attribute__((opencl_unroll_hint(1)))` beats wider `lpt64n32` (`64M × 32N`) while holding `0 B` spills across all 13/13 kernel packs on both SKUs and both IGC versions.
- **`DNR-057` (Large-vocab reduction fail-closed guard):** Never hardcode `nwg` in two-stage `topk`/`argmax` reductions (`nwg=32` silently dropped token IDs `>= 98,304` on `V=248,320`, including `</think>` and `<|im_end|>`!). Always compute `nwg = ceil(eff_V / (wg_size * stride))` and assert coverage fail-closed.
- **Bit-exact speculation & vision isolation (`xe-serve v0.5.0`):** DFlash-2 K=7, MTP K=2, and Serial decode MUST match with `ndiff == 0` under greedy; prefix-cache keys MUST isolate multimodal image hashes cleanly (two-different-images same-text test).


---

## 4. `xe-serve v0.10.0` / `v0.11.0` Native OpenCL Xe2 Playbook

### 4.1 Hard compiler gates

- Every dispatched kernel must compile with **`0 B` spill on both `bmg_g21` and `bmg_g31`**. `kernels/build_all.sh` enforces this through `.ze_info`, plus an exact per-module kernel-count gate; adding or renaming a kernel without updating the expected count fails the build (`xe-serve v0.11.0 kernels/build_all.sh`).
- The v0.11.0 pack is **25 AOT modules / 75 files** (`CHANGELOG.md`; `docs/AGENT-UPGRADE-v0.11.0.md`). A changelog line is internally inconsistent (`250` in the release header vs `244` in the detailed notes). Directly executing `kernels/build_all.sh` at this commit and counting prefix-gated kernels with `grf_count = 128` in `.ze_info` gives **299 per device**, i.e. **598 kernel/device lookups across `bmg_g21` + `bmg_g31`**; use the exact `TARGETS` table as the authoritative gate, not either stale prose count.
- Build decode/verify at 128 GRF and large prefill tiles at 256 GRF. 256-GRF mode doubles registers per thread but halves threads/Xe-core (`64 -> 32`); an unlisted decode128 prefix can hide a spill, so update both the prefix filter and expected count (`docs/optimization_playbook.md`; `kernels/build_all.sh`).
- Use `intel_reqd_sub_group_size(16)` when the operand layout assumes SIMD16. Choose SIMD16 vs SIMD32 deliberately: SIMD32 reduces subgroup count and sometimes shuffle overhead, but raises per-subgroup register/live-range pressure; measure occupancy instead of assuming wider is better.
- Watch the local-size product: `lws_x * lws_y * lws_z` multiplies register and SLM demand per workgroup. High occupancy comes from enough concurrent workgroups per Xe-core, not from the largest tile that compiles.

### 4.2 Concrete OpenCL C traps observed in the Xe2 lab

1. **`gws` is total work-items, never `num_groups`.** `gws=4096, lws=64` gives 64 groups. Passing `gws=64` because you want 64 groups launches only one group and silently processes only 64 blocks in kernels indexed by `get_global_id`.
2. Use **`vloadN(offset, scalar_ptr)`** when the base pointer type differs; casting a scalar/ushort pointer to `uintN*` causes ambiguous `vload` or alignment errors.
3. These are BF16 kernels without `half`: use exact float overloads of `max`/`fmax` and explicit BF16 conversion helpers. Do not introduce `half` temporaries.
4. Use aligned `uint4` (16 B, eight BF16) and `ushort8` block IO for coalescing. Row strides must be 16-byte aligned before any `uint4*` cast.
5. Prefer `sub_group_reduce_add/max` and `sub_group_shuffle*` over SLM reduction trees when the reduction is contained in one subgroup.
6. Pad or pad-swizzle 2-D SLM tiles to avoid bank conflicts; measure before and after because fusion can move the bottleneck from DRAM to SLM.
7. Low-GRF decode/bandwidth kernels need minimal live accumulators, hoisted invariants, and many independent global loads. Do not carry a tile across iterations into DPAS; IGC may copy it (`docs/optimization_playbook.md`).

### 4.3 v0.10.0 structural techniques now part of the floor

All figures cite `xe-serve v0.11.0 CHANGELOG.md` unless another file is named.

- **Fused 32-SG W4A8 MoE + contiguous 2-D block down:** fused 64-row/WG `Local=512` gate/up + SiLU + FWHT-128 + ActQ8 removed **10.24 GB** of BF16 intermediate DRAM traffic and 40 launches (`+212.9 tok/s`); contiguous inverse-permutation gather removed **10.74 GB** of random 32 B scatter (`+216.8 tok/s`).
- **`256M×256N` `Local=512` dense XMX prefill:** 4 M-SGs × 8 N-SGs, 4× L1 weight sharing, `kb=0,2` prefetch, and `PANEL_N=8` L2 swizzle; W8A8 prefill improved `110.3 -> 101.3 ms` (`+143.2 tok/s`), while BF16 GEMM v2 improved `10.70 -> 6.04 ms` (`-43.6%`, `+100.5 tok/s`).
- **QSA XMX prefill v3:** double-buffered one-barrier SLM, 256-byte subgroup block IO, D-half QK split (`384 -> 256` DPAS/WG), and sparse-index prefetch four tiles ahead: `173 -> 53.4 ms` at 8K (`3.2x`) and `255 -> 81.1 ms` at 32K (`3.1x`).
- **Low-GRF decode:** zero-SLM/zero-barrier `qwen4_i8_row_decode_nosplit` uses 8 N-blocks/WG and two-stage pipelined weight reads; Split-K4 HC uses 4 KiB SLM plus 32 KiB L2 partials and removes atomics (`-14.4%` HC at `M=8`).
- **DFlash-2 XMX block attention:** `q4df_block_attn_xmx_bf16` uses 32 KiB double-buffered SLM and processes all `B <= 8` query rows per 8-head GQA tile, removing 8× redundant sliding-window K/V reads (`+9.1%` CLI 8K decode; `+15.3%` short `C=2`; `+28.8%` 6.4K `C=2`).
- **High concurrency:** 13 pointer-table multi-slot kernels and small-M HC acceleration lifted `C=32` continuous batching to `688.3 tok/s` (`+33.4%`) in `xe-serve` `v0.10.0`. That figure used non-exact `M > 8` kernels and did not meet `ndiff = 0`; it is retracted and superseded in `v0.13.0` by the exact-row decode path (`C=16` `-5.3%`, `C=32` `-12.7%` aggregate).

### 4.3a v0.9/v0.10 system-level numbers that change kernel priorities

- v0.10 Track 2B prefill: XeBit4.9 reaches **`11,850.5 tok/s` at 8K** (`+83.3%`), **`10,782.7` at 32K** (`+90.3%`), **`8,789.3` at 128K int8** (`+73.8%`); XeBit4.3 reaches **`9,721.7 tok/s` at 8K** (`+57.4%`) (`CHANGELOG.md`).
- v0.9 unified paged KV: `8×262,144` virtual slots boot in **`20.23 GiB` base + `9.07 GiB` pool** (`~409K` pooled BF16 tokens); a short prompt arriving `200 ms` into a `28K` cold prefill completes in **`0.28 s` vs `8.15 s`** with priority prefill preemption (`docs/AGENT-UPGRADE-v0.9.0.md`).
- v0.9 batched `1207` MTP: **`124.1` serial / `211.2` C=1 / `288.3` C=2 / `312.9` C=4 / `334.9` C=8 tok/s**, all bit-exact (`docs/AGENT-UPGRADE-v0.9.0.md`).
- v0.9 `#53`: 128K `qwen4_qsa_topk512_select` falls **`2.193 -> 0.459 ms`** (`4.78x`), 8K DFlash-2 `K=7` reaches **`395.8 tok/s`**, and 128K MTP `K=3` **`218.1 tok/s`** (`docs/AGENT-UPGRADE-v0.9.0.md`).

### 4.4 v0.11.0 structural techniques now part of the floor

- **ManifoldKV (`manifold_2b|3b|4b|5b`):** 0-byte Cauchy-Schwarz preconditioning, in-register orthonormal FWHT-256, exact `N(0,1)` Lloyd-Max codebooks, and exact 4-token BF16 attention sinks produce **`3.12x–7.53x`** KV compression (`CHANGELOG.md`; `docs/AGENT-UPGRADE-v0.11.0.md`). Live 2×B70 Track 1B `M=8192` + `manifold_4b`: **`12,366.4 tok/s`** prefill and **`136.1–157.7 tok/s`** decode (`docs/AGENT-UPGRADE-v0.11.0.md`).
- **Single-pass `M=9..16` speculative verify:** nine new 128-GRF grouped BF16 XMX MoE and W8A16 Split-K4 decode HC kernels remove the 2×8-row weight-read cliff. Fresh C++ generation: **`335.71 -> 379.76 tok/s`**; code refactor: **`502.10 -> 534.01–535.25 tok/s`**, peak 16-token step **`~973 tok/s`**, `ndiff = 0/255` (`CHANGELOG.md`).
- **Fused prefill activation + FWHT-128 + INT8 ActQ:** vectorized BF16 elementwise/norm kernels process 8 BF16/thread via `uint4`; `qwen3_gdn_norm_gate_bf16` uses one subgroup per head (`Local=16`), 256-byte block reads/writes, 0 SLM, and 0 barriers (`CHANGELOG.md`).
- **W3A8/W4A8 `256M×256N` XMX prefill:** `64M×32N` tiles per subgroup, value-returning 2-D block reads (`u16_m32k16v2`, `u32_m8k16v1`), 3-op 16-bit-scale SWAR unpack, 4× L1 sharing, deduplicated prefetch, and `PANEL_N=8` swizzle (`CHANGELOG.md`).
- **TP=2 full-layer BCS/CCS overlap:** two-microbatch compute/copy-engine overlap lifts Qwen4 `8,820`-token prefill **`9,659.0 -> 13,109.5 tok/s`** (`+35.7%`), pure 8K to **`14,744.7 tok/s`**, non-P2P host-staged overlap to **`13,242.0 tok/s`**, and Qwen3 AG+RS **`2,699.2 -> 3,196.8 tok/s`** (`+18.4%`) (`docs/AGENT-UPGRADE-v0.11.0.md`; `CHANGELOG.md`).
- **DFlash-2 draft shrinking:** 32K vocab map + W4A16 draft cuts draft time **`1.06 -> 0.92 ms`** (`-13.2%`) and load **`3,254 -> 2,328 ms`** (`-28%`); `XE_DFLASH_TP=1` saves **`665 MiB`** rank-0 VRAM with `ndiff = 0/127` (`CHANGELOG.md`).
- **Flash-180B copy-engine routing:** layer-major MoE routing overlapped with copy-engine events cuts route time **`3,035.3 -> 1,597.0 ms`** (`-47.4%`) (`CHANGELOG.md`).
- **Systems primitives:** hardware-MMU unified paged KV (2 MiB pages), COW Tier-2 KV deduplication, batched `1207` MTP `C=1..4`, layer-major MTP prefill, Gemma 4 E4B + native Assistant MTP, and DFlash-2 all compose with the kernel floor (`CHANGELOG.md`; `docs/AGENT-UPGRADE-v0.9.0.md`; `docs/AGENT-UPGRADE-v0.11.0.md`).

### 4.4b `xe-serve v0.14.0` Verified Xe2 Kernel Patterns & Safety Gates

All patterns below compile with `0 B` spill across `bmg_g21` and `bmg_g31` inside the `v0.14.0` **26-module / 78-file** pack (`27` / `81` with optional `qwen3_verify_shared_kv`):

- **Asymmetric `k8v4` XMX prefill (`qwen4_qsa_xmx_prefill_v2_ki8_vmf4`):** reads INT8 rotated keys and Manifold4b values (plus 4 BF16 V sinks) and fuses the FWHT-256 unrotation in the SLM epilogue (`256 GRF`, `0 B` spill). Reaches **`10,260.7 tok/s`** (`8K`), **`9,916.7 tok/s`** (`32K`), and **`9,365.7 tok/s`** (`64K`) (`3.95x–4.11x` vs decode-chunked fallback, exact) and fits `1M` tokens on one 32 GB B70.
- **Pointer-table multi-slot XMX attention (`qwen4_ms_attn_gqa_xmx_d256_s1`):** matches single-slot `attn_gqa_xmx_d256` bit-for-bit across bucket 0, bucket 1, and mixed bucket `0+1` (`C=8`: `461.01`, `C=16`: `577.38`, `C=32`: `593.37 tok/s`, all `ndiff = 0` vs `C=1`). **Two Xe2 laws:** (1) keep wide XMX attention in a **256-GRF** module (`0 B` spill) rather than forcing 128-GRF (which spilled `7,296 B`); (2) every pointer-table kernel that dereferences device pointers stored inside an argument buffer **must** declare `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE`.
- **Single-pass `M = 9..16` INT8 DPAS (`q4df_i8_dpas_m16_{nosplit,ks8,ks16}`):** loads each `W_vnni` tile once and executes two vertical 8-row int32 DPAS tiles (`y = 0` and `y = 8`), using hardware 2D block-read zero-padding for rows `>= M` and `16 KiB` SLM for `ks8`/`ks16` (`128 GRF`, `0 B` spill). Eliminates the 2× weight read of sliced 8-row launches (`-12.5%` Gemma-4 INT8-KV draft latency, `5.68 ms`).
- **Exact 64-bit integer digit recombination for `K > 1024`:** paired `c_hi` / `c_lo` INT8 DPAS digit accumulators must be recombined in 64-bit integer arithmetic (`((long)c_hi << 8) + (long)c_lo`) before FP32 scaling to prevent int32 overflow above `K > 1024` (`kernels/hf_int4_kernels.cl`, `kernels/xebit3_kernels.cl`, `0 B` spill).
- **128-GRF decode twin (`inkling2_ops_decode128`) & dense `d128` INT8 KV:** separating 128-GRF decode kernels from 256-GRF `inkling2_ops` raised Inkling-2 decode `+5.1%` (`54.45 -> 56.97 tok/s`, `ndiff = 0`); `llama_qkv_rope_store_i8`, `attn_gqa_i8_d128`, and `attn_prefill_gqa_i8_d128` deliver zero-spill `2.0x` KV VRAM savings on dense Llama/Qwen models.
- **Load-time `spillMemSize` + `VER-019` `_decode128` + literal lookup gates:** `L0Runtime` now checks `zeKernelGetProperties().spillMemSize` at load time (failing closed on required kernels at creation and optional kernels before first dispatch, catching SPIR-V JIT spills on unseen SKUs; `XE_ALLOW_KERNEL_SPILLS=1` is diagnostic-only). Static audit enforces `VER-019` (`src/*.cpp` lookups into `*_decode128` modules must be covered by the 128-GRF 0-spill prefix tuple) and rejects any literal `get_kernel`/`try_get_kernel` name missing from `kernels/*.cl` (preventing typos from silently disabling fast XMX paths).

### 4.4c EXL3 & INT8-KV Prefill Patterns Verified on Battlemage (1× & 2× B70)

The AOT spill gate passed on `bmg_g21` and `bmg_g31`. On B70 the seven checked kernels used at most 57,856 B of SLM. Test parity within each topology and separately across ranks: the 4K cross-rank check matched, but the 128-token prompt differed on 17 of 64 output tokens. Test chunk boundaries too: changing the split at 8191 tokens changed one of 32 outputs in an intermediate build. Reserve scratch for the larger chunk before enabling it.

- **Zero-stall INT8 QSA K/V preload (`qwen4_qsa_xmx_prefill_v2_i8`):** IGC eagerly unpacks `as_char16(...)` and inserts blocking `{$reg.dst}` waits across `if (idx >= 0)` PHI merges, serializing 16 byte-to-BF16 conversions on one GRF. Because every INT8 byte is finite (NaN/Inf impossible), clamping page indices (`max(..., 0)`) for unconditional loads, keeping `va8`/`vb8` as `uint2`, splitting SLM stores (`ushort8` for K, four `ushort4` for V), and ordering `STORE_K -> STORE_V -> LOAD_K -> LOAD_V` keeps global loads 100% in flight across softmax + PV (`1.37×` faster QSA INT8 prefill; `-55.7 ms` per 8K chunk at 32K depth). Pairing with a 4-slot SLM scale ring (`sc_slm[128]`, `512 B`, `<= 57.9 KiB` total SLM) eliminates redundant global scale loads.
- **Coalesced QKV INT8 store & indexer score:** packing 8 heads/WG (`local=128`, `1,184 B` SLM, exact 8-group FP32 reduction tree) cuts QKV INT8 prefill `1.65×`; an `8.5 KiB` intra-subgroup SLM transpose turns 16× scattered 4B indexer score stores into 64B coalesced bursts (`1.75×` faster at 32K).
- **TP=2 `8192` prefill chunk + adaptive WY sub-chunk + replayable BCS + overlap prerecord:** on `>= 28 GiB` cards (`> 5 GiB` headroom), upgrading TP=2 prefill chunks to `8192` with `WY_SUB=1024` (`Hv <= 16`; keep `256` on `1×` `Hv >= 32` to avoid L2 spill), replayable BCS copy command lists, cold gather overlapped with parallel 2-rank recording, and inter-chunk overlap prerecord (`std::jthread` + per-rank RAII `StateGuard`, computing `!use_full_overlap` `nk.qsa0` from `next_end1`) cuts host/copy stalls (`-38 ms` at 32K).
- **Fused TP=2 MoE reduce + INT8 RS quant (`qwen4_moe_reduce_add_shared_inv_w_rs_i8_bf16`):** own rows write BF16 while peer rows round to BF16 and quantize directly into `rs_send` via coalesced 128B `intel_sub_group_block_write_us4`, eliminating the dead peer BF16 write and 80 `k_tp_quant_slice_i8_` launches per 8K chunk (`0 B` SLM, `0 B` spill). **Compilation-unit invariant:** must compile with `-cl-fp32-correctly-rounded-divide-sqrt` (not `-cl-mad-enable`-only) so `amax / 127.0f` and `127.0f / amax` stay `0-ULP` bit-exact with `qwen4_tp_quant_slice_i8_blk128` across both P2P and `XE_TP_NO_P2P=1` Host-USM.
- **EXL3 MoE `down_proj` tile sizing:** `t256` (`33 KiB` SLM, `2` WGs/Xe-core) beats `65 KiB` `t512` (`1` WG/Xe-core) on both `1×` and `TP=2`.
- **Repro & fidelity guard:** always benchmark with real model-card sampling (`n=3` median, `XE_SERVE_TS_PROFILE` OFF) across the full context curve (`4K -> 256K`), keep `--greedy` strictly for `ndiff = 0` parity (testing unchanged baseline first to expose pre-existing cross-rank diffs), and verify `eval_kl.py` prefill KL + `zeKernelGetProperties().spillMemSize == 0`.

### 4.5 Measurement protocol that is actually usable

- Never quote a single-shot kernel invocation. In the Xe2 RL lab, consecutive single-shot invocations of the same kernel on an idle GPU showed **43% spread**; that noise swamps most micro-optimizations.
- Use the balanced six-block controlled sequence **`AB,BA,AB,BA,AB,BA`** with identical inputs, clocks/power state, and command environment. Include a canary reference kernel in every block and reject the session when canary drift exceeds **5%**.
- Enforce held-out-seal discipline: tune and select only on training tasks; no training/eval leakage, no eval-shaped constants, no eval-derived early stopping.
- Report `median_us`, bytes, achieved GB/s, `%` of the 525 GB/s sustained ceiling, ocloc GRF/spill/SIMD for both targets, workgroup count/occupancy, hardware, concurrency, seeds, and rollback toggle.

### 4.6 Device-selection trap verified in the lab

`ZE_AFFINITY_MASK=1` renumbers devices inside the OpenCL ICD. An OpenCL harness then sees the masked card as index 0, so `--device 1` fails with **“Device index out of range”**. The robust selector is to leave the affinity mask unset and pin the PCI bus address instead (example placeholder: second B70 at `<pci-bdf>`). This affects both Level-Zero and OpenCL harnesses that mix mask-based and index-based selection.

### 4.7 EXL3 L2-Strip dense prefill: dequantize once, then one XMX GEMM (xe-serve v0.15.0)

- **Pattern:** a per-tile EXL3 dense prefill kernel re-dequantizes every weight tile for each M block. L2-Strip dequantizes a weight strip once into L2, then runs a single XMX GEMM over all M. Measured on one B70 at 4K prompt, real sampling: Qwen3.8-27B `1.97x` and Llama-3.1 8B `1.43x` with INT8; both keep the 0 B spill build on `bmg_g21` and `bmg_g31`.
- **INT8 is a per-model choice, not a default.** On Gemma-4 12B (48 layers, residual stream plus final-logit softcap) INT8 prefill noise compounds across layers and the softcap amplifies it, so the shipped default is exact FP16 L2-Strip with `M=2048` tiles: `2,327 tok/s` at 4K (`+14.2%`) and `1,977 tok/s` at 32K (`+15.7%`) over the per-tile path. Check KL against the FP16 path before enabling INT8 on any deeper or softcapped model.
- **Fixed-order reductions near ties.** On NemotronH 30B-A3B the router scores of several experts are nearly tied, so the FP32 summation order inside `add_rmsnorm_bf16` decides which experts run. Changing that order flipped routing on a few layers (`21` of `23` layers stayed bit-identical in the check). Treat any reduction-order change in a norm that feeds a router as a behavior change and compare per-layer outputs bit for bit.

