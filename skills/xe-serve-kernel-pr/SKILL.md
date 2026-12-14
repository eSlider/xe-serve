---
name: xe-serve-kernel-pr
description: Step-by-step recipe for contributing a verified Xe2 OpenCL kernel optimization PR to xe-serve, including measurement, launch geometry, zero-spill builds, differential correctness, AB/BA benchmarking, live greedy parity, static gates, and changelog evidence.
---

# xe-serve kernel PR recipe

Use this sequence for any OpenCL kernel, kernel launch geometry, command-list replay, or compiler-flag optimization. Do not skip ahead: most rejected kernel ideas fail before the kernel edit.

## 1. Measure the real step-time share

1. Capture a production-like baseline with the exact model, quantization tier, context depth, concurrency, speculative mode, and sampling mode you intend to improve.
2. Use `XE_SERVE_TS_PROFILE=1` for per-kernel GPU time and `XE_SERVE_HOST_PROFILE=1` for host phases. Read `docs/optimization_playbook.md` first: timestamp profiling disables graph replay/deferral, so it explains kernel placement but does not reproduce production wall time.
3. Compute bytes and arithmetic floor for the candidate kernel. For Qwen4, `python3 skills/xe-serve-kernel-pr/scripts/qwen4_flops_bytes.py <checkpoint>/config.json --mode prefill|decode ...` lists every weight matmul with FLOPs and bytes from the checkpoint config and turns a measured time into achieved TOPS and GB/s against peaks you pass and cite (`--only dense` keeps the INT8 peak matched to the INT8 projections; dense W8A8 8K prefill is 23.02 TFLOP). It counts weight matmuls only, so attention, GDN recurrence and KV traffic still need their own arithmetic. Its tests: `python3 tests/test_qwen4_flops_bytes.py`. If the kernel is only a tiny share of end-to-end step time, or already near its memory/XMX floor, stop and document the arithmetic.
4. State the expected end-to-end ceiling before editing: `step_ms_without_kernel / step_ms_total`, not isolated kernel speedup.

## 2. Inspect launch geometry and exactness constraints

Before writing code, record:

- `gws`/`lws` in work-items and groups, waves per Xe core, subgroup count, SLM bytes, and whether the shape starves or oversubscribes the GPU;
- register budget: decode/small-`M` kernels generally target 128 GRF; large prefill tiles target 256 GRF;
- memory layout, coalescing, alignment, L2 reuse, and whether multiple workgroups reread the same bytes;
- reduction order. If output must be bit-exact, the order must be fixed and independent of batch size `M`, depth bucket, slot count, and TP mode;
- subgroup-size attributes and kernel signature. They are ABI, not style;
- whether the kernel enters a recorded command list. Scalar arguments are frozen at record time; dynamic values need buffers.

Use `skills/intel-xpu-inference-optimisation/scripts/diagnose_kernel.py` for a first occupancy/bandwidth hypothesis, then prove the hypothesis with a targeted probe.

## 3. Implement behind a clean switch when appropriate

- Preserve the old path for A/B when the optimization is nontrivial (`XE_NO_<FEATURE>=1` or an opt-in switch, following existing naming).
- Fail closed on unsupported geometry rather than silently falling back after partial state mutation.
- Keep one concern in the PR. Do not combine a kernel change, quantization change, and scheduler change unless they are inseparable.
- Do not add fast-math pragmas or change compile flags to force a win. If exact division/sqrt or ordered reduction is required, preserve it.

## 4. Build and pass the zero-spill gate

```bash
./kernels/build_all.sh
python3 tests/test_kernel_manifest.py
```

Required outcomes:

- **29-module / 87-file required kernel pack (`v0.15.0`):** `29` required modules x (`.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`) = `87` files; `30` modules build with `0 B` spill and the optional `qwen3_verify_shared_kv` is not packed. New in `v0.15.0`: `qwen4_exl3`, `qwen4_exl3_decode128`, `exl3_dense_prefill_l2`. The loader re-checks `spillMemSize == 0` for every kernel.
- **L2-Strip dense prefill (`exl3_dense_prefill_l2`):** INT8 is the default on Qwen3.8-27B and Llama-3.1 8B; Gemma-4 12B defaults to exact FP16 because its `48`-layer residual + softcap amplifies INT8 noise. A kernel PR that changes the dtype default needs a KL run against FP16.
- **Router-sensitive reductions:** on NemotronH 30B-A3B the FP32 summation order in `add_rmsnorm_bf16` flips near-tied MoE routing. Reordering that reduction is a behavior change, so compare per-layer outputs bit for bit.
- **26-module / 78-file pack (`v0.14.0`, historical):** `26` required modules (`78` files across `bmg_g21`, `bmg_g31`, and `.spv`; `27` modules / `81` files when optional `qwen3_verify_shared_kv` is built). Key `v0.14.0` kernel counts: `xe2_ops` (`53`), `qwen4_ops` / `qwen4_ops_decode128` (`137`), `qwen4_dflash2` / `qwen4_dflash2_decode128` (`27`), `qwen4_kv_manifold` / `qwen4_kv_manifold_decode128` (`26`), `qwen4_multislot` (`14`), `qwen3_gdn` (`16`), `qwen3_dflash2` (`12`), and the new `inkling2_ops_decode128` twin (`41`).
- 0 spills for every dispatched kernel on both `bmg_g21` and `bmg_g31`;
- exact kernel counts updated when kernels are added or removed;
- every decode-dispatched prefix covered by the `_decode128` filter (enforced by static gate `VER-019` in `tests/audit_static.py`);
- literal `get_kernel`/`try_get_kernel` lookup names exist in `kernels/*.cl` (enforced by static gate 2 — prevents a typo from silently disabling a fast path);
- load-time `zeKernelGetProperties().spillMemSize == 0` (`src/kernel_spill_gate.hpp`): required kernels fail closed at creation and optional kernels fail closed before first dispatch (`XE_ALLOW_KERNEL_SPILLS=1` is diagnostic-only);
- `install.sh` module list and `Dockerfile` file count remain aligned.

If the new kernel spills, fix the kernel. Widening the filter, removing the kernel from the gate, or moving the spill to another module is not a fix.

### Verified `v0.14.0` Xe2 kernel patterns to reuse

- **Asymmetric `k8v4` XMX prefill (`qwen4_qsa_xmx_prefill_v2_ki8_vmf4` in `kernels/qwen4_kv_manifold.cl`):** reads INT8 rotated keys and Manifold4b values (plus 4 BF16 V sinks) and fuses the FWHT-256 unrotation in the SLM epilogue (`256 GRF`, `0 B` spill on `bmg_g21` & `bmg_g31`). Delivers `10,260.7 tok/s` (`8K`) / `9,916.7` (`32K`) / `9,365.7` (`64K`) (`3.95x–4.11x` vs decode-chunked fallback, exact).
- **Pointer-table multi-slot XMX attention (`qwen4_ms_attn_gqa_xmx_d256_s1` in `kernels/xe2_ops.cl`):** matches single-slot `attn_gqa_xmx_d256` bit-for-bit across bucket 0, bucket 1, and mixed bucket `0+1` (`C=8/16/32` exact vs `C=1`). **Two critical Xe2 rules:** (1) keep wide XMX attention in a **256-GRF** module (`0 B` spill) rather than forcing 128-GRF (which spilled `7,296 B`); (2) declare `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE` on every pointer-table kernel that dereferences device pointers stored inside an argument buffer (`k_ptrs`/`v_ptrs`).
- **Single-pass `M = 9..16` INT8 DPAS (`q4df_i8_dpas_m16_{nosplit,ks8,ks16}` in `kernels/qwen4_dflash2.cl`):** reads each `W_vnni` tile once and issues two vertical 8-row int32 DPAS tiles (`y = 0` and `y = 8`), relying on hardware 2D block-read zero-padding for rows `>= M` and `16 KiB` SLM for `ks8`/`ks16` (`128 GRF`, `0 B` spill). Eliminates the 2× weight read of two 8-row slices (`-12.5%` draft latency on Gemma-4 INT8 KV).
- **64-bit digit recombination above `K > 1024` (`kernels/hf_int4_kernels.cl`, `kernels/xebit3_kernels.cl`):** always recombine paired `c_hi` / `c_lo` INT8 DPAS digit accumulators in exact 64-bit integer arithmetic (`((long)c_hi << 8) + (long)c_lo`) before FP32 scaling to prevent int32 overflow (`tests/test_digit_combine_exact_cpu.cpp`).
- **128-GRF decode twin (`inkling2_ops_decode128`):** compiling decode kernels in a separate 128-GRF twin alongside 256-GRF `inkling2_ops` raised Inkling-2 decode `54.45 -> 56.97 tok/s` (`+5.1%`, `ndiff = 0`, `XE_INK2_DEC128=0` rollback).
- **Dense Llama/Qwen `d128` INT8 KV (`kernels/xe2_ops.cl`):** `llama_qkv_rope_store_i8`, `attn_gqa_i8_d128`, and `attn_prefill_gqa_i8_d128` provide zero-spill `2.0x` KV VRAM reduction (`XE_LLAMA_KV_INT8=0` forces BF16).

### Verified `v0.15.0` XMX & multi-engine runtime traps (5×–30× wins, 0 B spill)

Never leave scalar prefill loops, uncoalesced transposed weights, or 1-thread GPU scans on secondary engines or adapter paths:

- **Gemma-4 shared-U `D=512` & Llama `D=256` XMX prefill (`kernels/xe2_ops.cl`):** `gemma4_attn_prefill_xmx_su_bf16_d512` and `gemma4_attn_prefill_xmx_su_int8_d512` replace scalar `D=512` prefill across all Gemma-4 variants (not gated on `gemma4_is_e4b`; live `1× B70` `4.9K` prompt: `bf16-shared` `1,604.8 -> 2,460.4 tok/s` `1.53×`, `int8-shared` `1,521.8 -> 2,446.5 tok/s` `1.61×`, zero diff). **Register-spill lesson:** on INT8 shared-U `D=512`, holding `kra`/`va0`/`vb0` live across QK/PV caused a `512 B` spill on `bmg_g21`; staging tile `i+1` into the ping-pong SLM buffer inside a tight block-scoped macro after PV kept full double-buffering with `0 B` spill. `attn_prefill_gqa_xmx_d256` brings the same BF16 XMX prefill to `D=256` Llama/Qwen dense models.
- **Parallel MoE bucket scan (`hf_moe_bucket_scan` in `kernels/hf_int4_kernels.cl`):** Never run a `Local: (1,1,1)` 1-thread prefix scan over `E * nb` buckets; use a 256-lane subgroup-parallel scan (`Local: (256,1,1)`, bit-identical output).
- **Inkling-2 XMX prefill, grouped EXL3/NVFP4 MoE & DSpark (`kernels/inkling2_ops.cl`, `kernels/inkling2_dspark.cl`):** Generalize `ink2_moe_group_routes` to loop `r += 128` for arbitrary `M * top_k`, build 32-row expert tiles (`ink2_moe_build_tiles32` + `ink2_gather_f16_rows`) so EXL3 MoE uses `exl3_mul1_moe_pre32_f16_b*` for `M >= 2`, dispatch `ink2_rel_attn_prefill_xmx` for `M >= 16`, move `M <= 16` `h2d`/`d2h` into the recorded command list (3 syncs -> 1), and keep DSpark's `dsp_block_attn` on BF16 XMX + `dsp_markov_step_gate` on 16-WG coalesced subgroup GEMV.
- **NemotronH DFlash XMX (`src/nemotron_h_dflash.cpp`) & Mamba-2 SSD dead end:** Reusing 0-spill `q4df_block_attn_xmx_bf16` for NemotronH DFlash (`B <= 8`, `D=128`) cut draft latency **`1.92×`** (`8.80 -> 4.59 ms/round`) and lifted real-sampling E2E `120.61 -> 142.81 tok/s` (`+18.4%`, `ndiff = 0` greedy parity on `1× B70`). **Measured dead end — 2-stage DRAM-spilling Mamba-2 SSD:** replacing register-resident double-buffered SLM `nh_mamba_ssm_chunk_bf16` (`723.5 ms` / `7,231 tok/s` @ `5.2K`, bit-exact vs `step`) with 2-stage XMX SSD (`nh_mamba_ssd_prep` + `scan` staging `24 MiB` `dS_c`/`Y_intra` through DRAM) regressed to `807.6 ms` (`+84 ms`) and lost bit-exactness — keep `nh_mamba_ssm_chunk_bf16` unless an in-register single-pass SSD avoids intermediate DRAM roundtrips.
- **Qwen4 `--loop` & `--lora` multi-row prefill (`kernels/qwen4_loop.cl`, `kernels/qwen4_ops.cl`):** Never launch `Grid: (*, M, 1)` scalar kernels that re-read low-rank weights `M` times or read `[N_out, R]` B matrices uncoalesced. Use 32-row BF16 XMX tiled `qwen4_loop_lr_{down,up}_xmx` for `--loop` prefill (`rows >= 16`; live `1× B70` `5K` `T=2` `6,287.3 -> 7,573.3 tok/s` `+20.5%`, `XE_LOOP_SCALAR_PREFILL=1` rollback), transpose LoRA `B` to `[R, N_out]` at load time via `qwen4_lora_transpose_b()`, and dispatch 8-row-reused coalesced `q4_lora_a_proj_m8_bf16_f32` (`Local: 64`) + `q4_lora_b_add_bt_m8_f32_bf16` (bit-identical FP32 FMA order).

### Kernel packs for GPU runs

The binary loads one `.spv` and two `.bin` files per module (`bmg_g21`, `bmg_g31`) from a kernels directory. A binary and its pack must come from the same source tree.

- **Stale or foreign pack:** a missing or mismatched kernel fails at launch with `zeKernelCreate failed for <kernel>` (`src/l0_runtime.cpp`). Old tags need the pack of their own tag.
- **Pick the pack explicitly:** `--kernels <dir>` (`src/main.cpp`, `resolve_kernel_dir`; a missing directory is an error). Without the flag the binary uses `./kernels`, then `kernels/` beside the executable or one level above it. A source checkout's `kernels/` holds `.cl` files and no binaries until `install.sh` or `build_all.sh` fills it.
- **Which pack is the release pack:** `install.sh` pins `KERNEL_PACK_VERSION` and `KERNELS_SHA256` (the SHA-256 of the `xe-serve-kernels-<version>.tar.gz` release asset). Compare against that, not against a directory listing.
- **Changed one `.cl` file:** never rebuild into a shared pack. Copy the official pack into a scratch directory, copy `kernels/*.cl` and `kernels/build_all.sh` next to the binaries, make the copy writable (a pack unpacked from a read-only source fails with `PermissionError`), then rebuild only that module (`build_all.sh` writes beside itself):

  ```bash
  cp <official-pack>/* "$SCRATCH"/ && cp kernels/*.cl kernels/build_all.sh "$SCRATCH"/
  chmod u+w "$SCRATCH"/* && (cd "$SCRATCH" && ONLY_STEMS=qwen4_kv_manifold,qwen4_kv_manifold_decode128 ./build_all.sh)
  ```

  `ONLY_STEMS` takes comma-separated module stems from `TARGETS` in `build_all.sh` and rejects unknown names. The 0-spill and kernel-count gates still run for the stems built. Measured (2026-12-09): the two ManifoldKV stems rebuilt in 21 s and the unchanged source reproduced the official `.bin` byte for byte. Run with `--kernels "$SCRATCH"`.
- **`--vram-cap <GiB>` is a fit check:** it limits the VRAM the engine may use on the card you run on. Compute units, bandwidth and clocks stay those of that card. Label such a run `[measured capped-B70]` (the label in `docs/HARDWARE-SETUP-GUIDE.md`) and never present it as native `bmg_g21` silicon.

## 5. Prove correctness before benchmarking speed

Build a differential harness that compares old vs new or exact reference vs new:

- at least three seeds;
- normal, small, large, and adversarial distributions;
- NaN/Inf/signed-zero/subnormal cases where representable inputs can reach the kernel;
- edge shapes: tails, non-aligned sizes, minimum/maximum `M`, depth boundaries (`128`, `2051`, `8K`, `32K`, `64K` when relevant), odd expert/head counts supported by the contract, and empty/single-row cases;
- bit equality when the path feeds greedy/speculative decode; use a predeclared tolerance only for an explicitly approximate arm. For a lossy format (ManifoldKV, INT4 KV) the gate is KL / `rel_l2` versus BF16 plus `ndiff = 0` versus a CPU/FP32 reference of the same format, not equality with the previous kernel (`xe-serve-contracts`, contract 3);
- batch invariance: row `r` alone must equal row `r` in every legal batch size.
- a logit-distance gate (mean / max `|new - reference|` against a CPU or double-precision reference) when the new kernel reorders FP32 reductions: score several prompts (5 or more, of different lengths and content), not one, and gate on the mean over prompts, the worst max and first-token agreement. Take the threshold from a noise floor measured first: build order-only variants of the old kernel (same precision, only the summation or rounding order changed), score them on the same prompts, and set the limit from their spread. Order-only FP32 changes can double one prompt's mean, so a threshold read off one run of one prompt fails equally valid kernels.

Run relevant CPU unit tests first, then OpenCL-level tests when available. `tests/test_qwen3_verify_kernels_ocl.py` is the model for comparing shipped kernel source bit-for-bit across serial and batched paths.

## 6. Benchmark without fooling yourself

1. Microbenchmark interleaved `AB/BA` blocks in one session, same inputs, same clocks/power state, several repetitions. Report median and spread, not the best block.
2. Include a canary kernel or unchanged control when possible; reject sessions with thermal/clock drift.
3. Then measure live `xe-serve` end-to-end. A kernel win that disappears in graph replay, increases launch count, or hurts neighboring kernels is not a win.
4. Report hardware, card count, driver/runtime if relevant, model, tier, context, concurrency, speculative mode, command, input shape, units, and sample count.
5. Include the rollback toggle result or explain why none exists.

## 7. Prove live parity and throughput

For greedy/speculative paths, compare token IDs directly:

```bash
python3 tests/release_smoke_matrix.py --model <model-dir> [--dflash <drafter-dir>] [--tp2]
```

### Find which checkpoints this machine has

Model locations are machine-local. Never write them into a skill, a PR or a CHANGELOG entry; discover them. "Not measured because the model is not on disk" is a claim you must check first.

```bash
# MODEL_ROOT: where this machine keeps models (ask the operator or read the host notes; do not guess).
for d in "$MODEL_ROOT"/*/ "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--*/snapshots/*/; do
  [ -f "$d/config.json" ] || { echo "no config.json: $d"; continue; }
  printf '%s\t' "$d"
  xe-serve inspect "$d" --json 2>/dev/null |
    python3 -c 'import json,sys; j=json.load(sys.stdin); print(j["model_type"], j["quant_method"], j["tier"], j["effective_bpw"])' ||
    echo "inspect failed"
done
```

- `xe-serve inspect <dir> --json` reads headers only: no GPU, no lock, no weights loaded. It needs `config.json`.
- A directory without `config.json` is a GGUF file, an `xe-serve` container, or an unknown layout. List its files, and use `tools/xe_census.py <dir|file.gguf>` for GGUF and safetensors.
- `inspect` success is not "the engine serves it". A bf16 or `exl3` directory inspects fine (and `exl3` shows `effective_bpw` 16, which is wrong for that format). Check `xe-serve --help` ("Supported models") and then do one real load of the exact flags you will measure with; the loader fails closed on an unsupported format.
- Record `model_type`, `quant_method`, `tier` and `effective_bpw` in the result next to the number, not the path.

Required evidence depends on blast radius:

- serial greedy vs optimized greedy: `ndiff = 0`;
- `--mtp-k`, `--dflash`, `--dspark`, or `--suffix-draft` when touched: drafted vs serial `ndiff = 0`;
- kernel/command-list/collective changes: one GPU, TP direct-P2P, and TP host relay (`XE_TP_NO_P2P=1`) when the path can run under TP;
- real decode/prefill tok/s delta under the claimed operating point.

## 7b. Battlemage Xe2 Microarchitecture & Profiling Laws (Verified)

- **Decode `ALU1`-vs-GDDR6 budget (`M = 1..16`):** **Arc Pro B60** (`bmg_g21`, `20 Xe @ 2.40 GHz`, `456 GB/s`) is the tightest SKU on dequant ALU — only `3.37` pin / `3.92` sustained `ALU1` ops/wt at `2.0 bpw` (`4.21`/`4.90` at `2.5 bpw`), tighter than B70 (`4.72`/`5.46`), B580 (`4.00`/`4.65`), and Pro B50 (`5.94`/`6.90`). Always use explicit `ushort` (`16×32`) `mul` (never 3-cycle `u32×u32`), 1-cycle `dp4a` (`dot_acc_sat`) for sub-byte bit sums, and zero SLM LUTs.
- **Prefill INT8 XMX (`367 TOPS`) vs BF16 XMX (`183.5 TFLOPS`):** on `256-GRF`, `128M × 16N/SG` unpacks half as many weights/lane per 256-clock INT8 DPAS step as `64M × 32N/SG`, doubling the `ALU1` hide budget from `2.00` to `4.00 ops/wt` with `0 B` spills.
- **Unpack & prefetch hygiene:** never unpack the same weight block twice across `x0`/`x1` row halves inside a `K`-step, and never restrict 2D block prefetches to `sg == 0` when subgroups cover disjoint `n0`/`row0` tiles.
- **L2 tile sizing on wide models (`H > 2048` / `Hv > 32`):** keep working sets inside B70's `24 MiB` L2 (`hc_m_sub = 512` for `H > 2048`; GDN WY `sub = 256` for `Hv >= 32`, `1024` for `Hv <= 16` under TP=2 — `512` regresses `1×` `Hv=32` by `+3.15 ms` at `8K` from L2 spill, and `2048` loses to `1024` on TP=2).
- **Zero-stall INT8 QSA prefill (`qwen4_qsa_xmx_prefill_v2_i8` in `kernels/qwen4_ops.cl`):** IGC eagerly unpacks `as_char16(...)` and inserts blocking `{$reg.dst}` waits across `if (idx >= 0)` PHI merges, serializing 16 byte-to-BF16 conversions on one GRF. Because every INT8 byte is finite (NaN/Inf impossible), clamping page indices with `max(..., 0)` for unconditional loads, holding `va8`/`vb8` as `uint2`, splitting SLM stores (`ushort8` for K, four `ushort4` for V), and ordering `STORE_K -> STORE_V -> LOAD_K -> LOAD_V` keeps global loads in flight across softmax + PV (`1.37×` faster QSA INT8 prefill, `0 B` spill, `0-ULP` bit-exact, zero extra VRAM). Pairing with a 4-slot SLM scale ring (`sc_slm[128]`, `512 B`, `<= 57.9 KiB` total SLM) halves redundant global scale reads.
- **Coalesced QKV INT8 store & indexer score (`kernels/qwen4_ops.cl`):** `qwen4_qkv_gate_norm_rope_store_i8_v2` packs 8 heads/WG (`local=128`, `1,184 B` SLM, `0 B` spill, exact 8-group FP32 reduction tree, `1.65×` faster; rollback `XE_NO_QKV_I8_V2=1`); `qwen4_qsa_indexer_score_xmx_bf16_nb4` uses an `8.5 KiB` intra-subgroup SLM transpose to turn 16× scattered 4B stores into 64B coalesced bursts (`1.75×` faster at `32K`, `0 B` spill).
- **EXL3 MoE `down_proj` tile sizing & IEEE-divide fusion invariant:** prefer `t256` (`33 KiB` SLM, `2` WGs/Xe-core) over `65 KiB` `t512` (`1` WG/Xe-core, `XE_EXL3_DN_T512=1` rollback) on both `1×` and `TP=2`. Any kernel fusing TP INT8 block-128 quantization (`scale = amax / 127.0f`, `inv = 127.0f / amax`, e.g., `qwen4_moe_reduce_add_shared_inv_w_rs_i8_bf16`) **must** live in a `-cl-fp32-correctly-rounded-divide-sqrt` module (`kernels/qwen4_ops.cl`), never a `-cl-mad-enable`-only module (`kernels/qwen4_moe_kernels.cl`), or 1-ULP divide differences break `ndiff = 0` parity vs `qwen4_tp_quant_slice_i8_blk128`.
- **Closed EXL3/Qwen4 prefill dead ends (measured, do not repeat without trigger):**
  - *Tile-order MoE input Hadamard (`gu_tile_i8`):* `+9..+12 ms` slower (`1×` & `TP=2` `8K`) vs token-order `tok_i8` because 8× scattered `X_bf16` reads (`32 MiB > L2`) and 2× barriers outweighed sequential `Out_i8` writes.
  - *Exact BF16 VNNI HC weights (`+640 MiB` VRAM) and `XE_HC_PRE_M_SUB=512`:* regressed `TP=2` (`+3..+10 ms` at `4K–32K`) because 2× weight bytes (`2 -> 4 MiB`/matrix) increased L2/DRAM traffic across 4-quarter HC sweeps.
  - *`hc_down` `32M×128N` (`16 KiB` SLM) vs `32M×256N`:* `+0.12..+0.44 ms` slower on GPU TS due to 2× `X` reads.
  - *N-strip-mined MoE `down_proj + reduce` (`256`-col strips, `16 MiB` L2 scratch on `1× 4K`):* cut `reduce` `13.08 -> 8.44 ms` (`-4.64 ms`), but increased `down_proj` `29.92 -> 37.23 ms` (`+7.32 ms`) and `gaps` `+0.74 ms` (`+560` launches) by losing cross-N-part `A_down` L2 reuse; net `+2.5..+4.9 ms` slower on `int8`/`bf16` KV.
- **Profiling hygiene:** `XE_SERVE_PROFILE=1` inserts `162` forced GPU `sync()` barriers per prefill; prefer Level Zero global hardware timestamps (`XE_SERVE_TS_PROFILE=1` for complete kernel attribution) and always measure CLI wall speeds with `XE_SERVE_TS_PROFILE` OFF and real model-card sampling (`--temp 1.0 --top-p 0.95 --top-k 20`, `n=3` median) across the full context curve (`4K -> 256K`), keeping `--greedy` strictly for `ndiff = 0` parity.

## 8. Final patch gate

Before committing:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
# compile and run the relevant tests/test_*_cpu.cpp or Python CPU tests
```

Then:

- update `CHANGELOG.md` for user-visible changes;
- review the complete diff for private paths, network addresses, credentials, and attribution;
- make the PR evidence self-contained: exact commands, correctness result, performance table, regressions checked, and rollback switch;
- mention remaining unmeasured cells explicitly instead of extrapolating them.
