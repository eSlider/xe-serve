# DG2 / Xe1 (Arc A770, A770M, A750, A580) port status

This fork adds an `acm_g10` target so the engine can run on DG2 silicon, which
the upstream project does not support. Work in progress.

## Benchmark methodology and real-sampling results

Only the real-sampling tables in this section are published serving-speed
receipts for the experimental DG2 port. Timing tables in the bring-up and
T4-T15 sections were measured with greedy `--greedy` (`temperature=0`) for A/B
diagnostics and `ndiff = 0` parity checks; they are parity/diagnostic only and
must not be quoted as headline speeds.

### Real-sampling benchmark (Arc A770M, Qwen4-35B-A3B XeBit3)

- **GPU:** 1x Intel Arc A770M 15.11 GiB (DG2/Xe-HPG, PCI `0x5690`, `arch=acm_g10`), only `/dev/dri/renderD129` and `/dev/dri/card1` exposed.
- **Host & runtime:** 64 GB RAM, local NVMe SSD, Linux, Level Zero runtime inside the Docker image built from this branch (`bmg_g21,bmg_g31,acm_g10` kernel build).
- **Model & quant:** Qwen4-35B-A3B XeBit3 (`16.24 GiB` weights); PLE LM4 `ngram_lm4_row128.bin` (`9.54 GiB`, `--ngram-residency ram`, `mlock=yes`). The NVMe PLE residency variant was not re-measured here.
- **Sampling:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `seed=42`, `max_tokens=32`; n=3 runs per depth (medians), unique prompt token arrays per run and `cache_n=0` verified on every request (no prefix-cache reuse).
- **Units:** prefill / decode tok/s from the server `timings` block.

Full-res plain flags (`--max-seq 8192`):

```bash
xe-serve serve --model /path/to/xebit3-qwen4 --kernels /path/to/kernels --device 0 \
  --ngram-table /path/to/xebit3-ple/ngram_lm4_row128.bin --ngram-residency ram \
  --kv-quant int8 --moe-cache-slots auto --moe-host-gb 14 --no-vision \
  --no-mtp --no-kv-unified --vram-reserve-mb 512 --prefill-chunk 512 --max-seq 8192
```

Partial/131K plain flags: replace `--max-seq 8192` with `--max-seq 131072` and
drop `--no-kv-unified`, `--vram-reserve-mb 512` and `--prefill-chunk 512`.
DFlash full-res flags: same as full-res plain with `--vram-reserve-mb 128
--prefill-chunk 256 --dflash /path/to/qwen4-dflash2 --dflash-k 3`.

**Full-res plain (medians, n=3):**

| Prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 512 | 1510.07 | 61.51 |
| 1024 | 1494.96 | 61.45 |
| 2048 | 1543.25 | 51.95 |
| 4096 | 1511.25 | 50.87 |
| 8000 | 1428.24 | 50.39 |

**Partial / 131K plain (medians, n=3):**

| Prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 4096 | 1529.66 | 20.68 |
| 8192 | 1520.78 | 19.32 |
| 16384 | 1291.75 | 18.26 |
| 32768 | 1215.77 | 15.51 |

**Full-res DFlash-2 K=3 (medians, n=3):**

| Prompt tokens | Prefill tok/s | Decode tok/s | Accept rate |
|---:|---:|---:|---:|
| 512 | 1026.24 | 119.67 | 100.0% |
| 1024 | 994.43 | 115.37 | 95.83% |
| 2048 | 977.90 | 94.43 | 88.0% |
| 4096 | 981.40 | 103.70 | 95.83% |
| 8000 | 952.73 | 97.44 | 91.67% |

Greedy parity only (`temperature=0`, `max_tokens=32`, same prompt token arrays,
not a speed claim): the merged branch matches the T14 baseline text SHA-256
(`ndiff = 0`) at full-res 29/512/4096 and partial/131K 4096 tokens.

## What works

- `L0Runtime` recognises DG2 (`ip 12.55/12.56/12.57`, PCI `0x5690-0x56CF`) and
  reports `arch=acm_g10` instead of `spirv-jit`:
  ```
  $ xe-serve --list-devices
    [0] Intel(R) Arc(TM) A770M Graphics | pci=0x5690 | ip=12.55.8 | arch=acm_g10 | VRAM=15.11 GiB
  ```
- The build system takes the target list from `KERNEL_DEVS`
  (`KERNEL_DEVS=bmg_g21,bmg_g31,acm_g10`), passes `-DXE_TARGET_DG2` to the DG2
  compile, and can relax the Xe2-only gates during bring-up
  (`KERNEL_GATE_FREE_DEVS=acm_g10`, `ALLOW_MISSING_KERNELS=1`). The Dockerfile
  forwards both, so `docker build --build-arg KERNEL_DEVS=...,acm_g10 .` works.
- Integrated GPUs are refused outright: `L0Runtime` throws for
  `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED`, and `main` refuses a device with an
  empty arch tag unless `--force-spirv` is passed. An Alder Lake iGPU sitting at
  index 0 can no longer be selected by a default `--device 0`.
- **Current branch builds 33 module stems (`31` required plus optional
  `qwen3_verify_shared_kv`, `qwen4_dg2_sg8`) with `0 [SKIP]`:** `32` stems
  build for each Xe2 target and `33` for `acm_g10` (97 `.bin` and 130 `.spv`
  files in the image). The two Xe2 targets are unchanged and still pass their
  strict 0-spill/count gates. `acm_g10` stays on the relaxed gate
  (`KERNEL_GATE_FREE_DEVS=acm_g10`, `ALLOW_MISSING_KERNELS=1`). The Qwen4
  XeBit3 server loads its native `acm_g10` modules without SPIR-V fallback.
  The earlier 27-module pack passed a bare Level Zero load probe
  (`zeModuleCreate` + `zeModuleGetKernelNames`): 27/27 `ZE_RESULT_SUCCESS`.
  Spills remain in FMA-shimmed / 2-D-shimmed and unported SG16 kernels
  (representative: `qwen4_ops` 18/165 worst 18208 B, `qwen4_moe_kernels`
  13/94 worst 22720 B, `qwen4_exl3` 99/114 worst 21408 B); they cost
  throughput, not loading. The engine's zero-spill gate rejects them unless
  `XE_ALLOW_KERNEL_SPILLS=1` is set (diagnostics switch).
- The server boots on an A770M and serves the HTTP API:
  ```
  $ curl -s http://127.0.0.1:8000/v1/models
  {"object":"list","data":[{"id":"model","object":"model",...,"max_model_len":8192}]}
  ```

## What does NOT work yet

Raw Xe2 SG16 DPAS on DG2 is still unusable with the current IGC (bring-up bug 3
below): float DPAS is compiled away and the int8 `k32` builtin computes half of
each lane's accumulator in a 16-wide kernel. The tree works around this with
the FMA shim (`kernels/dg2_dpas.h`) for SG16 kernels and the T1 native SG8
XeBit3 kernels (`kernels/xebit3_kernels.cl`). Unported paths stay fail-closed:

- **EXL3** (`qwen4_exl3`, `qwen4_exl3_decode128`, `exl3_dense_prefill_l2`)
  compiles for `acm_g10` through the shims, but the FMA path spills heavily
  (`qwen4_exl3` 97/112, `qwen4_exl3_decode128` 28/38) and six
  `exl3_mul1_moe_pre_i8u8_t512_*` kernels request 66560 B SLM (> 64 KiB) so
  they are excluded for DG2. `Qwen4Engine::load_exl3_kernels` keeps its
  `assert_zero_spill` check and fails closed for an EXL3 checkpoint.
- **Gemma-4 D=512 XMX attention** exceeds the 64 KiB SLM limit and is excluded
  from `xe2_ops` for DG2: `gemma4_attn_prefill_xmx_d512` (96 KiB),
  `gemma4_attn_decode_xmx_d512` (80 KiB), and the new
  `gemma4_attn_prefill_xmx_su_bf16_d512` / `_int8_d512` (both 96 KiB).
- Direct flat-LSC kernels in `hf_int4_kernels`, `qwen4_i8_tiers`,
  `qwen4_moe_kernels`, `qwen4_kv_manifold` and `xebit3_kernels` remain excluded
  as before; the host uses `try_get_kernel` / fallbacks for them.
- The long-prompt `DEVICE_LOST` is not fixed by the shim (unchanged).

`tests/dg2_dpas_m1_oracle.sh` remains the raw-DPAS reproducer on the device.

## Bring-up bug 1 (fixed): SLM > 64 KiB rejects whole modules

Symptom: `xeModuleCreate` (native *and* SPIR-V) fails for the first module the
model needs, so the server exits:

```
[L0] AOT load failed for /kernels/xe2_ops_acm_g10.bin (zeModuleCreate(native) failed
     for /kernels/xe2_ops_acm_g10.bin (ze_result_t=0x70000004): ); falling back to SPIR-V JIT
Error: zeModuleCreate(SPIR-V) failed for /kernels/xe2_ops.spv (ze_result_t=0x70000004):
```

`0x70000004` is `ZE_RESULT_ERROR_MODULE_BUILD_FAILURE` and the driver's build log
is empty (1 byte), which is why the first pass looked like a mystery. Three of the
27 DG2 modules were affected. Isolating every entry point of each failing module
(one kernel per SPIR-V module, assembled with `spirv-as` and loaded on the A770M)
gave exactly the kernels that request more SLM than the device has:

| module (acm_g10) | kernel | `slm_size` in `.ze_info` |
|---|---|---|
| `xe2_ops` | `gemma4_attn_prefill_xmx_d512` | 98304 B |
| `xe2_ops` | `gemma4_attn_decode_xmx_d512` | 81920 B |
| `qwen4_kv_manifold` / `_decode128` | `qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12` | 73728 B |

Device limit from `zeDeviceGetComputeProperties` on the A770M:

```
compute: maxTotalGroupSize=1024 maxGroupSize=1024x1024x1024 maxSharedLocalMemory=65536 bytes subGroups=8 16 32
```

Xe2 (BMG) allows 128 KiB per workgroup; DG2/Xe1 allows 64 KiB. `ocloc` happily
compiles these kernels for `dg2-g10-a0` (it produced the `.bin`), but the driver
cannot build the module, so the failure is module-wide and the build log says
nothing. No other kernel in any DG2 module exceeds 64 KiB.

Fix (all under `XE_TARGET_DG2`):

- `kernels/xe2_ops.cl`: `gemma4_attn_prefill_xmx_d512` (96 KiB) and
  `gemma4_attn_decode_xmx_d512` (80 KiB) are Gemma-4 D=512 only and are excluded
  for the DG2 build.
- `kernels/qwen4_kv_manifold.cl`: `qwen4_qsa_xmx_prefill_v2_ki8_vmf4_g12`
  (72 KiB) is excluded; the two-pass 8-head `qwen4_qsa_xmx_prefill_v2_ki8_vmf4`
  stages the same operands through the same body and produces bit-identical
  output. `src/qwen4_model.cpp` loads the g12 kernel with `try_get_kernel()`;
  every `use_t128`/g12 decision already tests the handle for null.
- `kernels/build_all.sh` now also emits `<stem>_<dev>.spv` next to the AOT
  binary (ocloc's SPIR-V is per-device) and `src/l0_runtime.cpp` prefers
  `<stem>_<arch>.spv`, so `--force-spirv` on DG2 compiles a DG2 SPIR-V instead of
  the bmg_g21 one.
- Engine loads that were `get_kernel()` for kernels the DG2 pack omits (flat-LSC
  block-read kernels) are now `try_get_kernel()`, matching the null-checks that
  already guard their use: `qwen4_moe_w4a8_dpas_tile128_bf16`,
  `qwen4_i8_row_w8a8_prefill`.

Loader diagnostics added along the way: `zeModuleCreate` failures print
`ze_result_t` in hex plus the full build log (`zeModuleBuildLogGetString`) for
both native and SPIR-V, `zeKernelCreate` prints its `ze_result_t`, and
`XE_SERVE_L0_DEBUG=1` logs which module file each load used (AOT vs SPIR-V).

## Bring-up bug 2 (fixed): the 2-D block IO emulation mis-mapped the x2c variants

`kernels/dg2_block_io.h` emulates the Xe2 `intel_sub_group_2d_block_read_*`
builtins with per-lane loads. The `x2c` variants (Block Count 2) were wrong in two
ways: they treated the second block as "2 consecutive elements per lane" (a
`uint` load at `coord.x/2 + lane`, striding 2 elements per lane) and they wrote
the destination interleaved per row (`dst[2r]`, `dst[2r+1]`) instead of
block-major.

SPV_INTEL_2d_block_io says otherwise: _Block Width_ is the number of elements per
block row, _Block Count_ 2 means a second block starting immediately after the
first, and the destination holds block 0 (all rows) followed by block 1 (all
rows). For `16b_8r16x2c` that is `dst[r] = mem[y+r][x+lane]` and
`dst[8+r] = mem[y+r][x+16+lane]`. The tree's own 1-D fallbacks agree
(`kernels/qwen4_ops.cl`, `qwen4_qsa_indexer_score_xmx_bf16`: `raw[r]` and
`raw[8+r]` read columns `x+lane` and `x+16+lane`).

`tests/dg2_block_io_oracle.{cl,host.cpp}` (+ `tests/Dockerfile.oracle`,
`tests/dg2_block_io_oracle.sh`) is the numeric oracle: it fills a 2-D region with
`v = y * 1000 + x`, calls one variant per kernel through the shim, and compares
every lane/slot with a CPU model of that mapping, for an interior block, a
non-16-aligned block, a right-edge block (second block out of range) and a
bottom-edge block (partial rows). Run it with `tests/dg2_block_io_oracle.sh`.

Before the fix: 12 of 32 cases failed, all in the `x2c` variants. Example
(`16b_8r16x2c`, interior `coord=(32,8)`, lane 0):
`slot 1 exp 0x2348 (y=9,x=32) got 0x1f61 (y=8,x=33)` - the shim returned the
next column of the same row instead of the next row of the block.

| variant | before | after |
|---|---|---|
| `16b_8r16x1c` | pass | pass |
| `16b_16r16x1c` | pass | pass |
| `16b_8r16x2c` | **4/4 fail** | pass |
| `16b_16r16x2c` | **4/4 fail** | pass |
| `16b_32r16x2c` | **4/4 fail** | pass |
| `32b_8r16x1c` | pass | pass |
| `transform_16b_16r16x1c` | pass | pass |
| `transpose_32b_16r8x1c` | pass | pass |

Fix: `dg2_2d_read_u16_x2c()` now reads both blocks separately (columns
`x+lane` and `x+16+lane`) and stores block-major (`dst[i]`, `dst[rows+i]`), and
every load family rejects a negative `coord.x` instead of reading before the
buffer. The flat (`__builtin_IB_subgroup_block_read_flat_*`) variants are only
referenced from kernels that are excluded for `XE_TARGET_DG2`, so they are dead
code on DG2 and are not covered by the oracle.

## Bring-up bug 3 (root-caused, blocked on IGC): float DPAS is silently dropped on DG2

Symptom: the first **decode** step produced `NaN` and the engine failed closed
with `{"error":"Fail-closed: router produced expert id 9999 outside [0, 256)"}`
(`9999` is the router top-k kernel's "no candidate" sentinel).

Root cause, proven with `tests/dg2_dpas_m1_oracle.sh` (runs on the A770M only,
CPU reference, Docker): **IGC does not implement DPAS for DG2 for the shapes
these kernels use.** It does not fail the build; it drops the instruction, so
`intel_sub_group_*_matrix_mad_*` returns `undef` and the kernel stores
never-written registers. Nothing in the kernels or in `kernels/dg2_block_io.h`
is involved.

### Evidence 1 - ocloc disassembly, same source, two targets

`intel_sub_group_bf16_bf16_matrix_mad_k16(short a, int8 b, acc)` (`-cl-std=CL3.0`,
`ocloc compile ... -device <dev> --format zebin` then `ocloc disasm`):

- `bmg_g21` (Xe2): `dpas.8x1 (16|M0) r10:f null:f r12:bf r3.0:bf`
- `dg2-g10-a0` (= pci 0x5690): **no `dpas` anywhere**; the kernel loads A
  (`send.ugm ... load.ugm.d16u32.a64`) and then does
  `send.dc0 (16|M0) null r4 r6:2 ... byte scattering write 32b` - it stores
  `r6:2`, which nothing ever wrote.

Same for every DG2 device string tried (`dg2-g10`, `dg2-g10-a0`, `dg2-g11`,
`dg2-g12`, `acm-g10`, `dg2`): 0 `dpas`, also with
`-cl-intel-256-GRF-per-thread`, with `-cl-std=CL2.0` and in a sub-group-8
kernel. `pvc` (Xe-HPC) and `bmg-g21` emit it. Xe-HPG hardware *does* support
FP16/BF16 DPAS - "16 XMX engines ... accessed using the new Dot Product
Accumulate Systolic (DPAS) instruction. It supports FP16, BF16, INT8, INT4 and
INT2"
([Xe-HPG whitepaper](https://cdrdv2-public.intel.com/758302/introduction-to-the-xe-hpg-architecture-white-paper.pdf))
- so this is a compiler gap, not a hardware limit.

### Evidence 2 - numbers from the A770M, expected vs got

`tests/dg2_dpas_m1_oracle.cl` (A = bf16 1.0, B = bf16 -24, so a k16 dot of ones
must be `-384.0 = 0xC3C00000` in every slot):

| case | expected | got |
|---|---|---|
| `t_m1_const` (M=1, B immediate `0xC1C0C1C0`) | `0xC3C00000` | `0x00000000` (all 16) |
| `t_m1_mem` (M=1, B loaded from memory) | `0xC3C00000` | `0x00000000` (all 16) |
| `t_m1n8_const` / `_mem` (M=1, N=8) | `0xC3C00000` | `0x00000000` (all 64) |
| `t_m8_const` / `_mem` (M=8) | `0xC3C00000` | `0x00000000` (all 128) |
| `t_m1_splat` (B splatted from a kernel arg) | `0xC3C00000` | `0x00000000` |
| `qwen4_x4_bf16_dpas_m1_sk4_n2` (engine module, 128- and 256-GRF) | `0xC488` | `0x0000`, 32/32 columns |
| `qwen4_x4_bf16_dpas_m8_sk4_n2`, `_m16_sk4_n2`, `_m8_sk16_n1` | - | 0/garbage, 256/512/128 slots |

So the "-24 trick" and every operand layout are innocent: the same values
loaded from memory behave exactly like the immediate.

### Evidence 3 - int8 DPAS is only half-computed in a 16-wide kernel

`intel_sub_group_i8_i8_matrix_mad_k32` in an `intel_reqd_sub_group_size(16)`
kernel A = B = int8 1 (k32) must give 32 in all 8 int32 slots of every lane:

```
t_i8_m8      (SG16) lane 0 slots 0..7: 32 32 32 32 0 0 0 0   -> 64/128 slots wrong
t_i8_m8_sg8  (SG8)  lane 0 slots 0..7: 32 32 32 32 32 32 32 32 -> PASS
```

and the disassembly explains it: `dpas.8x8 (8|M0)` - DG2's DPAS execution size
is at most 8, IGC emits a single SIMD8 instruction inside a SIMD16 kernel and
leaves the rest of the accumulator untouched. The float builtins do not even get
that far.

### What this means for the port

Every rotated/quantized kernel in this tree is `intel_reqd_sub_group_size(16)`
and the XMX families are built on the float DPAS builtins (529 call sites) or on
the int8 k32 DPAS (161 call sites). On DG2 with IGC
`26.05.37020.3 / libigc 2.28.4` - and already with `23.43.27642.40` from Ubuntu
24.04, so it is not a regression - none of them can be used:

- float DPAS call sites compile to nothing, so prefill *and* decode results are
  undefined (finite garbage, or `NaN` when the stale registers happen to hold a
  NaN pattern);
- int8 DPAS `k32` kernels compute only half of each lane's accumulator, so the
  XeBit3 (`bits == 3`) linears are wrong too;
- `tests/dg2_dpas_m1_oracle.sh` is the committed reproducer. `exit 0` would mean
  DPAS works on this device.

Ruled out before the cause was known (kept for the record): KV quant, the fused
router (`XE_NO_MOE_ROUTER_FUSE`), the fused GDN core (`XE_NO_GDN_FUSED_M1`),
`--dpas-m1`, `XE_NO_D1B`, `XE_NO_GDN_L2_PIPE`, `XE_NO_GDN_FUSED_W4_ACTQ`,
`XE_GDN_SSTATE`, `XE_MOE_NO_ZEX_IMPORT`, `XE_MOE_BF16_XMX=0`, 128-GRF rebuilds,
spills (the failing GEMV has zero spill), and the MoE slot cache (the canary
loads all 256 experts bit-identical).

### Fallback configuration (finite, but not correct text)

Avoiding the float-DPAS kernels is possible with existing switches:

```bash
-e XE_QWEN4_XMX_DENSE=0 -e XE_NO_MOE_DEC_FAST=1
```

That replaces the XMX GEMV with `qwen4_x4_dec_prerot_m1` and the DPAS MoE decode
with `qwen4_moe_x4_gu_silu_prerot*` / `_grp*` (zero DPAS call sites). The server
then serves `/v1/chat/completions` with a token stream and no `NaN`, but the text
is degenerate - both test prompts produce `"!!!!..."` as the first token, i.e.
the int8-DPAS XeBit3 linears still return garbage. **Do not treat this as a
working configuration**: it is useful for throughput measurements only.

## Measured throughput (fallback configuration)

`XE_SERVE_PROFILE=1`, 29-token prompt ("Say hello in one short sentence."),
`--kv-quant int8 --max-seq 8192 --moe-cache-slots auto --moe-host-gb 14
--moe-hot-profile /hp/qwen4.xeh1`, A770M, `XE_QWEN4_XMX_DENSE=0
XE_NO_MOE_DEC_FAST=1`, `max_tokens=32`, 3 consecutive requests. Token counts and
timings from the OpenAI `timings`/`usage` block; prefill/decode split from it.

| run | prompt_n | prompt_ms | prefill tok/s | decode tok/s (32 tok) |
|---|---|---|---|---|
| 1 (cold) | 29 | 701.2 | 41.4 | 19.88 |
| 2 (warm) | 29 | 647.4 | 44.8 | 19.86 |
| 3 (warm) | 29 | 641.5 | 45.2 | 19.90 |

```
[PROFILE M=29 b=0] tot=700.94ms | PLE=4.48 HC=75.41 GDN=68.75 QSA=18.30 MoE=533.70 LMH=0.30
[PROFILE M=29 b=0] tot=647.13ms | PLE=4.51 HC=73.71 GDN=64.38 QSA=18.32 MoE=485.91 LMH=0.31
[PROFILE M=29 b=0] tot=641.26ms | PLE=4.18 HC=73.61 GDN=64.24 QSA=18.29 MoE=480.65 LMH=0.28
```

MoE still dominates (75% of prefill) but the non-DPAS grouped kernels cut it from
1155 ms to ~485 ms, so prefill is 41-45 tok/s now instead of 18.5-22. The decode
step costs ~50 ms (`PLE=0.27 HC=11.5 GDN=10.3 QSA=4.1 MoE=23.5 LMH=0.3`).
These numbers describe a **numerically wrong** model on DG2 (see above); they
measure the harness, not a working port.

### Next steps to make DG2 actually compute

1. IGC bug: minimal reproducer is `tests/dg2_dpas_m1_oracle.sh`; the missing
   piece is `GenXDPAS` lowering for float DPAS on XeHPG, and the SIMD16 int8
   `dpas.8x8` needs to be split into two SIMD8 instructions. Until a fixed IGC
   ships, SG16 DPAS is covered by the FMA shim below and native kernels use
   sub-group 8.
2. Port-side alternative (implemented): emulate the six
   `intel_sub_group_*_matrix_mad_*` builtins with FMA for `XE_TARGET_DG2`
   (`kernels/dg2_dpas.h`, same shape as `kernels/dg2_block_io.h`), and/or move
   the hot linears to sub-group-8 kernels (the int8 DPAS *is* correct at
   sub-group 8, measured above; native SG8 Qwen4 kernels follow in stacked
   PRs), or route XeBit3/XeBit4 linears to the existing non-DPAS `_prerot`
   family and keep DPAS out of the DG2 pack entirely.
3. The 2-D block-IO shim, module loading, 27/27 kernels (pre-rebase), the HTTP
   server and the MoE slot cache are all fine; the native DPAS gap is closed
   for SG16 by the shim.

## Xe2 LSC 2-D block I/O (how the kernels compile at all)

DG2 has no `intel_sub_group_2d_block_read_*` (LSC 2-D block loads). The tree has
213 read sites and 195 prefetch sites in 18 modules; `ocloc` fails with
`use of undeclared identifier 'intel_sub_group_2d_block_read_...'`.

`kernels/dg2_block_io.h` emulates the API for `XE_TARGET_DG2` (and the flat
variants `__builtin_IB_subgroup_block_read_flat_*` that the big prefill kernels
call directly) following the
mapping rules of `SPV_INTEL_2d_block_io` (padded width vs subgroup size,
out-of-bounds reads zero) using per-lane loads:

| builtin family | emulation |
|---|---|
| `32b_*r16x1c` | one uint per invocation per row |
| `16b_*r16x2c` | two ushorts (one uint) per invocation per row |
| `16b_*r16x1c` | one ushort per invocation per row |
| `transform_16b_16r16x1c` | VNNI pack of two rows into one uint |
| `transpose_32b_16r8x1c` | lane = row, register = column of the transposed block |
| `*_prefetch_*` | no-op (cache hint only) |

What it took to get past IGC's `malloc(): invalid size (unsorted)` crash:

1. the helpers are `noinline` - inlining them into a whole module reproduces
   the crash,
2. kernels written directly against the Xe2 flat block-read builtins crash
   codegen on DG2 even when unused, so they are excluded for `acm_g10`
   (`xebit3`'s 256M prefill kernel and the flat-only prefill kernels in
   `hf_int4`, `qwen4_i8_tiers`, `qwen4_moe_kernels`); the remaining kernels
   cover decode and the smaller prefill tiles,
3. `#if !defined(XE_TARGET_DG2)` guards must include the kernel's
   `intel_reqd_sub_group_size` attribute line, or the attribute lands on the
   next declaration.

## Prior art worth knowing

`p3psi-boo/ucor-xe` is a DG2-targeted Level Zero/OpenCL engine (OCR model) whose
18 kernel files *all* compile for `dg2_g10` because it never uses 2-D block IO:
it keeps weights in a layout built for 1-D `intel_sub_group_block_read*` plus
SLM staging. That validates the approach here; the repository has no license, so
only the idea is reusable, not the code.

## Build and run

```bash
docker build -t xe-serve:dg2 \
  --build-arg KERNEL_DEVS=bmg_g21,bmg_g31,acm_g10 \
  --build-arg KERNEL_GATE_FREE_DEVS=acm_g10 \
  --build-arg ALLOW_MISSING_KERNELS=1 .

docker run --rm --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
  xe-serve:dg2 --list-devices
```

`--device <n>` must name the discrete Arc card; iGPUs are rejected.

XeBit3 (16.24 GiB) on one 15.11 GiB A770M, streaming cold experts and with the
host PLE table:

```bash
docker run -d --name xe --network host --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" \
  -e XE_ALLOW_KERNEL_SPILLS=1 -e XE_SERVE_L0_DEBUG=1 \
  -v /path/to/xebit3-qwen4:/model:ro -v /path/to/xebit3-ple:/ple:ro -v /path/to/hot-profile:/hp \
  -v $PWD/kernels:/kernels:ro \
  xe-serve:dg2 serve --model /model --kernels /kernels --device 0 \
  --ngram-table /ple/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile /hp/qwen4.xeh1 \
  --kv-quant int8 --max-seq 8192 --no-vision --port 8000
```

`--device 0` must be the discrete card - the log line
`[L0] Device 0: ... (pci=0x5690, ... arch=acm_g10 ...)` confirms it. Do not run
another GPU client (llama.cpp/ollama) at the same time.

The FMA DPAS shim is active by default for `acm_g10`. Add
`-e XE_QWEN4_XMX_DENSE=0 -e XE_NO_MOE_DEC_FAST=1` only to reproduce the
pre-shim fallback measurements above.

## DPAS oracle

```bash
tests/dg2_dpas_m1_oracle.sh      # A770M only, Docker, exit 0 = DPAS works
```

It compiles the probes and a real `qwen4_ops.cl` module for `dg2-g10-a0` inside
the image, dispatches on the discrete card (pci 0x5690, refuses anything else)
and compares plain DPAS k16 (B from an immediate and from memory), the engine's
`qwen4_x4_bf16_dpas_m1/m8/m16` GEMV kernels against a CPU model of the XeBit4
packing, and the int8 `k32` DPAS at sub-group 16 and 8.

## FMA emulation shim for DPAS

`kernels/dg2_dpas.h` replaces the Xe2 SG16 DPAS builtins used by the engine
with explicit FMA/multiply-add loops over the 16 sub-group lanes. It is active
only under `XE_TARGET_DG2` and is included by all 14 kernel sources that call
`intel_sub_group_*_matrix_mad_*`; the `bmg_g21` / `bmg_g31` builds are
unchanged. Covered overloads:

- bf16 and fp16 `matrix_mad_k16`: M=1 (`short`/`float`), M=4
  (`short4`/`float4`), M=8 (`short8`/`float8`), N=16, K=16.
- int8 `matrix_mad_k32`: M=8 (`short8`/`int8`/`int8`), N=16, K=32.

SG16 layout (lane c = output column c, 16 lanes cover K):
- bf16/fp16: A lane l component m is `A[row m, k=l]`; B lane c word w
  low/high 16-bit is `B[k=2w, c]`, `B[k=2w+1, c]`; result component m is row m.
- int8: A lane l short component m low/high byte is `A[row m, k=2l]`,
  `A[row m, k=2l+1]`; B lane c word w byte j is `B[k=4w+j, c]`; result word m
  is row m.

The helpers are `noinline` and keep their 16-iteration outer loop at
`opencl_unroll_hint(1)`: IGC 2.28.4 miscompiles constant-lane
`sub_group_broadcast` when the loop is unrolled and scalarized, yielding wrong
byte extraction. With the loop kept rolled, the emulation matches the full
matrix product exactly for integer data and within fp32 tolerance for random
bf16/fp16 bit patterns.

`tests/dg2_dpas_shim_oracle.sh` is the numeric oracle (A770M pci 0x5690,
Docker). Every case compares the GPU output with a CPU GEMM model in the SG16
layout above; both exact-integer and random-bit passes are PASS for bf16/fp16
M=1/4/8 and int8 M=8 (0/16, 0/64, 0/128, 0/128 slots wrong).

All 27 kernel modules of the pre-v0.15.0 tree built for `bmg_g21`, `bmg_g31`
and `acm_g10` (6m50s in the ocloc container, 0 `[SKIP]`; Xe2 0-spill gates
still pass, DG2 spill gate relaxed). The current 30-module status is in the
upstream sync section below. On the A770M with the shim enabled, default flags
(no `XE_QWEN4_XMX_DENSE=0`, no `XE_NO_MOE_DEC_FAST`), prompt "Say hello in one
short sentence.", `max_tokens=32`, `--kv-quant int8 --max-seq 8192
--moe-cache-slots auto --moe-host-gb 14`:

| run | prompt_ms | prefill tok/s | decode tok/s | output |
|---|---|---|---|---|
| 1 (cold) | 1718.0 | 16.88 | 13.58 (23 tok) | "Hello! It's great to meet you." |
| 2 (warm) | 738.7 | 39.26 | 15.67 (23 tok) | same |
| 3 (warm) | 731.4 | 39.65 | 15.61 (23 tok) | same |

Prefix-cache state: all three runs report `cache_n=0`; run 1 pays the
cold expert/L2 load. Warm prefill profile `[PROFILE M=29 b=0] tot=731.12ms |
PLE=9.20 HC=217.37 GDN=72.38 QSA=23.74 MoE=406.03 LMH=2.41`.

The numeric result is coherent, but the long-prompt `DEVICE_LOST` is NOT fixed
by this shim: a 2556-character prompt still fails in 15 s with
`Level Zero error 0x70000001 in sync` and poisons the context (`0x70000003` in
`memset_zero` on the next short request).

## Upstream v0.15.0 sync (issue #65)

`upstream/main` (`47007b7`, v0.15.0) is merged into `dg2`, preserving the DG2
target/refusals, T1 SG8 XeBit3 dense kernels, existing oracles, and the FMA
shim for non-ported kernels. The fork now builds 30 modules (new upstream
modules: `qwen4_exl3`, `qwen4_exl3_decode128`, `exl3_dense_prefill_l2`).

Changes needed for the new sources:

- `kernels/dg2_dpas.h` also covers the new M=2 16-bit overload
  (`short2`/`float2`) and the int8 x uint8 k32 overload
  (`intel_sub_group_i8_u8_matrix_mad_k32`).
- `kernels/dg2_block_io.h` adds the flat `u16_m8k16v2`, `u16_m16k16v2` and
  `u32_m4k16v1` shims. The `u16_m{R}k16v2` layout matches the Xe2 builtin's
  block-major mapping (`out[r]` = row `y+r`, column `x+lane`; `out[R+r]` = row
  `y+r`, column `x+16+lane`, width/pitch as max byte offsets), as used by the
  new W8G32 HC and `qwen4_gdn_conv_wy_prep_c64` kernels.
- New modules/sources include both DG2 headers with declarations guarded by
  `#if !defined(XE_TARGET_DG2)` around full kernel declarations (including the
  `intel_reqd_sub_group_size` attribute): `qwen4_exl3.cl`,
  `exl3_dense_prefill_l2.cl`, `qwen4_loop.cl`, `inkling2_dspark.cl`.
- Four new 96 KiB-SLM Gemma-4 D=512 kernels (see above) and six 66560 B-SLM
  EXL3 t512 kernels are excluded from `acm_g10`; Xe2 builds are unchanged.

Build (`KERNEL_DEVS=bmg_g21,bmg_g31,acm_g10 KERNEL_GATE_FREE_DEVS=acm_g10
ALLOW_MISSING_KERNELS=1 bash kernels/build_all.sh`): **30/30 modules, 0
`[SKIP]`**, all 60 `bmg_g21`/`bmg_g31` strict passes green with 0 spills. On
`acm_g10`, expected relaxed-gate warnings: `xe2_ops` 63/67, `hf_int4_kernels`
74/75, `qwen4_kv_manifold` 26/27, `qwen4_moe_kernels` 87/89,
`qwen4_i8_tiers` 42/48, `qwen4_exl3` 112/118 (kernel counts reduced only by
the documented guards). All 30 `acm_g10` modules have max SLM <= 65536 B.
Disassembly of `xebit3_kernels_acm_g10.bin` still shows native `dpas.8x8 (8|M0)`
in all 10 dense SG8 kernels (counts 5/9/17/33/33/33/33 per bucket, 0 in SIMT
decode). The four DG2 oracles pass: block IO 32/32, XeHP SG8 5/5, FMA shim
14/14, XeBit3 dense 22/22.

Qwen4 XeBit3 on the A770M (same flags, fresh hot profile, prompt "Say hello in
one short sentence.", `max_tokens=32`): main enables the new `hc=int8_g32` path
(`Qwen4: hc=8g32`), still coherent:

| run | prompt_ms | prefill tok/s | decode tok/s (23 tok) | output |
|---|---|---|---|---|
| 1 (cold) | 1397.7 | 20.75 | 13.87 | "Hello! It's great to meet you." |
| 2 (warm) | 682.9 | 42.47 | 15.66 | same |
| 3 (warm) | 684.9 | 42.35 | 15.64 | same |

Warm profile: `[PROFILE M=29 b=0] tot=682.65ms | PLE=9.93 HC=169.91 GDN=70.77
QSA=23.86 MoE=405.81 LMH=2.37` (run 3: `684.60ms | PLE=9.97 HC=169.88
GDN=70.72 QSA=23.80 MoE=407.85 LMH=2.39`). Warm prefill is faster than the T1
baseline (39.4 tok/s) and decode matches (~15.6 tok/s); the gain is from main's
W8G32 HC path plus serving optimizations.

## T4 (#67): native SG8 W8G32 Hyper-Connection prefill/decode

`kernels/dg2_hc_sg8.h` (included from `qwen4_i8_tiers.cl` only for
`XE_TARGET_DG2`, after `#undef`ing the SG16 shim macros) replaces the seven
active `hc=8g32` SG16 HC kernels with SG8 native-DPAS bodies under the same
names; Xe2 builds keep the original SG16 kernels (48-kernel gate unchanged).

- `qwen4_hc_down_w8g32_pre_s16`: grid `(N/16, ceil(M/8))`, local 128 =
  8 K-splits x 2 N-halves; 32 KiB SLM stages the 8-row A tile cooperatively
  (8 streams x 8 rows x 256 BF16) per chunk; packed SG8 weights
  `[N/8, K/32, 8, 8]` (see `i8_pack_vnni_sg8`) are read with one SG8
  `intel_sub_group_block_read8` per K32 block. Works for all M on DG2, so the
  old shimmed 64M/256N prefill branches are not used there.
- `qwen4_hc_up_w8g32_pre_v3`: grid `(H/32, ceil(M/32))`, local 128 =
  4 streams x 4 H-blocks of 8; 32 KiB A staging + 16 KiB sigmoid exchange;
  SG8 packed weights; K_lr 256/320.
- Decode/verify `down_w8g32_dec_sk4` (+ `_m16`) and
  `up_w8g32_dec_fast_sk4_m1/m8/m16`: grid/local unchanged (`4*N/16`, local
  128; `H/32`, local 128) with 16 SG8 per WG. M=1 (`down_w8g32_dec_sk4` M==1
  branch and `up_w8g32_dec_fast_sk4_m1`) uses scalar `dpas.8x1` with no
  zero-padded rows and a 2-deep W8 weight-tile double buffer; its per-lane
  K16 accumulation chain matches row 0 of `dpas.8x8`, so M=1/8/16 rows remain
  bit-identical. FWHT-128 `rot_out` is done in SG8.
- On `acm_g10` all seven SG8 HC kernels report `spillMemSize=0
  privateMemSize=0`; the M=1 decode paths emit `dpas.8x1 (8|M0)` and the
  M>1 paths keep `dpas.8x8 (8|M0)` (the shared down kernel carries both
  branches). Xe2 builds keep the SG16 kernels unchanged.

Oracle: `tests/dg2_hc_dpas_oracle.sh` (`tests/dg2_hc_dpas_oracle_host.cpp`,
`tests/Dockerfile.hc_dpas`) builds the 128-GRF `acm_g10` module and checks
prefill M=29 down/up and decode chains M=1/8/16 against a CPU W8G32 model,
plus bit-exact M-invariance of row 0 (all PASS on the A770M, 0 spills).
The script exposes only the dGPU render node (`pci 0x5690`).

A770M XeBit3, flags `--kv-quant int8 --max-seq 8192 --moe-cache-slots auto
--moe-host-gb 14 --no-vision`, 29-token prompt "Say hello in one short
sentence.", `max_tokens=32`, same hot profile: warm prefill **138.2 t/s**
(209.9 ms, was 78.9 t/s / 367 ms under `XE_SERVE_PROFILE=1` baseline) and
decode **18.87 t/s** (was 16.44 t/s); output unchanged
`"Hello! It's great to meet you."`. `[PROFILE M=29]` HC phase dropped from
**169.9-178.4 ms to 34.4-34.9 ms** (`tot` 367 -> 229 ms); isolated
immediate-list GPU times (80 mixes) are ~0.10 ms down + ~0.07 ms up +
~0.05 ms combine (~18 ms total). A 1631-token prompt prefills at 148 t/s.

## T5 (#68): native SG8 QSA/GDN and XeBit4 W4A8 prefill

`kernels/dg2_qsa_gdn_sg8.h` holds five DG2 SG8 native-DPAS replacements
(`dpas.8x8 (8|M0)`, no 2D block-I/O / flat-LSC builtins, 256 GRF, 0 spill):

- `qwen4_qsa_xmx_prefill_v2_i8`: INT8-KV QSA prompt attention, grid
  `(ceil(M/8), Hkv)`, local 256 = 32 SG8 (8 GQA heads x 4 D-quarters),
  49344 B SLM; dense and indexer-union sparse, including the non-contiguous
  sparse-tail row fix.
- `qwen4_qsa_indexer_score_xmx_bf16_nb4`: prefill indexer scores, grid
  `(ceil(score_stride/256), ceil(M/8))`, local 64 = 8 SG8, 0 B SLM; host
  geometry on `acm_g10` uses 8 queries / 64 threads (Xe2 keeps 16 / 128).
- `qwen4_gdn_wy_prep_c64`: block-8 exact-FP32 WY prep, local 64 = 8 SG8,
  51744 B SLM; host launches local 64 on `acm_g10` (both paths).
- `qwen4_gdn_wy_recur_c64` and `_bf16s`: WY recurrence for FP32/BF16 state,
  local 128 = 16 SG8, 12288 B SLM; host disables fused `conv_wy_prep` and
  the old flat-LSC v2 recurrence on DG2.

`kernels/dg2_hf_dpas_sg8.h` holds `hf_dpas_m32_sk4`: the XeBit4 dense W4A8
prompt GEMM (32M x 32N, K_SPLIT=4, 16 SG8 = local 128, 16 KiB SLM) with the
same signature/grid/local as the SG16 shim kernel and native SG8 int8 DPAS
(k32), 0 spill. It was the largest hidden cost inside the GDN/QSA prompt
phases (160 launches per M=29 prefill, ~105 ms before the port).

Both headers are compiled in a dedicated `kernels/qwen4_dg2_sg8.cl` module
(6 kernels, `qwen4_dg2_sg8_acm_g10.bin`, built only for `acm_g10` and loaded
only when `Qwen4Engine` detects `acm_g10`). IGC marks every kernel in a
module containing native DPAS `require_disable_eufusion: true`; putting the
new kernels in `qwen4_ops` slowed the untouched SG16 decode kernel
`qwen4_x4_bf16_dpas_m1_sk4_n2` from 10.3 to 14.7 ms and cut decode ~7%.
Keeping `qwen4_ops` and `hf_int4_kernels` at their pre-T5 binaries preserves
EU fusion for decode; the old SG16/v2 kernels remain in `qwen4_ops` for Xe2
and are not dispatched on DG2. `install.sh` lists the new module as optional
so Xe2 installs keep the 30-module pack; Xe2 kernel builds and 0-spill gates
are unchanged.

Oracle: `tests/dg2_qsa_gdn_oracle.sh` (`tests/dg2_qsa_gdn_oracle_host.cpp`,
`tests/Dockerfile.qsa_gdn`) compiles `qwen4_dg2_sg8.cl` for `acm_g10` and
compares all six kernels with CPU models: QSA dense M=29, sparse tail-only
M=8 non-contiguous, sparse union+tail M=16; indexer nb4 M=29 stride 512; GDN
WY prep M=96 partial chunk; WY recur FP32/BF16 state M=96; W4A8
`hf_dpas_m32_sk4` M=29 N=37 K=128. Result: PASS (0 failures), all six
kernels `spill=0 private=0`, maxSG=8 reqSG=8, SLM 49344 / 0 / 51744 / 12288 /
12288 / 16384 B; `dpas.8x8` native and no 2D block-IO.

Build with `KERNEL_DEVS=bmg_g21,bmg_g31,acm_g10
KERNEL_GATE_FREE_DEVS=acm_g10 ALLOW_MISSING_KERNELS=1 bash
kernels/build_all.sh`: 31 modules built (30 existing + DG2-only
`qwen4_dg2_sg8`), Xe2 `bmg_g21`/`bmg_g31` strict 0-spill gates unchanged.
`qwen4_dg2_sg8` on `acm_g10` is 6/6 kernels with 0 spills; restored
`qwen4_ops` is 150/150 (18 legacy spill warnings under the relaxed DG2 gate)
and `hf_int4_kernels` 74/74 checked (14 legacy spills, same relaxed gate).

A770M XeBit3, flags `--kv-quant int8 --max-seq 8192 --moe-cache-slots auto
--moe-host-gb 14 --no-vision`, 29-token prompt "Say hello in one short
sentence.", `max_tokens=32`, hot profile. Baseline is T4 commit `5db9ee9`
rebuilt, same flags and prompt.

| run | baseline prompt_ms / t/s | T5 prompt_ms / t/s | baseline decode t/s | T5 decode t/s |
|---|---|---|---|---|
| 1 (cold) | 559.3 / 51.85 | 491.4 / 59.01 | 16.36 | 16.87 |
| 2 (warm) | 210.6 / 137.69 | 172.4 / 168.23 | 18.83 | 18.86 |
| 3 (warm) | 218.3 / 132.82 | 163.1 / 177.76 | 18.85 | 18.78 |

A fourth warm run measured 160.8 ms / 180.38 t/s prefill and 18.81 t/s
decode. Output unchanged `"Hello! It's great to meet you."`. Warm prefill
rises from 133-138 to 168-180 t/s; decode is at parity (18.78-18.86 vs
18.83-18.85 t/s, cold 16.87 vs 16.36 t/s). The untouched M=1 decode kernel
breakdown is identical; the EU-fusion isolation restores
`qwen4_x4_bf16_dpas_m1_sk4_n2` from 14.7 to 10.6 ms in TS profile.

Warm `[PROFILE M=29]` baseline: `tot=228.02ms | PLE=9.53 HC=34.96 GDN=71.34
QSA=23.28 MoE=84.68 LMH=4.22`. T5: `tot=184.50ms | PLE=9.32 HC=36.06
GDN=42.71 QSA=14.78 MoE=77.41 LMH=4.22` (GDN -40%, QSA -37%). TS kernel
times: `hf_dpas_m32_sk4` x160 104.746 -> 53.955 ms;
`qwen4_qsa_xmx_prefill_v2_i8` x10 1.015 ms; `qwen4_gdn_step_pipelined_f32`
x30 2.310 ms. `python3 tests/test_kernel_manifest.py` passes (29 required +
2 optional modules, 482 gated lookups).

Long-prompt spot-check on the same server (promptclient token arrays):
M=718 cold 4657.5 ms / 154.16 t/s, warm 4171.3 ms / 172.13 t/s, decode 8 tok
18.49 t/s; M=1631 live-prefix (725 cached, 906 new tokens) 4726.7 ms /
191.68 t/s, full miss 1631 tokens 8619.6 ms / 189.22 t/s, decode 18.23 t/s.
No `DEVICE_LOST`/Level Zero errors; a post-check short chat completion still
returns `"Hello! It's great to meet you."`.

## T8b (#83): Qwen4-35B-A3B-Dflash2 speculative decode

Installed third-party drafter (Apache-2.0):
`RadixArk/Qwen4-35B-A3B-Dflash2` @ `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`
(81 BF16 tensors, 5 layers, H=2048/I=6144, Hq=16/Hkv=2/head_dim=128,
window=2048, block_size=8, taps [19,23,27,31,35]; config/safetensors SHA-256
match `src/addons.hpp`). Flags: `--dflash <dir> --dflash-k 1..7` (default 7;
`--dflash` and `--mtp-k > 0` are mutually exclusive; main auto-disables MTP).
On DG2 the default path is INT8 fast projections + SG8 BF16 block attention +
CompactInt8 head (65536 fixed ids + 4096 ring, `head_v=69632`).

`kernels/qwen4_dflash2.cl` hot DG2 kernels use native Xe-HPG SG8 DPAS
(`intel_reqd_sub_group_size(8)`, no 2-D block IO, no FMA shim):

- `q4df_block_attn_xmx_bf16`: 32 SG8 per 256-thread WG, 4 SG per query head
  (32 dims each), QK partials in `x_slm` 16 KiB, K/V staging 4+4 KiB (SLM
  24576 B), split-KV layout unchanged, B <= 8.
- `q4df_i8_dpas_m8_{nosplit,ks8,ks16}` and `m16_*`: each SG owns 8 output
  columns; exact int32 sums + same FP32 scale/RNE BF16 as Xe2.
- `q4df_i8_lm_head_inplace_m8/_m16`: SG8 int8 k32 block-table head (target and
  copied blocks, exact FP32 logits).
- Xe2-only optional paths fail closed on DG2: `q4df_block_attn_xmx_m16_*`
  (4/38 still shimmed/spilled, never loaded), `dflash_xmx` W4/fused/small-XMX,
  XeDraft, `XE_DF_B16` / block_size > 8, `XE_DF_KV_INT8`.
- `acm_g10` build: `qwen4_dflash2` 0 spill on all hot kernels (only 4 optional
  m16 block-attn kernels spill), `qwen4_dflash2_decode128` 24/24 checked
  kernels 0 spill. Disasm `dpas.8x8 (8|M0)` counts: block-attn 10, m8
  nosplit/ks8/ks16 2/4/4, m16 nosplit/ks8/ks16 3/6/6, lm_head m8/m16 2/4.
  Full build on `1a39a0e` + T8b: 31/31 modules (0 `[SKIP]`), Xe2 strict gates
  and T5 `qwen4_dg2_sg8` 6/6 untouched.

Oracle: `tests/dg2_dflash_dpas_oracle.sh` (26/26 PASS on A770M: 14 INT8
projection cases, 6 block-table head cases, 6 block-attention cases with
split-KV merge and CPU reference; max abs diff <= 4.3e-4). The script exposes
only the discrete `0x5690` render node. Benchmark:
`tests/bench_qwen4_dg2_spec.py` (fresh CLI process, `--chat`, greedy,
`XE_DFLASH_ADAPTIVE_K=0`, 3 repeats; all runs `ndiff = 0` vs plain and across
repeats; output matches plain token-for-token).

A770M, flags `--kv-quant int8 --max-seq 8192 --moe-cache-slots auto
--moe-host-gb 14 --no-vision`, 29-token chat prompt "Say hello in one short
sentence.", `max_tokens=32`, median of 3 fresh-process CLI runs (cold MoE
expert H2D in prefill; `XE_ALLOW_KERNEL_SPILLS=1` still needed for legacy
non-DFlash kernels):

| ctx tokens | arm | prefill t/s | decode t/s | accept | draft/verify ms | ndiff |
|---|---|---|---|---|---|---|
| 29 | plain | 30.0 | 16.35 | - | - | 0 |
| 29 | MTP K=3 | 29.5 | 14.16 | 25.0% | 8.1 / 103.9 | 0 |
| 29 | DFlash K=1 | 29.6 | 17.31 | 91.7% | 3.9 / 99.4 | 0 |
| 29 | **DFlash K=3** | 29.7 | **21.46** | 66.7% | 4.3 / 121.0 | 0 |
| 29 | DFlash K=7 | 29.6 | 18.26 | 34.7% | 4.7 / 164.4 | 0 |
| 485 | plain | 92.5 | 17.24 | - | - | 0 |
| 485 | MTP K=3 | 88.8 | 20.67 | 48.6% | 7.9 / 88.7 | 0 |
| 485 | DFlash K=1 | 92.5 | 17.77 | 82.4% | 4.0 / 93.6 | 0 |
| 485 | **DFlash K=3** | 92.6 | **24.57** | 64.5% | 4.2 / 103.9 | 0 |
| 485 | DFlash K=7 | 92.6 | 13.28 | 41.5% | 4.2 / 241.7 | 0 |
| 1849 | plain | 186.6 | 17.13 | - | - | 0 |
| 1849 | MTP K=3 | 176.8 | 18.16 | 36.6% | 8.1 / 89.2 | 0 |
| 1849 | DFlash K=1 | 166.8 | 17.41 | 87.5% | 3.8 / 91.2 | 0 |
| 1849 | **DFlash K=3** | 166.7 | **25.00** | 72.4% | 4.3 / 110.1 | 0 |
| 1849 | DFlash K=7 | 166.6 | 14.78 | 50.0% | 4.9 / 281.7 | 0 |

No `DEVICE_LOST` at ~2K context; server smoke (`serve --dflash --dflash-k 3`)
returned `"Hello! It's great to meet you."` (23 completion tokens, 21.5 tok/s
reported) and `spec_drafted=24 spec_accepted=16`.

VRAM: `[mem-summary]` reports drafter **0.67 GiB** actual allocation; main
reserves 1.24 GiB (`safetensors + 512 MiB`) before MoE-cache sizing. DFlash
auto-disables MTP weights, so base target VRAM is 1.92 GiB vs 2.33 GiB for
plain (`mtp=yes`), `moe-cache` 6.56 GiB (5461 slots), kv-pool 5.45 GiB
(`int8@8192`), scratch 0.30 GiB, reserve 0.50 GiB, total 15.11 GiB.
`XE_DFLASH_HOST_SEL=1` moves ~254 MiB selector codebooks to host if needed.

T8 memory idea resident path (plain, `--no-mtp --no-vision --no-kv-unified
--vram-reserve-mb 512 --prefill-chunk 512`, 3 fresh runs): all 256 experts fit
(`12.30 GiB of 12.64 GiB free: stock resident path, graph replay on`), prefill
**141.8-142.3 t/s** (29 tokens, 204 ms), decode **30.1-30.3 t/s**; mem-summary
weights 1.63 / resident moe 0 / kv 0.08 / scratch 12.51 / reserve 0.50 =
14.72 GiB. Adding `--dflash --dflash-k 3` to that config does not fit all
experts (free before cache 11.40 GiB < 12.30 GiB), falls back to 5461 cache
slots and gives 33.1 t/s prefill / 22.75 t/s decode. For T8 recommend the
resident `--no-kv-unified` config for plain decode (30 t/s); DFlash K=3 is the
best speculative arm on the default streaming-cache config (21.5-25.0 t/s vs
16.4-17.2 plain).

## T8c (#87): grouped M=2..8 XeBit3 routed-MoE verify

- Adds two DG2-only SG8 kernels under `#if defined(XE_TARGET_DG2)` in
  `kernels/qwen4_moe_kernels.cl`:
  `qwen4_moe_x3_gu_silu_bf16_xmx_grp_routed` and
  `qwen4_moe_x3_down_bf16_xmx_grp_routed`. Host grouping/group-table layout
  and kernel names follow `SergiioB/xe-serve#145` (Apache-2.0); the kernel
  bodies are native SG8 `dpas.8x8` rewrites with coalesced 1-D loads (no SG16
  short/short8 DPAS, no 2D block I/O). T2c arcint row-set (int8 activation
  quantization + route tiles) was evaluated and is not used for M<=8 because
  it changes the arithmetic order and needs extra activation/route buffers,
  breaking bitwise M-invariance with the M=1 bf16 DPAS decode path. The T2c
  adapted files are Apache-2.0 (marfrit/arcint); no arcint kernel code is
  copied into xe-serve for this task.
- Host dispatch in `src/qwen4_model.cpp`: `routed_grp_x3` for XeBit3
  `M=2..8`, `top_k=8`, `gs=64`, fast SG8 kernels present, using
  `try_get_kernel` fallbacks. It reuses `qwen4_moe_group_m8` /
  `qwen4_router_gemv_topk8_group_m8` and the `[3*64]` group table. It is
  disabled by `XE_NO_MOE_DEC_FAST=1` / `XE_MOE_GRP_VERIFY=0`; M=1 and older
  kernel packs keep the existing per-pair path; `--moe-cache-slots` group
  tables are rebuilt over slot ids as before. The group table stores one
  top-k slot nibble per token per unique expert, matching distinct router
  top-k experts per token.
- Grid/local match PR #145: gate+up `(ceil(I/16), P, 1)` local 128
  (16 SG8: 4 K-split x 2 up x 2 column halves), down `(ceil(N/16), 1, 1)`
  local 256 (32 SG8: 16 task slots x 2 column halves). Per-expert K order and
  epilogue reduction match `qwen4_moe_x3_gu_silu_prerot_fast` /
  `qwen4_moe_x3_down_red_prerot_fast`, so grouped M=2..8 rows are bit-identical
  with M=1 serial rows.
- Xe2 targets are unchanged (no new Xe2 kernels; 89-kernel gate unchanged,
  bmg_g21/bmg_g31 strict 0-spill gates green). On `acm_g10`
  `qwen4_moe_kernels` is also 89 now (the two Xe2-only W4A8 flat-LSC tile
  kernels are excluded, and the two grouped kernels are added). Full ocloc
  build for `bmg_g21,bmg_g31,acm_g10`: **31/31 modules, 0 `[SKIP]`**;
  `qwen4_dg2_sg8` 6/6 and T5/T8b modules unchanged; single 89-kernel counts on
  both `qwen4_moe_kernels` and `qwen4_moe_kernels_decode128` for all targets
  (relaxed gate on acm_g10). Both new kernels in the 256-GRF and 128-GRF
  modules have `grf=256/128`, `reqSubGroup=8`, `has_dpas=true`, no spill or
  private memory fields (0/0), `slm=4096/8192 B`, and disassembly
  `dpas.8x8 (8|M0)` (17 static instructions each, 0 other dpas forms).
  Existing acm_g10 relaxed-gate spills remain legacy only: `qwen4_moe_kernels`
  13/89 (worst 22720 B) and `_decode128` 29/71 checked (worst 11264 B).
- Oracle: `tests/dg2_moe_dpas_oracle.sh` / `tests/Dockerfile.moe_dpas`
  compile the 256-GRF module and the 128-GRF decode module and run
  `tests/dg2_moe_dpas_oracle_host.cpp` on the A770M (only dGPU render node
  exposed). **28/28 cases PASS** on pci `0x5690`; grouped gate+up and
  down+reduce M=2/5/8 match the M=1 fast per-pair kernels with **bitdiff=0**
  and CPU references on both modules; `qwen4_moe_group_m8` table check
  `groups_bad=0`. The oracle generates distinct top-k experts per token (the
  router contract the bitmask/nibble group table represents), with repeated
  experts across tokens to exercise grouping.
- A770M real verify A/B, flags `--kv-quant int8 --max-seq 8192
  --moe-cache-slots auto --moe-host-gb 14 --no-vision`, `XE_DFLASH_ADAPTIVE_K=0`,
  29-token chat prompt `"Say hello in one short sentence."`, `max_tokens=32`,
  median of 3 fresh-process CLI runs (cold MoE expert H2D in prefill).
  `on` = default grouped, `off` = `XE_MOE_GRP_VERIFY=0`, `fb` = 1-run
  `XE_NO_MOE_DEC_FAST=1` reference. All runs (36 on + 36 off + 12 fb) had
  **ndiff=0** vs plain and across repeats/variants; output text matched
  `"Hello! It's great to meet you."`. TS profile confirmed the grouped
  kernels launch for MTP/DFlash verify (40 launches each per verify step) on
  the `--moe-cache-slots` slot-id path (`slots=5461`).

| ctx | arm | prefill t/s on/off/fb | decode t/s on/off/fb | verify ms on/off/fb | accept on |
|---|---|---|---|---|---|
| 29 | plain | 29.3 / 28.9 / 28.7 | 16.33 / 15.92 / 14.59 | - | - |
| 29 | MTP K=3 | 29.1 / 29.1 / 28.7 | 13.93 / 13.17 / 13.29 | 105.9 / 112.8 / 111.2 | 25.0% |
| 29 | DFlash K=3 | 29.6 / 28.9 / 29.1 | 20.27 / 20.54 / 20.37 | 128.4 / 126.7 / 127.7 | 66.7% |
| 29 | DFlash K=7 | 28.8 / 29.1 / 29.1 | 17.37 / 17.31 / 16.85 | 173.2 / 173.7 / 178.6 | 34.7% |
| 485 | plain | 86.9 / 88.0 / 87.9 | 16.54 / 17.01 / 16.01 | - | - |
| 485 | MTP K=3 | 84.0 / 84.6 / 84.5 | 19.06 / 20.57 / 19.40 | 97.6 / 89.1 / 95.1 | 48.6% |
| 485 | DFlash K=3 | 88.1 / 88.3 / 88.3 | 25.03 / 26.65 / 25.61 | 112.4 / 105.0 / 109.8 | 75.0% |
| 485 | DFlash K=7 | 87.7 / 88.2 / 88.4 | 12.92 / 12.85 / 14.40 | 249.4 / 250.7 / 249.9 | 41.5% |
| 1849 | plain | 173.9 / 173.7 / 173.7 | 17.05 / 17.06 / 16.03 | - | - |
| 1849 | MTP K=3 | 164.6 / 164.3 / 164.7 | 17.68 / 18.18 / 16.93 | 98.7 / 95.5 / 96.2 | 42.1% |
| 1849 | DFlash K=3 | 153.9 / 154.0 / 153.8 | 26.89 / 27.37 / 26.50 | 114.3 / 112.1 / 116.2 | 84.6% |
| 1849 | DFlash K=7 | 154.0 / 154.0 / 153.9 | 14.91 / 14.84 / 16.61 | 280.9 / 281.8 / 293.0 | 50.0% |

  Grouped verify is broadly neutral on this 256-expert workload: slightly
  faster on MTP K=3 at ctx29 (-6% verify), ~2-6% verify slowdown on some
  ctx485/1849 speculative cells, and flat at DFlash K=7; unique-expert share
  is already high for P<=64 and the native SG8 DPAS tiles compute 8 rows per
  unique expert. M=1 plain decode is unchanged; all switches fall back
  cleanly with bit-identical tokens.

- Profile on the warm path (`XE_SERVE_PROFILE=1`): plain server run 2/3
  `[PROFILE M=29] tot=185.19/183.67ms | PLE=9.87/9.35 HC=35.69/34.39
  GDN=42.69/42.79 QSA=15.06/14.90 MoE=77.64/78.00 LMH=4.23/4.24`, matching
  T5 `tot=184.50ms, MoE=77.41`. Verify `[PROFILE M=4]` with DFlash K=3
  `tot=118.6-159.1ms | HC~22.2 GDN~29.6 QSA~9.6 MoE=48.0-88.8 LMH~8.6`
  (grouped on) vs `tot=118.4-160.1ms MoE=48.5-89.2` (off); the first step
  includes cache fill. Warm plain server without profile: run 1 cold
  988.8ms/29.33 t/s, runs 2/3 warm 160.3/161.8ms = **180.96/179.29 t/s
  prefill**, decode **18.85/18.83 t/s**, text correct — not regressed vs T5
  (168-180 t/s, decode 18.78-18.86 t/s). DFlash server smoke
  `serve --dflash --dflash-k 3`: warm prefill 179.54 t/s, decode 28.19 t/s,
  `spec_drafted=24 spec_accepted=16`, text `"Hello! It's great to meet you."`.
- Long-prompt safety: ctx 718 fresh CLI plain/MTP K=3/DFlash K=3 =
  prefill 113.5/110.4/114.6 t/s, decode 16.98/20.82/27.92 t/s, ndiff=0; ctx
  1849 covered in the table above; no `DEVICE_LOST` or Level Zero errors in
  any of the 84 benchmark runs (72 grouped on/off + 12 fallback); throwaway
  containers removed and llama stack restored healthy.

## T6 (#69): native SG8 LM head, PLE prefill and shared-dense XeBit4

Two DG2-only headers (`kernels/dg2_lmh_sg8.h`, `kernels/dg2_sg8_ops.h`) replace
the SG16 FMA-shimmed LM head / PLE / dense kernels on `acm_g10` with native
Xe-HPG SG8 DPAS bodies. Both `#undef` the SG16 shim macros (`dg2_dpas.h`)
before calling the SG8 overloads; Xe2 builds keep their original kernels and
strict 0-spill/count gates unchanged.

- **W8A16 LM head** (`qwen4_i8_lm_head_row_w8a16` in `qwen4_i8_tiers.cl`,
  `qwen4_ms_lm_head_row_w8a16` in `qwen4_multislot.cl`): same names/ABI,
  existing VNNI `[V/16][H/32][8][16]` layout (no reload, no extra VRAM, DFlash
  compact-head compatible). `qwen4_i8_lm_head_row_w8a16` M=1 uses `dpas.8x1`
  and M=2..8 `dpas.8x8` (DPAS A loaded directly from BF16 rows).
  `qwen4_ms_lm_head_row_w8a16` consumes packed A from `qwen4_bf16_pack_sg8`
  and covers 32 rows per y block (grid `ceil(V/128) x ceil(M/32)`, local 128);
  weights are read once per 32 rows instead of per 8. Fused WG max/argmax
  contract is unchanged. The host packs `h_final` only on DG2 (`M>8`); Xe2
  keeps the SG16 kernel and grid.
  - `--bf16-head` M>8: `lm_head_bf16_xmx_f32_sg8` (packed A, row-major BF16
    W, FP32+softcap, 32-row tiles); M<=8 stays `lm_head_bf16_gemv_softcap`.
  - Legacy `XE_LEGACY_W8A8_LMH=1`: `qwen4_lm_head_i8_vnni_dpas_sg8` replaces
    the SG16 shim with one SG8 launch per <=32 rows (same row-major `actq8`
    output, grid `ceil(V/128) x ceil(M/32)` local 128).
- **PLE / BF16 prefill** (`launch_bf16_linear`, M>8, K%32==0):
  `qwen4_bf16_pack_sg8` packs BF16 `[M,H]` to
  `[ceil(M/64)*8][H/16][8 rows][8 lanes] u32` (64-row padded, zero-filled), then
  `qwen4_bf16_gemm_sg8_t32` (M<=32) or `_t64` runs native SG8 `dpas.8x8` with
  row-major W loaded as two 32B `vload8` per K32 and one `block_read8` A load
  per row-block/k16. Grid `ceil(N/128) x ceil(M/{32,64})`, local 128. Long
  chunks are sliced to 512 rows to bound the packed-A staging buffer
  (`align64(min(M,512)) * max_lin_k * 2` bytes). All lanes of a subgroup execute
  the DPAS chain even when `N` is not a multiple of 128 (the router uses
  `N=257`); only the weight loads/stores are column-guarded. PLE gate/norm and
  conv remain the existing SIMT kernels (no DPAS/FMA shim, small traffic).
- **XeBit4 dense prefill M>16** (`launch_linear` bits==4, K%256==0, N%8==0):
  the existing `fused_fwht128_actq` still produces row-major `d_xi8_/d_sx_`
  (kept valid for MoE pre-gather and shared-down consumers);
  `qwen4_actq_i8_pack_sg8` repacks to `xq[K/32][tp][32B]`, then
  `qwen4_dense_x4_i8_sg8_t8/_t16/_t32` runs SG8 int8 `dpas.8x8` in 64-column
  WG tiles (grid `ceil(M/TMM) x ceil(N/64)`, local 64). TMM is chosen for at
  least 64 work-groups (32/16/8 fallback), accumulating int32 over all K and
  using the exact `hf_dpas` epilogue `fma(acc, Sx*d_row, bias)` -> BF16.
  The q_pack words use the loader's interleaved XeBit4 nibble order (byte low
  nibbles K0..3, high nibbles K4..7; same as `hf_dg2_unpack_k32_s8` /
  `q4o_unpack_k16_bf16_plus16`), covered by the CPU and GPU oracles.
  Non-multiple-of-256 K falls back to the existing path (on DG2 that is the T5 SG8
`hf_dpas_m32_sk4` for M<=32 / the remaining hf_dpas paths).
- **XeBit4 dense decode/verify M<=16** (`qwen4_ops.cl` same kernel names
  `qwen4_x4_bf16_dpas_{m1,m4,m8,m16}_{sk16,sk4}_*`, Xe2 definitions guarded
  out on DG2): all eight are SG8 native kernels, 128 threads = 16 SG8,
  `dpas.8x1` for M=1 and `dpas.8x8` for M=2..16 (m4 shares the m8 body,
  m16 holds two float8 row groups). Grid is `ceil(N/8)` for sk16 or
  `ceil(N/32)` for sk4 (4 K-splits x 4 column groups), local 128. This also
  accelerates the shadow XeBit4 `lm_head_draft` head (N=32768, K=2048 -> sk4).
- **`--int8-lm-head`**: unchanged Qwen4 semantics (it clears `XE_BF16_LMH`
  and selects the default W8A16 path above); `--bf16-head` selects the SG8
  BF16 prefill kernel for M>8 and keeps the SIMT GEMV for M<=8.

Build (`KERNEL_DEVS=bmg_g21,bmg_g31,acm_g10 KERNEL_GATE_FREE_DEVS=acm_g10
ALLOW_MISSING_KERNELS=1 bash kernels/build_all.sh`): 31/31 modules, 0 `[SKIP]`,
including the T5 DG2-only `qwen4_dg2_sg8` (6/6 kernels, 0 spills); T8c grouped
MoE verify adds no extra module (qwen4_moe_kernels 89 kernels on DG2).
all 60 `bmg_g21`/`bmg_g31` strict passes green with 0 spills. `qwen4_ops` and
`qwen4_ops_decode128` have 159 kernels on `acm_g10` (150 + 9 T6 SG8 prefill /
BF16 pack kernels; counted in `DEV_EXPECTED_COUNTS`). All new/overridden SG8
kernels are `simd=8`, `spillMemSize=0`, native `dpas.8x1/8x8` at 128 and
256 GRF; `qwen4_i8_tiers` / `qwen4_multislot` keep their existing DG2 relaxed
count/spill warnings for unrelated kernels.

CPU oracle (no GPU): `python3 tests/dg2_t6_sg8_layout_cpu.py` checks the VNNI /
BF16-pack / W8A8 / XeBit4 dense layouts against CPU references (PASS).
GPU oracle: `tests/dg2_t6_sg8_oracle.sh` (`tests/Dockerfile.t6_sg8`,
`tests/dg2_t6_sg8_oracle_host.cpp`) builds the three 128-GRF `acm_g10` modules
and checks W8A16 M=1/8 direct + M=29 packed, BF16 pack+GEMM t32/t64 (including
partial-subgroup `N=257`), BF16 lm_head + softcap (including `V=257`), W8A8
SG8, XeBit4 dense prefill pack+t16 and dense decode m1/m4/m8 against CPU models
on the discrete A770/A770M; it exposes only the `pci 0x5690` render node.
**Result on A770M: `RESULT: PASS (0 failures)`**; all T6 kernels build native
`dpas.8x1/8x8`, 0 spills, and row-0 M-invariance is bit-exact (diff=0).

GPU integration fixes found during A770M validation:
- `qwen4_bf16_gemm_sg8_t32/_t64` and `lm_head_bf16_xmx_f32_sg8` had wrapped the
  whole K loop in `if (col < N/V)`, so on a partial last subgroup (`N=257`
  router) inactive lanes skipped the collective A-load/DPAS and corrupted the
  active column (the shared-expert gate row). All subgroup lanes now execute
  the K loop/DPAS with zero B for guarded lanes; only loads/stores are guarded.
- Layer-major MTP prefill now processes the full prompt for the target exactly
  like plain prefill, copies the target hidden row into `d_h_pre_mixer_`, feeds
  the prompt rows except the last to the MTP layer, and feeds the last row after
  `first_tok` is sampled. This restores plain/MTP/DFlash greedy parity at long
  prompts and avoids a 1-ULP SG8 serial-vs-prefill branch flip; MTP K=3
  acceptance at ctx 1849 rose from 32.6% to 48.6% in the debug A/B run.

A770M validation (final Docker image built from this branch; flags `--kv-quant
int8 --max-seq 8192 --moe-cache-slots auto --moe-host-gb 14 --no-vision`,
greedy, prompt "Say hello in one short sentence.", max_tokens 32):
- Fresh-process CLI, 3 runs per arm at ctx 29: plain, MTP K=3 and DFlash K=3
  all had `ndiff=0` across repeats/arms and exact baseline token IDs
  (`760 1156 6587 ... 248046`), text `"Hello! It's great to meet you."`.
- Warm server (3 requests, last two reported) baseline T8c -> T6:
  plain 180.71/179.69 -> **206.70/207.08 t/s prefill**, 18.86/18.89 ->
  **22.92/22.95 t/s decode**; MTP K=3 160.14/160.89 -> **199.97/198.34 t/s
  prefill**, 17.20/17.21 -> **28.25/28.16 t/s decode** (accept 30.3%);
  DFlash K=3 177.96/179.52 -> **207.16/207.47 t/s prefill**, 28.67/28.59 ->
  **38.30/38.29 t/s decode** (accept 55.6%). `--bf16-head`: 193.09/193.07 t/s
  prefill, 21.26/21.16 t/s decode; `--int8-lm-head`: 205.53/206.43 t/s,
  22.94/22.96 t/s decode; `--no-mtp`: 207.22/206.23 t/s, 23.10/23.06 t/s
  decode.
- Warm `[PROFILE M=29]` (plain, profiler disables graph replay):
  `tot=157.98/158.18ms | PLE=0.68/0.65 HC=34.33/34.71 GDN=34.30/34.43
  QSA=12.57/12.63 MoE=74.20/73.88 LMH=1.90/1.88` vs T8c
  `tot=185.19ms | PLE=9.87 HC=35.69 GDN=42.69 QSA=15.06 MoE=77.64 LMH=4.23`;
  warm `[PROFILE M=1]` `tot~69.3ms`, LMH=1.9ms (was 2.37ms).
- Long prompt CLI (`tests/bench_qwen4_dg2_spec.py`, max_tokens 32): ctx 718
  prefill 267-270 t/s, decode 19.65/29.88/30.29 t/s (plain/MTP/DFlash),
  ndiff=0; ctx 1849 prefill 443.7-545.3 t/s, decode 19.77/27.65/30.01 t/s,
  ndiff=0 across all arms (T8c baseline was ~174 t/s prefill). Native SG8 BF16
  DPAS has rare 1-ULP accumulation differences vs the old SG16 FMA shim, so the
  ctx-1849 greedy branch differs from the T8c baseline (`760 8129 513 ...`) but
  all T6 arms match each other. No `DEVICE_LOST`/Level Zero errors.
- T12 integration: `test_qwen4_dflash_pair_parity.py --qsa-boundary`
  (single-slot and paired DFlash, 2048-token prompts crossing the first sparse
  QSA row, `XE_DFLASH_ADAPTIVE_K=0 --no-kv-unified --moe-cache-slots 48`) printed
  both `QSA boundary: ... match serial greedy text` checks PASS. The script's
  final M=9..16 batched-row assertion is not reachable on the 15 GiB A770M with
  `--moe-cache-slots` (`req_decode_batch` stays 8; the server only raises it for
  >=20 GiB/no-MoE-cache), so that assertion exits 1 after the boundary checks
  pass.


## T7 (#70) XeBit3 long-M row-set MoE (opt-in; GPU oracle/A-B complete)

The DG2-only module `qwen4_dg2_sg8` now also carries five SG8 kernels adapted
from `marfrit/arcint` (Apache-2.0; see `NOTICE` and the modification notices in
`kernels/dg2_moe_rowset_sg8.h`, `kernels/dg2_moe_xebit3_decode.h`):

- `qwen4_moe_route_tiles_sg8`: sorts P = M*top_k pairs into 32-pair
  (expert, first, count) route tiles; invalid ids go to sentinel bucket E.
- `qwen4_moe_rowset_quant_had128_sg8`: BF16 -> signed FWHT-128 -> per-256
  int8 quant layout `xq[k/32][tpc][32B]` + `xd[k/256][tpc]`.
- `qwen4_moe_rowset_silu_quant_had128_sg8`: BF16-rounded
  `SiLU(gate)*up` -> signed FWHT-128 -> per-256 quant, with optional pair map
  (used by cached-wave/layer-major prefill).
- `qwen4_moe_rowset_pack_sg8`: copies quantized token or pair activation
  columns into route-tile order `oq/od/oo`.
- `qwen4_moe_w3a8_rowset_sg8`: WG=8, TMM=32, NR=2 row-set int8 DPAS GEMM
  (`dpas.8x8`, 256 GRF, 0 SLM, 0 spill; 8 static dpas in the rolled
  8-subblock loop), BF16 pair-major output with optional bias and sentinel
  zeroing.

Host dispatch (`src/qwen4_model.cpp`): DG2/acm_g10, XeBit3 3b/3b, single GPU,
`K % 256 == 0`, `N % 8 == 0`. The path is **opt-in**:
`XE_MOE_ROWSET=1` enables it at M >= 64, `XE_MOE_ROWSET_MIN_M=<positive>`
selects the M threshold, and `XE_NO_MOE_ROWSET=1` forces it off. Default is
off: T3 tile64/128 is kept for all M (including M=29). The row-set path is
wired into resident prefill (`launch_moe`), cached-wave prefill
(`moe_cache_prefill`) and layer-major prefill (`forward_prefill_layer_major`),
always with pair-major down output and the existing weighted reduce.
`L0Runtime::load_zebin` passes `-ze-opt-large-register-file` for `acm_g10`
native modules so 256-GRF kernels do not fall back to 128 GRF at load (T2b
measured ~20% loss without it).

Integration fixes found on the A770M:
- `rowset_quant` reads local chunk row `group_id` and writes output column
  `tok0 + group_id`, as required by merged layer-major chunks.
- Cached-wave prefill keeps gate_up token activation scratch (`d_moe_rs_xq_`,
  `d_moe_rs_xd_`) separate from down pair activation scratch
  (`d_moe_rs_xq_dn_`, `d_moe_rs_xd_dn_`), so later waves do not read the
  previous wave's overwritten activations.
- Layer-major subwaves map tile-relative rows through
  `perm_w = d_lm_perm_ + sw.row0` for pack and silu_quant.
- `launch_moe_rowset_gemm` passes `m.E` (the slot-id bound, `mc.S` under
  `--moe-cache-slots`) instead of `cfg_.num_experts`; slots >= 256 are valid
  cached expert slots.

CPU checks: `python3 tests/audit_static.py` kernel ABI/self-shadow gates pass
with the dual default/DG2 preprocessor view; `tests/test_moe_rowset_cpu.cpp`
passes (20 checks; decoder, route/tails, quant+pack for M=64/128/512/2048 and
row-set GEMM parity); 31 modules build for `bmg_g21,bmg_g31,acm_g10` (Xe2
strict gates pass; acm_g10 11/11 kernels in `qwen4_dg2_sg8`, 0 spill, 0
private).

GPU oracle: `tests/dg2_moe_rowset_oracle.sh` (A770M pci 0x5690 only) PASS 0/8:
gate_M64, M128_small, tail_M65_N520, tail_M129_N24, down_M512, tail_M2048,
two_stage and quant_tok0 (non-zero output column). All five kernels report
private=0 spill=0; the four SG8 kernels reqSubGroup=8; gate M=64 0.444 ms,
down M=512 0.682 ms.

A770M GPU A/B (cold CLI, `tests/bench_qwen4_dg2_spec.py`, max_tokens 32,
max_seq 8192, kv int8, moe-cache auto, moe-host-gb 14; row-set on vs off):
with correct slot-id bound the path is neutral to slightly slower because
cached expert BCS H2D staging dominates cold prefill:

| prompt tokens | arm | prefill on t/s | prefill off t/s | within-path ndiff |
|---|---|---|---|---|
| 29 (warm server) | plain | 207.7 | 206.6 | — (inactive) |
| 485 | plain / mtp-k3 / dflash-k3 | 217.8 / 215.6 / 217.8 | 217.0 / 215.0 / 216.8 | 0 / 0 / 0 |
| 670 | plain | 268.9 | 268.7 | — |
| 1673 | plain / mtp-k3 / dflash-k3 | 541.2 / 530.5 / 437.6 | 547.3 / 537.0 / 443.2 | 0 / 0 / 0 |
| 1673 chunk-major | MoE ms M=649 | 380.7 | 350.5 | — |

Three-repeat plain medians agree with the table: 217.0 vs 216.7 t/s at 485
tokens and 540.1 vs 546.4 t/s at 1673 tokens.

Decode is unchanged (within noise) and outputs are coherent; all nine matrix
arms report status ok with ndiff=0 across plain/MTP/DFlash within each path.
Row-set per-256 activation quantization differs numerically from T3 per-row
quantization, so tokens across the on/off paths can diverge (expected). The
earlier T7 bring-up numbers (700+ t/s) were invalidated by the slot-bound bug
and are superseded by this table. Row-set remains opt-in until its compute
beats the cold-cache copy path.

## T9/T8 (#72, fold #71): full-resident configs, context benchmark, and stability

A770M (`pci=0x5690`, 15.11 GiB), Docker image built from this branch, image flags
`--kv-quant int8 --moe-cache-slots auto --moe-host-gb 14 --no-vision`
(`--max-seq 8192` unless noted), `--ngram-table ... --ngram-residency ram`,
`--ulimit memlock=-1:-1`, only `/dev/dri/renderD129` + card1 exposed. All
benchmark requests are greedy, unique prompt prefixes, `max_tokens=32`,
`n=3` (medians); short-context chats are 29 tokens ("Say hello in one short
sentence.") with 4 warm server requests.

### Best configs (greedy parity/diagnostic only: 29-4K tokens, exact prompt-token arrays, 3 runs)

`full-resident` = `--no-mtp --no-vision --no-kv-unified --vram-reserve-mb 512
--prefill-chunk 512 --max-seq 8192`; DFlash full-res uses `--vram-reserve-mb 128
--prefill-chunk 256 --dflash /dflash --dflash-k 3`; MTP full-res uses `--mtp-k 3
--mtp-weights /ple/qwen4_mtp_1207_xebit4.safetensors --vram-reserve-mb 128`.

| config | 29 pre/dec | 512 pre/dec | 1024 pre/dec | 2048 pre/dec | 4096 pre/dec |
|---|---|---|---|---|---|
| **Full-res + DFlash K=3** | 224.7 / **118.6** | 719.3 / **121.1** | 700.7 / **116.8** | 687.2 / **100.2** | 680.9 / **105.2** |
| Full-res + MTP-1207 K=3 | 195.4 / 84.0 | 818.7 / 79.6 | 812.9 / 78.2 | 804.3 / 64.5 | 772.0 / 63.1 |
| Full-res plain | 224.9 / 69.4 | **889.2** / 62.3 | **879.0** / 62.3 | **868.7** / 52.4 | **835.4** / 51.5 |
| Partial + DFlash K=3 | 207.8 / 55.8 | 841.6 / 60.3 | 867.3 / 57.6 | 820.1 / 50.4 | 821.7 / 52.9 |
| Partial + embedded MTP K=3 | 202.0 / 34.4 | 816.6 / 33.3 | 855.0 / 35.7 | 839.9 / 31.5 | 812.3 / 30.7 |
| Partial plain (baseline) | 208.1 / 23.2 | 838.8 / 23.0 | 863.9 / 22.5 | 844.5 / 21.0 | 833.4 / 20.4 |

Units: prefill / decode tok/s. Acceptance rates for full-res DFlash K=3:
91.7% (29), 100% (512), 95.8% (1024), 95.7% (2048), 100% (4096); full-res
MTP-1207 K=3: 59.4/63.3/63.3/54.5/54.5%. Partial baseline slows decode with
context (23 -> 20.4); full-res DFlash stays ~100-121 tok/s to 4K.

DFlash full-res at 29-token chat: 99.3 tok/s (accept 70%, K5 96.5, K7 90.6,
K3 `XE_DFLASH_ADAPTIVE_K=0` 99.2); full-res MTP embedded chat: K1 79.8, K3 83.4,
K5 77.5, K7 68.5; 1207 sidecar K3 89.4 (accept 66.7%), K7 81.1. Full-res plain
chat 69.4. Partial baseline tuning at 29: default 23.0; `XE_MOE_ROUTE_OVERLAP=1`
**24.6** (+7%); per-layer 22.8; rrip 23.2; `XE_MOE_CPU_COLD=fast` 22.2;
`--moe-host-gb 16` 23.1; `--moe-hot-profile` 23.1 (no tier-2 prestaging with the
full host mirror). PLE: host RLIMIT_MEMLOCK is 0.01 GiB; without Docker
`--ulimit memlock=-1:-1` the new PR #146 warning fires and the 9.54 GiB table
falls back to `mmap-fast`; with the ulimit it is `ram-pinned, mlock=yes`.
`MemAvailable` after startup is ~27-28 GiB with full-resident MoE (no 12.3 GiB
host mirror) and ~16 GiB with partial cache + full mirror.

### DFlash-2 reserve fix (enables all-resident with drafter)

`estimate_dflash_vram_reserve_bytes` previously returned
`config_safetensors + 512 MiB` for DFlash-2 because its JSON has no
`xedraft_config`. The RadixArk Qwen4 DFlash-2 drafter actually loads in
0.66 GiB while its safetensors file is 0.736 GiB. For configs carrying
`dflash_config`, the reserve is now the safetensors file size (still a safe
upper bound), covered by `tests/test_xedraft_contract_cpu.cpp`. This makes all
256 experts + DFlash fit in stock resident mode:

- `--no-mtp --no-vision --no-kv-unified --vram-reserve-mb 128 --prefill-chunk 256 --dflash /dflash --dflash-k 3`
  at `--max-seq 8192`: free before cache **12.31 GiB** (pinned 12.30), total
  VRAM **14.97 / 15.11 GiB**, graph replay on (`M=1..4`), no OOM; at
  `--max-seq 4096` free 12.35, total 14.93 GiB. Margin at 8192 is tight
  (~0.14 GiB total); use 4096/chunk256 for extra headroom if needed.
- MTP sidecar full-res at `--max-seq 8192`: free 12.50 GiB, total 14.86 GiB
  (embedded MTP also fits; tested at 4096 free 12.64 GiB).
- Plain full-res at `--max-seq 2048/4096/8192`: free 12.68/12.66/12.61 GiB,
  decode 69.3-69.6 tok/s at all three.

### Resident row-set A/B

With all experts resident (no BCS expert H2D), `XE_MOE_ROWSET=1` (M>=64) is
**4-5% slower** on prefill than the default T3 SG8 path: medians at 512/1024/
2048/4096 tokens = 844/834/828/797 vs 889/879/869/835 tok/s; decode unchanged.
No conditional default change; row-sets stay opt-in.

### Long-prompt stability (#61)

Fresh baseline server, `--max-seq 8192`, `--kv-quant int8 --moe-cache-slots
auto --moe-host-gb 14 --no-vision`, 29-token warmup then:
`char:2556` (568 tokens) x3, `char:4096` (911 tokens) x3, `tok:2048` x3,
`tok:4096` x3 all passed (`gen=32`, cache_n=0 after warmup, no
`0x70000001`/`0x70000003`/`DEVICE_LOST`/`OUT_OF_DEVICE_MEMORY` in logs).
Similarly all six 3-run benchmark arms above passed at 4096 tokens. Greedy
CLI parity (`--print-tokens --greedy`) at 29 tokens and 1056-token prompt:
plain full-res, MTP-1207 K=3 full-res, and DFlash K=3 full-res all produced
identical token IDs (`ndiff=0`).

## T14 (#103): DG2 prefill M/N reuse and 128-GRF occupancy

T14 targets the A770M plain full-res prefill phases left after T13: dense W4A8
(29% of one 512-token chunk), HC down/up (22%) and BF16 GEMMs. All new kernels
are clean-room OpenCL C SG8 code; baseline paths remain reachable via switches.

### Kernels and defaults

- **Dense W4A8 M/N reuse** (`kernels/dg2_sg8_ops.h`):
  - `qwen4_dense_x4_i8_sg8_m32n128` (default, 128-GRF build, 0 spill): 32x128
    work-group tile, 8 SG8; each SG owns G=4 M=8 blocks x HN=2 N=8 blocks and
    shares a packed A tile in 8 KiB SLM. Low-register loop order keeps 128 GRFs
    for occupancy; int32 accumulation and epilogue are bit-exact with t32.
  - `qwen4_dense_x4_i8_sg8_m32n256` (opt-in `XE_DENSE_MREUSE_N256=1`, 256-GRF,
    0 spill): G=4, HN=4 (32x256 WG); slower than m32n128 because 256-GRF
    occupancy lost.
  - `qwen4_dense_x4_i8_sg8_m64n128` (opt-in `XE_DENSE_MREUSE_M64=1`, 256-GRF,
    0 spill): G=8 (64 rows) halves packed-W passes at M=512 but A/B showed it
    slower (1155.7 vs 1208.6 t/s at M=4096) from 256-GRF occupancy/smaller grid.
  - `XE_DENSE_MREUSE=0` restores the T13 t8/t16/t32 dense path.
- **HC down** (`qwen4_hc_down_w8g32_pre_m32n32`, default via
  `XE_HC_MREUSE=1`): 32x32 WG (G=4, HN=2), 8 K-splits preserved, packed DPAS A
  SLM staging with `block_read8`, same ascending sk=0..7 reduction => bit-exact
  with `qwen4_hc_down_w8g32_pre_s16`; 256-GRF, 0 spill.
- **HC up** (`qwen4_hc_up_w8g32_pre_v3`): A SLM staging packed directly into
  DPAS blocks (`block_read8` per operand instead of 8 scalar loads), bit-exact
  with T13 v3, 128-GRF 0 spill. Opt-in 64-row `qwen4_hc_up_w8g32_pre_v3_m64`
  (`XE_HC_UP_MREUSE=1`) is bit-exact but slower (fewer work-groups/barriers).
- **BF16 GEMM** (`kernels/dg2_sg8_ops.h`): `qwen4_bf16_gemm_sg8_t8` (N<=128,
  8 rows/tile, GDN in_proj_ab) and `qwen4_bf16_gemm_sg8_m64n64` (M/N reuse,
  shared 16 KiB SLM A tile, 128-GRF, bit-exact with t64). BF16 pack and
  t32/t64/m64n64 plus dense/pack kernels load from the 128-GRF
  `qwen4_ops_decode128` module for occupancy; `XE_BF16_MREUSE=0`,
  `XE_BF16_NARROW_T8=0` restore the old path.
- **MoE W3A8 down r32** (`kernels/qwen4_moe_kernels.cl`): colA/colB loops
  sequenced to fit 128 GRFs (0 spill) and load from
  `qwen4_moe_kernels_decode128`; still bit-exact in the MoE oracle. Fused
  gate_up i512 stays 256-GRF (sequential gate/up reloaded A and regressed).

Module counts (`kernels/build_all.sh`): `qwen4_ops` / `qwen4_ops_decode128`
159 -> 164 on acm_g10; `qwen4_i8_tiers` / `qwen4_i8_tiers_decode128` 45 -> 47;
`qwen4_moe_kernels*` unchanged 91. Xe2 bmg_g21/bmg_g31 strict gates unchanged;
full build 31 modules, 0 SKIP.

### GPU A/B (A770M pci 0x5690, 3-run medians, greedy gen=32; parity/diagnostic only)

These are greedy A/B diagnostics, not published serving-speed claims (see
[real-sampling benchmark](#real-sampling-benchmark-arc-a770m-qwen4-35b-a3b-xebit3)). Full-res plain = `--no-mtp --no-vision --no-kv-unified --vram-reserve-mb 512
--prefill-chunk 512 --max-seq 8192 --kv-quant int8 --moe-cache-slots auto
--moe-host-gb 14`. `base` = same binary with `XE_DENSE_MREUSE=0
XE_HC_MREUSE=0 XE_BF16_MREUSE=0 XE_BF16_NARROW_T8=0`; `default` = defaults on.
T13 default (old binary) was 884.8 t/s at M=4096.

| config | M=512 | M=1024 | M=4096 |
|---|---:|---:|---:|
| full-res base (new switches off) | 945.37 | 941.13 | 910.61 |
| full-res default (T14 kernels on) | **1293.01** (+36.8%) | **1284.20** (+36.5%) | **1229.98** (+35.1%) |
| partial/131K M=4096 base | - | - | 892.70 |
| partial/131K M=4096 default | - | - | **1203.64** (+34.8%) |

Greedy parity: full-res M=29/512/4096 text hashes identical base vs default
(`3aed41688b8b` / `11de45f374f8` / `e30276de3d33`), and partial/131K M=4096
identical (`e30276de3d33`): `ndiff=0`. No DEVICE_LOST/OOM or Xe errors.

### Verification

- CPU: `test_dg2_t14_layout_cpu.py` (dense SLM/N coverage/int32 dot, HC down
  K-split/reduction coverage, HC up packed-A/sigmoid mapping), plus T13 layout,
  `test_moe_w3a8_fused_gu_cpu`, dense MLP/verify suites PASS; audit_static
  macro shadow 0, ABI 1021 launches/0 mismatches, VER-019 decode128 spill gate,
  C++ warnings 0 (privacy git step unavailable in container, as in T13).
- GPU oracles (final source): `dg2_moe_dpas_oracle` 0/35 failed,
  `dg2_t6_sg8_oracle` 0 failures (T14 dense m32n128/m32n256/m64n128 and BF16
  m64n64 bit-exact vs baseline kernels; Y_ref bad=0), `dg2_hc_dpas_oracle`
  0 failures (HC down m32n32 and up v3 packed-A bit-exact diffs=0; up m64
  diffs=0), `dg2_qsa_gdn_oracle` 0 failures.

### Residual M=4096 profile (final, 8x512 chunks, phase totals)

MoE **~1221 ms (28%)**, GDN **1035 ms (24%)**, HC **738 ms (17%)**, QSA
**438 ms (10%, grows 27->79 ms/chunk)**, PLE ~18 ms. One 512-token chunk
TS-PROFILE GPU active 379.4 ms vs T13 baseline 549.7 ms (-31%):
`qwen4_moe_w3a8_gu_silu_had128_actq8_i512` 68.6 ms (18.1%, unchanged),
`qwen4_dense_x4_i8_sg8_m32n128` 64.8 ms (17.1%, was 159.6),
`qwen4_hc_down_w8g32_pre_m32n32` 43.2 ms (11.4%, was 86.7),
`qwen4_gdn_wy_prep_c64` 38.3 ms (10.1%),
`qwen4_moe_w3a8_dpas_tile128_bf16_r32` 33.8 ms (8.9%, was 54.1),
`qwen4_hc_up_w8g32_pre_v3` 28.6 ms (7.5%, was 33.7),
`qwen4_gdn_wy_recur_c64` 25.3 ms (6.7%),
BF16 GEMM m64n64+t8 20.1 ms (was 22.9+pack), HC combine 12.4 ms.

Goal >=1500 t/s at M=4096 was not reached (1229.98, -18%). The two MoE kernels
alone are ~102 ms/chunk streaming ~12 GB/chunk of unique XeBit3 expert weights
(~116 GB/s effective), so the next levers are: (1) layer-major batching of
multiple 512-token chunks so expert weights are read once for >=1024 tokens
(only way to cut MoE weight bytes), or a 128-GRF fused-GU kernel (current
sequential low-reg variant regressed, 0-spill 128GRF still 2400 B spill);
(2) GDN WY prep/recur (63.6 ms/chunk): share the per-head W/Qd/QK/Kd factors
across vblocks/vgroups and fuse prep+recur tail; (3) HC down/up (71.8 ms):
larger N/M tiles with SLM-bounded occupancy; (4) QSA sparse attention growth
with context (avg ~55 ms/chunk at 4K).

## T15 (#107): DG2 prefill >=1.5k — resident layer-major, packed-A MoE, 128-GRF HC/dense

T15 targets the A770M plain full-res prefill goal (>=1500 t/s at M=4096) and
the partial/131K path. All changes stay bit-exact with T14 greedy outputs.

### Kernels and defaults

- **Stock-resident layer-major prefill** (`vram_reserve_bytes()` margin,
  `XE_RESIDENT_LAYER_MAJOR=1` default): full-res all-resident XeBit3 MoE
  (`moe_slots_ == 0`, `moe_stock_resident_`) now enters
  `forward_prefill_layer_major`, merging resident expert waves across the
  `--prefill-chunk` chunks and avoiding mid-prompt prefix snapshots when the
  request has no system split/ladder/tail; the final snapshot is still saved.
- **GDN WY sub-range** (`launch_gdn_wy*`): default sub-range raised 256 -> 512
  tokens on acm_g10 for `Hv > 16` (`XE_WY_SUB` override). Doubles WY prep grid
  occupancy and halves GDN WY launches; GDN `wyout` phase dropped ~190 ms at
  M=4096.
- **Dense W4A8 m64n128_v2** (`dg2_sg8_ops.h`): 64x128 WG with 16 SG8
  (Local=128, 128-GRF, 0 spill, 16 KiB SLM). Each SG owns 8 N columns and 8
  M=8 blocks, halving W decode traffic vs m32n128 at equal registers/WG;
  default via `XE_DENSE_M64_V2=1` (bit-exact with t32/m32n128).
- **HC down m32n32_v2** (`dg2_hc_sg8.h`): Local=256, 128-GRF, 0 spill, 32 KiB
  SLM. 32 SG8 = 8 K-splits x 4 N-blocks (`acc[4]`), same 32x32 tile/A staging
  and ascending K reduction as m32n32; default via `XE_HC_DOWN_V2=1` (bit-exact).
- **HC up v3_m16** (`dg2_hc_sg8.h`): 16-row tile (2 M=8 blocks per SG), 16 SG8,
  128-GRF, 0 spill, 18 KiB SLM (vs 36 KiB v3); doubles grid and residency;
  default via `XE_HC_UP_M16=1` (bit-exact with v3).
- **MoE packed-A layer-major path** (`qwen4_moe_kernels.cl`, default via
  `XE_MOE_APACK=1` when resident/fused/tile128/I=512):
  - `qwen4_moe_pack_a8_tiles_pk`: SLM-staged row-major -> per-tile DPAS-A
    block packer (`block_read8`); multi-rowblock SLM staging for K<=512.
  - `qwen4_moe_w3a8_gu_silu_had128_actq8_i512_pk`: fused gate_up i512 reading
    packed A; its epilogue writes the down packed-A layout directly into the
    old gather scratch, so the down pack kernel is skipped.
  - `qwen4_moe_w3a8_dpas_tile128_bf16_r32_pk`: down tile128_r32 reading packed A.
  - `qwen4_moe_pack_a8_tiles_pk` also covers the down K=512 rowwise pad.
- **Pack kernel/output plumbing** (`qwen4_model.hpp/.cpp`, `src/main.cpp`):
  per-tile padded row offsets (`TileOff`) uploaded with tile metadata; scratch
  accounting includes offsets and packed GU/down buffers; single-slot server
  and scheduler paths both call the layer-major path.

Module counts (`kernels/build_all.sh`): `qwen4_ops` / `qwen4_ops_decode128`
164 -> 165 on acm_g10; `qwen4_moe_kernels` / `qwen4_moe_kernels_decode128`
91 -> 94; `qwen4_i8_tiers` / `qwen4_i8_tiers_decode128` 47 -> 49. Xe2
bmg_g21/bmg_g31 strict counts/gates unchanged; full build 31 modules, 0 SKIP.

### GPU A/B (A770M pci 0x5690, 3-run medians, greedy gen=32; parity/diagnostic only)

These are greedy A/B diagnostics, not published serving-speed claims (see
[real-sampling benchmark](#real-sampling-benchmark-arc-a770m-qwen4-35b-a3b-xebit3)). Full-res plain flags = `--no-mtp --no-vision --no-kv-unified --vram-reserve-mb
512 --prefill-chunk 512 --max-seq 8192 --kv-quant int8 --moe-cache-slots auto
--moe-host-gb 14`; partial/131K = `--no-mtp --no-vision --max-seq 131072
--kv-quant int8 --moe-cache-slots auto --moe-host-gb 14`. Baseline is the
T14 final image (`xe-serve:dg2-t14final`, T14 kernels); `T15` is the final
T15 image with all new defaults on.

| config | M=512 | M=1024 | M=4096 |
|---|---:|---:|---:|
| full-res T14 | 1297.18 | 1284.57 | 1229.83 |
| full-res T15 | **1508.13** (+16.3%) | **1500.43** (+16.8%) | **1513.41** (+23.1%) |
| partial/131K M=4096 T14 | - | - | 1202.25 |
| partial/131K M=4096 T15 | - | - | **1530.67** (+27.3%) |

Greedy parity: full-res M=29/512/4096 text hashes identical T14 vs T15
(`3aed41688b8b` / `11de45f374f8` / `e30276de3d33`), partial/131K M=4096
identical (`e30276de3d33`): `ndiff=0`. No DEVICE_LOST/OOM or Xe errors.

### Verification

- CPU: `test_dg2_t15_layout_cpu.py` (dense m64n128_v2 16-SG staging/N coverage/
  64-row reuse/int32 dot, HC down v2 K-split/N-block/scale/reduction order, HC
  up v3_m16 stream/H/rowblock and BF16 mix order, MoE pack/GU packed-output
  layouts), plus T13/T14 layout suites, `test_moe_w3a8_fused_gu_cpu` and
  `test_qwen4_dense_mlp_cpu` PASS (5/5).
- GPU oracles (final source): `dg2_moe_dpas_oracle` 0/40 failed (packed-A
  pack + fused GU direct packed output incl. multi-tile, down r32_pk),
  `dg2_t6_sg8_oracle` PASS 0 failures (dense m64n128_v2 bit-exact vs t32),
  `dg2_hc_dpas_oracle` PASS 0 failures (down m32n32_v2 and up v3_m16 bit-exact),
  `dg2_qsa_gdn_oracle` PASS 0 failures.
- Static: `audit_static.py` macro shadow 0, ABI 1026 launches/0 mismatches,
  VER-019 decode128 spill gate, C++ warnings 0, install syntax PASS (privacy
  git step unavailable in container, as in T13/T14). Full 31-module CPU build
  0 SKIP; checked acm_g10 module spills 0.

### Residual (post-T15)

Greedy diagnostic M=4096 full-res medians reached 1513.4 t/s; one 4096 prefill is ~2.71 s
including tokenize/response overhead. Remaining dominant kernels are the
int8 DPAS dense/MoE GEMMs (near observed ~13-15 TOP/s) and BF16 QSA/GDN-WY/HC
work. Next step if more speed is needed: reduce BF16 QSA sparse-attention and
GDN WY recurrence instruction/occupancy cost (the 128-GRF HC split delivered
+23% end-to-end here), and consider direct gather+pack fusion for MoE A.

## T18 (#112): async prefix snapshot and bit-exact SG8 decode QSA indexer

Two changes validated on the A770M (3-run medians, fresh unique prompts,
real sampling `temperature=1.0, top_p=0.95, top_k=20, seed=42`, greedy
`ndiff=0` vs baseline):

### Async prefix snapshot (`3934e23`)

- `Qwen4Engine` now hands the end-of-request pinned-host snapshot copy
  (`finish_async_rank_snapshot` -> `Q4PageBytes`) to a background thread after
  `sync_bcs()` completes; the request returns without waiting for the host copy.
  A pre-sized pinned staging buffer for 8K context (~0.17 GiB host RAM, +0 VRAM)
  removes the first-request `zeMemAllocHost` stall inside TTFT. Background
  results are published on the main thread; a matching prefix lookup waits only
  when its tokens are a prefix of the incoming prompt.
- `Qwen4DFlash2Drafter` stages its K/V ring snapshot on device and streams it
  through BCS into the engine's pinned tail (`begin_async_kv_snapshot`,
  `append_async_kv_snapshot_bcs`, `finish_kv_snapshot_host`); the synchronous
  `save_dflash` after the first token is no longer on the critical path. Both
  single-slot and scheduler paths flush non-blocking. Restore parity was checked
  on prefix-extension chains (A 512 -> B 576 -> C 640: snapshot hits at
  512/576, bit-exact B against cold B on plain and DFlash).

| arm (greedy gen32) | wall base -> new | hidden wall-ttft-pred | first gap | decode tok/s |
|---|---:|---:|---:|---:|
| plain 512 | 865.44 -> 841.48 ms | 26.44 -> 0.55 ms | 21.4 -> 21.5 ms | 62.07 -> 62.15 |
| plain 4096 | 3344.86 -> 3213.36 ms | 34.98 -> 0.51 ms | 27.8 -> 25.2 ms | 51.32 -> 60.52 |
| DFlash 512 | 816.41 -> 789.20 ms | 55.68 -> 22.90 ms | 87.6 -> 61.0 ms | 119.13 -> 116.44 |
| DFlash 4096 | 4572.21 -> 4500.54 ms | 73.10 -> 23.24 ms | 109.7 -> 66.3 ms | 104.31 -> 109.71 |
| partial/131K 4096 | 4313.5 -> 4193.75 ms | 33.11 -> 0.26 ms | 56.7 -> 54.1 ms | 20.70 -> 21.96 |

Real-sampling medians: plain 512 wall 872.67 -> 845.71 ms, decode
61.33 -> 61.38 tok/s; plain 4096 wall 3348.99 -> 3225.96 ms, decode
50.82 -> 59.63 tok/s (+17.3%); DFlash 512 wall 827.63 -> 795.22 ms;
DFlash 4096 wall 4592.7 -> 4521.24 ms, decode 97.73 -> 103.04 tok/s.
Greedy hashes at 29/512/4096 are unchanged (`3aed41688b8b`, `11de45f374f8`,
`e30276de3d33`) for plain, partial/131K and DFlash. The residual ~23 ms DFlash
hidden cost is the last-chunk `df_ctx` ingest (~20 ms; DG2 falls back to
8-row W8A8 slices), not the snapshot; BCS overlap costs DFlash decode ~1-3%.

### Bit-exact SG8 SIMT decode QSA indexer (`10a4e96`)

On DG2 the decode/verify indexer score at `score_stride >= 1024` used the SG16
`qwen4_qsa_indexer_score_xmx_bf16` FMA-shim kernel (spill 4000 B, private
512 B; ~3.3 ms/token at 4K). `qwen4_qsa_indexer_score_exact_bf16`
(`kernels/dg2_qsa_gdn_sg8.h`, 0 spill) is a SIMT kernel that follows the old
kernel's exact FP32 FMA order (dims 0..127 ascending, then ReLU and head sum);
a GPU oracle on random M=1/M=4 data at stride 1024 reports `bitdiff=0` against
the old kernel. It is used on `acm_g10` for `M <= step_decode_rows_` when
`score_stride >= 1024`, leaving short-context f32/512 behavior unchanged.
Decode 4K 4096 gen32 medians: plain 51.32 -> 60.52 tok/s (+17.9%), partial
20.70 -> 21.96 (+6.1%), DFlash 104.31 -> 109.71 (+5.2%); 512 decode unchanged.
`qwen4_dg2_sg8` on `acm_g10` is 15/15 kernels with 0 spills.

### Follow-up quality and warm-prefix receipt

Official `--eval-seq-logits` path (`tests/quality_gate_suite.py --kl-compare`)
on Qwen4 `XeBit3` plain full-res, base `7602296` vs T18 head, with the same
fixed token-id windows and the same plain flags. Two inputs:
`eval_2048p512.bin` (`S=2,L=2560,P=2048`, prose+code fixture tokens, sha256
`ab710080b84db4...`) and `eval_4096p512.bin` (`S=1,L=4608,P=4096`, mixed
prose+code stream, sha256 `2be3e1a2d42074...`). The 2K and 4K scoring spans
exercise the `score_stride >= 1024` QSA indexer path.

| eval input | output shape | scored rows | base/new logits sha256 | KL mean / max | max abs diff | differing elements | official ref/cand PPL | true next-token PPL |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 2x2560 P=2048 | 2x512x248320 | 1022 | `d4d28c6b9d38...` both | 0 / 0 | 0.0 | 0 / 254,279,680 | 1.28294 / 1.28294 | 1.88394 (1022 tok, NLL 0.63336) |
| 1x4608 P=4096 | 1x512x248320 | 511 | `c1a687f75584...` both | 0 / 0 | 0.0 | 0 / 127,139,840 | 1.49142 / 1.49142 | 3.21117 (511 tok, NLL 1.16664) |

Logits are byte-identical base vs T18 head (`top1_match=1`, `dppl=0`), so the
quality receipt is unchanged; these are base-vs-head comparisons, not a new
BF16-gold KL measurement.

Warm-prefix latency (T18 head, A770M, greedy gen=32 streaming, 3-run medians,
3 distinct chains per arm): `A` is a unique prompt of length `Lctx`; `B=A+ext`
adds 64 distinct tokens and hits A's end snapshot; cold is the exact same `B`
on a fresh server with a cold cache. `U` is an unrelated prompt of the same
length as `B`, sent immediately after warm `B` while the background snapshot
may still be finishing.

| config / ctx | warm `cache_status` / `cache_n` | reused tokens (of B) | TTFT hit vs cold (ms) | wall hit vs cold (ms) | decode hit vs cold (tok/s) | gap0 hit vs cold (ms) | hidden hit vs cold (ms) | hit vs cold hashes |
|---|---|---|---:|---:|---:|---:|---:|---|
| plain 512 | snapshot 3/3, 512 | 512/576 (88.9%) | 208.86 vs 510.58 (2.45x, -59.1%) | 707.16 vs 1002.53 (1.42x, -29.5%) | 62.36 vs 63.05 | 21.27 vs 21.38 | 0.42 vs 0.57 | 3/3 bit-exact |
| DFlash 512 | snapshot 3/3, 512 | 512/576 (88.9%) | 203.33 vs 708.82 (3.49x, -71.3%) | 521.44 vs 1046.98 (2.01x, -50.2%) | 104.27 vs 101.48 | 46.18 vs 45.71 | 8.21 vs 7.92 | 3/3 bit-exact |
| plain 4096 | snapshot 3/3, 4096 | 4096/4160 (98.5%) | 228.14 vs 2842.24 (12.46x, -92.0%) | 734.80 vs 3355.76 (4.57x, -78.1%) | 61.25 vs 61.05 | 25.06 vs 25.07 | 0.50 vs 0.46 | 3/3 bit-exact |
| DFlash 4096 | snapshot 3/3, 4096 | 4096/4160 (98.5%) | 238.16 vs 4540.15 (19.06x, -94.8%) | 582.56 vs 4879.78 (8.38x, -88.1%) | 92.22 vs 92.30 | 50.38 vs 50.70 | 8.23 vs 8.37 | 3/3 bit-exact |
| partial/131K 4096 | snapshot 3/3, 4096 | 4096/4160 (98.5%) | 318.48 vs 3290.78 (10.33x, -90.3%) | 1756.66 vs 4740.40 (2.70x, -62.9%) | 21.56 vs 21.39 | 54.49 vs 54.82 | 0.27 vs 0.21 | 3/3 bit-exact |

All 15/15 warm B requests hit (`cache_status=snapshot`), all 15/15 cold B
requests missed (`cache_n=0`), no OOM/errors. `U` requests all missed
(`cache_n=0`); TTFT delta vs cold B was within +5.8 ms down to -4.8 ms and wall
delta within -5.5% to +1.2% (the -5.5% DFlash 512 case is a higher DFlash
accept rate on U, 100% vs 84.6%), so an unmatched request is not blocked by a
pending background snapshot. DFlash's residual ~23 ms `df_ctx` ingest appears
on the full 4096-token `A` prompt (warm A hidden median 23.54 ms) and is not
caused by the snapshot: warm `B=4160` has only a 64-token tail ingest
(hidden 8.23 ms, same as cold B 8.37 ms). Base DFlash cold hashes on the same
three 4160-token prompts equal the T18-head hashes (plain vs DFlash tails
differ on 2/3 of these synthetic prompts on both base and head, so that is
pre-existing and not a T18 regression).

### Rejected / not implemented

- **Decode prepack second weight copy:** dense XeBit4 `q_pack` is ~690 MiB;
  full-res free VRAM is ~0.13-0.37 GiB and partial is full, so a second copy
  does not fit. The dense M=1 kernel is instruction/unpack-bound (noop upper
  bound 79.09 vs 62.62 tok/s at 512 gen128; 8 `send.ugm` loads vs 64 `bfn` and
  8 `dpas.8x1` per kb). Bit-exact WGN layout prototypes gave only +0.6%
  (63.20 vs 62.81 tok/s) and were not merged.
- **MoE expert read-ahead:** Cascadia hints target mmap page faults; the
  partial/131K path already keeps a fully pinned 12.30 GiB host mirror (`no
  tier-3 reads`, 99.2% slot hit) and batches missing experts over BCS.
- **PP over LAN with PLE stage 0:** PLE is already loaded only on `pp_front()`
  and host-staged to later stages; `--pp`/`--tp` require local Level Zero
  devices in one context with P2P or pinned-host bounce, with no network
  transport. PP also rejects `--dflash`/`--mtp`, so remote LAN sharding is not
  implemented or recommended.

## T19 (#116): continuous DG2 optimization loop (batches 1–3)

All changes are opt-in or validated defaults on local A770M (`card1`/`renderD129`, pci 0x5690, acm_g10),
Docker only, one GPU client, no remote hosts used. Kernel pack unchanged from T18
(`bmg_g21,bmg_g31,acm_g10`, Xe2 strict 0-spill; `qwen4_dg2_sg8` 15/15 acm_g10 0-spill).

### Accepted changes

- **`ae91ca9` DFlash DG2 ingest batch:** fallback 8-row W8A8 slices submitted as one 256-row command list
  (`XE_DFLASH_INGEST_BATCH=1` default). Hidden ~23→13 ms; DFlash 4096 prefill +1.6%.
- **`542d5d8` DFlash layer-major prefill (opt-in):** `XE_DFLASH_LAYER_MAJOR=1`, tap stride per group
  (`XE_DFLASH_LM_GROUP_CHUNKS`, default 6), per-group ingest/checkpoint return; +3% prefill at chunk256,
  hidden higher; left opt-in because dense/HC/GDN/QSA remain M=256. On chunk1024 group2 is neutral.
- **`3588d02` DFlash in-place compact head + chunk 512:** Qwen4 DFlash2 defaults to the in-place INT8
  head (`XE_DFLASH_HEAD_INPLACE=1`): fixed 64K rows read target INT8 lm_head, only 4K ring copied,
  saving 128.2 MiB. Reserve estimate accounts for it; 15–20 GiB full-res auto chunk 256→512/1024
  (`XE_DFLASH_AUTO_CHUNK=0` opt-out).
- **`99587c6` HC phase-alias + conditional row-set scratch:** transient HC buffers live in the HC phase
  arena; `d_moe_rs_*` allocated only with `XE_MOE_ROWSET` / `XE_MOE_ROWSET_MIN_M>0`. Frees ~37 MiB at
  M=1024; enables full-res DFlash chunk 1024 (all 256 experts resident, 12.30 of 12.32 GiB free,
  total 14.97/15.11 GiB).
- **`5a5904e` plain full-res auto chunk 1024:** 512/default chunks raised to 1024 on 15–20 GiB full-res
  cards (`XE_QWEN4_AUTO_CHUNK=0` opt-out). Chunk 2048 is faster (~+2–3%) but changes one near-tie greedy
  token on an 8K prompt, so it remains explicit `--prefill-chunk 2048` only.
- **`63599e1` DFlash m16 ingest slices + 1024-row scratch:** full 16-row blocks use the existing
  `q4df_i8_dpas_m16_*` kernels (rm8 fallback for remainders), scratch cap `XE_DFLASH_INGEST_ROWS=1024`
  (`XE_DFLASH_INGEST_M16=0` disables m16). Hidden 43.5→31.1 ms @4096, 23.4→17.4 ms @512; bit-exact.
- **`0ca587c` partial/131K default chunk 2048:** default partial prefill chunk 1024→2048 (same opt-out
  `XE_QWEN4_AUTO_CHUNK=0`); S=5461 MoE slots retained, KV pool adapts; +4.9% prefill @4K.
- **`0533104`, `1b4443e` memory hygiene:** GDN WY/qkv_conv/qn/kn/gate scratch sized to the DG2 L2-pipe
  sub-range (512 rows) instead of M (phase arena 162.6→121.2 MiB @M1536, GDN 108.4→74.3 @M1024);
  `d_mid_o_/d_mid_ml_` moved to QSA phase arena and `d_emb_in_` to PLE phase arena (~20 MiB saved @M1024).

### Real-sampling KPI (3-run medians, T=1.0, top_p=0.95, top_k=20, seed=42; default T15 flags auto chunks now)

| workload | T18 baseline | T19 head |
|---|---|---|
| plain 512 | dec 61.38, wall 846 ms | dec 61.58, TTFT 339.8 ms, wall 843.5 ms |
| plain 4096 | pre 1520, dec 59.86, TTFT 2697, wall 3226 ms | **pre 1699.3, dec 59.65, TTFT 2413.8, wall 2932.2 ms** |
| plain 8000 | pre 1443.3, dec 59.39, TTFT 5546.5, wall 6070.3 ms | **pre 1616.1, dec 59.38, TTFT 4954.3, wall 5477.0 ms** |
| DFlash K3 512 | pre 1045.8, dec 114.39, TTFT 501, wall 795.2 ms | **pre 1528.3, dec 117.95, TTFT 337.6, wall 617.9 ms** |
| DFlash K3 4096 | pre 977.2, dec 103.04, TTFT 4200, wall 4521.2 ms | **pre 1617.7, dec 104.8, TTFT 2535.7, wall 2856.5 ms** |
| partial/131K 4096 greedy | pre 1474.6, dec 21.96, wall 4193.8 ms | **pre 1546.8, dec 21.96, wall 4064.1 ms** |
| C=4 `--max-seq 4096` throughput | ~46–47 agg C=1 seq | **69.05 agg tok/s** |

Parity: `t16_bench parity` 29/512/4096 = `7708ba08a67e` / `e30276de3d33` / `978c3bbfdc5e` for plain,
partial and DFlash; plain 8000 chunk1024 greedy salts match baseline (`3213400ef588` /
`41a8a5a56149` / `8e8682d038df`). `tests/audit_static.py` and CPU suites pass; no kernel changes.

### Rejected / neutral findings

- SG8 W8A8 ingest `q4df_i8_dpas_mchunk_sg8` (RB=4): 0-spill and oracle pass, but load-instruction-bound
  (11.4 ms / 256 rows), no gain over split-K m8/m16 slices.
- DFlash ingest m16 nosplit for N=2048/512: hidden 32→107–188 ms (occupancy loss); keep ks8/ks16.
- DFlash layer-major at chunk1024 group2: neutral; hidden ingest dominates.
- Plain auto chunk 2048: parity flip on one 8000-token greedy salt (`e68a6b5da322` vs `41a8a5a56149`),
  kept opt-in only.
- Scheduler C=2 single request penalty now ~1.3% vs C=1 (hashes match); no extra fast path needed.


### T19 batch 4 (#116): decode GRF variants, memory scratch, DFlash chunk 2048 probe

- **Decode/m16 GRF test (rejected):** loading dense XeBit4 M=1/M=4 decode kernels from the
  256-GRF `qwen4_ops` module (`XE_X4_DEC_256GRF=1`) lowers plain 512 decode 62.38->59.79 tok/s
  (-4.2%, 128-GRF occupancy wins). Loading the DFlash m16 ingest kernels from the 256-GRF module
  (`XE_DFLASH_M16_256GRF=1`) raises hidden 32.3->37.0 ms. Both stay on 128-GRF.
- **`c011812` scratch savings:** `d_xi8_` now allocates `max(M,16)*max_lin_k` rows (only the <=8-row
  W4A16 digit-split decode needs 2*M <=16); `d_ple_gvn_` is split into a persistent
  `max_decode_batch_` verify buffer and a `d_ple_gvn_big_` PLE phase-arena prefill buffer. Saves
  ~24 MiB at M=1024 / ~49 MiB at M=2048. DFlash chunk1536 now fits all 256 experts resident
  (12.30 of 12.33 GiB free) but is perf-neutral at 4096 (prompt 2531.6 ms vs 2531.3 at chunk1024).
- **DFlash chunk 2048:** solver reserve is ~33 MiB above the actual in-place-head drafter at
  chunk 2048; opt-in `XE_DFLASH_RESERVE_CUT_MB=32 --prefill-chunk 2048` fits all experts resident
  (total 15.04/15.11 GiB). Real sampling 4096: prefill 1617.7->1749.8 tok/s (+8.2%), TTFT
  2535.7->2344.2 ms (-7.6%), wall 2856.5->2735.9 ms (-4.2%), hidden 31->109 ms; 3/3 hashes match.
  It is **not default**: on an 8000-token greedy salt the same near-tie flip as plain chunk2048
  appears (`e68a6b5da322` vs baseline `41a8a5a56149`), so chunk1024 stays the bit-exact default.
- Parity 29/512/4096 plain/partial/DFlash unchanged; audit_static + 8 CPU suites pass; no kernel
  changes (T18 kernel pack).


## T20 (#119): long-context (128K/200K) DFlash, static KV and MoE slab split

Local A770M (`card1`/`renderD129`, pci 0x5690, `acm_g10`), Docker only, one GPU client, no
remote hosts used. Prompts are deterministic 131,000/65,000/32,500/200,000-token
windows from the local corpus pool; real sampling `T=1.0, top_p=0.95, top_k=20, seed=42`, max_tokens=32,
cold `cache_n=0` except the explicit snapshot-hit rows. Kernel pack unchanged from T18.

### Accepted changes

- **`c54825e` DG2 static KV default for long single-slot sessions:** on `acm_g10`, Qwen4 single-slot
  `max_seq > 8192` now defaults to static KV when `--kv-quant` / `--kv-unified` are not explicit
  (`--kv-unified` still wins). On unified paged KV at 128K, TS profiling showed only ~41 ms GPU active
  per token vs ~200 ms host/driver gaps (immediate-list submissions with 1.3 GiB of paged-KV VMAs);
  decode was 3.8-4.2 tok/s and prefill 508-523 tok/s. Static INT8 KV fits (1.35 GiB @ 131K) and is
  bit-exact: plain sample hash `a584769efd46`, DFlash K3 sample `9961f716b0b6` unchanged across layouts.
- **`c54825e` split MoE slab classes:** when a same-signature residency class would exceed
  `maxMemAllocSize` (4 GiB), split its layers into several classes instead of capping S and leaving
  free VRAM unused (`XE_NO_MOE_CLASS_SPLIT=1` opt-out). At 128K static KV: slots 5461 -> 9165
  (DFlash K229/256, 2 classes) or 9673 (plain K241/256); prefill hits 58.2% -> 93.4-96.6%;
  H2D 293.6 -> 23.9-46.2 GiB; decode misses 8.1 -> 0.08-0.60/token; total VRAM 15.01-15.05/15.11 GiB.
  Sample/greedy hashes identical before vs after split (`7fa2c65e19ad` / `6526990be5a9`).

### 128K static KV + class split (prompt 131,000, max_seq 131,072, int8 static KV)

| arm | slots/layer | prefill tok/s | TTFT s | decode tok/s | accept | wall s | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain split | 9673 (K241) | 1274.7 | 102.8 | 22.91 | - | 104.15 | 15.05 GiB |
| DFlash K3 split | 9165 (K229) | 1247.2 | 105.1 | 47.91 | 80.8% (26/21, 9 rounds) | 105.76 | 15.01 GiB |
| DFlash K5 split | 9165 (K229) | 1247.4 | 105.0 | 61.86 | 77.4% (31/24, 7 rounds) | 105.60 | 15.01 GiB |
| DFlash K7 split | 9165 (K229) | 1246.8 | 105.1 | 78.75 | 78.8% (33/26, 5 rounds) | 105.54 | 15.01 GiB |

Pre-split static 128K baseline for comparison: plain 22.10 tok/s / 128.4 s TTFT; K3 41.95 / 128.4 s;
K5 56.73 / 128.4 s; K7 71.06 / 128.3 s. Unified paged KV 128K was plain 4.19 / 257.8 s, DFlash K3
9.61 / 378.5 s. **K7 is optimal at 128K** (3.4x plain decode, no VRAM penalty: M=8 verify fits the
same 8-row decode batch). Greedy parity: plain, K3/K5/K7 and IncoAI K7 all produce hash
`6526990be5a9540c3cf4fab648dd1bc3a908cd60dd32e81f5edc19df0dbb43a4` (`ndiff=0`). Snapshot hit at
129,024/131,000 tokens (tail 1,976) gives TTFT ~1.94-1.97 s and identical hashes.

### max_seq trade-off (int8 static KV, split classes)

| max_seq / prompt | arm | MoE mode / slots | hit decode / prefill | prefill tok/s | TTFT s | decode tok/s | wall s |
|---|---|---|---:|---:|---:|---:|---:|
| 32,768 / 32,500 | plain | resident 256/256, graph replay | - | 1442.5 | 22.54 | 59.28 | 23.06 |
| 32,768 / 32,500 | DFlash K3 | split 10006 (K250) | 100% / 93.2% | 1308.9 | 24.84 | 58.37 | 25.42 |
| 65,536 / 65,000 | plain c2048 | split 10234 (K255), partial, graph off | 100% / 96.5% | 1321.4 | 49.21 | 22.93 | 50.56 |
| 65,536 / 65,000 | plain `--prefill-chunk 1024` | **resident 256/256, graph on** | - | 1277.6 | 50.89 | **58.77** | 51.42 |
| 65,536 / 65,000 | DFlash K3 | split 9725 (K243) | 100% / 95.2% | 1297.3 | 50.12 | 51.32 | 50.77 |
| 65,536 / 65,000 | DFlash K7 | split 9725 (K243) | 99.9% / 95.0% | 1297.6 | 50.11 | 76.30 | 50.56 |
| 131,072 / 131,000 | plain | split 9673 (K241) | 100% / 96.6% | 1274.7 | 102.8 | 22.91 | 104.15 |
| 131,072 / 131,000 | DFlash K7 | split 9165 (K229) | 99.6% / 93.4% | 1246.8 | 105.1 | 78.75 | 105.54 |
| 262,144 / 200,000 | DFlash K7 | split 8030 (K200) | 98.0% / 83.9% | 1131.2 | 176.9 | 33.68 | 178.49 |

The cliff at 65K is the partial-cache path disabling graph replay + 40 blocking route syncs per token,
not MoE capacity: with `--prefill-chunk 1024` the smaller arena lets all 256 experts fit and plain
decode jumps 22.9 -> 58.8 tok/s at ~3% prefill cost. At 262K static INT8 KV (2.70 GiB) still fits:
200K-token prompt ran with DFlash K7, 33.7 tok/s sample (62.5% accept), 51.4 tok/s greedy (86.7%),
VRAM 15.01/15.11; further length shrinks slots (K200/256) and raises H2D/prefill time. Full-res 8192
reference from T19: plain 4096 pre 1699.97 / dec 57.94 / wall 2671.9 ms; DFlash K3 4096 pre 1619.3 /
dec 105.51 / wall 2855.5 ms (static KV, resident).

### Drafter comparison at 128K static KV K=7 (split classes)

| drafter | format | sample decode | accept (drafted/accepted/rounds) | greedy decode | greedy accept | greedy hash |
|---|---|---:|---:|---:|---:|---|
| RadixArk Qwen4-35B-A3B-Dflash2 | 81 tensors, identical keys/shapes; config sha `62812584d0cb`; model sha `50dd263e...` | 78.75 | 78.8% (33/26/5) | 69.88 | 80.65% (31/25/6) | `6526990be5a9` |
| IncoAI Qwen4-35B-A3B-DFlash2 | 81 tensors, identical keys/shapes; config sha `62812584d0cb`; model sha `9b707b7f...`; Apache-2.0 | 66.56 | 83.3% (30/25/5) | 70.74 | 80.65% (31/25/6) | `6526990be5a9` |

IncoAI loads with no loader change (same DFlash2 card, same 5x2048 window, same taps), greedy parity
is lossless and VRAM is identical (15.01 GiB). Acceptance on the single 128K sample is higher
(83.3% vs 78.8%) but adaptive K drafted fewer tokens (30 vs 33) and decode was lower (66.6 vs 78.8);
greedy was a tie (70.7 vs 69.9). No clear win, so RadixArk stays recommended; Inco's card only claims
40,960-token evaluation and not full 128K.

### Rejected / probes

- **KV quant variants (k8v4 / int4 / manifold_4b):** all DG2 kernels load and run, greedy 4K hash
  matches int8; at 65K both fit all 256 experts resident (k8v4 0.52 GiB, int4 0.39 GiB KV; sample
  hash `18d287a1cf7b` matches int8) and decode rises 22.93 -> 52.37 (k8v4) / 58.16 (int4) tok/s.
  However the DG2 prefill kernels are ~2.3x slower: prefill 572 tok/s / 113.5 s TTFT vs int8 split
  1321 tok/s / 49.2 s (wall 114 s vs 50.6 s for 32 tokens). Rejected for default long-context
  latency; full PPL gate was not run because prefill regression alone disqualifies.
- **`XE_MOE_ROUTE_OVERLAP=1`:** 32K DFlash K3 decode 55.57 vs 58.37 tok/s (-4.8%, hash unchanged);
  keep off.
- **`--moe-cache-policy per-layer|rrip` / hot-profile:** after class split decode hit is already
  99.6-100% and misses <0.6/token; no room for policy gain; full pinned host mirror remains 12.30 GiB
  (no tier-3 reads) in every run.
- **IncoAI drafter:** rejected as no measurable decode win on our 128K workload (see table).

### Verification

Parity: 128K greedy plain == DFlash K3/K5/K7 == IncoAI K7 (`6526990be5a9...`), `ndiff=0`; sampled
hashes stable across layouts and split/class changes (`a584...` plain, `9961...` K3, `7fa2...` K5/K7,
`18d287...` 65K, `039f...` 32K). `tests/audit_static.py` PASS; 9 CPU suites (`moe_residency`,
`xedraft_contract`, `dflash_ext/w4`, `qwen4_dflash2_tp`, `i8_tiers_and_prefix`, `qwen4_prefill_opt`,
`bandwidth_drafting`, `xedraft_loader`) PASS. No kernel changes; T18 pack, no OOM/DEVICE_LOST.
Recommendations: on A770M use int8 static KV (auto), class split, full pinned host mirror, DFlash K7
for long context (`--dflash-k 7`), and `--prefill-chunk 1024` at max_seq 65536 for non-draft long
context; at 128K DFlash K7 gives ~79 tok/s fresh decode (~42-48s prefill per32K with static KV).

## T21: opencode agent workload, 65K residency band and follow-ups

Local A770M (`card1`/`renderD129`, pci 0x5690, `acm_g10`), Docker only, one GPU client, no
remote hosts used. Kernel pack unchanged from T18.

### Accepted changes

- **T21-1: Keep plain Qwen4 auto prefill chunk 1024 at 64K max_seq:** on 15-20 GiB cards (15.11 GiB
  visible), with no explicit `--prefill-chunk`, plain Qwen4 now keeps `chunk = 1024` in the band
  `49152 < max_seq <= 65536` instead of raising it to 2048. `<= 49152` and `> 65536` still use
  2048, an explicit `--prefill-chunk` and `XE_QWEN4_AUTO_CHUNK=0` are unchanged, and the DFlash
  path is unchanged. At `max_seq = 65536` the 2048-row chunk needs ~120 MiB more scratch, which
  evicts one expert slot per layer (K255/256, partial cache, graph replay off); 1024 keeps all
  256 experts resident with graph replay on.

| max_seq 65536, prompt 65K | old auto (2048) | new auto (1024) | delta |
|---|---:|---:|---:|
| MoE / graph | K255/256 partial, replay off | resident 256/256, replay on | - |
| prefill tok/s | 1389.1 | 1294.0 | -6.8% |
| TTFT s | 46.81 | 50.25 | +7.3% |
| decode tok/s | 23.02 | 58.77 | +155% |
| wall s (gen128) | ~52.33 | ~52.41 | parity |
| VRAM GiB | 15.05 | 14.94 | -0.11 |

Parity: greedy 65K hash `18d287a1cf7b` matches old vs new; all three sample gen128 `text_sha256`
values are identical old vs new; parity 29/512/4096 hashes `7708ba08a67e` / `e30276de3d33` /
`978c3bbfdc5e` are identical; 32K sample hash `039f0a60241d` and 131K sample hash `a584769efd46`
are unchanged; T20 131K DFlash K7 startup is unchanged (K231/256).

- **T21-6: Replay partial-MoE commit graphs on DG2:** decouple commit-list graph replay and deferred
  submission from the partial MoE step-graph disable. In a partial MoE cache the target verify step
  graph stays off because slot ids depend on the current router output, but commit lists (GDN conv
  + state update, PLE ring/token history) carry no MoE routing and no host-dependent ids. New
  `partial_commit_graph_` / `commit_graph_replay_ok()` (enabled by default in partial MoE through
  strict `XE_PARTIAL_COMMIT_GRAPH`; `=0` opts out) gates `commit_verify`, `commit_verify_batch` and
  `submit_commit_async`. It stays disabled whenever graph replay is disabled by `XE_NO_GRAPH`, a
  profile, UE, TP or PP. `warmup_graphs` records only commit graphs `n=1..max_m` in partial MoE
  (2-3 ms startup, separate startup line); the resident path and all kernels/math are unchanged.
  Ordering: the commit body has no MoE routing; every commit / commit-batch list starts with a
  barrier; the replay queue runs in order commit -> ingest -> propose; the next immediate verify
  starts with a barrier/drain; existing staging guards/drains protect pinned buffers. No extra VRAM.

  A/B at 131K DFlash adaptive K7, partial MoE K=231/256, opencode 45K workload (n=3 medians):

  | arm | env0 opt-out | default on | delta |
  |---|---:|---:|---:|
  | sample tok/s | 42.85 | 43.65 | +1.87% |
  | sample step ms | 74.31 | 72.91 | -1.88% |
  | sample effK / accept / wall ms | 5.796 / 37.71% / 21241.9 | 5.767 / 37.85% / 20848.0 | - |
  | greedy tok/s | 42.44 | 43.19 | +1.77% |
  | greedy step ms | 73.56 | 72.21 | -1.84% |
  | greedy accept / wall ms | 37.66% / 28382.3 | 37.92% / 27899.1 | - |

  Parity: 29/512/4096 hashes `7708ba08a67e` / `e30276de3d33` / `978c3bbfdc5e` are identical;
  opencode greedy full output is byte-identical default vs opt-out (3/3 runs, 1184 tokens, text
  sha `fa5d9c87`, reasoning `b4657b13`, canonical tool call `0ba4bd03`); a multi-slot partial-MoE
  `commit_verify_batch` test produces the same output SHA; 131K plain/DFlash startup is identical
  except the partial commit warmup line (0.4 / 2.4-2.9 ms). `audit_static` PASS, 8/8 CPU suites
  PASS, no OOM/DEVICE_LOST.

### opencode workload diagnostic (no code change)

Exact opencode request shape was captured with a temporary proxy: `stream=true`,
`stream_options.include_usage=true`, `max_completion_tokens=4096`, 12 tools, no sampling
overrides (model-card `T=1.0, top_p=0.95, top_k=20`), and a message carrying
`reasoning_content`/`tool_calls`. Reconstructed agentic turn context: 45,019 tokens.

| arm | sampled decode tok/s | sampled accept / effK / step | greedy decode tok/s |
|---|---:|---|---:|
| DFlash adaptive K7 | 44.78 | 40.92% / effK 5.75 / 74.7 ms | 42.09 |
| DFlash fixed K7 | 40.50 | 30.71% | 40.18 |
| DFlash fixed K5 | 41.91 | 40.58% | 41.55 |
| DFlash fixed K3 | 38.50 | 51.15% | 39.68 |
| plain 131K | 23.01 | - | 23.13 |
| plain 65K resident | 59.04 | - | 59.81 |

Greedy output is token-identical across DFlash branches. Acceptance is domain-dependent (~53%
for draft depths 1-3, ~19% for 4-5, ~6% for 6-7); adaptive K is near-optimal and the B70
verify-cost priors are calibrated online by EMA, so no code change is justified. Recommend
keeping 131K adaptive K7; optional plain resident 65K when sessions stay under 60K.


### Probes and rejected changes

- **T21-2 async cached prefill (rejected):** `XE_MOE_PREFILL_ROUTE_ASYNC=1` at 128K plain (n=2
  medians) gave prefill `1286.16 -> 1274.57 tok/s` (-0.90%) and TTFT `101.887 -> 102.818 s`.
  Only the shared expert (~1.34 ms/layer) can overlap; the rest is already BCS-pipelined.
  Reverted, no option kept.
- **T21-3 selective 256-GRF XeBit3 MoE probe (rejected):** on opencode 45K DFlash K7 (n=3),
  sample step worsened `74.49 -> 76.87 ms` and greedy decode `42.37 -> 40.71 tok/s` (-3.9%),
  with unchanged parity. 128-GRF is better.
- **T21-4 partial-131K bottleneck analysis:** graph off + ~800 eager launches/step + 40 blocking
  router readbacks/syncs. Hit-only step graph is not viable for DFlash K7 (0.49-0.60 misses/row);
  see the T21-5 int4 recipe and the accepted T21-6 commit replay.
- **T21-5 KV int4/k8v4 config probe @131K:** only plain `--kv-quant int4 --prefill-chunk 512`
  fits all 256 experts resident with graph replay on (15.01/15.11 GiB). On opencode 45K it gives
  sample decode `58.66 tok/s` (+37% vs DFlash int8 `42.75-44.78`, +155% vs plain int8 `23.01`),
  but cold prefill is `551.7 tok/s` / TTFT `81.6 s` (~2.4x slower than int8 `1329 tok/s` /
  `33.9 s`); warm TTFT `1.00 s`. Other arms: k8v4 `20.96`, DFlash K7 int4 `41.20` / k8v4 `37.63`.
  29/512/4096 parity matches, but opencode greedy output differs because int4 KV is lossy.
  Therefore opt-in recipe only for warm-prefix agentic sessions; default remains int8 DFlash K7.
- **T21-7 IGC #503 in-place 8x8 DPAS stress audit (no code change):** toolchain `intel-ocloc
  26.05.37020.3-1` / `libigc2 2.28.4-4`; T18 `qwen4_dg2_sg8_acm_g10.bin` is byte-identical to a
  fresh `-device acm-g10` build, and the dummy DPAS `Wa_18023229625` appears in the native
  acm-g10 pack (QSA PV, GDN WY, indexer, hf_dpas, xebit3, MoE tile128, q4df i8). Minimal 10 SG8
  kernels x 100000 launches each with host readback+compare: 10/10 PASS, 0 mismatches for
  `0x5690.bin` / native acm-g10 / `.spv`; native-pack QSA/GDN 200 stress repeats 0/199 diff,
  xebit3 0/22 fail, dflash 26/26 pass. Not reproduced on local A770M with this IGC/driver; no
  broad workaround applied.
- **T21-8 quick probes (measurement-only, rejected):** `XE_IDX_KPACK=1` on 128K plain prefill
  (n=2) gave `1285.30 -> 1296.85 tok/s` (+0.90%), TTFT `101.958 -> 101.049 s`, hashes exact ->
  neutral/reject (<1.5-2% threshold). `XE_L0_SPIN_SYNC=1` on opencode 45K DFlash K7 gave
  +0.14-0.19% tok/s with step -0.18-0.21% -> reject. Step profile @131K: target verify 94.1%
  (~68.0 ms), drafter propose 5.7% (~4.1 ms), post 0.2%; host decode sync 61.8 ms/round
  (85.2%), host submit/enqueue 10.6 ms/round (14.6%), rest <0.2% -> remaining big lever is
  verify partial/no-graph (per-layer split graphs), not draft/K.
- **T21-9 probes:** DFlash adaptive K7 `max_seq` 65536 vs 131072 on opencode 45K (n=3): sample
  `43.62 vs 43.65 tok/s` (-0.07%), step `72.97 vs 72.91 ms`; greedy `43.24 vs 43.19 tok/s`
  (+0.12%), step `72.18 vs 72.21 ms`; prefill/TTFT -2.4-2.8% (K245 vs K231, H2D 16.8 vs
  28.5 GiB), greedy output/parity identical -> lossless opt-in for sessions <60K, decode neutral.
  `XE_ADAPTIVE_K_U=1` @131K greedy step `72.21 -> 73.04 ms` (+1.15%), tok/s `43.19 -> 42.74`
  (-1.04%) -> reject. Plain int8 65536 auto chunk 1024 confirmed 58.77 tok/s decode / 1279.6
  prefill / TTFT 50.81 s / resident 256/256 graph on.

### External scan / follow-up check

- Ideas `#33879` (mixed stream) and `#34208` (device taps) are already implemented.
- `#33836` sparse QSA prompt is already active above 2051 tokens.
- `#33946` layer-major host MoE is already the plain path; still a candidate for DFlash host-MoE.
- `#146` tree verify is too heavy for DG2.
- IGC `#503` in-place DPAS audit is covered by T21-7 (no code change).
