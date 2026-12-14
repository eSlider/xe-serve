# DG2 / Xe1 (Arc A770, A770M, A750, A580) port status

This fork adds an `acm_g10` target so the engine can run on DG2 silicon, which
the upstream project does not support. Work in progress.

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
- **27 of 27 kernel modules now build *and load* for `acm_g10`** (the two Xe2
  targets are unchanged). Loading is verified per module with a bare Level Zero
  probe (`zeModuleCreate` + `zeModuleGetKernelNames`): 27/27 `ZE_RESULT_SUCCESS`.
  Spills remain in some big-tile kernels (`hf_decode_fused_m2..m8` up to 12 KiB,
  `qwen4_moe_w3a8_*` ~12 KiB, `qwen4_ops` 11/144, `qwen4_moe_kernels` 12/86);
  they cost throughput, not loading. The engine's zero-spill gate rejects them
  unless `XE_ALLOW_KERNEL_SPILLS=1` is set (diagnostics switch).
- The server boots on an A770M and serves the HTTP API:
  ```
  $ curl -s http://127.0.0.1:8000/v1/models
  {"object":"list","data":[{"id":"model","object":"model",...,"max_model_len":8192}]}
  ```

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

## Bring-up bug 3 (open): NaN in the first decode step

Prefill works (finite router logits for all 40 layers, see the numbers below);
the first **decode** step produces `NaN` and the engine fails closed:

```
{"error":{"message":"Fail-closed: router produced expert id 9999 outside [0, 256)",...}}
```

`9999` is the router top-k kernel's "no candidate" sentinel, i.e. the logits were
`NaN`. Layer-level probes on the A770M (temporary `XE_DEBUG_*` dumps, not kept)
give two independent producers on the M=1 path:

| config | layer 0 attention out | layer 0 MoE out |
|---|---|---|
| default (XMX dense) | `NaN` (`4f53ffff...`) | `NaN` |
| `XE_QWEN4_XMX_DENSE=0` | finite (`-0.084, 0.013, -0.030`) | `NaN` |

- default: the XMX M=1 4-bit GEMV (`qwen4_x4_bf16_dpas_m1_sk4_n2`,
  `qwen4_x4_bf16_dpas_m1_sk16_n1`) returns `NaN` for a finite input, so the GDN
  output is `NaN` before the MoE runs.
- `XE_QWEN4_XMX_DENSE=0` (non-XMX `qwen4_x4_dec_prerot_m1`): attention is fine,
  the MoE input (`router_in`) is finite, and the MoE output is `NaN` - so the
  routed-expert decode kernels are a second, independent producer.
- ruled out: KV quant (`--kv-quant bf16` identical), the fused router
  (`XE_NO_MOE_ROUTER_FUSE=1`), the fused GDN core (`XE_NO_GDN_FUSED_M1=1`),
  `--dpas-m1`, `XE_NO_D1B`, `XE_NO_GDN_L2_PIPE`,
  `XE_NO_GDN_FUSED_W4_ACTQ`, `XE_GDN_SSTATE=bf16`, `XE_MOE_NO_ZEX_IMPORT`,
  `XE_MOE_BF16_XMX=0`, 128-GRF rebuilds of `qwen4_ops`/`qwen4_moe_kernels`
  (replacing the 256-GRF modules). Spills are not the cause: the failing
  `qwen4_x4_bf16_dpas_m1_sk4_n2` has zero spill.
- the MoE slot cache is fine: the engine canary loads all 256 experts into two
  slot windows and they compare bit-identical.

A longer prompt (2556 characters) additionally brought the device down once:
`Level Zero error 0x70000001 in sync` (`ZE_RESULT_ERROR_DEVICE_LOST`), followed
by `0x70000003` (`OUT_OF_DEVICE_MEMORY`) on every later request in that context.
Both were reproduced only in the long-prompt run; the 29-token prompt is stable.

Next steps: per-kernel CPU references for the two families above, following the
`tests/test_qwen38_kernels_gpu.cpp` pattern (load kernel, compare against a CPU
model of the 4-bit packing), starting with `qwen4_x4_bf16_dpas_m1_sk4_n2` and
`qwen4_moe_x4_gu_sh` / `qwen4_moe_x4_dn`.

## Measured throughput (prefill only)

`XE_SERVE_PROFILE=1` prints one summary line per step; the decode step never
completes, so only prefill can be measured. 29-token prompt
("Say hello in one short sentence."), `--kv-quant int8 --max-seq 8192
--moe-cache-slots auto --moe-host-gb 14`, A770M, 3 consecutive requests:

```
[PROFILE M=29 b=0] tot=1569.28ms | PLE=4.78 HC=134.98 GDN=83.35 QSA=23.60 MoE=1320.94 LMH=1.63
[PROFILE M=29 b=0] tot=1319.76ms | PLE=4.49 HC=74.82 GDN=64.49 QSA=18.34 MoE=1157.09 LMH=0.53
[PROFILE M=29 b=0] tot=1316.85ms | PLE=4.50 HC=73.80 GDN=64.30 QSA=18.29 MoE=1155.43 LMH=0.53
```

=> prefill **18.5 tok/s cold, 22.0 tok/s warm** at 29 tokens of context.
95% of the time is the MoE (experts stream from host RAM); this is a
29-token measurement, not a 1k-2k context benchmark, and no decode tok/s exists
yet because the first decode step is the open `NaN`.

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
  -v /path/to/xebit3-qwen4:/model:ro -v /path/to/xebit3-ple:/ple:ro -v /tmp/xehp:/hp \
  -v $PWD/kernels:/kernels:ro \
  xe-serve:dg2 serve --model /model --kernels /kernels --device 0 \
  --ngram-table /ple/ngram_lm4_row128.bin \
  --moe-cache-slots auto --moe-host-gb 14 --moe-hot-profile /hp/qwen4.xeh1 \
  --kv-quant int8 --max-seq 8192 --no-vision --port 8000
```

`--device 0` must be the discrete card - the log line
`[L0] Device 0: ... (pci=0x5690, ... arch=acm_g10 ...)` confirms it. Do not run
another GPU client (llama.cpp/ollama) at the same time.
