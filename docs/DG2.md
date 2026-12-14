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

## Bring-up bug 2 (open): NaN in the first decode step

With every module loading, a chat request prefills fine but the first decode step
is `NaN` and the engine fails closed:

```
{"error":{"message":"Fail-closed: router produced expert id 9999 outside [0, 256)",...}}
```

`9999` is the router top-k kernel's "no candidate" sentinel, i.e. the router
logits were `NaN`. Measured on the A770M (`XE_DEBUG_ROUTER=1` instrumentation,
not kept in the tree):

- router logits `ffff` (bf16 NaN) for every expert; router weights finite.
- the MoE input `d_mixed_` is already finite (`-0.50, -0.13, 0.23, ...`), the MoE
  output `d_blk_out_` is `NaN`, so layer 0's routed experts are the producer.
- the layer-0 GDN decode kernels are fine with the non-XMX dense path
  (`XE_QWEN4_XMX_DENSE=0`: `qkvz = 0.146 -5.77 0.036 ...`), and the XMX M=1
  dense GEMV `qwen4_x4_bf16_dpas_m1_sk4_n2` (N=12288, K=2048) returned `NaN` for
  the same finite input - so at least two DG2-compiled decode kernels are wrong,
  not one.
- KV quant is not involved (`--kv-quant bf16` behaves the same), and neither is
  the MoE cache: the engine's slot canary loads all 256 experts into two slot
  windows and they compare bit-identical.

So the remaining gap is numeric, per-kernel, on the M=1 decode path. Next steps:

1. validate the DG2 decode kernels one by one against CPU references
   (`tests/` + `--verify-w4a8`), starting with the MoE expert kernels
   (`qwen4_moe_w4a8_*`, `qwen4_x4_dec_prerot_m1`) and
   `qwen4_x4_bf16_dpas_m1_sk4_n2`;
2. then the same for the prefill path (prefill currently produces finite router
   ids, so its attention/GDN/HC are good, but its experts are the same family);
3. only then measure tok/s.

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
