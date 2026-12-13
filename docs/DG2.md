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
- **27 of 27 kernel modules now build for `acm_g10`** (and the two Xe2 targets
  are unchanged). Spills remain in a few big-tile kernels: `xe2_ops` 8/64
  (worst 4192 B), `qwen3_verify_shared_kv` 1/1 (8192 B), `qwen4_dflash2` 2/29,
  `xebit3_kernels` 2/11 (3168 B); everything else is 0-spill.

## The blocker: Xe2 LSC 2-D block I/O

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

Next steps:

1. first-token run with a XeBit tier (4.3 = 16.24 GiB, streams cold experts;
   3.255 bpw ≈ 12.3 GiB fits fully),
2. numeric validation per module against `tests/`,
3. remove the remaining spills (xe2_ops 8/64, kv_verify 1/1) - they matter for
   decode throughput, not correctness.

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
