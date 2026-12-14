# DG2 XeHP/SG8 DPAS oracle and kernel audit

Follow-up to `docs/DG2.md` bring-up bug 3. Question: can the **Xe-HPG (DG2)
`int`/`int8` A-operand DPAS overloads** in `reqd_sub_group_size(8)` kernels be
used as the DG2 workaround for the Xe2 (`short`/`short8` A) overloads that IGC
drops?

Short answer: **yes in SG8 kernels, no inside SG16 kernels.** The SG8 path is
numerically exact for bf16/fp16 M=1/M=8 and int8 k32, but every engine DPAS
kernel is written for SG16 and must be ported to SG8 (or replaced by FMA). The
SG16 kernels cannot be repaired by swapping the overload.

## Oracle

`tests/dg2_dpas_xehp_oracle.sh` (A770M `pci=0x5690` only, Docker; host
`tests/dg2_dpas_xehp_oracle_host.cpp`, kernels
`tests/dg2_dpas_xehp_oracle.cl`). Every case is checked against a CPU model of
the full matrix product, plus the `-384.0` sanity dot and a nonzero accumulator
test.

Exit code 0 means all SG8 checks pass. SG16 runs the same checks as diagnostics
and currently fails as expected on IGC 2.28.4.

### Numeric result (Arc A770M, PCI 0x5690, intel-ocloc 26.05.37020.3, libigc 2.28.4)

| shape | kernel | sanity -384 | acc +3 | CPU layout model | emitted |
|---|---|---|---|---|---|
| bf16 M=1 SG8 | `x_bf16_m1_sg8` | PASS 8/8 | PASS | PASS 8/8 | `dpas.8x1 (8\|M0)` |
| fp16 M=1 SG8 | `x_f16_m1_sg8` | PASS 8/8 | PASS | PASS 8/8 | `dpas.8x1 (8\|M0)` |
| bf16 M=8 SG8 | `x_bf16_m8_sg8` | PASS 64/64 | PASS | PASS 64/64 | `dpas.8x8 (8\|M0)` |
| fp16 M=8 SG8 | `x_f16_m8_sg8` | PASS 64/64 | PASS | PASS 64/64 | `dpas.8x8 (8\|M0)` |
| int8 k32 M=8 SG8 | `x_i8_m8_sg8` | PASS 64/64 | PASS | PASS 64/64 | `dpas.8x8 (8\|M0)` |
| bf16 M=1 SG16 | `x_bf16_m1_sg16` | FAIL lanes 8..15 = 0 | FAIL | n/a | one 8-wide dpas |
| fp16 M=1 SG16 | `x_f16_m1_sg16` | FAIL lanes 8..15 = 0 | FAIL | n/a | one 8-wide dpas |
| bf16 M=8 SG16 | `x_bf16_m8_sg16` | FAIL slots 4..7 = 0 | FAIL | n/a | one 8-wide dpas |
| fp16 M=8 SG16 | `x_f16_m8_sg16` | FAIL slots 4..7 = 0 | FAIL | n/a | one 8-wide dpas |
| int8 k32 M=8 SG16 | `x_i8_m8_sg16` | FAIL slots 4..7 = 0 | FAIL | n/a | one 8-wide dpas |

The SG16 failure is the same in both bf16 and fp16 and in int8: inside a
`reqd_sub_group_size(16)` kernel IGC emits a single `(8|M0)` dpas and writes
only half the result:
- M=1: lanes 0..7 get the right value, lanes 8..15 keep the accumulator;
- M=8 / int8 k32: slots 0..3 of 8 are written for every lane, slots 4..7 keep
  the accumulator (with B lanes `b` and `b+8` aliased).

So an SG16 engine kernel cannot be fixed by only changing the overload/intrinsic
name; it must become an SG8 kernel.

### Exact SG8 operand/result layout

All 32-bit words hold two 16-bit values with the **first (lower-k) value in the
low half**, second in the high half.

16-bit (`intel_sub_group_{bf16,f16}_bf16_matrix_mad_k16(int/int8, int8, float)`),
M=1, N=8, K=16, result scalar float per lane:
- `A` (int, one per lane `l`): low half = `A[k=2l]`, high half = `A[k=2l+1]`.
- `B` (int8, 8 words per lane `c`): word `w` low = `B[k=2w, c]`, high =
  `B[k=2w+1, c]` (lane `c` is output column `c`, N=8).
- `C` lane `c`: `sum_{k=0..15} A[k] * B[k, c]`.

16-bit M=8, N=8, K=16, result float8 per lane:
- `A` (int8, 8 words per lane `l`): word `m` low/high = `A[row m, k=2l]`,
  `A[row m, k=2l+1]` (lane = k pair, word = M row).
- `B` (int8, 8 words per lane `c`): word `w` low/high = `B[k=2w, c]`,
  `B[k=2w+1, c]` (lane = N column, word = k pair).
- `C` lane `c`, float element `m`: `sum_k A[m, k] * B[k, c]`.

int8 k32 (
`intel_sub_group_i8_i8_matrix_mad_k32(int8, int8, int8)`), M=8, N=8, K=32,
result int8 (8 int32) per lane:
- `A` (int8, 8 words per lane `l`): word `m`, byte `b` (little endian, low byte
  first) = `A[row m, k=4l+b]` (lane = k quad, word = M row).
- `B` (int8, 8 words per lane `c`): word `w`, byte `b` =
  `B[k=4w+b, c]` (lane = N column, word = k quad).
- `C` lane `c`, int element `m`: `sum_{k=0..31} A[m, k] * B[k, c]`.

For SG8, `dpas.8x1` is M=1/N=8/K=16; `dpas.8x8` is M=8/N=8/K=16 (16-bit) or
M=8/N=8/K=32 (int8).

## Kernel audit

### What the engine actually emits on DG2 today

Disassembling all 27 `*_acm_g10.bin` modules (1038 kernels) built with the
current tree and toolchain:

```
grep -l dpas <every .text.*.asm>  -> 0 files
```

**No engine kernel emits a single `dpas` on DG2.** Every call site in the tree
(695 `matrix_mad` mentions: 529 bf16 k16, 4 fp16 k16, 161 int8 k32 after
template/macro expansion) uses the Xe2 SG16 overload style (`short`/`short8` A).
IGC accepts and drops those on DG2, leaving the accumulator at its initial
value. The previously reported "int8 k32 emits half the accumulator" was the
oracle's direct `int8`-A probe in an SG16 kernel; the engine's int8 kernels pass
a `short8` A and get zero dpas.

All DPAS kernels that matter for Qwen4 are SG16 (`intel_reqd_sub_group_size(16)`)
and therefore broken on DG2 as-is:

| module | DPAS kernel families | DG2 status |
|---|---|---|
| `xebit3_kernels.cl` | `xebit3_dpas_m8/m16_sk4`, `xebit3_dpas_m32/m64/m128/m256` (int8 k32, short8 A) | broken (0 dpas) |
| `qwen4_moe_kernels.cl` | `qwen4_moe_w3a8_dpas_tile64/128`, `qwen4_moe_w3a8_gu_silu_had128_actq8_i512/i640`, `qwen4_moe_w4a8_*`, `qwen4_moe_x3/x4_*_fast`/`_sh`/`_bf16_xmx_grp*` (bf16 k16, short A) | broken (0 dpas) |
| `qwen4_ops.cl` | `qwen4_qsa_indexer_score_xmx_bf16[_nb4]`, `qwen4_qsa_xmx_prefill_v2*` (via `qsa3_prefill`), `qwen4_gdn_wy_prep_c64`, `qwen4_gdn_wy_recur_c64[_bf16s][_v2]`, `qwen4_gdn_conv_wy_prep_c64`, `qwen4_gdn_step_pipelined_bf16s`, `qwen4_bf16_gemm_xmx_v2`, `qwen4_bf16_linear_xmx_bf16`, `qwen4_i8_gemm_xmx_fast`, `qwen4_hc_*_i8_*`, `qwen4_lm_head_i8_vnni_dpas`, `qwen4_x4_bf16_dpas_*` | broken (0 dpas) |
| `qwen4_kv_manifold.cl`, `qwen4_kv_int4.cl` | `qwen4_qsa_xmx_prefill_v2_m*`, `qwen4_qsa_xmx_prefill_v2_i4`, `qwen4_qsa_sparse_s1_ki8_vmf4` | broken (0 dpas) |
| `qwen4_i8_tiers.cl` | W8A16/8-row decode + prefill kernels | broken (0 dpas) |
| `qwen4_dflash2.cl`, `qwen3_dflash2.cl`, `dflash_xmx.cl` | drafter DPAS kernels | broken (0 dpas) |
| `hf_int4_kernels.cl` (Gemma/other families), `xe2_ops.cl`, `qwen4_vision.cl`, `qwen4_multislot.cl` | bf16/f16/int8 XMX kernels for other models | broken (0 dpas) |

Safe (no DPAS) paths that already exist:

- Qwen4 XeBit3 dense M=1 decode: `xebit3_decode_fused_m1` (SIMT).
- XeBit3 MoE decode with `XE_NO_MOE_DEC_FAST=1`: `qwen4_moe_x3_gu_silu_prerot`,
  `qwen4_moe_x3_down_red_prerot`, `qwen4_moe_xebit3_pair_had128_bf16`.
- GDN M=1 decode: `qwen4_gdn_decode_core_m1` (SIMT FMA).
- KV int8 attention decode: `qwen4_attn_gqa_i8_d256`,
  `qwen4_qsa_sparse_attn_stage1_i8`; indexer score decode uses
  `qwen4_qsa_indexer_score_f32` when `score_stride < 1024`.
- LM head decode: `lm_head_bf16_gemv_softcap`; PLE: `qwen4_bf16_gemv_s*`.

Broken paths that block a correct completion on Qwen4 XeBit3 (`--kv-quant int8`):

- **Prefill** dense XeBit3 linears: `xebit3_dpas_m*` (M=2..8 uses m8/m16 with
  2x rows; M>8 uses m16/m32/m64/m128/m256).
- **Prefill** MoE: `qwen4_moe_w3a8_dpas_tile64/128` and
  `qwen4_moe_w3a8_gu_silu_had128_actq8_i512/i640`.
- **Prefill** attention: `qwen4_qsa_xmx_prefill_v2_i8` / `_v2` (`qsa3_prefill`,
  bf16 k16 PV/QK DPAS), indexer `qwen4_qsa_indexer_score_xmx_bf16[_nb4]`.
- **Prefill/verify** GDN: `qwen4_gdn_wy_prep_c64`, `qwen4_gdn_wy_recur_c64_bf16s`,
  `qwen4_gdn_step_pipelined_bf16s`.
- **Prefill** LM head: `lm_head_bf16_xmx_f32`.
- **Decode** with default fast MoE (`XE_NO_MOE_DEC_FAST` unset):
  `qwen4_moe_x3_gu_silu_prerot_fast`, `qwen4_moe_x3_down_red_prerot_fast`.

## Minimal fix path (SG8 port)

The SG8/XeHP path is viable but is a kernel-family port, not a one-line
workaround. Each SG16 kernel must run as `intel_reqd_sub_group_size(8)` with
half-width column tiles and two subgroups/launches per former 16-lane tile:

1. **Operand mapping**:
   - bf16/fp16 M=1 (`short a` -> `int av`): pack `A[2l], A[2l+1]`; B stays
     `int8` per column lane; 8 columns per subgroup instead of 16.
   - bf16/fp16 M=8 (`short8 a` -> `int8 av`): pack rows into words; lane `l`
     owns k pair `2l`; B layout per column only changes lane fan-out
     (8 columns, not 16).
   - int8 k32 (`short8 a` -> `int8 av`): A lane `l` word `m` = the 4 int8 k
     values `4l..4l+3` for row `m`; B lane `c` word `w` = k quad `4w..4w+3` of
     column `c`; result lane `c` word `m` = row `m`.
2. **Tile geometry**: SG16 kernels assume 16 lanes cover 16 columns
   (`n0 = (gid * WG_N + sg)*16`, `intel_sub_group_block_read_*16*`, SLM arrays
   `[..][16]`). SG8 doubles the subgroup count for the same work-group size,
   halves the column tile to 8 (`*8` block-read variants or two reads per
   old tile), and changes SLM reduction arrays from `[16]` to `[8]` (or doubles
   `K_SPLIT`/subgroup slots). The 2-D block-IO shim in `kernels/dg2_block_io.h`
   already has the 8-lane-compatible primitives but the kernels' `x1c`/`x2c`
   reads must be re-indexed for the 8-lane subgroup.
3. **Minimal prefill-first order** (decode already has safe SIMT fallbacks
   listed above):
   - `kernels/xebit3_kernels.cl`: convert `DEFINE_XEBIT3_DPAS_SMALLM_SLM`,
     `DEFINE_XEBIT3_DPAS_TALL`, `DEFINE_XEBIT3_DPAS_TALL128`,
     `xebit3_dpas_m256_n256` to SG8 + XeHP int8 layout; keep the existing
     `xebit3_decode_fused_m1` for M=1. Update launch grids/local sizes in
     `src/qwen4_model.cpp` (`launch_linear` bits==3 branch) and
     `src/qwen3_hybrid_model.cpp` if the hybrid path is needed.
   - `kernels/qwen4_moe_kernels.cl`: port
     `qwen4_moe_w3a8_dpas_tile64_bf16`, `qwen4_moe_w3a8_dpas_tile128_bf16`,
     `qwen4_moe_w3a8_gu_silu_had128_actq8_i512/i640`; port or disable
     `qwen4_moe_x3_*_prerot_fast` (fallback already works with
     `XE_NO_MOE_DEC_FAST=1`). Update `launch_moe` in `src/qwen4_model.cpp`.
   - `kernels/qwen4_ops.cl`: port `qsa3_prefill` used by
     `qwen4_qsa_xmx_prefill_v2` / `_v2_i8` (and kv manifold/int4 variants if
     kept), `qwen4_qsa_indexer_score_xmx_bf16[_nb4]`,
     `qwen4_gdn_wy_prep_c64`, `qwen4_gdn_wy_recur_c64_bf16s`,
     `qwen4_gdn_step_pipelined_bf16s`; update their launch geometry in
     `src/qwen4_model.cpp`.
   - `kernels/xe2_ops.cl`: `lm_head_bf16_xmx_f32` for prefill (or force the
     existing GEMV path for M <= 32).
   - `src/l0_runtime.cpp` spill gate stays as is (`XE_ALLOW_KERNEL_SPILLS=1`
     for bring-up).
   - Add a per-kernel numeric oracle (like the two committed DG2 oracles) for
     the ported `xebit3_dpas_m*` int8 kernel and one bf16 kernel before wiring
     the engine.

Estimated scope: ~10–15 kernel bodies plus launch geometry in
`src/qwen4_model.cpp`; larger than a minimal patch, so no engine change is in
this commit.

## Build verification

Full kernel build for all three targets in an ocloc container (matching the
Dockerfile builder packages):

```bash
KERNEL_DEVS=bmg_g21,bmg_g31,acm_g10 KERNEL_GATE_FREE_DEVS=acm_g10 \
  ALLOW_MISSING_KERNELS=1 bash kernels/build_all.sh
```

Result: 27/27 modules built, 0 `[SKIP]`, expected DG2 gate warnings/spills only
(`xe2_ops` 62/64, `xebit3_kernels` 11/12, `hf_int4_kernels` 74/75,
`qwen4_kv_manifold` 26/27, `qwen4_moe_kernels` 86/88, `qwen4_i8_tiers` 31/37).
