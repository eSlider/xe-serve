# Quantizing & Converting Models for `xe-serve` (`XeBit` Pipeline)

> Complete, reproducible quantization, tier-cutting, PLE N-gram export, Vision extraction, and verification guide for `xe-serve v0.5.0` (`Qwen4-35B-A3B` 4-tier `XeBit4.3` → `XeBit8.6` ladder).

> **`v0.15.0`:** open EXL3 (`mul1`) checkpoints load directly with no conversion. To make or pick one, use [`EXL3-CONVERSION-GUIDE.md`](EXL3-CONVERSION-GUIDE.md); this page covers the XeBit pipeline.

All conversion scripts live in [`tools/`](../tools/) and are standalone Python CLIs requiring only `torch`, `numpy`, and `safetensors`:

| Tool | Purpose | Output |
|---|---|---|
| [`tools/export_qwen4_ngrams.py`](../tools/export_qwen4_ngrams.py) | Export host-resident PLE N-gram table from BF16 `shard_0..127` | `ngram_int8_row128.bin` (`19.37 GiB`, Format 1) / optional `bf16` / `int4` |
| [`tools/convert_ngram_lm4.py`](../tools/convert_ngram_lm4.py) | Compress `INT8_ROW128` PLE table to 4-bit Lloyd-Max codebook | `ngram_lm4_row128.bin` (`9.54 GiB`, Format 3, `20.12 dB` SQNR) |
| [`tools/quantize_qwen4_xebit.py`](../tools/quantize_qwen4_xebit.py) | Hadamard-128 + group-16 GPTQ/RTN quantizer for `XeBit4` & `XeBit3` | Staged `layers/layer_00..39` + `tail_and_mtp` + base `XeBit4` checkpoint |
| [`tools/cut_xebit_tiers.py`](../tools/cut_xebit_tiers.py) | Cut verified `v0.5.0` tiers (`4.3`, `4.9`, `6.1`, `8.6`), extract/bundle Vision & write SHA-256 manifest | Production `XeBit4.3 / 4.9 / 6.1 / 8.6` checkpoint directories |
| [`tools/xe_census.py`](../tools/xe_census.py) | Fail-closed effective bits-per-weight & multi-GPU context fit census | Human-readable & JSON (`--json`) audit report |
| [`tools/repack_gptq_sym4_g64.py`](../tools/repack_gptq_sym4_g64.py) | Lossless repack of a symmetric GPTQ INT4 g64 NemotronH checkpoint (numpy only) | `gptq_sym4_g64` checkpoint (section 1.5) |
| [`tools/quantize_nemotron_h_xebit4.py`](../tools/quantize_nemotron_h_xebit4.py) | Streaming, resumable BF16 NemotronH quantizer (XeBit4 experts, `int8_had128` dense) | `xebit4_mixed` checkpoint (section 1.7) |
| [`tools/quantize_o11y_flash_xebit.py`](../tools/quantize_o11y_flash_xebit.py) | Multi-tier (`XeBit8.6` / `XeBit5.8` / `XeBit4`) BF16 quantizer for dense `qwen3_5` / `Qwen3.8-27B` / `o11y-1-flash` hybrids | `int8_had128_v1` / `xebit_mixed_v1` / `xe2_dpas_native_v1` checkpoint ([guide](O11Y-FLASH-2xB70-GUIDE.md)) |
| [`tools/quantize_o11y_dflash2_xebit4.py`](../tools/quantize_o11y_dflash2_xebit4.py) | `XeBit4` converter for 5-layer `Qwen3.8-27B-DFlash2` drafter + 64K compact target `lm_head` | `--dflash2` + `--dflash2-lmhead` bundle ([guide](O11Y-FLASH-2xB70-GUIDE.md)) |

---

## 1. Architecture & Format Overview

`xe-serve` combines three native Intel Xe2 (Battlemage) weight formats with fail-closed metadata declarations in `config.json` (`quantization_config`). Every module format is declared explicitly and verified at load time — the engine never infers storage formats from filenames or tensor shapes.

### 1.1 Blockwise Hadamard-128 Rotation (`Had128NoPerm`)

Outlier channels in both weights and activations degrade narrow integer grids. Before quantization, projections using `XeBit4`, `XeBit3`, or `int8_had128` apply a contiguous, non-permuted blockwise orthonormal Sylvester Hadamard-128 transform along the input dimension $K$ ($K \bmod 128 = 0$):

$$w'_n = (w_n \odot s_K)\, H_{128}, \qquad x' = (x \odot s_K)\, H_{128}, \qquad H_{128} H_{128}^T = I_{128}$$

Because $H_{128}$ is orthonormal and $s_K \in \{-1, +1\}^K$, the rotated inner product is exact ($w'_n \cdot x' = w_n \cdot x$) while outliers are spread uniformly across each 128-element block.

- **Deterministic sign vectors (`src/hadamard_signs.hpp`):** Generated via C++ `std::mt19937(had_seed * 100003 + K)` with `had_seed = 101`, mapping `(gen() & 1) * 2 - 1` to `int8`.
- **Fail-closed verification:** Every checkpoint writes `quantization_config.hadamard_sign_sha256` for $K \in \{256, 512, 2048, 4096, 8192\}$. Both `tools/cut_xebit_tiers.py` and the C++ runtime reject any checkpoint whose sign SHA-256 does not match bit-for-bit.

### 1.2 `XeBit4` (`hf_int4_g16/1`) & `XeBit3` (`xebit3_g16_v1`) Native Xe2 DPAS Layouts

Both sub-byte formats use **two-stage group-16 quantization** with a per-row FP32 super-scale and a 4-bit integer per-group multiplier:

$$\hat{W}[n, k] = d_{\text{row}}[n] \cdot \big(q[n, k] \cdot u[n, \lfloor k / 16 \rfloor]\big), \qquad u \in \{1, \dots, 16\}$$

- **`XeBit4` (`q in [-8..7]`, stored as `q + 8`):**
  - `<prefix>.q_pack`: `I32` shape `[K // 8, N]` (or `[E, K // 8, N]` for 256 routed experts). Each `uint32` word packs 8 consecutive $K$ elements (`base = 8 * r`) in **Xe2 XMX DPAS interleaved nibble order**: byte $b \in \{0..3\}$ holds `lo = q(base + b) + 8` and `hi = q(base + 4 + b) + 8`.
  - `<prefix>.u_pack`: `U16` shape `[K // 64, N]` (or `[E, K // 64, N]`). Each `uint16` packs four 4-bit `u - 1` group scales for groups `4*r + 0..3`.
  - `<prefix>.d_row`: `F32` shape `[N]` (or `[E, N]`).
- **`XeBit3` (`q in [-4..3]`, stored as `q + 4`, used for `XeBit4.3` MoE `gate_up_proj`):**
  - `<prefix>.q_pack`: `I32` shape `[3 * (K // 32), N]` (or `[E, 3 * (K // 32), N]`). Each 32-element block packs into three `uint32` words: `w_lo0` (low 2 bits of elements `0..15`), `w_lo1` (low 2 bits of elements `16..31`), and `w_hi` (high bit of elements `0..31`).
  - `<prefix>.u_pack` (`U16` `[K // 64, N]`) and `<prefix>.d_row` (`F32` `[N]`) share the exact same layout as `XeBit4`.
- **Solver (`tools/quantize_qwen4_xebit.py`):**
  - **GPTQ mode (`--corpus-pt`):** Runs a layer-streamed BF16 calibration forward pass (including exact Layer-1 PLE N-gram gather), accumulates rotated dense & top-32 probability-weighted expert Hessians, computes exact $U = \operatorname{chol}(H^{-1})^T$ via `2n^3/3` reverse-Cholesky + triangular solve on background CPU threads overlapped with stacked 4-bit + 3-bit batched GPTQ on device, and falls back per-module/per-expert to RTN whenever GPTQ weighted Hessian loss does not beat RTN.
  - **RTN mode (`--rtn-only`):** Calibration-free Hadamard-128 + group-16 grid search over row-scale clipping ratios.
  - **Mandatory round-trip gate:** Every packed tensor is immediately unpacked and checked against its reconstructed float tensor (`max_abs_err <= 1e-4`) before writing to disk.

### 1.3 W8A16 Per-Row & Group-128 INT8 (`int8_had128` & `int8_g128`)

Defined and enforced fail-closed by `src/qwen4_i8_tiers.hpp`. Every W8A16 INT8 module ships **only** two tensors — `<prefix>.i8_weight` (`I8`) and `<prefix>.i8_scale` (`F32`) — with zero conflicting `.q_pack` or `.bias_corr` tensors:

- **`int8_had128` (`group_size = 0, had_block = 128`):**
  - Used for all 40 layers of **Dense GDN/QSA** (`in_proj_qkv`, `in_proj_z`, `out_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`) and **Shared Expert** (`gate_proj`, `up_proj`, `down_proj`) across all 4 `v0.5.0` tiers.
  - Offline: rotate BF16 weights with `Had128NoPerm`, then symmetric per-row quantize $s[n] = \max(|w'_n|) / 127$, $q = \operatorname{clamp}(\operatorname{round}(w'_n / s[n]), -127, 127)$.
  - Shapes: `.i8_weight` `I8 [N, K]`, `.i8_scale` `F32 [N]`. Declared globally via `quantization_config.int8 = {"group_size": 0, "had_block": 128}`.
- **`int8_g128` (`group_size = 128, had_block = 0`):**
  - Used for **Routed MoE Experts** (all 256 experts per layer): all 40 layers of `down_proj` in `XeBit6.1` Ultra, and all 40 layers of both `gate_up_proj` + `down_proj` in `XeBit8.6` Max.
  - Offline: no Hadamard rotation; symmetric per-128-element group quantization $s[e, n, g] = \max_{k \in g}(|w[e, n, k]|) / 127$, $q \in [-127, 127]$.
  - Shapes: `.i8_weight` `I8 [256, N, K]`, `.i8_scale` `F32 [256, N, K // 128]`. Declared per-module in `quantization_config.quantized_modules`.

### 1.4 Runtime-Repacked Lossless W8A16 VNNI (`Hyper-Connections` & `lm_head`)

- **Hyper-Connections (`input_mix_weight_down/up` across 40 layers + final mixer):** Stored on disk in exact BF16 (`dense_bits.hc = 16`). At startup, `xe-serve v0.5.0` repacks them into lossless W8A16 VNNI (`0` extra VRAM, closing the runtime-vs-simulation KL gap). Legacy BF16 execution remains available via `--bf16-hc`.
- **Target `lm_head`:** Stored on disk in exact BF16 (`lm_head.weight`). At startup, `xe-serve v0.5.0` repacks it into per-row W8A16 VNNI (BF16 activations × per-row INT8 weights, `-84%` RMSE vs W8A8 `actq8`, `0` extra VRAM, `100%` DFlash-2 compatible). Legacy BF16 head remains available via `--bf16-head`.
- **Host-resident `embed_tokens` & MTP sidecars:** `model.language_model.embed_tokens.weight` (`0.95 GiB` BF16) stays host-resident. Every tier also bundles `lm_head_draft` (shadow `XeBit4` draft head) and quantized `mtp.layers.0.*` for zero-overhead built-in MTP drafting.

### 1.5 `gptq_sym4_g64` (NemotronH, lossless repack of symmetric GPTQ INT4 g64)

A declared format for `nemotron_h` checkpoints that already exist as symmetric GPTQ INT4 with group size 64. It keeps the GPTQ codes and BF16 scales bit-for-bit, so it adds no quantization error to the source checkpoint (and removes none: a source that was itself converted from another 4-bit format keeps that error, so measure its KL before shipping). There is no Hadamard rotation and no activation preprocessing. `4.25` bpw (`4` code bits + one BF16 scale per 64 weights).

**Declaration** (`config.json`, every key required with exactly this value; any other key or value is rejected):

```json
"quantization_config": {"quant_method": "gptq_sym4_g64", "bits": 4, "group_size": 64, "sym": true, "zero_point": 8,
  "scale_dtype": "bfloat16", "nibble_order": "xe2_dpas_interleaved", "experts_stacked": true,
  "modules_to_not_convert": ["backbone.embeddings", "lm_head"]}
```

**Tensors** for a linear with `K` inputs and `N` outputs (module names as in the HF checkpoint):

- `<module>.q_pack`: `I32 [K // 8, N]`. Word `r` holds `K` elements `8r .. 8r + 7` as `q + 8`, `q in [-8, 7]`, in the `XeBit4` Xe2 DPAS order: byte `b` holds element `8r + b` in its low nibble and `8r + 4 + b` in its high nibble.
- `<module>.q_scale`: `BF16 [K // 64, N]`, the scale of group `k // 64`.
- Routed experts are stacked per layer: `backbone.layers.<L>.mixer.experts.{up_proj,down_proj}.q_pack` `I32 [E, K // 8, N]` and `.q_scale` `BF16 [E, K // 64, N]`, expert `e` at index `e`.
- No `qzeros` and no `g_idx`: the zero point is `8` and the group of `k` is `k // 64` by declaration.
- Embeddings, `lm_head`, norms, `conv1d`, `A_log`, `D`, `dt_bias`, the router `gate.weight` and `gate.e_score_correction_bias` keep their source names, dtypes and shapes.

**Dequantization** (exact in FP32, since a BF16 scale has 8 significant bits and `|q| <= 8`):

$$\hat{W}[n, k] = \operatorname{f32}(\text{q\_scale}[\lfloor k/64 \rfloor, n]) \cdot \big(\text{nib}(\text{q\_pack}[\lfloor k/8 \rfloor, n],\ k \bmod 8) - 8\big)$$

where `nib(w, j) = (w >> s_j) & 0xF` with `s = [0, 8, 16, 24, 4, 12, 20, 28]`.

**Shards and order:** one shard per decoder layer (`model-layer-<LLL>.safetensors`) and `model-head.safetensors` (embeddings, `norm_f`, `lm_head`). Header keys are sorted; tensor data follows in sorted-name order; `__metadata__` carries `"xe_format": "gptq_sym4_g64"`.

**Conversion:** [`tools/repack_gptq_sym4_g64.py`](../tools/repack_gptq_sym4_g64.py) `repack SRC OUT` (numpy only). It rejects the source unless `quantization_config` is exactly `gptq` / `bits 4` / `group_size 64` / `sym` / `desc_act false` with `modules_to_not_convert [backbone.embeddings, lm_head]`, every quantized linear has `qweight`/`qzeros`/`scales`/`g_idx` with the expected dtypes and shapes, `qzeros` is all zero, `g_idx == arange(K) // 64`, every scale is finite, each MoE layer has experts `0 .. E-1` of one shape, and no `mtp.*` tensor exists. It reads one tensor (or one expert) at a time, writes each shard to `<name>.partial` and renames it when done, and records shard size and SHA-256 in `xe_repack_progress.json`; a rerun skips finished shards and writes identical bytes. `verify SRC OUT MODULE...` dequantizes modules from both directories and compares the FP32 bytes. `tests/test_repack_gptq_sym4_g64.py` covers losslessness, the nibble order, resume, and every rejection.

### 1.6 `nvfp4_modelopt` (NemotronH, NVIDIA ModelOpt mixed-precision checkpoint, loaded unmodified)

The official NVFP4 release of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B` (ModelOpt `MIXED_PRECISION`) is read as published; no conversion step exists. Four weight classes:

| Modules | Format | Tensors for a linear with `K` inputs, `N` outputs |
|---|---|---|
| routed experts `experts.<e>.{up,down}_proj`, `shared_experts.{up,down}_proj`, `lm_head` | `W4A16_NVFP4`, group 16 | `weight` `U8 [N, K/2]`, `weight_scale` `F8_E4M3 [N, K/16]`, `weight_scale_2` `F32 []` |
| Mamba `in_proj`, `out_proj` | `FP8` per-tensor weight and static per-tensor activation scale | `weight` `F8_E4M3 [N, K]`, `weight_scale` `F32 []`, `input_scale` `F32 [1]` |
| attention `q/k/v/o_proj` | BF16 (excluded) | `weight` `BF16 [N, K]`; `k_proj.k_scale` and `v_proj.v_scale` `F32 [1]` (FP8 KV-cache scales) |
| router `gate` | excluded | `gate.weight` `F32 [E, H]`, `gate.e_score_correction_bias` `F32 [E]` |

Embeddings, `norm_f`, layer norms, `conv1d`, `A_log`, `D`, `dt_bias` and the Mamba gated norm keep the BF16 names and shapes of the unquantized checkpoint. The checkpoint also carries one BF16 MTP block (`mtp.layers.0`: `eh_proj`, `enorm`, `hnorm`, `norm`, attention `q/k/v/o_proj`; `mtp.layers.1`: `norm`, `final_layernorm`, router, shared expert and 128 routed experts), excluded from quantization by `"mtp*"`. For the published geometry the inventory is `18,487` tensors.

**NVFP4 dequantization** (ModelOpt definition). Byte `b` of a `weight` row holds element `2b` in its low nibble and `2b + 1` in its high nibble. A nibble is E2M1: bit 3 sign, bits 2..1 exponent, bit 0 mantissa, values `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`. `weight_scale` is E4M3 (bias 7, subnormals, no infinity, codes `0x7F`/`0xFF` are NaN):

$$\hat{W}[n, k] = \text{e2m1}(\text{nib}_k) \cdot \text{e4m3}(\text{weight\_scale}[n, \lfloor k/16 \rfloor]) \cdot \text{weight\_scale\_2}$$

The first product is exact in FP32 (2 and 4 significant bits); the multiply by `weight_scale_2` rounds once. Evaluating `e2m1 * (e4m3 * weight_scale_2)` instead (two roundings) differs by at most 1 ulp on a few percent of weights; xe-serve uses the single-rounding order above. `nvfp4_weight` in `src/nemotron_h_layout.hpp` is the CPU reference. The GPU kernels (`ink2_nvfp4_*` in `kernels/inkling2_ops.cl`) decode both codes through FP16 bit placement, which scales E2M1 by `2^-14` and E4M3 by `2^-8`, and apply `weight_scale_2 * 2^22` once per output row; the power-of-two factors are exact, so the decoded values are the same. Any E4M3 NaN code in a `weight_scale` or FP8 `weight` is rejected at load.

**FP8 dequantization:** $\hat{W}[n, k] = \text{e4m3}(\text{weight}[n, k]) \cdot \text{weight\_scale}$. `input_scale` is the static activation scale of the W8A8 recipe; a W8A16 path does not use it.

**Declaration** (`config.json` `quantization_config`, validated against the layer schedule; any other key or value is rejected):

- `quant_method` `"modelopt"`, `quant_algo` `"MIXED_PRECISION"`, `producer.name` `"modelopt"`;
- `kv_cache_scheme` `{"dynamic": false, "num_bits": 8, "type": "float"}`;
- `quantized_layers`: exactly the `in_proj`/`out_proj` of every Mamba layer as `{"quant_algo": "FP8"}` and every routed expert, shared expert and `lm_head` as `{"quant_algo": "W4A16_NVFP4", "group_size": 16}`;
- `config_groups`: one FP8 group (`weights` and `input_activations` `{"dynamic": false, "num_bits": 8, "type": "float"}`) whose `targets` are the FP8 modules, and one NVFP4 group (`weights` `{"dynamic": false, "group_size": 16, "num_bits": 4, "type": "float"}`, no activations) whose `targets` are the NVFP4 modules;
- `ignore`: exactly `backbone.embeddings`, every Mamba `conv1d`, every MoE `gate`, the four attention projections of every attention layer, and `"mtp*"`.

### 1.7 `xebit4_mixed` (NemotronH, quantized from BF16)

A declared format for `nemotron_h` checkpoints quantized directly from the BF16 release with the `XeBit4` and `int8_had128` codes of sections 1.1-1.3. It is the Xe2 counterpart of a mixed NVFP4/FP8 checkpoint: Xe2 has no FP4 or FP8 DPAS, so every quantized weight is an integer code that feeds int8 DPAS. The solver is calibration-free two-stage group-16 RTN (`rtn_g16_solve`), so the result does not depend on a corpus.

**Recipe** (one format per module role, fixed by `format_version`):

| Role | Format | Rotation along K |
|---|---|---|
| routed experts `up_proj` (stacked `[E, ...]`) | `xebit4` | Hadamard-128 |
| routed experts `down_proj` (stacked `[E, ...]`) | `xebit4`, input zero-padded from `K = 1856` to `K_pad = 1920` | Hadamard-128 over `K_pad` |
| shared expert `up_proj` / `down_proj` | `int8_had128` | Hadamard-128 |
| Mamba `in_proj` / `out_proj` | `int8_had128` | Hadamard-128 |
| attention `q_proj` / `k_proj` / `v_proj` / `o_proj` | `int8_had128` | Hadamard-128 |
| embeddings, `lm_head`, norms, `conv1d`, `A_log`, `D`, `dt_bias`, router `gate.weight`, `gate.e_score_correction_bias` | source dtype, unchanged | none |

Every rotation is the blockwise Hadamard-128 of section 1.1 with the sign vector of the stored `K`. Only the routed `down_proj` input width (`1856 = 14.5 x 128`) is not a multiple of 128; its BF16 weight gets 64 zero input columns (`k = 1856 .. 1919`) before rotation, it is rotated with the signs of `K = 1920`, and the activation is padded with zeros the same way. The pad is exact (zero activations times any weight add nothing; the rotation is orthonormal) and costs 3.45 % of the `down_proj` bytes. All other quantized inputs (`2688`, `3712`, `4096`) are multiples of 128.

**Declaration** (`config.json`, every key required with exactly this value; any other key or value is rejected):

```json
"quantization_config": {"quant_method": "xebit4_mixed", "format_version": "xebit_nemotron_h/1",
  "group_size": 16, "had_block": 128, "had_seed": 101, "routed_down_k_pad": 1920,
  "experts_stacked": true, "solver": "rtn",
  "module_formats": {"experts.up_proj": "xebit4_had128", "experts.down_proj": "xebit4_had128",
    "shared_experts.up_proj": "int8_had128", "shared_experts.down_proj": "int8_had128",
    "mamba.in_proj": "int8_had128", "mamba.out_proj": "int8_had128",
    "attention.q_proj": "int8_had128", "attention.k_proj": "int8_had128",
    "attention.v_proj": "int8_had128", "attention.o_proj": "int8_had128"},
  "hadamard_sign_sha256": {"1920": "...", "2688": "...", "3712": "...", "4096": "..."},
  "modules_to_not_convert": ["backbone.embeddings", "lm_head"]}
```

`hadamard_sign_sha256` holds the SHA-256 of the int8 sign vector for every `K` used by a rotated module; a loader recomputes and compares them.

**Tensors** for a linear with `K` inputs and `N` outputs:

- `xebit4`: `<module>.q_pack` `I32 [K // 8, N]`, `<module>.u_pack` `U16 [K // 64, N]`, `<module>.d_row` `F32 [N]`, packed exactly as section 1.2. Routed experts are stacked per layer: `backbone.layers.<L>.mixer.experts.{up_proj,down_proj}.{q_pack,u_pack,d_row}` with a leading `E` axis. For the published geometry: `up_proj` `[E, 336, 1856]` / `[E, 42, 1856]` / `[E, 1856]`, `down_proj` (padded `K`) `[E, 240, 2688]` / `[E, 30, 2688]` / `[E, 2688]`.
- `int8_had128`: `<module>.i8_weight` `I8 [N, K]`, `<module>.i8_scale` `F32 [N]`, as section 1.3.

**Dequantization** of the rotated weight (exact in FP32: `|u * q| <= 128`):

$$\hat{W}'[n, k] = d_{\text{row}}[n] \cdot u[n, \lfloor k/16 \rfloor] \cdot q[n, k] \quad (\texttt{xebit4}), \qquad \hat{W}'[n, k] = \text{i8\_scale}[n] \cdot \text{i8\_weight}[n, k] \quad (\texttt{int8\_had128})$$

and `y = Ŵ' x'` with `x'` the rotated activation.

**Shards and order:** one shard per decoder layer (`model-layer-<LLL>.safetensors`) and `model-head.safetensors`, header keys sorted, `__metadata__` `"xe_format": "xebit4_mixed"`. `mtp.*` tensors of the source are not converted (the format defines no MTP layer).

**Conversion:** [`tools/quantize_nemotron_h_xebit4.py`](../tools/quantize_nemotron_h_xebit4.py) `quantize SRC OUT`, where `SRC` is a local BF16 directory or `hf://<repo>@<40-hex revision>`. A Hub source is read by HTTP range requests one decoder layer at a time, so the BF16 checkpoint is never stored. The tool validates the source inventory against the config, writes each shard to `<name>.partial` and renames it when complete, and records shard size and SHA-256 in `xe_quant_progress.json`; a rerun skips finished shards. `--layers` converts a subset first, `--err-log` writes the weight error of every quantized matrix against BF16, and `--rtn-lib` uses the byte-identical native solver from `tools/quantize_gemma4_rtn.rs`.

---

## 2. Exact Recipe Matrix for All 4 Verified `v0.5.0` Tiers (`Qwen4-35B-A3B`)

All 4 tiers share a strict one-variable progression. Quality figures are runtime-faithful `xe-serve v0.5.0 --eval-seq-logits` mean KL on **`n = 2,048 (4×512 windows)` per domain** (`4,096` tokens total across WikiText-2 + Code) against the unquantized **BF16 gold reference** (see [`docs/QUANTIZATION-TIERS.md`](QUANTIZATION-TIERS.md) for Top-1/5/10 and GPU context-fit tables):

| Tier (`--tier`) | Dense GDN / QSA & Shared Expert | Hyper-Connections & `lm_head` | MoE `gate_up_proj` (40L × 256E) | MoE `down_proj` (40L × 256E) | Eff. bpw | Disk / Weight VRAM (`12K` Alloc) | WT2 Mean KL ↓ | Code Mean KL ↓ |
|---|---|---|---|---|---:|---:|---:|---:|
| **`XeBit4.3`** (`4.3` / `compact`) | `int8_had128` | BF16 on disk → W8A16 VNNI runtime | **`XeBit3`** | **`XeBit4`** | `4.293` | `17.5 / 16.24 GiB` (`16.98 GiB`) | `0.11106` | `0.18396` |
| **`XeBit4.9`** (`4.9` / `standard`) *(Default)* | `int8_had128` | BF16 on disk → W8A16 VNNI runtime | **`XeBit4`** | **`XeBit4`** | `4.906` | `20.0 / 18.74 GiB` (`19.48 GiB`) | **`0.06581`** | **`0.11622`** |
| **`XeBit6.1`** (`6.1` / `ultra`) | `int8_had128` | BF16 on disk → W8A16 VNNI runtime | **`XeBit4`** | **`int8_g128`** (all 40L) | `6.113` | `24.9 / 23.66 GiB` (`24.40 GiB`) | **`0.05206`** | **`0.10755`** |
| **`XeBit8.6`** (`8.6` / `max`) | `int8_had128` | BF16 on disk → W8A16 VNNI runtime | **`int8_g128`** (all 40L) | **`int8_g128`** (all 40L) | `8.555` | `34.9 / 32.22 GiB` (`17.84 GiB/GPU TP=2`) | **`0.03194`** | **`0.06848`** |

*Note: Do not compare these KL numbers directly against other quantization formats or harnesses using different evaluation slices. Quantization approximates BF16 and never claims to beat it.*

---

## 3. Shared PLE N-gram Table (`INT8_ROW128` & `LM4`)

`Qwen4-35B-A3B` Layer 1 uses a 16-head Per-Layer Embedding (PLE) N-gram table (~160M × 128 rows across 128 BF16 shards). In `xe-serve`, this table is exported **once** into a 4096-byte-aligned flat binary (`XE4NGR1\0`, `src/qwen4_ngram.hpp`) and shared across all 4 tiers via `--ngram-table` (never duplicated inside each tier checkpoint):

| Table File | Header Format | Bytes / Row | Disk / Host Size | Quality / Notes |
|---|---|---:|---:|---|
| `ngram_int8_row128.bin` *(Recommended)* | Format `1` (`INT8_ROW128`) | `130 B` (`128 × I8` + `BF16` scale) | **`19.37 GiB`** | Near-lossless per-row absmax INT8; default for ≥ 32 GB host RAM |
| `ngram_lm4_row128.bin` *(Half-Size)* | Format `3` (`LM4_GLOBAL_ROW128`) | `64 B` (128 × 4-bit codebook indices) | **`9.54 GiB`** | Global 16-centroid Lloyd-Max Gaussian codebook (`20.12 dB` SQNR); ideal for 16–32 GB hosts |
| `ngram_bf16.bin` *(Reference)* | Format `0` (`BF16`) | `256 B` (`128 × BF16`) | `38.15 GiB` | Lossless BF16 reference (also accelerates GPTQ Layer-1 gather via `--ngram-bf16`) |

**Host residency modes (`xe-serve --ngram-residency <mode>`):**
- **`auto` (default):** Uses RAM residency when `MemAvailable` covers the table plus a `4 GiB` margin and any MoE host-tier reserve; otherwise uses the bounded-cache NVMe path (`src/qwen4_ngram.hpp`).
- **`ram`:** Loads the table into RAM and attempts full `mlock()` pinning. When the process `RLIMIT_MEMLOCK` is too low, it falls back to demand-paged RAM mmap rather than failing; on memory-tight hosts it still fails closed before load (`table + 4 GiB` must fit).
- **`mmap`:** Demand-paged low-RAM mmap (`MADV_RANDOM`, no prefault and no `mlock()`).
- **`nvme`:** Uses `O_DIRECT` row reads where available plus a direct-mapped row cache (`--ngram-cache-mb`, default `256 MiB`).

---

## 4. Bundled Vision Encoder (`qwen4_vision.safetensors`)

Every `v0.5.0` tier bundles **`qwen4_vision.safetensors`** (`851.8 MiB`, 333 BF16 tensors covering `model.visual.patch_embed.*`, `model.visual.pos_embed.weight`, all 27 ViT `model.visual.blocks.0..26.*`, and `model.visual.merger.*`):

- `tools/cut_xebit_tiers.py` automatically extracts all 333 `model.visual.*` tensors from `--bf16-dir` into `<out-dir>/qwen4_vision.safetensors` and includes its byte size and SHA-256 in `tensor_sha256_manifest.json`.
- If you are cutting multiple tiers, pass `--vision-safetensors <first_tier>/qwen4_vision.safetensors` on subsequent tiers to hardlink/reuse the identical file without re-extracting.
- At runtime, enable vision with `--vision` (`+1.0 GiB` VRAM) or disable with `--no-vision`.

---

## 5. End-to-End Reproduction Commands (Upstream BF16 → Verified 4 Tiers)

### Prerequisites

```bash
python3 -m venv .venv-quant
source .venv-quant/bin/activate
pip install torch numpy safetensors huggingface_hub
```

*(Any PyTorch backend works: Intel Arc XPU via PyTorch XPU, CUDA, or CPU. All scripts default to `--device auto` where applicable.)*

### Step 1 — Download Upstream `Qwen/Qwen4-35B-A3B` BF16

```bash
huggingface-cli download Qwen/Qwen4-35B-A3B --local-dir ~/models/Qwen4-35B-A3B-BF16
```

### Step 2 — Export the Shared PLE N-gram Table (Once for All 4 Tiers)

```bash
mkdir -p ~/models/Qwen4-35B-A3B-PLE

# Export INT8_ROW128 (19.37 GiB); add `bf16` if you want fast --ngram-bf16 gather during GPTQ
python3 tools/export_qwen4_ngrams.py \
  --bf16-dir ~/models/Qwen4-35B-A3B-BF16 \
  --out-dir ~/models/Qwen4-35B-A3B-PLE \
  --formats int8

# Optional: compress 19.37 GiB INT8 -> 9.54 GiB LM4 (for 16–32 GB host RAM systems)
python3 tools/convert_ngram_lm4.py \
  --in  ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin \
  --out ~/models/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin
```

### Step 3 — Quantize Staged `XeBit4` + `XeBit3` Layers & Assemble Base `XeBit4`

**Option A — Full Hessian-Calibrated GPTQ (Recommended; exact `v0.5.0` recipe):**

Prepare a 2D `[S, T]` token-ID tensor (`.pt` tensor or dict with `"cal_rows"` / `"input_ids"`, e.g. `128 × 2048` mixed prose + code calibration tokens tokenized with `Qwen/Qwen4-35B-A3B`), then run:

```bash
python3 tools/quantize_qwen4_xebit.py \
  --bf16-dir ~/models/Qwen4-35B-A3B-BF16 \
  --stage-dir ~/work/qwen4-stage \
  --corpus-pt ~/work/calibration_tokens.pt \
  --cal-seqs 128 \
  --mb-seqs 8 \
  --assemble-out ~/work/Qwen4-35B-A3B-Base-XeBit4
```

*(On dual-GPU systems, you can split the 40 layers across two processes in parallel with `--start-layer 0 --end-layer 20 --skip-tail` and `--start-layer 20 --end-layer 40`, then run `--assemble-only --assemble-out ~/work/Qwen4-35B-A3B-Base-XeBit4`.)*

*(On a 16 GB GPU, the default expert chunks (`64` for `gate_up_proj`, `256` for `down_proj`) run out of memory. Add `--expert-chunk-gate-up 8 --expert-chunk-down 16` and set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on CUDA. The chunk size changes peak memory only; the packed output is identical.)*

**Option B — Fast Calibration-Free RTN + Hadamard-128 (No Corpus Required):**

```bash
python3 tools/quantize_qwen4_xebit.py \
  --bf16-dir ~/models/Qwen4-35B-A3B-BF16 \
  --stage-dir ~/work/qwen4-stage \
  --rtn-only \
  --assemble-out ~/work/Qwen4-35B-A3B-Base-XeBit4
```

### Step 4 — Cut Any or All 4 Verified `v0.5.0` Tiers (`4.3`, `4.9`, `6.1`, `8.6`)

`tools/cut_xebit_tiers.py` upgrades dense GDN/QSA + shared expert to `int8_had128`, keeps Hyper-Connections + `lm_head` in BF16 (repacked to lossless W8A16 VNNI at runtime), cuts the tier-specific MoE precision (`XeBit3`, `XeBit4`, or `int8_g128`), extracts/bundles `qwen4_vision.safetensors`, updates `config.json`, and writes `tensor_sha256_manifest.json`:

```bash
# 1. XeBit4.9 Standard (Default) — also extracts qwen4_vision.safetensors from BF16
python3 tools/cut_xebit_tiers.py \
  --tier 4.9 \
  --bf16-dir ~/models/Qwen4-35B-A3B-BF16 \
  --base-xebit4-dir ~/work/Qwen4-35B-A3B-Base-XeBit4 \
  --out-dir ~/models/Qwen4-35B-A3B-XeBit4.9

# 2. XeBit4.3 Compact (reads XeBit3 MoE gate_up_proj from --stage-dir, reuses Vision)
python3 tools/cut_xebit_tiers.py \
  --tier 4.3 \
  --bf16-dir ~/models/Qwen4-35B-A3B-BF16 \
  --base-xebit4-dir ~/work/Qwen4-35B-A3B-Base-XeBit4 \
  --stage-dir ~/work/qwen4-stage \
  --vision-safetensors ~/models/Qwen4-35B-A3B-XeBit4.9/qwen4_vision.safetensors \
  --out-dir ~/models/Qwen4-35B-A3B-XeBit4.3

# 3. XeBit6.1 Ultra (all 40L MoE down_proj in int8_g128)
python3 tools/cut_xebit_tiers.py \
  --tier 6.1 \
  --bf16-dir ~/models/Qwen4-35B-A3B-BF16 \
  --base-xebit4-dir ~/work/Qwen4-35B-A3B-Base-XeBit4 \
  --vision-safetensors ~/models/Qwen4-35B-A3B-XeBit4.9/qwen4_vision.safetensors \
  --out-dir ~/models/Qwen4-35B-A3B-XeBit6.1

# 4. XeBit8.6 Max (all 40L x 256 MoE experts in int8_g128; recommended for TP=2)
python3 tools/cut_xebit_tiers.py \
  --tier 8.6 \
  --bf16-dir ~/models/Qwen4-35B-A3B-BF16 \
  --base-xebit4-dir ~/work/Qwen4-35B-A3B-Base-XeBit4 \
  --vision-safetensors ~/models/Qwen4-35B-A3B-XeBit4.9/qwen4_vision.safetensors \
  --out-dir ~/models/Qwen4-35B-A3B-XeBit8.6
```

*(Pass `--ngram-table ~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin` if you want a local symlink inside each tier directory, or pass `--ngram-table` at `xe-serve` launch time.)*

---

## 6. Verification Checklist (Mandatory Before Publishing a Checkpoint)

Run these 4 checks on every freshly cut checkpoint:

```bash
TIER_DIR=~/models/Qwen4-35B-A3B-XeBit4.9
NGRAM=~/models/Qwen4-35B-A3B-PLE/ngram_int8_row128.bin

# 1. Unified effective-bpw & multi-GPU context-fit census
python3 tools/xe_census.py "$TIER_DIR" --int8-runtime-head

# 2. Fail-closed tensor layout + per-tensor SHA-256 verification
./build/xe-serve inspect "$TIER_DIR" --verify-sha256

# 3. Runtime-faithful logit dump for KL / Top-1/5/10 vs BF16 reference
./build/xe-serve \
  --model "$TIER_DIR" \
  --ngram-table "$NGRAM" \
  --no-vision \
  --eval-seq-logits <eval_token_ids.bin> /tmp/eval_logits.bin

# 4. End-to-end greedy parity (Serial == MTP-2 == DFlash-2, ndiff = 0), prefix cache & HTTP smoke
python3 tests/release_smoke_matrix.py \
  --model "$TIER_DIR" \
  --dflash ~/models/Qwen4-35B-A3B-Dflash2
```

**Expected gates:**
- `tools/xe_census.py` reports the exact tier effective bpw (`4.293` / `4.906` / `6.113` / `8.555`) with zero unknown tensor formats.
- `xe-serve inspect --verify-sha256` verifies 100% of checkpoint tensors with `0` mismatches.
- `tests/release_smoke_matrix.py` passes `96/96` bit-exact greedy parity (`Serial == MTP-2 == DFlash-2`, `ndiff = 0`).
