---
name: xe-serve-adding-a-model
description: Step-by-step contributor playbook for adding a model architecture or checkpoint variant to xe-serve: fail-closed model_type detection, inspect support, streaming safetensors loading, engine wiring, tokenizer/chat-template/reasoning integration, tests, audits, release smoke, documentation, and changelog.
---

# xe-serve adding a model

Adding a model is a compatibility contract, not a shape-guessing exercise. A mergeable PR makes the checkpoint self-describing, fails closed on every unsupported field, keeps host memory bounded during load, wires tokenizer/protocol behavior deliberately, and proves correctness with CPU tests before GPU smoke.

Use this skill together with the architecture/contracts skills. Load the quantization, KV, speculative, or protocol skill for the specific subsystem the model touches.

## 0. Classify the work before writing code

Decide which of these you are adding:

1. a genuinely new architecture;
2. a variant of an existing family with different dimensions or layer types;
3. a new quantization/checkpoint packaging of an existing architecture;
4. a tokenizer/chat-template-only variant;
5. a drafter, MTP head, loop adapter, or vision tower attached to an existing target.

Do not blur these categories. A quantization variant normally belongs in the loader/quant path; a new recurrence or attention shape belongs in an engine; a chat-format-only difference may not need a new engine at all.

### Day-0 Xe2 Bring-Up Checklist: Dense vs Sparse MoE / Hybrid (`v0.14.0`, `docs/DRAFTING-ARCHITECTURE.md`)

Apply these silicon-proven priorities on Day 0 instead of rediscovering them:

- **Measure `V(M)` and `U(M)` first:** before choosing `K`, drafter depth, or block size, measure verify scaling `V(M)/V(1)` at `M = 1, 4, 8, 16` — and for MoE run `XE_LOG_UNIQUE_EXPERTS=1` to measure real expert union `U(M)` (e.g. Qwen4 live B70 `U(8) = 28–35`, `ρ ≈ 0.54`, `V(8)/V(1) ≈ 1.60x`).
- **New Dense model (e.g. `Qwen4-27B Dense`, `Gemma-4`, `Llama`):**
  1. Quantize with `XeBit4` / `XeBit4.9` (`tools/xe_census.py` + `tools/quantize_*`), and verify exact 64-bit `long acc64` digit recombination (`((long)c_hi << 8) + (long)c_lo`) whenever `K > 1024`.
  2. Ship a `decode128` twin + XMX BF16 decode attention (default ON), passing both build-time `0 B` spill (`bmg_g21` + `bmg_g31`), `VER-019` `_decode128` coverage, and the load-time `zeKernelGetProperties().spillMemSize` gate.
  3. Wire the KV ladder: `bf16` -> `int8` (`2x` capacity, as in Llama `d128`) -> asymmetric `k8v4` (`2.6x` capacity + native XMX prefill if `head_dim = 256` and `1M` single-card target).
  4. **Priority #1 accelerator:** ensure dense verify scales flat (`V(16)/V(1) ~ 1.1x`), then pair with a `DSpine B=16` / `XeDraft 5L` INT8 block drafter (`K = 7..15`) using a **compact 32K INT8 head** (or 16-row block-aligned in-place head with `<= 1.25x` read amplification) — **never** a `2 GB` full-vocab BF16 draft head.
  5. Wire Tier-2 COW prefix cache (default ON), `--prefill-layer-slice N` for zero-stall serving, and INT8 TP=2 prefill collectives (`M > 32`) for `2×` setups.
- **New Sparse MoE or Hybrid GDN/Mamba model (e.g. `Qwen4-Next`, `Qwen3.8`, `Nemotron-H`):**
  1. Wire unified 2 MiB paged KV + `k8v4` (if full-attn `D=256`) + **`BF16` recurrent state** (`XE_GDN_SSTATE=bf16` pattern: `2x` less state VRAM with FP32 accumulators and dtype-tagged snapshots/graph keys) + 3-tier MoE cache (`VRAM -> pinned RAM -> O_DIRECT NVMe`) for `10–16 GB` cards.
  2. Tier drafting by card VRAM: **MTP (`K=2..3`) + Suffix** on `10–16 GB` cards (zero extra drafter VRAM, maximizing MoE cache slots); **DFlash-2 / XeDraft (`5L` W8A16, independent drafter graph replay, engine-as-teacher)** + `C=16` Swarm on `24–32 GB` & `2× TP=2`. Skip GDN tree drafting (adaptive chains beat 16-row GDN trees by `12–37%`).
  3. Qualify with `--eval-prefill-logits` full-vocab KL + `--nc2-known-bad` (`tests/quality_gate_suite.py`) and cross-release real-sampling benchmarks (`tools/xe_release_bench.py`).

### EXL3 (`mul1`) checkpoints (`v0.15.0`)

A model that ships as an open EXL3 checkpoint needs no converter: wire the loader (`src/*_exl3.hpp`) and keep these gates.

- **`mul1` only.** Reject any other codebook, an expert bitrate outside `2.0 / 2.5 / 3.0 / 3.5 / 4.0 / 5.0 / 6.0`, and mixed `q/k/v` storage with a message that names the tensor. Never read the format from a filename or shape.
- **Load-time spill gate.** Every new EXL3 kernel passes the build-time 0-spill check on `bmg_g21` and `bmg_g31`, plus `zeKernelGetProperties().spillMemSize == 0` when the module loads. Add the module to the required list in the kernel manifest (`29` required modules, `87` files in `v0.15.0`).
- **L2-Strip dense prefill.** Dense prefill goes through `exl3_dense_prefill_l2` (dequantize once into L2, one XMX GEMM). Pick the dtype per engine and register it in `--exl3-prefill-dtype auto`: INT8 on Qwen3.8-27B and Llama-3.1 8B, exact FP16 on Gemma-4 12B (its `48`-layer residual + softcap amplifies INT8 noise). Gate any new engine on a KL check against the FP16 path before choosing INT8.
- **Vision.** Embedded non-BF16 `model.visual.*` tensors auto-disable vision (`[Vision] Auto-disabled ...`); a BF16 sidecar re-enables it.
- **`--tp 2`** stays Qwen4-only; other engines reject it at CLI validation.
- Add the family to `docs/EXL3-CONVERSION-GUIDE.md` (ready checkpoint, launch recipe, prefill dtype row).

## 1. Fail-closed `config.json` / `model_type` detection

`src/main.cpp` owns CLI model detection. Current behavior:

- GGUF files are rejected explicitly; xe-serve expects a HuggingFace-style checkpoint directory with `config.json`;
- missing or malformed `config.json` fails closed;
- missing or non-string `model_type` fails closed;
- unsupported `model_type` fails closed with the DNR-014 message instead of falling back to a near-match;
- feature flags are validated against the detected type before engine construction.

Follow that pattern. If the model has text and multimodal `model_type` aliases, normalize them in one place and use explicit booleans for family capabilities. Do not scatter string comparisons through runtime code.

Add or update `xe-serve inspect` support in `src/checkpoint_inspect.cpp` / `src/checkpoint_inspect.hpp`. The inspector reads config and safetensors metadata without constructing an engine. It should report the declared model type, tensor inventory/format implications, and manifest/hash support where available. `--verify-sha256` and `--json` must remain machine-usable.

## 2. Inventory the checkpoint before touching the engine

Use `python3 tools/xe_census.py <model-dir>` to inventory tensors and effective bpw. Then inspect actual tensor names and dtypes. Write down:

- embedding / lm-head sharing or separation;
- dense attention and MLP projections;
- MoE gate/shared/routed expert layout;
- recurrent/state-space/convolution state;
- normalization and epsilon values;
- rope / partial-rope / MRoPE parameters;
- hyper-connection or residual width multipliers;
- vision tower interface dimensions;
- MTP/DFlash/auxiliary head tensors;
- per-tensor quantization format and scale layout.

Do not infer quantization from filenames, tensor shapes, byte counts, or a few sample tensors. The checkpoint must declare it through the existing manifest/config/tensor naming contract, or the loader must reject it.

## 3. Streaming safetensors loading

`src/safetensors.hpp` is the loading boundary. `SafetensorsStore` opens/maps checkpoint shards and exposes `TensorView` records containing dtype, shape, shard index, and byte offset.

Large resident tensors should use `SafetensorsStore::H2DStream`:

- two aligned 16 MiB host banks alternate pread and H2D copy;
- `O_DIRECT` is used when accepted, with buffered fallback;
- `POSIX_FADV_DONTNEED` limits page-cache pollution;
- the stream returns only after the tensor's final DMA completes;
- one stream should be reused across large tensors.

Do not add unbounded whole-shard host copies. Do not return/free a host staging vector while an async H2D copy may still read it. `tests/audit_static.py` specifically checks unsafe `h2d(.data())` host-vector lifetime patterns.

Loader validation must cover missing tensors, duplicate/inconsistent shapes, unsupported dtype, malformed scale shapes, byte-range overflow, and unsupported quantization combinations. Error messages should name the tensor and expected contract.

## 4. Engine wiring

Existing engines are the pattern examples:

- `src/qwen4_model.hpp` / `src/qwen4_model.cpp` — hybrid MoE, hardware-MMU KV, MTP/DFlash, TP/PP, graph replay;
- `src/qwen3_hybrid_model.hpp` / `src/qwen3_hybrid_model.cpp` — hybrid recurrent architecture with separate geometry;
- `src/gemma4_model.hpp` / `src/gemma4_model.cpp` — dense Gemma-family engine;
- `src/inkling2_model.hpp` / `src/inkling2_model.cpp` — Inkling architecture;
- `src/llama_model.hpp` / `src/llama_model.cpp` — dense baseline.

Do not copy Qwen4 wholesale. Extract only what is truly shared; geometry, scratch sizing, recurrence state, KV layout, and graph keys must be model-correct.

When wiring an engine, document and test:

1. config parsing and fail-closed validation;
2. exact tensor inventory;
3. device allocation sizes and lifetimes;
4. scratch reuse rules;
5. KV/state layout per token/layer/slot;
6. batch-width and position-dependent shapes;
7. sampling output contract;
8. reset/select-slot semantics;
9. support or explicit rejection of TP, PP, prefix cache, MTP, DFlash, structured output, vision, and multi-slot batching.

Unsupported combinations must fail at CLI/config validation time where possible. “Silently ignored” is not acceptable.

## 4b. Quantization format priority: EXL3-first (`v0.15.0+`)

**Every new model family added to `xe-serve` should target native `EXL3 (mul1)` first** (not a bespoke scalar converter):
- Reuse `qwen4_exl3` / `qwen4_exl3_decode128` (`0 B` spill) for decode and `src/exl3_dense_prefill.hpp` (`exl3_dense_prefill_l2`) for L2-Strip dense prefill (`auto` INT8 strips for `<= 5 bpw` when `3 × 2048` KL vs exact FP16 is `<= 2.0e-3`; keep exact FP16 on `auto` if deep BF16 residual + logit softcap amplifies INT8 noise, as on Gemma-4 12B).
- Enforce fail-closed checks: `mul1` codebook only, supported bitrates (`2.0/2.5/3.0/3.5/4.0/5.0/6.0`), matched `q/k/v` storage, load-time `spillMemSize == 0`, and clean auto-disable of incompatible embedded vision/MTP sidecars when not explicitly requested.
- See `skills/xe-serve-quantization-and-moe-offload/SKILL.md` for the full EXL3-first rationale (27-checkpoint Pareto across 6 formats) and measured dead ends to avoid.

## 5. Kernels and static gates

If the model needs new OpenCL kernels:

- add sources under `kernels/` and wire them into the existing build/AOT system;
- use fixed argument order shared by C++ launch sites;
- keep the zero-spill requirement on both Battlemage targets;
- avoid device-dependent assumptions hidden in host constants;
- build reference CPU math before optimizing.

`tests/audit_static.py` checks preprocessed OpenCL macro self-shadowing, kernel/C++ launch argument-count mismatches, warnings, install script syntax, hygiene, unsafe async H2D lifetimes, and release/Docker parity. `tests/test_kernel_manifest.py` validates the release kernel manifest. Run both before asking for review.

## 6. Tokenizer, chat template, and reasoning integration

`src/tokenizer.hpp` / `src/tokenizer.cpp` own tokenizer loading and chat rendering. Wire the model family explicitly into:

- `Tokenizer::load` behavior for tokenizer files;
- `encode_chat` span construction/rendering;
- system/developer role handling;
- generation prompt behavior;
- tool capability through `supports_tool_calling`;
- tool-choice prefill through `chat_tool_choice_prefill`;
- image message ordering if multimodal;
- `Tokenizer::reasoning_block` (the tags `Tokenizer::prompt_reasoning` reads from the prompt ids) and `Tokenizer::ReasoningSplitter`;
- a new `model_type` spelling of an existing family goes in `canonical_model_family`, never in per-site string checks.

Reasoning tags are structural protocol. Do not reuse Qwen `<think>` semantics for a family whose control tokens repeat or nest differently. Gemma-4 repeated thought channels, Inkling content tags, and Qwen/DeepSeek literal tags intentionally behave differently.

EOS loading is fail-closed through `src/eos_ids.hpp`: generation config first, then config/tokenizer config as implemented. A model without a discoverable EOS contract must not silently generate forever.

## 7. Protocol and server integration

A new family should pass through the same `prepare_openai_request` / `run_generation` pipeline in `src/http_server.cpp`. Add family-specific behavior only where protocol semantics genuinely differ.

Check:

- OpenAI chat/completions rendering;
- Anthropic adapter behavior if tools/system blocks are supported;
- Responses API input conversion;
- reasoning split SSE fields;
- tool-call streaming;
- structured-output compatibility or explicit rejection;
- stop strings and EOS behavior;
- tokenize/detokenize endpoints;
- capabilities endpoint advertisement.

If the model cannot support a feature, the server should reject it clearly before generation.

## 8. CPU-first tests are mandatory

Add tests closest to the logic changed. At minimum, a new model/variant normally needs:

1. config validation tests for missing/wrong fields;
2. tensor layout/shape reference tests;
3. tokenizer/chat-template/reasoning tests;
4. quantization or packing reference tests when applicable;
5. KV/state layout tests when applicable;
6. protocol tests when tool or reasoning behavior differs;
7. regression tests for every fail-closed branch added.

Useful patterns already in the tree include:

- `tests/test_reasoning_splitter_cpu.cpp` for reasoning-state edge cases;
- `tests/test_tool_calling.py` for protocol-visible tool behavior;
- `tests/test_inspect_and_templates.cpp` for checkpoint-inspect and chat-template coverage;
- model-specific CPU tests such as `tests/test_gemma4_dense_cpu.cpp` or `tests/test_qwen3_hybrid_layout_cpu.cpp`;
- `tests/audit_static.py` for cross-repository static checks.

Do not make a GPU required to catch layout or validation mistakes.

## 9. Live verification ladder

After CPU tests pass, run the static and packaging gates:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
```

Then run the smallest live smoke:

```bash
python3 tests/release_smoke_matrix.py --model <model-dir>
```

Add flags only as supported and relevant, such as a drafter directory or `--tp2`. For a model claiming speculative decoding, compare serial greedy and speculative token streams (`ndiff = 0`). For quantized formats, compare reference outputs and report `tools/xe_census.py` effective-bpw accounting.

## 10. Documentation, picker, and changelog

A model is not contributor-complete until users and agents can discover its contract:

- update `README.md` / model support documentation when support is user-visible;
- update the `AGENTS.md` quick-card picker only with measured or clearly qualified expectations;
- update `CHANGELOG.md` on every user-visible change;
- document unsupported combinations explicitly;
- keep public hygiene: no private paths, LAN addresses, hostnames, credentials, or tool/agent attribution.

If the model needs a conversion tool, document the exact input checkpoint, output tensor contract, validation command, and failure modes.

## PR review checklist

1. `model_type` detection is explicit and unsupported types fail closed.
2. `xe-serve inspect` understands the checkpoint or rejects it cleanly.
3. No filename/shape quant guessing exists anywhere in the loader.
4. Large tensor loading is streaming/bounded and DMA lifetimes are safe.
5. Engine scratch/KV/state layout is documented by tests.
6. Tokenizer, chat template, reasoning, tools, and EOS are wired deliberately.
7. Unsupported TP/PP/speculative/prefix-cache/multimodal combinations fail closed.
8. CPU tests cover layout, config validation, reference math, and protocol behavior.
9. Static gates and release smoke pass.
10. Docs, quick-card guidance, and changelog are accurate and privacy-clean.
