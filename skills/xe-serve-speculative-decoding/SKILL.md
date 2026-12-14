---
name: xe-serve-speculative-decoding
description: Deep contributor guide to xe-serve speculative decoding: DFlash-2, native 1207 MTP, DSpark, suffix drafting, exact target verification, adaptive K, TP drafters, structured-output interaction, and CPU/GPU parity evidence. Use for any PR touching draft proposal, verify batching, acceptance logic, speculative CLI flags, or ndiff=0 performance claims.
---

# xe-serve speculative decoding

Speculation is a proposal system, never a second model whose output may leak into the target distribution. The target engine verifies every draft; greedy speculative decoding must emit exactly the same token IDs as serial greedy decoding (`ndiff = 0`). Sampled decoding must use the distribution-preserving paths in `src/sampler.hpp`, not ad-hoc accept heuristics.

## Route the subsystem before editing

| Mechanism | Main files | Shape / constraint |
|---|---|---|
| Qwen4 DFlash-2 & `C=16` Swarm | `src/qwen4_dflash2.*`, `src/qwen4_swarm_scheduler.hpp`, `src/dspine_b16.hpp` | `block_size` `2..16` (default `<= 8`, `B=16` via `dspine_config` / `XE_DF_B16`, single-pass `m16` DPAS default ON); `C=16` swarm scheduler up to 32 verify rows sliced `<= 16` |
| Qwen3.5/3.8 DFlash-2 | `src/qwen3_dflash2.*`, `src/dspine_b16.hpp` | hybrid block drafter `block_size` `2..16`, `XE_DF_KV_INT8`, `dspine_config` `elementwise_gate` (upstream BF16 `DSpineDraftModel` fails closed) |
| Gemma-4 DFlash | `src/gemma4_dflash.*`, `src/dspine_b16.hpp` | dense Gemma drafter, `XE_DF_B16=1` drafts full block (`<= 16`), target verifies `<= 8` (`K <= 7`), `XE_DF_KV_INT8`, single-pass `m16` projections |
| XeDraft (contract + trainer) | `src/xedraft_contract.hpp`, `tools/xedraft/` | Apache-2.0 `B=16` block-drafter contract (`xedraft_config`) and PyTorch trainer/exporter; host/training-only in `v0.14.0` (no engine loader yet) |
| Native / `1207` MTP | `src/qwen4_model.*`, `src/gemma4_mtp.*` | checkpoint or `--mtp-weights` sidecar; `--mtp-k 0..7`; default winner on 10–16 GB cards |
| Inkling DSpark | `src/inkling2_dspark.*` | Inkling-only `--dspark 1..7`, paired with `inkling2_ops_decode128` |
| Suffix drafting | `src/drafter.hpp` | zero-VRAM exact n-gram lookup, `--suffix-draft` (`--max-concurrent 1` on Qwen4) |
| Adaptive K & expert locality | `src/qwen4_adaptive_k.hpp` | exact stopping rule (`M = 2..16`); opt-in `XE_ADAPTIVE_K_U=1` prices verify rows by EMA expert locality `ρ = U / U_random(M)` |
| Structured output (Agentic Turbo) | `src/structured_speculative.hpp`, `src/structured_output.hpp` | opt-in `XE_STRUCTURED_SPEC=1` exact forced-run jump-forward (`|A| == 1`, `M <= 8`, exact RNG sync) |
| Sampler rejection | `src/sampler.hpp` | Target-Sample Matching and Leviathan/Chen residual sampling |

Open the target file before moving logic: these mechanisms share vocabulary but not geometry, cache layout, or support matrix.

## The exactness contract

1. **Greedy parity is binary.** A speculative PR is not correct until drafted greedy output matches serial greedy token-for-token with `ndiff = 0` on the same model, context depth, concurrency, KV format, and TP mode it claims to improve.
2. **Verify rows must be M-invariant.** Row `r` must produce the same arithmetic whether it runs alone or inside every legal verify batch. Qwen4 single-pass `M = 9..16` exists specifically to avoid slicing into two different arithmetic orders (`src/qwen4_model.hpp` has `kMaxSingleVerifyM = 16`). The multi-slot verify body (`enqueue_multi_slot_step_body`) must pass the same `exact_m1` flag as the single-slot body, and no speculative round may exceed 16 rows in total: `src/qwen4_verify_rows.hpp` holds the rule (`q4_verify_exact_m1`, `q4_spec_draft_cap`). Issue #55 was paired DFlash at 16 rows running the non-exact kernels.
3. **The draft may influence only which tokens are proposed.** It may not decide acceptance using information unavailable before that draft was drawn. `Qwen4AdaptiveK::choose` documents and implements this stopping-rule constraint.
4. **One RNG discipline.** `Sampler::verify_draft_token` consumes exactly one target draw per emitted position for a point-mass draft. `verify_draft_token_dist` implements the Leviathan/Chen residual distribution for a realized sparse draft distribution. Do not invent another sampled acceptance rule.
5. **EOS and forced reasoning closes end the span.** `verify_structured_draft_tokens` in `src/structured_speculative.hpp` masks each row with the grammar state of the tokens before it and accepts a draft only when it equals the target-selected token.
6. **Batched exceptions stay explicit.** `XE_G4DF_BATCH_VERIFY=1` for Gemma-4 dense is an opt-in non-bit-exact path. It must never become the default parity path or be used as evidence for bit-exact speculative decoding.

## Exact rows in multi-slot batches (Qwen4)

Qwen4 has bit-exact kernels for rows `1..8` (M-invariant small-`M` kernels) and `9..16` (single-pass "exact M=1" kernels). Above 16 rows no exact family exists.

1. **`exact_m1` is passed, not inferred.** It is a parameter on the PLE, HC, QKV, GDN-out, `o_proj` and MoE launches. In v0.12.0 the step body sets it as `is_verify && M > 8 && M <= kMaxSingleVerifyM` (`src/qwen4_model.cpp`, search `const bool exact_m1`). Any batched step with more than 8 rows that does not pass it runs the non-exact `M > 8` kernels and diverges from serial greedy.
2. **Count rows across slots.** The batch is the committed row of every slot plus every slot's drafts. Batched DFlash with 2 slots x `K = 7` is 16 rows, the edge of the exact range. Batched MTP sized from `max_decode_batch` instead of the row budget verified 20..32 rows at `--max-concurrent 5..8 --mtp-k 3`.
3. **Cap and fail closed.** A verify batch above 16 rows must be refused, not run. v0.13 work adds `src/qwen4_verify_rows.hpp` (`q4_verify_exact_m1`, `q4_spec_draft_cap`) so the single-slot body, the multi-slot body and the DFlash scheduler share one rule. Check that the header exists in your tree before citing it.
4. **Plain batched decode is not exempt.** Decode without speculation at `--max-concurrent 9..32` also ran the non-exact kernels in v0.12.0 because only verify steps set `exact_m1`: nine copies of one greedy prompt all differed from serial greedy. The fix (exact path above 8 rows, 17..32 rows in slices of at most 16) is v0.13 work with its own GPU parity test (`tests/test_qwen4_plain_batch_parity.py`); confirm both exist in your tree before relying on them.
5. **Test shape that finds it:** one greedy prompt repeated across `C = 2..32` slots, each output compared with serial greedy token for token. A single-slot test cannot see any of this.

## K, M, and C are different dimensions

`K` is the number of draft tokens proposed after the current committed token. `M` is the number of rows in one target verify batch, normally `K + 1` for a single request. `C` is the number of concurrent serving slots. Batched MTP/DFlash can multiply these dimensions (`C x (K+1)` rows), so memory sizing, graph keys, acceptance diagnostics, and throughput claims must state all three.

## DFlash-2 architecture in the tree

`src/qwen4_dflash2.hpp` describes the Qwen4 drafter: five BF16 layers, target hidden-state taps, a trained `[anchor, mask x K]` block, sliding-window context K/V, and a candidate selector. The drafter reads target taps only for committed tokens. Uncommitted rows must not mutate target or drafter persistent state.

Important implementation facts:

- `Qwen4DFlash2Drafter::max_draft()` is `cfg_.block_size - 1`; CLI validation allows `--dflash-k 1..15` for Qwen4, while Gemma-4 stays `1..7` because the Gemma-4 target verifies 8 rows.
- **DSpine `B=16` and single-pass `m16` projections (`v0.14.0`, `src/dspine_b16.hpp`, `src/replay_ssm_commit.hpp`):** `block_size` `2..16` is supported across Qwen4 DFlash-2, Qwen3.5/3.8 hybrid DFlash-2, and dense Gemma-4 DFlash (`dspine_config` requires `transfer: "elementwise_gate"`, failing closed on unknown keys/transfers; `XE_DF_KV_INT8=1` enables INT8 drafter context KV rings). New single-pass `q4df_i8_dpas_m16_{nosplit,ks8,ks16}` kernels (`128 GRF`, 0 spills, default ON; `XE_DF_M16_PROJ=0` strict boolean rollback) read each `W_vnni` tile once across rows `0..15` instead of two 8-row passes (`-12.5%` Gemma-4 INT8-KV draft latency, `5.68 ms`). `B=16` with `XE_DFLASH_TP=1` fails closed on Qwen4 (8-row all-reduce slots). Note: on dense Gemma-4, `B=16` still trails `B=8` end-to-end by ~5–6% until dense verify scales flat (`V(8)/V(1) = 2.22x` today) and a compact INT8 head replaces the `2.01 GB` full-vocab BF16 draft head.
- **`C=16` DFlash-2 Swarm scheduler (`v0.14.0`, `src/qwen4_swarm_scheduler.hpp`):** schedules up to 16 concurrent DFlash-2 slots and 32 verify rows per round by slicing multi-slot verify into bit-exact `<= 16`-row passes while keeping each slot's causal span `<= 16` (`386.94` vs `289.96` agg tok/s in the 192-tok/slot receipt; `353.18 tok/s` after the fast MoE lookup fix, `C=4 == C=16` exact).
- **Independent drafter graph replay (`v0.14.0`, `src/qwen4_dflash2.cpp`, `src/main.cpp`):** `Qwen4DFlash2::use_graph_` is decoupled from target `use_graph_replay_` (while still honoring `--no-graph` / `XE_NO_GRAPH=1` / `XE_DFLASH_NO_GRAPH=1`) because the drafter does not depend on target MoE router outputs. This keeps recorded drafter graphs active on every `10–16 GB` MoE-cache card, `--pp`, and `XE_ADAPTIVE_K_U=1`, saving `~83` eager launches (`0.3–0.5 ms/propose`).
- **Real B70 MoE locality & expert-union-aware adaptive K (`XE_ADAPTIVE_K_U=1`, opt-in with `XE_DFLASH_ADAPTIVE_K=1`):** live B70 telemetry (`XE_LOG_UNIQUE_EXPERTS=1`) measured `U(8) = 28–35` unique routed experts/layer (`ρ ≈ 0.54` vs uniform-random `57.4`) and `V(8)/V(1) ≈ 1.60x` (`7.81 -> 12.52 ms`, `~0.575 ms/row` marginal). `XE_ADAPTIVE_K_U=1` prices verify rows with an EMA (`0.25`) of clamped (`0.35..1.15`) `ρ = U_measured / U_random(M)` from completed steps' `VerifyFeedback::unique_experts`, preserving exactness (`ndiff = 0`). Caveat: per-layer router-id readback disables target graph replay (drafter replay stays ON).
- `XE_DFLASH_CHAIN` / constructor `enable_chain` allocate block-1 K/V save buffers. Chained block-2 length is chosen by `Qwen4AdaptiveK::should_chain_block2` only from block-1 confidences fixed before the boundary draft was drawn.
- `XE_DFLASH_ADAPTIVE_K` defaults on; `Qwen4VerifyCost` learns fixed cost and per-`M` verify cost online, requires three samples per measured bin, and periodically probes alternate `k` so the cost curve cannot freeze at the first policy choice.
- `XE_DFLASH_W4`, `XE_DFLASH_HEAD_W4`, `XE_DFLASH_FUSED_HEAD`, `XE_DFLASH_FAST_PROJ`, `XE_DFLASH_INGEST_BF16`, and `XE_DFLASH_NO_XMX_ATTN` are real switches in `src/qwen4_dflash2.cpp`; check interactions instead of treating them as orthogonal.
- The compact draft head uses a dense little-endian int32 vocabulary map (`dflash_vocab_map.i32`) produced offline by `tools/build_dflash_vocab_map.py`. Runtime loading validates range, duplicates, file size, static rows, and ring rows in `load_dflash_vocab_map` / `make_dflash_compact_state`.
- `--dflash-vocab-map auto` requires a sidecar beside the drafter or target model; when both exist they must be byte-identical. Ranking is offline; startup does not rank tokens.

### Custom drafter rules (`XeDraft` contract & 3-model audit synthesis)

Full rationale lives in `docs/DRAFTING-ARCHITECTURE.md`; `src/xedraft_contract.hpp` + `tools/xedraft/` hold the Apache-2.0 host contract and training tooling (not yet wired into live serving):

1. **Verify tap alignment (`F10`) before training:** Qwen4 has no `input_layernorm` — `xe-serve` taps `d_mixed_` (layer `L + 1` attention input post-4-stream HC mixer). Dump engine taps on a reference prompt and verify cosine `> 0.999` and argmax agreement against the PyTorch hook first.
2. **Capacity & `engine-as-teacher`:** at `456–608 GB/s` (B60/B70), each extra INT8 drafter layer costs only `~0.06–0.08 ms`, breaking even at `+0.006` acceptance `p` — prefer `5L × I=4096` (`173M`, W8A16) over `4L`. Distilling from `xe-serve` itself (`engine-as-teacher`) removes both the `113.65 GB` BF16 teacher OOM and the `89–93%` XeBit4.9-vs-BF16 top-1 acceptance ceiling.
3. **Training-to-serving geometry 1:1:**
   - **Leading-prefix-only known spans:** `slot 0 = anchor`, optional grammar-forced prefix `1..nk` (`P(nk > 0) ≈ 0.15`); never train random mid-block fill-in-the-middle spans.
   - **Depth-decayed aux loss (`0.9^i`, `aux_weight ≈ 0.03`)** matching the main KL decay, plus **streaming held-out temperature calibration** (`O(1 batch)` memory, no full-dataset GPU logit cache), `128–256` blocks/sequence, and model-card-sampled completions (`T=1.0, P=0.95, K=20`).
4. **16-row block-aligned `in_place_lm_head` (`<= 1.25x` read amplification):** Xe2 DPAS interleaves 16 vocab rows per 32 KB block. In-place reading from target INT8 `lm_head` (`0 B` extra VRAM, saving `1.07–2.15 GB` at `C=16` Swarm) requires a 16-row block-aligned `vocab_map` (`read_amplification <= 1.25x`); scattered maps amplify reads up to `6.8x`. Never use a `2.01 GB` full-vocab BF16 draft head.
5. **P2 non-goals (do not wire prematurely):**
   - **GDN draft-tree verification:** keep `validate_gdn_draft_tree` unwired in serving — because GDN recurrence walks rows sequentially, adaptive chains beat 16-row GDN trees by `12–37%` at every acceptance rate `p`.
   - **Upstream BF16 `DSpineDraftModel` checkpoints:** `2.2–4.8 GB` BF16 checkpoints fail closed; only compact quantized `dspine_config` `elementwise_gate` drafters are supported.

### TP DFlash-2

`XE_DFLASH_TP=1` requires `--tp 2`. The helpers in `src/qwen4_dflash2_tp.hpp` are pure host code shared with `tests/test_qwen4_dflash2_tp_cpu.cpp`:

- `make_dflash2_tp_plan` fail-closes unless `head_dim == 128`, heads, KV heads, and intermediate size divide cleanly, local GQA is valid, and the local intermediate size is a multiple of 128.
- Q/K/V and gate/up are column-parallel; o/down are row-parallel with a drafter-private all-reduce.
- `df_partition_compact_head` splits fixed ids and ring rows by lm-head owner so ring updates never read a peer's rows.
- `df_merge_vocab_topk` merges per-rank top-k candidate lists deterministically by value descending then token id ascending, with non-finite logits treated as `-inf`.

Without `XE_DFLASH_TP=1`, the Qwen4 drafter runs on TP rank 0 only; that is a supported zero-cross-GPU-traffic mode, not a bug.

## Native MTP / `1207 MTP`

Native Qwen4 MTP state lives per serving slot in `src/qwen4_model.hpp`: K/V cache, scales when KV quantization is active, indexer rings/pool, `mtp_h_save`, and slot VMEM ids. Rank 0 owns the MTP layer under TP. `--mtp-k` is validated in `0..7`; requiring MTP without checkpoint or `--mtp-weights` support fails closed in `src/main.cpp`.

`1207 MTP` refers to the refreshed 65-tensor Qwen4 MTP head documented in `docs/AGENT-UPGRADE-v0.8.1.md`. Fresh published tiers carry it; existing installs can pass `qwen4_mtp_1207_xebit4.safetensors` with `--mtp-weights`. Acceptance-quality claims for the head do not relax the bitwise target-verification contract.

Batched serving uses one shared verify where possible. `src/main.cpp` sizes rows as `C` slots times `K` drafts plus the committed row (for example `C=4, K=3 -> 16 rows`) and falls back to non-MTP batched decode for larger concurrency (`q4_max_mtp_slots()`, `src/qwen4_live_slot_mtp.hpp`; that fallback marks each decoding slot's MTP KV stale, so a request that reuses such a live slot under that load starts without MTP drafts, as a plain row or a k=0 row of a shared verify, rather than reading it). Prefill can feed the MTP layer chunk-by-chunk from completed layer-39 hidden states in layer-major prefill; do not regress that dataflow when moving scratch buffers.

Gemma-4 Assistant MTP is different: `src/gemma4_mtp.hpp` is a four-layer, single-position drafter with `max_draft() == 7`, centroid/ordered-argmax kernels, and no Qwen4 MoE/HC geometry. Do not share code blindly across the families.

## DSpark and suffix drafting

`src/inkling2_dspark.hpp` is Inkling-specific: three layers, Markov head, draft-only INT8 heads, command-list graphs, and K/V rings. Target verification stays BF16; the drafter's quantized head is proposal-only.

`SuffixDrafter` in `src/drafter.hpp` indexes exact committed-history n-grams (`min_n..max_n`) with FNV-1a hashes and then verifies exact token equality, so hash collisions cannot fabricate a match. It is useful for repetitive code, editing, and tool output and costs no VRAM. Respect the model-specific CLI caps (`--suffix-draft` up to 15 on Qwen4, lower on Inkling).

## CPU-first verification ladder

Start with the smallest tests that exercise the exact helper you changed:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
# compile/run the relevant CPU tests for the touched file
```

Relevant CPU/Python tests include:

- `tests/test_dspine_b16_cpu.cpp` — DSpine `B=16` config parser, `XE_DF_M16_PROJ` / `XE_DF_B16` / `XE_DF_KV_INT8`, 8-row slicing, ReplaySSM commit contract;
- `tests/test_qwen4_swarm_scheduler_cpu.cpp` — `C=16` row-budgeted DFlash-2 swarm scheduling and `<= 16`-row verify slicing;
- `tests/test_xedraft_contract_cpu.cpp` & `tests/test_xedraft_trainer_cpu.py` — `xedraft_config`, slot builder, `plan_in_place_head`, GDN tree validator, streaming calibration, and export round-trip;
- `tests/test_dflash_ext_cpu.cpp` — extended/chained Qwen4 DFlash logic;
- `tests/test_dflash_vocab_map_cpu.cpp` — compact vocabulary map validation;
- `tests/test_dflash_w4_cpu.cpp` — W4 drafter packing/conversion helpers;
- `tests/test_qwen4_dflash2_tp_cpu.cpp` — TP geometry, row slicing, compact-head sharding, routing, and merge order;
- `tests/test_qwen4_dflash_batch.py` — batched DFlash behavior;
- `tests/test_qwen3_speculative_cpu.cpp` — Qwen3 hybrid speculative helpers;
- `tests/test_structured_speculative_cpu.cpp`, `tests/test_agentic_turbo_cpu.cpp`, `tests/test_agentic_turbo_loop_cpu.cpp` — grammar-constrained speculative & Agentic Turbo forced-run parity;
- `tests/test_thinking_budget_cpu.cpp` — speculative verify interaction with forced reasoning closes;
- `tests/test_wave3_cpu.cpp` — adaptive-K stopping-rule bias controls (including `XE_ADAPTIVE_K_U`).

Then climb to live evidence:

```bash
python3 tests/release_smoke_matrix.py --model <model-dir> [--dflash <drafter-dir>] [--tp2]
```

For kernel-level verify changes, use `tests/test_qwen3_verify_kernels_ocl.py` as the model for bit-for-bit serial-vs-batched kernel comparison. For TP or cross-device behavior, cover both direct P2P and `XE_TP_NO_P2P=1` host-relay modes.

## PR evidence checklist

A mergeable speculative-decoding PR states:

1. exact model, quantization tier, KV format, drafter revision or sidecar, `K`, `M`, concurrency, context depth, and sampling parameters;
2. serial-vs-speculative token comparison (`ndiff = 0` for greedy) and the exact command/script;
3. acceptance rate / drafted-vs-accepted tokens only as performance diagnostics, never as correctness evidence;
4. adaptive-K behavior with cost samples, probes, and candidate list implications when the policy changed;
5. memory overhead of the drafter path (slots, rings, compact head, vocab map, TP shard);
6. rollback switch result (`XE_DFLASH_NO_GRAPH`, feature-specific switch, or fixed-K comparison) when the optimization is nontrivial;
7. structured-output interaction: allowed, forced serial, or explicitly rejected;
8. privacy-clean diff with no local paths, hostnames, network addresses, credentials, or tool attribution.
