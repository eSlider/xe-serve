---
name: xe-serve-contracts
description: Non-negotiable xe-serve engineering contracts for kernel, runtime, speculative-decoding, privacy, and release changes. Use before writing or reviewing any xe-serve patch, especially OpenCL kernels, quantization loaders, tensor-parallel collectives, command-list replay, or release notes.
---

# xe-serve contracts

`xe-serve` is a native C++20 / Level-Zero inference binary. Python tools exist for conversion and verification, but the serving path has no Python or PyTorch runtime dependency. The design center is **fail closed, measure first, and preserve exact output**.

## Philosophy

1. **Fail closed.** Reject unknown checkpoint formats, unsupported geometry, mismatched tensor counts, missing kernels, unsupported flags, and inconsistent loop depths with explicit errors. Never infer a quantization format from a filename or tensor shape.
2. **Own the ABI.** OpenCL signatures, C++ launch argument counts, kernel-module contents, and kernel-count tuples are one contract. Change them together.
3. **Exactness before speed.** A faster kernel that changes reduction order or one output bit is not a valid speculative-decoding optimization.
4. **Public by default.** Commits and docs carry no private hostnames, local mount paths, LAN addresses, credentials, or tool/agent attribution.

## Hard contracts

### 1. Zero-spill kernel gate (build-time + load-time)

Every dispatched OpenCL kernel must compile with **0 bytes of spill on both `bmg_g21` and `bmg_g31`**:

```bash
./kernels/build_all.sh
```

The script builds the 256-GRF module and the `_decode128` 128-GRF module where applicable (26 required modules / 78 files in `v0.14.0`, or 27 / 81 with optional `qwen3_verify_shared_kv`). When adding or renaming a kernel:

- update the module's expected kernel count in `kernels/build_all.sh`;
- add its prefix to the `_decode128` dispatched-prefix tuple when decode can dispatch it (enforced by static gate `VER-019`);
- keep `install.sh` `KERNEL_STEMS` aligned (covered by `tests/test_kernel_manifest.py`);
- never hide a spill by removing a kernel from the dispatched filter.

**Load-time Level-Zero spill gate (`v0.14.0`, `src/kernel_spill_gate.hpp`, `src/l0_runtime.*`):** `L0Runtime` inspects `zeKernelGetProperties().spillMemSize` on kernel creation. Required kernels fail closed at creation if `spillMemSize != 0`; optional probed kernels fail closed before first dispatch. This catches a SPIR-V JIT spill on an unseen Xe2 SKU instead of silently running a spilling kernel. `XE_ALLOW_KERNEL_SPILLS=1` (exact string `"1"` only) is a diagnostic override, never a supported serving mode.

### 1b. Strict wire, cache, and drafter config contracts (`v0.14.0`)

Binary caches, wire protocols, and drafter manifests must validate every field fail-closed:

- **`XEP3 v1` Tier-3 NVMe prefix cache (`src/qwen4_nvme_prefix_cache.hpp`):** 4096-aligned files, atomic temp+rename writes, dual Castagnoli CRC32C checksums over header and payload, and strict `kv_layout`, `gdn_state_dtype`, and `model_identity_hash` equality on reload. Reject any mismatch instead of silently reusing.
- **`P4DX v1` disaggregated P/D framing (`src/qwen4_pd_protocol.hpp`):** 32-byte little-endian `PdHeader` (magic `'P4DX'`, version `1`, per-frame CRC32C), exact geometry/KV dtype/epoch checks, and canonical SHA-256 digest over the logical snapshot on `PrefillDone`. Abort import on any mismatch, overlap, or truncation.
- **`xedraft_config` (`src/xedraft_contract.hpp`):** strict key allowlist (`format_version: 1`, `block_size` `2..16`, `injection_rank` `16..512` multiple of 16, `compact_vocab_size > 0`, `hint_max_len` `1..16`, bool `in_place_lm_head`, strictly increasing `target_layer_ids`); unknown, missing, or mistyped keys fail closed. `plan_in_place_head` rejects out-of-range/duplicate IDs and TP shard violations; `validate_gdn_draft_tree` rejects any leaf whose parent disagrees with the live GDN state.
- **`dspine_config` (`src/dspine_b16.hpp`) & Gemma-4 manifest v2 (`src/gemma4_config.hpp`):** reject unknown keys, unsupported transfer types (only `"elementwise_gate"`), or invalid `manifest_schema: 2` / `recipe_id` declarations fail-closed.

### 2. DMA lifetime safety

`L0Runtime::h2d()` can be asynchronous. Never return, free, resize, or overwrite a host vector or staging buffer after `h2d()` until the owning queue has synchronized (`l0_.sync()`, or the explicit copy-queue/event contract used by that path). Static gate 6 catches the common local-vector pattern; it is not a substitute for reasoning about events and deferred command lists.

### 3. Bit-exact differential verification

For kernel changes, prove equality against the exact pre-change kernel or a fixed reference implementation:

- multiple seeds and input distributions;
- NaN, Inf, signed zero, subnormal, and large-magnitude cases when the kernel can observe them;
- aligned and non-aligned edge shapes, tails, odd work-group counts, `M` boundaries, and context-depth boundaries;
- exact output bytes or token IDs, not only loose floating-point tolerances, unless the change is explicitly declared approximate;
- unchanged kernel signature, attributes, subgroup size, and reduction order unless the PR intentionally changes the ABI and updates every caller.

**Declared-lossy formats (ManifoldKV, INT4/INT8 KV, W4).** Bit equality against the old kernel is the wrong gate here: a new kernel can match the old one and both can be wrong, or a correct kernel can differ from an old buggy one. Use two gates instead:

1. **Accuracy of the format:** KL divergence and `rel_l2` against the BF16 path on several prompts, with a budget declared before the run.
2. **Correctness of the kernel for that format:** `ndiff = 0` against a CPU/FP32 reference of the same format (same codebooks, packing and rotation; `tests/test_manifold_kv_cpu.cpp` holds the ManifoldKV reference pieces). Compare the unpacked rows exactly; compare attention output within a tolerance declared in the PR, and keep the reduction order fixed.

0 spills proves neither gate (see `skills/intel-xpu-inference-optimisation/references/kernel-doctor/08-wrong-output.md`, "Mixed-width casts of one pointer").

Do not smuggle fast-math behavior into a correctness-preserving kernel: no new fast-math pragma, relaxed division/sqrt, unsafe reassociation, or precision switch outside an explicitly declared approximate arm. Existing per-module flags in `kernels/build_all.sh` are part of the ABI; changing them is a kernel change.

### 4. Speculative greedy parity

Greedy speculative decoding must emit the same token IDs as serial greedy decoding (`ndiff = 0`) for:

- `--mtp-k` / native MTP;
- `--dflash` / DFlash-2, including chained and adaptive-K operation;
- `--dspark`;
- `--suffix-draft` prompt lookup.

The verification batch size must not change a row's arithmetic: no `M`-dependent split-K order, batch-wide activation scale, or precision switch inside the verify range. `XE_G4DF_BATCH_VERIFY=1` for Gemma-4 dense is an explicit opt-in outside this guarantee and must never become the default parity path.

### 5. Static audit gates

Run before every commit:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
./tools/sync_xpu_skill.sh --check
```

`tests/audit_static.py` enforces eleven static gates:

1. OpenCL macro self-shadowing after preprocessing;
2. OpenCL kernel ↔ C++ launch ABI argument counts **and** literal `get_kernel`/`try_get_kernel` name existence across `kernels/*.cl` (prevents a typo from silently disabling a fast path);
3. `VER-019` `_decode128` spill-coverage gate across `kernels/build_all.sh` and `src/*.cpp` (every built kernel has spill coverage, and every kernel loaded from a filtered `*_decode128` module must match that module's 128-GRF 0-spill prefix tuple);
4. C++ `-Wall -Wextra -Wuninitialized` syntax/warning cleanliness;
5. `install.sh` Bash syntax;
6. public hygiene/privacy scan (no private paths, LAN IPs, agent attribution, or internal host wording);
7. async `h2d(.data())` host-vector lifetimes;
8. Docker build context, `LICENSE`/`NOTICE` in runtime image, kernel-file count, and version/kernel-pack SHA parity;
9. every `tests/test_*.cpp` / `test_*.py` is listed in `tests/cpu_suites.py` (run by CI) or excluded there with a reason;
10. SPDX license header on every tracked source file under `src/`, `kernels/`, `tests/` and `tools/` (`python3 tests/add_spdx_headers.py` adds missing ones);
11. `xe-core v2` header contract (`src/xe_core/*.hpp`: single directory, no `*_model.hpp` includes or engine identifiers, no heavy headers or `std::function` in hot headers, CPU suite compiles `-O0 -Werror` and `nm` proves `xe2::core::IDraftPipeline` is the only vtable).

### 6. Release hygiene, benchmark rules & cross-release gate

- Update `CHANGELOG.md` for every user-visible change.
- **NO greedy headline speeds (hard rule):** NEVER publish `--greedy` (`temp=0`) `tok/s` as a headline throughput claim in `README.md`, release notes, charts, social cards, or posts. Reserve `--greedy` strictly for `ndiff = 0` bit-exactness parity gates. Every published decode, speculative, or concurrent `tok/s` number MUST use **real model-card sampling** (e.g. `temp=1.0, top_p=0.95, top_k=20, seed=42` on Qwen4).
- **Full-context scaling required (hard rule):** Always report and plot **both prefill and decode `tok/s` across the whole context window** (`4K -> 16K -> 32K -> 64K -> 128K -> 256K / 512K+`) so real depth falloff is transparent — never cherry-pick only `0K` or `8K`.
- **Honest hardware provenance (hard rule):** Put hardware, model, quantization, context, concurrency, sampling config, sample count, and units next to every performance number. NEVER present `--vram-cap` simulations on B70 as native B570/B580/B50/B60 card receipts; always label them explicitly `VRAM-cap sim on B70`.
- **Visual asset & social copy check:** Visually inspect every generated `.png` chart/social card before committing or publishing to catch overlapping text, clipped labels, or unlabelled simulations. Keep social posts (X, Discord, community drops) **plain text with zero Markdown**, human, and light on numbers — let the charts carry the detailed benchmarks (`skills/xe-serve-release-visuals/SKILL.md`).
- Keep benchmark claims tied to a reproducible command or test file.
- For release before/after claims, run `tools/xe_release_bench.py` (`run --profile standard --out before.json` -> upgrade -> `after.json` -> `compare`) using real model-card sampling (`temp=1.0, top_p=0.95, top_k=20, seed=42`), covering serial, MTP, DFlash-2, long-context `k8v4`/BF16 `S_state`, concurrent HTTP serve, 8K prefill `p99 TBT` stall, prefix-cache return TTFT, and VRAM/capacity.
- **Release Channels, Tagging & Promotion Strategy (permanent):**
  - **Stable Milestones (`v0.X.0`, `Latest`):** Major platform capability, new weight format, or kernel-pack ABI hop (aim for every 2–4 weeks, not daily minor bumps). Updates GitHub `Latest` and Docker `:v0.X.0`, `:0.X`, `:latest`.
  - **Rapid Stable Patch Train (`v0.X.1..N`, `Latest`):** Bug fixes, community PRs, speedups, checkpoints, or drafters; reuses `KERNEL_PACK_VERSION="v0.X.0"` whenever no `.cl` files change (zero kernel-pack rebuild).
  - **Pre-Releases (`v0.X.0-rc.1 -> rc.2 -> rc.N` & `v0.X.Y-alpha.N`, GitHub `Pre-release` flag ON):** Use an iterative `-rc.1 -> rc.2 -> rc.N` train to soak major milestones on community native B580/Pro B50/Pro B60/B65 cards, fold in community PRs/fixes (including `.cl` PRs before freezing the stable ABI), and collect native receipts before promoting `v0.X.0` to `Latest` (`main`). Binary-only `-rc.N` bumps may reuse an earlier `-rc.M` (`M <= N`) kernel pack when no `.cl` files change. Use `-alpha.N` for early opt-in drops of experimental subsystems or new sibling projects (e.g., `v0.1.0-alpha.1`). Pre-releases publish ONLY `:v0.X.Y-<pre>` in GHCR and NEVER move `:latest` or `:0.X`.
  - **Community PR merge rule (HARD RULE):** NEVER close an included community PR with `state: closed` (red badge) after cherry-picking its commits. Always either merge via GitHub (`pull_request_merge`) or merge the PR's exact head commit (`refs/pull/<N>/head`) into the release branch before pushing `main`, so GitHub marks every included PR purple `Merged` and credits the author in the Contributors graph.
  - **Consistent GitHub Release Titles:** `xe-serve v0.X.Y — <Short Plain-English Headline>` (append `(Pre-release)` or `(Alpha)` for pre-releases). NEVER rename existing git tags (breaks `install.sh` / GHCR URLs).
- **Mandatory Pre-Release Qualification Protocol (every minor/major release, run on the exact final release binary before tagging):**
  1. **Card-Tier VRAM & Host-RAM Cap Matrix (zero regressions + exact memory comparison):** Run simulated caps on B70 (explicitly labeled `VRAM-cap sim on B70`) for **B580 (`--vram-cap 11.2`)**, **Pro B50 (`--vram-cap 15.0 --moe-host-gb 14`)**, **16 GB RAM host (`--moe-host-gb 4` + `LM4` NVMe spillover)**, and **Pro B60 (`--vram-cap 22.8`)**, plus native **`1×` and `2× B70`**. Confirm **zero regressions** on existing formats vs the prior release, measure exact **VRAM/RAM footprint deltas** for any new format (e.g. EXL3 vs XeBit), and verify serial + speculative (`MTP`/`DFlash`) speeds with real model-card sampling.
  2. **All Supported Model Families Across Full Context & Unchanged Quality:** Sweep **every supported model architecture** (`Qwen4`, `Gemma-4`, `Qwen3.8 Hybrid`, `NemotronH`, `Llama`, `Inkling-2`, etc.) across its full supported context window (`4K -> 32K -> 128K -> 256K / 1M` as applicable) using real model-card sampling, and confirm unchanged **KL / logit / `ndiff = 0` parity** on every engine.
  3. **Full Documentation & Skills Sync Before Tagging:** Update public docs (`README.md`, `CHANGELOG.md`, `AGENTS.md`, `docs/AGENT-UPGRADE-v*.md`, `docs/BENCHMARKS.md`, `docs/QUANTIZATION-TIERS.md`, `docs/HARDWARE-SETUP-GUIDE.md`, `docs/CLI-REFERENCE.md`), all changed repo skills (`skills/xe-serve-*/SKILL.md`), and the vendored upstream skill (`skills/intel-xpu-inference-optimisation/` verified with `./tools/sync_xpu_skill.sh --check`) with every new kernel law, dead end, and measured receipt.
- **Clean README & Release Onboarding Structure (permanent, enforced by `check_readme_hygiene()`):** Keep `README.md` `<= 200` lines with zero `## What's New` / release-delta walls; keep the Cascadia signpost in the top 35 lines, `## Quick Start` (prereqs, `./install.sh --install-bin`, `xe-serve quickstart`, exact card×RAM recipes) in the top 50 lines, community-verified receipts prominently visible, `model-request.yml`, and the optional privacy-sanitized `tools/xe_release_bench.py report` + `native-hardware-benchmark.yml` callout (also included in every `docs/AGENT-UPGRADE-v*.md` and GitHub Release note). Keep `docs/CASCADIA.md` simple and direct (`<= 90` lines) and `.github/ISSUE_TEMPLATE/native-hardware-benchmark.yml` version-agnostic.
- For lossy KV/weight format quality claims, use `--eval-prefill-logits` / `--eval-prefill-split` with `tests/quality_gate_suite.py` (memmap chunked KL, `pos0` exclusion, `kl_p99`, paired block bootstrap, and `--nc2-known-bad` negative-control rejection).
- Read the full diff for private paths, network addresses, credentials, and attribution; the automated scan is only a floor.

## Minimum verification ladder

Use the smallest rung that proves the change, then climb:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/cpu_suites.py --group cpp,py   # all GPU-free suites, or --only NAME
./kernels/build_all.sh    # when kernel source, flags, counts, or dispatch changed
python3 tests/release_smoke_matrix.py --model <model-dir> [--dflash <drafter-dir>] [--tp2]
```

A kernel, command-list, or collective change needs live greedy parity (`ndiff = 0`) on one GPU and, when TP behavior is touched, both direct-P2P and `XE_TP_NO_P2P=1` host-relay modes.
