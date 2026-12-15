---
name: xe-serve-architecture
description: Architectural map of xe-serve engines, Qwen4 hybrid attention, unified KV/prefix cache, speculative decoding, XeBit quantization, and measured optimization dead ends. Use when navigating src/, choosing where a feature belongs, or explaining why a subsystem exists.
---

# xe-serve architecture

This map reflects the real `src/`, `kernels/`, and `docs/` tree. Treat it as a routing layer: open the named source file before editing.

## Runtime shell

- `src/l0_runtime.*` owns Level-Zero device/context/queues, immediate and recorded command lists, copy-engine (BCS) overlap, module loading, load-time `zeKernelGetProperties().spillMemSize` fail-closed gating (`src/kernel_spill_gate.hpp`), timestamp profiling, device/host allocations, and the hardware-MMU virtual-memory pool. The central performance reason for the runtime is to keep GPU work queue-ordered while the host submits as little as possible.
- `src/xe_core/` holds the five engine-agnostic `xe-core v2` foundation headers (`command_pipeline.hpp`, `draft_pipeline.hpp`, `manifest_v2.hpp`, `step_graph_cache.hpp`, `vmem_pool.hpp`): zero vtables outside `IDraftPipeline`, no `*_model.hpp` includes or engine identifiers, and no heavy standard headers in hot headers.
- `src/main.cpp` wires CLI flags, model-family dispatch, decoding loops, acceptance/rejection logic, server mode, and speculative orchestration.
- `src/http_server.*`, the API-protocol adapter headers, and `proto_common.hpp` implement the frozen HTTP API v1 serving surface (`/v1/capabilities` schema `v1`, `X-Xe-Exact` / `X-Xe-Exact-Reason`, reserved `501` `/v1/sessions/{id}/branches`) without a Python runtime.
- `src/safetensors.*` parses checkpoint metadata and tensors directly. Loaders validate declared formats and geometry rather than guessing from filenames or shapes.

## Engine families

| Engine | Primary files | Why it exists |
|---|---|---|
| `Qwen4Engine` | `src/qwen4_model.*` plus many `qwen4_*` helpers | Qwen4-35B-A3B and related hybrid MoE checkpoints: Hyper-Connections, GDN linear attention, QSA sparse attention, PLE n-gram embeddings, routed-expert offload, MTP, DFlash-2, TP/PP, vision, and compressed KV. |
| `Qwen3HybridEngine` | `src/qwen3_hybrid_model.*`, `qwen3_hybrid_layout.hpp` | Qwen3.5/3.6/3.8 hybrid GDN + full-attention XeBit checkpoints, with native MTP/DFlash-2 and TP support. |
| `Gemma4Engine` | `src/gemma4_model.*`, `gemma4_mtp.*`, `gemma4_dflash.*` | Gemma-4 sparse/dense variants, sliding/full attention KV layouts, MoE residency, and model-specific speculative drafters. |
| `Inkling2Engine` | `src/inkling2_model.*`, `src/inkling2_dspark.*` | Inkling-style native NVFP4/MXFP8 and EXL3 checkpoints with DSpark drafting without offline requantization. |
| `NemotronHEngine` | `src/nemotron_h_model.*`, `src/nemotron_h_dflash.*` | Hybrid Mamba-2 + MoE checkpoints (`30B-A3B`) with XMX DFlash drafting and EXL3/XeBit support. |
| `DeepseekV41Pipeline` | `src/deepseek_v41_model.*`, `src/deepseek_v41_*`, `kernels/deepseek_v41*.cl` | DeepSeek-V4.1-Flash (`748B`/`763B` `1017` & `1214`): MLA + sparse indexer, mHC x4, Engram L3/NVMe tables, 3-tier VRAM→RAM→NVMe EXL3/FP8/MXFP4 MoE offload, DSpark, and `--pp auto` multi-GPU wavefronts. |
| `LlamaDenseEngine` | `src/llama_model.*` | Generic dense Llama/Qwen2/Qwen3/Nanbeige/Mistral-family XeBit4 and EXL3 checkpoints. |

The families are separate because their persistent state, attention cadence, quantization contracts, speculative state rollback, and kernel geometry differ. Shared utilities are extracted only when the contract is genuinely shared.

## Qwen4 execution model

`src/qwen4_model.hpp` documents the target architecture directly: `hc_count = 4` Hyper-Connections, 30 sigmoid-GDN linear-attention layers, 10 QSA sparse-attention layers, a 256-expert MoE plus gated shared expert across 40 layers, host-resident n-gram PLE, and optional native MTP/shadow head.

- **Hyper-Connections:** four parallel hidden streams (`hc_count=4`) are mixed by low-rank projections. They exist in the model architecture, so every attention/MLP boundary must preserve stream order, scaling, and reduction order. TP collectives are fused around these streams where profitable.
- **Layer cadence:** the checkpoint's `layer_types` declare linear vs full attention. For Qwen4-35B-A3B the schedule is 30 GDN layers and 10 QSA full/sparse-attention layers in an every-fourth-layer cadence; the engine reads the declaration and then fail-closes on kernel-specialized geometry.
- **GDN:** linear recurrence state (`60 MiB/slot` FP32 default, or opt-in `30 MiB/slot` via `XE_GDN_SSTATE=bf16` in `src/qwen4_gdn_state.hpp` keeping FP32 recurrence accumulators and tagging snapshots/live state/graph keys by dtype) and convolution rings persist per slot. Chunked prefill uses 64-row WY blocks; uncommitted speculative passes must leave state untouched until accepted tokens are committed.
- **QSA:** full attention uses an indexer with a 2,048-token budget compressed by 4. Positions below `2051` take the dense path; positions at or above `2051` use sparse QSA, with chunks straddling the boundary split into dense-leading and sparse rows (`src/qwen4_step_graph.hpp`). The depth buckets in `Qwen4Engine::depth_bucket` distinguish `<128`, `<2051`, `<8K`, `<32K`, `<64K`, and deeper shapes for recorded graphs and split-KV geometry.
- **Layer-Sliced Prefill (`v0.14.0`):** `--prefill-layer-slice N` (`src/qwen4_layer_slice.hpp`, single-GPU Qwen4 only, incompatible with `--pp`/`--loop`) yields prefill chunks at N-layer boundaries using a lazily allocated inter-slice device stash so active decode slots interleave without stalling (`9.0x–9.25x` lower `p99 TBT`, `exact = True`). `src/qwen4_pd_protocol.hpp` defines the `P4DX v1` disaggregated prefill/decode binary wire contract (contract only; production disaggregated deployment is not yet claimed).
- **PLE:** the large n-gram embedding table is host/NVMe-resident because putting it in VRAM would displace weights and KV. `src/qwen4_ngram.hpp` supports BF16, INT8-row128, and LM4 layouts with explicit binary headers.

## Memory, KV, and prefix reuse

### Hardware-MMU unified paged KV

`L0Runtime::VmemRange` reserves fixed virtual addresses while physical 2 MiB pages are mapped and unmapped dynamically (`zeVirtualMemReserve`, `zePhysicalMemCreate`, `zeVirtualMemMap`). This exists so recorded replay graphs can keep fixed kernel pointers while concurrent serving slots share one physical KV pool. `Qwen4Engine` uses it for the unified pool (`--kv-unified`, `--kv-pool-mb`); exhaustion fails the requesting slot rather than corrupting or stopping unrelated slots.

### Tier-2 and Tier-3 prefix caches

- **Qwen4 Tier-2 (`src/qwen4_prefix_cache.hpp`):** snapshots every mutable structure needed to resume a prefix: PLE convolution ring, GDN recurrent state (tagged by `gdn_state_dtype`) and convolution rings, QSA K/V/indexer state, optional MTP state, and optional DFlash rings. It is a bit-exact hybrid-state checkpoint system, not a text cache. QSA KV and indexer blocks use copy-on-write `Q4CowBuf` chunks of 1,024 tokens (`#50`). Restore compatibility is constrained by GDN 64-row block alignment, system-prefix splits, image boundaries, and MTP ingestion.
- **Qwen4 Tier-3 NVMe (`src/qwen4_nvme_prefix_cache.hpp`, `v0.14.0`):** opt-in spillover (`--prefix-cache-nvme-dir <dir> [--prefix-cache-nvme-gb N]`, default OFF with zero disk I/O or writer threads) persisting cold snapshots evicted from Tier-2 RAM in 4096-aligned `XEP3 v1` files using `O_DIRECT` (buffered + `POSIX_FADV_DONTNEED` fallback on `tmpfs`), atomic temp+rename, dual CRC32C checksums, and fail-closed `kv_layout`/`gdn_state_dtype`/`model_identity_hash` validation (`3.11x` faster `61K` return E2E).
- **Gemma-4 Tier-2 COW (`src/gemma4_prefix_cache.hpp`, `gemma4_t2_v1`, `v0.14.0`):** default ON for dense Gemma-4 without a drafter (`XE_GEMMA4_PREFIX_CACHE=0` / `--no-prefix-cache` to disable; explicit `=1` with a drafter fails closed). Shares immutable 1,024-position blocks across sliding-window rings, shared-KV owners, and `BF16` / `BF16_SHARED` / `INT8_SHARED` layouts (`4.96x` restore at `4.8K`).

### KV compression

`Q4KvQuant` and per-side `Q4KvLayout` (`src/qwen4_kv_layout.hpp`) support symmetric BF16, per-row INT8, packed INT4, ManifoldKV 2–5 bit, and `v0.14.0` asymmetric **`k8v4`** (`--kv-quant k8v4` / `asym`: INT8 keys + Manifold4b values + 4 BF16 V sinks). Native XMX prefill (`qwen4_qsa_xmx_prefill_v2_ki8_vmf4` in `kernels/qwen4_kv_manifold.cl`) fits the full `1,048,576`-token context on one 32 GB Arc Pro B70 at `10.3K` (`8K`) / `9.4K tok/s` (`64K`) prefill (strictly scoped to single-GPU, `--max-concurrent 1`, `--no-vision` Qwen4 MoE). Dense Llama/Qwen models gain zero-spill `d128` `--kv-quant int8` (`2.0x` KV VRAM reduction). Compression is never a smaller type cast; each format owns explicit storage, scale, sink, kernel, snapshot, and parity contracts.

## MoE residency

`src/qwen4_moe_tiers.hpp` implements the three-tier routed-expert path: VRAM slots, pinned host slots, then checkpoint files (with aligned direct-I/O where possible). The design exists because Qwen4's routed experts are too large for small cards, while a decode step touches only `top_k` of 256 experts per layer. Correct pinning and copy-engine upload matter as much as hit rate: a queued copy must never lose its source page.

Two cold-expert hardware arms were evaluated for tight `10–12 GB` cards:
- **`L2 Design F` (Direct Host-USM GPU reads — CLOSED dead end):** letting Xe2 warps read cold experts directly over PCIe Host-USM regressed `-31%` vs BCS copy + VRAM because PCIe round-trip latency stalls Xe2 warps.
- **`L1` Hybrid CPU-GPU cold MoE (`XE_MOE_CPU_COLD=1|fast`, opt-in approximate path, default OFF, outside strict `ndiff = 0`):** evaluates uncached cold experts (`XeBit4` and `XeBit3`, up to `top_k <= 16`) on write-back pinned host RAM via AVX2/VNNI K-split instead of evicting warm VRAM experts, cutting PCIe H2D `46–57%` on tight-VRAM rigs and lifting `Qwen3.8-Flash-Next 180B` (`XeBit3`, `1× B70`) decode to `77.50 tok/s` (`4.54×` over cold baseline).

## Speculative decoding

`src/drafter.hpp` defines the common draft-tree interface. The live engines use several proposal mechanisms but one exact target verification principle:

- **DFlash-2** (`qwen4_dflash2.*`, `qwen3_dflash2.*`, Gemma variants): parallel block drafting; reads draft weights once for a block instead of paying one autoregressive draft pass per token.
- **Native MTP / `1207 MTP`:** uses checkpoint MTP weights or sidecar weights where available, reusing target-head machinery and recorded MTP graphs.
- **DSpark** (`inkling2_dspark.*`): Inkling-specific speculative drafting.
- **Suffix draft** (`SuffixDrafter` in `src/drafter.hpp`): zero-VRAM n-gram prompt lookup, effective on repetitive code/editing/tool output.

Verification compares target outputs against drafts and emits the target replacement on mismatch. Greedy mode must be token-for-token identical to serial decoding; sampled verification has its own distribution-preserving rejection path. Drafting affects proposal quality only; it must not change the target distribution.

## XeBit and INT8 weight tiers

`docs/QUANTIZING-MODELS.md` and `docs/QUANTIZATION-TIERS.md` define the shipped Qwen4 ladder:

| Tier | Contract |
|---|---|
| `XeBit4.3` Compact | W8A16 INT8 dense/shared, XeBit3 MoE `gate_up`, XeBit4 MoE `down_proj` |
| `XeBit4.9` Standard | W8A16 INT8 dense/shared, XeBit4 MoE `gate_up` and `down_proj` |
| `XeBit6.1` Ultra | W8A16 INT8 dense/shared, XeBit4 MoE `gate_up`, all-layer INT8-g128 MoE `down_proj` |
| `XeBit8.6` Max | all-W8A16 INT8 across dense, shared, and routed experts |
| `XeBit3.6m` | mixed 3/4-bit XeBit format superseded in the Qwen4 ladder but still shipped for supported Qwen3.5/3.8-family checkpoints |

### Native EXL3 and L2-Strip prefill (`v0.15.0`)

All 6 engines load open EXL3 (`mul1`) checkpoints natively with no conversion (`src/*_exl3.hpp`), and **`xe-serve` is EXL3-first across all Intel Arc tiers (10 GB to 2× 32 GB)** (`EXL3 4.17` on 24–32 GB / `2×`, `EXL3 3.65` quality or `EXL3 3.17` speed on 10–16 GB — full 27-checkpoint Pareto & dead ends in `skills/xe-serve-quantization-and-moe-offload/SKILL.md`). Dense prefill uses L2-Strip (`src/exl3_dense_prefill*.hpp`, kernel `exl3_dense_prefill_l2`): dequantize once into L2, then one XMX GEMM. `--exl3-prefill-dtype auto` picks INT8 on Qwen3.8-27B (`1.97x`) and Llama-3.1 8B (`1.43x`), and exact FP16 on Gemma-4 12B (`+14.2%` at `4K`, `+15.7%` at `32K`): its `48`-layer residual + softcap amplifies INT8 noise. Upstream Qwen4 EXL3 embedded non-BF16 vision and EXL3 `mtp3.safetensors` auto-disable cleanly unless explicitly requested.

NemotronH 30B-A3B routes through near-tied MoE router scores, so the FP32 summation order in `add_rmsnorm_bf16` changes which experts win. Keep that reduction order fixed, and compare layer outputs bit for bit before touching it (`21` of `23` layers were bit-identical in the `v0.15.0` check).

The release kernel pack holds `29` required modules (`87` files = `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin` each); `30` modules build with `0 B` spill, and the optional `qwen3_verify_shared_kv` is not packed.

`XeBit` sub-byte weights use blockwise Hadamard-128 rotation and group-16 two-stage scales. W8A16 checkpoint modules are declared as either `int8_g128` or `int8_had128` in `quantization_config`; `src/qwen4_i8_tiers.hpp` validates dtype, shape, scale shape, group size, Hadamard block, and module declarations before launch.

Small adapter-like tensors are a separate contract. The loop adapter loader (`src/qwen4_loop_adapter.hpp`) requires exact BF16 low-rank matrices and FP32 gate/norm vectors, validates tensor count and SHA-256, requires `coda_lora_layers = 0`, and rejects unexpected LoRA tensors. Those tensors are tiny, dynamically applied runtime operands; requantizing them to INT8 is not a drop-in optimization and would need a separate quality plus parity experiment. Large bandwidth-bound projections are the quantization targets.

## Measured traps and dead ends

These are documented in `docs/optimization_playbook.md` and source comments so contributors do not rediscover them:

- Speed work before serial-vs-verify `ndiff = 0` is wasted.
- Do not compile memory-bound decode kernels only for 256 GRF; decode/small-`M` kernels use 128 GRF for occupancy while large prefill tiles use 256 GRF.
- Private-array forms of Intel 2D block reads can copy through staging registers; prefer value-returning block-read builtins where the kernel contract uses them.
- A tile carried across iterations into DPAS can be copied by the compiler; load inside the consuming iteration and double-buffer deliberately.
- Do not split an uncommitted GDN pass; speculative state must remain untouched until commit.
- Recorded command lists freeze scalar kernel arguments. Per-step values belong in device buffers or carefully lifetime-managed host staging.
- GPU timestamp profiling disables graph replay and deferral, so profiled wall time is not production wall time.
- Adaptive-K must learn verify cost online. A stale cost table once overcharged a verify row and cut the selected draft depth from 7 to 3.
- Tensor parallelism must work without peer-to-peer. Host-USM relay is a supported path, not a debug hack.
- `O_DIRECT` expert offload currently depends on aligned expert sizing; otherwise tier 3 falls back to buffered reads.
- Direct Host-USM PCIe GPU reads for cold MoE experts (`L2 Design F`) regress `-31%` vs BCS copy + VRAM because PCIe read latency stalls Xe2 warps; do not revisit without a different interconnect.
- Coupling drafter graph replay to target `use_graph_replay_` needlessly kills drafter replay on every MoE-cache card, `--pp`, and `XE_ADAPTIVE_K_U=1`; keep `Qwen4DFlash2::use_graph_` independent.
- Layer-major prefill (`forward_prefill_layer_major`): (1) `kL0Margin` must take `std::max(..., vram_reserve_bytes())` so `TempDevs` never exceeds `check_vram_budget`; (2) synchronous `page_state` (`stage_in`/`stage_out` with `l0_.sync()`) must be gated on `2 * 4 * (sc_page - 1) * (hc+blk+inj) * L * n_groups < saved_passes * cold_pass_bytes` (unguarded paging collapsed `180B` `32K/64K` prefill from `3.5K` to `1.5K tok/s`); (3) unify `d_lm_xi8`/`d_lm_sx`/`d_lm_exp_out` into contiguous `[P_sc]` slabs with sub-wave partitioning (`<= chunk_size * top_k` rows), pinned `h_lm_topk`, and 2-ahead fence-free BCS `stage()` before `wave 0`.
- Exact non-lossy prefill dead ends (proven by Xe2 roofline arithmetic):
  - Faster 100% bit-exact speculative prefill (prefill is already compute/DRAM-saturated).
  - Ozaki / digit-split INT8 DPAS emulation of BF16 GEMMs on Xe2 (requires 3–4 slices = `3–8×` slower than BF16 DPAS).
  - Blelloch parallel prefix scan over GDN `S_state` (`3×` work, non-bit-exact, GPU already saturated at `M=4096`).
  - Strassen/Winograd and single cross-layer mega-kernels.
  - Trusting `XE_SERVE_PROFILE=1` per-step ms as unperturbed wall time (inserts `162` forced GPU `sync()` barriers; use Level Zero HW global timestamps `zeCommandListAppendWriteGlobalTimestamp` for production profiling).
- Exact `1× B70` vs `2× B70` prefill rooflines: `Qwen4-35B-A3B` (`4K`) hits a current-kernel DRAM traffic floor near `191.6 ms` (`14.1–15.9K tok/s` exact on `1× B70`), while `20.0–23.4K tok/s` exact requires `2× B70` (`--tp 2`) with compute-overlapped INT8 SP collectives.
- **SLM LUT ultra-low-bit formats (`QuIP# E8P`, `HYB-256`)** choke on Xe2 LSC SLM ports and bank conflicts (`~6.5` eff. cycles/wt, capping B60/B70 at `236–441 GB/s`); lookup-free shift-register trellis (`EXL3 MUL1` with 1-cycle `dp4a`, zero SLM LUTs) is the Xe2-native path.
- **Host/loader bottlenecks outside the default Qwen4 GPU path (all fixed in `v0.15.0` — never re-introduce):** (1) single-threaded MoE safetensors unpacking (`Gemma4Engine::load_moe_experts` / `load_exl3_moe_proj_g4` now parallelize across up to 16 `std::thread` workers in 32-expert chunks); (2) per-block `::mmap()` VMA exhaustion in `Q4CowBuf` and unpinned per-block Tier-2 snapshot DMA (see `xe-serve-kv-and-prefix-cache`); (3) full-vocab `248K` mask caching, `O(N)` BPE string merges, full-vocab `std::sort` in `Sampler::build_dist`, and per-row `d2h + sync` in `Qwen4BatchScheduler` (see `xe-serve-serving-and-protocols`); (4) scalar prefill/uncoalesced low-rank kernels in Gemma-4 shared-U `D=512`, Llama `D=256`, Inkling-2/DSpark, NemotronH DFlash XMX (`1.92×` faster draft), and Qwen4 `--loop`/`--lora` (see `xe-serve-kernel-pr`; note 2-stage DRAM-spilling Mamba-2 SSD regressed `+84 ms` vs register-resident `nh_mamba_ssm_chunk_bf16` and was rejected).
- EXL3 / INT8-KV prefill dead ends on B70 (do not revisit without a different L2/ALU balance): (1) `WY_SUB=512` on `1×` (`Hv=32`) spills L2 (`+3.15 ms` at `8K`; keep `256` for `Hv>=32`, `1024` for TP=2 `Hv<=16`); (2) BF16 VNNI HC weights (`+640 MiB`) and `hc_m_sub=512` regress TP=2 (`+3..+10 ms`) from 2× weight reads; (3) tile-order MoE input Hadamard (`gu_tile_i8`) regresses `+9..+12 ms` vs `tok_i8` from 8× scattered `X_bf16` reads; (4) `hc_down` `32M×128N` is flat/slower on GPU TS (`+0.12..+0.44 ms`); (5) N-strip-mined MoE `down_proj + reduce` (`256`-col strips on `1× 4K`) cuts `reduce` `-4.64 ms` but loses `A_down` L2 reuse across 8 strip launches (`+7.32 ms` `down_proj`, net `+2.5..+4.9 ms` slower). Also compile any kernel fusing TP INT8 block-128 quantization in a `-cl-fp32-correctly-rounded-divide-sqrt` module (`qwen4_ops.cl`) so IEEE divide stays `0-ULP` bit-exact.
- See `docs/DRAFTING-ARCHITECTURE.md` for the full `v0.14.0` Xe2 drafting playbook and Day-0 model bring-up checklist.

## Focused deep dives

Once the broad subsystem is clear, switch to the narrow contributor playbook instead of re-reading this map: speculative decoding (`skills/xe-serve-speculative-decoding/SKILL.md`), KV/prefix cache (`skills/xe-serve-kv-and-prefix-cache/SKILL.md`), quantization/MoE offload (`skills/xe-serve-quantization-and-moe-offload/SKILL.md`), serving protocols (`skills/xe-serve-serving-and-protocols/SKILL.md`), multi-GPU/graph replay (`skills/xe-serve-multi-gpu-and-graphs/SKILL.md`), or adding a model (`skills/xe-serve-adding-a-model/SKILL.md`).
