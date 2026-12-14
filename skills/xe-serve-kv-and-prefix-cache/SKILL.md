---
name: xe-serve-kv-and-prefix-cache
description: Deep contributor guide to xe-serve KV memory and prefix reuse: hardware-MMU unified paged KV, fail-one-request exhaustion, Tier-1/Tier-2 prefix cache, COW snapshots, QSA dense/sparse boundary, KV quantization formats, and CPU/live verification. Use for PRs touching KV allocation, paging, context length, prefix restore, snapshots, cache metrics, or kv-quant kernels.
---

# xe-serve KV and prefix cache

KV work is memory-consistency work. A fast cache that restores the wrong state, frees pages early, or kills unrelated requests is a correctness regression. Preserve fixed device pointers, exact hybrid state, and failure isolation before optimizing capacity or hit rate.

## Subsystem map

| Component | Main files | Contract |
|---|---|---|
| Hardware-MMU KV pool | `src/l0_runtime.hpp`, `src/l0_runtime.cpp`, `src/qwen4_model.hpp`, `src/qwen4_model.cpp`, `src/kv_pool_admission.hpp` | fixed virtual addresses, physical pages mapped on demand in 2 MiB chunks |
| VRAM reserve | `src/vram_reserve.hpp` | `--vram-reserve-mb` / `XE_VRAM_RESERVE_MB`, fail-closed `128..16384 MiB` |
| Qwen4 Tier-2 prefix cache | `src/qwen4_prefix_cache.hpp`, snapshot/restore code in `src/qwen4_model.cpp` | bit-exact host snapshots of all mutable hybrid state (dtype-tagged for GDN `S_state`) |
| Qwen4 Tier-3 NVMe spillover (`XEP3 v1`) | `src/qwen4_nvme_prefix_cache.hpp`, `src/qwen4_prefix_cache.hpp` | opt-in 4096-aligned `O_DIRECT` + dual CRC32C NVMe persistence with strict layout/model/dtype checks |
| Gemma-4 Tier-2 COW cache (`gemma4_t2_v1`) | `src/gemma4_prefix_cache.hpp`, `src/gemma4_model.*` | default ON (no drafter) 1024-pos COW blocks for sliding-window rings & shared-KV owners |
| QSA shape and indexer rows | `src/qwen4_step_graph.hpp`, `src/qwen4_idx_rows.hpp`, `src/qwen4_qsa_score_stride.hpp` | dense below 2051, sparse at/after 2051, deterministic graph keys |
| KV compression & per-side layout | `src/qwen4_kv_layout.hpp`, `src/qwen4_gdn_state.hpp`, `kernels/qwen4_kv_int4.cl`, `kernels/qwen4_kv_manifold.cl`, `kernels/xe2_ops.cl` | BF16, INT8, INT4, ManifoldKV 2–5b, asymmetric `k8v4` (`1M` on 1× B70), BF16 GDN `S_state`, Llama `d128` INT8 KV |
| Cache observability | `src/http_metrics.hpp`, `src/http_observability.hpp` | hit/miss/refusal and KV-pool metrics must mean what they say |

## Hardware-MMU unified paged KV

`L0Runtime::vmem_init` chooses a target chunk of 2 MiB to match Xe2 large pages. `vmem_reserve` reserves a fixed virtual range; `vmem_ensure_mapped_all` grows every range of a slot in one all-or-nothing call (a refusal rolls back to the state before the call, and `vmem_unmap_all` keeps its books exact when the driver refuses an unmap), reusing or allocating physical chunks; `vmem_unmap_all` returns physical chunks to the shared free list. Recorded command lists can therefore keep fixed device pointers while slots share one physical pool.

`Qwen4Engine` uses this for `--kv-unified` / `--kv-pool-mb`. Each QSA layer reserves K/V and indexer pool ranges; INT8/INT4/ManifoldKV also reserve scale rows. Rank 0 additionally reserves MTP ranges when native MTP is present. The startup log reports slots, virtual `max_seq`, physical pool bytes, page count, approximate pooled tokens, KV format, and base VRAM.

Exhaustion semantics are deliberate:

- Admission is chunk-exact: `src/kv_pool_admission.hpp` holds the per-range table (`kv_slot_ranges`) that `ensure_slot_kv_capacity` grows slots with, and the scheduler admits a job only when the sum of every running job's lifetime commit (`max(mapped, ceil(bytes(prompt + max_tokens) / chunk))` per range) plus its own fits the pool. Never estimate capacity as pool bytes / bytes per token: each of a slot's ~33 ranges rounds up to a whole chunk.
- `kv_pool_capacity_tokens()` is the largest prompt + generation one request can hold alone; the HTTP layer refuses past it with 400 before any header. A job that fits only after others finish waits in the queue.
- `Q4KvPoolExhausted` carries slot id, needed tokens, and the chunks needed, free, and in the pool. Admission makes it unreachable; it stays as the invariant guard.
- The message tells the operator to use `--kv-quant int8 or int4`, reduce `--max-concurrent`, or increase `--kv-pool-mb`.
- Under TP, rank capacities differ because rank 0 can hold MTP KV. `Qwen4TPGroup::init_slot_pool` computes the group limit as the minimum rank capacity; surplus pages on another rank are not a group resource.
- The scheduler fails the request that needed the pages and lets unrelated slots continue. Do not requeue forever, poison the engine, or silently truncate the prompt.
- Pool accounting is serialized through VMEM mutexes. New concurrency code must not map/unmap outside the owning lifetime contract.
- A new pool path must be exercised with the driver fault injection in `tests/test_kv_pool_concurrency_cpu.cpp` (refused page, refused map, refused unmap, double-map/double-unmap counters). Host buffers handed to async `h2d`/`d2h` must outlive the copies on the exception path too: hold `L0Runtime::DmaUnwindGuard`.
- CPU check: `tests/test_kv_pool_admission_cpu.cpp` (mock pool + scheduler; no admitted job may meet an exhausted pool).
- Live check: `tests/stress_kv_pool_prefix.py` (small `--kv-pool-mb`, shared prefixes, cancels mid-prefill, then a pool-sized prompt once idle).

`src/vram_reserve.hpp` reserves driver/runtime headroom before auto-sizing. On unconfigured small cards, `vram_reserve_kv_pool_bytes` clamps the default reserve for KV sizing; explicit user configuration wins.

## QSA dense/sparse boundary and graph keys

Qwen4 full attention is not one uniform sparse path:

- `Qwen4Engine::depth_bucket` buckets positions as `<128`, `<2051`, `<8192`, `<32768`, `<65536`, and deeper.
- Position `2051` is the first sparse position. `q4_qsa_chunk_shape` in `src/qwen4_step_graph.hpp` computes `m_dense` for leading rows of a chunk that straddles that boundary and computes the exact score stride.
- `q4_qsa_replay_shape` widens score stride to a power of two for replayed graphs. Widening changes storage location, not values, because score kernels stop at each query's own position.
- `qwen4_qsa_score_stride` in `src/qwen4_qsa_score_stride.hpp` supplies bucket-stable caps `{512, 512, 2048, 8192, 16384, 262144}`; prefill chunks take `q4_qsa_chunk_shape` (exact) or `q4_qsa_replay_shape` (power-of-two, recorded lists) from `src/qwen4_step_graph.hpp`.
- `qwen4_idx_q_tile` in `src/qwen4_idx_rows.hpp` sizes indexer query tiles so `[rows, score_stride]` FP32 scores fit a 12 MiB L2 target while retaining the old fixed tile floors at large strides.

A chunk-boundary, depth-bucket, or stride change can invalidate recorded command lists. Include `M`, slot, bucket, lm-head/verify mode, QSA shape, and staging bank in graph keys exactly as `Q4StepGraphKey` does; never key only by depth.

## Tier-1 and Tier-2 prefix reuse

Tier-1 reuse is the exact committed token state already resident in a live slot. `Q4LiveSlotState::match_strict_prefix` requires a strict prefix, matching MTP/DFlash modes, and matching image boundaries. It never reuses a prefix equal to the full prompt because at least one fresh token must run to produce logits. In the multi-slot admission loop the MTP requirement is relaxed only once more jobs are active than one MTP round can cover (`q4_live_match_may_skip_mtp`, `src/qwen4_live_slot_mtp.hpp`): plain batched decode above `q4_max_mtp_slots()` decoding slots marks every decoding slot's MTP KV stale (`has_mtp = false`) while its KV / GDN prefix stays exact, and a job that reuses such a slot only through the relaxed match starts without MTP (`q4_job_mtp_ready`) instead of losing the Tier-1 hit. Below that load the full rule applies. A job admitted through the relaxed match runs without MTP, takes no mid-prompt Tier-2 checkpoint from a non-natural start, stores only entries without MTP state (which an MTP request cannot restore) and leaves its slot without MTP state, so a later turn at low load can find neither the live slot nor a snapshot. The match is all-or-nothing on tokens, so the next turn's rendered prompt must reproduce what the model generated: tool-call `arguments` therefore keep the generated parameter order through response, request and render (see the serving-and-protocols skill); any re-ordering there makes the match return 0.

Tier-2 is much stronger than a text cache. `Q4RankSnapshot` captures:

- the layer-1 PLE convolution ring;
- every GDN recurrent `S_state` and convolution ring;
- every QSA K/V row, scale row when quantized, ManifoldKV sink rows, raw indexer ring, and compressed indexer pool;
- optional rank-0 MTP state;
- optional DFlash sliding-window K/V in `Q4PrefixEntry`.

The restore is bit-exact only under the documented row grouping. `Tier2CheckpointPlan` in `src/qwen4_prefix_cache.hpp` encodes:

1. **system checkpoint** — aligned 64-row boundary at or below system+tool prefix, active only when at least 256 tokens;
2. **ladder checkpoint** — natural boundaries at or past rungs starting at 8192 and doubling;
3. **tail checkpoint** — last natural boundary at least 64 tokens before prompt end;
4. **end checkpoint** — prompt ending exactly on a natural boundary.

“Natural” means 64-row aligned relative to the applicable system split. A run that started from a non-natural live/snapshot length cannot take reproducible mid-prompt snapshots. Image boundaries further constrain restore: `q4_image_prefix_boundary` and `q4_vision_chunk_tokens` prevent cutting through an image or an MTP image-token dependency.

### Copy-on-write host blocks, Tier-3 NVMe spillover, and Gemma-4 Tier-2 (`v0.14.0`)

`Q4CowBuf` stores QSA KV/indexer data in immutable shared 1024-token blocks. `Q4PrefixCache::deduplicate_cow_locked` shares blocks between entries when tokens, image boundaries, split compatibility, layer layout, `gdn_state_dtype`, and block byte layout match. Accounting is per shared block through `block_refs_`; do not charge one shared block multiple times or free it while any entry references it.

- **Slab-pooled host allocations (`Q4PageSlabPool` in `src/host_page_alloc.hpp`):** Never issue one raw `::mmap()` / `::munmap()` per `Q4CowBuf` block! At `256K–1M` context, thousands of individual `mmap` VMAs blow through Linux's `vm.max_map_count = 65,530` limit and cause `mmap` TLB-shootdown stalls on capture/eviction. `Q4PageSlabPool` sub-allocates blocks `<= 512 KiB` from `8 MiB` `::mmap()` slabs (with `O(log N)` `std::map::upper_bound` owner lookup), calls `madvise(MADV_DONTNEED)` immediately on slot free to release physical RSS and guarantee zero-fill on reuse, and `::munmap()`s empty slabs.
- **Staged pinned bulk DMA (`capture_rank_snapshot` / `restore_rank_snapshot` in `src/qwen4_model.cpp`):** Never issue thousands of unpinned per-block `h2d()`/`d2h()` calls during Tier-2 snapshot capture or restore. Stage transfers through the `32 MiB` pinned `h_snap_pinned_` buffer in contiguous bulk DMA chunks (`l0_.sync()` before reading/reusing the staging buffer).

The cache budget comes from host `MemAvailable`: disabled below 8 GiB, auto `min(4096 MiB, 25%)`, explicit `--prefix-cache-mb` clamped to 25%. Capture refusal is not a lookup miss. `capture_refused`, `capture_refused_max_bytes`, and `capture_refused_max_tokens` feed metrics so operators can size the budget.

- **Tier-3 NVMe spillover (`XEP3 v1`, `src/qwen4_nvme_prefix_cache.hpp`):** opt-in via `--prefix-cache-nvme-dir <dir>` (or `XE_PREFIX_CACHE_NVME_DIR`) and `--prefix-cache-nvme-gb N` (`1..4096 GiB`, default `32`). Default is OFF (zero disk I/O, zero background writer threads). Cold snapshots evicted from Tier-2 RAM spill into 4096-aligned `XEP3 v1` files using atomic temp+rename writes, dual Castagnoli CRC32C checksums, bounded LRU quota, and `O_DIRECT` (falling back to buffered I/O + `POSIX_FADV_DONTNEED` on `tmpfs`/FUSE). Reload fails closed on any `kv_layout`, `gdn_state_dtype`, or `model_identity_hash` mismatch (`3.11x` faster `61K` alternating-session return E2E, `exact = True`).
- **Gemma-4 Tier-2 COW (`gemma4_t2_v1`, `src/gemma4_prefix_cache.hpp`):** default ON for dense Gemma-4 when no drafter (`--dflash` / `--mtp-k`) is active (`XE_GEMMA4_PREFIX_CACHE=0` or `--no-prefix-cache` disables; `XE_GEMMA4_PREFIX_CACHE_MB` sets budget, default `min(4096 MiB, 25% of MemAvailable)`; explicit `=1` with a drafter fails closed). Shares immutable 1024-position blocks across sliding-window rings, shared-KV owners, and `BF16` / `BF16_SHARED` / `INT8_SHARED` layouts with identity and checksum validation before device writes (`4.96x` restore at `4.8K`, `exact = True`).
- **`gdn_state_dtype` isolation (`src/qwen4_gdn_state.hpp`):** `XE_GDN_SSTATE=bf16` (opt-in; strict `"fp32"` / `"bf16"` parser) halves GDN recurrent `S_state` (`60 -> 30 MiB/slot`) while keeping FP32 recurrence accumulators (`+5.1%` at `65K`, 4/4 depths exact, KL pass). `Q4PrefixCache`, `Q4RankSnapshot`, `Q4LiveSlotState`, COW dedup, Tier-3 `XEP3 v1`, and recorded graph keys all carry `gdn_state_dtype` so FP32 and BF16 state can never mix.

## KV quantization formats

`Q4KvQuant` and per-side `Q4KvLayout` (`src/qwen4_kv_layout.hpp`) are the single source of truth: symmetric `Bf16`, `Int8`, `Int4`, `Manifold2b..5b`, plus `v0.14.0` asymmetric **`k8v4`** (`--kv-quant k8v4` / `asym`: K=`Int8`, V=`Manifold4b`). Every other mixed K/V pair is rejected fail-closed. `q4_kv_row` defines exact per-token/per-head row bytes and scale bytes; `Q4RankSnapshotV2` versions and checksums both sides; never infer layout from tensor shape or filename.

Current fail-closed constraints include:

- INT4, ManifoldKV, and `k8v4` Qwen4 kernels require `head_dim == 256`;
- INT8 uses one FP32 scale per head row (and dense Llama/Qwen `d128` now also supports zero-spill `--kv-quant int8` via `kernels/xe2_ops.cl`, `XE_LLAMA_KV_INT8=0` forces BF16);
- INT4 packs two values per byte and one FP16 scale per 32 dimensions;
- ManifoldKV stores packed 2/3/4/5-bit rows plus one FP32 scale and keeps four exact BF16 attention sink tokens per K/V head;
- **`k8v4` (`--kv-quant k8v4` / `asym`)** pairs INT8 rotated keys (no K sinks) with Manifold4b values + 4 BF16 V sinks and native XMX prefill (`qwen4_qsa_xmx_prefill_v2_ki8_vmf4`, `10,261 tok/s` @ `8K` / `9,366` @ `64K`, `XE_K8V4_XMX_PREFILL=0` A/B toggle). Fits `1,048,576` (`1M`) tokens on one 32 GB Arc Pro B70 (`30.30 GiB` allocated VRAM, `P-dec kl_p99 = 0.2066 < int8 0.2198`, `NC2` rejected). Deliberately narrow fail-closed scope: Qwen4 MoE only, `--tp 1`, `--pp 1`, `--max-concurrent 1`, and `--no-vision`;
- some batched multi-slot and graph paths exclude INT4/ManifoldKV until their kernels are wired; follow the runtime fail-closed checks rather than forcing replay.

The kernels live in `kernels/qwen4_kv_int4.cl`, `kernels/qwen4_kv_manifold.cl`, and `kernels/xe2_ops.cl`. Any kernel edit must pass the zero-spill gate (build-time + load-time `spillMemSize`) and bit-exact differential tests; compression is approximate only where the format is explicitly approximate. For a lossy format, bit equality with the old kernel is not the gate: use KL / `rel_l2` versus BF16 (`--eval-prefill-logits` + `tests/quality_gate_suite.py` with `--nc2-known-bad`) plus `ndiff = 0` versus a CPU/FP32 reference of the same format (`xe-serve-contracts`, contract 3). Snapshot and restore must cover data rows, scale rows, and sink rows together.

## CPU-first tests

Use the narrowest relevant test before any GPU run:

- `tests/test_kv_pool_concurrency_cpu.cpp` — VMEM/pool concurrency and exhaustion behavior;
- `tests/test_kv_pool_admission_cpu.cpp` — chunk-exact admission table and scheduler queuing;
- `tests/test_kv_int4_cpu.cpp` — INT4 row layout, packing, scales, and reference math;
- `tests/test_manifold_kv_cpu.cpp` — ManifoldKV codebooks/layout/sink accounting;
- `tests/test_q4_asymmetric_kv_cpu.cpp` — `Q4KvLayout` `k8v4`, `Q4RankSnapshotV2`, and VRAM byte model;
- `tests/test_nvme_prefix_cache_cpu.cpp` — `XEP3 v1` Tier-3 NVMe spillover, CRC32C, LRU quota, and fail-closed reload;
- `tests/test_gemma4_prefix_cache_cpu.cpp` — `gemma4_t2_v1` COW blocks, sliding-window rings, shared-KV owners;
- `tests/test_gdn_bf16_sstate_cpu.cpp` — `XE_GDN_SSTATE=bf16` parsing, snapshot/graph dtype isolation;
- `tests/test_llama_kv_i8_cpu.cpp` — dense Llama/Qwen `d128` INT8 KV layout;
- `tests/test_async_prefix_snapshot_protocol.py` — asynchronous snapshot ordering and completion protocol;
- `tests/test_prefix_cache_parity.py` — prefix restore parity expectations;
- `tests/test_tier2_split_parity.py` — split-boundary compatibility;
- `tests/test_qwen4_idx_rows_cpu.cpp` — indexer row tiling and score-buffer sizing;
- `tests/test_qwen4_qsa_score_stride_cpu.cpp` — stride and bucket behavior;
- `tests/test_vram_reserve_cpu.cpp` — reserve parsing and sizing;
- `tests/test_i8_tiers_and_prefix.cpp` — Tier-2 plan, COW dedup, budget and the Cache-Miss Inspector (including `evicted_by_budget` / `capture_refused`).

Then run:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir> [--tp2]
```

## PR review checklist

1. State whether the change touches virtual reservation, physical mapping, slot lifetime, snapshot capture/restore, indexer geometry, or a KV kernel.
2. Prove pool exhaustion fails only the requesting slot and unrelated slots continue.
3. Prove live-slot, system, ladder, tail, and end snapshot behavior at 64-row and non-64-row boundaries.
4. Include image-boundary and MTP-enabled cases when touching prefix restore.
5. Include BF16 plus the affected quantized format; for ManifoldKV include sink rows across snapshot/restore.
6. Check graph invalidation: depth bucket, dense-leading row count, score stride, staging bank, slot, and `M`.
7. Report effective prefix-cache budget and capture-refusal metrics when changing sizing.
8. Keep `/metrics` semantics precise: cache hits by tier, misses, saved tokens, bytes, capture refusals, and `xe_serve_kv_pool_exhausted_total` are different signals. `xe_serve_scheduler_admission_blocked_iterations_total{reason="kv_pool_admit"}` counts scheduler loop iterations that ended admission on `KvAdmit::Wait`, and `xe_serve_scheduler_queue_seconds{reason="kv_pool_admit"}` counts requests admitted after that wait; neither is an exhaustion event.
