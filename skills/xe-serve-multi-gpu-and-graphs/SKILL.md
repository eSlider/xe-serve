---
name: xe-serve-multi-gpu-and-graphs
description: Deep contributor guide to xe-serve tensor parallelism, pipeline parallelism, Level-Zero command-list graphs, fixed-pointer invariants, graph cache keys/invalidation, multi-slot batching, host profiling, and bounded spin synchronization. Use for PRs touching --tp, --pp, P2P or host relay, graph replay, batching, device topology, or synchronization performance.
---

# xe-serve multi-GPU and graphs

Multi-GPU and graph replay are correctness systems built on fixed memory and event ordering. A graph is valid only while every embedded device pointer and shape key is invariant. A communication optimization is valid only when it preserves the same arithmetic order and bounded failure behavior in both P2P and non-P2P modes.

## Subsystem map

| Area | Main files | CPU-first tests |
|---|---|---|
| TP dependency scheduling | `src/qwen4_tp_pipeline.hpp`, TP code in `src/qwen4_model.cpp` | `tests/test_qwen4_tp_ctor.cpp`, `tests/test_non_p2p_tp_host.cpp` |
| INT8 TP prefill collectives & `--tp-ratio` | `src/qwen4_tp_int8.hpp`, `src/qwen4_tp_ratio.hpp` | `tests/test_qwen4_tp_int8_ratio_cpu.cpp` |
| Pipeline splitting | `src/qwen4_pp_split.hpp` | `tests/test_qwen4_pp_split_cpu.cpp` |
| Graph shape/key logic & GDN dtype isolation | `src/qwen4_step_graph.hpp`, `src/qwen4_gdn_state.hpp`, `src/qwen4_model.cpp` | `tests/test_qwen4_qsa_score_stride_cpu.cpp`, `tests/test_qwen4_multi_slot_graph_cache.cpp`, `tests/test_gdn_bf16_sstate_cpu.cpp` |
| Multi-slot XMX dispatch & execution | `src/qwen4_multislot_dispatch.hpp`, `src/qwen4_model.*`, `kernels/xe2_ops.cl` | `tests/test_qwen4_multislot_exactness_cpu.cpp`, `tests/test_qwen4_multi_slot_graph_cache.cpp` |
| Host pipeline overlap | TP/PP orchestration in `src/qwen4_model.cpp` | `tests/test_host_pipeline_cpu.cpp` |
| Host phase profiling | `src/host_profile.hpp` | inspect logs with `XE_SERVE_HOST_PROFILE=1` |
| Bounded spin sync | `src/spin_wait.hpp` | compare blocking/sync behavior under load |

## TP=2 execution model

`--tp 2` constructs one shared Level-Zero context across both GPUs in `Qwen4TPGroup`. It checks `zeDeviceCanAccessPeer` for every pair and starts in direct P2P mode only when all peers can access each other. `XE_TP_NO_P2P` forces the non-P2P path. The startup log distinguishes:

- direct P2P VRAM;
- GPU-direct Host-USM write-combining relay with zero CPU synchronization.

Do not treat non-P2P as an untested fallback. `tests/test_non_p2p_tp_host.cpp` covers host-relay behavior, and any communication PR should run both modes.

`src/qwen4_tp_pipeline.hpp` is a pure dependency scheduler. `q4_tp_pipe_phase` emits hyper-connection, all-gather, block, reduce-scatter, pull, and wait operations for two ranks, two tiles, and either direct or relay mode. It deliberately tracks both destination readiness and outgoing DMA completion. Reusing a buffer only because the consumer read it is not enough if the copy engine still needs the source.

The full-layer overlap path in `qwen4_model.cpp` records per-layer plans, validates rank ownership, tile rows, copy-event pool capacity, and matching rank dependency plans. It throws fail-closed errors when the plan records no eligible hyper-connection calls or event references are out of range. Preserve those checks; overlap bugs otherwise appear as rare corruption.

## Communication invariants

1. **Bounded peer waits.** A peer wait must eventually fall back or error; it cannot spin forever while appearing healthy.
2. **No hidden CPU sync in the hot path.** The non-P2P relay is GPU-direct Host USM WC. If a change adds host blocking, say so and measure it.
3. **Arithmetic order is part of the protocol.** Fused all-reduce, two-sum reduction, and host relay kernels are not interchangeable merely because they move the same bytes.
4. **Event pools are finite.** Validate indexes before use; failure must be a construction-time or submission-time error, not memory corruption.
5. **TP feature gates are explicit.** `--moe-cache-slots` is currently rejected for TP, and `--pp` has its own model-type restrictions in `src/main.cpp`.
6. **DFlash TP is opt-in.** `XE_DFLASH_TP=1` has its own drafter-private reductions and sharding rules; do not confuse target-model TP with drafter TP.
7. **Opt-in INT8 TP=2 prefill collectives (`--tp-collective-dtype int8` / `XE_TP_PREFILL_INT8=1`, `src/qwen4_tp_int8.hpp`):** uses per-128-block INT8 + FP32 scale across AllReduce and sequence-parallel Reduce-Scatter / All-Gather (non-overlap and BCS/CCS overlap, P2P and Host-USM), reducing collective wire bytes by **`1.94x`**. Strictly gated by `q4_tp_use_int8` to prefill rows **`M > 32` only**; decode and speculative verify (`M <= 32`) are hard-forced to exact BF16. Measured on 2× B70 (`XeBit4.9`): **`+9.36%`** P2P 11.1K (`12,021 -> 13,145 tok/s`), **`+6.55%`** P2P 16.7K (`13,045 -> 13,899`), and **`+14.28%`** Host-USM 11.1K (`11,433 -> 13,066`), cross-exact vs BF16.
8. **Fused TP=2 MoE reduce + INT8 RS quant (`qwen4_moe_reduce_add_shared_inv_w_rs_i8_bf16` in `kernels/qwen4_ops.cl`, rollback `XE_NO_TP_RS_FUSE=1`):** inside `Q4PipeOp::Block` (`use_int8`), own rows write BF16 to `d_blk_out_` while peer rows round to BF16 and quantize directly into `rs_send` via coalesced 128-byte `intel_sub_group_block_write_us4`, skipping the dead peer BF16 write and eliminating 80 `k_tp_quant_slice_i8_` launches per 8K chunk (`0 B` SLM, `0 B` spill, `0-ULP` parity via `-cl-fp32-correctly-rounded-divide-sqrt`). Must remain bit-exact in both P2P and `XE_TP_NO_P2P=1` Host-USM modes.
9. **TP=2 `8192` prefill chunk, replayable BCS lists, and host/overlap prerecord:** on `min_vram >= 28 GiB` cards with `max_seq >= 8192` and `> 5 GiB` headroom, auto-upgrading TP=2 `--prefill-chunk` to `8192` + `XE_WY_SUB=1024` (when `Hv <= 16`) halves collective rounds. Pre-recording BCS copy lists (`L0Runtime::begin_record_bcs`, rollback `XE_NO_BCS_REPLAY=1`), overlapping cold PLE+embed gather with parallel 2-rank recording (`XE_NO_TP_GATHER_OVERLAP=1`), and pre-recording the next chunk's overlap graph while both GPUs execute (`XE_NO_TP_PRERECORD=1`, `kOverlapGraphCacheSize = 16`) cut host/copy stalls (`-4.6 ms` cold, `-29.1 ms` prerecord, `-4.7 ms` BCS replay at `32K`). **Two mandatory safety invariants:** (a) compute `!use_full_overlap` `nk.qsa0` from `next_end1` via `q4_qsa_replay_shape(q4_qsa_chunk_shape(...))` rather than calling `step_qsa_shape()` before swapping `active_stage_bank_`; (b) use `std::jthread` (with explicit `.join()` before submit) and mutate `active_stage_bank_`/`tp_overlap_` only inside each rank's worker under an RAII `StateGuard` so a thread-creation exception never calls `std::terminate()` or leaves dirty bank pointers.
10. **`--tp-ratio` heterogeneous planner (`src/qwen4_tp_ratio.hpp`):** parses `auto` or `A:B` (`1..64`) and computes 128-aligned column splits / contiguous row bounds. Only symmetric `1:1` runs in `v0.14.0`; asymmetric ratios and `auto` fail closed before model load (`q4_tp_ratio_check_supported`) until per-rank weight sharding lands.

## Pipeline parallelism and `--pp auto`

`src/qwen4_pp_split.hpp` is pure host logic and CPU-testable.

Explicit `--pp N` uses `pp_balanced_bounds`: a byte-balanced deterministic split over contiguous decoder-layer ranges. `--pp auto` uses `pp_auto_plan`:

1. if the full resident model fits on the largest candidate GPU, choose one stage;
2. otherwise choose the fewest GPUs that hold the model resident, split by usable VRAM;
3. otherwise use every candidate stage with routed experts streamed through the MoE cache unless the user explicitly disabled it;
4. fail closed when even non-expert weights plus minimum slot room do not fit.

`pp_capacity_bounds` minimizes the fullest stage's fill fraction. `front_extra` and `back_extra` represent stage-specific non-layer memory such as final mixer/lm-head ownership. `kPPStageReserveBytes` is 3 GiB per stage; `kPPMinSlotRoomBytes` is 1 GiB. Ties choose the earliest cut, making plans deterministic.

The 4H hyper-connection state is part of the stage handoff. Do not pipeline only the final hidden state and assume the hyper-connection can be reconstructed later. `--pp > 1` is currently Qwen4 MoE-only and incompatible with MTP because the MTP head needs embedding and last hidden state on one GPU; `src/main.cpp` enforces that.

`DeepseekV41Pipeline` (`--pp`) uses device-linked stage hand-off for decode/verify (`S <= kMaxVerify`, `XE_PP_NO_P2P=1` / `XE_DSV41_LINK_SYNC=1` rollbacks) and keeps host hand-off for prefill wavefronts.

## Command-list graph replay

`src/qwen4_step_graph.hpp` defines the pure shape/key logic:

- `Q4StepGraphKey` includes `M`, slot, depth bucket, lm-head/verify flags, QSA shape, `gdn_state_dtype` (`FP32` vs `XE_GDN_SSTATE=bf16` in `src/qwen4_gdn_state.hpp` so BF16 and FP32 state graphs never collide), and staging bank;
- `q4_qsa_chunk_shape` identifies leading dense rows at the sparse boundary and exact score stride;
- `q4_qsa_replay_shape` widens score stride to a power of two for replay without changing computed values;
- `depth_bucket` keys graphs by stable position ranges.
- **Independent drafter graph replay (`v0.14.0`, `src/qwen4_dflash2.cpp`):** `Qwen4DFlash2::use_graph_` is decoupled from target `use_graph_replay_` (honoring `--no-graph` / `XE_NO_GRAPH=1` / `XE_DFLASH_NO_GRAPH=1`). Because the drafter does not read target MoE router outputs, recorded drafter graphs remain active under `--moe-cache-slots`, `--pp`, and `XE_ADAPTIVE_K_U=1`, eliminating `~83` eager launches (`0.3–0.5 ms/propose`).

Graphs are recorded command lists. They embed device pointers and kernel shapes. They may be replayed only while those pointers and shapes are unchanged.

Single-slot Qwen4 paths use specialized arrays for common cases:

- `graph_m1_[slot][bucket][topk]` for `M=1` decode;
- `graph_verify_[slot][M][bucket][topk]` for verify `M` up to `kMaxSingleVerifyM`;
- `graph_commit_[slot][verify_row][n_commit]` for commit;
- MTP-specific graph arrays for MTP decode/verify.

TP uses `graph_step_` keyed by `Q4StepGraphKey` because shapes are more variable. Multi-slot uses `graph_multi_slot_` keyed by `MultiSlotGraphKey`.

## Graph-cache lifetime and invalidation

`CachedGraph` stores the command list plus the submission sequence when it was last replayed. `make_room_for_graph` evicts the oldest entry, waits until that submission is retired, destroys the command list, and erases it. Do not destroy a list merely because host code is done; the GPU may still execute it.

Recording failure paths matter. `prepare_multi_slot_cl` aborts recording, destroys partially created lists, clears transient state, and rethrows. Preserve that exception behavior when refactoring.

Graph replay is disabled or bypassed when invariants do not hold:

- time-stamp profiling (`ts_enabled_`) forces non-replay/diagnostic paths;
- multimodal MRoPE steps are excluded when positions are image-dependent;
- MoE cache routing is host-dependent and cannot be captured as a fixed graph;
- feature-specific scratch/pointers not fixed for the key require a new key or immediate execution;
- `imm_dirty_` synchronizes immediate work before replay so ordering is not mixed incorrectly.

`XE_NO_WARMUP_GRAPHS` disables startup pre-recording. Warmup itself is not correctness evidence; it only removes first-use recording cost.

## Multi-slot batching

`MultiSlotGraphKey` includes:

- batch width `M`;
- compute-topk and verify flags;
- the serving slot id of every row;
- each row's depth bucket.

This is deliberate: graphs embed slot buffers, position-depth kernels, and vision/commit choices. Two batches with the same width but different slots are different graphs. `kMultiSlotGraphCacheSize` bounds memory; eviction follows the same submission-retirement rule.

Multi-slot decode must preserve slot independence. Router state, KV rows, sampler state, MTP state, DFlash state, and structured-output checkpoints are per slot. Never merge rows just because the GPU batch is shared. `src/main.cpp` caps legal row counts and falls back when features such as INT4/ManifoldKV or model-specific kernels do not support a batched path.

**Exact multi-slot XMX attention (`v0.14.0`, `qwen4_ms_attn_gqa_xmx_d256_s1`, `src/qwen4_multislot_dispatch.hpp`):** because `q4_bucket_splits(0) == 4` (`> 1`), single-slot `XE_ATTN_XMX=1` (now default ON) runs `attn_gqa_xmx_d256` on both bucket 0 (`pos < 128`) and bucket 1 (`128 <= pos < 2051`). Multi-slot dispatch (`q4_plan_ms_attn`) therefore routes bucket 0, bucket 1, and mixed bucket `0+1` to the 256-GRF pointer-table XMX kernel `qwen4_ms_attn_gqa_xmx_d256_s1` (`0 B` spill; 128-GRF spilled `7,296 B`), sets `ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE` on all pointer-table kernels, and fails safe to `FallbackPerSpan` if an older kernel pack lacks it. Measured on 1× B70 (`XeBit4.9`, 160 tok/req crossing `pos = 128`): `C=8` `461.01 tok/s` (`8/8` exact), `C=16` `577.38 tok/s` (`16/16` exact), and `C=32` `593.37 tok/s` (`32/32` exact vs `C=1`).

## Host profiling and synchronization

`src/host_profile.hpp` is opt-in through `XE_SERVE_HOST_PROFILE=1`. Phases are exclusive: entering a nested phase stops the outer clock, so gather/record/submit/sync/topk-merge/accept/commit/idle plus `other` account for wall time. Use `HostScope` rather than manual enter/leave pairs.

`src/spin_wait.hpp` implements bounded user-space polling for `XE_L0_SPIN_SYNC=1`: pause-spin for a short interval, yield until a hard limit, then enter the blocking wait. It is a latency tool, not a correctness requirement. Never replace bounded waits with unbounded spins in multi-GPU peer synchronization.

## CPU-first verification

Use these before any multi-GPU run:

- `tests/test_qwen4_tp_ctor.cpp` — TP construction and support validation;
- `tests/test_non_p2p_tp_host.cpp` — host-relay path;
- `tests/test_qwen4_pp_split_cpu.cpp` — balanced and capacity-aware pipeline splits, planner failure modes;
- `tests/test_qwen4_qsa_score_stride_cpu.cpp` — QSA boundary, stride, and bucket behavior used by graph keys;
- `tests/test_qwen4_multi_slot_graph_cache.cpp` — key uniqueness, cache lifetime, invalidation expectations;
- `tests/test_host_pipeline_cpu.cpp` — host-side overlap scheduling;
- `tests/test_qwen4_dflash2_tp_cpu.cpp` when drafter TP is involved.

Then run static and release gates:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir> --tp2
```

## PR evidence checklist

1. State exact topology: GPU count, device order, `--tp`/`--pp`, P2P capability, and whether `XE_TP_NO_P2P=1` was tested.
2. Report both single-slot and multi-slot behavior when graph keys or batching changed.
3. Include first-use and steady-state timing separately; graph recording cost is not steady-state decode cost.
4. Show graph-cache hit/miss/eviction reasoning and prove no fixed device pointer changed under a reused key.
5. Prove dense/sparse boundary behavior around position 2051 for QSA graph changes.
6. Prove exception safety for partial command-list recording and deferred commits.
7. Include host-profile output when claiming lower sync/submit overhead.
8. Never use private device topology, PCI addresses, or hostnames in public evidence.
