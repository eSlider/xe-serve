# Recipe: 262K agent workload on 1× Arc Pro B70 — `--mtp-k 3` + rc.3 + GDN bf16 + dsp4

A recipe for the workload most people actually run: an agent that pastes 30–250K of context,
fires tool-JSON, thinks for a bit, and streams. Not a synthetic single prompt repeated N times.

> Evidence tag: every number here is `[measured, real-traffic replay, 1× B70]` — 978 replay
> requests across 2 reps, weighted by the real context-length/task-class frequency of the host's
> own agent traffic, with a prompt-cache-miss assertion on every request. Where a number is
> contaminated or unreplicated it is labelled as such, including one lever this report *fails*
> to prove.

## Summary

> **Version note.** Measured on **`v0.15.0-rc.3`** (`47007b7`, kernel pack `v0.15.0-rc.3`,
> sha256 `376343817cc6…b8797`, 87 files, static audit all-pass), the engine promoted with this
> recipe. Later builds ship a newer pack; the flags below are unchanged. The base table below was
> measured on rc.2; the same-corpus rc.3 rerun is in the **Update** section, where
> `--decode-steps-per-prefill 4` (dsp4) is added and promoted. Re-measure before copying flags
> onto a different build: the direction of each lever should hold, the magnitudes will shift.

| regime (weighted by real traffic) | v0.14.1, `--mtp-k 1` | v0.15.0-rc.2, `--mtp-k 3`, `XE_GDN_SSTATE=bf16` | Δ |
|---|---|---|---|
| single stream, all contexts | 126.4 tok/s | 151.7 tok/s | **+20.1%** |
| 6 concurrent, 32–200K ctx (per stream) | 33.6 tok/s | 46.7 tok/s | **+39.1%** |
| 6 concurrent, <32K ctx (per stream) | 54.2 tok/s | 72.0 tok/s | **+33.0%** |
| TTFT (weighted) | 10.62 s | 10.16 s | −4.3% |
| 6-way inter-token p99 | 195 ms | 128 ms | −34% |
| single-stream p99 | 13 ms | 16 ms | +3 ms |

The gain is **per stream**. A cold 6-slot batch is prefill-bound, so aggregate batch wall time
improves only +7.0% (long) / +5.5% (short). Do not read the per-stream column as fleet capacity.

**Update (2026-12-14 evening): rc.3 + real dsp4.** The rerun on `v0.15.0-rc.3`, same corpus,
2 reps, cache-asserted, 0 failures:

| cell | rc.2 K3+GDN | rc.3 K3+GDN | rc.3 + dsp4 |
|---|---|---|---|
| single stream, all contexts | 151.7 t/s | 152.4 t/s | **153.8 t/s** (+0.9%) |
| 6 concurrent, 32–200K (per stream) | 46.7 t/s | 46.2 t/s | **81.1 t/s** (+75%) |
| 6 concurrent, <32K (per stream) | 72.0 t/s | 69.9 t/s | **101.4 t/s** (+45%) |
| p99, 6-conc long | 128 ms | 132 ms | **106.8 ms** |
| p99, 6-conc short | 97 ms | 94.9 ms | **67.8 ms** |
| TTFT, 6-conc long | 48.21 s | 47.98 s | 46.97 s |
| watts, 6-conc short | 196 | 196 | 188 |

K3 remains the peak (130.1 / 148.0 / 152.4 for K=1/2/3; **K4 inverts** to 147.2 t/s and p99
19.8 ms). The GDN-bf16 ablation repeats at +1.7% (149.9 → 152.4). **dsp4 is promoted**, but its
C6 gains are **per-stream**: decode is interleaved into prefill, so streams finish sooner
while the cold batch stays prefill-bound. The six long-cell batch walls total 356.8 → 344.6 s
(−3.4%), i.e. aggregate batch throughput ≈+1.9%, not +75%. C1 p99 is unchanged (16.0 vs
16.2 ms). Canaries on the dsp4 candidate: 5/5 at 128K and 5/5 at 248K.

**Why the earlier dsp4 receipt was wrong.** The variant harness (`bench/variant.py`,
`compose()`) only substituted flags already present in `base-args.json`; a `set` key naming a
*new* engine flag was silently dropped. The dsp4 arm therefore ran plain rc.2-K3, and its
−1.7% long / +19.4%/−2.6% short numbers were noise from the baseline. The fixed harness appends
any unknown `--flag`, and the rerun above is the real measurement. Lesson: assert the launched
argv, not the intended variant name.

## Hardware & flags

| | |
|---|---|
| GPU | 1× Intel Arc Pro B70 (`bmg_g31`), 230 W cap, 2800 MHz pinned |
| CPU / RAM | AMD Ryzen 7 1700X, 16 GiB DDR4 |
| Host | NixOS, kernel 6.x, btrfs |
| Model | `SergiioB/Qwen4-35B-A3B-XeBit4.9`, 1,452 tensors, 4.883 bpw, 18.74 GiB weights, PLE table 9.54 GiB on NVMe |
| Kernel pack | `v0.15.0-rc.3` AOT, sha256 `376343817cc6…b8797`, 87 files |
| Engine | `xe-serve` `v0.15.0-rc.3` (`47007b7`), clean build |
| Flags | `--mtp-k 3 --decode-steps-per-prefill 4 --prefill-chunk 4096 --max-seq 262144 --max-concurrent 8 --kv-quant manifold_3b --thinking-token-budget 1024` |
| Env | `XE_GDN_SSTATE=bf16` |
| VRAM | 29.1 GiB allocated, KV pool 8.26 GiB, ~0 free (fully allocated by design) |

## What paid, in order

1. **`--mtp-k 3`** — the single largest lever. On agent traffic (tool JSON, diffs, formatted
   prose) acceptance stays 65–78% at K=3, so three verify rows amortise. K=3 > K=2 > K=1 on rc.2;
   K4 inverts on rc.3, so stop at 3.
2. **`--decode-steps-per-prefill 4` (dsp4)** — architecture-independent rc.3 flag that
   interleaves four decode steps into each prefill chunk. Neutral at C1, **+75% long / +45%
   short per-stream at C6** with lower p99 and watts. Promoted; the first "rejected" receipt was
   a harness no-op, see the Update.
3. **`v0.15.0-rc.3`** — rc.2 added batched drafting at C>1 and faster
   long-context prefill; rc.3 is a wash at C6, +0.5% at C1 over rc.2-K3+GDN (and +3.0%
   versus rc.2-K3 without GDN). Ship with K3.
4. **`XE_GDN_SSTATE=bf16`** — recurrent state in bf16. Consistent in 3/4 cells (+1.7% short C1,
   +2.0% long C6, +4.4% short C6, p99 −10…−16%) and it frees ~0.2 GiB that the KV pool absorbs.
   The single inconsistent cell is short-C6 r1 (−0.8%), inside the rep spread.
5. **`--prefill-chunk 2048 → 4096`** — −4.2…−4.9% cold TTFT (Welch t≈−2.65). Small but real.
6. **Keep `--max-concurrent 8`** — 16 raises aggregate decode 10–13% but costs per-stream
   streaming badly (23.5 vs 35.4 tok/s measured), which is what an interactive agent feels.

## Measurement method (the part that decides whether you learn anything)

The first pass of this work produced three headline numbers that were **wrong**, all from one
cause: repeated request bodies served from the prompt cache.

- Mine the corpus from the agent's own session logs, stratified by context bucket and task class
  (32 cases here).
- Send a **unique body per case per rep**; assert `cached_tokens == 0` before recording.
- **Weight** results by real traffic frequency, never by case count.
- Run **2 reps** and report the rep-paired delta; anything inside the spread is not a win.
- Record cold TTFT per request, not from a warm prefix.

Levers that died under that discipline:

| lever | measured | verdict |
|---|---|---|
| thinking-budget unset | −3.2% | rejected |
| ~~`--decode-steps-per-prefill 4`~~ | **invalid receipt**: the flag never reached the engine (harness bug); real rerun +75% long / +45% short per-stream at C6 | **moved to paid levers, promoted** |
| `--prefill-chunk 8192` | "−10.8% TTFT" collapsed to ~0% once cache contamination was removed | rejected |
| `--max-concurrent 16` | per-stream 23.5 vs 35.4 tok/s | rejected for interactive |
| `--kv-quant manifold_4b` / `5b` | worse | rejected |
| MTP sidecar `1207` | +0.44 GiB does not fit at 0 GiB free without dropping vision or KV | deferred |
| stock power caps 190 W / 150 W | slower | rejected |

## Pitfalls

1. **Prefix caching silently invalidates every A/B.** Assert a miss.
2. **`pkill -f "xe-serve serve"` matches the harness shell** and kills the run. Use
   `ss -ltnp | grep 8090` and kill the exact PID.
3. **`setsid … & echo $!` captures the wrapper, not the engine.** The orphan keeps answering
   `/health` while the unit's engine fails to bind. Recover by listener port, `TERM`, wait for
   `[http] Shutdown complete`, then `systemctl start`.
4. **Kernel pack resolves against `$PWD`**, not the binary path — launch from the worktree root.
5. **sysfs may report `2.5 GT/s x1` behind the card's PCIe bridge on a healthy B70.** Reference
   receipts show the same. Don't chase it when throughput matches the reference numbers.
6. **Long-context decode collapse is not universal.** On this host the old build fell 151 → ~50
   tok/s by 83K context while acceptance *rose*, i.e. 4.3× per-step cost; upstream is flat
   ±2.8% to 256K. Flags fixed most of it here. Measure before blaming the model.
7. **A flag your harness does not know can be a silent no-op.** If the composer only replaces
   flags already in the base argv, a *new* flag is dropped and the "variant" runs the baseline.
   Assert the launched argv (or a `--dry-run`) before trusting an A/B. This is how a real
   +75% lever was first reported as a −1.7% loss.

## Quality gate

Needle-in-haystack 5/5 at 128K and 5/5 at 248K on the promoted candidate before the unit flip.
Any KV-quant or state-precision change must pass this.

## Reproduction

Build rc.3 from `47007b7` with the `v0.15.0-rc.3` pack (sha256 `376343817cc6…b8797`,
87 files), then run the variant matrix with the argv logged. The harness (real-corpus miner,
replay A/B runner, weighted rep-paired table, canaries), the fixed `variant.py` with the
`--canary` hook, and the full write-ups — including the audit that caught the contaminated
numbers — are published separately as `mike1sa/arc-b70-qwen-recipe`. Nothing from a private
session corpus is included — only the miner, so you can build your own.
