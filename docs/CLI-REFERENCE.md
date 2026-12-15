# xe-serve CLI & Environment Reference (`v0.15.0`)

Defaults are compiled into the binary. When a model has a narrower limit than the parser, the narrower limit wins and unsupported combinations fail closed. CLI flags beat environment variables.

## Commands

| Command | Purpose |
|---|---|
| `xe-serve --help` / `--version` / `--list-devices` | Usage, version, visible Level-Zero GPUs |
| `xe-serve quickstart` | Detect GPU + RAM, print exact download and launch commands |
| `xe-serve launcher` / `ui` | Embedded zero-dep Web UI & process manager (`--host 127.0.0.1 --port 8080 --serve-port 8000 --models-dir ~/models --api-key <key> --open`) |
| `xe-serve inspect <dir> [--verify-sha256] [--json]` | Audit a checkpoint (counts EXL3 `.trellis` groups; fails closed on legacy or non-`mul1` files) |
| `xe-serve [serve] --model <dir>` | One generation, or the HTTP server (`serve` = `--serve`) |
| `xe-serve repl --model <dir>` | Interactive terminal chat |
| `xe-serve agent <harness>` / `launch <harness>` | Start or reuse a server and configure a coding harness (`--model --host --port --max-seq --tp --devices --device --max-concurrent --api-key --idle-exit --keep --sync --dry-run --list`, harness args after `--`) |
| `xe-serve env <harness\|openai>` | Print environment variables for a harness or OpenAI client |
| `xe-serve stop [--port 8000] [--all]` | Stop servers started by `xe-serve agent` |
| `xe-serve addon list\|path\|install\|remove <loop\|dflash>` | Optional add-ons (`--model <dir>`; loop takes `--depth 2\|3`) |

`--config <file.json>` loads one JSON object before the command line. Keys map to long option names (`snake_case` becomes kebab-case); unknown keys, wrong types and duplicates fail closed; explicit flags win. Typed options live in `src/cli_config.hpp`.

## Model, devices, topology

| Option | Default | Notes |
|---|---|---|
| `--model <dir>` | required | Architecture detected fail-closed |
| `--kernels <dir>` | auto | Override kernel-pack directory |
| `--device <id>` / `--devices <csv\|all>` | `0` | `all` alone means `--pp auto` |
| `--tp <N>` | `1` | Tensor parallel: Qwen4 MoE (incl. EXL3), Qwen3.5/3.8 hybrid (exactly `2`) |
| `--tp-collective-dtype <bf16\|int8>` | `bf16` | `--tp 2` INT8 prefill collectives (`M > 32`; decode stays exact). Env `XE_TP_PREFILL_INT8=1` |
| `--tp-ratio <A:B\|auto>` | `1:1` | Qwen4 `--tp 2` split planner (128-aligned) |
| `--pp <N\|auto>`, `--pp-split <a,b,..>` | `1` | Pipeline parallel `1..8`; excludes `--tp > 1`, `--loop`, `--dflash`, `--mtp-k > 0` |
| `--max-seq <N>` | `32768` | Up to `1,048,576` on Qwen4 when memory fits |
| `--prefill-chunk <N>` | `0` auto | `0..8192` (DeepSeek-V4.1: `0..32768`; auto runs prompts up to 32K in one call); `> 128` only on Qwen4 MoE and Qwen3.5/3.8 hybrid; dense EXL3 caps at `2048` |
| `--exl3-prefill-dtype <auto\|fp16\|int8>` | `auto` | EXL3 (`mul1`) prefill (`M > 16`) precision. Env `XE_EXL3_PREFILL_DTYPE`. Qwen3.8 / Llama: `auto` = INT8 L2-Strip (`<= 5 bpw`). Gemma-4: `auto` = exact FP16, `int8` opt-in. Qwen4: `auto` = INT8 experts at `<= 5 bpw` |
| `--vision [path]` / `--no-vision` | auto | Bare `--vision` finds a sidecar or embedded weights. EXL3 Qwen4 with embedded non-BF16 vision auto-disables with a notice; explicit `--vision` / `--image` still fails closed |
| `--vision-residency <vram\|ram>` | `vram` | `ram` keeps the `851.8 MiB` ViT in host RAM (`XE_VISION_RESIDENCY`) |
| `--image <path>` | repeatable | Image for CLI `--chat` |
| `--lora <dir>`, `--lora-scale <f>` | off, `1.0` | Qwen4 MoE FP32 PEFT LoRA, single GPU |
| `--loop [dir]`, `--loop-depth <1\|2\|3>` | off | Experimental Looped-Qwen4 add-on |
| `--force-spirv` | off | Portable SPIR-V JIT instead of AOT pack |

## Memory and cache

| Option | Default | Notes |
|---|---|---|
| `--max-concurrent <1..32>` | `1` | `> 1` is Qwen4 MoE only; `> 8` cannot combine with expert caching |
| `--kv-unified` / `--no-kv-unified`, `--kv-pool-mb <N>` | auto, `0` | Qwen4 hardware-MMU paged KV pool and its cap |
| `--kv-dtype <bf16\|bf16-shared\|int8-shared>` | `bf16` | Gemma-4 KV layout only |
| `--kv-quant <v>` | `bf16` | Qwen4: `bf16`, `int8`, `int4`, `manifold_2b..5b`, `k8v4` (alias `asym`; `--tp 1 --pp 1 --max-concurrent 1 --no-vision`). Hybrid and dense: `bf16`, `int8` |
| `--moe-cache-slots <N\|auto\|off>` | `off` | Routed-expert cache: Qwen4 `5..512` (per-layer `64..512`), Gemma-4 `16..128`; excludes `--tp > 1` |
| `--moe-cache-policy <global\|per-layer\|rrip>` | `global` | Qwen4 only |
| `--moe-host-gb <GiB\|auto\|off>` | `auto` | Pinned host expert tier (`off` disables persistent host tier on DeepSeek-V4.1-Flash). EXL3 `4.17` Qwen4 needs `16` for a full mirror |
| `--moe-hot-profile <file>` | auto-created | Persists your hottest experts across runs |
| `--expert-vram-slots <N>`, `--engram-dir <dir>`, `--engram-format <auto\|fp8\|lm4>`, `--moe-cache-bias <0..1>` | auto, none, `auto`, `0.0` | DeepSeek-V4.1-Flash only: per-stage routed-expert VRAM slots, extra Engram directories (`ngram_embedding.safetensors` auto-discovered), Engram table format, and opt-in near-tie cache-conditional routing (`0.0` = off / exact `ndiff = 0`) |
| `--ngram-table <file>` | in `--model` | Qwen4 PLE table (`LM4` `9.54 GiB`, `INT8` `19.37 GiB`, `BF16` `38.15 GiB`) |
| `--ngram-residency <auto\|ram\|nvme\|mmap>`, `--ngram-cache-mb <N>` | `auto`, `256` | `auto` = RAM if table + `4 GiB` margin fits `MemAvailable`, else NVMe (`O_DIRECT`); row cache applies `16..16384` only |
| `--prefix-cache` / `--no-prefix-cache` | on | Tier-2 RAM prefix cache (Gemma-4 COW cache on when no drafter) |
| `--prefix-cache-mb <0..262144>` | auto | Auto = up to `4096 MiB`, `<= 25%` of `MemAvailable`; `0` below `8 GiB` free |
| `--prefix-cache-nvme-dir <dir>`, `--prefix-cache-nvme-gb <1..4096>` | off, `32` | Qwen4 Tier-3 NVMe `XEP3 v1` spill. Env `XE_PREFIX_CACHE_NVME_DIR` / `_GB` |
| `--vram-cap <GiB>`, `--vram-reserve-mb <128..16384>` | off, `1024` | Simulate a smaller card (label results `VRAM-cap sim on B70`); driver headroom for sizing |

## Speculative decoding

| Option | Default | Notes |
|---|---|---|
| `--dflash [dir]`, `--dflash-k <1..15>` | off, `7` | Block drafting; Gemma-4 dense `1..7`, needs the drafter dir. Excludes `--mtp-k > 0` |
| `--dflash-vocab-map <ids.i32\|auto>` | auto | Compact draft vocabulary |
| `--dflash2 <dir>`, `--dflash2-lmhead <file>`, `--draft-k <1..15>` | off, `7` | Qwen3.5/3.8 hybrid DFlash-2 |
| `--suffix-draft <N>` | `0` | Exact n-gram suffix drafting (Inkling `<= 13`, Qwen `<= 15`, others `<= 7`) |
| `--dspark <0..7>` | auto (`5` on DeepSeek-V4.1, `0` else) | Built-in DSpark speculative drafter: DeepSeek-V4.1-Flash (`0..5`, `mtp.0..2` + Markov/Confidence head, lossless `ndiff = 0`) and Inkling-2-Mini (`1..7`) |
| `--mtp-k <0..7>` | `0` | Native MTP depth. Excludes DFlash and `--pp > 1` |
| `--mtp-weights <file\|dir>`, `--mtp-model <dir>`, `--no-mtp` | checkpoint, off | Sidecar MTP (Qwen4, Qwen3.5/3.8); Gemma-4 E4B assistant; `--no-mtp` drops MTP and saves its memory. Sidecars cannot combine with `--no-mtp` or `--dflash` |

## Prompt and sampling

| Option | Default | Notes |
|---|---|---|
| `--chat [text]`, `--system <t>`, `--prompt <t>`, `--prompt-ids <csv>`, `--prompt-file <p>` | none | CLI inputs |
| `--max-tokens <N>` | `128` | CLI cap |
| `--think` / `--no-think`, `--reasoning-effort <tier>` | on, `high` | Tiers `off`, `low`, `high`, `xhigh` (aliases accepted) |
| `--thinking-token-budget <N>` | `-1` | Force end of thinking after `N` tokens; `0` disables |
| `--greedy`, `--temp <T>` | model default | Use `--greedy` only for `ndiff = 0` parity, never for a published speed |
| `--top-p <P>`, `--top-k <K>`, `--min-p <P>`, `--seed <S>` | model, `42` | Sampled Qwen4 DFlash needs `--top-k 1..64` without penalties |
| `--presence-penalty`, `--frequency-penalty`, `--repetition-penalty` | `0`, `0`, `1` | `[-2,2]`, `[-2,2]`, `(0,10]` |
| `--penalty-last-n <N>` | `64` | Use the last `N` generated tokens for presence and frequency penalties (default `64`, matching `llama.cpp`, preventing long-output penalty drift `#115`). `0` uses the full generated response. |
| `--print-tokens`, `--stop-on-eos` | off | Raw IDs; EOS stop (on in chat) |

OpenAI-compatible Chat Completions, Completions, and Responses accept
`"penalty_last_n": 64` as a request override. Omit it or use `null` to
inherit the server setting. An explicit `0` selects the full response.
The window starts with the current generation and applies to presence
and frequency. Repetition uses the prompt and generated history.
The Messages API uses the server setting and returns HTTP 400 for a
non-null request override.

## Serving

| Option | Default | Notes |
|---|---|---|
| `--host <addr>`, `--port <N>` | `127.0.0.1`, `8000` | HTTP bind |
| `--served-model-name <id>` | dir name | Model ID in APIs |
| `--api-key <key>` | unset | Bearer or `x-api-key` auth |
| `--default-max-tokens <N>` | unset | Output cap when a request omits one |
| `--compact-threshold <0..1>` | `0.85` | Fraction of effective context (`min(max_seq, kv_pool_capacity)`) at which `X-Xe-Compact-Recommended: true` and preflight `compact_recommended` fire (`0` disables; env `XE_COMPACT_THRESHOLD`) |
| `--idle-exit <dur>` | `0` | `900`, `30s`, `15m`, `1h30m`; `0`/`off`/`never` disable |
| `--cors-origin <origin>` | unset | CORS only for this origin |
| `--decode-steps-per-prefill <1..64>` | `1` | Needs `--max-concurrent >= 2` when `> 1` |
| `--log-requests` | default off | Print one `[req]` line on stderr for every request that leaves the batch scheduler (see [Queue and request observability](#queue-and-request-observability)). Requires serve mode with `--max-concurrent >= 2`; otherwise startup fails instead of ignoring it. |
| `--prefill-layer-slice <0..40>` | `0` | Single-GPU Qwen4: yield every `N` layers; excludes `--tp > 1`, `--pp > 1`, `--loop`. Env `XE_PREFILL_LAYER_SLICE` |
| `--max-body-mb <N>`, `--sse-keep-alive-interval <s>` | `64`, `30` | HTTP body cap; SSE heartbeat (`0` off) |
| `--update-check` / `--no-update-check` | on | Cached release notice |

### Queue and request observability

With `--max-concurrent >= 2`, `/metrics` also exports these series (observation only; admission never reads them). `xe_serve_num_requests_waiting` counts a request from the moment the HTTP handler has parsed and validated it until the scheduler has given it a slot **and** finished its setup (among other work: draining deferred work, restoring a prefix snapshot into the slot, cache-miss diagnosis, drafter and vision preparation); `xe_serve_num_requests_running` starts there. The series below split that span.

| Series | Type | Meaning |
|---|---|---|
| `xe_serve_scheduler_pending` | gauge | Requests in the scheduler queue, not yet given a slot. |
| `xe_serve_scheduler_starting` | gauge | Requests that have a slot but whose setup is not finished; `waiting` still counts them and `running` does not yet. Work done after a request has left `pending` but before the slot is given (among other things the image probe, live-slot matching and its KV re-check, and the prefix-cache lookup, including a Tier-3 disk read) is in neither gauge: only `waiting` counts the request during that time. |
| `xe_serve_scheduler_start_seconds_total` | counter | Time between being given a slot and the end of setup (among other work: draining deferred work, restoring a snapshot into the slot, cache-miss diagnosis, drafter and vision preparation), summed over requests. Work done before the slot is given, such as the prefix-cache lookup including a Tier-3 disk read, is not in this counter; it is part of `xe_serve_scheduler_queue_seconds`. |
| `xe_serve_scheduler_free_slots` | gauge | Serving slots not occupied by a request. |
| `xe_serve_scheduler_admission_blocked_iterations_total{reason}` | counter | Scheduler loop iterations that ended admission with requests still queued: `no_slot` (every slot busy) or `kv_pool_admit` (a slot was free but the unified KV pool could not yet promise the request's prompt + `max_tokens`). It counts loop iterations, so its rate depends on how long each iteration takes; it is not a count of requests or of seconds. |
| `xe_serve_scheduler_queue_seconds{reason}` | histogram | Time from entering the scheduler queue to being given a slot (it includes, among other work done before the slot is given, the image probe, live-slot matching, the KV admission check and the prefix-cache lookup such as a Tier-3 disk read, and it ends before the setup counted by `start_seconds_total`; a non-finite duration is recorded as 0), by the last reason the request was held back. `not_blocked` means no admission stop happened while it was queued: the wait is scheduler-loop latency plus that pre-slot work. |

`pending` is refreshed when a request is queued, each time a request leaves the queue (to take a slot, or because the scheduler refuses it) during an admission pass, and at the end of every pass; a request cancelled while queued is only removed from `pending` at the end of the pass. `free_slots` is refreshed at the start of every scheduler loop iteration, when a request takes a slot, and at the end of every pass. Both are stored values, not recomputed at scrape time. `starting` is an exact counter.

`--log-requests` (needs serve mode with `--max-concurrent >= 2`; also accepted as `log_requests` in a `--config` file) prints one space-separated `key=value` line for every request that leaves the batch scheduler, including requests cancelled while queued, for example `[req] id=j12 prompt_tokens=900 cached_tokens=512 recomputed_tokens=388 tier=snapshot miss_reason=- max_tokens=262000 max_tokens_default=1 queue_ms=1234.6 wait_reason=kv_pool_admit outcome=ok finish=stop`. `tier` is `live`, `snapshot` or `miss` from the prefix-cache lookup, `off` when the prefix cache is disabled, or `none` when no lookup result was applied to a slot (the request was cancelled or refused while queued, the vision probe failed before a slot was given, or its setup failed before or while the result was applied; the lookup itself may have run); `max_tokens_default=1` means the client sent no cap and the server default applied; `wait_reason` is the last reason the request was held back; `outcome` is `ok`, `cancelled`, `error` or `rejected` (refused by the scheduler's KV admission; a prompt that can never fit the pool is refused before it is queued and logs no line); `finish` is `stop`, `length` or `none`. `id` is a scheduler sequence number, and the line carries no prompt text.

**Stateful Responses.** `POST /v1/responses` with `"store": true` keeps history in memory; send the last ID as `previous_response_id`. Defaults are `store: false`. Errors: `404 previous_response_not_found`, `413 request_too_large`, `503 response_history_busy`.

Limits (flag / env `XE_SERVE_RESPONSE_HISTORY_*`, range, default): `--response-history-mb` `0..1048576`, `512`; `--response-history-max-responses` `0..16384`, `128`; `--response-history-max-expanded-mb` `0..1048576`, `128`; `--response-history-in-flight-mb` `0..1048576`, `1024`; `--response-history-ttl` `0..31536000` s, `3600`; `--vision-image-cache-mb` (env `XE_SERVE_VISION_IMAGE_CACHE_MB`) `0..1048576`, `512`.

## Precision and validation

| Option | Notes |
|---|---|
| `--int8-lm-head` / `--bf16-lmh` / `--bf16-hc` / `--bf16-head` | INT8 or exact BF16 `lm_head` and Hyper-Connections (`--bf16-head` = both) |
| `--eval-seq-logits <in.bin> <out.bin>`, `--eval-prefill-logits <in> <out>`, `--dump-logits <file>`, `--verify-vision <png> <ref>` | FP16 row-logits evaluators for KL against a reference; debug comparison |

## Environment variables

| Variable | Meaning |
|---|---|
| `XE_EXL3_PREFILL_DTYPE` | Same as `--exl3-prefill-dtype` |
| `XE_EXL3_DENSE_I8` | `1` (default): unpack `>= 6 bpw` EXL3 spine to INT8 at load. `0`: keep native (makes `--tp 2` match 1 GPU token for token) |
| `XE_EXL3_DENSE_STRIP` | `0` restores per-tile dense EXL3 prefill kernels (same-binary A/B) |
| `XE_EXL3_NO_SK` | `1` (exact string): every engine runs EXL3 dense decode (`M <= 16`) with the single-pass kernel. Default: narrow projections split their K blocks over up to 8 work-groups (Split-K), chosen from the shape and the Xe core count only, never from `M`. Serial and speculative decoding stay token-identical either way; the two modes differ in FP32 summation order |
| `XE_EXL3_MOE_PRE_TILE` | Qwen4 EXL3 MoE prefill tile: `auto`, `32`, `128` |
| `XE_DSV41_GROUPED_MOE` | DeepSeek-V4.1 EXL3 routed experts at `<= 16` rows (decode, DSpark verify and drafter): `1` (default) runs all experts of a layer in 5 launches, `0` restores the per-expert path (same output bit for bit) |
| `XE_DSV41_NO_PREP_REUSE` | `1` (exact string): DeepSeek-V4.1 rotates the EXL3 input again for every projection. Default: a projection that reads the same input as the previous one, with byte-identical `suh` signs (compressor `wkv`/`wgate`, attention/indexer `wq_b`, shared-expert `w1`/`w3`), reuses the rotated input. Same output bit for bit |
| `XE_DSV41_GROUPED_PREFILL` | DeepSeek-V4.1 EXL3 routed experts at `> 16` rows (prefill chunks): `1` (default) runs blocks of up to 4096 (token, expert) pairs with a few launches per kernel family instead of about 9 launches per expert and row tile; `0` restores the per-expert path (same output bit for bit). Needs `XE_DSV41_GROUPED_MOE=1` and INT8 prefill (`XE_EXL3_PREFILL_DTYPE=fp16` keeps the per-expert path) |
| `XE_EXL3_MTP_COLS` | Qwen4 single-GPU EXL3 MTP opt-in draft vocabulary prefix (`0` off, or multiple of `128` up to `vocab/2`, e.g. `65536`; target verification keeps full vocabulary; fails closed with shadow head, LM-head LoRA, TP, or PP) |
| `XE_MTP_BATCH_K` | Opt-in cap (`1..7`) on per-request MTP draft depth during multi-slot Qwen4 HTTP verification (`slots > 1`; never exceeds `--mtp-k`, leaves single-request depth unchanged) |
| `XE_NO_TP_RS_FUSE`, `XE_TP_NO_P2P`, `XE_PP_NO_P2P` | Turn off fused INT8 reduce-scatter; force host-memory TP / PP traffic |
| `XE_DSV41_LINK_SYNC` | DeepSeek-V4.1 `--pp`: `1` makes each stage wait on the host for its peer-to-peer hand-off copies instead of letting the next GPU wait for them on the device (same output bit for bit) |
| `XE_DSV41_TS_CALL` | DeepSeek-V4.1 profiling: `1` with `XE_SERVE_TS_PROFILE=1` prints GPU busy time, idle gaps and host prologue for each stage call |
| `XE_GDN_SSTATE` | `fp32` (default) or `bf16`: Qwen4 recurrent state `60 → 30 MiB/slot` |
| `XE_API_KEY`, `XE_SERVE_API_KEY`; `XE_NO_UPDATE_CHECK`, `XE_SERVE_NO_UPDATE_CHECK`; `XE_COMPACT_THRESHOLD` | Auth key when `--api-key` is absent (`XE_API_KEY` wins); opt out of update checks (`DO_NOT_TRACK`, `CI` too); soft compaction threshold (`--compact-threshold`) |
| `XE_VRAM_RESERVE_MB`, `XE_VRAM_CAP_GIB`, `XE_MOE_CACHE_SLOTS`, `XE_MOE_CACHE_POLICY`, `XE_MOE_HOST_GB`, `XE_NGRAM_RESIDENCY`, `XE_NGRAM_CACHE_MB` | Alternatives to the matching flags (prefer the flags) |
| `XE_MOE_CPU_COLD` | `0` off, `1` safe, `fast`: hybrid CPU+GPU cold experts (outside `ndiff = 0`) |
| `XE_DFLASH_BATCH_PROPOSE`, `XE_MTP_BATCH_DRAFT` | Batched multi-slot drafting (default on) |
| `XE_PERF_MTP_CACHE_ONLY` | Qwen4, `0` (default) or `1`. For large text prompt chunks with resident experts on one GPU, populate MTP KV and index state and skip unused attention and expert outputs. Drafting still runs the full layer. |
| `XE_PERF_PLE_HINT` | Qwen4, `0` (default) or `1`. On one GPU, let the multi-slot scheduler overlap next-chunk n-gram reads with unsliced prefill for a sole active text request with resident experts. Reuse requires matching token IDs and up to two preceding tokens. Can be used with or without MTP. |
| `XE_MTP_ADAPTIVE_K` | Targets tail latency between streamed chunks on single-GPU Qwen4 serving with `--mtp-k 3` and multiple slots. Set `1` to cap K at 2 only when exactly two decoding requests both draft and both original verification spans stay within dense attention. If either reaches the model's first sparse position, the usual limits apply to both. Throughput depends on the workload. Defaults to off. Accepts `0/1`, `true/false`, `yes/no` or `on/off`. |
| `XE_ADAPTIVE_K_U`, `XE_DF_KV_INT8`, `XE_DFLASH_DEFER_CTX`, `XE_STRUCTURED_SPEC`, `XE_NO_STRUCTURED_SPEC` | Opt-in Adaptive-K; INT8 drafter KV ring; deferred-context drafting; exact jump-forward over grammar-forced runs |
| `XE_GEMMA4_PREFIX_CACHE`, `XE_G4DF_BATCH_VERIFY` | Gemma-4 Tier-2 cache; batched verify (`1` only; outside `ndiff = 0`) |
| `XE_SERVE_MODEL`, `XE_SERVE_ADDONS`, `XE_VISION_MAX_PIXELS` | Agent fallback model; add-on root; vision pixel cap (`65536..16777216`) |

Other `XE_*` variables are A/B, rollback or diagnostics controls and can change with kernel work; use them only when a bug report asks.
