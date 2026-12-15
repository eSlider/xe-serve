---
name: xe-serve-serving-and-protocols
description: Deep contributor guide to xe-serve HTTP serving and protocol behavior: OpenAI chat/completions, Anthropic Messages, Responses API, SSE streaming, reasoning splitters, tool calls, structured outputs, thinking budgets, cache telemetry, auth, metrics, and protocol tests. Use for PRs touching endpoints, request validation, streaming events, tool formatting, observability, or API compatibility.
---

# xe-serve serving and protocols

All protocols converge into one validated OpenAI-shaped generation pipeline. `src/http_server.cpp` is explicit: protocols differ only in how they encode events. Preserve that architecture. Do not fork tokenization, sampling, reasoning, structured-output, tool parsing, or cache logic per endpoint.

## Endpoint and file map

| Surface | Main files | Notes |
|---|---|---|
| HTTP server / OpenAI endpoints | `src/http_server.cpp`, `src/http_server.hpp` | `/v1/chat/completions`, `/v1/completions`, `/tokenize`, `/detokenize`, `/v1/models`, `/v1/capabilities` (schema `v1`), reserved `501` `POST /v1/sessions/{id}/branches`, `/health`, `/metrics` |
| Anthropic Messages | `src/anthropic_api.hpp` | `/v1/messages`, `/v1/messages/count_tokens`; adapted into the OpenAI-shaped request |
| Responses API | `src/responses_api.hpp`, `src/response_history.hpp` | socket-free adapter and in-memory response history for `/v1/responses` |
| Tool schema / streaming parser | `src/proto_common.hpp`, `src/gemma_tool_format.hpp`, model-family logic in `src/tokenizer.cpp` | server-side validation and incremental tool-call parsing |
| Reasoning split | `src/tokenizer.hpp`, `src/tokenizer.cpp` | `Tokenizer::ReasoningSplitter`, family-specific structural tags |
| Thinking budget | `src/thinking_budget.hpp` | `--thinking-token-budget` and request aliases |
| Structured output & Agentic Turbo | `src/structured_output.hpp`, `src/structured_speculative.hpp`, `tools/g1_grammar_census` | grammar masks, checkpoints, completion detection, opt-in `XE_STRUCTURED_SPEC=1` exact forced-run jump-forward |
| Layer-sliced prefill | `src/qwen4_layer_slice.hpp`, `src/qwen4_interleave_policy.hpp` | `--prefill-layer-slice N` (`1..40`), yields single-GPU Qwen4 prefill between layers to cut decode `p99 TBT` `9.0x–9.25x` |
| Metrics / observability / bench | `src/http_metrics.hpp`, `src/http_observability.hpp`, `tools/xe_release_bench.py` | Prometheus text, cache-miss inspector, exactness headers, cross-release real-sampling benchmark |

`src/http_server.cpp` advertises the endpoint list in both startup output and `/v1/capabilities` (schema `v1` in `v0.14.0`, carrying additive `schema_version`, `api_version`, `responses_stability`, `exact`, `sessions`, `kernel_pack`, and `build` fields, aligned with extended `--version` output). Keep startup output and `/v1/capabilities` in sync when adding a route, and keep `POST /v1/sessions/{id}/branches` returning `501` until session branching ships.

## Shared request pipeline

`prepare_openai_request` in `src/http_server.cpp` is the central validator/renderer. It handles:

- chat versus completion prompts;
- streaming flags and `stream_options.include_usage`;
- thinking options and `parse_thinking_token_budget`;
- legacy `functions` / `function_call` rejection with a clear migration error;
- tool schema and `tool_choice` parsing;
- stop strings, sampling limits, max-token/context validation;
- system-prefix cache breakpoint calculation;
- optional structured `response_format` construction.

All validation failures intended for clients are HTTP 400. `temperature` is 0..2 and `top_p` 0..1 (0..1 temperature on `/v1/messages`); values outside are refused, not clamped. Do not turn malformed client input into a 500, and do not accept unsupported knobs silently. A knob of the wrong JSON type is a 400, never a default (`null` means unset); `n`/`best_of` other than 1, `echo`, `suffix` and a `stop` list over 16 strings or 1,024 bytes are 400 too. Every route parses the whole body with `JsonParser::parse_document`; `JsonParser::parse` ignores trailing data and is for trusted files only. With `--api-key`, `read_http_request` answers 401 from the headers before it buffers a body.

Legacy OpenAI `functions` support is deliberately absent. The correct error is the existing migration message telling callers to use `tools` / `tool_choice`.

`logit_bias` is currently unsupported except for an absent/null/empty object. If implementing it, update `tests/test_logit_bias_cpu.cpp`, sampler plumbing, API validation, and changelog in the same PR.

## Streaming contract

`run_generation` in `src/http_server.cpp` feeds tokens through:

1. UTF-8 stream decoding;
2. `Tokenizer::ReasoningSplitter`;
3. visible-text stop-string filtering;
4. tool-call stream parsing;
5. protocol-specific SSE encoding.

SSE headers go out before the engine runs (they must, so keep-alives cover the queue wait). So every check that can fail from the request alone has to be in `prepare_openai_request`, where a failure is a real `400`: types and ranges, grammar compile, tool schemas, `max_tokens`, prompt length against `max_seq` **and against the KV pool** (`HttpServerConfig::kv_pool_capacity_tokens`, set from `main.cpp`). A new engine-side rejection of client input needs a matching pre-check there, not a `throw` in the backend. `max_tokens` above the room left (context or pool) is clamped and ends with `finish_reason:"length"`; it is not an error, because coding agents send large defaults. What is left after the headers is a failure only the engine can report: it is one `data: {"error":{"message","type":"server_error"}}` event (the shape the OpenAI SDKs raise as an API error; Messages sends `event: error`, Responses `response.failed`). `note_failure` in `handle_request` logs it and counts `xe_serve_requests_failed_total` for all four protocols; the OpenAI stream ends after that chunk with no `[DONE]` (the success terminator).

Read budgets (`HttpServerConfig`, flags `--header-timeout`, `--keep-alive-timeout`, `--request-timeout`; defaults 15 s, 15 s, 300 s) are finite on purpose: there are only `max(8, 4 x --max-concurrent)` HTTP workers, and an idle socket holds one until its budget ends. A stream is never bound by them. The CORS preflight echoes the requested headers only when each is `x-stainless-*` or on the fixed SDK list (`cors_header_allowed`); the allowed origin is always the `--cors-origin` value.

Do not reorder these stages. A partial UTF-8 sequence or partial control tag must never leak to a client. `partial_tag_suffix` in `src/tokenizer.cpp` exists to hold split tags across token pieces.

Logprob reports are buffered until the corresponding text/tool delta can be emitted. `HttpLogprobReports` buffers reports and `format_logprobs` tracks character offsets for multi-byte UTF-8. Never emit a standalone logprob object with no matching delta, and never treat byte offsets as character offsets.

## Reasoning splitter semantics

Family tags are structural, not interchangeable:

- Gemma-4: `<|channel>thought\n` opens and `<channel|>` closes. Repeated nonempty thought blocks are new reasoning blocks even after one closed. Empty repetitions and orphaned close markers are structural noise and must not reach content.
- Inkling: `<|content_thinking|>` opens and `<|content_text|>` closes.
- Qwen/DeepSeek-style: `<think>` / `</think>`; once a block closes, repeated open markers are literal content, not a new reasoning block.

`PromptReasoning::Open` means generation starts inside a reasoning block; `Closed` means the prompt already closed it, so later emitted block text is held and treated according to the family-specific contract. `ReasoningSplitter::finish` deliberately turns unclosed held text into content when reasoning was off; do not “fix” that without reading `tests/test_reasoning_splitter_cpu.cpp`.

`PromptReasoning` is read once per request from the final prompt token ids (`Tokenizer::prompt_reasoning`, stored in `PreparedChat::prompt_reasoning`), never guessed from request flags or the family: the last open tag after the last close tag is `Open` (Gemma-4: only with the whole `thought\n` header after `<|channel>`), a last block holding only whitespace (Gemma-4: after the header) and followed by nothing but whitespace and the request's own tool-choice prefill (`chat_tool_choice_prefill`) is `Closed` (any other text after it means an earlier turn's block, so `None`), a prompt that stops inside the Gemma-4 open tag is `Unknown`, and anything else is `None`. Chat, completions, Messages, Responses, tool continuations, the REPL and CLI prompts all go through it. Each state must reach every consumer of the token stream, not only the grammar: `None` (no block in the prompt, the model may open one), `Open` (thinking on, generation starts as reasoning), `Closed` (thinking off, the prompt already holds an empty closed block) and `Unknown` (every explicit budget is refused, `0` included, because a close cannot be placed exactly there and `0` would not turn thinking off; the splitter treats it as `None`). In v0.12.0 `prepare_openai_request` turned `Open` into `starts_in_thinking` for `StructuredOutput` (grammar) and nothing told the sampler about `Closed`, so the close control token stayed sampleable after a pre-closed prompt and only incidental grammar rejection kept it out. The v0.13 fix carries `Closed` into `SamplingParams::suppressed_token_id` (a server-internal veto, `-inf` in `Sampler::adjusted`). The veto is exact only on the full-vocabulary CPU selection path that structured requests use; other selection paths, such as GPU top-k, are outside that veto. Test with `tests/test_thinking_close_mask_cpu.cpp`, and cover all three states for any new constrained-decoding or speculative path.

A tool call can end a reasoning block when it starts inside the block (`#48`). `thinking_tool_call_id` is passed into the splitter and the tool token itself remains content for the downstream parser.

`--thinking-token-budget` uses `src/thinking_budget.hpp`. Accepted request aliases include direct names and reasoning/chat-template-kwargs variants; parse integers strictly. Budget zero disables thinking. The scheduler uses forced-close injection after the budget and must maintain exact speculative parity.

A budget is applied or refused, never ignored. `prepare_openai_request`, the REPL and the CLI build the budget with `request_thinking_budget` (family block tokens from `Tokenizer::reasoning_block`, start state from `prompt_reasoning`), which refuses an `Unknown` prompt and calls `xe2::thinking_budget_supported`. A positive budget is a 400 unless the serve path set `HttpServerConfig::thinking_budget_enforced` and the vocabulary has a single-token close tag. `make_server_io` copies the budget into `SessionIO`; serial steps go through `ThinkingBudget::step` (`budgeted_token` in `src/main.cpp`), except the decode step of `run_llama_session` (Llama, Qwen3 dense, NemotronH), which inlines the same `must_force_close` / `apply_step` / `on_token` sequence until the sampler change on `v014/samp-d` lands. A new engine or session sets the flag only once every route it can take applies the budget: either verify it with `apply_verify`, or route budgeted requests to the serial session (`require_no_thinking_budget` guards the speculative sessions that do not). Gemma-4 thought blocks can reopen (`ReasoningBlock::reopens`), and the `thought\n` header after `<|channel>` is never cut (`open_tail`). Test with `tests/test_thinking_budget_families_cpu.cpp`.

**Multi-effort reasoning & `deepseek_v41` numeric efforts:** `build_capabilities_json` advertises `["off","low","high","xhigh"]` for multi-effort families (`qwen4*`, `deepseek_v41*`, `inkling2*`). On `deepseek_v41`, `Tokenizer::render_chat_spans` maps `low`/`minimal` → `50`, `high`/`medium`/default → `75`, `xhigh`/`max`/`ultra` → `100`, and `off` → chat mode (`</think>`), and `parse_thinking_options` also accepts exact integer `reasoning_effort` in `[1, 100]` (JSON number or digit string; `0` = off; non-integers or out-of-range values fail closed with HTTP 400; `thinking_token_budget == 0` clears `effort_numeric`). Verify template parity against the checkpoint's `chat_template.jinja` with `tests/test_dsv41_tokenizer.py` and `tests/test_inspect_and_templates.cpp`.

## Tool calling

`parse_tools_and_choice` validates schemas before prompt rendering. Family capability is delegated to the tokenizer (`Tokenizer::supports_tool_calling`); do not accept a tool schema and then discover midstream that the family cannot represent it.

Important behavior:

- Gemma tool declarations come from `src/gemma_tool_format.hpp`; rendering validates bare tool names and uppercases schema `type` strings without rewriting `enum`, `default`, or `const` values.
- Qwen-style tool text is parsed incrementally in `ToolCallStreamParser`; partial JSON cannot be emitted as a final call.
- Tool-choice prefill from `Tokenizer::chat_tool_choice_prefill` is pushed into the parser before generated tokens.
- **Every family whose official `chat_template.jinja` defines a native tool-calling format ships both halves before it ships at all:** the prompt render (tools block, assistant calls, tool results, tool-choice prefill) and the streaming + non-streaming parse of the model's calls, on all three HTTP APIs, with `supports_tool_calling() == true`. Prove the render token-for-token against the real template (`tests/test_dsv41_tokenizer.py` is the model) and the parse plus the Chat / Messages / Responses round trips on CPU (`tests/test_dsv41_tools_cpu.cpp`).
- `ToolCallStreamParser` takes a `ToolFormat` (`tool_format_for(family, tok)`): `Qwen` (`<tool_call>`), `Gemma` / `GemmaLegacy`, `DeepSeekDsml`. The DSML parser returns each `<｜DSML｜ invoke>` as a call when its closing tag arrives, keeps `string="true"` values as strings (`"42"` stays `"42"`), parses `string="false"` as JSON, and strips the whitespace the template writes before `<｜DSML｜ calls>` from the content, so a client that sends the reply back re-renders the generated text.
- DeepSeek-V4.1 prompts are encoded as one joined string (`Tokenizer::encode_spans_joined`), as Hugging Face tokenizes the rendered template: a parameter value and the `</` after it can form one pre-token, so span-by-span encoding drifts. Added tokens are still matched only inside scaffold spans, so request text never becomes a control token.
- Structured `response_format` cannot combine with tools or stop strings; enforce the existing explicit error.

Tool-call `arguments` keep the order the model generated the parameters in, end to end: `JsonVal::obj` is a sorted `std::map`, so the parser records the source order in `JsonVal::key_order` and every `arguments` hop (response parse in `parse_tool_call_body`, request parse in `parse_message_tool_calls`, Anthropic `tool_use` input, Responses `function_call` object arguments) serializes with `json_stringify_ordered`, while the Qwen4 render walks `key_order`. On the Qwen4/ChatML path do not use `json_stringify` or iterate `obj` for tool-call arguments (Gemma-4, `src/gemma_tool_format.hpp`, still sorts and is unchanged): the re-rendered prompt would stop matching the generated tokens, the Tier-1 strict prefix match would return 0 and the turn would fall back to a snapshot or a full recompute. `tests/test_tool_call_arg_order_cpu.cpp` covers the round trip on CPU and `tests/tool_call_order_live_check.py` checks it against a running server (turn 2 must be a `live` prefix-cache hit). The parser records the order only on demand (`JsonParser::Order::Arguments` for the three request handlers and for the Hermes `{"name":...,"arguments":{...}}` body in `parse_tool_call_body`, `All` for a string that holds one call's arguments), so use the matching mode wherever a new path parses tool-call arguments.

Run `tests/test_tool_calling.py` for protocol/tool behavior and `tests/test_inspect_and_templates.cpp` when touching Gemma formatting.

## Anthropic Messages adapter

`src/anthropic_api.hpp` is a translation layer, not a second inference engine:

- `/v1/messages` and `/v1/messages/count_tokens` become OpenAI-shaped bodies;
- server `call_` ids are converted to conventional Anthropic `toolu_` ids on output;
- thinking signatures are deterministic local FNV-1a placeholders, never client round-trip state;
- reasoning effort is derived from budget bands (`<8192` low, `<24576` high, otherwise xhigh);
- stop reasons map to `tool_use`, `max_tokens`, `stop_sequence`, or `end_turn`;
- unsupported or future content is rejected or mapped explicitly rather than silently dropped.

Anthropic `cache_control: {"type":"ephemeral"}` breakpoints are meaningful. The adapter records the last eligible system/user/assistant block as `_xe_cache_breakpoint_msg_idx`; `chat_system_prefix_tokens` verifies that the rendered prefix is an exact token prefix before setting `GenerateRequest::system_prefix_tokens`. Do not use message indexes blindly across templates.

SSE events are generated by `anthropic_messages_sse`. Reasoning deltas carry thinking signatures, text deltas use `text_delta`, and tool input is streamed as partial JSON.

## Responses API adapter

`src/responses_api.hpp` is header-only and socket-free so it is testable without a server. It translates `instructions` plus input items into chat messages. The HTTP handler resolves `previous_response_id` and gives the adapter read-only spans before the shared request preparation path. Send `store: true` to keep input and output items in memory so later requests can send just the new input. The history is bounded and process-local. Unavailable response IDs return HTTP 404 with `previous_response_not_found`. Oversized stateful requests return 413 and temporary workspace contention returns 503 before SSE headers. Send request-level settings such as `instructions` and `tools` with the new request. See the [limits and lifetime in the README](../../README.md#stateful-responses).

Unsupported media or unknown input parts become explicit placeholders plus warnings where the adapter supports that behavior; do not silently discard user content.

Response output items are reconstructed from final reasoning/content and parsed tool calls. Reasoning budget parsing accepts multiple aliases, including `thinking_token_budget`, `reasoning_budget`, nested reasoning budget names, and chat-template-kwargs variants. Validate types exactly; strings that merely look numeric are not integers.

The adapter owns API translation only. Generation, sampling, tool parsing, and structured output remain in the shared server path.

## Structured output

`src/structured_output.hpp` provides:

- checkpoint/restore for speculative verification;
- row-by-row grammar masks;
- accepted-token mutation;
- valid-prefix checking;
- completion detection;
- `sample_structured_target` for masked target sampling.

The server builds `StructuredVocabulary` once per process/cache and rejects invalid schemas before generation. `XE_STRUCTURED_SPEC=1` opts into speculative structured decoding and **Agentic Turbo** (`step_forced_run` in `src/structured_speculative.hpp`): exact jump-forward over grammar-forced token runs (`|A| == 1`, non-EOS, outside reasoning, no logprobs) in `M <= 8` batches with exact RNG advancement (`Sampler::advance_forced_draws`, `1.013x` on a 320-token JSON-schema generation, `exact = True`). `XE_NO_STRUCTURED_SPEC=1` forces serial. Logprobs also force the serial structured path. Do not mix draft tokens with grammar states from a different position.

### Hot-path serving invariants (structured output, tokenizer & sampler)

Never re-introduce full-vocabulary `O(V)` CPU work, per-token string allocations, or full `V`-wide sorts on the decode/prefill hot path:

- **Structured output (`src/structured_output.{hpp,cpp}`):**
  - Never cache full-vocabulary `vector<uint8_t>` masks (`248 KB`/state × 32 slots); use compact `CachedMask` (`Sparse <= 4096` allowed token IDs, `FreeString` storing only the small `non_string_body_ids` delta, `Dense` fallback capped at `64` entries).
  - Deduplicate `status == 2` (`documents_match`) evaluations per mask call via `trim_json_ws_right` + `doc_memo`, skip non-finite logits (`-inf`), and precompute `raw_tokens` / `reasoning_tail_by_id` once in `StructuredVocabulary`.
  - While `StructuredOutput::is_thinking()` is true, use `thinking_topk_unblocked()` with the GPU `read_top64_and_mass` fast path so reasoning tokens do not trigger a `1–8 MB` full-vocab D2H + 248K CPU sampling pass per token unless a top-k candidate is blocked or carries a reasoning close tag.
- **Tokenizer BPE (`src/tokenizer.{hpp,cpp}`, `src/http_server.cpp`):**
  - Pre-resolve `MergeEntry{rank, merged_id}` at load time so the BPE loop never constructs `a + " " + b` strings or queries `vocab_` by string.
  - Keep O(1) `ascii_char_id_[128]`, `byte_level_id_[256]`, and `byte_fallback_id_[256]` tables, zero-copy `std::string_view` pretokenizers (`pretokenize_qwen2` / `pretokenize_o200k`), direct byte-to-id `bpe_encode_bytelevel_piece`, and per-`encode()` `BpeWorkspace` piece memoization (`<= 16,384` pieces).
  - For SentencePiece/Gemma `MetaspaceFirst`/`ReplaceSpace`, enable word splitting + caching only when `can_split_before_metaspace_` proves at load time that no merge can cross a `▁` boundary.
  - Use `Tokenizer::encode_chat_with_prefix()` in `src/http_server.cpp` so system/breakpoint prefixes are never tokenized twice.
- **Sampler & GPU logits D2H (`src/sampler.hpp`, `src/sampler_logprobs.hpp`, `src/main.cpp`):**
  - When `!has_penalties() && !reports_logprobs()`, pass `suppressed_token_id` directly to `Sampler::build_dist()` without copying all `V` logits into `scratch_`.
  - Use the exact monotonicity top-k min-heap in `Sampler::build_dist()` for `top_k <= 256` (`36.7×` faster than full `std::sort` on `V = 248,320`, `0.55 ms` vs `20.19 ms`): **invariant:** delay `std::make_heap` until the `(K+1)`-th survivor arrives, gate replacement on both `v > heap.front().logit` AND `ew > heap.front().ew` (avoiding FP32 `exp` rounding ties), and only sort `active_` when `heapified || top_p < 1.0f` so ascending token-ID draw order stays bit-identical (`tests/test_sampler_partial_sort_cpu.cpp`, 4,320/4,320 exact).
  - Skip `std::exp(shifted)` when `shifted < -40.0` in `set_token_logprobs()`.
  - In `Qwen4BatchScheduler` (`src/main.cpp`), use `read_top64_and_mass` for `M == 1` (guarded by `requires(EngineT& e, ...)`) and a single bulk `read_all_logits` for `M > 1` instead of `M` serialized per-row `d2h + sync()` calls.

## Zero-stall serving (`--prefill-layer-slice N`)

`--prefill-layer-slice N` (`1..40`, env alias `XE_PREFILL_LAYER_SLICE=N`, `src/qwen4_layer_slice.hpp`) lets single-GPU Qwen4 prefill chunks yield at N-layer boundaries using a lazy inter-slice device stash so active decode slots interleave between slices (single-GPU Qwen4 only; incompatible with `--pp` and `--loop`). Measured with concurrent prefill + decode: slice `2` drops `p99 TBT` by **`9.25x`** (`118.5 -> 12.8 ms`, worst `280.5 -> 18.4 ms`) on 8K release-bench prefill and **`9.0x`** (`136.2 -> 15.2 ms`) on 10K prefill (`exact = True`).

## Cache telemetry, exactness headers, and observability

`src/http_server.cpp` emits prefix-cache and exactness response headers:

- `X-Xe-Cache-Status`
- `X-Xe-Cache-Matched`
- `X-Xe-Cache-Miss-Pos`
- `X-Xe-Cache-Miss-Reason`
- `X-Xe-Exact` — whether the request ran on an exact greedy/speculative path (`v0.14.0`; do not treat as proof outside the exact greedy contract)
- `X-Xe-Exact-Reason` — machine-readable reason when exactness does not apply (`v0.14.0`)

`miss_reason` distinguishes causes such as `disabled`, `budget_zero`, `empty`, `token_mismatch`, `mode_mismatch_mtp`, `mode_mismatch_dflash`, `split_mismatch`, `image_mismatch`, `prompt_shorter_than_cached`, `evicted_by_budget` and `capture_refused` (this prompt's own snapshot was evicted or declined; `miss_pos` is its length). Do not collapse distinct causes; cache-miss triage depends on them.

`/metrics` is Prometheus-style text from `src/http_metrics.hpp`. `src/http_observability.hpp` adds cache-miss inspector state. Metrics must be bounded and allocation-conscious; no unbounded per-user label cardinality. Authentication applies to routes except health as implemented by the server configuration.

Scheduler queue series (`src/queue_wait_stats.hpp`, batch scheduler only): `xe_serve_scheduler_pending`, `xe_serve_scheduler_starting`, `xe_serve_scheduler_free_slots` gauges, `xe_serve_scheduler_start_seconds_total`, `xe_serve_scheduler_admission_blocked_iterations_total{reason}` and the `xe_serve_scheduler_queue_seconds{reason}` histogram. `reason` is `no_slot` or `kv_pool_admit` for the blocked counter, plus `not_blocked` for the histogram (no admission stop while it was queued): a fixed set, so label cardinality stays bounded. The blocked counter counts loop iterations, not requests or seconds. `xe_serve_num_requests_waiting` spans from the end of request parsing to the end of slot setup, so it also includes the prefix-cache lookup (including a Tier-3 disk read) and the `starting` phase; `queue_seconds` includes the lookup but not `starting`. They are observation only: admission must never read them. `--log-requests` (off by default; needs serve mode with `--max-concurrent >= 2`) prints one `[req] key=value` line for every request that leaves the scheduler (`outcome=ok|cancelled|error|rejected`, `finish=stop|length|none`); keep it free of prompt text and client identifiers.

For cross-release serving and latency verification, run `tools/xe_release_bench.py` (`run --profile standard --out before.json` / `after.json` + `compare`), which exercises real model-card sampling (`temp=1.0, top_p=0.95, top_k=20, seed=42`), concurrent HTTP serving, 8K prefill `p99 TBT` stall, prefix-cache return TTFT, and VRAM/context capacity (`tests/test_xe_release_bench.py`).

## Tests and verification

Narrow tests first:

- `tests/test_http_observability.cpp` / `tests/test_http_server.py` — headers, metrics, inspector behavior;
- `tests/test_reasoning_splitter_cpu.cpp` — family-specific reasoning edge cases;
- `tests/test_logit_bias_cpu.cpp` — logit-bias validation/support boundary;
- `tests/test_thinking_budget_cpu.cpp` — budget parsing and forced-close behavior;
- `tests/test_tool_calling.py` — protocol-level tool calling;
- `tests/test_protocols_and_agent.cpp` — GPU-free Anthropic Messages and OpenAI Responses adapter translation/SSE tests;
- `tests/test_structured_output.cpp`, `tests/test_agentic_turbo_cpu.cpp`, `tests/test_agentic_turbo_loop_cpu.cpp` — structured output & Agentic Turbo forced-run jump-forward;
- `tests/test_qwen4_layer_slice_cpu.cpp` & `tests/test_interleave_policy_cpu.cpp` — layer-sliced prefill yield & decode interleaving;
- `tests/test_xe_release_bench.py` — cross-release benchmark CLI & report comparison;
- `tests/test_http_pool.cpp` — HTTP worker/SSE lifecycle and structured-output interaction coverage;
- `tests/test_http_boundary_cpu.cpp` — GPU-free request validation, JSON strictness, auth-before-body, backend-failure reporting, `/v1/capabilities` v1 schema, exactness headers, reserved `501` branches route; runs the real server against a stub backend (client in `tests/http_test_client.hpp`), and is in CI. It also covers sampling ranges, pool-fit refusal, pre-header validation on streams, the CORS preflight and idle-socket timeouts; add a section there for every new boundary rule.

Then run:

```bash
python3 tests/audit_static.py
python3 tests/test_kernel_manifest.py
python3 tests/release_smoke_matrix.py --model <model-dir>
```

## PR review checklist

1. Identify the endpoint adaptation layer changed and prove the shared internal request remains single-source.
2. Include non-streaming and streaming examples; malformed UTF-8/control-tag splits matter.
3. State exact error status/body for unsupported fields.
4. Cover reasoning on/off, budget zero/nonzero, tool calls inside reasoning, and family-specific repeated reasoning blocks where relevant.
5. Cover cache hit/miss headers and `/metrics` changes.
6. Keep Anthropic, Responses, and OpenAI wire formats separate; no provider-specific fields leaking into another protocol.
7. Update docs and `CHANGELOG.md` for every client-visible behavior change.
