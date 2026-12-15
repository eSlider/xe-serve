# Running `grafanalabs/o11y-1-flash` on 2× Intel Arc Pro B70 (`--tp 2`)

This guide converts Grafana Labs' [`grafanalabs/o11y-1-flash`](https://huggingface.co/grafanalabs/o11y-1-flash) (Apache-2.0, revision `fa9d1604`) to an XeBit checkpoint and serves it with `xe-serve` on two Intel Arc Pro B70 GPUs (`--tp 2`). It covers one measured setup: one model instance on two B70s. `Qwen3HybridEngine` supports tensor parallelism with exactly two GPUs.

The model is a `qwen3_5` hybrid: 64 layers (48 Gated-DeltaNet linear-attention layers and 16 gated full-attention layers), `hidden_size = 5120`, a native MTP head (`mtp_num_hidden_layers = 1`), a 248,320-token vocabulary and `max_position_embeddings = 262144`. Only the 16 full-attention layers keep a KV cache, so the full 262,144-token context needs 16.0 GiB of BF16 KV in total (8.0 GiB per GPU with `--tp 2`).

---

## 1. Checkpoint tiers

`tools/quantize_o11y_flash_xebit.py` converts the merged BF16 checkpoint into one of three tiers:

| `--tier` | Linear projections | Disk size | VRAM per GPU, `--tp 2`, `--max-seq 262144`, BF16 KV |
|---|---|---|---|
| `8.6` (`XeBit8.6`) | all in 8-bit `int8_had128` | 28.23 GiB (measured) | 26.29 GiB rank 0 (with MTP head) / 23.39 GiB rank 1 (measured with an earlier build) |
| `5.8` (`XeBit5.8`) | attention and GDN in `int8_had128`, MLP in 4-bit XeBit4 | about 19.7 GiB (estimate) | about 21.6 / 18.7 GiB (estimate) |
| `4.0` (`XeBit4`) | all in 4-bit XeBit4 | 17.59 GiB (measured) | about 20.0 / 17.1 GiB (estimate) |

Rank 0 also holds the INT8 MTP draft head, the MTP layer and its KV cache. Both ranks hold the FP32 GDN state of 48 layers, their half of the KV cache and the prefill and verify scratch. Every quantized module passes a round-trip SQNR gate during conversion (34 dB for `int8_had128`, 14 dB for XeBit4); a conversion of the `8.6` tier measured a mean of 41.06 dB over 496 modules.

---

## 2. Convert

Requirements: `xe-serve` built with `./install.sh` (fetches and verifies the kernel pack), and Python 3.10+ with `torch`, `numpy`, `safetensors` and `huggingface_hub` for the one-time conversion. The conversion needs no GPU.

```bash
hf download grafanalabs/o11y-1-flash \
  --revision fa9d1604b16a9f6bbbca0604132d75925a3a186c \
  --local-dir /path/to/models/o11y-1-flash-bf16

python3 tools/quantize_o11y_flash_xebit.py \
  --src /path/to/models/o11y-1-flash-bf16 \
  --dst /path/to/models/o11y-1-flash-XeBit8.6 \
  --tier 8.6            # or 5.8 / 4.0

python3 tools/xe_census.py /path/to/models/o11y-1-flash-XeBit8.6
./build/xe-serve inspect /path/to/models/o11y-1-flash-XeBit8.6 --verify-sha256
```

If the source directory has a `SHA256SUMS`, the converter checks every listed file that is present (`--skip-src-sha256` turns this off). It refuses a `--dst` that equals the source, commits shards atomically and writes `tensor_sha256_manifest.json`.

Optional DFlash-2 block drafter (`incoai/Qwen3.8-27B-DFlash2` with a compact head sliced from the target's `lm_head`):

```bash
hf download incoai/Qwen3.8-27B-DFlash2 \
  --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 \
  --local-dir /path/to/models/Qwen3.8-27B-DFlash2-bf16

python3 tools/quantize_o11y_dflash2_xebit4.py \
  --drafter-src /path/to/models/Qwen3.8-27B-DFlash2-bf16 \
  --target-model /path/to/models/o11y-1-flash-XeBit8.6 \
  --dst /path/to/models/o11y-1-flash-DFlash2-XeBit4 \
  --compact-vocab 65536    # writes o11y_c_lmhead_64k.safetensors next to the drafter
```

---

## 3. Serve

With the embedded MTP head:

```bash
./build/xe-serve serve \
  --model /path/to/models/o11y-1-flash-XeBit8.6 \
  --tp 2 --devices 0,1 \
  --max-seq 262144 --kv-quant bf16 \
  --mtp-k 3 \
  --default-max-tokens 16384 \
  --served-model-name grafanalabs/o11y-1-flash \
  --host 0.0.0.0 --port 8000
```

With the DFlash-2 drafter instead (MTP off):

```bash
./build/xe-serve serve \
  --model /path/to/models/o11y-1-flash-XeBit8.6 \
  --tp 2 --devices 0,1 \
  --max-seq 262144 --kv-quant bf16 \
  --no-mtp \
  --dflash2 /path/to/models/o11y-1-flash-DFlash2-XeBit4 \
  --dflash2-lmhead /path/to/models/o11y-1-flash-DFlash2-XeBit4/o11y_c_lmhead_64k.safetensors \
  --default-max-tokens 16384 \
  --served-model-name grafanalabs/o11y-1-flash \
  --host 0.0.0.0 --port 8000
```

`generation_config.json` supplies the model card's sampling defaults (`temperature = 1.0`, `top_p = 0.95`, `top_k = 20`).

**Measuring speed.** Measure throughput with `tools/xe_release_bench.py` using model-card sampling across the context window, and report prefill and decode at every depth. Greedy runs are for exactness checks only.

---

## 4. Chat template, reasoning effort and tool calling

`xe-serve` selects its O11y-1 Flash renderer by the SHA-256 of the checkpoint's `chat_template.jinja` (`3722d48a…0ee9`, revision `fa9d1604`). A template that carries the O11y-1 Flash markers (`O11y-1 Flash` or `PromQL, LogQL or TraceQL`) but has another hash is refused when a prompt is rendered, instead of being rendered in a possibly different format. A template without these markers, as in other `qwen3_5` checkpoints, keeps the generic renderer.

For that revision, 24 conversations were rendered through the server's request path and compared with the template rendered by transformers 5.27.1 (`add_generation_prompt=True`) and tokenized with the model's `tokenizer.json`. They cover system and tool turns, reasoning history with `preserve_thinking` on and off, string and object tool-call arguments, empty and leading tool responses, and the effort values `low`, `minimal`, `medium`, `high`, `max` and `xhigh`. 20 are token-identical. The other 4 show the first three differences below, which are by design; two of them still render the same text. The CPU suite keeps this check without the model: `tests/fixtures/o11y_flash_chat/oracle.json` holds the prompts the template renders for 20 requests (written by `tests/o11y_flash_chat_oracle.py`), and `tests/test_qwen3_i8_and_o11y_cpu.cpp` sends the same requests through the server's request path and compares the text. The differences by design:

- Tool definitions are serialized in xe-serve's canonical key order (`type`, `function`, `name`, `description`, `parameters`, ...; other keys sorted).
- Object (mapping) tool-call arguments re-serialize floats with `%.17g` (`0.1` becomes `0.10000000000000001`, `1.0` becomes `1`); string arguments are rendered as written.
- Request text is data: token strings such as `<tool_response>` or `<|im_end|>` inside user or tool text are not turned into those tokens.
- `tool_choice` adds a note to the system turn and a prefill, which the template does not have.

Reasoning effort (`reasoning_effort` in the request, `chat_template_kwargs`, or `--reasoning-effort`):

- omitted or `"medium"` (default): no effort sentence
- `"low"` / `"minimal"`: the template's low-effort sentence
- `"high"` / `"max"` / `"xhigh"`: the template's xhigh sentence
- `"off"` or `"enable_thinking": false`: the prompt closes `<think>\n\n</think>\n\n` immediately

When thinking is on, the template's two O11y instruction paragraphs end the system turn. Tools are rendered in the template's `<tools>` block, tool calls as `<tool_call><function=...><parameter=...>` XML, and consecutive tool turns are grouped into one user turn of `<tool_response>` blocks.
