# DeepSeek-V4.1-Flash checkpoint schema (xe-serve)

Status: **frozen, contract version 1** (2026-12-06).

This file is the contract between checkpoint producers (the official release, quantizers) and the xe-serve
`deepseek_v41` loader (`src/deepseek_v41_model.cpp`, `src/deepseek_v41_engram.cpp`). The loader fails closed on
anything this file does not allow. A change to any rule here starts contract version 2 with a new `expert_dtype`
string or a new LM4 header `version`. Version 1 never changes meaning.

Check a directory without a GPU:

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/dsv41_checkpoint_verify.cpp src/deepseek_v41_model.cpp \
    src/deepseek_v41_engram.cpp src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread -o dsv41_checkpoint_verify
./dsv41_checkpoint_verify <model_dir> [--engram-dir DIR]... [--engram-format auto|fp8|lm4]
# exit 0 = loads, 1 = refused (reason printed), 2 = bad usage
```

The verifier calls `DeepseekV41Model::validate()`. That is the same loader code the engine runs, in dry mode: every
check below, with no device allocation.

## 1. Directory layout

| File | Required | Content |
|---|---|---|
| `config.json` | yes | Section 2. The model fields may sit at the root or under `text_config`. |
| `*.safetensors` | yes | All tensors of Section 3. Any sharding. Tensor names are unique across files. |
| `engram_meta.safetensors` | if no `engram.*` tensors in the shards | Section 5 hash metadata. |
| `engram_layer_<L>_lm4.bin` | LM4 only | Section 6. One per Engram layer `L`. May be a symlink. |
| `tokenizer.json`, `tokenizer_config.json` | for `--chat`, `--prompt`, `--serve` | The released tokenizer files. `--prompt-ids` runs without them. |

`--engram-dir DIR` (repeatable) adds directories searched after the model directory. They are searched for Engram
FP8 safetensors and for LM4 files. Use it to put layer 1 and layer 14 on different disks.

## 2. `config.json`

Required fields, read by `DeepseekV41Config::from_file`. Geometry outside these limits fails closed.

| Field | Released value | Rule |
|---|---|---|
| `model_type` | `deepseek_v41` (root), `deepseek_v41_text` (text_config) | either |
| `hidden_size` | 5120 | multiple of 256 (and of 128 for XeBit3) |
| `moe_intermediate_size` | 2304 | multiple of 32 (and of 128 for XeBit3) |
| `num_hidden_layers` | 40 | |
| `num_attention_heads`, `head_dim`, `qk_rope_head_dim` | 64, 512, 64 | `head_dim` 512, rope 64 |
| `num_key_value_heads` | 1 | MQA only |
| `q_lora_rank`, `o_lora_rank`, `o_groups` | 1280, 1024, 8 | multiples of 32 |
| `n_routed_experts`, `num_experts_per_tok`, `n_shared_experts` | 384, 6, 1 | E ≤ 512, top-k ≤ 16, shared = 1 |
| `scoring_func`, `topk_method` | `sqrtsoftplus`, `noaux_tc` | only these |
| `norm_topk_prob`, `routed_scaling_factor`, `swiglu_limit` | true, 1.5, 10.0 | |
| `rms_norm_eps`, `rope_theta`, `compress_rope_theta` | | |
| `rope_scaling` | `{rope_type: yarn, factor, original_max_position_embeddings, beta_fast, beta_slow}` | yarn only |
| `sliding_window`, `compress_ratios`, `kv_source_layer_ids`, `index_source_layer_ids` | 128, per layer | ratio 0..8 per layer |
| `index_n_heads`, `index_head_dim`, `index_topk` | 32, 128 | |
| `hc_mult`, `hc_sinkhorn_iters`, `hc_eps` | 4, 20 | `hc_mult` 4 |
| `engram_layer_ids` | [1, 14] | |
| `engram_num_embeddings` | [384006168, 384016682] | one per Engram layer; the exact table row count |
| `engram_max_ngram_size`, `engram_n_heads`, `engram_head_dim` | 4, 8, 256 | head_dim 256 |
| `quantization_config.expert_dtype` | `fp4` | `fp4` or `xebit3_g16_v1` (Section 4) |

`quantization_config` of the release: `{quant_method: fp8, activation_scheme: dynamic, weight_block_size: [32, 32],
scale_fmt: ue8m0, expert_dtype: fp4}`. XeBit3 changes `expert_dtype` and adds the two fields of Section 4.2.
The released vocabulary is 129280 (`vocab_size`).

## 3. Native tensors (released schema)

`<p>` = `layers.<l>.`. FP8 linear `X` = `X.weight` F8_E4M3 `[N, K]` + `X.scale` F8_E8M0
`[ceil(N/32), ceil(K/32)]` (32×32 blocks). Shapes use H = hidden, I = moe inter, hc = 4, mix = (2 + hc) · hc.

| Tensor | dtype | shape |
|---|---|---|
| `embed.weight`, `head.weight` | BF16 | [vocab, H] |
| `norm.weight` | BF16 | [H] |
| `<p>attn_norm.weight`, `<p>ffn_norm.weight` | BF16 | [H] |
| `<p>hc_attn_fn`, `<p>hc_ffn_fn` | F32 | [mix, hc·H] |
| `<p>hc_attn_scale`, `<p>hc_ffn_scale` | F32 | [3] |
| `<p>hc_attn_base`, `<p>hc_ffn_base` | F32 | [mix] |
| `<p>attn.wq_a` | FP8 linear | [q_lora, H] |
| `<p>attn.q_norm.weight` | BF16 | [q_lora] |
| `<p>attn.wq_b` | FP8 linear | [heads·512, q_lora] |
| `<p>attn.wkv` | FP8 linear | [512, H] |
| `<p>attn.kv_norm.weight` | BF16 | [512] |
| `<p>attn.wo_a` | FP8 linear | [o_groups·o_lora, heads·512/o_groups] |
| `<p>attn.wo_b` | FP8 linear | [H, o_groups·o_lora] |
| `<p>attn.attn_sink` | F32 | [heads] |
| `<p>attn.compressor.{wkv,wgate}.weight` (kv source; wgate only when ratio > 1) | BF16 | [512, H] |
| `<p>attn.compressor.norm.weight` (kv source) | BF16 | [512] |
| `<p>attn.indexer.wq_b` (index source) | FP8 linear | [32·128, q_lora] |
| `<p>attn.indexer.weights_proj.weight` (index source) | BF16 | [32, H] |
| `<p>attn.indexer.wk.weight`, `.k_norm.weight` (index and kv source) | BF16 | [128, 512], [128] |
| `<p>ffn.gate.weight` | BF16 | [E, H] |
| `<p>ffn.gate.bias` | F32 | [E] |
| `<p>ffn.shared_experts.{w1,w3}` | FP8 linear | [I, H] |
| `<p>ffn.shared_experts.w2` | FP8 linear | [H, I] |
| `<p>ffn.experts.<e>.*` | Section 4 | |
| `<p>engram.wkv` (Engram layer) | FP8 linear | [H·(hc+1), cols·256], cols = heads·(max_ngram−1) |
| `<p>engram.q_weight`, `<p>engram.k_weight` (Engram layer) | BF16 | [hc, H] |
| `<p>engram.embed.{weight,scale}` (FP8 Engram only) | Section 6.1 | |

Indexer weights on a layer that is not an index source fail closed.

## 4. Routed experts

`expert_dtype` selects exactly one format for every expert of every layer. Names of the other format must be absent.
Any missing, extra-format or wrong-shape part fails closed.

### 4.1 `fp4` (native MXFP4)

| Tensor (`<p>ffn.experts.<e>.<w>`) | dtype | shape (N × K: w1, w3 = I × H; w2 = H × I) |
|---|---|---|
| `.weight` | I8 | [N, K/2] (two e2m1 codes per byte, low nibble first) |
| `.scale` | F8_E8M0 | [N, K/32] |

### 4.2 `xebit3_g16_v1` (opt-in)

Required `config.json` additions:

| Field | Type | Meaning |
|---|---|---|
| `quantization_config.expert_dtype` | string | `"xebit3_g16_v1"` |
| `quantization_config.had_seed` | integer ≥ 0 | sign seed |
| `quantization_config.hadamard_sign_sha256` | object | `{"<H>": sha, "<I>": sha}`: SHA-256 hex of the int8 sign vector for K = H and K = I |

Tensors, per projection `<w>` in w1, w3, w2:

| Tensor | dtype | shape |
|---|---|---|
| `.q_pack` | I32 | [3K/32, N] |
| `.u_pack` | I16 (U16 accepted) | [K/64, N] |
| `.d_row` | F32 | [N] |
| `.bias_corr` | F32 | [N], optional: present for every expert projection of the model or for none |

Packing, for column n and the 32-weight block b (weights k = 32b .. 32b+31):

- `q_pack[3b+0, n]` bits 2r..2r+1 = low 2 bits of q(32b + r), r = 0..15
- `q_pack[3b+1, n]` bits 2r..2r+1 = low 2 bits of q(32b + 16 + r)
- `q_pack[3b+2, n]` bit r = bit 2 of q(32b + r); bit 16 + r = bit 2 of q(32b + 16 + r)
- q is 0..7.
- `u_pack[c, n]` bits 4g..4g+3 = u of the 16-weight group 4c + g (g = 0..3), u = 0..15.

Decoded rotated weight: `Wr[n, k] = d_row[n] · (u(k/16) + 1) · (q(k) − 4)`.

Signs: `s = make_hadamard_signs(K, had_seed)` (`src/hadamard_signs.hpp`): `std::mt19937` seeded with
`(had_seed · 100003 + K) mod 2^32`, `s[i] = (gen() & 1) ? +1 : −1` for i = 0..K−1, stored as int8. The loader
recomputes s for K = H and K = I and refuses the checkpoint when the SHA-256 differs.

Rotation R_K (block diagonal over 128-element blocks): for block j, `x'[128j + i] = Σ_m Hd[i, m] · s[128j + m] ·
x[128j + m] / √128`, with Hd the 128×128 Sylvester Hadamard matrix (natural order). The producer stores
`Wr = W · R_Kᵀ` (rotate each weight row along K the same way), so `R_K(x) · Wrᵀ = x · Wᵀ`.

Activation semantics of one expert linear `y = f(x)`, x BF16 [K]:

1. `x̂` = FP8 e4m3 quant-dequant of x with one ue8m0 power-of-two scale per 32 values (the reference `act_quant(x,
   32, "ue8m0", inplace=True)`), kept in BF16.
2. `xr = R_K(x̂)` in fp32.
3. `y[n] = Σ_k xr[k] · Wr[n, k] (+ bias_corr[n])`, fp32 accumulate, rounded to BF16.

The expert itself is the reference `Expert.forward`: `g = w1(x)`, `u = w3(x)`, `u = clamp(u, ±swiglu_limit)`,
`g = min(g, swiglu_limit)`, `h = bf16(silu(g) · u · route_weight)`, `y = w2(h)`. w1 and w3 use R_H, w2 uses R_I.

### 4.3 Native EXL3 (`mul1`, zero-conversion)

Standard Hugging Face EXL3 checkpoints (`quantization_config.quant_method == "exl3"`, `codebook == "mul1"` or omitted
with `.mul1` scalar `0x83DCD12D` on every EXL3 linear tensor) load directly with zero offline conversion:

- Every projection dimension (`H`, `inter`, `q_lora`, `o_lora`, `head_dim`, `heads*head_dim/o_groups`, `vocab`) must be
  a multiple of 128; non-`mul1` codebooks (`.mcg`, `.3inst`) fail closed.
- Dense projections (`wq_a`, `wq_b`, `wkv`, `wo_a` or `wo_a.slice.{0..o_groups-1}`, `wo_b`, `compressor.{wkv,wgate}`,
  `indexer.wq_b`, `shared_experts.{w1,w3,w2}`, `head`) and routed experts (`experts.<e>.{w1,w3,w2}`) use `{.trellis,
  .suh, .svh, .mul1}` with per-tensor bitrates in `{2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0}` bpw (routed experts
  may vary across layers and are super-tile repacked on the fly across the 3-tier VRAM/RAM/`O_DIRECT` NVMe pool).
- Small auxiliary tensors stored as `F16` in EXL3 checkpoints (`ffn.gate.{weight,bias}`, `engram.wkv.weight`,
  `indexer.{wk,weights_proj}.weight`) are converted to `BF16`/`F32` at load time; standalone
  `ngram_embedding.safetensors` alongside `model.safetensors.index.json` is opened automatically.
- Compatible with both `DeepSeek-V4.1-Flash-1017` and `DeepSeek-V4.1-Flash-1214` (identical config, weights layout, and
  tokenizer vocabulary/pretokenizer).

## 5. Engram hash metadata

The engine does not rebuild the hash constants (they depend on the tokenizer and on `engram.py`'s RNG). They are
tensors, in the shards or in `engram_meta.safetensors`. nL = number of Engram layers, ng = `engram_max_ngram_size`,
nh = `engram_n_heads`.

| Tensor | dtype | shape | Rule |
|---|---|---|---|
| `engram.token_map` | I32 | [vocab] | compressed id per token, ≥ 0 |
| `engram.hash_multipliers` | I64 | [nL, ng] | |
| `engram.hash_primes` | I64 | [nL, ng−1, nh] | > 0 |
| `engram.hash_offsets` | I64 | [nL, (ng−1)·nh] | ≥ 0; offset + prime ≤ table rows |
| `engram.pad_id` | I32 | [1] | compressed pad id, ≥ 0 |

Hash: int64 products wrap (computed in uint64), then floor-mod by the prime (`r < 0 ? r + p : r`), plus the offset.
This matches `NgramHashState` in the reference `engram.py`.

Generate the file with the official code (it imports `inference/engram.py`; nothing is re-implemented):

```bash
python3 tools/dsv41_engram_meta.py --inference-dir <snapshot>/inference --config <snapshot>/config.json \
    --tokenizer <dir with tokenizer.json> --out <model_dir>/engram_meta.safetensors
```

The tool refuses a tokenizer whose compressed vocabulary differs from `engram_compressed_vocab_size` and bucket
ranges that overrun `engram_num_embeddings`. Token ids at or above `len(tokenizer)` (a padded embedding table) map to
the compressed pad id. Measured on the released snapshot `08c8657f` with the tokenizer files of the same repository:
compressed vocabulary 99092, pad id 2, 0 padded ids, bucket ranges ending exactly at 384006168 and 384016682 rows,
file SHA-256 `c619d2ecf7e02bff105c96c7ef9e2e1ef02c1cfb7d55369045d5da672561d88e`.

## 6. Engram tables

`--engram-format auto` (default) picks the only format present for each layer. Both present for one layer fails
closed; use `--engram-format fp8` or `lm4`. Neither present fails closed. The row count must equal
`engram_num_embeddings` of that layer exactly.

### 6.1 FP8 (native)

`layers.<L>.engram.embed.weight` F8_E4M3 [rows, 256] and `layers.<L>.engram.embed.scale` F8_E8M0 [rows, 8], in any
safetensors file of the model directory or of an `--engram-dir`. Value = `e4m3(code) · 2^(scale − 127)`, rounded to
BF16.

### 6.2 LM4 (opt-in)

File `engram_layer_<L>_lm4.bin` (for the release: `engram_layer_1_lm4.bin`, `engram_layer_14_lm4.bin`), found in the
model directory, then each `--engram-dir`, first match wins. Symlinks are followed. `q_weight`, `k_weight` and `wkv`
stay in safetensors.

Header `DsEngramLm4Header` (`src/deepseek_v41_engram.hpp`, `static_assert`ed), little-endian, 4096 bytes:

| Offset | Field | Type | Required value |
|---|---|---|---|
| 0 | `magic` | char[8] | `"XEDSLM4\0"` |
| 8 | `version` | u32 | 1 |
| 12 | `format` | u32 | 1 = LM4_E8M0_ROW256 |
| 16 | `num_rows` | u64 | `engram_num_embeddings` of the layer |
| 24 | `row_dim` | u32 | 256 |
| 28 | `row_bytes` | u32 | 136 |
| 32 | `block_size` | u32 | 32 |
| 36 | `layer_id` | u32 | L (the model layer of this file) |
| 40 | `centroids` | f32[16] | finite, strictly ascending |
| 104 | `nibble_order` | u32 | 0 |
| 108 | `reserved0` | u32 | 0 |
| 112 | `source_sha256` | u8[32] | optional provenance; all zero = not recorded |
| 144 | `data_offset` | u64 | 4096 |
| 152 | `reserved` | u8[3944] | all zero |

File size must equal `4096 + num_rows · 136`. Row r starts at `4096 + 136 r`:

- bytes 0..127: codes. Value 2j is the low nibble of byte j; value 2j+1 is the high nibble.
- bytes 128..135: 8 ue8m0 scales, one per 32 values.

Value `v[i] = centroids[code(i)] · 2^(scale(i/32) − 127)` (scale 0 decodes as 2^−127), rounded to BF16. The
centroid scale is free: a quantizer may store centroids in e4m3 units and keep the original scales, as the fixture
does, or fold any per-table factor into the centroids.

`validate()` also decodes the first and last row of every table and refuses non-finite values.

## 7. Reference fixture

`tools/dsv41_compress_fixture.py` converts the random-weight mini checkpoint of `tools/dsv41_reference.py` into
both opt-in forms (round-to-nearest XeBit3 experts, Lloyd-Max LM4 tables). It writes reference MoE outputs and
decoded Engram rows (`x3_ref.safetensors`) that `tests/test_deepseek_v41_gpu.cpp` (part 3) compares on GPU.
The fixture is a format test, not a quality recipe.

## 8. Serving the checkpoint (not part of the format)

`xe-serve --model <dir>` detects `deepseek_v41` / `deepseek_v41_text`. Flags: `--pp N|auto` and `--devices all|<csv>`
(pipeline stages over any number of GPUs, layers split by each GPU's usable VRAM), `--expert-vram-slots N` (per
stage), `--moe-host-gb GiB|auto` (pinned host tier shared by the offloading stages), `--vram-cap GiB`, `--engram-dir`,
`--engram-format`. CLI (`--prompt`, `--prompt-ids`, `--chat`, `--greedy`, `--max-tokens`, `--dump-logits`) and
`--serve` (`/v1/chat/completions`, `/v1/completions`) use the same session. The chat template is the released
`chat_template.jinja` for text turns (thinking and chat modes); tool calls are refused.
