# DeepSeek-V4.1 MoE routing trace (`XE_DSV41_TRACE`)

`XE_DSV41_TRACE=<file>` makes the DeepSeek-V4.1 engine append one binary record per routed-MoE call
(EXL3 path) to `<file>`. Use it to replay real routing through an offline expert-cache simulator.
It costs one extra router launch, one device sync and one `write()` per layer, so never benchmark with it on.

At construction each pipeline stage appends one JSON line to `<file>.json`:

```json
{"layer_begin":0,"layer_end":20,"pools":[{"slot_bytes":11104256,"total_experts":2304,"vram_slots":782,"host_slots":1700,"layers":[0,1,2,3,4,5]}]}
```

`layers` lists the decoder layers that share the pool. MTP (DSpark) layers appear as `64 + m`.

## Record layout (little-endian, 40-byte header)

| Offset | Type | Field |
|---|---|---|
| 0 | `u32` | magic `0x5452444D` |
| 4 | `u8` | phase: `0` prefill, `1` decode, `2` verify, `3` draft |
| 5 | `u8` | stage: `0` first stage, `1` later stage |
| 6 | `u16` | layer id (`64 + m` for MTP layer `m`) |
| 8 | `i32` | position of the first token of the call |
| 12 | `i32` | `S`, tokens in the call |
| 16 | `i32` | `k`, experts per token |
| 20 | `i32` | `E`, routed experts in the layer |
| 24 | `u32` | VRAM hits during the call |
| 28 | `u32` | host-RAM hits during the call |
| 32 | `u32` | checkpoint (NVMe) reads during the call |
| 36 | `i32` | `kp`, predicted experts per token (`0` when absent) |
| 40 | `i32[S*k]` | routed expert ids, token-major |
| ... | `f32[S*k]` | routing weights |
| ... | `i32[S*kp]` | next layer's top-`kp` experts scored with this layer's MoE input (pre-gating predictor) |

The predictor block is present only for decoder layers that have a next layer in the same stage.
Records from both stages are whole: each is written by one `write()` on an `O_APPEND` descriptor.
