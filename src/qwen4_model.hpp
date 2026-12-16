// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Native Qwen4-35B-A3B Xe2 Level-Zero Inference Engine (ADR-008)
// Supports XeBit4, XeBit3.6m, XeBit3, and R0 (BF16 dense) checkpoints,
// host-resident N-gram PLE (BF16 / INT8-row128 / INT4-Had128),
// Hyper-Connections (hc_count=4), Sigmoid-GDN (30L), QSA Sparse Attention (10L),
// 256-Expert MoE + Gated Shared Expert (40L), and Native Lossless MTP + XeBit4 Shadow Head.

#include "batched_spec_draft.hpp"
#include "host_profile.hpp"
#include "kv_pool_admission.hpp"
#include "mem_summary.hpp"
#include "l0_runtime.hpp"
#include "qwen4_idx_rows.hpp"
#include "exl3_dense_dec_sk.hpp"
#include "qwen4_exl3.hpp"
#include "qwen4_kv_layout.hpp"
#include "qwen4_mlp_geometry.hpp"
#include "qwen4_moe_cpu_cold.hpp"
#include "qwen4_moe_hot_profile.hpp"
#include "qwen4_moe_kv_lend.hpp"
#include "sampler.hpp"
#include "qwen4_moe_residency.hpp"
#include "qwen4_moe_route_order.hpp"
#include "qwen4_moe_route_dump.hpp"
#include "qwen4_moe_tiers.hpp"
#include "qwen4_multislot_dispatch.hpp"
#include "qwen4_ngram.hpp"
#include "qwen4_lora.hpp"
#include "qwen4_pp_split.hpp"
#include "qwen4_prefix_cache.hpp"
#include "qwen4_tp_int8.hpp"
#include "qwen4_step_graph.hpp"
#include "qwen4_tp_pipeline.hpp"
#include "qwen4_loop_adapter.hpp"
#include "qwen4_vision.hpp"
#include "safetensors.hpp"
#include "qwen4_qsa_score_stride.hpp"
#include "qwen4_verify_rows.hpp"
#include "qwen4_qsa_topk.hpp"
#include "qwen4_slab_engine.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xe2 {

// A slot could not grow: the pool had fewer free chunks (after evicting every idle slot) than the grow
// needed. Admission (xe2::kv_admit) is meant to make this unreachable; it stays as the invariant guard.
class Q4KvPoolExhausted : public std::runtime_error {
public:
    int slot_id = -1;
    int needed_tokens = 0;          // positions the slot tried to cover
    uint64_t needed_chunks = 0;     // chunks the grow had to add
    uint64_t free_chunks = 0;       // chunks free when it gave up
    uint64_t max_chunks = 0;        // pool size
    int capacity_tokens = 0;        // largest single request the pool can hold

    Q4KvPoolExhausted(int slot, int needed, uint64_t need_chunks, uint64_t free_ch, uint64_t max_ch, int capacity_tok,
                      const std::string& driver_detail = {})
        : std::runtime_error("Unified KV pool exhausted on slot " + std::to_string(slot) + ": growing to " +
                             std::to_string(needed) + " tokens needs " + std::to_string(need_chunks) +
                             " more chunks, " + std::to_string(free_ch) + " of " + std::to_string(max_ch) +
                             " are free" + driver_detail + " (largest single request " + std::to_string(capacity_tok) +
                             " tokens; use --kv-quant int8 or int4, reduce --max-concurrent, or increase --kv-pool-mb)"),
          slot_id(slot), needed_tokens(needed), needed_chunks(need_chunks), free_chunks(free_ch), max_chunks(max_ch),
          capacity_tokens(capacity_tok) {}
};

struct Qwen4Config {
    int hidden_size = 2048;
    int hc_count = 4;
    int hc_lowrank = 256;
    int num_layers = 40;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 256;
    int rotary_dim = 64;
    int vocab_size = 248320;
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000000.0;

    // GDN linear attention
    int gdn_num_k_heads = 16;
    int gdn_k_head_dim = 128;
    int gdn_num_v_heads = 32;
    int gdn_v_head_dim = 128;
    int gdn_conv_kernel = 4;

    // QSA sparse attention indexer
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;

    // MoE
    int num_experts = 256;
    int top_k = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;

    // PLE (0-based layer index; ple_layer_ids=[2] => layer 1)
    int ple_layer_idx = 1;
    int ple_embed_dim = 2048;
    int ple_conv_kernel = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int eos_token_id = 248044;

    // MTP
    bool has_mtp = false;
    bool mtp_grouped_2048 = false; // vLLM qwen4_exp single 4*H RMSNorm (+4-5.6 pp MTP acceptance)
    int  mtp_pos_shift = 0;        // vLLM qwen4_exp unshifted RoPE position

    uint64_t had_seed = 101;
    std::vector<bool> is_linear;

    int hc_dim() const { return hc_count * hidden_size; }
    // num_experts == 0 is a dense SwiGLU MLP, held in the shared-expert projections.
    Q4MlpGeometry mlp() const { return {num_experts, top_k, moe_intermediate_size, shared_expert_intermediate_size}; }
    int gdn_k_dim() const { return gdn_num_k_heads * gdn_k_head_dim; }
    int gdn_v_dim() const { return gdn_num_v_heads * gdn_v_head_dim; }
    int gdn_qkv_dim() const { return 2 * gdn_k_dim() + gdn_v_dim(); }
    int gdn_qkvz_dim() const { return gdn_qkv_dim() + gdn_v_dim(); }
    int gdn_ab_dim() const { return 2 * gdn_num_v_heads; }
    int qsa_q_dim() const { return num_heads * head_dim; }
    int qsa_kv_dim() const { return num_kv_heads * head_dim; }
    int qsa_qkvg_dim() const { return 2 * qsa_q_dim() + 2 * qsa_kv_dim(); }
    int idx_q_dim() const { return indexer_n_heads * indexer_head_dim; }
    int idx_qk_dim() const { return (indexer_n_heads + indexer_kv_heads) * indexer_head_dim; }
    int idx_sel_groups() const { return indexer_budget / indexer_compress_ratio; }
    Q4QsaIndexGeometry qsa_index() const { return {indexer_compress_ratio, indexer_budget}; }
};

struct Q4Linear {
    int bits = 16;            // 16 = BF16 [N, K], 4 = XeBit4, 3 = XeBit3, 8 = INT8 (see the two tags below)
    // bits == 8 storage tags, set by the loader and never inferred at launch (Q4MoE carries the same pair):
    //   (0, 0)   runtime row-INT8 VNNI of upload_bf16_rows_as_int8_vnni: q_pack = VNNI [N/16, K/32, 8, 16],
    //            d_row = [N]. Read by the fused VNNI HC kernels and qwen4_i8_gemm_xmx_fast (q4_is_vnni_row_i8).
    //   (128, 0) int8_g128 checkpoint tensor: q_pack = I8 [N, K] row-major, d_row = F32 [N, K/128].
    //   (0, 128) int8_had128 checkpoint tensor: q_pack = I8 [N, K] row-major (FWHT-128 folded), d_row = F32 [N].
    //   Both checkpoint tiers (q4_is_i8_tier) run on the qwen4_i8_tiers kernels; src/qwen4_i8_tiers.hpp owns the contract.
    int group_size = 0;
    int had_block = 0;
    void* bf16_w = nullptr;   // [N, K] BF16 (when bits==16)
    void* q_pack = nullptr;   // [K/8, N] or [3*(K/32), N] int32
    void* u_pack = nullptr;   // [K/64, N] uint16
    void* d_row  = nullptr;   // [N] fp32
    void* s_g32  = nullptr;   // [N/16, K/32, 16] BF16 group-32 scales for runtime int8_g32 VNNI HC weights
    void* bias_corr = nullptr;// [N] fp32 or nullptr
    void* signs = nullptr;    // optional Hadamard signs offset (for TP row-slices!)
    int K = 0;
    int N = 0;
    bool is_exl3 = false;     // Native EXL3 (mul1) super-tiled weights (bits == 0)
    std::vector<Q4Exl3Part> exl3_parts;
};

// Row-wise symmetric INT8 of BF16 rows [N, K] (host), packed VNNI [N/16, K/32, 8, 16] for the
// i8 DPAS kernels: bits = 8, q_pack = VNNI weights, d_row = per-row FP32 scale. N % 16 == 0, K % 32 == 0.
Q4Linear upload_bf16_rows_as_int8_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K);
// Group-32 symmetric INT8 of BF16 rows [N, K] (host), packed VNNI [N/16, K/32, 8, 16] with
// BF16 scales s_g32 [N/16, K/32, 16]: bits = 8, group_size = 32, had_block = 0. N % 16 == 0, K % 32 == 0.
Q4Linear upload_bf16_rows_as_int8_g32_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K);

struct Q4MoE {
    int bits = 4;             // 4 = XeBit4, 3 = XeBit3, 8 = INT8 (group_size 128 / had_block 0 = int8_g128 only)
    int group_size = 0;       // same meaning as Q4Linear::group_size
    int had_block = 0;        // same meaning as Q4Linear::had_block
    void* q_pack = nullptr;
    void* u_pack = nullptr;
    void* d_row  = nullptr;
    void* bias_corr = nullptr;
    void* signs = nullptr;
    int E = 256;
    int K = 0;
    int N = 0;
    bool is_exl3 = false;     // Native EXL3 (mul1) super-tiled routed experts (bits == 0)
    int exl3_bits2 = 0;       // 2 * bits_per_weight in {4,5,6,7,8,10,12}
    void* suh = nullptr;      // [E, K] FP16
    void* svh = nullptr;      // [E, N] FP16
};

// Checkpoint W8A16 INT8 tensor (int8_g128 or int8_had128): served by the qwen4_i8_tiers kernels.
inline bool q4_is_i8_tier(const Q4Linear& l) { return l.bits == 8 && l.s_g32 == nullptr && (l.group_size != 0 || l.had_block != 0); }
inline bool q4_is_i8_tier(const Q4MoE& m)   { return m.bits == 8 && (m.group_size != 0 || m.had_block != 0); }
// Runtime row-INT8 VNNI weights: the only bits == 8 layout the fused VNNI HC kernels and
// qwen4_i8_gemm_xmx_fast read. A checkpoint INT8 tensor must never reach those kernels.
inline bool q4_is_vnni_row_i8(const Q4Linear& l) { return l.bits == 8 && l.group_size == 0 && l.had_block == 0; }
// Runtime group-32 INT8 VNNI HC weights: served exclusively by the w8g32 HC kernels.
inline bool q4_is_vnni_g32_i8(const Q4Linear& l) { return l.bits == 8 && l.group_size == 32 && l.had_block == 0 && l.s_g32 != nullptr; }
inline bool q4_is_vnni_hc_i8(const Q4Linear& l)  { return q4_is_vnni_row_i8(l) || q4_is_vnni_g32_i8(l); }

struct Q4HyperConn {
    void* hc_norm = nullptr;  // [4*H] BF16 (1+w)
    Q4Linear down_proj;       // [4*H -> 256]
    Q4Linear up_proj;         // [256 -> 4*H]
    void* inject_w = nullptr; // [4, 4*H] BF16 (nullptr for final mixer)
};

struct Q4LoraDevProj {
    void* a = nullptr;       // [rank, in_dim] FP32
    void* b = nullptr;       // [out_dim, rank] FP32
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    bool active() const { return rank > 0; }
};

struct Q4LayerWeights {
    bool is_linear = false;
    Q4HyperConn attn_hc;
    Q4HyperConn mlp_hc;

    // PLE (only on layer 1)
    bool has_ple = false;
    void* ple_key_proj = nullptr;   // [4*H, 2048] BF16
    void* ple_val_proj = nullptr;   // [H, 2048] BF16
    void* ple_norm_key = nullptr;   // [4*H] BF16 (1+w)
    void* ple_norm_query = nullptr; // [4*H] BF16 (1+w)
    void* ple_norm_conv = nullptr;  // [4*H] BF16 (1+w)
    void* ple_conv1d_w = nullptr;   // [4*H, 4] BF16
    void* ple_conv_ring = nullptr;  // [32, 4*H] BF16

    // GDN linear attention
    Q4Linear in_proj_qkvz;          // fused [H -> 8192 + 4096]
    void* in_proj_ab_w = nullptr;   // fused [64, H] BF16 (a[0..31], b[32..63])
    Q4Linear gdn_out_proj;          // [4096 -> H]
    void* conv1d_w = nullptr;       // [8192, 4] BF16
    void* A_log = nullptr;          // [32] FP32
    void* dt_bias = nullptr;        // [32] FP32
    void* gdn_norm_w = nullptr;     // [128] BF16 (plain w!)
    void* S_state = nullptr;        // [32, 128, 128] FP32
    void* conv_ring = nullptr;      // [16, 8192] BF16
    void* raw_qkv_save = nullptr;   // [min(max_decode_batch_, 16), 8192] BF16
    void* ab_save = nullptr;        // [min(max_decode_batch_, 16), 64] BF16

    // QSA sparse attention
    Q4Linear qkv_gate_proj;         // fused [H -> 16*512 + 2*256 + 2*256 = 9216]
    Q4Linear attn_o_proj;           // [4096 -> H]
    // Runtime PEFT LoRA (--lora): FP32 A/B on device, rank 0 = inactive. One slot per dense
    // projection enum; applied to the projection output immediately after its base launch.
    std::array<Q4LoraDevProj, qwen4_lora_module_count()> lora{};
    float lora_scale  = 0.0f;       // (lora_alpha / r) * --lora-scale
    void* q_norm = nullptr;         // [256] BF16 (1+w)
    void* k_norm = nullptr;         // [256] BF16 (1+w)
    void* idx_qk_w = nullptr;       // [640, H] BF16
    void* idx_q_ln = nullptr;       // [128] BF16 (1+w)
    void* idx_k_ln = nullptr;       // [128] BF16 (1+w)
    void* k_cache = nullptr;        // [max_seq, 2] rows of q4_kv_row().data bytes (BF16, INT8 or packed INT4)
    void* v_cache = nullptr;
    void* k_scale = nullptr;        // [max_seq, 2] rows of q4_kv_row().scale bytes (INT8 / INT4 / ManifoldKV)
    void* v_scale = nullptr;
    void* k_sink = nullptr;         // [4, Hkv, 256] rotated BF16 attention sinks (ManifoldKV only, 4 KiB)
    void* v_sink = nullptr;
    void* idx_raw_k_ring = nullptr; // [64, 128] BF16
    void* idx_k_pool = nullptr;     // [max_seq/4, 128] BF16

    // MoE + gated shared expert
    void* router_w = nullptr;       // [256, H] BF16
    void* sh_gate_w = nullptr;      // [H] BF16
    Q4Linear sh_gate_up;            // fused [H -> 1024]
    Q4Linear sh_down;               // [512 -> H]
    Q4MoE exp_gate_up;              // [256, H -> 1024]; with EXL3: gate_proj [256, H -> 512]; with MoE cache: [K slots, ...]
    Q4MoE exp_exl3_up;              // Native EXL3 only: up_proj [256, H -> 512]
    Q4MoE exp_down;                 // [256, 512 -> H]; with a MoE cache: [K slots, ...] and E == K
    int moe_cache_idx = -1;         // index into Qwen4Engine::moe_classes_ when this layer's experts are cached, else -1
    int moe_local = 0;              // this layer's index inside that class (the planner's `layer`)
    int moe_layer = -1;             // model layer index (layer 0 marks the start of a forward call)
};


struct Q4SlotState {
    void* ple_conv_ring = nullptr;
    std::vector<void*> S_state;        // [num_layers] (non-null for linear layers)
    std::vector<void*> conv_ring;      // [num_layers]
    std::vector<void*> raw_qkv_save;   // [num_layers]
    std::vector<void*> ab_save;        // [num_layers]
    std::vector<void*> k_cache;        // [num_layers] (non-null for QSA layers)
    std::vector<void*> v_cache;        // [num_layers]
    std::vector<void*> k_scale;        // [num_layers]
    std::vector<void*> v_scale;        // [num_layers]
    std::vector<void*> k_sink;         // [num_layers] (ManifoldKV exact 4-token sinks)
    std::vector<void*> v_sink;         // [num_layers]
    std::vector<void*> idx_raw_k_ring; // [num_layers]
    std::vector<void*> idx_k_pool;     // [num_layers]
    // Per-slot native MTP state (allocated on rank 0 when cfg_.has_mtp so C>1 & interleaved prefill keep MTP!)
    void* mtp_k_cache = nullptr;
    void* mtp_v_cache = nullptr;
    void* mtp_k_scale = nullptr;
    void* mtp_v_scale = nullptr;
    void* mtp_k_sink = nullptr;
    void* mtp_v_sink = nullptr;
    void* mtp_idx_raw_k_ring = nullptr;
    void* mtp_idx_k_pool = nullptr;
    void* mtp_h_save = nullptr;        // [max_decode_batch_, hc_dim] BF16 (128 KiB)
    // Hardware-MMU unified paged KV range IDs (L0Runtime::VmemRange indices; -1 when unpaged/linear)
    std::vector<int> vm_k_cache;
    std::vector<int> vm_v_cache;
    std::vector<int> vm_k_scale;
    std::vector<int> vm_v_scale;
    std::vector<int> vm_idx_k_pool;
    int vm_mtp_k_cache = -1;
    int vm_mtp_v_cache = -1;
    int vm_mtp_k_scale = -1;
    int vm_mtp_v_scale = -1;
    int vm_mtp_idx_k_pool = -1;
    int mapped_kv_tokens = 0;          // guaranteed mapped KV capacity [0..mapped_kv_tokens-1]
    std::vector<int32_t> token_history;
    int mrope_delta = 0;
    Qwen4VisionContext::RotaryTail mrope_tail;
};

enum class Q4TPWork { Start, SendRS, PullRS, HC, SendAG, PullAG, Join };

inline constexpr int q4_tp_tile_row(int M, int r, int t) {
    return r * (M / 2) + t * (M / 4);
}

template<class F>
void q4_tp_hc_schedule(int r, bool direct, bool serial, F emit) {
    using W = Q4TPWork;
    using E = Q4TPEvent;
    const int p = 1 - r;
    emit(W::Start, 0, E{r, 0}, E{}, E{});
    for (int t = 0; t < 2; ++t) {
        emit(W::SendRS, t, E{r, 1 + t}, E{r, 0}, E{p, 0});
        if (!direct) emit(W::PullRS, t, E{r, 3 + t}, E{p, 1 + t}, E{});
        // Serialized BCS makes HC0 wait for both ranks' RS1; because CCS and BCS are
        // separate queues this forward event reference orders the copy engine without a cycle.
        E rs = direct ? E{p, 1 + t} : E{r, 3 + t};
        emit(W::HC, t, E{r, 5 + t}, serial ? E{r, direct ? 2 : 4} : rs,
             serial ? E{p, direct ? 2 : 4} : E{});
    }
    for (int t = 0; t < 2; ++t) {
        emit(W::SendAG, t, E{r, 7 + t}, E{r, serial ? 6 : 5 + t}, serial ? E{p, 6} : E{});
        if (!direct) emit(W::PullAG, t, E{r, 9 + t}, E{p, 7 + t}, E{});
    }
    emit(W::Join, 0, E{}, E{r, direct ? 8 : 10}, E{p, direct ? 8 : 10});
}

class Qwen4TPGroup;
struct Q4TPOverlap;
class Qwen4PPGroup;
class Qwen4DFlash2Drafter;

class Qwen4Engine {
    friend class Qwen4TPGroup;
    friend struct Q4TPOverlap;
    friend class Qwen4PPGroup;
    friend class Qwen4DFlash2Drafter;
public:
    L0Runtime& l0_;
    Qwen4Config cfg_;
    int max_seq_ = 32768;
    int max_batch_ = 1024;
    int max_decode_batch_ = 8;
    // q4_step_decode_rows() of the step being enqueued: a step with M above it runs the prefill kernels. Every step
    // body sets it at entry (prompt chunks: the serial threshold; decode, verify and MTP steps: max_decode_batch_).
    int step_decode_rows_ = 8;
    int max_splits_ = 128;
    bool use_graph_replay_ = true;
    // Partial MoE-cache (moe_slots_ > 0) disables target step replay (host-dependent routing), but commit lists
    // contain no MoE routing: commit_verify / commit_verify_batch may still replay/defer their recorded lists.
    // Set only in init_moe_cache when XE_PARTIAL_COMMIT_GRAPH is on (default 1; 0 opts out) and no other
    // feature disabled graph replay.
    bool partial_commit_graph_ = false;
    bool commit_graph_replay_ok() const { return use_graph_replay_ || partial_commit_graph_; }
    bool use_dpas_m1_ = false;
    bool has_shadow_lm_head_ = false;
    int tp_rank_ = 0;
    int tp_size_ = 1;
    int gdn_hk_local_ = 16;
    int gdn_hv_local_ = 32;
    int qsa_hq_local_ = 16;
    int qsa_hkv_local_ = 2;
    int moe_i_local_ = 512;
    int shared_i_local_ = 512;
    int vocab_start_ = 0;
    int vocab_local_ = 248320;
    bool tp_peer_p2p_ = false;
    // QSA KV storage, per side (--kv-quant). Symmetric layouts keep K and V in one format; the one asymmetric layout
    // is K = INT8 / V = Manifold4b (--kv-quant k8v4, the *_ki8_vmf4 kernels).
    Q4KvLayout kv_layout_{};
    // GDN recurrent S_state storage dtype (XE_GDN_SSTATE, VER-014 canary): FP32 default, opt-in BF16.
    GdnStateDtype gdn_state_dtype_ = GdnStateDtype::F32;
    size_t gdn_sstate_layer_bytes() const {
        return static_cast<size_t>(
            xe2::gdn_sstate_layer_bytes(gdn_state_dtype_, gdn_hv_local_, cfg_.gdn_k_head_dim, cfg_.gdn_v_head_dim));
    }
    Q4KvRow k_row() const { return q4_kv_row(kv_layout_.k_quant, cfg_.head_dim); }
    Q4KvRow v_row() const { return q4_kv_row(kv_layout_.v_quant, cfg_.head_dim); }
    // Scale bytes of one K or V row: equal on both sides for every supported layout (static_assert in qwen4_kv_layout.hpp).
    size_t kv_scale_row() const { return k_row().scale; }
    bool kv_asym() const { return kv_layout_.asymmetric(); }
    bool kv_sym(Q4KvQuant quant) const { return kv_layout_ == Q4KvLayout::symmetric(quant); }
    bool kv_scaled() const { return kv_scale_row() != 0; }
    bool kv_is_manifold() const { return !kv_asym() && q4_kv_is_manifold(kv_layout_.k_quant); }  // symmetric ManifoldKV
    size_t kv_sink_bytes(bool side_has_sink, int kv_heads) const {
        return side_has_sink ? 4ULL * (size_t)kv_heads * (size_t)cfg_.head_dim * sizeof(uint16_t) : 0;
    }
    // Decode-only cold-KV slab prototype (XE_KV_SLAB_TOKENS, default off). Temporary short-context guards
    // keep the full linear KV allocated alongside the packed slab. Per-layer slab device storage uses the
    // packed [layer][slot][2080*Hkv B] layout in qwen4_slab_layout.hpp; the pinned host cold store uses
    // [layer][group][2080*Hkv B]. Decode M=1 uses event-gated recorded graphs: each QSA layer's selector
    // D2H copy signals a host-visible request event, a recorded wait on the ready event gates the slab
    // attention, and the host services LRU/BCS fetches between events; eager host readback remains the
    // fallback when graph replay is disabled (--no-graph / XE_SERVE_PROFILE=1).
    bool slab_enabled_ = false;
    bool slab_long_context_ = false;   // max_seq > 8192: 131K snapshot-handoff mode, no linear device KV allocation
    int  slab_tokens_ = 0;             // parsed XE_KV_SLAB_TOKENS (0 = off)
    int  slab_slots_ = 0;              // slab blocks per QSA layer = slab_tokens_ / 4
    int  slab_num_groups_ = 0;         // cold-store blocks per layer = ceil(max_seq / 4)
    int  slab_block_bytes_ = 0;        // q4_slab_block_bytes(Hkv) = 4160 for Hkv=2
    std::vector<int> slab_qsa_layers_;
    std::vector<int> slab_layer_index_; // [cfg_.num_layers] -> 0..Q-1 QSA order (graph event/tail-slot index), -1 otherwise
    std::vector<void*> slab_dev_;      // [cfg_.num_layers] per-QSA-layer device slab, nullptr otherwise
    std::vector<uint8_t*> slab_cold_;  // [cfg_.num_layers] per-QSA-layer pinned host cold store
    Q4SlabBlockCache slab_cache_;
    Q4SlabStats slab_stats_;
    bool slab_active_ = false;         // slab owns decode KV for [0, slab_valid_tokens_)
    int  slab_valid_tokens_ = 0;
    bool slab_decode_step_ = false;    // current enqueued step is a slab decode step
    int  slab_step_pos_ = -1;          // host position of the current slab decode step (M=1)
    void* d_slab_tail_slot_ = nullptr; // [1] I32 device staging for the eager store kernel
    void* d_slab_sel_slots_ = nullptr; // [1, 513] I32 device args for the slab attention kernel
    void* d_slab_tail_slots_ = nullptr; // [Q] I32 per-QSA-layer tail slots for the recorded graph store kernels
    int* h_slab_tail_slot_ = nullptr;
    int* h_slab_tail_slots_ = nullptr; // pinned [Q]
    int* h_slab_sel_slots_ = nullptr;
    int* h_slab_sel_groups_ = nullptr; // pinned readback of d_idx_sel_ (512 I32)
    ze_event_pool_handle_t slab_event_pool_ = nullptr;
    std::vector<ze_event_handle_t> slab_ev_req_;   // [Q] selector D2H request events
    std::vector<ze_event_handle_t> slab_ev_ready_; // [Q] BCS ready events waited by recorded slab attention
    ze_event_handle_t slab_ev_tail_ready_ = nullptr;
    ze_command_list_handle_t slab_bcs_cl_ = nullptr; // engine-owned BCS immediate list refreshed at activation
    bool slab_recording_ = false;      // enqueue_step_body is recording a slab M=1 graph (no cache/BCS side effects)
    bool slab_graph_poisoned_ = false; // event-gated replay failed/timed out; fail closed until process restart
    int  slab_graph_records_ = 0;      // event-gated M=1 graph lists recorded (should stay 1-2 per engine)
    uint8_t* h_slab_lin_k_ = nullptr;  // pinned linear-KV staging for spill/export
    uint8_t* h_slab_lin_v_ = nullptr;
    float* h_slab_lin_ks_ = nullptr;
    float* h_slab_lin_vs_ = nullptr;
    uint8_t* h_slab_verify_ = nullptr; // pinned byte-exact fetch verification block
    size_t slab_pinned_bytes_ = 0;
    size_t slab_device_bytes_ = 0;
    ze_kernel_handle_t k_qkv_gate_rope_i8_v2_slab_ = nullptr;
    ze_kernel_handle_t k_qsa_sparse_s1_i8_slab_ = nullptr;
    void slab_validate_config();
    void slab_alloc();
    void slab_reset_working_state();
    void slab_ensure_copy_engine();
    void slab_refresh_bcs_list();
    void slab_activate_from_full_kv(int valid_tokens);
    void slab_activate_from_snapshot(const Q4RankSnapshot& snap);
    void slab_export_to_linear();
    int slab_prepare_tail(int layer_id);
    void slab_enqueue_copy_ops(int layer_id, const std::vector<Q4SlabCopyOp>& ops, ze_event_handle_t final_signal = nullptr);
    std::vector<int> slab_map_selected_and_copy(int layer_id, const int* sel_groups, int tail_slot);
    ze_command_list_handle_t get_or_record_slab_m1_graph(int bucket, bool compute_topk);
    void slab_run_recorded_m1_graph(ze_command_list_handle_t cl, int pos, bool topk);
    size_t mid_slots_ = 0;             // capacity of d_mid_o_ / d_mid_ml_ in (row, head, split) slots
    bool kv_unified_ = false;          // Hardware-MMU unified paged KV pool (--kv-unified, RFC #25)
    size_t kv_pool_bytes_ = 0;         // Explicit physical KV pool budget in bytes (0 = auto from free VRAM)
    std::vector<KvRangeShape> kv_slot_shapes_; // one slot's pooled ranges on this rank, in slot_kv_range_ids order
    std::vector<int> slot_kv_range_ids(const Q4SlotState& st) const;
    std::function<bool()> kv_evict_idle_cb_; // Optional scheduler callback to evict an LRU idle slot when pool is full
    // Slot-0 unified VMEM range handles populated during alloc_scratch_and_kv() and moved into slots_[0].
    std::vector<int> slot0_vm_k_;
    std::vector<int> slot0_vm_v_;
    std::vector<int> slot0_vm_ks_;
    std::vector<int> slot0_vm_vs_;
    std::vector<int> slot0_vm_pool_;
    int slot0_vm_mtp_k_ = -1;
    int slot0_vm_mtp_v_ = -1;
    int slot0_vm_mtp_ks_ = -1;
    int slot0_vm_mtp_vs_ = -1;
    int slot0_vm_mtp_pool_ = -1;
    void* slot0_mtp_h_save_ = nullptr;

    // Host-resident embeddings (saves 1.02 GiB VRAM!) + Host-resident N-gram PLE table
    std::vector<uint16_t> h_embed_tokens_; // [vocab_size, 2048] BF16
    Qwen4NgramTable ngram_table_;
    std::vector<int32_t> token_history_;   // committed + active tokens for O(1) N-gram hashing

    // OpenCL Modules & Kernels
    ze_module_handle_t mod_ops_ = nullptr;
    ze_module_handle_t mod_gdn_ = nullptr;
    ze_module_handle_t mod_q4_  = nullptr;
    ze_module_handle_t mod_q4_128_  = nullptr;
    ze_module_handle_t mod_dg2_sg8_ = nullptr;
    ze_module_handle_t mod_q4m_ = nullptr;
    ze_module_handle_t mod_q4m128_ = nullptr;
    ze_module_handle_t mod_dpas_ = nullptr;
    ze_module_handle_t mod_dec_  = nullptr;
    ze_module_handle_t mod_x3_   = nullptr;
    ze_module_handle_t mod_x3_128_ = nullptr;
    ze_module_handle_t mod_vis_ = nullptr;

    // Packed INT4 KV cache (qwen4_kv_int4.cl), loaded only for --kv-quant int4.
    // Store and decode kernels come from the 128-GRF build, the XMX prefill from the 256-GRF build.
    ze_module_handle_t mod_kv_i4_     = nullptr;
    ze_module_handle_t mod_kv_i4_128_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_i4_  = nullptr;
    ze_kernel_handle_t k_qkv_gate_mrope_i4_ = nullptr;
    ze_kernel_handle_t k_attn_dec_s1_i4_    = nullptr;
    ze_kernel_handle_t k_qsa_sparse_s1_i4_  = nullptr;
    ze_kernel_handle_t k_qsa_xmx_pre_v2_i4_ = nullptr;

    // ManifoldKV cache (qwen4_kv_manifold.cl), loaded only for --kv-quant manifold_{2,3,4,5}b.
    ze_module_handle_t mod_kv_mf_     = nullptr;
    ze_module_handle_t mod_kv_mf_128_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_mf_  = nullptr;
    ze_kernel_handle_t k_qkv_gate_mrope_mf_ = nullptr;
    ze_kernel_handle_t k_attn_dec_s1_mf_    = nullptr;
    ze_kernel_handle_t k_qsa_sparse_s1_mf_  = nullptr;
    ze_kernel_handle_t k_qsa_xmx_pre_v2_mf_ = nullptr;
    // Asymmetric K = INT8 / V = Manifold4b (qwen4_kv_manifold / qwen4_kv_manifold_decode128), loaded only for --kv-quant k8v4.
    ze_kernel_handle_t k_qkv_gate_rope_asym_  = nullptr;
    ze_kernel_handle_t k_attn_dec_s1_asym_    = nullptr;
    ze_kernel_handle_t k_qsa_sparse_s1_asym_  = nullptr;
    ze_kernel_handle_t k_qsa_xmx_pre_v2_asym_ = nullptr;
    // gqa = 12 single-pass variant (24 subgroups); nullptr with XE_QSA_G12_SINGLE_PASS=0.
    ze_kernel_handle_t k_qsa_xmx_pre_v2_asym_g12_ = nullptr;
    bool k8v4_xmx_prefill_ = true;

    // W8A16 INT8 tiers (qwen4_i8_tiers.cl). Both modules load lazily, only when a checkpoint actually
    // ships an i8_weight tensor (load_i8_tier_kernels): XeBit3 / XeBit3.6m / XeBit4 never pay for them.
    // Decode kernels come from the 128-GRF build, prefill GEMMs from the 256-GRF build.
    ze_module_handle_t mod_i8_tiers_    = nullptr;
    ze_module_handle_t mod_i8_tiers128_ = nullptr;
    ze_kernel_handle_t k_i8_g128_dec_ = nullptr;   // qwen4_i8_g128_decode: int8_g128 dense, M = 1..16 (VNNI)
    ze_kernel_handle_t k_i8_row_dec_  = nullptr;   // qwen4_i8_row_decode:  int8_had128 dense, M = 1..16 (VNNI)
    ze_kernel_handle_t k_i8_row_dec_nosplit_ = nullptr; // qwen4_i8_row_decode_nosplit: N >= 4096, 0-SLM 0-barrier (128-GRF)
    ze_kernel_handle_t k_i8_row_dec_pf_      = nullptr; // qwen4_i8_row_decode_pf: every N, pipelined KS-split + L1 prefetch (128-GRF)
    ze_kernel_handle_t k_i8_g128_pre_ = nullptr;   // qwen4_i8_g128_prefill: int8_g128 dense, M > 16 (VNNI)
    ze_kernel_handle_t k_i8_row_pre_  = nullptr;   // qwen4_i8_row_prefill:  int8_had128 dense, M > 16 (VNNI)
    ze_kernel_handle_t k_i8_row_w8a8_pre_ = nullptr; // qwen4_i8_row_w8a8_prefill: W8A8 INT8 DPAS (314 TOPS)
    ze_kernel_handle_t k_actq8_rows_      = nullptr; // qwen4_actq8_rows: per-row BF16 -> INT8+scale
    ze_kernel_handle_t k_i8_moe_dec_  = nullptr;   // qwen4_i8_moe_decode:  routed experts, M = 1..8 (VNNI)
    ze_kernel_handle_t k_i8_moe_pre_  = nullptr;   // qwen4_i8_moe_prefill: routed experts, M > 8 (VNNI)
    ze_kernel_handle_t k_i8_moe_pre_t128_ = nullptr; // qwen4_i8_moe_prefill_tile128 (zero-A_slm, 0-barrier)
    ze_kernel_handle_t k_i8_silu_had_ = nullptr;   // qwen4_i8_silu_mul_had128: fused shared silu_mul + FWHT128
    ze_kernel_handle_t k_i8_silu_had_actq8_ = nullptr; // qwen4_i8_silu_mul_had128_actq8: + per-row INT8 actq8
    ze_kernel_handle_t k_silu_mul_fwht128_actq_ = nullptr; // qwen4_silu_mul_fwht128_actq: W4/W3 exact FP32-FWHT actq8
    ze_kernel_handle_t k_i8_silu_had_row_dec_ = nullptr; // qwen4_i8_silu_had128_row_decode: fused silu+had128+sh_down
    ze_kernel_handle_t k_i8_lmh_row_  = nullptr;   // qwen4_i8_lm_head_row_w8a16: lossless BF16-act per-row VNNI lm_head
    ze_kernel_handle_t k_hc_down_w8a16_dec_sk_ = nullptr; // qwen4_hc_down_w8a16_dec_sk (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8a16_dec_f_    = nullptr; // qwen4_hc_up_w8a16_dec_f (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_down_w8a16_dec_sk4_ = nullptr; // qwen4_hc_down_w8a16_dec_sk4 (zero-atomic Split-K4, 4 KiB SLM)
    ze_kernel_handle_t k_hc_down_sk4_reduce_    = nullptr; // qwen4_hc_down_sk4_reduce (M=2..8 exact FP32 SiLU -> Y_lr)
    ze_kernel_handle_t k_hc_up_w8a16_dec_fast_  = nullptr; // qwen4_hc_up_w8a16_dec_fast (2N x 4S, direct L1 Y_lr, 0 A_slm)
    ze_kernel_handle_t k_hc_up_w8a16_dec_fast_sk4_m1_ = nullptr; // qwen4_hc_up_w8a16_dec_fast_sk4_m1 (fused SK4 reduce + up for M=1)
    ze_kernel_handle_t k_hc_up_w8a16_dec_fast_sk4_m8_ = nullptr; // qwen4_hc_up_w8a16_dec_fast_sk4_m8 (fused SK4 reduce + up for M=2..8)
    ze_kernel_handle_t k_hc_down_w8a16_dec_sk4_m16_   = nullptr; // qwen4_hc_down_w8a16_dec_sk4_m16 (single-pass M=9..16 Split-K4)
    ze_kernel_handle_t k_hc_up_w8a16_dec_fast_sk4_m16_ = nullptr; // qwen4_hc_up_w8a16_dec_fast_sk4_m16 (single-pass M=9..16 fused SK4 reduce + up)
    ze_kernel_handle_t k_hc_down_w8a16_dec_sk8_ = nullptr; // qwen4_hc_down_w8a16_dec_sk8 (zero-atomic Split-K8)
    ze_kernel_handle_t k_hc_up_w8a16_dec_f_sk8_m1_ = nullptr; // qwen4_hc_up_w8a16_dec_f_sk8_m1 (fused L2 reduce + up)
    ze_kernel_handle_t k_hc_down_sk8_reduce_    = nullptr; // qwen4_hc_down_sk8_reduce (tiny M=2..8 reduce -> Y_lr)
    ze_kernel_handle_t k_hc_down_w8a16_pre_    = nullptr; // qwen4_hc_down_w8a16_pre (256-GRF, 0-spill)
    ze_kernel_handle_t k_hc_down_w8a16_pre_v2_ = nullptr; // qwen4_hc_down_w8a16_pre_v2 (256-GRF, 128N x 32M flat-2D, 0-spill)
    ze_kernel_handle_t k_hc_down_w8a16_pre_n64_= nullptr; // qwen4_hc_down_w8a16_pre_n64 (128-GRF, 64N x 32M flat-2D, 0-spill, N=320)
    ze_kernel_handle_t k_hc_down_w8a16_pre_s16_= nullptr; // qwen4_hc_down_w8a16_pre_s16 (128-GRF, bit-exact small-M 8Mx16N)
    ze_kernel_handle_t k_hc_up_w8a16_pre_      = nullptr; // qwen4_hc_up_w8a16_pre (256-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8a16_pre_v2_   = nullptr; // qwen4_hc_up_w8a16_pre_v2 (128-GRF, 16-SG parallel-stream, 0-spill)
    ze_kernel_handle_t k_hc_up_w8a16_pre_v3_   = nullptr; // qwen4_hc_up_w8a16_pre_v3 (128-GRF, flat-2D + dedup prefetch, 0-spill)
    ze_kernel_handle_t k_hc_norm_q8_pre_       = nullptr; // qwen4_hc_norm_actq8_pre (opt-in XE_HC_W8A8 prefill HC)
    ze_kernel_handle_t k_hc_down_w8a8_pre_     = nullptr; // qwen4_hc_down_w8a8_pre (opt-in XE_HC_W8A8 prefill HC)
    ze_kernel_handle_t k_hc_up_w8a8_pre_       = nullptr; // qwen4_hc_up_w8a8_pre (opt-in XE_HC_W8A8 prefill HC)
    ze_kernel_handle_t k_hc_down_w8g32_dec_sk4_      = nullptr; // qwen4_hc_down_w8g32_dec_sk4 (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_down_w8g32_dec_sk4_m16_  = nullptr; // qwen4_hc_down_w8g32_dec_sk4_m16 (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8g32_dec_fast_sk4_m1_  = nullptr; // qwen4_hc_up_w8g32_dec_fast_sk4_m1 (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8g32_dec_fast_sk4_m8_  = nullptr; // qwen4_hc_up_w8g32_dec_fast_sk4_m8 (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8g32_dec_fast_sk4_m16_ = nullptr; // qwen4_hc_up_w8g32_dec_fast_sk4_m16 (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_down_w8g32_pre_s16_      = nullptr; // qwen4_hc_down_w8g32_pre_s16 (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_down_w8g32_pre_m32n32_   = nullptr; // T14 DG2 HC down 32x32 M/N-reuse (256-GRF)
    ze_kernel_handle_t k_hc_down_w8g32_pre_m32n32_v2_ = nullptr; // T15 DG2 HC down 32x32 Local=256 128-GRF
    ze_kernel_handle_t k_hc_comb_norm_inj_inv_       = nullptr; // T13 DG2 SG8 HC combine with inv_o output (XE_HC_TRAFFIC)
    ze_kernel_handle_t k_hc_down_w8g32_pre_s16_xn_   = nullptr; // T13 DG2 SG8 HC down recomputing Xn (XE_HC_TRAFFIC)
    ze_kernel_handle_t k_hc_up_w8g32_pre_v3_xn_      = nullptr; // T13 DG2 SG8 HC up recomputing Xn (XE_HC_TRAFFIC)
    ze_kernel_handle_t k_hc_down_w8g32_pre_n64_      = nullptr; // qwen4_hc_down_w8g32_pre_n64 (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8g32_pre_v3_         = nullptr; // qwen4_hc_up_w8g32_pre_v3 (128-GRF, 0-spill)
    ze_kernel_handle_t k_hc_up_w8g32_pre_v3_m16_     = nullptr; // T15 DG2 HC up 16-row tile (128-GRF)
    ze_kernel_handle_t k_hc_down_w8g32_pre_m64_n64_  = nullptr; // qwen4_hc_down_w8g32_pre_m64_n64 (256-GRF, 0-spill, bit-exact 64M)
    ze_kernel_handle_t k_hc_down_w8g32_pre_m32_n256_ = nullptr; // qwen4_hc_down_w8g32_pre_m32_n256 (256-GRF, 0-spill, SK=2 32Mx256N)
    ze_kernel_handle_t k_hc_up_w8g32_pre_m64_        = nullptr; // qwen4_hc_up_w8g32_pre_m64 (256-GRF, 0-spill, bit-exact 64M)
    ze_kernel_handle_t k_hc_up_w8g32_pre_v3_m64_     = nullptr; // T14 DG2 HC up 64-row M-reuse (256-GRF)
    bool has_hc_g32_kernels() const {
        return k_hc_down_w8g32_dec_sk4_ != nullptr && k_hc_down_w8g32_dec_sk4_m16_ != nullptr &&
               k_hc_up_w8g32_dec_fast_sk4_m1_ != nullptr && k_hc_up_w8g32_dec_fast_sk4_m8_ != nullptr &&
               k_hc_up_w8g32_dec_fast_sk4_m16_ != nullptr && k_hc_down_w8g32_pre_s16_ != nullptr &&
               k_hc_down_w8g32_pre_n64_ != nullptr && k_hc_up_w8g32_pre_v3_ != nullptr;
    }
    bool use_hc_w8a8_pre_ = false;   // XE_HC_W8A8=1: INT8-activation prefill HC (lossy, off by default)
    bool use_w8a16_hc_ = true;
    bool use_hc_g32_   = false;      // runtime int8_g32 HC (default on when w8g32 kernels are loaded; XE_HC_G32=0 disables)
    bool no_hc_sk4_m8_ = false;  // XE_NO_HC_SK4_M8=1: M = 2..8 HC uses sk4_reduce + hc_up_w8a16_dec_fast
    bool no_m16_single_pass_ = false; // XE_NO_M16_SINGLE_PASS=1: M = 9..16 verify falls back to 2x8-row slice loop
    int  i8_dec_ks_    = 8;      // qwen4_i8_row_decode_pf K-splits for N < 4096 (XE_I8_DEC_KS); 0 = legacy kernels (XE_NO_I8_DEC_PF=1)
    int  i8_dec_pfd_   = 4;      // qwen4_i8_row_decode_pf L1 prefetch depth in 64-K steps (XE_I8_DEC_PFD, 0 = off)
    std::string kernel_dir_;
    bool i8_tiers_needed_ = false;    // a loaded tensor is a checkpoint INT8 tier
    bool i8_tiers_loaded_ = false;
    bool has_i8_had128_ = false;      // at least one int8_had128 tensor: prefill needs d_i8_x_rot_

    // Native EXL3 (mul1) modules & kernels (kernels/qwen4_exl3.cl). Loaded lazily ONLY when is_exl3_ is true:
    // zero overhead on XeBit / INT8 checkpoints. Every loaded kernel is verified 0-spill via zeKernelGetProperties.
    bool is_exl3_ = false;
    bool exl3_loaded_ = false;
    bool exl3_dense_i8_ = true;
    int  exl3_moe_pre_tile_ = 0; // 0 = auto, 32 = force 32M (128-GRF), 128 = force 128M (256-GRF)
    Exl3PrefillDtype exl3_prefill_dtype_ = Exl3PrefillDtype::Auto;
    ze_module_handle_t mod_exl3_     = nullptr; // 256-GRF prefill GEMMs
    ze_module_handle_t mod_exl3_128_ = nullptr; // 128-GRF prep/glue + decode/verify + 32M MoE prefill
    ze_kernel_handle_t k_exl3_in_f16_        = nullptr;
    ze_kernel_handle_t k_exl3_in_i8_         = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_f16_        = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_f16_     = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_pos_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_pos_i8_  = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_tok_i8_  = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_i8_         = nullptr;
    ze_kernel_handle_t k_exl3_moe_silu_f16_  = nullptr;
    ze_kernel_handle_t k_exl3_moe_silu_i8_   = nullptr;
    ze_kernel_handle_t k_exl3_moe_red_       = nullptr;
    std::array<ze_kernel_handle_t, 9> k_exl3_dense_dec_{};     // b4..b16 (128-GRF)
    Exl3DecSk exl3_sk_;   // Split-K dense decode for narrow-N projections (src/exl3_dense_dec_sk.hpp)
    std::array<ze_kernel_handle_t, 9> k_exl3_lmhead_dec_{};    // b8,b10,b12,b16 (128-GRF)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_dec_{};       // b4..b12 (128-GRF, grouped M=1..16 + dual gate/up)
    std::array<ze_kernel_handle_t, 9> k_exl3_dense_pre_i8_{};  // b4..b10 (256-GRF)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_i8_{};    // b4..b10 (256-GRF)
    std::array<ze_kernel_handle_t, 9> k_exl3_dense_pre_f16_{}; // b4..b16 (256-GRF)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_f16_{};   // b4..b12 (256-GRF, 128M tile)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre32_f16_{}; // b4..b12 (128-GRF, 32M tile)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_raw_t128_{};      // b4..b12 (256-GRF, 128Mx128N pure)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_raw_t256_{};      // b4..b12 (256-GRF, 128Mx256N pure gate/down)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_raw_t256_silu_{}; // b4..b12 (256-GRF, 128Mx256N fused up+SiLU)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_i8u8_t256_{};             // b4..b10 (256-GRF, 128Mx256N i8xu8 gate/down)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_i8u8_t256_silu_{};        // b4..b10 (256-GRF, 128Mx256N i8xu8 fused up+SiLU -> FP16)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_i8u8_t256_silu_row_{};    // b4..b10 (256-GRF, 128Mx256N i8xu8 fused up+SiLU -> per-row INT8, I=256)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_i8u8_t512_{};             // b4..b10 (256-GRF, 128Mx512N i8xu8 gate, reads A_gate 1x)
    std::array<ze_kernel_handle_t, 9> k_exl3_moe_pre_i8u8_t512_silu_row_{};    // b4..b10 (256-GRF, 128Mx512N i8xu8 fused up+SiLU -> per-row INT8, I=512)
    Q4Linear lm_head_exl3_;
    void* d_exl3_a_f16_    = nullptr; // [max(M*max_lin_k, P_max*max(H,I_moe), 2*P_dec*H)] FP16
    size_t exl3_a_f16_elems_ = 0;
    void* d_exl3_sx_       = nullptr; // [max((max_lin_k/128)*M, (max(H,I_moe)/128)*P_max)] FP32
    void* d_exl3_xhat_     = nullptr; // [max(M, P_max)] FP32
    void* d_exl3_part_out_ = nullptr; // [M, max_part_n] BF16 for multi-part EXL3 dense M>1 (if any)
    Exl3Config exl3_cfg_;             // held across load -> init_moe_cache when --moe-cache-slots is enabled, then cleared
    int exl3_pack_init_fd_ = -1;      // temporary read fd into XEPK v1 backing file during init_moe_cache() only
    std::vector<Exl3PackLayerDesc> exl3_pack_init_layers_;
    std::vector<std::array<size_t, kExl3MoeTensorsPerLayer>> exl3_pack_init_sub_off_;

    // Kernels from qwen4_ops.cl
    ze_kernel_handle_t k_embed_rep4_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_ = nullptr;
    ze_kernel_handle_t k_hc_comb_only_ = nullptr;
    ze_kernel_handle_t k_hc_silu_inj_ = nullptr;
    ze_kernel_handle_t k_hc_up_mix_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_inj_ = nullptr;
    ze_kernel_handle_t k_hc_down_silu_inj_ = nullptr;
    ze_kernel_handle_t k_hc_up_mix_fused_  = nullptr;
    ze_kernel_handle_t k_i8_gemm_fast_        = nullptr;
    ze_kernel_handle_t k_idx_score_xmx_       = nullptr;
    ze_kernel_handle_t k_idx_score_xmx_nb4_   = nullptr; // prefill variant, 32 groups per subgroup; nullptr with XE_QSA_IDX_SCORE_NB4=0
    ze_kernel_handle_t k_idx_kpool_pack_      = nullptr; // T13 DG2 indexer K_pool 8x8 transpose (XE_IDX_KPACK=1)
    ze_kernel_handle_t k_idx_score_xmx_nb4_pk_= nullptr; // T13 DG2 indexer score from packed K_pool
    ze_kernel_handle_t k_idx_score_exact_     = nullptr; // DG2 SG8 SIMT bit-exact decode indexer score
    ze_kernel_handle_t k_hc_comb_norm_q8_inj_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_q8_inj_ar_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_q8_inj_ar_host_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_inj_ar_host_ = nullptr;
    ze_kernel_handle_t k_gdn_conv_pre_        = nullptr;
    ze_kernel_handle_t k_gdn_conv_commit_     = nullptr;
    ze_kernel_handle_t k_hc_lr_actq8_         = nullptr;
    ze_kernel_handle_t k_hc_down_vnni_pre_    = nullptr;
    ze_kernel_handle_t k_hc_up_vnni_pre_      = nullptr;
    ze_kernel_handle_t k_hc_down_vnni_dec_    = nullptr;
    ze_kernel_handle_t k_hc_up_vnni_dec_      = nullptr;
    // XE_HC_FAST=1: split-K hc_down + early-load hc_up that also writes the FWHT-128 of its output for
    // the next XeBit4 consumer. XE_ATTN_PF=1: decode attention with a K/V prefetch ring.
    // XE_TOPK_FAST=1: per-lane top-5 chunk scan with an exact witness check. XE_ATTN_PF and XE_TOPK_FAST default on (=0 disables); XE_HC_FAST defaults off.
    bool hc_fast_     = false;
    bool hc_rot_fuse_ = true;
    bool attn_pf_     = true;
    bool topk_fast_   = true;
    ze_kernel_handle_t k_hc_down_vnni_dec_sk_ = nullptr;
    ze_kernel_handle_t k_hc_up_vnni_dec_f_    = nullptr;
    ze_kernel_handle_t k_topk64_s1_fast_      = nullptr;
    ze_kernel_handle_t k_topk64_s2_fast_      = nullptr;
    ze_kernel_handle_t k_lm_head_actq8_       = nullptr;
    ze_kernel_handle_t k_lm_head_i8_vnni_     = nullptr;
    // DG2 T6 SG8 native kernels (loaded only on acm_g10; Xe2 uses the SG16 kernels above).
    ze_kernel_handle_t k_lm_head_i8_vnni_sg8_ = nullptr; // qwen4_lm_head_i8_vnni_dpas_sg8
    ze_kernel_handle_t k_bf16_pack_sg8_       = nullptr; // qwen4_bf16_pack_sg8
    ze_kernel_handle_t k_bf16_gemm_sg8_t32_   = nullptr; // qwen4_bf16_gemm_sg8_t32
    ze_kernel_handle_t k_bf16_gemm_sg8_t64_   = nullptr; // qwen4_bf16_gemm_sg8_t64
    ze_kernel_handle_t k_bf16_gemm_sg8_t8_    = nullptr; // T14 narrow-N 8-row tile
    ze_kernel_handle_t k_bf16_gemm_sg8_m64n64_ = nullptr; // T14 BF16 M/N-reuse 64x64 tile
    ze_kernel_handle_t k_lm_head_bf16_xmx_sg8_= nullptr; // lm_head_bf16_xmx_f32_sg8
    ze_kernel_handle_t k_actq_i8_pack_sg8_    = nullptr; // qwen4_actq_i8_pack_sg8
    ze_kernel_handle_t k_dense_x4_i8_sg8_t8_  = nullptr; // qwen4_dense_x4_i8_sg8_t8
    ze_kernel_handle_t k_dense_x4_i8_sg8_t16_ = nullptr; // qwen4_dense_x4_i8_sg8_t16
    ze_kernel_handle_t k_dense_x4_i8_sg8_t32_ = nullptr; // qwen4_dense_x4_i8_sg8_t32
    ze_kernel_handle_t k_dense_x4_i8_sg8_m32n128_ = nullptr; // T14 DG2 M/N-reuse 32x128 tile
    ze_kernel_handle_t k_dense_x4_i8_sg8_m32n256_ = nullptr; // T14 DG2 M/N-reuse 32x256 tile
    ze_kernel_handle_t k_dense_x4_i8_sg8_m64n128_ = nullptr; // T14 DG2 64x128 M-reuse tile
    ze_kernel_handle_t k_dense_x4_i8_sg8_m64n128_v2_ = nullptr; // T15 DG2 64x128 16-SG8 128-GRF tile
    bool t6_dg2_ = false;
    ze_kernel_handle_t k_qsa_xmx_pre_v2_      = nullptr;
    ze_kernel_handle_t k_qsa_xmx_pre_v2_g12_  = nullptr;
    ze_kernel_handle_t k_qsa_xmx_pre_v2_i8_   = nullptr;
    ze_kernel_handle_t k_qsa_xmx_pre_v2_i8_qh_ = nullptr; // T13 DG2 hoisted-Q variant (default ON; XE_QSA_QHOIST=0 disables)
    ze_kernel_handle_t k_qsa_xmx_pre_v2_i8_g12_ = nullptr;
    ze_kernel_handle_t k_gdn_wy_prep_         = nullptr;
    ze_kernel_handle_t k_gdn_conv_wy_prep_    = nullptr;
    ze_kernel_handle_t k_gdn_wy_recur_        = nullptr;
    ze_kernel_handle_t k_gdn_wy_recur_v2_     = nullptr;
    ze_kernel_handle_t k_fwht128_bf16_        = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_prerot_    = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_red_       = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_sh_    = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_sh_    = nullptr;
    ze_kernel_handle_t k_moe_group_m8_    = nullptr;
    ze_kernel_handle_t k_moe_group_m16_   = nullptr;
    ze_kernel_handle_t k_moe_group_m32_   = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_grp_   = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_grp_   = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_grp_routed_ = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_bf16_xmx_grp_ = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_bf16_xmx_grp_ = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_bf16_xmx_grp_m16_ = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_bf16_xmx_grp_m16_ = nullptr;
    bool moe_grp_verify_ = true;  // XE_MOE_GRP_VERIFY=0: M = 2..8 steps keep the per-pair _sh kernels
    int  moe_bf16_xmx_   = 1;     // XE_MOE_BF16_XMX: 0=off, 1=M=2..8, 2=M=1..8 native BF16 XMX grouped MoE
    ze_kernel_handle_t k_moe_x3_gu_prerot_    = nullptr;
    ze_kernel_handle_t k_moe_x3_dn_red_       = nullptr;
    ze_kernel_handle_t k_moe_x3_gu_fast_      = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_fast_      = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_fast_      = nullptr;
    ze_kernel_handle_t k_moe_x3_dn_fast_      = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_fast_m2_             = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_bf16_xmx_grp_routed_ = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_bf16_xmx_grp_routed_ = nullptr;
    ze_kernel_handle_t k_moe_x3_gu_bf16_xmx_grp_routed_ = nullptr;
    ze_kernel_handle_t k_moe_x3_dn_bf16_xmx_grp_routed_ = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_bf16_xmx_grp_routed_m16_ = nullptr;
    ze_kernel_handle_t k_moe_x4_dn_bf16_xmx_grp_routed_m16_ = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_had128_fast_         = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_had128_bf16_xmx_grp_routed_ = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_had128_sh_           = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_had128_bf16_xmx_grp_ = nullptr;
    bool moe_dec_fast_ = true; // XE_NO_MOE_DEC_FAST=1 disables Wave-5 128-GRF DPAS MoE decode/verify kernels
    ze_kernel_handle_t k_x4_dec_prerot_[9]    = {};
    ze_kernel_handle_t k_x4_dec_prerot_s16_[9] = {};
    ze_kernel_handle_t k_x4_dec_prerot_s8_[9]  = {};
    ze_kernel_handle_t k_bf16_gemv_s8_[9]      = {};
    ze_kernel_handle_t k_bf16_gemv_s16_[9]     = {};
    // Largest M routed through the per-row M-invariant decode kernels above (and the serial GDN step).
    // 8 (default): M=1..8 verify rows are bit-identical to M=1 serial steps. XE_VERIFY_MINV=0 -> 4 (v0.3.1 routing).
    int minv_m_max_ = 8;
    bool ple_fast_gemv_ = true;  // XE_PLE_FAST_GEMV (default 1): see launch_ple_linear
    bool use_xmx_dense_ = true; // XE_QWEN4_XMX_DENSE (default 1; =0 disables): native BF16 XMX DPAS on pre-rotated XeBit4 dense projections (M=1..16)
    ze_kernel_handle_t k_x4_bf16_dpas_m1_sk16_  = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m1_sk4_   = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m4_sk16_  = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m4_sk4_   = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m8_sk16_  = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m8_sk4_   = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m16_sk16_ = nullptr;
    ze_kernel_handle_t k_x4_bf16_dpas_m16_sk4_  = nullptr;
    ze_kernel_handle_t k_moe_w4a8_tile64_     = nullptr;
    ze_kernel_handle_t k_moe_w3a8_tile64_     = nullptr;
    ze_kernel_handle_t k_moe_w3a8_tile128_    = nullptr;
    // T13 DG2 SG8 W3A8 tile kernels with 32-row weight-unpack reuse.
    // Default ON on DG2; XE_MOE_TILE_R32=0 selects the legacy 8-row kernel.
    ze_kernel_handle_t k_moe_w3a8_tile64_r32_  = nullptr;
    ze_kernel_handle_t k_moe_w3a8_tile128_r32_ = nullptr;
    ze_kernel_handle_t k_moe_w3a8_tile128_r32_pk_ = nullptr; // T15 packed-A down r32
    ze_kernel_handle_t k_moe_pack_a8_pk_          = nullptr; // T15 MoE A tile packer
    // Track 2: qwen4_moe_w4a8_gu_silu_had128_actq8[_i128|_i256|_i384] in slot I / 128 - 1 (I = 128..512).
    ze_kernel_handle_t k_moe_w4a8_gu_silu_[4]    = {nullptr, nullptr, nullptr, nullptr};
    ze_kernel_handle_t k_moe_w4a8_gu_silu_v3_[4] = {nullptr, nullptr, nullptr, nullptr};
    // Wave 5B: fused XeBit3 gate_up + SiLU*up + FWHT-128 + INT8 actq8 for I in {512, 640}.
    ze_kernel_handle_t k_moe_w3a8_gu_silu_i512_  = nullptr;
    ze_kernel_handle_t k_moe_w3a8_gu_silu_i512_pk_ = nullptr; // T15 packed-A fused GU i512
    ze_kernel_handle_t k_moe_w3a8_gu_silu_i640_  = nullptr;
    // T7 DG2 SG8 XeBit3 long-M row-set MoE kernels (module qwen4_dg2_sg8, acm_g10 only).
    ze_kernel_handle_t k_moe_rs_route_          = nullptr;
    ze_kernel_handle_t k_moe_rs_quant_          = nullptr;
    ze_kernel_handle_t k_moe_rs_silu_quant_     = nullptr;
    ze_kernel_handle_t k_moe_rs_pack_           = nullptr;
    ze_kernel_handle_t k_moe_rs_gemm_           = nullptr;
    ze_kernel_handle_t k_moe_w4a8_tile256_    = nullptr;
    ze_kernel_handle_t k_moe_gather_i8_       = nullptr;
    ze_kernel_handle_t k_moe_gather_i8_tok_   = nullptr;   // qwen4_moe_gather_i8_tok (token-major, via InvPerm)
    ze_kernel_handle_t k_moe_silu_actq8_      = nullptr;
    ze_kernel_handle_t k_moe_x4_gu_silu_      = nullptr;
    ze_kernel_handle_t k_moe_x3_gu_silu_      = nullptr;
    ze_kernel_handle_t k_tp_ar_small_         = nullptr;
    ze_kernel_handle_t k_tp_ar_small_rows_    = nullptr; // qwen4_tp_ar_small_rows_bf16: P2P decode AR, 1 WG per row
    ze_kernel_handle_t k_tp_ar_scatter_       = nullptr;
    ze_kernel_handle_t k_tp_barrier_          = nullptr;
    ze_kernel_handle_t k_tp_ar_reduce_        = nullptr;
    ze_kernel_handle_t k_tp_rs_scatter_       = nullptr;
    ze_kernel_handle_t k_tp_rs_reduce_        = nullptr;
    ze_kernel_handle_t k_tp_ag_rows_          = nullptr;
    ze_kernel_handle_t k_tp_ar_host_small_    = nullptr;
    ze_kernel_handle_t k_tp_barrier_host_     = nullptr;
    ze_kernel_handle_t k_tp_ar_host_reduce_   = nullptr;
    ze_kernel_handle_t k_tp_sum2_             = nullptr;
    ze_kernel_handle_t k_tp_rs_host_pipe_     = nullptr;
    ze_kernel_handle_t k_tp_ag_host_pipe_     = nullptr;
    ze_kernel_handle_t k_tp_quant_i8_         = nullptr; // qwen4_tp_quant_bf16_to_i8_blk128 (--tp-collective-dtype int8)
    ze_kernel_handle_t k_tp_dequant_i8_       = nullptr; // qwen4_tp_dequant_add_i8_blk128_bf16
    ze_kernel_handle_t k_tp_quant_slice_i8_   = nullptr; // qwen4_tp_quant_slice_i8_blk128 (SP RS/AG INT8)
    ze_kernel_handle_t k_tp_rs_dequant_sum2_i8_ = nullptr; // qwen4_tp_rs_dequant_sum2_i8_bf16 (SP RS INT8)
    ze_kernel_handle_t k_tp_ag_dequant_i8_    = nullptr; // qwen4_tp_ag_dequant_i8_bf16 (SP AG INT8)
    ze_kernel_handle_t k_bf16_lin_ = nullptr;
    ze_kernel_handle_t k_bf16_gemm_fast_ = nullptr;
    ze_kernel_handle_t k_bf16_gemm_v2_   = nullptr;
    ze_kernel_handle_t k_bf16_gemv_m_    = nullptr;
    ze_kernel_handle_t k_router_from_lg_ = nullptr;
    ze_kernel_handle_t k_router_group_m8_ = nullptr;
    ze_kernel_handle_t k_router_group_m16_ = nullptr;
    ze_kernel_handle_t k_router_gemv_m1_  = nullptr;
    ze_kernel_handle_t k_router_gemv_grp_m8_ = nullptr;
    ze_kernel_handle_t k_router_gemv_grp_m16_ = nullptr;
    ze_kernel_handle_t k_hc_comb_norm_gen_ = nullptr; // width-generic combine + grouped RMSNorm (H % 8 == 0, H <= 4096)
    ze_kernel_handle_t k_router_gen_      = nullptr; // E<=512, top_k<=16 router from logits
    ze_kernel_handle_t k_lm_head_gemv_   = nullptr;
    ze_kernel_handle_t k_ple_gate_norm_ = nullptr;
    ze_kernel_handle_t k_ple_conv_add_ = nullptr;
    ze_kernel_handle_t k_gdn_norm_sig_ = nullptr;
    ze_kernel_handle_t k_gdn_norm_had_ = nullptr;
    ze_kernel_handle_t k_attn_gate_had_= nullptr;
    ze_kernel_handle_t k_gdn_norm_had_actq8_ = nullptr;
    ze_kernel_handle_t k_gdn_norm_sig_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_attn_gate_had_actq8_= nullptr;
    ze_kernel_handle_t k_gdn_prep_qkab_= nullptr;
    ze_kernel_handle_t k_gdn_step_pipe_= nullptr;
    ze_kernel_handle_t k_gdn_step_m8_  = nullptr;
    ze_kernel_handle_t k_gdn_conv_m8_  = nullptr;
    ze_kernel_handle_t k_gdn_core_m1_  = nullptr;
    ze_kernel_handle_t k_gdn_core_m8_  = nullptr;
    bool use_gdn_fast_m8_ = true; // XE_GDN_FAST_M8 (default 1; =0 disables): 128-GRF bit-exact SLM GDN recurrence + 2D conv for M=2..16
    ze_kernel_handle_t k_idx_qk_prep_ = nullptr;
    ze_kernel_handle_t k_idx_pool_ = nullptr;
    ze_kernel_handle_t k_idx_qk_pool_ = nullptr;
    ze_kernel_handle_t k_idx_qk_mrope_ = nullptr;
    ze_kernel_handle_t k_idx_pool_mrope_ = nullptr;
    ze_kernel_handle_t k_idx_score_ = nullptr;
    ze_kernel_handle_t k_idx_topk512_ = nullptr;
    ze_kernel_handle_t k_idx_topk_hist_ = nullptr;
    ze_kernel_handle_t k_idx_topk_collect_ = nullptr;
    ze_kernel_handle_t k_qsa_sparse_s1_ = nullptr;
    ze_kernel_handle_t k_qsa_sparse_s1_i8_ = nullptr;
    ze_kernel_handle_t k_qsa_tile8_union_  = nullptr;
    ze_kernel_handle_t k_moe_red_sh_ = nullptr;
    ze_kernel_handle_t k_moe_red_sh_inv_ = nullptr;
    ze_kernel_handle_t k_moe_red_sh_inv_w_ = nullptr;     // qwen4_moe_reduce_add_shared_inv_w_bf16 (128-GRF, 1 KiB/SG)
    ze_kernel_handle_t k_moe_red_sh_inv_rs_i8_ = nullptr; // qwen4_moe_reduce_add_shared_inv_w_rs_i8_bf16 (fused TP=2 RS INT8)
    ze_kernel_handle_t k_mtp_pre_norms_ = nullptr;
    ze_kernel_handle_t k_mtp_add_emb_ = nullptr;
    ze_kernel_handle_t k_bf16_to_f32_ = nullptr;
    ze_kernel_handle_t k_lora_a_proj_ = nullptr;      // q4_lora_a_proj_bf16_f32 (runtime PEFT LoRA, --lora)
    ze_kernel_handle_t k_lora_a_proj_m8_ = nullptr;   // q4_lora_a_proj_m8_bf16_f32 (8-row, 64-lane coalesced A)
    ze_kernel_handle_t k_lora_b_add_  = nullptr;      // q4_lora_b_add_f32_bf16
    ze_kernel_handle_t k_lora_b_add_bt_m8_ = nullptr; // q4_lora_b_add_bt_m8_f32_bf16 (coalesced BT, 8-row reuse)
    ze_kernel_handle_t k_lora_lmh_add_ = nullptr;     // q4_lora_lmhead_add_f32 (lm_head LoRA delta in FP32 logits space)

    // Reused kernels from qwen3_gdn.cl, xe2_ops.cl, hf_int4_kernels.cl, xebit3_kernels.cl, qwen4_moe_kernels.cl
    ze_kernel_handle_t k_gdn_conv_ = nullptr;
    ze_kernel_handle_t k_gdn_step_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_mrope_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_i8_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_i8_v2_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_mrope_i8_ = nullptr;
    ze_kernel_handle_t k_attn_gate_mul_ = nullptr;
    ze_kernel_handle_t k_attn_dec_s1_ = nullptr;
    ze_kernel_handle_t k_attn_dec_s1_xmx_ = nullptr;
    bool attn_xmx_ = true;
    ze_kernel_handle_t k_attn_dec_s1_i8_ = nullptr;
    ze_kernel_handle_t k_attn_dec_s2_ = nullptr;
    ze_kernel_handle_t k_attn_pre_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_lm_head_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_mass_s1_ = nullptr;
    ze_kernel_handle_t k_mass_s2_ = nullptr;
    ze_kernel_handle_t k_topk64_s1_ = nullptr;
    ze_kernel_handle_t k_topk64_s2_ = nullptr;

    // Dense XeBit4 / XeBit3 kernels
    ze_kernel_handle_t k_dec128_[9]{};
    ze_kernel_handle_t k_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_fwht128_actq16_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_ = nullptr;
    ze_kernel_handle_t k_dpas_m256_ = nullptr;
    ze_kernel_handle_t k_x3_dec128_m1_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m8_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m16_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m32_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m256_ = nullptr;

    // MoE kernels (XeBit4 + XeBit3 M=1..8 M-invariant AND W4A8/W3A8 32-tok prefill!)
    ze_kernel_handle_t k_moe_x4_pair_ = nullptr;
    ze_kernel_handle_t k_moe_x3_pair_ = nullptr;
    ze_kernel_handle_t k_moe_bzero_ = nullptr;
    ze_kernel_handle_t k_moe_bcount_ = nullptr;
    ze_kernel_handle_t k_moe_bscan32_ = nullptr;
    ze_kernel_handle_t k_moe_bucket_hist_    = nullptr;  // qwen4_moe_bucket_slm_hist    (B <= 513)
    ze_kernel_handle_t k_moe_bucket_scatter_ = nullptr;  // qwen4_moe_bucket_slm_scatter (B <= 513)
    ze_kernel_handle_t k_moe_gather_bf16_  = nullptr;
    ze_kernel_handle_t k_silu_mul_vec_     = nullptr;
    ze_kernel_handle_t k_moe_w4a8_tile128_ = nullptr;
    ze_kernel_handle_t k_moe_bscatter_ = nullptr;
    ze_kernel_handle_t k_moe_actq8_ = nullptr;
    ze_kernel_handle_t k_res_add_ = nullptr;
    ze_kernel_handle_t k_ue_mark_bitmap_ = nullptr;
    ze_kernel_handle_t k_ue_popcount_clear_ = nullptr;

    std::unordered_map<int, void*> signs_by_k_;
    std::unordered_map<int, std::vector<int8_t>> host_signs_by_k_;
    void* lm_head_bf16_ = nullptr;   // [V, 2048] BF16 (exact target!)
    void* lm_head_i8_w_  = nullptr;
    void* lm_head_i8_sc_ = nullptr;
    bool use_int8_hc_    = true;
    bool use_int8_lmh_   = true;
    int  draft_vocab_n_  = 32768;
    int  exl3_draft_cols_ = 0;
    Q4Linear lm_head_draft_;         // [2048 -> V] XeBit4 shadow draft head (lossless MTP!)
    Q4HyperConn final_mixer_;
    void* d_inv_freq_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<Q4LayerWeights> layers_;
    // Optional Looped-Qwen4-35B-A3B extra pass states (16*(T-1) instances aliasing layers_[12..27] weights)
    std::vector<Q4LayerWeights> loop_pass_layers_;
    Q4LoopGpuWeights loop_;
    ze_module_handle_t mod_loop_ = nullptr;
    ze_kernel_handle_t k_loop_entry_prep_  = nullptr;
    ze_kernel_handle_t k_loop_mixer_prep_  = nullptr;
    ze_kernel_handle_t k_loop_lr_down_     = nullptr;
    ze_kernel_handle_t k_loop_lr_up_       = nullptr;
    ze_kernel_handle_t k_loop_lr_down_xmx_ = nullptr;
    ze_kernel_handle_t k_loop_lr_up_xmx_   = nullptr;
    ze_kernel_handle_t k_loop_entry_fin_   = nullptr;
    ze_kernel_handle_t k_loop_mixer_fin_   = nullptr;
    void* d_loop_anchor_ = nullptr; // [max_batch_, 8192] BF16
    void* d_loop_sp_     = nullptr; // [max_batch_, 8192] BF16
    void* d_loop_cat_    = nullptr; // [max_batch_, 16384] F32
    void* d_loop_u128_   = nullptr; // [max_batch_, 128] F32
    void* d_loop_delta_  = nullptr; // [max_batch_, 8192] F32
    void* d_loop_rms_a_  = nullptr; // [max_batch_, 4] F32
    void* d_loop_rms_ns_ = nullptr; // [max_batch_, 4] F32
    // Pipeline-parallel stage range [layer_begin_, layer_end_). A stand-alone engine owns every layer. Only owned layers
    // hold weights, KV and state; the first stage owns the embedding / n-gram table, the last owns the final mixer and
    // the lm_head. state_layer(i) indexes the owned layers (then the loop passes), so every state loop is stage-local.
    int layer_begin_ = 0;
    int layer_end_   = -1;
    int  local_layers() const { return layer_end_ - layer_begin_; }
    bool owns_layer(int l) const { return l >= layer_begin_ && l < layer_end_; }
    bool pp_front() const { return layer_begin_ == 0; }
    bool pp_back() const { return layer_end_ == cfg_.num_layers; }
    bool pp_stage() const { return !(pp_front() && pp_back()); }
    int total_state_layers() const { return local_layers() + (int)loop_pass_layers_.size(); }
    Q4LayerWeights& state_layer(int idx) { return idx < local_layers() ? layers_[layer_begin_ + idx] : loop_pass_layers_[idx - local_layers()]; }
    const Q4LayerWeights& state_layer(int idx) const { return idx < local_layers() ? layers_[layer_begin_ + idx] : loop_pass_layers_[idx - local_layers()]; }

    // Native MTP layer weights & states
    void* mtp_pre_emb_norm_ = nullptr;
    void* mtp_pre_hid_norm_ = nullptr;
    Q4Linear mtp_fc_emb_;
    Q4Linear mtp_fc_hid_;
    Q4LayerWeights mtp_layer_;
    Q4HyperConn mtp_mixer_;

    // Reusable Device Scratch Arena
    void* d_positions_ = nullptr;
    void* d_mrope_pos_ = nullptr;   // [max_batch_, 3] I32 (T, H, W) M-RoPE positions
    void* d_emb_in_ = nullptr;      // [M, 2048] BF16 (H2D from host embed lookup)
    void* d_ple_in_ = nullptr;      // [M, 2048] BF16 (H2D from host N-gram gather)
    void* d_hc_state_ = nullptr;    // [M, 8192] BF16
    void* d_hc_norm_ = nullptr;
    void* d_hc_inv_ = nullptr;      // T13 XE_HC_TRAFFIC: [M,4] FP32 rsqrt(mean-square+eps)
    void* d_hc_norm_i8_ = nullptr;
    void* d_hc_norm_sx_ = nullptr;
    void* d_hc_lr_i8_   = nullptr; // [M, 256] INT8
    void* d_hc_lr_sx_   = nullptr; // [M] FP32
    void* d_hc_dn_part_ = nullptr; // XE_HC_FAST: [hc_lowrank/16, 16, 8, 16] FP32 split-K partials
    void* d_hc_cnt_     = nullptr; // XE_HC_FAST: [hc_lowrank/16 + H/128] arrival counters (zeroed once)
    void* d_router_cnt_ = nullptr; // T1b: [1] arrival counter for 65-WG fused M=1/M<=8 router + rot
    void* d_moe_gu_cnt_ = nullptr; // [rows * (I/128)] arrival counters for fused MoE gu_silu + FWHT128
    size_t d_moe_gu_cnt_bytes_ = 0;
    void* d_lm_xi8_     = nullptr; // [max_decode_batch_, H] INT8
    void* d_lm_sx_      = nullptr; // [max_decode_batch_] FP32
    void* d_moe_x_rot_  = nullptr;
    void* d_dense_x_rot_= nullptr; // [8, 8192] BF16 pre-rotated dense decode input // [max_decode_batch_, H] BF16 (pre-rotated once!)
    void* d_moe_act_rot_= nullptr; // [max_decode_batch_ * 8, 512] BF16 (pre-rotated once!)
    // General --tp N peer-store AllReduce buffers
    void* d_tp_recv_       = nullptr; // [2 * tp_size * max_batch * H] BF16
    void* d_tp_flags_      = nullptr; // [tp_size] atomic_uint
    void* d_tp_epoch_      = nullptr; // [65 * 16] uint (slot 0: word 0 global P2P epoch, word 8 ar_small_rows arrival counter;
                                      //  1..32: per-row decode, 33..48: pipe ep, 49..64: pipe call)
    void* d_tp_err_        = nullptr; // [1] uint
    void* d_tp_peer_bufs_  = nullptr; // [tp_size] uint64_t device ptrs
    void* d_tp_peer_flags_ = nullptr; // [tp_size] uint64_t device ptrs
    void* d_tp_peer_mixed_ = nullptr; // [tp_size] uint64_t: peer d_mixed_
    void* d_tp_peer_state_ = nullptr; // [tp_size] uint64_t: peer d_hc_state_
    void* h_tp_recv_       = nullptr; // non-owning shared Host USM WC [2 * tp_size * tp_slot_stride_] BF16
    void* h_tp_flags_      = nullptr; // non-owning shared Host USM WC [tp_size * 64 * 32] uint32 (128B/flag)
    void* h_tp_ag_         = nullptr; // non-owning shared Host USM WC [2 * tp_ag_stride_] BF16
    int   tp_slot_stride_  = 0;       // max_batch * H ushorts
    bool  tp_prefill_int8_ = false;   // q4_tp_use_int8(tp_prefill_int8_, M) picks INT8 AR / SP RS+AG
    int   tp_p2p_posted_flag_ = 0;    // XE_TP_P2P_POSTED_FLAG=1: P2P decode AR publishes its flag as a posted store
    bool  tp_ar_small_1wg_    = false; // XE_TP_AR_SMALL_1WG=1: P2P decode AR on the single-WG qwen4_tp_ar_small_bf16
    int   tp_ag_stride_    = 0;       // max_batch * 4 * H ushorts
    int   tp_large_slot_   = 0;
    static constexpr size_t kTpEpochBytes = 65u * 64u;
    std::vector<Q4SlotState> slots_;
    int active_slot_ = 0;
    std::vector<void*> tp_peer_recv_host_;
    Q4TPOverlap* tp_overlap_ = nullptr;
    ze_command_list_handle_t transient_cl_ = nullptr;
    ze_command_list_handle_t pending_cl_   = nullptr;
    bool last_used_recorded_               = false;
    bool last_commit_recorded_             = false;
    static constexpr int kGraphSlots = 32;   // the init_slot_pool cap: every slot replays recorded graphs
    uint64_t commit_stage_seq_[kGraphSlots] = {}; // per-slot newest deferred submission reading h_commit_pos_stage_ slice
    uint64_t commit_batch_stage_seq_ = 0;         // newest deferred submission reading h_ms_commit_meta_
    struct CachedGraph {
        ze_command_list_handle_t commands;
        uint64_t last_submission;
    };
    // --tp single-slot steps without a dedicated graph (prefill chunks, mostly). Least recently submitted goes first.
    static constexpr size_t kStepGraphCacheSize = 32;
    std::unordered_map<Q4StepGraphKey, CachedGraph, Q4StepGraphKeyHash> graph_step_;
    template <class Map> void make_room_for_graph(Map& cache, size_t capacity);
    struct MultiSlotGraphKey {
        uint8_t M = 0;
        uint8_t flags = 0;
        uint8_t gdn_state_dtype = 0; // GdnStateDtype (0 = F32, 1 = BF16)
        std::array<uint8_t, 32> slots{};
        std::array<uint8_t, 32> buckets{};
        bool operator==(const MultiSlotGraphKey& o) const noexcept {
            return M == o.M && flags == o.flags && gdn_state_dtype == o.gdn_state_dtype &&
                   slots == o.slots && buckets == o.buckets;
        }
    };
    struct MultiSlotGraphKeyHash {
        size_t operator()(const MultiSlotGraphKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint8_t b) { h ^= b; h *= 1099511628211ULL; };
            mix(k.M);
            mix(k.flags);
            mix(k.gdn_state_dtype);
            for (int m = 0; m < k.M && m < 32; ++m) {
                mix(k.slots[(size_t)m]);
                mix(k.buckets[(size_t)m]);
            }
            return (size_t)h;
        }
    };
    static constexpr size_t kMultiSlotGraphCacheSize = 64;
    std::unordered_map<MultiSlotGraphKey, CachedGraph, MultiSlotGraphKeyHash> graph_multi_slot_;
    CachedGraph* pending_graph_ = nullptr; // cache entry behind pending_cl_, stamped when it is submitted

    // Bounded LRU cache of recorded batched multi-slot MTP command lists (XE_MTP_BATCH_DRAFT=1).
    struct MtpMultiSlotGraphKey {
        uint8_t num_slots = 0;
        uint8_t M = 0;
        uint8_t flags = 0; // bit0=from_target_h, bit1=compute_topk, bit2=contiguous_lanes, bit3=direct_lmh
        std::array<uint8_t, kQ4ExactVerifyRows> slot_ids{};
        std::array<uint8_t, kQ4ExactVerifyRows> state_lanes{};
        std::array<uint8_t, kQ4ExactVerifyRows> n_rows{};
        std::array<uint8_t, kQ4ExactVerifyRows> buckets{};
        std::array<uint8_t, kQ4ExactVerifyRows> want_lmh{};
        bool operator==(const MtpMultiSlotGraphKey& o) const noexcept {
            return num_slots == o.num_slots && M == o.M && flags == o.flags &&
                   slot_ids == o.slot_ids && state_lanes == o.state_lanes &&
                   n_rows == o.n_rows && buckets == o.buckets && want_lmh == o.want_lmh;
        }
    };
    struct MtpMultiSlotGraphKeyHash {
        size_t operator()(const MtpMultiSlotGraphKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint8_t b) { h ^= b; h *= 1099511628211ULL; };
            mix(k.num_slots);
            mix(k.M);
            mix(k.flags);
            for (int i = 0; i < k.num_slots && i < kQ4ExactVerifyRows; ++i) {
                mix(k.slot_ids[(size_t)i]);
                mix(k.state_lanes[(size_t)i]);
                mix(k.n_rows[(size_t)i]);
                mix(k.buckets[(size_t)i]);
                mix(k.want_lmh[(size_t)i]);
            }
            return (size_t)h;
        }
    };
    std::unordered_map<MtpMultiSlotGraphKey, CachedGraph, MtpMultiSlotGraphKeyHash> graph_mtp_multi_slot_;
    bool mtp_batch_draft_ = true; // XE_MTP_BATCH_DRAFT=0|1 (default 1)

    // Batched multi-slot pointer-table decode/verify/commit (kernels/qwen4_multislot.cl, 128-GRF): one launch per
    // kernel for all concurrent slots, each row/span behind a device pointer table.
    // d_ms_reg_ [10][L][32] is the slot registry (k_cache, v_cache, k_scale, v_scale, idx_raw_k_ring, idx_k_pool,
    // conv_ring, S_state, raw_qkv_save, ab_save per state layer and slot id), uploaded outside graph recording once
    // per slot-pool generation; qwen4_ms_build_tables[_meta] gathers the step's rows into d_ms_tbl_ [10][L][32].
    ze_module_handle_t mod_q4_ms_ = nullptr;
    ze_kernel_handle_t k_ms_build_             = nullptr; // qwen4_ms_build_tables
    ze_kernel_handle_t k_ms_build_meta_        = nullptr; // qwen4_ms_build_tables_meta
    ze_kernel_handle_t k_ms_gdn_core_          = nullptr; // qwen4_ms_gdn_decode_core_m1
    ze_kernel_handle_t k_ms_gdn_verify_        = nullptr; // qwen4_ms_gdn_verify_spans[_bf16s]
    ze_kernel_handle_t k_ms_idx_qk_pool_spans_ = nullptr; // qwen4_ms_idx_qk_pool_spans
    ze_kernel_handle_t k_ms_ple_commit_        = nullptr; // qwen4_ms_ple_commit_spans
    ze_kernel_handle_t k_ms_gdn_commit_        = nullptr; // qwen4_ms_gdn_commit_spans[_bf16s]
    ze_kernel_handle_t k_ms_attn_s1_           = nullptr; // qwen4_ms_attn_gqa_bf16_d256_s1
    ze_kernel_handle_t k_ms_attn_s1_xmx_       = nullptr; // qwen4_ms_attn_gqa_xmx_d256_s1 (256-GRF, xe2_ops)
    ze_kernel_handle_t k_ms_attn_s1_i8_        = nullptr; // qwen4_ms_attn_gqa_i8_d256_s1
    ze_kernel_handle_t k_ms_attn_s2_           = nullptr; // qwen4_ms_attn_stage2
    ze_kernel_handle_t k_ms_qkv_rope_          = nullptr; // qwen4_ms_qkv_gate_rope_store_bf16
    ze_kernel_handle_t k_ms_qkv_rope_i8_       = nullptr; // qwen4_ms_qkv_gate_rope_store_i8
    ze_kernel_handle_t k_ms_idx_qk_prep_       = nullptr; // qwen4_ms_idx_qk_prep
    ze_kernel_handle_t k_ms_idx_pool_          = nullptr; // qwen4_ms_idx_pool
    ze_kernel_handle_t k_ms_idx_score_         = nullptr; // qwen4_ms_idx_score_f32
    ze_kernel_handle_t k_ms_sparse_s1_         = nullptr; // qwen4_ms_qsa_sparse_s1
    ze_kernel_handle_t k_ms_sparse_s1_i8_      = nullptr; // qwen4_ms_qsa_sparse_s1_i8
    ze_kernel_handle_t k_ms_lmh_row_           = nullptr; // qwen4_ms_lm_head_row_w8a16 (M = 1..32 rows)
    static constexpr int kMsRows = 32;                    // slots of one decode step a table holds
    static constexpr int kMsCols = 10;                    // columns per slot registry
    void* d_ms_reg_              = nullptr;               // [kMsCols][L][kMsRows] U64 slot registry
    void* d_ms_tbl_              = nullptr;               // [kMsCols][L][kMsRows] U64 per-step pointer tables
    uint64_t* h_ms_reg_          = nullptr;               // pinned staging of d_ms_reg_
    void* d_ms_ple_rings_        = nullptr;               // [kMsRows] U64 per-slot ple_conv_ring
    uint64_t* h_ms_ple_rings_    = nullptr;               // pinned staging of d_ms_ple_rings_
    void* d_ms_spans_            = nullptr;               // [kMsRows * 2] I32 verify spans {r0, n}
    int*  h_ms_spans_            = nullptr;               // pinned staging of d_ms_spans_
    void* d_ms_row_spans_        = nullptr;               // [kMsRows * 2] I32 per-row {r0, n}
    int*  h_ms_row_spans_        = nullptr;               // pinned staging of d_ms_row_spans_
    void* d_ms_commit_meta_      = nullptr;               // [kMsRows * 4] I32 {slot_id, pos0, n_commit, verify_row}
    int*  h_ms_commit_meta_      = nullptr;               // pinned staging of d_ms_commit_meta_
    std::vector<uint64_t> ms_reg_shadow_;                 // host copy of what d_ms_reg_ holds
    std::vector<uint64_t> ms_ple_shadow_;                 // host copy of what d_ms_ple_rings_ holds
    int ms_reg_layers_           = 0;                     // state layers the registry was built for
    void* ms_col(int col, int state_l) const;
    bool ms_registry_current();
    bool ms_registry_ready() const;
    // One allocation backing the PLE / HC / GDN / QSA / MoE transient scratch below (see alloc_scratch_and_kv):
    // pointers of different phases alias it. Only the runtime frees it; never free an aliased pointer.
    void* d_phase_scratch_ = nullptr;
    size_t phase_scratch_bytes_ = 0;
    void* d_hc_lr_ = nullptr;       // [M, 256]  BF16
    void* d_hc_up_ = nullptr;       // [M, 8192] BF16
    void* d_hc_inj_ = nullptr;
    void* d_hc_partial_inj_ = nullptr;      // [M, 4]    FP32
    void* d_mixed_ = nullptr;       // [M, 2048] BF16
    void* d_blk_out_ = nullptr;     // [M, 2048] BF16
    void* d_h_pre_mixer_ = nullptr; // [max_decode_batch_, 8192] BF16 (fed to MTP step 0!)
    void* d_mtp_h_ = nullptr;       // [max_decode_batch_, 8192] BF16 (chained MTP state!)
    void* d_mtp_en_ = nullptr;      // [max_decode_batch_, 2048] BF16
    void* d_mtp_hn_ = nullptr;      // [max_decode_batch_, 8192] BF16
    void* d_mtp_fe_ = nullptr;      // [max_decode_batch_, 2048] BF16

    // PLE scratch
    void* d_ple_key_ = nullptr;     // [M, 8192] BF16
    void* d_ple_val_ = nullptr;     // [M, 2048] BF16
    void* d_ple_gv_ = nullptr;      // [M, 8192] BF16
    void* d_ple_gvn_ = nullptr;     // [<=max_decode_batch, 8192] BF16 persistent verify rows
    void* d_ple_gvn_big_ = nullptr; // [M, 8192] BF16 PLE phase buffer for prefill chunks

    // GDN scratch
    void* d_qkvz_ = nullptr;        // [M, 12288] BF16
    void* d_qkv_conv_ = nullptr;    // [M, 8192]  BF16
    void* d_ab_ = nullptr;          // [M, 64]    BF16
    void* d_gdn_o_ = nullptr;       // [M, 4096]  BF16
    void* d_gdn_y_ = nullptr;       // [M, 4096]  BF16
    void* d_gdn_qn_   = nullptr;
    void* d_gdn_kn_   = nullptr;
    void* d_gdn_dec_  = nullptr;
    void* d_gdn_bet_  = nullptr;
    void* d_wy_w_     = nullptr; // [Hv_local, M, 128] BF16
    void* d_wy_u_     = nullptr; // [Hv_local, M, 128] BF16
    void* d_wy_kd_    = nullptr; // [Hv_local, M, 128] BF16
    void* d_wy_qd_    = nullptr; // [Hv_local, M, 128] BF16
    void* d_wy_qk_    = nullptr; // [Hv_local, ceil(M/64), 64, 64] BF16
    void* d_wy_gend_  = nullptr; // [Hv_local, ceil(M/64)] FP32

    // QSA scratch
    void* d_qkv_gate_ = nullptr;    // [M, 9216] BF16
    void* d_lora_h_ = nullptr;      // [M, 64] FP32 LoRA hidden scratch (allocated only when --lora is active)
    bool  has_lora_ = false;          // runtime PEFT LoRA active (--lora)
    // lm_head LoRA (--lora with an lm_head pair): A [rank, H] and BT [rank, V] FP32 on device. Rank 0 = no delta,
    // and enqueue_lm_head then launches exactly the kernels it launched before this feature existed.
    void* lm_lora_a_  = nullptr;
    void* lm_lora_bt_ = nullptr;
    int   lm_lora_rank_ = 0;
    float lm_lora_scale_ = 0.0f;
    void* d_q_ = nullptr;           // [M, 4096] BF16
    void* d_gate_ = nullptr;        // [M, 4096] BF16
    void* d_attn_out_ = nullptr;    // [M, 4096] BF16
    void* d_mid_o_ = nullptr;       // [max_batch_, 16, max_splits_, 256] -> wait: sized for decode/sparse!
    void* d_mid_ml_ = nullptr;
    void* d_idx_qk_ = nullptr;      // [M, 640] BF16
    void* d_idx_q_ = nullptr;       // [M, 512] BF16
    void* d_idx_scores_ = nullptr;  // [rows, max_seq_/4] FP32, qwen4_idx_scores_floats(max_batch_, max_groups) floats
    void* d_idx_k_pack_ = nullptr; // T13: packed indexer K_pool [8][round_up(max_groups,32)][8] uint
    void* d_idx_sel_ = nullptr;     // [max_batch_, 512] I32
    void* d_idx_topk_hist_ = nullptr; // [min(M, kQsaTopkHistRows), 2048] U32, zero between top-512 launches
    void* d_idx_topk_cand_ = nullptr; // [kQsaTopkCandRegions, 2048] I32 per-slice candidates
    void* d_idx_topk_cnt_  = nullptr; // [kQsaTopkCandRegions] U32 per-slice candidate counts
    void* d_qsa_union_g_    = nullptr;
    void* d_qsa_union_mask_ = nullptr;
    void* d_qsa_union_cnt_  = nullptr;

    // MoE scratch
    void* d_router_logits_ = nullptr;
    void* d_topk_ids_ = nullptr;    // [M, top_k] I32
    void* d_topk_w_ = nullptr;      // [M, top_k] FP32
    void* d_sh_gate_ = nullptr;     // [M] FP32
    void* d_sh_gu_ = nullptr;       // [M, 1024] BF16
    void* d_sh_act_ = nullptr;      // [M, 512]  BF16
    void* d_sh_out_ = nullptr;      // [M, 2048] BF16
    void* d_exp_gu_ = nullptr;      // [M*8, 1024] BF16
    void* d_exp_act_ = nullptr;     // [M*8, 512]  BF16
    void* d_exp_out_ = nullptr;     // [M*8, 2048] BF16
    void* d_moe_counts_ = nullptr;  // [257] I32
    void* d_moe_perm_ = nullptr;    // [M*8] I32
    void* d_moe_inv_perm_ = nullptr;// [M*8] I32 (inverse permutation: orig -> sorted)
    void* d_moe_tiles_ = nullptr;   // [max_tiles*3] I32
    void* d_moe_grp_ = nullptr;     // [4 * moe_grp_stride16_] I32 unique-expert groups (qwen4_moe_group_m8 / _m16)
    int   moe_grp_stride_ = 64;     // M <= 8 group-table stride: 64 for top_k <= 8, 128 for top_k <= 16
    int   moe_grp_stride16_ = 128;  // M = 9..16 group-table stride: 128 for top_k <= 8, 256 for top_k <= 16
    void* d_moe_ntiles_ = nullptr;  // [16] I32
    void* d_moe_xi8_ = nullptr;     // [M*8, 2048] I8
    void* d_moe_sx_ = nullptr;      // [M*8] FP32
    // T7 DG2 row-set scratch: quantized activation layout xq/xd (gate_up token columns
    // and down pair columns stay separate: multi-wave prefill reuses the token columns)
    // and route-packed oq/od/oo.
    void* d_moe_rs_xq_ = nullptr;      // [H/32][tpc_tok][32B] I8 (gate_up input)
    void* d_moe_rs_xd_ = nullptr;      // [H/256][tpc_tok] FP32
    void* d_moe_rs_xq_dn_ = nullptr;   // [I/32][tpc_pair][32B] I8 (down input)
    void* d_moe_rs_xd_dn_ = nullptr;   // [I/256][tpc_pair] FP32
    void* d_moe_rs_oq_ = nullptr;   // [max_tiles][K/32][TMM=32][32B] I8
    void* d_moe_rs_od_ = nullptr;   // [max_tiles][K/256][TMM=32] FP32
    void* d_moe_rs_oo_ = nullptr;   // [max_tiles][TMM=32] U64

    // Dense DPAS scratch
    void* d_xi8_ = nullptr;         // [2*M, 8192] I8
    void* d_sx_ = nullptr;          // [sx_rows_] FP32
    void* d_sg8_pack_ = nullptr;    // DG2 T6 BF16/packed-I8 staging (<= (min(M,512)+32)*maxK*2 B)
    size_t d_sg8_pack_bytes_ = 0;
    int sx_rows_ = 0;               // M, or hc_count * M with MTP (mtp_fc_hid_ runs 4 * M rows)
    void* d_ci32_dummy_ = nullptr;
    // int8_had128 prefill (M > 16) rotations: [max_batch_, 8192] BF16 (4 * max_batch_ rows of K = 2048 for
    // mtp_fc_hid). Only allocated for a checkpoint that ships int8_had128 tensors.
    void* d_i8_x_rot_ = nullptr;

    // LM head & top-K scratch
    void* d_logits_ = nullptr;
    void* d_draft_logits_bf16_ = nullptr;      // [max_decode_batch_, V] FP32
    void* d_wg_max_val_ = nullptr;
    void* d_wg_max_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_wit_val_  = nullptr; // XE_TOPK_FAST: [max_decode_batch_, 128] chunk witnesses
    void* d_topk_wit_idx_  = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_mass_part_ = nullptr;  // [2 * 128] logit_mass_f32_stage1 partials
    void* d_mass_ = nullptr;       // [2] mass, NaN flag
    void* d_topk_idx_ = nullptr;

    // Pinned host staging buffers (bank 0 used by decode/graphs; bank 1 lazy-allocated for overlapped prefill gather)
    uint16_t* h_emb_stage_ = nullptr; // [max_batch_, 2048] BF16
    uint16_t* h_ple_stage_ = nullptr; // [max_batch_, 2048] BF16
    int*      h_pos_stage_ = nullptr; // [max_batch_] I32
    uint16_t* h_emb_prefetch_ = nullptr;
    uint16_t* h_ple_prefetch_ = nullptr;
    int*      h_pos_prefetch_ = nullptr;
    int       active_stage_bank_ = 0;
    int       prefetch_ready_bank_ = -1;
    int       prefetch_pos0_ = 0;
    int       prefetch_M_ = 0;
    uint64_t  prefetch_hash_ = 0;
    bool scheduler_ple_hint_ = false;
    bool mtp_cache_only_enabled_ = false;
    // Test-only counts, indexed by the scheduler slot. Empty during normal serving.
    struct PrefillPathCounts { int prepared = 0, reused = 0, mtp_only = 0; };
    std::vector<PrefillPathCounts> test_prefill_paths_;
    std::vector<int> prefetch_inputs_;  // preceding two tokens + the chunk for an exact scheduler hit
    struct PrefillPrefetchHint {
        const int* full_prompt = nullptr;
        int full_prompt_len = 0;
        int next_pos0 = 0;
        int next_M = 0;
    } next_prefill_hint_{};
    int*      h_commit_pos_stage_ = nullptr; // [max_decode_batch_] I32 (dedicated to commit_verify so defer never stalls h_pos_stage_)
    int*      h_mrope_stage_ = nullptr; // [max_batch_ * 3] I32
    Qwen4VisionContext vision_ctx_;
    bool      mrope_step_active_ = false;
    std::array<int, 3> mrope_pool_prev_{};
    int*      h_out_tok_ = nullptr;   // [max_decode_batch_] I32
    float*    h_topk_val_ = nullptr;  // [max_decode_batch_ * 64] FP32
    int*      h_topk_idx_ = nullptr;  // [max_decode_batch_ * 64] I32
    bool      topk_ready_ = false;
    bool      profile_enabled_ = false;

    // Recorded Level-Zero graphs (6 depth buckets: <128, <2051 dense; <8K, <32K, <64K, >=64K sparse)
    // [slot][M][bucket][compute_topk]: greedy steps replay a graph without the top-64 pass.
    static constexpr int kMaxSingleVerifyM = kQ4ExactVerifyRows;
    ze_command_list_handle_t graph_m1_[kGraphSlots][6][2]{};
    ze_command_list_handle_t graph_slab_m1_[kGraphSlots][6][2]{}; // event-gated slab M=1 decode graphs (bucket 2)
    ze_command_list_handle_t graph_verify_[kGraphSlots][kMaxSingleVerifyM + 1][6][2]{};
    ze_command_list_handle_t graph_commit_[kGraphSlots][32][kMaxSingleVerifyM + 1]{}; // slot, first verify row (0..31), committed rows (1..16)
    ze_command_list_handle_t graph_commit_batch_[kMsRows + 1]{}; // batched commit_verify_batch graph per n_slots (1..32)
    ze_command_list_handle_t graph_mtp1_[kGraphSlots][6][2]{};
    ze_command_list_handle_t graph_mtp0_[kGraphSlots][9][6][2]{};
    bool imm_dirty_ = false;
    int eval_prefill_rows_ = 0;         // rows in d_hc_state_ from the latest successful non-verify forward

    // Dedicated per-slice staging arena for --prefill-layer-slice > 0.
    // Lazily allocated on the first partial slice (0 bytes when --prefill-layer-slice == 0) so
    // interleaved decode steps can overwrite d_hc_state_/d_positions_/d_ple_in_/dflash_taps_
    // without clobbering the paused prefill slice.
    void* d_slice_hc_stash_ = nullptr;          // [max_batch_, hc_dim] BF16
    void* d_slice_ple_stash_ = nullptr;         // [max_batch_, ple_embed_dim] BF16
    void* d_slice_positions_ = nullptr;         // [max_batch_] int32
    void* d_slice_mrope_pos_ = nullptr;         // [max_batch_, 3] int32
    void* d_slice_dflash_taps_stash_ = nullptr; // [n_taps, max_batch_, H] BF16 (when DFlash taps active)
    size_t d_slice_hc_stash_bytes_ = 0;
    size_t d_slice_ple_stash_bytes_ = 0;
    size_t d_slice_positions_bytes_ = 0;
    size_t d_slice_mrope_pos_bytes_ = 0;
    size_t d_slice_dflash_taps_stash_bytes_ = 0;
    bool   slice_in_flight_ = false;
    int    slice_slot_ = -1;
    int    slice_M_ = 0;
    int    slice_next_layer_ = 0;
    int    slice_bucket_ = 0;
    bool   slice_mrope_active_ = false;
    std::array<int, 3> slice_mrope_pool_prev_{};
    std::vector<int>   slice_pos_host_;

    bool fatal_dma_fault_ = false;
    void poison_for_teardown() noexcept {
        fatal_dma_fault_ = true;
        l0_.dma_fault_poisoned_ = true;
        if (cpu_cold_pool_) { cpu_cold_pool_->drain_noexcept(); (void)cpu_cold_pool_.release(); }
        if (moe_tier_) { moe_tier_->drain_io_noexcept(); (void)moe_tier_.release(); }
        if (logits_d2h_stage_) {
            (void)logits_d2h_stage_.release();
            logits_d2h_stage_cap_ = 0;
        }
    }
    std::unique_ptr<float[]> logits_d2h_stage_;
    size_t logits_d2h_stage_cap_ = 0;
    float* ensure_logits_d2h_stage(size_t n) {
        if (n > logits_d2h_stage_cap_) {
            logits_d2h_stage_ = std::make_unique<float[]>(n);
            logits_d2h_stage_cap_ = n;
        }
        return logits_d2h_stage_.get();
    }

    // GPU LRU routed-expert cache. moe_slots_ == 0: every expert is resident (stock graph replay stays on).
    // moe_slots_ == K < num_experts: each layer keeps K expert slots on the GPU, the full set lives in pinned
    // host RAM, and the immediate command list serves every step (graph replay is off: the slot ids depend
    // on this step's router output).
    // One residency class = layers whose routed experts share one shape, one slab per tensor kind and one planner.
    // Slot ids are class-wide. Classes are built from the per-layer expert shape signature; the global policy pools every layer of a class.
    struct MoeCacheTensor { void* dev = nullptr; size_t per_expert = 0; int vm_range = -1; };   // slab: S * per_expert bytes; vm_range >= 0: elastic (--moe-kv-lend)
    struct MoeTensorRef { void** dev = nullptr; size_t per_expert = 0; };   // the Q4MoE pointer a slab is bound to
    struct MoeClass {
        std::vector<MoeCacheTensor> tensors;                // one entry per non-null Q4MoE tensor (gate_up, then down)
        std::unique_ptr<MoeResidency> res;
        std::vector<int> layers;                            // model layer index of each class-local layer
        int S = 0;
    };
    struct MoeWave { int rows0 = 0, rows1 = 0, tiles0 = 0, tiles1 = 0, fence = -1; std::vector<MoeLoad> loads; };
    struct MoeStats {
        uint64_t hits = 0, misses = 0;           // unique (layer, step, expert) lookups
        uint64_t dec_steps = 0, dec_tokens = 0;  // decode / verify steps (M <= max_decode_batch_) seen by layer 0
        uint64_t pre_hits = 0, pre_misses = 0, pre_waves = 0, pre_chunks = 0;
        uint64_t bytes_h2d = 0, bytes_h2d_pre = 0; // all copies / the prefill share
        double   stage_ms = 0.0;                 // host time in LRU planning + copy issue (+ prefill copy stalls)
        double   route_ms = 0.0;                 // host time blocked on the router top-k D2H (blocking order: includes prerequisite compute)
        uint64_t route_syncs = 0;                // decode routing steps that blocked the host (one per layer per step)
        uint64_t route_overlapped = 0;           // of those, steps whose shared expert was queued before the wait (XE_MOE_ROUTE_OVERLAP=1)
        uint64_t copy_cmds = 0;                  // H2D copy commands issued for expert loads (decode + prefill)
    };
    // MoE cache state (moe_slots_ == 0: every expert resident)
    MoeCacheOptions moe_opt_;
    std::string model_dir_;               // checkpoint directory (binds the --moe-hot-profile identity)
    std::vector<MoeClass> moe_classes_;
    std::vector<std::vector<uint8_t*>> moe_host_;        // [model layer][tensor]: pinned expert-major mirror
    std::vector<std::vector<MoeTensorRef>> moe_tensors_; // [model layer][tensor]
    int moe_canary_base_ = -1;            // >= 0 only inside the >4 GiB canary: expert e is read from slot base + e
    int moe_wave_ = 32;                   // prefill wave size W (XE_MOE_WAVE 16|32|64)
    std::unique_ptr<SafetensorsStore> moe_owned_store_;
    const SafetensorsStore* moe_store_ = nullptr;
    uint64_t moe_clock_ = 0;              // token clock: advances by M after every forward call (not the sequence position)
    uint64_t moe_clock_cur_ = 0;          // clock of the forward call in progress
    bool moe_loads_pending_ = false;      // decode: BCS copies queued for this layer whose wait is not yet on the compute list
    std::vector<MoeLoad> moe_deferred_loads_; // decode misses planned but not queued, so the shared expert can be queued first
    int moe_deferred_idx_ = -1;             // class of moe_deferred_loads_; -1 if none
    bool moe_route_overlap_ = false;        // XE_MOE_ROUTE_OVERLAP (read at init_moe_cache; default off)
    bool moe_route_ev_ok_ = false;          // the copy-engine event pool has the router-readback event
    Q4MoeRoutePhase moe_route_phase_;       // armed between moe_cache_route_begin and _finish
    std::chrono::steady_clock::time_point moe_route_t0_{};
    // Host tiers (--moe-host-gb below the routed size): null = every routed expert is mirrored in pinned host RAM (moe_host_)
    std::unique_ptr<MoeTierStore> moe_tier_;
    std::vector<std::vector<const uint8_t*>> moe_init_src_;   // [model layer][tensor]: expert-major bytes valid during init (mirror or mapped checkpoint)
    std::vector<const uint8_t*> moe_src_buf_;                 // sources of the loads being issued: [load * T + tensor]
    MoeIoPlan moe_io_plan_;                                      // prepared tier-3 reads of the load batch being staged
    bool moe_debug_ = false;              // XE_MOE_DEBUG=1: drain both engines after every prefill wave (serialised control run)
    ze_event_pool_handle_t lm_route_ev_pool_ = nullptr;
    ze_event_handle_t lm_router_ready_ev_ = nullptr;
    ze_event_handle_t lm_topk_d2h_ev_ = nullptr;
    ze_event_pool_handle_t lm_meta_ev_pool_ = nullptr;
    ze_event_handle_t lm_meta_h2d_ev_ = nullptr;
    ze_event_handle_t lm_meta_spare_ev_ = nullptr;
    bool lm_route_async_disabled_ = false;
    uint64_t moe_pinned_bytes_ = 0, moe_slot_vram_bytes_ = 0;
    uint64_t vram_weights_bytes_ = 0, vram_static_kv_bytes_ = 0;
    void* d_slot_ids_ = nullptr;          // [P_max] I32: slot id per routed pair (replaces d_topk_ids_ for the routed kernels)
    int*  h_topk_ids_ = nullptr;          // pinned [P_max] router ids, read back after the router
    int*  h_ue_ids_ = nullptr;            // opt-in [num_layers * max_decode_batch * top_k] per-layer router snapshots (XE_LOG_UNIQUE_EXPERTS=1)
    void* d_ue_bitmap_ = nullptr;         // device [num_layers, 16] uint32 bitset (512 bits/layer, replay-safe self-clearing)
    void* d_ue_out_ = nullptr;            // device [4] uint32: {sum, min, max, active_layers} (16 bytes)
    uint32_t* h_ue_out_ = nullptr;        // pinned [4] uint32: 16-byte D2H readback per forward (XE_ADAPTIVE_K_U=1)
    std::vector<uint8_t> ue_seen_;        // one byte per model layer for the active forward pass (host dump mode)
    // XE_LOG_UNIQUE_EXPERTS=1: host per-layer router readback + [MoE-U] log (disables graph replay).
    // XE_ADAPTIVE_K_U=1 alone: device-side 16-byte bitmap popcount + self-clear (keeps graph replay ON).
    bool ue_collect_ = false;
    bool ue_print_ = false;
    bool ue_device_count_ = false;
    int ue_last_mean_ = 0, ue_last_min_ = 0, ue_last_max_ = 0, ue_last_layers_ = 0;
    void ue_reset_forward();
    void ue_enqueue_popcount_clear();
    void ue_finish_forward(int M, bool is_verify);
    int*  h_slot_ids_ = nullptr;          // pinned [P_max]
    int*  h_moe_perm_ = nullptr;          // pinned [P_max] prefill: sorted row -> pair
    int*  h_moe_tiles_ = nullptr;         // pinned [max_tiles * 3] prefill: (slot, start, len)
    int*  h_moe_nt_ = nullptr;            // pinned [64] prefill: tiles per wave
    std::vector<MoeWave> moe_waves_;
    MoeRouteDump moe_route_dump_;         // XE_MOE_ROUTE_DUMP=<path>: router ids per decode step and layer (off: one bool test per layer)
    // --moe-kv-lend: class 0's slab is elastic; the lender sizes the slots borrowed from the unified KV pool.
    std::optional<MoeLendGeometry> moe_lend_geom_;
    std::unique_ptr<MoeKvLender> moe_lend_;   // built at the first forward call, once the KV pool cap is final
    // --moe-hot-profile: router counts, saved on shutdown and every kMoeHotSaveSeconds; warm start + tier-2 pre-staging at init.
    static constexpr int kMoeHotSaveSeconds = 300;
    std::unique_ptr<MoeHotProfile> moe_hot_;
    std::string moe_hot_path_;
    std::chrono::steady_clock::time_point moe_hot_saved_at_{};
    MoeIoPlan moe_prestage_io_;               // tier-3 reads of the pre-staged experts; finished before the first forward call
    bool moe_prestage_pending_ = false;

    // Breakthrough L1: Opt-in CPU+GPU hybrid cold-expert MoE (XE_MOE_CPU_COLD=1|fast, default OFF).
    // Declared after moe_tier_ so cpu_cold_pool_ shuts down before moe_tier_ and l0_ tear down.
    struct MoeCpuColdLayerMap {
        int gu_w = -1, gu_u = -1, gu_d = -1, gu_b = -1;
        int dn_w = -1, dn_u = -1, dn_d = -1, dn_b = -1;
        int gu_bits = 4, dn_bits = 4;
        bool is_exl3 = false;
        int exl3_bg = 0, exl3_bu = 0, exl3_bd = 0;
        bool eligible = false;
        const int8_t* ed_signs = nullptr;
    };
    CpuColdMoeConfig moe_cpu_cold_cfg_;
    bool moe_cpu_cold_on_ = false;
    bool moe_cpu_cold_active_ = false;
    std::vector<MoeCpuColdLayerMap> moe_cpu_cold_layers_;
    std::vector<int> moe_cpu_cold_t2_holds_;
    CpuColdMissTracker moe_cpu_cold_tracker_;
    CpuColdStats moe_cpu_cold_stats_;
    uint16_t* h_cpu_x_rot_   = nullptr;   // pinned cached [cpu_max_m, H] BF16
    float*    h_cpu_topk_w_  = nullptr;   // pinned cached [cpu_max_m * top_k] FP32
    uint16_t* h_cpu_moe_out_ = nullptr;   // pinned cached [cpu_max_m, H] BF16
    void*     d_cpu_moe_out_ = nullptr;   // device [cpu_max_m, H] BF16
    std::unique_ptr<CpuColdMoePool> cpu_cold_pool_;

    // Async Tier-2 prefix-cache capture (Issue #34): D2D stage mutable recurrent states (~68 MiB) on CCS,
    // then stream mutable + append-only [0..len) KV via BCS DMA into pinned host RAM in parallel with decode.
    struct PendingAsyncSnap {
        bool active = false;
        int len = 0;
        bool has_mtp = false;
        int32_t mtp_next_token = -1;
        size_t total_bytes = 0;
        size_t extra_bytes = 0;
        Q4PrefixCache* cache = nullptr;
        std::vector<int32_t> tokens;
        int split_len = 0;
        std::vector<Qwen4ImageKey> images;
        bool extra_has_dflash = false;
        std::function<void(const uint8_t*, Q4PrefixEntry&)> finish_extra;
    };
    struct BackgroundSnap {
        std::thread thread;
        std::mutex mu;
        bool done = false;
        bool failed = false;
        std::shared_ptr<Q4PrefixEntry> entry;
        Q4PrefixCache* cache = nullptr;
        int len = 0;
        bool has_mtp = false;
        bool has_dflash = false;
        int split_len = 0;
        int32_t mtp_next_token = -1;
        std::vector<int32_t> tokens;
        std::vector<Qwen4ImageKey> images;
        GdnStateDtype gdn_dtype = GdnStateDtype::F32;
    };
    void* d_snap_mutable_ = nullptr;
    size_t d_snap_mutable_cap_ = 0;
    uint8_t* h_snap_pinned_ = nullptr;
    size_t h_snap_pinned_cap_ = 0;
    bool snap_async_disabled_ = false;
    PendingAsyncSnap pending_snap_;
    BackgroundSnap bg_snap_;
    Q4RankSnapshot build_rank_snapshot_from_pinned(int len, bool has_mtp) const;
    void join_background_snapshot(bool publish);
    void publish_completed_snapshot();

    Qwen4Engine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir,
                const std::string& ngram_path = "", int max_seq = 32768, int max_batch = 1024,
                int tp_rank = 0, int tp_size = 1, const SafetensorsStore* shared_st = nullptr,
                const MoeCacheOptions& moe_cache = MoeCacheOptions{}, Q4KvLayout kv_layout = Q4KvLayout{},
                int layer_begin = 0, int layer_end = -1,
                bool kv_unified = false, size_t kv_pool_bytes = 0,
                int max_decode_batch = 8);
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    int moe_slots_ = 0;                   // total slots over all classes (0: every expert resident)
    bool moe_stock_resident_ = false;      // all experts loaded in the stock monolithic layout (moe_slots_ == 0)
    bool moe_global_ = true;
    bool moe_rrip_ = false;
    MoeStats moe_stats_;
    std::string moe_cache_summary() const;
    VramBreakdown vram_breakdown(int device_idx, uint64_t vision_vram_bytes = 0, uint64_t drafter_vram_bytes = 0) const;

    void setup_tp_peers(const std::vector<void*>& peer_recv_ptrs,
                        const std::vector<void*>& peer_flag_ptrs,
                        const std::vector<void*>& peer_mixed_ptrs,
                        const std::vector<void*>& peer_state_ptrs,
                        bool use_peer_p2p);
    void setup_tp_host(void* h_recv, void* h_flags, void* h_ag, int ag_stride);
    void enqueue_tp_allreduce(void* buf, int M);
    // --tp-collective-dtype int8: prefill (M > 32) all-reduces and SP RS/AG send INT8 + per-128 FP32 scales. Set once
    // before any graph is recorded; throws when the rank cannot run it (TP != 2, H % 128, old kernel pack).
    void set_tp_prefill_int8(bool on);
    bool tp_prefill_int8() const { return tp_prefill_int8_; }
    void tp_reduce_scatter_rows(void* buf, int M);
    void tp_all_gather_rows(void* src, void* peer_table, int M, int row_elems);
    void copy_host_stage_from(const Qwen4Engine& src, int M);
    void prepare_forward_batch_cl(int M, int bucket, bool compute_lm_head, bool is_verify, bool replayable_overlap = false);
    void submit_prepared_forward_cl();
    void finish_forward_batch_sync(int M, bool compute_lm_head, bool is_verify, int* out_next_tokens, float* dump_last_logits,
                                   bool group_recovers = false);
    void submit_commit_async(int n_commit, int verify_row = 0);
    void finish_commit_sync();
    void ts_dump_commit(int n_commit, std::chrono::steady_clock::time_point t0);
    uint32_t read_tp_err() const;
    void reset_tp_sync_state();

    void attach_loop_adapter(const std::string& kernel_dir, const std::string& loop_dir, int loop_depth);
    void warmup_graphs(int max_verify_m, bool include_topk);
    bool has_loop_adapter() const { return loop_.enabled; }
    int loop_depth() const { return loop_.num_passes; }
    const std::string& loop_sha256() const { return loop_.sha256; }
    bool loop_zero_gates() const { return loop_.zero_gates; }
    void reset_state();
    void set_vision_context(const Qwen4VisionContext& ctx);
    void clear_vision_context();
    size_t rank_snapshot_bytes(int len, bool include_mtp) const;
    size_t prefix_snapshot_bytes(int len, bool include_mtp) const;
    Q4RankSnapshot capture_rank_snapshot(int len, bool include_mtp);
    void restore_rank_snapshot(const Q4RankSnapshot& snap, const std::vector<int32_t>& tokens);
    std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp);
    void restore_prefix_entry(const Q4PrefixEntry& entry);
    // Tier-2 mid-prompt checkpoint: the snapshot capture_prefix_entry takes at the end of a prompt, at the
    // exact interior prefix prompt[0 .. len) (0 < len < prompt.size()) instead. Restoring it and prefilling
    // from `len` continues the same chunk sequence a cold prefill that splits at `len` runs, so the result
    // is bit-identical to that cold run.
    std::shared_ptr<Q4PrefixEntry> capture_prefix_prefix(const std::vector<int32_t>& prompt, int len, bool include_mtp);
    bool begin_async_rank_snapshot(int len, bool include_mtp, size_t extra_bytes = 0);
    Q4RankSnapshot finish_async_rank_snapshot();
    void cancel_async_rank_snapshot() noexcept;
    void enqueue_async_prefix_entry(Q4PrefixCache& cache, std::vector<int32_t> tokens, bool include_mtp,
                                    int split_len = 0, std::vector<Qwen4ImageKey> images = {}, int mtp_next_token = -1);
    uint8_t* enqueue_async_prefix_entry_with_tail(Q4PrefixCache& cache, std::vector<int32_t> tokens, bool include_mtp,
                                                  int split_len, std::vector<Qwen4ImageKey> images, int mtp_next_token,
                                                  size_t extra_bytes,
                                                  std::function<void(const uint8_t*, Q4PrefixEntry&)> finish_extra = {});
    void set_async_prefix_finish_extra(std::function<void(const uint8_t*, Q4PrefixEntry&)> finish_extra,
                                       bool has_dflash = false);
    void cancel_async_prefix_entry() noexcept;
    void flush_async_prefix_entry(bool wait = true);
    void sync_prefix_cache_for_lookup(Q4PrefixCache& cache, const std::vector<int>& prompt, bool need_mtp,
                                      bool need_dflash, int req_split,
                                      std::span<const Qwen4ImageKey> images, GdnStateDtype dtype);
    void init_slot_pool(int max_slots);
    void select_slot(int slot_id);
    void reset_slot(int slot_id);
    bool kv_unified() const { return kv_unified_; }
    GdnStateDtype gdn_state_dtype() const { return gdn_state_dtype_; }
    void set_kv_evict_callback(std::function<bool()> cb) { kv_evict_idle_cb_ = std::move(cb); }
    void ensure_slot_kv_capacity(int slot_id, int needed_tokens);
    size_t reclaim_slot_kv(int slot_id);
    int slot_mapped_kv_tokens(int slot_id) const {
        if (!kv_unified_ || slot_id < 0 || slot_id >= (int)slots_.size()) return max_seq_;
        return slots_[slot_id].mapped_kv_tokens;
    }
    // Largest prompt + generation (tokens) one request can hold with the pool to itself, chunk-exact.
    int kv_pool_capacity_tokens() const;
    // Live free tokens available right now in the unified KV pool for a new sequence; -1 when the pool is off.
    int kv_pool_free_tokens() const;
    // Chunks slot `slot_id` holds once it covers `tokens` positions; `fresh` = after a reset (no pages kept).
    uint64_t kv_slot_commit_chunks(int slot_id, int tokens, bool fresh) const;
    // Whether `incoming` fits next to `active` for their whole lives (see kv_pool_admission.hpp).
    KvAdmitVerdict kv_pool_admit(std::span<const KvSlotTarget> active, const KvSlotTarget& incoming) const;
    // Verdict for one request of `tokens` positions with the pool to itself.
    KvAdmitVerdict kv_pool_alone(int tokens) const;
    size_t kv_pool_chunk_bytes() const { return l0_.vmem_chunk_bytes(); }
    void copy_slot_mtp_h(int slot_id, int n_rows);
    void forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                             int* out_next_tokens, bool compute_topk = true, bool verify = false);
    void enqueue_multi_slot_step_body(const int* slot_ids, const int* positions, int M, bool compute_topk, bool verify);
    void gather_multi_slot_host_inputs(const int* slot_ids, const int* tok_ids, const int* positions, int M, bool verify = false);
    void prepare_multi_slot_cl(const int* slot_ids, const int* positions, int M, bool compute_topk, bool verify = false);
    void submit_prepared_multi_slot_cl();
    void submit_multi_slot_async(const int* slot_ids, const int* positions, int M, bool compute_topk, bool verify = false);
    void finish_multi_slot_sync(int M, int* out_next_tokens);

    // Forward a batch of M tokens starting at positions[0] (must be contiguous!).
    // Updates token_history_ automatically when !is_verify; for verify, caller commits via commit_accepted().
    // compute_topk=false skips the GPU top-64 (greedy callers); read_topk_logits then recomputes it.
    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool is_verify = false,
                       bool compute_topk = true);
    // Resumable layer-sliced prefill for one contiguous token chunk over layers [layer_start, layer_stop).
    // Preserves flushed d_hc_state_, positions, PLE input, and DFlash taps in dedicated stash buffers across
    // interleaved decode steps. Full-range [0, cfg_.num_layers) delegates directly to forward_batch (0 stash bytes).
    void prefill_chunk_layer_slice(const int* tok_ids, const int* positions, int M,
                                   int layer_start, int layer_stop,
                                   int* out_next_tokens, bool compute_lm_head = true,
                                   float* dump_last_logits = nullptr,
                                   bool compute_topk = true);
    void abort_prefill_layer_slice() noexcept {
        slice_in_flight_ = false;
        slice_slot_ = -1;
        slice_M_ = 0;
        slice_next_layer_ = 0;
        slice_bucket_ = 0;
        slice_mrope_active_ = false;
    }
    bool prefill_layer_slice_in_flight() const noexcept { return slice_in_flight_; }
    size_t prefill_slice_stash_bytes() const noexcept {
        return d_slice_hc_stash_bytes_ + d_slice_ple_stash_bytes_ +
               d_slice_positions_bytes_ + d_slice_mrope_pos_bytes_ +
               d_slice_dflash_taps_stash_bytes_;
    }
    bool can_layer_major_prefill() const;
    // Hint the next prefill chunk so forward_batch can overlap CPU embed + PLE gather into the alternate staging bank
    // while the GPU executes the current chunk. Consumed by the next forward_batch call.
    void set_next_prefill_hint(const int* full_prompt, int full_prompt_len, int next_pos0, int next_M) {
        next_prefill_hint_ = {full_prompt, full_prompt_len, next_pos0, next_M};
    }
    int forward_prefill_layer_major(const int* tok_ids, int pos0, int n_tokens, int chunk_size,
                                    int* out_next_token, bool compute_lm_head, float* dump_last_logits,
                                    bool compute_topk = false,
                                    const std::function<bool()>& should_abort = nullptr,
                                    bool feed_mtp = false);

    // Commit n_commit accepted tokens (1 <= n_commit <= M_verify) onto GDN S_state, GDN conv_ring, PLE ring, and token_history_!
    // defer (XE_ASYNC_COMMIT): a commit that replays its graph is left in flight; the next sync of the replay
    // queue completes it, and the next write to the host stage waits for it. Partial MoE-cache engines replay
    // commit lists by default (XE_PARTIAL_COMMIT_GRAPH=0 opts out, commit_graph_replay_ok()); without graph replay
    // it runs eagerly.
    struct CommitSlot {
        int slot_id = 0;
        const int* tok_ids = nullptr;
        int pos0 = 0;
        int n_commit = 0;
        int verify_row = 0;
    };
    void commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer = false, int verify_row = 0);
    bool can_commit_verify_batch(int n_slots) const;
    void commit_verify_batch(const CommitSlot* items, int n_slots, bool defer = false);
    void enqueue_commit_batch_body(int n_slots);
    ze_command_list_handle_t get_or_record_commit_batch_graph(int n_slots);
    // Waits for every deferred replay-queue submission (session end).
    void drain_deferred() { l0_.drain_deferred(); }
    void sync_replay_queue() { l0_.sync_queue(); }
    uint64_t graph_records() const { return l0_.records_; }

    // Native MTP step (M >= 1 for step 0 feeding accepted tokens, M=1 for chained draft steps 1..K-1)
    // Uses XeBit4 shadow lm_head for fast drafting (~0.99 ms/step) while target stays exact BF16!
    void mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h,
                     int* out_next_tok, bool compute_lm_head = true, bool compute_topk = true);
    // One slot's inputs for batched multi-slot MTP drafting (mtp_forward_slots).
    struct MtpSlotRequest {
        int slot_id = 0;
        int state_lane = 0;         // index into d_mtp_h_ [0 .. max_decode_batch_ - 1]
        const int* tok_ids = nullptr;
        const int* positions = nullptr;
        int n_rows = 0;
        bool compute_lm_head = true;
    };
    bool mtp_batch_draft_enabled() const { return mtp_batch_draft_; }
    // read_mtp_logits expands compact EXL3 rows back to the target host stride.
    // Other short heads keep the conservative serial-draft fallback.
    int mtp_batch_host_stride() const { return exl3_draft_cols_ ? cfg_.vocab_size : mtp_draft_vocab(); }
    int mtp_draft_vocab() const {
        if (exl3_draft_cols_) return exl3_draft_cols_;
        return has_shadow_lm_head_ ? lm_head_draft_.N : vocab_local_;
    }
    void enqueue_mtp_slots_body(const MtpSlotRequest* reqs, int num_slots, const int* flat_positions,
                                int M_tot, bool from_target_h, bool compute_topk);
    // Batched multi-slot native MTP forward (XE_MTP_BATCH_DRAFT=1): runs MTP projections, HC, MoE,
    // mixer, and lm_head ONCE across all num_slots slots (M_tot <= 16), with per-slot MTP KV/indexer state.
    // out_next_tokens (if non-null) receives the greedy argmax token for each slot with compute_lm_head==true
    // in compacted order [0 .. S_lmh - 1] (matching read_topk_logits / read_all_logits rows 0..S_lmh-1).
    void mtp_forward_slots(const MtpSlotRequest* reqs, int num_slots, bool from_target_h,
                           int* out_next_tokens, bool compute_topk = true);

    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    // Single GPU only (a TP rank holds a vocabulary shard): the 64 largest logits of row 0 of the most recent LM-head
    // result (as read_topk_logits), the softmax mass the CPU top-p sampler sums over the whole vocabulary at this
    // temperature and whether the row holds a NaN (kernels/xe2_ops.cl logit_mass_f32_stage1/2), for
    // Sampler::sample_nucleus_from_topk.
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    // The draft head writes only this prefix of the shared logits buffer.
    // Its tail can still contain target logits from the previous verify.
    int read_mtp_logits(float* dst, int rows = 1) {
        if (dst == nullptr || rows < 1 || rows > max_decode_batch_)
            throw std::invalid_argument("read_mtp_logits: invalid destination or row count");
        const int n = q4_mtp_logit_count(has_shadow_lm_head_ || exl3_draft_cols_ > 0,
                                         mtp_draft_vocab(), vocab_local_, cfg_.vocab_size);
        const float* src = static_cast<const float*>(d_logits_);
        for (int r = 0; r < rows; ++r) {
            l0_.d2h(dst + (size_t)r * (size_t)cfg_.vocab_size,
                    src + (size_t)r * (size_t)n, (size_t)n * sizeof(float));
        }
        l0_.sync();
        return n;
    }
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
        l0_.sync();
    }
    // Scores rows [row0, row0 + rows) of the most recent non-verify prefill forward through the final
    // Hyper-Connection mixer and LM head. rows <= max_decode_batch_; the device logits buffer is decode-sized.
    void read_prefill_logits_rows(int row0, int rows, float* dst);
    // Opt-in XE_LOG_UNIQUE_EXPERTS=1 telemetry for the most recently completed forward pass.
    int last_unique_experts_mean() const { return ue_last_mean_; }
    int last_unique_experts_min() const { return ue_last_min_; }
    int last_unique_experts_max() const { return ue_last_max_; }
    int last_unique_experts_layers() const { return ue_last_layers_; }
    // Full-vocab FP32 logits of ONE row of the most recent LM-head result (row < M), without copying
    // the other rows. Rows are vocab_local_-strided, exactly as topk_f32_stage1 indexes them.
    void read_logits_row(int row, float* dst);
    void enqueue_logits_row(int row, float* dst); // the copy of read_logits_row, without the sync

    // DFlash-2 drafter context: after the attention HC of layer L+1, copy the HC-mixed rows
    // d_mixed_ [M, H] into tap slot j of dflash_taps_ [n_taps][max_batch_][H] BF16 for target layer
    // target_layer_ids[j] (feat_tap=1). Must run before the first forward so every recorded graph copies taps.
    // d_mixed_ is identical on every TP rank, so each drafter GPU taps its own (no cross-GPU copy).
    void enable_dflash_taps(const std::vector<int>& target_layer_ids);
    int dflash_tap_stride() const { return dflash_tap_stride_ > 0 ? dflash_tap_stride_ : max_batch_; }
    bool dflash_layer_major_prefill() const;
    void* dflash_taps_ = nullptr;
    std::vector<int> dflash_tap_slot_; // [num_layers]: slot copied after layer l's attention HC, -1 = none
    int dflash_tap_stride_ = 0;       // rows per tap slot (max_batch_; enlarged for DFlash layer-major groups)

private:
    void load_kernels(const std::string& kernel_dir);
    void load_i8_tier_kernels();
    void load_exl3_kernels();
    void load_multislot_kernels();
    void load_config_and_weights(const std::string& model_dir, const std::string& ngram_path, const SafetensorsStore* shared_st = nullptr);
    void alloc_scratch_and_kv();
    uint16_t* cur_emb_stage() const { return active_stage_bank_ ? h_emb_prefetch_ : h_emb_stage_; }
    uint16_t* cur_ple_stage() const { return active_stage_bank_ ? h_ple_prefetch_ : h_ple_stage_; }
    int*      cur_pos_stage() const { return active_stage_bank_ ? h_pos_prefetch_ : h_pos_stage_; }
    void ensure_prefetch_stage();
    void prefetch_next_chunk(PrefillPrefetchHint hint, int M, bool is_verify, bool compute_lm_head);
    void invalidate_prefill_prefetch() noexcept { prefetch_ready_bank_ = -1; next_prefill_hint_ = {}; active_stage_bank_ = 0; }
    void gather_host_inputs(const int* tok_ids, int pos0, int M, bool commit_hist);
    void stage_commit_positions(const int* tok_ids, int pos0, int n_commit);
    void launch_bf16_linear(void* x, void* w, void* out, int M, int N, int K, bool exact_m1 = false);
    void launch_ple_linear(void* x, void* w, void* out, int M, int N, int K, bool exact_m1 = false);
    // M >= 2 and C % 4 == 0 uses the token-parallel 4-wide grid. M == 1 stays one channel per thread.
    void launch_ple_conv(void* gv, void* gvn, void* w, void* ring, void* hc, void* pos,
                         int M, int C, int commit_ring, int commit_only);
    bool linear_writes_actq8_d_xi8(const Q4Linear& lin, int M, void* x_prerot, bool exact_m1) const;
    void launch_linear(const Q4Linear& lin, void* x, void* out, int M, void* x_prerot = nullptr, bool exact_m1 = false,
                       void* pre_xi8 = nullptr, void* pre_sx = nullptr);
    // launch_linear's W8A16 INT8 tier path (q4_is_i8_tier): rotates x itself for int8_had128 unless x_prerot
    // already holds FWHT128(signs * x). M <= 16 decode, M > 16 prefill. K % 128 == 0, N % 16 == 0.
    bool i8_tier_uses_w8a8_pre(const Q4Linear& lin, int M) const;
    void launch_i8_tier_linear(const Q4Linear& lin, void* x, void* out, int M, void* x_prerot,
                               void* pre_xi8 = nullptr, void* pre_sx = nullptr);
    void launch_exl3_linear(const Q4Linear& lin, void* x, void* out, int M, bool exact_m1 = false);
    struct Q4RsFuse {
        void* dst = nullptr;
        void* err_flag = nullptr;
        int row0 = 0;
        int rows = 0;
        bool* fused = nullptr;
    };
    void launch_exl3_moe(const Q4LayerWeights& lw, void* x, void* out, int M, bool exact_m1 = false,
                         bool grp_ready = false, int grp_mode = 0, int grp_stride = 0,
                         const void* ids_override = nullptr, const Q4RsFuse* rs = nullptr);
    void launch_exl3_lm_head_logits(void* h_rows, void* out_f32, int M, int draft_cols = 0);
    // Returns rot_out when the INT8 decode HC also wrote FWHT-128(rot_signs * mixed_out) there, else nullptr.
    void* launch_hc(const Q4HyperConn& hc, void* hc_state, void* prev_blk, void* prev_inj,
                    bool has_prev, void* mixed_out, void* inj_out, int M, bool ar_in = false,
                    void* rot_out = nullptr, void* rot_signs = nullptr, bool exact_m1 = false);
    void launch_moe(const Q4LayerWeights& lw, void* x, void* out, int M, bool x_rot_ready = false,
                    bool exact_m1 = false, int expert_row_base = 0, const Q4RsFuse* rs = nullptr);
    // Bucket the P routed pairs by expert into d_moe_tiles_ / d_moe_ntiles_ / d_moe_perm_ (and d_moe_inv_perm_ when
    // inv_perm). E + 1 <= 513 runs the stable multi-work-group sort; larger E falls back to the global-atomic kernels.
    void launch_moe_bucket(int P, int tile_sz, bool inv_perm);
    static constexpr int kMoeBucketChunk = 2048;  // Q4_BUCKET_CHUNK in kernels/qwen4_moe_kernels.cl
    void launch_dense_mlp(const Q4LayerWeights& lw, void* x, void* out, int M, bool exact_m1 = false);
    // MoE cache (moe_slots_ > 0). Order in launch_moe: router -> moe_cache_route (D2H ids + host sync, LRU plan,
    // slot ids / perm / tiles up) -> shared expert (overlaps the BCS expert copies) -> moe_cache_wait_loads ->
    // routed kernels on slot ids (decode) or moe_cache_prefill (waves of <= K experts).
    // XE_MOE_ROUTE_OVERLAP=1 (decode, standalone shared expert): router -> moe_cache_route_begin (D2H ids + event) ->
    // shared expert -> moe_cache_route_finish (wait that event only, plan, copies, slot ids) -> wait_loads -> routed.
    // Same kernels on the same inputs in both orders (src/qwen4_moe_route_order.hpp).
    void init_moe_cache();
    void moe_h2d_init_expert(const MoeClass& mc, int model_layer, int expert, int dst_slot, std::vector<uint8_t>& stage_buf);
    void moe_cache_route(const Q4LayerWeights& lw, int M, bool defer_loads = false, bool cpu_cold = false, void* x_in = nullptr);
    // Overlapped order (XE_MOE_ROUTE_OVERLAP=1): _begin queues the ids D2H plus a barrier event, the caller queues the
    // slot-independent shared expert, _finish waits for that event only, plans, issues the copies and uploads slot ids.
    void moe_cache_route_begin(const Q4LayerWeights& lw, int M, bool cpu_cold = false, void* x_in = nullptr);
    void moe_cache_route_finish(const Q4LayerWeights& lw, int M, bool cpu_cold = false);
    void moe_cache_plan_decode(const Q4LayerWeights& lw, int M, bool defer_loads, bool cpu_cold,
                               std::chrono::steady_clock::time_point t0,
                               std::chrono::steady_clock::time_point t1);
    void moe_cpu_cold_finish(void* out, int M, int H);
    void moe_cpu_cold_release_holds_noexcept() noexcept;
    void moe_cache_flush_deferred_loads();
    void moe_cache_wait_loads();
    void check_not_poisoned() const;
    void moe_cache_rollback_on_error() noexcept;
    void recover_step_on_error(bool sync_replay_queue = false) noexcept;
    void recover_multi_slot_on_error() noexcept;
    void moe_cache_begin_forward(const Q4LayerWeights& lw, int M);
    void moe_cache_issue_one_load(MoeClass& mc, const MoeLoad& ld, size_t load_idx, bool via_bcs, bool prefill,
                                  ze_event_handle_t signal, const uint8_t* const* src_tbl);
    void moe_cache_issue_loads(MoeClass& mc, const std::vector<MoeLoad>& loads, bool via_bcs, bool prefill, ze_event_handle_t signal,
                               const uint8_t* const* src_tbl = nullptr);
    void moe_cache_issue_decode_loads(MoeClass& mc, const std::vector<MoeLoad>& loads);
    void moe_cache_stage_prefill_wave(MoeClass& mc, int layer, const std::vector<MoeLoad>& loads, int wave_idx, int fence,
                                     bool via_bcs, const std::vector<uint8_t>& warm_admit, int last_ring_wave[2]);
    void moe_build_classes(const std::vector<std::vector<int>>& groups, const std::vector<int>& slots, bool global, bool rrip);
    void moe_kv_lend_init();
    void moe_kv_lend_grow();
    void moe_kv_lend_reclaim(uint64_t need_chunks);
    void moe_hot_init(const std::vector<std::string>& layer_sigs);
    void moe_hot_save(const char* when) noexcept;
    bool moe_canary(std::string& why);
    void moe_cache_prefill(const Q4LayerWeights& lw, void* x, int M, int I, bool use_t128);
    void moe_cache_prefill_exl3(const Q4LayerWeights& lw, void* x, int M, int I);
    // Tile GEMM kernel of one XeBit3 / XeBit4 routed projection. The bucket pass emits a single
    // tile size for both projections, so a tile is only used when each projection has a kernel
    // for it.
    ze_kernel_handle_t moe_tile_kernel(const Q4MoE& m, bool use_t128) const {
        if (m.bits == 3) {
            static const bool tile_r32 = env_flag_default_on("XE_MOE_TILE_R32");
            if (tile_r32 && l0_.arch_tag_ == "acm_g10") {
                ze_kernel_handle_t kr = use_t128 ? k_moe_w3a8_tile128_r32_ : k_moe_w3a8_tile64_r32_;
                if (kr != nullptr) return kr;
            }
            return use_t128 ? k_moe_w3a8_tile128_ : k_moe_w3a8_tile64_;
        }
        return use_t128 ? k_moe_w4a8_tile128_ : k_moe_w4a8_tile64_;
    }
    // Work-group column coverage of the routed tile prefill kernel. DG2 SG8 W3A8
    // uses 16 subgroups x 16 columns = 256 columns per work-group; Xe2 and the
    // W4A8 kernels keep 128.
    uint32_t moe_tile_grid_x(const Q4MoE& m, uint32_t tiles) const {
        if (m.bits == 3 && l0_.arch_tag_ == "acm_g10")
            return tiles * (uint32_t)((m.N + 255) / 256);
        return tiles * (uint32_t)((m.N + 127) / 128);
    }
    // Tile-128 kernel of one routed projection of any tier, or nullptr when it has none.
    ze_kernel_handle_t moe_tile128_kernel(const Q4MoE& m) const {
        if (q4_is_i8_tier(m)) return k_i8_moe_pre_t128_;
        return moe_tile_kernel(m, true);
    }
    // Wave 5B: eligibility check and dispatcher for fused XeBit3 gate_up + SiLU*up + FWHT-128 + INT8 actq8.
    bool moe_w3a8_fused_gu_ok(const Q4MoE& eg, const Q4MoE& ed, int I_exp, bool use_t128) const {
        static const bool no_moe_fused_gu = env_flag_on("XE_NO_MOE_FUSED_GU");
        if (no_moe_fused_gu || !use_t128 || q4_is_i8_tier(eg) || q4_is_i8_tier(ed)) return false;
        if (eg.bits != 3 || ed.K != I_exp || eg.N != 2 * I_exp || (eg.K & 63) != 0) return false;
        if (I_exp == 640) return k_moe_w3a8_gu_silu_i640_ != nullptr;
        if (I_exp == 512) return k_moe_w3a8_gu_silu_i512_ != nullptr;
        return false;
    }
    void launch_moe_w3a8_fused_gu(int I_exp, uint32_t max_tiles,
                                  void* xi8, void* sx, const Q4MoE& eg, void* ed_signs,
                                  void* tiles, void* ntiles, void* out_xi8, void* out_sx, int P);
    // T7 DG2 SG8 XeBit3 row-set long-M path (kept as fallback-capable helpers for resident,
    // cached-wave and layer-major prefill). Shape/gating is DG2-only and opt-in:
    // XE_MOE_ROWSET=1 enables it at M>=64, XE_MOE_ROWSET_MIN_M selects a positive threshold,
    // and XE_NO_MOE_ROWSET=1 forces it off (default after the A770M A/B: no win/regression).
    bool moe_rowset_layer_ok(const Q4MoE& eg, const Q4MoE& ed, int I) const;
    bool moe_rowset_active(const Q4MoE& eg, const Q4MoE& ed, int M, int I) const;
    void launch_moe_rowset_route(const void* ids, int M, int top_k, int E);
    void launch_moe_rowset_quant(const void* x, const void* signs, int K, int tpc, int tok0,
                                 uint32_t n_tok, void* xq, void* xd);
    void launch_moe_rowset_silu_quant(const void* gu, const void* signs, int I, int tpc,
                                      uint32_t n_rows, const void* pair_map, void* xq, void* xd);
    void launch_moe_rowset_pack(const void* xq, const void* xd, int tpc, int n_used, int ne11,
                                int n_cols, int K, uint32_t tile_bound, int out_row_stride,
                                const void* pairs, const void* tiles, const void* ntiles,
                                void* oq, void* od, void* oo);
    void launch_moe_rowset_gemm(const Q4MoE& m, uint32_t tile_bound, const void* oq, const void* od,
                                const void* oo, const void* tiles, const void* ntiles,
                                void* dst, int K);
    void launch_moe_rowset_resident(const Q4LayerWeights& lw, void* x, int M, int I,
                                    const Q4MoE& eg, const Q4MoE& ed);
    // launch_linear's XeBit4 decode path, which reads x FWHT-128-rotated (from x_prerot or its own rotation).
    bool linear_takes_prerot(const Q4Linear& lin, int M) const {
        if (q4_is_i8_tier(lin) && lin.had_block == 128) {
            return M >= 1 && M <= 16 && (lin.K & 127) == 0 && lin.K <= 8192;
        }
        if (use_xmx_dense_ && lin.bits == 4 && M >= 1 && M <= 16 && (lin.N & 3) == 0 && (lin.K & 127) == 0 && lin.K <= 8192) {
            return true;
        }
        return lin.bits == 4 && M >= 1 && M <= minv_m_max_ && !use_dpas_m1_ && (lin.K & 127) == 0 && lin.K <= 8192;
    }
    bool hc_m16_single_pass_ok(const Q4HyperConn& hc) const {
        if (no_m16_single_pass_ || !use_w8a16_hc_) return false;
        static const bool force_hc_sk8 = (std::getenv("XE_HC_SK8") != nullptr &&
                                          std::atoi(std::getenv("XE_HC_SK8")) != 0);
        if (force_hc_sk8) return false;
        const bool g32 = q4_is_vnni_g32_i8(hc.down_proj) && q4_is_vnni_g32_i8(hc.up_proj);
        if (g32) {
            if (k_hc_down_w8g32_dec_sk4_m16_ == nullptr || k_hc_up_w8g32_dec_fast_sk4_m16_ == nullptr) return false;
        } else {
            if (no_hc_sk4_m8_) return false;
            if (k_hc_down_w8a16_dec_sk4_m16_ == nullptr || k_hc_up_w8a16_dec_fast_sk4_m16_ == nullptr) return false;
            if (!q4_is_vnni_row_i8(hc.down_proj) || !q4_is_vnni_row_i8(hc.up_proj)) return false;
        }
        const bool hc_fused = ((cfg_.hidden_size & 127) == 0 && cfg_.hidden_size <= 4096 &&
                               (cfg_.hc_lowrank == 256 || cfg_.hc_lowrank == 320));
        return hc_fused && ((hc.down_proj.K >> 5) & 3) == 0 && (cfg_.hidden_size & 31) == 0;
    }
    bool moe_m16_single_pass_ok(const Q4LayerWeights& lw) const {
        if (no_m16_single_pass_ || cfg_.num_experts == 0) return false;
        if (k_moe_group_m16_ == nullptr) return false;
        const int H = cfg_.hidden_size;
        const int I = lw.sh_down.K;
        const auto& eg = lw.exp_gate_up;
        const auto& ed = lw.exp_down;
        const bool top8 = (cfg_.top_k == 8 && cfg_.num_experts == 256);
        if (top8 && k_router_group_m16_ == nullptr) return false;
        if (!top8 && (k_router_gen_ == nullptr || kMaxSingleVerifyM * cfg_.top_k > 256)) return false;
        if (eg.is_exl3) {
            return lw.exp_exl3_up.is_exl3 && ed.is_exl3;
        }
        const bool fold_sh = (std::getenv("XE_NO_MOE_SH_FOLD") == nullptr &&
            eg.bits == 4 && ed.bits == 4 && lw.sh_gate_up.bits == 4 && lw.sh_down.bits == 4 &&
            lw.sh_gate_up.K == eg.K && lw.sh_gate_up.N == 2 * I &&
            lw.sh_down.K == ed.K && lw.sh_down.N == ed.N &&
            (lw.sh_gate_up.signs ? lw.sh_gate_up.signs : signs_by_k_.at(lw.sh_gate_up.K)) ==
            (eg.signs ? eg.signs : signs_by_k_.at(eg.K)) &&
            (lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K)) ==
            (ed.signs ? ed.signs : signs_by_k_.at(ed.K)));
        if (fold_sh) {
            return moe_bf16_xmx_ > 0 && (eg.K & 127) == 0 && (ed.K & 127) == 0 &&
                   k_moe_x4_gu_bf16_xmx_grp_m16_ != nullptr && k_moe_x4_dn_bf16_xmx_grp_m16_ != nullptr;
        }
        const bool eg_i8 = q4_is_i8_tier(eg);
        const bool ed_i8 = q4_is_i8_tier(ed);
        return moe_grp_verify_ && moe_dec_fast_ && top8 && !eg_i8 &&
               eg.bits == 4 && eg.K == H && eg.N == 2 * I &&
               (I & 15) == 0 && (ed.N & 15) == 0 && (eg.K & 127) == 0 && (ed.K & 127) == 0 &&
               k_moe_x4_gu_bf16_xmx_grp_routed_m16_ != nullptr &&
               ((!ed_i8 && ed.bits == 4 && k_moe_x4_dn_bf16_xmx_grp_routed_m16_ != nullptr) ||
                (ed_i8 && k_i8_moe_dec_ != nullptr));
    }
    bool hc_can_fuse_rot(const Q4HyperConn& hc, int M, bool allow_m16 = false) const {
        if (!hc_rot_fuse_ || M < 1) return false;
        if (M > 8) return allow_m16 && M <= kMaxSingleVerifyM && hc_m16_single_pass_ok(hc);
        if (!q4_is_vnni_hc_i8(hc.down_proj) || !q4_is_vnni_hc_i8(hc.up_proj)) return false;
        const bool g32 = q4_is_vnni_g32_i8(hc.down_proj) && q4_is_vnni_g32_i8(hc.up_proj);
        const bool w8a16 = g32 ? (use_w8a16_hc_ && has_hc_g32_kernels())
                               : (use_w8a16_hc_ && k_hc_down_w8a16_dec_sk_ != nullptr && k_hc_up_w8a16_dec_f_ != nullptr);
        const bool hc_fused = ((cfg_.hidden_size & 127) == 0 && cfg_.hidden_size <= 4096 &&
                               (cfg_.hc_lowrank == 256 || cfg_.hc_lowrank == 320));
        return w8a16 ? hc_fused : (!g32 && hc_fast_ && cfg_.hidden_size == 2048 && cfg_.hc_lowrank == 256);
    }
    // Signs of the rotation the attention HC should fuse (the block's first FWHT128-rotated linear), or nullptr.
    void* attn_hc_rot_signs(const Q4LayerWeights& lw, int M, bool allow_m16 = false) const {
        const Q4Linear& first = lw.is_linear ? lw.in_proj_qkvz : lw.qkv_gate_proj;
        if (!hc_can_fuse_rot(lw.attn_hc, M, allow_m16) || !linear_takes_prerot(first, M) || first.K != cfg_.hidden_size) return nullptr;
        return first.signs ? first.signs : signs_by_k_.at(first.K);
    }
    bool m1_router_fuses_x_rot(const Q4LayerWeights& lw, int M) const {
        if (M != 1 || cfg_.num_experts == 0) return false;
        if (env_flag_on("XE_NO_MOE_ROUTER_FUSE") || env_flag_on("XE_NO_BF16_FAST")) return false;
        if (k_router_gemv_m1_ == nullptr || d_router_cnt_ == nullptr) return false;
        if (cfg_.top_k != 8 || cfg_.num_experts != 256) return false;
        const int H = cfg_.hidden_size;
        if ((H & 127) != 0 || H < 1024 || H > 8192) return false;
        const auto& eg = lw.exp_gate_up;
        const auto& ed = lw.exp_down;
        const bool fold_sh = (!env_flag_on("XE_NO_MOE_SH_FOLD") && eg.bits == 4 && ed.bits == 4 &&
            lw.sh_gate_up.bits == 4 && lw.sh_down.bits == 4 &&
            lw.sh_gate_up.K == eg.K && lw.sh_gate_up.N == eg.N &&
            lw.sh_down.K == ed.K && lw.sh_down.N == ed.N &&
            (lw.sh_gate_up.signs ? lw.sh_gate_up.signs : signs_by_k_.at(lw.sh_gate_up.K)) ==
            (eg.signs ? eg.signs : signs_by_k_.at(eg.K)) &&
            (lw.sh_down.signs ? lw.sh_down.signs : signs_by_k_.at(lw.sh_down.K)) ==
            (ed.signs ? ed.signs : signs_by_k_.at(ed.K)));
        const bool will_group = fold_sh && (moe_bf16_xmx_ >= 2);
        return !will_group && (eg.bits == 4 || eg.bits == 3) && eg.K == H;
    }
    // Signs of the rotation launch_moe applies to x (into d_moe_x_rot_), or nullptr.
    void* mlp_hc_rot_signs(const Q4LayerWeights& lw, int M, bool allow_m16 = false) const {
        if (cfg_.num_experts == 0) return nullptr;
        const Q4MoE& eg = lw.exp_gate_up;
        if (eg.is_exl3) {
            // Unpacked int8_had128 shared expert reuses MLP HC fused FWHT128 rotation (-40 launches/tok!).
            if (linear_takes_prerot(lw.sh_gate_up, M) && lw.sh_gate_up.K == cfg_.hidden_size &&
                hc_can_fuse_rot(lw.mlp_hc, M, allow_m16)) {
                return lw.sh_gate_up.signs ? lw.sh_gate_up.signs : signs_by_k_.at(lw.sh_gate_up.K);
            }
            return nullptr;
        }
        if (!hc_can_fuse_rot(lw.mlp_hc, M, allow_m16) || !(eg.bits == 4 || eg.bits == 3) || eg.K != cfg_.hidden_size) return nullptr;
        if (M > 8 && !moe_m16_single_pass_ok(lw)) return nullptr;
        // At M=1, qwen4_router_gemv_topk8_m1 rotates d_moe_x_rot_ in WG 64 without a global barrier.
        if (m1_router_fuses_x_rot(lw, M)) return nullptr;
        return eg.signs ? eg.signs : signs_by_k_.at(eg.K);
    }
    int depth_bucket(int pos_max) const {
        if (pos_max < 128)   return 0;
        if (pos_max < cfg_.qsa_index().first_sparse_pos()) return 1;
        if (pos_max < 8192)  return 2;
        if (pos_max < 32768) return 3;
        if (pos_max < 65536) return 4;
        return 5;
    }
    int bucket_splits(int b) const { return q4_bucket_splits(b); }
    int bucket_score_stride(int b) const {
        return qwen4_qsa_score_stride(b, max_seq_, cfg_.indexer_compress_ratio);
    }
    void launch_gdn_wy(void* S_state, int M, int Hk, int Hv, int commit_flag);
    void launch_gdn_wy_l2_pipe(const Q4LayerWeights& lw, int M, int Hk, int Hv, int c_qkv, int in_stride, int z_off, int ab_stride, int commit_flag, void* out_buf, int row0 = 0);
    void launch_qsa(const Q4LayerWeights& lw, void* x, void* out, int M, int bucket, void* x_prerot = nullptr,
                    const Q4QsaChunkShape& chunk = {}, bool exact_m1 = false, int row0 = 0,
                    bool cache_only = false, int layer_id = -1);
    // Runtime PEFT LoRA (--lora): y += scale * B @ (A @ x), FP32 exact. x is always the un-rotated
    // BF16 activation of the projection; helpers no-op when their projection rank is 0.
    void launch_lora_apply(const Q4LoraDevProj& proj, const void* x, void* dst, int M,
                           int dst_stride, int col_offset, float scale);
    void launch_lora_qkv(const Q4LayerWeights& lw, const void* x, int M);
    // QSA top-512 over `rows` score rows of `score_stride` floats (the stride the score kernel used).
    void launch_qsa_topk512(void* scores, void* positions, void* sel, int rows, int score_stride);
    void launch_lora_gdn_in(const Q4LayerWeights& lw, const void* x, int M);
    void launch_lora_attn_out(const Q4LayerWeights& lw, void* out, int M);
    void launch_lora_gdn_out(const Q4LayerWeights& lw, void* out, int M);
    void launch_lora_shared_gu(const Q4LayerWeights& lw, const void* x, int M);
    void launch_lora_shared_down(const Q4LayerWeights& lw, void* dst, int M);
    // QSA shape of the staged step; `replayable` is the form recorded into a cached command list.
    Q4QsaChunkShape step_qsa_shape(int M, int bucket, bool replayable, bool is_verify) const {
        const int max_g = (max_seq_ + cfg_.indexer_compress_ratio - 1) / cfg_.indexer_compress_ratio;
        const int decode_rows = q4_step_decode_rows(is_verify, max_decode_batch_);
        const int pos_max = (M > decode_rows) ? cur_pos_stage()[M - 1] : -1;
        const Q4QsaChunkShape exact = q4_qsa_chunk_shape(M, decode_rows, pos_max, max_g, cfg_.qsa_index());
        return replayable ? q4_qsa_replay_shape(exact, bucket, max_g) : exact;
    }
    void launch_qsa_output(const Q4LayerWeights& lw, void* out, int M, int width, bool fuse_had, bool exact_m1 = false);
    void launch_gdn_output(const Q4LayerWeights& lw, int M, int z_off, int in_stride, int Hv, bool fuse_had, void* out_buf = nullptr, bool exact_m1 = false);
    void enqueue_lm_head(void* h_final, int M, bool use_shadow_draft, bool compute_topk);
    // lm_head LoRA: logits += scale * B @ (A @ h) in FP32, then a fresh argmax over the corrected logits.
    void launch_lora_lm_head_delta(const void* h_final, int M, int eff_V);
    void launch_loop_entry(int pass_idx, void* A, void* S_prev, void* out_bf16, int rows);
    void launch_loop_mixer(int pass_idx, int mixer_idx, void* X_inout, void* S_prev, int rows);
    void ensure_prefill_slice_stash();
    void enqueue_step_body(int M, int bucket, bool compute_lm_head, bool is_verify, bool compute_topk,
                           bool replayable = false, int slice_layer_begin = -1, int slice_layer_end = -1);
    void enqueue_commit_body(int n_commit, int verify_row = 0);
    void enqueue_mtp_body(int M, int bucket, bool from_target_h, bool compute_lm_head, bool compute_topk);
    ze_command_list_handle_t get_or_record_m1_graph(int bucket, bool compute_topk);
    ze_command_list_handle_t get_or_record_verify_graph(int M, int bucket, bool compute_topk);
    ze_command_list_handle_t get_or_record_commit_graph(int n_commit, int verify_row = 0);
    ze_command_list_handle_t get_or_record_mtp1_graph(int bucket, bool compute_topk);
    ze_command_list_handle_t get_or_record_mtp0_graph(int M, int bucket, bool compute_topk);
};


// =========================================================================
// General Multi-GPU Tensor Parallelism Coordinator (--tp N, verified live on TP=2)
// Exposes the exact same interface as Qwen4Engine so run_qwen4_session works verbatim!
// =========================================================================
class Qwen4TPGroup {
public:
    std::vector<std::unique_ptr<L0Runtime>> l0s_;
    std::vector<std::unique_ptr<Qwen4Engine>> ranks_;
    Qwen4Config cfg_;
    int tp_size_ = 1;
    int max_seq_ = 32768;
    int max_decode_batch_ = 8;
    bool use_graph_replay_ = true;
    bool peer_p2p_ = false;
    bool tp_overlap_enabled_ = false;
    bool tp_overlap_serial_ = false;
    bool tp_full_overlap_ = false;
    bool tp_full_reported_ = false;
    void*  h_tp_recv_        = nullptr; // owned by l0s_[0] (shared L0 context)
    void*  h_tp_flags_       = nullptr;
    void*  h_tp_ag_          = nullptr;
    size_t h_tp_flags_bytes_ = 0;
    int    tp_ag_stride_     = 0;
    bool last_was_mtp_ = false;
    struct PendingGroupSnap {
        bool active = false;
        Q4PrefixCache* cache = nullptr;
        std::vector<int32_t> tokens;
        bool include_mtp = false;
        int32_t mtp_next_token = -1;
        int split_len = 0;
        std::vector<Qwen4ImageKey> images;
    } pending_group_snap_;
    std::vector<float> h_merged_topk_val_;
    std::vector<int>   h_merged_topk_idx_;

    // Bounded LRU cache of recorded TP=2 overlap prefill graphs (eliminates ~20-25 ms/chunk CL recording on chunks 1..N!).
    struct OverlapGraphKey {
        int M = 0;
        int slot = 0;
        int bkt0 = 0;
        int bkt1 = 0;
        Q4QsaChunkShape qsa0;
        Q4QsaChunkShape qsa1;
        int stage_bank = 0;
        bool lm_head = false;
        bool full = false;
        bool serial = false;
        bool use_int8 = false;
        bool dflash_taps = false;
        uint8_t gdn_state_dtype = 0;
        bool operator==(const OverlapGraphKey&) const = default;
    };
    struct OverlapGraphKeyHash {
        size_t operator()(const OverlapGraphKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            const int flags = (k.lm_head ? 1 : 0) | (k.full ? 2 : 0) | (k.serial ? 4 : 0) |
                              (k.use_int8 ? 8 : 0) | (k.dflash_taps ? 16 : 0);
            for (int v : {k.M, k.slot, k.bkt0, k.bkt1, k.qsa0.m_dense, k.qsa0.score_stride,
                          k.qsa1.m_dense, k.qsa1.score_stride, k.stage_bank, flags, (int)k.gdn_state_dtype}) {
                h = (h ^ (uint64_t)(uint32_t)v) * 1099511628211ULL;
            }
            return (size_t)h;
        }
    };
    struct CachedOverlapGraph {
        std::unique_ptr<Q4TPOverlap> plan;
        ze_command_list_handle_t cl[2] = {nullptr, nullptr};
        ze_command_list_handle_t bcs_cl[2] = {nullptr, nullptr};
        uint64_t last_use = 0;
    };
    static constexpr size_t kOverlapGraphCacheSize = 16;
    std::unordered_map<OverlapGraphKey, CachedOverlapGraph, OverlapGraphKeyHash> overlap_graphs_;
    uint64_t overlap_use_seq_ = 0;
    void clear_overlap_graphs(bool destroy_cls = true) noexcept;

    Qwen4TPGroup(const std::vector<int>& device_indices,
                 bool force_spirv,
                 const std::string& kernel_dir,
                 const std::string& model_dir,
                 const std::string& ngram_path = "",
                 int max_seq = 32768,
                 int max_batch = 1024,
                 Q4KvQuant kv_quant = Q4KvQuant::Bf16,
                 bool kv_unified = false,
                 size_t kv_pool_bytes = 0,
                 int max_decode_batch = 8);

    ~Qwen4TPGroup();
private:
    void teardown() noexcept;
public:
    void set_use_graph_replay(bool v);
    void set_tp_prefill_int8(bool on);
    void attach_loop_adapter(const std::string& kernel_dir, const std::string& loop_dir, int loop_depth);
    void warmup_graphs(int max_verify_m, bool include_topk);
    void check_tp_errors();
#ifdef XE_SERVE_FAULT_INJECT
    void tp_fault_inject_overlap(bool after_drain);
#endif
    // Merges the ranks' top-64 lists of `rows` rows into h_merged_topk_* (and each row's argmax into out_next).
    void merge_rank_topk(int rows, int* out_next_tokens);
    void reset_state();
    void set_vision_context(const Qwen4VisionContext& ctx);
    void clear_vision_context();
    size_t prefix_snapshot_bytes(int len, bool include_mtp) const;
    std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp);
    void restore_prefix_entry(const Q4PrefixEntry& entry);
    // Tier-2 mid-prompt checkpoint: the snapshot capture_prefix_entry takes at the end of a prompt, at the
    // exact interior prefix prompt[0 .. len) (0 < len < prompt.size()) instead. Restoring it and prefilling
    // from `len` continues the same chunk sequence a cold prefill that splits at `len` runs, so the result
    // is bit-identical to that cold run.
    std::shared_ptr<Q4PrefixEntry> capture_prefix_prefix(const std::vector<int32_t>& prompt, int len, bool include_mtp);
    void enqueue_async_prefix_entry(Q4PrefixCache& cache, std::vector<int32_t> tokens, bool include_mtp,
                                    int split_len = 0, std::vector<Qwen4ImageKey> images = {}, int mtp_next_token = -1);
    void flush_async_prefix_entry(bool wait = true);
    void sync_prefix_cache_for_lookup(Q4PrefixCache&, const std::vector<int>&, bool, bool, int,
                                      std::span<const Qwen4ImageKey>, GdnStateDtype) {}
    void init_slot_pool(int max_slots);
    void select_slot(int slot_id);
    void reset_slot(int slot_id);
    bool kv_unified() const { return !ranks_.empty() && ranks_[0]->kv_unified(); }
    GdnStateDtype gdn_state_dtype() const { return ranks_.empty() ? GdnStateDtype::F32 : ranks_[0]->gdn_state_dtype(); }
    void set_kv_evict_callback(std::function<bool()> cb) {
        for (auto& rk : ranks_) rk->set_kv_evict_callback(cb);
    }
    size_t reclaim_slot_kv(int slot_id) {
        size_t freed = 0;
        for (auto& rk : ranks_) freed += rk->reclaim_slot_kv(slot_id);
        return freed;
    }
    int slot_mapped_kv_tokens(int slot_id) const {
        return ranks_.empty() ? max_seq_ : ranks_[0]->slot_mapped_kv_tokens(slot_id);
    }
    int kv_pool_capacity_tokens() const {
        int m = max_seq_;
        for (const auto& rk : ranks_) m = std::min(m, rk->kv_pool_capacity_tokens());
        return m;
    }
    int kv_pool_free_tokens() const {
        if (!kv_unified()) return -1;
        int m = max_seq_;
        for (const auto& rk : ranks_) {
            const int f = rk->kv_pool_free_tokens();
            if (f < 0) return -1;
            m = std::min(m, f);
        }
        return m;
    }
    // Every rank maps its own copy of a slot's ranges, so a job must fit on each rank.
    KvAdmitVerdict kv_pool_admit(std::span<const KvSlotTarget> active, const KvSlotTarget& incoming) const {
        KvAdmitVerdict v;
        for (size_t r = 0; r < ranks_.size(); ++r) {
            const KvAdmitVerdict rv = ranks_[r]->kv_pool_admit(active, incoming);
            v = r == 0 ? rv : kv_admit_worse(v, rv);
        }
        return v;
    }
    KvAdmitVerdict kv_pool_alone(int tokens) const {
        KvAdmitVerdict v;
        for (size_t r = 0; r < ranks_.size(); ++r) v = r == 0 ? ranks_[r]->kv_pool_alone(tokens) : kv_admit_worse(v, ranks_[r]->kv_pool_alone(tokens));
        return v;
    }
    size_t kv_pool_chunk_bytes() const { return ranks_.empty() ? 0 : ranks_[0]->kv_pool_chunk_bytes(); }
    void copy_slot_mtp_h(int slot_id, int n_rows) { ranks_[0]->copy_slot_mtp_h(slot_id, n_rows); }
    int last_unique_experts_mean() const { return ranks_.empty() ? 0 : ranks_[0]->last_unique_experts_mean(); }
    int last_unique_experts_min() const { return ranks_.empty() ? 0 : ranks_[0]->last_unique_experts_min(); }
    int last_unique_experts_max() const { return ranks_.empty() ? 0 : ranks_[0]->last_unique_experts_max(); }
    int last_unique_experts_layers() const { return ranks_.empty() ? 0 : ranks_[0]->last_unique_experts_layers(); }
    void forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                             int* out_next_tokens, bool compute_topk = true, bool verify = false);
    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool is_verify = false,
                       bool compute_topk = true);
    void prefill_chunk_layer_slice(const int* tok_ids, const int* positions, int M,
                                   int layer_start, int layer_stop,
                                   int* out_next_tokens, bool compute_lm_head = true,
                                   float* dump_last_logits = nullptr,
                                   bool compute_topk = true) {
        if (layer_start == 0 && layer_stop == cfg_.num_layers) {
            forward_batch(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, false, compute_topk);
            return;
        }
        throw std::runtime_error("Fail-closed: prefill_chunk_layer_slice is not supported with --tp > 1");
    }
    void abort_prefill_layer_slice() noexcept {}
    bool can_layer_major_prefill() const { return false; }
    void set_next_prefill_hint(const int* full_prompt, int full_prompt_len, int next_pos0, int next_M) {
        ranks_[0]->set_next_prefill_hint(full_prompt, full_prompt_len, next_pos0, next_M);
    }
    int forward_prefill_layer_major(const int*, int, int, int, int*, bool, float*, bool = false,
                                    const std::function<bool()>& = nullptr, bool = false) { return 0; }
    // defer: every rank whose commit replays its graph leaves it in flight. Rank 0's completes under the
    // drafter's next queue sync. On the other ranks the next forward may be submitted while it still runs; the
    // barrier that opens enqueue_step_body orders the two, and the commit's host positions have their own stage.
    void commit_verify(const int* tok_ids, int pos0, int n_commit, bool defer = false, int verify_row = 0);
    void commit_verify_batch(const Qwen4Engine::CommitSlot* items, int n_slots, bool defer = false);
    void drain_deferred() { for (auto& rk : ranks_) rk->drain_deferred(); }
    bool kv_asym() const { return ranks_[0]->kv_asym(); }
    bool mtp_batch_draft_enabled() const { return ranks_[0]->mtp_batch_draft_enabled(); }
    int mtp_batch_host_stride() const { return ranks_[0]->mtp_batch_host_stride(); }
    void mtp_forward(const int* tok_ids, const int* positions, int M,
                     bool from_target_h, int* out_next_token,
                     bool compute_lm_head = true, bool compute_topk = true);
    void mtp_forward_slots(const Qwen4Engine::MtpSlotRequest* reqs, int num_slots, bool from_target_h,
                           int* out_next_tokens, bool compute_topk = true);
    void read_topk_logits(int M, int K, float* out_vals, int* out_idxs);
    int read_mtp_logits(float* dst, int rows = 1) {
        if (!last_was_mtp_) throw std::runtime_error("MTP logits require a preceding draft");
        return ranks_[0]->read_mtp_logits(dst, rows);
    }
    void read_all_logits(float* dst, int rows);
    void read_logits_row(int row, float* dst);
};

// Two-or-more-stage pipeline parallelism (--pp N): stage s runs layers [bounds_[s], bounds_[s+1]) on its own GPU. The only
// data crossing a stage boundary is the flushed Hyper-Connection state [M, hc_count * H] BF16 (20 KiB per row at H = 2560),
// copied P2P (zeCommandListAppendMemoryCopy between devices of one context) or through a pinned host buffer when the
// devices cannot reach each other. Stages run one after another per step: this is memory capacity, not throughput, scaling.
// The public surface mirrors Qwen4TPGroup so the serving templates in main.cpp take either group.
// Per-layer resident bytes from the checkpoint headers (nothing is copied). Shared by Qwen4PPGroup and the --pp auto planner.
PPCensus qwen4_pp_census(const std::string& model_dir);

class Qwen4PPGroup {
public:
    std::vector<std::unique_ptr<L0Runtime>> l0s_;
    std::vector<std::unique_ptr<Qwen4Engine>> ranks_;   // one engine per stage; the name keeps template parity with Qwen4TPGroup
    Qwen4Config cfg_;
    int pp_size_ = 1;
    int tp_size_ = 1;
    int max_seq_ = 32768;
    int max_decode_batch_ = 8;
    bool use_graph_replay_ = false;                     // stages run the immediate (non-recorded) step body
    bool peer_p2p_ = false;
    bool last_was_mtp_ = false;
    std::vector<int> bounds_;                           // pp_size_ + 1 layer boundaries, bounds_[0] = 0, bounds_.back() = num_layers
    void* h_hop_ = nullptr;                             // pinned host bounce buffer for the no-P2P hop
    uint64_t hop_count_ = 0;
    struct PendingGroupSnap {
        bool active = false;
        Q4PrefixCache* cache = nullptr;
        std::vector<int32_t> tokens;
        bool include_mtp = false;
        int split_len = 0;
        std::vector<Qwen4ImageKey> images;
    } pending_group_snap_;
    double hop_ms_total_ = 0.0;                         // XE_PP_HOP_STATS=1 only (adds a sync per hop)

    // `split` holds the first layer of stages 1..pp-1 (--pp-split); empty picks the split that balances resident bytes.
    // `moe_cache` applies to every stage (its slot sizing and host budget are divided per stage).
    Qwen4PPGroup(const std::vector<int>& device_indices, bool force_spirv, const std::string& kernel_dir,
                 const std::string& model_dir, const std::string& ngram_path, int max_seq, int max_batch, Q4KvQuant kv_quant,
                 const std::vector<int>& split, const MoeCacheOptions& moe_cache,
                 bool kv_unified = false, size_t kv_pool_bytes = 0,
                 int max_decode_batch = 8);
    ~Qwen4PPGroup();

    // Hop timing: copies M rows of hc state stage 0 -> 1 `iters` times, each followed by a sync; microseconds.
    void bench_hop(int M, int iters, double& mean_us, double& min_us);
    void hop(int from_stage, int M);

    void set_use_graph_replay(bool) {}
    void warmup_graphs(int, bool) {}
    void check_tp_errors() {}
    void attach_loop_adapter(const std::string&, const std::string&, int) {
        throw std::runtime_error("Fail-closed: --loop cannot combine with --pp");
    }
    void reset_state();
    void set_vision_context(const Qwen4VisionContext& ctx);
    void clear_vision_context();
    size_t prefix_snapshot_bytes(int len, bool include_mtp) const;
    std::shared_ptr<Q4PrefixEntry> capture_prefix_entry(const std::vector<int32_t>& tokens, bool include_mtp);
    void restore_prefix_entry(const Q4PrefixEntry& entry);
    std::shared_ptr<Q4PrefixEntry> capture_prefix_prefix(const std::vector<int32_t>& prompt, int len, bool include_mtp);
    void enqueue_async_prefix_entry(Q4PrefixCache& cache, std::vector<int32_t> tokens, bool include_mtp,
                                    int split_len = 0, std::vector<Qwen4ImageKey> images = {}, int mtp_next_token = -1);
    void flush_async_prefix_entry(bool wait = true);
    void sync_prefix_cache_for_lookup(Q4PrefixCache&, const std::vector<int>&, bool, bool, int,
                                      std::span<const Qwen4ImageKey>, GdnStateDtype) {}
    void init_slot_pool(int max_slots);
    void select_slot(int slot_id);
    void reset_slot(int slot_id);
    bool kv_unified() const { return !ranks_.empty() && ranks_[0]->kv_unified(); }
    GdnStateDtype gdn_state_dtype() const { return ranks_.empty() ? GdnStateDtype::F32 : ranks_[0]->gdn_state_dtype(); }
    void set_kv_evict_callback(std::function<bool()> cb) {
        for (auto& rk : ranks_) rk->set_kv_evict_callback(cb);
    }
    size_t reclaim_slot_kv(int slot_id) {
        size_t freed = 0;
        for (auto& rk : ranks_) freed += rk->reclaim_slot_kv(slot_id);
        return freed;
    }
    int slot_mapped_kv_tokens(int slot_id) const {
        return ranks_.empty() ? max_seq_ : ranks_[0]->slot_mapped_kv_tokens(slot_id);
    }
    int kv_pool_capacity_tokens() const {
        int m = max_seq_;
        for (const auto& rk : ranks_) m = std::min(m, rk->kv_pool_capacity_tokens());
        return m;
    }
    int kv_pool_free_tokens() const {
        if (!kv_unified()) return -1;
        int m = max_seq_;
        for (const auto& rk : ranks_) {
            const int f = rk->kv_pool_free_tokens();
            if (f < 0) return -1;
            m = std::min(m, f);
        }
        return m;
    }
    // Every rank maps its own copy of a slot's ranges, so a job must fit on each rank.
    KvAdmitVerdict kv_pool_admit(std::span<const KvSlotTarget> active, const KvSlotTarget& incoming) const {
        KvAdmitVerdict v;
        for (size_t r = 0; r < ranks_.size(); ++r) {
            const KvAdmitVerdict rv = ranks_[r]->kv_pool_admit(active, incoming);
            v = r == 0 ? rv : kv_admit_worse(v, rv);
        }
        return v;
    }
    KvAdmitVerdict kv_pool_alone(int tokens) const {
        KvAdmitVerdict v;
        for (size_t r = 0; r < ranks_.size(); ++r) v = r == 0 ? ranks_[r]->kv_pool_alone(tokens) : kv_admit_worse(v, ranks_[r]->kv_pool_alone(tokens));
        return v;
    }
    size_t kv_pool_chunk_bytes() const { return ranks_.empty() ? 0 : ranks_[0]->kv_pool_chunk_bytes(); }
    void copy_slot_mtp_h(int, int) {}
    void forward_slots_batch(const int* slot_ids, const int* tok_ids, const int* positions, int M,
                             int* out_next_tokens, bool compute_topk = true, bool verify = false);
    void forward_batch(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                       bool compute_lm_head = true, float* dump_last_logits = nullptr, bool is_verify = false,
                       bool compute_topk = true);
    void prefill_chunk_layer_slice(const int* tok_ids, const int* positions, int M,
                                   int layer_start, int layer_stop,
                                   int* out_next_tokens, bool compute_lm_head = true,
                                   float* dump_last_logits = nullptr,
                                   bool compute_topk = true) {
        if (layer_start == 0 && layer_stop == cfg_.num_layers) {
            forward_batch(tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits, false, compute_topk);
            return;
        }
        throw std::runtime_error("Fail-closed: prefill_chunk_layer_slice is not supported with --pp");
    }
    void abort_prefill_layer_slice() noexcept {}
    bool can_layer_major_prefill() const { return false; }
    void set_next_prefill_hint(const int*, int, int, int) {}
    int forward_prefill_layer_major(const int*, int, int, int, int*, bool, float*, bool = false,
                                    const std::function<bool()>& = nullptr, bool = false) { return 0; }
    // Speculative decoding (MTP / DFlash) needs the embedding on the first stage and the pre-mixer residual on the last:
    // not available across a pipeline. The stage engines load without the MTP layer, so cfg_.has_mtp is false.
    void commit_verify(const int*, int, int, bool = false, int = 0) {
        throw std::runtime_error("Fail-closed: speculative verify/commit is not supported with --pp");
    }
    void commit_verify_batch(const Qwen4Engine::CommitSlot*, int, bool = false) {
        throw std::runtime_error("Fail-closed: speculative verify/commit is not supported with --pp");
    }
    void drain_deferred() {}
    bool kv_asym() const { return ranks_.front()->kv_asym(); }
    bool mtp_batch_draft_enabled() const { return false; }
    int mtp_draft_vocab() const { return cfg_.vocab_size; }
    void mtp_forward(const int*, const int*, int, bool, int*, bool = true, bool = true) {
        throw std::runtime_error("Fail-closed: MTP is not supported with --pp");
    }
    void mtp_forward_slots(const Qwen4Engine::MtpSlotRequest*, int, bool, int*, bool = true) {
        throw std::runtime_error("Fail-closed: MTP is not supported with --pp");
    }
    void read_topk_logits(int M, int K, float* out_vals, int* out_idxs) { ranks_.back()->read_topk_logits(M, K, out_vals, out_idxs); }
    int read_mtp_logits(float*, int = 1) { throw std::runtime_error("MTP is not supported with --pp"); }
    void read_all_logits(float* dst, int rows) { ranks_.back()->read_all_logits(dst, rows); }
    void read_logits_row(int row, float* dst) { ranks_.back()->read_logits_row(row, dst); }
};

} // namespace xe2
