// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "gemma4_config.hpp"
#include "gemma4_exl3.hpp"
#include "gemma4_prefix_cache.hpp"
#include "l0_runtime.hpp"
#include "safetensors.hpp"
#include <cstdint>
#include <string>
#include <memory>
#include <unordered_map>
#include <vector>

namespace xe2 {

enum class KvDtype { BF16 = 0, BF16_SHARED = 1, INT8_SHARED = 2 };

struct PackedLinear {
    void* q_pack = nullptr;   // [K/8, N] int32
    void* u_pack = nullptr;   // [K/64, N] int16
    void* d_row = nullptr;    // [N] fp32
    void* bias_corr = nullptr;// [N] fp32 or nullptr
    int K = 0;
    int N = 0;
    int had_block = 128;      // 128 or 64
    bool is_exl3 = false;
    std::vector<Q4Exl3Part> exl3_parts; // native EXL3 (mul1) parts (1..3)
};

struct PackedMoE {
    void* q_pack = nullptr;   // [E, K/8, N] int32 (XeBit4) or [E, (K/128)*(2*bits2), N] uint32 (EXL3)
    void* u_pack = nullptr;   // [E, K/64, N] int16
    void* d_row = nullptr;    // [E, N] fp32
    void* bias_corr = nullptr;// [E, N] fp32 or nullptr
    void* suh = nullptr;      // [E, K] fp16 (EXL3)
    void* svh = nullptr;      // [E, N] fp16 (EXL3)
    int E = 0;
    int K = 0;
    int N = 0;
    int had_block = 128;
    bool is_exl3 = false;
    int exl3_bits2 = 0;
};

struct Gemma4LayerWeights {
    bool is_sliding = true;
    int head_dim = 256;
    int num_kv_heads = 8;
    int rope_angles = 128;
    float rope_theta = 10000.0f;
    bool k_eq_v = false;

    void* input_layernorm = nullptr;          // [H] bf16
    void* post_attention_layernorm = nullptr; // [H] bf16
    void* pre_ffn_norm = nullptr;             // [H] bf16
    void* post_ffn_norm = nullptr;            // [H] bf16
    void* post_ffn_norm_1 = nullptr;          // [H] bf16
    void* pre_ffn_norm_2 = nullptr;           // [H] bf16
    void* post_ffn_norm_2 = nullptr;          // [H] bf16
    void* layer_scalar = nullptr;             // [1] bf16

    void* q_norm = nullptr;                   // [D] bf16
    void* k_norm = nullptr;                   // [D] bf16

    PackedLinear qkv_proj;                    // fused Q+K+V (sliding) or Q+K (full k_eq_v)
    PackedLinear o_proj;
    void* ple_gate = nullptr;                 // [P, H] bf16
    void* ple_projection = nullptr;           // [H, P] bf16
    void* ple_norm = nullptr;                 // [H] bf16
    PackedLinear mlp_gate_up;                 // fused gate+up
    PackedLinear mlp_down;

    void* router_scale = nullptr;             // [H] bf16
    void* router_proj = nullptr;              // [E, H] bf16
    void* router_per_expert_scale = nullptr;  // [E] bf16

    PackedMoE exp_gate_up;                    // [E, H/8, 2*I_moe] (XeBit4) or gate_proj (EXL3)
    PackedMoE exp_exl3_up;                    // up_proj (EXL3 MoE)
    PackedMoE exp_down;                       // [E, I_moe/8, H]
    int moe_cache_idx = -1;                  // index into Gemma4Engine::moe_caches_ when cached, else -1

    // KV Cache (BF16):
    //   sliding: [ring_cap, Hkv, 256] (~8.5 MiB/layer -> 212 MiB for all 25 sliding layers!)
    //   full:    [max_seq,  Hkv, 512]
    void* k_cache = nullptr;  // BF16 K, BF16 shared-u, or INT8 shared-u
    void* v_cache = nullptr;  // BF16 V (nullptr in shared-u modes)
    void* u_scales = nullptr; // fp32 [max_seq, Hkv] in INT8_SHARED mode
    int kv_cap = 0;
    int ring_cap = 0; // >0 for sliding ring buffer, 0 for linear full cache
};

class Gemma4Engine {
public:
    L0Runtime& l0_;
    Gemma4Config cfg_;
    int max_seq_ = 32768;
    KvDtype kv_dtype_ = KvDtype::BF16;
    int max_batch_ = 128; // M=1..8 decode/verify + M=9..128 XMX prefill!
    int requested_prefill_chunk_ = 0; // E4B only: prefill rows per forward (0 = default)
    int max_decode_batch_ = 8;

    // Loaded zebin modules & cached kernels
    std::string kernel_dir_;
    ze_module_handle_t mod_ops_ = nullptr;
    ze_module_handle_t mod_dec_ = nullptr;
    ze_module_handle_t mod_dpas_ = nullptr;
    ze_module_handle_t mod_exl3_ = nullptr;
    ze_module_handle_t mod_exl3_128_ = nullptr;

    bool is_exl3_ = false;
    bool exl3_loaded_ = false;
    bool has_drafter_ = false;
    Exl3PrefillDtype exl3_prefill_dtype_ = Exl3PrefillDtype::Auto;
    bool exl3_dp_enabled_ = false;
    bool exl3_dp_int8_ = false;
    Exl3DpKernels exl3_dp_{};
    Exl3DpScratch exl3_dp_scratch_{};
    int mlp_inter_stride_ = 0;
    int moe_inter_stride_ = 0;

    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_dense_dec_[kExl3NumAllBitrates] = {};
    Exl3DecSk exl3_sk_;   // Split-K dense decode for narrow-N projections (src/exl3_dense_dec_sk.hpp)
    ze_kernel_handle_t k_exl3_lmhead_dec_[kExl3NumAllBitrates] = {};
    ze_kernel_handle_t k_exl3_dense_pre_i8_[kExl3NumI8Bitrates] = {};
    ze_kernel_handle_t k_exl3_dense_pre_f16_[kExl3NumAllBitrates] = {};
    ze_kernel_handle_t k_exl3_moe_dec_[kExl3NumMoeBitrates] = {};
    ze_kernel_handle_t k_exl3_moe_pre_i8_[kExl3NumI8Bitrates] = {};
    ze_kernel_handle_t k_exl3_moe_pre_f16_[kExl3NumMoeBitrates] = {};
    ze_kernel_handle_t k_exl3_moe_pre32_f16_[kExl3NumMoeBitrates] = {};

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_add_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_attn_d256_ = nullptr;
    ze_kernel_handle_t k_attn_d512_ = nullptr;
    ze_kernel_handle_t k_attn_pre_d256_ = nullptr;
    ze_kernel_handle_t k_attn_pre_d512_ = nullptr;
    ze_kernel_handle_t k_attn_s2_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_su_bf16_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_su_int8_ = nullptr;
    ze_kernel_handle_t k_attn_su_bf16_ = nullptr;
    ze_kernel_handle_t k_attn_su_int8_ = nullptr;
    ze_kernel_handle_t k_attn_pre_su_bf16_ = nullptr;
    ze_kernel_handle_t k_attn_pre_su_int8_ = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_su_bf16_ = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_su_int8_ = nullptr;
    ze_kernel_handle_t k_gelu_mul_ = nullptr;
    ze_kernel_handle_t k_pre_ffn_triple_ = nullptr;
    ze_kernel_handle_t k_router_gemv_ = nullptr;
    ze_kernel_handle_t k_router_topk_ = nullptr;
    ze_kernel_handle_t k_moe_reduce_ = nullptr;
    ze_kernel_handle_t k_post_ffn_ = nullptr;
    ze_kernel_handle_t k_dense_post_ffn_ = nullptr;
    ze_kernel_handle_t k_ple_project_xmx_ = nullptr;  // PLE projections on XMX for prefill (M > 8)
    void launch_ple_project(void* in, void* w, void* out, int M, int K, int N, float scale);
    ze_kernel_handle_t k_attn_pre_xmx_d512_ = nullptr;
    ze_kernel_handle_t k_attn_dec_xmx_d512_ = nullptr;     // full-attention XMX decode / verify (split-K)
    ze_kernel_handle_t k_attn_s2_e4b_ = nullptr;           // E4B split-KV stage 2
    ze_kernel_handle_t k_rmsnorm_actq16_ = nullptr;        // E4B decode fusions (W4A8 linear path)
    ze_kernel_handle_t k_add_rmsnorm_actq16_ = nullptr;
    bool dec_fuse_ = true;                                 // XE_G4_DEC_FUSE=0 turns the fusions off
    bool attn_dec_xmx_ = true;
    bool dec_w4a8_ = false;          // W4A16 digit-split DPAS for M <= 8 (default ON on dense 12B; E4B MTP enables)
    bool dec_w4a8_forced_ = false;   // XE_G4_DEC_W4A8 overrides it
    bool use_sk8_wgn1_ = true;       // XE_NO_SK8_WGN1=1 forces sk4 fallback for A/B
    int dec_split_len_ = 512;                              // keys per split-K block of the XMX decode kernel
    ze_kernel_handle_t k_attn_pre_swa_xmx_d256_ = nullptr; // sliding-window XMX prefill (BF16 ring K/V) // full-attention XMX prefill (separate BF16 K/V)
    bool attn_pre_xmx_ = true;
    bool ts_decode_ = false;
    ze_kernel_handle_t k_ple_project_ = nullptr;
    ze_kernel_handle_t k_ple_inputs_ = nullptr;
    ze_kernel_handle_t k_ple_gate_ = nullptr;
    ze_kernel_handle_t k_lm_head_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk8_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk8_128_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq16_ = nullptr;

    ze_kernel_handle_t k_dec128_[9] = {};
    ze_kernel_handle_t k_dec64_[9] = {};
    ze_kernel_handle_t k_moe128_ = nullptr;
    ze_kernel_handle_t k_moe64_ = nullptr;

    // v0.5.0 XMX prefill (W4A8 dense + bucketed W4A16 Digit-DPAS MoE)
    ze_kernel_handle_t k_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_ = nullptr;

    ze_kernel_handle_t k_moe_bzero_ = nullptr;
    ze_kernel_handle_t k_moe_bcount_ = nullptr;
    ze_kernel_handle_t k_moe_bscan_ = nullptr;
    ze_kernel_handle_t k_moe_bscatter_ = nullptr;
    ze_kernel_handle_t k_fwht128_actq16_ = nullptr;
    ze_kernel_handle_t k_moe_i8_scatter_ = nullptr;
    ze_kernel_handle_t k_moe_actq16_had64_ = nullptr;
    ze_kernel_handle_t k_moe_dpas_bf16_ = nullptr;

    // Global weights
    void* ple_embeddings_[2] = {}; // token table split at vocab_size / 2
    void* ple_model_projection_ = nullptr;
    void* ple_projection_norm_ = nullptr;
    void* embed_tokens_ = nullptr; // [V, H] bf16 (GPU tied lm_head / DFlash, or nullptr when host-resident EXL3)
    PackedLinear lm_head_exl3_;    // native EXL3 lm_head when present in checkpoint (bits2 in {8,10,12,16})
    std::vector<uint16_t> h_embed_tokens_; // host-resident [V, H] BF16 when embed_tokens_ == nullptr
    void* final_norm_ = nullptr;   // [H] bf16
    std::unordered_map<int, void*> signs_by_k_; // K -> int8[K] on device
    std::vector<Gemma4LayerWeights> layers_;

    // Reusable scratch buffers (zero runtime allocations!)
    void* d_ple_projected_ = nullptr;  // bf16[max_batch, layers, P]
    void* d_ple_inputs_ = nullptr;     // bf16[max_batch, layers, P]
    void* d_ple_gate_ = nullptr;       // bf16[max_batch, P]
    void* d_tok_ids_ = nullptr;      // int[max_batch]
    void* d_positions_ = nullptr;    // int[max_batch]
    void* d_hidden_ = nullptr;       // bf16[max_batch, H]
    void* d_norm_ = nullptr;         // bf16[max_batch, H]
    void* d_qkv_ = nullptr;          // bf16[max_batch, 9216]
    void* d_q_ = nullptr;            // bf16[max_batch, 16 * 512]
    void* d_attn_out_ = nullptr;     // bf16[max_batch, 16 * 512]
    void* d_mid_o_ = nullptr;        // fp32[max_batch, 16, max_splits, 512]
    void* d_mid_ml_ = nullptr;       // fp32[max_batch, 16, max_splits, 2]
    void* d_o_out_ = nullptr;        // bf16[max_batch, H]
    void* d_mlp_gu_ = nullptr;       // bf16[max_batch, 2 * 2112]
    void* d_mlp_act_ = nullptr;      // bf16[max_batch, 2112]
    void* d_mlp_out_ = nullptr;      // bf16[max_batch, H]
    void* d_moe_in_ = nullptr;       // bf16[max_batch, H]
    void* d_router_in_ = nullptr;    // bf16[max_batch, H]
    void* d_router_logits_ = nullptr;// fp32[max_batch, 128]
    void* d_topk_ids_ = nullptr;     // int[max_batch * 8]
    void* d_topk_w_ = nullptr;       // fp32[max_batch * 8]
    void* d_exp_gu_ = nullptr;       // bf16[max_batch * 8, 2 * 704]
    void* d_exp_act_ = nullptr;      // bf16[max_batch * 8, 704]
    void* d_exp_down_ = nullptr;     // bf16[max_batch * 8, H]
    void* d_moe_out_ = nullptr;      // bf16[max_batch, H]
    void* d_wg_max_val_ = nullptr;   // fp32[max_batch, num_lm_wg]
    void* d_wg_max_idx_ = nullptr;   // int[max_batch, num_lm_wg]
    void* d_out_tok_ = nullptr;      // int[max_batch]
    void* d_logits_ = nullptr;       // fp32[max_decode_batch, V]
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;

    // Pre-allocated XMX prefill & bucketed-MoE scratch (zero per-chunk allocs!)
    void* d_xi8_ = nullptr;          // int8[max_batch, 8192]
    void* d_sx_ = nullptr;           // fp32[max_batch]
    void* d_ci32_dummy_ = nullptr;   // int32[16]
    void* d_full_inv_freq_ = nullptr;// fp32[64] precomputed double-precision RoPE inv_freq
    void* d_moe_counts_ = nullptr;   // int[E + 1]
    void* d_moe_perm_ = nullptr;     // int[max_batch * top_k]
    void* d_moe_tiles_ = nullptr;    // int[max_tiles, 3]
    void* d_moe_ntiles_ = nullptr;   // int[1]
    void* d_moe_xi8_in_ = nullptr;   // int8[2 * max_batch, H]
    void* d_moe_sx_in_ = nullptr;    // fp32[max_batch]
    void* d_moe_xi8_ = nullptr;      // int8[2 * max_batch * top_k, H]
    void* d_moe_sx_ = nullptr;       // fp32[max_batch * top_k]

    // Native EXL3 static scratch buffers (allocated only when is_exl3_)
    void* d_exl3_strip_ = nullptr;     // exl3_dp_scratch_bytes() L2-resident dequantized weight strip
    void* d_exl3_a_f16_ = nullptr;     // fp16[max_batch, max_k]
    void* d_exl3_sx_ = nullptr;        // fp32[(max_k/128) * max_batch]
    void* d_exl3_xhat_ = nullptr;      // fp32[max_batch]
    void* d_exl3_part_out_ = nullptr;  // bf16[max_batch, max_part_n]
    void* d_exl3_zero_id_ = nullptr;   // int32[16] all zeros for fused single-expert EXL3 decode
    void* d_exl3_grp_table_ = nullptr; // int32[17 * 4] constant group descriptors for M=1..16 fused EXL3 decode
    void* d_exl3_moe_a_f16_ = nullptr; // fp16[2 * P_max, max(H, moe_inter_stride_)]
    void* d_exl3_moe_sx_ = nullptr;    // fp32[(max_k_moe/128) * P_max]
    void* d_exl3_moe_xhat_ = nullptr;  // fp32[P_max]
    void* d_exl3_moe_g_ = nullptr;     // bf16[P_max, moe_inter_stride_]
    void* d_exl3_moe_u_ = nullptr;     // bf16[P_max, moe_inter_stride_]

    // Pinned host staging for zero-overhead step I/O
    int* h_tok_ids_ = nullptr;
    int* h_positions_ = nullptr;
    int* h_out_tok_ = nullptr;
    int host_ring_idx_ = 0;
    uint16_t* h_graph_embed_ = nullptr;   // pinned [max_decode_batch, H] BF16 for host-embed graph replay
    uint16_t* h_prefill_embed_ = nullptr; // pinned [8 * max_batch, H] BF16 ring for host-embed prefill
    int embed_ring_idx_ = 0;
    // Pre-recorded M=1 decode Graph Replay command lists for 6 split-KV buckets:
    // bucket 0: 0..127 (ns_sliding=1, ns_full=1); bucket 1: 128..2047 (16/8);
    // bucket 2: 2048..8191 (16/16); bucket 3: 8192..32767 (16/32);
    // bucket 4: 32768..65535 (16/64); bucket 5: >= 65536 (16/128).
    ze_command_list_handle_t graph_m1_[6] = {};
    ze_command_list_handle_t graph_verify_[9][6] = {};
    ze_command_list_handle_t graph_verify_inv_[9][6] = {}; // m_invariant verify graphs
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = true;

    int max_splits_ = 128;
    int num_lm_wg_ = 0;
    int num_lm_wg_xmx_ = 0;

    // GPU LRU routed-expert cache state (moe_slots_ == 0: every expert resident and graph replay stays on).
    struct MoeCacheTensor { uint8_t* host = nullptr; void* dev = nullptr; size_t per_expert = 0; };
    struct MoeLayerCache {
        std::vector<MoeCacheTensor> tensors; // gate_up q/u/d, then down q/u/d
        std::vector<int32_t> slot_of;        // [num_experts] -> slot, -1 = not resident
        std::vector<int32_t> expert_of;      // [K] -> expert, -1 = empty
        std::vector<uint64_t> stamp;         // [K] tick of last use
        std::vector<uint64_t> mark;          // [num_experts] tick that last counted this expert in a step
    };
    struct MoeWave { int rows0 = 0, rows1 = 0, tiles0 = 0, tiles1 = 0; std::vector<std::pair<int,int>> loads; };
    struct MoeCacheStats {
        uint64_t hits = 0, misses = 0;
        uint64_t dec_steps = 0, dec_tokens = 0;
        uint64_t pre_hits = 0, pre_misses = 0, pre_waves = 0, pre_chunks = 0;
        uint64_t bytes_h2d = 0;
        double stage_ms = 0.0;
        double route_ms = 0.0;
    };
    MoeCacheOptions moe_opt_;
    std::vector<MoeLayerCache> moe_caches_;
    std::unique_ptr<SafetensorsStore> moe_owned_store_;
    std::string moe_pfx_;
    int moe_slots_ = 0;
    uint64_t moe_tick_ = 0;
    bool moe_loads_pending_ = false;
    uint64_t moe_pinned_bytes_ = 0;
    uint64_t moe_slot_vram_bytes_ = 0;
    void* d_slot_ids_ = nullptr;   // [64] I32: cache slot per routed decode pair
    int* h_topk_ids_ = nullptr;    // pinned [P_max] router ids
    int* h_slot_ids_ = nullptr;    // pinned [64] decode cache slots
    int* h_moe_perm_ = nullptr;    // pinned [P_max] prefill sorted row -> pair
    int* h_moe_tiles_ = nullptr;   // pinned [max_tiles * 3] prefill (slot, start, len)
    int* h_moe_nt_ = nullptr;      // pinned [64] tiles per wave
    std::vector<MoeWave> moe_waves_;
    MoeCacheStats moe_stats_;

    // DFlash target taps (enable_dflash_taps): every forward copies the hidden state AFTER target layer L
    // (HF hidden_states[L + 1]) of each tapped layer into d_tap_buf_ [n_taps, max_batch_, H] BF16, rows 0..M-1.
    std::vector<int> tap_slot_; // [num_layers] -> tap slot or -1
    int n_taps_ = 0;
    void* d_tap_buf_ = nullptr;
    // Allocates the tap buffer and re-records the step graphs so they carry the tap copies.
    void enable_dflash_taps(const std::vector<int>& layer_ids);

    // Tier-2 host prefix cache (format gemma4_t2_v1, src/gemma4_prefix_cache.hpp). Default ON when
    // XE_GEMMA4_PREFIX_CACHE is unset and no drafter (--dflash / --mtp-k) is active; set
    // XE_GEMMA4_PREFIX_CACHE=0 (or --no-prefix-cache) to disable. Host budget XE_GEMMA4_PREFIX_CACHE_MB
    // (default min(4096 MiB, 25% of MemAvailable)). nullptr when off, and then nothing below runs.
    std::unique_ptr<Gemma4PrefixCache> t2_cache_;
    // Restores the longest cached prefix of `prompt` into the KV cache when it is longer than `min_len`
    // (the prefix Tier-1 already holds). Returns {0, 0} when nothing was restored.
    Gemma4T2Hit t2_restore(const std::vector<int>& prompt, int min_len);
    // Snapshots the KV of positions [0, tokens.size()) right after `tokens` were prefilled.
    void t2_capture(const std::vector<int>& tokens);

    Gemma4Engine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir,
                 int max_seq = 32768, KvDtype kv_dtype = KvDtype::BF16,
                 const MoeCacheOptions& moe_cache = MoeCacheOptions{}, int prefill_chunk = 0,
                 bool allow_t2_default = true, bool has_drafter = false);
    ~Gemma4Engine();
    std::string moe_cache_summary() const;

    // Run M tokens (1 <= M <= 8) at given positions through all 30 layers + tied lm_head.
    // Returns argmax next-token IDs for all M positions in out_next_tokens[0..M-1].
    // If compute_lm_head == false (e.g. intermediate prefill chunks), skips lm_head completely!
    // m_invariant (2 <= M <= 8 decode-sized batches only): every row runs the M=1 decode kernels (per-row W4A16 GEMV,
    // GEMV lm-head + argmax), so a verify row gives the bits serial M=1 decode gives at the same position, as long as
    // all rows share decode_bucket() (the split-KV bucket of the step).
    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool force_prefill_w4a8 = false,
                       bool m_invariant = false);
    // Split-KV bucket of a decode step whose last row sits at position p (graph_m1_ / graph_verify_ index).
    static int decode_bucket(int p) { return gemma4_decode_bucket(p); }
    // Full-attention decode / verify (M <= 8) of one layer into `out`: the split-K XMX kernel for E4B
    // (separate BF16 K/V, D = 512), else the scalar split kernel. ns_full is the bucket's split count.
    // E4B with MTP: one W4A8 linear path for M = 1 and verify rows (faster verify, same rows alone or batched).
    void set_decode_w4a8(bool on);
    // W4A8 linear whose INT8 digit rows and scales are already in d_xi8_ / d_sx_.
    void launch_dpas_preq(const PackedLinear& lin, void* out, int M);
    void launch_full_attn_decode(const Gemma4LayerWeights& lw, void* q, void* positions, void* out, int M, int Hq, int ns_full);
    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
        l0_.sync();
        if (lm_head_exl3_.is_exl3 && cfg_.final_logit_softcapping > 0.0f) {
            gemma4_apply_logit_softcap(dst, (size_t)rows * (size_t)cfg_.vocab_size, cfg_.final_logit_softcapping);
        }
    }
    // Scores rows [row0, row0 + rows) of the latest non-verify prefill forward.
    void read_prefill_logits_rows(int row0, int rows, float* dst);

private:
    int eval_prefill_rows_ = 0; // rows in d_hidden_ from the latest successful non-verify forward
    void load_kernels(const std::string& kernel_dir);
    void load_exl3_kernels();
    void load_config_and_weights(const std::string& model_dir);
    void alloc_scratch_and_kv();
    void init_t2_cache(const std::string& model_dir, bool allow_t2_default, bool has_drafter);
    std::vector<std::array<void*, kGemma4T2Planes>> t2_planes_; // device K / V / scale buffer per t2 owner
    void fill_host_embed_rows(const int* tok_ids, int M, uint16_t* dst_bf16) const;
    void launch_dense_linear(const PackedLinear& lin, void* x, void* out, int M, bool force_w4a8 = false, bool m_inv = false);
    void launch_exl3_linear(const PackedLinear& lin, void* x, void* out, int M, bool m_inv);
    void launch_exl3_lm_head(void* h_norm, void* logits_out, int M);
    void launch_exl3_moe(const Gemma4LayerWeights& lw, int M, bool force_prefill);
    void init_moe_cache();
    bool moe_cache_route(const Gemma4LayerWeights& lw, int M);
    bool moe_cache_route_range(const Gemma4LayerWeights& lw, int pair0, int pairs, bool count_stats, bool via_bcs);
    void moe_cache_wait_loads();
    void moe_cache_issue_loads(MoeLayerCache& lc, const std::vector<std::pair<int,int>>& loads, bool via_bcs);
    void moe_cache_decode_microbatched(const Gemma4LayerWeights& lw, int M);
    void moe_cache_prefill(const Gemma4LayerWeights& lw, int M);
    int moe_cache_victim(MoeLayerCache& lc) const;
    void record_m1_graphs();
    ze_command_list_handle_t get_or_record_verify_graph(int M, int bucket, bool m_inv);
    void enqueue_step_body(int M, int ns_sliding, int ns_full, bool compute_lm_head, void* logits_ptr, bool force_w4a8 = false,
                           bool m_inv = false);
};

} // namespace xe2
