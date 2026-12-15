// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "l0_runtime.hpp"
#include "qwen3_hybrid_layout.hpp"
#include "qwen4_exl3.hpp"
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "safetensors.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct Qwen3HybridConfig {
    std::string model_type = "qwen3_5";
    int hidden_size = 5120;
    int intermediate_size = 17408;
    int num_layers = 64;
    int num_heads = 24;
    int num_kv_heads = 4;
    int head_dim = 256;
    int rotary_dim = 64;
    int vocab_size = 248320;
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000000.0;
    bool tie_word_embeddings = false;
    bool attn_output_gate = true;

    // GDN (linear_attention) geometry
    int gdn_num_k_heads = 16;
    int gdn_k_head_dim = 128;
    int gdn_num_v_heads = 48;
    int gdn_v_head_dim = 128;
    int gdn_conv_kernel = 4;

    uint64_t had_seed = 101;
    std::vector<bool> is_linear; // true => GDN linear_attention, false => full_attention
    bool has_mtp = false;
    int mtp_num_hidden_layers = 0;
    int mtp_pos_shift = 0; // default 0 per Qwen3_5MTP (position_ids + mtp_pos_shift)
};

struct Q3PackedLinear {
    void* q_pack = nullptr;
    void* u_pack = nullptr;
    void* d_row  = nullptr;
    void* bias_corr = nullptr;
    int K = 0;
    int N = 0;
    int had_block = 128;
    int bits = 4;
    void* signs = nullptr; // Hadamard signs of the K inputs (a TP rank's K slice points into the full-K table)
    // Native EXL3 (mul1): one part per HF linear, each writing its column range of the fused output (bits == 0).
    std::vector<Q4Exl3Part> exl3_parts;
    bool is_exl3() const { return !exl3_parts.empty(); }
};

// Quantize BF16 row-major [N, K] to INT8 VNNI [N/16, K/32, 8, 16] + F32 scales [N]
// using multithreaded AVX2/F16C helpers (compatible with qwen4_lm_head_i8_vnni_dpas & q4df_i8_dpas_m8_*).
Q3PackedLinear upload_q3_i8_vnni(L0Runtime& l0, const uint16_t* rows, int N, int K);

struct Q3LayerWeights {
    bool is_linear = false;
    void* input_layernorm = nullptr;          // (1+w) BF16 [H]
    void* post_attention_layernorm = nullptr; // (1+w) BF16 [H]

    // GDN linear_attention weights & persistent states
    Q3PackedLinear in_proj_qkvz; // [H -> C_qkv + Hv*Dv (+ 2*Hv if ab_fused)]
    Q3PackedLinear in_proj_ab;   // [H -> 2*Hv] (unused when ab_fused)
    bool ab_fused = false;
    Q3PackedLinear gdn_out_proj; // [Hv*Dv -> H]
    void* conv1d_w = nullptr;    // BF16 [C_qkv, 4]
    void* A_log = nullptr;       // FP32 [Hv]
    void* dt_bias = nullptr;     // FP32 [Hv]
    void* gdn_norm_w = nullptr;  // BF16 [Dv] (plain w, NOT 1+w!)
    void* S_state = nullptr;     // FP32 [Hv, 128, 128]
    void* conv_ring = nullptr;   // BF16 [16, C_qkv]
    void* raw_qkv_save = nullptr;// BF16 [max_decode_batch_, C_qkv] (for speculative verify->commit)
    void* ab_save = nullptr;     // BF16 [max_decode_batch_, 2*Hv]

    // Full attention weights & KV cache
    Q3PackedLinear qkv_gate_proj;// [H -> Hq*2*D + 2*Hkv*D]
    Q3PackedLinear attn_o_proj;  // [Hq*D -> H]
    void* q_norm = nullptr;      // (1+w) BF16 [D]
    void* k_norm = nullptr;      // (1+w) BF16 [D]
    void* k_cache = nullptr;     // [max_seq, Hkv, D], BF16 or INT8 (kv_quant_)
    void* v_cache = nullptr;
    void* k_scale = nullptr;     // FP32 [max_seq, Hkv], INT8 only
    void* v_scale = nullptr;

    // Dense SwiGLU MLP
    Q3PackedLinear mlp_gate_up;
    Q3PackedLinear mlp_down;
};

// Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrid GDN + Full-Attention XeBit4 Engine (ADR-006).
class Qwen3HybridEngine {
public:
    L0Runtime& l0_;
    Qwen3HybridConfig cfg_;
    int max_seq_ = 32768;
    int max_batch_ = 128;        // largest forward_batch(): the prefill chunk
    int max_decode_batch_ = kQ3MaxVerifyRows; // widest verify batch (min(16, max_batch_))
    Q3KvQuant kv_quant_ = Q3KvQuant::Bf16;
    int max_splits_ = 128;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = false;

    Q3Shard shard_;
    Q3Range vocab_;
    Q3Dims global_;              // whole model
    Q3Dims local_;               // this rank's share (== global_ without --tp)
    int wy_sub_ = 0;             // rows per sub-range of the chunked GDN prefill (0 => serial recurrence)
    std::vector<Qwen3HybridEngine*> peers_; // rank 0 only: ranks 1..N-1 of its Qwen3HybridTPGroup

    ze_module_handle_t mod_xe2_ = nullptr;
    ze_module_handle_t mod_gdn_ = nullptr;
    ze_module_handle_t mod_dec_ = nullptr;
    ze_module_handle_t mod_xmx_ = nullptr;
    ze_module_handle_t mod_x3_dec_ = nullptr;
    ze_module_handle_t mod_x3_xmx_ = nullptr;
    ze_module_handle_t mod_q4_ = nullptr;     // shared Xe2 kernels: chunked GDN, XMX attention
    ze_module_handle_t mod_q4_128_ = nullptr; // shared Xe2 kernels: GDN conv/prep, TP collectives
    std::string xebit_tier_ = "XeBit4";

    // Native EXL3 (mul1) dense path (kernels/qwen4_exl3*.cl, shared with Qwen4). is_exl3_ is decided from the checkpoint.
    bool is_exl3_ = false;
    ze_module_handle_t mod_exl3_     = nullptr; // 256-GRF prefill GEMMs
    ze_module_handle_t mod_exl3_128_ = nullptr; // 128-GRF input prep, decode and lm_head
    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    std::array<ze_kernel_handle_t, 9> k_exl3_dense_dec_{};     // b4..b16 (128-GRF, M = 1..16)
    Exl3DecSk exl3_sk_;   // Split-K dense decode for narrow-N projections (src/exl3_dense_dec_sk.hpp)
    std::array<ze_kernel_handle_t, 9> k_exl3_dense_pre_f16_{}; // b4..b16 (256-GRF, M > 16)
    ze_kernel_handle_t k_exl3_in_i8_ = nullptr;                // opt-in --exl3-prefill-dtype int8: rotate + g128 A8
    std::array<ze_kernel_handle_t, 9> k_exl3_dense_pre_i8_{};  // b4..b10 (256-GRF, zero-bias W8 x g128 A8)
    Exl3PrefillDtype exl3_prefill_dtype_ = Exl3PrefillDtype::Auto;
    void* d_exl3_sx_   = nullptr;     // [max_batch_ * max_K / 128] FP32 per-group activation scales (int8 prefill)
    void* d_exl3_xhat_ = nullptr;     // [max_batch_] FP32 per-row sum of the quantized rotated activations
    std::array<ze_kernel_handle_t, 9> k_exl3_lmhead_dec_{};    // b8, b10, b12, b16 (128-GRF, FP32 logits)
    Q3PackedLinear lm_head_exl3_;
    void* d_exl3_a_f16_    = nullptr; // [max(max_batch_, 16) * max_K] FP16 rotated activations
    // L2-strip dequant-once prefill (kernels/exl3_dense_prefill_l2.cl, src/exl3_dense_prefill.hpp): M >= exl3_dp_min_rows(path).
    // XE_EXL3_DENSE_STRIP=0 keeps every prefill projection on the per-tile decode kernels (same-binary A/B control).
    bool exl3_dp_enabled_ = false;
    bool exl3_dp_int8_    = false;    // INT8 strips are reachable under the active --exl3-prefill-dtype policy
    Exl3DpKernels exl3_dp_{};
    Exl3DpScratch exl3_dp_scratch_{};
    void* d_exl3_strip_ = nullptr;    // exl3_dp_scratch_bytes() L2-resident dequantized weight strip
    void* d_exl3_part_out_ = nullptr; // [max_batch_ * max_part_N] BF16 staging for multi-part projections at M > 1
    size_t exl3_part_out_rows_ = 0;

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_1pw_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_1pw_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_1pw_tap_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_1pw_fwht_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_1pw_fwht_ = nullptr;
    ze_kernel_handle_t k_res_add_ = nullptr;
    ze_kernel_handle_t k_gdn_conv_ = nullptr;
    ze_kernel_handle_t k_gdn_step_ = nullptr;
    ze_kernel_handle_t k_gdn_conv_verify_ = nullptr; // M rows in parallel, never writes the ring
    ze_kernel_handle_t k_gdn_step_m8_ = nullptr;     // M >= 2 recurrence (shared with Qwen4)
    ze_kernel_handle_t k_gdn_norm_gate_ = nullptr;
    ze_kernel_handle_t k_gdn_norm_gate_fwht_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_ = nullptr;
    ze_kernel_handle_t k_attn_gate_mul_ = nullptr;
    ze_kernel_handle_t k_attn_gate_mul_fwht_ = nullptr;
    ze_kernel_handle_t k_attn_dec_ = nullptr;
    ze_kernel_handle_t k_attn_pre_ = nullptr;
    ze_kernel_handle_t k_qkv_gate_rope_i8_ = nullptr; // --kv-quant int8 (shared with Qwen4)
    ze_kernel_handle_t k_attn_dec_i8_ = nullptr;
    ze_kernel_handle_t k_attn_pre_i8_ = nullptr;
    ze_kernel_handle_t k_gdn_conv_pre_ = nullptr;
    ze_kernel_handle_t k_gdn_conv_ring_ = nullptr;
    ze_kernel_handle_t k_gdn_prep_qkab_ = nullptr;
    ze_kernel_handle_t k_gdn_wy_prep_ = nullptr;
    ze_kernel_handle_t k_gdn_wy_recur_ = nullptr;
    ze_kernel_handle_t k_tp_ar_small_ = nullptr;
    ze_kernel_handle_t k_tp_ar_rows_ = nullptr;
    ze_kernel_handle_t k_rs_scatter_ = nullptr, k_rs_reduce_ = nullptr, k_rs_host_ = nullptr;
    ze_kernel_handle_t k_ag_rows_ = nullptr, k_ag_host_ = nullptr, k_barrier_host_ = nullptr;
    ze_kernel_handle_t k_tp_ar_scatter_ = nullptr;
    ze_kernel_handle_t k_tp_barrier_ = nullptr;
    ze_kernel_handle_t k_tp_ar_reduce_ = nullptr;
    ze_kernel_handle_t k_tp_ar_host_small_ = nullptr;
    ze_kernel_handle_t k_tp_ar_host_pipe_ = nullptr;
    ze_kernel_handle_t k_attn_s2_ = nullptr;
    ze_kernel_handle_t k_attn_verify_shared_kv_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_silu_mul_fwht_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_lm_head_i8_ = nullptr;
    ze_kernel_handle_t k_top64_s1_ = nullptr, k_top64_s2_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;

    ze_kernel_handle_t k_dec128_[9]{};
    ze_kernel_handle_t k_dec64_[9]{};
    ze_kernel_handle_t k_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq_ = nullptr;
    ze_kernel_handle_t k_fwht128_actq16_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq16_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk8_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk8_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk8_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_ = nullptr;
    ze_kernel_handle_t k_dpas_m256_ = nullptr;
    ze_kernel_handle_t k_x3_dec128_m1_ = nullptr;
    ze_kernel_handle_t k_x3_dec64_m1_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m8_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m8_sk8_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m16_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m16_sk8_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m32_128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m32_sk8_128_ = nullptr;
    bool use_sk8_wgn1_ = true; // XE_NO_SK8_WGN1=1 forces sk4 fallback for A/B
    ze_kernel_handle_t k_x3_dpas_m32_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m128_ = nullptr;
    ze_kernel_handle_t k_x3_dpas_m256_ = nullptr;

    std::unordered_map<int, void*> signs_by_k_;
    void* embed_tokens_ = nullptr;
    void* lm_head_ = nullptr;
    void* lm_scales_ = nullptr;
    void* final_norm_ = nullptr;
    void* d_inv_freq_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<Q3LayerWeights> layers_;

    // Reusable activation scratch
    void* d_tok_ids_ = nullptr;
    void* d_positions_ = nullptr;
    void* d_hidden_ = nullptr;
    void* d_norm_ = nullptr;
    // d_qkvz_, d_qkv_gate_ and d_mlp_gu_ are one allocation, as are d_gdn_y_ and d_attn_out_ (never live together).
    void* d_qkvz_ = nullptr;     // [M, C_qkv + Hv*Dv]
    void* d_qkv_conv_ = nullptr; // [gdn_rows, C_qkv]
    void* d_ab_ = nullptr;       // [M, 2*Hv]
    void* d_gdn_o_ = nullptr;    // [gdn_rows, Hv*Dv]
    void* d_gdn_y_ = nullptr;    // [M, Hv*Dv]
    void* d_qkv_gate_ = nullptr; // [M, Hq*2*D + 2*Hkv*D]
    void* d_q_ = nullptr;        // [M, Hq*D]
    void* d_gate_ = nullptr;     // [M, Hq*D]
    void* d_attn_out_ = nullptr; // [M, Hq*D]
    void* d_mid_o_ = nullptr;
    void* d_mid_ml_ = nullptr;
    void* d_o_out_ = nullptr;    // [M, H]
    void* d_mlp_gu_ = nullptr;   // [M, 2*I]
    void* d_mlp_act_ = nullptr;  // [M, I]
    void* d_mlp_out_ = nullptr;  // [M, H]
    void* d_wg_max_val_ = nullptr;
    void* d_wg_max_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_logits_ = nullptr;

    void* d_xi8_ = nullptr;
    void* d_sx_ = nullptr;
    void* d_ci32_dummy_ = nullptr;

    // Chunked (WY) GDN prefill scratch, one sub-range of wy_sub_ rows
    void* d_wy_qn_ = nullptr;
    void* d_wy_kn_ = nullptr;
    void* d_wy_dec_ = nullptr;
    void* d_wy_bet_ = nullptr;
    void* d_wy_w_ = nullptr;
    void* d_wy_u_ = nullptr;
    void* d_wy_kd_ = nullptr;
    void* d_wy_qd_ = nullptr;
    void* d_wy_qk_ = nullptr;
    void* d_wy_gend_ = nullptr;

    // Tensor-parallel all-reduce (set up by Qwen3HybridTPGroup)
    struct TpLink {
        bool p2p = false;
        int slot_stride = 0;          // BF16 elements per rank and slot
        int large_slot = 0;
        void* d_recv = nullptr;       // P2P: peer-written [2][size][slot_stride]
        void* d_flags = nullptr;      // P2P: peer-written arrival epochs
        void* d_epoch = nullptr;
        int* h_err = nullptr;         // set by a kernel on a peer spin timeout
        void* d_peer_bufs = nullptr;  // P2P: [size] device pointers
        void* d_peer_flags = nullptr;
        std::vector<void*> peer_recv;
        void* h_recv = nullptr;       // non-P2P: shared write-combined host USM
        void* h_flags = nullptr;
        void* h_ag = nullptr;
        void* d_peer_norms = nullptr;
        void* peer_norm = nullptr;
        bool sp = false, overlap = false, active_sp = false;
        struct Copy { void* dst; const void* src; size_t bytes; };
        std::vector<Copy> copies;
    } tp_;

    int* h_tok_ids_ = nullptr;
    int* h_positions_ = nullptr;
    int* h_out_tok_ = nullptr;
    int host_ring_idx_ = 0;

    // Recorded command lists, filled on first use: commit/verify x rows (1..16) x split bucket, commit per n, and MTP.
    using Q3Graphs = std::array<ze_command_list_handle_t, kQ3SplitBuckets>;
    std::array<std::array<Q3Graphs, kQ3MaxVerifyRows + 1>, 2> graph_step_{};
    std::array<ze_command_list_handle_t, kQ3MaxVerifyRows + 1> graph_commit_{};
    ze_command_list_handle_t graph_mtp0_[9][kQ3SplitBuckets]{}; // lazy-recorded MTP chain graphs (is_k0=false, M=1..8)
    ze_command_list_handle_t graph_mtp1_[kQ3SplitBuckets]{};    // lazy-recorded MTP K=1 graphs (is_k0=true, M=1)
    bool verify_w4a8_ = false;                      // opt-in W4A8 verify arm (default: W4A16 16-bit digit-split DPAS)
    bool use_dpas_m1_ = false;                      // match verify DPAS numerics at M=1 for exact ndiff=0 parity
    std::vector<int> aux_tap_layers_;               // 0-based post-layer residual tap IDs (e.g. {5,19,33,47,61})
    void* d_aux_taps_ = nullptr;                    // BF16 [max_batch_, num_taps * H]
    std::string model_dir_;
    std::string mtp_weights_path_;
    std::vector<uint16_t> h_embed_tokens_;          // lazy-loaded host BF16 embed_tokens [vocab_size * H] (rank 0)
    void* lm_head_i8_w_ = nullptr;                  // lazy-built INT8 VNNI lm_head weights (rank 0)
    void* lm_head_i8_sc_ = nullptr;                 // lazy-built F32 lm_head scales (rank 0)
    uint64_t commit_seq_ = 0;                       // deferred async commit submission seq

    // Native MTP layer weights & state (rank 0 when cfg_.has_mtp == true)
    void* d_mtp_pre_fc_norm_emb_ = nullptr;         // BF16 [H]
    void* d_mtp_pre_fc_norm_hid_ = nullptr;         // BF16 [H]
    void* d_mtp_norm_w_ = nullptr;                  // BF16 [H]
    Q3PackedLinear mtp_fc_w_;                       // XeBit4 (bits==4) or INT8 VNNI (bits==8) [H, 2*H]
    Q3LayerWeights mtp_layer_;                      // full_attention layer (bits==4 or bits==8)
    void* d_mtp_in_h_ = nullptr;                    // BF16 [max_batch_, H]
    void* d_mtp_norm_pair_ = nullptr;               // BF16 [2, max_batch_, H] (norm_emb, norm_hid)
    void* d_mtp_concat_ = nullptr;                  // BF16 [max_batch_, 2*H]
    void* d_mtp_embed_tmp_ = nullptr;               // BF16 [max_batch_, H] staged embeddings
    int* h_mtp_tok_ = nullptr;
    int* h_mtp_pos_ = nullptr;
    int* h_mtp_out_ = nullptr;

    // Extra kernels used by MTP / Compact INT8 LM head / W8A16 int8_had128 decoder tiers
    ze_kernel_handle_t k_actq8_rows_ = nullptr;       // qwen4_actq8_rows (mod_q4_128_)
    ze_kernel_handle_t k_lm_head_i8_vnni_ = nullptr;  // qwen4_lm_head_i8_vnni_dpas (mod_q4_128_)
    ze_kernel_handle_t k_df_taps_gather_ = nullptr;   // q4df_taps_gather_bf16 (mod_q4df_)
    ze_kernel_handle_t k_df_i8_m8_nosplit_ = nullptr; // q4df_i8_dpas_m8_nosplit (mod_q4df_128_)
    ze_kernel_handle_t k_df_i8_m8_ks8_ = nullptr;     // q4df_i8_dpas_m8_ks8 (mod_q4df_128_)
    ze_kernel_handle_t k_df_i8_m8_ks16_ = nullptr;    // q4df_i8_dpas_m8_ks16 (mod_q4df_128_)
    ze_kernel_handle_t k_i8_prefill_ = nullptr;       // qwen4_i8_row_w8a8_prefill (mod_i8_tiers_)
    ze_kernel_handle_t k_i8_row_pre_ = nullptr;       // qwen4_i8_row_prefill (mod_i8_tiers_)
    ze_kernel_handle_t k_i8_row_dec_ = nullptr;       // qwen4_i8_row_decode (mod_i8_tiers128_)
    ze_kernel_handle_t k_i8_row_dec_nosplit_ = nullptr; // qwen4_i8_row_decode_nosplit (mod_i8_tiers128_)
    ze_kernel_handle_t k_i8_row_dec_pf_ = nullptr;    // qwen4_i8_row_decode_pf (mod_i8_tiers128_)
    ze_kernel_handle_t k_fwht128_bf16_ = nullptr;     // qwen4_fwht128_bf16 (mod_q4m128_)
    ze_module_handle_t mod_q4df_ = nullptr;
    ze_module_handle_t mod_q4df_128_ = nullptr;
    ze_module_handle_t mod_i8_tiers_ = nullptr;
    ze_module_handle_t mod_i8_tiers128_ = nullptr;
    ze_module_handle_t mod_q4m128_ = nullptr;
    bool has_i8_tiers_ = false;
    int i8_dec_ks_ = 8;
    int i8_dec_pfd_ = 4;
    void* d_i8_x_rot_ = nullptr;                    // BF16 [max_batch_, per.xi8] rotated activations for W8A16 int8_had128
    void* d_topk_part_val_ = nullptr;               // FP32 [max_decode_batch_, 128 * 64]
    void* d_topk_part_idx_ = nullptr;               // I32  [max_decode_batch_, 128 * 64]
    void* d_topk_val_ = nullptr;                    // FP32 [max_decode_batch_, 64]
    void* d_topk_idx_ = nullptr;                    // I32  [max_decode_batch_, 64]
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    float* h_top64_val_ = nullptr;
    int* h_top64_idx_ = nullptr;
    float merged_val_[kQ3MaxVerifyRows * 64]{};
    int merged_idx_[kQ3MaxVerifyRows * 64]{};
    int graph_mode_ = -1;
    int num_lm_wg_ = 0;
    int c_qkv_ = 0;

    // prefill_chunk == 0 sizes the chunk to free VRAM; auto_vram_bytes caps what that sizing may assume (TP: the
    // smallest card of the group).
    Qwen3HybridEngine(L0Runtime& l0, const std::string& kernel_dir,
                      const std::string& model_dir, int max_seq = 32768, int prefill_chunk = 0,
                      Q3KvQuant kv_quant = Q3KvQuant::Bf16, Q3Shard shard = {}, uint64_t auto_vram_bytes = 0,
                      const std::string& mtp_weights_path = "");
    ~Qwen3HybridEngine();

    void reset_state();

    // Activation precision of the projections. Drops the recorded graphs that baked in the old choice.
    void set_gemm_numerics(bool verify_w4a8, bool dpas_m1);

    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr, bool is_verify = false);

    // Commit n_commit accepted tokens from speculative verify scratch onto S_state & conv_ring.
    // With defer=true, returns right after submitting the commit command list without host sync.
    void commit_gdn_state(int pos0, int n_commit, bool defer = false);

    // Wait for any deferred commit (across rank 0 and TP peers) before mutating host buffers/state.
    void drain_deferred();

    // Native MTP forward on rank 0:
    // - from_target_h=true (M>=1): consumes tok_ids[M] + d_hidden_[0..M-1], runs pre-norm+fc then mtp_layer_
    // - from_target_h=false (M=1): consumes tok_ids[0] + d_mtp_in_h_[0], runs pre-norm+fc then mtp_layer_
    // Leaves last-row post-mtp_layer_ hidden state in d_mtp_in_h_[0]; if compute_lm_head, fills out_next_token.
    void mtp_forward(const int* tok_ids, const int* positions, int M, bool from_target_h,
                     int* out_next_token, bool compute_lm_head = true, bool compute_topk = false);

    bool ensure_lm_head_i8();

    void enable_aux_taps(const std::vector<int>& layer_ids);
    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    void read_all_logits(float* dst, int rows);
    // Scores rows [row0, row0 + rows) of the latest non-verify prefill forward.
    void read_prefill_logits_rows(int row0, int rows, float* dst);

private:
    int eval_prefill_rows_ = 0; // rows in d_hidden_ from the latest successful non-verify forward
    bool mtp_full_logits_ready_ = false; // true when d_logits_ on rank 0 holds 1 full-vocab row from mtp_forward
    friend class Qwen3HybridTPGroup;
    friend class Qwen3DFlash2Drafter;
    uint16_t* h_draft_input_ = nullptr;
    float* h_logits_stage_ = nullptr;
    void* d_draft_input_ = nullptr;
    void* d_draft_logits_ = nullptr;

    void sync_mtp_sharded_head(int* out_next_token);

    void load_kernels(const std::string& kernel_dir);
    void load_i8_tier_kernels(const std::string& kernel_dir);
    void load_config_and_weights(const std::string& model_dir, const std::string& kernel_dir);
    void load_mtp_weights();
    void alloc_scratch_and_kv(int prefill_chunk, uint64_t auto_vram_bytes);
    ze_command_list_handle_t get_or_record_step(int M, int bucket, bool is_verify);
    ze_command_list_handle_t get_or_record_mtp_graph(int M, int bucket, bool from_target_h);
    ze_command_list_handle_t record_step(int M, int bucket, bool compute_lm_head, bool is_verify,
                                         const int* h_tok, const int* h_pos);
    void forward_batch_tp(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                          bool compute_lm_head, float* dump_last_logits, bool is_verify);
    void launch_dense_linear(const Q3PackedLinear& lin, void* x, void* out, int M);
    void launch_exl3_linear(const Q3PackedLinear& lin, void* x, void* out, int M);
    void launch_exl3_lm_head_logits(void* hidden, void* logits, int rows);
    void load_exl3_kernels(const std::string& kernel_dir);
    void load_exl3_weights(const std::string& model_dir);
    void launch_dense_linear_prequant(const Q3PackedLinear& lin, void* out, int M, int row_off = 0);
    void launch_row_proj_and_comm(const Q3PackedLinear& lin, void* x, void* out, int M, bool prequant, bool sp);
    void launch_mtp_linear(const Q3PackedLinear& lin, void* x, void* out, int M);
    void enqueue_gdn_chunked(const Q3LayerWeights& lw, int M, void* ab_ptr, int ab_stride, int qkvz_stride,
                             bool fuse_out_actq);
    void enqueue_commit(int n_commit);
    void enqueue_gdn_step(const Q3LayerWeights& lw, void* ab_ptr, int ab_stride, int M, int commit_state, int write_out);
    std::string ts_tag(const std::string& step) const; // XE_SERVE_TS_PROFILE: prefixes the rank under --tp
    void enqueue_allreduce(void* buf, int M);
    void enqueue_reduce_scatter(void* buf, int M);
    void enqueue_gather(int M);
    void launch_from_norm(const Q3PackedLinear& lin, void* out, int M, bool gather);
    void project_head(void* hidden, void* logits, int rows);
    void draft_candidates(void* hidden, void* local_logits, int rows, int k, void* vals, void* ids);
    void enqueue_top64(void* logits, int rows);
    void merge_candidates(int rows, float* vals, int* ids, int* next);
    void read_logits_rows(float* dst, int start, int rows);
    void invalidate_step_graphs();
    void enqueue_step_body(int M, int num_splits, bool compute_lm_head, bool is_verify);
    void enqueue_mtp_body(int M, int num_splits, bool from_target_h, bool compute_lm_head, bool compute_topk);
};

// --tp N: one Qwen3HybridEngine per GPU in a shared Level-Zero context. Every projection is split (heads for the
// attention-like ones, neurons for the MLP) and summed with an all-reduce, through peer-to-peer VRAM writes or, when
// the cards cannot reach each other (or XE_TP_NO_P2P=1), through write-combined host USM. Rank 0 drives the others,
// so callers use leader() exactly like a single engine.
class Qwen3HybridTPGroup {
public:
    Qwen3HybridTPGroup(const std::vector<int>& device_indices, bool force_spirv, const std::string& kernel_dir,
                       const std::string& model_dir, int max_seq, int prefill_chunk,
                       Q3KvQuant kv_quant = Q3KvQuant::Bf16,
                       const std::string& mtp_weights_path = "");
    ~Qwen3HybridTPGroup();

    Qwen3HybridEngine& leader() { return *ranks_.front(); }
    L0Runtime& leader_l0() { return *l0s_.front(); }
    uint64_t alloc_device_bytes() const;
    bool peer_p2p() const { return peer_p2p_; }

private:
    std::vector<std::unique_ptr<L0Runtime>> l0s_;
    std::vector<std::unique_ptr<Qwen3HybridEngine>> ranks_;
    bool peer_p2p_ = true;
};

} // namespace xe2
