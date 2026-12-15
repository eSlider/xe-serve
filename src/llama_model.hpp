// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "l0_runtime.hpp"
#include "qwen4_exl3.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

struct LlamaConfig {
    std::string model_type = "llama";
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 128;
    int vocab_size = 0;
    float rms_norm_eps = 1e-5f;
    double rope_theta = 10000.0;
    bool has_llama3_rope = false;
    double rope_factor = 1.0;
    double rope_low_freq_factor = 1.0;
    double rope_high_freq_factor = 4.0;
    int rope_orig_max_pos = 8192;
    bool tie_word_embeddings = false;
    bool has_qk_norm = false;
    bool is_exl3 = false;
    Exl3PrefillDtype exl3_prefill_dtype = Exl3PrefillDtype::Auto;
    int default_had_block = 128;
    uint64_t had_seed = 101;
};

struct LlamaExl3Part {
    Q4Exl3Part base;
    bool reuse_prev_suh = false;
};

struct LlamaPackedLinear {
    void* q_pack = nullptr;    // [K/8, N] int32 (XeBit4)
    void* u_pack = nullptr;    // [K/64, N] int16 (XeBit4)
    void* d_row  = nullptr;    // [N] float32 (XeBit4)
    void* bias_corr = nullptr; // optional [N] float32 (XeBit4)
    int K = 0;
    int N = 0;
    int had_block = 128;
    int bits = 4;

    bool is_exl3 = false;
    std::vector<LlamaExl3Part> exl3_parts;
};

struct LlamaLayerWeights {
    void* input_layernorm = nullptr;
    void* post_attention_layernorm = nullptr;
    void* q_norm = nullptr; // optional (Qwen3)
    void* k_norm = nullptr; // optional (Qwen3)
    LlamaPackedLinear qkv_proj;
    LlamaPackedLinear o_proj;
    LlamaPackedLinear mlp_gate_up;
    LlamaPackedLinear mlp_down;

    void* k_cache = nullptr; // [num_slots, max_seq, Hkv, D] BF16 or INT8
    void* v_cache = nullptr; // [num_slots, max_seq, Hkv, D] BF16 or INT8
    void* k_scale = nullptr; // [num_slots, max_seq, Hkv] FP32 when kv_int8_
    void* v_scale = nullptr; // [num_slots, max_seq, Hkv] FP32 when kv_int8_
};

// Generic dense Llama / Qwen2 / Qwen3 / Nanbeige / Mistral engine:
// supports both XeBit4 (hf_int4_g16) and native zero-conversion EXL3 (mul1).
class LlamaDenseEngine {
public:
    L0Runtime& l0_;
    LlamaConfig cfg_;
    int max_seq_ = 32768;
    int max_batch_ = 2048;
    int max_decode_batch_ = 16;
    int max_splits_ = 128;
    int num_slots_ = 1;
    int max_logits_rows_ = 16;
    bool kv_int8_ = false;
    bool use_graph_replay_ = true;
    bool imm_dirty_ = false;
    size_t kv_data_per_slot_ = 0;
    size_t kv_scale_per_slot_ = 0;

    ze_module_handle_t mod_xe2_ = nullptr;
    ze_module_handle_t mod_dec_ = nullptr;
    ze_module_handle_t mod_xmx_ = nullptr;
    ze_module_handle_t mod_exl3_ = nullptr;
    ze_module_handle_t mod_exl3_128_ = nullptr;

    ze_kernel_handle_t k_embed_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_add_rmsnorm_ = nullptr;
    ze_kernel_handle_t k_res_add_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_ = nullptr;
    ze_kernel_handle_t k_qkv_rope_i8_ = nullptr;
    ze_kernel_handle_t k_attn_dec_ = nullptr;
    ze_kernel_handle_t k_attn_pre_ = nullptr;
    ze_kernel_handle_t k_attn_pre_xmx_ = nullptr;
    ze_kernel_handle_t k_attn_dec_i8_ = nullptr;
    ze_kernel_handle_t k_attn_pre_i8_ = nullptr;
    ze_kernel_handle_t k_attn_s2_ = nullptr;
    ze_kernel_handle_t k_silu_mul_ = nullptr;
    ze_kernel_handle_t k_lm_head_xmx_ = nullptr;
    ze_kernel_handle_t k_argmax_s1_ = nullptr;
    ze_kernel_handle_t k_argmax_s2_ = nullptr;
    ze_kernel_handle_t k_topk_s1_ = nullptr;
    ze_kernel_handle_t k_topk_s2_ = nullptr;
    ze_kernel_handle_t k_mass_s1_ = nullptr;
    ze_kernel_handle_t k_mass_s2_ = nullptr;

    // XeBit4 kernels
    ze_kernel_handle_t k_dec128_[9]{};
    ze_kernel_handle_t k_dec64_[9]{};
    ze_kernel_handle_t k_fwht128_actq_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq_ = nullptr;
    ze_kernel_handle_t k_fwht128_actq16_ = nullptr;
    ze_kernel_handle_t k_fwht64_actq16_ = nullptr;
    ze_kernel_handle_t k_dpas_m8_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_128_ = nullptr;
    ze_kernel_handle_t k_dpas_m16_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m32_sk4_ = nullptr;
    ze_kernel_handle_t k_dpas_m64_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_wg8_ = nullptr;
    ze_kernel_handle_t k_dpas_m128_ = nullptr;

    // Native EXL3 (mul1) kernels (reused from qwen4_exl3 & qwen4_exl3_decode128, 0 B spill)
    bool exl3_dp_enabled_ = false;
    bool exl3_dp_int8_ = false;
    Exl3DpKernels exl3_dp_{};
    Exl3DpScratch exl3_dp_scratch_{};
    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_in_gu_f16_ = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_dec_{};
    Exl3DecSk exl3_sk_;   // Split-K dense decode for narrow-N projections (src/exl3_dense_dec_sk.hpp)
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_lmhead_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumMoeBitrates> k_exl3_moe_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  k_exl3_dense_pre_i8_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_pre_f16_{};

    std::unordered_map<int, void*> signs_by_k_;
    void* embed_tokens_ = nullptr;
    void* lm_head_ = nullptr;
    LlamaPackedLinear lm_head_exl3_;
    void* final_norm_ = nullptr;
    void* d_inv_freq_ = nullptr;
    void* d_dummy_ = nullptr;
    std::vector<LlamaLayerWeights> layers_;

    // Reusable activation scratch
    void* d_tok_ids_ = nullptr;
    void* d_positions_ = nullptr;
    void* d_hidden_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_qkv_ = nullptr;
    void* d_q_ = nullptr;
    void* d_attn_out_ = nullptr;
    void* d_mid_o_ = nullptr;
    void* d_mid_ml_ = nullptr;
    void* d_o_out_ = nullptr;
    void* d_mlp_gu_ = nullptr;
    void* d_mlp_act_ = nullptr;
    void* d_mlp_out_ = nullptr;
    void* d_wg_max_val_ = nullptr;
    void* d_wg_max_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_logits_ = nullptr;

    void* d_xi8_ = nullptr;
    void* d_sx_ = nullptr;
    void* d_ci32_dummy_ = nullptr;

    // EXL3 activation scratch
    void* d_exl3_strip_ = nullptr;
    void* d_exl3_a_f16_ = nullptr;
    void* d_exl3_part_out_ = nullptr;
    void* d_exl3_sx_ = nullptr;
    void* d_exl3_xhat_ = nullptr;
    void* d_exl3_zero_i32_ = nullptr;

    int* h_tok_ids_ = nullptr;
    int* h_positions_ = nullptr;
    int* h_out_tok_ = nullptr;
    int host_ring_idx_ = 0;

    ze_command_list_handle_t graph_m1_[6]{};
    ze_command_list_handle_t graph_verify_[17][6]{};
    std::unordered_map<int, ze_command_list_handle_t> graph_slots_;
    bool verify_w4a8_ = false;
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    void* d_mass_part_ = nullptr;
    void* d_mass_ = nullptr;
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    float* h_topk_val_ = nullptr;
    int*   h_topk_idx_ = nullptr;
    float* h_mass_ = nullptr;
    int num_lm_wg_ = 0;

    LlamaDenseEngine(L0Runtime& l0, const std::string& kernel_dir,
                     const std::string& model_dir, int max_seq = 32768,
                     bool kv_int8 = false, int num_slots = 1);

    void forward_batch(const int* tok_ids, const int* positions, int M,
                       int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr);

    // Multi-slot concurrent inference API (slots 0 .. num_slots-1, bit-exact ndiff=0 vs C=1).
    void prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                      int* out_next_tokens, bool compute_lm_head = true,
                      float* dump_last_logits = nullptr);
    void copy_kv_prefix(int src_slot, int dst_slot, int n_tokens);
    void decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                      const int* positions, int* out_next_tokens,
                      float* dump_all_logits = nullptr);

    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_top64_and_mass_row(int row, float temperature, GpuTop64Mass& out);
    void read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out);
    void read_all_logits(float* dst, int rows) {
        l0_.d2h(dst, d_logits_, (size_t)rows * cfg_.vocab_size * sizeof(float));
        l0_.sync();
    }
    // Scores rows [row0, row0 + rows) of the latest compute_lm_head=false prefill forward.
    void read_prefill_logits_rows(int row0, int rows, float* dst);

private:
    int eval_prefill_rows_ = 0;
    void load_kernels(const std::string& kernel_dir);
    void load_exl3_kernels(const std::string& kernel_dir);
    void load_config_and_weights(const std::string& model_dir, const std::string& kernel_dir);
    void alloc_scratch_and_kv();
    void record_m1_graphs();
    ze_command_list_handle_t get_or_record_verify_graph(int M, int bucket);
    ze_command_list_handle_t get_or_record_slots_graph(int C, int bucket);
    void launch_dense_linear(const LlamaPackedLinear& lin, void* x, void* out, int M, bool exact_dec = false);
    void launch_exl3_linear(const LlamaPackedLinear& lin, void* x, void* out, int M, bool exact_dec = false);
    void launch_lm_head(void* norm_in, void* logits_out, int lm_M);
    void enqueue_step_body(int M, int num_splits, bool compute_lm_head, void* logits_ptr, int slot = 0);
    void enqueue_slots_slice(int slice_off, int slice_cnt, const int* slot_ids, int num_splits);
    void* k_cache_ptr(const LlamaLayerWeights& lw, int slot) const noexcept {
        return static_cast<uint8_t*>(lw.k_cache) + static_cast<size_t>(slot) * kv_data_per_slot_;
    }
    void* v_cache_ptr(const LlamaLayerWeights& lw, int slot) const noexcept {
        return static_cast<uint8_t*>(lw.v_cache) + static_cast<size_t>(slot) * kv_data_per_slot_;
    }
    void* k_scale_ptr(const LlamaLayerWeights& lw, int slot) const noexcept {
        return kv_int8_ ? (static_cast<uint8_t*>(lw.k_scale) + static_cast<size_t>(slot) * kv_scale_per_slot_) : nullptr;
    }
    void* v_scale_ptr(const LlamaLayerWeights& lw, int slot) const noexcept {
        return kv_int8_ ? (static_cast<uint8_t*>(lw.v_scale) + static_cast<size_t>(slot) * kv_scale_per_slot_) : nullptr;
    }
};

} // namespace xe2
