// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include "nemotron_h_dflash_config.hpp"
#include "nemotron_h_model.hpp"
#include "qwen4_model.hpp"

#include <string>
#include <vector>

namespace xe2 {

// DFlash block drafter for NemotronH (DFlashDraftModel with Qwen3 layers, BF16 checkpoint, e.g. the Nemotron-3.5
// Lightning DFlash drafter). Same model as src/gemma4_dflash.hpp with these differences:
//   context  : target layer outputs (HF hidden_states[L + 1]) of the layers in dflash_config.target_layer_ids,
//              captured by NemotronHEngine::enable_taps, projected by fc, then hidden_norm; every draft layer projects
//              them with k_proj / v_proj (+ k_norm, RoPE at the context positions) into its own K/V cache.
//   block    : [anchor, mask x K] rows of the drafter's own embed_tokens (no embedding scale),
//              q/k/v + q_norm/k_norm + RoPE at positions [anchor_pos, anchor_pos + K]; every draft layer sees every
//              context key and every block key (dflash_config.causal false) or the block rows up to its own (true).
//   RoPE     : default or YaRN (rope_parameters); YaRN's attention factor multiplies cos and sin of q and k, which
//              is the attention scale times attention_factor^2. A checkpoint in kNhDflashPlainRope runs plain RoPE.
//   logits   : norm -> the target's BF16 lm_head (has_lm_head false), no softcap.
// fc runs in BF16; the layer projections run as row-wise INT8 VNNI (XMX DPAS, M <= 8). Drafts never change the target's output: the target
// verifies every row (NemotronHEngine::verify_rows) and only committed rows enter the context.
class NemotronHDFlashDrafter {
public:
    static constexpr int kMaxDraft = 7;  // anchor + 7 masks = the 8-row verify batch

    NemotronHDFlashDrafter(NemotronHEngine& target, const std::string& kernel_dir, const std::string& draft_dir);

    const NHDFlashConfig& cfg() const { return cfg_; }
    int max_draft() const { return kMaxDraft; }

    // Project tap rows r0 .. r0+n-1 of the target's last forward into the context K/V of every draft layer, for
    // target positions [pos0, pos0 + n). Call only for committed rows.
    void ingest_context(int pos0, int n, int r0);
    // Greedy drafts: K tokens after anchor_tok at anchor_pos (context holds positions < anchor_pos).
    void propose(int anchor_tok, int anchor_pos, int K, int* draft_out);

private:
    NemotronHEngine& target_;
    L0Runtime& l0_;
    NHDFlashConfig cfg_;
    int n_taps_ = 0;
    int num_lm_wg_ = 0;
    int ctx_pos_ = 0;  // context positions [0, ctx_pos_) are ingested

    ze_module_handle_t mod_df2_ = nullptr, mod_q4df_ = nullptr, mod_q4df_128_ = nullptr, mod_q4_128_ = nullptr;
    ze_kernel_handle_t k_rmsnorm_ = nullptr, k_add_rmsnorm_ = nullptr, k_embed_blk_ = nullptr, k_ctx_kv_ = nullptr,
                       k_taps_gather_ = nullptr, k_qkv_rope_ = nullptr, k_attn_split_ = nullptr, k_attn_xmx_ = nullptr,
                       k_attn_merge_ = nullptr,
                       k_actq8_ = nullptr, k_i8_nosplit_ = nullptr, k_i8_ks8_ = nullptr, k_i8_ks16_ = nullptr,
                       k_silu_mul_ = nullptr;

    struct Layer {
        void* input_layernorm = nullptr;
        void* post_attention_layernorm = nullptr;
        void* q_norm = nullptr;
        void* k_norm = nullptr;
        Q4Linear qkv;      // INT8 VNNI [(Hq + 2 Hkv) * D, H]
        Q4Linear kv;       // view of qkv's K|V rows (context projection)
        Q4Linear o;        // [H, Hq * D]
        Q4Linear gate_up;  // [2 I, H]
        Q4Linear down;     // [H, I]
        void* k_cache = nullptr;  // BF16 [max_seq, Hkv, D]
        void* v_cache = nullptr;
    };
    void* fc_ = nullptr;  // BF16 [H, n_taps * H]
    ze_kernel_handle_t k_bf16_gemm_ = nullptr;
    std::string rope_desc_;  // startup line
    void* embed_ = nullptr;
    void* hidden_norm_w_ = nullptr;
    void* final_norm_w_ = nullptr;
    void* d_inv_freq_ = nullptr;
    std::vector<Layer> layers_;

    static constexpr int kMaxSplits = 16;
    static constexpr int kRows = 8;
    void* d_ctx_in_ = nullptr;
    void* d_fc_out_ = nullptr;
    void* d_ctx_norm_ = nullptr;
    void* d_ctx_kv_ = nullptr;
    void* d_h_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_qkv_ = nullptr;
    void* d_q_ = nullptr;
    void* d_kb_ = nullptr;
    void* d_vb_ = nullptr;
    void* d_part_o_ = nullptr;
    void* d_part_ml_ = nullptr;
    void* d_attn_out_ = nullptr;
    void* d_o_out_ = nullptr;
    void* d_mlp_gu_ = nullptr;
    void* d_mlp_act_ = nullptr;
    void* d_mlp_out_ = nullptr;
    void* d_xi8_ = nullptr;
    void* d_xsx_ = nullptr;
    void* d_anchor_ = nullptr;
    void* d_logits_ = nullptr;
    void* d_wg_val_ = nullptr;
    void* d_wg_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    int* h_anchor_ = nullptr;
    int* h_out_tok_ = nullptr;

    void load_weights(const std::string& draft_dir);
    void alloc_scratch();
    void launch_proj(void* x, const Q4Linear& w, void* y, int B);
};

} // namespace xe2
