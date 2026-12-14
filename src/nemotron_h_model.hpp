// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemotronH (model_type nemotron_h) on one GPU for xebit4_mixed checkpoints (docs/QUANTIZING-MODELS.md 1.7) and
// unmodified exllamav3 EXL3 mul1 checkpoints (src/nemotron_h_exl3.hpp: dense spine unpacked to int8_had128 at load,
// routed relu2 experts and lm_head on the native mul1 trellis kernels of kernels/qwen4_exl3.cl).
// Decode: one token per step through all layers (Mamba-2 conv + SSM state, BF16 KV for the attention layers, XeBit4
// routed experts + int8_had128 everything else, BF16 lm_head), then a greedy argmax or the full FP32 logits.
// Prompt: chunks of up to kMaxChunk tokens per pass (int8 linears as W8A16 XMX GEMMs, the Mamba conv and SSM scan
// in token order inside one launch, XMX causal prefill attention, routed experts sorted by expert into tiles of up to
// kMoeTile (token, expert) pairs that each read their expert's weights once).
// The recurrent state only moves forward: a call must continue the sequence (positions[0] == the next position) or
// restart it at position 0. `serve` runs one request at a time on this engine: every request restarts at position 0.
// Speculative verify (src/nemotron_h_verify.cpp) checks 1 + K rows with the decode kernels and leaves the Mamba state
// alone until commit_verify replays the accepted rows. TP/PP, prefix cache and multi-slot batching are not implemented
// and are rejected by the CLI.
#include "l0_runtime.hpp"
#include "nemotron_h_config.hpp"
#include "qwen4_exl3.hpp"
#include "sampler.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace xe2 {

// Split-KV decode attention: split count per position bucket. Serial decode and every verify row use the bucket of
// their own position, so a row's attention arithmetic does not depend on the batch.
inline constexpr int kNhSplits[6] = {1, 8, 16, 32, 64, 128};
inline int nh_split_bucket(int pos) {
    return pos < 128 ? 0 : pos < 2048 ? 1 : pos < 8192 ? 2 : pos < 32768 ? 3 : pos < 65536 ? 4 : 5;
}

class NemotronHEngine {
public:
    struct I8Linear {  // int8_had128: VNNI-packed [N/16, K/32, 128] uint32 + FP32 row scale; input FWHT128-rotated
        void* w = nullptr;
        void* sc = nullptr;
        int K = 0, N = 0, ks = 1;
    };
    struct X4Stack {  // stacked XeBit4 routed experts [E, K/8, N] / [E, K/64, N] / [E, N]
        void* q = nullptr;
        void* u = nullptr;
        void* d = nullptr;
    };
    struct X3Stack {  // EXL3 mul1 routed experts of one projection: trellis [E, (K/128) * 2 * bits2, N] u32,
        void* w = nullptr;  // suh [E, K] and svh [E, N] F16 (K, N padded to 128; padded output columns have svh 0)
        void* suh = nullptr;
        void* svh = nullptr;
        int bits2 = 0, K = 0, N = 0;
    };
    struct Layer {
        NemotronHLayer type = NemotronHLayer::Mamba;
        void* norm = nullptr;
        // Mamba-2
        I8Linear in_proj, out_proj;
        void* conv_w = nullptr;
        void* conv_b = nullptr;
        void* A_log = nullptr;
        void* Dskip = nullptr;
        void* dt_bias = nullptr;
        void* gnorm = nullptr;
        void* conv_state = nullptr;  // [conv_k - 1, conv_dim] BF16
        void* ssm_state = nullptr;   // [heads, head_dim, state] FP32
        // attention (q | k | v fused into one int8 linear)
        I8Linear qkv, o;
        void* k_cache = nullptr;  // [max_seq, Hkv, D] BF16
        void* v_cache = nullptr;
        // MoE
        void* router = nullptr;       // BF16 [E, H]
        void* router_bias = nullptr;  // F32 [E]
        I8Linear sh_up, sh_down;
        X4Stack up, down;
        X3Stack x3_up, x3_down;  // Exl3Mul1 only
    };

    // Prompt rows per batched pass (scratch is sized for it, about 0.9 GiB): 4,096 rows keep the int8 GEMMs and the
    // expert tiles fuller than 1,024 (4K prompt 6,187 -> 7,184 tok/s on 1x B70, TS profile).
    static constexpr int kMaxChunk = 4096;
    static constexpr int kMoeTile = 16;     // pairs per expert tile (NH_X4T_ROWS in kernels/qwen4_moe_kernels.cl)
    static constexpr int kBucketChunk = 2048;  // Q4_BUCKET_CHUNK in kernels/qwen4_moe_kernels.cl

    L0Runtime& l0_;
    NemotronHConfig cfg_;
    int max_seq_ = 0;
    bool use_graph_replay_ = true;

    NemotronHEngine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir, int max_seq);

    // Runs tok_ids[0..M) at positions[0..M): M == 1 as one decode step, M >= 2 in batched chunks of <= kMaxChunk rows.
    // positions must be contiguous and either continue the current sequence or start a new one at 0 (which clears the
    // recurrent state). With compute_lm_head, the greedy next token of the last row goes to out_next_tokens[M - 1] and
    // its logits to dump_last_logits when given.
    void forward_batch(const int* tok_ids, const int* positions, int M, int* out_next_tokens, bool compute_lm_head = true,
                       float* dump_last_logits = nullptr);
    void read_topk_logits(int rows, int K, float* out_val, int* out_idx);
    // The 64 largest last-row logits (descending, ties by lower id), the softmax mass the CPU top-p sampler would sum
    // over the whole vocabulary at this temperature and whether the row holds a NaN (kernels/xe2_ops.cl
    // logit_mass_f32_stage1/2), for Sampler::sample_nucleus_from_topk.
    void read_top64_and_mass(float temperature, GpuTop64Mass& out);
    void read_all_logits(float* dst, int rows);

    // ---- Speculative verify (src/nemotron_h_verify.cpp) ----
    static constexpr int kMaxVerifyRows = 8;  // the anchor + up to 7 drafts
    // Copy the output of each listed layer (residual stream after that layer, HF hidden_states[L + 1]) for every row of
    // every later forward into tap slot j: d_taps_ [n_taps][kMaxChunk][H] BF16. Call before the first forward.
    void enable_taps(const std::vector<int>& layer_ids);
    // Rows pos..pos+M-1 (pos == the next position, 1 <= M <= kMaxVerifyRows) with the arithmetic of M serial decode
    // steps: greedy next token of row r -> out_next[r]. The Mamba conv/SSM state does not move; commit_verify(n) must
    // follow before any other forward. K/V of all M rows are written; rows past the commit are overwritten later.
    void verify_rows(const int* tok_ids, int pos, int M, int* out_next);
    // Advance the Mamba state over the first n verified rows (1 <= n <= M), as n serial steps would.
    void commit_verify(int n);
    // Logits of verify row r (same bits as the serial step's logits for that token).
    void read_verify_logits(int row, float* dst);
    void read_verify_topk(int row, int K, float* out_val, int* out_idx);
    void read_verify_top64_and_mass(int row, float temperature, GpuTop64Mass& out);
    // Debug / tests: every Mamba conv state then every SSM state, layer order (bytes as on the device).
    std::vector<uint8_t> read_recurrent_state();
    int next_pos() const { return next_pos_; }

private:
    friend class NemotronHDFlashDrafter;
    ze_module_handle_t mod_xe2_ = nullptr, mod_moe_ = nullptr, mod_moe_pre_ = nullptr, mod_i8_ = nullptr, mod_i8_pre_ = nullptr;
    ze_kernel_handle_t k_embed_ = nullptr, k_rmsnorm_ = nullptr, k_add_rmsnorm_ = nullptr, k_fwht_ = nullptr,
                       k_i8_ = nullptr, k_conv_ = nullptr, k_ssm_ = nullptr, k_gnorm_ = nullptr, k_relu2_ = nullptr,
                       k_router_ = nullptr, k_up_ = nullptr, k_down_ = nullptr, k_qkv_store_ = nullptr, k_attn_ = nullptr,
                       k_attn_s2_ = nullptr, k_gemv_f32_ = nullptr, k_argmax_s1_ = nullptr, k_argmax_s2_ = nullptr,
                       k_topk_s1_ = nullptr, k_topk_s2_ = nullptr, k_conv_chunk_ = nullptr, k_conv_state_ = nullptr,
                       k_ssm_chunk_ = nullptr, k_attn_pre_ = nullptr, k_i8_pre_ = nullptr, k_bucket_hist_ = nullptr,
                       k_bucket_scatter_ = nullptr, k_up_tile_ = nullptr, k_down_tile_ = nullptr, k_moe_reduce_ = nullptr,
                       k_mass_s1_ = nullptr, k_mass_s2_ = nullptr;
    // Exl3Mul1 kernels (kernels/qwen4_exl3.cl): 128-GRF decode / glue module and 256-GRF prefill module
    ze_module_handle_t mod_x3_ = nullptr, mod_x3_128_ = nullptr;
    ze_kernel_handle_t k_x3_in_ = nullptr, k_x3_moe_in_ = nullptr, k_x3_red_ = nullptr, k_x3_grp_ = nullptr;
    std::array<ze_kernel_handle_t, 9> k_x3_moe_dec_{}, k_x3_moe_pre_{}, k_x3_moe_pre32_{}, k_x3_lm_{};  // by bits2 index
    void* d_x3_a_ = nullptr;  // FP16 rotated rows [kMaxChunk * top_k, max(H, routed_down_k_pad)]
    void* d_x3_grp_ = nullptr;  // verify rows' unique-expert table [3 * x3_grp_stride_] (qwen4_moe_group_m8)
    int x3_grp_stride_ = 0;     // 64 when kMaxVerifyRows * top_k <= 64, else 128

    std::vector<Layer> layers_;
    void* embed_ = nullptr;
    void* norm_f_ = nullptr;
    void* lm_head_ = nullptr;      // BF16 [V, H] (xebit4_mixed); nullptr for Exl3Mul1
    Q4Exl3Part lm_x3_;             // Exl3Mul1: native mul1 lm_head (FP32 logits)
    bool exl3_ = false;            // cfg_.quant == Exl3Mul1
    int zx_n_ = 0;                 // row width of in_proj's output rows: mamba_in_proj_n, or its 128-padded EXL3 width
    std::map<int, void*> signs_;  // Hadamard-128 sign vector per rotated input width K
    void* zero_inv_freq_ = nullptr;  // [head_dim / 2] zeros: the RoPE store with angle 0 is an exact copy (no RoPE)
    void* dummy_ = nullptr;
    void* ones_ = nullptr;  // FP32 1.0 per row: the shared expert is ungated

    // scratch: kMaxChunk rows (a decode step uses row 0)
    void* d_tok_ = nullptr;
    void* d_pos_ = nullptr;
    void* d_hidden_ = nullptr;
    void* d_norm_ = nullptr;
    void* d_xr_ = nullptr;
    void* d_zx_ = nullptr;
    void* d_conv_ = nullptr;
    void* d_y_ = nullptr;
    void* d_g_ = nullptr;
    void* d_gr_ = nullptr;
    void* d_delta_ = nullptr;
    void* d_qkv_ = nullptr;
    void* d_q_ = nullptr;
    void* d_attn_ = nullptr;
    void* d_mid_o_ = nullptr;
    void* d_mid_ml_ = nullptr;
    void* d_rlogits_ = nullptr;
    void* d_ids_ = nullptr;
    void* d_wts_ = nullptr;
    void* d_su_ = nullptr;
    void* d_sa_ = nullptr;
    void* d_sar_ = nullptr;
    void* d_sh_ = nullptr;
    void* d_act_ = nullptr;
    void* d_actr_ = nullptr;
    void* d_logits_ = nullptr;
    void* d_wg_val_ = nullptr;
    void* d_wg_idx_ = nullptr;
    void* d_out_tok_ = nullptr;
    void* d_topk_part_val_ = nullptr;
    void* d_topk_part_idx_ = nullptr;
    void* d_topk_val_ = nullptr;
    void* d_topk_idx_ = nullptr;
    void* d_mass_part_ = nullptr;
    void* d_mass_ = nullptr;
    // prompt-chunk routed experts grouped by expert (qwen4 bucket sort): counts, tiles, slot permutations, per-slot rows
    void* d_bk_counts_ = nullptr;
    void* d_bk_tiles_ = nullptr;
    void* d_bk_ntiles_ = nullptr;
    void* d_bk_perm_ = nullptr;
    void* d_bk_inv_ = nullptr;
    void* d_moe_y_ = nullptr;
    int num_lm_wg_ = 0;
    int next_pos_ = 0;

    int* h_tok_ = nullptr;  // pinned ring for the immediate path
    int* h_pos_ = nullptr;
    int ring_ = 0;
    int* h_graph_tok_ = nullptr;
    int* h_graph_pos_ = nullptr;
    int* h_graph_out_ = nullptr;
    int* h_out_ = nullptr;
    int* h_chunk_tok_ = nullptr;  // pinned [kMaxChunk] staging for a batched pass
    int* h_chunk_pos_ = nullptr;
    ze_command_list_handle_t graphs_[6][2]{};  // [attention split bucket][with lm_head]

    // speculative verify state
    std::vector<int> tap_slot_;     // per layer: tap slot or -1
    std::vector<int> tap_layers_;
    void* d_taps_ = nullptr;        // [n_taps][kMaxChunk][H] BF16
    std::vector<void*> v_zx_;       // per Mamba layer: verify rows of in_proj's output [kMaxVerifyRows, NP] BF16
    std::vector<void*> v_conv_;     // per Mamba layer: verify rows of the conv output [kMaxVerifyRows, CD] BF16
    void* d_ssm_tmp_ = nullptr;     // one layer's SSM state, scanned by verify instead of the live state
    void* d_vmid_o_ = nullptr;      // verify split-attention partials [kMaxVerifyRows, Hq, 128, D] FP32
    void* d_vmid_ml_ = nullptr;
    void* d_vlogits_ = nullptr;     // [kMaxVerifyRows, V] FP32
    void* d_vwg_val_ = nullptr;
    void* d_vwg_idx_ = nullptr;
    void* d_vout_ = nullptr;        // [kMaxVerifyRows] I32
    int* h_vtok_ = nullptr;         // pinned [kMaxVerifyRows]
    int* h_vpos_ = nullptr;
    int* h_vout_ = nullptr;
    int verify_m_ = 0;              // rows of the pending verify (0: none)
    int verify_pos_ = 0;

    void alloc_verify();
    void verify_body(int M);
    void capture_tap(int layer, int rows);
    void i8_dec_rows(const I8Linear& lin, void* x, void* y, int M);

    void load(const std::string& kernel_dir, const std::string& model_dir);
    void load_exl3_kernels(const std::string& kernel_dir);
    // The one launch site of the lm_head (BF16 GEMV or the EXL3 mul1 kernel): FP32 logits of M rows (M <= 16).
    void lm_head_rows(void* x, void* logits, int M);
    // Exl3Mul1 routed experts + shared-expert combine into d_delta_ (d_ids_ / d_wts_ / d_sh_ ready). Decode / verify:
    // one (row, expert) pair per work-group z (arithmetic independent of M); prompt chunks: pairs sorted by expert
    // into tiles that each read their expert's weights once.
    void moe_x3_rows(const Layer& L, int M);
    void moe_x3_chunk(const Layer& L, int M);
    void reset_state();
    void step_body(int num_splits, bool head);
    void chunk_body(int M, bool head);
    void i8(const I8Linear& lin, void* x, void* y);
    void i8_rows(const I8Linear& lin, void* x, void* y, int M);
    void fwht(void* x, void* signs, void* y, int K, int rows);
    // Mamba-2 chunk kernels over M rows in token order; the one call site of each kernel's launch ABI.
    // GPU top-k / top-64 + softmax mass of one FP32 logits row (d_logits_ or a verify row); one launch site each.
    void topk_of_row(void* logits, int K, float* out_val, int* out_idx);
    void top64_and_mass_of_row(void* logits, float temperature, GpuTop64Mass& out);
    void mamba_conv_rows(const Layer& L, void* xbc, void* conv_out, int M);  // conv + SiLU; reads L.conv_state only
    void mamba_conv_state_rows(const Layer& L, void* xbc, int M);            // shift M rows into L.conv_state
    void mamba_ssm_rows(const Layer& L, void* conv, void* dt, void* ssm_state, int M);  // scan; updates ssm_state
};

} // namespace xe2
