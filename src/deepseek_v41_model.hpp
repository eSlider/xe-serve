// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1-Flash text engine (model_type deepseek_v41 / deepseek_v41_text).
//
// A port of the official inference/model.py forward pass onto kernels/deepseek_v41_ops.cl:
//   embed -> 4 mHC copies -> 40 x [Engram?] [mHC pre -> CSA2 attention -> mHC post] [mHC pre -> MoE -> mHC post]
//   -> mHC collapse -> RMSNorm -> fp32 head.
// Same semantics as the reference, including its limits: a prompt is prefilled in ONE call from position 0, and
// every later call is a decode step of one token. Batch 1. Vision and the DSpark draft head are not ported.
//
// Weights: the released schema (FP8 e4m3 dense + 32x32 ue8m0 scales, MXFP4 experts packed in I8 with ue8m0 per 32,
// FP8 Engram rows), plus the `engram.*` hash metadata tensors. Two opt-in compressed forms are accepted: XeBit3
// (xebit3_g16_v1) routed experts and LM4 Engram tables. docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md is the contract
// for every tensor and file. Anything else fails closed. DeepseekV41Model::validate() runs every check without a GPU.
//
// Routed experts live in a VRAM slot pool (global LRU over layer * E + expert). When the pool cannot hold every
// expert, misses come from a pinned host tier (LRU of whole experts) and then from the checkpoint (pread, O_DIRECT
// where possible). A layer whose routed experts exceed the pool runs in waves of at most `slots` experts.
#include "deepseek_v41_engram.hpp"
#include "exl3_dense_prefill.hpp"
#include "l0_runtime.hpp"
#include "qwen4_exl3.hpp"
#include "qwen4_moe_tiers.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe2 {

enum class DsExecPhase { Prefill, Decode, Verify, Draft };
enum class DsOutputMode { None, Last, All };

struct DeepseekV41Config {
    int vocab = 0, H = 0, inter = 0, n_layers = 0, n_heads = 0, head_dim = 0, rope_dim = 0;
    int q_lora = 0, o_lora = 0, o_groups = 0;
    float swiglu_limit = 0.0f, norm_eps = 0.0f;
    double rope_theta = 0, compress_rope_theta = 0, rope_factor = 1;
    int orig_seq = 0, beta_fast = 0, beta_slow = 0;
    int E = 0, top_k = 0;
    bool norm_topk = true;
    float route_scale = 1.0f;
    int window = 0;
    std::vector<int> compress_ratios, kv_src, idx_src;
    int idx_heads = 0, idx_dim = 0, idx_topk = 0, cand_src = -1, cand_blocks = 0, cand_bs = 0;
    int hc = 0, sinkhorn = 0;
    float hc_eps = 0.0f;
    std::vector<int> engram_layers;
    std::vector<int64_t> engram_rows;
    int engram_max_ngram = 0, engram_heads = 0, engram_dim = 0;
    int eos = 1, bos = 0;
    // DSpark speculative head (mtp.0..dspark_n_layers-1)
    int dspark_n_layers = 0;
    int dspark_block_size = 0;
    int dspark_noise_token_id = -1;
    int dspark_markov_rank = 0;
    int dspark_E = 0;
    int dspark_top_k = 0;
    std::vector<int> dspark_target_layers;
    // routed experts: "fp4" (native MXFP4), "xebit3_g16_v1", or "exl3_mul1" (native zero-conversion EXL3 mul1)
    std::string expert_dtype = "fp4";
    bool is_exl3 = false;
    uint64_t had_seed = 0;
    std::vector<std::pair<int, std::string>> had_sign_sha;   // (K, sha256 hex)

    static DeepseekV41Config from_file(const std::string& config_json);
    bool is_kv_src(int l) const;
    bool is_idx_src(int l) const;
    int engram_index(int l) const;
    bool has_dspark_config() const { return dspark_n_layers > 0 && dspark_block_size > 0 && !dspark_target_layers.empty(); }
};

struct DeepseekV41Options {
    std::string kernel_dir = "kernels";
    int device = 0;                       // used only when the model creates its own runtime
    int max_seq_len = 4096;
    int expert_vram_slots = -1;           // -1 = every routed expert resident if it fits, else auto from free VRAM
    int expert_host_slots = -1;           // host tier size in experts; -1 = auto (0 when every expert is resident)
    std::vector<std::string> engram_dirs; // extra directories searched for Engram tables (FP8 safetensors, LM4 .bin)
    DsEngramFormat engram_format = DsEngramFormat::Auto;   // Auto: the only format found per layer
    size_t engram_cache_rows = 1u << 20;
    int io_threads = 12;
    uint64_t vram_reserve_bytes = 2816ull << 20;   // VRAM left free when sizing the expert pool (1 GiB L0 reserve + 1.75 GiB tiled scratch)
    bool capture_taps = false;            // tests: per-layer residual taps + layer 0-2 sub-block taps (adds syncs)
    int layer_begin = 0, layer_end = -1;  // pipeline stage: layers [begin, end); -1 = num_hidden_layers
    uint64_t expert_host_bytes = 0;       // host tier budget when expert_host_slots == -1 (0 = auto unless host_tier_disabled)
    bool host_tier_disabled = false;      // explicit --moe-host-gb 0 disables persistent host expert tier
    bool load_dspark = true;              // load mtp.* DSpark drafter weights on the last stage when present
    float moe_cache_bias = 0.0f;          // opt-in near-tie cache-conditional routing (0 = OFF / exact ndiff=0)
};

// What crosses a pipeline stage boundary (host copies): the residual stream and pre-mix of the last finished layer,
// plus the shared attention state of the newest compressed-KV / index-key / top-k / candidate sources.
struct DsStageState {
    int start_pos = 0;
    std::vector<uint16_t> h;      // [S, hc * H] bf16
    std::vector<float> pm;        // [S, hc] fp32
    int cmp_owner = -1, cmp_ratio = 0, cmp_from = 0, cmp_to = 0;
    std::vector<uint16_t> cmp_kv; // rows [cmp_from, cmp_to) x head_dim
    int idx_owner = -1, idx_ratio = 0, idx_from = 0, idx_to = 0;
    std::vector<uint16_t> idx_k;  // rows [idx_from, idx_to) x index_head_dim
    int nc = 0;
    std::vector<int32_t> topk;    // [S, nc]
    int keep_tc = 0;
    int keep_nb = 0;
    std::vector<uint8_t> keep;    // [S, keep_nb] block-level mask
    // Optional DSpark target-layer taps [target_idx] -> [S_tail, H] bf16 if a target layer sits on an earlier stage
    int dspark_tail = 0;
    std::vector<std::vector<uint16_t>> dspark_taps;
};

class DeepseekV41Model {
public:
    static constexpr int kMaxVerify = 16;
    DeepseekV41Model(const std::string& model_dir, const DeepseekV41Options& opt);    // owns a runtime on opt.device
    DeepseekV41Model(L0Runtime& rt, const std::string& model_dir, const DeepseekV41Options& opt);
    // Every fail-closed check of the loader (config, tensor names / dtypes / shapes, expert format, Hadamard sign
    // hashes, Engram hash metadata, Engram tables incl. LM4 headers and a decode of the first and last row), with no
    // GPU and no device allocation. Returns a report; throws std::runtime_error on the first violation.
    static std::string validate(const std::string& model_dir, const DeepseekV41Options& opt);
    ~DeepseekV41Model();
    DeepseekV41Model(const DeepseekV41Model&) = delete;
    DeepseekV41Model& operator=(const DeepseekV41Model&) = delete;

    // start_pos == 0: prefill the whole prompt. start_pos > 0: 1 token (decode) or S tokens (speculative verify).
    // logits: fp32 [vocab] of the last position (or [S * vocab] when all_logits == true). Returns greedy last token.
    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits, bool all_logits = false);
    // One pipeline stage of the same call. The first stage embeds the tokens; a later stage reads io (written by the
    // previous stage). A stage that is not the last writes io and returns -1; the last one returns the greedy token.
    int forward_stage(const std::vector<int32_t>& tokens, int start_pos, DsStageState* io, std::vector<float>* logits,
                      bool all_logits = false);
    int forward_stage_ex(const std::vector<int32_t>& tokens, int start_pos, DsStageState* io, std::vector<float>* logits,
                         DsExecPhase phase, DsOutputMode out_mode);
    // Lossless rollback after a multi-token verify call at last_verify_start_pos_ to keep_pos.
    void rollback(int keep_pos);
    // DSpark speculative drafter (available on the last stage when mtp.* weights are loaded).
    bool has_dspark() const { return dspark_.loaded; }
    void dspark_seed_prefill(int prompt_len);
    void dspark_propose(int next_tok, int n_acc, int acc_start_pos, int draft_k,
                        const SamplingParams& sp, Sampler& sampler, bool greedy,
                        std::vector<int>& out_drafts,
                        std::vector<std::vector<int>>& out_q_ids,
                        std::vector<std::vector<float>>& out_q_probs);
    int layer_begin() const { return lb_; }
    int layer_end() const { return le_; }
    void reset();

    const DeepseekV41Config& config() const { return cfg_; }
    int max_seq_len() const { return opt_.max_seq_len; }
    std::vector<float> layer_tap(int layer) const { return taps_.at((size_t)layer); }
    // Prefill sub-block taps of layers 0-2 (capture_taps): "layer<l>.attn.in_last" / "attn.out_last" / "ffn.in_last" /
    // "ffn.out_last" (last row, fp32) and "layer<l>.gate.idx_last" (router ids as floats).
    const std::unordered_map<std::string, std::vector<float>>& debug_taps() const { return dbg_; }
    // Runs layer l's MoE alone on bf16 rows [n, H]; returns bf16 rows widened to fp32 (op-level parity tests).
    std::vector<float> debug_moe(int l, const std::vector<uint16_t>& rows);
    // Runs layer l's attention alone as a prefill of bf16 rows [n, H] (overwrites that layer's caches; call reset()
    // before reusing the model). Taps "dbg.attn.<proj>.{in,out}_last" for wq_a, q_norm, wq_b, wkv, kv_norm, wo_b.
    std::vector<float> debug_attention(int l, const std::vector<uint16_t>& rows);
    // Fetches and decodes table rows of engram layer li (FP8 or LM4) on the GPU; bf16 [n, 256] widened to fp32.
    std::vector<float> debug_engram_rows(int li, const std::vector<int64_t>& rows);
    std::string describe() const;
    std::string tier_stats() const;

private:
    struct Fp8Lin { void* w = nullptr; void* s = nullptr; int N = 0, K = 0; };
    struct Exl3Lin { void* w_pack = nullptr; void* suh = nullptr; void* svh = nullptr; int N = 0, K = 0, bits2 = 0; };
    struct DsLin {
        enum class Kind { None, Fp8, Exl3, Bf16 } kind = Kind::None;
        Fp8Lin fp8;
        Exl3Lin exl3;
        void* bf16 = nullptr;
        int N = 0, K = 0;
    };
    struct Exl3ExpertMeta {
        std::array<int, 3> bits2{};     // w1, w3, w2
        std::array<size_t, 9> off{};    // packed slab offsets: (w_pack, suh, svh) x (w1, w3, w2)
        size_t total_bytes = 0;
        // Contiguous on-disk extent (all 9 tensors in one shard within <= 64 KiB gap -> 1 O_DIRECT pread)
        bool contiguous = false;
        uint32_t ext_file_idx = 0;
        uint64_t ext_file_off = 0;
        size_t ext_bytes = 0;
        std::array<size_t, 9> raw_off{}; // byte offset of each of the 9 parts inside [0, ext_bytes)
    };
    struct Layer {
        enum class ExpertFmt { Fp4, XeBit3, Exl3 };
        ExpertFmt expert_fmt = ExpertFmt::Fp4;
        int ratio = 0;
        bool kv_src = false, idx_src = false, owns_k = false, cand_src = false, uses_cand = false;
        int engram = -1;
        void* attn_norm = nullptr; void* ffn_norm = nullptr;
        void* hc_attn_fn = nullptr; void* hc_attn_scale = nullptr; void* hc_attn_base = nullptr;
        void* hc_ffn_fn = nullptr; void* hc_ffn_scale = nullptr; void* hc_ffn_base = nullptr;
        DsLin wq_a, wq_b, wkv, wo_a, wo_b;
        std::vector<Exl3Lin> wo_a_slices;   // EXL3 checkpoints store wo_a as o_groups slices
        void* q_norm = nullptr; void* kv_norm = nullptr; void* sink = nullptr;
        // compressor
        DsLin c_wkv, c_wgate; void* c_norm = nullptr;
        // indexer
        DsLin i_wq_b; void* i_wproj = nullptr; void* i_wk = nullptr; void* i_knorm = nullptr;
        // moe
        void* gate_w = nullptr; void* gate_b = nullptr;
        DsLin sw1, sw2, sw3;
        // engram
        DsLin e_wkv; void* e_wqk = nullptr;
        // caches
        void* win_kv = nullptr;          // [window, 512] bf16 ring
        void* win_kv_bak = nullptr;      // [kMaxVerify, 512] bf16 rollback backup
        void* cmp_kv = nullptr;          // kv source: [max_seq / ratio, 512] bf16
        void* idx_k = nullptr;           // index-key owner: [max_seq / ratio, 128] bf16
        void* c_state_kv = nullptr;      // ratio > 1: [ratio, 512] fp32
        void* c_state_sc = nullptr;
        void* c_state_kv_bak = nullptr;  // ratio > 1: [ratio, 512] fp32 rollback backup
        void* c_state_sc_bak = nullptr;
        void* c_verify_kv = nullptr;     // ratio > 1: [kMaxVerify, 512] fp32 rollback tail
        void* c_verify_sc = nullptr;
        // expert checkpoint tensors, part order of ExpertLayout (nullptr = optional part absent)
        int n_experts = 0;
        int top_k = 0;
        int pool_id = 0;
        int pool_key_base = 0;
        std::vector<std::vector<const TensorView*>> experts;
        std::vector<Exl3ExpertMeta> exl3_meta;
    };

    struct DSparkState {
        bool loaded = false;
        std::vector<Layer> layers;
        DsLin main_proj;
        void* main_norm = nullptr;
        void* out_norm = nullptr;
        const TensorView* markov_w1_tv = nullptr;  // host mmap BF16 [vocab, markov_rank]
        void* markov_w2 = nullptr;                 // GPU BF16 [vocab, markov_rank]
        std::vector<float> conf_w;                 // host F32 [H + markov_rank]
        const TensorView* embed_tv = nullptr;      // host mmap BF16 [vocab, H]
        std::vector<uint16_t> noise_row_bf16;      // cached BF16 [H] for dspark_noise_token_id
        void* d_main_hidden = nullptr;             // GPU BF16 [tail, n_targets * H]
        size_t main_hidden_cap = 0;
        int main_hidden_rows = 0;
        int main_hidden_pos0 = 0;
    };
    DSparkState dspark_;
    int last_verify_start_pos_ = -1;
    int last_verify_len_ = 0;

    struct SharedAttn {   // newest source of each shared attention input (layers run in order)
        void* cmp_kv = nullptr; int cmp_owner = -1, cmp_ratio = 0;
        void* idx_k = nullptr;  int idx_owner = -1, idx_ratio = 0;
        void* topk = nullptr;   int nc = 0;
        void* keep = nullptr;   int keep_tc = 0, keep_nb = 0;
    };
    SharedAttn sh_;
    // keys are owner layer * 2 + kind (0 = compressed KV, 1 = index keys)
    std::unordered_map<int, int> exported_;     // cache rows already sent to the next stage
    std::unordered_map<int, void*> mirror_;     // local copy of a cache owned by a layer of an earlier stage
    int lb_ = 0, le_ = 0;
    void export_shared(DsStageState& io, int S);
    void import_shared(const DsStageState& io, int S);

    struct DryRun {};
    DeepseekV41Model(DryRun, const std::string& model_dir, const DeepseekV41Options& opt);   // validate()
    bool dry_ = false;
    std::string report_;
    std::unique_ptr<L0Runtime> own_rt_;
    L0Runtime* rt_ = nullptr;
    DeepseekV41Options opt_;
    DeepseekV41Config cfg_;
    SafetensorsStore st_;
    std::vector<std::unique_ptr<SafetensorsStore>> extra_st_;
    ze_module_handle_t mod_ = nullptr;
    ze_module_handle_t mod_exl3_ = nullptr;
    ze_module_handle_t mod_exl3_128_ = nullptr;
    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_dense_dec_b3_ = nullptr;
    ze_kernel_handle_t k_exl3_dense_pre_f16_b3_ = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_dec_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_pre_f16_{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  k_exl3_dense_pre_i8_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_lmhead_dec_{};
    Exl3DpKernels exl3_dp_;
    bool exl3_prefill_i8_ = true;
    bool exl3_dp_enable_ = true;
    std::unordered_map<std::string, ze_kernel_handle_t> k_;
    std::vector<Layer> L_;
    void* embed_ = nullptr; void* head_ = nullptr; Exl3Lin head_exl3_; void* final_norm_ = nullptr;
    void* rope_main_ = nullptr; void* rope_cmp_ = nullptr;   // cos/sin tables [max_seq, rd/2, 2]

    // experts
    // Expert slot layout. MXFP4 parts: w1.weight w1.scale w3.weight w3.scale w2.weight w2.scale.
    // XeBit3 parts: (q_pack u_pack d_row bias_corr) for w1, w3, w2 (bias_corr optional, all or none).
    // EXL3 mul1 parts: (trellis suh svh) for w1, w3, w2 (repacked to w_pack in host/VRAM slots).
    bool x3_ = false, x3_bc_ = false, exl3_ = false;
    std::vector<std::string> part_names_;
    std::vector<size_t> part_off_;
    struct ExpertPool {
        Layer::ExpertFmt fmt = Layer::ExpertFmt::Fp4;
        std::vector<size_t> part_off;
        size_t slot_bytes = 0;
        int total_experts = 0;
        int vram_slots = 0;
        int host_slots = 0;
        void* slab = nullptr;
        std::unique_ptr<MoeHostTier> vram_idx, host_idx;
        std::vector<uint8_t*> host_chunks;
    };
    std::vector<ExpertPool> expert_pools_;
    void* signs_H_ = nullptr; void* signs_I_ = nullptr;   // XeBit3 Hadamard signs (int8) for K = H and K = inter
    std::unique_ptr<MoePreadPool> pool_;
    std::vector<int> shard_fd_buf_, shard_fd_dir_;
    // Double-buffered 4 KiB-aligned pinned host staging (2 lanes) for overlapped NVMe -> BCS -> GPU repack
    uint8_t* h_exl3_stage_[2] = {nullptr, nullptr};
    size_t h_exl3_stage_cap_[2] = {0, 0};
    bool h_exl3_stage_imported_[2] = {false, false};
    void ensure_exl3_host_stage(int lane, size_t bytes);
    // Persistent pinned host buffers for router & pair tables (zero per-layer allocs & safe async H2D)
    int32_t* h_moe_tok_ = nullptr;
    int32_t* h_moe_pid_ = nullptr;
    float* h_moe_pw_ = nullptr;
    int32_t* h_moe_ord_ = nullptr;
    int32_t* h_router_idx_ = nullptr;
    float* h_router_w_ = nullptr;
    size_t h_moe_cap_ = 0;
    void ensure_moe_host_bufs(size_t P_max);
    // Persistent CPU scratch arrays for zero-alloc MoE grouping (ascending expert order)
    std::vector<int> moe_cnt_, moe_off_, moe_cur_, moe_flat_, moe_ord_pos_;
    bool use_bcs_ = false;
    uint64_t epoch_ = 0;
    struct TierCounters {
        uint64_t vram_hit = 0, host_hit = 0, ckpt_read = 0, ckpt_bytes = 0, waves = 0;
        uint64_t host_demotes = 0, prefill_bypass = 0;
        double nvme_ms = 0.0, repack_ms = 0.0, h2d_ms = 0.0;
    } tc_;

    // engram
    DsEngramHash ehash_;
    std::unique_ptr<DsEngramStore> estore_;

    // per-call state
    std::unordered_map<std::string, std::pair<void*, size_t>> scratch_;
    std::vector<std::vector<float>> taps_;
    std::unordered_map<std::string, std::vector<float>> dbg_;
    void* engram_rows(int li, const std::vector<int64_t>& rows);
    void dbg_row(const std::string& key, const void* x, int row, int n);
    bool dbg_attn_ = false;
    int pos_ = 0;   // next position

    void init(const std::string& model_dir);
    void finish_report();
    std::string model_dir_;
    std::vector<void*> e_cent_;   // per engram layer: 16 fp32 LM4 centroids on the device (nullptr for FP8)
    void load_weights();
    void load_expert(Layer& y, const std::string& expert_prefix, int e);
    void load_dspark_weights();
    std::vector<std::pair<void*, size_t>> dev_owned_;
    void* dev_alloc(size_t bytes, size_t align);
    void* dalloc(size_t bytes);                       // device allocation helpers that are no-ops in validate()
    void dzero(void* p, size_t bytes);
    void dh2d(void* d, const void* h, size_t bytes);
    void dsync();
    void setup_experts();
    void build_rope_tables();
    ze_kernel_handle_t K(const char* name);
    void* buf(const std::string& name, size_t bytes);
    void* upload(const TensorView& tv);
    void* upload_tensor(const std::string& name, const std::string& dtype, std::vector<int64_t> shape);
    void* upload_tensor_bf16_or_f16(const std::string& name, std::vector<int64_t> shape);
    void* upload_tensor_f32_or_f16(const std::string& name, std::vector<int64_t> shape);
    Fp8Lin fp8(const std::string& prefix, int N, int K);
    Exl3Lin load_exl3(const std::string& prefix, int N, int K);
    DsLin load_dense_lin(const std::string& prefix, int N, int K, bool allow_bf16_or_f16 = false);
    void load_exl3_kernels();

    // ops
    void act_quant(void* x, void* q, void* s, int M, int K);
    void act_qdq(void* x, int M, int K);
    void fp8_linear(const void* xq, const void* xs, const Fp8Lin& w, void* y, int M, int x_stride, int group_n, int y_stride);
    void fp8_linear_bf16in(const void* x, const Fp8Lin& w, void* y, int M);   // act_quant + fp8_linear
    void exl3_linear_raw(const void* x, void* w_pack, void* suh, void* svh, void* y, int M, int N, int K, int bits2, bool out_f32 = false);
    void ds_linear_bf16in(const void* x, const DsLin& w, void* y, int M, bool out_f32 = false);
    void bf16_linear(const void* x, const void* w, void* y, int M, int N, int K, bool out_f32);
    void rmsnorm(const void* x, const void* w, void* y, int rows, int N);
    void rope(void* x, const void* table, int n_rows, int row_stride, int rows_per_tok, int pos0, int pos_step, bool inverse);

    void attention(int l, const void* x, void* out, int S, int start_pos, void* idx_win, int nw, bool for_verify = false);
    void dspark_attention(Layer& y, const void* x, void* out, int B, int pos_next, void* idx_win, int nw);
    void moe(Layer& y, int l_dbg, const void* x, void* out, int S, DsExecPhase phase);
    void engram(int li, void* h, int S, const std::vector<int64_t>& rows);
    void ensure_resident(Layer& y, const std::vector<int>& experts, std::vector<int>& slots, DsExecPhase phase, bool sync_wave);
};


// ---------------------------------------------------------------------------------------------------------------
// Pipeline parallelism over any number of GPUs (--pp N | auto, --devices). No card count or VRAM size is assumed:
// every device's usable VRAM is read from its runtime (total, or --vram-cap, minus vram_reserve_bytes), and the
// layers are cut into contiguous stages weighted by that capacity. Embed weights count against stage 0 and final
// norm + head against the last stage. Each stage then sizes its own routed-expert pool: every expert resident when
// the stage fits, else a VRAM LRU pool with a pinned host tier (shared out of the host budget) and checkpoint reads.

struct DsPipelinePlanInput {
    std::vector<uint64_t> layer_bytes;   // per layer, all weights incl. routed experts, plus its caches
    std::vector<uint64_t> layer_dense;   // per layer, everything except routed experts, plus its caches
    std::vector<uint64_t> device_cap;    // usable VRAM per candidate device, in device order
    uint64_t first_extra = 0;            // embed (stage 0)
    uint64_t last_extra = 0;             // final norm + head (last stage)
};
struct DsPipelinePlan {
    int stages = 0;
    std::vector<int> begin, end;         // layer range of each stage
    std::vector<uint64_t> need, cap;     // bytes for full residency vs usable bytes, per stage
    std::vector<bool> resident;          // stage holds every routed expert in VRAM
};
// pp > 0: exactly pp stages on the first pp devices. pp == 0 (auto): the fewest leading devices whose combined
// capacity holds everything resident, else every device. Throws when a stage cannot hold its dense weights.
DsPipelinePlan ds_plan_pipeline(const DsPipelinePlanInput& in, int pp);

struct DeepseekV41PipelineOptions {
    std::vector<int> devices;            // candidate device indices (empty = every visible device)
    int pp = 1;                          // stages; 0 = auto
    bool force_spirv = false;
    uint64_t host_budget_bytes = 0;      // pinned host RAM for all expert host tiers; 0 = auto from MemAvailable
    bool host_tier_disabled = false;     // explicit --moe-host-gb 0 disables persistent host expert tier
    DeepseekV41Options model;            // per-stage options (layer range and host bytes are set per stage)
};

class DeepseekV41Pipeline {
public:
    DeepseekV41Pipeline(const std::string& model_dir, const DeepseekV41PipelineOptions& opt);
    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits, bool all_logits = false);
    int forward_ex(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                   DsExecPhase phase, DsOutputMode out_mode);
    int prefill(const std::vector<int32_t>& prompt, int chunk_size, std::vector<float>* logits,
                bool seed_dspark = false, std::function<bool()> should_abort = nullptr);
    void rollback(int keep_pos);
    bool has_dspark() const { return !stages_.empty() && stages_.back()->has_dspark(); }
    void dspark_seed_prefill(int prompt_len) { stages_.back()->dspark_seed_prefill(prompt_len); }
    void dspark_propose(int next_tok, int n_acc, int acc_start_pos, int draft_k,
                        const SamplingParams& sp, Sampler& sampler, bool greedy,
                        std::vector<int>& out_drafts,
                        std::vector<std::vector<int>>& out_q_ids,
                        std::vector<std::vector<float>>& out_q_probs) {
        stages_.back()->dspark_propose(next_tok, n_acc, acc_start_pos, draft_k, sp, sampler, greedy,
                                       out_drafts, out_q_ids, out_q_probs);
    }
    void reset();
    const DeepseekV41Config& config() const { return stages_.front()->config(); }
    int max_seq_len() const { return stages_.front()->max_seq_len(); }
    int num_stages() const { return (int)stages_.size(); }
    DeepseekV41Model& stage(int i) { return *stages_.at((size_t)i); }
    const DsPipelinePlan& plan() const { return plan_; }
    std::string describe() const;
    std::string tier_stats() const;

private:
    std::vector<std::unique_ptr<L0Runtime>> rts_;
    std::vector<std::unique_ptr<DeepseekV41Model>> stages_;
    std::vector<int> stage_dev_;
    DsPipelinePlan plan_;
    DsStageState io_;
};

uint64_t ds_host_mem_available_bytes();   // /proc/meminfo MemAvailable

} // namespace xe2
