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
#include "dsv41_moe_prefill_plan.hpp"
#include "dsv41_exl3_group.hpp"
#include "exl3_dense_dec_sk.hpp"
#include "exl3_dense_prefill.hpp"
#include "l0_runtime.hpp"
#include "moe_link_policy.hpp"
#include "qwen4_exl3.hpp"
#include "qwen4_moe_hot_profile.hpp"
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

// Fail-closed scratch bound for one stage call (S rows, phase-independent upper bound over prefill/decode/verify/draft).
// The expert-pool headroom uses this with rows=kMaxVerify so any non-loan call fits; prefill borrows expert slots for
// the rest. Every term follows a buf() call site.
struct DsScratchParams {
    const DeepseekV41Config* cfg = nullptr;
    int max_top_k = 1;
    int max_experts = 1;
    bool exl3_moe = false, other_moe = false;
    uint64_t largest_exl3_slot = 0;   // largest offloading EXL3 slot (0 when every pool is resident)
    bool has_engram = false;
    bool dspark_taps = false;         // captures/imports DSpark target taps (or keeps the non-lendable main_hidden)
    bool dspark_layers = false;       // loaded DSpark MTP layers (draft/propose scratch)
    bool use_bcs = false;
    int rows = 1;
    bool chunked = false;
    int ctx_end = 1;
};
uint64_t ds_scratch_bound_bytes(const DsScratchParams& p);
uint64_t ds_scratch_headroom_bytes(const DsScratchParams& p, int max_verify_rows);
inline constexpr uint64_t kDsLoanKeepFreeBytes = 256ull << 20;

// Tight expert-slot packing over the byte capacity left after dense weights, mirrors, KV and reserves.
struct DsPoolDemand { uint64_t slot_bytes = 0; int total_experts = 0; };
std::vector<int> ds_pack_expert_slots(const std::vector<DsPoolDemand>& pools, uint64_t cap_bytes);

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
    // Runtime margin override for expert-pool sizing (0 = the runtime's --vram-reserve-mb / vram_reserve_bytes()).
    // The model reserves that margin plus a computed scratch headroom; expert slots are packed in the rest.
    uint64_t vram_reserve_bytes = 0;
    bool capture_taps = false;            // tests: per-layer residual taps + layer 0-2 sub-block taps (adds syncs)
    int layer_begin = 0, layer_end = -1;  // pipeline stage: layers [begin, end); -1 = num_hidden_layers
    uint64_t expert_host_bytes = 0;       // host tier budget when expert_host_slots == -1 (0 = auto unless host_tier_disabled)
    bool host_tier_disabled = false;      // explicit --moe-host-gb 0 disables persistent host expert tier
    bool load_dspark = true;              // load mtp.* DSpark drafter weights on the last stage when present
    float moe_cache_bias = 0.0f;          // opt-in near-tie cache-conditional routing (0 = OFF / exact ndiff=0)
    int prefill_loan_slots = -1;          // tests: lend exactly this many expert slots to each pipeline prefill (-1 = auto)
    std::string moe_hot_profile;          // optional --moe-hot-profile XEH1 file (warm-start VRAM+RAM + frequency seed)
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
    // Linked hand-off (DeepseekV41Pipeline::forward_ex, stages run one after another, S <= kMaxVerify): use_link lets a
    // stage with a link write the payload straight into the next stage's inbox (peer copy, or one pinned host buffer)
    // instead of the vectors above; it then sets on_device, and dspark_link_mask has bit i set when target i's tap is there.
    bool use_link = false;
    bool on_device = false;
    uint32_t dspark_link_mask = 0;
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
    void dspark_ingest_hidden(int n_acc, int acc_start_pos);
    void dspark_propose(int next_tok, int n_acc, int acc_start_pos, int draft_k,
                        const SamplingParams& sp, Sampler& sampler, bool greedy,
                        std::vector<int>& out_drafts,
                        std::vector<std::vector<int>>& out_q_ids,
                        std::vector<std::vector<float>>& out_q_probs);
    void save_hot_profile();
    // Pipeline link to the stage after this one (DeepseekV41Pipeline): the hand-off of a linked call goes into next's
    // inbox, by peer copy when p2p (both runtimes share one context and this device can reach next's memory), else through
    // next's pinned host inbox.
    void link_next(DeepseekV41Model* next, bool p2p);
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
    // Expert rows the grouped prefill MoE ran per kernel family since construction (Dec, I8, Strip).
    const std::array<uint64_t, 3>& grouped_prefill_rows() const { return gp_rows_; }
    // Runs layer l's attention alone as a prefill of bf16 rows [n, H] (overwrites that layer's caches; call reset()
    // before reusing the model). Taps "dbg.attn.<proj>.{in,out}_last" for wq_a, q_norm, wq_b, wkv, kv_norm, wo_b.
    std::vector<float> debug_attention(int l, const std::vector<uint16_t>& rows);
    // Fetches and decodes table rows of engram layer li (FP8 or LM4) on the GPU; bf16 [n, 256] widened to fp32.
    std::vector<float> debug_engram_rows(int li, const std::vector<int64_t>& rows);
    std::string describe() const;
    std::string tier_stats() const;

    // Prefill scratch on loan from the expert slab (used by DeepseekV41Pipeline::prefill). One prefill call of `rows`
    // rows (chunked: a later chunk, start_pos > 0) ending at context `ctx_end` needs about prefill_scratch_bytes().
    // What the VRAM outside the expert slab cannot hold is lent by the tail slots of one offloading expert pool: their
    // experts are dropped (or demoted to a free host slot) and the cache cannot use the slots until the loan ends.
    uint64_t prefill_scratch_bytes(int rows, bool chunked, int ctx_end) const;
    uint64_t prefill_loan_need_bytes(int rows, bool chunked, int ctx_end) const;   // 0: no loan needed
    uint64_t prefill_loan_cap_bytes() const;                                         // 0: no pool can lend
    void begin_prefill_loan(int rows, bool chunked, int ctx_end);   // drops all scratch, then lends if needed
    void end_prefill_loan();                                         // drops lent scratch and returns the slots
    int lent_slots() const { return loan_.n_slots; }
    // Device bytes this stage allocated after setup, at their peak: scratch outside a loan, plus anything allocated late.
    uint64_t vram_growth_peak_bytes() const { return vram_hwm_ - vram_setup_bytes_; }
    uint64_t scratch_bytes() const { uint64_t n = 0; for (const auto& kv : scratch_) n += kv.second.bytes; return n; }
    // Allocation accounting for tests and reports.
    uint64_t scratch_headroom_bytes() const { return scratch_headroom_bytes_; }
    uint64_t vram_setup_bytes() const { return vram_setup_bytes_; }
    uint64_t expert_slab_bytes() const;
    int total_vram_slots() const;
    uint64_t loan_peak_bytes() const { return tc_.loan_peak_bytes; }
    uint64_t loan_estimate_bytes() const { return tc_.loan_est_bytes; }

private:
    struct Fp8Lin { void* w = nullptr; void* s = nullptr; int N = 0, K = 0; };
    struct Exl3Lin { void* w_pack = nullptr; void* suh = nullptr; void* svh = nullptr; int N = 0, K = 0, bits2 = 0; };
    struct DsLin {
        enum class Kind { None, Fp8, Exl3, Bf16 } kind = Kind::None;
        Fp8Lin fp8;
        Exl3Lin exl3;
        void* bf16 = nullptr;
        int N = 0, K = 0;
        // EXL3 only: suh is byte-equal to the suh of the projection the forward pass runs just before this one on the
        // same input (sw1 -> sw3, c_wkv -> c_wgate, wq_b -> i_wq_b), so that call's rotated input can be reused.
        bool suh_as_pair = false;
    };
    // The last EXL3 input rotation (exl3_input_had128_*) exl3_linear_raw ran: which input, which scratch.
    enum class Exl3Prep { None, F16, I8, StripF16, StripI8 };
    struct Exl3PrepState { Exl3Prep kind = Exl3Prep::None; const void* x = nullptr; int M = 0, K = 0; };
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
        Exl3Lin wo_a_grp;                   // the slices in one slab (slice g at offset g) when they share a bitrate
                                            // with grouped kernels; w_pack == nullptr otherwise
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
        void* d_noise_row = nullptr;               // GPU BF16 [H]: the noise row, uploaded once at load
        uint16_t* h_stage = nullptr;               // USM host [H + markov_rank] BF16: next-token row (no device
                                                   // embedding on this stage) and the Markov embedding row
        std::vector<uint16_t> x_col_h;             // collapsed hidden rows for the confidence head (kept, no realloc)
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
    void* import_mirror(int owner, int kind, int ratio, int width);   // mirror_ entry, allocated on first use
    void alloc_import_mirrors();                // the mirrors this stage will import, before the expert pool is sized
    int lb_ = 0, le_ = 0;
    void export_shared(DsStageState& io, int S);
    void import_shared(const DsStageState& io, int S);
    // Linked hand-off. A stage after the first owns an inbox: one device allocation (peer-written, so uncompressed) with
    // fixed regions for kMaxVerify rows of h, pm, top-k and candidate mask, the DSpark taps, and new compressed-KV / index-
    // key rows; host is a pinned buffer of the same layout. The stage before writes it (push): straight into dev (and the
    // cache rows straight into the mirrors) over P2P, else into host, which the receiver then uploads without a sync.
    struct Inbox {
        uint8_t* dev = nullptr;
        uint8_t* host = nullptr;
        size_t h = 0, pm = 0, topk = 0, keep = 0, taps = 0, cmp = 0, idx = 0, bytes = 0;
        size_t topk_cap = 0, keep_cap = 0, rows_cap = 0;   // top-k / candidate-mask bytes, cache rows per call
    };
    Inbox inbox_;
    bool inbox_via_host_ = false;   // the previous stage fills inbox_.host (no P2P), import_link() uploads it
    void alloc_inbox();
    DeepseekV41Model* next_ = nullptr;
    bool link_p2p_ = false;
    ze_event_pool_handle_t link_pool_ = nullptr;
    ze_event_handle_t link_ev_ = nullptr;      // P2P: signalled after this stage's hand-off copies (owned here)
    ze_event_handle_t link_in_ev_ = nullptr;   // P2P: the previous stage's link_ev_, waited for on this list
    std::vector<const void*> peer_resident_;   // next_'s buffers made resident on this device (P2P)
    void make_peer_resident(const void* p, size_t bytes);
    void push(size_t off, void* dst_dev, const void* src, size_t bytes);
    void export_link(DsStageState& io, int S, const void* h, const void* pm);
    void import_link(const DsStageState& io, int S);
    void push_taps(DsStageState& io, int ti, const void* src, int tail);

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
    ze_module_handle_t mod_128_ = nullptr;           // deepseek_v41_ops_decode128 (128-GRF build)
    ze_kernel_handle_t k_sparse_attn16_ = nullptr;   // its dsv41_sparse_attn: 16 heads per work-group
    ze_module_handle_t mod_exl3_ = nullptr;
    ze_module_handle_t mod_exl3_128_ = nullptr;
    ze_kernel_handle_t k_exl3_in_f16_ = nullptr;
    ze_kernel_handle_t k_exl3_in_i8_ = nullptr;
    ze_kernel_handle_t k_exl3_dense_dec_b3_ = nullptr;
    ze_kernel_handle_t k_exl3_dense_pre_f16_b3_ = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_dec_{};
    Exl3DecSk exl3_sk_;   // Split-K dense decode (src/exl3_dense_dec_sk.hpp; XE_EXL3_NO_SK=1 disables)
    Exl3PrepState exl3_prep_;
    bool exl3_reuse_prep_ = true;   // XE_DSV41_NO_PREP_REUSE=1 rotates every projection's input
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_dense_pre_f16_{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates>  k_exl3_dense_pre_i8_{};
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_lmhead_dec_{};
    // Grouped routed MoE for S <= kGroupedMoeMaxRows (XE_DSV41_GROUPED_MOE=0 keeps the per-expert path).
    static constexpr int kGroupedMoeMaxRows = 16;   // EXL3_DENSE_DEC_BODY covers 1..16 rows per expert
    bool grouped_moe_ = true;
    ze_kernel_handle_t k_exl3_moe_rot_slab_ = nullptr;
    ze_kernel_handle_t k_exl3_moe_dec_slab_b3_ = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumAllBitrates> k_exl3_moe_dec_slab_{};
    // Grouped routed MoE for S > kGroupedMoeMaxRows (src/dsv41_moe_prefill_plan.hpp; XE_DSV41_GROUPED_PREFILL=0 keeps the
    // per-expert path). Each per-expert tile keeps its kernel family: Dec (D1 kernels above), I8, Strip.
    bool grouped_prefill_ = true;
    // ~190 MiB of block scratch at H = 5120, I = 2304 (see moe_exl3_grouped_prefill), independent of S.
    static constexpr Dsv41MoeLimits kGroupedPrefillLimits{4096, 512, 8};
    static constexpr size_t kChunkExperts = 12;
    std::array<uint64_t, 3> gp_rows_{};
    ze_kernel_handle_t k_exl3_moe_actq_slab_ = nullptr;
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> k_exl3_moe_pre_i8_slab_{};
    std::array<ze_kernel_handle_t, kExl3NumI8Bitrates> k_exl3_dp_strip_i8_slab_{};
    ze_kernel_handle_t k_exl3_dp_gemm_i8_grp_ = nullptr;
    Dsv41Exl3GroupKernels k_exl3_grp_;
    void* wo_grp_tab_ = nullptr;   // dsv41_exl3_group_grp_table(o_groups) on the device (grouped wo_a decode)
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
        MoeReadPolicy read_policy;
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
    int32_t* h_moe_grp_ = nullptr;   // grouped MoE: [P pair slots | 3 ints (slot, first pair, pairs) per expert], 4 * cap
    int32_t* h_moe_ptab_ = nullptr;  // grouped prefill MoE: block tables of one residency wave
    size_t h_moe_ptab_cap_ = 0;
    int32_t* h_router_idx_ = nullptr;
    float* h_router_w_ = nullptr;
    size_t h_moe_cap_ = 0;
    void ensure_moe_host_bufs(size_t P_max);
    // Pinned host staging for the small per-call uploads of forward_stage_ex (token ids, identity pre-mix, window
    // indices, DSpark mean pre-mix): queued without a sync. Rewritten only at the top of the next call, after the router
    // sync of the first layer of this one has drained every copy out of it.
    uint8_t* h_call_ = nullptr;
    size_t h_call_cap_ = 0;
    uint8_t* call_stage(size_t bytes);
    // moe(): the router result is waited for on this event, so the shared expert queued after it overlaps the host's
    // wait, routing and expert residency (null: no event pool, plain sync).
    ze_event_pool_handle_t router_pool_ = nullptr;
    ze_event_handle_t router_ev_ = nullptr;
    ze_event_handle_t router_ev_spare_ = nullptr;
    bool router_ev_armed_ = false;   // a signal on router_ev_ is queued and not yet waited for
    // Persistent CPU scratch arrays for zero-alloc MoE grouping (ascending expert order)
    std::vector<int> moe_cnt_, moe_off_, moe_cur_, moe_flat_, moe_ord_pos_;
    bool use_bcs_ = false;
    uint64_t epoch_ = 0;
    struct TierCounters {
        uint64_t vram_hit = 0, host_hit = 0, ckpt_read = 0, ckpt_bytes = 0, waves = 0;
        uint64_t host_demotes = 0, prefill_bypass = 0;
        uint64_t loans = 0, loan_slots_max = 0, loan_peak_bytes = 0, loan_est_bytes = 0;
        double nvme_ms = 0.0, repack_ms = 0.0, h2d_ms = 0.0;
        uint64_t prep_reuse = 0;   // EXL3 input rotations skipped (DsLin::suh_as_pair)
    } tc_;

    // Opt-in diagnostics, read once at construction. XE_DSV41_PROF=1 prints one phase breakdown per stage call
    // (it adds device syncs at phase boundaries, so it removes overlap). XE_DSV41_TRACE=<file> appends one routing
    // record per MoE call (format in tools/dsv41_trace_format.md) for offline cache simulation.
    struct ProfAcc {
        double engram = 0, hc = 0, attn = 0, router = 0, shared = 0, group = 0, resid = 0, comp = 0, xfer = 0, head = 0;
        // attention() split: window KV, compressor + index keys, q projections, indexer q, indexer score,
        // candidate blocks + top-k, sparse attention, output projections (wo_a + wo_b)
        double a_kv = 0, a_cmp = 0, a_qp = 0, a_ixq = 0, a_ixs = 0, a_ixt = 0, a_sa = 0, a_wo = 0;
        // ensure_resident() split (BCS drained after each group): demotes VRAM -> RAM, promotes RAM -> VRAM,
        // cold NVMe -> VRAM path; n_dem / n_prom / n_cold count the copies.
        double r_dem = 0, r_prom = 0, r_cold = 0;
        uint64_t n_dem = 0, n_prom = 0, n_cold = 0;
    };
    bool prof_ = false;
    // XE_DSV41_TS_CALL=1 with XE_SERVE_TS_PROFILE=1: GPU timestamps of every kernel of each call (no added syncs), printed
    // as GPU-active time vs span vs host wall, i.e. how much of a call the device sits idle waiting for the host.
    bool ts_call_ = false;
    ProfAcc prof_acc_;
    // VRAM staging for EXL3 demotes (offloaded pools with a copy engine): a demoted expert is first copied
    // VRAM -> VRAM here, so the promote or cold load into its slot can start at once, and the slower
    // VRAM -> RAM copy is queued behind them on the copy engine.
    static constexpr int kDemoteStageSlots = 8;
    void* d_demote_stage_ = nullptr;
    size_t demote_stage_slot_bytes_ = 0;
    int trace_fd_ = -1;
    void trace_moe(const Layer& y, int layer_id, int S, int k, DsExecPhase phase, const TierCounters& before,
                   const int32_t* pred, int kp);

    // engram
    DsEngramHash ehash_;
    std::unique_ptr<DsEngramStore> estore_;
    // Pinned host staging for the Engram rows of one forward call (per engram layer), filled by the background
    // prefetch started at the top of forward_stage_ex. e_stage_h2d_live_ records that a copy from the staging was
    // queued since the last device sync, so the next prefetch syncs before it may overwrite the buffer.
    std::vector<uint8_t*> e_stage_codes_, e_stage_scales_;
    std::vector<size_t> e_stage_codes_cap_, e_stage_scales_cap_;
    bool e_stage_h2d_live_ = false;

    // per-call state. A lent buffer lives in the slab loan below and is never freed on its own.
    struct ScratchBuf { void* p = nullptr; size_t bytes = 0; bool lent = false; };
    std::unordered_map<std::string, ScratchBuf> scratch_;   // a regrow updates its entry in place: buf_fast_ stays valid
    std::unordered_map<const char*, ScratchBuf*> buf_fast_;
    // Slots [slot0, slot0 + n_slots) of expert pool `pool`, held out of its cache and bump-allocated by buf().
    struct SlabLoan {
        int pool = -1, slot0 = 0, n_slots = 0;
        uint8_t* base = nullptr;
        size_t cap = 0, used = 0;
        std::vector<std::pair<size_t, size_t>> holes;   // freed lent regions (offset, bytes), first-fit reused
    };
    SlabLoan loan_;
    uint64_t loan_est_bytes_ = 0;             // prefill_scratch_bytes() of the current loan
    uint64_t scratch_headroom_bytes_ = 0;     // non-loan scratch reserved on top of the runtime margin
    uint64_t vram_setup_bytes_ = 0, vram_hwm_ = 0;   // device bytes after setup, and their high-water mark since
    struct LoanPool { int pool = -1, max_slots = 0; };
    LoanPool loan_pool() const;               // the pool that lends and the most slots it may lend
    uint64_t vram_free_without_scratch() const;
    void drop_scratch();
    uint64_t runtime_margin_bytes() const;
    DsScratchParams scratch_params(int rows, bool chunked, int ctx_end, bool assume_offload) const;
    std::vector<std::vector<float>> taps_;
    std::unordered_map<std::string, std::vector<float>> dbg_;
    void* engram_rows(int li, const std::vector<int64_t>& rows);
    void engram_dequant_rows(int li, void* dc, void* ds, void* e_in, size_t n_rows);
    void ensure_engram_stage(int S);
    std::unique_ptr<DsEngramPrefetch> start_engram_prefetch(const std::vector<int64_t>& erows, int S);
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
    void warm_start_hot_profile();
    std::unique_ptr<MoeHotProfile> hot_profile_;
    std::string hot_profile_path_;
    uint64_t hot_profile_records_ = 0;
    bool hot_profile_dirty_ = false;
    void build_rope_tables();
    // Kernel and scratch lookups run ~100 times per layer: both key a front cache by the address of the name literal
    // (no std::string built and hashed per call); the by-name maps behind them keep one entry per name.
    ze_kernel_handle_t K(const char* name);
    std::unordered_map<const char*, ze_kernel_handle_t> k_fast_;
    // Per-call scratch by name, grown on demand. lendable == false keeps it out of a slab loan (pointer outlives the call).
    void* buf(const char* name, size_t bytes, bool lendable = true);
    void* upload(const TensorView& tv);
    void* upload_tensor(const std::string& name, const std::string& dtype, std::vector<int64_t> shape);
    void* upload_tensor_bf16_or_f16(const std::string& name, std::vector<int64_t> shape);
    void* upload_tensor_f32_or_f16(const std::string& name, std::vector<int64_t> shape);
    Fp8Lin fp8(const std::string& prefix, int N, int K);
    Exl3Lin load_exl3(const std::string& prefix, int N, int K);
    void load_wo_a_slices(Layer& y, const std::string& p);
    DsLin load_dense_lin(const std::string& prefix, int N, int K, bool allow_bf16_or_f16 = false);
    void load_exl3_kernels();

    // ops
    void act_quant(void* x, void* q, void* s, int M, int K);
    void act_qdq(void* x, int M, int K);
    void fp8_linear(const void* xq, const void* xs, const Fp8Lin& w, void* y, int M, int x_stride, int group_n, int y_stride);
    void fp8_linear_bf16in(const void* x, const Fp8Lin& w, void* y, int M);   // act_quant + fp8_linear
    // reuse_prep: the caller vouches that suh equals the suh of the previous exl3_linear_raw call (DsLin::suh_as_pair);
    // the rotation is skipped when that call rotated the same x with the same M, K and scratch kind.
    void exl3_linear_raw(const void* x, void* w_pack, void* suh, void* svh, void* y, int M, int N, int K, int bits2,
                         bool out_f32 = false, bool reuse_prep = false);
    bool exl3_same_suh(const std::string& a, const std::string& b) const;
    Dsv41Exl3PathCfg exl3_path_cfg() const { return {exl3_dp_enable_ && exl3_dp_.ready(), exl3_prefill_i8_}; }
    // after_pair: this call directly follows the pair partner's call on the same x (see DsLin::suh_as_pair).
    void ds_linear_bf16in(const void* x, const DsLin& w, void* y, int M, bool out_f32 = false, bool after_pair = false);
    void bf16_linear(const void* x, const void* w, void* y, int M, int N, int K, bool out_f32);
    void rmsnorm(const void* x, const void* w, void* y, int rows, int N);
    void rope(void* x, const void* table, int n_rows, int row_stride, int rows_per_tok, int pos0, int pos_step, bool inverse);
    void sparse_attn(const void* q, const void* kv_a, const void* kv_b, const void* sink, const void* idx_w,
                     const void* idx_c, void* o, int rows, int n_a, int nw, int nc);
    void wo_a_proj(const Layer& y, void* o, void* wa, int rows);

    void attention(int l, const void* x, void* out, int S, int start_pos, void* idx_win, int nw, bool for_verify = false);
    void dspark_attention(Layer& y, const void* x, void* out, int B, int pos_next, void* idx_win, int nw);
    void moe(Layer& y, int l_dbg, const void* x, void* out, int S, DsExecPhase phase);
    void moe_exl3_grouped_prefill(Layer& y, const void* x, int S, int k, DsExecPhase phase, const std::vector<int>& experts,
                                  const Dsv41MoePlan& plan, int wave_max, void* d_tok, void* d_pw, void* d_ord, void* moe_acc);
    void engram(int li, void* h, int S, const std::vector<int64_t>& rows, DsEngramPrefetch* pref);
    // new_epoch = false keeps the previous call's pins, so a second wave of the same layer cannot evict the slots an
    // earlier wave's queued kernels still read (lets that wave skip the CCS drain).
    void ensure_resident(Layer& y, const std::vector<int>& experts, std::vector<int>& slots, DsExecPhase phase, bool sync_wave,
                         const std::function<void(size_t)>& ready_prefix = {}, bool new_epoch = true);
};


// ---------------------------------------------------------------------------------------------------------------
// Pipeline parallelism over any number of GPUs (--pp N | auto, --devices). No card count or VRAM size is assumed:
// every device's usable VRAM is read from its runtime (total, or --vram-cap, minus the runtime margin and the
// computed scratch headroom), and the layers are cut into contiguous stages weighted by that capacity. Embed weights
// count against stage 0 and final norm + head against the last stage. Each stage then sizes its own routed-expert
// pool: every expert resident when the stage fits, else a VRAM LRU pool with a pinned host tier (shared out of the
// host budget) and checkpoint reads.

struct DsPipelinePlanInput {
    std::vector<uint64_t> layer_bytes;   // per layer, all weights incl. routed experts, plus its caches
    std::vector<uint64_t> layer_dense;   // per layer, everything except routed experts, plus its caches
    std::vector<uint64_t> device_cap;    // usable VRAM per candidate device, in device order
    uint64_t first_extra = 0;            // embed (stage 0)
    uint64_t last_extra = 0;             // final norm + head (last stage)
    // Extra VRAM a stage needs when it starts at layer b (imported compressed-KV/index-key mirrors); sized L+1 by layer.
    std::vector<uint64_t> boundary_extra;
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

// Largest prefill chunk (rows per forward call). Every kernel and host offset stays below 2^31 elements at this size.
inline constexpr int kDsPrefillMaxChunk = 32768;
// Prefill chunk size. forced > 0 is used as given (capped at n_prompt and kDsPrefillMaxChunk). Otherwise the whole
// prompt up to kDsPrefillMaxChunk, else progressively smaller chunks down to the reserved verify size.
int ds_prefill_chunk(int n_prompt, int forced, const std::function<bool(int rows, bool chunked)>& fits);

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
    ~DeepseekV41Pipeline();
    DeepseekV41Pipeline(const DeepseekV41Pipeline&) = delete;
    DeepseekV41Pipeline& operator=(const DeepseekV41Pipeline&) = delete;
    int forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits, bool all_logits = false);
    int forward_ex(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                   DsExecPhase phase, DsOutputMode out_mode);
    int prefill(const std::vector<int32_t>& prompt, int chunk_size, std::vector<float>* logits,
                bool seed_dspark = false, std::function<bool()> should_abort = nullptr);
    void rollback(int keep_pos);
    bool has_dspark() const { return !stages_.empty() && stages_.back()->has_dspark(); }
    void dspark_seed_prefill(int prompt_len) { stages_.back()->dspark_seed_prefill(prompt_len); }
    void dspark_ingest_hidden(int n_acc, int acc_start_pos) { stages_.back()->dspark_ingest_hidden(n_acc, acc_start_pos); }
    void dspark_propose(int next_tok, int n_acc, int acc_start_pos, int draft_k,
                        const SamplingParams& sp, Sampler& sampler, bool greedy,
                        std::vector<int>& out_drafts,
                        std::vector<std::vector<int>>& out_q_ids,
                        std::vector<std::vector<float>>& out_q_probs) {
        stages_.back()->dspark_propose(next_tok, n_acc, acc_start_pos, draft_k, sp, sampler, greedy,
                                       out_drafts, out_q_ids, out_q_probs);
    }
    void save_hot_profile() { for (auto& s : stages_) s->save_hot_profile(); }
    void reset();
    const DeepseekV41Config& config() const { return stages_.front()->config(); }
    int max_seq_len() const { return stages_.front()->max_seq_len(); }
    int num_stages() const { return (int)stages_.size(); }
    DeepseekV41Model& stage(int i) { return *stages_.at((size_t)i); }
    const DsPipelinePlan& plan() const { return plan_; }
    std::string describe() const;
    std::string tier_stats() const;
    bool peer_p2p() const { return peer_p2p_; }

private:
    // One Level Zero context for every stage (rts_[0] owns it): stage hand-offs copy device to device when the cards can
    // reach each other. release() drops the stages, then the runtimes in reverse so the context goes last.
    void release() noexcept;
    bool peer_p2p_ = false;
    std::vector<std::unique_ptr<L0Runtime>> rts_;
    std::vector<std::unique_ptr<DeepseekV41Model>> stages_;
    std::vector<int> stage_dev_;
    DsPipelinePlan plan_;
    DsStageState io_;
};

uint64_t ds_host_mem_available_bytes();   // /proc/meminfo MemAvailable

} // namespace xe2
