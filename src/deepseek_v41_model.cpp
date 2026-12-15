// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "deepseek_v41_model.hpp"
#include "cpu_cache_info.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <unistd.h>

namespace xe2 {

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------------------------------------
// config
// ------------------------------------------------------------------------------------------------------------
static std::vector<int> int_list(const JsonVal& v) {
    std::vector<int> o;
    for (const auto& e : v.arr) o.push_back((int)e.as_int());
    return o;
}

DeepseekV41Config DeepseekV41Config::from_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open " + path);
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const JsonVal root = JsonParser::parse(txt);
    const std::string mt = root.has("model_type") ? root.at("model_type").as_str() : "";
    if (mt != "deepseek_v41" && mt != "deepseek_v41_text") throw std::runtime_error("Fail-closed: not a deepseek_v41 config (model_type=" + mt + ")");
    const JsonVal& t = root.has("text_config") ? root.at("text_config") : root;
    if (t.has("model_type") && t.at("model_type").as_str() != "deepseek_v41_text" && t.at("model_type").as_str() != "deepseek_v41")
        throw std::runtime_error("Fail-closed: text_config.model_type must be deepseek_v41_text");
    // quantization: native FP8 32x32 ue8m0 (+ FP4 or XeBit3 experts) OR native EXL3 (mul1 codebook only).
    if (!root.has("quantization_config")) throw std::runtime_error("Fail-closed: deepseek_v41 needs quantization_config (EXL3 mul1 or FP8 32x32 ue8m0)");
    const JsonVal& q = root.at("quantization_config");
    const std::string qm = q.has("quant_method") ? q.at("quant_method").as_str() : "";
    DeepseekV41Config c;
    if (qm == "exl3") {
        const std::string cb = q.has("codebook") ? q.at("codebook").as_str() : "";
        if (!cb.empty() && cb != "mul1") {
            throw std::runtime_error("Fail-closed: unsupported deepseek_v41 EXL3 codebook '" + cb + "' (only 'mul1' 0x83DCD12D is supported)");
        }
        c.is_exl3 = true;
        c.expert_dtype = "exl3_mul1";
    } else {
        const auto& wbs = q.at("weight_block_size").arr;
        const std::string edt = q.has("expert_dtype") ? q.at("expert_dtype").as_str() : "";
        if (qm != "fp8" || wbs.size() != 2 || wbs[0].as_int() != 32 || wbs[1].as_int() != 32 ||
            q.at("scale_fmt").as_str() != "ue8m0" || (edt != "fp4" && edt != "xebit3_g16_v1") ||
            (q.has("activation_scheme") && q.at("activation_scheme").as_str() != "dynamic"))
            throw std::runtime_error("Fail-closed: unsupported deepseek_v41 quantization_config (need exl3 mul1 or fp8 [32,32] ue8m0 dynamic + fp4/xebit3_g16_v1)");
        c.expert_dtype = edt;
        if (edt == "xebit3_g16_v1") {
            if (!q.has("had_seed") || !q.has("hadamard_sign_sha256"))
                throw std::runtime_error("Fail-closed: expert_dtype xebit3_g16_v1 needs quantization_config.had_seed and hadamard_sign_sha256");
            c.had_seed = (uint64_t)q.at("had_seed").as_int();
            for (const auto& kv : q.at("hadamard_sign_sha256").obj) c.had_sign_sha.push_back({std::stoi(kv.first), kv.second.as_str()});
        }
    }
    c.vocab = (int)t.at("vocab_size").as_int();
    c.H = (int)t.at("hidden_size").as_int();
    c.inter = (int)t.at("moe_intermediate_size").as_int();
    c.n_layers = (int)t.at("num_hidden_layers").as_int();
    c.n_heads = (int)t.at("num_attention_heads").as_int();
    c.head_dim = (int)t.at("head_dim").as_int();
    c.rope_dim = (int)t.at("qk_rope_head_dim").as_int();
    c.q_lora = (int)t.at("q_lora_rank").as_int();
    c.o_lora = (int)t.at("o_lora_rank").as_int();
    c.o_groups = (int)t.at("o_groups").as_int();
    c.swiglu_limit = (float)t.at("swiglu_limit").as_double();
    c.norm_eps = (float)t.at("rms_norm_eps").as_double();
    c.rope_theta = t.at("rope_theta").as_double();
    c.compress_rope_theta = t.at("compress_rope_theta").as_double();
    const JsonVal& rs = t.at("rope_scaling");
    if (rs.at("rope_type").as_str() != "yarn") throw std::runtime_error("Fail-closed: rope_scaling.rope_type must be yarn");
    c.rope_factor = rs.at("factor").as_double();
    c.orig_seq = (int)rs.at("original_max_position_embeddings").as_int();
    c.beta_fast = (int)rs.at("beta_fast").as_int();
    c.beta_slow = (int)rs.at("beta_slow").as_int();
    c.E = (int)t.at("n_routed_experts").as_int();
    c.top_k = (int)t.at("num_experts_per_tok").as_int();
    c.norm_topk = t.at("norm_topk_prob").as_bool(true);
    c.route_scale = (float)t.at("routed_scaling_factor").as_double();
    c.window = (int)t.at("sliding_window").as_int();
    c.compress_ratios = int_list(t.at("compress_ratios"));
    c.kv_src = int_list(t.at("kv_source_layer_ids"));
    c.idx_src = int_list(t.at("index_source_layer_ids"));
    c.idx_heads = (int)t.at("index_n_heads").as_int();
    c.idx_dim = (int)t.at("index_head_dim").as_int();
    c.idx_topk = (int)t.at("index_topk").as_int();
    c.cand_src = t.has("candidate_source_layer_id") ? (int)t.at("candidate_source_layer_id").as_int() : -1;
    c.cand_blocks = t.has("candidate_topk_blocks") ? (int)t.at("candidate_topk_blocks").as_int() : 0;
    c.cand_bs = t.has("candidate_block_size") ? (int)t.at("candidate_block_size").as_int() : 0;
    c.hc = (int)t.at("hc_mult").as_int();
    c.sinkhorn = (int)t.at("hc_sinkhorn_iters").as_int();
    c.hc_eps = (float)t.at("hc_eps").as_double();
    if (t.has("engram_layer_ids")) {
        c.engram_layers = int_list(t.at("engram_layer_ids"));
        for (const auto& e : t.at("engram_num_embeddings").arr) c.engram_rows.push_back(e.as_int());
        c.engram_max_ngram = (int)t.at("engram_max_ngram_size").as_int();
        c.engram_heads = (int)t.at("engram_n_heads").as_int();
        c.engram_dim = (int)t.at("engram_head_dim").as_int();
    }
    if (t.has("eos_token_id")) c.eos = (int)t.at("eos_token_id").as_int();
    else if (root.has("eos_token_id")) c.eos = (int)root.at("eos_token_id").as_int();
    if (t.has("num_nextn_predict_layers")) c.dspark_n_layers = (int)t.at("num_nextn_predict_layers").as_int();
    if (t.has("dspark_block_size")) c.dspark_block_size = (int)t.at("dspark_block_size").as_int();
    if (t.has("dspark_noise_token_id")) c.dspark_noise_token_id = (int)t.at("dspark_noise_token_id").as_int();
    if (t.has("dspark_markov_rank")) c.dspark_markov_rank = (int)t.at("dspark_markov_rank").as_int();
    if (t.has("dspark_n_routed_experts")) c.dspark_E = (int)t.at("dspark_n_routed_experts").as_int();
    if (t.has("dspark_num_experts_per_tok")) c.dspark_top_k = (int)t.at("dspark_num_experts_per_tok").as_int();
    if (t.has("dspark_target_layer_ids")) c.dspark_target_layers = int_list(t.at("dspark_target_layer_ids"));
    const std::string sf = t.at("scoring_func").as_str();
    const std::string tm = t.has("topk_method") ? t.at("topk_method").as_str() : "noaux_tc";

    // geometry the kernels are written for: fail closed on anything else
    auto need = [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error("Fail-closed: deepseek_v41 " + what); };
    need(sf == "sqrtsoftplus" && tm == "noaux_tc", "router must be sqrtsoftplus / noaux_tc");
    need(t.at("n_shared_experts").as_int() == 1, "needs exactly one shared expert");
    need(c.head_dim == 512 && c.rope_dim == 64, "attention kernels need head_dim 512, qk_rope_head_dim 64");
    need(t.at("num_key_value_heads").as_int() == 1, "attention is MQA (num_key_value_heads 1)");
    need(c.vocab > 0 && c.H > 0 && c.inter > 0 && c.n_layers > 0 && c.n_heads > 0 && c.q_lora > 0 && c.o_lora > 0 && c.o_groups > 0,
         "positive model dimensions required");
    need(c.n_heads % 4 == 0 && (c.n_heads * c.head_dim) % (c.o_groups * 32) == 0, "n_heads / o_groups geometry");
    need(c.idx_heads == 32 && c.idx_dim == 128, "indexer kernels need 32 heads x 128");
    need(c.hc == 4 && c.sinkhorn >= 1, "mHC kernels need hc_mult 4");
    need(c.H % 256 == 0 && c.inter % 32 == 0 && c.q_lora % 32 == 0 && c.o_lora % 32 == 0, "hidden / lora sizes must be multiples of 32 (H of 256)");
    need(c.E >= c.top_k && c.E <= 512 && c.top_k >= 1 && c.top_k <= 16, "router supports E <= 512, top_k <= 16");
    need((int)c.compress_ratios.size() >= c.n_layers, "compress_ratios shorter than num_hidden_layers");
    need(c.window >= 1, "sliding_window");
    for (int l = 0; l < c.n_layers; ++l) need(c.compress_ratios[(size_t)l] >= 0 && c.compress_ratios[(size_t)l] <= 8, "compress ratio out of range");
    for (int s : c.idx_src) need(s >= 0 && s < c.n_layers && c.compress_ratios[(size_t)s] > 0, "index source out of range or without compression");
    for (int s : c.kv_src) need(s >= 0 && s < c.n_layers && c.compress_ratios[(size_t)s] > 0, "kv source out of range or without compression");
    if (c.cand_src >= 0) need(c.cand_src < c.n_layers && c.cand_blocks > 0 && c.cand_bs > 0 && std::count(c.idx_src.begin(), c.idx_src.end(), c.cand_src),
                              "candidate source must be a valid index source");
    // Validate exact active producer-consumer dependency chain across layers (not merely existence of an earlier source)
    {
        int active_kv_r = 0, active_idx_r = 0, active_idx_k_r = 0, active_cand_r = 0;
        for (int l = 0; l < c.n_layers; ++l) {
            const int r = c.compress_ratios[(size_t)l];
            const bool kvs = c.is_kv_src(l);
            const bool idxs = c.is_idx_src(l);
            if (kvs) active_kv_r = r;
            if (idxs && kvs) active_idx_k_r = r;
            if (idxs) {
                need(active_idx_k_r == r, "layer " + std::to_string(l) + " indexer active key-owner ratio mismatch");
                active_idx_r = r;
            }
            if (l == c.cand_src) active_cand_r = r;
            if (idxs && c.cand_src >= 0 && c.cand_src < l) {
                need(active_cand_r == r, "layer " + std::to_string(l) + " candidate mask ratio mismatch with cand_src");
            }
            if (r > 0) {
                need(active_kv_r == r, "layer " + std::to_string(l) + " active kv source ratio mismatch");
                need(active_idx_r == r, "layer " + std::to_string(l) + " active index source ratio mismatch");
            }
        }
    }
    if (c.is_exl3) {
        need(c.H % 128 == 0 && c.inter % 128 == 0 && c.q_lora % 128 == 0 && c.o_lora % 128 == 0 &&
             c.head_dim % 128 == 0 && (c.n_heads * c.head_dim / c.o_groups) % 128 == 0 && c.vocab % 128 == 0,
             "EXL3 mul1 requires 128-aligned projection dimensions");
    }
    if (c.expert_dtype == "xebit3_g16_v1") {
        need(c.H % 128 == 0 && c.inter % 128 == 0, "XeBit3 experts need hidden_size and moe_intermediate_size multiples of 128");
        for (int K : {c.H, c.inter}) {
            bool found = false;
            for (const auto& [k, sha] : c.had_sign_sha) found = found || (k == K && is_valid_sha256_hex(sha));
            need(found, "quantization_config.hadamard_sign_sha256 needs a SHA-256 for K=" + std::to_string(K));
        }
    }
    if (!c.engram_layers.empty()) {
        need(c.engram_layers.size() == c.engram_rows.size(), "engram_num_embeddings size");
        need(c.engram_dim == 256 && c.engram_heads * (c.engram_max_ngram - 1) * c.engram_dim % 32 == 0, "engram head_dim must be 256");
        need((size_t)c.engram_heads * (c.engram_max_ngram - 1) <= 64, "engram columns");
    }
    if (c.has_dspark_config()) {
        need(c.dspark_block_size >= 1 && c.dspark_block_size <= 8, "dspark_block_size must be 1..8");
        need(c.dspark_noise_token_id >= 0 && c.dspark_noise_token_id < c.vocab, "dspark_noise_token_id out of range");
        need(c.dspark_E >= c.dspark_top_k && c.dspark_E <= 512 && c.dspark_top_k >= 1 && c.dspark_top_k <= 16,
             "dspark expert geometry");
        need(c.dspark_markov_rank > 0 && c.dspark_markov_rank % 32 == 0, "dspark_markov_rank must be multiple of 32");
        for (int tl : c.dspark_target_layers) need(tl >= 0 && tl < c.n_layers, "dspark_target_layer_ids out of range");
    }
    return c;
}

bool DeepseekV41Config::is_kv_src(int l) const { return std::count(kv_src.begin(), kv_src.end(), l) > 0; }
bool DeepseekV41Config::is_idx_src(int l) const { return std::count(idx_src.begin(), idx_src.end(), l) > 0; }
int DeepseekV41Config::engram_index(int l) const {
    for (size_t i = 0; i < engram_layers.size(); ++i) if (engram_layers[i] == l) return (int)i;
    return -1;
}

// ------------------------------------------------------------------------------------------------------------
// construction
// ------------------------------------------------------------------------------------------------------------
DeepseekV41Model::DeepseekV41Model(const std::string& model_dir, const DeepseekV41Options& opt)
    : own_rt_(std::make_unique<L0Runtime>(opt.device)), rt_(own_rt_.get()), opt_(opt) { init(model_dir); }

DeepseekV41Model::DeepseekV41Model(L0Runtime& rt, const std::string& model_dir, const DeepseekV41Options& opt)
    : rt_(&rt), opt_(opt) { init(model_dir); }

DeepseekV41Model::DeepseekV41Model(DryRun, const std::string& model_dir, const DeepseekV41Options& opt)
    : dry_(true), opt_(opt) { init(model_dir); }

std::string DeepseekV41Model::validate(const std::string& model_dir, const DeepseekV41Options& opt) {
    DeepseekV41Model m(DryRun{}, model_dir, opt);
    return m.report_;
}

DeepseekV41Model::~DeepseekV41Model() {
    pool_.reset();
    if (rt_) {
        try {
            if (use_bcs_) rt_->sync_bcs();
            rt_->sync();
            for (auto& kv : scratch_) rt_->free_device(kv.second.first, kv.second.second);
            for (auto& d : dev_owned_) rt_->free_device(d.first, d.second);
            for (auto& ep : expert_pools_) {
                for (uint8_t* h : ep.host_chunks) rt_->free_host(h);
            }
            for (int l = 0; l < 2; ++l) {
                if (h_exl3_stage_[l]) {
                    if (h_exl3_stage_imported_[l]) rt_->free_imported_host(h_exl3_stage_[l], h_exl3_stage_cap_[l]);
                    else rt_->free_host(h_exl3_stage_[l]);
                }
            }
            if (h_moe_tok_) rt_->free_host(h_moe_tok_);
            if (h_moe_pid_) rt_->free_host(h_moe_pid_);
            if (h_moe_pw_) rt_->free_host(h_moe_pw_);
            if (h_moe_ord_) rt_->free_host(h_moe_ord_);
            if (h_router_idx_) rt_->free_host(h_router_idx_);
            if (h_router_w_) rt_->free_host(h_router_w_);
        } catch (...) {}
    }
    for (int fd : shard_fd_buf_) ::close(fd);
    for (int fd : shard_fd_dir_) if (fd >= 0) ::close(fd);
}

void DeepseekV41Model::ensure_exl3_host_stage(int lane, size_t bytes) {
    if (bytes <= h_exl3_stage_cap_[lane] && h_exl3_stage_[lane] != nullptr) return;
    if (h_exl3_stage_[lane]) {
        if (use_bcs_) rt_->sync_bcs();
        rt_->sync();
        if (h_exl3_stage_imported_[lane]) rt_->free_imported_host(h_exl3_stage_[lane], h_exl3_stage_cap_[lane]);
        else rt_->free_host(h_exl3_stage_[lane]);
        h_exl3_stage_[lane] = nullptr;
        h_exl3_stage_cap_[lane] = 0;
        h_exl3_stage_imported_[lane] = false;
    }
    const size_t new_cap = moe_align_up(std::max<size_t>(bytes, 16ULL << 20));
    uint8_t* p = static_cast<uint8_t*>(rt_->alloc_imported_host(new_cap));
    if (p != nullptr) {
        h_exl3_stage_[lane] = p;
        h_exl3_stage_cap_[lane] = new_cap;
        h_exl3_stage_imported_[lane] = true;
    } else {
        p = static_cast<uint8_t*>(rt_->alloc_host(new_cap, kMoeIoAlign));
        h_exl3_stage_[lane] = p;
        h_exl3_stage_cap_[lane] = new_cap;
        h_exl3_stage_imported_[lane] = false;
    }
}

void DeepseekV41Model::ensure_moe_host_bufs(size_t P_max) {
    if (P_max <= h_moe_cap_ && h_moe_tok_ != nullptr) return;
    const size_t new_cap = std::max<size_t>(P_max, 256);
    int32_t* n_tok = nullptr;
    int32_t* n_pid = nullptr;
    float*   n_pw  = nullptr;
    int32_t* n_ord = nullptr;
    int32_t* n_ridx = nullptr;
    float*   n_rw   = nullptr;
    try {
        n_tok  = static_cast<int32_t*>(rt_->alloc_host(new_cap * sizeof(int32_t), 64));
        n_pid  = static_cast<int32_t*>(rt_->alloc_host(new_cap * sizeof(int32_t), 64));
        n_pw   = static_cast<float*>(rt_->alloc_host(new_cap * sizeof(float), 64));
        n_ord  = static_cast<int32_t*>(rt_->alloc_host(new_cap * sizeof(int32_t), 64));
        n_ridx = static_cast<int32_t*>(rt_->alloc_host(new_cap * sizeof(int32_t), 64));
        n_rw   = static_cast<float*>(rt_->alloc_host(new_cap * sizeof(float), 64));
    } catch (...) {
        if (n_tok)  rt_->free_host(n_tok);
        if (n_pid)  rt_->free_host(n_pid);
        if (n_pw)   rt_->free_host(n_pw);
        if (n_ord)  rt_->free_host(n_ord);
        if (n_ridx) rt_->free_host(n_ridx);
        if (n_rw)   rt_->free_host(n_rw);
        throw;
    }
    if (h_moe_cap_ > 0) {
        rt_->sync();
        if (h_moe_tok_)    rt_->free_host(h_moe_tok_);
        if (h_moe_pid_)    rt_->free_host(h_moe_pid_);
        if (h_moe_pw_)     rt_->free_host(h_moe_pw_);
        if (h_moe_ord_)    rt_->free_host(h_moe_ord_);
        if (h_router_idx_) rt_->free_host(h_router_idx_);
        if (h_router_w_)   rt_->free_host(h_router_w_);
    }
    h_moe_tok_ = n_tok;
    h_moe_pid_ = n_pid;
    h_moe_pw_ = n_pw;
    h_moe_ord_ = n_ord;
    h_router_idx_ = n_ridx;
    h_router_w_ = n_rw;
    h_moe_cap_ = new_cap;
}

ze_kernel_handle_t DeepseekV41Model::K(const char* name) {
    auto it = k_.find(name);
    if (it != k_.end()) return it->second;
    ze_kernel_handle_t k = rt_->get_kernel(mod_, name);
    k_[name] = k;
    return k;
}

void* DeepseekV41Model::buf(const std::string& name, size_t bytes) {
    bytes = std::max<size_t>(bytes, 64);
    auto it = scratch_.find(name);
    if (it != scratch_.end() && it->second.second >= bytes) return it->second.first;
    if (it != scratch_.end()) {
        if (use_bcs_) rt_->sync_bcs();
        rt_->sync();
        void* old_p = it->second.first;
        const size_t old_sz = it->second.second;
        scratch_.erase(it);
        rt_->free_device(old_p, old_sz);
    }
    void* p = rt_->alloc_device(bytes, 256);   // scratch: freed on regrow and in the destructor
    scratch_[name] = {p, bytes};
    return p;
}

static void h2d_chunked(L0Runtime& rt, void* dst_dev, const void* src_host, size_t nbytes) {
    constexpr size_t kChunk = 16ULL << 20;
    const auto* src = static_cast<const uint8_t*>(src_host);
    auto* dst = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < nbytes) {
        const size_t n = std::min(kChunk, nbytes - off);
        rt.h2d(dst + off, src + off, n);
        off += n;
    }
    rt.sync();
}

void* DeepseekV41Model::upload(const TensorView& tv) {
    if (dry_) return nullptr;
    void* p = dev_alloc(std::max<size_t>(tv.nbytes, 64), 256);
    if (tv.nbytes >= SafetensorsStore::H2DStream::kMinStreamBytes) {
        st_.h2d_from_tensor(*rt_, tv, p);
    } else {
        rt_->h2d(p, tv.data, tv.nbytes);
    }
    return p;
}

void* DeepseekV41Model::upload_tensor(const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.dtype != dtype || tv.shape != shape) {
        std::string s;
        for (auto d : tv.shape) s += std::to_string(d) + ",";
        throw std::runtime_error("Fail-closed: tensor " + name + " is " + tv.dtype + " [" + s + "], expected " + dtype);
    }
    return upload(tv);
}

void* DeepseekV41Model::upload_tensor_bf16_or_f16(const std::string& name, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.shape != shape) {
        throw std::runtime_error("Fail-closed: tensor " + name + " has wrong shape (got dtype " + tv.dtype + ")");
    }
    if (tv.dtype == "BF16") return upload(tv);
    if (tv.dtype != "F16") {
        throw std::runtime_error("Fail-closed: tensor " + name + " must be BF16 or F16 (got " + tv.dtype + ")");
    }
    if (dry_) return nullptr;
    const size_t n = tv.nbytes / 2;
    std::vector<uint16_t> bf16(n);
    const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) bf16[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
    void* p = dev_alloc(std::max<size_t>(n * 2, 64), 256);
    h2d_chunked(*rt_, p, bf16.data(), n * 2);
    return p;
}

void* DeepseekV41Model::upload_tensor_f32_or_f16(const std::string& name, std::vector<int64_t> shape) {
    if (!st_.has(name)) throw std::runtime_error("Fail-closed: missing tensor " + name);
    const auto& tv = st_.get(name);
    if (tv.shape != shape) {
        throw std::runtime_error("Fail-closed: tensor " + name + " has wrong shape (got dtype " + tv.dtype + ")");
    }
    if (tv.dtype == "F32") return upload(tv);
    if (tv.dtype != "F16") {
        throw std::runtime_error("Fail-closed: tensor " + name + " must be F32 or F16 (got " + tv.dtype + ")");
    }
    if (dry_) return nullptr;
    const size_t n = tv.nbytes / 2;
    std::vector<float> f32(n);
    const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
    for (size_t i = 0; i < n; ++i) f32[i] = exl3_f16_to_f32(src[i]);
    void* p = dev_alloc(std::max<size_t>(n * 4, 64), 256);
    rt_->h2d(p, f32.data(), n * 4);
    rt_->sync();
    return p;
}

DeepseekV41Model::Fp8Lin DeepseekV41Model::fp8(const std::string& prefix, int N, int Kd) {
    Fp8Lin l;
    l.N = N;
    l.K = Kd;
    l.w = upload_tensor(prefix + ".weight", "F8_E4M3", {N, Kd});
    l.s = upload_tensor(prefix + ".scale", "F8_E8M0", {(N + 31) / 32, (Kd + 31) / 32});
    return l;
}

static int dsv41_check_exl3_trellis(const SafetensorsStore& st, const std::string& prefix, int N, int Kd,
                                    const TensorView** out_tr = nullptr, const TensorView** out_suh = nullptr,
                                    const TensorView** out_svh = nullptr) {
    if (st.has(prefix + ".mcg") || st.has(prefix + ".3inst")) {
        throw std::runtime_error("Fail-closed: unsupported EXL3 codebook at " + prefix + " (only mul1 0x83DCD12D is supported)");
    }
    if (!st.has(prefix + ".mul1")) {
        throw std::runtime_error("Fail-closed: EXL3 tensor " + prefix + " is missing .mul1 codebook marker");
    }
    if (!st.has(prefix + ".trellis") || !st.has(prefix + ".suh") || !st.has(prefix + ".svh")) {
        throw std::runtime_error("Fail-closed: incomplete EXL3 tensor set at " + prefix);
    }
    const auto& tr = st.get(prefix + ".trellis");
    const auto& suh = st.get(prefix + ".suh");
    const auto& svh = st.get(prefix + ".svh");
    if ((tr.dtype != "I16" && tr.dtype != "U16") || tr.shape.size() != 3 ||
        tr.shape[0] != Kd / 16 || tr.shape[1] != N / 16 || tr.shape[2] <= 0 || (tr.shape[2] % 8) != 0) {
        throw std::runtime_error("Fail-closed: EXL3 trellis " + prefix + ".trellis has invalid dtype/shape");
    }
    const int bits2 = (int)(tr.shape[2] / 8);
    if (!exl3_valid_bits2_with_b3(bits2)) {
        throw std::runtime_error("Fail-closed: unsupported EXL3 bitrate bits2=" + std::to_string(bits2) + " at " + prefix);
    }
    if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{Kd}) {
        throw std::runtime_error("Fail-closed: EXL3 " + prefix + ".suh must be F16 [" + std::to_string(Kd) + "]");
    }
    if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{N}) {
        throw std::runtime_error("Fail-closed: EXL3 " + prefix + ".svh must be F16 [" + std::to_string(N) + "]");
    }
    if (out_tr) *out_tr = &tr;
    if (out_suh) *out_suh = &suh;
    if (out_svh) *out_svh = &svh;
    return bits2;
}

DeepseekV41Model::Exl3Lin DeepseekV41Model::load_exl3(const std::string& prefix, int N, int Kd) {
    const TensorView *tr = nullptr, *suh = nullptr, *svh = nullptr;
    const int bits2 = dsv41_check_exl3_trellis(st_, prefix, N, Kd, &tr, &suh, &svh);
    Exl3Lin l;
    l.N = N;
    l.K = Kd;
    l.bits2 = bits2;
    if (dry_) return l;
    std::vector<uint32_t> w_pack;
    exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr->data), Kd, N, bits2, w_pack);
    l.w_pack = dev_alloc(std::max<size_t>(w_pack.size() * sizeof(uint32_t), 64), 256);
    h2d_chunked(*rt_, l.w_pack, w_pack.data(), w_pack.size() * sizeof(uint32_t));
    l.suh = upload(*suh);
    l.svh = upload(*svh);
    rt_->sync();
    return l;
}

DeepseekV41Model::DsLin DeepseekV41Model::load_dense_lin(const std::string& prefix, int N, int Kd, bool allow_bf16_or_f16) {
    DsLin d;
    d.N = N;
    d.K = Kd;
    if (cfg_.is_exl3) {
        if (st_.has(prefix + ".trellis")) {
            d.kind = DsLin::Kind::Exl3;
            d.exl3 = load_exl3(prefix, N, Kd);
            return d;
        }
        if (allow_bf16_or_f16 && st_.has(prefix + ".weight")) {
            d.kind = DsLin::Kind::Bf16;
            d.bf16 = upload_tensor_bf16_or_f16(prefix + ".weight", {N, Kd});
            return d;
        }
        throw std::runtime_error("Fail-closed: missing EXL3 projection " + prefix);
    }
    if (allow_bf16_or_f16 && st_.has(prefix + ".weight") && !st_.has(prefix + ".scale")) {
        d.kind = DsLin::Kind::Bf16;
        d.bf16 = upload_tensor_bf16_or_f16(prefix + ".weight", {N, Kd});
        return d;
    }
    d.kind = DsLin::Kind::Fp8;
    d.fp8 = fp8(prefix, N, Kd);
    return d;
}

void DeepseekV41Model::load_exl3_kernels() {
    mod_exl3_ = rt_->load_module(opt_.kernel_dir, "qwen4_exl3",
                                 "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_exl3_128_ = rt_->load_module(opt_.kernel_dir, "qwen4_exl3_decode128",
                                     "-cl-std=CL3.0 -cl-mad-enable");
    auto assert_zero_spill = [](ze_kernel_handle_t k, const char* name) -> ze_kernel_handle_t {
        ze_kernel_properties_t kp{};
        kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        if (zeKernelGetProperties(k, &kp) == ZE_RESULT_SUCCESS && kp.spillMemSize > 0) {
            throw std::runtime_error("Fail-closed: EXL3 kernel '" + std::string(name) +
                                     "' spilled " + std::to_string(kp.spillMemSize) + " B");
        }
        return k;
    };
    k_exl3_in_f16_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_input_had128_bf16"), "exl3_input_had128_bf16");
    k_exl3_in_i8_  = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_input_had128_actq_g128"), "exl3_input_had128_actq_g128");
    k_exl3_dense_dec_b3_ = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b3"), "exl3_mul1_dense_dec_b3");
    k_exl3_dense_pre_f16_b3_ = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b3"), "exl3_mul1_dense_pre_f16_b3");
    k_exl3_dense_dec_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b4"),  "exl3_mul1_dense_dec_b4");
    k_exl3_dense_dec_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b5"),  "exl3_mul1_dense_dec_b5");
    k_exl3_dense_dec_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b6"),  "exl3_mul1_dense_dec_b6");
    k_exl3_dense_dec_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b7"),  "exl3_mul1_dense_dec_b7");
    k_exl3_dense_dec_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b8"),  "exl3_mul1_dense_dec_b8");
    k_exl3_dense_dec_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b10"), "exl3_mul1_dense_dec_b10");
    k_exl3_dense_dec_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b12"), "exl3_mul1_dense_dec_b12");
    k_exl3_dense_dec_[7] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b14"), "exl3_mul1_dense_dec_b14");
    k_exl3_dense_dec_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b16"), "exl3_mul1_dense_dec_b16");

    k_exl3_dense_pre_f16_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b4"),  "exl3_mul1_dense_pre_f16_b4");
    k_exl3_dense_pre_f16_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b5"),  "exl3_mul1_dense_pre_f16_b5");
    k_exl3_dense_pre_f16_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b6"),  "exl3_mul1_dense_pre_f16_b6");
    k_exl3_dense_pre_f16_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b7"),  "exl3_mul1_dense_pre_f16_b7");
    k_exl3_dense_pre_f16_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b8"),  "exl3_mul1_dense_pre_f16_b8");
    k_exl3_dense_pre_f16_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b10"), "exl3_mul1_dense_pre_f16_b10");
    k_exl3_dense_pre_f16_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b12"), "exl3_mul1_dense_pre_f16_b12");
    k_exl3_dense_pre_f16_[7] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b14"), "exl3_mul1_dense_pre_f16_b14");
    k_exl3_dense_pre_f16_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b16"), "exl3_mul1_dense_pre_f16_b16");

    k_exl3_dense_pre_i8_[0] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b4"),  "exl3_mul1_dense_pre_i8_b4");
    k_exl3_dense_pre_i8_[1] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b5"),  "exl3_mul1_dense_pre_i8_b5");
    k_exl3_dense_pre_i8_[2] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b6"),  "exl3_mul1_dense_pre_i8_b6");
    k_exl3_dense_pre_i8_[3] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b7"),  "exl3_mul1_dense_pre_i8_b7");
    k_exl3_dense_pre_i8_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b8"),  "exl3_mul1_dense_pre_i8_b8");
    k_exl3_dense_pre_i8_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b10"), "exl3_mul1_dense_pre_i8_b10");

    const char* pd_env = std::getenv("XE_EXL3_PREFILL_DTYPE");
    if (pd_env && pd_env[0] != '\0') {
        const std::string pd(pd_env);
        if (pd == "fp16") exl3_prefill_i8_ = false;
        else if (pd == "int8" || pd == "auto") exl3_prefill_i8_ = true;
        else throw std::runtime_error("Fail-closed: unsupported XE_EXL3_PREFILL_DTYPE='" + pd + "' (expected auto|fp16|int8)");
    } else {
        const char* i8_env = std::getenv("XE_EXL3_DENSE_I8");
        exl3_prefill_i8_ = !(i8_env && std::string(i8_env) == "0");
    }

    k_exl3_lmhead_dec_[4] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b8"),  "exl3_mul1_lmhead_dec_b8");
    k_exl3_lmhead_dec_[5] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b10"), "exl3_mul1_lmhead_dec_b10");
    k_exl3_lmhead_dec_[6] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b12"), "exl3_mul1_lmhead_dec_b12");
    k_exl3_lmhead_dec_[8] = assert_zero_spill(rt_->get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b16"), "exl3_mul1_lmhead_dec_b16");

    exl3_dp_enable_ = exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"));
    if (exl3_dp_enable_) {
        exl3_dp_ = exl3_dp_load_kernels(*rt_, opt_.kernel_dir, exl3_prefill_i8_, k_exl3_in_f16_, k_exl3_in_i8_);
    }
}

void DeepseekV41Model::init(const std::string& model_dir) {
    cfg_ = DeepseekV41Config::from_file(model_dir + "/config.json");
    if (opt_.max_seq_len < 16) throw std::runtime_error("deepseek_v41: max_seq_len too small");
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const int r = cfg_.compress_ratios[(size_t)l];
        if (r > 0 && opt_.max_seq_len % r != 0) throw std::runtime_error("deepseek_v41: max_seq_len must be a multiple of every compress ratio");
    }
    lb_ = opt_.layer_begin;
    le_ = opt_.layer_end < 0 ? cfg_.n_layers : opt_.layer_end;
    if (lb_ < 0 || le_ > cfg_.n_layers || lb_ >= le_) throw std::runtime_error("deepseek_v41: bad stage layer range");
    st_.open_dir(model_dir);
    // every tensor must belong to a known family (formats are checked when each one is loaded)
    static const std::regex known(R"(^(layers\.\d+\..+|embed\.weight|head\.(weight|suh|svh|mul1|trellis)|norm\.weight|engram\..+|mtp\..+|vision\..+|aligner\..+|image_(start|end|newline))$)");
    for (const auto& kv : st_.tensors())
        if (!std::regex_match(kv.first, known)) throw std::runtime_error("Fail-closed: unknown tensor in deepseek_v41 checkpoint: " + kv.first);
    for (const auto& d : opt_.engram_dirs) {
        for (const auto& e : fs::directory_iterator(d)) {
            if (e.path().extension() != ".safetensors") continue;
            auto s = std::make_unique<SafetensorsStore>();
            s->open_file(e.path().string());
            extra_st_.push_back(std::move(s));
        }
    }
    if (fs::exists(model_dir + "/ngram_embedding.safetensors") && !st_.has("layers.1.engram.embed.weight")) {
        auto s = std::make_unique<SafetensorsStore>();
        s->open_file(model_dir + "/ngram_embedding.safetensors");
        extra_st_.insert(extra_st_.begin(), std::move(s));
    }
    if (fs::exists(model_dir + "/engram_meta.safetensors") && !st_.has("engram.token_map")) {
        auto s = std::make_unique<SafetensorsStore>();
        s->open_file(model_dir + "/engram_meta.safetensors");
        extra_st_.insert(extra_st_.begin(), std::move(s));
    }
    model_dir_ = model_dir;
    if (!dry_) {
        mod_ = rt_->load_module(opt_.kernel_dir, "deepseek_v41_ops");
        if (cfg_.is_exl3) load_exl3_kernels();
        use_bcs_ = rt_->init_copy_engine(5);
    }
    load_weights();
    if (dry_) { finish_report(); return; }
    build_rope_tables();
    setup_experts();
    taps_.assign((size_t)cfg_.n_layers, {});
    rt_->sync();
}

// validate(): summary of what was checked, plus a CPU decode of the first and last row of every Engram table
void DeepseekV41Model::finish_report() {
    const auto& c = cfg_;
    char b[512];
    size_t n_tensors = st_.num_tensors();
    for (const auto& e : extra_st_) n_tensors += e->num_tensors();
    std::snprintf(b, sizeof(b), "deepseek_v41 checkpoint OK: %d layers, H=%d, %d experts x %d layers (%s%s), %zu tensors checked\n",
                  c.n_layers, c.H, c.E, c.n_layers,
                  exl3_ ? "exl3_mul1" : (x3_ ? "xebit3_g16_v1" : "MXFP4"),
                  x3_ ? (x3_bc_ ? " + bias_corr" : ", no bias_corr") : "",
                  n_tensors);
    report_ = b;
    for (const auto& n : part_names_) report_ += "  expert part: " + n + "\n";
    if (x3_) for (const auto& [k, sha] : c.had_sign_sha) report_ += "  hadamard signs K=" + std::to_string(k) + " sha256 " + sha + " (verified)\n";
    if (estore_) {
        for (size_t li = 0; li < c.engram_layers.size(); ++li) {
            const auto& t = estore_->table((int)li);
            const int64_t probe[2] = {0, t.rows - 1};
            std::vector<uint8_t> codes(2 * (size_t)t.payload), sc(2 * DsEngramStore::kScaleBytes);
            estore_->fetch((int)li, probe, 2, codes.data(), sc.data());
            double amax = 0;
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 256; ++i) {
                    const uint8_t sb = sc[(size_t)r * 8 + i / 32];
                    const float scale = sb == 0 ? std::ldexp(1.0f, -127) : std::ldexp(1.0f, (int)sb - 127);
                    float v;
                    if (t.fmt == DsEngramFormat::Lm4) {
                        const uint8_t byte = codes[(size_t)r * 128 + i / 2];
                        v = t.centroids[(i & 1) ? byte >> 4 : byte & 15] * scale;
                    } else {
                        const uint8_t q = codes[(size_t)r * 256 + i];
                        const int e = (q >> 3) & 15, m = q & 7;
                        v = (e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7)) * ((q & 0x80) ? -1.0f : 1.0f) * scale;
                        if ((q & 0x7F) == 0x7F) v = NAN;
                    }
                    if (!std::isfinite(v)) throw std::runtime_error("Fail-closed: Engram layer " + std::to_string(t.layer) + " row " + std::to_string(probe[r]) + " decodes to a non-finite value");
                    amax = std::max(amax, (double)std::fabs(v));
                }
            std::snprintf(b, sizeof(b), "  engram layer %d: %s, %lld rows, %s, rows 0 and %lld decode finite (max |v| %.4g)\n", t.layer,
                          t.fmt == DsEngramFormat::Lm4 ? "LM4" : "FP8", (long long)t.rows, t.where.c_str(), (long long)(t.rows - 1), amax);
            report_ += b;
        }
        report_ += "  engram hash metadata: token_map, multipliers, primes, offsets, pad_id (shapes and bucket ranges verified)\n";
    }
}

void* DeepseekV41Model::dalloc(size_t bytes) { return dry_ ? nullptr : dev_alloc(bytes, 64); }

// Every device / host allocation of the model is owned by it and returned in the destructor, so a runtime can host
// several models over its life (pipeline stages, tests).
void* DeepseekV41Model::dev_alloc(size_t bytes, size_t align) {
    void* p = rt_->alloc_device(bytes, align);
    dev_owned_.push_back({p, bytes});
    return p;
}
void DeepseekV41Model::dzero(void* p, size_t bytes) { if (!dry_) rt_->memset_zero(p, bytes); }
void DeepseekV41Model::dh2d(void* d, const void* h, size_t bytes) { if (!dry_) rt_->h2d(d, h, bytes); }
void DeepseekV41Model::dsync() { if (!dry_) rt_->sync(); }

// One routed expert: every part checked against the declared expert_dtype; the other format's names must be absent.
void DeepseekV41Model::load_expert(Layer& y, const std::string& expert_prefix, int e) {
    const auto& c = cfg_;
    const std::string ep = expert_prefix + std::to_string(e) + ".";
    const char* proj[3] = {"w1", "w3", "w2"};
    auto need_absent = [&](const std::string& n) {
        if (st_.has(n)) throw std::runtime_error("Fail-closed: " + n + " present but expert_dtype is " + c.expert_dtype);
    };
    auto check = [&](const std::string& n, const char* dtype, std::vector<int64_t> shape, const char* alt = nullptr) -> const TensorView* {
        if (!st_.has(n)) throw std::runtime_error("Fail-closed: missing expert tensor " + n);
        const auto& tv = st_.get(n);
        if ((tv.dtype != dtype && !(alt && tv.dtype == alt)) || tv.shape != shape) {
            std::string sh;
            for (auto d : shape) sh += std::to_string(d) + ",";
            throw std::runtime_error("Fail-closed: expert tensor " + n + " must be " + dtype + " [" + sh + "] (got " + tv.dtype + ")");
        }
        return &tv;
    };
    const bool is_layer_exl3 = (y.expert_fmt == Layer::ExpertFmt::Exl3);
    const bool is_layer_x3 = (y.expert_fmt == Layer::ExpertFmt::XeBit3);
    std::vector<const TensorView*> parts;
    Exl3ExpertMeta em{};
    size_t em_off = 0;
    for (int pj = 0; pj < 3; ++pj) {
        const int64_t N = pj == 2 ? c.H : c.inter, Kd = pj == 2 ? c.inter : c.H;
        const std::string pp = ep + proj[pj];
        if (is_layer_exl3) {
            const TensorView *tr = nullptr, *suh = nullptr, *svh = nullptr;
            const int bits2 = dsv41_check_exl3_trellis(st_, pp, (int)N, (int)Kd, &tr, &suh, &svh);
            em.bits2[(size_t)pj] = bits2;
            const TensorView* tvs[3] = {tr, suh, svh};
            for (int q = 0; q < 3; ++q) {
                em.off[(size_t)(pj * 3 + q)] = em_off;
                em_off = (em_off + tvs[q]->nbytes + 255) / 256 * 256;
                parts.push_back(tvs[q]);
            }
        } else if (!is_layer_x3) {
            for (const char* sfx : {".q_pack", ".u_pack", ".d_row", ".bias_corr"}) need_absent(pp + sfx);
            parts.push_back(check(pp + ".weight", "I8", {N, Kd / 2}));
            parts.push_back(check(pp + ".scale", "F8_E8M0", {N, Kd / 32}));
        } else {
            for (const char* sfx : {".weight", ".scale"}) need_absent(pp + sfx);
            parts.push_back(check(pp + ".q_pack", "I32", {3 * Kd / 32, N}));
            parts.push_back(check(pp + ".u_pack", "I16", {Kd / 64, N}, "U16"));
            parts.push_back(check(pp + ".d_row", "F32", {N}));
            const bool bc = st_.has(pp + ".bias_corr");
            if (bc != x3_bc_) throw std::runtime_error("Fail-closed: bias_corr must be present for every XeBit3 expert projection or for none (" + pp + ")");
            parts.push_back(bc ? check(pp + ".bias_corr", "F32", {N}) : nullptr);
        }
    }
    em.total_bytes = em_off;
    if (is_layer_exl3 && parts.size() == 9) {
        const uint32_t f0 = parts[0]->file_idx;
        bool same_file = true;
        uint64_t lo = parts[0]->file_off, hi = parts[0]->file_off + parts[0]->nbytes;
        for (size_t q = 1; q < 9; ++q) {
            if (parts[q]->file_idx != f0) { same_file = false; break; }
            lo = std::min(lo, parts[q]->file_off);
            hi = std::max(hi, parts[q]->file_off + parts[q]->nbytes);
        }
        bool aligned_u16 = true;
        for (size_t q = 0; q < 9; ++q) {
            if (((parts[q]->file_off - lo) & 1ULL) != 0) aligned_u16 = false;
        }
        if (same_file && aligned_u16 && hi > lo && (hi - lo) <= em.total_bytes + 65536u) {
            em.contiguous = true;
            em.ext_file_idx = f0;
            em.ext_file_off = lo;
            em.ext_bytes = (size_t)(hi - lo);
            for (size_t q = 0; q < 9; ++q) em.raw_off[q] = (size_t)(parts[q]->file_off - lo);
        }
    }
    y.experts[(size_t)e] = std::move(parts);
    if (is_layer_exl3) y.exl3_meta[(size_t)e] = em;
}

void DeepseekV41Model::load_weights() {
    const auto& c = cfg_;
    const int H = c.H;
    exl3_ = c.is_exl3;
    x3_ = !exl3_ && c.expert_dtype == "xebit3_g16_v1";
    x3_bc_ = x3_ && st_.has("layers.0.ffn.experts.0.w1.bias_corr");
    part_names_.clear();
    for (const char* pj : {"w1", "w3", "w2"}) {
        if (exl3_) {
            for (const char* sfx : {".trellis", ".suh", ".svh"}) part_names_.push_back(std::string(pj) + sfx);
        } else if (!x3_) {
            part_names_.push_back(std::string(pj) + ".weight");
            part_names_.push_back(std::string(pj) + ".scale");
        } else {
            for (const char* sfx : {".q_pack", ".u_pack", ".d_row", ".bias_corr"}) part_names_.push_back(std::string(pj) + sfx);
        }
    }
    if (x3_) {
        for (int K : {c.H, c.inter}) {
            std::string sha;
            for (const auto& [k, h] : c.had_sign_sha) if (k == K) sha = h;
            const auto sg = make_hadamard_signs(K, c.had_seed, sha, true);   // throws on a hash mismatch
            void* d = dalloc(sg.size());
            dh2d(d, sg.data(), sg.size());
            dsync();
            (K == c.H ? signs_H_ : signs_I_) = d;
        }
    }
    // a pipeline stage loads only its own layers; embed on the first stage, final norm + head on the last
    const bool first = lb_ == 0, last_stage = le_ == c.n_layers;
    if (first || dry_) embed_ = upload_tensor_bf16_or_f16("embed.weight", {c.vocab, H});
    if (last_stage || dry_) {
        if (exl3_ && st_.has("head.trellis")) head_exl3_ = load_exl3("head", c.vocab, H);
        else head_ = upload_tensor_bf16_or_f16("head.weight", {c.vocab, H});
        final_norm_ = upload_tensor_bf16_or_f16("norm.weight", {H});
    }
    L_.resize((size_t)c.n_layers);
    const int mix = (2 + c.hc) * c.hc;
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        const std::string p = "layers." + std::to_string(l) + ".";
        y.ratio = c.compress_ratios[(size_t)l];
        y.kv_src = c.is_kv_src(l);
        y.idx_src = c.is_idx_src(l);
        y.owns_k = y.idx_src && y.kv_src;
        y.cand_src = l == c.cand_src;
        y.uses_cand = y.idx_src && c.cand_src >= 0 && c.cand_src < l;
        y.engram = c.engram_index(l);
        y.attn_norm = upload_tensor_bf16_or_f16(p + "attn_norm.weight", {H});
        y.ffn_norm = upload_tensor_bf16_or_f16(p + "ffn_norm.weight", {H});
        y.hc_attn_fn = upload_tensor_f32_or_f16(p + "hc_attn_fn", {mix, c.hc * H});
        y.hc_attn_scale = upload_tensor_f32_or_f16(p + "hc_attn_scale", {3});
        y.hc_attn_base = upload_tensor_f32_or_f16(p + "hc_attn_base", {mix});
        y.hc_ffn_fn = upload_tensor_f32_or_f16(p + "hc_ffn_fn", {mix, c.hc * H});
        y.hc_ffn_scale = upload_tensor_f32_or_f16(p + "hc_ffn_scale", {3});
        y.hc_ffn_base = upload_tensor_f32_or_f16(p + "hc_ffn_base", {mix});
        y.wq_a = load_dense_lin(p + "attn.wq_a", c.q_lora, H);
        y.q_norm = upload_tensor_bf16_or_f16(p + "attn.q_norm.weight", {c.q_lora});
        y.wq_b = load_dense_lin(p + "attn.wq_b", c.n_heads * c.head_dim, c.q_lora);
        y.wkv = load_dense_lin(p + "attn.wkv", c.head_dim, H);
        y.kv_norm = upload_tensor_bf16_or_f16(p + "attn.kv_norm.weight", {c.head_dim});
        if (exl3_ && st_.has(p + "attn.wo_a.slice.0.trellis")) {
            const int g_in = c.n_heads * c.head_dim / c.o_groups;
            y.wo_a_slices.resize((size_t)c.o_groups);
            for (int g = 0; g < c.o_groups; ++g) {
                y.wo_a_slices[(size_t)g] = load_exl3(p + "attn.wo_a.slice." + std::to_string(g), c.o_lora, g_in);
            }
        } else {
            y.wo_a = load_dense_lin(p + "attn.wo_a", c.o_groups * c.o_lora, c.n_heads * c.head_dim / c.o_groups);
            if (y.wo_a.kind != DsLin::Kind::Fp8) {
                throw std::runtime_error("Fail-closed: unsliced non-FP8 attn.wo_a is unsupported (" + p + "attn.wo_a)");
            }
        }
        y.wo_b = load_dense_lin(p + "attn.wo_b", H, c.o_groups * c.o_lora);
        y.sink = upload_tensor_f32_or_f16(p + "attn.attn_sink", {c.n_heads});
        if (y.kv_src) {
            y.c_wkv = load_dense_lin(p + "attn.compressor.wkv", c.head_dim, H, /*allow_bf16_or_f16=*/true);
            if (y.ratio > 1) y.c_wgate = load_dense_lin(p + "attn.compressor.wgate", c.head_dim, H, /*allow_bf16_or_f16=*/true);
            y.c_norm = upload_tensor_bf16_or_f16(p + "attn.compressor.norm.weight", {c.head_dim});
            const size_t rows = (size_t)opt_.max_seq_len / (size_t)y.ratio;
            y.cmp_kv = dalloc(rows * c.head_dim * 2);
            dzero(y.cmp_kv, rows * c.head_dim * 2);
            if (y.ratio > 1) {
                y.c_state_kv = dalloc((size_t)y.ratio * c.head_dim * 4);
                y.c_state_sc = dalloc((size_t)y.ratio * c.head_dim * 4);
                y.c_state_kv_bak = dalloc((size_t)y.ratio * c.head_dim * 4);
                y.c_state_sc_bak = dalloc((size_t)y.ratio * c.head_dim * 4);
                y.c_verify_kv = dalloc((size_t)kMaxVerify * c.head_dim * 4);
                y.c_verify_sc = dalloc((size_t)kMaxVerify * c.head_dim * 4);
            }
        }
        if (y.idx_src) {
            y.i_wq_b = load_dense_lin(p + "attn.indexer.wq_b", c.idx_heads * c.idx_dim, c.q_lora);
            y.i_wproj = upload_tensor_bf16_or_f16(p + "attn.indexer.weights_proj.weight", {c.idx_heads, H});
            if (y.owns_k) {
                y.i_wk = upload_tensor_bf16_or_f16(p + "attn.indexer.wk.weight", {c.idx_dim, c.head_dim});
                y.i_knorm = upload_tensor_bf16_or_f16(p + "attn.indexer.k_norm.weight", {c.idx_dim});
                const size_t rows = (size_t)opt_.max_seq_len / (size_t)y.ratio;
                y.idx_k = dalloc(rows * c.idx_dim * 2);
                dzero(y.idx_k, rows * c.idx_dim * 2);
            }
        } else if (st_.has(p + "attn.indexer.wq_b.weight") || st_.has(p + "attn.indexer.wq_b.trellis")) {
            throw std::runtime_error("Fail-closed: layer " + std::to_string(l) + " has indexer weights but is not an index source");
        }
        y.win_kv = dalloc((size_t)c.window * c.head_dim * 2);
        dzero(y.win_kv, (size_t)c.window * c.head_dim * 2);
        y.win_kv_bak = dalloc((size_t)kMaxVerify * c.head_dim * 2);
        y.gate_w = upload_tensor_bf16_or_f16(p + "ffn.gate.weight", {c.E, H});
        y.gate_b = upload_tensor_f32_or_f16(p + "ffn.gate.bias", {c.E});
        y.sw1 = load_dense_lin(p + "ffn.shared_experts.w1", c.inter, H);
        y.sw2 = load_dense_lin(p + "ffn.shared_experts.w2", H, c.inter);
        y.sw3 = load_dense_lin(p + "ffn.shared_experts.w3", c.inter, H);
        y.expert_fmt = exl3_ ? Layer::ExpertFmt::Exl3 : (x3_ ? Layer::ExpertFmt::XeBit3 : Layer::ExpertFmt::Fp4);
        y.n_experts = c.E;
        y.top_k = c.top_k;
        y.experts.resize((size_t)c.E);
        if (y.expert_fmt == Layer::ExpertFmt::Exl3) y.exl3_meta.resize((size_t)c.E);
        const std::string ex_pref = p + "ffn.experts.";
        for (int e = 0; e < c.E; ++e) load_expert(y, ex_pref, e);
        if (y.engram >= 0) {
            const int ncol = c.engram_heads * (c.engram_max_ngram - 1);
            y.e_wkv = load_dense_lin(p + "engram.wkv", H * (c.hc + 1), ncol * c.engram_dim, /*allow_bf16_or_f16=*/true);
            // w = q_weight.float() * k_weight.float() (exact: a bf16 x bf16 product fits fp32)
            const auto& qw = st_.get(p + "engram.q_weight");
            const auto& kw = st_.get(p + "engram.k_weight");
            if (qw.dtype != "BF16" || kw.dtype != "BF16" || qw.shape != std::vector<int64_t>{c.hc, H} || kw.shape != qw.shape)
                throw std::runtime_error("Fail-closed: engram q_weight / k_weight must be BF16 [hc, H]");
            std::vector<float> wqk((size_t)c.hc * H);
            for (size_t i = 0; i < wqk.size(); ++i) {
                uint16_t a, b;
                std::memcpy(&a, qw.data + 2 * i, 2);
                std::memcpy(&b, kw.data + 2 * i, 2);
                const uint32_t ua = (uint32_t)a << 16, ub = (uint32_t)b << 16;
                float fa, fb;
                std::memcpy(&fa, &ua, 4);
                std::memcpy(&fb, &ub, 4);
                wqk[i] = fa * fb;
            }
            y.e_wqk = dalloc(wqk.size() * 4);
            dh2d(y.e_wqk, wqk.data(), wqk.size() * 4);
            dsync();
        }
    }
    bool own_engram = dry_;
    for (int L : c.engram_layers) own_engram |= L >= lb_ && L < le_;
    if (!c.engram_layers.empty() && own_engram) {
        std::vector<const SafetensorsStore*> stores{&st_};
        for (auto& s : extra_st_) stores.push_back(s.get());
        auto find = [&](const std::string& n) -> const TensorView& {
            for (const auto* s : stores) if (s->has(n)) return s->get(n);
            throw std::runtime_error("Fail-closed: Engram hash metadata " + n + " missing (generate it with tools/dsv41_engram_meta.py)");
        };
        const int nL = (int)c.engram_layers.size(), ng = c.engram_max_ngram, nh = c.engram_heads;
        auto take = [&](const std::string& n, const std::string& dt, const std::vector<int64_t>& shp, auto& out) {
            const auto& tv = find(n);
            if (tv.dtype != dt || tv.shape != shp) throw std::runtime_error("Fail-closed: " + n + " has the wrong dtype or shape");
            out.resize(tv.nbytes / sizeof(out[0]));
            std::memcpy(out.data(), tv.data, tv.nbytes);
        };
        ehash_.n_layers = nL;
        ehash_.max_ngram = ng;
        ehash_.n_heads = nh;
        take("engram.token_map", "I32", {c.vocab}, ehash_.token_map);
        take("engram.hash_multipliers", "I64", {nL, ng}, ehash_.multipliers);
        take("engram.hash_primes", "I64", {nL, ng - 1, nh}, ehash_.primes);
        take("engram.hash_offsets", "I64", {nL, (ng - 1) * nh}, ehash_.offsets);
        std::vector<int32_t> pad;
        take("engram.pad_id", "I32", {1}, pad);
        ehash_.pad_id = pad[0];
        for (int32_t v : ehash_.token_map)
            if (v < 0) throw std::runtime_error("Fail-closed: engram.token_map has a negative compressed id");
        if (ehash_.pad_id < 0) throw std::runtime_error("Fail-closed: engram.pad_id is negative");
        // every bucket range must fit the table (offsets + prime <= rows)
        for (int li = 0; li < nL; ++li)
            for (int col = 0; col < (ng - 1) * nh; ++col) {
                const int64_t off = ehash_.offsets[(size_t)li * (ng - 1) * nh + col], pr = ehash_.primes[(size_t)li * (ng - 1) * nh + col];
                if (pr <= 0 || off < 0) throw std::runtime_error("Fail-closed: Engram hash primes must be positive and offsets non-negative");
                const int64_t end = off + pr;
                if (end > c.engram_rows[(size_t)li]) throw std::runtime_error("Fail-closed: Engram hash range exceeds engram_num_embeddings");
            }
        std::vector<std::string> dirs{model_dir_};
        for (const auto& d : opt_.engram_dirs) dirs.push_back(d);
        estore_ = std::make_unique<DsEngramStore>(stores, dirs, c.engram_layers, c.engram_rows, opt_.engram_format,
                                                  opt_.engram_cache_rows, opt_.io_threads);
        e_cent_.assign(c.engram_layers.size(), nullptr);
        for (size_t li = 0; li < c.engram_layers.size(); ++li) {
            const auto& t = estore_->table((int)li);
            if (t.fmt != DsEngramFormat::Lm4) continue;
            e_cent_[li] = dalloc(16 * sizeof(float));
            dh2d(e_cent_[li], t.centroids, 16 * sizeof(float));
            dsync();
        }
    }
    if (last_stage && opt_.load_dspark && c.has_dspark_config() && st_.has("mtp.0.attn_norm.weight")) {
        load_dspark_weights();
    }
    dsync();
}

void DeepseekV41Model::load_dspark_weights() {
    const auto& c = cfg_;
    const int H = c.H;
    const int mix = (2 + c.hc) * c.hc;
    dspark_.layers.resize((size_t)c.dspark_n_layers);
    dspark_.main_proj = load_dense_lin("mtp.0.main_proj", H, H * (int)c.dspark_target_layers.size(), /*allow_bf16_or_f16=*/true);
    dspark_.main_norm = upload_tensor_bf16_or_f16("mtp.0.main_norm.weight", {H});
    for (int m = 0; m < c.dspark_n_layers; ++m) {
        Layer& y = dspark_.layers[(size_t)m];
        const std::string p = "mtp." + std::to_string(m) + ".";
        y.ratio = 0;
        y.attn_norm = upload_tensor_bf16_or_f16(p + "attn_norm.weight", {H});
        y.ffn_norm = upload_tensor_bf16_or_f16(p + "ffn_norm.weight", {H});
        y.hc_attn_fn = upload_tensor_f32_or_f16(p + "hc_attn_fn", {mix, c.hc * H});
        y.hc_attn_scale = upload_tensor_f32_or_f16(p + "hc_attn_scale", {3});
        y.hc_attn_base = upload_tensor_f32_or_f16(p + "hc_attn_base", {mix});
        y.hc_ffn_fn = upload_tensor_f32_or_f16(p + "hc_ffn_fn", {mix, c.hc * H});
        y.hc_ffn_scale = upload_tensor_f32_or_f16(p + "hc_ffn_scale", {3});
        y.hc_ffn_base = upload_tensor_f32_or_f16(p + "hc_ffn_base", {mix});
        y.wq_a = load_dense_lin(p + "attn.wq_a", c.q_lora, H);
        y.q_norm = upload_tensor_bf16_or_f16(p + "attn.q_norm.weight", {c.q_lora});
        y.wq_b = load_dense_lin(p + "attn.wq_b", c.n_heads * c.head_dim, c.q_lora);
        y.wkv = load_dense_lin(p + "attn.wkv", c.head_dim, H);
        y.kv_norm = upload_tensor_bf16_or_f16(p + "attn.kv_norm.weight", {c.head_dim});
        if (exl3_ && st_.has(p + "attn.wo_a.slice.0.trellis")) {
            const int g_in = c.n_heads * c.head_dim / c.o_groups;
            y.wo_a_slices.resize((size_t)c.o_groups);
            for (int g = 0; g < c.o_groups; ++g) {
                y.wo_a_slices[(size_t)g] = load_exl3(p + "attn.wo_a.slice." + std::to_string(g), c.o_lora, g_in);
            }
        } else {
            y.wo_a = load_dense_lin(p + "attn.wo_a", c.o_groups * c.o_lora, c.n_heads * c.head_dim / c.o_groups);
            if (y.wo_a.kind != DsLin::Kind::Fp8) {
                throw std::runtime_error("Fail-closed: unsliced non-FP8 attn.wo_a is unsupported (" + p + "attn.wo_a)");
            }
        }
        y.wo_b = load_dense_lin(p + "attn.wo_b", H, c.o_groups * c.o_lora);
        y.sink = upload_tensor_f32_or_f16(p + "attn.attn_sink", {c.n_heads});
        y.win_kv = dalloc((size_t)c.window * c.head_dim * 2);
        dzero(y.win_kv, (size_t)c.window * c.head_dim * 2);
        y.gate_w = upload_tensor_bf16_or_f16(p + "ffn.gate.weight", {c.dspark_E, H});
        y.gate_b = upload_tensor_f32_or_f16(p + "ffn.gate.bias", {c.dspark_E});
        y.sw1 = load_dense_lin(p + "ffn.shared_experts.w1", c.inter, H);
        y.sw2 = load_dense_lin(p + "ffn.shared_experts.w2", H, c.inter);
        y.sw3 = load_dense_lin(p + "ffn.shared_experts.w3", c.inter, H);
        const std::string ex_pref = p + "ffn.experts.";
        if (exl3_ && st_.has(ex_pref + "0.w1.trellis")) {
            y.expert_fmt = Layer::ExpertFmt::Exl3;
        } else if (x3_ && st_.has(ex_pref + "0.w1.q_pack")) {
            y.expert_fmt = Layer::ExpertFmt::XeBit3;
        } else {
            y.expert_fmt = Layer::ExpertFmt::Fp4;
        }
        y.n_experts = c.dspark_E;
        y.top_k = c.dspark_top_k;
        y.experts.resize((size_t)c.dspark_E);
        if (y.expert_fmt == Layer::ExpertFmt::Exl3) y.exl3_meta.resize((size_t)c.dspark_E);
        for (int e = 0; e < c.dspark_E; ++e) load_expert(y, ex_pref, e);
    }
    const std::string plast = "mtp." + std::to_string(c.dspark_n_layers - 1) + ".";
    dspark_.out_norm = upload_tensor_bf16_or_f16(plast + "norm.weight", {H});
    // Markov head: support both EXL3 (markov_w1/markov_w2) and official (embed/head) naming
    const std::string w1_name = st_.has(plast + "markov_head.markov_w1.weight")
        ? (plast + "markov_head.markov_w1.weight") : (plast + "markov_head.embed.weight");
    const std::string w2_name = st_.has(plast + "markov_head.markov_w2.weight")
        ? (plast + "markov_head.markov_w2.weight") : (plast + "markov_head.head.weight");
    if (!st_.has(w1_name)) throw std::runtime_error("Fail-closed: missing DSpark markov_w1 tensor " + w1_name);
    const auto& tv_w1 = st_.get(w1_name);
    if ((tv_w1.dtype != "BF16" && tv_w1.dtype != "F16") ||
        tv_w1.shape != std::vector<int64_t>{c.vocab, c.dspark_markov_rank}) {
        throw std::runtime_error("Fail-closed: DSpark markov_w1 must be BF16/F16 [vocab, markov_rank]");
    }
    dspark_.markov_w1_tv = &tv_w1;
    dspark_.markov_w2 = upload_tensor_bf16_or_f16(w2_name, {c.vocab, c.dspark_markov_rank});
    // Confidence head: keep tiny [H + markov_rank] weights on host in FP32
    const std::string conf_name = plast + "confidence_head.proj.weight";
    if (st_.has(conf_name)) {
        const auto& tv_cf = st_.get(conf_name);
        if (tv_cf.shape != std::vector<int64_t>{1, H + c.dspark_markov_rank}) {
            throw std::runtime_error("Fail-closed: DSpark confidence_head.proj.weight bad shape");
        }
        dspark_.conf_w.resize((size_t)(H + c.dspark_markov_rank));
        if (tv_cf.dtype == "F32") {
            std::memcpy(dspark_.conf_w.data(), tv_cf.data, dspark_.conf_w.size() * sizeof(float));
        } else if (tv_cf.dtype == "F16") {
            const auto* src = reinterpret_cast<const uint16_t*>(tv_cf.data);
            for (size_t i = 0; i < dspark_.conf_w.size(); ++i) dspark_.conf_w[i] = exl3_f16_to_f32(src[i]);
        } else if (tv_cf.dtype == "BF16") {
            const auto* src = reinterpret_cast<const uint16_t*>(tv_cf.data);
            for (size_t i = 0; i < dspark_.conf_w.size(); ++i) {
                uint32_t u = (uint32_t)src[i] << 16;
                std::memcpy(&dspark_.conf_w[i], &u, 4);
            }
        } else {
            throw std::runtime_error("Fail-closed: DSpark confidence_head unsupported dtype " + tv_cf.dtype);
        }
    }
    if (!st_.has("embed.weight")) throw std::runtime_error("Fail-closed: missing embed.weight for DSpark");
    const auto& tv_emb = st_.get("embed.weight");
    if ((tv_emb.dtype != "BF16" && tv_emb.dtype != "F16") || tv_emb.shape != std::vector<int64_t>{c.vocab, H}) {
        throw std::runtime_error("Fail-closed: embed.weight bad dtype/shape for DSpark");
    }
    dspark_.embed_tv = &tv_emb;
    // Cache invariant noise_token_id BF16 row once so dspark_propose never re-reads/converts it
    dspark_.noise_row_bf16.resize((size_t)H);
    {
        const uint8_t* src = tv_emb.data + (size_t)c.dspark_noise_token_id * (size_t)H * 2;
        if (tv_emb.dtype == "BF16") {
            std::memcpy(dspark_.noise_row_bf16.data(), src, (size_t)H * 2);
        } else {
            const auto* f16 = reinterpret_cast<const uint16_t*>(src);
            for (int i = 0; i < H; ++i) dspark_.noise_row_bf16[(size_t)i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(f16[i]));
        }
    }
    dspark_.loaded = true;
}

// Rotary tables, replicating precompute_freqs_cis in fp32 (powf, fp32 angle, cosf / sinf).
void DeepseekV41Model::build_rope_tables() {
    const int rd = cfg_.rope_dim, half = rd / 2, S = opt_.max_seq_len;
    auto build = [&](double base, int orig) {
        std::vector<float> freqs((size_t)half);
        for (int i = 0; i < half; ++i) freqs[(size_t)i] = 1.0f / std::pow((float)base, (float)(2 * i) / (float)rd);
        if (orig > 0) {
            auto corrected = [&](double rot) { return rd * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base)); };
            const int low = std::max((int)std::floor(corrected(cfg_.beta_fast)), 0);
            const int high = std::min((int)std::ceil(corrected(cfg_.beta_slow)), rd - 1);
            const float denom = (float)std::max((double)(high - low), 1e-3);
            for (int i = 0; i < half; ++i) {
                float ramp = ((float)i - (float)low) / denom;
                ramp = std::min(1.0f, std::max(0.0f, ramp));
                const float smooth = 1.0f - ramp;
                const float f = freqs[(size_t)i];
                freqs[(size_t)i] = f / (float)cfg_.rope_factor * (1.0f - smooth) + f * smooth;
            }
        }
        std::vector<float> t((size_t)S * half * 2);
        for (int p = 0; p < S; ++p)
            for (int i = 0; i < half; ++i) {
                const float a = (float)p * freqs[(size_t)i];
                // float cosf / sinf, as torch.polar computes them on the CPU (bit-identical to the reference
                // tables on glibc; a correctly rounded double cos differs in ~0.4% of entries by 1 ulp)
                t[((size_t)p * half + i) * 2] = std::cos(a);
                t[((size_t)p * half + i) * 2 + 1] = std::sin(a);
            }
        void* d = dev_alloc(t.size() * 4, 256);
        rt_->h2d(d, t.data(), t.size() * 4);
        rt_->sync();
        return d;
    };
    rope_main_ = build(cfg_.rope_theta, 0);
    rope_cmp_ = build(cfg_.compress_rope_theta, cfg_.orig_seq);
}

// ------------------------------------------------------------------------------------------------------------
// experts: slab layout, residency and tiers
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::setup_experts() {
    const auto& c = cfg_;
    part_off_.clear();
    expert_pools_.clear();
    std::vector<Layer*> stage_layers;
    stage_layers.reserve((size_t)(le_ - lb_) + dspark_.layers.size());
    for (int l = lb_; l < le_; ++l) stage_layers.push_back(&L_[(size_t)l]);
    if (dspark_.loaded) {
        for (auto& ml : dspark_.layers) stage_layers.push_back(&ml);
    }
    // Group stage layers (backbone + DSpark MTP) by (ExpertFmt, aligned max expert size) so mixed bitrates
    // (e.g. 2.0 bpw vs 2.5 bpw) or hybrid EXL3+FP4 checkpoints never waste VRAM/RAM or mix formats.
    std::unordered_map<uint64_t, int> key_to_pool;
    for (Layer* yp : stage_layers) {
        size_t sb = 0;
        std::vector<size_t> po;
        if (yp->expert_fmt == Layer::ExpertFmt::Exl3) {
            size_t lmax = 0;
            for (int e = 0; e < yp->n_experts; ++e) lmax = std::max(lmax, yp->exl3_meta[(size_t)e].total_bytes);
            sb = moe_align_up(lmax);
        } else {
            size_t off = 0;
            for (const TensorView* tv : yp->experts[0]) {
                po.push_back(off);
                if (tv) off = (off + tv->nbytes + 255) / 256 * 256;
            }
            sb = moe_align_up(off);
            if (part_off_.empty()) part_off_ = po;
        }
        const uint64_t pkey = ((uint64_t)static_cast<int>(yp->expert_fmt) << 56) | (uint64_t)sb;
        auto it = key_to_pool.find(pkey);
        int pid = -1;
        if (it == key_to_pool.end()) {
            pid = (int)expert_pools_.size();
            key_to_pool[pkey] = pid;
            ExpertPool ep;
            ep.fmt = yp->expert_fmt;
            ep.part_off = std::move(po);
            ep.slot_bytes = sb;
            expert_pools_.push_back(std::move(ep));
        } else {
            pid = it->second;
        }
        yp->pool_id = pid;
        yp->pool_key_base = expert_pools_[(size_t)pid].total_experts;
        expert_pools_[(size_t)pid].total_experts += yp->n_experts;
    }

    uint64_t total_need_bytes = 0;
    for (const auto& ep : expert_pools_) total_need_bytes += (uint64_t)ep.total_experts * ep.slot_bytes;
    const uint64_t reserve = opt_.vram_reserve_bytes;
    const uint64_t used = rt_->alloc_device_bytes_;
    const uint64_t cap = rt_->total_vram_bytes_ > used + reserve ? rt_->total_vram_bytes_ - used - reserve : 0;

    bool any_offload = false;
    uint64_t rem_vram = cap;
    for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
        auto& ep = expert_pools_[pi];
        const uint64_t p_need = (uint64_t)ep.total_experts * ep.slot_bytes;
        int slots = 0;
        if (opt_.expert_vram_slots >= 0) {
            slots = std::min(ep.total_experts, opt_.expert_vram_slots);
        } else if (total_need_bytes <= cap) {
            slots = ep.total_experts;
        } else {
            const uint64_t share = (pi + 1 == expert_pools_.size())
                ? rem_vram
                : (uint64_t)((double)cap * ((double)p_need / (double)std::max<uint64_t>(1, total_need_bytes)));
            slots = (int)std::min<uint64_t>((uint64_t)ep.total_experts, std::min(share, rem_vram) / ep.slot_bytes);
            if (slots < 1 && rem_vram >= ep.slot_bytes) slots = 1;
            rem_vram -= std::min(rem_vram, (uint64_t)slots * ep.slot_bytes);
        }
        if (slots < 1) throw std::runtime_error("deepseek_v41: no VRAM left for routed experts");
        ep.vram_slots = slots;
        ep.slab = dev_alloc((size_t)slots * ep.slot_bytes, 4096);
        if (slots < ep.total_experts) any_offload = true;
    }

    // Upload any all-resident pools directly to VRAM
    for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
        auto& ep = expert_pools_[pi];
        if (ep.vram_slots != ep.total_experts) continue;
        std::vector<uint32_t> pack_tmp;
        for (Layer* yp : stage_layers) {
            if (yp->pool_id != (int)pi) continue;
            for (int e = 0; e < yp->n_experts; ++e) {
                uint8_t* base = (uint8_t*)ep.slab + (size_t)(yp->pool_key_base + e) * ep.slot_bytes;
                const auto& parts = yp->experts[(size_t)e];
                if (ep.fmt == Layer::ExpertFmt::Exl3) {
                    const auto& em = yp->exl3_meta[(size_t)e];
                    for (int pj = 0; pj < 3; ++pj) {
                        const int N = pj == 2 ? c.H : c.inter, Kd = pj == 2 ? c.inter : c.H;
                        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(parts[(size_t)(pj * 3)]->data),
                                            Kd, N, em.bits2[(size_t)pj], pack_tmp, 1);
                        rt_->h2d(base + em.off[(size_t)(pj * 3)], pack_tmp.data(), pack_tmp.size() * sizeof(uint32_t));
                        rt_->h2d(base + em.off[(size_t)(pj * 3 + 1)], parts[(size_t)(pj * 3 + 1)]->data, parts[(size_t)(pj * 3 + 1)]->nbytes);
                        rt_->h2d(base + em.off[(size_t)(pj * 3 + 2)], parts[(size_t)(pj * 3 + 2)]->data, parts[(size_t)(pj * 3 + 2)]->nbytes);
                        rt_->sync();
                    }
                } else {
                    for (size_t i = 0; i < parts.size(); ++i)
                        if (parts[i]) rt_->h2d(base + ep.part_off[i], parts[i]->data, parts[i]->nbytes);
                }
            }
            rt_->sync();
        }
    }
    if (!any_offload) return;

    // Offloading pools: split host budget proportionally to missing expert bytes per pool.
    // For strict exclusive EXL3 pools, never allocate more host slots than missing experts (total_experts - vram_slots).
    uint64_t missing_sum = 0;
    for (const auto& ep : expert_pools_) {
        if (ep.vram_slots < ep.total_experts)
            missing_sum += (uint64_t)(ep.total_experts - ep.vram_slots) * ep.slot_bytes;
    }
    for (auto& ep : expert_pools_) {
        if (ep.vram_slots >= ep.total_experts) continue;
        ep.vram_idx = std::make_unique<MoeHostTier>(ep.total_experts, ep.vram_slots);
        const int max_useful = (ep.fmt == Layer::ExpertFmt::Exl3)
            ? std::max(0, ep.total_experts - ep.vram_slots)
            : ep.total_experts;
        int hs = opt_.expert_host_slots;
        if (opt_.host_tier_disabled && hs < 0) {
            hs = (ep.fmt == Layer::ExpertFmt::Exl3) ? 0 : std::min(ep.vram_slots, std::min(ep.total_experts, std::max(c.top_k, 16)));
        } else if (hs < 0 && opt_.expert_host_bytes > 0) {
            const uint64_t pm = (uint64_t)(ep.total_experts - ep.vram_slots) * ep.slot_bytes;
            const uint64_t hb = (uint64_t)((double)opt_.expert_host_bytes * ((double)pm / (double)std::max<uint64_t>(1, missing_sum)));
            hs = (int)std::min<uint64_t>((uint64_t)max_useful, hb / ep.slot_bytes);
        } else if (hs < 0) {
            hs = std::min(max_useful, std::max(2 * ep.vram_slots, 64));
        }
        if (ep.fmt != Layer::ExpertFmt::Exl3) {
            hs = std::max(hs, std::min(ep.vram_slots, std::min(ep.total_experts, std::max(c.top_k, 16))));
        }
        ep.host_slots = std::min(std::max(0, hs), max_useful);
        if (ep.host_slots > 0) {
            ep.host_idx = std::make_unique<MoeHostTier>(ep.total_experts, ep.host_slots);
            for (int done = 0; done < ep.host_slots; done += 256) {
                const int n = std::min(256, ep.host_slots - done);
                ep.host_chunks.push_back((uint8_t*)rt_->alloc_host((size_t)n * ep.slot_bytes, 4096));
            }
        }
    }
    for (size_t i = 0; i < st_.num_files(); ++i) {
        const int fb = ::open(st_.file_path((uint32_t)i).c_str(), O_RDONLY);
        if (fb < 0) throw std::runtime_error("deepseek_v41: cannot open shard " + st_.file_path((uint32_t)i));
        shard_fd_buf_.push_back(fb);
        shard_fd_dir_.push_back(::open(st_.file_path((uint32_t)i).c_str(), O_RDONLY | O_DIRECT));
    }
    pool_ = std::make_unique<MoePreadPool>(std::max(1, opt_.io_threads));
}

void DeepseekV41Model::ensure_resident(Layer& y, const std::vector<int>& experts, std::vector<int>& slots,
                                       DsExecPhase phase, bool sync_wave) {
    const auto& c = cfg_;
    ExpertPool& ep = expert_pools_[(size_t)y.pool_id];
    slots.assign(experts.size(), -1);
    if (!ep.vram_idx) {
        for (size_t i = 0; i < experts.size(); ++i) slots[i] = y.pool_key_base + experts[i];
        tc_.vram_hit += experts.size();
        return;
    }
    const bool is_prefill = (phase == DsExecPhase::Prefill);
    ++epoch_;
    std::vector<size_t> miss;
    for (size_t i = 0; i < experts.size(); ++i) {
        const int key = y.pool_key_base + experts[i];
        const int s = ep.vram_idx->lookup(key);
        if (s >= 0) {
            ep.vram_idx->touch(s);
            ep.vram_idx->pin(s, epoch_);
            if (!is_prefill) ep.vram_idx->note_hit(key);
            slots[i] = s;
            ++tc_.vram_hit;
        } else {
            miss.push_back(i);
        }
    }
    if (miss.empty()) return;

    auto rollback_on_error = [&]() {
        try {
            if (use_bcs_) rt_->sync_bcs();
            rt_->sync();
        } catch (...) {}
        if (ep.vram_idx) ep.vram_idx->reset();
        if (ep.host_idx) ep.host_idx->reset();
    };

    if (ep.fmt == Layer::ExpertFmt::Exl3) {
        // 3-way overlapped miss path:
        //  1) Two-pass strict exclusive L1 (VRAM) <-> L2 (pinned RAM) victim cache with shared LFU + pending-hit protection
        //     + O(1) free-hole reuse + scan-resistant prefill admission.
        //  2) BCS copy engine demotes evicted VRAM victims to RAM & promotes RAM hits while CCS runs shared_expert.
        //  3) Double-buffered 2-lane NVMe O_DIRECT -> BCS H2D -> fused GPU dsv41_exl3_repack (overlaps chunk k+1 read with chunk k H2D+repack!).
        bool pool_inflight = false;
        try {
            struct DemoteItem { int vs; int hs; };
            struct PromoteItem { int vs; int hs; size_t bytes; };
            struct ColdExpert { int expert; int vs; };
            std::vector<DemoteItem> demotes;
            std::vector<PromoteItem> promotes;
            std::vector<ColdExpert> cold;
            demotes.reserve(miss.size());
            promotes.reserve(miss.size());
            cold.reserve(miss.size());

            // Drain earlier BCS copies before modifying host_chunks or h_exl3_stage_ (never stalls CCS on wave 0!).
            if (sync_wave || !use_bcs_) rt_->sync();
            else rt_->sync_bcs();

            // PASS 1: Pin EVERY pending L2 host hit BEFORE any demotion runs so an earlier cold miss
            // in the same wave can NEVER evict a resident L2 host hit belonging to a later expert!
            std::vector<int> miss_hs(miss.size(), -1);
            if (ep.host_idx) {
                for (size_t mi = 0; mi < miss.size(); ++mi) {
                    const int key = y.pool_key_base + experts[miss[mi]];
                    const int hs_hit = ep.host_idx->lookup(key);
                    if (hs_hit >= 0) {
                        ep.host_idx->pin(hs_hit, epoch_);
                        miss_hs[mi] = hs_hit;
                    }
                }
            }

            // PASS 2: Allocate L1 victims, promote L2 hits, and demote displaced L1 residents using ONE shared LFU table.
            const auto& shared_freq = ep.vram_idx->freq_table();
            for (size_t mi = 0; mi < miss.size(); ++mi) {
                const size_t i = miss[mi];
                const int key = y.pool_key_base + experts[i];
                int evicted_key = -1;
                const int vs = ep.vram_idx->take_victim_lfu(epoch_, 16, &evicted_key);
                if (vs < 0) throw std::runtime_error("Fail-closed: every VRAM expert slot is pinned by this wave");
                ep.vram_idx->assign(vs, key);
                ep.vram_idx->pin(vs, epoch_);
                if (!is_prefill) ep.vram_idx->note_hit(key);
                slots[i] = vs;

                const int hs_hit = miss_hs[mi];
                if (hs_hit >= 0) {
                    // Already pinned by Pass 1; evict_key moves slot to head of free list (protected by pin until next epoch).
                    ep.host_idx->evict_key(key);
                    ++tc_.host_hit;
                }
                if (evicted_key >= 0 && ep.host_idx && ep.host_idx->lookup(evicted_key) < 0) {
                    // Anti-thrash prefill admission: once the L2 host tier is full during prefill, skip demoting
                    // one-shot freq==0 scan victims (zero PCIe D2H waste, keeps the stationary L2 set warm for
                    // chunks 2..N!). When a Pass-1 L2 hit frees a slot, free_count() > 0 -> strict exclusive swap!
                    const uint16_t ev_freq = ep.vram_idx->hit_freq(evicted_key);
                    if (is_prefill && ev_freq == 0u && ep.host_idx->free_count() == 0) {
                        ++tc_.prefill_bypass;
                    } else {
                        const uint16_t max_vf = (is_prefill && ev_freq == 0u) ? 0u : 65535u;
                        const int hs_dem = ep.host_idx->take_victim_lfu(epoch_, 32, nullptr, &shared_freq, max_vf);
                        if (hs_dem >= 0) {
                            ep.host_idx->assign(hs_dem, evicted_key);
                            ep.host_idx->pin(hs_dem, epoch_);
                            demotes.push_back({vs, hs_dem});
                            ++tc_.host_demotes;
                        } else if (is_prefill && ev_freq == 0u) {
                            ++tc_.prefill_bypass;
                        }
                    }
                }
                if (hs_hit >= 0) {
                    const size_t copy_bytes = std::min(ep.slot_bytes, moe_align_up(y.exl3_meta[(size_t)experts[i]].total_bytes));
                    promotes.push_back({vs, hs_hit, copy_bytes});
                } else {
                    cold.push_back({experts[i], vs});
                    for (const TensorView* tv : y.experts[(size_t)experts[i]]) if (tv) tc_.ckpt_bytes += tv->nbytes;
                    ++tc_.ckpt_read;
                }
            }

            // Launch VRAM->RAM demotions FIRST (ordered BCS guarantees they finish before promotes or repack overwrite ep.slab[vs]!),
            // followed by RAM->VRAM promotions — overlapped with CCS shared_expert AND chunk-0 NVMe reads!
            const bool need_bcs_sync = !demotes.empty() || !promotes.empty();
            if (need_bcs_sync) {
                const auto t_h2d0 = std::chrono::steady_clock::now();
                if (use_bcs_) {
                    ze_event_handle_t ev = rt_->copy_event(0);
                    rt_->event_host_reset(ev);
                    const size_t n_ops = demotes.size() + promotes.size();
                    size_t op_i = 0;
                    for (const auto& dm : demotes) {
                        uint8_t* hdst = ep.host_chunks[(size_t)dm.hs / 256] + (size_t)(dm.hs % 256) * ep.slot_bytes;
                        rt_->d2h_bcs(hdst, (const uint8_t*)ep.slab + (size_t)dm.vs * ep.slot_bytes, ep.slot_bytes,
                                     (++op_i == n_ops) ? ev : nullptr);
                    }
                    for (const auto& pr : promotes) {
                        const uint8_t* hsrc = ep.host_chunks[(size_t)pr.hs / 256] + (size_t)(pr.hs % 256) * ep.slot_bytes;
                        rt_->h2d_bcs((uint8_t*)ep.slab + (size_t)pr.vs * ep.slot_bytes, hsrc, pr.bytes,
                                     (++op_i == n_ops) ? ev : nullptr);
                    }
                    rt_->ccs_wait(ev);
                } else {
                    for (const auto& dm : demotes) {
                        uint8_t* hdst = ep.host_chunks[(size_t)dm.hs / 256] + (size_t)(dm.hs % 256) * ep.slot_bytes;
                        rt_->d2h(hdst, (const uint8_t*)ep.slab + (size_t)dm.vs * ep.slot_bytes, ep.slot_bytes);
                    }
                    for (const auto& pr : promotes) {
                        const uint8_t* hsrc = ep.host_chunks[(size_t)pr.hs / 256] + (size_t)(pr.hs % 256) * ep.slot_bytes;
                        rt_->h2d((uint8_t*)ep.slab + (size_t)pr.vs * ep.slot_bytes, hsrc, pr.bytes);
                    }
                }
                tc_.h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();
            }

            // Double-buffered 2-lane cold path (<= 12 experts / ~105 MiB per chunk):
            // Overlaps zero-bounce O_DIRECT NVMe reads of chunk k+1 into imported host lane (k+1)&1
            // with BCS H2D + fused GPU repack of chunk k on lane k&1!
            if (!cold.empty()) {
                constexpr size_t kChunkExperts = 12;
                constexpr size_t kNvmeStripe = 2ULL << 20;
                struct StageEntry {
                    int expert;
                    int vs;
                    size_t host_aligned_off;
                    size_t host_off;
                    size_t dev_off;
                    size_t raw_bytes;
                    std::array<size_t, 9> part_off;
                };
                struct ChunkPlan {
                    std::vector<StageEntry> entries;
                    size_t host_bytes = 0;
                    size_t dev_bytes = 0;
                };
                const size_t n_chunks = (cold.size() + kChunkExperts - 1) / kChunkExperts;
                std::vector<ChunkPlan> plans(n_chunks);
                size_t max_host_lane = 0, max_dev_lane = 0;
                for (size_t ch = 0; ch < n_chunks; ++ch) {
                    const size_t c0 = ch * kChunkExperts;
                    const size_t c1 = std::min(cold.size(), c0 + kChunkExperts);
                    auto& pl = plans[ch];
                    pl.entries.reserve(c1 - c0);
                    size_t host_pos = kMoeIoAlign;
                    size_t dev_pos = 0;
                    for (size_t ci = c0; ci < c1; ++ci) {
                        const auto& ce = cold[ci];
                        const auto& em = y.exl3_meta[(size_t)ce.expert];
                        StageEntry se{};
                        se.expert = ce.expert;
                        se.vs = ce.vs;
                        size_t skew = 0;
                        if (em.contiguous) {
                            se.raw_bytes = em.ext_bytes;
                            se.part_off = em.raw_off;
                            if (shard_fd_dir_[em.ext_file_idx] >= 0) {
                                skew = (size_t)(em.ext_file_off & (uint64_t)(kMoeIoAlign - 1));
                            }
                        } else {
                            size_t cur = 0;
                            const auto& parts = y.experts[(size_t)ce.expert];
                            for (int q = 0; q < 9; ++q) {
                                se.part_off[(size_t)q] = cur;
                                cur = (cur + parts[(size_t)q]->nbytes + 255) / 256 * 256;
                            }
                            se.raw_bytes = cur;
                        }
                        se.host_aligned_off = host_pos;
                        se.host_off = host_pos + skew;
                        se.dev_off = dev_pos;
                        host_pos = moe_align_up(host_pos + skew + se.raw_bytes + kMoeIoAlign);
                        dev_pos = moe_align_up(dev_pos + se.raw_bytes, 256);
                        pl.entries.push_back(se);
                    }
                    pl.host_bytes = host_pos;
                    pl.dev_bytes = dev_pos;
                    max_host_lane = std::max(max_host_lane, host_pos);
                    max_dev_lane = std::max(max_dev_lane, dev_pos);
                }

                // Allocate 1 lane when n_chunks == 1, 2 lanes when n_chunks > 1 (zero extra VRAM for single-chunk decode!)
                const int n_lanes = (n_chunks > 1 && use_bcs_) ? 2 : 1;
                void* d_stage[2] = {nullptr, nullptr};
                for (int l = 0; l < n_lanes; ++l) {
                    ensure_exl3_host_stage(l, max_host_lane);
                    d_stage[l] = buf(l == 0 ? "exl3_gpu_stage_0" : "exl3_gpu_stage_1", max_dev_lane);
                }

                auto build_jobs = [&](size_t ch, int lane, std::vector<MoePreadPool::Job>& jobs) {
                    jobs.clear();
                    jobs.reserve(plans[ch].entries.size() * 5);
                    const bool zero_bounce = h_exl3_stage_imported_[lane];
                    for (const auto& se : plans[ch].entries) {
                        const auto& em = y.exl3_meta[(size_t)se.expert];
                        if (em.contiguous) {
                            const int fdd = shard_fd_dir_[em.ext_file_idx];
                            const uint64_t a = em.ext_file_off & ~(uint64_t)(kMoeIoAlign - 1);
                            const size_t skew = (fdd >= 0) ? (size_t)(em.ext_file_off - a) : 0;
                            uint8_t* dst = h_exl3_stage_[lane] + se.host_off;
                            if (fdd >= 0) {
                                const size_t tot_len = moe_align_up(skew + em.ext_bytes);
                                for (size_t soff = 0; soff < tot_len; soff += kNvmeStripe) {
                                    const size_t slen = std::min(kNvmeStripe, tot_len - soff);
                                    const size_t s_skew = (soff == 0) ? skew : 0;
                                    const size_t log_start = (soff > skew) ? (soff - skew) : 0;
                                    if (log_start >= em.ext_bytes) break;
                                    const size_t sneed = std::min(slen - s_skew, em.ext_bytes - log_start);
                                    if (sneed == 0) continue;
                                    MoePreadPool::Job j;
                                    j.fd = fdd;
                                    j.fd_buf = shard_fd_buf_[em.ext_file_idx];
                                    j.direct = true;
                                    j.off = a + soff;
                                    j.skew = s_skew;
                                    j.len = slen;
                                    if (zero_bounce) {
                                        j.dst = h_exl3_stage_[lane] + se.host_aligned_off + soff;
                                        j.copy_to = nullptr;
                                    } else {
                                        j.dst = nullptr;
                                        j.copy_to = dst + log_start - s_skew;
                                    }
                                    j.need = sneed;
                                    jobs.push_back(j);
                                }
                            } else {
                                MoePreadPool::Job j;
                                j.fd = shard_fd_buf_[em.ext_file_idx];
                                j.off = em.ext_file_off;
                                j.len = em.ext_bytes;
                                j.dst = dst;
                                j.need = em.ext_bytes;
                                jobs.push_back(j);
                            }
                        } else {
                            const auto& parts = y.experts[(size_t)se.expert];
                            for (int q = 0; q < 9; ++q) {
                                const TensorView* tv = parts[(size_t)q];
                                const int fdd = shard_fd_dir_[tv->file_idx];
                                const uint64_t a = tv->file_off & ~(uint64_t)(kMoeIoAlign - 1);
                                const size_t skew = (fdd >= 0) ? (size_t)(tv->file_off - a) : 0;
                                uint8_t* dst = h_exl3_stage_[lane] + se.host_off + se.part_off[(size_t)q];
                                MoePreadPool::Job j;
                                if (fdd >= 0) {
                                    j.fd = fdd;
                                    j.fd_buf = shard_fd_buf_[tv->file_idx];
                                    j.direct = true;
                                    j.off = a;
                                    j.skew = skew;
                                    j.len = moe_align_up(skew + tv->nbytes);
                                    j.dst = nullptr;
                                    j.copy_to = dst - skew;
                                    j.need = tv->nbytes;
                                } else {
                                    j.fd = shard_fd_buf_[tv->file_idx];
                                    j.off = tv->file_off;
                                    j.len = tv->nbytes;
                                    j.dst = dst;
                                    j.need = tv->nbytes;
                                }
                                jobs.push_back(j);
                            }
                        }
                    }
                };

                bool lane_h2d_live[2] = {false, false};
                bool lane_pack_live[2] = {false, false};
                std::vector<MoePreadPool::Job> jobs_active;
                ze_kernel_handle_t k_repack = K("dsv41_exl3_repack");

                // Kick off chunk 0 NVMe read immediately (overlaps with BCS demote/promote and CCS shared_expert!)
                build_jobs(0, 0, jobs_active);
                auto t_io0 = std::chrono::steady_clock::now();
                pool_->start(jobs_active.data(), jobs_active.size());
                pool_inflight = true;

                for (size_t ch = 0; ch < n_chunks; ++ch) {
                    const int lane = (n_lanes == 2) ? (int)(ch & 1u) : 0;
                    pool_->wait();
                    pool_inflight = false;
                    tc_.nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();

                    // Start chunk ch+1 NVMe read into the OTHER lane while we submit BCS H2D + GPU repack for chunk ch!
                    if (n_lanes == 2 && ch + 1 < n_chunks) {
                        const int next_lane = 1 - lane;
                        if (lane_h2d_live[next_lane]) {
                            rt_->event_host_sync(rt_->copy_event((size_t)(1 + next_lane)));
                            lane_h2d_live[next_lane] = false;
                        }
                        build_jobs(ch + 1, next_lane, jobs_active);
                        t_io0 = std::chrono::steady_clock::now();
                        pool_->start(jobs_active.data(), jobs_active.size());
                        pool_inflight = true;
                    }

                    // Before overwriting d_stage[lane] or resetting ev_h2d[lane], ensure prior repack on this lane finished.
                    if (use_bcs_) {
                        if (lane_pack_live[lane]) {
                            rt_->event_host_sync(rt_->copy_event((size_t)(3 + lane)));
                            lane_pack_live[lane] = false;
                            lane_h2d_live[lane] = false;
                        }
                    } else if (ch > 0) {
                        rt_->sync();
                    }

                    const auto& entries = plans[ch].entries;
                    const auto t_h2d0 = std::chrono::steady_clock::now();
                    if (use_bcs_) {
                        // BCS is in-order: prior demotes/promotes complete before ev_h2d is signalled.
                        ze_event_handle_t ev_h2d = rt_->copy_event((size_t)(1 + lane));
                        rt_->event_host_reset(ev_h2d);
                        for (size_t ei = 0; ei < entries.size(); ++ei) {
                            const auto& se = entries[ei];
                            rt_->h2d_bcs((uint8_t*)d_stage[lane] + se.dev_off, h_exl3_stage_[lane] + se.host_off, se.raw_bytes,
                                         (ei + 1 == entries.size()) ? ev_h2d : nullptr);
                        }
                        lane_h2d_live[lane] = true;
                        rt_->ccs_wait(ev_h2d);
                    } else {
                        for (const auto& se : entries) {
                            rt_->h2d((uint8_t*)d_stage[lane] + se.dev_off, h_exl3_stage_[lane] + se.host_off, se.raw_bytes);
                        }
                    }
                    tc_.h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();

                    // Fused GPU repack: copies suh & svh inside dsv41_exl3_repack (3 launches per expert instead of 9 commands!)
                    const auto t_rp0 = std::chrono::steady_clock::now();
                    for (const auto& se : entries) {
                        const auto& em = y.exl3_meta[(size_t)se.expert];
                        const auto& parts = y.experts[(size_t)se.expert];
                        uint8_t* slab_dst = (uint8_t*)ep.slab + (size_t)se.vs * ep.slot_bytes;
                        const uint8_t* raw_dev = (const uint8_t*)d_stage[lane] + se.dev_off;
                        for (int pj = 0; pj < 3; ++pj) {
                            const int N = pj == 2 ? c.H : c.inter, Kd = pj == 2 ? c.inter : c.H;
                            const uint64_t total_wi = (uint64_t)(Kd >> 7) * (uint64_t)(N >> 4) * 8ULL;
                            const uint32_t gx = (uint32_t)((total_wi + 255ULL) / 256ULL);
                            const int suh_n = (int)(parts[(size_t)(pj * 3 + 1)]->nbytes / 2);
                            const int svh_n = (int)(parts[(size_t)(pj * 3 + 2)]->nbytes / 2);
                            rt_->launch(k_repack, gx, 1u, 1u, 256u, 1u, 1u,
                                        raw_dev + se.part_off[(size_t)(pj * 3)],
                                        slab_dst + em.off[(size_t)(pj * 3)],
                                        Kd, N, em.bits2[(size_t)pj],
                                        raw_dev + se.part_off[(size_t)(pj * 3 + 1)],
                                        slab_dst + em.off[(size_t)(pj * 3 + 1)], suh_n,
                                        raw_dev + se.part_off[(size_t)(pj * 3 + 2)],
                                        slab_dst + em.off[(size_t)(pj * 3 + 2)], svh_n);
                        }
                    }
                    if (use_bcs_ && ch + (size_t)n_lanes < n_chunks) {
                        ze_event_handle_t ev_pack = rt_->copy_event((size_t)(3 + lane));
                        rt_->event_host_reset(ev_pack);
                        rt_->ccs_barrier_signal(ev_pack);
                        lane_pack_live[lane] = true;
                    }
                    tc_.repack_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rp0).count();

                    // Non-BCS fallback: start next chunk synchronously after previous chunk finishes
                    if (n_lanes == 1 && ch + 1 < n_chunks) {
                        rt_->sync();
                        build_jobs(ch + 1, 0, jobs_active);
                        t_io0 = std::chrono::steady_clock::now();
                        pool_->start(jobs_active.data(), jobs_active.size());
                        pool_inflight = true;
                    }
                }
            }
            return;
        } catch (...) {
            if (pool_inflight) { try { pool_->wait(); } catch (...) {} }
            rollback_on_error();
            throw;
        }
    }

    // Non-EXL3 (FP4 / XeBit3): drain earlier GPU h2d reads before reading directly into host_chunks
    try {
        struct CopyItem { int vs; int hs; size_t bytes; };
        std::vector<CopyItem> copies;
        const int keep_dup = std::max(16, ep.host_slots / 4);
        rt_->sync();
        // Pass 1: pin all pending L2 host hits before any eviction
        std::vector<int> miss_hs(miss.size(), -1);
        for (size_t mi = 0; mi < miss.size(); ++mi) {
            const int key = y.pool_key_base + experts[miss[mi]];
            const int hs = ep.host_idx->lookup(key);
            if (hs >= 0) {
                ep.host_idx->pin(hs, epoch_);
                miss_hs[mi] = hs;
            }
        }
        std::vector<MoePreadPool::Job> jobs;
        for (size_t mi = 0; mi < miss.size(); ++mi) {
            const size_t i = miss[mi];
            const int key = y.pool_key_base + experts[i];
            const int vs = ep.vram_idx->take_victim(epoch_);
            if (vs < 0) throw std::runtime_error("Fail-closed: every VRAM expert slot is pinned by this wave");
            ep.vram_idx->assign(vs, key);
            ep.vram_idx->pin(vs, epoch_);
            slots[i] = vs;
            int hs = miss_hs[mi];
            if (hs >= 0) {
                ep.host_idx->touch(hs);
                ++tc_.host_hit;
            } else {
                hs = ep.host_idx->take_victim_exclusive(epoch_, keep_dup, [&](int k) { return ep.vram_idx->lookup(k) >= 0; });
                if (hs < 0) throw std::runtime_error("Fail-closed: every host expert slot is pinned by this wave");
                ep.host_idx->assign(hs, key);
                ep.host_idx->pin(hs, epoch_);
                uint8_t* hbase = ep.host_chunks[(size_t)hs / 256] + (size_t)(hs % 256) * ep.slot_bytes;
                const auto& parts = y.experts[(size_t)experts[i]];
                for (size_t t = 0; t < parts.size(); ++t) {
                    const TensorView* tv = parts[t];
                    if (!tv) continue;
                    const int fdd = shard_fd_dir_[tv->file_idx];
                    const uint64_t a = tv->file_off & ~(uint64_t)(kMoeIoAlign - 1);
                    const size_t skew = (fdd >= 0) ? (size_t)(tv->file_off - a) : 0;
                    uint8_t* dst = hbase + ep.part_off[t];
                    MoePreadPool::Job j;
                    if (fdd >= 0) {
                        j.fd = fdd;
                        j.fd_buf = shard_fd_buf_[tv->file_idx];
                        j.direct = true;
                        j.off = a;
                        j.skew = skew;
                        j.len = moe_align_up(skew + tv->nbytes);
                        j.dst = nullptr;
                        j.copy_to = dst - skew;
                        j.need = tv->nbytes;
                    } else {
                        j.fd = shard_fd_buf_[tv->file_idx];
                        j.off = tv->file_off;
                        j.len = tv->nbytes;
                        j.dst = dst;
                        j.need = tv->nbytes;
                    }
                    jobs.push_back(j);
                    tc_.ckpt_bytes += tv->nbytes;
                }
                ++tc_.ckpt_read;
            }
            copies.push_back({vs, hs, ep.slot_bytes});
        }
        if (!jobs.empty()) {
            const auto t_io0 = std::chrono::steady_clock::now();
            pool_->run(jobs);
            tc_.nvme_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_io0).count();
        }
        if (!copies.empty()) {
            const auto t_h2d0 = std::chrono::steady_clock::now();
            for (const auto& cp : copies) {
                const uint8_t* hbase = ep.host_chunks[(size_t)cp.hs / 256] + (size_t)(cp.hs % 256) * ep.slot_bytes;
                rt_->h2d((uint8_t*)ep.slab + (size_t)cp.vs * ep.slot_bytes, hbase, cp.bytes);
            }
            tc_.h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_h2d0).count();
        }
    } catch (...) {
        rollback_on_error();
        throw;
    }
}

// ------------------------------------------------------------------------------------------------------------
// op wrappers
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::act_quant(void* x, void* q, void* s, int M, int Kd) {
    const int nb = M * Kd / 32;
    rt_->launch(K("dsv41_act_quant_fp8"), (uint32_t)nb, 1, 1, 16, 1, 1, x, q, s, Kd, nb, 0);
}
void DeepseekV41Model::act_qdq(void* x, int M, int Kd) {
    const int nb = M * Kd / 32;
    void* none = nullptr;
    rt_->launch(K("dsv41_act_quant_fp8"), (uint32_t)nb, 1, 1, 16, 1, 1, x, none, none, Kd, nb, 1);
}
void DeepseekV41Model::fp8_linear(const void* xq, const void* xs, const Fp8Lin& w, void* y, int M, int x_stride, int group_n, int y_stride) {
    rt_->launch(K("dsv41_fp8_linear"), (uint32_t)w.N, (uint32_t)((M + 7) / 8), 1, 16, 1, 1, xq, xs, w.w, w.s, y, M, w.N, w.K, x_stride, group_n, y_stride);
}
void DeepseekV41Model::fp8_linear_bf16in(const void* x, const Fp8Lin& w, void* y, int M) {
    void* q = buf("lin_q", (size_t)M * w.K);
    void* s = buf("lin_s", (size_t)M * w.K / 32);
    act_quant(const_cast<void*>(x), q, s, M, w.K);
    fp8_linear(q, s, w, y, M, w.K, 0, w.N);
}
void DeepseekV41Model::exl3_linear_raw(const void* x, void* w_pack, void* suh, void* svh, void* y,
                                       int M, int N, int Kd, int bits2, bool out_f32) {
    const bool is_b3 = (bits2 == 3);
    const int slot = is_b3 ? -1 : exl3_bits2_index(bits2);
    if (!is_b3 && slot < 0) throw std::runtime_error("Fail-closed: exl3_linear_raw invalid bits2=" + std::to_string(bits2));
    if (!is_b3 && !out_f32 && exl3_dp_enable_ && exl3_dp_.ready()) {
        const Exl3PrefillDtype pol = exl3_prefill_i8_ ? Exl3PrefillDtype::Int8 : Exl3PrefillDtype::Fp16;
        const Exl3DpPath dp_path = exl3_dp_choose(pol, /*auto_int8=*/true, bits2, M, N, Kd, /*is_lm_head=*/false);
        if (dp_path != Exl3DpPath::Legacy) {
            Exl3DpScratch s{};
            s.strip = buf("exl3_dp_strip", exl3_dp_scratch_bytes());
            if (dp_path == Exl3DpPath::StripInt8) {
                const size_t n_blk = (size_t)(Kd / 128);
                s.a_i8 = buf("exl3_xi8", (size_t)M * (size_t)Kd);
                s.sx   = buf("exl3_sx", (size_t)M * n_blk * 4);
                s.xhat = buf("exl3_xhat", (size_t)M * n_blk * 4);
            } else {
                s.a_f16 = buf("exl3_a_f16", (size_t)M * (size_t)Kd * 2);
            }
            Exl3DpPart p{};
            p.x = x; p.suh = suh; p.w_pack = w_pack; p.svh = svh; p.out = y;
            p.M = M; p.N = N; p.K = Kd; p.bits2 = bits2;
            p.ldc = N; p.col_off = 0; p.apply_h128 = 1;
            exl3_dp_launch_part(*rt_, exl3_dp_, s, dp_path, p);
            return;
        }
    }
    ze_kernel_handle_t k_dec = is_b3 ? k_exl3_dense_dec_b3_ : k_exl3_dense_dec_[(size_t)slot];
    ze_kernel_handle_t k_pre = is_b3 ? k_exl3_dense_pre_f16_b3_ : k_exl3_dense_pre_f16_[(size_t)slot];
    ze_kernel_handle_t k_lmh = is_b3 ? nullptr : k_exl3_lmhead_dec_[(size_t)slot];
    const bool use_i8_pre = !is_b3 && exl3_prefill_i8_ && M > 16 && slot < kExl3NumI8Bitrates && k_exl3_dense_pre_i8_[(size_t)slot] != nullptr;
    const int apply_h128 = 1;
    if (use_i8_pre) {
        const int n_blk = Kd / 128;
        void* d_xi8 = buf("exl3_xi8", (size_t)M * (size_t)Kd);
        void* d_sx = buf("exl3_sx", (size_t)M * (size_t)n_blk * 4);
        void* d_xhat = buf("exl3_xhat", (size_t)M * (size_t)n_blk * 4);
        rt_->launch(k_exl3_in_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                    const_cast<void*>(x), suh, d_xi8, d_sx, d_xhat, M, Kd);
        void* dst = out_f32 ? buf("exl3_bf16_tmp", (size_t)M * (size_t)N * 2) : y;
        rt_->launch(k_exl3_dense_pre_i8_[(size_t)slot], (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u,
                    128u, 1u, 1u, d_xi8, d_sx, d_xhat, w_pack, svh, dst, M, N, Kd, apply_h128);
        if (out_f32) {
            const int tot = M * N;
            rt_->launch(K("dsv41_bf16_to_f32"), (uint32_t)((tot + 255) / 256), 1u, 1u, 256u, 1u, 1u, dst, y, tot);
        }
        return;
    }
    void* a_f16 = buf("exl3_a_f16", (size_t)M * (size_t)Kd * 2);
    rt_->launch(k_exl3_in_f16_, (uint32_t)(Kd / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                const_cast<void*>(x), suh, a_f16, M, Kd);
    if (out_f32) {
        if (M <= 16 && k_lmh != nullptr) {
            rt_->launch(k_lmh, (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                        a_f16, w_pack, svh, y, M, N, Kd, apply_h128);
            return;
        }
        void* tmp = buf("exl3_bf16_tmp", (size_t)M * (size_t)N * 2);
        if (M <= 16) {
            rt_->launch(k_dec, (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                        a_f16, w_pack, svh, tmp, M, N, Kd, apply_h128);
        } else {
            rt_->launch(k_pre, (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                        a_f16, w_pack, svh, tmp, M, N, Kd, apply_h128);
        }
        const int tot = M * N;
        rt_->launch(K("dsv41_bf16_to_f32"), (uint32_t)((tot + 255) / 256), 1u, 1u, 256u, 1u, 1u, tmp, y, tot);
        return;
    }
    if (M <= 16) {
        rt_->launch(k_dec, (uint32_t)((N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                    a_f16, w_pack, svh, y, M, N, Kd, apply_h128);
    } else {
        rt_->launch(k_pre, (uint32_t)((N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                    a_f16, w_pack, svh, y, M, N, Kd, apply_h128);
    }
}
void DeepseekV41Model::ds_linear_bf16in(const void* x, const DsLin& w, void* y, int M, bool out_f32) {
    if (w.kind == DsLin::Kind::Exl3) {
        exl3_linear_raw(x, w.exl3.w_pack, w.exl3.suh, w.exl3.svh, y, M, w.N, w.K, w.exl3.bits2, out_f32);
    } else if (w.kind == DsLin::Kind::Bf16) {
        bf16_linear(x, w.bf16, y, M, w.N, w.K, out_f32);
    } else if (w.kind == DsLin::Kind::Fp8) {
        if (out_f32) throw std::runtime_error("Fail-closed: FP8 linear does not support out_f32");
        fp8_linear_bf16in(x, w.fp8, y, M);
    } else {
        throw std::runtime_error("Fail-closed: uninitialized DsLin");
    }
}
void DeepseekV41Model::bf16_linear(const void* x, const void* w, void* y, int M, int N, int Kd, bool out_f32) {
    if (M >= 8 && (Kd % 16 == 0)) {
        rt_->launch(K("dsv41_bf16_linear_xmx"), (uint32_t)((N + 31) / 32), (uint32_t)((M + 31) / 32), 1u,
                    128u, 1u, 1u, x, w, y, M, N, Kd, Kd, out_f32 ? 1 : 0);
        return;
    }
    rt_->launch(K("dsv41_bf16_linear"), (uint32_t)N, (uint32_t)((M + 7) / 8), 1, 16, 1, 1, x, w, y, M, N, Kd, Kd, out_f32 ? 1 : 0);
}
void DeepseekV41Model::rmsnorm(const void* x, const void* w, void* y, int rows, int N) {
    rt_->launch(K("dsv41_rmsnorm_bf16"), (uint32_t)rows, 1, 1, 128, 1, 1, x, w, y, N, N, N, cfg_.norm_eps);
}
void DeepseekV41Model::rope(void* x, const void* table, int n_rows, int row_stride, int rows_per_tok, int pos0, int pos_step, bool inverse) {
    const int rd = cfg_.rope_dim;
    rt_->launch(K("dsv41_rope"), (uint32_t)((rd / 2 + 15) / 16), (uint32_t)n_rows, 1, 16, 1, 1, x, table, n_rows, row_stride,
               row_stride - rd, rd, rows_per_tok, pos0, pos_step, inverse ? 1 : 0);
}

// ------------------------------------------------------------------------------------------------------------
// attention (Attention.forward + Compressor + Indexer)
// ------------------------------------------------------------------------------------------------------------

void DeepseekV41Model::attention(int l, const void* x, void* out, int S, int start_pos, void* idx_win, int nw, bool for_verify) {
    const auto& c = cfg_;
    Layer& y = L_[(size_t)l];
    const int H = c.H, nh = c.n_heads, hd = c.head_dim;
    const void* table = y.ratio ? rope_cmp_ : rope_main_;

    // Phase 1: Produce sliding-window KV & compressed KV / indexer K for all S rows (small: O(S * hd)).
    void* kvr = buf("at_kvr", (size_t)S * hd * 2);
    ds_linear_bf16in(x, y.wkv, kvr, S);
    void* kv = buf("at_kv", (size_t)S * hd * 2);
    rmsnorm(kvr, y.kv_norm, kv, S, hd);
    if (dbg_attn_) { dbg_row("dbg.attn.wkv.out_last", kvr, S - 1, hd); dbg_row("dbg.attn.kv_norm.out_last", kv, S - 1, hd); }
    rope(kv, table, S, hd, 1, start_pos, 1, false);
    act_qdq(kv, S, hd);
    const int win = c.window;
    const void* kv_a;
    int n_a;
    if (start_pos == 0) {
        for (int p = std::max(0, S - win); p < S; ++p) {
            const int slot = p % win;
            int run = std::min(S - p, win - slot);
            rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2, (uint8_t*)kv + (size_t)p * hd * 2, (size_t)run * hd * 2);
            p += run - 1;
        }
        kv_a = kv;
        n_a = S;
    } else if (S == 1) {
        rt_->d2d((uint8_t*)y.win_kv + (size_t)(start_pos % win) * hd * 2, kv, (size_t)hd * 2);
        kv_a = y.win_kv;
        n_a = win;
    } else {
        void* kv_cat = buf("at_kv_cat", (size_t)(win + S) * hd * 2);
        rt_->d2d(kv_cat, y.win_kv, (size_t)win * hd * 2);
        rt_->d2d((uint8_t*)kv_cat + (size_t)win * hd * 2, kv, (size_t)S * hd * 2);
        if (for_verify) {
            for (int p = start_pos; p < start_pos + S; ++p) {
                const int slot = p % win;
                const int run = std::min(start_pos + S - p, win - slot);
                const int off_b = p - start_pos;
                rt_->d2d((uint8_t*)y.win_kv_bak + (size_t)off_b * hd * 2,
                         (uint8_t*)y.win_kv + (size_t)slot * hd * 2, (size_t)run * hd * 2);
                rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2,
                         (uint8_t*)kv + (size_t)off_b * hd * 2, (size_t)run * hd * 2);
                p += run - 1;
            }
        } else {
            for (int p = std::max(start_pos, start_pos + S - win); p < start_pos + S; ++p) {
                const int slot = p % win;
                const int run = std::min(start_pos + S - p, win - slot);
                const int off_b = p - start_pos;
                rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2,
                         (uint8_t*)kv + (size_t)off_b * hd * 2, (size_t)run * hd * 2);
                p += run - 1;
            }
        }
        kv_a = kv_cat;
        n_a = win + S;
    }

    int clen = 0;
    int nc = 0;
    int cand_nb = 0;
    if (y.ratio) {
        const int r = y.ratio;
        const int end = start_pos + S;
        clen = end / r;
        void* latent = nullptr;
        int n_new = 0, lat_pos0 = 0;
        if (y.kv_src) {
            if (r == 1) {
                void* raw = buf("cp_raw", (size_t)S * hd * 2);
                ds_linear_bf16in(x, y.c_wkv, raw, S, false);
                latent = buf("cp_lat", (size_t)S * hd * 2);
                rmsnorm(raw, y.c_norm, latent, S, hd);
                n_new = S;
                lat_pos0 = start_pos;
            } else if (start_pos == 0) {
                void* kvf = buf("cp_kvf", (size_t)S * hd * 4);
                void* scf = buf("cp_scf", (size_t)S * hd * 4);
                ds_linear_bf16in(x, y.c_wkv, kvf, S, true);
                ds_linear_bf16in(x, y.c_wgate, scf, S, true);
                const int G = S / r, rem = S % r;
                if (rem) {
                    rt_->d2d(y.c_state_kv, (uint8_t*)kvf + (size_t)G * r * hd * 4, (size_t)rem * hd * 4);
                    rt_->d2d(y.c_state_sc, (uint8_t*)scf + (size_t)G * r * hd * 4, (size_t)rem * hd * 4);
                }
                if (G) {
                    void* raw = buf("cp_raw", (size_t)G * hd * 2);
                    rt_->launch(K("dsv41_compress_pool"), (uint32_t)(hd / 16), (uint32_t)G, 1, 16, 1, 1, kvf, scf, raw, hd, r);
                    latent = buf("cp_lat", (size_t)G * hd * 2);
                    rmsnorm(raw, y.c_norm, latent, G, hd);
                    n_new = G;
                    lat_pos0 = 0;
                }
            } else if (S == 1) {
                const int slot = start_pos % r;
                ds_linear_bf16in(x, y.c_wkv, (uint8_t*)y.c_state_kv + (size_t)slot * hd * 4, 1, true);
                ds_linear_bf16in(x, y.c_wgate, (uint8_t*)y.c_state_sc + (size_t)slot * hd * 4, 1, true);
                if ((start_pos + 1) % r == 0) {
                    void* raw = buf("cp_raw", (size_t)hd * 2);
                    rt_->launch(K("dsv41_compress_pool"), (uint32_t)(hd / 16), 1, 1, 16, 1, 1, y.c_state_kv, y.c_state_sc, raw, hd, r);
                    latent = buf("cp_lat", (size_t)hd * 2);
                    rmsnorm(raw, y.c_norm, latent, 1, hd);
                    n_new = 1;
                    lat_pos0 = start_pos + 1 - r;
                }
            } else {
                const int rem0 = start_pos % r;
                if (for_verify && rem0 > 0) {
                    rt_->d2d(y.c_state_kv_bak, y.c_state_kv, (size_t)rem0 * hd * 4);
                    rt_->d2d(y.c_state_sc_bak, y.c_state_sc, (size_t)rem0 * hd * 4);
                }
                void* vkv = for_verify ? y.c_verify_kv : buf("cp_vkv", (size_t)S * hd * 4);
                void* vsc = for_verify ? y.c_verify_sc : buf("cp_vsc", (size_t)S * hd * 4);
                ds_linear_bf16in(x, y.c_wkv, vkv, S, true);
                ds_linear_bf16in(x, y.c_wgate, vsc, S, true);
                const int tot = rem0 + S;
                void* all_kv = buf("cp_kvf", (size_t)tot * hd * 4);
                void* all_sc = buf("cp_scf", (size_t)tot * hd * 4);
                if (rem0 > 0) {
                    rt_->d2d(all_kv, y.c_state_kv, (size_t)rem0 * hd * 4);
                    rt_->d2d(all_sc, y.c_state_sc, (size_t)rem0 * hd * 4);
                }
                rt_->d2d((uint8_t*)all_kv + (size_t)rem0 * hd * 4, vkv, (size_t)S * hd * 4);
                rt_->d2d((uint8_t*)all_sc + (size_t)rem0 * hd * 4, vsc, (size_t)S * hd * 4);
                const int G = tot / r, rem1 = tot % r;
                if (rem1 > 0) {
                    rt_->d2d(y.c_state_kv, (uint8_t*)all_kv + (size_t)G * r * hd * 4, (size_t)rem1 * hd * 4);
                    rt_->d2d(y.c_state_sc, (uint8_t*)all_sc + (size_t)G * r * hd * 4, (size_t)rem1 * hd * 4);
                }
                if (G > 0) {
                    void* raw = buf("cp_raw", (size_t)G * hd * 2);
                    rt_->launch(K("dsv41_compress_pool"), (uint32_t)(hd / 16), (uint32_t)G, 1, 16, 1, 1, all_kv, all_sc, raw, hd, r);
                    latent = buf("cp_lat", (size_t)G * hd * 2);
                    rmsnorm(raw, y.c_norm, latent, G, hd);
                    n_new = G;
                    lat_pos0 = (start_pos / r) * r;
                }
            }
            sh_.cmp_kv = y.cmp_kv;
            sh_.cmp_owner = l;
            sh_.cmp_ratio = r;
        }
        // Indexer K reads latent BEFORE RoPE, then latent gets RoPE + fp4_qdq -> y.cmp_kv.
        if (y.idx_src && y.owns_k && n_new) {
            const int id = c.idx_dim;
            void* kraw = buf("ix_kraw", (size_t)n_new * id * 2);
            bf16_linear(latent, y.i_wk, kraw, n_new, id, hd, false);
            void* kk = buf("ix_k", (size_t)n_new * id * 2);
            rmsnorm(kraw, y.i_knorm, kk, n_new, id);
            rope(kk, table, n_new, id, 1, lat_pos0, r, false);
            rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(n_new * id / 32), 1, 1, 16, 1, 1, kk, n_new * id / 32, 0);
            rt_->d2d((uint8_t*)y.idx_k + (size_t)(start_pos / r) * id * 2, kk, (size_t)n_new * id * 2);
        }
        if (y.idx_src && y.owns_k) { sh_.idx_k = y.idx_k; sh_.idx_owner = l; sh_.idx_ratio = r; }
        if (latent) {
            rope(latent, table, n_new, hd, 1, lat_pos0, r, false);
            rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(n_new * hd / 32), 1, 1, 16, 1, 1, latent, n_new * hd / 32, 1);
            rt_->d2d((uint8_t*)y.cmp_kv + (size_t)(start_pos / r) * hd * 2, latent, (size_t)n_new * hd * 2);
        }
        // Runtime fail-closed verification of shared-attention ownership & geometry
        if (!sh_.cmp_kv || sh_.cmp_ratio != r) {
            throw std::runtime_error("Fail-closed: active cmp_kv owner ratio mismatch at layer " + std::to_string(l));
        }
        if (y.idx_src) {
            if (clen == 0) {
                sh_.nc = 0;
            } else {
                if (!sh_.idx_k || sh_.idx_ratio != r) {
                    throw std::runtime_error("Fail-closed: active idx_k owner ratio mismatch at layer " + std::to_string(l));
                }
                const int k = std::min(c.idx_topk, clen);
                sh_.topk = buf("ix_topk", (size_t)S * (size_t)std::max(k, 1) * 4);
                sh_.nc = k;
                if (y.cand_src) {
                    cand_nb = (clen + c.cand_bs - 1) / c.cand_bs;
                    sh_.keep = buf("ix_keep", (size_t)S * (size_t)cand_nb);
                    sh_.keep_tc = clen;
                    sh_.keep_nb = cand_nb;
                }
                if (y.uses_cand) {
                    const int exp_nb = (clen + c.cand_bs - 1) / c.cand_bs;
                    if (!sh_.keep || sh_.keep_tc != clen || sh_.keep_nb != exp_nb) {
                        throw std::runtime_error("Fail-closed: candidate mask stride mismatch at layer " + std::to_string(l));
                    }
                }
            }
        }
        nc = sh_.nc;
    }

    // Phase 2: Query-tiled Q projection, indexer scoring/top-k, sparse attention, and grouped output projection.
    // Bounds at_q + at_o <= 64 MiB and ix_score <= 32 MiB at ANY context length (4K..1M)!
    int kAttnQTile = 512;
    if (clen > 0) {
        const int score_cap_rows = (int)((32ULL << 20) / ((size_t)clen * 4ULL));
        kAttnQTile = std::max(16, std::min(512, score_cap_rows));
    }
    const int q_tile = dbg_attn_ ? S : std::min(S, kAttnQTile);
    const int D = nh * hd;
    const void* kv_b = y.ratio ? sh_.cmp_kv : kv_a;
    const float scale = (float)std::pow((double)hd, -0.5);
    const int ih = c.idx_heads, id = c.idx_dim;
    const float wscale = (float)(std::pow((double)id, -0.5) * std::pow((double)ih, -0.5));

    for (int q0 = 0; q0 < S; q0 += q_tile) {
        const int qs = std::min(q_tile, S - q0);
        const int q_pos = start_pos + q0;
        const void* x_q = (const uint8_t*)x + (size_t)q0 * (size_t)H * 2;
        void* out_q = (uint8_t*)out + (size_t)q0 * (size_t)H * 2;
        void* iw_q = (uint8_t*)idx_win + (size_t)q0 * (size_t)nw * 4;

        void* qa = buf("at_qa", (size_t)qs * c.q_lora * 2);
        ds_linear_bf16in(x_q, y.wq_a, qa, qs);
        void* qr = buf("at_qr", (size_t)qs * c.q_lora * 2);
        rmsnorm(qa, y.q_norm, qr, qs, c.q_lora);
        if (dbg_attn_ && q0 + qs == S) { dbg_row("dbg.attn.wq_a.out_last", qa, qs - 1, c.q_lora); dbg_row("dbg.attn.q_norm.out_last", qr, qs - 1, c.q_lora); }

        void* qrq = nullptr;
        void* qrs = nullptr;
        void* q = buf("at_q", (size_t)qs * nh * hd * 2);
        const bool share_qr_fp8 = (y.wq_b.kind == DsLin::Kind::Fp8) && (!y.idx_src || y.i_wq_b.kind == DsLin::Kind::Fp8);
        if (share_qr_fp8) {
            qrq = buf("at_qrq", (size_t)qs * c.q_lora);
            qrs = buf("at_qrs", (size_t)qs * c.q_lora / 32);
            act_quant(qr, qrq, qrs, qs, c.q_lora);
            fp8_linear(qrq, qrs, y.wq_b.fp8, q, qs, c.q_lora, 0, nh * hd);
        } else {
            ds_linear_bf16in(qr, y.wq_b, q, qs);
        }
        if (dbg_attn_ && q0 + qs == S) dbg_row("dbg.attn.wq_b.out_last", q, qs - 1, nh * hd);
        rope(q, table, qs * nh, hd, nh, q_pos, 1, false);

        if (y.ratio && y.idx_src && clen > 0) {
            void* qi = buf("ix_q", (size_t)qs * ih * id * 2);
            if (share_qr_fp8 && y.i_wq_b.kind == DsLin::Kind::Fp8) {
                fp8_linear(qrq, qrs, y.i_wq_b.fp8, qi, qs, c.q_lora, 0, ih * id);
            } else {
                ds_linear_bf16in(qr, y.i_wq_b, qi, qs);
            }
            rope(qi, table, qs * ih, id, ih, q_pos, 1, false);
            rt_->launch(K("dsv41_fp4_qdq"), (uint32_t)(qs * ih * id / 32), 1, 1, 16, 1, 1, qi, qs * ih * id / 32, 0);
            void* wv = buf("ix_w", (size_t)qs * ih * 2);
            bf16_linear(x_q, y.i_wproj, wv, qs, ih, H, false);
            const int Tc = clen;
            void* score = buf("ix_score", (size_t)qs * (size_t)Tc * 4);
            const int causal = (S == 1 && start_pos > 0) ? 0 : (q_pos + 1);
            if (qs >= 8 && !dbg_attn_) {
                rt_->launch(K("dsv41_indexer_score_xmx"), (uint32_t)((Tc + 15) / 16), (uint32_t)qs, 1u, 16u, 1u, 1u,
                           qi, sh_.idx_k, wv, score, Tc, Tc, causal, y.ratio, Tc, wscale);
            } else {
                rt_->launch(K("dsv41_indexer_score"), (uint32_t)((Tc + 15) / 16), (uint32_t)qs, 1, 16, 1, 1,
                           qi, sh_.idx_k, wv, score, Tc, Tc, causal, y.ratio, Tc, wscale);
            }
            if (y.cand_src) {
                void* bsc = buf("ix_bscore", (size_t)qs * (size_t)cand_nb * 4);
                void* keep_q = (uint8_t*)sh_.keep + (size_t)q0 * (size_t)cand_nb;
                rt_->launch(K("dsv41_candidate_blocks"), (uint32_t)qs, 1, 1, 256, 1, 1, score, keep_q, bsc, Tc, Tc,
                           c.cand_bs, c.cand_blocks, causal, y.ratio, Tc);
            }
            const int k = sh_.nc;
            void* topk_q = (uint8_t*)sh_.topk + (size_t)q0 * (size_t)k * 4;
            void* keep_q = y.uses_cand ? (void*)((uint8_t*)sh_.keep + (size_t)q0 * (size_t)sh_.keep_nb) : score;
            const int keep_stride = y.uses_cand ? sh_.keep_nb : Tc;
            const int keep_block = y.uses_cand ? c.cand_bs : 1;
            rt_->launch(K("dsv41_topk_sorted"), (uint32_t)qs, 1, 1, 256, 1, 1, score, keep_q, topk_q, Tc, Tc, k, k,
                       y.uses_cand ? 1 : 0, n_a, keep_stride, keep_block);
        }

        void* idx_c_q = (nc > 0) ? (void*)((uint8_t*)sh_.topk + (size_t)q0 * (size_t)nc * 4) : iw_q;
        void* o = buf("at_o", (size_t)qs * nh * hd * 2);
        if (qs >= 8 && (nh % 16 == 0) && !dbg_attn_) {
            rt_->launch(K("dsv41_sparse_attn_xmx"), (uint32_t)(nh / 16), (uint32_t)qs, 1u, 32u, 1u, 1u,
                       q, kv_a, kv_b, y.sink, iw_q, idx_c_q, o, nh, n_a, nw, nc, scale);
        } else {
            rt_->launch(K("dsv41_sparse_attn"), (uint32_t)(nh / 4), (uint32_t)qs, 1, 64, 1, 1,
                       q, kv_a, kv_b, y.sink, iw_q, idx_c_q, o, nh, n_a, nw, nc, scale);
        }
        rope(o, table, qs * nh, hd, nh, q_pos, 1, true);

        void* wa = buf("at_wa", (size_t)qs * c.o_groups * c.o_lora * 2);
        if (!y.wo_a_slices.empty()) {
            const int g_in = D / c.o_groups;
            const int wa_stride = c.o_groups * c.o_lora;
            void* slice_in = qs > 1 ? buf("at_o_slice", (size_t)qs * (size_t)g_in * 2) : nullptr;
            void* slice_out = qs > 1 ? buf("at_wa_slice", (size_t)qs * (size_t)c.o_lora * 2) : nullptr;
            for (int g = 0; g < c.o_groups; ++g) {
                const auto& sl = y.wo_a_slices[(size_t)g];
                if (qs == 1) {
                    const void* src_g = (const uint8_t*)o + (size_t)g * (size_t)g_in * 2;
                    void* dst_g = (uint8_t*)wa + (size_t)g * (size_t)c.o_lora * 2;
                    exl3_linear_raw(src_g, sl.w_pack, sl.suh, sl.svh, dst_g, 1, c.o_lora, g_in, sl.bits2, false);
                } else {
                    rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((g_in + 255) / 256), (uint32_t)qs, 1u, 256u, 1u, 1u,
                                o, slice_in, qs, D, g * g_in, g_in, 0, g_in);
                    exl3_linear_raw(slice_in, sl.w_pack, sl.suh, sl.svh, slice_out, qs, c.o_lora, g_in, sl.bits2, false);
                    rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((c.o_lora + 255) / 256), (uint32_t)qs, 1u, 256u, 1u, 1u,
                                slice_out, wa, qs, c.o_lora, 0, wa_stride, g * c.o_lora, c.o_lora);
                }
            }
        } else {
            void* oq = buf("at_oq", (size_t)qs * D);
            void* os = buf("at_os", (size_t)qs * D / 32);
            act_quant(o, oq, os, qs, D);
            fp8_linear(oq, os, y.wo_a.fp8, wa, qs, D, c.o_lora, c.o_groups * c.o_lora);
        }
        ds_linear_bf16in(wa, y.wo_b, out_q, qs);
        if (dbg_attn_ && q0 + qs == S) { dbg_row("dbg.attn.wo_b.in_last", wa, qs - 1, c.o_groups * c.o_lora); dbg_row("dbg.attn.wo_b.out_last", out_q, qs - 1, H); }
    }
}

// DSparkAttention (model.py): draft block of B tokens at pos_next attending over [win_kv (win), kv_block (B)].
void DeepseekV41Model::dspark_attention(Layer& y, const void* x, void* out, int B, int pos_next, void* idx_win, int nw) {
    const auto& c = cfg_;
    const int nh = c.n_heads, hd = c.head_dim, win = c.window;
    void* qa = buf("at_qa", (size_t)B * c.q_lora * 2);
    ds_linear_bf16in(x, y.wq_a, qa, B);
    void* qr = buf("at_qr", (size_t)B * c.q_lora * 2);
    rmsnorm(qa, y.q_norm, qr, B, c.q_lora);
    void* q = buf("at_q", (size_t)B * nh * hd * 2);
    ds_linear_bf16in(qr, y.wq_b, q, B);
    rope(q, rope_main_, B * nh, hd, nh, pos_next, 1, false);

    void* kvr = buf("at_kvr", (size_t)B * hd * 2);
    ds_linear_bf16in(x, y.wkv, kvr, B);
    void* kv = buf("at_kv", (size_t)B * hd * 2);
    rmsnorm(kvr, y.kv_norm, kv, B, hd);
    rope(kv, rope_main_, B, hd, 1, pos_next, 1, false);
    act_qdq(kv, B, hd);

    void* kv_cat = buf("at_kv_cat", (size_t)(win + B) * hd * 2);
    rt_->d2d(kv_cat, y.win_kv, (size_t)win * hd * 2);
    rt_->d2d((uint8_t*)kv_cat + (size_t)win * hd * 2, kv, (size_t)B * hd * 2);

    void* o = buf("at_o", (size_t)B * nh * hd * 2);
    const float scale = (float)std::pow((double)hd, -0.5);
    rt_->launch(K("dsv41_sparse_attn"), (uint32_t)(nh / 4), (uint32_t)B, 1, 64, 1, 1,
                q, kv_cat, kv_cat, y.sink, idx_win, idx_win, o, nh, win + B, nw, 0, scale);
    rope(o, rope_main_, B * nh, hd, nh, pos_next, 1, true);

    const int D = nh * hd;
    void* wa = buf("at_wa", (size_t)B * c.o_groups * c.o_lora * 2);
    if (!y.wo_a_slices.empty()) {
        const int g_in = D / c.o_groups;
        const int wa_stride = c.o_groups * c.o_lora;
        void* slice_in = buf("at_o_slice", (size_t)B * (size_t)g_in * 2);
        void* slice_out = buf("at_wa_slice", (size_t)B * (size_t)c.o_lora * 2);
        for (int g = 0; g < c.o_groups; ++g) {
            const auto& sl = y.wo_a_slices[(size_t)g];
            rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((g_in + 255) / 256), (uint32_t)B, 1u, 256u, 1u, 1u,
                        o, slice_in, B, D, g * g_in, g_in, 0, g_in);
            exl3_linear_raw(slice_in, sl.w_pack, sl.suh, sl.svh, slice_out, B, c.o_lora, g_in, sl.bits2, false);
            rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((c.o_lora + 255) / 256), (uint32_t)B, 1u, 256u, 1u, 1u,
                        slice_out, wa, B, c.o_lora, 0, wa_stride, g * c.o_lora, c.o_lora);
        }
    } else {
        void* oq = buf("at_oq", (size_t)B * D);
        void* os = buf("at_os", (size_t)B * D / 32);
        act_quant(o, oq, os, B, D);
        fp8_linear(oq, os, y.wo_a.fp8, wa, B, D, c.o_lora, c.o_groups * c.o_lora);
    }
    ds_linear_bf16in(wa, y.wo_b, out, B);
}

// ------------------------------------------------------------------------------------------------------------
// MoE (Gate + routed experts in slab slots + shared expert; works for both backbone and DSpark MTP layers)
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::moe(Layer& y, int l_dbg, const void* x, void* out, int S, DsExecPhase phase) {
    const auto& c = cfg_;
    const int H = c.H, I = c.inter, E = y.n_experts, k = y.top_k;
    const bool is_layer_exl3 = (y.expert_fmt == Layer::ExpertFmt::Exl3);
    const bool is_layer_x3 = (y.expert_fmt == Layer::ExpertFmt::XeBit3);
    const ExpertPool& ep = expert_pools_[(size_t)y.pool_id];
    float cache_bias = opt_.moe_cache_bias;
    if (cache_bias <= 0.0f) {
        if (const char* cb = std::getenv("XE_MOE_CACHE_BIAS")) cache_bias = std::strtof(cb, nullptr);
    }
    const bool use_cache_route = (cache_bias > 0.0f) && (ep.vram_idx != nullptr) && (phase != DsExecPhase::Prefill);
    const int k_fetch = use_cache_route ? std::min(E, std::min(16, k + 10)) : k;
    const size_t n_fetch = (size_t)S * (size_t)k_fetch;
    const int P = S * k;
    ensure_moe_host_bufs(std::max(n_fetch, (size_t)P));

    void* d_idx = buf("moe_idx", n_fetch * 4);
    void* d_w = buf("moe_w", n_fetch * 4);
    rt_->launch(K("dsv41_router"), (uint32_t)S, 1, 1, 256, 1, 1, x, y.gate_w, y.gate_b, d_idx, d_w, H, E, k_fetch,
                use_cache_route ? 0 : (c.norm_topk ? 1 : 0),
                use_cache_route ? 1.0f : c.route_scale);
    // In-order CCS guarantees router kernel completes before D2H; ONE sync establishes both router data and prior-layer lifetime!
    rt_->d2h(h_router_idx_, d_idx, n_fetch * 4);
    rt_->d2h(h_router_w_, d_w, n_fetch * 4);
    rt_->sync();

    if (use_cache_route) {
        // Opt-in near-tie cache-conditional routing (only replaces NVMe-cold experts with a resident VRAM/RAM
        // candidate within `cache_bias` relative router score, then re-normalizes top-k weights identically).
        auto tier_of = [&](int e) -> int {
            const int key = y.pool_key_base + e;
            if (ep.vram_idx->lookup(key) >= 0) return 2;
            if (ep.host_idx && ep.host_idx->lookup(key) >= 0) return 1;
            return 0;
        };
        for (int t = 0; t < S; ++t) {
            const int32_t* ri = h_router_idx_ + (size_t)t * k_fetch;
            const float* rw = h_router_w_ + (size_t)t * k_fetch;
            int32_t oi[16];
            float ow[16];
            for (int j = 0; j < k; ++j) { oi[j] = ri[j]; ow[j] = rw[j]; }
            for (int j = 0; j < k; ++j) {
                if (tier_of(oi[j]) > 0) continue;
                const float min_sc = ow[j] * (1.0f - cache_bias);
                int best_c = -1, best_tier = 0;
                for (int ci = k; ci < k_fetch; ++ci) {
                    if (rw[ci] < min_sc) continue;
                    const int ec = ri[ci];
                    bool dup = false;
                    for (int u = 0; u < k; ++u) if (oi[u] == ec) { dup = true; break; }
                    if (dup) continue;
                    const int tr = tier_of(ec);
                    if (tr > best_tier) { best_tier = tr; best_c = ci; if (tr == 2) break; }
                }
                if (best_c >= 0) { oi[j] = ri[best_c]; ow[j] = rw[best_c]; }
            }
            float wsum = 0.0f;
            for (int j = 0; j < k; ++j) wsum += ow[j];
            const float mul = c.norm_topk ? (c.route_scale / (wsum + 1e-20f)) : c.route_scale;
            int32_t* dst_i = h_router_idx_ + (size_t)t * k;
            float* dst_w = h_router_w_ + (size_t)t * k;
            for (int j = 0; j < k; ++j) { dst_i[j] = oi[j]; dst_w[j] = ow[j] * mul; }
        }
    }
    if (opt_.capture_taps && l_dbg >= 0 && l_dbg < 3 && pos_ == 0) {
        auto& o = dbg_["layer" + std::to_string(l_dbg) + ".gate.idx_last"];
        o.resize((size_t)k);
        for (int j = 0; j < k; ++j) o[(size_t)j] = (float)h_router_idx_[(size_t)(S - 1) * k + j];
    }

    // Shared expert runs on CCS immediately -> overlaps with CPU grouping + BCS + NVMe inside ensure_resident()!
    // Tiled in strips of 512 rows when S > 512 (keeps moe_sg/su/sh <= 15 MiB even at 8K-32K prefill!).
    void* xq = nullptr;
    void* xs = nullptr;
    const bool shared_fp8 = (y.sw1.kind == DsLin::Kind::Fp8 && y.sw3.kind == DsLin::Kind::Fp8);
    if (shared_fp8 || (!is_layer_exl3 && !is_layer_x3)) {
        xq = buf("moe_xq", (size_t)S * H);
        xs = buf("moe_xs", (size_t)S * H / 32);
        act_quant(const_cast<void*>(x), xq, xs, S, H);
    }
    void* ys = buf("moe_ys", (size_t)S * H * 2);
    {
        constexpr int kSharedTile = 512;
        const int stile = std::min(S, kSharedTile);
        void* g = buf("moe_sg", (size_t)stile * I * 2);
        void* u = buf("moe_su", (size_t)stile * I * 2);
        void* hsh = buf("moe_sh", (size_t)stile * I * 2);
        void* none = nullptr;
        for (int s0 = 0; s0 < S; s0 += stile) {
            const int ss = std::min(stile, S - s0);
            const void* x_s = (const uint8_t*)x + (size_t)s0 * (size_t)H * 2;
            void* ys_s = (uint8_t*)ys + (size_t)s0 * (size_t)H * 2;
            if (shared_fp8) {
                fp8_linear((const uint8_t*)xq + (size_t)s0 * H, (const uint8_t*)xs + (size_t)s0 * H / 32, y.sw1.fp8, g, ss, H, 0, I);
                fp8_linear((const uint8_t*)xq + (size_t)s0 * H, (const uint8_t*)xs + (size_t)s0 * H / 32, y.sw3.fp8, u, ss, H, 0, I);
            } else {
                ds_linear_bf16in(x_s, y.sw1, g, ss);
                ds_linear_bf16in(x_s, y.sw3, u, ss);
            }
            rt_->launch(K("dsv41_swiglu"), (uint32_t)((I + 15) / 16), (uint32_t)ss, 1, 16, 1, 1, g, u, none, hsh, I, c.swiglu_limit, 0);
            ds_linear_bf16in(hsh, y.sw2, ys_s, ss);
        }
    }

    // Zero-alloc flat counting-sort grouping by ascending expert ID (tokens ascending within each expert)
    moe_cnt_.assign((size_t)E, 0);
    for (int f = 0; f < P; ++f) {
        const int e = h_router_idx_[f];
        if (e < 0 || e >= E) throw std::runtime_error("deepseek_v41: router produced an invalid expert id");
        ++moe_cnt_[(size_t)e];
    }
    moe_off_.resize((size_t)E + 1);
    moe_cur_.resize((size_t)E);
    int run_off = 0;
    for (int e = 0; e < E; ++e) {
        moe_off_[(size_t)e] = run_off;
        moe_cur_[(size_t)e] = run_off;
        run_off += moe_cnt_[(size_t)e];
    }
    moe_off_[(size_t)E] = run_off;
    if ((int)moe_flat_.size() < P) moe_flat_.resize((size_t)P);
    for (int f = 0; f < P; ++f) {
        const int e = h_router_idx_[f];
        moe_flat_[(size_t)(moe_cur_[(size_t)e]++)] = f;
    }

    std::vector<int> experts, first;
    experts.reserve((size_t)std::min(E, P));
    first.reserve((size_t)std::min(E, P) + 1);
    if (!is_layer_exl3) moe_ord_pos_.assign((size_t)S, 0);
    int n_pairs = 0;
    int max_ne = 0;
    for (int e = 0; e < E; ++e) {
        const int ne = moe_cnt_[(size_t)e];
        if (ne == 0) continue;
        experts.push_back(e);
        first.push_back(n_pairs);
        max_ne = std::max(max_ne, ne);
        const int a = moe_off_[(size_t)e], b = a + ne;
        for (int p = a; p < b; ++p) {
            const int f = moe_flat_[(size_t)p];
            const int tok = f / k;
            h_moe_tok_[n_pairs] = tok;
            h_moe_pid_[n_pairs] = n_pairs;
            h_moe_pw_[n_pairs] = h_router_w_[f];
            if (!is_layer_exl3) {
                // Ascending expert traversal automatically builds each token's combine order with zero sorting!
                h_moe_ord_[(size_t)tok * k + (moe_ord_pos_[(size_t)tok]++)] = n_pairs;
            }
            ++n_pairs;
        }
    }
    first.push_back(P);

    void* d_tok = (!is_layer_exl3 || S > 1) ? buf("moe_tok", (size_t)P * 4) : nullptr;
    void* d_pid = !is_layer_exl3 ? buf("moe_pid", (size_t)P * 4) : nullptr;
    void* d_pw = buf("moe_pw", (size_t)P * 4);
    void* d_ord = !is_layer_exl3 ? buf("moe_ord", (size_t)P * 4) : nullptr;
    // Persistent pinned host buffers -> safe async H2D without rt_->sync(), overlapping shared_expert & NVMe!
    if (d_tok) rt_->h2d(d_tok, h_moe_tok_, (size_t)P * 4);
    if (d_pid) rt_->h2d(d_pid, h_moe_pid_, (size_t)P * 4);
    rt_->h2d(d_pw, h_moe_pw_, (size_t)P * 4);
    if (d_ord) rt_->h2d(d_ord, h_moe_ord_, (size_t)P * 4);

    const int wave_max = ep.vram_idx
        ? ((ep.fmt == Layer::ExpertFmt::Exl3 || ep.host_slots == 0) ? ep.vram_slots : std::min(ep.vram_slots, ep.host_slots))
        : (int)experts.size();
    std::vector<int> slots;

    if (is_layer_exl3) {
        // Bounded per-expert scratch + in-order FP32 accumulator (cuts 4K MoE scratch from 810 MiB -> ~90 MiB,
        // 8K from 1.62 GiB -> ~175 MiB, while preserving bit-exact ascending-expert FP32 summation order!).
        constexpr int kExpertRowTile = 512;
        const int tile_cap = std::max(1, std::min(max_ne, kExpertRowTile));
        void* moe_acc = buf("moe_acc", (size_t)S * (size_t)H * 4);
        rt_->memset_zero(moe_acc, (size_t)S * (size_t)H * 4);
        void* d_x_gather = (S > 1 && max_ne > 1) ? buf("moe_exl3_x", (size_t)tile_cap * (size_t)H * 2) : nullptr;
        void* gp_e = buf("moe_gp_e", (size_t)tile_cap * (size_t)I * 2);
        void* up_e = buf("moe_up_e", (size_t)tile_cap * (size_t)I * 2);
        void* hp_e = buf("moe_hp_e", (size_t)tile_cap * (size_t)I * 2);
        void* yp_e = buf("moe_yp_e", (size_t)tile_cap * (size_t)H * 2);
        ze_kernel_handle_t k_swiglu = K("dsv41_swiglu");
        ze_kernel_handle_t k_accum = K("dsv41_moe_accum_bf16");
        ze_kernel_handle_t k_gather = K("dsv41_gather_rows_bf16");
        const int single_tok = (S == 1) ? 1 : 0;

        for (size_t w0 = 0; w0 < experts.size(); w0 += (size_t)wave_max) {
            const size_t w1 = std::min(experts.size(), w0 + (size_t)wave_max);
            std::vector<int> wave(experts.begin() + (long)w0, experts.begin() + (long)w1);
            ensure_resident(y, wave, slots, phase, /*sync_wave=*/w0 > 0);
            ++tc_.waves;
            for (size_t i = 0; i < wave.size(); ++i) {
                const int e = wave[i];
                const int a = first[w0 + i], b = first[w0 + i + 1], ne = b - a;
                const auto& em = y.exl3_meta[(size_t)e];
                uint8_t* base = (uint8_t*)ep.slab + (size_t)slots[i] * ep.slot_bytes;
                for (int t0 = 0; t0 < ne; t0 += tile_cap) {
                    const int nt = std::min(tile_cap, ne - t0);
                    const int pa_t = a + t0;
                    const void* x_in = x;
                    if (S > 1) {
                        if (nt == 1) {
                            x_in = (const uint8_t*)x + (size_t)h_moe_tok_[pa_t] * (size_t)H * 2;
                        } else {
                            rt_->launch(k_gather, (uint32_t)((H + 255) / 256), (uint32_t)nt, 1u, 256u, 1u, 1u,
                                        x, (uint8_t*)d_tok + (size_t)pa_t * 4, d_x_gather, nt, H);
                            x_in = d_x_gather;
                        }
                    }
                    exl3_linear_raw(x_in, base + em.off[0], base + em.off[1], base + em.off[2], gp_e, nt, I, H, em.bits2[0], false);
                    exl3_linear_raw(x_in, base + em.off[3], base + em.off[4], base + em.off[5], up_e, nt, I, H, em.bits2[1], false);
                    rt_->launch(k_swiglu, (uint32_t)((I + 15) / 16), (uint32_t)nt, 1u, 16u, 1u, 1u,
                                gp_e, up_e, (uint8_t*)d_pw + (size_t)pa_t * 4, hp_e, I, c.swiglu_limit, 1);
                    exl3_linear_raw(hp_e, base + em.off[6], base + em.off[7], base + em.off[8], yp_e, nt, H, I, em.bits2[2], false);
                    void* tok_ptr = single_tok ? d_pw : (void*)((uint8_t*)d_tok + (size_t)pa_t * 4);
                    rt_->launch(k_accum, (uint32_t)((H + 15) / 16), (uint32_t)nt, 1u, 16u, 1u, 1u,
                                yp_e, tok_ptr, moe_acc, nt, H, single_tok);
                }
            }
        }
        rt_->launch(K("dsv41_moe_finish_bf16"), (uint32_t)((H + 15) / 16), (uint32_t)S, 1u, 16u, 1u, 1u,
                    moe_acc, ys, out, S, H);
        return;
    }

    // Non-EXL3 (FP4 / XeBit3)
    void* gp = buf("moe_gp", (size_t)P * I * 2);
    void* up = buf("moe_up", (size_t)P * I * 2);
    void* hp = buf("moe_hp", (size_t)P * I * 2);
    void* hq = buf("moe_hq", (size_t)P * I);
    void* hsc = buf("moe_hs", (size_t)P * I / 32);
    void* yp = buf("moe_yp", (size_t)P * H * 2);
    void* xr = nullptr;
    void* hr = nullptr;
    if (is_layer_x3) {
        void* xd = buf("moe_xd", (size_t)S * H * 2);
        rt_->d2d(xd, x, (size_t)S * H * 2);
        act_qdq(xd, S, H);
        xr = buf("moe_xr", (size_t)S * H * 4);
        rt_->launch(K("dsv41_hadamard128"), (uint32_t)(H / 128), (uint32_t)S, 1, 16, 1, 1, xd, signs_H_, xr, H, H);
        hr = buf("moe_hr", (size_t)P * I * 4);
    }
    auto off = [&](int part) { return (uint64_t)ep.part_off[(size_t)part]; };
    const int has_bc = x3_bc_ ? 1 : 0;
    std::vector<int32_t> tiles;
    for (size_t w0 = 0; w0 < experts.size(); w0 += (size_t)wave_max) {
        const size_t w1 = std::min(experts.size(), w0 + (size_t)wave_max);
        std::vector<int> wave(experts.begin() + (long)w0, experts.begin() + (long)w1);
        ensure_resident(y, wave, slots, phase, /*sync_wave=*/w0 > 0);
        ++tc_.waves;
        const int pa = first[w0], pb = first[w1], np = pb - pa;
        const uint64_t sb = ep.slot_bytes;
        void* hpa = (uint8_t*)hp + (size_t)pa * I * 2;
        tiles.clear();
        for (size_t i = 0; i < wave.size(); ++i) {
            const int a = first[w0 + i], b = first[w0 + i + 1];
            for (int p = a; p < b; p += 8) { tiles.push_back(slots[i]); tiles.push_back(p); tiles.push_back(std::min(8, b - p)); }
        }
        const int nt = (int)tiles.size() / 3;
        void* d_tiles = buf("moe_tiles", tiles.size() * 4);
        rt_->h2d(d_tiles, tiles.data(), tiles.size() * 4);
        rt_->sync();
        if (!is_layer_x3) {
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)I, (uint32_t)nt, 1, 16, 1, 1, xq, xs, ep.slab, d_tiles, d_tok, gp, I, H, sb, off(0), off(1));
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)I, (uint32_t)nt, 1, 16, 1, 1, xq, xs, ep.slab, d_tiles, d_tok, up, I, H, sb, off(2), off(3));
        } else {
            const uint32_t gx = (uint32_t)((I + 15) / 16);
            rt_->launch(K("dsv41_moe_x3_linear"), gx, (uint32_t)nt, 1, 16, 1, 1, xr, ep.slab, d_tiles, d_tok, gp, I, H, sb, off(0), off(1), off(2), off(3), has_bc);
            rt_->launch(K("dsv41_moe_x3_linear"), gx, (uint32_t)nt, 1, 16, 1, 1, xr, ep.slab, d_tiles, d_tok, up, I, H, sb, off(4), off(5), off(6), off(7), has_bc);
        }
        rt_->launch(K("dsv41_swiglu"), (uint32_t)((I + 15) / 16), (uint32_t)np, 1, 16, 1, 1, (uint8_t*)gp + (size_t)pa * I * 2,
                   (uint8_t*)up + (size_t)pa * I * 2, (uint8_t*)d_pw + (size_t)pa * 4, hpa, I, c.swiglu_limit, 1);
        if (!is_layer_x3) {
            act_quant(hpa, (uint8_t*)hq + (size_t)pa * I, (uint8_t*)hsc + (size_t)pa * I / 32, np, I);
            rt_->launch(K("dsv41_moe_fp4_linear"), (uint32_t)H, (uint32_t)nt, 1, 16, 1, 1, hq, hsc, ep.slab, d_tiles, d_pid, yp, H, I, sb, off(4), off(5));
        } else {
            act_qdq(hpa, np, I);
            rt_->launch(K("dsv41_hadamard128"), (uint32_t)(I / 128), (uint32_t)np, 1, 16, 1, 1, hpa, signs_I_, (uint8_t*)hr + (size_t)pa * I * 4, I, I);
            rt_->launch(K("dsv41_moe_x3_linear"), (uint32_t)((H + 15) / 16), (uint32_t)nt, 1, 16, 1, 1, hr, ep.slab, d_tiles, d_pid, yp, H, I, sb,
                        off(8), off(9), off(10), off(11), has_bc);
        }
    }
    rt_->launch(K("dsv41_moe_combine"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, yp, d_ord, ys, out, H, k);
}

// ------------------------------------------------------------------------------------------------------------
// Engram (Engram.forward): rows from the host store -> dequant -> FP8 wkv -> gate + injection into the 4 copies
// ------------------------------------------------------------------------------------------------------------
// Fetch Engram rows of engram layer li (FP8 or LM4) and decode them on the GPU to bf16 [rows.size(), 256].
void* DeepseekV41Model::engram_rows(int li, const std::vector<int64_t>& r) {
    const auto& tab = estore_->table(li);
    std::vector<uint8_t> codes(r.size() * (size_t)tab.payload), scales(r.size() * DsEngramStore::kScaleBytes);
    estore_->fetch(li, r.data(), r.size(), codes.data(), scales.data());
    void* dc = buf("eg_codes", codes.size());
    void* ds = buf("eg_scales", scales.size());
    rt_->h2d(dc, codes.data(), codes.size());
    rt_->h2d(ds, scales.data(), scales.size());
    rt_->sync();
    const int n = (int)(r.size() * 256);
    void* e_in = buf("eg_in", (size_t)n * 2);
    if (tab.fmt == DsEngramFormat::Lm4)
        rt_->launch(K("dsv41_engram_dequant_lm4"), (uint32_t)((n + 15) / 16), 1, 1, 16, 1, 1, dc, ds, e_cent_[(size_t)li], e_in, n);
    else
        rt_->launch(K("dsv41_engram_dequant"), (uint32_t)((n + 15) / 16), 1, 1, 16, 1, 1, dc, ds, e_in, n);
    return e_in;
}

std::vector<float> DeepseekV41Model::debug_engram_rows(int li, const std::vector<int64_t>& rows) {
    void* e = engram_rows(li, rows);
    dbg_row("dbg.engram", e, 0, (int)rows.size() * 256);
    return dbg_.at("dbg.engram");
}

void DeepseekV41Model::engram(int li, void* h, int S, const std::vector<int64_t>& rows) {
    const auto& c = cfg_;
    const int l = c.engram_layers[(size_t)li];
    Layer& y = L_[(size_t)l];
    const int nL = (int)c.engram_layers.size(), C = ehash_.cols();
    const float inv_sqrt_dim = (float)std::pow((double)c.H, -0.5);
    void* none = nullptr;
    // Tile in strips of 512 tokens so eg_in + eg_kv stay <= 31 MiB even on 8K-32K prefills!
    constexpr int kEngramTile = 512;
    const int etile = std::min(S, kEngramTile);
    std::vector<int64_t> r;
    r.reserve((size_t)etile * (size_t)C);
    for (int s0 = 0; s0 < S; s0 += etile) {
        const int ss = std::min(etile, S - s0);
        r.resize((size_t)ss * (size_t)C);
        for (int t = 0; t < ss; ++t)
            for (int j = 0; j < C; ++j) r[(size_t)t * C + j] = rows[((size_t)(s0 + t) * nL + li) * C + j];
        void* e_in = engram_rows(li, r);
        void* kv = buf("eg_kv", (size_t)ss * y.e_wkv.N * 2);
        ds_linear_bf16in(e_in, y.e_wkv, kv, ss);
        void* h_s = (uint8_t*)h + (size_t)s0 * (size_t)(c.hc * c.H) * 2;
        rt_->launch(K("dsv41_engram_inject"), (uint32_t)c.hc, (uint32_t)ss, 1, 256, 1, 1, h_s, kv, y.e_wqk, c.H, c.norm_eps, inv_sqrt_dim, 0, none);
    }
}

// ------------------------------------------------------------------------------------------------------------
// forward + multi-token verify + lossless rollback + native DSpark (mtp.0..2)
// ------------------------------------------------------------------------------------------------------------
void DeepseekV41Model::reset() {
    pos_ = 0;
    last_verify_start_pos_ = -1;
    last_verify_len_ = 0;
    dspark_.main_hidden_rows = 0;
    dspark_.main_hidden_pos0 = 0;
    ehash_.history.clear();
    sh_ = SharedAttn{};
    exported_.clear();
}

int DeepseekV41Model::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits, bool all_logits) {
    if (lb_ != 0 || le_ != cfg_.n_layers) throw std::runtime_error("deepseek_v41: forward() needs every layer; use a pipeline for stages");
    return forward_stage(tokens, start_pos, nullptr, logits, all_logits);
}

// Shared attention state for the next stage. Persistent caches (compressed KV, index keys) go incrementally: only the
// rows not sent before for that owner layer. Per-call state (top-k indices, candidate mask) goes whole.
void DeepseekV41Model::export_shared(DsStageState& io, int S) {
    const int end = io.start_pos + S;
    // key = owner * 2 + kind: one layer can own both a compressed-KV cache (kind 0) and an index-key cache (kind 1)
    auto rows = [&](int owner, int kind, int ratio, void* dev, int width, int& from, int& to, std::vector<uint16_t>& out) {
        from = to = 0;
        out.clear();
        if (owner < 0) return;
        to = end / ratio;
        auto it = exported_.find(owner * 2 + kind);
        from = it == exported_.end() ? 0 : std::min(it->second, to);
        if (to > from) {
            out.resize((size_t)(to - from) * width);
            rt_->d2h(out.data(), (uint8_t*)dev + (size_t)from * width * 2, out.size() * 2);
        }
        exported_[owner * 2 + kind] = to;
    };
    io.cmp_owner = sh_.cmp_owner;
    io.cmp_ratio = sh_.cmp_ratio;
    rows(sh_.cmp_owner, 0, sh_.cmp_ratio, sh_.cmp_kv, cfg_.head_dim, io.cmp_from, io.cmp_to, io.cmp_kv);
    io.idx_owner = sh_.idx_owner;
    io.idx_ratio = sh_.idx_ratio;
    rows(sh_.idx_owner, 1, sh_.idx_ratio, sh_.idx_k, cfg_.idx_dim, io.idx_from, io.idx_to, io.idx_k);
    io.nc = sh_.nc;
    io.topk.resize((size_t)S * sh_.nc);
    if (sh_.nc > 0) rt_->d2h(io.topk.data(), sh_.topk, io.topk.size() * 4);
    io.keep_tc = sh_.keep ? sh_.keep_tc : 0;
    io.keep_nb = sh_.keep ? sh_.keep_nb : 0;
    io.keep.resize((size_t)S * (size_t)io.keep_nb);
    if (io.keep_nb > 0) rt_->d2h(io.keep.data(), sh_.keep, io.keep.size());
    rt_->sync();
}

void DeepseekV41Model::import_shared(const DsStageState& io, int S) {
    const auto& c = cfg_;
    auto mirror = [&](int owner, int kind, int ratio, int width) -> void* {
        auto& m = mirror_[owner * 2 + kind];
        if (!m) {
            const size_t bytes = (size_t)(opt_.max_seq_len / ratio) * width * 2;
            m = dev_alloc(bytes, 256);
        }
        return m;
    };
    sh_ = SharedAttn{};
    void* cmp_m = nullptr;
    void* idx_m = nullptr;
    if (io.cmp_owner >= 0) {
        cmp_m = mirror(io.cmp_owner, 0, io.cmp_ratio, c.head_dim);
        sh_.cmp_kv = cmp_m;
        sh_.cmp_owner = io.cmp_owner;
        sh_.cmp_ratio = io.cmp_ratio;
    }
    if (io.idx_owner >= 0) {
        idx_m = mirror(io.idx_owner, 1, io.idx_ratio, c.idx_dim);
        sh_.idx_k = idx_m;
        sh_.idx_owner = io.idx_owner;
        sh_.idx_ratio = io.idx_ratio;
    }
    sh_.nc = io.nc;
    if (io.nc > 0) sh_.topk = buf("ix_topk", io.topk.size() * 4);
    if (io.keep_nb > 0) {
        sh_.keep = buf("ix_keep", io.keep.size());
        sh_.keep_tc = io.keep_tc;
        sh_.keep_nb = io.keep_nb;
    }
    const bool do_cmp = cmp_m && io.cmp_to > io.cmp_from;
    const bool do_idx = idx_m && io.idx_to > io.idx_from;
    const bool do_topk = io.nc > 0;
    const bool do_keep = io.keep_nb > 0;
    if (do_cmp)  rt_->h2d((uint8_t*)cmp_m + (size_t)io.cmp_from * c.head_dim * 2, io.cmp_kv.data(), io.cmp_kv.size() * 2);
    if (do_idx)  rt_->h2d((uint8_t*)idx_m + (size_t)io.idx_from * c.idx_dim * 2, io.idx_k.data(), io.idx_k.size() * 2);
    if (do_topk) rt_->h2d(sh_.topk, io.topk.data(), io.topk.size() * 4);
    if (do_keep) rt_->h2d(sh_.keep, io.keep.data(), io.keep.size());
    if (do_cmp || do_idx || do_topk || do_keep) rt_->sync();
    (void)S;
}

int DeepseekV41Model::forward_stage(const std::vector<int32_t>& tokens, int start_pos, DsStageState* io,
                                    std::vector<float>* logits, bool all_logits) {
    const int S = (int)tokens.size();
    const DsExecPhase phase = (start_pos == 0)
        ? DsExecPhase::Prefill
        : ((S == 1) ? DsExecPhase::Decode : ((S <= kMaxVerify) ? DsExecPhase::Verify : DsExecPhase::Prefill));
    const DsOutputMode out_mode = (all_logits && logits != nullptr) ? DsOutputMode::All : DsOutputMode::Last;
    return forward_stage_ex(tokens, start_pos, io, logits, phase, out_mode);
}

int DeepseekV41Model::forward_stage_ex(const std::vector<int32_t>& tokens, int start_pos, DsStageState* io,
                                       std::vector<float>* logits, DsExecPhase phase, DsOutputMode out_mode) {
    const auto& c = cfg_;
    const int S = (int)tokens.size(), H = c.H, hcH = c.hc * H;
    const bool first = lb_ == 0, last_stage = le_ == c.n_layers;
    if ((!first || !last_stage) && !io) throw std::runtime_error("deepseek_v41: a pipeline stage needs a stage state");
    if (S < 1) throw std::runtime_error("deepseek_v41: empty forward");
    if (start_pos == 0) reset();
    else if (start_pos != pos_) throw std::runtime_error("deepseek_v41: after the prefill every call must start at pos_");
    const bool for_verify = (phase == DsExecPhase::Verify);
    if (for_verify && (S > kMaxVerify || S > c.window)) {
        throw std::runtime_error("deepseek_v41: verify length " + std::to_string(S) +
                                 " exceeds min(kMaxVerify, sliding_window)");
    }
    if (start_pos + S > opt_.max_seq_len) throw std::runtime_error("deepseek_v41: context exceeds max_seq_len");
    for (int t : tokens) if (t < 0 || t >= c.vocab) throw std::runtime_error("deepseek_v41: token id out of range");

    void* d_ids = buf("ids", (size_t)S * 4);
    void* pm = buf("pm_a", (size_t)S * c.hc * 4);
    void* pm_next = buf("pm_b", (size_t)S * c.hc * 4);
    void* h = buf("h_a", (size_t)S * hcH * 2);
    void* h2 = buf("h_b", (size_t)S * hcH * 2);
    if (first) {
        rt_->h2d(d_ids, tokens.data(), (size_t)S * 4);
        // identity pre-mix (one-hot on copy 0)
        std::vector<float> pm0((size_t)S * c.hc, 0.0f);
        for (int t = 0; t < S; ++t) pm0[(size_t)t * c.hc] = 1.0f;
        rt_->h2d(pm, pm0.data(), pm0.size() * 4);
        rt_->sync();
    } else {
        if (io->start_pos != start_pos || (int)io->h.size() != S * hcH || (int)io->pm.size() != S * c.hc)
            throw std::runtime_error("deepseek_v41: stage state does not match this call");
        rt_->h2d(h, io->h.data(), io->h.size() * 2);
        rt_->h2d(pm, io->pm.data(), io->pm.size() * 4);
        import_shared(*io, S);
        rt_->sync();
    }
    // Canonical chronological window indices (oldest valid -> newest valid -> -1 padding) for ALL paths
    // (prefill, serial decode, multi-token verify -> guarantees identical online-softmax reduction grouping!).
    const int win = c.window;
    int nw;
    std::vector<int32_t> iw;
    if (start_pos == 0) {
        nw = std::min(S, win);
        iw.resize((size_t)S * nw);
        for (int t = 0; t < S; ++t)
            for (int j = 0; j < nw; ++j) {
                const int v = std::max(t - win + 1, 0) + j;
                iw[(size_t)t * nw + j] = v > t ? -1 : v;
            }
    } else if (S == 1) {
        nw = win;
        iw.assign((size_t)nw, -1);
        const int p0 = std::max(0, start_pos - win + 1);
        int col = 0;
        for (int p = p0; p <= start_pos; ++p, ++col) iw[(size_t)col] = p % win;
    } else {
        nw = win;
        iw.assign((size_t)S * nw, -1);
        for (int t = 0; t < S; ++t) {
            const int pos_t = start_pos + t;
            const int p0 = std::max(0, pos_t - win + 1);
            int col = 0;
            for (int p = p0; p <= pos_t; ++p, ++col) {
                iw[(size_t)t * nw + col] = (p < start_pos) ? (p % win) : (win + (p - start_pos));
            }
        }
    }
    void* d_iw = buf("idx_win", iw.size() * 4);
    rt_->h2d(d_iw, iw.data(), iw.size() * 4);
    rt_->sync();

    std::vector<int64_t> erows;
    if (estore_) ehash_.hash(tokens.data(), S, start_pos, erows);

    if (first) rt_->launch(K("dsv41_embed_expand"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, d_ids, embed_, h, H);
    void* pre_a = buf("pre_a", (size_t)S * 16), *post_a = buf("post_a", (size_t)S * 16), *comb_a = buf("comb_a", (size_t)S * 64);
    void* post_f = buf("post_f", (size_t)S * 16), *comb_f = buf("comb_f", (size_t)S * 64);
    void* xa = buf("x_a", (size_t)S * H * 2);
    void* xn = buf("x_n", (size_t)S * H * 2);
    void* sub = buf("x_sub", (size_t)S * H * 2);

    // Prepare DSpark target-layer hidden capture (only last min(S, win) rows needed during prefill/chunks!)
    const int n_targets = (int)c.dspark_target_layers.size();
    const bool want_taps = opt_.load_dspark && c.has_dspark_config() && n_targets > 0 && (dspark_.loaded || !last_stage);
    const int tap_tail = (phase == DsExecPhase::Prefill) ? std::min(S, win) : S;
    const int tap_row0 = S - tap_tail;
    void* d_mean_pm = nullptr;
    void* d_mean_tmp = nullptr;
    if (want_taps) {
        bool stage_has_target = false;
        for (int tl : c.dspark_target_layers) if (tl >= lb_ && tl < le_) stage_has_target = true;
        if (stage_has_target) {
            std::vector<float> qpm((size_t)tap_tail * c.hc, 1.0f / (float)c.hc);
            d_mean_pm = buf("ds_mean_pm", qpm.size() * 4);
            rt_->h2d(d_mean_pm, qpm.data(), qpm.size() * 4);
            rt_->sync();
            d_mean_tmp = buf("ds_mean_tmp", (size_t)tap_tail * H * 2);
        }
        if (last_stage && dspark_.loaded) {
            const size_t mh_bytes = (size_t)tap_tail * (size_t)(n_targets * H) * 2;
            dspark_.d_main_hidden = buf("ds_main_hidden", mh_bytes);
            dspark_.main_hidden_cap = mh_bytes;
            dspark_.main_hidden_rows = tap_tail;
            dspark_.main_hidden_pos0 = start_pos + tap_row0;
            // Fail-closed import of every DSpark target layer residing on earlier pipeline stages
            bool need_prior_tap = false;
            for (int tl : c.dspark_target_layers) if (tl < lb_) need_prior_tap = true;
            if (need_prior_tap) {
                if (first || !io || io->dspark_tail != tap_tail || (int)io->dspark_taps.size() != n_targets) {
                    throw std::runtime_error("Fail-closed: missing or mismatched DSpark stage taps from earlier stage");
                }
                for (int ti = 0; ti < n_targets; ++ti) {
                    if (c.dspark_target_layers[(size_t)ti] >= lb_) continue;
                    const size_t exp_elems = (size_t)tap_tail * (size_t)H;
                    if (io->dspark_taps[(size_t)ti].size() != exp_elems) {
                        throw std::runtime_error("Fail-closed: DSpark target tap " + std::to_string(ti) + " missing or truncated");
                    }
                    void* imp = buf("ds_tap_imp", exp_elems * 2);
                    rt_->h2d(imp, io->dspark_taps[(size_t)ti].data(), exp_elems * 2);
                    rt_->sync();
                    rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((H + 255) / 256), (uint32_t)tap_tail, 1u, 256u, 1u, 1u,
                                imp, dspark_.d_main_hidden, tap_tail, H, 0, n_targets * H, ti * H, H);
                }
            }
        } else if (!last_stage && io && first) {
            io->dspark_tail = tap_tail;
            io->dspark_taps.assign((size_t)n_targets, {});
        }
    }

    std::vector<uint16_t> tap((size_t)hcH);
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        const bool dbg_full = opt_.capture_taps && start_pos == 0 && l == 1;
        if (dbg_full && y.engram >= 0) dbg_row("layer1.engram.in_full", h, 0, S * hcH);
        if (y.engram >= 0) engram(y.engram, h, S, erows);
        if (dbg_full && y.engram >= 0) dbg_row("layer1.engram.out_full", h, 0, S * hcH);
        if (want_taps) {
            for (int ti = 0; ti < n_targets; ++ti) {
                if (c.dspark_target_layers[(size_t)ti] != l) continue;
                rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)tap_tail, 1, 16, 1, 1,
                            (uint8_t*)h + (size_t)tap_row0 * hcH * 2, d_mean_pm, d_mean_tmp, H);
                if (last_stage && dspark_.loaded) {
                    rt_->launch(K("dsv41_slice_copy_bf16"), (uint32_t)((H + 255) / 256), (uint32_t)tap_tail, 1u, 256u, 1u, 1u,
                                d_mean_tmp, dspark_.d_main_hidden, tap_tail, H, 0, n_targets * H, ti * H, H);
                } else if (!last_stage && io) {
                    io->dspark_tail = tap_tail;
                    if ((int)io->dspark_taps.size() != n_targets) io->dspark_taps.resize((size_t)n_targets);
                    io->dspark_taps[(size_t)ti].resize((size_t)tap_tail * H);
                    rt_->d2h(io->dspark_taps[(size_t)ti].data(), d_mean_tmp, (size_t)tap_tail * H * 2);
                    rt_->sync();
                }
            }
        }
        // attention sub-block
        rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)S, 1, 1, 256, 1, 1, h, y.hc_attn_fn, y.hc_attn_scale, y.hc_attn_base,
                   pre_a, post_a, comb_a, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, h, pm, xa, H);
        rmsnorm(xa, y.attn_norm, xn, S, H);
        const bool dbg = opt_.capture_taps && start_pos == 0 && l < 3;
        const std::string lk = "layer" + std::to_string(l);
        if (dbg) { dbg_row(lk + ".attn.in_last", xn, S - 1, H); dbg_row(lk + ".attn.in_full", xn, 0, S * H); }
        attention(l, xn, sub, S, start_pos, d_iw, nw, for_verify);
        if (dbg) dbg_row(lk + ".attn.out_last", sub, S - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".attn.out_full", sub, 0, S * H);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, sub, h, post_a, comb_a, h2, H);
        std::swap(h, h2);
        // FFN sub-block
        rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)S, 1, 1, 256, 1, 1, h, y.hc_ffn_fn, y.hc_ffn_scale, y.hc_ffn_base,
                   pm_next, post_f, comb_f, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, h, pre_a, xa, H);
        rmsnorm(xa, y.ffn_norm, xn, S, H);
        if (dbg) dbg_row(lk + ".ffn.in_last", xn, S - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".ffn.in_full", xn, 0, S * H);
        moe(y, l, xn, sub, S, phase);
        if (dbg) dbg_row(lk + ".ffn.out_last", sub, S - 1, H);
        if (dbg && l == 1) dbg_row(lk + ".ffn.out_full", sub, 0, S * H);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)S, 1, 16, 1, 1, sub, h, post_f, comb_f, h2, H);
        std::swap(h, h2);
        std::swap(pm, pm_next);
        if (opt_.capture_taps && start_pos == 0 && l <= 1) dbg_row("layer" + std::to_string(l) + ".out_full", h, 0, S * hcH);
        if (opt_.capture_taps) {
            rt_->d2h(tap.data(), (uint8_t*)h + (size_t)(S - 1) * hcH * 2, (size_t)hcH * 2);
            rt_->sync();
            auto& o = taps_[(size_t)l];
            o.resize((size_t)hcH);
            for (int i = 0; i < hcH; ++i) {
                const uint32_t u = (uint32_t)tap[(size_t)i] << 16;
                std::memcpy(&o[(size_t)i], &u, 4);
            }
        }
    }
    if (!last_stage) {
        io->start_pos = start_pos;
        io->h.resize((size_t)S * hcH);
        io->pm.resize((size_t)S * c.hc);
        rt_->d2h(io->h.data(), h, io->h.size() * 2);
        rt_->d2h(io->pm.data(), pm, io->pm.size() * 4);
        export_shared(*io, S);
        if (for_verify) {
            last_verify_start_pos_ = start_pos;
            last_verify_len_ = S;
        } else {
            last_verify_start_pos_ = -1;
            last_verify_len_ = 0;
        }
        pos_ = start_pos + S;
        return -1;
    }
    if (out_mode == DsOutputMode::None) {
        // Intermediate prefill chunk: skip final collapse, RMSNorm, 1.23 GiB LM head, and argmax completely!
        last_verify_start_pos_ = -1;
        last_verify_len_ = 0;
        pos_ = start_pos + S;
        return -1;
    }
    // collapse either all S positions (verify) or the last position, final norm, fp32 head
    const int n_out = (out_mode == DsOutputMode::All && logits != nullptr) ? S : 1;
    const int out_row0 = S - n_out;
    void* last = buf("last", (size_t)n_out * H * 2);
    void* lastn = buf("lastn", (size_t)n_out * H * 2);
    rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)n_out, 1, 16, 1, 1,
                (uint8_t*)h + (size_t)out_row0 * hcH * 2,
                (uint8_t*)pm + (size_t)out_row0 * c.hc * 4, last, H);
    rmsnorm(last, final_norm_, lastn, n_out, H);
    void* lg = buf("logits", (size_t)n_out * c.vocab * 4);
    if (head_exl3_.w_pack != nullptr) {
        exl3_linear_raw(lastn, head_exl3_.w_pack, head_exl3_.suh, head_exl3_.svh, lg, n_out, c.vocab, H, head_exl3_.bits2, true);
    } else {
        bf16_linear(lastn, head_, lg, n_out, c.vocab, H, true);
    }
    void* d_tok = buf("argmax", 4);
    rt_->launch(K("dsv41_argmax"), 1, 1, 1, 256, 1, 1,
                (uint8_t*)lg + (size_t)(n_out - 1) * c.vocab * 4, d_tok, c.vocab);
    int32_t tok = 0;
    rt_->d2h(&tok, d_tok, 4);
    if (logits) {
        logits->resize((size_t)n_out * c.vocab);
        rt_->d2h(logits->data(), lg, (size_t)n_out * c.vocab * 4);
    }
    rt_->sync();
    if (for_verify) {
        last_verify_start_pos_ = start_pos;
        last_verify_len_ = S;
    } else {
        last_verify_start_pos_ = -1;
        last_verify_len_ = 0;
    }
    pos_ = start_pos + S;
    return tok;
}

void DeepseekV41Model::rollback(int keep_pos) {
    if (keep_pos == pos_) return;
    if (last_verify_start_pos_ < 0 || keep_pos < last_verify_start_pos_ || keep_pos > last_verify_start_pos_ + last_verify_len_) {
        throw std::runtime_error("deepseek_v41: invalid rollback keep_pos=" + std::to_string(keep_pos));
    }
    const auto& c = cfg_;
    const int win = c.window, hd = c.head_dim;
    const int sp = last_verify_start_pos_, S = last_verify_len_;
    for (int l = lb_; l < le_; ++l) {
        Layer& y = L_[(size_t)l];
        for (int p = keep_pos; p < sp + S; ++p) {
            const int slot = p % win;
            const int run = std::min(sp + S - p, win - slot);
            const int off_b = p - sp;
            rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2,
                     (uint8_t*)y.win_kv_bak + (size_t)off_b * hd * 2, (size_t)run * hd * 2);
            p += run - 1;
        }
        if (y.kv_src && y.ratio > 1) {
            const int r = y.ratio;
            const int rem_keep = keep_pos % r;
            const int base_p = keep_pos - rem_keep;
            for (int j = 0; j < rem_keep; ++j) {
                const int p = base_p + j;
                if (p < sp) {
                    const int bslot = p % r;
                    rt_->d2d((uint8_t*)y.c_state_kv + (size_t)j * hd * 4,
                             (uint8_t*)y.c_state_kv_bak + (size_t)bslot * hd * 4, (size_t)hd * 4);
                    rt_->d2d((uint8_t*)y.c_state_sc + (size_t)j * hd * 4,
                             (uint8_t*)y.c_state_sc_bak + (size_t)bslot * hd * 4, (size_t)hd * 4);
                } else {
                    const int vrow = p - sp;
                    rt_->d2d((uint8_t*)y.c_state_kv + (size_t)j * hd * 4,
                             (uint8_t*)y.c_verify_kv + (size_t)vrow * hd * 4, (size_t)hd * 4);
                    rt_->d2d((uint8_t*)y.c_state_sc + (size_t)j * hd * 4,
                             (uint8_t*)y.c_verify_sc + (size_t)vrow * hd * 4, (size_t)hd * 4);
                }
            }
        }
    }
    for (auto& kv : exported_) {
        const int owner = kv.first / 2;
        const int r = (owner >= 0 && owner < c.n_layers && c.compress_ratios[(size_t)owner] > 0)
            ? c.compress_ratios[(size_t)owner] : 1;
        kv.second = std::min(kv.second, keep_pos / r);
    }
    if ((int)ehash_.history.size() > keep_pos) ehash_.history.resize((size_t)keep_pos);
    pos_ = keep_pos;
    last_verify_start_pos_ = -1;
    last_verify_len_ = 0;
}

static void read_tensor_row_bf16(const TensorView* tv, int row, int cols, uint16_t* dst) {
    const uint8_t* src = tv->data + (size_t)row * (size_t)cols * 2;
    if (tv->dtype == "BF16") {
        std::memcpy(dst, src, (size_t)cols * 2);
    } else {
        const auto* f16 = reinterpret_cast<const uint16_t*>(src);
        for (int i = 0; i < cols; ++i) dst[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(f16[i]));
    }
}

void DeepseekV41Model::dspark_seed_prefill(int prompt_len) {
    if (!dspark_.loaded) return;
    const auto& c = cfg_;
    const int H = c.H, hd = c.head_dim, win = c.window;
    const int n_rows = dspark_.main_hidden_rows;
    const int pos0 = dspark_.main_hidden_pos0;
    if (n_rows <= 0 || pos0 + n_rows != prompt_len) {
        throw std::runtime_error("deepseek_v41: dspark_seed_prefill called without matching prefill main_hidden");
    }
    void* mx_raw = buf("ds_mx_raw", (size_t)n_rows * H * 2);
    void* mx = buf("ds_mx", (size_t)n_rows * H * 2);
    ds_linear_bf16in(dspark_.d_main_hidden, dspark_.main_proj, mx_raw, n_rows);
    rmsnorm(mx_raw, dspark_.main_norm, mx, n_rows, H);
    void* kvr = buf("at_kvr", (size_t)n_rows * hd * 2);
    void* kv = buf("at_kv", (size_t)n_rows * hd * 2);
    for (int m = 0; m < c.dspark_n_layers; ++m) {
        Layer& y = dspark_.layers[(size_t)m];
        ds_linear_bf16in(mx, y.wkv, kvr, n_rows);
        rmsnorm(kvr, y.kv_norm, kv, n_rows, hd);
        rope(kv, rope_main_, n_rows, hd, 1, pos0, 1, false);
        act_qdq(kv, n_rows, hd);
        for (int j = 0; j < n_rows; ++j) {
            const int p = pos0 + j;
            const int slot = p % win;
            const int run = std::min(n_rows - j, win - slot);
            rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2,
                     (uint8_t*)kv + (size_t)j * hd * 2, (size_t)run * hd * 2);
            j += run - 1;
        }
    }
    rt_->sync();
}

void DeepseekV41Model::dspark_propose(int next_tok, int n_acc, int acc_start_pos, int draft_k,
                                      const SamplingParams& sp, Sampler& sampler, bool greedy,
                                      std::vector<int>& out_drafts,
                                      std::vector<std::vector<int>>& out_q_ids,
                                      std::vector<std::vector<float>>& out_q_probs) {
    if (!dspark_.loaded) throw std::runtime_error("deepseek_v41: dspark_propose called without loaded DSpark weights");
    const auto& c = cfg_;
    const int B = c.dspark_block_size;
    const int K_out = std::max(1, std::min(draft_k, B));
    const int H = c.H, hcH = c.hc * H, hd = c.head_dim, win = c.window, V = c.vocab, mr = c.dspark_markov_rank;
    const int pos_next = acc_start_pos + n_acc;
    if (pos_next + B > opt_.max_seq_len) {
        out_drafts.clear();
        out_q_ids.clear();
        out_q_probs.clear();
        return;
    }

    // 1. Update each MTP layer's win_kv with all n_acc newly accepted backbone hidden states (n_acc == 0 right after prefill)
    if (n_acc > 0) {
        if (n_acc > dspark_.main_hidden_rows || acc_start_pos != dspark_.main_hidden_pos0) {
            throw std::runtime_error("deepseek_v41: dspark_propose main_hidden mismatch");
        }
        void* mx_raw = buf("ds_mx_raw", (size_t)n_acc * H * 2);
        void* mx = buf("ds_mx", (size_t)n_acc * H * 2);
        ds_linear_bf16in(dspark_.d_main_hidden, dspark_.main_proj, mx_raw, n_acc);
        rmsnorm(mx_raw, dspark_.main_norm, mx, n_acc, H);
        void* kvr = buf("at_kvr", (size_t)n_acc * hd * 2);
        void* kv = buf("at_kv", (size_t)n_acc * hd * 2);
        for (int m = 0; m < c.dspark_n_layers; ++m) {
            Layer& y = dspark_.layers[(size_t)m];
            ds_linear_bf16in(mx, y.wkv, kvr, n_acc);
            rmsnorm(kvr, y.kv_norm, kv, n_acc, hd);
            rope(kv, rope_main_, n_acc, hd, 1, acc_start_pos, 1, false);
            act_qdq(kv, n_acc, hd);
            for (int j = 0; j < n_acc; ++j) {
                const int p = acc_start_pos + j;
                const int slot = p % win;
                const int run = std::min(n_acc - j, win - slot);
                rt_->d2d((uint8_t*)y.win_kv + (size_t)slot * hd * 2,
                         (uint8_t*)kv + (size_t)j * hd * 2, (size_t)run * hd * 2);
                j += run - 1;
            }
        }
    }

    // 2. Embed draft block [next_tok, noise, noise, ...] directly using cached noise row + next_tok mmap
    std::vector<uint16_t> h_host((size_t)B * hcH);
    std::vector<uint16_t> row_tmp((size_t)H);
    read_tensor_row_bf16(dspark_.embed_tv, next_tok, H, row_tmp.data());
    for (int t = 0; t < B; ++t) {
        const uint16_t* src_row = (t == 0) ? row_tmp.data() : dspark_.noise_row_bf16.data();
        for (int r = 0; r < c.hc; ++r) {
            std::memcpy(h_host.data() + ((size_t)t * c.hc + r) * H, src_row, (size_t)H * 2);
        }
    }
    void* h = buf("ds_h_a", (size_t)B * hcH * 2);
    void* h2 = buf("ds_h_b", (size_t)B * hcH * 2);
    void* pm = buf("ds_pm_a", (size_t)B * c.hc * 4);
    void* pm_next = buf("ds_pm_b", (size_t)B * c.hc * 4);
    std::vector<float> pm0((size_t)B * c.hc, 0.0f);
    for (int t = 0; t < B; ++t) pm0[(size_t)t * c.hc] = 1.0f;
    // Non-causal DSpark attention indices: [0 .. min(win, pos_next) - 1, win .. win + B - 1]
    const int n_win = std::min(win, pos_next);
    const int nw = n_win + B;
    std::vector<int32_t> iw((size_t)B * nw);
    for (int t = 0; t < B; ++t) {
        int col = 0;
        for (int j = 0; j < n_win; ++j) iw[(size_t)t * nw + col++] = j;
        for (int j = 0; j < B; ++j) iw[(size_t)t * nw + col++] = win + j;
    }
    void* d_iw = buf("ds_idx_win", iw.size() * 4);
    rt_->h2d(h, h_host.data(), h_host.size() * 2);
    rt_->h2d(pm, pm0.data(), pm0.size() * 4);
    rt_->h2d(d_iw, iw.data(), iw.size() * 4);
    rt_->sync();

    // 3. Run the 3 DSpark MTP transformer blocks
    void* pre_a = buf("pre_a", (size_t)B * 16), *post_a = buf("post_a", (size_t)B * 16), *comb_a = buf("comb_a", (size_t)B * 64);
    void* post_f = buf("post_f", (size_t)B * 16), *comb_f = buf("comb_f", (size_t)B * 64);
    void* xa = buf("x_a", (size_t)B * H * 2);
    void* xn = buf("x_n", (size_t)B * H * 2);
    void* sub = buf("x_sub", (size_t)B * H * 2);
    for (int m = 0; m < c.dspark_n_layers; ++m) {
        Layer& y = dspark_.layers[(size_t)m];
        rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)B, 1, 1, 256, 1, 1, h, y.hc_attn_fn, y.hc_attn_scale, y.hc_attn_base,
                   pre_a, post_a, comb_a, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, h, pm, xa, H);
        rmsnorm(xa, y.attn_norm, xn, B, H);
        dspark_attention(y, xn, sub, B, pos_next, d_iw, nw);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, sub, h, post_a, comb_a, h2, H);
        std::swap(h, h2);

        rt_->launch(K("dsv41_hc_mix_sinkhorn"), (uint32_t)B, 1, 1, 256, 1, 1, h, y.hc_ffn_fn, y.hc_ffn_scale, y.hc_ffn_base,
                   pm_next, post_f, comb_f, hcH, c.norm_eps, c.hc_eps, c.sinkhorn);
        rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, h, pre_a, xa, H);
        rmsnorm(xa, y.ffn_norm, xn, B, H);
        moe(y, -1, xn, sub, B, DsExecPhase::Draft);
        rt_->launch(K("dsv41_hc_post"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, sub, h, post_f, comb_f, h2, H);
        std::swap(h, h2);
        std::swap(pm, pm_next);
    }

    // 4. Collapse + out_norm + shared LM head for all B positions
    void* x_col = buf("ds_xcol", (size_t)B * H * 2);
    void* x_nrm = buf("ds_xnrm", (size_t)B * H * 2);
    rt_->launch(K("dsv41_hc_pre"), (uint32_t)(H / 16), (uint32_t)B, 1, 16, 1, 1, h, pm, x_col, H);
    rmsnorm(x_col, dspark_.out_norm, x_nrm, B, H);
    void* lg = buf("ds_logits", (size_t)B * V * 4);
    if (head_exl3_.w_pack != nullptr) {
        exl3_linear_raw(x_nrm, head_exl3_.w_pack, head_exl3_.suh, head_exl3_.svh, lg, B, V, H, head_exl3_.bits2, true);
    } else {
        bf16_linear(x_nrm, head_, lg, B, V, H, true);
    }
    std::vector<float> base_logits((size_t)B * V);
    std::vector<uint16_t> x_col_h;
    bool offloading = false;
    for (const auto& ep : expert_pools_) if (ep.vram_idx) offloading = true;
    float conf_thresh = offloading ? 0.35f : 0.0f;
    if (const char* ce = std::getenv("XE_DSPARK_CONF")) conf_thresh = std::strtof(ce, nullptr);
    const bool use_conf = conf_thresh > 0.0f && (int)dspark_.conf_w.size() == H + mr;
    if (use_conf) x_col_h.resize((size_t)B * H);
    rt_->d2h(base_logits.data(), lg, base_logits.size() * 4);
    if (use_conf) rt_->d2h(x_col_h.data(), x_col, x_col_h.size() * 2);
    rt_->sync();

    // 5. Sequential Markov head bias + confidence-gated adaptive draft length + lossless sampling
    //    In-order CCS requires only ONE sync per Markov step (down from 3 -> 10 syncs/step eliminated!).
    void* d_mk_emb = buf("ds_mk_emb", (size_t)mr * 2);
    void* d_mk_bias = buf("ds_mk_bias", (size_t)V * 4);
    std::vector<uint16_t> mk_emb_h((size_t)mr);
    std::vector<float> mk_bias_h((size_t)V);
    out_drafts.clear();
    out_drafts.reserve((size_t)K_out);
    out_q_ids.clear();
    out_q_probs.clear();
    int prev_tok = next_tok;
    for (int i = 0; i < K_out; ++i) {
        read_tensor_row_bf16(dspark_.markov_w1_tv, prev_tok, mr, mk_emb_h.data());
        if (use_conf && i >= 1) {
            // Exact DSparkConfidenceHead: sigmoid(dot(conf_w, [x_col[i], markov_embed[i]]))
            double dot = 0.0;
            const uint16_t* xr = x_col_h.data() + (size_t)i * H;
            for (int j = 0; j < H; ++j) {
                const uint32_t u = (uint32_t)xr[j] << 16;
                float fv;
                std::memcpy(&fv, &u, 4);
                dot += (double)fv * (double)dspark_.conf_w[(size_t)j];
            }
            for (int j = 0; j < mr; ++j) {
                const uint32_t u = (uint32_t)mk_emb_h[(size_t)j] << 16;
                float fv;
                std::memcpy(&fv, &u, 4);
                dot += (double)fv * (double)dspark_.conf_w[(size_t)(H + j)];
            }
            const float prob = (float)(1.0 / (1.0 + std::exp(-dot)));
            if (prob < conf_thresh) break;
        }
        rt_->h2d(d_mk_emb, mk_emb_h.data(), (size_t)mr * 2);
        bf16_linear(d_mk_emb, dspark_.markov_w2, d_mk_bias, 1, V, mr, true);
        rt_->d2h(mk_bias_h.data(), d_mk_bias, (size_t)V * 4);
        rt_->sync();
        float* row = base_logits.data() + (size_t)i * V;
        for (int v = 0; v < V; ++v) row[v] += mk_bias_h[(size_t)v];

        int dtok = 0;
        if (greedy) {
            float best_v = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < V; ++v) {
                if (std::isfinite(row[v]) && row[v] > best_v) { best_v = row[v]; dtok = v; }
            }
        } else {
            // Extract exact top-64 logits for lossless Leviathan/Chen proposal distribution
            constexpr int kTop = 64;
            struct Pair { float v; int id; };
            Pair heap[kTop];
            int hsz = 0;
            bool heapified = false;
            auto worse = [](const Pair& a, const Pair& b) { return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id); };
            for (int v = 0; v < V; ++v) {
                const float val = row[v];
                if (!std::isfinite(val)) continue;
                if (hsz < kTop) {
                    heap[hsz++] = {val, v};
                } else {
                    if (!heapified) { std::make_heap(heap, heap + hsz, worse); heapified = true; }
                    if (val > heap[0].v) {
                        std::pop_heap(heap, heap + hsz, worse);
                        heap[hsz - 1] = {val, v};
                        std::push_heap(heap, heap + hsz, worse);
                    }
                }
            }
            std::sort(heap, heap + hsz, [](const Pair& a, const Pair& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
            });
            float vals[kTop];
            int idxs[kTop];
            for (int j = 0; j < hsz; ++j) { vals[j] = heap[j].v; idxs[j] = heap[j].id; }
            std::vector<int> qi;
            std::vector<float> qp;
            dtok = sampler.sample_topk_with_probs(vals, idxs, hsz, sp, qi, qp);
            out_q_ids.push_back(std::move(qi));
            out_q_probs.push_back(std::move(qp));
        }
        out_drafts.push_back(dtok);
        prev_tok = dtok;
    }
}

void DeepseekV41Model::dbg_row(const std::string& key, const void* x, int row, int n) {
    std::vector<uint16_t> b((size_t)n);
    rt_->sync();
    rt_->d2h(b.data(), (const uint8_t*)x + (size_t)row * n * 2, (size_t)n * 2);
    rt_->sync();
    auto& o = dbg_[key];
    o.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t)b[(size_t)i] << 16;
        std::memcpy(&o[(size_t)i], &u, 4);
    }
}

std::vector<float> DeepseekV41Model::debug_moe(int l, const std::vector<uint16_t>& rows) {
    const int H = cfg_.H, n = (int)(rows.size() / (size_t)H);
    void* in = buf("dbg_in", rows.size() * 2);
    void* out = buf("dbg_out", rows.size() * 2);
    rt_->h2d(in, rows.data(), rows.size() * 2);
    rt_->sync();
    const int saved = pos_;
    pos_ = -1;   // keep the prefill gate tap untouched
    moe(L_[(size_t)l], l, in, out, n, DsExecPhase::Decode);
    pos_ = saved;
    dbg_row("dbg.moe", out, 0, n * H);
    return dbg_.at("dbg.moe");
}

std::vector<float> DeepseekV41Model::debug_attention(int l, const std::vector<uint16_t>& rows) {
    const auto& c = cfg_;
    const int H = c.H, S = (int)(rows.size() / (size_t)H);
    reset();
    void* in = buf("dbg_in", rows.size() * 2);
    void* out = buf("dbg_out", rows.size() * 2);
    rt_->h2d(in, rows.data(), rows.size() * 2);
    rt_->sync();
    const int nw = std::min(S, c.window);
    std::vector<int32_t> iw((size_t)S * nw);
    for (int t = 0; t < S; ++t)
        for (int j = 0; j < nw; ++j) {
            const int v = std::max(t - c.window + 1, 0) + j;
            iw[(size_t)t * nw + j] = v > t ? -1 : v;
        }
    void* d_iw = buf("dbg_iw", iw.size() * 4);
    rt_->h2d(d_iw, iw.data(), iw.size() * 4);
    rt_->sync();
    dbg_attn_ = true;
    attention(l, in, out, S, 0, d_iw, nw);
    dbg_attn_ = false;
    dbg_row("dbg.attn", out, S - 1, H);
    return dbg_.at("dbg.attn");
}

std::string DeepseekV41Model::describe() const {
    const auto& c = cfg_;
    int tot_vram = 0, tot_host = 0;
    bool any_off = false;
    std::string pdesc;
    for (size_t pi = 0; pi < expert_pools_.size(); ++pi) {
        const auto& ep = expert_pools_[pi];
        tot_vram += ep.vram_slots;
        tot_host += ep.host_slots;
        if (ep.vram_idx) any_off = true;
        char pb[96];
        std::snprintf(pb, sizeof(pb), "%s%d@%.2fMiB", pi ? "+" : "", ep.vram_slots, ep.slot_bytes / 1048576.0);
        pdesc += pb;
    }
    char b[704];
    std::snprintf(b, sizeof(b), "DeepSeek-V4.1 H=%d L=%d [%d,%d) heads=%dx%d E=%d top%d I=%d | experts: %d VRAM slots (%s, %s), host tier %d slots%s | %s",
                  c.H, c.n_layers, lb_, le_, c.n_heads, c.head_dim, c.E, c.top_k, c.inter, tot_vram, pdesc.c_str(),
                  any_off ? "LRU offload" : "all resident", tot_host,
                  dspark_.loaded ? " | DSpark mtp" : "",
                  estore_ ? estore_->describe().c_str() : "no engram");
    return b;
}

std::string DeepseekV41Model::tier_stats() const {
    char b[448];
    std::snprintf(b, sizeof(b), "vram_hit=%llu host_hit=%llu ckpt_read=%llu (%.1f MiB, nvme=%.1fms repack=%.1fms h2d=%.1fms) demotes=%llu prefill_bypass=%llu waves=%llu engram_rows hit=%llu (l3_hit=%llu) miss=%llu",
                  (unsigned long long)tc_.vram_hit, (unsigned long long)tc_.host_hit, (unsigned long long)tc_.ckpt_read,
                  tc_.ckpt_bytes / 1048576.0, tc_.nvme_ms, tc_.repack_ms, tc_.h2d_ms,
                  (unsigned long long)tc_.host_demotes, (unsigned long long)tc_.prefill_bypass,
                  (unsigned long long)tc_.waves,
                  (unsigned long long)(estore_ ? estore_->hits() : 0),
                  (unsigned long long)(estore_ ? estore_->l3_hits() : 0),
                  (unsigned long long)(estore_ ? estore_->misses() : 0));
    return b;
}

// ------------------------------------------------------------------------------------------------------------
// pipeline
// ------------------------------------------------------------------------------------------------------------
uint64_t ds_host_mem_available_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit)
        if (key == "MemAvailable:") return kb * 1024ull;
    throw std::runtime_error("deepseek_v41: cannot read MemAvailable from /proc/meminfo");
}

DsPipelinePlan ds_plan_pipeline(const DsPipelinePlanInput& in, int pp) {
    const int L = (int)in.layer_bytes.size(), D = (int)in.device_cap.size();
    if (L < 1 || (int)in.layer_dense.size() != L) throw std::runtime_error("deepseek_v41 pipeline: bad layer sizes");
    if (D < 1) throw std::runtime_error("deepseek_v41 pipeline: no device");
    if (pp < 0 || pp > D) throw std::runtime_error("deepseek_v41 pipeline: --pp " + std::to_string(pp) + " but " + std::to_string(D) + " device(s)");
    if (pp > L) throw std::runtime_error("deepseek_v41 pipeline: more stages than layers");
    auto build = [&](int N) {
        DsPipelinePlan p;
        p.stages = N;
        std::vector<double> eff((size_t)N);
        double eff_sum = 0;
        for (int k = 0; k < N; ++k) {
            double e = (double)in.device_cap[(size_t)k];
            if (k == 0) e -= (double)in.first_extra;
            if (k == N - 1) e -= (double)in.last_extra;
            eff[(size_t)k] = std::max(e, 1.0);
            eff_sum += eff[(size_t)k];
        }
        double total = 0;
        for (auto b : in.layer_bytes) total += (double)b;
        // cut where the cumulative layer bytes cross each stage's cumulative capacity share; >= 1 layer per stage
        int l = 0;
        double acc = 0, share = 0;
        for (int k = 0; k < N; ++k) {
            share += eff[(size_t)k] / eff_sum;
            const int b = l;
            const int max_end = L - (N - 1 - k);
            if (k == N - 1) l = L;
            else {
                do { acc += (double)in.layer_bytes[(size_t)l]; ++l; }
                while (l < max_end && acc + 0.5 * (double)in.layer_bytes[(size_t)l] <= share * total);
            }
            p.begin.push_back(b);
            p.end.push_back(l);
        }
        for (int k = 0; k < N; ++k) {
            uint64_t need = 0, dense = 0;
            for (int j = p.begin[(size_t)k]; j < p.end[(size_t)k]; ++j) { need += in.layer_bytes[(size_t)j]; dense += in.layer_dense[(size_t)j]; }
            uint64_t extra = (k == 0 ? in.first_extra : 0) + (k == N - 1 ? in.last_extra : 0);
            p.need.push_back(need + extra);
            p.cap.push_back(in.device_cap[(size_t)k]);
            p.resident.push_back(need + extra <= in.device_cap[(size_t)k]);
            if (dense + extra >= in.device_cap[(size_t)k])
                throw std::runtime_error("deepseek_v41 pipeline: stage " + std::to_string(k) + " (layers " + std::to_string(p.begin[(size_t)k]) +
                                         "-" + std::to_string(p.end[(size_t)k] - 1) + ") needs " + std::to_string((dense + extra) >> 20) +
                                         " MiB of dense weights and caches but its device has " +
                                         std::to_string(in.device_cap[(size_t)k] >> 20) + " MiB usable; add stages (--pp) or devices");
        }
        return p;
    };
    if (pp > 0) return build(pp);
    for (int N = 1; N <= std::min(D, L); ++N) {
        uint64_t cap = 0, all = in.first_extra + in.last_extra;
        for (int k = 0; k < N; ++k) cap += in.device_cap[(size_t)k];
        for (auto b : in.layer_bytes) all += b;
        if (all > cap) continue;
        try {
            DsPipelinePlan p = build(N);
            if (std::all_of(p.resident.begin(), p.resident.end(), [](bool r) { return r; })) return p;
        } catch (const std::exception&) {}
    }
    return build(std::min(D, L));
}

DeepseekV41Pipeline::DeepseekV41Pipeline(const std::string& model_dir, const DeepseekV41PipelineOptions& opt) {
    const DeepseekV41Config cfg = DeepseekV41Config::from_file(model_dir + "/config.json");
    std::vector<int> devs = opt.devices;
    if (devs.empty()) {
        const int nd = (int)L0Runtime::probe_devices().size();
        for (int d = 0; d < nd; ++d) devs.push_back(d);
    }
    if (devs.empty()) throw std::runtime_error("deepseek_v41 pipeline: no Level Zero GPU visible");
    for (int d : devs) {
        rts_.push_back(std::make_unique<L0Runtime>(d));
        rts_.back()->force_spirv_ = opt.force_spirv;
    }
    // per-layer bytes from the checkpoint headers (routed experts separately), plus the KV caches each layer allocates
    SafetensorsStore st;
    st.open_dir(model_dir);
    const int L = cfg.n_layers;
    DsPipelinePlanInput in;
    in.layer_bytes.assign((size_t)L, 0);
    in.layer_dense.assign((size_t)L, 0);
    static const std::regex lay(R"(^layers\.(\d+)\.(.*)$)");
    std::smatch m;
    uint64_t engram_rows_bytes = 0;
    for (const auto& kv : st.tensors()) {
        if (!std::regex_match(kv.first, m, lay)) continue;
        const int l = std::stoi(m[1].str());
        if (l >= L) continue;   // MTP layers are not loaded
        const std::string rest = m[2].str();
        if (rest.rfind("engram.embed.", 0) == 0) { engram_rows_bytes += kv.second.nbytes; continue; }   // stays on disk
        in.layer_bytes[(size_t)l] += kv.second.nbytes;
        if (rest.rfind("ffn.experts.", 0) != 0) in.layer_dense[(size_t)l] += kv.second.nbytes;
    }
    (void)engram_rows_bytes;
    const uint64_t T = (uint64_t)opt.model.max_seq_len;
    for (int l = 0; l < L; ++l) {
        const int r = cfg.compress_ratios[(size_t)l];
        uint64_t cache = (uint64_t)cfg.window * cfg.head_dim * 2;
        if (r > 0 && cfg.is_kv_src(l)) {
            cache += T / (uint64_t)r * (uint64_t)cfg.head_dim * 2;
            if (r > 1) cache += (uint64_t)(2 * r + 2 * DeepseekV41Model::kMaxVerify) * cfg.head_dim * 4;
            if (cfg.is_idx_src(l)) cache += T / (uint64_t)r * (uint64_t)cfg.idx_dim * 2;
        }
        in.layer_bytes[(size_t)l] += cache;
        in.layer_dense[(size_t)l] += cache;
    }
    auto bytes_of = [&](const char* n) { return st.has(n) ? (uint64_t)st.get(n).nbytes : 0; };
    // Bounded query-tiled + per-expert MoE scratch (chunks <= 8192 rows -> fits inside vram_reserve_bytes)
    const uint64_t scratch = 64ull * 1048576 * std::min<uint64_t>(8, std::max<uint64_t>(1, T / 1024));
    in.first_extra = bytes_of("embed.weight") + scratch;
    in.last_extra = bytes_of("head.weight") + bytes_of("head.trellis") + bytes_of("head.suh") + bytes_of("head.svh")
                  + bytes_of("norm.weight") + (uint64_t)cfg.vocab * 4;
    if (opt.model.load_dspark && cfg.has_dspark_config() && st.has("mtp.0.attn_norm.weight")) {
        uint64_t mtp_dense = 0, mtp_experts = 0;
        for (const auto& kv : st.tensors()) {
            if (kv.first.rfind("mtp.", 0) != 0) continue;
            if (kv.first.find("markov_w1") != std::string::npos || kv.first.find("markov_head.embed") != std::string::npos) continue;
            if (kv.first.find(".ffn.experts.") != std::string::npos) mtp_experts += kv.second.nbytes;
            else mtp_dense += kv.second.nbytes;
        }
        in.last_extra += mtp_dense + (uint64_t)cfg.dspark_n_layers * cfg.window * cfg.head_dim * 2;
        in.layer_bytes[(size_t)(L - 1)] += mtp_experts;
    }
    for (auto& rt : rts_) {
        const uint64_t tot = rt->total_vram_bytes_, res = opt.model.vram_reserve_bytes;
        in.device_cap.push_back(tot > res ? tot - res : 0);
    }
    plan_ = ds_plan_pipeline(in, opt.pp);
    rts_.resize((size_t)plan_.stages);   // devices beyond the plan are released

    // host budget for the expert host tiers, shared by the stages that offload, by their missing bytes
    std::vector<uint64_t> missing((size_t)plan_.stages, 0);
    uint64_t missing_sum = 0;
    for (int k = 0; k < plan_.stages; ++k) {
        missing[(size_t)k] = plan_.need[(size_t)k] > plan_.cap[(size_t)k] ? plan_.need[(size_t)k] - plan_.cap[(size_t)k] : 0;
        missing_sum += missing[(size_t)k];
    }
    if (missing_sum == 0 && opt.model.expert_vram_slots >= 0) {   // a forced VRAM pool offloads stages that would fit
        for (int k = 0; k < plan_.stages; ++k) { missing[(size_t)k] = plan_.need[(size_t)k]; missing_sum += missing[(size_t)k]; }
    }
    uint64_t host = opt.host_budget_bytes;
    if (host == 0 && !opt.host_tier_disabled) {
        const uint64_t avail = ds_host_mem_available_bytes();
        const uint64_t reserve = std::max<uint64_t>(6ull << 30, avail / 8);
        const uint64_t auto_cap = avail > reserve ? ((avail - reserve) * 3) / 4 : 0;
        // Clamp to exact missing bytes so large-RAM rigs allocate 100% of remaining experts with zero waste.
        host = (missing_sum > 0) ? std::min(auto_cap, missing_sum) : auto_cap;
    }
    for (int k = 0; k < plan_.stages; ++k) {
        DeepseekV41Options o = opt.model;
        o.layer_begin = plan_.begin[(size_t)k];
        o.layer_end = plan_.end[(size_t)k];
        o.device = devs[(size_t)k];
        o.host_tier_disabled = opt.host_tier_disabled || opt.model.host_tier_disabled;
        if (!o.host_tier_disabled && missing_sum > 0 && missing[(size_t)k] > 0)
            o.expert_host_bytes = (uint64_t)((double)host * (double)missing[(size_t)k] / (double)missing_sum);
        stages_.push_back(std::make_unique<DeepseekV41Model>(*rts_[(size_t)k], model_dir, o));
        stage_dev_.push_back(devs[(size_t)k]);
    }
}

int DeepseekV41Pipeline::forward(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits, bool all_logits) {
    int tok = -1;
    for (size_t k = 0; k < stages_.size(); ++k)
        tok = stages_[k]->forward_stage(tokens, start_pos, stages_.size() > 1 ? &io_ : nullptr,
                                        k + 1 == stages_.size() ? logits : nullptr,
                                        k + 1 == stages_.size() ? all_logits : false);
    return tok;
}

int DeepseekV41Pipeline::forward_ex(const std::vector<int32_t>& tokens, int start_pos, std::vector<float>* logits,
                                    DsExecPhase phase, DsOutputMode out_mode) {
    int tok = -1;
    for (size_t k = 0; k < stages_.size(); ++k)
        tok = stages_[k]->forward_stage_ex(tokens, start_pos, stages_.size() > 1 ? &io_ : nullptr,
                                           k + 1 == stages_.size() ? logits : nullptr,
                                           phase, k + 1 == stages_.size() ? out_mode : DsOutputMode::None);
    return tok;
}

int DeepseekV41Pipeline::prefill(const std::vector<int32_t>& prompt, int chunk_size, std::vector<float>* logits,
                                 bool seed_dspark, std::function<bool()> should_abort) {
    const int n_prompt = (int)prompt.size();
    if (n_prompt < 1) throw std::runtime_error("deepseek_v41: empty prompt");
    const int win = config().window;
    // With query-tiled attention (<=64 MiB) + bounded EXL3 MoE scratch (~90 MiB @ 4K / ~175 MiB @ 8K),
    // up to 8192 tokens run in ONE single NVMe sweep inside the 2.0 GiB reserve!
    int cs = chunk_size;
    if (cs <= 0) {
        if (n_prompt <= 8192) cs = n_prompt;
        else if (n_prompt <= 32768) cs = 8192;
        else cs = 4096;
    }
    int tok = -1;
    for (int p0 = 0; p0 < n_prompt; p0 += cs) {
        if (should_abort && should_abort()) return -1;
        const int len = std::min(cs, n_prompt - p0);
        const bool is_last = (p0 + len == n_prompt);
        std::vector<int32_t> slice(prompt.begin() + p0, prompt.begin() + p0 + len);
        tok = forward_ex(slice, p0, is_last ? logits : nullptr, DsExecPhase::Prefill,
                         is_last ? DsOutputMode::Last : DsOutputMode::None);
        if (seed_dspark && has_dspark() && (p0 + len > n_prompt - win)) {
            dspark_seed_prefill(p0 + len);
        }
    }
    return tok;
}

void DeepseekV41Pipeline::rollback(int keep_pos) {
    for (auto& s : stages_) s->rollback(keep_pos);
}

void DeepseekV41Pipeline::reset() {
    for (auto& s : stages_) s->reset();
}

std::string DeepseekV41Pipeline::describe() const {
    std::string s = "pipeline " + std::to_string(stages_.size()) + " stage(s) | cpu: " + cpu_cache_info().summary();
    for (size_t k = 0; k < stages_.size(); ++k) {
        char b[160];
        std::snprintf(b, sizeof(b), "\n  stage %zu: device %d, layers %d-%d, %.1f / %.1f GiB (%s): ", k, stage_dev_[k],
                      plan_.begin[k], plan_.end[k] - 1, plan_.need[k] / 1073741824.0, plan_.cap[k] / 1073741824.0,
                      plan_.resident[k] ? "resident" : "offload");
        s += b + stages_[k]->describe();
    }
    return s;
}

std::string DeepseekV41Pipeline::tier_stats() const {
    std::string s;
    for (size_t k = 0; k < stages_.size(); ++k) s += (k ? " | " : "") + std::string("stage ") + std::to_string(k) + ": " + stages_[k]->tier_stats();
    return s;
}

} // namespace xe2
