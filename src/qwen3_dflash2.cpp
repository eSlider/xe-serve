// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "qwen3_dflash2.hpp"
#include "env_num.hpp"
#include "qwen3_hybrid_layout.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace xe2 {

namespace {

bool env_flag_q3df(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "no") == 0) return false;
    return true;
}

std::vector<int> read_vocab_map_q3(const std::string& path, int V) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("DFlash2: cannot open --dflash-vocab-map " + path);
    size_t sz = (size_t)f.tellg();
    if (sz == 0 || (sz % sizeof(int32_t)) != 0) {
        throw std::runtime_error("DFlash2: invalid --dflash-vocab-map byte size");
    }
    f.seekg(0);
    std::vector<int> ids(sz / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)sz);
    std::vector<uint8_t> seen((size_t)V, 0);
    for (int id : ids) {
        if (id < 0 || id >= V) throw std::runtime_error("DFlash2: vocab_map id out of [0, V)");
        if (seen[(size_t)id]) throw std::runtime_error("DFlash2: duplicate id in --dflash-vocab-map");
        seen[(size_t)id] = 1;
    }
    return ids;
}

struct D2Stage {
    L0Runtime& l0;
    void* ptr = nullptr;
    size_t cap = 0;
    D2Stage(L0Runtime& r, size_t bytes) : l0(r), cap(bytes) {
        ptr = l0.alloc_host(bytes, 64);
    }
    void ensure(size_t bytes) {
        if (bytes > cap) {
            cap = bytes;
            ptr = l0.alloc_host(bytes, 64);
        }
    }
};

void* upload_bf16_d2(L0Runtime& l0, const SafetensorsStore& st, const std::string& name, size_t expect_elems) {
    const auto& ti = st.get(name);
    if (ti.dtype != "BF16") {
        throw std::runtime_error("DFlash2 expected BF16 for " + name + ", got " + ti.dtype);
    }
    size_t elems = ti.nbytes / 2;
    if (expect_elems > 0 && elems != expect_elems) {
        throw std::runtime_error("DFlash2 elem mismatch for " + name + ": got " +
                                 std::to_string(elems) + ", expected " + std::to_string(expect_elems));
    }
    void* d = l0.alloc_device(ti.nbytes, 64);
    l0.h2d(d, ti.data, ti.nbytes);
    l0.sync();
    return d;
}

Q3PackedLinear load_fused_d2(L0Runtime& l0, const SafetensorsStore& st, D2Stage& stage,
                             const std::vector<std::string>& names, int had_block, int expect_K, int expect_N) {
    int total_n = 0;
    int K = -1;
    std::vector<const TensorView*> qis, uis, dis;
    for (const auto& name : names) {
        const auto& qi = st.get(name + ".q_pack");
        const auto& ui = st.get(name + ".u_pack");
        const auto& di = st.get(name + ".d_row");
        if (qi.dtype != "I32" || ui.dtype != "I16" || di.dtype != "F32") {
            throw std::runtime_error("DFlash2 bad XeBit4 dtypes on " + name);
        }
        int pk = (int)qi.shape[0] * 8;
        int pn = (int)qi.shape[1];
        if (K < 0) K = pk;
        else if (K != pk) throw std::runtime_error("DFlash2 K mismatch on " + name);
        if ((int)ui.shape[0] != K / 64 || (int)ui.shape[1] != pn || (int)di.shape[0] != pn) {
            throw std::runtime_error("DFlash2 shape mismatch on " + name);
        }
        total_n += pn;
        qis.push_back(&qi);
        uis.push_back(&ui);
        dis.push_back(&di);
    }
    if (K != expect_K || total_n != expect_N) {
        throw std::runtime_error("DFlash2 fused shape mismatch on " + names[0] +
                                 ": got (" + std::to_string(K) + "," + std::to_string(total_n) +
                                 "), expected (" + std::to_string(expect_K) + "," + std::to_string(expect_N) + ")");
    }
    Q3PackedLinear out;
    out.K = K;
    out.N = total_n;
    out.had_block = had_block;
    out.bits = 4;

    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t q_bytes = (size_t)q_rows * total_n * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * total_n * sizeof(int16_t);
    size_t d_bytes = (size_t)total_n * sizeof(float);

    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);
    out.bias_corr = nullptr;

    stage.ensure(q_bytes);
    auto* hq = static_cast<int32_t*>(stage.ptr);
    int n_off = 0;
    for (size_t m = 0; m < qis.size(); ++m) {
        int pn = (int)qis[m]->shape[1];
        const auto* src = reinterpret_cast<const int32_t*>(qis[m]->data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(hq + (size_t)r * total_n + n_off, src + (size_t)r * pn, (size_t)pn * 4);
        }
        n_off += pn;
    }
    l0.h2d(out.q_pack, hq, q_bytes);
    l0.sync();

    stage.ensure(u_bytes);
    auto* hu = static_cast<int16_t*>(stage.ptr);
    n_off = 0;
    for (size_t m = 0; m < uis.size(); ++m) {
        int pn = (int)uis[m]->shape[1];
        const auto* src = reinterpret_cast<const int16_t*>(uis[m]->data);
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(hu + (size_t)r * total_n + n_off, src + (size_t)r * pn, (size_t)pn * 2);
        }
        n_off += pn;
    }
    l0.h2d(out.u_pack, hu, u_bytes);
    l0.sync();

    stage.ensure(d_bytes);
    auto* hd = static_cast<float*>(stage.ptr);
    n_off = 0;
    for (size_t m = 0; m < dis.size(); ++m) {
        int pn = (int)dis[m]->shape[0];
        std::memcpy(hd + n_off, dis[m]->data, (size_t)pn * sizeof(float));
        n_off += pn;
    }
    l0.h2d(out.d_row, hd, d_bytes);
    l0.sync();

    return out;
}

} // namespace

Qwen3DFlash2Drafter::Qwen3DFlash2Drafter(Qwen3HybridEngine& target,
                                         const std::string& kernel_dir,
                                         const std::string& draft_dir,
                                         const std::string& c_lmhead_path,
                                         const std::string& vocab_map_path)
    : target_(target), l0_(target.l0_) {
    if (target_.shard_.rank != 0) {
        throw std::runtime_error("Qwen3DFlash2Drafter must run on TP rank 0");
    }
    auto t0 = std::chrono::steady_clock::now();
    use_graph_     = env_flag_q3df("XE_DFLASH_GRAPH", true) && target_.use_graph_replay_;
    use_xmx_attn_  = env_flag_q3df("XE_DFLASH_XMX_ATTN", true);
    adaptive_k_    = env_flag_q3df("XE_DFLASH_ADAPTIVE_K", true);
    async_commit_  = env_flag_q3df("XE_ASYNC_COMMIT", true);
    defer_ctx_     = env_flag_q3df("XE_DFLASH_DEFER_CTX", true);
    verify_cost_   = std::make_shared<Qwen4VerifyCost>(target_.shard_.size);
    const DspineEnv ds_env = dspine_env();
    kv_i8_ = ds_env.kv_i8; // sizes the rings load_config_and_weights allocates
    m16_proj_ = dspine_m16_proj_enabled();
    if (kv_i8_ && !use_xmx_attn_) {
        throw std::runtime_error("DFlash2: XE_DF_KV_INT8=1 reads the rings with the XMX m16 kernel only: unset "
                                 "XE_DFLASH_XMX_ATTN=0 (fail-closed)");
    }

    load_kernels(kernel_dir);
    load_config_and_weights(draft_dir, c_lmhead_path);
    b16_ = dspine_b16(ds_env.b16, cfg_.block_size);
    draft_rows_ = dspine_draft_rows(b16_);
    // Opt-in kernels: looked up only when used, so packs built before them still serve the default path.
    const auto need = [](ze_kernel_handle_t k, const char* name) {
        if (k == nullptr) {
            throw std::runtime_error(std::string("DFlash2: kernel pack lacks ") + name +
                                     ": rebuild with kernels/build_all.sh (fail-closed)");
        }
    };
    if (kv_i8_) {
        k_blk_attn_m16_i8_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_i8kv");
        need(k_blk_attn_m16_i8_, "q4df_block_attn_xmx_m16_i8kv");
        k_ctx_kv_dev_i8_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_i8");
        need(k_ctx_kv_dev_i8_, "q4df_ctx_kv_norm_rope_store_dev_i8");
    } else if (b16_ && use_xmx_attn_) {
        k_blk_attn_m16_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_m16_bf16");
        need(k_blk_attn_m16_, "q4df_block_attn_xmx_m16_bf16");
    }
    if (!cfg_.dspine_gate_tensor.empty()) {
        k_add_rmsnorm_inj_ = l0_.try_get_kernel(mod_df2_, "dflash2_add_rmsnorm_inj_bf16");
        need(k_add_rmsnorm_inj_, "dflash2_add_rmsnorm_inj_bf16");
    }
    if (m16_proj_ && fc_is_i8_) {
        k_df_i8_m16_nosplit_ = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_nosplit");
        k_df_i8_m16_ks8_     = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_ks8");
        k_df_i8_m16_ks16_    = l0_.try_get_kernel(mod_q4df_128_, "q4df_i8_dpas_m16_ks16");
        if (b16_ || dspine_m16_proj_explicit_on()) {
            need(k_df_i8_m16_nosplit_, "q4df_i8_dpas_m16_nosplit");
            need(k_df_i8_m16_ks8_, "q4df_i8_dpas_m16_ks8");
            need(k_df_i8_m16_ks16_, "q4df_i8_dpas_m16_ks16");
        }
    }
    if (adaptive_k_ && max_draft() > Qwen4AdaptiveK::kMaxK) {
        throw std::runtime_error("DFlash2: XE_DFLASH_ADAPTIVE_K=1 supports block_size <= 8");
    }

    if (has_c_lmhead_) {
        head_kind_ = HeadKind::CompactCInt4;
        head_v_ = c_lmhead_.N;
    } else if (target_.is_exl3_) {
        throw std::runtime_error("Fail-closed: a native EXL3 target has no BF16/INT8 lm_head to share: pass --dflash2-lmhead "
                                 "(compact C-INT4 head) with --dflash on an EXL3 Qwen3 checkpoint");
    } else if (target_.ensure_lm_head_i8()) {
        const bool want_compact = env_flag_q3df("XE_DFLASH_COMPACT",
                                                cfg_.vocab_size > 65536 || !vocab_map_path.empty());
        if (want_compact) {
            head_kind_ = HeadKind::CompactInt8;
            init_compact_head(vocab_map_path);
        } else {
            head_kind_ = HeadKind::TargetInt8;
            head_v_ = cfg_.vocab_size;
        }
    } else {
        head_kind_ = HeadKind::TargetBf16;
        head_v_ = cfg_.vocab_size;
    }
    lm_wg_ = (head_v_ + 127) / 128;
    topk16_chunks_ = (head_v_ + 1023) / 1024;

    alloc_scratch();
    reset_state();
    // Enable target tap capture at the exact 0-based post-layer IDs (ADR-007 B1)
    target_.enable_aux_taps(cfg_.target_layer_ids);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const char* head_desc = (head_kind_ == HeadKind::CompactCInt4) ? "compact-cint4"
                          : (head_kind_ == HeadKind::CompactInt8)  ? "compact-int8"
                          : (head_kind_ == HeadKind::TargetInt8)   ? "target-int8" : "target-bf16";
    std::printf("[dflash2] Loaded %d draft layers (H=%d, I=%d, Hq=%d, Hkv=%d, B=%d, top_k=%d, win=%d, "
                "ingest=%s, attn=%s, head=%s[%d], graph=%d, adaptK=%d, asyncCmt=%d, tp=%d) in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size,
                cfg_.num_heads, cfg_.num_kv_heads, cfg_.block_size, cfg_.selector_top_k, cfg_.sliding_window,
                fc_is_i8_ ? "int8" : "bf16",
                kv_i8_ ? "xmx-m16-kv-int8" : !use_xmx_attn_ ? "split" : b16_ ? "xmx-m16" : "xmx", head_desc, head_v_,
                use_graph_ ? 1 : 0, adaptive_k_ ? 1 : 0, async_commit_ ? 1 : 0, target_.shard_.size,
                ms, l0_.alloc_device_bytes_ / 1073741824.0);
    if (!cfg_.dspine_gate_tensor.empty()) {
        std::printf("[dflash2] DSpine injection: elementwise gate %s, ping-pong residual\n", cfg_.dspine_gate_tensor.c_str());
    }
}

size_t Qwen3DFlash2Drafter::kv_ring_bytes() const {
    return (size_t)draft_kv_ring_bytes(ring_cap_, cfg_.num_kv_heads, 128, kv_i8_);
}

size_t Qwen3DFlash2Drafter::kv_scale_bytes() const {
    return (size_t)draft_kv_scale_bytes(ring_cap_, cfg_.num_kv_heads, kv_i8_);
}

void Qwen3DFlash2Drafter::load_kernels(const std::string& kernel_dir) {
    mod_df2_ = l0_.load_module(kernel_dir, "qwen3_dflash2",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4df_ = l0_.load_module(kernel_dir, "qwen4_dflash2",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    mod_q4df_128_ = l0_.load_module(kernel_dir, "qwen4_dflash2_decode128",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    mod_i8_tiers_ = l0_.load_module(kernel_dir, "qwen4_i8_tiers",
        "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -ze-opt-large-register-file");

    k_rmsnorm_     = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_gconv_       = l0_.get_kernel(mod_df2_, "dflash2_grouped_conv_bf16");
    k_ctx_kv_      = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_bf16_m64_    = l0_.get_kernel(mod_df2_, "dflash2_bf16_xmx_m64_bf16");
    k_bf16_to_f32_ = l0_.get_kernel(mod_df2_, "dflash2_bf16_to_f32");
    k_remap_ids_   = l0_.get_kernel(mod_df2_, "dflash2_remap_ids");

    k_ctx_kv_dev_    = l0_.get_kernel(mod_q4df_128_, "q4df_ctx_kv_norm_rope_store_dev_bf16");
    k_qkv_rope_dev_  = l0_.get_kernel(mod_q4df_,     "q4df_qkv_norm_rope_bf16");
    k_blk_attn_xmx_  = l0_.get_kernel(mod_q4df_,     "q4df_block_attn_xmx_bf16");
    k_blk_attn_split_= l0_.get_kernel(mod_q4df_,     "q4df_block_attn_split_bf16");
    k_attn_merge_    = l0_.get_kernel(mod_q4df_,     "q4df_attn_merge_bf16");
    k_score_edges_dev_ = l0_.get_kernel(mod_q4df_,   "q4df_score_all_edges_f32");
    k_topk16_s1_     = l0_.get_kernel(mod_q4df_,     "q4df_topk16_s1");
    k_topk16_s2_     = l0_.get_kernel(mod_q4df_,     "q4df_topk16_s2");
    k_head_gather_   = l0_.get_kernel(mod_q4df_,     "q4df_head_gather_rows");
    k_df_i8_m8_nosplit_ = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_nosplit");
    k_df_i8_m8_ks8_     = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks8");
    k_i8_prefill_       = l0_.get_kernel(mod_i8_tiers_, "qwen4_i8_row_w8a8_prefill");
}

void Qwen3DFlash2Drafter::load_config_and_weights(const std::string& draft_dir,
                                                  const std::string& c_lmhead_path) {
    std::ifstream ifs(draft_dir + "/config.json");
    if (!ifs) throw std::runtime_error("DFlash2: cannot open " + draft_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);

    bool is_df2 = false;
    if (root.has("architectures") && root.at("architectures").type == JsonVal::Array) {
        for (const auto& a : root.at("architectures").arr) {
            if (a.as_str() == "DFlash2DraftModel") is_df2 = true;
        }
    }
    if (!is_df2) {
        throw std::runtime_error("DFlash2: checkpoint architecture is not DFlash2DraftModel (refusing to guess)");
    }

    cfg_.hidden_size       = (int)root.at("hidden_size").as_int();
    cfg_.intermediate_size = (int)root.at("intermediate_size").as_int();
    cfg_.num_layers        = (int)root.at("num_hidden_layers").as_int();
    cfg_.num_heads         = (int)root.at("num_attention_heads").as_int();
    cfg_.num_kv_heads      = (int)root.at("num_key_value_heads").as_int();
    cfg_.head_dim          = (int)root.at("head_dim").as_int();
    cfg_.vocab_size        = (int)root.at("vocab_size").as_int();
    cfg_.num_target_layers = root.has("num_target_layers") ? (int)root.at("num_target_layers").as_int() : target_.cfg_.num_layers;
    cfg_.sliding_window    = root.has("sliding_window") ? (int)root.at("sliding_window").as_int() : 2048;
    cfg_.rms_norm_eps      = (float)root.at("rms_norm_eps").as_double(1e-6);
    if (root.has("rope_parameters") && root.at("rope_parameters").has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_parameters").at("rope_theta").as_double();
    } else if (root.has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_theta").as_double();
    } else {
        throw std::runtime_error("DFlash2: missing required rope_theta / rope_parameters.rope_theta in config.json (fail-closed DNR-014)");
    }

    const auto& dc = root.at("dflash_config");
    cfg_.block_size            = (int)dc.at("block_size").as_int();
    cfg_.mask_token_id         = (int)dc.at("mask_token_id").as_int();
    cfg_.conv_group_size       = (int)dc.at("conv_group_size").as_int();
    cfg_.conv_kernel_size      = (int)dc.at("conv_kernel_size").as_int();
    cfg_.selector_rank         = (int)dc.at("selector_rank").as_int();
    cfg_.selector_top_k        = (int)dc.at("selector_top_k").as_int();
    cfg_.input_embedding_scale = dc.has("input_embedding_scale") ? (float)dc.at("input_embedding_scale").as_double(1.0) : 1.0f;
    for (const auto& v : dc.at("target_layer_ids").arr) {
        cfg_.target_layer_ids.push_back((int)v.as_int());
    }

    if (cfg_.hidden_size != target_.cfg_.hidden_size)
        throw std::runtime_error("DFlash2 mismatch: hidden_size != target hidden_size");
    if (cfg_.vocab_size != target_.cfg_.vocab_size)
        throw std::runtime_error("DFlash2 mismatch: vocab_size != target vocab_size");
    if (cfg_.num_target_layers != target_.cfg_.num_layers)
        throw std::runtime_error("DFlash2 mismatch: num_target_layers != target num_layers");
    if (cfg_.head_dim != 128)
        throw std::runtime_error("DFlash2: only head_dim=128 is supported");
    if (cfg_.conv_kernel_size != 2)
        throw std::runtime_error("DFlash2: only conv_kernel_size=2 is supported");
    if (cfg_.conv_group_size <= 0 || (cfg_.hidden_size % cfg_.conv_group_size != 0))
        throw std::runtime_error("DFlash2: conv_group_size must be > 0 and divide hidden_size");
    if (cfg_.selector_rank != 256)
        throw std::runtime_error("DFlash2: only selector_rank=256 is supported");
    if (cfg_.selector_top_k < 1 || cfg_.selector_top_k > 64)
        throw std::runtime_error("DFlash2: selector_top_k out of [1..64]");
    if (cfg_.block_size < 2 || cfg_.block_size > kQ4DraftMaxRows || cfg_.block_size > kQ3MaxVerifyRows)
        throw std::runtime_error("DFlash2: block_size out of [2.." + std::to_string(kQ4DraftMaxRows) +
                                 "] (drafter rows, max verify batch)");
    cfg_.dspine_gate_tensor = parse_dspine_config(root, "DFlash2 (Qwen3 hybrid)").gate_tensor;
    if (cfg_.mask_token_id < 0 || cfg_.mask_token_id >= cfg_.vocab_size)
        throw std::runtime_error("DFlash2: mask_token_id out of vocab range");

    if (!root.has("quantization_config")) {
        throw std::runtime_error("DFlash2: missing quantization_config (expected XeBit4 hf_int4_g16)");
    }
    const auto& qc = root.at("quantization_config");
    if (!qc.has("layout") || qc.at("layout").as_str() != "xe2_dpas_native_v1" ||
        !qc.has("group_size") || qc.at("group_size").as_int() != 16) {
        throw std::runtime_error("DFlash2: unsupported quantization layout (expected xe2_dpas_native_v1, group_size=16)");
    }
    if (!qc.has("had_seed")) {
        throw std::runtime_error("DFlash2: missing required quantization_config.had_seed (fail-closed DNR-014)");
    }
    cfg_.had_seed = (uint64_t)qc.at("had_seed").as_int();
    if (cfg_.had_seed != target_.cfg_.had_seed) {
        throw std::runtime_error("DFlash2: had_seed != target had_seed");
    }

    for (int K : {cfg_.hidden_size, cfg_.num_heads * cfg_.head_dim, cfg_.intermediate_size}) {
        if (!target_.signs_by_k_.count(K)) {
            auto signs = make_hadamard_signs(K, cfg_.had_seed, "", false);
            void* d_s = l0_.alloc_device(signs.size(), 64);
            l0_.h2d(d_s, signs.data(), signs.size());
            l0_.sync();
            target_.signs_by_k_[K] = d_s;
        }
    }

    ring_cap_ = std::max(2048, cfg_.sliding_window);

    {
        std::vector<float> inv_f(64);
        for (int i = 0; i < 64; ++i) {
            inv_f[i] = 1.0f / std::pow((float)cfg_.rope_theta, (float)(2 * i) / 128.0f);
        }
        d_inv_freq_ = l0_.alloc_device(64 * sizeof(float), 64);
        l0_.h2d(d_inv_freq_, inv_f.data(), 64 * sizeof(float));
        l0_.sync();
    }

    SafetensorsStore st;
    st.open_dir(draft_dir);

    const size_t H = (size_t)cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;
    const size_t n_taps = cfg_.target_layer_ids.size();

    fc_weight_ = nullptr;
    {
        const auto& ftv = st.get("fc.weight");
        size_t fc_elems = H * n_taps * H;
        if (ftv.dtype != "BF16" || ftv.nbytes != fc_elems * 2) {
            throw std::runtime_error("DFlash2 expected BF16 fc.weight");
        }
        const int fc_K = (int)(n_taps * H);
        const bool want_fc_i8 = !env_flag_q3df("XE_DFLASH_INGEST_BF16", false) &&
                                ((fc_K % 128) == 0) && (((int)H % 16) == 0);
        if (want_fc_i8) {
            fc_i8_ = upload_q3_i8_vnni(l0_, reinterpret_cast<const uint16_t*>(ftv.data), (int)H, fc_K);
            fc_is_i8_ = true;
        } else {
            fc_weight_ = upload_bf16_d2(l0_, st, "fc.weight", fc_elems);
            fc_is_i8_ = false;
        }
    }
    hidden_norm_w_   = upload_bf16_d2(l0_, st, "hidden_norm.weight", H);
    final_norm_w_    = upload_bf16_d2(l0_, st, "norm.weight", H);
    sel_hidden_proj_ = upload_bf16_d2(l0_, st, "candidate_selector.hidden_projection.weight", (size_t)cfg_.selector_rank * H);
    sel_pred_cb_     = upload_bf16_d2(l0_, st, "candidate_selector.predecessor_codebook", V * (size_t)cfg_.selector_rank);
    sel_succ_cb_     = upload_bf16_d2(l0_, st, "candidate_selector.successor_codebook", V * (size_t)cfg_.selector_rank);

    D2Stage stage(l0_, 64ULL * 1024 * 1024);
    int G = cfg_.hidden_size / cfg_.conv_group_size;
    int conv_proj_n = 2 * cfg_.conv_kernel_size * G;
    int q_dim = cfg_.num_heads * cfg_.head_dim;
    int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        std::string lp = "layers." + std::to_string(l);
        lw.input_layernorm          = upload_bf16_d2(l0_, st, lp + ".input_layernorm.weight", H);
        lw.post_attention_layernorm = upload_bf16_d2(l0_, st, lp + ".post_attention_layernorm.weight", H);
        lw.q_norm                   = upload_bf16_d2(l0_, st, lp + ".self_attn.q_norm.weight", 128);
        lw.k_norm                   = upload_bf16_d2(l0_, st, lp + ".self_attn.k_norm.weight", 128);
        lw.attn_base_kernel         = upload_bf16_d2(l0_, st, lp + ".attention_conv.base_kernel", 4 * H);
        lw.mlp_base_kernel          = upload_bf16_d2(l0_, st, lp + ".mlp_conv.base_kernel", 4 * H);

        lw.attn_conv_proj = load_fused_d2(l0_, st, stage, {lp + ".attention_conv.kernel_projection"}, 128, cfg_.hidden_size, conv_proj_n);
        lw.mlp_conv_proj  = load_fused_d2(l0_, st, stage, {lp + ".mlp_conv.kernel_projection"}, 128, cfg_.hidden_size, conv_proj_n);
        lw.qkv_proj       = load_fused_d2(l0_, st, stage, {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"}, 128, cfg_.hidden_size, q_dim + 2 * kv_dim);
        lw.kv_proj_ctx    = load_fused_d2(l0_, st, stage, {lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"}, 128, cfg_.hidden_size, 2 * kv_dim);
        lw.o_proj         = load_fused_d2(l0_, st, stage, {lp + ".self_attn.o_proj"}, 128, q_dim, cfg_.hidden_size);
        lw.mlp_gate_up    = load_fused_d2(l0_, st, stage, {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, 128, cfg_.hidden_size, 2 * cfg_.intermediate_size);
        lw.mlp_down       = load_fused_d2(l0_, st, stage, {lp + ".mlp.down_proj"}, 128, cfg_.intermediate_size, cfg_.hidden_size);

        if (!cfg_.dspine_gate_tensor.empty()) {
            lw.inj_gate = upload_bf16_d2(l0_, st, dspine_gate_name(cfg_.dspine_gate_tensor, l), H);
        }
        lw.k_cache = l0_.alloc_device(kv_ring_bytes(), 64);
        lw.v_cache = l0_.alloc_device(kv_ring_bytes(), 64);
        if (kv_i8_) {
            lw.k_scale = l0_.alloc_device(kv_scale_bytes(), 64);
            lw.v_scale = l0_.alloc_device(kv_scale_bytes(), 64);
        }
    }

    if (!c_lmhead_path.empty()) {
        SafetensorsStore cst;
        cst.open_file(c_lmhead_path);
        const auto& id_ti = cst.get("lm_head.id_map");
        if (id_ti.dtype != "I64" || id_ti.shape.size() != 1) {
            throw std::runtime_error("DFlash2 C-INT4 lm_head: unexpected lm_head.id_map dtype/shape");
        }
        int vc = (int)id_ti.shape[0];
        const auto* id64 = reinterpret_cast<const int64_t*>(id_ti.data);
        std::vector<int32_t> id32(vc);
        std::vector<uint8_t> seen((size_t)cfg_.vocab_size, 0);
        for (int i = 0; i < vc; ++i) {
            if (id64[i] < 0 || id64[i] >= cfg_.vocab_size) {
                throw std::runtime_error("DFlash2 C-INT4 lm_head: id_map entry out of target vocab range");
            }
            if (seen[(size_t)id64[i]]) {
                throw std::runtime_error("DFlash2 C-INT4 lm_head: duplicate token ID in id_map (fail-closed DNR-014)");
            }
            seen[(size_t)id64[i]] = 1;
            id32[i] = (int32_t)id64[i];
        }
        d_c_id_map_ = l0_.alloc_device((size_t)vc * sizeof(int32_t), 64);
        l0_.h2d(d_c_id_map_, id32.data(), (size_t)vc * sizeof(int32_t));
        l0_.sync();
        c_lmhead_ = load_fused_d2(l0_, cst, stage, {"lm_head"}, 128, cfg_.hidden_size, vc);
        has_c_lmhead_ = true;
    } else if (target_.vocab_.count < target_.cfg_.vocab_size) {
        throw std::runtime_error(
            "Fail-closed: Qwen3DFlash2Drafter without --dflash2-lmhead requires an unsharded target lm_head "
            "(pass --dflash2-lmhead or --bf16-lmh under --tp > 1)");
    }
}

static constexpr int kGatherChunk = 4096;

void Qwen3DFlash2Drafter::init_compact_head(const std::string& vocab_map_path) {
    const int V = cfg_.vocab_size;
    const int H = cfg_.hidden_size;
    std::vector<int> fixed;
    if (!vocab_map_path.empty()) {
        fixed = read_vocab_map_q3(vocab_map_path, V);
    } else {
        int n_stat = 65536;
        // Strict: XE_DFLASH_COMPACT_V must be an integer in [256, V]. The old atoi()+clamp() silently turned
        // "abc" into 256 and an oversized value into V, so a typo produced a different head shape than asked.
        n_stat = (int)env_int("XE_DFLASH_COMPACT_V", n_stat, 256, V);
        n_stat = std::min(n_stat, V);
        fixed.resize((size_t)n_stat);
        std::iota(fixed.begin(), fixed.end(), 0);
    }
    int r_n = 4096;
    r_n = (int)env_int("XE_DFLASH_RING_V", r_n, 256, 32768);
    static_n_ = (int)fixed.size();
    int hv = ((static_n_ + r_n + 15) / 16) * 16;
    if (hv >= V) {
        head_kind_ = HeadKind::TargetInt8;
        head_v_ = V;
        return;
    }
    head_v_ = hv;
    ring_n_ = head_v_ - static_n_;

    const size_t w_bytes = ((size_t)head_v_ / 16) * ((size_t)H / 32) * 128 * sizeof(uint32_t);
    head_w_       = l0_.alloc_device(w_bytes, 64);
    head_sc_      = l0_.alloc_device((size_t)head_v_ * sizeof(float), 64);
    d_head_ids_   = static_cast<int*>(l0_.alloc_device((size_t)head_v_ * sizeof(int), 64));
    d_head_pairs_ = static_cast<int*>(l0_.alloc_device((size_t)kGatherChunk * 2 * sizeof(int), 64));
    h_head_pairs_ = static_cast<int*>(l0_.alloc_host((size_t)kGatherChunk * 2 * sizeof(int), 64));

    id_to_slot_.assign((size_t)V, -1);
    lru_.assign((size_t)head_v_, LruNode{});
    for (int s = 0; s < static_n_; ++s) {
        int id = fixed[s];
        id_to_slot_[id] = s;
        lru_[s].id = id;
    }
    // Pre-fill ring slots with unused vocab IDs so every slot evaluates cleanly without duplicate candidates.
    int next_id = 0;
    for (int s = static_n_; s < head_v_; ++s) {
        while (next_id < V && id_to_slot_[next_id] >= 0) ++next_id;
        int id = (next_id < V) ? next_id++ : 0;
        if (id_to_slot_[id] < 0) id_to_slot_[id] = s;
        lru_[s].id = id;
    }
    lru_head_ = static_n_;
    lru_tail_ = head_v_ - 1;
    for (int s = static_n_; s < head_v_; ++s) {
        lru_[s].prev = (s == static_n_) ? -1 : (s - 1);
        lru_[s].next = (s == head_v_ - 1) ? -1 : (s + 1);
    }

    for (int off = 0; off < head_v_; off += kGatherChunk) {
        int cnt = std::min(kGatherChunk, head_v_ - off);
        for (int i = 0; i < cnt; ++i) {
            h_head_pairs_[2 * i + 0] = off + i;
            h_head_pairs_[2 * i + 1] = lru_[off + i].id;
        }
        put_head_rows(cnt);
    }
}

void Qwen3DFlash2Drafter::put_head_rows(int n) {
    if (n <= 0) return;
    if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
    ingest_wait();
    l0_.h2d(d_head_pairs_, h_head_pairs_, (size_t)n * 2 * sizeof(int));
    l0_.launch(k_head_gather_, (uint32_t)n, 1, 1, 64, 1, 1,
               target_.lm_head_i8_w_, target_.lm_head_i8_sc_,
               target_.lm_head_i8_w_, target_.lm_head_i8_sc_,
               d_head_pairs_, head_w_, head_sc_, d_head_ids_,
               cfg_.vocab_size, cfg_.hidden_size / 32);
    l0_.sync();
}

void Qwen3DFlash2Drafter::lru_touch(int s) {
    if (s < static_n_ || s == lru_tail_) return;
    int p = lru_[s].prev, nx = lru_[s].next;
    if (p >= 0) lru_[p].next = nx; else lru_head_ = nx;
    if (nx >= 0) lru_[nx].prev = p;
    lru_[s].prev = lru_tail_;
    lru_[s].next = -1;
    if (lru_tail_ >= 0) lru_[lru_tail_].next = s;
    else lru_head_ = s;
    lru_tail_ = s;
}

void Qwen3DFlash2Drafter::lru_reset() {
    if (head_kind_ != HeadKind::CompactInt8 || ring_n_ <= 0) return;
    lru_head_ = static_n_;
    lru_tail_ = head_v_ - 1;
    for (int s = static_n_; s < head_v_; ++s) {
        lru_[s].prev = (s == static_n_) ? -1 : (s - 1);
        lru_[s].next = (s == head_v_ - 1) ? -1 : (s + 1);
    }
}

void Qwen3DFlash2Drafter::observe_tokens(const int* ids, int n) {
    if (head_kind_ != HeadKind::CompactInt8 || ids == nullptr || n <= 0) return;
    const int V = cfg_.vocab_size;
    int gathered = 0;
    for (int i = 0; i < n; ++i) {
        int id = ids[i];
        if (id < 0 || id >= V) continue;
        int cur = id_to_slot_[id];
        if (cur >= 0) {
            lru_touch(cur);
            continue;
        }
        int victim = lru_head_;
        if (victim < static_n_) continue;
        if (lru_[victim].id >= 0 && lru_[victim].id < V && id_to_slot_[lru_[victim].id] == victim) {
            id_to_slot_[lru_[victim].id] = -1;
        }
        lru_[victim].id = id;
        id_to_slot_[id] = victim;
        lru_touch(victim);
        h_head_pairs_[2 * gathered + 0] = victim;
        h_head_pairs_[2 * gathered + 1] = id;
        ++gathered;
        if (gathered == kGatherChunk) {
            put_head_rows(gathered);
            gathered = 0;
        }
    }
    if (gathered > 0) put_head_rows(gathered);
}

void Qwen3DFlash2Drafter::alloc_scratch() {
    // ingest_context() never processes more than ring_cap_ rows; the draft block itself needs up to 16 act-quant rows.
    size_t max_ctx = (size_t)std::clamp(target_.max_batch_, 16, ring_cap_);
    size_t H = (size_t)cfg_.hidden_size;
    size_t I = (size_t)cfg_.intermediate_size;
    size_t fc_K = cfg_.target_layer_ids.size() * H;
    size_t kv_dim = (size_t)cfg_.num_kv_heads * 128;
    size_t q_dim  = (size_t)cfg_.num_heads * 128;
    size_t conv_n = (size_t)(2 * cfg_.conv_kernel_size * (cfg_.hidden_size / cfg_.conv_group_size));
    size_t max_k  = std::max({fc_K, H, I, q_dim});
    const size_t R = (size_t)draft_rows_; // propose block rows: 8, or 16 with XE_DF_B16 / block_size > 8

    d_fc_out_      = l0_.alloc_device(max_ctx * H * 2, 64);
    d_ctx_norm_    = l0_.alloc_device(max_ctx * H * 2, 64);
    d_ctx_kv_      = l0_.alloc_device(max_ctx * 2 * kv_dim * 2, 64);
    d_h_           = l0_.alloc_device(R * H * 2, 64);
    if (!cfg_.dspine_gate_tensor.empty()) d_h_alt_ = l0_.alloc_device(R * H * 2, 64);
    d_mask_rows_   = l0_.alloc_device((size_t)max_draft() * H * 2, 64);
    d_mask_ids_    = l0_.alloc_device((size_t)max_draft() * sizeof(int), 64);
    d_norm_        = l0_.alloc_device(R * H * 2, 64);
    d_conv_coeff_  = l0_.alloc_device(R * conv_n * 2, 64);
    d_conv_out_    = l0_.alloc_device(R * H * 2, 64);
    d_qkv_         = l0_.alloc_device(R * (q_dim + 2 * kv_dim) * 2, 64);
    d_q_           = l0_.alloc_device(R * q_dim * 2, 64);
    d_kb_          = l0_.alloc_device(R * kv_dim * 2, 64);
    d_vb_          = l0_.alloc_device(R * kv_dim * 2, 64);
    d_attn_part_o_ = l0_.alloc_device(R * cfg_.num_heads * 32 * 128 * sizeof(float), 64);
    d_attn_part_ml_= l0_.alloc_device(R * cfg_.num_heads * 32 * 2 * sizeof(float), 64);
    d_attn_out_    = l0_.alloc_device(R * q_dim * 2, 64);
    d_o_out_       = l0_.alloc_device(R * H * 2, 64);
    d_mlp_gu_      = l0_.alloc_device(R * 2 * I * 2, 64);
    d_mlp_act_     = l0_.alloc_device(R * I * 2, 64);
    d_mlp_out_     = l0_.alloc_device(R * H * 2, 64);

    size_t v_eff = (size_t)head_v_;
    if (has_c_lmhead_) {
        d_c_logits_bf16_ = l0_.alloc_device(R * v_eff * 2, 64);
    }
    if (head_kind_ == HeadKind::CompactInt8 || head_kind_ == HeadKind::TargetInt8) {
        d_lm_wg_val_ = l0_.alloc_device(R * (size_t)lm_wg_ * sizeof(float), 64);
        d_lm_wg_idx_ = l0_.alloc_device(R * (size_t)lm_wg_ * sizeof(int), 64);
    }
    d_unary_logits_  = l0_.alloc_device(R * v_eff * sizeof(float), 64);
    size_t topk_part_n = std::max<size_t>(R * 128 * cfg_.selector_top_k,
                                          R * (size_t)topk16_chunks_ * 16);
    d_topk_part_val_ = l0_.alloc_device(topk_part_n * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device(topk_part_n * sizeof(int), 64);
    d_cand_val_      = l0_.alloc_device(R * cfg_.selector_top_k * sizeof(float), 64);
    d_cand_idx_      = l0_.alloc_device(R * cfg_.selector_top_k * sizeof(int), 64);
    d_sel_hproj_     = l0_.alloc_device(R * cfg_.selector_rank * 2, 64);
    d_edge_scores_   = l0_.alloc_device(R * cfg_.selector_top_k * cfg_.selector_top_k * sizeof(float), 64);
    d_xi8_           = l0_.alloc_device(max_ctx * max_k, 64);
    d_sx_            = l0_.alloc_device(max_ctx * sizeof(float), 64);
    d_anchor_        = static_cast<int*>(l0_.alloc_device(64, 64));
    d_ingest_args_   = static_cast<int*>(l0_.alloc_device(64, 64));

    h_anchor_      = static_cast<int*>(l0_.alloc_host(64, 64));
    h_ingest_args_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_cand_idx_    = static_cast<int*>(l0_.alloc_host(R * cfg_.selector_top_k * sizeof(int), 64));
    h_edge_scores_ = static_cast<float*>(l0_.alloc_host(R * cfg_.selector_top_k * cfg_.selector_top_k * sizeof(float), 64));

    // Precompute scaled mask token embeddings on device once so graph replay only uploads 8 bytes {pos, tok}.
    std::vector<int> mask_ids((size_t)max_draft(), cfg_.mask_token_id);
    l0_.h2d(d_mask_ids_, mask_ids.data(), (size_t)max_draft() * sizeof(int));
    l0_.sync();
    l0_.launch(target_.k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)max_draft(), 1, 256, 1, 1,
               target_.embed_tokens_, d_mask_ids_, d_mask_rows_, (int)H, cfg_.input_embedding_scale);
    l0_.sync();
}

void Qwen3DFlash2Drafter::reset_state() {
    ingest_wait();
    for (auto& lw : layers_) {
        l0_.memset_zero(lw.k_cache, kv_ring_bytes());
        l0_.memset_zero(lw.v_cache, kv_ring_bytes());
        if (kv_i8_) {
            l0_.memset_zero(lw.k_scale, kv_scale_bytes());
            l0_.memset_zero(lw.v_scale, kv_scale_bytes());
        }
    }
    l0_.sync();
    lru_reset();
}

void Qwen3DFlash2Drafter::launch_draft_linear(const Q3PackedLinear& lin, void* x, void* out, int M) {
    void* signs = target_.signs_by_k_.at(lin.K);
    l0_.launch(target_.k_fwht128_actq_, (uint32_t)M, 1, 1, 256, 1, 1,
               x, signs, d_xi8_, d_sx_, lin.K);
    int dump0 = 0;
    if (M <= 8) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(target_.k_dpas_m8_sk4_128_, gx, 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    } else if (M <= 16) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(target_.k_dpas_m16_sk4_128_, gx, 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    } else if (M <= 32) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        l0_.launch(target_.k_dpas_m32_sk4_, gx, 1, 1, 128, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    } else if (M <= 64) {
        uint32_t gx = (uint32_t)((lin.N + 255) / 256);
        l0_.launch(target_.k_dpas_m64_, gx, 1, 1, 256, 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    } else {
        int wg_n = (lin.N <= 5120) ? 8 : 16;
        ze_kernel_handle_t k = (lin.N <= 5120) ? target_.k_dpas_m128_wg8_ : target_.k_dpas_m128_;
        uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
        uint32_t gy = (uint32_t)((M + 127) / 128);
        l0_.launch(k, gx, gy, 1, (uint32_t)(wg_n * 16), 1, 1,
                   d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                   out, target_.d_ci32_dummy_, M, lin.N, lin.K, dump0);
    }
}

void Qwen3DFlash2Drafter::launch_fc_i8(int n_ctx) {
    const int H = cfg_.hidden_size;
    const int fc_K = (int)cfg_.target_layer_ids.size() * H;
    if (n_ctx <= 8) {
        if (H >= 4096) {
            l0_.launch(k_df_i8_m8_nosplit_, (uint32_t)((H + 127) / 128), 1, 1, 128, 1, 1,
                       d_xi8_, d_sx_, fc_i8_.q_pack, fc_i8_.d_row, d_fc_out_, n_ctx, H, fc_K);
        } else {
            l0_.launch(k_df_i8_m8_ks8_, (uint32_t)((H + 31) / 32), 1, 1, 256, 1, 1,
                       d_xi8_, d_sx_, fc_i8_.q_pack, fc_i8_.d_row, d_fc_out_, n_ctx, H, fc_K);
        }
    } else if (n_ctx <= 16 && m16_proj_ && k_df_i8_m16_nosplit_ != nullptr &&
               k_df_i8_m16_ks8_ != nullptr && k_df_i8_m16_ks16_ != nullptr) {
        if (H >= 4096) {
            l0_.launch(k_df_i8_m16_nosplit_, (uint32_t)((H + 127) / 128), 1, 1, 128, 1, 1,
                       d_xi8_, d_sx_, fc_i8_.q_pack, fc_i8_.d_row, d_fc_out_, n_ctx, H, fc_K);
        } else if (H >= 1024) {
            l0_.launch(k_df_i8_m16_ks8_, (uint32_t)((H + 31) / 32), 1, 1, 256, 1, 1,
                       d_xi8_, d_sx_, fc_i8_.q_pack, fc_i8_.d_row, d_fc_out_, n_ctx, H, fc_K);
        } else {
            l0_.launch(k_df_i8_m16_ks16_, (uint32_t)(H / 16), 1, 1, 256, 1, 1,
                       d_xi8_, d_sx_, fc_i8_.q_pack, fc_i8_.d_row, d_fc_out_, n_ctx, H, fc_K);
        }
    } else {
        uint32_t lsz = (n_ctx >= 256) ? 512u : 256u;
        int m_tile = (int)(lsz >> 1);
        l0_.launch(k_i8_prefill_, (uint32_t)((H + 255) / 256), (uint32_t)((n_ctx + m_tile - 1) / m_tile), 1,
                   lsz, 1, 1,
                   d_xi8_, d_sx_, fc_i8_.q_pack, fc_i8_.d_row, d_fc_out_, n_ctx, H, fc_K);
    }
}

void Qwen3DFlash2Drafter::enqueue_ingest(int n_ctx, bool is_graph) {
    const int H = cfg_.hidden_size;
    const int fc_K = (int)cfg_.target_layer_ids.size() * H;
    if (is_graph) {
        if (async_commit_) l0_.barrier();
        l0_.h2d(d_ingest_args_, h_ingest_args_, 2 * sizeof(int));
    }
    void* taps = target_.d_aux_taps_;
    if (fc_is_i8_) {
        l0_.launch(target_.k_actq8_rows_, (uint32_t)n_ctx, 1, 1, 256, 1, 1, taps, d_xi8_, d_sx_, fc_K);
        launch_fc_i8(n_ctx);
    } else {
        uint32_t gx = (uint32_t)((H + 63) / 64);
        uint32_t gy = (uint32_t)((n_ctx + 63) / 64);
        l0_.launch(k_bf16_m64_, gx, gy, 1, 64, 1, 1,
                   taps, fc_weight_, d_fc_out_, n_ctx, H, fc_K);
    }

    l0_.launch(k_rmsnorm_, (uint32_t)n_ctx, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        launch_draft_linear(lw.kv_proj_ctx, d_ctx_norm_, d_ctx_kv_, n_ctx);
        if (is_graph) enqueue_ctx_kv_store(lw, n_ctx);
    }
}

void Qwen3DFlash2Drafter::ingest_context(int pos0, int n_ctx, bool defer) {
    if (n_ctx <= 0) return;
    const int H = cfg_.hidden_size;
    const int fc_K = (int)cfg_.target_layer_ids.size() * H;
    // The context KV is a ring of ring_cap_ positions. Only keep the trailing ring_cap_ rows.
    const int skip = std::max(0, n_ctx - ring_cap_);
    pos0 += skip;
    n_ctx -= skip;

    if (use_graph_ && !l0_.ts_enabled_ && skip == 0 && n_ctx <= 8) {
        ingest_wait();
        if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
        if (graph_ingest_[n_ctx] == nullptr) {
            auto cl = l0_.begin_record();
            enqueue_ingest(n_ctx, /*is_graph=*/true);
            l0_.end_record(cl);
            graph_ingest_[n_ctx] = cl;
        }
        h_ingest_args_[0] = pos0;
        h_ingest_args_[1] = skip;
        if (defer && async_commit_) {
            l0_.submit_recorded(graph_ingest_[n_ctx]);
            ingest_seq_ = l0_.defer_last_submission();
        } else {
            l0_.execute_recorded(graph_ingest_[n_ctx]);
        }
        return;
    }

    ingest_wait();
    void* taps = static_cast<uint16_t*>(target_.d_aux_taps_) + (size_t)skip * fc_K;
    if (fc_is_i8_) {
        l0_.launch(target_.k_actq8_rows_, (uint32_t)n_ctx, 1, 1, 256, 1, 1, taps, d_xi8_, d_sx_, fc_K);
        launch_fc_i8(n_ctx);
    } else {
        uint32_t gx = (uint32_t)((H + 63) / 64);
        uint32_t gy = (uint32_t)((n_ctx + 63) / 64);
        l0_.launch(k_bf16_m64_, gx, gy, 1, 64, 1, 1,
                   taps, fc_weight_, d_fc_out_, n_ctx, H, fc_K);
    }
    l0_.launch(k_rmsnorm_, (uint32_t)n_ctx, 1, 1, 256, 1, 1,
               d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);
    if (kv_i8_) {
        // The INT8 store reads {pos0} from the device, like the recorded ingest. The pinned args may still feed an
        // H2D queued on the immediate list by an earlier deferred eager ingest: finish it before refilling them.
        if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
        h_ingest_args_[0] = pos0;
        h_ingest_args_[1] = skip;
        l0_.h2d(d_ingest_args_, h_ingest_args_, 2 * sizeof(int));
    }
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        launch_draft_linear(lw.kv_proj_ctx, d_ctx_norm_, d_ctx_kv_, n_ctx);
        if (kv_i8_) {
            enqueue_ctx_kv_store(lw, n_ctx);
            continue;
        }
        l0_.launch(k_ctx_kv_, (uint32_t)cfg_.num_kv_heads, (uint32_t)n_ctx, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
                   pos0, cfg_.num_kv_heads, ring_cap_, cfg_.rms_norm_eps);
    }
    if (defer) {
        target_.imm_dirty_ = true;
    } else {
        l0_.sync();
        target_.imm_dirty_ = false;
    }
}

// Context K-norm + RoPE + ring store of n_ctx projected rows at positions d_ingest_args_[0] + 0 .. n_ctx - 1.
void Qwen3DFlash2Drafter::enqueue_ctx_kv_store(const DFlash2LayerWeights& lw, int n_ctx) {
    if (kv_i8_) {
        l0_.launch(k_ctx_kv_dev_i8_, (uint32_t)cfg_.num_kv_heads, (uint32_t)n_ctx, 1, 64, 1, 1,
                   d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale,
                   d_ingest_args_, cfg_.num_kv_heads, ring_cap_, cfg_.rms_norm_eps);
        return;
    }
    l0_.launch(k_ctx_kv_dev_, (uint32_t)cfg_.num_kv_heads, (uint32_t)n_ctx, 1, 64, 1, 1,
               d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache, lw.v_cache,
               d_ingest_args_, cfg_.num_kv_heads, ring_cap_, cfg_.rms_norm_eps);
}

void Qwen3DFlash2Drafter::enqueue_propose(int K, int splits) {
    const int B = 1 + K;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int gqa = Hq / Hkv;
    const int causal = 0;
    const float attn_scale = 1.0f / std::sqrt(128.0f);
    const int pre_side = 0, post_side = 1;

    l0_.barrier();
    l0_.h2d(d_anchor_, h_anchor_, 2 * sizeof(int));
    l0_.launch(target_.k_embed_, (uint32_t)((H + 255) / 256), 1, 1, 256, 1, 1,
               target_.embed_tokens_, static_cast<int*>(d_anchor_) + 1, d_h_, H, cfg_.input_embedding_scale);
    l0_.d2d(static_cast<uint16_t*>(d_h_) + H, d_mask_rows_, (size_t)K * H * sizeof(uint16_t));

    // DSpine (dspine_config): the residual ping-pongs between d_h_ (buffer 0, holds the block embeddings) and
    // d_h_alt_. Layer l reads hbuf[layer_in] and writes hbuf[layer_out]; its MLP add (run at the start of layer
    // l + 1, or before the head) adds g_l * hbuf[layer_in][row - 1], a buffer no launch of the layer writes.
    const bool inject = !cfg_.dspine_gate_tensor.empty();
    void* const hbuf[2] = {d_h_, d_h_alt_};
    const auto mlp_add = [&](int l_prev, void* norm_w) { // the MLP residual add of layer l_prev, then norm_w
        if (!inject) {
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, d_mlp_out_, norm_w, d_norm_, H, cfg_.rms_norm_eps);
            return;
        }
        const DspineLayerBufs pb = dspine_layer_bufs(l_prev);
        l0_.launch(k_add_rmsnorm_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                   hbuf[pb.layer_out], d_mlp_out_, hbuf[pb.layer_out], hbuf[pb.layer_in], layers_[l_prev].inj_gate,
                   norm_w, d_norm_, H, cfg_.rms_norm_eps, 1);
    };

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            mlp_add(l - 1, lw.input_layernorm);
        }

        launch_draft_linear(lw.attn_conv_proj, d_norm_, d_conv_coeff_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_norm_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, pre_side);

        launch_draft_linear(lw.qkv_proj, d_conv_out_, d_qkv_, B);
        l0_.launch(k_qkv_rope_dev_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1,
                   d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_, d_kb_, d_vb_,
                   d_anchor_, Hq, Hkv, cfg_.rms_norm_eps);
        if (kv_i8_) {
            l0_.launch(k_blk_attn_m16_i8_, (uint32_t)(Hkv * ((gqa + 7) / 8)), (uint32_t)splits, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, lw.k_scale, lw.v_scale, d_kb_, d_vb_, d_attn_part_o_,
                       d_attn_part_ml_, d_anchor_, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
        } else if (use_xmx_attn_ && b16_) {
            l0_.launch(k_blk_attn_m16_, (uint32_t)(Hkv * ((gqa + 7) / 8)), (uint32_t)splits, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                       d_anchor_, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
        } else if (use_xmx_attn_) {
            l0_.launch(k_blk_attn_xmx_, (uint32_t)(Hkv * ((gqa + 7) / 8)), (uint32_t)splits, 1, 256, 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                       d_anchor_, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
        } else {
            l0_.launch(k_blk_attn_split_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * gqa), 1, 1,
                       d_q_, lw.k_cache, lw.v_cache, d_kb_, d_vb_, d_attn_part_o_, d_attn_part_ml_,
                       d_anchor_, B, Hq, Hkv, cfg_.sliding_window, ring_cap_, causal, attn_scale);
        }
        l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1,
                   d_attn_part_o_, d_attn_part_ml_, d_attn_out_, Hq, splits);
        launch_draft_linear(lw.o_proj, d_attn_out_, d_o_out_, B);

        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.attn_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, post_side);
        if (inject) {
            const DspineLayerBufs hb = dspine_layer_bufs(l);
            l0_.launch(k_add_rmsnorm_inj_, (uint32_t)B, 1, 1, 256, 1, 1,
                       hbuf[hb.layer_in], d_conv_out_, hbuf[hb.layer_out], hbuf[hb.layer_in], lw.inj_gate,
                       lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps, 0);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1,
                       d_h_, d_conv_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        launch_draft_linear(lw.mlp_conv_proj, d_norm_, d_conv_coeff_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_norm_, d_conv_coeff_, lw.mlp_base_kernel, d_conv_out_,
                   B, H, cfg_.conv_group_size, pre_side);
        launch_draft_linear(lw.mlp_gate_up, d_conv_out_, d_mlp_gu_, B);
        l0_.launch(target_.k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, I);
        launch_draft_linear(lw.mlp_down, d_mlp_act_, d_o_out_, B);
        l0_.launch(k_gconv_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1,
                   d_o_out_, d_conv_coeff_, lw.mlp_base_kernel, d_mlp_out_,
                   B, H, cfg_.conv_group_size, post_side);
    }

    mlp_add(cfg_.num_layers - 1, final_norm_w_);
    void* h_mask = static_cast<uint16_t*>(d_norm_) + H;

    const int top_k = cfg_.selector_top_k;
    int v_eff = head_v_;
    if (head_kind_ == HeadKind::CompactCInt4) {
        launch_draft_linear(c_lmhead_, h_mask, d_c_logits_bf16_, K);
        int tot = K * v_eff;
        l0_.launch(k_bf16_to_f32_, (uint32_t)((tot + 255) / 256), 1, 1, 256, 1, 1,
                   d_c_logits_bf16_, d_unary_logits_, tot);
    } else if (head_kind_ == HeadKind::CompactInt8 || head_kind_ == HeadKind::TargetInt8) {
        const bool compact = (head_kind_ == HeadKind::CompactInt8);
        l0_.launch(target_.k_actq8_rows_, (uint32_t)K, 1, 1, 256, 1, 1, h_mask, d_xi8_, d_sx_, H);
        // qwen4_lm_head_i8_vnni_dpas covers 8 rows: K = 9..15 runs as 8-row slices into the same [K, ...] outputs.
        for_each_row_slice(K, [&](int r0, int m) {
            l0_.launch(target_.k_lm_head_i8_vnni_, (uint32_t)lm_wg_, 1, 1, 128, 1, 1,
                       static_cast<int8_t*>(d_xi8_) + (size_t)r0 * H, static_cast<float*>(d_sx_) + r0,
                       compact ? head_w_ : target_.lm_head_i8_w_, compact ? head_sc_ : target_.lm_head_i8_sc_,
                       static_cast<float*>(d_unary_logits_) + (size_t)r0 * v_eff,
                       static_cast<float*>(d_lm_wg_val_) + (size_t)r0 * lm_wg_,
                       static_cast<int*>(d_lm_wg_idx_) + (size_t)r0 * lm_wg_, m, v_eff, H);
        });
    } else if (target_.shard_.size > 1) {
        target_.draft_candidates(h_mask, d_unary_logits_, K, top_k, d_cand_val_, d_cand_idx_);
    } else {
        target_.project_head(h_mask, d_unary_logits_, K);
    }

    const bool did_tp_draft_cands = (head_kind_ == HeadKind::TargetBf16 && target_.shard_.size > 1);
    if (!did_tp_draft_cands) {
        if (top_k == 16) {
            l0_.launch(k_topk16_s1_, (uint32_t)((topk16_chunks_ + 3) / 4), (uint32_t)K, 1, 64, 1, 1,
                       d_unary_logits_, d_topk_part_val_, d_topk_part_idx_, v_eff, topk16_chunks_);
            l0_.launch(k_topk16_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, topk16_chunks_, top_k);
        } else {
            const int num_wg = 128;
            l0_.launch(target_.k_topk_s1_, (uint32_t)num_wg, (uint32_t)K, 1, 256, 1, 1,
                       d_unary_logits_, d_topk_part_val_, d_topk_part_idx_, v_eff, top_k, num_wg);
            int n_cand = num_wg * top_k;
            l0_.launch(target_.k_topk_s2_, 1, (uint32_t)K, 1, 256, 1, 1,
                       d_topk_part_val_, d_topk_part_idx_, d_cand_val_, d_cand_idx_, n_cand, top_k, v_eff);
        }
    }
    if (head_kind_ == HeadKind::CompactCInt4 || head_kind_ == HeadKind::CompactInt8) {
        void* id_map = (head_kind_ == HeadKind::CompactCInt4) ? d_c_id_map_ : static_cast<void*>(d_head_ids_);
        int nk = K * top_k;
        l0_.launch(k_remap_ids_, (uint32_t)((nk + 255) / 256), 1, 1, 256, 1, 1,
                   d_cand_idx_, id_map, nk);
    }

    l0_.launch(k_bf16_m64_, (uint32_t)((cfg_.selector_rank + 63) / 64), 1, 1, 64, 1, 1,
               h_mask, sel_hidden_proj_, d_sel_hproj_, K, cfg_.selector_rank, H);
    l0_.launch(k_score_edges_dev_, (uint32_t)K, (uint32_t)top_k, 1, 16, 1, 1,
               sel_pred_cb_, sel_succ_cb_, d_sel_hproj_, d_cand_idx_, d_cand_val_,
               d_edge_scores_, d_anchor_, top_k);
    l0_.d2h(h_cand_idx_,    d_cand_idx_,    (size_t)K * top_k * sizeof(int));
    l0_.d2h(h_edge_scores_, d_edge_scores_, (size_t)K * top_k * top_k * sizeof(float));
}

void Qwen3DFlash2Drafter::finish_sample(int K, const SamplingParams& sp, Sampler& sampler,
                                        int* draft_out, int* q_ids_out, float* q_probs_out,
                                        float* conf_out) {
    const int top_k = cfg_.selector_top_k;
    int prev_idx = 0;
    float local_probs[64];
    for (int step = 0; step < K; ++step) {
        const float* row = h_edge_scores_ + ((size_t)step * top_k + prev_idx) * top_k;
        if (conf_out) conf_out[step] = top_prob_t1(row, top_k);
        float* p_dst = q_probs_out ? (q_probs_out + step * top_k) : local_probs;
        int chosen = sampler.sample_small_logits(row, top_k, sp.temperature, p_dst);
        draft_out[step] = h_cand_idx_[step * top_k + chosen];
        if (q_ids_out) {
            std::memcpy(q_ids_out + step * top_k, h_cand_idx_ + step * top_k, (size_t)top_k * sizeof(int));
        }
        prev_idx = chosen;
    }
}

bool Qwen3DFlash2Drafter::propose_submit(int anchor_tok, int anchor_pos, int K) {
    if (!use_graph_ || l0_.ts_enabled_ || K < 1 || K > max_draft()) return false;
    if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
    h_anchor_[0] = anchor_pos;
    h_anchor_[1] = anchor_tok;
    const int splits = q3_dflash_splits(anchor_pos, cfg_.sliding_window, K, 32);
    const int sb = (splits == 1) ? 0 : ((splits == 8) ? 1 : ((splits == 16) ? 2 : 3));
    if (graph_propose_[K][sb] == nullptr) {
        auto cl = l0_.begin_record();
        enqueue_propose(K, splits);
        l0_.end_record(cl);
        graph_propose_[K][sb] = cl;
    }
    l0_.submit_recorded(graph_propose_[K][sb]);
    return true;
}

void Qwen3DFlash2Drafter::propose_finish(int K, const SamplingParams& sp, Sampler& sampler,
                                         int* draft_out, int* q_ids_out, float* q_probs_out,
                                         float* conf_out) {
    l0_.sync_queue();
    ingest_seq_ = 0;
    target_.commit_seq_ = 0;
    last_propose_was_graph_ = true;
    finish_sample(K, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
}

void Qwen3DFlash2Drafter::propose(int anchor_tok, int anchor_pos, int K,
                                  const SamplingParams& sp, Sampler& sampler,
                                  int* draft_out, int* q_ids_out, float* q_probs_out,
                                  float* conf_out) {
    if (K < 1 || K > max_draft()) {
        throw std::runtime_error("DFlash2::propose K out of range [1 .. block_size-1]");
    }
    if (propose_submit(anchor_tok, anchor_pos, K)) {
        propose_finish(K, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
        return;
    }
    ingest_wait();
    if (target_.imm_dirty_) { l0_.sync(); target_.imm_dirty_ = false; }
    h_anchor_[0] = anchor_pos;
    h_anchor_[1] = anchor_tok;
    const int splits = q3_dflash_splits(anchor_pos, cfg_.sliding_window, K, 32);
    enqueue_propose(K, splits);
    l0_.sync();
    last_propose_was_graph_ = false;
    finish_sample(K, sp, sampler, draft_out, q_ids_out, q_probs_out, conf_out);
}

} // namespace xe2
