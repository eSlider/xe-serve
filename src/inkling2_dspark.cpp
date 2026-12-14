// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "json_mini.hpp"
#include <fstream>
#include "inkling2_dspark.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace xe2 {

namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

void check_tensor(const TensorView& tv, const std::string& name,
                  const std::string& expected_dtype,
                  const std::vector<int64_t>& expected_shape) {
    if (tv.dtype != expected_dtype) {
        throw std::runtime_error("DSpark DNR-014 dtype mismatch for " + name +
                                 ": got " + tv.dtype + ", expected " + expected_dtype);
    }
    if (tv.shape != expected_shape) {
        std::string got = "[", exp = "[";
        for (size_t i = 0; i < tv.shape.size(); ++i) { if (i) got += ","; got += std::to_string(tv.shape[i]); }
        got += "]";
        for (size_t i = 0; i < expected_shape.size(); ++i) { if (i) exp += ","; exp += std::to_string(expected_shape[i]); }
        exp += "]";
        throw std::runtime_error("DSpark DNR-014 shape mismatch for " + name +
                                 ": got " + got + ", expected " + exp);
    }
}

void* upload_raw(L0Runtime& l0, const TensorView& tv) {
    void* dev = l0.alloc_device(tv.nbytes);
    l0.h2d(dev, tv.data, tv.nbytes);
    return dev;
}

void* upload_concat(L0Runtime& l0, const std::vector<const TensorView*>& tvs) {
    size_t tot = 0;
    for (auto* tv : tvs) tot += tv->nbytes;
    void* dev = l0.alloc_device(tot);
    size_t off = 0;
    for (auto* tv : tvs) {
        l0.h2d(static_cast<uint8_t*>(dev) + off, tv->data, tv->nbytes);
        off += tv->nbytes;
    }
    return dev;
}

} // namespace

Inkling2DSparkDrafter::Inkling2DSparkDrafter(Inkling2Engine& engine,
                                             const std::string& kernel_dir,
                                             const std::string& model_dir)
    : engine_(engine),
      l0_(engine.l0_),
      D_(engine.cfg_.hidden_size),
      V_(engine.cfg_.unpadded_vocab_size),
      max_seq_(engine.max_seq_),
      ring_cap_(engine.ring_cap_),
      eps_(engine.cfg_.rms_norm_eps),
      softcap_(engine.cfg_.final_logit_softcapping) {
    if (D_ != 2304) {
        throw std::runtime_error("Inkling2DSparkDrafter requires hidden_size == 2304");
    }
    // Fail-closed mtp_config validation (DNR-014 / ADR-005)
    {
        std::ifstream ifs(model_dir + "/config.json");
        if (!ifs) throw std::runtime_error("DSpark cannot open config.json");
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonVal root = JsonParser::parse(txt);
        const JsonVal& mc = root.at("mtp_config");
        if ((int)mc.at("hidden_size").as_int() != 2304 ||
            (int)mc.at("num_hidden_layers").as_int() != 3 ||
            (int)mc.at("intermediate_size").as_int() != 9216 ||
            (int)mc.at("block_size").as_int() != 8 ||
            (int)mc.at("markov_rank").as_int() != 256 ||
            (int)mc.at("sliding_window_size").as_int() != 1024 ||
            std::abs(mc.at("rope_theta").as_double() - 1000000.0) > 1.0) {
            throw std::runtime_error("DSpark fail-closed mtp_config geometry mismatch");
        }
        std::vector<int> exp_taps = {5, 23, 41, 48}, got_taps;
        for (const auto& v : mc.at("target_layer_ids").arr) got_taps.push_back((int)v.as_int());
        if (got_taps != exp_taps) throw std::runtime_error("DSpark fail-closed target_layer_ids mismatch");
        std::vector<int> exp_loc = {0, 2}, got_loc;
        for (const auto& v : mc.at("local_layer_ids").arr) got_loc.push_back((int)v.as_int());
        if (got_loc != exp_loc) throw std::runtime_error("DSpark fail-closed local_layer_ids mismatch");
    }

    mod_ = l0_.load_module(kernel_dir, "inkling2_dspark", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_mix_rmsnorm_          = l0_.get_kernel(mod_, "dsp_mix_rmsnorm");
    k_ctx_kv_store_         = l0_.get_kernel(mod_, "dsp_ctx_kv_store");
    k_embed_block_          = l0_.get_kernel(mod_, "dsp_embed_block");
    k_res_rmsnorm_          = l0_.get_kernel(mod_, "dsp_res_rmsnorm");
    k_block_qk_norm_rope_   = l0_.get_kernel(mod_, "dsp_block_qk_norm_rope");
    k_block_attn_           = l0_.get_kernel(mod_, "dsp_block_attn");
    k_silu_mul_             = l0_.get_kernel(mod_, "dsp_silu_mul");
    k_markov_ctx_           = l0_.get_kernel(mod_, "dsp_markov_ctx");
    k_markov_step_gate_     = l0_.get_kernel(mod_, "dsp_markov_step_gate");
    k_fold_bias_init_       = l0_.get_kernel(mod_, "dsp_fold_bias_init");
    k_quant_row_i8_         = l0_.get_kernel(mod_, "dsp_quant_row_i8");
    k_markov_argmax_i8_s1_  = l0_.get_kernel(mod_, "dsp_markov_bias_argmax_i8_stage1");
    k_markov_argmax_s2_     = l0_.get_kernel(mod_, "dsp_markov_argmax_stage2");
    k_markov_logits_i8_     = l0_.get_kernel(mod_, "dsp_markov_bias_logits_i8");
    mod_xe2_                = l0_.load_module(kernel_dir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");
    k_topk_s1_              = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_              = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");

    SafetensorsStore st;
    st.open_file(model_dir + "/mtp.safetensors");
    if (st.num_tensors() != 54) {
        throw std::runtime_error("DSpark DNR-014 expected 54 tensors in mtp.safetensors, got " +
                                 std::to_string(st.num_tensors()));
    }

    {
        const auto& fw = st.get("fuse_weight");
        check_tensor(fw, "fuse_weight", "BF16", {4, 4});
        const uint16_t* src = reinterpret_cast<const uint16_t*>(fw.data);
        std::vector<float> alpha(16, 0.0f);
        for (int r = 0; r < 4; ++r) {
            float m = -1e30f, v[4];
            for (int c = 0; c < 4; ++c) { v[c] = bf16_to_f32_host(src[r * 4 + c]); if (v[c] > m) m = v[c]; }
            float s = 0.0f;
            for (int c = 0; c < 4; ++c) { v[c] = std::exp(v[c] - m); s += v[c]; }
            for (int c = 0; c < 4; ++c) alpha[r * 4 + c] = v[c] / s;
        }
        fuse_alpha_ = l0_.alloc_device(16 * sizeof(float));
        l0_.h2d(fuse_alpha_, alpha.data(), 16 * sizeof(float));
        l0_.sync();
    }

    const auto& me = st.get("mask_embed");
    check_tensor(me, "mask_embed", "BF16", {D_});
    mask_embed_ = upload_raw(l0_, me);

    const auto& fn = st.get("norm.weight");
    check_tensor(fn, "norm.weight", "BF16", {D_});
    final_norm_w_ = upload_raw(l0_, fn);

    layers_.resize(3);
    for (int l = 0; l < 3; ++l) {
        auto& lw = layers_[l];
        lw.is_local = (l == 0 || l == 2);
        lw.kv_cap = lw.is_local ? ring_cap_ : max_seq_;
        std::string p = "layers." + std::to_string(l) + ".";

        const auto& dn  = st.get(p + "dflare_norm.weight");
        const auto& iln = st.get(p + "input_layernorm.weight");
        const auto& pln = st.get(p + "post_attention_layernorm.weight");
        const auto& qn  = st.get(p + "self_attn.q_norm.weight");
        const auto& kn  = st.get(p + "self_attn.k_norm.weight");
        const auto& knc = st.get(p + "self_attn.k_norm_ctx.weight");
        const auto& qp  = st.get(p + "self_attn.q_proj.weight");
        const auto& kp  = st.get(p + "self_attn.k_proj.weight");
        const auto& vp  = st.get(p + "self_attn.v_proj.weight");
        const auto& kpc = st.get(p + "self_attn.k_proj_ctx.weight");
        const auto& vpc = st.get(p + "self_attn.v_proj_ctx.weight");
        const auto& op  = st.get(p + "self_attn.o_proj.weight");
        const auto& gp  = st.get(p + "mlp.gate_proj.weight");
        const auto& up  = st.get(p + "mlp.up_proj.weight");
        const auto& dp  = st.get(p + "mlp.down_proj.weight");

        check_tensor(dn,  p + "dflare_norm.weight", "BF16", {D_});
        check_tensor(iln, p + "input_layernorm.weight", "BF16", {D_});
        check_tensor(pln, p + "post_attention_layernorm.weight", "BF16", {D_});
        check_tensor(qn,  p + "self_attn.q_norm.weight", "BF16", {128});
        check_tensor(kn,  p + "self_attn.k_norm.weight", "BF16", {128});
        check_tensor(knc, p + "self_attn.k_norm_ctx.weight", "BF16", {128});
        check_tensor(qp,  p + "self_attn.q_proj.weight", "BF16", {3072, D_});
        check_tensor(kp,  p + "self_attn.k_proj.weight", "BF16", {1024, D_});
        check_tensor(vp,  p + "self_attn.v_proj.weight", "BF16", {1024, D_});
        check_tensor(kpc, p + "self_attn.k_proj_ctx.weight", "BF16", {1024, D_});
        check_tensor(vpc, p + "self_attn.v_proj_ctx.weight", "BF16", {1024, D_});
        check_tensor(op,  p + "self_attn.o_proj.weight", "BF16", {D_, 3072});
        check_tensor(gp,  p + "mlp.gate_proj.weight", "BF16", {I_, D_});
        check_tensor(up,  p + "mlp.up_proj.weight", "BF16", {I_, D_});
        check_tensor(dp,  p + "mlp.down_proj.weight", "BF16", {D_, I_});

        lw.dflare_norm_w  = upload_raw(l0_, dn);
        lw.input_ln_w     = upload_raw(l0_, iln);
        lw.post_attn_ln_w = upload_raw(l0_, pln);
        lw.q_norm_w       = upload_raw(l0_, qn);
        lw.k_norm_w       = upload_raw(l0_, kn);
        lw.k_norm_ctx_w   = upload_raw(l0_, knc);
        lw.qkv_proj       = upload_concat(l0_, {&qp, &kp, &vp});
        lw.kv_proj_ctx    = upload_concat(l0_, {&kpc, &vpc});
        lw.o_proj         = upload_raw(l0_, op);
        lw.gate_up_proj   = upload_concat(l0_, {&gp, &up});
        lw.down_proj      = upload_raw(l0_, dp);

        size_t kv_bytes = (size_t)8 * lw.kv_cap * 128 * 2;
        lw.k_cache = l0_.alloc_device(kv_bytes);
        lw.v_cache = l0_.alloc_device(kv_bytes);
    }

    const auto& mdn = st.get("markov_head.dflare_norm.weight");
    const auto& mw1 = st.get("markov_head.markov_w1.weight");
    const auto& rpb = st.get("markov_head.rnn_proj.bias");
    const auto& rpw = st.get("markov_head.rnn_proj.weight");
    const auto& how = st.get("markov_head.hidden_out.weight");
    const auto& hob = st.get("markov_head.hidden_out.bias");

    check_tensor(mdn, "markov_head.dflare_norm.weight", "BF16", {D_});
    if (mw1.dtype != "BF16" || mw1.shape.size() != 2 || mw1.shape[0] < V_ || mw1.shape[1] != 256) {
        throw std::runtime_error("DSpark DNR-014 bad markov_w1.weight shape/dtype");
    }
    check_tensor(rpb, "markov_head.rnn_proj.bias", "BF16", {768});
    check_tensor(rpw, "markov_head.rnn_proj.weight", "BF16", {768, 5120});
    check_tensor(how, "markov_head.hidden_out.weight", "BF16", {D_, 256});
    check_tensor(hob, "markov_head.hidden_out.bias", "BF16", {D_});

    markov_dflare_norm_w_ = upload_raw(l0_, mdn);
    markov_w1_ = upload_raw(l0_, mw1);

    {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(rpb.data);
        std::vector<float> rb(768);
        for (int i = 0; i < 768; ++i) rb[i] = bf16_to_f32_host(src[i]);
        rnn_bias_f32_ = l0_.alloc_device(768 * sizeof(float));
        l0_.h2d(rnn_bias_f32_, rb.data(), 768 * sizeof(float));
        l0_.sync();
    }

    {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(rpw.data);
        std::vector<uint16_t> rec(768 * 512), ctx(768 * 4608);
        for (int r = 0; r < 768; ++r) {
            std::memcpy(&rec[(size_t)r * 512],  src + (size_t)r * 5120,       512 * 2);
            std::memcpy(&ctx[(size_t)r * 4608], src + (size_t)r * 5120 + 512, 4608 * 2);
        }
        w_rec_ = l0_.alloc_device(rec.size() * 2);
        w_ctx_ = l0_.alloc_device(ctx.size() * 2);
        l0_.h2d(w_rec_, rec.data(), rec.size() * 2);
        l0_.h2d(w_ctx_, ctx.data(), ctx.size() * 2);
        l0_.sync();
    }

    const int max_m = engine_.max_m_;
    meta_dev_     = l0_.alloc_device(2 * sizeof(int));
    ctx_mix_buf_  = l0_.alloc_device((size_t)max_m * D_ * 2);
    ctx_kv_buf_   = l0_.alloc_device((size_t)max_m * 2048 * 2);
    f_rnn_buf_    = l0_.alloc_device((size_t)D_ * 2);

    x_buf_        = l0_.alloc_device((size_t)8 * D_ * 2);
    res_buf_      = l0_.alloc_device((size_t)8 * D_ * 2);
    norm_buf_     = l0_.alloc_device((size_t)8 * D_ * 2);
    qkv_buf_      = l0_.alloc_device((size_t)8 * 5120 * 2);
    attn_out_buf_ = l0_.alloc_device((size_t)8 * 3072 * 2);
    gate_up_buf_  = l0_.alloc_device((size_t)8 * (2 * I_) * 2);
    mlp_act_buf_  = l0_.alloc_device((size_t)8 * I_ * 2);
    h_draft_buf_  = l0_.alloc_device((size_t)8 * D_ * 2);

    base_logits_buf_ = l0_.alloc_device((size_t)7 * V_ * 2);
    markov_ctx_buf_  = l0_.alloc_device((size_t)7 * 768 * sizeof(float));
    rnn_state_buf_   = l0_.alloc_device((size_t)256 * 2);
    latent_buf_      = l0_.alloc_device((size_t)256 * 2);
    prev_tok_dev_    = l0_.alloc_device(sizeof(int));
    draft_toks_dev_  = l0_.alloc_device(7 * sizeof(int));

    n_parts_ = (V_ + 63) / 64;
    part_val_buf_ = l0_.alloc_device((size_t)n_parts_ * sizeof(float));
    part_idx_buf_ = l0_.alloc_device((size_t)n_parts_ * sizeof(int));
    draft_logits_f32_ = l0_.alloc_device((size_t)V_ * sizeof(float));
    topk_part_val_    = l0_.alloc_device((size_t)128 * 64 * sizeof(float));
    topk_part_idx_    = l0_.alloc_device((size_t)128 * 64 * sizeof(int));
    topk_val_         = l0_.alloc_device((size_t)64 * sizeof(float));
    topk_idx_         = l0_.alloc_device((size_t)64 * sizeof(int));

    fold_w_i8_ = l0_.alloc_device((size_t)V_ * 256);
    fold_sc_   = l0_.alloc_device((size_t)V_ * sizeof(float));
    fold_bias_ = l0_.alloc_device((size_t)V_ * 2);

    // One-time GPU fold + symmetric INT8 quantization of Markov fold_weight (51.2 MB).
    // Base logits use unmodified BF16 w_unembed_ via 580 GB/s Xe2 XMX (0 extra VRAM)!
    {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(how.data);
        std::vector<uint16_t> hw_t((size_t)256 * D_);
        for (int k = 0; k < D_; ++k) {
            for (int r = 0; r < 256; ++r) hw_t[(size_t)r * D_ + k] = src[(size_t)k * 256 + r];
        }
        l0_.h2d(base_logits_buf_, hw_t.data(), hw_t.size() * 2);
        l0_.sync();

        ze_device_mem_alloc_desc_t ddesc{}; ddesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        void* tmp_fold_bf16 = nullptr;
        ze_check(zeMemAllocDevice(l0_.context_, &ddesc, (size_t)V_ * 256 * 2, 64, l0_.device_, &tmp_fold_bf16),
                 "zeMemAllocDevice(tmp_fold_bf16)");
        l0_.launch(engine_.k_bf16_xmx_bf16_,
                   (uint32_t)(256 / 128), (uint32_t)((V_ + 15) / 16), 1,
                   64, 1, 1,
                   engine_.w_unembed_, base_logits_buf_, tmp_fold_bf16,
                   V_, 256, D_);
        l0_.launch(k_quant_row_i8_, (uint32_t)((V_ + 3) / 4), 1, 1, 64, 1, 1,
                   tmp_fold_bf16, fold_w_i8_, fold_sc_, V_, 256);
        l0_.sync();
        ze_check(zeMemFree(l0_.context_, tmp_fold_bf16), "zeMemFree(tmp_fold_bf16)");

        l0_.h2d(base_logits_buf_, hob.data, hob.nbytes);
        l0_.sync();
        l0_.launch(k_fold_bias_init_, (uint32_t)((V_ + 3) / 4), 1, 1, 64, 1, 1,
                   engine_.w_unembed_, base_logits_buf_, fold_bias_, V_, D_);
        l0_.sync();
    }

    std::printf("[DSpark] Loaded 3L DFlare + BF16 XMX Base + INT8 Folded Markov (graph-replay, total VRAM %.2f GiB)\n",
                l0_.alloc_device_bytes_ / 1073741824.0);
}

void Inkling2DSparkDrafter::ingest_taps(int n_tokens, int pos0) {
    if (n_tokens <= 0) return;
    if (n_tokens > engine_.max_m_) {
        throw std::runtime_error("DSpark ingest_taps n_tokens > max_m");
    }
    uint32_t m_xmx = (uint32_t)((n_tokens + 15) / 16);
    for (int l = 0; l < 3; ++l) {
        const auto& lw = layers_[l];
        void* alpha_row = static_cast<uint8_t*>(fuse_alpha_) + (size_t)l * 4 * sizeof(float);
        l0_.launch(k_mix_rmsnorm_, (uint32_t)n_tokens, 1, 1, 256, 1, 1,
                   engine_.target_taps_buf_, alpha_row, lw.dflare_norm_w, ctx_mix_buf_, D_, eps_);
        l0_.launch(engine_.k_bf16_xmx_bf16_32_, (uint32_t)(2048 / 32), m_xmx, 1, 16, 1, 1,
                   ctx_mix_buf_, lw.kv_proj_ctx, ctx_kv_buf_, n_tokens, 2048, D_);
        l0_.launch(k_ctx_kv_store_, 8, (uint32_t)n_tokens, 1, 64, 1, 1,
                   ctx_kv_buf_, lw.k_norm_ctx_w, lw.k_cache, lw.v_cache,
                   pos0, lw.kv_cap, lw.is_local ? 1 : 0, eps_);
    }

    void* last_tap = static_cast<uint8_t*>(engine_.target_taps_buf_) + (size_t)(n_tokens - 1) * 4 * D_ * 2;
    void* alpha3   = static_cast<uint8_t*>(fuse_alpha_) + (size_t)3 * 4 * sizeof(float);
    l0_.launch(k_mix_rmsnorm_, 1, 1, 1, 256, 1, 1,
               last_tap, alpha3, markov_dflare_norm_w_, f_rnn_buf_, D_, eps_);
    l0_.sync();
}

void Inkling2DSparkDrafter::encode_propose_prefix(int K) {
    l0_.launch(k_embed_block_, 8, 1, 1, 256, 1, 1,
               meta_dev_, engine_.w_embed_, engine_.w_embed_norm_, mask_embed_,
               x_buf_, rnn_state_buf_, prev_tok_dev_, D_, eps_);

    for (int l = 0; l < 3; ++l) {
        const auto& lw = layers_[l];
        int has_res = (l == 0) ? 0 : 1;
        l0_.launch(k_res_rmsnorm_, 8, 1, 1, 256, 1, 1,
                   x_buf_, res_buf_, lw.input_ln_w, norm_buf_, D_, has_res, eps_);
        l0_.launch(engine_.k_bf16_xmx_bf16_, (uint32_t)(5120 / 128), 1, 1, 64, 1, 1,
                   norm_buf_, lw.qkv_proj, qkv_buf_, 8, 5120, D_);
        l0_.launch(k_block_qk_norm_rope_, 32, 8, 1, 64, 1, 1,
                   qkv_buf_, lw.q_norm_w, lw.k_norm_w, meta_dev_, eps_);
        l0_.launch(k_block_attn_, 8, 1, 1, 64, 1, 1,
                   qkv_buf_, lw.k_cache, lw.v_cache, attn_out_buf_,
                   meta_dev_, lw.kv_cap, lw.is_local ? 1 : 0);
        l0_.launch(engine_.k_bf16_xmx_bf16_32_, (uint32_t)(D_ / 32), 1, 1, 16, 1, 1,
                   attn_out_buf_, lw.o_proj, x_buf_, 8, D_, 3072);

        l0_.launch(k_res_rmsnorm_, 8, 1, 1, 256, 1, 1,
                   x_buf_, res_buf_, lw.post_attn_ln_w, norm_buf_, D_, 1, eps_);
        l0_.launch(engine_.k_bf16_xmx_bf16_, (uint32_t)((2 * I_) / 128), 1, 1, 64, 1, 1,
                   norm_buf_, lw.gate_up_proj, gate_up_buf_, 8, 2 * I_, D_);
        l0_.launch(k_silu_mul_, (uint32_t)(I_ / 256), 8, 1, 256, 1, 1,
                   gate_up_buf_, mlp_act_buf_, I_);
        l0_.launch(engine_.k_bf16_xmx_bf16_32_, (uint32_t)(D_ / 32), 1, 1, 16, 1, 1,
                   mlp_act_buf_, lw.down_proj, x_buf_, 8, D_, I_);
    }

    l0_.launch(k_res_rmsnorm_, 8, 1, 1, 256, 1, 1,
               x_buf_, res_buf_, final_norm_w_, h_draft_buf_, D_, 1, eps_);

    void* h_spec = static_cast<uint8_t*>(h_draft_buf_) + (size_t)D_ * 2;
    l0_.launch(engine_.k_bf16_xmx_bf16_, (uint32_t)((V_ + 127) / 128), 1, 1, 64, 1, 1,
               h_spec, engine_.w_unembed_, base_logits_buf_, K, V_, D_);

    l0_.launch(k_markov_ctx_, 768 / 4, (uint32_t)K, 1, 64, 1, 1,
               h_spec, f_rnn_buf_, w_ctx_, rnn_bias_f32_, markov_ctx_buf_, D_);
}

void Inkling2DSparkDrafter::encode_propose(int K) {
    encode_propose_prefix(K);
    for (int s = 0; s < K; ++s) {
        void* ctx_s  = static_cast<uint8_t*>(markov_ctx_buf_) + (size_t)s * 768 * sizeof(float);
        void* base_s = static_cast<uint8_t*>(base_logits_buf_) + (size_t)s * V_ * 2;
        void* slot_s = static_cast<uint8_t*>(draft_toks_dev_) + (size_t)s * sizeof(int);

        l0_.launch(k_markov_step_gate_, 16, 1, 1, 256, 1, 1,
                   ctx_s, rnn_state_buf_, prev_tok_dev_, markov_w1_, w_rec_, latent_buf_);
        l0_.launch(k_markov_argmax_i8_s1_, (uint32_t)n_parts_, 1, 1, 256, 1, 1,
                   latent_buf_, fold_w_i8_, fold_sc_, fold_bias_, base_s,
                   part_val_buf_, part_idx_buf_, V_, softcap_);
        l0_.launch(k_markov_argmax_s2_, 1, 1, 1, 256, 1, 1,
                   part_val_buf_, part_idx_buf_, prev_tok_dev_, slot_s, n_parts_);
    }
}

void Inkling2DSparkDrafter::propose(int anchor_tok, int pos_anchor, int K, int* draft_out) {
    if (K <= 0 || K > 7) {
        throw std::runtime_error("DSpark propose requires 1 <= K <= 7");
    }
    int meta[2] = {anchor_tok, pos_anchor};
    l0_.h2d(meta_dev_, meta, sizeof(meta));
    l0_.sync();

    if (engine_.use_graph_replay_) {
        auto it = propose_graphs_.find(K);
        if (it == propose_graphs_.end()) {
            ze_command_list_handle_t cl = l0_.begin_record();
            encode_propose(K);
            l0_.end_record(cl);
            it = propose_graphs_.emplace(K, cl).first;
        }
        l0_.execute_recorded(it->second);
    } else {
        encode_propose(K);
        l0_.sync();
    }

    l0_.d2h(draft_out, draft_toks_dev_, (size_t)K * sizeof(int));
    l0_.sync();
}

void Inkling2DSparkDrafter::propose_sampled(int anchor_tok, int pos_anchor, int K,
                                            const SamplingParams& sp, Sampler& sampler,
                                            int* draft_out,
                                            std::vector<int>* q_ids_out,
                                            std::vector<float>* q_probs_out) {
    if (K <= 0 || K > 7) {
        throw std::runtime_error("DSpark propose_sampled requires 1 <= K <= 7");
    }
    int meta[2] = {anchor_tok, pos_anchor};
    l0_.h2d(meta_dev_, meta, sizeof(meta));
    l0_.sync();

    if (engine_.use_graph_replay_) {
        auto it = propose_prefix_graphs_.find(K);
        if (it == propose_prefix_graphs_.end()) {
            ze_command_list_handle_t cl = l0_.begin_record();
            encode_propose_prefix(K);
            l0_.end_record(cl);
            it = propose_prefix_graphs_.emplace(K, cl).first;
        }
        l0_.execute_recorded(it->second);
    } else {
        encode_propose_prefix(K);
        l0_.sync();
    }

    if (V_ > 128 * 256 * 12) {
        throw std::runtime_error("DSpark GPU top-K supports vocab_size <= 393216 (got " + std::to_string(V_) + ")");
    }
    const int K_top = (sp.top_k > 0 && sp.top_k <= 64) ? sp.top_k : 64;
    const int num_wg = 128;
    const int n_cand = num_wg * K_top;
    float h_vals[64];
    int   h_idxs[64];

    for (int s = 0; s < K; ++s) {
        void* ctx_s  = static_cast<uint8_t*>(markov_ctx_buf_) + (size_t)s * 768 * sizeof(float);
        void* base_s = static_cast<uint8_t*>(base_logits_buf_) + (size_t)s * V_ * 2;

        l0_.launch(k_markov_step_gate_, 16, 1, 1, 256, 1, 1,
                   ctx_s, rnn_state_buf_, prev_tok_dev_, markov_w1_, w_rec_, latent_buf_);
        l0_.launch(k_markov_logits_i8_, (uint32_t)n_parts_, 1, 1, 256, 1, 1,
                   latent_buf_, fold_w_i8_, fold_sc_, fold_bias_, base_s,
                   draft_logits_f32_, V_, softcap_);
        l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1, 1, 256, 1, 1,
                   draft_logits_f32_, topk_part_val_, topk_part_idx_, V_, K_top, num_wg);
        l0_.launch(k_topk_s2_, 1, 1, 1, 256, 1, 1,
                   topk_part_val_, topk_part_idx_, topk_val_, topk_idx_,
                   n_cand, K_top, V_);
        l0_.d2h(h_vals, topk_val_, (size_t)K_top * sizeof(float));
        l0_.d2h(h_idxs, topk_idx_, (size_t)K_top * sizeof(int));
        l0_.sync();

        int tok = sampler.sample_topk_with_probs(h_vals, h_idxs, K_top, sp, q_ids_out[s], q_probs_out[s]);
        draft_out[s] = tok;
        if (s + 1 < K) {
            l0_.h2d(prev_tok_dev_, &tok, sizeof(int));
            l0_.sync();
        }
    }
}

} // namespace xe2
