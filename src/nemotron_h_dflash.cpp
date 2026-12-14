// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "nemotron_h_dflash.hpp"

#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>

namespace xe2 {
namespace {

using nhdf_detail::nhdf_fail;

const TensorView& expect_bf16(const SafetensorsStore& st, const std::string& name, const std::vector<int64_t>& shape) {
    if (!st.has(name)) nhdf_fail("missing tensor " + name);
    const auto& ti = st.get(name);
    if (ti.dtype != "BF16") nhdf_fail(name + " is " + ti.dtype + ", expected BF16");
    if (ti.shape != shape) {
        std::string got, want;
        for (auto d : ti.shape) got += std::to_string(d) + ",";
        for (auto d : shape) want += std::to_string(d) + ",";
        nhdf_fail(name + " has shape [" + got + "], expected [" + want + "]");
    }
    return ti;
}

void* upload_bf16(L0Runtime& l0, const TensorView& tv) {
    void* d = l0.alloc_device(tv.nbytes, 64);
    l0.h2d(d, tv.data, tv.nbytes);
    return d;
}

Q4Linear int8_rows(L0Runtime& l0, const std::vector<const TensorView*>& parts, int64_t K) {
    if (parts.size() == 1) {
        const auto* p = parts[0];
        return upload_bf16_rows_as_int8_vnni(l0, reinterpret_cast<const uint16_t*>(p->data), (int)(p->nbytes / 2 / K), (int)K);
    }
    std::vector<uint16_t> rows;
    for (const auto* p : parts) {
        const auto* src = reinterpret_cast<const uint16_t*>(p->data);
        rows.insert(rows.end(), src, src + p->nbytes / 2);
    }
    return upload_bf16_rows_as_int8_vnni(l0, rows.data(), (int)(rows.size() / K), (int)K);
}

} // namespace

NemotronHDFlashDrafter::NemotronHDFlashDrafter(NemotronHEngine& target, const std::string& kernel_dir, const std::string& draft_dir)
    : target_(target), l0_(target.l0_) {
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::ifstream ifs(draft_dir + "/config.json");
        if (!ifs) nhdf_fail("cannot open " + draft_dir + "/config.json");
        cfg_ = parse_nemotron_h_dflash_config(std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()));
    }
    const NemotronHConfig& tc = target_.cfg_;
    if (cfg_.hidden_size != tc.hidden_size) nhdf_fail("hidden_size differs from the target");
    if (cfg_.vocab_size != tc.vocab_size) nhdf_fail("vocab_size differs from the target");
    for (int L : cfg_.target_layer_ids) {
        if (L < 0 || L >= tc.num_layers) {
            nhdf_fail("target layer id " + std::to_string(L) + " outside the target's " + std::to_string(tc.num_layers) + " layers");
        }
    }
    n_taps_ = (int)cfg_.target_layer_ids.size();

    const std::string flags = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread";
    const std::string flags128 = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
    mod_df2_ = l0_.load_module(kernel_dir, "qwen3_dflash2", flags);
    mod_q4df_ = l0_.load_module(kernel_dir, "qwen4_dflash2", flags);
    mod_q4df_128_ = l0_.load_module(kernel_dir, "qwen4_dflash2_decode128", flags128);
    mod_q4_128_ = l0_.load_module(kernel_dir, "qwen4_ops_decode128", flags128);
    k_rmsnorm_ = l0_.get_kernel(mod_df2_, "dflash2_rmsnorm_plain_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_df2_, "dflash2_add_rmsnorm_plain_bf16");
    k_embed_blk_ = l0_.get_kernel(mod_df2_, "dflash2_embed_block_bf16");
    k_ctx_kv_ = l0_.get_kernel(mod_df2_, "dflash2_ctx_kv_norm_rope_store_bf16");
    k_taps_gather_ = l0_.get_kernel(mod_q4df_, "q4df_taps_gather_bf16");
    k_qkv_rope_ = l0_.get_kernel(mod_q4df_, "q4df_qkv_norm_rope_bf16");
    k_attn_split_ = l0_.get_kernel(mod_q4df_, "q4df_block_attn_split_bf16");
    k_attn_xmx_ = l0_.try_get_kernel(mod_q4df_, "q4df_block_attn_xmx_bf16");
    k_attn_merge_ = l0_.get_kernel(mod_q4df_, "q4df_attn_merge_bf16");
    k_i8_nosplit_ = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_nosplit");
    k_i8_ks8_ = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks8");
    k_i8_ks16_ = l0_.get_kernel(mod_q4df_128_, "q4df_i8_dpas_m8_ks16");
    k_actq8_ = l0_.get_kernel(mod_q4_128_, "qwen4_actq8_rows");
    k_silu_mul_ = l0_.get_kernel(target_.mod_xe2_, "silu_mul_bf16");
    k_bf16_gemm_ = l0_.get_kernel(mod_df2_, "dflash2_bf16_xmx_m64_bf16");

    const size_t vram_before = l0_.alloc_device_bytes_;
    load_weights(draft_dir);
    alloc_scratch();
    target_.enable_taps(cfg_.target_layer_ids);

    std::string taps;
    for (int L : cfg_.target_layer_ids) taps += (taps.empty() ? "" : ",") + std::to_string(L);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[dflash-nh] %d layers (H=%d I=%d Hq=%d Hkv=%d mask=%d %s) taps=[%s] (output of layer L) rope=%s "
                "proj=fc-bf16,int8-vnni head=target-bf16 max_draft=%d in %.1f ms | drafter VRAM %.2f GiB\n",
                cfg_.num_layers, cfg_.hidden_size, cfg_.intermediate_size, cfg_.num_heads, cfg_.num_kv_heads, cfg_.mask_token_id,
                cfg_.causal ? "causal" : "non-causal", taps.c_str(),
                rope_desc_.c_str(), kMaxDraft, ms,
                (l0_.alloc_device_bytes_ - vram_before) / 1073741824.0);
}

void NemotronHDFlashDrafter::load_weights(const std::string& draft_dir) {
    const int64_t H = cfg_.hidden_size, I = cfg_.intermediate_size, V = cfg_.vocab_size;
    const int64_t Hq = cfg_.num_heads, Hkv = cfg_.num_kv_heads, D = cfg_.head_dim;
    const size_t kv_bytes = (size_t)target_.max_seq_ * Hkv * D * 2;
    size_t want = (size_t)(H * n_taps_ * H) * 2 + (size_t)V * H * 2 +
                  (size_t)cfg_.num_layers * ((size_t)((Hq + 2 * Hkv) * D * H + H * Hq * D + 3 * I * H) + 2 * kv_bytes);
    l0_.check_vram_budget(want, "DFlash (NemotronH) drafter");

    SafetensorsStore st;
    st.open_dir(draft_dir);
    // The full tensor inventory: a stray tensor means a different model (fail closed).
    std::set<std::string> expected = {"fc.weight", "hidden_norm.weight", "norm.weight", "embed_tokens.weight"};
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        for (const char* n : {"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
                              "self_attn.k_norm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
                              "mlp.up_proj.weight", "mlp.down_proj.weight"}) {
            expected.insert(p + n);
        }
    }
    for (const auto& kv : st.tensors()) {
        if (!expected.count(kv.first)) nhdf_fail("unexpected tensor " + kv.first);
    }
    fc_ = upload_bf16(l0_, expect_bf16(st, "fc.weight", {H, n_taps_ * H}));
    embed_ = upload_bf16(l0_, expect_bf16(st, "embed_tokens.weight", {V, H}));
    const TensorView* hn = &expect_bf16(st, "hidden_norm.weight", {H});
    const TensorView* qn0 = &expect_bf16(st, "layers.0.self_attn.q_norm.weight", {D});
    const TensorView* kn0 = &expect_bf16(st, "layers.0.self_attn.k_norm.weight", {D});
    const uint64_t fp = nh_dflash_norm_fingerprint({{hn->data, hn->nbytes}, {qn0->data, qn0->nbytes}, {kn0->data, kn0->nbytes}});
    char fps[24];
    std::snprintf(fps, sizeof fps, "%016llx", (unsigned long long)fp);
    if (const char* name = nh_dflash_apply_plain_rope_override(cfg_, fp)) {
        rope_desc_ = std::string("plain (config YaRN not applied: ") + name + ", weights " + fps + ")";
    } else if (cfg_.rope_type == "yarn") {
        char b[96];
        std::snprintf(b, sizeof b, "yarn x%.0f attn_factor=%.4f (weights %s)", cfg_.yarn_factor, cfg_.attention_factor, fps);
        rope_desc_ = b;
    } else {
        rope_desc_ = "plain";
    }
    hidden_norm_w_ = upload_bf16(l0_, *hn);
    final_norm_w_ = upload_bf16(l0_, expect_bf16(st, "norm.weight", {H}));
    layers_.resize((size_t)cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& lw = layers_[(size_t)l];
        lw.input_layernorm = upload_bf16(l0_, expect_bf16(st, p + "input_layernorm.weight", {H}));
        lw.post_attention_layernorm = upload_bf16(l0_, expect_bf16(st, p + "post_attention_layernorm.weight", {H}));
        lw.q_norm = upload_bf16(l0_, expect_bf16(st, p + "self_attn.q_norm.weight", {D}));
        lw.k_norm = upload_bf16(l0_, expect_bf16(st, p + "self_attn.k_norm.weight", {D}));
        lw.qkv = int8_rows(l0_, {&expect_bf16(st, p + "self_attn.q_proj.weight", {Hq * D, H}),
                                 &expect_bf16(st, p + "self_attn.k_proj.weight", {Hkv * D, H}),
                                 &expect_bf16(st, p + "self_attn.v_proj.weight", {Hkv * D, H})}, H);
        // K|V rows of the fused projection (VNNI blocks [N/16][K/32][8][16] uint32; Hq * D % 16 == 0).
        lw.kv = lw.qkv;
        lw.kv.N = (int)(2 * Hkv * D);
        lw.kv.q_pack = static_cast<uint32_t*>(lw.qkv.q_pack) + (size_t)(Hq * D / 16) * (size_t)(H / 32) * 128;
        lw.kv.d_row = static_cast<float*>(lw.qkv.d_row) + (size_t)(Hq * D);
        lw.o = int8_rows(l0_, {&expect_bf16(st, p + "self_attn.o_proj.weight", {H, Hq * D})}, Hq * D);
        lw.gate_up = int8_rows(l0_, {&expect_bf16(st, p + "mlp.gate_proj.weight", {I, H}),
                                     &expect_bf16(st, p + "mlp.up_proj.weight", {I, H})}, H);
        lw.down = int8_rows(l0_, {&expect_bf16(st, p + "mlp.down_proj.weight", {H, I})}, I);
        lw.k_cache = l0_.alloc_device(kv_bytes, 64);
        lw.v_cache = l0_.alloc_device(kv_bytes, 64);
        l0_.memset_zero(lw.k_cache, kv_bytes);
        l0_.memset_zero(lw.v_cache, kv_bytes);
    }
    l0_.sync();
    st.close_all();
    d_inv_freq_ = l0_.alloc_device(cfg_.inv_freq.size() * sizeof(float), 64);
    l0_.h2d(d_inv_freq_, cfg_.inv_freq.data(), cfg_.inv_freq.size() * sizeof(float));
    l0_.sync();
}

void NemotronHDFlashDrafter::alloc_scratch() {
    const size_t H = cfg_.hidden_size, I = cfg_.intermediate_size;
    const size_t Hq = cfg_.num_heads, Hkv = cfg_.num_kv_heads, D = cfg_.head_dim, V = cfg_.vocab_size;
    const size_t R = kRows;
    num_lm_wg_ = (int)((V + 1023) / 1024);
    auto dev = [&](size_t b) { return l0_.alloc_device(std::max<size_t>(b, 64), 64); };
    d_ctx_in_ = dev(R * n_taps_ * H * 2);
    d_fc_out_ = dev(R * H * 2);
    d_ctx_norm_ = dev(R * H * 2);
    d_ctx_kv_ = dev(R * 2 * Hkv * D * 2);
    d_h_ = dev(R * H * 2);
    d_norm_ = dev(R * H * 2);
    d_qkv_ = dev(R * (Hq + 2 * Hkv) * D * 2);
    d_q_ = dev(R * Hq * D * 2);
    d_kb_ = dev(R * Hkv * D * 2);
    d_vb_ = dev(R * Hkv * D * 2);
    d_part_o_ = dev(R * Hq * kMaxSplits * D * 4);
    d_part_ml_ = dev(R * Hq * kMaxSplits * 2 * 4);
    d_attn_out_ = dev(R * Hq * D * 2);
    d_o_out_ = dev(R * H * 2);
    d_mlp_gu_ = dev(R * 2 * I * 2);
    d_mlp_act_ = dev(R * I * 2);
    d_mlp_out_ = dev(R * H * 2);
    d_xi8_ = dev(R * std::max<size_t>({n_taps_ * H, I, Hq * D, H}));
    d_xsx_ = dev(R * sizeof(float));
    d_anchor_ = dev(64);
    d_logits_ = dev(R * V * sizeof(float));
    d_wg_val_ = dev(R * num_lm_wg_ * sizeof(float));
    d_wg_idx_ = dev(R * num_lm_wg_ * sizeof(int));
    d_out_tok_ = dev(R * sizeof(int));
    h_anchor_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_out_tok_ = static_cast<int*>(l0_.alloc_host(R * sizeof(int), 64));
}

// y[B, N] = x[B, K] W^T: row-wise INT8 activations, then XMX i8 DPAS with exact int32 sums, 8 rows per launch.
void NemotronHDFlashDrafter::launch_proj(void* x, const Q4Linear& w, void* y, int B) {
    const int N = w.N, K = w.K;
    l0_.launch(k_actq8_, (uint32_t)B, 1, 1, 256, 1, 1, x, d_xi8_, d_xsx_, K);
    for (int s = 0; s < B; s += 8) {
        const int m = std::min(8, B - s);
        void* xi = static_cast<int8_t*>(d_xi8_) + (size_t)s * K;
        void* sx = static_cast<float*>(d_xsx_) + s;
        void* ys = static_cast<uint16_t*>(y) + (size_t)s * N;
        if (N >= 4096) {
            l0_.launch(k_i8_nosplit_, (uint32_t)((N + 127) / 128), 1, 1, 128, 1, 1, xi, sx, w.q_pack, w.d_row, ys, m, N, K);
        } else if (N >= 1024) {
            l0_.launch(k_i8_ks8_, (uint32_t)((N + 31) / 32), 1, 1, 256, 1, 1, xi, sx, w.q_pack, w.d_row, ys, m, N, K);
        } else {
            l0_.launch(k_i8_ks16_, (uint32_t)(N / 16), 1, 1, 256, 1, 1, xi, sx, w.q_pack, w.d_row, ys, m, N, K);
        }
    }
}

void NemotronHDFlashDrafter::ingest_context(int pos0, int n, int r0) {
    if (n < 1 || r0 < 0 || r0 + n > NemotronHEngine::kMaxChunk) nhdf_fail("ingest_context rows out of range");
    if (pos0 != ctx_pos_ && pos0 != 0) {
        nhdf_fail("ingest_context at " + std::to_string(pos0) + " does not continue the context (next " + std::to_string(ctx_pos_) + ")");
    }
    if (pos0 + n > target_.max_seq_) nhdf_fail("ingest_context positions out of range");
    const int H = cfg_.hidden_size, Hkv = cfg_.num_kv_heads;
    for (int s = 0; s < n; s += kRows) {
        const int m = std::min(kRows, n - s);
        l0_.launch(k_taps_gather_, (uint32_t)((n_taps_ * H / 8 + 63) / 64), (uint32_t)m, 1, 64, 1, 1, target_.d_taps_,
                   d_ctx_in_, H, n_taps_, NemotronHEngine::kMaxChunk, r0 + s);
        // fc in BF16 (XMX, FP32 sums): row INT8 activations over the 6 concatenated taps, whose scales differ by layer,
        // cost 7 points of acceptance (47.8% -> 54.9% on a 2K chat prompt).
        l0_.launch(k_bf16_gemm_, (uint32_t)((H + 63) / 64), (uint32_t)((m + 63) / 64), 1, 64, 1, 1, d_ctx_in_, fc_, d_fc_out_, m,
                   H, n_taps_ * H);
        l0_.launch(k_rmsnorm_, (uint32_t)m, 1, 1, 256, 1, 1, d_fc_out_, hidden_norm_w_, d_ctx_norm_, H, cfg_.rms_norm_eps);
        for (const auto& lw : layers_) {
            launch_proj(d_ctx_norm_, lw.kv, d_ctx_kv_, m);
            l0_.launch(k_ctx_kv_, (uint32_t)Hkv, (uint32_t)m, 1, 64, 1, 1, d_ctx_kv_, lw.k_norm, d_inv_freq_, lw.k_cache,
                       lw.v_cache, pos0 + s, Hkv, target_.max_seq_, cfg_.rms_norm_eps);
        }
    }
    ctx_pos_ = pos0 + n;
}

void NemotronHDFlashDrafter::propose(int anchor_tok, int anchor_pos, int K, int* draft_out) {
    if (K < 1 || K > kMaxDraft) nhdf_fail("propose K must be in 1.." + std::to_string(kMaxDraft));
    if (anchor_tok < 0 || anchor_tok >= cfg_.vocab_size) nhdf_fail("anchor token outside the vocabulary");
    if (anchor_pos != ctx_pos_) {
        nhdf_fail("propose at " + std::to_string(anchor_pos) + " but the context holds " + std::to_string(ctx_pos_) + " positions");
    }
    if (anchor_pos + K >= target_.max_seq_) nhdf_fail("propose positions out of range");
    const int B = 1 + K;
    const int H = cfg_.hidden_size, I = cfg_.intermediate_size, Hq = cfg_.num_heads, Hkv = cfg_.num_kv_heads;
    const int G = Hq / Hkv, V = cfg_.vocab_size;
    const float attn_scale = cfg_.attention_factor * cfg_.attention_factor / std::sqrt((float)cfg_.head_dim);
    const int window = target_.max_seq_ + 64;  // every context key

    h_anchor_[0] = anchor_pos;
    h_anchor_[1] = anchor_tok;
    l0_.h2d(d_anchor_, h_anchor_, 2 * sizeof(int));
    l0_.launch(k_embed_blk_, (uint32_t)((H + 255) / 256), (uint32_t)B, 1, 256, 1, 1, embed_, d_h_, anchor_tok,
               cfg_.mask_token_id, H, 1.0f);
    l0_.launch(k_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1, d_h_, layers_[0].input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
    const int splits = std::max(1, std::min(kMaxSplits, (anchor_pos + B + 127) / 128));
    static const bool no_xmx_attn = [] {
        const char* v = std::getenv("XE_NO_XMX_ATTN");
        return v != nullptr && v[0] != '\0' && std::string(v) != "0";
    }();
    const bool use_xmx_attn = !no_xmx_attn && k_attn_xmx_ != nullptr && cfg_.head_dim == 128 && B <= 8;
    const int n_hg = (G + 7) / 8;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const Layer& lw = layers_[(size_t)l];
        launch_proj(d_norm_, lw.qkv, d_qkv_, B);
        l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)B, 1, 64, 1, 1, d_qkv_, lw.q_norm, lw.k_norm, d_inv_freq_, d_q_,
                   d_kb_, d_vb_, d_anchor_, Hq, Hkv, cfg_.rms_norm_eps);
        if (use_xmx_attn) {
            l0_.launch(k_attn_xmx_, (uint32_t)(Hkv * n_hg), (uint32_t)splits, 1, 256, 1, 1, d_q_, lw.k_cache,
                       lw.v_cache, d_kb_, d_vb_, d_part_o_, d_part_ml_, d_anchor_, B, Hq, Hkv, window, target_.max_seq_,
                       cfg_.causal ? 1 : 0, attn_scale);
        } else {
            l0_.launch(k_attn_split_, (uint32_t)Hkv, (uint32_t)B, (uint32_t)splits, (uint32_t)(16 * G), 1, 1, d_q_, lw.k_cache,
                       lw.v_cache, d_kb_, d_vb_, d_part_o_, d_part_ml_, d_anchor_, B, Hq, Hkv, window, target_.max_seq_,
                       cfg_.causal ? 1 : 0, attn_scale);
        }
        l0_.launch(k_attn_merge_, (uint32_t)Hq, (uint32_t)B, 1, 16, 1, 1, d_part_o_, d_part_ml_, d_attn_out_, Hq, splits);
        launch_proj(d_attn_out_, lw.o, d_o_out_, B);
        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1, d_h_, d_o_out_, lw.post_attention_layernorm, d_norm_, H,
                   cfg_.rms_norm_eps);
        launch_proj(d_norm_, lw.gate_up, d_mlp_gu_, B);
        l0_.launch(k_silu_mul_, (uint32_t)((I + 2047) / 2048), (uint32_t)B, 1, 256, 1, 1, d_mlp_gu_, d_mlp_act_, I);
        launch_proj(d_mlp_act_, lw.down, d_mlp_out_, B);
        void* next_w = (l + 1 < cfg_.num_layers) ? layers_[(size_t)l + 1].input_layernorm : final_norm_w_;
        l0_.launch(k_add_rmsnorm_, (uint32_t)B, 1, 1, 256, 1, 1, d_h_, d_mlp_out_, next_w, d_norm_, H, cfg_.rms_norm_eps);
    }
    // Draft head over block rows 1..K: the target's own lm_head (BF16, or the EXL3 trellis read in place), greedy argmax.
    void* rows = static_cast<uint16_t*>(d_norm_) + (size_t)H;
    target_.lm_head_rows(rows, d_logits_, K);
    l0_.launch(target_.k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)K, 1, 256, 1, 1, d_logits_, d_wg_val_, d_wg_idx_, V,
               num_lm_wg_);
    l0_.launch(target_.k_argmax_s2_, (uint32_t)K, 1, 1, 256, 1, 1, d_wg_val_, d_wg_idx_, d_out_tok_, num_lm_wg_);
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)K * sizeof(int));
    l0_.sync();
    for (int i = 0; i < K; ++i) draft_out[i] = h_out_tok_[i];
}

} // namespace xe2
