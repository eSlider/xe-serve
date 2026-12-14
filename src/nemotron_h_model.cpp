// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "nemotron_h_model.hpp"

#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "nemotron_h_exl3.hpp"
#include "nemotron_h_layout.hpp"
#include "qwen4_i8_tiers.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>

namespace xe2 {
namespace {

[[noreturn]] void nh_fail(const std::string& why) { throw std::runtime_error("NemotronH engine: " + why + " (fail-closed)"); }

constexpr const int* kSplits = kNhSplits;
int split_bucket(int pos) { return nh_split_bucket(pos); }

} // namespace

NemotronHEngine::NemotronHEngine(L0Runtime& l0, const std::string& kernel_dir, const std::string& model_dir, int max_seq)
    : l0_(l0), max_seq_(max_seq) {
    const auto t0 = std::chrono::steady_clock::now();
    load(kernel_dir, model_dir);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[nemotron_h] %d layers (%d mamba, %d attention, %d moe), H=%d, E=%d top-%d, quant=%s, max_seq=%d, "
                "loaded in %.1f s | GPU alloc %.2f GiB\n",
                cfg_.num_layers, cfg_.count(NemotronHLayer::Mamba), cfg_.count(NemotronHLayer::Attention),
                cfg_.count(NemotronHLayer::Moe), cfg_.hidden_size, cfg_.n_routed_experts, cfg_.top_k, quant_name(cfg_.quant),
                max_seq_, ms / 1000.0, l0_.alloc_device_bytes_ / 1073741824.0);
}

void NemotronHEngine::load(const std::string& kernel_dir, const std::string& model_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) nh_fail("cannot open " + model_dir + "/config.json");
    const JsonVal root = JsonParser::parse(std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()));
    cfg_ = parse_nemotron_h_config(root);
    exl3_ = cfg_.quant == NemotronHQuant::Exl3Mul1;
    if (cfg_.quant != NemotronHQuant::XeBit4Mixed && !exl3_) {
        nh_fail(std::string("checkpoint format '") + quant_name(cfg_.quant) +
                "' has no GPU path; xebit4_mixed (tools/quantize_nemotron_h_xebit4.py) and exl3 mul1 load");
    }
    if (exl3_) nemotron_h_attach_exl3(cfg_, Exl3Config::load_dir(model_dir));  // per-tensor bitrates, fail-closed
    // NemotronH runs the EXL3 dense spine only as int8_had128 (no native dense trellis path), so XE_EXL3_DENSE_I8=0
    // has nothing to select: refuse it rather than silently ignore it.
    if (exl3_ && !exl3_parse_dense_i8_env(std::getenv("XE_EXL3_DENSE_I8"))) {
        nh_fail("XE_EXL3_DENSE_I8=0: NemotronH EXL3 runs the dense spine as int8_had128 only");
    }
    const NemotronHConfig& c = cfg_;
    if (!root.has("max_position_embeddings") || root.at("max_position_embeddings").type != JsonVal::Number) {
        nh_fail("config needs max_position_embeddings");
    }
    const int64_t max_pos = root.at("max_position_embeddings").as_int();
    if (max_seq_ <= 0 || max_seq_ > max_pos) {
        nh_fail("max_seq " + std::to_string(max_seq_) + " must be in [1, max_position_embeddings " + std::to_string(max_pos) + "]");
    }
    const int H = c.hidden_size, E = c.n_routed_experts, D = c.head_dim, Hq = c.num_heads, Hkv = c.num_kv_heads;
    const int GS = c.mamba_inner() / c.mamba_n_groups;
    // EXL3 pads in_proj's output to a multiple of 128; the Mamba kernels read its rows with this stride.
    zx_n_ = exl3_ ? nh_exl3_pad128(c.mamba_in_proj_n()) : c.mamba_in_proj_n();
    // Kernel geometry limits (each check names the kernel that needs it).
    if (D != 128) nh_fail("attn_gqa_bf16_d128 and attn_prefill_gqa_xmx_d128 need head_dim 128");
    if (Hq % Hkv != 0 || Hq / Hkv > 16) nh_fail("attn_gqa_bf16_d128 and attn_prefill_gqa_xmx_d128 need Hq % Hkv == 0 and Hq / Hkv <= 16");
    if (c.mamba_head_dim % 8 != 0 || c.ssm_state_size % 16 != 0) nh_fail("nh_mamba_ssm_step_bf16 needs head_dim % 8 and state % 16");
    if (GS % 256 != 0 || GS / 256 > 8) nh_fail("nh_gated_rmsnorm_bf16 needs a group of 256..2048 in steps of 256");
    if (c.conv_kernel < 2 || c.conv_kernel > 8) nh_fail("nh_mamba_conv_silu_chunk_bf16 needs conv_kernel in [2, 8]");
    if (E > 256 || c.top_k > 16) nh_fail("nh_router_sigmoid_topk needs E <= 256 and top_k <= 16");
    if (!exl3_ && (H % 64 != 0 || c.routed_down_k_pad % 64 != 0 || c.moe_intermediate_size % 16 != 0)) {
        nh_fail("nh_pf_moe_x4_*_xmx_t64 need K % 64 == 0 and the expert width % 16 == 0");
    }
    if (c.ssm_state_size > 128) nh_fail("nh_mamba_ssm_chunk_bf16 keeps at most 128 state values per channel in registers");
    for (int k : {H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size}) {
        if (k % 128 != 0) nh_fail("qwen4_i8_row_prefill needs every int8 input width to be a multiple of 128");
    }
    if (H % 128 != 0 || c.routed_down_k_pad % 128 != 0 || (!exl3_ && c.moe_intermediate_size % 16 != 0)) {
        nh_fail("the routed expert kernels need H and the padded down width to be multiples of 128");
    }
    for (int n : {zx_n_, H, c.q_dim() + 2 * c.kv_dim(), c.shared_intermediate_size}) {
        if (n % 16 != 0) nh_fail("qwen4_i8_row_decode_pf needs every int8 output width to be a multiple of 16");
    }
    // The EXL3 lm_head kernel writes every (padded) vocabulary column; a padded column would join the argmax.
    if (exl3_ && c.vocab_size % 128 != 0) nh_fail("exl3_mul1_lmhead_dec needs vocab_size to be a multiple of 128");

    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops");
    mod_moe_ = l0_.load_module(kernel_dir, "qwen4_moe_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_moe_pre_ = l0_.load_module(kernel_dir, "qwen4_moe_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_i8_ = l0_.load_module(kernel_dir, "qwen4_i8_tiers_decode128", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt");
    mod_i8_pre_ = l0_.load_module(kernel_dir, "qwen4_i8_tiers",
                                  "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread "
                                  "-ze-opt-large-register-file");
    k_embed_ = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_rmsnorm_ = l0_.get_kernel(mod_xe2_, "rmsnorm_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_xe2_, "add_rmsnorm_bf16");
    k_conv_ = l0_.get_kernel(mod_xe2_, "nh_mamba_conv_silu_step_bf16");
    k_ssm_ = l0_.get_kernel(mod_xe2_, "nh_mamba_ssm_step_bf16");
    k_gnorm_ = l0_.get_kernel(mod_xe2_, "nh_gated_rmsnorm_bf16");
    k_relu2_ = l0_.get_kernel(mod_xe2_, "nh_relu2_bf16");
    k_router_ = l0_.get_kernel(mod_xe2_, "nh_router_sigmoid_topk");
    k_qkv_store_ = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_bf16");
    k_attn_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d128");
    k_attn_s2_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_gemv_f32_ = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_ = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_ = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_ = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_ = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_ = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_ = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");
    k_fwht_ = l0_.get_kernel(mod_moe_, "qwen4_fwht128_bf16");
    k_up_ = l0_.get_kernel(mod_moe_, "nh_moe_x4_up_relu2_prerot");
    k_down_ = l0_.get_kernel(mod_moe_, "qwen4_moe_x4_down_red_prerot");
    k_i8_ = l0_.get_kernel(mod_i8_, "qwen4_i8_row_decode_pf");
    k_i8_pre_ = l0_.get_kernel(mod_i8_pre_, "qwen4_i8_row_prefill");
    k_bucket_hist_ = l0_.get_kernel(mod_moe_, "qwen4_moe_bucket_slm_hist");
    k_bucket_scatter_ = l0_.get_kernel(mod_moe_, "qwen4_moe_bucket_slm_scatter");
    k_up_tile_ = l0_.get_kernel(mod_moe_pre_, "nh_pf_moe_x4_up_relu2_xmx_t64");
    k_down_tile_ = l0_.get_kernel(mod_moe_pre_, "nh_pf_moe_x4_down_xmx_t64");
    k_moe_reduce_ = l0_.get_kernel(mod_moe_, "nh_moe_reduce_sorted_bf16");
    k_conv_chunk_ = l0_.get_kernel(mod_xe2_, "nh_mamba_conv_silu_chunk_bf16");
    k_conv_state_ = l0_.get_kernel(mod_xe2_, "nh_mamba_conv_state_chunk_bf16");
    k_ssm_chunk_ = l0_.get_kernel(mod_xe2_, "nh_mamba_ssm_chunk_bf16");
    k_attn_pre_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_xmx_d128");
    if (exl3_) load_exl3_kernels(kernel_dir);

    SafetensorsStore st;
    st.open_dir(model_dir);
    {
        std::map<std::string, NemotronHTensorInfo> inv;
        for (const auto& kv : st.tensors()) inv[kv.first] = {kv.second.dtype, kv.second.shape};
        (void)validate_nemotron_h_tensors(c, inv);  // every name, dtype and shape; throws naming the first mismatch
    }

    // VRAM: every tensor is resident (int8 linears keep their byte size after VNNI packing; an EXL3 dense linear
    // becomes K * Np int8 + Np FP32 scales instead of its trellis), plus KV and state.
    uint64_t weight_bytes = 0;
    for (const auto& kv : st.tensors()) weight_bytes += kv.second.nbytes;
    if (exl3_) {
        for (const NhExl3Linear& lin : nemotron_h_exl3_linears(c)) {
            if (lin.role != NhExl3Role::Dense) continue;
            const uint64_t Np = (uint64_t)nh_exl3_pad128(lin.N);
            weight_bytes += (uint64_t)lin.K * Np + Np * 4;
            weight_bytes -= st.get(lin.name + ".trellis").nbytes;
        }
    }
    const uint64_t kv_bytes = (uint64_t)c.count(NemotronHLayer::Attention) * 2 * (uint64_t)max_seq_ * Hkv * D * 2;
    const uint64_t state_bytes = (uint64_t)c.count(NemotronHLayer::Mamba) *
                                 ((uint64_t)c.mamba_inner() * c.ssm_state_size * 4 + (uint64_t)(c.conv_kernel - 1) * c.mamba_conv_dim() * 2);
    // Prompt-chunk scratch (kMaxChunk rows, allocated below): every per-row buffer, rounded up by 64 MiB of slack.
    const uint64_t row_bytes = 2ull * (4 * H + 3 * std::max({H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size,
                                                              c.routed_down_k_pad}) +
                                       zx_n_ + c.mamba_conv_dim() + c.mamba_inner() + c.q_dim() + 2 * c.kv_dim() +
                                       2 * c.q_dim() + 3 * c.shared_intermediate_size + 2 * c.top_k * c.routed_down_k_pad +
                                       c.top_k * H + (exl3_ ? c.top_k * std::max(H, c.routed_down_k_pad) : 0)) +
                               4ull * (E + 4 * c.top_k + 3);
    const uint64_t scratch_bytes = (uint64_t)kMaxChunk * row_bytes + (64ull << 20);
    l0_.check_vram_budget(weight_bytes + kv_bytes + state_bytes + scratch_bytes + (256ull << 20),
                          "NemotronH weights + KV + state + prompt-chunk scratch");

    // Hadamard-128 sign vectors of the int8_had128 input widths: the checkpoint's (xebit4_mixed, SHA-256 pinned) or,
    // for EXL3, the engine's own seed-101 vectors that the load-time unpack folds into the weights.
    std::map<int, std::vector<int8_t>> signs_host;
    if (exl3_) {
        for (int k : {H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size}) {
            if (!signs_host.count(k)) signs_host[k] = make_hadamard_signs(k, 101, "", false);
        }
    } else {
        for (const auto& kv : c.hadamard_sign_sha256) signs_host[kv.first] = make_hadamard_signs(kv.first, 101, kv.second, true);
    }
    for (const auto& kv : signs_host) {
        void* d = l0_.alloc_device(kv.second.size(), 64);
        l0_.h2d(d, kv.second.data(), kv.second.size());
        l0_.sync();
        signs_[kv.first] = d;
    }
    for (int k : {H, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size}) {
        if (!signs_.count(k)) nh_fail("no Hadamard sign vector for K = " + std::to_string(k));
    }
    if (!exl3_ && !signs_.count(c.routed_down_k_pad)) nh_fail("no Hadamard sign vector for the routed down width");

    SafetensorsStore::H2DStream stream(l0_);
    auto raw = [&](const std::string& name) {
        const TensorView& tv = st.get(name);
        void* d = l0_.alloc_device(tv.nbytes, 64);
        stream.upload(st, tv, d);
        return d;
    };
    auto upload_i8 = [&](I8Linear& lin, const std::vector<int8_t>& w, const std::vector<float>& sc) {
        const std::vector<uint32_t> vn = i8tiers::i8_pack_vnni(w.data(), lin.N, lin.K);
        lin.w = l0_.alloc_device(vn.size() * 4, 64);
        lin.sc = l0_.alloc_device(sc.size() * 4, 64);
        l0_.h2d(lin.w, vn.data(), vn.size() * 4);
        l0_.h2d(lin.sc, sc.data(), sc.size() * 4);
        l0_.sync();
        lin.ks = i8tiers::i8_dec_pf_ks(lin.N, lin.K, 8, true);
    };
    // int8_had128 linears (row-concatenated when several share one input): VNNI pack on the host, then upload.
    auto i8lin = [&](const std::vector<std::string>& names) {
        I8Linear lin;
        std::vector<int8_t> w;
        std::vector<float> sc;
        for (const auto& n : names) {
            const TensorView& tw = st.get(n + ".i8_weight");
            const TensorView& ts = st.get(n + ".i8_scale");
            const int N = (int)tw.shape[0], K = (int)tw.shape[1];
            if (lin.K != 0 && lin.K != K) nh_fail("fused int8 linears disagree on K at " + n);
            lin.K = K;
            lin.N += N;
            w.insert(w.end(), (const int8_t*)tw.data, (const int8_t*)tw.data + tw.nbytes);
            sc.insert(sc.end(), (const float*)ts.data, (const float*)ts.data + N);
        }
        upload_i8(lin, w, sc);
        return lin;
    };
    const int x3_threads = std::max(1, std::min(32, (int)std::thread::hardware_concurrency()));
    // EXL3 dense linears -> int8_had128 rows (exl3_unpack_part_to_i8_had128 folds the engine's signs for K), rows of
    // several parts concatenated in order. Output widths keep the checkpoint's 128 padding (only in_proj pads; the
    // Mamba kernels read its rows with stride zx_n_ and never read the padded columns).
    auto i8x3 = [&](const std::vector<std::string>& names) {
        I8Linear lin;
        std::vector<int8_t> w;
        std::vector<float> sc;
        for (const auto& n : names) {
            const TensorView& tr = st.get(n + ".trellis");
            const TensorView& mk = st.get(n + ".mul1");
            nemotron_h_exl3_check_mul1(n, mk.data, mk.nbytes);
            const int K = (int)tr.shape[0] * 16, Np = (int)tr.shape[1] * 16, bits2 = c.exl3_bits2.at(n);
            if (lin.K != 0 && lin.K != K) nh_fail("fused EXL3 linears disagree on K at " + n);
            const std::vector<int8_t>& sg = signs_host.at(K);
            const size_t r0 = w.size();
            w.resize(r0 + (size_t)Np * K);
            sc.resize((size_t)lin.N + Np);
            exl3_unpack_part_to_i8_had128(reinterpret_cast<const uint16_t*>(tr.data),
                                          reinterpret_cast<const uint16_t*>(st.get(n + ".suh").data),
                                          reinterpret_cast<const uint16_t*>(st.get(n + ".svh").data), sg.data(), K, Np,
                                          bits2, w.data() + r0, sc.data() + lin.N, x3_threads);
            lin.K = K;
            lin.N += Np;
        }
        upload_i8(lin, w, sc);
        return lin;
    };
    // EXL3 routed experts of one projection, stacked: per expert the canonical super-tile repack, suh and svh (the
    // padded output columns get svh 0, so they come out exactly 0 like the sliced exllamav3 output).
    auto x3stack = [&](const std::string& m, const char* proj, int N_real) {
        X3Stack s;
        const TensorView& tr0 = st.get(m + "experts.0." + proj + ".trellis");
        s.K = (int)tr0.shape[0] * 16;
        s.N = (int)tr0.shape[1] * 16;
        s.bits2 = c.exl3_bits2.at(m + "experts.0." + proj);
        const size_t words = exl3_supertile_words(s.K, s.N, s.bits2);
        std::vector<uint32_t> wp((size_t)E * words);
        std::vector<uint16_t> su((size_t)E * s.K), sv((size_t)E * s.N);
        for (int e = 0; e < E; ++e) {
            const std::string n = m + "experts." + std::to_string(e) + "." + proj;
            const TensorView& mk = st.get(n + ".mul1");
            nemotron_h_exl3_check_mul1(n, mk.data, mk.nbytes);
            std::memcpy(su.data() + (size_t)e * s.K, st.get(n + ".suh").data, (size_t)s.K * 2);
            std::memcpy(sv.data() + (size_t)e * s.N, st.get(n + ".svh").data, (size_t)s.N * 2);
            nh_exl3_zero_pad_svh(sv.data() + (size_t)e * s.N, N_real, s.N);
        }
        std::vector<std::thread> th;
        for (int t = 0; t < x3_threads; ++t) {
            th.emplace_back([&, t] {
                for (int e = t; e < E; e += x3_threads) {
                    const std::string n = m + "experts." + std::to_string(e) + "." + proj;
                    exl3_pack_supertile_into(reinterpret_cast<const uint16_t*>(st.get(n + ".trellis").data), s.K, s.N, s.bits2,
                                             wp.data() + (size_t)e * words, 1);
                }
            });
        }
        for (auto& x : th) x.join();
        s.w = l0_.alloc_device(wp.size() * 4, 64);
        s.suh = l0_.alloc_device(su.size() * 2, 64);
        s.svh = l0_.alloc_device(sv.size() * 2, 64);
        l0_.h2d(s.w, wp.data(), wp.size() * 4);
        l0_.h2d(s.suh, su.data(), su.size() * 2);
        l0_.h2d(s.svh, sv.data(), sv.size() * 2);
        l0_.sync();  // the staging vectors die at return
        return s;
    };
    auto lin = [&](const std::vector<std::string>& names) { return exl3_ ? i8x3(names) : i8lin(names); };
    size_t router_changed = 0;

    embed_ = raw("backbone.embeddings.weight");
    norm_f_ = raw("backbone.norm_f.weight");
    if (exl3_) {
        const TensorView& tr = st.get("lm_head.trellis");
        const TensorView& mk = st.get("lm_head.mul1");
        nemotron_h_exl3_check_mul1("lm_head", mk.data, mk.nbytes);
        lm_x3_.bits2 = c.exl3_bits2.at("lm_head");
        lm_x3_.K = (int)tr.shape[0] * 16;
        lm_x3_.N = (int)tr.shape[1] * 16;
        std::vector<uint32_t> wp;
        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr.data), lm_x3_.K, lm_x3_.N, lm_x3_.bits2, wp, x3_threads);
        lm_x3_.w_pack = l0_.alloc_device(wp.size() * 4, 64);
        l0_.h2d(lm_x3_.w_pack, wp.data(), wp.size() * 4);
        l0_.sync();
        lm_x3_.suh = raw("lm_head.suh");
        lm_x3_.svh = raw("lm_head.svh");
    } else {
        lm_head_ = raw("lm_head.weight");
    }
    layers_.resize((size_t)c.num_layers);
    for (int l = 0; l < c.num_layers; ++l) {
        Layer& L = layers_[(size_t)l];
        const std::string p = "backbone.layers." + std::to_string(l) + ".", m = p + "mixer.";
        L.type = c.layers[(size_t)l];
        L.norm = raw(p + "norm.weight");
        switch (L.type) {
        case NemotronHLayer::Mamba: {
            L.in_proj = lin({m + "in_proj"});
            L.out_proj = lin({m + "out_proj"});
            if (L.in_proj.N != zx_n_) nh_fail("in_proj output width " + std::to_string(L.in_proj.N) + " != " + std::to_string(zx_n_));
            L.conv_w = raw(m + "conv1d.weight");  // [CD, 1, K] == [CD, K]
            L.conv_b = raw(m + "conv1d.bias");
            L.A_log = raw(m + "A_log");
            L.Dskip = raw(m + "D");
            L.dt_bias = raw(m + "dt_bias");
            L.gnorm = raw(m + "norm.weight");
            const size_t cs = (size_t)(c.conv_kernel - 1) * c.mamba_conv_dim() * 2, ss = (size_t)c.mamba_inner() * c.ssm_state_size * 4;
            L.conv_state = l0_.alloc_device(cs, 64);
            L.ssm_state = l0_.alloc_device(ss, 64);
            break;
        }
        case NemotronHLayer::Attention: {
            L.qkv = lin({m + "q_proj", m + "k_proj", m + "v_proj"});
            L.o = lin({m + "o_proj"});
            const size_t kvb = (size_t)max_seq_ * Hkv * D * 2;
            L.k_cache = l0_.alloc_device(kvb, 64);
            L.v_cache = l0_.alloc_device(kvb, 64);
            break;
        }
        case NemotronHLayer::Moe: {
            L.sh_up = lin({m + "shared_experts.up_proj"});
            L.sh_down = lin({m + "shared_experts.down_proj"});
            if (exl3_) {
                // F16 router weight -> BF16 (the router GEMV's input format), F16 bias -> F32 (exact).
                const TensorView& gw = st.get(m + "gate.weight");
                const TensorView& gb = st.get(m + "gate.e_score_correction_bias");
                std::vector<uint16_t> wb((size_t)E * H);
                router_changed += nh_exl3_f16_to_bf16(reinterpret_cast<const uint16_t*>(gw.data), wb.size(), wb.data());
                std::vector<float> bf((size_t)E);
                for (int e = 0; e < E; ++e) bf[(size_t)e] = exl3_f16_to_f32(reinterpret_cast<const uint16_t*>(gb.data)[e]);
                L.router = l0_.alloc_device(wb.size() * 2, 64);
                L.router_bias = l0_.alloc_device(bf.size() * 4, 64);
                l0_.h2d(L.router, wb.data(), wb.size() * 2);
                l0_.h2d(L.router_bias, bf.data(), bf.size() * 4);
                l0_.sync();
                L.x3_up = x3stack(m, "up_proj", c.moe_intermediate_size);
                L.x3_down = x3stack(m, "down_proj", H);
                if (L.x3_up.K != H || L.x3_up.N != c.routed_down_k_pad || L.x3_down.K != c.routed_down_k_pad || L.x3_down.N != H) {
                    nh_fail("routed expert EXL3 geometry differs from the config at layer " + std::to_string(l));
                }
            } else {
                L.router = raw(m + "gate.weight");
                L.router_bias = raw(m + "gate.e_score_correction_bias");
                L.up = {raw(m + "experts.up_proj.q_pack"), raw(m + "experts.up_proj.u_pack"), raw(m + "experts.up_proj.d_row")};
                L.down = {raw(m + "experts.down_proj.q_pack"), raw(m + "experts.down_proj.u_pack"), raw(m + "experts.down_proj.d_row")};
            }
            break;
        }
        }
    }
    l0_.sync();
    if (exl3_) {
        std::printf("[nemotron_h] exl3 mul1: dense spine unpacked to int8_had128, routed experts b%.1f/b%.1f and lm_head "
                    "b%.1f native; router F16->BF16 changed %zu values\n",
                    layers_[1].x3_up.bits2 / 2.0, layers_[1].x3_down.bits2 / 2.0, lm_x3_.bits2 / 2.0, router_changed);
    }

    // Scratch: kMaxChunk rows of every per-token buffer (a decode step uses row 0).
    const int I = c.mamba_inner(), CD = c.mamba_conv_dim(), V = c.vocab_size;
    const int S = c.shared_intermediate_size, Kp = c.routed_down_k_pad, QKV = c.q_dim() + 2 * c.kv_dim();
    const int TK = c.top_k;
    const int wide = std::max({H, I, c.q_dim(), S, Kp});
    const size_t R = (size_t)kMaxChunk;
    auto dev = [&](size_t bytes) {
        void* p = l0_.alloc_device(std::max<size_t>(bytes, 64), 64);
        l0_.memset_zero(p, std::max<size_t>(bytes, 64));
        return p;
    };
    d_tok_ = dev(R * 4); d_pos_ = dev(R * 4);
    d_hidden_ = dev(R * H * 2); d_norm_ = dev(R * H * 2); d_xr_ = dev(R * wide * 2);
    d_zx_ = dev(R * zx_n_ * 2); d_conv_ = dev(R * CD * 2); d_y_ = dev(R * I * 2); d_g_ = dev(R * wide * 2);
    d_gr_ = dev(R * wide * 2); d_delta_ = dev(R * H * 2);
    d_qkv_ = dev(R * QKV * 2); d_q_ = dev(R * c.q_dim() * 2); d_attn_ = dev(R * c.q_dim() * 2);
    d_mid_o_ = dev((size_t)Hq * 128 * D * 4); d_mid_ml_ = dev((size_t)Hq * 128 * 2 * 4);
    d_rlogits_ = dev(R * E * 4); d_ids_ = dev(R * TK * 4); d_wts_ = dev(R * TK * 4);
    d_su_ = dev(R * S * 2); d_sa_ = dev(R * S * 2); d_sar_ = dev(R * S * 2); d_sh_ = dev(R * H * 2);
    d_act_ = dev(R * TK * Kp * 2); d_actr_ = dev(R * TK * Kp * 2);
    {
        const size_t P = R * TK, nb = (P + kBucketChunk - 1) / kBucketChunk, max_tiles = P / kMoeTile + E + 1;
        d_bk_counts_ = dev(nb * (E + 1) * 4); d_bk_tiles_ = dev(max_tiles * 3 * 4); d_bk_ntiles_ = dev(4);
        d_bk_perm_ = dev(P * 4); d_bk_inv_ = dev(P * 4); d_moe_y_ = dev(P * H * 2);
    }
    if (exl3_) {
        d_x3_a_ = dev(R * TK * (size_t)std::max(H, Kp) * 2);
        x3_grp_stride_ = kMaxVerifyRows * TK <= 64 ? 64 : 128;  // qwen4_moe_group_m8: P <= gs <= 128, 4-bit slots
        if (kMaxVerifyRows * TK > 128 || TK > 16) nh_fail("the grouped EXL3 verify MoE needs kMaxVerifyRows * top_k <= 128");
        d_x3_grp_ = dev((size_t)3 * x3_grp_stride_ * 4);
    }
    d_logits_ = dev((size_t)V * 4);
    num_lm_wg_ = (V + 1023) / 1024;
    d_wg_val_ = dev((size_t)num_lm_wg_ * 4); d_wg_idx_ = dev((size_t)num_lm_wg_ * 4); d_out_tok_ = dev(4);
    d_topk_part_val_ = dev((size_t)128 * 64 * 4); d_topk_part_idx_ = dev((size_t)128 * 64 * 4);
    d_topk_val_ = dev(64 * 4); d_topk_idx_ = dev(64 * 4);
    d_mass_part_ = dev(2 * GpuTop64Mass::kMassWorkGroups * 4); d_mass_ = dev(2 * 4);
    zero_inv_freq_ = dev((size_t)D / 2 * 4);
    dummy_ = dev(256);
    ones_ = dev(R * 4);
    const std::vector<float> ones(R, 1.0f);
    l0_.h2d(ones_, ones.data(), R * 4);
    l0_.sync();
    h_tok_ = static_cast<int*>(l0_.alloc_host(256 * sizeof(int), 64));
    h_pos_ = static_cast<int*>(l0_.alloc_host(256 * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_out_ = static_cast<int*>(l0_.alloc_host(64, 64));
    h_chunk_tok_ = static_cast<int*>(l0_.alloc_host(R * sizeof(int), 64));
    h_chunk_pos_ = static_cast<int*>(l0_.alloc_host(R * sizeof(int), 64));
    reset_state();
}

void NemotronHEngine::reset_state() {
    for (Layer& L : layers_) {
        if (L.type != NemotronHLayer::Mamba) continue;
        l0_.memset_zero(L.conv_state, (size_t)(cfg_.conv_kernel - 1) * cfg_.mamba_conv_dim() * 2);
        l0_.memset_zero(L.ssm_state, (size_t)cfg_.mamba_inner() * cfg_.ssm_state_size * 4);
    }
    l0_.sync();
    next_pos_ = 0;
}

void NemotronHEngine::i8(const I8Linear& lin, void* x, void* y) {
    const uint32_t gx = (uint32_t)((lin.N + 16 * (8 / lin.ks) - 1) / (16 * (8 / lin.ks)));
    l0_.launch(k_i8_, gx, 1u, 1u, 128u, 1u, 1u, x, lin.w, lin.sc, y, 1, lin.N, lin.K, lin.ks, 4);
}

// M-row W8A16 XMX GEMM (64 x 128 output tile per work-group) on FWHT128-rotated BF16 rows, same VNNI weights as i8().
void NemotronHEngine::i8_rows(const I8Linear& lin, void* x, void* y, int M) {
    l0_.launch(k_i8_pre_, (uint32_t)((lin.N + 127) / 128), (uint32_t)((M + 63) / 64), 1u, 128u, 1u, 1u, x, lin.w, lin.sc, y,
               M, lin.N, lin.K);
}

void NemotronHEngine::fwht(void* x, void* signs, void* y, int K, int rows) {
    l0_.launch(k_fwht_, (uint32_t)(K / 128), (uint32_t)rows, 1u, 16u, 1u, 1u, x, signs, y, K);
}

// One token through every layer. Hidden stream BF16; each mixer writes d_delta_, which the next norm adds.
void NemotronHEngine::step_body(int num_splits, bool head) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, I = c.mamba_inner(), NP = zx_n_, CD = c.mamba_conv_dim();
    const int Hq = c.num_heads, Hkv = c.num_kv_heads, D = c.head_dim, E = c.n_routed_experts, TK = c.top_k;
    const int Ie = c.moe_intermediate_size, Kp = c.routed_down_k_pad, S = c.shared_intermediate_size;
    const float eps = c.norm_eps;
    void* sH = signs_.at(H);

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), 1u, 1u, 256u, 1u, 1u, embed_, d_tok_, d_hidden_, H, 1.0f);
    for (int l = 0; l < c.num_layers; ++l) {
        const Layer& L = layers_[(size_t)l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, d_hidden_, L.norm, d_norm_, H, eps);
        } else {
            l0_.launch(k_add_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, L.norm, d_norm_, H, eps);
        }
        switch (L.type) {
        case NemotronHLayer::Mamba: {
            fwht(d_norm_, sH, d_xr_, H, 1);
            i8(L.in_proj, d_xr_, d_zx_);  // [z | xBC | dt]
            void* xbc = static_cast<uint16_t*>(d_zx_) + I;
            void* dt = static_cast<uint16_t*>(d_zx_) + I + CD;
            l0_.launch(k_conv_, (uint32_t)((CD + 255) / 256), 1u, 1u, 256u, 1u, 1u, xbc, L.conv_state, L.conv_w, L.conv_b,
                       d_conv_, CD, c.conv_kernel);
            l0_.launch(k_ssm_, (uint32_t)c.mamba_num_heads, (uint32_t)(c.mamba_head_dim / 8), 1u, 128u, 1u, 1u, d_conv_, dt,
                       L.dt_bias, L.A_log, L.Dskip, L.ssm_state, d_y_, c.mamba_num_heads, c.mamba_head_dim, c.mamba_n_groups,
                       c.ssm_state_size, c.time_step_limit_min, c.time_step_limit_max);
            l0_.launch(k_gnorm_, (uint32_t)c.mamba_n_groups, 1u, 1u, 256u, 1u, 1u, d_y_, d_zx_, L.gnorm, d_g_, I, NP,
                       I / c.mamba_n_groups, eps);
            fwht(d_g_, signs_.at(I), d_gr_, I, 1);
            i8(L.out_proj, d_gr_, d_delta_);
            break;
        }
        case NemotronHLayer::Attention: {
            fwht(d_norm_, sH, d_xr_, H, 1);
            i8(L.qkv, d_xr_, d_qkv_);
            l0_.launch(k_qkv_store_, (uint32_t)(Hq + Hkv), 1u, 1u, (uint32_t)(D / 2), 1u, 1u, d_qkv_, d_pos_, zero_inv_freq_,
                       dummy_, dummy_, d_q_, L.k_cache, L.v_cache, Hq, Hkv, D, 0, eps);
            l0_.launch(k_attn_, (uint32_t)num_splits, (uint32_t)Hkv, 1u, (uint32_t)(Hq / Hkv * 16), 1u, 1u, d_q_, L.k_cache,
                       L.v_cache, d_pos_, d_mid_o_, d_mid_ml_, d_attn_, Hq, Hkv, D, num_splits, 0, 0,
                       1.0f / std::sqrt((float)D));
            if (num_splits > 1) {
                l0_.launch(k_attn_s2_, (uint32_t)Hq, 1u, 1u, (uint32_t)D, 1u, 1u, d_mid_o_, d_mid_ml_, d_attn_, Hq, D, num_splits);
            }
            fwht(d_attn_, signs_.at(c.q_dim()), d_gr_, c.q_dim(), 1);
            i8(L.o, d_gr_, d_delta_);
            break;
        }
        case NemotronHLayer::Moe: {
            l0_.launch(k_gemv_f32_, (uint32_t)((E + 127) / 128), 1u, 1u, 64u, 1u, 1u, d_norm_, L.router, d_rlogits_, 1, E, H, 0.0f);
            l0_.launch(k_router_, 1u, 1u, 1u, 256u, 1u, 1u, d_rlogits_, L.router_bias, d_ids_, d_wts_, E, TK,
                       c.norm_topk_prob ? 1 : 0, c.routed_scaling_factor);
            fwht(d_norm_, sH, d_xr_, H, 1);
            i8(L.sh_up, d_xr_, d_su_);
            l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), 1u, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
            fwht(d_sa_, signs_.at(S), d_sar_, S, 1);
            i8(L.sh_down, d_sar_, d_sh_);
            if (exl3_) {
                moe_x3_rows(L, 1);
                break;
            }
            l0_.launch(k_up_, (uint32_t)(Kp / 16), (uint32_t)TK, 1u, 64u, 1u, 1u, d_xr_, L.up.q, L.up.u, L.up.d, d_ids_, d_act_,
                       Ie, Kp, H, E, TK);
            fwht(d_act_, signs_.at(Kp), d_actr_, Kp, TK);
            l0_.launch(k_down_, (uint32_t)(H / 16), 1u, 1u, (uint32_t)(16 * TK), 1u, 1u, d_actr_, L.down.q, L.down.u, L.down.d,
                       (void*)nullptr, d_ids_, d_wts_, d_sh_, ones_, d_delta_, H, Kp, E, TK);
            break;
        }
        }
        if (!tap_slot_.empty() && tap_slot_[(size_t)l] >= 0) capture_tap(l, 1);
    }
    if (!head) return;  // the residual stream is per token; only the Mamba state and the KV cache persist
    const int V = c.vocab_size;
    l0_.launch(k_add_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, norm_f_, d_norm_, H, eps);
    lm_head_rows(d_norm_, d_logits_, 1);
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, 1u, 1u, 256u, 1u, 1u, d_logits_, d_wg_val_, d_wg_idx_, V, num_lm_wg_);
    l0_.launch(k_argmax_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_wg_val_, d_wg_idx_, d_out_tok_, num_lm_wg_);
}

// Mamba-2 chunk kernels: rows are [M, zx_n_] in_proj outputs (xbc and dt point into them), conv rows [M, CD].
void NemotronHEngine::mamba_conv_rows(const Layer& L, void* xbc, void* conv_out, int M) {
    const NemotronHConfig& c = cfg_;
    const int CD = c.mamba_conv_dim();
    l0_.launch(k_conv_chunk_, (uint32_t)((CD + 255) / 256), (uint32_t)((M + 31) / 32), 1u, 256u, 1u, 1u, xbc,
               L.conv_state, L.conv_w, L.conv_b, conv_out, CD, c.conv_kernel, zx_n_, M);
}

void NemotronHEngine::mamba_conv_state_rows(const Layer& L, void* xbc, int M) {
    const NemotronHConfig& c = cfg_;
    const int CD = c.mamba_conv_dim();
    l0_.launch(k_conv_state_, (uint32_t)((CD + 255) / 256), 1u, 1u, 256u, 1u, 1u, xbc, L.conv_state, CD, c.conv_kernel,
               zx_n_, M);
}

void NemotronHEngine::mamba_ssm_rows(const Layer& L, void* conv, void* dt, void* ssm_state, int M) {
    const NemotronHConfig& c = cfg_;
    l0_.launch(k_ssm_chunk_, (uint32_t)c.mamba_num_heads, (uint32_t)((c.mamba_head_dim + 63) / 64), 1u, 256u, 1u, 1u,
               conv, dt, L.dt_bias, L.A_log, L.Dskip, ssm_state, d_y_, c.mamba_num_heads, c.mamba_head_dim, c.mamba_n_groups,
               c.ssm_state_size, c.time_step_limit_min, c.time_step_limit_max, c.mamba_conv_dim(), zx_n_, M);
}

// M prompt tokens (2 <= M <= kMaxChunk, positions in d_pos_) through every layer in one pass. Mixer outputs go to
// d_delta_ [M, H]; with head, the last row continues to the lm_head and argmax.
void NemotronHEngine::chunk_body(int M, bool head) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, I = c.mamba_inner(), NP = zx_n_, CD = c.mamba_conv_dim();
    const int Hq = c.num_heads, Hkv = c.num_kv_heads, D = c.head_dim, E = c.n_routed_experts, TK = c.top_k;
    const int Ie = c.moe_intermediate_size, Kp = c.routed_down_k_pad, S = c.shared_intermediate_size;
    const float eps = c.norm_eps;
    const uint32_t m = (uint32_t)M;
    void* sH = signs_.at(H);

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), m, 1u, 256u, 1u, 1u, embed_, d_tok_, d_hidden_, H, 1.0f);
    for (int l = 0; l < c.num_layers; ++l) {
        const Layer& L = layers_[(size_t)l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, m, 1u, 1u, 256u, 1u, 1u, d_hidden_, L.norm, d_norm_, H, eps);
        } else {
            l0_.launch(k_add_rmsnorm_, m, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, L.norm, d_norm_, H, eps);
        }
        switch (L.type) {
        case NemotronHLayer::Mamba: {
            fwht(d_norm_, sH, d_xr_, H, M);
            i8_rows(L.in_proj, d_xr_, d_zx_, M);  // [M, z | xBC | dt]
            void* xbc = static_cast<uint16_t*>(d_zx_) + I;
            void* dt = static_cast<uint16_t*>(d_zx_) + I + CD;
            mamba_conv_rows(L, xbc, d_conv_, M);
            mamba_conv_state_rows(L, xbc, M);
            mamba_ssm_rows(L, d_conv_, dt, L.ssm_state, M);
            l0_.launch(k_gnorm_, (uint32_t)c.mamba_n_groups, m, 1u, 256u, 1u, 1u, d_y_, d_zx_, L.gnorm, d_g_, I, NP,
                       I / c.mamba_n_groups, eps);
            fwht(d_g_, signs_.at(I), d_gr_, I, M);
            i8_rows(L.out_proj, d_gr_, d_delta_, M);
            break;
        }
        case NemotronHLayer::Attention: {
            fwht(d_norm_, sH, d_xr_, H, M);
            i8_rows(L.qkv, d_xr_, d_qkv_, M);
            l0_.launch(k_qkv_store_, (uint32_t)(Hq + Hkv), m, 1u, (uint32_t)(D / 2), 1u, 1u, d_qkv_, d_pos_, zero_inv_freq_,
                       dummy_, dummy_, d_q_, L.k_cache, L.v_cache, Hq, Hkv, D, 0, eps);
            l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1u, 256u, 1u, 1u, d_q_, L.k_cache, L.v_cache,
                       d_pos_, d_attn_, M, Hq, Hkv, 1.0f / std::sqrt((float)D));
            fwht(d_attn_, signs_.at(c.q_dim()), d_gr_, c.q_dim(), M);
            i8_rows(L.o, d_gr_, d_delta_, M);
            break;
        }
        case NemotronHLayer::Moe: {
            l0_.launch(k_gemv_f32_, (uint32_t)((E + 127) / 128), (uint32_t)((M + 15) / 16), 1u, 64u, 1u, 1u, d_norm_,
                       L.router, d_rlogits_, M, E, H, 0.0f);
            l0_.launch(k_router_, m, 1u, 1u, 256u, 1u, 1u, d_rlogits_, L.router_bias, d_ids_, d_wts_, E, TK,
                       c.norm_topk_prob ? 1 : 0, c.routed_scaling_factor);
            fwht(d_norm_, sH, d_xr_, H, M);
            i8_rows(L.sh_up, d_xr_, d_su_, M);
            l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), m, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
            fwht(d_sa_, signs_.at(S), d_sar_, S, M);
            i8_rows(L.sh_down, d_sar_, d_sh_, M);
            if (exl3_) {
                moe_x3_chunk(L, M);
                break;
            }
            const int P = M * TK;
            // Pairs sorted by expert into tiles of <= kMoeTile; each tile reads its expert's weights once.
            const uint32_t nb = (uint32_t)((P + kBucketChunk - 1) / kBucketChunk);
            const uint32_t max_tiles = (uint32_t)(P / kMoeTile + E + 1);
            l0_.launch(k_bucket_hist_, nb, 1u, 1u, 256u, 1u, 1u, d_ids_, d_bk_counts_, E, P);
            l0_.launch(k_bucket_scatter_, nb, 1u, 1u, 256u, 1u, 1u, d_ids_, d_bk_counts_, d_bk_tiles_, d_bk_ntiles_,
                       d_bk_perm_, d_bk_inv_, E, P, kMoeTile);
            l0_.launch(k_up_tile_, (uint32_t)((Kp + 255) / 256), max_tiles, 1u, 64u, 1u, 1u, d_xr_, L.up.q, L.up.u,
                       L.up.d, d_bk_tiles_, d_bk_ntiles_, d_bk_perm_, d_act_, Ie, Kp, H, TK, E);
            fwht(d_act_, signs_.at(Kp), d_actr_, Kp, P);
            l0_.launch(k_down_tile_, (uint32_t)((H + 255) / 256), max_tiles, 1u, 64u, 1u, 1u, d_actr_, L.down.q,
                       L.down.u, L.down.d, d_bk_tiles_, d_bk_ntiles_, d_moe_y_, H, Kp, E);
            l0_.launch(k_moe_reduce_, (uint32_t)((H + 255) / 256), m, 1u, 256u, 1u, 1u, d_moe_y_, d_bk_inv_, d_ids_,
                       d_wts_, d_sh_, ones_, d_delta_, H, TK, E);
            break;
        }
        }
        if (!tap_slot_.empty() && tap_slot_[(size_t)l] >= 0) capture_tap(l, M);
    }
    if (!head) return;
    const int V = c.vocab_size;
    void* hid = static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H;
    void* dlt = static_cast<uint16_t*>(d_delta_) + (size_t)(M - 1) * H;
    l0_.launch(k_add_rmsnorm_, 1u, 1u, 1u, 256u, 1u, 1u, hid, dlt, norm_f_, d_norm_, H, eps);
    lm_head_rows(d_norm_, d_logits_, 1);
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, 1u, 1u, 256u, 1u, 1u, d_logits_, d_wg_val_, d_wg_idx_, V, num_lm_wg_);
    l0_.launch(k_argmax_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_wg_val_, d_wg_idx_, d_out_tok_, num_lm_wg_);
}

// Exl3Mul1 kernels: 128-GRF prep / decode (qwen4_exl3_decode128) and 256-GRF prefill (qwen4_exl3) modules, as
// Qwen4 loads them. L0Runtime fails closed at creation when a required kernel reports spillMemSize != 0.
void NemotronHEngine::load_exl3_kernels(const std::string& kernel_dir) {
    mod_x3_ = l0_.load_module(kernel_dir, "qwen4_exl3", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_x3_128_ = l0_.load_module(kernel_dir, "qwen4_exl3_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    k_x3_in_ = l0_.get_kernel(mod_x3_128_, "exl3_input_had128_bf16");
    k_x3_moe_in_ = l0_.get_kernel(mod_x3_128_, "exl3_moe_input_had128_bf16");
    k_x3_red_ = l0_.get_kernel(mod_x3_128_, "exl3_moe_weighted_reduce");
    k_x3_grp_ = l0_.get_kernel(mod_moe_, "qwen4_moe_group_m8");
    // Only the bitrates this checkpoint uses: every routed layer's up / down rate and the lm_head rate.
    std::set<int> moe_bits;
    for (const auto& kv : cfg_.exl3_bits2) {
        if (kv.first.find(".experts.") != std::string::npos) moe_bits.insert(kv.second);
    }
    for (int b : moe_bits) {
        const size_t i = (size_t)exl3_bits2_index(b);
        const std::string t = "b" + std::to_string(b);
        k_x3_moe_dec_[i] = l0_.get_kernel(mod_x3_128_, ("exl3_mul1_moe_dec_" + t).c_str());
        k_x3_moe_pre32_[i] = l0_.get_kernel(mod_x3_128_, ("exl3_mul1_moe_pre32_f16_" + t).c_str());
        k_x3_moe_pre_[i] = l0_.get_kernel(mod_x3_, ("exl3_mul1_moe_pre_f16_" + t).c_str());
    }
    const int lb = cfg_.exl3_bits2.at("lm_head");
    k_x3_lm_[(size_t)exl3_bits2_index(lb)] = l0_.get_kernel(mod_x3_128_, ("exl3_mul1_lmhead_dec_b" + std::to_string(lb)).c_str());
}

// FP32 logits of M rows of BF16 lm_head inputs. The EXL3 mul1 kernel is the decode kernel (M <= 16), whose per-row
// arithmetic does not depend on M, so verify rows get the bits of serial steps.
void NemotronHEngine::lm_head_rows(void* x, void* logits, int M) {
    if (M < 1 || M > 16) nh_fail("lm_head_rows needs 1 <= M <= 16");
    const int H = cfg_.hidden_size, V = cfg_.vocab_size;
    if (!exl3_) {
        l0_.launch(k_gemv_f32_, (uint32_t)((V + 127) / 128), (uint32_t)((M + 15) / 16), 1u, 64u, 1u, 1u, x, lm_head_, logits, M,
                   V, H, 0.0f);
        return;
    }
    const Q4Exl3Part& p = lm_x3_;
    l0_.launch(k_x3_in_, (uint32_t)(p.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u, x, p.suh, d_x3_a_, M, p.K);
    l0_.launch(k_x3_lm_[(size_t)exl3_bits2_index(p.bits2)], (uint32_t)((p.N + 127) / 128), 1u, 1u, 512u, 1u, 1u, d_x3_a_,
               p.w_pack, p.svh, logits, M, p.N, p.K, 1);
}

// Routed relu2 experts of M decode / verify rows (P = M * top_k pairs, pair p = row p / top_k): each pair rotates its
// row with its expert's suh, up_proj (padded columns come out 0), relu2, the down_proj rotation, down_proj, then the
// routing-weighted sum plus the shared expert into d_delta_. M = 1 runs one pair per work-group z; verify rows
// (M >= 2) group the pairs by expert (qwen4_moe_group_m8), so each work-group reads its expert's weights once for all
// rows routed to it. exl3_mul1_moe_dec keeps every pair's FP32 chain identical on both paths (M-invariant).
void NemotronHEngine::moe_x3_rows(const Layer& L, int M) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, E = c.n_routed_experts, TK = c.top_k, P = M * TK;
    const X3Stack& u = L.x3_up;
    const X3Stack& d = L.x3_down;
    ze_kernel_handle_t ku = k_x3_moe_dec_[(size_t)exl3_bits2_index(u.bits2)];
    ze_kernel_handle_t kd = k_x3_moe_dec_[(size_t)exl3_bits2_index(d.bits2)];
    void* none = nullptr;
    void* grp = none;
    int gs = 0;
    uint32_t gz = (uint32_t)P;
    if (M >= 2) {
        if (M > kMaxVerifyRows) nh_fail("moe_x3_rows: grouped rows exceed kMaxVerifyRows");
        gs = x3_grp_stride_;
        l0_.launch(k_x3_grp_, 1u, 1u, 1u, (uint32_t)gs, 1u, 1u, d_ids_, d_x3_grp_, P, E, TK);
        grp = d_x3_grp_;
        gz = (uint32_t)std::min(P, gs);  // at most P unique experts
    }
    l0_.launch(k_x3_moe_in_, (uint32_t)(u.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, d_norm_, u.suh, d_ids_, none, d_x3_a_, P, u.K,
               E, TK);
    l0_.launch(ku, (uint32_t)((u.N + 127) / 128), 1u, gz, 512u, 1u, 1u, d_x3_a_, u.w, u.svh, d_act_, d_x3_a_, u.w, u.svh, d_act_,
               d_ids_, grp, P, u.N, u.K, E, TK, gs, 0, 1);
    l0_.launch(k_relu2_, (uint32_t)((u.N + 255) / 256), (uint32_t)P, 1u, 256u, 1u, 1u, d_act_, d_actr_, u.N);
    l0_.launch(k_x3_moe_in_, (uint32_t)(d.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, d_actr_, d.suh, d_ids_, none, d_x3_a_, P, d.K,
               E, 1);
    l0_.launch(kd, (uint32_t)((d.N + 127) / 128), 1u, gz, 512u, 1u, 1u, d_x3_a_, d.w, d.svh, d_moe_y_, d_x3_a_, d.w, d.svh,
               d_moe_y_, d_ids_, grp, P, d.N, d.K, E, TK, gs, 0, 1);
    l0_.launch(k_x3_red_, (uint32_t)((H + 15) / 16), (uint32_t)M, 1u, 16u, 1u, 1u, d_moe_y_, d_wts_, d_sh_, none, d_delta_, M, H,
               TK);
}

// Routed relu2 experts of a prompt chunk: pairs sorted by expert (qwen4 bucket sort) into tiles of up to 32 rows
// (128-GRF kernel; at most 8 pairs per expert on average) or 128 rows, each tile reading its expert's weights once.
// The rotated inputs are in sorted order; up_proj and down_proj scatter their rows back to pair order (Perm).
void NemotronHEngine::moe_x3_chunk(const Layer& L, int M) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, E = c.n_routed_experts, TK = c.top_k, P = M * TK;
    const X3Stack& u = L.x3_up;
    const X3Stack& d = L.x3_down;
    const bool t32 = P <= 8 * E;
    const int tile = t32 ? 32 : 128;
    auto& tbl = t32 ? k_x3_moe_pre32_ : k_x3_moe_pre_;
    ze_kernel_handle_t ku = tbl[(size_t)exl3_bits2_index(u.bits2)];
    ze_kernel_handle_t kd = tbl[(size_t)exl3_bits2_index(d.bits2)];
    const uint32_t nb = (uint32_t)((P + kBucketChunk - 1) / kBucketChunk);
    const uint32_t max_tiles = (uint32_t)(P / tile + E + 1);
    void* none = nullptr;
    l0_.launch(k_bucket_hist_, nb, 1u, 1u, 256u, 1u, 1u, d_ids_, d_bk_counts_, E, P);
    l0_.launch(k_bucket_scatter_, nb, 1u, 1u, 256u, 1u, 1u, d_ids_, d_bk_counts_, d_bk_tiles_, d_bk_ntiles_, d_bk_perm_,
               none, E, P, tile);
    l0_.launch(k_x3_moe_in_, (uint32_t)(u.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, d_norm_, u.suh, d_ids_, d_bk_perm_, d_x3_a_, P,
               u.K, E, TK);
    l0_.launch(ku, max_tiles * (uint32_t)((u.N + 127) / 128), 1u, 1u, 128u, 1u, 1u, d_x3_a_, u.w, u.svh, d_bk_perm_, d_bk_tiles_,
               d_bk_ntiles_, d_act_, P, u.N, u.K, E, 1);
    l0_.launch(k_relu2_, (uint32_t)((u.N + 255) / 256), (uint32_t)P, 1u, 256u, 1u, 1u, d_act_, d_actr_, u.N);
    l0_.launch(k_x3_moe_in_, (uint32_t)(d.K / 128), (uint32_t)P, 1u, 16u, 1u, 1u, d_actr_, d.suh, d_ids_, d_bk_perm_, d_x3_a_, P,
               d.K, E, 1);
    l0_.launch(kd, max_tiles * (uint32_t)((d.N + 127) / 128), 1u, 1u, 128u, 1u, 1u, d_x3_a_, d.w, d.svh, d_bk_perm_, d_bk_tiles_,
               d_bk_ntiles_, d_moe_y_, P, d.N, d.K, E, 1);
    l0_.launch(k_x3_red_, (uint32_t)((H + 15) / 16), (uint32_t)M, 1u, 16u, 1u, 1u, d_moe_y_, d_wts_, d_sh_, none, d_delta_, M, H,
               TK);
}

void NemotronHEngine::forward_batch(const int* tok_ids, const int* positions, int M, int* out_next_tokens,
                                    bool compute_lm_head, float* dump_last_logits) {
    if (M < 1) nh_fail("forward_batch needs M >= 1");
    if (verify_m_ > 0) nh_fail("forward_batch while a verify is pending (call commit_verify first)");
    if (positions[0] != 0 && positions[0] != next_pos_) {
        nh_fail("position " + std::to_string(positions[0]) + " does not continue the sequence (next " +
                std::to_string(next_pos_) + "); the Mamba state cannot rewind");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) nh_fail("token id out of range");
        if (positions[i] != positions[0] + i) nh_fail("positions must be contiguous");
        if (positions[i] >= max_seq_) nh_fail("position beyond max_seq");
    }
    if (positions[0] == 0) reset_state();

    if (M >= 2) {
        // Prompt chunks: immediate command list, synchronized per chunk (the pinned staging is reused).
        l0_.sync();
        for (int i0 = 0; i0 < M; i0 += kMaxChunk) {
            const int n = std::min(kMaxChunk, M - i0);
            const bool head = compute_lm_head && i0 + n == M;
            std::memcpy(h_chunk_tok_, tok_ids + i0, (size_t)n * sizeof(int));
            std::memcpy(h_chunk_pos_, positions + i0, (size_t)n * sizeof(int));
            l0_.h2d(d_tok_, h_chunk_tok_, (size_t)n * sizeof(int));
            l0_.h2d(d_pos_, h_chunk_pos_, (size_t)n * sizeof(int));
            const auto t0 = std::chrono::steady_clock::now();
            if (l0_.ts_enabled_) { l0_.sync(); l0_.ts_begin(); }  // XE_SERVE_TS_PROFILE=1: per-kernel GPU times
            if (n == 1) {
                step_body(kSplits[split_bucket(positions[i0])], head);
            } else {
                chunk_body(n, head);
            }
            if (head) l0_.d2h(h_out_, d_out_tok_, 4);
            l0_.sync();
            if (l0_.ts_enabled_) {
                const std::string tag = "nemotron_h chunk M=" + std::to_string(n) + " pos0=" + std::to_string(positions[i0]);
                l0_.ts_dump(tag.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            next_pos_ = positions[i0 + n - 1] + 1;
        }
        if (!compute_lm_head) return;
        if (out_next_tokens) out_next_tokens[M - 1] = h_out_[0];
        if (dump_last_logits) {
            l0_.d2h(dump_last_logits, d_logits_, (size_t)cfg_.vocab_size * 4);
            l0_.sync();
        }
        return;
    }

    for (int i = 0; i < M; ++i) {
        const bool head = compute_lm_head && i == M - 1;
        const int pos = positions[i];
        const int b = split_bucket(pos);
        if (use_graph_replay_) {
            ze_command_list_handle_t& g = graphs_[b][head ? 1 : 0];
            if (g == nullptr) {
                l0_.sync();
                g = l0_.begin_record();
                l0_.h2d(d_tok_, h_graph_tok_, 4);
                l0_.h2d(d_pos_, h_graph_pos_, 4);
                step_body(kSplits[b], head);
                if (head) l0_.d2h(h_graph_out_, d_out_tok_, 4);
                l0_.end_record(g);
            }
            h_graph_tok_[0] = tok_ids[i];
            h_graph_pos_[0] = pos;
            l0_.execute_recorded(g);
            if (head) h_out_[0] = h_graph_out_[0];
        } else {
            const int slot = ring_++ & 255;
            if (slot == 255) l0_.sync();  // the ring's host words are reused after 256 steps
            h_tok_[slot] = tok_ids[i];
            h_pos_[slot] = pos;
            l0_.h2d(d_tok_, &h_tok_[slot], 4);
            l0_.h2d(d_pos_, &h_pos_[slot], 4);
            const auto t0 = std::chrono::steady_clock::now();
            if (l0_.ts_enabled_) { l0_.sync(); l0_.ts_begin(); }  // XE_SERVE_TS_PROFILE=1 with --no-graph: one step
            step_body(kSplits[b], head);
            if (head) {
                l0_.d2h(h_out_, d_out_tok_, 4);
                l0_.sync();
            }
            if (l0_.ts_enabled_) {
                l0_.sync();
                const std::string tag = "nemotron_h step pos=" + std::to_string(pos);
                l0_.ts_dump(tag.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        next_pos_ = pos + 1;
    }
    if (!compute_lm_head) return;
    if (out_next_tokens) out_next_tokens[M - 1] = h_out_[0];
    if (dump_last_logits) {
        l0_.d2h(dump_last_logits, d_logits_, (size_t)cfg_.vocab_size * 4);
        l0_.sync();
    }
}

void NemotronHEngine::read_all_logits(float* dst, int rows) {
    if (rows != 1) nh_fail("only the last row's logits exist (serial engine)");
    l0_.d2h(dst, d_logits_, (size_t)cfg_.vocab_size * 4);
    l0_.sync();
}

void NemotronHEngine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows != 1 || K < 1 || K > 64) nh_fail("read_topk_logits needs rows == 1 and K in [1, 64]");
    topk_of_row(d_logits_, K, out_val, out_idx);
}

void NemotronHEngine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    top64_and_mass_of_row(d_logits_, temperature, out);
}

// The one launch site of the top-k kernels; serial decode reads d_logits_, verify reads its own rows.
void NemotronHEngine::topk_of_row(void* logits, int K, float* out_val, int* out_idx) {
    const int num_wg = 128;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u, logits, d_topk_part_val_, d_topk_part_idx_,
               cfg_.vocab_size, K, num_wg);
    l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               num_wg * K, K, cfg_.vocab_size);
    l0_.d2h(out_val, d_topk_val_, (size_t)K * 4);
    l0_.d2h(out_idx, d_topk_idx_, (size_t)K * 4);
    l0_.sync();
}

// The one launch site of the top-64 + softmax-mass kernels (serial decode and verify rows).
void NemotronHEngine::top64_and_mass_of_row(void* logits, float temperature, GpuTop64Mass& out) {
    constexpr int K = GpuTop64Mass::K, num_wg = GpuTop64Mass::kMassWorkGroups;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u, logits, d_topk_part_val_, d_topk_part_idx_,
               cfg_.vocab_size, K, num_wg);
    l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               num_wg * K, K, cfg_.vocab_size);
    l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u, logits, d_topk_val_, d_mass_part_, cfg_.vocab_size,
               temperature);
    l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u, d_mass_part_, d_mass_, num_wg);
    float mass_out[2];
    l0_.d2h(out.val, d_topk_val_, (size_t)K * 4);
    l0_.d2h(out.idx, d_topk_idx_, (size_t)K * 4);
    l0_.d2h(mass_out, d_mass_, 8);
    l0_.sync();
    out.mass = mass_out[0];
    out.row_has_nan = mass_out[1] != 0.0f;
}

} // namespace xe2
