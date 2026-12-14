// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// NemotronH speculative verify: 1 + K rows through the decode kernels, Mamba state replay on commit.
//
// Exactness: every kernel below is the decode kernel of step_body with an M dimension whose per-row arithmetic does
// not depend on M (qwen4_i8_row_decode_pf picks its K-split from (N, K) only; lm_head_bf16_xmx_f32 tiles M = 1 and
// M = 2..16 alike, as does the EXL3 exl3_mul1_lmhead_dec kernel; the MoE up/down kernels, XeBit and EXL3
// (exl3_mul1_moe_dec with one pair per work-group), work per (row, expert) pair; norms, FWHT, router and argmax work
// per row).
// Attention rows run in groups that share the split bucket of serial decode at their own position. The Mamba conv
// and SSM scan use the chunk kernels, which repeat the step kernels' per-token arithmetic (nh_mamba_*_chunk_bf16).
//
// Mamba state: verify scans a copy of each layer's SSM state and reads (never writes) the conv history, so the live
// state stays at position pos. Each layer keeps its verify rows of in_proj's output (xBC before the conv, dt) and of
// the conv output; commit_verify(n) replays the conv-history update and the SSM scan over the first n rows only.
// The K/V rows of rejected drafts stay in the cache past the committed position and are overwritten by later rows
// before any query reads them (attention reads positions 0..pos of its own row).
#include "nemotron_h_model.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>

namespace xe2 {
namespace {
[[noreturn]] void nv_fail(const std::string& why) { throw std::runtime_error("NemotronH verify: " + why + " (fail-closed)"); }
} // namespace

void NemotronHEngine::enable_taps(const std::vector<int>& layer_ids) {
    if (!tap_layers_.empty()) nv_fail("taps are already enabled");
    if (layer_ids.empty()) nv_fail("no tap layers");
    for (auto& per_bucket : graphs_) {
        for (auto g : per_bucket) {
            if (g != nullptr) nv_fail("enable_taps must run before the first forward (decode graphs are recorded)");
        }
    }
    if (next_pos_ != 0 || verify_m_ != 0) nv_fail("enable_taps must run before the first forward");
    std::set<int> seen;
    tap_slot_.assign((size_t)cfg_.num_layers, -1);
    for (size_t j = 0; j < layer_ids.size(); ++j) {
        const int L = layer_ids[j];
        if (L < 0 || L >= cfg_.num_layers) {
            nv_fail("tap layer " + std::to_string(L) + " outside the target's " + std::to_string(cfg_.num_layers) + " layers");
        }
        if (!seen.insert(L).second) nv_fail("tap layer " + std::to_string(L) + " listed twice");
        tap_slot_[(size_t)L] = (int)j;
    }
    tap_layers_ = layer_ids;
    const size_t bytes = layer_ids.size() * (size_t)kMaxChunk * cfg_.hidden_size * 2;
    l0_.check_vram_budget(bytes, "NemotronH hidden-state taps");
    d_taps_ = l0_.alloc_device(bytes, 64);
    l0_.memset_zero(d_taps_, bytes);
    l0_.sync();
}

// Tap slot of layer l <- HF hidden_states[l + 1]: hidden + delta (the residual stream after layer l, the bits the
// next add_rmsnorm writes), except after the last layer, where HF returns the final norm_f output (last_hidden_state
// replaces hidden_states[-1]), i.e. the lm_head input. d_norm_ is scratch here; every caller rewrites it before use.
void NemotronHEngine::capture_tap(int l, int rows) {
    const int H = cfg_.hidden_size;
    void* dst = static_cast<uint16_t*>(d_taps_) + (size_t)tap_slot_[(size_t)l] * kMaxChunk * H;
    if (l == cfg_.num_layers - 1) {
        l0_.d2d(d_norm_, d_hidden_, (size_t)rows * H * 2);
        l0_.launch(k_add_rmsnorm_, (uint32_t)rows, 1u, 1u, 256u, 1u, 1u, d_norm_, d_delta_, norm_f_, dst, H, cfg_.norm_eps);
        return;
    }
    l0_.d2d(dst, d_hidden_, (size_t)rows * H * 2);
    l0_.launch(k_add_rmsnorm_, (uint32_t)rows, 1u, 1u, 256u, 1u, 1u, dst, d_delta_, norm_f_, d_norm_, H, cfg_.norm_eps);
}

void NemotronHEngine::alloc_verify() {
    if (d_vlogits_ != nullptr) return;
    const NemotronHConfig& c = cfg_;
    const size_t R = kMaxVerifyRows;
    const int NP = zx_n_, CD = c.mamba_conv_dim(), V = c.vocab_size;
    size_t bytes = (size_t)c.count(NemotronHLayer::Mamba) * R * (NP + CD) * 2 + (size_t)c.mamba_inner() * c.ssm_state_size * 4 +
                   R * c.num_heads * 128 * ((size_t)c.head_dim + 2) * 4 + R * V * 4;
    l0_.check_vram_budget(bytes, "NemotronH verify buffers");
    auto dev = [&](size_t b) {
        void* p = l0_.alloc_device(std::max<size_t>(b, 64), 64);
        l0_.memset_zero(p, std::max<size_t>(b, 64));
        return p;
    };
    v_zx_.assign((size_t)c.num_layers, nullptr);
    v_conv_.assign((size_t)c.num_layers, nullptr);
    for (int l = 0; l < c.num_layers; ++l) {
        if (layers_[(size_t)l].type != NemotronHLayer::Mamba) continue;
        v_zx_[(size_t)l] = dev(R * NP * 2);
        v_conv_[(size_t)l] = dev(R * CD * 2);
    }
    d_ssm_tmp_ = dev((size_t)c.mamba_inner() * c.ssm_state_size * 4);
    d_vmid_o_ = dev(R * c.num_heads * 128 * (size_t)c.head_dim * 4);
    d_vmid_ml_ = dev(R * c.num_heads * 128 * 2 * 4);
    d_vlogits_ = dev(R * V * 4);
    d_vwg_val_ = dev(R * num_lm_wg_ * 4);
    d_vwg_idx_ = dev(R * num_lm_wg_ * 4);
    d_vout_ = dev(R * 4);
    h_vtok_ = static_cast<int*>(l0_.alloc_host(R * sizeof(int), 64));
    h_vpos_ = static_cast<int*>(l0_.alloc_host(R * sizeof(int), 64));
    h_vout_ = static_cast<int*>(l0_.alloc_host(R * sizeof(int), 64));
    l0_.sync();
}

// qwen4_i8_row_decode_pf over M rows: the launch of i8() with an M dimension (same KS and PD, so the same per-row chains).
void NemotronHEngine::i8_dec_rows(const I8Linear& lin, void* x, void* y, int M) {
    const uint32_t gx = (uint32_t)((lin.N + 16 * (8 / lin.ks) - 1) / (16 * (8 / lin.ks)));
    l0_.launch(k_i8_, gx, (uint32_t)((M + 7) / 8), 1u, 128u, 1u, 1u, x, lin.w, lin.sc, y, M, lin.N, lin.K, lin.ks, 4);
}

void NemotronHEngine::verify_body(int M) {
    const NemotronHConfig& c = cfg_;
    const int H = c.hidden_size, I = c.mamba_inner(), NP = zx_n_, CD = c.mamba_conv_dim();
    const int Hq = c.num_heads, Hkv = c.num_kv_heads, D = c.head_dim, E = c.n_routed_experts, TK = c.top_k;
    const int Ie = c.moe_intermediate_size, Kp = c.routed_down_k_pad, S = c.shared_intermediate_size, V = c.vocab_size;
    const float eps = c.norm_eps;
    const uint32_t m = (uint32_t)M;
    void* sH = signs_.at(H);
    const size_t ssm_bytes = (size_t)I * c.ssm_state_size * 4;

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
            void* zx = v_zx_[(size_t)l];
            void* cv = v_conv_[(size_t)l];
            fwht(d_norm_, sH, d_xr_, H, M);
            i8_dec_rows(L.in_proj, d_xr_, zx, M);  // [M, z | xBC | dt], kept for commit_verify
            void* xbc = static_cast<uint16_t*>(zx) + I;
            void* dt = static_cast<uint16_t*>(zx) + I + CD;
            // Conv over the rows with the live history (read only), then the scan on a copy of the live SSM state.
            mamba_conv_rows(L, xbc, cv, M);
            l0_.d2d(d_ssm_tmp_, L.ssm_state, ssm_bytes);
            mamba_ssm_rows(L, cv, dt, d_ssm_tmp_, M);
            l0_.launch(k_gnorm_, (uint32_t)c.mamba_n_groups, m, 1u, 256u, 1u, 1u, d_y_, zx, L.gnorm, d_g_, I, NP,
                       I / c.mamba_n_groups, eps);
            fwht(d_g_, signs_.at(I), d_gr_, I, M);
            i8_dec_rows(L.out_proj, d_gr_, d_delta_, M);
            break;
        }
        case NemotronHLayer::Attention: {
            fwht(d_norm_, sH, d_xr_, H, M);
            i8_dec_rows(L.qkv, d_xr_, d_qkv_, M);
            l0_.launch(k_qkv_store_, (uint32_t)(Hq + Hkv), m, 1u, (uint32_t)(D / 2), 1u, 1u, d_qkv_, d_pos_, zero_inv_freq_,
                       dummy_, dummy_, d_q_, L.k_cache, L.v_cache, Hq, Hkv, D, 0, eps);
            // Rows in runs of one split bucket: each row gets the split count serial decode uses at its position.
            for (int r0 = 0; r0 < M;) {
                const int b = nh_split_bucket(verify_pos_ + r0);
                int r1 = r0 + 1;
                while (r1 < M && nh_split_bucket(verify_pos_ + r1) == b) ++r1;
                const int ns = kNhSplits[b], n = r1 - r0;
                void* q = static_cast<uint16_t*>(d_q_) + (size_t)r0 * Hq * D;
                void* pp = static_cast<int*>(d_pos_) + r0;
                void* out = static_cast<uint16_t*>(d_attn_) + (size_t)r0 * Hq * D;
                l0_.launch(k_attn_, (uint32_t)ns, (uint32_t)Hkv, (uint32_t)n, (uint32_t)(Hq / Hkv * 16), 1u, 1u, q, L.k_cache,
                           L.v_cache, pp, d_vmid_o_, d_vmid_ml_, out, Hq, Hkv, D, ns, 0, 0, 1.0f / std::sqrt((float)D));
                if (ns > 1) {
                    l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)n, 1u, (uint32_t)D, 1u, 1u, d_vmid_o_, d_vmid_ml_, out, Hq, D, ns);
                }
                r0 = r1;
            }
            fwht(d_attn_, signs_.at(c.q_dim()), d_gr_, c.q_dim(), M);
            i8_dec_rows(L.o, d_gr_, d_delta_, M);
            break;
        }
        case NemotronHLayer::Moe: {
            l0_.launch(k_gemv_f32_, (uint32_t)((E + 127) / 128), (uint32_t)((M + 15) / 16), 1u, 64u, 1u, 1u, d_norm_, L.router,
                       d_rlogits_, M, E, H, 0.0f);
            l0_.launch(k_router_, m, 1u, 1u, 256u, 1u, 1u, d_rlogits_, L.router_bias, d_ids_, d_wts_, E, TK,
                       c.norm_topk_prob ? 1 : 0, c.routed_scaling_factor);
            fwht(d_norm_, sH, d_xr_, H, M);
            i8_dec_rows(L.sh_up, d_xr_, d_su_, M);
            l0_.launch(k_relu2_, (uint32_t)((S + 255) / 256), m, 1u, 256u, 1u, 1u, d_su_, d_sa_, S);
            fwht(d_sa_, signs_.at(S), d_sar_, S, M);
            i8_dec_rows(L.sh_down, d_sar_, d_sh_, M);
            if (exl3_) {
                moe_x3_rows(L, M);
                break;
            }
            // One (row, expert) pair per y-group; the input row of pair p is p / TK.
            l0_.launch(k_up_, (uint32_t)(Kp / 16), (uint32_t)(M * TK), 1u, 64u, 1u, 1u, d_xr_, L.up.q, L.up.u, L.up.d, d_ids_,
                       d_act_, Ie, Kp, H, E, TK);
            fwht(d_act_, signs_.at(Kp), d_actr_, Kp, M * TK);
            l0_.launch(k_down_, (uint32_t)(H / 16), m, 1u, (uint32_t)(16 * TK), 1u, 1u, d_actr_, L.down.q, L.down.u, L.down.d,
                       (void*)nullptr, d_ids_, d_wts_, d_sh_, ones_, d_delta_, H, Kp, E, TK);
            break;
        }
        }
        if (!tap_slot_.empty() && tap_slot_[(size_t)l] >= 0) capture_tap(l, M);
    }
    l0_.launch(k_add_rmsnorm_, m, 1u, 1u, 256u, 1u, 1u, d_hidden_, d_delta_, norm_f_, d_norm_, H, eps);
    lm_head_rows(d_norm_, d_vlogits_, M);
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, m, 1u, 256u, 1u, 1u, d_vlogits_, d_vwg_val_, d_vwg_idx_, V, num_lm_wg_);
    l0_.launch(k_argmax_s2_, m, 1u, 1u, 256u, 1u, 1u, d_vwg_val_, d_vwg_idx_, d_vout_, num_lm_wg_);
}

void NemotronHEngine::verify_rows(const int* tok_ids, int pos, int M, int* out_next) {
    if (verify_m_ > 0) nv_fail("verify_rows while another verify is pending (call commit_verify first)");
    if (M < 1 || M > kMaxVerifyRows) nv_fail("verify needs 1 <= M <= " + std::to_string(kMaxVerifyRows));
    if (pos < 1 || pos != next_pos_) {
        nv_fail("verify position " + std::to_string(pos) + " must continue the sequence (next " + std::to_string(next_pos_) +
                ", a prompt must come first)");
    }
    if (pos + M > max_seq_) nv_fail("verify rows reach past max_seq");
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) nv_fail("token id out of range");
    }
    alloc_verify();
    for (int i = 0; i < M; ++i) {
        h_vtok_[i] = tok_ids[i];
        h_vpos_[i] = pos + i;
    }
    verify_pos_ = pos;
    l0_.h2d(d_tok_, h_vtok_, (size_t)M * sizeof(int));
    l0_.h2d(d_pos_, h_vpos_, (size_t)M * sizeof(int));
    const auto t0 = std::chrono::steady_clock::now();
    if (l0_.ts_enabled_) { l0_.sync(); l0_.ts_begin(); }  // XE_SERVE_TS_PROFILE=1: per-kernel GPU times
    verify_body(M);
    l0_.d2h(h_vout_, d_vout_, (size_t)M * sizeof(int));
    l0_.sync();
    if (l0_.ts_enabled_) {
        const std::string tag = "nemotron_h verify M=" + std::to_string(M) + " pos=" + std::to_string(pos);
        l0_.ts_dump(tag.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int i = 0; i < M; ++i) out_next[i] = h_vout_[i];
    verify_m_ = M;
}

void NemotronHEngine::commit_verify(int n) {
    if (verify_m_ == 0) nv_fail("commit_verify without a pending verify");
    if (n < 1 || n > verify_m_) nv_fail("commit_verify needs 1 <= n <= " + std::to_string(verify_m_));
    const NemotronHConfig& c = cfg_;
    const int I = c.mamba_inner(), CD = c.mamba_conv_dim();
    for (int l = 0; l < c.num_layers; ++l) {
        const Layer& L = layers_[(size_t)l];
        if (L.type != NemotronHLayer::Mamba) continue;
        void* zx = v_zx_[(size_t)l];
        void* xbc = static_cast<uint16_t*>(zx) + I;
        void* dt = static_cast<uint16_t*>(zx) + I + CD;
        mamba_conv_state_rows(L, xbc, n);
        mamba_ssm_rows(L, v_conv_[(size_t)l], dt, L.ssm_state, n);
    }
    next_pos_ = verify_pos_ + n;
    verify_m_ = 0;
}

void NemotronHEngine::read_verify_logits(int row, float* dst) {
    if (verify_m_ == 0 || row < 0 || row >= verify_m_) nv_fail("read_verify_logits row outside the pending verify");
    l0_.d2h(dst, static_cast<float*>(d_vlogits_) + (size_t)row * cfg_.vocab_size, (size_t)cfg_.vocab_size * 4);
    l0_.sync();
}

void NemotronHEngine::read_verify_topk(int row, int K, float* out_val, int* out_idx) {
    if (verify_m_ == 0 || row < 0 || row >= verify_m_) nv_fail("read_verify_topk row outside the pending verify");
    if (K < 1 || K > 64) nv_fail("read_verify_topk needs K in [1, 64]");
    topk_of_row(static_cast<float*>(d_vlogits_) + (size_t)row * cfg_.vocab_size, K, out_val, out_idx);
}

void NemotronHEngine::read_verify_top64_and_mass(int row, float temperature, GpuTop64Mass& out) {
    if (verify_m_ == 0 || row < 0 || row >= verify_m_) nv_fail("read_verify_top64_and_mass row outside the pending verify");
    top64_and_mass_of_row(static_cast<float*>(d_vlogits_) + (size_t)row * cfg_.vocab_size, temperature, out);
}

std::vector<uint8_t> NemotronHEngine::read_recurrent_state() {
    const size_t cs = (size_t)(cfg_.conv_kernel - 1) * cfg_.mamba_conv_dim() * 2;
    const size_t ss = (size_t)cfg_.mamba_inner() * cfg_.ssm_state_size * 4;
    const int nm = cfg_.count(NemotronHLayer::Mamba);
    std::vector<uint8_t> out((size_t)nm * (cs + ss));
    size_t off = 0;
    l0_.sync();
    for (const Layer& L : layers_) {
        if (L.type != NemotronHLayer::Mamba) continue;
        l0_.d2h(out.data() + off, L.conv_state, cs);
        off += cs;
    }
    for (const Layer& L : layers_) {
        if (L.type != NemotronHLayer::Mamba) continue;
        l0_.d2h(out.data() + off, L.ssm_state, ss);
        off += ss;
    }
    l0_.sync();
    return out;
}

} // namespace xe2
