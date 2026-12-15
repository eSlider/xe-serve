// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "llama_model.hpp"
#include "llama_inkling2_exl3_helpers.hpp"
#include "loader_common.hpp"
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace xe2 {

namespace {

struct StagingBuf {
    L0Runtime& l0;
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    StagingBuf(L0Runtime& l0_, size_t init_cap) : l0(l0_), cap(init_cap) {
        ptr = static_cast<uint8_t*>(l0.alloc_host(cap, 64));
    }
    void ensure(size_t need) {
        if (need <= cap) return;
        ptr = static_cast<uint8_t*>(l0.alloc_host(need, 64));
        cap = need;
    }
};

void h2d_chunked(L0Runtime& l0, void* dst_dev, const void* src_host, size_t nbytes) {
    constexpr size_t kChunk = 32ULL << 20;
    const uint8_t* sp = static_cast<const uint8_t*>(src_host);
    uint8_t* dp = static_cast<uint8_t*>(dst_dev);
    size_t off = 0;
    while (off < nbytes) {
        const size_t len = std::min(kChunk, nbytes - off);
        l0.h2d(dp + off, sp + off, len);
        l0.sync();
        off += len;
    }
}

void* upload_raw(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                 const char* expected_dtype, size_t expected_elems) {
    const auto& tv = st.get(name);
    if (expected_dtype && tv.dtype != expected_dtype) {
        throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                                 ": expected " + expected_dtype + ", got " + tv.dtype);
    }
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name +
                                 ": expected " + std::to_string(expected_elems) +
                                 ", got " + std::to_string(elems));
    }
    void* dev = l0.alloc_device(tv.nbytes, 64);
    if (tv.nbytes >= (32ULL << 20)) {
        SafetensorsStore::H2DStream stream(l0);
        stream.upload(st, tv, dev);
    } else {
        l0.h2d(dev, tv.data, tv.nbytes);
    }
    return dev;
}

void* upload_bf16_or_f16(L0Runtime& l0, const SafetensorsStore& st, const std::string& name,
                         size_t expected_elems) {
    const auto& tv = st.get(name);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed element count mismatch for " + name +
                                 ": expected " + std::to_string(expected_elems) +
                                 ", got " + std::to_string(elems));
    }
    if (tv.dtype == "BF16") {
        void* dev = l0.alloc_device(tv.nbytes, 64);
        if (tv.nbytes >= (32ULL << 20)) {
            SafetensorsStore::H2DStream stream(l0);
            stream.upload(st, tv, dev);
        } else {
            l0.h2d(dev, tv.data, tv.nbytes);
        }
        return dev;
    }
    if (tv.dtype == "F16") {
        std::vector<uint16_t> bf16(expected_elems);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) {
            bf16[i] = exl3_f32_to_bf16_rtne(exl3_f16_to_f32(src[i]));
        }
        void* dev = l0.alloc_device(expected_elems * sizeof(uint16_t), 64);
        h2d_chunked(l0, dev, bf16.data(), expected_elems * sizeof(uint16_t));
        return dev;
    }
    throw std::runtime_error("Fail-closed dtype mismatch for " + name +
                             ": expected BF16 or F16, got " + tv.dtype);
}

std::vector<uint16_t> exl3_read_f16_vec(const SafetensorsStore& st, const std::string& key,
                                        size_t expected_elems) {
    const auto& tv = st.get(key);
    size_t elems = 1;
    for (int64_t s : tv.shape) elems *= (size_t)s;
    if (elems != expected_elems) {
        throw std::runtime_error("Fail-closed EXL3 scale element count mismatch for " + key +
                                 ": expected " + std::to_string(expected_elems) +
                                 ", got " + std::to_string(elems));
    }
    std::vector<uint16_t> out(expected_elems);
    if (tv.dtype == "F16") {
        std::memcpy(out.data(), tv.data, expected_elems * sizeof(uint16_t));
    } else if (tv.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) {
            out[i] = exl3_f32_to_f16(exl3_bf16_to_f32(src[i]));
        }
    } else if (tv.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(tv.data);
        for (size_t i = 0; i < expected_elems; ++i) {
            out[i] = exl3_f32_to_f16(src[i]);
        }
    } else {
        throw std::runtime_error("Fail-closed EXL3 scale unsupported dtype '" + tv.dtype + "' at " + key);
    }
    return out;
}

LlamaPackedLinear load_exl3_linear(L0Runtime& l0, const SafetensorsStore& st, const Exl3Config& ecfg,
                                   const std::vector<std::string>& prefixes,
                                   int expected_K, int expected_N, int num_threads) {
    if ((expected_K & 127) != 0 || (expected_N & 127) != 0) {
        throw std::runtime_error("Fail-closed EXL3 linear requires K and N multiples of 128 (got K=" +
                                 std::to_string(expected_K) + ", N=" + std::to_string(expected_N) + ")");
    }
    std::vector<Exl3HostPart> host_parts;
    host_parts.reserve(prefixes.size());
    int col_off = 0;
    for (const auto& pfx : prefixes) {
        const auto& meta = ecfg.require_exl3_mul1(pfx);
        if (st.has(pfx + ".mul1")) {
            const auto& m1 = st.get(pfx + ".mul1");
            if (m1.dtype != "I32" || m1.nbytes != 4) {
                throw std::runtime_error("Fail-closed EXL3 invalid .mul1 tensor at " + pfx);
            }
            uint32_t mult = 0;
            std::memcpy(&mult, m1.data, 4);
            if (mult != kExl3Mul1Const) {
                throw std::runtime_error("Fail-closed EXL3 unsupported mul1 multiplier at " + pfx);
            }
        }
        const auto& tr = st.get(pfx + ".trellis");
        if (tr.dtype != "I16" || tr.shape.size() != 3) {
            throw std::runtime_error("Fail-closed EXL3 invalid .trellis tensor at " + pfx);
        }
        const int part_K = (int)tr.shape[0] * 16;
        const int part_N = (int)tr.shape[1] * 16;
        const int nw16   = (int)tr.shape[2];
        if (part_K != expected_K || (part_N & 127) != 0 || nw16 != 8 * meta.bits2) {
            throw std::runtime_error("Fail-closed EXL3 .trellis geometry/bitrate mismatch at " + pfx +
                                     " (K=" + std::to_string(part_K) + ", N=" + std::to_string(part_N) +
                                     ", nw16=" + std::to_string(nw16) + ", bits2=" + std::to_string(meta.bits2) + ")");
        }
        Exl3HostPart hp;
        hp.bits2 = meta.bits2;
        hp.K = part_K;
        hp.N = part_N;
        hp.col_offset = col_off;
        hp.suh = exl3_read_f16_vec(st, pfx + ".suh", (size_t)part_K);
        hp.svh = exl3_read_f16_vec(st, pfx + ".svh", (size_t)part_N);
        exl3_pack_supertile(reinterpret_cast<const uint16_t*>(tr.data), part_K, part_N, meta.bits2,
                            hp.w_pack, num_threads);
        col_off += part_N;
        host_parts.push_back(std::move(hp));
    }
    if (col_off != expected_N) {
        throw std::runtime_error("Fail-closed EXL3 total N mismatch in " + prefixes[0] +
                                 ": expected " + std::to_string(expected_N) +
                                 ", got " + std::to_string(col_off));
    }

    auto fused = exl3_fuse_host_parts(std::move(host_parts));

    LlamaPackedLinear out;
    out.is_exl3 = true;
    out.K = expected_K;
    out.N = expected_N;
    out.exl3_parts.reserve(fused.size());
    for (const auto& hp : fused) {
        LlamaExl3Part dp;
        dp.base.bits2 = hp.bits2;
        dp.base.K = hp.K;
        dp.base.N = hp.N;
        dp.base.col_offset = hp.col_offset;
        dp.reuse_prev_suh = hp.reuse_prev_suh;
        const size_t w_bytes = hp.w_pack.size() * sizeof(uint32_t);
        const size_t suh_bytes = hp.suh.size() * sizeof(uint16_t);
        const size_t svh_bytes = hp.svh.size() * sizeof(uint16_t);
        dp.base.w_pack = l0.alloc_device(w_bytes, 64);
        dp.base.suh    = l0.alloc_device(suh_bytes, 64);
        dp.base.svh    = l0.alloc_device(svh_bytes, 64);
        h2d_chunked(l0, dp.base.w_pack, hp.w_pack.data(), w_bytes);
        h2d_chunked(l0, dp.base.suh,    hp.suh.data(),    suh_bytes);
        h2d_chunked(l0, dp.base.svh,    hp.svh.data(),    svh_bytes);
        out.exl3_parts.push_back(dp);
    }
    return out;
}

LlamaPackedLinear load_fused_linear(L0Runtime& l0, const SafetensorsStore& st, StagingBuf& stage,
                                    const std::vector<std::string>& prefixes, int had_block,
                                    int expected_K, int expected_N) {
    int K = 0, N_tot = 0;
    bool any_bc = false;
    struct Part {
        const TensorView* q;
        const TensorView* u;
        const TensorView* d;
        const TensorView* bc;
        int N;
    };
    std::vector<Part> parts;
    for (const auto& pfx : prefixes) {
        const auto& q = st.get(pfx + ".q_pack");
        const auto& u = st.get(pfx + ".u_pack");
        const auto& d = st.get(pfx + ".d_row");
        if (q.dtype != "I32" || q.shape.size() != 2 || q.shape[0] <= 0 || q.shape[1] <= 0) {
            throw std::runtime_error("Fail-closed invalid q_pack format for " + pfx);
        }
        int pk = (int)q.shape[0] * 8;
        int pn = (int)q.shape[1];
        if (pk % had_block != 0) {
            throw std::runtime_error("Fail-closed K not divisible by had_block for " + pfx);
        }
        check_tensor(q, pfx + ".q_pack", "I32", {pk / 8, pn});
        check_tensor(u, pfx + ".u_pack", "I16", {pk / 64, pn});
        check_tensor(d, pfx + ".d_row",  "F32", {pn});
        const TensorView* bc = nullptr;
        if (st.has(pfx + ".bias_corr")) {
            bc = &st.get(pfx + ".bias_corr");
            check_tensor(*bc, pfx + ".bias_corr", "F32", {pn});
            any_bc = true;
        }
        if (K == 0) K = pk;
        else if (K != pk) throw std::runtime_error("K mismatch in fused linear " + pfx);
        N_tot += pn;
        parts.push_back({&q, &u, &d, bc, pn});
    }
    if (K != expected_K || N_tot != expected_N) {
        throw std::runtime_error("Fail-closed (K,N) mismatch in " + prefixes[0] +
                                 ": expected (" + std::to_string(expected_K) + "," + std::to_string(expected_N) +
                                 "), got (" + std::to_string(K) + "," + std::to_string(N_tot) + ")");
    }

    int q_rows = K / 8;
    int u_rows = K / 64;
    size_t q_bytes = (size_t)q_rows * N_tot * sizeof(int32_t);
    size_t u_bytes = (size_t)u_rows * N_tot * sizeof(int16_t);
    size_t d_bytes = (size_t)N_tot * sizeof(float);

    LlamaPackedLinear out;
    out.K = K;
    out.N = N_tot;
    out.had_block = had_block;
    out.q_pack = l0.alloc_device(q_bytes, 64);
    out.u_pack = l0.alloc_device(u_bytes, 64);
    out.d_row  = l0.alloc_device(d_bytes, 64);
    if (any_bc) out.bias_corr = l0.alloc_device(d_bytes, 64);

    if (parts.size() == 1) {
        l0.h2d(out.q_pack, parts[0].q->data, q_bytes);
        l0.h2d(out.u_pack, parts[0].u->data, u_bytes);
        l0.h2d(out.d_row,  parts[0].d->data, d_bytes);
        if (any_bc) l0.h2d(out.bias_corr, parts[0].bc->data, d_bytes);
        return out;
    }

    size_t stage_bytes = q_bytes + u_bytes + d_bytes + (any_bc ? d_bytes : 0);
    stage.ensure(stage_bytes);
    int32_t* q_dst = reinterpret_cast<int32_t*>(stage.ptr);
    int16_t* u_dst = reinterpret_cast<int16_t*>(stage.ptr + q_bytes);
    float*   d_dst = reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes);
    float*   b_dst = any_bc ? reinterpret_cast<float*>(stage.ptr + q_bytes + u_bytes + d_bytes) : nullptr;
    if (any_bc) std::memset(b_dst, 0, d_bytes);

    int col_off = 0;
    for (const auto& pt : parts) {
        const int32_t* qs = reinterpret_cast<const int32_t*>(pt.q->data);
        for (int r = 0; r < q_rows; ++r) {
            std::memcpy(q_dst + (size_t)r * N_tot + col_off, qs + (size_t)r * pt.N, (size_t)pt.N * sizeof(int32_t));
        }
        const int16_t* us = reinterpret_cast<const int16_t*>(pt.u->data);
        for (int r = 0; r < u_rows; ++r) {
            std::memcpy(u_dst + (size_t)r * N_tot + col_off, us + (size_t)r * pt.N, (size_t)pt.N * sizeof(int16_t));
        }
        std::memcpy(d_dst + col_off, pt.d->data, (size_t)pt.N * sizeof(float));
        if (any_bc && pt.bc) {
            std::memcpy(b_dst + col_off, pt.bc->data, (size_t)pt.N * sizeof(float));
        }
        col_off += pt.N;
    }

    l0.h2d(out.q_pack, q_dst, q_bytes);
    l0.h2d(out.u_pack, u_dst, u_bytes);
    l0.h2d(out.d_row,  d_dst, d_bytes);
    if (any_bc) l0.h2d(out.bias_corr, b_dst, d_bytes);
    l0.sync();
    return out;
}

int split_bucket_for_pos(int p) noexcept {
    return (p < 128) ? 0 : ((p < 1024) ? 1 : ((p < 4096) ? 2 : ((p < 16384) ? 3 : ((p < 65536) ? 4 : 5))));
}

int num_splits_for_bucket(int b) noexcept {
    static constexpr int ns[6] = {1, 16, 32, 64, 128, 128};
    return ns[std::clamp(b, 0, 5)];
}

} // namespace

LlamaDenseEngine::LlamaDenseEngine(L0Runtime& l0, const std::string& kernel_dir,
                                   const std::string& model_dir, int max_seq,
                                   bool kv_int8, int num_slots)
    : l0_(l0), max_seq_(max_seq), num_slots_(num_slots), kv_int8_(kv_int8) {
    if (num_slots_ < 1 || num_slots_ > 32) {
        throw std::runtime_error("Fail-closed: LlamaDenseEngine num_slots must be in [1..32] (got " +
                                 std::to_string(num_slots_) + ")");
    }
    max_logits_rows_ = std::max(max_decode_batch_, num_slots_);
    auto t0 = std::chrono::steady_clock::now();
    load_kernels(kernel_dir);
    load_config_and_weights(model_dir, kernel_dir);
    if (kv_int8_ && cfg_.head_dim != 128) {
        throw std::runtime_error("--kv-quant int8 on Llama/Qwen dense currently requires head_dim=128 (fail-closed)");
    }
    alloc_scratch_and_kv();
    record_m1_graphs();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const std::string exl3_tag = cfg_.is_exl3
        ? (std::string(", prefill=") + exl3_prefill_dtype_name(cfg_.exl3_prefill_dtype) +
           ", l2strip=" + (exl3_dp_enabled_ ? (exl3_dp_int8_ ? "int8" : "fp16") : "off"))
        : std::string();
    std::printf("[llama:%s] Loaded %d layers (%s%s, H=%d, I=%d, Hq=%d, Hkv=%d, D=%d, V=%d, max_seq=%d, slots=%d, kv=%s) in %.1f ms | GPU alloc: %.2f GiB\n",
                cfg_.model_type.c_str(), cfg_.num_layers,
                cfg_.is_exl3 ? "EXL3-mul1" : "XeBit4",
                exl3_tag.c_str(),
                cfg_.hidden_size, cfg_.intermediate_size,
                cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, cfg_.vocab_size,
                max_seq_, num_slots_, kv_int8_ ? "int8" : "bf16", ms,
                l0_.alloc_device_bytes_ / 1073741824.0);
}

void LlamaDenseEngine::load_kernels(const std::string& kernel_dir) {
    mod_xe2_ = l0_.load_module(kernel_dir, "xe2_ops", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread");

    k_embed_       = l0_.get_kernel(mod_xe2_, "embed_lookup_scale_bf16");
    k_rmsnorm_     = l0_.get_kernel(mod_xe2_, "rmsnorm_bf16");
    k_add_rmsnorm_ = l0_.get_kernel(mod_xe2_, "add_rmsnorm_bf16");
    k_res_add_     = l0_.get_kernel(mod_xe2_, "residual_add_bf16");
    k_qkv_rope_    = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_bf16");
    if (kv_int8_) k_qkv_rope_i8_ = l0_.get_kernel(mod_xe2_, "llama_qkv_rope_store_i8");
    k_attn_s2_     = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_stage2");
    k_silu_mul_    = l0_.get_kernel(mod_xe2_, "silu_mul_bf16");
    k_lm_head_xmx_ = l0_.get_kernel(mod_xe2_, "lm_head_bf16_xmx_f32");
    k_argmax_s1_   = l0_.get_kernel(mod_xe2_, "argmax_f32_stage1");
    k_argmax_s2_   = l0_.get_kernel(mod_xe2_, "argmax_reduce_stage2");
    k_topk_s1_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage1");
    k_topk_s2_     = l0_.get_kernel(mod_xe2_, "topk_f32_stage2");
    k_mass_s1_     = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage1");
    k_mass_s2_     = l0_.get_kernel(mod_xe2_, "logit_mass_f32_stage2");
}

void LlamaDenseEngine::load_exl3_kernels(const std::string& kernel_dir) {
    mod_exl3_     = l0_.load_module(kernel_dir, "qwen4_exl3",
                                    "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    mod_exl3_128_ = l0_.load_module(kernel_dir, "qwen4_exl3_decode128",
                                    "-cl-std=CL3.0 -cl-mad-enable");
    auto assert_zero_spill = [](ze_kernel_handle_t k, const char* name) -> ze_kernel_handle_t {
        ze_kernel_properties_t zp{};
        zp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        ze_check(zeKernelGetProperties(k, &zp), name);
        if (zp.spillMemSize != 0) {
            throw std::runtime_error(std::string("Fail-closed: EXL3 kernel ") + name +
                                     " violated 0-spill gate (spillMemSize=" + std::to_string(zp.spillMemSize) + ")");
        }
        return k;
    };

    k_exl3_in_f16_ = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_bf16"), "exl3_input_had128_bf16");
    k_exl3_in_i8_  = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_input_had128_actq_g128"), "exl3_input_had128_actq_g128");
    k_exl3_moe_in_gu_f16_ = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_moe_input_had128_gu_bf16"), "exl3_moe_input_had128_gu_bf16");

    k_exl3_dense_dec_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b4"),  "exl3_mul1_dense_dec_b4");
    k_exl3_dense_dec_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b5"),  "exl3_mul1_dense_dec_b5");
    k_exl3_dense_dec_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b6"),  "exl3_mul1_dense_dec_b6");
    k_exl3_dense_dec_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b7"),  "exl3_mul1_dense_dec_b7");
    k_exl3_dense_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b8"),  "exl3_mul1_dense_dec_b8");
    k_exl3_dense_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b10"), "exl3_mul1_dense_dec_b10");
    k_exl3_dense_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b12"), "exl3_mul1_dense_dec_b12");
    k_exl3_dense_dec_[7] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b14"), "exl3_mul1_dense_dec_b14");
    k_exl3_dense_dec_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_dense_dec_b16"), "exl3_mul1_dense_dec_b16");
    exl3_sk_ = exl3_dec_sk_load(l0_, mod_exl3_128_);   // Split-K narrow-N decode (XE_EXL3_NO_SK=1 disables)

    k_exl3_lmhead_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b8"),  "exl3_mul1_lmhead_dec_b8");
    k_exl3_lmhead_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b10"), "exl3_mul1_lmhead_dec_b10");
    k_exl3_lmhead_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b12"), "exl3_mul1_lmhead_dec_b12");
    k_exl3_lmhead_dec_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_lmhead_dec_b16"), "exl3_mul1_lmhead_dec_b16");

    k_exl3_moe_dec_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b4"),  "exl3_mul1_moe_dec_b4");
    k_exl3_moe_dec_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b5"),  "exl3_mul1_moe_dec_b5");
    k_exl3_moe_dec_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b6"),  "exl3_mul1_moe_dec_b6");
    k_exl3_moe_dec_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b7"),  "exl3_mul1_moe_dec_b7");
    k_exl3_moe_dec_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b8"),  "exl3_mul1_moe_dec_b8");
    k_exl3_moe_dec_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b10"), "exl3_mul1_moe_dec_b10");
    k_exl3_moe_dec_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_128_, "exl3_mul1_moe_dec_b12"), "exl3_mul1_moe_dec_b12");

    k_exl3_dense_pre_i8_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b4"),  "exl3_mul1_dense_pre_i8_b4");
    k_exl3_dense_pre_i8_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b5"),  "exl3_mul1_dense_pre_i8_b5");
    k_exl3_dense_pre_i8_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b6"),  "exl3_mul1_dense_pre_i8_b6");
    k_exl3_dense_pre_i8_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b7"),  "exl3_mul1_dense_pre_i8_b7");
    k_exl3_dense_pre_i8_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b8"),  "exl3_mul1_dense_pre_i8_b8");
    k_exl3_dense_pre_i8_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_i8_b10"), "exl3_mul1_dense_pre_i8_b10");

    k_exl3_dense_pre_f16_[0] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b4"),  "exl3_mul1_dense_pre_f16_b4");
    k_exl3_dense_pre_f16_[1] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b5"),  "exl3_mul1_dense_pre_f16_b5");
    k_exl3_dense_pre_f16_[2] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b6"),  "exl3_mul1_dense_pre_f16_b6");
    k_exl3_dense_pre_f16_[3] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b7"),  "exl3_mul1_dense_pre_f16_b7");
    k_exl3_dense_pre_f16_[4] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b8"),  "exl3_mul1_dense_pre_f16_b8");
    k_exl3_dense_pre_f16_[5] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b10"), "exl3_mul1_dense_pre_f16_b10");
    k_exl3_dense_pre_f16_[6] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b12"), "exl3_mul1_dense_pre_f16_b12");
    k_exl3_dense_pre_f16_[7] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b14"), "exl3_mul1_dense_pre_f16_b14");
    k_exl3_dense_pre_f16_[8] = assert_zero_spill(l0_.get_kernel(mod_exl3_, "exl3_mul1_dense_pre_f16_b16"), "exl3_mul1_dense_pre_f16_b16");

    // L2-strip dequant-once dense EXL3 prefill (kernels/exl3_dense_prefill_l2.cl): M >= exl3_dp_min_rows(path).
    // XE_EXL3_DENSE_STRIP=0 keeps every prefill projection on the per-tile kernels (same-binary A/B control).
    exl3_dp_enabled_ = exl3_dp_parse_enable_env(std::getenv("XE_EXL3_DENSE_STRIP"));
    exl3_dp_int8_ = (cfg_.exl3_prefill_dtype == Exl3PrefillDtype::Int8) ||
                    (cfg_.exl3_prefill_dtype == Exl3PrefillDtype::Auto && kLlamaExl3DpAutoInt8);
    if (exl3_dp_enabled_) {
        exl3_dp_ = exl3_dp_load_kernels(l0_, kernel_dir, exl3_dp_int8_, k_exl3_in_f16_, k_exl3_in_i8_);
    }
}

void LlamaDenseEngine::load_config_and_weights(const std::string& model_dir, const std::string& kernel_dir) {
    std::ifstream ifs(model_dir + "/config.json");
    if (!ifs) throw std::runtime_error("Cannot open " + model_dir + "/config.json");
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonVal root = JsonParser::parse(txt);

    cfg_.model_type          = root.has("model_type") ? root.at("model_type").as_str() : "llama";
    cfg_.hidden_size         = (int)root.at("hidden_size").as_int();
    cfg_.intermediate_size   = (int)root.at("intermediate_size").as_int();
    cfg_.num_layers          = (int)root.at("num_hidden_layers").as_int();
    cfg_.num_heads           = (int)root.at("num_attention_heads").as_int();
    cfg_.num_kv_heads        = root.has("num_key_value_heads") ? (int)root.at("num_key_value_heads").as_int() : cfg_.num_heads;
    cfg_.head_dim            = root.has("head_dim") ? (int)root.at("head_dim").as_int() : (cfg_.hidden_size / cfg_.num_heads);
    cfg_.vocab_size          = (int)root.at("vocab_size").as_int();
    cfg_.rms_norm_eps        = (float)root.at("rms_norm_eps").as_double(1e-5);
    cfg_.tie_word_embeddings = root.has("tie_word_embeddings") ? root.at("tie_word_embeddings").as_bool() : false;
    if (root.has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_theta").as_double(10000.0);
    } else if (root.has("rope_parameters") && root.at("rope_parameters").has("rope_theta")) {
        cfg_.rope_theta = root.at("rope_parameters").at("rope_theta").as_double(10000.0);
    }

    // Fail-closed architecture checks; support Meta Llama 3.1 piecewise RoPE scaling.
    if (root.has("rope_scaling") && root.at("rope_scaling").type != JsonVal::Null) {
        const auto& rs = root.at("rope_scaling");
        if (rs.type != JsonVal::Object) {
            throw std::runtime_error("Unsupported non-object rope_scaling in LlamaDenseEngine (fail-closed)");
        }
        std::string rtype;
        if (rs.has("rope_type") && rs.at("rope_type").type == JsonVal::String) rtype = rs.at("rope_type").as_str();
        else if (rs.has("type") && rs.at("type").type == JsonVal::String) rtype = rs.at("type").as_str();
        if (rtype == "llama3") {
            cfg_.has_llama3_rope = true;
            cfg_.rope_factor = rs.at("factor").as_double();
            cfg_.rope_low_freq_factor = rs.at("low_freq_factor").as_double();
            cfg_.rope_high_freq_factor = rs.at("high_freq_factor").as_double();
            cfg_.rope_orig_max_pos = (int)rs.at("original_max_position_embeddings").as_int();
        } else if (rtype != "default") {
            throw std::runtime_error("Unsupported rope_scaling type '" + rtype + "' in LlamaDenseEngine (fail-closed)");
        }
    }
    if (root.has("sliding_window") && root.at("sliding_window").type != JsonVal::Null) {
        throw std::runtime_error("Unsupported sliding_window in LlamaDenseEngine (fail-closed)");
    }
    if (root.has("hidden_act") && root.at("hidden_act").as_str() != "silu") {
        throw std::runtime_error("Unsupported hidden_act in LlamaDenseEngine (require silu, got " + root.at("hidden_act").as_str() + ")");
    }
    if (root.has("partial_rotary_factor") && root.at("partial_rotary_factor").type == JsonVal::Number &&
        std::abs(root.at("partial_rotary_factor").as_double(1.0) - 1.0) > 1e-6) {
        throw std::runtime_error("Unsupported partial_rotary_factor != 1.0 in LlamaDenseEngine (fail-closed)");
    }
    if (root.has("attention_bias") && root.at("attention_bias").as_bool(false)) {
        throw std::runtime_error("Unsupported attention_bias=true in LlamaDenseEngine (fail-closed)");
    }
    if (cfg_.hidden_size <= 0 || cfg_.intermediate_size <= 0 || cfg_.num_layers <= 0 ||
        cfg_.num_heads <= 0 || cfg_.num_kv_heads <= 0 || (cfg_.num_heads % cfg_.num_kv_heads) != 0 ||
        (cfg_.head_dim != 128 && cfg_.head_dim != 256) || cfg_.vocab_size <= 0) {
        throw std::runtime_error("Unsupported Llama/Qwen dense geometry (require head_dim 128 or 256, Hq % Hkv == 0)");
    }
    int gqa = cfg_.num_heads / cfg_.num_kv_heads;
    if (gqa > 16) {
        throw std::runtime_error("Unsupported GQA group ratio > 16 (" + std::to_string(gqa) + ")");
    }

    // Bind attention kernels for exact head_dim
    if (cfg_.head_dim == 128) {
        k_attn_dec_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d128");
        k_attn_pre_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d128");
        k_attn_pre_xmx_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_xmx_d128");
        if (kv_int8_) {
            k_attn_dec_i8_ = l0_.get_kernel(mod_xe2_, "attn_gqa_i8_d128");
            k_attn_pre_i8_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_i8_d128");
        }
    } else {
        k_attn_dec_ = l0_.get_kernel(mod_xe2_, "attn_gqa_bf16_d256");
        k_attn_pre_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_bf16_d256");
        k_attn_pre_xmx_ = l0_.get_kernel(mod_xe2_, "attn_prefill_gqa_xmx_d256");
    }

    // Detect EXL3 (mul1) vs XeBit4 (hf_int4_g16)
    const bool config_says_exl3 = root.has("quantization_config") &&
                                  root.at("quantization_config").type == JsonVal::Object &&
                                  root.at("quantization_config").has("quant_method") &&
                                  root.at("quantization_config").at("quant_method").type == JsonVal::String &&
                                  root.at("quantization_config").at("quant_method").as_str() == "exl3";
    cfg_.is_exl3 = Exl3Config::is_exl3_dir(model_dir);
    if (config_says_exl3 && !cfg_.is_exl3) {
        throw std::runtime_error(
            "Fail-closed: EXL3 checkpoint is missing quantization_config.json with 'mul1' tensor_storage "
            "(legacy EXL3 v0.0.0 / non-mul1 codebooks are unsupported; only EXL3 'mul1' 0x83DCD12D is supported)");
    }

    // Precompute FP64 RoPE inv_freq[D/2] (supports standard and Llama-3.1 scaled RoPE)
    {
        LlamaRopeParams rp;
        rp.head_dim = cfg_.head_dim;
        rp.rope_theta = cfg_.rope_theta;
        rp.is_llama3 = cfg_.has_llama3_rope;
        rp.factor = cfg_.rope_factor;
        rp.low_freq_factor = cfg_.rope_low_freq_factor;
        rp.high_freq_factor = cfg_.rope_high_freq_factor;
        rp.original_max_position_embeddings = cfg_.rope_orig_max_pos;
        auto inv_f = llama_compute_inv_freq(rp);
        d_inv_freq_ = l0_.alloc_device(inv_f.size() * sizeof(float), 64);
        l0_.h2d(d_inv_freq_, inv_f.data(), inv_f.size() * sizeof(float));
        l0_.sync();
    }

    const size_t H = (size_t)cfg_.hidden_size;
    const size_t V = (size_t)cfg_.vocab_size;
    const int qkv_n = (cfg_.num_heads + 2 * cfg_.num_kv_heads) * cfg_.head_dim;
    const int o_k   = cfg_.num_heads * cfg_.head_dim;

    if (cfg_.is_exl3) {
        cfg_.exl3_prefill_dtype = parse_exl3_prefill_dtype(std::getenv("XE_EXL3_PREFILL_DTYPE"));
        Exl3Config ecfg = Exl3Config::load_dir(model_dir);
        load_exl3_kernels(kernel_dir);

        if ((cfg_.hidden_size & 127) != 0 || (cfg_.intermediate_size & 127) != 0 ||
            (o_k & 127) != 0 || (qkv_n & 127) != 0) {
            throw std::runtime_error("Fail-closed: EXL3 LlamaDenseEngine requires H, I, Hq*D, Hkv*D multiples of 128");
        }

        // Exact pre-upload VRAM budget estimate for EXL3 weights + KV + scratch
        {
            const double bpw_est = (ecfg.bits > 0.0) ? ecfg.bits : 4.0;
            const double hb_est  = (ecfg.head_bits > 0) ? (double)ecfg.head_bits : 16.0;
            size_t layer_params = (size_t)cfg_.hidden_size * (size_t)qkv_n +
                                  (size_t)o_k * (size_t)cfg_.hidden_size +
                                  3ULL * (size_t)cfg_.hidden_size * (size_t)cfg_.intermediate_size;
            size_t est_w = (size_t)((double)cfg_.num_layers * (double)layer_params * bpw_est / 8.0)
                         + V * H * 2ULL
                         + (cfg_.tie_word_embeddings ? 0ULL : (size_t)((double)(V * H) * hb_est / 8.0));
            const size_t est_kv_rows = (size_t)num_slots_ * (size_t)max_seq_ * (size_t)cfg_.num_kv_heads;
            const size_t est_kv_one = est_kv_rows * (size_t)cfg_.head_dim * (kv_int8_ ? 1ULL : 2ULL)
                                    + (kv_int8_ ? est_kv_rows * sizeof(float) : 0ULL);
            size_t est_kv = (size_t)cfg_.num_layers * 2ULL * est_kv_one;
            size_t est_scratch = (512ULL << 20);
            l0_.check_vram_budget(est_w + est_kv + est_scratch, "Llama/Qwen-EXL3 (weights + KV + scratch)");
        }

        SafetensorsStore st;
        st.open_dir(model_dir);

        // embed_tokens: BF16/F16 weight OR EXL3 ring (.trellis + .signs)
        if (st.has("model.embed_tokens.trellis")) {
            const auto& tr = st.get("model.embed_tokens.trellis");
            if (tr.dtype != "I16" || tr.shape.size() != 2 || tr.shape[0] != cfg_.vocab_size) {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.trellis shape/dtype mismatch");
            }
            const auto& sg = st.get("model.embed_tokens.signs");
            size_t sg_elems = 1;
            for (int64_t s : sg.shape) sg_elems *= (size_t)s;
            if (sg_elems != H) {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.signs elem count mismatch");
            }
            std::vector<float> signs_f32(H);
            if (sg.dtype == "F16") {
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(sg.data);
                for (size_t i = 0; i < H; ++i) signs_f32[i] = exl3_f16_to_f32(sp[i]);
            } else if (sg.dtype == "BF16") {
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(sg.data);
                for (size_t i = 0; i < H; ++i) signs_f32[i] = exl3_bf16_to_f32(sp[i]);
            } else if (sg.dtype == "F32") {
                std::memcpy(signs_f32.data(), sg.data, H * sizeof(float));
            } else {
                throw std::runtime_error("Fail-closed EXL3 embed_tokens.signs dtype: " + sg.dtype);
            }
            std::vector<uint16_t> emb_bf16(V * H);
            exl3_unpack_embed_tokens_bf16(reinterpret_cast<const uint16_t*>(tr.data),
                                          cfg_.vocab_size, (int)tr.shape[1],
                                          signs_f32.data(), cfg_.hidden_size,
                                          emb_bf16.data());
            embed_tokens_ = l0_.alloc_device(V * H * sizeof(uint16_t), 64);
            h2d_chunked(l0_, embed_tokens_, emb_bf16.data(), V * H * sizeof(uint16_t));
        } else {
            embed_tokens_ = upload_bf16_or_f16(l0_, st, "model.embed_tokens.weight", V * H);
        }

        // lm_head: EXL3 (.trellis/.suh/.svh), tied embed_tokens, or BF16/F16 weight
        const int hw = (int)std::thread::hardware_concurrency();
        const int exl3_threads = std::max(1, std::min(16, hw > 0 ? hw : 4));
        if (st.has("lm_head.trellis")) {
            const auto& lm_meta = ecfg.require_exl3_mul1("lm_head");
            if (exl3_lmhead_bits2_index(lm_meta.bits2) < 0) {
                throw std::runtime_error("Fail-closed: EXL3 lm_head bits2=" + std::to_string(lm_meta.bits2) +
                                         " unsupported (supported: 8, 10, 12, 16)");
            }
            lm_head_exl3_ = load_exl3_linear(l0_, st, ecfg, {"lm_head"}, cfg_.hidden_size, cfg_.vocab_size, exl3_threads);
        } else if (cfg_.tie_word_embeddings) {
            lm_head_ = embed_tokens_;
        } else {
            lm_head_ = upload_bf16_or_f16(l0_, st, "lm_head.weight", V * H);
        }

        final_norm_ = upload_bf16_or_f16(l0_, st, "model.norm.weight", H);
        cfg_.has_qk_norm = st.has("model.layers.0.self_attn.q_norm.weight") &&
                           st.has("model.layers.0.self_attn.k_norm.weight");

        layers_.resize(cfg_.num_layers);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            auto& lw = layers_[l];
            std::string lp = "model.layers." + std::to_string(l);
            for (const char* bname : {
                    ".self_attn.q_proj.bias", ".self_attn.k_proj.bias", ".self_attn.v_proj.bias",
                    ".self_attn.o_proj.bias", ".mlp.gate_proj.bias", ".mlp.up_proj.bias", ".mlp.down_proj.bias"}) {
                if (st.has(lp + bname)) {
                    throw std::runtime_error("Unsupported linear bias tensor in LlamaDenseEngine (fail-closed): " + lp + bname);
                }
            }
            lw.input_layernorm          = upload_bf16_or_f16(l0_, st, lp + ".input_layernorm.weight", H);
            lw.post_attention_layernorm = upload_bf16_or_f16(l0_, st, lp + ".post_attention_layernorm.weight", H);
            if (cfg_.has_qk_norm) {
                lw.q_norm = upload_bf16_or_f16(l0_, st, lp + ".self_attn.q_norm.weight", (size_t)cfg_.head_dim);
                lw.k_norm = upload_bf16_or_f16(l0_, st, lp + ".self_attn.k_norm.weight", (size_t)cfg_.head_dim);
            }
            lw.qkv_proj = load_exl3_linear(l0_, st, ecfg,
                {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
                cfg_.hidden_size, qkv_n, exl3_threads);
            lw.o_proj = load_exl3_linear(l0_, st, ecfg,
                {lp + ".self_attn.o_proj"}, o_k, cfg_.hidden_size, exl3_threads);
            lw.mlp_gate_up = load_exl3_linear(l0_, st, ecfg,
                {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, cfg_.hidden_size, 2 * cfg_.intermediate_size, exl3_threads);
            lw.mlp_down = load_exl3_linear(l0_, st, ecfg,
                {lp + ".mlp.down_proj"}, cfg_.intermediate_size, cfg_.hidden_size, exl3_threads);
        }
        l0_.sync();
        st.close_all();
        return;
    }

    // XeBit4 (hf_int4_g16) path
    mod_dec_ = l0_.load_module(kernel_dir, "hf_int4_kernels_decode128", "-cl-std=CL3.0 -cl-mad-enable");
    mod_xmx_ = l0_.load_module(kernel_dir, "hf_int4_kernels", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread");
    for (int m = 1; m <= 8; ++m) {
        k_dec128_[m] = l0_.get_kernel(mod_dec_, "hf_decode_fused_m" + std::to_string(m));
        k_dec64_[m]  = l0_.get_kernel(mod_dec_, "hf_decode_fused_had64_m" + std::to_string(m));
    }
    k_fwht128_actq_     = l0_.get_kernel(mod_dec_, "fused_fwht128_actq");
    k_fwht64_actq_      = l0_.get_kernel(mod_dec_, "fused_fwht64_actq");
    k_fwht128_actq16_   = l0_.get_kernel(mod_dec_, "fused_fwht128_actq16");
    k_fwht64_actq16_    = l0_.get_kernel(mod_dec_, "fused_fwht64_actq16");
    k_dpas_m8_sk4_128_  = l0_.get_kernel(mod_dec_, "hf_dpas_m8_sk4");
    k_dpas_m16_sk4_128_ = l0_.get_kernel(mod_dec_, "hf_dpas_m16_sk4");
    k_dpas_m16_sk4_     = l0_.get_kernel(mod_xmx_, "hf_dpas_m16_sk4");
    k_dpas_m32_sk4_     = l0_.get_kernel(mod_xmx_, "hf_dpas_m32_sk4");
    k_dpas_m64_         = l0_.get_kernel(mod_xmx_, "hf_dpas_m64_n16_wg16");
    k_dpas_m128_wg8_    = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16_wg8");
    k_dpas_m128_        = l0_.get_kernel(mod_xmx_, "hf_dpas_m128_n16");

    if (!root.has("quantization_config") || root.at("quantization_config").type != JsonVal::Object) {
        throw std::runtime_error(
            "Missing quantization_config in config.json (fail-closed). "
            "xe-serve LlamaEngine runs XeBit4 (layout='xe2_dpas_native_v1') and native EXL3 (mul1) checkpoints; "
            "for raw BF16 or GGUF checkpoints, quantize to XeBit first or use vLLM / llama.cpp.");
    }
    const auto& qc = root.at("quantization_config");
    if (!qc.has("quant_method") || qc.at("quant_method").type != JsonVal::String) {
        throw std::runtime_error("Invalid quantization_config: missing string key 'quant_method' (fail-closed)");
    }
    std::string qm = qc.at("quant_method").as_str();
    if (qm != "hf_int4_g16" && qm != "xebit" && qm != "xebit4") {
        throw std::runtime_error("Unsupported quant_method (fail-closed): " + qm);
    }
    if (!qc.has("layout") || qc.at("layout").type != JsonVal::String) {
        throw std::runtime_error(
            "Unsupported quantization_config (quant_method='" + qm +
            "', missing required 'layout' key — fail-closed). "
            "xe-serve LlamaEngine requires an XeBit4 checkpoint with layout='xe2_dpas_native_v1'.");
    }
    if (qc.at("layout").as_str() != "xe2_dpas_native_v1") {
        throw std::runtime_error("Unsupported layout (require xe2_dpas_native_v1): " + qc.at("layout").as_str());
    }
    if (!qc.has("group_size") || qc.at("group_size").type != JsonVal::Number || qc.at("group_size").as_int() != 16) {
        throw std::runtime_error("Unsupported or missing group_size (require 16)");
    }
    if (!qc.has("hadamard_block") || qc.at("hadamard_block").type != JsonVal::Number) {
        throw std::runtime_error("Missing hadamard_block in quantization_config (require 64 or 128)");
    }
    cfg_.default_had_block = (int)qc.at("hadamard_block").as_int();
    if (cfg_.default_had_block != 64 && cfg_.default_had_block != 128) {
        throw std::runtime_error("Unsupported hadamard_block (require 64 or 128)");
    }
    if (!qc.has("rotation") || qc.at("rotation").type != JsonVal::String) {
        throw std::runtime_error("Missing rotation in quantization_config (require Had128NoPerm or Had64NoPerm)");
    }
    std::string rot = qc.at("rotation").as_str();
    if (rot != "Had128NoPerm" && rot != "Had64NoPerm") {
        throw std::runtime_error("Unsupported rotation (fail-closed): " + rot);
    }
    cfg_.had_seed = qc.has("had_seed") ? (uint64_t)qc.at("had_seed").as_int(101) : 101ULL;

    // Pre-upload fail-closed VRAM budget estimate (exact weights + KV + scratch)
    {
        auto lin_bytes = [](size_t K, size_t N) -> size_t {
            return (K / 8) * N * 4 + (K / 64) * N * 2 + N * 4;
        };
        size_t per_layer_w = lin_bytes(cfg_.hidden_size, (size_t)qkv_n)
                           + lin_bytes((size_t)o_k, cfg_.hidden_size)
                           + lin_bytes(cfg_.hidden_size, 2 * (size_t)cfg_.intermediate_size)
                           + lin_bytes(cfg_.intermediate_size, cfg_.hidden_size);
        size_t embed_b = V * H * 2 * (cfg_.tie_word_embeddings ? 1 : 2);
        size_t est_w = (size_t)cfg_.num_layers * per_layer_w + embed_b;
        const size_t est_kv_rows = (size_t)num_slots_ * (size_t)max_seq_ * (size_t)cfg_.num_kv_heads;
        const size_t est_kv_one = est_kv_rows * (size_t)cfg_.head_dim * (kv_int8_ ? 1ULL : 2ULL)
                                + (kv_int8_ ? est_kv_rows * sizeof(float) : 0ULL);
        size_t est_kv = (size_t)cfg_.num_layers * 2ULL * est_kv_one;
        size_t est_scratch = (512ULL << 20);
        l0_.check_vram_budget(est_w + est_kv + est_scratch, "Llama/Qwen-XeBit4 (weights + KV + scratch)");
    }

    upload_hadamard_signs(l0_, qc, cfg_.had_seed, signs_by_k_);

    SafetensorsStore st;
    st.open_dir(model_dir);

    embed_tokens_ = upload_raw(l0_, st, "model.embed_tokens.weight", "BF16", V * H);
    lm_head_ = cfg_.tie_word_embeddings
             ? embed_tokens_
             : upload_raw(l0_, st, "lm_head.weight", "BF16", V * H);
    final_norm_ = upload_raw(l0_, st, "model.norm.weight", "BF16", H);

    cfg_.has_qk_norm = st.has("model.layers.0.self_attn.q_norm.weight") &&
                       st.has("model.layers.0.self_attn.k_norm.weight");

    int hb_h  = (cfg_.hidden_size % 128 == 0) ? cfg_.default_had_block : 64;
    int hb_o  = (o_k % 128 == 0) ? cfg_.default_had_block : 64;
    int hb_i  = (cfg_.intermediate_size % 128 == 0) ? cfg_.default_had_block : 64;

    StagingBuf stage(l0_, 128ULL * 1024 * 1024);
    layers_.resize(cfg_.num_layers);
    for (int l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        std::string lp = "model.layers." + std::to_string(l);
        for (const char* bname : {
                ".self_attn.q_proj.bias", ".self_attn.k_proj.bias", ".self_attn.v_proj.bias",
                ".self_attn.o_proj.bias", ".mlp.gate_proj.bias", ".mlp.up_proj.bias", ".mlp.down_proj.bias"}) {
            if (st.has(lp + bname)) {
                throw std::runtime_error("Unsupported linear bias tensor in LlamaDenseEngine (fail-closed): " + lp + bname);
            }
        }
        lw.input_layernorm          = upload_raw(l0_, st, lp + ".input_layernorm.weight", "BF16", H);
        lw.post_attention_layernorm = upload_raw(l0_, st, lp + ".post_attention_layernorm.weight", "BF16", H);
        if (cfg_.has_qk_norm) {
            lw.q_norm = upload_raw(l0_, st, lp + ".self_attn.q_norm.weight", "BF16", (size_t)cfg_.head_dim);
            lw.k_norm = upload_raw(l0_, st, lp + ".self_attn.k_norm.weight", "BF16", (size_t)cfg_.head_dim);
        }
        lw.qkv_proj = load_fused_linear(l0_, st, stage,
            {lp + ".self_attn.q_proj", lp + ".self_attn.k_proj", lp + ".self_attn.v_proj"},
            hb_h, cfg_.hidden_size, qkv_n);
        lw.o_proj = load_fused_linear(l0_, st, stage,
            {lp + ".self_attn.o_proj"}, hb_o, o_k, cfg_.hidden_size);
        lw.mlp_gate_up = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.gate_proj", lp + ".mlp.up_proj"}, hb_h, cfg_.hidden_size, 2 * cfg_.intermediate_size);
        lw.mlp_down = load_fused_linear(l0_, st, stage,
            {lp + ".mlp.down_proj"}, hb_i, cfg_.intermediate_size, cfg_.hidden_size);
    }
    l0_.sync();
    st.close_all();
}

void LlamaDenseEngine::alloc_scratch_and_kv() {
    const size_t rows_per_slot = (size_t)max_seq_ * (size_t)cfg_.num_kv_heads;
    kv_data_per_slot_  = rows_per_slot * (size_t)cfg_.head_dim * (kv_int8_ ? sizeof(int8_t) : sizeof(uint16_t));
    kv_scale_per_slot_ = kv_int8_ ? rows_per_slot * sizeof(float) : 0;
    const size_t kv_data_per_layer  = kv_data_per_slot_ * (size_t)num_slots_;
    const size_t kv_scale_per_layer = kv_scale_per_slot_ * (size_t)num_slots_;
    const size_t kv_per_layer = kv_data_per_layer + kv_scale_per_layer;
    const size_t total_kv = (size_t)cfg_.num_layers * 2ULL * kv_per_layer;

    const size_t M = (size_t)max_batch_;
    const size_t H = (size_t)cfg_.hidden_size;
    const size_t I = (size_t)cfg_.intermediate_size;
    const size_t qkv_n = (size_t)(cfg_.num_heads + 2 * cfg_.num_kv_heads) * (size_t)cfg_.head_dim;
    const size_t q_n   = (size_t)cfg_.num_heads * (size_t)cfg_.head_dim;
    const size_t max_k = std::max({H, I, q_n});
    const size_t max_part_n = std::max({qkv_n, 2 * I, H});

    size_t est_scratch = (size_t)max_logits_rows_ * (size_t)cfg_.vocab_size * sizeof(float) + (256ULL << 20);
    l0_.check_vram_budget(total_kv + est_scratch, "Llama/Qwen (KV + scratch)");

    for (auto& lw : layers_) {
        lw.k_cache = l0_.alloc_device(kv_data_per_layer, 64);
        lw.v_cache = l0_.alloc_device(kv_data_per_layer, 64);
        if (kv_int8_) {
            lw.k_scale = l0_.alloc_device(kv_scale_per_layer, 64);
            lw.v_scale = l0_.alloc_device(kv_scale_per_layer, 64);
        }
    }

    d_dummy_     = l0_.alloc_device(64, 64);
    d_tok_ids_   = l0_.alloc_device(M * sizeof(int), 64);
    d_positions_ = l0_.alloc_device(M * sizeof(int), 64);
    d_hidden_    = l0_.alloc_device(M * H * 2, 64);
    d_norm_      = l0_.alloc_device(M * H * 2, 64);
    d_qkv_       = l0_.alloc_device(M * qkv_n * 2, 64);
    d_q_         = l0_.alloc_device(M * q_n * 2, 64);
    d_attn_out_  = l0_.alloc_device(M * q_n * 2, 64);
    d_mid_o_     = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * max_splits_ * cfg_.head_dim * 4, 64);
    d_mid_ml_    = l0_.alloc_device((size_t)max_decode_batch_ * cfg_.num_heads * max_splits_ * 2 * 4, 64);
    d_o_out_     = l0_.alloc_device(M * H * 2, 64);
    d_mlp_gu_    = l0_.alloc_device(M * 2 * I * 2, 64);
    d_mlp_act_   = l0_.alloc_device(M * I * 2, 64);
    d_mlp_out_   = l0_.alloc_device(M * H * 2, 64);

    num_lm_wg_    = (cfg_.vocab_size + 1023) / 1024;
    d_wg_max_val_ = l0_.alloc_device((size_t)max_logits_rows_ * num_lm_wg_ * sizeof(float), 64);
    d_wg_max_idx_ = l0_.alloc_device((size_t)max_logits_rows_ * num_lm_wg_ * sizeof(int), 64);
    d_out_tok_    = l0_.alloc_device((size_t)max_logits_rows_ * sizeof(int), 64);
    d_topk_part_val_ = l0_.alloc_device((size_t)max_logits_rows_ * 128 * 64 * sizeof(float), 64);
    d_topk_part_idx_ = l0_.alloc_device((size_t)max_logits_rows_ * 128 * 64 * sizeof(int), 64);
    d_topk_val_      = l0_.alloc_device((size_t)max_logits_rows_ * 64 * sizeof(float), 64);
    d_topk_idx_      = l0_.alloc_device((size_t)max_logits_rows_ * 64 * sizeof(int), 64);
    d_mass_part_     = l0_.alloc_device((size_t)max_logits_rows_ * GpuTop64Mass::kMassWorkGroups * 2 * sizeof(float), 64);
    d_mass_          = l0_.alloc_device((size_t)max_logits_rows_ * 2 * sizeof(float), 64);
    d_logits_        = l0_.alloc_device((size_t)max_logits_rows_ * cfg_.vocab_size * sizeof(float), 64);

    d_xi8_        = l0_.alloc_device(M * max_k, 64);
    d_sx_         = l0_.alloc_device(M * sizeof(float), 64);
    d_ci32_dummy_ = l0_.alloc_device(64, 64);

    if (cfg_.is_exl3) {
        d_exl3_a_f16_    = l0_.alloc_device(M * max_k * sizeof(uint16_t), 64);
        d_exl3_part_out_ = l0_.alloc_device(M * max_part_n * sizeof(uint16_t), 64);
        d_exl3_sx_       = l0_.alloc_device((max_k / 128) * M * sizeof(float), 64);
        d_exl3_xhat_     = l0_.alloc_device(M * sizeof(float), 64);
        d_exl3_zero_i32_ = l0_.alloc_device(64, 64);
        l0_.memset_zero(d_exl3_zero_i32_, 64);
        l0_.sync();
        if (exl3_dp_enabled_) {
            d_exl3_strip_ = l0_.alloc_device(exl3_dp_scratch_bytes(), 64);
            exl3_dp_scratch_ = Exl3DpScratch{d_exl3_strip_, d_exl3_a_f16_, d_xi8_, d_exl3_sx_, d_exl3_xhat_};
        }
    }

    h_tok_ids_   = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_positions_ = static_cast<int*>(l0_.alloc_host(M * 256 * sizeof(int), 64));
    h_out_tok_   = static_cast<int*>(l0_.alloc_host((size_t)std::max(max_batch_, max_logits_rows_) * sizeof(int), 64));
    h_graph_tok_ = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_graph_pos_ = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_graph_out_ = static_cast<int*>(l0_.alloc_host(32 * sizeof(int), 64));
    h_topk_val_  = static_cast<float*>(l0_.alloc_host((size_t)max_logits_rows_ * 64 * sizeof(float), 64));
    h_topk_idx_  = static_cast<int*>(l0_.alloc_host((size_t)max_logits_rows_ * 64 * sizeof(int), 64));
    h_mass_      = static_cast<float*>(l0_.alloc_host((size_t)max_logits_rows_ * 2 * sizeof(float), 64));
}

void LlamaDenseEngine::launch_exl3_linear(const LlamaPackedLinear& lin, void* x, void* out, int M, bool exact_dec) {
    const bool use_dec = (M <= 16) || exact_dec;
    const bool multi_part = (lin.exl3_parts.size() > 1);
    const int apply_h128 = 1;
    bool prev_prep_valid = false;
    bool prev_used_i8 = false;

    for (size_t pi = 0; pi < lin.exl3_parts.size(); ++pi) {
        const auto& lpart = lin.exl3_parts[pi];
        const auto& part  = lpart.base;
        const int slot = exl3_bits2_index(part.bits2);
        if (slot < 0) {
            throw std::runtime_error("Fail-closed: launch_exl3_linear invalid bits2=" + std::to_string(part.bits2));
        }

        // L2-strip dequant-once prefill: decode each N-strip once into L2 scratch and write BF16 straight into
        // the fused output row (ldc = lin.N, col_off = part.col_offset), eliminating part d2d_2d staging copies.
        if (!use_dec && exl3_dp_enabled_) {
            const Exl3DpPath dp = exl3_dp_choose(cfg_.exl3_prefill_dtype, kLlamaExl3DpAutoInt8,
                                                 part.bits2, M, part.N, part.K);
            if (dp != Exl3DpPath::Legacy) {
                Exl3DpPart dpp;
                dpp.x = x; dpp.suh = part.suh; dpp.w_pack = part.w_pack; dpp.svh = part.svh; dpp.out = out;
                dpp.M = M; dpp.N = part.N; dpp.K = part.K; dpp.bits2 = part.bits2;
                dpp.ldc = lin.N; dpp.col_off = part.col_offset; dpp.apply_h128 = apply_h128;
                exl3_dp_launch_part(l0_, exl3_dp_, exl3_dp_scratch_, dp, dpp);
                prev_prep_valid = false;
                prev_used_i8 = false;
                continue;
            }
        }

        // M=1 dual-part fusion (e.g. k+v and gate+up): reads X ONCE via exl3_moe_input_had128_gu_bf16
        // and runs both projections in ONE gy=2 launch via exl3_mul1_moe_dec_b* (bit-exact 0-ULP).
        if (M == 1 && pi + 1 < lin.exl3_parts.size()) {
            const auto& p2 = lin.exl3_parts[pi + 1].base;
            const int moe_slot = exl3_moe_bits2_index(part.bits2);
            if (moe_slot >= 0 && p2.bits2 == part.bits2 && p2.K == part.K && p2.N == part.N) {
                void* a0 = d_exl3_a_f16_;
                void* a1 = static_cast<uint16_t*>(d_exl3_a_f16_) + (size_t)part.K;
                void* o0 = static_cast<uint16_t*>(out) + part.col_offset;
                void* o1 = static_cast<uint16_t*>(out) + p2.col_offset;
                void* null_ptr = nullptr;
                l0_.launch(k_exl3_moe_in_gu_f16_, (uint32_t)(part.K / 128), 1u, 1u, 16u, 1u, 1u,
                           x, part.suh, p2.suh, d_exl3_zero_i32_, null_ptr, a0, a1,
                           1, part.K, 1, 1);
                l0_.launch(k_exl3_moe_dec_[(size_t)moe_slot], (uint32_t)((part.N + 127) / 128), 2u, 1u, 512u, 1u, 1u,
                           a0, part.w_pack, part.svh, o0,
                           a1, p2.w_pack,   p2.svh,   o1,
                           d_exl3_zero_i32_, null_ptr, 1, part.N, part.K, 1, 1, 0, 0, apply_h128);
                prev_prep_valid = false;
                prev_used_i8 = false;
                ++pi;
                continue;
            }
        }

        // L2-hot exact M-invariant decode slices for C=17..32: keeps part.w_pack hot in 24 MiB L2
        // across consecutive 16-row slices while preserving strict ndiff=0 greedy parity vs C=1!
        if (use_dec && M > 16) {
            const bool can_reuse = prev_prep_valid && (pi > 0) && lpart.reuse_prev_suh && !prev_used_i8;
            if (!can_reuse) {
                l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                           x, part.suh, d_exl3_a_f16_, M, part.K);
            }
            for (int r0 = 0; r0 < M; r0 += 16) {
                const int rm = std::min(16, M - r0);
                void* ar = static_cast<uint16_t*>(d_exl3_a_f16_) + (size_t)r0 * (size_t)part.K;
                void* dr = multi_part
                               ? static_cast<void*>(static_cast<uint16_t*>(d_exl3_part_out_) + (size_t)r0 * (size_t)part.N)
                               : static_cast<void*>(static_cast<uint16_t*>(out) + (size_t)r0 * (size_t)part.N);
                exl3_dense_dec_launch(l0_, exl3_sk_, k_exl3_dense_dec_[(size_t)slot], part.bits2, ar, part.w_pack, part.svh,
                                      dr, rm, part.N, part.K, apply_h128);
            }
            prev_prep_valid = true;
            prev_used_i8 = false;
            if (multi_part) {
                l0_.d2d_2d(out, (size_t)lin.N * 2, (size_t)part.col_offset * 2,
                           d_exl3_part_out_, (size_t)part.N * 2, (size_t)part.N * 2, (size_t)M);
            }
            continue;
        }
        void* dst = out;
        bool need_d2d = false;
        if (multi_part) {
            if (M == 1) {
                dst = static_cast<uint16_t*>(out) + part.col_offset;
            } else {
                dst = d_exl3_part_out_;
                need_d2d = true;
            }
        }
        const bool want_i8 = !use_dec && dense_exl3_prefill_uses_int8(cfg_.exl3_prefill_dtype, part.bits2);
        const bool can_reuse = prev_prep_valid && (pi > 0) && lpart.reuse_prev_suh && (want_i8 == prev_used_i8);
        if (use_dec) {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                           x, part.suh, d_exl3_a_f16_, M, part.K);
            }
            exl3_dense_dec_launch(l0_, exl3_sk_, k_exl3_dense_dec_[(size_t)slot], part.bits2, d_exl3_a_f16_, part.w_pack,
                                  part.svh, dst, M, part.N, part.K, apply_h128);
        } else if (want_i8) {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_i8_, (uint32_t)M, 1u, 1u, 128u, 1u, 1u,
                           x, part.suh, d_xi8_, d_exl3_sx_, d_exl3_xhat_, M, part.K);
            }
            l0_.launch(k_exl3_dense_pre_i8_[(size_t)slot],
                       (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                       d_xi8_, d_exl3_sx_, d_exl3_xhat_, part.w_pack, part.svh, dst,
                       M, part.N, part.K, apply_h128);
        } else {
            if (!can_reuse) {
                l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)M, 1u, 16u, 1u, 1u,
                           x, part.suh, d_exl3_a_f16_, M, part.K);
            }
            l0_.launch(k_exl3_dense_pre_f16_[(size_t)slot],
                       (uint32_t)((part.N + 127) / 128), (uint32_t)((M + 127) / 128), 1u, 128u, 1u, 1u,
                       d_exl3_a_f16_, part.w_pack, part.svh, dst, M, part.N, part.K, apply_h128);
        }
        prev_prep_valid = true;
        prev_used_i8 = want_i8;
        if (need_d2d) {
            l0_.d2d_2d(out, (size_t)lin.N * 2, (size_t)part.col_offset * 2,
                       d_exl3_part_out_, (size_t)part.N * 2, (size_t)part.N * 2, (size_t)M);
        }
    }
}

void LlamaDenseEngine::launch_dense_linear(const LlamaPackedLinear& lin, void* x, void* out, int M, bool exact_dec) {
    if (lin.is_exl3) {
        launch_exl3_linear(lin, x, out, M, exact_dec);
        return;
    }
    void* signs = signs_by_k_.at(lin.K);
    bool dpas_safe = ((int64_t)lin.K * 16384LL <= (int64_t)INT32_MAX);
    if (M == 1 || !dpas_safe) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        for (int off = 0; off < M; off += 8) {
            int mc = std::min(8, M - off);
            ze_kernel_handle_t k = (lin.had_block == 64) ? k_dec64_[mc] : k_dec128_[mc];
            void* x_ptr = (uint8_t*)x + (size_t)off * lin.K * 2;
            void* o_ptr = (uint8_t*)out + (size_t)off * lin.N * 2;
            l0_.launch(k, gx, 1, 1, 128, 1, 1,
                       x_ptr, signs, lin.q_pack, lin.u_pack, lin.d_row, lin.bias_corr, o_ptr, lin.N, lin.K);
        }
        return;
    }
    if (M <= 8) {
        uint32_t gx = (uint32_t)((lin.N + 31) / 32);
        if (verify_w4a8_) {
            ze_kernel_handle_t k_act = (lin.had_block == 64) ? k_fwht64_actq_ : k_fwht128_actq_;
            l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            int dump0 = 0;
            l0_.launch(k_dpas_m8_sk4_128_, gx, 1, 1, 128, 1, 1,
                       d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                       out, d_ci32_dummy_, M, lin.N, lin.K, dump0);
        } else {
            ze_kernel_handle_t k_act16 = (lin.had_block == 64) ? k_fwht64_actq16_ : k_fwht128_actq16_;
            l0_.launch(k_act16, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);
            int M2 = 2 * M, dump2 = 2;
            ze_kernel_handle_t k_d = (M2 <= 8) ? k_dpas_m8_sk4_128_ : k_dpas_m16_sk4_128_;
            l0_.launch(k_d, gx, 1, 1, 128, 1, 1,
                       d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
                       out, d_ci32_dummy_, M2, lin.N, lin.K, dump2);
        }
        return;
    }
    ze_kernel_handle_t k_act = (lin.had_block == 64) ? k_fwht64_actq_ : k_fwht128_actq_;
    l0_.launch(k_act, (uint32_t)M, 1, 1, 256, 1, 1, x, signs, d_xi8_, d_sx_, lin.K);

    ze_kernel_handle_t k_dpas;
    int sg_m, wg_n;
    bool small_sk4 = (M <= 32);
    if (M <= 16)            { k_dpas = k_dpas_m16_sk4_;  sg_m = 16;  wg_n = 2;  }
    else if (M <= 32)       { k_dpas = k_dpas_m32_sk4_;  sg_m = 32;  wg_n = 2;  }
    else if (M <= 64)       { k_dpas = k_dpas_m64_;      sg_m = 64;  wg_n = 16; }
    else if (lin.N <= 5120) { k_dpas = k_dpas_m128_wg8_; sg_m = 128; wg_n = 8;  }
    else                    { k_dpas = k_dpas_m128_;     sg_m = 128; wg_n = 16; }

    uint32_t lx = small_sk4 ? 128u : (uint32_t)(wg_n * 16);
    uint32_t gx = (uint32_t)((lin.N + wg_n * 16 - 1) / (wg_n * 16));
    uint32_t gy = (uint32_t)((M + sg_m - 1) / sg_m);
    int dump = 0;
    l0_.launch(k_dpas, gx, gy, 1, lx, 1, 1,
               d_xi8_, lin.q_pack, lin.u_pack, d_sx_, lin.d_row, lin.bias_corr,
               out, d_ci32_dummy_, M, lin.N, lin.K, dump);
}

void LlamaDenseEngine::launch_lm_head(void* norm_in, void* logits_out, int lm_M) {
    if (lm_head_exl3_.is_exl3) {
        const auto& part = lm_head_exl3_.exl3_parts[0].base;
        const int slot = exl3_bits2_index(part.bits2);
        const int apply_h128 = 1;
        for (int r0 = 0; r0 < lm_M; r0 += 16) {
            const int rm = std::min(16, lm_M - r0);
            void* xr = static_cast<uint16_t*>(norm_in) + (size_t)r0 * (size_t)part.K;
            void* yr = static_cast<float*>(logits_out) + (size_t)r0 * (size_t)part.N;
            l0_.launch(k_exl3_in_f16_, (uint32_t)(part.K / 128), (uint32_t)rm, 1u, 16u, 1u, 1u,
                       xr, part.suh, d_exl3_a_f16_, rm, part.K);
            l0_.launch(k_exl3_lmhead_dec_[(size_t)slot], (uint32_t)((part.N + 127) / 128), 1u, 1u, 512u, 1u, 1u,
                       d_exl3_a_f16_, part.w_pack, part.svh, yr, rm, part.N, part.K, apply_h128);
        }
        return;
    }
    float softcap = 0.0f;
    uint32_t gx_xmx = (uint32_t)((cfg_.vocab_size + 127) / 128);
    uint32_t gy_xmx = (uint32_t)((lm_M + 15) / 16);
    l0_.launch(k_lm_head_xmx_, gx_xmx, gy_xmx, 1, 64, 1, 1,
               norm_in, lm_head_, logits_out, lm_M, cfg_.vocab_size, cfg_.hidden_size, softcap);
}

void LlamaDenseEngine::enqueue_step_body(int M, int num_splits, bool compute_lm_head, void* logits_ptr, int slot) {
    const int H = cfg_.hidden_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
               embed_tokens_, d_tok_ids_, d_hidden_, H, emb_scale);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        void* kc = k_cache_ptr(lw, slot);
        void* vc = v_cache_ptr(lw, slot);
        void* ks = k_scale_ptr(lw, slot);
        void* vs = v_scale_ptr(lw, slot);

        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, M);

        void* qn = cfg_.has_qk_norm ? lw.q_norm : d_dummy_;
        void* kn = cfg_.has_qk_norm ? lw.k_norm : d_dummy_;
        int has_qkn = cfg_.has_qk_norm ? 1 : 0;
        if (kv_int8_) {
            l0_.launch(k_qkv_rope_i8_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, (uint32_t)(D / 2), 1, 1,
                       d_qkv_, d_positions_, d_inv_freq_, qn, kn,
                       d_q_, kc, vc, ks, vs,
                       Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), (uint32_t)M, 1, (uint32_t)(D / 2), 1, 1,
                       d_qkv_, d_positions_, d_inv_freq_, qn, kn,
                       d_q_, kc, vc, Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps);
        }

        if (M > max_decode_batch_) {
            if (kv_int8_) {
                l0_.launch(k_attn_pre_i8_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                           d_q_, kc, vc, ks, vs, d_positions_, d_attn_out_,
                           M, Hq, Hkv, D, 0, 0, attn_scale);
            } else if (k_attn_pre_xmx_ != nullptr) {
                if (D == 256) {
                    l0_.launch(k_attn_pre_xmx_, (uint32_t)((M + 15) / 16), (uint32_t)Hkv, (uint32_t)((gqa + 3) / 4),
                               512, 1, 1, d_q_, kc, vc, d_positions_, d_attn_out_, M, Hq, Hkv, attn_scale);
                } else {
                    l0_.launch(k_attn_pre_xmx_, (uint32_t)((M + 7) / 8), (uint32_t)Hkv, 1, 256, 1, 1,
                               d_q_, kc, vc, d_positions_, d_attn_out_,
                               M, Hq, Hkv, attn_scale);
                }
            } else {
                l0_.launch(k_attn_pre_, (uint32_t)((M + 7) / 8), (uint32_t)Hq, 1, 128, 1, 1,
                           d_q_, kc, vc, d_positions_, d_attn_out_,
                           M, Hq, Hkv, D, 0, 0, attn_scale);
            }
        } else {
            if (kv_int8_) {
                l0_.launch(k_attn_dec_i8_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, kc, vc, ks, vs, d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, attn_scale);
            } else {
                l0_.launch(k_attn_dec_, (uint32_t)num_splits, (uint32_t)Hkv, (uint32_t)M,
                           (uint32_t)(gqa * 16), 1, 1,
                           d_q_, kc, vc, d_positions_,
                           d_mid_o_, d_mid_ml_, d_attn_out_,
                           Hq, Hkv, D, num_splits, 0, 0, attn_scale);
            }
            if (num_splits > 1) {
                uint32_t lx_s2 = (D < 256) ? (uint32_t)D : 256u;
                l0_.launch(k_attn_s2_, (uint32_t)Hq, (uint32_t)M, 1, lx_s2, 1, 1,
                           d_mid_o_, d_mid_ml_, d_attn_out_, Hq, D, num_splits);
            }
        }

        launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, M);

        l0_.launch(k_add_rmsnorm_, (uint32_t)M, 1, 1, 256, 1, 1,
                   d_hidden_, d_o_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, M);
        l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 2047) / 2048), (uint32_t)M, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
        launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, M);
    }

    if (!compute_lm_head) {
        l0_.launch(k_res_add_, (uint32_t)((H + 255) / 256), (uint32_t)M, 1, 256, 1, 1,
                   d_hidden_, d_mlp_out_, H);
        return;
    }

    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* lm_hid = (M <= max_decode_batch_)
                   ? d_hidden_
                   : static_cast<void*>(static_cast<uint16_t*>(d_hidden_) + (size_t)(M - 1) * H);
    void* lm_mlp = (M <= max_decode_batch_)
                   ? d_mlp_out_
                   : static_cast<void*>(static_cast<uint16_t*>(d_mlp_out_) + (size_t)(M - 1) * H);
    l0_.launch(k_add_rmsnorm_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               lm_hid, lm_mlp, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    void* lm_out = logits_ptr ? logits_ptr : d_logits_;
    launch_lm_head(d_norm_, lm_out, lm_M);
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)lm_M, 1, 256, 1, 1,
               lm_out, d_wg_max_val_, d_wg_max_idx_, cfg_.vocab_size, num_lm_wg_);
    l0_.launch(k_argmax_s2_, (uint32_t)lm_M, 1, 1, 256, 1, 1,
               d_wg_max_val_, d_wg_max_idx_, d_out_tok_, num_lm_wg_);
}

void LlamaDenseEngine::enqueue_slots_slice(int slice_off, int slice_cnt, const int* slot_ids, int num_splits) {
    const int H = cfg_.hidden_size;
    const int Hq = cfg_.num_heads;
    const int Hkv = cfg_.num_kv_heads;
    const int D = cfg_.head_dim;
    const int gqa = Hq / Hkv;
    const size_t qkv_n = (size_t)(Hq + 2 * Hkv) * (size_t)D;
    const size_t q_n   = (size_t)Hq * (size_t)D;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float emb_scale = 1.0f;

    void* tok_ptr = static_cast<int*>(d_tok_ids_) + slice_off;
    int*  pos_base = static_cast<int*>(d_positions_) + slice_off;

    l0_.launch(k_embed_, (uint32_t)((H + 255) / 256), (uint32_t)slice_cnt, 1, 256, 1, 1,
               embed_tokens_, tok_ptr, d_hidden_, H, emb_scale);

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        if (l == 0) {
            l0_.launch(k_rmsnorm_, (uint32_t)slice_cnt, 1, 1, 256, 1, 1,
                       d_hidden_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        } else {
            l0_.launch(k_add_rmsnorm_, (uint32_t)slice_cnt, 1, 1, 256, 1, 1,
                       d_hidden_, d_mlp_out_, lw.input_layernorm, d_norm_, H, cfg_.rms_norm_eps);
        }

        launch_dense_linear(lw.qkv_proj, d_norm_, d_qkv_, slice_cnt, /*exact_dec=*/true);

        void* qn = cfg_.has_qk_norm ? lw.q_norm : d_dummy_;
        void* kn = cfg_.has_qk_norm ? lw.k_norm : d_dummy_;
        int has_qkn = cfg_.has_qk_norm ? 1 : 0;

        for (int i = 0; i < slice_cnt; ++i) {
            const int slot = slot_ids[slice_off + i];
            void* kc = k_cache_ptr(lw, slot);
            void* vc = v_cache_ptr(lw, slot);
            void* ks = k_scale_ptr(lw, slot);
            void* vs = v_scale_ptr(lw, slot);
            void* qkv_i = static_cast<uint16_t*>(d_qkv_) + (size_t)i * qkv_n;
            void* pos_i = pos_base + i;
            void* q_i   = static_cast<uint16_t*>(d_q_) + (size_t)i * q_n;
            void* att_i = static_cast<uint16_t*>(d_attn_out_) + (size_t)i * q_n;

            if (kv_int8_) {
                l0_.launch(k_qkv_rope_i8_, (uint32_t)(Hq + Hkv), 1u, 1u, (uint32_t)(D / 2), 1u, 1u,
                           qkv_i, pos_i, d_inv_freq_, qn, kn,
                           q_i, kc, vc, ks, vs,
                           Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps);
                l0_.launch(k_attn_dec_i8_, (uint32_t)num_splits, (uint32_t)Hkv, 1u,
                           (uint32_t)(gqa * 16), 1u, 1u,
                           q_i, kc, vc, ks, vs, pos_i,
                           d_mid_o_, d_mid_ml_, att_i,
                           Hq, Hkv, D, num_splits, 0, 0, attn_scale);
            } else {
                l0_.launch(k_qkv_rope_, (uint32_t)(Hq + Hkv), 1u, 1u, (uint32_t)(D / 2), 1u, 1u,
                           qkv_i, pos_i, d_inv_freq_, qn, kn,
                           q_i, kc, vc, Hq, Hkv, D, has_qkn, cfg_.rms_norm_eps);
                l0_.launch(k_attn_dec_, (uint32_t)num_splits, (uint32_t)Hkv, 1u,
                           (uint32_t)(gqa * 16), 1u, 1u,
                           q_i, kc, vc, pos_i,
                           d_mid_o_, d_mid_ml_, att_i,
                           Hq, Hkv, D, num_splits, 0, 0, attn_scale);
            }
            if (num_splits > 1) {
                uint32_t lx_s2 = (D < 256) ? (uint32_t)D : 256u;
                l0_.launch(k_attn_s2_, (uint32_t)Hq, 1u, 1u, lx_s2, 1u, 1u,
                           d_mid_o_, d_mid_ml_, att_i, Hq, D, num_splits);
            }
        }

        launch_dense_linear(lw.o_proj, d_attn_out_, d_o_out_, slice_cnt, /*exact_dec=*/true);

        l0_.launch(k_add_rmsnorm_, (uint32_t)slice_cnt, 1, 1, 256, 1, 1,
                   d_hidden_, d_o_out_, lw.post_attention_layernorm, d_norm_, H, cfg_.rms_norm_eps);

        launch_dense_linear(lw.mlp_gate_up, d_norm_, d_mlp_gu_, slice_cnt, /*exact_dec=*/true);
        l0_.launch(k_silu_mul_, (uint32_t)((cfg_.intermediate_size + 2047) / 2048), (uint32_t)slice_cnt, 1, 256, 1, 1,
                   d_mlp_gu_, d_mlp_act_, cfg_.intermediate_size);
        launch_dense_linear(lw.mlp_down, d_mlp_act_, d_mlp_out_, slice_cnt, /*exact_dec=*/true);
    }

    l0_.launch(k_add_rmsnorm_, (uint32_t)slice_cnt, 1, 1, 256, 1, 1,
               d_hidden_, d_mlp_out_, final_norm_, d_norm_, H, cfg_.rms_norm_eps);

    void* logits_dst = static_cast<float*>(d_logits_) + (size_t)slice_off * (size_t)cfg_.vocab_size;
    launch_lm_head(d_norm_, logits_dst, slice_cnt);

    void* wg_v = static_cast<float*>(d_wg_max_val_) + (size_t)slice_off * (size_t)num_lm_wg_;
    void* wg_i = static_cast<int*>(d_wg_max_idx_) + (size_t)slice_off * (size_t)num_lm_wg_;
    void* out_t = static_cast<int*>(d_out_tok_) + slice_off;
    l0_.launch(k_argmax_s1_, (uint32_t)num_lm_wg_, (uint32_t)slice_cnt, 1, 256, 1, 1,
               logits_dst, wg_v, wg_i, cfg_.vocab_size, num_lm_wg_);
    l0_.launch(k_argmax_s2_, (uint32_t)slice_cnt, 1, 1, 256, 1, 1,
               wg_v, wg_i, out_t, num_lm_wg_);
}

void LlamaDenseEngine::record_m1_graphs() {
    for (int b = 0; b < 6; ++b) {
        auto cl = l0_.begin_record();
        l0_.h2d(d_tok_ids_,   h_graph_tok_, sizeof(int));
        l0_.h2d(d_positions_, h_graph_pos_, sizeof(int));
        enqueue_step_body(1, num_splits_for_bucket(b), true, d_logits_, 0);
        l0_.d2h(h_graph_out_, d_out_tok_, sizeof(int));
        l0_.end_record(cl);
        graph_m1_[b] = cl;
    }
}

void LlamaDenseEngine::forward_batch(const int* tok_ids, const int* positions, int M,
                                     int* out_next_tokens, bool compute_lm_head,
                                     float* dump_last_logits) {
    prefill_slot(0, tok_ids, positions, M, out_next_tokens, compute_lm_head, dump_last_logits);
}

void LlamaDenseEngine::prefill_slot(int slot, const int* tok_ids, const int* positions, int M,
                                    int* out_next_tokens, bool compute_lm_head,
                                    float* dump_last_logits) {
    eval_prefill_rows_ = 0;
    if (slot < 0 || slot >= num_slots_) {
        throw std::runtime_error("LlamaDenseEngine::prefill_slot slot out of range");
    }
    if (M < 1 || M > max_batch_) {
        throw std::runtime_error("LlamaDenseEngine::prefill_slot M out of range [1.." + std::to_string(max_batch_) + "]");
    }
    for (int i = 0; i < M; ++i) {
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("Token ID out of range [0, vocab_size)");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("Position out of range [0, max_seq)");
        }
        if (i > 0 && positions[i] != positions[i - 1] + 1) {
            throw std::runtime_error("Positions in forward_batch must be contiguous and increasing");
        }
    }

    if (slot == 0 && use_graph_replay_ && M == 1 && compute_lm_head) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        int p = positions[0];
        int b = split_bucket_for_pos(p);
        h_graph_tok_[0] = tok_ids[0];
        h_graph_pos_[0] = p;
        l0_.execute_recorded(graph_m1_[b]);
        if (out_next_tokens) out_next_tokens[0] = h_graph_out_[0];
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits, d_logits_, (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }
    if (slot == 0 && use_graph_replay_ && M >= 2 && M <= max_decode_batch_ && compute_lm_head) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        int b = split_bucket_for_pos(positions[M - 1]);
        ze_command_list_handle_t cl = get_or_record_verify_graph(M, b);
        for (int i = 0; i < M; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        l0_.execute_recorded(cl);
        if (out_next_tokens) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_graph_out_[i];
        }
        if (dump_last_logits != nullptr) {
            l0_.d2h(dump_last_logits,
                    static_cast<float*>(d_logits_) + (size_t)(M - 1) * cfg_.vocab_size,
                    (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    int max_pos = positions[M - 1];
    int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < M; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i];
    }

    l0_.h2d(d_tok_ids_,   ht, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)M * sizeof(int));

    int num_splits = num_splits_for_bucket(split_bucket_for_pos(max_pos));
    int lm_M = (M <= max_decode_batch_) ? M : 1;
    void* logits_ptr = compute_lm_head ? d_logits_ : nullptr;

    imm_dirty_ = true;
    const bool ts_prof = l0_.ts_enabled_ && (M > max_decode_batch_);
    auto t_ts0 = std::chrono::steady_clock::now();
    if (ts_prof) l0_.ts_begin();
    enqueue_step_body(M, num_splits, compute_lm_head, logits_ptr, slot);
    if (ts_prof) {
        l0_.sync();
        imm_dirty_ = false;
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ts0).count();
        char tag[64];
        std::snprintf(tag, sizeof(tag), "llama M=%d pos0=%d", M, positions[0]);
        l0_.ts_dump(tag, wms);
    }

    if (!compute_lm_head) {
        eval_prefill_rows_ = M;
        return;
    }

    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)lm_M * sizeof(int));
    if (dump_last_logits != nullptr) {
        l0_.d2h(dump_last_logits,
                static_cast<float*>(d_logits_) + (size_t)(lm_M - 1) * cfg_.vocab_size,
                (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    if (out_next_tokens) {
        if (M <= max_decode_batch_) {
            for (int i = 0; i < M; ++i) out_next_tokens[i] = h_out_tok_[i];
        } else {
            out_next_tokens[M - 1] = h_out_tok_[0];
        }
    }
}

void LlamaDenseEngine::copy_kv_prefix(int src_slot, int dst_slot, int n_tokens) {
    if (src_slot < 0 || src_slot >= num_slots_ || dst_slot < 0 || dst_slot >= num_slots_) {
        throw std::runtime_error("LlamaDenseEngine::copy_kv_prefix slot out of range");
    }
    if (n_tokens < 0 || n_tokens > max_seq_) {
        throw std::runtime_error("LlamaDenseEngine::copy_kv_prefix n_tokens out of range");
    }
    if (n_tokens == 0 || src_slot == dst_slot) return;
    if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
    const size_t rows = (size_t)n_tokens * (size_t)cfg_.num_kv_heads;
    const size_t data_bytes = rows * (size_t)cfg_.head_dim * (kv_int8_ ? sizeof(int8_t) : sizeof(uint16_t));
    const size_t scale_bytes = kv_int8_ ? rows * sizeof(float) : 0;
    for (const auto& lw : layers_) {
        l0_.d2d(k_cache_ptr(lw, dst_slot), k_cache_ptr(lw, src_slot), data_bytes);
        l0_.d2d(v_cache_ptr(lw, dst_slot), v_cache_ptr(lw, src_slot), data_bytes);
        if (kv_int8_) {
            l0_.d2d(k_scale_ptr(lw, dst_slot), k_scale_ptr(lw, src_slot), scale_bytes);
            l0_.d2d(v_scale_ptr(lw, dst_slot), v_scale_ptr(lw, src_slot), scale_bytes);
        }
    }
    l0_.sync();
}

ze_command_list_handle_t LlamaDenseEngine::get_or_record_slots_graph(int C, int bucket) {
    const int key = (C << 4) | bucket;
    auto it = graph_slots_.find(key);
    if (it != graph_slots_.end()) return it->second;

    std::vector<int> canon_slots((size_t)C);
    std::iota(canon_slots.begin(), canon_slots.end(), 0);
    const int num_splits = num_splits_for_bucket(bucket);

    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, (size_t)C * sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, (size_t)C * sizeof(int));
    if (cfg_.is_exl3) {
        // Single 32-layer weight pass for all C <= 32 slots (M=1..16 uses dense_dec, M=17..32 uses exact FP16 XMX)!
        enqueue_slots_slice(0, C, canon_slots.data(), num_splits);
    } else {
        for (int off = 0; off < C; off += 16) {
            const int cnt = std::min(16, C - off);
            enqueue_slots_slice(off, cnt, canon_slots.data(), num_splits);
        }
    }
    l0_.d2h(h_graph_out_, d_out_tok_, (size_t)C * sizeof(int));
    l0_.end_record(cl);
    graph_slots_.emplace(key, cl);
    return cl;
}

void LlamaDenseEngine::decode_slots(int num_active, const int* slot_ids, const int* tok_ids,
                                    const int* positions, int* out_next_tokens,
                                    float* dump_all_logits) {
    if (num_active < 1 || num_active > 32 || num_active > num_slots_) {
        throw std::runtime_error("LlamaDenseEngine::decode_slots num_active out of range");
    }
    bool canonical = true;
    int max_pos = 0;
    for (int i = 0; i < num_active; ++i) {
        if (slot_ids[i] < 0 || slot_ids[i] >= num_slots_) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots invalid slot_id");
        }
        if (tok_ids[i] < 0 || tok_ids[i] >= cfg_.vocab_size) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots token ID out of range");
        }
        if (positions[i] < 0 || positions[i] >= max_seq_) {
            throw std::runtime_error("LlamaDenseEngine::decode_slots position out of range");
        }
        if (slot_ids[i] != i) canonical = false;
        if (positions[i] > max_pos) max_pos = positions[i];
    }

    const int bucket = split_bucket_for_pos(max_pos);
    if (use_graph_replay_ && canonical) {
        if (imm_dirty_) { l0_.sync(); imm_dirty_ = false; }
        ze_command_list_handle_t cl = (num_active == 1) ? graph_m1_[bucket]
                                                        : get_or_record_slots_graph(num_active, bucket);
        for (int i = 0; i < num_active; ++i) {
            h_graph_tok_[i] = tok_ids[i];
            h_graph_pos_[i] = positions[i];
        }
        l0_.execute_recorded(cl);
        if (out_next_tokens) {
            for (int i = 0; i < num_active; ++i) out_next_tokens[i] = h_graph_out_[i];
        }
        if (dump_all_logits != nullptr) {
            l0_.d2h(dump_all_logits, d_logits_, (size_t)num_active * (size_t)cfg_.vocab_size * sizeof(float));
            l0_.sync();
        }
        return;
    }

    int rslot = (host_ring_idx_++ & 255) * max_batch_;
    if (host_ring_idx_ % 256 == 0) l0_.sync();
    int* ht = h_tok_ids_ + rslot;
    int* hp = h_positions_ + rslot;
    for (int i = 0; i < num_active; ++i) {
        ht[i] = tok_ids[i];
        hp[i] = positions[i];
    }
    l0_.h2d(d_tok_ids_,   ht, (size_t)num_active * sizeof(int));
    l0_.h2d(d_positions_, hp, (size_t)num_active * sizeof(int));

    const int num_splits = num_splits_for_bucket(bucket);
    if (cfg_.is_exl3) {
        enqueue_slots_slice(0, num_active, slot_ids, num_splits);
    } else {
        for (int off = 0; off < num_active; off += 16) {
            const int cnt = std::min(16, num_active - off);
            enqueue_slots_slice(off, cnt, slot_ids, num_splits);
        }
    }
    l0_.d2h(h_out_tok_, d_out_tok_, (size_t)num_active * sizeof(int));
    if (dump_all_logits != nullptr) {
        l0_.d2h(dump_all_logits, d_logits_, (size_t)num_active * (size_t)cfg_.vocab_size * sizeof(float));
    }
    l0_.sync();
    imm_dirty_ = false;
    if (out_next_tokens) {
        for (int i = 0; i < num_active; ++i) out_next_tokens[i] = h_out_tok_[i];
    }
}

ze_command_list_handle_t LlamaDenseEngine::get_or_record_verify_graph(int M, int bucket) {
    if (graph_verify_[M][bucket] != nullptr) return graph_verify_[M][bucket];
    auto cl = l0_.begin_record();
    l0_.h2d(d_tok_ids_,   h_graph_tok_, (size_t)M * sizeof(int));
    l0_.h2d(d_positions_, h_graph_pos_, (size_t)M * sizeof(int));
    enqueue_step_body(M, num_splits_for_bucket(bucket), true, d_logits_, 0);
    l0_.d2h(h_graph_out_, d_out_tok_, (size_t)M * sizeof(int));
    l0_.end_record(cl);
    graph_verify_[M][bucket] = cl;
    return cl;
}

void LlamaDenseEngine::read_topk_logits(int rows, int K, float* out_val, int* out_idx) {
    if (rows < 1 || rows > max_logits_rows_ || K < 1 || K > 64) {
        throw std::runtime_error("Llama read_topk_logits invalid rows/K");
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-K supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    const int num_wg = 128;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)rows, 1, 256, 1, 1,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
    int n_cand = num_wg * K;
    l0_.launch(k_topk_s2_, 1, (uint32_t)rows, 1, 256, 1, 1,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               n_cand, K, cfg_.vocab_size);
    l0_.d2h(out_val, d_topk_val_, (size_t)rows * K * sizeof(float));
    l0_.d2h(out_idx, d_topk_idx_, (size_t)rows * K * sizeof(int));
    l0_.sync();
}

void LlamaDenseEngine::read_top64_and_mass_batch(int rows, float temperature, GpuTop64Mass* out) {
    if (rows < 1 || rows > max_logits_rows_) {
        throw std::runtime_error("Llama read_top64_and_mass_batch invalid rows");
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-64 supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    constexpr int K = GpuTop64Mass::K;
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, (uint32_t)rows, 1u, 256u, 1u, 1u,
               d_logits_, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
    l0_.launch(k_topk_s2_, 1u, (uint32_t)rows, 1u, 256u, 1u, 1u,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               num_wg * K, K, cfg_.vocab_size);
    for (int r = 0; r < rows; ++r) {
        void* logits_row = static_cast<float*>(d_logits_) + (size_t)r * (size_t)cfg_.vocab_size;
        void* top_row    = static_cast<float*>(d_topk_val_) + (size_t)r * K;
        void* mpart_row  = static_cast<float*>(d_mass_part_) + (size_t)r * (size_t)(2 * num_wg);
        void* mass_row   = static_cast<float*>(d_mass_) + (size_t)r * 2;
        l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
                   logits_row, top_row, mpart_row, cfg_.vocab_size, temperature);
        l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
                   mpart_row, mass_row, num_wg);
    }
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)rows * K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)rows * K * sizeof(int));
    l0_.d2h(h_mass_,     d_mass_,     (size_t)rows * 2 * sizeof(float));
    l0_.sync();
    for (int r = 0; r < rows; ++r) {
        std::memcpy(out[r].val, h_topk_val_ + (size_t)r * K, K * sizeof(float));
        std::memcpy(out[r].idx, h_topk_idx_ + (size_t)r * K, K * sizeof(int));
        out[r].mass        = h_mass_[(size_t)r * 2 + 0];
        out[r].row_has_nan = h_mass_[(size_t)r * 2 + 1] != 0.0f;
    }
}

void LlamaDenseEngine::read_top64_and_mass_row(int row, float temperature, GpuTop64Mass& out) {
    if (row < 0 || row >= max_logits_rows_) {
        throw std::runtime_error("Llama read_top64_and_mass_row invalid row");
    }
    if (row == 0) {
        read_top64_and_mass_batch(1, temperature, &out);
        return;
    }
    if (cfg_.vocab_size > 128 * 256 * 12) {
        throw std::runtime_error("GPU top-64 supports vocab_size <= 393216 (got " + std::to_string(cfg_.vocab_size) + ")");
    }
    constexpr int K = GpuTop64Mass::K;
    constexpr int num_wg = GpuTop64Mass::kMassWorkGroups;
    void* logits_row = static_cast<float*>(d_logits_) + (size_t)row * (size_t)cfg_.vocab_size;
    l0_.launch(k_topk_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
               logits_row, d_topk_part_val_, d_topk_part_idx_, cfg_.vocab_size, K, num_wg);
    l0_.launch(k_topk_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
               d_topk_part_val_, d_topk_part_idx_, d_topk_val_, d_topk_idx_,
               num_wg * K, K, cfg_.vocab_size);
    l0_.launch(k_mass_s1_, (uint32_t)num_wg, 1u, 1u, 256u, 1u, 1u,
               logits_row, d_topk_val_, d_mass_part_, cfg_.vocab_size, temperature);
    l0_.launch(k_mass_s2_, 1u, 1u, 1u, 256u, 1u, 1u,
               d_mass_part_, d_mass_, num_wg);
    l0_.d2h(h_topk_val_, d_topk_val_, (size_t)K * sizeof(float));
    l0_.d2h(h_topk_idx_, d_topk_idx_, (size_t)K * sizeof(int));
    l0_.d2h(h_mass_,     d_mass_,     2 * sizeof(float));
    l0_.sync();
    std::memcpy(out.val, h_topk_val_, K * sizeof(float));
    std::memcpy(out.idx, h_topk_idx_, K * sizeof(int));
    out.mass = h_mass_[0];
    out.row_has_nan = h_mass_[1] != 0.0f;
}

void LlamaDenseEngine::read_top64_and_mass(float temperature, GpuTop64Mass& out) {
    read_top64_and_mass_batch(1, temperature, &out);
}

void LlamaDenseEngine::read_prefill_logits_rows(int row0, int rows, float* dst) {
    if (row0 < 0 || rows < 1 || row0 + rows > eval_prefill_rows_) {
        throw std::runtime_error("Fail-closed: prefill logits row range is outside the latest compute_lm_head=false forward");
    }
    if (rows > max_logits_rows_) {
        throw std::runtime_error("Fail-closed: prefill logits row slice exceeds the decode-sized logits buffer");
    }
    const int H = cfg_.hidden_size;
    void* hid = static_cast<uint16_t*>(d_hidden_) + (size_t)row0 * (size_t)H;
    l0_.launch(k_rmsnorm_, (uint32_t)rows, 1, 1, 256, 1, 1,
               hid, final_norm_, d_norm_, H, cfg_.rms_norm_eps);
    launch_lm_head(d_norm_, d_logits_, rows);
    l0_.d2h(dst, d_logits_, (size_t)rows * (size_t)cfg_.vocab_size * sizeof(float));
    l0_.sync();
    imm_dirty_ = false;
}

} // namespace xe2
