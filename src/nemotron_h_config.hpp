// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// NemotronH (`model_type` "nemotron_h", NemotronHForCausalLM) config parsing with fail-closed validation.
// Stage 1 of NemotronH support: no engine, no kernels. The parser accepts exactly the field set and values of the
// published hybrid Mamba-2 / MoE / GQA checkpoints and rejects anything that would change the math it does not
// implement. Every key in config.json must be known: a new key may carry new semantics, so it is rejected by name.
//
// Field semantics follow the public model code:
//   https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/modeling_nemotron_h.py
//   https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron_h/modeling_nemotron_h.py
//   https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron_h/configuration_nemotron_h.py
// - Mamba-2 inner width is mamba_num_heads * mamba_head_dim; `expand` is not read by the forward pass.
// - Attention applies no rotary embedding in either file, so rope_theta / partial_rotary_factor have no effect.
// - time_step_limit defaults to (0, inf); time_step_min/max/floor only initialize dt_bias.
// - Neither file implements the MTP layer (upstream drops `mtp.*` keys on load), so MTP is parsed, not trusted.
#include "hadamard_signs.hpp"
#include "json_mini.hpp"
#include "sha256.hpp"

#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

enum class NemotronHLayer : uint8_t { Mamba, Moe, Attention };

enum class NemotronHQuant : uint8_t {
    None,        // unquantized checkpoint (BF16 weights)
    GptqW4Sym,   // GPTQ 4-bit, symmetric, desc_act false, one group size for every quantized linear (repack source)
    GptqSym4G64,   // xe-serve gptq_sym4_g64: GPTQ codes repacked to the XeBit4 nibble order, BF16 scale per 64,
                   // zero point 8, routed experts stacked [E, ...] (docs/QUANTIZING-MODELS.md 1.5)
    Nvfp4ModelOpt, // nvfp4_modelopt: the unmodified ModelOpt MIXED_PRECISION release. NVFP4 W4A16 g16 routed and
                   // shared experts and lm_head, FP8 Mamba in/out_proj, BF16 attention (docs/QUANTIZING-MODELS.md 1.6)
    XeBit4Mixed,   // xe-serve xebit4_mixed: routed experts XeBit4 (Hadamard-128, G16, stacked, down_proj input padded to
                   // routed_down_k_pad), every other linear int8_had128 (docs/QUANTIZING-MODELS.md 1.7)
    Exl3Mul1       // unmodified exllamav3 EXL3 checkpoint, mul1 codebook: every linear (lm_head included) stored as a
                   // trellis + suh/svh, padded to multiples of 128 (src/nemotron_h_exl3.hpp); per-tensor bitrates live
                   // in quantization_config.json and are attached by nemotron_h_attach_exl3
};

inline const char* quant_name(NemotronHQuant q) {
    switch (q) {
    case NemotronHQuant::None: return "none";
    case NemotronHQuant::GptqW4Sym: return "gptq_w4_sym";
    case NemotronHQuant::GptqSym4G64: return "gptq_sym4_g64";
    case NemotronHQuant::Nvfp4ModelOpt: return "nvfp4_modelopt";
    case NemotronHQuant::XeBit4Mixed: return "xebit4_mixed";
    case NemotronHQuant::Exl3Mul1: return "exl3_mul1";
    }
    return "?";
}

struct NemotronHConfig {
    int hidden_size = 0;
    int num_layers = 0;
    int vocab_size = 0;
    float norm_eps = 0.0f;  // layer_norm_epsilon == norm_eps (both keys are required and must agree)

    // Mamba-2 mixer
    int mamba_num_heads = 0;
    int mamba_head_dim = 0;
    int mamba_n_groups = 0;
    int ssm_state_size = 0;
    int conv_kernel = 0;
    int chunk_size = 0;
    float time_step_limit_min = 0.0f;  // dt clamp after softplus; (0, +inf) means no clamp
    float time_step_limit_max = 0.0f;

    // GQA attention
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;

    // MoE
    int n_routed_experts = 0;
    int top_k = 0;
    int moe_intermediate_size = 0;
    int shared_intermediate_size = 0;
    float routed_scaling_factor = 1.0f;
    bool norm_topk_prob = true;

    int num_mtp_layers = 0;  // 0 or 1 (num_nextn_predict_layers); MTP tensors may still be absent from a checkpoint
    std::vector<NemotronHLayer> layers;

    NemotronHQuant quant = NemotronHQuant::None;
    int quant_group_size = 0;  // quantization group along K (64 for GptqSym4G64, 16 for Nvfp4ModelOpt and XeBit4Mixed)
    int routed_down_k_pad = 0;  // XeBit4Mixed / Exl3Mul1: stored routed down_proj input width (moe_intermediate_size
                                // rounded up to 128)
    std::map<int, std::string> hadamard_sign_sha256;  // XeBit4Mixed: K -> SHA-256 of the int8 sign vector
    std::map<std::string, int> exl3_bits2;  // Exl3Mul1: module name -> 2 * bits_per_weight (nemotron_h_attach_exl3)

    int mamba_inner() const { return mamba_num_heads * mamba_head_dim; }
    int mamba_conv_dim() const { return mamba_inner() + 2 * mamba_n_groups * ssm_state_size; }
    int mamba_in_proj_n() const { return mamba_inner() + mamba_conv_dim() + mamba_num_heads; }  // [z | xBC | dt]
    int q_dim() const { return num_heads * head_dim; }
    int kv_dim() const { return num_kv_heads * head_dim; }
    int count(NemotronHLayer t) const {
        int n = 0;
        for (NemotronHLayer l : layers) n += (l == t);
        return n;
    }
};

namespace nemotron_h_detail {

[[noreturn]] inline void fail(const std::string& why) {
    throw std::runtime_error("NemotronH config: " + why + " (fail-closed)");
}

inline const JsonVal& req(const JsonVal& c, const char* k) {
    if (!c.has(k)) fail(std::string("missing field '") + k + "'");
    return c.at(k);
}

inline int req_int(const JsonVal& c, const char* k) {
    const JsonVal& v = req(c, k);
    if (v.type != JsonVal::Number || !v.is_int) fail(std::string("field '") + k + "' must be an integer");
    if (v.i64 <= 0 || v.i64 > (int64_t)1 << 30) fail(std::string("field '") + k + "' out of range");
    return (int)v.i64;
}

inline double req_num(const JsonVal& c, const char* k) {
    const JsonVal& v = req(c, k);
    if (v.type != JsonVal::Number) fail(std::string("field '") + k + "' must be a number");
    return v.num;
}

inline bool req_bool(const JsonVal& c, const char* k) {
    const JsonVal& v = req(c, k);
    if (v.type != JsonVal::Bool) fail(std::string("field '") + k + "' must be a bool");
    return v.b;
}

inline const std::string& req_str(const JsonVal& c, const char* k) {
    const JsonVal& v = req(c, k);
    if (v.type != JsonVal::String) fail(std::string("field '") + k + "' must be a string");
    return v.str;
}

// An optional key that, when present, must hold exactly `want` (bool).
inline void opt_bool_eq(const JsonVal& c, const char* k, bool want) {
    if (!c.has(k)) return;
    if (req_bool(c, k) != want) {
        fail(std::string("field '") + k + "' must be " + (want ? "true" : "false") + " (other values change the math)");
    }
}

// An optional key that, when present, must be null.
inline void opt_null(const JsonVal& c, const char* k) {
    if (c.has(k) && c.at(k).type != JsonVal::Null) fail(std::string("field '") + k + "' must be null (unsupported feature)");
}

inline NemotronHLayer layer_of(const std::string& s) {
    if (s == "mamba") return NemotronHLayer::Mamba;
    if (s == "moe") return NemotronHLayer::Moe;
    if (s == "attention") return NemotronHLayer::Attention;
    fail("unsupported layer block type '" + s + "' (dense 'mlp' layers are not implemented)");
}

// hybrid_override_pattern letters (older configs): M = mamba, E = moe, * = attention, - = dense mlp.
inline NemotronHLayer layer_of_pattern(char ch) {
    if (ch == 'M') return NemotronHLayer::Mamba;
    if (ch == 'E') return NemotronHLayer::Moe;
    if (ch == '*') return NemotronHLayer::Attention;
    fail(std::string("unsupported hybrid_override_pattern letter '") + ch + "'");
}

// Keys that are read and validated below, or that only matter for training / initialization / host scheduling.
inline const std::set<std::string>& known_keys() {
    static const std::set<std::string> k = {
        // validated
        "architectures", "model_type", "hidden_size", "num_hidden_layers", "vocab_size", "layer_norm_epsilon",
        "norm_eps", "layers_block_type", "hybrid_override_pattern", "mamba_num_heads", "mamba_head_dim", "n_groups",
        "ssm_state_size", "conv_kernel", "chunk_size", "mamba_hidden_act", "mamba_proj_bias", "use_bias",
        "use_conv_bias", "mamba_ssm_cache_dtype", "time_step_limit", "num_attention_heads", "num_key_value_heads",
        "head_dim", "attention_bias", "sliding_window", "rope_scaling", "rope_parameters", "n_routed_experts",
        "num_experts_per_tok", "moe_intermediate_size", "moe_shared_expert_intermediate_size", "n_shared_experts",
        "routed_scaling_factor", "norm_topk_prob", "n_group", "topk_group", "mlp_hidden_act", "mlp_bias",
        "moe_latent_size", "num_nextn_predict_layers", "mtp_layers_block_type", "residual_in_fp32",
        "tie_word_embeddings", "quantization_config", "dtype", "torch_dtype", "intermediate_size",
        // no effect on the forward pass: training, init, generation defaults, host scheduling hints
        "attention_dropout", "hidden_dropout", "initializer_range", "rescale_prenorm_residual", "time_step_floor",
        "time_step_max", "time_step_min", "expand", "use_cache", "use_mamba_kernels", "num_logits_to_keep",
        "moe_shared_expert_overlap", "bos_token_id", "eos_token_id", "pad_token_id", "max_position_embeddings",
        "transformers_version", "auto_map", "rope_theta", "partial_rotary_factor",
    };
    return k;
}

// gptq_sym4_g64 declares every property of the layout; each key is required with exactly one value, so a checkpoint
// written under a different contract (another group size, nibble order, scale dtype or unstacked experts) is refused
// by name instead of being decoded wrongly.
inline void parse_quant_gptq_sym4_g64(const JsonVal& q, NemotronHConfig& c) {
    static const std::set<std::string> keys = {"quant_method", "bits", "group_size", "sym", "zero_point", "scale_dtype",
                                                "nibble_order", "experts_stacked", "modules_to_not_convert"};
    for (const auto& kv : q.obj) {
        if (!keys.count(kv.first)) fail("unknown gptq_sym4_g64 quantization_config field '" + kv.first + "'");
    }
    for (const auto& k : keys) {
        if (!q.has(k)) fail("gptq_sym4_g64 quantization_config is missing '" + k + "'");
    }
    if (req_int(q, "bits") != 4) fail("gptq_sym4_g64 bits must be 4");
    if (req_int(q, "group_size") != 64) fail("gptq_sym4_g64 group_size must be 64");
    if (!req_bool(q, "sym")) fail("gptq_sym4_g64 sym must be true");
    if (req_int(q, "zero_point") != 8) fail("gptq_sym4_g64 zero_point must be 8");
    if (req_str(q, "scale_dtype") != "bfloat16") fail("gptq_sym4_g64 scale_dtype must be 'bfloat16'");
    if (req_str(q, "nibble_order") != "xe2_dpas_interleaved") {
        fail("gptq_sym4_g64 nibble_order must be 'xe2_dpas_interleaved'");
    }
    if (!req_bool(q, "experts_stacked")) fail("gptq_sym4_g64 experts_stacked must be true");
    const JsonVal& m = q.at("modules_to_not_convert");
    std::set<std::string> got;
    if (m.type != JsonVal::Array) fail("modules_to_not_convert must be an array");
    for (const auto& e : m.arr) {
        if (e.type != JsonVal::String) fail("modules_to_not_convert entries must be strings");
        got.insert(e.str);
    }
    if (got != std::set<std::string>{"backbone.embeddings", "lm_head"} || m.arr.size() != 2) {
        fail("modules_to_not_convert must be exactly [backbone.embeddings, lm_head]");
    }
    c.quant_group_size = 64;
    c.quant = NemotronHQuant::GptqSym4G64;
}

// xebit4_mixed fixes the whole recipe by format_version: one format per module role, the rotation, the group size and
// the solver. Each key is required with exactly one value; the K-dependent parts (pad width, sign hashes) are checked
// against the geometry after the whole config is parsed.
inline void parse_quant_xebit4_mixed(const JsonVal& q, NemotronHConfig& c) {
    static const std::set<std::string> keys = {"quant_method", "format_version", "group_size", "had_block", "had_seed",
                                                "routed_down_k_pad", "experts_stacked", "solver", "module_formats",
                                                "hadamard_sign_sha256", "modules_to_not_convert"};
    for (const auto& kv : q.obj) {
        if (!keys.count(kv.first)) fail("unknown xebit4_mixed quantization_config field '" + kv.first + "'");
    }
    for (const auto& k : keys) {
        if (!q.has(k)) fail("xebit4_mixed quantization_config is missing '" + k + "'");
    }
    if (req_str(q, "format_version") != "xebit_nemotron_h/1") fail("xebit4_mixed format_version must be 'xebit_nemotron_h/1'");
    if (req_int(q, "group_size") != 16) fail("xebit4_mixed group_size must be 16");
    if (req_int(q, "had_block") != 128) fail("xebit4_mixed had_block must be 128");
    if (req_int(q, "had_seed") != 101) fail("xebit4_mixed had_seed must be 101");
    if (!req_bool(q, "experts_stacked")) fail("xebit4_mixed experts_stacked must be true");
    if (req_str(q, "solver") != "rtn") fail("xebit4_mixed solver must be 'rtn'");
    static const std::map<std::string, std::string> formats = {
        {"experts.up_proj", "xebit4_had128"}, {"experts.down_proj", "xebit4_had128"},
        {"shared_experts.up_proj", "int8_had128"}, {"shared_experts.down_proj", "int8_had128"},
        {"mamba.in_proj", "int8_had128"}, {"mamba.out_proj", "int8_had128"},
        {"attention.q_proj", "int8_had128"}, {"attention.k_proj", "int8_had128"},
        {"attention.v_proj", "int8_had128"}, {"attention.o_proj", "int8_had128"}};
    const JsonVal& mf = q.at("module_formats");
    if (mf.type != JsonVal::Object) fail("xebit4_mixed module_formats must be an object");
    std::map<std::string, std::string> got;
    for (const auto& kv : mf.obj) {
        if (kv.second.type != JsonVal::String) fail("xebit4_mixed module_formats values must be strings");
        got[kv.first] = kv.second.str;
    }
    if (got != formats) fail("xebit4_mixed module_formats must be exactly the xebit_nemotron_h/1 recipe");
    const JsonVal& m = q.at("modules_to_not_convert");
    std::set<std::string> nc;
    if (m.type != JsonVal::Array) fail("modules_to_not_convert must be an array");
    for (const auto& e : m.arr) {
        if (e.type != JsonVal::String) fail("modules_to_not_convert entries must be strings");
        nc.insert(e.str);
    }
    if (nc != std::set<std::string>{"backbone.embeddings", "lm_head"} || m.arr.size() != 2) {
        fail("modules_to_not_convert must be exactly [backbone.embeddings, lm_head]");
    }
    const JsonVal& hs = q.at("hadamard_sign_sha256");
    if (hs.type != JsonVal::Object) fail("xebit4_mixed hadamard_sign_sha256 must be an object");
    for (const auto& kv : hs.obj) {
        int k = 0;
        try { k = std::stoi(kv.first); } catch (const std::exception&) { k = 0; }
        if (k <= 0 || std::to_string(k) != kv.first) fail("hadamard_sign_sha256 key '" + kv.first + "' is not a width");
        if (kv.second.type != JsonVal::String) fail("hadamard_sign_sha256 values must be strings");
        c.hadamard_sign_sha256[k] = kv.second.str;
    }
    c.routed_down_k_pad = req_int(q, "routed_down_k_pad");
    c.quant_group_size = 16;
    c.quant = NemotronHQuant::XeBit4Mixed;
}

// Canonical text of a small JSON value (object keys sorted by std::map, integers only), for exact-match checks.
inline std::string canon(const JsonVal& v) {
    switch (v.type) {
    case JsonVal::Null: return "null";
    case JsonVal::Bool: return v.b ? "true" : "false";
    case JsonVal::Number:
        if (!v.is_int) fail("unexpected non-integer number in quantization_config");
        return std::to_string(v.i64);
    case JsonVal::String: return "\"" + v.str + "\"";
    case JsonVal::Array: {
        std::string o = "[";
        for (size_t i = 0; i < v.arr.size(); ++i) o += (i ? "," : "") + canon(v.arr[i]);
        return o + "]";
    }
    case JsonVal::Object: {
        std::string o = "{";
        bool first = true;
        for (const auto& kv : v.obj) {
            o += (first ? "\"" : ",\"") + kv.first + "\":" + canon(kv.second);
            first = false;
        }
        return o + "}";
    }
    }
    return "";
}

inline std::set<std::string> str_set(const JsonVal& a, const std::string& what) {
    if (a.type != JsonVal::Array) fail(what + " must be an array");
    std::set<std::string> s;
    for (const auto& e : a.arr) {
        if (e.type != JsonVal::String) fail(what + " entries must be strings");
        if (!s.insert(e.str).second) fail(what + " lists '" + e.str + "' twice");
    }
    return s;
}

// nvfp4_modelopt: the ModelOpt MIXED_PRECISION declaration of the official NVFP4 release. Every module list is
// recomputed from the layer schedule and must match exactly, so a checkpoint that quantizes one more or one fewer
// module (or the same module in another format) is refused by name. Group names in config_groups are free; a group
// is identified by its weight format.
inline void parse_quant_nvfp4_modelopt(const JsonVal& q, NemotronHConfig& c) {
    static const std::set<std::string> keys = {"quant_method", "quant_algo",       "producer", "kv_cache_scheme",
                                                "ignore",       "quantized_layers", "config_groups"};
    for (const auto& kv : q.obj) {
        if (!keys.count(kv.first)) fail("unknown modelopt quantization_config field '" + kv.first + "'");
    }
    for (const auto& k : keys) {
        if (!q.has(k)) fail("modelopt quantization_config is missing '" + k + "'");
    }
    if (req_str(q, "quant_algo") != "MIXED_PRECISION") fail("modelopt quant_algo must be 'MIXED_PRECISION'");
    const JsonVal& prod = q.at("producer");
    if (prod.type != JsonVal::Object || prod.obj.size() != 2 || req_str(prod, "name") != "modelopt") {
        fail("modelopt producer must be {name: 'modelopt', version}");
    }
    (void)req_str(prod, "version");
    if (canon(q.at("kv_cache_scheme")) != R"({"dynamic":false,"num_bits":8,"type":"float"})") {
        fail("modelopt kv_cache_scheme must be static 8-bit float");
    }

    std::set<std::string> fp8, nvfp4, ignore = {"backbone.embeddings"};
    for (int l = 0; l < c.num_layers; ++l) {
        const std::string m = "backbone.layers." + std::to_string(l) + ".mixer.";
        switch (c.layers[(size_t)l]) {
        case NemotronHLayer::Mamba:
            fp8.insert({m + "in_proj", m + "out_proj"});
            ignore.insert(m + "conv1d");
            break;
        case NemotronHLayer::Attention:
            ignore.insert({m + "q_proj", m + "k_proj", m + "v_proj", m + "o_proj"});
            break;
        case NemotronHLayer::Moe:
            ignore.insert(m + "gate");
            nvfp4.insert({m + "shared_experts.up_proj", m + "shared_experts.down_proj"});
            for (int e = 0; e < c.n_routed_experts; ++e) {
                nvfp4.insert({m + "experts." + std::to_string(e) + ".up_proj", m + "experts." + std::to_string(e) + ".down_proj"});
            }
            break;
        }
    }
    nvfp4.insert("lm_head");
    if (c.num_mtp_layers == 1) ignore.insert("mtp*");

    static const std::string kFp8 = R"({"quant_algo":"FP8"})";
    static const std::string kNvfp4 = R"({"group_size":16,"quant_algo":"W4A16_NVFP4"})";
    const JsonVal& ql = q.at("quantized_layers");
    if (ql.type != JsonVal::Object) fail("modelopt quantized_layers must be an object");
    for (const auto& kv : ql.obj) {
        const std::string want = fp8.count(kv.first) ? kFp8 : nvfp4.count(kv.first) ? kNvfp4 : "";
        if (want.empty()) fail("modelopt quantized_layers lists unexpected module '" + kv.first + "'");
        if (canon(kv.second) != want) fail("modelopt module '" + kv.first + "' must be " + want);
    }
    if (ql.obj.size() != fp8.size() + nvfp4.size()) {
        for (const auto* set : {&fp8, &nvfp4}) {
            for (const auto& m : *set) {
                if (!ql.has(m)) fail("modelopt quantized_layers is missing '" + m + "'");
            }
        }
    }

    const JsonVal& groups = q.at("config_groups");
    if (groups.type != JsonVal::Object || groups.obj.size() != 2) fail("modelopt config_groups must hold exactly 2 groups");
    static const std::string kW8 = R"({"dynamic":false,"num_bits":8,"type":"float"})";
    static const std::string kW4 = R"({"dynamic":false,"group_size":16,"num_bits":4,"type":"float"})";
    bool seen_fp8 = false, seen_nvfp4 = false;
    for (const auto& kv : groups.obj) {
        const JsonVal& g = kv.second;
        const std::string gn = "modelopt config group '" + kv.first + "'";
        if (g.type != JsonVal::Object) fail(gn + " must be an object");
        for (const auto& f : g.obj) {
            if (f.first != "weights" && f.first != "input_activations" && f.first != "targets") {
                fail(gn + " has unknown field '" + f.first + "'");
            }
        }
        const std::string w = canon(req(g, "weights"));
        const std::set<std::string> t = str_set(req(g, "targets"), gn + " targets");
        if (w == kW8 && !seen_fp8) {
            if (!g.has("input_activations") || canon(g.at("input_activations")) != kW8) {
                fail(gn + ": FP8 group needs static 8-bit float input_activations");
            }
            if (t != fp8) fail(gn + ": FP8 targets must be exactly the Mamba in_proj/out_proj modules");
            seen_fp8 = true;
        } else if (w == kW4 && !seen_nvfp4) {
            if (g.has("input_activations")) fail(gn + ": NVFP4 group must be weight-only (W4A16)");
            if (t != nvfp4) fail(gn + ": NVFP4 targets must be exactly the routed/shared experts and lm_head");
            seen_nvfp4 = true;
        } else {
            fail(gn + " weights " + w + " is not the FP8 or NVFP4 recipe (or repeats one)");
        }
    }
    if (str_set(q.at("ignore"), "modelopt ignore") != ignore) {
        fail("modelopt ignore must list exactly the embeddings, Mamba conv1d, MoE gate, attention projections and mtp*");
    }
    c.quant_group_size = 16;
    c.quant = NemotronHQuant::Nvfp4ModelOpt;
}

// exl3 (exllamav3): config.json carries only a summary; the per-tensor formats and bitrates are in
// quantization_config.json (Exl3Config, attached later). Only the mul1 codebook with output scales is implemented.
inline void parse_quant_exl3(const JsonVal& q, NemotronHConfig& c) {
    static const std::set<std::string> keys = {"quant_method", "version", "bits", "head_bits", "calibration", "out_scales",
                                                "codebook"};
    for (const auto& kv : q.obj) {
        if (!keys.count(kv.first)) fail("unknown exl3 quantization_config field '" + kv.first + "'");
    }
    if (q.has("codebook") && req_str(q, "codebook") != "mul1") {
        fail("exl3 codebook '" + q.at("codebook").str + "' is not supported (only 'mul1')");
    }
    if (q.has("out_scales") && req_str(q, "out_scales") != "always") {
        fail("exl3 out_scales '" + q.at("out_scales").str + "' is not supported (only 'always': every linear has svh)");
    }
    c.quant = NemotronHQuant::Exl3Mul1;
}

inline void parse_quant(const JsonVal& q, NemotronHConfig& c) {
    if (q.type != JsonVal::Object) fail("quantization_config must be an object");
    if (q.has("quant_method") && q.at("quant_method").type == JsonVal::String && q.at("quant_method").str == "exl3") {
        parse_quant_exl3(q, c);
        return;
    }
    if (q.has("quant_method") && q.at("quant_method").type == JsonVal::String &&
        q.at("quant_method").str == "gptq_sym4_g64") {
        parse_quant_gptq_sym4_g64(q, c);
        return;
    }
    if (q.has("quant_method") && q.at("quant_method").type == JsonVal::String &&
        q.at("quant_method").str == "xebit4_mixed") {
        parse_quant_xebit4_mixed(q, c);
        return;
    }
    if (q.has("quant_method") && q.at("quant_method").type == JsonVal::String && q.at("quant_method").str == "modelopt") {
        parse_quant_nvfp4_modelopt(q, c);
        return;
    }
    static const std::set<std::string> qkeys = {"quant_method", "bits", "group_size", "sym", "desc_act",
                                                 "damp_percent", "lm_head_quantized", "modules_to_not_convert"};
    for (const auto& kv : q.obj) {
        if (!qkeys.count(kv.first)) fail("unknown quantization_config field '" + kv.first + "'");
    }
    if (req_str(q, "quant_method") != "gptq") fail("quant_method '" + q.at("quant_method").str + "' is not supported");
    if (req_int(q, "bits") != 4) fail("GPTQ bits must be 4");
    if (!req_bool(q, "sym")) fail("asymmetric GPTQ (sym=false) is not supported");
    if (req_bool(q, "desc_act")) fail("GPTQ desc_act=true (activation-order g_idx) is not supported");
    if (q.has("lm_head_quantized") && req_bool(q, "lm_head_quantized")) fail("quantized lm_head is not supported");
    c.quant_group_size = req_int(q, "group_size");
    // modules_to_not_convert must list exactly the embedding and lm_head; anything else would leave a linear in
    // BF16 that the tensor map expects quantized.
    if (q.has("modules_to_not_convert")) {
        const JsonVal& m = q.at("modules_to_not_convert");
        if (m.type != JsonVal::Array) fail("modules_to_not_convert must be an array");
        std::set<std::string> got;
        for (const auto& e : m.arr) {
            if (e.type != JsonVal::String) fail("modules_to_not_convert entries must be strings");
            got.insert(e.str);
        }
        if (got != std::set<std::string>{"backbone.embeddings", "lm_head"}) {
            fail("modules_to_not_convert must be exactly [backbone.embeddings, lm_head]");
        }
    }
    c.quant = NemotronHQuant::GptqW4Sym;
}

} // namespace nemotron_h_detail

inline NemotronHConfig parse_nemotron_h_config(const JsonVal& j) {
    using namespace nemotron_h_detail;
    if (j.type != JsonVal::Object) fail("config root must be an object");
    for (const auto& kv : j.obj) {
        if (!known_keys().count(kv.first)) fail("unknown field '" + kv.first + "' (it may change the model math)");
    }
    if (req_str(j, "model_type") != "nemotron_h") fail("model_type must be 'nemotron_h'");
    if (j.has("architectures")) {
        const JsonVal& a = j.at("architectures");
        if (a.type != JsonVal::Array || a.arr.size() != 1 || a.arr[0].type != JsonVal::String ||
            a.arr[0].str != "NemotronHForCausalLM") {
            fail("architectures must be [\"NemotronHForCausalLM\"]");
        }
    }

    NemotronHConfig c;
    c.hidden_size = req_int(j, "hidden_size");
    c.num_layers = req_int(j, "num_hidden_layers");
    c.vocab_size = req_int(j, "vocab_size");
    const double eps_a = req_num(j, "layer_norm_epsilon");
    if (j.has("norm_eps") && req_num(j, "norm_eps") != eps_a) fail("norm_eps and layer_norm_epsilon disagree");
    if (!(eps_a > 0.0 && eps_a < 1e-2)) fail("layer_norm_epsilon out of range");
    c.norm_eps = (float)eps_a;

    // Layer schedule.
    if (j.has("layers_block_type")) {
        const JsonVal& lt = j.at("layers_block_type");
        if (lt.type != JsonVal::Array) fail("layers_block_type must be an array");
        for (const auto& e : lt.arr) {
            if (e.type != JsonVal::String) fail("layers_block_type entries must be strings");
            c.layers.push_back(layer_of(e.str));
        }
    }
    if (j.has("hybrid_override_pattern")) {
        const std::string& pat = req_str(j, "hybrid_override_pattern");
        std::vector<NemotronHLayer> from_pat;
        for (char ch : pat) from_pat.push_back(layer_of_pattern(ch));
        if (!c.layers.empty() && c.layers != from_pat) fail("hybrid_override_pattern disagrees with layers_block_type");
        c.layers = from_pat;
    }
    if (c.layers.empty()) fail("needs layers_block_type (or hybrid_override_pattern)");
    if ((int)c.layers.size() != c.num_layers) fail("layer schedule length != num_hidden_layers");

    // Mamba-2.
    c.mamba_num_heads = req_int(j, "mamba_num_heads");
    c.mamba_head_dim = req_int(j, "mamba_head_dim");
    c.mamba_n_groups = req_int(j, "n_groups");
    c.ssm_state_size = req_int(j, "ssm_state_size");
    c.conv_kernel = req_int(j, "conv_kernel");
    c.chunk_size = req_int(j, "chunk_size");
    if (req_str(j, "mamba_hidden_act") != "silu") fail("mamba_hidden_act must be 'silu'");
    opt_bool_eq(j, "mamba_proj_bias", false);
    opt_bool_eq(j, "use_bias", false);
    if (!req_bool(j, "use_conv_bias")) fail("use_conv_bias must be true (the conv bias tensor is part of the map)");
    if (j.has("mamba_ssm_cache_dtype") && req_str(j, "mamba_ssm_cache_dtype") != "float32") {
        fail("mamba_ssm_cache_dtype must be 'float32'");
    }
    c.time_step_limit_min = 0.0f;
    c.time_step_limit_max = std::numeric_limits<float>::infinity();
    if (j.has("time_step_limit") && j.at("time_step_limit").type != JsonVal::Null) {
        const JsonVal& tl = j.at("time_step_limit");
        if (tl.type != JsonVal::Array || tl.arr.size() != 2 || tl.arr[0].type != JsonVal::Number ||
            tl.arr[1].type != JsonVal::Number || !(tl.arr[0].num >= 0.0 && tl.arr[0].num < tl.arr[1].num)) {
            fail("time_step_limit must be [min, max] with 0 <= min < max");
        }
        c.time_step_limit_min = (float)tl.arr[0].num;
        c.time_step_limit_max = (float)tl.arr[1].num;
    }
    if (c.mamba_num_heads % c.mamba_n_groups != 0) fail("mamba_num_heads must be a multiple of n_groups");
    if ((c.chunk_size & (c.chunk_size - 1)) != 0) fail("chunk_size must be a power of two");
    if (c.conv_kernel < 2 || c.conv_kernel > 8) fail("conv_kernel out of range 2..8");

    // Attention.
    c.num_heads = req_int(j, "num_attention_heads");
    c.num_kv_heads = req_int(j, "num_key_value_heads");
    c.head_dim = req_int(j, "head_dim");
    opt_bool_eq(j, "attention_bias", false);
    opt_null(j, "sliding_window");
    opt_null(j, "rope_scaling");
    opt_null(j, "rope_parameters");
    if (c.num_heads % c.num_kv_heads != 0) fail("num_attention_heads must be a multiple of num_key_value_heads");

    // MoE.
    c.n_routed_experts = req_int(j, "n_routed_experts");
    c.top_k = req_int(j, "num_experts_per_tok");
    c.moe_intermediate_size = req_int(j, "moe_intermediate_size");
    c.shared_intermediate_size = req_int(j, "moe_shared_expert_intermediate_size");
    if (req_int(j, "n_shared_experts") != 1) fail("n_shared_experts must be 1");
    c.routed_scaling_factor = (float)req_num(j, "routed_scaling_factor");
    if (!(c.routed_scaling_factor > 0.0f && c.routed_scaling_factor <= 64.0f)) fail("routed_scaling_factor out of range");
    c.norm_topk_prob = req_bool(j, "norm_topk_prob");
    // Group-limited routing with one group selects from all experts; other values are not implemented.
    if (req_int(j, "n_group") != 1 || req_int(j, "topk_group") != 1) fail("n_group and topk_group must be 1");
    if (req_str(j, "mlp_hidden_act") != "relu2") fail("mlp_hidden_act must be 'relu2'");
    opt_bool_eq(j, "mlp_bias", false);
    opt_null(j, "moe_latent_size");
    if (c.top_k > c.n_routed_experts || c.top_k > 16) fail("num_experts_per_tok must be <= n_routed_experts and <= 16");
    // intermediate_size sizes dense 'mlp' layers only, which the schedule rejects; it is read for type only.
    if (j.has("intermediate_size")) (void)req_int(j, "intermediate_size");

    // MTP.
    if (j.has("num_nextn_predict_layers")) {
        const JsonVal& v = j.at("num_nextn_predict_layers");
        if (v.type != JsonVal::Number || !v.is_int || v.i64 < 0 || v.i64 > 1) fail("num_nextn_predict_layers must be 0 or 1");
        c.num_mtp_layers = (int)v.i64;
    }
    if (c.num_mtp_layers == 1) {
        const JsonVal& m = req(j, "mtp_layers_block_type");
        if (m.type != JsonVal::Array || m.arr.size() != 2 || m.arr[0].type != JsonVal::String ||
            m.arr[1].type != JsonVal::String || m.arr[0].str != "attention" || m.arr[1].str != "moe") {
            fail("mtp_layers_block_type must be [\"attention\", \"moe\"]");
        }
    }

    // Residual / embedding / dtype.
    opt_bool_eq(j, "residual_in_fp32", false);
    opt_bool_eq(j, "tie_word_embeddings", false);
    for (const char* k : {"dtype", "torch_dtype"}) {
        if (j.has(k) && req_str(j, k) != "bfloat16") fail(std::string(k) + " must be 'bfloat16'");
    }
    if (j.has("quantization_config") && j.at("quantization_config").type != JsonVal::Null) {
        parse_quant(j.at("quantization_config"), c);
    }

    // Cross-field geometry.
    if (c.count(NemotronHLayer::Mamba) == 0 || c.count(NemotronHLayer::Moe) == 0) fail("schedule needs mamba and moe layers");
    if (c.hidden_size % 64 != 0) fail("hidden_size must be a multiple of 64");
    if (c.quant == NemotronHQuant::Nvfp4ModelOpt) {  // NVFP4 linears read H, the expert widths and lm_head's H
        for (int k : {c.hidden_size, c.moe_intermediate_size, c.shared_intermediate_size}) {
            if (k % 16 != 0) fail("NVFP4 group 16 must divide every NVFP4 linear input width");
        }
    } else if (c.quant == NemotronHQuant::Exl3Mul1) {
        // The dense spine is unpacked to int8_had128 (Hadamard-128 along every input width); only the routed expert
        // width (padded by the checkpoint to a multiple of 128) and the padded output widths may be unaligned.
        for (int k : {c.hidden_size, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size}) {
            if (k % 128 != 0) fail("exl3 needs input width " + std::to_string(k) + " to be a multiple of 128");
        }
        c.routed_down_k_pad = (c.moe_intermediate_size + 127) / 128 * 128;
    } else if (c.quant != NemotronHQuant::None) {
        const int g = c.quant_group_size;
        for (int k : {c.hidden_size, c.mamba_inner(), c.q_dim(), c.moe_intermediate_size, c.shared_intermediate_size}) {
            if (k % g != 0 || k % 8 != 0) fail("quantization group_size must divide every linear input width");
        }
    }
    if (c.quant == NemotronHQuant::XeBit4Mixed) {
        // Hadamard-128 needs every rotated input width to be a multiple of 128; only the routed down_proj input may be
        // padded, and only to the next multiple of 128.
        for (int k : {c.hidden_size, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size}) {
            if (k % 128 != 0) fail("xebit4_mixed needs input width " + std::to_string(k) + " to be a multiple of 128");
        }
        const int pad = (c.moe_intermediate_size + 127) / 128 * 128;
        if (c.routed_down_k_pad != pad) {
            fail("xebit4_mixed routed_down_k_pad " + std::to_string(c.routed_down_k_pad) + " must be " +
                 std::to_string(pad) + " (moe_intermediate_size rounded up to 128)");
        }
        for (int n : {c.moe_intermediate_size, c.hidden_size}) {
            if (n % 16 != 0) fail("xebit4_mixed routed expert output widths must be multiples of 16");
        }
        const std::set<int> want = {c.hidden_size, c.mamba_inner(), c.q_dim(), c.shared_intermediate_size, pad};
        std::set<int> have;
        for (const auto& kv : c.hadamard_sign_sha256) have.insert(kv.first);
        if (have != want) fail("xebit4_mixed hadamard_sign_sha256 must list exactly the rotated input widths");
        for (const auto& kv : c.hadamard_sign_sha256) {
            try {
                (void)make_hadamard_signs(kv.first, 101, kv.second, true);
            } catch (const std::exception& e) {
                fail(std::string("xebit4_mixed ") + e.what());
            }
        }
    }
    if (c.quant == NemotronHQuant::GptqW4Sym) {
        for (int n : {c.mamba_in_proj_n(), c.hidden_size, c.q_dim(), c.kv_dim(), c.moe_intermediate_size,
                      c.shared_intermediate_size}) {
            if (n % 8 != 0) fail("every GPTQ linear output width must be a multiple of 8 (qzeros packing)");
        }
    }
    return c;
}

// --chat and serve render NemotronH prompts with a C++ copy of one chat template (Tokenizer, family "nemotron_h"). The
// checkpoint must ship that exact template (chat_template.jinja, else tokenizer_config.json "chat_template"):
// a missing or different template is refused instead of rendered with the wrong format.
inline constexpr const char* kNemotronHChatTemplateSha256 =
    "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9";

inline void nemotron_h_check_chat_template(const std::string& model_dir) {
    std::string tmpl;
    std::ifstream jf(model_dir + "/chat_template.jinja", std::ios::binary);
    if (jf) {
        tmpl.assign(std::istreambuf_iterator<char>(jf), std::istreambuf_iterator<char>());
    } else {
        std::ifstream tf(model_dir + "/tokenizer_config.json", std::ios::binary);
        if (tf) {
            const JsonVal tc = JsonParser::parse(std::string(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>()));
            if (tc.has("chat_template") && tc.at("chat_template").type == JsonVal::String) tmpl = tc.at("chat_template").str;
        }
    }
    if (tmpl.empty()) {
        throw std::runtime_error("nemotron_h: no chat template in " + model_dir +
                                 " (chat_template.jinja or tokenizer_config.json \"chat_template\"); --chat and serve need one (fail-closed)");
    }
    const std::string got = sha256_hex(sha256_bytes(std::span<const uint8_t>(
        reinterpret_cast<const uint8_t*>(tmpl.data()), tmpl.size())));
    if (got != kNemotronHChatTemplateSha256) {
        throw std::runtime_error("nemotron_h: chat template SHA-256 " + got + " is not the supported template " +
                                 kNemotronHChatTemplateSha256 + "; --chat and serve would render a different format (fail-closed)");
    }
}

} // namespace xe2
