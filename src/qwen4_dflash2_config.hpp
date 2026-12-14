// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Pure CPU config parser and validator for Qwen4 / Qwen3.8-Flash-Next DFlash-2 drafters
// (DFlash2DraftModel). Header-only with no Level-Zero dependency so CPU unit tests validate
// Qwen4-35B-A3B (40L, H=2048) and Qwen3.8-Flash-Next (48L, H=2560) configs directly.

#include "dspine_b16.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

struct Q4DFlash2Config {
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_layers = 5;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int vocab_size = 248320;
    int sliding_window = 2048;
    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000000.0;
    bool is_causal = true;
    int block_size = 8;
    int mask_token_id = 248077;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    std::vector<int> target_layer_ids;
    // dspine_config {"transfer": "elementwise_gate", "gate_tensor": "layers.{l}.<name>"}: after every layer, row i of
    // the residual adds g_l * (layer input of row i - 1). Empty = no injection (DFlash-2). Other transfers fail closed.
    std::string dspine_gate_tensor;
};

struct Q4DFlash2TargetGeometry {
    int hidden_size = 0;
    int num_layers = 0;
    int vocab_size = 0;
    int max_decode_batch = 8;
};

// Maximum draft tokens K that fit both the drafter's block_size and the target engine's verify batch.
// On --moe-cache-slots with top_k=10 (Flash-Next), target.max_decode_batch is capped at 64 / 10 = 6,
// so a block_size=8 drafter cleanly caps max_draft to 5 (verify batch 6) instead of failing load.
inline constexpr int q4_dflash2_effective_max_draft(int block_size, int target_max_decode_batch) noexcept {
    const int b = (block_size < target_max_decode_batch) ? block_size : target_max_decode_batch;
    return (b > 1) ? (b - 1) : 0;
}

// Both the drafter block and the target verify batch reserve one row for the anchor.
// Allocate a second block only when the target can verify a draft beyond the first.
inline constexpr bool q4_dflash2_needs_chain(int k, int block_size, int target_max_decode_batch) noexcept {
    return block_size >= 2 && k >= block_size && target_max_decode_batch > block_size;
}

inline Q4DFlash2Config parse_qwen4_dflash2_config(const JsonVal& root, const Q4DFlash2TargetGeometry& tc) {
    auto df_fail = [](const std::string& why) -> void {
        throw std::runtime_error("DFlash2 (Qwen4): " + why + " (fail-closed)");
    };
    auto req_int = [&](const JsonVal& o, const char* k) -> int {
        if (!o.has(k) || o.at(k).type != JsonVal::Number) df_fail(std::string("config needs integer ") + k);
        return (int)o.at(k).as_int();
    };
    auto req_num = [&](const JsonVal& o, const char* k) -> double {
        if (!o.has(k) || o.at(k).type != JsonVal::Number) df_fail(std::string("config needs number ") + k);
        return o.at(k).as_double();
    };
    // Keys this port does not implement must be absent or carry their neutral value.
    auto neutral_null = [&](const JsonVal& o, const char* k) {
        if (o.has(k) && o.at(k).type != JsonVal::Null) df_fail(std::string("unsupported non-null ") + k);
    };
    auto neutral_bool = [&](const JsonVal& o, const char* k, bool want) {
        if (o.has(k) && o.at(k).type != JsonVal::Null &&
            (o.at(k).type != JsonVal::Bool || o.at(k).as_bool() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + (want ? "true" : "false") + ")");
        }
    };
    auto neutral_num = [&](const JsonVal& o, const char* k, double want) {
        if (o.has(k) && o.at(k).type != JsonVal::Null &&
            (o.at(k).type != JsonVal::Number || o.at(k).as_double() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + std::to_string(want) + ")");
        }
    };
    auto neutral_str = [&](const JsonVal& o, const char* k, const char* want) {
        if (o.has(k) && o.at(k).type != JsonVal::Null &&
            (o.at(k).type != JsonVal::String || o.at(k).as_str() != want)) {
            df_fail(std::string("unsupported ") + k + " (need " + want + ")");
        }
    };

    if (root.type != JsonVal::Object) df_fail("config root must be a JSON object");

    bool is_df2 = false;
    if (root.has("architectures") && root.at("architectures").type == JsonVal::Array) {
        for (const auto& a : root.at("architectures").arr) {
            if (a.type == JsonVal::String && a.as_str() == "DFlash2DraftModel") is_df2 = true;
        }
    }
    if (!is_df2) df_fail("architectures must contain DFlash2DraftModel");
    if (root.has("quantization_config") && root.at("quantization_config").type != JsonVal::Null) {
        df_fail("quantized drafter checkpoints are not supported (BF16 only)");
    }

    Q4DFlash2Config cfg;
    cfg.hidden_size       = req_int(root, "hidden_size");
    cfg.intermediate_size = req_int(root, "intermediate_size");
    cfg.num_layers        = req_int(root, "num_hidden_layers");
    cfg.num_heads         = req_int(root, "num_attention_heads");
    cfg.num_kv_heads      = req_int(root, "num_key_value_heads");
    cfg.head_dim          = req_int(root, "head_dim");
    cfg.vocab_size        = req_int(root, "vocab_size");
    cfg.sliding_window    = req_int(root, "sliding_window");
    cfg.rms_norm_eps      = (float)req_num(root, "rms_norm_eps");

    neutral_str(root, "hidden_act", "silu");
    neutral_bool(root, "use_gemma_norm", false);
    neutral_bool(root, "attention_bias", false);
    neutral_bool(root, "attention_sink_bias", false);
    neutral_bool(root, "rope_is_neox_style", true);

    if (root.has("rope_parameters") && root.at("rope_parameters").type != JsonVal::Null) {
        if (root.at("rope_parameters").type != JsonVal::Object) df_fail("rope_parameters must be an object");
        const auto& rp = root.at("rope_parameters");
        cfg.rope_theta = req_num(rp, "rope_theta");
        neutral_str(rp, "rope_type", "default");
        neutral_num(rp, "partial_rotary_factor", 1.0);
        neutral_bool(rp, "use_fope", false);
    } else if (root.has("rope_theta") && root.at("rope_theta").type == JsonVal::Number) {
        cfg.rope_theta = root.at("rope_theta").as_double();
        neutral_null(root, "rope_scaling");
        neutral_num(root, "partial_rotary_factor", 1.0);
        neutral_bool(root, "use_fope", false);
    } else {
        df_fail("config needs rope_parameters or rope_theta");
    }

    if (root.has("layer_types") && root.at("layer_types").type != JsonVal::Null) {
        const auto& lt = root.at("layer_types");
        if (lt.type != JsonVal::Array || (int)lt.arr.size() != cfg.num_layers) {
            df_fail("layer_types size != num_hidden_layers");
        }
        for (const auto& t : lt.arr) {
            if (t.type != JsonVal::String || t.as_str() != "sliding_attention") {
                df_fail("only sliding_attention layers are supported");
            }
        }
    }

    if (!root.has("dflash_config") || root.at("dflash_config").type != JsonVal::Object) {
        df_fail("config needs dflash_config");
    }
    const auto& dc = root.at("dflash_config");

    // Causal vs non-causal within-block attention: accept boolean is_causal in root and/or dflash_config;
    // fail closed if both disagree, non-boolean, or omitted in both.
    const bool has_root_causal = root.has("is_causal") && root.at("is_causal").type != JsonVal::Null;
    const bool has_dc_causal   = dc.has("is_causal") && dc.at("is_causal").type != JsonVal::Null;
    if (has_root_causal && root.at("is_causal").type != JsonVal::Bool) df_fail("config is_causal must be boolean");
    if (has_dc_causal && dc.at("is_causal").type != JsonVal::Bool) df_fail("dflash_config.is_causal must be boolean");
    if (!has_root_causal && !has_dc_causal) df_fail("config needs boolean is_causal");
    if (has_root_causal && has_dc_causal && root.at("is_causal").as_bool() != dc.at("is_causal").as_bool()) {
        df_fail("is_causal disagrees between config and dflash_config");
    }
    cfg.is_causal = has_root_causal ? root.at("is_causal").as_bool() : dc.at("is_causal").as_bool();

    cfg.block_size      = req_int(dc, "block_size");
    cfg.mask_token_id   = req_int(dc, "mask_token_id");
    cfg.conv_group_size = req_int(dc, "conv_group_size");
    cfg.selector_rank   = req_int(dc, "selector_rank");
    cfg.selector_top_k  = req_int(dc, "selector_top_k");
    if (req_int(dc, "conv_kernel_size") != 2) df_fail("only conv_kernel_size=2 is supported");

    // num_target_layers may be null or omitted (third-party Flash-Next DFlash-2 configs); when present
    // and non-null it must be an integer matching target num_layers.
    if (dc.has("num_target_layers") && dc.at("num_target_layers").type != JsonVal::Null) {
        if (dc.at("num_target_layers").type != JsonVal::Number ||
            dc.at("num_target_layers").as_int(-1) != tc.num_layers) {
            df_fail("dflash_config.num_target_layers != target num_layers");
        }
    }
    if (root.has("num_target_layers") && root.at("num_target_layers").type != JsonVal::Null) {
        if (root.at("num_target_layers").type != JsonVal::Number ||
            root.at("num_target_layers").as_int(-1) != tc.num_layers) {
            df_fail("num_target_layers != target num_layers");
        }
    }

    neutral_str(dc, "attention_mode", "gqa");
    neutral_null(dc, "projector_type");
    neutral_null(dc, "attention_value_scale");
    neutral_null(dc, "final_logit_softcapping");
    neutral_num(dc, "output_multiplier", 1.0);
    neutral_num(dc, "input_embedding_scale", 1.0);
    neutral_bool(dc, "attention_sink_bias", false);
    if (dc.has("block_size") && root.has("block_size") && root.at("block_size").type != JsonVal::Null) {
        if (root.at("block_size").type != JsonVal::Number || root.at("block_size").as_int(-1) != cfg.block_size) {
            df_fail("block_size disagrees between config and dflash_config");
        }
    }
    cfg.dspine_gate_tensor = parse_dspine_config(root, "DFlash2 (Qwen4)").gate_tensor;

    if (!dc.has("target_layer_ids") || dc.at("target_layer_ids").type != JsonVal::Array) {
        df_fail("dflash_config needs target_layer_ids");
    }
    for (const auto& v : dc.at("target_layer_ids").arr) {
        if (v.type != JsonVal::Number) df_fail("target_layer_ids must be integers");
        cfg.target_layer_ids.push_back((int)v.as_int());
    }

    if (cfg.num_layers < 1) df_fail("num_hidden_layers must be >= 1");
    if (cfg.hidden_size != tc.hidden_size) df_fail("hidden_size != target hidden_size");
    if (cfg.vocab_size != tc.vocab_size) df_fail("vocab_size != target vocab_size");
    if (cfg.head_dim != 128) df_fail("only head_dim=128 is supported");
    if (cfg.num_heads <= 0 || cfg.num_kv_heads <= 0 || cfg.num_heads % cfg.num_kv_heads != 0 ||
        cfg.num_heads / cfg.num_kv_heads > 16) {
        df_fail("need num_attention_heads % num_key_value_heads == 0 and a GQA group of at most 16");
    }
    if (cfg.hidden_size % 128 != 0 || cfg.intermediate_size % 128 != 0) {
        df_fail("hidden/intermediate size must be multiples of 128");
    }
    if (cfg.conv_group_size <= 0 || cfg.hidden_size % cfg.conv_group_size != 0) {
        df_fail("conv_group_size must divide hidden_size");
    }
    if (cfg.selector_rank != 256) df_fail("only selector_rank=256 is supported");
    if (cfg.selector_top_k < 1 || cfg.selector_top_k > 64) df_fail("selector_top_k out of [1..64]");
    if (tc.max_decode_batch < 2) {
        df_fail("target max_decode_batch " + std::to_string(tc.max_decode_batch) + " must be >= 2");
    }
    if (cfg.block_size < 2 || cfg.block_size > kQ4DraftMaxRows) {
        df_fail("block_size " + std::to_string(cfg.block_size) + " out of [2.." +
                std::to_string(kQ4DraftMaxRows) + "] (drafter rows)");
    }
    if (cfg.mask_token_id < 0 || cfg.mask_token_id >= cfg.vocab_size) df_fail("mask_token_id out of vocab range");
    if (cfg.sliding_window < 1) df_fail("sliding_window must be >= 1");
    if (cfg.target_layer_ids.empty()) df_fail("target_layer_ids is empty");
    for (size_t i = 0; i < cfg.target_layer_ids.size(); ++i) {
        const int L = cfg.target_layer_ids[i];
        // feat_tap=1 reads the HC-mixed attention input of layer L+1, so L+1 must exist.
        if (L < 0 || L + 1 >= tc.num_layers) {
            df_fail("target layer " + std::to_string(L) + " has no layer L+1 to tap");
        }
        for (size_t j = 0; j < i; ++j) {
            if (cfg.target_layer_ids[j] == L) df_fail("duplicate target layer " + std::to_string(L));
        }
    }
    return cfg;
}

inline Q4DFlash2Config parse_qwen4_dflash2_config_json(const std::string& json_txt,
                                                       const Q4DFlash2TargetGeometry& tc) {
    return parse_qwen4_dflash2_config(JsonParser::parse(json_txt), tc);
}

} // namespace xe2
